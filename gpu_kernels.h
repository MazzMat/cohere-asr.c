/* Compiled as CUDA, HIP or Metal Shading Language. The host dispatches
 * fixed 256-thread groups, eight 32-lane subgroups on the tested GPUs.
 * Tensor addressing and reduction order are identical across backends. */
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define KERNEL kernel
#define GLOBAL device
#define LOCAL threadgroup
#define FN inline
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#define GRID                                                                                       \
    , uint i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]],               \
        uint block [[threadgroup_position_in_grid]]
#define INDEX
#define PARAMS constant Params &s [[buffer(4)]]
#define ARG(T, x, id) device T *x [[buffer(id)]]
#define RSQRT rsqrt
#define WARP_SUM(x) simd_sum(x)
#else
#define KERNEL __global__
#define GLOBAL
#define LOCAL __shared__
#define FN __device__ __forceinline__
#define SYNC __syncthreads()
#define GRID
#define INDEX                                                                                      \
    const int lane = threadIdx.x, block = blockIdx.x;                                              \
    [[maybe_unused]] const int i = block * 256 + lane
#define PARAMS Params s
#define ARG(T, x, id) T *x
#define RSQRT rsqrtf
FN float warp_sum(float x) {
    for (int delta = 16; delta; delta >>= 1) {
#if defined(__HIPCC__)
        x += __shfl_down(x, delta, 32);
#else
        x += __shfl_down_sync(0xffffffffu, x, delta);
#endif
    }
    return x;
}
#define WARP_SUM(x) warp_sum(x)
#endif

struct Params {
    int n, p, q, r, op;
};
#define FLOAT_ARGS                                                                                 \
    ARG(float, y, 0), ARG(const float, a, 1), ARG(const float, b, 2), ARG(const float, c, 3),      \
        PARAMS GRID
FN float gate(float x) {
    return 1.f / (1.f + exp(-x));
}

/* Only the non-reduction operations share this entry point. */
KERNEL void pointwise(FLOAT_ARGS) {
    INDEX;
    int n = s.n, p = s.p, q = s.q, r = s.r;
    if ((int)i >= n) return;
    int idx = (int)i;
    switch (s.op) {
    case BIAS:
    case BIAS_SILU: {
        float x = a[i] + b[idx % p];
        y[i] = s.op == BIAS ? x : x * gate(x);
        break;
    }
    case RESIDUAL:
        y[i] += (a[i] + (r ? b[idx % p] : 0.f)) * (q ? .5f : 1.f);
        break;
    case SILU_GATE:
        y[i] = a[i] * gate(a[i]) * b[i];
        break;
    case GLU: {
        int j = idx / p * (2 * p) + idx % p;
        y[i] = (a[j] + b[idx % p]) * gate(a[j + p] + b[idx % p + p]);
        break;
    }
    case DEPTH: {
        int ch = idx % p;
        float z = c[ch];
        for (int j = 0; j < 9; j++) {
            int k = idx + (j - 4) * p;
            if (k >= 0 && k < n) z += a[k] * b[ch * 9 + j];
        }
        y[i] = z * gate(z);
        break;
    }
    case SUBSAMPLE: {
        int ch = idx % 256, t = idx / 256 / (q / 2), f = idx / 256 % (q / 2);
        float z = c[ch];
        for (int u = 0; u < 3; u++)
            for (int v = 0; v < 3; v++) {
                int h = t * 2 + u - 1, w = f * 2 + v - 1;
                if (h >= 0 && h < p && w >= 0 && w < q)
                    z += a[(h * q + w) * r + (r == 1 ? 0 : ch)] * b[ch * 9 + u * 3 + v];
            }
        y[i] = r == 1 ? z * gate(z) : z;
        break;
    }
    case TRANSPOSE:
        y[i] = a[(idx / 4096) * 4096 + (idx % 16) * 256 + (idx / 16) % 256];
        break;
    case CACHE:
        y[i + p] = a[i];
        break;
    case WINDOW: {
        int t = idx / (p * 5) + (idx % 5 - 2) * r;
        y[i] = t < 0 || t >= q ? 0.f : a[t * p + (idx / 5) % p];
        break;
    }
    case ADD_SUB:
        y[i] += a[(idx / 2048) * 256 + idx % 256] + b[idx % 2048];
        break;
    case GELU: {
        float x = a[i] + b[idx % 256];
        // Normal CDF via the Abramowitz and Stegun 7.1.26 approximation.
        float z = fabs(x) * .7071067811865475f;
        float t = 1.f / (1.f + .3275911f * z);
        float tail =
            (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - .284496736f) * t +
             .254829592f) *
            t * exp(-z * z);
        y[i] = .5f * x * (x >= 0.f ? 2.f - tail : tail);
        break;
    }
    }
}
KERNEL void rotary(FLOAT_ARGS) {
    INDEX;
    int halfdim = s.p / 2;
    if ((int)i >= s.n * halfdim) return;
    int row = i / halfdim, pair = i % halfdim;
    float theta = (row / s.q + s.r) * pow(10000.f, -float(pair) / halfdim);
    float co = cos(theta), si = sin(theta);
    int j = row * s.p + pair;
    float x = a[j], z = a[j + halfdim];
    y[j] = x * co - z * si;
    y[j + halfdim] = z * co + x * si;
}

KERNEL void rms_norm(FLOAT_ARGS) {
    INDEX;
    LOCAL float sums[8];
    int base = block * s.p;
    float sum = 0;
    for (int j = lane; j < s.p; j += 256) {
        float x = a[base + j];
        sum += x * x;
    }
    sum = WARP_SUM(sum);
    if ((lane & 31) == 0) sums[lane / 32] = sum;
    SYNC;
    sum = 0;
    for (int j = 0; j < 8; j++) sum += sums[j];
    float scale = RSQRT(sum / s.p + 2.44140625e-10f);
    for (int j = lane; j < s.p; j += 256) y[base + j] = a[base + j] * scale * b[j];
}

KERNEL void attend(FLOAT_ARGS) {
    INDEX;
    LOCAL float scores[512];
    LOCAL float scratch[256];
    int keys = s.p, dim = s.q, kvheads = s.r;
    int head = block % 8, kv = (head * kvheads / 8) * dim;
    int stride = kvheads * dim;
    /* One subgroup computes one Q.K. The full row fits in threadgroup
     * memory for both the 35-second encoder and all decoder positions. */
    for (int j = lane / 32; j < keys; j += 8) {
        float dot = 0;
        for (int h = lane % 32; h < dim; h += 32)
            dot += a[block * dim + h] * b[j * stride + kv + h];
        dot = WARP_SUM(dot);
        if ((lane & 31) == 0) scores[j] = dot * RSQRT(float(dim));
    }
    SYNC;
    float mx = -3.4028234e38f;
    for (int j = lane; j < keys; j += 256) mx = fmax(mx, scores[j]);
    scratch[lane] = mx;
    SYNC;
    for (int step = 128; step; step /= 2) {
        if ((int)lane < step) scratch[lane] = fmax(scratch[lane], scratch[lane + step]);
        SYNC;
    }
    mx = scratch[0];
    SYNC;
    float sum = 0;
    for (int j = lane; j < keys; j += 256) {
        float z = exp(scores[j] - mx);
        scores[j] = z;
        sum += z;
    }
    sum = WARP_SUM(sum);
    if ((lane & 31) == 0) scratch[lane / 32] = sum;
    SYNC;
    if ((int)lane < dim) {
        sum = 0;
        for (int j = 0; j < 8; j++) sum += scratch[j];
        float v = 0;
        for (int j = 0; j < keys; j++) v += scores[j] * c[j * stride + kv + lane];
        y[block * dim + lane] = v / sum;
    }
}
KERNEL void select_token(ARG(int, y, 0), ARG(const float, a, 1) GRID) {
    INDEX;
    LOCAL int best[256];
    int k = lane;
    for (int j = lane + 256; j < 16384; j += 256)
        if (a[j] > a[k]) k = j;
    best[lane] = k;
    SYNC;
    for (int step = 128; step; step /= 2) {
        if ((int)lane < step) {
            int u = best[lane], v = best[lane + step];
            if (a[v] > a[u] || (a[u] == a[v] && v < u)) best[lane] = v;
        }
        SYNC;
    }
    if (!lane) y[0] = isfinite(a[best[0]]) ? best[0] : -1;
}

KERNEL void token_row(ARG(float, y, 0), ARG(const half, table, 1), PARAMS GRID) {
    INDEX;
    if (i < 1024) y[i] = float(table[s.n * 1024 + i]);
}
KERNEL void cast_half(ARG(half, y, 0), ARG(const float, a, 1), PARAMS GRID) {
    INDEX;
    if ((int)i < s.n) y[i] = half(a[i]);
}
KERNEL void matrix_vector(ARG(float, y, 0), ARG(const float, a, 1), ARG(const half, w, 2),
                          PARAMS GRID) {
    INDEX;
    int row = block * 8 + lane / 32;
    if (row >= s.n) return;
    float sum = 0;
    for (int j = lane % 32; j < s.p; j += 32) sum += float(w[row * s.p + j]) * a[j];
    sum = WARP_SUM(sum);
    if ((lane & 31) == 0) y[row] = sum;
}

KERNEL void group_norm(FLOAT_ARGS) {
    INDEX;
    LOCAL float scratch[8];
    float mean = 0, scale = 0;
    for (int pass = 0; pass < 2; pass++) {
        float sum = 0;
        for (int j = lane; j < s.n; j += 256) {
            float x = a[j] - mean;
            sum += pass ? x * x : x;
        }
        sum = WARP_SUM(sum);
        if ((lane & 31) == 0) scratch[lane / 32] = sum;
        SYNC;
        sum = 0;
        for (int k = 0; k < 8; k++) sum += scratch[k];
        SYNC;
        if (!pass)
            mean = sum / s.n;
        else
            scale = RSQRT(sum / s.n + 1e-5f);
    }
    for (int j = lane; j < s.n; j += 256) y[j] = (a[j] - mean) * scale * b[lane] + c[lane];
}

/* Native CUDA and HIP backends. All work is ordered on a private stream.
 * Copy back token IDs and (when requested) alignment scores. */
#include "backend.h"
#include "cohere_asr.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <cmath>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#define GPU(name) hip##name
using Blas = rocblas_handle;
#define CREATE rocblas_create_handle
#define DESTROY rocblas_destroy_handle
#define SET_STREAM rocblas_set_stream
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#define GPU(name) cuda##name
using Blas = cublasHandle_t;
#define CREATE cublasCreate
#define DESTROY cublasDestroy
#define SET_STREAM cublasSetStream
#endif

#include "gpu_kernels.h"
struct device {
    GPU(Stream_t) stream;
    Blas blas;
    void *allocations[2304];
    int used, failed;
    half *scratch;
    void *staging;
    int *token;
};

static bool check(device *d, int err, const char *op, int line) {
    if (!err) return true;
    if (!d->failed)
        fprintf(stderr, "%s: %s failed (%d) at gpu.cu:%d\n", cohere_backend(), op, err, line);
    d->failed = 1;
    return false;
}
#define CHECK(call) check(d, (int)(call), #call, __LINE__)
static void *allocate(device *d, size_t size) {
    void *p = nullptr;
    if (d->failed || d->used >= 2304 || !CHECK(GPU(Malloc)(&p, size))) return nullptr;
    d->allocations[d->used++] = p;
    return p;
}
static constexpr int scratch_count = 14976 * 1280;
static int groups(int n) {
    return (n + 255) / 256;
}
const char *cohere_backend(void) {
#if defined(__HIPCC__)
    return "ROCm/rocBLAS";
#else
    return "CUDA/cuBLAS";
#endif
}
device *dev_open(int threads) {
    (void)threads;
    device *d = new (std::nothrow) device{};
    if (!d) return nullptr;
    if (!CHECK(GPU(StreamCreateWithFlags)(&d->stream, GPU(StreamNonBlocking))) ||
        !CHECK(CREATE(&d->blas)) || !CHECK(SET_STREAM(d->blas, d->stream))) {
        dev_close(d);
        return nullptr;
    }
    d->scratch = (half *)allocate(d, scratch_count * 2);
    d->token = (int *)allocate(d, sizeof(int));
    if (!d->token || !d->scratch) {
        dev_close(d);
        return nullptr;
    }
#if !defined(__HIPCC__)
    /* Pulling directly from a file mapping can incur a driver fault per
     * page on GB10. Reuse a single pinned region until loading finishes.
     * A host with a low pin limit can still use the direct transfer. */
    if (cudaMallocHost(&d->staging, scratch_count * sizeof(uint16_t)) != cudaSuccess) {
        cudaGetLastError();
        d->staging = nullptr;
    }
#endif
    return d;
}
void dev_weights_done(device *d) {
#if defined(__HIPCC__)
    (void)d;
#else
    if (d->staging) CHECK(cudaFreeHost(d->staging));
    d->staging = nullptr;
#endif
}
int dev_sync(device *d) {
    CHECK(GPU(GetLastError)());
    CHECK(GPU(StreamSynchronize)(d->stream));
    return !d->failed;
}
void dev_close(device *d) {
    if (!d) return;
    if (d->stream) CHECK(GPU(StreamSynchronize)(d->stream));
    dev_weights_done(d);
    while (d->used) CHECK(GPU(Free)(d->allocations[--d->used]));
    if (d->blas) CHECK(DESTROY(d->blas));
    if (d->stream) CHECK(GPU(StreamDestroy)(d->stream));
    delete d;
}
void dev_write(device *d, buf y, const float *x, size_t count) {
    CHECK(GPU(MemcpyAsync)(y, x, count * 4, GPU(MemcpyHostToDevice), d->stream));
}
void dev_read(device *d, float *y, buf x, size_t count) {
    CHECK(GPU(MemcpyAsync)(y, x, count * 4, GPU(MemcpyDeviceToHost), d->stream));
    dev_sync(d);
}
buf dev_alloc(device *d, size_t count, const float *init) {
    void *p = allocate(d, count * 4);
    if (p && init) {
        /* Initializers may live on the caller's stack. */
        if (!CHECK(GPU(Memcpy)(p, init, count * 4, GPU(MemcpyHostToDevice)))) return nullptr;
    }
    return p;
}
__global__ void unpack_bf16(half *y, const uint16_t *src, int count) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count) y[i] = __float2half(__uint_as_float((unsigned)src[i] << 16));
}
buf dev_weight(device *d, size_t count, const uint16_t *src) {
    if (count > scratch_count) return nullptr;
    half *w = (half *)allocate(d, count * 2);
    if (d->staging) {
        memcpy(d->staging, src, count * sizeof(uint16_t));
        src = (const uint16_t *)d->staging;
    }
    if (!w ||
        !CHECK(GPU(MemcpyAsync)(d->scratch, src, count * 2, GPU(MemcpyHostToDevice), d->stream)))
        return nullptr;
    unpack_bf16<<<groups(count), 256, 0, d->stream>>>(w, (const uint16_t *)d->scratch, (int)count);
    /* Make sure the file mapping may be released, including on load errors. */
    return dev_sync(d) ? w : nullptr;
}
void linear(device *d, buf y, buf x, buf w, int m, int n, int k) {
    if (d->failed) return;
    if (m == 1) {
        Params s = {n, k, 0, 0, 0};
        matrix_vector<<<(n + 7) / 8, 256, 0, d->stream>>>((float *)y, (float *)x, (half *)w, s);
        return;
    }
    if (m * k > scratch_count) {
        d->failed = 1;
        return;
    }
    Params s = {m * k, 0, 0, 0, 0};
    cast_half<<<groups(m * k), 256, 0, d->stream>>>(d->scratch, (float *)x, s);
    const float one = 1, zero = 0;
    /* Row-major X W^T = column-major (W^T X)^T with leading dimension k. */
#if defined(__HIPCC__)
    CHECK(rocblas_gemm_ex(d->blas, rocblas_operation_transpose, rocblas_operation_none, n, m, k,
                          &one, w, rocblas_datatype_f16_r, k, d->scratch, rocblas_datatype_f16_r, k,
                          &zero, y, rocblas_datatype_f32_r, n, y, rocblas_datatype_f32_r, n,
                          rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
#else
    CHECK(cublasGemmEx(d->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, w, CUDA_R_16F, k,
                       d->scratch, CUDA_R_16F, k, &zero, y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT));
#endif
}
void embedding(device *d, buf y, buf w, int token) {
    Params s = {token, 0, 0, 0, 0};
    token_row<<<4, 256, 0, d->stream>>>((float *)y, (half *)w, s);
}
int top_token(device *d, buf logits) {
    int id = -1;
    select_token<<<1, 256, 0, d->stream>>>(d->token, (float *)logits);
    CHECK(GPU(MemcpyAsync)(&id, d->token, 4, GPU(MemcpyDeviceToHost), d->stream));
    return dev_sync(d) ? id : -1;
}
void launch(device *d, enum operation op, buf y, buf a, buf b, buf c, int n, int p, int q, int r) {
    if (d->failed) return;
    Params s = {n, p, q, r, (int)op};
#define DISPATCH(kernel, num)                                                                      \
    kernel<<<num, 256, 0, d->stream>>>((float *)y, (float *)a, (float *)b, (float *)c, s)
    switch (op) {
    case GROUP_NORM:
        DISPATCH(group_norm, 1);
        break;
    case NORM:
        DISPATCH(rms_norm, n);
        break;
    case ROPE:
        DISPATCH(rotary, groups(n * p / 2));
        break;
    case ATTENTION:
        DISPATCH(attend, n * 8);
        break;
    default:
        DISPATCH(pointwise, groups(n));
        break;
    }
#undef DISPATCH
}

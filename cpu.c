#include "internal.h"
#include <cblas.h>
#include <math.h>
#include <string.h>

/* OpenBLAS receives the same [output,input] weight layout as the model.
 * Convert the checkpoint once. No temporary weight conversions per token. */
struct device {
    void *allocations[2304];
    int used;
    float scores[LIMIT * LIMIT];
};
const char *cohere_backend(void) {
    return "OpenBLAS";
}
device *dev_open(int threads) {
    if (threads > 0) openblas_set_num_threads(threads);
    return calloc(1, sizeof(device));
}
void dev_weights_done(device *d) {
    (void)d;
}
void dev_close(device *d) {
    if (!d) return;
    while (d->used) free(d->allocations[--d->used]);
    free(d);
}
int dev_sync(device *d) {
    (void)d;
    return 1;
}
buf dev_alloc(device *d, size_t count, const float *init) {
    if (d->used >= 2304) return NULL;
    float *p = NULL;
    if (posix_memalign((void **)&p, 64, count * 4)) return NULL;
    d->allocations[d->used++] = p;
    if (init) memcpy(p, init, count * 4);
    return p;
}
buf dev_weight(device *d, size_t count, const uint16_t *src) {
    float *out = dev_alloc(d, count, NULL);
    if (out)
        for (size_t i = 0; i < count; i++) {
            uint32_t bits = (uint32_t)src[i] << 16;
            memcpy(out + i, &bits, 4);
        }
    return out;
}
void dev_write(device *d, buf y, const float *x, size_t n) {
    (void)d;
    memcpy(y, x, n * 4);
}
void dev_read(device *d, float *y, buf x, size_t n) {
    (void)d;
    memcpy(y, x, n * 4);
}
void linear(device *d, buf y, buf x, buf w, int m, int n, int k) {
    (void)d;
    if (m == 1)
        cblas_sgemv(CblasRowMajor, CblasNoTrans, n, k, 1, w, k, x, 1, 0, y, 1);
    else
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1, x, k, w, k, 0, y, n);
}
void embedding(device *d, buf y, buf table, int token) {
    (void)d;
    memcpy(y, (float *)table + token * DEC, DEC * 4);
}
int top_token(device *d, buf logits) {
    (void)d;
    float *v = logits;
    int best = 0;
    for (int i = 1; i < VOCAB; i++)
        if (v[i] > v[best]) best = i;
    return isfinite(v[best]) ? best : -1;
}

static float sigmoid(float x) {
    return 1 / (1 + expf(-x));
}
static void attend(float *out, const float *q, const float *k, const float *v, int rows, int keys,
                   int dim, int kvheads, float *s) {
    int width = dim * 8, stride = kvheads * dim;
    for (int h = 0; h < 8; h++) {
        int kv = h * kvheads / 8 * dim;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, keys, dim, 1 / sqrtf(dim),
                    q + h * dim, width, k + kv, stride, 0, s, keys);
        for (int i = 0; i < rows; i++) {
            float *p = s + i * keys, mx = p[0], sum = 0;
            for (int j = 1; j < keys; j++)
                if (p[j] > mx) mx = p[j];
            for (int j = 0; j < keys; j++) sum += (p[j] = expf(p[j] - mx));
            for (int j = 0; j < keys; j++) p[j] /= sum;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, dim, keys, 1, s, keys, v + kv,
                    stride, 0, out + h * dim, width);
    }
}
void launch(device *d, enum operation op, buf dst, buf src, buf weight, buf extra, int n, int p,
            int q, int r) {
    float *y = dst, *a = src, *b = weight, *c = extra;
    switch (op) {
    case BIAS:
    case BIAS_SILU:
        for (int i = 0; i < n; i++) {
            float x = a[i] + b[i % p];
            y[i] = op == BIAS ? x : x * sigmoid(x);
        }
        break;
    case RESIDUAL:
        for (int i = 0; i < n; i++) y[i] += (a[i] + (r ? b[i % p] : 0)) * (q ? .5f : 1);
        break;
    case SILU_GATE:
        for (int i = 0; i < n; i++) y[i] = a[i] * sigmoid(a[i]) * b[i];
        break;
    case GLU:
        for (int i = 0; i < n; i++) {
            int j = i / p * (2 * p) + i % p;
            y[i] = (a[j] + b[i % p]) * sigmoid(a[j + p] + b[i % p + p]);
        }
        break;
    case DEPTH:
        for (int i = 0; i < n; i++) {
            float s = c[i % p];
            for (int j = 0; j < 9; j++) {
                int k = i + (j - 4) * p;
                if (k >= 0 && k < n) s += a[k] * b[(i % p) * 9 + j];
            }
            y[i] = s * sigmoid(s);
        }
        break;
    case SUBSAMPLE:
        /* HWC storage. The first layer has a single input channel. */
        for (int i = 0; i < n; i++) {
            int ch = i % 256, t = i / 256 / (q / 2), f = i / 256 % (q / 2);
            float s = c[ch];
            for (int u = 0; u < 3; u++)
                for (int v = 0; v < 3; v++) {
                    int h = t * 2 + u - 1, w = f * 2 + v - 1;
                    if (h >= 0 && h < p && w >= 0 && w < q)
                        s += a[(h * q + w) * r + (r == 1 ? 0 : ch)] * b[ch * 9 + u * 3 + v];
                }
            y[i] = r == 1 ? s * sigmoid(s) : s;
        }
        break;
    case TRANSPOSE:
        for (int i = 0; i < n; i++) y[i] = a[(i / 4096) * 4096 + (i % 16) * 256 + (i / 16) % 256];
        break;
    case NORM:
        for (int i = 0; i < n; i++) {
            float s = 0;
            for (int j = 0; j < p; j++) {
                float z = a[i * p + j];
                s += z * z;
            }
            float scale = 1 / sqrtf(s / p + 2.44140625e-10f);
            for (int j = 0; j < p; j++) y[i * p + j] = a[i * p + j] * scale * b[j];
        }
        break;
    case ROPE:
        for (int t = 0; t < n / q; t++)
            for (int j = 0; j < p / 2; j++) {
                float theta = (t + r) * powf(1e4f, -2.f * j / p);
                float co = cosf(theta), si = sinf(theta);
                for (int h = 0; h < q; h++) {
                    int i = (t * q + h) * p + j;
                    float x = a[i], z = a[i + p / 2];
                    y[i] = x * co - z * si;
                    y[i + p / 2] = z * co + x * si;
                }
            }
        break;
    case ATTENTION:
        attend(y, a, b, c, n, p, q, r, d->scores);
        break;
    case CACHE:
        memcpy(y + p, a, n * 4);
        break;
    case WINDOW:
        for (int i = 0; i < n; i++) {
            int t = i / (p * 5) + (i % 5 - 2) * r;
            y[i] = t < 0 || t >= q ? 0 : a[t * p + (i / 5) % p];
        }
        break;
    case ADD_SUB:
        for (int i = 0; i < n; i++) y[i] += a[(i / 2048) * 256 + i % 256] + b[i % 2048];
        break;
    case GELU:
        for (int i = 0; i < n; i++) {
            float x = a[i] + b[i % 256];
            y[i] = .5f * x * (1 + erff(x * .7071067811865475f));
        }
        break;
    case GROUP_NORM: {
        double sum = 0, sq = 0;
        for (int i = 0; i < n; i++) sum += a[i];
        float mean = sum / n;
        for (int i = 0; i < n; i++) {
            float z = a[i] - mean;
            sq += z * z;
        }
        float scale = 1 / sqrtf(sq / n + 1e-5f);
        for (int i = 0; i < n; i++) y[i] = (a[i] - mean) * scale * b[i % 256] + c[i % 256];
        break;
    }
    default:
        abort();
    }
}

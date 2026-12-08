/* Backend interface. Activations use contiguous row-major float32. Only
 * dense weights have backend-specific storage. All sizes are in elements. */
#ifndef BACKEND_H
#define BACKEND_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct device device;
typedef void *buf;

device *dev_open(int threads);
void dev_close(device *d);
void dev_weights_done(device *d); /* release any upload-only storage */
int dev_sync(device *d);
buf dev_alloc(device *d, size_t count, const float *init);
/* per_token marks decoder matrices used at each generation step. */
buf dev_weight(device *d, size_t count, const uint16_t *bf16, int per_token);
void dev_write(device *d, buf dest, const float *src, size_t count);
void dev_read(device *d, float *dest, buf src, size_t count);
void linear(device *d, buf y, buf x, buf weight, int rows, int out, int in);
void embedding(device *d, buf y, int row, buf table, int token);
int top_token(device *d, buf logits);
/* On a cache miss the caller records the ordinary decoder step. A failed
 * capture disables graphs and requests one immediate eager retry. */
int dev_replay(device *d, int token, int pos, int frames);
int dev_commit(device *d);

/* Small operations use the same argument layout on all three GPUs. */
#include "ops.h"
void launch(device *d, enum operation op, buf y, buf a, buf b, buf c, int n, int p, int q, int r);
#ifdef __cplusplus
}
#endif
#endif

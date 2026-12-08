/* Direct reader for the two released BF16 safetensors checkpoints.
 * Never interprets metadata as executable code. Every tensor used by the
 * graph is checked for its exact dimensions, dtype and byte range. */
#include "internal.h"
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const char *p, *end;
} json;
typedef struct {
    char name[192];
    size_t off, bytes;
    int shape[4], rank, bf16;
} tensor;
typedef struct {
    tensor t[2048];
    int count, bad;
    const unsigned char *data;
    size_t size;
    device *dev;
} checkpoint;

static void ws(json *j) {
    while (j->p < j->end && isspace((unsigned char)*j->p)) j->p++;
}
static int take(json *j, char c) {
    ws(j);
    if (j->p == j->end || *j->p != c) return 0;
    j->p++;
    return 1;
}
static int number(json *j, size_t *out) {
    ws(j);
    size_t n = 0;
    const char *p = j->p;
    while (j->p < j->end && *j->p >= '0' && *j->p <= '9') {
        unsigned digit = *j->p++ - '0';
        if (n > (SIZE_MAX - digit) / 10) return 0;
        n = n * 10 + digit;
    }
    *out = n;
    return p != j->p;
}
static int string(json *j, char *out, size_t cap) {
    if (!take(j, '"')) return 0;
    size_t n = 0;
    while (j->p < j->end) {
        unsigned char c = *j->p++;
        if (c == '"') {
            if (out) out[n] = 0;
            return 1;
        }
        if (c < 32) return 0;
        if (c == '\\') {
            if (j->p == j->end) return 0;
            c = *j->p++;
            if (c == 'u') {
                if (j->end - j->p < 4) return 0;
                unsigned v = 0;
                for (int i = 0; i < 4; i++) {
                    int h = (unsigned char)*j->p++;
                    if (!isxdigit(h)) return 0;
                    v = v * 16 + (isdigit(h) ? h - '0' : tolower(h) - 'a' + 10);
                }
                if (!v || (v >= 0xd800 && v <= 0xdfff)) return 0;
                if (out && n + 3 >= cap) return 0;
                if (v >= 2048) {
                    if (out) out[n++] = (char)(0xe0 | (v >> 12));
                    if (out) out[n++] = (char)(0x80 | ((v >> 6) & 63));
                } else if (v >= 128 && out)
                    out[n++] = (char)(0xc0 | (v >> 6));
                c = v < 128 ? v : (0x80 | (v & 63));
            } else {
                const char *esc = "\"\\/bfnrt";
                const char *s = c ? strchr(esc, c) : NULL;
                if (!s) return 0;
                c = "\"\\/\b\f\n\r\t"[s - esc];
            }
        }
        if (out) {
            if (n + 1 >= cap) return 0;
            out[n++] = c;
        }
    }
    return 0;
}
static int skip(json *j, int depth) {
    if (depth > 32) return 0;
    ws(j);
    if (j->p == j->end) return 0;
    if (*j->p == '"') return string(j, NULL, 0);
    int obj = *j->p == '{';
    if (obj || *j->p == '[') {
        j->p++;
        char end = obj ? '}' : ']';
        if (take(j, end)) return 1;
        do {
            if (obj && (!string(j, NULL, 0) || !take(j, ':'))) return 0;
            if (!skip(j, depth + 1)) return 0;
        } while (take(j, ','));
        return take(j, end);
    }
    const char *p = j->p;
    while (j->p < j->end && !strchr(",}] \t\r\n", *j->p)) j->p++;
    return j->p > p;
}
static int field(json *j, const char *name) {
    char key[128];
    if (!take(j, '{')) return 0;
    do {
        if (!string(j, key, sizeof key) || !take(j, ':')) return 0;
        if (!strcmp(key, name)) return 1;
        if (!skip(j, 0)) return 0;
    } while (take(j, ','));
    return 0;
}
static int vocabulary(cohere_ctx *ctx, json j) {
    if (!field(&j, "model") || !field(&j, "vocab") || !take(&j, '{')) return 0;
    int count = 0;
    do {
        char word[1024];
        size_t id;
        if (!string(&j, word, sizeof word) || !take(&j, ':') || !number(&j, &id) || id >= VOCAB ||
            ctx->vocab[id])
            return 0;
        /* SentencePiece's U+2581 is a space except at the beginning. */
        char *to = word;
        for (char *p = word; *p;) {
            if (!strncmp(p, "▁", 3)) {
                *to++ = ' ';
                p += 3;
            } else
                *to++ = *p++;
        }
        *to = 0;
        if (!(ctx->vocab[id] = strdup(word))) return 0;
        count++;
    } while (take(&j, ','));
    return take(&j, '}') && count == VOCAB && !strcmp(ctx->vocab[13764], " ") &&
           !strcmp(ctx->vocab[3], "<|endoftext|>") && !strcmp(ctx->vocab[221], "<|verbatim|>") &&
           !strcmp(ctx->vocab[222], "<|clean|>");
}
static int header(checkpoint *f, json j) {
    if (!take(&j, '{')) return 0;
    do {
        char name[192];
        if (!string(&j, name, sizeof name) || !take(&j, ':')) return 0;
        if (!strcmp(name, "__metadata__")) {
            if (!skip(&j, 0)) return 0;
            continue;
        }
        if (f->count >= 2048 || !take(&j, '{')) return 0;
        tensor *t = &f->t[f->count++];
        strcpy(t->name, name);
        unsigned seen = 0;
        do {
            char key[64], type[16];
            if (!string(&j, key, sizeof key) || !take(&j, ':')) return 0;
            if (!strcmp(key, "dtype")) {
                if (!string(&j, type, sizeof type)) return 0;
                t->bf16 = !strcmp(type, "BF16");
                seen |= 1;
            } else if (!strcmp(key, "shape")) {
                if (!take(&j, '[')) return 0;
                if (!take(&j, ']')) {
                    do {
                        size_t n;
                        if (t->rank >= 4 || !number(&j, &n) || n > INT32_MAX) return 0;
                        t->shape[t->rank++] = (int)n;
                    } while (take(&j, ','));
                    if (!take(&j, ']')) return 0;
                }
                seen |= 2;
            } else if (!strcmp(key, "data_offsets")) {
                size_t end;
                if (!take(&j, '[') || !number(&j, &t->off) || !take(&j, ',') || !number(&j, &end) ||
                    !take(&j, ']') || end < t->off || end > f->size || (t->off & 1))
                    return 0;
                t->bytes = end - t->off;
                seen |= 4;
            } else
                return 0;
        } while (take(&j, ','));
        if (!take(&j, '}') || seen != 7) return 0;
    } while (take(&j, ','));
    return take(&j, '}');
}
static tensor *find(checkpoint *f, const char *name) {
    for (int i = 0; i < f->count; i++)
        if (!strcmp(f->t[i].name, name)) return f->t + i;
    return NULL;
}
static float unpack(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float x;
    memcpy(&x, &bits, 4);
    return x;
}
static const uint16_t *get(checkpoint *f, const char *base, const char *suffix, int a, int b, int c,
                           int d) {
    if (f->bad) return NULL;
    char name[256];
    snprintf(name, sizeof name, "%s%s", base, suffix);
    tensor *t = find(f, name);
    int shape[4] = {a, b, c, d};
    int rank = d ? 4 : c ? 3 : b ? 2 : 1;
    size_t count = 1;
    for (int k = 0; k < rank; k++) count *= shape[k];
    if (!t || !t->bf16 || t->rank != rank || memcmp(shape, t->shape, sizeof shape) ||
        t->bytes != count * 2) {
        fprintf(stderr, "Missing or invalid tensor: %s\n", name);
        f->bad = 1;
        return NULL;
    }
    return (const uint16_t *)(f->data + t->off);
}
static buf upload(checkpoint *f, const float *p, size_t n) {
    buf b = dev_alloc(f->dev, n, p);
    if (!b) f->bad = 1;
    return b;
}
static buf vector(checkpoint *f, const char *base, const char *key, int n) {
    const uint16_t *v = get(f, base, key, n, 0, 0, 0);
    if (!v) return NULL;
    float tmp[4096];
    for (int i = 0; i < n; i++) tmp[i] = unpack(v[i]);
    return upload(f, tmp, n);
}
/* Audio projections operate on whole frames. Decoder projections also
 * serve the single-token path and may use a different CPU weight layout. */
enum matrix_kind { LINEAR, TOKEN_LINEAR, POINTWISE_1D, POINTWISE_2D };
static buf matrix(checkpoint *f, const char *base, const char *key, int n, int k,
                  enum matrix_kind kind) {
    const uint16_t *w =
        get(f, base, key, n, k, kind == POINTWISE_1D || kind == POINTWISE_2D, kind == POINTWISE_2D);
    if (!w) return NULL;
    buf b = dev_weight(f->dev, (size_t)n * k, w, kind == TOKEN_LINEAR);
    if (!b) f->bad = 1;
    return b;
}
static affine dense(checkpoint *f, const char *base, const char *key, int n, int k,
                    enum matrix_kind kind, int bias) {
    char path[192];
    snprintf(path, sizeof path, "%s%s", base, key);
    affine t;
    t.w = matrix(f, path, ".weight", n, k, kind);
    t.b = bias ? vector(f, path, ".bias", n) : NULL;
    return t;
}
static feedforward mlp(checkpoint *f, const char *base, int w, int encoder) {
    enum matrix_kind kind = encoder ? LINEAR : TOKEN_LINEAR;
    feedforward ff;
    ff.gate = dense(f, base, ".gate_proj", 3 * w, w, kind, encoder);
    ff.up = dense(f, base, ".up_proj", 3 * w, w, kind, encoder);
    ff.down = dense(f, base, ".down_proj", w, 3 * w, kind, encoder);
    ff.norm = NULL;
    return ff;
}
static attention attn(checkpoint *f, const char *base, int w, int encoder, int kv) {
    enum matrix_kind kind = encoder ? LINEAR : TOKEN_LINEAR;
    /* Only the decoder self-attention K/V grow one token at a time. */
    enum matrix_kind keys = !encoder && kv == KV ? TOKEN_LINEAR : LINEAR;
    attention a = {0};
    a.q = matrix(f, base, encoder ? ".linear_q.weight" : ".q_proj.weight", w, w, kind);
    a.k = matrix(f, base, encoder ? ".linear_k.weight" : ".k_proj.weight", kv, w, keys);
    a.v = matrix(f, base, encoder ? ".linear_v.weight" : ".v_proj.weight", kv, w, keys);
    a.qn = vector(f, base, ".q_norm.weight", w / 8);
    a.kn = vector(f, base, ".k_norm.weight", w / 8);
    a.out = dense(f, base, encoder ? ".linear_out" : ".o_proj", w, w, kind, encoder);
    return a;
}
static void depthwise(checkpoint *f, enc_layer *l, const char *path, int w) {
    /* Fold BatchNorm into the per-channel kernel once at load time. */
    const uint16_t *dw = get(f, path, ".depthwise_conv.weight", w, 1, 9, 0);
    const uint16_t *b = get(f, path, ".depthwise_conv.bias", w, 0, 0, 0);
    const uint16_t *mu = get(f, path, ".batch_norm.running_mean", w, 0, 0, 0);
    const uint16_t *var = get(f, path, ".batch_norm.running_var", w, 0, 0, 0);
    const uint16_t *gain = get(f, path, ".batch_norm.weight", w, 0, 0, 0);
    const uint16_t *bias = get(f, path, ".batch_norm.bias", w, 0, 0, 0);
    if (f->bad) return;
    float kernel[1280 * 9], offset[1280];
    for (int i = 0; i < w; i++) {
        float s = unpack(gain[i]) / sqrtf(unpack(var[i]) + 1e-5f);
        offset[i] = (unpack(b[i]) - unpack(mu[i])) * s + unpack(bias[i]);
        for (int j = 0; j < 9; j++) kernel[i * 9 + j] = s * unpack(dw[i * 9 + j]);
    }
    l->dw = upload(f, kernel, w * 9);
    l->bias = upload(f, offset, w);
}
static int bind_weights(checkpoint *f, cohere_ctx *m) {
    tensor *norm = find(f, "encoder.final_norm.weight");
    if (!norm || (norm->shape[0] != 768 && norm->shape[0] != 1280)) return 0;
    int w = m->width = norm->shape[0];
    m->nenc = w == 768 ? 24 : 48;
    m->ndec = w == 768 ? 4 : 8;
    char path[96], base[64];
    for (int i = 0; i < 7; i++) {
        if (i == 1 || i == 4) continue;
        snprintf(path, sizeof path, "encoder.pre_encode.conv.%d", i);
        if (i == 3 || i == 6)
            m->conv[i] = dense(f, path, "", 256, 256, POINTWISE_2D, 1);
        else {
            const uint16_t *v = get(f, path, ".weight", 256, 1, 3, 3);
            if (!v) return 0;
            float tmp[256 * 9];
            for (int j = 0; j < 256 * 9; j++) tmp[j] = unpack(v[j]);
            m->conv[i].w = upload(f, tmp, 256 * 9);
            m->conv[i].b = vector(f, path, ".bias", 256);
        }
    }
    m->sub = dense(f, "encoder.pre_encode.out", "", w, 4096, LINEAR, 1);
    m->enc_norm = vector(f, "encoder.final_norm", ".weight", w);
    for (int i = 0; i < m->nenc && !f->bad; i++) {
        enc_layer *l = m->enc + i;
        snprintf(base, sizeof base, "encoder.layers.%d", i);
        for (int j = 0; j < 2; j++) {
            snprintf(path, sizeof path, "%s.feed_forward%d", base, j + 1);
            l->ff[j] = mlp(f, path, w, 1);
            l->ff[j].norm =
                vector(f, base, j ? ".norm_feed_forward2.weight" : ".norm_feed_forward1.weight", w);
        }
        snprintf(path, sizeof path, "%s.self_attn", base);
        l->self = attn(f, path, w, 1, w);
        l->self.norm = vector(f, base, ".norm_self_att.weight", w);
        l->norm = vector(f, base, ".norm_conv.weight", w);
        snprintf(path, sizeof path, "%s.conv", base);
        l->pw1 = dense(f, path, ".pointwise_conv1", 2 * w, w, POINTWISE_1D, 1);
        l->pw2 = dense(f, path, ".pointwise_conv2", w, w, POINTWISE_1D, 1);
        depthwise(f, l, path, w);
    }
    const char *decoder = "transf_decoder._decoder";
    m->bridge = matrix(f, decoder, ".encoder_bridge.weight", DEC, w, LINEAR);
    m->embedding =
        matrix(f, decoder, ".embedding.token_embedding.weight", VOCAB, DEC, TOKEN_LINEAR);
    m->dec_norm = vector(f, decoder, ".final_norm.weight", DEC);
    for (int i = 0; i < m->ndec && !f->bad; i++) {
        dec_layer *l = m->dec + i;
        snprintf(base, sizeof base, "%s.layers.%d", decoder, i);
        snprintf(path, sizeof path, "%s.self_attention", base);
        l->self = attn(f, path, DEC, 0, KV);
        l->self.norm = vector(f, base, ".self_norm.weight", DEC);
        snprintf(path, sizeof path, "%s.cross_attention", base);
        l->cross = attn(f, path, DEC, 0, DEC);
        l->cross.norm = vector(f, base, ".cross_norm.weight", DEC);
        snprintf(path, sizeof path, "%s.ffn", base);
        l->ff = mlp(f, path, DEC, 0);
        l->ff.norm = vector(f, base, ".ffn_norm.weight", DEC);
    }
    return !f->bad;
}
static void *mapfile(const char *dir, const char *name, size_t *size) {
    char path[4096];
    if (snprintf(path, sizeof path, "%s/%s", dir, name) >= (int)sizeof path) return NULL;
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror(path);
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) || st.st_size < 8 || !S_ISREG(st.st_mode)) {
        close(fd);
        return NULL;
    }
    *size = (size_t)st.st_size;
    void *p = mmap(NULL, *size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    return p == MAP_FAILED ? NULL : p;
}
static int alignment_vocab(timing *h, json j) {
    if (!bpe_init(h) || !field(&j, "model")) return 0;
    json merges = j;
    if (!field(&j, "vocab") || !take(&j, '{')) return 0;
    do {
        char word[256];
        size_t id;
        if (!string(&j, word, sizeof word) || !take(&j, ':') || !number(&j, &id) || id > BLANK ||
            !bpe_token(h, word, (int)id))
            return 0;
    } while (take(&j, ','));
    if (!take(&j, '}') || !field(&merges, "merges") || !take(&merges, '[')) return 0;
    int rank = 0;
    do {
        char a[256], b[256];
        if (!take(&merges, '[') || !string(&merges, a, sizeof a) || !take(&merges, ',') ||
            !string(&merges, b, sizeof b) || !take(&merges, ']') || !bpe_merge(h, a, b, rank++))
            return 0;
    } while (take(&merges, ','));
    return take(&merges, ']') && rank == 21107;
}

/* The Metal GEMM tiles need complete output columns. Only the two output
 * classifiers have ragged widths, so zero-pad their weights at load time. */
static buf classifier(checkpoint *f, const char *path, int n, int pad, int k, float *bias) {
    const uint16_t *src = get(f, path, ".weight", n, k, 1, 0);
    const uint16_t *b = get(f, path, ".bias", n, 0, 0, 0);
    if (!src || !b) return NULL;
    for (int i = 0; i < n; i++) bias[i] = unpack(b[i]);
    uint16_t *weights = calloc((size_t)pad * k, sizeof(uint16_t));
    if (!weights) {
        f->bad = 1;
        return NULL;
    }
    memcpy(weights, src, (size_t)n * k * 2);
    buf w = dev_weight(f->dev, (size_t)pad * k, weights, 0);
    free(weights);
    if (!w) f->bad = 1;
    return w;
}
static buf conv5(checkpoint *f, const char *path, int k) {
    const uint16_t *w = get(f, path, ".weight", 256, k, 5, 0);
    if (!w) return NULL;
    buf dst = dev_weight(f->dev, (size_t)256 * k * 5, w, 0);
    if (!dst) f->bad = 1;
    return dst;
}
static int load_heads(checkpoint *f, cohere_ctx *m) {
    timing *h = m->times;
    h->ctc = classifier(f, "aux_ctc.heads.8.net.1", BLANK + 1, CTC_PAD, m->width, h->ctc_bias);
    const char *base = "aux_ctc.boundary_head";
    h->enc = matrix(f, base, ".enc_proj.weight", 256, m->width, LINEAR);
    h->mel = conv5(f, "aux_ctc.boundary_head.mel_proj", 128);
    const uint16_t *sub = get(f, base, ".sub", 8, 256, 0, 0);
    const uint16_t *e = get(f, base, ".enc_proj.bias", 256, 0, 0, 0);
    const uint16_t *v = get(f, base, ".mel_proj.bias", 256, 0, 0, 0);
    if (f->bad) return 0;
    float tmp[2048];
    for (int i = 0; i < 2048; i++)
        tmp[i] = unpack(sub[i]) + unpack(e[i % 256]) + unpack(v[i % 256]);
    h->sub = upload(f, tmp, 2048);
    for (int i = 0; i < 4; i++) {
        char path[128], conv[144];
        snprintf(path, sizeof path, "%s.blocks.%d", base, i);
        h->norm[i] = vector(f, path, ".norm.weight", 256);
        h->offset[i] = vector(f, path, ".norm.bias", 256);
        snprintf(conv, sizeof conv, "%s.conv", path);
        h->conv[i].w = conv5(f, conv, 256);
        h->conv[i].b = vector(f, conv, ".bias", 256);
        h->point[i] = dense(f, path, ".pw", 256, 256, POINTWISE_1D, 1);
    }
    h->classifier = classifier(f, "aux_ctc.boundary_head.out", 2, 32, 256, h->out_bias);
    return !f->bad;
}

int load_checkpoint(cohere_ctx *m, const char *dir) {
    size_t len;
    const char *p = mapfile(dir, "tokenizer.json", &len);
    if (!p) return 0;
    int ok = vocabulary(m, (json){p, p + len});
    munmap((void *)p, len);
    if (!ok) {
        fprintf(stderr, "Invalid tokenizer\n");
        return 0;
    }
    if (m->times) {
        p = mapfile(dir, "alignment_tokenizer/tokenizer.json", &len);
        if (!p) return 0;
        ok = alignment_vocab(m->times, (json){p, p + len});
        munmap((void *)p, len);
        if (!ok) {
            fprintf(stderr, "Invalid alignment tokenizer\n");
            return 0;
        }
    }
    p = mapfile(dir, "model.safetensors", &len);
    if (!p) return 0;
    checkpoint *f = calloc(1, sizeof *f);
    uint64_t h;
    memcpy(&h, p, 8);
    ok = 0;
    if (f && h <= len - 8 && !(h & 1) && h <= 16777216) {
        f->data = (const unsigned char *)p + 8 + h;
        f->size = len - 8 - h;
        f->dev = m->dev;
        ok = header(f, (json){p + 8, p + 8 + h}) && bind_weights(f, m) &&
             (!m->times || load_heads(f, m));
    }
    free(f);
    munmap((void *)p, len);
    return ok;
}

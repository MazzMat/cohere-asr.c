/* PCM input, resampling, and the Transcribe 2 log-mel frontend. */
#include "internal.h"
#include <math.h>
#include <string.h>

#define PI 3.14159265358979323846
static unsigned u16(const unsigned char *p) {
    return p[0] + 256u * p[1];
}
static uint32_t u32(const unsigned char *p) {
    return u16(p) + (u16(p + 2) << 16);
}

static float *resample(float *x, size_t n, int rate, size_t *count) {
    if (rate == RATE) {
        *count = n;
        return x;
    }
    size_t m = (uint64_t)n * RATE / rate;
    float *out = m ? malloc(m * sizeof(float)) : NULL;
    if (out) {
        /* Hann-windowed sinc, keeping 16 lobes at the lower sample rate. */
        double cutoff = fmin(1.0, (double)RATE / rate);
        int radius = (int)ceil(16 / cutoff);
        for (size_t i = 0; i < m; i++) {
            double at = (double)i * rate / RATE, sum = 0, weight = 0;
            for (int64_t j = (int64_t)at - radius + 1; j <= (int64_t)at + radius; j++) {
                if (j < 0 || (size_t)j >= n) continue;
                double z = PI * (at - j) * cutoff;
                double w = (fabs(z) < 1e-10 ? 1 : sin(z) / z) * (1 + cos(z / 16));
                sum += w * x[j];
                weight += w;
            }
            out[i] = (float)(sum / weight);
        }
        *count = m;
    }
    free(x);
    return out;
}
static float *parse_audio(const unsigned char *data, size_t len, int raw, size_t *count) {
    const unsigned char *pcm = NULL;
    size_t bytes = 0;
    unsigned channels = 0, rate = 0;
    if (len >= 12 && !memcmp(data, "RIFF", 4) && !memcmp(data + 8, "WAVE", 4)) {
        for (size_t pos = 12; len - pos >= 8;) {
            const unsigned char *tag = data + pos, *p = tag + 8;
            size_t size = u32(tag + 4);
            pos += 8;
            /* ffmpeg sets the length to UINT32_MAX on nonseekable pipes. */
            if (size == UINT32_MAX && !memcmp(tag, "data", 4)) size = len - pos;
            if (size > len - pos) return NULL;
            if (!memcmp(tag, "fmt ", 4)) {
                if (size < 16 || u16(p) != 1 || u16(p + 14) != 16) return NULL;
                channels = u16(p + 2);
                rate = u32(p + 4);
            } else if (!memcmp(tag, "data", 4)) {
                pcm = p;
                bytes = size;
            }
            pos += size;
            if (pos < len) pos += size & 1;
        }
    } else if (raw && !(len >= 4 && !memcmp(data, "RIFF", 4))) {
        channels = 1;
        rate = RATE;
        pcm = data;
        bytes = len;
    }
    if (!pcm || !bytes || channels < 1 || channels > 64 || rate < 1000 || rate > 384000 ||
        bytes % (channels * 2))
        return NULL;
    size_t n = bytes / (channels * 2);
    float *x = malloc(n * sizeof(float));
    if (!x) return NULL;
    for (size_t i = 0; i < n; i++) {
        int sum = 0;
        for (unsigned j = 0; j < channels; j++, pcm += 2) sum += (int16_t)u16(pcm);
        x[i] = sum / (32768.0f * channels);
    }
    return resample(x, n, rate, count);
}
float *cohere_read_audio(const char *path, size_t *count) {
    if (!count) return NULL;
    *count = 0;
    FILE *f = path ? fopen(path, "rb") : stdin;
    if (!f) {
        perror(path);
        return NULL;
    }
    size_t len = 0, cap = 65536;
    unsigned char *data = malloc(cap);
    float *out = NULL;
    while (data) {
        size_t got = fread(data + len, 1, cap - len, f);
        if (!got) {
            if (!ferror(f)) out = parse_audio(data, len, !path, count);
            break;
        }
        len += got;
        if (len == cap) {
            if (cap >= ((size_t)1 << 32)) break;
            unsigned char *more = realloc(data, cap *= 2);
            if (!more) break;
            data = more;
        }
    }
    free(data);
    if (path) fclose(f);
    return out;
}

/* Length-seeded MT19937 and groups of eight Box-Muller pairs, as in the
 * CPU feature extractor. Generating noise before pre-emphasis matters on
 * recordings with long silent regions. */
typedef struct {
    uint32_t s[624];
    int next;
} mt;
static float uniform(mt *g) {
    int i = g->next;
    uint32_t y = (g->s[i] & 0x80000000u) | (g->s[(i + 1) % 624] & 0x7fffffffu);
    y = g->s[i] = g->s[(i + 397) % 624] ^ (y >> 1) ^ ((0u - (y & 1)) & 0x9908b0dfu);
    g->next = (i + 1) % 624;
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return (y & 0xffffff) * 0x1p-24f;
}
static void preemphasis(float *x, const float *pcm, int n) {
    mt g = {{(uint32_t)n}, 0};
    for (int i = 1; i < 624; i++) {
        uint32_t a = g.s[i - 1];
        g.s[i] = 1812433253u * (a ^ (a >> 30)) + i;
    }
    for (int i = 0; i < n; i++) x[i] = uniform(&g);
    for (int i = 0; i < n; i += 16) {
        int start = i;
        if (i + 16 > n) {
            start = n - 16;
            for (int j = start; j < n; j++) x[j] = uniform(&g);
        }
        for (int j = start; j < start + 8; j++) {
            float mag = sqrtf(-2 * logf(1 - x[j])) * 1e-5f;
            float theta = (float)(2 * PI) * x[j + 8];
            x[j] = pcm[j] + mag * cosf(theta);
            x[j + 8] = pcm[j + 8] + mag * sinf(theta);
        }
    }
    for (int i = n - 1; i > 0; i--) x[i] -= .97f * x[i - 1];
}

static double mel_hz(double m) {
    return m < 15 ? m * (200.0 / 3) : 1000 * exp((m - 15) * log(6.4) / 27);
}
static void fft(float *re, float *im, const float *cs, const float *sn) {
    /* Bit-reversed input, decimation in time. */
    for (int s = 1; s < 512; s *= 2) {
        for (int i = 0; i < 512; i += 2 * s)
            for (int j = 0; j < s; j++) {
                int k = j * 256 / s, a = i + j, b = a + s;
                float r = re[b] * cs[k] - im[b] * sn[k], t = re[b] * sn[k] + im[b] * cs[k];
                re[b] = re[a] - r;
                im[b] = im[a] - t;
                re[a] += r;
                im[a] += t;
            }
    }
}
void log_mel(float *features, const float *pcm, int n) {
    int frames = n / 160;
    /* The trailing region is scratch provided by the caller. */
    float *x = features + MAX_FRAMES * BANDS;
    preemphasis(x, pcm, n);
    float cs[256], sn[256], window[400], filters[BANDS][257];
    int lo[BANDS], hi[BANDS], reverse[512];
    for (int i = 0; i < 256; i++) {
        cs[i] = cos(-2 * PI * i / 512);
        sn[i] = sin(-2 * PI * i / 512);
    }
    for (int i = 0; i < 400; i++) window[i] = .5 - .5 * cos(2 * PI * i / 399);
    reverse[0] = 0;
    for (int i = 1; i < 512; i++) reverse[i] = (reverse[i >> 1] >> 1) | ((i & 1) << 8);
    double step = (15 + 27 * log(8) / log(6.4)) / (BANDS + 1);
    for (int b = 0; b < BANDS; b++) {
        double left = mel_hz(b * step), mid = mel_hz((b + 1) * step),
               right = mel_hz((b + 2) * step);
        lo[b] = (int)ceil(left * 512 / RATE);
        hi[b] = (int)fmin(256, floor(right * 512 / RATE));
        for (int j = lo[b]; j <= hi[b]; j++) {
            double hz = j * (RATE / 512.0);
            filters[b][j] =
                fmax(0, fmin((hz - left) / (mid - left), (right - hz) / (right - mid))) * 2 /
                (right - left);
        }
    }
    for (int t = 0; t < frames; t++) {
        float re[512] = {0}, im[512] = {0};
        for (int j = 0; j < 400; j++) {
            int k = t * 160 + j - 200;
            if (k >= 0 && k < n) re[reverse[j + 56]] = x[k] * window[j];
        }
        fft(re, im, cs, sn);
        for (int j = 0; j <= 256; j++) re[j] = re[j] * re[j] + im[j] * im[j];
        for (int b = 0; b < BANDS; b++) {
            float power = 0;
            for (int j = lo[b]; j <= hi[b]; j++) power += filters[b][j] * re[j];
            features[t * BANDS + b] = logf(power + 0x1p-24f);
        }
    }
    for (int b = 0; b < BANDS; b++) {
        double sum = 0, var = 0;
        for (int t = 0; t < frames; t++) sum += features[t * BANDS + b];
        float mean = sum / frames;
        for (int t = 0; t < frames; t++) {
            float v = features[t * BANDS + b] - mean;
            var += v * v;
        }
        float scale = 1 / (sqrt(var / (frames - 1)) + 1e-5);
        for (int t = 0; t < frames; t++)
            features[t * BANDS + b] = (features[t * BANDS + b] - mean) * scale;
    }
}

/* Streaming stdin is deliberately limited to the native sample rate. */
static int discard(size_t bytes) {
    unsigned char tmp[4096];
    while (bytes) {
        size_t n = bytes > sizeof tmp ? sizeof tmp : bytes;
        if (fread(tmp, 1, n, stdin) != n) return 0;
        bytes -= n;
    }
    return 1;
}
int stdin_start(pcm_input *in) {
    unsigned char h[16];
    in->remaining = SIZE_MAX;
    in->prefix = fread(in->first, 1, 4, stdin);
    if (in->prefix < 4 || memcmp(in->first, "RIFF", 4)) return in->prefix != 0;
    in->prefix = 0;
    if (fread(h, 1, 8, stdin) != 8 || memcmp(h + 4, "WAVE", 4)) return 0;
    int format = 0;
    while (fread(h, 1, 8, stdin) == 8) {
        size_t n = u32(h + 4);
        if (!memcmp(h, "data", 4)) {
            if (n != UINT32_MAX) in->remaining = n;
            return format;
        }
        if (!memcmp(h, "fmt ", 4)) {
            if (n < 16 || fread(h, 1, 16, stdin) != 16 || u16(h) != 1 || u16(h + 2) != 1 ||
                u32(h + 4) != RATE || u16(h + 14) != 16)
                return 0;
            format = 1;
            n -= 16;
        }
        if (!discard(n + (n & 1))) return 0;
    }
    return 0;
}
size_t stdin_reader(float *pcm, size_t capacity, void *arg) {
    pcm_input *in = arg;
    unsigned char data[16384];
    size_t n = capacity * 2;
    if (n > sizeof data) n = sizeof data;
    if (n > in->remaining) n = in->remaining;
    if (in->prefix > n) return SIZE_MAX;
    memcpy(data, in->first, in->prefix);
    size_t bytes = in->prefix + fread(data + in->prefix, 1, n - in->prefix, stdin);
    in->prefix = 0;
    if (ferror(stdin) || (bytes & 1) || (in->remaining != SIZE_MAX && bytes != n)) return SIZE_MAX;
    if (in->remaining != SIZE_MAX) in->remaining -= bytes;
    for (size_t i = 0; i < bytes / 2; i++) pcm[i] = (int16_t)u16(data + i * 2) / 32768.f;
    return bytes / 2;
}

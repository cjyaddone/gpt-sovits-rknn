// Single-sequence V5 S1 decode for Cortex-A76. Prefill and sampling stay in PyTorch.
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { WIDTH = 512, HEAD = 32, HEADS = 16, HIDDEN = 2048, LAYERS = 24 };

typedef struct {
    const int8_t *weights;
    const float *scales, *bias;
} Matrix;

typedef struct {
    Matrix qkv, output, up, down;
    const float *gain1, *offset1, *gain2, *offset2;
    float eps1, eps2;
} Layer;

// Each thread packs the same small activation vector, then consumes disjoint rows.
static void project(Matrix matrix, const float *x, int inputs, float *out, int rows, int relu) {
    int8_t packed[HIDDEN];
    float peak = 1e-12f;
    for (int i = 0; i < inputs; ++i) peak = fmaxf(peak, fabsf(x[i]));
    float scale = peak / 127.0f;
    for (int i = 0; i < inputs; ++i) packed[i] = (int8_t)lrintf(x[i] / scale);
    #pragma omp for schedule(static)
    for (int row = 0; row < rows; ++row) {
        const int8_t *w = matrix.weights + row * inputs;
        int32x4_t a = vdupq_n_s32(0), b = a, c = a, d = a;
        for (int col = 0; col < inputs; col += 64) {
            a = vdotq_s32(a, vld1q_s8(w+col), vld1q_s8(packed+col));
            b = vdotq_s32(b, vld1q_s8(w+col+16), vld1q_s8(packed+col+16));
            c = vdotq_s32(c, vld1q_s8(w+col+32), vld1q_s8(packed+col+32));
            d = vdotq_s32(d, vld1q_s8(w+col+48), vld1q_s8(packed+col+48));
        }
        int dot = vaddvq_s32(vaddq_s32(vaddq_s32(a,b), vaddq_s32(c,d)));
        float value = matrix.bias[row] + dot * scale * matrix.scales[row];
        out[row] = relu ? fmaxf(0, value) : value;
    }
}

static void normalize(float *x, const float *delta, const float *gain, const float *bias, float epsilon) {
    float sum = 0, square = 0;
    for (int i = 0; i < WIDTH; ++i) {
        x[i] += delta[i];
        sum += x[i];
    }
    float mean = sum / WIDTH;
    for (int i = 0; i < WIDTH; ++i) square += (x[i]-mean) * (x[i]-mean);
    float inv = 1 / sqrtf(square / WIDTH + epsilon);
    for (int i = 0; i < WIDTH; ++i) x[i] = (x[i]-mean) * inv * gain[i] + bias[i];
}

static void attend(const float *q, const float *k, const float *v, int count, float *out) {
    float scores[count];
    float max_score = -INFINITY;
    for (int t = 0; t < count; ++t) {
        float32x4_t acc = vdupq_n_f32(0);
        for (int j = 0; j < HEAD; j += 4)
            acc = vfmaq_f32(acc, vld1q_f32(q+j), vld1q_f32(k+t*WIDTH+j));
        scores[t] = vaddvq_f32(acc) / sqrtf(HEAD);
        max_score = fmaxf(max_score, scores[t]);
    }
    float total = 0;
    memset(out, 0, HEAD * sizeof(float));
    for (int t = 0; t < count; ++t) {
        float prob = expf(scores[t] - max_score);
        total += prob;
        for (int j = 0; j < HEAD; ++j) out[j] += prob * v[t*WIDTH+j];
    }
    for (int j = 0; j < HEAD; ++j) out[j] /= total;
}

int ar_decode(const Layer *layers, float *x, float *cache, int capacity, int pos, int threads) {
    if (pos < 0 || pos >= capacity || capacity > 4096 || threads < 1 || threads > 4) return -1;
    float qkv[3*WIDTH], attention[WIDTH], delta[WIDTH], hidden[HIDDEN];
    #pragma omp parallel num_threads(threads)
    {
        for (int i = 0; i < LAYERS; ++i) {
            const Layer *layer = layers+i;
            project(layer->qkv, x, WIDTH, qkv, 3*WIDTH, 0);
            float *keys = cache + 2*i*capacity*WIDTH;
            float *values = keys + capacity*WIDTH;
            #pragma omp for schedule(static)
            for (int h = 0; h < HEADS; ++h) {
                int offset = h * HEAD;
                memcpy(keys+pos*WIDTH+offset, qkv+WIDTH+offset, HEAD*sizeof(float));
                memcpy(values+pos*WIDTH+offset, qkv+2*WIDTH+offset, HEAD*sizeof(float));
                attend(qkv+offset, keys+offset, values+offset, pos+1, attention+offset);
            }
            project(layer->output, attention, WIDTH, delta, WIDTH, 0);
            #pragma omp single
            normalize(x, delta, layer->gain1, layer->offset1, layer->eps1);
            project(layer->up, x, WIDTH, hidden, HIDDEN, 1);
            project(layer->down, hidden, HIDDEN, delta, WIDTH, 0);
            #pragma omp single
            normalize(x, delta, layer->gain2, layer->offset2, layer->eps2);
        }
    }
    return 0;
}

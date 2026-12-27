// Benchmark persistent native FP16 I/O for the exported S1 decode graph.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "rknn_api.h"

typedef struct {
    rknn_tensor_attr attr;
    rknn_tensor_mem *mem;
} BoundTensor;

static void check(int rc, const char *stage) {
    if (rc != RKNN_SUCC) {
        fprintf(stderr, "%s returned %d\n", stage, rc);
        exit(EXIT_FAILURE);
    }
}

static double now_ms(void) {
    struct timespec tick;
    clock_gettime(CLOCK_MONOTONIC, &tick);
    return tick.tv_sec * 1000.0 + tick.tv_nsec / 1e6;
}

static size_t cache_index(const BoundTensor *tensor, size_t layer, size_t position, size_t channel) {
    const uint32_t *shape = tensor->attr.dims;
    size_t stride = tensor->attr.w_stride ? tensor->attr.w_stride : shape[3];
    return ((layer / shape[4] * shape[2] + position) * stride + channel) * shape[4] + layer % shape[4];
}

static BoundTensor bind_tensor(rknn_context ctx, rknn_query_cmd command, unsigned index) {
    BoundTensor tensor = {.attr.index = index};
    check(rknn_query(ctx, command, &tensor.attr, sizeof(tensor.attr)), "query native attribute");
    if (tensor.attr.type != RKNN_TENSOR_FLOAT16) {
        fprintf(stderr, "Expected FP16 for %s\n", tensor.attr.name);
        exit(EXIT_FAILURE);
    }
    size_t bytes = tensor.attr.size_with_stride ? tensor.attr.size_with_stride : tensor.attr.size;
    tensor.mem = rknn_create_mem(ctx, bytes);
    if (!tensor.mem || !tensor.mem->virt_addr || tensor.mem->size < bytes) {
        fprintf(stderr, "Cannot allocate native buffer for %s\n", tensor.attr.name);
        exit(EXIT_FAILURE);
    }
    memset(tensor.mem->virt_addr, 0, bytes);
    tensor.attr.pass_through = 1;
    check(rknn_set_io_mem(ctx, tensor.mem, &tensor.attr), "rknn_set_io_mem");
    fprintf(stderr, "%s format=%d stride=%u bytes=%zu dims=", tensor.attr.name, tensor.attr.fmt,
            tensor.attr.w_stride, bytes);
    for (unsigned i = 0; i < tensor.attr.n_dims; ++i) {
        fprintf(stderr, "%u ", tensor.attr.dims[i]);
    }
    fputc('\n', stderr);
    return tensor;
}

static FILE *fixture(const char *dir, const char *prefix, const char *name, const char *mode) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/%s%s.f32", dir, prefix, name) >= (int)sizeof(path)) {
        exit(EXIT_FAILURE);
    }
    FILE *file = fopen(path, mode);
    if (!file) {
        perror(path);
        exit(EXIT_FAILURE);
    }
    return file;
}

static void load(const char *dir, BoundTensor *tensor, int cache) {
    size_t n = tensor->attr.n_elems;
    float *data = malloc(n * sizeof(*data));
    FILE *f = fixture(dir, "", tensor->attr.name, "rb");
    if (!data || fread(data, sizeof(*data), n, f) != n || fgetc(f) != EOF) {
        fprintf(stderr, "Wrong fixture size for %s\n", tensor->attr.name);
        exit(EXIT_FAILURE);
    }
    fclose(f);
    _Float16 *native = tensor->mem->virt_addr;
    if (cache) {
        size_t channels = (size_t)tensor->attr.dims[1] * tensor->attr.dims[4];
        size_t rows = tensor->attr.dims[2], cols = tensor->attr.dims[3];
        for (size_t channel = 0; channel < channels; ++channel) {
            for (size_t row = 0; row < rows; ++row) {
                for (size_t col = 0; col < cols; ++col) {
                    native[cache_index(tensor, channel, row, col)] = data[(channel * rows + row) * cols + col];
                }
            }
        }
    } else {
        for (size_t i = 0; i < n; ++i) native[i] = data[i];
    }
    free(data);
}

static void write_output(FILE *f, const BoundTensor *out, size_t layers, size_t width, int cache) {
    const _Float16 *native = out->mem->virt_addr;
    size_t n = cache ? layers * width : width;
    for (size_t i = 0; i < n; ++i) {
        float value = native[cache ? cache_index(out, i / width, 0, i % width) : i];
        if (fwrite(&value, sizeof(value), 1, f) != 1) exit(EXIT_FAILURE);
    }
}

static void save(const char *dir, const char *prefix, const BoundTensor *out, size_t layers, size_t width, int cache) {
    FILE *f = fixture(dir, prefix, out->attr.name, "wb");
    write_output(f, out, layers, width, cache);
    if (fclose(f) != 0) exit(EXIT_FAILURE);
}

static void append(BoundTensor *inputs, const BoundTensor *outputs, size_t layers, size_t width,
                   size_t position, int native_cache) {
    for (size_t layer = 0; layer < layers; ++layer) {
        for (size_t ch = 0; ch < width; ++ch) {
            for (unsigned i = 1; i < 3; ++i) {
                _Float16 *cache = inputs[i].mem->virt_addr;
                const _Float16 *delta = outputs[i].mem->virt_addr;
                size_t index = cache_index(&inputs[i], layer, position, ch);
                if (native_cache) {
                    size_t head = layer * 16 + ch / 32;
                    index = i == 1 ? cache_index(&inputs[i], head, ch % 32, position)
                                   : cache_index(&inputs[i], head, position, ch % 32);
                }
                cache[index] = delta[cache_index(&outputs[i], layer, 0, ch)];
            }
        }
    }
    ((_Float16 *)inputs[3].mem->virt_addr)[position] = 0;
}

enum { S1_LAYERS = 24, S1_WIDTH = 512, S1_HEAD_WIDTH = 32, S1_HEADS = 16 };

typedef struct {
    rknn_context prefill, decode;
    BoundTensor in[4], out[3];
    size_t prefix, capacity, position;
} NativeS1;

void s1_native_close(NativeS1 *s1) {
    if (!s1) return;
    for (unsigned i = 0; i < 4; ++i) {
        if (s1->in[i].mem) rknn_destroy_mem(s1->decode, s1->in[i].mem);
    }
    for (unsigned i = 0; i < 3; ++i) {
        if (s1->out[i].mem) rknn_destroy_mem(s1->decode, s1->out[i].mem);
    }
    if (s1->decode) rknn_destroy(s1->decode);
    if (s1->prefill) rknn_destroy(s1->prefill);
    free(s1);
}

NativeS1 *s1_native_open(const char *prefill, const char *decode, size_t prefix) {
    NativeS1 *s1 = calloc(1, sizeof(*s1));
    if (!s1) return NULL;
    if (rknn_init(&s1->prefill, (void *)prefill, 0, 0, NULL) ||
        rknn_init(&s1->decode, (void *)decode, 0, RKNN_FLAG_DISABLE_FLUSH_INPUT_MEM_CACHE |
                   RKNN_FLAG_DISABLE_FLUSH_OUTPUT_MEM_CACHE, NULL)) goto failed;
    rknn_input_output_num pi = {0}, di = {0};
    rknn_tensor_attr input = {.index = 0};
    if (rknn_query(s1->prefill, RKNN_QUERY_IN_OUT_NUM, &pi, sizeof(pi)) ||
        rknn_query(s1->decode, RKNN_QUERY_IN_OUT_NUM, &di, sizeof(di)) ||
        rknn_query(s1->prefill, RKNN_QUERY_INPUT_ATTR, &input, sizeof(input)) ||
        pi.n_input != 1 || pi.n_output != 3 || di.n_input != 4 || di.n_output != 3 ||
        prefix < 1 || input.n_elems != prefix * S1_WIDTH) goto failed;
    for (unsigned i = 0; i < 4; ++i) s1->in[i] = bind_tensor(s1->decode, RKNN_QUERY_NATIVE_INPUT_ATTR, i);
    for (unsigned i = 0; i < 3; ++i) s1->out[i] = bind_tensor(s1->decode, RKNN_QUERY_NATIVE_OUTPUT_ATTR, i);
    const rknn_tensor_attr *k = &s1->in[1].attr, *v = &s1->in[2].attr;
    s1->capacity = k->dims[3];
    s1->prefix = prefix;
    if (s1->capacity <= prefix || k->n_dims != 5 || v->n_dims != 5 ||
        k->fmt != RKNN_TENSOR_NC1HWC2 || v->fmt != RKNN_TENSOR_NC1HWC2 ||
        k->dims[2] != S1_HEAD_WIDTH || v->dims[3] != S1_HEAD_WIDTH ||
        v->dims[2] != s1->capacity ||
        k->n_elems != S1_LAYERS * s1->capacity * S1_WIDTH || v->n_elems != k->n_elems ||
        s1->in[0].attr.n_elems != S1_WIDTH || s1->in[3].attr.n_elems != s1->capacity ||
        s1->out[0].attr.n_elems != S1_WIDTH) goto failed;
    for (unsigned i = 1; i < 3; ++i) {
        if (s1->out[i].attr.n_dims != 5 || s1->out[i].attr.fmt != RKNN_TENSOR_NC1HWC2 ||
            s1->out[i].attr.n_elems != S1_LAYERS * S1_WIDTH) goto failed;
    }
    return s1;
failed:
    s1_native_close(s1);
    return NULL;
}

static void unpack_hidden(float *out, const _Float16 *in) {
    for (size_t i = 0; i < S1_WIDTH; ++i) out[i] = in[i];
}

// timings are submit, run, read back, fused cast/pack, sync, and release in milliseconds.
int s1_native_prefill(NativeS1 *s1, const float *source, float *hidden, double *timings) {
    rknn_input input = {.index = 0, .buf = (void *)source, .size = s1->prefix * S1_WIDTH * sizeof(float),
                        .type = RKNN_TENSOR_FLOAT32, .fmt = RKNN_TENSOR_NCHW};
    rknn_output outputs[3] = {{.index = 0, .want_float = 1}, {.index = 1, .want_float = 1},
                              {.index = 2, .want_float = 1}};
    double start = now_ms();
    int rc = rknn_inputs_set(s1->prefill, 1, &input);
    double submitted = now_ms();
    if (!rc) rc = rknn_run(s1->prefill, NULL);
    double ran = now_ms();
    if (!rc) rc = rknn_outputs_get(s1->prefill, 3, outputs, NULL);
    if (rc) return rc;
    double readback = now_ms();
    const size_t cache_bytes = s1->prefix * S1_LAYERS * S1_WIDTH * sizeof(float);
    if (outputs[0].size != S1_WIDTH * sizeof(float) || outputs[1].size != cache_bytes ||
        outputs[2].size != cache_bytes) {
        rknn_outputs_release(s1->prefill, 3, outputs);
        return -1;
    }
    memcpy(hidden, outputs[0].buf, S1_WIDTH * sizeof(float));
    for (unsigned i = 1; i < 3; ++i) {
        BoundTensor *tensor = &s1->in[i];
        _Float16 *dest = tensor->mem->virt_addr;
        const float *from = outputs[i].buf;
        memset(dest, 0, tensor->mem->size);
        for (size_t layer = 0; layer < S1_LAYERS; ++layer) {
            for (size_t t = 0; t < s1->prefix; ++t) {
                for (size_t ch = 0; ch < S1_WIDTH; ++ch) {
                    size_t head = layer * S1_HEADS + ch / S1_HEAD_WIDTH;
                    size_t dim = ch % S1_HEAD_WIDTH;
                    size_t dst = i == 1 ? cache_index(tensor, head, dim, t) : cache_index(tensor, head, t, dim);
                    dest[dst] = from[(layer * s1->prefix + t) * S1_WIDTH + ch];
                }
            }
        }
    }
    _Float16 *bias = s1->in[3].mem->virt_addr;
    for (size_t i = 0; i < s1->capacity; ++i) bias[i] = i < s1->prefix ? 0 : -10000;
    double packed = now_ms();
    for (unsigned i = 1; i < 4 && !rc; ++i) rc = rknn_mem_sync(s1->decode, s1->in[i].mem, RKNN_MEMORY_SYNC_TO_DEVICE);
    double synced = now_ms();
    int released = rknn_outputs_release(s1->prefill, 3, outputs);
    double stopped = now_ms();
    double stages[] = {submitted - start, ran - submitted, readback - ran, packed - readback,
                       synced - packed, stopped - synced};
    memcpy(timings, stages, sizeof(stages));
    s1->position = s1->prefix;
    return rc ? rc : released;
}

int s1_native_step(NativeS1 *s1, const float *embedding, float *hidden) {
    if (s1->position < s1->prefix || s1->position >= s1->capacity) return -2;
    _Float16 *vector = s1->in[0].mem->virt_addr;
    for (size_t ch = 0; ch < S1_WIDTH; ++ch) vector[ch] = embedding[ch];
    int rc = rknn_mem_sync(s1->decode, s1->in[0].mem, RKNN_MEMORY_SYNC_TO_DEVICE);
    if (!rc) rc = rknn_run(s1->decode, NULL);
    for (unsigned i = 0; i < 3 && !rc; ++i) rc = rknn_mem_sync(s1->decode, s1->out[i].mem, RKNN_MEMORY_SYNC_FROM_DEVICE);
    if (rc) return rc;
    unpack_hidden(hidden, s1->out[0].mem->virt_addr);
    append(s1->in, s1->out, S1_LAYERS, S1_WIDTH, s1->position++, 1);
    for (unsigned i = 1; i < 4 && !rc; ++i) rc = rknn_mem_sync(s1->decode, s1->in[i].mem, RKNN_MEMORY_SYNC_TO_DEVICE);
    return rc;
}

static int ascending(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void select_shape(rknn_context ctx, unsigned shape_slot) {
    rknn_tensor_attr shapes[4] = {0};
    for (unsigned i = 0; i < 4; ++i) {
        rknn_input_range range = {.index = i};
        check(rknn_query(ctx, RKNN_QUERY_INPUT_DYNAMIC_RANGE, &range, sizeof(range)), "query shape range");
        if (shape_slot >= range.shape_number || range.n_dims > RKNN_MAX_DIMS) exit(EXIT_FAILURE);
        shapes[i].index = i;
        check(rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &shapes[i], sizeof(shapes[i])), "query logical input");
        shapes[i].n_dims = range.n_dims;
        shapes[i].fmt = range.fmt;
        memcpy(shapes[i].dims, range.dyn_range[shape_slot], range.n_dims * sizeof(shapes[i].dims[0]));
    }
    check(rknn_set_input_shapes(ctx, 4, shapes), "rknn_set_input_shapes");
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s DECODE.rknn FIXTURE REPEATS [FIRST_EMPTY_CACHE_POSITION] [--trace] [--shape-slot N]\n", argv[0]);
        return EXIT_FAILURE;
    }
    char *end;
    long repeats = strtol(argv[3], &end, 10);
    if (*end || repeats < 1 || repeats > 100) return EXIT_FAILURE;
    long position = -1;
    int trace = 0;
    long shape_slot = -1;
    for (int n = 4; n < argc; ++n) {
        if (strcmp(argv[n], "--trace") == 0 && !trace) {
            trace = 1;
        } else if (strcmp(argv[n], "--shape-slot") == 0 && shape_slot < 0 && n + 1 < argc) {
            shape_slot = strtol(argv[++n], &end, 10);
            if (*end || shape_slot < 0 || shape_slot >= RKNN_MAX_DYNAMIC_SHAPE_NUM) return EXIT_FAILURE;
        } else if (position < 0) {
            position = strtol(argv[n], &end, 10);
            if (*end || position < 1) return EXIT_FAILURE;
        } else {
            return EXIT_FAILURE;
        }
    }
    if (trace && position < 0) return EXIT_FAILURE;
    rknn_context ctx;
    check(rknn_init(&ctx, argv[1], 0, RKNN_FLAG_DISABLE_FLUSH_INPUT_MEM_CACHE |
                    RKNN_FLAG_DISABLE_FLUSH_OUTPUT_MEM_CACHE, NULL), "rknn_init");
    rknn_input_output_num count;
    check(rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)), "query I/O count");
    if (count.n_input != 4 || count.n_output != 3) return EXIT_FAILURE;
    if (shape_slot >= 0) select_shape(ctx, shape_slot);
    BoundTensor in[4], out[3];
    rknn_query_cmd input_query = shape_slot >= 0 ? RKNN_QUERY_CURRENT_NATIVE_INPUT_ATTR : RKNN_QUERY_NATIVE_INPUT_ATTR;
    rknn_query_cmd output_query = shape_slot >= 0 ? RKNN_QUERY_CURRENT_NATIVE_OUTPUT_ATTR : RKNN_QUERY_NATIVE_OUTPUT_ATTR;
    for (unsigned i = 0; i < 4; ++i) in[i] = bind_tensor(ctx, input_query, i);
    for (unsigned i = 0; i < 3; ++i) out[i] = bind_tensor(ctx, output_query, i);
    int native_cache = in[1].attr.dims[2] == 32 && in[2].attr.dims[3] == 32 &&
                       in[1].attr.dims[3] == in[2].attr.dims[2];
    size_t frames = in[1].attr.dims[native_cache ? 3 : 2];
    size_t width = out[0].attr.n_elems;
    if (!frames || width != 512 || (position >= 0 && (position > (long)frames || repeats > (long)frames - position))) {
        fprintf(stderr, "Unsupported decode shape or insufficient cache capacity\n");
        return EXIT_FAILURE;
    }
    size_t layers = out[1].attr.n_elems / width;
    if (layers != 24) return EXIT_FAILURE;
    for (unsigned i = 1; i < 3; ++i) {
        if (in[i].attr.fmt != RKNN_TENSOR_NC1HWC2 || out[i].attr.fmt != RKNN_TENSOR_NC1HWC2 ||
            in[i].attr.n_dims != 5 || out[i].attr.n_dims != 5 || in[i].attr.n_elems != layers * frames * width ||
            out[i].attr.n_elems != layers * width) {
            fprintf(stderr, "Unsupported native K/V layout\n");
            return EXIT_FAILURE;
        }
    }
    for (unsigned i = 0; i < 4; ++i) {
        load(argv[2], &in[i], i == 1 || i == 2);
        check(rknn_mem_sync(ctx, in[i].mem, RKNN_MEMORY_SYNC_TO_DEVICE), "initial input sync");
    }
    FILE *trace_input = NULL, *trace_out[3] = {0};
    if (trace) {
        trace_input = fixture(argv[2], "trace-", "next", "rb");
        for (unsigned i = 0; i < 3; ++i) trace_out[i] = fixture(argv[2], "trace-", out[i].attr.name, "wb");
    }
    double total[100], update[100], run[100], readback[100];
    for (long n = -1; n < repeats; ++n) {
        float next[512];
        if (trace && n >= 0 && fread(next, sizeof(*next), width, trace_input) != width) return EXIT_FAILURE;
        double start = now_ms();
        if (n >= 0 && position >= 0) {
            append(in, out, layers, width, position++, native_cache);
            for (unsigned i = 1; i < 4; ++i) {
                check(rknn_mem_sync(ctx, in[i].mem, RKNN_MEMORY_SYNC_TO_DEVICE), "cache sync");
            }
        }
        if (trace && n >= 0) {
            _Float16 *embedding = in[0].mem->virt_addr;
            for (size_t ch = 0; ch < width; ++ch) embedding[ch] = next[ch];
            check(rknn_mem_sync(ctx, in[0].mem, RKNN_MEMORY_SYNC_TO_DEVICE), "embedding sync");
        }
        double ready = now_ms();
        check(rknn_run(ctx, NULL), "rknn_run");
        double finished = now_ms();
        for (unsigned i = 0; i < 3; ++i) {
            check(rknn_mem_sync(ctx, out[i].mem, RKNN_MEMORY_SYNC_FROM_DEVICE), "output sync");
            if (n == -1 && position < 0) save(argv[2], "bound-", &out[i], layers, width, i > 0);
        }
        double end_ms = now_ms();
        if (n >= 0) {
            total[n] = end_ms - start;
            update[n] = ready - start;
            run[n] = finished - ready;
            readback[n] = end_ms - finished;
        }
        if (trace) {
            for (unsigned i = 0; i < 3; ++i) write_output(trace_out[i], &out[i], layers, width, i > 0);
        }
    }
    if (trace) {
        if (fgetc(trace_input) != EOF || fclose(trace_input) != 0) return EXIT_FAILURE;
        for (unsigned i = 0; i < 3; ++i) if (fclose(trace_out[i]) != 0) return EXIT_FAILURE;
    }
    if (position >= 0) {
        for (unsigned i = 0; i < 3; ++i) save(argv[2], "bound-advance-", &out[i], layers, width, i > 0);
    }
    qsort(total, repeats, sizeof(double), ascending);
    qsort(update, repeats, sizeof(double), ascending);
    qsort(run, repeats, sizeof(double), ascending);
    qsort(readback, repeats, sizeof(double), ascending);
    long median = (repeats - 1) / 2;
    printf("{\"capacity\":%zu,\"native_attention_layout\":%s,\"cache_updates\":%s,\"repeats\":%ld,\"p50_ms\":%.3f,"
           "\"cache_update_and_sync_p50_ms\":%.3f,\"run_call_p50_ms\":%.3f,\"output_sync_p50_ms\":%.3f}\n",
           frames, native_cache ? "true" : "false", position >= 0 ? "true" : "false", repeats,
           total[median], update[median], run[median],
           readback[median]);
    for (unsigned i = 0; i < 4; ++i) check(rknn_destroy_mem(ctx, in[i].mem), "destroy input");
    for (unsigned i = 0; i < 3; ++i) check(rknn_destroy_mem(ctx, out[i].mem), "destroy output");
    check(rknn_destroy(ctx), "rknn_destroy");
    return EXIT_SUCCESS;
}

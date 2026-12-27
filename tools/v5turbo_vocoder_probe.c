#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "rknn_api.h"

static double stamp_ms(void) {
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return value.tv_sec * 1000.0 + value.tv_nsec / 1e6;
}

int probe_open(const char *path, rknn_context *ctx, uint32_t *inputs, uint32_t *outputs) {
    int status = rknn_init(ctx, (void *)path, 0, 0, NULL);
    if (status) return status;
    rknn_input_output_num io = {0};
    rknn_tensor_attr a = { .index = 0 }, b = { .index = 0 };
    if (rknn_query(*ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) || io.n_input != 1 || io.n_output != 1 ||
        rknn_query(*ctx, RKNN_QUERY_INPUT_ATTR, &a, sizeof(a)) || rknn_query(*ctx, RKNN_QUERY_OUTPUT_ATTR, &b, sizeof(b)))
        return -997;
    *inputs = a.n_elems;
    *outputs = b.n_elems;
    return 0;
}

int probe_run(rknn_context ctx, float *x, uint32_t size, float *y, uint32_t count, double *ms) {
    rknn_input input = {.index = 0, .buf = x, .size = size * sizeof(float),
                       .type = RKNN_TENSOR_FLOAT32, .fmt = RKNN_TENSOR_NCHW};
    double start = stamp_ms();
    int rc = rknn_inputs_set(ctx, 1, &input);
    double submitted = stamp_ms();
    if (!rc) rc = rknn_run(ctx, NULL);
    double ran = stamp_ms();
    if (rc) return rc;
    rknn_output output = {.index = 0, .want_float = 1};
    rc = rknn_outputs_get(ctx, 1, &output, NULL);
    double read = stamp_ms();
    if (rc) return rc;
    if (output.buf && output.size == count * sizeof(float)) memcpy(y, output.buf, output.size);
    else rc = -999;
    int released = rknn_outputs_release(ctx, 1, &output);
    ms[0] = submitted - start;
    ms[1] = ran - submitted;
    ms[2] = read - ran;
    ms[3] = stamp_ms() - read;
    return rc ? rc : released;
}

int probe_close(rknn_context ctx) { return rknn_destroy(ctx); }

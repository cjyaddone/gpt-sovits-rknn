// Static FP16 student decoder. Inputs and returned logits use FP32 on the host.
#include <stdint.h>
#include <string.h>

#include "rknn_api.h"

enum { CODEBOOK = 1024 };

static int open_student(const char *file, rknn_context *context,
                        uint32_t frames, uint32_t width, uint32_t phones) {
    int rc = rknn_init(context, (void *)file, 0, 0, NULL);
    if (rc) return rc;

    rknn_input_output_num io = {0};
    rc = rknn_query(*context, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io));
    uint32_t count = phones ? 4 : 2;
    if (!rc && (io.n_input != count || io.n_output != 1)) rc = -1;
    const char *names[] = {"state", "valid", "text", "text_valid"};
    const uint32_t counts[] = {frames * width, frames, phones * width, phones};
    for (uint32_t i = 0; !rc && i < count; ++i) {
        rknn_tensor_attr attr = {.index = i};
        rc = rknn_query(*context, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr));
        if (!rc && (strcmp(attr.name, names[i]) || attr.n_elems != counts[i])) rc = -2;
    }
    if (rc) rknn_destroy(*context);
    return rc;
}

int student_open(const char *file, rknn_context *context, uint32_t frames, uint32_t width) {
    return open_student(file, context, frames, width, 0);
}

int student_cross_open(const char *file, rknn_context *context,
                       uint32_t frames, uint32_t width, uint32_t phones) {
    return phones ? open_student(file, context, frames, width, phones) : -1;
}

static rknn_input input(uint32_t index, float *data, uint32_t elements) {
    return (rknn_input){.index = index, .buf = data, .size = elements * sizeof(float),
                        .type = RKNN_TENSOR_FLOAT32, .fmt = RKNN_TENSOR_NCHW};
}

static int run_student(rknn_context context, uint32_t count, rknn_input *inputs, float *logits, uint32_t frames) {
    int rc = rknn_inputs_set(context, count, inputs);
    if (!rc) rc = rknn_run(context, NULL);
    rknn_output output = {.index = 0, .want_float = 1};
    if (!rc) rc = rknn_outputs_get(context, 1, &output, NULL);
    if (rc) return rc;
    size_t bytes = frames * CODEBOOK * sizeof(float);
    rc = output.buf && output.size == bytes ? 0 : -3;
    if (!rc) memcpy(logits, output.buf, bytes);
    int released = rknn_outputs_release(context, 1, &output);
    return rc ? rc : released;
}

int student_run(rknn_context context, float *state, float *valid, float *logits,
                uint32_t frames, uint32_t width) {
    rknn_input inputs[] = {input(0, state, frames * width), input(1, valid, frames)};
    return run_student(context, 2, inputs, logits, frames);
}

int student_cross_run(rknn_context context, float *state, float *valid,
                      float *text, float *text_valid, float *logits,
                      uint32_t frames, uint32_t width, uint32_t phones) {
    rknn_input inputs[] = {input(0, state, frames * width), input(1, valid, frames),
                           input(2, text, phones * width), input(3, text_valid, phones)};
    return run_student(context, 4, inputs, logits, frames);
}

int student_close(rknn_context context) {
    return rknn_destroy(context);
}

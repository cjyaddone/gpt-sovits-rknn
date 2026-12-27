// Run the exported S1 tensor graph with the RKNN C Runtime.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "rknn_api.h"

static void check(int status, const char *stage) {
    if (status != RKNN_SUCC) {
        fprintf(stderr, "%s returned %d\n", stage, status);
        exit(EXIT_FAILURE);
    }
}

static double now_ms(void) {
    struct timespec tick;
    clock_gettime(CLOCK_MONOTONIC, &tick);
    return tick.tv_sec * 1000.0 + tick.tv_nsec / 1e6;
}

static FILE *tensor_file(const char *dir, const char *prefix, const char *name, const char *mode) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/%s%s.f32", dir, prefix, name) >= (int)sizeof(path)) {
        fprintf(stderr, "Tensor path is too long\n");
        exit(EXIT_FAILURE);
    }
    FILE *file = fopen(path, mode);
    if (!file) {
        perror(path);
        exit(EXIT_FAILURE);
    }
    return file;
}

static int ascending(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

int s1_open_decode(const char *model, rknn_context *context) {
    return rknn_init(context, (void *)model, 0, 0, NULL);
}

int s1_close_decode(rknn_context context) {
    return rknn_destroy(context);
}

int s1_run_decode(rknn_context context, void *const *in, const uint32_t *in_sizes,
                  void *const *out, const uint32_t *out_sizes) {
    rknn_input inputs[4] = {0};
    rknn_output outputs[3] = {0};
    for (uint32_t i = 0; i < 4; ++i) {
        inputs[i] = (rknn_input){.index = i, .buf = in[i], .size = in_sizes[i],
                                 .type = RKNN_TENSOR_FLOAT32, .fmt = RKNN_TENSOR_NCHW};
    }
    for (uint32_t i = 0; i < 3; ++i) {
        outputs[i] = (rknn_output){.index = i, .buf = out[i], .size = out_sizes[i],
                                   .is_prealloc = 1, .want_float = 1};
    }
    int status = rknn_inputs_set(context, 4, inputs);
    if (status == RKNN_SUCC) {
        status = rknn_run(context, NULL);
    }
    if (status == RKNN_SUCC) {
        status = rknn_outputs_get(context, 3, outputs, NULL);
    }
    if (status == RKNN_SUCC) {
        status = rknn_outputs_release(context, 3, outputs);
    }
    return status;
}

int main(int argc, char **argv) {
    int profile = 0;
    int nhwc = 0;
    if (argc < 4 || argc > 6) {
        fprintf(stderr, "Usage: %s MODEL.rknn TENSOR_DIR REPEATS [--profile] [--nhwc]\n", argv[0]);
        return EXIT_FAILURE;
    }
    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--profile") == 0) profile = 1;
        else if (strcmp(argv[i], "--nhwc") == 0) nhwc = 1;
        else return EXIT_FAILURE;
    }
    char *end;
    long repeats = strtol(argv[3], &end, 10);
    if (*end || repeats < 1 || repeats > 1000) {
        fprintf(stderr, "Invalid repeat count\n");
        return EXIT_FAILURE;
    }
    rknn_context context;
    double start = now_ms();
    check(rknn_init(&context, argv[1], 0, profile ? RKNN_FLAG_COLLECT_PERF_MASK : 0, NULL), "rknn_init");
    double init_ms = now_ms() - start;
    rknn_sdk_version sdk = {0};
    check(rknn_query(context, RKNN_QUERY_SDK_VERSION, &sdk, sizeof(sdk)), "query SDK");
    rknn_input_output_num count;
    check(rknn_query(context, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)), "query I/O count");
    if ((count.n_input != 1 && count.n_input != 4) || count.n_output != 3) {
        fprintf(stderr, "Expected prefill or decode S1 graph\n");
        return EXIT_FAILURE;
    }
    const char *input_names[] = {"embedded", "history_keys", "history_values", "history_bias"};
    const char *output_names[] = {"hidden", "keys", "values"};
    rknn_input inputs[4] = {0};
    unsigned long long submitted_bytes = 0;
    for (uint32_t i = 0; i < count.n_input; ++i) {
        rknn_tensor_attr attr = {.index = i};
        check(rknn_query(context, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)), "query input");
        size_t bytes = (size_t)attr.n_elems * sizeof(float);
        void *data = malloc(bytes);
        if (!data || bytes > UINT32_MAX || strcmp(input_names[i], attr.name)) {
            fprintf(stderr, "Unexpected input %u: %s\n", i, attr.name);
            return EXIT_FAILURE;
        }
        FILE *file = tensor_file(argv[2], "", input_names[i], "rb");
        if (fread(data, 1, bytes, file) != bytes || fgetc(file) != EOF || ferror(file)) {
            fprintf(stderr, "Unexpected input size for %s\n", input_names[i]);
            return EXIT_FAILURE;
        }
        fclose(file);
        rknn_tensor_format format = RKNN_TENSOR_NCHW;
        if (nhwc && attr.n_dims == 4 && attr.fmt == RKNN_TENSOR_NHWC) {
            size_t planes = (size_t)attr.dims[1] * attr.dims[2];
            size_t channels = attr.dims[3];
            if (attr.dims[0] != 1 || planes * channels != attr.n_elems) {
                fprintf(stderr, "Unsupported NHWC fixture layout\n");
                return EXIT_FAILURE;
            }
            float *packed = malloc(bytes);
            if (!packed) return EXIT_FAILURE;
            const float *logical = data;
            for (size_t pixel = 0; pixel < planes; ++pixel) {
                for (size_t ch = 0; ch < channels; ++ch) {
                    packed[pixel * channels + ch] = logical[ch * planes + pixel];
                }
            }
            free(data);
            data = packed;
            format = RKNN_TENSOR_NHWC;
        }
        inputs[i] = (rknn_input){.index = i, .buf = data, .size = bytes,
                                 .type = RKNN_TENSOR_FLOAT32, .fmt = format};
        submitted_bytes += bytes;
    }
    rknn_tensor_attr output_attr[3] = {0};
    unsigned long long readback_bytes = 0;
    for (uint32_t i = 0; i < count.n_output; ++i) {
        output_attr[i].index = i;
        check(rknn_query(context, RKNN_QUERY_OUTPUT_ATTR, &output_attr[i], sizeof(output_attr[i])), "query output");
        fprintf(stderr, "output %u %s %u elements\n", i, output_attr[i].name, output_attr[i].n_elems);
        readback_bytes += (unsigned long long)output_attr[i].n_elems * sizeof(float);
    }
    double elapsed[1000], input_ms[1000], run_ms[1000], output_ms[1000], perf_ms[1000];
    size_t perf_count = 0;
    for (long trial = -1; trial < repeats; ++trial) {
        rknn_output outputs[3] = {{.index = 0, .want_float = 1},
                                  {.index = 1, .want_float = 1},
                                  {.index = 2, .want_float = 1}};
        start = now_ms();
        check(rknn_inputs_set(context, count.n_input, inputs), "inputs_set");
        double submitted = now_ms();
        if (profile && trial == -1) {
            fprintf(stderr, "Profiling warm-up reached rknn_run\n");
        }
        check(rknn_run(context, NULL), "rknn_run");
        double ran = now_ms();
        if (profile && trial == -1) {
            fprintf(stderr, "Profiling warm-up reached rknn_outputs_get\n");
        }
        check(rknn_outputs_get(context, 3, outputs, NULL), "outputs_get");
        if (trial == -1 && !profile) {
            for (uint32_t i = 0; i < count.n_output; ++i) {
                size_t bytes = (size_t)output_attr[i].n_elems * sizeof(float);
                if (!outputs[i].buf || outputs[i].size != bytes) {
                    fprintf(stderr, "Unexpected output byte count\n");
                    return EXIT_FAILURE;
                }
                FILE *file = tensor_file(argv[2], "board-", output_names[i], "wb");
                size_t written = fwrite(outputs[i].buf, 1, bytes, file);
                if (fclose(file) != 0 || written != bytes) {
                    fprintf(stderr, "Writing output %s failed\n", output_names[i]);
                    return EXIT_FAILURE;
                }
            }
        }
        check(rknn_outputs_release(context, 3, outputs), "outputs_release");
        if (trial >= 0) {
            double ended = now_ms();
            elapsed[trial] = ended - start;
            input_ms[trial] = submitted - start;
            run_ms[trial] = ran - submitted;
            output_ms[trial] = ended - ran;
            rknn_perf_run perf = {0};
            if (rknn_query(context, RKNN_QUERY_PERF_RUN, &perf, sizeof(perf)) == RKNN_SUCC && perf.run_duration > 0) {
                perf_ms[perf_count++] = perf.run_duration / 1000.0;
            }
        }
    }
    if (profile) {
        fprintf(stderr, "Querying RKNN_QUERY_PERF_DETAIL\n");
        rknn_perf_detail detail = {0};
        check(rknn_query(context, RKNN_QUERY_PERF_DETAIL, &detail, sizeof(detail)), "query performance detail");
        fwrite(detail.perf_data, 1, detail.data_len, stderr);
    }
    qsort(elapsed, repeats, sizeof(elapsed[0]), ascending);
    qsort(input_ms, repeats, sizeof(input_ms[0]), ascending);
    qsort(run_ms, repeats, sizeof(run_ms[0]), ascending);
    qsort(output_ms, repeats, sizeof(output_ms[0]), ascending);
    qsort(perf_ms, perf_count, sizeof(perf_ms[0]), ascending);
    long median = (repeats - 1) / 2;
    printf("{\"sdk\":\"%.*s\",\"driver\":\"%.*s\",\"init_ms\":%.3f,\"p50_ms\":%.3f,"
           "\"min_ms\":%.3f,\"max_ms\":%.3f,\"repeats\":%ld,\"fp32_input_bytes\":%llu,"
           "\"fp32_output_bytes\":%llu,\"inputs_set_p50_ms\":%.3f,\"run_call_p50_ms\":%.3f,"
           "\"outputs_get_and_release_p50_ms\":%.3f,\"profile_enabled\":%s,\"perf_run_samples\":%zu",
           256, sdk.api_version, 256, sdk.drv_version, init_ms, elapsed[median],
           elapsed[0], elapsed[repeats - 1], repeats, submitted_bytes, readback_bytes,
           input_ms[median], run_ms[median], output_ms[median], profile ? "true" : "false", perf_count);
    if (perf_count) {
        printf(",\"perf_run_p50_ms\":%.3f", perf_ms[(perf_count - 1) / 2]);
    }
    printf("}\n");
    check(rknn_destroy(context), "rknn_destroy");
    for (uint32_t i = 0; i < count.n_input; ++i) {
        free(inputs[i].buf);
    }
    return EXIT_SUCCESS;
}

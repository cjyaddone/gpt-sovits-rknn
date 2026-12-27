// RK3588 vocoder verification using the RKNN C API and an FP32 fixture.
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "rknn_api.h"

static bool rknn_ok(const char *name, int status) {
    if (status == RKNN_SUCC) {
        return true;
    }
    fprintf(stderr, "%s failed (%d)\n", name, status);
    return false;
}

static bool read_tensor(const char *path, float *values, size_t count) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return false;
    }
    bool ok = fread(values, sizeof(*values), count, file) == count && fgetc(file) == EOF && !ferror(file);
    fclose(file);
    if (!ok) {
        fprintf(stderr, "%s must contain exactly %zu FP32 samples\n", path, count);
    }
    return ok;
}

static double now_ms(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec * 1000.0 + time.tv_nsec / 1e6;
}

static bool write_pcm(const char *path, const float *pcm, size_t count) {
    FILE *file = fopen(path, "wb");
    if (!file) {
        perror(path);
        return false;
    }
    bool ok = fwrite(pcm, sizeof(*pcm), count, file) == count;
    if (fclose(file) != 0 || !ok) {
        fprintf(stderr, "Failed to write %zu PCM samples to %s\n", count, path);
        return false;
    }
    return true;
}

static int ascending(const void *a, const void *b) {
    double left = *(const double *)a;
    double right = *(const double *)b;
    return (left > right) - (left < right);
}

static double percentile(const double *sorted, size_t count, double fraction) {
    return sorted[(size_t)ceil(count * fraction) - 1];
}

static bool validate_output(const rknn_output *output, const float *reference, size_t count,
                            double *max_abs, double *rmse, double *reference_rms) {
    if (!output->buf || output->size != count * sizeof(float)) {
        fprintf(stderr, "Unexpected RKNN output size: %u bytes\n", output->size);
        return false;
    }
    const float *pcm = output->buf;
    double squared_error = 0.0;
    double squared_reference = 0.0;
    *max_abs = 0.0;
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(pcm[i]) || !isfinite(reference[i])) {
            fprintf(stderr, "Non-finite sample at %zu\n", i);
            return false;
        }
        double error = (double)pcm[i] - reference[i];
        *max_abs = fmax(*max_abs, fabs(error));
        squared_error += error * error;
        squared_reference += (double)reference[i] * reference[i];
    }
    *rmse = sqrt(squared_error / count);
    *reference_rms = sqrt(squared_reference / count);
    return true;
}

static bool measure(rknn_context context, rknn_input *input, const float *reference, size_t samples,
                    size_t repeats, double *wall_ms, double *npu_ms, size_t *npu_count,
                    double *max_abs, double *rmse, double *reference_rms, const char *pcm_path) {
    const size_t warmups = 3;
    for (size_t i = 0; i < warmups + repeats; ++i) {
        rknn_output output = {.want_float = 1};
        double start = now_ms();
        if (!rknn_ok("rknn_inputs_set", rknn_inputs_set(context, 1, input)) ||
            !rknn_ok("rknn_run", rknn_run(context, NULL)) ||
            !rknn_ok("rknn_outputs_get", rknn_outputs_get(context, 1, &output, NULL))) {
            return false;
        }
        double elapsed = now_ms() - start;

        bool valid = true;
        if (i == 0) {
            valid = validate_output(&output, reference, samples, max_abs, rmse, reference_rms);
            if (valid && pcm_path) {
                valid = write_pcm(pcm_path, output.buf, samples);
            }
        }
        if (i >= warmups) {
            wall_ms[i - warmups] = elapsed;
            rknn_perf_run perf = {0};
            if (rknn_query(context, RKNN_QUERY_PERF_RUN, &perf, sizeof(perf)) == RKNN_SUCC &&
                perf.run_duration > 0) {
                npu_ms[(*npu_count)++] = perf.run_duration / 1000.0;
            }
        }
        if (!rknn_ok("rknn_outputs_release", rknn_outputs_release(context, 1, &output)) || !valid) {
            return false;
        }
    }
    return true;
}

int main(int argc, char **argv) {
    if (argc < 5 || argc > 8) {
        fprintf(stderr, "Usage: %s MODEL.rknn MEL.f32 REFERENCE-PCM.f32 REPEATS [--profile] [--pcm OUTPUT.f32]\n", argv[0]);
        return EXIT_FAILURE;
    }
    bool profile = false;
    const char *pcm_path = NULL;
    for (int i = 5; i < argc; ++i) {
        if (strcmp(argv[i], "--profile") == 0 && !profile) {
            profile = true;
        } else if (strcmp(argv[i], "--pcm") == 0 && !pcm_path && i + 1 < argc) {
            pcm_path = argv[++i];
        } else {
            fprintf(stderr, "Invalid option: %s\n", argv[i]);
            return EXIT_FAILURE;
        }
    }
    char *end;
    errno = 0;
    long repeats = strtol(argv[4], &end, 10);
    if (errno || end == argv[4] || *end || repeats < 1 || repeats > 10000) {
        fprintf(stderr, "REPEATS must be an integer from 1 to 10000\n");
        return EXIT_FAILURE;
    }
    rknn_context context = 0;
    uint32_t flags = profile ? RKNN_FLAG_COLLECT_PERF_MASK : 0;
    if (!rknn_ok("rknn_init", rknn_init(&context, argv[1], 0, flags, NULL))) {
        return EXIT_FAILURE;
    }

    int result = EXIT_FAILURE;
    float *mel = NULL;
    float *reference = NULL;
    double *wall_ms = NULL;
    double *npu_ms = NULL;
    rknn_sdk_version sdk = {0};
    if (rknn_query(context, RKNN_QUERY_SDK_VERSION, &sdk, sizeof(sdk)) == RKNN_SUCC) {
        fprintf(stderr, "RKNN API: %.*s; driver: %.*s\n", 256, sdk.api_version, 256, sdk.drv_version);
    }
    rknn_input_output_num io = {0};
    rknn_tensor_attr input_attr = {.index = 0};
    rknn_tensor_attr output_attr = {.index = 0};
    if (!rknn_ok("query I/O count", rknn_query(context, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io))) ||
        io.n_input != 1 || io.n_output != 1 ||
        !rknn_ok("query input", rknn_query(context, RKNN_QUERY_INPUT_ATTR, &input_attr, sizeof(input_attr))) ||
        !rknn_ok("query output", rknn_query(context, RKNN_QUERY_OUTPUT_ATTR, &output_attr, sizeof(output_attr)))) {
        goto cleanup;
    }
    if (input_attr.n_dims != 3 || input_attr.dims[0] != 1 || input_attr.dims[1] != 100 ||
        input_attr.n_elems != 100 * (size_t)input_attr.dims[2] ||
        output_attr.n_dims != 3 || output_attr.dims[0] != 1 || output_attr.dims[1] != 1 ||
        !input_attr.dims[2] || output_attr.n_elems != 480 * (size_t)input_attr.dims[2] ||
        output_attr.dims[2] != output_attr.n_elems || input_attr.n_elems > UINT32_MAX / sizeof(float)) {
        fprintf(stderr, "Expected [1, 100, T] input and [1, 1, 480*T] output\n");
        goto cleanup;
    }
    mel = malloc(input_attr.n_elems * sizeof(*mel));
    reference = malloc(output_attr.n_elems * sizeof(*reference));
    wall_ms = malloc(repeats * sizeof(*wall_ms));
    npu_ms = malloc(repeats * sizeof(*npu_ms));
    if (!mel || !reference || !wall_ms || !npu_ms) {
        fprintf(stderr, "Tensor allocation failed\n");
        goto cleanup;
    }
    if (!read_tensor(argv[2], mel, input_attr.n_elems) || !read_tensor(argv[3], reference, output_attr.n_elems)) {
        goto cleanup;
    }

    rknn_input input = {.index = 0, .buf = mel, .size = input_attr.n_elems * sizeof(*mel),
                        .type = RKNN_TENSOR_FLOAT32, .fmt = RKNN_TENSOR_NCHW};
    double max_abs, rmse, reference_rms;
    size_t npu_count = 0;
    if (!measure(context, &input, reference, output_attr.n_elems, repeats, wall_ms, npu_ms, &npu_count,
                 &max_abs, &rmse, &reference_rms, pcm_path)) {
        goto cleanup;
    }
    if (profile) {
        rknn_perf_detail detail = {0};
        if (!rknn_ok("query performance detail", rknn_query(context, RKNN_QUERY_PERF_DETAIL, &detail, sizeof(detail)))) {
            goto cleanup;
        }
        fwrite(detail.perf_data, 1, detail.data_len, stderr);
        fputc('\n', stderr);
    }
    qsort(wall_ms, repeats, sizeof(*wall_ms), ascending);
    double p50 = percentile(wall_ms, repeats, 0.50);
    printf("{\"backend\":\"rk3588_c\",\"mel_frames\":%u,\"output_samples\":%u,\"repeats\":%ld,\"profile\":%s,"
           "\"max_abs\":%.9g,\"rmse\":%.9g,\"reference_rms\":%.9g,\"relative_rmse\":",
           input_attr.dims[2], output_attr.n_elems, repeats, profile ? "true" : "false", max_abs, rmse, reference_rms);
    if (reference_rms > 0) {
        printf("%.9g", rmse / reference_rms);
    } else {
        printf("null");
    }
    printf(",\"latency_ms\":{\"p50\":%.6f,\"p95\":%.6f},\"rtf_p50\":%.8f",
           p50, percentile(wall_ms, repeats, 0.95), p50 / 1000.0 / (output_attr.n_elems / 48000.0));
    if (npu_count) {
        qsort(npu_ms, npu_count, sizeof(*npu_ms), ascending);
        printf(",\"rknn_run_ms\":{\"p50\":%.6f,\"p95\":%.6f,\"samples\":%zu}",
               percentile(npu_ms, npu_count, 0.50), percentile(npu_ms, npu_count, 0.95), npu_count);
    }
    printf("}\n");
    result = EXIT_SUCCESS;

cleanup:
    rknn_destroy(context);
    free(mel);
    free(reference);
    free(wall_ms);
    free(npu_ms);
    return result;
}

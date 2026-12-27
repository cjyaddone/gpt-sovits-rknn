// Replay V5 Turbo DiT steps through one fixed-shape RKNN context.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "rknn_api.h"

#ifndef V5_DIT_FRAMES
#define V5_DIT_FRAMES 512
#endif

enum { FRAMES = V5_DIT_FRAMES, MEL = 100, WIDTH = 1024, STEPS = 4 };

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

static void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static void check(int status, const char *operation) {
    if (status != RKNN_SUCC) {
        fprintf(stderr, "%s failed (%d)\n", operation, status);
        exit(EXIT_FAILURE);
    }
}

static float *read_tensor(const char *directory, const char *name, size_t count) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/%s.f32", directory, name) >= (int)sizeof(path)) {
        fail("Fixture path is too long");
    }
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        exit(EXIT_FAILURE);
    }
    float *data = malloc(count * sizeof(*data));
    if (!data || fread(data, sizeof(*data), count, file) != count || fgetc(file) != EOF || ferror(file)) {
        fprintf(stderr, "Could not read %zu floats from %s\n", count, path);
        exit(EXIT_FAILURE);
    }
    fclose(file);
    return data;
}

static double relative_rmse(const float *actual, const float *reference, size_t size) {
    double squared_error = 0;
    double squared_reference = 0;
    for (size_t i = 0; i < size; ++i) {
        if (!isfinite(actual[i]) || !isfinite(reference[i])) {
            fail("Non-finite tensor value");
        }
        double delta = (double)actual[i] - reference[i];
        squared_error += delta * delta;
        squared_reference += (double)reference[i] * reference[i];
    }
    return sqrt(squared_error / fmax(squared_reference, 1e-30));
}

static void write_tensor(const char *path, const float *data, size_t count) {
    FILE *file = fopen(path, "wb");
    if (!file) {
        perror(path);
        exit(EXIT_FAILURE);
    }
    if (fwrite(data, sizeof(*data), count, file) != count || fclose(file)) {
        fail("Could not save final target Mel");
    }
}

static int ascending(const void *a, const void *b) {
    double left = *(const double *)a;
    double right = *(const double *)b;
    return (left > right) - (left < right);
}

static int probe_block(const char *model, const char *directory) {
    size_t hidden_size = FRAMES * WIDTH;
    float *hidden = read_tensor(directory, "hidden", hidden_size);
    float *time = read_tensor(directory, "time_embedding", WIDTH);
    float *expected = read_tensor(directory, "expected", hidden_size);
    rknn_input inputs[] = {
        {.index = 0, .buf = hidden, .size = hidden_size * sizeof(*hidden),
         .type = RKNN_TENSOR_FLOAT32, .fmt = RKNN_TENSOR_NCHW},
        {.index = 1, .buf = time, .size = WIDTH * sizeof(*time),
         .type = RKNN_TENSOR_FLOAT32, .fmt = RKNN_TENSOR_NCHW},
    };
    rknn_context ctx = 0;
    check(rknn_init(&ctx, (void *)model, 0, 0, NULL), "rknn_init");
    rknn_output output = {.want_float = 1};
    double start = now_ms();
    check(rknn_inputs_set(ctx, 2, inputs), "rknn_inputs_set");
    check(rknn_run(ctx, NULL), "rknn_run");
    check(rknn_outputs_get(ctx, 1, &output, NULL), "rknn_outputs_get");
    double elapsed = now_ms() - start;
    if (!output.buf || output.size != hidden_size * sizeof(float)) {
        fail("Unexpected block output shape");
    }
    printf("{\"backend\":\"rk3588_c\",\"blocks\":1,\"frames\":%d,\"prediction_relative_rmse\":%.8g,\"latency_ms\":%.3f}\n",
           FRAMES, relative_rmse(output.buf, expected, hidden_size), elapsed);
    check(rknn_outputs_release(ctx, 1, &output), "rknn_outputs_release");
    rknn_destroy(ctx);
    free(hidden);
    free(time);
    free(expected);
    return EXIT_SUCCESS;
}

static uint32_t check_model(rknn_context ctx, int first) {
    rknn_input_output_num io = {0};
    check(rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)), "query I/O count");
    if ((io.n_input != 2 && (!first || io.n_input != 3)) || io.n_output != 1) {
        fail("Unexpected number of DiT model inputs or outputs");
    }
    const char *names[] = {first ? "x" : "hidden", "condition", "time_embedding"};
    const uint32_t sizes[] = {FRAMES * (first ? MEL : WIDTH), FRAMES * WIDTH, WIDTH};
    uint32_t time_elements = first && io.n_input == 2 ? WIDTH : 0;
    for (uint32_t i = 0; i < io.n_input; ++i) {
        rknn_tensor_attr attr = {.index = i};
        check(rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)), "query input");
        uint32_t name_index = (!first && i == 1) ? 2 : i;
        if (name_index == 2) {
            time_elements = attr.n_elems;
        }
        if (strcmp(attr.name, names[name_index]) ||
            (attr.n_elems != sizes[name_index] && !(name_index == 2 && attr.n_elems == (6 * 22 + 2) * WIDTH))) {
            fprintf(stderr, "Unexpected DiT input %u: %s (%u elements)\n", i, attr.name, attr.n_elems);
            exit(EXIT_FAILURE);
        }
    }
    return time_elements;
}

static rknn_input input_tensor(uint32_t index, float *buffer, uint32_t count) {
    return (rknn_input){.index = index, .buf = buffer, .size = count * sizeof(float),
                        .type = RKNN_TENSOR_FLOAT32, .fmt = RKNN_TENSOR_NCHW};
}

static void run_step(rknn_context *contexts, size_t parts, float *x, float *condition,
                     float *time, uint32_t time_count, float *hidden, float *velocity, double *run_ms) {
    for (size_t part = 0; part < parts; ++part) {
        rknn_input inputs[3];
        uint32_t count;
        if (part == 0) {
            rknn_input_output_num io = {0};
            check(rknn_query(contexts[0], RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)), "query DiT I/O count");
            inputs[0] = input_tensor(0, x, MEL * FRAMES);
            inputs[1] = input_tensor(1, condition, FRAMES * WIDTH);
            inputs[2] = input_tensor(2, time, time_count);
            count = io.n_input;
        } else {
            inputs[0] = input_tensor(0, hidden, FRAMES * WIDTH);
            inputs[1] = input_tensor(1, time, time_count);
            count = 2;
        }
        rknn_output output = {.want_float = 1};
        rknn_context ctx = contexts[part];
        check(rknn_inputs_set(ctx, count, inputs), "rknn_inputs_set");
        double start = run_ms ? now_ms() : 0;
        check(rknn_run(ctx, NULL), "rknn_run");
        if (run_ms) *run_ms += now_ms() - start;
        check(rknn_outputs_get(ctx, 1, &output, NULL), "rknn_outputs_get");
        int last = part + 1 == parts;
        size_t bytes = FRAMES * (last ? MEL : WIDTH) * sizeof(float);
        if (!output.buf || output.size != bytes) {
            fail("Unexpected DiT output size");
        }
        memcpy(last ? velocity : hidden, output.buf, bytes);
        check(rknn_outputs_release(ctx, 1, &output), "rknn_outputs_release");
    }
}

int v5_acoustic_open(const char *model, rknn_context *context) {
    return rknn_init(context, (void *)model, 0, 0, NULL);
}

int v5_acoustic_close(rknn_context context) {
    return rknn_destroy(context);
}

int v5_dit_sample_steps(rknn_context context, float *x, float *condition, float *times,
                        uint32_t reference, uint32_t steps, float *target, double *run_ms) {
    if (reference < 1 || reference >= FRAMES || steps < 1 || steps > STEPS) return -1;
    rknn_input_output_num io = {0};
    if (rknn_query(context, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) || (io.n_input == 2 && steps != 1)) return -1;
    uint32_t time_width = check_model(context, 1);
    if (time_width != WIDTH) return -1;
    float *velocity = malloc(FRAMES * MEL * sizeof(*velocity));
    if (!velocity) return -1;
    float dt = 1.0f / steps;
    for (size_t step = 0; step < steps; ++step) {
        if (run_ms) run_ms[step] = 0;
        run_step(&context, 1, x, condition, times + step * time_width, time_width,
                 NULL, velocity, run_ms ? &run_ms[step] : NULL);
        for (size_t channel = 0; channel < MEL; ++channel) {
            float *row = x + channel * FRAMES;
            memset(row, 0, reference * sizeof(*row));
            for (size_t frame = reference; frame < FRAMES; ++frame) {
                row[frame] += dt * velocity[channel * FRAMES + frame];
            }
        }
    }
    for (size_t channel = 0; channel < MEL; ++channel) {
        size_t frames = FRAMES - reference;
        memcpy(target + channel * frames, x + channel * FRAMES + reference, frames * sizeof(*x));
    }
    free(velocity);
    return 0;
}

int v5_dit_sample(rknn_context context, float *x, float *condition, float *times,
                  uint32_t reference, float *target) {
    return v5_dit_sample_steps(context, x, condition, times, reference, STEPS, target, NULL);
}

int v5_vocoder_run_timed(rknn_context context, float *mel, uint32_t frames, float *pcm, double *ms) {
    rknn_input_output_num count = {0};
    rknn_tensor_attr attr = {.index = 0};
    if (!frames || frames > FRAMES || rknn_query(context, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)) ||
        count.n_input != 1 || count.n_output != 1 ||
        rknn_query(context, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)) || attr.n_elems != 100 * frames) return -1;
    rknn_input input = input_tensor(0, mel, MEL * frames);
    rknn_output output = {.index = 0, .want_float = 1};
    double stamp = ms ? now_ms() : 0;
    int rc = rknn_inputs_set(context, 1, &input);
    if (rc) return rc;
    if (ms) { double end = now_ms(); ms[0] = end - stamp; stamp = end; }
    rc = rknn_run(context, NULL);
    if (rc) return rc;
    if (ms) { double end = now_ms(); ms[1] = end - stamp; stamp = end; }
    rc = rknn_outputs_get(context, 1, &output, NULL);
    if (rc) return rc;
    if (ms) { double end = now_ms(); ms[2] = end - stamp; stamp = end; }
    size_t expected = 480 * (size_t)frames * sizeof(float);
    if (output.size == expected) memcpy(pcm, output.buf, expected);
    else rc = -1;
    int released = rknn_outputs_release(context, 1, &output);
    if (ms) ms[3] = now_ms() - stamp;
    return rc ? rc : released;
}

int v5_vocoder_run(rknn_context context, float *mel, uint32_t frames, float *pcm) {
    return v5_vocoder_run_timed(context, mel, frames, pcm, NULL);
}

int v5_wavenet_run(rknn_context ctx, float *features, float *mask, float *speaker,
                   uint32_t frames, uint32_t speaker_count, float *output) {
    uint32_t count = 512 * frames;
    if (!frames || frames > 2048 || !speaker_count) return -1;
    rknn_input inputs[] = {input_tensor(0, features, count), input_tensor(1, mask, frames),
                           input_tensor(2, speaker, speaker_count)};
    int rc = rknn_inputs_set(ctx, 3, inputs);
    if (rc) return rc;
    rc = rknn_run(ctx, NULL);
    if (rc) return rc;
    rknn_output result = {.index = 0, .want_float = 1};
    rc = rknn_outputs_get(ctx, 1, &result, NULL);
    if (rc) return rc;
    size_t bytes = (size_t)count * sizeof(float);
    if (result.buf && result.size == bytes) memcpy(output, result.buf, bytes);
    else rc = -1;
    int released = rknn_outputs_release(ctx, 1, &result);
    return rc ? rc : released;
}

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "--probe")) {
        return probe_block(argv[2], argv[3]);
    }
    int split = argc == 8 && !strcmp(argv[1], "--split");
    if (argc != 6 && !split) {
        fprintf(stderr, "Usage: %s MODEL FIXTURE_DIR REFERENCE_FRAMES REPEATS TARGET_MEL.f32\n", argv[0]);
        fprintf(stderr, "   or: %s --split MODEL_DIR PARTS FIXTURE_DIR REFERENCE_FRAMES REPEATS TARGET_MEL.f32\n", argv[0]);
        fprintf(stderr, "   or: %s --probe BLOCK_MODEL FIXTURE_DIR\n", argv[0]);
        return EXIT_FAILURE;
    }
    int fixture_arg = split ? 4 : 2;
    char *end;
    long parts = 1;
    if (split) {
        parts = strtol(argv[3], &end, 10);
        if (*end || parts < 2 || parts > 22) {
            fail("Invalid DiT part count");
        }
    }
    long reference = strtol(argv[fixture_arg + 1], &end, 10);
    if (*end || reference < 1 || reference >= FRAMES) {
        fail("Invalid reference frame count");
    }
    long repeats = strtol(argv[fixture_arg + 2], &end, 10);
    if (*end || repeats < 1 || repeats > 1000) {
        fail("Invalid repeat count");
    }
    const size_t target_frames = FRAMES - reference;
    const size_t state_size = MEL * FRAMES;
    const size_t target_size = MEL * target_frames;
    const char *directory = argv[fixture_arg];
    float *states = read_tensor(directory, "x", STEPS * state_size);
    float *condition = read_tensor(directory, "condition", FRAMES * WIDTH);
    float *velocity = read_tensor(directory, "velocity", STEPS * state_size);
    float *golden_mel = read_tensor(directory, "target_mel", target_size);
    float *x = malloc(state_size * sizeof(*x));
    float *target = malloc(target_size * sizeof(*target));
    float *hidden = malloc(FRAMES * WIDTH * sizeof(*hidden));
    float *predicted = malloc(state_size * sizeof(*predicted));
    double *step_ms = malloc(STEPS * repeats * sizeof(*step_ms));
    double *sampling_ms = malloc(repeats * sizeof(*sampling_ms));
    if (!x || !target || !hidden || !predicted || !step_ms || !sampling_ms) {
        fail("Allocation failed");
    }

    rknn_context contexts[22] = {0};
    uint32_t time_count = 0;
    for (long part = 0; part < parts; ++part) {
        char path[4096];
        const char *model = argv[1];
        if (split) {
            if (snprintf(path, sizeof(path), "%s/dit-512-part-%ld.rknn", argv[2], part) >= (int)sizeof(path)) {
                fail("DiT model path is too long");
            }
            model = path;
        }
        check(rknn_init(&contexts[part], (void *)model, 0, 0, NULL), "rknn_init");
        uint32_t count = check_model(contexts[part], part == 0);
        if (part && count != time_count) {
            fail("DiT parts must use the same time conditioning");
        }
        time_count = count;
    }
    float *time_embedding = read_tensor(directory, "time_embedding", STEPS * time_count);

    double velocity_error[STEPS];
    for (long run = -1; run < repeats; ++run) {
        memcpy(x, states, state_size * sizeof(*x));
        double sampling_start = now_ms();
        for (size_t step = 0; step < STEPS; ++step) {
            double start = now_ms();
            run_step(contexts, parts, x, condition, time_embedding + step * time_count, time_count, hidden, predicted, NULL);
            if (run >= 0) {
                step_ms[run * STEPS + step] = now_ms() - start;
            }
            if (run < 0) {
                velocity_error[step] = relative_rmse(predicted, velocity + step * state_size, state_size);
            }
            for (size_t channel = 0; channel < MEL; ++channel) {
                float *row = x + channel * FRAMES;
                const float *v_row = predicted + channel * FRAMES;
                memset(row, 0, reference * sizeof(*row));
                for (size_t frame = reference; frame < FRAMES; ++frame) {
                    row[frame] += 0.25f * v_row[frame];
                }
            }
        }
        if (run >= 0) {
            sampling_ms[run] = now_ms() - sampling_start;
        }
    }
    for (size_t channel = 0; channel < MEL; ++channel) {
        memcpy(target + channel * target_frames, x + channel * FRAMES + reference, target_frames * sizeof(*target));
    }
    double mel_error = relative_rmse(target, golden_mel, target_size);
    write_tensor(argv[fixture_arg + 3], target, target_size);
    qsort(step_ms, repeats * STEPS, sizeof(*step_ms), ascending);
    qsort(sampling_ms, repeats, sizeof(*sampling_ms), ascending);
    printf("{\"backend\":\"rk3588_c\",\"frames\":%d,\"reference_frames\":%ld,\"repeats\":%ld,\"parts\":%ld,"
           "\"step_p50_ms\":%.3f,\"sampling_p50_ms\":%.3f,\"sampling_p95_ms\":%.3f,"
           "\"velocity_relative_rmse\":[%.8g,%.8g,%.8g,%.8g],\"mel_relative_rmse\":%.8g}\n",
           FRAMES, reference, repeats, parts, step_ms[(repeats * STEPS - 1) / 2], sampling_ms[(repeats - 1) / 2],
           sampling_ms[(size_t)ceil(repeats * 0.95) - 1],
           velocity_error[0], velocity_error[1], velocity_error[2], velocity_error[3], mel_error);

    for (long part = 0; part < parts; ++part) {
        rknn_destroy(contexts[part]);
    }
    free(states);
    free(condition);
    free(time_embedding);
    free(velocity);
    free(golden_mel);
    free(x);
    free(target);
    free(hidden);
    free(predicted);
    free(step_ms);
    free(sampling_ms);
    return EXIT_SUCCESS;
}

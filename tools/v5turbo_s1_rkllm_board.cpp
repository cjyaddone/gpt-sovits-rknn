// Compare the RKLLM custom adapter under fixed external embeddings.
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "rkllm.h"

struct Result {
    std::vector<float> last;
    int context_length = 0;
};

static int capture(RKLLMResult *result, void *opaque, LLMCallState state) {
    if (state != RKLLM_RUN_NORMAL || !result || !opaque) return 0;
    auto &last = static_cast<Result *>(opaque)->last;
    auto logits = result->logits;
    auto hidden = result->last_hidden_layer;
    if (logits.logits && logits.num_tokens > 0 && logits.vocab_size > 0) {
        const float *end = logits.logits + logits.num_tokens * logits.vocab_size;
        last.assign(end - logits.vocab_size, end);
    } else if (hidden.hidden_states && hidden.num_tokens > 0 && hidden.embd_size > 0) {
        const float *end = hidden.hidden_states + hidden.num_tokens * hidden.embd_size;
        last.assign(end - hidden.embd_size, end);
    }
    return 0;
}

static int tokenize(void *, const char *, int32_t text_len, int32_t *, int32_t) {
    // Only embedding inputs are supported by this fixture.
    return text_len == 0 ? 0 : -1;
}

static std::vector<float> read(const std::string &path, size_t count) {
    std::vector<float> data(count);
    FILE *file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("Cannot open " + path);
    bool ok = std::fread(data.data(), sizeof(float), count, file) == count && std::fgetc(file) == EOF;
    std::fclose(file);
    if (!ok) throw std::runtime_error("Wrong fixture size " + path);
    return data;
}

static void save(const std::string &path, const std::vector<float> &data) {
    FILE *file = std::fopen(path.c_str(), "wb");
    if (!file) throw std::runtime_error("Cannot open " + path);
    size_t wrote = std::fwrite(data.data(), sizeof(float), data.size(), file);
    if (std::fclose(file) != 0 || wrote != data.size()) throw std::runtime_error("Cannot write " + path);
}

static Result infer(LLMHandle handle, float *data, size_t count, RKLLMInferMode mode, int keep,
                    size_t expected_width) {
    RKLLMInput input{};
    input.input_type = RKLLM_INPUT_EMBED;
    input.embed_input.embed = data;
    input.embed_input.n_tokens = count;
    RKLLMInferParam settings{};
    settings.mode = mode;
    settings.keep_history = keep;
    Result result;
    int rc = rkllm_run(handle, &input, &settings, &result);
    if (rc || result.last.size() != expected_width) {
        throw std::runtime_error("rkllm_run rc=" + std::to_string(rc) + " outputs=" +
                                 std::to_string(result.last.size()) + " input_positions=" + std::to_string(count));
    }
    rc = rkllm_get_kv_cache_size(handle, &result.context_length);
    if (rc != 0) throw std::runtime_error("Could not query RKLLM K/V size");
    std::fprintf(stderr, "mode=%d input_positions=%zu history=%d cache_positions=%d\n",
                 mode, count, keep, result.context_length);
    return result;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s MODEL.rkllm FIXTURE_DIR\n", argv[0]);
        return EXIT_FAILURE;
    }
    constexpr size_t prefix_size = 403, width = 512, vocab = 1025, steps = 10;
    LLMHandle handle = nullptr;
    try {
        std::string dir = argv[2];
        auto prefix = read(dir + "/embedded.f32", prefix_size * width);
        auto advance = read(dir + "/advance.f32", steps * width);
        RKLLMParam params = rkllm_createDefaultParam();
        params.model_path = argv[1];
        params.max_context_len = 512;
        params.max_new_tokens = 1;
        RKLLMCallback callback{};
        callback.result_callback = capture;
        callback.tokenizer_callback = tokenize;
        int rc = rkllm_init(&handle, &params, &callback);
        if (rc) throw std::runtime_error("rkllm_init rc=" + std::to_string(rc));
        Result hidden = infer(handle, prefix.data(), prefix_size, RKLLM_INFER_GET_LAST_HIDDEN_LAYER, 0, width);
        save(dir + "/rkllm-hidden.f32", hidden.last);
        Result initial = infer(handle, prefix.data(), prefix_size, RKLLM_INFER_GET_LOGITS, 0, vocab);
        std::vector<float> logits = initial.last;
        bool incremental = initial.context_length == static_cast<int>(prefix_size);
        if (!incremental) prefix.insert(prefix.end(), advance.begin(), advance.end());
        for (size_t i = 0; i < steps; ++i) {
            float *data = incremental ? advance.data() + i * width : prefix.data();
            size_t count = incremental ? 1 : prefix_size + i + 1;
            Result next = infer(handle, data, count, RKLLM_INFER_GET_LOGITS, incremental ? 1 : 0, vocab);
            if (incremental && next.context_length != static_cast<int>(prefix_size + i + 1)) {
                throw std::runtime_error("RKLLM did not retain the expected K/V history");
            }
            logits.insert(logits.end(), next.last.begin(), next.last.end());
        }
        save(dir + "/rkllm-logits.f32", logits);
        std::printf("{\"incremental\":%s,\"prefix_positions\":%zu,\"forced_decode_steps\":%zu}\n",
                    incremental ? "true" : "false", prefix_size, steps);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        if (handle) rkllm_destroy(handle);
        return EXIT_FAILURE;
    }
    return rkllm_destroy(handle) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

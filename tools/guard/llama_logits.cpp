// llama_logits <model.gguf> <tokens.txt> <out.bin> <n_gpu_layers>
// One llama_decode per token of tokens.txt ("[1, 2, ...]", fed in order, never replaced by an
// argmax), and the F32 logits of every position appended to out.bin: the full vocabulary, not
// the chosen token. The guard compares them with the megakernel's. Same settings as
// tools/reference (F16 KV cache, flash attention, batch 1).
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static std::vector<llama_token> read_tokens(const char* path) {
    std::ifstream            is(path);
    const std::string        text{std::istreambuf_iterator<char>(is), {}};
    std::vector<llama_token> out;
    for (size_t i = 0; i < text.size();) {
        if (text[i] < '0' || text[i] > '9') {
            ++i;
            continue;
        }
        long v = 0;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
            v = v * 10 + (text[i++] - '0');
        }
        out.push_back(static_cast<llama_token>(v));
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: llama_logits <model.gguf> <tokens.txt> <out.bin> <ngl>\n");
        return 2;
    }
    const auto tokens = read_tokens(argv[2]);
    if (tokens.empty()) {
        return 2;
    }
    llama_backend_init();
    auto mp           = llama_model_default_params();
    mp.n_gpu_layers   = std::atoi(argv[4]);
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    const size_t n_vocab = static_cast<size_t>(llama_vocab_n_tokens(llama_model_get_vocab(model)));
    auto         cp      = llama_context_default_params();
    cp.n_ctx             = static_cast<uint32_t>(tokens.size());
    cp.n_batch = cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type    = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context* ctx    = llama_init_from_model(model, cp);
    if (!ctx) {
        return 1;
    }
    FILE* out = std::fopen(argv[3], "wb");
    if (!out) {
        return 1;
    }
    for (size_t pos = 0; pos < tokens.size(); ++pos) {
        llama_token tok = tokens[pos];
        if (llama_decode(ctx, llama_batch_get_one(&tok, 1)) != 0) {
            std::fprintf(stderr, "llama_decode failed at position %zu\n", pos);
            return 1;
        }
        const float* lg = llama_get_logits_ith(ctx, -1);
        if (std::fwrite(lg, sizeof(float), n_vocab, out) != n_vocab) {
            return 1;
        }
    }
    std::fclose(out);
    std::printf("n_vocab %zu\n", n_vocab);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

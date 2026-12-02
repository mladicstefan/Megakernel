#include "gguf/reader.hpp"

#include <cstdint>
#include <print>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace {
void report(const char* path, gguf::Error e) {
    std::println(stderr, "{}: {} at byte {}", path, gguf::describe(e.kind), e.pos);
}

// As many as the planets prompt has, so that a model's tests decode as many positions.
constexpr std::uint64_t kPromptTokens = 14;
constexpr std::int32_t  kNormalToken  = 1; // tokenizer.ggml.token_type's NORMAL

// Prints kPromptTokens IDs spread evenly over the model's normal tokens, as tokens.txt holds
// them. Each is inside the vocabulary (the rows of token_embd.weight), and none is a control,
// byte or unused token, whose embedding may be untrained. A file with no token types counts
// every row as normal.
int print_tokens(const char* in, std::span<const std::byte> bytes, const gguf::Model& model) {
    const gguf::TensorInfo* embd = nullptr;
    for (const gguf::TensorInfo& t : model.tensors) {
        if (t.name == "token_embd.weight" && t.n_dims == 2) {
            embd = &t;
        }
    }
    if (embd == nullptr) {
        std::println(stderr, "{}: no matrix token_embd.weight, so no vocabulary", in);
        return 1;
    }
    const std::uint64_t n_vocab = embd->dims[1];
    std::vector<std::uint64_t> normal;
    bool                       typed = false;
    for (const gguf::KeyValue& kv : model.metadata) {
        if (kv.key != "tokenizer.ggml.token_type") {
            continue;
        }
        const auto* types = std::get_if<gguf::ArrayRef>(&kv.val);
        if (types == nullptr || types->element_type != gguf::ValueType::Int32) {
            std::println(stderr, "{}: tokenizer.ggml.token_type is not an array of int32", in);
            return 1;
        }
        typed = true;
        gguf::Cursor c{bytes, types->pos};
        for (std::uint64_t id = 0; id < types->count && id < n_vocab; ++id) {
            const auto type = c.read<std::int32_t>();
            if (!type) {
                report(in, type.error());
                return 1;
            }
            if (*type == kNormalToken) {
                normal.push_back(id);
            }
        }
    }
    for (std::uint64_t id = 0; !typed && id < n_vocab; ++id) {
        normal.push_back(id);
    }
    if (normal.size() < kPromptTokens) {
        std::println(stderr, "{}: {} normal tokens, fewer than the {} of a prompt", in,
                     normal.size(), kPromptTokens);
        return 1;
    }
    std::print("[");
    for (std::uint64_t i = 0; i < kPromptTokens; ++i) {
        std::print("{}{}", i == 0 ? "" : ", ", normal[i * normal.size() / kPromptTokens]);
    }
    std::print("]");
    return 0;
}
} // namespace

// gguf_architecture [--header-hash | --tokens] <in.gguf>: prints the file's
// general.architecture, or nothing when it has none; with --header-hash, the header hash
// model.hpp would carry; with --tokens, a prompt of the model's token IDs. CMake runs it at
// configure time to pick the model type, its test fixtures and the prompt its tests decode,
// so the build reads the untrusted file through the same reader as gguf2hpp.
int main(int argc, char** argv) {
    const std::string_view mode = argc == 3 ? argv[1] : "";
    if (argc != 2 && mode != "--header-hash" && mode != "--tokens") {
        std::println(stderr, "usage: gguf_architecture [--header-hash | --tokens] <in.gguf>");
        return 2;
    }
    const char* in   = argv[argc - 1];
    const auto  file = gguf::MappedFile::open(in);
    if (!file) {
        report(in, file.error());
        return 1;
    }
    const auto model = gguf::parse(file->bytes());
    if (!model) {
        report(in, model.error());
        return 1;
    }
    if (mode == "--header-hash") {
        std::print("{:#018x}", model->hash); // as the engine prints it
        return 0;
    }
    if (mode == "--tokens") {
        return print_tokens(in, file->bytes(), *model);
    }
    for (const gguf::KeyValue& kv : model->metadata) {
        if (kv.key == "general.architecture") {
            const auto* name = std::get_if<std::string_view>(&kv.val);
            if (name == nullptr) {
                std::println(stderr, "{}: general.architecture is not a string", in);
                return 1;
            }
            // CMake drops a NUL, so it would read another name than the file's.
            if (name->contains('\0')) {
                std::println(stderr, "{}: general.architecture holds a NUL byte", in);
                return 1;
            }
            std::print("{}", *name);
        }
    }
    return 0;
}

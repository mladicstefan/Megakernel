#pragma once
#include "config/format_bf16.hpp"
#include "config/model_spec.hpp"
#include "model.hpp"

#include <cstddef>
#include <cstdint>
#include <iterator>

// The qwen3 architecture: what the numbers in model.hpp mean for a qwen3 model. Every member
// is read from the generated header, so another qwen3 model is another MODEL_GGUF and no
// edit. CMake includes this header only when the GGUF's general.architecture is qwen3, and
// builds the decoders for the type it names ArchModel. nvcc compiles this header: C++20 only.
namespace mk {
static_assert(model::meta::general::architecture == "qwen3",
              "arch/qwen3.hpp describes a qwen3 model, and model.hpp is another architecture");

struct Qwen3 {
    static constexpr std::uint32_t n_layer   = model::meta::qwen3::block_count;
    static constexpr std::uint32_t n_embd    = model::meta::qwen3::embedding_length;
    static constexpr std::uint32_t n_ff      = model::meta::qwen3::feed_forward_length;
    static constexpr std::uint32_t n_head    = model::meta::qwen3::attention::head_count;
    static constexpr std::uint32_t n_head_kv = model::meta::qwen3::attention::head_count_kv;
    static constexpr std::uint32_t head_dim  = model::meta::qwen3::attention::key_length;
    // The positions it was trained for.
    static constexpr std::uint32_t context_length = model::meta::qwen3::context_length;
    static constexpr float norm_eps  = model::meta::qwen3::attention::layer_norm_rms_epsilon;
    static constexpr float rope_base = model::meta::qwen3::rope::freq_base;

    static constexpr Tensor      token_embd  = find(model::tensors, "token_embd.weight");
    static constexpr Tensor      output_norm = find(model::tensors, "output_norm.weight");
    // A file with tied output weights has no output.weight and multiplies by its embedding.
    static constexpr bool        tied_output = !has(model::tensors, "output.weight");
    static constexpr Tensor      output =
        find(model::tensors, tied_output ? "token_embd.weight" : "output.weight");
    static constexpr const auto& layers      = model::layers;
    // The embedding has one row per token. Embd::holds below checks that the cast kept it.
    static constexpr auto n_vocab = static_cast<std::uint32_t>(token_embd.dims[1]);

    // Each kind of matrix as a typed handle: the format its tensors' dtype selects, and its
    // shape. A layer's kind takes layer 0's dtype, and the assertions below hold every layer to
    // it.
    using Embd   = Matrix<FormatOf<token_embd.dtype>, n_vocab, n_embd>;
    using Output = Matrix<FormatOf<output.dtype>, n_vocab, n_embd>;
    using Q      = Matrix<FormatOf<layers[0].q.dtype>, n_head * head_dim, n_embd>;
    using K      = Matrix<FormatOf<layers[0].k.dtype>, n_head_kv * head_dim, n_embd>;
    using V      = Matrix<FormatOf<layers[0].v.dtype>, n_head_kv * head_dim, n_embd>;
    using O      = Matrix<FormatOf<layers[0].o.dtype>, n_embd, n_head * head_dim>;
    using Gate   = Matrix<FormatOf<layers[0].gate.dtype>, n_ff, n_embd>;
    using Up     = Matrix<FormatOf<layers[0].up.dtype>, n_ff, n_embd>;
    using Down   = Matrix<FormatOf<layers[0].down.dtype>, n_embd, n_ff>;
};
static_assert(ModelSpec<Qwen3>);
// The name config/build.hpp reads: the model type of the architecture this header is for.
using ArchModel = Qwen3;

static_assert(std::size(Qwen3::layers) == Qwen3::n_layer);
static_assert(model::meta::qwen3::attention::value_length == Qwen3::head_dim);
static_assert(Qwen3::n_head % Qwen3::n_head_kv == 0 && Qwen3::head_dim % 2 == 0);

// Layer holds every field any layer of the file has, and an absent tensor where a layer lacks
// one; a qwen3 layer needs all of them.
constexpr bool every_layer_has(Tensor model::Layer::*field) {
    for (const auto& l : Qwen3::layers) {
        if (!present(l.*field)) {
            return false;
        }
    }
    return true;
}
static_assert(every_layer_has(&model::Layer::attn_norm), "a layer has no attn_norm.weight");
static_assert(every_layer_has(&model::Layer::q), "a layer has no attn_q.weight");
static_assert(every_layer_has(&model::Layer::k), "a layer has no attn_k.weight");
static_assert(every_layer_has(&model::Layer::v), "a layer has no attn_v.weight");
static_assert(every_layer_has(&model::Layer::q_norm), "a layer has no attn_q_norm.weight");
static_assert(every_layer_has(&model::Layer::k_norm), "a layer has no attn_k_norm.weight");
static_assert(every_layer_has(&model::Layer::o), "a layer has no attn_output.weight");
static_assert(every_layer_has(&model::Layer::ffn_norm), "a layer has no ffn_norm.weight");
static_assert(every_layer_has(&model::Layer::gate), "a layer has no ffn_gate.weight");
static_assert(every_layer_has(&model::Layer::up), "a layer has no ffn_up.weight");
static_assert(every_layer_has(&model::Layer::down), "a layer has no ffn_down.weight");

// A matrix needs a format for its dtype. Each assertion names its tensor, after
// FormatRegistered's own has failed with the dtype in its instantiation.
static_assert(format_registered<Qwen3::token_embd.dtype>,
              "token_embd.weight: no weight format is registered for its dtype");
static_assert(format_registered<Qwen3::output.dtype>,
              "output.weight: no weight format is registered for its dtype");
static_assert(format_registered<Qwen3::layers[0].q.dtype>,
              "attn_q.weight: no weight format is registered for its dtype");
static_assert(format_registered<Qwen3::layers[0].k.dtype>,
              "attn_k.weight: no weight format is registered for its dtype");
static_assert(format_registered<Qwen3::layers[0].v.dtype>,
              "attn_v.weight: no weight format is registered for its dtype");
static_assert(format_registered<Qwen3::layers[0].o.dtype>,
              "attn_output.weight: no weight format is registered for its dtype");
static_assert(format_registered<Qwen3::layers[0].gate.dtype>,
              "ffn_gate.weight: no weight format is registered for its dtype");
static_assert(format_registered<Qwen3::layers[0].up.dtype>,
              "ffn_up.weight: no weight format is registered for its dtype");
static_assert(format_registered<Qwen3::layers[0].down.dtype>,
              "ffn_down.weight: no weight format is registered for its dtype");
static_assert(ModelMatrices<Qwen3>);

// The embedding and the output matrix are their handles: the dtype, dims {columns, rows},
// whole blocks of the format and the byte count. A tied file's output is token_embd.weight.
static_assert(Qwen3::Embd::holds(Qwen3::token_embd),
              "token_embd.weight is not a matrix {n_embd, n_vocab} of whole blocks of its format");
static_assert(Qwen3::tied_output || Qwen3::Output::holds(Qwen3::output),
              "output.weight is not a matrix {n_embd, n_vocab} of whole blocks of its format");

// Every layer's tensor of a kind has layer 0's dtype and is that kind's matrix.
static_assert(layers_share_dtype(Qwen3::layers, &model::Layer::q) &&
                  layers_share_dtype(Qwen3::layers, &model::Layer::k) &&
                  layers_share_dtype(Qwen3::layers, &model::Layer::v) &&
                  layers_share_dtype(Qwen3::layers, &model::Layer::o) &&
                  layers_share_dtype(Qwen3::layers, &model::Layer::gate) &&
                  layers_share_dtype(Qwen3::layers, &model::Layer::up) &&
                  layers_share_dtype(Qwen3::layers, &model::Layer::down),
              // shortcut: one format per kind of matrix; a file whose layers differ needs a
              // layer type per combination of formats.
              "a kind of matrix has one dtype in layer 0 and another in a later layer: layers "
              "of mixed formats are not supported yet");
static_assert(every_layer_holds<Qwen3::Q>(Qwen3::layers, &model::Layer::q),
              "attn_q.weight is not a matrix {n_embd, n_head * head_dim} of whole blocks");
static_assert(every_layer_holds<Qwen3::K>(Qwen3::layers, &model::Layer::k),
              "attn_k.weight is not a matrix {n_embd, n_head_kv * head_dim} of whole blocks");
static_assert(every_layer_holds<Qwen3::V>(Qwen3::layers, &model::Layer::v),
              "attn_v.weight is not a matrix {n_embd, n_head_kv * head_dim} of whole blocks");
static_assert(every_layer_holds<Qwen3::O>(Qwen3::layers, &model::Layer::o),
              "attn_output.weight is not a matrix {n_head * head_dim, n_embd} of whole blocks");
static_assert(every_layer_holds<Qwen3::Gate>(Qwen3::layers, &model::Layer::gate),
              "ffn_gate.weight is not a matrix {n_embd, n_ff} of whole blocks");
static_assert(every_layer_holds<Qwen3::Up>(Qwen3::layers, &model::Layer::up),
              "ffn_up.weight is not a matrix {n_embd, n_ff} of whole blocks");
static_assert(every_layer_holds<Qwen3::Down>(Qwen3::layers, &model::Layer::down),
              "ffn_down.weight is not a matrix {n_ff, n_embd} of whole blocks");

// A norm weight is an F32 vector.
constexpr bool is_norm(const Tensor& t, std::size_t n) {
    return t.dtype == DType::F32 && t.n_dims == 1 && t.dims[0] == n;
}
constexpr bool every_layer_norm(Tensor model::Layer::*field, std::size_t n) {
    for (const auto& l : Qwen3::layers) {
        if (!is_norm(l.*field, n)) {
            return false;
        }
    }
    return true;
}
static_assert(is_norm(Qwen3::output_norm, Qwen3::n_embd),
              "output_norm.weight is not an F32 vector of n_embd");
static_assert(every_layer_norm(&model::Layer::attn_norm, Qwen3::n_embd),
              "attn_norm.weight is not an F32 vector of n_embd");
static_assert(every_layer_norm(&model::Layer::ffn_norm, Qwen3::n_embd),
              "ffn_norm.weight is not an F32 vector of n_embd");
static_assert(every_layer_norm(&model::Layer::q_norm, Qwen3::head_dim),
              "attn_q_norm.weight is not an F32 vector of head_dim");
static_assert(every_layer_norm(&model::Layer::k_norm, Qwen3::head_dim),
              "attn_k_norm.weight is not an F32 vector of head_dim");
} // namespace mk

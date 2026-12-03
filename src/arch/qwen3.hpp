#pragma once
#include "config/formats.hpp"
#include "config/model_spec.hpp"
#include "megakernel/phases.hpp"
#include "model.hpp"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <string_view>
#include <tuple>

// The qwen3 architecture: what the numbers in model.hpp mean for a qwen3 model. Every member
// is read from the generated header, so another qwen3 model is another MODEL_GGUF and no
// edit. CMake includes this header only when the GGUF's general.architecture is qwen3, and
// builds the decoders for the type it names ArchModel. nvcc compiles this header: C++20 only.
namespace mk {
static_assert(model::meta::general::architecture == "qwen3",
              "arch/qwen3.hpp describes a qwen3 model, and model.hpp is another architecture");

// What makes a qwen3 layer's kind: the dtype of each of its matrices.
struct Qwen3Dtypes {
    DType q, k, v, o, gate, up, down;
    constexpr bool operator==(const Qwen3Dtypes&) const = default;
};
constexpr Qwen3Dtypes dtypes_of(const model::Layer& l) {
    return {l.q.dtype, l.k.dtype, l.v.dtype, l.o.dtype, l.gate.dtype, l.up.dtype, l.down.dtype};
}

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
    // RoPE turns every dimension of a head.
    static constexpr std::uint32_t n_rot = head_dim;

    static constexpr Tensor      token_embd  = find(model::tensors, "token_embd.weight");
    static constexpr Tensor      output_norm = find(model::tensors, "output_norm.weight");
    // A file with tied output weights has no output.weight and multiplies by its embedding.
    static constexpr bool        tied_output = !has(model::tensors, "output.weight");
    static constexpr Tensor      output =
        find(model::tensors, tied_output ? "token_embd.weight" : "output.weight");
    static constexpr const auto& layers      = model::layers;
    // The embedding has one row per token. Embd::holds below checks that the cast kept it.
    static constexpr auto n_vocab = static_cast<std::uint32_t>(token_embd.dims[1]);

    // A matrix as a typed handle: the format its tensor's dtype selects, and its shape.
    using Embd   = Matrix<FormatOf<token_embd.dtype>, n_vocab, n_embd>;
    using Output = Matrix<FormatOf<output.dtype>, n_vocab, n_embd>;
    // A kind of layer: attention and a feed-forward network, and its seven matrices, each in the
    // format of the dtype D gives it.
    template <Qwen3Dtypes D>
    struct Block {
        static constexpr Qwen3Dtypes dtypes = D;
        using Ops      = AttentionLayerOps;
        using Phases   = LayerPhases; // the reference pass tells kinds apart by it
        using Q        = Matrix<FormatOf<D.q>, n_head * head_dim, n_embd>;
        using K        = Matrix<FormatOf<D.k>, n_head_kv * head_dim, n_embd>;
        using V        = Matrix<FormatOf<D.v>, n_head_kv * head_dim, n_embd>;
        using O        = Matrix<FormatOf<D.o>, n_embd, n_head * head_dim>;
        using Gate     = Matrix<FormatOf<D.gate>, n_ff, n_embd>;
        using Up       = Matrix<FormatOf<D.up>, n_ff, n_embd>;
        using Down     = Matrix<FormatOf<D.down>, n_embd, n_ff>;
        using Matrices = std::tuple<Q, K, V, O, Gate, Up, Down>;

        // The tensors of its trace that the megakernel writes; it fuses the others away.
        static constexpr std::string_view megakernel_writes[] = {
            "Qcur", "Kcur", "Vcur", "kqv_out", "ffn_inp", "ffn_swiglu", "l_out"};
        // Calls f(name, values) for every tensor of t, a layer's trace, in the order a step
        // computes them. The names are a tools/reference dump's.
        template <class T, class F>
        static void for_each_tensor(T& t, F&& f) {
            f(std::string_view{"attn_norm"}, std::span{t.attn_norm});
            f(std::string_view{"Qcur"}, std::span{t.Qcur});
            f(std::string_view{"Kcur"}, std::span{t.Kcur});
            f(std::string_view{"Vcur"}, std::span{t.Vcur});
            f(std::string_view{"Qcur_normed"}, std::span{t.Qcur_normed});
            f(std::string_view{"Kcur_normed"}, std::span{t.Kcur_normed});
            f(std::string_view{"Qcur_rope"}, std::span{t.Qcur_rope});
            f(std::string_view{"Kcur_rope"}, std::span{t.Kcur_rope});
            f(std::string_view{"kqv_out"}, std::span{t.kqv_out});
            f(std::string_view{"attn_out"}, std::span{t.attn_out});
            f(std::string_view{"ffn_inp"}, std::span{t.ffn_inp});
            f(std::string_view{"ffn_norm"}, std::span{t.ffn_norm});
            f(std::string_view{"ffn_gate"}, std::span{t.ffn_gate});
            f(std::string_view{"ffn_up"}, std::span{t.ffn_up});
            f(std::string_view{"ffn_swiglu"}, std::span{t.ffn_swiglu});
            f(std::string_view{"ffn_out"}, std::span{t.ffn_out});
            f(std::string_view{"l_out"}, std::span{t.l_out});
        }
    };
    // Layer L's kind, from its own tensors' dtypes, and the layers as runs of one kind.
    template <std::size_t L>
    using BlockAt = Block<dtypes_of(model::layers[L])>;
    static constexpr auto run_table = run_lengths(model::layers, dtypes_of);
    using Runs                      = RunsOf<run_table, BlockAt>;

    // Where a layer's tensors start, as the megakernel keeps them in its table of constants. Its
    // matrices are its kind's handles around these offsets.
    struct LayerOffsets {
        std::uint64_t attn_norm, q, k, v, q_norm, k_norm, o, ffn_norm, gate, up, down;
    };
    static constexpr LayerOffsets offsets_of(const model::Layer& t) {
        return {t.attn_norm.offset, t.q.offset,      t.k.offset, t.v.offset,
                t.q_norm.offset,    t.k_norm.offset, t.o.offset, t.ffn_norm.offset,
                t.gate.offset,      t.up.offset,     t.down.offset};
    }

    // Every intermediate of one layer of one step, which the reference pass keeps. The fields
    // carry the names of the tensors that tools/reference dumps from llama.cpp, so the two can
    // be compared name by name.
    struct LayerTrace {
        float attn_norm[n_embd];
        float Qcur[n_head * head_dim];
        float Kcur[n_head_kv * head_dim];
        float Vcur[n_head_kv * head_dim];
        float Qcur_normed[n_head * head_dim];
        float Kcur_normed[n_head_kv * head_dim];
        float Qcur_rope[n_head * head_dim];
        float Kcur_rope[n_head_kv * head_dim];
        float kqv_out[n_head * head_dim]; // attention, before the output projection
        float attn_out[n_embd];
        float ffn_inp[n_embd];
        float ffn_norm[n_embd];
        float ffn_gate[n_ff];
        float ffn_up[n_ff];
        float ffn_swiglu[n_ff];
        float ffn_out[n_embd];
        float l_out[n_embd];
    };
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

// Each layer against its own kind: its run's. A matrix needs a format for its dtype, then is
// that kind's matrix: the dtype, dims {columns, rows}, whole blocks of the format and the byte
// count. One assertion per tensor, which names it; the instantiation names the run.
template <class R>
struct LayersHoldTheirKind {
    using B = typename R::kind;
    static_assert(format_registered<B::dtypes.q>,
                  "attn_q.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.k>,
                  "attn_k.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.v>,
                  "attn_v.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.o>,
                  "attn_output.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.gate>,
                  "ffn_gate.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.up>,
                  "ffn_up.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.down>,
                  "ffn_down.weight: no weight format is registered for its dtype");
    static constexpr std::size_t first = R::first, count = R::count;
    static_assert(every_layer_holds<typename B::Q>(Qwen3::layers, first, count, &model::Layer::q),
                  "attn_q.weight is not a matrix {n_embd, n_head * head_dim} of whole blocks");
    static_assert(every_layer_holds<typename B::K>(Qwen3::layers, first, count, &model::Layer::k),
                  "attn_k.weight is not a matrix {n_embd, n_head_kv * head_dim} of whole blocks");
    static_assert(every_layer_holds<typename B::V>(Qwen3::layers, first, count, &model::Layer::v),
                  "attn_v.weight is not a matrix {n_embd, n_head_kv * head_dim} of whole blocks");
    static_assert(every_layer_holds<typename B::O>(Qwen3::layers, first, count, &model::Layer::o),
                  "attn_output.weight is not a matrix {n_head * head_dim, n_embd} of whole blocks");
    static_assert(
        every_layer_holds<typename B::Gate>(Qwen3::layers, first, count, &model::Layer::gate),
        "ffn_gate.weight is not a matrix {n_embd, n_ff} of whole blocks");
    static_assert(every_layer_holds<typename B::Up>(Qwen3::layers, first, count, &model::Layer::up),
                  "ffn_up.weight is not a matrix {n_embd, n_ff} of whole blocks");
    static_assert(
        every_layer_holds<typename B::Down>(Qwen3::layers, first, count, &model::Layer::down),
        "ffn_down.weight is not a matrix {n_ff, n_embd} of whole blocks");
    static constexpr bool ok = true;
};
template <class... Rs>
constexpr bool every_layer_holds_its_kind(LayerRuns<Rs...>) {
    return (LayersHoldTheirKind<Rs>::ok && ...);
}
static_assert(every_layer_holds_its_kind(Qwen3::Runs{}));
static_assert(ModelMatrices<Qwen3>);

// The embedding and the output matrix are their handles. A tied file's output is
// token_embd.weight.
static_assert(Qwen3::Embd::holds(Qwen3::token_embd),
              "token_embd.weight is not a matrix {n_embd, n_vocab} of whole blocks of its format");
static_assert(Qwen3::tied_output || Qwen3::Output::holds(Qwen3::output),
              "output.weight is not a matrix {n_embd, n_vocab} of whole blocks of its format");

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

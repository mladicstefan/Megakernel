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
#include <type_traits>

// The qwen35 architecture (Qwen3.5): what the numbers in model.hpp mean for a qwen35 model.
// Its layers are of two kinds, each with qwen3's feed-forward network: a gated delta net, and
// every full_attention_interval-th layer a gated attention (llama.cpp b12200,
// src/models/qwen35.cpp). Every member is read from the generated header, so another qwen35
// model is another MODEL_GGUF and no edit. CMake includes this header only when the GGUF's
// general.architecture is qwen35. nvcc compiles this header: C++20 only.
namespace mk {
static_assert(model::meta::general::architecture == "qwen35",
              "arch/qwen35.hpp describes a qwen35 model, and model.hpp is another architecture");

// What makes a qwen35 layer's kind: whether it is a gated delta net, which a layer is when it
// has ssm_a, and the dtype of each of its matrices; an absent matrix's is F32, Tensor{}'s.
struct Qwen35Dtypes {
    bool  delta_net;
    DType qkv, z, beta, alpha, ssm_out, q, k, v, o, gate, up, down;
    constexpr bool operator==(const Qwen35Dtypes&) const = default;
};
constexpr Qwen35Dtypes dtypes_of(const model::Layer& l) {
    return {present(l.ssm_a), l.attn_qkv.dtype, l.attn_gate.dtype, l.ssm_beta.dtype,
            l.ssm_alpha.dtype, l.ssm_out.dtype,   l.q.dtype,        l.k.dtype,
            l.v.dtype,         l.o.dtype,         l.gate.dtype,     l.up.dtype,
            l.down.dtype};
}

struct Qwen35 {
    static constexpr std::uint32_t n_layer   = model::meta::qwen35::block_count;
    static constexpr std::uint32_t n_embd    = model::meta::qwen35::embedding_length;
    static constexpr std::uint32_t n_ff      = model::meta::qwen35::feed_forward_length;
    static constexpr std::uint32_t n_head    = model::meta::qwen35::attention::head_count;
    static constexpr std::uint32_t n_head_kv = model::meta::qwen35::attention::head_count_kv;
    static constexpr std::uint32_t head_dim  = model::meta::qwen35::attention::key_length;
    // The positions it was trained for.
    static constexpr std::uint32_t context_length = model::meta::qwen35::context_length;
    static constexpr float norm_eps  = model::meta::qwen35::attention::layer_norm_rms_epsilon;
    static constexpr float rope_base = model::meta::qwen35::rope::freq_base;
    // RoPE turns a head's first n_rot dimensions and leaves the others.
    static constexpr std::uint32_t n_rot = model::meta::qwen35::rope::dimension_count;
    // The gated delta net: q and k of n_k_heads heads, v of n_v_heads, each delta_dim wide, and a
    // causal convolution of conv_kernel taps over q, k and v.
    static constexpr std::uint32_t n_k_heads   = model::meta::qwen35::ssm::group_count;
    static constexpr std::uint32_t n_v_heads   = model::meta::qwen35::ssm::time_step_rank;
    static constexpr std::uint32_t delta_dim   = model::meta::qwen35::ssm::state_size;
    static constexpr std::uint32_t conv_kernel = model::meta::qwen35::ssm::conv_kernel;
    // Its widths: q and k, v and its output, and the convolution's channels.
    static constexpr std::uint32_t key_dim       = n_k_heads * delta_dim;
    static constexpr std::uint32_t value_dim     = n_v_heads * delta_dim;
    static constexpr std::uint32_t conv_channels = 2 * key_dim + value_dim;

    static constexpr Tensor      token_embd  = find(model::tensors, "token_embd.weight");
    static constexpr Tensor      output_norm = find(model::tensors, "output_norm.weight");
    // A file with tied output weights has no output.weight and multiplies by its embedding.
    static constexpr bool        tied_output = !has(model::tensors, "output.weight");
    static constexpr Tensor      output =
        find(model::tensors, tied_output ? "token_embd.weight" : "output.weight");
    static constexpr const auto& layers  = model::layers;
    // The embedding has one row per token. Embd::holds below checks that the cast kept it.
    static constexpr auto n_vocab = static_cast<std::uint32_t>(token_embd.dims[1]);

    using Embd   = Matrix<FormatOf<token_embd.dtype>, n_vocab, n_embd>;
    using Output = Matrix<FormatOf<output.dtype>, n_vocab, n_embd>;

    // A gated delta net and the feed-forward network, its matrices in the formats D gives.
    template <Qwen35Dtypes D>
    struct DeltaNet {
        static constexpr Qwen35Dtypes dtypes = D;
        using Ops      = DeltaNetLayerOps;
        using Phases   = DeltaNetPhases; // the reference pass tells kinds apart by it
        using Qkv      = Matrix<FormatOf<D.qkv>, conv_channels, n_embd>;  // attn_qkv
        using Z        = Matrix<FormatOf<D.z>, value_dim, n_embd>;        // attn_gate
        using Beta     = Matrix<FormatOf<D.beta>, n_v_heads, n_embd>;     // ssm_beta
        using Alpha    = Matrix<FormatOf<D.alpha>, n_v_heads, n_embd>;    // ssm_alpha
        using SsmOut   = Matrix<FormatOf<D.ssm_out>, n_embd, value_dim>;  // ssm_out
        using Gate     = Matrix<FormatOf<D.gate>, n_ff, n_embd>;
        using Up       = Matrix<FormatOf<D.up>, n_ff, n_embd>;
        using Down     = Matrix<FormatOf<D.down>, n_embd, n_ff>;
        using Matrices = std::tuple<Qkv, Z, Beta, Alpha, SsmOut, Gate, Up, Down>;

        // The tensors of its trace that the megakernel writes; it fuses the others away.
        static constexpr std::string_view megakernel_writes[] = {
            "qkv_mixed", "z",          "beta_sigmoid", "g",       "conv_out",  "delta_out",
            "gated_norm", "attn_out", "ffn_inp",      "ffn_swiglu", "l_out"};
        // Calls f(name, values) for every tensor of t, a layer's trace, in the order a step
        // computes them. The names are a tools/reference dump's.
        template <class T, class F>
        static void for_each_tensor(T& t, F&& f) {
            f(std::string_view{"attn_norm"}, std::span{t.attn_norm});
            f(std::string_view{"qkv_mixed"}, std::span{t.qkv_mixed});
            f(std::string_view{"z"}, std::span{t.z});
            f(std::string_view{"beta"}, std::span{t.beta});
            f(std::string_view{"beta_sigmoid"}, std::span{t.beta_sigmoid});
            f(std::string_view{"alpha"}, std::span{t.alpha});
            f(std::string_view{"g"}, std::span{t.g});
            f(std::string_view{"conv_out"}, std::span{t.conv_out});
            f(std::string_view{"q_normed"}, std::span{t.q_normed});
            f(std::string_view{"k_normed"}, std::span{t.k_normed});
            f(std::string_view{"delta_out"}, std::span{t.delta_out});
            f(std::string_view{"gated_norm"}, std::span{t.gated_norm});
            for_each_ffn_tensor(t, f);
        }
    };
    // A gated attention and the feed-forward network.
    template <Qwen35Dtypes D>
    struct Attention {
        static constexpr Qwen35Dtypes dtypes = D;
        using Ops      = GatedAttentionLayerOps;
        using Phases   = GatedAttentionPhases; // the reference pass tells kinds apart by it
        using Q        = Matrix<FormatOf<D.q>, 2 * n_head * head_dim, n_embd>; // Q and its gate
        using K        = Matrix<FormatOf<D.k>, n_head_kv * head_dim, n_embd>;
        using V        = Matrix<FormatOf<D.v>, n_head_kv * head_dim, n_embd>;
        using O        = Matrix<FormatOf<D.o>, n_embd, n_head * head_dim>;
        using Gate     = Matrix<FormatOf<D.gate>, n_ff, n_embd>;
        using Up       = Matrix<FormatOf<D.up>, n_ff, n_embd>;
        using Down     = Matrix<FormatOf<D.down>, n_embd, n_ff>;
        using Matrices = std::tuple<Q, K, V, O, Gate, Up, Down>;

        static constexpr std::string_view megakernel_writes[] = {
            "Qcur_full", "Kcur",    "Vcur",       "kqv_pregate",
            "kqv_out",   "ffn_inp", "ffn_swiglu", "l_out"};
        template <class T, class F>
        static void for_each_tensor(T& t, F&& f) {
            f(std::string_view{"attn_norm"}, std::span{t.attn_norm});
            f(std::string_view{"Qcur_full"}, std::span{t.Qcur_full});
            f(std::string_view{"Kcur"}, std::span{t.Kcur});
            f(std::string_view{"Vcur"}, std::span{t.Vcur});
            f(std::string_view{"Qcur_normed"}, std::span{t.Qcur_normed});
            f(std::string_view{"Kcur_normed"}, std::span{t.Kcur_normed});
            f(std::string_view{"Qcur_rope"}, std::span{t.Qcur_rope});
            f(std::string_view{"Kcur_rope"}, std::span{t.Kcur_rope});
            f(std::string_view{"kqv_pregate"}, std::span{t.kqv_pregate});
            f(std::string_view{"kqv_out"}, std::span{t.kqv_out});
            for_each_ffn_tensor(t, f);
        }
    };
    // Both kinds' last tensors: the mixer's output projection, then the network.
    template <class T, class F>
    static void for_each_ffn_tensor(T& t, F& f) {
        f(std::string_view{"attn_out"}, std::span{t.attn_out});
        f(std::string_view{"ffn_inp"}, std::span{t.ffn_inp});
        f(std::string_view{"ffn_norm"}, std::span{t.ffn_norm});
        f(std::string_view{"ffn_gate"}, std::span{t.ffn_gate});
        f(std::string_view{"ffn_up"}, std::span{t.ffn_up});
        f(std::string_view{"ffn_swiglu"}, std::span{t.ffn_swiglu});
        f(std::string_view{"ffn_out"}, std::span{t.ffn_out});
        f(std::string_view{"l_out"}, std::span{t.l_out});
    }

    // Layer L's kind, from its own tensors, and the layers as runs of one kind.
    template <std::size_t L>
    using BlockAt = std::conditional_t<dtypes_of(model::layers[L]).delta_net,
                                       DeltaNet<dtypes_of(model::layers[L])>,
                                       Attention<dtypes_of(model::layers[L])>>;
    static constexpr auto run_table = run_lengths(model::layers, dtypes_of);
    using Runs                      = RunsOf<run_table, BlockAt>;

    // Where a layer's tensors start, every tensor either kind has; a kind reads its own. Its
    // matrices are its kind's handles around these offsets. ffn_norm is post_attention_norm,
    // which qwen35's network norms with, as qwen3's with ffn_norm.
    struct LayerOffsets {
        std::uint64_t attn_norm, ffn_norm, gate, up, down;
        std::uint64_t attn_qkv, attn_gate, ssm_beta, ssm_alpha, ssm_dt_bias, ssm_a, ssm_conv1d,
            ssm_norm, ssm_out;
        std::uint64_t q, k, v, q_norm, k_norm, o;
    };
    static constexpr LayerOffsets offsets_of(const model::Layer& t) {
        return {t.attn_norm.offset,  t.post_attention_norm.offset, t.gate.offset,
                t.up.offset,         t.down.offset,                t.attn_qkv.offset,
                t.attn_gate.offset,  t.ssm_beta.offset,            t.ssm_alpha.offset,
                t.ssm_dt_bias.offset, t.ssm_a.offset,              t.ssm_conv1d.offset,
                t.ssm_norm.offset,   t.ssm_out.offset,             t.q.offset,
                t.k.offset,          t.v.offset,                   t.q_norm.offset,
                t.k_norm.offset,     t.o.offset};
    }

    // Every intermediate of one layer of one step, either kind's, which the reference pass
    // keeps. The fields carry the names that tools/reference dumps from llama.cpp.
    struct LayerTrace {
        float attn_norm[n_embd];
        // The gated delta net's.
        float qkv_mixed[conv_channels]; // attn_qkv's product
        float z[value_dim];             // attn_gate's: the gate of the output
        float beta[n_v_heads];          // ssm_beta's
        float beta_sigmoid[n_v_heads];
        float alpha[n_v_heads]; // ssm_alpha's
        float g[n_v_heads];     // softplus(alpha + ssm_dt.bias) * ssm_a: the log of the decay
        float conv_out[conv_channels]; // q, k and v after the convolution and SiLU
        float q_normed[key_dim];
        float k_normed[key_dim];
        float delta_out[value_dim];  // the delta rule's output
        float gated_norm[value_dim]; // through the gated RMSNorm
        // The gated attention's.
        float Qcur_full[2 * n_head * head_dim]; // each head's Q, then its gate
        float Kcur[n_head_kv * head_dim];
        float Vcur[n_head_kv * head_dim];
        float Qcur_normed[n_head * head_dim];
        float Kcur_normed[n_head_kv * head_dim];
        float Qcur_rope[n_head * head_dim];
        float Kcur_rope[n_head_kv * head_dim];
        float kqv_pregate[n_head * head_dim]; // attention, before its gate
        float kqv_out[n_head * head_dim];     // after it: what the output projection multiplies
        // Both kinds'.
        float attn_out[n_embd]; // the mixer's output projection
        float ffn_inp[n_embd];
        float ffn_norm[n_embd];
        float ffn_gate[n_ff];
        float ffn_up[n_ff];
        float ffn_swiglu[n_ff];
        float ffn_out[n_embd];
        float l_out[n_embd];
    };
};
static_assert(ModelSpec<Qwen35>);
// The name config/build.hpp reads: the model type of the architecture this header is for.
using ArchModel = Qwen35;

static_assert(std::size(Qwen35::layers) == Qwen35::n_layer);
static_assert(model::meta::qwen35::attention::value_length == Qwen35::head_dim,
              "attention.value_length is not key_length: a gated attention's V heads are as wide "
              "as its K heads");
static_assert(Qwen35::n_head % Qwen35::n_head_kv == 0,
              "attention.head_count is not a multiple of head_count_kv");
static_assert(Qwen35::n_rot % 2 == 0 && Qwen35::n_rot <= Qwen35::head_dim,
              "rope.dimension_count is not an even number of a head's dimensions: RoPE turns "
              "pairs of them");
// shortcut: rope.dimension_sections is not read (model.hpp keeps an array's values in the
// file); every pair turns by the position, as the 9B's [11, 11, 10, 0] gives a text token (docs/
// QWEN35.md); read the array when a qwen35 file has a fourth section.
static_assert(Qwen35::n_v_heads % Qwen35::n_k_heads == 0,
              "ssm.time_step_rank is not a multiple of ssm.group_count: value head h reads the "
              "q and k of key head h % group_count");
static_assert(model::meta::qwen35::ssm::inner_size == Qwen35::value_dim,
              "ssm.inner_size is not ssm.time_step_rank x ssm.state_size");
static_assert(Qwen35::conv_kernel >= 2, "ssm.conv_kernel keeps no earlier input");

// A layer's kind follows from its tensors; llama.cpp's from full_attention_interval. They agree.
constexpr bool kinds_follow_the_interval() {
    for (std::uint32_t l = 0; l < Qwen35::n_layer; ++l) {
        const bool attention = (l + 1) % model::meta::qwen35::full_attention_interval == 0;
        if (dtypes_of(Qwen35::layers[l]).delta_net == attention) {
            return false;
        }
    }
    return true;
}
static_assert(kinds_follow_the_interval(),
              "a layer's tensors make it a gated delta net where full_attention_interval makes "
              "it attention, or the reverse");

// Whether layers first to first + count - 1 each have tensor `field` as an F32 vector of
// cols, or an F32 matrix {cols, rows}; or have no tensor `field`.
constexpr bool every_layer_f32(Tensor model::Layer::*field, std::size_t first, std::size_t count,
                               std::uint64_t cols, std::uint64_t rows = 1) {
    for (std::size_t l = first; l < first + count; ++l) {
        const Tensor& t = Qwen35::layers[l].*field;
        if (t.dtype != DType::F32 || t.n_dims != (rows == 1 ? 1u : 2u) || t.dims[0] != cols ||
            t.dims[1] != rows || t.bytes != sizeof(float) * cols * rows) {
            return false;
        }
    }
    return true;
}
constexpr bool no_layer_has(Tensor model::Layer::*field, std::size_t first, std::size_t count) {
    for (std::size_t l = first; l < first + count; ++l) {
        if (present(Qwen35::layers[l].*field)) {
            return false;
        }
    }
    return true;
}

// Each layer against its own kind: its run's. A matrix needs a format for its dtype, then is
// that kind's matrix (dtype, dims {columns, rows}, whole blocks, byte count); a vector is F32 of
// its width; the other kind's tensors are absent. One assertion per tensor, which names it; the
// instantiation names the run.
template <class R>
struct DeltaNetLayersHold {
    using B = typename R::kind;
    using M = Qwen35;
    static constexpr std::size_t first = R::first, count = R::count;
    static_assert(format_registered<B::dtypes.qkv>,
                  "attn_qkv.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.z>,
                  "attn_gate.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.beta>,
                  "ssm_beta.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.alpha>,
                  "ssm_alpha.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.ssm_out>,
                  "ssm_out.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.gate>,
                  "ffn_gate.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.up>,
                  "ffn_up.weight: no weight format is registered for its dtype");
    static_assert(format_registered<B::dtypes.down>,
                  "ffn_down.weight: no weight format is registered for its dtype");
    static_assert(every_layer_holds<typename B::Qkv>(M::layers, first, count,
                                                     &model::Layer::attn_qkv),
                  "attn_qkv.weight is not a matrix {n_embd, 2 x group_count x state_size + "
                  "time_step_rank x state_size} of whole blocks");
    static_assert(every_layer_holds<typename B::Z>(M::layers, first, count,
                                                   &model::Layer::attn_gate),
                  "attn_gate.weight is not a matrix {n_embd, ssm.inner_size} of whole blocks");
    static_assert(every_layer_holds<typename B::Beta>(M::layers, first, count,
                                                      &model::Layer::ssm_beta),
                  "ssm_beta.weight is not a matrix {n_embd, time_step_rank} of whole blocks");
    static_assert(every_layer_holds<typename B::Alpha>(M::layers, first, count,
                                                       &model::Layer::ssm_alpha),
                  "ssm_alpha.weight is not a matrix {n_embd, time_step_rank} of whole blocks");
    static_assert(every_layer_holds<typename B::SsmOut>(M::layers, first, count,
                                                        &model::Layer::ssm_out),
                  "ssm_out.weight is not a matrix {ssm.inner_size, n_embd} of whole blocks");
    static_assert(every_layer_holds<typename B::Gate>(M::layers, first, count, &model::Layer::gate),
                  "ffn_gate.weight is not a matrix {n_embd, n_ff} of whole blocks");
    static_assert(every_layer_holds<typename B::Up>(M::layers, first, count, &model::Layer::up),
                  "ffn_up.weight is not a matrix {n_embd, n_ff} of whole blocks");
    static_assert(every_layer_holds<typename B::Down>(M::layers, first, count, &model::Layer::down),
                  "ffn_down.weight is not a matrix {n_ff, n_embd} of whole blocks");
    static_assert(every_layer_f32(&model::Layer::attn_norm, first, count, M::n_embd),
                  "attn_norm.weight is not an F32 vector of n_embd");
    static_assert(every_layer_f32(&model::Layer::post_attention_norm, first, count, M::n_embd),
                  "post_attention_norm.weight is not an F32 vector of n_embd");
    static_assert(every_layer_f32(&model::Layer::ssm_a, first, count, M::n_v_heads),
                  "ssm_a is not an F32 vector of time_step_rank");
    static_assert(every_layer_f32(&model::Layer::ssm_dt_bias, first, count, M::n_v_heads),
                  "ssm_dt.bias is not an F32 vector of time_step_rank");
    static_assert(every_layer_f32(&model::Layer::ssm_norm, first, count, M::delta_dim),
                  "ssm_norm.weight is not an F32 vector of state_size");
    static_assert(every_layer_f32(&model::Layer::ssm_conv1d, first, count, M::conv_kernel,
                                  M::conv_channels),
                  "ssm_conv1d.weight is not an F32 matrix {conv_kernel, the convolution's "
                  "channels}");
    static_assert(no_layer_has(&model::Layer::q, first, count) &&
                      no_layer_has(&model::Layer::k, first, count) &&
                      no_layer_has(&model::Layer::v, first, count) &&
                      no_layer_has(&model::Layer::o, first, count) &&
                      no_layer_has(&model::Layer::q_norm, first, count) &&
                      no_layer_has(&model::Layer::k_norm, first, count),
                  "a gated delta-net layer has a tensor of attention: attn_q, attn_k, attn_v, "
                  "attn_output, attn_q_norm or attn_k_norm");
    static constexpr bool ok = true;
};
template <class R>
struct AttentionLayersHold {
    using B = typename R::kind;
    using M = Qwen35;
    static constexpr std::size_t first = R::first, count = R::count;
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
    static_assert(every_layer_holds<typename B::Q>(M::layers, first, count, &model::Layer::q),
                  "attn_q.weight is not a matrix {n_embd, 2 x n_head * head_dim} of whole blocks: "
                  "each head's Q and its gate");
    static_assert(every_layer_holds<typename B::K>(M::layers, first, count, &model::Layer::k),
                  "attn_k.weight is not a matrix {n_embd, n_head_kv * head_dim} of whole blocks");
    static_assert(every_layer_holds<typename B::V>(M::layers, first, count, &model::Layer::v),
                  "attn_v.weight is not a matrix {n_embd, n_head_kv * head_dim} of whole blocks");
    static_assert(every_layer_holds<typename B::O>(M::layers, first, count, &model::Layer::o),
                  "attn_output.weight is not a matrix {n_head * head_dim, n_embd} of whole blocks");
    static_assert(every_layer_holds<typename B::Gate>(M::layers, first, count, &model::Layer::gate),
                  "ffn_gate.weight is not a matrix {n_embd, n_ff} of whole blocks");
    static_assert(every_layer_holds<typename B::Up>(M::layers, first, count, &model::Layer::up),
                  "ffn_up.weight is not a matrix {n_embd, n_ff} of whole blocks");
    static_assert(every_layer_holds<typename B::Down>(M::layers, first, count, &model::Layer::down),
                  "ffn_down.weight is not a matrix {n_ff, n_embd} of whole blocks");
    static_assert(every_layer_f32(&model::Layer::attn_norm, first, count, M::n_embd),
                  "attn_norm.weight is not an F32 vector of n_embd");
    static_assert(every_layer_f32(&model::Layer::post_attention_norm, first, count, M::n_embd),
                  "post_attention_norm.weight is not an F32 vector of n_embd");
    static_assert(every_layer_f32(&model::Layer::q_norm, first, count, M::head_dim),
                  "attn_q_norm.weight is not an F32 vector of head_dim");
    static_assert(every_layer_f32(&model::Layer::k_norm, first, count, M::head_dim),
                  "attn_k_norm.weight is not an F32 vector of head_dim");
    static_assert(no_layer_has(&model::Layer::attn_qkv, first, count) &&
                      no_layer_has(&model::Layer::attn_gate, first, count) &&
                      no_layer_has(&model::Layer::ssm_beta, first, count) &&
                      no_layer_has(&model::Layer::ssm_alpha, first, count) &&
                      no_layer_has(&model::Layer::ssm_out, first, count) &&
                      no_layer_has(&model::Layer::ssm_a, first, count) &&
                      no_layer_has(&model::Layer::ssm_dt_bias, first, count) &&
                      no_layer_has(&model::Layer::ssm_conv1d, first, count) &&
                      no_layer_has(&model::Layer::ssm_norm, first, count),
                  "a gated attention layer has a tensor of the delta net: attn_qkv, attn_gate or "
                  "an ssm_ tensor");
    static constexpr bool ok = true;
};
template <class R>
constexpr bool layers_hold_their_kind() {
    if constexpr (R::kind::dtypes.delta_net) {
        return DeltaNetLayersHold<R>::ok;
    } else {
        return AttentionLayersHold<R>::ok;
    }
}
template <class... Rs>
constexpr bool every_layer_holds_its_kind(LayerRuns<Rs...>) {
    return (layers_hold_their_kind<Rs>() && ...);
}
static_assert(every_layer_holds_its_kind(Qwen35::Runs{}));
static_assert(ModelMatrices<Qwen35>);

// The embedding and the output matrix are their handles. A tied file's output is
// token_embd.weight.
static_assert(format_registered<Qwen35::token_embd.dtype>,
              "token_embd.weight: no weight format is registered for its dtype");
static_assert(format_registered<Qwen35::output.dtype>,
              "output.weight: no weight format is registered for its dtype");
static_assert(Qwen35::Embd::holds(Qwen35::token_embd),
              "token_embd.weight is not a matrix {n_embd, n_vocab} of whole blocks of its format");
static_assert(Qwen35::tied_output || Qwen35::Output::holds(Qwen35::output),
              "output.weight is not a matrix {n_embd, n_vocab} of whole blocks of its format");
static_assert(Qwen35::output_norm.dtype == DType::F32 && Qwen35::output_norm.n_dims == 1 &&
                  Qwen35::output_norm.dims[0] == Qwen35::n_embd,
              "output_norm.weight is not an F32 vector of n_embd");
} // namespace mk

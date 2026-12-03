#pragma once
#include "config/config.hpp"
#include "megakernel/effects.hpp"
#include "megakernel/schedule.hpp"

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

// The megakernel's phases as declarations: the buffers they use and what each phase touches
// (its effects), the schedule of a decode step, and the grid it runs on. megakernel.cu defines
// what each phase runs. The proofs and the sizes derived from these declarations (effects.hpp)
// need nothing else, so a host test evaluates them for any model and grid. nvcc compiles this
// header: C++20 only.
namespace mk {
// What the kernel derives from the model's numbers.
template <MegakernelConfig C>
constexpr unsigned kQ = C::Model::n_head * C::Model::head_dim; // the width of Q and of kqv_out
// Cache entries per layer and position.
template <MegakernelConfig C>
constexpr unsigned kKvPerPos = C::Model::n_head_kv * C::Model::head_dim;
template <MegakernelConfig C>
constexpr unsigned kGroup = C::Model::n_head / C::Model::n_head_kv; // query heads per KV head
// The longest vector xs holds.
template <MegakernelConfig C>
constexpr unsigned kWidest = std::max({C::Model::n_embd, kQ<C>, C::Model::n_ff});
// A gated delta net's widths: its q and its k (key heads of delta_dim), its v and its output
// (value heads of delta_dim), and the channels of its convolution, q, k and v stacked.
template <MegakernelConfig C>
constexpr unsigned kKeyDim = C::Model::n_k_heads * C::Model::delta_dim;
template <MegakernelConfig C>
constexpr unsigned kValueDim = C::Model::n_v_heads * C::Model::delta_dim;
template <MegakernelConfig C>
constexpr unsigned kConvChannels = 2 * kKeyDim<C> + kValueDim<C>;

// Attention splits a grid of `blocks` by KV head: block b works for KV head b % n_head_kv, as
// its member b / n_head_kv. Every KV head gets the same number of members, so up to
// n_head_kv - 1 blocks at the end of the grid sit attention out.
template <MegakernelConfig C>
constexpr unsigned attention_members(unsigned blocks) {
    return blocks / C::Model::n_head_kv;
}

// The buffers the phases use, as the types their effects name.
namespace buf {
// Device memory, written and read within a step. A buffer that every block reads whole states
// its bytes, which effects.hpp counts as read again.
template <MegakernelConfig C>
struct Residual { // the stream entering the layer: the embedding or the layer before wrote it
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * C::Model::n_embd;
    }
};
template <MegakernelConfig C>
struct Qcur {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * kQ<C>;
    }
};
template <MegakernelConfig C>
struct Kcur {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * kKvPerPos<C>;
    }
};
template <MegakernelConfig C>
struct Vcur {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * kKvPerPos<C>;
    }
};
struct Partials { // each block's part of the attention softmax
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
template <MegakernelConfig C>
struct KqvOut {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * kQ<C>;
    }
};
template <MegakernelConfig C>
struct FfnInp {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * C::Model::n_embd;
    }
};
template <MegakernelConfig C>
struct FfnSwiglu {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * C::Model::n_ff;
    }
};
template <MegakernelConfig C>
struct LayerOut { // l_out: the stream entering the next layer
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * C::Model::n_embd;
    }
};
struct ResultOutput { // the logits
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
struct Best { // each block's best logit and its token
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
struct Token { // the step's most likely next token
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};

// A gated attention's Q and gate projection: each query head's Q, then its gate.
template <MegakernelConfig C>
struct QG {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * 2 * kQ<C>;
    }
};
struct KqvPregate { // gated attention before its gate, kept to tell the two apart
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
// A gated delta net's buffers. Its projection of the stream to q, k and v, before the
// convolution; kept to tell the two apart.
struct QkvMixed {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
template <MegakernelConfig C>
struct ConvOut { // q, k and v after the convolution and SiLU
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * kConvChannels<C>;
    }
};
template <MegakernelConfig C>
struct Z { // the output's gate
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * kValueDim<C>;
    }
};
template <MegakernelConfig C>
struct Beta { // each value head's write strength, through a sigmoid
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * C::Model::n_v_heads;
    }
};
template <MegakernelConfig C>
struct Decay { // g: the log of each value head's decay of its state
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * C::Model::n_v_heads;
    }
};
template <MegakernelConfig C>
struct CoreOut { // the delta rule's output, before its gated norm
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * kValueDim<C>;
    }
};
struct GatedNorm { // the gated norm of the delta rule's output, kept by block 0
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
struct AttnOut { // the mixer's output projection, before the residual
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};

// The layer's K and V of every earlier position: it outlives the step.
template <MegakernelConfig C>
struct KvCache {
    static constexpr fusion::Scope scope = fusion::Scope::State;
    static constexpr std::uint64_t bytes_per_position =
        2 * std::uint64_t{kKvPerPos<C>} * sizeof(typename C::Kv::Bits);
};
// A gated delta net's recurrent state, of a fixed size, F32 as llama.cpp keeps it. Its
// convolution's: the last conv_kernel - 1 inputs of each channel, channel by channel.
template <MegakernelConfig C>
struct ConvState {
    static constexpr fusion::Scope scope = fusion::Scope::State;
    static constexpr std::uint64_t bytes =
        sizeof(float) * std::uint64_t{C::Model::conv_kernel - 1} * kConvChannels<C>;
};
// And its delta rule's: a delta_dim x delta_dim matrix for each value head, row by row.
template <MegakernelConfig C>
struct SsmState {
    static constexpr fusion::Scope scope = fusion::Scope::State;
    static constexpr std::uint64_t bytes =
        sizeof(float) * std::uint64_t{kValueDim<C>} * C::Model::delta_dim;
};

// Shared memory, one __shared__ array each, in the order the kernel declares them. Each is a
// type of the configuration, not of a layer's kind, and so is each array: every kind's layer
// uses the same ones, and a step's shared memory is the most any kind needs, not a sum.
template <MegakernelConfig C>
struct AttnQ { // attention's query heads of a group, normed and rotated
    static constexpr fusion::Scope scope = fusion::Scope::Block;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * kGroup<C> * C::Model::head_dim;
    }
};
template <MegakernelConfig C>
struct AttnK { // this position's K
    static constexpr fusion::Scope scope = fusion::Scope::Block;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * C::Model::head_dim;
    }
};
template <MegakernelConfig C>
struct AttnV { // this position's V
    static constexpr fusion::Scope scope = fusion::Scope::Block;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * C::Model::head_dim;
    }
};
template <MegakernelConfig C>
struct WarpMax { // each warp's largest score, for each query head of the group
    static constexpr fusion::Scope scope = fusion::Scope::Block;
    static constexpr std::uint64_t bytes(fusion::GridShape g) {
        return sizeof(float) * g.warps_per_block * kGroup<C>;
    }
};
template <MegakernelConfig C>
struct WarpSum { // each warp's sum of exp(score - max)
    static constexpr fusion::Scope scope = fusion::Scope::Block;
    static constexpr std::uint64_t bytes(fusion::GridShape g) {
        return sizeof(float) * g.warps_per_block * kGroup<C>;
    }
};
template <MegakernelConfig C>
struct WarpAcc { // each warp's sum of exp(score - max) * V
    static constexpr fusion::Scope scope = fusion::Scope::Block;
    static constexpr std::uint64_t bytes(fusion::GridShape g) {
        return sizeof(float) * g.warps_per_block * kGroup<C> * C::Model::head_dim;
    }
};
template <MegakernelConfig C>
struct MergeMax { // the merge's largest score of each member
    static constexpr fusion::Scope scope = fusion::Scope::Block;
    static constexpr std::uint64_t bytes(fusion::GridShape g) {
        return sizeof(float) * kGroup<C> * attention_members<C>(g.blocks);
    }
};
template <MegakernelConfig C>
struct MergeSum { // the merge's sum of each member
    static constexpr fusion::Scope scope = fusion::Scope::Block;
    static constexpr std::uint64_t bytes(fusion::GridShape g) {
        return sizeof(float) * kGroup<C> * attention_members<C>(g.blocks);
    }
};
template <MegakernelConfig C>
struct Xs { // the vector of a phase's matrix products
    static constexpr fusion::Scope scope = fusion::Scope::Block;
    static constexpr std::uint64_t bytes(fusion::GridShape) {
        return sizeof(float) * kWidest<C>;
    }
};
struct Scratch { // one value per warp
    static constexpr fusion::Scope scope = fusion::Scope::Block;
    static constexpr std::uint64_t bytes(fusion::GridShape g) {
        return sizeof(float) * g.warps_per_block;
    }
};
struct WarpLogit { // each warp's best logit
    static constexpr fusion::Scope scope = fusion::Scope::Block;
    static constexpr std::uint64_t bytes(fusion::GridShape g) {
        return sizeof(float) * g.warps_per_block;
    }
};
struct WarpToken { // and its token
    static constexpr fusion::Scope scope = fusion::Scope::Block;
    static constexpr std::uint64_t bytes(fusion::GridShape g) {
        return sizeof(unsigned) * g.warps_per_block;
    }
};
} // namespace buf

// A block fills its own copy of shared buffer B before it reads it: no value enters it from
// another op.
template <class B>
using Fill = fusion::Wr<B, fusion::PerBlock>;

// A buffer of floats, as many as it holds: what an operation over it splits by rows.
template <class B>
constexpr unsigned kWidth = static_cast<unsigned>(B::bytes(fusion::GridShape{}) / sizeof(float));
// A buffer that is not a template of the configuration, as an operation names its buffers.
template <MegakernelConfig>
using AttnOutOf = buf::AttnOut;

// The tensors of a kind of layer that operations name. A matrix's handle is the kind's member of
// its name (Ms::Q); a norm's weight is an F32 vector.
namespace tensor {
template <class Ms>
using Q = typename Ms::Q;
template <class Ms>
using K = typename Ms::K;
template <class Ms>
using V = typename Ms::V;
template <class Ms>
using O = typename Ms::O;
template <class Ms>
using Gate = typename Ms::Gate;
template <class Ms>
using Up = typename Ms::Up;
template <class Ms>
using Down = typename Ms::Down;
template <class Ms>
using Qkv = typename Ms::Qkv; // a gated delta net's q, k and v
template <class Ms>
using Z = typename Ms::Z; // its output's gate
template <class Ms>
using Beta = typename Ms::Beta;
template <class Ms>
using Alpha = typename Ms::Alpha;
template <class Ms>
using SsmOut = typename Ms::SsmOut;
template <class Ms>
using Output = typename Ms::Output;
struct AttnNorm {};
struct FfnNorm {};
struct OutputNorm {};
} // namespace tensor

// An operation is a type: one step of a phase's work, by every block. effects says what it
// touches, and how the grid splits each buffer, for configuration C; weights, the bytes of the
// matrices it streams, read from Ms; one that needs a block of exactly n threads states
// threads = n. Its body is in ops/, and megakernel.cu's run(op, step) binds it to a layer.
// In, Out, Res and Keep are buffers, each a template of the configuration; W a matrix of
// tensor::.

// RMSNorm of In with weight Norm into xs, by every block.
template <template <MegakernelConfig> class In, class Norm>
struct RmsNorm {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<In<C>>, Fill<buf::Xs<C>>, Fill<buf::Scratch>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
};
// In into xs, by every block.
template <template <MegakernelConfig> class In>
struct Load {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<In<C>>, Fill<buf::Xs<C>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
};
// Out = W xs; the grid's warps split W's rows.
template <template <class> class W, template <MegakernelConfig> class Out>
struct MatVec {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Wr<Out<C>, fusion::Rows<kWidth<Out<C>>>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<W<Ms>>;
};
// Out = W xs + Res, and each of Keep = W xs: a warp adds the rows of Res it writes.
template <template <class> class W, template <MegakernelConfig> class Res,
          template <MegakernelConfig> class Out, template <MegakernelConfig> class... Keep>
struct MatVecAdd {
    template <MegakernelConfig C>
    using effects =
        fusion::Effects<fusion::Rd<Res<C>, fusion::Rows<kWidth<Out<C>>>>,
                        fusion::Wr<Keep<C>, fusion::Rows<kWidth<Out<C>>>>...,
                        fusion::Wr<Out<C>, fusion::Rows<kWidth<Out<C>>>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<W<Ms>>;
};
// Out = silu(Gate xs) * (Up xs); a warp does both rows.
template <template <class> class Gate, template <class> class Up,
          template <MegakernelConfig> class Out>
struct SwiGlu {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Wr<Out<C>, fusion::Rows<kWidth<Out<C>>>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<Gate<Ms>, Up<Ms>>;
};

// Attention's first half: every block sums its part of the softmax of one KV head's query
// heads, after their q_norm, k_norm and RoPE. Every member of a KV head reads its heads of Q, K
// and V and its cached positions; the first member, block kv_head, appends this position to the
// cache. One operation: reading the cache and appending to it are one owner's, in order.
struct AttentionPart {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::Qcur<C>>, fusion::Rd<buf::Kcur<C>>,
                                    fusion::Rd<buf::Vcur<C>>, fusion::Rd<buf::KvCache<C>>,
                                    fusion::Up<buf::KvCache<C>, fusion::Units<C::Model::n_head_kv>>,
                                    fusion::Wr<buf::Partials, fusion::PerBlock>,
                                    Fill<buf::AttnQ<C>>, Fill<buf::AttnK<C>>, Fill<buf::AttnV<C>>,
                                    Fill<buf::WarpMax<C>>, Fill<buf::WarpSum<C>>,
                                    Fill<buf::WarpAcc<C>>, Fill<buf::Scratch>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
    // It merges its warps with one thread per dimension of each query head of the group.
    template <MegakernelConfig C>
    static constexpr unsigned threads = kGroup<C> * C::Model::head_dim;
};
// Its second half: block kv_head reads its members' partials, unit kv_head, and writes its
// query heads.
struct AttentionMerge {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::Partials, fusion::Units<C::Model::n_head_kv>>,
                                    fusion::Wr<buf::KqvOut<C>, fusion::Units<C::Model::n_head_kv>>,
                                    Fill<buf::MergeMax<C>>, Fill<buf::MergeSum<C>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
    // One thread per dimension of each query head of the group.
    template <MegakernelConfig C>
    static constexpr unsigned threads = kGroup<C> * C::Model::head_dim;
};
// A gated attention's (qwen35's) first half: AttentionPart's, with one thread per dimension of a
// head, and each query head's Q the first half of its values in QG.
struct GatedAttentionPart {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::QG<C>>, fusion::Rd<buf::Kcur<C>>,
                                    fusion::Rd<buf::Vcur<C>>, fusion::Rd<buf::KvCache<C>>,
                                    fusion::Up<buf::KvCache<C>, fusion::Units<C::Model::n_head_kv>>,
                                    fusion::Wr<buf::Partials, fusion::PerBlock>,
                                    Fill<buf::AttnQ<C>>, Fill<buf::AttnK<C>>, Fill<buf::AttnV<C>>,
                                    Fill<buf::WarpMax<C>>, Fill<buf::WarpSum<C>>,
                                    Fill<buf::WarpAcc<C>>, Fill<buf::Scratch>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
    template <MegakernelConfig C>
    static constexpr unsigned threads = C::Model::head_dim;
};
// Its merge, which multiplies each output by the sigmoid of its gate, the second half of its
// head in QG.
struct GatedAttentionMerge {
    template <MegakernelConfig C>
    using effects =
        fusion::Effects<fusion::Rd<buf::Partials, fusion::Units<C::Model::n_head_kv>>,
                        fusion::Rd<buf::QG<C>>,
                        fusion::Wr<buf::KqvPregate, fusion::Units<C::Model::n_head_kv>>,
                        fusion::Wr<buf::KqvOut<C>, fusion::Units<C::Model::n_head_kv>>,
                        Fill<buf::MergeMax<C>>, Fill<buf::MergeSum<C>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
    template <MegakernelConfig C>
    static constexpr unsigned threads = C::Model::head_dim;
};

// A gated delta net's (qwen35's) projection to q, k and v and its convolution: the warp that
// computes row c convolves channel c and owns its state.
template <template <class> class W>
struct ConvProjection {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Wr<buf::QkvMixed, fusion::Rows<kConvChannels<C>>>,
                                    fusion::Wr<buf::ConvOut<C>, fusion::Rows<kConvChannels<C>>>,
                                    fusion::Up<buf::ConvState<C>, fusion::Rows<kConvChannels<C>>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<W<Ms>>;
};
// Its write strength of each value head, sigmoid(W xs).
template <template <class> class W>
struct BetaGate {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Wr<buf::Beta<C>, fusion::Rows<C::Model::n_v_heads>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<W<Ms>>;
};
// Its decay of each value head, softplus(W xs + dt_bias) * a.
template <template <class> class W>
struct DecayGate {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Wr<buf::Decay<C>, fusion::Rows<C::Model::n_v_heads>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<W<Ms>>;
};
// The delta rule. The warp that owns row r of the value heads' states, stacked, rewrites it in
// place and writes output r; it normalizes its head's q and k itself.
struct DeltaRule {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::ConvOut<C>>, fusion::Rd<buf::Beta<C>>,
                                    fusion::Rd<buf::Decay<C>>,
                                    fusion::Up<buf::SsmState<C>, fusion::Rows<kValueDim<C>>>,
                                    fusion::Wr<buf::CoreOut<C>, fusion::Rows<kValueDim<C>>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
};
// The gated RMSNorm of each value head of the rule's output into xs, by every block; block 0
// keeps it.
struct GatedNormHeads {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::CoreOut<C>>, fusion::Rd<buf::Z<C>>,
                                    Fill<buf::Xs<C>>, fusion::Wr<buf::GatedNorm, fusion::One>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
};

// Before and after the layers, which the kernel runs inline. The embedding row, by block 0.
struct Embed {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Wr<buf::Residual<C>, fusion::One>>;
    // shortcut: its one row of the embedding (2 KB for Qwen3-0.6B) is left out, as are the
    // norms' weights; count them when a model's are large enough to matter.
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
};
// The logits of xs, and each block's best one.
struct Logits {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Wr<buf::ResultOutput, fusion::Rows<C::Model::n_vocab>>,
                                    Fill<buf::WarpLogit>, Fill<buf::WarpToken>,
                                    fusion::Wr<buf::Best, fusion::PerBlock>>;
    template <class Ms>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<tensor::Output<Ms>>;
};
// Block 0 picks the step's token from the blocks' best.
struct Pick {
    template <MegakernelConfig C>
    using effects =
        fusion::Effects<fusion::Rd<buf::Best, fusion::One>, fusion::Wr<buf::Token, fusion::One>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
};

// Effects lists, one after the other.
template <class... Es>
struct CatT;
template <class... As>
struct CatT<fusion::Effects<As...>> {
    using type = fusion::Effects<As...>;
};
template <class... As, class... Bs, class... Es>
struct CatT<fusion::Effects<As...>, fusion::Effects<Bs...>, Es...> {
    using type = typename CatT<fusion::Effects<As..., Bs...>, Es...>::type;
};
// What a block needs of operation O, or of the operations Os: the threads the one that states
// them needs, or any_threads.
template <class O, MegakernelConfig C>
constexpr unsigned op_threads() {
    if constexpr (requires { O::template threads<C>; }) {
        return O::template threads<C>;
    } else {
        return fusion::any_threads;
    }
}
template <MegakernelConfig C, class... Os>
constexpr unsigned threads_of_ops() {
    const unsigned need[] = {op_threads<Os, C>()..., fusion::any_threads};
    for (const unsigned n : need) {
        if (n != fusion::any_threads) {
            return n;
        }
    }
    return fusion::any_threads;
}
// A phase as its operations, in order: its effects are theirs, one after the other, and its
// weights their sum.
template <class... Os>
struct PhaseOf {
    template <MegakernelConfig C>
    using effects = typename CatT<typename Os::template effects<C>...>::type;
    template <class Ms>
    static constexpr std::uint64_t weights = (std::uint64_t{0} + ... + Os::template weights<Ms>);
    template <MegakernelConfig C>
    static constexpr unsigned threads = threads_of_ops<C, Os...>();
};

// A phase is a type: what every block does between two barriers. effects says what it
// touches, and how the grid splits each buffer, for configuration C; weights, the bytes of the
// matrices whose rows its warps split, each streamed once a step, read from Ms, the layer's
// kind or, for a phase outside the layers, the model. A phase that needs a block of exactly n
// threads states threads = n; one that states none runs on any. megakernel.cu's
// run(phase, step) does the work.

// Q, K and V of the normed residual stream.
struct QkvPhase {
    using ops = PhaseOf<RmsNorm<buf::Residual, tensor::AttnNorm>, MatVec<tensor::Q, buf::Qcur>,
                        MatVec<tensor::K, buf::Kcur>, MatVec<tensor::V, buf::Vcur>>;
    // Every block norms the whole stream; the grid's warps split each matrix's rows.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::Residual<C>>, Fill<buf::Xs<C>>,
                                    Fill<buf::Scratch>,
                                    fusion::Wr<buf::Qcur<C>, fusion::Rows<kQ<C>>>,
                                    fusion::Wr<buf::Kcur<C>, fusion::Rows<kKvPerPos<C>>>,
                                    fusion::Wr<buf::Vcur<C>, fusion::Rows<kKvPerPos<C>>>>;
    template <class Ms>
    static constexpr std::uint64_t weights =
        fusion::matrix_bytes<typename Ms::Q, typename Ms::K, typename Ms::V>;
};

// Every block sums its part of the softmax of one KV head's query heads.
struct AttentionPartPhase {
    using ops = PhaseOf<AttentionPart>;
    // Every member of a KV head reads its heads of Q, K and V and its cached positions; the
    // first member, block kv_head, appends this position to the cache.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::Qcur<C>>, fusion::Rd<buf::Kcur<C>>,
                                    fusion::Rd<buf::Vcur<C>>, fusion::Rd<buf::KvCache<C>>,
                                    fusion::Up<buf::KvCache<C>, fusion::Units<C::Model::n_head_kv>>,
                                    fusion::Wr<buf::Partials, fusion::PerBlock>,
                                    Fill<buf::AttnQ<C>>, Fill<buf::AttnK<C>>, Fill<buf::AttnV<C>>,
                                    Fill<buf::WarpMax<C>>, Fill<buf::WarpSum<C>>,
                                    Fill<buf::WarpAcc<C>>, Fill<buf::Scratch>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
    // It merges its warps with one thread per dimension of each query head of the group.
    template <MegakernelConfig C>
    static constexpr unsigned threads = kGroup<C> * C::Model::head_dim;
};

// One block per KV head merges the parts into kqv_out.
struct AttentionMergePhase {
    using ops = PhaseOf<AttentionMerge>;
    // Block kv_head reads its members' partials, unit kv_head, and writes its query heads.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::Partials, fusion::Units<C::Model::n_head_kv>>,
                                    fusion::Wr<buf::KqvOut<C>, fusion::Units<C::Model::n_head_kv>>,
                                    Fill<buf::MergeMax<C>>, Fill<buf::MergeSum<C>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
    // One thread per dimension of each query head of the group.
    template <MegakernelConfig C>
    static constexpr unsigned threads = kGroup<C> * C::Model::head_dim;
};

// The output projection, added to the residual stream.
struct OutputPhase {
    using ops = PhaseOf<Load<buf::KqvOut>, MatVecAdd<tensor::O, buf::Residual, buf::FfnInp>>;
    // A warp adds the stream's rows it writes.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::KqvOut<C>>, Fill<buf::Xs<C>>,
                                    fusion::Rd<buf::Residual<C>, fusion::Rows<C::Model::n_embd>>,
                                    fusion::Wr<buf::FfnInp<C>, fusion::Rows<C::Model::n_embd>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<typename Ms::O>;
};

// Gate and up of the normed stream, through SwiGLU. A warp does both rows.
struct FfnPhase {
    using ops = PhaseOf<RmsNorm<buf::FfnInp, tensor::FfnNorm>,
                        SwiGlu<tensor::Gate, tensor::Up, buf::FfnSwiglu>>;
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::FfnInp<C>>, Fill<buf::Xs<C>>,
                                    Fill<buf::Scratch>,
                                    fusion::Wr<buf::FfnSwiglu<C>, fusion::Rows<C::Model::n_ff>>>;
    template <class Ms>
    static constexpr std::uint64_t weights =
        fusion::matrix_bytes<typename Ms::Gate, typename Ms::Up>;
};

// Down, added to the residual stream.
struct DownPhase {
    using ops = PhaseOf<Load<buf::FfnSwiglu>, MatVecAdd<tensor::Down, buf::FfnInp, buf::LayerOut>>;
    // A warp adds the rows of ffn_inp it writes to l_out.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::FfnSwiglu<C>>, Fill<buf::Xs<C>>,
                                    fusion::Rd<buf::FfnInp<C>, fusion::Rows<C::Model::n_embd>>,
                                    fusion::Wr<buf::LayerOut<C>, fusion::Rows<C::Model::n_embd>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<typename Ms::Down>;
};

// A gated attention (qwen35's): Q, its gate, K and V of the normed stream.
struct GatedQkvPhase {
    using ops = PhaseOf<RmsNorm<buf::Residual, tensor::AttnNorm>, MatVec<tensor::Q, buf::QG>,
                        MatVec<tensor::K, buf::Kcur>, MatVec<tensor::V, buf::Vcur>>;
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::Residual<C>>, Fill<buf::Xs<C>>,
                                    Fill<buf::Scratch>,
                                    fusion::Wr<buf::QG<C>, fusion::Rows<2 * kQ<C>>>,
                                    fusion::Wr<buf::Kcur<C>, fusion::Rows<kKvPerPos<C>>>,
                                    fusion::Wr<buf::Vcur<C>, fusion::Rows<kKvPerPos<C>>>>;
    template <class Ms>
    static constexpr std::uint64_t weights =
        fusion::matrix_bytes<typename Ms::Q, typename Ms::K, typename Ms::V>;
};

// Its softmax parts: AttentionPartPhase's, with one thread per dimension of a head.
struct GatedAttentionPartPhase {
    using ops = PhaseOf<GatedAttentionPart>;
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::QG<C>>, fusion::Rd<buf::Kcur<C>>,
                                    fusion::Rd<buf::Vcur<C>>, fusion::Rd<buf::KvCache<C>>,
                                    fusion::Up<buf::KvCache<C>, fusion::Units<C::Model::n_head_kv>>,
                                    fusion::Wr<buf::Partials, fusion::PerBlock>,
                                    Fill<buf::AttnQ<C>>, Fill<buf::AttnK<C>>, Fill<buf::AttnV<C>>,
                                    Fill<buf::WarpMax<C>>, Fill<buf::WarpSum<C>>,
                                    Fill<buf::WarpAcc<C>>, Fill<buf::Scratch>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
    template <MegakernelConfig C>
    static constexpr unsigned threads = C::Model::head_dim;
};

// Its merge, which multiplies each output by the sigmoid of its gate.
struct GatedAttentionMergePhase {
    using ops = PhaseOf<GatedAttentionMerge>;
    template <MegakernelConfig C>
    using effects =
        fusion::Effects<fusion::Rd<buf::Partials, fusion::Units<C::Model::n_head_kv>>,
                        fusion::Rd<buf::QG<C>>,
                        fusion::Wr<buf::KqvPregate, fusion::Units<C::Model::n_head_kv>>,
                        fusion::Wr<buf::KqvOut<C>, fusion::Units<C::Model::n_head_kv>>,
                        Fill<buf::MergeMax<C>>, Fill<buf::MergeSum<C>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
    template <MegakernelConfig C>
    static constexpr unsigned threads = C::Model::head_dim;
};

// A gated delta net (qwen35's): its projections of the normed stream and its convolution. The
// warp that computes row c of q, k and v stacked convolves channel c and owns its state.
struct DeltaInPhase {
    using ops = PhaseOf<RmsNorm<buf::Residual, tensor::AttnNorm>, ConvProjection<tensor::Qkv>,
                        MatVec<tensor::Z, buf::Z>, BetaGate<tensor::Beta>,
                        DecayGate<tensor::Alpha>>;
    template <MegakernelConfig C>
    using effects =
        fusion::Effects<fusion::Rd<buf::Residual<C>>, Fill<buf::Xs<C>>, Fill<buf::Scratch>,
                        fusion::Wr<buf::QkvMixed, fusion::Rows<kConvChannels<C>>>,
                        fusion::Wr<buf::ConvOut<C>, fusion::Rows<kConvChannels<C>>>,
                        fusion::Up<buf::ConvState<C>, fusion::Rows<kConvChannels<C>>>,
                        fusion::Wr<buf::Z<C>, fusion::Rows<kValueDim<C>>>,
                        fusion::Wr<buf::Beta<C>, fusion::Rows<C::Model::n_v_heads>>,
                        fusion::Wr<buf::Decay<C>, fusion::Rows<C::Model::n_v_heads>>>;
    template <class Ms>
    static constexpr std::uint64_t weights =
        fusion::matrix_bytes<typename Ms::Qkv, typename Ms::Z, typename Ms::Beta,
                             typename Ms::Alpha>;
};

// The delta rule. The warp that owns row r of the value heads' states, stacked, rewrites it in
// place and writes output r; it normalizes its head's q and k itself.
struct DeltaRulePhase {
    using ops = PhaseOf<DeltaRule>;
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::ConvOut<C>>, fusion::Rd<buf::Beta<C>>,
                                    fusion::Rd<buf::Decay<C>>,
                                    fusion::Up<buf::SsmState<C>, fusion::Rows<kValueDim<C>>>,
                                    fusion::Wr<buf::CoreOut<C>, fusion::Rows<kValueDim<C>>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
};

// The gated RMSNorm of each value head, which every block computes as it loads the output for
// ssm_out, and ssm_out added to the residual stream.
struct DeltaOutPhase {
    using ops = PhaseOf<GatedNormHeads,
                        MatVecAdd<tensor::SsmOut, buf::Residual, buf::FfnInp, AttnOutOf>>;
    template <MegakernelConfig C>
    using effects =
        fusion::Effects<fusion::Rd<buf::CoreOut<C>>, fusion::Rd<buf::Z<C>>, Fill<buf::Xs<C>>,
                        fusion::Wr<buf::GatedNorm, fusion::One>,
                        fusion::Rd<buf::Residual<C>, fusion::Rows<C::Model::n_embd>>,
                        fusion::Wr<buf::AttnOut, fusion::Rows<C::Model::n_embd>>,
                        fusion::Wr<buf::FfnInp<C>, fusion::Rows<C::Model::n_embd>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<typename Ms::SsmOut>;
};

// The phases before and after the layers, which the kernel runs inline. The embedding row, by
// block 0.
struct EmbedPhase {
    using ops = PhaseOf<Embed>;
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Wr<buf::Residual<C>, fusion::One>>;
    // shortcut: its one row of the embedding (2 KB for Qwen3-0.6B) is left out, as are the
    // norms' weights; count them when a model's are large enough to matter.
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
};
// The logits of the normed stream, and each block's best one.
struct LogitsPhase {
    using ops = PhaseOf<RmsNorm<buf::LayerOut, tensor::OutputNorm>, Logits>;
    template <MegakernelConfig C>
    using effects =
        fusion::Effects<fusion::Rd<buf::LayerOut<C>>, Fill<buf::Xs<C>>, Fill<buf::Scratch>,
                        fusion::Wr<buf::ResultOutput, fusion::Rows<C::Model::n_vocab>>,
                        Fill<buf::WarpLogit>, Fill<buf::WarpToken>,
                        fusion::Wr<buf::Best, fusion::PerBlock>>;
    template <class Ms>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<typename Ms::Output>;
};
// Block 0 picks the step's token from the blocks' best.
struct PickPhase {
    using ops = PhaseOf<Pick>;
    template <MegakernelConfig C>
    using effects =
        fusion::Effects<fusion::Rd<buf::Best, fusion::One>, fusion::Wr<buf::Token, fusion::One>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
};

// The schedule of one layer: its phases, in the order every block runs them. A kind of layer
// names its own as Phases. To swap a phase, or to reorder, change its list.
template <class... Ps>
struct PhaseList {
    static constexpr unsigned count = sizeof...(Ps);
};
// A layer of attention and a SwiGLU feed-forward network: a qwen3 layer.
using LayerPhases = PhaseList<QkvPhase, AttentionPartPhase, AttentionMergePhase, OutputPhase,
                              FfnPhase, DownPhase>;
// qwen35's two: a gated attention, and a gated delta net, each with the feed-forward network.
using GatedAttentionPhases = PhaseList<GatedQkvPhase, GatedAttentionPartPhase,
                                       GatedAttentionMergePhase, OutputPhase, FfnPhase, DownPhase>;
using DeltaNetPhases = PhaseList<DeltaInPhase, DeltaRulePhase, DeltaOutPhase, FfnPhase, DownPhase>;

// A phase that names its operations as ops declares what they do: their effects one after the
// other, the threads one states and the sum of their weights. One that names none, a composite,
// declares its own.
template <class P, MegakernelConfig C>
constexpr bool ops_agree() {
    if constexpr (requires { typename P::ops; }) {
        return std::is_same_v<typename P::template effects<C>,
                              typename P::ops::template effects<C>> &&
               op_threads<P, C>() == P::ops::template threads<C>;
    } else {
        return true;
    }
}
template <class P, class Ms>
constexpr bool weights_agree() {
    if constexpr (requires { typename P::ops; }) {
        return P::template weights<Ms> == P::ops::template weights<Ms>;
    } else {
        return true;
    }
}
// A phase as effects.hpp's proofs take it: its effects and the threads it needs for
// configuration C, and the weights of the matrices Ms names, asked only of a model with matrix
// handles.
template <class P, MegakernelConfig C, class Ms = typename C::Model>
struct PhaseOp {
    using effects = typename P::template effects<C>;
    static_assert(ops_agree<P, C>(),
                  "a phase's effects or threads are not its operations', one after the other");
    static constexpr unsigned threads = [] {
        if constexpr (requires { P::template threads<C>; }) {
            return P::template threads<C>;
        } else {
            return fusion::any_threads;
        }
    }();
    static constexpr std::uint64_t weight_bytes() {
        static_assert(weights_agree<P, Ms>(), "a phase's weights are not the sum of its operations'");
        return P::template weights<Ms>;
    }
};
// The phases of a layer of kind B, its Phases, as ops, each followed by the barrier the kernel
// runs after it.
template <MegakernelConfig C, class B, class... Ps>
auto layer_ops(PhaseList<Ps...>) -> decltype(std::tuple_cat(
    std::declval<std::tuple<PhaseOp<Ps, C, B>, fusion::Barrier>>()...));
template <MegakernelConfig C, class B>
using LayerOps = decltype(layer_ops<C, B>(typename B::Phases{}));

// A decode step: the embedding and a barrier, the model's layers, one run of a kind's layer
// ops for each of its runs, the logits and a barrier, then the pick.
template <MegakernelConfig C, class... Rs>
auto step_ops(LayerRuns<Rs...>) -> fusion::Launch<
    fusion::Run<1, std::tuple<PhaseOp<EmbedPhase, C>, fusion::Barrier>>,
    fusion::Run<Rs::count, LayerOps<C, typename Rs::kind>>...,
    fusion::Run<1, std::tuple<PhaseOp<LogitsPhase, C>, fusion::Barrier, PhaseOp<PickPhase, C>>>>;
template <MegakernelConfig C>
using StepOps = decltype(step_ops<C>(typename C::Model::Runs{}));

// A State buffer S has a slot for each layer whose kind declares it, in layer order: the slots
// of the runs before layer `first`, then its run's. Layer l of run R has slot
// first_slot<C, S, R> + (l - R::first), a constant apart from l: l itself when every kind
// declares S.
template <MegakernelConfig C, class S, class... Rs>
constexpr std::uint32_t slots_before(LayerRuns<Rs...>, std::uint32_t first) {
    return (std::uint32_t{0} + ... +
            (Rs::first < first && fusion::touches<S, LayerOps<C, typename Rs::kind>> ? Rs::count
                                                                                     : 0));
}
template <MegakernelConfig C, class S, class R>
constexpr std::uint32_t first_slot = slots_before<C, S>(typename C::Model::Runs{}, R::first);
// The slots of S: the layers whose kind declares it.
template <MegakernelConfig C, class S>
constexpr std::uint32_t slots = slots_before<C, S>(typename C::Model::Runs{}, C::Model::n_layer);

// Whether a kind's layer keeps a state of a fixed size: a recurrent state.
template <MegakernelConfig C, class B>
constexpr bool kKeepsFixedState = fusion::fixed_bytes(fusion::BuffersOf<LayerOps<C, B>>{}) > 0;

// H6 on a grid of `warps` warps: every Rows<n> that the effects of schedule S name gives each
// of its n rows exactly one warp, as rows_of splits them.
template <class S>
constexpr bool rows_partitioned(unsigned warps) {
    const auto& v = fusion::Flat<S>::values;
    for (unsigned i = 0; i < fusion::Flat<S>::accesses; ++i) {
        const fusion::Part p = v.acc[i].part;
        if (p.over == fusion::Over::Rows &&
            !partitions(rows_of, static_cast<unsigned>(p.n), warps)) {
            return false;
        }
    }
    return true;
}

// What every slot of a step's State buffers holds: of a fixed size, and per position.
template <MegakernelConfig C>
constexpr std::uint64_t kStateBytesFixed = fusion::state_bytes_fixed(StepOps<C>{});
template <MegakernelConfig C>
constexpr std::uint64_t kStateBytesPerPos = fusion::state_bytes_per_position(StepOps<C>{});
// Whether weights of weight_bytes, the State buffers of a fixed size and n_ctx positions of
// those that grow with them fit in the device memory of C's GPU. The kernel asserts it.
template <MegakernelConfig C>
MK_HOST_DEVICE constexpr bool fits_device(std::uint64_t weight_bytes, std::uint64_t n_ctx) {
    return fits_device_memory(weight_bytes, kStateBytesFixed<C>, kStateBytesPerPos<C>, n_ctx,
                              C::Gpu::device_memory);
}

// The megakernel's grid for configuration C: blocks of the threads every phase of every kind
// accepts and, on every SM of its GPU, the blocks per SM C prefers, moved into the range its
// model allows there. Here, not in config.hpp, because both come from the phases above.
template <MegakernelConfig C>
struct Grid {
    static constexpr unsigned threads = fusion::BlockThreads<fusion::Once<StepOps<C>>>::value;
    static constexpr unsigned warps_per_block = threads / warp_size;
    static_assert(threads % warp_size == 0, "a block is a whole number of warps");

    static constexpr BlocksPerSm range = blocks_per_sm_range<typename C::Gpu>(
        threads, C::Model::n_head_kv, C::Model::n_vocab, [](unsigned b) {
            return fusion::shared_bytes(StepOps<C>{}, {C::Gpu::sms * b, warps_per_block});
        });
    // An empty range, by the limit that empties it.
    static_assert(!range.empty() || range.binds != Limit::BlocksPerSm,
                  "no blocks per SM run the megakernel: giving every KV head a block takes more "
                  "blocks per SM than the GPU's max_blocks_per_sm");
    static_assert(!range.empty() || range.binds != Limit::ThreadsPerSm,
                  "no blocks per SM run the megakernel: the fewest that give every KV head a "
                  "block have more threads than the GPU's threads_per_sm");
    static_assert(!range.empty() || range.binds != Limit::SharedPerBlock,
                  "no blocks per SM run the megakernel: at the fewest that give every KV head a "
                  "block, a block needs more shared memory than it may opt in to, the GPU's "
                  "max_dynamic_shared_bytes");
    static_assert(!range.empty() || range.binds != Limit::SharedPerSm,
                  "no blocks per SM run the megakernel: the fewest that give every KV head a "
                  "block do not fit in the shared memory of one SM, the GPU's shared_per_sm");
    static_assert(!range.empty() || range.binds != Limit::Split32Bits,
                  "no blocks per SM run the megakernel: the fewest that give every KV head a "
                  "block have more warps * n_vocab than 32 bits hold, which rows_of computes in");

    static constexpr unsigned blocks_per_sm = range.clamp(C::preferred_blocks_per_sm);
    static constexpr unsigned blocks        = C::Gpu::sms * blocks_per_sm;
    static constexpr unsigned warps         = blocks * warps_per_block;

    // A block's shared memory on this grid: every Block buffer of the step. Up to 48 KB they
    // are __shared__ variables; past it, places in one array of dynamic shared memory.
    static constexpr std::uint64_t shared_bytes =
        fusion::shared_bytes(StepOps<C>{}, {blocks, warps_per_block});
    static constexpr bool dynamic_shared = !fits_static_shared_memory(shared_bytes);
};

// The build's grid, as a Block buffer's size takes it.
template <MegakernelConfig C>
constexpr fusion::GridShape shape_of = {Grid<C>::blocks, Grid<C>::warps_per_block};
} // namespace mk

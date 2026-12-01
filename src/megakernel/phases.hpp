#pragma once
#include "config/config.hpp"
#include "megakernel/effects.hpp"

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <utility>

// The megakernel's phases as declarations: the buffers they use and what each phase touches
// (its effects), and the schedule of a decode step. megakernel.cu defines what each phase
// runs. The proofs and the sizes derived from these declarations (effects.hpp) need nothing
// else, so a host test evaluates them for any model and grid. nvcc compiles this header: C++20
// only.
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

// Attention splits a grid of `blocks` by KV head: block b works for KV head b % n_head_kv, as
// its member b / n_head_kv. Every KV head gets the same number of members, so up to
// n_head_kv - 1 blocks at the end of the grid sit attention out.
template <MegakernelConfig C>
constexpr unsigned attention_members(unsigned blocks) {
    return blocks / C::Model::n_head_kv;
}

// The build's grid, as a Block buffer's size takes it.
template <MegakernelConfig C>
constexpr fusion::GridShape shape_of = {Grid<C>::blocks, Grid<C>::warps_per_block};

// The buffers the phases use, as the types their effects name.
namespace buf {
// Device memory, written and read within a step.
struct Residual { // the stream entering the layer: the embedding or the layer before wrote it
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
struct Qcur {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
struct Kcur {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
struct Vcur {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
struct Partials { // each block's part of the attention softmax
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
struct KqvOut {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
struct FfnInp {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
struct FfnSwiglu {
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
};
struct LayerOut { // l_out: the stream entering the next layer
    static constexpr fusion::Scope scope = fusion::Scope::Grid;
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

// The layer's K and V of every earlier position: it outlives the step.
template <MegakernelConfig C>
struct KvCache {
    static constexpr fusion::Scope scope = fusion::Scope::State;
    static constexpr std::uint64_t bytes_per_position =
        2 * std::uint64_t{kKvPerPos<C>} * sizeof(typename C::Kv::Bits);
};

// Shared memory, one __shared__ array each, in the order the kernel declares them.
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

// A phase is a type: what every block does between two barriers. effects says what it
// touches, and how the grid splits each buffer, for configuration C. megakernel.cu's
// run(phase, step) does the work.

// Q, K and V of the normed residual stream.
struct QkvPhase {
    // Every block norms the whole stream; the grid's warps split each matrix's rows.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::Residual>,
                                    fusion::Wr<buf::Qcur, fusion::Rows<kQ<C>>>,
                                    fusion::Wr<buf::Kcur, fusion::Rows<kKvPerPos<C>>>,
                                    fusion::Wr<buf::Vcur, fusion::Rows<kKvPerPos<C>>>,
                                    Fill<buf::Xs<C>>, Fill<buf::Scratch>>;
};

// Every block sums its part of the softmax of one KV head's query heads.
struct AttentionPartPhase {
    // Every member of a KV head reads its heads of Q, K and V and its cached positions; the
    // first member, block kv_head, appends this position to the cache.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::Qcur>, fusion::Rd<buf::Kcur>,
                                    fusion::Rd<buf::Vcur>, fusion::Rd<buf::KvCache<C>>,
                                    fusion::Up<buf::KvCache<C>, fusion::Units<C::Model::n_head_kv>>,
                                    fusion::Wr<buf::Partials, fusion::PerBlock>,
                                    Fill<buf::AttnQ<C>>, Fill<buf::AttnK<C>>, Fill<buf::AttnV<C>>,
                                    Fill<buf::WarpMax<C>>, Fill<buf::WarpSum<C>>,
                                    Fill<buf::WarpAcc<C>>, Fill<buf::Scratch>>;
};

// One block per KV head merges the parts into kqv_out.
struct AttentionMergePhase {
    // Block kv_head reads its members' partials and writes its query heads.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::Partials>,
                                    fusion::Wr<buf::KqvOut, fusion::Units<C::Model::n_head_kv>>,
                                    Fill<buf::MergeMax<C>>, Fill<buf::MergeSum<C>>>;
};

// The output projection, added to the residual stream.
struct OutputPhase {
    // A warp adds the stream's rows it writes.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::KqvOut>,
                                    fusion::Rd<buf::Residual, fusion::Rows<C::Model::n_embd>>,
                                    fusion::Wr<buf::FfnInp, fusion::Rows<C::Model::n_embd>>,
                                    Fill<buf::Xs<C>>>;
};

// Gate and up of the normed stream, through SwiGLU. A warp does both rows.
struct FfnPhase {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::FfnInp>,
                                    fusion::Wr<buf::FfnSwiglu, fusion::Rows<C::Model::n_ff>>,
                                    Fill<buf::Xs<C>>, Fill<buf::Scratch>>;
};

// Down, added to the residual stream.
struct DownPhase {
    // A warp adds the rows of ffn_inp it writes to l_out.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::FfnSwiglu>,
                                    fusion::Rd<buf::FfnInp, fusion::Rows<C::Model::n_embd>>,
                                    fusion::Wr<buf::LayerOut, fusion::Rows<C::Model::n_embd>>,
                                    Fill<buf::Xs<C>>>;
};

// The phases before and after the layers, which the kernel runs inline. The embedding row, by
// block 0.
struct EmbedPhase {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Wr<buf::Residual, fusion::One>>;
};
// The logits of the normed stream, and each block's best one.
struct LogitsPhase {
    template <MegakernelConfig C>
    using effects =
        fusion::Effects<fusion::Rd<buf::LayerOut>, Fill<buf::Xs<C>>, Fill<buf::Scratch>,
                        fusion::Wr<buf::ResultOutput, fusion::Rows<C::Model::n_vocab>>,
                        Fill<buf::WarpLogit>, Fill<buf::WarpToken>,
                        fusion::Wr<buf::Best, fusion::PerBlock>>;
};
// Block 0 picks the step's token from the blocks' best.
struct PickPhase {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::Best>, fusion::Wr<buf::Token, fusion::One>>;
};

// The schedule of one layer: its phases, in the order every block runs them. To swap a
// phase, or to reorder, change this list.
template <class... Ps>
struct PhaseList {
    static constexpr unsigned count = sizeof...(Ps);
};
using LayerPhases = PhaseList<QkvPhase, AttentionPartPhase, AttentionMergePhase, OutputPhase,
                              FfnPhase, DownPhase>;

// A phase as effects.hpp's proofs take it: its effects for configuration C.
template <class P, MegakernelConfig C>
struct PhaseOp {
    using effects = typename P::template effects<C>;
};
// A layer's phases as ops, each followed by the barrier the kernel runs after it.
template <MegakernelConfig C, class... Ps>
auto layer_ops(PhaseList<Ps...>)
    -> decltype(std::tuple_cat(std::declval<std::tuple<PhaseOp<Ps, C>, fusion::Barrier>>()...));
template <MegakernelConfig C, class Phases = LayerPhases>
using LayerOps = decltype(layer_ops<C>(Phases{}));

// A decode step: the embedding and a barrier, every layer, the logits and a barrier, then the
// pick. A test swaps in other phases for the layer.
template <MegakernelConfig C, class Phases = LayerPhases>
using StepOps = fusion::Launch<
    fusion::Run<1, std::tuple<PhaseOp<EmbedPhase, C>, fusion::Barrier>>,
    fusion::Run<C::Model::n_layer, LayerOps<C, Phases>>,
    fusion::Run<1, std::tuple<PhaseOp<LogitsPhase, C>, fusion::Barrier, PhaseOp<PickPhase, C>>>>;
} // namespace mk

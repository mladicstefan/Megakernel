#pragma once
#include "config/config.hpp"
#include "megakernel/effects.hpp"
#include "megakernel/schedule.hpp"

#include <algorithm>
#include <cstdint>
#include <tuple>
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
// touches, and how the grid splits each buffer, for configuration C; weights, the bytes of the
// matrices whose rows its warps split, each streamed once a step. megakernel.cu's
// run(phase, step) does the work.

// Q, K and V of the normed residual stream.
struct QkvPhase {
    // Every block norms the whole stream; the grid's warps split each matrix's rows.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::Residual<C>>,
                                    fusion::Wr<buf::Qcur<C>, fusion::Rows<kQ<C>>>,
                                    fusion::Wr<buf::Kcur<C>, fusion::Rows<kKvPerPos<C>>>,
                                    fusion::Wr<buf::Vcur<C>, fusion::Rows<kKvPerPos<C>>>,
                                    Fill<buf::Xs<C>>, Fill<buf::Scratch>>;
    template <MegakernelConfig C>
    static constexpr std::uint64_t weights =
        fusion::matrix_bytes<typename C::Model::Q, typename C::Model::K, typename C::Model::V>;
};

// Every block sums its part of the softmax of one KV head's query heads.
struct AttentionPartPhase {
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
    template <MegakernelConfig C>
    static constexpr std::uint64_t weights = 0;
};

// One block per KV head merges the parts into kqv_out.
struct AttentionMergePhase {
    // Block kv_head reads its members' partials, unit kv_head, and writes its query heads.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::Partials, fusion::Units<C::Model::n_head_kv>>,
                                    fusion::Wr<buf::KqvOut<C>, fusion::Units<C::Model::n_head_kv>>,
                                    Fill<buf::MergeMax<C>>, Fill<buf::MergeSum<C>>>;
    template <MegakernelConfig C>
    static constexpr std::uint64_t weights = 0;
};

// The output projection, added to the residual stream.
struct OutputPhase {
    // A warp adds the stream's rows it writes.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::KqvOut<C>>,
                                    fusion::Rd<buf::Residual<C>, fusion::Rows<C::Model::n_embd>>,
                                    fusion::Wr<buf::FfnInp<C>, fusion::Rows<C::Model::n_embd>>,
                                    Fill<buf::Xs<C>>>;
    template <MegakernelConfig C>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<typename C::Model::O>;
};

// Gate and up of the normed stream, through SwiGLU. A warp does both rows.
struct FfnPhase {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::FfnInp<C>>,
                                    fusion::Wr<buf::FfnSwiglu<C>, fusion::Rows<C::Model::n_ff>>,
                                    Fill<buf::Xs<C>>, Fill<buf::Scratch>>;
    template <MegakernelConfig C>
    static constexpr std::uint64_t weights =
        fusion::matrix_bytes<typename C::Model::Gate, typename C::Model::Up>;
};

// Down, added to the residual stream.
struct DownPhase {
    // A warp adds the rows of ffn_inp it writes to l_out.
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Rd<buf::FfnSwiglu<C>>,
                                    fusion::Rd<buf::FfnInp<C>, fusion::Rows<C::Model::n_embd>>,
                                    fusion::Wr<buf::LayerOut<C>, fusion::Rows<C::Model::n_embd>>,
                                    Fill<buf::Xs<C>>>;
    template <MegakernelConfig C>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<typename C::Model::Down>;
};

// The phases before and after the layers, which the kernel runs inline. The embedding row, by
// block 0.
struct EmbedPhase {
    template <MegakernelConfig C>
    using effects = fusion::Effects<fusion::Wr<buf::Residual<C>, fusion::One>>;
    // shortcut: its one row of the embedding (2 KB for Qwen3-0.6B) is left out, as are the
    // norms' weights; count them when a model's are large enough to matter.
    template <MegakernelConfig C>
    static constexpr std::uint64_t weights = 0;
};
// The logits of the normed stream, and each block's best one.
struct LogitsPhase {
    template <MegakernelConfig C>
    using effects =
        fusion::Effects<fusion::Rd<buf::LayerOut<C>>, Fill<buf::Xs<C>>, Fill<buf::Scratch>,
                        fusion::Wr<buf::ResultOutput, fusion::Rows<C::Model::n_vocab>>,
                        Fill<buf::WarpLogit>, Fill<buf::WarpToken>,
                        fusion::Wr<buf::Best, fusion::PerBlock>>;
    template <MegakernelConfig C>
    static constexpr std::uint64_t weights = fusion::matrix_bytes<typename C::Model::Output>;
};
// Block 0 picks the step's token from the blocks' best.
struct PickPhase {
    template <MegakernelConfig C>
    using effects =
        fusion::Effects<fusion::Rd<buf::Best, fusion::One>, fusion::Wr<buf::Token, fusion::One>>;
    template <MegakernelConfig C>
    static constexpr std::uint64_t weights = 0;
};

// The schedule of one layer: its phases, in the order every block runs them. To swap a
// phase, or to reorder, change this list.
template <class... Ps>
struct PhaseList {
    static constexpr unsigned count = sizeof...(Ps);
};
using LayerPhases = PhaseList<QkvPhase, AttentionPartPhase, AttentionMergePhase, OutputPhase,
                              FfnPhase, DownPhase>;

// A phase as effects.hpp's proofs take it: its effects for configuration C, and its weights,
// asked only of a model with matrix handles.
template <class P, MegakernelConfig C>
struct PhaseOp {
    using effects = typename P::template effects<C>;
    static constexpr std::uint64_t weight_bytes() {
        return P::template weights<C>;
    }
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

// The megakernel's grid for configuration C: on every SM of its GPU, the blocks per SM C
// prefers, moved into the range its model allows there. Here, not in config.hpp, because the
// range counts the shared memory the phases above declare.
template <MegakernelConfig C>
struct Grid {
    static constexpr unsigned threads         = C::threads;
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
    static_assert(!range.empty() || range.binds != Limit::SharedPerSm,
                  "no blocks per SM run the megakernel: the fewest that give every KV head a "
                  "block do not fit in the shared memory of one SM, the GPU's shared_per_sm");
    static_assert(!range.empty() || range.binds != Limit::Split32Bits,
                  "no blocks per SM run the megakernel: the fewest that give every KV head a "
                  "block have more warps * n_vocab than 32 bits hold, which rows_of computes in");

    static constexpr unsigned blocks_per_sm = range.clamp(C::preferred_blocks_per_sm);
    static constexpr unsigned blocks        = C::Gpu::sms * blocks_per_sm;
    static constexpr unsigned warps         = blocks * warps_per_block;
};

// The build's grid, as a Block buffer's size takes it.
template <MegakernelConfig C>
constexpr fusion::GridShape shape_of = {Grid<C>::blocks, Grid<C>::warps_per_block};
} // namespace mk

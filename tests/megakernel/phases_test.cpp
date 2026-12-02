#include "config/format_bf16.hpp"
#include "megakernel/cost.hpp"
#include "megakernel/phases.hpp"
#include "megakernel/schedule.hpp"

#include <cstdint>
#include <tuple>

#include <gtest/gtest.h>

// The megakernel's declarations for Qwen3-0.6B and Qwen3-4B on the RTX 4070 Ti SUPER: what a
// step holds and waits for, derived from them, the grid it runs on, and the proofs on its layer
// and on layers changed to break one.
namespace {
using mk::fusion::Hazard;

struct Layer {
    mk::Tensor q;
};
// A qwen3 model's numbers, and its matrices in BF16. The declarations read no tensor.
template <std::uint32_t Layers, std::uint32_t Embd, std::uint32_t Ff, std::uint32_t Heads>
struct Qwen3Shape {
    static constexpr std::uint32_t n_layer = Layers, n_embd = Embd, n_ff = Ff, n_head = Heads,
                                   n_head_kv = 8, head_dim = 128, n_vocab = 151936,
                                   context_length = 40960;
    static constexpr float      norm_eps = 1e-6f, rope_base = 1e6f;
    static constexpr mk::Tensor token_embd{}, output_norm{}, output{};
    static constexpr Layer      layers[Layers]{};
    using Output = mk::Matrix<mk::BF16, n_vocab, Embd>;
    using Q      =mk::Matrix<mk::BF16, Heads * head_dim, Embd>;
    using K      = mk::Matrix<mk::BF16, n_head_kv * head_dim, Embd>;
    using V      = K;
    using O      = mk::Matrix<mk::BF16, Embd, Heads * head_dim>;
    using Gate   = mk::Matrix<mk::BF16, Ff, Embd>;
    using Up     = Gate;
    using Down   = mk::Matrix<mk::BF16, Embd, Ff>;
};
using Gpu    = mk::Rtx4070TiSuper;
using Qwen06 = mk::EngineConfig<Qwen3Shape<28, 1024, 3072, 16>, Gpu>;
using Qwen4B = mk::EngineConfig<Qwen3Shape<36, 2560, 9728, 32>, Gpu>;

// The perf gate's numbers: ptxas gives the kernel 23,008 bytes of shared memory on the build's
// grid, 2 blocks per SM, and a step waits at 170 barriers.
static_assert(mk::fusion::shared_bytes(mk::StepOps<Qwen06>{}, mk::shape_of<Qwen06>) == 23008);
static_assert(mk::fusion::barriers(mk::StepOps<Qwen06>{}) == 170);

// Qwen3-0.6B's shared memory with blocks_per_sm blocks on each SM. More blocks give a KV head
// more members, and the merge two more values per member.
constexpr std::uint64_t qwen_shared_bytes(unsigned blocks_per_sm) {
    return mk::fusion::shared_bytes(mk::StepOps<Qwen06>{},
                                    {Gpu::sms * blocks_per_sm, mk::Grid<Qwen06>::warps_per_block});
}

TEST(SharedMemory, GrowsWithTheMembersOfAKvHead) {
    // 2 blocks per SM is what ptxas gives; the others are what the hand count this derivation
    // replaced gave.
    EXPECT_EQ(qwen_shared_bytes(1), 22880u);
    EXPECT_EQ(qwen_shared_bytes(2), 23008u);
    EXPECT_EQ(qwen_shared_bytes(3), 23136u);
    EXPECT_EQ(qwen_shared_bytes(4), 23280u);
    EXPECT_EQ(qwen_shared_bytes(5), 23408u);
}

TEST(Grid, QwenRunsOneToFourBlocksPerSmOnThe4070TiSuper) {
    // 4 * (23,280 + 1,024) bytes fit the SM's 102,400, and 5 * (23,408 + 1,024) do not.
    EXPECT_EQ(mk::Grid<Qwen06>::range.lowest, 1u);
    EXPECT_EQ(mk::Grid<Qwen06>::range.highest, 4u);
    EXPECT_EQ(mk::Grid<Qwen06>::range.binds, mk::Limit::SharedPerSm);
    // The engine's preference, measured there, is inside it: 2 blocks on each of 66 SMs.
    EXPECT_EQ(mk::Grid<Qwen06>::blocks_per_sm, 2u);
    EXPECT_EQ(mk::Grid<Qwen06>::blocks, 132u);
}

// Qwen3-0.6B's configuration with another preference, on G.
template <unsigned Preferred, class G = Gpu>
struct Prefers : mk::EngineConfig<Qwen3Shape<28, 1024, 3072, 16>, G> {
    static constexpr unsigned preferred_blocks_per_sm = Preferred;
};
struct ThreeSms : Gpu {
    static constexpr unsigned sms = 3;
};

TEST(Grid, MovesThePreferenceIntoTheRange) {
    EXPECT_EQ(mk::Grid<Prefers<9>>::blocks_per_sm, 4u);
    EXPECT_EQ(mk::Grid<Prefers<0>>::blocks_per_sm, 1u);
    // On 3 SMs, 8 KV heads take 3 blocks per SM: more than the 2 preferred.
    using OnThreeSms = mk::Grid<Prefers<2, ThreeSms>>;
    EXPECT_EQ(OnThreeSms::range.lowest, 3u);
    EXPECT_EQ(OnThreeSms::blocks_per_sm, 3u);
}

TEST(SharedMemory, Qwen4BIsPast48KBEvenAtOneBlockPerSm) {
    // 32 query heads on 8 KV heads of 128 dimensions make 512 threads, and the feed-forward
    // width is 9,728.
    const std::uint64_t bytes =
        mk::fusion::shared_bytes(mk::StepOps<Qwen4B>{}, {Gpu::sms, 512 / mk::warp_size});
    EXPECT_EQ(bytes, 75712u);
    EXPECT_FALSE(mk::fits_static_shared_memory(bytes));
    EXPECT_TRUE(mk::fits_static_shared_memory(qwen_shared_bytes(2)));
}

TEST(DeviceMemory, CountsTheKvCacheOfEveryLayer) {
    // K and V of 8 heads of 128 dimensions in BF16, for 28 layers: 114,688 bytes a position.
    EXPECT_EQ(mk::fusion::state_bytes_per_position(mk::StepOps<Qwen06>{}), 114688u);
    EXPECT_EQ(mk::fusion::state_bytes_per_position(mk::StepOps<Qwen4B>{}), 36u * 2 * 8 * 128 * 2);
}

TEST(Barriers, OneAfterEachPhaseOfEachLayerAndTwoMore) {
    EXPECT_EQ(mk::fusion::barriers(mk::StepOps<Qwen06>{}), 170u);
    EXPECT_EQ(mk::fusion::barriers(mk::StepOps<Qwen4B>{}), 2u + 6 * 36);
    // The embedding's and the logits'.
    EXPECT_EQ(mk::fusion::barriers(mk::StepOps<Qwen06, mk::PhaseList<>>{}), 2u);
}

// The first fact a step whose layer is Phases breaks, as Valid finds it. Op 0 is the
// embedding, the layer's phases follow, then the logits and the pick.
template <class Phases>
constexpr mk::fusion::Violation violation() {
    return mk::fusion::first_violation<mk::fusion::Once<mk::StepOps<Qwen06, Phases>>>();
}
using mk::AttentionMergePhase;
using mk::AttentionPartPhase;
using mk::DownPhase;
using mk::FfnPhase;
using mk::OutputPhase;
using mk::PhaseList;
using mk::QkvPhase;

TEST(Phases, TheLayerHoldsEveryProof) {
    EXPECT_EQ(violation<mk::LayerPhases>().kind, Hazard::None);
    // The generator cuts the layer where LayerPhases does, and no cut has fewer phases.
    using Ops = mk::LayerOps<Qwen06>;
    EXPECT_TRUE(mk::fusion::greedy_cut<Ops>() == mk::fusion::Flat<Ops>::values.written);
    EXPECT_EQ(mk::fusion::min_phases<Ops>(), mk::LayerPhases::count);
}

TEST(Phases, AMergeBeforeItsPartsReadsPartialsNobodyWrote) {
    using Swapped = PhaseList<QkvPhase, AttentionMergePhase, AttentionPartPhase, OutputPhase,
                              FfnPhase, DownPhase>;
    const mk::fusion::Violation v = violation<Swapped>();
    EXPECT_EQ(v.kind, Hazard::Unread);
    EXPECT_EQ(v.b, 2u);      // the merge
    EXPECT_EQ(v.access, 0u); // its read of the partials
}

TEST(Phases, DownWithoutFfnReadsASwigluNobodyWrote) {
    using NoFfn = PhaseList<QkvPhase, AttentionPartPhase, AttentionMergePhase, OutputPhase,
                            DownPhase>;
    const mk::fusion::Violation v = violation<NoFfn>();
    EXPECT_EQ(v.kind, Hazard::Unread);
    EXPECT_EQ(v.b, 5u);
    EXPECT_EQ(v.access, 0u);
}

TEST(Phases, ALayerThatNeverWritesItsOutputLeavesTheLogitsNothing) {
    using NoDown = PhaseList<QkvPhase, AttentionPartPhase, AttentionMergePhase, OutputPhase,
                             FfnPhase>;
    const mk::fusion::Violation v = violation<NoDown>();
    EXPECT_EQ(v.kind, Hazard::Unread);
    EXPECT_EQ(v.b, 6u);      // the logits
    EXPECT_EQ(v.access, 0u); // their read of l_out
    EXPECT_EQ(violation<PhaseList<>>().b, 1u);
}

// A barrier orders two phases that write one buffer, so the second overwrites in turn and no
// block races; every phase fills xs. In one phase, other owners are the output hazard
// (effects_test). The stream entering the layer, which no phase may write, is const in Step.
TEST(Phases, TwoPhasesMayWriteOneBufferInTurn) {
    using Twice = PhaseList<QkvPhase, QkvPhase, AttentionPartPhase, AttentionMergePhase,
                            OutputPhase, FfnPhase, DownPhase>;
    EXPECT_EQ(violation<Twice>().kind, Hazard::None);
}

// The cost model on Qwen3-0.6B's step, on the build's grid of 132 blocks, at position 70: the
// mean of the perf gate's 141 positions.
constexpr std::uint64_t kGatePos = 70;

TEST(Cost, QwenStreamsEveryMatrixOnceAndItsCacheToThePosition) {
    const mk::fusion::Traffic t =
        mk::fusion::traffic(mk::StepOps<Qwen06>{}, mk::shape_of<Qwen06>, kGatePos);
    // Each layer's Q, K, V, O, gate, up and down in BF16, then the output matrix: ROADMAP.md's
    // 881 MB and 311 MB.
    const std::uint64_t layer = 2 * (2048 * 1024 + 2 * 1024 * 1024 + 1024 * 2048 + 3 * 3072 * 1024);
    EXPECT_EQ(t.weights, 28 * layer + 2 * 151936u * 1024);
    EXPECT_EQ(t.weights, 1191968768u);
    EXPECT_EQ(t.state, kGatePos * 114688);
    // Every block reads the stream, Q, K, V, kqv_out, ffn_inp and the SwiGLU of each layer
    // whole, then l_out: floats, on 132 blocks.
    EXPECT_EQ(t.rereads, 132u * 4 * (28 * (1024 + 2048 + 1024 + 1024 + 2048 + 1024 + 3072) + 1024));
}

TEST(Cost, QwenOnThe4070TiSuperIsPredictedAboveItsFloor) {
    const auto step  = mk::StepOps<Qwen06>{};
    const double bytes = 1191968768.0 + kGatePos * 114688;
    const mk::Time bound = mk::lower_bound<Gpu>(step, mk::shape_of<Qwen06>, kGatePos);
    const mk::Time pred  = mk::predict<Gpu>(step, mk::shape_of<Qwen06>, kGatePos);
    EXPECT_DOUBLE_EQ(bound.seconds, bytes / 672e9);
    EXPECT_EQ(bound.basis, mk::Source::Specification);
    // 170 barriers at their bound make up the 0.14 ms they were measured at.
    EXPECT_DOUBLE_EQ(pred.seconds, bytes / 623e9 + 0.14e-3);
    EXPECT_EQ(pred.basis, mk::Source::Measured);
    EXPECT_NEAR(bound.seconds, 1.786e-3, 1e-6);
    EXPECT_NEAR(pred.seconds, 2.066e-3, 1e-6);
    // The gate's limit, against the 2.263 ms it measured.
    EXPECT_NEAR(pred.seconds + Gpu::gate_residual.value, 2.326e-3, 1e-6);
}

// The layer with a second barrier after it: the same ops, cut once more.
template <class C>
using StepWithExtraBarrier = mk::fusion::Launch<
    mk::fusion::Run<1, std::tuple<mk::PhaseOp<mk::EmbedPhase, C>, mk::fusion::Barrier>>,
    mk::fusion::Run<C::Model::n_layer,
                    decltype(std::tuple_cat(mk::LayerOps<C>{}, std::tuple<mk::fusion::Barrier>{}))>,
    mk::fusion::Run<1, std::tuple<mk::PhaseOp<mk::LogitsPhase, C>, mk::fusion::Barrier,
                                  mk::PhaseOp<mk::PickPhase, C>>>>;

TEST(Dominance, NoCutOfQwensOpsIsFasterThanTheGenerators) {
    // min_phases proves the layer's cut has the fewest phases of its op order, so the step's
    // barriers are the fewest: two, and the layer's for each layer.
    using Ops = mk::LayerOps<Qwen06>;
    EXPECT_EQ(mk::fusion::barriers(mk::StepOps<Qwen06>{}),
              2 + Qwen06::Model::n_layer * mk::fusion::min_phases<Ops>());
    // And another cut of the same ops reads the same bytes: dominance makes it no faster.
    using Extra = StepWithExtraBarrier<Qwen06>;
    EXPECT_TRUE((mk::no_slower<mk::StepOps<Qwen06>, Extra>(mk::shape_of<Qwen06>, kGatePos)));
    EXPECT_FALSE((mk::no_slower<Extra, mk::StepOps<Qwen06>>(mk::shape_of<Qwen06>, kGatePos)));
}
} // namespace

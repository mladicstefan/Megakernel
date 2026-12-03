#include "config/formats.hpp"
#include "megakernel/cost.hpp"
#include "megakernel/phases.hpp"
#include "megakernel/schedule.hpp"

#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

// The megakernel's declarations for Qwen3-0.6B and Qwen3-4B on the RTX 4070 Ti SUPER: what a
// step holds and waits for, derived from them, the grid it runs on, and the proofs on its layer
// and on layers changed to break one; then for Qwen3-0.6B's shape in three kinds of layer, and
// with a second kind that names phases and matrices of its own.
namespace {
using mk::fusion::Hazard;

struct Layer {
    mk::Tensor q;
};
// A kind of layer of a qwen3 model of these widths: its phases, and its matrices in format F,
// down in FDown.
template <std::uint32_t Embd, std::uint32_t Ff, std::uint32_t Heads, class F, class FDown = F>
struct Kind {
    using Phases   = mk::LayerPhases;
    using Q        = mk::Matrix<F, Heads * 128, Embd>;
    using K        = mk::Matrix<F, 8 * 128, Embd>;
    using V        = K;
    using O        = mk::Matrix<F, Embd, Heads * 128>;
    using Gate     = mk::Matrix<F, Ff, Embd>;
    using Up       = Gate;
    using Down     = mk::Matrix<FDown, Embd, Ff>;
    using Matrices = std::tuple<Q, K, V, O, Gate, Up, Down>;
};
// A qwen3 model's numbers and its matrices, by default every layer of one kind in BF16. The
// declarations read no tensor.
template <std::uint32_t Layers, std::uint32_t Embd, std::uint32_t Ff, std::uint32_t Heads,
          class Rs = mk::LayerRuns<mk::LayerRun<Kind<Embd, Ff, Heads, mk::BF16>, 0, Layers>>>
struct Qwen3Shape {
    static constexpr std::uint32_t n_layer = Layers, n_embd = Embd, n_ff = Ff, n_head = Heads,
                                   n_head_kv = 8, head_dim = 128, n_vocab = 151936,
                                   context_length = 40960;
    static constexpr float      norm_eps = 1e-6f, rope_base = 1e6f;
    static constexpr mk::Tensor token_embd{}, output_norm{}, output{};
    static constexpr Layer      layers[Layers]{};
    using Output = mk::Matrix<mk::BF16, n_vocab, Embd>;
    using Runs   = Rs;
};
using Gpu    = mk::Rtx4070TiSuper;
using Qwen06 = mk::EngineConfig<Qwen3Shape<28, 1024, 3072, 16>, Gpu>;
using Qwen4B = mk::EngineConfig<Qwen3Shape<36, 2560, 9728, 32>, Gpu>;
using Bf16   = Kind<1024, 3072, 16, mk::BF16>; // Qwen06's one kind
// Qwen06 with its kind's layer running Ps instead.
template <class Ps>
struct Bf16Running : Bf16 {
    using Phases = Ps;
};
template <class Ps>
using Qwen06Running = mk::EngineConfig<
    Qwen3Shape<28, 1024, 3072, 16, mk::LayerRuns<mk::LayerRun<Bf16Running<Ps>, 0, 28>>>, Gpu>;

// The perf gate's numbers: ptxas gives the kernel 23,008 bytes of shared memory on the build's
// grid of 256 threads a block, 2 blocks per SM, and a step waits at 170 barriers.
static_assert(mk::fusion::shared_bytes(mk::StepOps<Qwen06>{}, mk::shape_of<Qwen06>) == 23008);
static_assert(mk::fusion::barriers(mk::StepOps<Qwen06>{}) == 170);
static_assert(mk::Grid<Qwen06>::threads == 256);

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

TEST(Threads, AreWhatAttentionStatesItNeedsAndEveryOtherPhaseTakesAny) {
    // One thread per dimension of each query head of a group: 16 / 8 heads of 128 dimensions,
    // and Qwen3-4B's 32 / 8.
    EXPECT_EQ(mk::Grid<Qwen06>::threads, 256u);
    EXPECT_EQ(mk::Grid<Qwen4B>::threads, 512u);
    using Ops = mk::fusion::Flat<mk::fusion::Once<mk::StepOps<Qwen06>>>::ops;
    const mk::fusion::BlockSize s = mk::fusion::block_size(Ops{});
    EXPECT_FALSE(s.conflict);
    EXPECT_EQ(s.a, 2u); // the attention part, after the embedding and Q, K and V
    EXPECT_EQ((mk::PhaseOp<mk::QkvPhase, Qwen06, Bf16>::threads), mk::fusion::any_threads);
    EXPECT_EQ((mk::PhaseOp<mk::AttentionMergePhase, Qwen06, Bf16>::threads), 256u);
}

TEST(SharedMemory, Qwen4BIsPast48KBEvenAtOneBlockPerSm) {
    // 32 query heads on 8 KV heads of 128 dimensions make 512 threads, and the feed-forward
    // width is 9,728.
    const std::uint64_t bytes = mk::fusion::shared_bytes(
        mk::StepOps<Qwen4B>{}, {Gpu::sms, mk::Grid<Qwen4B>::threads / mk::warp_size});
    EXPECT_EQ(bytes, 75712u);
    EXPECT_FALSE(mk::fits_static_shared_memory(bytes));
    EXPECT_TRUE(mk::fits_static_shared_memory(qwen_shared_bytes(2)));
}

TEST(SharedMemory, AStepPast48KBTakesDynamicSharedMemory) {
    // Qwen3-4B's runs one block per SM: a second does not fit the SM's 102,400 bytes. Its
    // 75,712 bytes are within the 101,376 a block may opt in to.
    EXPECT_EQ(mk::Grid<Qwen4B>::range.highest, 1u);
    EXPECT_EQ(mk::Grid<Qwen4B>::range.binds, mk::Limit::SharedPerSm);
    EXPECT_EQ(mk::Grid<Qwen4B>::shared_bytes, 75712u);
    EXPECT_TRUE(mk::Grid<Qwen4B>::dynamic_shared);
    // Qwen3-0.6B's 23,008 bytes stay __shared__ variables.
    EXPECT_EQ(mk::Grid<Qwen06>::shared_bytes, 23008u);
    EXPECT_FALSE(mk::Grid<Qwen06>::dynamic_shared);
}

TEST(SharedMemory, EachBlockBufferHasItsPlaceInTheDynamicArray) {
    // The Block buffers in the order the step first names them, each after the one before.
    constexpr mk::fusion::GridShape g = mk::shape_of<Qwen4B>;
    const auto at = [&]<class B>(std::type_identity<B>) {
        return mk::fusion::shared_offset<B>(mk::StepOps<Qwen4B>{}, g);
    };
    EXPECT_EQ(at(std::type_identity<mk::buf::Xs<Qwen4B>>{}), 0u);
    EXPECT_EQ(at(std::type_identity<mk::buf::Scratch>{}), 4u * 9728);
    EXPECT_EQ(at(std::type_identity<mk::buf::AttnQ<Qwen4B>>{}), 4u * 9728 + 4 * 16);
    // The pick's are the last: they end where the step's shared memory does.
    EXPECT_EQ(at(std::type_identity<mk::buf::WarpToken>{}) + mk::buf::WarpToken::bytes(g),
              mk::Grid<Qwen4B>::shared_bytes);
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
    EXPECT_EQ(mk::fusion::barriers(mk::StepOps<Qwen06Running<mk::PhaseList<>>>{}), 2u);
}

// The first fact a step whose layer is Phases breaks, as Valid finds it. Op 0 is the
// embedding, the layer's phases follow, then the logits and the pick.
template <class Phases>
constexpr mk::fusion::Violation violation() {
    return mk::fusion::first_violation<mk::fusion::Once<mk::StepOps<Qwen06Running<Phases>>>>();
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
    using Ops = mk::LayerOps<Qwen06, Bf16>;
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
template <class C, class B>
using StepWithExtraBarrier = mk::fusion::Launch<
    mk::fusion::Run<1, std::tuple<mk::PhaseOp<mk::EmbedPhase, C>, mk::fusion::Barrier>>,
    mk::fusion::Run<C::Model::n_layer, decltype(std::tuple_cat(mk::LayerOps<C, B>{},
                                                               std::tuple<mk::fusion::Barrier>{}))>,
    mk::fusion::Run<1, std::tuple<mk::PhaseOp<mk::LogitsPhase, C>, mk::fusion::Barrier,
                                  mk::PhaseOp<mk::PickPhase, C>>>>;

TEST(Dominance, NoCutOfQwensOpsIsFasterThanTheGenerators) {
    // min_phases proves the layer's cut has the fewest phases of its op order, so the step's
    // barriers are the fewest: two, and the layer's for each layer.
    using Ops = mk::LayerOps<Qwen06, Bf16>;
    EXPECT_EQ(mk::fusion::barriers(mk::StepOps<Qwen06>{}),
              2 + Qwen06::Model::n_layer * mk::fusion::min_phases<Ops>());
    // And another cut of the same ops reads the same bytes: dominance makes it no faster.
    using Extra = StepWithExtraBarrier<Qwen06, Bf16>;
    EXPECT_TRUE((mk::no_slower<mk::StepOps<Qwen06>, Extra>(mk::shape_of<Qwen06>, kGatePos)));
    EXPECT_FALSE((mk::no_slower<Extra, mk::StepOps<Qwen06>>(mk::shape_of<Qwen06>, kGatePos)));
}

// Qwen3-0.6B's shape in three kinds of layer, in four runs: 10 in BF16, one in Q8_0, 5 with
// only down in Q8_0, then 12 in BF16 again.
using Q8     = Kind<1024, 3072, 16, mk::Q8_0>;
using Q8Down = Kind<1024, 3072, 16, mk::BF16, mk::Q8_0>;
using MixedRuns = mk::LayerRuns<mk::LayerRun<Bf16, 0, 10>, mk::LayerRun<Q8, 10, 1>,
                                mk::LayerRun<Q8Down, 11, 5>, mk::LayerRun<Bf16, 16, 12>>;
using Mixed06   = mk::EngineConfig<Qwen3Shape<28, 1024, 3072, 16, MixedRuns>, Gpu>;
static_assert(mk::holds_layers(MixedRuns{}, 28));
static_assert(mk::every_kind_has_matrices(MixedRuns{}));

TEST(Kinds, AStepRunsEachRunsKindForItsLayers) {
    using Step = mk::StepOps<Mixed06>;
    // The embedding's run, one for each of the model's, each its kind's layer, then the logits'.
    using Embed  = std::tuple<mk::PhaseOp<mk::EmbedPhase, Mixed06>, mk::fusion::Barrier>;
    using Logits = std::tuple<mk::PhaseOp<mk::LogitsPhase, Mixed06>, mk::fusion::Barrier,
                              mk::PhaseOp<mk::PickPhase, Mixed06>>;
    using mk::fusion::Run;
    EXPECT_TRUE((std::is_same_v<
                 Step, mk::fusion::Launch<Run<1, Embed>, Run<10, mk::LayerOps<Mixed06, Bf16>>,
                                          Run<1, mk::LayerOps<Mixed06, Q8>>,
                                          Run<5, mk::LayerOps<Mixed06, Q8Down>>,
                                          Run<12, mk::LayerOps<Mixed06, Bf16>>, Run<1, Logits>>>));
    // Each layer waits at its six barriers whatever its kind: 2 + 6 * 28.
    EXPECT_EQ(mk::fusion::barriers(Step{}), 170u);
    // K and V of every layer: the cache does not depend on the formats.
    EXPECT_EQ(mk::fusion::state_bytes_per_position(Step{}), 114688u);
}

// Of kind B's layer, the generator finds LayerPhases' cut, and no cut has fewer phases.
template <class B>
void expect_cut_as_written() {
    using Ops = mk::LayerOps<Mixed06, B>;
    EXPECT_TRUE(mk::fusion::greedy_cut<Ops>() == mk::fusion::Flat<Ops>::values.written);
    EXPECT_EQ(mk::fusion::min_phases<Ops>(), mk::LayerPhases::count);
}

TEST(Kinds, EveryKindsLayerIsProvenOnce) {
    // The step's distinct schedules once: the embedding, each kind's layer (Bf16 once, though
    // two runs have it), the logits and the pick.
    using Once = mk::fusion::Once<mk::StepOps<Mixed06>>;
    EXPECT_EQ(mk::fusion::ops_of<Once>, 1u + 3 * 6 + 2);
    EXPECT_EQ(mk::fusion::first_violation<Once>().kind, Hazard::None);
    EXPECT_TRUE(mk::fusion::DistinctIds<Once>::ok);
    expect_cut_as_written<Bf16>();
    expect_cut_as_written<Q8>();
    expect_cut_as_written<Q8Down>();
}

TEST(Kinds, SharedMemoryAndThreadsAreTheMostAnyKindNeedsNotASum) {
    // Every kind uses the same shared buffers: the one-kind step's bytes, and its threads.
    EXPECT_EQ(mk::Grid<Mixed06>::threads, 256u);
    EXPECT_EQ(mk::fusion::shared_bytes(mk::StepOps<Mixed06>{}, mk::shape_of<Mixed06>), 23008u);
    EXPECT_EQ(mk::Grid<Mixed06>::range.highest, mk::Grid<Qwen06>::range.highest);
}

TEST(Kinds, EachRunStreamsItsKindsMatrices) {
    const mk::fusion::Traffic t =
        mk::fusion::traffic(mk::StepOps<Mixed06>{}, mk::shape_of<Mixed06>, kGatePos);
    // A layer's weights: Q and O 2,048 x 1,024, K and V 1,024 x 1,024, gate and up 3,072 x
    // 1,024, down 1,024 x 3,072. BF16 is 2 bytes a weight; Q8_0 34 bytes for 32.
    constexpr std::uint64_t attn = 2 * 2048 * 1024 + 2 * 1024 * 1024, ffn = 2 * 3072 * 1024,
                            down = 1024 * 3072;
    constexpr std::uint64_t bf16    = 2 * (attn + ffn + down);
    constexpr std::uint64_t q8      = (attn + ffn + down) / 32 * 34;
    constexpr std::uint64_t q8_down = 2 * (attn + ffn) + down / 32 * 34;
    EXPECT_EQ(t.weights, 22 * bf16 + q8 + 5 * q8_down + 2 * 151936u * 1024);
    EXPECT_EQ(t.state, kGatePos * 114688);
}

// A made-up second kind with phases and matrices of its own: the stream, copied by rows, through
// a feed-forward network alone, its down in Q8_0. Qwen3-0.6B's shape, 20 layers of Bf16 then 8
// of it.
struct CopyPhase {
    template <mk::MegakernelConfig C>
    using effects =
        mk::fusion::Effects<mk::fusion::Rd<mk::buf::Residual<C>, mk::fusion::Rows<C::Model::n_embd>>,
                            mk::fusion::Wr<mk::buf::FfnInp<C>, mk::fusion::Rows<C::Model::n_embd>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
};
struct FfnOnly {
    using Phases   = PhaseList<CopyPhase, FfnPhase, DownPhase>;
    using Gate     = Bf16::Gate;
    using Up       = Bf16::Up;
    using Down     = mk::Matrix<mk::Q8_0, 1024, 3072>;
    using Matrices = std::tuple<Gate, Up, Down>;
};
using TwoKindRuns = mk::LayerRuns<mk::LayerRun<Bf16, 0, 20>, mk::LayerRun<FfnOnly, 20, 8>>;
using TwoKinds    = mk::EngineConfig<Qwen3Shape<28, 1024, 3072, 16, TwoKindRuns>, Gpu>;
static_assert(mk::every_kind_has_matrices(TwoKindRuns{}));
// A kind's Matrices are handles: an int is not one, and a kind must name them.
struct NotAMatrix : FfnOnly {
    using Matrices = std::tuple<Gate, int>;
};
struct NoMatrices {
    using Phases = PhaseList<CopyPhase>;
};
static_assert(!mk::BlockMatrices<NotAMatrix> && !mk::BlockMatrices<NoMatrices>);

TEST(Kinds, ASecondKindRunsItsOwnPhasesProvenByTheSameProofs) {
    using Once = mk::fusion::Once<mk::StepOps<TwoKinds>>;
    // The embedding, Bf16's six phases, FfnOnly's three, the logits and the pick.
    EXPECT_EQ(mk::fusion::ops_of<Once>, 1u + 6 + 3 + 2);
    EXPECT_EQ(mk::fusion::first_violation<Once>().kind, Hazard::None);
    EXPECT_TRUE(mk::fusion::DistinctIds<Once>::ok);
    // The generator cuts each kind's layer where its Phases does, and no cut has fewer.
    using Ffn = mk::LayerOps<TwoKinds, FfnOnly>;
    EXPECT_TRUE(mk::fusion::greedy_cut<Ffn>() == mk::fusion::Flat<Ffn>::values.written);
    EXPECT_EQ(mk::fusion::min_phases<Ffn>(), 3u);
    using Attn = mk::LayerOps<TwoKinds, Bf16>;
    EXPECT_EQ(mk::fusion::min_phases<Attn>(), 6u);
    // Each layer waits at its kind's barriers.
    EXPECT_EQ(mk::fusion::barriers(mk::StepOps<TwoKinds>{}), 2u + 20 * 6 + 8 * 3);
    // Attention sets the threads, which the copy and the feed-forward network take.
    EXPECT_EQ(mk::Grid<TwoKinds>::threads, 256u);
}

// A made-up model of two kinds of state: qwen3 layers keep a KV cache that grows with the
// positions, and recurrent layers a state of 1 MiB whatever the positions, which their first
// phase updates in place, each warp its rows. Layers 0 to 9 and 14 to 20 are qwen3's, 10 to 13
// and 21 to 27 recurrent.
struct RecurrentState {
    static constexpr mk::fusion::Scope scope = mk::fusion::Scope::State;
    static constexpr std::uint64_t     bytes = 1 << 20;
};
struct RecurPhase {
    template <mk::MegakernelConfig C>
    using effects =
        mk::fusion::Effects<mk::fusion::Rd<mk::buf::Residual<C>, mk::fusion::Rows<C::Model::n_embd>>,
                            mk::fusion::Up<RecurrentState, mk::fusion::Rows<C::Model::n_embd>>,
                            mk::fusion::Wr<mk::buf::FfnInp<C>, mk::fusion::Rows<C::Model::n_embd>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
};
struct Recurrent {
    using Phases   = PhaseList<RecurPhase, FfnPhase, DownPhase>;
    using Gate     = Bf16::Gate;
    using Up       = Bf16::Up;
    using Down     = Bf16::Down;
    using Matrices = std::tuple<Gate, Up, Down>;
};
using StateRuns = mk::LayerRuns<mk::LayerRun<Bf16, 0, 10>, mk::LayerRun<Recurrent, 10, 4>,
                                mk::LayerRun<Bf16, 14, 7>, mk::LayerRun<Recurrent, 21, 7>>;
using TwoStates = mk::EngineConfig<Qwen3Shape<28, 1024, 3072, 16, StateRuns>, Gpu>;
using Kv        = mk::buf::KvCache<TwoStates>;

TEST(State, EachLayerWhoseKindDeclaresAStateHasASlotOfIt) {
    EXPECT_TRUE(mk::fusion::Valid<mk::fusion::Once<mk::StepOps<TwoStates>>>::ok);
    EXPECT_EQ((mk::slots<TwoStates, Kv>), 17u);
    EXPECT_EQ((mk::slots<TwoStates, RecurrentState>), 11u);
    // Each layer's slot, as the kernels take it: its run's first plus its place in the run. Every
    // slot once, in layer order, and none for a layer whose kind does not declare the state.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> kv, recurrent; // (layer, slot)
    mk::for_each_layer(StateRuns{}, [&]<class R>(std::type_identity<R>, std::uint32_t l) {
        if (std::is_same_v<typename R::kind, Bf16>) {
            kv.emplace_back(l, l - R::first + mk::first_slot<TwoStates, Kv, R>);
        } else {
            recurrent.emplace_back(l, l - R::first + mk::first_slot<TwoStates, RecurrentState, R>);
        }
    });
    ASSERT_EQ(kv.size(), 17u);
    ASSERT_EQ(recurrent.size(), 11u);
    for (std::uint32_t s = 0; s < 17; ++s) {
        EXPECT_EQ(kv[s].second, s);
    }
    for (std::uint32_t s = 0; s < 11; ++s) {
        EXPECT_EQ(recurrent[s].second, s);
    }
    EXPECT_EQ(kv[10].first, 14u);       // the second qwen3 run's first layer
    EXPECT_EQ(recurrent[4].first, 21u); // the second recurrent run's
    // In a model of one kind the slot is the layer.
    EXPECT_EQ((mk::first_slot<Qwen06, mk::buf::KvCache<Qwen06>, mk::LayerRun<Bf16, 0, 28>>), 0u);
    EXPECT_EQ((mk::slots<Qwen06, mk::buf::KvCache<Qwen06>>), 28u);
}

TEST(State, BytesPerPositionAndOfAFixedSizeCountTheirSlots) {
    // K and V of 8 heads of 128 dimensions in BF16 for each of 17 layers; 11 states of 1 MiB.
    EXPECT_EQ(mk::kStateBytesPerPos<TwoStates>, 17u * 4096);
    EXPECT_EQ(mk::kStateBytesFixed<TwoStates>, 11u << 20);
    EXPECT_EQ(mk::kStateBytesFixed<Qwen06>, 0u);
    // A step reads the caches to the position and the recurrent states whole.
    const mk::fusion::Traffic t =
        mk::fusion::traffic(mk::StepOps<TwoStates>{}, mk::shape_of<TwoStates>, kGatePos);
    EXPECT_EQ(t.state, kGatePos * 17 * 4096 + (11u << 20));
}

TEST(State, TheDeviceMemoryProofTakesTheFixedStateOffTheCache) {
    // 16,764,764,160 - 16,000,000,000 - 11 MiB leaves 753,229,824 bytes: 10,817 positions of
    // 69,632. Without the 11 MiB it would be 10,982.
    constexpr std::uint64_t weights = 16000000000;
    EXPECT_TRUE(mk::fits_device<TwoStates>(weights, 10817));
    EXPECT_FALSE(mk::fits_device<TwoStates>(weights, 10818));
    // Weights that leave less than the fixed state fail with no position.
    EXPECT_TRUE(mk::fits_device<TwoStates>(Gpu::device_memory - (11u << 20), 0));
    EXPECT_FALSE(mk::fits_device<TwoStates>(Gpu::device_memory - (11u << 20) + 1, 0));
}

// A made-up model of Qwen3.5-9B's numbers (docs/QWEN35.md), its layers in the Q4_K_M file's 24
// runs of 6 kinds: gated delta-net layers with down in Q6_K or Q4_K, and gated attention layers
// with V and down each in Q6_K or Q4_K. The declarations read no tensor.
template <class FDown>
struct DeltaKind {
    using Phases   = mk::DeltaNetPhases;
    using Qkv      = mk::Matrix<mk::Q5_K, 8192, 4096>;
    using Z        = mk::Matrix<mk::Q4_K, 4096, 4096>;
    using Beta     = mk::Matrix<mk::Q8_0, 32, 4096>;
    using Alpha    = Beta;
    using SsmOut   = mk::Matrix<mk::Q5_K, 4096, 4096>;
    using Gate     = mk::Matrix<mk::Q4_K, 12288, 4096>;
    using Up       = Gate;
    using Down     = mk::Matrix<FDown, 4096, 12288>;
    using Matrices = std::tuple<Qkv, Z, Beta, Alpha, SsmOut, Gate, Up, Down>;
};
template <class FV, class FDown>
struct AttnKind {
    using Phases   = mk::GatedAttentionPhases;
    using Q        = mk::Matrix<mk::Q4_K, 2 * 16 * 256, 4096>;
    using K        = mk::Matrix<mk::Q4_K, 4 * 256, 4096>;
    using V        = mk::Matrix<FV, 4 * 256, 4096>;
    using O        = mk::Matrix<mk::Q4_K, 4096, 16 * 256>;
    using Gate     = mk::Matrix<mk::Q4_K, 12288, 4096>;
    using Up       = Gate;
    using Down     = mk::Matrix<FDown, 4096, 12288>;
    using Matrices = std::tuple<Q, K, V, O, Gate, Up, Down>;
};
using D0 = DeltaKind<mk::Q6_K>;
using D2 = DeltaKind<mk::Q4_K>;
using A1 = AttnKind<mk::Q6_K, mk::Q6_K>;
using A3 = AttnKind<mk::Q6_K, mk::Q4_K>;
using A4 = AttnKind<mk::Q4_K, mk::Q4_K>;
using A5 = AttnKind<mk::Q4_K, mk::Q6_K>;
template <class K, std::uint32_t First, std::uint32_t Count = 1>
using At = mk::LayerRun<K, First, Count>;
// Read from the file's header with gguf-py: (first, count, kind).
using Qwen35Runs =
    mk::LayerRuns<At<D0, 0, 3>, At<A1, 3>, At<D2, 4, 2>, At<D0, 6>, At<A3, 7>, At<D2, 8>,
                  At<D0, 9>, At<D2, 10>, At<A3, 11>, At<D0, 12>, At<D2, 13, 2>, At<A1, 15>,
                  At<D2, 16, 2>, At<D0, 18>, At<A4, 19>, At<D2, 20>, At<D0, 21>, At<D2, 22>,
                  At<A4, 23>, At<D0, 24>, At<D2, 25, 2>, At<A1, 27>, At<D0, 28, 3>, At<A5, 31>>;
struct Qwen35Shape {
    static constexpr std::uint32_t n_layer = 32, n_embd = 4096, n_ff = 12288, n_head = 16,
                                   n_head_kv = 4, head_dim = 256, n_vocab = 248320,
                                   context_length = 262144;
    static constexpr std::uint32_t n_rot = 64, conv_kernel = 4, n_k_heads = 16, n_v_heads = 32,
                                   delta_dim = 128;
    static constexpr float      norm_eps = 1e-6f, rope_base = 1e7f;
    static constexpr mk::Tensor token_embd{}, output_norm{}, output{};
    static constexpr Layer      layers[n_layer]{};
    using Output = mk::Matrix<mk::Q6_K, n_vocab, n_embd>;
    using Runs   = Qwen35Runs;
};
using Qwen35 = mk::EngineConfig<Qwen35Shape, Gpu>;
static_assert(mk::holds_layers(Qwen35Runs{}, 32));
static_assert(mk::every_kind_has_matrices(Qwen35Runs{}));

TEST(Qwen35, TheStepHoldsEveryProof) {
    using Once = mk::fusion::Once<mk::StepOps<Qwen35>>;
    // The embedding, each of the 6 kinds' layers once (5 or 6 phases), the logits and the pick.
    EXPECT_EQ(mk::fusion::ops_of<Once>, 1u + 2 * 5 + 4 * 6 + 2);
    EXPECT_EQ(mk::fusion::first_violation<Once>().kind, Hazard::None);
    EXPECT_TRUE(mk::fusion::DistinctIds<Once>::ok);
}

// Of kind K's layer, the generator finds its Phases' cut, and no cut has fewer phases.
template <class K>
void expect_qwen35_cut(unsigned phases) {
    using Ops = mk::LayerOps<Qwen35, K>;
    EXPECT_TRUE(mk::fusion::greedy_cut<Ops>() == mk::fusion::Flat<Ops>::values.written);
    EXPECT_EQ(mk::fusion::min_phases<Ops>(), phases);
    EXPECT_EQ(K::Phases::count, phases);
}

TEST(Qwen35, ADeltaNetLayerIsFivePhasesAndAnAttentionLayerSix) {
    expect_qwen35_cut<D0>(5);
    expect_qwen35_cut<D2>(5);
    expect_qwen35_cut<A1>(6);
    expect_qwen35_cut<A3>(6);
    expect_qwen35_cut<A4>(6);
    expect_qwen35_cut<A5>(6);
    // 2 + 24 x 5 + 8 x 6.
    EXPECT_EQ(mk::fusion::barriers(mk::StepOps<Qwen35>{}), 170u);
}

TEST(Qwen35, TheDeltaRuleCannotJoinTheProjectionsPhase) {
    // It reads all of q, k and v after the convolution, which other blocks' warps still write.
    using Fused = std::tuple<mk::PhaseOp<mk::DeltaInPhase, Qwen35, D0>,
                             mk::PhaseOp<mk::DeltaRulePhase, Qwen35, D0>>;
    const mk::fusion::Violation v = mk::fusion::first_violation<Fused>();
    EXPECT_EQ(v.kind, Hazard::Flow);
    EXPECT_EQ(v.b, 1u);
    EXPECT_EQ(v.access, 0u); // its read of ConvOut
}

// A snapshot of the recurrent state: it reads every row of it.
struct SnapshotPhase {
    template <mk::MegakernelConfig C>
    using effects = mk::fusion::Effects<mk::fusion::Rd<mk::buf::SsmState<C>>>;
    template <class Ms>
    static constexpr std::uint64_t weights = 0;
};

TEST(Qwen35, NoReaderOfTheStateSharesAPhaseWithItsUpdate) {
    // Other blocks' warps rewrite in place rows the snapshot still reads, or has yet to read.
    using Before = std::tuple<mk::PhaseOp<SnapshotPhase, Qwen35, D0>,
                              mk::PhaseOp<mk::DeltaRulePhase, Qwen35, D0>>;
    const mk::fusion::Violation before = mk::fusion::check_phases<Before>({{true, false}});
    EXPECT_EQ(before.kind, Hazard::Anti);
    EXPECT_EQ(before.access, 3u); // the rule's update of SsmState
    using After = std::tuple<mk::PhaseOp<mk::DeltaRulePhase, Qwen35, D0>,
                             mk::PhaseOp<SnapshotPhase, Qwen35, D0>>;
    EXPECT_EQ(mk::fusion::check_phases<After>({{true, false}}).kind, Hazard::Flow);
    // With a barrier between them, both orders hold.
    EXPECT_EQ(mk::fusion::check_phases<Before>({{true, true}}).kind, Hazard::None);
}

TEST(Qwen35, StateIsTheKvCacheOfEightLayersAndTheRecurrentStateOf24) {
    // K and V of 4 heads of 256 dimensions in BF16, for the 8 attention layers.
    EXPECT_EQ(mk::kStateBytesPerPos<Qwen35>, 8u * 2 * 4 * 256 * 2);
    EXPECT_EQ(mk::kStateBytesPerPos<Qwen35>, 32768u);
    // 3 x 8,192 floats of convolution state and 32 x 128 x 128 of delta-rule state a layer.
    EXPECT_EQ(mk::kStateBytesFixed<Qwen35>, 24u * (4 * 3 * 8192 + 4 * 32 * 128 * 128));
    EXPECT_EQ(mk::kStateBytesFixed<Qwen35>, 52690944u);
    EXPECT_EQ((mk::slots<Qwen35, mk::buf::KvCache<Qwen35>>), 8u);
    EXPECT_EQ((mk::slots<Qwen35, mk::buf::SsmState<Qwen35>>), 24u);
    EXPECT_EQ((mk::slots<Qwen35, mk::buf::ConvState<Qwen35>>), 24u);
    // Layer 31 is the eighth attention layer, layer 30 the 24th delta-net layer.
    EXPECT_EQ((mk::first_slot<Qwen35, mk::buf::KvCache<Qwen35>, At<A5, 31>>), 7u);
    EXPECT_EQ((mk::first_slot<Qwen35, mk::buf::SsmState<Qwen35>, At<D0, 28, 3>>), 21u);
    EXPECT_EQ((mk::first_slot<Qwen35, mk::buf::KvCache<Qwen35>, At<D2, 13, 2>>), 3u);
    // 4,096 positions fit the card beside 5.67 GB of weights: (16,764,764,160 - weights - fixed
    // state) / 32,768 positions.
    EXPECT_TRUE(mk::fits_device<Qwen35>(5669554176, 262144));
}

TEST(Qwen35, ABlockIsAThreadPerHeadDimensionAndOneFitsAnSm) {
    EXPECT_EQ(mk::Grid<Qwen35>::threads, 256u);
    // Xs (12,288 floats), Scratch, attention's buffers and the pick's: past 48 KB.
    EXPECT_EQ(mk::Grid<Qwen35>::shared_bytes, 88928u);
    EXPECT_TRUE(mk::Grid<Qwen35>::dynamic_shared);
    // A second block per SM does not fit 102,400 bytes, so the preferred 2 moves to 1.
    EXPECT_EQ(mk::Grid<Qwen35>::range.lowest, 1u);
    EXPECT_EQ(mk::Grid<Qwen35>::range.highest, 1u);
    EXPECT_EQ(mk::Grid<Qwen35>::range.binds, mk::Limit::SharedPerSm);
    EXPECT_EQ(mk::Grid<Qwen35>::blocks, 66u);
    // 16 members a KV head: 4 x 16 floats each for the merge's maxima and sums.
    EXPECT_EQ(mk::buf::MergeMax<Qwen35>::bytes(mk::shape_of<Qwen35>), 256u);
    EXPECT_EQ(mk::buf::WarpAcc<Qwen35>::bytes(mk::shape_of<Qwen35>), 32768u);
}

TEST(Qwen35, AStepStreamsEveryMatrixOfTheFileButTheEmbedding) {
    constexpr std::uint64_t pos = 100;
    const mk::fusion::Traffic t =
        mk::fusion::traffic(mk::StepOps<Qwen35>{}, mk::shape_of<Qwen35>, pos);
    // The file's tensor bytes, 5,669,554,176, less its F32 tensors (4,245,504) and token_embd
    // (572,129,280), read with gguf-py.
    EXPECT_EQ(t.weights, 5093179392u);
    // The caches to the position, and the recurrent states whole.
    EXPECT_EQ(t.state, pos * 32768 + 52690944);
}

TEST(Kinds, ASecondKindStreamsItsOwnMatrices) {
    const mk::fusion::Traffic t =
        mk::fusion::traffic(mk::StepOps<TwoKinds>{}, mk::shape_of<TwoKinds>, kGatePos);
    // Bf16's seven in BF16; gate and up in BF16 and down in Q8_0, 34 bytes for 32 weights.
    constexpr std::uint64_t bf16 = 2 * (2 * 2048 * 1024 + 2 * 1024 * 1024 + 3 * 3072 * 1024);
    constexpr std::uint64_t ffn  = 2 * 2 * 3072 * 1024 + 1024 * 3072 / 32 * 34;
    EXPECT_EQ(t.weights, 20 * bf16 + 8 * ffn + 2 * 151936u * 1024);
}

// A kind that names its operations, Os: the generator cuts them into its phases.
template <class K, class Os>
struct Naming : K {
    using Ops = Os;
};

TEST(Ops, TheGeneratorCutsEachKindsOperationsIntoItsPhases) {
    using Qwen3Ops = Naming<Bf16, mk::AttentionLayerOps>;
    EXPECT_TRUE((std::is_same_v<mk::GeneratedPhases<Qwen06, Qwen3Ops>, mk::LayerPhases>));
    using GatedOps = Naming<A1, mk::GatedAttentionLayerOps>;
    EXPECT_TRUE(
        (std::is_same_v<mk::GeneratedPhases<Qwen35, GatedOps>, mk::GatedAttentionPhases>));
    EXPECT_TRUE((std::is_same_v<mk::GeneratedPhases<Qwen35, Naming<D0, mk::DeltaNetLayerOps>>,
                                mk::DeltaNetPhases>));
    // No cut of the operations has fewer phases. A kind that names none keeps its Phases.
    EXPECT_EQ((mk::fusion::min_phases<mk::KindOps<Qwen06, Qwen3Ops>>()), 6u);
    EXPECT_TRUE((std::is_same_v<mk::KindPhases<Qwen06, Qwen3Ops>, mk::LayerPhases>));
    EXPECT_TRUE((std::is_same_v<mk::KindPhases<Qwen06, Bf16>, mk::LayerPhases>));
}

TEST(Ops, AnOperationThatReadsWhatAnotherBlockWroteStartsAPhase) {
    // Attention reads all of Q, whose rows other blocks' warps write: a barrier comes first.
    using Norm  = mk::RmsNorm<mk::buf::Residual, mk::tensor::AttnNorm>;
    using Q     = mk::MatVec<mk::tensor::Q, mk::buf::Qcur>;
    using Three = Naming<Bf16, mk::OpList<Norm, Q, mk::AttentionPart>>;
    using Two   = mk::PhaseList<mk::PhaseOf<Norm, Q>, mk::PhaseOf<mk::AttentionPart>>;
    EXPECT_TRUE((std::is_same_v<mk::GeneratedPhases<Qwen06, Three>, Two>));
}
} // namespace

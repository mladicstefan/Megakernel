#include "config/checksum_kernel.hpp"
#include "config/config.hpp"
#include "config/model_spec.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {
// A model's members by the small concept they belong to, so a test model can leave one out.
struct Shape {
    static constexpr std::uint32_t n_layer = 2, n_embd = 512, n_ff = 1536;
};
struct Attention {
    static constexpr std::uint32_t n_head = 8, n_head_kv = 2, head_dim = 64;
};
struct Vocabulary {
    static constexpr std::uint32_t n_vocab = 1024;
};
struct Constants {
    static constexpr float norm_eps = 1e-6f, rope_base = 1e6f;
};
struct Layer {
    mk::Tensor q;
};
struct Tensors {
    static constexpr mk::Tensor token_embd{}, output_norm{}, output{};
    static constexpr Layer      layers[2]{};
};

template <std::uint32_t Positions>
struct Model : Shape, Attention, Vocabulary, Constants, Tensors {
    static constexpr std::uint32_t context_length = Positions;
};
static_assert(mk::ModelSpec<Model<40960>>);

// One requirement missing each.
struct NoHeadDim : Shape, Vocabulary, Constants, Tensors {
    static constexpr std::uint32_t n_head = 8, n_head_kv = 2, context_length = 40960;
};
struct NoContextLength : Shape, Attention, Vocabulary, Constants, Tensors {};
struct NoRopeBase : Shape, Attention, Vocabulary, Tensors {
    static constexpr float         norm_eps       = 1e-6f;
    static constexpr std::uint32_t context_length = 40960;
};
struct NoLayers : Shape, Attention, Vocabulary, Constants {
    static constexpr mk::Tensor    token_embd{}, output_norm{}, output{};
    static constexpr std::uint32_t context_length = 40960;
};
static_assert(!mk::ModelSpec<NoHeadDim>);
static_assert(!mk::ModelSpec<NoContextLength>);
static_assert(!mk::ModelSpec<NoRopeBase>);
static_assert(!mk::ModelSpec<NoLayers>);

using Long  = mk::EngineConfig<Model<40960>, mk::Rtx4070TiSuper>;
using Short = mk::EngineConfig<Model<2048>, mk::Rtx4070TiSuper>;
static_assert(mk::MegakernelConfig<Long>);
static_assert(mk::DecoderConfig<mk::LlamaCpuConfig<Model<40960>>>);

// A configuration by the members each concept asks for, so a test configuration can leave one
// out: a build that does so fails at the concept, not somewhere in a kernel.
struct DecoderParts {
    using Model = ::Model<40960>;
    using Kv    = mk::KvBF16;
    static constexpr std::uint32_t n_ctx              = 4096;
    static constexpr bool          llama_cpu_rounding = false;
};
struct ReferenceThreads {
    static constexpr unsigned reference_threads = 256;
};
// A block's threads are not the configuration's: the megakernel's phases state them.
struct GridParts {
    using Gpu = mk::Rtx4070TiSuper;
};
struct SpinLimit {
    static constexpr unsigned barrier_spin_limit = 1u << 20;
};
struct PreferredBlocksPerSm {
    static constexpr unsigned preferred_blocks_per_sm = 2;
};
struct Complete : DecoderParts, ReferenceThreads, GridParts, SpinLimit, PreferredBlocksPerSm {};
struct NoReferenceThreads : DecoderParts, GridParts, SpinLimit, PreferredBlocksPerSm {};
struct NoSpinLimit : DecoderParts, ReferenceThreads, GridParts, PreferredBlocksPerSm {};
// The GPU type has no blocks per SM to fall back on: the configuration names its preference.
struct NoPreferredBlocksPerSm : DecoderParts, ReferenceThreads, GridParts, SpinLimit {};
static_assert(mk::MegakernelConfig<Complete>);
static_assert(!mk::DecoderConfig<NoReferenceThreads>);
static_assert(mk::DecoderConfig<NoSpinLimit> && !mk::MegakernelConfig<NoSpinLimit>);
static_assert(mk::DecoderConfig<NoPreferredBlocksPerSm> &&
              !mk::MegakernelConfig<NoPreferredBlocksPerSm>);

struct NoThreads {
    static constexpr unsigned blocks_per_sm = 4;
};
struct NoBlocksPerSm {
    static constexpr unsigned threads = 256;
};
static_assert(mk::ChecksumKernel<mk::Checksum256x4>);
static_assert(!mk::ChecksumKernel<NoThreads>);
static_assert(!mk::ChecksumKernel<NoBlocksPerSm>);

TEST(EngineConfig, TheCacheHoldsAtMostTheModelsContext) {
    // MK_N_CTX is CMake's cap on the positions, 4,096 unless the build says otherwise.
    constexpr std::uint32_t cap = MK_N_CTX;
    EXPECT_EQ(Long::n_ctx, std::min<std::uint32_t>(cap, 40960));
    EXPECT_EQ(Short::n_ctx, std::min<std::uint32_t>(cap, 2048));
    EXPECT_EQ(mk::LlamaCpuConfig<Model<2048>>::n_ctx, Short::n_ctx);
}

TEST(EngineConfig, TheReferencePassTakesItsBlockSizeFromTheConfiguration) {
    EXPECT_EQ(Long::reference_threads, 256u);
    EXPECT_EQ(mk::LlamaCpuConfig<Model<2048>>::reference_threads, Long::reference_threads);
}

// Made-up layer tables of two matrices: a layer's kind is the dtype of each.
struct TwoMatrices {
    mk::DType q, down;
};
struct Dtypes {
    mk::DType q, down;
    constexpr bool operator==(const Dtypes&) const = default;
};
constexpr Dtypes dtypes(const TwoMatrices& l) {
    return {l.q, l.down};
}
constexpr TwoMatrices kBf16{mk::DType::BF16, mk::DType::BF16};
constexpr TwoMatrices kQ8{mk::DType::Q8_0, mk::DType::Q8_0};
constexpr TwoMatrices kQ8Down{mk::DType::BF16, mk::DType::Q8_0}; // down alone in Q8_0

using Spans = std::vector<std::pair<std::uint32_t, std::uint32_t>>; // (first, count) of each run
template <std::size_t N>
Spans spans(const mk::RunTable<N>& t) {
    Spans s;
    for (std::uint32_t r = 0; r < t.count; ++r) {
        s.emplace_back(t.runs[r].first, t.runs[r].count);
    }
    return s;
}

TEST(LayerRuns, OneKindIsOneRun) {
    constexpr TwoMatrices layers[] = {kBf16, kBf16, kBf16, kBf16};
    EXPECT_EQ(spans(mk::run_lengths(layers, dtypes)), (Spans{{0, 4}}));
}

TEST(LayerRuns, AlternatingKindsAreARunEach) {
    constexpr TwoMatrices layers[] = {kBf16, kQ8, kBf16, kQ8};
    EXPECT_EQ(spans(mk::run_lengths(layers, dtypes)), (Spans{{0, 1}, {1, 1}, {2, 1}, {3, 1}}));
}

TEST(LayerRuns, ARunAtTheEndHoldsTheLastLayer) {
    constexpr TwoMatrices layers[] = {kBf16, kBf16, kQ8Down, kQ8Down, kQ8Down};
    EXPECT_EQ(spans(mk::run_lengths(layers, dtypes)), (Spans{{0, 2}, {2, 3}}));
}

TEST(LayerRuns, ASingleLayerIsOneRun) {
    constexpr TwoMatrices layers[] = {kQ8};
    EXPECT_EQ(spans(mk::run_lengths(layers, dtypes)), (Spans{{0, 1}}));
}

TEST(LayerRuns, OneMatrixOfAnotherDtypeIsAnotherKind) {
    constexpr TwoMatrices layers[] = {kBf16, kQ8Down, kQ8Down, kBf16};
    EXPECT_EQ(spans(mk::run_lengths(layers, dtypes)), (Spans{{0, 1}, {1, 2}, {3, 1}}));
}

// The runs as types: each run's kind is its first layer's, and two runs of one kind share it.
template <Dtypes D>
struct Kind {};
constexpr TwoMatrices kMixed[]  = {kBf16, kBf16, kQ8, kQ8Down, kBf16};
constexpr auto        kMixedRuns = mk::run_lengths(kMixed, dtypes);
template <std::size_t L>
using KindAt    = Kind<dtypes(kMixed[L])>;
using Bf16Kind  = Kind<Dtypes{mk::DType::BF16, mk::DType::BF16}>;
using Q8Kind    = Kind<Dtypes{mk::DType::Q8_0, mk::DType::Q8_0}>;
using Q8Down    = Kind<Dtypes{mk::DType::BF16, mk::DType::Q8_0}>;
using MixedRuns = mk::LayerRuns<mk::LayerRun<Bf16Kind, 0, 2>, mk::LayerRun<Q8Kind, 2, 1>,
                                mk::LayerRun<Q8Down, 3, 1>, mk::LayerRun<Bf16Kind, 4, 1>>;
static_assert(std::is_same_v<mk::RunsOf<kMixedRuns, KindAt>, MixedRuns>);

// The runs hold every layer once, in order, or a model's decoders would skip or repeat one.
static_assert(mk::holds_layers(MixedRuns{}, 5));
static_assert(!mk::holds_layers(MixedRuns{}, 6));
static_assert(!mk::holds_layers(mk::LayerRuns<mk::LayerRun<Q8Kind, 1, 4>>{}, 5)); // from 1
static_assert(!mk::holds_layers( // a gap
    mk::LayerRuns<mk::LayerRun<Q8Kind, 0, 2>, mk::LayerRun<Bf16Kind, 3, 2>>{}, 5));
static_assert(!mk::holds_layers( // an empty run
    mk::LayerRuns<mk::LayerRun<Q8Kind, 0, 5>, mk::LayerRun<Bf16Kind, 5, 0>>{}, 5));

TEST(LayerRuns, EachLayerIsVisitedOnceInOrderWithItsRun) {
    // (layer, its run's first layer, 0 for Bf16Kind, 1 Q8Kind, 2 Q8Down)
    std::vector<std::tuple<std::uint32_t, std::uint32_t, int>> seen;
    mk::for_each_layer(MixedRuns{}, [&]<class R>(std::type_identity<R>, std::uint32_t l) {
        using K = typename R::kind;
        seen.emplace_back(l, R::first,
                          std::is_same_v<K, Bf16Kind> ? 0 : std::is_same_v<K, Q8Kind> ? 1 : 2);
    });
    EXPECT_EQ(seen, (std::vector<std::tuple<std::uint32_t, std::uint32_t, int>>{
                        {0, 0, 0}, {1, 0, 0}, {2, 2, 1}, {3, 3, 2}, {4, 4, 0}}));
}
} // namespace

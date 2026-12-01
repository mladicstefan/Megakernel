#include "reference/trace.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

// A trace's tensors by name, for a made-up model of two kinds of layer that keep different
// intermediates: each layer's are those its kind names, in its kind's order.
namespace {
struct Layer {
    mk::Tensor q;
};
// Every field either kind has, as an architecture's LayerTrace is.
struct LayerTrace {
    float a[4];
    float b[2];
    float c[3];
};
struct KindA {
    template <class T, class F>
    static void for_each_tensor(T& t, F&& f) {
        f(std::string_view{"a"}, std::span{t.a});
        f(std::string_view{"b"}, std::span{t.b});
    }
};
struct KindC {
    template <class T, class F>
    static void for_each_tensor(T& t, F&& f) {
        f(std::string_view{"c"}, std::span{t.c});
    }
};
struct TwoKinds {
    static constexpr std::uint32_t n_layer = 3, n_embd = 8, n_ff = 16, n_head = 2,
                                   n_head_kv = 1, head_dim = 4, n_vocab = 32,
                                   context_length = 64;
    static constexpr float      norm_eps = 1e-6f, rope_base = 1e6f;
    static constexpr mk::Tensor token_embd{}, output_norm{}, output{};
    static constexpr Layer      layers[n_layer]{};
    using LayerTrace = ::LayerTrace;
    // Layers 0 and 2 of kind A, layer 1 of kind C.
    using Runs = mk::LayerRuns<mk::LayerRun<KindA, 0, 1>, mk::LayerRun<KindC, 1, 1>,
                               mk::LayerRun<KindA, 2, 1>>;
};
static_assert(mk::ModelSpec<TwoKinds>);

using Seen = std::vector<std::tuple<int, std::string, std::size_t>>; // (layer, name, values)

TEST(Trace, EachLayerHasTheTensorsOfItsKind) {
    const auto t = std::make_unique<mk::Trace<TwoKinds>>();
    Seen       seen;
    mk::for_each_tensor(std::as_const(*t),
                        [&](int layer, std::string_view name, std::span<const float> values) {
                            seen.emplace_back(layer, name, values.size());
                        });
    EXPECT_EQ(seen, (Seen{{-1, "embd", 8},
                          {0, "a", 4},
                          {0, "b", 2},
                          {1, "c", 3},
                          {2, "a", 4},
                          {2, "b", 2},
                          {-1, "result_norm", 8}}));
}

TEST(Trace, ALayersTensorsAreItsOwnFields) {
    const auto t = std::make_unique<mk::Trace<TwoKinds>>();
    mk::for_each_tensor(*t, [](int layer, std::string_view, std::span<float> values) {
        for (float& v : values) {
            v = static_cast<float>(layer);
        }
    });
    EXPECT_EQ(t->layers[1].c[2], 1.0f);
    EXPECT_EQ(t->layers[2].a[3], 2.0f);
    EXPECT_EQ(t->layers[1].a[0], 0.0f); // kind C names no a
    EXPECT_EQ(t->result_norm[7], -1.0f);
}
} // namespace

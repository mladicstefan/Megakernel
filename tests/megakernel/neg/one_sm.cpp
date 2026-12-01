// expect: no blocks per SM run the megakernel: the fewest that give every KV head a block do not fit in the shared memory of one SM
// Qwen3-0.6B on an RTX 4070 Ti SUPER of one SM: its 8 KV heads take 8 blocks on that SM, and
// more than 4 of its blocks do not fit in the SM's shared memory.
#include "megakernel/phases.hpp"

#include <cstdint>

struct Layer {
    mk::Tensor q;
};
struct Kind { // the grid reads no matrix
    using Phases = mk::LayerPhases;
};
struct Qwen06 {
    static constexpr std::uint32_t n_layer = 28, n_embd = 1024, n_ff = 3072, n_head = 16,
                                   n_head_kv = 8, head_dim = 128, n_vocab = 151936,
                                   context_length = 40960;
    static constexpr float      norm_eps = 1e-6f, rope_base = 1e6f;
    static constexpr mk::Tensor token_embd{}, output_norm{}, output{};
    static constexpr Layer      layers[n_layer]{};
    using Runs = mk::LayerRuns<mk::LayerRun<Kind, 0, n_layer>>;
};
struct OneSm : mk::Rtx4070TiSuper {
    static constexpr unsigned sms = 1;
};
static_assert(mk::Grid<mk::EngineConfig<Qwen06, OneSm>>::blocks > 0);

// expect: a block needs more shared memory than it may opt in to, the GPU's max_dynamic_shared_bytes
// Qwen3-4B's shape on an RTX 4070 Ti SUPER whose blocks may opt in to 64 KB: one block of its
// 75,712 bytes fits the SM's shared memory, but no block may take that much.
#include "megakernel/phases.hpp"

#include <cstdint>

struct Layer {
    mk::Tensor q;
};
struct Kind { // the grid reads no matrix
    using Phases = mk::LayerPhases;
};
struct Qwen4B {
    static constexpr std::uint32_t n_layer = 36, n_embd = 2560, n_ff = 9728, n_head = 32,
                                   n_head_kv = 8, head_dim = 128, n_vocab = 151936,
                                   context_length = 40960;
    static constexpr float      norm_eps = 1e-6f, rope_base = 1e6f;
    static constexpr mk::Tensor token_embd{}, output_norm{}, output{};
    static constexpr Layer      layers[n_layer]{};
    using Runs = mk::LayerRuns<mk::LayerRun<Kind, 0, n_layer>>;
};
struct OptIn64K : mk::Rtx4070TiSuper {
    static constexpr unsigned max_dynamic_shared_bytes = 65536;
};
static_assert(mk::Grid<mk::EngineConfig<Qwen4B, OptIn64K>>::blocks > 0);

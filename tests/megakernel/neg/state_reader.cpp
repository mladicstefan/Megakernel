// expect: invalid fusion (anti), on SsmState
// A snapshot of a gated delta net's recurrent state in the phase of its delta rule: the snapshot
// reads every row while other blocks' warps rewrite theirs in place, so a grid barrier must
// separate them. Qwen3.5-9B's numbers on the RTX 4070 Ti SUPER.
#include "config/formats.hpp"
#include "megakernel/phases.hpp"

#include <cstdint>
#include <tuple>

struct Layer {
    mk::Tensor q;
};
struct Kind {
    using Phases = mk::DeltaNetPhases;
};
struct Qwen35 {
    static constexpr std::uint32_t n_layer = 32, n_embd = 4096, n_ff = 12288, n_head = 16,
                                   n_head_kv = 4, head_dim = 256, n_vocab = 248320,
                                   context_length = 262144;
    static constexpr std::uint32_t n_rot = 64, conv_kernel = 4, n_k_heads = 16, n_v_heads = 32,
                                   delta_dim = 128;
    static constexpr float      norm_eps = 1e-6f, rope_base = 1e7f;
    static constexpr mk::Tensor token_embd{}, output_norm{}, output{};
    static constexpr Layer      layers[n_layer]{};
    using Runs = mk::LayerRuns<mk::LayerRun<Kind, 0, n_layer>>;
};
using C = mk::EngineConfig<Qwen35, mk::Rtx4070TiSuper>;
struct Snapshot {
    template <mk::MegakernelConfig>
    using effects = mk::fusion::Effects<mk::fusion::Rd<mk::buf::SsmState<C>>>;
};
static_assert(mk::fusion::Valid<std::tuple<mk::PhaseOp<Snapshot, C, Kind>,
                                           mk::PhaseOp<mk::DeltaRulePhase, C, Kind>>>::ok);

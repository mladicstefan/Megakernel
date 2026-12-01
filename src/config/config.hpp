#pragma once
#include "config/gpu.hpp"
#include "config/kv_format.hpp"
#include "config/model_spec.hpp"
#include "config/row_kernel.hpp"

#include <algorithm>
#include <concepts>
#include <cstdint>

// What a build is compiled for. A configuration is a type, and the decoders and the
// megakernel are templates over it: nothing here is decided at run time. nvcc compiles this
// header: C++20 only.
#ifndef MK_N_CTX
#error "MK_N_CTX is not defined: CMake's MK_N_CTX caps the positions of the KV cache"
#endif

namespace mk {
// What a decoder needs:
// - Model, the model it decodes
// - Kv, the KV cache's format
// - n_ctx, the positions the KV cache holds
// - llama_cpu_rounding, whether the ops also round where llama.cpp's CPU backend rounds
// - reference_threads, the threads in a block of the reference pass's kernels
template <class C>
concept DecoderConfig = ModelSpec<typename C::Model> && KvFormat<typename C::Kv> && requires {
    { C::n_ctx } -> std::convertible_to<std::uint32_t>;
    { C::llama_cpu_rounding } -> std::convertible_to<bool>;
    { C::reference_threads } -> std::convertible_to<unsigned>;
};

// What the megakernel needs on top:
// - Gpu, the GPU the grid is sized for
// - threads, the threads of a block
// - preferred_blocks_per_sm, the blocks on each SM, before the megakernel's Grid moves it into
//   the range the model and the GPU allow
// - RowKernel, how a warp multiplies a BF16 row by a vector
// - barrier_spin_limit, how many times a block polls a grid barrier before it gives up
template <class C>
concept MegakernelConfig =
    DecoderConfig<C> && GpuSpec<typename C::Gpu> && RowKernel<typename C::RowKernel> && requires {
        { C::threads } -> std::convertible_to<unsigned>;
        { C::preferred_blocks_per_sm } -> std::convertible_to<unsigned>;
        { C::barrier_spin_limit } -> std::convertible_to<unsigned>;
    };

// The engine's own choices for model M on GPU G: FP32 arithmetic throughout, and a BF16
// cache like the weights. config/build.hpp names the one a build is for.
template <ModelSpec M, GpuSpec G>
struct EngineConfig {
    using Model = M;
    using Kv    = KvBF16;
    // CMake's MK_N_CTX, 4,096 by default as the roadmap measures up to that, and a model
    // trained for fewer positions gets those. Qwen3-0.6B allows 32,768, which would be 3.8 GB
    // of cache.
    static constexpr std::uint32_t n_ctx = std::min<std::uint32_t>(MK_N_CTX, M::context_length);
    static constexpr bool llama_cpu_rounding = false;
    // The reference pass's block size. Its kernels take one thread per element or stride by
    // it, so it does not change a result.
    static constexpr unsigned reference_threads = 256;

    using Gpu = G;
    // One thread per dimension of each query head of a group: how attention splits its work.
    static constexpr unsigned threads = M::n_head / M::n_head_kv * M::head_dim;
    // Measured on the RTX 4070 Ti SUPER with Qwen3-0.6B over 141 positions: 2.27 ms per step
    // with 2 blocks per SM, 2.29 with 1, 2.30 with 3, 2.43 with 4.
    // shortcut: one card and one model's 256 threads a block; measure again on another card or
    // for a model whose n_head / n_head_kv * head_dim differs.
    static constexpr unsigned preferred_blocks_per_sm = 2;
    using RowKernel = RowDot8;
    // About a second of spinning: a barrier that waits this long will never be met.
    static constexpr unsigned barrier_spin_limit = 1u << 27;
};

// llama.cpp's CPU backend, reproduced: its F16 cache and its rounding. For the op-by-op
// comparison of the reference pass with its dumps.
template <ModelSpec M>
struct LlamaCpuConfig {
    using Model = M;
    using Kv    = KvF16;
    static constexpr std::uint32_t n_ctx              = EngineConfig<M, BuildGpu>::n_ctx;
    static constexpr bool          llama_cpu_rounding = true;
    static constexpr unsigned      reference_threads =
        EngineConfig<M, BuildGpu>::reference_threads;
};
} // namespace mk

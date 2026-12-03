#pragma once
#include "megakernel/delta_net.hpp"
#include "megakernel/ops/matvec.hpp"

#include <cstddef>

// A gated delta net's projection to q, k and v and its short causal convolution (qwen35's): the
// warp that computes row c of the projection convolves channel c. Device code only; its effects
// are declared in phases.hpp. nvcc compiles this header: C++20 only.
namespace mk {
namespace {
// mixed[c] = W[c] . xs and out[c] = silu of channel c's convolution with taps, for each of this
// warp's rows c, with the channel's kept inputs: zeros at the start of a sequence.
template <MegakernelConfig C, MatrixHandle Mat>
__device__ void conv_projection(Mat w, const std::byte* base, const float* xs, float* kept,
                                const float* taps, bool start, float* mixed, float* out) {
    constexpr unsigned kTaps = C::Model::conv_kernel;
    for_rows<C>(w, base, xs, [kept, taps, start, mixed, out](unsigned c, float y) {
        float* const channel = kept + std::size_t{c} * (kTaps - 1);
        if (start) {
            for (unsigned i = 0; i + 1 < kTaps; ++i) {
                channel[i] = 0;
            }
        }
        mixed[c] = y;
        out[c]   = silu(conv_step<kTaps>(channel, taps + std::size_t{c} * kTaps, y));
    });
}
} // namespace
} // namespace mk

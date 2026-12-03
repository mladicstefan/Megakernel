#pragma once
#include "megakernel/delta_net.hpp"
#include "megakernel/ops/matvec.hpp"

// A gated delta net's two gates of each value head (qwen35's), each a projection of the vector in
// the block's shared memory. Device code only; their effects are declared in phases.hpp. nvcc
// compiles this header: C++20 only.
namespace mk {
namespace {
// beta[r] = sigmoid(W[r] . xs): how strongly value head r writes its state.
template <MegakernelConfig C, MatrixHandle Mat>
__device__ void write_strength(Mat w, const std::byte* base, const float* xs, float* beta) {
    for_rows<C>(w, base, xs, [beta](unsigned r, float y) { beta[r] = sigmoid(y); });
}
// g[r] = softplus(W[r] . xs + dt_bias[r]) * a[r]: the log of value head r's decay of its state.
template <MegakernelConfig C, MatrixHandle Mat>
__device__ void decay(Mat w, const std::byte* base, const float* xs, const float* dt_bias,
                      const float* a, float* g) {
    for_rows<C>(w, base, xs,
                [dt_bias, a, g](unsigned r, float y) { g[r] = softplus(y + dt_bias[r]) * a[r]; });
}
} // namespace
} // namespace mk

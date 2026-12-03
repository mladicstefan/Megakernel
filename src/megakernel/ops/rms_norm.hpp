#pragma once
#include "megakernel/ops/device.hpp"

// RMSNorm of a vector that other blocks wrote, into the block's shared memory. Device code
// only; its effects are declared in phases.hpp. nvcc compiles this header: C++20 only.
namespace mk {
namespace {
// xs = x / sqrt(mean(x^2) + eps) * weight.
template <MegakernelConfig C>
__device__ void load_normed(const float* x, const float* weight, unsigned n, float* xs,
                            float* scratch) {
    float squares = 0;
    for (unsigned i = threadIdx.x; i < n; i += Grid<C>::threads) {
        xs[i] = fresh(x + i);
        squares += xs[i] * xs[i];
    }
    const float scale =
        1.0f / sqrtf(block_sum<C>(squares, scratch) / static_cast<float>(n) + C::Model::norm_eps);
    for (unsigned i = threadIdx.x; i < n; i += Grid<C>::threads) {
        xs[i] = xs[i] * scale * weight[i];
    }
    __syncthreads();
}
} // namespace
} // namespace mk

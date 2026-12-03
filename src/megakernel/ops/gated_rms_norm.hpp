#pragma once
#include "megakernel/delta_net.hpp"
#include "megakernel/ops/device.hpp"

// The gated RMSNorm of a gated delta net's output (qwen35's), a warp per value head. Device code
// only; its effects are declared in phases.hpp. nvcc compiles this header: C++20 only.
namespace mk {
namespace {
// xs = each value head of x through the gated RMSNorm with weight norm and gate z, by every
// block as it loads x for the next matrix; block 0 also keeps it in keep.
template <MegakernelConfig C>
__device__ void gated_norm_heads(const float* x_in, const float* z_in, const float* norm,
                                 float* xs, float* keep) {
    using M                     = typename C::Model;
    constexpr unsigned kDim     = M::delta_dim;
    constexpr unsigned kPerLane = kDim / warp_size;
    const auto         sum      = [](float x) { return warp_sum(x); };
    const unsigned     lane     = threadIdx.x % warp_size;
    for (unsigned h = threadIdx.x / warp_size; h < M::n_v_heads; h += Grid<C>::warps_per_block) {
        float x[kPerLane];
        float w[kPerLane];
        float z[kPerLane];
        for (unsigned i = 0; i < kPerLane; ++i) {
            const unsigned d = lane + i * warp_size;
            x[i]             = fresh(x_in + h * kDim + d);
            w[i]             = norm[d];
            z[i]             = fresh(z_in + h * kDim + d);
        }
        gated_rms_norm(x, w, z, kDim, M::norm_eps, sum);
        for (unsigned i = 0; i < kPerLane; ++i) {
            xs[h * kDim + lane + i * warp_size] = x[i];
        }
    }
    __syncthreads();
    if (blockIdx.x == 0) {
        for (unsigned i = threadIdx.x; i < kValueDim<C>; i += Grid<C>::threads) {
            keep[i] = xs[i];
        }
    }
}
} // namespace
} // namespace mk

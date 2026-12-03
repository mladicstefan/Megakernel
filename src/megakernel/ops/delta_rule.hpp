#pragma once
#include "megakernel/delta_net.hpp"
#include "megakernel/ops/device.hpp"

#include <cmath>
#include <cstddef>

// A gated delta net's delta rule (qwen35's), each warp the rows of the value heads' states it
// owns. Device code only; its effects are declared in phases.hpp. nvcc compiles this header:
// C++20 only.
namespace mk {
namespace {
// The delta rule. Row r of the stacked states is row r % delta_dim of value head
// r / delta_dim, whose q and k are key head (r / delta_dim) % n_k_heads's, and its v is v[r].
// A lane holds delta_dim / warp_size values of the row, of q and of k, a warp_size apart.
// conv is q, k and v after the convolution, beta and g each value head's; ssm the stacked
// states, rewritten in place; out the rule's output. A sequence starts at position 0.
template <MegakernelConfig C>
__device__ void delta_rule(const float* conv, const float* beta, const float* g, float* ssm,
                           unsigned pos, float* out) {
    using M                     = typename C::Model;
    constexpr unsigned kDim     = M::delta_dim;
    constexpr unsigned kPerLane = kDim / warp_size;
    static_assert(kDim % warp_size == 0,
                  "ssm.state_size is not a multiple of the warp size: each lane of a warp holds "
                  "state_size / warp size of a row of the state");
    const auto         sum   = [](float x) { return warp_sum(x); };
    const unsigned     lane  = threadIdx.x % warp_size;
    const float        scale = 1.0f / sqrtf(static_cast<float>(kDim));
    const Rows         mine  = my_rows<C>(kValueDim<C>);
    unsigned           key   = M::n_k_heads; // the key head q and k hold: none yet
    float              q[kPerLane];
    float              k[kPerLane];
    for (unsigned r = mine.begin; r < mine.end; ++r) {
        const unsigned head = r / kDim;
        if (head % M::n_k_heads != key) { // a warp's rows span a head or two: normalize once each
            key = head % M::n_k_heads;
            for (unsigned i = 0; i < kPerLane; ++i) {
                q[i] = fresh(conv + key * kDim + lane + i * warp_size);
                k[i] = fresh(conv + kKeyDim<C> + key * kDim + lane + i * warp_size);
            }
            l2_normalize(q, M::norm_eps, sum);
            l2_normalize(k, M::norm_eps, sum);
        }
        float* const row = ssm + std::size_t{r} * kDim;
        float        state[kPerLane];
        for (unsigned i = 0; i < kPerLane; ++i) {
            state[i] = pos == 0 ? 0.0f : row[lane + i * warp_size]; // a sequence starts at 0
        }
        const float o = delta_row(state, k, q, fresh(conv + 2 * kKeyDim<C> + r),
                                  fresh(beta + head), expf(fresh(g + head)),
                                  scale, sum);
        for (unsigned i = 0; i < kPerLane; ++i) {
            row[lane + i * warp_size] = state[i];
        }
        if (lane == 0) {
            out[r] = o;
        }
    }
}
} // namespace
} // namespace mk

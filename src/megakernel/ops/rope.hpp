#pragma once
#include "megakernel/ops/device.hpp"

// RoPE of a KV head's query heads and its K in the block's shared memory. Device code only; its
// effects are declared in phases.hpp, as part of attention's. nvcc compiles this header: C++20
// only.
namespace mk {
namespace {
// Thread t < n_rot / 2 turns element t with element t + n_rot / 2 of each query head of the
// group in q and of k, by this position's row of the table: its cosines, then its sines. The
// dimensions from n_rot on stay.
template <MegakernelConfig C, class Q, class K>
__device__ void rope_heads(Q& q, K& k, const float* rope, unsigned t) {
    static_assert(C::Model::n_rot % 2 == 0 && C::Model::n_rot <= C::Model::head_dim,
                  "RoPE turns pairs of a head's first n_rot dimensions");
    constexpr unsigned kRotHalf = C::Model::n_rot / 2; // element t turns with t + kRotHalf
    if (t < kRotHalf) {
        const float c = rope[t];
        const float r = rope[kRotHalf + t];
        for (unsigned h = 0; h < kGroup<C>; ++h) {
            const float q0     = q[h][t], q1 = q[h][t + kRotHalf];
            q[h][t]            = q0 * c - q1 * r;
            q[h][t + kRotHalf] = q0 * r + q1 * c;
        }
        const float k0  = k[t], k1 = k[t + kRotHalf];
        k[t]            = k0 * c - k1 * r;
        k[t + kRotHalf] = k0 * r + k1 * c;
    }
}
} // namespace
} // namespace mk

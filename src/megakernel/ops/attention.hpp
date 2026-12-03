#pragma once
#include "megakernel/ops/device.hpp"

#include <cmath>
#include <cstddef>

// Attention over the KV cache, in two halves with a grid barrier between them: every block sums
// its part of the softmax of one KV head's query heads, then one block per KV head merges the
// parts. Device code only; its effects are declared in phases.hpp. nvcc compiles this header:
// C++20 only.
namespace mk {
namespace {
// What the kernel derives from the model's numbers, beyond phases.hpp's.
template <MegakernelConfig C>
constexpr unsigned kHalf = C::Model::head_dim / 2;
// Head dimensions one lane of a warp holds.
template <MegakernelConfig C>
constexpr unsigned kLaneDims = C::Model::head_dim / warp_size;
// Attention's members of each KV head on the build's grid.
template <MegakernelConfig C>
constexpr unsigned kMembers = attention_members<C>(Grid<C>::blocks);

// How much of a softmax one block, or one warp, has summed for each query head of a group:
// the largest score it saw, and the sums of exp(score - max) and of exp(score - max) * V.
// Two of these merge by scaling each with exp(its max - the larger max).
template <MegakernelConfig C>
struct AttnPartial {
    float max[kGroup<C>];
    float sum[kGroup<C>];
    float acc[kGroup<C>][C::Model::head_dim];
};

// The factor that brings a partial with largest score `max` to the scale of `to`. A
// partial that saw no position has max = -infinity and counts for nothing.
__device__ float rescale(float max, float to) {
    return max == -INFINITY ? 0.0f : expf(max - to);
}

// The first half of attention, by every block: this block's part of the softmax of one KV
// head's two query heads. The grid's warps split the cached positions among them, position
// j going to warp j % (members * warps per block) of the KV head's blocks. A warp reads the
// K and V of a position once, for both query heads, each lane holding kLaneDims
// dimensions. This step's own K and V come from shared memory, in the cache's precision.
template <MegakernelConfig C>
__device__ void attention_part(unsigned kv_head, unsigned member,
                               const typename C::Model::LayerTrace* in, const float* q_norm,
                               const float* k_norm, typename C::Kv::Bits* k_cache,
                               typename C::Kv::Bits* v_cache, const float* rope, unsigned pos,
                               AttnPartial<C>* mine, float* scratch) {
    using Kv = typename C::Kv;
    using M  = typename C::Model;
    constexpr unsigned kWarpsPerBlock = Grid<C>::warps_per_block;
    __shared__ BlockArray<C, buf::AttnQ<C>, float[kGroup<C>][M::head_dim]>        q;
    __shared__ BlockArray<C, buf::AttnK<C>, float[M::head_dim]>                   k;
    __shared__ BlockArray<C, buf::AttnV<C>, float[M::head_dim]>                   v;
    __shared__ BlockArray<C, buf::WarpMax<C>, float[kWarpsPerBlock][kGroup<C>]> warp_max;
    __shared__ BlockArray<C, buf::WarpSum<C>, float[kWarpsPerBlock][kGroup<C>]> warp_sum_;
    __shared__ BlockArray<C, buf::WarpAcc<C>, float[kWarpsPerBlock][kGroup<C>][M::head_dim]>
                   warp_acc;
    const unsigned t    = threadIdx.x;
    const unsigned slot = kv_head * M::head_dim;
    const float    n    = static_cast<float>(M::head_dim);

    // q_norm of both query heads and k_norm, then RoPE.
    float squares[kGroup<C> + 1] = {};
    if (t < M::head_dim) {
        for (unsigned h = 0; h < kGroup<C>; ++h) {
            q[h][t]    = fresh(in->Qcur + (kv_head * kGroup<C> + h) * M::head_dim + t);
            squares[h] = q[h][t] * q[h][t];
        }
        k[t]            = fresh(in->Kcur + slot + t);
        v[t]            = fresh(in->Vcur + slot + t);
        squares[kGroup<C>] = k[t] * k[t];
    }
    float scale[kGroup<C> + 1];
    for (unsigned h = 0; h <= kGroup<C>; ++h) {
        scale[h] = 1.0f / sqrtf(block_sum<C>(squares[h], scratch) / n + M::norm_eps);
    }
    if (t < M::head_dim) {
        for (unsigned h = 0; h < kGroup<C>; ++h) {
            q[h][t] = q[h][t] * scale[h] * q_norm[t];
        }
        k[t] = k[t] * scale[kGroup<C>] * k_norm[t];
    }
    __syncthreads();
    if (t < kHalf<C>) { // element t rotates with element t + kHalf<C>
        const float c = rope[t];
        const float r = rope[kHalf<C> + t];
        for (unsigned h = 0; h < kGroup<C>; ++h) {
            const float q0  = q[h][t], q1 = q[h][t + kHalf<C>];
            q[h][t]         = q0 * c - q1 * r;
            q[h][t + kHalf<C>] = q0 * r + q1 * c;
        }
        const float k0 = k[t], k1 = k[t + kHalf<C>];
        k[t]           = k0 * c - k1 * r;
        k[t + kHalf<C>]   = k0 * r + k1 * c;
    }
    __syncthreads();

    // Later steps read this position from the cache, so this step uses the same rounded
    // values. One block per KV head writes the cache: one writer per slot.
    if (t < M::head_dim) {
        const typename Kv::Bits k_bits = Kv::store(k[t]);
        const typename Kv::Bits v_bits = Kv::store(v[t]);
        if (member == 0) {
            k_cache[std::size_t{pos} * kKvPerPos<C> + slot + t] = k_bits;
            v_cache[std::size_t{pos} * kKvPerPos<C> + slot + t] = v_bits;
        }
        k[t] = Kv::load(k_bits);
        v[t] = Kv::load(v_bits);
    }
    __syncthreads();

    // An online softmax over this warp's positions, for both query heads.
    const unsigned warp   = t / warp_size;
    const unsigned dim    = (t % warp_size) * kLaneDims<C>; // this lane's first dimension
    const float    scaled = 1.0f / sqrtf(n);
    float          max[kGroup<C>];
    float          sum[kGroup<C>] = {};
    float          acc[kGroup<C>][kLaneDims<C>] = {};
    for (unsigned h = 0; h < kGroup<C>; ++h) {
        max[h] = -INFINITY;
    }
    for (unsigned j = member * kWarpsPerBlock + warp; j <= pos; j += kMembers<C> * kWarpsPerBlock) {
        float kj[kLaneDims<C>];
        float vj[kLaneDims<C>];
        for (unsigned d = 0; d < kLaneDims<C>; ++d) {
            const std::size_t at = std::size_t{j} * kKvPerPos<C> + slot + dim + d;
            kj[d]                = j < pos ? Kv::load(k_cache[at]) : k[dim + d];
            vj[d]                = j < pos ? Kv::load(v_cache[at]) : v[dim + d];
        }
        for (unsigned h = 0; h < kGroup<C>; ++h) {
            float dot = 0;
            for (unsigned d = 0; d < kLaneDims<C>; ++d) {
                dot += kj[d] * q[h][dim + d];
            }
            const float score = warp_sum(dot) * scaled;
            float       weight = 1.0f;
            if (score > max[h]) { // a new maximum: bring what is summed so far to its scale
                const float shrink = expf(max[h] - score);
                max[h]             = score;
                sum[h] *= shrink;
                for (unsigned d = 0; d < kLaneDims<C>; ++d) {
                    acc[h][d] *= shrink;
                }
            } else {
                weight = expf(score - max[h]);
            }
            sum[h] += weight;
            for (unsigned d = 0; d < kLaneDims<C>; ++d) {
                acc[h][d] += weight * vj[d];
            }
        }
    }
    for (unsigned h = 0; h < kGroup<C>; ++h) {
        for (unsigned d = 0; d < kLaneDims<C>; ++d) {
            warp_acc[warp][h][dim + d] = acc[h][d];
        }
        if (t % warp_size == 0) {
            warp_max[warp][h]  = max[h];
            warp_sum_[warp][h] = sum[h];
        }
    }
    __syncthreads();

    // Merge the block's warps. Thread t has query head t / head_dim, dimension t % head_dim.
    const unsigned h = t / M::head_dim;
    const unsigned i = t % M::head_dim;
    float          block_max_ = warp_max[0][h];
    for (unsigned w = 1; w < kWarpsPerBlock; ++w) {
        block_max_ = fmaxf(block_max_, warp_max[w][h]);
    }
    float total = 0;
    float value = 0;
    for (unsigned w = 0; w < kWarpsPerBlock; ++w) {
        const float f = rescale(warp_max[w][h], block_max_);
        total += f * warp_sum_[w][h];
        value += f * warp_acc[w][h][i];
    }
    mine->acc[h][i] = value;
    if (i == 0) {
        mine->max[h] = block_max_;
        mine->sum[h] = total;
    }
}

// The second half, by one block per KV head: merges the blocks' partials into kqv_out.
// parts is the first member's partial; member m's is n_head_kv further for each m.
template <MegakernelConfig C>
__device__ void attention_merge(unsigned kv_head, unsigned pos, const AttnPartial<C>* parts,
                                typename C::Model::LayerTrace* out) {
    using M = typename C::Model;
    __shared__ BlockArray<C, buf::MergeMax<C>, float[kGroup<C>][kMembers<C>]> max;
    __shared__ BlockArray<C, buf::MergeSum<C>, float[kGroup<C>][kMembers<C>]> sum;
    const unsigned t = threadIdx.x;
    // Members past this one saw no position yet.
    const unsigned members = min(kMembers<C>, pos / Grid<C>::warps_per_block + 1);
    // A group of many members has more partials to load than the block has threads.
    constexpr unsigned kRounds =
        (kGroup<C> * kMembers<C> + Grid<C>::threads - 1) / Grid<C>::threads;
    for (unsigned r = 0; r < kRounds; ++r) {
        const unsigned i = r * Grid<C>::threads + t;
        if (i < kGroup<C> * members) {
            const AttnPartial<C>& part = parts[(i / kGroup<C>) * M::n_head_kv];
            max[i % kGroup<C>][i / kGroup<C>] = fresh(&part.max[i % kGroup<C>]);
            sum[i % kGroup<C>][i / kGroup<C>] = fresh(&part.sum[i % kGroup<C>]);
        }
    }
    __syncthreads();
    const unsigned h      = t / M::head_dim;
    const unsigned i      = t % M::head_dim;
    float          largest = max[h][0];
    for (unsigned m = 1; m < members; ++m) {
        largest = fmaxf(largest, max[h][m]);
    }
    float total = 0;
    float value = 0;
    for (unsigned m = 0; m < members; ++m) {
        const float f = rescale(max[h][m], largest);
        total += f * sum[h][m];
        value += f * fresh(&parts[m * M::n_head_kv].acc[h][i]);
    }
    out->kqv_out[(kv_head * kGroup<C> + h) * M::head_dim + i] = value / total;
}

// The first half of a gated attention (qwen35's), by every block: attention_part's, with one
// thread per dimension of a head where attention_part has one per dimension of each query head
// of the group. Each query head's Q is the first half of its 2 x head_dim values in QG, and RoPE
// turns its first n_rot dimensions only.
template <MegakernelConfig C>
__device__ void gated_attention_part(unsigned kv_head, unsigned member,
                                     const typename C::Model::LayerTrace* in, const float* q_norm,
                                     const float* k_norm, typename C::Kv::Bits* k_cache,
                                     typename C::Kv::Bits* v_cache, const float* rope,
                                     unsigned pos, AttnPartial<C>* mine, float* scratch) {
    using Kv = typename C::Kv;
    using M  = typename C::Model;
    constexpr unsigned kWarpsPerBlock = Grid<C>::warps_per_block;
    constexpr unsigned kRotHalf       = M::n_rot / 2; // element t turns with t + kRotHalf
    static_assert(Grid<C>::threads == M::head_dim,
                  "a gated attention gives each dimension of a head one thread of the block");
    static_assert(M::n_rot % 2 == 0 && M::n_rot <= M::head_dim,
                  "RoPE turns pairs of a head's first n_rot dimensions");
    __shared__ BlockArray<C, buf::AttnQ<C>, float[kGroup<C>][M::head_dim]>        q;
    __shared__ BlockArray<C, buf::AttnK<C>, float[M::head_dim]>                   k;
    __shared__ BlockArray<C, buf::AttnV<C>, float[M::head_dim]>                   v;
    __shared__ BlockArray<C, buf::WarpMax<C>, float[kWarpsPerBlock][kGroup<C>]> warp_max;
    __shared__ BlockArray<C, buf::WarpSum<C>, float[kWarpsPerBlock][kGroup<C>]> warp_sum_;
    __shared__ BlockArray<C, buf::WarpAcc<C>, float[kWarpsPerBlock][kGroup<C>][M::head_dim]>
                   warp_acc;
    const unsigned t    = threadIdx.x;
    const unsigned slot = kv_head * M::head_dim;
    const float    n    = static_cast<float>(M::head_dim);

    // q_norm of the group's query heads and k_norm, then RoPE.
    float squares[kGroup<C> + 1];
    for (unsigned h = 0; h < kGroup<C>; ++h) {
        q[h][t]    = fresh(in->Qcur_full + (kv_head * kGroup<C> + h) * 2 * M::head_dim + t);
        squares[h] = q[h][t] * q[h][t];
    }
    k[t]               = fresh(in->Kcur + slot + t);
    v[t]               = fresh(in->Vcur + slot + t);
    squares[kGroup<C>] = k[t] * k[t];
    float scale[kGroup<C> + 1];
    for (unsigned h = 0; h <= kGroup<C>; ++h) {
        scale[h] = 1.0f / sqrtf(block_sum<C>(squares[h], scratch) / n + M::norm_eps);
    }
    for (unsigned h = 0; h < kGroup<C>; ++h) {
        q[h][t] = q[h][t] * scale[h] * q_norm[t];
    }
    k[t] = k[t] * scale[kGroup<C>] * k_norm[t];
    __syncthreads();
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
    __syncthreads();

    // Later steps read this position from the cache, so this step uses the same rounded
    // values. One block per KV head writes the cache: one writer per slot.
    const typename Kv::Bits k_bits = Kv::store(k[t]);
    const typename Kv::Bits v_bits = Kv::store(v[t]);
    if (member == 0) {
        k_cache[std::size_t{pos} * kKvPerPos<C> + slot + t] = k_bits;
        v_cache[std::size_t{pos} * kKvPerPos<C> + slot + t] = v_bits;
    }
    k[t] = Kv::load(k_bits);
    v[t] = Kv::load(v_bits);
    __syncthreads();

    // attention_part's online softmax over this warp's positions, for each query head.
    const unsigned warp   = t / warp_size;
    const unsigned dim    = (t % warp_size) * kLaneDims<C>; // this lane's first dimension
    const float    scaled = 1.0f / sqrtf(n);
    float          max[kGroup<C>];
    float          sum[kGroup<C>]               = {};
    float          acc[kGroup<C>][kLaneDims<C>] = {};
    for (unsigned h = 0; h < kGroup<C>; ++h) {
        max[h] = -INFINITY;
    }
    for (unsigned j = member * kWarpsPerBlock + warp; j <= pos; j += kMembers<C> * kWarpsPerBlock) {
        float kj[kLaneDims<C>];
        float vj[kLaneDims<C>];
        for (unsigned d = 0; d < kLaneDims<C>; ++d) {
            const std::size_t at = std::size_t{j} * kKvPerPos<C> + slot + dim + d;
            kj[d]                = j < pos ? Kv::load(k_cache[at]) : k[dim + d];
            vj[d]                = j < pos ? Kv::load(v_cache[at]) : v[dim + d];
        }
        for (unsigned h = 0; h < kGroup<C>; ++h) {
            float dot = 0;
            for (unsigned d = 0; d < kLaneDims<C>; ++d) {
                dot += kj[d] * q[h][dim + d];
            }
            const float score  = warp_sum(dot) * scaled;
            float       weight = 1.0f;
            if (score > max[h]) {
                const float shrink = expf(max[h] - score);
                max[h]             = score;
                sum[h] *= shrink;
                for (unsigned d = 0; d < kLaneDims<C>; ++d) {
                    acc[h][d] *= shrink;
                }
            } else {
                weight = expf(score - max[h]);
            }
            sum[h] += weight;
            for (unsigned d = 0; d < kLaneDims<C>; ++d) {
                acc[h][d] += weight * vj[d];
            }
        }
    }
    for (unsigned h = 0; h < kGroup<C>; ++h) {
        for (unsigned d = 0; d < kLaneDims<C>; ++d) {
            warp_acc[warp][h][dim + d] = acc[h][d];
        }
        if (t % warp_size == 0) {
            warp_max[warp][h]  = max[h];
            warp_sum_[warp][h] = sum[h];
        }
    }
    __syncthreads();

    // Merge the block's warps: thread t is dimension t of each query head of the group.
    for (unsigned h = 0; h < kGroup<C>; ++h) {
        float block_max_ = warp_max[0][h];
        for (unsigned w = 1; w < kWarpsPerBlock; ++w) {
            block_max_ = fmaxf(block_max_, warp_max[w][h]);
        }
        float total = 0;
        float value = 0;
        for (unsigned w = 0; w < kWarpsPerBlock; ++w) {
            const float f = rescale(warp_max[w][h], block_max_);
            total += f * warp_sum_[w][h];
            value += f * warp_acc[w][h][t];
        }
        mine->acc[h][t] = value;
        if (t == 0) {
            mine->max[h] = block_max_;
            mine->sum[h] = total;
        }
    }
}

// The second half, by one block per KV head: attention_merge's, a thread per dimension of a
// head, and each output times the sigmoid of its gate, the second half of its head in QG.
template <MegakernelConfig C>
__device__ void gated_attention_merge(unsigned kv_head, unsigned pos, const AttnPartial<C>* parts,
                                      const typename C::Model::LayerTrace* in,
                                      typename C::Model::LayerTrace*       out) {
    using M = typename C::Model;
    __shared__ BlockArray<C, buf::MergeMax<C>, float[kGroup<C>][kMembers<C>]> max;
    __shared__ BlockArray<C, buf::MergeSum<C>, float[kGroup<C>][kMembers<C>]> sum;
    const unsigned t = threadIdx.x;
    // Members past this one saw no position yet.
    const unsigned members = min(kMembers<C>, pos / Grid<C>::warps_per_block + 1);
    constexpr unsigned kRounds =
        (kGroup<C> * kMembers<C> + Grid<C>::threads - 1) / Grid<C>::threads;
    for (unsigned r = 0; r < kRounds; ++r) {
        const unsigned i = r * Grid<C>::threads + t;
        if (i < kGroup<C> * members) {
            const AttnPartial<C>& part        = parts[(i / kGroup<C>) * M::n_head_kv];
            max[i % kGroup<C>][i / kGroup<C>] = fresh(&part.max[i % kGroup<C>]);
            sum[i % kGroup<C>][i / kGroup<C>] = fresh(&part.sum[i % kGroup<C>]);
        }
    }
    __syncthreads();
    for (unsigned h = 0; h < kGroup<C>; ++h) {
        float largest = max[h][0];
        for (unsigned m = 1; m < members; ++m) {
            largest = fmaxf(largest, max[h][m]);
        }
        float total = 0;
        float value = 0;
        for (unsigned m = 0; m < members; ++m) {
            const float f = rescale(max[h][m], largest);
            total += f * sum[h][m];
            value += f * fresh(&parts[m * M::n_head_kv].acc[h][t]);
        }
        const unsigned head = kv_head * kGroup<C> + h;
        const float    o    = value / total;
        const float    gate = fresh(in->Qcur_full + head * 2 * M::head_dim + M::head_dim + t);
        out->kqv_pregate[head * M::head_dim + t] = o;
        out->kqv_out[head * M::head_dim + t]     = o * sigmoid(gate);
    }
}
} // namespace
} // namespace mk

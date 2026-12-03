#include "megakernel/megakernel.hpp"

#include "base/cuda_try.hpp"
#include "base/numeric.hpp"
#include "megakernel/delta_net.hpp"
#include "megakernel/effects.hpp"
#include "megakernel/phases.hpp"
#include "megakernel/schedule.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>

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

// What a step waits for, from the phases' declarations: its barriers. And the dynamic shared
// memory it takes: none when its Block buffers fit the static limit.
template <MegakernelConfig C>
constexpr unsigned kBarriers = fusion::barriers(StepOps<C>{});
template <MegakernelConfig C>
constexpr std::size_t kDynamicSharedBytes = Grid<C>::dynamic_shared ? Grid<C>::shared_bytes : 0;

// Block buffer B's bytes, and where it starts in dynamic shared memory.
template <MegakernelConfig C, class B>
constexpr std::uint64_t kBufferBytes = B::bytes(shape_of<C>);
template <MegakernelConfig C, class B>
constexpr std::uint64_t kSharedOffset = fusion::shared_offset<B>(StepOps<C>{}, shape_of<C>);

// Block buffer B's array, of type T, at its place in the one array of dynamic shared memory.
template <MegakernelConfig C, class B, class T>
__device__ T& dynamic_array() {
    static_assert(sizeof(T) == kBufferBytes<C, B>,
                  "a shared array is not the bytes its Block buffer declares in phases.hpp");
    static_assert(kSharedOffset<C, B> % alignof(T) == 0,
                  "a Block buffer starts off its values' alignment in dynamic shared memory");
    extern __shared__ float4 dynamic_shared[]; // 16-byte aligned
    return *reinterpret_cast<T*>(reinterpret_cast<unsigned char*>(dynamic_shared) +
                                 kSharedOffset<C, B>);
}
// How a function declares Block buffer B's array T: `__shared__ BlockArray<C, B, T> name;`.
// Within the static limit it is T, a plain __shared__ array, the code qwen3 gets; past it, an
// empty object that indexes and decays as T does, into B's place in dynamic shared memory, and
// that nothing reads, so it keeps no byte. Not a function that returns a reference: indexing
// through one changes qwen3's SASS.
template <MegakernelConfig C, class B, class T>
struct DynamicArray {
    __device__ auto& operator[](unsigned i) const { return dynamic_array<C, B, T>()[i]; }
    __device__ operator std::remove_extent_t<T>*() const { return dynamic_array<C, B, T>(); }
};
template <MegakernelConfig C, class B, class T>
using BlockArray = std::conditional_t<Grid<C>::dynamic_shared, DynamicArray<C, B, T>, T>;

// Where each tensor starts, as constants in the kernel. A matrix is its typed handle, so the
// kernel reads its format and shape from the type. A layer's are its architecture's
// LayerOffsets, every tensor any kind of its layers has, and its matrices are its kind's handle
// types (Step's B) around them, so one table of values serves every kind.
template <MegakernelConfig C>
struct Offsets {
    typename C::Model::LayerOffsets layer[C::Model::n_layer];
    typename C::Model::Embd         token_embd;
    std::uint64_t                   output_norm;
    typename C::Model::Output       output;
};
template <MegakernelConfig C>
constexpr Offsets<C> make_offsets() {
    using M = typename C::Model;
    Offsets<C> o{};
    for (std::size_t l = 0; l < M::n_layer; ++l) {
        o.layer[l] = M::offsets_of(M::layers[l]);
    }
    o.token_embd  = {M::token_embd.offset};
    o.output_norm = M::output_norm.offset;
    o.output      = {M::output.offset};
    return o;
}
// At namespace scope: a kernel may copy this, but may not call make_offsets itself.
template <MegakernelConfig C>
constexpr Offsets<C> kOffsets = make_offsets<C>();

__device__ const float* f32_at(const std::byte* base, std::uint64_t offset) {
    return reinterpret_cast<const float*>(base + offset);
}

// Reads a value that another block wrote during this launch. A plain load may be served
// from this SM's L1 cache, which does not see other SMs' writes.
__device__ float fresh(const float* p) {
    const volatile float* v = p;
    return *v;
}

// The sum of v over the block's threads. Every thread gets the result. scratch is shared
// memory for one value per warp.
template <MegakernelConfig C>
__device__ float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    if (threadIdx.x % warp_size == 0) {
        scratch[threadIdx.x / warp_size] = v;
    }
    __syncthreads();
    float total = 0;
    for (unsigned w = 0; w < Grid<C>::warps_per_block; ++w) {
        total += scratch[w];
    }
    __syncthreads(); // scratch is free again
    return total;
}

// Waits until every block of the grid has finished the phase that ends here. target is
// what sync->arrived reaches then.
template <MegakernelConfig C>
__device__ void barrier(MegaSync<C>* sync, unsigned target) {
    __threadfence(); // this thread's writes are visible to the whole device
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&sync->arrived, 1u);
        const volatile unsigned* arrived = &sync->arrived;
        const volatile unsigned* failed  = &sync->failed;
        unsigned                 spins   = 0;
        // The difference as a signed number, so the count may wrap around.
        while (static_cast<int>(*arrived - target) < 0) {
            if (++spins > C::barrier_spin_limit || *failed != 0) {
                atomicExch(&sync->failed, 1u);
                break;
            }
        }
    }
    __syncthreads();
}

// Copies n values that other blocks wrote into the block's shared memory.
template <MegakernelConfig C>
__device__ void load(const float* x, unsigned n, float* xs) {
    for (unsigned i = threadIdx.x; i < n; i += Grid<C>::threads) {
        xs[i] = fresh(x + i);
    }
    __syncthreads();
}

// The same, through RMSNorm: xs = x / sqrt(mean(x^2) + eps) * weight.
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

template <MegakernelConfig C>
__device__ Rows my_rows(unsigned rows) {
    return rows_of(blockIdx.x * Grid<C>::warps_per_block + threadIdx.x / warp_size, rows,
                   Grid<C>::warps);
}

// The row kernel for matrix Mat on the build's GPU: its format's, or one tuned for the pair.
template <MegakernelConfig C, MatrixHandle Mat>
using RowKernel = RowKernelOf<typename Mat::Format, typename C::Gpu>;

// store(row, W[row] . xs) for each of this warp's rows of matrix w, read in its format.
template <MegakernelConfig C, MatrixHandle Mat, class Store>
__device__ void for_rows(Mat w, const std::byte* base, const float* xs, Store store) {
    const auto* const row0 = w.row(base, 0);
    const Rows        mine = my_rows<C>(Mat::rows);
    for (unsigned r = mine.begin; r < mine.end; ++r) {
        const float y =
            RowKernel<C, Mat>::template dot<Mat::cols>(row0 + std::size_t{r} * Mat::row_blocks, xs);
        if (threadIdx.x % warp_size == 0) {
            store(r, y);
        }
    }
}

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

// The layer's slot of each State buffer its kind B declares: a KV cache,
template <MegakernelConfig C, class B>
struct LayerState {
    typename C::Kv::Bits* k_cache;
    typename C::Kv::Bits* v_cache;
};
// or, for a kind that keeps a state of a fixed size, a gated delta net's recurrent state.
template <MegakernelConfig C, class B>
    requires(kKeepsFixedState<C, B>)
struct LayerState<C, B> {
    float* conv; // ConvState
    float* ssm;  // SsmState
};

// The decoder's recurrent states, for a model that keeps them, which launch sets before each
// step. Not parameters of the kernel: a model without them keeps its kernel's signature and
// code, which a parameter of its own would change.
struct RecurrentState {
    float* conv; // every slot of ConvState
    float* ssm;  // every slot of SsmState
};
template <MegakernelConfig C>
__device__ RecurrentState recurrent_state_of;

// Layer l of run R's slot of each recurrent state. A function of R, so that a model without a
// recurrent state never names one.
template <MegakernelConfig C, class R>
__device__ LayerState<C, typename R::kind> recurrent_state(unsigned l) {
    using Conv               = buf::ConvState<C>;
    using Ssm                = buf::SsmState<C>;
    const RecurrentState all = recurrent_state_of<C>;
    return {all.conv + (l - R::first + first_slot<C, Conv, R>) * (Conv::bytes / sizeof(float)),
            all.ssm + (l - R::first + first_slot<C, Ssm, R>) * (Ssm::bytes / sizeof(float))};
}

// What a phase of one layer of kind B works on.
template <MegakernelConfig C, class B>
struct Step {
    const std::byte*                       base;
    const typename C::Model::LayerOffsets* w;   // where the layer's tensors start
    const typename C::Model::LayerTrace*   in;  // what the phases read
    typename C::Model::LayerTrace*         out; // what they write: the same trace in a normal step
    const float*                           x;   // the residual stream entering the layer
    LayerState<C, B>                       state;
    const float*                           rope; // this position's row of the table
    unsigned                               pos;
    AttnPartial<C>*                        partials; // one per block
    float* xs;      // shared memory: the vector of the phase's matrix products
    float* scratch; // shared memory: one value per warp
};

// What each phase of phases.hpp does, for the calling thread.
template <MegakernelConfig C, class B>
__device__ void run(QkvPhase, const Step<C, B>& s) {
    using M       = typename C::Model;
    auto* const a = s.out;
    load_normed<C>(s.x, f32_at(s.base, s.w->attn_norm), M::n_embd, s.xs, s.scratch);
    for_rows<C>(typename B::Q{s.w->q}, s.base, s.xs, [a](unsigned r, float y) { a->Qcur[r] = y; });
    for_rows<C>(typename B::K{s.w->k}, s.base, s.xs, [a](unsigned r, float y) { a->Kcur[r] = y; });
    for_rows<C>(typename B::V{s.w->v}, s.base, s.xs, [a](unsigned r, float y) { a->Vcur[r] = y; });
}

template <MegakernelConfig C, class B>
__device__ void run(AttentionPartPhase, const Step<C, B>& s) {
    constexpr unsigned kKvHeads = C::Model::n_head_kv;
    if (blockIdx.x / kKvHeads < kMembers<C>) {
        attention_part<C>(blockIdx.x % kKvHeads, blockIdx.x / kKvHeads, s.in,
                          f32_at(s.base, s.w->q_norm), f32_at(s.base, s.w->k_norm),
                          s.state.k_cache, s.state.v_cache, s.rope, s.pos,
                          s.partials + blockIdx.x, s.scratch);
    }
}

template <MegakernelConfig C, class B>
__device__ void run(AttentionMergePhase, const Step<C, B>& s) {
    if (blockIdx.x < C::Model::n_head_kv) {
        attention_merge<C>(blockIdx.x, s.pos, s.partials + blockIdx.x, s.out);
    }
}

template <MegakernelConfig C, class B>
__device__ void run(OutputPhase, const Step<C, B>& s) {
    auto* const        a = s.out;
    const float* const x = s.x;
    load<C>(s.in->kqv_out, kQ<C>, s.xs);
    for_rows<C>(typename B::O{s.w->o}, s.base, s.xs,
                [a, x](unsigned r, float y) { a->ffn_inp[r] = y + fresh(x + r); });
}

template <MegakernelConfig C, class B>
__device__ void run(FfnPhase, const Step<C, B>& s) {
    using M                  = typename C::Model;
    constexpr unsigned kEmbd = M::n_embd;
    load_normed<C>(s.in->ffn_inp, f32_at(s.base, s.w->ffn_norm), kEmbd, s.xs, s.scratch);
    const auto* const gate = typename B::Gate{s.w->gate}.row(s.base, 0);
    const auto* const up   = typename B::Up{s.w->up}.row(s.base, 0);
    const Rows        mine = my_rows<C>(M::n_ff);
    for (unsigned r = mine.begin; r < mine.end; ++r) {
        const float g = RowKernel<C, typename B::Gate>::template dot<kEmbd>(
            gate + std::size_t{r} * B::Gate::row_blocks, s.xs);
        const float u =
            RowKernel<C, typename B::Up>::template dot<kEmbd>(up + std::size_t{r} * B::Up::row_blocks,
                                                              s.xs);
        if (threadIdx.x % warp_size == 0) {
            s.out->ffn_swiglu[r] = g / (1.0f + expf(-g)) * u;
        }
    }
}

template <MegakernelConfig C, class B>
__device__ void run(DownPhase, const Step<C, B>& s) {
    using M             = typename C::Model;
    auto* const       a = s.out;
    const auto* const i = s.in;
    load<C>(i->ffn_swiglu, M::n_ff, s.xs);
    for_rows<C>(typename B::Down{s.w->down}, s.base, s.xs,
                [a, i](unsigned r, float y) { a->l_out[r] = y + fresh(i->ffn_inp + r); });
}

// qwen35's gated attention.
template <MegakernelConfig C, class B>
__device__ void run(GatedQkvPhase, const Step<C, B>& s) {
    using M       = typename C::Model;
    auto* const a = s.out;
    load_normed<C>(s.x, f32_at(s.base, s.w->attn_norm), M::n_embd, s.xs, s.scratch);
    for_rows<C>(typename B::Q{s.w->q}, s.base, s.xs,
                [a](unsigned r, float y) { a->Qcur_full[r] = y; });
    for_rows<C>(typename B::K{s.w->k}, s.base, s.xs, [a](unsigned r, float y) { a->Kcur[r] = y; });
    for_rows<C>(typename B::V{s.w->v}, s.base, s.xs, [a](unsigned r, float y) { a->Vcur[r] = y; });
}

template <MegakernelConfig C, class B>
__device__ void run(GatedAttentionPartPhase, const Step<C, B>& s) {
    constexpr unsigned kKvHeads = C::Model::n_head_kv;
    if (blockIdx.x / kKvHeads < kMembers<C>) {
        gated_attention_part<C>(blockIdx.x % kKvHeads, blockIdx.x / kKvHeads, s.in,
                                f32_at(s.base, s.w->q_norm), f32_at(s.base, s.w->k_norm),
                                s.state.k_cache, s.state.v_cache, s.rope, s.pos,
                                s.partials + blockIdx.x, s.scratch);
    }
}

template <MegakernelConfig C, class B>
__device__ void run(GatedAttentionMergePhase, const Step<C, B>& s) {
    if (blockIdx.x < C::Model::n_head_kv) {
        gated_attention_merge<C>(blockIdx.x, s.pos, s.partials + blockIdx.x, s.in, s.out);
    }
}

// qwen35's gated delta net. Its projections, and the convolution of each channel the warp
// computes, with the channel's kept inputs: zeros at position 0, where a sequence starts.
template <MegakernelConfig C, class B>
__device__ void run(DeltaInPhase, const Step<C, B>& s) {
    using M                  = typename C::Model;
    constexpr unsigned kTaps = M::conv_kernel;
    auto* const        a     = s.out;
    float* const       kept  = s.state.conv;
    const float* const taps  = f32_at(s.base, s.w->ssm_conv1d);
    const bool         start = s.pos == 0;
    load_normed<C>(s.x, f32_at(s.base, s.w->attn_norm), M::n_embd, s.xs, s.scratch);
    for_rows<C>(typename B::Qkv{s.w->attn_qkv}, s.base, s.xs,
                [a, kept, taps, start](unsigned c, float y) {
                    float* const channel = kept + std::size_t{c} * (kTaps - 1);
                    if (start) {
                        for (unsigned i = 0; i + 1 < kTaps; ++i) {
                            channel[i] = 0;
                        }
                    }
                    a->qkv_mixed[c] = y;
                    a->conv_out[c] =
                        silu(conv_step<kTaps>(channel, taps + std::size_t{c} * kTaps, y));
                });
    for_rows<C>(typename B::Z{s.w->attn_gate}, s.base, s.xs,
                [a](unsigned r, float y) { a->z[r] = y; });
    for_rows<C>(typename B::Beta{s.w->ssm_beta}, s.base, s.xs,
                [a](unsigned r, float y) { a->beta_sigmoid[r] = sigmoid(y); });
    const float* const dt_bias = f32_at(s.base, s.w->ssm_dt_bias);
    const float* const ssm_a   = f32_at(s.base, s.w->ssm_a);
    for_rows<C>(typename B::Alpha{s.w->ssm_alpha}, s.base, s.xs,
                [a, dt_bias, ssm_a](unsigned r, float y) {
                    a->g[r] = softplus(y + dt_bias[r]) * ssm_a[r];
                });
}

// The delta rule. Row r of the stacked states is row r % delta_dim of value head
// r / delta_dim, whose q and k are key head (r / delta_dim) % n_k_heads's, and its v is v[r].
// A lane holds delta_dim / warp_size values of the row, of q and of k, a warp_size apart.
template <MegakernelConfig C, class B>
__device__ void run(DeltaRulePhase, const Step<C, B>& s) {
    using M                     = typename C::Model;
    constexpr unsigned kDim     = M::delta_dim;
    constexpr unsigned kPerLane = kDim / warp_size;
    static_assert(kDim % warp_size == 0,
                  "ssm.state_size is not a multiple of the warp size: each lane of a warp holds "
                  "state_size / warp size of a row of the state");
    const auto         sum   = [](float x) { return warp_sum(x); };
    const unsigned     lane  = threadIdx.x % warp_size;
    const float* const conv  = s.in->conv_out;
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
        float* const row = s.state.ssm + std::size_t{r} * kDim;
        float        state[kPerLane];
        for (unsigned i = 0; i < kPerLane; ++i) {
            state[i] = s.pos == 0 ? 0.0f : row[lane + i * warp_size]; // a sequence starts at 0
        }
        const float o = delta_row(state, k, q, fresh(conv + 2 * kKeyDim<C> + r),
                                  fresh(s.in->beta_sigmoid + head), expf(fresh(s.in->g + head)),
                                  scale, sum);
        for (unsigned i = 0; i < kPerLane; ++i) {
            row[lane + i * warp_size] = state[i];
        }
        if (lane == 0) {
            s.out->delta_out[r] = o;
        }
    }
}

// The gated RMSNorm of each value head, by every block as it loads the delta rule's output for
// ssm_out, a warp per head; block 0 keeps it. Then ssm_out, added to the residual stream.
template <MegakernelConfig C, class B>
__device__ void run(DeltaOutPhase, const Step<C, B>& s) {
    using M                     = typename C::Model;
    constexpr unsigned kDim     = M::delta_dim;
    constexpr unsigned kPerLane = kDim / warp_size;
    const auto         sum      = [](float x) { return warp_sum(x); };
    const unsigned     lane     = threadIdx.x % warp_size;
    const float* const norm     = f32_at(s.base, s.w->ssm_norm);
    for (unsigned h = threadIdx.x / warp_size; h < M::n_v_heads; h += Grid<C>::warps_per_block) {
        float x[kPerLane];
        float w[kPerLane];
        float z[kPerLane];
        for (unsigned i = 0; i < kPerLane; ++i) {
            const unsigned d = lane + i * warp_size;
            x[i]             = fresh(s.in->delta_out + h * kDim + d);
            w[i]             = norm[d];
            z[i]             = fresh(s.in->z + h * kDim + d);
        }
        gated_rms_norm(x, w, z, kDim, M::norm_eps, sum);
        for (unsigned i = 0; i < kPerLane; ++i) {
            s.xs[h * kDim + lane + i * warp_size] = x[i];
        }
    }
    __syncthreads();
    auto* const a = s.out;
    if (blockIdx.x == 0) {
        for (unsigned i = threadIdx.x; i < kValueDim<C>; i += Grid<C>::threads) {
            a->gated_norm[i] = s.xs[i];
        }
    }
    const float* const x = s.x;
    for_rows<C>(typename B::SsmOut{s.w->ssm_out}, s.base, s.xs, [a, x](unsigned r, float y) {
        a->attn_out[r] = y;
        a->ffn_inp[r]  = y + fresh(x + r);
    });
}

// A phase of a layer of kind B: its effects say what it touches, and run does it.
template <class P, class C, class B>
concept Phase = requires(const Step<C, B>& s) {
    typename P::template effects<C>;
    { run(P{}, s) } -> std::same_as<void>;
};

// What a matrix of a kind of layer must satisfy, one fact per assertion; the instantiation names
// the matrix by its format and shape. Its format reads whole steps of a row, and each row starts
// on that format's alignment: a matrix starts on general.alignment and its rows are whole steps
// apart.
template <MatrixHandle Mat>
struct MatrixProven {
    static_assert(whole_steps(Mat::cols, Mat::Format::step),
                  "a matrix of a kind of layer: its format's row-kernel step does not divide its "
                  "width");
    static_assert(rows_aligned<Mat>(model::alignment),
                  "general.alignment or a row's bytes is not a multiple of the alignment a "
                  "matrix's format reads its rows at");
    static constexpr bool ok = true;
};
template <class... Ms>
constexpr bool every_matrix_proven(std::type_identity<std::tuple<Ms...>>) {
    return (MatrixProven<Ms>::ok && ...);
}

// What a kind of layer must satisfy, proven once for each kind of the build's model, one fact
// per assertion. Of its layer, the generator finds the cut of the kind's Phases, and no shorter
// one exists. Then each of its Matrices.
template <MegakernelConfig C, class B>
struct KindProven {
    using Ops = LayerOps<C, B>;
    static_assert(fusion::greedy_cut<Ops>() == fusion::Flat<Ops>::values.written,
                  "the generator cuts a kind's ops, in their order, into other phases than its "
                  "Phases");
    static_assert(fusion::min_phases<Ops>() == B::Phases::count,
                  "a kind's Phases has more phases than its ops need");
    static_assert(every_matrix_proven(std::type_identity<typename B::Matrices>{}));
    static constexpr bool ok = true;
};
template <MegakernelConfig C, class... Rs>
constexpr bool every_kind_proven(LayerRuns<Rs...>) {
    return (KindProven<C, typename Rs::kind>::ok && ...);
}

// The step, proven from its declarations for the build's model and grid: no phase has a hazard
// between blocks, every buffer is written before it is read (the embedding enters the first
// layer, the last layer's l_out enters the logits), and no two buffer types share an id; each
// kind's layer once. Then each kind's own facts.
static_assert(fusion::Valid<fusion::Once<StepOps<BuildConfig>>>::ok);
static_assert(fusion::DistinctIds<fusion::Once<StepOps<BuildConfig>>>::ok);
static_assert(every_kind_proven<BuildConfig>(BuildModel::Runs{}));
// H6 on the build's grid: my_rows gives every row of what a phase splits by rows one warp.
static_assert(rows_partitioned<fusion::Once<StepOps<BuildConfig>>>(Grid<BuildConfig>::warps),
              "rows_of gives a row that a phase splits by rows no warp, or more than one");

// Runs the phases of one layer, with a barrier after each.
template <MegakernelConfig C, class B, class... Ps>
    requires(Phase<Ps, C, B> && ...)
__device__ void run_layer(const Step<C, B>& s, MegaSync<C>* sync, unsigned& arrived,
                          PhaseList<Ps...>) {
    ((run(Ps{}, s), barrier<C>(sync, arrived += Grid<C>::blocks)), ...);
}

// How many kinds of layer runs Rs hold, and model M.
template <class... Rs>
constexpr std::size_t kinds_of(LayerRuns<Rs...>) {
    return std::tuple_size_v<typename fusion::Unique<std::tuple<>, typename Rs::kind...>::type>;
}
template <ModelMatrices M>
constexpr std::size_t kKinds = kinds_of(typename M::Runs{});
// A kind's layer out of line: one copy of its code, called for each layer of the kind, where
// inline would copy it into every run. Only for a model of more than one kind, whose kernel
// it shrinks: ptxas, for a 512-wide model of 3 kinds in 4 runs, gives 8,976 SASS instructions
// and 86 registers out of line against 15,160 and 110 inline, with no stack and no spill. The
// Step goes by value: by reference it costs a 96-byte stack frame.
template <MegakernelConfig C, class B>
__device__ __noinline__ unsigned run_layer_out_of_line(const Step<C, B> s, MegaSync<C>* sync,
                                                       unsigned arrived) {
    run_layer(s, sync, arrived, typename B::Phases{});
    return arrived;
}

// One decode step. out is the trace the phases write, in the trace they read: the same one
// in a normal step. The launch bounds make the compiler fit the grid's blocks on one SM.
template <MegakernelConfig C>
__global__ void __launch_bounds__(Grid<C>::threads, Grid<C>::blocks_per_sm)
megakernel(Weights weights, Trace<typename C::Model>* out, const Trace<typename C::Model>* in,
           typename C::Kv::Bits* k_cache, typename C::Kv::Bits* v_cache, const float* rope,
           AttnPartial<C>* partials, MegaSync<C>* sync, unsigned token, unsigned pos,
           unsigned epoch) {
    using M = typename C::Model;
    // What this grid and the output matrix's format must satisfy to run this model, one fact
    // per assertion; each kind's matrices are KindProven's.
    static_assert(whole_steps(M::Output::cols, M::Output::Format::step),
                  "the output matrix: its format's row-kernel step does not divide its width");
    // Grid<C> proves that every KV head has a block, that a block may opt in to its shared
    // memory, that its blocks fit an SM and that rows_of's products fit 32 bits, for any
    // blocks per SM in its range, and its threads are what attention states it needs.
    static_assert(M::head_dim % warp_size == 0,
                  "head_dim is not a multiple of the warp size: attention gives each lane of a "
                  "warp head_dim / warp size of a head's dimensions");
    // That rows_of gives every row one warp is rows_partitioned's, over every phase's effects.
    static_assert(rows_aligned<typename M::Output>(model::alignment),
                  "general.alignment or a row's bytes is not a multiple of the alignment a "
                  "matrix's format reads its rows at");
    // What the GPU must hold.
    // shortcut: counts the weights and the State buffers (KV caches, recurrent states) only,
    // not the traces, the RoPE table or what the driver and other processes hold; count them
    // when a build comes within 1 GB.
    static_assert(fits_device<C>(weights_size, 0),
                  "the weights and the state of a fixed size do not fit in the GPU's device "
                  "memory");
    static_assert(fits_device<C>(weights_size, C::n_ctx),
                  "the weights, the state of a fixed size and a KV cache of n_ctx positions do "
                  "not fit in the GPU's device memory: lower n_ctx");
    static_assert(within_context_length(C::n_ctx, M::context_length),
                  "n_ctx is more positions than the model's context_length: lower n_ctx");
    constexpr unsigned kBlocks        = Grid<C>::blocks;
    constexpr unsigned kThreads       = Grid<C>::threads;
    constexpr unsigned kWarpsPerBlock = Grid<C>::warps_per_block;
    // static: without it every thread rebuilds the table on its stack.
    static constexpr Offsets<C> offsets = kOffsets<C>;
    __shared__ BlockArray<C, buf::Xs<C>, float[kWidest<C>]>       xs;
    __shared__ BlockArray<C, buf::Scratch, float[kWarpsPerBlock]> scratch;
    const std::byte* const base    = weights.base;
    unsigned               arrived = epoch; // what sync->arrived reaches at the next barrier

    // The embedding row, by one block.
    if (blockIdx.x == 0) {
        const auto* const row = offsets.token_embd.row(base, token);
        for (unsigned i = threadIdx.x; i < M::n_embd; i += kThreads) {
            out->embd[i] = M::Embd::Format::weight(row, i);
        }
    }
    barrier<C>(sync, arrived += kBlocks);

    const float* x = in->embd; // the residual stream
    for_each_layer(typename M::Runs{}, [&]<class R>(std::type_identity<R>, unsigned l) {
        using B = typename R::kind;
        // The layer's slot of each State buffer its kind declares: l itself when every kind
        // declares the buffer.
        const LayerState<C, B> state = [&]() -> LayerState<C, B> {
            if constexpr (kKeepsFixedState<C, B>) {
                return recurrent_state<C, R>(l);
            } else {
                const std::size_t slot  = l - R::first + first_slot<C, buf::KvCache<C>, R>;
                const std::size_t cache = slot * C::n_ctx * kKvPerPos<C>;
                return {k_cache + cache, v_cache + cache};
            }
        }();
        const Step<C, B> s{base, &offsets.layer[l], &in->layers[l], &out->layers[l], x,
                           state, rope, pos, partials, xs, scratch};
        if constexpr (kKinds<M> == 1) {
            run_layer(s, sync, arrived, typename B::Phases{});
        } else {
            arrived = run_layer_out_of_line(s, sync, arrived);
        }
        x = in->layers[l].l_out;
    });

    // The logits of the normed stream, and each block's best one. A later row wins only if
    // it is strictly larger, so the first maximum wins, as in llama.cpp's greedy sampler.
    load_normed<C>(x, f32_at(base, offsets.output_norm), M::n_embd, xs, scratch);
    {
        __shared__ BlockArray<C, buf::WarpLogit, float[kWarpsPerBlock]>    warp_logit;
        __shared__ BlockArray<C, buf::WarpToken, unsigned[kWarpsPerBlock]> warp_token;
        const auto* const w    = offsets.output.row(base, 0);
        const Rows        mine = my_rows<C>(M::n_vocab);
        float             best = -INFINITY;
        unsigned          at   = mine.begin;
        for (unsigned r = mine.begin; r < mine.end; ++r) {
            const float y = RowKernel<C, typename M::Output>::template dot<M::n_embd>(
                w + std::size_t{r} * M::Output::row_blocks, xs);
            if (threadIdx.x % warp_size == 0) {
                out->result_output[r] = y;
                if (y > best) {
                    best = y;
                    at   = r;
                }
            }
        }
        if (threadIdx.x % warp_size == 0) {
            warp_logit[threadIdx.x / warp_size] = best;
            warp_token[threadIdx.x / warp_size] = at;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            // Warps hold rising rows, so the first strictly larger one is the first maximum.
            unsigned first = 0;
            for (unsigned warp = 1; warp < kWarpsPerBlock; ++warp) {
                if (warp_logit[warp] > warp_logit[first]) {
                    first = warp;
                }
            }
            sync->best_logit[blockIdx.x] = warp_logit[first];
            sync->best_token[blockIdx.x] = warp_token[first];
        }
    }
    barrier<C>(sync, arrived += kBlocks);

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const volatile float*    logit = sync->best_logit;
        const volatile unsigned* tok   = sync->best_token;
        unsigned                 first = 0;
        for (unsigned b = 1; b < kBlocks; ++b) {
            if (logit[b] > logit[first]) {
                first = b;
            }
        }
        sync->token = tok[first];
    }
}

template <class T>
cudaError_t device_new(std::unique_ptr<T, CudaFree>& out, std::size_t count) {
    void*             p = nullptr;
    const cudaError_t e = cudaMalloc(&p, count * sizeof(T));
    out.reset(static_cast<T*>(p));
    return e;
}

template <MegakernelConfig C>
std::variant<Token<typename C::Model>, CudaError>
launch(Megakernel<C>& m, Decoder<C>& d, Token<typename C::Model> token,
       const Trace<typename C::Model>* in) {
    assert(d.n_past < C::n_ctx);
    constexpr std::size_t kDynamic = kDynamicSharedBytes<C>;
    if constexpr (kStateBytesFixed<C> > 0) { // this decoder's: 16 bytes, before the kernel
        const RecurrentState state{d.conv_state.get(), d.ssm_state.get()};
        MK_TRY(cudaMemcpyToSymbol(recurrent_state_of<C>, &state, sizeof state));
    }
    megakernel<C><<<Grid<C>::blocks, Grid<C>::threads, kDynamic>>>(
        d.weights, d.trace.get(), in, d.k_cache.get(), d.v_cache.get(),
        d.rope.get() + std::size_t{d.n_past} * C::Model::n_rot,
        static_cast<AttnPartial<C>*>(m.partials.get()), m.sync.get(), token.id, d.n_past, m.epoch);
    MK_TRY(cudaGetLastError());
    // failed and token, read together. The copy waits for the kernel.
    unsigned result[2];
    MK_TRY(cudaMemcpy(result, &m.sync->failed, sizeof result, cudaMemcpyDeviceToHost));
    if (result[0] != 0) {
        return CudaError{"megakernel", "a barrier gave up waiting for the rest of the grid"};
    }
    m.epoch += kBarriers<C> * Grid<C>::blocks;
    ++d.n_past;
    // A row of the output matrix: inside the vocabulary.
    return *Token<typename C::Model>::checked(result[1]);
}
} // namespace

template <MegakernelConfig C>
std::variant<Megakernel<C>, CudaError>
Megakernel<C>::make(const VerifiedDevice<typename C::Gpu>&) {
    constexpr int kDynamic = static_cast<int>(kDynamicSharedBytes<C>);
    if constexpr (Grid<C>::dynamic_shared) {
        // A block takes more than 48 KB of shared memory only once its kernel opts in.
        MK_TRY(cudaFuncSetAttribute(megakernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kDynamic));
    }
    // A barrier waits for every block, so every block must be running. That holds only if
    // each SM can keep its share of the grid resident.
    int resident = 0;
    MK_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident, megakernel<C>, static_cast<int>(Grid<C>::threads), kDynamic));
    if (resident < static_cast<int>(Grid<C>::blocks_per_sm)) {
        return CudaError{"megakernel", "the GPU cannot keep the whole grid resident"};
    }
    // The shared memory proof sums the Block buffers the phases declare. A __shared__ array
    // none declares would make the proof pass a grid that does not fit.
    cudaFuncAttributes kernel{};
    MK_TRY(cudaFuncGetAttributes(&kernel, megakernel<C>));
    if (!Grid<C>::dynamic_shared && kernel.sharedSizeBytes != Grid<C>::shared_bytes) {
        return CudaError{"megakernel", "its static shared memory is not the sum of the Block "
                                       "buffers its phases declare in phases.hpp"};
    }
    if (Grid<C>::dynamic_shared && kernel.sharedSizeBytes != 0) {
        return CudaError{"megakernel", "it has static shared memory besides the dynamic shared "
                                       "memory that holds the Block buffers its phases declare"};
    }
    Megakernel m;
    MK_TRY(device_new(m.sync, 1));
    MK_TRY(cudaMemset(m.sync.get(), 0, sizeof(MegaSync<C>)));
    void* partials = nullptr;
    MK_TRY(cudaMalloc(&partials, Grid<C>::blocks * sizeof(AttnPartial<C>)));
    m.partials.reset(partials);
    return m;
}

template <MegakernelConfig C>
std::variant<Token<typename C::Model>, CudaError> Megakernel<C>::decode(Decoder<C>& d,
                                                                       Token<Model> token) {
    return launch(*this, d, token, d.trace.get());
}

template <MegakernelConfig C>
std::variant<Token<typename C::Model>, CudaError>
Megakernel<C>::decode_from(Decoder<C>& d, Token<Model> token, const Trace<Model>& from) {
    if (!operands) {
        MK_TRY(device_new(operands, 1));
    }
    MK_TRY(cudaMemcpy(operands.get(), &from, sizeof(Trace<Model>), cudaMemcpyHostToDevice));
    return launch(*this, d, token, operands.get());
}

template struct Megakernel<BuildConfig>;
} // namespace mk

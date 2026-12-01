#include "megakernel/megakernel.hpp"

#include "base/cuda_try.hpp"
#include "base/numeric.hpp"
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

// What a step holds and waits for, from the phases' declarations: a block's static shared
// memory, the State buffers' bytes per position (the KV cache), and the barriers.
template <MegakernelConfig C>
constexpr std::uint64_t kSharedBytes = fusion::shared_bytes(StepOps<C>{}, shape_of<C>);
template <MegakernelConfig C>
constexpr std::uint64_t kStateBytesPerPos = fusion::state_bytes_per_position(StepOps<C>{});
template <MegakernelConfig C>
constexpr unsigned kBarriers = fusion::barriers(StepOps<C>{});

// Where each tensor starts, as constants in the kernel. A matrix is its typed handle, so the
// kernel reads its format and shape from the type. A layer's matrices are its kind's handle
// types (Step's B) around these offsets, so one table of values serves every kind.
struct LayerOffsets {
    std::uint64_t attn_norm, q, k, v, q_norm, k_norm, o, ffn_norm, gate, up, down;
};
template <MegakernelConfig C>
struct Offsets {
    LayerOffsets              layer[C::Model::n_layer];
    typename C::Model::Embd   token_embd;
    std::uint64_t             output_norm;
    typename C::Model::Output output;
};
template <MegakernelConfig C>
constexpr Offsets<C> make_offsets() {
    using M = typename C::Model;
    Offsets<C> o{};
    for (std::size_t l = 0; l < M::n_layer; ++l) {
        const auto& t = M::layers[l];
        o.layer[l]    = {t.attn_norm.offset, t.q.offset,      t.k.offset, t.v.offset,
                         t.q_norm.offset,    t.k_norm.offset, t.o.offset, t.ffn_norm.offset,
                         t.gate.offset,      t.up.offset,     t.down.offset};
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

// store(row, W[row] . xs) for each of this warp's rows of matrix w, read in its format.
template <MegakernelConfig C, MatrixHandle Mat, class Store>
__device__ void for_rows(Mat w, const std::byte* base, const float* xs, Store store) {
    const auto* const row0 = w.row(base, 0);
    const Rows        mine = my_rows<C>(Mat::rows);
    for (unsigned r = mine.begin; r < mine.end; ++r) {
        const float y =
            Mat::Format::template dot<Mat::cols>(row0 + std::size_t{r} * Mat::row_blocks, xs);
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
                               const LayerTrace<typename C::Model>* in, const float* q_norm,
                               const float* k_norm, typename C::Kv::Bits* k_cache,
                               typename C::Kv::Bits* v_cache, const float* rope, unsigned pos,
                               AttnPartial<C>* mine, float* scratch) {
    using Kv = typename C::Kv;
    using M  = typename C::Model;
    constexpr unsigned kWarpsPerBlock = Grid<C>::warps_per_block;
    __shared__ float q[kGroup<C>][M::head_dim];
    __shared__ float k[M::head_dim];
    __shared__ float v[M::head_dim];
    __shared__ float warp_max[kWarpsPerBlock][kGroup<C>];
    __shared__ float warp_sum_[kWarpsPerBlock][kGroup<C>];
    __shared__ float warp_acc[kWarpsPerBlock][kGroup<C>][M::head_dim];
    const unsigned   t    = threadIdx.x;
    const unsigned   slot = kv_head * M::head_dim;
    const float      n    = static_cast<float>(M::head_dim);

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
                                LayerTrace<typename C::Model>* out) {
    using M = typename C::Model;
    __shared__ float max[kGroup<C>][kMembers<C>];
    __shared__ float sum[kGroup<C>][kMembers<C>];
    const unsigned   t = threadIdx.x;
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

// What a phase of one layer of kind B works on.
template <MegakernelConfig C, class B>
struct Step {
    const std::byte*                     base;
    const LayerOffsets*                  w;   // where the layer's tensors start
    const LayerTrace<typename C::Model>* in;  // what the phases read
    LayerTrace<typename C::Model>*       out; // what they write: the same trace in a normal step
    const float*                         x;   // the residual stream entering the layer
    typename C::Kv::Bits*                k_cache; // the layer's cache
    typename C::Kv::Bits*                v_cache;
    const float*                         rope; // this position's row of the table
    unsigned                             pos;
    AttnPartial<C>*                      partials; // one per block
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
                          f32_at(s.base, s.w->q_norm), f32_at(s.base, s.w->k_norm), s.k_cache,
                          s.v_cache, s.rope, s.pos, s.partials + blockIdx.x, s.scratch);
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
        const float g = B::Gate::Format::template dot<kEmbd>(
            gate + std::size_t{r} * B::Gate::row_blocks, s.xs);
        const float u =
            B::Up::Format::template dot<kEmbd>(up + std::size_t{r} * B::Up::row_blocks, s.xs);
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

// A phase of a layer of kind B: its effects say what it touches, and run does it.
template <class P, class C, class B>
concept Phase = requires(const Step<C, B>& s) {
    typename P::template effects<C>;
    { run(P{}, s) } -> std::same_as<void>;
};

// What a kind of layer must satisfy, proven once for each kind of the build's model, one fact
// per assertion. Of its layer, the generator finds LayerPhases' cut, and no shorter one exists.
// Each matrix's format reads whole steps of a row, and each row starts on that format's
// alignment: a matrix starts on general.alignment and its rows are whole steps apart.
template <MegakernelConfig C, class B>
struct KindProven {
    using Ops = LayerOps<C, B>;
    static_assert(fusion::greedy_cut<Ops>() == fusion::Flat<Ops>::values.written,
                  "the generator cuts LayerPhases' ops, in their order, into other phases than "
                  "LayerPhases");
    static_assert(fusion::min_phases<Ops>() == LayerPhases::count,
                  "LayerPhases has more phases than its ops need");
    static_assert(whole_steps(B::Q::cols, B::Q::Format::step),
                  "attn_q.weight: its format's row-kernel step does not divide its width");
    static_assert(whole_steps(B::K::cols, B::K::Format::step),
                  "attn_k.weight: its format's row-kernel step does not divide its width");
    static_assert(whole_steps(B::V::cols, B::V::Format::step),
                  "attn_v.weight: its format's row-kernel step does not divide its width");
    static_assert(whole_steps(B::O::cols, B::O::Format::step),
                  "attn_output.weight: its format's row-kernel step does not divide its width");
    static_assert(whole_steps(B::Gate::cols, B::Gate::Format::step),
                  "ffn_gate.weight: its format's row-kernel step does not divide its width");
    static_assert(whole_steps(B::Up::cols, B::Up::Format::step),
                  "ffn_up.weight: its format's row-kernel step does not divide its width");
    static_assert(whole_steps(B::Down::cols, B::Down::Format::step),
                  "ffn_down.weight: its format's row-kernel step does not divide its width");
    static_assert(rows_aligned<typename B::Q>(model::alignment) &&
                      rows_aligned<typename B::K>(model::alignment) &&
                      rows_aligned<typename B::V>(model::alignment) &&
                      rows_aligned<typename B::O>(model::alignment) &&
                      rows_aligned<typename B::Gate>(model::alignment) &&
                      rows_aligned<typename B::Up>(model::alignment) &&
                      rows_aligned<typename B::Down>(model::alignment),
                  "general.alignment or a row's bytes is not a multiple of the alignment a "
                  "matrix's format reads its rows at");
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
    run_layer(s, sync, arrived, LayerPhases{});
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
    // Grid<C> proves that every KV head has a block, that its blocks fit an SM and that
    // rows_of's products fit 32 bits, for any blocks per SM in its range, and its threads are
    // what attention states it needs.
    static_assert(M::head_dim % warp_size == 0,
                  "head_dim is not a multiple of the warp size: attention gives each lane of a "
                  "warp head_dim / warp size of a head's dimensions");
    static_assert(partitions(rows_of, kQ<C>, Grid<C>::warps) &&
                      partitions(rows_of, kKvPerPos<C>, Grid<C>::warps) &&
                      partitions(rows_of, M::n_embd, Grid<C>::warps) &&
                      partitions(rows_of, M::n_ff, Grid<C>::warps) &&
                      partitions(rows_of, M::n_vocab, Grid<C>::warps),
                  "rows_of gives a row of a matrix no warp, or more than one");
    static_assert(rows_aligned<typename M::Output>(model::alignment),
                  "general.alignment or a row's bytes is not a multiple of the alignment a "
                  "matrix's format reads its rows at");
    // What the GPU must hold.
    static_assert(fits_static_shared_memory(kSharedBytes<C>),
                  "the megakernel's static shared memory for this model is more than the 48 KB "
                  "CUDA gives a block: its widest vector or its threads (n_head / n_head_kv * "
                  "head_dim) are too many for this kernel");
    // shortcut: counts the weights and the State buffers (the KV cache) only, not the traces,
    // the RoPE table or what the driver and other processes hold; count them when a build
    // comes within 1 GB.
    static_assert(fits_device_memory(weights_size, kStateBytesPerPos<C>, C::n_ctx,
                                     C::Gpu::device_memory),
                  "the weights and a KV cache of n_ctx positions do not fit in the GPU's device "
                  "memory: lower n_ctx");
    static_assert(within_context_length(C::n_ctx, M::context_length),
                  "n_ctx is more positions than the model's context_length: lower n_ctx");
    constexpr unsigned kBlocks        = Grid<C>::blocks;
    constexpr unsigned kThreads       = Grid<C>::threads;
    constexpr unsigned kWarpsPerBlock = Grid<C>::warps_per_block;
    // static: without it every thread rebuilds the table on its stack.
    static constexpr Offsets<C> offsets = kOffsets<C>;
    __shared__ float            xs[kWidest<C>];
    __shared__ float            scratch[kWarpsPerBlock];
    const std::byte* const      base    = weights.base;
    unsigned                    arrived = epoch; // what sync->arrived reaches at the next barrier

    // The embedding row, by one block.
    if (blockIdx.x == 0) {
        const auto* const row = offsets.token_embd.row(base, token);
        for (unsigned i = threadIdx.x; i < M::n_embd; i += kThreads) {
            out->embd[i] = M::Embd::Format::weight(row, i);
        }
    }
    barrier<C>(sync, arrived += kBlocks);

    const float* x = in->embd; // the residual stream
    for_each_layer(typename M::Runs{}, [&]<class B>(std::type_identity<B>, unsigned l) {
        const std::size_t cache = std::size_t{l} * C::n_ctx * kKvPerPos<C>;
        const Step<C, B>  s{base,     &offsets.layer[l], &in->layers[l], &out->layers[l],
                            x,        k_cache + cache,   v_cache + cache, rope,
                            pos,      partials,          xs,              scratch};
        if constexpr (kKinds<M> == 1) {
            run_layer(s, sync, arrived, LayerPhases{});
        } else {
            arrived = run_layer_out_of_line(s, sync, arrived);
        }
        x = in->layers[l].l_out;
    });

    // The logits of the normed stream, and each block's best one. A later row wins only if
    // it is strictly larger, so the first maximum wins, as in llama.cpp's greedy sampler.
    load_normed<C>(x, f32_at(base, offsets.output_norm), M::n_embd, xs, scratch);
    {
        __shared__ float     warp_logit[kWarpsPerBlock];
        __shared__ unsigned  warp_token[kWarpsPerBlock];
        const auto* const w    = offsets.output.row(base, 0);
        const Rows        mine = my_rows<C>(M::n_vocab);
        float             best = -INFINITY;
        unsigned          at   = mine.begin;
        for (unsigned r = mine.begin; r < mine.end; ++r) {
            const float y = M::Output::Format::template dot<M::n_embd>(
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
    megakernel<C><<<Grid<C>::blocks, Grid<C>::threads>>>(d.weights, d.trace.get(), in, d.k_cache.get(),
                                         d.v_cache.get(),
                                         d.rope.get() + std::size_t{d.n_past} * C::Model::head_dim,
                                         static_cast<AttnPartial<C>*>(m.partials.get()),
                                         m.sync.get(), token.id, d.n_past, m.epoch);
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
    // A barrier waits for every block, so every block must be running. That holds only if
    // each SM can keep its share of the grid resident.
    int resident = 0;
    MK_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, megakernel<C>,
                                                         static_cast<int>(Grid<C>::threads), 0));
    if (resident < static_cast<int>(Grid<C>::blocks_per_sm)) {
        return CudaError{"megakernel", "the GPU cannot keep the whole grid resident"};
    }
    // The shared memory proof sums the Block buffers the phases declare. A __shared__ array
    // none declares would make the proof pass a grid that does not fit.
    cudaFuncAttributes kernel{};
    MK_TRY(cudaFuncGetAttributes(&kernel, megakernel<C>));
    if (kernel.sharedSizeBytes != kSharedBytes<C>) {
        return CudaError{"megakernel", "its static shared memory is not the sum of the Block "
                                       "buffers its phases declare in phases.hpp"};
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

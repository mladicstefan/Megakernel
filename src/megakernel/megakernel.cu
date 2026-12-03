#include "megakernel/megakernel.hpp"

#include "base/cuda_try.hpp"
#include "base/numeric.hpp"
#include "megakernel/delta_net.hpp"
#include "megakernel/effects.hpp"
#include "megakernel/ops/add.hpp"
#include "megakernel/ops/attention.hpp"
#include "megakernel/ops/conv.hpp"
#include "megakernel/ops/delta_rule.hpp"
#include "megakernel/ops/device.hpp"
#include "megakernel/ops/gated_rms_norm.hpp"
#include "megakernel/ops/gates.hpp"
#include "megakernel/ops/load.hpp"
#include "megakernel/ops/logits.hpp"
#include "megakernel/ops/matvec.hpp"
#include "megakernel/ops/rms_norm.hpp"
#include "megakernel/ops/swiglu.hpp"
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
// What a step waits for, from the phases' declarations: its barriers. And the dynamic shared
// memory it takes: none when its Block buffers fit the static limit.
template <MegakernelConfig C>
constexpr unsigned kBarriers = fusion::barriers(StepOps<C>{});
template <MegakernelConfig C>
constexpr std::size_t kDynamicSharedBytes = Grid<C>::dynamic_shared ? Grid<C>::shared_bytes : 0;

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

// What each operation of phases.hpp does, for the calling thread: its body, in ops/, on the
// layer's tensors and buffers. Each reads what the step holds only as it starts.

// Matrix W of the layer, as its kind's handle.
template <class W, MegakernelConfig C, class B>
__device__ auto matrix(const Step<C, B>& s) {
    return typename W::template matrix<B>{W::offset(*s.w)};
}
// Where a phase reads buffer In: the stream entering the layer, or the trace's field.
template <template <MegakernelConfig> class In, MegakernelConfig C, class B>
__device__ const float* source(const Step<C, B>& s) {
    if constexpr (std::is_same_v<In<C>, buf::Residual<C>>) {
        return s.x;
    } else {
        return In<C>::field(*s.in);
    }
}

template <MegakernelConfig C, class B, template <MegakernelConfig> class In, class Norm>
__device__ void run(RmsNorm<In, Norm>, const Step<C, B>& s) {
    load_normed<C>(source<In>(s), f32_at(s.base, Norm::offset(*s.w)), kWidth<In<C>>, s.xs,
                   s.scratch);
}

template <MegakernelConfig C, class B, template <MegakernelConfig> class In>
__device__ void run(Load<In>, const Step<C, B>& s) {
    load<C>(source<In>(s), kWidth<In<C>>, s.xs);
}

template <MegakernelConfig C, class B, class W, template <MegakernelConfig> class Out>
__device__ void run(MatVec<W, Out>, const Step<C, B>& s) {
    matvec<C>(matrix<W>(s), s.base, s.xs, Out<C>::field(*s.out));
}

template <MegakernelConfig C, class B, class W, template <MegakernelConfig> class Res,
          template <MegakernelConfig> class Out, template <MegakernelConfig> class... Keep>
__device__ void run(MatVecAdd<W, Res, Out, Keep...>, const Step<C, B>& s) {
    matvec_add<C>(matrix<W>(s), s.base, s.xs, source<Res>(s), Keep<C>::field(*s.out)...,
                  Out<C>::field(*s.out));
}

template <MegakernelConfig C, class B, class Gate, class Up, template <MegakernelConfig> class Out>
__device__ void run(SwiGlu<Gate, Up, Out>, const Step<C, B>& s) {
    swiglu<C>(matrix<Gate>(s), matrix<Up>(s), s.base, s.xs, Out<C>::field(*s.out));
}

// What an operation reads of the step before its phase's first operation runs, which its run
// then takes: for most, nothing.
struct Nothing {};
template <class O, MegakernelConfig C, class B>
__device__ Nothing before(O, const Step<C, B>&) {
    return {};
}
template <class O, MegakernelConfig C, class B>
__device__ void run(O, const Step<C, B>& s, Nothing) {
    run(O{}, s);
}

// A phase: its operations, in order, after each has read what it reads before them (es).
template <MegakernelConfig C, class B, class... Os, class... Es>
__device__ void run_ops(PhaseOf<Os...>, const Step<C, B>& s, Es... es) {
    (run(Os{}, s, es), ...);
}
template <MegakernelConfig C, class B, class... Os>
__device__ void run(PhaseOf<Os...>, const Step<C, B>& s) {
    run_ops(PhaseOf<Os...>{}, s, before(Os{}, s)...);
}

// Attention's halves, by the blocks that take part: every member of a KV head, then one block
// per KV head.
template <MegakernelConfig C, class B>
__device__ void run(AttentionPart, const Step<C, B>& s) {
    constexpr unsigned kKvHeads = C::Model::n_head_kv;
    if (blockIdx.x / kKvHeads < kMembers<C>) {
        attention_part<C>(blockIdx.x % kKvHeads, blockIdx.x / kKvHeads, s.in,
                          f32_at(s.base, s.w->q_norm), f32_at(s.base, s.w->k_norm),
                          s.state.k_cache, s.state.v_cache, s.rope, s.pos,
                          s.partials + blockIdx.x, s.scratch);
    }
}

template <MegakernelConfig C, class B>
__device__ void run(AttentionMerge, const Step<C, B>& s) {
    if (blockIdx.x < C::Model::n_head_kv) {
        attention_merge<C>(blockIdx.x, s.pos, s.partials + blockIdx.x, s.out);
    }
}

template <MegakernelConfig C, class B>
__device__ void run(GatedAttentionPart, const Step<C, B>& s) {
    constexpr unsigned kKvHeads = C::Model::n_head_kv;
    if (blockIdx.x / kKvHeads < kMembers<C>) {
        gated_attention_part<C>(blockIdx.x % kKvHeads, blockIdx.x / kKvHeads, s.in,
                                f32_at(s.base, s.w->q_norm), f32_at(s.base, s.w->k_norm),
                                s.state.k_cache, s.state.v_cache, s.rope, s.pos,
                                s.partials + blockIdx.x, s.scratch);
    }
}

template <MegakernelConfig C, class B>
__device__ void run(GatedAttentionMerge, const Step<C, B>& s) {
    if (blockIdx.x < C::Model::n_head_kv) {
        gated_attention_merge<C>(blockIdx.x, s.pos, s.partials + blockIdx.x, s.in, s.out);
    }
}

// qwen35's gated delta net. Its projection to q, k and v, and the convolution of each channel
// the warp computes, with the channel's kept inputs: zeros at position 0, where a sequence
// starts.
// It reads its state, its taps and whether a sequence starts before the norm before it: read
// after it, the 9B's kernel is 24 instructions longer.
struct ConvEarly {
    float*       kept;
    const float* taps;
    bool         start;
};
template <MegakernelConfig C, class B, class W>
__device__ ConvEarly before(ConvProjection<W>, const Step<C, B>& s) {
    return {s.state.conv, f32_at(s.base, s.w->ssm_conv1d), s.pos == 0};
}
template <MegakernelConfig C, class B, class W>
__device__ void run(ConvProjection<W>, const Step<C, B>& s, ConvEarly e) {
    conv_projection<C>(matrix<W>(s), s.base, s.xs, e.kept, e.taps, e.start, s.out->qkv_mixed,
                       s.out->conv_out);
}

// Its gates of each value head.
template <MegakernelConfig C, class B, class W>
__device__ void run(BetaGate<W>, const Step<C, B>& s) {
    write_strength<C>(matrix<W>(s), s.base, s.xs, s.out->beta_sigmoid);
}
template <MegakernelConfig C, class B, class W>
__device__ void run(DecayGate<W>, const Step<C, B>& s) {
    const float* const dt_bias = f32_at(s.base, s.w->ssm_dt_bias);
    const float* const ssm_a   = f32_at(s.base, s.w->ssm_a);
    decay<C>(matrix<W>(s), s.base, s.xs, dt_bias, ssm_a, s.out->g);
}

// The delta rule.
template <MegakernelConfig C, class B>
__device__ void run(DeltaRule, const Step<C, B>& s) {
    delta_rule<C>(s.in->conv_out, s.in->beta_sigmoid, s.in->g, s.state.ssm, s.pos,
                  s.out->delta_out);
}

// The gated RMSNorm of each value head, by every block as it loads the delta rule's output for
// ssm_out; block 0 keeps it.
template <MegakernelConfig C, class B>
__device__ void run(GatedNormHeads, const Step<C, B>& s) {
    gated_norm_heads<C>(s.in->delta_out, s.in->z, f32_at(s.base, s.w->ssm_norm), s.xs,
                        s.out->gated_norm);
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
// Of a kind that names its operations, the generator cuts them into its Phases, and no cut of
// them has fewer phases.
template <MegakernelConfig C, class B>
struct OpsProven {
    static constexpr bool ok = true;
};
template <MegakernelConfig C, class B>
    requires requires { typename B::Ops; }
struct OpsProven<C, B> {
    static_assert(std::is_same_v<GeneratedPhases<C, B>, typename B::Phases>,
                  "the generator cuts a kind's Ops, in their order, into other phases than its "
                  "Phases");
    static_assert(fusion::min_phases<KindOps<C, B>>() == B::Phases::count,
                  "a kind's Ops can be cut into fewer phases than its Phases");
    static constexpr bool ok = true;
};
template <MegakernelConfig C, class... Rs>
constexpr bool every_kind_proven(LayerRuns<Rs...>) {
    return ((KindProven<C, typename Rs::kind>::ok && OpsProven<C, typename Rs::kind>::ok) && ...);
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
        logits<C>(offsets.output, base, xs, out, sync, warp_logit, warp_token);
    }
    barrier<C>(sync, arrived += kBlocks);

    pick<C>(sync);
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

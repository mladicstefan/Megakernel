# Fusion: a megakernel generated from typed ops

A build names two types, a Model and a Gpu, and everything else about the megakernel is a
constexpr function of them. Today the kernel is wired by hand for one model on one card.
`LayerPhases` is a fixed list (`src/megakernel/megakernel.cu:501`), the buffers are a closed
`enum Buffer` (`src/megakernel/schedule.hpp:112`), shared memory is counted by hand
(`megakernel_shared_bytes`), the only row kernel reads BF16, and `blocks_per_sm` is a
measurement copied onto the GPU type (`src/config/gpu_catalogue.hpp:39-43`). In this design a
decode step is a list of **ops**. Each op is a type that declares its **effects**: the buffers it
reads and writes, and how its work splits each one across the grid (its **partition**). A layer
type (a **block kind**) is an ordered list of ops, and its weight formats come from the file,
layer by layer. An untrusted generator cuts each list into **phases**, which are ops with no grid
barrier between them. An independent constexpr checker then proves with `static_assert`s that the
cut is valid, the grid fits and the cut has the fewest barriers. The megakernel is the fold of
that schedule. A new format, op, block kind or architecture is a new type. An arena chose the
design with a prototype that ran nothing on a GPU, kept on the unmerged branch
`proto/fusion-arena`. None of its results is an engine result.

## What is computed at compile time, and what cannot be

| Computed from Model and Gpu (constexpr, `static_assert`ed) | Not computable; what stands in |
|---|---|
| each layer's block kind and weight formats, from `model.hpp`'s tensors | registers and spills: ptxas decides, and the gate checks |
| runs of equal layers; the offset table (values, never template arguments) | time: measured prices, and the gate checks predicted against measured |
| the phase cut, its minimality (dynamic programming), every hazard proof | that an op's body stays inside its declared elements: a barrier-per-op differential test |
| threads per block (from the ops), the feasible range of blocks per SM | the barrier's memory ordering: trusted, and tested by the watchdog |
| shared memory per block, static or dynamic; the barrier count | co-residency: the run-time occupancy check, later a cooperative launch |
| device memory: weights, KV cache, recurrent state; traffic per op; the floor | |

## The core types

The prototype's `core/` (about 975 lines of C++20, g++ and nvcc) names no format, buffer, op or
model. It is the starting text for the engine's headers.

| Type | What it is | Lands in |
|---|---|---|
| `Buffer` | concept: a type with a `Scope`: `Grid`, `State` (kept across steps) or `Block` (shared memory) | feature 4 |
| `All`, `Rows<n>`, `Units<n>`, `PerBlock`, `One` | partitions: which block or warp owns which element | feature 1 |
| `Rd<B,P>`, `Wr<B,P>`, `Up<B,P>` | one access: a read, a write, or an update in place | feature 1 |
| `Op` | concept: `using effects = Effects<...>` and `traffic(At) -> Traffic` | features 1, 9 |
| `Seq<...>`, `Barrier` | a block kind's ops; a `Barrier` marks a hand-written cut | feature 1 |
| `LayerRun<Kind, first, n>`, `LayerRuns<...>` | n consecutive layers of one block kind; the layers grouped into runs (`run_lengths`, `RunsOf`) | feature 10 |
| `WeightFormat`, `FormatOf<DType>` | concept (`block_weights`, `block_bytes`, `dot`) and the registry; an unregistered dtype fails and names itself | feature 7 |
| `CostModel`, `Rate{value, Source}` | a GPU's prices, each with where it came from | feature 13 |

An op is a struct with `effects`, `traffic` and a device `run`: the prototype's `MatVec<F, ...>`
declares `Effects<Rd<Xs, PerBlock>, Wr<Out, Rows<n>>>`. A block kind is a template over
**formats**, never over the layer index or an offset; offsets stay values in a table, as
`docs/ARCHITECTURE.md` requires. Code grows with the distinct block kinds, not with the layers.

## Validity

**Model of execution.** A schedule cuts ops o1..on into contiguous phases. Every block runs every
phase, its ops in order, then a grid barrier. The sequential meaning is one op after another over
the whole grid, as one kernel per op runs them (llama.cpp's shape).

**Theorem (refinement).** If the hypotheses below hold, every execution of the megakernel
terminates and leaves every buffer with the value the sequential execution leaves. The rule is
Bernstein's conditions lifted to element owners, with the barrier as happens-before. It is sound
and incomplete: partitions are compared by equality, and one buffer type per role
over-approximates per-layer buffers. Both can only add hazards.

Checked by the compiler, each as a `static_assert` with its own message:

- **H1 flow, H2 anti, H3 output.** Take ops a before b in one phase and a buffer that both touch,
  with at least one of them writing it. Then either the buffer is `Block`-scoped, or both
  partitions are equal and not `All`. Every element then has one owner, which runs a and then b.
- **H4.** No op writes a `Grid` or `State` buffer with partition `All`.
- **H5 well-ordered.** Every `Grid` or `Block` buffer that an op reads was written by an earlier op
  of the step. `State` buffers hold the previous step's value.
- **H6 partitions mean what they say.** Each `Rows<n>` gives each row to exactly one warp
  (`partitions(rows_of, n, warps)` and `split_fits_32_bits`), and each `Units<n>` has n at most the
  block count.
- **H7 capacity.** `blocks_per_sm * threads <= threads_per_sm` (read from the driver, feature 5),
  and the step's `Block` buffers fit `blocks_per_sm` blocks on one SM (`fits_shared_memory`).
- **H0 identity.** The proofs compare types through `id_of`, a 64-bit FNV-1a hash of
  `__PRETTY_FUNCTION__`, because UBSan refuses address comparisons in a constant expression.
  `DistinctIds` asserts that distinct types have distinct ids, and names both types if they do not.

The KV cache, which `enum Buffer` leaves out, comes under the proofs: attention declares
`Up<KvCache, Units<n_kv>>`. Writing position `pos` while reading `[0, pos)` happens inside one op,
so it is part of T1 (a loop-independent dependence in Kennedy and McKinley, LCPC 1993). The gated
delta net's state is an owner-aligned update in place: the warp owning row i of a head's state
reads it, rewrites it and produces output i, so `Up<SsmState, Rows<...>>` satisfies H1 to H3. A
snapshot op over that state with another partition is rejected (H2).

Trusted, with what stands in for a proof:

- **T1 effects are honest.** An op's body touches only what it declares. Buffers and modes are
  enforced: the context's `read<B, Op>` and `write<B, Op>` assert that `Op` declares `B`. Elements
  are trusted; the barrier-per-op differential build (feature 13), `racecheck` and the op-by-op
  comparison with the reference pass stand in. C++ cannot infer effects from code.
- **T2 the barrier.** Every thread runs `__threadfence()`, the block syncs, and thread 0 runs
  `atomicAdd` and then spins on a `volatile` counter with a spin limit
  (`src/megakernel/megakernel.cu:110-127`). No fence follows the spin, and consumers read other
  blocks' data through `volatile` loads (`fresh`). No published theorem covers a CUDA grid barrier
  inside one kernel. GPUVerify's barriers are intra-block. Sorensen et al. (OOPSLA 2016) proved an
  inter-workgroup barrier for OpenCL 2.0 under an occupancy assumption. T2 is tested by the
  10,000-step watchdog (`tests/megakernel/watchdog_test.cpp`) and not proven. Every block calls
  the same barriers by construction, because the fold calls them outside any data-dependent branch.
- **T3 co-residency.** The launch is a plain `<<<blocks, threads>>>`, and `Megakernel::make`
  checks that `cudaOccupancyMaxActiveBlocksPerMultiprocessor` reaches `blocks_per_sm`
  (`src/megakernel/megakernel.cu:700-704`). That is Sorensen's assumption, checked at run time.
  Feature 15 can switch to `cudaLaunchCooperativeKernel`, which the CUDA programming guide
  documents as launching every block together when the call succeeds.

**Proof sketch.** By H1 to H4, an element any op writes is touched by the phase's other ops only
on its owner, so the blocks' executions of a phase commute and equal its sequential run. T2 orders
the phases, induction gives the step, and H5 makes the first reads defined. Every block reaches
the same barriers (T2) and all are resident (T3, H7), so the step terminates.

**The generator.** `greedy_barriers` starts a new phase only when an op conflicts with an op
already in the phase. A hazard is a pair relation, so any contiguous piece of a valid phase is
valid, and the greedy cut then has the fewest phases for the given op order. The generator is not
trusted. The checker re-proves its output, and `min_phases` (dynamic programming over all cuts)
must agree with it on every block kind. For Qwen3-0.6B the prototype reproduces today's schedule
exactly: 6 phases a layer and 170 barriers (`2 + 6 * 28`, `src/megakernel/schedule.hpp:159`).

**The checker is tested by mutants** (the prototype's `run.sh` kills five), and each fact has one
named assertion. Like AutoMegaKernel's validator (arXiv 2606.09682), it is static checks, not a
mechanized proof.

## Speed

**"Faster" cannot be proven**: no compile-time fact fixes how the hardware behaves. What remains
is a floor, comparisons under a stated model with labelled constants, and measurements.

**Proven: the floor.** No schedule beats its compulsory DRAM bytes at the peak rate. This holds
when each op's `dram` counts only the bytes the step must read once: weights, cache and state.

| Quantity | Value | Label and source |
|---|---|---|
| Qwen3-0.6B bytes per step | 1,192,230,912 | read from the file (`docs/PLAN.md`, "The ceiling") |
| peak DRAM rate, RTX 4070 Ti SUPER | 672 GB/s | specification (`docs/PLAN.md`) |
| read rate of a simple kernel | 623 GB/s | measured (`ROADMAP.md`, "Done") |
| Qwen3-0.6B floor at peak / at the read rate | 1.77 ms / 1.91 ms | derived from the rows above |
| Qwen3-0.6B step, 141 positions | 2.31 ms; gate median 2.269 ms | measured (`ROADMAP.md`; the verify skill's `perf-gate.md`) |
| launch, read-back and all 170 barriers | 0.14 ms | measured (`ROADMAP.md`, by switching parts off) |
| cost per barrier, `beta` | at most 0.82 µs | derived: 0.14 ms / 170, an upper bound |
| L2 rate; an op on fewer blocks streams at its share of the rate | 2 TB/s; linear | estimated (prototype) |
| Qwen3.5-9B Q4_K_M bytes per step, `token_embd` excluded | 5.10 GB | read from the file's header with gguf-py |
| 9B floor at the read rate | about 8.2 ms | estimated: assumes K-quant mat-vecs stream at 623 GB/s |

**The model** (prototype). `T(S) = sum over ops of dram * (blocks / active) / R_dram + l2 /
R_l2`, plus `barriers(S) * beta`. Each op states its DRAM bytes, its L2 bytes and how many
blocks work (`active`). For Qwen3-0.6B the prototype predicts 2.137 ms (estimate) against 2.31 ms
measured. It cannot see latency-bound phases, load imbalance, register pressure or a
compute-bound dequantization; the gate's registers, spills, SASS count and median can.

**The engine's model** (feature 13, `src/megakernel/cost.hpp`) keeps only the measured terms:
`T(S) = compulsory / R_dram + barriers(S) * beta`, with no L2 term and no partial-grid
scaling, as neither price is measured. It reports the bytes every block reads again (an upper
bound where a read is declared `All`) without pricing them. For Qwen3-0.6B at the gate's 141
positions it gives a floor of 1.786 ms and a prediction of 2.066 ms against 2.263 ms measured;
the gate's residual, 0.26 ms, holds the 0.197 ms gap and the gate's former 0.06 ms of noise.

**The schedule is chosen with no measured constant.** Merging two adjacent valid phases removes
one barrier. It adds no traffic **provided that the merge changes no op's partition and adds no
repeated work**. Each op's traffic is a function of the op alone and the generator only merges, so
the precondition holds by construction, and it is asserted. Under it, the fewest-barriers cut is
no slower than any other cut of the same op order, for any `beta >= 0`. Validity uses no price.

**Comparisons that change traffic** fall outside that claim. `AcceptFusion` compares two such
author-written alternatives under the model, only when the GPU has prices. The prototype rejects
recomputing the output projection in every block at 9.81 ms against 2.14 ms (estimates), a
verdict that holds for any L2 rate below 667 TB/s.

**A falsifiable prediction.** `Serialized<S>`, the step with a barrier after every op, must give
bit-identical output in `(ops - phases) * beta` more time. Measuring it tests T1 and `beta` at once.

**Megakernel against one kernel per op is a claim about the model**: it wins if `barriers * beta
< ops * lambda`, with `lambda` estimated. Two unreplicated preprints give counterexamples. On an
H100, separate kernels with programmatic dependent launch ran 5.7% faster than an ordered
persistent kernel, and a barrier's release latency rose from 2.8 to 17.2 µs under heavy reads
(Qiang et al., arXiv 2611.00495). On an RTX 5090, CUDA-graphed cuBLAS was 1.13x faster than
AutoMegaKernel's megakernel. Optimal fusion for locality is NP-hard (Kennedy and McKinley).

**For the 9B, fusion is not the lever (estimate).** The prototype schedules it in 170 barriers,
0.14 ms at the 0.82 µs bound, under 2% of the 8.2 ms floor. The per-format read rate decides its
speed. llama.cpp's Q4_0 result on this card implies about 506 GB/s (llama.cpp discussion 15013),
and at that rate the step would take about 10.1 ms (estimate).

## GPU-agnostic decisions

- **Driver facts for every card.** `gpu_probe` also reads `maxThreadsPerMultiProcessor`,
  `maxBlocksPerMultiProcessor` and `sharedMemPerBlockOptin` into `GpuCapacity`'s new
  `threads_per_sm`, `max_blocks_per_sm` and `max_dynamic_shared_bytes`, `static_assert`ed against
  the driver as today. `Rtx5070` gets the specification's values, marked unmeasured.
- **`blocks_per_sm` leaves the GPU type.** A GPU type holds facts only. The megakernel derives a
  feasible range. The lower end is `ceil(n_head_kv / sms)`, so that each KV head has a block. The
  upper end is the largest `b` with `b * threads <= threads_per_sm`, `b <= max_blocks_per_sm` and
  `b * (shared(b) + reserved) <= shared_per_sm`. `shared(b)` is recomputed for each `b`, because
  attention's `kMembers` depends on the grid (`src/megakernel/megakernel.cu:36`). The value used is
  a named preference in `EngineConfig`, 2, clamped into the range, with the measurement now in
  `src/config/gpu_catalogue.hpp:39-42` (2.27 ms per step at 2 blocks per SM, 2.29 at 1, 2.30 at 3,
  2.43 at 4). An empty range is a compile error naming the binding limit. `__launch_bounds__` keeps
  the value; `unmeasured_blocks_per_sm` (`apps/gpu_probe/main.cu:28`) goes. For Qwen3-0.6B here,
  shared memory bounds the range at [1, 4] (computed from `megakernel_shared_bytes`), as the
  catalogue's "more than 4 do not fit" says.
- **Prices are optional.** `dram` and `barrier` are `Rate{value, Source}`. A GPU without measured
  prices gets every proof and the same schedule, and skips only the prediction and the gate's
  residual check. No benchmark runs at configure time.
- **Shared memory.** Static up to 48 KB (`src/config/platform.hpp:13`), dynamic above it up to
  `max_dynamic_shared_bytes`, chosen with `if constexpr`; `Megakernel::make` then passes the size
  to the occupancy query and the launch and sets `cudaFuncAttributeMaxDynamicSharedMemorySize`.
  The 9B needs 49,184 B a block (estimate, prototype); 2 blocks still fit in 102,400 B.

## Model-agnostic decisions

- **The 9B file stops at three points before any kernel question.**
  1. `gguf2hpp` rejects the key `general.base_model.0.name` (`src/gguf/emitter.cpp:474`).
  2. CMake's table maps only `qwen3` (`CMakeLists.txt:208`). Since feature 12 the table is
     gone, and the stop is that `src/arch/qwen35.hpp` does not exist.
  3. The emitter's `layers()` requires every layer to have every field
     (`src/gguf/emitter.cpp:377-398`), and a hybrid file has two block kinds.

  Behind these, `qwen3.hpp`'s `is_matrix` requires BF16, and `RowKernel` takes a `uint16_t*`.
- **`gguf2hpp` stays ignorant of architectures.** It gets two generic fixes: it skips a key that
  has a non-identifier segment, and `Layer` becomes the union of the layers' fields, with an absent
  tensor marked by `n_dims == 0`. The reader accepts a real tensor with zero dims today
  (`src/gguf/reader.cpp:300-307`), so the emitter must reject one inside a layer, or the marker is
  ambiguous. `qwen3.hpp` rejects an absent tensor explicitly.
- **Formats.** A matrix's format is its tensor's dtype, per layer, read from the file and never
  recomputed from llama.cpp's quantization rule. BF16 wraps today's `RowDot8`. A new format is one
  header (a struct and a `FormatOf` specialization) and a layout test against gguf-py.
- **Block kinds.** An architecture header in `src/arch/` defines block-kind templates over
  formats, and `BlockAt<L>` picks layer L's kind from its own tensors (`Qwen3::Block<dtypes>`,
  the seven matrices' dtypes); `run_lengths` groups equal neighbours into the model's `Runs`.
  The 9B gives 24 delta-net and 8 attention layers in 6 signatures (read from the file's header
  by the prototype). The 0.6B is one kind in one run of 28. The megakernel runs a one-kind
  model's layer inline (the SASS is unchanged) and each kind's layer out of line, one copy per
  kind, when there are more (ptxas, 3 kinds in 4 runs: 8,976 instructions and 86 registers
  against 15,160 and 110 inline).
- **Threads.** Each op declares an exact thread count or "any". The grid takes the one value that
  every op of every kind accepts, and a conflict is a compile error that names both ops
  (`BlockThreads`). For qwen3 both attention phases state `n_head / n_head_kv * head_dim`.
- **An architecture is one header.** CMake builds a decoder when `src/arch/${MODEL_ARCH}.hpp`
  exists, for the type that header names `ArchModel`, and only after the name passes
  `^[a-z0-9_]+$`. What stays per architecture is its op graph, which a GGUF does not hold.

## Where the proofs live

nvcc is the judge of the build that ships. The generator and the checker are C++20 headers,
asserted in `megakernel.cu`, and every proof called there is `MK_HOST_DEVICE`, as in
`src/megakernel/schedule.hpp` today. `host_test` feeds the same functions failing inputs under
g++, and a compile-fail ctest harness (`-fsyntax-only` with `PASS_REGULAR_EXPRESSION`) checks each
assertion's message. If nvcc hits its constexpr limit on the 9B step, a configure-time g++ tool
emits the cut as a header, as `gguf2hpp` does, and nvcc only checks it. The judgment is never split
across two compilers.

## The feature stack

One branch, commit and pull request per feature, stacked in this order; 1 and 2 are independent.

| # | Feature | Proves |
|---|---|---|
| 0 | This document; `docs/PLAN.md` points to it. The prototype stays on `proto/fusion-arena` | the design is on record |
| 1 | `src/megakernel/effects.hpp`: accesses, partitions, `pair_hazard`, the checker, the generator, `DistinctIds`. Each existing phase gains `effects` as one composite op; asserts that the checker accepts `LayerPhases` and that the generator reproduces it. The compile-fail harness | SASS identical |
| 2 | `gguf2hpp`: skip unnameable keys; union `Layer`. `qwen3.hpp` rejects an absent tensor explicitly | emitter tests; toy and Qwen goldens |
| 3 | Fixtures keyed by model (ARCHITECTURE step 9); tied-output fallback when `output.weight` is absent | a second qwen3 file fails no unrelated test |
| 4 | Buffers as types with a scope. Shared bytes, barrier count and device memory derived from declarations; `enum Buffer`, `well_ordered`, `one_writer_per_buffer` and `megakernel_shared_bytes` deleted after an equality assert | SASS identical; 23,008 B |
| 5 | Driver facts on GPU types | probe tests; catalogue asserts |
| 6 | The derived range for blocks per SM; the preference moves to `EngineConfig` | SASS identical |
| 7 | Formats: BF16 as a `WeightFormat`, typed tensor handles (ARCHITECTURE step 5) | gate |
| 8 | Q8_0 end to end with reference dequantization; a Q8_0 Qwen3-0.6B decodes with **no source edit** | the first proof of model-agnosticism |
| 9 | **Done in part, the gate owed.** Operations are types in `phases.hpp`, each with its effects, threads and weights, and their bodies are in `src/megakernel/ops/*.hpp`. A phase is `PhaseOf` its operations, which derives its effects and weights; the kernel runs it as an inline fold of the operations' runs. Each kind names its operations as `Ops`, and its phases are the generator's cut of them (`KindPhases`). The kernel asserts that cut equal to the kind's `Phases` and to `min_phases`, for qwen3's kind and qwen35's two. SASS identical on BF16, Q8_0, Q4_K_M and the 9B after every commit. Not done: the embedding stays in the kernel and the two attentions keep separate online softmaxes, because moving either changed SASS; `Step` has no declared-buffer check. **Owed:** the gate | gate |
| 10 | **Done, GPU checks owed.** Runs, block kinds from the file, the threads rule. `__noinline__` only with more than one kind. One-kind SASS unchanged (BF16 and Q8_0). **Owed:** the gate, and a crafted model of 3 kinds in 4 runs against the reference pass | gate |
| 11 | Q4_K, Q5_K, Q6_K, one pull request each; a Qwen3-0.6B Q4_K_M exercises mixed runs | per-format read rate measured |
| 12 | **Done.** Architecture by header presence | configure tests |
| 13 | **Done in part.** Prices with their source on GPU types (`Rate`, `CostModel`; unmeasured on `Rtx5070` and `DetectedGpu`); traffic per op from the effects and the matrix handles (`fusion::traffic`); the floor, `predict` and merge dominance in `src/megakernel/cost.hpp`; the `cost` tool, which the gate runs. **Owed:** the gate's first run on the GPU; the barrier-per-op differential build, which compares a build with itself until phases split into ops; per-format read rates (feature 11) | measured <= predicted + residual |
| 14 | qwen35: architecture header, delta-net ops, its own attention op, dynamic shared memory, state in the memory proof, reference pass, llama.cpp dump. The design and its features in landing order: `docs/QWEN35.md`. **In progress:** G1 to G4, H2, Q1 and Q2 done: the 9B builds as a megakernel (6 kinds in 24 runs, 142 registers, no spill, 88,928 B of dynamic shared memory) and matches the reference pass over 600 positions; owed: the reference against llama.cpp op by op (Q3, after H1) and the speed (Q4) | the 9B file decodes |
| 15 | Optional: cooperative launch | gate unchanged |

**The gate** (`docs/ARCHITECTURE.md`, "The migration"): 123 registers, no spills, 23,008 B of
shared memory, a SASS count within 1% of 5,848, and a median of at most 2.33 ms. Every feature
marked "gate" must hold it.

**The binary stays identical through feature 6.** `Step` keeps its typed pointers (no slot table
of `void*`), the fold stays inline, `__launch_bounds__` keeps both arguments, no `__syncthreads` is
added between ops, and shared memory stays static. The SASS comparison needs no GPU.

Feature 8 and later compare tokens with a llama.cpp dump within a stated tolerance: its CUDA path
quantizes activations to Q8_1.

## What this design leaves out

- **Reordering ops:** it needs a commutation proof per pair. **Phases across layers:** a layer
  reads whole what the last wrote by rows, so no cut would cross. **Affine dependence analysis:**
  equal partitions are sound and enough, and every size here is a constant.
- **Deriving effects from op bodies:** it needs a CUDA verifier; the declared-buffer check and the
  differential test stand in. **An absolute speed guarantee:** the gate's measurement replaces it.
- **A shared-memory arena sized by the largest phase:** it re-baselines the gate, so it would be a
  feature of its own.
- **From `docs/ARCHITECTURE.md`'s list.** The reference pass stays independent of this
  description. Offsets as template arguments and a binary for two GPUs stay out. "Unrolling the
  layers" is overturned in part: per-layer dtypes force one type for each (kind, formats)
  signature, so a qwen35 build instantiates 6 block bodies. Offsets stay values, and the 0.6B
  keeps its single loop.

## What is not known

- Whether K-quant mat-vecs reach the measured read rate on sm_89; no source classifies one on a
  discrete Nvidia card. It decides the 9B's speed more than fusion does. Feature 11 measures it.
- Whether the 9B step stays within nvcc's constexpr limit, and whether quantized Qwen3-0.6B files
  omit `output.weight`.
- The design of qwen35's attention op. Today's thread rule gives 1,024 threads for its shape
  (4 * 256) and one resident block per SM. Feature 14 starts with that design.
- Whether the barrier's ordering is sound under the PTX memory model, and `beta` under load.
- Whether llama.cpp's CUDA backend runs the gated delta net (a GPU qwen35 dump needs it); which
  key head each value head reads, and the sectioned RoPE (read in its source, never run).
- Nothing in the prototype ran on a GPU. Only `MatVec`'s body is real, so its register counts say
  nothing about the engine.

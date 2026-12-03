# Qwen3.5 (`qwen35`): the design

The Qwen3.5-9B Q4_K_M file is 32 layers of two kinds: 24 gated delta-net layers, each with a
fixed recurrent state of 2.1 MB, and 8 attention layers, whose output is gated and whose RoPE
turns 64 of 256 dimensions. The engine's effects vocabulary describes both kinds without
change: a delta-net layer takes 5 phases, an attention layer 6, and a step 170 barriers
(measured with the engine's checker). What does not fit is the block shape. Today's attention
rule asks for 1,024-thread blocks, which fit no shared memory and leave 64 registers a thread.
So qwen35's attention takes one thread per head dimension (256), and the step takes 88,928 B of
dynamic shared memory at one block per SM. No new weight format is needed. The order is four
generic changes that keep qwen3's SASS byte-identical, two harness changes, then qwen35: its
declarations with host proofs, the architecture header with its bodies (compiled without a
GPU), the reference pass against llama.cpp, and the megakernel on the GPU.

The base is `9976368` (`feat/format-q6-k`); engine claims cite `file:line` there, llama.cpp
claims cite paths in `~/.cache/megakernel/llama.cpp-b12200/`. A number is **file** (read from
`Qwen3.5-9B-Q4_K_M.gguf` with gguf-py or the build's `gguf2hpp`), **measured** (how is said),
**derived** (arithmetic on those) or **estimated**. Nothing here touched the GPU.

## The model, exactly

**Hyperparameters (file).** 32 layers, `embedding_length` 4096, `feed_forward_length` 12288,
16 heads, 4 KV heads, `key_length` = `value_length` = 256, `rope.dimension_count` 64,
`rope.dimension_sections` [11, 11, 10, 0], `rope.freq_base` 1e7, RMS eps 1e-6,
`ssm.conv_kernel` 4, `ssm.state_size` 128, `ssm.group_count` 16, `ssm.time_step_rank` 32,
`ssm.inner_size` 4096, `full_attention_interval` 4, `context_length` 262,144, 248,320 tokens.
Layer L is attention when (L + 1) % 4 == 0 (`src/models/qwen35.cpp:17-23`), and the file agrees:
layers 3, 7, ..., 31 have `attn_q.weight`, the others `ssm_a`. It has 427 tensors and no MTP
block. Its layers fall into 6 dtype signatures in 24 runs (file). `gguf2hpp` accepts it and emits
one `model::Layer` of 20 fields, an absent one `{}` (measured: base build).

**Every layer** (`qwen35.cpp:156-204`): RMSNorm with `attn_norm.weight` F32 {4096} (161); the
mixer; h = x + mixer (181); RMSNorm with `post_attention_norm.weight` F32 {4096}, qwen3's
`ffn_norm` (188); down(silu(gate h) * up h), `ffn_gate` and `ffn_up` Q4_K {4096, 12288},
`ffn_down` Q6_K or Q4_K {12288, 4096} (192, 466-479); l_out = h + ffn (196). Then
`output_norm` F32 and `output.weight` Q6_K {4096, 248320} (207, 230); `token_embd` is Q4_K.
The conversion stores every norm weight but `ssm_norm` as 1 + w (`conversion/qwen.py:429-430`;
layer 0's `attn_norm` averages 1.033, file), so the engine multiplies by it as for qwen3.
Shapes are {columns, rows}.

**The delta-net mixer** (24 layers):

| Op | Tensors (file) | Arithmetic | Source |
|---|---|---|---|
| D1 projections | `attn_qkv` Q5_K {4096, 8192}; `attn_gate` Q4_K {4096, 4096}; `ssm_beta`, `ssm_alpha` Q8_0 {4096, 32}; `ssm_dt.bias`, `ssm_a` F32 {32} | mixed = W_qkv h; z = W_z h; beta = sigmoid(W_b h); g = softplus(W_a h + dt_bias) * ssm_a | `qwen35.cpp:242, 246, 357-372` |
| D2 conv | `ssm_conv1d` F32 {4, 8192} | channel c: y = s0 w0 + s1 w1 + s2 w2 + mixed[c] w3; the state becomes (s1, s2, mixed[c]); y = silu(y) | `delta-net-base.cpp:446-470`; `ggml/src/ggml-cpu/ops.cpp:9988`; `qwen35.cpp:390-393` |
| D3 split, L2 norm | none | q = y[0, 2048) as 16 heads of 128, k = y[2048, 4096), v = y[4096, 8192) as 32 heads; q and k per head: x / sqrt(sum x^2 + eps) | `qwen35.cpp:403-419, 428-429`; `src/models/models.h:14-18` |
| D4 delta rule | state S, 32 heads of 128 x 128 F32 | value head h uses q and k of key head h % 16. Row j of S_h: S_j *= exp(g_h); d = (v_j - S_j . k) beta_h; S_j += d k; o_j = (S_j . q) / sqrt(128) | `ops.cpp:11205-11271`; head map 11211-11212 |
| D5 gated norm | `ssm_norm` F32 {128} | per value head: RMSNorm over 128, times w, times silu(z_h) | `qwen35.cpp:252-261, 453` |
| D6 output | `ssm_out` Q5_K {4096, 4096} | W_o o | `qwen35.cpp:460` |

`ssm_a` holds -exp(A_log) (`conversion/qwen.py:424-425`; -0.143 to -0.009 in layer 0, file).
softplus is `x > 20 ? x : log1pf(expf(x))` (`unary-ops.cpp:80-82`). The CPU decode runs the
fused op (`fused_gdn_ar = true`, `src/llama-context.cpp:348`; `delta-net-base.cpp:432-436`); the
unfused path computes the same with q scaled first (`delta-net-base.cpp:286-368`). The
conversion orders value heads so that h % 16 is the key head (`conversion/qwen.py:484-491`).

**The recurrent state**, per delta-net layer, F32 (`src/llama-model.cpp:3386-3387`): the conv
state, 3 x 8192 floats = 98,304 B (`src/llama-hparams.cpp:229`), and S, 128 x 4096 floats =
2,097,152 B (`llama-hparams.cpp:257`). Row j of head h is 128 contiguous floats at
h * 128^2 + j * 128 (`ops.cpp:11239`). A step reads and writes each once: the conv state in D2
by channel, S in D4 by row. A sequence starts from zeros (`src/llama-graph.cpp:3993-3996`).

**The attention mixer** (8 layers):

| Op | Tensors (file) | Arithmetic | Source |
|---|---|---|---|
| A1 projections | `attn_q` Q4_K {4096, 8192}; `attn_k` Q4_K {4096, 1024}; `attn_v` Q6_K (layers 3, 7, 11, 15, 27) or Q4_K {4096, 1024} | qg = W_q h, 512 rows a head: Q_h = qg[512h, 512h + 256), G_h = the next 256 | `qwen35.cpp:274-285, 297-301` |
| A2 norms | `attn_q_norm`, `attn_k_norm` F32 {256} | RMSNorm over 256 per head | `qwen35.cpp:289, 293-294` |
| A3 RoPE | none | dimensions 0 to 63: i with i + 32, theta_i = pos * 1e7^(-2i/64); 64 to 255 unchanged | below |
| A4 attention | the KV cache | query head h reads KV head h / 4, scale 1/16 | `qwen35.cpp:315-319` |
| A5 gate | none | o_h *= sigmoid(G_h) | `qwen35.cpp:322-325` |
| A6 output | `attn_output` Q4_K {4096, 4096} | W_o o | `qwen35.cpp:328` |

The RoPE is IMROPE (`llama-model.cpp:3838-3843`). A text token's positions are [p, p, p, 0]
(`src/llama-batch.cpp:173-174`), and with sections [11, 11, 10, 0] each of the 32 pairs takes
the t, h or w position, never e (`ops.cpp:6240-6249`). So every pair turns by p, with
theta_scale = base^(-2/64) (`ops.cpp:6356`; n_rot is `rope.dimension_count`,
`llama-model.cpp:1616-1618`), pairs (i, i + 32) (`ops.cpp:6424-6425`) and the rest copied
(`ops.cpp:6434-6447`): qwen3's NEOX RoPE on the first 64 dimensions.

**Against qwen3:** the Q projection is twice as wide (Q and gate interleaved per head), a
sigmoid gate follows attention, RoPE turns 64 of 256 dimensions, a KV head serves 4 query heads
of 256, and the FFN norm is `post_attention_norm`. **Not determined from source:** nothing in
the decode's semantics; what stays open is numeric (risks 2 and 5).

## The ops as effects

**Buffers.** Grid: `Residual`, `FfnInp`, `FfnSwiglu`, `LayerOut` as today; for attention `QG`
(8192 floats), `Kcur`, `Vcur` (1024), `Partials`, `KqvOut` (4096, gated); for the delta net
`ConvOut` (8192), `Z` (4096), `Beta`, `Decay` (32), `CoreOut` (4096). State: `KvCache`, 4,096 B
a position, attention only; `ConvState` 98,304 B and `SsmState` 2,097,152 B, fixed, delta net
only. Block (8 warps, 66 blocks): `Xs` 49,152 B, `Scratch`, `WarpLogit`, `WarpToken` 32 B each,
and attention's `AttnQ` 4,096, `AttnK` and `AttnV` 1,024, `WarpMax` and `WarpSum` 128,
`WarpAcc` 32,768, `MergeMax` and `MergeSum` 256. The delta net has no Block buffer of its own.

**The delta-net kind, 5 phases**, each followed by a barrier:

| Phase | Ops | Effects | The hazard that ends it |
|---|---|---|---|
| In | D1, D2 | `Rd<Residual>`; `Wr<ConvOut, Rows<8192>>`, `Up<ConvState, Rows<8192>>`, `Wr<Z, Rows<4096>>`, `Wr<Beta, Rows<32>>`, `Wr<Decay, Rows<32>>`; `Fill<Xs>`, `Fill<Scratch>` | flow: Delta reads `ConvOut` whole |
| Delta | D3, D4 | `Rd<ConvOut>`, `Rd<Beta>`, `Rd<Decay>`; `Up<SsmState, Rows<4096>>`, `Wr<CoreOut, Rows<4096>>` | flow: Out reads `CoreOut` whole |
| Out | D5, D6, residual | `Rd<CoreOut>`, `Rd<Z>`, `Rd<Residual, Rows<4096>>`, `Wr<FfnInp, Rows<4096>>`, `Fill<Xs>`, `Fill<Scratch>` | flow on `FfnInp`, as today |
| Ffn, Down | `FfnPhase`, `DownPhase` | as today (`phases.hpp:276-296`) | flow on `FfnSwiglu`; the next layer reads `LayerOut` whole |

Owner-local: the warp that computes row c of `mixed` owns channel c's conv state (both
`Rows<8192>`), so D2 joins D1's phase. In Delta, the warp that owns row r = 128h + j of the
stacked states rewrites it in place and writes `CoreOut[r]`. It normalizes its head's q and k
itself with two warp sums, so the L2 norm costs no phase. D5 runs in every block as it loads
`CoreOut` for `ssm_out`, as `load_normed` does today (`megakernel.cu:129-143`).

**The attention kind, 6 phases**, qwen3's with two changes: Qgkv writes `Wr<QG, Rows<8192>>`,
and the merge also reads the gate (`Rd<QG>`) before `Wr<KqvOut, Units<4>>`. The part keeps
`Up<KvCache, Units<4>>` and `Wr<Partials, PerBlock>`.

**The step: 2 + 24 x 5 + 8 x 6 = 170 barriers.** Measured with a probe that declares these
effects in the engine's `effects.hpp`, unchanged, over the file's 24 runs: `Valid` and
`DistinctIds` hold, the greedy cut is the written one, `min_phases` is 5 and 6, `barriers` is
170, and `state_bytes_per_position` is 32,768 B (only attention runs declare `KvCache`). Delta
fused into In is a flow hazard on `ConvOut`. g++ and nvcc 13.5 (compile only) both evaluate it.

**Where the algebra is not enough.** The partitions decide every hazard; three other things fall
short. A State buffer must state `bytes_per_position` (`effects.hpp:36-37`), so fixed state
needs a `bytes` alternative and a second sum (`effects.hpp:580-581`'s shortcut). Delta declares
`ConvOut` read whole, though a warp reads 257 of its values: valid, but `rereads` over-counts,
325,890,048 B a step at 66 blocks and 651,780,096 B at 132 (measured, `fusion::traffic` on the
probe). `shared_bytes` sums every Block buffer (`effects.hpp:559-564`): one block per SM below.

## The grid

The card (`src/config/gpu_catalogue.hpp:67-77`): 66 SMs; an SM keeps 1,536 threads, 24 blocks
and 102,400 B of shared memory less 1,024 B a block; a block may opt in to 101,376 B. An SM has
65,536 registers (CUDA programming guide, compute capability 8.9: specification).

| Option | Threads | Blocks per SM that fit | Shared a block | Registers a thread | Members a KV head |
|---|---|---|---|---|---|
| A: today's rule, kGroup x head_dim | 1,024 | none: shared memory binds at 1 | 188,288 B | 64 at most; the attention body spills 36 B | 16 |
| B: a thread per head dimension | 256 | 1 | 88,928 B | 255 at most; the attention body takes 88 | 16 |
| C: B with a shared arena per phase | 256 | 1 or 2 | 49,248 B | 128 at most at 2 | 16 or 33 |
| D: 512 threads | 512 | none; 1 with the arena | 122,048 B; 72,256 B | 128 at most | 16 |

Measured: a host program runs `phases.hpp`'s buffers and `blocks_per_sm_range`
(`schedule.hpp:102-124`) at qwen35's attention numbers; ptxas (nvcc 13.5, sm_89, compile only)
runs `megakernel.cu:186-326`'s `attention_part` with qwen35's numbers: 88 registers, no spill at
256 x 2 and 256 x 1; at 1,024, 64 with 36 B of spills, and ptxas refuses its 138,368 B of shared
data. The arena sizes are derived from the per-buffer sums: C's largest phase is the logits
(`Xs` and three 32 B buffers; 2 x (49,248 + 1,024) = 100,544 B fit), D's attention's part.
Today's kernel takes 123 registers for Qwen3-0.6B BF16 and 91 for its Q4_K_M file (measured,
`cuobjdump --dump-resource-usage` on each build's `megakernel.cu.o`).

**Costs.** Every option has 170 barriers. B runs 8 warps an SM; C and D with the arena run 16.
C doubles the reads every block makes of whole Grid buffers (325.9 MB to 651.8 MB a step, about
0.16 ms more at an L2 rate of 2 TB/s, estimated); D keeps 66 blocks and B's reads. Either arena
changes qwen3's shared layout and so re-baselines its gate. On Qwen3-0.6B, one block an SM
measured 2.29 ms a step against 2.27 ms at two (`src/config/config.hpp:59-60`).

**Decision: B.** qwen35's attention phases state `threads = head_dim`, 256, so `BlockThreads`
gives 256, `Grid` clamps the preferred 2 into the range [1, 1], and the grid is 66 blocks. C
against D waits for risk 1.

**What changes in `megakernel.cu`'s attention.** qwen35 gets new functions, and qwen3's
`attention_part` and `attention_merge` stay as they are.
- Thread t is dimension t. The block merge (`megakernel.cu:307-325`) and the grid merge
  (`megakernel.cu:351-364`) loop over the group's 4 heads; today they map t to (head, dim).
- Q is read from `QG` at a stride of 2 x head_dim, and the merge multiplies each output by the
  sigmoid of its gate before it writes `kqv_out` (today `megakernel.cu:364`).
- RoPE turns t < n_rot / 2 with t + n_rot / 2 (today t < head_dim / 2,
  `megakernel.cu:227-238`), from a table of n_rot / 2 cosines and sines a position.
- The cache pointer is the layer's attention slot, 0 to 7, not its layer number
  (`megakernel.cu:597`). `AttnPartial` holds 4 x 256 values, 4,128 B a block.

**Dynamic shared memory.** `Xs` alone is 49,152 B, all of `max_static_shared_bytes`
(`src/config/platform.hpp:13`), so 88,928 B cannot be static. A step of at most 48 KB keeps its
static arrays (`if constexpr`), so qwen3 does not change; above, one `extern __shared__` array
holds each Block buffer at a constexpr offset. `Megakernel::make` sets
`cudaFuncAttributeMaxDynamicSharedMemorySize`, passes the bytes to the occupancy query (today 0,
`megakernel.cu:700-701`) and the launch (`megakernel.cu:675`), and checks `sharedSizeBytes == 0`
there (`megakernel.cu:707-712`). A new proof bounds the bytes by `max_dynamic_shared_bytes`.

## Formats

None is missing. The matrices are Q4_K, Q5_K, Q6_K and Q8_0, all registered
(`src/config/formats.hpp`), and every width is 4096 or 12288, a multiple of each format's step
of 256. `ssm_alpha` and `ssm_beta` are Q8_0, 4096 wide and 32 rows; `rows_of` gives most warps
none of them. The F32 tensors are vectors (the norms, `ssm_a`, `ssm_dt.bias`, `ssm_norm`) and
`ssm_conv1d` {4, 8192}, a filter per channel read as floats like a norm weight, no matrix-vector
product. A qwen35 quantization that keeps those in F32 or F16 needs a float format: a header like
`format_bf16.hpp` and a layout test, about 70 lines (estimated). No such file was checked.

## Generic code that changes first

The test of each is the SASS of `megakernel.cu.o` before and after, for the Qwen3-0.6B BF16, Q8_0
and Q4_K_M builds (`cuobjdump -sass`, as feature 10 did; no GPU).

1. **A kind names its phases and its matrices.** Today `LayerPhases` (`phases.hpp:334-335`) is
   every kind's: `LayerOps` (`phases.hpp:354-359`), `StepOps` (`phases.hpp:364-370`),
   `KindProven` (`megakernel.cu:461-493`), `run_layer_out_of_line` and the inline call
   (`megakernel.cu:527-532, 601-603`); `BlockMatrices` (`src/config/model_spec.hpp:140-150`) is
   qwen3's seven matrices. After: `B::Phases`, and `B::Matrices`, a tuple of handles that
   `KindProven` folds `whole_steps` and `rows_aligned` over. qwen3's shape facts stay in
   `LayersHoldTheirKind` (`src/arch/qwen3.hpp:110-150`). `Qwen3::Block` names `LayerPhases` and
   its seven handles: the same instantiations, so the same SASS.
2. **Offsets and trace come from the architecture.** Today `LayerOffsets` and `make_offsets`
   (`megakernel.cu:40-64`) name qwen3's 11 tensors, `LayerTrace` and `for_each_tensor`
   (`src/reference/forward.hpp:22-82`) its 17 intermediates. After: `M::LayerOffsets`,
   `M::offsets_of(const model::Layer&)`, and `M::LayerTrace`, the union of every kind's fields
   (as `model::Layer` is of tensors) with names and fields per kind. qwen3's structs move
   verbatim: the same layout, the same SASS.
3. **State belongs to kinds.** Today the KV cache is indexed by layer number
   (`megakernel.cu:597`; `forward.cu:263-264, 311-312`). After: a State buffer states
   `bytes_per_position` or `bytes`; `state_bytes_fixed(Launch)` sums `Runs::count * bytes`; a
   State buffer has a slot for each layer whose kind declares it, at its run's first slot plus
   l - first (a constant per run), and `Step` carries a pointer per State buffer of its kind.
   For qwen3 the slot is l, which folds as today. A host test: a fake model of two kinds.
4. **Dynamic shared memory**, as above. qwen3's 23,008 B stays on the static branch.

The kind key that includes which tensors a layer has is `qwen35.hpp`'s own, a struct of a bool
and the dtypes, since `run_lengths` takes any key with `==` (`model_spec.hpp:85-95`). Threads
need no change: `BlockThreads` takes the one count the ops state (`effects.hpp:428-438`).

## The reference pass and the fixtures

`forward.cu` runs one kernel an op into a `LayerTrace` (`forward.cu:241-302`). qwen35 adds D1 to
D6: `matvec_kernel` serves the five matrices, and new kernels do sigmoid and softplus, the conv
with its state, the L2 norm, the delta rule (a thread a row) and the gated RMSNorm. It adds the Q
and gate split, the partial RoPE (the table of `forward.cu:316-327` over n_rot, which is
head_dim for qwen3), the gate and `post_attention_norm`. `Decoder::make` allocates the recurrent
state zeroed and the KV cache for attention layers only.

**Against llama.cpp.** `tools/reference/` runs llama.cpp b12200 on the CPU and needs three
changes. `dump.cpp`'s names (`tools/reference/dump.cpp:30-48`) are qwen3's, and qwen35's depend
on the kind: `attn_output` names both the delta output (`delta-net-base.cpp:497`) and `wo`'s
product (`qwen35.cpp:329`). The dumper takes contiguous nodes only (`dump.cpp:116`), so
`conv_output_silu`, not `q_conv`. And `tests/data/prompts/planets/tokens.txt` holds Qwen3's IDs,
while the 9B's tokenizer gives [760, 31784, 314, 279, 12570, 1785, 11, 303, 1906, 494, 279,
7806, 11, 513] (measured with `llama-tokenize`): token IDs move to each model's fixtures.

**Time and size.** llama.cpp's CPU build decodes the 9B at 160.9 ms a token after an 8.8 s load
(measured: `llama-simple`, 32 tokens, default threads), and writes "Mercury, Venus, Earth, Mars,
Jupiter, Saturn, Uranus, and Neptune". A dump of 46 decodes, with `run.sh`'s second
`llama-simple`, takes under a minute; at about 360 KB a layer, 11.5 MB a prompt position and
0.99 MB of logits, it is about 0.2 GB (estimated; the 0.6B's 46 positions are 72 MB, measured).

**Tolerance.** llama.cpp's CPU multiplies a Q4_K, Q5_K or Q6_K row by the vector quantized to
Q8_K (`ggml/src/ggml-cpu/ggml-cpu.c:323, 333, 339`), 256 int8 a block with d = max / -127
(`ggml/src/ggml-quants.c:2784-2821`), and a Q8_0 row by a Q8_0 vector (`ggml-cpu.c:278`). An
element moves by up to amax / 254. When a block's largest value is 8 times its RMS, a product
is off by about 1% in relative L2 (estimated), against a per-op tolerance of 5e-4
(`apps/forward/main.cpp:57`). So `LlamaCpuConfig` must quantize the vector as llama.cpp does
(`forward.cu:76-83` rounds for BF16 and leaves Q8_0 a shortcut); then only the order of float
sums differs (estimated). The end-to-end check (`main.cpp:59`) stays open: the recurrent state
carries an error to the next position, and a KV cache does not.

## Features, in landing order

G and H rows come before any qwen35 code; Q rows are qwen35 only. The smallest first step is G1.

| # | Feature | Changes | Proves | Bar | Without the GPU? |
|---|---|---|---|---|---|
| G1 | **Done.** A kind names its phases and matrices. `BlockMatrices` asks only for a tuple of handles; `KindProven` names a matrix by its type, not its tensor | `phases.hpp`, `megakernel.cu`, `model_spec.hpp`, `qwen3.hpp` | a second kind is a type | SASS identical for 3 builds; `host_test` | yes |
| G2 | **Done.** Offsets and trace from the architecture; `Trace` and `for_each_tensor` moved to `reference/trace.hpp` for a host test of a two-kind trace | `megakernel.cu`, `forward.{hpp,cu}`, `qwen3.hpp`, `apps/forward` | a kind has its own tensors and trace | SASS identical | yes |
| G3 | **Done.** State per kind, fixed or per position; `for_each_layer` passes the run; `Step` keeps qwen3's two cache pointers, and a kind's own state pointers came with Q2 | `effects.hpp`, `schedule.hpp`, `megakernel.cu`, `forward.cu` | slots and bytes for a fake two-kind model | SASS identical; `host_test` | yes |
| G4 | **Done.** Dynamic shared memory; the bound is a limit of `Grid`'s range (`SharedPerBlock`). The first dynamic launch was the 9B's, in Q2 (88,928 B, within tolerance; the Qwen3-4B-shaped file was not run) | `megakernel.cu`, `schedule.hpp` | a fake model over 48 KB compiles; one over 101,376 B fails | SASS identical; compile-fail test | yes; its first launch is Q2's |
| H1 | `LlamaCpuConfig` quantizes the vector to Q8_K and Q8_0 | `forward.cu` | the 0.6B Q4_K_M and Q8_0 files, op by op, against llama.cpp | `kPerOpTolerance` | no: the reference runs on the GPU |
| H2 | Done: token IDs per model; dump names per architecture | `tools/reference`, `tests/data`, `apps/gguf_architecture`, `CMakeLists.txt` | qwen3's fixtures unchanged | `run.sh` passes for the 0.6B | yes |
| Q1 | **Done.** qwen35's phases declared: `GatedAttentionPhases` and `DeltaNetPhases`, with four buffers more than above, written and never read in a step, so a wrong op shows in the trace (`QkvMixed`, `GatedNorm`, `AttnOut`, `KqvPregate`); a reader of `SsmState` in the delta rule's phase fails to compile, by name | `phases.hpp`, `tests/megakernel` | `Valid`, 5 and 6 phases, 170 barriers, 32,768 B a position, 52,690,944 B fixed, 88,928 B, grid [1, 1], 5,093,179,392 B of matrices a step, for a fake qwen35 shape in the file's 24 runs | `host_test` | yes |
| Q2 | **Done.** `src/arch/qwen35.hpp` (kinds `DeltaNet` and `Attention` from each layer's tensors, every tensor proven, kinds against `full_attention_interval`); the six phases' bodies; the reference's ops, a kernel each; see "Q2 as built" | `src/arch/`, `megakernel.cu`, `delta_net.hpp`, `forward.cu`, `effects.hpp`, `apps/forward` | the 9B builds with every proof; the megakernel matches the reference pass | warning-free; no spill (142 registers); qwen3's SASS identical | yes; its GPU checks ran (Q4) |
| Q3 | **Fixtures done, owed to H1.** The 9B's fixture set and dump (`tests/data/models/Qwen3.5-9B-Q4_K_M/`); `forward --per-op` on 14 positions (2026-12-02): every op but the quantized mat-vecs within 2.4e-6 rel L2 of llama.cpp (`delta_out` 4.3e-7, `conv_out` 1.1e-7, `q_normed` 1.6e-7, `gated_norm` 2.5e-7, `kqv_out` 7.7e-8, `Qcur_rope` exact), `kqv_pregate` 1.2e-4; every quantized mat-vec 1.9e-2 to 9.3e-2 (`Vcur` worst), as H1's estimate says. Top-1 equal 14 of 14, KL 6.3e-4. The engine generates `greedy.txt`'s 32 tokens | the 9B's fixtures, fixes | each op of both kinds; the greedy text | per-op tolerance; greedy IDs equal | no |
| Q4 | **Done in part** (2026-12-02, with Q2's commit). The megakernel against the reference pass within `kMegakernelTolerance` at every phase over 600 positions (token equal 599 of 599, KL 9.4e-11); `megakernel_test`'s 10,000 steps (356 s); memcheck 0 errors (16 steps); racecheck 0 hazards (2 steps). **Owed:** the gate's numbers (speed), measured alone on the card | the verify skill's features | megakernel against reference; 10,000 steps | `kMegakernelTolerance`; the gate's numbers measured | no |
| P1 | Optional: a shared arena per phase (C or D) | `effects.hpp`, `megakernel.cu` | 16 warps an SM | faster than B; qwen3's gate re-baselined | no |

## Q2 as built

Where the code departs from the sections above, and why. Measured on 2026-12-02.

- **Trace names are the engine's.** A tensor's name is its role, the same in both decoders and
  unique within a kind: `qkv_mixed`, `beta_sigmoid`, `g`, `conv_out`, `q_normed`, `k_normed`,
  `delta_out` (llama.cpp's `attn_output` of a delta-net layer), `gated_norm`; `Qcur_full`,
  `kqv_pregate`, and `kqv_out` for the gated output that `attn_output` multiplies.
  `tools/reference/dump.cpp` maps llama.cpp's nodes to them. Each kind names the tensors the
  megakernel writes (`megakernel_writes`), which `forward --megakernel --check` compares; that
  list replaces `apps/forward`'s `kMaterialized`.
- **The recurrent state reaches the kernel through a `__device__` variable** that `launch`
  sets before each step, and `Step` carries a kind's state (`LayerState`: a KV cache, or
  `ConvState` and `SsmState` at the layer's slot). Both ways through a kernel parameter
  changed qwen3's SASS: a parameter of its own changes the kernel's mangled name, and one body
  shared by two kernels (`__forceinline__`) reordered the embedding loop's address arithmetic,
  so ptxas numbered the Q8_0 and Q4_K_M builds' registers otherwise.
- **Position 0 reads the recurrent state as zeros**, in both decoders, as llama.cpp starts a
  sequence: `n_past = 0` restarts a sequence for the recurrent state as for the KV cache, which
  the watchdog relies on.
- **The gated norm is warp-level** (a warp a value head), so `DeltaOutPhase` fills no
  `Scratch`; it writes `GatedNorm` from block 0 and `AttnOut` by rows, for the trace.
- **The design said nvcc evaluates the step's proofs; for the file's 6 kinds it did not.**
  `effects.hpp`'s `Unique` recursed once a buffer access, about 350 deep, and nvcc's front end
  stopped with "excessive recursion"; it now takes eight a level (same result, same order).
- **H6 over every `Rows<n>`.** The kernel's list of widths that `rows_of` must partition
  (qwen3's) became `rows_partitioned`, over every `Rows<n>` of the step's effects.
- **The reference pass's attention layer** norms each head's Q half in place in `Qcur_full`,
  and multiplies by the gate from there: llama.cpp's `Qcur` and `gate` split are views, which
  the dumper cannot take.

## Memory

| Item | Bytes | Label |
|---|---|---|
| Weights, `file_size - data_start` (`src/weights/weights.hpp:35`) | 5,669,554,176 | file |
| KV cache: 8 layers x 4,096 positions x 4,096 B (K and V, 1,024 BF16 each) | 134,217,728 | derived |
| Recurrent state: 24 x (98,304 + 2,097,152) | 52,690,944 | derived |
| Total, of the card's 16,764,764,160 | 5,856,462,848 | derived |

Indexed by layer number, today's cache would hold 32 layers (536,870,912 B) while the proof
counts 8. After G3 the proof is `fits_device_memory` (`schedule.hpp:128-134`) with the fixed
state added to the weights: n_ctx up to (16,764,764,160 - 5,722,245,120) / 32,768 = 336,990, so
all 262,144 positions fit. It refuses weights and fixed state over the device memory, and an
n_ctx past that bound. Not counted (`megakernel.cu:567-569`'s shortcut): the trace, about 0.5 MB
a layer (estimated), the partials (272 KB), the RoPE table and a second `Decoder`.

## Risks and unknowns

1. **The K-quant read rate at 8 warps an SM.** The Q4_K dot loads bytes (`format_q4_k.hpp`'s
   shortcut) and may keep too few bytes in flight. Experiment: `formats_device_test.cu`'s read
   rate on a Q4_K {4096, 12288} matrix at 66 x 256 and 132 x 256 threads. It decides P1 and most
   of the step, whose floor is 8.3 ms at 623 GB/s (estimated: 5.10 GB of weights, 0.05 GB of state).
2. **Drift of the recurrent state**, as an error enters the next position through S. Experiment:
   the worst relative L2 of `CoreOut` and S over 600 positions, in Q3 and Q4.
3. **The whole kernel's registers.** The proofs compile (measured); the kernel with 6 kinds out
   of line has not. Experiment: Q2's build and `cuobjdump --dump-resource-usage`.
4. **The dynamic launch**, untested until Q3. Experiment: Q3's first run, `resident` against 1.
5. **CPU flash attention at head_dim 256.** Whether `online_softmax_f16` (`forward.cu:117-137`)
   rounds as ggml's 256-wide path does is unread. Experiment: Q3 compares `kqv_out` op by op.

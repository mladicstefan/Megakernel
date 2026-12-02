# Megakernel

A user runs `engine --tokens <tokens.txt>` and gets the token IDs that the megakernel
generates greedily, with its time per step and tokens per second. One kernel launch runs a
whole decode step. `forward --megakernel <tokens.txt>` does the same from the test tool. With `--check` the reference pass decodes the same tokens next to it,
the megakernel runs each phase on the reference's operands, and the tool prints the worst
difference per tensor and exits 1 when a limit is exceeded.

## Sub-features

- `mega-greedy`: for `tests/data/models/Qwen_Qwen3-0.6B-bf16/planets/tokens.txt`, the
  `generated:` line equals `greedy.txt` next to it.
- `mega-engine`: `engine [model.gguf] --tokens <tokens.txt> [--generate <n>]` prints the
  first three lines of the engine, then `generated:` and `decode:`. It skips the checksum
  proof. A build for a model without a forward pass (toy) exits 1 with `this build cannot
  decode: it has no forward pass for a 'toy' model`.
- `mega-check`: `--megakernel --check` compares the nine tensors the megakernel writes
  (`embd`, `Qcur`, `Kcur`, `Vcur`, `kqv_out`, `ffn_inp`, `ffn_swiglu`, `l_out`,
  `result_output`) at every position, and its token with the reference's. Limits: rel L2
  5e-5, 1-cosine 1e-10, KL 2e-9 nats, equal tokens. `kqv_out` has its own: rel L2 5e-3,
  1-cosine 5e-6.
- `mega-speed`: the `decode:` line reports steps, ms per step and tokens/s.
- `mega-sanitizers`: `compute-sanitizer` with `memcheck`, `racecheck` and `synccheck`
  reports 0 errors and 0 hazards.
- `mega-gpu`: on a GPU with another SM count than the build's, it exits 1 with `built for
  the <name> (<n> SMs), this GPU has <m> SMs`. A `-DMK_GPU=Rtx5070` build drives it on the
  development machine: `built for the RTX 5070 (48 SMs), this GPU has 66 SMs`.
  `Megakernel<C>::make` takes the `VerifiedDevice<C::Gpu>` that this check makes
  (`src/weights/verified_device.hpp`), so a caller that skips it does not compile.
- `mega-capacity`: a configuration the GPU cannot hold fails to build, one message per
  fact: no blocks per SM that give every KV head a block and fit an SM (one message per
  limit: blocks, threads or shared memory per SM, the shared memory a block may opt in to,
  or the row split's 32 bits), a state of a
  fixed size (a recurrent state, one slot per layer whose kind declares it) that does not fit
  in device memory next to the weights, a KV cache (one slot per layer whose kind declares it)
  that does not fit next to both, and an `n_ctx` past the model's `context_length`. A
  preferred blocks per SM outside the range that fits is moved into it.
- `mega-watchdog`: `megakernel_test` runs 10,000 steps with no hang. The cache holds 4,096
  positions, so the test restarts the sequence at position 0 each time it is full and feeds
  the first token again. Every decode returns a token, and every later pass's tokens equal
  the first pass's at the same position. It moves the barrier count so that it wraps at the
  first barrier of step 5,000, and checks that it did. ctest gives it 120 s and 120 more for
  each whole GB of the model file: 240 s for Qwen3-0.6B BF16, 720 s for Qwen3.5-9B Q4_K_M.

## How to get to it (user POV)

- Configure with `-DMODEL_GGUF=$PWD/models/Qwen_Qwen3-0.6B-bf16.gguf`, build, and run
  `<dir>/forward --megakernel tests/data/models/Qwen_Qwen3-0.6B-bf16/planets/tokens.txt`.
- `--generate <n>` sets how many tokens to generate. `--check` adds the comparison.
- ctest runs the engine as `engine.generates_the_reference_tokens`, and the comparison as `megakernel.each_phase_matches_reference` (45 positions)
  and `megakernel.matches_reference_at_333_positions`, and the watchdog as
  `Watchdog.TenThousandStepsAcrossRestartsAndACounterWrap` (`megakernel_test`). They need
  the model and a GPU, but no llama.cpp dump.

## Driving it with verify.sh

Preconditions:

- Doctor passes, the Qwen model is present, and a CUDA GPU is visible to `nvidia-smi`.
- `S=${TMPDIR:-/tmp}/megakernel-verify/<id>`, `EV=build/verify-evidence/<id>`,
  `G=tests/data/models/Qwen_Qwen3-0.6B-bf16/planets` and
  `F=$S/engine-build/forward`.
- Build as in [forward-pass.md](./forward-pass.md): `RUN_ID=<id> $V engine
  models/Qwen_Qwen3-0.6B-bf16.gguf`, then `cmake --build $S/engine-build -j --target
  forward`.

- **Engine.** Run `RUN_ID=<id> $V run-engine decode --tokens $G/tokens.txt`. Expect
  `exit=0`, a `generated:` line equal to `$G/greedy.txt`, and a `decode:` line. Run it with
  `--tokens /nonexistent.txt`, with a file holding `[1, 999999]`, with `--generate 5000`
  and with `--generate 18446744073709551613`: each exits 1 with `cannot open`, `the ID at
  byte 4 is outside the vocabulary of 151936`, `5013 positions are more than the 4096 this
  build's KV cache holds`, or `18446744073709551615 positions are more than the 4096 this
  build's KV cache holds` (the count saturates rather than wrapping). `--generate
  99999999999999999999999` (past SIZE_MAX) and `--generate ''` print the usage line and
  exit 2. ctest runs the first two as `engine.refuses_a_count_that_wraps` and
  `engine.refuses_a_count_past_size_max`.
- **Greedy.** Run `$F --megakernel $G/tokens.txt > $EV/mega.stdout; echo exit=$?`. Expect
  `exit=0`, and `diff <(sed -n 's/^generated: //p' $EV/mega.stdout) $G/greedy.txt` to
  print nothing.
- **Check.** Run `$F --megakernel --check $G/tokens.txt > $EV/mega-check.stdout; echo
  exit=$?`. Expect `exit=0`, nine table rows, `the megakernel's token is the reference's
  at 45 of 45 positions`, and `result: within tolerance`. `embd` is exactly 0, `kqv_out`
  is the largest at about 4e-4, and every other row is below 6e-6.
- **Check over many positions.** Run the same with `--generate 587` (600 positions, about
  25 s). Expect `600 of 600 positions` and `within tolerance`, with `kqv_out` near 1.3e-3.
  Up to 128 positions every attention warp sums at most one position, so only a longer
  run exercises the sum over several.
- **Speed.** Run `$F --megakernel --generate 128 $G/tokens.txt` three times and keep the
  `decode:` lines. Measured on the RTX 4070 Ti SUPER on 2026-11-26: 2.30 to 2.31 ms per
  step, 433 to 436 tokens/s. With `--generate 1024`: 2.40 to 2.41 ms, 414 to 416
  tokens/s. With `--generate 4000`: 2.69 ms, 372 tokens/s.
- **Sanitizers.** For each of `memcheck`, `racecheck` and `synccheck`, run
  `compute-sanitizer --tool <tool> $F --megakernel --generate 3 $G/tokens.txt >
  $EV/mega-<tool>.log 2>&1`. Expect `generated: [25, 362, 8]` and `0 errors` or `0
  hazards`. `racecheck` takes about 4 minutes; the others take seconds.
- **Other shapes.** Give each model its own `RUN_ID`. Run `RUN_ID=<id> $V craft qwen3 m
  <embd> <ff> <heads> <kv_heads> <head_dim> <layers> <vocab> [options]` (see `craft` in
  SKILL.md), then
  `RUN_ID=<id> $V engine $S/craft/m.gguf` and `cmake --build $S/engine-build -j --target
  forward`. Run `$F --megakernel --check --generate <n> $S/craft/m.gguf.tokens.txt`, and
  compare the `generated:` line of `RUN_ID=<id> $V run-engine decode --tokens
  $S/craft/m.gguf.tokens.txt --generate <n>` with that of `$F --generate <n>
  $S/craft/m.gguf.tokens.txt`, the reference pass. No source edit: the model type reads
  the shape from `model.hpp`, a block has `heads / kv_heads * head_dim` threads (the PTX's
  `.maxntid` in `megakernel.cu.o`), and the KV cache holds `MK_N_CTX` (4,096) positions or
  the `context_length` if fewer (the `positions are more than the <n>` refusal prints it). Every
  width must be a multiple of 256 and `head_dim` of 32. Each fact the grid relies on is its
  own `static_assert` in `megakernel.cu`, over a proof in `schedule.hpp`, so a shape that
  breaks one fails to build with that fact's message. Measured on 2026-11-26, after the
  model became a type:
  - `512 1536 4 2 64 2 1024`: 128 threads. Within tolerance with `--generate 700`
    (`kqv_out` rel L2 6.4e-5), and the same 700 tokens.
  - `512 1536 4 4 128 2 1024`, one query head per KV head: 128 threads. Within tolerance
    with `--generate 700` (`kqv_out` 5.9e-5), and the same 700 tokens.
  - `512 1536 16 2 64 2 1024`: 512 threads. Within tolerance with `--generate 700`
    (`kqv_out` 7.6e-7), and the same 700 tokens.
  - `512 1536 4 2 128 2 1024 ctx=2048`: 256 threads, a cache of 2,048 positions. Within
    tolerance with `--generate 2000` (`kqv_out` 4.4e-4), and the same 2,000 tokens.
  - `2560 9728 32 8 128 36 151936 sparse`, Qwen3-4B's shape: 512 threads and an `xs` of
    9,728 floats make 75,712 bytes of shared memory, past the 48 KB of `__shared__`
    variables, so its Block buffers take dynamic shared memory: one block per SM (a second
    does not fit the SM's 102,400 bytes), within the 101,376 a block may opt in to. Until
    2026-12-01 `engine` failed to build with `"the megakernel's static shared memory for
    this model is more than the 48 KB CUDA gives a block"`. Measured on 2026-12-01, compile
    only: no warning; ptxas gives the megakernel 98 registers, no spill, no stack, 0 bytes
    of static shared memory, and its PTX one `extern .shared` array; 5,264 SASS
    instructions. Not yet run on a GPU.
  - `512 4096 8 2 128 2 1024`: 512 threads and 53,984 bytes of shared memory (an `xs` of
    4,096 floats and attention's 32 KB of warp sums), so dynamic shared memory at one block
    per SM, with weights that are not zeros: the first launch with dynamic shared memory to
    check. Compile only on 2026-12-01: 91 registers, no spill, 0 bytes of static shared
    memory, 3,776 SASS instructions. Owed on a GPU: within tolerance with `--generate 700`, the same tokens from
    `run-engine decode` as from the reference pass, and the watchdog, as for "Layers of
    several formats" below.
  Measured on 2026-11-26 before the model became a type; each derives 256 threads, the
  number typed by hand then:
  - `512 1536 4 2 128 2 1024`: within tolerance with `--generate 700`, and the same 700
    tokens.
  - `512 1536 8 2 64 2 1024`: within tolerance with `--generate 700` (`kqv_out` rel L2
    1.6e-6), and the same 700 tokens. From position 512 on, `attention_merge` loads more
    partials than a block has threads: 4 query heads of up to 66 members.
  - `512 512 8 4 128 2 1024`: within tolerance with `--generate 32`, and the same 32
    tokens. Its attention width, 1,024, is wider than `ff`: the output projection's vector
    is the longest one the shared buffer `xs` holds.
  - `512 1536 4 2 128 2 1024 align=8 pad8`: `engine` fails to build with `static
    assertion failed with "general.alignment or a row's bytes is not a multiple of the
    alignment a matrix's format reads its rows at"`. BF16's row kernel loads 16-byte words,
    and every matrix starts 8 bytes past a multiple of 16.
- **Layers of several formats.** A layer's formats are its own tensors' dtypes: equal
  neighbours form a run of one kind (`Qwen3::Runs`), and the kernel runs each kind's layer
  out of line once the model has more than one kind. Run `RUN_ID=<id> $V craft qwen3 mixed 512
  1536 4 2 128 5 1024 '*@2=Q8_0' 'ffn_down@3=Q8_0'`: layers 0, 1 and 4 in BF16, layer 2 in
  Q8_0, layer 3 with `ffn_down` alone in Q8_0, so 3 kinds in 4 runs. Build it as in "Other
  shapes", with `megakernel_test`, and run `$F --megakernel --check --generate 700
  $S/craft/mixed.gguf.tokens.txt` and `ctest --test-dir $S/engine-build -R
  'Watchdog|^megakernel\.'` (with no fixture set, the `megakernel.*` tests decode
  `$S/engine-build/generated/model_tokens.txt`, 14 IDs inside this vocabulary). Expect `within
  tolerance` at every position, the same tokens from `run-engine decode` as from the
  reference pass, and the watchdog passing. Measured on
  2026-12-01, compile only: no warning; ptxas gives the megakernel 86 registers, no spill,
  no stack, 17,664 bytes of shared memory and 8,976 SASS instructions (15,160 and 110
  registers with every kind inline; 4,632 and 109 for the same shape all in BF16). Not yet
  run on a GPU.
- **Qwen3.5-9B (`qwen35`).** `/home/djamla/code/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf`:
  24 gated delta-net layers and 8 gated attention layers in 6 kinds (by dtypes) and 24 runs,
  Q4_K, Q5_K, Q6_K and Q8_0 matrices. Configure with `MODEL_GGUF` set to it in a build
  directory of its own and build `forward` and `megakernel_test`. Measured on 2026-12-02,
  compile only: no warning; ptxas gives the megakernel 142 registers, no spill, no stack, 0
  bytes of static shared memory and 88,928 bytes of dynamic shared memory at one block of 256
  threads per SM (66 blocks); 25,440 SASS instructions. Its recurrent state reaches the kernel
  through a `__device__` variable that `launch` sets, not a parameter, so qwen3's kernel keeps
  its signature and its SASS. `--megakernel --check` compares, besides `embd` and
  `result_output`, each kind's `megakernel_writes` (`src/arch/qwen35.hpp`): for a delta-net
  layer `qkv_mixed`, `z`, `beta_sigmoid`, `g`, `conv_out`, `delta_out`, `gated_norm`,
  `attn_out`, `ffn_inp`, `ffn_swiglu`, `l_out`; for an attention layer `Qcur_full`, `Kcur`,
  `Vcur`, `kqv_pregate` and `kqv_out` (both with the attention limits), and the network's
  three. Measured on 2026-12-02 with the model's own 14 IDs
  (`<build>/generated/model_tokens.txt`): `--generate 586`, 599 steps, every tensor within
  the limits (worst: `g` 5.0e-6 and `ffn_swiglu` 5.0e-6 rel L2; `kqv_out` 4.4e-4), the token
  equal at 599 of 599, largest KL 9.4e-11 nats. The recurrent state is read as zeros at
  position 0 in both decoders, so the watchdog's restart at `n_past = 0` starts a sequence:
  `megakernel_test` passed on 2026-12-02 in 355.6 s (10,000 steps, about 35 ms a step with
  the host's read-back; not a speed measurement). `compute-sanitizer --tool memcheck` on
  `--megakernel --generate 3` of those IDs: 0 errors; `--tool racecheck` on two steps of
  `[0, 17717]`: 0 hazards, in 174 s.
- **Capacity.** In a scratch copy (`git archive HEAD | tar -x -C $S/cap`), make one edit,
  then configure it for Qwen and build `engine`:
  - `sms = 1` in `Rtx4070TiSuper` (`src/config/gpu_catalogue.hpp`), configured with
    `-DMK_GPU=Rtx4070TiSuper` so the driver's 66 is not checked: `static assertion failed
    with "no blocks per SM run the megakernel: the fewest that give every KV head a block do
    not fit in the shared memory of one SM, the GPU's shared_per_sm"`. Qwen's 8 KV heads
    need 8 blocks on that SM, and more than 4 do not fit (below). The ctest
    `grid.names_the_limit_that_leaves_no_blocks_per_sm` checks the same message with g++.
  - `n_ctx = 65536` in `EngineConfig` (`src/config/config.hpp`), in place of the `std::min`:
    `"n_ctx is more positions than the model's context_length: lower n_ctx"`. Qwen's
    `context_length` is 32,768.
  - `n_ctx = 1u << 20`: that message and `"the weights, the state of a fixed size and a KV
    cache of n_ctx positions do not fit in the GPU's device memory: lower n_ctx"`. The cache
    alone would be 120 GB. Qwen has no state of a fixed size; a model whose fixed state alone
    does not fit also gets `"the weights and the state of a fixed size do not fit in the GPU's
    device memory"`.
  Measured on 2026-11-26, the `sms = 1` case and the `n_ctx = 1u << 20` case as reworded on
  2026-12-01 (each in `megakernel.cu`, compile only).
  `schedule_test` feeds each proof failing numbers, and `phases_test` a made-up model of two
  kinds of state, and one of Qwen3.5-9B's numbers in its file's 24 runs (`Qwen35.*`: 170
  barriers, 32,768 bytes a position, 52,690,944 bytes of recurrent state, 88,928 bytes of
  shared memory at one block per SM). The ctest
  `effects.refuses_a_reader_of_the_recurrent_state_in_its_update` fails to compile a reader of
  qwen35's `SsmState` in the phase that rewrites it.
- **GPU.** Configure with `-DMK_GPU=Rtx5070` and build `engine` and `forward`. Both exit 1
  on this machine with `built for the RTX 5070 (48 SMs), this GPU has 66 SMs`, after the
  `file:` line and before the upload.
- **Watchdog.** Run `$S/engine-build/megakernel_test`. Expect `[  PASSED  ] 1 test.` in
  about 27 s (measured 26.5 s, three runs on 2026-11-27). It proves that the barriers hold
  over 10,000 steps, across two restarts of the sequence and a wrap of the 32-bit barrier
  count. One step adds 22,440 to the count (170 barriers of 132 blocks). Two scratch-copy
  mutations fail it: an unsigned `*arrived < target` in `barrier()` fails at `step 5000,
  pass 2, position 904`, the wrap. Reading the cache at the step's own position (`j <= pos`
  in `attention_part`) fails at `step 4104, pass 2, position 8`.
- **Proof.** The `.stdout` files, the three sanitizer logs and the watchdog's output.

## Gotchas

- The speed falls as the context grows, because attention reads the whole KV cache: 0.10
  ms per step more for every 1,000 positions (measured between 1,037 and 4,013). Report
  the number of positions with every tokens/s figure.
- To see where a step's time goes, build scratch copies with parts switched off: `run_layer`
  without the `Ps::run(s)` call leaves the barriers, and an empty row range in the logits
  block removes the output matrix. Measured over 141 positions: 0.14 ms with neither (launch,
  read-back and barriers), 0.65 ms with the output matrix only, 1.79 ms with the layers
  only, 2.27 ms in full.
- The first step of a process also loads the kernel, so a short run reads slower per step
  than a long one would at the same context. Compare runs of the same length.
- With `--check` the `decode:` time includes uploading the reference's trace for every
  step. Never report it as the megakernel's speed.
- With `--check` both decoders follow the reference's tokens. The megakernel's own chain
  is tested by the run without `--check`.
- `kqv_out` differs more than the other tensors because K and V are rounded to BF16 on
  their way into the cache. A sum in another order can move a value across a rounding
  boundary, which changes one cache entry by one BF16 step. With an F32 cache
  (`EngineConfig::Kv = KvF32`, in a scratch copy) `kqv_out` is at 3.7e-6.
- The grid is 132 blocks (`EngineConfig::preferred_blocks_per_sm` is 2, on 66 SMs) of 256
  threads for Qwen3-0.6B, and every barrier waits for all of them. The threads come from the
  model, so the preference was measured with 256 threads only. `Grid` (`phases.hpp`) derives
  1 to 4 blocks per SM for Qwen3-0.6B on this card: five blocks of 23,408 bytes plus 1,024
  reserved each are 122,160, above the SM's 102,400. A preference outside the range runs at
  its nearer end (see Capacity for an empty range). `Megakernel::make` still fails with
  `the GPU cannot keep the whole grid resident` if the device cannot run that many blocks
  per SM at once, and with `its static shared memory is not the sum of the Block buffers its
  phases declare in phases.hpp` if a `__shared__` buffer was added without declaring it (or,
  for a step past 48 KB, whose Block buffers are dynamic shared memory, with `it has static
  shared memory besides the dynamic shared memory that holds the Block buffers its phases
  declare`). A barrier
  that waits about a second gives up, and the step fails with `a barrier gave up waiting
  for the rest of the grid`.
- `--megakernel` and `--compare` cannot be combined. Compare the megakernel with the
  reference pass, and the reference pass with llama.cpp.

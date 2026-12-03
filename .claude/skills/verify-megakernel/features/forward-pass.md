# Forward pass

A user runs `forward <tokens.txt>` and gets the token IDs that the reference CUDA forward
pass generates greedily after the prompt. With `--compare <dump-dir>` it also checks every
intermediate tensor and the logits against a dump that `tools/reference/run.sh` made with
llama.cpp, prints the worst difference per tensor name, and exits 1 when a limit is
exceeded. The target exists only when `MODEL_GGUF` is a `qwen3` or a `qwen35` model.

## Sub-features

- `fwd-greedy`: for `tests/data/models/Qwen_Qwen3-0.6B-bf16/planets/tokens.txt`, the
  `generated:` line equals `greedy.txt` next to it, which is llama.cpp's greedy output.
- `fwd-fixtures`: the tests that read stored values (`engine.generates_the_reference_tokens`,
  `forward.*`) are registered only when a set in `tests/data/models/` names the configured
  file's header hash, behind `fixtures.belong_to_the_model`. The configure prints
  `Test fixtures for this model: <dir>` or `No test fixtures name header hash 0x...`; any
  other model with a decoder still gets every other test.
- `fwd-compare`: `--compare <dump>` decodes in exact arithmetic and compares as it runs: 20
  tensor names for the 14 prompt positions, and the logits for all 45 positions. Limits:
  rel L2 5e-2, 1-cosine 1e-3, KL 1e-3 nats, and equal top-1 tokens.
- `fwd-per-op`: `--compare <dump> --per-op` recomputes each op on the dump's operands, with
  llama.cpp's CPU rounding reproduced, for the 14 prompt positions. Limits: rel L2 5e-4,
  1-cosine 1e-7, KL 1e-9 nats.
- `fwd-deterministic`: two runs print the same lines, apart from the `decode:` timing.
- `fwd-arch-gate`: configuring for a GGUF whose `general.architecture` is neither `qwen3`
  nor `qwen35`
  prints `No forward pass for this architecture` and builds the engine without `forward`.
  A qwen3 file gets `forward` wherever the key is in the file (see `build-arch` in
  [build-integration.md](./build-integration.md)).
- `fwd-errors`: bad arguments print the usage line and exit 2. An unreadable token file, an
  ID outside the vocabulary, a file without IDs, a missing or wrong-size dump tensor, a
  wrong model file, and more positions than the build's KV cache holds each print one line
  that names the problem, and exit 1.
- `fwd-memcheck`: `compute-sanitizer --tool memcheck` on `forward` reports 0 errors.
- `fwd-formats`: each format reads a real file's weights as gguf-py dequantizes them, bit
  for bit, and a Q8_0 Qwen3-0.6B builds `forward` with no source edit.

## How to get to it (user POV)

- Configure with `-DMODEL_GGUF=$PWD/models/Qwen_Qwen3-0.6B-bf16.gguf` and build. Run
  `<dir>/forward tests/data/models/Qwen_Qwen3-0.6B-bf16/planets/tokens.txt`.
- `--generate <n>` sets how many tokens to generate (default 32). `--model <gguf>` loads
  another path; it must be the file the build was configured with.
- For `--compare`, first run `tools/reference/run.sh`. The dump is then in
  `~/.cache/megakernel/reference/b12200/Qwen_Qwen3-0.6B-bf16/planets`.
- With the model's fixture set and its dump present at configure time, ctest runs both
  comparisons as
  `forward.each_op_matches_llama` and `forward.exact_stays_close_to_llama`.

## Driving it with verify.sh

Preconditions:

- Doctor passes, the Qwen model is present, and a CUDA GPU is visible to `nvidia-smi`.
- The reference dump exists: `tools/reference/run.sh` exits 0 (see
  [reference-dumps.md](./reference-dumps.md)). Without it, report `fwd-compare` and
  `fwd-per-op` as skipped.
- `S=${TMPDIR:-/tmp}/megakernel-verify/<id>`, `EV=build/verify-evidence/<id>`,
  `R=~/.cache/megakernel/reference/b12200/Qwen_Qwen3-0.6B-bf16/planets`,
  `G=tests/data/models/Qwen_Qwen3-0.6B-bf16/planets` and
  `F=$S/engine-build/forward`.

- **Build.** Run `RUN_ID=<id> $V engine models/Qwen_Qwen3-0.6B-bf16.gguf`, then
  `cmake --build $S/engine-build -j --target forward > $EV/forward.build.log 2>&1`. Expect
  exit 0 and no `warning` in the log. `engine.configure.log` has
  `MODEL_GGUF architecture: 'qwen3'`.
- **Greedy.** Run `$F $G/tokens.txt > $EV/greedy.stdout; echo exit=$?`. Expect `exit=0`
  and a `generated:` line whose list equals `$G/greedy.txt`:
  `diff <(sed -n 's/^generated: //p' $EV/greedy.stdout) $G/greedy.txt` prints nothing.
- **Compare as it runs.** Run `$F --compare $R $G/tokens.txt > $EV/compare.stdout; echo
  exit=$?`. Expect `exit=0`, 20 table rows, `top-1 agrees at 45 of 45 positions`, and
  `result: within tolerance`. Measured worst values, with the engine's BF16 cache: rel L2
  3.0e-2, 1-cosine 3.7e-4, KL 3.0e-4.
- **Compare op by op.** Run `$F --compare $R --per-op $G/tokens.txt > $EV/per-op.stdout;
  echo exit=$?`. Expect `exit=0` and `result: within tolerance`. `embd`, `Qcur_rope`,
  `Kcur_rope`, `ffn_inp` and `l_out` are exactly 0. `kqv_out` is the largest at about
  1e-4. Every other row is below 3e-6.
- **Deterministic.** Run the compare command again into `$EV/compare.2.stdout`. Expect
  `diff <(grep -v '^decode:' $EV/compare.stdout) <(grep -v '^decode:' $EV/compare.2.stdout)`
  to print nothing.
- **The comparison catches a bug.** Copy the repo's tracked files to `$S/mut` with
  `git archive HEAD | tar -x -C $S/mut`, change `kNormEps` in `$S/mut/src/reference/forward.cu` to
  `1e-5f`, and build `forward` from that copy. Expect `--per-op` to exit 1 with
  `attn_norm` near 9e-3. Expect the comparison without `--per-op` to exit 0: this bug is
  smaller than llama.cpp's own rounding. Never edit the checkout itself for this.
- **Errors.** Run each of these with `; echo exit=$?`, stderr into `$EV/errors.log`:
  - `$F` gives the usage line and `exit=2`.
  - `$F --per-op $G/tokens.txt` gives the usage line and `exit=2`: `--per-op` needs
    `--compare`.
  - `$F /nonexistent.txt` gives `cannot open` and `exit=1`.
  - A file holding `[1, 2, 999999]` gives `the ID at byte 7 is outside the vocabulary of
    151936` and `exit=1`.
  - `$F --compare /nonexistent $G/tokens.txt` gives `/nonexistent/pos000/embd.bin: cannot
    read` and `exit=1`.
  - `$F --model tests/data/toy.gguf $G/tokens.txt` gives the engine's size-mismatch line
    and `exit=1`.
  - `$F --generate 5000 $G/tokens.txt` gives `5013 positions are more than the 4096 this
    build's KV cache holds` and `exit=1`.
  - `$F --generate 18446744073709551613 $G/tokens.txt`, with and without `--megakernel`,
    gives `18446744073709551615 positions are more than the 4096 this build's KV cache
    holds` and `exit=1`: the count saturates rather than wrapping.
  - `$F --generate 99999999999999999999999 $G/tokens.txt` (past SIZE_MAX) and `$F
    --generate '' $G/tokens.txt` give the usage line and `exit=2`.
- **Memcheck.** Run `compute-sanitizer --tool memcheck $F --generate 3 $G/tokens.txt >
  $EV/memcheck.log 2>&1`. Expect `generated: [25, 362, 8]` and `ERROR SUMMARY: 0 errors`.
  It takes about 15 s.
- **Toy has no forward pass.** In a run of its own, `RUN_ID=<id2> $V engine
  $S2/toy-copy.gguf`. Expect `No forward pass for this architecture` in
  `engine.configure.log`, and `cmake --build $S2/engine-build --target forward` to fail
  with `No rule to make target`.
- **Formats.** Needs no GPU. Run `RUN_ID=<id> $V dequant models/Qwen3-0.6B-Q8_0.gguf
  token_embd.weight blk.0.attn_q.weight blk.13.ffn_gate.weight blk.27.ffn_down.weight`.
  It compiles `scripts/dequant_probe.cpp` once per dtype and reads each tensor's rows (the
  first and last 2,048 of a larger one) through its format's `weight()`. Expect one line
  per tensor ending `0 differ`, and exit 0. Evidence: `dequant.txt`. The K-quant formats
  the same way, on `/home/djamla/code/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf`: Q4_K
  `token_embd.weight blk.0.ffn_gate.weight blk.3.attn_q.weight blk.31.ffn_up.weight`; Q5_K
  `blk.0.attn_qkv.weight blk.13.ssm_out.weight blk.30.attn_qkv.weight`; Q6_K
  `output.weight blk.0.ffn_down.weight blk.3.attn_v.weight blk.31.ffn_down.weight`.
- **A Q8_0 model.** In a run of its own, `RUN_ID=<id3> $V engine
  models/Qwen3-0.6B-Q8_0.gguf`, then build `forward` and `megakernel_test` in
  `$S3/engine-build` as above. Expect `No test fixtures name header hash 0x9ad7d8fbb057aacf`
  in `engine.configure.log`, then `Tests decode the model's own token IDs:
  .../generated/model_tokens.txt`, which holds `[0, 10831, 21663, ..., 140811]` (14 of its
  normal tokens), no warning in the build, and with a GPU `ctest --test-dir
  $S3/engine-build -R '^(megakernel|engine)\.|Watchdog|WeightsTest|VerifiedDevice'` passing.
- **Proof.** The `.stdout` files, `forward.build.log`, `errors.log`, `memcheck.log` and
  `dequant.txt`.

## Gotchas

- The pass is a correctness reference, not the engine's decode path. It takes about 32 ms
  per step, against about 2.6 ms for llama.cpp's CUDA backend. Never report its speed as
  the engine's.
- Without `--per-op` the differences are llama.cpp's, not the pass's. llama.cpp's CPU
  backend rounds a vector to BF16 before every BF16 matrix product, rounds Q to F16, and
  sums attention in F16. One such product differs by up to 6e-3 from the exact one, and
  the differences grow over 28 layers. So that comparison cannot see a bug smaller than
  about 1e-2. Use `--per-op` to judge an op.
- With `--per-op` the logits always agree, because they are computed from the dump's own
  `result_norm`. Top-1 agreement means something only without `--per-op`.
- `--per-op` stops after the prompt, since a dump has the layers of the prompt's positions
  only. It prints `1 to generate` whatever `--generate` says.
- Top-1 agreement is not guaranteed for other prompts. On `planets` the largest logit
  difference is 0.16 and the smallest gap between llama.cpp's best two tokens is 0.13.
- CMake reads `general.architecture` with the project's reader at configure time, and
  builds the decoders for the `ArchModel` that `src/arch/<architecture>.hpp` names: `Qwen3`
  (`src/arch/qwen3.hpp`) for `qwen3`, `Qwen35` (`src/arch/qwen35.hpp`) for `qwen35`. A stale
  configure cannot build the wrong pass: each header has a `static_assert` on the architecture.
- A qwen35 layer is a gated delta net or a gated attention, each one kernel an op in
  `forward.cu` (`delta_net_layer`, `gated_attention_layer`), written apart from the
  megakernel's bodies. Its recurrent state (`Decoder::conv_state`, `ssm_state`) is read as zeros
  at position 0, as the KV cache is not read there, so `n_past = 0` starts a sequence over.
- On Qwen3.5-9B Q4_K_M (its fixture set, its dump; 2026-12-02) `--per-op` is OUTSIDE
  TOLERANCE, as row H1 of `docs/QWEN35.md` expects: every op but a quantized mat-vec is
  within 2.4e-6 rel L2 of llama.cpp (the delta rule 4.3e-7, RoPE exact, attention 1.2e-4),
  and every quantized mat-vec 1.9e-2 to 9.3e-2, because llama.cpp's CPU quantizes the vector
  to Q8_K first and `LlamaCpuConfig` does not yet. `--compare` without `--per-op` carries that
  through the layers (up to 0.15 rel L2) and its chain parts from llama.cpp's at position 31,
  where the dump's best two logits are 0.028 apart.
- The ctest entries are added only when the dump exists at configure time. After creating
  the dump, rerun `cmake`.
- A matrix is read in the format its dtype selects (`src/config/weight_format.hpp`), layer
  by layer: layers whose matrices' dtypes differ are of different kinds, and the pass reads
  each layer through its own. BF16, Q8_0, Q4_K, Q5_K and Q6_K are the formats, listed in
  `src/config/formats.hpp`. A model with a matrix in
  another dtype, or whose norm weights are not F32, fails a `static_assert`, and every
  message names its tensor. A matrix in another dtype stops at `no weight format is
  registered for this GGUF dtype` (the dtype is in the instantiation the compiler prints),
  followed by `<tensor>: no weight format is registered for its dtype`.
- `--per-op` reproduces llama.cpp's CPU rounding for BF16 matrices only. For a Q8_0 matrix
  llama.cpp quantizes the vector to Q8_0 blocks first, and for a K-quant matrix to Q8_K
  blocks, which the pass does not do yet.
- A file with tied output weights has no `output.weight`; `Qwen3::output` is then
  `token_embd.weight`, chosen at compile time. Measured on 2026-12-01: a copy of the BF16
  file without `output.weight` (the two held the same bytes) passes ctest and generates the
  same 8 tokens for `planets`.
- The KV cache holds 4,096 positions, or the model's `context_length` if that is fewer:
  `EngineConfig<Model, Gpu>::n_ctx`. The 4,096 is CMake's `MK_N_CTX`. The `positions are more than the <n>` errors print it.

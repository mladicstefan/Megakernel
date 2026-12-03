# Reference dumps

A user runs `tools/reference/run.sh` and gets llama.cpp's per-layer intermediate tensors
and logits for a committed prompt, one `llama_decode` call per token, as F32 `.bin` files
with a `manifest.json`. The script builds llama.cpp at a pinned tag on first use, checks
every file against the checksums committed in the model's fixture set,
`tests/data/models/<model>/<prompt-id>/` (`<model>` is the GGUF's name without `.gguf`), and
checks that the dump's greedy chain equals `llama-simple`'s output. Phases C and E compare
their tensors with these files. The prompt's text, `tests/data/prompts/<prompt-id>/prompt.txt`,
is every model's; its token IDs, `tokens.txt` in the fixture set, are the model's. The nodes
`ref-dump` records are its architecture's, from the list `tools/reference/dump.cpp` has for it.

## Sub-features

- `ref-build`: `tools/reference/build.sh` clones llama.cpp `b12200` into
  `~/.cache/megakernel/llama.cpp-b12200`, builds `ref-dump`, `llama-simple` and
  `llama-tokenize` (CPU only) in `build-ref-<12 hex digits>`, one directory per checkout
  (a worktree's first run builds llama.cpp again), and prints their paths. A second run
  prints `ninja: no work to do.` and the same four paths.
- `ref-tokens`: `llama-tokenize` on `prompt.txt` gives exactly the fixture set's
  `tokens.txt` (14 IDs, no BOS, no chat template).
- `ref-arch`: `ref-dump` refuses a file whose architecture has no list, by name, before
  llama.cpp loads it: `error: <file>: ref-dump has no node names for architecture 'toy' (it
  has qwen3, qwen35)`, exit 1.
- `ref-dump`: 6737 tensors: 479 per prompt position (17 per layer × 28, plus `embd`,
  `result_norm` and `result_output`) for positions 0 to 13, and `result_output` alone for
  the 31 generated positions 14 to 44. All values are finite, and every file size matches
  its shape.
- `ref-checksums`: every sha256 equals the committed `manifest.json`. A second run gives
  a byte-identical `manifest.json`.
- `ref-greedy`: the 32 argmax tokens equal `greedy.txt`, which holds `llama-simple`'s
  greedy output re-tokenized, and decode to the same text.

## How to get to it (user POV)

- From the repo root, run `tools/reference/run.sh` (prompt `planets`) or
  `tools/reference/run.sh <prompt-id>`. It needs network access the first time only.
- The dump lands in `~/.cache/megakernel/reference/b12200/<model>/<prompt-id>/`:
  `pos<PPP>/blk<LL>.<name>.bin`, `pos<PPP>/<name>.bin` for the global tensors, and
  `manifest.json`.
- `MODEL=<file>` overrides the GGUF. The default is `models/Qwen_Qwen3-0.6B-bf16.gguf`
  in the main checkout, so it works from a worktree too.
- `run.sh <prompt-id> --update` rewrites the set's `tokens.txt`, `manifest.json` and
  `greedy.txt`.
  To add a prompt, create `tests/data/prompts/<id>/prompt.txt` and run with `--update`.
  For a model with no fixture set, `--update` creates it; the build then finds it once its
  `header_hash.txt` holds what `gguf_architecture --header-hash <gguf>` prints (`run.sh`
  says so in a `note:` line). Without `--update` such a model is one `error:` line.

## Driving it with verify.sh

There is no `verify.sh` subcommand: `run.sh` is already one command that prints every
check. Keep its output as evidence.

Preconditions:

- `models/Qwen_Qwen3-0.6B-bf16.gguf` exists in the main checkout (doctor shows
  `ok Qwen model present`). Without it, report this feature as skipped.
- `E=build/verify-evidence/<id>`, and `mkdir -p $E`.

- **Build.** Run `tools/reference/build.sh > $E/ref-build.stdout`. On a warm cache, expect
  exit 0 in well under a second, `ninja: no work to do.` on stderr, and four lines naming
  `llama.cpp:`, `ref-dump:`, `llama-simple:` and `llama-tokenize:`. A cold cache clones
  and builds for about 2 minutes on 16 threads.
- **Run.** Run `tools/reference/run.sh > $E/ref-run.log; echo exit=$?`. Expect `exit=0`
  and these lines:
  - `tokens: match tokens.txt ([785, 32875, ...])`
  - `dump: <ms> ms, tensors: 6737`
  - `tensors: 6737, all sizes match their shapes, all values finite`
  - `checksums: all 6737 match .../manifest.json`
  - `greedy: llama-simple:` and `greedy: ref-dump:` with the same 32 IDs, starting
    `[25, 362, 8, 43562`
  - `greedy: match greedy.txt (32 tokens), same text: : A) Mercury, Venus, Earth, ...`
  - `dump dir: ... (70M)`
- **Unknown architecture.** Run `<ref-dump> tests/data/toy.gguf
  tests/data/models/Qwen_Qwen3-0.6B-bf16/planets/tokens.txt $E/refused`, with `<ref-dump>`
  the path `build.sh` prints. Expect `exit=1` and the `ref-arch` line.
- **Rerun is identical.** Copy
  `~/.cache/megakernel/reference/b12200/Qwen_Qwen3-0.6B-bf16/planets/manifest.json` to
  `$E/manifest.1.json`, run `run.sh` again, and `cmp` the new manifest with it. Expect no
  output.
- **The check catches a change.** Copy the dump directory to `$S/mut`, overwrite one byte
  of `$S/mut/pos005/blk13.Kcur_rope.bin` with `dd ... conv=notrunc`, and run
  `python3 -I tools/reference/check.py $S/mut
  tests/data/models/Qwen_Qwen3-0.6B-bf16/planets/manifest.json`.
  Expect exit 1 and `checksums: 1 of 6737 tensors differ`. Never mutate the cache dump
  itself.

## Gotchas

- `run.sh` never needs the repo's CMake build, and the repo build never needs llama.cpp.
  `tools/reference/CMakeLists.txt` is a separate project that `build.sh` configures.
- `tensors[].dtype` is the type of the graph node, which is `f32` for every dumped tensor.
  The weights are BF16. The KV cache is F16 (llama.cpp's default, set explicitly in
  `dump.cpp`), so attention reads K and V rounded to F16, while `Kcur_rope` and `Vcur` are
  the F32 values before that rounding.
- llama.cpp names three nodes `Qcur-<layer>` (the matmul, its reshape, the RoPE output).
  The dump picks them by op and calls them `Qcur` and `Qcur_rope`. The output projection
  is unnamed in llama.cpp; the dump calls it `attn_out`. `ref-dump` exits non-zero if a
  step captures more or fewer than 479 tensors, which catches a renamed node after a tag
  bump.
- An architecture's entry in `dump.cpp` picks each layer's list, since a hybrid model's
  layers are of several kinds (qwen35's `attn_output` is the delta rule's output in one kind
  and `wo`'s product in the other). Adding an architecture is one entry and its lists.
- `ref-dump` takes contiguous nodes only and exits on any other. A list names a whole
  tensor, never a view: qwen35's `q_conv`, `k_conv` and `v_conv` are views of
  `conv_output_silu`, so its list names that (`conv_out`), and q and k after their L2 norm
  (`q_conv_predelta`, `k_conv_predelta`: `q_normed`, `k_normed`).
- **Qwen3.5-9B (`qwen35`).** `MODEL=/home/djamla/code/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf
  tools/reference/run.sh planets` (fixture set `tests/data/models/Qwen3.5-9B-Q4_K_M/`).
  Measured on 2026-12-02: tokens `[760, 31784, 314, 279, 12570, 1785, 11, 303, 1906, 494,
  279, 7806, 11, 513]`; 8,809 tensors (627 per prompt position: 20 per delta-net layer x 24,
  18 per attention layer x 8, and 3 outside), 13.6 s, 210 MB. A layer's list follows
  `qwen35.full_attention_interval`, as llama.cpp's graph does; the embedding is
  `model.input_embed` there. `run.sh` then reports `greedy: MISMATCH`, and exits 1: the two
  chains agree on 18 generated tokens and part at the 19th (position 31), where ref-dump's
  best two logits are 0.028 apart (74926 against 1061). `llama-simple` prefills with
  llama.cpp's chunked delta-net kernel, ref-dump one token at a time with its autoregressive
  one, and they round apart. `greedy.txt` holds `llama-simple`'s, as for every model; the
  engine's test reads its first 8.
- The dump doesn't depend on the thread count: 1, 4, 8 and 16 threads gave identical files.
  `threads` in the manifest is still 8, so a thread change shows up as a manifest
  difference.
- `n_ctx` in the manifest is 256: llama.cpp pads the requested 45 up to 256.
- `llama-simple` prefills the prompt as one batch, while `ref-dump` decodes it one token
  at a time. The greedy tokens still agree for `planets`. A new prompt could diverge on a
  near tie; check the logit margin at that position before calling it a bug.
- `llama-simple` ends its output with a newline. The script strips it before
  re-tokenizing, because `",\n"` is one token (345), not `","` (11).
- `du` is aliased to `sudo du` in the user's shell, so use `command du`.
- Changing `LLAMA_TAG` in `build.sh` means a new cache directory and new checksums: rerun
  with `--update` and explain every difference in the commit.

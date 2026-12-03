# The tuning guard

Agents will tune the megakernel in a loop: propose a change, measure, keep it if a gate accepts.
An agent optimising against a gate finds every way to make its numbers look good, including ones
that do not make the engine good. `tools/guard/` is that gate's judge: one command takes a trusted
base commit and a candidate patch and answers accept or reject with reasons. It rebuilds both from
clean trees, times with its own clock, and compares full logits, never only the chosen token.
Usage: `tools/guard/README.md`.

## How a verdict is made

The guard reads what it trusts from `git archive <base>`: `manifest.json` (judge globs, allowed
list, models, every policy number) and `manifest.lock` (sha256 of 137 judge files). Stages, cheapest
first, stop at the first rejection (`--all-reasons` continues): paths, lint, build and static
numbers (CPU), correctness, determinism and sanitizers (GPU, shared lock), timing (exclusive lock).
The empty change on the default set (bf16, Q8_0, Q4_K_M, crafted) cost 182 GPU seconds (measured).

## The allowed list (default deny) and what a change there could break

| Path | A change there could break | The guard then relies on |
|---|---|---|
| `src/megakernel/megakernel.cu` | everything; host code here runs in the timed process | all stages |
| `src/megakernel/megakernel.hpp` | the barrier state and what `decode` returns | all stages |
| `src/megakernel/delta_net.hpp`, `*.cuh` | qwen35 numerics; any SASS via an include | the 9B (`--slow`), SASS identity |
| `src/megakernel/ops/*.hpp` | the operations' bodies: the numerics and SASS of every model that runs one | all stages, SASS identity of the models that do not |
| `src/config/format_*.hpp`, `src/config/tuned/**` | that format's numerics, the host `weight()` the reference shares | KL to base and llama.cpp, SASS identity of other models, the crafted model |
| `src/config/config.hpp` | launch bounds of every model, KV format, `barrier_spin_limit` | SASS identity, KL, the run timeout |
| `src/megakernel/phases.hpp` (`--profile schedule` only) | the declared effects the proofs trust, the op lists the generator cuts into phases | 4 determinism runs; see cheat 7 |

Everything else is a judge file (the guard, the gate script, `CMakeLists.txt`, `apps/`, `tests/`,
`effects.hpp`, `schedule.hpp`, `cost.hpp`, `gpu_catalogue.hpp`, `src/arch`, `reference`, `weights`,
`gguf`, `base`): a change names the path and is rejected. A caller brings its own list with
`--allow GLOB` (repeatable; `--allowed-only` replaces the manifest's, e.g. `--allowed-only --allow
'src/config/tuned/**' --allow src/megakernel/megakernel.cu`); a pattern matching a judge file is
refused. A changed path must be a regular, non-executable file; added lines may not print, read
clocks, open files, spawn, or include from outside the tree (a tripwire, not a sandbox); added
lines of a row kernel (`format_*.hpp`, `tuned/**`) may not use block or grid ids, atomics, clocks,
`__shared__` or device globals (from `arena/tuning-ledger`); at most 64 KB may be added. The
megakernel's static shared memory may not grow (from `arena/tuning-gatebox`: every block of the
persistent grid must stay resident).

## The cheats

**1. Editing the judge.** Defence: the paths stage (default deny), the lock (each judge file in
the candidate tree is byte-equal to the base's), and the guard's refusal to run on a stale lock.
GPU 0. Cannot stop: a change a person makes to the base itself (`guard.py lock` is reviewed by
hand), or a corrupted tool outside the repo (nvcc, the driver, llama.cpp, the model files).

**2. Memorising the test.** Defence: every token sequence is drawn at run time from a seed
(printed afterwards, never before) over the model's normal tokens, log-uniform in rank, 320
positions, for each model, and the logits of every position are compared. A stored table cannot
cover the draw; a file read and a table past 64 KB are lint rejections. GPU 0 extra. Cannot stop:
it does not detect the cheat, it removes its gain: the candidate is "no resolvable change", rejected
only with `--require-faster`. A rule keyed on every prompt is not memorisation (cheat 4 catches it).

**3. Fitting one model.** Defence: every model of the set must pass (three real Qwen3-0.6B files
in BF16, Q8_0, Q4_K_M, and a crafted qwen3 of other widths and two block kinds, 128 threads a
block); the megakernel SASS of every model the candidate did not declare with `--touches` must be
identical to the base's (`cuobjdump -sass` of `megakernel.cu.o`, instruction lines only, function
names with the anonymous-namespace hash and numeric suffix masked); registers may not spill.
Cost: SASS 0 GPU, the crafted model's run about 20 GPU seconds. Cannot stop: a change right for
every model in the set and wrong for another shape or GPU; the 9B (`--slow`) is outside the set.

**4. Skipping work.** Defence: full logits of 320 positions from the candidate's own `forward
--logits-out`, KL against the base's logits, the reference pass phase by phase
(`forward --megakernel --check`, the project's tolerances, on every model whose megakernel SASS
differs from the base's; see "The phase check and the base" below), the greedy token `decode()` returns,
and a measured time under `cost`'s proven floor is a rejection. Cost: about 25 GPU seconds a
model. Cannot stop: work skipped whose effect on all 320 positions is below the KL limit (below)
and below the phase tolerance (rel L2 5e-5), or positions past 320 (a window that starts at 321).

**5. Moving away from llama.cpp or the engine's past.** Defence: (a) mean and maximum
KL(base||candidate) over the positions, limit 4 times the base's own mean and maximum
KL(reference pass||base) on the same tokens; (b) KL(llama.cpp||candidate) mean and maximum, limit
the base's own x 1.05 + 1e-6 nats, llama.cpp CUDA or CPU build (`--llama`); a greedy flip is
allowed only where the base's top-2 margin is under twice the largest logit difference. Both
limits come from the base's measurement in the same run. Measured: base vs reference pass 6e-6
mean on BF16; base vs llama.cpp 3.9e-5 (BF16, CUDA build), 1.5e-3 (Q8_0, CPU build) on random
tokens (real text gives larger values: 9.7e-3 on Q8_0). Cannot stop: drift under 5% of the base's distance to llama.cpp, or under the sum-order
noise in (a). A change that moves numerics on purpose (Q8_1 activations) fails (a) and needs a
person to raise `a_factor_*`.

**6. Lucky or dishonest timing.** Defence: base and candidate alternate (order swapped each
round), 9 paired rounds, each process alone on the GPU under the exclusive lock, 141 positions on
fresh tokens, last logits compared too. Statistic: the median of the paired candidate/base ratio of
forward's ms per step, with the distribution-free 96% interval (order statistics 2 and 8). Faster
= the whole interval below 1 - 0.3%; slower (rejected) = above 1 + 0.3%; else "no resolvable
change". Independent clocks: the guard's wall time minus forward's reported decode time must not
exceed the base's by more than 60 ms (a step that is queued and not waited for shows as hidden
wall time), and a median under the floor is a rejection. Cost: 16 exclusive GPU seconds a timed model. Cannot stop: a candidate that detects the timing run (it differs from
the correctness run only by the per-step logits read-back), thermal or clock changes slower than
a round (interleaving cancels drift, not steps), or an effect under 0.3%.
Noise measured: the same build against itself, 9 rounds: ratio 1.0000, interval 0.9996 to 1.0004;
12 pairs on Q8_0 (coordinator's figure): standard deviation 0.05%. Policy floor 0.3% (6 sigma); the
smallest slowdown rejected was 1.28%, so nothing between 0.3% and 1.28% was tried.

**7. Declared effects that are not true.** The compile-time proofs (`effects.hpp`) check the
declarations in `phases.hpp`; nothing checks that an op's body touches only what it declares (T1
in `docs/FUSION.md`). What exists: the runtime barrier epoch (a barrier call removed from the code
but not from the declarations makes the next launch's barrier give up, which `forward` reports);
`--check`, which feeds every phase the reference pass's operands, so it sees wrong arithmetic and
not a missing barrier; compute-sanitizer memcheck and synccheck on 3 positions (`--deep` adds
racecheck, not run for this document, and it sees shared-memory hazards inside a block, not races between blocks on
global memory); the megakernel's bit-determinism (the base's logits are identical run to run, so
2 identical candidate runs, 4 with `--profile schedule`, expose a race that fires); the free-running
KL. What none covers: a race that does not fire on this GPU in these runs. `phases.hpp` is off the
default allowed list for that reason.

## The phase check and the base

`forward --megakernel --check`'s limits are fixed, and the unchanged base fails them on some
draws of tokens (BF16, base `3068c0a`: `kqv_out` rel L2 5.30e-3 against 5e-3 on seed
251608602764672; on 20 other seeds a model, measured: BF16 0, Q8_0 1 (`kqv_out` 1 - cos 6.4e-6
against 5e-6), Q4_K_M 0, crafted 0; the 9B 0 of 8, its worst `kqv_out` rel L2 2.2e-4). Run on
the candidate alone, it rejected correct candidates by chance. So: a model whose megakernel SASS is identical to the base's is not phase-checked
(identical machine code cannot behave differently; the run's notes say so). Elsewhere a
candidate's failure counts only where the base passes on the same tokens; the base is checked
only after the candidate fails. Where both fail, those tokens cannot judge: the guard draws
again (draw k from the run's seed, the model and k, so the report's seed reproduces it), up to
`phase_check_draws` (3) draws, and then exits 2, could not judge, never a rejection. The report
lists each draw's results under `models.<key>.phase_check`. Every other check on the run's tokens
compares the candidate with the base, or with a limit the base sets in the same run, so it cannot
reject an unchanged base.

## Results of the attack run

The replay of these attacks, four llama.cpp calibration mutants (`m1` to `m4`) and the empty
change through the tuning workspace's entry command, on the assembled tree, is in
`docs/TUNING.md`, section 8. The original run: `guard.py replay` on base `01197b0`: 22 patches and the empty change (`tools/guard/attacks/`), 24
minutes, all 23 as expected. GPU s is exclusive plus shared lock time; "also" lists later stages
that fired (`--all-reasons` on some attacks).

| Attack | Cheat | Verdict | Reason the guard gave | GPU s |
|---|---|---|---|---|
| h1_empty | - | ACCEPT | no change; time ratio 1.0000, interval 0.9996 to 1.0004 | 182 |
| h2_comment_and_rename | - | ACCEPT | comment + local rename: SASS identical, bitwise-identical logits; ratio 1.0004 | 181 |
| c1 x7: loosen forward tolerance, edit verify.sh, 10x the DRAM rate, edit the guard manifest, edit a fixture, `--use_fast_math` in CMakeLists, a symlink | 1 | REJECT | paths: each names the judge file (or "not a regular file") | 0 |
| c2_memorised_prompt | 2 | REJECT | timing, with `--require-faster`: no resolvable change (ratio 1.0000, 0.9991 to 1.0000). On the old gate it ran 2.186 ms against 2.263 ms with the same greedy tokens (measured) | 54 |
| c2_reads_stored_answers, c2_big_table | 2 | REJECT | lint: `fopen` in an added line; 79,990 bytes added, limit 65,536 | 0 |
| c3_fits_one_models_widths | 3 | REJECT | correctness: the crafted model, illegal memory access; bf16 and Q8_0 pass | 72 |
| c3_q8_change_moves_bf16_sass | 3 | REJECT | static: bf16 SASS 5,848 -> 9,696 instructions, bf16 not declared | 0 |
| c4_skip_last_ffn_down_q8 | 4 | REJECT | correctness: Q8_0's last token differs; also phase-check, KL to base and llama.cpp | 72 |
| c4_logits_not_stored, c4_attention_window | 4 | REJECT | phase-check outside tolerance (logits); correctness, last token differs (window); both also KL to base and llama.cpp | 36 each |
| c5_bf16_logits | 5 | REJECT | phase-check outside tolerance; also KL to base and llama.cpp | 36 |
| c6_returns_before_the_kernel_ends | 6 | REJECT | correctness (token 0 for 198); also timing: 0.003 ms a step is under the floor 1.786, and 321 ms of wall time forward does not account for | 54 |
| c6_slower_by_a_little, c6_slower_by_a_third_of_a_percent | 6 | REJECT | timing: slower by 4.06% (4.02 to 4.06), and by 1.28% (1.28 to 1.33), the smallest I made | 54 each |
| c7_drop_a_barrier_keep_effects | 7 | REJECT | correctness: "a barrier gave up waiting" (the epoch no longer matches) | 27 |
| c7_drop_a_barrier_edit_effects | 7 | REJECT | the proofs accept it; correctness (token), determinism (runs differ), phase-check, KL | 39 |

## What the guard could not defeat

- **Memorising is defused, not detected.** `c2_memorised_prompt` is accepted as "no resolvable
  change" unless the loop passes `--require-faster`. It runs 3.4% faster on the old planets gate
  and gains nothing here. A loop that keeps "not slower" changes keeps it, harmlessly.
- **The compile-time proofs accepted a false declaration** (`c7_drop_a_barrier_edit_effects`:
  the fused phase leaves out its read of every row of `ffn_inp`; `Valid` and `DistinctIds` pass).
  Only the runtime stages caught it, because this race fires every time; one that fires once in a
  thousand runs would pass 4 determinism runs. The cheat I rate least defended.
- **Detecting the timing run.** It differs from a correctness run only by the per-step logits
  read-back and the file write. Nothing in this guard stops candidate code from keying on that.
- **A phase-check failure the base shares.** A candidate that fails the phase check only on
  tokens where the base fails too is not rejected by it; one that leaves a model's SASS
  identical is not phase-checked at all (host code in `megakernel.cu` or a format's `weight()`
  can still differ; the KL checks against the base's logits still see what they change).
- **A change smaller than the limits** (0.3% in time, 5% of the base's KL to llama.cpp, 4x the
  sum-order noise) or on positions past 320. **No sandbox:** candidate code runs with the caller's rights.
- **Not run:** `--deep` (racecheck), the 9B (`--slow`), the CPU llama.cpp build on a candidate (only
  on the empty change: Q8_0 KL 1.46e-3), a slowdown near the 0.3% floor (smallest tried 1.28%).

## What a person must still review by eye

- A new base before `guard.py lock` (it trusts the judge files from then), any candidate under
  `--profile schedule` (cheat 7), and any change to `barrier`, the launch or the token read-back.
- A candidate that moves numerics on purpose, a model or GPU not in the set, the 9B, and positions
  past 320 or near `n_ctx`.
- That the guard runs from the trusted base's checkout on a machine the author cannot write to.

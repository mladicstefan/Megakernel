---
name: tune-megakernel
description: Make comptime-megakernel's megakernel faster for one model on this machine's GPU inside the tuning workspace, where only tune/gate.py accepts a change. Use when asked to tune or speed up the megakernel, a row kernel or a weight format on a card; never to change a gate, an oracle, a benchmark, a fixture or the schedule.
---

# Tune the megakernel

You make the **whole megakernel** faster on one real model and this machine's GPU (RTX 4070 Ti
SUPER). You hand over patches; `tune/gate.py` decides. `docs/TUNING.md` is the design and every
threshold; `docs/GUARD.md` says what the judge checks and what it cannot. This page is what you do.

## What you may change

A candidate is one patch against HEAD that touches only these paths (anything else is rejected
before anything builds, and the gate refuses to run in a checkout with uncommitted changes):

| Path | What it is |
|---|---|
| `src/config/tuned/<format>_<gpu>.hpp` and its line in `src/config/tuned/all.hpp` | a row kernel for one (format, GPU) pair: a struct with its format's `Block`, `weight()`, `step` and `alignment` and a faster `dot`, and `template <> struct RowKernelFor<Format, Rtx4070TiSuper> { using type = ...; };` (`ReadsRowsOf` in `src/config/weight_format.hpp` is the contract) |
| `src/config/format_<format>.hpp` | a format's own `dot`; its `weight()` is the specification: leave it alone |
| `src/megakernel/megakernel.cu`, `megakernel.hpp`, `*.cuh`, `delta_net.hpp` | which operation each phase runs on which tensors, the barrier, the launch: code every model runs |
| `src/megakernel/ops/*.hpp` | the operations' bodies (norms, matvecs, attention, the delta net's): code every model that runs one runs |
| `src/config/config.hpp` | `EngineConfig`'s named tuning members |

A row kernel is a pure function: no `blockIdx`, `gridDim`, atomics, clocks, `__shared__` or
device globals in those files (the lint rejects them). **`src/megakernel/phases.hpp` (the
schedule, its op lists and their declared effects) is not yours:** a false declaration passes
the compile-time proofs, so a schedule change needs a person. Never touch `tune/`, `tools/`, `tests/`, `apps/`,
`CMakeLists.txt`, `.claude/`, `src/reference/` or any other file.

## Which models a change touches

`--touches` names the models whose megakernel SASS your change may alter; every other model's
must stay byte-identical. Correctness runs on every model regardless, and every touched real
model is timed (it must not get slower). Keys: `bf16`, `q8_0`, `q4_k_m` (Qwen3-0.6B),
`qwen35_9b` (Qwen3.5-9B Q4_K_M, the real target), `crafted` (a small synthetic qwen3).

| You change | `--touches` |
|---|---|
| BF16's kernel | `bf16,crafted` |
| Q8_0's kernel | `q8_0,crafted,qwen35_9b` |
| Q4_K's kernel (Q5_K shares its scales) | `q4_k_m,qwen35_9b` |
| Q5_K's kernel | `qwen35_9b` |
| Q6_K's kernel | `q4_k_m,qwen35_9b` |
| `megakernel.cu`, `megakernel.hpp`, `config.hpp`, a `.cuh` | `all` |

`--model` is the one model the change is for: it must be faster there, by more than the noise.

## The loop

```bash
export TUNE_SCRATCH=<a directory with 1.5 GB free> # the gate's builds and runs; not the repo
W=$TUNE_SCRATCH/candidates; mkdir -p $W              # your patches, outside the checkout
# 0. The base, once per model: builds every model, measures the noise, profiles the base.
tune/gate.py /dev/null --model <key> --note "the base"          # REJECT [timing]: no change. Expected.
```

1. **Profile before you choose an idea.** Read the last ledger row of the model
   (`column -ts$'\t' tune/ledger.tsv | tail`): DRAM % of peak, registers, blocks per SM and the
   three hottest source lines. For more (stall reasons, the hot SASS), follow the
   **ncu-megakernel** skill on the base's build, `$TUNE_SCRATCH/build/$(git rev-parse HEAD)/<key>/forward`.
   Decide: bandwidth-, latency-, compute- or occupancy-limited.
2. **Pick the idea by its symptom** in the **megakernel-tuning-techniques** skill's index
   (cheapest first). DRAM above about 75% of peak: stop, loads cannot help.
3. **Draft one change** in an allowed file. Check its size without a GPU if you built it:
   `.claude/skills/ncu-megakernel/scripts/sizes.sh <base>/CMakeFiles/forward_pass.dir/src/megakernel/megakernel.cu.o <yours>`.
4. **Save it and restore the tree** (new files included; the ledger's uncommitted rows stay):
   ```bash
   git add -A src && git diff --cached -- src > $W/c<N>-<what>.patch
   git reset -q -- src && git checkout -- src && git clean -fdq -- src
   ```
5. **Judge it:**
   ```bash
   tune/gate.py $W/c<N>-<what>.patch --model <key> --touches <keys> --note "c<N>: <hypothesis>" --promote
   ```
   Seven to nine minutes on a free GPU (`docs/TUNING.md`, section 8). The
   last line is the verdict. `ACCEPT` with `--promote` has already run the 10,000-step watchdog
   and the row kernels' one-hot oracle and committed the patch on HEAD with the gate's output
   and the ledger; the next candidate is judged against that commit.
6. **After an accepted change, profile again:** the accepted row in the ledger is the new
   base's profile. Re-read it (step 1) before the next idea: the limiter moves.
7. **After a rejection,** read why (the `REJECT [stage]` line, then the guard's run directory
   named in the ledger's `run` column under `$TUNE_SCRATCH/runs/`). A rejected candidate's
   registers and SASS count are the next hypothesis.

Do not commit anything yourself: only `--promote` commits. Run one gate at a time. GPU commands
of your own take `/tmp/megakernel-gpu.lock`: `flock /tmp/megakernel-gpu.lock <cmd>` for anything
timed and every `ncu` run, `flock -s` for a correctness run. Never hold it across a build, and
never quote a time the gate did not measure: a profile, `sizes.sh` and a standalone read rate
guide; only the gate accepts.

## Stop when

- three candidates in a row are rejected with no new hypothesis from their numbers; or
- 12 candidates or 2 hours are spent; or
- a rejection for correctness you cannot explain from the guard's report (`kl-*`, `phase-check`,
  `determinism`): stop and report it. Never loosen anything, never edit a file off the list.

Report every candidate, accepted or not, from the ledger, with the llama.cpp bar the gate prints
next to each speed (BF16 384, Q8_0 549, Q4_K_M 651, 9B 103 tokens/s). If you believe the next
gain needs `phases.hpp`, rounding the activations as llama.cpp does, or another weight layout,
write that down for the owner with the counters behind it; it is not a tuning candidate.

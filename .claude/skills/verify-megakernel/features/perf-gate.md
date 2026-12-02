# Perf gate

A change to the megakernel proves that it kept the kernel's size and speed. `gate` prints,
for the engine build of a run, the registers, spill bytes and static shared memory that
ptxas reports for the megakernel on sm_89, its SASS instruction count, and the median and
range of ms per step over three runs of `forward --megakernel --generate 128`. The change
reports that output next to the baseline below and stays inside the limits.

## Sub-features

- `gate-size`: `registers`, `spills` and `smem` come from `ptxas -v` on the sm_89 PTX the
  build embedded in `megakernel.cu.o`. The gate fails if the SASS of that rerun differs
  from the build's, so the numbers are the build's.
- `gate-sass`: `sass` counts the instructions of the megakernel in the build's sm_89 SASS
  (`cuobjdump -sass`). The listing is kept as `gate.sm_89.sass`, to diff against a baseline
  run's.
- `gate-speed`: `ms/step` is the median of three runs, with the range and the step count.
  Each run must exit 0 and start with the tokens of
  `tests/data/models/Qwen_Qwen3-0.6B-bf16/planets/greedy.txt`,
  or the gate fails.
- `gate-cost`: the build's `cost` tool (`apps/cost/main.cpp`, host code, no GPU) prints the
  cost model's numbers for the measured positions (0 to steps - 1), each labelled: the bytes a
  step reads, the floor (proven: compulsory bytes at the specification's peak rate), the
  prediction (estimated: the bytes at the measured read rate plus every barrier at its
  measured bound) and the GPU's `gate_residual` (measured: what the model does not see). The
  gate fails when the median passes predicted + residual or falls under the floor. A GPU with
  unmeasured prices prints `unmeasured` and checks nothing. Run alone it needs no GPU:
  `<engine-build>/cost 141` prints the same numbers without a check.
- `gate-limits`: a change stays inside these, against the baseline:

  | Number | Baseline (measured on `master` 38bb3ad, 2026-11-26) | Limit |
  |---|---|---|
  | registers | 123 | the same, and at most 128 (a block of this grid can have no more) |
  | spills | 0 bytes stored, 0 bytes loaded | 0 |
  | smem | 23,008 bytes static | the same |
  | sass | 5,848 instructions | within 1% (5,790 to 5,906) |
  | ms/step | 2.269 median (2.268 to 2.275), 141 steps | median at most 2.33 |
  | cost | floor 1.786 ms, predicted 2.066 ms, residual 0.260 ms (2.263 ms measured on 2026-12-01) | median at most predicted + residual, 2.326 ms, and at least the floor |

  A change that moves a number on purpose says why in its commit, and that number becomes
  the next baseline.

## How to get to it (user POV)

- There is no user command. A developer runs the gate before committing a change to the
  kernel, and pastes its output into the commit message.

## Driving it with verify.sh

Preconditions:

- Doctor passes, the Qwen model is present, nvcc's directory has `ptxas` and `cuobjdump`,
  and a CUDA GPU is visible to `nvidia-smi`.
- `RUN_ID=<id> $V engine models/Qwen_Qwen3-0.6B-bf16.gguf` has built the engine in this run.

- **Gate.** Run `RUN_ID=<id> $V gate`. It builds `forward` if needed (`gate.build.log`) and
  prints the tree it measured, then `registers`, `spills`, `smem`, `sass` and `ms/step`,
  then `cost`'s lines (`cost`, `traffic`, `bound`, `predicted`, `residual`, and `ok` or
  `FAIL`). Expect exit 0 and the baseline numbers above on an unchanged kernel.
- **Repeat.** Run the gate in a second fresh run (`launch`, `engine`, `gate`). The first
  five lines are identical; only `ms/step` moves.
- **Proof.** `gate.txt` (the printed lines), `gate.ptxas.log`, `gate.sm_89.sass`,
  `gate.cost.txt` and `gate.run{1,2,3}.stdout` in the run's evidence directory.

## Gotchas

- The GPU must be idle for the timing. The last line shows its utilisation just before the
  runs; another job on the GPU makes every step slower, so rerun on an idle GPU before
  judging a speed limit.
- The first step of a process also loads the kernel. Every run here is one process of 141
  steps, so compare only runs of the same length.
- The static numbers do not depend on the GPU or its load; only `ms/step` does.
- The gate measures sm_89, the architecture of the RTX 4070 Ti SUPER, which the default
  `MK_GPU=detect` selects on the development machine, and a build compiles that one
  architecture only. On a build for another GPU it fails with `FAIL no sm_89 code in <obj>`.
- The engine build is a Debug build, which only changes host code: device code is
  optimised the same either way (no `-G`).

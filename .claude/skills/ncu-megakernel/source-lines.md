# Source-line attribution

Label **V**: run on 2026-12-02 by the line-info agent, SASS identity re-checked by the
orchestrator; not rerun by the author of this skill, except `ncu_top.py`, which was run on the
agent's CSV (`scratchpad/lineinfo/src-cs.csv`) and reproduced the shares below.

## What the build needs

Branch `build/cuda-lineinfo`, commit `54b192a`: one line in `CMakeLists.txt`,
`add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>")`, always on. With and without
the flag the megakernel's SASS, registers, stack and shared memory are identical on BF16,
Q8_0, Q4_K_M (0.6B) and the 9B; only the object grows (9B: 845 KB to 1.99 MB) and compile time
did not rise. A build without the commit shows the symptom `No lineinfo available to show CUDA-C
source` from `--print-source cuda`, and PTX `not available`.

## The command (9B, exclusive lock, under 1 minute, 26 passes)

```bash
ncu --set detailed --section WarpStateStats --section SchedulerStats --section InstructionStats \
    --section SourceCounters --import-source yes --source-folders <checkout>/src \
    --kernel-name regex:megakernel --launch-skip 10 --launch-count 1 -o <out> -f \
    <build>/forward --megakernel --generate 8 <tokens.txt>
```
It prints "Launching the workload is taking more time than expected" and exits 0. Whether
`SourceCounters` is required was not tested, nor whether a cheaper sampling command (as in
SKILL.md) gives lines on a `-lineinfo` build.

## Reading it

| Page | Result |
|---|---|
| `--page source --print-source cuda --csv` | only the text of `megakernel.cu`, no metrics: useless |
| `--page source --print-source sass --csv` | instructions with samples, no file or line |
| `--page source --print-source cuda,sass --csv` | **the one that works**: 41k lines, 13 MB for the 9B |

The `cuda,sass` CSV has one block per source file starting `"File Path","<abs path>"`, one row
per source line (first cell the line number) followed by its SASS rows (first cell empty).
Columns include `Warp Stall Sampling (All Samples)`, `Instructions Executed` and a `stall_*` per
reason. `python3 -I scripts/ncu_top.py src.csv 12` ranks lines and files from it.

**Attribution.** Samples go to the **innermost inlined line**, a header line such as
`src/config/format_q4_k.hpp:64`, not to the call site. One header line is shared by every call
site and every phase that uses it, and the CLI has no per-inline-stack or per-phase split. Only
code that is not inlined lands on `megakernel.cu` lines (the layer fold at line 911, the barrier at
125 to 146).

## The 9B's hottest lines (share of 6,527,600 stall samples)

| Line | Share | What it is |
|---|---|---|
| `config/format_q4_k.hpp:64` | 26.2% | the `qs` nibble extract |
| `config/format_q4_k.hpp:34` | 14.4% | scale/min unpack |
| `base/numeric.hpp:13` | 11.0% | `half_to_float`'s exponent shift, applied to block scales loaded as bytes |
| `config/format_q6_k.hpp:47` | 5.5% | |
| `config/format_q6_k.hpp:39` | 4.2% | |
| `config/format_q4_k.hpp:86` | 3.8% | |
| `config/format_q5_k.hpp:42`, `:41` | 3.8%, 3.2% | |
| `megakernel/megakernel.cu:127` | 2.9% | the barrier |

By file: `format_q4_k.hpp` 50%, `numeric.hpp` 16%, `format_q6_k.hpp` 12%, `megakernel.cu` 11%,
`format_q5_k.hpp` 9%. For BF16 0.6B, `base/numeric.hpp:32` holds 56.6% (the bf16 shift, as in the
SASS view). The three hottest lines hold 51.6% of the 9B's stalls, two of them in Q4_K's decode: that is where the K-quant
load-width and decode ideas in `megakernel-tuning-techniques/catalogue.md` (T2, T9, T11) aim.

## An open discrepancy

The line-info agent summed 607 M executed 8-bit loads from the `cuda,sass` CSV; `ncu_top.py`
reported 354 M `LD` plus 67.5 M `LDG` 8-bit loads from the `sass` CSV of another report of the
same step. The counts disagree, and the per-line view may double count (a SASS row can appear
under more than one source line). Quote neither as exact; use them to rank, not to count.

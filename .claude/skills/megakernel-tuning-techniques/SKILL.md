---
name: megakernel-tuning-techniques
description: A catalogue of speed techniques an agent can try on comptime-megakernel's row kernels and phases, each with the profiler symptom that suggests it, its cost and risk, how to tell whether it worked, and its evidence (measured in this repository, cited, or an untested idea). Use when you must decide what to try next to make the megakernel faster for a weight format, model or GPU, when a tuning candidate was rejected and you need the next hypothesis, or when someone proposes a change (activation rounding, repacking, run-time tuning) and you must say whether it is tuning at all.
---

# Techniques for tuning the megakernel

Read `ncu-megakernel` first: it tells you the limiter. This file tells you what to try about it.
The full entries (what, symptom, cost, check, evidence) are in [catalogue.md](catalogue.md).
**The gate's measurement of the whole megakernel on a real model is the only thing that
accepts a change.** A profile, a standalone read-rate benchmark and a SASS count only guide you.

## Evidence labels (read them literally)

- **MEASURED** was measured in this repository by the two finished tuning runs, on Qwen3-0.6B
  Q8_0, RTX 4070 Ti SUPER, ms per step, judged by the gate. Run G is branch
  `arena/tuning-gatebox` (`docs/TUNING.md` section 5), run L is `arena/tuning-ledger`
  (`docs/TUNING.md`, evidence table); neither is merged. They disagree in places; the
  catalogue gives both. A Q8_0 result is not a K-quant result.
- **REPORT** is a symptom read from the 2026-12-02 ncu reports. It says where time goes, not
  what a change gains.
- **CITED** has a URL or `file:line`. **UNTESTED** is an idea with no run behind it: try it as a
  hypothesis, expect to be wrong, and do not write it down as a finding.
- Nothing in this skill was run by its author on a GPU. No technique here has been tried by the author.

## How to use it

1. Profile the base (`ncu-megakernel`): is it bandwidth-, latency-, compute- or occupancy-limited?
   If DRAM throughput is above about 75% of peak (BF16 is at 81%), **stop**: no technique
   below makes a bandwidth-bound step faster; only fewer bytes do.
2. Pick the technique whose symptom matches the counters, cheapest first (table below).
3. One change per candidate. Check size without a GPU first (`ncu-megakernel/scripts/sizes.sh`
   base against candidate: registers at or under 128, `STACK:0 LOCAL:0`, shared memory unchanged,
   the opcodes you meant to change did change). Then the gate.
4. Log every candidate, accepted or not, with its registers and instruction count. A rejected
   candidate's numbers are the next hypothesis (G's full unroll and L's c2 both lost, and the
   register count says why).
5. After three rejections with no new hypothesis from their numbers, stop and report.

## The index

| # | Technique | Symptom that suggests it | Evidence |
|---|---|---|---|
| T1 | Unroll the row loop so loads issue before use | DRAM % under 60, `long_scoreboard` dominates, eligible warps far under 1 | MEASURED: unroll 2 took Q8_0 2.013 to 1.389 ms (G); full unroll reached 128 registers and lost (G), won in L |
| T2 | Wider loads inside the block's alignment | many `LD.E.U8`/`LDG.E.U16` in the SASS; excess sectors | MEASURED, disagreeing: -0.14% (G), -7% (L); CITED: NVIDIA vectorized-access blog; K-quant 16-byte layouts UNTESTED |
| T3 | Make pointers provably global (`LD` becomes `LDG`) | K-quant objects use generic `LD.E.U8` where BF16/Q8_0 use `LDG` | UNTESTED guess from the SASS (REPORT shows the opcodes) |
| T4 | Two rows per warp, or loads of the next row before the reduction | stalls at the end of a row, `short_scoreboard` or `wait` | UNTESTED (L's listed next step) |
| T5 | `prefetch.global.L2` ahead | latency-bound with idle L2 | CITED: llama.cpp enables it only on DGX Spark (`mmvq.cu:12-30,750-768`); UNTESTED |
| T6 | Registers under the ceiling for the blocks you want | Occupancy `Block Limit Registers` is the smallest | MEASURED: 128-register full unroll lost; blocks per SM 2.27 ms at 2, 2.29 at 1, 2.30 at 3, 2.43 at 4 |
| T7 | Shared memory per block | `Block Limit Shared Mem` is the smallest (the 9B: 88.9 KB, 1 block) | limit REPORT; gain UNTESTED; a design (`docs/QWEN35.md`), not a tuning step |
| T8 | Streaming (evict-first) loads for weights read once | step re-reads KV or activations; L2 hit low | MEASURED twice: -2.3% (G), -2.0% (L); CITED: Marlin's `evict_first` policy |
| T9 | Magic-number int-to-float conversion | `I2F`/`SHF` high; compute not memory is the lead stall | MEASURED: -0.3% alone (L, not adopted), inside G's first gain; CITED: Marlin `lop3` constants |
| T10 | Scale once per block, not per weight | more than one multiply per weight | MEASURED inside G's first gain, not isolated; CITED: llama.cpp `vecdotq.cuh:243-258` |
| T11 | Branch-free 6-bit scale decode (Q4_K, Q5_K) | `BRA`/`LOP3` in the hot list | CITED: `vecdotq.cuh:990-1006`; UNTESTED here |
| T12 | More warps per row (llama.cpp: 4) | few-row matrices, load imbalance | CITED: `mmvq.cu:453-466,622-649`; UNTESTED; needs new effects |
| T13 | Fewer, wider phases | barrier cost | not tuning: the generator already merges every valid pair (`docs/FUSION.md`) |

Do not expect a technique in the table to be exhausted: G and L stopped after a dozen Q8_0
candidates, and neither tuned Q4_K, Q5_K, Q6_K or BF16.

## What each format does today (R: read from the headers and the objects)

- **BF16**: 128-bit loads (`LDG.E.128`), 123 registers, at 81% of peak DRAM. Nothing here.
- **Q8_0**: untuned `dot` loads bytes; the tuned slot on branch `arena/tuning-gatebox`
  (`src/config/tuned/q8_0_rtx4070tisuper.hpp`) uses 16-bit evict-first loads, the magic-number
  conversion, the scale once and `#pragma unroll 2`: 95 registers, 4,088 SASS instructions,
  1.36 ms against 2.01 untuned.
- **Q4_K, Q5_K, Q6_K**: byte loads, per-lane scale decode, each marked `shortcut: ... untuned`
  in its header. Q4_K_M 0.6B runs at 30% of peak DRAM and the 9B at 22%: the gap to the
  bandwidth ceiling is large, which is where the headroom is. llama.cpp is 22% to 3.7 times
  faster than this engine on quantized models today (the owner's figure, not re-measured here).

## What llama.cpp does and why you must not copy that part

For K-quants it rounds the activation vector to 8 bits and takes integer dot products with
`__dp4a` (`vecdotq.cuh`, `catalogue.md` section E). That buys 4 products per instruction and a
smaller shared-memory vector. It is a **numerical change**: this engine's correctness gate is
agreement with llama.cpp within a measured KL bound plus the reference pass, and the engine
keeps the activations in float. Do not submit it as a tuning candidate. If you think it is the
way forward, write that down for the owner with the counters that suggest it. The loads
(`get_int_b4`, 32-bit words of quants) and the branch-free scale decode need no rounding and
are fair game (T2, T11).

## Rules from `CLAUDE.md` that bind every technique

- Compile time only. A choice the model or build fixes is a type or a named constant, never a
  run-time value or flag. No autotuning at load, no `if (cols == 1024)`.
- No bare number in a kernel: name the unroll factor and say what was measured.
- A format's `block_weights`, `step`, `alignment` and `weight()` are its contract and the oracle
  reads them; a faster kernel keeps them. Rows are only guaranteed the alignment the format
  states, not what the layout happens to give.
- Warnings stay clean; no spill; the sanitizer build stays green; phase bodies change only
  together with their `effects`. A changed summation order changes bits: say so, and let the gate
  judge it.
- One feature, one change. Do not stack untested changes (hillclimb: one change, one measurement,
  keep or revert).
- Do not make one model fast and another wrong: a kernel must hold for every width the format
  meets (12,288 columns in the 9B), and a result on Q8_0 says nothing about Q4_K.

## Where this came from

Searched: the repository's two tuning documents and the Q8_0 kernel; llama.cpp b12200's
`mmvq.cu`/`vecdotq.cuh`; Marlin (arXiv 2408.11743 and its source); NVIDIA's profiling and
vectorized-access pages; Volkov's GTC 2010 talk; local skills `benchmark-checklist`,
`principle-explain-the-number` and the hillclimb and perf-issue playbooks (discipline, not
CUDA content). No published agent skill for tuning memory-bound CUDA was found worth vendoring;
`ncu-megakernel/reference.md` and `catalogue.md` list what was seen and read.

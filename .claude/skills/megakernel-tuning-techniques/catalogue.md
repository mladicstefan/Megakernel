# Technique catalogue

Each entry: what it is; the symptom that says it may help (counters from the `ncu-megakernel`
skill); cost or risk; how to tell it worked; evidence. Labels: **MEASURED** = measured in this
repository by the two finished tuning runs, Qwen3-0.6B Q8_0, ms per step over 141 steps, judged
by the gate (run G = branch `arena/tuning-gatebox`, `docs/TUNING.md` section 5; run L = branch
`arena/tuning-ledger`, `docs/TUNING.md` evidence table; both unmerged, `git show <branch>:docs/TUNING.md`).
**REPORT** = read from the 2026-12-02 ncu reports: it shows a symptom, never a speedup.
**CITED** = a URL or `file:line`. **UNTESTED** = an idea nobody has run. "Result" always means the
whole megakernel, never a standalone kernel.

Where the runs disagree, both are given. They did not use the same candidate definitions, so a
number from G is not a prediction for L's variant.

## A. Loads in flight, widths, alignment

**T1. Unroll the row loop so a lane's loads issue before their first use.** The format's `dot`
loops over steps; each iteration issues a few byte loads and waits. `#pragma unroll N` on the
step loop issues N iterations' loads together.
- Symptom: DRAM % under 60, `long_scoreboard` is most of the stall, `Eligible Warps` far under 1.
- Cost: registers. Full unroll took G's kernel from 94 to 128 registers (the limit for 2
  blocks of 256 threads), a spill risk.
- Worked if: registers stay at or under 128, 0 spills (`sizes.sh`: `STACK:0 LOCAL:0`), the gate's
  ms per step falls.
- Evidence MEASURED. G: no unroll 1.485 ms (93 regs), unroll 2 **1.389** (94), full unroll
  1.397 (128; against unroll 2 it won 0 of 11 pairs); base 2.013. L: "all loads of a row first"
  (full unroll) 2.013 to 1.618 (96 regs). Full unroll won in L and lost to unroll 2 in G.

**T2. Wider loads, within the block layout's alignment.** A load of N bytes needs an address that
is a multiple of N. Q8_0's block is 34 bytes (2 + 32), so a row is only 2-byte aligned: 16-bit
loads are the widest that need no repair; 32-bit words need a funnel shift (`__funnelshift_r`)
across a block boundary. BF16 already loads 128 bits (REPORT: 112 `LDG.E.128` in its SASS).
- Symptom: many narrow loads in the SASS (`sizes.sh` lists them: `LDG.E.U16`, `LD.E.U8`),
  the 9B's 354 M 8-bit loads requesting 1.18 G sectors (REPORT).
- Cost: registers (G: 94 to 96, L: 96 to 107), funnel-shift instructions, and a code path per
  alignment. The format's `alignment` is the contract (`ReadsRowsOf` keeps it equal to the
  format's), so a kernel may not assume more than the format states.
- Worked if: SASS shows the wider opcode, instructions per row fall, the gate agrees.
- Evidence MEASURED, and they disagree. G: aligned 4-byte loads with funnel shifts on top of
  unroll 2: 1.389 to 1.387 (-0.14%, not promoted). L: three aligned words and funnel shifts for 8
  quants: 1.625 to 1.506 (-7%). CITED, for the general claim: NVIDIA, "CUDA Pro Tip: Increase
  Performance with Vectorized Memory Access"
  (https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/):
  vector loads cut executed instructions 2x (64-bit) or 4x (128-bit), but raise register use;
  structs need power-of-two sizes.
- K-quant evidence (REPORT, `-lineinfo` profile of the 9B, `ncu-megakernel/source-lines.md`): three
  lines hold 51.6% of its stall samples: `format_q4_k.hpp:64` (the `qs` nibble extract) 26.2%,
  `format_q4_k.hpp:34` (scale/min unpack) 14.4%, `base/numeric.hpp:13` (`half_to_float`'s
  exponent shift on block scales loaded as bytes) 11.0%. Samples go to the innermost inlined
  line, so these are shared by every phase that uses the format; the counts are a symptom, not a
  gain.
- K-quants (UNTESTED, derived from the headers): Q4_K's block is 144 bytes with `qs` at byte 16
  (`format_q4_k.hpp`), Q5_K's is 176 with `qh` at 16 and `qs` at 48, so both are 16-byte
  multiples and, if the tensor start is 16-aligned (`general.alignment` is 32 by default;
  `weights.cu:104` checks the allocation), their quants could load 128 bits at a time. Q6_K's 210
  bytes is only 2-aligned. But each format declares `alignment == alignof(Block) == 2`: raising it
  is a change to the format's contract (owner), not a tuning move. llama.cpp loads Q4_K quants as
  32-bit words, `vecdotq.cuh:973-1012`.

**T3. Make the compiler see a global pointer.** REPORT: the Q4_K_M and 9B objects load with
generic `LD.E.U8`/`LD.E.U16`, the BF16 and Q8_0 ones with `LDG.E.*`. Those builds have several
block kinds, which `docs/FUSION.md` says are compiled out of line (`__noinline__`), where a
pointer argument is generic. UNTESTED guess: a generic load cannot carry the `.EF` or `.nc`
hints and may cost extra instructions; `__builtin_assume(__isGlobal(p))` or `__cvta_generic_to_global`
may restore `LDG` (I did not open the CUDA guide's address-space predicate section; check
it). Worked if `sizes.sh` shows `LDG.E` where `LD.E` was. Cost: none known.

**T4. Two rows per warp, or the next row's loads before this row's reduction.** Each row ends in
`warp_sum` (five dependent shuffles) and the next row's loads start after it. Interleaving two
rows lets the second row's loads fly during the first's reduction.
- Symptom: as T1, with `short_scoreboard`/`wait` stalls near the end of rows.
- Cost: double the accumulators and in-flight registers; the row split (`Rows<n>`) must still
  give each row to one warp, so the effects declaration is unchanged only if the pairing is inside
  one warp's rows. Summation order inside a row is unchanged.
- Evidence UNTESTED. Run L lists "a software pipeline across rows in `for_rows`" as its next
  step and never ran it. llama.cpp does it only for Q2_K, Q3_K and IQ1 (`mmvq.cu:583-607`,
  `mmvq_two_rows_ncols1`), not for Q4_K, Q5_K, Q6_K or Q8_0.

**T5. Prefetch to L2 a few iterations ahead.** `prefetch.global.L2`.
- Evidence CITED, and not for this card: llama.cpp b12200 issues it only when `__CUDA_ARCH__`
  is the DGX Spark's (`mmvq.cu:12-30` and `750-768`, `mmvq_should_prefetch`), so its authors did not enable
  it on sm_89. UNTESTED here. Cost: instructions and L2 traffic if the line is already coming.

## B. Occupancy: registers, shared memory, threads

**T6. Stay at or under the register ceiling for the blocks you want.** 2 blocks of 256 threads
need at most 128 registers (65,536 / 512); 1 block of 256 allows 255. Registers are allocated
in units, so 142 are charged as 144 (REPORT).
- Symptom: Occupancy `Block Limit Registers` below `Block Limit SM`/`Warps`, text "limited by
  the number of required registers".
- Cost: `__launch_bounds__(threads, blocks_per_sm)` (already in `megakernel.cu:936`) makes
  ptxas spill instead of exceeding; a spill is a failure for the gate. Fewer registers means less
  unrolling (T1) and fewer loads in flight: the two trade directly.
- Worked if: `REG` falls, `STACK`/`LOCAL` stay 0, and the Occupancy section's limit moves.
- Evidence MEASURED: full unroll at 128 registers lost (T1); blocks per SM for BF16 2.27 ms at
  2, 2.29 at 1, 2.30 at 3, 2.43 at 4 (`src/config/config.hpp`, `preferred_blocks_per_sm`).
  The 3-block and 4-block cases need 85 and 64 registers.

**T7. Shared memory per block.** The 0.6B uses 23,008 B (4 blocks fit by shared memory); the 9B
uses 88,928 B dynamic, so 1 block fits. For the 9B both registers (142 > 128) and shared memory
(88.9 KB > about 50 KB) must fall before a second block fits (REPORT).
- Symptom: `Block Limit Shared Mem` is the smallest limit; the Occupancy text names shared memory.
- Cost: `Xs` (the matrix-product vector, 49,152 B in the 9B) is the largest buffer; sharing
  buffers between phases changes the effects declarations and the capacity proofs
  (`docs/QWEN35.md`, option C: 49,248 B, "1 or 2" blocks, a design not built). It re-baselines
  the gate's shared-memory number, so it is the owner's feature.
- Evidence: the limit is REPORT (`ncu --import ... --page details`, 9B Occupancy). That a
  second block would speed the 9B up is UNTESTED: for 0.6B BF16, going from 1 to 2 blocks
  gained 0.9% (2.29 to 2.27 ms), so do not expect a large gain from occupancy alone.

## C. Cache hints

**T8. Streaming loads for weights read once.** `__ldcs` (PTX `ld.global.cs`, SASS `.EF`
evict-first) on the quants and scale. The weights are read once per step and should not push
out the activations and KV cache that the step reads again.
- Symptom: L2 hit rate low and the step re-reads data (KV, activations) that the weights evict;
  not predicted by the standalone kernel.
- Cost: none in registers (G: 94 to 95). No change in numerics.
- Worked if: gate ms per step falls with `.EF` in the SASS (`sizes.sh`).
- Evidence MEASURED, twice: G 1.390 to 1.358 (-2.3%, promoted), L 1.504 to 1.475 (-2.0%). In G
  it read no faster standalone (584 against 587 GB/s): the gain exists only in the whole step,
  the reason ("the step's other data stays in L2") was never measured. CITED: Marlin loads
  weights with `cp.async.cg ... L2::cache_hint` and
  `createpolicy.fractional.L2::evict_first` with the comment that they "are only accessed
  precisely once and should thus not pollute the L2 cache"
  (https://github.com/IST-DASLab/marlin, `marlin/marlin_cuda_kernel.cu` about lines 66-79,
  read through a page fetch).
- Other hints UNTESTED: `__ldg`/`ld.global.nc` for the const weights; `.lu`; L2 persistence
  windows are host-side run-time state, which this project refuses.

## D. Decode arithmetic

**T9. Convert quants to float by a magic number, not an integer conversion.** For Q8_0 byte `b`,
`2^23 + b` has `b` as its mantissa, so `__byte_perm` plus one subtraction replaces `I2F`.
The result is exact, so the numbers do not change.
- Symptom: `I2F` and `SHF` instructions dominate the hot list (9B REPORT: 62% of stall samples on
  `SHF`, 4.8% on `I2F`, K-quants decode with shifts and masks), and Compute % or Issue Slots
  Busy is the higher of the two limits.
- Cost: a few registers; one subtraction per weight. It removes instructions, so expect little
  where the step is memory-bound (L's isolated gain was 0.3%).
- Evidence MEASURED: G folded it into its first gain; L isolated it: 1.505 to 1.500 (-0.3%,
  "not adopted"). CITED: Marlin's `lop3` with `0x64006400`
  (`marlin_cuda_kernel.cu` about lines 114-138). Blocks for other formats (K-quant nibbles with
  `(v >> 4i) & 0x0F0F0F0F`, as `vecdotq.cuh:509-525` does) are UNTESTED here.

**T10. Apply a block's scale once per block, not per weight.** `scale * sum(q_i * x_i)` instead
of `sum(scale * q_i * x_i)`.
- Symptom: `FMUL`/`FFMA` count per weight above one; Compute % up.
- Cost: **can change the rounding**, so bits may change and the proof that the sums stay close
  must be re-established by the gate (G's kernel kept the one-hot oracle exact and passed the
  phase-by-phase tolerances; L's final kernel reported a maximum difference of 0 on random rows).
- Evidence MEASURED inside G's first gain (not isolated). llama.cpp does the same:
  `vecdotq.cuh:243-258` multiplies `d8_0*d8_1` by the integer sum once.

**T11. Decode the 6-bit scales of Q4_K/Q5_K once per sub-block, branch-free.** The engine calls
`k4_scale_min` per lane per step (`format_q4_k.hpp`); llama.cpp reads three 16-bit words and
masks them with no branch (`vecdotq.cuh:990-1006`). Symptom (REPORT: `format_q4_k.hpp:34`, the
scale/min unpack, is 14.4% of the 9B's stall samples, and `base/numeric.hpp:13`, `half_to_float` on
scales read as bytes, 11.0%): `BRA` and `LOP3` high in the hot
list (9B: BRA 5.3%, LOP3 5.0% of samples). UNTESTED here. Cost: bits must stay exact (the
products are exact, `k4_scale_min` says so).

## E. How llama.cpp differs for K-quants, and why it is not a tuning move

llama.cpp rounds the activation vector to 8 bits first (`quantize_row_q8_1_cuda`, a separate
kernel launch, `mmvq.cu:1558`; blocks of 32 with a scale), then each thread does `__dp4a`: four int8 products and the accumulate in one
instruction, on 32-bit words it loaded directly from the block (`vecdotq.cuh:505-525` for Q4_K:
`dp4a(v & 0x0F0F0F0F, u, ...)`, a second `dp4a` against `0x01010101` for the min term;
`624-650` for Q6_K). The launch is 128 threads (`nwarps` 4) per output row for a single column
(`mmvq.cu:453-466`, `622-649`), one block per row, so rows balance across the GPU by block
scheduling and loads of 4 warps are in flight per row.
- What it buys, CITED: 4 weight-products per instruction instead of a conversion and an FMA
  each, and 4x fewer activation bytes per product. Shared memory is a second possible gain: the
  engine's `Xs` is 4 bytes per element, int8 would be 1 (derived: the 9B's 49,152 B would be
  about 12 KB plus scales, which might let a second block fit: UNTESTED).
- Cost, CITED from the tuning docs: this engine does not round activations, and the
  correctness bar is agreement with llama.cpp within a measured KL bound plus the reference
  pass. Run G measured llama.cpp's own CPU and CUDA builds apart by KL 1.8e-3 (Q8_0) because
  both round; the untuned engine is 3.6 to 3.9e-3 from either. Rounding the activations moves the
  logits by an amount the gate must judge; run G's authors refused it as a tuning move, run L
  said it "would be closer to llama.cpp and rejected by `--check`: a decision for a person".
  So: **not a free speedup; do not try it as a candidate. Describe it to the owner.**
- Also: Marlin's offline weight re-layout is a different feature (a new `WeightFormat`, its own
  upload proof); the tuning docs refuse it as tuning.

## F. Where work is split across the grid

**T12. Warps per row.** Today a warp owns whole rows (`Rows<n>`); one warp's lanes split a row.
llama.cpp uses 4 warps per row and reduces through shared memory. More lanes per row means
more independent loads per row and better balance when a matrix has few rows (the 9B's
`ssm_beta`/`ssm_alpha` have 32 rows; K and V projections 1,024). Cost: a cross-warp reduction
inside the phase, shared memory, `__syncthreads` and a changed `effects` declaration (phase
bodies are tier 2 in the tuning docs: a person reads that diff). Evidence UNTESTED; REPORT shows
"One or more L2 slices have a much higher number of active cycles than the average", 11.8%
above it, for the tuned Q8_0: a small imbalance.

**T13. Fewer, wider phases.** Not a loop tweak: fusion changes barriers (170 a step,
0.14 ms together with launch and read-back, `docs/FUSION.md`: under 2% of the 9B's step and
about 6% of the 0.6B's). The generator already merges every pair of phases that is valid, so a
phase change is a change of the effects, not of tuning.

## G. Do not try

- Anything decided at run time: autotuning at load, a flag, a run-time branch on a model
  dimension. `CLAUDE.md`: a choice the model or build fixes is a type or a constant.
- A kernel that is fast because it is fitted to one model's widths (a hard-coded `1024`, a
  `Cols == 4096` branch) or one card: the slot is keyed by the GPU type, and `step` must divide
  every width the format meets (the tuning docs run the oracle at 12,288 columns).
- Changing a format's `block_weights`, `step`, `alignment` or `weight()`: the contract; the one-hot
  oracle and the proofs read them.
- Rounding the activation vector (section E), repacking weights (Marlin), a different KV format.
- A bare number in a kernel: `#pragma unroll 2` needs a named constant with a comment.
- Accepting on a standalone read-rate benchmark (MEASURED): in G, c2 read a matrix almost as fast
  as c1 (568 against 581 GB/s) and was 6% slower in the step; in L, c2 beat the format's kernel
  by 4 to 9% on small matrices and was 31% slower than c1 in the step.

## Sources

Read for this skill: llama.cpp b12200 `ggml/src/ggml-cuda/mmvq.cu` and `vecdotq.cuh` (local,
`~/.cache/megakernel/llama.cpp-b12200/`); Marlin source and abstract (arXiv 2408.11743, abstract
fetched; source file fetched through a page summary, not cloned); NVIDIA's vectorized-access
blog (above); Volkov, GTC 2010 (see `ncu-megakernel/reference.md`): with enough independent loads
per thread, 84 to 87% of peak bandwidth at 4 to 8% occupancy (his GPUs, 2010); the repository's
two tuning documents; the `benchmark-checklist` and `principle-explain-the-number` skills (the
"why not double" discipline: name the limiter before an idea) and the hillclimb playbook (one
change, one measurement, keep or revert). `kernel-microbenchmark` and `triton-kernel-writing`
under `~/.claude/skills` are symlinks to `~/.agents/skills/`, which does not exist: not readable.
A preprint reports that on an Ada L4 at batch 1, AutoAWQ with Marlin took 45.2 ms a step against
17.4 ms for GPTQ with ExLlamaV2 (Chen, arXiv 2605.30571, May 2026, one author, unreplicated, read
through its PDF): Marlin is not the best batch-1 kernel on sm_89 there.
Not read: NVIDIA's CUDA C++ Best Practices Guide and the PTX ISA's cache-operator section (the
page fetches truncated before them); the CUDA guide's `__ldcs` text.

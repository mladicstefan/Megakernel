---
name: ncu-megakernel
description: See what the GPU does while the megakernel runs, with Nsight Compute (ncu) and with no GPU at all (cuobjdump). Use before choosing a tuning idea, to say whether a megakernel is limited by DRAM bandwidth, memory latency, compute or too few warps, how many blocks fit per SM and what stops one more, which SASS instructions are hot, and how a candidate's registers and instruction count compare with the base's. Also use when an ncu run fails or when someone quotes a profile as a speedup.
---

# See the GPU: ncu on the megakernel

A profile is a **diagnostic**. It tells you which idea to try; the gate's measurement of the
whole megakernel on a real model is the only thing that accepts a change. Never quote a time
from a profile as a result, and never report a profile as a speedup.

Evidence labels used below: **V** = run on this machine on 2026-12-02, by the orchestrator
(`reports/ncu-2026-12-02/`, command line on each report's `--page session`) or by the author
of this skill (reruns on the four existing builds: BF16, tuned Q8_0, Q4_K_M, the 9B). **R** =
read from those reports or from compiled objects. **D** = documentation only, never run here:
check on first use and fix this file. Only the permission fix is D.
Sources: [reference.md](reference.md). Times are wall-clock seconds of the whole `forward` run.

## Before any GPU run

```bash
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader   # nothing foreign over ~1 GB
flock /tmp/megakernel-gpu.lock <command>    # every ncu run takes the lock exclusively
```
Keep the locked command short. Never hold the lock across a build.

## The profile command (V)

```bash
flock /tmp/megakernel-gpu.lock ncu --set basic --section MemoryWorkloadAnalysis \
  --section ComputeWorkloadAnalysis --section WarpStateStats --section SchedulerStats \
  --kernel-name regex:megakernel --launch-skip 10 --launch-count 1 -o <out> -f \
  <build>/forward --megakernel --generate 8 <tokens file>
ncu --import <out>.ncu-repz --page details          # reads a file, needs no GPU or lock
```
`<build>/forward` is an engine build; tokens are `generated/model_tokens.txt` in the build or
`tests/data/models/<model>/planets/tokens.txt`. Reading a report is free: `--page details` for
sections, `--page raw` for every metric (`launch__registers_per_thread`, `dram__bytes_read.sum`).

**Which launch.** `forward` runs one megakernel launch per position: 14 prompt tokens plus 7
(`--generate 8`) is 21 launches (R: `src/decode/positions.hpp`). `--kernel-name regex:megakernel`
skips the weight-upload and checksum kernels; `--launch-skip 10` then profiles the 11th launch,
position 10. A skip of 21 or more profiles nothing: `==WARNING== No kernels were profiled.`
(V, skip 21). **The first launches do not differ under ncu** (V): BF16 launches 0, 1, 10 and
20 took 2.24, 2.24, 2.25 and 2.25 ms with the same counters; launch 0 against launch 10 was
1.99 against 2.00 ms (Q4_K_M) and 35.76 against 35.99 ms (9B). ncu flushes caches and locks
clocks, which removes the cold-start effect, and position changes the work by under 1% at
these lengths. Skip 10 stays the convention because the stored reports use it: compare a base
and a candidate only at the same skip and the same tokens. Keep `-o` files out of the repo.

**Cost** (V, one run each, lock held for the whole wall time; unprofiled `forward` is 0.6 s
BF16, 0.4 s Q8_0 and Q4_K_M, 2.1 s for the 9B):

| ncu options (kernel replay) | passes | BF16 | Q4_K_M | 9B |
|---|---|---|---|---|
| `--set basic` | 8 | 1.5 s | 1.3 s | 3.2 s |
| the command below (`basic` + 4 sections) | 18 / 19 for the 9B | 1.8 s | 2.0 s | 6.4 s |
| `--set detailed` + 3 sections (sampling) | 24 / 26 | 2.8 s | | 14.8 s |
| `--set full` | 45 | 4.2 s | | |
| `--set pmsampling` | 5 | 1.7 s | | |

Q8_0 with the command below: 1.6 s. The replayed kernel is under 1 s in every row; the rest is
per-pass fixed cost, about 60 ms a pass for the 0.6B and 230 ms for the 9B (derived). The 9B's
`detailed` run prints `Launching the workload is taking more time than expected`: harmless.

## Reading it: four questions

Look at the **GPU Speed Of Light** and **Occupancy** sections first, then the stall text.

| Question | Counters | Verdict | What to do |
|---|---|---|---|
| Memory **bandwidth**? | `DRAM Throughput %` of peak at or above ~75, `Memory Throughput GB/s` near 530 | BF16 is here: 81%, 534 GB/s. A streaming read of the card reaches 623 GB/s (ROADMAP), which is 95% on ncu's scale (ncu's 100% is 656 GB/s, derived from 534 / 0.814). | Only fewer bytes per step help: a smaller format, no re-read. A load or occupancy change cannot win here. |
| Memory **latency**? | DRAM % under ~60 **and** the stall text says `scoreboard dependency on a L1TEX operation` (57 to 75% of `Warp Cycles Per Issued Instruction` in all four reports) with `Eligible Warps Per Scheduler` far under 1 | Q4_K_M (30%), the 9B (22%) and tuned Q8_0 (71%, partly). The L1TEX stall alone cannot tell latency from bandwidth: BF16 at 81% DRAM has the highest share, 75% (V: `long_scoreboard` is 75% of its samples too). | More bytes in flight per warp: wider loads, loads issued before the first use, unrolling (see megakernel-tuning-techniques). |
| **Compute**? | `Issue Slots Busy %` and `SM Busy %` high (above ~60), a pipeline named at its limit | None of the four: highest is Q4_K_M at 28% | Cheaper decode arithmetic: fewer instructions per weight. |
| **Too few warps**? | `Active Warps Per Scheduler` 2 to 4 of a maximum of 12, `Theoretical Occupancy` 17 to 33%, the Occupancy text names registers and shared memory | All four. It is a cause of latency-bound, not a separate verdict: Volkov shows ILP can replace warps (see reference.md) | Fewer registers or less shared memory per block (more blocks), or more independent loads per warp. |

First read: DRAM % high means stop tuning loads; DRAM % low with L1TEX stalls means loads are the lever.

## The four reports (R; position 10; 132 blocks x 256 threads, 66 x 256 for the 9B)

| Counter | BF16 0.6B | Q8_0 tuned 0.6B | Q4_K_M 0.6B | Q4_K_M 9B |
|---|---|---|---|---|
| Duration (ms, profiled) | 2.25 | 1.36 | 2.00 | 36.02 |
| DRAM throughput, % of peak (GB/s) | 81.4 (534) | 71.3 (467) | 30.1 (198) | 22.2 (145) |
| Compute (SM) %, Issue Slots Busy % | 8.1, 6.6 | 21.1, 18.1 | 30.5, 28.1 | 22.3, 18.9 |
| Active / eligible warps per scheduler | 4.0 / 0.08 | 4.0 / 0.22 | 4.0 / 0.38 | 2.0 / 0.21 |
| Warp cycles per issued instruction | 60.6 | 21.9 | 14.1 | 10.6 |
| of which waiting on an L1TEX load | 75% | 66% | 57% | 66% |
| L1/TEX hit %, L2 hit % | 3.1, 12.5 | 77.4, 21.7 | 85.7, 31.7 | 88.4, 9.4 |
| Registers per thread | 123 | 95 | 91 | 142 |
| Static / dynamic shared per block | 23.0 KB / 0 | 23.0 KB / 0 | 23.0 KB / 0 | 0 / 88.9 KB |
| Block limit: registers / shared / warps | 2 / 2 / 6 | 2 / 2 / 6 | 2 / 2 / 6 | 1 / 1 / 6 |
| Theoretical occupancy % | 33.3 | 33.3 | 33.3 | 16.7 |
| SASS instructions in the object (cuobjdump) | 5,848 | 4,088 | 8,576 | 25,440 |

Reading across: BF16 is at the DRAM ceiling (L1 hit 3%: its 128-bit loads are read once). Q8_0
tuned, Q4_K_M and the 9B read bytes (`LD.E.U8`, `LDG.E.EF.U16`), hit L1 on the neighbours of
every sector and issue far more instructions to move fewer bytes. Good: DRAM % close to what the
format's bytes allow. Bad: under 60 with L1TEX stalls. **The 9B's 22% is the biggest gap.**

## Blocks per SM, and what stops one more (R, from Occupancy)

`Block Limit Registers`, `Block Limit Shared Mem`, `Block Limit Warps` and `Block Limit SM`
are the four ceilings; the smallest wins and the Occupancy text names it ("limited by the number
of required registers, and the required amount of shared memory"). On the 4070 Ti SUPER: 65,536
registers an SM (allocated per warp in units, so 142 registers are charged as 144:
`launch__registers_per_thread_allocated`), 102,400 B of shared memory less 1,024 B a block, 1,536
threads. So 256-thread blocks need at most 128 registers for 2 blocks, and 3 blocks would need 85.
The 9B's 142 registers and 88.9 KB each stop a second block: fixing one changes nothing. The
build's range is [1, 4] blocks for the 0.6B (`docs/FUSION.md`); BF16 measured 2.27 ms at 2,
2.29 at 1, 2.30 at 3, 2.43 at 4 (`src/config/config.hpp`).

## What each warp waits for, and which instructions (needs the sampling sections)

The command above does **not** sample stalls: its report says `smsp__pcsamp_sample_count could
not be found` and its SASS page has no `Warp Stall Sampling` column (V). Two commands that do
(V, BF16, same kernel and launch flags, `-o`/`-f` as above):

```bash
ncu --section SourceCounters --section WarpStateStats --section LaunchStats --section Occupancy \
    --section SpeedOfLight ...                       # 18 passes, 2.3 s: sampling + the essentials
ncu --set detailed --section WarpStateStats --section SchedulerStats --section InstructionStats ...
                                                     # 24 passes, 2.8 s; the 9B report's command, 26 passes, 14.8 s
ncu --import <r>.ncu-repz --page source --print-source sass --csv > r.csv      # reads a file
python3 -I .claude/skills/ncu-megakernel/scripts/ncu_top.py r.csv 15           # hot instructions
```
Both gave the same top instructions and sample shares for BF16 (about 381,000 samples over
5,848 instructions, within 0.3%); `--set full` (45 passes, 4.2 s) added nothing for this question.
What it shows (ncu charges a stall to the **consumer** of the load, not the load: D, Guide 2.4.7):
- BF16 (V): `long_scoreboard` is 75% of samples, `barrier` 12.5%. 69% of samples sit on
  `IMAD.U32 R, R, 0x10000` and `SHF.L.U32 R, R, 0x10`, the BF16-to-float shifts that consume
  a `LDG.E.128`. So a kernel at 81% DRAM still reports "memory-latency-bound" text: read DRAM %.
- The 9B (R): 66% `long_scoreboard`, 11.7% `wait`, 9.4% `selected`, 6.6% `barrier`; 62% of
  samples on `SHF`, the shifts that consume a just-loaded byte. 354 M executed 8-bit generic `LD`
  instructions requested 1.18 G sectors, 830 M of them "excessive" (uncoalesced), against 51 M
  16-bit and 15 M 32-bit loads (counts differ from the per-line view's: use to rank, not count).
- `barrier` stalls land on `BRA`, `BSSY` and `EXIT` (BF16: 60%, 19%, 6%), the instructions after
  a `BAR.SYNC`. They are block syncs and the wait at the grid barrier together (thread 0 spins,
  the other warps wait at `__syncthreads`); the two cannot be separated in this view.

**Which phase** is slow is not available from the command line. `--set pmsampling` (V: 5
passes, 1.7 s, runs and finishes) collects a time line (the section's own description: "Timeline
view of PM metrics sampled periodically", 2 us interval, 26.9 MB buffer) but `--page details`
prints only that header, and `--page raw` only launch-wide averages. The time line is a chart
in the GUI (`ncu-ui`, installed, not tried); no CLI page shows it. Do not rely on it.

**Source lines** (V, run on 2026-12-02 by the line-info agent, SASS identity re-checked by the
orchestrator) need a build with `-lineinfo`, branch `build/cuda-lineinfo` commit `54b192a`
(one `add_compile_options` line in `CMakeLists.txt`); the tuning workspace will be built on it. With
and without the flag the megakernel's SASS, registers, stack and shared memory are identical on
all four models, so the profile is of the same machine code. Without it: `--print-source cuda`
prints `No lineinfo available to show CUDA-C source` (V) and the SASS page has no file or line.
Details, the command and the hottest 9B lines: [source-lines.md](source-lines.md). In short:
add `--import-source yes --source-folders <checkout>/src` to a sampling command, then
`ncu --import r.ncu-repz --page source --print-source cuda,sass --csv > src.csv` and
`python3 -I scripts/ncu_top.py src.csv 12`. Samples go to the innermost inlined line, so most
land on a header (`format_q4_k.hpp:64`), shared by every call site.

## Compare a candidate with the base without a GPU (R)

```bash
bash .claude/skills/ncu-megakernel/scripts/sizes.sh <base>/CMakeFiles/forward_pass.dir/src/megakernel/megakernel.cu.o <candidate .o>
```
Prints `REG`, `STACK` and `LOCAL` (spills show here), `SHARED`, the SASS instruction count (the
gate's own count) and the top load/store opcodes. On the BF16 and tuned Q8_0 objects: 123 regs,
5,848 instructions, `LDG.E.128` x112 against 95 regs, 4,088 instructions, `LDG.E.EF.U16` x80;
the same registers as ncu's Launch Statistics. Load widths show in the opcode suffixes (`.128`,
`.64`, `.U16`, `.EF` evict-first). A generic `LD.E.U8` (Q4_K_M and 9B objects) instead of `LDG.E`
means the compiler did not prove the pointer is global. `verify.sh gate` times; this does not.

## Traps

- **Replay.** ncu runs the launch once per pass, saving the memory the kernel can reach before
  the first pass and restoring what it wrote before each later one (Profiling Guide, Kernel
  Replay). For this kernel that is the barrier counter `MegaSync::arrived`, the KV cache and
  (9B) the delta-net state. V, 20 profiled runs (all four models, 5 to 45 passes, launches 0
  to 20, finest warp sampling, `--set full`): the barrier watchdog (`barrier_spin_limit`, 2^27
  polls) never tripped, `forward` never printed `a barrier gave up`, and the 8 generated tokens
  were identical to the unprofiled run every time, so the decode state after the replayed launch
  is right. If either ever fails, the profile is invalid: say so and stop.
- **`--replay-mode application`** works here (V, BF16, 8 passes): it reruns the whole of
  `forward` per pass (8 full runs, 8.3 s against 1.5 s for the same set with kernel replay),
  all with the same tokens and a 2.26 ms duration. It buys nothing for this kernel.
- **Profiled time against unprofiled time** (V, ms per step of `forward --megakernel`
  unprofiled, 2 runs of 21 steps, and the 141-step gate-length run): BF16 2.25 against 2.245 to
  2.257 (2.266); Q8_0 1.36 against 1.351 to 1.352 (1.382); Q4_K_M 2.00 against 1.957 to 2.017
  (1.982); 9B 36.0 against 35.17 to 35.22 (35.21), 2% higher. Use durations to rank phases or
  compare two profiles, never as a result. Cache and clock control (V, BF16): with `--cache-control
  none --clock-control none` the duration is 2.28 ms against 2.25 and SM frequency is 2.65 GHz in
  both; ncu warns "results may be inconsistent". Leave the defaults.
- **A profile never accepts.** Do not write "the profile shows it is faster".
- **One position, one prompt.** A profile at position 10 says little about long contexts.
- **Permissions.** ncu failing with `ERR_NVGPUCTRPERM` means this user may not read GPU
  counters (D: NVIDIA, https://developer.nvidia.com/ERR_NVGPUCTRPERM). It can come back after
  a reboot. Only the machine's owner can fix it (a driver option or device-node permissions);
  do not try `sudo`. On 2026-12-02 the machine had `RmProfilingAdminOnly: 1` in
  `/proc/driver/nvidia/params` yet ncu worked, and `/dev/nvidia-caps/nvidia-cap4324` to `4326`
  (created 12:39 that day) carry an ACL mark, `getfacl` on 4324 names this user (R). That fits
  NVIDIA's per-capability device nodes (D); a reboot recreates device nodes, so expect to lose
  it. Report the error to the owner and stop.

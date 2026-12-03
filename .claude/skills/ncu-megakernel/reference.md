# ncu-megakernel: sources and a glossary

Read on 2026-12-02 (text, not run): `ncu --help`, `ncu --list-sets`, `ncu --list-sections`
(ncu 2026.4.0), and these pages.

- Nsight Compute Profiling Guide, https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html:
  Kernel Replay (`#kernel-replay`: "Before the first pass, the tool saves the GPU memory the
  kernel can access"; before later passes "the subset of memory the kernel wrote is restored");
  Application Replay (`#application-replay`); caches flushed and SM clocks locked by default
  (`#overhead`, `#clock-control`, `#cache-control`); 2.4.7 Warp Stall Reasons
  (`#warp-stall-reasons`); 2.5.2 Warp Sampling (`#warp-sampling`: sampled metrics "are
  correlated with the individual executed instructions but don't have any time resolution");
  2.6 Reproducibility (`#reproducibility`: "Enable line-table information, such as
  `-lineinfo`, when source-page diagnosis is required"); occupancy limit metrics
  (`launch__occupancy_limit_registers`, `_shared_mem`, `_warps`, `_blocks`, `_barriers`).
  The page text was fetched in two parts of about 100k characters; the last 37k were not read.
- Nsight Compute CLI, https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html:
  `--page source` with `--print-source sass|ptx|cuda|cuda,sass`; `--import-source` ("If
  available from -lineinfo, correlated CUDA source files are permanently imported into the
  report", default off); `--source-folders`; `--import-sass` (default on; turning it off "removes
  most source-related metrics"); `--set` default `basic`; `--replay-mode kernel|application|
  range|app-range`. The page does not mention `ERR_NVGPUCTRPERM`.
- ERR_NVGPUCTRPERM, https://developer.nvidia.com/ERR_NVGPUCTRPERM (seen through a search
  summary, not fetched in full): a permission failure on GPU performance counters; the fixes
  it lists are running as root or with `CAP_SYS_ADMIN` (`CAP_PERFMON` from driver R565) and the
  module option `NVreg_RestrictProfilingToAdminUsers=0`, or per-capability device nodes.
  Forum reports say the option does not always fix it. All need the machine's owner.
- Volkov, "Better Performance at Lower Occupancy", GTC 2010,
  https://www.nvidia.com/content/GTC-2010/pdfs/2238_GTC2010.pdf (text read): Little's law
  (needed parallelism = latency x throughput); slides 38-41 show 87% of pin bandwidth at 8%
  occupancy and 84% at 4% occupancy when each thread has many independent loads (14 `float4`).
  Measured by Volkov on 2010 GPUs (G80 to Fermi): the principle, not a number for this card.

Source lines: [source-lines.md](source-lines.md) (the `-lineinfo` build, the command, the
hottest 9B lines).

Third-party skill seen and not used: `cuda-profiling` at
https://www.skills.sh/mohitmishra786/low-level-dev-skills/cuda-profiling (installs through
`npx`; the page lists audit warnings; its workflow was cut off on the page, so its commands are
unverified). Not vendored.

## Stall reasons as NVIDIA defines them (Profiling Guide 2.4.7)

| Reason | Meaning | Likely cause here (inference, except the 9B's `long_scoreboard`) |
|---|---|---|
| `long_scoreboard` | waiting on an L1TEX (local, global, surface, texture) result | a global load not yet returned: latency; the 9B's 66% |
| `short_scoreboard` | waiting on a MIO (shared memory, not L1TEX) result | `LDS`, shuffles: the `xs` vector in shared memory |
| `barrier` | waiting for sibling warps at a `__syncthreads` | block-level sync, which includes waiting while thread 0 spins on the grid barrier |
| `wait` | waiting on a fixed-latency execution dependency | a chain of dependent arithmetic with no independent work between |
| `lg_throttle` | the local/global instruction queue is full | too many loads queued: widen rather than add loads |
| `mio_throttle` | the MIO instruction queue is full | too many shared-memory or special-function ops |
| `math_pipe_throttle` | the execution pipe is busy | compute-bound |
| `branch_resolving` | waiting for a branch target | the barrier spin and loop control |
| `selected` / `not_selected` | not stalls: the warp issued / was eligible but another issued | `selected` is the useful work |

Stall samples are charged to the instruction that waits, the consumer, not to the load that
makes it wait: look one or two instructions above a hot `SHF` or `FFMA` for the `LD`.

## Metric names worth knowing (`--page raw`)

`gpu__time_duration.sum`, `dram__bytes_read.sum` (5.17 GB for the 9B at position 10),
`gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`, `launch__registers_per_thread`,
`launch__shared_mem_per_block_dynamic`, `launch__occupancy_limit_registers`,
`sm__warps_active.avg.pct_of_peak_sustained_active`, `smsp__pcsamp_warps_issue_stalled_*`,
`l1tex__t_sector_hit_rate.pct`, `lts__t_sector_hit_rate.pct`, `profiler__replayer_passes`.

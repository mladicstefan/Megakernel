# comptime-megakernel

An LLM inference engine compiled for one model and one GPU. Everything the model or the
build fixes becomes a constant or a type before the program runs: tensor offsets, shapes,
the KV cache format, the GPU's SM count, architecture and memory, and the order in which
the GPU does its work.

First target: decode at batch size 1 of Qwen3-0.6B (BF16) on an RTX 4070 Ti SUPER, checked
against llama.cpp. The same source also decodes that model's Q8_0 and Q4_K_M files, and Qwen3.5-9B Q4_K_M.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-dark.svg">
  <img src="docs/img/speed.svg" alt="Tokens per second at 4,096 positions, this engine and llama.cpp's CUDA backend: Qwen3-0.6B BF16 379 and 335; Qwen3-0.6B Q8_0 569 and 454; Qwen3-0.6B Q4_K_M 644 and 522; Qwen3.5-9B Q4_K_M 90 and 103.">
</picture>

### Speed over 4,096 positions

| Model file | This engine | llama.cpp, CUDA backend | This engine against llama.cpp |
|---|---|---|---|
| Qwen3-0.6B BF16 | 379 tokens/s | 335 tokens/s | 1.13x |
| Qwen3-0.6B Q8_0 | 569 tokens/s | 454 tokens/s | 1.25x |
| Qwen3-0.6B Q4_K_M | 644 tokens/s | 522 tokens/s | 1.23x |
| Qwen3.5-9B Q4_K_M | 90 tokens/s | 103 tokens/s | 0.88x |

Measured on 2026-12-03 on the RTX 4070 Ti SUPER, one process at a time. A position is one
token, and 4,096 is the most the KV cache holds in this build. The engine's number is
`forward --megakernel --generate 4083` on a prompt of 14 tokens: 4,096 steps at a mean of
2.638 ms for BF16, and 1.757 ms, 1.553 ms and 11.066 ms for the other three. Three runs of
each agree to 0.01 ms. llama.cpp's is `llama-bench -ngl 99 -p 0 -n 4096 -r 3` at release
b12200.

A step gets slower as the context grows, because attention reads every earlier position.
Over the first 141 positions the engine decodes at 442, 735, 893 and 93 tokens/s, and
llama.cpp over its first 128 at 384, 549, 651 and 104. Nsight Compute measured the memory
bandwidth in use over one step at a short context: 81% of the card's peak for BF16, 71%
for Q8_0 and 73% for the 9B.

The engine is faster than llama.cpp on the three files of Qwen3-0.6B and slower on
Qwen3.5-9B. BF16's row kernel loads 128 bits at a time and runs near the card's memory
limit. Q8_0, Q4_K, Q5_K and Q6_K have row kernels tuned for this card, in
`src/config/tuned/`. The 9B runs one block per SM where the small models run two, because
its registers and its shared memory each leave no room for a second. A second block needs a
change to the schedule, which the tuning gate does not allow.

In every diagram below, teal marks what is fixed at compile time and orange marks what
arrives at run time.

## Build and run

```bash
cmake -S . -B build -DMODEL_GGUF=$PWD/models/Qwen_Qwen3-0.6B-bf16.gguf
cmake --build build -j
ctest --test-dir build

# Token IDs in, token IDs out.
build/engine --tokens tests/data/models/Qwen_Qwen3-0.6B-bf16/planets/tokens.txt --generate 32
```

The engine takes and prints token IDs. It has no tokenizer yet.

The build is for the GPU in the machine that configures it. At every configure a probe asks
the CUDA runtime for device 0, and CUDA compiles for that card's architecture alone. The RTX
4070 Ti SUPER and the RTX 5070 are types in `src/config/gpu_catalogue.hpp`; any other Nvidia
card gets a type generated from what the driver reports. A GPU type holds the card's facts only:
the megakernel derives the range of blocks per SM that fit the model on that card, and runs
the build's preference (2, measured on the RTX 4070 Ti SUPER) moved into it.
`-DMK_GPU=Rtx5070` builds for a card that is not in the machine, and `-DMK_GPU=detected`
forces the generated type. `-DMK_N_CTX=<n>` (default 4096) caps the positions the KV
cache holds.

The model is a type too. CMake reads the file's `general.architecture` with the project's
own GGUF reader and builds the decoders for the header named after it, which names the
model type: `Qwen3` in `src/arch/qwen3.hpp`. That type
reads every number from `model.hpp`, so another qwen3 model is another `-DMODEL_GGUF` and
nothing else. A model the megakernel cannot run fails to compile with the reason.

## How it works

### 1. The model becomes a header

A build tool, `gguf2hpp`, reads the front of the GGUF file and writes `model.hpp`. That
header holds every tensor's name, shape, dtype and byte offset as `constexpr` tables. The
engine is compiled against it, so a tensor's address is a constant in the kernel.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/pipeline-dark.svg">
  <img src="docs/img/pipeline.svg" alt="The GGUF header is turned into model.hpp, which the compilers combine with config.hpp into one engine binary.">
</picture>

Both inputs to the compiler are fixed before the engine exists. Only token IDs arrive
later.

### 2. Start-up refuses anything it was not built for

The engine maps the file and compares its size and header hash with the constants in
`model.hpp`. Then it compares the GPU's SM count with the GPU type in the configuration.
Only after both checks does it copy the tensor data into one device allocation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/startup-dark.svg">
  <img src="docs/img/startup.svg" alt="Start-up checks the file, then the GPU, then uploads; a failed check exits before anything reaches the GPU.">
</picture>

A wrong file or a wrong GPU stops the engine before any weight is uploaded. Without
`--tokens` the engine proves the upload with a checksum per tensor.

### 3. The configuration is a type

One struct names every build choice. It is a template over the model and the GPU, and
each kernel is a template over it, so a choice is a constant inside the kernel and never a
flag. Four of the members are types themselves, and each has a small interface that the
compiler checks. The block size is derived from the model, the context length is the build's
`MK_N_CTX` capped by the model's, and the reference pass's block size and the barrier's spin
limit are named members. What holds on every Nvidia GPU, such as the warp size, is a named
constant in `src/config/platform.hpp`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/config-dark.svg">
  <img src="docs/img/config.svg" alt="EngineConfig&lt;Model, Gpu&gt; has eight members; three are types checked by a concept, n_ctx is MK_N_CTX capped by the model's context length, threads derive from the model, the reference block size, the barrier's spin limit and the preferred blocks per SM are values, and the grid moves that preference into the range of blocks per SM the model and the GPU allow.">
</picture>

To swap a component, name another type in the struct. A grid that cannot run the model
fails a `static_assert` when the kernel is compiled. So do blocks whose shared memory does
not fit on an SM or exceeds what the card gives one block, a KV cache that does not fit in the GPU's
memory or is longer than the model's context, and device code compiled for another
architecture than the GPU type's.

### 4. The megakernel runs a whole step in one launch

A kernel launch costs more than reading a small matrix, so one launch per operation can
never be fast. The megakernel is launched once per token. All 132 blocks walk the same
list of phases, and a barrier after each phase makes every block wait until all of them
have finished it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/megakernel-dark.svg">
  <img src="docs/img/megakernel.svg" alt="One launch runs embed, 28 layers and the logits; a layer is six phases that pass buffers to each other, with a barrier after each.">
</picture>

A thick bar is a barrier, where all 132 blocks arrive before any continues. The phase
order is a type list. A `static_assert` rejects any order in which a phase reads a buffer
that no earlier phase wrote.

### 5. A matrix is split by a proven schedule

One `constexpr` function gives each of the grid's 1,056 warps a contiguous run of a
matrix's rows. A compile-time check walks every warp and proves that each row has exactly
one. Inside a warp, each of the 32 lanes reads 16 bytes, so the warp reads 512 contiguous
bytes per step.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/row-schedule-dark.svg">
  <img src="docs/img/row-schedule.svg" alt="Rows of a BF16 matrix are divided among warps; a warp reads one row as 32 lanes of 16 bytes.">
</picture>

The split depends only on the row count and the warp count, and both are compile-time
constants.

### 6. Each implementation is checked against the one before it

llama.cpp is the outside reference. A slow reference pass, with one kernel per operation,
is compared with a llama.cpp dump of every tensor. The megakernel is compared with the
reference pass, phase by phase, on the same inputs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/checks-dark.svg">
  <img src="docs/img/checks.svg" alt="The reference pass is checked against llama.cpp and the megakernel against the reference pass; the engine uses the megakernel.">
</picture>

All three generate the same 32 tokens for the test prompt. The megakernel's attention
differs more because K and V are rounded to BF16 on their way into the cache. With a
32-bit cache the difference is 3.7e-6.

### 7. Where a step's time goes

One decode step over 141 positions takes 2.30 ms. The parts were measured by building the
kernel with pieces switched off.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/step-time-dark.svg">
  <img src="docs/img/step-time.svg" alt="A 2.30 ms step: 0.14 ms launch and barriers, 0.51 ms output matrix, 1.57 ms layers, 0.08 ms attention; at the memory read rate the same work would take 1.92 ms.">
</picture>

| Part | Measured | At the memory read rate |
|---|---|---|
| launch, token read-back and all 170 barriers | 0.14 ms | 0 |
| the output matrix (311 MB) | 0.51 ms | 0.50 ms |
| the 28 layers' matrices (881 MB) | 1.57 ms | 1.41 ms |
| attention, at about 70 positions | 0.08 ms | 0.01 ms |

The output matrix already runs at the memory limit. The layers are 11% above it.

## What is still open

| Item | State |
|---|---|
| Another qwen3 model | A model is a type, `Qwen3`, behind the `ModelSpec` concept, and another size is another `-DMODEL_GGUF`. Three files of Qwen3-0.6B run: BF16, Q8_0 and Q4_K_M. No second size has run. A step that needs more than 48 KB of shared memory per block gets dynamic shared memory, up to the card's limit. Only crafted models have used it. |
| Quantized weights | BF16, Q8_0, Q4_K, Q5_K and Q6_K are format types, one header each, and a layer's formats come from its own tensors. Q5_K has run only inside the Qwen3.5-9B file. |
| Tuning the row kernels | A gate, `tune/gate.py`, accepts a change to the megakernel only when a whole step gets faster on a real model and the output still agrees with the reference pass and with llama.cpp (`docs/TUNING.md`). Four row kernels found that way are in `src/config/tuned/`, for Q8_0, Q4_K, Q5_K and Q6_K. They took Qwen3.5-9B from 28 to 93 tokens/s at a short context. |
| Another model architecture | Two exist, qwen3 and qwen35. An architecture is a header in `src/arch/`, named for it, whose kinds of layer each name their operations in order. The megakernel's phases are cut from that list at compile time. A third needs four things. Its op list goes in `src/megakernel/phases.hpp`. Each operation it lacks needs a body in `src/megakernel/ops/`, its effects in `phases.hpp` and its run in `megakernel.cu`. Its reference pass goes in `src/reference/forward.cu`, and its llama.cpp fixtures in `tests/data/models/`. GLM4 is the next candidate; it has not been built or run. Qwen3.5-9B Q4_K_M decodes at 90 tokens/s against llama.cpp's 103 over 4,096 positions and matches the engine's reference pass. Its tensor by tensor comparison with llama.cpp does not pass yet. |
| Predicted speed | A cost model prices a step from the bytes it reads, and the gate prints the prediction next to the measurement. It prices every format at BF16's read rate, so it is too optimistic for quantized files. |
| Checks at a long context | Over 4,096 positions the megakernel's token equals the reference pass's at every position on BF16, Q8_0 and Q4_K_M. On Q4_K_M one layer's attention output at one position is outside the tolerance, 1.05e-05 against 5e-06 in cosine distance, with and without the tuned row kernels. BF16 is at 4.79e-06. The tolerance was set on short contexts. The 9B has not been checked at this length, because the reference pass takes more than 25 minutes there. |
| Another GPU | A GPU is one type. The build finds the installed one, or `-DMK_GPU` names one. `Rtx5070` compiles for sm_120. It has not been run, and its capacity comes from the specification. A card with no type in the catalogue builds with a generated one. Its blocks per SM are derived from the driver's limits; the preference within that range was measured on the RTX 4070 Ti SUPER only. |
| KV cache below 16 bits | Would be a new format type. None exists. |
| One launch for many tokens | Still one launch per token. |
| Text in, text out | No tokenizer yet. |

## Where to read more

- `ROADMAP.md`: the targets and the measurements so far.
- `docs/PLAN.md`: how each finished phase was built and proven.
- `docs/FUSION.md`: how the megakernel is generated from typed operations and what the
  compiler proves about it.
- `docs/QWEN35.md`: the design for the second architecture.
- `CLAUDE.md`: the layout of the repository, the build options and the working rules.

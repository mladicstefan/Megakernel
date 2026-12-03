# comptime-megakernel

An LLM inference engine compiled for one model and one GPU. Everything the model or the
build fixes becomes a constant or a type before the program runs: tensor offsets, shapes,
the KV cache format, the GPU's SM count, architecture and memory, and the order in which
the GPU does its work.

First target: decode at batch size 1 of Qwen3-0.6B (BF16) on an RTX 4070 Ti SUPER, checked
against llama.cpp.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-dark.svg">
  <img src="docs/img/speed.svg" alt="Tokens per second: this engine 436 and llama.cpp 381 at 141 positions; 416 and 369 at 1,037 positions; goal 450; estimated ceiling 520.">
</picture>

| Positions decoded | This engine | llama.cpp, CUDA backend |
|---|---|---|
| 141 | 433 to 440 tokens/s | 381 tokens/s |
| 1,037 | 416 tokens/s | 369 tokens/s |
| 4,013 | 372 tokens/s | not measured |

All numbers are measured on the RTX 4070 Ti SUPER. The ceiling is an estimate: one step
reads 1.19 GB of weights, and a simple kernel on this GPU reads 623 GB/s.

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
not fit on an SM or exceeds a block's 48 KB, a KV cache that does not fit in the GPU's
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
| Another qwen3 model | A model is a type, `Qwen3`, behind the `ModelSpec` concept, and another size is another `-DMODEL_GGUF`. Checked on crafted shapes; no second real model has run. Qwen3-4B does not fit the megakernel's static shared memory. |
| Another model architecture | Two exist, qwen3 and qwen35. An architecture is a header in `src/arch/`, named for it, whose kinds of layer each name their operations in order. The megakernel's phases are cut from that list at compile time. A third needs four things. Its op list goes in `src/megakernel/phases.hpp`. Each operation it lacks needs a body in `src/megakernel/ops/`, its effects in `phases.hpp` and its run in `megakernel.cu`. Its reference pass goes in `src/reference/forward.cu`, and its llama.cpp fixtures in `tests/data/models/`. GLM4 is the next candidate; it has not been built or run. |
| Another GPU | A GPU is one type. The build finds the installed one, or `-DMK_GPU` names one. `Rtx5070` compiles for sm_120. It has not been run, and its capacity comes from the specification. A card with no type in the catalogue builds with a generated one. Its blocks per SM are derived from the driver's limits; the preference within that range was measured on the RTX 4070 Ti SUPER only. |
| KV cache below 16 bits | Would be a new format type. None exists. |
| One launch for many tokens | Still one launch per token. |
| Text in, text out | No tokenizer yet. |

## Where to read more

- `ROADMAP.md`: the targets and the measurements so far.
- `docs/PLAN.md`: how each finished phase was built and proven.
- `CLAUDE.md`: the layout of the repository, the build options and the working rules.

# comptime-megakernel

An LLM inference engine compiled for one specific model. A build-time tool, `gguf2hpp`,
reads the front of a GGUF file and writes `model.hpp`: constexpr facts about the model
(tensor names, shapes, dtypes, offsets, hyperparameters, a hash). The engine compiles
against that header, so the model is known at compile time. The engine's goal is a single
persistent CUDA kernel that runs a whole decode step, with its schedule computed at compile
time.

First target: decode only, batch size 1, Qwen3-0.6B BF16 (`models/Qwen_Qwen3-0.6B-bf16.gguf`),
on an RTX 4070 Ti SUPER (66 SMs, sm_89). Correctness reference: llama.cpp.

Status and next steps: `ROADMAP.md` (milestones) and `docs/PLAN.md` (engine phases).

## Layout

Components live in directories under `src/`, executables under `apps/`, and tests mirror
`src/`. `src/` is the one include root: write every project include relative to it
(`#include "weights/weights.hpp"`). One top-level `CMakeLists.txt` builds everything.

- `src/base/`: `host_device.hpp`, `numeric.hpp` (BF16 and IEEE half), `cuda_try.hpp` (`MK_TRY`).
- `src/gguf/`: `reader.{hpp,cpp}` (Cursor, MappedFile, `parse()`), `emitter.{hpp,cpp}`
  (`emit()`).
- `src/model/`: `model_types.hpp` (the types generated headers use).
- `src/config/`: `config.hpp` (the configuration types every kernel is a template over,
  `EngineConfig<Model, Gpu>`), `build.hpp` (`BuildModel` and `BuildConfig`, what this build
  names; only a build with a decoder has them), `model_spec.hpp` (`ModelSpec`, what a
  decoder needs from a model, and `ModelMatrices`, its matrices as typed handles: its layers
  as `LayerRuns`, runs of consecutive layers of one kind, a kind being a type that names a
  layer's `Phases` and its `Matrices`, a tuple of handles in the formats its tensors have;
  `run_lengths` finds the runs and `for_each_layer` visits each layer with its run),
  `gpu_catalogue.hpp` (GPUs as types: who each is,
  what it holds, the driver's per-SM limits, and its prices, each a `Rate` with its `Source`,
  unmeasured where nobody measured; the rule that matches a driver's name to one),
  `gpu.hpp` (`BuildGpu`, the one this build is for), `kv_format.hpp` (KV cache formats as types),
  `weight_format.hpp` (weight formats as types: the `WeightFormat` concept, the registry
  `FormatOf<DType>`, and `Matrix`, a tensor handle whose type is its format and shape),
  `format_bf16.hpp` (`BF16` and its row kernel), `format_q8_0.hpp` (`Q8_0` and its row
  kernel), `format_q4_k.hpp` (`Q4_K` and its row kernel), `format_q5_k.hpp` (`Q5_K`, which
  shares Q4_K's scales), `format_q6_k.hpp` (`Q6_K`), `formats.hpp` (every format, which
  architecture headers include; another format is another such header and its line there),
  `checksum_kernel.hpp` (the weights' checksum
  kernel's launch as a type), `platform.hpp` (what holds on every Nvidia GPU: the warp
  size, the full-warp mask, the static shared memory limit).
- `src/arch/`: one header per architecture, named for its `general.architecture`, which
  defines the model type, every member read from `model.hpp`, and names it `ArchModel`:
  `qwen3.hpp` (`Qwen3`, whose kind of layer is `Qwen3::Block<dtypes>`, each layer's from its
  own tensors, which names its operations `AttentionLayerOps`, `LayerPhases`, its seven
  matrices and its trace's tensors; and a
  layer's `LayerOffsets`, `offsets_of` and `LayerTrace`, the union of every kind's);
  `qwen35.hpp` (`Qwen35`, Qwen3.5: each layer's kind from its own tensors, a gated delta net
  `Qwen35::DeltaNet<dtypes>` or a gated attention `Qwen35::Attention<dtypes>`, each naming its
  operations, phases, matrices, trace tensors and the tensors the megakernel writes, every
  tensor proven
  against its kind and the kinds against `full_attention_interval`).
- `src/weights/`: `weights.{hpp,cu}` (the weights on the GPU), `verified_file.hpp`,
  `verified_device.hpp` (the device check `Megakernel::make` requires), `checksum.hpp`.
- `src/megakernel/`: `megakernel.{hpp,cu}` (one kernel launch per decode step: which body
  each operation runs on which of a layer's tensors and buffers, a phase as the fold of its
  operations, the embedding and the barrier), `ops/*.hpp` (the operations' device bodies, one
  header per computation: `rms_norm`, `load`, `matvec`, `add`, `swiglu`, `rope`, `attention`,
  `conv`, `gates`, `delta_rule`, `gated_rms_norm`, `logits`, and `device` for the helpers they
  share; bodies only, no effects), `delta_net.hpp` (the gated delta net's arithmetic for the
  values one lane holds, which the kernel runs and a host test checks),
  `schedule.hpp` (the row split, the capacity proofs the kernel asserts and the range of
  blocks per SM a GPU type allows, as constexpr functions over plain numbers), `effects.hpp` (ops' effects as types: buffers with a scope
  and a size, partitions, accesses; the hazard checker, the phase generator and its DP
  minimum; a launch's barriers, a block's threads, shared memory and each Block buffer's
  place in one dynamic array, state bytes per position and of a fixed size, and traffic,
  derived from the effects), `phases.hpp` (the megakernel's
  buffers, its operations' effects, matrices and threads, a phase as `PhaseOf` its
  operations, the op lists kinds name as `Ops` (`AttentionLayerOps`, `GatedAttentionLayerOps`,
  `DeltaNetLayerOps`), a kind's phases as the generator's cut of them (`KindPhases`), which
  the kernel asserts equal to the phase lists kinds name (qwen3's `LayerPhases`, qwen35's
  `GatedAttentionPhases` and `DeltaNetPhases`), and a decode step's schedule, one run of a
  kind's phases for each run of the model: the one description of what each operation
  touches; `megakernel.cu` defines what each runs, out of line per kind when a model has
  more than one; a State buffer's slots,
  one per layer whose kind declares it, and `fits_device`; and `Grid`, the threads
  every phase accepts, the configuration's preferred blocks per SM moved into the range
  that fits, and its shared memory: `__shared__` arrays up to 48 KB, one array of dynamic
  shared memory past it, which `megakernel.cu`'s `BlockArray` chooses at compile time),
  `cost.hpp` (a step's floor, its prediction under the GPU's prices,
  and merge dominance; the kernel includes none of it).
- `src/reference/`: `forward.{hpp,cu}` (the reference forward pass the megakernel is
  checked against; one simple kernel an op for both architectures), `rope.hpp` (the RoPE
  table both decoders read), `trace.hpp` (a step's `Trace`, and `for_each_tensor`, which names
  each layer's tensors by its kind), `compare.hpp`.
- `src/decode/`: `greedy.hpp` (token IDs in, token IDs out), `positions.hpp` (the position
  count, and `default_generate`, the apps' default for `--generate`).
- `apps/engine/main.cpp`: the engine. `apps/gguf2hpp/main.cpp`: the `gguf2hpp` CLI.
  `apps/forward/main.cpp`: the `forward` CLI, which decodes token IDs with the megakernel
  or the reference pass, checks the first against the second, and the second against a
  llama.cpp dump. `apps/gguf_architecture/main.cpp`: prints a GGUF's
  `general.architecture`, with `--header-hash` the header hash that keys test fixtures, or
  with `--tokens` a prompt of the model's own token IDs; CMake runs it at configure time. `apps/gpu_probe/main.cu`: asks the
  CUDA runtime for the GPU and writes `build_gpu.hpp`; CMake runs it at configure time.
  `apps/cost/main.cpp`: prints the build's floor and prediction for a decode, and checks a
  measurement against them; host code, built with `forward`, run by the perf gate.
- `tools/reference/`: the llama.cpp harness that makes the dumps (its own CMake project).
- The tuning workspace (`docs/TUNING.md`): `tune/gate.py`, the one entry command an agent
  tuning the megakernel calls, and `tune/ledger.tsv`, one row per attempt; `tools/guard/`, the
  judge it runs (`docs/GUARD.md`); `src/config/tuned/`, row kernels tuned for a (format, GPU)
  pair, which `RowKernelOf` in `weight_format.hpp` selects; the `tune-megakernel`,
  `ncu-megakernel` and `megakernel-tuning-techniques` skills.
- `tests/`: `gguf/reader_test.cpp` and `gguf/emitter_test.cpp` (one gtest binary,
  `reader_test`); `weights/checksum_test.cpp`, `base/numeric_test.cpp`,
  `reference/compare_test.cpp`, `reference/trace_test.cpp`, `reference/rope_test.cpp`,
  `decode/positions_test.cpp`, `megakernel/schedule_test.cpp`, `megakernel/effects_test.cpp`,
  `megakernel/phases_test.cpp`, `megakernel/cost_test.cpp`, `megakernel/delta_net_test.cpp`,
  `config/model_spec_test.cpp`,
  `config/gpu_catalogue_test.cpp` and `config/weight_format_test.cpp` (one binary,
  `host_test`); `config/formats_device_test.cu` (each format's row kernel against its
  `weight()`, and its read rate: compiled in every build, run only in a build for a model);
  `megakernel/neg/*.cpp` (schedules, block sizes and grids that must fail to
  compile, each with the message ctest's `effects.*` and `grid.*` tests match);
  `arch/neg/` (a made-up qwen35 `model.hpp`: `arch/qwen35.hpp` proves it, and each fact
  broken fails with the message ctest's `arch.*` tests match);
  `weights/weights_test.cpp` (needs `MODEL_GGUF` and a GPU);
  `megakernel/watchdog_test.cpp` (binary `megakernel_test`: 10,000 megakernel steps, needs
  a model with a forward pass and a GPU); `smoke_test.cpp`.
- `tests/data/`: `toy.gguf` (384 bytes, the main fixture), `vocab.gguf` (a vocabulary for
  `gguf_architecture --tokens`), `make_test_gguf.py`, and a uv venv with gguf-py
  (`tests/data/.venv/bin/python -I`). `prompts/<id>/prompt.txt`: the text every model
  decodes. `models/<name>/`: what one model file is expected to produce, its token IDs for
  each prompt included, keyed by its header hash in `header_hash.txt` (`models/README.md`).
  A model with no set still gets every test that needs no stored value, decoding 14 of its
  own normal tokens; no test's source or `CMakeLists.txt` holds a stored value.
- `models/`: real models, gitignored, may be missing. Tests that need one skip.
- `build/generated/`: headers gguf2hpp writes (`toy.hpp`, `qwen.hpp` if the model exists,
  `model.hpp` for the engine), `build_gpu.hpp`, which `gpu_probe` writes, and
  `model_tokens.txt`, the prompt a model with no fixture set decodes.
- `.claude/skills/verify-megakernel/`: the project's verification skill.

## Build and test

```bash
cmake -S . -B build && cmake --build build -j && ctest --test-dir build
```

- **Engine:** the target exists only when configured for a model:
  `-DMODEL_GGUF=$PWD/models/Qwen_Qwen3-0.6B-bf16.gguf`. Use a separate build directory
  for that. The configure reads the file's `general.architecture` with the project's
  reader (`gguf_architecture`, compiled at the first configure). A name of `[a-z0-9_]`
  whose header `src/arch/<name>.hpp` exists gets the decoders and `forward`, which include
  that header (`-DMK_ARCH_HEADER`) and run its `ArchModel`; any other builds the engine
  that uploads and checksums. Another model of an architecture with a header is another
  `MODEL_GGUF` and no edit; another architecture is another header and no other edit.
- **GPU:** the default, `-DMK_GPU=detect`, builds for the GPU in this machine. At every
  configure `gpu_probe` asks the CUDA runtime for device 0 (under `CUDA_VISIBLE_DEVICES`) and
  writes `build/generated/build_gpu.hpp`. A card that has a type in
  `src/config/gpu_catalogue.hpp` gets it (its numbers are `static_assert`ed against the
  driver's); any other Nvidia card gets a generated `DetectedGpu`. Every GPU type carries the
  driver's per-SM limits (`threads_per_sm`, `max_blocks_per_sm`, `max_dynamic_shared_bytes`),
  which `DetectedGpu` takes from the driver, and no tuning value: the megakernel derives the
  range of blocks per SM from them and the model, and `EngineConfig::preferred_blocks_per_sm`
  picks within it.
  `-DMK_GPU=detected` forces the generated type. `-DMK_GPU=<type>` names a catalogue type for
  a GPU that is not here (`Rtx5070` compiles but has never run). The build compiles CUDA for
  the selected GPU's architecture alone, and ignores `CMAKE_CUDA_ARCHITECTURES`. No device is a configure error that names `-DMK_GPU=<type>`.
  Another GPU in the catalogue is a type in `gpu_catalogue.hpp` and a line in its
  `MK_GPU_CATALOGUE`.
- **Context cap:** `-DMK_N_CTX=<n>` (default 4096) is the most positions the KV cache holds,
  and `EngineConfig::n_ctx` is the smaller of it and the model's `context_length`. A value
  that is not a positive integer below 2^32 stops the configure with one message.
- **A rejected value does not stay:** a configure that rejects `MK_GPU`, `MK_N_CTX` or
  `MODEL_GGUF` drops it from the build directory's cache, so the next configure of that
  directory takes the default rather than the rejected value. A rejected `MK_GPU` that looks
  like a catalogue type names it.
- **Profiling:** device code is compiled with `-lineinfo` (measured: the megakernel's SASS and
  resources do not change), so `ncu` can attribute samples to source lines.
- **Sanitizers:** use a separate build directory with `-DENABLE_SANITIZERS=ON` (ASan and
  UBSan, host code only; use `compute-sanitizer` for kernels).
- **Offline configure of a new build directory:** reuse the fetched sources with
  `-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=$PWD/build/_deps/googletest-src` and
  `-DFETCHCONTENT_SOURCE_DIR_XXHASH=$PWD/build/_deps/xxhash-src`.
- **Real files and the real build:** use the **verify-megakernel** skill. It runs gguf2hpp
  on toy, Qwen and hostile GGUFs, compiles the generated headers with g++ and nvcc, and
  builds the engine. When a change alters user-facing behaviour, update its
  `features/*.md` in the same change.

## Language and style

- Host code is C++23 with GCC. **Anything nvcc compiles or includes is C++20:**
  `model_types.hpp`, generated headers, and all device code. A build compiles device code
  for one CUDA architecture, its GPU type's `cuda_arch`, and a `static_assert` on
  `__CUDA_ARCH__` in `gpu.hpp` rejects any other.
- Warnings are strict (`-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
  -Wold-style-cast` and more). Keep the build warning-free.
- Compile time only. A choice that the model or the build fixes is a type or a constant,
  never a run-time value or a flag. Add it to a configuration type in
  `src/config/config.hpp`, give its interface a concept, and prove what can be proven with a
  `static_assert`.
- No bare number in a kernel. Each has one owner: derived from the model or the GPU, a
  platform constant in `src/config/platform.hpp`, a named member of a configuration type
  with a comment that says what it is (and what was measured), a price on a GPU type (a
  `Rate` whose `Source` says measured, specification, estimated or unmeasured, and a comment
  that names the measurement), or a definition that stays (a hash constant, BF16's bit
  layout).
- Structs with public fields and member functions. No virtual, no inheritance for
  polymorphism, no exceptions (use `std::expected`), no `std::function` or `shared_ptr`.
  Templates and concepts where they earn it.
- Use the standard library when it is just as fast (for example, `unique_ptr` with a
  deleter rather than hand-written move operations). No abstraction nobody asked for.
- The GGUF file is untrusted:
  - Validate at the boundary.
  - Compare a length against the bytes remaining; never compute `pos + len`.
  - Use `memcpy` for unaligned reads.
  - Check an id before casting it to an enum.
- Comments say why, in one line. A known, accepted limitation is marked
  `// shortcut: <the limit>, <when to upgrade>`.
- Match the surrounding code's naming, comment density and idiom. Don't refactor code
  outside the task.

## Verification

- A change is done when the build is warning-free, ctest passes, the sanitizer build
  passes, and the behaviour is proven on the real artifact (the verify skill), not just
  "it compiles".
- At the end of a milestone, report each measurement next to what was expected, and
  explain any difference. Label numbers as measured or estimated.
- New non-trivial logic gets a test that fails when that logic breaks.

## Working agentically

Agents write the code; the user directs, reviews pull requests and merges them.

- **Subagents:** any that write, edit or review code run on `model: "opus"`. Any that
  only research or read run on `model: "sonnet"`.
- **One feature, one branch, one pull request.**
  - A feature is the smallest change that stands on its own: it builds, its tests pass,
    and it can be explained in one paragraph. A refactor, a new kernel, a default change
    and a doc update are four features, not one.
  - Branch from `master`. When a feature builds on a pull request that is still open,
    branch from that pull request's branch and use it as the base. This is a stack.
  - Keep one commit per pull request. Fold review fixes into that commit, then restack
    the branches above it.
  - The commit message is the pull request's description. Title: `type(scope): subject`.
    Body, with these headings and under 40 lines: `## Why`, `## What changed`,
    `## Verification`. Add `## Tradeoffs` or `## Blast radius` only when a reviewer would
    ask.
  - Work in a git worktree, never in the main checkout.
  - Push the feature branch and open the pull request with `gh pr create --base <base>`.
    A session may keep building the next feature on top without waiting for review.
  - Never push to `master` and never merge. The user does both.
  - While `gh` is not installed there are no pull requests. Then a session pushes each
    feature branch and merges it into its local `master` with `git merge --no-ff`, in
    stack order, so that every feature stays one merge commit. The user still pushes
    `master`.
- **Two sessions never edit the same files in the same checkout.** Parallel work goes in
  separate worktrees.
- At the end of a milestone, update `ROADMAP.md`. For phase-level changes, update
  `docs/PLAN.md`.
- **Reports:** top down (a one-paragraph overview, then the parts, then the details). Say
  what you skipped or couldn't check. Don't quiz the user. When a session leaves work
  behind, say which branch or files hold it.

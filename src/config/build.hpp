#pragma once
#include "config/config.hpp"

// The configuration this build is for: ArchModel, the model type that the header of the
// GGUF's general.architecture, src/arch/<architecture>.hpp, names, on the GPU that MK_GPU
// names. The apps and the decoders' explicit instantiations name it. Only a build with a
// decoder has one. nvcc compiles this header: C++20 only.
#ifndef MK_ARCH_HEADER
#error "MK_ARCH_HEADER is not defined: CMake builds a decoder only for an architecture with a header in src/arch/"
#endif
#include MK_ARCH_HEADER

namespace mk {
using BuildModel = ArchModel;
static_assert(ModelSpec<BuildModel>, "the architecture's ArchModel is not a ModelSpec");
using BuildConfig = EngineConfig<BuildModel, BuildGpu>;
static_assert(MegakernelConfig<BuildConfig>);
static_assert(DecoderConfig<LlamaCpuConfig<BuildModel>>);
} // namespace mk

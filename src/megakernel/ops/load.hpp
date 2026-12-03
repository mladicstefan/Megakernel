#pragma once
#include "megakernel/ops/device.hpp"

// A copy of a vector that other blocks wrote into the block's shared memory. Device code only;
// its effects are declared in phases.hpp. nvcc compiles this header: C++20 only.
namespace mk {
namespace {
// Copies n values that other blocks wrote into the block's shared memory.
template <MegakernelConfig C>
__device__ void load(const float* x, unsigned n, float* xs) {
    for (unsigned i = threadIdx.x; i < n; i += Grid<C>::threads) {
        xs[i] = fresh(x + i);
    }
    __syncthreads();
}
} // namespace
} // namespace mk

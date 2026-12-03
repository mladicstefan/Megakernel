#pragma once
#include "megakernel/phases.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

// What every operation's body uses: reads of other blocks' values, a block's sum, the rows a
// warp owns, and a Block buffer's array. The operations under ops/ are device code only, and
// megakernel.cu includes each, so the megakernel stays one translation unit; their effects are
// declared in phases.hpp, not here. nvcc compiles this header: C++20 only.
namespace mk {
namespace {
// Block buffer B's bytes, and where it starts in dynamic shared memory.
template <MegakernelConfig C, class B>
constexpr std::uint64_t kBufferBytes = B::bytes(shape_of<C>);
template <MegakernelConfig C, class B>
constexpr std::uint64_t kSharedOffset = fusion::shared_offset<B>(StepOps<C>{}, shape_of<C>);

// Block buffer B's array, of type T, at its place in the one array of dynamic shared memory.
template <MegakernelConfig C, class B, class T>
__device__ T& dynamic_array() {
    static_assert(sizeof(T) == kBufferBytes<C, B>,
                  "a shared array is not the bytes its Block buffer declares in phases.hpp");
    static_assert(kSharedOffset<C, B> % alignof(T) == 0,
                  "a Block buffer starts off its values' alignment in dynamic shared memory");
    extern __shared__ float4 dynamic_shared[]; // 16-byte aligned
    return *reinterpret_cast<T*>(reinterpret_cast<unsigned char*>(dynamic_shared) +
                                 kSharedOffset<C, B>);
}
// How a function declares Block buffer B's array T: `__shared__ BlockArray<C, B, T> name;`.
// Within the static limit it is T, a plain __shared__ array, the code qwen3 gets; past it, an
// empty object that indexes and decays as T does, into B's place in dynamic shared memory, and
// that nothing reads, so it keeps no byte. Not a function that returns a reference: indexing
// through one changes qwen3's SASS.
template <MegakernelConfig C, class B, class T>
struct DynamicArray {
    __device__ auto& operator[](unsigned i) const { return dynamic_array<C, B, T>()[i]; }
    __device__ operator std::remove_extent_t<T>*() const { return dynamic_array<C, B, T>(); }
};
template <MegakernelConfig C, class B, class T>
using BlockArray = std::conditional_t<Grid<C>::dynamic_shared, DynamicArray<C, B, T>, T>;

__device__ const float* f32_at(const std::byte* base, std::uint64_t offset) {
    return reinterpret_cast<const float*>(base + offset);
}

// Reads a value that another block wrote during this launch. A plain load may be served
// from this SM's L1 cache, which does not see other SMs' writes.
__device__ float fresh(const float* p) {
    const volatile float* v = p;
    return *v;
}

// The sum of v over the block's threads. Every thread gets the result. scratch is shared
// memory for one value per warp.
template <MegakernelConfig C>
__device__ float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    if (threadIdx.x % warp_size == 0) {
        scratch[threadIdx.x / warp_size] = v;
    }
    __syncthreads();
    float total = 0;
    for (unsigned w = 0; w < Grid<C>::warps_per_block; ++w) {
        total += scratch[w];
    }
    __syncthreads(); // scratch is free again
    return total;
}

template <MegakernelConfig C>
__device__ Rows my_rows(unsigned rows) {
    return rows_of(blockIdx.x * Grid<C>::warps_per_block + threadIdx.x / warp_size, rows,
                   Grid<C>::warps);
}
} // namespace
} // namespace mk

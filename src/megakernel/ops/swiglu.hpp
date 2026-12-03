#pragma once
#include "megakernel/ops/matvec.hpp"

#include <cstddef>

// SwiGLU: two matrices times the vector in the block's shared memory, a warp doing the same row
// of both, and silu of the first times the second. Device code only; its effects are declared in
// phases.hpp. nvcc compiles this header: C++20 only.
namespace mk {
namespace {
// out[r] = silu(gate[r] . xs) * (up[r] . xs) for each of this warp's rows.
template <MegakernelConfig C, MatrixHandle Gate, MatrixHandle Up>
__device__ void swiglu(Gate gate_w, Up up_w, const std::byte* base, const float* xs, float* out) {
    static_assert(Gate::rows == Up::rows && Gate::cols == Up::cols,
                  "SwiGLU's gate and up are matrices of one shape");
    const auto* const gate = gate_w.row(base, 0);
    const auto* const up   = up_w.row(base, 0);
    const Rows        mine = my_rows<C>(Gate::rows);
    for (unsigned r = mine.begin; r < mine.end; ++r) {
        if (r + 1 < mine.end) {
            prefetch_row<C, Gate>(gate, r + 1);
            prefetch_row<C, Up>(up, r + 1);
        }
        const float g = RowKernel<C, Gate>::template dot<Gate::cols>(
            gate + std::size_t{r} * Gate::row_blocks, xs);
        const float u =
            RowKernel<C, Up>::template dot<Up::cols>(up + std::size_t{r} * Up::row_blocks, xs);
        if (threadIdx.x % warp_size == 0) {
            out[r] = g / (1.0f + expf(-g)) * u;
        }
    }
}
} // namespace
} // namespace mk

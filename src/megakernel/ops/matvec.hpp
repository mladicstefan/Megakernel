#pragma once
#include "config/tuned/prefetch.hpp"
#include "megakernel/ops/device.hpp"

#include <cstddef>

// A matrix times the vector in the block's shared memory, each warp its rows, in the matrix's
// format. Device code only; its effects are declared in phases.hpp. nvcc compiles this header:
// C++20 only.
namespace mk {
namespace {
// The row kernel for matrix Mat on the build's GPU: its format's, or one tuned for the pair.
template <MegakernelConfig C, MatrixHandle Mat>
using RowKernel = RowKernelOf<typename Mat::Format, typename C::Gpu>;

// Asks L2 for row r of w, starting at row0, if w's row kernel wants a warp's next row in flight:
// its first loads then wait on L2, not DRAM. Otherwise nothing.
template <MegakernelConfig C, MatrixHandle Mat>
__device__ void prefetch_row(const typename Mat::Format::Block* row0, unsigned r) {
    using K = RowKernel<C, Mat>;
    if constexpr (requires { K::template prefetch_next_row<Mat::cols>; }) {
        if constexpr (K::template prefetch_next_row<Mat::cols>) {
            prefetch_l2<Mat::row_bytes>(row0 + std::size_t{r} * Mat::row_blocks);
        }
    }
}

// store(row, W[row] . xs) for each of this warp's rows of matrix w, read in its format.
template <MegakernelConfig C, MatrixHandle Mat, class Store>
__device__ void for_rows(Mat w, const std::byte* base, const float* xs, Store store) {
    const auto* const row0 = w.row(base, 0);
    const Rows        mine = my_rows<C>(Mat::rows);
    for (unsigned r = mine.begin; r < mine.end; ++r) {
        if (r + 1 < mine.end) {
            prefetch_row<C, Mat>(row0, r + 1);
        }
        const float y =
            RowKernel<C, Mat>::template dot<Mat::cols>(row0 + std::size_t{r} * Mat::row_blocks, xs);
        if (threadIdx.x % warp_size == 0) {
            store(r, y);
        }
    }
}
// out[r] = W[r] . xs for each of this warp's rows of w.
template <MegakernelConfig C, MatrixHandle Mat>
__device__ void matvec(Mat w, const std::byte* base, const float* xs, float* out) {
    for_rows<C>(w, base, xs, [out](unsigned r, float y) { out[r] = y; });
}
} // namespace
} // namespace mk

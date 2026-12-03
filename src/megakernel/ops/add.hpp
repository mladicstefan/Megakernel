#pragma once
#include "megakernel/ops/matvec.hpp"

#include <cstddef>

// A projection added to the residual stream: each warp adds the rows of the stream it writes.
// Device code only; its effects are declared in phases.hpp. nvcc compiles this header: C++20
// only.
namespace mk {
namespace {
// out[r] = W[r] . xs + residual[r] for each of this warp's rows of w; other blocks wrote the
// residual.
template <MegakernelConfig C, MatrixHandle Mat>
__device__ void matvec_add(Mat w, const std::byte* base, const float* xs, const float* residual,
                           float* out) {
    for_rows<C>(w, base, xs,
                [out, residual](unsigned r, float y) { out[r] = y + fresh(residual + r); });
}
// The same, keeping the projection itself in proj.
template <MegakernelConfig C, MatrixHandle Mat>
__device__ void matvec_add(Mat w, const std::byte* base, const float* xs, const float* residual,
                           float* proj, float* out) {
    for_rows<C>(w, base, xs, [proj, out, residual](unsigned r, float y) {
        proj[r] = y;
        out[r]  = y + fresh(residual + r);
    });
}
} // namespace
} // namespace mk

#pragma once
#include "base/host_device.hpp"
#include "base/numeric.hpp"
#include "config/format_q8_0.hpp"
#include "config/gpu_catalogue.hpp"
#include "config/platform.hpp"
#include "config/weight_format.hpp"

#include <cstdint>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

// Q8_0's row kernel on the RTX 4070 Ti SUPER: the tuning slot for that pair (docs/TUNING.md).
// Found by the tuning run on branch arena/tuning-gatebox; tune/gate.py's verdict is this commit's
// message and its row in tune/ledger.tsv. nvcc compiles this header: C++20 only.
namespace mk {
struct Q8_0OnRtx4070TiSuper {
    using Block                             = Q8_0::Block;
    static constexpr DType    dtype         = Q8_0::dtype;
    static constexpr unsigned block_weights = Q8_0::block_weights;
    static constexpr unsigned step          = Q8_0::step;
    static constexpr unsigned alignment     = Q8_0::alignment;
    static constexpr unsigned lane_weights  = Q8_0::lane_weights;
    MK_HOST_DEVICE static float weight(const Block* row, unsigned i) {
        return Q8_0::weight(row, i);
    }
#ifdef __CUDACC__
    template <unsigned Cols>
    __device__ static float dot(const Block* row, const float* xs) {
        static_assert(Cols % step == 0);
        const unsigned lane = threadIdx.x % warp_size;
        float          sum  = 0;
        // Two steps at a time: their loads issue together, at fewer registers than all steps.
#pragma unroll 2
        for (unsigned s = 0; s < Cols / step; ++s) {
            const unsigned c = s * step + lane * lane_weights;
            const Block&   b = row[c / block_weights];
            // Aligned: a block and its quants start on 2 bytes, and c % block_weights is even.
            const auto*  q = reinterpret_cast<const std::uint16_t*>(b.qs + c % block_weights);
            const float* x = xs + c;
            float        part = 0;
#pragma unroll
            for (unsigned k = 0; k < lane_weights / 2; ++k) {
                const unsigned u = __ldcs(q + k) ^ 0x8080u; // each byte q + 128, unsigned
                part = fmaf(byte_as_float<0>(u), x[2 * k], part);
                part = fmaf(byte_as_float<1>(u), x[2 * k + 1], part);
            }
            // The quants and the scale load as streaming (evict first), as Marlin loads its
            // weights: each is read once a step, so the L2 keeps what the step reads again.
            // The scale once per block part: on a one-hot vector part is q exactly, as weight().
            // The hardware's half to float conversion is exact, as half_to_float is.
            sum += __half2float(__ushort_as_half(__ldcs(&b.scale))) * part;
        }
        return warp_sum(sum);
    }
    // Byte I of u, an integer from 0 to 255, minus 128, as a float: 2^23 + byte has the byte
    // as its mantissa, so one byte permute and one subtraction replace an integer conversion.
    template <unsigned I>
    __device__ static float byte_as_float(unsigned u) {
        return __uint_as_float(__byte_perm(u, 0x4b000000u, 0x7440u + I)) - 8388736.0f;
    }
#else
    template <unsigned Cols>
    static float dot(const Block* row, const float* xs);
#endif
};
template <>
struct RowKernelFor<Q8_0, Rtx4070TiSuper> {
    using type = Q8_0OnRtx4070TiSuper;
};
static_assert(ReadsRowsOf<RowKernelOf<Q8_0, Rtx4070TiSuper>, Q8_0>);
} // namespace mk

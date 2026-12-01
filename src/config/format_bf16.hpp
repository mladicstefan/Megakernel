#pragma once
#include "base/numeric.hpp"
#include "config/platform.hpp"
#include "config/weight_format.hpp"

#include <cstddef>
#include <cstdint>

// BF16 weights, GGUF's dtype 30: each weight is the top 16 bits of an F32, so a weight is its
// own block. nvcc compiles this header: C++20 only.
namespace mk {
// How a warp multiplies one BF16 row by a vector. Each lane takes 8 consecutive weights
// (16 bytes) at a time, so the warp reads 512 contiguous bytes per step.
struct RowDot8 {
    static constexpr unsigned lane_weights = 8; // a lane loads them as one uint4
    static constexpr unsigned step         = warp_size * lane_weights; // weights per warp step
    static constexpr unsigned alignment    = lane_weights * sizeof(std::uint16_t); // bytes
#ifdef __CUDACC__
    template <unsigned Cols>
    __device__ static float dot(const std::uint16_t* row, const float* xs) {
        static_assert(Cols % step == 0);
        static_assert(lane_weights == 8 && lane_weights * sizeof(std::uint16_t) == sizeof(uint4),
                      "the body below is unrolled for the 8 weights of one uint4");
        float sum = 0;
        for (unsigned c = (threadIdx.x % warp_size) * lane_weights; c < Cols; c += step) {
            // Aligned: row starts on `alignment` bytes, and c is a multiple of lane_weights.
            const uint4  w = *reinterpret_cast<const uint4*>(row + c);
            const float* x = xs + c;
            sum += bf16_to_float(static_cast<std::uint16_t>(w.x)) * x[0] +
                   bf16_to_float(static_cast<std::uint16_t>(w.x >> 16)) * x[1] +
                   bf16_to_float(static_cast<std::uint16_t>(w.y)) * x[2] +
                   bf16_to_float(static_cast<std::uint16_t>(w.y >> 16)) * x[3] +
                   bf16_to_float(static_cast<std::uint16_t>(w.z)) * x[4] +
                   bf16_to_float(static_cast<std::uint16_t>(w.z >> 16)) * x[5] +
                   bf16_to_float(static_cast<std::uint16_t>(w.w)) * x[6] +
                   bf16_to_float(static_cast<std::uint16_t>(w.w >> 16)) * x[7];
        }
        return warp_sum(sum);
    }
#endif
};

struct BF16 {
    using Block = std::uint16_t;
    static constexpr DType    dtype         = DType::BF16;
    static constexpr unsigned block_weights = 1;
    static constexpr unsigned step          = RowDot8::step;
    static constexpr unsigned alignment     = RowDot8::alignment;
#ifdef __CUDACC__
    template <unsigned Cols>
    __device__ static float dot(const Block* row, const float* xs) {
        return RowDot8::dot<Cols>(row, xs);
    }
    __device__ static float weight(const Block* row, unsigned i) {
        return bf16_to_float(row[i]);
    }
#else
    // Host code can name the format, so the type is a WeightFormat there too, but only device
    // code can read a weight.
    template <unsigned Cols>
    static float dot(const Block* row, const float* xs);
    static float weight(const Block* row, unsigned i);
#endif
};
template <>
struct FormatFor<DType::BF16> {
    using type = BF16;
};
static_assert(WeightFormat<BF16> && HasFormat<DType::BF16>);
} // namespace mk

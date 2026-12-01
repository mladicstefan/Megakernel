#pragma once
#include "base/host_device.hpp"
#include "base/numeric.hpp"
#include "config/platform.hpp"
#include "config/weight_format.hpp"

#include <cstddef>
#include <cstdint>

// Q8_0 weights, GGUF's dtype 8: blocks of 32 signed bytes that share one IEEE half scale, and
// weight j of a block is the scale times byte j. The layout is ggml's block_q8_0
// (ggml/src/ggml-common.h) and the decode its dequantize_row_q8_0 (ggml/src/ggml-quants.c), in
// llama.cpp b12200. nvcc compiles this header: C++20 only.
namespace mk {
struct Q8_0 {
    struct Block {
        std::uint16_t scale;  // IEEE half: ggml's d
        std::int8_t   qs[32]; // QK8_0 quants
    };
    static constexpr DType    dtype         = DType::Q8_0;
    static constexpr unsigned block_weights = sizeof(Block::qs);
    // Blocks are 34 bytes apart, so nothing wider than the scale's 2 bytes is aligned in a row.
    static constexpr unsigned alignment = alignof(Block);
    // dot: each lane takes 8 consecutive weights of one block at a time, so 4 lanes share a
    // block and the warp reads 8 blocks (272 contiguous bytes) per step. A row's width must be
    // a multiple of step.
    static constexpr unsigned lane_weights = 8;
    static constexpr unsigned step         = warp_size * lane_weights;
    static_assert(block_weights % lane_weights == 0, "a lane's weights are in one block");

    // Weight i of a row: the product of a half (11 significant bits) and a byte fits an F32's
    // 24, so it is exact, and dot's products are these.
    MK_HOST_DEVICE static float weight(const Block* row, unsigned i) {
        const Block& b = row[i / block_weights];
        return half_to_float(b.scale) * static_cast<float>(b.qs[i % block_weights]);
    }
#ifdef __CUDACC__
    // shortcut: byte loads of the quants and one scale widened per lane and step, untuned;
    // measure its read rate against BF16's 623 GB/s before a faster layout of the loads.
    template <unsigned Cols>
    __device__ static float dot(const Block* row, const float* xs) {
        static_assert(Cols % step == 0);
        float sum = 0;
        for (unsigned c = (threadIdx.x % warp_size) * lane_weights; c < Cols; c += step) {
            // Aligned: row starts on `alignment` bytes and every field is read as its own type.
            const Block&       b     = row[c / block_weights];
            const float        scale = half_to_float(b.scale);
            const std::int8_t* q     = b.qs + c % block_weights;
            const float*       x     = xs + c;
            for (unsigned k = 0; k < lane_weights; ++k) {
                sum += scale * static_cast<float>(q[k]) * x[k];
            }
        }
        return warp_sum(sum);
    }
#else
    // Host code can name the format, so the type is a WeightFormat there too, but only device
    // code can run a warp's dot product.
    template <unsigned Cols>
    static float dot(const Block* row, const float* xs);
#endif
};
static_assert(sizeof(Q8_0::Block) == 34 && alignof(Q8_0::Block) == 2 &&
                  offsetof(Q8_0::Block, qs) == sizeof(std::uint16_t),
              "Q8_0::Block is not ggml's block_q8_0: a half, then 32 bytes, no padding");
template <>
struct FormatFor<DType::Q8_0> {
    using type = Q8_0;
};
static_assert(WeightFormat<Q8_0> && HasFormat<DType::Q8_0>);
} // namespace mk

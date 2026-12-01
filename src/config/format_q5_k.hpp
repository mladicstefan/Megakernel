#pragma once
#include "base/host_device.hpp"
#include "config/format_q4_k.hpp"
#include "config/platform.hpp"
#include "config/weight_format.hpp"

#include <cstddef>
#include <cstdint>

// Q5_K weights, GGUF's dtype 13: Q4_K with a fifth bit for every quant, in a plane of 32 bytes
// where bit j / 32 of byte j % 32 belongs to weight j. Weight j is d * scale * q - dmin * min for
// its 5-bit q. The layout is ggml's block_q5_K (ggml/src/ggml-common.h) and the decode its
// dequantize_row_q5_K (ggml/src/ggml-quants.c), in llama.cpp b12200. nvcc compiles this header:
// C++20 only.
namespace mk {
struct Q5_K {
    struct Block {
        std::uint16_t d;          // IEEE half: the scales' scale
        std::uint16_t dmin;       // IEEE half: the mins' scale
        std::uint8_t  scales[12]; // K_SCALE_SIZE: 8 scales and 8 mins of 6 bits, as Q4_K's
        std::uint8_t  qh[32];     // QK_K / 8: each quant's high bit
        std::uint8_t  qs[128];    // QK_K / 2: each quant's low 4 bits, as Q4_K's
    };
    static constexpr DType    dtype         = DType::Q5_K;
    static constexpr unsigned block_weights = 2 * sizeof(Block::qs); // QK_K
    static constexpr unsigned sub_weights   = 32; // weights that share a scale and a min
    // Blocks are 176 bytes apart and every field is read as its own type, so a row needs only
    // the halves' 2 bytes.
    static constexpr unsigned alignment = alignof(Block);
    // dot: each lane takes 8 consecutive weights of one block, so the warp reads one block per
    // step and a row's width must be a multiple of 256, as BF16's is.
    static constexpr unsigned lane_weights = 8;
    static constexpr unsigned step         = warp_size * lane_weights;
    static_assert(step == block_weights && sub_weights % lane_weights == 0,
                  "a step is one block, and a lane's weights share one sub-block");

    // Weight j of block b, whose sub-block has s: ggml's d1 * (low + high) - m1. The product is
    // exact (17 significant bits times 5), so a fused multiply-add rounds as ggml's two
    // operations do.
    MK_HOST_DEVICE static float decode(const Block& b, ScaleMin s, unsigned j) {
        const unsigned low  = unsigned{b.qs[j / 64 * 32 + j % 32]} >> (j / 32 % 2 * 4) & 0xFu;
        const unsigned high = unsigned{b.qh[j % 32]} >> (j / 32) & 1u;
        return s.scale * static_cast<float>(low + 16 * high) - s.min;
    }
    MK_HOST_DEVICE static float weight(const Block* row, unsigned i) {
        const Block&   b = row[i / block_weights];
        const unsigned j = i % block_weights;
        return decode(b, k4_scale_min(b, j / sub_weights), j);
    }
#ifdef __CUDACC__
    // shortcut: byte loads of the quants, high bits and scales, one sub-block decoded per lane
    // and step, untuned; measure its read rate against BF16's 623 GB/s before wider loads
    // (blocks are 16 bytes apart, so a lane's 8 quant bytes could be one 8-byte load).
    template <unsigned Cols>
    __device__ static float dot(const Block* row, const float* xs) {
        static_assert(Cols % step == 0);
        float sum = 0;
        for (unsigned c = (threadIdx.x % warp_size) * lane_weights; c < Cols; c += step) {
            const Block&   b = row[c / block_weights];
            const unsigned j = c % block_weights;
            const ScaleMin s = k4_scale_min(b, j / sub_weights);
            const float*   x = xs + c;
            for (unsigned k = 0; k < lane_weights; ++k) {
                sum += decode(b, s, j + k) * x[k];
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
static_assert(sizeof(Q5_K::Block) == 176 && alignof(Q5_K::Block) == 2 &&
                  offsetof(Q5_K::Block, dmin) == 2 && offsetof(Q5_K::Block, scales) == 4 &&
                  offsetof(Q5_K::Block, qh) == 16 && offsetof(Q5_K::Block, qs) == 48,
              "Q5_K::Block is not ggml's block_q5_K: halves d and dmin, 12 bytes of scales, "
              "32 bytes of high bits, 128 bytes of low bits, no padding");
template <>
struct FormatFor<DType::Q5_K> {
    using type = Q5_K;
};
static_assert(WeightFormat<Q5_K> && HasFormat<DType::Q5_K>);
} // namespace mk

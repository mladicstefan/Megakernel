#pragma once
#include "base/host_device.hpp"
#include "base/numeric.hpp"
#include "config/platform.hpp"
#include "config/weight_format.hpp"

#include <cstddef>
#include <cstdint>

// Q4_K weights, GGUF's dtype 12: super-blocks of 256 weights in 8 sub-blocks of 32. Each
// sub-block has a 6-bit scale and a 6-bit min, which the super-block's halves d and dmin scale,
// and weight j is d * scale * q - dmin * min for its 4-bit q. The layout is ggml's block_q4_K
// (ggml/src/ggml-common.h) and the decode its dequantize_row_q4_K and get_scale_min_k4
// (ggml/src/ggml-quants.c), in llama.cpp b12200. nvcc compiles this header: C++20 only.
namespace mk {
// A sub-block's scale and min as Q4_K and Q5_K decode them: ggml's d1 and m1.
struct ScaleMin {
    float scale; // d times the 6-bit scale
    float min;   // dmin times the 6-bit min
};
// Sub-block j's ScaleMin in a Q4_K or Q5_K block b, whose 12 bytes of scales hold 8 6-bit
// scales and 8 6-bit mins: ggml's get_scale_min_k4, then its two products. Both products are
// exact (11 significant bits of a half times 6), so their order cannot change a bit.
template <class Block>
MK_HOST_DEVICE ScaleMin k4_scale_min(const Block& b, unsigned j) {
    const std::uint8_t* q = b.scales;
    unsigned            scale;
    unsigned            min;
    if (j < 4) {
        scale = q[j] & 63u;
        min   = q[j + 4] & 63u;
    } else { // the low 4 bits in byte j + 4, the high 2 in the top bits of bytes j - 4 and j
        scale = (q[j + 4] & 0xFu) | (unsigned{q[j - 4]} >> 6 << 4);
        min   = (unsigned{q[j + 4]} >> 4) | (unsigned{q[j]} >> 6 << 4);
    }
    return {half_to_float(b.d) * static_cast<float>(scale),
            half_to_float(b.dmin) * static_cast<float>(min)};
}

struct Q4_K {
    struct Block {
        std::uint16_t d;          // IEEE half: the scales' scale
        std::uint16_t dmin;       // IEEE half: the mins' scale
        std::uint8_t  scales[12]; // K_SCALE_SIZE: 8 scales and 8 mins of 6 bits
        std::uint8_t  qs[128];    // QK_K / 2: two 4-bit quants a byte
    };
    static constexpr DType    dtype         = DType::Q4_K;
    static constexpr unsigned block_weights = 2 * sizeof(Block::qs); // QK_K
    static constexpr unsigned sub_weights   = 32; // weights that share a scale and a min
    // Blocks are 144 bytes apart and every field is read as its own type, so a row needs only
    // the halves' 2 bytes.
    static constexpr unsigned alignment = alignof(Block);
    // dot: each lane takes 8 consecutive weights of one block, so the warp reads one block per
    // step and a row's width must be a multiple of 256, as BF16's is.
    static constexpr unsigned lane_weights = 8;
    static constexpr unsigned step         = warp_size * lane_weights;
    static_assert(step == block_weights && sub_weights % lane_weights == 0,
                  "a step is one block, and a lane's weights share one sub-block");

    // Weight j of block b, whose sub-block has s: ggml's d1 * q - m1. The product is exact
    // (17 significant bits times 4), so a fused multiply-add rounds as ggml's two operations do.
    MK_HOST_DEVICE static float decode(const Block& b, ScaleMin s, unsigned j) {
        // Each 64 weights take 32 bytes: the first 32 the low nibbles, the next 32 the high.
        const unsigned q = unsigned{b.qs[j / 64 * 32 + j % 32]} >> (j / 32 % 2 * 4) & 0xFu;
        return s.scale * static_cast<float>(q) - s.min;
    }
    MK_HOST_DEVICE static float weight(const Block* row, unsigned i) {
        const Block&   b = row[i / block_weights];
        const unsigned j = i % block_weights;
        return decode(b, k4_scale_min(b, j / sub_weights), j);
    }
#ifdef __CUDACC__
    // shortcut: byte loads of the quants and scales, one sub-block decoded per lane and step,
    // untuned; measure its read rate against BF16's 623 GB/s before wider loads (blocks are 16
    // bytes apart, so a lane's 8 quant bytes could be one 8-byte load).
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
static_assert(sizeof(Q4_K::Block) == 144 && alignof(Q4_K::Block) == 2 &&
                  offsetof(Q4_K::Block, dmin) == 2 && offsetof(Q4_K::Block, scales) == 4 &&
                  offsetof(Q4_K::Block, qs) == 16,
              "Q4_K::Block is not ggml's block_q4_K: halves d and dmin, 12 bytes of scales, "
              "128 bytes of quants, no padding");
template <>
struct FormatFor<DType::Q4_K> {
    using type = Q4_K;
};
static_assert(WeightFormat<Q4_K> && HasFormat<DType::Q4_K>);
} // namespace mk

#pragma once
#include "base/host_device.hpp"
#include "base/numeric.hpp"
#include "config/platform.hpp"
#include "config/weight_format.hpp"

#include <cstddef>
#include <cstdint>

// Q6_K weights, GGUF's dtype 14: super-blocks of 256 weights in 16 groups of 16, each with a
// signed 8-bit scale that the super-block's half d scales, and weight j is d * scale * q for its
// 6-bit q less 32. The layout is ggml's block_q6_K (ggml/src/ggml-common.h) and the decode its
// dequantize_row_q6_K (ggml/src/ggml-quants.c), in llama.cpp b12200. nvcc compiles this header:
// C++20 only.
namespace mk {
struct Q6_K {
    struct Block {
        std::uint8_t  ql[128];    // QK_K / 2: each quant's low 4 bits
        std::uint8_t  qh[64];     // QK_K / 4: each quant's high 2 bits
        std::int8_t   scales[16]; // QK_K / 16: a group's scale
        std::uint16_t d;          // IEEE half: the scales' scale
    };
    static constexpr DType    dtype         = DType::Q6_K;
    static constexpr unsigned block_weights = 2 * sizeof(Block::ql); // QK_K
    static constexpr unsigned group_weights = block_weights / sizeof(Block::scales); // 16
    // Blocks are 210 bytes apart, so every other block of a row starts 2 bytes past a multiple
    // of 4. Every field is read as its own type, so a row needs only the half's 2 bytes.
    static constexpr unsigned alignment = alignof(Block);
    // dot: each lane takes 8 consecutive weights of one block, so the warp reads one block per
    // step and a row's width must be a multiple of 256, as BF16's is.
    static constexpr unsigned lane_weights = 8;
    static constexpr unsigned step         = warp_size * lane_weights;
    static_assert(step == block_weights && group_weights % lane_weights == 0,
                  "a step is one block, and a lane's weights share one group");

    // The scale of weight j's group in block b: ggml's d * sc[is]. Exact: 11 significant bits
    // of a half times 7.
    MK_HOST_DEVICE static float group_scale(const Block& b, unsigned j) {
        return half_to_float(b.d) * static_cast<float>(b.scales[j / group_weights]);
    }
    // Weight j of block b, whose group's scale is ds: ggml's d * sc[is] * q. Exact: 18
    // significant bits times 5 fit an F32's 24, so the order of the products cannot matter.
    MK_HOST_DEVICE static float decode(const Block& b, float ds, unsigned j) {
        // Each 128 weights take 64 bytes of low bits, weight p's nibble p / 64 of byte p % 64,
        // and 32 bytes of high bits, weight p's 2 bits p / 32 of byte p % 32.
        const unsigned p    = j % 128;
        const unsigned low  = unsigned{b.ql[j / 128 * 64 + p % 64]} >> (p / 64 * 4) & 0xFu;
        const unsigned high = unsigned{b.qh[j / 128 * 32 + p % 32]} >> (p / 32 * 2) & 3u;
        return ds * static_cast<float>(static_cast<int>(low | high << 4) - 32);
    }
    MK_HOST_DEVICE static float weight(const Block* row, unsigned i) {
        const Block&   b = row[i / block_weights];
        const unsigned j = i % block_weights;
        return decode(b, group_scale(b, j), j);
    }
#ifdef __CUDACC__
    // shortcut: byte loads of the quants and the scale, one group's scale per lane and step,
    // untuned; measure its read rate against BF16's 623 GB/s before wider loads (only 2-byte
    // loads are aligned in every block: blocks are 210 bytes apart).
    template <unsigned Cols>
    __device__ static float dot(const Block* row, const float* xs) {
        static_assert(Cols % step == 0);
        float sum = 0;
        for (unsigned c = (threadIdx.x % warp_size) * lane_weights; c < Cols; c += step) {
            const Block&   b  = row[c / block_weights];
            const unsigned j  = c % block_weights;
            const float    ds = group_scale(b, j);
            const float*   x  = xs + c;
            for (unsigned k = 0; k < lane_weights; ++k) {
                sum += decode(b, ds, j + k) * x[k];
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
static_assert(sizeof(Q6_K::Block) == 210 && alignof(Q6_K::Block) == 2 &&
                  offsetof(Q6_K::Block, qh) == 128 && offsetof(Q6_K::Block, scales) == 192 &&
                  offsetof(Q6_K::Block, d) == 208,
              "Q6_K::Block is not ggml's block_q6_K: 128 bytes of low bits, 64 of high bits, "
              "16 signed scales, a half d, no padding");
template <>
struct FormatFor<DType::Q6_K> {
    using type = Q6_K;
};
static_assert(WeightFormat<Q6_K> && HasFormat<DType::Q6_K>);
} // namespace mk

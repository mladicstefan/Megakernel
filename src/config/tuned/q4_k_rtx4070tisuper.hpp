#pragma once
#include "base/host_device.hpp"
#include "config/format_q4_k.hpp"
#include "config/gpu_catalogue.hpp"
#include "config/platform.hpp"
#include "config/weight_format.hpp"

#include <cstdint>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

// Q4_K's row kernel on the RTX 4070 Ti SUPER: the tuning slot for that pair (docs/TUNING.md).
// tune/gate.py's verdict is this commit's message and its row in tune/ledger.tsv. nvcc compiles
// this header: C++20 only.
namespace mk {
struct Q4_KOnRtx4070TiSuper {
    using Block                             = Q4_K::Block;
    static constexpr DType    dtype         = Q4_K::dtype;
    static constexpr unsigned block_weights = Q4_K::block_weights;
    static constexpr unsigned step          = Q4_K::step;
    static constexpr unsigned alignment     = Q4_K::alignment;
    // Steps whose loads issue together: a block per SM on the 9B leaves registers to spare.
    static constexpr unsigned unroll = 4;
    MK_HOST_DEVICE static float weight(const Block* row, unsigned i) {
        return Q4_K::weight(row, i);
    }
#ifdef __CUDACC__
    // Lane l reads the 16-bit words of qs at bytes 2l and 64 + 2l: 8 weights in 4 sub-blocks,
    // 2h, 2h + 1, 4 + 2h and 5 + 2h for h = l / 16. Half the warp reads its two weights of a
    // word in the other order, so each load of xs touches 32 different banks.
    template <unsigned Cols>
    __device__ static float dot(const Block* row, const float* xs) {
        static_assert(Cols % step == 0);
        const unsigned lane = threadIdx.x % warp_size;
        const unsigned h    = lane / (warp_size / 2);
        const unsigned at   = h * sub_bytes + lane % (warp_size / 2) * 2; // byte of qs, word 0
        float          sum  = 0;
#pragma unroll unroll
        for (unsigned s = 0; s < Cols / step; ++s) {
            const Block& b = row[s];
            // Aligned: a block starts on 2 bytes, and every field and offset here is even.
            const auto*    q  = reinterpret_cast<const std::uint16_t*>(b.qs + at);
            const auto*    sm = reinterpret_cast<const std::uint16_t*>(b.scales) + h;
            const unsigned w  = unsigned{__ldcs(q)} | unsigned{__ldcs(q + half_qs / 2)} << 16;
            const unsigned a  = __ldcs(sm);     // bytes 2h, 2h + 1
            const unsigned m  = __ldcs(sm + 2); // bytes 4 + 2h, 5 + 2h
            const unsigned c  = __ldcs(sm + 4); // bytes 8 + 2h, 9 + 2h
            // ggml's get_scale_min_k4 for the four sub-blocks, a byte each: low 6 bits for
            // sub-blocks under 4, else 4 bits of byte j + 4 and the top 2 of byte j - 4 or j.
            const unsigned scales = (a & 0x3F3Fu) | ((c & 0x0F0Fu) | (a >> 2 & 0x3030u)) << 16;
            const unsigned mins   = (m & 0x3F3Fu) | ((c >> 4 & 0x0F0Fu) | (m >> 2 & 0x3030u)) << 16;
            const unsigned nibbles[2] = {w & 0x0F0F0F0Fu, w >> 4 & 0x0F0F0F0Fu};
            const float*   x          = xs + s * step + at + h * sub_bytes; // weight 64h + 2 (l % 16)
            float          sq         = 0; // sum of scale * q * x over the 4 sub-blocks
            float          mx         = 0; // sum of min * x
#pragma unroll
            for (unsigned word = 0; word < 2; ++word) {
#pragma unroll
                for (unsigned n = 0; n < 2; ++n) { // low nibbles, then high
                    const unsigned sub = word * 2 + n;
                    const float*   xw  = x + word * half_qs * 2 + n * sub_bytes;
                    const float    xa  = xw[h];
                    const float    xb  = xw[1 - h];
                    const float    pq  = fmaf(byte_as_float(nibbles[n], word * 2 + h), xa,
                                              byte_as_float(nibbles[n], word * 2 + 1 - h) * xb);
                    sq = fmaf(byte_as_float(scales, sub), pq, sq);
                    mx = fmaf(byte_as_float(mins, sub), xa + xb, mx);
                }
            }
            // The halves once per block: on a one-hot vector sq and mx are exact, so this is
            // weight()'s d * scale * q - dmin * min with its one rounding.
            sum += __half2float(__ushort_as_half(__ldcs(&b.d))) * sq -
                   __half2float(__ushort_as_half(__ldcs(&b.dmin))) * mx;
        }
        return warp_sum(sum);
    }
    // Byte i of u, an integer from 0 to 255, as a float: 2^23 + byte has the byte as its
    // mantissa, so one byte permute and one subtraction replace an integer conversion.
    __device__ static float byte_as_float(unsigned u, unsigned i) {
        return __uint_as_float(__byte_perm(u, 0x4b000000u, 0x7440u + i)) - 8388608.0f;
    }
    static constexpr unsigned sub_bytes = Q4_K::sub_weights;     // a sub-block's 32 nibbles' bytes
    static constexpr unsigned half_qs   = sizeof(Block::qs) / 2; // bytes 64 apart: word 1
#else
    template <unsigned Cols>
    static float dot(const Block* row, const float* xs);
#endif
};
template <>
struct RowKernelFor<Q4_K, Rtx4070TiSuper> {
    using type = Q4_KOnRtx4070TiSuper;
};
static_assert(ReadsRowsOf<RowKernelOf<Q4_K, Rtx4070TiSuper>, Q4_K>);
} // namespace mk

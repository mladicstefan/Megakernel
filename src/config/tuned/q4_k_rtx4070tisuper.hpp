#pragma once
#include "base/host_device.hpp"
#include "config/format_q4_k.hpp"
#include "config/gpu_catalogue.hpp"
#include "config/platform.hpp"
#include "config/tuned/prefetch.hpp"
#include "config/weight_format.hpp"

#include <cstdint>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

// Q4_K's row kernel on the RTX 4070 Ti SUPER: the tuning slot for that pair (docs/TUNING.md),
// and Q5_K's, which shares its scales and adds a fifth bit to each quant. tune/gate.py's verdict
// is this commit's message and its row in tune/ledger.tsv. nvcc compiles this header: C++20 only.
namespace mk {
// F is Q4_K or Q5_K: a Q5_K block has the plane qh of fifth bits.
template <class F>
struct K4OnRtx4070TiSuper {
    using Block                             = typename F::Block;
    static constexpr DType    dtype         = F::dtype;
    static constexpr unsigned block_weights = F::block_weights;
    static constexpr unsigned step          = F::step;
    static constexpr unsigned alignment     = F::alignment;
    // Steps whose loads issue together: a block per SM on the 9B leaves registers to spare.
    static constexpr unsigned unroll = 4;
    // A row of long_row steps or more (the 9B's 4,096 and 12,288 columns; the 0.6B's are
    // shorter) issues long_unroll: one block per SM leaves registers for twice the loads.
    static constexpr unsigned long_row    = 16;
    static constexpr unsigned long_unroll = 8;
    template <unsigned Cols>
    static constexpr unsigned unroll_for = Cols / step >= long_row ? long_unroll : unroll;
    // A warp's next long row in L2 while it reads this one (ops/matvec.hpp's prefetch_row).
    template <unsigned Cols>
    static constexpr bool prefetch_next_row = Cols / step >= long_row;
    MK_HOST_DEVICE static float weight(const Block* row, unsigned i) {
        return F::weight(row, i);
    }
#ifdef __CUDACC__
    // Lane l reads the 16-bit words of qs at bytes 32c + 2i and 32c + 16 + 2i, for c = l / 8 and
    // i = l % 8: in their low nibbles four weights of sub-block 2c, in the high four of 2c + 1,
    // so a lane decodes two scales and two mins a block. In Q5_K their fifth bits come from the
    // words of qh at bytes 2i and 16 + 2i. The four lanes of one i take their four weights in a
    // rotated order, so each load of xs touches 32 different banks.
    template <unsigned Cols>
    __device__ static float dot(const Block* row, const float* xs) {
        static_assert(Cols % step == 0);
        const unsigned lane = threadIdx.x % warp_size;
        const unsigned c    = lane / chunk_lanes; // the chunk of 64 weights: sub-blocks 2c, 2c + 1
        const unsigned at   = c * sub_bytes + lane % chunk_lanes * 2; // byte of qs, word 0
        // Load k of a nibble takes byte r = (c + k) % 4 of the two words: the low nibble of
        // weight 64c + 2i + r % 2 + 16 (r / 2), the high one of that weight + 32.
        unsigned byte[lane_bytes];
        unsigned x_at[lane_bytes];
#pragma unroll
        for (unsigned k = 0; k < lane_bytes; ++k) {
            byte[k] = (c + k) % lane_bytes;
            x_at[k] = at + c * sub_bytes + byte[k] % 2 + byte[k] / 2 * word_gap;
        }
        // Sub-blocks 4 to 7 split their 6 bits over two bytes (ggml's get_scale_min_k4).
        const bool     split = c * 2 >= plain_subs;
        const unsigned sc_at = c % 2 * 2; // byte of scales: sub-block 2c's, or 2c - 4's
        float          sum   = 0;
        if constexpr (Cols / step >= long_row) {
            // The steps after the first unroll in L2 before their loads: one DRAM wait a row.
            prefetch_l2<(Cols / step - unroll_for<Cols>) * sizeof(Block)>(row + unroll_for<Cols>);
        }
#pragma unroll unroll_for<Cols>
        for (unsigned s = 0; s < Cols / step; ++s) {
            const Block& b = row[s];
            // Aligned: a block starts on 2 bytes, and every field and offset here is even.
            const auto*    q  = reinterpret_cast<const std::uint16_t*>(b.qs + at);
            const auto*    sm = reinterpret_cast<const std::uint16_t*>(b.scales + sc_at);
            const unsigned w  = unsigned{__ldcs(q)} | unsigned{__ldcs(q + word_gap / 2)} << 16;
            const unsigned a  = __ldcs(sm);     // bytes sc_at, sc_at + 1
            const unsigned m  = __ldcs(sm + 2); // bytes 4 + sc_at, 5 + sc_at
            const unsigned e  = __ldcs(sm + 4); // bytes 8 + sc_at, 9 + sc_at
            // The two sub-blocks' scales and mins, a byte each: low 6 bits of bytes j and j + 4
            // for sub-block j under 4, else 4 bits of byte j + 4 and the top 2 of byte j - 4 or j.
            const unsigned scales = split ? (e & 0x0F0Fu) | (a >> 2 & 0x3030u) : a & 0x3F3Fu;
            const unsigned mins   = split ? (e >> 4 & 0x0F0Fu) | (m >> 2 & 0x3030u) : m & 0x3F3Fu;
            unsigned       quants[2] = {w & 0x0F0F0F0Fu, w >> 4 & 0x0F0F0F0Fu};
            if constexpr (requires { b.qh; }) {
                // Weight j's fifth bit is bit j / 32 of qh byte j % 32: bit 2c of each byte for
                // the low nibbles, 2c + 1 for the high, moved to bit 4.
                const auto* qh =
                    reinterpret_cast<const std::uint16_t*>(b.qh + at - c * sub_bytes);
                const unsigned hi =
                    (unsigned{__ldcs(qh)} | unsigned{__ldcs(qh + word_gap / 2)} << 16) >> 2 * c;
                quants[0] |= (hi & 0x01010101u) << 4;
                quants[1] |= (hi >> 1 & 0x01010101u) << 4;
            }
            const float* x  = xs + s * step;
            float        sq = 0; // sum of scale * q * x over the two sub-blocks
            float        mx = 0; // sum of min * x
#pragma unroll
            for (unsigned n = 0; n < 2; ++n) { // low nibbles, then high
                float pq = 0; // sum of q * x over the sub-block's four weights
                float xn = 0; // sum of x
#pragma unroll
                for (unsigned k = 0; k < lane_bytes; ++k) {
                    const float xk = x[x_at[k] + n * sub_bytes];
                    pq             = fmaf(byte_as_float(quants[n], byte[k]), xk, pq);
                    xn += xk;
                }
                sq = fmaf(byte_as_float(scales, n), pq, sq);
                mx = fmaf(byte_as_float(mins, n), xn, mx);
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
    static constexpr unsigned sub_bytes   = F::sub_weights; // qs bytes of 64 weights, 2 sub-blocks
    static constexpr unsigned lane_bytes  = 4;              // qs bytes a lane reads, in two words
    static constexpr unsigned chunk_lanes = sub_bytes / lane_bytes; // lanes on one chunk
    static constexpr unsigned word_gap    = sub_bytes / 2; // bytes from a lane's word 0 to word 1
    static constexpr unsigned plain_subs  = 4; // sub-blocks whose scale and min are a byte each
    static_assert(chunk_lanes * sizeof(Block::qs) / sub_bytes == warp_size,
                  "the warp's lanes read a block's quants once");
#else
    template <unsigned Cols>
    static float dot(const Block* row, const float* xs);
#endif
};
using Q4_KOnRtx4070TiSuper = K4OnRtx4070TiSuper<Q4_K>;
template <>
struct RowKernelFor<Q4_K, Rtx4070TiSuper> {
    using type = Q4_KOnRtx4070TiSuper;
};
static_assert(ReadsRowsOf<RowKernelOf<Q4_K, Rtx4070TiSuper>, Q4_K>);
} // namespace mk

#pragma once
#include "base/host_device.hpp"
#include "config/format_q6_k.hpp"
#include "config/gpu_catalogue.hpp"
#include "config/platform.hpp"
#include "config/tuned/prefetch.hpp"
#include "config/weight_format.hpp"

#include <cstdint>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

// Q6_K's row kernel on the RTX 4070 Ti SUPER: the tuning slot for that pair (docs/TUNING.md).
// tune/gate.py's verdict is this commit's message and its row in tune/ledger.tsv. nvcc compiles
// this header: C++20 only.
namespace mk {
struct Q6_KOnRtx4070TiSuper {
    using Block                             = Q6_K::Block;
    static constexpr DType    dtype         = Q6_K::dtype;
    static constexpr unsigned block_weights = Q6_K::block_weights;
    static constexpr unsigned step          = Q6_K::step;
    static constexpr unsigned alignment     = Q6_K::alignment;
    // Steps whose loads issue together, as Q4_K's kernel on this card.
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
        return Q6_K::weight(row, i);
    }
#ifdef __CUDACC__
    // Lane l takes the 16-bit word of qh at byte 2i of half h (h = l / 16, i = l % 16): weights
    // p = 2i + e + 32t of that half, e < 2, t < 4, whose low bits are the words of ql at 2i and
    // 32 + 2i, and whose groups are 2t + i / 8. Half the warp takes the two weights of a word in
    // the other order, so each load of xs touches 32 different banks.
    template <unsigned Cols>
    __device__ static float dot(const Block* row, const float* xs) {
        static_assert(Cols % step == 0);
        const unsigned lane = threadIdx.x % warp_size;
        const unsigned h    = lane / (warp_size / 2);
        const unsigned i    = lane % (warp_size / 2);
        const unsigned g    = i / (Q6_K::group_weights / 2); // the group of 2i within 32 weights
        float          sum  = 0;
        if constexpr (Cols / step >= long_row) {
            // The steps after the first unroll in L2 before their loads: one DRAM wait a row.
            prefetch_l2<(Cols / step - unroll_for<Cols>) * sizeof(Block)>(row + unroll_for<Cols>);
        }
#pragma unroll unroll_for<Cols>
        for (unsigned s = 0; s < Cols / step; ++s) {
            const Block& b = row[s];
            // Aligned: a block starts on 2 bytes, and every field and offset here is even.
            const auto* ql = reinterpret_cast<const std::uint16_t*>(b.ql + h * ql_half + 2 * i);
            const auto* qh = reinterpret_cast<const std::uint16_t*>(b.qh + h * qh_half + 2 * i);
            const auto* sc = reinterpret_cast<const std::uint16_t*>(b.scales + h * sc_half);
            const unsigned low  = unsigned{__ldcs(ql)} | unsigned{__ldcs(ql + quarter / 2)} << 16;
            const unsigned high = __ldcs(qh);
            // Bytes t = 0 to 3 of q are the 6-bit quants of weights 2i + e + 32t' for the
            // word's t' = 2 n + t / 2 and e = t % 2: low nibbles of ql, then its high nibbles.
            const unsigned q[2] = {
                (low & 0x0F0F0F0Fu) | ((high & 0x0303u) | (high >> 2 & 0x0303u) << 16) << 4,
                (low >> 4 & 0x0F0F0F0Fu) |
                    ((high >> 4 & 0x0303u) | (high >> 6 & 0x0303u) << 16) << 4};
            const float* x  = xs + s * step + h * step / 2 + 2 * i;
            float        sq = 0; // sum of scale * q * x over the four groups
#pragma unroll
            for (unsigned t = 0; t < 4; ++t) {
                const unsigned word = t % 2 * 2; // byte of q[t / 2] that holds e = 0
                const float*   xt   = x + t * quarter;
                const float    xa   = xt[h];
                const float    xb   = xt[1 - h];
                const float    pq   = fmaf(quant(q[t / 2], word + h), xa,
                                           quant(q[t / 2], word + 1 - h) * xb);
                sq = fmaf(scale(__ldcs(sc + t), g), pq, sq);
            }
            // d once per block: on a one-hot vector sq is exact, so this is weight()'s
            // d * scale * q, exact.
            sum = fmaf(__half2float(__ushort_as_half(__ldcs(&b.d))), sq, sum);
        }
        return warp_sum(sum);
    }
    // Byte i of u, a 6-bit quant, less 32, as a float: 2^23 + byte has the byte as its mantissa.
    __device__ static float quant(unsigned u, unsigned i) {
        return __uint_as_float(__byte_perm(u, 0x4b000000u, 0x7440u + i)) - 8388640.0f;
    }
    // Signed byte i of the scales' word w as a float: its bits flipped at 128 are byte + 128.
    __device__ static float scale(unsigned w, unsigned i) {
        return __uint_as_float(__byte_perm(w ^ 0x8080u, 0x4b000000u, 0x7440u + i)) - 8388736.0f;
    }
    static constexpr unsigned ql_half = sizeof(Block::ql) / 2;     // ql bytes of 128 weights
    static constexpr unsigned qh_half = sizeof(Block::qh) / 2;     // qh bytes of 128 weights
    static constexpr unsigned sc_half = sizeof(Block::scales) / 2; // groups of 128 weights
    static constexpr unsigned quarter = 32; // weights a qh byte's 2-bit fields are apart
#else
    template <unsigned Cols>
    static float dot(const Block* row, const float* xs);
#endif
};
template <>
struct RowKernelFor<Q6_K, Rtx4070TiSuper> {
    using type = Q6_KOnRtx4070TiSuper;
};
static_assert(ReadsRowsOf<RowKernelOf<Q6_K, Rtx4070TiSuper>, Q6_K>);
} // namespace mk

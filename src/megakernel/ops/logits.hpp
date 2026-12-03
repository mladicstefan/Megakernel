#pragma once
#include "megakernel/ops/matvec.hpp"

#include <cmath>
#include <cstddef>

// The logits of the normed stream in the block's shared memory, and each block's best one. A
// later row wins only if it is strictly larger, so the first maximum wins, as in llama.cpp's
// greedy sampler. Device code only; its effects are declared in phases.hpp. nvcc compiles this
// header: C++20 only.
namespace mk {
namespace {
// warp_logit and warp_token are shared memory for one value per warp, which the kernel declares:
// where a __shared__ array is declared decides its place in static shared memory.
template <MegakernelConfig C, MatrixHandle Output, class Out, class Best, class Logit, class Token>
__device__ void logits(const Output& output, const std::byte* base, const float* xs, Out* out,
                       Best* sync, Logit& warp_logit, Token& warp_token) {
    constexpr unsigned kWarpsPerBlock = Grid<C>::warps_per_block;
    const auto* const w    = output.row(base, 0);
    const Rows        mine = my_rows<C>(Output::rows);
    float             best = -INFINITY;
    unsigned          at   = mine.begin;
    for (unsigned r = mine.begin; r < mine.end; ++r) {
        if (r + 1 < mine.end) {
            prefetch_row<C, Output>(w, r + 1);
        }
        const float y = RowKernel<C, Output>::template dot<Output::cols>(
            w + std::size_t{r} * Output::row_blocks, xs);
        if (threadIdx.x % warp_size == 0) {
            out->result_output[r] = y;
            if (y > best) {
                best = y;
                at   = r;
            }
        }
    }
    if (threadIdx.x % warp_size == 0) {
        warp_logit[threadIdx.x / warp_size] = best;
        warp_token[threadIdx.x / warp_size] = at;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // Warps hold rising rows, so the first strictly larger one is the first maximum.
        unsigned first = 0;
        for (unsigned warp = 1; warp < kWarpsPerBlock; ++warp) {
            if (warp_logit[warp] > warp_logit[first]) {
                first = warp;
            }
        }
        sync->best_logit[blockIdx.x] = warp_logit[first];
        sync->best_token[blockIdx.x] = warp_token[first];
    }
}

// The step's token, by block 0: the first of the blocks' best logits that no later one exceeds.
template <MegakernelConfig C, class Best>
__device__ void pick(Best* sync) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const volatile float*    logit = sync->best_logit;
        const volatile unsigned* tok   = sync->best_token;
        unsigned                 first = 0;
        for (unsigned b = 1; b < Grid<C>::blocks; ++b) {
            if (logit[b] > logit[first]) {
                first = b;
            }
        }
        sync->token = tok[first];
    }
}
} // namespace
} // namespace mk

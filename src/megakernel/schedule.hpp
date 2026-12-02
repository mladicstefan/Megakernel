#pragma once
#include "base/host_device.hpp"
#include "config/gpu_catalogue.hpp"
#include "config/platform.hpp"

#include <algorithm>
#include <cstdint>

// The megakernel's row schedule and the proofs that it fits a model, a grid and a GPU. Each
// proof is a constexpr function over plain numbers (and, for blocks per SM, a GPU type), so a
// host test can feed it failing input, and the megakernel asserts each one with its own
// message. No model and no CUDA header. nvcc compiles this header: C++20 only.
//
// A proof the kernel asserts is MK_HOST_DEVICE: nvcc refuses a call to a host function in
// device code, even inside a static_assert.
namespace mk {
// The schedule of a matrix: the grid's warps split its rows into contiguous runs of equal
// length, to within one row.
struct Rows {
    unsigned begin, end;
};
// The rows of a matrix that warp `warp` of `warps` takes.
MK_HOST_DEVICE constexpr Rows rows_of(unsigned warp, unsigned rows, unsigned warps) {
    return {warp * rows / warps, (warp + 1) * rows / warps};
}

// Whether split, called as split(warp, rows, warps), gives every row of a matrix exactly one
// warp: the first run starts at row 0, each run starts where the one before ended, and the
// last ends at the last row.
template <class Split>
MK_HOST_DEVICE constexpr bool partitions(Split split, unsigned rows, unsigned warps) {
    unsigned next = 0;
    for (unsigned warp = 0; warp < warps; ++warp) {
        const Rows run = split(warp, rows, warps);
        if (run.begin != next || run.end < run.begin) {
            return false;
        }
        next = run.end;
    }
    return next == rows;
}

// Whether rows_of's products for a matrix of `rows` fit in 32 bits: the largest is
// warps * rows.
MK_HOST_DEVICE constexpr bool split_fits_32_bits(unsigned rows, unsigned warps) {
    return std::uint64_t{warps} * rows < (std::uint64_t{1} << 32);
}

// Whether a row kernel that reads `step` weights at a time reads a row of `cols` in whole
// steps.
MK_HOST_DEVICE constexpr bool whole_steps(unsigned cols, unsigned step) {
    return cols % step == 0;
}

// Attention splits the grid by KV head. Whether each KV head gets at least one block.
MK_HOST_DEVICE constexpr bool each_kv_head_has_a_block(unsigned blocks, unsigned kv_heads) {
    return blocks >= kv_heads;
}

// Whether a block's shared memory is within CUDA's limit for __shared__ variables, on every
// GPU. Past it, a block takes dynamic shared memory.
MK_HOST_DEVICE constexpr bool fits_static_shared_memory(std::uint64_t block_bytes) {
    return block_bytes <= max_static_shared_bytes;
}

// Whether a block's shared memory is within what a block may opt in to on its GPU,
// max_dynamic_shared_bytes.
MK_HOST_DEVICE constexpr bool fits_block_shared_memory(std::uint64_t block_bytes,
                                                       unsigned max_dynamic_shared_bytes) {
    return block_bytes <= max_dynamic_shared_bytes;
}

// Whether blocks_per_sm blocks of block_bytes static shared memory each are resident on one
// SM at once, with the driver keeping reserved_per_block of shared_per_sm for each.
MK_HOST_DEVICE constexpr bool fits_shared_memory(unsigned blocks_per_sm,
                                                 std::uint64_t block_bytes,
                                                 unsigned reserved_per_block,
                                                 unsigned shared_per_sm) {
    return blocks_per_sm * (block_bytes + reserved_per_block) <= shared_per_sm;
}

// What stops the blocks per SM from going higher.
enum class Limit : unsigned char {
    None,         // nothing yet: only while blocks_per_sm_range counts
    BlocksPerSm,    // the GPU's max_blocks_per_sm
    ThreadsPerSm,   // the GPU's threads_per_sm
    SharedPerBlock, // the GPU's max_dynamic_shared_bytes, what one block may opt in to
    SharedPerSm,    // the GPU's shared_per_sm, less shared_reserved_per_block for each block
    Split32Bits,  // rows_of's products for the widest matrix, in 32 bits
};

// The blocks per SM the megakernel can run with: lowest to highest, both included, and the
// limit that stops it at highest. Empty when highest is below lowest.
struct BlocksPerSm {
    unsigned lowest, highest;
    Limit    binds;

    constexpr bool empty() const { return highest < lowest; }
    // preferred, moved into the range. lowest when the range is empty, which Grid refuses.
    constexpr unsigned clamp(unsigned preferred) const {
        return std::max(lowest, std::min(preferred, highest));
    }
};

// The blocks per SM that run blocks of `threads` on every SM of G, for a model of kv_heads KV
// heads whose widest matrix has `rows` rows. shared(b) is a block's shared memory when every
// SM runs b blocks: it is recounted for each b, as a bigger grid gives a KV head more
// attention members. At the lowest, every KV head has a block. At the highest, a block may opt
// in to its shared memory, one SM keeps that many blocks resident and rows_of's products fit
// 32 bits; one more breaks `binds`.
template <GpuSpec G, class SharedBytes>
constexpr BlocksPerSm blocks_per_sm_range(unsigned threads, unsigned kv_heads, unsigned rows,
                                          SharedBytes shared) {
    BlocksPerSm range{1, 0, Limit::None};
    while (!each_kv_head_has_a_block(G::sms * range.lowest, kv_heads)) {
        ++range.lowest;
    }
    for (unsigned b = 1; range.binds == Limit::None; ++b) {
        if (b > G::max_blocks_per_sm) {
            range.binds = Limit::BlocksPerSm;
        } else if (b * threads > G::threads_per_sm) {
            range.binds = Limit::ThreadsPerSm;
        } else if (!fits_block_shared_memory(shared(b), G::max_dynamic_shared_bytes)) {
            range.binds = Limit::SharedPerBlock;
        } else if (!fits_shared_memory(b, shared(b), G::shared_reserved_per_block,
                                       G::shared_per_sm)) {
            range.binds = Limit::SharedPerSm;
        } else if (!split_fits_32_bits(rows, G::sms * b * (threads / warp_size))) {
            range.binds = Limit::Split32Bits;
        } else {
            range.highest = b;
        }
    }
    return range;
}

// Whether the weights, the state of a fixed size (recurrent states) and n_ctx positions of the
// state that grows with them (KV caches) fit in device_memory. It subtracts and divides, so no
// sum or product can wrap.
MK_HOST_DEVICE constexpr bool fits_device_memory(std::uint64_t weight_bytes,
                                                 std::uint64_t state_bytes_fixed,
                                                 std::uint64_t state_bytes_per_position,
                                                 std::uint64_t n_ctx,
                                                 std::uint64_t device_memory) {
    if (weight_bytes > device_memory || state_bytes_fixed > device_memory - weight_bytes) {
        return false;
    }
    const std::uint64_t left = device_memory - weight_bytes - state_bytes_fixed;
    return state_bytes_per_position == 0 || n_ctx <= left / state_bytes_per_position;
}

// Whether the KV cache holds no more positions than the model's context length.
MK_HOST_DEVICE constexpr bool within_context_length(std::uint64_t n_ctx,
                                                    std::uint64_t context_length) {
    return n_ctx <= context_length;
}
} // namespace mk

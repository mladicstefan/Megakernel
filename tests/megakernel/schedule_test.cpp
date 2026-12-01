#include "megakernel/schedule.hpp"

#include <cstdint>
#include <tuple>

#include <gtest/gtest.h>

namespace {
using mk::partitions;
using mk::Rows;
using mk::rows_of;

// Qwen3-0.6B.
constexpr unsigned kEmbd      = 1024;
constexpr unsigned kFf        = 3072;
constexpr unsigned kHeads     = 16;
constexpr unsigned kKvHeads   = 8;
constexpr unsigned kHeadDim   = 128;
constexpr unsigned kVocab     = 151936;
constexpr unsigned kQ         = kHeads * kHeadDim;   // the height of q, the width of o
constexpr unsigned kKvPerPos  = kKvHeads * kHeadDim; // the height of k and v
constexpr unsigned kHeights[] = {kQ, kKvPerPos, kEmbd, kFf, kVocab}; // of every matrix

// The engine's grid, 2 blocks of 256 threads on each of 66 SMs, and the same on 48 SMs.
constexpr unsigned kThreads  = 256;
constexpr unsigned kBlocks   = 132;
constexpr unsigned kWarps    = 1056;
constexpr unsigned kBlocks48 = 96;
constexpr unsigned kWarps48  = 768;

constexpr unsigned kStep = 256; // RowDot8's

TEST(RowSplit, GivesEveryRowOfQwenOneWarp) {
    for (const unsigned rows : kHeights) {
        EXPECT_TRUE(partitions(rows_of, rows, kWarps)) << rows << " rows";
        EXPECT_TRUE(partitions(rows_of, rows, kWarps48)) << rows << " rows";
    }
}

TEST(RowSplit, TheProofRejectsARunThatEndsEarly) {
    // Warp 5 stops a row short, so that row has no warp.
    const auto gap = [](unsigned warp, unsigned rows, unsigned warps) {
        const Rows r = rows_of(warp, rows, warps);
        return warp == 5 ? Rows{r.begin, r.end - 1} : r;
    };
    EXPECT_FALSE(partitions(gap, kVocab, kWarps));
    // The last warp stops a row short.
    const auto short_last = [](unsigned warp, unsigned rows, unsigned warps) {
        const Rows r = rows_of(warp, rows, warps);
        return warp + 1 == warps ? Rows{r.begin, r.end - 1} : r;
    };
    EXPECT_FALSE(partitions(short_last, kVocab, kWarps));
}

TEST(RowSplit, TheProofRejectsOverlappingRuns) {
    // Warp 5 also takes the last row of warp 4.
    const auto overlap = [](unsigned warp, unsigned rows, unsigned warps) {
        const Rows r = rows_of(warp, rows, warps);
        return warp == 5 ? Rows{r.begin - 1, r.end} : r;
    };
    EXPECT_FALSE(partitions(overlap, kVocab, kWarps));
    // Warp 5's run ends before it begins, and warp 6 starts at that end: warps 4 and 6 share
    // a row.
    const auto backwards = [](unsigned warp, unsigned rows, unsigned warps) {
        const Rows r = rows_of(warp, rows, warps);
        if (warp == 5) {
            return Rows{r.begin, r.begin - 1};
        }
        return warp == 6 ? Rows{rows_of(5, rows, warps).begin - 1, r.end} : r;
    };
    EXPECT_FALSE(partitions(backwards, kVocab, kWarps));
}

TEST(RowSplit, TheProofRejectsASplitThatSkipsTheFirstRow) {
    const auto late = [](unsigned warp, unsigned rows, unsigned warps) {
        const Rows r = rows_of(warp, rows, warps);
        return warp == 0 ? Rows{1, r.end} : r;
    };
    EXPECT_FALSE(partitions(late, kVocab, kWarps));
}

TEST(RowSplit, FitsIn32BitsExactlyWhereTheSplitHolds) {
    EXPECT_TRUE(mk::split_fits_32_bits(kVocab, kWarps));
    EXPECT_TRUE(mk::split_fits_32_bits(kVocab, kWarps48));
    // 28,268 * 151,936 is below 2^32, and 28,269 * 151,936 is above it.
    EXPECT_TRUE(mk::split_fits_32_bits(kVocab, 28268));
    EXPECT_FALSE(mk::split_fits_32_bits(kVocab, 28269));
    EXPECT_TRUE(partitions(rows_of, kVocab, 28268));
    EXPECT_FALSE(partitions(rows_of, kVocab, 28269));
}

TEST(RowKernel, ItsStepDividesEveryWidthOfQwen) {
    EXPECT_TRUE(mk::whole_steps(kEmbd, kStep));
    EXPECT_TRUE(mk::whole_steps(kQ, kStep));
    EXPECT_TRUE(mk::whole_steps(kFf, kStep));
}

TEST(RowKernel, AStepThatDoesNotDivideAWidthFails) {
    EXPECT_FALSE(mk::whole_steps(kEmbd, 768));
    EXPECT_FALSE(mk::whole_steps(kQ, 768));
    EXPECT_FALSE(mk::whole_steps(1000, kStep));
}

TEST(AttentionSplit, EachKvHeadHasABlock) {
    EXPECT_TRUE(mk::each_kv_head_has_a_block(kBlocks, kKvHeads));
    EXPECT_TRUE(mk::each_kv_head_has_a_block(kBlocks48, kKvHeads));
    EXPECT_TRUE(mk::each_kv_head_has_a_block(kKvHeads, kKvHeads));
    EXPECT_FALSE(mk::each_kv_head_has_a_block(kKvHeads - 1, kKvHeads));
}

// The RTX 4070 Ti SUPER's shared memory, as cudaGetDeviceProperties reports it.
constexpr unsigned kSharedPerSm = 102400;
constexpr unsigned kReserved    = 1024; // per block

TEST(SharedMemory, StaticSharedMemoryStopsAt48KB) {
    EXPECT_TRUE(mk::fits_static_shared_memory(48 * 1024));
    EXPECT_FALSE(mk::fits_static_shared_memory(48 * 1024 + 1));
}

TEST(SharedMemory, ABlockMayOptInToItsGpusMaxDynamicSharedBytes) {
    // The RTX 4070 Ti SUPER's sharedMemPerBlockOptin.
    EXPECT_TRUE(mk::fits_block_shared_memory(101376, 101376));
    EXPECT_FALSE(mk::fits_block_shared_memory(101377, 101376));
    EXPECT_TRUE(mk::fits_block_shared_memory(48 * 1024 + 1, 101376));
}

TEST(SharedMemory, TheDriversReservePerBlockCounts) {
    // 4 blocks of 25,000 bytes are 100,000 bytes, and 104,096 with the reserve.
    EXPECT_TRUE(mk::fits_shared_memory(4, 25000, 0, kSharedPerSm));
    EXPECT_FALSE(mk::fits_shared_memory(4, 25000, kReserved, kSharedPerSm));
    // 4 * (24,576 + 1,024) is exactly 102,400.
    EXPECT_TRUE(mk::fits_shared_memory(4, 24576, kReserved, kSharedPerSm));
    EXPECT_FALSE(mk::fits_shared_memory(4, 24577, kReserved, kSharedPerSm));
}

// The RTX 4070 Ti SUPER, and the same card with another SM count.
using Ti = mk::Rtx4070TiSuper;
template <unsigned Sms>
struct TiWithSms : mk::Rtx4070TiSuper {
    static constexpr unsigned sms = Sms;
};
// A card whose blocks may opt in to 64 KB of shared memory, though an SM has 100.
struct TiOptIn64K : mk::Rtx4070TiSuper {
    static constexpr unsigned max_dynamic_shared_bytes = 65536;
};
// A block's shared memory that is the same on every grid.
template <std::uint64_t Bytes>
constexpr std::uint64_t flat(unsigned) {
    return Bytes;
}
// A range as one value to compare.
constexpr std::tuple<unsigned, unsigned, mk::Limit> range_of(mk::BlocksPerSm r) {
    return {r.lowest, r.highest, r.binds};
}
using mk::blocks_per_sm_range;
using mk::Limit;

TEST(BlocksPerSm, EachLimitCanEndTheRange) {
    // 24 one-warp blocks are the most an SM keeps, whatever their size.
    EXPECT_EQ(range_of(blocks_per_sm_range<Ti>(32, kKvHeads, kVocab, flat<1024>)),
              std::tuple(1u, 24u, Limit::BlocksPerSm));
    // A second block of 1,024 threads is past the SM's 1,536.
    EXPECT_EQ(range_of(blocks_per_sm_range<Ti>(1024, kKvHeads, kVocab, flat<1024>)),
              std::tuple(1u, 1u, Limit::ThreadsPerSm));
    // 2 * (50,000 + 1,024) bytes fit the SM's 102,400; 3 blocks do not.
    EXPECT_EQ(range_of(blocks_per_sm_range<Ti>(kThreads, kKvHeads, kVocab, flat<50000>)),
              std::tuple(1u, 2u, Limit::SharedPerSm));
    // 66 SMs * 2 blocks * 8 warps * 4,000,000 rows is below 2^32; 3 blocks are past it.
    EXPECT_EQ(range_of(blocks_per_sm_range<Ti>(kThreads, kKvHeads, 4000000, flat<1024>)),
              std::tuple(1u, 2u, Limit::Split32Bits));
    // A block of 75,712 bytes fits the SM's 102,400 once, but not the 65,536 it may opt in to.
    EXPECT_EQ(range_of(blocks_per_sm_range<Ti>(512, kKvHeads, kVocab, flat<75712>)),
              std::tuple(1u, 1u, Limit::SharedPerSm));
    EXPECT_EQ(range_of(blocks_per_sm_range<TiOptIn64K>(512, kKvHeads, kVocab, flat<75712>)),
              std::tuple(1u, 0u, Limit::SharedPerBlock));
    // Shared memory that grows with the blocks per SM: 30,000 bytes and 20,000 more for each.
    constexpr auto growing = [](unsigned b) { return std::uint64_t{30000} + 20000 * b; };
    EXPECT_EQ(range_of(blocks_per_sm_range<TiOptIn64K>(kThreads, kKvHeads, kVocab, growing)),
              std::tuple(1u, 1u, Limit::SharedPerBlock));
}

TEST(BlocksPerSm, ACardWithFewerSmsThanKvHeadsStartsHigher) {
    // 8 KV heads take a block each: 1 per SM on 8 SMs, 2 on 4 to 7, 3 on 3.
    EXPECT_EQ(blocks_per_sm_range<TiWithSms<8>>(kThreads, kKvHeads, kVocab, flat<1024>).lowest,
              1u);
    EXPECT_EQ(blocks_per_sm_range<TiWithSms<7>>(kThreads, kKvHeads, kVocab, flat<1024>).lowest,
              2u);
    EXPECT_EQ(blocks_per_sm_range<TiWithSms<4>>(kThreads, kKvHeads, kVocab, flat<1024>).lowest,
              2u);
    EXPECT_EQ(blocks_per_sm_range<TiWithSms<3>>(kThreads, kKvHeads, kVocab, flat<1024>).lowest,
              3u);
}

TEST(BlocksPerSm, AnEmptyRangeNamesTheLimitThatEmptiesIt) {
    // One SM needs 8 blocks for 8 KV heads, and 7 blocks of 256 threads are past its 1,536.
    const mk::BlocksPerSm threads =
        blocks_per_sm_range<TiWithSms<1>>(kThreads, kKvHeads, kVocab, flat<1024>);
    EXPECT_TRUE(threads.empty());
    EXPECT_EQ(range_of(threads), std::tuple(8u, 6u, Limit::ThreadsPerSm));
    // Two SMs need 4 blocks each, and 3 blocks of 40,000 bytes are past an SM's shared memory.
    const mk::BlocksPerSm shared =
        blocks_per_sm_range<TiWithSms<2>>(kThreads, kKvHeads, kVocab, flat<40000>);
    EXPECT_TRUE(shared.empty());
    EXPECT_EQ(range_of(shared), std::tuple(4u, 2u, Limit::SharedPerSm));
    EXPECT_FALSE(blocks_per_sm_range<Ti>(kThreads, kKvHeads, kVocab, flat<40000>).empty());
}

TEST(BlocksPerSm, ThePreferenceIsMovedIntoTheRange) {
    constexpr mk::BlocksPerSm range{2, 4, Limit::SharedPerSm};
    EXPECT_EQ(range.clamp(1), 2u);
    EXPECT_EQ(range.clamp(3), 3u);
    EXPECT_EQ(range.clamp(9), 4u);
    // An empty range, which Grid refuses, gives its lowest end.
    EXPECT_EQ((mk::BlocksPerSm{8, 6, Limit::ThreadsPerSm}).clamp(2), 8u);
}

// Qwen3-0.6B's weights, its BF16 KV cache, and the RTX 4070 Ti SUPER's device memory.
constexpr std::uint64_t kWeightBytes   = 1509347488 - 5951648; // file_size - data_start
constexpr std::uint64_t kKvBytesPerPos = 2 * 28 * kKvPerPos * 2; // K and V, 28 layers, BF16
constexpr std::uint64_t kDeviceMemory  = 16764764160;

TEST(DeviceMemory, QwenFitsUpTo133068Positions) {
    EXPECT_TRUE(mk::fits_device_memory(kWeightBytes, 0, kKvBytesPerPos, 4096, kDeviceMemory));
    EXPECT_TRUE(mk::fits_device_memory(kWeightBytes, 0, kKvBytesPerPos, 65536, kDeviceMemory));
    // 1,503,395,840 + 133,068 * 114,688 is below 16,764,764,160, one more position is above.
    EXPECT_TRUE(mk::fits_device_memory(kWeightBytes, 0, kKvBytesPerPos, 133068, kDeviceMemory));
    EXPECT_FALSE(mk::fits_device_memory(kWeightBytes, 0, kKvBytesPerPos, 133069, kDeviceMemory));
    EXPECT_FALSE(mk::fits_device_memory(kWeightBytes, 0, kKvBytesPerPos, 1u << 20, kDeviceMemory));
}

TEST(DeviceMemory, WeightsLargerThanTheDeviceFailWithoutACache) {
    EXPECT_TRUE(mk::fits_device_memory(kDeviceMemory, 0, kKvBytesPerPos, 0, kDeviceMemory));
    EXPECT_FALSE(mk::fits_device_memory(kDeviceMemory + 1, 0, kKvBytesPerPos, 0, kDeviceMemory));
}

TEST(DeviceMemory, ACacheWhoseSizeWrapsIn64BitsFails) {
    // 2^62 positions of 4 bytes are 2^64 bytes, which a product would wrap to 0.
    EXPECT_FALSE(mk::fits_device_memory(0, 0, 4, std::uint64_t{1} << 62, kDeviceMemory));
}

// Qwen3.5-9B's, docs/QWEN35.md: its weights, 24 recurrent states of 2,195,456 bytes and 8 KV
// caches of 4,096 bytes a position.
constexpr std::uint64_t kWeights9B = 5669554176, kFixed9B = 24 * (98304 + 2097152),
                        kPerPos9B = 8 * 4096;

TEST(DeviceMemory, TheStateOfAFixedSizeComesOffWhatTheCacheMayTake) {
    // (16,764,764,160 - 5,669,554,176 - 52,690,944) / 32,768 = 336,990.
    EXPECT_TRUE(mk::fits_device_memory(kWeights9B, kFixed9B, kPerPos9B, 336990, kDeviceMemory));
    EXPECT_FALSE(mk::fits_device_memory(kWeights9B, kFixed9B, kPerPos9B, 336991, kDeviceMemory));
    // Without it the cache could take its 52,690,944 bytes too: 1,608 positions more.
    EXPECT_TRUE(mk::fits_device_memory(kWeights9B, 0, kPerPos9B, 338598, kDeviceMemory));
    EXPECT_FALSE(mk::fits_device_memory(kWeights9B, 0, kPerPos9B, 338599, kDeviceMemory));
}

TEST(DeviceMemory, AFixedStateThatDoesNotFitFailsWhateverTheCache) {
    EXPECT_TRUE(mk::fits_device_memory(kWeights9B, kDeviceMemory - kWeights9B, 0, 0, kDeviceMemory));
    EXPECT_FALSE(
        mk::fits_device_memory(kWeights9B, kDeviceMemory - kWeights9B + 1, 0, 0, kDeviceMemory));
    // A sum that would wrap in 64 bits is no smaller for it.
    EXPECT_FALSE(mk::fits_device_memory(kWeights9B, ~std::uint64_t{0}, 0, 0, kDeviceMemory));
}

TEST(DeviceMemory, AModelWithNoCacheTakesAnyPositions) {
    EXPECT_TRUE(mk::fits_device_memory(kWeights9B, kFixed9B, 0, std::uint64_t{1} << 32,
                                       kDeviceMemory));
}

TEST(ContextLength, NCtxMayReachTheModelsContextLengthButNotPassIt) {
    EXPECT_TRUE(mk::within_context_length(4096, 32768));
    EXPECT_TRUE(mk::within_context_length(32768, 32768));
    EXPECT_FALSE(mk::within_context_length(32769, 32768));
    EXPECT_FALSE(mk::within_context_length(65536, 32768));
}
} // namespace

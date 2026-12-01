#include "config/gpu_catalogue.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <string_view>

namespace mk {
namespace {
// A GPU type by the members GpuSpec asks for, so a test type can leave one out.
struct Identity {
    static constexpr const char* name      = "test GPU";
    static constexpr unsigned    sms       = 1;
    static constexpr unsigned    cuda_arch = 89;
};
struct Memory {
    static constexpr std::uint64_t device_memory             = 1;
    static constexpr unsigned      shared_per_sm             = 1;
    static constexpr unsigned      shared_reserved_per_block = 0;
};
struct ThreadsPerSm {
    static constexpr unsigned threads_per_sm = 1;
};
struct MaxBlocksPerSm {
    static constexpr unsigned max_blocks_per_sm = 1;
};
struct MaxDynamicShared {
    static constexpr unsigned max_dynamic_shared_bytes = 1;
};
struct Complete : Identity, Memory, ThreadsPerSm, MaxBlocksPerSm, MaxDynamicShared {};
struct NoThreadsPerSm : Identity, Memory, MaxBlocksPerSm, MaxDynamicShared {};
struct NoMaxBlocksPerSm : Identity, Memory, ThreadsPerSm, MaxDynamicShared {};
struct NoMaxDynamicShared : Identity, Memory, ThreadsPerSm, MaxBlocksPerSm {};
// The driver's per-SM limits are part of every GPU type: one without them is not a GpuSpec.
static_assert(GpuSpec<Complete>);
static_assert(!GpuSpec<NoThreadsPerSm>);
static_assert(!GpuSpec<NoMaxBlocksPerSm>);
static_assert(!GpuSpec<NoMaxDynamicShared>);

TEST(SameCard, TheDriversBrandPrefixIsNotPartOfTheName) {
    EXPECT_TRUE(same_card("NVIDIA GeForce RTX 4070 Ti SUPER", Rtx4070TiSuper::name));
    EXPECT_TRUE(same_card("RTX 4070 Ti SUPER", Rtx4070TiSuper::name));
    EXPECT_TRUE(same_card("NVIDIA GeForce RTX 5070", Rtx5070::name));
}

TEST(SameCard, ANeighbouringCardIsAnotherCard) {
    EXPECT_FALSE(same_card("NVIDIA GeForce RTX 4070 Ti", Rtx4070TiSuper::name));
    EXPECT_FALSE(same_card("NVIDIA GeForce RTX 4070", Rtx4070TiSuper::name));
    EXPECT_FALSE(same_card("NVIDIA GeForce RTX 4070 Ti SUPER Laptop GPU", Rtx4070TiSuper::name));
    EXPECT_FALSE(same_card("NVIDIA GeForce RTX 5070 Ti", Rtx5070::name));
    EXPECT_FALSE(same_card("NVIDIA GeForce RTX 3070", Rtx5070::name));
    // The catalogue's name has to start a word of the driver's.
    EXPECT_FALSE(same_card("NVIDIA GeForce XRTX 5070", Rtx5070::name));
    EXPECT_FALSE(same_card("NVIDIA GeForce RTX 5070", ""));
    EXPECT_FALSE(same_card("", Rtx5070::name));
}

// Whatever the driver calls a catalogued card, it is that card and no other one.
#define MK_NAME(T) T::name,
TEST(SameCard, EveryCataloguedCardMatchesOnlyItself) {
    for (const std::string_view named : {MK_GPU_CATALOGUE(MK_NAME)}) {
        const std::string driver = "NVIDIA GeForce " + std::string(named);
        int               hits   = 0;
        for (const std::string_view other : {MK_GPU_CATALOGUE(MK_NAME)}) {
            hits += same_card(driver, other) ? 1 : 0;
        }
        EXPECT_EQ(hits, 1) << driver;
    }
}
#undef MK_NAME
} // namespace
} // namespace mk

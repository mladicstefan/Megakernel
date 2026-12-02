#include "reference/rope.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

// The RoPE table's row for a position: the cosines of each pair's angle, then the sines, the
// angle of pair i being pos x base^(-2i / n_rot). Checked in double precision.
namespace {
TEST(Rope, ARowIsTheCosinesThenTheSinesOfEachPairsAngle) {
    // qwen35's: 64 of a head's 256 dimensions turn, at base 1e7.
    constexpr std::size_t n_rot = 64, pos = 5;
    std::vector<float>    row(n_rot);
    mk::rope_row(row, pos, 1e7f);
    for (std::size_t i = 0; i < n_rot / 2; ++i) {
        const double theta = pos * std::pow(1e7, -2.0 * static_cast<double>(i) / n_rot);
        // F32 multiplies the angle by the scale once a pair: a few F32 steps of error.
        EXPECT_NEAR(row[i], std::cos(theta), 2e-6) << i;
        EXPECT_NEAR(row[n_rot / 2 + i], std::sin(theta), 2e-6) << i;
    }
    // The first pair turns by the position itself.
    EXPECT_EQ(row[0], std::cos(5.0f));
    EXPECT_EQ(row[n_rot / 2], std::sin(5.0f));
}

TEST(Rope, PositionZeroTurnsNothing) {
    std::vector<float> row(128);
    mk::rope_row(row, 0, 1e6f);
    for (std::size_t i = 0; i < 64; ++i) {
        EXPECT_EQ(row[i], 1.0f);
        EXPECT_EQ(row[64 + i], 0.0f);
    }
}

TEST(Rope, TheScaleIsOverTheTurnedDimensionsNotTheHead) {
    // The last pair of 64 turns by base^(-62/64), not base^(-62/256).
    std::vector<float> row(64);
    mk::rope_row(row, 1000, 1e7f);
    EXPECT_NEAR(row[31], std::cos(1000 * std::pow(1e7, -62.0 / 64)), 1e-4);
}
} // namespace

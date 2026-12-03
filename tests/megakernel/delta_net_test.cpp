#include "megakernel/delta_net.hpp"

#include <cmath>

#include <gtest/gtest.h>

// The gated delta net's arithmetic as the megakernel runs it, here for one lane that holds a
// whole vector: its sum over the lanes is the value itself. Each expected value is worked out
// by hand or in double precision.
namespace {
constexpr auto one_lane = [](float x) { return x; };

TEST(DeltaNet, ActivationsAreGgmls) {
    EXPECT_EQ(mk::sigmoid(0.0f), 0.5f);
    EXPECT_NEAR(mk::sigmoid(2.0f), 1.0 / (1.0 + std::exp(-2.0)), 1e-7);
    EXPECT_EQ(mk::silu(0.0f), 0.0f);
    EXPECT_NEAR(mk::silu(-1.0f), -1.0 / (1.0 + std::exp(1.0)), 1e-7);
    EXPECT_NEAR(mk::softplus(0.0f), std::log(2.0), 1e-7);
    EXPECT_NEAR(mk::softplus(-30.0f), std::log1p(std::exp(-30.0)), 1e-19);
    EXPECT_NEAR(mk::softplus(3.0f), std::log1p(std::exp(3.0)), 1e-6);
    // Past 20 it is x itself, as ggml's is; at 20 log(1 + e^20) rounds to 20 in F32.
    EXPECT_EQ(mk::softplus(20.5f), 20.5f);
    EXPECT_EQ(mk::softplus(20.0f), 20.0f);
}

TEST(DeltaNet, AConvolutionStepSumsTheKeptInputsAndTheNewOneThenShiftsThem) {
    float       kept[3] = {1, 2, 3}; // oldest first
    const float w[4]    = {0.5f, -1, 2, 4};
    // 1 x 0.5 + 2 x -1 + 3 x 2 + 10 x 4.
    EXPECT_EQ(mk::conv_step<4>(kept, w, 10), 44.5f);
    EXPECT_EQ(kept[0], 2.0f);
    EXPECT_EQ(kept[1], 3.0f);
    EXPECT_EQ(kept[2], 10.0f);
    // Two taps keep one input.
    float       one[1] = {7};
    const float w2[2]  = {2, 3};
    EXPECT_EQ(mk::conv_step<2>(one, w2, 1), 17.0f);
    EXPECT_EQ(one[0], 1.0f);
}

TEST(DeltaNet, AnL2NormMakesAUnitVector) {
    float x[4] = {3, 0, 4, 0};
    mk::l2_normalize(x, 0.0f, one_lane);
    EXPECT_FLOAT_EQ(x[0], 0.6f);
    EXPECT_FLOAT_EQ(x[2], 0.8f);
    EXPECT_EQ(x[1], 0.0f);
    // eps is added to the sum of squares: 4 + 5 = 9.
    float y[2] = {2, 0};
    mk::l2_normalize(y, 5.0f, one_lane);
    EXPECT_FLOAT_EQ(y[0], 2.0f / 3.0f);
}

TEST(DeltaNet, TheDeltaRuleDecaysThenWritesVAlongK) {
    // s = (1, 2) decays by 0.5 to (0.5, 1); s . k = 1.1; d = (3 - 1.1) x 0.5 = 0.95;
    // s + d k = (1.07, 1.76); the output is s . q = 1.07, times the scale 2.
    float       s[2] = {1, 2};
    const float k[2] = {0.6f, 0.8f};
    const float q[2] = {1, 0};
    EXPECT_NEAR(mk::delta_row(s, k, q, 3.0f, 0.5f, 0.5f, 2.0f, one_lane), 2.14, 1e-6);
    EXPECT_NEAR(s[0], 1.07, 1e-6);
    EXPECT_NEAR(s[1], 1.76, 1e-6);
    // With no decay and beta 1, a unit k is written exactly: afterwards s . k is v.
    float       t[2] = {1, 2};
    const float kk[2] = {0.6f, 0.8f};
    mk::delta_row(t, kk, kk, 3.0f, 1.0f, 1.0f, 1.0f, one_lane);
    EXPECT_NEAR(t[0] * kk[0] + t[1] * kk[1], 3.0, 1e-6);
}

TEST(DeltaNet, TheGatedNormIsAnRmsNormTimesSiluOfTheGate) {
    // mean(x^2) = 12.5, so x is scaled by 1 / sqrt(12.5); then by w and silu(z).
    float       x[2] = {3, 4};
    const float w[2] = {1, 2};
    const float z[2] = {2, -1};
    mk::gated_rms_norm(x, w, z, 2, 0.0f, one_lane);
    const double scale = 1 / std::sqrt(12.5);
    const auto   silu  = [](double v) { return v / (1 + std::exp(-v)); };
    EXPECT_NEAR(x[0], 3 * scale * 1 * silu(2), 1e-6);
    EXPECT_NEAR(x[1], 4 * scale * 2 * silu(-1), 1e-6);
}
} // namespace

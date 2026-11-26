#include "megakernel/megakernel.hpp"
#include "reference/forward.hpp"
#include "weights/verified_device.hpp"
#include "weights/verified_file.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <limits>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

// The megakernel over many steps, on the model the engine is built for (MODEL_GGUF). Needs
// a GPU.
namespace {
using C     = mk::BuildConfig;
using Token = mk::Token<C::Model>;

// ROADMAP.md target 1: "a watchdog test shows no hang over 10,000 steps".
constexpr std::uint32_t kSteps = 10'000;

// Token 0 is inside every vocabulary.
constexpr Token kFirst = *Token::checked(0);

// 10,000 steps through a KV cache of C::n_ctx positions: the sequence restarts at position 0
// whenever the cache is full. A step at position p reads only the cache positions below p,
// and the new pass has rewritten each of them, so every pass decodes the same tokens. The
// barrier count is moved so that it wraps around halfway through.
TEST(Watchdog, TenThousandStepsAcrossRestartsAndACounterWrap) {
    const auto device = mk::VerifiedDevice<C::Gpu>::check();
    ASSERT_TRUE(device.has_value()) << device.error();
    const auto file = mk::VerifiedFile::open(MODEL_GGUF);
    ASSERT_TRUE(file.has_value()) << MODEL_GGUF << ": " << file.error();
    auto uploaded = mk::upload(file->weights());
    ASSERT_TRUE(std::holds_alternative<mk::Upload>(uploaded))
        << std::get<mk::CudaError>(uploaded).call << ": " << std::get<mk::CudaError>(uploaded).text;
    const auto& weights = std::get<mk::Upload>(uploaded).weights;

    auto made_decoder = mk::Decoder<C>::make(weights.view());
    ASSERT_TRUE(std::holds_alternative<mk::Decoder<C>>(made_decoder))
        << std::get<mk::CudaError>(made_decoder).call << ": "
        << std::get<mk::CudaError>(made_decoder).text;
    auto made_kernel = mk::Megakernel<C>::make(*device);
    ASSERT_TRUE(std::holds_alternative<mk::Megakernel<C>>(made_kernel))
        << std::get<mk::CudaError>(made_kernel).call << ": "
        << std::get<mk::CudaError>(made_kernel).text;
    auto& decoder = std::get<mk::Decoder<C>>(made_decoder);
    auto& kernel  = std::get<mk::Megakernel<C>>(made_kernel);

    // One step measures what a step adds to the count, then the sequence starts over.
    const std::uint32_t before = kernel.epoch;
    const auto          probe  = kernel.decode(decoder, kFirst);
    ASSERT_TRUE(std::holds_alternative<Token>(probe))
        << std::get<mk::CudaError>(probe).call << ": " << std::get<mk::CudaError>(probe).text;
    const std::uint32_t per_step = kernel.epoch - before;
    ASSERT_GT(per_step, 0u);
    // One wrap and no second: the check below that the count went down relies on it.
    ASSERT_LE(std::uint64_t{per_step} * kSteps, std::numeric_limits<std::uint32_t>::max());
    decoder.n_past = 0;

    // The count, on the device and on the host, that reaches 0 at the first barrier of the
    // middle step. Only block 0 writes what that barrier guards, the embedding, so a barrier
    // that let the other blocks through at the wrap changes that step's result.
    const std::uint32_t start = 0u - per_step * (kSteps / 2) - mk::Grid<C>::blocks;
    ASSERT_EQ(cudaMemcpy(&kernel.sync->arrived, &start, sizeof start, cudaMemcpyHostToDevice),
              cudaSuccess);
    kernel.epoch = start;

    std::vector<Token> first_pass;
    first_pass.reserve(C::n_ctx);
    Token token = kFirst;
    for (std::uint32_t step = 0; step < kSteps; ++step) {
        if (decoder.n_past == C::n_ctx) {
            decoder.n_past = 0;
            token          = kFirst;
        }
        const std::uint32_t pos  = decoder.n_past;
        const auto          next = kernel.decode(decoder, token);
        ASSERT_TRUE(std::holds_alternative<Token>(next))
            << "step " << step << ": " << std::get<mk::CudaError>(next).call << ": "
            << std::get<mk::CudaError>(next).text;
        token = std::get<Token>(next);
        if (step < C::n_ctx) {
            first_pass.push_back(token);
        } else {
            ASSERT_EQ(token.id, first_pass[pos].id)
                << "step " << step << ", pass " << step / C::n_ctx + 1 << ", position " << pos;
        }
    }

    // The count wrapped, and the device's count is the host's.
    EXPECT_LT(kernel.epoch, start);
    std::uint32_t arrived = 0;
    ASSERT_EQ(cudaMemcpy(&arrived, &kernel.sync->arrived, sizeof arrived, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(arrived, kernel.epoch);
}
} // namespace

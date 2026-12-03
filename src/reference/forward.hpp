#pragma once
#include "config/build.hpp"
#include "reference/trace.hpp"
#include "weights/weights.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <variant>

// The reference forward pass: one decode step of the model as a sequence of plain kernels,
// one per op, with FP32 arithmetic over the weights in their formats. It is the correctness oracle for the
// megakernel, so it keeps every intermediate (its Trace) and favours clarity over speed. nvcc
// compiles this header: C++20 only.
namespace mk {
// A token id that is inside model M's vocabulary.
template <ModelSpec M>
struct Token {
    std::uint32_t id;

    static constexpr std::optional<Token> checked(std::uint64_t id) {
        if (id >= M::n_vocab) {
            return std::nullopt;
        }
        return Token{static_cast<std::uint32_t>(id)};
    }
};

// One sequence being decoded: its KV cache and the working memory of the current step, all
// on the device. It borrows the weights, so the DeviceWeights must outlive it.
template <DecoderConfig C>
struct Decoder {
    using Model = typename C::Model;

    Weights       weights;
    std::uint32_t n_past = 0; // positions decoded so far

    std::unique_ptr<Trace<Model>, CudaFree> trace;
    // [slot][position][KV head][head_dim]: a slot for each layer whose kind keeps a KV cache.
    std::unique_ptr<typename C::Kv::Bits, CudaFree> k_cache;
    std::unique_ptr<typename C::Kv::Bits, CudaFree> v_cache;
    // [slot][values] of each recurrent state, a slot for each layer whose kind keeps one: the
    // convolution's and the delta rule's (megakernel/phases.hpp). Null for a model without.
    std::unique_ptr<float, CudaFree> conv_state;
    std::unique_ptr<float, CudaFree> ssm_state;
    std::unique_ptr<float, CudaFree> rope;   // [position]: n_rot/2 cosines, then sines
    std::unique_ptr<float, CudaFree> scores; // attention scratch, [query head][position]
    std::unique_ptr<Trace<Model>, CudaFree> operands; // for decode_from; null until it is used

    static std::variant<Decoder, CudaError> make(Weights weights);

    // Runs token at position n_past, which must be below C::n_ctx. Afterwards the device
    // trace holds every intermediate of this step.
    std::optional<CudaError> decode(Token<Model> token);

    // The same step, but every op takes its operands from operands: another
    // implementation's trace of this position. Each op is then checked on its own, on
    // inputs the other implementation saw, and an error in one op cannot hide in the next.
    // The KV cache takes that trace's K and V too.
    std::optional<CudaError> decode_from(Token<Model> token, const Trace<Model>& operands);

    std::optional<CudaError> read_trace(Trace<Model>& out) const;
    std::optional<CudaError> read_logits(std::span<float, Model::n_vocab> out) const;
};

// forward.cu defines the members for these configurations.
extern template struct Decoder<BuildConfig>;
extern template struct Decoder<LlamaCpuConfig<BuildModel>>;
} // namespace mk

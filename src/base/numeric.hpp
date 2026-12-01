#pragma once
#include "base/host_device.hpp"

#include <cstdint>
#include <cstring>

// BF16 and IEEE half on the host and on the device. nvcc compiles this header: C++20 only.
namespace mk {
// An IEEE half widened to F32. Exact: every half is an F32. The same code on both sides, so a
// host test checks what the device runs.
MK_HOST_DEVICE inline float half_to_float(std::uint16_t bits) {
    const std::uint32_t sign     = std::uint32_t{bits & 0x8000u} << 16;
    const std::uint32_t exponent = (bits >> 10) & 0x1fu;
    const std::uint32_t mantissa = bits & 0x3ffu;
    std::uint32_t       wide;
    if (exponent == 0) { // zero or subnormal: mantissa * 2^-24, an F32 that is normal or zero
        const float magnitude = static_cast<float>(mantissa) * 0x1p-24f;
        std::memcpy(&wide, &magnitude, sizeof wide);
        wide |= sign;
    } else if (exponent == 0x1f) { // infinity or NaN, the payload kept
        wide = sign | 0x7f800000u | (mantissa << 13);
    } else { // the exponent rebiased from 15 to 127
        wide = sign | ((exponent + 112) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &wide, sizeof f);
    return f;
}

// BF16 is the top 16 bits of an F32, so widening is exact.
MK_HOST_DEVICE inline float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t wide = std::uint32_t{bits} << 16;
    float               f;
    std::memcpy(&f, &wide, sizeof f);
    return f;
}

// The nearest BF16 value to f, ties to even: ggml's ggml_compute_fp32_to_bf16.
MK_HOST_DEVICE inline std::uint16_t float_to_bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 64u); // NaN: made quiet, as ggml does
    }
    return static_cast<std::uint16_t>((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

// f rounded to BF16 and widened again. llama.cpp's CPU backend does this to a vector before
// a BF16 dot product.
MK_HOST_DEVICE inline float round_to_bf16(float f) {
    return bf16_to_float(float_to_bf16(f));
}
} // namespace mk

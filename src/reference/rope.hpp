#pragma once
#include <cmath>
#include <cstddef>
#include <span>

// The RoPE table that both decoders read, one row a position. Host only; apart from forward.cu
// so that a host test checks it.
namespace mk {
// Position pos's row for a RoPE that turns n_rot = row.size() dimensions of a head in pairs (i,
// i + n_rot / 2): the cosines of the pairs' angles, then their sines. With ggml's CPU steps in
// F32 (ggml-cpu/ops.cpp, ggml_rope_cache_init): the angle starts at the position and is
// multiplied by base^(-2 / n_rot) from one pair to the next.
inline void rope_row(std::span<float> row, std::size_t pos, float base) {
    const std::size_t half        = row.size() / 2;
    const float       theta_scale = std::pow(base, -2.0f / static_cast<float>(row.size()));
    float             theta       = static_cast<float>(pos);
    for (std::size_t i = 0; i < half; ++i) {
        row[i]        = std::cos(theta);
        row[half + i] = std::sin(theta);
        theta *= theta_scale;
    }
}
} // namespace mk

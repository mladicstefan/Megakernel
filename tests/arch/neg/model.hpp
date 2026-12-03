// A made-up qwen35 model.hpp, as gguf2hpp writes one, for the compile tests of arch/qwen35.hpp:
// 4 layers (3 gated delta nets, then a gated attention), small widths, matrices in BF16. Each
// QWEN35_* macro breaks one fact that arch/qwen35.hpp proves.
#pragma once
#include "model/model_types.hpp"

#include <array>
#include <cstdint>
#include <string_view>

namespace model {
using namespace std::string_view_literals;
inline constexpr std::uint64_t alignment = 32u;
namespace meta {
namespace general { inline constexpr std::string_view architecture = "qwen35"sv; }
namespace qwen35 {
inline constexpr std::uint32_t block_count = 4u, context_length = 4096u, embedding_length = 256u,
                               feed_forward_length = 512u;
#ifdef QWEN35_INTERVAL
inline constexpr std::uint32_t full_attention_interval = 2u;
#else
inline constexpr std::uint32_t full_attention_interval = 4u;
#endif
namespace attention {
inline constexpr std::uint32_t head_count = 2u, head_count_kv = 1u, key_length = 128u,
                               value_length = 128u;
inline constexpr float layer_norm_rms_epsilon = 1e-6f;
} // namespace attention
namespace rope {
inline constexpr float         freq_base       = 1e7f;
inline constexpr std::uint32_t dimension_count = 32u;
} // namespace rope
namespace ssm {
inline constexpr std::uint32_t conv_kernel = 4u, state_size = 32u, group_count = 2u,
                               time_step_rank = 4u, inner_size = 128u;
} // namespace ssm
} // namespace qwen35
} // namespace meta

constexpr mk::Tensor bf16(std::string_view name, std::uint64_t cols, std::uint64_t rows) {
    return {name, 2, {cols, rows, 1, 1}, mk::DType::BF16, 0, cols * rows * 2};
}
constexpr mk::Tensor f32(std::string_view name, std::uint64_t cols, std::uint64_t rows = 1) {
    return {name, rows == 1 ? 1u : 2u, {cols, rows, 1, 1}, mk::DType::F32, 0, cols * rows * 4};
}

inline constexpr std::array<mk::Tensor, 3> tensors{{
    bf16("token_embd.weight"sv, 256, 512),
    f32("output_norm.weight"sv, 256),
    bf16("output.weight"sv, 256, 512),
}};

struct Layer {
    mk::Tensor attn_gate, attn_norm, attn_qkv, down, gate, up, post_attention_norm, ssm_a,
        ssm_alpha, ssm_beta, ssm_conv1d, ssm_dt_bias, ssm_norm, ssm_out, k, k_norm, o, q, q_norm, v;
};
// q and k of 2 heads of 32 and v of 4 heads of 32: 256 channels.
constexpr Layer delta_net(std::uint64_t qkv_rows = 256) {
    return {.attn_gate           = bf16("attn_gate.weight"sv, 256, 128),
            .attn_norm           = f32("attn_norm.weight"sv, 256),
            .attn_qkv            = bf16("attn_qkv.weight"sv, 256, qkv_rows),
            .down                = bf16("ffn_down.weight"sv, 512, 256),
            .gate                = bf16("ffn_gate.weight"sv, 256, 512),
            .up                  = bf16("ffn_up.weight"sv, 256, 512),
            .post_attention_norm = f32("post_attention_norm.weight"sv, 256),
            .ssm_a               = f32("ssm_a"sv, 4),
            .ssm_alpha           = bf16("ssm_alpha.weight"sv, 256, 4),
            .ssm_beta            = bf16("ssm_beta.weight"sv, 256, 4),
            .ssm_conv1d          = f32("ssm_conv1d.weight"sv, 4, 256),
            .ssm_dt_bias         = f32("ssm_dt.bias"sv, 4),
            .ssm_norm            = f32("ssm_norm.weight"sv, 32),
            .ssm_out             = bf16("ssm_out.weight"sv, 128, 256),
            .k = {}, .k_norm = {}, .o = {},
#ifdef QWEN35_ATTENTION_IN_DELTA_NET
            .q = bf16("attn_q.weight"sv, 256, 512),
#else
            .q = {},
#endif
            .q_norm = {}, .v = {}};
}
// Q and its gate of 2 heads of 128, K and V of 1 head.
constexpr Layer attention() {
    return {.attn_gate = {}, .attn_norm = f32("attn_norm.weight"sv, 256), .attn_qkv = {},
            .down = bf16("ffn_down.weight"sv, 512, 256), .gate = bf16("ffn_gate.weight"sv, 256, 512),
            .up = bf16("ffn_up.weight"sv, 256, 512),
            .post_attention_norm = f32("post_attention_norm.weight"sv, 256), .ssm_a = {},
            .ssm_alpha = {}, .ssm_beta = {}, .ssm_conv1d = {}, .ssm_dt_bias = {}, .ssm_norm = {},
            .ssm_out = {}, .k = bf16("attn_k.weight"sv, 256, 128),
            .k_norm = f32("attn_k_norm.weight"sv, 128), .o = bf16("attn_output.weight"sv, 256, 256),
            .q = bf16("attn_q.weight"sv, 256, 512), .q_norm = f32("attn_q_norm.weight"sv, 128),
            .v = bf16("attn_v.weight"sv, 256, 128)};
}
#ifdef QWEN35_QKV_ROWS
inline constexpr Layer layers[4] = {delta_net(), delta_net(QWEN35_QKV_ROWS), delta_net(),
                                    attention()};
#else
inline constexpr Layer layers[4] = {delta_net(), delta_net(), delta_net(), attention()};
#endif
} // namespace model

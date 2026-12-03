#pragma once
#include "base/host_device.hpp"

#include <cmath>

// The arithmetic of qwen35's gated delta net as the megakernel runs it, each function for the
// values one lane holds: sum(x) adds x over the lanes that share a vector (warp_sum on the
// device, the value itself in a host test), so a host test runs the code the kernel runs. The
// reference pass computes the same with its own code (reference/forward.cu). nvcc compiles
// this header: C++20 only.
namespace mk {
MK_HOST_DEVICE inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
MK_HOST_DEVICE inline float silu(float x) {
    return x / (1.0f + expf(-x));
}
// ggml's: x itself past 20, where log(1 + e^x) is x in F32.
MK_HOST_DEVICE inline float softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// One step of a channel's causal convolution: its Taps - 1 last inputs, kept oldest first, and
// x, each times its tap of w, in order. Then x joins the kept inputs and the oldest leaves.
template <unsigned Taps>
MK_HOST_DEVICE float conv_step(float* kept, const float* w, float x) {
    static_assert(Taps >= 2, "a convolution of one tap keeps no input");
    float y = 0;
    for (unsigned i = 0; i + 1 < Taps; ++i) {
        y += kept[i] * w[i];
    }
    y += x * w[Taps - 1];
    for (unsigned i = 0; i + 2 < Taps; ++i) {
        kept[i] = kept[i + 1];
    }
    kept[Taps - 2] = x;
    return y;
}

#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
// x / sqrt(sum of x^2 + eps): a head of q or k, before the delta rule.
template <unsigned N, class Sum>
MK_HOST_DEVICE void l2_normalize(float (&x)[N], float eps, Sum sum) {
    float squares = 0;
    for (unsigned i = 0; i < N; ++i) {
        squares += x[i] * x[i];
    }
    const float scale = 1.0f / sqrtf(sum(squares) + eps);
    for (unsigned i = 0; i < N; ++i) {
        x[i] *= scale;
    }
}

#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
// Row j of a value head's state, s, through the delta rule for one token (ggml's
// gated_delta_net): s decays, then moves by beta towards v_j along k, and the output is
// s . q * scale.
template <unsigned N, class Sum>
MK_HOST_DEVICE float delta_row(float (&s)[N], const float (&k)[N], const float (&q)[N], float v,
                               float beta, float decay, float scale, Sum sum) {
    float sk = 0;
    for (unsigned i = 0; i < N; ++i) {
        s[i] *= decay;
        sk += s[i] * k[i];
    }
    const float d  = (v - sum(sk)) * beta;
    float       sq = 0;
    for (unsigned i = 0; i < N; ++i) {
        s[i] += d * k[i];
        sq += s[i] * q[i];
    }
    return sum(sq) * scale;
}

#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
// A value head's output of n values through the gated RMSNorm: x / sqrt(mean(x^2) + eps)
// times its weight w, times silu of its gate z.
template <unsigned N, class Sum>
MK_HOST_DEVICE void gated_rms_norm(float (&x)[N], const float (&w)[N], const float (&z)[N],
                                   unsigned n, float eps, Sum sum) {
    float squares = 0;
    for (unsigned i = 0; i < N; ++i) {
        squares += x[i] * x[i];
    }
    const float scale = 1.0f / sqrtf(sum(squares) / static_cast<float>(n) + eps);
    for (unsigned i = 0; i < N; ++i) {
        x[i] = x[i] * scale * w[i] * silu(z[i]);
    }
}
} // namespace mk

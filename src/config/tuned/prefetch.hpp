#pragma once
#include "config/platform.hpp"

// What the tuned row kernels share: asking L2 for a row's later blocks before the loads that need
// them. nvcc compiles this header: C++20 only.
namespace mk {
#ifdef __CUDACC__
// Bytes of an L2 cache line on every Nvidia GPU since Fermi (four 32-byte sectors).
inline constexpr unsigned l2_line_bytes = 128;

// Asks L2 for every line of bytes [p, p + Bytes), a line a lane, the last one included when p
// is not on a line. A prefetch holds no register, so a warp keeps a whole row in flight while
// its registers hold only the unrolled steps' loads.
template <unsigned Bytes>
__device__ void prefetch_l2(const void* p) {
    static_assert(Bytes > 0);
    const auto* c = static_cast<const unsigned char*>(p);
#pragma unroll
    for (unsigned at = threadIdx.x % warp_size * l2_line_bytes; at < Bytes + l2_line_bytes - 1;
         at += warp_size * l2_line_bytes) {
        const unsigned char* line = c + (at < Bytes ? at : Bytes - 1);
        asm volatile("prefetch.L2 [%0];" ::"l"(line));
    }
}
#endif
} // namespace mk

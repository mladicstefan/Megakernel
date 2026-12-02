// Each weight format's row kernel on the GPU, against its weight() on the host, and the rate at
// which it reads a matrix. Every build compiles this file, so nvcc proves each format's device
// code with no model and no GPU; ctest runs it only in a build for a model, where the tests
// that need a GPU are.
#include "config/formats.hpp"
#include "config/gpu_catalogue.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace mk {
namespace {
// Qwen3.5-9B's ffn_down rows: 12,288 weights, a multiple of every format's step.
constexpr unsigned cols           = 12288;
constexpr unsigned warps_per_cuda = 8; // warps in a CUDA block of the kernels below

// out[r * cols + k] = F::dot<cols>(row r, e_k), with e_k the vector that is 1 at k and 0
// elsewhere: z + cols - k, in a buffer z of 2 * cols floats that is 1 only at cols. One warp
// per (r, k). Every product but one is a weight times 0, so the result is weight k exactly.
template <class F>
__global__ void dot_one_hot(const typename F::Block* m, const float* z, unsigned rows,
                            float* out) {
    const unsigned w = blockIdx.x * warps_per_cuda + threadIdx.x / warp_size;
    if (w >= rows * cols) {
        return;
    }
    const unsigned r = w / cols;
    const unsigned k = w % cols;
    const float sum = F::template dot<cols>(m + std::size_t{r} * (cols / F::block_weights),
                                            z + cols - k);
    if (threadIdx.x % warp_size == 0) {
        out[w] = sum;
    }
}

// out[r] = F::dot<cols>(row r, xs), one warp a row: a mat-vec that reads the whole matrix.
template <class F>
__global__ void mat_vec(const typename F::Block* m, const float* xs, float* out) {
    const unsigned r = blockIdx.x * warps_per_cuda + threadIdx.x / warp_size;
    const float sum = F::template dot<cols>(m + std::size_t{r} * (cols / F::block_weights), xs);
    if (threadIdx.x % warp_size == 0) {
        out[r] = sum;
    }
}

// Device memory that frees itself.
template <class T>
struct DeviceArray {
    T* p = nullptr;
    explicit DeviceArray(std::size_t n) {
        EXPECT_EQ(cudaMalloc(&p, n * sizeof(T)), cudaSuccess);
    }
    ~DeviceArray() {
        cudaFree(p);
    }
    DeviceArray(const DeviceArray&)            = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};

// rows rows of random blocks whose weights are all finite: a block with an infinite or NaN
// weight (a half or BF16 field of all-ones exponent) is drawn again.
template <class F>
std::vector<typename F::Block> random_rows(unsigned rows, std::uint32_t seed) {
    using Block = typename F::Block;
    std::vector<Block> m(std::size_t{rows} * (cols / F::block_weights));
    std::mt19937       rng(seed);
    for (Block& b : m) {
        bool finite = false;
        while (!finite) {
            unsigned char bytes[sizeof(Block)];
            for (unsigned char& c : bytes) {
                c = static_cast<unsigned char>(rng());
            }
            std::memcpy(&b, bytes, sizeof(Block));
            finite = true;
            for (unsigned i = 0; i < F::block_weights; ++i) {
                finite = finite && std::isfinite(F::weight(&b, i));
            }
        }
    }
    return m;
}

template <class F>
struct FormatOnDevice : testing::Test {};
// Each format's own row kernel, and the one the megakernel runs on the RTX 4070 Ti SUPER, the
// card these tests run on: a tuned kernel passes the same oracle as its format's.
// shortcut: one card's kernels; list another catalogue GPU's when a tuned kernel names it.
using Formats = testing::Types<BF16, Q8_0, Q4_K, Q5_K, Q6_K, RowKernelOf<BF16, Rtx4070TiSuper>,
                               RowKernelOf<Q8_0, Rtx4070TiSuper>, RowKernelOf<Q4_K, Rtx4070TiSuper>,
                               RowKernelOf<Q5_K, Rtx4070TiSuper>, RowKernelOf<Q6_K, Rtx4070TiSuper>>;
TYPED_TEST_SUITE(FormatOnDevice, Formats);

// dot's products are weight()'s: with a one-hot vector it returns weight k bit for bit, at
// every column k of every row, so no lane reads another weight, block or row.
TYPED_TEST(FormatOnDevice, DotOfAOneHotVectorIsThatWeightExactly) {
    using F                = TypeParam;
    constexpr unsigned rows = 4;
    const auto         m    = random_rows<F>(rows, 1);
    std::vector<float> z(2 * cols, 0.0f);
    z[cols] = 1.0f;
    DeviceArray<typename F::Block> dm(m.size());
    DeviceArray<float>             dz(z.size());
    DeviceArray<float>             dout(std::size_t{rows} * cols);
    ASSERT_EQ(cudaMemcpy(dm.p, m.data(), m.size() * sizeof(m[0]), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dz.p, z.data(), z.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    dot_one_hot<F><<<rows * cols / warps_per_cuda, warps_per_cuda * warp_size>>>(dm.p, dz.p, rows,
                                                                                dout.p);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> out(std::size_t{rows} * cols);
    ASSERT_EQ(cudaMemcpy(out.data(), dout.p, out.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    std::size_t differ = 0;
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned k = 0; k < cols; ++k) {
            const float want = F::weight(m.data() + std::size_t{r} * (cols / F::block_weights), k);
            // A weight of -0 times 1 plus the others' +0 products is +0: compare values there.
            const float got = out[std::size_t{r} * cols + k];
            if (std::bit_cast<std::uint32_t>(got) != std::bit_cast<std::uint32_t>(want) &&
                !(got == 0.0f && want == 0.0f) && differ++ < 5) {
                ADD_FAILURE() << "row " << r << " column " << k << ": " << got << " on the GPU, "
                              << want << " from weight()";
            }
        }
    }
    EXPECT_EQ(differ, 0u);
}

// The row kernel's read rate in a mat-vec of Qwen3.5-9B's ffn_down shape, one warp a row:
// printed, not asserted. Compare a K-quant's with BF16's in the same run, and BF16's with the
// megakernel's 623 GB/s.
TYPED_TEST(FormatOnDevice, ReadRateOfAMatVec) {
    using F                    = TypeParam;
    constexpr unsigned rows    = 4096;
    constexpr int      repeats = 20;
    const auto         m       = random_rows<F>(rows, 2);
    std::vector<float> xs(cols);
    std::mt19937       rng(3);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    for (float& x : xs) {
        x = unit(rng);
    }
    DeviceArray<typename F::Block> dm(m.size());
    DeviceArray<float>             dx(cols);
    DeviceArray<float>             dout(rows);
    ASSERT_EQ(cudaMemcpy(dm.p, m.data(), m.size() * sizeof(m[0]), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dx.p, xs.data(), cols * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    cudaEvent_t start;
    cudaEvent_t stop;
    ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
    mat_vec<F><<<rows / warps_per_cuda, warps_per_cuda * warp_size>>>(dm.p, dx.p, dout.p); // warm
    ASSERT_EQ(cudaEventRecord(start), cudaSuccess);
    for (int i = 0; i < repeats; ++i) {
        mat_vec<F><<<rows / warps_per_cuda, warps_per_cuda * warp_size>>>(dm.p, dx.p, dout.p);
    }
    ASSERT_EQ(cudaEventRecord(stop), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
    float ms = 0;
    ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    const double bytes = static_cast<double>(m.size() * sizeof(m[0])) * repeats;
    const double gbps  = bytes / (static_cast<double>(ms) * 1e-3) / 1e9;
    std::printf("read rate, %s: %.0f GB/s (%u x %u, %d mat-vecs in %.3f ms)\n",
                testing::internal::GetTypeName<F>().c_str(), gbps, rows, cols, repeats,
                static_cast<double>(ms));
}
} // namespace
} // namespace mk

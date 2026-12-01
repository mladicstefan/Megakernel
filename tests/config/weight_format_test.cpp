#include "config/formats.hpp"
#include "config/weight_format.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>

namespace mk {
namespace {
// A type that leaves the block out is not a format.
struct NoBlock {
    static constexpr DType    dtype         = DType::BF16;
    static constexpr unsigned block_weights = 1;
    static constexpr unsigned step          = 256;
    static constexpr unsigned alignment     = 16;
};
static_assert(!WeightFormat<NoBlock>);

// The registry: BF16 and Q8_0 are registered by their headers, Q4_K by nobody.
static_assert(HasFormat<DType::BF16>);
static_assert(std::is_same_v<FormatOf<DType::BF16>, BF16>);
static_assert(HasFormat<DType::Q8_0>);
static_assert(std::is_same_v<FormatOf<DType::Q8_0>, Q8_0>);
static_assert(!HasFormat<DType::Q4_K>);
static_assert(std::is_same_v<FormatOf<DType::Q4_K>, NoFormat<DType::Q4_K>>);
static_assert(!WeightFormat<FormatOf<DType::Q4_K>>);

constexpr Tensor tensor(DType dtype, std::uint64_t cols, std::uint64_t rows, std::uint64_t bytes) {
    return {"t", 2, {cols, rows, 1, 1}, dtype, 64, bytes};
}

using Bf16Matrix = Matrix<BF16, 3, 1024>; // 3 rows of 1,024 weights
static_assert(MatrixHandle<Bf16Matrix>);
static_assert(Bf16Matrix::row_blocks == 1024 && Bf16Matrix::row_bytes == 2048);

TEST(Matrix, HoldsTheTensorOfItsFormatShapeAndBytes) {
    EXPECT_TRUE(Bf16Matrix::holds(tensor(DType::BF16, 1024, 3, 6144)));
}

TEST(Matrix, RefusesAnotherDtype) {
    EXPECT_FALSE(Bf16Matrix::holds(tensor(DType::F16, 1024, 3, 6144)));
}

TEST(Matrix, RefusesAnotherShape) {
    EXPECT_FALSE(Bf16Matrix::holds(tensor(DType::BF16, 3, 1024, 6144))); // dims swapped
    EXPECT_FALSE(Bf16Matrix::holds(tensor(DType::BF16, 1024, 4, 8192)));
    // Each dim alone, in a tensor whose byte count is still the matrix's.
    EXPECT_FALSE(Bf16Matrix::holds(tensor(DType::BF16, 2048, 3, 6144)));
    EXPECT_FALSE(Bf16Matrix::holds(tensor(DType::BF16, 1024, 4, 6144)));
    Tensor vector = tensor(DType::BF16, 1024, 3, 6144);
    vector.n_dims = 1;
    EXPECT_FALSE(Bf16Matrix::holds(vector));
}

TEST(Matrix, RefusesAByteCountThatIsNotItsRows) {
    EXPECT_FALSE(Bf16Matrix::holds(tensor(DType::BF16, 1024, 3, 6142)));
}

TEST(Matrix, ARowIsWholeBlocksOfItsFormat) {
    using Whole = Matrix<Q8_0, 2, 64>; // 2 blocks a row
    EXPECT_TRUE(Whole::whole_blocks());
    EXPECT_EQ(Whole::row_blocks, 2u);
    EXPECT_EQ(Whole::row_bytes, 68u);
    EXPECT_TRUE(Whole::holds(tensor(DType::Q8_0, 64, 2, 136)));
    using Partial = Matrix<Q8_0, 2, 48>; // a block and a half
    EXPECT_FALSE(Partial::whole_blocks());
    EXPECT_FALSE(Partial::holds(tensor(DType::Q8_0, 48, 2, 68)));
}

// Qwen3-0.6B's ffn_down.weight in Q8_0: 1,024 rows of 3,072 weights, 96 blocks of 34 bytes.
TEST(Matrix, AQ8_0MatrixIsRowsOf34ByteBlocks) {
    using Down = Matrix<Q8_0, 1024, 3072>;
    EXPECT_EQ(Down::row_blocks, 96u);
    EXPECT_EQ(Down::row_bytes, 3264u);
    EXPECT_TRUE(Down::holds(tensor(DType::Q8_0, 3072, 1024, 3342336)));
    EXPECT_FALSE(Down::holds(tensor(DType::Q8_0, 3072, 1024, 3342335)));
    EXPECT_FALSE(Down::holds(tensor(DType::BF16, 3072, 1024, 3342336)));
}

TEST(Matrix, RowsStartOnTheFormatsAlignment) {
    EXPECT_TRUE(rows_aligned<Bf16Matrix>(32));  // BF16 reads 16-byte words
    EXPECT_FALSE(rows_aligned<Bf16Matrix>(8));  // the file aligns tensors more coarsely
    using Narrow = Matrix<BF16, 3, 4>;          // rows 8 bytes apart
    EXPECT_FALSE(rows_aligned<Narrow>(32));
    // Q8_0 reads its 2-byte scale as a half, so a row of one 34-byte block is aligned, and a
    // file that aligns tensors on single bytes is not.
    using OneBlock = Matrix<Q8_0, 3, 32>;
    EXPECT_TRUE(rows_aligned<OneBlock>(32));
    EXPECT_TRUE(rows_aligned<OneBlock>(2));
    EXPECT_FALSE(rows_aligned<OneBlock>(1));
}

TEST(Bf16Format, AWeightIsItsOwnBlock) {
    const std::uint16_t row[] = {0x3f80, 0xc040};
    EXPECT_EQ(BF16::weight(row, 0), 1.0f);
    EXPECT_EQ(BF16::weight(row, 1), -3.0f);
}

// Two blocks: a scale that is not a power of two (0x2e66, the half nearest 0.1, which is
// 1638 * 2^-14) over bytes of both signs, then a negative scale. Each weight is the scale
// times its byte, as ggml's dequantize_row_q8_0 computes it.
TEST(Q8_0Format, AWeightIsItsBlocksScaleTimesItsByte) {
    Q8_0::Block row[2]{};
    row[0].scale  = 0x2e66;
    row[0].qs[0]  = 127;
    row[0].qs[1]  = -128;
    row[0].qs[2]  = 1;
    row[0].qs[3]  = -1;
    row[0].qs[31] = -77;
    row[1].scale  = 0xc100; // -2.5
    row[1].qs[0]  = 5;
    row[1].qs[1]  = -3;
    EXPECT_EQ(Q8_0::weight(row, 0), 12.6968994140625f); // 1638 * 127 * 2^-14
    EXPECT_EQ(Q8_0::weight(row, 1), -12.796875f);       // 1638 * -128 * 2^-14
    EXPECT_EQ(Q8_0::weight(row, 2), 0.0999755859375f);
    EXPECT_EQ(Q8_0::weight(row, 3), -0.0999755859375f);
    EXPECT_EQ(Q8_0::weight(row, 4), 0.0f);
    EXPECT_EQ(Q8_0::weight(row, 31), -7.6981201171875f); // the last weight of a block
    EXPECT_EQ(Q8_0::weight(row, 32), -12.5f);            // the first of the next
    EXPECT_EQ(Q8_0::weight(row, 33), 7.5f);
}

// A layer table of one kind of matrix, as model.hpp's.
struct Layer {
    Tensor q;
};

// A run of layers holds its kind's matrix; a layer outside the run is another kind's business.
TEST(Layers, ARunHoldsItsKindsMatrix) {
    constexpr Layer mixed[] = {{tensor(DType::BF16, 1024, 3, 6144)},
                               {tensor(DType::BF16, 1024, 3, 6144)},
                               {tensor(DType::Q8_0, 1024, 3, 3264)}};
    EXPECT_TRUE(every_layer_holds<Bf16Matrix>(mixed, 0, 2, &Layer::q));
    EXPECT_TRUE((every_layer_holds<Matrix<Q8_0, 3, 1024>>(mixed, 2, 1, &Layer::q)));
}

TEST(Layers, ALayerOfAnotherDtypeInTheRunIsRefused) {
    constexpr Layer mixed[] = {{tensor(DType::BF16, 1024, 3, 6144)},
                               {tensor(DType::Q8_0, 1024, 3, 3264)}};
    EXPECT_FALSE(every_layer_holds<Bf16Matrix>(mixed, 0, 2, &Layer::q));
    EXPECT_FALSE(every_layer_holds<Bf16Matrix>(mixed, 1, 1, &Layer::q));
}

TEST(Layers, ALayerOfAnotherShapeInTheRunIsRefused) {
    constexpr Layer wide[] = {{tensor(DType::BF16, 1024, 3, 6144)},
                              {tensor(DType::BF16, 2048, 3, 12288)}};
    EXPECT_FALSE(every_layer_holds<Bf16Matrix>(wide, 0, 2, &Layer::q));
}
} // namespace
} // namespace mk

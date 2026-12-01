#include "config/format_bf16.hpp"
#include "config/weight_format.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>

namespace mk {
namespace {
// A format whose block holds 32 weights in 34 bytes, GGUF's Q8_0 layout, with no arithmetic:
// enough to feed the handle's proofs a block that is not one weight.
struct Blocks32 {
    struct Block {
        std::uint16_t scale;
        std::int8_t   weights[32];
    };
    static constexpr DType    dtype         = DType::Q8_0;
    static constexpr unsigned block_weights = 32;
    static constexpr unsigned step          = 32;
    static constexpr unsigned alignment     = 2;
    template <unsigned Cols>
    static float dot(const Block* row, const float* xs);
    static float weight(const Block* row, unsigned i);
};
static_assert(sizeof(Blocks32::Block) == 34);
static_assert(WeightFormat<Blocks32>);

// A type that leaves the block out is not a format.
struct NoBlock {
    static constexpr DType    dtype         = DType::BF16;
    static constexpr unsigned block_weights = 1;
    static constexpr unsigned step          = 256;
    static constexpr unsigned alignment     = 16;
};
static_assert(!WeightFormat<NoBlock>);

// The registry: BF16 is registered by its header, Q8_0 by nobody here.
static_assert(HasFormat<DType::BF16>);
static_assert(std::is_same_v<FormatOf<DType::BF16>, BF16>);
static_assert(!HasFormat<DType::Q8_0>);
static_assert(std::is_same_v<FormatOf<DType::Q8_0>, NoFormat<DType::Q8_0>>);
static_assert(!WeightFormat<FormatOf<DType::Q8_0>>);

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
    using Whole = Matrix<Blocks32, 2, 64>; // 2 blocks a row
    EXPECT_TRUE(Whole::whole_blocks());
    EXPECT_EQ(Whole::row_blocks, 2u);
    EXPECT_EQ(Whole::row_bytes, 68u);
    EXPECT_TRUE(Whole::holds(tensor(DType::Q8_0, 64, 2, 136)));
    using Partial = Matrix<Blocks32, 2, 48>; // a block and a half
    EXPECT_FALSE(Partial::whole_blocks());
    EXPECT_FALSE(Partial::holds(tensor(DType::Q8_0, 48, 2, 68)));
}

TEST(Matrix, RowsStartOnTheFormatsAlignment) {
    EXPECT_TRUE(rows_aligned<Bf16Matrix>(32));  // BF16 reads 16-byte words
    EXPECT_FALSE(rows_aligned<Bf16Matrix>(8));  // the file aligns tensors more coarsely
    using Narrow = Matrix<BF16, 3, 4>;          // rows 8 bytes apart
    EXPECT_FALSE(rows_aligned<Narrow>(32));
}

// A layer table of one kind of matrix, as model.hpp's.
struct Layer {
    Tensor q;
};

TEST(Layers, ShareADtypeWhenEveryLayerHasLayerZeros) {
    constexpr Layer same[] = {{tensor(DType::BF16, 1024, 3, 6144)},
                              {tensor(DType::BF16, 1024, 3, 6144)}};
    EXPECT_TRUE(layers_share_dtype(same, &Layer::q));
    EXPECT_TRUE(every_layer_holds<Bf16Matrix>(same, &Layer::q));
}

TEST(Layers, ALaterLayerOfAnotherDtypeIsRefused) {
    constexpr Layer mixed[] = {{tensor(DType::BF16, 1024, 3, 6144)},
                               {tensor(DType::Q8_0, 1024, 3, 3264)}};
    EXPECT_FALSE(layers_share_dtype(mixed, &Layer::q));
    EXPECT_FALSE(every_layer_holds<Bf16Matrix>(mixed, &Layer::q));
}

TEST(Layers, ALaterLayerOfAnotherShapeIsRefused) {
    constexpr Layer wide[] = {{tensor(DType::BF16, 1024, 3, 6144)},
                              {tensor(DType::BF16, 2048, 3, 12288)}};
    EXPECT_TRUE(layers_share_dtype(wide, &Layer::q));
    EXPECT_FALSE(every_layer_holds<Bf16Matrix>(wide, &Layer::q));
}
} // namespace
} // namespace mk

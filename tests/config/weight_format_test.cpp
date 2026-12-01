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

// The registry: BF16, Q8_0, Q4_K, Q5_K and Q6_K are registered by their headers, Q3_K by
// nobody.
static_assert(HasFormat<DType::BF16>);
static_assert(std::is_same_v<FormatOf<DType::BF16>, BF16>);
static_assert(HasFormat<DType::Q8_0>);
static_assert(std::is_same_v<FormatOf<DType::Q8_0>, Q8_0>);
static_assert(HasFormat<DType::Q4_K>);
static_assert(std::is_same_v<FormatOf<DType::Q4_K>, Q4_K>);
static_assert(HasFormat<DType::Q5_K>);
static_assert(std::is_same_v<FormatOf<DType::Q5_K>, Q5_K>);
static_assert(HasFormat<DType::Q6_K>);
static_assert(std::is_same_v<FormatOf<DType::Q6_K>, Q6_K>);
static_assert(!HasFormat<DType::Q3_K>);
static_assert(std::is_same_v<FormatOf<DType::Q3_K>, NoFormat<DType::Q3_K>>);
static_assert(!WeightFormat<FormatOf<DType::Q3_K>>);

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

// Qwen3.5-9B's ffn_gate.weight in Q4_K: 12,288 rows of 4,096 weights, 16 blocks of 144 bytes.
TEST(Matrix, AQ4_KMatrixIsRowsOf144ByteBlocks) {
    using Gate = Matrix<Q4_K, 12288, 4096>;
    EXPECT_TRUE(Gate::whole_blocks());
    EXPECT_EQ(Gate::row_blocks, 16u);
    EXPECT_EQ(Gate::row_bytes, 2304u);
    EXPECT_TRUE(Gate::holds(tensor(DType::Q4_K, 4096, 12288, 28311552)));
    EXPECT_FALSE(Gate::holds(tensor(DType::Q4_K, 4096, 12288, 28311551)));
    EXPECT_FALSE(Gate::holds(tensor(DType::Q8_0, 4096, 12288, 28311552)));
    EXPECT_FALSE((Matrix<Q4_K, 2, 384>::whole_blocks())); // a block and a half
    // Q4_K reads its halves as halves, so a row of one 144-byte block needs 2-byte alignment.
    using OneBlock = Matrix<Q4_K, 3, 256>;
    EXPECT_TRUE(rows_aligned<OneBlock>(32));
    EXPECT_TRUE(rows_aligned<OneBlock>(2));
    EXPECT_FALSE(rows_aligned<OneBlock>(1));
}

// The 12 bytes of scales of a Q4_K or Q5_K block that hold the 6-bit scales sc and mins m of
// its 8 sub-blocks, packed as ggml's quantize_row_q4_K_ref packs them: sub-blocks 0-3 in the low
// 6 bits of bytes 0-3 (scales) and 4-7 (mins); sub-blocks 4-7 in the nibbles of bytes 8-11
// (scale low, min high), their top 2 bits in the top 2 bits of bytes 0-3 (scale) and 4-7 (min).
void pack_k4_scales(std::uint8_t (&q)[12], const unsigned (&sc)[8], const unsigned (&m)[8]) {
    for (unsigned j = 0; j < 4; ++j) {
        q[j]     = static_cast<std::uint8_t>(sc[j] | (sc[j + 4] >> 4) << 6);
        q[j + 4] = static_cast<std::uint8_t>(m[j] | (m[j + 4] >> 4) << 6);
        q[j + 8] = static_cast<std::uint8_t>((sc[j + 4] & 0xFu) | (m[j + 4] & 0xFu) << 4);
    }
}

// A Q4_K or Q5_K block as its definition gives it: halves d and dmin, and the 6-bit scale and
// min of each sub-block.
struct KBlockSpec {
    std::uint16_t d;
    std::uint16_t dmin;
    float         d_value; // d as a float: a power of two, so every expected product is exact
    float         dmin_value;
    unsigned      sc[8];
    unsigned      m[8];
};
// Block 0: scales and mins whose high 2 bits are each of 00, 01, 10 and 11 in sub-blocks 4-7,
// so the split packing is exercised. Block 1: a negative d, and the sub-blocks reversed.
constexpr KBlockSpec k4_blocks[2] = {
    {0x3800, 0x3400, 0.5f, 0.25f, {1, 10, 37, 63, 33, 50, 7, 63}, {2, 0, 41, 5, 20, 1, 45, 62}},
    {0xc000, 0x3c00, -2.0f, 1.0f, {63, 7, 50, 33, 63, 37, 10, 1}, {62, 45, 1, 20, 5, 41, 0, 2}},
};
// The quant of weight j of block b, below `levels`: a multiplicative hash, so no two weights a
// misread index confuses (another nibble, byte, bit plane or block) agree throughout.
constexpr unsigned k_quant(unsigned b, unsigned j, unsigned levels) {
    return static_cast<unsigned>((b * 256 + j) * std::uint32_t{2654435761u} >> 20) % levels;
}

// Weight j of a Q4_K block is d * scale * q - dmin * min of its sub-block j / 32, with q the low
// nibble of byte j / 64 * 32 + j % 32 when j / 32 is even and its high nibble when odd.
TEST(Q4_KFormat, AWeightIsItsSubBlocksScaleTimesItsQuantLessItsMin) {
    Q4_K::Block row[2]{};
    for (unsigned b = 0; b < 2; ++b) {
        row[b].d    = k4_blocks[b].d;
        row[b].dmin = k4_blocks[b].dmin;
        pack_k4_scales(row[b].scales, k4_blocks[b].sc, k4_blocks[b].m);
        for (unsigned j = 0; j < 256; ++j) {
            row[b].qs[j / 64 * 32 + j % 32] |=
                static_cast<std::uint8_t>(k_quant(b, j, 16) << (j / 32 % 2 * 4));
        }
    }
    for (unsigned i = 0; i < 512; ++i) {
        const KBlockSpec& s = k4_blocks[i / 256];
        const unsigned    j = i % 256;
        const float       want =
            s.d_value * static_cast<float>(s.sc[j / 32] * k_quant(i / 256, j, 16)) -
            s.dmin_value * static_cast<float>(s.m[j / 32]);
        EXPECT_EQ(Q4_K::weight(row, i), want) << "weight " << i;
    }
    // By hand, as d * scale * q - dmin * min.
    EXPECT_EQ(Q4_K::weight(row, 0), -0.5f);    // 0.5 * 1 * 0 - 0.25 * 2
    EXPECT_EQ(Q4_K::weight(row, 31), 5.0f);    // 0.5 * 1 * 11 - 0.25 * 2: a sub-block's last
    EXPECT_EQ(Q4_K::weight(row, 33), 10.0f);   // 0.5 * 10 * 2 - 0: the next's, a high nibble
    EXPECT_EQ(Q4_K::weight(row, 129), 242.5f); // 0.5 * 33 * 15 - 0.25 * 20: split 6-bit values
    EXPECT_EQ(Q4_K::weight(row, 255), 110.5f); // 0.5 * 63 * 4 - 0.25 * 62: a block's last
    EXPECT_EQ(Q4_K::weight(row, 256), -944.0f); // -2 * 63 * 7 - 62: the next block's first
    EXPECT_EQ(Q4_K::weight(row, 511), -24.0f);  // -2 * 1 * 11 - 2
}

// Qwen3.5-9B's attn_qkv.weight in Q5_K: 8,192 rows of 4,096 weights, 16 blocks of 176 bytes.
TEST(Matrix, AQ5_KMatrixIsRowsOf176ByteBlocks) {
    using Qkv = Matrix<Q5_K, 8192, 4096>;
    EXPECT_TRUE(Qkv::whole_blocks());
    EXPECT_EQ(Qkv::row_blocks, 16u);
    EXPECT_EQ(Qkv::row_bytes, 2816u);
    EXPECT_TRUE(Qkv::holds(tensor(DType::Q5_K, 4096, 8192, 23068672)));
    EXPECT_FALSE(Qkv::holds(tensor(DType::Q5_K, 4096, 8192, 23068671)));
    EXPECT_FALSE(Qkv::holds(tensor(DType::Q4_K, 4096, 8192, 23068672)));
    EXPECT_FALSE((Matrix<Q5_K, 2, 384>::whole_blocks())); // a block and a half
    // Q5_K reads its halves as halves, so a row of one 176-byte block needs 2-byte alignment.
    using OneBlock = Matrix<Q5_K, 3, 256>;
    EXPECT_TRUE(rows_aligned<OneBlock>(32));
    EXPECT_TRUE(rows_aligned<OneBlock>(2));
    EXPECT_FALSE(rows_aligned<OneBlock>(1));
}

// Weight j of a Q5_K block is Q4_K's with a 5-bit q: the nibble Q4_K reads, plus 16 when bit
// j / 32 of high-bit byte j % 32 is set.
TEST(Q5_KFormat, AWeightsQuantHasAFifthBitInItsOwnPlane) {
    Q5_K::Block row[2]{};
    for (unsigned b = 0; b < 2; ++b) {
        row[b].d    = k4_blocks[b].d;
        row[b].dmin = k4_blocks[b].dmin;
        pack_k4_scales(row[b].scales, k4_blocks[b].sc, k4_blocks[b].m);
        for (unsigned j = 0; j < 256; ++j) {
            const unsigned q = k_quant(b, j, 32);
            row[b].qs[j / 64 * 32 + j % 32] |= static_cast<std::uint8_t>(q % 16 << (j / 32 % 2 * 4));
            row[b].qh[j % 32] |= static_cast<std::uint8_t>(q / 16 << (j / 32));
        }
    }
    for (unsigned i = 0; i < 512; ++i) {
        const KBlockSpec& s = k4_blocks[i / 256];
        const unsigned    j = i % 256;
        const float       want =
            s.d_value * static_cast<float>(s.sc[j / 32] * k_quant(i / 256, j, 32)) -
            s.dmin_value * static_cast<float>(s.m[j / 32]);
        EXPECT_EQ(Q5_K::weight(row, i), want) << "weight " << i;
    }
    // By hand, as d * scale * q - dmin * min.
    EXPECT_EQ(Q5_K::weight(row, 31), 5.0f);    // 0.5 * 1 * 11 - 0.25 * 2: no high bit
    EXPECT_EQ(Q5_K::weight(row, 33), 90.0f);   // 0.5 * 10 * 18 - 0: high bit 1 of byte 1
    EXPECT_EQ(Q5_K::weight(row, 129), 506.5f); // 0.5 * 33 * 31 - 0.25 * 20: the largest q
    EXPECT_EQ(Q5_K::weight(row, 255), 614.5f); // 0.5 * 63 * 20 - 0.25 * 62: high bit 7
    EXPECT_EQ(Q5_K::weight(row, 256), -2960.0f); // -2 * 63 * 23 - 62: the next block's first
}

// Qwen3.5-9B's ffn_down.weight in Q6_K: 4,096 rows of 12,288 weights, 48 blocks of 210 bytes.
TEST(Matrix, AQ6_KMatrixIsRowsOf210ByteBlocks) {
    using Down = Matrix<Q6_K, 4096, 12288>;
    EXPECT_TRUE(Down::whole_blocks());
    EXPECT_EQ(Down::row_blocks, 48u);
    EXPECT_EQ(Down::row_bytes, 10080u);
    EXPECT_TRUE(Down::holds(tensor(DType::Q6_K, 12288, 4096, 41287680)));
    EXPECT_FALSE(Down::holds(tensor(DType::Q6_K, 12288, 4096, 41287679)));
    EXPECT_FALSE(Down::holds(tensor(DType::Q5_K, 12288, 4096, 41287680)));
    EXPECT_FALSE((Matrix<Q6_K, 2, 384>::whole_blocks())); // a block and a half
    // A 210-byte block is not a multiple of 4 bytes, so Q6_K reads nothing wider than its half:
    // rows of one block each start on 2 bytes and are aligned in a file that aligns on 2.
    using OneBlock = Matrix<Q6_K, 3, 256>;
    EXPECT_TRUE(rows_aligned<OneBlock>(32));
    EXPECT_TRUE(rows_aligned<OneBlock>(2));
    EXPECT_FALSE(rows_aligned<OneBlock>(1));
}

// A Q6_K block as its definition gives it: a half d, and the signed scale of each group of 16.
struct Q6BlockSpec {
    std::uint16_t d;
    float         d_value; // a power of two, so every expected product is exact
    int           sc[16];
};
// Block 0: scales of both signs, the extremes among them. Block 1: a negative d, reversed.
constexpr Q6BlockSpec q6_blocks[2] = {
    {0x3800, 0.5f, {1, -2, 3, -4, 127, -128, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14}},
    {0xc000, -2.0f, {-14, 13, -12, 11, -10, 9, -8, 7, -6, 5, -128, 127, -4, 3, -2, 1}},
};

// Weight j of a Q6_K block is d * scale * (q - 32) for its group j / 16 and 6-bit q. The quants
// are packed as ggml's quantize_row_q6_K_ref packs them: in each 128 weights, byte l of 64 holds
// the low 4 bits of weights l (low nibble) and l + 64 (high), and byte l of 32 holds the high 2
// bits of weights l, l + 32, l + 64 and l + 96, from the lowest bits up.
TEST(Q6_KFormat, AWeightIsItsGroupsScaleTimesItsSixBitQuantLess32) {
    Q6_K::Block row[2]{};
    for (unsigned b = 0; b < 2; ++b) {
        row[b].d = q6_blocks[b].d;
        for (unsigned g = 0; g < 16; ++g) {
            row[b].scales[g] = static_cast<std::int8_t>(q6_blocks[b].sc[g]);
        }
        for (unsigned half = 0; half < 2; ++half) {
            std::uint8_t* ql = row[b].ql + half * 64;
            std::uint8_t* qh = row[b].qh + half * 32;
            for (unsigned l = 0; l < 32; ++l) {
                unsigned q[4]; // weights l, l + 32, l + 64 and l + 96 of this half
                for (unsigned k = 0; k < 4; ++k) {
                    q[k] = k_quant(b, half * 128 + l + 32 * k, 64);
                }
                ql[l]      = static_cast<std::uint8_t>((q[0] & 0xFu) | (q[2] & 0xFu) << 4);
                ql[l + 32] = static_cast<std::uint8_t>((q[1] & 0xFu) | (q[3] & 0xFu) << 4);
                qh[l] = static_cast<std::uint8_t>(q[0] >> 4 | q[1] >> 4 << 2 | q[2] >> 4 << 4 |
                                                  q[3] >> 4 << 6);
            }
        }
    }
    for (unsigned i = 0; i < 512; ++i) {
        const Q6BlockSpec& s = q6_blocks[i / 256];
        const unsigned     j = i % 256;
        const int          q = static_cast<int>(k_quant(i / 256, j, 64)) - 32;
        EXPECT_EQ(Q6_K::weight(row, i), s.d_value * static_cast<float>(s.sc[j / 16] * q))
            << "weight " << i;
    }
    // By hand, as d * scale * (q - 32).
    EXPECT_EQ(Q6_K::weight(row, 0), -16.0f);   // 0.5 * 1 * -32: the smallest q
    EXPECT_EQ(Q6_K::weight(row, 15), -6.0f);   // 0.5 * 1 * -12: a group's last
    EXPECT_EQ(Q6_K::weight(row, 16), -23.0f);  // 0.5 * -2 * 23: the next group's first
    EXPECT_EQ(Q6_K::weight(row, 79), 1079.5f); // 0.5 * 127 * 17: a high nibble
    EXPECT_EQ(Q6_K::weight(row, 80), 704.0f);  // 0.5 * -128 * -11
    EXPECT_EQ(Q6_K::weight(row, 127), 24.0f);  // 0.5 * -6 * -8: high bits 6-7 of byte 31
    EXPECT_EQ(Q6_K::weight(row, 128), 94.5f);  // 0.5 * 7 * 27: the second half's first
    EXPECT_EQ(Q6_K::weight(row, 255), 84.0f);  // 0.5 * -14 * -12: a block's last
    EXPECT_EQ(Q6_K::weight(row, 256), 644.0f); // -2 * -14 * 23: the next block's first
    EXPECT_EQ(Q6_K::weight(row, 511), 42.0f);  // -2 * 1 * -21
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

// dequant_probe <raw> <f32> <columns>: every weight of the rows in <raw> through the format
// that dtype DTYPE selects (F::weight, what both decoders read), against gguf-py's values in
// <f32>, bit for bit. verify.sh dequant compiles it once per dtype with -DDTYPE=<id>.
#include "config/formats.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using F     = mk::FormatOf<static_cast<mk::DType>(DTYPE)>;
using Block = F::Block;

static std::vector<char> read(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: dequant_probe <raw> <f32> <columns>\n");
        return 2;
    }
    const std::vector<char> raw   = read(argv[1]);
    const std::vector<char> f32   = read(argv[2]);
    const unsigned long     cols  = std::stoul(argv[3]);
    std::vector<Block>      rows(raw.size() / sizeof(Block));
    std::vector<float>      want(f32.size() / sizeof(float));
    std::memcpy(rows.data(), raw.data(), rows.size() * sizeof(Block));
    std::memcpy(want.data(), f32.data(), want.size() * sizeof(float));
    if (raw.size() % sizeof(Block) != 0 || cols % F::block_weights != 0 ||
        want.size() != rows.size() * F::block_weights || want.size() % cols != 0) {
        std::printf("%s: the sizes disagree: %zu bytes, %zu values, %lu columns\n", argv[1],
                    raw.size(), want.size(), cols);
        return 1;
    }
    const unsigned long row_blocks = cols / F::block_weights;
    std::size_t         differ     = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const float got = F::weight(rows.data() + i / cols * row_blocks,
                                    static_cast<unsigned>(i % cols));
        if (std::bit_cast<std::uint32_t>(got) != std::bit_cast<std::uint32_t>(want[i]) &&
            !(std::isnan(got) && std::isnan(want[i])) && differ++ < 5) {
            std::printf("  weight %zu: %a here, %a in gguf-py\n", i, double{got}, double{want[i]});
        }
    }
    std::printf("%s: %zu weights in %zu rows, %zu differ\n", argv[1], want.size(),
                want.size() / cols, differ);
    return differ == 0 ? 0 : 1;
}

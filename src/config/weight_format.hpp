#pragma once
#include "base/host_device.hpp"
#include "config/platform.hpp"
#include "model/model_types.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>

// Weight formats as types, and a matrix of the file as a typed handle. A format owns the block
// layout of one GGUF dtype and the row kernel that reads it, so the decoders are written
// against the format of each matrix and never against a weight's bits. A new format is a
// header that defines the type and registers it (config/format_bf16.hpp), and its line in
// config/formats.hpp. nvcc compiles this header: C++20 only.
namespace mk {
#ifdef __CUDACC__
// The sum of v over the warp's lanes. Every lane gets it.
__device__ inline float warp_sum(float v) {
    for (unsigned lanes = warp_size / 2; lanes > 0; lanes /= 2) {
        v += __shfl_xor_sync(full_warp_mask, v, lanes);
    }
    return v;
}
#endif

// A row is whole blocks: an F::Block holds F::block_weights weights, and a row is an array
// of them. F::dot<Cols>(row, xs) is the dot product of the Cols weights at row with xs,
// computed by one whole warp. Every lane gets the result. Cols is a multiple of F::step, and
// row starts on a multiple of F::alignment bytes. F::weight(row, i) is weight i of the row,
// for one thread, on the device or the host, so a host test can check a format's decode.
template <class F>
concept WeightFormat = requires(const typename F::Block* row, const float* xs, unsigned i) {
    { F::dtype } -> std::convertible_to<DType>;
    { F::block_weights } -> std::convertible_to<unsigned>;
    { F::step } -> std::convertible_to<unsigned>;
    { F::alignment } -> std::convertible_to<unsigned>;
    { F::template dot<F::step>(row, xs) } -> std::same_as<float>;
    { F::weight(row, i) } -> std::same_as<float>;
};

// The registry: a format's header specialises FormatFor for its dtype with `using type`.
template <DType D>
struct FormatFor {};
template <DType D>
concept HasFormat =
    requires { typename FormatFor<D>::type; } && WeightFormat<typename FormatFor<D>::type>;

// What FormatOf names for a dtype nobody registered, so an architecture can still name its
// matrices and then say which tensor has no format (format_registered).
template <DType D>
struct NoFormat {};
template <DType D>
struct FormatOrNone {
    using type = NoFormat<D>;
};
template <DType D>
    requires HasFormat<D>
struct FormatOrNone<D> {
    using type = typename FormatFor<D>::type;
};
// The format a GGUF dtype selects.
template <DType D>
using FormatOf = typename FormatOrNone<D>::type;

// Whether dtype D has a format. Its own assertion fails first, with D in the instantiation,
// and the caller's assertion then names the tensor.
template <DType D>
struct FormatRegistered {
    static_assert(HasFormat<D>, "no weight format is registered for this GGUF dtype: a format "
                                "is a header under src/config/ that specialises FormatFor");
    static constexpr bool value = HasFormat<D>;
};
template <DType D>
constexpr bool format_registered = FormatRegistered<D>::value;


// The row kernel the megakernel runs for a matrix of format F on GPU G: F's own, unless a
// tuning run registered a faster one for that pair under src/config/tuned/ (docs/TUNING.md).
template <class F, class G>
struct RowKernelFor {
    using type = F;
};
// A kernel K that reads F's rows: F's blocks, weights and dtype, and F's step and alignment, so
// every proof the megakernel makes about F's rows holds for K and every model that compiled with
// F's own kernel still compiles.
template <class K, class F>
concept ReadsRowsOf = WeightFormat<K> && WeightFormat<F> &&
                      std::same_as<typename K::Block, typename F::Block> && K::dtype == F::dtype &&
                      K::block_weights == F::block_weights && K::step == F::step &&
                      K::alignment == F::alignment;
template <class F, class G>
    requires ReadsRowsOf<typename RowKernelFor<F, G>::type, F>
using RowKernelOf = typename RowKernelFor<F, G>::type;

// A matrix of the file as a handle. The type carries what every instance shares: the format
// and the shape. The value carries what differs: where it starts. GGUF stores a matrix
// row-major with dims {columns, rows}.
template <class F, unsigned Rows, unsigned Cols>
struct Matrix {
    using Format = F;
    static constexpr unsigned      rows       = Rows;
    static constexpr unsigned      cols       = Cols;
    static constexpr std::uint64_t row_blocks = Cols / F::block_weights;
    static constexpr std::uint64_t row_bytes  = row_blocks * sizeof(typename F::Block);
    std::uint64_t                  offset; // from the start of the tensor data

    // Row r of the matrix, in tensor data that starts at base. Rows are row_blocks apart.
    MK_HOST_DEVICE const typename F::Block* row(const std::byte* base, std::size_t r) const {
        return reinterpret_cast<const typename F::Block*>(base + offset) + r * row_blocks;
    }
    // Whether a row is whole blocks of the format.
    static constexpr bool whole_blocks() {
        return Cols % F::block_weights == 0;
    }
    // Whether tensor t is this matrix: its dtype, its shape, whole blocks and its byte count.
    static constexpr bool holds(const Tensor& t) {
        return t.dtype == F::dtype && t.n_dims == 2 && t.dims[0] == Cols && t.dims[1] == Rows &&
               whole_blocks() && t.bytes == Rows * row_bytes;
    }
};
// Whether layers first to first + count - 1 of a layer table each hold matrix Mat in their
// tensor `field` (a member of the table's Layer): the layers of one run of a kind.
template <class Mat, class Layers, class Field>
constexpr bool every_layer_holds(const Layers& layers, std::size_t first, std::size_t count,
                                 Field field) {
    for (std::size_t l = first; l < first + count; ++l) {
        if (!Mat::holds(layers[l].*field)) {
            return false;
        }
    }
    return true;
}

// Whether every row of matrix Mat starts on its format's alignment, in tensor data whose
// tensors start on multiples of file_alignment bytes. The megakernel asserts it, and nvcc
// refuses a call to a host function in device code, even inside a static_assert.
template <class Mat>
MK_HOST_DEVICE constexpr bool rows_aligned(std::uint64_t file_alignment) {
    return file_alignment % Mat::Format::alignment == 0 &&
           Mat::row_bytes % Mat::Format::alignment == 0;
}
template <class T>
concept MatrixHandle = WeightFormat<typename T::Format> && requires(T m) {
    { T::rows } -> std::convertible_to<unsigned>;
    { T::cols } -> std::convertible_to<unsigned>;
    { m.offset } -> std::convertible_to<std::uint64_t>;
};
} // namespace mk

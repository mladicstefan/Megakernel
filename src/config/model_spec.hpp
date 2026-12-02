#pragma once
#include "base/host_device.hpp"
#include "config/weight_format.hpp"
#include "model/model_types.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

// What a decoder needs to know about a model. A model is a type that says what the numbers
// of the generated model.hpp mean for its architecture (src/arch/), and the decoders are
// templates over it, so every width is a constant in the kernels. nvcc compiles this
// header: C++20 only.
namespace mk {
// How deep and how wide the decoder is.
template <class M>
concept ModelShape = requires {
    { M::n_layer } -> std::convertible_to<unsigned>;
    { M::n_embd } -> std::convertible_to<unsigned>;
    { M::n_ff } -> std::convertible_to<unsigned>; // the feed-forward width
};

// Its grouped-query attention: n_head query heads share n_head_kv KV heads.
template <class M>
concept ModelAttention = requires {
    { M::n_head } -> std::convertible_to<unsigned>;
    { M::n_head_kv } -> std::convertible_to<unsigned>;
    { M::head_dim } -> std::convertible_to<unsigned>;
};

// What it reads: tokens of its vocabulary, up to the context length it was trained for.
template <class M>
concept ModelTokens = requires {
    { M::n_vocab } -> std::convertible_to<unsigned>;
    { M::context_length } -> std::convertible_to<std::uint32_t>;
};

// The constants of its RMSNorm and its RoPE.
template <class M>
concept ModelConstants = requires {
    { M::norm_eps } -> std::convertible_to<float>;
    { M::rope_base } -> std::convertible_to<float>;
};

// The tensors a decoder reads: the embedding, the output norm and matrix, and a table of
// every layer's tensors by their GGUF names.
template <class M>
concept ModelTensors = requires(std::size_t layer) {
    { M::token_embd } -> std::convertible_to<Tensor>;
    { M::output_norm } -> std::convertible_to<Tensor>;
    { M::output } -> std::convertible_to<Tensor>;
    M::layers[layer];
};

template <class M>
concept ModelSpec = ModelShape<M> && ModelAttention<M> && ModelTokens<M> && ModelConstants<M> &&
                    ModelTensors<M>;

// A model's layers as runs: Count consecutive layers of one kind, the first of them First. A
// kind of layer is a type that names the layer's matrices, each in the format its tensor has
// there, so a file whose layers differ in formats has several. Code is written once per kind;
// a layer's index and its offsets stay values.
template <class Kind, std::uint32_t First, std::uint32_t Count>
struct LayerRun {
    using kind                           = Kind;
    static constexpr std::uint32_t first = First;
    static constexpr std::uint32_t count = Count;
};
template <class... Runs>
struct LayerRuns {};

// The runs of equal neighbours in a table of N layers: run r is runs[r].count layers from
// runs[r].first, and count runs hold the table.
template <std::size_t N>
struct RunTable {
    struct Run {
        std::uint32_t first = 0, count = 0;
    };
    std::uint32_t count   = 0;
    Run           runs[N] = {};
};
// The runs of layers whose keys are equal, key(layer) giving what makes a layer's kind.
template <class Layer, std::size_t N, class Key>
constexpr RunTable<N> run_lengths(const Layer (&layers)[N], Key key) {
    RunTable<N> t{};
    for (std::uint32_t l = 0; l < N; ++l) {
        if (l == 0 || !(key(layers[l]) == key(layers[l - 1]))) {
            t.runs[t.count++].first = l;
        }
        ++t.runs[t.count - 1].count;
    }
    return t;
}
// A RunTable's runs as types, each of the kind KindAt<its first layer>.
template <const auto& Table, template <std::size_t> class KindAt, std::size_t... R>
auto runs_of(std::index_sequence<R...>) -> LayerRuns<
    LayerRun<KindAt<Table.runs[R].first>, Table.runs[R].first, Table.runs[R].count>...>;
template <const auto& Table, template <std::size_t> class KindAt>
using RunsOf = decltype(runs_of<Table, KindAt>(std::make_index_sequence<Table.count>{}));

// Whether runs Rs hold layers 0 to n - 1, each once, in order.
template <class... Rs>
constexpr bool holds_layers(LayerRuns<Rs...>, std::uint32_t n) {
    const std::uint32_t first[] = {Rs::first..., 0}, count[] = {Rs::count..., 0};
    std::uint32_t       next    = 0;
    for (std::size_t r = 0; r < sizeof...(Rs); ++r) {
        if (first[r] != next || count[r] == 0) {
            return false;
        }
        next += count[r];
    }
    return next == n;
}

// Calls f(std::type_identity<Kind>{}, l) for each layer l in order, Kind being its run's: one
// loop per run, in host or device code. f is the caller's, a host or a device lambda, so nvcc
// is told not to check that one function serves both.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <class R, class F>
MK_HOST_DEVICE void for_each_layer_of(F& f) {
    for (std::uint32_t l = R::first; l < R::first + R::count; ++l) {
        f(std::type_identity<typename R::kind>{}, l);
    }
}
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <class... Rs, class F>
MK_HOST_DEVICE void for_each_layer(LayerRuns<Rs...>, F&& f) {
    (for_each_layer_of<Rs>(f), ...);
}

// A kind of layer of model M: each matrix it multiplies by as a typed handle
// (config/weight_format.hpp), the format its tensors' dtype selects and M's shape. A decoder
// reads a matrix through these, so it is written for any format.
template <class B, class M>
concept BlockMatrices =
    MatrixHandle<typename B::Q> && MatrixHandle<typename B::K> && MatrixHandle<typename B::V> &&
    MatrixHandle<typename B::O> && MatrixHandle<typename B::Gate> &&
    MatrixHandle<typename B::Up> && MatrixHandle<typename B::Down> &&
    B::Q::rows == M::n_head * M::head_dim && B::Q::cols == M::n_embd &&
    B::K::rows == M::n_head_kv * M::head_dim && B::K::cols == M::n_embd &&
    B::V::rows == M::n_head_kv * M::head_dim && B::V::cols == M::n_embd &&
    B::O::rows == M::n_embd && B::O::cols == M::n_head * M::head_dim &&
    B::Gate::rows == M::n_ff && B::Gate::cols == M::n_embd && B::Up::rows == M::n_ff &&
    B::Up::cols == M::n_embd && B::Down::rows == M::n_embd && B::Down::cols == M::n_ff;
template <class M, class... Rs>
constexpr bool every_kind_has_matrices(LayerRuns<Rs...>) {
    return (BlockMatrices<typename Rs::kind, M> && ...);
}

// The matrices of a model: the embedding and the output matrix as handles, and its layers as
// Runs, a LayerRuns that holds every layer once, in order, each kind a BlockMatrices.
template <class M>
concept ModelMatrices =
    ModelSpec<M> && MatrixHandle<typename M::Embd> && MatrixHandle<typename M::Output> &&
    M::Embd::rows == M::n_vocab && M::Embd::cols == M::n_embd &&
    M::Output::rows == M::n_vocab && M::Output::cols == M::n_embd &&
    holds_layers(typename M::Runs{}, M::n_layer) &&
    every_kind_has_matrices<M>(typename M::Runs{});
} // namespace mk

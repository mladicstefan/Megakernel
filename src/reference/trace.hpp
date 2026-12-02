#pragma once
#include "config/model_spec.hpp"

#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>

// The working memory of one decode step, which the reference pass fills and the megakernel
// fills in part, and its tensors by name. Apart from forward.hpp so that a host test needs no
// model and no CUDA. nvcc compiles this header: C++20 only.
namespace mk {
// Each kernel reads some fields and writes one. A layer's are its architecture's LayerTrace:
// every intermediate any kind of its layers has.
template <ModelSpec M>
struct Trace {
    using Model = M;
    float                  embd[M::n_embd];
    typename M::LayerTrace layers[M::n_layer];
    float                  result_norm[M::n_embd];
    float                  result_output[M::n_vocab]; // the logits
};

// Calls f(layer, name, values) for every tensor of a trace but the logits, in the order a
// step computes them: a layer's are those its kind names. layer is -1 for a tensor that
// belongs to no layer. The names are the file names of a tools/reference dump.
template <class TraceT, class F>
void for_each_tensor(TraceT& t, F&& f) {
    using M = typename std::remove_const_t<TraceT>::Model;
    f(-1, std::string_view{"embd"}, std::span{t.embd});
    for_each_layer(typename M::Runs{}, [&]<class R>(std::type_identity<R>, std::uint32_t l) {
        R::kind::for_each_tensor(t.layers[l], [&](std::string_view name, auto values) {
            f(static_cast<int>(l), name, values);
        });
    });
    f(-1, std::string_view{"result_norm"}, std::span{t.result_norm});
}
} // namespace mk

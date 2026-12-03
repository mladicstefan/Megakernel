#include "config/build.hpp"
#include "megakernel/cost.hpp"
#include "megakernel/phases.hpp"

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <print>
#include <string_view>
#include <system_error>

// cost <steps> [<measured ms per step>]: the build's floor and prediction for a decode of
// positions 0 to steps - 1, as the perf gate runs it. With a measurement, it exits 1 when the
// step is slower than predicted plus the GPU's gate_residual, or faster than the floor. It runs
// nothing on a GPU: every number is a constant of the build.
namespace {
using C = mk::BuildConfig;
using G = mk::BuildGpu;
using Step = mk::StepOps<C>;
constexpr mk::fusion::GridShape kShape = mk::shape_of<C>;

const char* label(mk::Source s) {
    switch (s) {
    case mk::Source::Measured: return "measured";
    case mk::Source::Specification: return "specification";
    case mk::Source::Estimated: return "estimated";
    case mk::Source::Unmeasured: break;
    }
    return "unmeasured";
}

// f's mean over positions 0 to steps - 1, in ms; its basis is the same at every position.
template <class F>
mk::Time mean_ms(F f, unsigned steps) {
    mk::Time sum{0, f(0).basis};
    for (unsigned pos = 0; pos < steps; ++pos) {
        sum.seconds += f(pos).seconds;
    }
    return {sum.seconds * 1e3 / steps, sum.basis};
}

template <class T>
bool parse(std::string_view s, T& out) {
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
    return ec == std::errc{} && end == s.data() + s.size();
}
} // namespace

int main(int argc, char** argv) {
    unsigned steps    = 0;
    double   measured = 0;
    if (argc < 2 || argc > 3 || !parse(argv[1], steps) || steps == 0 || steps > C::n_ctx ||
        (argc == 3 && (!parse(argv[2], measured) || !(measured > 0)))) {
        std::println(stderr, "usage: cost <steps, 1 to {}> [<measured ms per step>]", C::n_ctx);
        return 2;
    }
    const mk::Time bound =
        mean_ms([](unsigned p) { return mk::lower_bound<G>(Step{}, kShape, p); }, steps);
    const mk::Time pred =
        mean_ms([](unsigned p) { return mk::predict<G>(Step{}, kShape, p); }, steps);
    const mk::fusion::Traffic last = mk::fusion::traffic(Step{}, kShape, steps - 1);

    std::println("cost       {}, {} blocks, {} barriers a step, positions 0 to {}", G::name,
                 kShape.blocks, mk::fusion::barriers(Step{}), steps - 1);
    std::println("traffic    {} B of weights, {} B of state (KV cache and recurrent state) at "
                 "position {}, {} B read again by every block (not priced)",
                 last.weights, last.state, steps - 1, last.rereads);
    if (!bound.known()) {
        std::println("bound      unmeasured: {} has no peak DRAM rate", G::name);
    } else {
        std::println("bound      {:.3f} ms  proven: compulsory bytes at {:.0f} GB/s ({})",
                     bound.seconds, G::dram_peak.value / 1e9, label(G::dram_peak.source));
    }
    if (!pred.known()) {
        std::println("predicted  unmeasured: {} has no measured prices; nothing to check", G::name);
        return 0;
    }
    std::println("predicted  {:.3f} ms  estimated: bytes at {:.0f} GB/s ({}), barriers at {:.3f} "
                 "us ({}){}",
                 pred.seconds, G::dram.value / 1e9, label(G::dram.source), G::barrier.value * 1e6,
                 label(G::barrier.source), pred.rests_on_estimate() ? ", on an estimated price" : "");
    if (G::gate_residual.source == mk::Source::Unmeasured) {
        std::println("residual   unmeasured: nothing to check");
        return 0;
    }
    const double limit = pred.seconds + G::gate_residual.value * 1e3;
    std::println("residual   {:.3f} ms  {}: the limit is {:.3f} ms", G::gate_residual.value * 1e3,
                 label(G::gate_residual.source), limit);
    if (argc < 3) {
        return 0;
    }
    if (measured > limit) {
        std::println("FAIL measured {:.3f} ms is past predicted + residual, {:.3f} ms", measured, limit);
        return 1;
    }
    if (bound.known() && measured < bound.seconds) {
        std::println("FAIL measured {:.3f} ms is under the proven floor, {:.3f} ms: the measurement "
                     "or a price is wrong",
                     measured, bound.seconds);
        return 1;
    }
    std::println("ok         measured {:.3f} ms, {:+.1f}% against predicted", measured,
                 (measured / pred.seconds - 1) * 100);
    return 0;
}

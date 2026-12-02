#pragma once
#include "config/gpu_catalogue.hpp"
#include "megakernel/effects.hpp"

#include <algorithm>
#include <concepts>
#include <cstdint>

// What can be said about a step's speed at compile time (docs/FUSION.md, "Speed"): a floor
// that no schedule of its ops beats, a prediction under a model whose prices carry their
// source, and merge dominance, which needs no price. The traffic is effects.hpp's, from the
// same declarations the proofs read. The kernel includes none of this. nvcc compiles this
// header: C++20 only.
namespace mk {
// A time in seconds, and the weakest source of the prices it rests on. Unmeasured: no time.
struct Time {
    double seconds = 0;
    Source basis   = Source::Unmeasured;
    constexpr bool known() const {
        return basis != Source::Unmeasured;
    }
    constexpr bool rests_on_estimate() const {
        return basis == Source::Estimated;
    }
};

// The floor: the step's compulsory bytes at the DRAM's peak rate. Proven for any schedule of
// the launch's ops, as the cut moves no compulsory byte and nothing reads DRAM faster than its
// peak, once the peak is right. Sound while traffic leaves out what a step reads (the norms'
// weights and the embedding's row), never if it counted more.
template <CostModel G, class L>
constexpr Time lower_bound(L launch, const fusion::GridShape& g, std::uint64_t pos) {
    if (G::dram_peak.source == Source::Unmeasured) {
        return {};
    }
    const double bytes = static_cast<double>(fusion::traffic(launch, g, pos).compulsory());
    return {bytes / G::dram_peak.value, G::dram_peak.source};
}

// The model: the compulsory bytes at the rate a reading kernel reaches, and every barrier at
// its price. It does not see the bytes blocks read again, phases too small to reach the rate,
// load imbalance, or arithmetic; the gate's residual stands for them.
template <CostModel G, class L>
constexpr Time predict(L launch, const fusion::GridShape& g, std::uint64_t pos) {
    const Source basis = std::max(G::dram.source, G::barrier.source);
    if (basis == Source::Unmeasured) {
        return {};
    }
    const double bytes = static_cast<double>(fusion::traffic(launch, g, pos).compulsory());
    return {bytes / G::dram.value + fusion::barriers(launch) * G::barrier.value, basis};
}

// Merge dominance. Two cuts of the same work (the precondition, required: the merge changed
// no partition and repeats no op) read the same bytes, so the one with no more barriers is no
// slower under the model for any barrier price >= 0. With min_phases, which megakernel.cu
// asserts equals the layer's phases, the build's cut is then no slower than any valid cut of
// its op order, at any barrier price.
template <class Merged, class Split>
    requires std::same_as<fusion::Work<Merged>, fusion::Work<Split>>
constexpr bool no_slower(const fusion::GridShape& g, std::uint64_t pos) {
    return fusion::traffic(Merged{}, g, pos) == fusion::traffic(Split{}, g, pos) &&
           fusion::barriers(Merged{}) <= fusion::barriers(Split{});
}
} // namespace mk

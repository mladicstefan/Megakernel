#pragma once
#include <concepts>
#include <cstdint>
#include <string_view>

// The GPUs a build can be compiled for, one hand-written type each, and the rule that finds
// which of them the driver's name for a card is. A GPU type holds the card's facts and its
// prices, each price with its source: how many blocks the megakernel runs on an SM is the
// build's choice (EngineConfig), within the range the megakernel derives (Grid in
// megakernel/phases.hpp). Apart from gpu.hpp so that the configure-time probe (apps/gpu_probe)
// can include it without a BuildGpu. nvcc compiles this header: C++20 only.
namespace mk {
// Where a price comes from, from the strongest to the weakest. Unmeasured: there is no value.
enum class Source : unsigned char { Measured, Specification, Estimated, Unmeasured };
// A price: bytes per second for a rate, seconds for an event.
struct Rate {
    double value;
    Source source;
};
inline constexpr Rate unmeasured{0, Source::Unmeasured};

// What megakernel/cost.hpp prices a step with. No proof and no schedule reads a price, so a
// GPU whose prices are unmeasured builds the same kernel and only has no prediction.
template <class G>
concept CostModel = requires {
    { G::dram_peak } -> std::convertible_to<Rate>; // the DRAM's peak read rate
    { G::dram } -> std::convertible_to<Rate>;      // the rate a kernel that only reads reaches
    { G::barrier } -> std::convertible_to<Rate>;   // one grid barrier
    // What the perf gate allows a step past cost.hpp's prediction: the time the model does not
    // see, calibrated by a measurement.
    { G::gate_residual } -> std::convertible_to<Rate>;
};
// The prices of a GPU nobody has measured: Rtx5070's, and the probe's DetectedGpu's.
struct UnmeasuredPrices {
    static constexpr Rate dram_peak = unmeasured, dram = unmeasured, barrier = unmeasured,
                          gate_residual = unmeasured;
};

// Who a GPU is.
template <class G>
concept GpuIdentity = requires {
    { G::name } -> std::convertible_to<const char*>;
    { G::sms } -> std::convertible_to<unsigned>;       // streaming multiprocessors
    { G::cuda_arch } -> std::convertible_to<unsigned>; // 89 is sm_89
};

// What it holds.
template <class G>
concept GpuCapacity = requires {
    { G::device_memory } -> std::convertible_to<std::uint64_t>; // bytes
    { G::shared_per_sm } -> std::convertible_to<unsigned>;       // bytes
    // What the driver keeps of shared_per_sm for each resident block, in bytes.
    { G::shared_reserved_per_block } -> std::convertible_to<unsigned>;
    // The driver's per-SM limits below follow cuda_arch more than the card.
    // Threads one SM keeps resident: maxThreadsPerMultiProcessor.
    { G::threads_per_sm } -> std::convertible_to<unsigned>;
    // Blocks one SM keeps resident, whatever their size: maxBlocksPerMultiProcessor.
    { G::max_blocks_per_sm } -> std::convertible_to<unsigned>;
    // Shared memory one block may opt in to past 48 KB, in bytes: sharedMemPerBlockOptin.
    { G::max_dynamic_shared_bytes } -> std::convertible_to<unsigned>;
};

template <class G>
concept GpuSpec = GpuIdentity<G> && GpuCapacity<G>;

// Read from cudaGetDeviceProperties on the development machine.
struct Rtx4070TiSuper {
    static constexpr const char*   name                      = "RTX 4070 Ti SUPER";
    static constexpr unsigned      sms                       = 66;
    static constexpr unsigned      cuda_arch                 = 89;
    static constexpr std::uint64_t device_memory             = 16764764160; // totalGlobalMem
    static constexpr unsigned      shared_per_sm             = 102400;
    static constexpr unsigned      shared_reserved_per_block = 1024;
    static constexpr unsigned      threads_per_sm            = 1536;
    static constexpr unsigned      max_blocks_per_sm         = 24;
    static constexpr unsigned      max_dynamic_shared_bytes  = 101376;

    // docs/PLAN.md's nominal rate: 21 Gb/s a pin on a 256-bit bus, by the card's specification.
    // Not read from the driver: cudaDevAttrMemoryClockRate and cudaDevAttrGlobalMemoryBusWidth
    // would give it.
    static constexpr Rate dram_peak{672e9, Source::Specification};
    // The checksum kernel's read rate (ROADMAP.md; 626 GB/s again on 2026-12-01).
    static constexpr Rate dram{623e9, Source::Measured};
    // An upper bound: the launch, the token read-back and all 170 barriers of a Qwen3-0.6B
    // step took 0.14 ms together (ROADMAP.md, measured by switching parts off).
    static constexpr Rate barrier{0.14e-3 / 170, Source::Measured};
    // On 2026-12-01 the gate measured 2.263 ms a step (median of 3, 2.263 to 2.273) where
    // cost.hpp predicts 2.066 ms: 0.197 ms the model does not see, plus the 0.06 ms of noise
    // the gate allowed over its baseline before (2.33 ms against 2.269).
    // shortcut: calibrated with Qwen3-0.6B BF16 alone; calibrate again for another model.
    static constexpr Rate gate_residual{0.26e-3, Source::Measured};
};
static_assert(GpuSpec<Rtx4070TiSuper> && CostModel<Rtx4070TiSuper>);
static_assert(Rtx4070TiSuper::dram.value <= Rtx4070TiSuper::dram_peak.value,
              "a measured read rate above the peak contradicts one of them");

// No such card has been run: everything but the SM count and the architecture is unmeasured.
struct Rtx5070 : UnmeasuredPrices {
    static constexpr const char*   name      = "RTX 5070";
    static constexpr unsigned      sms       = 48;
    static constexpr unsigned      cuda_arch = 120;
    // Unmeasured: the 12 GB of the specification. A real card reports somewhat less.
    static constexpr std::uint64_t device_memory = std::uint64_t{12} << 30;
    // Unmeasured: the CUDA programming guide gives compute capability 12.x 100 KB per SM and
    // 99 KB per block, which leaves 1 KB per block.
    static constexpr unsigned shared_per_sm             = 102400;
    static constexpr unsigned shared_reserved_per_block = 1024;
    // Unmeasured: the CUDA programming guide's limits for compute capability 12.x, 48 warps
    // and 24 blocks per SM.
    static constexpr unsigned threads_per_sm    = 1536;
    static constexpr unsigned max_blocks_per_sm = 24;
    // Unmeasured: the guide's 99 KB per block, as above.
    static constexpr unsigned max_dynamic_shared_bytes = 101376;
};
static_assert(GpuSpec<Rtx5070> && CostModel<Rtx5070>);

// Every type above, for the probe: a GPU type is added here and nowhere else.
#define MK_GPU_CATALOGUE(X) X(Rtx4070TiSuper) X(Rtx5070)

// Whether the driver's name for a card is the catalogue's name for it. The driver prefixes
// the brand ("NVIDIA GeForce RTX 4070 Ti SUPER"), so the catalogue's name must end the
// driver's, after a space. A prefix is not enough: the RTX 4070 Ti is not the SUPER.
constexpr bool same_card(std::string_view driver, std::string_view catalogue) {
    if (catalogue.empty() || !driver.ends_with(catalogue)) {
        return false;
    }
    return driver.size() == catalogue.size() || driver[driver.size() - catalogue.size() - 1] == ' ';
}
} // namespace mk

#include "megakernel/cost.hpp"

#include <cstdint>

#include <gtest/gtest.h>

// The cost model on a made-up step: the traffic derived from its effects, the floor, the
// prediction and its labels, and merge dominance with its precondition. phases_test holds the
// same on Qwen3-0.6B's numbers.
namespace {
using namespace mk::fusion;
using mk::Rate;
using mk::Source;

struct In { // read whole by every block
    static constexpr Scope         scope = Scope::Grid;
    static constexpr std::uint64_t bytes(GridShape) {
        return 100;
    }
};
struct Mid { // read by rows, or whole by every block
    static constexpr Scope         scope = Scope::Grid;
    static constexpr std::uint64_t bytes(GridShape) {
        return 40;
    }
};
struct Out { // never read whole: it needs no bytes
    static constexpr Scope scope = Scope::Grid;
};
struct Cache {
    static constexpr Scope         scope              = Scope::State;
    static constexpr std::uint64_t bytes_per_position = 10;
};
// Matrices as an op names them: rows and the bytes of a row.
struct M1 {
    static constexpr unsigned      rows      = 4;
    static constexpr std::uint64_t row_bytes = 1000;
};
struct M2 {
    static constexpr unsigned      rows      = 2;
    static constexpr std::uint64_t row_bytes = 500;
};

// A matrix product over the whole input, and an attention that reads its rows, the cache, and
// appends to it. They share a partition of Mid, so one phase may hold both.
struct Project {
    using effects = Effects<Rd<In>, Wr<Mid, Rows<8>>>;
    static constexpr std::uint64_t weight_bytes() {
        return matrix_bytes<M1>;
    }
};
struct Attend {
    using effects = Effects<Rd<Mid, Rows<8>>, Rd<Cache>, Up<Cache, Units<2>>, Wr<Out, Rows<8>>>;
    static constexpr std::uint64_t weight_bytes() {
        return matrix_bytes<M2>;
    }
};
// The same reads as Attend but of the whole of Mid: another partition, so another op.
struct AttendAll {
    using effects = Effects<Rd<Mid>, Rd<Cache>, Up<Cache, Units<2>>, Wr<Out, Rows<8>>>;
};

using Merged = Launch<Run<3, Seq<Project, Attend, Barrier>>>;
using Split  = Launch<Run<3, Seq<Project, Barrier, Attend, Barrier>>>;
// Not cuts of Split's work: another partition, an op twice, another count.
using OtherPartition = Launch<Run<3, Seq<Project, AttendAll, Barrier>>>;
using Repeated       = Launch<Run<3, Seq<Project, Project, Attend, Barrier>>>;
using FewerLayers    = Launch<Run<2, Seq<Project, Attend, Barrier>>>;
using NoMatrix       = Launch<Run<1, Seq<AttendAll>>>;
constexpr GridShape kGrid{10, 4};
constexpr std::uint64_t kPos = 5;

static_assert(first_violation<Once<Merged>, In>().kind == Hazard::None);
static_assert(first_violation<Once<Split>, In>().kind == Hazard::None);

// Prices: a peak of 2,000 B/s, a read rate of 1,000 B/s and a barrier of Beta seconds.
template <double Beta, Source Dram = Source::Measured>
struct Priced {
    static constexpr Rate dram_peak{2000, Source::Specification};
    static constexpr Rate dram{1000, Dram};
    static constexpr Rate barrier{Beta, Source::Measured};
    static constexpr Rate gate_residual{0, Source::Measured};
};
// What the probe's DetectedGpu holds, as Rtx5070 does.
struct Detected : mk::UnmeasuredPrices {};
static_assert(mk::CostModel<Priced<1.0>> && mk::CostModel<Detected>);

TEST(Traffic, ComesFromTheEffectsAndTheMatrices) {
    const Traffic t = traffic(Merged{}, kGrid, kPos);
    EXPECT_EQ(t.weights, 3u * (4 * 1000 + 2 * 500)); // each matrix once a repetition
    EXPECT_EQ(t.state, 3u * kPos * 10);               // Cache read and updated: read once
    EXPECT_EQ(t.rereads, 3u * 10 * 100);              // In by each of 10 blocks; Mid by rows
    EXPECT_EQ(t.compulsory(), t.weights + t.state);
    // Before any position, nothing of the cache is read.
    EXPECT_EQ(traffic(Merged{}, kGrid, 0).state, 0u);
    // An op that names no matrix streams none; one that reads Mid whole reads it on each block.
    EXPECT_EQ(traffic(NoMatrix{}, kGrid, 0).weights, 0u);
    EXPECT_EQ(traffic(NoMatrix{}, kGrid, 0).rereads, 10u * 40);
}

TEST(Cost, TheFloorIsTheCompulsoryBytesAtThePeakForAnyCut) {
    const mk::Time merged = mk::lower_bound<Priced<1.0>>(Merged{}, kGrid, kPos);
    EXPECT_DOUBLE_EQ(merged.seconds, (15000.0 + 150) / 2000);
    EXPECT_EQ(merged.basis, Source::Specification);
    // The cut moves no compulsory byte and the floor counts no barrier.
    EXPECT_DOUBLE_EQ(mk::lower_bound<Priced<1.0>>(Split{}, kGrid, kPos).seconds, merged.seconds);
    EXPECT_LE(merged.seconds, mk::predict<Priced<0.0>>(Merged{}, kGrid, kPos).seconds);
}

TEST(Cost, ThePredictionIsBytesAtTheRateAndBarriersAtTheirPrice) {
    const mk::Time t = mk::predict<Priced<0.5>>(Merged{}, kGrid, kPos);
    EXPECT_DOUBLE_EQ(t.seconds, (15000.0 + 150) / 1000 + 3 * 0.5);
    EXPECT_EQ(t.basis, Source::Measured);
    EXPECT_FALSE(t.rests_on_estimate());
    EXPECT_DOUBLE_EQ(mk::predict<Priced<0.5>>(Split{}, kGrid, kPos).seconds,
                     (15000.0 + 150) / 1000 + 6 * 0.5);
}

TEST(Cost, AnEstimatedPriceMarksThePrediction) {
    const mk::Time t = mk::predict<Priced<0.5, Source::Estimated>>(Merged{}, kGrid, kPos);
    EXPECT_TRUE(t.known());
    EXPECT_TRUE(t.rests_on_estimate());
}

TEST(Cost, AnUnmeasuredGpuBuildsAndHasNoPrediction) {
    // Compiled at all: an unmeasured price stops no build.
    constexpr mk::Time t = mk::predict<Detected>(Merged{}, kGrid, kPos);
    constexpr mk::Time b = mk::lower_bound<Detected>(Merged{}, kGrid, kPos);
    EXPECT_FALSE(t.known());
    EXPECT_FALSE(b.known());
    EXPECT_EQ(t.basis, Source::Unmeasured);
    EXPECT_FALSE(mk::predict<mk::Rtx5070>(Merged{}, kGrid, kPos).known());
}

// Whether no_slower may compare two launches: only two cuts of one work.
template <class A, class B>
concept Comparable = requires { mk::no_slower<A, B>(GridShape{}, 0); };

TEST(Dominance, AMergeOfTwoPhasesIsNoSlowerAtAnyBarrierPrice) {
    EXPECT_TRUE((mk::no_slower<Merged, Split>(kGrid, kPos)));
    EXPECT_FALSE((mk::no_slower<Split, Merged>(kGrid, kPos)));
    // The claim, at a free barrier, a cheap one and a dear one.
    EXPECT_DOUBLE_EQ(mk::predict<Priced<0.0>>(Merged{}, kGrid, kPos).seconds,
                     mk::predict<Priced<0.0>>(Split{}, kGrid, kPos).seconds);
    EXPECT_LT(mk::predict<Priced<1e-9>>(Merged{}, kGrid, kPos).seconds,
              mk::predict<Priced<1e-9>>(Split{}, kGrid, kPos).seconds);
    EXPECT_LT(mk::predict<Priced<1e9>>(Merged{}, kGrid, kPos).seconds,
              mk::predict<Priced<1e9>>(Split{}, kGrid, kPos).seconds);
}

TEST(Dominance, AMergeThatChangesAPartitionOrRepeatsAnOpIsNotCompared) {
    static_assert(Comparable<Merged, Split>);
    static_assert(!Comparable<OtherPartition, Split>);
    static_assert(!Comparable<Repeated, Split>);
    static_assert(!Comparable<FewerLayers, Split>);
}
} // namespace

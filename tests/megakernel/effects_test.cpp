#include "megakernel/effects.hpp"

#include <cstdint>
#include <tuple>

// The proofs of effects.hpp, fed schedules that hold and schedules that break them. Each fact
// is a static_assert: a proof that stops seeing a hazard fails the build of host_test.
namespace {
using namespace mk::fusion;

struct G1 {
    static constexpr Scope scope = Scope::Grid;
};
struct G2 {
    static constexpr Scope scope = Scope::Grid;
};
struct St {
    static constexpr Scope         scope              = Scope::State;
    static constexpr std::uint64_t bytes_per_position = 6;
};
struct Sh {
    static constexpr Scope         scope = Scope::Block;
    static constexpr std::uint64_t bytes(GridShape g) {
        return 4 * std::uint64_t{g.warps_per_block};
    }
};
// A type another one's id is forced onto, below: what a hash collision looks like.
struct Twin {
    static constexpr Scope scope = Scope::Grid;
};
} // namespace

template <>
inline constexpr std::uint64_t mk::fusion::id_of<Twin> = mk::fusion::id_of<G1>;

namespace {
// pair_hazard's truth table: the earlier access first.
constexpr Access w_rows = Wr<G1, Rows<8>>::value;
constexpr Access r_rows = Rd<G1, Rows<8>>::value;
constexpr Access r_all  = Rd<G1>::value;
static_assert(pair_hazard(w_rows, r_rows) == Hazard::None); // one owner per row
static_assert(pair_hazard(w_rows, r_all) == Hazard::Flow);
static_assert(pair_hazard(r_all, w_rows) == Hazard::Anti);
static_assert(pair_hazard(w_rows, Wr<G1, Units<8>>::value) == Hazard::Output);
static_assert(pair_hazard(w_rows, Rd<G1, Rows<4>>::value) == Hazard::Flow); // other heights, other owners
// Equal partitions of All are not one owner: every block writes, every block reads.
static_assert(pair_hazard(Wr<G1, All>::value, r_all) == Hazard::Flow);
static_assert(pair_hazard(Wr<G1, PerBlock>::value, Rd<G1, PerBlock>::value) == Hazard::None);
static_assert(pair_hazard(w_rows, Rd<G2>::value) == Hazard::None); // two buffers
static_assert(pair_hazard(Wr<Sh, PerBlock>::value, Rd<Sh>::value) == Hazard::None); // a block's own
static_assert(pair_hazard(r_all, r_all) == Hazard::None);
static_assert(pair_hazard(Up<St, Units<8>>::value, Up<St, Units<8>>::value) == Hazard::None);

// Ops: a matrix product writes rows; a reader of the whole vector; a reader of its own rows.
struct WriteRows {
    using effects = Effects<Wr<G1, Rows<8>>>;
};
struct ReadAll {
    using effects = Effects<Rd<G1>, Wr<G2, Rows<8>>>;
};
struct ReadRows {
    using effects = Effects<Rd<G1, Rows<8>>, Wr<G2, Rows<8>>>;
};
constexpr bool same(Violation v, Violation w) {
    return v.kind == w.kind && v.a == w.a && v.b == w.b && v.access == w.access;
}

// The cut as written: a phase starts at the first op and after every Barrier.
using Written = Seq<Barrier, WriteRows, Barrier, ReadAll, ReadRows, Barrier>;
static_assert(Flat<Written>::values.written == Cut<3>{{true, true, false}});
static_assert(phases(Flat<Written>::values.written) == 2);

// Flow: a phase that reads all of what its first op writes by rows.
using Flow = Seq<WriteRows, ReadAll>;
static_assert(same(check_phases<Flow>(Flat<Flow>::values.written), {Hazard::Flow, 0, 1, 0}));
static_assert(same(check_phases<Flow>(Cut<2>{{true, true}}), {}));
static_assert(greedy_cut<Flow>() == Cut<2>{{true, true}});
static_assert(min_phases<Flow>() == 2);
static_assert(Valid<Seq<WriteRows, Barrier, ReadAll>>::ok);

// Ops that keep each row on its owner share a phase; the generator cuts only before the reader
// of the whole vector, and no cut has fewer phases.
using Fusable = Seq<WriteRows, ReadRows, ReadAll>;
static_assert(same(check_phases<Fusable>(Cut<3>{{true, false, false}}), {Hazard::Flow, 0, 2, 0}));
static_assert(greedy_cut<Fusable>() == Cut<3>{{true, false, true}});
static_assert(same(check_phases<Fusable>(greedy_cut<Fusable>()), {}));
static_assert(min_phases<Fusable>() == 2);

// Anti: a snapshot of a State buffer shares a phase with its update in place, so the owners
// overwrite what other blocks still copy.
struct Snapshot {
    using effects = Effects<Rd<St>, Wr<G2, Units<8>>>;
};
struct Advance {
    using effects = Effects<Up<St, Units<8>>>;
};
using Anti = Seq<Snapshot, Advance>;
static_assert(same(check_phases<Anti>(Flat<Anti>::values.written), {Hazard::Anti, 0, 1, 0}));
static_assert(greedy_cut<Anti>() == Cut<2>{{true, true}});

// Output: two ops write one buffer with different owners.
struct WriteUnits {
    using effects = Effects<Wr<G1, Units<8>>>;
};
using Output = Seq<WriteRows, WriteUnits>;
static_assert(same(check_phases<Output>(Flat<Output>::values.written), {Hazard::Output, 0, 1, 0}));

// A write with All: every block writes every element, a race even alone in its phase. Shared
// memory is each block's own, so there it is no race.
struct WriteAll {
    using effects = Effects<Rd<G2>, Wr<G1, All>>;
};
static_assert(same(check_phases<Seq<WriteAll>>(Cut<1>{{true}}), {Hazard::WriteAll, 0, 0, 1}));
struct FillShared {
    using effects = Effects<Wr<Sh, All>>;
};
static_assert(same(check_phases<Seq<FillShared>>(Cut<1>{{true}}), {}));

// Read before write: a buffer read before any op writes it, unless it enters the schedule
// written. A State buffer holds the last step's value.
static_assert(same(well_ordered<Seq<ReadAll>>(), {Hazard::Unread, 0, 0, 0}));
static_assert(same(well_ordered<Seq<ReadAll>, G1>(), {}));
static_assert(same(well_ordered<Seq<ReadAll, Barrier, WriteRows>>(), {Hazard::Unread, 0, 0, 0}));
static_assert(same(well_ordered<Seq<WriteRows, Barrier, WriteAll>>(), {Hazard::Unread, 1, 1, 0}));
static_assert(same(well_ordered<Seq<Snapshot>>(), {}));
static_assert(same(well_ordered<Seq<WriteRows, Barrier, ReadAll>>(), {}));

// Identity: different types, different ids; a forced collision is found and named.
static_assert(!first_collision(std::tuple<G1, G2, St, Sh>{}).found);
static_assert(first_collision(std::tuple<G1, G2, Twin>{}).found);
static_assert(first_collision(std::tuple<G1, G2, Twin>{}).i == 0);
static_assert(first_collision(std::tuple<G1, G2, Twin>{}).j == 2);
// A schedule's buffers, each once, in first-seen order.
static_assert(std::is_same_v<BuffersOf<Seq<ReadAll, Barrier, WriteRows>>, std::tuple<G1, G2>>);
static_assert(std::is_same_v<BuffersOf<Seq<WriteRows, Barrier, Snapshot>>, std::tuple<G1, St, G2>>);
static_assert(DistinctIds<Seq<WriteRows, ReadAll, Snapshot>>::ok);

// A Block buffer must state its bytes for a grid, a State buffer its bytes per position or its
// bytes whatever the positions (Rec, a recurrent state).
struct Unsized {
    static constexpr Scope scope = Scope::Block;
};
struct Unbounded {
    static constexpr Scope scope = Scope::State;
};
struct Rec {
    static constexpr Scope         scope = Scope::State;
    static constexpr std::uint64_t bytes = 1000;
};
static_assert(Buffer<G1> && Buffer<Sh> && Buffer<St> && Buffer<Rec>);
static_assert(!Buffer<Unsized> && !Buffer<Unbounded>);
static_assert(position_bytes_of<St>() == 6 && fixed_bytes_of<St>() == 0);
static_assert(position_bytes_of<Rec>() == 0 && fixed_bytes_of<Rec>() == 1000);
static_assert(fixed_bytes_of<Sh>() == 0 && position_bytes_of<G1>() == 0);

// What a launch holds, derived: a prologue once and a layer three times, both of which fill the
// shared buffer Sh, and the layer updates the State buffer St.
struct Sh2 {
    static constexpr Scope         scope = Scope::Block;
    static constexpr std::uint64_t bytes(GridShape g) {
        return std::uint64_t{g.blocks};
    }
};
struct Fill {
    using effects = Effects<Wr<G1, One>, Wr<Sh, PerBlock>>;
};
struct Update {
    using effects = Effects<Rd<G1>, Wr<Sh, PerBlock>, Wr<Sh2, PerBlock>, Up<St, Units<8>>>;
};
using Prologue = Seq<Fill, Barrier>;
using Layer    = Seq<Update, Barrier, Snapshot, Barrier>; // Snapshot reads St again: one buffer
using L        = Launch<Run<1, Prologue>, Run<3, Layer>>;
static_assert(barriers(L{}) == 1 + 3 * 2);
static_assert(barriers(Launch<>{}) == 0);
// Sh once though two runs fill it, Sh2 once though the layer repeats, for any grid.
static_assert(shared_bytes(L{}, {132, 8}) == 4 * 8 + 132);
static_assert(shared_bytes(L{}, {66, 16}) == 4 * 16 + 66);
static_assert(shared_bytes(Launch<Run<1, Seq<WriteRows>>>{}, {132, 8}) == 0);
// In one array of dynamic shared memory, in first-seen order: Sh, then Sh2, which ends where
// shared_bytes does.
static_assert(shared_offset<Sh>(L{}, {132, 8}) == 0);
static_assert(shared_offset<Sh2>(L{}, {132, 8}) == 4 * 8);
static_assert(shared_offset<Sh2>(L{}, {132, 8}) + Sh2::bytes({132, 8}) ==
              shared_bytes(L{}, {132, 8}));
// St once per repetition of the run that names it.
static_assert(state_bytes_per_position(L{}) == 3 * 6);
static_assert(state_bytes_per_position(Launch<Run<1, Prologue>>{}) == 0);
// Each run once, in order: the schedule Valid checks.
static_assert(
    std::is_same_v<Once<L>, std::tuple<Fill, Barrier, Update, Barrier, Snapshot, Barrier>>);
static_assert(Valid<Once<L>>::ok);
// A schedule that two runs repeat, as a kind of layer two runs have, is in it once.
// Every repetition still counts: its barriers, and the State buffers of each layer it runs.
using Other = Seq<ReadRows, Barrier>;
using Again = Launch<Run<1, Prologue>, Run<3, Layer>, Run<2, Other>, Run<4, Layer>>;
static_assert(std::is_same_v<Once<Again>, std::tuple<Fill, Barrier, Update, Barrier, Snapshot,
                                                     Barrier, ReadRows, Barrier>>);
static_assert(barriers(Again{}) == 1 + 3 * 2 + 2 + 4 * 2);
static_assert(state_bytes_per_position(Again{}) == 7 * 6);
static_assert(state_bytes_fixed(Again{}) == 0);
// A second kind of layer that keeps a recurrent state of its own: Rec once per repetition of its
// run, St only in Layer's runs. Whether a schedule touches a buffer is whether its kind
// declares it.
struct Recur {
    using effects = Effects<Rd<G1, Rows<8>>, Up<Rec, Rows<8>>, Wr<G2, Rows<8>>>;
};
using Recurrent = Seq<Recur, Barrier>;
using TwoStates = Launch<Run<1, Prologue>, Run<3, Layer>, Run<5, Recurrent>, Run<4, Layer>>;
static_assert(state_bytes_per_position(TwoStates{}) == 7 * 6);
static_assert(state_bytes_fixed(TwoStates{}) == 5 * 1000);
static_assert(touches<St, Layer> && !touches<St, Recurrent>);
static_assert(touches<Rec, Recurrent> && !touches<Rec, Layer>);
// A step reads a recurrent state whole, at any position, and a KV cache to the position.
using Reads = Launch<Run<5, Recurrent>, Run<2, Seq<Advance, Barrier>>>;
static_assert(traffic(Reads{}, {132, 8}, 10).state == 5 * 1000 + 2 * 10 * 6);
static_assert(traffic(Reads{}, {132, 8}, 0).state == 5 * 1000);

// The threads of a block: the one count every op that states one states. Ops that state none,
// or any_threads, run on any.
struct Split256 {
    using effects                     = Effects<Wr<G1, Rows<8>>>;
    static constexpr unsigned threads = 256;
};
struct Also256 {
    using effects                     = Effects<Rd<G1, Rows<8>>>;
    static constexpr unsigned threads = 256;
};
struct Split512 {
    using effects                     = Effects<Rd<G1, Rows<8>>>;
    static constexpr unsigned threads = 512;
};
struct AnyCount {
    using effects                     = Effects<Rd<G1, Rows<8>>>;
    static constexpr unsigned threads = any_threads;
};
static_assert(threads_of<Split256>() == 256 && threads_of<ReadRows>() == any_threads &&
              threads_of<AnyCount>() == any_threads);
constexpr bool same(BlockSize s, BlockSize t) {
    return s.count == t.count && s.a == t.a && s.b == t.b && s.conflict == t.conflict;
}
// Two ops that agree, around ops that take any count.
static_assert(same(block_size(std::tuple<ReadRows, Split256, AnyCount, Also256>{}),
                   {256, 1, 1, false}));
static_assert(BlockThreads<Seq<ReadRows, Split256, Barrier, AnyCount, Also256>>::value == 256);
// One op that states a count sets it.
static_assert(BlockThreads<Seq<AnyCount, Barrier, Split512>>::value == 512);
// Two that disagree: the first that states one and the first that states another, as
// ThreadsAgree names them (tests/megakernel/neg/threads.cpp).
static_assert(same(block_size(std::tuple<AnyCount, Split256, Also256, Split512, Split256>{}),
                   {256, 1, 3, true}));
// None states a count: no block size, which BlockThreads refuses.
static_assert(same(block_size(std::tuple<ReadRows, AnyCount>{}), {}));
static_assert(same(block_size(std::tuple<>{}), {}));
} // namespace

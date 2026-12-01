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
    static constexpr Scope scope = Scope::State;
};
struct Sh {
    static constexpr Scope scope = Scope::Block;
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
} // namespace

#pragma once
#include <concepts>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

// What an op touches, as types (its effects), the proofs that a cut of an op list into phases
// is valid, and what a launch holds, derived from the same types: its barriers, a block's
// threads, its shared memory, its state, what it reads. A phase is what every block runs
// between two grid barriers. The generator that proposes a cut is not trusted: the checker
// re-proves any cut, written or generated (docs/FUSION.md, section 2, states the theorem).
// Each proof is a constexpr function that returns a value a host test can inspect; Valid,
// DistinctIds and BlockThreads assert them with one message per violated fact. nvcc compiles
// this header: C++20 only. No device code calls a proof yet, so none is MK_HOST_DEVICE.
namespace mk::fusion {
// Where a buffer lives. Grid: device memory every block sees, written and read within a step.
// State: device memory that outlives the step (a KV cache, a recurrent state), one slot for
// each layer whose kind declares it. Block: shared memory, one copy per block, so blocks never
// race on it.
enum class Scope : unsigned char { Grid, State, Block };

// The numbers of a grid that a buffer's size may depend on. Any grid, not only the build's,
// so a caller can size shared memory for another blocks_per_sm.
struct GridShape {
    unsigned blocks;
    unsigned warps_per_block;
};

// A buffer is a type with a scope. The type is its identity. A Block buffer states its bytes
// for a grid; a State buffer its bytes per position (a KV cache) or its bytes, whatever the
// positions (a recurrent state), for one slot: what a launch holds is their sum.
template <class B>
concept Buffer = requires {
    { B::scope } -> std::convertible_to<Scope>;
} && (B::scope != Scope::Block || requires(GridShape g) {
    { B::bytes(g) } -> std::convertible_to<std::uint64_t>;
}) && (B::scope != Scope::State || requires {
    { B::bytes_per_position } -> std::convertible_to<std::uint64_t>;
} || requires {
    { B::bytes } -> std::convertible_to<std::uint64_t>;
});

// How an op's work splits a buffer among the grid: who owns which element. All: every block
// touches every element. Rows: rows_of over the grid's warps, of n rows. Units: unit u (a
// head) belongs to block u, of n units. PerBlock: block b owns slot b. One: block 0 owns
// everything. Two accesses have the same owners exactly when their Parts are equal and not All.
enum class Over : unsigned char { All, Rows, Units, PerBlock, One };
struct Part {
    Over          over;
    std::uint64_t n;
    constexpr bool operator==(const Part&) const = default;
};
struct All {
    static constexpr Part part{Over::All, 0};
};
template <std::uint64_t N>
struct Rows {
    static constexpr Part part{Over::Rows, N};
};
template <std::uint64_t N>
struct Units {
    static constexpr Part part{Over::Units, N};
};
struct PerBlock {
    static constexpr Part part{Over::PerBlock, 0};
};
struct One {
    static constexpr Part part{Over::One, 0};
};
template <class P>
concept Partition = requires {
    { P::part } -> std::convertible_to<Part>;
};

// Read: the op reads the elements it owns. Write: it writes them. Update: it reads, then
// writes the same elements in place.
enum class Mode : unsigned char { Read, Write, Update };
constexpr bool writes(Mode m) {
    return m != Mode::Read;
}
constexpr bool reads(Mode m) {
    return m != Mode::Write;
}

// A type's identity as a value: FNV-1a of the compiler's spelling of this function, which
// names T. Not the address of a variable per type: g++ -fsanitize=undefined refuses to compare
// two variables' addresses in a constant expression. DistinctIds proves no two types collide.
template <class T>
constexpr std::uint64_t type_id() {
    std::uint64_t h = 14695981039346656037ULL;
    for (const char* p = __PRETTY_FUNCTION__; *p != 0; ++p) {
        h = (h ^ static_cast<unsigned char>(*p)) * 1099511628211ULL;
    }
    return h;
}
template <class T>
inline constexpr std::uint64_t id_of = type_id<T>();

// One access, as a value the proofs compare.
struct Access {
    std::uint64_t id;
    Scope         scope;
    Mode          mode;
    Part          part;
};
template <Buffer B, Partition P, Mode M>
struct Acc {
    using buffer                  = B;
    static constexpr Access value = {id_of<B>, B::scope, M, P::part};
};
template <Buffer B, Partition P = All>
using Rd = Acc<B, P, Mode::Read>;
template <Buffer B, Partition P>
using Wr = Acc<B, P, Mode::Write>;
template <Buffer B, Partition P>
using Up = Acc<B, P, Mode::Update>;

// An op's effects: every access it makes, as one list.
template <class... As>
struct Effects {
    static constexpr unsigned count = sizeof...(As);
    static constexpr Access   list[count == 0 ? 1 : count] = {As::value...};
};
template <class O>
concept Op = requires {
    { O::effects::count } -> std::convertible_to<unsigned>;
    { O::effects::list[0] } -> std::convertible_to<Access>;
};

// What an op needs of a block: an op whose work splits by thread states
// `static constexpr unsigned threads`, the count it needs exactly, or any_threads; one that
// states nothing runs on any count.
inline constexpr unsigned any_threads = 0;
template <class O>
constexpr unsigned threads_of() {
    if constexpr (requires { O::threads; }) {
        return O::threads;
    } else {
        return any_threads;
    }
}

// A schedule is a list of ops in program order, as Seq or any other list template. A phase
// starts at the first op and after every Barrier.
template <class... Items>
struct Seq {};
struct Barrier {
    using effects = Effects<>;
};

// Why a schedule is not valid. The first four are what pair_hazard finds between an access x of
// an earlier op and an access y of a later op of one phase.
enum class Hazard : unsigned char {
    None,
    Flow,     // x writes what y reads, on another block
    Anti,     // x reads what y writes, on another block
    Output,   // x and y write one buffer with different owners
    WriteAll, // an op writes a device buffer from every block
    Unread,   // an op reads a buffer nothing earlier wrote
};
// None for two buffers, a block's own shared memory, two reads, or one owner per element.
constexpr Hazard pair_hazard(const Access& x, const Access& y) {
    if (x.id != y.id || x.scope == Scope::Block || (!writes(x.mode) && !writes(y.mode)) ||
        (x.part == y.part && x.part.over != Over::All)) {
        return Hazard::None;
    }
    if (writes(x.mode) && reads(y.mode)) {
        return Hazard::Flow;
    }
    if (reads(x.mode) && writes(y.mode)) {
        return Hazard::Anti;
    }
    return Hazard::Output;
}

// What a proof found: the hazard, ops a and b of the schedule (a before b; equal for a fault
// of one op), and the index of b's access that has it.
struct Violation {
    Hazard   kind = Hazard::None;
    unsigned a = 0, b = 0, access = 0;
};

// Where a schedule of N ops is cut into phases: starts[i] when op i begins one.
template <unsigned N>
struct Cut {
    bool starts[N == 0 ? 1 : N] = {};
    constexpr bool operator==(const Cut&) const = default;
};
template <unsigned N>
constexpr unsigned phases(const Cut<N>& cut) {
    unsigned p = 0;
    for (unsigned i = 0; i < N; ++i) {
        p += cut.starts[i] ? 1 : 0;
    }
    return p;
}

// A schedule as values: its ops' accesses in one array, and its cut as written.
template <class S>
struct Flat;
template <template <class...> class L, class... Items>
    requires(Op<Items> && ...)
struct Flat<L<Items...>> {
    template <class I>
    static constexpr bool is_barrier = std::is_same_v<I, Barrier>;
    static constexpr unsigned n        = (0U + ... + (is_barrier<Items> ? 0U : 1U));
    static constexpr unsigned barriers = sizeof...(Items) - n;
    static constexpr unsigned accesses = (0U + ... + Items::effects::count);
    // The ops alone, in order, so a diagnostic can name op i.
    using ops = decltype(std::tuple_cat(
        std::declval<std::conditional_t<is_barrier<Items>, std::tuple<>, std::tuple<Items>>>()...));
    struct Values {
        Access   acc[accesses + 1] = {};
        unsigned first[n + 1]      = {}; // op i's accesses are acc[first[i]] to acc[first[i + 1] - 1]
        Cut<n>   written           = {};
    };
    static constexpr Values values = [] {
        Values   v{};
        unsigned op = 0, a = 0;
        bool     starts = true;
        auto     add    = [&](bool barrier, unsigned count, const Access* list) {
            if (barrier) {
                starts = true;
                return;
            }
            v.written.starts[op] = starts;
            starts               = false;
            v.first[op++]        = a;
            for (unsigned k = 0; k < count; ++k) {
                v.acc[a++] = list[k];
            }
        };
        (add(is_barrier<Items>, Items::effects::count, Items::effects::list), ...);
        v.first[op] = a;
        return v;
    }();
};
template <class S>
inline constexpr unsigned ops_of = Flat<S>::n;

// The first hazard between op a and a later op b of a schedule, if any.
template <class S>
constexpr Violation ops_conflict(unsigned a, unsigned b) {
    const auto& v = Flat<S>::values;
    for (unsigned j = v.first[b]; j < v.first[b + 1]; ++j) {
        for (unsigned i = v.first[a]; i < v.first[a + 1]; ++i) {
            if (const Hazard h = pair_hazard(v.acc[i], v.acc[j]); h != Hazard::None) {
                return {h, a, b, j - v.first[b]};
            }
        }
    }
    return {};
}

// The generator: it starts a phase only at an op that conflicts with one already in the
// phase. A hazard is a relation between two ops, so this gives the fewest phases for the order.
template <class S>
constexpr Cut<ops_of<S>> greedy_cut() {
    Cut<ops_of<S>> cut{};
    unsigned       start = 0;
    for (unsigned b = 0; b < ops_of<S>; ++b) {
        for (unsigned a = start; a < b; ++a) {
            if (ops_conflict<S>(a, b).kind != Hazard::None) {
                cut.starts[b] = true;
                start         = b;
                break;
            }
        }
    }
    cut.starts[0] = true;
    return cut;
}

// The checker, H1 to H4: no two ops of a phase have a flow, anti or output hazard, and no op
// writes a device buffer from every block.
template <class S>
constexpr Violation check_phases(const Cut<ops_of<S>>& cut) {
    const auto& v     = Flat<S>::values;
    unsigned    start = 0;
    for (unsigned b = 0; b < ops_of<S>; ++b) {
        if (cut.starts[b]) {
            start = b;
        }
        for (unsigned j = v.first[b]; j < v.first[b + 1]; ++j) {
            const Access& y = v.acc[j];
            if (writes(y.mode) && y.scope != Scope::Block && y.part.over == Over::All) {
                return {Hazard::WriteAll, b, b, j - v.first[b]};
            }
        }
        for (unsigned a = start; a < b; ++a) {
            if (const Violation c = ops_conflict<S>(a, b); c.kind != Hazard::None) {
                return c;
            }
        }
    }
    return {};
}

// The fewest phases any valid cut of the same op order has, by dynamic programming over every
// cut: the generator's result must equal it.
template <class S>
constexpr unsigned min_phases() {
    constexpr unsigned n = ops_of<S>;
    unsigned           best[n + 1] = {};
    for (unsigned i = 1; i <= n; ++i) {
        best[i] = ~0U;
        for (unsigned j = 0; j < i; ++j) { // the last phase is ops j to i - 1
            bool ok = true;
            for (unsigned b = j; b < i && ok; ++b) {
                for (unsigned a = j; a < b && ok; ++a) {
                    ok = ops_conflict<S>(a, b).kind == Hazard::None;
                }
            }
            if (ok && best[j] + 1 < best[i]) {
                best[i] = best[j] + 1;
            }
        }
    }
    return best[n];
}

// H5, well ordered: every Grid or Block buffer an op reads was written by an earlier op or is
// one of Given, which enter the schedule written. A State buffer holds the last step's value.
template <class S, Buffer... Given>
constexpr Violation well_ordered() {
    const auto&   v = Flat<S>::values;
    std::uint64_t written[sizeof...(Given) + Flat<S>::accesses + 1] = {id_of<Given>...};
    unsigned      count = sizeof...(Given);
    for (unsigned o = 0; o < ops_of<S>; ++o) {
        for (unsigned j = v.first[o]; j < v.first[o + 1]; ++j) {
            const Access& x    = v.acc[j];
            bool          seen = x.scope == Scope::State;
            for (unsigned k = 0; k < count; ++k) {
                seen = seen || written[k] == x.id;
            }
            if (reads(x.mode) && !seen) {
                return {Hazard::Unread, o, o, j - v.first[o]};
            }
        }
        for (unsigned j = v.first[o]; j < v.first[o + 1]; ++j) {
            if (writes(v.acc[j].mode)) {
                written[count++] = v.acc[j].id;
            }
        }
    }
    return {};
}

// One assertion per violated fact, instantiated with the schedule, the two ops and the buffer,
// so the compiler's "In instantiation of" line names them.
template <class S, Hazard K, class OpA, class OpB, class Buf>
struct Proof {
    static_assert(K != Hazard::Flow,
                  "invalid fusion (flow): in one phase, op OpB reads buffer Buf that op OpA "
                  "writes on other blocks; their partitions differ, so a grid barrier must "
                  "separate them");
    static_assert(K != Hazard::Anti,
                  "invalid fusion (anti): in one phase, op OpB overwrites buffer Buf that op OpA "
                  "still reads on other blocks; separate them by a barrier or give OpB a second "
                  "buffer");
    static_assert(K != Hazard::Output,
                  "invalid fusion (output): in one phase, ops OpA and OpB both write buffer Buf "
                  "with different owners");
    static_assert(K != Hazard::WriteAll,
                  "invalid op: every block writes all of device buffer Buf (partition All)");
    static_assert(K != Hazard::Unread,
                  "ill-ordered schedule: op OpB reads buffer Buf, which no earlier op writes and "
                  "which does not enter the schedule written");
    static constexpr bool ok = K == Hazard::None;
};
template <class E, unsigned J>
struct BufferAt {
    using type = void;
};
template <class... As, unsigned J>
    requires(J < sizeof...(As))
struct BufferAt<Effects<As...>, J> {
    using type = typename std::tuple_element_t<J, std::tuple<As...>>::buffer;
};

// The first fact of H1 to H5 that schedule S, cut as written, violates with the buffers Given
// on entry, if any.
template <class S, Buffer... Given>
constexpr Violation first_violation() {
    const Violation hazard = check_phases<S>(Flat<S>::values.written);
    return hazard.kind != Hazard::None ? hazard : well_ordered<S, Given...>();
}

// The schedule S, cut as written, holds H1 to H5 with the buffers Given on entry.
template <class S, Buffer... Given>
struct Valid {
    static constexpr Violation v = first_violation<S, Given...>();
    template <unsigned I>
    using op = std::tuple_element_t<I, typename Flat<S>::ops>;
    static constexpr bool ok = Proof<S, v.kind, op<v.a>, op<v.b>,
                                     typename BufferAt<typename op<v.b>::effects, v.access>::type>::ok;
};

// The threads of a block that runs a schedule: count, which ops a and b state (any_threads
// when none does); in conflict, a states count and b, the first op after it, another.
struct BlockSize {
    unsigned count = any_threads;
    unsigned a = 0, b = 0;
    bool     conflict = false;
};
template <class... Os>
constexpr BlockSize block_size(std::tuple<Os...>) {
    const unsigned need[] = {threads_of<Os>()..., any_threads};
    BlockSize      s{};
    for (unsigned i = 0; i < sizeof...(Os); ++i) {
        if (need[i] == any_threads) {
            continue;
        }
        if (s.count == any_threads) {
            s = {need[i], i, i, false};
        } else if (need[i] != s.count) {
            s.b        = i;
            s.conflict = true;
            return s;
        }
    }
    return s;
}
template <class OpA, class OpB, bool Conflict>
struct ThreadsAgree {
    static_assert(!Conflict, "ops OpA and OpB each need a block of another number of threads, and "
                             "one launch has one block size: change how one of them splits its "
                             "work among a block's threads");
    static constexpr bool ok = true;
};
// The one number of threads every op of schedule S accepts.
template <class S>
struct BlockThreads {
    using ops                    = typename Flat<S>::ops;
    static constexpr BlockSize s = block_size(ops{});
    static_assert(s.count != any_threads,
                  "no op of the schedule states the threads it needs, so nothing sets a block's");
    template <unsigned I>
    using op                       = std::tuple_element_t<I, ops>;
    static constexpr unsigned value = ThreadsAgree<op<s.a>, op<s.b>, s.conflict>::ok ? s.count : 0;
};

// H0, identity: the proofs compare buffers by id_of, a hash, so no two buffer types of a
// schedule may share one. The buffers of S, each once, in first-seen order:
template <class Seen, class B>
struct Append;
template <class... Us, class B>
struct Append<std::tuple<Us...>, B> {
    using type =
        std::conditional_t<(std::is_same_v<B, Us> || ...), std::tuple<Us...>, std::tuple<Us..., B>>;
};
template <class Seen, class B>
using AppendT = typename Append<Seen, B>::type;
template <class Seen, class... Bs>
struct Unique {
    using type = Seen;
};
template <class Seen, class B, class... Bs>
struct Unique<Seen, B, Bs...> {
    using type = typename Unique<AppendT<Seen, B>, Bs...>::type;
};
// Eight at a time, so the recursion is an eighth as deep: nvcc's front end refuses a chain of
// instantiations as long as the buffers of a step of six kinds of layer (about 350).
template <class Seen, class B0, class B1, class B2, class B3, class B4, class B5, class B6,
          class B7, class... Bs>
struct Unique<Seen, B0, B1, B2, B3, B4, B5, B6, B7, Bs...> {
    using type = typename Unique<
        AppendT<AppendT<AppendT<AppendT<AppendT<AppendT<AppendT<AppendT<Seen, B0>, B1>, B2>, B3>, B4>,
                                        B5>,
                                B6>,
                        B7>,
        Bs...>::type;
};
template <class E>
struct BuffersOfOp;
template <class... As>
struct BuffersOfOp<Effects<As...>> {
    using type = std::tuple<typename As::buffer...>;
};
template <class Bs>
struct UniqueOf;
template <class... Bs>
struct UniqueOf<std::tuple<Bs...>> {
    using type = typename Unique<std::tuple<>, Bs...>::type;
};
template <class S>
struct BuffersOfT;
template <template <class...> class L, class... Items>
struct BuffersOfT<L<Items...>> {
    using type = typename UniqueOf<decltype(std::tuple_cat(
        std::declval<typename BuffersOfOp<typename Items::effects>::type>()...))>::type;
};
template <class S>
using BuffersOf = typename BuffersOfT<S>::type;

// The first two types of a tuple of different types that share an id, if any.
struct Collision {
    unsigned i = 0, j = 0;
    bool     found = false;
};
template <class... Ts>
constexpr Collision first_collision(std::tuple<Ts...>) {
    const std::uint64_t ids[sizeof...(Ts) + 1] = {id_of<Ts>...};
    for (unsigned i = 0; i < sizeof...(Ts); ++i) {
        for (unsigned j = i + 1; j < sizeof...(Ts); ++j) {
            if (ids[i] == ids[j]) {
                return {i, j, true};
            }
        }
    }
    return {};
}
template <class T, class U, bool Collide>
struct IdCollision {
    static_assert(!Collide, "two different types T and U have the same id_of (a 64-bit hash "
                            "collision): rename one of them");
    static constexpr bool ok = true;
};
// The buffers of schedule S have distinct ids.
template <class S>
struct DistinctIds {
    using Bs                     = BuffersOf<S>;
    static constexpr Collision c = first_collision(Bs{});
    static constexpr bool      ok =
        IdCollision<std::tuple_element_t<c.i, Bs>, std::tuple_element_t<c.j, Bs>, c.found>::ok;
};

// What one kernel launch runs: runs of schedules in order, each repeating its schedule count
// times (the layers).
template <unsigned Count, class Ops>
struct Run {
    static constexpr unsigned count = Count;
    using ops                       = Ops;
};
template <class... Runs>
struct Launch {};

template <class S>
struct AsTuple;
template <template <class...> class L, class... Items>
struct AsTuple<L<Items...>> {
    using type = std::tuple<Items...>;
};
// The launch's schedules, each distinct one once in first-seen order, as one schedule. Valid on
// it holds for every repetition too when each repeated run ends in a barrier, as
// megakernel/phases.hpp's layer does: then no phase spans two repetitions, and a schedule that
// runs again later finds every buffer it reads written before, as it did the first time.
template <class Schedules>
struct ConcatT;
template <class... Ss>
struct ConcatT<std::tuple<Ss...>> {
    using type = decltype(std::tuple_cat(std::declval<typename AsTuple<Ss>::type>()...));
};
template <class L>
struct OnceT;
template <class... Runs>
struct OnceT<Launch<Runs...>> {
    using type = typename ConcatT<typename Unique<std::tuple<>, typename Runs::ops...>::type>::type;
};
template <class L>
using Once = typename OnceT<L>::type;

// The barriers of a launch: each run's, once per repetition.
template <class... Runs>
constexpr unsigned barriers(Launch<Runs...>) {
    return (0U + ... + (Runs::count * Flat<typename Runs::ops>::barriers));
}

template <Buffer B>
constexpr std::uint64_t block_bytes_of(const GridShape& g) {
    if constexpr (B::scope == Scope::Block) {
        return B::bytes(g);
    } else {
        return 0;
    }
}
template <class... Bs>
constexpr std::uint64_t block_bytes(std::tuple<Bs...>, const GridShape& g) {
    return (std::uint64_t{0} + ... + block_bytes_of<Bs>(g));
}
// A block's shared memory on grid g: every Block buffer of the launch, once. Each __shared__
// variable has its own bytes, so the buffers of different phases add up.
template <class... Runs>
constexpr std::uint64_t shared_bytes(Launch<Runs...>, const GridShape& g) {
    return block_bytes(BuffersOf<Once<Launch<Runs...>>>{}, g);
}
// Where Block buffer B starts when the launch's Block buffers share one array on grid g, as
// dynamic shared memory: after those first seen before it, so the last ends at shared_bytes.
template <class B, class... Bs>
constexpr std::uint64_t block_offset(std::tuple<Bs...>, const GridShape& g) {
    const bool          is_b[]  = {std::is_same_v<B, Bs>..., false};
    const std::uint64_t bytes[] = {block_bytes_of<Bs>(g)..., 0};
    std::uint64_t       at      = 0;
    for (unsigned i = 0; i < sizeof...(Bs) && !is_b[i]; ++i) {
        at += bytes[i];
    }
    return at;
}
template <class B, class... Runs>
constexpr std::uint64_t shared_offset(Launch<Runs...>, const GridShape& g) {
    return block_offset<B>(BuffersOf<Once<Launch<Runs...>>>{}, g);
}

// A State buffer's slot holds bytes_per_position for each position, or bytes.
template <Buffer B>
constexpr std::uint64_t position_bytes_of() {
    if constexpr (B::scope == Scope::State && requires { B::bytes_per_position; }) {
        return B::bytes_per_position;
    } else {
        return 0;
    }
}
template <Buffer B>
constexpr std::uint64_t fixed_bytes_of() {
    if constexpr (B::scope == Scope::State && !requires { B::bytes_per_position; }) {
        return B::bytes;
    } else {
        return 0;
    }
}
template <class... Bs>
constexpr std::uint64_t position_bytes(std::tuple<Bs...>) {
    return (std::uint64_t{0} + ... + position_bytes_of<Bs>());
}
template <class... Bs>
constexpr std::uint64_t fixed_bytes(std::tuple<Bs...>) {
    return (std::uint64_t{0} + ... + fixed_bytes_of<Bs>());
}
// What the launch's State buffers hold per position, and whatever the positions. A run's
// State buffers are its own, a slot per repetition: each layer whose kind declares one has its
// own, and the layers of a kind that does not have none.
template <class... Runs>
constexpr std::uint64_t state_bytes_per_position(Launch<Runs...>) {
    return (std::uint64_t{0} + ... +
            (Runs::count * position_bytes(BuffersOf<typename Runs::ops>{})));
}
template <class... Runs>
constexpr std::uint64_t state_bytes_fixed(Launch<Runs...>) {
    return (std::uint64_t{0} + ... + (Runs::count * fixed_bytes(BuffersOf<typename Runs::ops>{})));
}

// Whether schedule S touches buffer B; of a kind's layer, whether the kind declares B.
template <class B, class... Bs>
constexpr bool one_of(std::tuple<Bs...>) {
    return (std::is_same_v<B, Bs> || ...);
}
template <Buffer B, class S>
inline constexpr bool touches = one_of<B>(BuffersOf<S>{});

// What ops read in a step at position pos (the positions already in the cache), on grid g.
// weights and state are what any schedule of the ops must read from DRAM: the cut moves
// neither. rereads is what blocks read again of what others read: a Grid buffer read with
// partition All, every block reads whole. An upper bound where All over-approximates a read.
struct Traffic {
    std::uint64_t weights = 0; // the matrices, each streamed once
    std::uint64_t state   = 0; // the State buffers read: pos positions of each, or its bytes
    std::uint64_t rereads = 0;
    constexpr std::uint64_t compulsory() const {
        return weights + state;
    }
    constexpr Traffic& operator+=(const Traffic& t) {
        weights += t.weights;
        state += t.state;
        rereads += t.rereads;
        return *this;
    }
    constexpr bool operator==(const Traffic&) const = default;
};
constexpr Traffic operator*(std::uint64_t n, const Traffic& t) {
    return {n * t.weights, n * t.state, n * t.rereads};
}

// The bytes of matrices Ms, as an op states what it streams: types with rows and row_bytes,
// as config/weight_format.hpp's Matrix handles.
template <class... Ms>
inline constexpr std::uint64_t matrix_bytes = (std::uint64_t{0} + ... + (Ms::rows * Ms::row_bytes));
// An op states the bytes of its matrices with weight_bytes(); one that states none streams none.
template <class O>
constexpr std::uint64_t weight_bytes() {
    if constexpr (requires { O::weight_bytes(); }) {
        return O::weight_bytes();
    } else {
        return 0;
    }
}

// What every block reads of access A's buffer again. A Grid buffer read whole by every block
// states its bytes for a grid, as a Block buffer does.
template <class A>
constexpr std::uint64_t reread_bytes(const GridShape& g) {
    using B = typename A::buffer;
    if constexpr (B::scope == Scope::Grid && reads(A::value.mode) && A::value.part.over == Over::All) {
        return std::uint64_t{g.blocks} * B::bytes(g);
    } else {
        return 0;
    }
}
template <class O, class... As>
constexpr Traffic op_traffic(Effects<As...>, const GridShape& g, std::uint64_t pos) {
    Traffic t{weight_bytes<O>(), 0, (std::uint64_t{0} + ... + reread_bytes<As>(g))};
    const Access        acc[]     = {As::value..., Access{}};
    const std::uint64_t per_pos[] = {position_bytes_of<typename As::buffer>()..., 0};
    const std::uint64_t fixed[]   = {fixed_bytes_of<typename As::buffer>()..., 0};
    for (unsigned i = 0; i < sizeof...(As); ++i) {
        // A State buffer an op reads twice (a read and an update in place) is read once.
        bool again = false;
        for (unsigned j = 0; j < i; ++j) {
            again = again || (acc[j].id == acc[i].id && reads(acc[j].mode));
        }
        if (acc[i].scope == Scope::State && reads(acc[i].mode) && !again) {
            t.state += pos * per_pos[i] + fixed[i];
        }
    }
    return t;
}
template <class S>
struct OpsTraffic;
template <template <class...> class L, class... Items>
struct OpsTraffic<L<Items...>> {
    static constexpr Traffic at(const GridShape& g, std::uint64_t pos) {
        Traffic t{};
        ((t += op_traffic<Items>(typename Items::effects{}, g, pos)), ...);
        return t;
    }
};
// What a launch reads in a step at position pos on grid g: each run's ops, once per repetition.
template <class... Runs>
constexpr Traffic traffic(Launch<Runs...>, const GridShape& g, std::uint64_t pos) {
    Traffic t{};
    ((t += std::uint64_t{Runs::count} * OpsTraffic<typename Runs::ops>::at(g, pos)), ...);
    return t;
}

// A launch's work: its runs with the barriers taken out. Two launches with the same work run
// the same ops in the same order with the same partitions, so they differ only in their cut:
// a merge of phases that changes a partition or repeats an op changes the work.
template <class L>
struct WorkT;
template <class... Runs>
struct WorkT<Launch<Runs...>> {
    using type = Launch<Run<Runs::count, typename Flat<typename Runs::ops>::ops>...>;
};
template <class L>
using Work = typename WorkT<L>::type;
} // namespace mk::fusion

// expect: ops OpA and OpB each need a block of another number of threads
// Attention that gives each dimension of a group's query heads a thread, and a reduction
// written for blocks of 512 threads, in one launch: no block size runs both.
#include "megakernel/effects.hpp"

using namespace mk::fusion;
struct Scores {
    static constexpr Scope scope = Scope::Grid;
};
struct Attention {
    using effects                     = Effects<Wr<Scores, Units<8>>>;
    static constexpr unsigned threads = 256;
};
struct Reduce512 {
    using effects                     = Effects<Rd<Scores, Units<8>>>;
    static constexpr unsigned threads = 512;
};
static_assert(BlockThreads<Seq<Attention, Barrier, Reduce512>>::value > 0);

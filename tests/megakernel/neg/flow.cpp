// expect: invalid fusion (flow)
// The Q projection and attention in one phase: attention's blocks read all of Q while other
// blocks' warps still write its rows, so a grid barrier must separate them.
#include "megakernel/effects.hpp"

using namespace mk::fusion;
struct Qcur {
    static constexpr Scope scope = Scope::Grid;
};
struct KqvOut {
    static constexpr Scope scope = Scope::Grid;
};
struct Project {
    using effects = Effects<Wr<Qcur, Rows<2048>>>;
};
struct Attend {
    using effects = Effects<Rd<Qcur>, Wr<KqvOut, Units<8>>>;
};
static_assert(Valid<Seq<Project, Attend>>::ok);

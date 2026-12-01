// expect: ill-ordered schedule: op OpB reads buffer Buf
// The feed-forward half of a layer alone: its norm reads ffn_inp, which no op of the schedule
// writes and which does not enter it (only the residual stream does).
#include "megakernel/effects.hpp"

using namespace mk::fusion;
struct Residual {
    static constexpr Scope scope = Scope::Grid;
};
struct FfnInp {
    static constexpr Scope scope = Scope::Grid;
};
struct FfnSwiglu {
    static constexpr Scope scope = Scope::Grid;
};
struct LayerOut {
    static constexpr Scope scope = Scope::Grid;
};
struct Ffn {
    using effects = Effects<Rd<FfnInp>, Wr<FfnSwiglu, Rows<3072>>>;
};
struct Down {
    using effects = Effects<Rd<FfnSwiglu>, Rd<FfnInp, Rows<1024>>, Wr<LayerOut, Rows<1024>>>;
};
static_assert(Valid<Seq<Ffn, Barrier, Down>, Residual>::ok);

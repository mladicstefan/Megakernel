// expect: invalid op: every block writes all of device buffer Buf
// The embedding row written by every block into the residual stream: the blocks race on every
// element, even with no other op in the phase.
#include "megakernel/effects.hpp"

using namespace mk::fusion;
struct Residual {
    static constexpr Scope scope = Scope::Grid;
};
struct EmbedEveryBlock {
    using effects = Effects<Wr<Residual, All>>;
};
static_assert(Valid<Seq<EmbedEveryBlock>>::ok);

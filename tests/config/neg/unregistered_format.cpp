// expect: no weight format is registered for this GGUF dtype
// A tensor in a dtype no format header registers: the registry's assertion fails with the
// dtype in its instantiation, and the architecture's then names the tensor.
#include "config/format_bf16.hpp"
#include "config/weight_format.hpp"

static_assert(mk::format_registered<mk::DType::Q3_K>,
              "attn_q.weight: no weight format is registered for its dtype");

#pragma once
#include "config/format_q5_k.hpp"
#include "config/gpu_catalogue.hpp"
#include "config/tuned/q4_k_rtx4070tisuper.hpp"
#include "config/weight_format.hpp"

// Q5_K's row kernel on the RTX 4070 Ti SUPER: Q4_K's on this card, with each quant's fifth bit
// (docs/TUNING.md). tune/gate.py's verdict is this commit's message and its row in
// tune/ledger.tsv. nvcc compiles this header: C++20 only.
namespace mk {
template <>
struct RowKernelFor<Q5_K, Rtx4070TiSuper> {
    using type = K4OnRtx4070TiSuper<Q5_K>;
};
static_assert(ReadsRowsOf<RowKernelOf<Q5_K, Rtx4070TiSuper>, Q5_K>);
} // namespace mk

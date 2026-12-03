#pragma once
// Every tuned row kernel, one line each: a header under config/tuned/ that specialises
// RowKernelFor for one (format, GPU) pair (docs/TUNING.md). nvcc compiles this header: C++20 only.
#include "config/tuned/q8_0_rtx4070tisuper.hpp"
#include "config/tuned/q4_k_rtx4070tisuper.hpp"
#include "config/tuned/q6_k_rtx4070tisuper.hpp"
#include "config/tuned/q5_k_rtx4070tisuper.hpp"

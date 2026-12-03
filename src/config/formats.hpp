#pragma once
// Every weight format, so that FormatOf sees each registration wherever a model names its
// matrices: an architecture header includes this one. A new format is its header and its line
// here. A row kernel tuned for a format on one GPU is a header under config/tuned/ and its line
// in config/tuned/all.hpp. nvcc compiles this header: C++20 only.
#include "config/format_bf16.hpp"
#include "config/format_q8_0.hpp"
#include "config/format_q4_k.hpp"
#include "config/format_q5_k.hpp"
#include "config/format_q6_k.hpp"
#include "config/tuned/all.hpp"

#pragma once
#include "metal/abi/MoE.h"
#include "metal/kernels/common/quant_formats.h"

// The formats a pipeline decodes: the compiler builds the loops of every one, so each pass lists only its own.
// An id that is not listed decodes as the first.
constant uint kMoeFormat0 [[function_constant(MOE_CONSTANT_FORMAT0)]];
constant uint kMoeFormat1 [[function_constant(MOE_CONSTANT_FORMAT1)]];
constant uint kMoeFormat2 [[function_constant(MOE_CONSTANT_FORMAT2)]];
constant uint kMoeFormat3 [[function_constant(MOE_CONSTANT_FORMAT3)]];
template <uint Count> struct moe_formats {
  template <class Body> void operator()(uint format, Body body) const {
    if constexpr (Count > 3)
      if (kMoeFormat3 != kMoeFormat2 && format == kMoeFormat3) return quant_format_switch(kMoeFormat3, body);
    if constexpr (Count > 2)
      if (kMoeFormat2 != kMoeFormat1 && format == kMoeFormat2) return quant_format_switch(kMoeFormat2, body);
    if (kMoeFormat1 != kMoeFormat0 && format == kMoeFormat1) return quant_format_switch(kMoeFormat1, body);
    quant_format_switch(kMoeFormat0, body);
  }
};

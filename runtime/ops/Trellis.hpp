#pragma once

#include "metal/abi/Trellis.h"
#include "ops/Weights.hpp"

#include <string_view>

namespace splash::ops {

// Throws unless `segment` is `experts` stacked oQh tensors whose shape the GGUF tiles run, with planes of its size.
void requireTrellis(const QuantizedSegment &segment, uint32_t experts, std::string_view label);
// Throws unless `segment` is `experts` stacked EXL3 tensors (plane0=trellis, plane1=suh, meta=svh) of valid dimensions.
void requireExl3(const QuantizedSegment &segment, uint32_t experts, std::string_view label);

} // namespace splash::ops

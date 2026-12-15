#pragma once

#include "metal/abi/Trellis.h"
#include "ops/Weights.hpp"

#include <string_view>

namespace splash::ops {

// Throws unless `segment` is an oQh tensor the GGUF tiles run (metal/abi/Trellis.h): `experts` stacked tensors of
// whole output blocks, rotated in blocks of TRELLIS_ROTATION_MIN to TRELLIS_ROTATION_MAX inputs, K a whole number of
// the matrix tile's 64-input units, at least one for each of its simdgroups along K, with planes of its words, signs
// and row scales.
void requireTrellis(const QuantizedSegment &segment, uint32_t experts, std::string_view label);

} // namespace splash::ops

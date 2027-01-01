#pragma once

// For the decode kernels with their shapes in their code
// (metal/abi/FixedShapes.h). Each is built
// from the text of the kernel whose bits it has: its file includes that one's
// with FIXED_SHAPES defined, which leaves out the kernels there, and gives the
// functions their parameters from here on in the thread's registers.
#include "metal/abi/FixedShapes.h"

#include <metal_stdlib>

using namespace metal;

#define FIXED_SHAPES
#define PARAMS_SPACE thread const

// The numbers that are not in the code, from the simdgroup's own copy of the kernel's record.
struct FixedRecord {
  uint4 low, high;
};
inline FixedRecord fixed_record(device const uint4 *words, uint simdgroup) {
  static_assert(FIXED_SHAPES_WORDS == 8, "a record is two loads");
  return {words[2 * simdgroup], words[2 * simdgroup + 1]};
}

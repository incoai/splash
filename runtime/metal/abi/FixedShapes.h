#pragma once

// Numbers in memory for the decode kernels that have their shapes in their
// code (ops/FixedShapes.hpp,
// kernels/common/fixed_shapes.h).
//
// A kernel's parameter block is read before its threads start, and they wait for it. So those kernels bind none: what
// the address of a first load needs is in the code, for one live row of DeepSeek-V4.1. What may not be there, because a
// compiler that knows it could form a sum, a product or a quotient otherwise (divisors, scales, epsilons, the zero that
// pins an order), and what differs between layers, comes from memory beside the first loads.

// The words of a record, two loads of 16 bytes, and its copies in a row, one for each simdgroup of a threadgroup: an
// address that hangs on the simdgroup cannot be loaded before the threads run.
#define FIXED_SHAPES_WORDS 8u
#define FIXED_SHAPES_COPIES 8u

#pragma once

// Where a kernel's functions read its parameters: in `constant` memory, where a dispatch binds them as a block. A file
// that builds the same functions for kernels with their parameters in the code (common/fixed_shapes.h) defines
// PARAMS_SPACE before it includes them.
#ifndef PARAMS_SPACE
#define PARAMS_SPACE constant
#endif

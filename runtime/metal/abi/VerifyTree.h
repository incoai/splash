#pragma once

// A decode lane's verify block as a tree: row 0 is the anchor, every other row a
// proposal that follows its parent, and a parent comes before its children.
#include "metal/abi/ExecutionGeometry.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The anchor's parent.
#define SPLASH_TREE_ROOT 0xffffu

// ancestors: bit j for each row j on the path from the anchor, itself included;
// depth: steps from the anchor, which its RoPE position adds to the block's first.
struct SplashTreeRow {
  uint32_t ancestors;
  uint16_t parent;
  uint16_t depth;
};

static_assert(sizeof(SplashTreeRow) == 8,
              "Verify tree rows are 8 bytes on both sides");

// A row's K/V and GDN tape sit at its own row of the block, so siblings never
// collide. An accepted path is a row mask of the form of `ancestors`.

// A lane's rows of a command's packed rows.
struct SplashLaneRows {
  uint32_t first;
  uint32_t rows;
};

static_assert(sizeof(SplashLaneRows) == 8,
              "Lane rows are 8 bytes on both sides");

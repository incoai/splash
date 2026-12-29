#pragma once

#include "metal/abi/VerifyTree.h"

// The row at `depth` of a verify block's path mask, lowest first (metal/abi/VerifyTree.h).
inline uint splash_path_row(uint path, uint depth) {
  for (uint i = 0; i < depth; ++i)
    path &= path - 1;
  return ctz(path);
}

// The lane that holds `row`, by bisection, or ~0u for a row of no lane.
inline uint splash_lane_of_row(device const SplashLaneRows *layout, uint lanes, uint row) {
  uint lane = 0, count = lanes;
  while (count > 1) {
    const uint step = count / 2;
    lane = row >= layout[lane + step].first ? lane + step : lane;
    count -= step;
  }
  // Wraps past the lane's rows for a row before its first.
  return row - layout[lane].first < layout[lane].rows ? lane : ~0u;
}

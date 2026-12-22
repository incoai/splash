#pragma once

#include "metal/abi/VerifyTree.h"

// Row `depth` of a row mask, lowest first: of a verify block's path
// (metal/abi/VerifyTree.h), the row at that depth.
inline uint splash_path_row(uint path, uint depth) {
  for (uint i = 0; i < depth; ++i)
    path &= path - 1;
  return ctz(path);
}

// The lane of a command's row `row`, of `lanes` lanes whose rows `layout`
// holds packed in lane order (SplashLaneRows), or ~0u for a row of no lane:
// the last lane whose first row is at most `row`, found by halving the lanes,
// a read a halving.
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

#pragma once

// Lane `lane`'s buffer of set `set` in a dispatch's table of GPU addresses (ops::laneTable), which
// has entries for the dispatch's lanes alone.
template <class T>
inline device T *splash_lane_buffer(constant ulong *lanes, uint lane, uint sets = 1, uint set = 0) {
  return reinterpret_cast<device T *>(lanes[lane * sets + set]);
}

#pragma once

// A batched kernel reaches its lanes' own buffers through its dispatch's lane
// table (ops::laneTable), a constant table of GPU addresses at the index after
// its parameter struct: each lane's buffer of every set in turn, for exactly
// the dispatch's lanes, so a kernel reads the entries of the lanes its grid or
// a guard keeps below them alone. Lane `lane`'s buffer of set `set` of `sets`.
template <class T>
inline device T *splash_lane_buffer(constant ulong *lanes, uint lane, uint sets = 1, uint set = 0) {
  return reinterpret_cast<device T *>(lanes[lane * sets + set]);
}

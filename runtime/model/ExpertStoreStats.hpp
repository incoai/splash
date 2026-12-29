#pragma once

// What a store of streamed routed experts reports (ExpertStore::stats, /status), without Metal.

#include "model/LatencyHistogram.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace splash::model {

struct ExpertStoreStats final {
  // At the cap, at the floor and now; the live figures are zero while the store is released.
  uint64_t capBytes = 0;
  uint64_t floorBytes = 0;
  uint64_t liveBytes = 0;
  bool lent = false; // PoolState::lent
  uint64_t loanBytes = 0; // of floorBytes, what returnLoan() gives back
  uint64_t chargedBytes = 0; // the cap without what is lent or on loan
  uint64_t capChunks = 0;
  uint64_t chunks = 0;
  uint64_t arenaBytes = 0; // the live chunks of every size
  uint64_t stagingBytes = 0;
  uint64_t slots = 0;    // the live chunks'
  uint64_t experts = 0;  // every block's routed experts
  uint64_t resident = 0; // slots holding an expert
  // Per streamed size, one expert's planes.
  std::vector<uint64_t> slotBytes;
  // Chunks given back while memory was short, and taken back.
  uint64_t shrinks = 0;
  uint64_t regrows = 0;
  // What growTowardCap() would take next.
  uint64_t growUnitBytes = 0;
  // Every chunk above the floors, in the order releaseAboveFloor() gives them back.
  std::vector<uint64_t> releaseUnits;
  // uses[0] counts prompts' loads and, in readBytes alone, idle reads; uses[1] decode steps'. `read` counts the routed
  // experts not resident, `prefetched` those of them read ahead, `readAhead` all experts read ahead.
  struct Use final {
    uint64_t loads = 0;
    uint64_t routed = 0;
    uint64_t read = 0;
    uint64_t prefetched = 0;
    uint64_t readAhead = 0;
    uint64_t readBytes = 0;
    LatencyStats pickup, work, resume;
  };
  Use uses[2];
  // The bias decode steps' selections give experts in memory; the routes they chose while their block lacked an expert,
  // and those of them the scores alone would have given to another.
  double cacheBias = 0;
  uint64_t biasedRoutes = 0;
  uint64_t swappedRoutes = 0;
  // Why a load failed, which fails every later load too.
  std::string failure;
};

} // namespace splash::model

#pragma once

#include "metal/Allocation.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

namespace splash::model {

struct PoolState final {
  std::string_view name;
  uint64_t floorBytes = 0;
  uint64_t currentBytes = 0;
  uint64_t capBytes = 0;
  uint64_t releaseUnitBytes = 0;  // what release(1) frees now; 0 at the floor
  std::vector<uint64_t> releaseUnits;  // what each release(1) frees in turn; empty: each releaseUnitBytes
  uint64_t growUnitBytes = 0;     // what grow() takes next; 0 when it cannot grow now
  bool rebuildOnly = false; // grows only as it is used
  bool lent = false;        // what it holds above its floor any request may take back
};

// state() may run on the engine thread at any time, release() and grow() only there with no command in flight.
class ElasticPool {
public:
  virtual ~ElasticPool() = default;
  [[nodiscard]] virtual PoolState state() const = 0;
  // Whole units, the fewest that reach `bytes`; returns the bytes given back.
  [[nodiscard]] virtual uint64_t release(uint64_t bytes) = 0;
  // A refusal changes nothing.
  [[nodiscard]] virtual metal::AllocationResult grow(const metal::AllocationAdmission &admit) = 0;
};

} // namespace splash::model

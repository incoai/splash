#pragma once

#include "metal/MetalBackend.hpp"
#include "ops/BufferExtent.hpp"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace splash::ops {

// A batched kernel's per-lane buffers as its dispatch's address table
// (metal::CommandGraph::addresses, kernels/common/lane_table.h): each lane's
// buffer of every set in turn, for exactly the dispatch's lanes. One table
// serves every dispatch that reaches the same buffers, such as a step's
// layers, and the backend resolves it once per command.
using LaneTable = std::shared_ptr<const std::vector<metal::MetalBuffer>>;

// The table of `sets`, each a buffer per lane of the same lanes: lane l's
// buffer of set s at entry l x sets.size() + s.
inline LaneTable laneTable(std::initializer_list<std::span<const metal::MetalBuffer>> sets) {
  const size_t lanes = sets.begin()->size();
  for (const std::span<const metal::MetalBuffer> set : sets)
    if (set.size() != lanes) throw std::invalid_argument("a lane table's sets hold the same lanes");
  auto table = std::make_shared<std::vector<metal::MetalBuffer>>();
  table->reserve(lanes * sets.size());
  for (size_t lane = 0; lane < lanes; ++lane)
    for (const std::span<const metal::MetalBuffer> set : sets) table->push_back(set[lane]);
  return table;
}

// One set of a lane table as an operator checks it: the bytes each lane's
// buffer holds at least, and its name.
struct LaneSet final {
  uint64_t bytes = 0;
  std::string_view what;
};

// Throws unless `table` holds `sets` of exactly `lanes` lanes, each lane's
// buffer of set s at least sets[s].bytes (requireBytes).
inline void requireLaneTable(const LaneTable &table, uint32_t lanes, std::initializer_list<LaneSet> sets) {
  const uint64_t entries = uint64_t{lanes} * sets.size();
  if (!table || table->size() != entries)
    throw std::invalid_argument("lane table holds " + std::to_string(table ? table->size() : 0) +
                                " buffers, needs " + std::to_string(entries));
  for (size_t entry = 0; entry < table->size(); ++entry) {
    const LaneSet &set = sets.begin()[entry % sets.size()];
    requireBytes((*table)[entry], set.bytes, set.what);
  }
}

} // namespace splash::ops

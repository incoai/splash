#pragma once

// The lane counts the tests of a batch run and the lanes' values they lay
// out, for any ceiling (SPLASH_MAXIMUM_BATCH_WIDTH).

#include "ops/LaneRows.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace splash::test {

// The lane counts from 1 to `most` a test runs: every count to eight, the
// lanes the tests' patterns were written for; 9, whose step of a verify block
// a lane (model::ExecutionLimits::stepRows) passes the decode tiles' 128 rows,
// onto the prefill tile where no row groups of a decode tile take it
// (ops::matrixDecodeRows, ops::kMaximumStagedDecodeRows); each side of 16 and
// 24, where it passes another prefill tile's 128 rows; each side of 32, where
// it reaches a step's most rows and a lane passes a word of lanes; and `most`.
[[nodiscard]] inline std::vector<uint32_t> checkedLanes(uint32_t most) {
  std::vector<uint32_t> lanes;
  for (uint32_t count = 1; count <= std::min(most, 8u); ++count) lanes.push_back(count);
  for (const uint32_t count : {9u, 16u, 17u, 24u, 25u, 32u, 33u})
    if (count < most) lanes.push_back(count);
  if (most > 8) lanes.push_back(most);
  return lanes;
}

// The checked lane counts of two lanes or more up to `most`, each run of
// consecutive counts written as its first and last: "2-8" at eight lanes,
// "2-9,16-17,24-25,32-33,64" at 64.
[[nodiscard]] inline std::string checkedWidths(uint32_t most) {
  const std::vector<uint32_t> lanes = checkedLanes(most);
  std::string text;
  for (size_t first = 1, last = 1; first < lanes.size(); first = ++last) {
    while (last + 1 < lanes.size() && lanes[last + 1] == lanes[last] + 1) ++last;
    text += (text.empty() ? "" : ",") + std::to_string(lanes[first]) +
            (last > first ? "-" + std::to_string(lanes[last]) : "");
  }
  return text;
}

// `pattern` (an array or a vector) repeated over `lanes` lanes: lane l takes
// pattern[l % its size], so that the lanes the pattern was written for keep
// their values and every lane past them takes one of them.
template <class Pattern>
[[nodiscard]] std::vector<typename Pattern::value_type> tiled(const Pattern &pattern, uint32_t lanes) {
  std::vector<typename Pattern::value_type> result;
  for (uint32_t lane = 0; lane < lanes; ++lane) result.push_back(pattern[lane % pattern.size()]);
  return result;
}

// Lanes of `rows` rows each, packed one after another from row 0, as a
// step's selector lays them out.
[[nodiscard]] inline std::vector<ops::LaneRows> packedRows(std::span<const uint32_t> rows) {
  std::vector<ops::LaneRows> result;
  uint32_t first = 0;
  for (const uint32_t count : rows) {
    result.push_back({first, count});
    first += count;
  }
  return result;
}

} // namespace splash::test

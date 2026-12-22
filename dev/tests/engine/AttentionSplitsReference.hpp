#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/abi/VerifyTree.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

// The splits of a decode step's dense lanes worked out on the host, which the
// device lists (kernels/shared/attention_splits.metal): the same pages a split
// for every lane, those of the least modeled time of the step's waves, taken
// one after another here, over the parts of tiles that hold rows.
namespace splash::test {

struct ListedSplits final {
  // A place of the list: split `index` of part `part` of lane `lane`.
  struct Place final {
    uint32_t lane = 0, part = 0, index = 0;
    bool operator==(const Place &) const = default;
  };
  // The modeled time of the step (ns).
  uint64_t nanoseconds = 0;
  // Each lane's splits of a part, and the tile splits of the lanes before it.
  std::vector<uint32_t> splits, held;
  std::vector<Place> places;
  // The tile splits of every lane, and the split's threadgroups.
  uint32_t slots = 0, threadgroups = 0;
};

// `step`'s modeled time of `threadgroups` threadgroups of `per` pages each.
inline uint64_t stepNanoseconds(const SplashAttentionTileCosts &tile, uint64_t threadgroups, uint64_t per) {
  const uint64_t cores = std::max(tile.cores, 1U), resident = std::max(tile.resident, 1U);
  // A wave of `live` threadgroups, each of whose pages takes longer for every
  // other threadgroup on the busiest core.
  const auto pages = [&](uint64_t live) {
    return per * (tile.page_ns + ((live + cores - 1) / cores - 1) * tile.core_page_ns);
  };
  uint64_t waves = 0;
  for (uint64_t left = threadgroups; left;) {
    const uint64_t live = std::min(left, resident);
    left -= live;
    waves += tile.split_ns + pages(live);
  }
  if (threadgroups <= resident || !tile.queue_pages) return waves;
  const uint64_t queue = tile.split_ns + threadgroups * pages(resident) / resident + pages(resident) * 3 / 4;
  return (waves * tile.queue_pages + queue * per) / (per + tile.queue_pages);
}

// The list of `step` over the rows `layout` gives its lanes, each of which
// holds none where they pass the lane cap or the command's.
inline ListedSplits listedSplits(const SplashAttentionStepParams &step, std::span<const SplashLaneRows> layout) {
  const uint32_t lanes = std::min<uint32_t>(step.lanes, SPLASH_MAXIMUM_BATCH_WIDTH);
  const uint32_t tileParts = std::clamp<uint32_t>(step.parts, 1, SPLASH_ATTENTION_DENSE_PARTS);
  const uint32_t partRows = SPLASH_ATTENTION_TILE_ROWS / tileParts;
  const uint32_t most = std::min<uint32_t>(step.slots, SPLASH_ATTENTION_DISPATCH_SPLITS);
  std::vector<uint32_t> parts(lanes), tiles(lanes), pages(lanes), own(lanes);
  uint32_t longest = 1, counts = 1;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const auto [first, rows] = layout[lane];
    const bool holds = rows <= std::min<uint32_t>(step.lane_cap, SPLASH_TARGET_VERIFY_ROWS) &&
                       uint64_t{first} + rows <= step.rows;
    parts[lane] = holds ? (rows + partRows - 1) / partRows : 0;
    tiles[lane] = (parts[lane] + tileParts - 1) / tileParts;
    pages[lane] = std::max(step.pages[lane], 1U);
    own[lane] = std::clamp<uint32_t>(step.most_splits[lane], 1, SPLASH_ATTENTION_MAXIMUM_SPLITS);
    if (!parts[lane]) continue;
    longest = std::max(longest, pages[lane]);
    counts = std::max(counts, own[lane]);
  }
  const auto splitsAt = [&](uint32_t lane, uint32_t per) {
    return std::min((pages[lane] + per - 1) / per, own[lane]);
  };
  ListedSplits best;
  best.nanoseconds = std::numeric_limits<uint64_t>::max();
  for (uint32_t count = 1; count <= std::min(longest, counts); ++count) {
    const uint32_t per = (longest + count - 1) / count;
    ListedSplits step_;
    uint64_t listed = 0, slots = 0;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      listed += uint64_t{parts[lane]} * splitsAt(lane, per);
      slots += uint64_t{tiles[lane]} * splitsAt(lane, per);
    }
    if (count > 1 && slots > most) break;
    step_.nanoseconds = stepNanoseconds(step.tile, step.kv_heads * listed, per);
    if (step_.nanoseconds >= best.nanoseconds) continue;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      step_.held.push_back(step_.slots);
      step_.splits.push_back(tiles[lane] ? std::min(splitsAt(lane, per), (most - step_.slots) / tiles[lane]) : 0);
      step_.slots += tiles[lane] * step_.splits.back();
    }
    best = step_;
  }
  for (uint32_t split = 0; split < SPLASH_ATTENTION_MAXIMUM_SPLITS; ++split)
    for (uint32_t lane = 0; lane < lanes; ++lane)
      for (uint32_t part = 0; split < best.splits[lane] && part < parts[lane]; ++part)
        best.places.push_back({lane, part, split});
  // A step of no rows runs one place, of lane 0's no splits.
  best.threadgroups = step.kv_heads * std::max<uint32_t>(static_cast<uint32_t>(best.places.size()), 1);
  return best;
}

} // namespace splash::test

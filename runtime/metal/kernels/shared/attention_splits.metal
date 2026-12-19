#include "metal/abi/PagedAttention.h"
#include "metal/abi/VerifyTree.h"
#include <metal_stdlib>

using namespace metal;

// The splits a decode step's dense lanes run (SplashAttentionSplits), listed
// on the device once the step's selector has written the rows it gives each
// lane (`layout`): the host knows their cap alone, and a lane of few rows
// leaves the cap's other tiles, and parts of tiles, empty. Every layer's
// split and reduce of the step bind the list (ops::PagedAttention::
// addAttention). One threadgroup of SPLASH_ATTENTION_MAXIMUM_SPLITS threads.
//
// Every lane reads as many pages a split, `per`, and takes as many splits of
// each part that holds rows as that makes of its pages, at most its own most:
// the `per` of the least modeled time over the step among those that the
// longest lane's 1 to that many splits give, ties to the fewest splits, as
// long as the workspace holds the tiles' splits. A lane's splits, and with
// them the order its softmax partials combine in, so follow the step's lanes.
constant uint MostSplits = SPLASH_ATTENTION_MAXIMUM_SPLITS;
static_assert(SPLASH_MAXIMUM_BATCH_WIDTH <= SPLASH_ATTENTION_MAXIMUM_SPLITS, "a thread reads each lane's rows");

// The modeled time (ns) of `threadgroups` threadgroups of `per` pages each:
// in waves of the `resident` ones the GPU keeps at once, the last of the rest.
// A wave takes a split's fixed time and its pages at a page's time each, and
// a page more for each other threadgroup on its busiest core. Past the
// resident ones threadgroups of many pages lose the waves' synchrony:
// per / (per + queue_pages) of the time is a queue's, a split's fixed time,
// the threadgroups' pages over the resident ones at a full wave's page time
// and three quarters of the last threadgroup's.
inline ulong attention_step_time(constant SplashAttentionTileCosts &tile, uint threadgroups, uint per) {
  const uint cores = max(tile.cores, 1u), resident = max(tile.resident, 1u);
  const auto pages = [&](uint live) {
    return ulong(per) * (tile.page_ns + ((live + cores - 1) / cores - 1) * tile.core_page_ns);
  };
  const uint rest = threadgroups % resident;
  const ulong full = pages(resident);
  const ulong waves = threadgroups / resident * (tile.split_ns + full) + (rest ? tile.split_ns + pages(rest) : 0ul);
  if (threadgroups <= resident || !tile.queue_pages)
    return waves;
  const ulong queue = tile.split_ns + threadgroups * full / resident + full * 3 / 4;
  return (waves * tile.queue_pages + queue * per) / (ulong(per) + tile.queue_pages);
}

inline uint attention_step_pages(uint pages, uint splits) {
  return (pages + splits - 1) / splits;
}

// Nothing here trusts its input: rows past the cap or the command's hold
// none, as every kernel after it reads them (splash_attention_rows), and a
// step of more tiles than the workspace holds one split of leaves its last
// ones out. So no place passes the list, no slot the workspace and no grid
// the host's bound (ComputeDispatch::indirectThreadgroups).
kernel void attention_step_splits(
    device const SplashLaneRows *layout [[buffer(0)]],
    device SplashAttentionSplits &splits [[buffer(1)]],
    constant SplashAttentionStepParams &step [[buffer(2)]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  // A lane's parts that hold rows, its splits of each, and the first place of
  // every part's split i.
  threadgroup uint parts[SPLASH_MAXIMUM_BATCH_WIDTH];
  threadgroup uint counts[SPLASH_MAXIMUM_BATCH_WIDTH];
  threadgroup uint places[MostSplits];
  threadgroup ulong times[MostSplits];
  const uint lanes = min(step.lanes, uint(SPLASH_MAXIMUM_BATCH_WIDTH));
  const uint tile_parts = clamp(step.parts, 1u, SPLASH_ATTENTION_DENSE_PARTS);
  const uint slots = min(step.slots, SPLASH_ATTENTION_DISPATCH_SPLITS);
  const auto tiles = [&](uint lane) { return (parts[lane] + tile_parts - 1) / tile_parts; };
  const auto pages = [&](uint lane) { return max(step.pages[lane], 1u); };
  const auto most = [&](uint lane) { return clamp(uint(step.most_splits[lane]), 1u, MostSplits); };
  const auto taken = [&](uint lane, uint per) { return min(attention_step_pages(pages(lane), per), most(lane)); };
  if (thread_index < lanes) {
    const SplashLaneRows held = layout[thread_index];
    const bool holds = held.rows <= min(step.lane_cap, uint(SPLASH_TARGET_VERIFY_ROWS)) &&
                       ulong(held.first) + held.rows <= step.rows;
    const uint part_rows = SPLASH_ATTENTION_TILE_ROWS / tile_parts;
    parts[thread_index] = holds ? (held.rows + part_rows - 1) / part_rows : 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each thread times one count of the longest lane's splits.
  uint longest = 1, most_splits = 1;
  for (uint lane = 0; lane < lanes; ++lane)
    if (parts[lane]) {
      longest = max(longest, pages(lane));
      most_splits = max(most_splits, most(lane));
    }
  const uint candidate = thread_index + 1, per = attention_step_pages(longest, candidate);
  ulong time = ULONG_MAX;
  if (candidate == 1 ||
      (candidate <= min(longest, most_splits) && per != attention_step_pages(longest, thread_index))) {
    uint held = 0, listed = 0;
    for (uint lane = 0; lane < lanes; ++lane) {
      held += tiles(lane) * taken(lane, per);
      listed += parts[lane] * taken(lane, per);
    }
    if (candidate == 1 || held <= slots)
      time = attention_step_time(step.tile, step.kv_heads * listed, per);
  }
  times[thread_index] = time;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    uint best = 0;
    for (uint other = 1; other < MostSplits; ++other)
      best = times[other] < times[best] ? other : best;
    const uint chosen = attention_step_pages(longest, best + 1);
    for (uint lane = 0, held = 0; lane < lanes; ++lane) {
      const uint own = tiles(lane);
      counts[lane] = own ? min(taken(lane, chosen), (slots - held) / own) : 0;
      splits.split_count[lane] = counts[lane];
      splits.first_slot[lane] = step.kv_heads * held;
      held += own * counts[lane];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each thread lists one split of every part that takes it.
  uint places_here = 0;
  for (uint lane = 0; lane < lanes; ++lane)
    places_here += counts[lane] > thread_index ? parts[lane] : 0;
  places[thread_index] = places_here;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    uint listed = 0;
    for (uint split = 0; split < MostSplits; ++split) {
      const uint own = places[split];
      places[split] = listed;
      listed += own;
    }
    // A step of no rows runs one place of no splits, which reads nothing.
    if (!listed) {
      splits.part[0] = 0;
      splits.sequence[0] = splits.index[0] = 0;
      splits.split_count[0] = 0;
    }
    splits.threadgroups[0] = step.kv_heads;
    splits.threadgroups[1] = max(listed, 1u);
    splits.threadgroups[2] = 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint place = places[thread_index];
  for (uint lane = 0; lane < lanes; ++lane)
    for (uint part = 0; counts[lane] > thread_index && part < parts[lane]; ++part, ++place) {
      splits.part[place] = ushort(part);
      splits.sequence[place] = uchar(lane);
      splits.index[place] = uchar(thread_index);
    }
}

#include "AttentionFixture.hpp"
#include "TestAdmission.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestFamilies.hpp"
#include "TestKvTier.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/KvBlockCache.hpp"
#include "model/KvHistoryStream.hpp"
#include "model/ModelPools.hpp"
#include "model/SpilledKvReads.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/LaneRows.hpp"
#include "ops/PagedAttention.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <set>
#include <span>
#include <type_traits>
#include <vector>

namespace {

using namespace splash;
using metal::MetalBackend;
using metal::MetalBuffer;
using model::KvBlockCache;
using model::KvPageSource;
using model::KvPageSources;
using model::KvReadFailure;
using model::KvReadStats;
using test::rejects;
using test::require;
using test::sourcesOf;
using test::TestKvCopy;

constexpr uint32_t kExtentPages = 256, kPlaces = 8;
constexpr uint32_t kExtentSlots = kExtentPages * kPlaces;
// A lane of 16 rows selects 1,024 slots, more than the 512 that the floors keep spare.
constexpr uint32_t kSelectedBlocks = 64;

constexpr model::SparseKvShape shapeOf(uint32_t selectedBlocks) {
  return {.blockTokens = SPLASH_ATTENTION_BLOCK_TOKENS, .selectedBlocks = selectedBlocks,
          .verifyRows = SPLASH_TARGET_VERIFY_ROWS, .denseHistoryTokens = 0};
}

constexpr kv::Layout layoutOf(kv::Format format) {
  return {2, 2, 256, format, 128, true, 0, 0, kv::Reads::SelectedBlocks};
}

uint64_t extentBytes(kv::Layout layout) { return uint64_t{kExtentPages} * layout.kvBytesPerModelPage(); }

KvBlockCache makeCache(MetalBackend &backend, kv::Layout layout, uint32_t targetExtents,
                       metal::AllocationAdmission admission = test::admitAll,
                       uint32_t selectedBlocks = kSelectedBlocks) {
  return KvBlockCache(backend, std::move(admission), layout, kExtentPages,
                      {.shape = shapeOf(selectedBlocks),
                       .targetBytes = targetExtents * extentBytes(layout),
                       .readers = std::make_shared<model::SsdReaders>(8),
                       .format = kv::SlotFormat(layout)});
}

std::shared_ptr<TestKvCopy> copyOf(kv::Layout layout) {
  return std::make_shared<TestKvCopy>(std::vector<std::byte>(kv::SlotFormat(layout).payloadBytes(), std::byte{7}));
}

std::vector<uint32_t> blocksOf(uint32_t first, uint32_t end) {
  std::vector<uint32_t> blocks;
  for (uint32_t block = first * kPlaces; block < end * kPlaces; ++block) blocks.push_back(block);
  return blocks;
}

using Lanes = std::vector<std::shared_ptr<const KvPageSources>>;

// Every row of a lane's first list selects its `blocks`; the command makes the lists first, as QSA does.
std::vector<std::vector<uint32_t>> resolve(MetalBackend &backend, KvBlockCache &cache, uint32_t layer,
                                           const Lanes &lanes, const std::vector<std::vector<uint32_t>> &blocks,
                                           const std::shared_ptr<KvReadStats> &stats) {
  constexpr uint32_t kRows = kv::kAttentionListRows;
  uint32_t history = 0;
  for (const std::vector<uint32_t> &list : blocks)
    if (!list.empty()) history = std::max(history, (list.back() + 1) * SPLASH_ATTENTION_BLOCK_TOKENS);
  const uint32_t stride = history / SPLASH_ATTENTION_BLOCK_TOKENS + kRows,
                 words = (history + kRows) / SPLASH_ATTENTION_BLOCK_TOKENS / 32 + 1;
  constexpr uint32_t kLaneLists = SPLASH_SPARSE_PARTS;
  const uint64_t entries = uint64_t{stride} * lanes.size() * kLaneLists;
  const MetalBuffer masks = test::sharedBuffer(backend, lanes.size() * kRows * words * sizeof(uint32_t)),
                    lists = test::sharedBuffer(backend, entries * sizeof(uint32_t)),
                    counts = test::sharedBuffer(backend, lanes.size() * kLaneLists * sizeof(uint32_t)),
                    locations = test::sharedBuffer(backend, entries * sizeof(uint32_t)),
                    layout = test::sharedBuffer(backend, lanes.size() * sizeof(SplashLaneRows));
  std::memset(masks.contents(), 0, masks.sizeBytes());
  std::memset(counts.contents(), 0xff, counts.sizeBytes());
  std::memset(locations.contents(), 0xfe, locations.sizeBytes());
  std::vector<ops::BlockListRows> sequences;
  for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
    for (uint32_t row = 0; row < kRows; ++row)
      for (const uint32_t block : blocks[lane])
        static_cast<uint32_t *>(masks.contents())[(lane * kRows + row) * words + block / 32] |= 1u << (block % 32);
    static_cast<SplashLaneRows *>(layout.contents())[lane] = {lane * kRows, kRows};
    sequences.push_back({lane, kRows, history, lane * kLaneLists});
  }
  metal::CommandGraph graph;
  const ops::AttentionBlocks lanesBlocks{lists, counts, stride, 0};
  ops::PagedAttention::addBlockLists(graph, masks, words, sequences,
                                     {layout, static_cast<uint32_t>(lanes.size()) * kRows}, lanesBlocks);
  const ops::AttentionBlocks located =
      cache.addResolve(graph, layer, lanes, lanesBlocks, kLaneLists, locations, stats);
  require(located.locations.sameView(locations) && located.locationPages && located.lists.sameView(lists) &&
              located.stride == stride,
          "a resolve did not hand its lists on with their locations");
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  std::vector<std::vector<uint32_t>> result(lanes.size());
  for (size_t lane = 0; lane < lanes.size(); ++lane) {
    const auto *at = static_cast<const uint32_t *>(locations.contents()) + lane * kLaneLists * stride;
    result[lane].assign(at, at + blocks[lane].size());
  }
  return result;
}

void resolvesEntries(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  KvBlockCache cache = makeCache(backend, layout, 2);
  require(cache.reserveLane(0).granted() && cache.reserveLane(1).granted() &&
              cache.stats().slotsPerLayer == 2 * kExtentSlots && cache.stats().lanes == 2,
          "two lanes' floors are not two extents");
  // Lane 0's pages 2-37 hold only their index; lane 1 shares its pages 2-19 and holds its own pages 20-29.
  std::vector<std::shared_ptr<TestKvCopy>> copies;
  std::vector<KvPageSource> first(40), second(40);
  for (uint32_t page = 2; page < 38; ++page) {
    copies.push_back(copyOf(layout));
    first[page] = {1000 + page, copies.back()};
    if (page < 20) second[page] = first[page];
    else if (page < 30) {
      copies.push_back(copyOf(layout));
      second[page] = {2000 + page, copies.back()};
    }
  }
  const Lanes lanes{sourcesOf(first), sourcesOf(second)};
  const std::vector<std::vector<uint32_t>> blocks{blocksOf(0, 40), blocksOf(10, 30)};
  auto stats = std::make_shared<KvReadStats>();
  const auto located = resolve(backend, cache, 0, lanes, blocks, stats);
  std::set<uint32_t> slots;
  for (uint32_t entry = 0; entry < blocks[0].size(); ++entry) {
    const uint32_t page = blocks[0][entry] / kPlaces;
    if (page < 2 || page >= 38) {
      require(located[0][entry] == SPLASH_ATTENTION_PAGED, "a block of a Full page was given a slot");
      continue;
    }
    require(located[0][entry] < 2 * kExtentSlots && slots.insert(located[0][entry]).second,
            "a lane's blocks share a slot or one lies past the cache");
  }
  for (uint32_t entry = 0; entry < blocks[1].size(); ++entry) {
    const uint32_t block = blocks[1][entry];
    if (block < 20 * kPlaces)
      require(located[1][entry] == located[0][block], "two lanes listing one block were given two slots");
    else
      require(slots.insert(located[1][entry]).second, "a lane's own block shares another's slot");
  }
  require(stats->resolves == 1 && stats->entries == 480 && stats->paged == 32 && stats->misses == 368 &&
              stats->hits == 80 && stats->readBytes == 46 * kv::SlotFormat(layout).layerRange(0).bytes &&
              !stats->readFailures,
          "a resolve's counts are off");
  for (const auto &copy : copies) require(copy->reads() == 1, "a page's missed blocks were not one read");
  auto again = std::make_shared<KvReadStats>();
  require(resolve(backend, cache, 0, lanes, blocks, again) == located && !again->misses && again->hits == 448,
          "a block the cache holds moved or was read again");
  // Each layer has slots of its own.
  auto other = std::make_shared<KvReadStats>();
  static_cast<void>(resolve(backend, cache, 1, lanes, blocks, other));
  require(other->misses == 368, "a layer found another layer's blocks");
  cache.mergeStats(*stats);
  cache.mergeStats(*again);
  const model::KvBlockCacheStats totals = cache.stats();
  require(totals.reads.resolves == 2 && totals.reads.misses == 368 && totals.reads.hits == 528 &&
              totals.resolve.count == 3 && totals.read.count == 2 && totals.work.count == 3 &&
              totals.bytes == 2 * extentBytes(layout),
          "the cache's totals are not its commands' counts");
  require(cache.takeFailures().empty(), "a resolve that read every block failed one");
  // A page whose source names no block reads through its table too.
  std::vector<KvPageSource> unnamed(4);
  unnamed[1] = {0, copies.front()};
  const auto paged = resolve(backend, cache, 0, {nullptr, sourcesOf(unnamed)}, {blocksOf(0, 4), blocksOf(0, 4)},
                             std::make_shared<KvReadStats>());
  for (const auto &lane : paged)
    require(std::ranges::all_of(lane, [](uint32_t location) { return location == SPLASH_ATTENTION_PAGED; }),
            "a block of a lane without Index pages was given a slot");
  std::cout << "kv_block_cache_test: resolves PASS\n";
}

// A refused resolve fails its backend, so each has its own.
void refusesWhatItCannotPlace(const char *metallib) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  std::vector<KvPageSource> pages(300);
  for (uint32_t page = 0; page < pages.size(); ++page) pages[page] = {1 + page, copyOf(layout)};
  const Lanes lanes{sourcesOf(pages)};
  {
    MetalBackend backend(metallib);
    KvBlockCache cache = makeCache(backend, layout, 1);
    require(cache.reserveLane(0).granted(), "a lane's floor was refused");
    std::vector<KvPageSource> copyless(4);
    copyless[2] = {3000, nullptr};
    rejects([&] { static_cast<void>(resolve(backend, cache, 0, {sourcesOf(copyless)}, {blocksOf(0, 4)},
                                            std::make_shared<KvReadStats>())); },
            "has no tier copy", "a resolve read a page that holds only its index without its copy");
  }
  {
    MetalBackend backend(metallib);
    KvBlockCache cache = makeCache(backend, layout, 1);
    rejects([&] { static_cast<void>(resolve(backend, cache, 0, lanes, {blocksOf(0, 1)},
                                            std::make_shared<KvReadStats>())); },
            "misses more blocks", "a resolve placed a block in a cache without a floor");
  }
  MetalBackend backend(metallib);
  KvBlockCache cache = makeCache(backend, layout, 1);
  require(cache.reserveLane(0).granted() && cache.stats().slotsPerLayer == kExtentSlots,
          "a lane's floor is not one extent");
  auto stats = std::make_shared<KvReadStats>();
  static_cast<void>(resolve(backend, cache, 0, lanes, {blocksOf(0, 256)}, stats));
  require(stats->misses == kExtentSlots, "a resolve did not fill the cache");
  std::vector<uint32_t> past = blocksOf(0, 256);
  past.push_back(256 * kPlaces);
  rejects([&] { static_cast<void>(resolve(backend, cache, 0, lanes, {past}, std::make_shared<KvReadStats>())); },
          "misses more blocks", "a resolve placed more blocks than its cache's slots");
  std::cout << "kv_block_cache_test: refusals PASS\n";
}

// From the first miss to the last, the records between included.
void readsAPagesMissesAtOnce(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  const kv::SlotFormat format(layout);
  KvBlockCache cache = makeCache(backend, layout, 1);
  require(cache.reserveLane(0).granted(), "the floor was refused");
  std::vector<std::shared_ptr<TestKvCopy>> copies;
  std::vector<KvPageSource> pages(4);
  for (uint32_t page = 0; page < pages.size(); ++page) {
    copies.push_back(copyOf(layout));
    pages[page] = {1 + page, copies.back()};
  }
  const Lanes lanes{sourcesOf(pages)};
  // Page 0's blocks 1 and 4, page 1's block 7, every block of page 2.
  std::vector<uint32_t> blocks{1, 4, kPlaces + 7};
  for (uint32_t place = 0; place < kPlaces; ++place) blocks.push_back(2 * kPlaces + place);
  const auto span = [&](uint32_t first, uint32_t last) {
    return format.recordRange(1, last).offset + format.recordBytes() - format.recordRange(1, first).offset;
  };
  auto stats = std::make_shared<KvReadStats>();
  static_cast<void>(resolve(backend, cache, 1, lanes, {blocks}, stats));
  require(stats->misses == 11 && stats->readBytes == span(1, 4) + span(7, 7) + span(0, 7) &&
              copies[0]->reads() == 1 && copies[1]->reads() == 1 && copies[2]->reads() == 1 && !copies[3]->reads(),
          "a page's missed blocks were not one read across them");
  // Page 0's blocks 2 and 6 miss, around a block it holds.
  auto next = std::make_shared<KvReadStats>();
  static_cast<void>(resolve(backend, cache, 1, lanes, {{2, 4, 6}}, next));
  require(next->hits == 1 && next->misses == 2 && next->readBytes == span(2, 6) && copies[0]->reads() == 2,
          "a page's misses around a block the cache holds were not one read");
  std::cout << "kv_block_cache_test: a page's misses in one read PASS\n";
}

void growsAndReleases(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  const uint64_t extent = extentBytes(layout);
  bool refuse = false;
  const metal::AllocationAdmission admit = [&](uint64_t bytes, const std::function<void()> &allocate) {
    if (refuse) return metal::AllocationResult(metal::AllocationFailure::EngineBudget);
    return test::admitAll(bytes, allocate);
  };
  KvBlockCache cache = makeCache(backend, layout, 4, admit);
  require(cache.stats().bytes == 0 && cache.growTowardTarget(admit) && cache.stats().bytes == 0,
          "a cache without floors took memory");
  refuse = true;
  const model::ModelMemoryAdmission refused = cache.reserveLane(0);
  require(!refused.granted() && refused.allocationFailure == metal::AllocationFailure::EngineBudget &&
              cache.stats().bytes == 0 && cache.stats().lanes == 0 && !cache.holdsLane(0),
          "a refused floor changed the cache");
  refuse = false;
  require(cache.reserveLane(0).granted() && cache.holdsLane(0) && cache.stats().bytes == extent &&
              cache.stats().floorBytes == extent && cache.stats().targetBytes == 4 * extent,
          "one lane's floor is not one extent");
  std::vector<KvPageSource> pages(256);
  for (uint32_t page = 0; page < pages.size(); ++page) pages[page] = {1 + page, copyOf(layout)};
  const Lanes lanes{sourcesOf(pages)};
  static_cast<void>(resolve(backend, cache, 0, lanes, {blocksOf(0, 200)}, std::make_shared<KvReadStats>()));
  // Toward the target an extent at a time; the blocks stay.
  for (uint32_t extents = 2; extents <= 4; ++extents)
    require(cache.growTowardTarget(admit) && cache.stats().bytes == extents * extent,
            "growth toward the target is not an extent at a time");
  require(cache.growTowardTarget(admit) && cache.stats().bytes == 4 * extent, "the cache grew past its target");
  auto grown = std::make_shared<KvReadStats>();
  static_cast<void>(resolve(backend, cache, 0, lanes, {blocksOf(0, 256)}, grown));
  require(grown->hits == 200 * kPlaces && grown->misses == 56 * kPlaces, "growing lost the cache's blocks");
  // holdsLane() is the lane's own floor, not room the cache has for one.
  require(!cache.holdsLane(1), "a lane held a floor it was not granted");
  require(cache.reserveLane(1).granted() && cache.holdsLane(1) && cache.stats().bytes == 4 * extent &&
              cache.stats().floorBytes == 2 * extent,
          "a second lane's floor is not two lanes' extents");
  // An idle reclaim gives back one extent above the floors a call.
  require(cache.releaseAboveFloor() == extent && cache.stats().slotsPerLayer == 3 * kExtentSlots &&
              cache.releaseAboveFloor() == extent && cache.stats().slotsPerLayer == 2 * kExtentSlots,
          "an idle reclaim did not give back an extent above the floors at a time");
  cache.releaseLane(1);
  require(!cache.holdsLane(1) && cache.holdsLane(0), "a released floor was still held");
  require(cache.releaseAboveFloor() == extent && cache.stats().bytes == extent && cache.stats().lanes == 1,
          "an idle reclaim kept a released lane's floor");
  auto shrunk = std::make_shared<KvReadStats>();
  static_cast<void>(resolve(backend, cache, 0, lanes, {blocksOf(0, 256)}, shrunk));
  require(shrunk->misses + shrunk->hits == kExtentSlots && shrunk->hits < kExtentSlots && shrunk->misses,
          "the slots an idle reclaim gave back kept their blocks");
  // All or nothing: two lanes need a second extent, which is refused.
  refuse = true;
  require(!cache.reserveLane(1).granted() && cache.stats().bytes == extent && cache.stats().lanes == 1,
          "a refused floor kept its extent");
  require(!cache.growTowardTarget(admit) && cache.stats().bytes == extent, "a refused growth changed the cache");
  refuse = false;
  cache.releaseLane(0);
  require(cache.growTowardTarget(admit) && cache.stats().bytes == extent,
          "a cache whose lanes released their floors grew");
  require(cache.releaseAboveFloor() == extent && cache.stats().bytes == 0,
          "an idle reclaim kept a cache no lane needs");
  rejects([&] { static_cast<void>(cache.reserveLane(model::ExecutionLimits::maximumBatchWidth)); }, "no such lane",
          "a floor past the lanes was reserved");
  // Refused with room for one and a half, it keeps neither.
  uint64_t room = extent + extent / 2;
  std::vector<uint64_t> asked;
  KvBlockCache wide = makeCache(
      backend, layout, 2,
      [&](uint64_t bytes, const std::function<void()> &allocate) {
        asked.push_back(bytes);
        if (bytes > room) return metal::AllocationResult(metal::AllocationFailure::EngineBudget);
        room -= bytes;
        return test::admitAll(bytes, allocate);
      },
      2 * kSelectedBlocks);
  require(!wide.reserveLane(0).granted() && wide.stats().bytes == 0 && wide.stats().lanes == 0,
          "a refused floor of two extents kept one");
  require(!asked.empty() && asked.back() == 2 * extent,
          "a refused floor of two extents asked its admission for " +
              std::to_string(asked.empty() ? 0 : asked.back() / extent) + " extent(s) at once, not the 2 it lacks");
  room = 2 * extent;
  asked.clear();
  require(wide.reserveLane(0).granted() && asked.size() == 1 && asked.front() == 2 * extent &&
              wide.stats().bytes == 2 * extent && wide.stats().floorBytes == 2 * extent,
          "a floor of two extents was not one admission of both");
  std::cout << "kv_block_cache_test: growth and release PASS\n";
}

void growsAsAPool(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  const uint64_t extent = extentBytes(layout);
  uint64_t allocated = 0;
  bool refuse = false;
  KvBlockCache cache = makeCache(backend, layout, 4, [&](uint64_t bytes, const std::function<void()> &allocate) {
    if (refuse) return metal::AllocationResult(metal::AllocationFailure::EngineBudget);
    allocated += bytes;
    return test::admitAll(bytes, allocate);
  });
  require(cache.extentBytes() == extent, "the cache's extent is not the pool's");
  // Three lanes that wait lack two extents together, not one each.
  require(cache.lanesShortfallBytes(3) == 2 * extent && !cache.lanesShortfallBytes(0),
          "the floors of lanes waiting together were not counted once in whole extents");
  for (const uint32_t lane : {0u, 1u, 2u}) {
    const uint64_t shortfall = cache.lanesShortfallBytes(1);
    allocated = 0;
    require(shortfall == (lane == 2 ? 0 : extent) && cache.reserveLane(lane).granted() && allocated == shortfall,
            "lane " + std::to_string(lane) + "'s floor did not allocate its shortfall");
  }
  require(cache.lanesShortfallBytes(1) == extent, "a fourth lane's floor lacks no extent");
  model::HotBlocksPool pool(cache);
  model::PoolState state = pool.state();
  require(state.name == "hot_kv" && state.floorBytes == 2 * extent && state.currentBytes == 2 * extent &&
              state.capBytes == 4 * extent && !state.releaseUnitBytes && state.growUnitBytes == extent &&
              !state.rebuildOnly,
          "the pool's state at its floors is not the cache's");
  // A passed admission decides growth, whatever the cache's own says.
  refuse = true;
  const auto granting = [&](uint64_t bytes, const std::function<void()> &allocate) {
    return test::admitAll(bytes, allocate);
  };
  require(static_cast<bool>(pool.grow(granting)) && cache.stats().bytes == 3 * extent,
          "growth under a granting admission was refused by the cache's");
  refuse = false;
  const auto refusing = [](uint64_t, const std::function<void()> &) {
    return metal::AllocationResult(metal::AllocationFailure::HostPressure);
  };
  require(pool.grow(refusing).failure == metal::AllocationFailure::HostPressure && cache.stats().bytes == 3 * extent,
          "a refused growth under a passed admission changed the cache");
  require(static_cast<bool>(pool.grow(test::admitAll)) && cache.stats().bytes == 4 * extent &&
              !pool.state().growUnitBytes && static_cast<bool>(pool.grow(test::admitAll)) &&
              cache.stats().bytes == 4 * extent,
          "the pool grew past its target");
  // Half the blocks are used again, the others evicted as ghosts and claimed again.
  cache.releaseLane(1);
  cache.releaseLane(2);
  require(pool.release(UINT64_MAX) == 3 * extent && cache.stats().bytes == extent && !pool.state().releaseUnitBytes,
          "everything above the floor did not go at once");
  std::vector<KvPageSource> first(256), second(256);
  for (uint32_t page = 0; page < 256; ++page) {
    first[page] = {1 + page, copyOf(layout)};
    second[page] = {1001 + page, copyOf(layout)};
  }
  const struct {
    const std::vector<KvPageSource> &pages;
    uint32_t first, end;
  } turns[] = {{first, 0, 256}, {first, 0, 128}, {second, 0, 128}, {first, 128, 256}};
  for (const auto &turn : turns) {
    const auto stats = std::make_shared<KvReadStats>();
    static_cast<void>(resolve(backend, cache, 0, {sourcesOf(turn.pages)}, {blocksOf(turn.first, turn.end)}, stats));
    cache.mergeStats(*stats);
  }
  require(static_cast<bool>(pool.grow(test::admitAll)) && static_cast<bool>(pool.grow(test::admitAll)) &&
              pool.state().releaseUnitBytes == extent && pool.release(1) == extent &&
              cache.stats().bytes == 2 * extent,
          "a release of one unit did not give back an extent");
  // Without lanes nothing reads the extents left: they cost only their rebuild, and the floor is nothing.
  cache.releaseLane(0);
  state = pool.state();
  require(state.rebuildOnly && !state.floorBytes && state.releaseUnitBytes == extent,
          "the extents no lane reads are not a pool unit that costs only its rebuild");
  // A Start may take those extents, so a lane that waits lacks the whole floor, though reserveLane() allocates nothing.
  allocated = 0;
  require(cache.lanesShortfallBytes(1) == extent && cache.reserveLane(0).granted() && !allocated,
          "a waiting lane's floor counted on extents a Start may take");
  require(!cache.floorBytes(0) && cache.floorBytes(1) == extent && cache.floorBytes(3) == 2 * extent,
          "the floors of 0, 1 and 3 lanes are not 0, 1 and 2 extents");
  std::cout << "kv_block_cache_test: shortfall, admitted growth and the pool PASS\n";
}

// No lane reads above its floor then.
void aTargetAtTheFloorsIsRebuildOnly(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  const uint64_t extent = extentBytes(layout);
  KvBlockCache cache = makeCache(backend, layout, 1);
  model::HotBlocksPool pool(cache);
  require(cache.reserveLane(0).granted() && cache.reserveLane(1).granted() && cache.stats().bytes == 2 * extent,
          "two lanes' floors are not two extents");
  model::PoolState state = pool.state();
  require(state.rebuildOnly && !state.releaseUnitBytes && state.floorBytes == 2 * extent,
          "the floors at a target no larger are not rebuild-only, or gave a unit");
  cache.releaseLane(1);
  state = pool.state();
  require(state.rebuildOnly && state.releaseUnitBytes == extent && state.floorBytes == extent &&
              cache.floorBytes(1) == extent,
          "the extent a released floor left at a target no larger is not rebuild-only");
  require(cache.lanesShortfallBytes(1) == extent && cache.reserveLane(1).granted() &&
              cache.stats().bytes == 2 * extent,
          "a waiting lane's floor counted on the extent a Start may take");
  std::cout << "kv_block_cache_test: a target at the floors PASS\n";
}

void failsTheLanesOfUnreadBlocks(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  KvBlockCache cache = makeCache(backend, layout, 2);
  require(cache.reserveLane(0).granted() && cache.reserveLane(1).granted(), "the floors were refused");
  std::vector<KvPageSource> pages(8);
  std::vector<std::shared_ptr<TestKvCopy>> copies;
  for (uint32_t page = 0; page < pages.size(); ++page) {
    copies.push_back(copyOf(layout));
    pages[page] = {1 + page, copies.back()};
  }
  const Lanes lanes{sourcesOf(pages), sourcesOf(pages)};
  copies[5]->failAll = true;
  // A transient error: the read is tried once more.
  copies[3]->failNext = 1;
  auto stats = std::make_shared<KvReadStats>();
  static_cast<void>(resolve(backend, cache, 0, lanes, {blocksOf(0, 8), blocksOf(4, 6)}, stats));
  require(stats->misses == 64 && stats->readFailures == kPlaces, "a page's failed reads are not counted");
  const std::vector<KvReadFailure> failures = cache.takeFailures();
  require(failures.size() == 2 * kPlaces && std::ranges::count(failures, KvReadFailure{0, 6}) == kPlaces &&
              std::ranges::count(failures, KvReadFailure{1, 6}) == kPlaces,
          "a block that could not be read did not fail each lane that listed it");
  require(cache.takeFailures().empty(), "failures were taken twice");
  // Their slots were freed, so the next resolve reads them again.
  copies[5]->failAll = false;
  auto again = std::make_shared<KvReadStats>();
  static_cast<void>(resolve(backend, cache, 0, lanes, {blocksOf(0, 8), {}}, again));
  require(again->misses == kPlaces && again->hits == 56 && cache.takeFailures().empty(),
          "a block that could not be read was not read again");
  std::cout << "kv_block_cache_test: read failures PASS\n";
}

// Its tokens of each tensor, head by head: keys, key scales, values, value scales.
template <typename T>
std::vector<std::byte> recordOf(const test::AttentionFixture &fixture, uint32_t lane, uint32_t block) {
  constexpr bool scaled = std::is_same_v<T, int8_t>;
  constexpr uint32_t tokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  const uint32_t heads = fixture.plan().shape.kvHeads, dimensions = fixture.plan().shape.headDimension;
  const uint32_t first = block * tokens;
  std::vector<std::byte> record;
  const auto append = [&](const void *data, size_t bytes) {
    const auto *from = static_cast<const std::byte *>(data);
    record.insert(record.end(), from, from + bytes);
  };
  for (uint32_t head = 0; head < heads; ++head)
    append(fixture.keyOf<T>(lane, head, first, 0), tokens * dimensions * sizeof(T));
  if (scaled)
    for (uint32_t head = 0; head < heads; ++head)
      append(fixture.scale(lane, SPLASH_KV_KEY_SCALES, head, first), tokens * sizeof(float));
  for (uint32_t head = 0; head < heads; ++head)
    append(fixture.valueOf<T>(lane, head, first, 0), tokens * dimensions * sizeof(T));
  if (scaled)
    for (uint32_t head = 0; head < heads; ++head)
      append(fixture.scale(lane, SPLASH_KV_VALUE_SCALES, head, first), tokens * sizeof(float));
  return record;
}

template <typename T> void overwrite(const test::AttentionFixture &fixture, uint32_t lane, uint32_t page) {
  for (uint32_t token = page * kv::kPageTokens; token < (page + 1) * kv::kPageTokens; ++token)
    for (uint32_t head = 0; head < fixture.plan().shape.kvHeads; ++head) {
      for (uint32_t dimension = 0; dimension < fixture.plan().shape.headDimension; ++dimension) {
        std::memset(fixture.keyOf<T>(lane, head, token, dimension), 0x5a, sizeof(T));
        std::memset(fixture.valueOf<T>(lane, head, token, dimension), 0x5a, sizeof(T));
      }
      if constexpr (std::is_same_v<T, int8_t>)
        for (const uint32_t tensor : {SPLASH_KV_KEY_SCALES, SPLASH_KV_VALUE_SCALES})
          *fixture.scale(lane, tensor, head, token) = 1e6f;
    }
}

// Each lane takes `cap` rows' lists after the lanes before it.
template <typename T>
void attendsThroughLocations(MetalBackend &backend, kv::Format format, uint32_t rows, uint32_t cap) {
  using Tensor = test::AttentionFixturePlan::Tensor;
  constexpr uint32_t kQueryHeads = 24, kLayer = 1, kTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  const uint32_t laneLists = kv::attentionLists(cap, kv::kAttentionListRows);
  const kv::Layout layout = layoutOf(format);
  const test::AttentionShape shape{kQueryHeads, layout.kvHeads, layout.headDimension, format, true};
  const test::AttentionFixturePlan::Histories histories{1503, 1219};
  constexpr uint32_t lanes = 2;
  kv::Layout attended = layout;
  attended.attentionLayers = 1;
  attended.indexDimension = 0;
  const test::AttentionFixturePlan plan = test::AttentionFixturePlan::make(
      shape, lanes, rows, histories,
      ops::PagedAttention::workspace(lanes * kv::kAttentionMaximumSplits, kQueryHeads, attended),
      {.poolLayers = layout.attentionLayers, .layer = kLayer, .extentPages = kExtentPages});
  test::AttentionFixture fixture(backend, plan, "kv-block-cache-test");
  fixture.fill();
  const auto chunks = fixture.sequences();
  const ops::AttentionPlan verify =
      ops::PagedAttention::plan(std::span(chunks).first(lanes), kQueryHeads, plan.layout(),
                                test::onCores(ops::kApple10Attention, 32),
                                ops::Int8Activations::On, fixture.workspace(), ops::StepKind::Decode);
  // Lane 0 every other block and its own; lane 1 blocks 1, 2 and 5 of each page, so that a read passes over records.
  const uint32_t visible = std::max(histories[0], histories[1]) + rows, words = visible / kTokens / 32 + 1;
  const MetalBuffer masks = test::sharedBuffer(backend, uint64_t{lanes} * rows * words * sizeof(uint32_t));
  std::memset(masks.contents(), 0, masks.sizeBytes());
  std::vector<ops::BlockListRows> sequences;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    for (uint32_t row = 0; row < rows; ++row) {
      uint32_t *bits = static_cast<uint32_t *>(masks.contents()) + (uint64_t{lane} * rows + row) * words;
      const uint32_t own = (histories[lane] + row) / kTokens;
      for (uint32_t block = 0; block <= own; ++block) {
        const uint32_t place = block % kPlaces;
        if (block == own || (lane ? place == 1 || place == 2 || place == 5 : (block + row) % 2 == 0))
          bits[block / 32] |= 1u << (block % 32);
      }
    }
    sequences.push_back({lane, cap, histories[lane], lane * laneLists});
  }
  // A count the lists leave unwritten names entries past every page.
  const uint32_t stride = visible / kTokens + 1, lists = lanes * laneLists;
  const ops::AttentionBlocks blocks{test::sharedBuffer(backend, uint64_t{lists} * stride * sizeof(uint32_t)),
                                    test::sharedBuffer(backend, lists * sizeof(uint32_t)), stride, 0};
  const auto attend = [&](KvBlockCache *cache, const Lanes &sources, const std::shared_ptr<KvReadStats> &stats) {
    std::memset(blocks.lists.contents(), 0xff, blocks.lists.sizeBytes());
    std::memset(blocks.counts.contents(), 0xff, blocks.counts.sizeBytes());
    metal::CommandGraph graph;
    ops::PagedAttention::addBlockLists(graph, masks, words, sequences, fixture.rows(), blocks);
    const MetalBuffer locations = test::sharedBuffer(backend, uint64_t{lists} * stride * sizeof(uint32_t));
    fixture.addGraph(graph, verify,
                     cache ? cache->addResolve(graph, kLayer, sources, blocks, laneLists, locations, stats) : blocks,
                     laneLists);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const auto *output = static_cast<const uint16_t *>(fixture.buffer(Tensor::Output).contents());
    return std::vector<uint16_t>(output, output + fixture.buffer(Tensor::Output).sizeBytes() / sizeof(uint16_t));
  };
  const std::vector<uint16_t> resident = attend(nullptr, {}, nullptr);
  // The cache first read other copies of the same blocks, so only the copy's key tells them apart.
  const kv::SlotFormat slots(layout);
  KvBlockCache cache = makeCache(backend, layout, 2);
  require(cache.reserveLane(0).granted() && cache.reserveLane(1).granted(), "the floors were refused");
  Lanes sources, earlier;
  uint32_t indexed = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    std::vector<KvPageSource> pages(plan.pages[lane]), stale(plan.pages[lane]);
    for (uint32_t page = 0; page < histories[lane] / kv::kPageTokens; ++page) {
      if (page % 3 == 0) continue;
      std::vector<std::byte> payload(slots.payloadBytes());
      for (uint32_t place = 0; place < kPlaces; ++place) {
        const std::vector<std::byte> record = recordOf<T>(fixture, lane, page * kPlaces + place);
        const kv::SlotRange range = slots.recordRange(kLayer, place);
        require(record.size() == range.bytes, "a block's record has another size than its format's");
        std::ranges::copy(record, payload.begin() + range.offset);
      }
      pages[page] = {1 + lane * 1000 + page, std::make_shared<TestKvCopy>(std::move(payload))};
      stale[page] = {pages[page].block, copyOf(layout)};
      overwrite<T>(fixture, lane, page);
      ++indexed;
    }
    sources.push_back(sourcesOf(pages));
    earlier.push_back(sourcesOf(stale));
  }
  auto read = std::make_shared<KvReadStats>();
  require(attend(&cache, earlier, read) != resident, "attention through other copies' bytes did not differ");
  auto stats = std::make_shared<KvReadStats>();
  require(attend(&cache, sources, stats) == resident, "attention through the resolve's locations differs");
  // A block that two of a lane's lists hold is read once, the second a hit.
  require(stats->misses == read->misses && stats->hits == read->hits,
          "the resolve found blocks of the copies before");
  auto again = std::make_shared<KvReadStats>();
  require(attend(&cache, sources, again) == resident && again->hits == stats->misses + stats->hits &&
              !again->misses,
          "attention through cached blocks differs");
  require(stats->misses > indexed && stats->paged && cache.takeFailures().empty(),
          "the located attention read no block or left none to the page table");
  std::cout << "kv_block_cache_test: located attention " << kv::formatName(format) << ", lanes of " << rows
            << " rows at a cap of " << cap << ", " << stats->misses << " blocks read, " << stats->paged
            << " paged PASS\n";
}

// Extracts block `place` of `page` at `layer` in kv::SlotFormat record order for any spillable format.
std::vector<std::byte> recordOfPage(const test::AttentionFixture &fixture, uint32_t lane, uint32_t page,
                                    uint32_t place) {
  const uint32_t physical = fixture.page(lane, page * kv::kPageTokens);
  const auto spans = fixture.pool().layerSpans(physical, fixture.plan().geometry.layer);
  const uint32_t heads = fixture.plan().shape.kvHeads;
  std::vector<std::byte> record;
  for (const std::span<std::byte> slab : spans) {
    if (slab.empty()) continue;
    const uint64_t run = slab.size() / (uint64_t{heads} * kPlaces);
    for (uint32_t head = 0; head < heads; ++head) {
      const auto piece = slab.subspan((uint64_t{head} * kPlaces + place) * run, run);
      record.insert(record.end(), piece.begin(), piece.end());
    }
  }
  return record;
}

void overwriteLayerPage(const test::AttentionFixture &fixture, uint32_t lane, uint32_t page) {
  const uint32_t physical = fixture.page(lane, page * kv::kPageTokens);
  for (const std::span<std::byte> slab : fixture.pool().layerSpans(physical, fixture.plan().geometry.layer))
    std::ranges::fill(slab, std::byte{0x5a});
}

std::shared_ptr<TestKvCopy> pageCopyOf(const test::AttentionFixture &fixture, const kv::SlotFormat &slots,
                                       uint32_t lane, uint32_t page) {
  const uint32_t layer = fixture.plan().geometry.layer;
  std::vector<std::byte> payload(slots.payloadBytes());
  for (uint32_t place = 0; place < kPlaces; ++place) {
    const std::vector<std::byte> record = recordOfPage(fixture, lane, page, place);
    const kv::SlotRange range = slots.recordRange(layer, place);
    require(record.size() == range.bytes, "a block's record has another size than its format's");
    std::ranges::copy(record, payload.begin() + range.offset);
  }
  return std::make_shared<TestKvCopy>(std::move(payload));
}

// Short spilled prefill continuations (1..64 rows) resolved in 16-row windows match both Resident KV and
// KvHistoryStream bit for bit, including last-row mode and partial warm-cache hits.
void attendsWindowedPrefillParity(MetalBackend &backend, kv::Format format, uint32_t queryHeads, uint32_t rows,
                                  bool lastRows, bool chunkPlan, ops::Int8Activations int8 = ops::Int8Activations::On) {
  using Tensor = test::AttentionFixturePlan::Tensor;
  constexpr uint32_t kLayer = 1, kTokens = SPLASH_ATTENTION_BLOCK_TOKENS, kWindowRows = SPLASH_TARGET_VERIFY_ROWS;
  constexpr uint32_t kHistory = 2307;
  const kv::Layout layout = layoutOf(format);
  const test::AttentionShape shape{queryHeads, layout.kvHeads, layout.headDimension, format, true};
  kv::Layout attended = layout;
  attended.attentionLayers = 1;
  attended.indexDimension = 0;
  const test::AttentionFixturePlan plan = test::AttentionFixturePlan::make(
      shape, 1, rows, {kHistory},
      ops::PagedAttention::workspace(4 * ops::kAttentionSequenceSplits, queryHeads, attended),
      {.poolLayers = layout.attentionLayers, .layer = kLayer, .extentPages = kExtentPages});
  test::AttentionFixture fixture(backend, plan, "kv-block-cache-windowed-prefill");
  fixture.fill();
  const auto chunks = fixture.sequences();
  ops::AttentionCalibration calibration = test::onCores(ops::kApple10Attention, 32);
  if (!chunkPlan) {
    calibration.chunkPart.reset();
    calibration.chunkListPart.reset();
  }
  const ops::AttentionPlan whole = ops::PagedAttention::plan(
      std::span(chunks).first(1), queryHeads, plan.layout(), calibration, int8, fixture.workspace(),
      ops::StepKind::Prefill, {.selectedBlocks = kSelectedBlocks});
  require(whole.chunk == chunkPlan, "windowed prefill plan did not pick the requested chunk mode");
  const uint32_t listRows = whole.sequences()[0].listRows;
  const uint32_t totalLists = kv::attentionLists(rows, listRows);
  const uint32_t visible = kHistory + rows, words = visible / kTokens / 32 + 1;
  const uint32_t stride = kv::attentionListStride(kSelectedBlocks, listRows);
  const MetalBuffer masks = test::sharedBuffer(backend, uint64_t{rows} * words * sizeof(uint32_t));
  std::memset(masks.contents(), 0, masks.sizeBytes());
  for (uint32_t row = 0; row < rows; ++row) {
    uint32_t *bits = static_cast<uint32_t *>(masks.contents()) + uint64_t{row} * words;
    const uint32_t own = (kHistory + row) / kTokens;
    bits[own / 32] |= 1u << (own % 32);
    for (uint32_t k = 0; k < kSelectedBlocks; ++k) {
      const uint32_t block = (k * 9 + row * 3) % own;
      bits[block / 32] |= 1u << (block % 32);
    }
  }
  const ops::AttentionBlocks blocks{test::sharedBuffer(backend, uint64_t{totalLists} * stride * sizeof(uint32_t)),
                                    test::sharedBuffer(backend, totalLists * sizeof(uint32_t)), stride, 0, {}, {}, {},
                                    listRows};
  const std::array<ops::BlockListRows, 1> blockSeq{{{0, rows, kHistory, 0}}};
  const uint32_t outputElems = (lastRows ? 1u : rows) * queryHeads * layout.headDimension;
  const ops::AttentionOutputRows outRows{fixture.buffer(Tensor::Packed), fixture.buffer(Tensor::Output),
                                         lastRows ? ops::AttentionOutput::Last : ops::AttentionOutput::Every};
  const auto runUnwindowed = [&](const ops::LaneTable &tables, SplashKvLayer kvLayer) {
    std::memset(fixture.buffer(Tensor::Output).contents(), 0xaa, fixture.buffer(Tensor::Output).sizeBytes());
    metal::CommandGraph graph;
    ops::PagedAttention::addBlockLists(graph, masks, words, blockSeq, fixture.rows(), blocks);
    const std::array<ops::AttentionHistory, 1> histories{{{kvLayer, blocks}}};
    const ops::AttentionPlan active = lastRows ? ops::PagedAttention::lastTiles(whole) : whole;
    static_cast<void>(ops::PagedAttention::addAttention(
        graph, active, fixture.buffer(Tensor::Queries), fixture.buffer(Tensor::Partials),
        fixture.buffer(Tensor::Statistics), std::span(chunks).first(1), tables, histories, fixture.rows(), outRows));
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const auto *out = static_cast<const uint16_t *>(fixture.buffer(Tensor::Output).contents());
    return std::vector<uint16_t>(out, out + outputElems);
  };
  const std::vector<uint16_t> resident = runUnwindowed(fixture.pageTables(), fixture.pool().layer(kLayer));

  // Spill two thirds of history pages and corrupt them in the pool so only cache/staging reads can match.
  const kv::SlotFormat slots(layout);
  std::vector<KvPageSource> pages(plan.pages[0]);
  const uint32_t historyPages = kHistory / kv::kPageTokens;
  for (uint32_t page = 0; page < historyPages; ++page) {
    if (page % 3 == 0) continue;
    pages[page] = {1000 + page, pageCopyOf(fixture, slots, 0, page)};
    overwriteLayerPage(fixture, 0, page);
    static_cast<SplashKvPage *>((*fixture.pageTables())[0].contents())[page] = SPLASH_KV_PAGE_ABSENT;
  }
  const std::shared_ptr<const KvPageSources> sources = sourcesOf(pages);

  // Reference 2: KvHistoryStream staged prefill over the same spilled pages.
  model::KvHistoryStream stream(backend, test::admitAll, layout, kExtentPages,
                                std::make_shared<model::SsdReaders>(8), slots, 2);
  require(stream.reserve(plan.pages[0]).granted(), "history stream staging refused");
  std::vector<SplashKvLayer> poolLayers(layout.attentionLayers);
  for (uint32_t l = 0; l < layout.attentionLayers; ++l) poolLayers[l] = fixture.pool().layer(l);
  const std::vector<uint16_t> streamed = [&] {
    std::memset(fixture.buffer(Tensor::Output).contents(), 0xbb, fixture.buffer(Tensor::Output).sizeBytes());
    metal::CommandGraph graph;
    ops::PagedAttention::addBlockLists(graph, masks, words, blockSeq, fixture.rows(), blocks);
    model::SpilledKvReads reads(stream, 0, sources, plan.pages[0], (*fixture.pageTables())[0], poolLayers,
                                {kLayer, kLayer + 1});
    const model::PrefillKv kv = reads.prefill(graph, kLayer, 0, historyPages, plan.pages[0] - historyPages,
                                              {(*fixture.pageTables())[0], poolLayers[kLayer]}, blocks, totalLists);
    const std::array<ops::AttentionHistory, 1> histories{{{kv.kv, blocks}}};
    const ops::AttentionPlan active = lastRows ? ops::PagedAttention::lastTiles(whole) : whole;
    static_cast<void>(ops::PagedAttention::addAttention(
        graph, active, fixture.buffer(Tensor::Queries), fixture.buffer(Tensor::Partials),
        fixture.buffer(Tensor::Statistics), std::span(chunks).first(1), ops::laneTable({std::array{kv.table}}),
        histories, fixture.rows(), outRows));
    reads.layerEnd(graph, kLayer);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    reads.end();
    require(reads.failures().empty(), "history stream read failed");
    const auto *out = static_cast<const uint16_t *>(fixture.buffer(Tensor::Output).contents());
    return std::vector<uint16_t>(out, out + outputElems);
  }();
  require(streamed == resident, "KvHistoryStream reference differed from Resident KV");

  // Windowed located prefill through KvBlockCache reusing one 16-row locations buffer.
  KvBlockCache cache = makeCache(backend, layout, 2);
  require(cache.reserveLane(0).granted(), "hot block cache floor refused");
  const uint32_t locCapacity =
      kv::attentionLists(kWindowRows, kv::kAttentionListRows) * kv::attentionListStride(kSelectedBlocks);
  const MetalBuffer locations = test::sharedBuffer(backend, uint64_t{locCapacity} * sizeof(uint32_t));
  const auto runWindowed = [&] {
    std::memset(fixture.buffer(Tensor::Output).contents(), 0xcc, fixture.buffer(Tensor::Output).sizeBytes());
    metal::CommandGraph graph;
    ops::PagedAttention::addBlockLists(graph, masks, words, blockSeq, fixture.rows(), blocks);
    model::SpilledKvReads reads(cache, 0, sources, locations);
    require(reads.locatedSequence() == std::optional<uint32_t>{0}, "locatedSequence did not match");
    const uint32_t beginRow = lastRows ? kv::rowsBeforeLastTile(rows) : 0;
    for (uint32_t firstRow = beginRow; firstRow < rows; firstRow += kWindowRows) {
      const uint32_t windowRows = std::min(kWindowRows, rows - firstRow);
      const uint32_t listOffset = firstRow / listRows;
      const uint32_t listCount = kv::attentionLists(windowRows, listRows);
      ops::AttentionBlocks windowBlocks = blocks;
      windowBlocks.lists = backend.view(blocks.lists, uint64_t{listOffset} * stride * sizeof(uint32_t),
                                        uint64_t{listCount} * stride * sizeof(uint32_t));
      windowBlocks.counts =
          backend.view(blocks.counts, uint64_t{listOffset} * sizeof(uint32_t), uint64_t{listCount} * sizeof(uint32_t));
      windowBlocks.list = 0;
      const std::array<ops::AttentionHistory, 1> histories{
          {{poolLayers[kLayer], reads.locatePrefill(graph, kLayer, windowBlocks, listCount)}}};
      static_cast<void>(ops::PagedAttention::addAttention(
          graph, ops::PagedAttention::rowWindow(whole, 0, firstRow, windowRows, lastRows, true),
          fixture.buffer(Tensor::Queries), fixture.buffer(Tensor::Partials), fixture.buffer(Tensor::Statistics),
          std::span(chunks).first(1), fixture.pageTables(), histories, fixture.rows(), outRows));
    }
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    reads.end();
    require(reads.failures().empty(), "windowed located prefill reported failures");
    const auto *out = static_cast<const uint16_t *>(fixture.buffer(Tensor::Output).contents());
    return std::vector<uint16_t>(out, out + outputElems);
  };
  const uint64_t coldBefore = cache.stats().reads.misses;
  const std::vector<uint16_t> locatedCold = runWindowed();
  const uint64_t coldMisses = cache.stats().reads.misses - coldBefore;
  require(coldMisses > 0 && locatedCold == resident && locatedCold == streamed,
          "cold windowed located prefill differed from Resident/KvHistoryStream");
  // Second turn hits the warm cache completely with zero additional SSD reads and exact parity.
  const uint64_t warmHitsBefore = cache.stats().reads.hits, warmMissesBefore = cache.stats().reads.misses;
  const std::vector<uint16_t> locatedWarm = runWindowed();
  require(locatedWarm == resident && cache.stats().reads.misses == warmMissesBefore &&
              cache.stats().reads.hits > warmHitsBefore,
          "warm windowed located prefill missed cached blocks or differed");
  std::cout << "kv_block_cache_test: windowed prefill " << kv::formatName(format) << " q=" << queryHeads
            << " rows=" << rows << (lastRows ? " last" : "") << (chunkPlan ? " chunk" : " tiled")
            << " misses=" << coldMisses << " PASS\n";
}

// 64 rows across 4 windows whose disjoint spilled blocks exceed a 1-extent cache's total slots (2,048).
void attendsWindowedPrefillOverCapacity(MetalBackend &backend, bool chunkPlan) {
  using Tensor = test::AttentionFixturePlan::Tensor;
  constexpr uint32_t kLayer = 1, kTokens = SPLASH_ATTENTION_BLOCK_TOKENS, kWindowRows = SPLASH_TARGET_VERIFY_ROWS;
  constexpr uint32_t kRows = 64, kQueryHeads = 16, kHistoryPages = 320, kHistory = kHistoryPages * kv::kPageTokens;
  // 4 windows x 600 disjoint spilled blocks = 2,400 unique blocks > kExtentSlots (2,048).
  constexpr uint32_t kDisjointPerWindow = 600;
  const kv::Layout layout = layoutOf(kv::Format::Nvfp4);
  const test::AttentionShape shape{kQueryHeads, layout.kvHeads, layout.headDimension, kv::Format::Nvfp4, true};
  kv::Layout attended = layout;
  attended.attentionLayers = 1;
  attended.indexDimension = 0;
  const test::AttentionFixturePlan plan = test::AttentionFixturePlan::make(
      shape, 1, kRows, {kHistory},
      ops::PagedAttention::workspace(4 * ops::kAttentionSequenceSplits, kQueryHeads, attended),
      {.poolLayers = layout.attentionLayers, .layer = kLayer, .extentPages = kExtentPages});
  test::AttentionFixture fixture(backend, plan, "kv-block-cache-over-capacity");
  fixture.fill();
  const auto chunks = fixture.sequences();
  ops::AttentionCalibration calibration = test::onCores(ops::kApple10Attention, 32);
  if (!chunkPlan) {
    calibration.chunkPart.reset();
    calibration.chunkListPart.reset();
  }
  const ops::AttentionPlan whole = ops::PagedAttention::plan(
      std::span(chunks).first(1), kQueryHeads, plan.layout(), calibration, ops::Int8Activations::On,
      fixture.workspace(), ops::StepKind::Prefill, {.selectedBlocks = kSelectedBlocks});
  const uint32_t listRows = whole.sequences()[0].listRows;
  const uint32_t totalLists = kv::attentionLists(kRows, listRows);
  const uint32_t visible = kHistory + kRows, words = visible / kTokens / 32 + 1;
  // Each 16-row window selects 600 disjoint spilled blocks (150 per 4-row list, < stride = 261).
  const uint32_t stride = kv::attentionListStride(kSelectedBlocks, listRows);
  const MetalBuffer masks = test::sharedBuffer(backend, uint64_t{kRows} * words * sizeof(uint32_t));
  std::memset(masks.contents(), 0, masks.sizeBytes());
  for (uint32_t row = 0; row < kRows; ++row) {
    uint32_t *bits = static_cast<uint32_t *>(masks.contents()) + uint64_t{row} * words;
    const uint32_t window = row / kWindowRows;
    const uint32_t inWindowList = (row % kWindowRows) / listRows;
    const uint32_t baseBlock = window * kDisjointPerWindow + inWindowList * 150;
    for (uint32_t k = 0; k < 40; ++k) {
      const uint32_t block = baseBlock + (row % listRows) * 37 + k;
      bits[block / 32] |= 1u << (block % 32);
    }
    const uint32_t own = (kHistory + row) / kTokens;
    bits[own / 32] |= 1u << (own % 32);
  }
  const ops::AttentionBlocks blocks{test::sharedBuffer(backend, uint64_t{totalLists} * stride * sizeof(uint32_t)),
                                    test::sharedBuffer(backend, totalLists * sizeof(uint32_t)), stride, 0, {}, {}, {},
                                    listRows};
  const std::array<ops::BlockListRows, 1> blockSeq{{{0, kRows, kHistory, 0}}};
  const ops::AttentionOutputRows outRows{fixture.buffer(Tensor::Packed), fixture.buffer(Tensor::Output),
                                         ops::AttentionOutput::Every};
  const std::vector<uint16_t> resident = [&] {
    metal::CommandGraph graph;
    ops::PagedAttention::addBlockLists(graph, masks, words, blockSeq, fixture.rows(), blocks);
    const std::array<ops::AttentionHistory, 1> histories{{{fixture.pool().layer(kLayer), blocks}}};
    static_cast<void>(ops::PagedAttention::addAttention(
        graph, whole, fixture.buffer(Tensor::Queries), fixture.buffer(Tensor::Partials),
        fixture.buffer(Tensor::Statistics), std::span(chunks).first(1), fixture.pageTables(), histories,
        fixture.rows(), outRows));
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const auto *out = static_cast<const uint16_t *>(fixture.buffer(Tensor::Output).contents());
    return std::vector<uint16_t>(out, out + kRows * kQueryHeads * layout.headDimension);
  }();
  const kv::SlotFormat slots(layout);
  std::vector<KvPageSource> pages(plan.pages[0]);
  for (uint32_t page = 0; page < kHistoryPages; ++page) {
    pages[page] = {5000 + page, pageCopyOf(fixture, slots, 0, page)};
    overwriteLayerPage(fixture, 0, page);
    static_cast<SplashKvPage *>((*fixture.pageTables())[0].contents())[page] = SPLASH_KV_PAGE_ABSENT;
  }
  const std::shared_ptr<const KvPageSources> sources = sourcesOf(pages);
  // 1-extent cache holds exactly kExtentSlots = 2,048 blocks, fewer than the 2,400 disjoint blocks across 4 windows.
  KvBlockCache cache = makeCache(backend, layout, 1);
  require(cache.reserveLane(0).granted() && cache.stats().slotsPerLayer == kExtentSlots,
          "over-capacity stress did not start with a 1-extent cache");
  const MetalBuffer locations =
      test::sharedBuffer(backend, uint64_t{kv::attentionLists(kWindowRows, listRows)} * stride * sizeof(uint32_t));
  std::memset(fixture.buffer(Tensor::Output).contents(), 0xdd, fixture.buffer(Tensor::Output).sizeBytes());
  metal::CommandGraph graph;
  ops::PagedAttention::addBlockLists(graph, masks, words, blockSeq, fixture.rows(), blocks);
  model::SpilledKvReads reads(cache, 0, sources, locations);
  for (uint32_t firstRow = 0; firstRow < kRows; firstRow += kWindowRows) {
    const uint32_t listOffset = firstRow / listRows;
    const uint32_t listCount = kv::attentionLists(kWindowRows, listRows);
    ops::AttentionBlocks windowBlocks = blocks;
    windowBlocks.lists = backend.view(blocks.lists, uint64_t{listOffset} * stride * sizeof(uint32_t),
                                      uint64_t{listCount} * stride * sizeof(uint32_t));
    windowBlocks.counts =
        backend.view(blocks.counts, uint64_t{listOffset} * sizeof(uint32_t), uint64_t{listCount} * sizeof(uint32_t));
    windowBlocks.list = 0;
    const std::array<ops::AttentionHistory, 1> histories{
        {{fixture.pool().layer(kLayer), reads.locatePrefill(graph, kLayer, windowBlocks, listCount)}}};
    static_cast<void>(ops::PagedAttention::addAttention(
        graph, ops::PagedAttention::rowWindow(whole, 0, firstRow, kWindowRows, false, true),
        fixture.buffer(Tensor::Queries), fixture.buffer(Tensor::Partials), fixture.buffer(Tensor::Statistics),
        std::span(chunks).first(1), fixture.pageTables(), histories, fixture.rows(), outRows));
  }
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  reads.end();
  const auto *out = static_cast<const uint16_t *>(fixture.buffer(Tensor::Output).contents());
  const std::vector<uint16_t> located(out, out + kRows * kQueryHeads * layout.headDimension);
  require(cache.stats().reads.misses > kExtentSlots && reads.failures().empty() && located == resident,
          "windowed prefill exceeding 1-extent cache capacity failed or differed from Resident KV");
  std::cout << "kv_block_cache_test: windowed over-capacity stress (" << cache.stats().reads.misses
            << " > " << kExtentSlots << " slots, " << (chunkPlan ? "chunk" : "tiled") << ") PASS\n";
}

// Located prefill maps single-lane KvBlockCache failures back to the prefill sequence index.
void spilledKvReadsLocatedPrefillFailures(MetalBackend &backend) {
  const kv::Layout layout = layoutOf(kv::Format::Int8);
  KvBlockCache cache = makeCache(backend, layout, 1);
  require(cache.reserveLane(0).granted(), "floor refused");
  std::vector<KvPageSource> pages(4);
  std::vector<std::shared_ptr<TestKvCopy>> copies;
  for (uint32_t page = 0; page < pages.size(); ++page) {
    copies.push_back(copyOf(layout));
    pages[page] = {10 + page, copies.back()};
  }
  copies[2]->failAll = true;
  const std::shared_ptr<const KvPageSources> sources = sourcesOf(pages);
  constexpr uint32_t kRows = kv::kAttentionListRows, kStride = 32, kWords = 2, kLaneLists = SPLASH_SPARSE_PARTS;
  const MetalBuffer masks = test::sharedBuffer(backend, kRows * kWords * sizeof(uint32_t)),
                    lists = test::sharedBuffer(backend, kLaneLists * kStride * sizeof(uint32_t)),
                    counts = test::sharedBuffer(backend, kLaneLists * sizeof(uint32_t)),
                    locations = test::sharedBuffer(backend, kLaneLists * kStride * sizeof(uint32_t)),
                    rowLayout = test::sharedBuffer(backend, sizeof(SplashLaneRows));
  std::memset(masks.contents(), 0, masks.sizeBytes());
  for (uint32_t row = 0; row < kRows; ++row)
    static_cast<uint32_t *>(masks.contents())[row * kWords] = 0x00ff0000u; // page 2's 8 blocks
  static_cast<SplashLaneRows *>(rowLayout.contents())[0] = {0, kRows};
  const ops::AttentionBlocks blocks{lists, counts, kStride, 0};
  const std::array<ops::BlockListRows, 1> seq{{{0, kRows, 128, 0}}};
  metal::CommandGraph graph;
  ops::PagedAttention::addBlockLists(graph, masks, kWords, seq, {rowLayout, kRows}, blocks);
  model::SpilledKvReads reads(cache, 2, sources, locations);
  require(reads.locatedSequence() == std::optional<uint32_t>{2}, "locatedSequence mismatch");
  rejects([&] { static_cast<void>(reads.verify(graph, 0, blocks, 1)); },
          "only a decode command's reads of spilled K/V resolve blocks", "verify accepted located prefill reads");
  static_cast<void>(reads.locatePrefill(graph, 0, blocks, 1));
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  reads.end();
  require(reads.failures().size() == kPlaces &&
              std::ranges::all_of(reads.failures(),
                                  [](KvReadFailure f) { return f.lane == 2 && f.block == 12; }),
          "located prefill did not remap cache failure lanes to the prefill sequence index");
  std::cout << "kv_block_cache_test: SpilledKvReads located prefill failure remap PASS\n";
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: kv_block_cache_test METALLIB\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      resolvesEntries(backend);
      readsAPagesMissesAtOnce(backend);
      growsAndReleases(backend);
      growsAsAPool(backend);
      aTargetAtTheFloorsIsRebuildOnly(backend);
      failsTheLanesOfUnreadBlocks(backend);
      attendsThroughLocations<int8_t>(backend, kv::Format::Int8, 8, 8);
      attendsThroughLocations<int8_t>(backend, kv::Format::Int8, 12, 16);
      attendsThroughLocations<uint16_t>(backend, kv::Format::BFloat16, 12, 16);
      attendsThroughLocations<uint16_t>(backend, kv::Format::BFloat16, 5, 16);
      const bool supportsChunk = backend.capabilities().appleGpuFamily >= 10;
      for (const bool chunkPlan : {false, true}) {
        if (chunkPlan && !supportsChunk) continue;
        for (const uint32_t rows : {1u, 2u, 7u, 16u, 32u, 64u}) {
          attendsWindowedPrefillParity(backend, kv::Format::Nvfp4, 16, rows, false, chunkPlan);
          if (rows == 1 || rows == 7 || rows == 16 || rows == 64)
            attendsWindowedPrefillParity(backend, kv::Format::Nvfp4, 16, rows, true, chunkPlan);
        }
        attendsWindowedPrefillParity(backend, kv::Format::BFloat16, 16, 32, false, chunkPlan);
        attendsWindowedPrefillParity(backend, kv::Format::BFloat16, 24, 17, true, chunkPlan);
        attendsWindowedPrefillParity(backend, kv::Format::Int8, 24, 32, false, chunkPlan);
        // Int8 16x2 exercises pairs_located (q8q and q8) when chunkPlan is true.
        attendsWindowedPrefillParity(backend, kv::Format::Int8, 16, 32, false, chunkPlan, ops::Int8Activations::On);
        attendsWindowedPrefillParity(backend, kv::Format::Int8, 16, 17, true, chunkPlan, ops::Int8Activations::Off);
        attendsWindowedPrefillOverCapacity(backend, chunkPlan);
      }
      spilledKvReadsLocatedPrefillFailures(backend);
      refusesWhatItCannotPlace(argv[1]);
      std::cout << "kv_block_cache_test: PASS\n";
    } catch (const std::exception &error) {
      std::cerr << "kv_block_cache_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
  return 0;
}

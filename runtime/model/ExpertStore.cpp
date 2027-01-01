#include "model/ExpertStore.hpp"
#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"

#include "metal/abi/MoE.h"
#include "model/ExpertChunkLayout.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "model/Model.hpp"
#include "model/OqhImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SlotRecycler.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightSource.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <exception>
#include <iomanip>
#include <limits>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

// A round that stops a read-ahead waits for the pieces its readers took.
constexpr uint64_t kAheadPieceBytes = 512 << 10;
constexpr uint64_t kPrefillPieceBytes = 1 << 20;
constexpr unsigned kAheadReaders = 4;
// Rows of one staging round (Impl::cycleLoad).
constexpr uint32_t kCycleRows = 32;
// Experts an idle store reads at once, of the block that lacks the most: a chunk that goes takes a few of every block.
constexpr uint32_t kFillExperts = 8;
// From so many streamed sizes on a long chunk's guests take half its staging, and its loads twice the rounds. Files of
// 4, 6 and 8 gain by it; with two or three a store of a slot for every expert loses, as do 8K tokens on M4 and M5 Pro.
constexpr int kGuestSizes = 4;
// A load of at least this many routes per expert of a block routes nearly all of them.
constexpr uint64_t kLongChunkRoutes = 3;

enum class LoadUse : size_t { Prefill, Decode };

// One projection of an expert: native rows of rowBytes each, or, where the file stores the
// planes the GPU builds them from (storedPlanes), stored[p] bytes a row.
struct ProjectionLayout final {
  uint32_t format = 0;
  uint64_t rows = 0;
  uint64_t columns = 0;
  uint64_t rowBytes = 0;
  std::array<uint64_t, 3> planes{}; // plane0, plane1, meta
  std::array<uint64_t, 3> stored{}; // codes, scales, biases; none for native rows
  bool wholeSources = false;
  uint32_t trellisCode = 0, rotIn = 0;
  // Native rows are staged plane 0.
  [[nodiscard]] uint64_t stagedBytes(size_t p) const noexcept {
    return rows * (stored[0] ? stored[p] : p ? 0 : rowBytes);
  }
  // Each staged plane widened to whole pages plus one, so page-aligned reads of a run of
  // consecutive experts fit (Impl::Run) and every plane starts on a page.
  [[nodiscard]] uint64_t placeBytes() const noexcept {
    uint64_t bytes = 0;
    for (size_t p = 0; p < 3; ++p)
      if (stagedBytes(p)) bytes += alignUp(stagedBytes(p)) + kHostPageBytes;
    return bytes;
  }
  bool operator==(const ProjectionLayout &) const = default;
};
using ExpertLayout = std::array<ProjectionLayout, 3>; // gate, up, down

ExpertLayout expertLayout(const gguf::StreamedExperts &experts, ops::MoeShape shape) {
  const uint64_t intermediate = shape.expertIntermediateSize, hidden = shape.hiddenSize;
  const std::array<uint64_t, 3> rows{intermediate, intermediate, hidden}, columns{hidden, hidden, intermediate};
  ExpertLayout layout;
  const auto &parts = experts.trellis;
  if (std::ranges::any_of(parts, [](const auto &p) { return p.source; })) {
    // The two halves of gate_up share one read; the GPU unpacks their stripes separately.
    for (size_t z = 0; z < layout.size(); ++z) {
      const auto &part = parts[z];
      const OqhProjection *s = part.source;
      if (!s || s->experts != shape.experts || s->columns != columns[z] || part.rows != rows[z] ||
          s->rows != (z == 2 ? hidden : 2 * intermediate) || part.first != (z == 1 ? intermediate : 0) ||
          (z == 1 && s != parts[0].source) || uint64_t{s->experts} * part.rows > UINT32_MAX)
        throw std::invalid_argument("streamed oQh experts do not match the MoE shape");
      const auto d = oqhDescriptor(s->code, part.rows * s->experts, s->columns, s->experts, s->rotIn, s->rotOut);
      if (!d || d->encode() != part.descriptor.encode() || !s->words ||
          s->words->bytes != (z == 2 ? 1 : 2) * d->plane0Bytes)
        throw std::invalid_argument("streamed oQh experts have invalid planes");
      const uint64_t words = d->plane0Bytes / shape.experts;
      const uint64_t rowBytes = z == 1 ? 0 : s->words->bytes / shape.experts / rows[z];
      layout[z] = {GGUF_FMT_COUNT, rows[z], columns[z], rowBytes,
                   {words, d->plane1Bytes / shape.experts, d->metaTotalBytes / shape.experts},
                   {}, false, s->code, s->rotIn};
    }
    return layout;
  }
  // Without a gate its projection stays of no rows, planes or reads.
  for (size_t z = shape.gated() ? 0 : 1; z < layout.size(); ++z) {
    const gguf::Repack &repack = experts.projections[z];
    if (repack.format >= GGUF_FMT_COUNT || repack.rows != shape.experts * rows[z] || repack.columns != columns[z])
      throw std::invalid_argument("streamed experts do not match the MoE shape");
    const QuantFormat &format = kQuantFormats[repack.format];
    const GgufPlaneBytes planes = ggufPlaneBytes(format, rows[z], columns[z]);
    layout[z] = {repack.format, rows[z], columns[z], ggufRowBytes(format, columns[z]),
                 {planes.plane0, planes.plane1, planes.meta}, {}};
    if (const auto stored = storedPlanes(repack))
      for (size_t p = 0; p < 3; ++p) layout[z].stored[p] = (*stored)[p].rowBytes;
    layout[z].wholeSources = readsWholeSources(repack);
  }
  return layout;
}

// A size's chunks take the bytes of one chunk of all its slots (ExpertChunkLayout).
uint64_t arenaBytes(const ExpertLayout &layout, uint64_t slots) noexcept {
  uint64_t bytes = 0;
  for (const ProjectionLayout &projection : layout)
    for (const uint64_t plane : projection.planes) bytes += alignWeightOffset(slots * plane);
  return bytes;
}

// Staging, projection after projection: place p's rows of projection z start at at(p, z).
struct Places final {
  std::array<uint64_t, 3> base{}, width{};
  uint32_t count = 0;

  Places() = default;
  Places(const std::array<uint64_t, 3> &placeBytes, uint32_t places) : count(places) {
    uint64_t at = 0;
    for (size_t z = 0; z < 3; ++z) {
      base[z] = at;
      width[z] = placeBytes[z];
      at += uint64_t{places} * width[z];
    }
  }
  [[nodiscard]] uint64_t at(uint32_t place, uint32_t z) const noexcept { return base[z] + place * width[z]; }
  [[nodiscard]] uint64_t bytes() const noexcept { return base[2] + uint64_t{count} * width[2]; }
};

// What a store's blocks alone decide. sourcePlanes is 3 where any layout stages stored planes.
struct Geometry final {
  std::vector<uint32_t> layoutOf;
  std::vector<ExpertLayout> layouts;
  std::vector<uint32_t> blocks;
  std::array<uint64_t, 3> placeBytes{};
  uint32_t sourcePlanes = 1;
  // oQh signs and scales, read once at load and kept in the staging tail.
  uint64_t metadataBytes = 0;
  // A long chunk's load stages in the first chunkPlaces. The others then hold its guests, in slots of the block's size:
  // experts that its passes alone read.
  uint32_t chunkPlaces = 0;
  uint32_t guests = 0;
  // The store's sizes (Impl::Size): each layout's own, or, for shared slot sizes (ExpertStoreOptions::slotSizes),
  // groups of the streamed GGUF layouts. A group of several is one size of uniform slots, each of slotBytes[size], the
  // most a slot of any of them takes, each plane at inSlot[layout][z][p] of it. A size of one layout has slotBytes 0,
  // its planes in regions.
  std::vector<uint32_t> sizeOf;                   // per layout
  std::vector<std::vector<uint32_t>> sizeLayouts; // per size
  std::vector<uint64_t> slotBytes;                // per size
  std::vector<std::array<std::array<uint64_t, 3>, 3>> inSlot; // per layout

  // A layout of one block holds every expert, but where guests let it hold fewer.
  [[nodiscard]] bool streams(uint32_t layout) const noexcept { return blocks[layout] > 1 || guests; }
  // A size streams where its layouts do (a size of several holds streamed layouts alone).
  [[nodiscard]] bool sizeStreams(uint32_t size) const noexcept { return streams(sizeLayouts[size].front()); }
  [[nodiscard]] uint32_t sizeBlocks(uint32_t size) const noexcept {
    uint32_t count = 0;
    for (const uint32_t layout : sizeLayouts[size]) count += blocks[layout];
    return count;
  }
};

// The most experts that a cycle's rows route.
uint32_t cycleExperts(ops::MoeShape shape) noexcept {
  return static_cast<uint32_t>(std::min<uint64_t>(shape.experts, uint64_t{kCycleRows} * shape.expertsPerToken));
}
// The most rows whose routes of the next block the GPU predicts: more route most experts, whom the prompts' counts tell
// as well without a second pass of the router.
uint32_t predictingRows(ops::MoeShape shape) noexcept { return std::max(kCycleRows, shape.experts); }
// At least two places: a round of a load of more rows than kCycleRows stages one half.
Places stagingOf(const Geometry &g, ops::MoeShape shape) { return {g.placeBytes, std::max(2u, cycleExperts(shape))}; }

// The fewest slots of a streamed size: a cycle's experts, and those of a block that a long chunk's guests leave.
uint32_t leastSlots(const Geometry &g, ops::MoeShape shape) noexcept {
  return std::max(cycleExperts(shape), shape.experts - g.guests);
}

// Whether `slots` slots' planes of each projection fit in its last `count` places.
bool guestsFit(const ExpertLayout &layout, uint64_t slots, const Places &staging, uint64_t count) {
  for (size_t z = 0; z < 3; ++z) {
    uint64_t bytes = 0;
    for (const uint64_t plane : layout[z].planes) bytes += alignWeightOffset(slots * plane);
    if (bytes > count * staging.width[z]) return false;
  }
  return true;
}

// A layout's planes in a uniform slot, each aligned to kWeightFileAlignment at its place, and the bytes they take.
uint64_t uniformSlot(Geometry &g, uint32_t layout) {
  uint64_t at = 0;
  for (size_t z = 0; z < 3; ++z)
    for (size_t p = 0; p < 3; ++p) {
      g.inSlot[layout][z][p] = at;
      at += alignWeightOffset(g.layouts[layout][z].planes[p]);
    }
  return alignWeightOffset(at);
}

// The streamed GGUF layouts in at most `count` groups, each of consecutive uniform slot bytes (uniformSlot), layouts of
// equal bytes in one: those of the fewest bytes at the same slots per block, the least sum over the groups of their
// blocks times their largest slot. Ties take the fewer groups, then the earlier split. None for fewer than two such
// layouts.
std::vector<std::vector<uint32_t>> slotGroups(Geometry &g, uint32_t count) {
  struct Class final {
    uint64_t bytes = 0, blocks = 0;
    std::vector<uint32_t> layouts;
  };
  std::vector<Class> classes;
  uint32_t candidates = 0;
  for (uint32_t layout = 0; layout < g.layouts.size(); ++layout) {
    if (g.blocks[layout] < 2 || g.layouts[layout].front().trellisCode) continue;
    ++candidates;
    const uint64_t bytes = uniformSlot(g, layout);
    auto found = std::ranges::find(classes, bytes, &Class::bytes);
    if (found == classes.end()) found = classes.insert(classes.end(), Class{.bytes = bytes});
    found->blocks += g.blocks[layout];
    found->layouts.push_back(layout);
  }
  if (candidates < 2 || !count) return {};
  std::ranges::sort(classes, {}, &Class::bytes);
  // cost[n][j]: the fewest bytes of classes [0, j] in n + 1 groups, the last of them classes [from[n][j], j].
  const size_t k = classes.size(), groups = std::min<size_t>(count, k);
  std::vector<uint64_t> before(k + 1, 0); // the blocks of classes [0, j)
  for (size_t j = 0; j < k; ++j) before[j + 1] = before[j] + classes[j].blocks;
  constexpr uint64_t kNone = std::numeric_limits<uint64_t>::max();
  std::vector<std::vector<uint64_t>> cost(groups, std::vector<uint64_t>(k, kNone));
  std::vector<std::vector<size_t>> from(groups, std::vector<size_t>(k, 0));
  for (size_t n = 0; n < groups; ++n)
    for (size_t j = n; j < k; ++j)
      for (size_t i = n; i <= (n ? j : 0); ++i) {
        const uint64_t total = (n ? cost[n - 1][i - 1] : 0) + (before[j + 1] - before[i]) * classes[j].bytes;
        if (total < cost[n][j]) {
          cost[n][j] = total;
          from[n][j] = i;
        }
      }
  size_t last = 0;
  for (size_t n = 1; n < groups; ++n)
    if (cost[n][k - 1] < cost[last][k - 1]) last = n;
  std::vector<std::vector<uint32_t>> result(last + 1);
  for (size_t n = last + 1, end = k; n-- > 0; end = from[n][end - 1]) {
    for (size_t c = from[n][end - 1]; c < end; ++c)
      result[n].insert(result[n].end(), classes[c].layouts.begin(), classes[c].layouts.end());
    std::ranges::sort(result[n]);
  }
  return result;
}

// The sizes of `groups` of layouts: a group of several is one size of uniform slots, the largest slot of its layouts, at
// its first layout's place; every other layout a size of its own. Whether any size is shared.
bool setSizes(Geometry &g, const std::vector<std::vector<uint32_t>> &groups) {
  g.sizeOf.assign(g.layouts.size(), 0);
  g.sizeLayouts.clear();
  g.slotBytes.clear();
  bool shared = false;
  for (uint32_t layout = 0; layout < g.layouts.size(); ++layout) {
    const auto group = std::ranges::find_if(groups, [&](const auto &members) {
      return members.size() > 1 && std::ranges::find(members, layout) != members.end();
    });
    if (group != groups.end() && group->front() != layout) continue;
    const std::vector<uint32_t> members = group != groups.end() ? *group : std::vector<uint32_t>{layout};
    uint64_t slot = 0;
    for (const uint32_t member : members) {
      g.sizeOf[member] = static_cast<uint32_t>(g.sizeLayouts.size());
      if (members.size() > 1) slot = std::max(slot, uniformSlot(g, member));
    }
    shared = shared || slot != 0;
    g.sizeLayouts.push_back(members);
    g.slotBytes.push_back(slot);
  }
  return shared;
}

// The planes of a slot of size `size`: its layout's, each in a region of its own, or a uniform slot's, all of its bytes
// one plane.
ExpertSlotPlanes slotPlanesOf(const Geometry &g, uint32_t size) {
  if (g.slotBytes[size]) return {{{g.slotBytes[size], 0, 0}, {}, {}}};
  const ExpertLayout &layout = g.layouts[g.sizeLayouts[size].front()];
  return {layout[0].planes, layout[1].planes, layout[2].planes};
}

// The bytes of a chunk of `slots` slots of size `size`.
uint64_t sizeArenaBytes(const Geometry &g, uint32_t size, uint64_t slots) noexcept {
  if (g.slotBytes[size]) return alignWeightOffset(slots * g.slotBytes[size]);
  return arenaBytes(g.layouts[g.sizeLayouts[size].front()], slots);
}

Geometry geometryOf(const StreamedBlocks &streamed, ops::MoeShape shape, uint32_t slotSizes, uint64_t memoryBytes);

// The geometry of a size per layout.
Geometry layoutsOf(const StreamedBlocks &streamed, ops::MoeShape shape) {
  if (!shape.valid() || streamed.blocks.empty()) throw std::invalid_argument("invalid expert store");
  Geometry g;
  for (const gguf::StreamedExperts &experts : streamed.blocks) {
    const ExpertLayout layout = expertLayout(experts, shape);
    if (layout.front().trellisCode) {
      g.sourcePlanes = 3;
      for (const auto &p : layout) g.metadataBytes += shape.experts * (p.planes[1] + p.planes[2]);
    }
    const auto found = std::ranges::find(g.layouts, layout);
    const uint32_t index = static_cast<uint32_t>(found - g.layouts.begin());
    if (found == g.layouts.end()) {
      g.layouts.push_back(layout);
      g.blocks.push_back(0);
    }
    ++g.blocks[index];
    g.layoutOf.push_back(index);
  }
  // Without guests every streamed size keeps slots that each long chunk reads into again.
  const auto streaming = std::ranges::count_if(g.blocks, [](uint32_t blocks) { return blocks > 1; });
  g.chunkPlaces = stagingOf(g, shape).count;
  if (streaming >= kGuestSizes && g.chunkPlaces >= 4 && !g.metadataBytes) {
    g.guests = g.chunkPlaces / 2;
    g.chunkPlaces -= g.guests;
  }
  for (uint32_t layout = 0; layout < g.layouts.size(); ++layout)
    for (size_t z = 0; z < 3; ++z) {
      if (g.streams(layout) || !streaming)
        g.placeBytes[z] = std::max(g.placeBytes[z], g.layouts[layout][z].placeBytes());
      if (g.layouts[layout][z].stored[0]) g.sourcePlanes = 3;
    }
  const Places staging = stagingOf(g, shape);
  for (const ExpertLayout &layout : g.layouts)
    while (g.guests && !guestsFit(layout, g.guests, staging, staging.count - g.chunkPlaces)) --g.guests;
  g.inSlot.assign(g.layouts.size(), {});
  setSizes(g, {});
  return g;
}

uint64_t fixedBytesOf(const Geometry &g, uint32_t blocks, ops::MoeShape shape) {
  // Charge each shared Metal buffer separately, as allocatedSize does.
  const auto buffer = [](uint64_t bytes) { return bytes <= kHostPageBytes ? bytes : alignUp(bytes); };
  const uint64_t experts = shape.experts;
  const uint64_t scores = uint64_t{predictingRows(shape)} * sizeof(float);
  return buffer(stagingOf(g, shape).bytes() + g.metadataBytes) +
         2 * buffer(blocks * experts * sizeof(uint32_t)) +
         buffer(scores * shape.routerWidth()) + 2 * buffer(scores * shape.routesPerToken()) +
         buffer(experts * sizeof(uint32_t)) + buffer(experts * 3 * g.sourcePlanes * sizeof(uint64_t)) +
         4 * sizeof(uint32_t);
}

uint64_t storeBytesOf(const Geometry &g, uint32_t blocks, ops::MoeShape shape, bool whole) {
  uint64_t bytes = fixedBytesOf(g, blocks, shape);
  for (uint32_t size = 0; size < g.sizeLayouts.size(); ++size)
    bytes += sizeArenaBytes(g, size, whole ? uint64_t{g.sizeBlocks(size)} * shape.experts
                                           : g.sizeStreams(size) ? leastSlots(g, shape) : shape.experts);
  return bytes;
}

// The geometry of a store of `memoryBytes` (zero for the smallest one): a size per layout, or, with `slotSizes`, the
// streamed GGUF layouts in at most that many shared sizes (slotGroups). Several sizes need the memory that holds every
// streamed size its blocks' share of slots and at least a block's experts (the share of the size of fewest blocks):
// with less, a size's block of experts takes more than its share and leaves another's blocks fewer slots than fewer
// sizes give them, so the store takes fewer sizes, down to one. On DeepSeek-V4.1-Flash-1214's IQ1_M GGUF two sizes
// need 8,958 MiB. Shared slots take no guests: a guest's planes lie in regions.
Geometry geometryOf(const StreamedBlocks &streamed, ops::MoeShape shape, uint32_t slotSizes, uint64_t memoryBytes) {
  Geometry g = layoutsOf(streamed, shape);
  if (!slotSizes) return g;
  const Geometry own = g;
  g.guests = 0;
  g.chunkPlaces = stagingOf(g, shape).count;
  for (size_t z = 0; z < 3; ++z)
    for (uint32_t layout = 0; layout < g.layouts.size(); ++layout)
      if (g.streams(layout)) g.placeBytes[z] = std::max(g.placeBytes[z], g.layouts[layout][z].placeBytes());
  const auto blocks = static_cast<uint32_t>(streamed.blocks.size());
  for (uint32_t count = slotSizes; count; --count) {
    const std::vector<std::vector<uint32_t>> groups = slotGroups(g, count);
    if (groups.empty()) break;
    const bool shared = setSizes(g, groups);
    uint64_t fewest = UINT32_MAX;
    for (const std::vector<uint32_t> &group : groups) {
      uint64_t held = 0;
      for (const uint32_t layout : group) held += g.blocks[layout];
      fewest = std::min(fewest, held);
    }
    uint64_t needed = fixedBytesOf(g, blocks, shape);
    for (uint32_t size = 0; size < g.sizeLayouts.size(); ++size) {
      const uint64_t all = uint64_t{g.sizeBlocks(size)} * shape.experts;
      needed += sizeArenaBytes(
          g, size, g.sizeStreams(size) ? std::clamp<uint64_t>(all / fewest, leastSlots(g, shape), all) : all);
    }
    if (groups.size() < 2 || memoryBytes >= needed) return shared ? g : own;
  }
  return own;
}

} // namespace

struct ExpertStore::Impl {
  // Consecutive experts in consecutive places from staging byte `at` on: read from `file` in whole pages, the first
  // expert `inPage` bytes in, or built by readRepackRows.
  struct Run final {
    const WeightSource *file = nullptr;
    uint64_t at = 0, offset = 0, bytes = 0, inPage = 0;
  };
  // Consecutive experts of a block in consecutive places, with a run of each staged plane.
  struct Group final {
    uint32_t block = 0, expert = 0, place = 0;
    std::array<std::array<Run, 3>, 3> runs;
  };
  // Bytes [from, to) of a group's run of plane p of projection z.
  struct Piece final {
    uint32_t group = 0, z = 0, p = 0;
    uint64_t from = 0, to = 0;
  };
  struct Reads final {
    std::vector<Group> groups;
    std::vector<Piece> pieces;
  };
  // One layout's view of its size's chunks. A size of uniform slots (Geometry::slotBytes) holds the experts of several
  // layouts in the same slots: each view's regions start at its planes' places in a slot, slotBytes apart.
  struct View final {
    uint32_t layoutIndex = 0;
    ExpertLayout layout;
    // Segments of the slots' format and size without planes (bind), and the chunks' regions as the
    // expert kernels reach them.
    std::array<ops::QuantizedSegment, 3> routed;
    ops::ExpertChunks chunks;
    MoeExpertLoadParams load{};
    uint32_t loadGroups = 0;
  };
  // The first liveChunks() buffers are live and the recycler holds their slots.
  struct Size final {
    uint32_t blocks = 0;
    bool streams = false;
    // A uniform slot's bytes, zero for a size of one layout.
    uint64_t slotBytes = 0;
    uint32_t slots = 0;
    ExpertChunkLayout chunkLayout, withLoan;
    std::vector<metal::MetalBuffer> buffers;
    std::vector<View> views;
    SlotRecycler recycling{0};
    std::vector<uint32_t> ownerBlock, ownerExpert; // kNoSlot when free

    [[nodiscard]] uint32_t liveChunks() const noexcept { return views.front().chunks.liveChunks(); }
    void keep(uint32_t chunks) {
      for (View &view : views) view.chunks.keep(chunks);
    }
    [[nodiscard]] uint32_t aboveFloor() const noexcept { return aboveFloor(liveChunks()); }
    [[nodiscard]] uint32_t aboveFloor(uint32_t live) const noexcept {
      return chunkLayout.first(live) - chunkLayout.first(chunkLayout.floorChunks);
    }
    // A size that only the loan makes whole streams once that ends.
    [[nodiscard]] bool wholeFloor(uint32_t experts) const noexcept {
      const ExpertChunkLayout own = chunkLayout.withoutLoan();
      return own.first(own.floorChunks) == uint64_t{blocks} * experts;
    }
  };
  struct Block final {
    uint32_t size = 0;
    // Its layout's view of its size's chunks (Size::views).
    uint32_t view = 0;
    gguf::StreamedExperts experts;
    std::vector<uint32_t> slot; // kNoSlot when not resident
    std::vector<uint32_t> promptLoads; // that routed each expert
    uint32_t resident = 0;
    // These predict the block's routes (bind).
    ops::QuantizedSegment router, scalarGate;
    metal::MetalBuffer selectionBias, table;
  };
  struct PartTiles final {
    metal::MetalBuffer descriptors, count;
  };
  // The rows that predict the next block's routes: a step's, up to predictingRows. A decode step's are its lanes' rows
  // packed from row 0; the selector writes them before the load's GPU work.
  struct RoutedRows final {
    uint32_t rows = 0, lanes = 0;
    metal::MetalBuffer laneRows;

    [[nodiscard]] bool routes(uint32_t row) const noexcept {
      if (!lanes)
        return true;
      const SplashLaneRows &last = static_cast<const SplashLaneRows *>(laneRows.contents())[lanes - 1];
      return row < last.first + last.rows;
    }
  };

  Impl(metal::MetalBackend &backend, ops::MoeShape shape, Geometry geometry, std::shared_ptr<SsdReaders> readers)
      : backend(backend), shape(shape), geometry(std::move(geometry)), readers(std::move(readers)) {}
  // The readers write into this store's memory.
  ~Impl() {
    if (ahead.batch) readers->stop(*ahead.batch);
  }

  // Round `round` of `rounds` of a block's load.
  void load(uint32_t block, LoadUse use, uint32_t rows, std::span<const PartTiles> parts, uint32_t round,
            uint32_t rounds, const RoutedRows &routed);
  void route(uint32_t block, std::span<const std::span<const MoeTileDescriptor>> parts, bool chunk, uint32_t guests,
             ExpertStoreStats::Use &use);
  [[nodiscard]] static bool cycleLoad(uint32_t rows) noexcept { return rows <= kCycleRows; }
  [[nodiscard]] bool longChunk(uint32_t rows) const noexcept {
    return uint64_t{rows} * shape.expertsPerToken >= kLongChunkRoutes * shape.experts;
  }
  [[nodiscard]] uint64_t routable(uint32_t rows) const noexcept {
    return std::min<uint64_t>(shape.experts, uint64_t{rows} * shape.expertsPerToken);
  }
  // Whether a load may have guests: a long chunk, or one of more experts than its size may come to hold.
  [[nodiscard]] bool guested(const Size &size, uint32_t rows) const noexcept {
    return longChunk(rows) || size.chunkLayout.first(size.chunkLayout.floorChunks) < routable(rows);
  }
  // The first places are a load's, and a round fills all of a cycle's or half of a chunk's.
  [[nodiscard]] uint32_t loadPlaces(const Size &size, uint32_t rows) const noexcept {
    return guested(size, rows) ? geometry.chunkPlaces : places.count;
  }
  // Those the load of pendingBlock may fill ahead for `block`: none that the guests of either take.
  [[nodiscard]] uint32_t aheadPlaces(uint32_t block, uint32_t rows) const noexcept {
    return std::min(loadPlaces(sizes[blocks[pendingBlock].size], rows), loadPlaces(sizes[blocks[block].size], rows));
  }
  [[nodiscard]] uint32_t roundPlaces(const Size &size, uint32_t rows) const noexcept {
    return cycleLoad(rows) ? loadPlaces(size, rows) : loadPlaces(size, rows) / 2;
  }
  [[nodiscard]] uint32_t rounds(const Size &size, uint32_t rows) const noexcept {
    return static_cast<uint32_t>((routable(rows) + roundPlaces(size, rows) - 1) / roundPlaces(size, rows));
  }
  [[nodiscard]] bool streams(uint32_t block) const noexcept { return sizes[blocks[block].size].streams; }
  [[nodiscard]] const View &viewOf(uint32_t block) const noexcept {
    return sizes[blocks[block].size].views[blocks[block].view];
  }
  [[nodiscard]] const ExpertLayout &layoutOf(uint32_t block) const noexcept { return viewOf(block).layout; }
  [[nodiscard]] bool nextStreams(uint32_t block) const noexcept {
    return block + 1 < blocks.size() && streams(block + 1);
  }
  // Pieces are whole pages, whole rows for a built run, or one whole expert (readsWholeSources).
  const Group &addGroup(Reads &reads, uint32_t block, uint32_t expert, uint32_t count, uint32_t place,
                        const Places &staged, uint64_t pieceBytes) const;
  [[nodiscard]] uint64_t expertAt(const Group &group, uint32_t k, uint32_t z, uint32_t p) const noexcept {
    const Run &run = group.runs[z][p];
    return run.at + run.inPage + k * layoutOf(group.block)[z].stagedBytes(p);
  }
  // Where expert k of `group` starts in the staging, per staged plane (MoE::addExpertLoad).
  void setSources(size_t job, const Group &group, uint32_t k) const {
    auto *at = static_cast<uint64_t *>(sources.contents()) + job * 3 * geometry.sourcePlanes;
    const Block &block = blocks[group.block];
    if (block.experts.trellis.front().source) {
      const uint64_t expert = group.expert + k;
      const auto &layout = layoutOf(group.block);
      for (uint32_t z = 0; z < 3; ++z) {
        const auto &part = block.experts.trellis[z];
        const auto &bytes = layout[z].planes;
        at[3 * z] = z == 1 ? at[0] + bytes[0] : expertAt(group, k, z, 0);
        at[3 * z + 1] = part.signs + expert * bytes[1];
        at[3 * z + 2] = part.scales + expert * bytes[2];
      }
      return;
    }
    for (uint32_t z = 0; z < 3; ++z)
      for (uint32_t p = 0; p < geometry.sourcePlanes; ++p) at[z * geometry.sourcePlanes + p] = expertAt(group, k, z, p);
  }
  // The threadgroups of a load of `experts` staged experts (MoE::addExpertLoad).
  void writeGrid(const View &view, uint32_t experts) const {
    const std::array<uint32_t, 3> groups{view.loadGroups, experts, 3 - view.load.first_projection};
    std::memcpy(grid.contents(), groups.data(), sizeof(groups));
  }
  void readPiece(const Group &group, const Piece &piece, bool cached = false) const;
  void stage(uint32_t block, uint32_t capacity, uint32_t room, ExpertStoreStats::Use &use, bool decode);
  std::span<const uint32_t> likelyExperts(uint32_t block, const RoutedRows &routed);
  void planAhead(uint32_t block, std::span<const uint32_t> experts, ExpertStoreStats::Use &use, uint32_t rows);
  void startAhead();
  void countAhead(size_t group, size_t from, size_t to);
  void retireAhead();
  void evict(Size &size, uint32_t slot);
  void abandon();
  void fill();
  void fillBlock(uint32_t index);
  // The size whose last elastic chunk goes next, the one with the largest share above its floor; kNoSlot for none.
  [[nodiscard]] uint32_t shrinkingSize() const;
  [[nodiscard]] uint32_t shrinkingSize(std::span<const uint32_t> live) const noexcept;
  void requireWorking() const {
    if (!failure.empty()) throw std::runtime_error("expert store failed earlier: " + failure);
  }
  // No command in flight and no load unfinished: its claimed slots could move.
  [[nodiscard]] bool mayShrink() const {
    return !released && failure.empty() && pending.empty() && !backend.commandInFlight();
  }
  [[nodiscard]] uint32_t growingSize() const noexcept;
  uint64_t shrink(uint32_t index, uint32_t live, const char *why = "while memory is short");
  [[nodiscard]] metal::AllocationResult grow(uint32_t index, const metal::AllocationAdmission &admit);
  void move(Size &size, uint32_t from, uint32_t to);
  // Throws std::logic_error if anything still names a slot of size `index` from `boundary` on.
  void requireBelow(uint32_t index, uint32_t boundary) const;
  // Leaves the next repack no job: the last round's slots may have moved or been given back.
  void forgetRepack();
  void countBounds();
  // Zero while the store is released.
  void countLive();
  void publish();

  metal::MetalBackend &backend;
  const ops::MoeShape shape;
  const Geometry geometry;
  const std::shared_ptr<SsdReaders> readers;
  // A decode step's prior for the experts a streamed block holds (ExpertStoreOptions::routePrior).
  ops::MoeRoutePrior routePrior;
  // Keeps the sources open (StreamedBlocks).
  std::shared_ptr<const void> files;
  // The same sources opened for cached reads; a failed or changed reopen keeps the original.
  struct DecodeFiles final {
    std::unordered_map<const WeightSource *, std::shared_ptr<const WeightSource>> sources;
    std::unique_ptr<CachedSpans> pages;
  };
  std::unique_ptr<DecodeFiles> decodeFiles;
  void openDecodeFiles();
  std::vector<std::function<void()>> checks;
  std::vector<Size> sizes;
  std::vector<Block> blocks;
  Places places;
  std::vector<uint8_t> taken;
  // loadTables: the slot tables' copies for the passes after a load. grid:
  // MTLDispatchThreadgroupsIndirectArguments. All Shared.
  metal::MetalBuffer tables, loadTables, staging, jobs, sources, grid;
  // The prediction of the next block's routes: fp32 router scores, then each row's experts and
  // weights. predictionSum: each expert's summed weight, negative when none.
  metal::MetalBuffer predictionScores, predictionRoutes, predictionWeights;
  std::vector<float> predictionSum;
  std::vector<uint32_t> predictionOrder;
  // A read-ahead, one expert a group, on the readers until halted (stage) or retired (retireAhead);
  // `plan` is the one the step's `then` starts.
  struct Ahead final {
    uint32_t block = kNoSlot;
    Reads reads;
    std::shared_ptr<SsdReaders::Batch> batch;
    ExpertStoreStats::Use *use = nullptr;
    uint32_t room = 0; // the places it may fill, from the first on
    std::vector<uint8_t> counted;
    size_t whole = 0; // experts counted as read whole
  } ahead;
  // The experts that the last read-ahead before this load got to; all of a block's where it read all it began.
  size_t aheadReach = 0;
  struct Plan final {
    uint32_t block = kNoSlot;
    std::vector<uint32_t> experts;
    ExpertStoreStats::Use *use = nullptr;
    uint32_t rows = 0; // of the load that plans it
  } plan;

  // `mutex` guards the state below and the sizes' slots between loads and memory changes. stats()
  // reads `published` under statsMutex and never waits for a load's reads.
  mutable std::mutex mutex;
  uint64_t serial = 0;
  // `pending`: routed experts of block pendingBlock not staged yet, in expert order, with their
  // claimed slots. `staged`: this round's; their slots hold no expert until the repack ran.
  std::vector<std::pair<uint32_t, uint32_t>> pending, staged;
  std::vector<uint8_t> waiting;
  uint32_t pendingBlock = kNoSlot;
  Reads now;
  std::vector<std::span<const MoeTileDescriptor>> partTiles;
  // The serial of the load that last routed each expert.
  std::vector<uint64_t> routedIn;
  std::string failure;
  bool fillFailed = false;
  ExpertStoreStats counters;
  uint64_t fixedBytes = 0;
  mutable std::mutex statsMutex;
  ExpertStoreStats published;
  bool released = false;
  // Added to by command completions on Metal's thread.
  struct StepTimes final {
    LatencyHistogram pickup, work, resume;
  };
  std::array<StepTimes, 2> stepTimes;
};

void ExpertStore::Impl::evict(Size &size, uint32_t slot) {
  const uint32_t owner = size.ownerBlock[slot];
  if (owner == kNoSlot) return;
  const uint32_t expert = size.ownerExpert[slot];
  blocks[owner].slot[expert] = kNoSlot;
  --blocks[owner].resident;
  // Only the grouping reads MOE_SLOT_ABSENT: it puts the expert's tiles past the resident ones,
  // whose passes run after the load and read the load table.
  static_cast<uint32_t *>(tables.contents())[uint64_t{owner} * shape.experts + expert] = MOE_SLOT_ABSENT;
  size.ownerBlock[slot] = size.ownerExpert[slot] = kNoSlot;
  --counters.resident;
}

// Resident experts keep their slots; the others claim one each, in expert order. A long chunk routes nearly every
// expert: of those it lacks, up to `guests` past the block's even share of its size's slots become guests, which only
// the load table names, so that the size keeps what it holds.
void ExpertStore::Impl::route(uint32_t index, std::span<const std::span<const MoeTileDescriptor>> parts, bool chunk,
                              uint32_t guests, ExpertStoreStats::Use &use) {
  Block &block = blocks[index];
  Size &size = sizes[block.size];
  ++serial;
  pendingBlock = index;
  uint32_t *loadTable = static_cast<uint32_t *>(loadTables.contents()) + uint64_t{index} * shape.experts;
  for (std::span<const MoeTileDescriptor> tiles : parts)
    for (const MoeTileDescriptor &tile : tiles) {
      // Ids from shape.experts on are the shared expert's.
      const uint32_t expert = tile.expert;
      if (expert >= shape.experts || routedIn[expert] == serial) continue;
      routedIn[expert] = serial;
      ++use.routed;
      if (const uint32_t slot = block.slot[expert]; slot != kNoSlot) {
        size.recycling.touch(slot, serial, chunk);
        loadTable[expert] = slot;
        continue;
      }
      pending.push_back({expert, kNoSlot});
    }
  std::ranges::sort(pending);
  uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{index} * shape.experts;
  const uint32_t share = size.recycling.size() / size.blocks;
  uint32_t guest = 0;
  for (auto &[expert, slot] : pending) {
    waiting[expert] = 1;
    if (guest < guests && (block.resident >= share || !size.recycling.freeSlots())) {
      slot = loadTable[expert] = size.views.front().chunks.firstGuest() + guest++;
      continue;
    }
    slot = size.recycling.claim(uint64_t{index} << 32 | expert, serial, chunk);
    evict(size, slot);
    size.ownerBlock[slot] = index;
    size.ownerExpert[slot] = expert;
    block.slot[expert] = slot;
    table[expert] = loadTable[expert] = slot;
    ++block.resident;
    ++counters.resident;
  }
  use.read += pending.size();
}

const ExpertStore::Impl::Group &ExpertStore::Impl::addGroup(Reads &reads, uint32_t index, uint32_t expert,
                                                            uint32_t count, uint32_t place, const Places &staged,
                                                            uint64_t pieceBytes) const {
  const Block &block = blocks[index];
  Group &group = reads.groups.emplace_back(Group{index, expert, place, {}});
  for (uint32_t z = 0; z < 3; ++z) {
    const ProjectionLayout &projection = layoutOf(index)[z];
    if (!projection.rows) continue;
    const gguf::Repack &repack = block.experts.projections[z];
    const uint64_t first = uint64_t{expert} * projection.rows;
    // Where the file stores each staged plane; none where the rows are built.
    std::array<std::optional<FileRows>, 3> stored;
    if (projection.trellisCode) {
      if (z == 1) continue; // up follows gate within each expert
      const SourceTensor &words = *block.experts.trellis[z].source->words;
      stored[0] = FileRows{words.file, words.file->dataOffset() + words.offset + first * projection.rowBytes};
    } else if (projection.stored[0]) {
      const std::array<PlaneRows, 3> planes = storedPlanes(repack).value();
      for (size_t p = 0; p < 3; ++p)
        if (planes[p].rowBytes) stored[p] = FileRows{planes[p].file, planes[p].offset + first * planes[p].rowBytes};
    } else {
      stored[0] = storedRepackRows(repack, first, uint64_t{count} * projection.rows);
    }
    uint64_t at = staged.at(place, z);
    for (uint32_t p = 0; p < 3; ++p) {
      const uint64_t bytes = count * projection.stagedBytes(p);
      if (!bytes) continue;
      Run &run = group.runs[z][p];
      run.at = at;
      run.bytes = bytes;
      // With wholeSources any row reads all of the expert's codes, so a smaller piece would read them again.
      const uint64_t unit = projection.rowBytes * (projection.wholeSources ? projection.rows : 1);
      uint64_t piece = std::max(pieceBytes / unit, uint64_t{1}) * unit;
      if (stored[p]) {
        // Whole pages: an uncached read that starts inside a 4 KiB block of its file passes through the file cache.
        const uint64_t start = stored[p]->offset / kHostPageBytes * kHostPageBytes;
        run.file = stored[p]->file;
        run.offset = start;
        run.inPage = stored[p]->offset - start;
        run.bytes = std::min(alignUp(stored[p]->offset + bytes), stored[p]->file->bytes()) - start;
        piece = pieceBytes;
      }
      at += alignUp(run.bytes);
      for (uint64_t from = 0; from < run.bytes; from += piece)
        reads.pieces.push_back(
            {static_cast<uint32_t>(reads.groups.size() - 1), z, p, from, std::min(from + piece, run.bytes)});
    }
  }
  return group;
}

void ExpertStore::Impl::openDecodeFiles() {
  auto files = std::make_unique<DecodeFiles>();
  std::vector<CachedSpans::Span> runs, spans;
  for (uint32_t index = 0; index < blocks.size(); ++index) {
    if (sizes[blocks[index].size].wholeFloor(shape.experts)) continue;
    // One by one: the file may store an expert's rows apart from the next one's.
    Reads reads;
    for (uint32_t expert = 0; expert < shape.experts; ++expert)
      for (const std::array<Run, 3> &planes : addGroup(reads, index, expert, 1, 0, places, kLoadStepBytes).runs)
        for (const Run &run : planes) {
          if (!run.file) continue;
          auto [entry, first] = files->sources.try_emplace(run.file);
          if (first) entry->second = reopenWeightSource(*run.file, WeightReads::Cached);
          if (entry->second) runs.push_back({entry->second.get(), run.offset, run.bytes});
        }
  }
  std::ranges::sort(runs, {}, [](const CachedSpans::Span &run) { return std::pair(run.file, run.offset); });
  for (const CachedSpans::Span &run : runs) {
    if (spans.empty() || spans.back().file != run.file || spans.back().offset + spans.back().bytes < run.offset)
      spans.push_back(run);
    else
      spans.back().bytes = std::max(spans.back().bytes, run.offset + run.bytes - spans.back().offset);
  }
  if (spans.empty()) return;
  files->pages = std::make_unique<CachedSpans>(std::move(spans), TableFileCache::On, expertCacheSampler(places.bytes()));
  decodeFiles = std::move(files);
}

void ExpertStore::Impl::readPiece(const Group &group, const Piece &piece, bool cached) const {
  const Run &run = group.runs[piece.z][piece.p];
  const std::span<uint8_t> to{static_cast<uint8_t *>(staging.contents()) + run.at + piece.from, piece.to - piece.from};
  if (run.file) {
    const WeightSource *alternate = cached ? decodeFiles->sources.at(run.file).get() : nullptr;
    return (alternate ? alternate : run.file)->readFile(run.offset + piece.from, to);
  }
  const ProjectionLayout &projection = layoutOf(group.block)[piece.z];
  readRepackRows(blocks[group.block].experts.projections[piece.z],
                 uint64_t{group.expert} * projection.rows + piece.from / projection.rowBytes,
                 to.size() / projection.rowBytes, to.data());
}

// Stages first the experts the read-ahead began, in place, then the others waiting, in expert
// order, in the lowest free of the first `room` places, up to `capacity` in all; writes their repack's jobs and grid.
void ExpertStore::Impl::stage(uint32_t index, uint32_t capacity, uint32_t room, ExpertStoreStats::Use &use,
                              bool decode) {
  std::ranges::fill(taken, uint8_t{0});
  now.groups.clear();
  now.pieces.clear();
  auto *jobSlots = static_cast<uint32_t *>(jobs.contents());
  const uint32_t *loadTable = static_cast<const uint32_t *>(loadTables.contents()) + uint64_t{index} * shape.experts;
  const auto addJob = [&](const Group &group, uint32_t k) {
    const uint32_t expert = group.expert + k;
    const size_t job = staged.size();
    jobSlots[job] = loadTable[expert];
    setSources(job, group, k);
    staged.push_back({expert, jobSlots[job]});
    waiting[expert] = 0;
  };
  // Wait only for reads of an expert being staged; the readers keep the other places until needed.
  const std::vector<Piece> &aheadPieces = ahead.reads.pieces;
  const SsdReaders::Batch *batch = ahead.batch.get();
  const auto reading = [&](size_t piece) { return piece < batch->taken() && !batch->ended(piece); };
  uint32_t held = 0;
  for (size_t piece = 0, end = 0; batch && piece < aheadPieces.size(); piece = end) {
    const uint32_t at = aheadPieces[piece].group;
    const Group &group = ahead.reads.groups[at];
    while (end < aheadPieces.size() && aheadPieces[end].group == at) ++end;
    const bool routed = ahead.block == index && waiting[group.expert];
    bool ended = true;
    for (size_t rest = piece; rest < end; ++rest) {
      if (routed && reading(rest)) batch->wait(rest);
      ended = ended && !reading(rest);
    }
    if (!ended) {
      taken[group.place] = 1;
      ++held;
      continue;
    }
    countAhead(at, piece, end);
    if (!routed) continue;
    taken[group.place] = 1;
    now.groups.push_back(group);
    bool whole = true;
    for (size_t rest = piece; rest < end; ++rest)
      if (rest >= batch->taken() || batch->failed(rest)) {
        const Piece &unread = aheadPieces[rest];
        now.pieces.push_back(
            {static_cast<uint32_t>(now.groups.size() - 1), unread.z, unread.p, unread.from, unread.to});
        whole = false;
      }
    use.prefetched += whole;
    addJob(now.groups.back(), 0);
  }
  const uint64_t left = std::ranges::count_if(pending, [&](const auto &entry) { return waiting[entry.first]; });
  const uint64_t due = std::max<uint64_t>(staged.size(), std::min<uint64_t>(capacity, staged.size() + left));
  // This round needs the places of experts it does not route: end their reads.
  if (room - held < due) {
    retireAhead();
    std::ranges::fill(taken, uint8_t{0});
    for (const Group &group : now.groups) taken[group.place] = 1;
  }
  // Sampled once per batch. A read-ahead always uses the original files.
  const bool cached = decodeFiles && decodeFiles->pages->cached() && decode &&
                      !sizes[blocks[index].size].wholeFloor(shape.experts);
  // Experts of a source each are built from uncached reads unless staged one by one.
  const bool alone = cached && std::ranges::any_of(blocks[index].experts.projections, [](const gguf::Repack &repack) {
                       return repack.sources.size() > 1;
                     });
  uint32_t place = 0;
  for (size_t at = 0; at < pending.size() && staged.size() < due;) {
    if (!waiting[pending[at].first]) {
      ++at;
      continue;
    }
    while (place < room && taken[place]) ++place;
    if (place == room) throw std::logic_error("an expert load's round has fewer places than experts due");
    uint32_t count = 1;
    while (!alone && at + count < pending.size() && staged.size() + count < due &&
           pending[at + count].first == pending[at].first + count && waiting[pending[at + count].first] &&
           place + count < room && !taken[place + count])
      ++count;
    const Group &group = addGroup(now, index, pending[at].first, count, place, places, kLoadStepBytes);
    for (uint32_t k = 0; k < count; ++k) {
      taken[place + k] = 1;
      addJob(group, k);
    }
    at += count;
  }
  std::atomic<uint64_t> bytes = 0;
  readers->run(now.pieces.size(), [&](size_t task) {
    const Piece &piece = now.pieces[task];
    readPiece(now.groups[piece.group], piece, cached);
    bytes += piece.to - piece.from;
  });
  use.readBytes += bytes;
  // The sources must be unchanged since they were opened.
  if (!staged.empty())
    for (const std::function<void()> &check : checks) check();
  std::erase_if(pending, [&](const auto &entry) { return !waiting[entry.first]; });
  writeGrid(viewOf(index), static_cast<uint32_t>(staged.size()));
}

// The likeliest first: by summed routing weight where a step's rows predicted the block's routes, else by the prompts'
// loads that routed each.
std::span<const uint32_t> ExpertStore::Impl::likelyExperts(uint32_t index, const RoutedRows &routed) {
  predictionOrder.clear();
  if (!routed.rows) {
    for (uint32_t expert = 0; expert < shape.experts; ++expert) predictionOrder.push_back(expert);
    std::ranges::stable_sort(predictionOrder, std::ranges::greater{},
                             [&](uint32_t expert) { return blocks[index].promptLoads[expert]; });
    return predictionOrder;
  }
  const auto *selected = static_cast<const uint32_t *>(predictionRoutes.contents());
  const auto *weights = static_cast<const float *>(predictionWeights.contents());
  const uint32_t routes = shape.routesPerToken();
  for (uint32_t row = 0; row < routed.rows; ++row) {
    if (!routed.routes(row)) continue;
    for (uint32_t route = 0; route < shape.expertsPerToken; ++route) {
      const uint64_t at = uint64_t{row} * routes + route;
      const uint32_t expert = selected[at];
      if (expert >= shape.experts) continue;
      float &sum = predictionSum[expert];
      if (sum < 0) {
        sum = 0;
        predictionOrder.push_back(expert);
      }
      sum += weights[at];
    }
  }
  std::ranges::stable_sort(predictionOrder, std::ranges::greater{},
                           [&](uint32_t expert) { return predictionSum[expert]; });
  for (const uint32_t expert : predictionOrder) predictionSum[expert] = -1;
  return predictionOrder;
}

void ExpertStore::Impl::planAhead(uint32_t index, std::span<const uint32_t> experts, ExpertStoreStats::Use &use,
                                  uint32_t rows) {
  plan.block = index;
  plan.experts.assign(experts.begin(), experts.end());
  plan.use = &use;
  plan.rows = rows;
}

// Runs after the step let the GPU go on, where a throw would outlive the command: an error becomes
// the store's failure, which the next load reports.
void ExpertStore::Impl::startAhead() {
  std::lock_guard lock(mutex);
  if (plan.block == kNoSlot) return;
  try {
    retireAhead();
    ahead.room = aheadPlaces(plan.block, plan.rows);
    uint32_t place = 0;
    for (const uint32_t expert : plan.experts) {
      while (place < ahead.room && taken[place]) ++place;
      if (place == ahead.room) break;
      // Expert after expert, so the likeliest are read whole first.
      addGroup(ahead.reads, plan.block, expert, 1, place++, places,
               cycleLoad(plan.rows) ? kAheadPieceBytes : kPrefillPieceBytes);
    }
    const uint32_t block = std::exchange(plan.block, kNoSlot);
    if (ahead.reads.groups.empty()) return;
    ahead.block = block;
    ahead.use = plan.use;
    ahead.counted.assign(ahead.reads.groups.size(), 0);
    ahead.whole = 0;
    ahead.batch = readers->start(
        ahead.reads.pieces.size(),
        [this](size_t task) {
          const Piece &piece = ahead.reads.pieces[task];
          readPiece(ahead.reads.groups[piece.group], piece);
        },
        kAheadReaders);
  } catch (const std::exception &error) {
    plan.block = kNoSlot;
    if (failure.empty()) failure = std::string("reading experts ahead failed: ") + error.what();
    publish();
  }
}

// Counts a group once: the bytes read of its pieces [from, to), and its expert if all were read.
void ExpertStore::Impl::countAhead(size_t group, size_t from, size_t to) {
  if (ahead.counted[group]) return;
  ahead.counted[group] = 1;
  const SsdReaders::Batch &batch = *ahead.batch;
  bool whole = true;
  for (size_t p = from; p < to; ++p) {
    const Piece &piece = ahead.reads.pieces[p];
    if (p < batch.taken() && !batch.failed(p)) {
      ahead.use->readBytes += piece.to - piece.from;
    } else {
      whole = false;
    }
  }
  ahead.use->readAhead += whole;
  ahead.whole += whole;
}

void ExpertStore::Impl::retireAhead() {
  if (ahead.batch) {
    readers->stop(*ahead.batch);
    const std::vector<Piece> &pieces = ahead.reads.pieces;
    for (size_t piece = 0, end = 0; piece < pieces.size(); piece = end) {
      while (end < pieces.size() && pieces[end].group == pieces[piece].group) ++end;
      countAhead(pieces[piece].group, piece, end);
    }
    ahead.batch.reset();
  }
  ahead.reads.groups.clear();
  ahead.reads.pieces.clear();
  ahead.block = kNoSlot;
}

// Frees the slots a failed load claimed but had not repacked.
void ExpertStore::Impl::abandon() {
  if (pendingBlock == kNoSlot) return;
  Block &block = blocks[pendingBlock];
  Size &size = sizes[block.size];
  uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{pendingBlock} * shape.experts;
  for (const std::vector<std::pair<uint32_t, uint32_t>> *list : {&pending, &staged})
    for (const auto &[expert, slot] : *list) {
      waiting[expert] = 0;
      if (slot == kNoSlot || block.slot[expert] != slot) continue;
      block.slot[expert] = kNoSlot;
      table[expert] = MOE_SLOT_ABSENT;
      size.ownerBlock[slot] = size.ownerExpert[slot] = kNoSlot;
      size.recycling.free(slot);
      --block.resident;
      --counters.resident;
    }
  pending.clear();
  staged.clear();
  pendingBlock = kNoSlot;
}

// Reads every expert of the one-block sizes, expert e into slot e, through the staging.
void ExpertStore::Impl::fill() {
  uint64_t offset = places.bytes();
  for (Block &block : blocks)
    if (block.experts.trellis.front().source)
      for (auto &part : block.experts.trellis) {
        part.signs = offset;
        part.scales = part.signs + part.descriptor.plane1Bytes;
        offset = part.scales + part.descriptor.metaTotalBytes;
        writeOqhMetadata(static_cast<uint8_t *>(staging.contents()), part);
      }
  if (geometry.metadataBytes)
    for (const auto &check : checks) check();
  for (uint32_t index = 0; index < blocks.size(); ++index) {
    if (streams(index)) continue;
    Block &block = blocks[index];
    Size &size = sizes[block.size];
    const View &view = viewOf(index);
    std::array<uint64_t, 3> placeBytes;
    for (size_t z = 0; z < 3; ++z) placeBytes[z] = view.layout[z].placeBytes();
    const uint64_t count = std::min<uint64_t>(shape.experts, places.bytes() / Places(placeBytes, 1).bytes());
    if (!count) throw std::invalid_argument("the expert staging holds less than one expert");
    const Places batch(placeBytes, static_cast<uint32_t>(count));
    uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{index} * shape.experts;
    for (uint32_t expert = 0; expert < shape.experts; expert += batch.count) {
      const uint32_t experts = std::min(batch.count, shape.experts - expert);
      now.groups.clear();
      now.pieces.clear();
      const Group &group = addGroup(now, index, expert, experts, 0, batch, kLoadStepBytes);
      readers->run(now.pieces.size(), [&](size_t task) { readPiece(group, now.pieces[task]); });
      for (const std::function<void()> &check : checks) check();
      auto *jobSlots = static_cast<uint32_t *>(jobs.contents());
      for (uint32_t k = 0; k < experts; ++k) {
        const uint32_t slot = expert + k;
        jobSlots[k] = slot;
        setSources(k, group, k);
        size.ownerBlock[slot] = index;
        size.ownerExpert[slot] = slot;
        block.slot[slot] = slot;
        table[slot] = slot;
      }
      writeGrid(view, experts);
      metal::CommandGraph graph;
      ops::MoE::addExpertLoad(graph, staging, view.chunks, jobs, sources, view.load, experts,
                              metal::IndirectGrid{grid, 0});
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    }
    block.resident = shape.experts;
    counters.resident += shape.experts;
  }
  forgetRepack();
}

void ExpertStore::Impl::fillBlock(uint32_t index) {
  Block &block = blocks[index];
  Size &size = sizes[block.size];
  std::vector<MoeTileDescriptor> absent;
  const uint32_t most = std::min(kFillExperts, size.recycling.freeSlots());
  for (uint32_t expert = 0; expert < shape.experts && absent.size() < most; ++expert)
    if (block.slot[expert] == kNoSlot) absent.push_back({expert, 0, 0});
  const std::span<const MoeTileDescriptor> tiles = absent;
  ExpertStoreStats::Use use;
  staged.clear();
  route(index, {&tiles, 1}, true, 0, use);
  stage(index, places.count, places.count, use, false);
  metal::CommandGraph graph;
  ops::MoE::addExpertLoad(graph, staging, viewOf(index).chunks, jobs, sources, viewOf(index).load,
                          static_cast<uint32_t>(staged.size()), metal::IndirectGrid{grid, 0});
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  forgetRepack();
  counters.uses[static_cast<size_t>(LoadUse::Prefill)].readBytes += use.readBytes;
}

uint32_t ExpertStore::Impl::shrinkingSize() const {
  std::vector<uint32_t> live;
  for (const Size &size : sizes) live.push_back(size.liveChunks());
  return shrinkingSize(live);
}

uint32_t ExpertStore::Impl::shrinkingSize(std::span<const uint32_t> live) const noexcept {
  uint32_t chosen = kNoSlot;
  for (uint32_t index = 0; index < sizes.size(); ++index) {
    const Size &size = sizes[index];
    if (live[index] <= size.chunkLayout.floorChunks) continue;
    if (chosen == kNoSlot || uint64_t{size.aboveFloor(live[index])} * sizes[chosen].slots >
                                 uint64_t{sizes[chosen].aboveFloor(live[chosen])} * size.slots)
      chosen = index;
  }
  return chosen;
}

uint32_t ExpertStore::Impl::growingSize() const noexcept {
  uint32_t chosen = kNoSlot;
  for (uint32_t index = 0; index < sizes.size(); ++index) {
    const Size &size = sizes[index];
    // More than its chunks while a loan ends, which the sizes give back in turn.
    if (size.liveChunks() >= size.chunkLayout.chunks) continue;
    if (chosen == kNoSlot ||
        uint64_t{size.aboveFloor()} * sizes[chosen].slots < uint64_t{sizes[chosen].aboveFloor()} * size.slots)
      chosen = index;
  }
  return chosen;
}

// Moves the experts of the chunks that go once, then frees those chunks, last first. Only while mayShrink().
uint64_t ExpertStore::Impl::shrink(uint32_t index, uint32_t live, const char *why) {
  const AwakeClock::time_point started = AwakeClock::now();
  Size &size = sizes[index];
  const uint32_t chunks = size.liveChunks();
  const uint32_t boundary = size.chunkLayout.first(live);
  uint32_t evicted = 0, moved = 0;
  size.recycling.compact(
      boundary,
      [&](uint32_t slot) {
        evict(size, slot);
        ++evicted;
      },
      [&](uint32_t from, uint32_t to) {
        move(size, from, to);
        ++moved;
      });
  requireBelow(index, boundary);
  forgetRepack();
  size.keep(live);
  uint64_t bytes = 0;
  for (uint32_t chunk = chunks; chunk-- > live;) {
    backend.releaseMemory(size.buffers[chunk]);
    bytes += size.buffers[chunk].sizeBytes();
  }
  counters.shrinks += chunks - live;
  countLive();
  const double took = millisecondsSince(started);
  publish();
  logLine("Expert store gave back ", chunks - live == 1 ? "a chunk" : std::to_string(chunks - live) + " chunks",
          " of ", bytes >> 20, " MiB ", why, ", in ", std::fixed, std::setprecision(1), took,
          " ms: ", moved, " experts moved below ", chunks - live == 1 ? "it" : "them", " and ", evicted,
          " evicted; ", counters.chunks, " of ", counters.capChunks, " chunks hold ", counters.slots, " slots.");
  return bytes;
}

metal::AllocationResult ExpertStore::Impl::grow(uint32_t index, const metal::AllocationAdmission &admit) {
  Size &size = sizes[index];
  const uint32_t chunk = size.liveChunks();
  const metal::MetalBuffer &buffer = size.buffers[chunk];
  if (const metal::AllocationResult admitted = admit(buffer.sizeBytes(), [&] { backend.restoreMemory(buffer); });
      !admitted)
    return admitted;
  size.recycling.resize(size.chunkLayout.first(chunk + 1));
  size.keep(chunk + 1);
  return {};
}

void ExpertStore::Impl::move(Size &size, uint32_t from, uint32_t to) {
  const uint32_t fromChunk = size.chunkLayout.chunkOf(from), toChunk = size.chunkLayout.chunkOf(to);
  const uint64_t fromLocal = from - size.chunkLayout.first(fromChunk), toLocal = to - size.chunkLayout.first(toChunk);
  if (size.slotBytes) {
    // A uniform slot is one run of its chunk's buffer.
    std::memcpy(static_cast<uint8_t *>(size.buffers[toChunk].contents()) + toLocal * size.slotBytes,
                static_cast<const uint8_t *>(size.buffers[fromChunk].contents()) + fromLocal * size.slotBytes,
                size.slotBytes);
  } else {
    // Without plane1 its region is meta's and has no run of its own.
    const View &view = size.views.front();
    const std::vector<metal::MetalBuffer> &regions = *view.chunks.planes();
    for (uint32_t z = 0; z < 3; ++z)
      for (uint32_t plane = 0; plane < 3; ++plane) {
        const uint64_t bytes = view.layout[z].planes[plane];
        if (!bytes) continue;
        const uint64_t region = z * 3 + plane;
        std::memcpy(
            static_cast<uint8_t *>(regions[toChunk * MOE_EXPERT_CHUNK_ADDRESSES + region].contents()) +
                toLocal * bytes,
            static_cast<const uint8_t *>(regions[fromChunk * MOE_EXPERT_CHUNK_ADDRESSES + region].contents()) +
                fromLocal * bytes,
            bytes);
      }
  }
  const uint32_t owner = std::exchange(size.ownerBlock[from], kNoSlot);
  const uint32_t expert = std::exchange(size.ownerExpert[from], kNoSlot);
  size.ownerBlock[to] = owner;
  size.ownerExpert[to] = expert;
  if (owner == kNoSlot) return;
  blocks[owner].slot[expert] = to;
  static_cast<uint32_t *>(tables.contents())[uint64_t{owner} * shape.experts + expert] = to;
}

void ExpertStore::Impl::requireBelow(uint32_t index, uint32_t boundary) const {
  const Size &size = sizes[index];
  const auto *table = static_cast<const uint32_t *>(tables.contents());
  for (uint32_t block = 0; block < blocks.size(); ++block) {
    if (blocks[block].size != index) continue;
    for (uint32_t expert = 0; expert < shape.experts; ++expert) {
      const uint32_t slot = blocks[block].slot[expert];
      if ((slot != kNoSlot && slot >= boundary) ||
          table[uint64_t{block} * shape.experts + expert] != (slot == kNoSlot ? MOE_SLOT_ABSENT : slot))
        throw std::logic_error("block " + std::to_string(block) + "'s expert " + std::to_string(expert) +
                               " is in slot " + std::to_string(slot) + " past the expert slots kept, " +
                               std::to_string(boundary) + ", or its slot table names another");
    }
  }
  for (uint32_t slot = boundary; slot < size.slots; ++slot)
    if (size.ownerBlock[slot] != kNoSlot)
      throw std::logic_error("expert slot " + std::to_string(slot) + " past the slots kept, " +
                             std::to_string(boundary) + ", holds an expert");
  if (size.recycling.size() != boundary)
    throw std::logic_error("an expert size's recycler holds " + std::to_string(size.recycling.size()) +
                           " slots, not the " + std::to_string(boundary) + " kept");
}

void ExpertStore::Impl::forgetRepack() {
  static_cast<uint32_t *>(grid.contents())[1] = 0;
  staged.clear();
  std::memset(loadTables.contents(), 0, loadTables.sizeBytes());
}

void ExpertStore::Impl::countBounds() {
  counters.capBytes = counters.floorBytes = counters.chargedBytes = fixedBytes;
  counters.capChunks = counters.loanBytes = 0;
  for (const Size &size : sizes) {
    const ExpertChunkLayout &layout = size.chunkLayout;
    counters.capChunks += layout.chunks;
    // Not the cap less the loan, which the last expert may cut.
    counters.chargedBytes += sizeArenaBytes(
        geometry, static_cast<uint32_t>(&size - sizes.data()),
        counters.lent ? layout.first(layout.floorChunks - layout.loanChunks) : layout.slotsWithoutLoan);
    for (uint32_t chunk = 0; chunk < layout.chunks; ++chunk) {
      const uint64_t bytes = size.buffers[chunk].sizeBytes();
      counters.capBytes += bytes;
      if (chunk < layout.floorChunks) counters.floorBytes += bytes;
      if (chunk < layout.floorChunks && chunk >= layout.floorChunks - layout.loanChunks) counters.loanBytes += bytes;
    }
  }
}

void ExpertStore::Impl::countLive() {
  counters.chunks = counters.arenaBytes = counters.slots = counters.liveBytes = 0;
  if (released) return;
  for (const Size &size : sizes) {
    const uint32_t live = size.liveChunks();
    counters.chunks += live;
    for (uint32_t chunk = 0; chunk < live; ++chunk) counters.arenaBytes += size.buffers[chunk].sizeBytes();
    counters.slots += size.chunkLayout.first(live);
  }
  counters.liveBytes = fixedBytes + counters.arenaBytes;
}

void ExpertStore::Impl::publish() {
  const bool resizes = !released && failure.empty();
  const uint32_t shrinking = resizes ? shrinkingSize() : kNoSlot, growing = resizes ? growingSize() : kNoSlot;
  // In the order releaseAboveFloor() gives them back; a size's last chunk may be smaller.
  counters.releaseUnits.clear();
  if (shrinking != kNoSlot) {
    std::vector<uint32_t> live;
    for (const Size &size : sizes) live.push_back(size.liveChunks());
    for (uint32_t index = shrinking; index != kNoSlot; index = shrinkingSize(live))
      counters.releaseUnits.push_back(sizes[index].buffers[--live[index]].sizeBytes());
  }
  counters.growUnitBytes =
      growing == kNoSlot ? 0 : sizes[growing].buffers[sizes[growing].liveChunks()].sizeBytes();
  const std::lock_guard lock(statsMutex);
  published = counters;
  published.failure = failure;
}

void ExpertStore::Impl::load(uint32_t index, LoadUse loadUse, uint32_t rows, std::span<const PartTiles> parts,
                             uint32_t round, uint32_t rounds, const RoutedRows &routed) {
  std::lock_guard lock(mutex);
  static_cast<uint32_t *>(grid.contents())[1] = 0;
  staged.clear();
  requireWorking();
  ExpertStoreStats::Use &use = counters.uses[static_cast<size_t>(loadUse)];
  const Size &size = sizes[blocks[index].size];
  try {
    if (round == 0) {
      // The slot table would name slots no repack wrote.
      if (!pending.empty()) throw std::logic_error("an expert load follows one whose later rounds did not run");
      partTiles.clear();
      for (const PartTiles &part : parts) {
        const auto *counted = static_cast<const MoeTileCount *>(part.count.contents());
        const auto *descriptors = static_cast<const MoeTileDescriptor *>(part.descriptors.contents());
        const uint64_t bound = part.descriptors.sizeBytes() / sizeof(MoeTileDescriptor);
        if (!counted || !descriptors || counted->tiles > bound)
          throw std::runtime_error("a MoE block's tiles are out of bounds");
        partTiles.push_back({descriptors, counted->tiles});
      }
      route(index, partTiles, longChunk(rows), guested(size, rows) ? geometry.guests : 0, use);
      if (loadUse == LoadUse::Prefill)
        for (uint32_t expert = 0; expert < shape.experts; ++expert)
          blocks[index].promptLoads[expert] += routedIn[expert] == serial;
      ++use.loads;
    } else if (pendingBlock != index) {
      throw std::logic_error("an expert load's round follows another block's load");
    } else if (pending.empty() && ahead.block == index + 1) {
      // An earlier round staged every expert, and the next block's are being read.
      return;
    }
    // Another command's read-ahead may fill places that take this load's guests.
    const uint32_t room = loadPlaces(size, rows);
    if (ahead.room > room) retireAhead();
    if (ahead.batch) readers->halt(*ahead.batch);
    stage(index, roundPlaces(size, rows), room, use, loadUse == LoadUse::Decode && cycleLoad(rows));
    if (round == 0) aheadReach = ahead.whole < ahead.counted.size() ? ahead.whole : shape.experts;
    // While the GPU repacks this round, read ahead the load's waiting experts, else the next block's.
    ahead.block = kNoSlot;
    if (!pending.empty()) {
      if (round + 1 == rounds) throw std::logic_error("an expert load routes more experts than its rounds stage");
      std::vector<uint32_t> waitingExperts;
      for (const auto &entry : pending) waitingExperts.push_back(entry.first);
      planAhead(index, waitingExperts, use, rows);
      return;
    }
    // A round that leaves fewer places than a read-ahead gets to of what the next block lacks leaves it to the round
    // after it, which finds every place free.
    if (nextStreams(index) &&
        (round + 1 == rounds || staged.empty() ||
         aheadPlaces(index + 1, rows) >=
             staged.size() + std::min<size_t>(aheadReach, shape.experts - blocks[index + 1].resident))) {
      std::vector<uint32_t> experts;
      for (const uint32_t expert : likelyExperts(index + 1, routed)) {
        if (blocks[index + 1].slot[expert] != kNoSlot) continue;
        experts.push_back(expert);
        // Further guesses compete with demand reads on decode.
        if (loadUse == LoadUse::Decode) break;
      }
      planAhead(index + 1, experts, use, rows);
    }
  } catch (const std::exception &error) {
    abandon();
    failure = error.what();
    publish();
    throw;
  }
  publish();
}

ExpertStore::ExpertStore(metal::MetalBackend &backend, StreamedBlocks streamed, ops::MoeShape shape,
                         ExpertStoreOptions options)
    : impl_(std::make_shared<Impl>(backend, shape,
                                   geometryOf(streamed, shape, options.slotSizes, options.memoryBytes),
                                   std::move(options.readers))) {
  Impl &impl = *impl_;
  const Geometry &geometry = impl.geometry;
  if (!options.memoryBytes || !impl.readers) throw std::invalid_argument("invalid expert store");
  const ops::MoeRoutePrior &prior = options.routePrior;
  if (prior.active() && !shape.selectionBias)
    throw std::invalid_argument("a routing prior takes a MoE model whose router has a selection bias");
  if (prior.prior < 0.0f || !(prior.prior < 1.0f) || prior.protectedRanks >= shape.expertsPerToken)
    throw std::invalid_argument("a routing prior lies in [0, 1) and protects fewer ranks than a token routes (" +
                                std::to_string(shape.expertsPerToken) + ")");
  impl.routePrior = prior;
  impl.files = std::move(streamed.sources);
  impl.checks = std::move(streamed.checks);
  for (uint32_t block = 0; block < streamed.blocks.size(); ++block)
    impl.blocks.push_back(
        {.experts = std::move(streamed.blocks[block]), .slot = std::vector<uint32_t>(shape.experts, kNoSlot),
         .promptLoads = std::vector<uint32_t>(shape.experts)});
  const uint32_t blocks = static_cast<uint32_t>(impl.blocks.size());
  const uint64_t minimum = storeBytesOf(geometry, blocks, shape, false);
  if (options.memoryBytes < minimum)
    throw std::invalid_argument("expert memory of " + std::to_string(options.memoryBytes >> 20) +
                                " MiB holds fewer slots than the smallest store (" + std::to_string(minimum >> 20) +
                                " MiB): of each size what a load may route, beside the staging and tables");
  for (const Impl::Block &block : impl.blocks)
    for (const gguf::Repack &projection : block.experts.projections) validateStoredPlanes(projection);
  const uint64_t fixed = fixedBytesOf(geometry, blocks, shape);
  const uint64_t largest = options.bufferBytes && options.bufferBytes < backend.capabilities().maxBufferLengthBytes
                               ? options.bufferBytes
                               : backend.capabilities().maxBufferLengthBytes;
  for (uint32_t index = 0; index < geometry.sizeLayouts.size(); ++index) {
    Impl::Size &size = impl.sizes.emplace_back();
    size.blocks = geometry.sizeBlocks(index);
    size.streams = geometry.sizeStreams(index);
    size.slotBytes = geometry.slotBytes[index];
    for (const uint32_t layout : geometry.sizeLayouts[index]) {
      Impl::View &view = size.views.emplace_back();
      view.layoutIndex = layout;
      view.layout = geometry.layouts[layout];
    }
  }
  for (uint32_t block = 0; block < blocks; ++block) {
    const uint32_t layout = geometry.layoutOf[block];
    Impl::Block &entry = impl.blocks[block];
    entry.size = geometry.sizeOf[layout];
    const std::vector<Impl::View> &views = impl.sizes[entry.size].views;
    entry.view = static_cast<uint32_t>(std::ranges::find(views, layout, &Impl::View::layoutIndex) - views.begin());
  }
  // Every streamed size holds the same share of its experts, at least what its loads need and at most all.
  const uint32_t needed = leastSlots(geometry, shape);
  // The guests lie in chunks as large as the elastic ones, at most kMostGuestChunks.
  const uint32_t guestChunk = std::max(1u, (geometry.guests + ops::ExpertChunks::kMostGuestChunks - 1) /
                                               ops::ExpertChunks::kMostGuestChunks);
  const auto slotsAt = [&](uint32_t size, double share) {
    const uint64_t all = uint64_t{impl.sizes[size].blocks} * shape.experts;
    if (!impl.sizes[size].streams) return all;
    return std::clamp<uint64_t>(static_cast<uint64_t>(share * double(all)), needed, all);
  };
  const auto bytesAt = [&](double share) {
    uint64_t bytes = 0;
    for (uint32_t size = 0; size < impl.sizes.size(); ++size)
      bytes += sizeArenaBytes(geometry, size, slotsAt(size, share));
    return bytes;
  };
  const auto shareOf = [&](uint64_t memoryBytes) {
    const uint64_t budget = memoryBytes > fixed ? memoryBytes - fixed : 0;
    double low = 0.0, high = 1.0;
    if (bytesAt(high) <= budget) low = high;
    for (int step = 0; step < 64 && low < high; ++step) {
      const double middle = (low + high) / 2;
      (bytesAt(middle) <= budget ? low : high) = middle;
    }
    return low;
  };
  const double plannedShare = shareOf(options.memoryBytes);
  const double capShare = shareOf(options.memoryBytes + options.lentBytes);
  const auto streamedBytes = [&](uint32_t size) {
    return impl.sizes[size].streams ? double(sizeArenaBytes(geometry, size, slotsAt(size, capShare))) : 0.0;
  };
  double allStreamed = 0.0;
  for (uint32_t size = 0; size < impl.sizes.size(); ++size) allStreamed += streamedBytes(size);
  uint64_t loanLeft = options.loanBytes;
  for (uint32_t index = 0; index < impl.sizes.size(); ++index) {
    Impl::Size &size = impl.sizes[index];
    const auto slots = static_cast<uint32_t>(slotsAt(index, capShare));
    const auto floorSlots = static_cast<uint32_t>(options.floorShare * double(slotsAt(index, plannedShare)));
    const ExpertSlotPlanes slotPlanes = slotPlanesOf(geometry, index);
    if (size.streams) {
      const detail::ExpertSlotGroup group = detail::expertSlotGroup(slotPlanes);
      const uint64_t slotBytes = group.bytes / group.slots;
      impl.counters.slotBytes.push_back(slotBytes);
      const auto loan = static_cast<uint64_t>(double(options.loanBytes) * (streamedBytes(index) / allStreamed));
      size.chunkLayout = streamedExpertChunkLayout(slotPlanes, slots, floorSlots, needed, largest,
                                                   options.elasticChunkBytes, loan / slotBytes, slotsAt(index, 1.0),
                                                   guestChunk);
      loanLeft -= size.chunkLayout.loanSlots() * slotBytes;
    } else {
      size.chunkLayout = wholeExpertChunkLayout(slotPlanes, slots, largest);
    }
  }
  // Shares below a chunk leave some of the loan, which the sizes that hold the least of it take in whole chunks.
  const auto loanShare = [](const Impl::Size &size) {
    return double(size.chunkLayout.loanSlots()) / size.chunkLayout.slots;
  };
  for (;;) {
    Impl::Size *least = nullptr;
    uint32_t leastIndex = 0;
    for (uint32_t index = 0; index < impl.sizes.size(); ++index) {
      Impl::Size &size = impl.sizes[index];
      const ExpertChunkLayout &chunks = size.chunkLayout;
      if (size.streams && chunks.floorChunks - chunks.loanChunks == 1 && chunks.chunks < MOE_EXPERT_MAX_CHUNKS &&
          chunks.slots + chunks.chunkSlots <= slotsAt(index, 1.0) &&
          sizeArenaBytes(geometry, index, chunks.chunkSlots) <= loanLeft &&
          (!least || loanShare(size) < loanShare(*least))) {
        least = &size;
        leastIndex = index;
      }
    }
    if (!least) break;
    loanLeft -= sizeArenaBytes(geometry, leastIndex, least->chunkLayout.chunkSlots);
    least->chunkLayout = least->chunkLayout.withLoanChunk();
  }
  impl.places = stagingOf(geometry, shape);
  impl.staging = backend.allocateBuffer(impl.places.bytes() + geometry.metadataBytes,
                                        metal::BufferStorage::Shared, "experts/staging");
  for (uint32_t index = 0; index < impl.sizes.size(); ++index) {
    Impl::Size &size = impl.sizes[index];
    const ExpertChunkLayout &chunks = size.withLoan = size.chunkLayout;
    size.slots = chunks.slots;
    for (Impl::View &view : size.views) {
      view.load.source_planes = geometry.sourcePlanes;
      view.load.first_projection = shape.gated() ? 0 : 1;
      for (size_t z = 0; z < 3; ++z) {
        const ProjectionLayout &projection = view.layout[z];
        if (!projection.rows) continue;
        // A uniform slot's planes lie slotBytes apart.
        const auto apart = [&](size_t plane) { return size.slotBytes ? size.slotBytes : projection.planes[plane]; };
        view.load.projections[z] = {projection.format,
                                    static_cast<uint32_t>(projection.rows),
                                    static_cast<uint32_t>(projection.columns),
                                    static_cast<uint32_t>(projection.rowBytes),
                                    {static_cast<uint32_t>(projection.stored[0]),
                                     static_cast<uint32_t>(projection.stored[1]),
                                     static_cast<uint32_t>(projection.stored[2])},
                                    projection.trellisCode,
                                    {apart(0), apart(1), apart(2)}};
        const auto rows = static_cast<uint32_t>(size.slots * projection.rows);
        const auto columns = static_cast<uint32_t>(projection.columns);
        if (projection.trellisCode)
          view.routed[z] = {{}, {}, {}, rows, columns, 0, GGUF_FMT_COUNT, ops::QuantizedSegment::Layout::Trellis,
                            projection.trellisCode, projection.rotIn, TRELLIS_OUTPUT_BLOCK};
        else
          view.routed[z] = ops::QuantizedSegment::planes(projection.format, rows, columns, {}, {}, {});
      }
      view.loadGroups = ops::MoE::expertLoadGroups(view.load);
    }
    // plane1's region is meta's for a format without one. Only the floor's chunks take memory now.
    std::vector<std::vector<metal::MetalBuffer>> planes(size.views.size());
    // A view of slots [from, from + count) of the `held` whose planes of projection z lie from `at` on, a region each;
    // returns the end of the last.
    const auto addPlanes = [&](const Impl::View &view, std::vector<metal::MetalBuffer> &into,
                               const metal::MetalBuffer &buffer, uint32_t z, uint64_t at, uint64_t held, uint64_t from,
                               uint64_t count) {
      if (!view.layout[z].rows) {
        into.insert(into.end(), 3, buffer);
        return at;
      }
      std::array<metal::MetalBuffer, 3> views;
      for (size_t plane = 0; plane < 3; ++plane) {
        const uint64_t bytes = view.layout[z].planes[plane];
        if (bytes) views[plane] = backend.view(buffer, at + from * bytes, count * bytes);
        at += alignWeightOffset(held * bytes);
      }
      if (!views[1]) views[1] = views[2];
      into.insert(into.end(), views.begin(), views.end());
      return at;
    };
    for (uint32_t chunk = 0; chunk < chunks.chunks; ++chunk) {
      const uint64_t held = chunks.held(chunk), bytes = sizeArenaBytes(geometry, index, held);
      const std::string label = "experts/arena-" + std::to_string(index) + "-" + std::to_string(chunk);
      const metal::MetalBuffer &buffer = size.buffers.emplace_back(
          chunk < chunks.floorChunks ? backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label)
                                     : backend.reserveBuffer(bytes, metal::BufferStorage::Shared, label));
      for (size_t v = 0; v < size.views.size(); ++v) {
        const Impl::View &view = size.views[v];
        if (!size.slotBytes) {
          uint64_t at = 0;
          for (uint32_t z = 0; z < 3; ++z) at = addPlanes(view, planes[v], buffer, z, at, held, 0, held);
          continue;
        }
        // A region of a uniform slot's plane runs from its place in the first slot to the end of the chunk.
        for (size_t z = 0; z < 3; ++z) {
          std::array<metal::MetalBuffer, 3> views;
          for (size_t plane = 0; plane < 3; ++plane) {
            const uint64_t at = geometry.inSlot[view.layoutIndex][z][plane];
            if (view.layout[z].planes[plane]) views[plane] = backend.view(buffer, at, bytes - at);
          }
          if (!views[1]) views[1] = views[2];
          if (!view.layout[z].rows) views = {buffer, buffer, buffer};
          planes[v].insert(planes[v].end(), views.begin(), views.end());
        }
      }
    }
    // With guests every size streams, and none shares its slots.
    for (uint32_t from = 0; from < geometry.guests; from += chunks.chunkSlots)
      for (uint32_t z = 0; z < 3; ++z)
        addPlanes(size.views.front(), planes.front(), impl.staging, z, impl.places.at(geometry.chunkPlaces, z),
                  geometry.guests, from, std::min(chunks.chunkSlots, geometry.guests - from));
    for (size_t v = 0; v < size.views.size(); ++v) {
      Impl::View &view = size.views[v];
      view.chunks = ops::ExpertChunks::of(std::move(planes[v]), chunks.floorSlots, chunks.chunkSlots, size.slots,
                                          view.routed[0], view.routed[1], view.routed[2], geometry.guests,
                                          size.slotBytes);
    }
    size.keep(chunks.floorChunks);
    size.recycling = SlotRecycler(chunks.first(chunks.floorChunks));
    size.ownerBlock.assign(size.slots, kNoSlot);
    size.ownerExpert.assign(size.slots, kNoSlot);
  }
  // The shared sizes, as "4 layouts of 24 blocks in slots of 6.86 MiB".
  std::ostringstream shared;
  for (const Impl::Size &size : impl.sizes)
    if (size.slotBytes)
      shared << (shared.tellp() ? ", " : "") << size.views.size() << " layouts of " << size.blocks
             << " blocks in slots of " << std::fixed << std::setprecision(2)
             << double(size.slotBytes) / double(1 << 20) << " MiB";
  if (shared.tellp())
    logLine("Routed experts share uniform slots, ", shared.str(), ": the store holds at least a block's experts of each "
            "such size rather than of each layout, as a size per layout takes more than the memory plan leaves.");
  if (options.fileCache) impl.openDecodeFiles();
  impl.taken.assign(impl.places.count, 0);
  const uint64_t tableBytes = uint64_t{shape.experts} * impl.blocks.size() * sizeof(uint32_t);
  impl.tables = backend.allocateBuffer(tableBytes, metal::BufferStorage::Shared, "experts/slot-tables");
  std::fill_n(static_cast<uint32_t *>(impl.tables.contents()), tableBytes / sizeof(uint32_t), MOE_SLOT_ABSENT);
  impl.loadTables = backend.allocateBuffer(tableBytes, metal::BufferStorage::Shared, "experts/load-slot-tables");
  std::memset(impl.loadTables.contents(), 0, tableBytes);
  const auto predictionBuffer = [&](uint64_t perRow, const char *label) {
    return backend.allocateBuffer(uint64_t{predictingRows(shape)} * perRow * sizeof(float),
                                  metal::BufferStorage::Shared, label);
  };
  impl.predictionScores = predictionBuffer(shape.routerWidth(), "experts/prediction-scores");
  impl.predictionRoutes = predictionBuffer(shape.routesPerToken(), "experts/prediction-routes");
  impl.predictionWeights = predictionBuffer(shape.routesPerToken(), "experts/prediction-weights");
  impl.predictionSum.assign(shape.experts, -1);
  impl.jobs = backend.allocateBuffer(uint64_t{shape.experts} * sizeof(uint32_t), metal::BufferStorage::Shared,
                                     "experts/jobs");
  impl.sources = backend.allocateBuffer(uint64_t{shape.experts} * 3 * geometry.sourcePlanes * sizeof(uint64_t),
                                        metal::BufferStorage::Shared,
                                        "experts/sources");
  impl.grid = backend.allocateBuffer(4 * sizeof(uint32_t), metal::BufferStorage::Shared, "experts/grid");
  std::memset(impl.grid.contents(), 0, 4 * sizeof(uint32_t));
  impl.routedIn.assign(shape.experts, 0);
  impl.waiting.assign(shape.experts, 0);
  impl.fixedBytes = fixed;
  impl.counters.lent = options.lentBytes != 0;
  impl.countBounds();
  impl.counters.stagingBytes = impl.staging.sizeBytes();
  for (const Impl::Size &size : impl.sizes) impl.counters.experts += uint64_t{size.blocks} * shape.experts;
  impl.countLive();
  impl.fill();
  impl.publish();
}

ExpertStore::~ExpertStore() = default;

uint32_t ExpertStore::cycleRows() noexcept { return kCycleRows; }

uint32_t ExpertStore::commandLoads() const noexcept {
  // A buffer a round and one beside the first (addLoad), and 32 for the command's other steps. Only a layer that routes
  // ahead of its mixer has more beside its load, and no prompt of such a model leads.
  return (metal::MetalBackend::kMaximumCommandBuffers - 32) /
         (impl_->rounds(impl_->sizes.front(), SPLASH_PREFILL_TOKEN_BUDGET) + 1);
}

void ExpertStore::bind(uint32_t block, ops::BlockMoeWeights &weights) {
  Impl &impl = *impl_;
  Impl::Block &streamed = impl.blocks.at(block);
  streamed.router = weights.router;
  streamed.scalarGate = weights.sharedScalarGate;
  streamed.selectionBias = weights.selectionBias;
  const Impl::Size &size = impl.sizes[streamed.size];
  const Impl::View &view = impl.viewOf(block);
  // Format and size only; the planes are the chunks', as the block's layout reaches them.
  weights.gate.routed = view.routed[0];
  weights.up.routed = view.routed[1];
  weights.down.routed = view.routed[2];
  weights.chunks = view.chunks;
  weights.slotTable = impl.backend.view(impl.tables, uint64_t{block} * impl.shape.experts * sizeof(uint32_t),
                                        uint64_t{impl.shape.experts} * sizeof(uint32_t));
  streamed.table = weights.slotTable;
  weights.loadSlotTable = impl.backend.view(impl.loadTables,
                                            uint64_t{block} * impl.shape.experts * sizeof(uint32_t),
                                            uint64_t{impl.shape.experts} * sizeof(uint32_t));
  weights.slots = size.slots;
  // The experts of a size of one block stay in their slots: nothing loads them, and no prior favours them.
  weights.stream = impl.streams(block) ? this : nullptr;
  weights.streamBlock = block;
  weights.routePrior = weights.stream ? impl.routePrior : ops::MoeRoutePrior{};
}

void ExpertStore::addLoad(metal::CommandGraph &graph, std::span<const ops::MoeLoadPart> parts, uint32_t block,
                          std::span<const std::function<void()>> beside) const {
  const Impl &impl = *impl_;
  const Impl::Size &size = impl.sizes[impl.blocks.at(block).size];
  const ops::MoeShape shape = impl.shape;
  if (parts.empty()) throw std::invalid_argument("an expert load serves no step");
  if (!impl.streams(block)) throw std::invalid_argument("a block of a size of one block does not load");
  LoadUse use = LoadUse::Prefill;
  uint32_t rows = 0;
  std::vector<Impl::PartTiles> tiles;
  tiles.reserve(parts.size());
  for (const ops::MoeLoadPart &part : parts) {
    if (part.buffers->lanes) use = LoadUse::Decode;
    rows += part.plan->rows();
    tiles.push_back({part.buffers->scratch.tileDescriptors, part.buffers->scratch.tileCount});
  }
  const uint64_t routable = impl.routable(rows);
  const uint32_t rounds = impl.rounds(size, rows);
  Impl::RoutedRows routed;
  if (parts.size() == 1 && rows <= predictingRows(shape) && impl.nextStreams(block)) {
    const ops::MoeBuffers &step = *parts.front().buffers;
    routed = {rows, step.lanes, step.laneRows};
    const Impl::Block &next = impl.blocks[block + 1];
    ops::MoE::addRoutes(graph, step.routerInput ? step.routerInput : step.input, next.router, next.scalarGate,
                        next.selectionBias, impl.predictionScores, impl.predictionRoutes, impl.predictionWeights, rows,
                        shape, parts.front().plan->configuration().router,
                        step.lanes ? impl.routePrior : ops::MoeRoutePrior{}, next.table);
  }
  // An idle GPU takes about as long to come back to full speed as a cycle's load lasts.
  const metal::HostStepGpu gpu = Impl::cycleLoad(rows) ? metal::HostStepGpu::Awake : metal::HostStepGpu::Idle;
  const auto timed = [impl = impl_, use](const metal::HostStepTiming &timing) {
    Impl::StepTimes &times = impl->stepTimes[static_cast<size_t>(use)];
    const auto nanoseconds = [](double seconds) { return uint64_t(seconds * 1e9); };
    times.pickup.add(nanoseconds(timing.pickupSeconds));
    times.work.add(nanoseconds(timing.workSeconds));
    times.resume.add(nanoseconds(timing.resumeSeconds));
  };
  const auto startAhead = [impl = impl_] { impl->startAhead(); };
  // The passes over the resident experts, among `beside`, read the grouping's copy of the slot table.
  for (uint32_t round = 0; round < rounds; ++round) {
    const auto left = beside.subspan(std::min<size_t>(round, beside.size()));
    const auto own = round + 1 == rounds ? left : left.first(std::min<size_t>(1, left.size()));
    const auto addOwn = [own] {
      for (const std::function<void()> &part : own) part();
    };
    graph.host(
        [impl = impl_, block, use, rows, tiles, round, rounds, routed] {
          impl->load(block, use, rows, tiles, round, rounds, routed);
        },
        timed, gpu, startAhead, own.empty() ? std::function<void()>{} : addOwn,
        {impl.tables, impl.loadTables, impl.staging, impl.jobs, impl.sources, impl.grid});
    ops::MoE::addExpertLoad(graph, impl.staging, impl.viewOf(block).chunks, impl.jobs, impl.sources,
                            impl.viewOf(block).load,
                            static_cast<uint32_t>(std::min<uint64_t>(routable, impl.places.count)),
                            metal::IndirectGrid{impl.grid, 0});
  }
}

bool ExpertStore::whole() const {
  const std::lock_guard lock(impl_->statsMutex);
  return impl_->published.resident == impl_->published.experts && impl_->published.failure.empty();
}

bool ExpertStore::fillFree() {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (impl.fillFailed || !impl.mayShrink()) return false;
  // A block that can take none counts as full.
  const auto held = [&](const Impl::Block &block) {
    return impl.sizes[block.size].recycling.freeSlots() ? block.resident : impl.shape.experts;
  };
  const auto fewest = std::ranges::min_element(impl.blocks, {}, held);
  if (held(*fewest) == impl.shape.experts) return false;
  try {
    impl.retireAhead();
    // The last command's step may yet begin its read-ahead, which abandon() leaves without a pendingBlock.
    impl.plan.block = kNoSlot;
    impl.fillBlock(static_cast<uint32_t>(fewest - impl.blocks.begin()));
  } catch (const std::exception &error) {
    impl.abandon();
    impl.fillFailed = true;
    logLine("Expert store reads no more experts while idle: ", error.what(), ". Requests read those they route.");
  }
  impl.publish();
  return !impl.fillFailed;
}

ExpertStoreStats ExpertStore::stats() const {
  ExpertStoreStats result;
  {
    const std::lock_guard lock(impl_->statsMutex);
    result = impl_->published;
  }
  for (size_t use = 0; use < impl_->stepTimes.size(); ++use) {
    const Impl::StepTimes &times = impl_->stepTimes[use];
    result.uses[use].pickup = times.pickup.snapshot();
    result.uses[use].work = times.work.snapshot();
    result.uses[use].resume = times.resume.snapshot();
  }
  return result;
}

uint64_t ExpertStore::readBytes() const {
  const std::lock_guard lock(impl_->statsMutex);
  return impl_->published.uses[0].readBytes + impl_->published.uses[1].readBytes;
}

bool ExpertStore::released() const noexcept { return impl_->released; }

void ExpertStore::release() {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (impl.released) return;
  // A read-ahead in flight writes into the memory released below.
  impl.retireAhead();
  impl.ahead.block = impl.plan.block = kNoSlot;
  for (Impl::Block &block : impl.blocks) {
    std::ranges::fill(block.slot, kNoSlot);
    block.resident = 0;
  }
  std::fill_n(static_cast<uint32_t *>(impl.tables.contents()), impl.tables.sizeBytes() / sizeof(uint32_t),
              MOE_SLOT_ABSENT);
  for (Impl::Size &size : impl.sizes) {
    for (uint32_t chunk = 0; chunk < size.liveChunks(); ++chunk) impl.backend.releaseMemory(size.buffers[chunk]);
    std::ranges::fill(size.ownerBlock, kNoSlot);
    std::ranges::fill(size.ownerExpert, kNoSlot);
    size.recycling.reset();
    size.chunkLayout = size.withLoan;
  }
  impl.backend.releaseMemory(impl.staging);
  impl.forgetRepack();
  impl.counters.resident = 0;
  impl.released = true;
  impl.countBounds();
  impl.countLive();
  impl.publish();
}

bool ExpertStore::restore(const metal::AllocationAdmission &admit) {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (!impl.released) throw std::logic_error("expert memory is not released");
  // All or none.
  std::vector<metal::MetalBuffer> floor{impl.staging};
  for (const Impl::Size &size : impl.sizes)
    for (uint32_t chunk = 0; chunk < size.chunkLayout.floorChunks; ++chunk) floor.push_back(size.buffers[chunk]);
  impl.backend.restoreMemory(floor, admit, "the expert chunks");
  // growTowardCap() takes the elastic chunks back.
  for (Impl::Size &size : impl.sizes) {
    size.keep(size.chunkLayout.floorChunks);
    size.recycling.resize(size.chunkLayout.first(size.chunkLayout.floorChunks));
    size.recycling.reset();
  }
  impl.released = false;
  impl.countLive();
  impl.fill();
  impl.publish();
  return true;
}

uint64_t ExpertStore::releaseAboveFloor() {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (!impl.mayShrink()) return 0;
  const uint32_t index = impl.shrinkingSize();
  return index == kNoSlot ? 0 : impl.shrink(index, impl.sizes[index].liveChunks() - 1);
}

bool ExpertStore::returnLoan(const metal::AllocationAdmission &admit) {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  impl.requireWorking();
  if (!impl.mayShrink()) return false;
  uint64_t kept = impl.counters.loanBytes;
  std::vector<uint32_t> live;
  const auto last = [&](uint32_t index) { return impl.sizes[index].buffers[live[index] - 1].sizeBytes(); };
  const auto giveBack = [&](uint32_t index) {
    kept -= std::min(kept, last(index));
    --live[index];
  };
  for (uint32_t index = 0; index < impl.sizes.size(); ++index) {
    Impl::Size &size = impl.sizes[index];
    size.chunkLayout = size.chunkLayout.withoutLoan();
    live.push_back(size.liveChunks());
    while (live[index] > size.chunkLayout.chunks) giveBack(index);
  }
  while (kept) {
    const uint32_t index = impl.shrinkingSize(live);
    if (index == kNoSlot || admit(kept + last(index), [] {})) break;
    giveBack(index);
  }
  impl.countBounds();
  for (uint32_t index = 0; index < impl.sizes.size(); ++index)
    if (live[index] < impl.sizes[index].liveChunks())
      static_cast<void>(impl.shrink(index, live[index], "on loan"));
  impl.publish();
  return true;
}

metal::AllocationResult ExpertStore::growTowardCap(const metal::AllocationAdmission &admit) {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (impl.released || !impl.failure.empty() || impl.backend.commandInFlight()) return {};
  const uint32_t index = impl.growingSize();
  if (index == kNoSlot) return {};
  if (const metal::AllocationResult admitted = impl.grow(index, admit); !admitted) return admitted;
  ++impl.counters.regrows;
  impl.countLive();
  impl.publish();
  const Impl::Size &size = impl.sizes[index];
  logLine("Expert store took back a chunk of ", size.buffers[size.liveChunks() - 1].sizeBytes() >> 20,
          " MiB, its slots empty; ", impl.counters.chunks, " of ", impl.counters.capChunks, " chunks hold ",
          impl.counters.slots, " slots.");
  return {};
}

uint64_t ExpertStore::fixedBytes(const StreamedBlocks &blocks, ops::MoeShape shape) {
  return fixedBytesOf(layoutsOf(blocks, shape), static_cast<uint32_t>(blocks.blocks.size()), shape);
}

uint64_t ExpertStore::minimumBytes(const StreamedBlocks &blocks, ops::MoeShape shape, uint32_t slotSizes) {
  return storeBytesOf(geometryOf(blocks, shape, slotSizes, 0), static_cast<uint32_t>(blocks.blocks.size()), shape, false);
}

uint64_t ExpertStore::wholeBytes(const StreamedBlocks &blocks, ops::MoeShape shape) {
  return storeBytesOf(layoutsOf(blocks, shape), static_cast<uint32_t>(blocks.blocks.size()), shape, true);
}

metal::MetalBuffer residentExpertSlots(metal::MetalBackend &backend, uint32_t experts) {
  metal::MetalBuffer table =
      backend.allocateBuffer(residentExpertSlotsBytes(experts), metal::BufferStorage::Shared,
                             "experts/resident-slots");
  auto *slot = static_cast<uint32_t *>(table.contents());
  for (uint32_t expert = 0; expert < experts; ++expert) slot[expert] = expert;
  return table;
}

} // namespace splash::model

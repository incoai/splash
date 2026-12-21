#pragma once

#include "HostKvExtents.hpp"
#include "LinearNumerics.hpp"
#include "Nvfp4PageFormatReference.hpp"
#include "Q4PageFormatReference.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/KvExtent.h"
#include "ops/ExecutionPlans.hpp"
#include "ops/LaneTable.hpp"
#include "ops/PagedAttention.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

// The paged-attention fixture attention-sweep times: deterministic Page32
// history and rows of every lane in the extents of a pool, one sequence of
// rows per lane with its queries, and the production attention graph over
// them, which writes the out-projection's rows; and the move of a block from
// a page to a block cache that an attention reads through its locations.
namespace splash::test {

// The target attention layer a fixture holds: its query and KV heads and
// their width, its cache format, its value order (kv::Layout::
// valuesTokenMajor) and its variant of the geometry (a window, RoPE).
// Token-major values are the sparse attention's, which reads selected blocks
// (kv::valuesTokenMajorFor).
struct AttentionShape final {
  uint32_t queryHeads = 0;
  uint32_t kvHeads = 0;
  uint32_t headDimension = 0;
  kv::Format format = kv::Format::Int8;
  bool valuesTokenMajor = false;
  ops::AttentionVariant variant{};
};
// The pages of `layers` attention layers of a shape.
[[nodiscard]] inline kv::Layout attentionLayout(const AttentionShape &shape, uint32_t layers = 1) noexcept {
  return {.attentionLayers = layers,
          .kvHeads = shape.kvHeads,
          .headDimension = shape.headDimension,
          .format = shape.format,
          .valuesTokenMajor = shape.valuesTokenMajor,
          .reads = shape.valuesTokenMajor ? kv::Reads::SelectedBlocks : kv::Reads::EveryPage};
}

// Where a fixture's attention layer sits: layer `layer` of a pool of
// poolLayers attention layers, in extents of extentPages pages.
struct AttentionFixtureGeometry final {
  uint32_t poolLayers = 0;
  uint32_t layer = 0;
  uint32_t extentPages = 0;
};

// The sizes of one fixture: `lanes` lanes of `rows` rows after their
// histories, of which the command's layout gives lane l laneRows[l], as a
// decode step's selector gives a lane the rows it earns of the step's cap;
// the pool that holds their pages, and the one 16 KiB-aligned shared
// allocation that holds the pool's extents and, after them, the tensors.
struct AttentionFixturePlan final {
  static constexpr uint32_t kMaximumLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  static constexpr uint64_t kAlignment = 16 * 1024;
  // Sinks: an F32 per query head, which a geometry with learned sinks adds.
  // Layout: each lane's rows of the command (SplashLaneRows,
  // ops::AttentionRows), and Splits a decode step's splits as the device lists
  // them. Table0 is lane 0's page table; every other lane's follows it.
  enum class Tensor : uint32_t {
    Queries, Packed, Output, Partials, Statistics, Sinks, Layout, Splits,
    Table0, Count = Table0 + kMaximumLanes
  };
  using Histories = std::array<uint32_t, kMaximumLanes>;

  AttentionShape shape;
  AttentionFixtureGeometry geometry;
  uint32_t lanes = 0;
  uint32_t rows = 0;
  std::array<uint32_t, kMaximumLanes> laneRows{};
  // A lane's staged query rows: whole pages.
  uint32_t stride = 0;
  Histories histories{};
  // The pages of each lane's history and rows.
  Histories pages{};
  uint32_t poolPages = 0;
  uint32_t extents = 0;
  // The pool's extents, extentStride() apart, at the start of the allocation.
  uint64_t poolBytes = 0;
  std::array<uint64_t, static_cast<size_t>(Tensor::Count)> sizes{};
  uint64_t bytes = 0;

  // The pages of each of `lanes` lanes of `rows` rows after their histories;
  // lanes past `lanes` have none.
  [[nodiscard]] static Histories pagesOf(uint32_t lanes, uint32_t rows,
                                         const Histories &histories) {
    if (!lanes || lanes > kMaximumLanes || !rows)
      throw std::invalid_argument("attention fixture lanes or rows are invalid");
    Histories pages{};
    for (uint32_t lane = 0; lane < kMaximumLanes; ++lane) {
      if (lane >= lanes) {
        if (histories[lane])
          throw std::invalid_argument("inactive attention fixture lane has a history");
        continue;
      }
      const uint64_t tokens = uint64_t{histories[lane]} + rows;
      if (tokens > kv::kMaximumPhysicalTokens)
        throw std::invalid_argument("attention fixture history exceeds context");
      pages[lane] = uint32_t((tokens + kv::kPageTokens - 1) / kv::kPageTokens);
    }
    return pages;
  }
  // A pool for lanes of these pages: their pages and one or two spare ones,
  // since an odd pool permits the stride-two page permutation the fixture
  // fills.
  [[nodiscard]] static uint32_t poolPagesFor(const Histories &pages) {
    uint32_t total = 0;
    for (const uint32_t lanePages : pages) total += lanePages;
    return total + 1 + total % 2;
  }

  // Scratch is the caller's: the largest workspace of the attention plans
  // it encodes. The lanes hold the rows of `laneRows`, over again past its
  // end, or with none given all of `rows`.
  [[nodiscard]] static AttentionFixturePlan make(AttentionShape shape, uint32_t lanes,
                                                 uint32_t rows, const Histories &histories,
                                                 ops::AttentionWorkspace scratch,
                                                 AttentionFixtureGeometry geometry,
                                                 std::span<const uint32_t> laneRows = {}) {
    AttentionFixturePlan plan;
    plan.shape = shape;
    plan.geometry = geometry;
    plan.lanes = lanes;
    plan.rows = rows;
    plan.histories = histories;
    plan.pages = pagesOf(lanes, rows, histories);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      plan.laneRows[lane] = laneRows.empty() ? rows : laneRows[lane % laneRows.size()];
      if (!plan.laneRows[lane] || plan.laneRows[lane] > rows)
        throw std::invalid_argument("an attention fixture's lane holds no row, or more than its rows");
    }
    plan.poolPages = poolPagesFor(plan.pages);
    const kv::Layout pool = plan.poolLayout();
    if (!pool.valid() ||
        geometry.layer >= geometry.poolLayers || !geometry.extentPages ||
        geometry.extentPages % pool.extentAlignmentPages() ||
        geometry.extentPages > SPLASH_KV_PAGE_INDEX_MASK)
      throw std::invalid_argument("attention fixture geometry is invalid");
    plan.stride = (rows + kv::kPageTokens - 1) / kv::kPageTokens * kv::kPageTokens;
    for (uint32_t lane = 0; lane < lanes; ++lane)
      plan.size(table(lane), uint64_t{plan.pages[lane]} * sizeof(SplashKvPage));
    plan.extents = (plan.poolPages + geometry.extentPages - 1) / geometry.extentPages;
    plan.poolBytes =
        uint64_t{plan.extents} * HostKvExtents::extentStride(pool, geometry.extentPages);
    const uint64_t queries =
        uint64_t{lanes} * shape.queryHeads * plan.stride * shape.headDimension * sizeof(uint16_t);
    plan.size(Tensor::Queries, queries);
    // The rows' packed projection rows, from which the reduce reads their
    // gates (zero here, whose sigmoid is a half): each query head's queries
    // and gate, then the K and V heads; and the out-projection's input rows
    // it writes.
    plan.size(Tensor::Packed, uint64_t{lanes} * rows * (2 * shape.queryHeads + 2 * shape.kvHeads) *
                                  shape.headDimension * sizeof(uint16_t));
    plan.size(Tensor::Output, uint64_t{lanes} * rows * shape.queryHeads * shape.headDimension * sizeof(uint16_t));
    plan.size(Tensor::Partials, scratch.partialsBytes);
    plan.size(Tensor::Statistics, scratch.statisticsBytes);
    plan.size(Tensor::Sinks, uint64_t{shape.queryHeads} * sizeof(float));
    plan.size(Tensor::Layout, uint64_t{kMaximumLanes} * sizeof(SplashLaneRows));
    plan.size(Tensor::Splits, sizeof(SplashAttentionSplits));
    plan.bytes = aligned(plan.poolBytes);
    for (uint64_t size : plan.sizes) {
      const uint64_t allocation = aligned(size);
      if (allocation > std::numeric_limits<uint64_t>::max() - plan.bytes)
        throw std::invalid_argument("attention fixture size overflow");
      plan.bytes += allocation;
    }
    return plan;
  }

  [[nodiscard]] static Tensor table(uint32_t lane) noexcept {
    return static_cast<Tensor>(static_cast<uint32_t>(Tensor::Table0) + lane);
  }
  [[nodiscard]] static uint64_t aligned(uint64_t bytes) {
    if (bytes > std::numeric_limits<uint64_t>::max() - kAlignment + 1)
      throw std::invalid_argument("attention fixture size overflow");
    return (bytes + kAlignment - 1) & ~(kAlignment - 1);
  }
  // Attention plans are per layer.
  [[nodiscard]] kv::Layout layout() const noexcept { return layoutOf(1); }
  [[nodiscard]] kv::Layout poolLayout() const noexcept { return layoutOf(geometry.poolLayers); }
  // Queries and output are [lane][KV head][row][query head in group][dimension].
  [[nodiscard]] uint64_t queryIndex(uint32_t lane, uint32_t head, uint32_t row,
                                    uint32_t dimension) const noexcept {
    const uint32_t group = shape.queryHeads / shape.kvHeads;
    return (((uint64_t{lane} * shape.kvHeads + head / group) * stride + row) * group +
            head % group) * shape.headDimension + dimension;
  }

private:
  [[nodiscard]] kv::Layout layoutOf(uint32_t layers) const noexcept { return attentionLayout(shape, layers); }
  void size(Tensor tensor, uint64_t value) noexcept {
    sizes[static_cast<size_t>(tensor)] = value;
  }
};

// A fixture's extents start its one allocation and its tensors are views of
// the rest; kernels reach the extents only through the lanes' page tables, so
// the allocation is addressed (metal::BufferReach), and each table names it
// (HostKvExtents::reachThrough). The attention reaches the plan's lanes'
// page tables through one lane table.
class AttentionFixture final {
public:
  using Tensor = AttentionFixturePlan::Tensor;

  AttentionFixture(metal::MetalBackend &backend, AttentionFixturePlan plan,
                   std::string_view label)
      : plan_(std::move(plan)),
        base_(backend.allocateBuffer(plan_.bytes, metal::BufferStorage::Shared, label,
                                     metal::BufferReach::Addressed)),
        pages_(HostKvExtents::contiguous(backend, plan_.poolLayout(), plan_.geometry.extentPages,
                                         plan_.extents, base_)),
        layer_(pages_.layer(plan_.geometry.layer)) {
    uint64_t offset = AttentionFixturePlan::aligned(plan_.poolBytes);
    for (size_t index = 0; index < plan_.sizes.size(); ++index) {
      if (plan_.sizes[index])
        buffers_[index] = backend.view(base_, offset, plan_.sizes[index]);
      offset += AttentionFixturePlan::aligned(plan_.sizes[index]);
    }
    uint32_t firstPage = 0;
    std::vector<metal::MetalBuffer> tables;
    for (uint32_t lane = 0; lane < plan_.lanes; ++lane) {
      for (uint32_t page = 0; page < plan_.pages[lane]; ++page)
        pageIds_[lane].push_back((2 * (firstPage + page) + 1) % plan_.poolPages);
      firstPage += plan_.pages[lane];
      tables.push_back(buffer(AttentionFixturePlan::table(lane)));
    }
    tables_ = ops::laneTable({tables});
  }

  // Zeroes the allocation, then writes the page tables, the lanes' layout,
  // every lane's history and rows' K/V into its pages, the rows' as a q/k
  // projection stores them before the attention, and their queries. Long
  // histories consult `stop` every 256 tokens; false when it stopped the
  // fill.
  bool fill(const std::function<bool()> &stop = {}) {
    std::memset(base_.contents(), 0, plan_.bytes);
    auto *layout = data<SplashLaneRows>(Tensor::Layout);
    for (uint32_t lane = 0, first = 0; lane < plan_.lanes; first += plan_.laneRows[lane++])
      layout[lane] = {first, plan_.laneRows[lane]};
    auto *queries = data<uint16_t>(Tensor::Queries);
    const uint32_t dimensions = plan_.shape.headDimension;
    for (uint32_t lane = 0; lane < plan_.lanes; ++lane) {
      pages_.writeTable(pageIds_[lane], (*tables_)[lane]);
      for (uint32_t token = 0; token < plan_.histories[lane] + plan_.rows; ++token) {
        if (token % 256 == 0 && stop && stop()) return false;
        for (uint32_t head = 0; head < plan_.shape.kvHeads; ++head) {
          const auto key = [&](uint32_t d) {
            return int((uint64_t{token} * 37 + head * 101 + d * 17 +
                        uint64_t{token} * d * 3 + lane * 7) % 255) - 127;
          };
          const auto value = [&](uint32_t d) {
            return int((uint64_t{token} * 53 + head * 79 + d * 29 +
                        uint64_t{token} * d * 5 + lane * 19) % 255) - 127;
          };
          switch (plan_.shape.format) {
          case kv::Format::Int8: {
            *scale(lane, SPLASH_KV_KEY_SCALES, head, token) = 0.006f;
            *scale(lane, SPLASH_KV_VALUE_SCALES, head, token) = 0.007f;
            auto *keys = keyRow<int8_t>(lane, head, token);
            for (uint32_t d = 0; d < dimensions; ++d) {
              keys[d] = key(d);
              *valueOf<int8_t>(lane, head, token, d) = value(d);
            }
            break;
          }
          case kv::Format::BFloat16: {
            auto *keys = keyRow<uint16_t>(lane, head, token);
            for (uint32_t d = 0; d < dimensions; ++d) {
              keys[d] = floatToBf16(key(d) * 0.006f);
              *valueOf<uint16_t>(lane, head, token, d) = floatToBf16(value(d) * 0.007f);
            }
            break;
          }
          case kv::Format::Q4: {
            std::array<float, q4::kWidth> keys, values;
            for (uint32_t d = 0; d < q4::kWidth; ++d) {
              keys[d] = bf16ToFloat(floatToBf16(key(d) * 0.006f));
              values[d] = bf16ToFloat(floatToBf16(value(d) * 0.007f));
            }
            const auto row = [&](uint32_t tensor) {
              return q4::row(pages_, plan_.geometry.layer, tensor, page(lane, token), head, token % kv::kPageTokens);
            };
            q4::Encoded(keys).store(row(SPLASH_KV_KEYS));
            q4::Encoded(values).store(row(SPLASH_KV_VALUES));
            break;
          }
          case kv::Format::Nvfp4: {
            // BF16's values, as their pages' blocks store them.
            std::vector<float> keys(dimensions), values(dimensions);
            for (uint32_t d = 0; d < dimensions; ++d) {
              keys[d] = bf16ToFloat(floatToBf16(key(d) * 0.006f));
              values[d] = bf16ToFloat(floatToBf16(value(d) * 0.007f));
            }
            const auto row = [&](uint32_t tensor) {
              return pages_.row<uint8_t>(plan_.geometry.layer, tensor, page(lane, token), head,
                                         token % kv::kPageTokens);
            };
            nvfp4::storeRow(keys, row(SPLASH_KV_KEYS), row(SPLASH_KV_KEY_SCALES));
            nvfp4::storeRow(values, row(SPLASH_KV_VALUES), row(SPLASH_KV_VALUE_SCALES));
            break;
          }
          // The rotated formats' pages are the attention tests' own
          // (RotatedKv.hpp).
          case kv::Format::Rotated8:
          case kv::Format::RotatedK8V4:
          case kv::Format::Rotated4:
            throw std::invalid_argument("the attention fixture fills no rotated format's pages");
          }
        }
      }
      for (uint32_t row = 0; row < plan_.rows; ++row) {
        for (uint32_t head = 0; head < plan_.shape.queryHeads; ++head)
          for (uint32_t d = 0; d < dimensions; ++d)
            queries[plan_.queryIndex(lane, head, row, d)] = floatToBf16(
                float(int((row * 43 + head * 67 + d * 11 + head * d * 7 + lane * 29) % 1019) -
                      509) /
                1018.0f);
      }
    }
    for (uint32_t head = 0; head < plan_.shape.queryHeads; ++head)
      data<float>(Tensor::Sinks)[head] = 0.5f * float(head % 7) - 1.0f;
    return true;
  }

  // Each lane's rows after its history, as the runtime describes a command's
  // sequences: their staging is the fixture's, lane after lane.
  [[nodiscard]] std::array<kv::ChunkedPrefillParams, AttentionFixturePlan::kMaximumLanes> sequences() const {
    std::array<kv::ChunkedPrefillParams, AttentionFixturePlan::kMaximumLanes> chunks{};
    for (uint32_t lane = 0; lane < plan_.lanes; ++lane)
      chunks[lane] = ops::PagedAttention::chunkParams(plan_.histories[lane], plan_.rows, plan_.stride,
                                                      plan_.pages[lane]);
    return chunks;
  }
  // The command's rows, at most: each lane's after the lanes' before it.
  [[nodiscard]] ops::AttentionRows rows() const {
    return {buffer(Tensor::Layout), plan_.lanes * plan_.rows, {}, buffer(Tensor::Splits)};
  }
  // The workspace the fixture holds, which a plan's dispatches must fit.
  [[nodiscard]] ops::AttentionWorkspace workspace() const noexcept {
    return {plan_.sizes[static_cast<size_t>(Tensor::Partials)], plan_.sizes[static_cast<size_t>(Tensor::Statistics)]};
  }
  // The plan of every lane's rows on `plans`' device: a decode step's lanes,
  // or a prompt chunk's sequences.
  [[nodiscard]] ops::AttentionPlan attentionPlan(const ops::ExecutionPlans &plans, ops::StepKind step) const {
    const auto chunks = sequences();
    return plans.attention(std::span(chunks).first(plan_.lanes), plan_.shape.queryHeads, plan_.layout(), workspace(),
                           step, plan_.shape.variant);
  }

  // The device's list of the splits of a plan that leaves them to it, which
  // every layer that runs the plan reads: before the first one's attention.
  void addStepSplits(metal::CommandGraph &graph, const ops::AttentionPlan &attention) const {
    if (attention.stepSplits()) ops::PagedAttention::addStepSplits(graph, attention, rows());
  }
  // The splits of each tile, or part of one, of every lane as `attention`
  // plans them, or as the device listed them last.
  [[nodiscard]] std::vector<uint32_t> laneSplits(const ops::AttentionPlan &attention) const {
    std::vector<uint32_t> splits;
    for (uint32_t lane = 0; lane < plan_.lanes; ++lane)
      splits.push_back(attention.stepSplits() ? data<SplashAttentionSplits>(Tensor::Splits)->split_count[lane]
                                              : attention.sequences()[lane].splits);
    return splits;
  }

  // The attention of every lane's rows, encoded as the runtime encodes a
  // command's sequences after their q/k projection, through block lists
  // (sparse plans) when `blocks` has them: lane l's tiles from list
  // blocks.list + l x laneLists on, by default the lists of its rows' tiles'
  // parts (kv::attentionLists).
  void addGraph(metal::CommandGraph &graph, const ops::AttentionPlan &attention,
                const ops::AttentionBlocks &blocks = {}, uint32_t laneLists = 0) const {
    const auto chunks = sequences();
    const std::span<const kv::ChunkedPrefillParams> lanes = std::span(chunks).first(plan_.lanes);
    std::array<ops::AttentionHistory, AttentionFixturePlan::kMaximumLanes> histories{};
    for (uint32_t lane = 0; lane < plan_.lanes; ++lane) {
      histories[lane] = {layer_, blocks};
      if (blocks.stride) histories[lane].blocks.list += lane * (laneLists ? laneLists : kv::attentionLists(plan_.rows));
    }
    (void)ops::PagedAttention::addAttention(graph, attention, buffer(Tensor::Queries), buffer(Tensor::Partials),
                                            buffer(Tensor::Statistics), lanes, tables_,
                                            std::span(histories).first(plan_.lanes), rows(),
                                            {buffer(Tensor::Packed), buffer(Tensor::Output)}, sinks(attention.sinks));
  }

  [[nodiscard]] const AttentionFixturePlan &plan() const noexcept { return plan_; }
  // The plan's lanes' page tables, a lane table.
  [[nodiscard]] const ops::LaneTable &pageTables() const noexcept { return tables_; }
  [[nodiscard]] metal::MetalBuffer buffer(Tensor tensor) const {
    return buffers_[static_cast<size_t>(tensor)];
  }

  // A lane's token in its page: one KV head's row of keys, one of its values
  // in the layout's value order, and its scale of keys or values
  // (SPLASH_KV_KEY_SCALES or SPLASH_KV_VALUE_SCALES), INT8 only.
  template <typename T>
  [[nodiscard]] T *keyRow(uint32_t lane, uint32_t head, uint32_t token) const {
    return slab<T>(lane, SPLASH_KV_KEYS, token) +
           splash_kv_key_element(head, token % kv::kPageTokens, 0, plan_.shape.headDimension);
  }
  template <typename T>
  [[nodiscard]] T *valueOf(uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) const {
    return slab<T>(lane, SPLASH_KV_VALUES, token) +
           pages_.valueElement(head, token % kv::kPageTokens, dimension);
  }
  [[nodiscard]] float *scale(uint32_t lane, uint32_t tensor, uint32_t head,
                             uint32_t token) const {
    return slab<float>(lane, tensor, token) +
           splash_kv_scale_element(head, token % kv::kPageTokens);
  }
  // The pool's extents, and the page of a lane's token in them.
  [[nodiscard]] const HostKvExtents &pool() const noexcept { return pages_; }
  [[nodiscard]] uint32_t page(uint32_t lane, uint32_t token) const {
    return pageIds_[lane][token / kv::kPageTokens];
  }

private:
  template <typename T> T *data(Tensor tensor) const {
    return static_cast<T *>(buffer(tensor).contents());
  }
  // The layer's sinks for a plan whose reduce adds them, none otherwise.
  [[nodiscard]] metal::MetalBuffer sinks(bool added) const {
    return added ? buffer(Tensor::Sinks) : metal::MetalBuffer{};
  }
  template <typename T> T *slab(uint32_t lane, uint32_t tensor, uint32_t token) const {
    return pages_.slab<T>(plan_.geometry.layer, tensor, page(lane, token));
  }

  AttentionFixturePlan plan_;
  metal::MetalBuffer base_;
  HostKvExtents pages_;
  SplashKvLayer layer_;
  std::array<metal::MetalBuffer, static_cast<size_t>(Tensor::Count)> buffers_{};
  std::array<std::vector<uint32_t>, AttentionFixturePlan::kMaximumLanes> pageIds_;
  ops::LaneTable tables_;
};

// Moves one block of SPLASH_ATTENTION_BLOCK_TOKENS tokens of layer `layer`,
// every KV head's keys, values and their scales, where its format has them, from place
// fromPlace of page fromPage of `from` to place toPlace of page toPage of
// `to`: extents of `layout`, whose values are token-major, so that a head's
// block is one run of each tensor. As a page whose blocks a spilled request
// reads from its block cache no longer holds them, the source is left with
// the complement of every byte it held: a kernel that still reads the block
// there reads other bits.
inline void moveBlock(kv::Layout layout, uint32_t layer, const HostKvExtents &from, uint32_t fromPage,
                      uint32_t fromPlace, const HostKvExtents &to, uint32_t toPage, uint32_t toPlace) {
  if (!layout.valuesTokenMajor)
    throw std::invalid_argument("a block of values in dimension order is not one run");
  constexpr uint32_t tokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  // A block's tokens are a run of their rows in every tensor
  // (HostKvExtents::row); a grouped plane's, a run of each of its parts
  // (kv::Layout::tokenParts), which a head's slab holds one after another.
  for (uint32_t head = 0; head < layout.kvHeads; ++head)
    for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor) {
      const std::array<uint64_t, 2> parts = tensor % 2
                                                ? std::array<uint64_t, 2>{layout.scaleBytesPerTokenHead(), 0}
                                                : layout.tokenParts(tensor == SPLASH_KV_VALUES);
      uint64_t headBytes = 0;
      for (const uint64_t part : parts) headBytes += part * kv::kPageTokens;
      for (uint64_t offset = head * headBytes; const uint64_t part : parts) {
        const uint64_t bytes = uint64_t{tokens} * part;
        if (bytes) {
          std::byte *moved = from.slab<std::byte>(layer, tensor, fromPage) + offset + fromPlace * bytes;
          std::copy_n(moved, bytes, to.slab<std::byte>(layer, tensor, toPage) + offset + toPlace * bytes);
          std::for_each_n(moved, bytes, [](std::byte &byte) { byte = ~byte; });
        }
        offset += part * kv::kPageTokens;
      }
    }
}

} // namespace splash::test

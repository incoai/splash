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

// Every lane's history and rows in a pool's extents, and the production attention over them.
namespace splash::test {

// Token-major values are the sparse attention's.
struct AttentionShape final {
  uint32_t queryHeads = 0;
  uint32_t kvHeads = 0;
  uint32_t headDimension = 0;
  kv::Format format = kv::Format::Int8;
  bool valuesTokenMajor = false;
  ops::AttentionVariant variant{};
};
[[nodiscard]] inline kv::Layout attentionLayout(const AttentionShape &shape, uint32_t layers = 1) noexcept {
  return {.attentionLayers = layers,
          .kvHeads = shape.kvHeads,
          .headDimension = shape.headDimension,
          .format = shape.format,
          .valuesTokenMajor = shape.valuesTokenMajor,
          .reads = shape.valuesTokenMajor ? kv::Reads::SelectedBlocks : kv::Reads::EveryPage};
}

struct AttentionFixtureGeometry final {
  uint32_t poolLayers = 0;
  uint32_t layer = 0;
  uint32_t extentPages = 0;
};

// Lane l holds laneRows[l] of `rows` rows. One shared allocation holds the pool's extents, then the tensors.
struct AttentionFixturePlan final {
  static constexpr uint32_t kMaximumLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  static constexpr uint64_t kAlignment = 16 * 1024;
  // Table0 is lane 0's page table; the others follow it.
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
  // Whole pages.
  uint32_t stride = 0;
  Histories histories{};
  Histories pages{};
  uint32_t poolPages = 0;
  uint32_t extents = 0;
  uint64_t poolBytes = 0;
  std::array<uint64_t, static_cast<size_t>(Tensor::Count)> sizes{};
  uint64_t bytes = 0;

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
  // An odd pool permits the stride-two permutation the fixture fills.
  [[nodiscard]] static uint32_t poolPagesFor(const Histories &pages) {
    uint32_t total = 0;
    for (const uint32_t lanePages : pages) total += lanePages;
    return total + 1 + total % 2;
  }

  // `laneRows` repeats past its end; none gives every lane all of `rows`. Scratch is the caller's.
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
    // The gates are zero here, a sigmoid of a half.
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

// Kernels reach the extents only through the page tables, so the allocation is addressed and each table names it.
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

  // Long histories consult `stop` every 256 tokens; false when it stopped the fill.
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
            for (uint32_t d = 0; d < dimensions; ++d) {
              *keyOf<int8_t>(lane, head, token, d) = key(d);
              *valueOf<int8_t>(lane, head, token, d) = value(d);
            }
            break;
          }
          case kv::Format::BFloat16: {
            for (uint32_t d = 0; d < dimensions; ++d) {
              *keyOf<uint16_t>(lane, head, token, d) = floatToBf16(key(d) * 0.006f);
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
          // Codes of any level, for the timing sweep; the attention tests fill these themselves (RotatedKv.hpp).
          case kv::Format::Rotated8:
          case kv::Format::RotatedK8V4:
          case kv::Format::Rotated4: {
            const kv::FormatFacts &facts = *kv::formatFacts(plan_.shape.format);
            const uint32_t at = token % kv::kPageTokens, D = dimensions, N = kv::kPageTokens;
            for (const uint32_t tensor : {SPLASH_KV_KEYS, SPLASH_KV_VALUES}) {
              const bool values = tensor == SPLASH_KV_VALUES;
              *scale(lane, values ? SPLASH_KV_VALUE_SCALES : SPLASH_KV_KEY_SCALES, head, token) =
                  (values ? 0.007f : 0.006f) * (1.0f + 0.01f * float(token % 13));
              const bool eight = (values && facts.valueBits ? facts.valueBits : facts.dataBits) == 8;
              auto *data = slab<uint8_t>(lane, tensor, token) + head * N * (eight ? D : D / 2 + D / 32);
              for (uint32_t d = 0; d < D; ++d) {
                const int level = values ? value(d) : key(d);
                if (eight) {
                  data[values ? d * N + at : at * D + d] = uint8_t(int8_t(level));
                  continue;
                }
                uint8_t &byte = data[values ? d / 2 * N + at : at * (D / 2) + d / 2];
                const uint8_t code = uint8_t((level >> 4) & 15);
                byte = d % 2 ? uint8_t((byte & 0x0f) | code << 4) : uint8_t((byte & 0xf0) | code);
              }
              if (!eight)
                for (uint32_t g = 0; g < D / 32; ++g)
                  data[N * D / 2 + (values ? g * N + at : at * (D / 32) + g)] =
                      uint8_t(int8_t((g + token) % 3 ? 100 + int(token % 28) : -90 - int(g)));
            }
            break;
          }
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

  [[nodiscard]] std::array<kv::ChunkedPrefillParams, AttentionFixturePlan::kMaximumLanes> sequences() const {
    std::array<kv::ChunkedPrefillParams, AttentionFixturePlan::kMaximumLanes> chunks{};
    for (uint32_t lane = 0; lane < plan_.lanes; ++lane)
      chunks[lane] = ops::PagedAttention::chunkParams(plan_.histories[lane], plan_.rows, plan_.pages[lane]);
    return chunks;
  }
  [[nodiscard]] ops::AttentionRows rows() const {
    return {buffer(Tensor::Layout), plan_.lanes * plan_.rows, {}, buffer(Tensor::Splits)};
  }
  [[nodiscard]] ops::AttentionWorkspace workspace() const noexcept {
    return {plan_.sizes[static_cast<size_t>(Tensor::Partials)], plan_.sizes[static_cast<size_t>(Tensor::Statistics)]};
  }
  [[nodiscard]] ops::AttentionPlan attentionPlan(const ops::ExecutionPlans &plans, ops::StepKind step) const {
    const auto chunks = sequences();
    return plans.attention(std::span(chunks).first(plan_.lanes), plan_.shape.queryHeads, plan_.layout(), workspace(),
                           step, plan_.shape.variant);
  }

  // Before the first attention of a plan that leaves its splits to the device.
  void addStepSplits(metal::CommandGraph &graph, const ops::AttentionPlan &attention) const {
    if (attention.stepSplits()) ops::PagedAttention::addStepSplits(graph, attention, rows());
  }
  // What `attention` plans, or what the device listed last.
  [[nodiscard]] std::vector<uint32_t> laneSplits(const ops::AttentionPlan &attention) const {
    std::vector<uint32_t> splits;
    for (uint32_t lane = 0; lane < plan_.lanes; ++lane)
      splits.push_back(attention.stepSplits() ? data<SplashAttentionSplits>(Tensor::Splits)->split_count[lane]
                                              : attention.sequences()[lane].splits);
    return splits;
  }

  // Lane l reads its lists from blocks.list + l x laneLists on.
  void addGraph(metal::CommandGraph &graph, const ops::AttentionPlan &attention,
                const ops::AttentionBlocks &blocks = {}, uint32_t laneLists = 0) const {
    const auto chunks = sequences();
    const std::span<const kv::ChunkedPrefillParams> lanes = std::span(chunks).first(plan_.lanes);
    std::array<ops::AttentionHistory, AttentionFixturePlan::kMaximumLanes> histories{};
    for (uint32_t lane = 0; lane < plan_.lanes; ++lane) {
      histories[lane] = {layer_, blocks};
      if (blocks.stride)
        histories[lane].blocks.list += lane * (laneLists ? laneLists : attention.sequences()[lane].lists());
    }
    (void)ops::PagedAttention::addAttention(graph, attention, buffer(Tensor::Queries), buffer(Tensor::Partials),
                                            buffer(Tensor::Statistics), lanes, tables_,
                                            std::span(histories).first(plan_.lanes), rows(),
                                            {buffer(Tensor::Packed), buffer(Tensor::Output)}, sinks(attention.sinks));
  }

  [[nodiscard]] const AttentionFixturePlan &plan() const noexcept { return plan_; }
  [[nodiscard]] const ops::LaneTable &pageTables() const noexcept { return tables_; }
  [[nodiscard]] metal::MetalBuffer buffer(Tensor tensor) const {
    return buffers_[static_cast<size_t>(tensor)];
  }

  template <typename T>
  [[nodiscard]] T *keyOf(uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) const {
    return slab<T>(lane, SPLASH_KV_KEYS, token) +
           pages_.keyElement(head, token % kv::kPageTokens, dimension);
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
  [[nodiscard]] const HostKvExtents &pool() const noexcept { return pages_; }
  [[nodiscard]] uint32_t page(uint32_t lane, uint32_t token) const {
    return pageIds_[lane][token / kv::kPageTokens];
  }

private:
  template <typename T> T *data(Tensor tensor) const {
    return static_cast<T *>(buffer(tensor).contents());
  }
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

// Leaves the complement of the block's bytes behind, so that a read of the old place shows.
inline void moveBlock(kv::Layout layout, uint32_t layer, const HostKvExtents &from, uint32_t fromPage,
                      uint32_t fromPlace, const HostKvExtents &to, uint32_t toPage, uint32_t toPlace) {
  if (!layout.valuesTokenMajor)
    throw std::invalid_argument("a block of values in dimension order is not one run");
  constexpr uint32_t tokens = SPLASH_ATTENTION_BLOCK_TOKENS;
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

#pragma once

#include "Checked.hpp"
#include "ops/PagedKv.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace splash::kv {

// Bytes from the start of a page's tier slot (model::SlotFile).
struct SlotRange final {
  uint64_t offset = 0;
  uint64_t bytes = 0;

  bool operator==(const SlotRange &) const = default;
};

// How a block's components sit in their tier slots; `pages` is any storage with PageStorage's spans.
// Version 0, for a layout that cannot spill: the component's PageStorage::blockSpans in order.
// Version 1: the index, padded to kReadAlignmentBytes, then record (layer, block) at
// (8 layer + block) pitch: the block's keys, key scales, values and value scales, head by head. The
// pitch is the least alignUp(recordBytes, 2^j) at which a record spans the fewest aligned units.
class SlotFormat final {
public:
  static constexpr uint64_t kReadAlignmentBytes = kSlotReadAlignmentBytes;
  // Per layer.
  static constexpr uint32_t kBlocksPerPage = 1u << SPLASH_ATTENTION_LOCATION_BLOCK_BITS;
  // One layer's, SPLASH_KV_KEYS to SPLASH_KV_VALUE_SCALES; BF16's scales are empty.
  using LayerSpans = std::array<std::span<std::byte>, 4>;

  // Version 1 when the layout is spillable.
  explicit SlotFormat(const Layout &layout);

  [[nodiscard]] uint32_t version() const noexcept { return recordBytes_ ? 1 : 0; }
  [[nodiscard]] const Layout &layout() const noexcept { return layout_; }
  // Before model::SlotFile::slotBytesFor rounds it up.
  [[nodiscard]] uint64_t payloadBytes(Component component = Component::Base) const;
  // Byte lengths in slot order, each checksummed by a persistent file; one for version 0.
  [[nodiscard]] std::vector<uint64_t> segments(Component component = Component::Base) const;

  // Version 1 only: std::logic_error for version 0, std::out_of_range past the page.
  [[nodiscard]] SlotRange indexRange() const;
  [[nodiscard]] uint64_t recordBytes() const;
  // Tests.
  [[nodiscard]] uint64_t recordPitch() const;
  [[nodiscard]] SlotRange recordRange(uint32_t layer, uint32_t block) const;
  [[nodiscard]] SlotRange layerRange(uint32_t layer) const;

  // In slot order, with the zeros between.
  template <class Pages>
  [[nodiscard]] std::vector<std::span<const std::byte>>
  transferSpans(const Pages &pages, std::span<const uint32_t> block, Component component = Component::Base) const;
  // std::invalid_argument for another payload size.
  template <class Pages>
  void scatterPage(std::span<const std::byte> payload, const Pages &pages, std::span<const uint32_t> block,
                   Component component = Component::Base) const;
  // Version 1 only; std::invalid_argument for bytes or spans of other sizes.
  void scatterIndex(std::span<const std::byte> index, std::span<const std::span<std::byte>> indexSpans) const;
  // Into block `place` of the layer.
  void scatterRecord(std::span<const std::byte> record, const LayerSpans &layer, uint32_t place) const;
  void scatterLayer(std::span<const std::byte> records, const LayerSpans &layer) const;

private:
  // Version 1: the index, then every record, the zeros between.
  [[nodiscard]] std::vector<std::span<const std::byte>> recordOrder(std::span<const std::span<std::byte>> index,
                                                                   std::span<const LayerSpans> layers) const;
  // std::invalid_argument unless the spans hold the payload exactly.
  static void scatterInOrder(std::span<const std::byte> payload, std::span<const std::span<std::byte>> spans);
  // std::logic_error for version 0.
  void requireRecords() const;

  Layout layout_;
  // All zero for version 0.
  uint64_t recordBytes_ = 0;
  uint64_t recordPitch_ = 0;
  uint64_t recordsOffset_ = 0;
};

template <class Pages>
std::vector<std::span<const std::byte>> SlotFormat::transferSpans(const Pages &pages, std::span<const uint32_t> block,
                                                                 Component component) const {
  if (!version()) {
    const std::vector<std::span<std::byte>> spans = pages.blockSpans(block, component);
    return {spans.begin(), spans.end()};
  }
  const uint32_t page = block.front();
  std::vector<LayerSpans> layers(layout_.attentionLayers);
  for (uint32_t layer = 0; layer < layout_.attentionLayers; ++layer) layers[layer] = pages.layerSpans(page, layer);
  return recordOrder(pages.indexSpans(page), layers);
}

template <class Pages>
void SlotFormat::scatterPage(std::span<const std::byte> payload, const Pages &pages, std::span<const uint32_t> block,
                             Component component) const {
  if (payload.size() != payloadBytes(component))
    throw std::invalid_argument("a KV slot's payload has another size");
  if (!version()) {
    scatterInOrder(payload, pages.blockSpans(block, component));
    return;
  }
  const uint32_t page = block.front();
  const SlotRange index = indexRange();
  scatterIndex(payload.subspan(index.offset, index.bytes), pages.indexSpans(page));
  for (uint32_t layer = 0; layer < layout_.attentionLayers; ++layer) {
    const SlotRange records = layerRange(layer);
    scatterLayer(payload.subspan(records.offset, records.bytes), pages.layerSpans(page, layer));
  }
}

} // namespace splash::kv

#pragma once

// Streams a prefill's index-only history pages into staging one attention layer at a time.
// The host steps of the command in flight own its reads, the engine thread the stream between commands.

#include "Checked.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/KvExtent.h"
#include "model/KvReadStats.hpp"
#include "model/Model.hpp"
#include "model/SsdReaders.hpp"
#include "ops/KvSlotFormat.hpp"
#include "ops/PagedAttention.hpp"

#include <cstdint>
#include <memory>
#include <span>

namespace splash::model {

struct PrefillKv final {
  metal::MetalBuffer table;
  SplashKvLayer kv{};
};

// The attention layers a command streams, [first, end) of the pool's.
struct AttentionLayers final {
  uint32_t first = 0, end = 0;
};

class KvHistoryStream final {
public:
  // `layout`, `extentPages` and `format` are the pool's. Throws std::invalid_argument for a layout that cannot spill or
  // buffers other than 1 or 2.
  KvHistoryStream(metal::MetalBackend &backend, metal::AllocationAdmission admission, const kv::Layout &layout,
                  uint32_t extentPages, std::shared_ptr<SsdReaders> readers, kv::SlotFormat format,
                  uint32_t buffers, uint32_t maxContextTokens = kv::kMaximumLogicalTokens);
  ~KvHistoryStream();
  KvHistoryStream(const KvHistoryStream &) = delete;
  KvHistoryStream &operator=(const KvHistoryStream &) = delete;
  // One buffer's page table bytes in either extent size, as the memory plan is made before the pool's.
  [[nodiscard]] static constexpr uint64_t tableBytes(const kv::Layout &layout,
                                                     uint32_t maxContextTokens = kv::kMaximumLogicalTokens) {
    return layout.mostOverExtents([maxContextTokens](uint32_t extentPages) {
      return alignUp(stagedPages(extentPages, maxContextTokens) * sizeof(SplashKvPage));
    });
  }

  // Between commands: staging for `pages` pages, or a refusal with nothing changed. It stays until releaseIdle(), which
  // returns its bytes.
  [[nodiscard]] ModelMemoryAdmission reserve(uint32_t pages);
  // Whether reserve(pages) would allocate nothing.
  [[nodiscard]] bool holds(uint32_t pages) const noexcept;
  // The bytes reserve(pages) would allocate now.
  [[nodiscard]] uint64_t shortfallBytes(uint32_t pages) const noexcept;
  uint64_t releaseIdle();

  // Starts the first layer's reads of the sources' pages before commandPages. Where listEntries is below the pages'
  // block count, a layer's reads wait for addLayer's lists and take just the pages they name.
  void begin(const KvPageSources &sources, uint32_t commandPages, const metal::MetalBuffer &poolTable,
             std::span<const SplashKvLayer> poolLayers, AttentionLayers layers, uint64_t listEntries = 0);
  // A host step that finishes the layer's reads and, with two buffers, starts the next layer's; returns the staged
  // table and layer.
  [[nodiscard]] PrefillKv addLayer(metal::CommandGraph &graph, uint32_t layer,
                                   const ops::AttentionBlocks &blocks = {}, uint32_t count = 0);
  // After a chunk's store: copies its pages into staging and, with the layer's first chunk, every Full page before
  // them.
  void addChunk(metal::CommandGraph &graph, uint32_t layer, uint32_t firstPage, uint32_t pages);
  // After a layer's attention: with one buffer, starts the next layer's reads.
  void addLayerEnd(metal::CommandGraph &graph, uint32_t layer);
  // Once the command completed, failed or was abandoned: cancels and drains its reads before staging may change;
  // returns the blocks it could not read, once for every layer that failed to.
  [[nodiscard]] KvStreamResult end();

  [[nodiscard]] KvHistoryStreamStats stats() const;

private:
  // One for each page of the longest sequence, in whole extents.
  [[nodiscard]] static constexpr uint64_t stagedPages(
      uint32_t extentPages, uint32_t maxContextTokens = kv::kMaximumLogicalTokens) noexcept {
    const uint64_t most = kv::pagesOf(uint64_t{maxContextTokens} + SPLASH_SPECULATIVE_SCRATCH_TOKENS);
    return (most + extentPages - 1) / extentPages * extentPages;
  }

  struct Impl;
  std::shared_ptr<Impl> impl_;
};

} // namespace splash::model

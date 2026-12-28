#pragma once

// One command's reads of K/V whose pages hold only their index (kv::PageForm::Index). The command
// owns it, and the page sources it reaches, until it completed, failed or was abandoned.

#include "metal/CommandGraph.hpp"
#include "model/KvHistoryStream.hpp"
#include "model/KvReadStats.hpp"
#include "model/Model.hpp"
#include "ops/PagedAttention.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

class KvBlockCache;

class SpilledKvReads final {
public:
  // Changes nothing.
  SpilledKvReads() = default;
  // A decode command's: `lanes` by batch lane, null for one whose pages all hold their K/V.
  SpilledKvReads(KvBlockCache &cache, std::vector<std::shared_ptr<const KvPageSources>> lanes,
                 metal::MetalBuffer locations);
  // A short prefill command's: resolves spilled blocks of `sequence` through the hot block cache.
  SpilledKvReads(KvBlockCache &cache, uint32_t sequence, std::shared_ptr<const KvPageSources> sources,
                 metal::MetalBuffer locations);
  // A prefill command's: streams the history of lane `sequence` up to page `pages`.
  SpilledKvReads(KvHistoryStream &stream, uint32_t sequence, std::shared_ptr<const KvPageSources> sources,
                 uint32_t pages, metal::MetalBuffer poolTable, std::span<const SplashKvLayer> poolLayers,
                 AttentionLayers layers);
  ~SpilledKvReads();
  SpilledKvReads(const SpilledKvReads &) = delete;
  SpilledKvReads &operator=(const SpilledKvReads &) = delete;

  // Some lane of the command holds an Index page.
  [[nodiscard]] bool active() const noexcept;
  // The prefill lane whose spilled blocks are resolved through the hot block cache, if any.
  [[nodiscard]] std::optional<uint32_t> locatedSequence() const noexcept { return locatedSequence_; }
  // The lists with their entries' locations, between a layer's block lists and its attention.
  [[nodiscard]] ops::AttentionBlocks verify(metal::CommandGraph &graph, uint32_t layer,
                                            const ops::AttentionBlocks &blocks, uint32_t laneLists);
  // Resolves a row window of the located prefill sequence's block lists through the hot block cache.
  [[nodiscard]] ops::AttentionBlocks locatePrefill(metal::CommandGraph &graph, uint32_t layer,
                                                   const ops::AttentionBlocks &blocks, uint32_t listCount);
  // The K/V a chunk's attention reads after its store: staged for Index pages, else `pool`.
  [[nodiscard]] PrefillKv prefill(metal::CommandGraph &graph, uint32_t layer, uint32_t sequence,
                                  uint32_t chunkFirstPage, uint32_t chunkPages, const PrefillKv &pool,
                                  const ops::AttentionBlocks &blocks, uint32_t count);
  // After a layer's attention in every chunk of the command.
  void layerEnd(metal::CommandGraph &graph, uint32_t layer);

  // Engine thread, once the command completed, failed or was abandoned and before it is encoded again.
  void end();
  // Kept by end() over every run.
  [[nodiscard]] std::span<const KvReadFailure> failures() const noexcept { return failures_; }
  [[nodiscard]] uint64_t readBytes() const noexcept { return readBytes_; }

private:
  KvBlockCache *cache_ = nullptr;
  KvHistoryStream *stream_ = nullptr;
  // By batch lane for a decode; a prefill's streamed sequence alone.
  std::vector<std::shared_ptr<const KvPageSources>> sources_;
  metal::MetalBuffer locations_;
  std::shared_ptr<KvReadStats> stats_;
  std::optional<uint32_t> locatedSequence_;
  uint32_t sequence_ = 0;
  uint32_t pages_ = 0;
  metal::MetalBuffer poolTable_;
  std::span<const SplashKvLayer> poolLayers_;
  AttentionLayers layers_;
  // Whether this run encoded reads that end() has not ended.
  bool running_ = false;
  std::optional<uint32_t> stagedLayer_;
  PrefillKv staged_;
  std::vector<KvReadFailure> failures_;
  uint64_t readBytes_ = 0;
};

} // namespace splash::model

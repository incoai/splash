#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "ops/BufferExtent.hpp"
#include "ops/LaneTable.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

// Shared by paged and relative attention.
namespace splash::ops {

inline std::string kernelFormat(kv::Layout layout) {
  const kv::FormatFacts *facts = kv::formatFacts(layout.format);
  if (!facts) throw std::invalid_argument("invalid KV format");
  return std::string(facts->kernelPrefix);
}

inline AttentionWorkspace attentionWorkspace(uint64_t rows, uint32_t headDimension) {
  return {rows * headDimension * sizeof(float), rows * 2 * sizeof(float)};
}

// Of every KV head and part.
inline uint64_t slotRows(uint32_t queryHeads) { return uint64_t{kv::kAttentionTileRows} * queryHeads; }

// `selectedBlocks` is a row's budget, 0 if unknown.
inline uint64_t listBlocks(uint64_t visibleTokens, uint32_t rows, uint32_t selectedBlocks) {
  const uint64_t history = (visibleTokens + SPLASH_ATTENTION_BLOCK_TOKENS - 1) / SPLASH_ATTENTION_BLOCK_TOKENS;
  if (!selectedBlocks) return history;
  return std::min({history, rows * (uint64_t{selectedBlocks} + 1),
                   uint64_t{kv::attentionListStride(selectedBlocks)}});
}

inline uint64_t readPages(uint64_t visibleTokens, uint32_t windowTokens) {
  const uint64_t seen = kv::pagesOf(visibleTokens);
  return windowTokens ? std::min<uint64_t>(seen, kv::windowAttentionPages(windowTokens)) : seen;
}

// From the sequence alone. Dense sequences that share the GPU are split elsewhere, by what they all read.
inline constexpr uint32_t kSharedSplits = 32;
inline constexpr uint32_t kTilePagesPerSplit = 16;
inline constexpr uint32_t kChunkPagesPerSplit = 32;
inline uint32_t attentionSplits(uint32_t tiles, uint64_t pages, uint32_t windowTokens) {
  const uint32_t fewest = std::clamp(kSharedSplits / tiles, 1U, kSharedSplits);
  const uint32_t most = std::clamp(kAttentionSequenceSplits / tiles, fewest, kSharedSplits);
  const uint32_t splits = static_cast<uint32_t>(
      tiles == 1 ? std::clamp<uint64_t>((pages + kTilePagesPerSplit - 1) / kTilePagesPerSplit, kSharedSplits,
                                        kv::kAttentionMaximumSplits)
                 : std::clamp<uint64_t>(pages / kChunkPagesPerSplit, fewest, most));
  return windowTokens ? std::min(splits, kv::windowAttentionPages(windowTokens)) : splits;
}

inline void requireCores(const AttentionCalibration &calibration) {
  if (!calibration.cores) throw std::invalid_argument("an attention plan takes a device's cores");
}

// Heads of fewer dimensions leave room for more.
inline uint64_t residentParts(const ChunkPartCosts &part, uint32_t cores, uint32_t headDimension) {
  return std::max<uint64_t>(uint64_t{part.residentPerFourCores} * 256 / headDimension * cores / 4, 1);
}

// The splits of least modeled time for a dense chunk's parts, which read `pages` pages each. `work` is what all the
// chunk's parts read, so that a lone sequence fills the GPU and one of many takes its share.
inline uint32_t chunkSplits(const ChunkPartCosts &part, uint32_t cores, uint32_t headDimension, uint64_t combined,
                            uint64_t pages, uint64_t work, uint32_t fewest, uint32_t most) {
  const uint64_t resident = residentParts(part, cores, headDimension), parts = (work + pages - 1) / pages;
  const auto wave = [&](uint64_t live, uint64_t per) {
    const uint64_t others = (live + cores - 1) / cores - 1;
    return part.splitNs + per * (part.pageNs + others * part.corePageNs * headDimension / 256);
  };
  uint32_t best = std::min(fewest, most);
  uint64_t least = std::numeric_limits<uint64_t>::max();
  for (uint32_t splits = best; splits <= std::min<uint64_t>(most, pages); ++splits) {
    const uint64_t per = (pages + splits - 1) / splits, threadgroups = parts * splits;
    // Skip a count of which not every split reads: a smaller one takes as long.
    if ((pages + per - 1) / per != splits) continue;
    const uint64_t rest = threadgroups % resident;
    const uint64_t ns = threadgroups / resident * wave(resident, per) + (rest ? wave(rest, per) : 0) +
                        (splits > 1 ? (part.reduceNs + splits * part.combineNs) * parts / combined : 0);
    if (ns < least) {
      best = splits;
      least = ns;
    }
  }
  return best;
}

// A history longer than the GPU's caches is read in passes, so that parts share each run while it is cached. Few waves
// of parts split instead, since the end of each pass leaves some of the GPU idle.
struct ChunkRuns final {
  uint32_t passes = 1;
  uint32_t fewestSplits = 1;
};
inline ChunkRuns chunkRuns(const ChunkPartCosts &part, uint32_t cores, uint32_t headDimension, uint32_t groups,
                           uint64_t pages, uint32_t passPages) {
  const uint64_t resident = residentParts(part, cores, headDimension);
  if (!passPages || 2 * uint64_t{groups} < 3 * resident || pages < 2 * uint64_t{passPages}) return {};
  const auto runs =
      static_cast<uint32_t>(std::min<uint64_t>(pages / passPages, std::numeric_limits<uint8_t>::max()));
  return groups < 4 * resident ? ChunkRuns{.fewestSplits = runs} : ChunkRuns{.passes = runs};
}

// Where each sequence's rows start in the command's staging.
struct CommandRows final {
  std::array<uint32_t, SPLASH_MAXIMUM_BATCH_WIDTH> stageRow{};
  uint64_t bounds = 0;
  uint32_t mostRows = 0;
  uint64_t staged = 0;
  kv::ChunkedPrefillParams last{};

  // Up to the first `reach` rows of the last sequence's last KV head, `width` elements a row.
  [[nodiscard]] uint64_t rowBytes(uint64_t width, uint32_t reach) const noexcept {
    return (staged - last.chunk_stride + reach) * width * sizeof(uint16_t);
  }
};
inline CommandRows commandRows(std::span<const kv::ChunkedPrefillParams> sequences, kv::Layout layout) {
  if (sequences.empty() || sequences.size() > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid attention sequences");
  CommandRows result;
  for (size_t s = 0; s < sequences.size(); ++s) {
    const std::string_view error = kv::chunkedPrefillValidationError(sequences[s]);
    if (!error.empty()) throw std::invalid_argument(std::string(error));
    result.stageRow[s] = static_cast<uint32_t>(result.staged);
    result.bounds += sequences[s].chunk_tokens;
    result.mostRows = std::max(result.mostRows, sequences[s].chunk_tokens);
    result.staged += uint64_t{layout.kvHeads} * sequences[s].chunk_stride;
  }
  result.last = sequences.back();
  if (result.staged > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("attention staging exceeds the kernel ABI");
  return result;
}

// From row `first` of its layout entry on.
inline SplashAttentionSequence sequenceRows(const kv::ChunkedPrefillParams &chunk, const CommandRows &rows, size_t s,
                                            uint32_t first) {
  return {.committed_tokens = chunk.committed_tokens + first,
          .row_bound = chunk.chunk_tokens - first,
          .layout_row = first,
          .stage_row = rows.stageRow[s] + first,
          .chunk_stride = chunk.chunk_stride,
          .page_table_entries = chunk.page_table_entries,
          .split_count = 0,
          .first_tile = 0,
          .first_slot = 0,
          .block_stride = 0,
          .block_list = 0};
}

inline void placeTiles(kv::AttentionParams &params, uint32_t d, uint32_t first, uint32_t tiles) {
  params.sequence[d].first_tile = first;
  std::fill_n(params.tile_sequence + first, tiles, static_cast<uint8_t>(d));
}

// Of every row of a command.
inline kv::AttentionParams everyRow(std::span<const kv::ChunkedPrefillParams> sequences, const CommandRows &command,
                                    const AttentionRows &rows, SplashKvLayer layer = {}) {
  kv::AttentionParams params{.sequences = static_cast<uint32_t>(sequences.size()),
                             .first_sequence = 0,
                             .rows = rows.rows,
                             .trees = rows.tree ? 1U : 0U,
                             .last_rows = 0,
                             .kv = layer,
                             .sequence = {},
                             .tile_sequence = {}};
  for (size_t s = 0; s < sequences.size(); ++s) params.sequence[s] = sequenceRows(sequences[s], command, s, 0);
  return params;
}

// `first` and `end` are places, of which place_sequence holds one entry per 1 << entry_shift.
inline void placeParts(SplashAttentionChunkParams &params, uint32_t d, uint32_t first, uint32_t end) {
  params.attention.sequence[d].first_tile = first;
  std::fill(params.place_sequence + (first >> params.entry_shift), params.place_sequence + (end >> params.entry_shift),
            static_cast<uint8_t>(d));
}

// Parts past the rows run nothing; the workspace still reserves whole tiles, so that split and reduce agree on every
// slot.
inline uint32_t denseParts(uint32_t rows, uint32_t partsPerTile) noexcept {
  const uint32_t rowsPerPart = kv::kAttentionTileRows / partsPerTile;
  return (rows + rowsPerPart - 1) / rowsPerPart;
}

// Every part's first split comes first, then the second ones: a sequence at a time, short last splits would run amid
// the others' whole ones and take longer.
inline SplashAttentionSplits listSplits(const kv::AttentionParams &params, uint32_t kvHeads, uint32_t parts,
                                        uint32_t mostTiles = SPLASH_ATTENTION_DISPATCH_TILES) {
  SplashAttentionSplits splits{};
  uint32_t most = 0;
  for (uint32_t s = 0; s < params.sequences; ++s) {
    most = std::max(most, params.sequence[s].split_count);
    splits.first_slot[s] = params.sequence[s].first_slot;
    splits.split_count[s] = params.sequence[s].split_count;
  }
  uint32_t listed = 0;
  for (uint32_t split = 0; split < most; ++split) {
    for (uint32_t s = 0; s < params.sequences; ++s) {
      if (split >= splits.split_count[s]) continue;
      const uint32_t count = std::min(denseParts(params.sequence[s].row_bound, parts), mostTiles * parts);
      if (count > SPLASH_ATTENTION_LISTED_SPLITS - listed)
        throw std::invalid_argument("a dense attention dispatch takes more splits than it lists");
      for (uint32_t part = 0; part < count; ++part) {
        splits.sequence[listed] = static_cast<uint8_t>(s);
        splits.part[listed] = static_cast<uint16_t>(part);
        splits.index[listed++] = static_cast<uint8_t>(split);
      }
    }
  }
  splits.threadgroups[0] = kvHeads;
  splits.threadgroups[1] = listed;
  splits.threadgroups[2] = 1;
  return splits;
}

inline void requireRows(const AttentionRows &rows, const CommandRows &command, size_t sequences) {
  if (!rows.rows || rows.rows > command.bounds)
    throw std::invalid_argument("attention rows exceed their sequences' bounds");
  requireBytes(rows.layout, sequences * sizeof(SplashLaneRows), "attention layout");
  if (rows.tree) requireBytes(rows.tree, uint64_t{rows.rows} * sizeof(SplashTreeRow), "attention tree rows");
}

inline void requirePageTables(const LaneTable &tables, std::span<const kv::ChunkedPrefillParams> sequences) {
  if (!tables || tables->size() != sequences.size())
    throw std::invalid_argument("attention takes a page table per sequence");
  for (size_t s = 0; s < sequences.size(); ++s)
    requireBytes((*tables)[s], uint64_t{kv::chunkedPrefillRequiredPages(sequences[s])} * sizeof(SplashKvPage),
                 "page table");
}

inline bool sameLayer(SplashKvLayer a, SplashKvLayer b) {
  return a.extent_pages == b.extent_pages && a.offset == b.offset;
}

// A sequence runs in one dispatch or, where its plan says so, in two: its partition never depends on another's.
inline uint32_t groupDispatches(std::span<const AttentionPlan::Sequence> sequences, uint32_t workspaceSlots,
                                std::array<AttentionPlan::Dispatch, 2 * SPLASH_MAXIMUM_BATCH_WIDTH> &dispatches) {
  uint32_t count = 0;
  for (uint32_t s = 0; s < sequences.size(); ++s) {
    const AttentionPlan::Sequence &sequence = sequences[s];
    const uint32_t tiles = kv::attentionTiles(sequence.rows) - sequence.firstTile;
    if (sequence.tailSplits) {
      for (const auto &[first, part, splits] : {std::array{0U, kSplitTiles, sequence.splits},
                                               std::array{kSplitTiles, tiles - kSplitTiles, sequence.tailSplits}}) {
        if (part * splits > workspaceSlots)
          throw std::invalid_argument("the attention workspace holds no sequence's splits");
        dispatches[count++] = {.first = s, .sequences = 1, .tiles = part, .splits = splits, .slots = part * splits,
                               .firstTile = first, .partial = true};
      }
      continue;
    }
    const uint32_t slots = tiles * sequence.splits;
    if (slots > workspaceSlots)
      throw std::invalid_argument("the attention workspace holds no sequence's splits");
    if (!count || dispatches[count - 1].partial || dispatches[count - 1].slots + slots > workspaceSlots ||
        dispatches[count - 1].tiles + tiles > SPLASH_ATTENTION_DISPATCH_TILES)
      dispatches[count++] = {.first = s};
    AttentionPlan::Dispatch &dispatch = dispatches[count - 1];
    ++dispatch.sequences;
    dispatch.tiles += tiles;
    dispatch.splits = std::max(dispatch.splits, sequence.splits);
    dispatch.slots += slots;
  }
  return count;
}

// In the first `regions` slots of each page a lane's table reaches.
inline void addKvPathCommit(metal::CommandGraph &graph, std::string (*kernel)(kv::Layout), kv::Layout layout,
                            uint32_t regions, uint32_t extentPages, const LaneTable &pageTables,
                            std::span<const uint32_t> committed, uint32_t laneRows, const metal::MetalBuffer &paths) {
  const uint32_t lanes = static_cast<uint32_t>(committed.size());
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !pageTables || pageTables->size() != lanes || !regions ||
      regions > layout.pageSlots() || !extentPages || !laneRows || laneRows > SPLASH_TARGET_VERIFY_ROWS)
    throw std::invalid_argument("invalid KV path commit");
  SplashKvPathCommitParams params{.extent_pages = extentPages, .committed_tokens = {}};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const uint64_t pages = kv::pagesOf(uint64_t{committed[lane]} + laneRows);
    requireBytes((*pageTables)[lane], pages * sizeof(SplashKvPage), "page table");
    params.committed_tokens[lane] = committed[lane];
  }
  requireBytes(paths, uint64_t{lanes} * sizeof(uint32_t), "KV path commit paths");
  graph.add(kernel(layout), {paths}, params, {uint64_t{regions} * layout.kvHeads, lanes, 1},
            {layout.headDimension, 1, 1});
  graph.addresses(pageTables);
}

} // namespace splash::ops

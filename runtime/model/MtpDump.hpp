#pragma once

// MTP-drafter training data (a request's ec_dump option): for every prompt
// position, what a Gemma 4 style MTP drafter reads from its target and the
// target's answer there. One shard file a request:
//
//   0  char[8] "ECMTPDMP"
//   8  u32 version (1)
//  12  u32 header bytes: the JSON header that follows at 32
//  16  u64 data offset: where the records start, a multiple of 4096
//  24  u64 positions written: 0 until the shard is finished, then the count
//      of distinct positions it holds (the JSON's "positions" when whole)
//  32  the JSON header: format, version, positions, record_bytes,
//      data_offset, tokens, fields (name, dtype, shape, byte offset in a
//      record), layers, top_logits, model, engine, kv_format
//
// then one record a position, position p at data offset + p * record_bytes,
// little endian, its fields in this order:
//   hidden          bf16 [hidden]                 the final-normed target row (the drafter's input)
//   sliding_keys    bf16 [sliding heads, dim]     the last sliding layer's K of the position
//   sliding_values  bf16 [sliding heads, dim]     and its V
//   full_keys       bf16 [full heads, dim]        the last full layer's K
//   full_values     bf16 [full heads, dim]        and its V
//   top_ids         u32  [32]                     the 32 highest final logits' token ids, highest first
//   top_logits      f32  [32]                     and their values (softcapped, as sampling reads them)
// K/V are the pages' (dequantized from INT8 pages: q * scale), as the
// drafter's attention reads them. A record is written whole at its offset,
// so a prefill that runs a position twice (a resumed request) writes it
// again with no harm.
//
// Version 2, hidden only (a request that lists its positions,
// ModelRequest::mtpDumpPositions): the same prelude and header, the header's
// "at" the listed prompt positions, ascending, "positions" their count, and
// one record of `hidden` alone a listed position, record i (position at[i])
// at data offset + i * record_bytes. Its rows take the final norm alone: no
// head, no organ (a CORTEX organ trains on what it reads).

#include "ops/KvSlotFormat.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace splash::model {

struct MtpDumpShape final {
  static constexpr uint32_t kTopLogits = 32;
  uint32_t hidden = 0;
  uint32_t slidingLayer = 0;
  uint32_t slidingHeads = 0;
  uint32_t slidingDimension = 0;
  uint32_t fullLayer = 0;
  uint32_t fullHeads = 0;
  uint32_t fullDimension = 0;
  // A version 2 shard's: the hidden row alone.
  bool hiddenOnly = false;

  [[nodiscard]] uint64_t slidingWidth() const noexcept { return uint64_t{slidingHeads} * slidingDimension; }
  [[nodiscard]] uint64_t fullWidth() const noexcept { return uint64_t{fullHeads} * fullDimension; }
  [[nodiscard]] uint64_t recordBytes() const noexcept {
    return hiddenOnly ? 2 * uint64_t{hidden}
                      : 2 * (hidden + 2 * slidingWidth() + 2 * fullWidth()) + uint64_t{kTopLogits} * 8;
  }
};

// What the header names the shard's source by.
struct MtpDumpIdentity final {
  std::string model;    // the model's weight manifest fingerprint
  std::string engine;   // the engine build
  std::string kvFormat; // the pages' format the K/V were read from
};

// One position's fields, each as long as the shape gives it.
struct MtpDumpRecord final {
  std::span<const uint16_t> hidden;
  std::span<const uint16_t> slidingKeys;
  std::span<const uint16_t> slidingValues;
  std::span<const uint16_t> fullKeys;
  std::span<const uint16_t> fullValues;
  std::span<const uint32_t> topIds;
  std::span<const float> topLogits;
};

class MtpDumpShard final {
public:
  static constexpr uint32_t kVersion = 1;
  static constexpr uint32_t kHiddenVersion = 2;
  static constexpr uint64_t kPreludeBytes = 32;

  // Creates (or truncates) the file at `path` for `tokens`, one record each,
  // or, with `at` (a hidden-only shape's), one a listed position.
  // std::invalid_argument for positions not ascending or past the prompt,
  // std::system_error where it cannot be written.
  MtpDumpShard(const std::filesystem::path &path, const MtpDumpShape &shape, std::span<const uint32_t> tokens,
               const MtpDumpIdentity &identity, std::span<const uint32_t> at = {});
  ~MtpDumpShard();
  MtpDumpShard(const MtpDumpShard &) = delete;
  MtpDumpShard &operator=(const MtpDumpShard &) = delete;

  [[nodiscard]] const MtpDumpShape &shape() const noexcept { return shape_; }
  // The prompt's positions; the records it holds.
  [[nodiscard]] uint32_t positions() const noexcept { return positions_; }
  [[nodiscard]] uint32_t records() const noexcept { return static_cast<uint32_t>(written_.size()); }
  [[nodiscard]] uint32_t written() const noexcept { return writtenCount_; }
  [[nodiscard]] bool finished() const noexcept { return fd_ < 0; }
  // Whether it keeps a record of a position in [first, first + rows).
  [[nodiscard]] bool wants(uint32_t first, uint32_t rows) const noexcept;

  // Writes position `position`'s record (of a hidden-only shard, its hidden
  // alone); std::invalid_argument for a position past the prompt or not
  // listed, or a field of another length, std::system_error for a failed
  // write.
  void write(uint32_t position, const MtpDumpRecord &record);
  // Records the count of positions written and closes the file; again does
  // nothing.
  void finish();

private:
  MtpDumpShape shape_;
  uint32_t positions_ = 0;
  std::vector<uint32_t> at_;
  int fd_ = -1;
  uint64_t dataOffset_ = 0;
  std::vector<bool> written_;
  uint32_t writtenCount_ = 0;
  std::vector<std::byte> scratch_;
};

// Writes the hidden rows of a hidden-only shard's listed positions in [first,
// first + rows): row r's final-normed hidden row at hidden + r * shape hidden.
void writeMtpDumpHidden(MtpDumpShard &shard, uint32_t first, uint32_t rows, const uint16_t *hidden);

// Token `token` of a page's K/V of one layer (`spans`, as
// kv::PageStorage::layerSpans gives them), in `layout`, the layout the layer
// attends in (kv::Layout::layerLayout): its keys and values, [head][dimension]
// as bf16. INT8 and BF16 pages; std::invalid_argument for another format or
// spans too short.
void readMtpDumpKv(const kv::SlotFormat::LayerSpans &spans, const kv::Layout &layout, uint32_t token,
                   std::span<uint16_t> keys, std::span<uint16_t> values);

// The ids and values of `row`'s ids.size() highest values, highest first, the
// lower id first among equal ones.
void topMtpDumpLogits(std::span<const float> row, std::span<uint32_t> ids, std::span<float> values);

// topMtpDumpLogits of `rows` rows of `vocabulary` logits each, at once on
// libdispatch's threads: row r's kTopLogits ids and values at r * kTopLogits.
void topMtpDumpRows(const float *logits, uint32_t rows, uint32_t vocabulary, std::span<uint32_t> ids,
                    std::span<float> values);

// The physical page of each logical page of a request that holds the shape's
// sliding layer and its full layer (ModelBatchItem::pageTable for a layer of
// the base page, windowTables[j - 1] for one of block page j).
struct MtpDumpPages final {
  std::vector<uint32_t> sliding;
  std::vector<uint32_t> full;
};

// Writes the records of positions [first, first + rows) of `shard`, those
// inside its prompt: row r's final-normed hidden row at hidden + r * shape
// hidden, its logits at logits + r * vocabulary, its K/V from `pages` (a
// kv::PageStorage, or storage that reaches its pages as it does: layerSpans)
// of `layout` through `tables`. std::out_of_range for a position past the
// tables or on a page they do not hold.
template <class Pages>
void writeMtpDumpRows(MtpDumpShard &shard, const Pages &pages, const kv::Layout &layout, const MtpDumpPages &tables,
                      uint32_t first, uint32_t rows, const uint16_t *hidden, const float *logits,
                      uint32_t vocabulary) {
  const MtpDumpShape &shape = shard.shape();
  std::vector<uint16_t> slidingKeys(shape.slidingWidth()), slidingValues(shape.slidingWidth()),
      fullKeys(shape.fullWidth()), fullValues(shape.fullWidth());
  constexpr uint32_t k = MtpDumpShape::kTopLogits;
  rows = std::min(rows, first < shard.positions() ? shard.positions() - first : 0u);
  const auto page = [](const std::vector<uint32_t> &table, uint32_t position) {
    const uint32_t logical = position / kv::kPageTokens;
    if (logical >= table.size() || table[logical] == kv::kAbsentPage)
      throw std::out_of_range("an MTP dump position's page is not held");
    return table[logical];
  };
  // Every row's pages are held before any top logits are taken.
  for (uint32_t row = 0; row < rows; ++row) {
    page(tables.sliding, first + row);
    page(tables.full, first + row);
  }
  std::vector<uint32_t> ids(uint64_t{rows} * k);
  std::vector<float> values(ids.size());
  topMtpDumpRows(logits, rows, vocabulary, ids, values);
  const auto read = [&](const std::vector<uint32_t> &table, uint32_t layer, uint32_t position,
                        std::vector<uint16_t> &keys, std::vector<uint16_t> &kvValues) {
    // A slot's first place alone reads as the layer's view (kv::Layout::packedBase).
    if (layout.place(layer)) throw std::logic_error("an MTP dump layer sits past its slot's first place");
    readMtpDumpKv(pages.layerSpans(page(table, position), layer), layout.layerLayout(layer),
                  position % kv::kPageTokens, keys, kvValues);
  };
  for (uint32_t row = 0; row < rows; ++row) {
    const uint32_t position = first + row;
    read(tables.sliding, shape.slidingLayer, position, slidingKeys, slidingValues);
    read(tables.full, shape.fullLayer, position, fullKeys, fullValues);
    shard.write(position, {.hidden = {hidden + uint64_t{row} * shape.hidden, shape.hidden},
                           .slidingKeys = slidingKeys,
                           .slidingValues = slidingValues,
                           .fullKeys = fullKeys,
                           .fullValues = fullValues,
                           .topIds = std::span(ids).subspan(uint64_t{row} * k, k),
                           .topLogits = std::span(values).subspan(uint64_t{row} * k, k)});
  }
}

} // namespace splash::model

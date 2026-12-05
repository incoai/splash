#include "ops/DraftBridge.hpp"

#include "metal/abi/DraftBridge.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kRows = SPLASH_DRAFT_QUERY_ROWS;
constexpr uint32_t kCode = SPLASH_DRAFT_BRIDGE_CODE;
constexpr uint32_t kRank = SPLASH_DRAFT_BRIDGE_RANK;
constexpr uint32_t kThreads = metal::CommandGraph::kDefaultThreads;

DraftBridgeParams params(uint32_t lanes, uint32_t hidden) {
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH) throw std::invalid_argument("invalid draft bridge batch width");
  if (!hidden) throw std::invalid_argument("a draft bridge's rows have a width");
  return {lanes, hidden, {}};
}

} // namespace

void DraftBridge::addRead(metal::CommandGraph &graph, metal::MetalBuffer raw, metal::MetalBuffer normalized,
                          metal::MetalBuffer rms, uint32_t lanes, uint32_t hidden) {
  const DraftBridgeParams p = params(lanes, hidden);
  const uint64_t rows = uint64_t{lanes} * kRows;
  requireBytes(raw, rows * hidden * 2, "draft bridge raw rows");
  requireBytes(normalized, rows * hidden * 2, "draft bridge normalized rows");
  requireBytes(rms, rows * sizeof(float), "draft bridge row RMS");
  graph.add("draft_bridge_read", {std::move(raw), std::move(normalized), std::move(rms)}, p,
            {static_cast<uint32_t>(rows), 1, 1});
}

void DraftBridge::addCodes(metal::CommandGraph &graph, metal::MetalBuffer codes, metal::MetalBuffer codebook,
                           std::span<const uint32_t> anchors, uint32_t vocabulary) {
  const uint32_t lanes = static_cast<uint32_t>(anchors.size());
  DraftBridgeParams p = params(lanes, kCode);
  if (std::ranges::any_of(anchors, [&](uint32_t anchor) { return anchor >= vocabulary; }))
    throw std::invalid_argument("a draft bridge's anchor is a token of its codebook");
  std::ranges::copy(anchors, p.anchor);
  const uint64_t rows = uint64_t{lanes} * kRows;
  requireBytes(codes, rows * kCode * 2, "draft bridge codes");
  requireBytes(codebook, uint64_t{vocabulary} * kCode * 2, "draft bridge codebook");
  graph.add("draft_bridge_codes", {std::move(codes), std::move(codebook)}, p, {static_cast<uint32_t>(rows), 1, 1});
}

void DraftBridge::addMessage(metal::CommandGraph &graph, metal::MetalBuffer packed, metal::MetalBuffer gateBias,
                             metal::MetalBuffer message, uint32_t lanes) {
  static_cast<void>(params(lanes, kRank));
  const uint64_t rows = uint64_t{lanes} * kRows;
  requireBytes(packed, rows * 3 * kRank * 2, "draft bridge packed codes");
  requireBytes(gateBias, uint64_t{kRank} * 2, "draft bridge gate bias");
  requireBytes(message, rows * kRank * 2, "draft bridge messages");
  graph.add("draft_bridge_message", {std::move(packed), std::move(gateBias), std::move(message)},
            {static_cast<uint32_t>(rows), 1, 1});
}

void DraftBridge::addWrite(metal::CommandGraph &graph, metal::MetalBuffer raw, metal::MetalBuffer written,
                           metal::MetalBuffer rms, metal::MetalBuffer output, uint32_t lanes, uint32_t hidden) {
  const DraftBridgeParams p = params(lanes, hidden);
  const uint64_t rows = uint64_t{lanes} * kRows, values = rows * hidden;
  requireBytes(raw, values * 2, "draft bridge raw rows");
  requireBytes(written, values * 2, "draft bridge written rows");
  requireBytes(rms, rows * sizeof(float), "draft bridge row RMS");
  requireBytes(output, values * 2, "draft bridge output rows");
  graph.add("draft_bridge_write", {std::move(raw), std::move(written), std::move(rms), std::move(output)}, p,
            {static_cast<uint32_t>((values + kThreads - 1) / kThreads), 1, 1});
}

void DraftBridge::addSenderRows(metal::CommandGraph &graph, metal::MetalBuffer rows, metal::MetalBuffer weight,
                                uint32_t count, uint32_t hidden) {
  if (!count || count > kRank || !hidden) throw std::invalid_argument("invalid draft sender table rows");
  const uint64_t values = uint64_t{count} * hidden;
  requireBytes(rows, values * 2, "draft sender table rows");
  requireBytes(weight, uint64_t{hidden} * 2, "draft final norm weight");
  const DraftSenderTableParams p{.first = 0, .rows = count, .hidden = hidden, .vocabulary = 0};
  graph.add("draft_sender_table_rows", {std::move(rows), std::move(weight)}, p,
            {static_cast<uint32_t>((values + kThreads - 1) / kThreads), 1, 1});
}

void DraftBridge::addSenderStore(metal::CommandGraph &graph, metal::MetalBuffer outputs, metal::MetalBuffer table,
                                 uint32_t first, uint32_t count, uint32_t vocabulary) {
  if (!count || first > kRank || count > kRank - first || !vocabulary)
    throw std::invalid_argument("invalid draft sender table rows");
  const uint64_t values = uint64_t{count} * vocabulary;
  requireBytes(outputs, values * 2, "draft sender table head outputs");
  requireBytes(table, uint64_t{vocabulary} * kRank * 2, "draft sender table");
  const DraftSenderTableParams p{.first = first, .rows = count, .hidden = 0, .vocabulary = vocabulary};
  graph.add("draft_sender_table_store", {std::move(outputs), std::move(table)}, p,
            {static_cast<uint32_t>((values + kThreads - 1) / kThreads), 1, 1});
}

} // namespace splash::ops

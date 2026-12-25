#include "model/Inkling2LoopSteps.hpp"

#include "Checked.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/MessageGate.h"
#include "ops/MessageGate.hpp"
#include "ops/RelativeAttention.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace splash::model {
namespace {

constexpr uint32_t kChunkRows = ExecutionLimits::prefillTokenBudget;
constexpr uint32_t kMixerQueries = 3;
static_assert(kMixerQueries <= ops::MessageGate::kMaximumGates, "a layer's mixer gates run as one call");

// Places a chunk's or a decode step's scratch tensors. Persistent tensors keep disjoint bytes; the Gate and Attention
// phases never overlap in time and share one page-aligned region after them.
std::vector<Inkling2LoopSteps::Placed> place(const QwenTargetGeometry &g, const Inkling2LoopSchedule &schedule,
                                             bool decode, uint32_t chunks, uint64_t &bytes) {
  const uint64_t hidden = g.hiddenSize, kv = schedule.kvWidth;
  // Whole tiles of GGUF_TILE_COLUMNS columns, those past the KV heads' taps padding.
  const uint64_t taps =
      (uint64_t{g.attentionKvHeads} * schedule.convolutionTaps + GGUF_TILE_COLUMNS - 1) / GGUF_TILE_COLUMNS *
      GGUF_TILE_COLUMNS;
  const uint32_t rows = decode ? g.stepStorageRows() : kChunkRows;
  const ops::MessageGateScratchBytes gates = ops::MessageGate::scratchBytes(kMixerQueries, g.hiddenSize, rows);

  std::vector<Inkling2LoopSteps::Placed> placed;
  const auto append = [&](uint64_t &cursor, metal::MetalBuffer Inkling2LoopScratch::*field, uint64_t rowBytes,
                          uint64_t fixedBytes, bool carried) {
    placed.push_back({field, rowBytes, fixedBytes, carried, cursor});
    cursor += alignUp(rowBytes * rows + fixedBytes) * (carried ? chunks : 1);
  };

  uint64_t cursor = 0;
  append(cursor, &Inkling2LoopScratch::stack, bytesFor<uint16_t>(schedule.stackPlanes() * hidden), 0, true);
  append(cursor, &Inkling2LoopScratch::previous, bytesFor<uint16_t>(schedule.previousPlanes() * hidden), 0, true);
  append(cursor, &Inkling2LoopScratch::residual, bytesFor<float>(hidden), 0, true);
  append(cursor, &Inkling2LoopScratch::gateRows, sizeof(MessageGateRow), 0, false);
  append(cursor, &Inkling2LoopScratch::keyInput, bytesFor<uint16_t>(hidden), 0, false);
  append(cursor, &Inkling2LoopScratch::valueInput, bytesFor<uint16_t>(hidden), 0, false);
  append(cursor, &Inkling2LoopScratch::gateCounters, 0, gates.counters, false);
  append(cursor, &Inkling2LoopScratch::attentionCounters, 0, ops::RelativeAttention::kCountersBytes, false);
  if (decode) {
    append(cursor, &Inkling2LoopScratch::tape, bytesFor<uint16_t>(schedule.stateColumns()), 0, false);
    append(cursor, &Inkling2LoopScratch::biasTables, 0,
           schedule.weightLayers * ops::RelativeAttention::kBiasTableBytes, false);
  }

  const uint64_t transient = cursor;
  uint64_t gate = transient;
  append(gate, &Inkling2LoopScratch::mixed, bytesFor<float>(kMixerQueries * hidden), 0, false);
  append(gate, &Inkling2LoopScratch::gateSums, 0, gates.sums, false);
  append(gate, &Inkling2LoopScratch::gatedRows, 0, gates.gated, false);
  append(gate, &Inkling2LoopScratch::gateSquares, 0, gates.squares, false);

  // A layer projects its keys and values apart or as one pair, which lies over them.
  uint64_t attention = transient, pair = transient;
  if (decode) append(pair, &Inkling2LoopScratch::keyValues, bytesFor<uint16_t>(2 * kv), 0, false);
  append(attention, &Inkling2LoopScratch::keys, bytesFor<uint16_t>(kv), 0, false);
  append(attention, &Inkling2LoopScratch::values, bytesFor<uint16_t>(kv), 0, false);
  append(attention, &Inkling2LoopScratch::keyTaps, bytesFor<uint16_t>(taps), 0, false);
  append(attention, &Inkling2LoopScratch::valueTaps, bytesFor<uint16_t>(taps), 0, false);
  append(attention, &Inkling2LoopScratch::convolvedKeys, bytesFor<uint16_t>(kv), 0, false);
  append(attention, &Inkling2LoopScratch::convolvedValues, bytesFor<uint16_t>(kv), 0, false);
  bytes = std::max(gate, attention);
  return placed;
}

} // namespace

Inkling2LoopSteps::Inkling2LoopSteps(const QwenTargetGeometry &geometry, const Inkling2LoopSchedule &schedule,
                                     metal::MetalBackend &backend, uint32_t prefillChunks)
    : geometry_(geometry), backend_(backend), prefillChunks_(prefillChunks) {
  if (!prefillChunks_ || !schedule.valid() || schedule.applications() != geometry_.layers)
    throw std::invalid_argument("invalid Inkling-2-Mini step geometry");
  uint64_t prefillBytes = 0, decodeBytes = 0;
  prefillTensors_ = place(geometry_, schedule, false, prefillChunks_, prefillBytes);
  decodeTensors_ = place(geometry_, schedule, true, 1, decodeBytes);
  prefill_ = backend_.allocateBuffer(prefillBytes, metal::BufferStorage::Shared, "inkling2-prefill-scratch");
  decode_ = backend_.allocateBuffer(decodeBytes, metal::BufferStorage::Shared, "inkling2-decode-scratch");
  const metal::MetalBuffer tables = verifyScratch().biasTables;
  for (uint32_t layer = 0; layer < schedule.weightLayers; ++layer)
    biases_.push_back({backend_.view(tables, layer * ops::RelativeAttention::kBiasTableBytes,
                                     ops::RelativeAttention::kBiasTableBytes)});
}

std::vector<metal::MetalBuffer> Inkling2LoopSteps::buffers() const { return {prefill_, decode_}; }

void Inkling2LoopSteps::writeConstants(const Inkling2LoopWeights &weights) {
  if (weights.layers.size() != biases_.size())
    throw std::invalid_argument("Inkling-2-Mini weights do not match its loop and attention");
  // The counters every step finds zero.
  for (const Inkling2LoopScratch &scratch : {prefillScratch(0), verifyScratch()})
    for (const metal::MetalBuffer &counters : {scratch.gateCounters, scratch.attentionCounters})
      std::memset(counters.contents(), 0, counters.sizeBytes());
  for (size_t layer = 0; layer < biases_.size(); ++layer) {
    const metal::MetalBuffer &values = weights.layers[layer].mixer.relativeBias, &table = biases_[layer].table;
    biases_[layer].low = ops::RelativeAttention::writeBiasTable(
        {static_cast<const float *>(values.contents()), values.sizeBytes() / sizeof(float)},
        {static_cast<uint16_t *>(table.contents()), table.sizeBytes() / sizeof(uint16_t)});
  }
}

QwenTargetScratchBytes Inkling2LoopSteps::scratchBytes(const QwenTargetGeometry &geometry,
                                                       const Inkling2LoopSchedule &schedule,
                                                       uint32_t prefillChunks) {
  QwenTargetScratchBytes bytes;
  static_cast<void>(place(geometry, schedule, false, prefillChunks, bytes.prefill));
  static_cast<void>(place(geometry, schedule, true, 1, bytes.decode));
  return bytes;
}

QwenTargetScratchBytes Inkling2LoopSteps::allocatedBytes() const noexcept {
  return {prefill_.sizeBytes(), decode_.sizeBytes()};
}

Inkling2LoopScratch Inkling2LoopSteps::prefillScratch(uint32_t index) const {
  if (index >= prefillChunks_) throw std::out_of_range("Inkling-2-Mini prefill chunk");
  Inkling2LoopScratch scratch{.planeRows = kChunkRows};
  for (const Placed &tensor : prefillTensors_) {
    const uint64_t bytes = tensor.rowBytes * kChunkRows + tensor.fixedBytes;
    scratch.*tensor.field =
        backend_.view(prefill_, tensor.offset + (tensor.carried ? index * alignUp(bytes) : 0), bytes);
  }
  return scratch;
}

Inkling2LoopScratch Inkling2LoopSteps::verifyScratch() const {
  const uint32_t rows = geometry_.stepStorageRows();
  Inkling2LoopScratch scratch{.planeRows = rows};
  for (const Placed &tensor : decodeTensors_)
    scratch.*tensor.field = backend_.view(decode_, tensor.offset, tensor.rowBytes * rows + tensor.fixedBytes);
  return scratch;
}

} // namespace splash::model

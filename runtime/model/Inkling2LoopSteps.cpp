#include "model/Inkling2LoopSteps.hpp"

#include "Checked.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "ops/MessageGate.hpp"
#include "ops/RelativeAttention.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace splash::model {
namespace {

constexpr uint32_t kChunkRows = ExecutionLimits::prefillTokenBudget;
// The most queries a block mix takes: a full layer's q, k and v inputs.
constexpr uint32_t kMixerQueries = 3;
// The messages of a loop layer: its q, k, v and FFN inputs'.
constexpr uint32_t kMessages = 4;
// A layer's mixer gates run as one call (ops::MessageGate): those of a prompt
// chunk or decode step of up to kFusedRows rows fused, each gate's normalized
// inputs, rank values, partial sums and gated rows of the step's rows; those
// of a longer one tiled, each gate's gated rows in its own of the forget, gain
// and concatenation rows, fp32 rows of hiddenSize each
// (ops::MessageGate::readsNormalized). A step's scratch holds both of up to
// its most rows, the concatenation rows over the fused gates' normalized
// mixes and rank values.
static_assert(kMixerQueries <= ops::MessageGate::kMaximumGates, "a layer's mixer gates run as one call");

template <class T> constexpr uint64_t bytesFor(uint64_t elements) noexcept { return elements * sizeof(T); }

uint32_t stepRows(const QwenTargetGeometry &g, bool decode) {
  return decode ? stepStorageRows(g.stepRows()) : kChunkRows;
}

// Places a prefill chunk's or a decode step's scratch tensors. Persistent
// tensors keep disjoint bytes: carried tensors (stack, previous, residual)
// take one aligned slice per prefill chunk, read-only or reset-to-zero buffers
// (zeros, gateCounters, attentionCounters) and decode's tape stay untouched,
// messages and normalizedMessages live across attention into the FFN gate, and
// keyInput/valueInput bridge mixer inputs into attention projections. Two
// mutually exclusive transient phases — Gate (block mixes and message gates,
// with the tiled gates' gateConcat overlaid on the fused normalizedMixed +
// gateLow) and Attention (keys/values or decode's paired keyValues, dynamic
// taps, convolved K/V and prefill's relative staging) — share one
// page-aligned region after them.
std::vector<Inkling2LoopSteps::Placed> place(const QwenTargetGeometry &g, const Inkling2LoopShape &shape, bool decode,
                                             uint32_t chunks, uint64_t &bytes) {
  const Inkling2LoopSchedule schedule(shape);
  const uint64_t hidden = g.hiddenSize, kv = shape.kvWidth;
  // A full layer's dynamic taps, as their projection writes them: whole
  // tiles of GGUF_TILE_COLUMNS columns, those past its KV heads' taps
  // padding.
  const uint64_t taps =
      (uint64_t{g.attentionKvHeads} * shape.convolutionTaps + GGUF_TILE_COLUMNS - 1) / GGUF_TILE_COLUMNS *
      GGUF_TILE_COLUMNS;
  const uint64_t relative = uint64_t{g.attentionQueryHeads} * shape.relativeRank;
  const uint64_t stagedLaneRows = uint64_t{g.lanes} * (kv::kPageTokens - 1);
  const uint32_t rows = stepRows(g, decode);
  // The message gates' tensors (ops::MessageGateBuffers): the fused gates'
  // of up to kFusedRows of the rows, and past them the tiled gates'.
  const uint32_t fused = std::min(rows, ops::MessageGate::kFusedRows);
  const bool tiled = !ops::MessageGate::readsNormalized(rows);

  std::vector<Inkling2LoopSteps::Placed> placed;
  const auto add = [&](metal::MetalBuffer Inkling2LoopScratch::*field, uint64_t rowBytes, uint64_t fixedBytes,
                       bool carried, uint64_t offset) -> uint64_t {
    placed.push_back({field, rowBytes, fixedBytes, carried, offset});
    const uint64_t perSlice = alignUp(checkedAdd(checkedMultiply(rowBytes, rows, "Inkling-2-Mini scratch"), fixedBytes,
                                                 "Inkling-2-Mini scratch"));
    return checkedMultiply(perSlice, carried && !decode ? chunks : 1, "Inkling-2-Mini scratch");
  };
  const auto append = [&](uint64_t &cursor, metal::MetalBuffer Inkling2LoopScratch::*field, uint64_t rowBytes,
                          uint64_t fixedBytes, bool carried) {
    cursor = checkedAdd(cursor, add(field, rowBytes, fixedBytes, carried, cursor), "Inkling-2-Mini scratch");
  };

  uint64_t cursor = 0;
  append(cursor, &Inkling2LoopScratch::stack, bytesFor<uint16_t>(schedule.stackPlanes() * hidden), 0, true);
  append(cursor, &Inkling2LoopScratch::previous, bytesFor<uint16_t>(schedule.previousPlanes() * hidden), 0, true);
  append(cursor, &Inkling2LoopScratch::residual, bytesFor<float>(hidden), 0, true);
  append(cursor, &Inkling2LoopScratch::messages, bytesFor<float>(kMessages * hidden), 0, false);
  append(cursor, &Inkling2LoopScratch::normalizedMessages, 0, bytesFor<uint16_t>(fused * kMessages * hidden), false);
  append(cursor, &Inkling2LoopScratch::keyInput, bytesFor<uint16_t>(hidden), 0, false);
  append(cursor, &Inkling2LoopScratch::valueInput, bytesFor<uint16_t>(hidden), 0, false);
  append(cursor, &Inkling2LoopScratch::gateCounters, 0, ops::MessageGate::kCountersBytes, false);
  append(cursor, &Inkling2LoopScratch::zeros, bytesFor<uint16_t>(hidden), 0, false);
  if (decode) {
    append(cursor, &Inkling2LoopScratch::tape, bytesFor<uint16_t>(schedule.stateColumns()), 0, false);
    append(cursor, &Inkling2LoopScratch::attentionCounters, 0, ops::RelativeAttention::kCountersBytes, false);
  }

  const uint64_t transient = cursor;
  uint64_t gate = transient;
  append(gate, &Inkling2LoopScratch::mixed, bytesFor<float>(kMixerQueries * hidden), 0, false);
  // The forget and gain rows of the fused gates (three gated rows a row and
  // their partial sums) and of the tiled gates (gate 0's and gate 1's gated
  // rows).
  append(gate, &Inkling2LoopScratch::gateForget, 0,
         bytesFor<float>(std::max<uint64_t>(uint64_t{kMixerQueries} * fused, rows) * hidden), false);
  append(gate, &Inkling2LoopScratch::gateGain, 0,
         std::max(ops::MessageGate::partialSumsBytes(kMixerQueries, hidden, fused),
                  tiled ? bytesFor<float>(uint64_t{rows} * hidden) : 0),
         false);
  // The tiled gates read gateConcat alone, the fused ones normalizedMixed and
  // gateLow (ops::MessageGate::add, readsNormalized).
  const uint64_t normMixedBytes =
      add(&Inkling2LoopScratch::normalizedMixed, 0, bytesFor<uint16_t>(fused * kMixerQueries * hidden), false, gate);
  const uint64_t lowBytes =
      add(&Inkling2LoopScratch::gateLow, 0, bytesFor<uint16_t>(fused * kMixerQueries * shape.gateRank), false,
          checkedAdd(gate, normMixedBytes, "Inkling-2-Mini scratch"));
  const uint64_t concatBytes =
      tiled ? add(&Inkling2LoopScratch::gateConcat, bytesFor<uint16_t>(2 * hidden), 0, false, gate) : 0;
  gate = checkedAdd(gate, std::max(concatBytes, checkedAdd(normMixedBytes, lowBytes, "Inkling-2-Mini scratch")),
                    "Inkling-2-Mini scratch");

  uint64_t attention = transient;
  const uint64_t keysBytes = add(&Inkling2LoopScratch::keys, bytesFor<uint16_t>(kv), 0, false, attention);
  const uint64_t valuesBytes =
      add(&Inkling2LoopScratch::values, bytesFor<uint16_t>(kv), 0, false, checkedAdd(attention, keysBytes, "Inkling-2-Mini scratch"));
  uint64_t kvBytes = checkedAdd(keysBytes, valuesBytes, "Inkling-2-Mini scratch");
  // In decode, a layer projects either paired keyValues or separate keys and
  // values, never both (Inkling2LoopTarget::addAttention).
  if (decode) kvBytes = std::max(kvBytes, add(&Inkling2LoopScratch::keyValues, bytesFor<uint16_t>(2 * kv), 0, false, attention));
  attention = checkedAdd(attention, kvBytes, "Inkling-2-Mini scratch");
  append(attention, &Inkling2LoopScratch::keyTaps, bytesFor<uint16_t>(taps), 0, false);
  append(attention, &Inkling2LoopScratch::valueTaps, bytesFor<uint16_t>(taps), 0, false);
  append(attention, &Inkling2LoopScratch::convolvedKeys, bytesFor<uint16_t>(kv), 0, false);
  append(attention, &Inkling2LoopScratch::convolvedValues, bytesFor<uint16_t>(kv), 0, false);
  // A prompt chunk's attention stages its relative states and row sinks in the
  // queries' staged rows: a step's rows and, each sequence's rows taking whole
  // KV blocks, the rest of a block per lane (RuntimeArenas.cpp
  // targetTensorBytes); a decode step's prepares them in its single pass.
  if (!decode) {
    append(attention, &Inkling2LoopScratch::relativeStates, bytesFor<float>(relative),
           bytesFor<float>(stagedLaneRows * relative), false);
    append(attention, &Inkling2LoopScratch::rowSinks, bytesFor<float>(g.attentionQueryHeads),
           bytesFor<float>(stagedLaneRows * g.attentionQueryHeads), false);
  }

  bytes = std::max(gate, attention);
  return placed;
}

// Throws unless `scratch` holds the relative attention's staging of the most
// staged rows a command of `rows` rows over the runtime's lanes takes: every
// lane but the last a row, each sequence staged in whole KV blocks
// (Runtime's chunkParams), so each lane but one stages a block for a row.
void requireStaging(const Inkling2LoopScratch &scratch, const QwenTargetGeometry &g, uint32_t rows) {
  std::vector<kv::ChunkedPrefillParams> sequences;
  for (uint32_t lane = 0; lane < g.lanes; ++lane) {
    const uint32_t count = lane + 1 < g.lanes ? 1 : rows - (g.lanes - 1);
    const uint32_t stride = (count + kv::kPageTokens - 1) / kv::kPageTokens * kv::kPageTokens;
    sequences.push_back(ops::PagedAttention::chunkParams(0, count, stride, stride / kv::kPageTokens));
  }
  const ops::RelativeAttentionStagingBytes needed = ops::RelativeAttention::stagingBytes(sequences, g.kvLayout);
  if (scratch.relativeStates.sizeBytes() < needed.states || scratch.rowSinks.sizeBytes() < needed.sinks)
    throw std::logic_error("Inkling-2-Mini's step scratch holds less than its relative attention stages");
}

} // namespace

Inkling2LoopSteps::Inkling2LoopSteps(const QwenTargetGeometry &geometry, const Inkling2LoopShape &shape,
                                     metal::MetalBackend &backend, uint32_t prefillChunks)
    : geometry_(geometry), shape_(shape), backend_(backend), prefillChunks_(prefillChunks) {
  // The layers a step runs are the loop's applications.
  const Inkling2LoopSchedule schedule(shape_);
  if (!prefillChunks_ || !schedule.valid() || schedule.applications() != geometry_.layers)
    throw std::invalid_argument("invalid Inkling-2-Mini step geometry");
  uint64_t prefillBytes = 0, decodeBytes = 0;
  prefillTensors_ = place(geometry_, shape_, false, prefillChunks_, prefillBytes);
  decodeTensors_ = place(geometry_, shape_, true, 1, decodeBytes);
  prefill_ = backend_.allocateBuffer(prefillBytes, metal::BufferStorage::Shared, "inkling2-prefill-scratch");
  decode_ = backend_.allocateBuffer(decodeBytes, metal::BufferStorage::Shared, "inkling2-decode-scratch");
  writeConstants();
  requireStaging(prefillScratch(0), geometry_, kChunkRows);
}

std::vector<metal::MetalBuffer> Inkling2LoopSteps::buffers() const { return {prefill_, decode_}; }

void Inkling2LoopSteps::writeConstants() const {
  // The rows the MoE adds its weighted sum to, which nothing writes, and the
  // fused gate's counters and a decode step's attention's, which each gate
  // and each layer's attention leaves zero.
  for (const Inkling2LoopScratch &scratch : {prefillScratch(0), verifyScratch()})
    for (const metal::MetalBuffer &zeros : {scratch.zeros, scratch.gateCounters})
      std::memset(zeros.contents(), 0, zeros.sizeBytes());
  const metal::MetalBuffer attentionCounters = verifyScratch().attentionCounters;
  std::memset(attentionCounters.contents(), 0, attentionCounters.sizeBytes());
}

QwenTargetScratchBytes Inkling2LoopSteps::scratchBytes(const QwenTargetGeometry &geometry,
                                                       const Inkling2LoopShape &shape, uint32_t prefillChunks) {
  QwenTargetScratchBytes bytes;
  static_cast<void>(place(geometry, shape, false, prefillChunks, bytes.prefill));
  static_cast<void>(place(geometry, shape, true, 1, bytes.decode));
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
  const uint32_t rows = stepStorageRows(geometry_.stepRows());
  Inkling2LoopScratch scratch{.planeRows = rows};
  for (const Placed &tensor : decodeTensors_)
    scratch.*tensor.field = backend_.view(decode_, tensor.offset, tensor.rowBytes * rows + tensor.fixedBytes);
  return scratch;
}

} // namespace splash::model

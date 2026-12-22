#include "model/NemotronHMtp.hpp"

#include "Checked.hpp"
#include "ops/Embedding.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/MtpHead.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace splash::model {
namespace {

static_assert(kNemotronMtpRing + SPLASH_TARGET_VERIFY_ROWS <= SPLASH_MTP_HEAD_KEYS,
              "the head's attention holds its ring's rows and a chain's");

constexpr uint64_t kBf16 = GdnStateLayout::bfloat16Bytes;

ops::MoePlan draftPlan(const NemotronHWeights &weights, const ops::ExecutionPlans &operators) {
  if (!weights.mtp) throw std::invalid_argument("the target has no MTP head");
  const std::array<const ops::BlockMoeWeights *, 1> block{&weights.mtp->moe.routed};
  return operators.moe(weights.layout.moeBlockShape(), ops::moeRouterFormat(block), 1, ops::StepKind::Decode);
}

} // namespace

uint64_t NemotronHMtpHead::scratchBytes(const NemotronHLayout &layout, uint32_t stepRows) noexcept {
  const uint64_t row = layout.hiddenSize * kBf16, queries = layout.attentionWidth * kBf16,
                 keyValue = layout.mtpKvWidth() * kBf16, rows = contextRows(stepRows);
  uint64_t bytes = 0;
  for (const uint64_t size :
       {rows * 2 * row, rows * row, rows * row, rows * row, rows * row, rows * keyValue, kStepRows * keyValue,
        kStepRows * queries, kStepRows * queries, kStepRows * row, kStepRows * layout.intermediateSize * kBf16,
        kStepRows * row, kStepRows * row, kStepRows * layout.vocabularySize * uint64_t{sizeof(float)},
        ops::MtpHead::kArgmaxGroups * uint64_t{sizeof(float)}, ops::MtpHead::kArgmaxGroups * uint64_t{sizeof(uint32_t)}})
    bytes += alignUp(size);
  return bytes;
}

NemotronHMtpHead::NemotronHMtpHead(metal::MetalBackend &backend, const NemotronHWeights &weights,
                                   const QwenTargetGeometry &geometry, const ops::ExecutionPlans &operators)
    : backend_(backend), weights_(weights), head_(*weights.mtp), operators_(operators),
      moe_(draftPlan(weights, operators)), width_(weights.layout.hiddenSize) {
  // Every plan's storage rows lie in the buffers below.
  const uint32_t stepRows = geometry.stepRows(), rows = contextRows(stepRows);
  for (const ops::Projection *projection : {&head_.fusion, &head_.keyValue})
    if (operators.linear().storageRows(kRows, projection->shape()) > rows ||
        operators.decodeLinear().storageRows(stepRows, projection->shape()) > rows)
      throw std::invalid_argument("an MTP head's context rows do not fit its scratch");
  for (const ops::Projection *projection : {&head_.fusion, &head_.keyValue, &head_.query, &head_.output,
                                            &head_.moe.sharedUp, &head_.moe.sharedDown, &weights.logitsProjection})
    if (operators.decodeLinear().storageRows(1, projection->shape()) > kStepRows)
      throw std::invalid_argument("an MTP head's draft row does not fit its scratch");
  const NemotronHLayout &layout = weights.layout;
  const uint64_t bytes = scratchBytes(layout, stepRows);
  scratch_ = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "nemotron-mtp-head");
  clearScratch();
  uint64_t cursor = 0;
  const auto take = [&](uint64_t size) {
    const metal::MetalBuffer buffer = backend.view(scratch_, cursor, size);
    cursor += alignUp(size);
    return buffer;
  };
  const uint64_t row = width_ * kBf16, queries = layout.attentionWidth * kBf16, keyValue = layout.mtpKvWidth() * kBf16;
  input_ = take(rows * 2 * row);
  embedding_ = take(rows * row);
  hidden_ = take(rows * row);
  normalized_ = take(rows * row);
  fused_ = take(rows * row);
  keyValue_ = take(rows * keyValue);
  chain_ = take(kStepRows * keyValue);
  queries_ = take(kStepRows * queries);
  attention_ = take(kStepRows * queries);
  attended_ = take(kStepRows * row);
  shared_ = take(kStepRows * layout.intermediateSize * kBf16);
  dense_ = take(kStepRows * row);
  output_ = take(kStepRows * row);
  logits_ = take(kStepRows * layout.vocabularySize * uint64_t{sizeof(float)});
  groupValues_ = take(ops::MtpHead::kArgmaxGroups * uint64_t{sizeof(float)});
  groupIndices_ = take(ops::MtpHead::kArgmaxGroups * uint64_t{sizeof(uint32_t)});
  if (cursor != bytes) throw std::logic_error("an MTP head's scratch is not what its plan counts");
}

void NemotronHMtpHead::clearScratch() const { std::memset(scratch_.contents(), 0, scratch_.sizeBytes()); }

metal::MetalBuffer NemotronHMtpHead::rowsOf(const metal::MetalBuffer &buffer, uint32_t row, uint32_t rows) const {
  return backend_.view(buffer, uint64_t{row} * width_ * kBf16, uint64_t{rows} * width_ * kBf16);
}

metal::MetalBuffer NemotronHMtpHead::hiddenRows(const metal::MetalBuffer &state) const {
  return backend_.view(state, weights_.layout.mtpRingBytes(), uint64_t{kNemotronMtpHidden} * width_ * kBf16);
}

void NemotronHMtpHead::takeHidden(metal::CommandGraph &graph, const metal::MetalBuffer &state, uint64_t position,
                                  uint32_t row) const {
  ops::RowCopy::add(graph, hiddenRows(state), {static_cast<uint32_t>(position % kNemotronMtpHidden), width_, 0},
                    hidden_, {row, width_, 0}, 1, width_);
}

void NemotronHMtpHead::addNorm(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                               const ops::NormWeights &norm, const metal::MetalBuffer &output, uint32_t rows) const {
  ops::Normalization::addRms(graph, input, norm, output, width_, rows);
}

void NemotronHMtpHead::addFusion(metal::CommandGraph &graph, const ops::Linear &linear,
                                 const metal::MetalBuffer &tokens, uint32_t rows,
                                 const ops::LinearScratch &scratch) const {
  ops::Embedding::add(graph, tokens, weights_.tokenEmbedding, embedding_, rows);
  addNorm(graph, embedding_, head_.embeddingNorm, normalized_, rows);
  ops::RowCopy::add(graph, normalized_, {0, width_, 0}, input_, {0, 2 * width_, 0}, rows, width_);
  addNorm(graph, hidden_, head_.hiddenNorm, normalized_, rows);
  ops::RowCopy::add(graph, normalized_, {0, width_, 0}, input_, {0, 2 * width_, width_}, rows, width_);
  linear.addProjection(graph, input_, head_.fusion, fused_, rows, scratch);
  addNorm(graph, fused_, head_.attentionNorm, normalized_, rows);
  linear.addProjection(graph, normalized_, head_.keyValue, keyValue_, rows, scratch);
}

void NemotronHMtpHead::addRing(metal::CommandGraph &graph, uint32_t row, uint64_t position, uint32_t rows,
                               const metal::MetalBuffer &state) const {
  const uint32_t width = weights_.layout.mtpKvWidth();
  while (rows) {
    const uint32_t slot = static_cast<uint32_t>(position % kNemotronMtpRing);
    const uint32_t count = std::min(rows, kNemotronMtpRing - slot);
    ops::RowCopy::add(graph, keyValue_, {row, width, 0}, state, {slot, width, 0}, count, width);
    row += count;
    position += count;
    rows -= count;
  }
}

void NemotronHMtpHead::addHidden(metal::CommandGraph &graph, const metal::MetalBuffer &source, uint32_t row,
                                 uint64_t position, uint32_t rows, const metal::MetalBuffer &state) const {
  const metal::MetalBuffer to = hiddenRows(state);
  while (rows) {
    const uint32_t slot = static_cast<uint32_t>(position % kNemotronMtpHidden);
    const uint32_t count = std::min(rows, kNemotronMtpHidden - slot);
    ops::RowCopy::add(graph, source, {row, width_, 0}, to, {slot, width_, 0}, count, width_);
    row += count;
    position += count;
    rows -= count;
  }
}

void NemotronHMtpHead::addStateCopy(metal::CommandGraph &graph, const metal::MetalBuffer &from,
                                    const metal::MetalBuffer &to) const {
  const uint32_t width = weights_.layout.mtpKvWidth();
  ops::RowCopy::add(graph, from, {0, width, 0}, to, {0, width, 0}, kNemotronMtpRing, width);
  ops::RowCopy::add(graph, hiddenRows(from), {0, width_, 0}, hiddenRows(to), {0, width_, 0}, kNemotronMtpHidden,
                    width_);
}

void NemotronHMtpHead::addPrefill(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk,
                                  const metal::MetalBuffer &hidden) const {
  for (const QwenTargetPrefillSequence &sequence : chunk.sequences) {
    addStateCopy(graph, sequence.auxiliaryIn, sequence.auxiliaryOut);
    uint32_t begin = 0;
    // The captures lie in row order, each inside the rows.
    for (const QwenTargetStateCapture &capture : sequence.stateCaptures) {
      if (capture.row <= begin || capture.row >= sequence.rows)
        throw std::invalid_argument("an MTP head's state captures are not in row order");
      addPromptRows(graph, chunk, sequence, hidden, begin, capture.row, sequence.auxiliaryOut);
      addStateCopy(graph, sequence.auxiliaryOut, capture.auxiliary);
      begin = capture.row;
    }
    addPromptRows(graph, chunk, sequence, hidden, begin, sequence.rows, sequence.auxiliaryOut);
  }
}

void NemotronHMtpHead::addPromptRows(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk,
                                     const QwenTargetPrefillSequence &sequence, const metal::MetalBuffer &hidden,
                                     uint32_t begin, uint32_t end, const metal::MetalBuffer &state) const {
  const uint64_t position = sequence.chunk.committed_tokens;
  // Rows the ring would lose to later ones of these are not computed.
  for (uint32_t row = std::max(begin, end - std::min(end, kNemotronMtpRing)); row < end;) {
    const uint32_t rows = std::min(kRows, end - row);
    // Each token's hidden row is the one before it: the sequence's first
    // token's is its state's last. The prompt's first token has none, and
    // its row no place in the ring.
    if (row) {
      addNorm(graph, rowsOf(hidden, sequence.rowBegin + row - 1, rows), weights_.finalNorm, hidden_, rows);
    } else {
      takeHidden(graph, state, position + kNemotronMtpHidden - 1, 0);
      if (rows > 1)
        addNorm(graph, rowsOf(hidden, sequence.rowBegin, rows - 1), weights_.finalNorm, rowsOf(hidden_, 1, rows - 1),
                rows - 1);
    }
    addFusion(graph, operators_.linear(),
              backend_.view(chunk.buffers.inputTokens, uint64_t{sequence.rowBegin + row} * sizeof(uint32_t),
                            uint64_t{rows} * sizeof(uint32_t)),
              rows, chunk.buffers.linearScratch);
    const uint32_t first = position + row == 0 ? 1 : 0;
    addRing(graph, first, position + row + first - 1, rows - first, state);
    row += rows;
  }
  addNorm(graph, rowsOf(hidden, sequence.rowBegin + end - 1, 1), weights_.finalNorm, hidden_, 1);
  addHidden(graph, hidden_, 0, position + end - 1, 1, state);
}

void NemotronHMtpHead::addCommit(metal::CommandGraph &graph, const QwenTargetCommitBuffers &buffers,
                                 const ops::StepRows &step) const {
  if (!step.rows || step.rows * width_ * kBf16 > hidden_.sizeBytes() || buffers.positions.size() != step.lanes)
    throw std::invalid_argument("invalid MTP head commit");
  const auto *lanes = static_cast<const ops::LaneRows *>(buffers.laneRows.contents());
  // Each row's hidden row is its parent's, the row before it in its lane's
  // chain; its anchor's is the lane's last.
  if (step.rows > 1)
    ops::RowCopy::add(graph, buffers.finalHidden, {0, width_, 0}, hidden_, {1, width_, 0}, step.rows - 1, width_);
  for (uint32_t lane = 0; lane < step.lanes; ++lane) {
    if (!buffers.positions[lane] || !lanes[lane].rows || lanes[lane].rows > kNemotronMtpHidden ||
        uint64_t{lanes[lane].first} + lanes[lane].rows > step.rows)
      throw std::invalid_argument("invalid MTP head commit lane");
    takeHidden(graph, buffers.auxiliaryIn[lane], buffers.positions[lane] - 1, lanes[lane].first);
  }
  addFusion(graph, operators_.decodeLinear(), buffers.inputTokens, step.rows, buffers.linearScratch);
  for (uint32_t lane = 0; lane < step.lanes; ++lane) {
    const metal::MetalBuffer &state = buffers.auxiliaryOut[lane];
    addStateCopy(graph, buffers.auxiliaryIn[lane], state);
    addRing(graph, lanes[lane].first, buffers.positions[lane] - 1, lanes[lane].rows, state);
    addHidden(graph, buffers.finalHidden, lanes[lane].first, buffers.positions[lane], lanes[lane].rows, state);
  }
}

void NemotronHMtpHead::addDraft(metal::CommandGraph &graph, const QwenHeadDraftLane &lane) const {
  const NemotronHLayout &layout = weights_.layout;
  if (!lane.position || !lane.steps || lane.steps > layout.mtpDepth || !lane.auxiliary ||
      lane.tokens.sizeBytes() < uint64_t{lane.steps + 1} * sizeof(uint32_t))
    throw std::invalid_argument("invalid MTP head draft lane");
  const ops::Linear &linear = operators_.decodeLinear();
  const auto token = [&](uint32_t step) {
    return backend_.view(lane.tokens, uint64_t{step} * sizeof(uint32_t), sizeof(uint32_t));
  };
  // The rows of positions before the anchor's hidden row's, but the oldest
  // ones of a full ring, which a verify's rejected rows may have overwritten.
  const uint64_t context = lane.position - 1;
  const uint32_t count =
      static_cast<uint32_t>(std::min<uint64_t>(context, kNemotronMtpRing - kNemotronMtpHidden));
  takeHidden(graph, lane.auxiliary, context, 0);
  for (uint32_t step = 0; step < lane.steps; ++step) {
    addFusion(graph, linear, token(step), 1, lane.linearScratch);
    ops::RowCopy::add(graph, keyValue_, {0, layout.mtpKvWidth(), 0}, chain_, {step, layout.mtpKvWidth(), 0}, 1,
                      layout.mtpKvWidth());
    linear.addProjection(graph, normalized_, head_.query, queries_, 1, lane.linearScratch);
    ops::MtpHead::addAttention(graph, {queries_, lane.auxiliary, chain_, attention_},
                               {.query_heads = layout.attentionQueryHeads,
                                .kv_heads = layout.attentionKvHeads,
                                .dimension = layout.attentionHeadDimension,
                                .ring_rows = kNemotronMtpRing,
                                .ring_first = static_cast<uint32_t>((context - count) % kNemotronMtpRing),
                                .ring_count = count,
                                .chain_rows = step + 1,
                                .scale = 0.0F});
    linear.addResidualProjection(graph, attention_, head_.output, fused_, attended_, 1, lane.linearScratch);

    // The MoE block, as the target's layers run theirs (addMoeLayerRouting).
    addNorm(graph, attended_, head_.moeNorm, normalized_, 1);
    linear.addProjection(graph, normalized_, head_.moe.sharedUp, shared_, 1, lane.linearScratch);
    ops::MoE::addReluSquared(graph, shared_, layout.intermediateSize);
    linear.addResidualProjection(graph, shared_, head_.moe.sharedDown, attended_, dense_, 1, lane.linearScratch);
    const ops::MoeBuffers ffn{.input = normalized_, .residual = dense_, .output = output_, .scratch = lane.moe};
    ops::MoE::addRouting(graph, ffn, head_.moe.routed, moe_);
    ops::MoE::addRouted(graph, ffn, head_.moe.routed, moe_);

    // Its output is the next step's hidden row.
    addNorm(graph, output_, head_.finalNorm, hidden_, 1);
    linear.addProjection(graph, hidden_, weights_.logitsProjection, logits_, 1, lane.linearScratch);
    ops::MtpHead::addArgmax(graph, logits_, layout.vocabularySize, groupValues_, groupIndices_, token(step + 1));
  }
}

} // namespace splash::model

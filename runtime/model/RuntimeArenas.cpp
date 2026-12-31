#include "model/RuntimeArenas.hpp"

#include "metal/abi/DraftAttention.h"
#include "ops/PagedAttention.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/Sampling.hpp"

namespace splash::model {

std::array<uint64_t, targetTensorCount> targetTensorBytes(const QwenTargetGeometry &target, const TargetRows &shape) {
  std::array<uint64_t, targetTensorCount> result{};
  auto put = [&](TargetTensor tensor, uint64_t bytes) { result[static_cast<uint32_t>(tensor)] = bytes; };
  const uint64_t rows = shape.rows;
  // Each sequence starts on a whole KV block, so the last block of each may have unused rows.
  const uint64_t stagedRows = rows + uint64_t{shape.lanes} * (kv::kPageTokens - 1);
  // Hidden1 is also large enough for the few fp32 rows a layer uses where the residual stream is fp32.
  put(TargetTensor::Hidden0, rows * target.hiddenSize * ops::elementBytes(target.residualElement()));
  put(TargetTensor::Hidden1, bytesFor<uint16_t>(rows * target.hiddenSize));
  put(TargetTensor::Normalized, bytesFor<uint16_t>(rows * target.hiddenSize));
  // Zero for a target without recurrent layers.
  const uint64_t recurrentRows = target.stateLayout.layers ? rows : 0;
  const ops::RecurrentWorkspace recurrent = target.recurrentWorkspace(recurrentRows);
  put(TargetTensor::GdnPacked, recurrent.packed);
  put(TargetTensor::GdnKeyRows, recurrent.keyBlocks);
  put(TargetTensor::GdnValues, recurrent.solutions);
  put(TargetTensor::GdnDecay, recurrent.decay);
  put(TargetTensor::GdnBeta, recurrent.beta);
  put(TargetTensor::Recurrent, recurrent.outputs);
  put(TargetTensor::GdnHidden, recurrent.hidden);
  put(TargetTensor::Intermediate, bytesFor<uint16_t>(rows * target.intermediateSize));
  put(TargetTensor::FullPacked, bytesFor<uint16_t>(rows * target.packedFullWidth));
  put(TargetTensor::FullQueries,
      bytesFor<uint16_t>(uint64_t{target.attentionQueryHeads} * stagedRows * target.attentionHeadDimension));
  put(TargetTensor::AttentionPartials, shape.attention.partialsBytes);
  put(TargetTensor::AttentionStatistics, shape.attention.statisticsBytes);
  if (shape.stepSplits) {
    put(TargetTensor::AttentionSplits, sizeof(SplashAttentionSplits));
    if (target.kvLayout.windowTokens) put(TargetTensor::WindowedAttentionSplits, sizeof(SplashAttentionSplits));
  }
  put(TargetTensor::AttentionHidden, bytesFor<uint16_t>(rows * target.attentionWidth));
  // The rows a mixer adds its output to, for the FFN to add to.
  if (target.mixersAddToHidden()) {
    put(TargetTensor::GdnOutput, bytesFor<uint16_t>(recurrentRows * target.hiddenSize));
    put(TargetTensor::AttentionOutput, bytesFor<uint16_t>(rows * target.hiddenSize));
  }
  put(TargetTensor::RopeCos, bytesFor<float>(rows * target.rotaryPairs));
  put(TargetTensor::RopeSin, bytesFor<float>(rows * target.rotaryPairs));
  put(TargetTensor::Transient, shape.transientBytes);
  if (target.ffnKind == QwenFfnKind::SparseMoe)
    for (size_t field = 0; field < ops::kMoeScratchFields.size(); ++field)
      put(moeScratchTensor<TargetTensor>(field), shape.moe.*ops::kMoeScratchFields[field].bytes);
  // A prefill group's tensors hold every chunk's rows, each chunk aligned.
  if (shape.chunks > 1) {
    TargetRows chunk = shape;
    chunk.rows = shape.chunkRows;
    chunk.chunks = 1;
    const std::array<uint64_t, targetTensorCount> each = targetTensorBytes(target, chunk);
    for (uint32_t index = 0; index < result.size(); ++index)
      if (result[index] && targetGroupTensor(static_cast<TargetTensor>(index)))
        result[index] = alignUp(each[index]) * shape.chunks;
  }
  return result;
}

namespace {

ops::AttentionWorkspace attentionWorkspace(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators,
                                           ops::StepKind kind) {
  return std::visit(
      [&](const auto &layout) { return qwenTargetAttentionWorkspace(layout, operators, geometry.target, kind); },
      geometry.layout);
}

ops::MoeWorkspace expertWorkspace(const QwenTargetGeometry &target, const ops::ExecutionPlans &operators,
                                  uint32_t rows, ops::StepKind step) {
  auto bound = operators.moeWorkspace(target.moeShape(), target.moeRouterFormat, rows, step);
  if (target.routedLoraRank) {
    const uint32_t adaptedRows = step == ops::StepKind::Prefill ? std::min(rows, kPrefillRows) : rows;
    const auto adapted = operators.moeWorkspace(target.moeShape(), target.moeRouterFormat, adaptedRows, step, true);
    for (auto field : ops::kMoeWorkspaceFields) bound.*field = std::max(bound.*field, adapted.*field);
  }
  return bound;
}

} // namespace

TargetRows prefillTargetRows(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators) {
  const QwenTargetGeometry &target = geometry.target;
  TargetRows shape{.rows = kPrefillRows,
                   .chunks = geometry.prefillChunks,
                   .chunkRows = target.commandRows / geometry.prefillChunks,
                   .lanes = target.lanes,
                   // For one sequence: those that do not fit together take turns.
                   .attention = attentionWorkspace(geometry, operators, ops::StepKind::Prefill),
                   .transientBytes = geometry.targetScratch.transient};
  if (target.ffnKind == QwenFfnKind::SparseMoe)
    shape.moe = expertWorkspace(target, operators, target.expertRows, ops::StepKind::Prefill);
  return shape;
}

TargetRows decodeTargetRows(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators) {
  const QwenTargetGeometry &target = geometry.target;
  TargetRows shape{.rows = target.stepStorageRows(),
                   .lanes = target.lanes,
                   .attention = attentionWorkspace(geometry, operators, ops::StepKind::Decode),
                   .stepSplits = target.kvLayout.reads == kv::Reads::EveryPage &&
                                 std::visit([](const auto &layout) { return layout.relativeAttention().empty(); },
                                            geometry.layout),
                   .expertsApart = target.pairsExperts(operators)};
  if (target.ffnKind == QwenFfnKind::SparseMoe)
    shape.moe = expertWorkspace(target, operators, target.stepRows(), ops::StepKind::Decode);
  return shape;
}

namespace {

std::array<uint64_t, prefillTensorCount> prefillTensorBytes(const RuntimeGeometry &geometry,
                                                            const ops::ExecutionPlans &operators,
                                                            uint32_t rows) {
  std::array<uint64_t, prefillTensorCount> result{};
  auto put = [&](PrefillTensor tensor, uint64_t bytes) { result[static_cast<uint32_t>(tensor)] = bytes; };
  put(PrefillTensor::InputTokens, bytesFor<uint32_t>(rows));
  put(PrefillTensor::Captured,
      bytesFor<uint16_t>(uint64_t{rows} *
                         geometry.target.capturedHiddenSize()));
  if (!geometry.target.gateUpProjections.empty())
    put(PrefillTensor::GateIntermediate, bytesFor<uint16_t>(uint64_t{rows} * geometry.target.intermediateSize));
  // Three rotary axes per row; text rows repeat one value.
  put(PrefillTensor::TargetPositions,
      bytesFor<uint32_t>(uint64_t{rows} * 3));
  put(PrefillTensor::DraftPositions, bytesFor<uint32_t>(rows));
  put(PrefillTensor::LaneLayout, bytesFor<SplashLaneRows>(geometry.target.lanes));
  put(PrefillTensor::TargetInverseFrequencies,
      bytesFor<float>(geometry.target.rotaryPairs));
  put(PrefillTensor::DraftInverseFrequencies,
      bytesFor<float>(geometry.draftRotaryPairs()));
  put(PrefillTensor::ContextProjected,
      bytesFor<uint16_t>(uint64_t{rows} * geometry.draft.hiddenSize));
  put(PrefillTensor::ContextHidden,
      bytesFor<uint16_t>(uint64_t{rows} * geometry.draft.hiddenSize));
  put(PrefillTensor::ContextKv,
      bytesFor<uint16_t>(uint64_t{rows} *
                         geometry.draft.contextKvSize()));
  put(PrefillTensor::DraftRopeCos,
      bytesFor<float>(uint64_t{rows} *
                      geometry.draftRotaryPairs()));
  put(PrefillTensor::DraftRopeSin,
      bytesFor<float>(uint64_t{rows} *
                      geometry.draftRotaryPairs()));
  // The draft's context projections share the target's scratch.
  ops::LinearScratchSize linear;
  for (const auto &projection : geometry.target.prefillProjections)
    linear.include(operators.linear().scratchSize(projection, rows));
  const auto &draft = geometry.draft;
  for (const ops::ProjectionShape projection :
       {ops::ProjectionShape{draft.hiddenSize, draft.targetHiddenSize()}, {draft.contextKvSize(), draft.hiddenSize}})
    linear.include(operators.draftLinear().scratchSize(projection, rows));
  put(PrefillTensor::LinearPartials, linear.partials);
  put(PrefillTensor::LinearCounters, linear.counters);
  put(PrefillTensor::LinearTable, linear.input);
  put(PrefillTensor::LinearSums, linear.sums);
  put(PrefillTensor::LinearRotated, linear.rotated);
  put(PrefillTensor::LinearLoraDown, linear.loraDown);
  put(PrefillTensor::LinearLoraRows, linear.loraRows);
  return result;
}

} // namespace

std::array<uint64_t, prefillTensorCount> prefillTensorBytes(const RuntimeGeometry &geometry,
                                                            const ops::ExecutionPlans &operators) {
  std::array<uint64_t, prefillTensorCount> result = prefillTensorBytes(geometry, operators, kPrefillRows);
  // A prefill group's tensors hold every chunk's rows, each chunk aligned, and its chain has a scratch cell.
  if (geometry.prefillChunks > 1) {
    const std::array<uint64_t, prefillTensorCount> each =
        prefillTensorBytes(geometry, operators, geometry.target.commandRows / geometry.prefillChunks);
    for (uint32_t index = 0; index < result.size(); ++index)
      if (result[index] && prefillGroupTensor(static_cast<PrefillTensor>(index)))
        result[index] = alignUp(each[index]) * geometry.prefillChunks;
    result[static_cast<uint32_t>(PrefillTensor::GroupCell)] =
        geometry.target.stateLayout.groupCellBytes();
  }
  return result;
}

PrefillArenaLayout prefillArenaLayout(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators) {
  PrefillArenaLayout layout;
  layout.target = targetArenaLayout(geometry.target, prefillTargetRows(geometry, operators));
  layout.sizes = prefillTensorBytes(geometry, operators);
  uint64_t cursor = layout.target.carriedBytes;
  const auto place = [&](bool context) {
    for (uint32_t index = 0; index < prefillTensorCount; ++index) {
      if (prefillContextTensor(static_cast<PrefillTensor>(index)) != context) continue;
      layout.offsets[index] = cursor;
      cursor = checkedAdd(cursor, alignUp(layout.sizes[index]), "prefill arena");
    }
  };
  place(true);
  cursor = std::max(cursor, layout.target.bytes);
  place(false);
  layout.bytes = cursor;
  return layout;
}

StartupLoraWorkspace startupLoraWorkspace(const QwenTargetGeometry &target, bool startupAdapter, bool savedHead) {
  uint32_t width = 0;
  for (const auto *shapes : {&target.prefillProjections, &target.decodeProjections})
    for (const auto &shape : *shapes)
      if (shape.loraValues) width = std::max(width, shape.inputSize);
  StartupLoraWorkspace result;
  if (width) {
    result.inputs = alignUp(bytesFor<uint16_t>(uint64_t{kPrefillRows} * width));
  }
  if (startupAdapter || width)
    result.indices = alignUp(bytesFor<uint32_t>(target.lanes * SPLASH_TARGET_VERIFY_ROWS));
  if (savedHead) {
    const uint64_t rows = target.stepStorageRows();
    result.savedHeadInput = alignUp(bytesFor<uint16_t>(rows * target.hiddenSize));
    result.savedHeadOutput = alignUp(bytesFor<float>(rows * target.vocabularySize));
  }
  if (target.sharedExpertLora && !target.hyperConnected()) {
    result.sharedIntermediate = alignUp(bytesFor<uint16_t>(uint64_t{kPrefillRows} * target.expertIntermediateSize));
    result.sharedOutput = alignUp(bytesFor<uint16_t>(uint64_t{kPrefillRows} * target.hiddenSize));
  }
  if (target.routedLoraRank)
    result.routed = alignUp(ops::routedLoraScratchBytes(target.moeShape(), kPrefillRows, target.routedLoraRank));
  return result;
}

uint64_t plannedPrefillBytes(const RuntimeGeometry &geometry,
                            const ops::ExecutionPlans &operators) {
  const auto lora = startupLoraWorkspace(geometry.target, geometry.startupAdapter, geometry.startupSavedHead);
  return checkedAdd(prefillArenaLayout(geometry, operators).bytes,
                    geometry.targetScratch.prefill + lora.bytes(),
                    "prefill scratch");
}

std::array<uint64_t, decodeTensorCount>
decodeTensorBytes(const RuntimeGeometry &geometry,
                  const ops::ExecutionPlans &operators) {
  std::array<uint64_t, decodeTensorCount> result{};
  const uint32_t block = operators.draftBlockRows(geometry.draft.longestBlock, 1);
  const auto draftWorkspace = operators.draftAttentionWorkspacePerLane(geometry.draft.attentionShape(block));
  const auto samplingWorkspace = ops::Sampling::workspace(kDecodeRows);
  const auto selectorWorkspace = ops::DraftSelector::workspace(block - 1);
  auto put = [&](DecodeTensor tensor, uint64_t bytes) { result[static_cast<uint32_t>(tensor)] = bytes; };
  // Sizes are per lane; first the step's rows.
  const uint64_t r = kDecodeRows;
  put(DecodeTensor::InputTokens, bytesFor<uint32_t>(r));
  put(DecodeTensor::DraftPositions, bytesFor<uint32_t>(r));
  put(DecodeTensor::ContextProjected,
      bytesFor<uint16_t>(r * geometry.draft.hiddenSize));
  put(DecodeTensor::ContextHidden,
      bytesFor<uint16_t>(r * geometry.draft.hiddenSize));
  put(DecodeTensor::ContextKv,
      bytesFor<uint16_t>(r * geometry.draft.contextKvSize()));
  put(DecodeTensor::CapturedTargetHidden,
      bytesFor<uint16_t>(r * geometry.draft.targetHiddenSize()));
  put(DecodeTensor::DraftQueryKeys, draftWorkspace.queryKeysBytes);
  put(DecodeTensor::DraftQueryValues, draftWorkspace.queryValuesBytes);
  // One table per lane serves the verify block, the draft and its context commit, which all use a prefix of it.
  put(DecodeTensor::DraftRopeCos,
      bytesFor<float>(r * geometry.draftRotaryPairs()));
  put(DecodeTensor::DraftRopeSin,
      bytesFor<float>(r * geometry.draftRotaryPairs()));
  put(DecodeTensor::FinalHidden,
      bytesFor<uint16_t>(r * geometry.target.hiddenSize));
  put(DecodeTensor::Logits,
      bytesFor<float>(r * geometry.target.vocabularySize));
  put(DecodeTensor::HeadRanks, r * sizeof(GgufRankedRow));
  put(DecodeTensor::ArgmaxValues, samplingWorkspace.argmaxValuesBytes);
  put(DecodeTensor::ArgmaxIndices, samplingWorkspace.argmaxIndicesBytes);
  put(DecodeTensor::TargetPartialMasses, samplingWorkspace.partialMassesBytes);
  put(DecodeTensor::TargetVocabularyRows, samplingWorkspace.vocabularyRowsBytes);
  put(DecodeTensor::ConstraintMasks,
      bytesFor<uint32_t>(uint64_t{ExecutionLimits::maximumStepTokens} *
                         geometry.maskWords()));
  put(DecodeTensor::OutputTokens, bytesFor<uint32_t>(r));
  put(DecodeTensor::RetainedCount, sizeof(uint32_t));
  put(DecodeTensor::RetainedRows, sizeof(uint32_t));
  put(DecodeTensor::AcceptedCount, sizeof(uint32_t));
  put(DecodeTensor::LaneLayout, sizeof(ops::LaneRows));
  // The draft's own rows.
  const uint64_t d = block;
  put(DecodeTensor::DraftInputTokens, bytesFor<uint32_t>(d));
  put(DecodeTensor::DraftAttentionLengths, sizeof(DraftAttentionBatchParams));
  put(DecodeTensor::DraftHidden0, bytesFor<uint16_t>(d * geometry.draft.hiddenSize));
  put(DecodeTensor::DraftHidden1, bytesFor<uint16_t>(d * geometry.draft.hiddenSize));
  put(DecodeTensor::DraftNormalized,
      bytesFor<uint16_t>(d * geometry.draft.hiddenSize));
  put(DecodeTensor::DraftDynamic,
      bytesFor<uint16_t>(d * geometry.draft.dynamicSize));
  put(DecodeTensor::DraftConvolved, draftWorkspace.convolutionBytes);
  put(DecodeTensor::DraftProposalQkv, draftWorkspace.qkvBytes);
  put(DecodeTensor::DraftAttention, draftWorkspace.groupedQueriesBytes);
  put(DecodeTensor::DraftProjected,
      bytesFor<uint16_t>(d * geometry.draft.hiddenSize));
  put(DecodeTensor::DraftResidual,
      bytesFor<uint16_t>(d * geometry.draft.hiddenSize));
  put(DecodeTensor::DraftIntermediate,
      bytesFor<uint16_t>(d * geometry.draft.intermediateSize));
  put(DecodeTensor::DraftFinalHidden,
      bytesFor<uint16_t>(d * geometry.draft.hiddenSize));
  put(DecodeTensor::SelectorHidden,
      bytesFor<uint16_t>(d * geometry.draft.selectorRank));
  put(DecodeTensor::Candidates, selectorWorkspace.candidatesBytes);
  put(DecodeTensor::Unary, selectorWorkspace.unaryBytes);
  put(DecodeTensor::TopPartialIds, selectorWorkspace.partialIdsBytes);
  put(DecodeTensor::TopPartialValues, selectorWorkspace.partialValuesBytes);
  put(DecodeTensor::TreeRows, bytesFor<ops::TreeRow>(r));
  // A lane's tree has as many rows as its verify block.
  const uint64_t v = ExecutionLimits::targetVerifyRows;
  put(DecodeTensor::DraftTreeTokens, bytesFor<uint32_t>(v));
  put(DecodeTensor::DraftTrees, bytesFor<ops::TreeRow>(v));
  put(DecodeTensor::DraftTreeScores, bytesFor<float>(2 * v));
  put(DecodeTensor::DraftTreeCaps, bytesFor<float>(v));
  put(DecodeTensor::DraftTreeSizes, sizeof(uint32_t));
  put(DecodeTensor::ChainTokens, bytesFor<uint32_t>(SPLASH_TREE_CHAIN_TOKENS));
  put(DecodeTensor::ChainRates, bytesFor<float>(uint64_t{SPLASH_TREE_CHAIN_TOKENS} * SPLASH_TREE_AGREEMENTS));
  put(DecodeTensor::CutoffTokens, bytesFor<uint32_t>(v));
  put(DecodeTensor::PageTable,
      bytesFor<SplashKvPage>(uint64_t{kMaximumPageTableEntries} * geometry.target.kvLayout.blockPages()));
  if (geometry.target.kvLayout.indexDimension)
    put(DecodeTensor::IndexTable, bytesFor<SplashKvPage>(kMaximumPageTableEntries));
  // One location for every entry of every attention list of a verify lane.
  if (const auto &shape = geometry.spilledKv)
    put(DecodeTensor::Locations, bytesFor<uint32_t>(
        uint64_t{kv::attentionLists(shape->verifyRows, kv::kAttentionListRows)} *
        kv::attentionListStride(shape->selectedBlocks)));
  put(DecodeTensor::PenaltyState,
      bytesFor<uint32_t>(geometry.target.vocabularySize));
  return result;
}

namespace {

// The selector and the convolutions never use Q4_K.
ops::ProjectionShape draftShape(uint32_t outputSize, uint32_t inputSize, bool fractionalQ4 = false) {
  const uint32_t format = fractionalQ4 ? GGUF_FMT_Q4K : GGUF_FMT_AF4G64;
  return ops::Projection(outputSize, inputSize,
                         ops::BlockWeights{{ops::QuantizedSegment::planes(format, outputSize, inputSize, {}, {}, {})}})
      .shape();
}

} // namespace

uint32_t draftStepLanes(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators, uint32_t lanes) {
  const auto &d = geometry.draft;
  const auto &t = geometry.target;
  const uint32_t rows = lanes * operators.draftBlockRows(d.longestBlock, lanes);
  uint32_t storage = operators.draftLinear().storageRows(rows, draftShape(d.dynamicSize, d.hiddenSize));
  for (const auto &[output, input] : {std::pair{d.qkvSize, d.hiddenSize},
                                      {d.hiddenSize, d.attentionSize}, {d.intermediateSize, d.hiddenSize},
                                      {d.hiddenSize, d.intermediateSize}, {d.hiddenSize, d.targetHiddenSize()},
                                      {d.contextKvSize(), d.hiddenSize}})
    storage = std::max(storage, operators.draftLinear().storageRows(rows, draftShape(output, input, d.fractionalQ4)));
  // The lanes' packed proposal rows go through the selector and the vocabulary head, whole or as a subset's view.
  const uint32_t proposals = rows - lanes;
  storage = std::max(storage, operators.draftLinear().storageRows(proposals, draftShape(d.selectorRank, d.hiddenSize)));
  for (const ops::ProjectionShape &shape : t.decodeProjections)
    if (shape.inputSize == t.hiddenSize &&
        (shape.outputSize == t.vocabularySize || shape.outputSize == t.draftVocabulary.columns(t.vocabularySize) ||
         (t.narrowDraftVocabulary != ops::DraftVocabulary{} &&
          shape.outputSize == t.narrowDraftVocabulary.columns(t.vocabularySize))))
      storage = std::max(storage, operators.decodeLinear().storageRows(proposals, shape));
  const uint32_t block = operators.draftBlockRows(d.longestBlock, 1);
  return (storage + block - 1) / block;
}

uint32_t draftArenaLanes(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators) {
  uint32_t held = 0;
  for (uint32_t lanes = 1; lanes <= geometry.target.lanes; ++lanes)
    held = std::max(held, draftStepLanes(geometry, operators, lanes));
  return held;
}

uint64_t decodeArenaBaseBytes(const RuntimeGeometry &geometry,
                             const ops::ExecutionPlans &operators) {
  uint64_t bytes = TargetArena::bytes(geometry.target, decodeTargetRows(geometry, operators));
  const auto sizes = decodeTensorBytes(geometry, operators);
  const uint32_t draftLanes = draftArenaLanes(geometry, operators);
  for (uint32_t index = 0; index < sizes.size(); ++index) {
    const auto tensor = static_cast<DecodeTensor>(index);
    const uint32_t shares =
        decodeTensorShares(tensor, decodeTensorArenaLanes(tensor, geometry.target.lanes, draftLanes));
    bytes = checkedAdd(bytes, alignUp(checkedMultiply(sizes[index], shares, "decode tensor")), "decode arena");
  }
  return bytes;
}

ops::LinearScratchSize DecodeArena::linearScratchSize(
    const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators) {
  const auto &d = geometry.draft;
  ops::LinearScratchSize result;
  // The vocabulary head, shared with the draft, is among the target's projections.
  for (const auto &p : geometry.target.decodeProjections)
    result.include(operators.decodeLinear().scratchSize(p, geometry.target.stepRows()));
  for (const ops::ProjectionShape shape :
       {ops::ProjectionShape{d.hiddenSize, d.targetHiddenSize()}, {d.contextKvSize(), d.hiddenSize}})
    result.include(operators.draftDecodeLinear().scratchSize(shape, geometry.target.stepRows()));
  for (const ops::ProjectionShape shape : {ops::ProjectionShape{d.dynamicSize, d.hiddenSize},
       {d.qkvSize, d.hiddenSize}, {d.hiddenSize, d.attentionSize},
       {d.intermediateSize, d.hiddenSize}, {d.hiddenSize, d.intermediateSize},
       {d.selectorRank, d.hiddenSize}})
    result.include(operators.draftLinear().scratchSize(shape, operators.draftStepRows(d.longestBlock, geometry.target.lanes)));
  return result;
}

uint64_t decodeArenaBytes(const RuntimeGeometry &geometry,
                         const ops::ExecutionPlans &operators) {
  // Metal allocates whole host pages and the ledger charges them, so round up each buffer, not the sum.
  const ops::LinearScratchSize linear = DecodeArena::linearScratchSize(geometry, operators);
  uint64_t bytes = decodeArenaBaseBytes(geometry, operators);
  for (const uint64_t scratch : {DecodeArena::gateScratchBytes(geometry, operators), linear.input, linear.sums,
                                 linear.partials, linear.counters, linear.rotated, linear.loraDown,
                                 linear.loraRows})
    bytes = checkedAdd(bytes, alignUp(scratch), "decode scratch");
  return bytes;
}

uint64_t decodePageTableBytes(const RuntimeGeometry &geometry, uint32_t pages) {
  return alignUp(checkedMultiply(bytesFor<SplashKvPage>(uint64_t{kMaximumPageTableEntries} * pages),
                                 geometry.target.lanes, "decode tensor"));
}

uint64_t plannedDecodeBytes(const RuntimeGeometry &geometry,
                           const ops::ExecutionPlans &operators) {
  return checkedAdd(decodeArenaBytes(geometry, operators),
                    geometry.targetScratch.decode,
                    "decode scratch");
}

ops::LinearScratch prefillLinearScratch(const PrefillArena &arena) {
  return {.input = arena.get(PrefillTensor::LinearTable),
          .sums = arena.get(PrefillTensor::LinearSums),
          .partials = arena.get(PrefillTensor::LinearPartials),
          .counters = arena.get(PrefillTensor::LinearCounters),
          .rotated = arena.get(PrefillTensor::LinearRotated),
          .loraDown = arena.get(PrefillTensor::LinearLoraDown),
          .loraRows = arena.get(PrefillTensor::LinearLoraRows)};
}

QwenTargetPrefillBuffers targetBuffers(const TargetArena &target, uint32_t chunk) {
  QwenTargetPrefillBuffers buffers;
  const auto t = [&](TargetTensor tensor) { return target.get(tensor, chunk); };
  buffers.hidden = {t(TargetTensor::Hidden0), t(TargetTensor::Hidden1)};
  buffers.normalized = t(TargetTensor::Normalized);
  buffers.gdnPacked = t(TargetTensor::GdnPacked);
  buffers.gdnKeyRows = t(TargetTensor::GdnKeyRows);
  buffers.gdnValues = t(TargetTensor::GdnValues);
  buffers.gdnDecay = t(TargetTensor::GdnDecay);
  buffers.gdnBeta = t(TargetTensor::GdnBeta);
  buffers.recurrent = t(TargetTensor::Recurrent);
  buffers.gdnHidden = t(TargetTensor::GdnHidden);
  buffers.gdnOutput = t(TargetTensor::GdnOutput);
  buffers.denseIntermediate = t(TargetTensor::Intermediate);
  buffers.fullPacked = t(TargetTensor::FullPacked);
  buffers.fullQueries = t(TargetTensor::FullQueries);
  buffers.attentionPartials = t(TargetTensor::AttentionPartials);
  buffers.attentionStatistics = t(TargetTensor::AttentionStatistics);
  buffers.attentionSplits = t(TargetTensor::AttentionSplits);
  buffers.windowedAttentionSplits = t(TargetTensor::WindowedAttentionSplits);
  buffers.attentionHidden = t(TargetTensor::AttentionHidden);
  buffers.attentionOutput = t(TargetTensor::AttentionOutput);
  buffers.ropeCos = t(TargetTensor::RopeCos);
  buffers.ropeSin = t(TargetTensor::RopeSin);
  buffers.moe = target.moeScratch(chunk);
  buffers.transient = t(TargetTensor::Transient);
  return buffers;
}

QwenTargetPrefillBuffers prefillBuffers(const PrefillArena &arena, uint32_t chunk) {
  QwenTargetPrefillBuffers buffers = targetBuffers(arena.target(), chunk);
  buffers.linearScratch = prefillLinearScratch(arena);
  buffers.captured = arena.get(PrefillTensor::Captured, chunk);
  buffers.denseGateScratch = arena.get(PrefillTensor::GateIntermediate);
  buffers.ropeInverseFrequencies = arena.get(PrefillTensor::TargetInverseFrequencies);
  buffers.laneRows = arena.get(PrefillTensor::LaneLayout, chunk);
  return buffers;
}

} // namespace splash::model

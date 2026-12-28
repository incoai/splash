#pragma once

// Shared Qwen prefill and decode scratch: layouts and the arenas that own it.

#include "model/DFlashDraft.hpp"
#include "model/ExpertStore.hpp"
#include "model/Hy4.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenState.hpp"
#include "model/QwenTarget.hpp"
#include "model/WorkFormulas.hpp"

#include "Checked.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Sampling.h"
#include "ops/ExecutionPlans.hpp"
#include "ops/LaneRows.hpp"
#include "ops/PagedKv.hpp"
#include "ops/Sampling.hpp"

#include <algorithm>
#include <cmath>
#include <array>
#include <cstring>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace splash::model {

inline constexpr uint32_t kLaneCount = ExecutionLimits::maximumBatchWidth;
// The most rows of one decode lane. A step packs its lanes' rows, up to QwenTargetGeometry::stepRows in all.
inline constexpr uint32_t kDecodeRows = ExecutionLimits::targetVerifyRows;
// A lane's rows of a step no wider than a short draft block.
inline constexpr uint32_t kDraftRows = ExecutionLimits::draftQueryRows;
inline constexpr uint32_t kPrefillRows = ExecutionLimits::prefillTokenBudget;
// The most chunks of kPrefillRows rows in one prefill command. A group reads a streamed layer once for all chunks,
// but holds the carried tensors once per chunk, and new requests wait for the whole command.
inline constexpr uint32_t kPrefillGroupChunks = 4;
inline constexpr uint32_t kDraftCacheStride = ExecutionLimits::draftContextTokens;
inline constexpr uint32_t kMaximumPageTableEntries = kv::pagesOf(kv::kMaximumPhysicalTokens);

struct RuntimeGeometry final {
  QwenTargetGeometry target;
  DFlashDraftLayout draft;
  // Set only for a target whose K/V spills to the SSD.
  std::optional<SparseKvShape> spilledKv;
  // The chunks of one prefill command, which share its most rows evenly.
  uint32_t prefillChunks = 1;
  bool streamedExperts = false, streamedTable = false;
  // The step scratch the target keeps itself beside the arenas.
  QwenTargetScratchBytes targetScratch{};
  TargetLayout layout{};

  // `parts` says what streams from the SSD; by default whatever streams of `model` as it loaded.
  [[nodiscard]] static RuntimeGeometry from(const LoadedModel &model,
                                            kv::Format kvFormat,
                                            ops::GdnStateFormat stateFormat) {
    return from(model, kvFormat, stateFormat, StreamedParts::loaded(model));
  }
  [[nodiscard]] static RuntimeGeometry from(const LoadedModel &model, kv::Format kvFormat,
                                            ops::GdnStateFormat stateFormat, StreamedParts parts,
                                            uint32_t lanes = ExecutionLimits::defaultLanes,
                                            bool shardedSelection = true,
                                            ops::FloatOutput streamElement = ops::FloatOutput::Float32,
                                            bool joinsExperts = false) {
    const DFlashDraftLayout &draft = model.draft.layout;
    return from(model.descriptor, draft,
                std::visit([&](const auto &weights) { return qwenTargetGeometry(weights, draft.targetLayerIds()); },
                           model.target),
                kvFormat, stateFormat, parts, lanes, shardedSelection, streamElement, joinsExperts);
  }
  // The same, with the cached states in the form `states` holds them.
  [[nodiscard]] static RuntimeGeometry from(const LoadedModel &model, kv::Format kvFormat,
                                            const GdnStateLayout &states, StreamedParts parts,
                                            uint32_t lanes = ExecutionLimits::defaultLanes,
                                            bool shardedSelection = true,
                                            ops::FloatOutput streamElement = ops::FloatOutput::Float32,
                                            bool joinsExperts = false) {
    RuntimeGeometry result =
        from(model, kvFormat, states.format, parts, lanes, shardedSelection, streamElement, joinsExperts);
    result.target.stateLayout.cachedCodes = states.cachedCodes;
    return result;
  }
  // For weights that are not loaded: `target` may come from the files' plan alone.
  [[nodiscard]] static RuntimeGeometry from(const ModelDescriptor &descriptor, const DFlashDraftLayout &draft,
                                            QwenTargetGeometry target, kv::Format kvFormat,
                                            ops::GdnStateFormat stateFormat, StreamedParts parts,
                                            uint32_t lanes = ExecutionLimits::defaultLanes,
                                            bool shardedSelection = true,
                                            ops::FloatOutput streamElement = ops::FloatOutput::Float32,
                                            bool joinsExperts = false) {
    if (!lanes || lanes > ExecutionLimits::maximumBatchWidth)
      throw std::invalid_argument("invalid model runtime lanes");
    if (const std::optional<std::string> refusal = kvFormatRefusal(descriptor, kvFormat))
      throw std::invalid_argument(*refusal);
    RuntimeGeometry result;
    target.lanes = lanes;
    target.shardedSelection = shardedSelection;
    target.hyperStreamElement = streamElement;
    result.draft = draft;
    result.target = std::move(target);
    result.target.kvLayout.format = kvFormat;
    result.target.stateLayout.format = stateFormat;
    result.target.ropeScaling = descriptor.ropeScaling;
    if (parts.kv) result.spilledKv = descriptor.capabilities.sparseKv;
    result.streamedExperts = parts.experts;
    result.streamedTable = parts.tableRowBytes != 0;
    const bool mixture = result.target.ffnKind == QwenFfnKind::SparseMoe;
    if (parts.experts || parts.kv) {
      result.prefillChunks = kPrefillGroupChunks;
      result.target.commandRows = kPrefillGroupChunks * kPrefillRows;
      if (mixture && joinsExperts) result.target.expertRows = SPLASH_PREFILL_EXPERT_ROWS;
    } else if (!mixture) {
      result.prefillChunks = 2;
    }
    // A draft reads the target's rows and shares its vocabulary.
    const bool draftFits = !result.draft.present() ||
                           (result.target.hiddenSize == result.draft.hiddenSize &&
                            result.target.vocabularySize == result.draft.vocabularySize);
    if (!result.target.valid() || !result.draft.stateLayout().valid() ||
        (parts.kv && !result.target.kvLayout.spillable()) ||
        result.target.contextTokens() != descriptor.capabilities.maximumContextTokens || !draftFits ||
        result.target.capturedHiddenSize() != result.draft.targetHiddenSize()) {
      throw std::invalid_argument("invalid model runtime geometry");
    }
    result.layout = descriptor.target;
    result.targetScratch = std::visit(
        [&](const auto &layout) {
          return qwenTargetScratchBytes(layout, result.target, result.prefillChunks, parts.tableRowBytes);
        },
        descriptor.target);
    return result;
  }

  [[nodiscard]] uint32_t draftRotaryPairs() const noexcept {
    return draft.dflash() ? draft.attentionHeadDimension / 2 : 0;
  }
  [[nodiscard]] uint32_t maskWords() const noexcept {
    return maskWordsPerToken(target.vocabularySize);
  }
};

// What one prefill command may hold; the Neural Engine split takes commands from `aneFfnRows` rows, 0 without it.
[[nodiscard]] inline CommandLimits commandLimits(const RuntimeGeometry &geometry, uint32_t aneFfnRows) noexcept {
  return {.commandRows = geometry.target.commandRows,
          .layers = geometry.target.layers,
          // The chunks of streamed experts' commands lead only over scratch of their own.
          .tableLayer = geometry.streamedTable && (geometry.target.joinsExperts() || !geometry.streamedExperts)
                            ? geometry.target.pleLayer
                            : 0,
          .minimumUnitRows = aneFfnRows ? aneFfnRows : 1u,
          .lanes = geometry.target.lanes,
          .indexPageLanes = geometry.spilledKv ? 1u : 0u,
          .streamsWeights = geometry.streamedExperts,
          .attentionPairs = denseAttentionPairs(geometry.target.nativeContextTokens - kPrefillRows, kPrefillRows)};
}

// How far back the rows of an attention layer read; a sliding window counts the row's own key.
[[nodiscard]] inline AttentionReach attentionReach(const QwenTargetGeometry &target, uint32_t attention) noexcept {
  if (target.hy4.present())
    return target.slidingLayers >> attention & 1 ? AttentionReach{.windowTokens = target.slidingWindow}
                                                 : AttentionReach{.windowTokens = target.hy4.indexerTopK};
  if (const uint32_t window = target.attentionVariant(attention).windowTokens)
    return {.windowTokens = window + 1};
  if (target.kvLayout.reads != kv::Reads::EveryPage)
    return {.denseHistoryTokens = target.indexerTokens(),
            .selectedTokens = target.indexerTokens(),
            .blockTokens = target.indexerBlockTokens};
  return {};
}

// The attention pairs one pass of a prefill command computes. What the pass reads is the runtime's to add.
[[nodiscard]] inline CommandWork prefillCommandWork(const QwenTargetGeometry &target,
                                                    std::span<const PrefillLane> lanes, uint32_t first,
                                                    uint32_t passesLeft) noexcept {
  const LayerRange run = passLayers(first, passesLeft, target.layers);
  const uint32_t begin = target.attentionLayersBefore(run.first), end = target.attentionLayersBefore(run.end);
  CommandWork work;
  for (uint32_t attention = 0; attention < target.attentionLayerCount(); ++attention) {
    const AttentionReach reach = attentionReach(target, attention);
    uint64_t pairs = 0;
    for (const PrefillLane &lane : lanes)
      pairs += attentionPairs(reach, lane.position, lane.rows);
    work.layerAttentionPairs = std::max(work.layerAttentionPairs, pairs);
    if (attention >= begin && attention < end)
      work.attentionPairs += pairs;
  }
  return work;
}

// The tensors of a target step, sized by the rows of its command's sequences.
enum class TargetTensor : uint32_t {
  Hidden0,
  Hidden1,
  Normalized,
  GdnPacked,
  GdnKeyRows,
  GdnValues,
  GdnDecay,
  GdnBeta,
  Recurrent,
  GdnHidden,
  GdnOutput,
  Intermediate,
  FullPacked,
  FullQueries,
  AttentionPartials,
  AttentionStatistics,
  // The lanes' splits as the device lists them once a step: for whole-history layers and for sliding windows.
  AttentionSplits,
  WindowedAttentionSplits,
  AttentionHidden,
  AttentionOutput,
  RopeCos,
  RopeSin,
  Transient,
  // One tensor per ops::kMoeScratchFields entry, in its order.
  MoeScratch,
  MoeScratchLast = MoeScratch + ops::kMoeScratchFields.size() - 1,
  Count,
};

constexpr uint32_t targetTensorCount = static_cast<uint32_t>(TargetTensor::Count);

template <class Tensor>
constexpr Tensor moeScratchTensor(size_t field) noexcept {
  return static_cast<Tensor>(static_cast<uint32_t>(Tensor::MoeScratch) + field);
}

// Up to `rows` rows a chunk; group tensors hold `chunkRows` rows for each of `chunks` chunks.
struct TargetRows final {
  uint32_t rows = 0;
  uint32_t chunks = 1, chunkRows = 0;
  uint32_t lanes = ExecutionLimits::defaultLanes;
  ops::AttentionWorkspace attention{};
  ops::MoeWorkspace moe{};
  uint64_t transientBytes = 0;
  // Decode steps of dense lanes, whose splits the device lists.
  bool stepSplits = false;
  // The expert passes run beside the layer's mixer (QwenTargetGeometry::pairsExperts), so they share no memory with it.
  bool expertsApart = false;
};

// Whether a tensor's rows outlive a layer of a prefill group; the chunks share all others, one after another.
[[nodiscard]] constexpr bool targetGroupTensor(TargetTensor tensor) noexcept {
  switch (tensor) {
  case TargetTensor::Hidden0:
  case TargetTensor::Hidden1:
  case TargetTensor::RopeCos:
  case TargetTensor::RopeSin:
  case TargetTensor::Normalized:
  case TargetTensor::GdnOutput:
  case TargetTensor::AttentionOutput:
    return true;
  default:
    break;
  }
  for (const auto routing : {&ops::MoeScratch::selectedExperts, &ops::MoeScratch::routingWeights,
                             &ops::MoeScratch::tileDescriptors, &ops::MoeScratch::tileCount,
                             &ops::MoeScratch::groupedRoutes, &ops::MoeScratch::routeRows,
                             &ops::MoeScratch::expertSlots})
    for (size_t field = 0; field < ops::kMoeScratchFields.size(); ++field)
      if (ops::kMoeScratchFields[field].buffer == routing && tensor == moeScratchTensor<TargetTensor>(field))
        return true;
  return false;
}

// Phases overlay one region, a later one overwriting an earlier: a tensor read after its phase must be Carried.
enum class TargetPhase : uint8_t { Carried, Transient, Gdn, Attention, DenseFfn, MoeFfn, Count };

[[nodiscard]] constexpr TargetPhase targetTensorPhase(TargetTensor tensor) {
  if (targetGroupTensor(tensor)) return TargetPhase::Carried;
  switch (tensor) {
  case TargetTensor::Transient:
    return TargetPhase::Transient;
  case TargetTensor::GdnPacked:
  case TargetTensor::GdnKeyRows:
  case TargetTensor::GdnValues:
  case TargetTensor::GdnDecay:
  case TargetTensor::GdnBeta:
  case TargetTensor::Recurrent:
  case TargetTensor::GdnHidden:
    return TargetPhase::Gdn;
  case TargetTensor::FullPacked:
  case TargetTensor::FullQueries:
  case TargetTensor::AttentionPartials:
  case TargetTensor::AttentionStatistics:
  case TargetTensor::AttentionHidden:
    return TargetPhase::Attention;
  case TargetTensor::AttentionSplits:
  case TargetTensor::WindowedAttentionSplits:
    return TargetPhase::Carried;
  case TargetTensor::Intermediate:
    return TargetPhase::DenseFfn;
  default:
    break;
  }
  for (const auto pass : {&ops::MoeScratch::groupedInput, &ops::MoeScratch::expertIntermediate,
                          &ops::MoeScratch::expertOutput, &ops::MoeScratch::inputCodes,
                          &ops::MoeScratch::inputScales})
    for (size_t field = 0; field < ops::kMoeScratchFields.size(); ++field)
      if (ops::kMoeScratchFields[field].buffer == pass && tensor == moeScratchTensor<TargetTensor>(field))
        return TargetPhase::MoeFfn;
  throw std::logic_error("a target tensor names no layer phase");
}
// A tensor that names no phase throws, which does not compile.
static_assert([] {
  for (uint32_t index = 0; index < targetTensorCount; ++index)
    (void)targetTensorPhase(static_cast<TargetTensor>(index));
  return true;
}(), "every target tensor names its layer phase");

// A group tensor's size covers every chunk, each chunk's part aligned.
[[nodiscard]] std::array<uint64_t, targetTensorCount> targetTensorBytes(const QwenTargetGeometry &target,
                                                                       const TargetRows &shape);

struct TargetArenaLayout final {
  std::array<uint64_t, targetTensorCount> sizes{};
  std::array<uint64_t, targetTensorCount> offsets{};
  uint64_t carriedBytes = 0;
  uint64_t bytes = 0;
};

// Carried tensors lie one after another; every transient phase starts at the same offset past them.
[[nodiscard]] inline TargetArenaLayout targetArenaLayout(const QwenTargetGeometry &target, const TargetRows &shape) {
  TargetArenaLayout layout;
  layout.sizes = targetTensorBytes(target, shape);
  uint64_t carried = 0;
  for (uint32_t index = 0; index < targetTensorCount; ++index) {
    const auto tensor = static_cast<TargetTensor>(index);
    if (targetTensorPhase(tensor) != TargetPhase::Carried) continue;
    // Of several streams, never live at once in a chunk: the first mix reads Hidden0, Normalized comes next, the final
    // mix writes Hidden1.
    if (shape.chunks > 1 && !target.mixersAddToHidden() &&
        (tensor == TargetTensor::Hidden1 || tensor == TargetTensor::Normalized)) {
      layout.offsets[index] = layout.offsets[static_cast<uint32_t>(TargetTensor::Hidden0)];
      continue;
    }
    layout.offsets[index] = carried;
    carried = checkedAdd(carried, alignUp(layout.sizes[index]), "target arena");
  }
  std::array<uint64_t, static_cast<uint32_t>(TargetPhase::Count)> cursors{};
  layout.carriedBytes = carried;
  cursors.fill(carried);
  uint64_t total = carried;
  for (uint32_t index = 0; index < targetTensorCount; ++index) {
    const TargetPhase phase = targetTensorPhase(static_cast<TargetTensor>(index));
    if (phase == TargetPhase::Carried) continue;
    uint64_t &cursor = cursors[static_cast<uint32_t>(phase)];
    // The experts' tensors come last.
    if (shape.expertsApart && phase == TargetPhase::MoeFfn && cursor == carried) cursor = total;
    layout.offsets[index] = cursor;
    cursor = checkedAdd(cursor, alignUp(layout.sizes[index]), "target arena");
    total = std::max(total, cursor);
  }
  layout.bytes = total;
  return layout;
}

// An arena's tensors. A group tensor holds chunk c's rows from c times a chunk's bytes on; c's view runs from there to
// the tensor's end.
template <class Tensor> class ArenaTensors {
public:
  template <class Layout>
  ArenaTensors(metal::MetalBackend &backend, const metal::MetalBuffer &base, const Layout &layout, uint32_t chunks,
               bool (*group)(Tensor))
      : chunks_(chunks) {
    for (uint32_t index = 0; index < views_.size(); ++index) {
      const uint64_t bytes = layout.sizes[index];
      const uint32_t views = bytes && group(static_cast<Tensor>(index)) ? chunks : 1;
      const uint64_t part = bytes / views;
      for (uint32_t view = 0; view < views; ++view)
        views_[index].push_back(bytes ? backend.view(base, layout.offsets[index] + view * part, bytes - view * part)
                                      : metal::MetalBuffer{});
    }
  }

  // Chunk `chunk`'s view of a group tensor, or the tensor its chunks share.
  [[nodiscard]] metal::MetalBuffer get(Tensor tensor, uint32_t chunk) const {
    if (chunk >= chunks_) throw std::out_of_range("arena chunk");
    const std::vector<metal::MetalBuffer> &views = views_[static_cast<uint32_t>(tensor)];
    return views.size() > 1 ? views[chunk] : views.front();
  }
  [[nodiscard]] metal::MetalBuffer get(Tensor tensor) const {
    const std::vector<metal::MetalBuffer> &views = views_[static_cast<uint32_t>(tensor)];
    if (views.size() > 1) throw std::logic_error("a prefill group's tensor is bound by its chunk");
    return views.front();
  }

private:
  uint32_t chunks_;
  std::array<std::vector<metal::MetalBuffer>, static_cast<uint32_t>(Tensor::Count)> views_{};
};

class TargetArena final : public ArenaTensors<TargetTensor> {
public:
  [[nodiscard]] static uint64_t bytes(const QwenTargetGeometry &target, const TargetRows &shape) {
    return targetArenaLayout(target, shape).bytes;
  }

  TargetArena(metal::MetalBackend &backend, const metal::MetalBuffer &base, const QwenTargetGeometry &target,
              const TargetRows &shape)
      : ArenaTensors(backend, base, targetArenaLayout(target, shape), shape.chunks, targetGroupTensor), shape_(shape) {}

  [[nodiscard]] ops::MoeScratch moeScratch(uint32_t chunk) const {
    ops::MoeScratch scratch;
    for (size_t field = 0; field < ops::kMoeScratchFields.size(); ++field)
      scratch.*ops::kMoeScratchFields[field].buffer = get(moeScratchTensor<TargetTensor>(field), chunk);
    return scratch;
  }
  [[nodiscard]] const TargetRows &shape() const noexcept { return shape_; }

private:
  TargetRows shape_;
};

enum class PrefillTensor : uint32_t {
  InputTokens,
  Captured,
  GateIntermediate,
  TargetPositions,
  DraftPositions,
  TargetInverseFrequencies,
  DraftInverseFrequencies,
  ContextProjected,
  ContextHidden,
  ContextKv,
  DraftRopeCos,
  DraftRopeSin,
  LinearPartials,
  LinearCounters,
  // The int8 prefill tile's codes and scales.
  LinearTable,
  LinearSums,
  // The rotated input of a rotated projection.
  LinearRotated,
  // The rows of a projection's LoRA update.
  LinearLoraDown,
  LinearLoraRows,
  // The convolution and auxiliary states that a prefill group's chunks pass on where the lane's next cell cannot.
  GroupCell,
  // Each sequence's rows of the chunk (SplashLaneRows), written by the host.
  LaneLayout,
  Count,
};

constexpr uint32_t prefillTensorCount =
    static_cast<uint32_t>(PrefillTensor::Count);

// Whether a tensor's rows outlive a layer of a prefill group, which then holds every chunk's rows.
[[nodiscard]] constexpr bool prefillGroupTensor(PrefillTensor tensor) noexcept {
  switch (tensor) {
  case PrefillTensor::InputTokens:
  case PrefillTensor::LaneLayout:
  case PrefillTensor::TargetPositions:
  case PrefillTensor::Captured:
  case PrefillTensor::DraftPositions:
  case PrefillTensor::DraftRopeCos:
  case PrefillTensor::DraftRopeSin:
    return true;
  default:
    return false;
  }
}

// Whether a tensor lies over the target's transient workspace. The draft fills and reads these tables
// only before a pass's first target layer or after its last, so no transient tensor is live with them.
[[nodiscard]] constexpr bool prefillContextTensor(PrefillTensor tensor) noexcept {
  return tensor == PrefillTensor::ContextProjected || tensor == PrefillTensor::ContextHidden ||
         tensor == PrefillTensor::ContextKv;
}

[[nodiscard]] TargetRows prefillTargetRows(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators);
[[nodiscard]] std::array<uint64_t, prefillTensorCount>
prefillTensorBytes(const RuntimeGeometry &geometry,
                   const ops::ExecutionPlans &operators);
// The target step tensors, the draft's context tables over their transient part, then the other prefill tensors.
struct PrefillArenaLayout final {
  TargetArenaLayout target;
  std::array<uint64_t, prefillTensorCount> sizes{};
  std::array<uint64_t, prefillTensorCount> offsets{};
  uint64_t bytes = 0;
};
[[nodiscard]] PrefillArenaLayout prefillArenaLayout(const RuntimeGeometry &geometry,
                                                    const ops::ExecutionPlans &operators);
// Includes the target's own prefill scratch.
[[nodiscard]] uint64_t plannedPrefillBytes(const RuntimeGeometry &geometry,
                                           const ops::ExecutionPlans &operators);

// Owns the scratch of prefill commands. get(tensor, c) views chunk c's rows of a group tensor.
class PrefillArena final {
public:
  PrefillArena(metal::MetalBackend &backend, const RuntimeGeometry &geometry,
                const ops::ExecutionPlans &operators)
      : layout_(prefillArenaLayout(geometry, operators)),
        base_(backend.allocateBuffer(layout_.bytes, metal::BufferStorage::Shared, "qwen-shared-prefill")),
        target_(backend, base_, geometry.target, prefillTargetRows(geometry, operators)),
        tensors_(backend, base_, layout_, geometry.prefillChunks, prefillGroupTensor) {
    if (geometry.prefillChunks > 1)
      groupCell_ = groupCellBuffers(backend, get(PrefillTensor::GroupCell), geometry.target.stateLayout);
    writeConstants(geometry);
  }

  // The whole buffer, whose memory StepScratch gives back and takes again.
  [[nodiscard]] metal::MetalBuffer buffer() const noexcept { return base_; }
  // Must run again whenever the arena's memory came back (StepScratch).
  void writeConstants(const RuntimeGeometry &geometry) const {
    // A target without RoPE has no table; its draft always has one.
    auto *target = static_cast<float *>(
        get(PrefillTensor::TargetInverseFrequencies).contents());
    auto *draft = static_cast<float *>(
        get(PrefillTensor::DraftInverseFrequencies).contents());
    if ((geometry.target.rotaryPairs && !target) || (!draft && geometry.draftRotaryPairs()))
      throw std::logic_error("RoPE frequencies are not CPU-visible");
    if (geometry.target.rotaryPairs)
      rotaryInverseFrequencies(geometry.target.rotaryTheta, geometry.target.rotaryPairs,
                               geometry.target.ropeScaling, {target, geometry.target.rotaryPairs});
    if (geometry.draftRotaryPairs())
      rotaryInverseFrequencies(geometry.draft.rotaryTheta, geometry.draftRotaryPairs(), {},
                               {draft, geometry.draftRotaryPairs()});
    // Split projections return their counters to zero; they start there.
    if (const metal::MetalBuffer counters = get(PrefillTensor::LinearCounters))
      std::memset(counters.contents(), 0, counters.sizeBytes());
  }

  [[nodiscard]] metal::MetalBuffer get(PrefillTensor tensor, uint32_t chunk) const {
    return tensors_.get(tensor, chunk);
  }
  [[nodiscard]] metal::MetalBuffer get(PrefillTensor tensor) const { return tensors_.get(tensor); }
  // Lends decode one of two slots of the transient workspace; a prompt drops the loan first. Empty if both do not fit.
  [[nodiscard]] metal::MetalBuffer borrowTarget(metal::MetalBackend &backend, uint64_t bytes, uint32_t slot) const {
    const TargetArenaLayout &target = layout_.target;
    if (!bytes || bytes > (target.bytes - target.carriedBytes) / 2 || slot > 1)
      return {};
    return backend.view(base_, target.carriedBytes + slot * bytes, bytes);
  }
  // Null without groups. It has no recurrent states: those lie in the lane's next cell.
  [[nodiscard]] const GdnParityBuffers *groupCell() const noexcept {
    return groupCell_ ? &*groupCell_ : nullptr;
  }
  [[nodiscard]] const TargetArena &target() const noexcept { return target_; }
  [[nodiscard]] uint64_t bytes() const noexcept { return layout_.bytes; }

private:
  PrefillArenaLayout layout_;
  metal::MetalBuffer base_;
  TargetArena target_;
  ArenaTensors<PrefillTensor> tensors_;
  std::optional<GdnParityBuffers> groupCell_;
};

// A decode step's own tensors, beside the target step tensors: per row of the step (decodeRowTensor) or per lane.
enum class DecodeTensor : uint32_t {
  InputTokens,
  DraftPositions,
  ContextProjected,
  ContextHidden,
  ContextKv,
  CapturedTargetHidden,
  DraftQueryKeys,
  DraftQueryValues,
  DraftRopeCos,
  DraftRopeSin,
  FinalHidden,
  Logits,
  // GgufRankedRow a row.
  HeadRanks,
  ArgmaxValues,
  ArgmaxIndices,
  TargetPartialMasses,
  TargetVocabularyRows,
  ConstraintMasks,
  OutputTokens,
  RetainedCount,
  // Each lane's accepted path: the mask of its verify rows that acceptance retained.
  RetainedRows,
  AcceptedCount,
  // Each lane's rows of a step (SplashLaneRows), written on the device.
  LaneLayout,
  DraftInputTokens,
  // Draft attention parameters, written by the host for a cycle's own draft step or by a cycle's tail for the next.
  DraftAttentionLengths,
  DraftHidden0,
  DraftHidden1,
  DraftNormalized,
  DraftDynamic,
  DraftConvolved,
  DraftProposalQkv,
  DraftAttention,
  DraftProjected,
  DraftResidual,
  DraftIntermediate,
  DraftFinalHidden,
  SelectorHidden,
  Candidates,
  Unary,
  TopPartialIds,
  TopPartialValues,
  // Each row's place in its lane's tree (metal/abi/VerifyTree.h).
  TreeRows,
  // Each lane's draft tree as the selector grew it, best first.
  DraftTreeTokens,
  DraftTrees,
  DraftTreeScores,
  DraftTreeCaps,
  DraftTreeSizes,
  // Each lane's host chain of its tree, written by the host.
  ChainTokens,
  ChainRates,
  // Each lane's thinking cutoff end tokens, written by the host as it encodes a selection.
  CutoffTokens,
  // Indexed by state lane: one table of kMaximumPageTableEntries entries per page of a block.
  PageTable,
  // Indexed by state lane, for a layout with a block index: the entries of the pages' index.
  IndexTable,
  // For spilled K/V: where each entry of a verify's block lists reads its block, laid out as the lists are.
  Locations,
  // Indexed by state lane: a penalized request's penalty words.
  PenaltyState,
  Count,
};

constexpr uint32_t decodeTensorCount =
    static_cast<uint32_t>(DecodeTensor::Count);

// Whether a tensor holds a step's packed rows; the others hold a share per batch lane, or per state lane where noted.
[[nodiscard]] constexpr bool decodeRowTensor(DecodeTensor tensor) noexcept {
  switch (tensor) {
  case DecodeTensor::InputTokens:
  case DecodeTensor::ContextProjected:
  case DecodeTensor::ContextHidden:
  case DecodeTensor::ContextKv:
  case DecodeTensor::CapturedTargetHidden:
  case DecodeTensor::FinalHidden:
  case DecodeTensor::Logits:
  case DecodeTensor::HeadRanks:
  case DecodeTensor::ArgmaxValues:
  case DecodeTensor::ArgmaxIndices:
  case DecodeTensor::TargetPartialMasses:
  case DecodeTensor::TargetVocabularyRows:
  case DecodeTensor::OutputTokens:
  case DecodeTensor::TreeRows:
    return true;
  default:
    return false;
  }
}
// Whether a tensor holds the rows of the draft's own projections, the longest block a lane.
[[nodiscard]] constexpr bool draftRowTensor(DecodeTensor tensor) noexcept {
  switch (tensor) {
  case DecodeTensor::DraftHidden0:
  case DecodeTensor::DraftHidden1:
  case DecodeTensor::DraftNormalized:
  case DecodeTensor::DraftDynamic:
  case DecodeTensor::DraftConvolved:
  case DecodeTensor::DraftProposalQkv:
  case DecodeTensor::DraftAttention:
  case DecodeTensor::DraftProjected:
  case DecodeTensor::DraftResidual:
  case DecodeTensor::DraftIntermediate:
  case DecodeTensor::DraftFinalHidden:
  case DecodeTensor::SelectorHidden:
    return true;
  default:
    return false;
  }
}
// `draftLanes` is what the draft row tensors hold (draftArenaLanes), which may exceed `lanes`.
[[nodiscard]] constexpr uint32_t decodeTensorArenaLanes(DecodeTensor tensor, uint32_t lanes,
                                                        uint32_t draftLanes) noexcept {
  return draftRowTensor(tensor) ? draftLanes : lanes;
}
// The shares of a slice of `lanes` lanes. A row tensor's are kDecodeRows rows each and belong to no lane.
[[nodiscard]] constexpr uint32_t decodeTensorShares(DecodeTensor tensor, uint32_t lanes) noexcept {
  return decodeRowTensor(tensor) ? ops::mostStorageRows(ExecutionLimits::stepRows(lanes)) / kDecodeRows : lanes;
}
// More than `lanes` where plans store whole tiles: padding rows read stale activations, and no row reads theirs.
[[nodiscard]] uint32_t draftStepLanes(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators,
                                      uint32_t lanes);
// The most any draft step up to the runtime's lanes binds.
[[nodiscard]] uint32_t draftArenaLanes(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators);
[[nodiscard]] TargetRows decodeTargetRows(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators);

[[nodiscard]] std::array<uint64_t, decodeTensorCount>
decodeTensorBytes(const RuntimeGeometry &geometry,
                  const ops::ExecutionPlans &operators);
// The target step tensors come first: placed after the lanes' tensors, they slow the step's projections.
// Within a tensor lanes are not aligned; only whole tensors are.
[[nodiscard]] uint64_t decodeArenaBaseBytes(const RuntimeGeometry &geometry,
                                            const ops::ExecutionPlans &operators);
// The base with its gate and linear scratch buffers, each in whole host pages.
[[nodiscard]] uint64_t decodeArenaBytes(const RuntimeGeometry &geometry,
                                        const ops::ExecutionPlans &operators);
// Includes the target's own decode scratch.
[[nodiscard]] uint64_t plannedDecodeBytes(const RuntimeGeometry &geometry,
                                          const ops::ExecutionPlans &operators);
// The bytes of PageTable with `pages` tables a lane, in whole host pages.
[[nodiscard]] uint64_t decodePageTableBytes(const RuntimeGeometry &geometry, uint32_t pages);

class DecodeArena final {
public:
  DecodeArena(metal::MetalBackend &backend, RuntimeGeometry geometry,
               const ops::ExecutionPlans &operators)
      : backend_(backend), geometry_(std::move(geometry)),
        base_(backend_.allocateBuffer(decodeArenaBaseBytes(geometry_, operators), metal::BufferStorage::Shared,
                                      "qwen-shared-decode")),
        target_(backend_, base_, geometry_.target, decodeTargetRows(geometry_, operators)),
        draftLanes_(draftArenaLanes(geometry_, operators)), buffers_{base_} {
    auto sizes = decodeTensorBytes(geometry_, operators);
    uint64_t cursor = TargetArena::bytes(geometry_.target, target_.shape());
    for (uint32_t index = 0; index < sizes.size(); ++index) {
      const auto tensor = static_cast<DecodeTensor>(index);
      const uint64_t stride = sizes[index];
      const uint32_t shares = decodeTensorShares(tensor, lanes(tensor));
      offsets_[index] = cursor;
      sizes_[index] = stride;
      const auto view = [&](uint64_t offset, uint64_t bytes) {
        return stride ? backend_.view(base_, offset, bytes) : metal::MetalBuffer{};
      };
      if (!decodeRowTensor(tensor))
        for (uint32_t lane = 0; lane < shares; ++lane)
          laneViews_[index].push_back(view(cursor + uint64_t{lane} * stride, stride));
      for (uint32_t width = 1; width <= lanes(tensor); ++width)
        slices_[index].push_back(view(cursor, uint64_t{decodeTensorShares(tensor, width)} * stride));
      cursor += alignUp(checkedMultiply(stride, shares, "decode tensor"));
    }
    if (cursor != decodeArenaBaseBytes(geometry_, operators))
      throw std::logic_error("decode arena mismatch");
    const auto allocate = [&](uint64_t bytes, metal::BufferStorage storage, const char *label) {
      return bytes ? buffers_.emplace_back(backend_.allocateBuffer(alignUp(bytes), storage, label))
                   : metal::MetalBuffer{};
    };
    gateScratch_ = allocate(gateScratchBytes(geometry_, operators), metal::BufferStorage::Private,
                            "qwen-gate-scratch");
    // A field stays empty when no plan uses it.
    const auto linearSize = linearScratchSize(geometry_, operators);
    linearScratch_.input = allocate(linearSize.input, metal::BufferStorage::Private, "linear-input");
    linearScratch_.sums = allocate(linearSize.sums, metal::BufferStorage::Private, "linear-sums");
    linearScratch_.partials =
        allocate(linearSize.partials, metal::BufferStorage::Private, "linear-partials");
    linearScratch_.counters =
        allocate(linearSize.counters, metal::BufferStorage::Shared, "linear-counters");
    linearScratch_.rotated = allocate(linearSize.rotated, metal::BufferStorage::Private, "linear-rotated");
    linearScratch_.loraDown = allocate(linearSize.loraDown, metal::BufferStorage::Private, "linear-lora-down");
    linearScratch_.loraRows = allocate(linearSize.loraRows, metal::BufferStorage::Private, "linear-lora-rows");
    bytes_ = decodeArenaBytes(geometry_, operators);
    writeConstants();
  }

  // The whole buffers, whose memory StepScratch gives back and takes again.
  [[nodiscard]] const std::vector<metal::MetalBuffer> &buffers() const noexcept { return buffers_; }
  // Must run again whenever the arena's memory came back (StepScratch).
  void writeConstants() const {
    // Split projections return their counters to zero; they start there.
    if (linearScratch_.counters)
      std::memset(linearScratch_.counters.contents(), 0, linearScratch_.counters.sizeBytes());
  }

  [[nodiscard]] uint32_t lanes() const noexcept { return geometry_.target.lanes; }
  // The lanes `tensor` holds, the most of its slices.
  [[nodiscard]] uint32_t lanes(DecodeTensor tensor) const noexcept {
    return decodeTensorArenaLanes(tensor, lanes(), draftLanes_);
  }

  // Lane `lane`'s own share; throws for a row tensor.
  [[nodiscard]] metal::MetalBuffer get(uint32_t lane, DecodeTensor tensor) const {
    if (decodeRowTensor(tensor))
      throw std::invalid_argument("a decode row tensor holds no lane's own share");
    const std::vector<metal::MetalBuffer> &views = laneViews_[static_cast<uint32_t>(tensor)];
    if (lane >= views.size())
      throw std::out_of_range("invalid decode lane");
    return views[lane];
  }

  // The first `lanes` lanes. The views are built with the arena, since a step binds dozens of them.
  [[nodiscard]] const metal::MetalBuffer &batchSlice(DecodeTensor tensor, uint32_t lanes) const {
    const std::vector<metal::MetalBuffer> &slices = slices_[static_cast<uint32_t>(tensor)];
    if (!lanes || lanes > slices.size())
      throw std::out_of_range("invalid decode batch width");
    // Empty for scratch this model does not use, such as MoE tensors of a dense target.
    return slices[lanes - 1];
  }
  [[nodiscard]] metal::MetalBuffer all(DecodeTensor tensor) const { return batchSlice(tensor, lanes(tensor)); }
  [[nodiscard]] ops::SamplingBuffers samplingBuffers(uint32_t lanes) const {
    auto d = [&](DecodeTensor tensor) { return batchSlice(tensor, lanes); };
    return {d(DecodeTensor::Logits),
            d(DecodeTensor::TargetPartialMasses),
            d(DecodeTensor::TargetVocabularyRows),
            d(DecodeTensor::ConstraintMasks),
            d(DecodeTensor::OutputTokens),
            d(DecodeTensor::ArgmaxValues),
            d(DecodeTensor::ArgmaxIndices),
            d(DecodeTensor::InputTokens),
            d(DecodeTensor::TreeRows),
            d(DecodeTensor::LaneLayout),
            d(DecodeTensor::CutoffTokens)};
  }

  [[nodiscard]] const TargetArena &target() const noexcept { return target_; }
  // Some of a step's packed rows of a row tensor; empty if the target does not use the tensor.
  [[nodiscard]] metal::MetalBuffer rows(DecodeTensor tensor, ops::LaneRows rows) const {
    if (!decodeRowTensor(tensor))
      throw std::invalid_argument("a lane's own decode tensor holds no step rows");
    const uint32_t index = static_cast<uint32_t>(tensor);
    // A lane's share holds kDecodeRows rows.
    return stepRows(base_, offsets_[index], sizes_[index] / kDecodeRows, rows);
  }
  [[nodiscard]] metal::MetalBuffer rows(TargetTensor tensor, ops::LaneRows rows) const {
    const metal::MetalBuffer whole = target_.get(tensor);
    return stepRows(whole, 0, whole ? whole.sizeBytes() / target_.shape().rows : 0, rows);
  }
  [[nodiscard]] metal::MetalBuffer lanesRows(TargetTensor tensor, uint32_t lanes) const {
    if (!lanes || lanes > geometry_.target.lanes)
      throw std::out_of_range("invalid decode batch width");
    return rows(tensor, {0, ExecutionLimits::stepRows(lanes)});
  }

  [[nodiscard]] ops::LinearScratch linearScratch() const { return linearScratch_; }
  static ops::LinearScratchSize linearScratchSize(const RuntimeGeometry &geometry,
                                                 const ops::ExecutionPlans &operators);

  [[nodiscard]] metal::MetalBuffer gateScratch() const { return gateScratch_; }

  static uint64_t gateScratchBytes(const RuntimeGeometry &geometry,
                                  const ops::ExecutionPlans &operators) {
    // The target's dense FFN and the draft, which is always dense, use the one gate buffer in turn.
    const uint64_t draft =
        geometry.draft.dflash() ? operators.draftLinear().gateUpWorkspace(
                                      {geometry.draft.intermediateSize, geometry.draft.hiddenSize},
                                      operators.draftStepRows(geometry.draft.longestBlock, geometry.target.lanes))
                                : 0;
    uint64_t target = 0;
    for (const auto &p : geometry.target.gateUpProjections)
      target = std::max(target, operators.decodeLinear().gateUpWorkspace(p, geometry.target.stepRows()));
    return std::max(target, draft);
  }

  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }

private:
  // Empty when `row`, the bytes of one row, is 0.
  [[nodiscard]] metal::MetalBuffer stepRows(const metal::MetalBuffer &buffer, uint64_t offset, uint64_t row,
                                            ops::LaneRows rows) const {
    if (!rows.rows || uint64_t{rows.first} + rows.rows > geometry_.target.stepRows())
      throw std::out_of_range("invalid decode step rows");
    if (!row) return {};
    return backend_.view(buffer, offset + rows.first * row, rows.rows * row);
  }

  metal::MetalBackend &backend_;
  RuntimeGeometry geometry_;
  metal::MetalBuffer base_;
  TargetArena target_;
  uint32_t draftLanes_ = 0;
  // By tensor, then by lane; slices_ by tensor, then by lanes - 1. A row tensor has no lane views.
  std::array<std::vector<metal::MetalBuffer>, decodeTensorCount> laneViews_{};
  std::array<std::vector<metal::MetalBuffer>, decodeTensorCount> slices_{};
  std::array<uint64_t, decodeTensorCount> offsets_{};
  std::array<uint64_t, decodeTensorCount> sizes_{};
  std::vector<metal::MetalBuffer> buffers_;
  metal::MetalBuffer gateScratch_;
  ops::LinearScratch linearScratch_;
  uint64_t bytes_ = 0;
};

// Prefill plans read plain bf16 rows; the int8 prefill tile quantizes them into the table and sums.
[[nodiscard]] ops::LinearScratch prefillLinearScratch(const PrefillArena &arena);
// A step's tensors of the arena, of chunk `chunk` where each chunk of a prefill group holds its own.
[[nodiscard]] QwenTargetPrefillBuffers targetBuffers(const TargetArena &target, uint32_t chunk);
[[nodiscard]] QwenTargetPrefillBuffers prefillBuffers(const PrefillArena &arena, uint32_t chunk);

} // namespace splash::model

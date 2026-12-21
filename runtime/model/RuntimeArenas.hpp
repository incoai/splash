#pragma once

// Shared Qwen prefill/decode scratch layouts and allocation owners.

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
// The most rows of a decode lane, its verify block's. A decode step's packed
// rows, its lanes' together, are at most QwenTargetGeometry::stepRows: what
// the decode arena holds.
inline constexpr uint32_t kDecodeRows = ExecutionLimits::targetVerifyRows;
// The rows of a decode lane's draft block (its query rows), the first of a
// verify block's positions.
inline constexpr uint32_t kDraftRows = ExecutionLimits::draftQueryRows;
// Per-lane sampling uniforms handed to the sampler each cycle, in the
// layout of metal/abi/Sampling.h.
inline constexpr uint32_t kSamplingUniformCount = SPLASH_SAMPLING_UNIFORMS;
inline constexpr uint32_t kDraftProposalTokens = ExecutionLimits::draftProposalTokens;
inline constexpr uint32_t kPrefillRows = ExecutionLimits::prefillTokenBudget;
// A prefill group (QwenTarget::addPrefill): a command of up to this many
// chunks of kPrefillRows rows, run layer by layer, so that a target whose
// experts stream reads each layer's once for all of them, and one whose K/V
// spills reads each attention layer's spilled history once
// (model::SpilledKvReads). A group holds the tensors its chunks carry from
// layer to layer once per chunk (prefillGroupTensor), and requests that
// arrive while it runs wait for the whole command: four chunks read a layer
// once per 8192 rows and keep both bounded.
inline constexpr uint32_t kPrefillGroupChunks = 4;
inline constexpr uint32_t kTileRows = kv::kPageTokens;
inline constexpr uint32_t kDraftCacheStride = ExecutionLimits::draftContextTokens;
inline constexpr uint32_t kMaximumPageTableEntries =
    (kv::kMaximumPhysicalTokens + kv::kPageTokens - 1) / kv::kPageTokens;

struct RuntimeGeometry final {
  QwenTargetGeometry target;
  DFlashDraftLayout draft;
  // The attention of a target whose K/V spills (ModelCapabilities::sparseKv),
  // whose runtime reads it through the hot block cache and the history
  // stream (RuntimeContext); none for K/V that stays in memory.
  std::optional<SparseKvShape> spilledKv;
  // The chunks of a prefill command: a group's for a target whose experts
  // stream or whose K/V spills; two halves of kPrefillRows for a dense
  // target, whose Neural Engine split pipelines a command's two steps
  // (ops::AneFfn::firstStepRows); otherwise one. And the rows each chunk's
  // views of the group's tensors begin after the one before's: a group's
  // tensors hold prefillChunks * prefillChunkRows rows, the first chunk's view
  // all of them, so that a dense target's command of one step takes them all.
  uint32_t prefillChunks = 1, prefillChunkRows = kPrefillRows;
  // Whether the target's experts stream from the SSD.
  bool streamedExperts = false;
  // The step scratch the target keeps itself beside the arenas.
  QwenTargetScratchBytes targetScratch{};
  // The target's layout, whose family sizes what its own operators take
  // (qwenTargetAttentionWorkspace).
  TargetLayout layout{};

  // The geometry of `model` as it loaded, or with `parts` streaming
  // whatever streams of it as it loaded (plannedRuntimeMemory). Only a
  // block-sparse target with a spillable layout (kv::Layout::spillable)
  // reads spilled K/V.
  [[nodiscard]] static RuntimeGeometry from(const LoadedModel &model,
                                            kv::Format kvFormat,
                                            ops::GdnStateFormat stateFormat) {
    return from(model, kvFormat, stateFormat, StreamedParts::loaded(model));
  }
  [[nodiscard]] static RuntimeGeometry from(const LoadedModel &model, kv::Format kvFormat,
                                            ops::GdnStateFormat stateFormat, StreamedParts parts,
                                            uint32_t lanes = ExecutionLimits::defaultLanes,
                                            bool shardedSelection = true) {
    const DFlashDraftLayout &draft = model.draft.layout;
    return from(model.descriptor, draft,
                std::visit([&](const auto &weights) { return qwenTargetGeometry(weights, draft.targetLayerIds()); },
                           model.target),
                kvFormat, stateFormat, parts, lanes, shardedSelection);
  }
  // The same with a cached state's form as `states`, a runtime's state
  // storage's, holds it (GdnStateLayout::cachedCodes).
  [[nodiscard]] static RuntimeGeometry from(const LoadedModel &model, kv::Format kvFormat,
                                            const GdnStateLayout &states, StreamedParts parts,
                                            uint32_t lanes = ExecutionLimits::defaultLanes,
                                            bool shardedSelection = true) {
    RuntimeGeometry result = from(model, kvFormat, states.format, parts, lanes, shardedSelection);
    result.target.stateLayout.cachedCodes = states.cachedCodes;
    return result;
  }
  // The geometry of a model of `descriptor` whose draft is of `draft` and
  // whose target's weights give `target` (qwenTargetGeometry, as they loaded
  // or as their files plan them, plannedTargetGeometry), with `parts`
  // streaming, of a runtime of `lanes` lanes, one to
  // ExecutionLimits::maximumBatchWidth, whose context may reach sharded
  // selection where `shardedSelection` (QwenTargetGeometry::shardedSelection).
  [[nodiscard]] static RuntimeGeometry from(const ModelDescriptor &descriptor, const DFlashDraftLayout &draft,
                                            QwenTargetGeometry target, kv::Format kvFormat,
                                            ops::GdnStateFormat stateFormat, StreamedParts parts,
                                            uint32_t lanes = ExecutionLimits::defaultLanes,
                                            bool shardedSelection = true) {
    if (!lanes || lanes > ExecutionLimits::maximumBatchWidth)
      throw std::invalid_argument("invalid model runtime lanes");
    if (const std::optional<std::string> refusal = kvFormatRefusal(descriptor, kvFormat))
      throw std::invalid_argument(*refusal);
    RuntimeGeometry result;
    target.lanes = lanes;
    target.shardedSelection = shardedSelection;
    result.draft = draft;
    result.target = std::move(target);
    result.target.kvLayout = descriptor.targetKvLayout;
    result.target.kvLayout.format = kvFormat;
    result.target.stateLayout = descriptor.stateLayout.target;
    result.target.stateLayout.format = stateFormat;
    result.target.ropeScaling = descriptor.ropeScaling;
    if (parts.kv) result.spilledKv = descriptor.capabilities.sparseKv;
    result.streamedExperts = parts.experts;
    // Streamed experts run the bf16 passes on the slots their load fills
    // (MoE::addRouted), so a start that streams them takes no int8 passes:
    // the plan from the files and the model as it loaded decide it alike.
    if (parts.experts) result.target.moeInt8Experts = false;
    if (parts.experts || parts.kv) {
      result.prefillChunks = kPrefillGroupChunks;
    } else if (result.target.ffnKind != QwenFfnKind::SparseMoe) {
      result.prefillChunks = 2;
      result.prefillChunkRows = kPrefillRows / 2;
    }
    // A draft reads the target's rows and shares its vocabulary; a model
    // without one captures none.
    const bool draftFits = !result.draft.present() ||
                           (result.target.hiddenSize == result.draft.hiddenSize &&
                            result.target.vocabularySize == result.draft.vocabularySize);
    if (!result.target.valid() || !result.draft.stateLayout().valid() ||
        (parts.kv && !result.target.kvLayout.spillable()) ||
        result.target.contextTokens() != descriptor.capabilities.maximumContextTokens || !draftFits ||
        result.target.capturedHiddenSize() != result.draft.targetHiddenSize()) {
      throw std::invalid_argument("invalid model runtime geometry");
    }
    // Sized from the geometry, once it is valid.
    result.layout = descriptor.target;
    result.targetScratch = std::visit(
        [&](const auto &layout) {
          return qwenTargetScratchBytes(layout, result.target, result.prefillChunks, parts.tableRowBytes);
        },
        descriptor.target);
    return result;
  }

  // The pairs of the RoPE tables of a DFlash2 draft's rows; a model without
  // one has none.
  [[nodiscard]] uint32_t draftRotaryPairs() const noexcept {
    return draft.dflash() ? draft.attentionHeadDimension / 2 : 0;
  }
  [[nodiscard]] uint32_t maskWords() const noexcept {
    return maskWordsPerToken(target.vocabularySize);
  }
};

// What one prefill command of a runtime of `geometry` may hold: its chunks'
// rows; passes over the target's layers, at most one a layer, or with the
// Neural Engine's FFN split one, as the split takes a chunk's layers whole
// (QwenTarget::requirePrefill), and the least rows of a chunk the split
// takes, from which a command costs the split's rate (`aneFfnRows`,
// ops::AneFfn::minimumRows; 0 without the split); one lane whose rows run
// past a chunk, as a prefill group passes each lane's state between its
// parts through its one scratch cell (PrefillArena::groupCell); the history
// of one lane streamed (KvHistoryStream) where K/V spills, none where it
// stays in memory; whether its experts stream; and in one attention layer
// the pairs of a full chunk at the end of the native window.
[[nodiscard]] inline CommandLimits commandLimits(const RuntimeGeometry &geometry, uint32_t aneFfnRows) noexcept {
  const auto &target = geometry.target;
  CommandLimits limits{.commandRows = geometry.prefillChunks * geometry.prefillChunkRows,
                       .layers = target.layers,
                       .maximumPasses = aneFfnRows ? 1u : target.layers,
                       .minimumUnitRows = aneFfnRows ? aneFfnRows : 1u,
                       .lanesPastChunk = 1,
                       .lanes = target.lanes,
                       .indexPageLanes = geometry.spilledKv ? 1u : 0u,
                       .streamsWeights = geometry.streamedExperts,
                       .attentionPairs = denseAttentionPairs(target.nativeContextTokens - kPrefillRows, kPrefillRows)};
  if (geometry.streamedExperts && target.hy4.present()) {
    // Hy4 reuses its FFN scratch every tile. Each tile loads its experts in
    // half-staging rounds and may add a resident overlap and a read-ahead
    // buffer, a command buffer each: the tiles take three quarters of the
    // queue's (384 of 512), the rest of the pass the last quarter.
    const uint64_t routes = target.expertsPerToken;
    const uint64_t staging = std::max<uint64_t>(2, std::min<uint64_t>(target.experts, ExpertStore::cycleRows() * routes));
    const uint64_t routed = std::min<uint64_t>(target.experts, kHy4PrefillTileRows * routes);
    const uint64_t rounds = (routed + staging / 2 - 1) / (staging / 2);
    limits.passTileRows = kHy4PrefillTileRows;
    constexpr uint64_t tileBuffers = metal::kMaximumCommandBuffers - metal::kMaximumCommandBuffers / 4;
    limits.maximumPassTiles = std::max(1u, static_cast<uint32_t>(tileBuffers / (rounds + 2)));
    limits.commandRows = std::min(limits.commandRows, limits.maximumPassTiles * limits.passTileRows);
  }
  return limits;
}

// The attention layers of `target` before its layer `layer`.
[[nodiscard]] inline uint32_t attentionLayersBefore(const QwenTargetGeometry &target, uint32_t layer) noexcept {
  uint32_t attention = 0;
  for (uint32_t before = 0; before < layer; ++before)
    attention += target.isFullAttentionLayer(before);
  return attention;
}

// How far the rows of attention layer `attention` of `target` reach back: a
// sliding layer's window, the row's own key included (the window's other
// keys are kv::Layout::windowTokens); a block-sparse target's indexer
// selection; Hy4's window on its sliding layers, its indexer's top keys on
// the others; else every key.
[[nodiscard]] inline AttentionReach attentionReach(const QwenTargetGeometry &target, uint32_t attention) noexcept {
  if (target.hy4.present())
    return target.slidingLayers >> attention & 1 ? AttentionReach{.windowTokens = target.slidingWindow}
                                                 : AttentionReach{.windowTokens = target.hy4.indexerTopK};
  if (const uint32_t window = target.attentionVariant(attention).windowTokens)
    return {.windowTokens = window + 1};
  if (target.kvLayout.reads == kv::Reads::SelectedBlocks)
    return {.denseHistoryTokens = target.indexerTokens(),
            .selectedTokens = target.indexerTokens(),
            .blockTokens = target.indexerBlockTokens};
  return {};
}

// What a pass from layer `first` with `passesLeft` passes left (passLayers)
// of a prefill command of `lanes` computes on `target` (Model::prefillWork):
// each attention layer's pairs over the lanes' rows at its reach, the most of
// them over every attention layer whatever the pass (a pass does not split a
// layer), and their sum over the pass's layers. What the pass reads is the
// runtime's to add.
[[nodiscard]] inline CommandWork prefillCommandWork(const QwenTargetGeometry &target,
                                                    std::span<const PrefillLane> lanes, uint32_t first,
                                                    uint32_t passesLeft) noexcept {
  const LayerRange run = passLayers(first, passesLeft, target.layers);
  CommandWork work;
  for (uint32_t layer = 0, attention = 0; layer < target.layers; ++layer) {
    if (!target.isFullAttentionLayer(layer))
      continue;
    const AttentionReach reach = attentionReach(target, attention++);
    uint64_t pairs = 0;
    for (const PrefillLane &lane : lanes)
      pairs += attentionPairs(reach, lane.position, lane.rows);
    work.layerAttentionPairs = std::max(work.layerAttentionPairs, pairs);
    if (layer >= run.first && layer < run.end)
      work.attentionPairs += pairs;
  }
  return work;
}

template <class T> constexpr uint64_t bytesFor(uint64_t elements) noexcept {
  return elements * sizeof(T);
}

// The tensors of a target step (QwenTargetPrefillBuffers) over the rows of
// its command's sequences, sized by their rows: a prompt chunk's, or a decode
// step's lanes' (TargetArena).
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
  // The splits of a decode step's lanes as the device lists them once a step
  // (ops::AttentionRows::splits), for the layers of the whole history and those
  // of a sliding window (QwenTarget::planAttention).
  AttentionSplits,
  WindowedAttentionSplits,
  AttentionHidden,
  AttentionOutput,
  RopeCos,
  RopeSin,
  // One tensor per ops::kMoeScratchFields entry, in its order (moeScratchTensor).
  MoeScratch,
  MoeScratchLast = MoeScratch + ops::kMoeScratchFields.size() - 1,
  Count,
};

constexpr uint32_t targetTensorCount = static_cast<uint32_t>(TargetTensor::Count);

// The arena tensor of MoE scratch field `field` (ops::kMoeScratchFields).
template <class Tensor>
constexpr Tensor moeScratchTensor(size_t field) noexcept {
  return static_cast<Tensor>(static_cast<uint32_t>(Tensor::MoeScratch) + field);
}

// The commands a TargetArena serves: up to `rows` rows a chunk, of `chunks`
// chunks (a prefill group's), whose attention's workspace is `attention` and
// whose MoE blocks' `moe` (the operators' bounds of the plans its commands
// run), each chunk of at most `lanes` sequences, the runtime's lanes.
// The rows of a step's tensors, and of a group's: `chunks` chunks whose
// group tensors (targetGroupTensor) hold `chunkRows` rows each in turn.
struct TargetRows final {
  uint32_t rows = 0;
  uint32_t chunks = 1, chunkRows = 0;
  uint32_t lanes = ExecutionLimits::defaultLanes;
  ops::AttentionWorkspace attention{};
  ops::MoeWorkspace moe{};
  // Whether its commands are decode steps of several dense lanes, whose splits
  // the device lists (TargetTensor::AttentionSplits).
  bool stepSplits = false;
};

// Whether a target tensor's rows outlive a layer of a prefill group, which
// then holds every chunk's: the rows the layers carry (the hidden rows and
// RoPE), those of the FFN its routed experts read after the layer's load
// (input, the mixer's output they add to, the MoE's routing and its copy of
// the slot table). The chunks share the rest of the MoE scratch, which each
// chunk's routed work uses from its gather, or its first expert pass where
// those read the chunk's rows in place, through its combine, one chunk's
// after another's (QwenTarget::addPrefillLayers).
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

// The phase of a layer whose dispatches use a target step tensor: a GDN or an
// attention mixer, then a dense FFN (whose GPU channels complete before AneFfn
// returns) or a MoE block (its routing scores and expert passes). The phases'
// tensors share one page-aligned region past the carried ones, each phase's
// from its start (214.6 MiB less prefill scratch on Qwen3.6-35B-A3B, 193.3
// where its expert passes read a chunk's rows in place), so a later phase
// writes over an earlier one's tensors. A tensor read after its
// phase, by a later one or, in a prefill group, by its chunk's expert passes
// once the other chunks' mixers ran, must not be overlaid: it is Carried, a
// group tensor (targetGroupTensor). Each tensor names its phase, a MoE scratch
// field by name, and a tensor that names none does not compile. The lists of a
// decode step's splits, written before its first layer, are Carried too.
enum class TargetPhase : uint8_t { Carried, Gdn, Attention, DenseFfn, MoeFfn, Count };

[[nodiscard]] constexpr TargetPhase targetTensorPhase(TargetTensor tensor) {
  if (targetGroupTensor(tensor)) return TargetPhase::Carried;
  switch (tensor) {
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
  // Carried above, or a MoE scratch field of the expert passes below.
  case TargetTensor::Hidden0:
  case TargetTensor::Hidden1:
  case TargetTensor::Normalized:
  case TargetTensor::GdnOutput:
  case TargetTensor::AttentionOutput:
  case TargetTensor::RopeCos:
  case TargetTensor::RopeSin:
  case TargetTensor::MoeScratch:
  case TargetTensor::MoeScratchLast:
  case TargetTensor::Count:
    break;
  }
  for (const auto pass : {&ops::MoeScratch::groupedInput, &ops::MoeScratch::expertIntermediate,
                          &ops::MoeScratch::expertOutput, &ops::MoeScratch::inputCodes,
                          &ops::MoeScratch::inputScales, &ops::MoeScratch::intermediateCodes,
                          &ops::MoeScratch::intermediateScales})
    for (size_t field = 0; field < ops::kMoeScratchFields.size(); ++field)
      if (ops::kMoeScratchFields[field].buffer == pass && tensor == moeScratchTensor<TargetTensor>(field))
        return TargetPhase::MoeFfn;
  throw std::logic_error("a target tensor names no layer phase");
}
// Each tensor's phase as a constant: a tensor that names none throws, which
// does not compile.
static_assert([] {
  for (uint32_t index = 0; index < targetTensorCount; ++index)
    (void)targetTensorPhase(static_cast<TargetTensor>(index));
  return true;
}(), "every target tensor names its layer phase");

// The bytes of each target tensor of commands of `shape`, a group tensor's
// holding every chunk's rows, each chunk's aligned.
[[nodiscard]] std::array<uint64_t, targetTensorCount> targetTensorBytes(const QwenTargetGeometry &target,
                                                                       const TargetRows &shape);

// The placed offsets and sizes of a TargetArena's tensors and its total bytes.
struct TargetArenaLayout final {
  std::array<uint64_t, targetTensorCount> sizes{};
  std::array<uint64_t, targetTensorCount> offsets{};
  uint64_t carriedBytes = 0;
  uint64_t bytes = 0;
};

// Places carried tensors one after another and overlays each transient phase
// from the same aligned offset past them.
[[nodiscard]] inline TargetArenaLayout targetArenaLayout(const QwenTargetGeometry &target, const TargetRows &shape) {
  TargetArenaLayout layout;
  layout.sizes = targetTensorBytes(target, shape);
  uint64_t carried = 0;
  for (uint32_t index = 0; index < targetTensorCount; ++index) {
    const auto tensor = static_cast<TargetTensor>(index);
    if (targetTensorPhase(tensor) != TargetPhase::Carried) continue;
    // Qwen4ExpTarget initializes the streams from Hidden0 before any mix
    // (addPrefillBegin). Its mixers and experts then use Normalized
    // (addPrefillLayer, addPrefillExperts), and only the final mix writes
    // Hidden1 (addPrefillEnd). A group can share those bf16 rows within each
    // chunk, by that order, which addPrefillBegin and addPrefillEnd note.
    if (shape.chunks > 1 && target.hyperConnected() &&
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
    layout.offsets[index] = cursor;
    cursor = checkedAdd(cursor, alignUp(layout.sizes[index]), "target arena");
    total = std::max(total, cursor);
  }
  layout.bytes = total;
  return layout;
}

// The target step tensors of a command (TargetRows), views of an arena's
// allocation from `offset` on: a prompt's (the prefill arena's) or a decode
// step's (the decode arena's, which runs between a prompt's passes). Row
// tensors hold their rows in order, a decode step's lanes' packed as its
// layout places them (DecodeArena::rows), and a group tensor chunk c's rows
// from c times a chunk's bytes on.
class TargetArena final {
public:
  [[nodiscard]] static uint64_t bytes(const QwenTargetGeometry &target, const TargetRows &shape) {
    return targetArenaLayout(target, shape).bytes;
  }

  TargetArena(metal::MetalBackend &backend, const metal::MetalBuffer &base, uint64_t offset,
              const QwenTargetGeometry &target, const TargetRows &shape)
      : shape_(shape) {
    const TargetArenaLayout layout = targetArenaLayout(target, shape);
    for (uint32_t index = 0; index < layout.sizes.size(); ++index) {
      if (!layout.sizes[index]) continue;
      const uint64_t at = checkedAdd(offset, layout.offsets[index], "target arena");
      tensors_[index] = backend.view(base, at, layout.sizes[index]);
      if (shape.chunks > 1 && targetGroupTensor(static_cast<TargetTensor>(index)))
        chunkViews_[index] = groupViews(backend, base, at, layout.sizes[index], shape.chunks);
    }
  }

  // Chunk `chunk`'s view of a group's tensor (targetGroupTensor), or the
  // tensor of an arena of one chunk.
  [[nodiscard]] metal::MetalBuffer get(TargetTensor tensor, uint32_t chunk) const {
    const uint32_t index = static_cast<uint32_t>(tensor);
    if (chunk >= shape_.chunks) throw std::out_of_range("target arena chunk");
    return chunkViews_[index].empty() ? tensors_[index] : chunkViews_[index][chunk];
  }
  // A tensor no chunk holds its own of: a group's is bound by its chunk.
  [[nodiscard]] metal::MetalBuffer get(TargetTensor tensor) const {
    const uint32_t index = static_cast<uint32_t>(tensor);
    if (!chunkViews_[index].empty()) throw std::logic_error("a prefill group's tensor is bound by its chunk");
    return tensors_[index];
  }
  [[nodiscard]] ops::MoeScratch moeScratch(uint32_t chunk) const {
    ops::MoeScratch scratch;
    for (size_t field = 0; field < ops::kMoeScratchFields.size(); ++field)
      scratch.*ops::kMoeScratchFields[field].buffer = get(moeScratchTensor<TargetTensor>(field), chunk);
    return scratch;
  }
  [[nodiscard]] const TargetRows &shape() const noexcept { return shape_; }

  // The views of a group tensor of `bytes` from `offset` of `base`, of
  // `chunks` equal parts: chunk c's from part c to the tensor's end.
  [[nodiscard]] static std::vector<metal::MetalBuffer> groupViews(metal::MetalBackend &backend,
                                                                  const metal::MetalBuffer &base, uint64_t offset,
                                                                  uint64_t bytes, uint32_t chunks) {
    std::vector<metal::MetalBuffer> views;
    const uint64_t part = bytes / chunks;
    for (uint32_t chunk = 0; chunk < chunks; ++chunk)
      views.push_back(backend.view(base, offset + chunk * part, bytes - chunk * part));
    return views;
  }

private:
  TargetRows shape_;
  std::array<metal::MetalBuffer, targetTensorCount> tensors_{};
  std::array<std::vector<metal::MetalBuffer>, targetTensorCount> chunkViews_{};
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
  // The int8 prefill tile's codes and scales (ops::LinearScratch::input, sums).
  LinearTable,
  LinearSums,
  // The rotated input of a rotated projection (ops::LinearScratch::rotated).
  LinearRotated,
  // The rows of a projection's LoRA update (ops::LinearScratch).
  LinearLoraDown,
  LinearLoraRows,
  // A prefill group's scratch GDN cell, which carries the state from a chunk
  // to the next when the lane's cells cannot (Runtime's prefill groups): one
  // layer's convolution and recurrent state, and the auxiliary
  // (PrefillArena::groupCell).
  GroupCell,
  // Each sequence's rows of the chunk (SplashLaneRows), which the host
  // writes and the attention layers read (ops::AttentionRows).
  LaneLayout,
  Count,
};

constexpr uint32_t prefillTensorCount =
    static_cast<uint32_t>(PrefillTensor::Count);

// Whether a prefill tensor's rows outlive a layer of a prefill group, which
// then holds every chunk's: the rows the layers carry (tokens and positions),
// and those the draft's context reads once every layer ran (the captured
// target rows, their draft positions and RoPE). The target's step tensors
// are its TargetArena's (targetGroupTensor); a tensor a family does not use
// holds no rows; a target's own scratch is its own (QwenTarget).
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

// Whether a prefill tensor is one of the draft's context tables, which lie
// over the target's transient layer workspace past its carried tensors
// (TargetArenaLayout): a restored lane's draft rebuild fills and reads them
// before a pass's first target layer, and the draft's context prefill after
// its last, so no target layer's transient tensor is live with them. The
// carried tensors, the final hidden rows a prompt's completion reads among
// them, precede the tables, and every other prefill tensor follows the
// workspace: each is live while a target layer runs, beside the tables, or
// from one prompt to the next.
[[nodiscard]] constexpr bool prefillContextTensor(PrefillTensor tensor) noexcept {
  return tensor == PrefillTensor::ContextProjected || tensor == PrefillTensor::ContextHidden ||
         tensor == PrefillTensor::ContextKv;
}

// The target step tensors' shape of a runtime's prompt commands: its
// prefill group's chunks of kPrefillRows rows.
[[nodiscard]] TargetRows prefillTargetRows(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators);
// Sizes depend on the geometry and the device's operator plans: the
// prefill-only tensors', which prefillArenaLayout places.
[[nodiscard]] std::array<uint64_t, prefillTensorCount>
prefillTensorBytes(const RuntimeGeometry &geometry,
                   const ops::ExecutionPlans &operators);
// A prefill arena's tensors: the target step tensors (prefillTargetRows) from
// its start, the draft's context tables (prefillContextTensor) from the end
// of the target's carried tensors, and the other prefill-only tensors one
// after another past both. The tables' sharing the target's transient
// workspace takes 48 MiB off Qwen3.8-27B's arena and 24 MiB off
// Qwen3.6-35B-A3B's.
struct PrefillArenaLayout final {
  TargetArenaLayout target;
  std::array<uint64_t, prefillTensorCount> sizes{};
  std::array<uint64_t, prefillTensorCount> offsets{};
  uint64_t bytes = 0;
};
[[nodiscard]] PrefillArenaLayout prefillArenaLayout(const RuntimeGeometry &geometry,
                                                    const ops::ExecutionPlans &operators);
// The arena's and the target's own prefill scratch (qwenTargetScratchBytes).
[[nodiscard]] uint64_t plannedPrefillBytes(const RuntimeGeometry &geometry,
                                           const ops::ExecutionPlans &operators);

// The target step tensors (target(), prefillTargetRows) and the prompt's
// own, where prefillArenaLayout places them. A group's tensors
// (prefillGroupTensor) hold chunk c's rows from c times a chunk's (aligned)
// bytes on, which get(tensor, c) views.
class PrefillArena final {
public:
  PrefillArena(metal::MetalBackend &backend, const RuntimeGeometry &geometry,
                const ops::ExecutionPlans &operators)
      : layout_(prefillArenaLayout(geometry, operators)), chunks_(geometry.prefillChunks),
        base_(backend.allocateBuffer(layout_.bytes, metal::BufferStorage::Shared, "qwen-shared-prefill")),
        target_(backend, base_, 0, geometry.target, prefillTargetRows(geometry, operators)) {
    for (uint32_t index = 0; index < prefillTensorCount; ++index) {
      const uint64_t offset = layout_.offsets[index], size = layout_.sizes[index];
      if (size) {
        tensors_[index] = backend.view(base_, offset, size);
        if (chunks_ > 1 && prefillGroupTensor(static_cast<PrefillTensor>(index)))
          chunkViews_[index] = TargetArena::groupViews(backend, base_, offset, size, chunks_);
      }
    }
    if (chunks_ > 1) groupCell_ = groupCellBuffers(backend, get(PrefillTensor::GroupCell), geometry.target.stateLayout);
    writeConstants(geometry);
  }

  // The arena's whole buffer, which the runtime's step scratch gives back
  // and takes again (StepScratch).
  [[nodiscard]] metal::MetalBuffer buffer() const noexcept { return base_; }
  // What a prompt's steps find in the arena before any writes there, from
  // the geometry it was built for: at construction, and again once its memory
  // came back (StepScratch).
  void writeConstants(const RuntimeGeometry &geometry) const {
    // A target without RoPE has no table of its pairs; its draft's rotates.
    auto *target = static_cast<float *>(
        get(PrefillTensor::TargetInverseFrequencies).contents());
    auto *draft = static_cast<float *>(
        get(PrefillTensor::DraftInverseFrequencies).contents());
    // A model without a draft has no draft frequencies.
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

  // Chunk `chunk`'s view of a group's tensor (prefillGroupTensor), or the
  // tensor of an arena of one chunk.
  [[nodiscard]] metal::MetalBuffer get(PrefillTensor tensor, uint32_t chunk) const {
    const uint32_t index = static_cast<uint32_t>(tensor);
    if (chunk >= chunks_) throw std::out_of_range("prefill arena chunk");
    return chunkViews_[index].empty() ? tensors_[index] : chunkViews_[index][chunk];
  }
  // A tensor no chunk holds its own of: a group's is bound by its chunk.
  [[nodiscard]] metal::MetalBuffer get(PrefillTensor tensor) const {
    const uint32_t index = static_cast<uint32_t>(tensor);
    if (!chunkViews_[index].empty()) throw std::logic_error("a prefill group's tensor is bound by its chunk");
    return tensors_[index];
  }
  // Only the target's transient layer workspace can be loaned to decode. The
  // carried tensors precede it and the persistent RoPE tables and linear
  // counters follow it. A prompt's target layers and the draft's context
  // tables (prefillContextTensor) write it, so a prompt drops any loan
  // (Runtime::prefillAsync). Both slots must fit without changing the arena.
  [[nodiscard]] metal::MetalBuffer borrowTarget(metal::MetalBackend &backend, uint64_t bytes, uint32_t slot) const {
    const TargetArenaLayout &target = layout_.target;
    if (!bytes || bytes > (target.bytes - target.carriedBytes) / 2 || slot > 1)
      return {};
    return backend.view(base_, target.carriedBytes + slot * bytes, bytes);
  }
  [[nodiscard]] uint32_t chunks() const noexcept { return chunks_; }
  // A group's scratch cell (PrefillTensor::GroupCell), whose views are empty
  // when cells have no bytes; null without groups. Its layers share one
  // layer's state, as a state passes from a chunk to the next within the
  // layer (QwenTarget::addPrefillLayers): a part writes it at a GDN layer and
  // the next chunk's part reads it there, before any part's next GDN layer
  // writes it again; the auxiliary state is its own.
  [[nodiscard]] const GdnParityBuffers *groupCell() const noexcept {
    return groupCell_ ? &*groupCell_ : nullptr;
  }
  [[nodiscard]] const TargetArena &target() const noexcept { return target_; }
  [[nodiscard]] uint64_t bytes() const noexcept { return layout_.bytes; }

private:
  PrefillArenaLayout layout_;
  uint32_t chunks_ = 1;
  metal::MetalBuffer base_;
  TargetArena target_;
  std::array<metal::MetalBuffer, prefillTensorCount> tensors_{};
  std::array<std::vector<metal::MetalBuffer>, prefillTensorCount> chunkViews_{};
  std::optional<GdnParityBuffers> groupCell_;
};

// A decode step's own tensors, beside the target step tensors of its lanes'
// rows (DecodeArena::target): the step's rows' (decodeRowTensor), and a
// lane's of each of the others.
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
  ArgmaxValues,
  ArgmaxIndices,
  TargetPartialMasses,
  TargetVocabularyRows,
  TargetVocabularyRanges,
  TargetVocabularyArrivals,
  SamplingUniforms,
  ConstraintMasks,
  OutputTokens,
  RetainedCount,
  // Each lane's accepted path, the mask of its retained rows of its verify
  // block (metal/abi/VerifyTree.h), which acceptance writes (metal/abi/
  // Sampling.h AcceptBatchParams) and the K/V path commit reads.
  RetainedRows,
  AcceptedCount,
  // Each lane's rows of a step (SplashLaneRows), which the step's selector
  // writes (ops::DraftSelector::addVerifyRows), or a first token's selection.
  LaneLayout,
  DraftInputTokens,
  // The draft attention's parameters with each lane's cache length
  // (DraftAttentionBatchParams), which the host writes for a cycle's draft
  // step (ops::DraftAttention::writeLengths) or a cycle's tail for the draft
  // step after it (addAhead); the first lane's share.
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
  // A step's rows' places in their lanes' trees, a row of
  // metal/abi/VerifyTree.h per row, as each step's selector lays them out
  // (ops::DraftSelector::addVerifyRows) or a first token after a prompt its
  // root (ops::Sampling::addInitial), with the row of its lane's tree each
  // verify row is.
  TreeRows,
  VerifySources,
  // Each lane's draft tree as the selector grew it, best first
  // (ops::DraftSelectorBuffers): its rows' tokens, tree rows and scores (each
  // row's draft probability and estimate), the children each row drew and
  // its next position's probabilities, its rows' caps, and its size.
  DraftTreeTokens,
  DraftTrees,
  DraftTreeScores,
  DraftTreeDraws,
  DraftTreeNext,
  DraftTreeCaps,
  DraftTreeSizes,
  // Each lane's host chain of its tree: its tokens and their estimates
  // (DraftTreeParams in metal/abi/Sampling.h), which the host writes.
  ChainTokens,
  ChainRates,
  // Each lane's thinking cutoff end tokens (ops::SamplingBuffers::
  // cutoffTokens), which the host writes as it encodes a selection.
  CutoffTokens,
  // Indexed by state lane: the lane's page tables, one of
  // kMaximumPageTableEntries entries per page of a block
  // (kv::Layout::blockPages), one after another.
  PageTable,
  // Indexed by state lane, like PageTable, for a layout with a block index:
  // the entries of the pages' index (kv::PageStorage::writeIndexEntries),
  // which a block-sparse attention selects through (ops::BlockIndex).
  IndexTable,
  // For a target whose K/V spills: where each entry of a verify's block
  // lists reads its block (ops::AttentionBlocks::locations), laid out as the
  // lists are, a list's stride apart from the batch's first row: a step's
  // lists are its lanes' 8-row tiles' in lane order (a lane of more than 8
  // rows has two), list i at i strides, and a lane's row of the tensor holds
  // two (SparseKvShape::verifyRows).
  Locations,
  // Indexed by state lane, like PageTable: a penalized request's penalty
  // words (ops::Sampling::rebuildPenaltyWords).
  PenaltyState,
  Count,
};

constexpr uint32_t decodeTensorCount =
    static_cast<uint32_t>(DecodeTensor::Count);

// Whether a decode tensor holds a row of each of a step's packed rows, which
// lie in lane order, each lane's from its first row (DecodeTensor::
// LaneLayout): the target's inputs and outputs, its selection's workspace
// (indexed by logits row, ops::Sampling::workspace) and the draft's context
// projections. Each holds the storage rows of a step's most rows
// (stepStorageRows), in shares of kDecodeRows, so a step finds all of its
// rows in them. The others are a lane's own, the draft's block of kDraftRows
// among them, indexed by batch lane, or by state lane where they say so.
[[nodiscard]] constexpr bool decodeRowTensor(DecodeTensor tensor) noexcept {
  switch (tensor) {
  case DecodeTensor::InputTokens:
  case DecodeTensor::ContextProjected:
  case DecodeTensor::ContextHidden:
  case DecodeTensor::ContextKv:
  case DecodeTensor::CapturedTargetHidden:
  case DecodeTensor::FinalHidden:
  case DecodeTensor::Logits:
  case DecodeTensor::ArgmaxValues:
  case DecodeTensor::ArgmaxIndices:
  case DecodeTensor::TargetPartialMasses:
  case DecodeTensor::TargetVocabularyRows:
  case DecodeTensor::TargetVocabularyRanges:
  case DecodeTensor::TargetVocabularyArrivals:
  case DecodeTensor::OutputTokens:
  case DecodeTensor::TreeRows:
    return true;
  default:
    return false;
  }
}
// Whether a decode tensor holds the draft's rows its own projections run
// over, a draft's block a lane (kDraftRows), which a draft step binds in the
// lanes its plans store (draftStepLanes).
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
// The lanes decode tensor `tensor` holds in an arena of `lanes` lanes whose
// draft row tensors hold `draftLanes` (draftArenaLanes): a draft row
// tensor's those, any other's the arena's.
[[nodiscard]] constexpr uint32_t decodeTensorArenaLanes(DecodeTensor tensor, uint32_t lanes,
                                                        uint32_t draftLanes) noexcept {
  return draftRowTensor(tensor) ? draftLanes : lanes;
}
// The shares a decode tensor's slice of `lanes` lanes holds: a row tensor's
// the storage rows of a step of that many lanes (stepStorageRows), in shares
// of kDecodeRows rows that no lane owns, and any other's a share a lane, the
// lane's own.
[[nodiscard]] constexpr uint32_t decodeTensorShares(DecodeTensor tensor, uint32_t lanes) noexcept {
  return decodeRowTensor(tensor) ? stepStorageRows(ExecutionLimits::stepRows(lanes)) / kDecodeRows : lanes;
}
// The lanes of the draft's row tensors a draft step of `lanes` lanes binds:
// its rows, a draft's block a lane, as its own projections and the target's
// vocabulary head store them, in whole tiles (ops::Linear::storageRows, and
// over the head's passes ops::Linear::headStorageRows): on some plans one
// lane's 8 rows take a 16-row tile, three lanes' 24 a 32-row one and five to
// seven lanes' a 64-row one, two, four and eight lanes.
// Padding rows read stale activations and write results no row reads.
[[nodiscard]] uint32_t draftStepLanes(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators,
                                      uint32_t lanes);
// The lanes the draft's row tensors of a runtime of `geometry` hold: the
// most a draft step of up to its lanes binds (draftStepLanes), its lanes at
// least. Every other decode tensor holds its lanes.
[[nodiscard]] uint32_t draftArenaLanes(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators);
// The target step tensors' shape of a runtime's decode steps: every lane's
// rows, one chunk.
[[nodiscard]] TargetRows decodeTargetRows(const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators);

[[nodiscard]] std::array<uint64_t, decodeTensorCount>
decodeTensorBytes(const RuntimeGeometry &geometry,
                  const ops::ExecutionPlans &operators);
// A decode tensor is one allocation of every lane's. A row tensor's prefix
// of n lanes holds ExecutionLimits::stepRows(n) rows, the most of a step of
// n lanes. Lanes are never separated by arena-alignment holes; only whole
// tensor boundaries are aligned. The target step tensors (decodeTargetRows)
// precede them, at the base's start as a prefill arena's: after the lanes'
// tensors (297 MiB of the 27B's), the 27B's B1 step's 64 down projections
// took 2-6% longer on a 20-core M5 Pro, 20 to 53 of them up to 14% slower,
// other layers each run (decode-profile).
[[nodiscard]] uint64_t decodeArenaBaseBytes(const RuntimeGeometry &geometry,
                                            const ops::ExecutionPlans &operators);
// The arena's base and its gate and linear scratch buffers, each in whole
// host pages.
[[nodiscard]] uint64_t decodeArenaBytes(const RuntimeGeometry &geometry,
                                        const ops::ExecutionPlans &operators);
// The arena's and the target's own decode scratch (qwenTargetScratchBytes).
[[nodiscard]] uint64_t plannedDecodeBytes(const RuntimeGeometry &geometry,
                                          const ops::ExecutionPlans &operators);
// The bytes the arena's PageTable tensor takes with `pages` tables a lane
// (DecodeTensor::PageTable: one a page of a block), in whole host pages.
[[nodiscard]] uint64_t decodePageTableBytes(const RuntimeGeometry &geometry, uint32_t pages);

class DecodeArena final {
public:
  DecodeArena(metal::MetalBackend &backend, RuntimeGeometry geometry,
               const ops::ExecutionPlans &operators)
      : backend_(backend), geometry_(std::move(geometry)),
        base_(backend_.allocateBuffer(decodeArenaBaseBytes(geometry_, operators), metal::BufferStorage::Shared,
                                      "qwen-shared-decode")),
        target_(backend_, base_, 0, geometry_.target, decodeTargetRows(geometry_, operators)),
        draftLanes_(draftArenaLanes(geometry_, operators)), buffers_{base_} {
    auto sizes = decodeTensorBytes(geometry_, operators);
    uint64_t cursor = TargetArena::bytes(geometry_.target, target_.shape());
    for (uint32_t index = 0; index < sizes.size(); ++index) {
      const auto tensor = static_cast<DecodeTensor>(index);
      const uint64_t stride = sizes[index];
      const uint32_t shares = decodeTensorShares(tensor, lanes(tensor));
      offsets_[index] = cursor;
      sizes_[index] = stride;
      // An unused tensor's views are empty.
      const auto view = [&](uint64_t offset, uint64_t bytes) {
        return stride ? backend_.view(base_, offset, bytes) : metal::MetalBuffer{};
      };
      // A lane's own share of a tensor that is not a row tensor (get); a row
      // tensor's rows are a step's (rows).
      if (!decodeRowTensor(tensor))
        for (uint32_t lane = 0; lane < shares; ++lane)
          laneViews_[index].push_back(view(cursor + uint64_t{lane} * stride, stride));
      for (uint32_t width = 1; width <= lanes(tensor); ++width)
        slices_[index].push_back(view(cursor, uint64_t{decodeTensorShares(tensor, width)} * stride));
      cursor += alignUp(checkedMultiply(stride, shares, "decode tensor"));
    }
    if (cursor != decodeArenaBaseBytes(geometry_, operators))
      throw std::logic_error("decode arena mismatch");
    // Each scratch buffer takes whole host pages (decodeArenaBytes) and joins
    // the arena's buffers.
    const auto allocate = [&](uint64_t bytes, metal::BufferStorage storage, const char *label) {
      return bytes ? buffers_.emplace_back(backend_.allocateBuffer(alignUp(bytes), storage, label))
                   : metal::MetalBuffer{};
    };
    gateScratch_ = allocate(gateScratchBytes(geometry_, operators), metal::BufferStorage::Private,
                            "qwen-gate-scratch");
    // Each field exists only when some plan uses it (split-only plans have
    // partials and counters but no activation table).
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

  // The arena's whole buffers, which the runtime's step scratch gives back
  // and takes again (StepScratch): its base and every scratch buffer it
  // allocated.
  [[nodiscard]] const std::vector<metal::MetalBuffer> &buffers() const noexcept { return buffers_; }
  // What a decode step finds in the arena before any writes there: at
  // construction, and again once its memory came back (StepScratch).
  void writeConstants() const {
    // Sampled rows' draws return their arrival counts to zero; they start
    // there.
    const metal::MetalBuffer arrivals =
        all(DecodeTensor::TargetVocabularyArrivals);
    std::memset(arrivals.contents(), 0, arrivals.sizeBytes());
    // Split projections return their counters to zero; they start there.
    if (linearScratch_.counters)
      std::memset(linearScratch_.counters.contents(), 0, linearScratch_.counters.sizeBytes());
  }

  // The lanes the arena holds (QwenTargetGeometry::lanes).
  [[nodiscard]] uint32_t lanes() const noexcept { return geometry_.target.lanes; }
  // The lanes `tensor` holds, its slices' most (decodeTensorArenaLanes).
  [[nodiscard]] uint32_t lanes(DecodeTensor tensor) const noexcept {
    return decodeTensorArenaLanes(tensor, lanes(), draftLanes_);
  }

  // Lane `lane`'s own share of `tensor`, which is no row tensor
  // (decodeRowTensor: a step's rows, which rows() gives).
  [[nodiscard]] metal::MetalBuffer get(uint32_t lane, DecodeTensor tensor) const {
    if (decodeRowTensor(tensor))
      throw std::invalid_argument("a decode row tensor holds no lane's own share");
    const std::vector<metal::MetalBuffer> &views = laneViews_[static_cast<uint32_t>(tensor)];
    if (lane >= views.size())
      throw std::out_of_range("invalid decode lane");
    return views[lane];
  }

  // The first `lanes` lanes of `tensor`, a view built with the arena: a
  // decode step binds dozens of these, so none allocates.
  [[nodiscard]] const metal::MetalBuffer &batchSlice(DecodeTensor tensor, uint32_t lanes) const {
    const std::vector<metal::MetalBuffer> &slices = slices_[static_cast<uint32_t>(tensor)];
    if (!lanes || lanes > slices.size())
      throw std::out_of_range("invalid decode batch width");
    // Model-specific scratch is represented by an empty buffer.  The
    // selected target graph consumes either dense-FFN or MoE tensors, never
    // both, so no dummy allocation is needed for the inactive operator.
    return slices[lanes - 1];
  }
  // A tensor's slice of every lane it holds.
  [[nodiscard]] metal::MetalBuffer all(DecodeTensor tensor) const { return batchSlice(tensor, lanes(tensor)); }
  // The buffers a sampling pass of `lanes` lanes binds (ops::Sampling).
  [[nodiscard]] ops::SamplingBuffers samplingBuffers(uint32_t lanes) const {
    auto d = [&](DecodeTensor tensor) { return batchSlice(tensor, lanes); };
    return {d(DecodeTensor::Logits),
            d(DecodeTensor::TargetPartialMasses),
            d(DecodeTensor::TargetVocabularyRows),
            d(DecodeTensor::SamplingUniforms),
            d(DecodeTensor::ConstraintMasks),
            d(DecodeTensor::OutputTokens),
            d(DecodeTensor::ArgmaxValues),
            d(DecodeTensor::ArgmaxIndices),
            d(DecodeTensor::InputTokens),
            d(DecodeTensor::TreeRows),
            d(DecodeTensor::TargetVocabularyRanges),
            d(DecodeTensor::TargetVocabularyArrivals),
            d(DecodeTensor::LaneLayout),
            d(DecodeTensor::VerifySources),
            d(DecodeTensor::Candidates),
            d(DecodeTensor::DraftTreeDraws),
            d(DecodeTensor::DraftTreeNext),
            d(DecodeTensor::CutoffTokens)};
  }

  // The target step tensors of the lanes' rows.
  [[nodiscard]] const TargetArena &target() const noexcept { return target_; }
  // Rows `rows` of a step's packed rows of a row tensor, the step's own
  // (decodeRowTensor) or its target's: a lane's, as the step's layout places
  // them, or the step's, from row 0; none of a tensor the target does not
  // use.
  [[nodiscard]] metal::MetalBuffer rows(DecodeTensor tensor, ops::LaneRows rows) const {
    if (!decodeRowTensor(tensor))
      throw std::invalid_argument("a lane's own decode tensor holds no step rows");
    const uint32_t index = static_cast<uint32_t>(tensor);
    // A lane's share holds a verify block's rows (decodeTensorBytes).
    return stepRows(base_, offsets_[index], sizes_[index] / kDecodeRows, rows);
  }
  [[nodiscard]] metal::MetalBuffer rows(TargetTensor tensor, ops::LaneRows rows) const {
    const metal::MetalBuffer whole = target_.get(tensor);
    return stepRows(whole, 0, whole ? whole.sizeBytes() / target_.shape().rows : 0, rows);
  }
  // The rows of a target row tensor that a step of `lanes` lanes may hold,
  // kDecodeRows a lane, at most a step's (ExecutionLimits::stepRows).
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
    // One private gate buffer is reused serially by the target dense FFN (when
    // present), over a step's rows, and the always-dense DFlash draft, over
    // its block's, when the model has one. Sparse target FFNs use their own
    // route-major arena tensors, but must not remove the draft's scratch.
    const uint64_t draft = geometry.draft.dflash()
                               ? operators.draftLinear().gateUpWorkspace(
                                     {geometry.draft.intermediateSize, geometry.draft.hiddenSize},
                                     geometry.target.lanes * kDraftRows)
                               : 0;
    uint64_t target = 0;
    for (const auto &p : geometry.target.gateUpProjections)
      target = std::max(target, operators.decodeLinear().gateUpWorkspace(p, geometry.target.stepRows()));
    return std::max(target, draft);
  }

  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }

private:
  // Rows `rows` of a step's most rows of `row` bytes each from
  // `offset` of `buffer`, none of no bytes.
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
  // The lanes the draft's row tensors hold (draftArenaLanes).
  uint32_t draftLanes_ = 0;
  // laneViews_[tensor][lane]: get's views, none of a row tensor;
  // slices_[tensor][lanes - 1]: batchSlice's views.
  std::array<std::vector<metal::MetalBuffer>, decodeTensorCount> laneViews_{};
  std::array<std::vector<metal::MetalBuffer>, decodeTensorCount> slices_{};
  std::array<uint64_t, decodeTensorCount> offsets_{};
  std::array<uint64_t, decodeTensorCount> sizes_{};
  std::vector<metal::MetalBuffer> buffers_;
  metal::MetalBuffer gateScratch_;
  ops::LinearScratch linearScratch_;
  uint64_t bytes_ = 0;
};

} // namespace splash::model

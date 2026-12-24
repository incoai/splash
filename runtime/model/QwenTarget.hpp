#pragma once

#include "Model.hpp"
#include "QwenHybridLayout.hpp"
#include "RopeScaling.hpp"
#include "SpilledKvReads.hpp"
#include "StateLayout.hpp"
#include "WeightStore.hpp"
#include "ops/GDN.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/LaneRows.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"
#include "ops/PagedAttention.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace splash::ops {
class AneAttention;
class AneFfn;
class CpuPrefill;
class OrganSet;
} // namespace splash::ops

namespace splash::kv {
class PageStorage;
} // namespace splash::kv

namespace splash::model {

// Every Qwen family binds these mixer tensors per layer, a GDN or an
// attention; their FFNs differ.
struct QwenGdnWeights final {
  ops::Projection inputProjection;
  metal::MetalBuffer convolutionWeights;
  metal::MetalBuffer decay;
  metal::MetalBuffer timeBias;
  ops::NormWeights mixerNorm;
  ops::Projection outputProjection;
  // The value-head order of outputProjection's input columns, in which the
  // GDN writes its output.
  ops::GdnHeadOrder outputHeadOrder = ops::GdnHeadOrder::Grouped;
};

struct QwenAttentionWeights final {
  ops::Projection inputProjection;
  ops::NormWeights queryNorm;
  ops::NormWeights keyNorm;
  ops::Projection outputProjection;
  // The layer's learned sinks, an F32 per query head, of a geometry whose
  // attention adds them (ops::AttentionPlan::sinks); none otherwise.
  metal::MetalBuffer sinks{};
};

using QwenMixerWeights = std::variant<QwenGdnWeights, QwenAttentionWeights>;

class ExpertStore;
class SparseRowStore;

// A Qwen target's weights outside its layers and the record of every file
// its weights were read from. A MoE target whose routed experts stream reads
// them through `experts` (model/ExpertStore.hpp), and a target whose table
// streams from its file reads its rows through `streamedTable`
// (model/SparseRowStore.hpp).
struct QwenTargetWeightsBase {
  ops::Projection logitsProjection;
  // Under an output keep-list, whose tokens' rows alone logitsProjection
  // holds, the row of each vocabulary token (U32), ~0 for a token it holds
  // no row of; none without one. And the token of each of its rows, but for
  // the padding that repeats its last (a DFlash2 draft's selector's columns).
  metal::MetalBuffer headTokenRows;
  ops::DraftColumnTokens headColumnTokens;
  ops::EmbeddingWeights tokenEmbedding;
  std::vector<WeightFileRecord> files;
  uint64_t actualAllocatedBytes = 0;
  std::string manifestFingerprintSha256;
  std::shared_ptr<ExpertStore> experts;
  std::shared_ptr<SparseRowStore> streamedTable;
};

// The weights of a Qwen target of Layout, whose layers the family keeps in
// Layer, and the norm the head reads its last layer's output through.
template <class Layout, class Layer> struct QwenTargetWeights final : QwenTargetWeightsBase {
  Layout layout;
  std::vector<Layer> layers;
  ops::NormWeights finalNorm;
};

// The rows every tensor a decode step's plans store rows in holds, for steps
// of up to `rows` rows (ExecutionLimits::stepRows): the most the decode tiles
// store such a step in (ops::stagedStorageRows, ops::matrixStorageRows), its
// rows on the staged tile and its row groups, past 32 rows the int8 tiles'
// groups of 32 (96 rows at five lanes, 128 at seven), and the matrix tile's
// 16-row fragments; past its one row group the prefill tile's whole 32
// (ops::prefillStorageRows), which hold all of those but the staged tile's
// groups: the decode arena's row and target step tensors, and a target's own
// step scratch (Qwen4Steps).
[[nodiscard]] constexpr uint32_t stepStorageRows(uint32_t rows) noexcept {
  if (rows > ops::kMaximumStagedRows) return ops::prefillStorageRows(rows);
  return std::max({ops::stagedStorageRows(rows, false), ops::stagedStorageRows(rows, false, true),
                   rows > ops::kMatrixGroupRows ? ops::prefillStorageRows(rows) : ops::matrixStorageRows(rows)});
}
static_assert(stepStorageRows(ExecutionLimits::stepRows(ExecutionLimits::maximumBatchWidth)) <=
                  ExecutionLimits::prefillTokenBudget,
              "a decode step of the most lanes stores no more rows than a prompt chunk");

// Runtime-visible tensor geometry shared by the supported Qwen hybrid
// targets: the target's dimensions, the layers the draft reads and what its
// loaded weights add. It describes semantics only; operators remain
// responsible for choosing device-specific Metal pipelines and compute tiles.
struct QwenTargetGeometry final : QwenTargetDimensions {
  QwenTargetGeometry() = default;
  // A target of `dimensions` whose DFlash2 draft reads the rows of
  // `captureLayers` (DFlashDraftLayout::targetLayerIds), as the dimensions'
  // draftReadsLayerInputs names them; more than the geometry holds leave it
  // invalid.
  QwenTargetGeometry(const QwenTargetDimensions &dimensions, std::span<const uint32_t> captureLayers)
      : QwenTargetDimensions(dimensions), captureLayerCount(static_cast<uint32_t>(captureLayers.size())) {
    if (captureLayerCount <= captureLayerValues.size())
      std::ranges::copy(captureLayers, captureLayerValues.begin());
  }

  // The lanes the runtime runs, its concurrency limit, which its arenas
  // and a target's own scratch hold, as its start chose them
  // (RuntimeResourcesConfig::lanes).
  uint32_t lanes = ExecutionLimits::defaultLanes;
  // Whether a lane's history may pass the QSA selection's sharding threshold
  // in the context the runtime serves, where a decode step's scratch holds
  // the sharded passes': its start's plan decides it from that context
  // (ModelMemoryPlan::holdShardedSelection), and a runtime that cannot reach
  // it reserves none and selects in one pass.
  bool shardedSelection = true;
  // The most rows of its decode steps (ExecutionLimits::stepRows), and the
  // rows every tensor their plans store rows in holds (model::stepStorageRows).
  [[nodiscard]] constexpr uint32_t stepRows() const noexcept { return ExecutionLimits::stepRows(lanes); }
  [[nodiscard]] constexpr uint32_t stepStorageRows() const noexcept { return model::stepStorageRows(stepRows()); }
  // The format of the sparse MoE blocks' routers, which their plans follow
  // (ops::moeRouterFormat).
  uint32_t moeRouterFormat = ops::QuantizedSegment::kFloat32;
  // Whether the blocks' experts take the int8 prefill passes: their routing
  // and formats (ops::moeInt8Experts), and resident (RuntimeGeometry::from).
  bool moeInt8Experts = false;
  // Whether the blocks' experts decode by grid lookups
  // (ops::moeGridLookupExperts).
  bool moeGridLookupExperts = false;
  bool moeTrellisExperts = false;
  // Whether a runtime LoRA adapter updates a block's shared expert, which the
  // target then runs as a dense FFN beside the MoE passes on scratch rows of
  // its own (Qwen4ExpTarget::addPrefillExperts, model/LoraAdapter.hpp).
  bool sharedExpertLora = false;
  // The blocks' shape as their plans take it.
  [[nodiscard]] ops::MoeShape moeShape() const noexcept {
    ops::MoeShape shape = moeBlockShape();
    shape.int8Experts = moeInt8Experts;
    shape.gridLookupExperts = moeGridLookupExperts;
    shape.trellisExperts = moeTrellisExperts;
    return shape;
  }
  // The target layer ids whose rows the DFlash2 draft reads, ascending.
  std::array<uint32_t, ExecutionLimits::maximumDraftTargetLayers> captureLayerValues{};
  uint32_t captureLayerCount = 0;
  // The target's KV layout in the format the runtime stores KV in, and its
  // GDN state layout.
  kv::Layout kvLayout{};
  GdnStateLayout stateLayout{};
  // The scaling of the attention layers' RoPE the model is served with
  // (ModelDescriptor::ropeScaling).
  RopeScaling ropeScaling{};
  // Distinct operator requirements, collected from the loaded weights
  // (qwenTargetGeometry): include adds a projection the weights dispatch,
  // finish the formats of their MoE blocks' expert weights and the head's
  // logits projection, which decode alone runs.
  std::vector<ops::ProjectionShape> prefillProjections;
  std::vector<ops::ProjectionShape> decodeProjections;
  std::vector<ops::ProjectionShape> gateUpProjections;
  // The head's rows (finish): the vocabulary, or an output keep-list's.
  uint32_t headRows = 0;

  void include(const ops::Projection &projection) { decodeProjections.push_back(projection.shape()); }
  void finish(std::span<const ops::BlockMoeWeights *const> moeBlocks, const ops::Projection &logits);

  // The window the target serves with its RoPE scaling, which everything
  // sized by the context follows (ModelDescriptor::capabilities).
  [[nodiscard]] uint32_t contextTokens() const noexcept { return servedContextTokens(ropeScaling); }
  [[nodiscard]] constexpr uint32_t gdnKeyWidth() const noexcept {
    return gdnKeyHeads * gdnHeadDimension;
  }
  // A GDN row's keys and its queries (ops::GdnPrefillBuffers::keyRows).
  [[nodiscard]] constexpr uint32_t gdnKeyRowsWidth() const noexcept { return 2 * gdnKeyWidth(); }
  [[nodiscard]] constexpr uint32_t capturedHiddenSize() const noexcept {
    return hiddenSize * captureLayerCount;
  }
  // How attention layer `attention` (the a-th attention layer) attends: with
  // the RoPE of the target's pairs unless unrotatedLayers names it, and over
  // the window of kvLayout where that names it.
  [[nodiscard]] constexpr ops::AttentionVariant attentionVariant(uint32_t attention) const noexcept {
    return {.rotated = attention >= 64 || !(unrotatedLayers >> attention & 1),
            .windowTokens = kvLayout.windowed(attention) ? kvLayout.windowTokens : 0};
  }
  [[nodiscard]] constexpr std::span<const uint32_t>
  captureLayers() const noexcept {
    return {captureLayerValues.data(), captureLayerCount};
  }
  // The capture slot of target layer id `layer`, whose rows the draft reads.
  [[nodiscard]] constexpr std::optional<uint32_t> captureSlot(uint32_t layer) const noexcept {
    const auto layers = captureLayers();
    const auto found = std::find(layers.begin(), layers.end(), layer);
    if (found == layers.end()) return std::nullopt;
    return static_cast<uint32_t>(found - layers.begin());
  }
  // Whether a layer's mixer adds its output to the layer's input rows, which
  // its FFN then adds to; the mixers of a target whose residual is
  // hyper-connected streams write their output to a branch of the target's
  // own scratch instead (qwenTargetScratchBytes).
  [[nodiscard]] constexpr bool mixersAddToHidden() const noexcept { return !hyperConnections; }
  [[nodiscard]] constexpr ops::GdnShape gdnShape() const noexcept {
    return {gdnKeyHeads, gdnValueHeads, gdnHeadDimension,
            convolutionDimension, packedGdnWidth, gdnSigmoidGate};
  }
  // The layout itself was checked by requireQwenLayout when the target
  // loaded. The draft reads 1 to ExecutionLimits::maximumDraftTargetLayers
  // of its layers, ascending, or its head's rows past them where it reads
  // layer inputs (draftReadableLayers). A target without GDN layers has no
  // GDN shape.
  // The projection lists hold every projection the weights dispatch, which
  // each have sizes; a target with dense FFNs, a MoE target's leading layers
  // too, holds their gate and up projections.
  [[nodiscard]] bool valid() const noexcept {
    const auto sized = [](const std::vector<ops::ProjectionShape> &shapes) {
      return !shapes.empty() && std::all_of(shapes.begin(), shapes.end(), [](const auto &shape) {
        return shape.outputSize && shape.inputSize;
      });
    };
    const auto captured = [&] {
      if (!captureLayerCount || captureLayerCount > ExecutionLimits::maximumDraftTargetLayers) return false;
      const auto ids = captureLayers();
      return std::ranges::adjacent_find(ids, std::ranges::greater_equal{}) == ids.end() &&
             ids.back() < draftReadableLayers() && (!draftReadsNextMix || hyperConnected());
    };
    const bool dense = intermediateSize && sized(gateUpProjections);
    return captured() && stateLayout.layers + kvLayout.attentionLayers == layers &&
           (!stateLayout.layers || gdnShape().valid()) &&
           kvLayout.kvHeads == attentionKvHeads &&
           kvLayout.headDimension == attentionHeadDimension &&
           sized(prefillProjections) && sized(decodeProjections) &&
           ((ffnKind == QwenFfnKind::Dense && dense) ||
            (ffnKind == QwenFfnKind::SparseMoe && moeBlockShape().valid() && (!leadingDenseLayers || dense)));
  }
};

struct QwenTargetPrefillCapture final {
  uint32_t sourceStart = 0;
  uint32_t destinationStart = 0;
  uint32_t rows = 0;
};

// A state a prefill command captures at a row inside it (a state boundary):
// each GDN layer's convolution state, as a command ending at that row stores
// it, and the codes of its recurrent state (ops::StateCodec), in the views of
// a cached cell, and the target's auxiliary state
// (GdnStateLayout::auxiliaryBytes) in the cell's.
struct QwenTargetStateCapture final {
  uint32_t row = 0;
  std::span<const metal::MetalBuffer> convolution;
  std::span<const metal::MetalBuffer> recurrent;
  metal::MetalBuffer auxiliary;
};

// A request as a target step reads it beyond its rows: its tokens as far as
// the runtime has them, tokens[p] the token at position p (a prefill's, its
// prompt), and the RoPE position (t, h, w) of each of its positions. Only a
// target that makes inputs of its own of a step's tokens reads them
// (Qwen3.8-Flash-Next: its PLE n-grams and QSA blocks).
struct QwenTargetRequest final {
  std::span<const uint32_t> tokens;
  std::function<std::array<uint32_t, 3>(uint64_t)> rotary;
};

// A run of a prompt chunk's rows, from chunk row `begin`, whose embedding
// rows (QwenTargetPrefillBuffers::hidden[0]) hold an image's embeddings in
// place of its placeholder tokens' (Runtime.cpp addImageRows).
struct QwenTargetImageRows final {
  uint32_t begin = 0;
  uint32_t rows = 0;
};

// A lane's rows of a prefill chunk: `tokens`, of positions from
// chunk.committed_tokens on of `request`, rows rowBegin to rowBegin + rows of
// the chunk, the runs of its rows that hold image embeddings among them. A
// decode step's lane leaves them unset: the step's layout places its rows
// (ops::LayoutRows), and only a prompt's helpers read them.
struct QwenTargetPrefillSequence final {
  uint32_t lane = 0;
  uint32_t rowBegin = 0;
  uint32_t rows = 0;
  std::span<const uint32_t> tokens;
  QwenTargetRequest request;
  kv::ChunkedPrefillParams chunk;
  // Its page tables, one per page of a block (kv::Layout::blockPages): a
  // layer reads the table of the page that holds it (kv::Layout::blockPage).
  std::span<const metal::MetalBuffer> pageTables;
  // Its pages' block index, for a layout with one (ops::BlockIndex::tables).
  metal::MetalBuffer indexTable;
  std::span<const metal::MetalBuffer> convolutionIn;
  std::span<const metal::MetalBuffer> convolutionOut;
  std::span<const metal::MetalBuffer> recurrentIn;
  std::span<const metal::MetalBuffer> recurrentOut;
  std::array<QwenTargetPrefillCapture, 2> captures{};
  uint32_t captureCount = 0;
  // In row order, each inside (0, rows): a cached state's cell, whose
  // recurrent views are codes (ops::StateCodec).
  std::span<const QwenTargetStateCapture> stateCaptures;
  // Every GDN layer's codes of a state cached at the rows' end; none
  // without one. Its convolution rows and auxiliary state are
  // convolutionOut's and auxiliaryOut's.
  std::span<const metal::MetalBuffer> endCodes;
  // The target's auxiliary state before and after the sequence's rows.
  metal::MetalBuffer auxiliaryIn;
  metal::MetalBuffer auxiliaryOut;
  std::span<const QwenTargetImageRows> imageRows;
  // Its every row's last-layer output is read, not its last row's alone (an
  // ec_dump request's: Runtime's encodeMtpDumps): its chunk computes every
  // row of the last layer (planOutputRows).
  bool everyRow = false;
};

struct QwenTargetPrefillBuffers final {
  // Split projections of the chunks the staged tile runs (LinearGguf.cpp).
  ops::LinearScratch linearScratch{};
  std::array<metal::MetalBuffer, 2> hidden;
  metal::MetalBuffer normalized;
  metal::MetalBuffer captured;
  metal::MetalBuffer gdnPacked;
  metal::MetalBuffer gdnKeyRows;
  metal::MetalBuffer gdnValues;
  metal::MetalBuffer gdnDecay;
  metal::MetalBuffer gdnBeta;
  metal::MetalBuffer recurrent;
  metal::MetalBuffer gdnHidden;
  metal::MetalBuffer gdnOutput;
  metal::MetalBuffer denseGateScratch;
  metal::MetalBuffer denseIntermediate;
  metal::MetalBuffer fullPacked;
  metal::MetalBuffer fullQueries;
  metal::MetalBuffer attentionPartials;
  metal::MetalBuffer attentionStatistics;
  // Where a decode step's device lists the splits of the whole history's layers
  // and of the sliding window's (TargetTensor::AttentionSplits).
  metal::MetalBuffer attentionSplits;
  metal::MetalBuffer windowedAttentionSplits;
  metal::MetalBuffer attentionHidden;
  metal::MetalBuffer attentionOutput;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  // A second geometry's RoPE table rows (Gemma 4's full layers: its
  // fullAttentionRotatedPairs pairs a row, model::proportionalInverseFrequencies),
  // made as ropeCos and ropeSin are; none for one geometry.
  metal::MetalBuffer fullRopeCos;
  metal::MetalBuffer fullRopeSin;
  // The RoPE inverse frequencies the tables were made of (rotaryPairs).
  metal::MetalBuffer ropeInverseFrequencies;
  // Each sequence's rows of the chunk (SplashLaneRows), as the host writes
  // them, which the attention layers read (ops::AttentionRows).
  metal::MetalBuffer laneRows;
  ops::MoeScratch moe;

  // The dense FFN's buffers among these.
  [[nodiscard]] ops::PrefillFfnBuffers ffn() const {
    return {normalized, denseGateScratch, denseIntermediate, linearScratch};
  }
};

// What a decode step's layers read and write beside a prompt chunk's
// buffers, a decode cycle's target forward being the prompt forward over the
// step's rows (QwenTargetPrefillChunk::decode): the step's lanes and rows
// (ops::StepRows); the lanes' GDN cells before and after the step, their
// states and tapes, one table every GDN layer reads
// (ops::GdnDecodeBuffers::states), and their paths pending on the tapes
// (ops::GdnDecodeBuffers::pendingPaths), a lane each; the step's rows'
// places in their lanes' trees (ops::TreeRow), which the GDN and attention
// layers read; and the rows the draft reads (the captured layers' rows), the
// final norm's rows and the logits of every row of the step. A lane's
// auxiliary state before the step and its pages' block index are its
// sequence's (QwenTargetPrefillSequence::auxiliaryIn, indexTable).
struct QwenTargetDecodeBuffers final {
  ops::StepRows step{};
  ops::LaneTable gdnStates;
  std::span<const uint32_t> gdnPendingPaths;
  metal::MetalBuffer tree;
  metal::MetalBuffer capturedTargetHidden;
  metal::MetalBuffer finalHidden;
  metal::MetalBuffer logits;
  // The step's rows' input tokens, as its embedding read them (a token-gated organ's).
  metal::MetalBuffer inputTokens;
};

// A chunk of a prefill command: `rows` rows of its lanes' sequences, packed
// in sequence order, in its own buffers; or a decode step (`decode`), whose
// sequences are its lanes, each of the cycle's lane cap of rows at most
// (ops::StepRows::laneCap), which the step's layout places
// (QwenTargetPrefillBuffers::laneRows: the draft's selector writes it on the
// device), its `rows` the step's.
struct QwenTargetPrefillChunk final {
  QwenTargetPrefillBuffers buffers;
  std::span<const QwenTargetPrefillSequence> sequences;
  uint32_t rows = 0;
  const QwenTargetDecodeBuffers *decode = nullptr;
};

// The layers [first, end) of a prefill command one of its passes runs
// (BatchPlan::passes): the pass with the first layer begins the chunks'
// rows, the one with the last ends them.
struct QwenPrefillLayers final {
  uint32_t first = 0;
  uint32_t end = 0;
};

// A decode step's verify input as its draft's selector lays it out on the
// device (ops::DraftSelector::addVerifyRows): each of the step's rows' token
// and tree row (metal/abi/VerifyTree.h), each lane's rows of the step
// (SplashLaneRows), and the step's rows.
// A lane's proposal head chain (QwenTarget::addHeadDraft): from `token`,
// which the target selected from its final-normed hidden row `hidden`, its
// query at the lane's last K/V row (chunk: chunk_tokens 1 at
// committed_tokens that row) over its page tables of each page of a block;
// its inputs in the head's slot `slot` (one a lane, a command's chains each
// in its own); `steps` tokens into `tokens`, a buffer of as many, or where
// that is empty, the head's own depth of them into the head's own buffers.
// `recent`, the lane's tokens before `token`, choose a narrowed head's use
// (Gemma4MtpChain::narrow).
struct QwenHeadDraftLane final {
  uint32_t token = 0;
  std::span<const uint16_t> hidden;
  kv::ChunkedPrefillParams chunk{};
  std::span<const metal::MetalBuffer> pageTables;
  uint32_t slot = 0;
  metal::MetalBuffer tokens{};
  uint32_t steps = 0;
  std::span<const uint32_t> recent;
  // The chain's first steps that an earlier command ran, the last to use the
  // head's buffers: this one goes on past them, their tokens in `tokens`.
  uint32_t ran = 0;
};

struct QwenVerifyInput final {
  metal::MetalBuffer tokens;
  metal::MetalBuffer treeRows;
  metal::MetalBuffer laneRows;
  ops::StepRows step{};
};

// The auxiliary state after the rows each lane of a verify retained, which
// its commit writes from the state before the step (addStateCommit). The GDN
// state folds the rows into the lane's next step instead
// (ops::GDN::addDecode).
// For a layout with a block index, each lane's index table and a layer's
// bytes of the index plane (kv::PageStorage::indexLayerBytes).
struct QwenTargetCommitBuffers final {
  // Each lane's accepted path, a row mask of its block (metal/abi/
  // VerifyTree.h), as acceptance wrote it, and its rows of the step as the
  // device holds them (SplashLaneRows).
  metal::MetalBuffer retainedRows;
  metal::MetalBuffer laneRows;
  std::vector<metal::MetalBuffer> auxiliaryIn;
  std::vector<metal::MetalBuffer> auxiliaryOut;
  std::vector<metal::MetalBuffer> indexTables;
  uint32_t indexLayerBytes = 0;
};

// The state after the first rows of the path a lane accepted of its verify,
// folded into a cached state's cell (addStateFold): the lane's retained rows
// (the path, a row mask of its block, as acceptance wrote it) and its rows of
// the step as the device holds them (SplashLaneRows); for the GDN state, the
// state of the cell the verify wrote, which holds the state before its rows,
// and that cell's tape, where its rows are; for a family's auxiliary state,
// the lane's before the step, which its commit reads
// (QwenTargetCommitBuffers::auxiliaryIn), and the lane's position before
// the step, its anchor's; and the cached cell, which takes the GDN state's
// codes, and its auxiliary state.
struct QwenTargetFoldBuffers final {
  metal::MetalBuffer retainedRows;
  metal::MetalBuffer laneRows;
  metal::MetalBuffer state;
  metal::MetalBuffer gdnTape;
  metal::MetalBuffer auxiliaryIn;
  uint32_t position = 0;
  metal::MetalBuffer fold;
  metal::MetalBuffer foldAuxiliary;
};

// The bytes of a target's own step scratch beside the runtime's arenas, a
// prefill's and a decode's (qwenTargetScratchBytes).
struct QwenTargetScratchBytes final {
  uint64_t prefill = 0;
  uint64_t decode = 0;
};

// A layer's FFN, of one kind: its MoE block, null for a dense FFN, and its
// dense SwiGLU, empty for a MoE block. A family with dense layers declares
// its own pair beside its layer type (Qwen3_8.hpp, Flint.hpp).
template <class Layer> [[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const Layer &layer) noexcept {
  return &layer.ffn;
}
template <class Layer> [[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const Layer &) noexcept {
  return std::nullopt;
}

// The projections of a layer's mixer, of either kind (QwenMixerWeights) or
// of one.
template <class Mixer> void includeMixer(QwenTargetGeometry &geometry, const Mixer &mixer) {
  geometry.include(mixer.inputProjection);
  geometry.include(mixer.outputProjection);
}
inline void includeMixer(QwenTargetGeometry &geometry, const QwenMixerWeights &mixer) {
  std::visit([&](const auto &kind) { includeMixer(geometry, kind); }, mixer);
}
// A dense FFN's projections, whose gate and up run as one gate/up plan,
// which takes them of one size and rotation in any formats.
void includeDenseFfn(QwenTargetGeometry &geometry, ops::SwiGluProjections ffn);

// The projections a family's layers and head dispatch beyond their mixers',
// dense FFNs' and MoE blocks' (qwenTargetGeometry): none, but the Qwen4
// architecture's (model/Qwen4Exp.hpp).
template <class Weights> void includeFamilyProjections(QwenTargetGeometry &, const Weights &) {}

// The geometry of a target of `weights` whose DFlash2 draft reads the output
// rows of `captureLayers` (DFlashDraftLayout::targetLayerIds): its layout's,
// every projection its weights dispatch and the formats of its MoE blocks'
// expert weights.
template <class Weights>
[[nodiscard]] QwenTargetGeometry qwenTargetGeometry(const Weights &weights, std::span<const uint32_t> captureLayers) {
  QwenTargetGeometry geometry(weights.layout, captureLayers);
  geometry.kvLayout = weights.layout.kvLayout();
  geometry.stateLayout = weights.layout.gdnStateLayout();
  std::vector<const ops::BlockMoeWeights *> moeBlocks;
  for (const auto &layer : weights.layers) {
    includeMixer(geometry, layer.mixer);
    if (const ops::BlockMoeWeights *block = qwenMoeBlock(layer)) moeBlocks.push_back(block);
    if (const std::optional<ops::SwiGluProjections> dense = denseFfn(layer)) includeDenseFfn(geometry, *dense);
  }
  includeFamilyProjections(geometry, weights);
  geometry.finish(moeBlocks, weights.logitsProjection);
  return geometry;
}

// The target the runtime drives: a family's layers over the blocks every
// Qwen target shares, made for its weights by makeQwenTarget. The shared
// blocks are a step's checks and plans, the GDN and attention mixers (one
// wiring for a prompt chunk's and a decode step's rows), the FFNs of a
// residual of one row (a dense SwiGLU and a MoE block's routing and
// experts), the draft's captures and the normed head; each family composes
// them into its layers and residual: the Qwen3.5 architecture's
// (Qwen3.8-27B, Qwen3.6-35B-A3B and Flint, model/QwenTarget.cpp) and the Qwen4
// architecture's (Qwen3.8-Flash-Next and Qwen4-35B-A3B,
// model/Qwen4ExpTarget.cpp).
// A family that needs more of a step than the buffers the runtime binds
// keeps that scratch itself (qwenTargetScratchBytes) and makes its own
// inputs of the step's tokens; the runtime calls the same functions for
// every target, which do nothing for one without them.
class QwenTarget {
public:
  QwenTarget(const QwenTarget &) = delete;
  QwenTarget &operator=(const QwenTarget &) = delete;
  virtual ~QwenTarget();

  // The step scratch the target allocated itself (qwenTargetScratchBytes).
  [[nodiscard]] virtual QwenTargetScratchBytes allocatedScratchBytes() const noexcept;
  // That scratch's whole buffers, none for a target without any, and what
  // its steps find in them before any writes there: written at construction,
  // and again once the runtime's step scratch took their memory back
  // (StepScratch).
  [[nodiscard]] virtual std::vector<metal::MetalBuffer> scratchBuffers() const;
  virtual void writeScratchConstants();

  [[nodiscard]] const ops::Projection &
  vocabularyProjection() const noexcept;
  // Its head's tokens under an output keep-list (QwenTargetWeightsBase).
  [[nodiscard]] const ops::DraftColumnTokens &headColumnTokens() const noexcept {
    return weightsBase_.headColumnTokens;
  }
  // A prefill command of one or more chunks (a prefill group), run layer by
  // layer: a layer of each chunk in turn, then the next layer, so that a
  // layer whose experts stream loads the union of the chunks' experts once.
  // A chunk's sequences read the states and KV that the chunks before it
  // wrote, in `kv`, and a sequence whose history holds Index pages reads its
  // K/V through `spilled` (the command's SpilledKvReads, the null one for
  // none). The dense FFN of a command the split takes (AneFfn::splits) runs
  // split with the Neural Engine on `aneFfn`, when given: a command of one
  // chunk, or of the two its first step's rows cut it into
  // (AneFfn::firstStepRows), whose layers pipeline (addPrefillLayers). Of
  // the command, this runs `layers`, all of them or a pass's:
  // what the layers before left in the chunks' buffers and the target's
  // prefill scratch the layers after read on, from another command, with no
  // other prefill between. With the last layer, returns each chunk's buffer
  // of its last layer's output rows, and else nothing; of those only each
  // sequence's last row is sure to be computed (planOutputRows). A decode
  // step's one chunk (QwenTargetPrefillChunk::decode) ends in its own head
  // over every row and captures every row the draft reads, in the step's
  // buffers: what this returns of it is unread.
  //
  // With the first layer, it first writes the inputs the target makes of
  // the chunks' tokens on the CPU: the command is submitted once it returns,
  // while no other command reading the target's prefill scratch is in
  // flight. A host step of the command stages each chunk's rows of a
  // streamed table before the layer that gathers them, and the last chunk's
  // starts reading ahead the rows of the prompt rows after them.
  [[nodiscard]] virtual std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                                   std::span<const QwenTargetPrefillChunk> chunks,
                                                                   const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                                   QwenPrefillLayers layers,
                                                                   ops::AneFfn *aneFfn = nullptr) = 0;
  // Adds what only a state captured inside a prefill sequence's rows runs:
  // for a sequence of the first chunk from auxiliary state `auxiliaryIn`,
  // capturing after its first row into `captured`. That is Flash-Next's PLE
  // history alone, as a capture's GDN scans and QSA pending keys run the
  // kernels of every prefill (Runtime::warmupPrefill creates its pipelines).
  virtual void addInsideCapture(metal::CommandGraph &graph, metal::MetalBuffer auxiliaryIn,
                                metal::MetalBuffer captured) const;
  // Writes the inputs the target makes on the CPU of batch lane `lane`'s
  // verify rows, those from `position` on of `request`, before the cycle's
  // commands are encoded. `path`, the tokens of the lane's verify path from
  // its first row on that the CPU knows before the draft runs (a decode
  // step's anchor and its host chain, of which the step verifies some
  // prefix; none for a warmup), lets the target read what those rows read
  // while the draft runs (startVerifyReads).
  virtual void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                                 std::span<const uint32_t> path);
  // Starts the reads the cycle's prepareVerifyLane calls prepared, once its
  // draft went to the GPU: waking the readers before, on the engine thread,
  // delays the draft's part.
  virtual void startVerifyReads();
  // The head over `rows` rows of the last layer's output: one sweep of the
  // vocabulary projection, over the rows of the first tokens after prompts
  // (Runtime's initial selections), not a decode step's, whose forward ends
  // in a head of its own (addPrefill with a decode chunk). `tokens`, each
  // row's input token (uint32), which a token-gated organ reads (organs()).
  virtual void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                            metal::MetalBuffer finalHidden, metal::MetalBuffer logits,
                            uint32_t rows, ops::LinearScratch scratch,
                            metal::MetalBuffer tokens) const = 0;
  // A proposal head's chain of drafts (Gemma 4's MTP drafter): the tokens it
  // drafts, none for a target without one; and its steps for `lane` into
  // `graph`, which write its tokens into the lane's buffer, and whether they
  // draft over a keep-list's narrowed head.
  [[nodiscard]] virtual uint32_t headDraftDepth() const noexcept { return 0; }
  // Gives the CPU `share` of its prompt chunks' attention input projections (--cpu-prefill, ops::CpuPrefill). Throws
  // std::invalid_argument for a target that does not take it, as most.
  virtual void takeCpuPrefill(double share);
  // That split, once taken.
  [[nodiscard]] ops::CpuPrefill *cpuPrefill() const noexcept { return cpuPrefill_.get(); }
  // Shares its full layers' attention of long prompts with the Neural Engine (--ane-attention), which the runtime
  // begins, commits and finishes with each prefill command.
  void takeAneAttention(std::shared_ptr<ops::AneAttention> split) noexcept { aneAttention_ = std::move(split); }
  [[nodiscard]] ops::AneAttention *aneAttention() const noexcept { return aneAttention_.get(); }
  // The organs its head's rows pass (--organ, ops::OrganSet); none for most targets.
  [[nodiscard]] virtual const ops::OrganSet *organs() const noexcept { return nullptr; }
  // The final RMS norm its head reads the last layer's rows through, which an ec_dump's hidden-only rows take alone
  // (Runtime encodeMtpDumps); none where the family has not named it.
  [[nodiscard]] virtual const ops::NormWeights *finalNorm() const noexcept { return nullptr; }
  virtual bool addHeadDraft(metal::CommandGraph &graph, const kv::PageStorage &kv,
                            const QwenHeadDraftLane &lane) const;
  // The inputs the target makes itself of a step's verify input, which the
  // draft's selector writes and addEmbedding gathers: none, but a family's
  // that reads them itself.
  virtual void addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const;
  // The token table's rows of `rows` tokens into the residual stream's rows
  // (`hidden`), of its element (QwenTargetDimensions::residualElement).
  void addEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                    metal::MetalBuffer hidden, uint32_t rows) const;
  // The rows a DFlash2 draft reads of `rows` tokens of its own (its anchor and
  // mask rows): the token table's bf16 rows, but a family's whose
  // first layer reads them through a norm of their own, which normalizes them
  // alike (QwenTargetDimensions::draftEmbeddingNorm).
  virtual void addDraftEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                                 metal::MetalBuffer hidden, uint32_t rows) const;
  // The commit after acceptance of a decode step (`step`, whose lanes' rows
  // the layout places, QwenTargetCommitBuffers::laneRows): in the step's
  // command after its forward, or for constrained decoding in the next
  // command, before any other decode step reuses the step's scratch. Each
  // lane's auxiliary state after its retained rows, from what the forward
  // computed of its rows. None for a target without auxiliary state.
  virtual void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                              const ops::StepRows &step) const;
  // Whether addStateFold gives the whole state a lane holds at a boundary
  // inside a verify's retained rows, so that decode captures states
  // (Model::capturesInDecode): the GDN state's fold, and a family's own of
  // its auxiliary state, its commit's dispatches over the path's first rows
  // (Inkling-2-Mini's convolutions, the Qwen4 architecture's PLE history and
  // its indexer's pending keys). A family with auxiliary state folds it only
  // where it says so.
  [[nodiscard]] virtual bool foldsState() const noexcept;
  // After a verify's acceptance in a step of `step`, the state after its
  // first `rows` rows of one lane, which the lane's next step would hold had
  // the lane retained exactly those, as a cached state stores it: the GDN
  // state's convolution rows and its recurrent state's codes
  // (ops::GDN::addFold), and a folding family's auxiliary state, when the
  // lane retained that many. The GDN's is none for a target without GDN
  // layers; a target that folds no state (foldsState) captures none in
  // decode.
  virtual void addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                            const ops::StepRows &step) const;
  // The commit of each lane's accepted path's K/V after a decode step, in
  // every attention layer (ops::PagedAttention::addPathCommit, whose
  // arguments these are): the shared attention's, or a family's that stores
  // its K/V through its own operator.
  virtual void addKvPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                               const ops::LaneTable &pageTables, std::span<const uint32_t> committed,
                               uint32_t laneRows, const metal::MetalBuffer &paths) const;
  // The table rows a lane's rows of the last step read (`rows`, its rows of
  // the step), each row's in order, for tests
  // (RuntimeInstrumentation::lastTableRows); none for a target that reads no
  // table.
  [[nodiscard]] virtual std::vector<uint32_t> verifyTableRows(const ops::LaneRows &rows) const;

protected:
  QwenTarget(const QwenTargetWeightsBase &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
             const ops::ExecutionPlans &operators);

  // The state a prefill command's layers share for one of its chunks: its
  // rows, their buffers and plans, the K/V they attend and the command's
  // reads of spilled K/V, the buffers the layer's MoE routes and runs
  // through, and the next GDN and attention layer of the step. A family
  // whose steps need more extends it.
  struct PrefillStep {
    metal::CommandGraph &graph;
    const QwenTargetPrefillBuffers &buffers;
    std::span<const QwenTargetPrefillSequence> sequences;
    uint32_t rows;
    std::span<const SplashKvLayer> kvLayers;
    SpilledKvReads &spilled;
    bool singleStep = false;
    // Each sequence's chunk, in sequence order, and a lane table of their
    // page tables for each page of a block, as the attention layers take
    // them: a layer reads the table of the page that holds it
    // (kv::Layout::blockPage).
    std::array<kv::ChunkedPrefillParams, ExecutionLimits::maximumBatchWidth> chunks{};
    std::vector<ops::LaneTable> pageTables{};
    // With auxiliary state, a lane table of each sequence's before its rows
    // and, in a prompt chunk, after them (QwenTargetPrefillSequence::
    // auxiliaryIn, auxiliaryOut), which every layer of the step reaches.
    ops::LaneTable auxiliary{};
    // The sequences' attention plan, which every attention layer runs, and
    // with a sliding window (kv::Layout::windowTokens) their windowed plan,
    // which the sliding layers run instead (planAttention).
    std::optional<ops::AttentionPlan> attention{};
    std::optional<ops::AttentionPlan> windowedAttention{};
    // The step's rows as a layer's attention reads them, whole or windowed.
    [[nodiscard]] ops::AttentionRows attentionRows(bool windowed) const {
      return {buffers.laneRows, rows, decode ? decode->tree : metal::MetalBuffer{},
              windowed ? buffers.windowedAttentionSplits : buffers.attentionSplits};
    }
    // The step's rows as its layout holds them (QwenTargetPrefillBuffers::
    // laneRows): a prompt chunk's sequences', each at most the longest's, or
    // a decode step's lanes', each at most its lane cap.
    [[nodiscard]] ops::LayoutRows layoutRows() const {
      if (decode) return {decode->step.lanes, decode->step.rows, decode->step.laneCap};
      uint32_t longest = 0;
      for (const QwenTargetPrefillSequence &sequence : sequences) longest = std::max(longest, sequence.rows);
      return {static_cast<uint32_t>(sequences.size()), rows, longest};
    }
    // Whether the Neural Engine's split takes the layer's dense FFN: a step
    // it splits, of every row (read rows alone run on the GPU).
    [[nodiscard]] bool splitsFfn() const noexcept { return aneFfn && readRows.empty(); }
    std::optional<ops::MoePlan> moe{};
    // The layer's MoE buffers, which its routing (addPrefillLayer), the
    // layer's load and its routed work (addPrefillExperts) share.
    ops::MoeBuffers ffn{};
    ops::AneFfn *aneFfn = nullptr;
    uint32_t gdnLayer = 0;
    uint32_t attentionLayer = 0;
    // The rows of the layer being added that something reads, ascending, when
    // not every row (planOutputRows): its state writes run on every row, its
    // output work on these alone, read row i as row i.
    std::vector<uint32_t> readRows{};
    // A decode step's own buffers; none for a prompt chunk.
    const QwenTargetDecodeBuffers *decode = nullptr;
    [[nodiscard]] uint32_t outputRows() const noexcept {
      return readRows.empty() ? rows : static_cast<uint32_t>(readRows.size());
    }
    [[nodiscard]] std::span<const kv::ChunkedPrefillParams> attentionSequences() const noexcept {
      return std::span(chunks).first(sequences.size());
    }
  };

  // Where a mixer's output projection writes: `rows`, adding the projection
  // to `residual` when given.
  struct BlockOutput final {
    metal::MetalBuffer rows;
    metal::MetalBuffer residual;
  };

  // The checked steps of a prefill's chunks, each with its plans, as a
  // family's Step (a PrefillStep or one extending it).
  template <class Step = PrefillStep>
  [[nodiscard]] std::vector<Step> prefillSteps(metal::CommandGraph &graph,
                                               std::span<const QwenTargetPrefillChunk> chunks,
                                               const kv::PageStorage &kv, SpilledKvReads &spilled,
                                               QwenPrefillLayers layers, ops::AneFfn *aneFfn) const {
    ops::AneFfn *split = splitOf(chunks, layers, aneFfn);
    requirePrefill(chunks, kv, layers);
    std::vector<Step> steps;
    steps.reserve(chunks.size());
    for (const QwenTargetPrefillChunk &chunk : chunks)
      steps.push_back(Step{prefillStep(graph, chunk, kv, spilled, split)});
    if (steps.size() == 1) steps.front().singleStep = true;
    return steps;
  }
  // A prefill's layers `range` over its steps (addPrefill), through a
  // family's `layers`: with the first layer, each step's begin
  // (addPrefillBegin), and else each step's next GDN and attention layer
  // past those before the range (attends); per layer, each step through its
  // FFN's routing (addPrefillLayer), the hand-off of an attention layer's
  // spilled history once every step attended it (SpilledKvReads::layerEnd),
  // one load of the streamed experts any step's rows route (of the layer's
  // MoE block, moe), and each step's routed work (addPrefillExperts); then,
  // with the last layer, each step's end, which returns its last layer's
  // output rows (addPrefillEnd). The steps share the scratch their expert
  // passes gather into and write, all but their routing (targetGroupTensor),
  // so each step's expert work runs through its combine before the next
  // step's begins: the first step's passes over the experts resident before
  // the load run beside its reads (ops::MoE::addResident), each later step's
  // after the step before it.
  template <class Step, class Layers>
  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefillLayers(std::span<Step> steps, const Layers &layers,
                                                                 QwenPrefillLayers range) const {
    if (!range.first)
      for (Step &step : steps) layers.addPrefillBegin(step);
    for (uint32_t index = 0; index < range.first; ++index)
      for (Step &step : steps) ++(layers.attends(index) ? step.attentionLayer : step.gdnLayer);
    std::vector<ops::MoeLoadPart> parts;
    if (geometry_.ffnKind == QwenFfnKind::SparseMoe)
      for (const Step &step : steps) parts.push_back({&step.ffn, &*step.moe});
    for (uint32_t index = range.first; index < range.end; ++index) {
      const uint32_t attentionLayer = steps.front().attentionLayer;
      for (Step &step : steps) layers.addPrefillLayer(step, index);
      // The last step's split FFN joins once the first step's next mixer is
      // encoded, so that the Neural Engine runs it beside that mixer
      // (AneFfn); here where no other step's mixer comes next, or where the
      // layer's output rows are read before it. A dense FFN beside the experts (Gemma 4's) joins after them
      // (addPrefillExperts), so that the Neural Engine runs it beside the experts.
      if (auto *split = steps.front().aneFfn; split && !geometry_.parallelDenseFfn &&
                                              (steps.size() == 1 || index + 1 == range.end || geometry_.captureSlot(index)))
        split->join(steps.front().graph);
      if (steps.front().attentionLayer != attentionLayer)
        steps.front().spilled.layerEnd(steps.front().graph, attentionLayer);
      const ops::BlockMoeWeights *ffn = layers.moe(index);
      const bool streams = ffn && ffn->stream;
      if (streams)
        ffn->stream->addLoad(steps.front().graph, parts, ffn->streamBlock, [&] {
          ops::MoE::addResident(steps.front().graph, steps.front().ffn, *ffn, *steps.front().moe);
        });
      for (size_t at = 0; at < steps.size(); ++at) {
        if (streams && at) ops::MoE::addResident(steps[at].graph, steps[at].ffn, *ffn, *steps[at].moe);
        layers.addPrefillExperts(steps[at], index);
      }
    }
    std::vector<metal::MetalBuffer> outputs;
    if (range.end != geometry_.layers) return outputs;
    outputs.reserve(steps.size());
    for (Step &step : steps) {
      requireLayerPartition(step.gdnLayer, step.attentionLayer);
      outputs.push_back(layers.addPrefillEnd(step));
    }
    return outputs;
  }
  // Throws unless the shared attention (ops::PagedAttention) compiles the
  // geometry's heads, KV layout, output gate and RoPE: the check of a target
  // whose layers attend through it (addPrefillMixer).
  void requireSharedAttention() const;
  // Throws unless the family's drafts read what the target captures and
  // embeds for them (QwenTargetDimensions::draftReadsLayerInputs and
  // draftEmbeddingNorm): the rows passed into its layers or their outputs
  // (`inputs`), and its token rows through their norm or as stored
  // (`normedTokens`).
  void requireDraftRows(bool inputs, bool normedTokens) const;
  // The shared attention's plans of a step's sequences, which every attention
  // layer of a target that attends through it runs, and with a sliding window
  // (kv::Layout::windowTokens) the windowed plan its sliding layers run
  // (PrefillStep::attention, windowedAttention): each such target plans each
  // of its steps after prefillSteps. The device lists the splits of a decode
  // step's several dense lanes here, before the step's layers.
  void planAttention(PrefillStep &step) const;
  // The histories a prompt chunk's sequences attend in attention layer
  // `layer`, as the step's reads of spilled K/V give them
  // (SpilledKvReads::prefill): each sequence's placement of the layer, with
  // its block lists of `blocks` where given, into `histories`, and the lane
  // table of their page tables: the step's own (PrefillStep::pageTables),
  // or where the step reads spilled K/V (SpilledKvReads::active) one of the
  // table each sequence's reads give it.
  [[nodiscard]] ops::LaneTable addPrefillHistories(PrefillStep &step, uint32_t layer,
                                                   std::span<ops::AttentionHistory> histories,
                                                   std::span<const ops::AttentionBlocks> blocks = {}) const;
  // Throws unless a family's `layers` match the geometry's layers and its
  // attention layers.
  template <class Layer> void requireLayers(std::span<const Layer> layers) const {
    requireLayers(layers.size(), static_cast<size_t>(std::ranges::count_if(layers, [](const Layer &layer) {
                    return std::holds_alternative<QwenAttentionWeights>(layer.mixer);
                  })));
  }
  void requireLayers(size_t layers, size_t attentionLayers) const;
  void requireLayerPartition(uint32_t gdnLayers, uint32_t attentionLayers) const;

  // The mixers, of a step's normalized rows (buffers.normalized) into their
  // output projection's `output`: a GDN, and an attention whose rows attend
  // as the layer's variant does (QwenTargetGeometry::attentionVariant), with
  // the layer's sinks where its geometry adds them, and, when given, only the
  // blocks of their lists (`blocks`, one per sequence), through the step's
  // reads of spilled K/V. The normalized rows are as `normalized` describes,
  // the input projection's plan's (a table its producer wrote, or plain).
  void addPrefillMixer(PrefillStep &step, const QwenGdnWeights &mixer, ops::PreparedInput normalized,
                       BlockOutput output) const;
  void addPrefillMixer(PrefillStep &step, const QwenAttentionWeights &mixer, ops::PreparedInput normalized,
                       BlockOutput output, std::span<const ops::AttentionBlocks> blocks = {}) const;
  // The FFNs of a layer whose residual is one row of hiddenSize values: each
  // reads the RMS norm `norm` of the mixer's `residual` rows and adds its
  // output to them into `output`. A dense SwiGLU, in a prefill on the
  // Neural Engine with the step's split of it (layer `index`'s, AneFfn); a
  // MoE block's routing, whose routed work a step adds beside and after the
  // layer's load (addPrefillLayers, ops::MoE::addResident and addRouted with
  // step.ffn).
  void addPrefillDenseFfn(PrefillStep &step, uint32_t index, const ops::NormWeights &norm,
                          ops::SwiGluProjections ffn, metal::MetalBuffer residual, metal::MetalBuffer output) const;
  // A dense SwiGLU whose output passes a post norm before it adds to the fp32
  // residual stream (Muse Glimmer's, the norm that ends a sublayer), of the
  // stream's norm the sublayer before wrote (`normalized`, in denseFfnInput's
  // layout): its down projection writes its rows without the residual, into
  // the post norm's rows, and the norm adds them to `stream` in place
  // (ops::Normalization::addRmsResidual), split with the Neural Engine as
  // addPrefillDenseFfn is, which runs the post norm at its join. Where the
  // post norm names the next sublayer's norm, the GPU writes it with the post
  // norm (addRmsResidualRms) and this returns it; the split writes none.
  std::optional<ops::PreparedInput> addPrefillPostNormedFfn(PrefillStep &step, uint32_t index,
                                                            ops::SwiGluProjections ffn, ops::PreparedInput normalized,
                                                            metal::MetalBuffer stream,
                                                            const ops::PostNorm &postNorm) const;
  // The layout of the norm a step's dense FFN reads: plain rows where the
  // Neural Engine's split takes it (PrefillStep::splitsFfn), else its first
  // plan's (Linear::swiGluInput).
  [[nodiscard]] ops::LinearInput denseFfnInput(const PrefillStep &step, ops::SwiGluProjections ffn) const;
  void addPrefillMoeRouting(PrefillStep &step, const ops::NormWeights &norm, const ops::BlockMoeWeights &ffn,
                            metal::MetalBuffer residual, metal::MetalBuffer output) const;
  // The head of a target whose last layer's rows read a final RMS norm,
  // `finalNorm`, into `finalHidden`, as addHeadBatch takes them, on
  // `linear`'s plans (addHead).
  void addNormalizedHead(metal::CommandGraph &graph, const ops::Linear &linear, const ops::NormWeights &finalNorm,
                         metal::MetalBuffer hidden, metal::MetalBuffer finalHidden, metal::MetalBuffer logits,
                         uint32_t rows, ops::LinearScratch scratch) const;
  // The vocabulary head of `rows` rows of `input` into fp32 logits on
  // `linear`, its command's plans as every other projection's (a decode
  // step's linear(step), a batch of first tokens' operators_.linear()), and
  // the layout its producer writes (ops::Linear::headInput; `prepared`
  // describes it), then the head's finish where it has one
  // (QwenTargetDimensions::logitFinish): one plan, or passes where
  // ops::headPassRows splits the rows (ops::Linear::addHead), whose views a
  // step's row tensors hold (ops::Linear::headStorageRows, stepStorageRows).
  void addHead(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
               metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
               ops::PreparedInput prepared) const;
  // The plans of a step's projections: a decode step's or a prompt chunk's
  // (ops::StepKind).
  [[nodiscard]] const ops::Linear &linear(const PrefillStep &step) const noexcept {
    return step.decode ? operators_.decodeLinear() : operators_.linear();
  }
  // Copies `rows` rows of a layer's output rows, from row `sourceRow` of
  // `output`, into capture slot `slot` of the captured hidden rows from row
  // `destinationRow`: the draft's capture of a layer whose output is one row
  // of hiddenSize values.
  void addCapture(metal::CommandGraph &graph, uint32_t slot, metal::MetalBuffer output, uint32_t sourceRow,
                  metal::MetalBuffer captured, uint32_t destinationRow, uint32_t rows) const;
  // Before prefill layer `index`: the target's last layer, an attention
  // layer the draft does not read, outputs each sequence's last row alone,
  // all the runtime reads of it (addPrefill), its MoE on a plan of those rows
  // (step.readRows).
  void planOutputRows(PrefillStep &step, uint32_t index) const;
  // The residual rows of a step's output work: `rows` where it outputs every
  // row; else its read rows of them, read row i as row i of `gathered`, rows
  // of the stream's element, which this gathers them into: by default the
  // step's normalized rows, which the layer's input projection has read by
  // then.
  [[nodiscard]] metal::MetalBuffer addReadResidual(const PrefillStep &step, metal::MetalBuffer rows,
                                                   metal::MetalBuffer gathered = {}) const;
  // Copies a step's read rows of its output work, rows 0.. of `compact`, to
  // their rows of `output`; nothing when it outputs every row.
  void addReadRows(const PrefillStep &step, const metal::MetalBuffer &compact, const metal::MetalBuffer &output) const;
  // The draft's capture of `rows`, a step's rows of target layer id `id`
  // (the layer's output, the rows passed into it where the family's drafts
  // read layer inputs, QwenTargetDimensions::draftReadsLayerInputs, or the
  // next layer's mixer mix where they read that, draftReadsNextMix),
  // when the draft reads the id: a decode step's every row, a prompt chunk's
  // those its sequences' captures name (forEachPrefillCapture).
  void addDraftCapture(const PrefillStep &step, uint32_t id, metal::MetalBuffer rows) const;
  // Each of a prefill step's captures of layer `index`'s output rows, when
  // the draft reads the layer: capture(slot, source row, destination row,
  // rows) of the captured hidden rows' slot `slot`.
  template <class Capture> void forEachPrefillCapture(const PrefillStep &step, uint32_t index, Capture capture) const {
    if (const auto slot = geometry_.captureSlot(index))
      for (const QwenTargetPrefillSequence &sequence : step.sequences)
        for (uint32_t c = 0; c < sequence.captureCount; ++c)
          capture(*slot, sequence.captures[c].sourceStart, sequence.captures[c].destinationStart,
                  sequence.captures[c].rows);
  }
  // Rows [begin, begin + count) of a row-major buffer of `width` values of T.
  template <class T>
  [[nodiscard]] metal::MetalBuffer rowsOf(const metal::MetalBuffer &buffer, uint32_t begin, uint32_t count,
                                          uint32_t width) const {
    return backend_.view(buffer, uint64_t{begin} * width * sizeof(T), uint64_t{count} * width * sizeof(T));
  }

  const QwenTargetWeightsBase &weightsBase_;
  QwenTargetGeometry geometry_;
  metal::MetalBackend &backend_;
  const ops::ExecutionPlans &operators_;
  // Under an output keep-list (QwenTargetWeightsBase::headTokenRows), the
  // logits of the head's rows, as many rows as the logits it finishes into.
  mutable metal::MetalBuffer keptLogits_;
  // The CPU's share of the prompt chunks' attention input projections, a layer each (takeCpuPrefill); none by default.
  std::shared_ptr<ops::CpuPrefill> cpuPrefill_;
  // The Neural Engine's share of the full layers' attention (takeAneAttention); none by default.
  std::shared_ptr<ops::AneAttention> aneAttention_;

private:
  void requirePrefill(std::span<const QwenTargetPrefillChunk> chunks, const kv::PageStorage &kv,
                      QwenPrefillLayers layers) const;
  // `aneFfn` where it splits the command of `chunks`, which it then takes
  // whole and cut as its first step's rows say; null where it does not.
  [[nodiscard]] ops::AneFfn *splitOf(std::span<const QwenTargetPrefillChunk> chunks, QwenPrefillLayers layers,
                                     ops::AneFfn *aneFfn) const;
  [[nodiscard]] PrefillStep prefillStep(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk,
                                        const kv::PageStorage &kv, SpilledKvReads &spilled,
                                        ops::AneFfn *aneFfn) const;
};

// The target of a Qwen3.5-architecture family's weights (Qwen3.8-27B,
// Qwen3.6-35B-A3B, Flint), whose prefill commands run up to `prefillChunks`
// chunks, and the step scratch a target of its layout keeps itself (none: it
// has no table to stream).
template <class Layout, class Layer>
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const QwenTargetWeights<Layout, Layer> &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
template <class Layout>
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const Layout &, const QwenTargetGeometry &, uint32_t,
                                                            uint64_t) {
  return {};
}
// The attention workspace a target of its layout's steps take: a prompt
// chunk's sequence's (StepKind::Prefill) or a decode step's of its lanes
// (StepKind::Decode) partials and statistics, those of the shared attention
// (ops::PagedAttention), which a family whose attention is its own sizes by
// its own operator instead.
template <class Layout>
[[nodiscard]] ops::AttentionWorkspace qwenTargetAttentionWorkspace(const Layout &, const ops::ExecutionPlans &operators,
                                                                   const QwenTargetGeometry &geometry,
                                                                   ops::StepKind step) {
  const auto workspace = [&](uint32_t queryHeads, kv::Layout layout) {
    return step == ops::StepKind::Decode ? operators.stepAttentionWorkspace(queryHeads, layout, geometry.lanes)
                                         : operators.sequenceAttentionWorkspace(queryHeads, layout);
  };
  ops::AttentionWorkspace result = workspace(geometry.attentionQueryHeads, geometry.kvLayout);
  // A base view's layers (Gemma 4's full layers: queries and
  // partials of 512) take the larger of both geometries' workspaces.
  if (geometry.kvLayout.hasBaseView()) {
    const ops::AttentionWorkspace view = workspace(geometry.fullAttentionQueryHeads, geometry.kvLayout.baseView());
    result.partialsBytes = std::max(result.partialsBytes, view.partialsBytes);
    result.statisticsBytes = std::max(result.statisticsBytes, view.statisticsBytes);
  }
  return result;
}

} // namespace splash::model

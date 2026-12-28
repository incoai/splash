#pragma once

#include "Model.hpp"
#include "QwenHybridLayout.hpp"
#include "RopeScaling.hpp"
#include "SpilledKvReads.hpp"
#include "StateLayout.hpp"
#include "WeightStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/AneMixers.hpp"
#include "ops/GDN.hpp"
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
#include <type_traits>
#include <variant>
#include <vector>

namespace splash::kv {
class PageStorage;
} // namespace splash::kv

namespace splash::model {

struct QwenGdnWeights final {
  ops::Projection inputProjection;
  metal::MetalBuffer convolutionWeights;
  metal::MetalBuffer decay;
  metal::MetalBuffer timeBias;
  ops::NormWeights mixerNorm;
  ops::Projection outputProjection;
  // The value-head order in which the GDN writes its output.
  ops::GdnHeadOrder outputHeadOrder = ops::GdnHeadOrder::Grouped;
};

struct QwenAttentionWeights final {
  ops::Projection inputProjection;
  ops::NormWeights queryNorm;
  ops::NormWeights keyNorm;
  ops::Projection outputProjection;
  // The layer's learned sinks, an F32 per query head; empty for a geometry without them.
  metal::MetalBuffer sinks{};
};

using QwenMixerWeights = std::variant<QwenGdnWeights, QwenAttentionWeights>;

class ExpertStore;
class SparseRowStore;

// `experts` and `streamedTable` are set where the routed experts or the table stream from their files.
struct QwenTargetWeightsBase {
  ops::Projection logitsProjection;
  ops::EmbeddingWeights tokenEmbedding;
  std::vector<WeightFileRecord> files;
  uint64_t actualAllocatedBytes = 0;
  std::string manifestFingerprintSha256;
  std::shared_ptr<ExpertStore> experts;
  std::shared_ptr<SparseRowStore> streamedTable;
};

template <class Layout, class Layer> struct QwenTargetWeights final : QwenTargetWeightsBase {
  Layout layout;
  std::vector<Layer> layers;
  ops::NormWeights finalNorm;
};

static_assert(ops::mostStorageRows(ExecutionLimits::stepRows(ExecutionLimits::maximumBatchWidth)) <=
                  ExecutionLimits::prefillTokenBudget,
              "a decode step of the most lanes stores no more rows than a prompt chunk");

// A loaded target's dimensions, the layers the draft reads and what its weights add; tiles are the operators' choice.
struct QwenTargetGeometry final : QwenTargetDimensions {
  QwenTargetGeometry() = default;
  // More capture layers than the geometry holds leave it invalid.
  QwenTargetGeometry(const QwenTargetDimensions &dimensions, std::span<const uint32_t> captureLayers)
      : QwenTargetDimensions(dimensions), captureLayerCount(static_cast<uint32_t>(captureLayers.size())) {
    if (captureLayerCount <= captureLayerValues.size())
      std::ranges::copy(captureLayers, captureLayerValues.begin());
  }

  // The start's concurrency limit, which sizes the arenas and a target's own scratch.
  uint32_t lanes = ExecutionLimits::defaultLanes;
  // The most rows of a prompt command, and of a run of a layer's expert passes: past a chunk's, for each two chunks.
  uint32_t commandRows = ExecutionLimits::prefillTokenBudget, expertRows = ExecutionLimits::prefillTokenBudget;
  // Whether chunks may run their layers in turns, each resuming where the Neural Engine projected its rows.
  bool overlapsChunks = false;
  [[nodiscard]] bool joinsExperts() const noexcept { return expertRows > ExecutionLimits::prefillTokenBudget; }
  // Whether a history may reach sharded block selection, for which a decode step's scratch holds the passes.
  bool shardedSelection = true;
  ops::FloatOutput hyperStreamElement = ops::FloatOutput::Float32;
  [[nodiscard]] constexpr uint64_t streamRowBytes() const noexcept {
    return streamWidth() * ops::elementBytes(hyperStreamElement);
  }
  [[nodiscard]] constexpr uint32_t stepRows() const noexcept { return ExecutionLimits::stepRows(lanes); }
  // A tensor of a step's rows holds as many as any of its plans stores.
  [[nodiscard]] constexpr uint32_t stepStorageRows() const noexcept { return ops::mostStorageRows(stepRows()); }
  uint32_t moeRouterFormat = ops::QuantizedSegment::kFloat32;
  uint32_t moeInt8Routes = 0;
  bool moeCodedIntermediate = false;
  // Whether the experts decode by grid lookups.
  bool moeGridLookupExperts = false;
  bool moeTrellisExperts = false;
  // Whether a LoRA adapter updates the shared expert, which then runs as a dense FFN beside the MoE passes.
  bool sharedExpertLora = false;
  // What splitting the head's planes adds to its image, which the plan of the files does not count.
  uint64_t headNormBytes = 0;
  [[nodiscard]] ops::MoeShape moeShape() const noexcept {
    ops::MoeShape shape = moeBlockShape();
    shape.int8Routes = moeInt8Routes;
    shape.codedIntermediate = moeCodedIntermediate;
    shape.gridLookupExperts = moeGridLookupExperts;
    shape.trellisExperts = moeTrellisExperts;
    return shape;
  }
  // Ascending target layer ids.
  std::array<uint32_t, ExecutionLimits::maximumDraftTargetLayers> captureLayerValues{};
  uint32_t captureLayerCount = 0;
  kv::Layout kvLayout{};
  GdnStateLayout stateLayout{};
  RopeScaling ropeScaling{};
  // What the operators must support, collected from the loaded weights. Decode alone runs the head's projection.
  std::vector<ops::ProjectionShape> prefillProjections;
  std::vector<ops::ProjectionShape> decodeProjections;
  std::vector<ops::ProjectionShape> gateUpProjections;

  void include(const ops::Projection &projection) { decodeProjections.push_back(projection.shape()); }
  void finish(std::span<const ops::BlockMoeWeights *const> moeBlocks, const ops::Projection &logits);

  // The window served with the RoPE scaling, which everything sized by the context follows.
  [[nodiscard]] uint32_t contextTokens() const noexcept { return servedContextTokens(ropeScaling); }
  [[nodiscard]] constexpr uint32_t capturedHiddenSize() const noexcept {
    return hiddenSize * captureLayerCount;
  }
  // For the a-th attention layer, not the a-th layer.
  [[nodiscard]] constexpr ops::AttentionVariant attentionVariant(uint32_t attention) const noexcept {
    return {.rotated = attention >= 64 || !(unrotatedLayers >> attention & 1),
            .windowTokens = kvLayout.windowed(attention) ? kvLayout.windowTokens : 0,
            .selectedBlocks = indexerTopBlocks};
  }
  [[nodiscard]] constexpr std::span<const uint32_t>
  captureLayers() const noexcept {
    return {captureLayerValues.data(), captureLayerCount};
  }
  [[nodiscard]] constexpr std::optional<uint32_t> captureSlot(uint32_t layer) const noexcept {
    const auto layers = captureLayers();
    const auto found = std::find(layers.begin(), layers.end(), layer);
    if (found == layers.end()) return std::nullopt;
    return static_cast<uint32_t>(found - layers.begin());
  }
  // Whether a writing step runs a layer's experts beside its mixer, as they read the streams from before it. Measured
  // on GPUs with matrix hardware alone.
  [[nodiscard]] bool pairsExperts(const ops::ExecutionPlans &operators) const noexcept {
    return residualStreams && operators.calibration().matmulLanes == ops::MatmulLanes::Quads;
  }
  // The mixers of a target of several streams write to a branch in its own scratch instead.
  [[nodiscard]] constexpr bool mixersAddToHidden() const noexcept { return !hyperConnections && !residualStreams; }
  [[nodiscard]] constexpr ops::GdnShape gdnShape() const noexcept {
    return {gdnKeyHeads, gdnValueHeads, gdnHeadDimension,
            convolutionDimension, packedGdnWidth, gdnSigmoidGate};
  }
  // Of a recurrent layer's rows.
  [[nodiscard]] constexpr ops::RecurrentWorkspace recurrentWorkspace(uint64_t rows) const noexcept {
    if (deltaProduct.heads) return ops::DeltaProduct::workspace(deltaProduct, rows);
    return ops::GDN::workspace(gdnShape(), rows);
  }
  // Assumes a layout that was checked when the target loaded. A target without recurrent layers has no shape of one; a
  // MoE target with leading dense layers needs gate and up projections too.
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
             ids.back() < draftReadableLayers() && (draftReads != DraftReads::NextMix || hyperConnected());
    };
    const bool dense = intermediateSize && sized(gateUpProjections);
    return captured() && stateLayout.layers + kvLayout.attentionLayers == layers &&
           (!stateLayout.layers || (deltaProduct.heads ? deltaProduct.valid() : gdnShape().valid())) &&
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

// A state captured at a row inside a command, into a cached cell's views, the recurrent states as codes.
struct QwenTargetStateCapture final {
  uint32_t row = 0;
  std::span<const metal::MetalBuffer> convolution;
  std::span<const metal::MetalBuffer> recurrent;
  metal::MetalBuffer auxiliary;
};

// tokens[p] is the token at position p; `rotary` gives a position's RoPE coordinates (t, h, w). Only a target that
// makes inputs of its own from a step's tokens reads them.
struct QwenTargetRequest final {
  std::span<const uint32_t> tokens;
  std::function<std::array<uint32_t, 3>(uint64_t)> rotary;
};

// Chunk rows whose embeddings an image gives in place of its placeholder tokens.
struct QwenTargetImageRows final {
  uint32_t begin = 0;
  uint32_t rows = 0;
};

// A lane's rows of a prefill chunk: the tokens of `request` from position chunk.committed_tokens on. A decode step's
// lane leaves its rows unset, as the step's layout places them.
struct QwenTargetPrefillSequence final {
  uint32_t lane = 0;
  uint32_t rowBegin = 0;
  uint32_t rows = 0;
  QwenTargetRequest request;
  kv::ChunkedPrefillParams chunk;
  // One per page of a block; a layer reads the table of the page that holds it.
  std::span<const metal::MetalBuffer> pageTables;
  // Only for a layout with an index.
  metal::MetalBuffer indexTable;
  std::span<const metal::MetalBuffer> convolutionIn;
  std::span<const metal::MetalBuffer> convolutionOut;
  std::span<const metal::MetalBuffer> recurrentIn;
  std::span<const metal::MetalBuffer> recurrentOut;
  std::vector<QwenTargetPrefillCapture> captures;
  // In row order, each inside (0, rows).
  std::span<const QwenTargetStateCapture> stateCaptures;
  // Every GDN layer's codes of a state cached at the rows' end; empty without one.
  std::span<const metal::MetalBuffer> endCodes;
  // The auxiliary state before and after the sequence's rows.
  metal::MetalBuffer auxiliaryIn;
  metal::MetalBuffer auxiliaryOut;
  std::span<const QwenTargetImageRows> imageRows;
};

struct QwenTargetPrefillBuffers final {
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
  // Where the device lists a decode step's splits, for layers over the whole history and over the sliding window.
  metal::MetalBuffer attentionSplits;
  metal::MetalBuffer windowedAttentionSplits;
  metal::MetalBuffer attentionHidden;
  metal::MetalBuffer attentionOutput;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  metal::MetalBuffer ropeInverseFrequencies;
  // SplashLaneRows of each sequence, written by the host for a prompt chunk.
  metal::MetalBuffer laneRows;
  ops::MoeScratch moe;
  metal::MetalBuffer transient;

  [[nodiscard]] ops::PrefillFfnBuffers ffn() const {
    return {normalized, denseGateScratch, denseIntermediate, linearScratch};
  }
};

// What a decode step reads and writes beside a prompt chunk's buffers. Every GDN layer reads the one table of the
// lanes' cells; `tree` holds the rows' places in their lanes' trees.
struct QwenTargetDecodeBuffers final {
  ops::StepRows step{};
  ops::LaneTable gdnStates;
  std::span<const uint32_t> gdnPendingPaths;
  metal::MetalBuffer tree;
  metal::MetalBuffer capturedTargetHidden;
  metal::MetalBuffer finalHidden;
  metal::MetalBuffer logits;
  // Empty where a selection reads every logit.
  ops::HeadRanks ranks{};
};

// With `decode` a decode step: its sequences are the lanes, whose rows the device places.
struct QwenTargetPrefillChunk final {
  QwenTargetPrefillBuffers buffers;
  std::span<const QwenTargetPrefillSequence> sequences;
  uint32_t rows = 0;
  const QwenTargetDecodeBuffers *decode = nullptr;
};

// The layers [first, end) of one pass; the first pass begins the chunks' rows and the last ends them.
struct QwenPrefillLayers final {
  uint32_t first = 0;
  uint32_t end = 0;
  PrefillLead lead{};
};

// A decode step's verify rows as the draft's selector lays them out on the device.
struct QwenVerifyInput final {
  metal::MetalBuffer tokens;
  metal::MetalBuffer treeRows;
  metal::MetalBuffer laneRows;
  ops::StepRows step{};
};

// Per lane: its auxiliary state after the retained rows and, for a layout with an index, its index table.
struct QwenTargetCommitBuffers final {
  // Each lane's accepted path as a row mask of its block, and its SplashLaneRows of the step.
  metal::MetalBuffer retainedRows;
  metal::MetalBuffer laneRows;
  std::vector<metal::MetalBuffer> auxiliaryIn;
  std::vector<metal::MetalBuffer> auxiliaryOut;
  std::vector<metal::MetalBuffer> indexTables;
  uint32_t indexLayerBytes = 0;
  // Each lane's before the step.
  std::vector<uint32_t> positions;
};

// Folds the first rows of a lane's accepted path into a cached cell. `state` is the cell the verify wrote, which
// holds the state before its rows; `position` is the lane's before the step.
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

// A target's own step scratch, beside the runtime's arenas.
struct QwenTargetScratchBytes final {
  uint64_t prefill = 0;
  uint64_t decode = 0;
  // Of a prefill, what holds nothing while a layer's mixer or FFN runs: it lies over their workspace in the arena.
  uint64_t transient = 0;
};

struct QwenDenseFfnWeights final {
  ops::Projection gate;
  ops::Projection up;
  ops::Projection down;

  [[nodiscard]] ops::SwiGluProjections projections() const noexcept { return {&gate, &up, &down}; }
};

// Null where the layer's FFN is of the other kind: `ffn` is a MoE block, a dense FFN or a variant of both.
template <class Ffn, class Layer> [[nodiscard]] const Ffn *ffnOf(const Layer &layer) noexcept {
  if constexpr (std::is_same_v<decltype(layer.ffn), Ffn>) return &layer.ffn;
  else if constexpr (requires { std::get_if<Ffn>(&layer.ffn); }) return std::get_if<Ffn>(&layer.ffn);
  else return nullptr;
}
template <class Layer> [[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const Layer &layer) noexcept {
  return ffnOf<ops::BlockMoeWeights>(layer);
}
template <class Layer> [[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const Layer &layer) noexcept {
  if (const QwenDenseFfnWeights *dense = ffnOf<QwenDenseFfnWeights>(layer)) return dense->projections();
  return std::nullopt;
}

template <class Mixer> void includeMixer(QwenTargetGeometry &geometry, const Mixer &mixer) {
  geometry.include(mixer.inputProjection);
  geometry.include(mixer.outputProjection);
}
inline void includeMixer(QwenTargetGeometry &geometry, const QwenMixerWeights &mixer) {
  std::visit([&](const auto &kind) { includeMixer(geometry, kind); }, mixer);
}
// Gate and up run as one plan, which takes them of one size and rotation in any formats.
void includeDenseFfn(QwenTargetGeometry &geometry, ops::SwiGluProjections ffn);

// Overloaded by a family whose layers or head dispatch projections of their own.
template <class Weights> void includeFamilyProjections(QwenTargetGeometry &, const Weights &) {}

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

// The target the runtime drives. It holds the blocks that every Qwen target shares; each family composes them into
// its layers and residual, and keeps any scratch and inputs of its own.
class QwenTarget {
public:
  QwenTarget(const QwenTarget &) = delete;
  QwenTarget &operator=(const QwenTarget &) = delete;
  virtual ~QwenTarget();

  [[nodiscard]] virtual QwenTargetScratchBytes allocatedScratchBytes() const noexcept;
  // Whole buffers. The constants are written again whenever the step scratch took their memory back.
  [[nodiscard]] virtual std::vector<metal::MetalBuffer> scratchBuffers() const;
  virtual void writeScratchConstants();

  [[nodiscard]] const ops::Projection &
  vocabularyProjection() const noexcept;
  // Passes share their chunks' scratch, so no other prefill runs between them, nor in flight when the first is encoded.
  // The last layer's pass returns each chunk's output rows; only each sequence's last row is sure to be computed.
  [[nodiscard]] virtual std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                                   std::span<const QwenTargetPrefillChunk> chunks,
                                                                   const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                                   QwenPrefillLayers layers,
                                                                   ops::AneSplit *aneSplit = nullptr) = 0;
  // For warmup: adds what only a capture inside a sequence's rows runs, after the first row of a sequence.
  virtual void addInsideCapture(metal::CommandGraph &graph, metal::MetalBuffer auxiliaryIn,
                                metal::MetalBuffer captured) const;
  // Call before the cycle's command is encoded. `path` holds the tokens of the verify path that the CPU knows
  // before the draft runs, so that the target can start reading for them; empty for a warmup.
  virtual void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                                 std::span<const uint32_t> path);
  // Call once the draft went to the GPU: waking the readers earlier on the engine thread delays the draft.
  virtual void startVerifyReads();
  [[nodiscard]] virtual PromptReads *promptReads() noexcept { return nullptr; }
  // For the first tokens after prompts; a decode step's forward ends in a head of its own. Reads the hidden rows as
  // they are: a family whose layers do not end in the final norm norms them into finalHidden first.
  virtual void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                            metal::MetalBuffer finalHidden, metal::MetalBuffer logits,
                            uint32_t rows, ops::LinearScratch scratch) const;
  // The inputs a family makes itself of the verify rows the draft's selector writes.
  virtual void addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const;
  void addEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                    metal::MetalBuffer hidden, uint32_t rows, ops::StepKind step) const;
  // The embeddings of the draft's own tokens, normed where the target's first layer reads them through a norm.
  virtual void addDraftEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                                 metal::MetalBuffer hidden, uint32_t rows) const;
  // Whether that stages a streamed token table's rows at once: the host has written the tokens.
  [[nodiscard]] bool stagesDraftTokens() const noexcept {
    return geometry_.streamsTokenTable && weightsBase_.streamedTable;
  }
  // Each lane's auxiliary state after its retained rows, before another decode step reuses the step's scratch.
  virtual void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                              const ops::StepRows &step) const;
  // Whether addStateFold gives a lane's whole state, auxiliary state included, so that decode can capture states.
  [[nodiscard]] virtual bool foldsState() const noexcept;
  // The state as if the verify had retained exactly its first `rows` rows; it must have retained at least those.
  virtual void addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                            const ops::StepRows &step) const;
  // Commits the K/V of each lane's accepted path in every attention layer.
  virtual void addKvPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                               const ops::LaneTable &pageTables, std::span<const uint32_t> committed,
                               uint32_t laneRows, const metal::MetalBuffer &paths) const;
  // For tests: the table rows that a lane's rows of the last step read, in row order.
  [[nodiscard]] virtual std::vector<uint32_t> verifyTableRows(const ops::LaneRows &rows) const;

protected:
  // The table that the rows' embeddings are gathered from, by what this leaves in `tokens`; `written`: the host has
  // written these, else the command's work before.
  [[nodiscard]] virtual ops::EmbeddingWeights tokenTable(metal::CommandGraph &graph, metal::MetalBuffer &tokens,
                                                         uint32_t rows, ops::StepKind step, bool written) const;
  QwenTarget(const QwenTargetWeightsBase &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
             const ops::ExecutionPlans &operators);

  // What a command's layers share for one of its chunks. A family whose steps need more extends it.
  struct PrefillStep {
    metal::CommandGraph &graph;
    const QwenTargetPrefillBuffers &buffers;
    std::span<const QwenTargetPrefillSequence> sequences;
    uint32_t rows;
    std::span<const SplashKvLayer> kvLayers;
    SpilledKvReads &spilled;
    // The command's one chunk, and whether each chunk keeps its branches and its table's rows.
    bool alone = false, ownScratch = false;
    // In sequence order; the page tables have one lane table per page of a block.
    std::array<kv::ChunkedPrefillParams, ExecutionLimits::maximumBatchWidth> chunks{};
    std::vector<ops::LaneTable> pageTables{};
    // A lane table of the sequences' auxiliary states before their rows and, in a prompt chunk, after them.
    ops::LaneTable auxiliary{};
    // The sliding layers run the windowed plan instead.
    std::optional<ops::AttentionPlan> attention{};
    std::optional<ops::AttentionPlan> windowedAttention{};
    [[nodiscard]] ops::AttentionRows attentionRows(bool windowed) const {
      return {buffers.laneRows, rows, decode ? decode->tree : metal::MetalBuffer{},
              windowed ? buffers.windowedAttentionSplits : buffers.attentionSplits};
    }
    // A prompt chunk's sequences or a decode step's lanes, with the most rows any of them may hold.
    [[nodiscard]] ops::LayoutRows layoutRows() const {
      if (decode) return {decode->step.lanes, decode->step.rows, decode->step.laneCap};
      uint32_t longest = 0;
      for (const QwenTargetPrefillSequence &sequence : sequences) longest = std::max(longest, sequence.rows);
      return {static_cast<uint32_t>(sequences.size()), rows, longest};
    }
    // Read rows alone run on the GPU.
    [[nodiscard]] bool splitsFfn() const noexcept { return aneFfn && readRows.empty(); }
    // The layout of the next mixer's normalized rows, from the layer's input to its mixer.
    ops::PreparedInput mixerInput{};
    std::optional<ops::MoePlan> moe{};
    // Shared by the layer's routing, its load and its routed work.
    ops::MoeBuffers ffn{};
    ops::AneFfn *aneFfn = nullptr;
    // Where chunks take turns: the split that projects their mixers' rows, and this one's place.
    ops::AneMixers *aneMixers = nullptr;
    uint32_t chunk = 0;
    // Whether the mixer input written next goes to the Neural Engine, which reads plain rows.
    bool handsInput = false;
    // Whether the mixer's output projection goes there too, of layer `layer`: the mixer then ends with its rows.
    bool handsOutput = false;
    uint32_t layer = 0;
    uint32_t gdnLayer = 0;
    uint32_t attentionLayer = 0;
    // The layer's rows that something reads, ascending; empty for all. State writes run on every row, output on these.
    std::vector<uint32_t> readRows{};
    // Null for a prompt chunk.
    const QwenTargetDecodeBuffers *decode = nullptr;
    [[nodiscard]] uint32_t outputRows() const noexcept {
      return readRows.empty() ? rows : static_cast<uint32_t>(readRows.size());
    }
    // The rows of a sequence that do not attend: with read rows, those before the tile that holds its own.
    [[nodiscard]] uint32_t unreadRows(const QwenTargetPrefillSequence &sequence) const noexcept {
      return readRows.empty() ? 0 : kv::rowsBeforeLastTile(sequence.rows);
    }
    [[nodiscard]] std::span<const kv::ChunkedPrefillParams> attentionSequences() const noexcept {
      return std::span(chunks).first(sequences.size());
    }
  };

  // The projection is added to `residual` when given.
  struct BlockOutput final {
    metal::MetalBuffer rows;
    metal::MetalBuffer residual;
  };

  template <class Step = PrefillStep>
  [[nodiscard]] std::vector<Step> prefillSteps(metal::CommandGraph &graph,
                                               std::span<const QwenTargetPrefillChunk> chunks,
                                               const kv::PageStorage &kv, SpilledKvReads &spilled,
                                               QwenPrefillLayers layers, ops::AneSplit *aneSplit) const {
    ops::AneSplit *const split = splitOf(chunks, layers, aneSplit);
    requirePrefill(chunks, kv, layers);
    std::vector<Step> steps;
    steps.reserve(chunks.size());
    for (const QwenTargetPrefillChunk &chunk : chunks)
      steps.push_back(Step{prefillStep(graph, chunk, kv, spilled, split ? split->ffn() : nullptr)});
    for (Step &step : steps) {
      step.alone = steps.size() == 1;
      step.aneMixers = split ? split->mixers() : nullptr;
      step.chunk = static_cast<uint32_t>(&step - steps.data());
      // Chunks that take turns end each with nothing pending in the branches they share.
      step.ownScratch = step.alone || step.aneMixers || geometry_.joinsExperts();
    }
    return steps;
  }
  // Runs of the expert passes share scratch, so each ends before the next; streamed experts load once for all. A family
  // whose addPrefillLayer ends at the experts' input adds the rest of the layer that waits for none of them in
  // addPrefillBeside(step, index), which runs beside their load, and beside the experts too where a writing step
  // pairsExperts(step, index).
  template <class Step, class Layers>
  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefillLayers(std::span<Step> steps, const Layers &layers,
                                                                 QwenPrefillLayers range) const {
    if (!range.first)
      for (Step &step : steps) layers.addPrefillBegin(step);
    for (Step &step : steps) {
      step.attentionLayer = geometry_.attentionLayersBefore(range.first);
      step.gdnLayer = range.first - step.attentionLayer;
    }
    if (ops::AneMixers *const mixers = steps.front().aneMixers) {
      if constexpr (requires { layers.addPrefillMixerRows(steps.front(), 0u); })
        if (steps.size() > 2) return addStaggeredLayers(steps, layers, range, *mixers);
      return addOverlappedLayers(steps, layers, range, *mixers);
    }
    // A full chunk's rows and the next's lie one after another in every tensor the expert passes bind.
    std::vector<Step> joined;
    std::vector<size_t> ends;
    for (size_t at = 0; geometry_.joinsExperts() && steps.size() > 1 && at < steps.size(); at = ends.back()) {
      Step &run = joined.emplace_back(steps[at]);
      ends.push_back(at + 1);
      if (run.rows != ExecutionLimits::prefillTokenBudget || at + 1 == steps.size()) continue;
      run.rows += steps[at + 1].rows;
      run.moe = operators_.moe(geometry_.moeShape(), geometry_.moeRouterFormat, run.rows, ops::StepKind::Prefill);
      ++ends.back();
    }
    // A split FFN joins before its step's next mixer, so that the Neural Engine runs beside the other step's layer.
    auto *const split = steps.front().aneFfn;
    const auto endLayer = [&](size_t at, uint32_t index) {
      if (split) split->join(steps[at].graph, static_cast<uint32_t>(at));
      layers.addPrefillLayerEnd(steps[at], index);
    };
    for (uint32_t index = range.first; index < range.end; ++index) {
      const uint32_t attentionLayer = steps.front().attentionLayer;
      for (size_t at = 0; at < steps.size(); ++at) {
        if (split && index > range.first) endLayer(at, index - 1);
        layers.addPrefillMixerInput(steps[at], index);
        layers.addPrefillLayer(steps[at], index);
      }
      const ops::BlockMoeWeights *ffn = layers.moe(index);
      const bool joins = !joined.empty() && joined.size() < steps.size() && ffn && !ffn->sharedLora &&
                         std::ranges::all_of(steps, [](const Step &step) { return step.readRows.empty(); });
      const std::span<Step> runs = joins ? std::span<Step>(joined) : steps;
      bool pairs = false;
      if constexpr (requires { layers.pairsExperts(steps.front(), index); })
        pairs = layers.pairsExperts(steps.front(), index);
      metal::CommandGraph &graph = steps.front().graph;
      std::vector<ops::MoeLoadPart> parts;
      const auto route = [&] {
        for (size_t run = 0; ffn && run < runs.size(); ++run) {
          if (joins) runs[run].ffn = steps[run ? ends[run - 1] : 0].ffn;
          ops::MoE::addRouting(runs[run].graph, runs[run].ffn, *ffn, *runs[run].moe);
          parts.push_back({&runs[run].ffn, &*runs[run].moe});
        }
      };
      const auto endMixers = [&] {
        if (steps.front().attentionLayer != attentionLayer)
          steps.front().spilled.layerEnd(steps.front().graph, attentionLayer);
      };
      std::vector<std::function<void()>> beside;
      if constexpr (requires { layers.addPrefillBeside(steps.front(), index); })
        for (Step &step : steps)
          beside.push_back([&] {
            layers.addPrefillBeside(step, index);
            if (&step == &steps.back()) endMixers();
          });
      else endMixers();
      const bool streams = ffn && ffn->loads();
      if (streams)
        beside.push_back(
            [&] { ops::MoE::addResident(runs.front().graph, runs.front().ffn, *ffn, *runs.front().moe); });
      const std::function<void()> together = [&] {
        if (pairs && streams) return graph.pair(beside.back(), beside.front());
        for (const auto &add : beside) add();
      };
      // Neither the routing nor the mixer reads the experts' input, which addPrefillLayer's last pass writes.
      if (pairs && !streams) {
        graph.beside([&] {
          graph.pair([&] { route(), layers.addPrefillExperts(steps.front(), index); }, together);
        });
        endLayer(0, index);
        continue;
      }
      if (pairs) graph.beside(route);
      else route();
      // One chunk's load mostly reads all it lacks in its first round.
      if (streams)
        ffn->stream->addLoad(graph, parts, ffn->streamBlock,
                             steps.size() > 1 ? std::span<const std::function<void()>>(beside)
                                              : std::span(&together, 1));
      else together();
      for (size_t run = 0, at = 0; run < runs.size(); ++run) {
        if (streams && run) ops::MoE::addResident(runs[run].graph, runs[run].ffn, *ffn, *runs[run].moe);
        if (ffn) layers.addPrefillExperts(runs[run], index);
        for (const size_t end = joins ? ends[run] : run + 1; !split && at < end; ++at) endLayer(at, index);
      }
    }
    for (size_t at = 0; split && at < steps.size(); ++at) endLayer(at, range.end - 1);
    std::vector<metal::MetalBuffer> outputs;
    if (range.end != geometry_.layers) return outputs;
    outputs.reserve(steps.size());
    for (Step &step : steps) {
      requireLayerPartition(step.gdnLayer, step.attentionLayer);
      outputs.push_back(layers.addPrefillEnd(step));
    }
    return outputs;
  }
  // Two chunks run a layer in turns, the first ahead, as the second scans and attends from the state and the K/V it
  // leaves there. A turn ends with the next mixer's input, which the Neural Engine projects during the other's turn;
  // the first layer's stays on the GPU, which would only wait for it. A turn leaves nothing in the scratch the chunks
  // share: it takes its layer's input and, after the last layer, its output too.
  template <class Step, class Layers>
  [[nodiscard]] std::vector<metal::MetalBuffer> addOverlappedLayers(std::span<Step> steps, const Layers &layers,
                                                                    QwenPrefillLayers range,
                                                                    ops::AneMixers &mixers) const {
    std::vector<metal::MetalBuffer> outputs;
    for (uint32_t index = range.first; index < range.end; ++index)
      for (Step &step : steps) {
        if (index == range.first) {
          step.handsInput = false;
          layers.addPrefillMixerInput(step, index);
        }
        layers.addPrefillLayer(step, index);
        if (const ops::BlockMoeWeights *ffn = layers.moe(index)) {
          ops::MoE::addRouting(step.graph, step.ffn, *ffn, *step.moe);
          layers.addPrefillExperts(step, index);
        }
        layers.addPrefillLayerEnd(step, index);
        if (index + 1 < range.end) {
          step.handsInput = true;
          layers.addPrefillMixerInput(step, index + 1);
          mixers.hand(step.graph, index + 1, step.chunk, step.buffers.normalized, step.rows);
        } else if (range.end == geometry_.layers) {
          requireLayerPartition(step.gdnLayer, step.attentionLayer);
          outputs.push_back(layers.addPrefillEnd(step));
        }
      }
    return outputs;
  }
  // With the output projections there too a layer runs in two parts, up to its mixer's output projection and from there
  // to the next mixer's input. Each chunk's first part is followed by the second part of the chunk before, so that the
  // GPU has a part of another chunk to run beside each projection. The chunks' first parts of a layer keep their order,
  // as each scans and attends from what the one before left. No part leaves anything in the scratch the chunks share.
  template <class Step, class Layers>
  [[nodiscard]] std::vector<metal::MetalBuffer> addStaggeredLayers(std::span<Step> steps, const Layers &layers,
                                                                   QwenPrefillLayers range,
                                                                   ops::AneMixers &mixers) const {
    std::vector<metal::MetalBuffer> outputs(range.end == geometry_.layers ? steps.size() : 0);
    // The second part, which begins by taking the mixer's output where the first handed it over.
    const auto end = [&](Step &step, uint32_t index) {
      layers.addPrefillFfnInput(step, index);
      if (const ops::BlockMoeWeights *ffn = layers.moe(index)) {
        ops::MoE::addRouting(step.graph, step.ffn, *ffn, *step.moe);
        layers.addPrefillExperts(step, index);
      }
      layers.addPrefillLayerEnd(step, index);
      if (index + 1 < range.end) {
        step.handsInput = true;
        layers.addPrefillMixerInput(step, index + 1);
        mixers.hand(step.graph, index + 1, step.chunk, step.buffers.normalized, step.rows);
      } else if (range.end == geometry_.layers) {
        requireLayerPartition(step.gdnLayer, step.attentionLayer);
        outputs[step.chunk] = layers.addPrefillEnd(step);
      }
    };
    // The first layer's inputs: the GPU has nothing else to run beside the first two chunks', so those stay on it.
    for (Step &step : steps) {
      step.handsInput = step.chunk > 1;
      layers.addPrefillMixerInput(step, range.first);
      if (step.handsInput) mixers.hand(step.graph, range.first, step.chunk, step.buffers.normalized, step.rows);
    }
    Step *before = nullptr;
    uint32_t beforeLayer = 0;
    for (uint32_t index = range.first; index < range.end; ++index)
      for (Step &step : steps) {
        // The last layer may compute few rows alone, so its turns stay whole.
        step.handsOutput = index + 1 < range.end;
        step.layer = index;
        layers.addPrefillMixerRows(step, index);
        if (!step.handsOutput) end(step, index);
        if (before) end(*before, beforeLayer);
        before = step.handsOutput ? &step : nullptr;
        beforeLayer = index;
      }
    return outputs;
  }
  // Throws unless the shared attention compiles the geometry's heads, KV layout, output gate and RoPE.
  void requireSharedAttention() const;
  // Throws unless the family's drafts read what the target captures and embeds for them.
  void requireDraftRows(DraftReads reads, bool normedTokens) const;
  // Call after prefillSteps and before the step's layers.
  void planAttention(PrefillStep &step) const;
  // Writes the layer's placements into `histories` and returns their page tables, not the step's where K/V is spilled.
  [[nodiscard]] ops::LaneTable addPrefillHistories(PrefillStep &step, uint32_t layer,
                                                   std::span<ops::AttentionHistory> histories,
                                                   std::span<const ops::AttentionBlocks> blocks) const;
  template <class Layer> void requireLayers(std::span<const Layer> layers) const {
    requireLayers(layers.size(), static_cast<size_t>(std::ranges::count_if(layers, [](const Layer &layer) {
                    return std::holds_alternative<QwenAttentionWeights>(layer.mixer);
                  })));
  }
  void requireLayers(size_t layers, size_t attentionLayers) const;
  void requireLayerPartition(uint32_t gdnLayers, uint32_t attentionLayers) const;

  // A family whose mixers' inputs the Neural Engine may project writes them here, ahead of their layer.
  void addPrefillMixerInput(PrefillStep &, uint32_t) const {}
  // The layout in which the step reads the next mixer's input rows.
  [[nodiscard]] ops::LinearInput mixerInput(const PrefillStep &step, const ops::Projection &projection) const;
  // A mixer's input projection of the normalized rows, from the Neural Engine where the step handed them over.
  void addMixerProjection(PrefillStep &step, const ops::Projection &projection, ops::PreparedInput normalized,
                          const metal::MetalBuffer &projected) const;
  // Hands the mixer's rows over for its output projection, of which the GPU computes the columns the Neural Engine
  // leaves it; takeMixerOutput() writes the others.
  void handMixerOutput(PrefillStep &step, const metal::MetalBuffer &rows, const BlockOutput &output) const;
  // Writes the mixer's output rows where the Neural Engine projects them.
  void takeMixerOutput(PrefillStep &step, const metal::MetalBuffer &output,
                       const metal::MetalBuffer &residual = {}) const {
    if (step.aneMixers && step.aneMixers->handed(step.chunk, ops::AneMixers::Side::Output))
      step.aneMixers->take(step.graph, step.chunk, output, ops::AneMixers::Side::Output, residual);
  }
  // `normalized` must have the input projection's layout; `blocks` holds one list per sequence.
  void addPrefillMixer(PrefillStep &step, const QwenGdnWeights &mixer, ops::PreparedInput normalized,
                       BlockOutput output) const;
  void addPrefillMixer(PrefillStep &step, const QwenAttentionWeights &mixer, ops::PreparedInput normalized,
                       BlockOutput output, std::span<const ops::AttentionBlocks> blocks = {}) const;
  // The states a prompt sequence caches of its recurrent layer `layer`, inside its rows and at their end.
  [[nodiscard]] static std::vector<ops::GdnPrefillCapture> recurrentCaptures(const QwenTargetPrefillSequence &sequence,
                                                                             uint32_t layer);
  // The FFNs of a layer whose residual is one row of hiddenSize values: output = residual + FFN(norm(residual)).
  void addPrefillDenseFfn(PrefillStep &step, uint32_t index, const ops::NormWeights &norm,
                          ops::SwiGluProjections ffn, metal::MetalBuffer residual, metal::MetalBuffer output) const;
  // Adds the post-normed output to `stream` in place; returns the next sublayer's norm where the GPU writes it too.
  std::optional<ops::PreparedInput> addPrefillPostNormedFfn(PrefillStep &step, uint32_t index,
                                                            ops::SwiGluProjections ffn, ops::PreparedInput normalized,
                                                            metal::MetalBuffer stream,
                                                            const ops::PostNorm &postNorm) const;
  // Plain rows where the Neural Engine's split takes the FFN.
  [[nodiscard]] ops::LinearInput denseFfnInput(const PrefillStep &step, ops::SwiGluProjections ffn) const;
  void addPrefillMoeInput(PrefillStep &step, const ops::NormWeights &norm, metal::MetalBuffer residual,
                          metal::MetalBuffer output) const;
  void addNormalizedHead(metal::CommandGraph &graph, const ops::Linear &linear, const ops::NormWeights &finalNorm,
                         metal::MetalBuffer hidden, metal::MetalBuffer finalHidden, metal::MetalBuffer logits,
                         uint32_t rows, ops::LinearScratch scratch, const ops::HeadRanks &ranks = {}) const;
  void addHead(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
               metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
               ops::PreparedInput prepared, const ops::HeadRanks &ranks = {}) const;
  [[nodiscard]] const ops::Linear &linear(const PrefillStep &step) const noexcept {
    return step.decode ? operators_.decodeLinear() : operators_.linear();
  }
  void addCapture(metal::CommandGraph &graph, uint32_t slot, metal::MetalBuffer output, uint32_t sourceRow,
                  metal::MetalBuffer captured, uint32_t destinationRow, uint32_t rows) const;
  // The last layer outputs each sequence's last row alone, unless its output is to be `whole`.
  void planOutputRows(PrefillStep &step, uint32_t index, bool whole) const;
  // Where only an attention layer gathers its read rows, and the draft may read any of a layer it captures.
  void planOutputRows(PrefillStep &step, uint32_t index) const {
    planOutputRows(step, index, !geometry_.isFullAttentionLayer(index) || geometry_.captureSlot(index));
  }
  // Gathers the read rows into `gathered`, by default the normalized rows, which the input projection has read.
  [[nodiscard]] metal::MetalBuffer addReadResidual(const PrefillStep &step, metal::MetalBuffer rows,
                                                   metal::MetalBuffer gathered = {}) const;
  // Moves the read rows to the front, and addReadRows moves them back; both may work in place.
  void addReadGather(const PrefillStep &step, const metal::MetalBuffer &rows, const metal::MetalBuffer &gathered,
                     uint32_t width, ops::FloatOutput element) const;
  void addReadRows(const PrefillStep &step, const metal::MetalBuffer &compact, const metal::MetalBuffer &output) const;
  // `rows` are what the family's drafts read at `id` (DraftReads).
  void addDraftCapture(const PrefillStep &step, uint32_t id, metal::MetalBuffer rows) const;
  // Calls capture(slot, source row, destination row, rows).
  template <class Capture> void forEachPrefillCapture(const PrefillStep &step, uint32_t index, Capture capture) const {
    if (const auto slot = geometry_.captureSlot(index))
      for (const QwenTargetPrefillSequence &sequence : step.sequences)
        for (const QwenTargetPrefillCapture &c : sequence.captures)
          capture(*slot, c.sourceStart, c.destinationStart, c.rows);
  }
  template <class T>
  [[nodiscard]] metal::MetalBuffer rowsOf(const metal::MetalBuffer &buffer, uint32_t begin, uint32_t count,
                                          uint32_t width) const {
    return backend_.view(buffer, uint64_t{begin} * width * sizeof(T), uint64_t{count} * width * sizeof(T));
  }

  const QwenTargetWeightsBase &weightsBase_;
  QwenTargetGeometry geometry_;
  metal::MetalBackend &backend_;
  const ops::ExecutionPlans &operators_;

private:
  void requirePrefill(std::span<const QwenTargetPrefillChunk> chunks, const kv::PageStorage &kv,
                      QwenPrefillLayers layers) const;
  // Null where the split does not take the command of `chunks`.
  [[nodiscard]] ops::AneSplit *splitOf(std::span<const QwenTargetPrefillChunk> chunks, QwenPrefillLayers layers,
                                       ops::AneSplit *aneSplit) const;
  [[nodiscard]] PrefillStep prefillStep(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk,
                                        const kv::PageStorage &kv, SpilledKvReads &spilled,
                                        ops::AneFfn *aneFfn) const;
};

// `prefillChunks` is the most chunks of a prefill command.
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
// Overloaded by a family with an attention operator of its own.
template <class Layout>
[[nodiscard]] ops::AttentionWorkspace qwenTargetAttentionWorkspace(const Layout &, const ops::ExecutionPlans &operators,
                                                                   const QwenTargetGeometry &geometry,
                                                                   ops::StepKind step) {
  return step == ops::StepKind::Decode
             ? operators.stepAttentionWorkspace(geometry.attentionQueryHeads, geometry.kvLayout, geometry.lanes)
             : operators.sequenceAttentionWorkspace(geometry.attentionQueryHeads, geometry.kvLayout);
}

} // namespace splash::model

#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/MoE.h"
#include "metal/abi/MoeFewRoutes.h"
#include "metal/abi/Trellis.h"
#include "ops/LaneRows.hpp"
#include "ops/Linear.hpp"
#include "ops/ShortConvolution.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace splash::ops {

class FixedShapes;

// Both select by score, the lower expert id among equals. SigmoidNormalized weighs by sigmoid(score)
// over the selected experts' sum plus 1e-20, in fp32. SqrtSoftplusNormalized (DeepSeek-V4.1's) is always biased: it
// takes sqrt(softplus(score)) where the biased sigmoid takes the sigmoid, to rank and to weigh.
enum class MoeRouter : uint8_t { Softmax, SigmoidNormalized, SqrtSoftplusNormalized };
// SwiGlu: down(silu(gate x) * up x). ClampedSquare: down(relu(16 tanh(up x / 16))^2), an expert without a gate.
enum class ExpertActivation : uint8_t { SwiGlu, ClampedSquare };

// The routings the MoE kernels compile (kernels/shared/moe.metal, moe_gguf.metal). slicesSuffix names
// the grouping's and the expert passes' kernels, activationSuffix the gate/up pass's.
struct CompiledMoeRouting final {
  MoeRouter router;
  uint32_t sharedSlices;
  bool sharedGate;
  uint32_t maximumExperts;
  std::string_view selectSuffix;
  std::string_view slicesSuffix;
  bool selectionBias = false;
  uint32_t gateSoftcap = 0;
  uint32_t upSoftcap = 0;
  std::string_view activationSuffix = "";
  ExpertActivation activation = ExpertActivation::SwiGlu;
  uint32_t swigluLimit = 0;
};
inline constexpr std::array kCompiledMoeRoutings{
    CompiledMoeRouting{MoeRouter::Softmax, 1, true, SPLASH_MOE_WIDE_EXPERT_SLOTS, "", ""},
    // Flint's: the shared expert is twice the routed experts' width.
    CompiledMoeRouting{MoeRouter::SigmoidNormalized, 2, false, SPLASH_MOE_EXPERT_SLOTS, "_sigmoid_s2", "_s2"},
    CompiledMoeRouting{MoeRouter::SigmoidNormalized, 0, false, SPLASH_MOE_EXPERT_SLOTS, "_sigmoid_biased_s0", "_s0",
                       true, 4, 25, "_softcap4_25"},
    CompiledMoeRouting{MoeRouter::SigmoidNormalized, 0, false, SPLASH_MOE_WIDE_EXPERT_SLOTS, "_sigmoid_biased_s0",
                       "_s0", true, 0, 0, "_relu2c16", ExpertActivation::ClampedSquare},
    // DeepSeek-V4.1's: an ungated shared expert of the routed experts' width, and SwiGLUs clamped at 10.
    CompiledMoeRouting{MoeRouter::SqrtSoftplusNormalized, 1, false, SPLASH_MOE_WIDE_EXPERT_SLOTS,
                       "_sqrtsoftplus_biased_s1", "", true, 0, 0, "_clamp10", ExpertActivation::SwiGlu, 10},
};

static_assert(std::ranges::all_of(kCompiledMoeRoutings,
                                  [](const CompiledMoeRouting &compiled) {
                                    return compiled.router == MoeRouter::SqrtSoftplusNormalized
                                               ? compiled.selectionBias && !compiled.sharedGate
                                               : !compiled.selectionBias ||
                                                     (compiled.router == MoeRouter::SigmoidNormalized &&
                                                      !compiled.sharedSlices && !compiled.sharedGate);
                                  }),
              "a biased selection is a sigmoid router's without a shared expert, or a sqrt-softplus router's");

// Shared slice s is expert id experts + s, which every row visits; the shared expert is the slices'
// sum. With sharedGate a slice's weight is the sigmoid of the row times the scalar gate, else 1.
struct MoeShape final {
  uint32_t hiddenSize = 0;  // the experts' width
  uint32_t experts = 0;
  uint32_t expertsPerToken = 0;
  uint32_t expertIntermediateSize = 0;
  MoeRouter router = MoeRouter::Softmax;
  // The SwiGLU clamp of every expert: up to [-limit, limit] and the gate to at most limit before silu(gate) * up
  // (DeepSeek-V4.1's 10); 0 for none.
  float swigluLimit = 0.0f;
  uint32_t sharedSlices = 1;
  bool sharedGate = true;
  // The average routes an expert from which a chunk's int8 passes pay, 0 where none may run (moeInt8Routes).
  uint32_t int8Routes = 0;
  // Every block's experts are ungated and their down pass takes int8 rows, so that a chunk's int8 passes keep codes
  // between them.
  bool codedIntermediate = false;
  // Most routed expert tensors decode by grid lookups (moeGridLookupExperts).
  bool gridLookupExperts = false;
  // Ranks by sigmoid(score) plus the expert's bias and scales the weights by routedScale, else 1.
  bool selectionBias = false;
  float routedScale = 1.0f;
  // Of the SwiGLU's gate factor and up value; 0 for silu(gate) * up.
  uint32_t gateSoftcap = 0;
  uint32_t upSoftcap = 0;
  // In at least one layer.
  bool trellisExperts = false;
  // Zero for hiddenSize.
  uint32_t routerInputSize = 0;
  ExpertActivation activation = ExpertActivation::SwiGlu;

  [[nodiscard]] constexpr bool valid() const noexcept {
    // The intermediate width fills 64-column tiles.
    return hiddenSize && hiddenSize % 256 == 0 && experts && expertsPerToken && expertsPerToken <= experts &&
           expertIntermediateSize && expertIntermediateSize % 64 == 0 && compiledRouting() &&
           (selectionBias || routedScale == 1.0f);
  }
  [[nodiscard]] constexpr const CompiledMoeRouting *compiledRouting() const noexcept {
    for (const CompiledMoeRouting &compiled : kCompiledMoeRoutings)
      if (compiled.router == router && compiled.sharedSlices == sharedSlices && compiled.sharedGate == sharedGate &&
          compiled.selectionBias == selectionBias && compiled.gateSoftcap == gateSoftcap &&
          compiled.upSoftcap == upSoftcap && compiled.activation == activation &&
          float(compiled.swigluLimit) == swigluLimit &&
          experts <= compiled.maximumExperts)
        return &compiled;
    return nullptr;
  }
  // Scores per row of the select and group kernels that route the block (metal/abi/MoE.h).
  [[nodiscard]] constexpr uint32_t routerWidth() const noexcept {
    return experts > SPLASH_MOE_EXPERT_SLOTS ? SPLASH_MOE_WIDE_EXPERT_SLOTS : SPLASH_MOE_EXPERT_SLOTS;
  }
  [[nodiscard]] constexpr uint32_t routesPerToken() const noexcept {
    return expertsPerToken + sharedSlices;
  }
  [[nodiscard]] constexpr uint32_t routerInputs() const noexcept {
    return routerInputSize ? routerInputSize : hiddenSize;
  }
  // An ungated block's BlockMoeWeights::gate is empty.
  [[nodiscard]] constexpr bool gated() const noexcept { return activation == ExpertActivation::SwiGlu; }
  // Its passes' rows are whole blocks of the int8 passes without a gate, and no more than those hold.
  [[nodiscard]] constexpr bool wholeInt8Blocks() const noexcept {
    return hiddenSize % MOE_INT8_BLOCK == 0 && expertIntermediateSize % MOE_INT8_BLOCK == 0 &&
           hiddenSize <= MOE_INT8_MOST_INPUTS && expertIntermediateSize <= MOE_INT8_MOST_INPUTS;
  }
  bool operator==(const MoeShape &) const = default;
};

// routed: slots * N rows of K inputs. shared: slice s's rows are s * N on, or a down's column
// window s, in a format of their own.
struct BlockExpertProjection final {
  QuantizedSegment routed;
  QuantizedSegment shared;
};

// Slot s < floorSlots is slot s of chunk 0, any other slot (s - floorSlots) % chunkSlots of chunk
// 1 + (s - floorSlots) / chunkSlots; slot l's planes start at row l * N of its chunk's regions.
class ExpertChunks final {
public:
  ExpertChunks() = default;
  // Throws unless the planes, MOE_EXPERT_CHUNK_ADDRESSES views a chunk, hold `slots` slots of the
  // segments. A format without plane1 has its meta view in plane1's entry. The last planes hold `guests` slots more,
  // in chunks of chunkSlots, for experts that one load's passes alone read. With slotBytes (a store's uniform slots,
  // GGUF planes alone), local slot l's planes start l * slotBytes bytes into each view.
  [[nodiscard]] static ExpertChunks of(std::vector<metal::MetalBuffer> planes, uint32_t floorSlots,
                                       uint32_t chunkSlots, uint32_t slots, const QuantizedSegment &gate,
                                       const QuantizedSegment &up, const QuantizedSegment &down, uint32_t guests = 0,
                                       uint64_t slotBytes = 0);
  static constexpr uint32_t kMostGuestChunks = 8;

  // The live chunks' alone; null for a default value.
  [[nodiscard]] const std::shared_ptr<const std::vector<metal::MetalBuffer>> &planes() const noexcept {
    static const std::shared_ptr<const std::vector<metal::MetalBuffer>> none;
    return live_ ? live_->planes[liveChunks() - 1] : none;
  }
  // The live chunks' and then the guests', whose first slot is firstGuest() while these chunks live: what a load writes
  // and the passes over what it brought read.
  [[nodiscard]] const std::shared_ptr<const std::vector<metal::MetalBuffer>> &loadPlanes() const noexcept {
    return live_ ? live_->loadPlanes[liveChunks() - 1] : planes();
  }
  [[nodiscard]] uint32_t firstGuest() const noexcept { return floorSlots_ + (liveChunks() - 1) * chunkSlots_; }
  [[nodiscard]] uint32_t floorSlots() const noexcept { return floorSlots_; }
  [[nodiscard]] uint32_t chunkSlots() const noexcept { return chunkSlots_; }
  // The bytes between consecutive slots of a view, zero for rows in order.
  [[nodiscard]] uint32_t slotBytes() const noexcept { return slotBytes_; }
  [[nodiscard]] bool empty() const noexcept { return !live_; }
  [[nodiscard]] uint32_t chunks() const noexcept { return live_ ? static_cast<uint32_t>(live_->planes.size()) : 0; }
  [[nodiscard]] uint32_t liveChunks() const noexcept {
    return live_ ? live_->count.load(std::memory_order_acquire) : 0;
  }
  // Between commands, once no slot in use lies past the first `chunks` chunks; every copy then names
  // those alone. Throws std::invalid_argument unless 1 to chunks().
  void keep(uint32_t chunks);
  // Whether `of` checked the chunks for these slots and segments.
  [[nodiscard]] bool checkedFor(uint32_t slots, const QuantizedSegment &gate, const QuantizedSegment &up,
                                const QuantizedSegment &down) const noexcept;

private:
  friend struct MoE;
  struct Routed final {
    uint32_t formatId = 0;
    uint32_t outputSize = 0;
    uint32_t inputSize = 0;
    uint32_t trellisCode = 0, rotIn = 0, rotOut = 0;
    bool operator==(const Routed &) const = default;
  };
  [[nodiscard]] static Routed routedOf(const QuantizedSegment &segment) noexcept {
    return {segment.formatId, segment.outputSize, segment.inputSize, segment.trellisCode, segment.rotIn, segment.rotOut};
  }

  // Shared by every copy; planes[k - 1] holds the first k chunks' views.
  struct Live final {
    std::vector<std::shared_ptr<const std::vector<metal::MetalBuffer>>> planes, loadPlanes;
    std::atomic<uint32_t> count = 0;
  };
  std::shared_ptr<Live> live_;
  uint32_t floorSlots_ = 0;
  uint32_t chunkSlots_ = 0;
  uint32_t slots_ = 0;
  uint32_t slotBytes_ = 0;
  std::array<Routed, 3> routed_{}; // gate, up, down
};

struct MoeScratch;
struct MoeBuffers;
class MoePlan;
class MoeExpertStream;

// A streamed block's prior for the experts it holds: a decode step's biased selection adds it to the score of each
// expert the slot table holds, from rank protectedRanks on. It trades routing accuracy for SSD reads; zero leaves the
// selection exact.
struct MoeRoutePrior final {
  float prior = 0.0f;
  uint32_t protectedRanks = 0;

  [[nodiscard]] constexpr bool active() const noexcept { return prior > 0.0f; }
  bool operator==(const MoeRoutePrior &) const = default;
};

// One sparse block's weights, which the loaded model owns.
struct BlockMoeWeights final {
  QuantizedSegment router;           // [experts][hidden]
  QuantizedSegment sharedScalarGate; // [1][hidden]
  BlockExpertProjection gate;
  BlockExpertProjection up;
  BlockExpertProjection down;
  // F32 [3][experts]: scales of the gate, up and down products, applied before rounding.
  metal::MetalBuffer expertScales;
  // uint32 per expert, MOE_SLOT_ABSENT without a slot; where the block loads, only the grouping reads it.
  metal::MetalBuffer slotTable;
  uint32_t slots = 0;
  const MoeExpertStream *stream = nullptr;
  uint32_t streamBlock = 0;
  // The slots of the experts routed, which the load's host step writes for the passes after it.
  metal::MetalBuffer loadSlotTable = {};
  ExpertChunks chunks = {};
  // F32 [experts] (MoeShape::selectionBias).
  metal::MetalBuffer selectionBias = {};
  // None for a prompt chunk's selection.
  MoeRoutePrior routePrior = {};
  // Views of the shared expert for a layer whose adapter updates it.
  Projection sharedGateProjection = {}, sharedUpProjection = {}, sharedDownProjection = {};
  bool sharedLora = false;
  // Both halves of an oQh gate_up_proj share the input transform.
  bool fusedTrellisGateUp = false;
  [[nodiscard]] bool loads() const;
};
// Whether a block's passes take int8 rows: a gated one's down pass only after its gate/up pass, an ungated one's each by
// its own format.
[[nodiscard]] inline bool moeInt8Projection(const BlockExpertProjection &p) noexcept {
  return quant_moe_int8_format(p.routed.formatId) &&
         (!p.shared.outputSize || quant_moe_int8_format(p.shared.formatId));
}
[[nodiscard]] inline bool moeInt8GateUp(const BlockMoeWeights &block) noexcept {
  if (!block.gate.routed.outputSize) return quant_moe_int8_block_format(block.up.routed.formatId);
  return moeInt8Projection(block.gate) && moeInt8Projection(block.up);
}
[[nodiscard]] inline bool moeInt8Down(const BlockMoeWeights &block) noexcept {
  const BlockExpertProjection &p = block.down;
  if (!block.gate.routed.outputSize) return quant_moe_int8_block_format(p.routed.formatId);
  return moeInt8GateUp(block) && quant_moe_int8_down_format(p.routed.formatId) &&
         (!p.shared.outputSize || quant_moe_int8_down_format(p.shared.formatId));
}
// One chunk of all `slots` experts, slot e expert e.
[[nodiscard]] ExpertChunks residentExpertChunks(const BlockMoeWeights &weights);

struct MoeLoadPart final {
  const MoeBuffers *buffers = nullptr;
  const MoePlan *plan = nullptr;
};

// addLoad runs between the grouping and the expert passes: it makes the parts' experts resident and
// writes their slots. `beside` adds dispatches that run meanwhile, on experts resident before it: a function for each
// round of reads, as a round's staging empties only after its dispatches, and any others for the last.
class MoeExpertStream {
public:
  virtual ~MoeExpertStream() = default;
  virtual void addLoad(metal::CommandGraph &graph, std::span<const MoeLoadPart> parts, uint32_t block,
                       std::span<const std::function<void()>> beside = {}) const = 0;
  // Every block's experts are resident, until memory goes back between commands: one encoded now takes no loads.
  [[nodiscard]] virtual bool whole() const = 0;
};

inline bool BlockMoeWeights::loads() const { return stream && !stream->whole(); }

// Every routed expert may leave one tile partly filled; no tile is empty.
[[nodiscard]] constexpr uint32_t moeMaximumTiles(uint32_t rows, MoeShape shape,
                                                 uint32_t tileRows) noexcept {
  const uint32_t routed = rows * shape.expertsPerToken;
  return std::min(routed / tileRows + shape.experts, routed) +
         shape.sharedSlices * ((rows + tileRows - 1) / tileRows);
}

// A row per route and tileRows - 1 more, which a tile's last 16-row fragment may read; their block
// sums follow, 16-byte aligned.
[[nodiscard]] constexpr uint64_t trellisGroupedRows(MoeShape shape, uint32_t rows, uint32_t tileRows) noexcept {
  return uint64_t{rows} * shape.routesPerToken() + tileRows - 1;
}
[[nodiscard]] constexpr uint64_t trellisGroupedBytes(MoeShape shape, uint32_t rows, uint32_t tileRows) noexcept {
  const uint64_t grouped = trellisGroupedRows(shape, rows, tileRows);
  const uint32_t widest =
      shape.hiddenSize > shape.expertIntermediateSize ? shape.hiddenSize : shape.expertIntermediateSize;
  return (grouped * widest * 2 + 15) / 16 * 16 + grouped * (widest / TRELLIS_ROTATION_MIN) * sizeof(float);
}

struct MoeWorkspace final {
  uint64_t selectedExpertsBytes = 0;
  uint64_t routingWeightsBytes = 0;
  uint64_t tileDescriptorsBytes = 0;
  uint64_t tileCountBytes = 0;
  uint64_t groupedRoutesBytes = 0;
  uint64_t routeRowsBytes = 0;
  uint64_t expertSlotsBytes = 0;
  uint64_t groupedInputBytes = 0;
  uint64_t expertIntermediateBytes = 0;
  uint64_t expertOutputBytes = 0;
  uint64_t inputCodesBytes = 0;
  uint64_t inputScalesBytes = 0;
  bool operator==(const MoeWorkspace &) const = default;
};

struct MoeScratch final {
  // rows * routesPerToken() routes: expert ids and fp32 routing weights.
  metal::MetalBuffer selectedExperts;
  metal::MetalBuffer routingWeights;
  // Grouped rows are one per route, tile after tile; inputs and intermediates hold tileRows - 1 more,
  // which a last tile's matmul may read. groupedInput holds the router's scores until the gather.
  metal::MetalBuffer tileDescriptors;
  metal::MetalBuffer tileCount;
  metal::MetalBuffer groupedRoutes;
  metal::MetalBuffer routeRows;
  // uint32 per expert: the grouping's copy of a streamed block's slot table, for the passes beside its load.
  metal::MetalBuffer expertSlots;
  metal::MetalBuffer groupedInput;
  metal::MetalBuffer expertIntermediate;
  metal::MetalBuffer expertOutput;
  // By LinearInput::Int8ByRow; both empty without int8 passes.
  metal::MetalBuffer inputCodes;
  metal::MetalBuffer inputScales;
};

struct MoeScratchField final {
  metal::MetalBuffer MoeScratch::*buffer;
  uint64_t MoeWorkspace::*bytes;
  const char *name;
};
inline constexpr std::array<MoeScratchField, 12> kMoeScratchFields{{
    {&MoeScratch::selectedExperts, &MoeWorkspace::selectedExpertsBytes, "MoE selected experts"},
    {&MoeScratch::routingWeights, &MoeWorkspace::routingWeightsBytes, "MoE routing weights"},
    {&MoeScratch::tileDescriptors, &MoeWorkspace::tileDescriptorsBytes, "MoE tile descriptors"},
    {&MoeScratch::tileCount, &MoeWorkspace::tileCountBytes, "MoE tile count"},
    {&MoeScratch::groupedRoutes, &MoeWorkspace::groupedRoutesBytes, "MoE grouped routes"},
    {&MoeScratch::routeRows, &MoeWorkspace::routeRowsBytes, "MoE route rows"},
    {&MoeScratch::expertSlots, &MoeWorkspace::expertSlotsBytes, "MoE expert slots"},
    {&MoeScratch::groupedInput, &MoeWorkspace::groupedInputBytes, "MoE grouped input"},
    {&MoeScratch::expertIntermediate, &MoeWorkspace::expertIntermediateBytes, "MoE expert intermediate"},
    {&MoeScratch::expertOutput, &MoeWorkspace::expertOutputBytes, "MoE expert output"},
    {&MoeScratch::inputCodes, &MoeWorkspace::inputCodesBytes, "MoE input codes"},
    {&MoeScratch::inputScales, &MoeWorkspace::inputScalesBytes, "MoE input scales"},
}};
static_assert(sizeof(MoeWorkspace) == kMoeScratchFields.size() * sizeof(uint64_t) &&
              sizeof(MoeScratch) == kMoeScratchFields.size() * sizeof(metal::MetalBuffer),
              "every scratch buffer is in kMoeScratchFields");
inline constexpr auto kMoeWorkspaceFields = [] {
  std::array<uint64_t MoeWorkspace::*, kMoeScratchFields.size()> fields{};
  for (size_t i = 0; i < fields.size(); ++i) fields[i] = kMoeScratchFields[i].bytes;
  return fields;
}();

// Rows of a grouped tile. A row's bits are the same on every tile, but on the matrix tile for the grid lookup formats
// and for a parted down pass.
enum class MoeExpertTile : uint8_t { M8 = 8, M16 = 16, M32 = 32 };

// Column tiles a down threadgroup on the matrix tile runs in turn on a wide grid.
inline constexpr uint8_t kMoeDownColumnTiles = 4;
static_assert(256 / GGUF_TILE_COLUMNS % kMoeDownColumnTiles == 0, "whole threadgroups span the hidden size");

// The device's policy for a MoE plan, which the execution plans derive.
struct MoeConfig final {
  MoeExpertTile expertTile = MoeExpertTile::M8;
  FloatPlan router{};
  // Of a prefill chunk, each pass where its experts' formats take int8 rows (moe_int8.metal).
  bool int8Passes = false;
  // One dispatch over all tiles of a block without loads, at most MOE_CHAINED_MAX_DOWN_COLUMNS down columns.
  bool chainedPasses = false;
  // The passes stage their decoded weights in threadgroup memory.
  bool trellisStaged = false;
  // 32-row tiles run strips of 32 columns (moe_trellis_pass_w32).
  bool trellisWide = false;
  // 32-row tiles run on the matrix tile, which reads the step's rows in place.
  bool matrixTile = false;
  // Per threadgroup, each GGUF_TILE_COLUMNS wide; divides the hidden size's, 1 where the passes chain.
  uint8_t downColumnTiles = 1;
  // MOE_DOWN_PARTS simdgroups share the inputs of the down pass's columns, on the matrix tile of an ungated block.
  bool partedDown = false;
  bool operator==(const MoeConfig &) const = default;
};

class MoePlan final {
public:
  [[nodiscard]] MoeShape shape() const noexcept { return shape_; }
  [[nodiscard]] uint32_t rows() const noexcept { return rows_; }
  [[nodiscard]] MoeConfig configuration() const noexcept { return config_; }
  [[nodiscard]] uint32_t tileRows() const noexcept {
    return static_cast<uint32_t>(config_.expertTile);
  }
  [[nodiscard]] uint32_t maximumTiles() const noexcept { return maximumTiles_; }
  // The gated GGUF staged passes read a step of at most MOE_NARROW_ROWS rows in place.
  [[nodiscard]] bool narrow() const noexcept {
    return rows_ <= MOE_NARROW_ROWS && !config_.matrixTile && !shape_.trellisExperts && shape_.gated();
  }
  // The gate/up pass reads the rows through the grouped routes, and no gather runs.
  [[nodiscard]] bool readsInPlace() const noexcept { return narrow() || config_.matrixTile; }
  // A narrow step's matmul reads past its rows, and discards those sums.
  [[nodiscard]] uint32_t inputRows() const noexcept {
    return narrow() ? moe_matmul_rows(rows_, MOE_NARROW_ROWS) : rows_;
  }
  [[nodiscard]] const MoeWorkspace &workspace() const noexcept {
    return workspace_;
  }

private:
  friend struct MoE;
  MoePlan(MoeShape shape, uint32_t rows, MoeConfig config);

  MoeShape shape_;
  uint32_t rows_;
  MoeConfig config_;
  uint32_t maximumTiles_;
  MoeWorkspace workspace_;
};

struct MoeBuffers final {
  metal::MetalBuffer input;
  metal::MetalBuffer residual; // none: the output is the experts' sum alone
  metal::MetalBuffer output;
  MoeScratch scratch;
  // A decode step's lanes, a SplashLaneRows each; 0 for a prompt chunk, whose every row routes.
  uint32_t lanes = 0;
  metal::MetalBuffer laneRows;
  metal::MetalBuffer routerInput{}; // none: input
  // A decode step whose lanes' rows all lie in its first `liveRows`, and a counter, zero before and after each
  // dispatch: its routing may then take MoE::addFewRoutes. 0 and none for any other step.
  uint32_t liveRows = 0;
  metal::MetalBuffer arrivals{};
  // The records of the kernels with their shapes in their code, for a step that runs them.
  FixedShapes *fixed = nullptr;
};

// What moe_combine reads (kernels/shared/moe.metal).
struct MoeCombine final {
  metal::MetalBuffer expertOutput;
  metal::MetalBuffer routeRows;
  metal::MetalBuffer routingWeights;
  metal::MetalBuffer residual;
  MoeCombineParams params{};
};

// What MoE::addFewRoutes reads, a step's rows and lane rows (MoeBuffers) with its block's BF16 router and selection
// bias; the scratch it takes, the parts' sums (moe_few_partials fp32 values) and a counter, zero before and after; and
// what it writes, the scores in rows of SPLASH_MOE_WIDE_EXPERT_SLOTS and the selection's and the grouping's outputs
// (MoeScratch).
struct MoeFewRoutes final {
  metal::MetalBuffer input, router, selectionBias, laneRows;
  metal::MetalBuffer partials, arrivals;
  metal::MetalBuffer scores, selectedExperts, routingWeights, tileDescriptors, tileCount, groupedRoutes, routeRows;
  MoeFewRoutesParams params{};
};
struct MoE final {
  // 1 to SPLASH_PREFILL_EXPERT_ROWS rows.
  [[nodiscard]] static MoePlan plan(MoeShape shape, uint32_t rows, MoeConfig config);
  // A step is addRouting, a streamed block's load with addResident beside it, then addRouted. Steps that share a load
  // route first, then run in turn.
  static void addRouting(metal::CommandGraph &graph, const MoeBuffers &buffers,
                         const BlockMoeWeights &weights, const MoePlan &plan);
  static void addResident(metal::CommandGraph &graph, const MoeBuffers &buffers,
                          const BlockMoeWeights &weights, const MoePlan &plan);
  // The routing of a decode step of at most MOE_FEW_ROWS rows by a router of
  // MOE_FEW_EXPERTS experts over MOE_FEW_INPUTS inputs
  // (SqrtSoftplusNormalized, one ungated shared slice), in one dispatch: the
  // bits addRoutes and the verified grouping write for every row in a lane
  // and every row's shared expert. Only the first params.live rows may lie in
  // a lane; the selected experts and weights of the other rows' routed
  // routes, which no pass reads, stay unwritten. With `fixed`, one lane's one
  // row runs by moe_few_routes_fixed, which has it in its code.
  static void addFewRoutes(metal::CommandGraph &graph, const MoeFewRoutes &routes, FixedShapes *fixed = nullptr);
  // Separate steps for callers that supply a computed expert result before combining.
  static void addExpertOutputs(metal::CommandGraph &graph, const MoeBuffers &buffers,
                               const BlockMoeWeights &weights, const MoePlan &plan);
  static void addCombine(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &weights,
                         const MoePlan &plan, const ShortConvVerify *convolution = nullptr);
  static void addRouted(metal::CommandGraph &graph, const MoeBuffers &buffers,
                        const BlockMoeWeights &weights, const MoePlan &plan,
                        const ShortConvVerify *convolution = nullptr);
  // The combine and the convolution of its rows in one dispatch, at most MOE_COMBINE_CONVOLUTION_ROWS
  // a lane; convolution.buffers.input is unread, and only the tape's combined rows are written.
  static void addCombineConvolution(metal::CommandGraph &graph, const MoeCombine &combine,
                                    const ShortConvVerify &convolution);
  // scores: fp32 [rows][routerWidth()]; selected, routingWeights: [rows][routesPerToken()]. The scalar
  // gate and the bias are unread unless the shape has them. An active `prior`, which only a biased selection takes,
  // favours the experts `slotTable` holds.
  static void addRoutes(metal::CommandGraph &graph, const metal::MetalBuffer &input, const QuantizedSegment &router,
                        const QuantizedSegment &sharedScalarGate, const metal::MetalBuffer &selectionBias,
                        const metal::MetalBuffer &scores,
                        const metal::MetalBuffer &selected, const metal::MetalBuffer &routingWeights, uint32_t rows,
                        MoeShape shape, FloatPlan routerPlan, MoeRoutePrior prior = {},
                        const metal::MetalBuffer &slotTable = {});
  // Repacks job j's projection z, whose plane s is at byte sources[(3j + z) * params.source_planes + s] of
  // `staging`, into slot slots[j]. The host step before it writes sources, slots and grid.
  static void addExpertLoad(metal::CommandGraph &graph, const metal::MetalBuffer &staging,
                            const ExpertChunks &chunks, const metal::MetalBuffer &slots,
                            const metal::MetalBuffer &sources, const MoeExpertLoadParams &params, uint32_t jobs,
                            const metal::IndirectGrid &grid);
  // The threadgroups that repack one job's largest projection.
  [[nodiscard]] static uint32_t expertLoadGroups(const MoeExpertLoadParams &params) noexcept;
};

} // namespace splash::ops

#include "ops/MoE.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/MoE.h"
#include "metal/abi/TrellisMoe.h"
#include "ops/BufferExtent.hpp"
#include "ops/FixedShapes.hpp"
#include "ops/Trellis.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace splash::ops {
namespace {

using Layout = QuantizedSegment::Layout;

void requireShape(const QuantizedSegment &segment, uint64_t output, uint32_t input, Layout layout,
                  std::string_view name) {
  if (segment.layout != layout || (layout == Layout::Planes && segment.formatId >= GGUF_FMT_COUNT) ||
      segment.outputSize != output || segment.inputSize != input)
    throw std::invalid_argument(std::string(name) + " does not match the plan");
}

// The expert kernels reach the routed experts' chunks by address, where no binding's check guards them; those views
// were checked when ExpertChunks::of made them.
void validate(const BlockMoeWeights &weights, MoeShape shape) {
  const uint32_t hidden = shape.hiddenSize, intermediate = shape.expertIntermediateSize;
  requireShape(weights.router, shape.experts, shape.routerInputs(), Layout::Rows, "MoE router");
  if (shape.sharedGate) {
    requireShape(weights.sharedScalarGate, 1, hidden, Layout::Rows, "MoE shared scalar gate");
    // The select kernel reads the scalar gate's fp32 weights.
    if (weights.sharedScalarGate.formatId != QuantizedSegment::kFloat32)
      throw std::invalid_argument("the MoE shared scalar gate is not F32");
    requireBytes(weights.sharedScalarGate.plane0, uint64_t{hidden} * sizeof(float), "MoE shared scalar gate weight");
  }
  if (shape.selectionBias)
    requireBytes(weights.selectionBias, uint64_t{shape.experts} * sizeof(float), "MoE selection bias");
  requireBytes(weights.expertScales, uint64_t{3} * shape.experts * sizeof(float), "MoE expert scales");
  if (!weights.slots) throw std::invalid_argument("MoE routed experts have no slots");
  requireBytes(weights.slotTable, uint64_t{shape.experts} * sizeof(uint32_t), "MoE slot table");
  if (weights.stream)
    requireBytes(weights.loadSlotTable, uint64_t{shape.experts} * sizeof(uint32_t), "MoE load slot table");
  const bool trellis = weights.gate.routed.isTrellis();
  if (trellis && (weights.slots < shape.experts || shape.sharedSlices != 1 ||
                  shape.router != MoeRouter::Softmax || !shape.sharedGate || shape.gateSoftcap || shape.upSoftcap))
    throw std::invalid_argument("Trellis MoE requires slots for a full layer and one gated shared expert");
  const Layout layout = trellis ? Layout::Trellis : Layout::Planes;
  for (const auto &[projection, expertName, sharedName, output, input] :
       {std::tuple{&weights.gate, "MoE expert gate", "MoE shared gate", intermediate, hidden},
        std::tuple{&weights.up, "MoE expert up", "MoE shared up", intermediate, hidden},
        std::tuple{&weights.down, "MoE expert down", "MoE shared down", hidden, intermediate}}) {
    const auto &[routed, shared] = *projection;
    if (projection == &weights.gate && !shape.gated()) continue;
    requireShape(routed, uint64_t{weights.slots} * output, input, layout, expertName);
    if (!shape.sharedSlices) continue;
    requireShape(shared, uint64_t{shape.sharedSlices} * output, input, layout, sharedName);
    if (trellis) {
      requireTrellis(shared, shape.sharedSlices, sharedName);
    } else {
      requireSegmentPlanes(shared, sharedName);
    }
  }
  if (trellis) {
    // The passes rotate a grouped row once for an expert's gate and up, and a pass's rows in one rotation block
    // whatever their expert.
    const auto &[gate, up, down] = std::tie(weights.gate, weights.up, weights.down);
    if (!weights.fusedTrellisGateUp || gate.routed.trellisCode != up.routed.trellisCode ||
        gate.shared.trellisCode != up.shared.trellisCode || gate.routed.rotIn != up.routed.rotIn ||
        gate.shared.rotIn != up.shared.rotIn)
      throw std::invalid_argument("Trellis MoE gate and up take one input rotation and code an expert");
    if (gate.routed.rotIn != gate.shared.rotIn || down.routed.rotIn != down.shared.rotIn)
      throw std::invalid_argument("Trellis MoE routed and shared experts take one rotation block a pass");
    if (hidden % TRELLIS_OUTPUT_BLOCK || intermediate % TRELLIS_OUTPUT_BLOCK)
      throw std::invalid_argument("Trellis MoE experts take whole output blocks");
  }
  if (weights.chunks.empty()) throw std::invalid_argument("MoE routed experts have no chunks");
  if (!weights.chunks.checkedFor(weights.slots, weights.gate.routed, weights.up.routed, weights.down.routed))
    throw std::invalid_argument("MoE expert chunks were checked for another block");
}

MoeWorkspace workspaceFor(MoeShape shape, uint32_t rows, uint32_t tileRows, const MoeConfig &config, bool inPlace) {
  if (!shape.valid())
    throw std::invalid_argument("invalid MoE workspace shape");
  const uint64_t routes = uint64_t{rows} * shape.routesPerToken();
  const uint32_t tiles = moeMaximumTiles(rows, shape, tileRows);
  // A last tile's matmul may read up to tileRows - 1 rows past its live ones.
  const uint64_t matmulRows = routes + tileRows - 1;
  // The router's fp32 scores live in the grouped input until the gather overwrites them.
  const uint64_t scoreBytes = uint64_t{rows} * shape.routerWidth() * sizeof(float);
  // A trellis block's passes rotate their grouped rows into it, with the rows' block sums.
  const uint64_t groupedBytes = shape.trellisExperts ? trellisGroupedBytes(shape, rows, tileRows)
                                : inPlace            ? 0
                                                     : tableBytes(shape.hiddenSize, matmulRows);
  const bool int8Passes = config.int8Passes;
  // A trellis block's gate and up outputs lie side by side. An int8 intermediate, with its scales, is smaller.
  const uint64_t intermediateBytes =
      int8Passes && shape.codedIntermediate
          ? routes * (shape.expertIntermediateSize +
                      shape.expertIntermediateSize / MOE_INT8_BLOCK * sizeof(MoeInt8Block))
          : matmulRows * shape.expertIntermediateSize * (shape.trellisExperts ? 2 : 1) * sizeof(uint16_t);
  // Chained passes' counters follow the tile count.
  const uint64_t counters =
      config.chainedPasses ? uint64_t{tiles} * moe_chained_tile_words(shape.hiddenSize / GGUF_TILE_COLUMNS) * sizeof(uint32_t) : 0;
  return {routes * sizeof(uint32_t), routes * sizeof(float),
          uint64_t{tiles} * sizeof(MoeTileDescriptor), sizeof(MoeTileCount) + counters,
          routes * sizeof(uint32_t), routes * sizeof(uint32_t), uint64_t{shape.experts} * sizeof(uint32_t),
          std::max(groupedBytes, scoreBytes),
          intermediateBytes,
          routes * shape.hiddenSize * sizeof(uint16_t),
          int8Passes ? gguf_prefill_int8_table_bytes(shape.hiddenSize, rows) : 0,
          int8Passes ? gguf_prefill_int8_scale_bytes(shape.hiddenSize, rows) +
                           uint64_t{gguf_prefill_int8_row_terms(shape.hiddenSize)} * rows * 8
                     : 0};
}

const CompiledMoeRouting &compiledRouting(MoeShape shape) {
  if (const CompiledMoeRouting *compiled = shape.compiledRouting()) return *compiled;
  throw std::invalid_argument("no MoE kernel routes the shape's router, shared slices and experts");
}

std::string routingKernel(std::string name, MoeShape shape, std::string_view CompiledMoeRouting::*suffix) {
  static_assert(SPLASH_MOE_WIDE_EXPERT_SLOTS == 512, "the wide routing kernels are the _e512 instances");
  if (shape.routerWidth() == SPLASH_MOE_WIDE_EXPERT_SLOTS) name += "_e512";
  name += compiledRouting(shape).*suffix;
  return name;
}

// The formats sorted, each once and the last repeated past them, so that passes of one format set share a pipeline.
template <size_t Count>
std::array<uint32_t, Count> passFormats(std::array<uint32_t, Count> formats) {
  std::sort(formats.begin(), formats.end());
  const auto distinct = std::unique(formats.begin(), formats.end());
  std::fill(distinct, formats.end(), distinct[-1]);
  return formats;
}

// Which of the expert passes run on int8 rows.
struct Int8Runs {
  bool gateUp = false, down = false;
};
Int8Runs int8Runs(const MoePlan &plan, const BlockMoeWeights &weights) {
  if (!plan.configuration().int8Passes) return {};
  return {moeInt8GateUp(weights), moeInt8Down(weights)};
}

// What the passes over the tiles `range` (MOE_TILES_*) names launch and read.
struct PassTiles final {
  metal::IndirectGrid gateUp, down;
  std::shared_ptr<const std::vector<metal::MetalBuffer>> planes;
};
PassTiles passTiles(const MoeScratch &scratch, const BlockMoeWeights &weights, uint32_t range) {
  const auto grid = [&](size_t all, size_t resident, size_t loaded) {
    return metal::IndirectGrid{scratch.tileCount, range == MOE_TILES_LOADED     ? loaded
                                                  : range == MOE_TILES_RESIDENT ? resident
                                                                                : all};
  };
  return {grid(offsetof(MoeTileCount, gate_up_grid), offsetof(MoeTileCount, resident_gate_up_grid),
               offsetof(MoeTileCount, loaded_gate_up_grid)),
          grid(offsetof(MoeTileCount, down_grid), offsetof(MoeTileCount, resident_down_grid),
               offsetof(MoeTileCount, loaded_down_grid)),
          range == MOE_TILES_LOADED ? weights.chunks.loadPlanes() : weights.chunks.planes()};
}

// The expert passes over the tiles of `range`, the routed experts in the slots `slots` gives them.
void addExperts(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &weights,
                const metal::MetalBuffer &slots, const MoePlan &plan, const MoeGroupParams &group, uint32_t range) {
  const MoeScratch &scratch = buffers.scratch;
  const MoeShape shape = plan.shape();
  const uint32_t tiles = plan.maximumTiles();
  const std::string kernel = plan.configuration().matrixTile
                                 ? "moe_expert_gguf_matrix"
                                 : "moe_expert_gguf_m" + std::to_string(plan.tileRows());
  const std::string slices(compiledRouting(shape).slicesSuffix);
  const auto [gateUpGrid, downGrid, planes] = passTiles(scratch, weights, range);
  const uint32_t floorSlots = weights.chunks.floorSlots(), chunkSlots = weights.chunks.chunkSlots();
  const uint32_t hidden = shape.hiddenSize;
  const uint32_t intermediate = shape.expertIntermediateSize;
  // A block without a shared expert still binds buffers for its planes: the slot table stands in.
  const auto sharedOf = [&](const BlockExpertProjection &p) {
    if (shape.sharedSlices) return p;
    return BlockExpertProjection{p.routed, QuantizedSegment::planes(p.routed.formatId, 0, p.routed.inputSize, slots,
                                                                    slots, slots)};
  };
  const BlockExpertProjection gate = sharedOf(shape.gated() ? weights.gate : weights.up), up = sharedOf(weights.up),
                              down = sharedOf(weights.down);
  // One pair table where gate and up share their formats, one each otherwise.
  const bool mixed = gate.routed.formatId != up.routed.formatId || gate.shared.formatId != up.shared.formatId;
  const std::string activation(compiledRouting(shape).activationSuffix);
  const MoeGgufGateUpParams gateUpParams{hidden, intermediate, shape.experts, gate.routed.formatId,
                                         gate.shared.formatId, up.routed.formatId, up.shared.formatId,
                                         floorSlots, chunkSlots, range, plan.readsInPlace() ? plan.rows() : 0,
                                         shape.routesPerToken(), weights.chunks.slotBytes()};
  // An ungated block's, instead.
  const MoeGgufUpParams upParams{{hidden, intermediate, shape.experts, up.routed.formatId, up.routed.formatId,
                                  floorSlots, chunkSlots, range, weights.chunks.slotBytes()},
                                 shape.routesPerToken()};
  const MoeGgufExpertParams downParams{intermediate, hidden, shape.experts, down.routed.formatId,
                                       down.shared.formatId, floorSlots, chunkSlots, range,
                                       weights.chunks.slotBytes()};
  const std::array<uint32_t, 4> gateUpFormats =
      passFormats<4>({gate.routed.formatId, gate.shared.formatId, up.routed.formatId, up.shared.formatId});
  const std::array<uint32_t, 2> downFormats = passFormats<2>({down.routed.formatId, down.shared.formatId});
  // The grouping zeroed the chained passes' counters, which lie past the tile count.
  if (group.chained && range == MOE_TILES_ALL) {
    graph.add(kernel + (mixed ? "_chained_mixed" : "_chained") + slices + activation,
              {plan.readsInPlace() ? buffers.input : scratch.groupedInput, scratch.tileDescriptors, scratch.tileCount,
               gate.shared.plane0, gate.shared.plane1Slot(), gate.shared.meta,
               up.shared.plane0, up.shared.plane1Slot(), up.shared.meta,
               scratch.expertIntermediate, slots, weights.expertScales, scratch.groupedRoutes,
               down.shared.plane0, down.shared.plane1Slot(), down.shared.meta, scratch.expertOutput},
              MoeGgufChainedParams{gateUpParams, downParams, MOE_CHAINED_POLLS},
              {(uint64_t{group.gate_up_columns} + group.down_columns) * tiles, 1, 1},
              metal::IndirectGrid{scratch.tileCount, offsetof(MoeTileCount, chained_grid)},
              {GGUF_STAGED_THREADS, 1, 1});
    graph.specialize({{MOE_CONSTANT_FORMAT0, gateUpFormats[0]}, {MOE_CONSTANT_FORMAT1, gateUpFormats[1]},
                      {MOE_CONSTANT_FORMAT2, gateUpFormats[2]}, {MOE_CONSTANT_FORMAT3, gateUpFormats[3]},
                      {MOE_CONSTANT_DOWN_FORMAT0, downFormats[0]}, {MOE_CONSTANT_DOWN_FORMAT1, downFormats[1]}});
    graph.addresses(planes);
    return;
  }
  const Int8Runs int8 = int8Runs(plan, weights);
  const uint32_t routes = plan.rows() * shape.routesPerToken();
  // The passes after a load read the codes of those beside it.
  if (int8.gateUp && range != MOE_TILES_LOADED) {
    if (shape.gated())
      addGgufPrefillInt8Quantize(graph, buffers.input, scratch.inputCodes, scratch.inputScales, hidden, plan.rows(),
                                 plan.rows(), LinearInput::Int8ByRow);
    else
      graph.add("moe_int8_block_rows", {buffers.input, scratch.inputCodes, scratch.inputScales}, hidden,
                {hidden / MOE_INT8_BLOCK, plan.rows(), 1}, {32, 1, 1});
  }
  if (!shape.gated() && int8.gateUp) {
    graph.add("moe_expert_int8_" + up.routed.name() + "_up" + slices + activation,
              {scratch.inputCodes, scratch.inputScales, scratch.tileDescriptors, scratch.tileCount,
               scratch.expertIntermediate, slots, weights.expertScales, scratch.groupedRoutes},
              MoeInt8UpParams{upParams, routes, int8.down}, {group.gate_up_columns, tiles, 1}, gateUpGrid,
              {MOE_INT8_BLOCK, 1, 1});
  } else if (!shape.gated()) {
    metal::BufferList upBuffers{plan.readsInPlace() ? buffers.input : scratch.groupedInput, scratch.tileDescriptors,
                                scratch.tileCount, scratch.expertIntermediate, slots, weights.expertScales,
                                scratch.groupedRoutes};
    if (int8.down)
      graph.add(kernel + "_coded_up" + slices + activation, std::move(upBuffers),
                MoeInt8UpParams{upParams, routes, true}, {group.gate_up_columns, tiles, 1}, gateUpGrid,
                {MOE_INT8_BLOCK, 1, 1});
    else
      graph.add(kernel + "_up" + slices + activation, std::move(upBuffers), upParams, {group.gate_up_columns, tiles, 1},
                gateUpGrid, {GGUF_STAGED_THREADS, 1, 1});
  } else if (int8.gateUp) {
    graph.add("moe_expert_int8_gate_up" + slices + activation,
              {scratch.inputCodes, scratch.inputScales, scratch.tileDescriptors, scratch.tileCount,
               gate.shared.plane0, gate.shared.plane1Slot(), gate.shared.meta,
               up.shared.plane0, up.shared.plane1Slot(), up.shared.meta,
               scratch.expertIntermediate, slots, weights.expertScales, scratch.groupedRoutes},
              MoeInt8GateUpParams{gateUpParams, int8.down}, {group.gate_up_columns, tiles, 1}, gateUpGrid,
              {2 * GGUF_PREFILL_INT8_THREADS, 1, 1});
  } else {
    graph.add(kernel + (mixed ? "_gate_up_mixed" : "_gate_up") + slices + activation,
              {plan.readsInPlace() ? buffers.input : scratch.groupedInput, scratch.tileDescriptors, scratch.tileCount,
               gate.shared.plane0, gate.shared.plane1Slot(), gate.shared.meta,
               up.shared.plane0, up.shared.plane1Slot(), up.shared.meta,
               scratch.expertIntermediate, slots, weights.expertScales, scratch.groupedRoutes},
              gateUpParams, {group.gate_up_columns, tiles, 1}, gateUpGrid, {GGUF_STAGED_THREADS, 1, 1});
  }
  if (shape.gated() || !int8.gateUp)
    graph.specialize({{MOE_CONSTANT_FORMAT0, gateUpFormats[0]}, {MOE_CONSTANT_FORMAT1, gateUpFormats[1]},
                      {MOE_CONSTANT_FORMAT2, gateUpFormats[2]}, {MOE_CONSTANT_FORMAT3, gateUpFormats[3]}});
  graph.addresses(planes);
  if (!shape.gated() && int8.down) {
    graph.add("moe_expert_int8_" + down.routed.name() + "_down" + slices,
              {scratch.expertIntermediate, scratch.tileDescriptors, scratch.tileCount, scratch.expertOutput, slots,
               weights.expertScales},
              MoeInt8ExpertParams{downParams, routes}, {group.down_columns, tiles, 1}, downGrid,
              {GGUF_TILE_COLUMNS, 1, 1});
    graph.addresses(planes);
    return;
  }
  metal::BufferList downBuffers{scratch.expertIntermediate, scratch.tileDescriptors, scratch.tileCount,
                                down.shared.plane0, down.shared.plane1Slot(), down.shared.meta,
                                scratch.expertOutput, slots, weights.expertScales};
  if (plan.configuration().partedDown) {
    graph.add("moe_expert_gguf_matrix_parted_down", std::move(downBuffers), downParams,
              {group.down_columns, tiles, 1}, downGrid, {MOE_DOWN_PARTS * 32, 1, 1});
  } else if (int8.down)
    graph.add("moe_expert_int8_down" + slices, std::move(downBuffers),
              MoeInt8ExpertParams{downParams, routes}, {group.down_columns, tiles, 1}, downGrid,
              {GGUF_PREFILL_INT8_THREADS, 1, 1});
  else
    graph.add(kernel + "_down" + slices, std::move(downBuffers), downParams, {group.down_columns, tiles, 1}, downGrid,
              {GGUF_STAGED_THREADS, 1, 1});
  if (plan.configuration().matrixTile && !int8.down)
    graph.specialize({{MOE_CONSTANT_FORMAT0, downFormats[0]}, {MOE_CONSTANT_FORMAT1, downFormats[1]},
                      {MOE_CONSTANT_DOWN_COLUMN_TILES, plan.configuration().downColumnTiles}});
  else graph.specialize({{MOE_CONSTANT_FORMAT0, downFormats[0]}, {MOE_CONSTANT_FORMAT1, downFormats[1]}});
  graph.addresses(planes);
}

} // namespace

MoePlan::MoePlan(MoeShape shape, uint32_t rows, MoeConfig config)
    : shape_(shape), rows_(rows), config_(config) {
  if (config.int8Passes &&
      (!config.matrixTile || (!shape.gated() && (!shape.wholeInt8Blocks() || config.downColumnTiles != 1))))
    throw std::invalid_argument("invalid MoE int8 passes: no kernel of the plan's tiles");
  if (config.expertTile == MoeExpertTile::M16 && shape.sharedSlices != 1)
    throw std::invalid_argument("invalid MoE expert tiles: 16-row passes run one shared slice alone");
  if (config.chainedPasses &&
      (config.int8Passes || !shape.gated() ||
       (config.expertTile != MoeExpertTile::M8 && config.expertTile != MoeExpertTile::M32) ||
       shape.hiddenSize / GGUF_TILE_COLUMNS > MOE_CHAINED_MAX_DOWN_COLUMNS))
    throw std::invalid_argument("invalid MoE chained passes: no kernel of the plan's tiles");
  if (config.matrixTile && config.expertTile != MoeExpertTile::M32)
    throw std::invalid_argument("invalid MoE matrix tile: no kernel of the plan's tiles");
  if (config.downColumnTiles != 1 &&
      (!config.matrixTile || config.chainedPasses || !config.downColumnTiles ||
       shape.hiddenSize / GGUF_TILE_COLUMNS % config.downColumnTiles))
    throw std::invalid_argument("invalid MoE down threadgroups: whole column tiles, on the matrix tile alone");
  if (config.partedDown && (!config.matrixTile || config.int8Passes || config.downColumnTiles != 1 || shape.gated() ||
                            rows > MOE_PARTED_DOWN_ROWS || shape.expertIntermediateSize % (MOE_DOWN_PARTS * 256)))
    throw std::invalid_argument("invalid MoE parted down pass: no kernel of the plan's tiles");
  // Trellis passes run apart, on gathered bf16 rows in tiles of whole 16-row fragments.
  if (shape.trellisExperts && (config.expertTile == MoeExpertTile::M8 || config.int8Passes || config.chainedPasses ||
                               config.matrixTile))
    throw std::invalid_argument("invalid trellis MoE plan");
  if (config.trellisWide && (!shape.trellisExperts || config.expertTile != MoeExpertTile::M32 || config.trellisStaged))
    throw std::invalid_argument("invalid trellis MoE strips: 32-row tiles in registers alone");
  workspace_ = workspaceFor(shape, rows, tileRows(), config, readsInPlace());
  maximumTiles_ = moeMaximumTiles(rows, shape, tileRows());
}

namespace {

// Whether a prompt's combine runs the shared slices' down product: on grids of wide down threadgroups, as either needs
// enough threadgroups; not over int8 rows, nor for an adapted shared expert, whose rows come from dense projections.
bool combinesShared(const MoePlan &plan, const BlockMoeWeights &weights, const MoeBuffers &buffers) {
  const MoeConfig config = plan.configuration();
  return config.downColumnTiles > 1 && !buffers.lanes && plan.shape().sharedSlices && !weights.sharedLora &&
         !int8Runs(plan, weights).down;
}

MoeGroupParams groupParams(const MoePlan &plan, const BlockMoeWeights &weights, const MoeBuffers &buffers) {
  const MoeShape shape = plan.shape();
  const bool trellis = weights.gate.routed.isTrellis();
  const Int8Runs int8 = int8Runs(plan, weights);
  MoeGroupParams group{plan.rows(), shape.expertsPerToken, plan.tileRows(), shape.experts,
                       shape.expertIntermediateSize /
                           (shape.gated()               ? int8.gateUp ? GGUF_PREFILL_INT8_GROUP : GGUF_STAGED_COLUMNS
                            : int8.gateUp || int8.down ? MOE_INT8_BLOCK
                                                       : GGUF_TILE_COLUMNS),
                       plan.configuration().partedDown
                           ? shape.hiddenSize / GGUF_COLUMN_COLUMNS
                           : shape.hiddenSize / GGUF_TILE_COLUMNS / plan.configuration().downColumnTiles,
                       weights.loads(), buffers.lanes,
                       plan.configuration().chainedPasses && !trellis, combinesShared(plan, weights, buffers)};
  // A trellis threadgroup runs one output block of a tile; the gate and the up share a pass.
  if (trellis) {
    group.gate_up_columns = 2 * shape.expertIntermediateSize / TRELLIS_OUTPUT_BLOCK;
    group.down_columns = shape.hiddenSize / TRELLIS_OUTPUT_BLOCK;
  }
  return group;
}

// Whether a step's routing may take MoE::addFewRoutes: the step names its live rows and a counter, fits its kernels and
// one tile an expert, and the block is a resident one of DeepSeek-V4.1's routing with a BF16 router of their size.
bool fewRoutes(const MoePlan &plan, const BlockMoeWeights &weights, const MoeBuffers &buffers) {
  const MoeShape shape = plan.shape();
  const QuantizedSegment &router = weights.router;
  return buffers.lanes && buffers.liveRows && buffers.liveRows <= plan.rows() && buffers.arrivals &&
         plan.rows() <= MOE_FEW_ROWS && plan.rows() <= plan.tileRows() && !weights.stream &&
         !weights.gate.routed.isTrellis() && router.isFloat() && router.formatId == GGUF_FMT_BF16 &&
         shape.hiddenSize == MOE_FEW_INPUTS && shape.experts == MOE_FEW_EXPERTS &&
         shape.expertsPerToken <= MOE_FEW_TOP_K && shape.router == MoeRouter::SqrtSoftplusNormalized &&
         shape.selectionBias && shape.sharedSlices == 1 && !shape.sharedGate;
}

void addGather(metal::CommandGraph &graph, const MoeBuffers &buffers, const MoePlan &plan) {
  if (plan.readsInPlace()) return;
  const MoeShape shape = plan.shape();
  const MoeScratch &scratch = buffers.scratch;
  graph.add("moe_gather_rows",
            {buffers.input, scratch.groupedRoutes, scratch.tileDescriptors,
             scratch.tileCount, scratch.groupedInput},
            MoeGatherParams{shape.hiddenSize, shape.routesPerToken()},
            {plan.maximumTiles(), shape.hiddenSize / 256, 1});
}

// A trellis block's passes, as addExperts. `groupedInput` holds first the rotated input rows, then the rotated
// silu(gate) * up, each followed by its rows' block sums.
void addTrellisExperts(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &weights,
                       const metal::MetalBuffer &slots, const MoePlan &plan, uint32_t range) {
  const MoeShape shape = plan.shape();
  const MoeScratch &scratch = buffers.scratch;
  const auto [gateUpGrid, downGrid, planes] = passTiles(scratch, weights, range);
  const uint32_t tiles = plan.maximumTiles(), tileRows = plan.tileRows();
  const uint32_t floorSlots = weights.chunks.floorSlots(), chunkSlots = weights.chunks.chunkSlots();
  const uint64_t rows = trellisGroupedRows(shape, plan.rows(), tileRows);
  const auto sumsOffset = [&](uint32_t k) { return static_cast<uint32_t>((rows * k * 2 + 15) / 16 * 16); };
  const auto rotate = [&](const metal::MetalBuffer &input, const BlockExpertProjection &p, uint32_t projection,
                          uint32_t source) {
    const uint32_t k = p.routed.inputSize, block = p.routed.rotIn;
    graph.add("moe_trellis_rotate_b" + std::to_string(block),
              {input, scratch.tileDescriptors, scratch.tileCount, scratch.groupedRoutes, slots, p.shared.plane1,
               scratch.groupedInput},
              MoeTrellisRotateParams{k, p.shared.outputSize, shape.experts, floorSlots, chunkSlots, projection, range,
                                     shape.routesPerToken(), source, sumsOffset(k)},
              {k / block, tiles, tileRows}, {trellis_rotation_threads(block), 1, 1});
    graph.addresses(planes);
  };
  // `second` is the up beside the gate; the down stands in for its own.
  const bool staged = plan.configuration().trellisStaged;
  const bool wide = plan.configuration().trellisWide;
  const std::string kernel =
      std::string("moe_trellis_pass_") + (wide ? "w" : staged ? "sm" : "m") + std::to_string(tileRows);
  const auto pass = [&](const BlockExpertProjection &p, const BlockExpertProjection &second, uint32_t projection,
                        const metal::MetalBuffer &output, const metal::IndirectGrid &grid) {
    const uint32_t n = p.shared.outputSize, tensors = projection == 0 ? 2 : 1;
    graph.add(kernel,
              {scratch.groupedInput, scratch.tileDescriptors, scratch.tileCount, slots, weights.expertScales,
               p.shared.plane0, p.shared.plane1, p.shared.meta, second.shared.plane0, second.shared.plane1,
               second.shared.meta, output},
              MoeTrellisPassParams{p.routed.inputSize, n, shape.experts, p.routed.trellisCode, p.shared.trellisCode,
                                   floorSlots, chunkSlots, range, p.routed.rotIn,
                                   sumsOffset(p.routed.inputSize), projection},
              {uint64_t{tensors} * n / TRELLIS_OUTPUT_BLOCK, tiles, 1}, grid,
              {wide ? MOE_TRELLIS_WIDE_THREADS : moe_trellis_threads(tileRows, staged), 1, 1});
    const std::array<uint32_t, 3> codes =
        passFormats<3>({p.routed.trellisCode, p.shared.trellisCode, p.shared.trellisCode});
    graph.specialize(
        {{GGUF_CONSTANT_FORMAT0, codes[0]}, {GGUF_CONSTANT_FORMAT1, codes[1]}, {GGUF_CONSTANT_FORMAT2, codes[2]}});
    graph.addresses(planes);
  };
  rotate(buffers.input, weights.gate, 0, MOE_TRELLIS_GATHER);
  pass(weights.gate, weights.up, 0, scratch.expertIntermediate, gateUpGrid);
  rotate(scratch.expertIntermediate, weights.down, 2, MOE_TRELLIS_SWIGLU);
  pass(weights.down, weights.down, 2, scratch.expertOutput, downGrid);
}

} // namespace

void MoE::addCombine(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &weights,
                     const MoePlan &plan, const ShortConvVerify *convolution) {
  const MoeShape shape = plan.shape();
  const MoeScratch &scratch = buffers.scratch;
  const MoeCombineParams params{plan.rows(), shape.hiddenSize, shape.routesPerToken(),
                                buffers.residual ? 1u : 0u};
  const metal::MetalBuffer &residual = buffers.residual ? buffers.residual : scratch.expertOutput;
  if (convolution) {
    MoE::addCombineConvolution(
        graph, {scratch.expertOutput, scratch.routeRows, scratch.routingWeights, residual, params},
        *convolution);
    return;
  }
  if (combinesShared(plan, weights, buffers)) {
    const QuantizedSegment &down = weights.down.shared;
    graph.add("moe_combine_shared" + std::string(compiledRouting(shape).slicesSuffix),
              {scratch.expertOutput, scratch.routeRows, scratch.routingWeights, residual, buffers.output,
               scratch.expertIntermediate, down.plane0, down.plane1Slot(), down.meta},
              MoeCombineSharedParams{params, shape.expertIntermediateSize, down.formatId},
              {shape.hiddenSize / GGUF_TILE_COLUMNS, (plan.rows() + plan.tileRows() - 1) / plan.tileRows(), 1},
              {GGUF_STAGED_THREADS, 1, 1});
    graph.specialize({{MOE_CONSTANT_FORMAT0, down.formatId}, {MOE_CONSTANT_FORMAT1, down.formatId}});
    return;
  }
  // One simdgroup per 256 values reads 16 bytes a thread; fewer rows leave cores idle, and moe_combine is faster.
  if (plan.rows() >= 64) {
    graph.add("moe_combine_vec",
              {scratch.expertOutput, scratch.routeRows, scratch.routingWeights,
               residual, buffers.output},
              params, {plan.rows(), shape.hiddenSize / 256, 1}, {32, 1, 1});
    return;
  }
  graph.add("moe_combine",
            {scratch.expertOutput, scratch.routeRows, scratch.routingWeights,
             residual, buffers.output},
            params, {plan.rows(), shape.hiddenSize / 256, 1});
}

void MoE::addRouting(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &weights,
                     const MoePlan &plan) {
  const MoeShape shape = plan.shape();
  const uint32_t rows = plan.rows();
  validate(weights, shape);
  const MoeWorkspace &required = plan.workspace();
  const uint64_t hiddenRows = uint64_t{rows} * shape.hiddenSize * sizeof(uint16_t);
  requireBytes(buffers.input, uint64_t{plan.inputRows()} * shape.hiddenSize * sizeof(uint16_t), "MoE input");
  const metal::MetalBuffer &routerInput = buffers.routerInput ? buffers.routerInput : buffers.input;
  requireBytes(routerInput, uint64_t{rows} * shape.routerInputs() * sizeof(uint16_t), "MoE router input");
  if (buffers.residual) requireBytes(buffers.residual, hiddenRows, "MoE residual");
  requireBytes(buffers.output, hiddenRows, "MoE output");
  const MoeScratch &scratch = buffers.scratch;
  for (const MoeScratchField &field : kMoeScratchFields)
    requireBytes(scratch.*field.buffer, required.*field.bytes, field.name);
  const MoeGroupParams group = groupParams(plan, weights, buffers);
  const uint32_t lanes = group.lanes;
  if (lanes > SPLASH_MAXIMUM_BATCH_WIDTH) throw std::invalid_argument("a MoE step has more lanes than a batch");
  if (lanes) requireBytes(buffers.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "MoE lane rows");
  if (fewRoutes(plan, weights, buffers)) {
    // The parts' sums take the intermediate, which the gate/up pass writes later.
    MoE::addFewRoutes(graph, {.input = buffers.input,
                              .router = weights.router.plane0,
                              .selectionBias = weights.selectionBias,
                              .laneRows = buffers.laneRows,
                              .partials = scratch.expertIntermediate,
                              .arrivals = buffers.arrivals,
                              .scores = scratch.groupedInput,
                              .selectedExperts = scratch.selectedExperts,
                              .routingWeights = scratch.routingWeights,
                              .tileDescriptors = scratch.tileDescriptors,
                              .tileCount = scratch.tileCount,
                              .groupedRoutes = scratch.groupedRoutes,
                              .routeRows = scratch.routeRows,
                              .params = {group, buffers.liveRows, shape.routedScale}},
                      buffers.fixed);
    return;
  }
  // A decode step's selection of a streamed block takes its prior; a prompt chunk's stays exact.
  const MoeRoutePrior prior = lanes && weights.stream ? weights.routePrior : MoeRoutePrior{};
  MoE::addRoutes(graph, routerInput, weights.router, weights.sharedScalarGate, weights.selectionBias,
                 scratch.groupedInput, scratch.selectedExperts, scratch.routingWeights, rows, shape,
                 plan.configuration().router, prior, weights.slotTable);
  // The grouping writes the passes' grids too, of live tiles alone: threadgroups that return at once still cost time.
  // It puts a streamed block's absent experts last and copies the slot table into expertSlots.
  metal::BufferList grouping{scratch.selectedExperts, scratch.tileDescriptors, scratch.tileCount, scratch.groupedRoutes,
                             scratch.routeRows, weights.slotTable, scratch.expertSlots};
  if (lanes) grouping.push_back(buffers.laneRows);
  const char *kernel = lanes ? "moe_group_routes_verified" : "moe_group_routes";
  graph.add(routingKernel(kernel, shape, &CompiledMoeRouting::slicesSuffix), std::move(grouping), group,
            {1, 1, 1}, {lanes ? shape.routerWidth() : MOE_GROUP_THREADS, 1, 1});
}

// A streamed block's passes over the experts resident before its load, on the grouping's copy of their slots.
void MoE::addResident(metal::CommandGraph &graph, const MoeBuffers &buffers,
                      const BlockMoeWeights &weights, const MoePlan &plan) {
  if (!weights.stream) throw std::invalid_argument("a resident MoE block's experts run after its routing alone");
  if (weights.gate.routed.isTrellis())
    return addTrellisExperts(graph, buffers, weights, buffers.scratch.expertSlots, plan, MOE_TILES_RESIDENT);
  addGather(graph, buffers, plan);
  addExperts(graph, buffers, weights, buffers.scratch.expertSlots, plan, groupParams(plan, weights, buffers),
             MOE_TILES_RESIDENT);
}

// The experts a streamed block's load brought, after addResident; every expert of a block without loads.
void MoE::addExpertOutputs(metal::CommandGraph &graph, const MoeBuffers &buffers,
                           const BlockMoeWeights &weights, const MoePlan &plan) {
  const MoeGroupParams group = groupParams(plan, weights, buffers);
  if (weights.gate.routed.isTrellis()) {
    // The same kernels run every range, so there is no alternate to prepare.
    const bool loads = weights.loads();
    addTrellisExperts(graph, buffers, weights, loads ? weights.loadSlotTable : weights.slotTable, plan,
                      loads ? MOE_TILES_LOADED : MOE_TILES_ALL);
  } else if (weights.loads()) {
    addExperts(graph, buffers, weights, weights.loadSlotTable, plan, group, MOE_TILES_LOADED);
    // The passes of a store that has come to hold every expert.
    if (graph.preparesAlternates()) addExperts(graph, buffers, weights, weights.slotTable, plan, group, MOE_TILES_ALL);
  } else {
    addGather(graph, buffers, plan);
    addExperts(graph, buffers, weights, weights.slotTable, plan, group, MOE_TILES_ALL);
    // The passes of a store that gives a chunk back.
    if (weights.stream && graph.preparesAlternates())
      addExperts(graph, buffers, weights, weights.loadSlotTable, plan, group, MOE_TILES_LOADED);
  }
}

void MoE::addRouted(metal::CommandGraph &graph, const MoeBuffers &buffers,
                    const BlockMoeWeights &weights, const MoePlan &plan,
                    const ShortConvVerify *convolution) {
  addExpertOutputs(graph, buffers, weights, plan);
  addCombine(graph, buffers, weights, plan, convolution);
}

void MoE::addCombineConvolution(metal::CommandGraph &graph, const MoeCombine &combine,
                                const ShortConvVerify &convolution) {
  const ShortConvVerify &c = convolution;
  // A threadgroup runs one lane's rows.
  requireLayoutRows(c.rows, MOE_COMBINE_CONVOLUTION_ROWS);
  const MoeCombineParams &sums = combine.params;
  if (c.shape.channels % MOE_COMBINE_CONVOLUTION_CHANNELS || sums.hidden_size != c.shape.channels ||
      sums.rows != c.rows.rows || !sums.routes_per_row)
    throw std::invalid_argument("invalid MoE combine of a short convolution");
  const uint64_t routes = uint64_t{c.rows.rows} * sums.routes_per_row;
  requireBytes(combine.routeRows, routes * sizeof(uint32_t), "MoE combine route rows");
  requireBytes(combine.routingWeights, routes * sizeof(float), "MoE combine routing weights");
  requireBytes(combine.residual, uint64_t{c.rows.rows} * sums.hidden_size * sizeof(uint16_t), "MoE combine residual");
  const ShortConvolutionParams p =
      ShortConvolution::verifyParams(c.buffers, c.shape, c.matrices, c.state, c.layout, c.rows, c.tree, c.tape);
  graph.add("moe_combine_convolution",
            {combine.expertOutput, combine.routeRows, combine.routingWeights, combine.residual, c.buffers.taps,
             c.buffers.residual, c.buffers.output, c.layout, c.tree, c.tape},
            MoeCombineConvolutionParams{sums, p},
            {c.shape.channels / MOE_COMBINE_CONVOLUTION_CHANNELS, c.rows.sequences, 1},
            {MOE_COMBINE_CONVOLUTION_CHANNELS, c.rows.bound, 1});
  graph.addresses(c.matrices);
}

void MoE::addRoutes(metal::CommandGraph &graph, const metal::MetalBuffer &input, const QuantizedSegment &router,
                    const QuantizedSegment &sharedScalarGate, const metal::MetalBuffer &selectionBias,
                    const metal::MetalBuffer &scores, const metal::MetalBuffer &selected,
                    const metal::MetalBuffer &routingWeights, uint32_t rows, MoeShape shape, FloatPlan routerPlan,
                    MoeRoutePrior prior, const metal::MetalBuffer &slotTable) {
  // The select kernel of this width reads the fp32 scores in rows of as many expert slots.
  const uint32_t width = shape.routerWidth();
  addGgufFloat(graph, input, router, scores, rows, width, 0, FloatOutput::Float32, routerPlan);
  const MoeRouteParams route{rows, shape.routerInputs(), shape.experts, shape.expertsPerToken};
  const std::string select = routingKernel("moe_route_select_f32", shape, &CompiledMoeRouting::selectSuffix);
  if (prior.active()) {
    if (!shape.selectionBias) throw std::invalid_argument("a MoE routing prior needs a biased selection");
    if (!(prior.prior < 1.0f) || prior.protectedRanks >= shape.expertsPerToken)
      throw std::invalid_argument("a MoE routing prior is below 1 and protects fewer ranks than the routing takes");
    requireBytes(slotTable, uint64_t{shape.experts} * sizeof(uint32_t), "MoE prior slot table");
    graph.add(select + "_prior", {scores, selectionBias, slotTable, selected, routingWeights},
              MoePriorRouteParams{{route, shape.routedScale}, prior.prior, prior.protectedRanks}, {rows, 1, 1},
              {width, 1, 1});
    return;
  }
  if (shape.selectionBias) {
    graph.add(select, {scores, selectionBias, selected, routingWeights}, MoeBiasedRouteParams{route, shape.routedScale},
              {rows, 1, 1}, {width, 1, 1});
    return;
  }
  metal::BufferList bindings{scores};
  if (shape.sharedGate) bindings.insert(bindings.end(), {input, sharedScalarGate.plane0});
  bindings.insert(bindings.end(), {selected, routingWeights});
  graph.add(select, std::move(bindings), route, {rows, 1, 1}, {width, 1, 1});
}

namespace {
// The simdgroups of a threadgroup of the few rows' routing, each a tile of 8 of the router's columns. A lane's weights
// load in two halves: at one row a layer takes 8.8 us on an M5 Ultra, 13.6 with all at once.
constexpr uint32_t kFewRoutesSimdgroups = 4;
} // namespace

void MoE::addFewRoutes(metal::CommandGraph &graph, const MoeFewRoutes &routes, FixedShapes *fixed) {
  const MoeFewRoutes &r = routes;
  const MoeGroupParams &group = r.params.group;
  const uint32_t live = r.params.live;
  if (!live || live > group.rows || group.rows > MOE_FEW_ROWS || group.rows > group.tile_rows || !group.top_k ||
      group.top_k > MOE_FEW_TOP_K || group.experts != MOE_FEW_EXPERTS || !group.lanes ||
      group.lanes > SPLASH_MAXIMUM_BATCH_WIDTH || group.streamed || group.shared_apart)
    throw std::invalid_argument("invalid MoE routing of a few rows");
  const uint64_t routed = uint64_t{group.rows} * (group.top_k + 1) * sizeof(uint32_t);
  const uint64_t tiles = uint64_t{live} * group.top_k + 1;
  requireBytes(r.input, uint64_t{live} * MOE_FEW_INPUTS * sizeof(uint16_t), "MoE few routes input");
  requireBytes(r.router, uint64_t{MOE_FEW_EXPERTS} * MOE_FEW_INPUTS * sizeof(uint16_t), "MoE few routes router");
  requireBytes(r.selectionBias, uint64_t{MOE_FEW_EXPERTS} * sizeof(float), "MoE few routes bias");
  requireBytes(r.laneRows, uint64_t{group.lanes} * sizeof(SplashLaneRows), "MoE few routes lane rows");
  requireBytes(r.partials, uint64_t{moe_few_partials(live)} * sizeof(float), "MoE few routes partial");
  requireBytes(r.arrivals, sizeof(uint32_t), "MoE few routes counter");
  requireBytes(r.scores, rowBytes(live, SPLASH_MOE_WIDE_EXPERT_SLOTS, MOE_FEW_EXPERTS, sizeof(float)),
               "MoE few routes score");
  requireBytes(r.selectedExperts, routed, "MoE few routes expert");
  requireBytes(r.routingWeights, routed, "MoE few routes weight");
  requireBytes(r.tileDescriptors, tiles * sizeof(MoeTileDescriptor), "MoE few routes tile");
  requireBytes(r.tileCount,
               sizeof(MoeTileCount) +
                   (group.chained ? tiles * moe_chained_tile_words(group.down_columns) * sizeof(uint32_t) : 0),
               "MoE few routes tile count");
  requireBytes(r.groupedRoutes, routed, "MoE few routes grouped route");
  requireBytes(r.routeRows, routed, "MoE few routes route row");
  const metal::DispatchSize threads{32 * kFewRoutesSimdgroups, 1, 1};
  const metal::DispatchSize parts{MOE_FEW_EXPERTS / MOE_FEW_COLUMNS / kFewRoutesSimdgroups, MOE_FEW_PARTS, 1};
  if (const metal::MetalBuffer *record =
          fixed && live == 1 && group.lanes == 1
              ? fixed->find({group.rows, group.top_k, group.experts, group.gate_up_columns, group.down_columns,
                             group.lanes, group.chained, FixedShapes::word(r.params.scale)})
              : nullptr) {
    graph.add("moe_few_routes_fixed",
              {r.input, r.router, r.partials, r.arrivals, r.selectionBias, r.scores, r.selectedExperts,
               r.routingWeights, r.tileDescriptors, r.tileCount, r.groupedRoutes, r.routeRows, r.laneRows, *record},
              parts, threads);
    return;
  }
  graph.add("moe_few_routes_rows",
            {r.input, r.router, r.partials, r.arrivals, r.selectionBias, r.scores, r.selectedExperts,
             r.routingWeights, r.tileDescriptors, r.tileCount, r.groupedRoutes, r.routeRows, r.laneRows},
            r.params, parts, threads);
}

uint32_t MoE::expertLoadGroups(const MoeExpertLoadParams &params) noexcept {
  uint64_t groups = 0;
  // One thread per trellis tile, and enough for the row scales when a projection has fewer than 256 inputs.
  if (params.projections[0].trellis_code) {
    for (const auto &p : params.projections)
      groups = std::max(groups, uint64_t{p.rows} * std::max(256u, p.columns) / 256);
    return static_cast<uint32_t>((groups + MOE_EXPERT_LOAD_THREADS - 1) / MOE_EXPERT_LOAD_THREADS);
  }
  // A threadgroup loads one span of a row tile's groups.
  for (const MoeExpertLoadProjection &projection : params.projections)
    groups = std::max(groups, (uint64_t{projection.rows} + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS *
                                  ((projection.columns / 32 + MOE_EXPERT_LOAD_SPAN - 1) / MOE_EXPERT_LOAD_SPAN));
  return static_cast<uint32_t>(groups);
}

void MoE::addExpertLoad(metal::CommandGraph &graph, const metal::MetalBuffer &staging,
                        const ExpertChunks &chunks, const metal::MetalBuffer &slots,
                        const metal::MetalBuffer &sources, const MoeExpertLoadParams &params, uint32_t jobs,
                        const metal::IndirectGrid &grid) {
  if (chunks.empty()) throw std::invalid_argument("MoE expert chunks have no slots");
  if (params.source_planes != 1 && params.source_planes != 3)
    throw std::invalid_argument("a MoE expert load's jobs name 1 or 3 staged planes a projection");
  const bool trellis = chunks.routed_[0].trellisCode != 0;
  if (trellis || params.projections[0].trellis_code) {
    for (uint32_t z = 0; z < 3; ++z) {
      const auto &p = params.projections[z];
      const auto &slot = chunks.routed_[z];
      if (params.source_planes != 3 || !p.trellis_code || p.trellis_code != slot.trellisCode ||
          p.rows != slot.outputSize / chunks.slots_ || p.columns != slot.inputSize ||
          p.slot_bytes[0] != uint64_t{p.rows} * p.columns / 256 * p.trellis_code * sizeof(uint32_t) ||
          p.slot_bytes[1] != (uint64_t{p.rows} + p.columns) / 8 || p.slot_bytes[2] != uint64_t{p.rows} * sizeof(float))
        throw std::invalid_argument("Trellis load does not match the expert slots");
    }
  }
  // Every plane of a uniform slot lies slotBytes after the last slot's.
  if (chunks.slotBytes_)
    for (uint32_t z = params.first_projection; z < 3; ++z)
      for (const uint64_t bytes : params.projections[z].slot_bytes)
        if (bytes != chunks.slotBytes_)
          throw std::invalid_argument("a MoE expert load writes slots of " + std::to_string(bytes) +
                                      " bytes, its chunks' are " + std::to_string(chunks.slotBytes_));
  MoeExpertLoadParams load = params;
  load.floor_slots = chunks.floorSlots();
  load.chunk_slots = chunks.chunkSlots();
  graph.add(trellis ? "moe_trellis_load" : "moe_expert_load", {staging, slots, sources}, load,
            {expertLoadGroups(params), jobs, 3 - params.first_projection}, grid,
            {MOE_EXPERT_LOAD_THREADS, 1, 1});
  graph.addresses(chunks.loadPlanes(), true);
}

ExpertChunks ExpertChunks::of(std::vector<metal::MetalBuffer> planes, uint32_t floorSlots, uint32_t chunkSlots,
                              uint32_t slots, const QuantizedSegment &gate, const QuantizedSegment &up,
                              const QuantizedSegment &down, uint32_t guests,
                              uint64_t slotBytes) {
  if (slotBytes > UINT32_MAX || (slotBytes && (gate.isTrellis() || up.isTrellis() || down.isTrellis())))
    throw std::invalid_argument("MoE expert slots of " + std::to_string(slotBytes) +
                                " bytes take GGUF planes of at most 4 GiB a slot");
  const uint64_t all = planes.size() / MOE_EXPERT_CHUNK_ADDRESSES,
                 guestChunks = guests && chunkSlots ? (uint64_t{guests} + chunkSlots - 1) / chunkSlots : 0;
  static_assert((MOE_EXPERT_MAX_CHUNKS + kMostGuestChunks) * MOE_EXPERT_CHUNK_ADDRESSES * sizeof(uint64_t) <=
                metal::kBytesArgumentLimit);
  if (planes.size() % MOE_EXPERT_CHUNK_ADDRESSES || all <= guestChunks || guestChunks > kMostGuestChunks ||
      all - guestChunks > MOE_EXPERT_MAX_CHUNKS)
    throw std::invalid_argument("MoE expert chunks take 1 to " + std::to_string(MOE_EXPERT_MAX_CHUNKS) + " chunks of " +
                                std::to_string(MOE_EXPERT_CHUNK_ADDRESSES) + " planes");
  const uint64_t count = all - guestChunks;
  const uint64_t capacity = floorSlots + (count - 1) * chunkSlots;
  if (!floorSlots || !chunkSlots || capacity < slots)
    throw std::invalid_argument("MoE expert chunks hold " + std::to_string(capacity) + " slots, the block " +
                                std::to_string(slots));
  if (!slots) throw std::invalid_argument("MoE routed experts have no slots");
  // How many of the block's slots a chunk holds: the floor's come first, then each elastic chunk's, then the guests'.
  const auto held = [&](uint64_t chunk) {
    if (!chunk) return std::min(floorSlots, slots);
    if (chunk >= count)
      return static_cast<uint32_t>(std::min<uint64_t>(chunkSlots, guests - (chunk - count) * chunkSlots));
    const uint64_t first = floorSlots + (chunk - 1) * chunkSlots;
    return first < slots ? static_cast<uint32_t>(std::min<uint64_t>(chunkSlots, slots - first)) : 0u;
  };
  uint32_t z = 0;
  for (const auto &[routed, name] : {std::tuple{&gate, "gate"}, std::tuple{&up, "up"}, std::tuple{&down, "down"}}) {
    // The up's views stand in for those of an absent gate, which no kernel reads.
    if (z == 0 && !gate.outputSize) {
      for (uint64_t chunk = 0; chunk < planes.size(); chunk += MOE_EXPERT_CHUNK_ADDRESSES)
        std::copy_n(planes.begin() + static_cast<std::ptrdiff_t>(chunk) + 3, 3,
                    planes.begin() + static_cast<std::ptrdiff_t>(chunk));
      ++z;
      continue;
    }
    if (routed->isTrellis()) {
      if (!routed->outputSize || routed->outputSize % slots)
        throw std::invalid_argument("Trellis expert rows do not fill whole slots");
      for (uint64_t chunk = 0; chunk < all && held(chunk); ++chunk) {
        const auto *views = planes.data() + chunk * MOE_EXPERT_CHUNK_ADDRESSES + z * 3;
        auto part = *routed;
        part.outputSize = routed->outputSize / slots * held(chunk);
        part.plane0 = views[0];
        part.plane1 = views[1];
        part.meta = views[2];
        requireTrellis(part, held(chunk), std::string("MoE expert ") + name);
      }
      ++z;
      continue;
    }
    if (routed->isFloat() || routed->formatId >= GGUF_FMT_COUNT || !routed->outputSize || routed->outputSize % slots)
      throw std::invalid_argument(std::string("MoE expert ") + name + " is not planes of a GGUF format in rows of " +
                                  std::to_string(slots) + " slots");
    const QuantFormat &format = routed->format();
    const uint32_t rows = routed->outputSize / slots;
    const uint32_t groups = routed->inputSize / 32, units = groups / format.meta_groups;
    for (uint64_t chunk = 0; chunk < all; ++chunk) {
      const uint32_t chunkHeld = held(chunk);
      for (const auto &[plane, blocks, unitBytes, what] :
           {std::tuple{0u, groups, format.plane0_bytes, "plane0"},
            std::tuple{1u, groups, format.plane1_bytes, "plane1"}, std::tuple{2u, units, format.meta_bytes, "meta"}}) {
        const metal::MetalBuffer &view = planes[chunk * MOE_EXPERT_CHUNK_ADDRESSES + z * 3 + plane];
        // Rows in order, or the last slot's planes slotBytes apart.
        const uint64_t bytes =
            !chunkHeld || !unitBytes ? 0
            : slotBytes ? (chunkHeld - 1) * slotBytes + (quant_tile_index(rows - 1, blocks - 1, blocks) + 1) * unitBytes
                        : (quant_tile_index(chunkHeld * rows - 1, blocks - 1, blocks) + 1) * unitBytes;
        if (!view || view.sizeBytes() < bytes)
          throw std::invalid_argument(std::string("MoE expert ") + name + " chunk " + std::to_string(chunk) + " " +
                                      what + (view.sizeBytes() < bytes ? " buffer holds " +
                                                                             std::to_string(view.sizeBytes()) +
                                                                             " bytes, needs " + std::to_string(bytes)
                                                                       : std::string(" has no buffer")));
      }
    }
    ++z;
  }
  ExpertChunks chunks;
  chunks.live_ = std::make_shared<Live>();
  const auto at = [&](uint64_t chunk) {
    return planes.begin() + static_cast<std::ptrdiff_t>(chunk * MOE_EXPERT_CHUNK_ADDRESSES);
  };
  for (uint64_t live = 1; live <= count; ++live) {
    std::vector<metal::MetalBuffer> views(at(0), at(live));
    const auto &own = chunks.live_->planes.emplace_back(std::make_shared<const std::vector<metal::MetalBuffer>>(views));
    views.insert(views.end(), at(count), at(all));
    chunks.live_->loadPlanes.push_back(
        guests ? std::make_shared<const std::vector<metal::MetalBuffer>>(std::move(views)) : own);
  }
  chunks.live_->count.store(static_cast<uint32_t>(count), std::memory_order_release);
  chunks.floorSlots_ = floorSlots;
  chunks.chunkSlots_ = chunkSlots;
  chunks.slots_ = slots;
  chunks.slotBytes_ = static_cast<uint32_t>(slotBytes);
  chunks.routed_ = {routedOf(gate), routedOf(up), routedOf(down)};
  return chunks;
}

bool ExpertChunks::checkedFor(uint32_t slots, const QuantizedSegment &gate, const QuantizedSegment &up,
                              const QuantizedSegment &down) const noexcept {
  return live_ && slots == slots_ && routed_ == std::array{routedOf(gate), routedOf(up), routedOf(down)};
}

void ExpertChunks::keep(uint32_t chunks) {
  if (!chunks || chunks > this->chunks())
    throw std::invalid_argument("MoE expert chunks keep " + std::to_string(chunks) + " of " +
                                std::to_string(this->chunks()) + " chunks");
  live_->count.store(chunks, std::memory_order_release);
}

ExpertChunks residentExpertChunks(const BlockMoeWeights &weights) {
  std::vector<metal::MetalBuffer> planes;
  planes.reserve(MOE_EXPERT_CHUNK_ADDRESSES);
  for (const BlockExpertProjection *projection : {&weights.gate, &weights.up, &weights.down})
    planes.insert(planes.end(), {projection->routed.plane0, projection->routed.plane1Slot(), projection->routed.meta});
  return ExpertChunks::of(std::move(planes), weights.slots, weights.slots, weights.slots, weights.gate.routed,
                          weights.up.routed, weights.down.routed);
}

MoePlan MoE::plan(MoeShape shape, uint32_t rows, MoeConfig config) {
  if (!rows || rows > SPLASH_PREFILL_EXPERT_ROWS)
    throw std::invalid_argument("invalid MoE rows");
  return MoePlan(shape, rows, config);
}

} // namespace splash::ops

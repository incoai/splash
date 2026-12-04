#include "ops/MoE.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/MoE.h"
#include "metal/abi/QuantFormat.h"
#include "ops/BufferExtent.hpp"
#include "ops/LaneBindings.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace splash::ops {
namespace {

// A GGUF tensor of output x input weights, of a GGUF_FMT_* format unless
// they are float.
void requireShape(const QuantizedSegment &segment, uint32_t output, uint32_t input, bool floatWeights,
                  const std::string &name) {
  if (segment.isFloat() != floatWeights || (!floatWeights && segment.formatId >= GGUF_FMT_COUNT) ||
      segment.outputSize != output || segment.inputSize != input)
    throw std::invalid_argument(name + " does not match the plan");
}

// A GGUF tensor of output x input weights, and the planes of its GGUF_FMT_*
// format; what reads a float tensor checks its fp32 values.
void requireSegment(const QuantizedSegment &segment, uint32_t output, uint32_t input, bool floatWeights,
                    const std::string &name) {
  requireShape(segment, output, input, floatWeights, name);
  if (!floatWeights) requireSegmentPlanes(segment, name);
}

// Every weight the plan's dispatches read. The router runs through
// addGgufFloat, which checks its weights. The expert kernels reach the routed
// experts' chunks by address, where no binding's check guards them: their
// views were checked where they were made (ExpertChunks::of), for the
// block's slots and routed formats and sizes.
void validate(const BlockMoeWeights &weights, MoeShape shape) {
  const uint32_t hidden = shape.hiddenSize, intermediate = shape.expertIntermediateSize;
  requireSegment(weights.router, shape.experts, hidden, true, "MoE router");
  if (shape.sharedGate) {
    requireSegment(weights.sharedScalarGate, 1, hidden, true, "MoE shared scalar gate");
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
  for (const auto &[projection, name, output, input] :
       {std::tuple{&weights.gate, "gate", intermediate, hidden}, std::tuple{&weights.up, "up", intermediate, hidden},
        std::tuple{&weights.down, "down", hidden, intermediate}}) {
    requireShape(projection->routed, weights.slots * output, input, false, std::string("MoE expert ") + name);
    if (shape.sharedSlices)
      requireSegment(projection->shared, shape.sharedSlices * output, input, false, std::string("MoE shared ") + name);
  }
  if (weights.chunks.empty()) throw std::invalid_argument("MoE routed experts have no chunks");
  if (!weights.chunks.checkedFor(weights.slots, weights.gate.routed, weights.up.routed, weights.down.routed))
    throw std::invalid_argument("MoE expert chunks were checked for another block");
}

MoeWorkspace workspaceFor(MoeShape shape, uint32_t rows, uint32_t tileRows, bool int8Passes, bool narrow) {
  if (!shape.valid())
    throw std::invalid_argument("invalid MoE workspace shape");
  const uint64_t routes = uint64_t{rows} * shape.routesPerToken();
  const uint32_t tiles = moeMaximumTiles(rows, shape, tileRows);
  // A grouped row per route; the grouped input and the intermediate, which
  // the passes' matmuls read, hold tileRows - 1 rows more, which a last
  // tile's matmul may read past its live rows (moe_matmul_rows).
  const uint64_t matmulRows = routes + tileRows - 1;
  // The router's fp32 scores, a row of routerWidth() expert slots per row,
  // live in the grouped input until the gather overwrites them; a narrow
  // step's passes read its rows in place, its grouped input the scores alone.
  const uint64_t scoreBytes = uint64_t{rows} * shape.routerWidth() * sizeof(float);
  const uint64_t groupedBytes = narrow ? 0 : tableBytes(shape.hiddenSize, matmulRows);
  // The int8 passes' codes and scales (addGgufPrefillInt8Quantize): the
  // chunk's rows of the hidden size, and a grouped row per route of the
  // larger of it and the intermediate size, the gate/up input's then down's.
  // The int8 tile reads a tile's live rows alone, so neither holds a row more.
  const uint32_t widest = std::max(shape.hiddenSize, shape.expertIntermediateSize);
  return {routes * sizeof(uint32_t), routes * sizeof(float),
          uint64_t{tiles} * sizeof(MoeTileDescriptor), sizeof(MoeTileCount),
          routes * sizeof(uint32_t), routes * sizeof(uint32_t), uint64_t{shape.experts} * sizeof(uint32_t),
          std::max(groupedBytes, scoreBytes),
          matmulRows * shape.expertIntermediateSize * sizeof(uint16_t),
          routes * shape.hiddenSize * sizeof(uint16_t),
          int8Passes ? gguf_prefill_int8_table_bytes(shape.hiddenSize, rows) : 0,
          int8Passes ? gguf_prefill_int8_scale_bytes(shape.hiddenSize, rows) : 0,
          int8Passes ? gguf_prefill_int8_table_bytes(widest, routes) : 0,
          int8Passes ? gguf_prefill_int8_scale_bytes(widest, routes) : 0};
}

// The shape's compiled routing (MoeShape::compiledRouting).
const CompiledMoeRouting &compiledRouting(MoeShape shape) {
  if (const CompiledMoeRouting *compiled = shape.compiledRouting()) return *compiled;
  throw std::invalid_argument("no MoE kernel routes the shape's router, shared slices and experts");
}

// A routing kernel's instance for the shape's router width (past
// SPLASH_MOE_EXPERT_SLOTS experts, the softmax routing's wide one) and its
// compiled routing's `suffix`.
std::string routingKernel(std::string name, MoeShape shape, std::string_view CompiledMoeRouting::*suffix) {
  static_assert(SPLASH_MOE_WIDE_EXPERT_SLOTS == 512, "the wide routing kernels are the _e512 instances");
  if (shape.routerWidth() == SPLASH_MOE_WIDE_EXPERT_SLOTS) name += "_e512";
  name += compiledRouting(shape).*suffix;
  return name;
}

// The formats an expert pass decodes, its pipeline's function constants:
// each once in ascending order, the last repeated past them, so passes of one
// format set share a pipeline (moe_gguf.metal, moe_formats).
template <size_t Count>
std::array<uint32_t, Count> passFormats(std::array<uint32_t, Count> formats) {
  std::sort(formats.begin(), formats.end());
  const auto distinct = std::unique(formats.begin(), formats.end());
  std::fill(distinct, formats.end(), distinct[-1]);
  return formats;
}

// The expert passes over the grouped tiles `range` names (MOE_TILES_*), each
// on the grid of those live tiles that the grouping wrote (MoeTileCount),
// within the column tiles of `group` and maximumTiles(), the routed experts in
// the slots `slots` names: gate and up in one pass
// (moe_expert_gguf_m<rows>_gate_up[_mixed], whose simdgroups each decode
// their own pass's formats) to expertIntermediate, from the grouped rows the
// gather writes into groupedInput or, a narrow step's (MoePlan::narrow), from
// its input rows in place through the grouped routes (MoeGgufGateUpParams),
// then down to expertOutput (moe_expert_gguf_m<rows>_down), each times its
// experts' scales (BlockMoeWeights::expertScales).
void addExperts(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &weights,
                const metal::MetalBuffer &slots, const MoePlan &plan, const MoeGroupParams &group, uint32_t range) {
  const MoeScratch &scratch = buffers.scratch;
  const MoeShape shape = plan.shape();
  const uint32_t tiles = plan.maximumTiles();
  // A pass's kernel, of its tile rows and K partitions.
  const auto kernel = [&](uint32_t partitions) {
    return "moe_expert_gguf_m" + std::to_string(plan.tileRows()) +
           (partitions > 1 ? "k" + std::to_string(partitions) : "");
  };
  const uint32_t gateUpPartitions = plan.configuration().gateUpPartitions,
                 downPartitions = plan.configuration().downPartitions;
  // The passes' instances for the shape's shared slices.
  const std::string slices(compiledRouting(shape).slicesSuffix);
  const size_t gateUpOffset = range == MOE_TILES_LOADED     ? offsetof(MoeTileCount, loaded_gate_up_grid)
                              : range == MOE_TILES_RESIDENT ? offsetof(MoeTileCount, resident_gate_up_grid)
                                                            : offsetof(MoeTileCount, gate_up_grid);
  const size_t downOffset = range == MOE_TILES_LOADED     ? offsetof(MoeTileCount, loaded_down_grid)
                            : range == MOE_TILES_RESIDENT ? offsetof(MoeTileCount, resident_down_grid)
                                                          : offsetof(MoeTileCount, down_grid);
  const metal::IndirectGrid gateUpGrid{scratch.tileCount, gateUpOffset};
  const metal::IndirectGrid downGrid{scratch.tileCount, downOffset};
  const uint32_t floorSlots = weights.chunks.floorSlots(), chunkSlots = weights.chunks.chunkSlots();
  const uint32_t slotBytes = weights.chunks.slotBytes();
  const uint32_t hidden = shape.hiddenSize;
  const uint32_t intermediate = shape.expertIntermediateSize;
  // A block without a shared expert binds its slot table in the shared
  // planes' slots and decodes its routed formats alone.
  const auto sharedOf = [&](const BlockExpertProjection &p) {
    if (shape.sharedSlices) return p;
    return BlockExpertProjection{p.routed, QuantizedSegment::planes(p.routed.formatId, 0, p.routed.inputSize, slots,
                                                                    slots, slots)};
  };
  const BlockExpertProjection gate = sharedOf(weights.gate), up = sharedOf(weights.up), down = sharedOf(weights.down);
  // One pair table where gate and up share their formats, one each otherwise.
  const bool mixed = gate.routed.formatId != up.routed.formatId || gate.shared.formatId != up.shared.formatId;
  const std::string activation(compiledRouting(shape).activationSuffix);
  graph.add(kernel(gateUpPartitions) + (mixed ? "_gate_up_mixed" : "_gate_up") + slices + activation,
            {plan.narrow() ? buffers.input : scratch.groupedInput, scratch.tileDescriptors, scratch.tileCount,
             gate.shared.plane0, gate.shared.plane1Slot(), gate.shared.meta,
             up.shared.plane0, up.shared.plane1Slot(), up.shared.meta,
             scratch.expertIntermediate, slots, weights.expertScales, scratch.groupedRoutes},
            MoeGgufGateUpParams{hidden, intermediate, shape.experts, gate.routed.formatId, gate.shared.formatId,
                                up.routed.formatId, up.shared.formatId, floorSlots, chunkSlots, range,
                                plan.narrow() ? plan.rows() : 0, shape.routesPerToken(),
                                shape.swigluLimit, slotBytes},
            {group.gate_up_columns, tiles, 1}, gateUpGrid, {GGUF_STAGED_THREADS * gateUpPartitions, 1, 1});
  graph.specialize(passFormats<4>({gate.routed.formatId, gate.shared.formatId, up.routed.formatId, up.shared.formatId}));
  graph.addresses(weights.chunks.planes());
  // Down, projection 2 of the routed experts, which it reaches in the chunks.
  graph.add(kernel(downPartitions) + "_down" + slices,
            {scratch.expertIntermediate, scratch.tileDescriptors, scratch.tileCount, down.shared.plane0,
             down.shared.plane1Slot(), down.shared.meta, scratch.expertOutput, slots, weights.expertScales},
            MoeGgufExpertParams{intermediate, hidden, shape.experts, down.routed.formatId, down.shared.formatId,
                                floorSlots, chunkSlots, range, 0.0f, slotBytes},
            {group.down_columns, tiles, 1}, downGrid, {GGUF_STAGED_THREADS * downPartitions, 1, 1});
  graph.specialize(passFormats<2>({down.routed.formatId, down.shared.formatId}));
  graph.addresses(weights.chunks.planes());
}

} // namespace

MoePlan::MoePlan(MoeShape shape, uint32_t rows, MoeConfig config)
    : shape_(shape), rows_(rows), config_(config) {
  // INT8 专家预填充通道支持 32 行（通用）及 64 行（MXFP4 融合宽瓦片）专家瓦片。
  if (config.int8Passes && tileRows() > static_cast<uint32_t>(MoeExpertTile::M64))
    throw std::invalid_argument("invalid MoE int8 passes: expert tiles past the int8 tile's rows");
  // The 64-row passes are compiled for a routing of one shared slice or none
  // (moe_gguf.metal): two slices' (Flint's) chunks never average the routes
  // an expert that select them (selectMoe).
  if (config.expertTile == MoeExpertTile::M64 && shape.sharedSlices == 2)
    throw std::invalid_argument("invalid MoE expert tiles: no 64-row passes for two shared slices");
  // The 8-row passes alone are compiled for two K partitions (moe_gguf.metal).
  for (const uint8_t partitions : {config.gateUpPartitions, config.downPartitions})
    if (partitions != 1 && (partitions != 2 || config.expertTile != MoeExpertTile::M8))
      throw std::invalid_argument("invalid MoE K partitions: 1, or 2 on 8-row expert tiles");
  // A narrow step's in-place matmul is compiled for MOE_NARROW_ROWS rows.
  if (config.narrowRows > MOE_NARROW_ROWS)
    throw std::invalid_argument("invalid MoE narrow rows: past the in-place matmul's");
  workspace_ = workspaceFor(shape, rows, tileRows(), config.int8Passes, narrow());
  maximumTiles_ = moeMaximumTiles(rows, shape, tileRows());
}

namespace {

// 功能：解析环境变量 SPLASH_DS41_OEA=K0,KP,MINROWS（如 4,12,9）控制多道解码批感知专家重路由（默认关闭，仅在显式配置时启用）。
// 参数：topK 每行路由专家数（DeepSeek-V4.1 为 6）。
// 返回值：启用时返回有效 {k0, kp, minRows}，关闭或非法时返回全零配置。
struct OeaConfig final {
  uint32_t k0 = 0;
  uint32_t kp = 0;
  uint32_t minRows = 0;
  [[nodiscard]] bool enabled() const noexcept { return k0 > 0; }
};

OeaConfig moeOeaConfig(uint32_t topK) noexcept {
  const char *env = std::getenv("SPLASH_DS41_OEA");
  if (!env || !env[0]) return {};
  uint32_t k0 = 0, kp = 0, minRows = 0;
  if (std::sscanf(env, "%u,%u,%u", &k0, &kp, &minRows) == 3 &&
      k0 >= 1u && k0 < topK && kp >= topK && kp <= 16u && minRows >= 2u)
    return {k0, kp, minRows};
  return {};
}

// 功能：检查是否允许在单道（lanes==1）解码步启用 OEA（默认关闭，仅用于 teacher-logits 单道质量标定时设 SPLASH_DS41_OEA_SOLO=1）。
// 参数：无。
// 返回值：允许单道触发返回 true。
bool moeOeaSoloEnabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_OEA_SOLO");
  if (!env || !env[0]) return false;
  const std::string_view v(env);
  return v != "0" && v != "off" && v != "false" && v != "OFF" && v != "FALSE";
}

// 功能：判断 MXFP4 融合 BM=64 INT8 通道是否将 Gate 与 Up 拆分为两次 BN=64 宽瓦片派发（复用 down_m64 的 3 指针高占用内核，逐比特等价；
//      M5 Ultra 实测 >=4096 行净省 1.16–2.21 ms/层，<=2048 行保持融合单趟；设 SPLASH_DS41_MOE_SPLIT_GATE_UP=0/1 可显式对照）。
// 参数：rows 当前 MoE 步总行数。
// 返回值：启用拆分返回 true，融合单趟返回 false。
bool mxfp4Int8SplitGateUpEnabled(uint32_t rows) noexcept {
  const char *env = std::getenv("SPLASH_DS41_MOE_SPLIT_GATE_UP");
  if (env && env[0]) {
    const std::string_view value(env);
    return value != "0" && value != "off" && value != "false" && value != "OFF" && value != "FALSE";
  }
  return rows >= 4096u;
}

// 功能：判断给定权重与计划是否命中单共享切片 MXFP4 / MXFP4+Q8_0 / MXFP4+MXFP8 BM=64 INT8 通道。
// 参数：shape MoE 形状；weights 专家权重；plan 执行计划。
// 返回值：命中返回 true。
bool isFusedMxfp4Int8(MoeShape shape, const BlockMoeWeights &weights, const MoePlan &plan) noexcept {
  return plan.configuration().int8Passes && !weights.stream && shape.sharedSlices == 1 &&
         weights.gate.routed.formatId == GGUF_FMT_MXFP4 && weights.up.routed.formatId == GGUF_FMT_MXFP4 &&
         weights.down.routed.formatId == GGUF_FMT_MXFP4 &&
         weights.gate.shared.formatId == weights.up.shared.formatId &&
         weights.gate.shared.formatId == weights.down.shared.formatId &&
         (weights.gate.shared.formatId == GGUF_FMT_MXFP4 || weights.gate.shared.formatId == GGUF_FMT_Q80 ||
          weights.gate.shared.formatId == GGUF_FMT_MXFP8);
}

// A step's grouping into tiles, which its expert passes read: the gate/up
// pass's column tiles are its staged columns (or full GGUF_TILE_COLUMNS when
// the BM=64 INT8 path splits gate and up into two N=64 dispatches).
MoeGroupParams groupParams(const MoePlan &plan, const BlockMoeWeights &weights) {
  const MoeShape shape = plan.shape();
  const bool splitM64 = isFusedMxfp4Int8(shape, weights, plan) && mxfp4Int8SplitGateUpEnabled(plan.rows());
  const uint32_t gateUpColTile = splitM64 ? GGUF_TILE_COLUMNS : GGUF_STAGED_COLUMNS;
  return {plan.rows(),
          shape.expertsPerToken,
          plan.tileRows(),
          shape.experts,
          shape.expertIntermediateSize / gateUpColTile,
          shape.hiddenSize / GGUF_TILE_COLUMNS,
          weights.stream != nullptr,
          0};
}

// The grouped rows' inputs, which the gate/up pass reads but a narrow step's,
// which reads its rows in place.
void addGather(metal::CommandGraph &graph, const MoeBuffers &buffers, const MoePlan &plan) {
  if (plan.narrow()) return;
  const MoeShape shape = plan.shape();
  const MoeScratch &scratch = buffers.scratch;
  graph.add("moe_gather_rows",
            {buffers.input, scratch.groupedRoutes, scratch.tileDescriptors,
             scratch.tileCount, scratch.groupedInput},
            MoeGatherParams{shape.hiddenSize, shape.routesPerToken()},
            {plan.maximumTiles(), shape.hiddenSize / 256, 1});
}

// A resident block's passes on int8 activations (MoeConfig::int8Passes):
// the chunk's input rows quantized as the dense prefill quantizes them (per
// row and 64 inputs), their codes and scales gathered by route, the gate into
// expertIntermediate, up times the gate's SiLU over it (both bf16, as the
// staged gate/up pass rounds them; a thread reads each gate element before
// it writes the product there), the intermediate quantized into the grouped
// codes the gate and up passes have read, and down into expertOutput, which
// the combine reads; each pass times its experts' scales
// (BlockMoeWeights::expertScales). The grouped codes and scales hold a row
// per route, the scales' row stride. Each pass is named by its projection's
// format, which its routed and shared experts share where the plan has the
// passes (moeInt8Experts).
// 功能：判断 MXFP4 融合 INT8 通道的下投影是否走 BM=64 INT8 内核（默认开启，设 SPLASH_DS41_MOE_INT8_DOWN=0 可对照 staged BF16 下投影）。
// 参数：无。
// 返回值：true 走 INT8 BM=64 下投影，false 走 staged BF16 下投影。
bool mxfp4Int8DownEnabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_MOE_INT8_DOWN");
  if (!env || !env[0]) return true;
  const std::string_view value(env);
  return value != "0" && value != "off" && value != "false" && value != "OFF" && value != "FALSE";
}

// 功能：判断 MXFP4 融合 BM=64 INT8 Gate+Up 是否先聚拢激活（当激活缓冲超过 24 MiB 溢出 L2 缓存时默认开启，
//      如 8192×5120=40 MiB 在 M5 Ultra 实测每层再省 1.79 ms 且逐比特等价；设 SPLASH_DS41_MOE_GATHER_INT8=0/1 可显式覆盖）。
// 参数：rows 当前 MoE 步总行数；hidden 模型隐藏维度。
// 返回值：启用聚拢返回 true，就地读取返回 false。
bool mxfp4Int8GatherEnabled(uint32_t rows, uint32_t hidden) noexcept {
  const char *env = std::getenv("SPLASH_DS41_MOE_GATHER_INT8");
  if (env && env[0]) {
    const std::string_view value(env);
    return value != "0" && value != "off" && value != "false" && value != "OFF" && value != "FALSE";
  }
  return uint64_t{rows} * hidden > (24ull << 20);
}

// 功能：执行常驻 MoE 块的 INT8 激活专家预填充通道；针对 MXFP4/MXFP4+Q8_0 单共享切片走 BM=64 融合 Gate+Up+SwiGLU（就地读激活，跳过 gather），
//      针对 MXFP4+MXFP8 混合块以 BM=64 INT8 执行路由专家，并以无损 BF16×MXFP8 分期核执行共享专家；其余格式保持原三段路径。
// 参数：graph 计算图；buffers MoE 输入输出与暂存缓冲；weights 专家权重；plan 当前 MoE 执行计划。
// 返回值：无。
void addInt8Experts(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &weights,
                    const MoePlan &plan) {
  const MoeShape shape = plan.shape();
  const MoeScratch &scratch = buffers.scratch;
  const uint32_t rows = plan.rows(), hidden = shape.hiddenSize, intermediate = shape.expertIntermediateSize;
  const uint32_t routes = rows * shape.routesPerToken();
  addGgufPrefillInt8Quantize(graph, buffers.input, scratch.inputCodes, scratch.inputScales, hidden, rows, rows);
  if (isFusedMxfp4Int8(shape, weights, plan)) {
    const bool mxfp8Shared = weights.gate.shared.formatId == GGUF_FMT_MXFP8;
    const uint32_t routedRange = mxfp8Shared ? MOE_TILES_ROUTED : MOE_TILES_ALL;
    const std::string formatToken =
        mxfp8Shared || weights.gate.routed.formatId == weights.gate.shared.formatId
            ? std::string(weights.gate.routed.name())
            : std::string(weights.gate.routed.name()) + "_" + weights.gate.shared.name();
    const metal::IndirectGrid gateUpGrid{scratch.tileCount, offsetof(MoeTileCount, gate_up_grid)};
    const metal::IndirectGrid downGrid{scratch.tileCount, offsetof(MoeTileCount, down_grid)};
    const bool splitGateUp = mxfp4Int8SplitGateUpEnabled(rows);
    const bool gatherInput = splitGateUp || mxfp4Int8GatherEnabled(rows, hidden);
    if (gatherInput) {
      graph.add(mxfp8Shared ? "moe_gather_int8_routed" : "moe_gather_int8",
                {scratch.inputCodes, scratch.inputScales, scratch.groupedRoutes, scratch.tileDescriptors,
                 scratch.tileCount, scratch.groupedCodes, scratch.groupedScales},
                MoeGatherInt8Params{hidden, shape.routesPerToken(), rows, routes},
                {plan.maximumTiles(), hidden / 256, 1});
    }
    if (splitGateUp) {
      // 拆分为两次 BN=64 宽瓦片（gate_m64 + 原地 SwiGLU up_m64），复用高占用 3 指针内核，逐比特等价。
      const auto gateUpPass = [&](const char *passName, const BlockExpertProjection &proj) {
        graph.add("moe_expert_int8_" + formatToken + "_" + passName + "_m64",
                  {scratch.groupedCodes, scratch.groupedScales, scratch.tileDescriptors, scratch.tileCount,
                   proj.shared.plane0, proj.shared.plane1Slot(), proj.shared.meta, scratch.expertIntermediate,
                   weights.slotTable, weights.expertScales},
                  MoeInt8ExpertParams{hidden, intermediate, shape.experts, proj.routed.formatId, proj.shared.formatId,
                                      weights.chunks.floorSlots(), weights.chunks.chunkSlots(), routedRange, routes,
                                      shape.swigluLimit, weights.chunks.slotBytes()},
                  {intermediate / GGUF_TILE_COLUMNS, plan.maximumTiles(), 1}, gateUpGrid, {128u, 1, 1});
        graph.addresses(weights.chunks.planes());
      };
      gateUpPass("gate", weights.gate);
      gateUpPass("up", weights.up);
    } else {
      // 融合 Gate+Up+SwiGLU：支持就地索引或预聚拢连续激活，零线程组内存完成 SwiGLU 写回。
      graph.add("moe_expert_int8_" + formatToken + (gatherInput ? "_gate_up_m64_gathered" : "_gate_up_m64"),
                {gatherInput ? scratch.groupedCodes : scratch.inputCodes,
                 gatherInput ? scratch.groupedScales : scratch.inputScales, scratch.tileDescriptors, scratch.tileCount,
                 weights.gate.shared.plane0, weights.gate.shared.plane1Slot(), weights.gate.shared.meta,
                 weights.up.shared.plane0, weights.up.shared.plane1Slot(), weights.up.shared.meta,
                 scratch.expertIntermediate, weights.slotTable, weights.expertScales, scratch.groupedRoutes},
                MoeGgufGateUpParams{hidden, intermediate, shape.experts, weights.gate.routed.formatId,
                                    weights.gate.shared.formatId, weights.up.routed.formatId,
                                    weights.up.shared.formatId, weights.chunks.floorSlots(),
                                    weights.chunks.chunkSlots(), routedRange, gatherInput ? routes : rows,
                                    shape.routesPerToken(), shape.swigluLimit, weights.chunks.slotBytes()},
                {intermediate / GGUF_STAGED_COLUMNS, plan.maximumTiles(), 1}, gateUpGrid, {128u, 1, 1});
      graph.addresses(weights.chunks.planes());
    }
    if (mxfp8Shared) {
      // 真 FP8 共享专家保持无损 BF16×MXFP8 分期通道，仅聚拢共享专家输入行。
      if (!plan.narrow()) {
        graph.add("moe_gather_shared_rows",
                  {buffers.input, scratch.groupedRoutes, scratch.tileDescriptors, scratch.tileCount,
                   scratch.groupedInput},
                  MoeGatherParams{hidden, shape.routesPerToken()}, {plan.maximumTiles(), hidden / 256, 1});
      }
      const std::string sharedGateUp = "moe_expert_gguf_m" + std::to_string(plan.tileRows()) + "_gate_up";
      const MoeGgufGateUpParams sharedParams{hidden,
                                             intermediate,
                                             shape.experts,
                                             weights.gate.routed.formatId,
                                             weights.gate.shared.formatId,
                                             weights.up.routed.formatId,
                                             weights.up.shared.formatId,
                                             weights.chunks.floorSlots(),
                                             weights.chunks.chunkSlots(),
                                             MOE_TILES_SHARED,
                                             plan.narrow() ? rows : 0,
                                             shape.routesPerToken(),
                                             shape.swigluLimit,
                                             weights.chunks.slotBytes()};
      if (splitGateUp) {
        graph.add(sharedGateUp,
                  {plan.narrow() ? buffers.input : scratch.groupedInput, scratch.tileDescriptors, scratch.tileCount,
                   weights.gate.shared.plane0, weights.gate.shared.plane1Slot(), weights.gate.shared.meta,
                   weights.up.shared.plane0, weights.up.shared.plane1Slot(), weights.up.shared.meta,
                   scratch.expertIntermediate, weights.slotTable, weights.expertScales, scratch.groupedRoutes},
                  sharedParams, {intermediate / GGUF_STAGED_COLUMNS, plan.maximumTiles(), 1},
                  {GGUF_STAGED_THREADS, 1, 1});
      } else {
        graph.add(sharedGateUp,
                  {plan.narrow() ? buffers.input : scratch.groupedInput, scratch.tileDescriptors, scratch.tileCount,
                   weights.gate.shared.plane0, weights.gate.shared.plane1Slot(), weights.gate.shared.meta,
                   weights.up.shared.plane0, weights.up.shared.plane1Slot(), weights.up.shared.meta,
                   scratch.expertIntermediate, weights.slotTable, weights.expertScales, scratch.groupedRoutes},
                  sharedParams, {intermediate / GGUF_STAGED_COLUMNS, plan.maximumTiles(), 1}, gateUpGrid,
                  {GGUF_STAGED_THREADS, 1, 1});
      }
      graph.specialize(passFormats<4>({GGUF_FMT_MXFP8, GGUF_FMT_MXFP8, GGUF_FMT_MXFP8, GGUF_FMT_MXFP8}));
      graph.addresses(weights.chunks.planes());
    }
    if (mxfp4Int8DownEnabled()) {
      // 常驻非流式块中路由专家行严格位于 [0, rows * expertsPerToken)，MXFP8 共享专家走 BF16 下投影无需对其做 INT8 量化。
      const uint32_t quantRows = mxfp8Shared ? rows * shape.expertsPerToken : routes;
      addGgufPrefillInt8Quantize(graph, scratch.expertIntermediate, scratch.groupedCodes, scratch.groupedScales,
                                 intermediate, quantRows, routes);
      graph.add("moe_expert_int8_" + formatToken + "_down_m64",
                {scratch.groupedCodes, scratch.groupedScales, scratch.tileDescriptors, scratch.tileCount,
                 weights.down.shared.plane0, weights.down.shared.plane1Slot(), weights.down.shared.meta,
                 scratch.expertOutput, weights.slotTable, weights.expertScales},
                MoeInt8ExpertParams{intermediate, hidden, shape.experts, weights.down.routed.formatId,
                                    weights.down.shared.formatId, weights.chunks.floorSlots(),
                                    weights.chunks.chunkSlots(), routedRange, routes, shape.swigluLimit,
                                    weights.chunks.slotBytes()},
                {hidden / GGUF_TILE_COLUMNS, plan.maximumTiles(), 1}, downGrid, {128u, 1, 1});
      graph.addresses(weights.chunks.planes());
      if (mxfp8Shared) {
        const BlockExpertProjection &down = weights.down;
        graph.add("moe_expert_gguf_m" + std::to_string(plan.tileRows()) + "_down",
                  {scratch.expertIntermediate, scratch.tileDescriptors, scratch.tileCount, down.shared.plane0,
                   down.shared.plane1Slot(), down.shared.meta, scratch.expertOutput, weights.slotTable,
                   weights.expertScales},
                  MoeGgufExpertParams{intermediate, hidden, shape.experts, down.routed.formatId, down.shared.formatId,
                                      weights.chunks.floorSlots(), weights.chunks.chunkSlots(), MOE_TILES_SHARED, 0.0f,
                                      weights.chunks.slotBytes()},
                  {hidden / GGUF_TILE_COLUMNS, plan.maximumTiles(), 1}, downGrid, {GGUF_STAGED_THREADS, 1, 1});
        graph.specialize(passFormats<2>({GGUF_FMT_MXFP8, GGUF_FMT_MXFP8}));
        graph.addresses(weights.chunks.planes());
      }
    } else {
      const BlockExpertProjection &down = weights.down;
      graph.add("moe_expert_gguf_m" + std::to_string(plan.tileRows()) + "_down",
                {scratch.expertIntermediate, scratch.tileDescriptors, scratch.tileCount, down.shared.plane0,
                 down.shared.plane1Slot(), down.shared.meta, scratch.expertOutput, weights.slotTable,
                 weights.expertScales},
                MoeGgufExpertParams{intermediate, hidden, shape.experts, down.routed.formatId, down.shared.formatId,
                                    weights.chunks.floorSlots(), weights.chunks.chunkSlots(), MOE_TILES_ALL, 0.0f,
                                    weights.chunks.slotBytes()},
                {hidden / GGUF_TILE_COLUMNS, plan.maximumTiles(), 1}, downGrid, {GGUF_STAGED_THREADS, 1, 1});
      graph.specialize(passFormats<2>({down.routed.formatId, down.shared.formatId}));
      graph.addresses(weights.chunks.planes());
    }
    return;
  }
  if (plan.tileRows() > GGUF_PREFILL_INT8_ROWS)
    throw std::invalid_argument("invalid MoE int8 passes: expert tiles past the int8 tile's rows");
  graph.add("moe_gather_int8",
            {scratch.inputCodes, scratch.inputScales, scratch.groupedRoutes, scratch.tileDescriptors,
             scratch.tileCount, scratch.groupedCodes, scratch.groupedScales},
            MoeGatherInt8Params{hidden, shape.routesPerToken(), rows, routes},
            {plan.maximumTiles(), hidden / 256, 1});
  const std::string slices(compiledRouting(shape).slicesSuffix);
  const auto pass = [&](const char *name, const BlockExpertProjection &p, uint32_t k, uint32_t n,
                        const metal::MetalBuffer &output) {
    const std::string formatToken =
        p.routed.formatId == p.shared.formatId ? std::string(p.routed.name())
                                               : std::string(p.routed.name()) + "_" + p.shared.name();
    graph.add("moe_expert_int8_" + formatToken + "_" + name + slices,
              {scratch.groupedCodes, scratch.groupedScales, scratch.tileDescriptors, scratch.tileCount,
               p.shared.plane0, p.shared.plane1Slot(), p.shared.meta, output, weights.slotTable,
               weights.expertScales},
              MoeInt8ExpertParams{k, n, shape.experts, p.routed.formatId, p.shared.formatId,
                                  weights.chunks.floorSlots(), weights.chunks.chunkSlots(), MOE_TILES_ALL, routes,
                                  shape.swigluLimit, weights.chunks.slotBytes()},
              {n / GGUF_TILE_COLUMNS, plan.maximumTiles(), 1}, {GGUF_PREFILL_INT8_THREADS, 1, 1});
    graph.addresses(weights.chunks.planes());
  };
  pass("gate", weights.gate, hidden, intermediate, scratch.expertIntermediate);
  pass("up", weights.up, hidden, intermediate, scratch.expertIntermediate);
  addGgufPrefillInt8Quantize(graph, scratch.expertIntermediate, scratch.groupedCodes, scratch.groupedScales,
                             intermediate, routes, routes);
  pass("down", weights.down, intermediate, hidden, scratch.expertOutput);
}

// The combine, or with `convolution` the combine running a verify step's
// convolution of its rows (MoeCombineConvolution).
void addCombine(metal::CommandGraph &graph, const MoeBuffers &buffers, const MoePlan &plan,
                const MoeCombineConvolution *convolution) {
  const MoeShape shape = plan.shape();
  const MoeScratch &scratch = buffers.scratch;
  const MoeCombineParams params{plan.rows(), shape.hiddenSize, shape.routesPerToken()};
  if (convolution) {
    MoE::addCombineConvolution(
        graph, {scratch.expertOutput, scratch.routeRows, scratch.routingWeights, buffers.residual, params},
        *convolution);
    return;
  }
  if (shape.hiddenSize % 4u == 0u) {
    const uint32_t hidden4 = shape.hiddenSize / 4u;
    graph.add("moe_combine_vec4",
              {scratch.expertOutput, scratch.routeRows, scratch.routingWeights, buffers.residual, buffers.output},
              params, {plan.rows(), (hidden4 + 255u) / 256u, 1}, {256u, 1, 1});
    return;
  }
  graph.add("moe_combine",
            {scratch.expertOutput, scratch.routeRows, scratch.routingWeights,
             buffers.residual, buffers.output},
            params, {plan.rows(), shape.hiddenSize / 256, 1});
}

} // namespace

void MoE::addRouting(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &weights,
                     const MoePlan &plan) {
  const MoeShape shape = plan.shape();
  const uint32_t rows = plan.rows();
  validate(weights, shape);
  const MoeWorkspace &required = plan.workspace();
  const uint64_t hiddenRows = uint64_t{rows} * shape.hiddenSize * sizeof(uint16_t);
  requireBytes(buffers.input, uint64_t{plan.inputRows()} * shape.hiddenSize * sizeof(uint16_t), "MoE input");
  requireBytes(buffers.residual, hiddenRows, "MoE residual");
  requireBytes(buffers.output, hiddenRows, "MoE output");
  const MoeScratch &scratch = buffers.scratch;
  for (const MoeScratchField &field : kMoeScratchFields)
    requireBytes(scratch.*field.buffer, required.*field.bytes, field.name);
  // A decode step's lanes' rows, which the selector writes on the device.
  MoeGroupParams group = groupParams(plan, weights);
  const uint32_t lanes = buffers.lanes;
  if (lanes > SPLASH_MAXIMUM_BATCH_WIDTH) throw std::invalid_argument("a MoE step has more lanes than a batch");
  if (lanes) requireBytes(buffers.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "MoE lane rows");
  group.lanes = lanes;
  MoE::addRoutes(graph, buffers.input, weights.router, weights.sharedScalarGate, weights.selectionBias,
                 scratch.groupedInput, scratch.selectedExperts, scratch.routingWeights, rows, shape,
                 plan.configuration().ggufRouterTile, weights.visualSelectionBias, buffers.visualMask);
  // 批感知专家重路由（Pico OEA）：仅对多道解码（或显式单道质量标定）且满足最小行数门槛的 SqrtSoftplusNormalized 块原地重选。
  if (shape.router == MoeRouter::SqrtSoftplusNormalized && shape.sharedSlices == 1 && shape.expertsPerToken <= 16u &&
      (lanes >= 2u || (lanes == 1u && moeOeaSoloEnabled()))) {
    const OeaConfig oea = moeOeaConfig(shape.expertsPerToken);
    if (oea.enabled() && rows >= oea.minRows) {
      const char *oeaKernel = shape.routerWidth() == SPLASH_MOE_WIDE_EXPERT_SLOTS ? "moe_route_oea_e512_sqrtsoftplus_s1"
                                                                                  : "moe_route_oea_sqrtsoftplus_s1";
      graph.add(oeaKernel,
                {scratch.groupedInput, weights.selectionBias, scratch.selectedExperts, scratch.routingWeights,
                 buffers.laneRows},
                MoeOeaRouteParams{rows, shape.experts, shape.expertsPerToken, oea.k0, oea.kp, oea.minRows, lanes, 0u,
                                  shape.routeScale},
                {1, 1, 1}, {256, 1, 1});
    }
  }
  // The expert passes launch the live tiles alone, on grids the grouping
  // writes with the tile count: a one-lane 35B decode step fills a median of
  // 30 of the 65 tiles it could, and the idle ones' threadgroups, returning at
  // once, still cost up to 4.8% of a decode cycle (40-core M3 Max). A
  // streamed grouping puts the tiles of experts the slot table marks absent
  // last (MoeTileCount) and copies the table into expertSlots.
  std::vector<metal::MetalBuffer> grouping{scratch.selectedExperts, scratch.tileDescriptors, scratch.tileCount,
                                           scratch.groupedRoutes, scratch.routeRows, weights.slotTable,
                                           scratch.expertSlots};
  if (lanes) grouping.push_back(buffers.laneRows);
  graph.add(routingKernel(lanes ? "moe_group_routes_verified" : "moe_group_routes", shape,
                          &CompiledMoeRouting::slicesSuffix),
            std::move(grouping), group, {1, 1, 1}, {shape.routerWidth(), 1, 1});
}

// A streamed block's gather and passes over the experts resident before its
// load, on the grouping's copy of their slots.
void MoE::addResident(metal::CommandGraph &graph, const MoeBuffers &buffers,
                      const BlockMoeWeights &weights, const MoePlan &plan) {
  if (!weights.stream) throw std::invalid_argument("a resident MoE block's experts run after its routing alone");
  addGather(graph, buffers, plan);
  addExperts(graph, buffers, weights, buffers.scratch.expertSlots, plan, groupParams(plan, weights),
             MOE_TILES_RESIDENT);
}

// A streamed block's passes over the experts its load brought, on the load
// slot table, after addResident's beside the load; a resident block's gather
// and passes over every expert. Then the combine.
void MoE::addRouted(metal::CommandGraph &graph, const MoeBuffers &buffers,
                    const BlockMoeWeights &weights, const MoePlan &plan,
                    const MoeCombineConvolution *convolution) {
  const MoeGroupParams group = groupParams(plan, weights);
  if (weights.stream) {
    addExperts(graph, buffers, weights, weights.loadSlotTable, plan, group, MOE_TILES_LOADED);
  } else if (plan.configuration().int8Passes) {
    addInt8Experts(graph, buffers, weights, plan);
  } else {
    addGather(graph, buffers, plan);
    addExperts(graph, buffers, weights, weights.slotTable, plan, group, MOE_TILES_ALL);
  }
  addCombine(graph, buffers, plan, convolution);
}

void MoE::addCombineConvolution(metal::CommandGraph &graph, const MoeCombine &combine,
                                const MoeCombineConvolution &convolution) {
  const MoeCombineConvolution &c = convolution;
  // A lane's rows are a threadgroup's, its verify block's at most.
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
      ShortConvolution::verifyParams(c.buffers, c.shape, c.stateIn, c.state, c.layout, c.rows, c.tree, c.tape);
  const auto in = laneBindings(c.stateIn);
  graph.add("moe_combine_convolution",
            {combine.expertOutput, combine.routeRows, combine.routingWeights, combine.residual, in[0], in[1], in[2],
             in[3], in[4], in[5], in[6], in[7], c.buffers.taps, c.buffers.residual, c.buffers.output, c.layout, c.tree,
             c.tape},
            MoeCombineConvolutionParams{sums, p},
            {c.shape.channels / MOE_COMBINE_CONVOLUTION_CHANNELS, c.rows.sequences, 1},
            {MOE_COMBINE_CONVOLUTION_CHANNELS, c.rows.bound, 1});
}

// 功能：执行 MoE 路由器打分与专家 Top-K 选路；当视觉掩码与视觉偏置均提供时对图像行切换 bias_vl。
// 参数：graph 计算图；input 隐状态输入；router/sharedScalarGate 路由与共享门权重；selectionBias 文本偏置；
//      scores/selected/routingWeights 路由暂存与输出；rows 行数；shape MoE 形状；routerTile 浮点瓦片；
//      visualSelectionBias 视觉偏置（可选）；visualMask 逐行视觉掩码（可选）。
// 返回值：无。
void MoE::addRoutes(metal::CommandGraph &graph, const metal::MetalBuffer &input, const QuantizedSegment &router,
                    const QuantizedSegment &sharedScalarGate, const metal::MetalBuffer &selectionBias,
                    const metal::MetalBuffer &scores,
                    const metal::MetalBuffer &selected, const metal::MetalBuffer &routingWeights, uint32_t rows,
                    MoeShape shape, FloatTile routerTile, const metal::MetalBuffer &visualSelectionBias,
                    const metal::MetalBuffer &visualMask) {
  // The router's fp32 scores, in the format its checkpoint holds it
  // (BlockMoeWeights), in rows of routerWidth() expert slots, as the select
  // kernel of that width reads, which weights gated shared slices by the
  // sigmoid of the input's product with the scalar gate.
  const uint32_t width = shape.routerWidth();
  addGgufFloat(graph, input, router, scores, rows, width, 0, FloatOutput::Float32, routerTile);
  const MoeRouteParams route{rows, shape.hiddenSize, shape.experts, shape.expertsPerToken, shape.routeScale};
  std::string select = routingKernel("moe_route_select_f32", shape, &CompiledMoeRouting::selectSuffix);
  if (shape.selectionBias) {
    graph.add(select, {scores, selectionBias, selected, routingWeights}, MoeBiasedRouteParams{route, shape.routedScale},
              {rows, 1, 1}, {width, 1, 1});
    return;
  }
  std::vector<metal::MetalBuffer> bindings{scores};
  if (shape.sharedGate) bindings.insert(bindings.end(), {input, sharedScalarGate.plane0});
  if (shape.router == MoeRouter::SqrtSoftplusNormalized) {
    requireBytes(selectionBias, uint64_t{shape.experts} * sizeof(float), "MoE selection bias");
    bindings.push_back(selectionBias);
    if (visualSelectionBias && visualMask) {
      requireBytes(visualSelectionBias, uint64_t{shape.experts} * sizeof(float), "MoE visual selection bias");
      requireBytes(visualMask, uint64_t{rows}, "MoE visual mask");
      bindings.push_back(visualSelectionBias);
      bindings.push_back(visualMask);
      select += "_vl";
    }
  }
  bindings.insert(bindings.end(), {selected, routingWeights});
  graph.add(select, std::move(bindings), route, {rows, 1, 1}, {width, 1, 1});
}

uint32_t MoE::expertLoadGroups(const MoeExpertLoadParams &params) noexcept {
  uint64_t groups = 0;
  // A row tile's spans of groups each (moe_expert_load).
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
  MoeExpertLoadParams load = params;
  load.floor_slots = chunks.floorSlots();
  load.chunk_slots = chunks.chunkSlots();
  graph.add("moe_expert_load", {staging, slots, sources}, load, {expertLoadGroups(params), jobs, 3}, grid,
            {MOE_EXPERT_LOAD_THREADS, 1, 1});
  graph.addresses(chunks.planes(), true);
}

ExpertChunks ExpertChunks::of(std::vector<metal::MetalBuffer> planes, uint32_t floorSlots, uint32_t chunkSlots,
                              uint32_t slots, const QuantizedSegment &gate, const QuantizedSegment &up,
                              const QuantizedSegment &down, uint32_t slotBytes) {
  if (planes.empty() || planes.size() % MOE_EXPERT_CHUNK_ADDRESSES ||
      planes.size() > uint64_t{MOE_EXPERT_CHUNK_ADDRESSES} * MOE_EXPERT_MAX_CHUNKS)
    throw std::invalid_argument("MoE expert chunks take 1 to " + std::to_string(MOE_EXPERT_MAX_CHUNKS) + " chunks of " +
                                std::to_string(MOE_EXPERT_CHUNK_ADDRESSES) + " planes");
  const uint64_t count = planes.size() / MOE_EXPERT_CHUNK_ADDRESSES;
  const uint64_t capacity = floorSlots + (count - 1) * chunkSlots;
  if (!floorSlots || !chunkSlots || capacity < slots)
    throw std::invalid_argument("MoE expert chunks hold " + std::to_string(capacity) + " slots, the block " +
                                std::to_string(slots));
  if (!slots) throw std::invalid_argument("MoE routed experts have no slots");
  // The slots chunk `chunk` holds of the block's: the floor's, then each
  // elastic chunk's from slot floorSlots on, none past the block's.
  const auto held = [&](uint64_t chunk) {
    if (!chunk) return std::min(floorSlots, slots);
    const uint64_t first = floorSlots + (chunk - 1) * chunkSlots;
    return first < slots ? static_cast<uint32_t>(std::min<uint64_t>(chunkSlots, slots - first)) : 0u;
  };
  uint32_t z = 0;
  for (const auto &[routed, name] : {std::tuple{&gate, "gate"}, std::tuple{&up, "up"}, std::tuple{&down, "down"}}) {
    if (routed->isFloat() || routed->formatId >= GGUF_FMT_COUNT || !routed->outputSize || routed->outputSize % slots)
      throw std::invalid_argument(std::string("MoE expert ") + name + " is not planes of a GGUF format in rows of " +
                                  std::to_string(slots) + " slots");
    const QuantFormat &format = routed->format();
    const uint32_t rows = routed->outputSize / slots;
    const uint32_t groups = routed->inputSize / 32, units = groups / format.meta_groups;
    for (const auto &[plane, blocks, unitBytes, what] :
         {std::tuple{0u, groups, format.plane0_bytes, "plane0"}, std::tuple{1u, groups, format.plane1_bytes, "plane1"},
          std::tuple{2u, units, format.meta_bytes, "meta"}}) {
      // A plane's bytes of a segment of `segmentRows` rows.
      const auto bytesOf = [&](uint64_t segmentRows) {
        return segmentRows && unitBytes
                   ? (quant_tile_index(static_cast<uint32_t>(segmentRows - 1), blocks - 1, blocks) + 1) * unitBytes
                   : 0;
      };
      // Of an expert, which a slot of slotBytes holds with its other planes.
      const uint64_t expert = bytesOf(rows);
      if (slotBytes && expert > slotBytes)
        throw std::invalid_argument(std::string("MoE expert ") + name + " " + what + " takes " +
                                    std::to_string(expert) + " bytes, more than a slot's " +
                                    std::to_string(slotBytes));
      for (uint64_t chunk = 0; chunk < count; ++chunk) {
        const uint32_t chunkHeld = held(chunk);
        const metal::MetalBuffer &view = planes[chunk * MOE_EXPERT_CHUNK_ADDRESSES + z * 3 + plane];
        const uint64_t bytes = !chunkHeld   ? 0
                               : slotBytes ? uint64_t{chunkHeld - 1} * slotBytes + expert
                                           : bytesOf(uint64_t{chunkHeld} * rows);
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
  for (uint64_t live = 1; live <= count; ++live)
    chunks.live_->planes.push_back(std::make_shared<const std::vector<metal::MetalBuffer>>(
        planes.begin(), planes.begin() + static_cast<std::ptrdiff_t>(live * MOE_EXPERT_CHUNK_ADDRESSES)));
  chunks.live_->count.store(static_cast<uint32_t>(count), std::memory_order_release);
  chunks.floorSlots_ = floorSlots;
  chunks.chunkSlots_ = chunkSlots;
  chunks.slots_ = slots;
  chunks.slotBytes_ = slotBytes;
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
  if (!rows || rows > SPLASH_PREFILL_TOKEN_BUDGET)
    throw std::invalid_argument("invalid MoE rows");
  return MoePlan(shape, rows, config);
}

// 功能：构造跨分块合并的 MoE 预填充执行计划，放宽行数上限至 kMaximumGroupedMoeRows（8192）。
// 参数：shape MoE 形状定义；rows 合并行数（1..8192）；config MoE 瓦片与精度配置。
// 返回值：已计算工作区大小与最大瓦片数的 MoePlan。
MoePlan MoE::groupedPlan(MoeShape shape, uint32_t rows, MoeConfig config) {
  if (!rows || rows > kMaximumGroupedMoeRows)
    throw std::invalid_argument("invalid grouped MoE rows");
  return MoePlan(shape, rows, config);
}

// 功能：计算跨分块合并 MoE 在 M32/M64 瓦片及可选 INT8 预填充路径下的统一工作区字节上界。
// 参数：shape MoE 形状；maxRows 最大合并行数（1..kMaximumGroupedMoeRows）；includeInt8 是否包含 INT8 暂存缓冲。
// 返回值：各字段取最大值后的 MoeWorkspace。
MoeWorkspace MoE::groupedWorkspace(MoeShape shape, uint32_t maxRows, bool includeInt8) {
  if (!maxRows || maxRows > kMaximumGroupedMoeRows)
    throw std::invalid_argument("invalid grouped MoE rows");
  MoeWorkspace bound = workspaceFor(shape, maxRows, static_cast<uint32_t>(MoeExpertTile::M32), false, false);
  const auto merge = [&](const MoeWorkspace &candidate) {
    for (const auto field : kMoeWorkspaceFields) bound.*field = std::max(bound.*field, candidate.*field);
  };
  if (shape.sharedSlices != 2)
    merge(workspaceFor(shape, maxRows, static_cast<uint32_t>(MoeExpertTile::M64), false, false));
  if (includeInt8) {
    merge(workspaceFor(shape, maxRows, static_cast<uint32_t>(MoeExpertTile::M32), true, false));
    if (shape.sharedSlices != 2)
      merge(workspaceFor(shape, maxRows, static_cast<uint32_t>(MoeExpertTile::M64), true, false));
  }
  return bound;
}

} // namespace splash::ops

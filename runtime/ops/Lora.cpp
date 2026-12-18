#include "ops/Lora.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/Lora.h"
#include "ops/BufferExtent.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace splash::ops::lora {
namespace {

// A kernel's B rows of a segment's `columns` columns.
void requireB(const metal::MetalBuffer &b, uint32_t columns, uint32_t rank) {
  if (columns % GGUF_STAGED_COLUMNS || !rank || rank % GGUF_STAGED_STEP)
    throw std::invalid_argument("a LoRA update takes whole column tiles and whole steps of rank");
  requireBytes(b, uint64_t{columns} * rank * sizeof(uint16_t), "LoRA B");
}

// The small decode kernel splits K across simdgroups. For prefill, choose
// the same float tile for a chunk and its tails whenever the tile fits.
void addDown(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer x, uint32_t rows,
             const ProjectionLora &update, metal::MetalBuffer t, bool decode) {
  const uint32_t inputs = update.a.inputSize, values = update.values();
  requireBytes(x, uint64_t{rows} * inputs * sizeof(uint16_t), "LoRA down input");
  requireBytes(t, rowsBytes(rows, values), "LoRA t");
  if (decode && rows <= kMaximumStagedRows) {
    const GgufFloatParams params{rows, inputs, {values, 0}, {values, values}, {0, 0}, 0};
    graph.add("gguf_float_few_bf16_bf16", {x, update.a.plane0, t, update.a.plane0, t}, params,
              {values / 8, (rows + 7) / 8, 1}, {32 * GGUF_FLOAT_FEW_SPLITS, 1, 1});
    return;
  }
  FloatTile tile = linear.ggufFloatTile(SPLASH_PREFILL_TOKEN_BUDGET, values, GGUF_FMT_BF16);
  if (tile == FloatTile::NeuralAccelerator && (rows < 16 || inputs % 32)) tile = FloatTile::Simdgroup;
  addGgufFloat(graph, std::move(x), update.a, std::move(t), rows, values, 0, FloatOutput::BFloat16, tile,
               linear.ggufFloatRowsFirst(rows, inputs));
}

} // namespace

void addUpdate(metal::CommandGraph &graph, const Linear &linear, const LinearBuffers &buffers, const Projection &p,
               const LinearPlan &plan, metal::MetalBuffer sums, bool decode) {
  const auto epilogue = plan.workload().epilogue;
  const auto destination = plan.destination();
  const uint32_t rows = plan.workload().rows;
  const auto &aux = epilogue == LinearEpilogue::UpWithGate ? buffers.gateScratch : buffers.residual;
  const auto &y = buffers.output;
  const auto &t = buffers.scratch.loraDown;
  const ProjectionLora &update = p.lora;
  const auto &segments = p.blocks().segments;
  if (!update || update.segments.size() != segments.size() || !rows)
    throw std::invalid_argument("a LoRA update holds one segment per segment of its projection");
  if (epilogue != LinearEpilogue::None && epilogue != LinearEpilogue::Residual &&
      epilogue != LinearEpilogue::UpWithGate)
    throw std::invalid_argument("a LoRA tile runs a plain, residual or up-with-gate epilogue");
  if (destination == FloatOutput::Float32 && epilogue != LinearEpilogue::None)
    throw std::invalid_argument("an fp32 LoRA tile takes no epilogue");
  const uint64_t values = uint64_t{rows} * p.outputSize;
  requireBytes(sums, values * sizeof(float), "LoRA sums");
  requireBytes(y, values * elementBytes(destination), "LoRA output");
  if (epilogue != LinearEpilogue::None)
    requireBytes(aux, values * sizeof(uint16_t), epilogue == LinearEpilogue::Residual ? "LoRA residual" : "LoRA gate");
  addDown(graph, linear, buffers.input, rows, update, t, decode);
  const std::string kernel = kernelInstance(epilogue == LinearEpilogue::None       ? "lora_tile_a"
                                            : epilogue == LinearEpilogue::Residual ? "lora_tile_r"
                                                                                   : "lora_tile_g",
                                            destination);
  // Every segment's rows take the epilogue, a segment without a correction its sums alone: up to three consecutive
  // segments a dispatch, each correction's B in its slot, a slot without one binding another buffer no tile reads.
  constexpr size_t kDispatchSegments = std::extent_v<decltype(LoraTileParams::cols)>;
  for (size_t first = 0; segments.size() > first; first += kDispatchSegments) {
    const size_t count = std::min(kDispatchSegments, segments.size() - first);
    LoraTileParams params{rows, p.outputSize, {0, 0, 0}, segments[first].columnOffset,
                          GgufLora{update.rank, update.values(), 0, {0, 0, 0}}};
    std::array<metal::MetalBuffer, kDispatchSegments> b{};
    uint32_t columnTiles = 0;
    for (size_t k = 0; k < count; ++k) {
      const QuantizedSegment &s = segments[first + k];
      const ProjectionLora::Segment &segment = update.segments[first + k];
      params.cols[k] = s.outputSize;
      columnTiles += (s.outputSize + GGUF_STAGED_COLUMNS - 1) / GGUF_STAGED_COLUMNS;
      if (!segment.b) continue;
      requireB(segment.b, s.outputSize, update.rank);
      params.lora.flags |= 1u << k;
      params.lora.t_offset[k] = segment.slot * update.rank;
      b[k] = segment.b;
    }
    const metal::MetalBuffer spare = b[0] ? b[0] : b[1] ? b[1] : b[2] ? b[2] : t;
    graph.add(kernel,
              {sums, t, b[0] ? b[0] : spare, b[1] ? b[1] : spare, b[2] ? b[2] : spare,
               epilogue == LinearEpilogue::None ? sums : aux, y},
              params, {columnTiles, (rows + kTileRows - 1) / kTileRows, 1}, {32, 1, 1});
  }
}

void replaceSharedOutput(metal::CommandGraph &graph, const MoeBuffers &buffers, const MoePlan &plan) {
  const MoeShape shape = plan.shape();
  if (shape.sharedSlices != 1) throw std::invalid_argument("a shared projection replaces one expert");
  const uint32_t rows = plan.rows(), hidden = shape.hiddenSize, stride = shape.routesPerToken();
  const auto &scratch = buffers.scratch;
  requireBytes(buffers.output, uint64_t{rows} * hidden * sizeof(uint16_t), "shared expert output");
  requireBytes(scratch.routeRows, uint64_t{rows} * stride * sizeof(uint32_t), "shared expert route rows");
  requireBytes(scratch.expertOutput, plan.workspace().expertOutputBytes, "grouped expert output");
  graph.add("lora_shared_output", {buffers.output, scratch.routeRows, scratch.expertOutput},
            MoeCombineParams{rows, hidden, stride}, {hidden / 256, rows, 1}, {32, 1, 1});
}

} // namespace splash::ops::lora

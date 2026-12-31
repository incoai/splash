#include "ops/Lora.hpp"

#include "metal/abi/Gguf.h"
#include "metal/abi/Lora.h"
#include "ops/BufferExtent.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops::lora {
namespace {

void requireB(const metal::MetalBuffer &b, uint32_t columns, uint32_t rank) {
  if (columns % GGUF_STAGED_COLUMNS || !rank || rank % GGUF_STAGED_STEP)
    throw std::invalid_argument("a LoRA update takes whole column tiles and whole steps of rank");
  requireBytes(b, uint64_t{columns} * rank * sizeof(uint16_t), "LoRA B");
}

// Small decode steps split K across simdgroups.
void addDown(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer x, uint32_t rows,
             const ProjectionLora &update, metal::MetalBuffer t, bool decode) {
  const uint32_t inputs = update.a.inputSize, values = update.values();
  requireBytes(x, uint64_t{rows} * inputs * sizeof(uint16_t), "LoRA down input");
  requireBytes(t, rowsBytes(rows, values), "LoRA t");
  if (decode && rows <= kSmallStepRows) {
    const GgufFloatParams params{rows, inputs, {values, 0}, {values, values}, {0, 0}, 0};
    graph.add("gguf_float_few_bf16_bf16", {x, update.a.plane0, t, update.a.plane0, t}, params,
              {values / GGUF_FLOAT_COLUMNS, (rows + GGUF_FLOAT_FEW_ROWS - 1) / GGUF_FLOAT_FEW_ROWS, 1},
              {32 * GGUF_FLOAT_FEW_SPLITS, 1, 1});
    return;
  }
  addGgufFloat(graph, std::move(x), update.a, std::move(t), rows, values, 0, FloatOutput::BFloat16,
               linear.floatPlan(rows, update.a));
}

} // namespace

void addDoraRatios(metal::CommandGraph &graph, const QuantizedSegment &base, const metal::MetalBuffer &a,
                   const metal::MetalBuffer &b, const metal::MetalBuffer &magnitude,
                   const metal::MetalBuffer &ratios, uint32_t rank, uint32_t slot,
                   const InputRotation &rotation, float baseScale, uint32_t floatFactors) {
  if (base.isTrellis())
    throw std::invalid_argument("DoRA trellis base requires decoding and rotating complete output blocks");
  if (!base.inputSize || !base.outputSize || !rank)
    throw std::invalid_argument("unsupported DoRA base or rank");
  const bool rotated = rotation && !base.isFloat();
  if (rotated && (rotation.bits || rotation.block != GGUF_ROTATION_BLOCK || base.inputSize % GGUF_ROTATION_BLOCK))
    throw std::invalid_argument("unsupported DoRA input rotation");
  if (rotated) requireBytes(rotation.signs, base.inputSize, "DoRA rotation signs");
  requireBytes(a, (uint64_t{slot} + 1) * rank * base.inputSize * ((floatFactors & 1) ? 4 : 2), "DoRA A");
  requireBytes(b, uint64_t{base.outputSize} * rank * ((floatFactors & 2) ? 4 : 2), "DoRA B");
  requireBytes(magnitude, uint64_t{base.outputSize} * sizeof(float), "DoRA magnitude");
  requireBytes(ratios, uint64_t{base.outputSize} * sizeof(float), "DoRA ratios");
  const uint32_t layout = !base.isFloat() ? 2 : base.formatId == QuantizedSegment::kFloat32 ? 0 :
                          base.formatId == GGUF_FMT_BF16 ? 1 : 3;
  graph.add("lora_dora_ratios", {base.plane0, base.plane1Slot() ? base.plane1Slot() : base.plane0,
                                base.meta ? base.meta : base.plane0, a, b, magnitude, ratios,
                                rotated ? rotation.signs : base.plane0},
            LoraDoraParams{base.inputSize, base.outputSize, rank, slot, base.kernelFormat(), layout, rotated, baseScale, floatFactors},
            {base.outputSize, 1, 1}, {128, 1, 1});
}

uint32_t addVerifyOwnerRows(metal::CommandGraph &graph, const metal::MetalBuffer &layout, const StepRows &step,
                            uint64_t laneMask, const metal::MetalBuffer &indices) {
  requireStepRows(step);
  if (!laneMask || uint32_t(std::bit_width(laneMask)) > step.lanes)
    throw std::invalid_argument("LoRA verify owner must select existing lanes");
  const uint32_t slots = std::min(step.rows, uint32_t(std::popcount(laneMask)) * step.laneCap);
  requireBytes(layout, uint64_t{step.lanes} * sizeof(SplashLaneRows), "LoRA verify layout");
  requireBytes(indices, uint64_t{slots} * sizeof(uint32_t), "LoRA verify indices");
  constexpr uint32_t threads = 32;
  graph.add("lora_verify_owner_rows", {layout, indices}, LoraLaneRowsParams{step.lanes, step.rows, laneMask, slots},
            {(slots + threads - 1) / threads, 1, 1}, {threads, 1, 1});
  return slots;
}

void addUpdates(metal::CommandGraph &graph, const Linear &linear, const LinearBuffers &buffers, const Projection &p,
                const LinearPlan &plan, metal::MetalBuffer sums, bool decode,
                std::span<const LinearLoraRows> owners) {
  const auto epilogue = plan.workload().epilogue;
  const auto destination = plan.destination();
  const uint32_t rows = plan.workload().rows;
  const auto &aux = epilogue == LinearEpilogue::UpWithGate ? buffers.gateScratch : buffers.residual;
  const auto &y = buffers.output;
  const auto &t = buffers.scratch.loraDown;
  const auto &segments = p.blocks().segments;
  const bool indexed = bool(std::ranges::find_if(owners, [](const auto &owner) { return owner.count != 0; })->indices);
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
  uint32_t firstRow = 0;
  for (const auto &owner : owners) {
    if (!owner.count) continue;
    if (bool(owner.indices) != indexed || (!indexed && owner.count > rows - firstRow))
      throw std::invalid_argument("LoRA owners must partition contiguous rows or all use indexed rows");
    if (indexed) requireBytes(owner.indices, uint64_t{owner.count} * sizeof(uint32_t), "LoRA row indices");
    const auto &indices = indexed ? owner.indices : sums;
    const auto *update = owner.update && *owner.update ? owner.update : nullptr;
    const auto *replacement = owner.replacement && *owner.replacement ? owner.replacement : nullptr;
    const uint32_t begin = indexed ? owner.indexBase : firstRow;
    if (!indexed) firstRow += owner.count;
    if (replacement) {
      requireBytes(buffers.input, uint64_t{rows} * p.inputSize * sizeof(uint16_t), "replacement input");
      for (const auto &slice : replacement->slices) {
        if (!slice.rows || slice.inputs != p.inputSize || slice.column > p.outputSize ||
            slice.rows > p.outputSize - slice.column)
          throw std::invalid_argument("saved linear replacement does not match its projection");
        requireBytes(slice.weight, uint64_t{slice.rows} * slice.inputs * (slice.float32 ? 4 : 2),
                     "replacement weight");
        if (slice.bias) requireBytes(slice.bias, uint64_t{slice.rows} * sizeof(float), "replacement bias");
        graph.add(slice.float32 ? "lora_replace_f32" : "lora_replace_bf16",
                  {buffers.input, slice.weight, slice.bias ? slice.bias : sums, sums, indices},
                  LoraReplacementParams{owner.count, slice.inputs, slice.rows, p.outputSize, slice.column,
                                        begin, rows, uint32_t(indexed), uint32_t(bool(slice.bias))},
                  {slice.rows, owner.count, 1}, {32, 1, 1});
      }
    }
    // FP32 plain sums already occupy the destination.
    if (!update && destination == FloatOutput::Float32) continue;
    if (update) {
      if (update->segments.size() != segments.size() || update->a.inputSize != p.inputSize)
        throw std::invalid_argument("a LoRA update must match its projection");
      if (!indexed && owner.count == rows) {
        addDown(graph, linear, buffers.input, rows, *update, t, decode);
      } else {
        constexpr uint32_t threads = 256;
        requireBytes(buffers.loraInput, uint64_t{owner.count} * p.inputSize * sizeof(uint16_t), "LoRA gathered rows");
        graph.add("lora_gather_rows", {buffers.input, buffers.loraInput, indices},
                  LoraGatherParams{owner.count, p.inputSize, begin, rows, indexed},
                  {(p.inputSize + threads - 1) / threads, owner.count, 1}, {threads, 1, 1});
        addDown(graph, linear, buffers.loraInput, owner.count, *update, t, decode);
      }
    }
    // Base rows and unadapted segments take just the same epilogue.
    // Beyond a single verification block, reuse B across rows on the matrix tile.
    const bool shortRows = decode && owner.count <= kShortFinishRows;
    const std::string kernel = kernelInstance(
        shortRows ? (epilogue == LinearEpilogue::None ? "lora_short_a"
                     : epilogue == LinearEpilogue::Residual ? "lora_short_r" : "lora_short_g")
                  : (epilogue == LinearEpilogue::None ? "lora_tile_a"
                     : epilogue == LinearEpilogue::Residual ? "lora_tile_r" : "lora_tile_g"),
        destination);
    constexpr size_t kDispatchSegments = std::extent_v<decltype(LoraTileParams::cols)>;
    for (size_t first = 0; first < segments.size(); first += kDispatchSegments) {
      const size_t count = std::min(kDispatchSegments, segments.size() - first);
      LoraTileParams params{owner.count, p.outputSize, {}, segments[first].columnOffset,
                            GgufLora{update ? update->rank : 0, update ? update->values() : 0, 0, {}},
                            begin, rows, indexed, 0, 0};
      std::array<metal::MetalBuffer, kDispatchSegments> b{sums, sums, sums};
      std::array<metal::MetalBuffer, kDispatchSegments> biases{sums, sums, sums}, ratios{sums, sums, sums};
      uint32_t columnTiles = 0;
      for (size_t k = 0; k < count; ++k) {
        const uint32_t columns = segments[first + k].outputSize;
        params.cols[k] = columns;
        columnTiles += (columns + GGUF_STAGED_COLUMNS - 1) / GGUF_STAGED_COLUMNS;
        if (!update) continue;
        const auto &segment = update->segments[first + k];
        if (segment.bias && segment.magnitudeRatio)
          throw std::invalid_argument("LoRA B bias and DoRA cannot be combined");
        if ((segment.bias || segment.magnitudeRatio) && !segment.b)
          throw std::invalid_argument("LoRA bias or DoRA requires a B factor");
        if (!segment.b) continue;
        if (segment.slot >= update->slots) throw std::invalid_argument("LoRA segment slot is out of range");
        if (segment.bias) {
          requireBytes(segment.bias, uint64_t{columns} * sizeof(float), "LoRA B bias");
          params.bias_flags |= 1u << k;
          biases[k] = segment.bias;
        }
        if (segment.magnitudeRatio) {
          requireBytes(segment.magnitudeRatio, uint64_t{columns} * sizeof(float), "DoRA magnitude ratio");
          params.ratio_flags |= 1u << k;
          ratios[k] = segment.magnitudeRatio;
        }
        requireB(segment.b, columns, update->rank);
        params.lora.flags |= 1u << k;
        params.lora.t_offset[k] = segment.slot * update->rank;
        b[k] = segment.b;
      }
      graph.add(kernel,
                {sums, update ? t : sums, b[0], b[1], b[2],
                 epilogue == LinearEpilogue::None ? sums : aux, y, indices,
                 biases[0], biases[1], biases[2], ratios[0], ratios[1], ratios[2]},
                params, {columnTiles, shortRows ? owner.count : (owner.count + kTileRows - 1) / kTileRows, 1},
                {shortRows ? 256u : 32u, 1, 1});
    }
  }
  if (!indexed && firstRow != rows) throw std::invalid_argument("LoRA owners must cover every row");
}

void addOwnedHead(metal::CommandGraph &graph, const metal::MetalBackend &backend, const Linear &linear,
                  const Projection &head, const LinearBuffers &buffers, uint32_t rows,
                  std::span<const LinearLoraRows> owners, LogitFinishValues finish) {
  uint32_t first = 0;
  for (const auto &owner : owners) {
    if (!owner.count) continue;
    if (owner.indices)
      requireBytes(owner.indices, uint64_t{owner.count} * sizeof(uint32_t), "head owner indices");
    const auto &projection = owner.savedHead ? *owner.savedHead : head;
    for (uint32_t offset = 0; offset < owner.count;) {
      uint32_t count = std::min(owner.count - offset, kMaximumDecodeTileRows);
      const auto &scratch = buffers.scratch;
      while (count > 1) {
        const uint32_t storage = linear.plan(projection, count).storageRows();
        if (uint64_t{storage} * head.inputSize * sizeof(uint16_t) <= scratch.savedHeadInput.sizeBytes() &&
            uint64_t{storage} * head.outputSize * sizeof(float) <= scratch.savedHeadOutput.sizeBytes()) break;
        --count;
      }
      const uint32_t begin = owner.indices ? owner.indexBase : first + offset;
      const auto indices = owner.indices
          ? backend.view(owner.indices, uint64_t{offset} * sizeof(uint32_t), uint64_t{count} * sizeof(uint32_t))
          : buffers.input;
      const auto plan = linear.plan(projection, count);
      requireBytes(scratch.savedHeadInput, uint64_t{plan.storageRows()} * head.inputSize * sizeof(uint16_t),
                   "saved head input");
      requireBytes(scratch.savedHeadOutput, uint64_t{plan.storageRows()} * head.outputSize * sizeof(float),
                   "saved head output");
      const LoraGatherParams inParams{count, head.inputSize, begin, rows, uint32_t(bool(owner.indices))};
      graph.add("lora_gather_rows", {buffers.input, scratch.savedHeadInput, indices}, inParams,
                {(head.inputSize + 255) / 256, count, 1}, {256, 1, 1});
      const LinearLoraRows packed{count, owner.update, {}, 0, nullptr, owner.replacement};
      linear.add(graph, {.input = scratch.savedHeadInput, .output = scratch.savedHeadOutput, .scratch = scratch,
                         .loraInput = buffers.loraInput}, projection, plan, nullptr, std::span(&packed, 1));
      const LoraHeadScatterParams outParams{{count, head.outputSize, begin, rows, uint32_t(bool(owner.indices))},
                                             owner.savedHead && owner.tokenizerSize ? owner.tokenizerSize
                                                 : finish.tokens ? finish.tokens
                                                 : owner.tokenizerSize ? owner.tokenizerSize : head.outputSize,
                                             finish.softcap};
      graph.add("lora_scatter_f32_rows", {scratch.savedHeadOutput, buffers.output, indices}, outParams,
                {(head.outputSize + 255) / 256, count, 1}, {256, 1, 1});
      offset += count;
    }
    if (!owner.indices) first += owner.count;
  }
}

void replaceSharedOutput(metal::CommandGraph &graph, const MoeBuffers &buffers, const MoePlan &plan,
                         std::span<const LinearLoraRows> owners) {
  const MoeShape shape = plan.shape();
  if (shape.sharedSlices != 1) throw std::invalid_argument("a shared projection replaces one expert");
  const uint32_t rows = plan.rows(), hidden = shape.hiddenSize, stride = shape.routesPerToken();
  const auto &scratch = buffers.scratch;
  requireBytes(buffers.output, uint64_t{rows} * hidden * sizeof(uint16_t), "shared expert output");
  requireBytes(scratch.routeRows, uint64_t{rows} * stride * sizeof(uint32_t), "shared expert route rows");
  requireBytes(scratch.expertOutput, plan.workspace().expertOutputBytes, "grouped expert output");
  const auto scatter = [&](uint32_t count, uint32_t first, const metal::MetalBuffer &indices) {
    if (!count) return;
    if (indices) requireBytes(indices, uint64_t{count} * sizeof(uint32_t), "shared expert owner indices");
    graph.add("lora_shared_output",
              {buffers.output, scratch.routeRows, scratch.expertOutput, indices ? indices : scratch.routeRows},
              LoraSharedOutputParams{hidden, stride, rows, first, uint32_t(bool(indices))},
              {hidden / 256, count, 1}, {32, 1, 1});
  };
  if (owners.empty()) {
    scatter(rows, 0, {});
    return;
  }
  uint32_t first = 0;
  for (const auto &owner : owners) {
    if ((owner.update && bool(*owner.update)) || (owner.replacement && bool(*owner.replacement)))
      scatter(owner.count, owner.indices ? owner.indexBase : first, owner.indices);
    if (!owner.indices) first += owner.count;
  }
}

} // namespace splash::ops::lora

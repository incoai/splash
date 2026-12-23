#include "diffusion/Operators.hpp"

#include "metal/abi/QuantFormat.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;
using ops::requireBytes;

// Makes `rows` rows of `params.inputs` values from one of the kernel's sources.
void addRows(metal::CommandGraph &graph, uint32_t source, bool rotated, const MetalBuffer &from,
             const MetalBuffer &norm, const Modulation &modulation, const ProjectionRows &output, uint32_t rows,
             const DiffusionRowsParams &params, bool centered = false) {
  const bool quantized = output.quantized();
  const uint64_t values = uint64_t{rows} * params.inputs;
  requireBytes(from, values * (source == DIFFUSION_ROWS_VALUES ? 2 : sizeof(float)), "projection source");
  requireBytes(output.values, values * (quantized ? 1 : 2), "projection rows");
  if (quantized)
    requireBytes(output.scales, uint64_t{rows} * (output.ane ? sizeof(_Float16) : sizeof(float)),
                 "projection row scales");
  // What the kernel does not read binds the source.
  graph.add(quantized ? "diffusion_rows_int8" : "diffusion_rows_bf16",
            {from, from, norm ? norm : from, norm ? modulation.table : from, norm ? modulation.classes : from,
             output.values, quantized ? output.scales : from},
            params, {rows, 1, 1}, {tiles(params.inputs, DIFFUSION_ROTATION * DIFFUSION_ROW_GROUPS) * 32, 1, 1});
  graph.specialize({{DIFFUSION_ROWS_CONSTANT_SOURCE, source},
                    {DIFFUSION_ROWS_CONSTANT_ROTATED, rotated},
                    {DIFFUSION_ROWS_CONSTANT_CENTERED, centered},
                    {DIFFUSION_ROWS_CONSTANT_ANE, output.ane}});
}

// What the epilogues of heads and of a gated residual take.
DiffusionProjectionParams headParams(const Heads &heads, const HeadTensors &output, uint32_t outputs) {
  if (outputs != (heads.queries + 2 * heads.keys) * heads.size)
    throw std::invalid_argument("a projection into heads has one output a dimension of each");
  const uint32_t planes = headPlanes(heads.size);
  DiffusionProjectionParams params{};
  params.query_heads = heads.queries * planes;
  params.key_heads = heads.keys * planes;
  params.head_stride = output.headRows * (heads.size / planes);
  params.rotary = heads.rotary;
  params.epsilon = heads.epsilon;
  return params;
}
// Normalizes and rotates `rows` rows' queries and keys that lie in planes, once
// their projection has written both.
void addWideHeads(metal::CommandGraph &graph, DiffusionProjectionParams params, uint32_t rows, const Heads &heads,
                  const HeadTensors &output) {
  if (headPlanes(heads.size) == 1) return;
  if (heads.keys != heads.queries || heads.rotary != heads.size || heads.neighbours)
    throw std::invalid_argument("heads of 256 dimensions rotate whole, i with 128 + i, and share no keys");
  requireBytes(heads.angles, uint64_t{rows} * heads.rotary * sizeof(float), "rotary angles");
  params.rows = rows;
  graph.add("diffusion_wide_heads", {output.queries, output.keys, heads.queryNorm, heads.keyNorm, heads.angles},
            params, {tiles(rows, DIFFUSION_TILE_ROWS), heads.queries, 2}, {DIFFUSION_TILE_SIMDGROUPS * 32, 1, 1});
}
DiffusionProjectionParams residualParams(const Modulation &modulation) {
  DiffusionProjectionParams params{};
  params.gate_row = modulation.firstRow + kGateRow;
  return params;
}

// The adapter of a projection, if it has one with an update.
const ProjectionAdapter *adapterOf(const ProjectionCall &call) {
  return call.adapter && *call.adapter ? call.adapter : nullptr;
}

// The dispatch of a projection's product through `kernel`, whose epilogue reads
// and writes the buffers of `epilogue` and its own fields of `params`, once its
// adapter's rows are there. An epilogue that adds to its output takes the inputs
// in `parts`, a dispatch each, the first with the bias and the update.
void addProduct(metal::CommandGraph &graph, const ProjectionCall &call, const char *kernel, uint32_t outputs,
                DiffusionProjectionParams params, const Heads &heads, std::initializer_list<MetalBuffer> epilogue,
                uint32_t parts = 1) {
  const ProjectionWeights &w = call.weights;
  const ProjectionAdapter *adapter = adapterOf(call);
  const bool quantized = call.rows.quantized(), mixed = quantized != w.quantized();
  if (!call.count || (w.quantized() && w.inputs % DIFFUSION_ROTATION) || w.outputs % DIFFUSION_TILE_OUTPUTS)
    throw std::invalid_argument("a diffusion projection takes rows, int8 inputs in whole 256 and outputs in whole 128");
  if ((mixed && quantized) || (adapter && adapter->down.quantized() != quantized))
    throw std::invalid_argument("int8 rows meet int8 weights alone, and adapters rows of their own type");
  requireBytes(call.rows.values, uint64_t{paddedRows(call.count)} * w.inputs * (quantized ? 1 : 2), "projection input");
  if (quantized) requireBytes(call.rows.scales, paddedRows(call.count) * sizeof(float), "projection input scales");
  requireBytes(w.values, uint64_t{w.outputs} * w.inputs * (w.quantized() ? 1 : 2), "projection weights");
  params.rows = call.count;
  params.stride = w.inputs;
  params.outputs = outputs;
  // What a kernel does not read binds the rows.
  const MetalBuffer &unread = call.rows.values;
  const auto orUnread = [&](const MetalBuffer &buffer) { return buffer ? buffer : unread; };
  metal::BufferList buffers{call.rows.values, w.values, orUnread(call.rows.scales), orUnread(w.scales),
                            orUnread(w.bias)};
  if (adapter) {
    const ProjectionRows &rows = call.adapterRows.rows;
    params.adapter_stride = adapter->down.outputs;
    params.adapter_inputs = adapter->up.inputs;
    std::copy(adapter->parts.begin(), adapter->parts.end(), params.parts);
    for (const MetalBuffer &buffer : {rows.values, adapter->up.values, quantized ? rows.scales : unread,
                                      orUnread(adapter->up.scales)})
      buffers.push_back(buffer);
  } else {
    for (int unused = 0; unused < 4; ++unused) buffers.push_back(unread);
  }
  for (const MetalBuffer &buffer : epilogue) buffers.push_back(buffer);
  const uint32_t step = tiles(w.inputs, parts * DIFFUSION_ROTATION) * DIFFUSION_ROTATION,
                 tileRows = mixed ? DIFFUSION_MIXED_TILE_ROWS : DIFFUSION_TILE_ROWS;
  for (uint32_t first = 0; first < w.inputs; first += step) {
    params.first_input = first;
    params.inputs = std::min(step, w.inputs - first);
    graph.add(std::string(kernel) + (mixed ? "_bf16_int8" : quantized ? "_int8" : "_bf16"), buffers, params,
              {outputs / DIFFUSION_TILE_OUTPUTS * tiles(params.rows, tileRows), 1, 1},
              {DIFFUSION_TILE_SIMDGROUPS * 32, 1, 1});
    graph.specialize({{DIFFUSION_CONSTANT_BIASED, w.bias && !first},
                      {DIFFUSION_CONSTANT_ADAPTED, adapter && !first},
                      {DIFFUSION_CONSTANT_HEAD_SIZE, heads.size},
                      {DIFFUSION_CONSTANT_PARTED, step < w.inputs},
                      {DIFFUSION_CONSTANT_NEIGHBOURS, heads.neighbours},
                      {DIFFUSION_CONSTANT_STEPPED, call.plan.steps}});
  }
}

// Makes the rows that the second projection of a projection's adapter multiplies.
void addAdapterRows(metal::CommandGraph &graph, const ProjectionCall &call) {
  const ProjectionAdapter *adapter = adapterOf(call);
  if (!adapter) return;
  const uint32_t values = adapter->down.outputs;
  const auto &[sums, rows] = call.adapterRows;
  addProduct(graph, {adapter->down, call.rows, call.count, nullptr, {}, call.plan}, "diffusion_sums", values, {}, {},
             {sums});
  addRows(graph, DIFFUSION_ROWS_SUMS, false, sums, {}, {},
          {rows.values, call.rows.quantized() ? rows.scales : MetalBuffer{}}, call.count, {values, 0, 0.0f, 0});
}

// A projection of one product, after its adapter's rows.
void addProjection(metal::CommandGraph &graph, const ProjectionCall &call, const char *kernel, uint32_t outputs,
                   const DiffusionProjectionParams &params, const Heads &heads,
                   std::initializer_list<MetalBuffer> epilogue, uint32_t parts = 1) {
  addAdapterRows(graph, call);
  addProduct(graph, call, kernel, outputs, params, heads, epilogue, parts);
}

// The parameters of an epilogue of rows that are computed already, a row's
// `stride` two-byte values apart.
DiffusionProjectionParams computedParams(DiffusionProjectionParams params, const MetalBuffer &rows, uint32_t count,
                                         uint32_t outputs, uint32_t stride) {
  params.rows = count;
  params.outputs = outputs;
  params.stride = stride;
  requireBytes(rows, uint64_t{count} * stride * 2, "computed rows");
  return params;
}

// Adds computed rows to the residual through `norm`, if it is one.
void addComputedRows(metal::CommandGraph &graph, const char *kernel, const MetalBuffer &rows,
                     const MetalBuffer &spoiled, DiffusionProjectionParams params, const Modulation &modulation,
                     const MetalBuffer &residual, const UpdateNorm &norm) {
  if (norm) requireBytes(norm.weight, uint64_t{params.outputs} * 2, "update norm weight");
  params.epsilon = norm.epsilon;
  // What the kernel does not read binds the rows.
  graph.add(kernel,
            {rows, spoiled ? spoiled : rows, residual, modulation.classes, modulation.table,
             norm ? norm.weight : rows},
            params, {params.rows, 1, 1}, {DIFFUSION_RESIDUAL_ROW_THREADS, 1, 1});
  graph.specialize({{DIFFUSION_CONSTANT_NORMED, static_cast<bool>(norm)}});
}

} // namespace

void requireTileLayout(metal::MetalBackend &backend) {
  const MetalBuffer misplaced = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "tile layout");
  auto &count = *static_cast<uint32_t *>(misplaced.contents());
  count = 0;
  metal::CommandGraph graph;
  graph.add("diffusion_layout", {misplaced}, {1, 1, 1}, {DIFFUSION_TILE_SIMDGROUPS * 32, 1, 1});
  graph.add("diffusion_layout_wide", {misplaced}, {1, 1, 1}, {DIFFUSION_WIDE_SIMDGROUPS * 32, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  if (count)
    throw std::runtime_error("this Mac's GPU, " + backend.capabilities().deviceName +
                             ", lays out matrix tiles in a way image and video generation does not know yet");
}

void addNormalizedRows(metal::CommandGraph &graph, const MetalBuffer &residual, const MetalBuffer &norm, float epsilon,
                       bool centered, const Modulation &modulation, const ProjectionWeights &weights,
                       const ProjectionRows &output, uint32_t rows) {
  requireBytes(norm, uint64_t{weights.inputs} * 2, "norm weight");
  requireBytes(modulation.classes, uint64_t{rows} * sizeof(RowClass), "row classes");
  addRows(graph, DIFFUSION_ROWS_RESIDUAL, weights.quantized() || output.ane, residual, norm, modulation, output, rows,
          {weights.inputs, modulation.firstRow, epsilon, 0}, centered);
}

void addPlainRows(metal::CommandGraph &graph, const MetalBuffer &source, const ProjectionRows &output, uint32_t rows,
                  uint32_t inputs) {
  addRows(graph, DIFFUSION_ROWS_VALUES, true, source, {}, {}, output, rows, {inputs, 0, 0.0f, 0});
}

void addResidualRows(metal::CommandGraph &graph, const MetalBuffer &residual, const ProjectionWeights &weights,
                     const ProjectionRows &output, uint32_t rows) {
  addRows(graph, DIFFUSION_ROWS_SUMS, weights.quantized(), residual, {}, {}, output, rows,
          {weights.inputs, 0, 0.0f, 0});
}

void addWrittenRows(metal::CommandGraph &graph, const PackedWeights &packed, const ProjectionRows &output,
                    const MetalBuffer &aneScales, uint32_t rows, uint32_t inputs) {
  const bool quantized = output.quantized();
  const uint64_t rowBytes = quant_stored_row_bytes(packed.format, inputs);
  if (!rowBytes || inputs % DIFFUSION_ROTATION)
    throw std::invalid_argument("weights are written out in whole blocks of their format and whole rotations");
  requireBytes(packed.rows, rows * rowBytes, "packed weights");
  if (packed.inputScales) requireBytes(packed.inputScales, uint64_t{inputs} * 2, "packed weights' input scales");
  requireBytes(output.values, uint64_t{rows} * inputs * (quantized ? 1 : 2), "written weights");
  if (quantized) {
    requireBytes(output.scales, rows * sizeof(float), "written weight scales");
    requireBytes(aneScales, rows * sizeof(_Float16), "written weight scales for the Neural Engine");
  }
  // What the kernel does not take binds the rows.
  graph.add(std::string("diffusion_written_rows_") + (quantized ? "int8_" : "bf16_") +
                kQuantFormats[packed.format].name,
            {packed.rows, output.values, quantized ? output.scales : output.values,
             quantized ? aneScales : output.values, packed.inputScales ? packed.inputScales : packed.rows},
            DiffusionRowsParams{inputs, 0, 0.0f, 0}, {rows, 1, 1},
            {tiles(inputs, DIFFUSION_ROTATION * DIFFUSION_ROW_GROUPS) * 32, 1, 1});
  graph.specialize({{DIFFUSION_ROWS_CONSTANT_SCALED, static_cast<bool>(packed.inputScales)}});
}

void addSums(metal::CommandGraph &graph, const ProjectionCall &call, const MetalBuffer &sums) {
  const uint32_t outputs = call.weights.outputs;
  requireBytes(sums, uint64_t{call.count} * outputs * sizeof(float), "projection sums");
  addProjection(graph, call, "diffusion_sums", outputs, {}, {}, {sums});
}

void addValues(metal::CommandGraph &graph, const ProjectionCall &call, const MetalBuffer &values) {
  const uint32_t outputs = call.weights.outputs;
  requireBytes(values, uint64_t{call.count} * outputs * 2, "projection values");
  // In one part: an image's places are many, and each would round what they add up to.
  addProjection(graph, call, "diffusion_values", outputs, {}, {}, {values});
}

void addHeads(metal::CommandGraph &graph, const ProjectionCall &call, const Heads &heads, const HeadTensors &output) {
  const DiffusionProjectionParams params = headParams(heads, output, call.weights.outputs);
  addProjection(graph, call, "diffusion_heads", call.weights.outputs, params, heads,
                {output.queries, output.keys, output.values, heads.queryNorm, heads.keyNorm,
                 heads.angles ? heads.angles : heads.queryNorm});
  addWideHeads(graph, params, call.count, heads, output);
}

void addGatedResidual(metal::CommandGraph &graph, const ProjectionCall &call, const Modulation &modulation,
                      const MetalBuffer &residual, const UpdateNorm &norm) {
  const uint32_t outputs = call.weights.outputs, parts = tiles(call.weights.inputs, call.plan.partInputs);
  requireBytes(residual, uint64_t{call.count} * outputs * sizeof(float), "residual rows");
  if (!norm)
    return addProjection(graph, call, "diffusion_residual", outputs, residualParams(modulation), {},
                         {residual, modulation.classes, modulation.table}, parts);
  const DiffusionProjectionParams params =
      computedParams(residualParams(modulation), norm.rows, call.count, outputs, outputs);
  addProjection(graph, call, "diffusion_values", outputs, {}, {}, {norm.rows}, parts);
  addComputedRows(graph, "diffusion_residual_rows_bf16", norm.rows, {}, params, modulation, residual, norm);
}

void addSwiGlu(metal::CommandGraph &graph, const ProjectionCall &call, const MetalBuffer &hidden) {
  const uint32_t outputs = call.weights.outputs / 2;
  requireBytes(hidden, uint64_t{call.count} * outputs * 2, "gated values");
  if (!call.plan.gatesApart) return addProjection(graph, call, "diffusion_swiglu", outputs, {}, {}, {hidden});
  addAdapterRows(graph, call);
  addProduct(graph, call, "diffusion_values", outputs, {}, {}, {hidden});
  addProduct(graph, call, "diffusion_gated", outputs, {}, {}, {hidden});
}

void addHeads(metal::CommandGraph &graph, const ComputedRows &rows, const Heads &heads, const HeadTensors &output) {
  const DiffusionProjectionParams params = headParams(heads, output, rows.outputs);
  graph.add("diffusion_heads_ane",
            {rows.values, rows.spoiled, output.queries, output.keys, output.values, heads.queryNorm, heads.keyNorm,
             heads.angles ? heads.angles : heads.queryNorm},
            computedParams(params, rows.values, rows.count, rows.outputs, rows.outputs + DIFFUSION_ANE_ROW_END),
            {rows.outputs / DIFFUSION_TILE_OUTPUTS * tiles(rows.count, DIFFUSION_TILE_ROWS), 1, 1},
            {DIFFUSION_TILE_SIMDGROUPS * 32, 1, 1});
  graph.specialize({{DIFFUSION_CONSTANT_HEAD_SIZE, heads.size}, {DIFFUSION_CONSTANT_NEIGHBOURS, heads.neighbours}});
  addWideHeads(graph, params, rows.count, heads, output);
}

void addGatedResidual(metal::CommandGraph &graph, const ComputedRows &rows, const Modulation &modulation,
                      const MetalBuffer &residual, const UpdateNorm &norm) {
  requireBytes(residual, uint64_t{rows.count} * rows.outputs * sizeof(float), "residual rows");
  addComputedRows(graph, "diffusion_residual_rows_ane", rows.values, rows.spoiled,
                  computedParams(residualParams(modulation), rows.values, rows.count, rows.outputs,
                                 rows.outputs + DIFFUSION_ANE_ROW_END),
                  modulation, residual, norm);
}

} // namespace splash::diffusion

#include "ops/Gemma4Ffn.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

void requireRows(uint32_t rows, uint32_t width) {
  if (!rows || rows > SPLASH_PREFILL_TOKEN_BUDGET)
    throw std::invalid_argument("Gemma 4 FFN rows: 1 to " + std::to_string(SPLASH_PREFILL_TOKEN_BUDGET));
  if (!width || width > GEMMA4_FFN_MAXIMUM_WIDTH)
    throw std::invalid_argument("Gemma 4 FFN width: 1 to " + std::to_string(GEMMA4_FFN_MAXIMUM_WIDTH));
}

uint64_t bf16Rows(uint32_t rows, uint32_t width) { return uint64_t{rows} * width * sizeof(uint16_t); }

} // namespace

float gemma4RouterScale(uint32_t hiddenSize) noexcept {
  return 1.0f / std::sqrt(static_cast<float>(hiddenSize));
}

Gemma4FfnInputParams Gemma4Ffn::inputParams(uint32_t rows, uint32_t width) {
  requireRows(rows, width);
  return {rows, width, gemma4RouterScale(width), 0};
}

Gemma4FfnOutputParams Gemma4Ffn::outputParams(uint32_t rows, uint32_t width, uint32_t routesPerRow, bool mass) {
  requireRows(rows, width);
  if (!routesPerRow) throw std::invalid_argument("Gemma 4 FFN output: a MoE step routes each row");
  return {rows, width, routesPerRow, mass};
}

Gemma4GegluParams Gemma4Ffn::gegluParams(uint32_t rows, uint32_t width, uint32_t gateStride, uint32_t gateOffset,
                                         uint32_t upStride, uint32_t upOffset) {
  if (!rows || rows > SPLASH_PREFILL_TOKEN_BUDGET || !width || uint64_t{gateOffset} + width > gateStride ||
      uint64_t{upOffset} + width > upStride)
    throw std::invalid_argument("invalid Gemma 4 GEGLU rows");
  return {rows, width, gateStride, upStride, gateOffset, upOffset, {0, 0}};
}

std::string Gemma4Ffn::kernel(std::string_view name, std::initializer_list<const NormWeights *> weights,
                              uint32_t width) {
  if (!weights.size()) throw std::invalid_argument("a Gemma 4 FFN kernel reads norm weights");
  const bool float32 = (*weights.begin())->float32;
  for (const NormWeights *w : weights) {
    if (w->float32 != float32) throw std::invalid_argument("Gemma 4 FFN norm weights mix F32 and bf16");
    requireBytes(w->buffer, w->bytes(width), "Gemma 4 FFN norm weight");
  }
  return std::string(name) + (float32 ? "_f32" : "");
}

void Gemma4Ffn::addInputs(metal::CommandGraph &graph, const Gemma4FfnInputBuffers &b,
                          const Gemma4FfnInputWeights &w, uint32_t rows, uint32_t width) {
  const Gemma4FfnInputParams params = inputParams(rows, width);
  const uint64_t bytes = bf16Rows(rows, width);
  for (const auto &[buffer, what] : {std::pair{&b.attention, "Gemma 4 attention output"},
                                     std::pair{&b.residual, "Gemma 4 residual"}, std::pair{&b.h, "Gemma 4 h"},
                                     std::pair{&b.denseInput, "Gemma 4 dense FFN input"},
                                     std::pair{&b.moeInput, "Gemma 4 experts' input"}})
    requireBytes(*buffer, bytes, what);
  // The router's input is fp32, as llama.cpp's.
  requireBytes(b.routerInput, uint64_t{rows} * width * sizeof(float), "Gemma 4 router input");
  graph.add(kernel("gemma4_ffn_inputs",
                   {&w.attentionOutputNorm, &w.denseNorm, &w.moeNorm, &w.routerInputScale}, width),
            {b.attention, b.residual, w.attentionOutputNorm.buffer, w.denseNorm.buffer, w.moeNorm.buffer,
             w.routerInputScale.buffer, b.h, b.denseInput, b.moeInput, b.routerInput},
            params, {rows, 1, 1}, {GEMMA4_FFN_THREADS, 1, 1});
}

void Gemma4Ffn::addDense(metal::CommandGraph &graph, const Linear &linear, const Gemma4DenseProjections &p,
                         const Gemma4DenseBuffers &b, uint32_t rows, uint32_t chunkRows) {
  if (!p.gate || !p.up || !p.down) throw std::invalid_argument("a Gemma 4 dense FFN has gate, up and down");
  const uint32_t hidden = p.gate->inputSize, intermediate = p.gate->outputSize;
  if (p.up->inputSize != hidden || p.up->outputSize != intermediate || p.down->inputSize != intermediate ||
      p.down->outputSize != hidden)
    throw std::invalid_argument("a Gemma 4 dense FFN's projections do not chain");
  // down reads its storage rows of the intermediate, past the rows the GEGLU writes: checked before
  // anything is added.
  requireBytes(b.intermediate,
               bf16Rows(linear.plan(*p.down, rows, LinearEpilogue::None, nullptr, chunkRows).storageRows(),
                        intermediate),
               "Gemma 4 dense FFN intermediate");
  Gemma4GegluParams params{};
  metal::MetalBuffer up;
  if (p.gateUp) {
    if (p.gateUp->inputSize != hidden || p.gateUp->outputSize != 2 * intermediate)
      throw std::invalid_argument("a Gemma 4 dense FFN's gate | up is not its gate and up side by side");
    linear.addProjection(graph, b.input, *p.gateUp, b.gate, rows, b.scratch, chunkRows);
    params = gegluParams(rows, intermediate, 2 * intermediate, 0, 2 * intermediate, intermediate);
    up = b.gate;
  } else {
    linear.addProjection(graph, b.input, *p.gate, b.gate, rows, b.scratch, chunkRows);
    linear.addProjection(graph, b.input, *p.up, b.up, rows, b.scratch, chunkRows);
    params = gegluParams(rows, intermediate, intermediate, 0, intermediate, 0);
    up = b.up;
  }
  graph.add("gemma4_geglu", {b.gate, up, b.intermediate}, params,
            {rows, (intermediate + GEMMA4_FFN_THREADS - 1) / GEMMA4_FFN_THREADS, 1}, {GEMMA4_FFN_THREADS, 1, 1});
  linear.addProjection(graph, b.intermediate, *p.down, b.output, rows, b.scratch, chunkRows);
}

uint32_t Gemma4Ffn::denseStorageRows(const Linear &linear, const Gemma4DenseProjections &p, uint32_t rows,
                                     uint32_t chunkRows) {
  if (!p.gate || !p.up || !p.down) throw std::invalid_argument("a Gemma 4 dense FFN has gate, up and down");
  const auto storage = [&](const Projection &projection) {
    return linear.plan(projection, rows, LinearEpilogue::None, nullptr, chunkRows).storageRows();
  };
  uint32_t most = storage(*p.down);
  for (const Projection *projection : p.gateUp ? std::initializer_list<const Projection *>{p.gateUp}
                                               : std::initializer_list<const Projection *>{p.gate, p.up})
    most = std::max(most, storage(*projection));
  return most;
}

void Gemma4Ffn::addOutput(metal::CommandGraph &graph, const metal::MetalBuffer &dense, const MoeBuffers &moe,
                          const MoePlan &plan, const metal::MetalBuffer &h, const Gemma4FfnOutputWeights &w,
                          const metal::MetalBuffer &output) {
  const MoeShape shape = plan.shape();
  const uint32_t rows = plan.rows(), width = shape.hiddenSize, routes = shape.routesPerToken();
  const Gemma4FfnOutputParams params = outputParams(rows, width, routes, shape.massRanks != 0);
  const uint64_t bytes = bf16Rows(rows, width);
  requireBytes(dense, bytes, "Gemma 4 dense FFN output");
  requireBytes(h, bytes, "Gemma 4 h");
  requireBytes(output, bytes, "Gemma 4 layer output");
  const MoeScratch &s = moe.scratch;
  const MoeWorkspace &required = plan.workspace();
  requireBytes(s.expertOutput, required.expertOutputBytes, "MoE expert output");
  requireBytes(s.routeRows, required.routeRowsBytes, "MoE route rows");
  requireBytes(s.routingWeights, required.routingWeightsBytes, "MoE routing weights");
  requireBytes(w.layerOutputScale, sizeof(float), "Gemma 4 layer output scale");
  graph.add(kernel("gemma4_ffn_output", {&w.denseOutputNorm, &w.moeOutputNorm, &w.ffnOutputNorm}, width),
            {dense, s.expertOutput, s.routeRows, s.routingWeights, h, w.denseOutputNorm.buffer,
             w.moeOutputNorm.buffer, w.ffnOutputNorm.buffer, w.layerOutputScale, output},
            params, {rows, 1, 1}, {GEMMA4_FFN_THREADS, 1, 1});
}

void Gemma4Ffn::addScaledEmbedding(metal::CommandGraph &graph, const metal::MetalBuffer &tokens,
                                   const EmbeddingWeights &table, const metal::MetalBuffer &output, uint32_t rows,
                                   float scale) {
  if (!rows || !table.outputSize || !table.inputSize || !std::isfinite(scale) || scale == 0.0F ||
      uint64_t{rows} * table.inputSize > UINT32_MAX)
    throw std::invalid_argument("invalid Gemma 4 scaled embedding");
  if (table.rotation) throw std::invalid_argument("a Gemma 4 scaled embedding takes no rotated token table");
  // As Embedding::add: `rows` token ids, `rows` bf16 rows of the table's width, every token's row as stored.
  requireBytes(tokens, uint64_t{rows} * sizeof(uint32_t), "embedding token");
  requireBytes(output, uint64_t{rows} * table.inputSize * sizeof(uint16_t), "embedding output");
  const StoredRows &stored = table.rows();
  const uint64_t rowBytes = quant_stored_row_bytes(stored.formatId, table.inputSize);
  if (!rowBytes) throw std::invalid_argument("token rows take whole blocks of their format");
  requireBytes(stored.rows, uint64_t{table.outputSize} * rowBytes, "token table");
  const Gemma4EmbedParams params{rows, table.outputSize, table.inputSize, scale};
  graph.add(std::string("gemma4_embed_") + stored.format().name, {tokens, stored.rows, output}, params,
            {(rows * table.inputSize + 255) / 256, 1, 1}, {256, 1, 1});
}

void Gemma4Ffn::addMtpOutput(metal::CommandGraph &graph, const metal::MetalBuffer &ffn, const metal::MetalBuffer &h,
                             const NormWeights &norm, const metal::MetalBuffer &scalar,
                             const metal::MetalBuffer &output, uint32_t rows, uint32_t width) {
  requireRows(rows, width);
  if (norm.float32) throw std::invalid_argument("a Gemma 4 MTP layer's norm is bf16");
  const uint64_t bytes = bf16Rows(rows, width);
  requireBytes(ffn, bytes, "Gemma 4 MTP FFN output");
  requireBytes(h, bytes, "Gemma 4 MTP h");
  requireBytes(output, bytes, "Gemma 4 MTP layer output");
  requireBytes(norm.buffer, norm.bytes(width), "Gemma 4 MTP norm");
  requireBytes(scalar, sizeof(uint16_t), "Gemma 4 MTP layer scalar");
  graph.add("gemma4_mtp_output", {ffn, h, norm.buffer, scalar, output}, Gemma4MtpOutputParams{rows, width, {}},
            {rows, 1, 1}, {GEMMA4_FFN_THREADS, 1, 1});
}

void Gemma4Ffn::addArgmax(metal::CommandGraph &graph, const metal::MetalBuffer &logits, uint32_t values,
                          const metal::MetalBuffer &groupValues, const metal::MetalBuffer &groupIndices,
                          const metal::MetalBuffer &token, const metal::MetalBuffer &indexTokens) {
  if (!values) throw std::invalid_argument("an argmax of no values");
  requireBytes(logits, uint64_t{values} * sizeof(float), "argmax logits");
  requireBytes(groupValues, kArgmaxGroups * sizeof(float), "argmax group values");
  requireBytes(groupIndices, kArgmaxGroups * sizeof(uint32_t), "argmax group indices");
  requireBytes(token, sizeof(uint32_t), "argmax token");
  const bool mapped = static_cast<bool>(indexTokens);
  if (mapped) requireBytes(indexTokens, uint64_t{values} * sizeof(uint32_t), "argmax index tokens");
  const Gemma4ArgmaxParams params{values, (values + kArgmaxGroups - 1) / kArgmaxGroups, kArgmaxGroups, mapped};
  // Unmapped, the logits stand in for the map the kernel binds but never reads.
  graph.add("gemma4_argmax_partial", {logits, groupValues, groupIndices, mapped ? indexTokens : logits}, params,
            {kArgmaxGroups, 1, 1}, {GEMMA4_FFN_THREADS, 1, 1});
  graph.add("gemma4_argmax_final", {groupValues, groupIndices, token}, params, {1, 1, 1},
            {GEMMA4_FFN_THREADS, 1, 1});
}

} // namespace splash::ops

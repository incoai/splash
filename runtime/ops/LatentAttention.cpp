#include "ops/LatentAttention.hpp"

#include "ops/AttentionPlanning.hpp"
#include "ops/BufferExtent.hpp"
#include "ops/KernelSelection.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {

uint64_t LatentAttention::partBytes(uint32_t heads, uint32_t rows, uint32_t keyStride,
                                    const KernelCalibration &calibration) noexcept {
  const LatentAttentionTile tile = selectLatentAttention(calibration, rows, matmulUnits(keyStride, calibration));
  const uint32_t parts = tile.matrix ? tile.matrixSplits : tile.splits;
  return parts > 1 ? uint64_t{rows} * parts * heads * LATENT_ATTENTION_DIM * sizeof(float) : 0;
}

uint64_t LatentAttention::mostPartBytes(uint32_t heads, const KernelCalibration &calibration) noexcept {
  // Parts stop past a decode step's rows (kLatentUnpairedRows); the keys of a
  // line of 32 take the units' passes, fewer the simdgroup passes.
  uint64_t most = 0;
  for (uint32_t rows = 1; rows <= kLatentUnpairedRows; ++rows)
    for (const uint32_t keyStride : {1u, 32u})
      most = std::max(most, partBytes(heads, rows, keyStride, calibration));
  return most;
}

uint64_t LatentAttention::scoreBytes(uint32_t heads, uint32_t rows, uint32_t keyStride,
                                     const KernelCalibration &calibration) noexcept {
  const LatentAttentionTile tile = selectLatentAttention(calibration, rows, matmulUnits(keyStride, calibration));
  return uint64_t{tile.matrix ? tile.scoreSplits : 1} * rows * heads * keyStride * sizeof(float);
}

void LatentAttention::add(metal::CommandGraph &graph, metal::MetalBuffer q, metal::MetalBuffer step,
                          const CachedKeys &cached, metal::MetalBuffer indices, metal::MetalBuffer counts,
                          metal::MetalBuffer sinks, metal::MetalBuffer scores, metal::MetalBuffer parts,
                          metal::MetalBuffer out, uint32_t heads, uint32_t keyStride, float scale, uint32_t rows,
                          bool bf16MatrixValues, const KernelCalibration &calibration) {
  if (!rows || !heads || heads > LATENT_ATTENTION_MAX_HEADS || !keyStride || !step || !cached.table)
    throw std::invalid_argument("invalid latent attention shape");
  constexpr uint64_t dim = LATENT_ATTENTION_DIM;
  requireBytes(q, uint64_t{rows} * heads * LATENT_ATTENTION_ABSORBED_KEY_DIM * sizeof(uint16_t),
               "latent attention queries");
  requireBytes(indices, uint64_t{rows} * keyStride * sizeof(uint32_t), "latent attention key indices");
  requireBytes(counts, uint64_t{rows} * sizeof(uint32_t), "latent attention key counts");
  requireBytes(sinks, uint64_t{heads} * sizeof(float), "latent attention sinks");
  requireBytes(scores, uint64_t{rows} * heads * keyStride * sizeof(float), "latent attention scores");
  const bool units = matmulUnits(keyStride, calibration);
  const LatentAttentionTile tile = selectLatentAttention(calibration, rows, units);
  const bool bf16Out = bf16MatrixValues && tile.matrix;
  requireBytes(out, uint64_t{rows} * heads * dim * (bf16Out ? sizeof(uint16_t) : sizeof(float)),
               "latent attention output");
  requireBytes(parts, partBytes(heads, rows, keyStride, calibration), "latent attention parts");
  // The parts of a row's keys: the matrix passes' on the matmul units, else
  // the decode passes'.
  const uint32_t split = tile.matrix && units ? tile.matrixSplits : tile.splits;
  // The scores pass's parts of the width on the matmul units, where the
  // scores hold room for them.
  const uint64_t scoreRows = uint64_t{rows} * heads * keyStride * sizeof(float);
  // A decode step of one or two rows keeps its scores on the head-parallel
  // pass, the values on the units.
  const bool headScores = tile.matrix && units && rows < calibration.hy4.latentMppMinimumRows &&
                          keyStride <= LATENT_ATTENTION_SOFTMAX_KEYS;
  const uint32_t scoreSplits = !headScores && tile.matrix && units && keyStride <= LATENT_ATTENTION_SOFTMAX_KEYS &&
                                       scores.sizeBytes() >= tile.scoreSplits * scoreRows
                                   ? tile.scoreSplits
                                   : 1;
  const LatentAttentionParams params{rows, heads, keyStride, scale, split, cached.kv, scoreSplits};
  const std::string suffix =
      cached.format == kv::Format::BFloat16 ? "_cached" : "_cached_" + kernelFormat(cached.format);
  const auto pipeline = [&](std::string_view name) { return "latent_attention_576_" + std::string(name) + suffix; };
  const auto headScoresPass = [&] {
    graph.add(pipeline("scores_heads"), {std::move(q), step, indices, counts, scores}, params,
              {rows, (keyStride + LATENT_ATTENTION_HEAD_KEYS - 1) / LATENT_ATTENTION_HEAD_KEYS, (heads + 31) / 32},
              {LATENT_ATTENTION_HEAD_KEYS * 32, 1, 1});
    graph.addresses(cached.table);
  };
  // A step of many rows multiplies each row's heads in matrices; a decode's
  // few rows take their keys in parts instead (splits).
  if (tile.matrix && units) {
    // The passes on the matmul units (latent_mpp): a row's 64 heads a
    // threadgroup, or two rows' 32 past a decode step's rows. Their fp16
    // weights take a line of 2 * keyStride halves zero to the next multiple
    // of 32 past the count.
    const bool pair = heads <= 32 && tile.pairRows;
    const std::string variant = pair ? "_pair" : "";
    const uint32_t lines = pair ? (rows + 1) / 2 : rows;
    if (headScores) {
      headScoresPass();
    } else {
      graph.add(pipeline("scores_mpp" + variant), {std::move(q), step, indices, counts, scores}, params,
                {lines, (keyStride + LATENT_ATTENTION_MPP_TILE - 1) / LATENT_ATTENTION_MPP_TILE, pair ? 1 : scoreSplits},
                {LATENT_ATTENTION_MPP_THREADS, 1, 1});
      graph.addresses(cached.table);
    }
    if (scoreSplits > 1 || headScores)
      graph.add("latent_attention_softmax_parts", {scores, counts, std::move(sinks)}, params, {rows, heads, 1},
                {LATENT_ATTENTION_SOFTMAX_THREADS, 1, 1});
    else
      graph.add("latent_attention_softmax_half", {scores, counts, std::move(sinks)}, params, {rows, heads, 1},
                {32, 1, 1});
    // A decode step's few rows take each row's keys in parts, fp32 sums
    // apart, added in part order.
    const bool inParts = split > 1;
    const std::string values = "values_mpp" + variant;
    graph.add(pipeline(values) + (bf16Out && !inParts ? "_bf16" : ""),
              {std::move(scores), std::move(step), std::move(indices), std::move(counts), inParts ? parts : out},
              params, {lines, LATENT_ATTENTION_DIM / LATENT_ATTENTION_MPP_TILE, split},
              {LATENT_ATTENTION_MPP_THREADS, 1, 1});
    graph.addresses(cached.table);
    if (inParts)
      graph.add(bf16Out ? "latent_attention_sum_bf16" : "latent_attention_sum", {std::move(parts), std::move(out)},
                params, {rows, (heads * dim / 4 + LATENT_ATTENTION_THREADS - 1) / LATENT_ATTENTION_THREADS, 1},
                {LATENT_ATTENTION_THREADS, 1, 1});
    return;
  }
  if (tile.matrix) {
    graph.add(pipeline("scores_mma"), {std::move(q), step, indices, counts, scores}, params,
              {rows, (keyStride + LATENT_ATTENTION_MMA_KEYS - 1) / LATENT_ATTENTION_MMA_KEYS, 1},
              {LATENT_ATTENTION_MMA_THREADS, 1, 1});
    graph.addresses(cached.table);
    graph.add("latent_attention_softmax", {scores, counts, std::move(sinks)}, params, {rows, heads, 1}, {32, 1, 1});
    graph.add(pipeline("values_mma") + (bf16Out ? "_bf16" : ""),
              {std::move(scores), std::move(step), std::move(indices), std::move(counts), std::move(out)}, params,
              {rows, LATENT_ATTENTION_DIM / LATENT_ATTENTION_MMA_VALUES, 1}, {LATENT_ATTENTION_MMA_THREADS, 1, 1});
    graph.addresses(cached.table);
    return;
  }
  // A decode step spreads a row's keys and heads over threadgroups.
  headScoresPass();
  graph.add("latent_attention_softmax", {scores, counts, std::move(sinks)}, params, {rows, heads, 1}, {32, 1, 1});
  graph.add(pipeline("values"),
            {std::move(scores), std::move(step), std::move(indices), std::move(counts), split > 1 ? parts : out},
            params, {rows, (heads + LATENT_ATTENTION_HEAD_BLOCK - 1) / LATENT_ATTENTION_HEAD_BLOCK, split},
            {LATENT_ATTENTION_VALUE_THREADS, 1, 1});
  graph.addresses(cached.table);
  if (split > 1)
    graph.add("latent_attention_sum", {std::move(parts), std::move(out)}, params,
              {rows, (heads * dim / 4 + LATENT_ATTENTION_THREADS - 1) / LATENT_ATTENTION_THREADS, 1},
              {LATENT_ATTENTION_THREADS, 1, 1});
}

bool LatentAttention::matmulUnits(uint32_t keyStride, const KernelCalibration &calibration) noexcept {
  return (calibration.matmulLanes == MatmulLanes::Quads) && keyStride >= 32;
}

bool LatentAttention::matrixValues(uint32_t rows, uint32_t keyStride, const KernelCalibration &calibration) noexcept {
  return selectLatentAttention(calibration, rows, matmulUnits(keyStride, calibration)).matrix;
}

} // namespace splash::ops

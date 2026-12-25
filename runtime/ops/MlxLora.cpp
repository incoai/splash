#include "ops/MlxLora.hpp"
#include "ops/BufferExtent.hpp"
#include "ops/Linear.hpp"

#include <cmath>
#include <stdexcept>

namespace splash::ops {
namespace {
struct Parameters final {
  uint32_t inputSize, outputSize, rank, rows;
  uint32_t outputRowStride, outputOffset, outputStride;
  float scale;
  uint32_t hasResidual;
};
static_assert(sizeof(Parameters) == 36);
}

void addLowRank(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                const metal::MetalBuffer &output, const metal::MetalBuffer &scratch,
                const Projection &projection, uint32_t rows, const metal::MetalBuffer &residual) {
  if (!projection.lowRank) return;
  if (!rows || projection.destination != FloatOutput::BFloat16 || projection.rotation ||
      projection.lowRank->parts.empty() || input.sameView(output))
    throw std::invalid_argument("LoRA requires separate plain BF16 projection input/output and nonempty factors");
  requireBytes(input, uint64_t{rows} * projection.inputSize * sizeof(uint16_t), "LoRA input");
  requireBytes(output, uint64_t{rows} * projection.outputSize * sizeof(uint16_t), "LoRA output");
  if (residual) {
    requireBytes(residual, uint64_t{rows} * projection.outputSize * sizeof(uint16_t), "LoRA residual");
    if (residual.sameView(output) || projection.lowRank->parts.size() != 1 ||
        projection.lowRank->parts.front().outputSize != projection.outputSize)
      throw std::invalid_argument("LoRA residual needs a separate full mixer output");
  }
  for (const LowRankPart &part : projection.lowRank->parts) {
    if (!part.rank || part.rank > 256 || !part.outputSize || !part.outputStride || !std::isfinite(part.scale) ||
        uint64_t{part.outputOffset} + uint64_t{part.outputSize - 1} * part.outputStride >= projection.outputSize)
      throw std::invalid_argument("invalid LoRA factor dimensions, scale or output columns");
    requireBytes(part.down, uint64_t{part.rank} * projection.inputSize * sizeof(float), "LoRA down factor");
    requireBytes(part.up, uint64_t{part.outputSize} * part.rank * sizeof(float), "LoRA up factor");
    requireBytes(scratch, uint64_t{rows} * part.rank * sizeof(float), "LoRA rank scratch");
    const Parameters parameters{projection.inputSize, part.outputSize, part.rank, rows,
                                projection.outputSize, part.outputOffset, part.outputStride, part.scale, residual ? 1u : 0u};
    // Reuse the full-F32 SIMD matrix tile for aligned batches. Small decode
    // batches and unaligned factors retain the dot-product path. Do not use
    // the BF16-split accelerator: arbitrary original F32 factors must survive.
    if (rows >= 8 && projection.inputSize % 8 == 0 && part.rank % 8 == 0) {
      const auto factor = QuantizedSegment::floats(part.rank, projection.inputSize, part.down);
      const FloatProjection down{&factor, scratch, part.rank, 0, {FloatTile::Simdgroup}};
      addGgufFloat(graph, input, {&down, 1}, rows, FloatOutput::Float32);
    } else {
      graph.add("lora_down", {input, part.down, scratch}, parameters,
                  {(part.rank + 3) / 4, rows, 1}, {128, 1, 1});
    }
    if (rows % 8 == 0 && part.rank % 8 == 0 && part.outputSize >= 512 && part.outputSize % 8 == 0) {
      graph.add("lora_add_matrix", {scratch, part.up, output, residual ? residual : input}, parameters,
                  {(part.outputSize + 31) / 32, rows / 8, 1}, {128, 1, 1});
    } else {
      const bool reuseRows = rows >= 4 && part.outputSize >= 128;
      graph.add(reuseRows ? "lora_add_rows4" : "lora_add", {scratch, part.up, output, residual ? residual : input}, parameters,
                  {(part.outputSize + 3) / 4, reuseRows ? (rows + 3) / 4 : rows, 1}, {128, 1, 1});
    }
  }
}

} // namespace splash::ops

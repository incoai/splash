#include "ops/Embedding.hpp"

#include "metal/abi/Embedding.h"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Lora.h"
#include "metal/abi/Gguf.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {

StoredRows::StoredRows(metal::MetalBuffer rows, uint32_t formatId) : rows(std::move(rows)), formatId(formatId) {
  if (formatId >= GGUF_FMT_COUNT) throw std::invalid_argument("unsupported embedding format");
}
const QuantFormat &StoredRows::format() const noexcept { return kQuantFormats[formatId]; }

void Embedding::add(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                    const EmbeddingWeights &table, metal::MetalBuffer output,
                    uint32_t rows, FloatOutput element) {
  if (!rows || !table.outputSize || !table.inputSize)
    throw std::invalid_argument("invalid embedding shape");
  // Every gather reads `rows` token ids and writes `rows` rows of the table's width.
  requireBytes(tokens, uint64_t{rows} * sizeof(uint32_t), "embedding token");
  requireBytes(output, uint64_t{rows} * table.inputSize * elementBytes(element), "embedding output");
  const std::string f32 = element == FloatOutput::Float32 ? "_f32" : "";
  const StoredRows &stored = table.rows();
  const QuantFormat &format = stored.format();
  // Every token's row as stored, which the gather reads (kernels/shared/embedding.metal).
  const uint64_t rowBytes = quant_stored_row_bytes(stored.formatId, table.inputSize);
  if (!rowBytes) throw std::invalid_argument("token rows take whole blocks of their format");
  requireBytes(stored.rows, uint64_t{table.outputSize} * rowBytes, "token table");
  const GgufEmbedParams params{rows, table.outputSize, table.inputSize};
  if (table.rotation) {
    // One threadgroup per rotation block of a row, which gathers the block
    // and inverts its rotation in fp32 (kernels/shared/gguf_rotation.metal).
    if (stored.formatId != GGUF_FMT_PQ20 || table.inputSize % GGUF_ROTATION_BLOCK)
      throw std::invalid_argument("a rotated token table takes PQ2_0 rows of whole rotation blocks");
    // No target of an fp32 residual stream has a rotated table (Qwen3.8's
    // Prism GGUFs do, which keep a bf16 stream).
    if (element == FloatOutput::Float32)
      throw std::invalid_argument("a rotated token table gathers bf16 rows alone");
    requireBytes(table.rotation.signs, table.inputSize, "embedding rotation sign");
    graph.add("gguf_embed_rotated_pq20", {tokens, stored.rows, table.rotation.signs, output},
              params, {table.inputSize / GGUF_ROTATION_BLOCK, rows, 1}, {GGUF_ROTATION_THREADS, 1, 1});
  } else {
    graph.add("gguf_embed" + f32 + "_" + format.name, {tokens, stored.rows, output}, params,
              {(uint64_t{rows} * table.inputSize + 255) / 256, 1, 1}, {256, 1, 1});
  }
  if (table.lora) {
    const IndexedLora &lora = table.lora;
    requireBytes(lora.a, uint64_t{table.outputSize} * lora.rank * sizeof(float), "embedding LoRA A");
    requireBytes(lora.b, uint64_t{table.inputSize} * lora.rank * sizeof(float), "embedding LoRA B");
    graph.add("lora_embedding" + f32, {tokens, lora.a, lora.b, output},
              LoraEmbeddingParams{rows, table.outputSize, table.inputSize, lora.rank, lora.scale},
              {(uint64_t{rows} * table.inputSize + 255) / 256, 1, 1}, {256, 1, 1});
  }
}

void Embedding::addDraftMaskRows(metal::CommandGraph &graph, metal::MetalBuffer mask, metal::MetalBuffer rows,
                                 uint32_t width, uint32_t lanes) {
  if (!width || !lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid draft mask rows");
  requireBytes(mask, uint64_t{width} * sizeof(uint16_t), "draft mask embedding");
  requireBytes(rows, uint64_t{lanes} * SPLASH_DRAFT_QUERY_ROWS * width * sizeof(uint16_t), "draft input row");
  const DraftMaskRowsParams params{width};
  graph.add("draft_mask_rows", {std::move(mask), std::move(rows)}, params,
            {(width + 255) / 256, SPLASH_DRAFT_QUERY_ROWS - 1, lanes}, {256, 1, 1});
}

} // namespace splash::ops

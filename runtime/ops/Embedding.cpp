#include "MuseTable.hpp"
#include "ops/Embedding.hpp"

#include "metal/abi/Embedding.h"
#include "metal/abi/ExecutionGeometry.h"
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
  requireBytes(tokens, uint64_t{rows} * sizeof(uint32_t), "embedding token");
  requireBytes(output, uint64_t{rows} * table.inputSize * elementBytes(element), "embedding output");
  const std::string f32 = element == FloatOutput::Float32 ? "_f32" : "";
  const StoredRows &stored = table.rows();
  if (table.musePacked) {
    if (table.inputSize != muse_table::width || table.outputSize != muse_table::rows ||
        stored.formatId != GGUF_FMT_BF16 || table.rotation)
      throw std::invalid_argument("inconsistent Muse BF16 token table");
    requireBytes(stored.rows, muse_table::capacity, "packed Muse token table");
    const GgufEmbedParams params{rows, table.outputSize, table.inputSize};
    graph.add("muse_embed_bf16" + f32, {std::move(tokens), stored.rows, std::move(output)}, params,
              {uint64_t{rows} * muse_table::tilesPerRow, 1, 1}, {32, 1, 1});
    return;
  }
  const QuantFormat &format = stored.format();
  const uint64_t rowBytes = quant_stored_row_bytes(stored.formatId, table.inputSize);
  if (!rowBytes) throw std::invalid_argument("token rows take whole blocks of their format");
  requireBytes(stored.rows, uint64_t{table.outputSize} * rowBytes, "token table");
  const GgufEmbedParams params{rows, table.outputSize, table.inputSize};
  if (table.rotation) {
    // One threadgroup per rotation block of a row (kernels/shared/gguf_rotation.metal).
    if (stored.formatId != GGUF_FMT_PQ20 || table.inputSize % GGUF_ROTATION_BLOCK)
      throw std::invalid_argument("a rotated token table takes PQ2_0 rows of whole rotation blocks");
    if (element == FloatOutput::Float32)
      throw std::invalid_argument("a rotated token table gathers bf16 rows alone");
    requireBytes(table.rotation.signs, table.inputSize, "embedding rotation sign");
    graph.add("gguf_embed_rotated_pq20", {std::move(tokens), stored.rows, table.rotation.signs, std::move(output)},
              params, {table.inputSize / GGUF_ROTATION_BLOCK, rows, 1}, {GGUF_ROTATION_THREADS, 1, 1});
    return;
  }
  graph.add("gguf_embed" + f32 + "_" + format.name, {std::move(tokens), stored.rows, std::move(output)}, params,
            {(uint64_t{rows} * table.inputSize + 255) / 256, 1, 1}, {256, 1, 1});
}

void Embedding::addDraftMaskRows(metal::CommandGraph &graph, metal::MetalBuffer mask, metal::MetalBuffer rows,
                                 uint32_t width, uint32_t lanes, uint32_t blockRows) {
  if (!width || !lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH || blockRows < 2)
    throw std::invalid_argument("invalid draft mask rows");
  requireBytes(mask, uint64_t{width} * sizeof(uint16_t), "draft mask embedding");
  requireBytes(rows, uint64_t{lanes} * blockRows * width * sizeof(uint16_t), "draft input row");
  const DraftMaskRowsParams params{width, blockRows};
  graph.add("draft_mask_rows", {std::move(mask), std::move(rows)}, params,
            {(width + 255) / 256, blockRows - 1, lanes}, {256, 1, 1});
}

} // namespace splash::ops

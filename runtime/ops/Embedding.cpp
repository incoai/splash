#include "ops/Embedding.hpp"

#include "metal/abi/Embedding.h"
#include "metal/abi/Exl3.h"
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
StoredRows StoredRows::exl3(metal::MetalBuffer rows, metal::MetalBuffer signs, uint32_t kBits, uint32_t rowWords) {
  if (!exl3_embed_group_halfwords(kBits) || !rowWords || rowWords % exl3_embed_group_halfwords(kBits))
    throw std::invalid_argument("invalid EXL3 embedding parameters");
  StoredRows result;
  result.rows = std::move(rows);
  result.formatId = GGUF_FMT_COUNT;
  result.exl3Embed = {std::move(signs), kBits, rowWords};
  return result;
}
StoredRows StoredRows::withRows(metal::MetalBuffer newRows) const {
  StoredRows copy = *this;
  copy.rows = std::move(newRows);
  return copy;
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
  if (stored.isExl3()) {
    const StoredRows::Exl3Embed &e = stored.exl3Embed;
    const uint32_t groups = (table.inputSize + EXL3_EMBED_GROUP - 1) / EXL3_EMBED_GROUP;
    if (e.rowWords != groups * exl3_embed_group_halfwords(e.kBits))
      throw std::invalid_argument("EXL3 token table row words do not match hidden size and bit width");
    requireBytes(stored.rows, uint64_t{table.outputSize} * e.rowWords * sizeof(uint16_t), "EXL3 token table");
    requireBytes(e.signs, uint64_t{groups} * EXL3_EMBED_GROUP * sizeof(uint16_t), "EXL3 embedding signs");
    const Exl3EmbedParams params{rows, table.inputSize, groups, e.kBits, e.rowWords};
    graph.add("exl3_embed" + f32, {std::move(tokens), stored.rows, e.signs, std::move(output)}, params,
              {groups, rows, 1}, {EXL3_EMBED_GROUP, 1, 1});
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

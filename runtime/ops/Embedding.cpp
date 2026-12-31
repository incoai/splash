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
  if (formatId >= GGUF_FMT_COUNT && formatId != QuantizedSegment::kFloat32)
    throw std::invalid_argument("unsupported embedding format");
}
const QuantFormat &StoredRows::format() const noexcept {
  static constexpr QuantFormat float32{0, 1, 4, 128, 0, 0, 1, "f32"};
  return formatId == QuantizedSegment::kFloat32 ? float32 : kQuantFormats[formatId];
}

void Embedding::add(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                    const EmbeddingWeights &table, metal::MetalBuffer output,
                    uint32_t rows, FloatOutput element) {
  if (!rows || !table.outputSize || !table.inputSize)
    throw std::invalid_argument("invalid embedding shape");
  requireBytes(tokens, uint64_t{rows} * sizeof(uint32_t), "embedding token");
  requireBytes(output, uint64_t{rows} * table.inputSize * elementBytes(element), "embedding output");
  const std::string f32 = element == FloatOutput::Float32 ? "_f32" : "";
  const StoredRows &stored = table.rows();
  const bool float32 = stored.formatId == QuantizedSegment::kFloat32;
  // Every token's row as stored, which the gather reads (kernels/shared/embedding.metal).
  const uint64_t rowBytes = float32 ? uint64_t{table.inputSize} * sizeof(float)
                                    : quant_stored_row_bytes(stored.formatId, table.inputSize);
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
  graph.add("gguf_embed" + f32 + "_" + (float32 ? "f32" : stored.format().name),
            {std::move(tokens), stored.rows, std::move(output)}, params,
            {(uint64_t{rows} * table.inputSize + 255) / 256, 1, 1}, {256, 1, 1});
}

void Embedding::addOwned(metal::CommandGraph &graph, metal::MetalBuffer tokens, const EmbeddingWeights &table,
                         metal::MetalBuffer output, uint32_t rows, uint32_t count, uint32_t first,
                         metal::MetalBuffer indices, uint32_t indexBase, FloatOutput element) {
  if (!count) return;
  if (!rows || !table.outputSize || !table.inputSize || table.rotation ||
      (!indices && (first > rows || count > rows - first)))
    throw std::invalid_argument("invalid saved embedding rows");
  requireBytes(tokens, uint64_t{rows} * sizeof(uint32_t), "embedding token");
  requireBytes(output, uint64_t{rows} * table.inputSize * elementBytes(element), "embedding output");
  if (indices) requireBytes(indices, uint64_t{count} * sizeof(uint32_t), "embedding owner indices");
  const auto &stored = table.rows();
  const bool float32 = stored.formatId == QuantizedSegment::kFloat32;
  const uint64_t rowBytes = float32 ? uint64_t{table.inputSize} * sizeof(float)
                                    : quant_stored_row_bytes(stored.formatId, table.inputSize);
  if (!rowBytes) throw std::invalid_argument("token rows take whole blocks of their format");
  requireBytes(stored.rows, uint64_t{table.outputSize} * rowBytes, "token table");
  struct Params { uint32_t rows, vocabulary, hidden, count, first, indexed; };
  const Params params{rows, table.outputSize, table.inputSize, count, indices ? indexBase : first, uint32_t(bool(indices))};
  graph.add(std::string(element == FloatOutput::Float32 ? "saved_embed_f32_" : "saved_embed_") +
                (float32 ? "f32" : stored.format().name),
            {tokens, stored.rows, output, indices ? indices : tokens}, params,
            {(count * table.inputSize + 255) / 256, 1, 1}, {256, 1, 1});
}

void Embedding::addLoraOwned(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                             metal::MetalBuffer tokenRows, metal::MetalBuffer columns, metal::MetalBuffer magnitudes,
                             metal::MetalBuffer output, uint32_t rows, uint32_t vocab, uint32_t width, uint32_t rank,
                             uint32_t count, uint32_t first, metal::MetalBuffer indices, uint32_t indexBase,
                             FloatOutput element) {
  if (!count) return;
  if (!rows || !vocab || !width || !rank || (!indices && (first > rows || count > rows - first)))
    throw std::invalid_argument("invalid embedding LoRA rows");
  requireBytes(tokens, uint64_t{rows} * 4, "embedding tokens");
  requireBytes(output, uint64_t{rows} * width * elementBytes(element), "embedding output");
  requireBytes(tokenRows, uint64_t{vocab} * rank * 2, "embedding LoRA token rows");
  requireBytes(columns, uint64_t{width} * rank * 2, "embedding LoRA columns");
  if (indices) requireBytes(indices, uint64_t{count} * 4, "embedding owner indices");
  if (magnitudes) requireBytes(magnitudes, uint64_t{width} * 4, "embedding DoRA ratios");
  struct Params { uint32_t rows, vocab, width, rank, count, first, indexed, dora; };
  const Params p{rows, vocab, width, rank, count, indices ? indexBase : first,
                 uint32_t(bool(indices)), uint32_t(bool(magnitudes))};
  graph.add(kernelInstance("embedding_lora_rows", element), {tokens, tokenRows, columns, output, indices ? indices : tokens,
                                     magnitudes ? magnitudes : tokens},
            p, {(width + 255) / 256, count, 1}, {256, 1, 1});
}

void Embedding::addTokenRowsOwned(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                                  metal::MetalBuffer tokenIds, metal::MetalBuffer replacements, metal::MetalBuffer output,
                                  uint32_t rows, uint32_t width, uint32_t tokenCount, uint32_t count,
                                  uint32_t first, metal::MetalBuffer indices, uint32_t indexBase, FloatOutput element,
                                  uint32_t formatId) {
  if (!count || !tokenCount) return;
  if (!rows || !width || (!indices && (first > rows || count > rows - first)))
    throw std::invalid_argument("invalid trainable embedding rows");
  requireBytes(tokens, uint64_t{rows} * 4, "embedding tokens");
  requireBytes(output, uint64_t{rows} * width * elementBytes(element), "embedding output");
  requireBytes(tokenIds, uint64_t{tokenCount} * 4, "trainable token ids");
  if (formatId != GGUF_FMT_BF16 && formatId != GGUF_FMT_F16 && formatId != QuantizedSegment::kFloat32)
    throw std::invalid_argument("unsupported trainable embedding row format");
  requireBytes(replacements, uint64_t{tokenCount} * width *
                                 (formatId == QuantizedSegment::kFloat32 ? 4 : 2), "trainable token rows");
  if (indices) requireBytes(indices, uint64_t{count} * 4, "embedding owner indices");
  struct Params { uint32_t rows, width, tokenCount, count, first, indexed; };
  const Params p{rows, width, tokenCount, count, indices ? indexBase : first, uint32_t(bool(indices))};
  const std::string kernel = kernelInstance("embedding_token_rows", element) +
                             (formatId == GGUF_FMT_BF16 ? "" : formatId == GGUF_FMT_F16 ? "_f16" : "_f32_source");
  // One SIMD group per row shares the matching replacement across all columns.
  graph.add(kernel, {tokens, tokenIds, replacements, output, indices ? indices : tokens},
            p, {count, 1, 1}, {32, 1, 1});
}

void Embedding::addDoraNorm(metal::CommandGraph &graph, const EmbeddingWeights &base, metal::MetalBuffer tokenRows,
                            metal::MetalBuffer columns, metal::MetalBuffer ratios, metal::MetalBuffer tokenIds,
                            metal::MetalBuffer scratch, metal::MetalBuffer partials, uint32_t rank,
                            metal::MetalBuffer replacementIds, metal::MetalBuffer replacementRows,
                            uint32_t replacementCount, FloatOutput element, uint32_t replacementFormat) {
  constexpr uint32_t chunk = 256;
  const uint32_t width = base.inputSize, vocab = base.outputSize, chunks = (vocab + chunk - 1) / chunk;
  requireBytes(tokenIds, uint64_t{vocab} * 4, "DoRA token ids");
  requireBytes(scratch, uint64_t{std::min(chunk, vocab)} * width * elementBytes(element), "DoRA embedding scratch");
  requireBytes(partials, uint64_t{chunks} * width * 4, "DoRA norm partials");
  requireBytes(ratios, uint64_t{width} * 4, "DoRA magnitudes");
  for (uint32_t part = 0; part < chunks; ++part) {
    const uint32_t first = part * chunk, count = std::min(chunk, vocab - first);
    auto chunkTokens = tokenIds.view(uint64_t{first} * 4, uint64_t{count} * 4);
    add(graph, chunkTokens, base, scratch, count, element);
    if (replacementCount)
      addTokenRowsOwned(graph, chunkTokens, replacementIds, replacementRows, scratch, count, width,
                        replacementCount, count, 0, {}, 0, element, replacementFormat);
    struct Params { uint32_t width, rank, first, count, part; };
    graph.add(kernelInstance("embedding_dora_partial", element), {scratch, tokenRows, columns, partials},
              Params{width, rank, first, count, part}, {(width + 255) / 256, 1, 1}, {256, 1, 1});
  }
  struct FinalParams { uint32_t width, chunks; };
  graph.add("embedding_dora_finish", {partials, ratios}, FinalParams{width, chunks},
            {(width + 255) / 256, 1, 1}, {256, 1, 1});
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

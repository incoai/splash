#include "ops/HybridText.hpp"

#include "metal/abi/BlockIndexer.h"
#include "ops/BufferExtent.hpp"
#include "ops/SparseSelect.hpp"

#include <algorithm>
#include <stdexcept>

namespace splash::ops {

using metal::CommandGraph;
using metal::MetalBuffer;

namespace {
constexpr uint32_t kQuery = SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
constexpr uint32_t kIndex = SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH;
constexpr uint32_t kScoreRows = 64;
}

HybridText::HybridText(metal::MetalBackend &backend, uint32_t rows, uint32_t context)
    : backend_(backend), linear_(backend.capabilities()), capacity_(rows), context_(context) {
  if (!rows || rows > 8192 || !context || context > 1048576)
    throw std::invalid_argument("invalid hybrid workspace");
  const auto bytes = [&](uint64_t size) {
    return backend.allocateBuffer(size, metal::BufferStorage::Shared, "hybrid text scratch");
  };
  auto matrix = [&](uint64_t width) { return bytes(width * DenseLinear::paddedRows(rows) * 2); };
  constexpr uint32_t page = SPLASH_TARGET_KV_BLOCK_TOKENS;
  const uint32_t count = (context + page - 1) / page;
  pages = bytes(count * 4);
  for (uint32_t i = 0; i < count; ++i) static_cast<uint32_t *>(pages.contents())[i] = i;
  streams = bytes(uint64_t{rows} * 3 * WIDE_WIDTH * 4);
  input = matrix(WIDE_WIDTH);
  prediction = matrix(WIDE_WIDTH);
  shortcut = matrix(WIDE_WIDTH);
  update = matrix(WIDE_WIDTH);
  zeros_ = bytes(12288 * 2);
  std::fill_n(static_cast<uint16_t *>(zeros_.contents()), 12288, uint16_t{});
  expanded_ = matrix(12288);
  for (uint32_t i = 0; i < 3; ++i) {
    delta.projected[i] = matrix(DeltaProduct::widths[i]);
    delta.convolved[i] = bytes(uint64_t{rows} * DeltaProduct::widths[i] * 4);
  }
  delta.strength = matrix(GDP_HEADS * GDP_STEPS);
  delta.decay = matrix(GDP_HEADS);
  delta.gate = matrix(GDP_OUTPUT);
  delta.recurrent = bytes(uint64_t{rows} * GDP_OUTPUT * 4);
  delta.output = matrix(GDP_OUTPUT);
  latent_ = matrix(LATENT_WIDTH);
  logits_ = bytes(rows * LATENT_EXPERTS * 4);
  routes_ = bytes(rows * LATENT_ROUTES * 4);
  grouped_ = bytes((1 + rows * LATENT_ROUTES + 16 * LATENT_EXPERTS) * 4);
  scales_ = bytes(rows * LATENT_ROUTES * 4);
  expertHidden_ = matrix(LATENT_ROUTES * LATENT_HIDDEN);
  expertOut_ = matrix(LATENT_ROUTES * LATENT_WIDTH);
  routedOut_ = matrix(WIDE_WIDTH);
  queries_ = matrix(kQuery);
  keys_ = matrix(SPARSE_MQA_WIDTH);
  values_ = matrix(SPARSE_MQA_WIDTH);
  indexQ_ = matrix(kIndex);
  indexK_ = matrix(SPARSE_INDEX_WIDTH);
  indexHeads_ = matrix(SPARSE_INDEX_HEADS);
  scores_ = bytes(uint64_t{std::min(rows, kScoreRows)} * context * 4);
  positions_ = bytes(uint64_t{rows} * SPARSE_KEYS * 4);
}

void HybridText::project(CommandGraph &graph, const TextMatrix &m, const MetalBuffer &x, const MetalBuffer &out,
                         uint32_t rows, bool floatOutput) const {
  if (!rows || rows > capacity_ || !m.outputs || !m.inputs || m.inputs % 4 || m.inputs > 12288 || m.outputs > 262144)
    throw std::invalid_argument("invalid hybrid projection");
  requireBytes(m.values, uint64_t{m.inputs} * m.outputs * 2, "text matrix");
  requireBytes(x, uint64_t{rows} * m.inputs * 2, "text input");
  requireBytes(out, uint64_t{rows} * m.outputs * (floatOutput ? 4 : 2), "text output");
  if (rows < 32 || floatOutput || m.outputs % DenseLinear::kOutputMultiple || m.inputs % DenseLinear::kInputMultiple) {
    graph.add(floatOutput ? "text_project_f32" : "text_project_bf16", {x, m.values, out},
              TextProjectionParams{m.inputs, m.outputs}, {(m.outputs + 7) / 8, rows, 1});
  } else {
    DenseWeights w{m.values, zeros_};
    DenseLinear::requireWeights(w, m.outputs, m.inputs, "text projection");
    linear_.add(graph, w, m.outputs, m.inputs, x, out, rows);
  }
}

void HybridText::embed(CommandGraph &graph, const MetalBuffer &tokens, const MetalBuffer &table, uint32_t rows) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid embedding rows");
  requireBytes(tokens, uint64_t{rows} * 4, "token IDs");
  requireBytes(table, uint64_t{262144} * WIDE_WIDTH * 2, "token table");
  graph.add("wide_embed", {tokens, table, streams}, {WIDE_WIDTH / 256, rows, 1});
}

void HybridText::read(CommandGraph &graph, const WideReader &r, const MetalBuffer &out, uint32_t rows) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid reader rows");
  requireBytes(r.read, 6, "read logits");
  requireBytes(r.norm, WIDE_WIDTH * 2, "read norm");
  requireBytes(out, uint64_t{rows} * WIDE_WIDTH * 2, "read output");
  graph.add("wide_read_norm", {streams, r.read, r.norm, out}, {rows, 1, 1});
}

void HybridText::write(CommandGraph &graph, const WideWriter &w, uint32_t rows) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid writer rows");
  requireBytes(w.write, 6, "write logits");
  requireBytes(w.retention, 6, "retention logits");
  graph.add("wide_write", {streams, update, w.write, w.retention}, {WIDE_WIDTH / 256, rows, 1});
}

void HybridText::dense(CommandGraph &graph, const TextMatrix &up, const TextMatrix &down, uint32_t rows) const {
  if (up.outputs % 256 || up.outputs > 12288 || down.inputs != up.outputs)
    throw std::invalid_argument("invalid squared ReLU projection");
  project(graph, up, input, expanded_, rows);
  graph.add("clamped_squared_relu", {expanded_}, {uint64_t{rows} * up.outputs / 256, 1, 1});
  project(graph, down, expanded_, update, rows);
}

void HybridText::routed(CommandGraph &graph, const LatentWeights &w, uint32_t rows) const {
  constexpr uint64_t elements = uint64_t{LATENT_EXPERTS} * LATENT_HIDDEN * LATENT_WIDTH;
  for (const auto *m : {&w.expand, &w.contract}) {
    requireBytes(m->codes, elements / 2, "expert weights");
    requireBytes(m->scales, elements / 32, "expert scales");
  }
  requireBytes(w.norm, LATENT_WIDTH * 2, "expert norm");
  requireBytes(w.bias, LATENT_EXPERTS * 4, "router bias");
  project(graph, w.gate, shortcut, logits_, rows, true);
  project(graph, w.down, shortcut, latent_, rows);
  graph.add("latent_routes", {logits_, w.bias, routes_, scales_}, {rows, 1, 1}, {32, 1, 1});
  if (rows >= 128) {
    const uint32_t count = rows * LATENT_ROUTES;
    const uint32_t tiles = count / 16 + LATENT_EXPERTS;
    graph.add("latent_group", {routes_, grouped_}, count, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
    graph.add("latent_expand_batch", {latent_, w.expand.codes, w.expand.scales, routes_, grouped_, expertHidden_},
              {LATENT_HIDDEN / 64, tiles, 1}, {128, 1, 1});
    graph.add("latent_contract_batch", {expertHidden_, w.contract.codes, w.contract.scales, routes_, grouped_, expertOut_},
              {LATENT_WIDTH / 64, tiles, 1}, {128, 1, 1});
  } else {
    graph.add("latent_expand", {latent_, w.expand.codes, w.expand.scales, routes_, expertHidden_},
              {LATENT_HIDDEN / 8, rows * LATENT_ROUTES, 1});
    graph.add("latent_contract", {expertHidden_, w.contract.codes, w.contract.scales, routes_, expertOut_},
              {LATENT_WIDTH / 8, rows * LATENT_ROUTES, 1});
  }
  graph.add("latent_combine", {expertOut_, scales_, w.norm, latent_}, {rows, 1, 1});
  project(graph, w.up, latent_, routedOut_, rows);
  graph.add("shared_routed_sum", {update, routedOut_}, {rows * WIDE_WIDTH / 256, 1, 1});
}

void HybridText::attention(CommandGraph &graph, const SparseWeights &w, const SparseHistory &cache,
                           uint32_t offset, uint32_t rows, SparsePass pass) const {
  if (!rows || rows > capacity_ || uint64_t{offset} + rows > context_)
    throw std::invalid_argument("invalid sparse attention range");
  const uint32_t end = offset + rows;
  auto round = [&](MetalBuffer x, MetalBuffer y, uint32_t width, bool store = false) {
    graph.add("sparse_round", {x, y, pages}, SparseRows{offset, store ? rows : 0, width}, {rows * width / 128, 1, 1}, {128, 1, 1});
  };
  auto append = [&](MetalBuffer x, MetalBuffer cacheRows, uint32_t width) {
    requireBytes(cacheRows, uint64_t{context_} * width * 2, "sparse cache");
    if (pass != SparsePass::Target && width == SPARSE_MQA_WIDTH)
      graph.add("sparse_store", {x, cacheRows, pages}, SparseRows{offset, rows, width}, {rows * width / 256, 1, 1});
    else
      round(x, cacheRows, width, true);
  };
  auto norm = [&](MetalBuffer x, MetalBuffer weight, MetalBuffer bias, MetalBuffer out, uint32_t width) {
    requireBytes(weight, width * 2, "indexer weight");
    requireBytes(bias, width * 2, "indexer bias");
    graph.add("sparse_layer_norm", {x, weight, bias, out}, width, {rows, 1, 1}, {128, 1, 1});
  };
  project(graph, w.k, input, keys_, rows);
  project(graph, w.v, input, values_, rows);
  append(keys_, cache.keys, SPARSE_MQA_WIDTH);
  append(values_, cache.values, SPARSE_MQA_WIDTH);
  project(graph, w.indexK, input, indexK_, rows);
  norm(indexK_, w.normK, w.biasK, keys_, SPARSE_INDEX_WIDTH);
  append(keys_, cache.index, SPARSE_INDEX_WIDTH);
  if (pass == SparsePass::PredictionCache) return;
  project(graph, w.q, input, queries_, rows);
  if (end > SPARSE_KEYS) {
    norm(input, w.normQ, w.biasQ, expanded_, WIDE_WIDTH);
    project(graph, w.indexQ, expanded_, indexQ_, rows);
    round(indexQ_, expanded_, kIndex);
    project(graph, w.heads, input, indexHeads_, rows);
    const uint32_t dense = offset < SPARSE_KEYS ? SPARSE_KEYS - offset : 0;
    for (uint32_t first = dense; first < rows; first += kScoreRows) {
      const uint32_t count = std::min(kScoreRows, rows - first);
      const uint32_t stride = offset + first + count;
      auto part = [&](MetalBuffer b, uint32_t bytes) {
        return backend_.view(b, uint64_t{first} * bytes, uint64_t{count} * bytes);
      };
      graph.add("sparse_token_scores", {part(expanded_, kIndex * 2), cache.index,
                part(indexHeads_, SPARSE_INDEX_HEADS * 2), scores_, pages}, SparseRows{offset + first, count, stride},
                {(stride + BLOCK_INDEXER_SCORE_BLOCKS - 1) / BLOCK_INDEXER_SCORE_BLOCKS,
                 (count + BLOCK_INDEXER_SCORE_ROWS - 1) / BLOCK_INDEXER_SCORE_ROWS, 1},
                {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
      SparseSelect::add(graph, scores_, part(positions_, SPARSE_KEYS * 4), count,
                        {offset + first, stride, SPARSE_KEYS});
    }
  }
  graph.add("sparse_mqa", {queries_, cache.keys, cache.values, positions_, expanded_, pages}, SparseRows{offset, rows, end},
            {SPARSE_QUERY_HEADS, rows, 1}, {32, 1, 1});
  project(graph, w.out, expanded_, update, rows);
}

void HybridText::predict(CommandGraph &graph, const PredictionWeights &w, const SparseHistory &cache,
                         const MetalBuffer &ids, const MetalBuffer &embedding, const MetalBuffer &hidden,
                         uint32_t offset, uint32_t rows, bool cacheOnly) const {
  if (!rows || rows > capacity_ || uint64_t{offset} + rows > context_)
    throw std::invalid_argument("invalid prediction range");
  requireBytes(ids, rows * 4, "prediction tokens");
  requireBytes(hidden, rows * WIDE_WIDTH * 2, "prediction hidden rows");
  requireBytes(embedding, uint64_t{262144} * WIDE_WIDTH * 2, "prediction embeddings");
  for (const auto &weight : {w.normE, w.normH, w.attentionNorm, w.shortcutNorm, w.ffnNorm, w.outputNorm})
    requireBytes(weight, WIDE_WIDTH * 2, "prediction norm");
  graph.add("prediction_pair", {ids, embedding, hidden, w.normE, w.normH, expanded_}, {2, rows, 1});
  project(graph, w.projection, expanded_, prediction, rows);
  auto norm = [&](MetalBuffer weight, MetalBuffer out) {
    graph.add("prediction_norm", {prediction, weight, out}, {rows, 1, 1});
  };
  norm(w.attentionNorm, input);
  attention(graph, w.attention, cache, offset, rows, cacheOnly ? SparsePass::PredictionCache : SparsePass::Prediction);
  if (cacheOnly) return;
  norm(w.shortcutNorm, shortcut);
  graph.add("shared_routed_sum", {prediction, update}, {rows * WIDE_WIDTH / 256, 1, 1});
  norm(w.ffnNorm, input);
  dense(graph, w.up, w.down, rows);
  routed(graph, w.routed, rows);
  graph.add("shared_routed_sum", {prediction, update}, {rows * WIDE_WIDTH / 256, 1, 1});
  norm(w.outputNorm, prediction);
}

void HybridText::propose(CommandGraph &graph, const TextMatrix &head, const MetalBuffer &id) const {
  requireBytes(id, 4, "proposal token");
  project(graph, head, prediction, streams, 1, true);
  graph.add("prediction_argmax", {streams, id}, head.outputs, {1, 1, 1});
}

} // namespace splash::ops

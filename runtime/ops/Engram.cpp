#include "ops/Engram.hpp"
#include "metal/abi/VerifyTree.h"

#include "ops/BufferExtent.hpp"
#include "ops/Embedding.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {

void Engram::addHash(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer prior,
                     metal::MetalBuffer tokenMap, metal::MetalBuffer multipliers, metal::MetalBuffer primes,
                     metal::MetalBuffer offsets, metal::MetalBuffer rows, const EngramHashParams &params,
                     metal::MetalBuffer packedLanes) {
  if (!params.rows || !params.lane_rows || !params.layers || params.layers > ENGRAM_MAX_LAYERS || params.ngram < 2 ||
      params.ngram > ENGRAM_MAX_NGRAM || !params.heads || !params.vocabulary)
    throw std::invalid_argument("invalid Engram hash");
  const uint64_t per = uint64_t{params.ngram - 1} * params.heads;
  const uint32_t lanes = packedLanes ? params.lane_rows : (params.rows + params.lane_rows - 1) / params.lane_rows;
  if (packedLanes) {
    if (lanes > SPLASH_MAXIMUM_BATCH_WIDTH)
      throw std::invalid_argument("invalid packed Hy4 Engram lanes");
    requireBytes(packedLanes, uint64_t{lanes} * sizeof(SplashLaneRows), "Engram packed lanes");
  }
  requireBytes(tokens, uint64_t{params.rows} * sizeof(uint32_t), "Engram hash tokens");
  requireBytes(prior, uint64_t{lanes} * (params.ngram - 1) * sizeof(uint32_t), "Engram hash prior tokens");
  requireBytes(multipliers, uint64_t{params.layers} * params.ngram * sizeof(int64_t), "Engram hash multipliers");
  requireBytes(primes, uint64_t{params.layers} * per * sizeof(int64_t), "Engram hash primes");
  requireBytes(offsets, uint64_t{params.layers} * per * sizeof(int64_t), "Engram hash offsets");
  requireBytes(rows, uint64_t{params.rows} * params.layers * per * sizeof(uint32_t), "Engram hash rows");
  requireBytes(tokenMap, uint64_t{params.vocabulary} * sizeof(int32_t), "Engram token map");
  std::vector<metal::MetalBuffer> buffers{std::move(tokens), std::move(prior), std::move(tokenMap),
      std::move(multipliers), std::move(primes), std::move(offsets), std::move(rows)};
  if (packedLanes) buffers.push_back(std::move(packedLanes));
  const char *pipeline = buffers.size() == 8 ? "hy4_engram_hash_packed" : "hy4_engram_hash";
  graph.add(pipeline, std::move(buffers), params, {params.rows, params.layers, 1}, {1, 1, 1});
}

void Engram::addLookup(metal::CommandGraph &graph, metal::MetalBuffer ids, const EmbeddingWeights &table,
                        metal::MetalBuffer gathered, metal::MetalBuffer weights, metal::MetalBuffer normalized,
                        uint32_t rows, uint32_t heads) {
  Embedding::add(graph, std::move(ids), table, gathered, rows * heads);
  addLookupNorm(graph, std::move(gathered), std::move(weights), std::move(normalized), rows, heads, table.inputSize);
}

void Engram::addLookupNorm(metal::CommandGraph &graph, metal::MetalBuffer gathered, metal::MetalBuffer weights,
                            metal::MetalBuffer normalized, uint32_t rows, uint32_t heads, uint32_t width) {
  if (!rows || !heads || !width) throw std::invalid_argument("invalid Engram lookup shape");
  const uint64_t values = uint64_t{rows} * heads * width;
  requireBytes(gathered, values * sizeof(uint16_t), "Engram lookup rows");
  requireBytes(weights, uint64_t{heads} * width * sizeof(float), "Engram lookup weights");
  requireBytes(normalized, values * sizeof(uint16_t), "Engram normalized rows");
  graph.add("hy4_engram_lookup_norm", {std::move(gathered), std::move(weights), std::move(normalized)},
            EngramParams{rows, width, 0x1p-23f, 0}, {rows, heads, 1}, {32, 1, 1});
}

void Engram::addHy4Gate(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer kv,
                         metal::MetalBuffer bias, metal::MetalBuffer weights, metal::MetalBuffer gamma,
                         metal::MetalBuffer scale, uint32_t hidden, uint32_t rows) {
  if (!rows || !hidden) throw std::invalid_argument("invalid Hy4 Engram gate shape");
  requireBytes(streams, uint64_t{rows} * MHC_STREAMS * hidden * sizeof(float), "Engram streams");
  requireBytes(kv, uint64_t{rows} * (MHC_STREAMS + 1) * hidden * sizeof(uint16_t), "Engram projection");
  requireBytes(bias, uint64_t{MHC_STREAMS + 1} * hidden * sizeof(float), "Engram key/value bias");
  requireBytes(weights, uint64_t{MHC_STREAMS} * hidden * sizeof(float), "Engram gate weights");
  requireBytes(gamma, uint64_t{hidden} * sizeof(float), "Engram signal weights");
  requireBytes(scale, uint64_t{MHC_STREAMS} * hidden * sizeof(float), "Engram stream offset");
  graph.add("hy4_engram_gate", {std::move(streams), std::move(kv), std::move(bias), std::move(weights),
                               std::move(gamma), std::move(scale)},
            EngramParams{rows, hidden, 0x1p-23f, 1e-6f}, {rows, MHC_STREAMS, 1}, {ENGRAM_THREADS, 1, 1});
}

} // namespace splash::ops

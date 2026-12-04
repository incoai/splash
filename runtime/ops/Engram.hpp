#pragma once

// Hy4's Engram (kernels/shared/engram.metal): a row's hashed table rows,
// gathered, normalized and projected into a key per stream and a value, gate
// the value into each stream of the hyper-connected residual
// (ops/ManifoldHyperConnection.hpp). The rows' hashes come from the host or
// the GPU (addHash); the host reads the rows from the table's file.

#include "metal/CommandGraph.hpp"
#include "metal/abi/Engram.h"
#include "ops/Weights.hpp"

#include <cstdint>

namespace splash::ops {

struct Engram final {
  static void addLookup(metal::CommandGraph &graph, metal::MetalBuffer ids, const EmbeddingWeights &table,
                        metal::MetalBuffer gathered, metal::MetalBuffer weights, metal::MetalBuffer normalized,
                        uint32_t rows, uint32_t heads);
  static void addLookupNorm(metal::CommandGraph &graph, metal::MetalBuffer gathered, metal::MetalBuffer weights,
                            metal::MetalBuffer normalized, uint32_t rows, uint32_t heads, uint32_t width);
  static void addHy4Gate(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer kv,
                         metal::MetalBuffer bias, metal::MetalBuffer weights, metal::MetalBuffer gamma,
                         metal::MetalBuffer scale, uint32_t hidden, uint32_t rows);

  // The table rows of a verify step's rows (EngramHashParams), into `rows`
  // (uint32 [layers][rows][(ngram - 1) * heads]): of their tokens (uint32
  // [rows]) and each lane's prior tokens (uint32 [lanes][ngram - 1], the one
  // just before the lane's first row first), by the hash tables (the token
  // map, int32 [vocabulary]; multipliers, int64 [layers][ngram]; primes and
  // offsets, int64 [layers][(ngram - 1) * heads]); a token at or past
  // params.vocabulary hashes as the pad token.
  static void addHash(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer prior,
                      metal::MetalBuffer tokenMap, metal::MetalBuffer multipliers, metal::MetalBuffer primes,
                      metal::MetalBuffer offsets, metal::MetalBuffer rows, const EngramHashParams &params,
                      metal::MetalBuffer packedLanes = {});
};

} // namespace splash::ops

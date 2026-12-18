#include "ops/LoopRes.hpp"

#include "metal/abi/LoopRes.h"
#include "ops/BufferExtent.hpp"
#include "ops/RowCopy.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

namespace splash::ops {

void LoopRes::addStoreBank(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer bank,
                           uint32_t slot, uint32_t rows, uint32_t maxRows, uint32_t hiddenSize) {
  if (!rows || !hiddenSize || maxRows < rows) throw std::invalid_argument("invalid LoopRes bank store");
  RowCopy::add(graph, std::move(hidden), RowRegion{0, hiddenSize, 0}, std::move(bank),
               RowRegion{static_cast<uint32_t>(uint64_t{slot} * maxRows), hiddenSize, 0}, rows, hiddenSize);
}

void LoopRes::addRoute(metal::CommandGraph &graph, metal::MetalBuffer hiddenInOut, metal::MetalBuffer bank,
                       const ops::NormWeights &normKey, const ops::NormWeights &normQuery, metal::MetalBuffer kLoop,
                       metal::MetalBuffer relBias, metal::MetalBuffer wPseudo, metal::MetalBuffer aQ,
                       metal::MetalBuffer bQ, const Route &route, uint32_t rows, uint32_t maxRows) {
  if (!rows || !route.hiddenSize || route.hiddenSize > 5120 || maxRows < rows ||
      !route.numHeads || route.hiddenSize % route.numHeads || route.queryRank > 128 || route.sources.empty() ||
      route.sources.size() > LOOPRES_MAX_SOURCES || !normKey.float32 || !normQuery.float32)
    throw std::invalid_argument("invalid LoopRes route");
  const uint64_t hidden = route.hiddenSize;
  const uint64_t relSlots = route.relSlots;
  const uint64_t sites = route.sites;
  uint32_t maxKeyId = 0;
  for (const Source &source : route.sources)
    maxKeyId = std::max(maxKeyId, source.keyId);
  requireBytes(hiddenInOut, uint64_t{rows} * hidden * 2, "LoopRes hidden");
  requireBytes(bank, uint64_t{maxRows} * (uint64_t{1} + sites) * hidden * 2, "LoopRes bank");
  requireBytes(normKey.buffer, hidden * 4, "LoopRes norm_key");
  requireBytes(normQuery.buffer, hidden * 4, "LoopRes norm_query");
  requireBytes(kLoop, uint64_t{maxKeyId + 1} * hidden * 4, "LoopRes k_loop");
  requireBytes(relBias, sites * route.numHeads * relSlots * 4, "LoopRes rel_bias");
  requireBytes(wPseudo, uint64_t{route.passSlot + 1} * sites * hidden * 4, "LoopRes w_pseudo");
  requireBytes(aQ, sites * route.queryRank * hidden * 4, "LoopRes a_q");
  requireBytes(bQ, sites * hidden * route.queryRank * 4, "LoopRes b_q");

  LoopResRouteParams params{};
  params.rows = rows;
  params.max_rows = maxRows;
  params.hidden = route.hiddenSize;
  params.num_heads = route.numHeads;
  params.head_dim = route.hiddenSize / route.numHeads;
  params.query_rank = route.queryRank;
  params.site = route.site;
  params.pass_slot = route.passSlot;
  params.num_sources = static_cast<uint32_t>(route.sources.size());
  params.rel_slots = route.relSlots;
  params.sites = route.sites;
  params.inv_sqrt_head_dim = 1.0F / std::sqrt(static_cast<float>(params.head_dim));
  for (size_t i = 0; i < route.sources.size(); ++i) {
    params.source_slots[i] = route.sources[i].slot;
    params.key_ids[i] = route.sources[i].keyId;
    params.rel_ids[i] = route.sources[i].relId;
  }
  graph.add("loopres_route",
            {hiddenInOut, bank, normKey.buffer, normQuery.buffer, kLoop, relBias, wPseudo, aQ, bQ, hiddenInOut},
            params, {rows, 1, 1}, {256, 1, 1});
}

} // namespace ops

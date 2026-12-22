#include "ops/MtpHead.hpp"

#include "ops/BufferExtent.hpp"

#include <cmath>
#include <stdexcept>

namespace splash::ops {

void MtpHead::addAttention(metal::CommandGraph &graph, const MtpAttentionBuffers &buffers, MtpAttentionParams params) {
  const uint64_t keys = uint64_t{params.ring_count} + params.chain_rows;
  if (!params.kv_heads || !params.dimension || !params.query_heads || params.query_heads % params.kv_heads || !keys ||
      keys > SPLASH_MTP_HEAD_KEYS || params.ring_count > params.ring_rows || params.ring_first >= params.ring_rows)
    throw std::invalid_argument("invalid MTP head attention");
  params.scale = 1.0F / std::sqrt(static_cast<float>(params.dimension));
  const uint64_t queryBytes = uint64_t{params.query_heads} * params.dimension * sizeof(uint16_t);
  const uint64_t kvBytes = uint64_t{2} * params.kv_heads * params.dimension * sizeof(uint16_t);
  requireBytes(buffers.queries, queryBytes, "MTP attention queries");
  requireBytes(buffers.output, queryBytes, "MTP attention output");
  requireBytes(buffers.ring, params.ring_rows * kvBytes, "MTP attention ring");
  requireBytes(buffers.chain, params.chain_rows * kvBytes, "MTP attention chain");
  graph.add("mtp_head_attention", {buffers.queries, buffers.ring, buffers.chain, buffers.output}, params,
            {params.query_heads, 1, 1}, {SPLASH_MTP_HEAD_THREADS, 1, 1});
}

void MtpHead::addArgmax(metal::CommandGraph &graph, const metal::MetalBuffer &logits, uint32_t values,
                        const metal::MetalBuffer &groupValues, const metal::MetalBuffer &groupIndices,
                        const metal::MetalBuffer &token) {
  if (!values) throw std::invalid_argument("an argmax of no values");
  requireBytes(logits, uint64_t{values} * sizeof(float), "argmax logits");
  requireBytes(groupValues, kArgmaxGroups * sizeof(float), "argmax group values");
  requireBytes(groupIndices, kArgmaxGroups * sizeof(uint32_t), "argmax group indices");
  requireBytes(token, sizeof(uint32_t), "argmax token");
  const MtpArgmaxParams params{values, (values + kArgmaxGroups - 1) / kArgmaxGroups, kArgmaxGroups};
  graph.add("mtp_head_argmax_partial", {logits, groupValues, groupIndices}, params, {kArgmaxGroups, 1, 1},
            {SPLASH_MTP_HEAD_THREADS, 1, 1});
  graph.add("mtp_head_argmax_final", {groupValues, groupIndices, token}, params, {1, 1, 1},
            {SPLASH_MTP_HEAD_THREADS, 1, 1});
}

} // namespace splash::ops

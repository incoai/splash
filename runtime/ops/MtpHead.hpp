#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/MtpHead.h"

#include <cstdint>

namespace splash::ops {

// One query row's attention over an MTP head's own K/V rows
// (metal/abi/MtpHead.h): bf16 queries of every query head, the rows of the
// ring and of the chain, and the bf16 output of every query head.
struct MtpAttentionBuffers final {
  metal::MetalBuffer queries, ring, chain, output;
};

// What an MTP head runs beside the operators it shares with its target.
struct MtpHead final {
  // softmax(q k^T / sqrt(dimension)) v without positions, over
  // params.ring_count + params.chain_rows keys, 1 to SPLASH_MTP_HEAD_KEYS;
  // params.scale is set here. Throws unless each buffer holds what it reads.
  static void addAttention(metal::CommandGraph &graph, const MtpAttentionBuffers &buffers, MtpAttentionParams params);

  // The first index of the largest of `values` fp32 logits into token[0],
  // through kArgmaxGroups values and indices.
  static constexpr uint32_t kArgmaxGroups = 256;
  static void addArgmax(metal::CommandGraph &graph, const metal::MetalBuffer &logits, uint32_t values,
                        const metal::MetalBuffer &groupValues, const metal::MetalBuffer &groupIndices,
                        const metal::MetalBuffer &token);
};

} // namespace splash::ops

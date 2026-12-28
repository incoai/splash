#include "ops/Fv51.hpp"

#include "metal/abi/Fv51.h"
#include "metal/abi/MessageGate.h"
#include "metal/abi/MoE.h"
#include "ops/ShortConvolution.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kHidden = 2304;
constexpr uint32_t kAttnWidth = 3072;
constexpr uint32_t kIntermediate = 1152;
constexpr uint32_t kRoutesPerToken = 8;
constexpr uint32_t kEoraRank = 32;

void addR51Rotate2304(metal::CommandGraph &graph, const metal::MetalBuffer &x, const metal::MetalBuffer &sg,
                      const metal::MetalBuffer &q9, const metal::MetalBuffer &xRot, uint32_t rows) {
  const Fv51R51Params params{.rows = rows, .width = kHidden, .has_eora = 0u, .full_stride = 0u};
  graph.add("fv51_r51_rotate_2304", {x, sg, q9, xRot}, params, {9u, rows, 1}, {256, 1, 1});
}

void addR51Rotate3072(metal::CommandGraph &graph, const metal::MetalBuffer &x, const metal::MetalBuffer &sg,
                      const metal::MetalBuffer &q3, const metal::MetalBuffer &xRot, const metal::MetalBuffer &eoraB,
                      const metal::MetalBuffer &eoraT, bool hasEora, uint32_t rows) {
  const Fv51R51Params params{.rows = rows, .width = kAttnWidth, .has_eora = hasEora ? 1u : 0u, .full_stride = 0};
  const metal::MetalBuffer &bBuf = hasEora ? eoraB : eoraT;
  if (rows >= 32u) {
    graph.add("fv51_r51_3072_v2", {x, sg, q3, xRot, bBuf, eoraT}, params, {3u + (hasEora ? 32u : 0u), rows, 1},
              {128, 1, 1});
    return;
  }
  graph.add("fv51_r51_3072_fused", {x, sg, q3, xRot, bBuf, eoraT}, params, {24u + (hasEora ? 32u : 0u), rows, 1},
            {128, 1, 1});
}

} // namespace

uint64_t Fv51Scratch::requiredBytes(uint32_t maxRows) noexcept {
  if (!maxRows) return 0;
  const uint64_t r = maxRows;
  const auto pageAlign = [](uint64_t bytes) noexcept { return (bytes + 16383ull) & ~16383ull; };
  return pageAlign(r * 3u * kAttnWidth * sizeof(uint16_t)) +
         pageAlign((r * kRoutesPerToken + 128ull) * kHidden * sizeof(uint16_t)) +
         pageAlign(r * kEoraRank * sizeof(float)) +
         pageAlign(r * kRoutesPerToken * kHidden * sizeof(float)) +
         pageAlign((r * kRoutesPerToken + 128ull) * kIntermediate * sizeof(uint16_t)) +
         pageAlign((4ull + r * kRoutesPerToken * 4ull) * 4ull * sizeof(uint32_t)) +
         pageAlign(r * kRoutesPerToken * sizeof(uint32_t)) +
         pageAlign(16ull);
}

Fv51Scratch Fv51Scratch::allocate(metal::MetalBackend &backend, uint32_t maxRows) {
  if (!maxRows) throw std::invalid_argument("Fv51Scratch requires at least one row");
  Fv51Scratch s;
  s.maxRows = maxRows;
  const uint64_t r = maxRows;
  s.xRot = backend.allocateBuffer(r * 3u * kAttnWidth * sizeof(uint16_t), metal::BufferStorage::Private, "fv51.x_rot");
  s.sortedXRot = backend.allocateBuffer((r * kRoutesPerToken + 128ull) * kHidden * sizeof(uint16_t),
                                        metal::BufferStorage::Private, "fv51.sorted_x_rot");
  s.eoraT = backend.allocateBuffer(r * kEoraRank * sizeof(float), metal::BufferStorage::Private, "fv51.eora_t");
  s.moeGu = backend.allocateBuffer(r * kRoutesPerToken * kHidden * sizeof(float), metal::BufferStorage::Private,
                                   "fv51.moe_gu");
  s.moeDnRot = backend.allocateBuffer((r * kRoutesPerToken + 128ull) * kIntermediate * sizeof(uint16_t),
                                      metal::BufferStorage::Private, "fv51.moe_dn_rot");
  s.moeTiles = backend.allocateBuffer((4ull + r * kRoutesPerToken * 4ull) * 4ull * sizeof(uint32_t),
                                      metal::BufferStorage::Private, "fv51.moe_tiles");
  s.moeSortedRoutes = backend.allocateBuffer(r * kRoutesPerToken * sizeof(uint32_t),
                                             metal::BufferStorage::Private, "fv51.moe_sorted_routes");
  s.routerCounter = backend.allocateBuffer(16ull, metal::BufferStorage::Shared, "fv51.router_counter");
  std::memset(s.routerCounter.contents(), 0, 16);
  return s;
}

Fv51Scratch Fv51Scratch::allocateHeadOnly(metal::MetalBackend &backend, uint32_t maxRows) {
  if (!maxRows) throw std::invalid_argument("Fv51Scratch requires at least one row");
  Fv51Scratch s;
  s.maxRows = maxRows;
  s.xRot = backend.allocateBuffer(uint64_t{maxRows} * kHidden * sizeof(uint16_t), metal::BufferStorage::Private,
                                  "fv51.head_x_rot");
  return s;
}

uint64_t Fv51Scratch::allocatedBytes() const noexcept {
  return (xRot ? xRot.allocatedBytes() : 0) + (sortedXRot ? sortedXRot.allocatedBytes() : 0) +
         (eoraT ? eoraT.allocatedBytes() : 0) + (moeGu ? moeGu.allocatedBytes() : 0) +
         (moeDnRot ? moeDnRot.allocatedBytes() : 0) + (moeTiles ? moeTiles.allocatedBytes() : 0) +
         (moeSortedRoutes ? moeSortedRoutes.allocatedBytes() : 0) +
         (routerCounter ? routerCounter.allocatedBytes() : 0);
}

std::vector<metal::MetalBuffer> Fv51Scratch::buffers() const {
  if (!maxRows) return {};
  std::vector<metal::MetalBuffer> out;
  for (const metal::MetalBuffer &buf :
       {xRot, sortedXRot, eoraT, moeGu, moeDnRot, moeTiles, moeSortedRoutes, routerCounter}) {
    if (buf) out.push_back(buf);
  }
  return out;
}

void Fv51::addEmbedding(metal::CommandGraph &graph, const Fv51InklingWeights &weights, metal::MetalBuffer tokens,
                        metal::MetalBuffer outHidden, uint32_t rows) {
  if (!rows) return;
  const Fv51EmbedWeights &e = weights.embed;
  const Fv51EmbedParams params{.rows = rows, .vocab_size = e.vocabSize, .tail_r = e.tailR, ._pad = 0};
  graph.add("fv51_embed",
            {e.tierOfTok, e.rowOfTok, e.q4Q, e.q4Sc, e.q3Q, e.q3Sc, e.tailP, e.tailAl, e.t0W, e.sg, e.q9,
             weights.vocabLutI8, std::move(tokens), std::move(outHidden)},
            params, {rows, 1, 1}, {256, 1, 1});
}

void Fv51::addAttentionQkv(metal::CommandGraph &graph, const Fv51LayerWeights &layer,
                           const std::array<metal::MetalBuffer, 3> &inputs, metal::MetalBuffer fullPacked,
                           uint32_t fullPackedStride, metal::MetalBuffer keys, metal::MetalBuffer values,
                           const QuantizedSegment &sinkSegment, uint32_t rows, const Fv51Scratch &scratch) {
  if (!rows) return;
  if (rows > scratch.maxRows) throw std::invalid_argument("Fv51 attention rows exceed scratch");

  const bool hasEora = static_cast<bool>(layer.qEoraA && layer.qEoraB);
  const bool kDiff = !inputs[1].sameView(inputs[0]);
  const bool vDiff0 = !inputs[2].sameView(inputs[0]);
  const bool vDiff1 = !inputs[2].sameView(inputs[1]);
  const uint32_t kSlot = kDiff ? 1u : 0u;
  const uint32_t vSlot = !vDiff0 ? 0u : (!vDiff1 ? kSlot : 2u);
  const uint32_t rotMask = (kSlot == 1u ? 1u : 0u) | (vSlot == 2u ? 2u : 0u);
  const uint32_t rotTgs = 9u + ((rotMask & 1u) ? 9u : 0u) + ((rotMask & 2u) ? 9u : 0u);

  // 1. Batched dispatch: rotate distinct Q/K/V inputs, optional EoRA-B, and 24-row sink.
  const Fv51R51Params rp{
      .rows = rows, .width = rotMask, .has_eora = hasEora ? 1u : 0u, .full_stride = fullPackedStride};
  const metal::MetalBuffer &qEoraBBuf = hasEora ? layer.qEoraB : scratch.eoraT;
  if (rows >= 32u) {
    const uint32_t numSlots = 1u + ((rotMask & 1u) ? 1u : 0u) + ((rotMask & 2u) ? 1u : 0u);
    graph.add("fv51_r51_qkv_2304_v2",
              {inputs[0], inputs[1], inputs[2], layer.sgAttnIn, layer.qAttnIn, scratch.xRot, qEoraBBuf, scratch.eoraT,
               sinkSegment.plane0, fullPacked},
              rp, {numSlots + (hasEora ? 32u : 0u) + 24u, rows, 1}, {256, 1, 1});
  } else {
    graph.add("fv51_r51_qkv_2304",
              {inputs[0], inputs[1], inputs[2], layer.sgAttnIn, layer.qAttnIn, scratch.xRot, qEoraBBuf, scratch.eoraT,
               sinkSegment.plane0, fullPacked},
              rp, {rotTgs + (hasEora ? 32u : 0u) + 24u, rows, 1}, {256, 1, 1});
  }

  // 2. Single pure-NF4 dispatch for Q + OG + REL + optional Q-EoRA-A (+ K/V whenever NF4).
  const bool kNf4 = layer.kBits == 4;
  const bool vNf4 = layer.vBits == 4;
  const uint32_t nf4Tgs = 204u + (kNf4 ? 32u : 0u) + (vNf4 ? 32u : 0u);
  const Fv51AttnQkvParams qp{.rows = rows,
                             .full_stride = fullPackedStride,
                             .has_eora = hasEora ? 1u : 0u,
                             .include_kv = (kNf4 ? 1u : 0u) | (vNf4 ? 2u : 0u) | (!kNf4 ? 4u : 0u) |
                                           (!vNf4 ? 8u : 0u),
                             .k_bits = kSlot,
                             .v_bits = vSlot};
  const metal::MetalBuffer &qEoraABuf = hasEora ? layer.qEoraA : scratch.eoraT;
  const bool useMpp = rows >= 17u;
  const bool useMpp128 = rows >= 512u;
  if (useMpp128) {
    const uint32_t rowTiles = (rows + 127u) / 128u;
    graph.add("fv51_attn_qkv_nf4_mpp128",
              {layer.qPay, layer.qSc, layer.ogPay, layer.ogSc, layer.relPay, layer.relSc, layer.kPay, layer.kSc,
               layer.vPay, layer.vSc, qEoraABuf, scratch.eoraT, scratch.xRot, fullPacked, keys, values},
              qp, {nf4Tgs / 2u, rowTiles, 1}, {128, 1, 1});
  } else if (useMpp) {
    const uint32_t rowTiles = (rows + 31u) / 32u;
    graph.add("fv51_attn_qkv_nf4_mpp",
              {layer.qPay, layer.qSc, layer.ogPay, layer.ogSc, layer.relPay, layer.relSc, layer.kPay, layer.kSc,
               layer.vPay, layer.vSc, qEoraABuf, scratch.eoraT, scratch.xRot, fullPacked, keys, values},
              qp, {nf4Tgs / 4u, rowTiles, 1}, {128, 1, 1});
  } else {
    const uint32_t rowBatches = (rows + 3u) / 4u;
    graph.add(rows == 1 ? "fv51_attn_qkv_nf4" : "fv51_attn_qkv_nf4_m",
              {layer.qPay, layer.qSc, layer.ogPay, layer.ogSc, layer.relPay, layer.relSc, layer.kPay, layer.kSc,
               layer.vPay, layer.vSc, qEoraABuf, scratch.eoraT, scratch.xRot, fullPacked, keys, values},
              qp, {nf4Tgs, rows == 1 ? 1u : rowBatches, 1}, {96, 1, 1});
  }

  // 3. Optional single pure-NF5 dispatch for K and/or V when 5-bit.
  const uint32_t nf5Tgs = (!kNf4 ? 32u : 0u) + (!vNf4 ? 32u : 0u);
  if (nf5Tgs) {
    if (useMpp128) {
      graph.add("fv51_attn_kv_nf5_mpp128",
                {layer.kPay, layer.kSc, layer.vPay, layer.vSc, scratch.xRot, keys, values}, qp,
                {nf5Tgs / 2u, (rows + 127u) / 128u, 1}, {128, 1, 1});
    } else if (useMpp) {
      graph.add("fv51_attn_kv_nf5_mpp",
                {layer.kPay, layer.kSc, layer.vPay, layer.vSc, scratch.xRot, keys, values}, qp,
                {nf5Tgs / 4u, (rows + 31u) / 32u, 1}, {128, 1, 1});
    } else {
      const uint32_t rowBatches = (rows + 3u) / 4u;
      graph.add(rows == 1 ? "fv51_attn_kv_nf5" : "fv51_attn_kv_nf5_m",
                {layer.kPay, layer.kSc, layer.vPay, layer.vSc, scratch.xRot, keys, values}, qp,
                {nf5Tgs, rows == 1 ? 1u : rowBatches, 1}, {192, 1, 1});
    }
  }
}

void Fv51::addAttentionOutput(metal::CommandGraph &graph, const Fv51LayerWeights &layer, metal::MetalBuffer attnHidden,
                              metal::MetalBuffer attnOutput, uint32_t rows, const Fv51Scratch &scratch) {
  if (!rows) return;
  if (rows > scratch.maxRows) throw std::invalid_argument("Fv51 attention output rows exceed scratch");
  const bool hasEora = static_cast<bool>(layer.oEoraA && layer.oEoraB);
  addR51Rotate3072(graph, attnHidden, layer.sgOIn, layer.qOIn, scratch.xRot, layer.oEoraB, scratch.eoraT, hasEora,
                   rows);
  const Fv51LinearParams params{.rows = rows,
                                .out_cols = kHidden,
                                .in_cols = kAttnWidth,
                                .out_stride = kHidden,
                                .out_offset = 0,
                                .has_eora = hasEora ? 1u : 0u};
  const metal::MetalBuffer &aBuf = hasEora ? layer.oEoraA : scratch.eoraT;
  if (rows >= 512u) {
    graph.add("fv51_nf4_g128_o_mpp128",
              {layer.oPay, layer.oSc, scratch.xRot, attnOutput, aBuf, scratch.eoraT}, params,
              {36u, (rows + 127u) / 128u, 1}, {128, 1, 1});
  } else if (rows >= 17u) {
    graph.add("fv51_nf4_g128_o_mpp",
              {layer.oPay, layer.oSc, scratch.xRot, attnOutput, aBuf, scratch.eoraT}, params,
              {18u, (rows + 31u) / 32u, 1}, {128, 1, 1});
  } else {
    const uint32_t rowBatches = (rows + 3u) / 4u;
    graph.add(rows == 1 ? "fv51_nf4_g128_o" : "fv51_nf4_g128_o_m",
              {layer.oPay, layer.oSc, scratch.xRot, attnOutput, aBuf, scratch.eoraT}, params,
              {kHidden / 32u, rows == 1 ? 1u : rowBatches, 1}, {256, 1, 1});
  }
}

void Fv51::addMoeRouting(metal::CommandGraph &graph, const Fv51LayerWeights &layer, const MoeBuffers &buffers,
                         const BlockMoeWeights &moeWeights, uint32_t rows, const Fv51Scratch &scratch) {
  if (!rows) return;
  if (rows > scratch.maxRows) throw std::invalid_argument("Fv51 MoE routing rows exceed scratch");
  const Fv51R51Params rp{.rows = rows, .width = kHidden, .has_eora = 0, .full_stride = 0};
  if (rows == 1u) {
    graph.add("fv51_moe_r51_router_topk_m1",
              {buffers.input, layer.sgGu, layer.qGu, scratch.xRot, moeWeights.router.plane0,
               buffers.scratch.groupedInput, moeWeights.selectionBias, buffers.scratch.selectedExperts,
               buffers.scratch.routingWeights, buffers.scratch.routeRows, scratch.routerCounter},
              rp, {25, 1, 1}, {256, 1, 1});
    return;
  }
  if (rows >= 32u) {
    graph.add("fv51_moe_r51_and_router_v2",
              {buffers.input, layer.sgGu, layer.qGu, scratch.xRot, moeWeights.router.plane0,
               buffers.scratch.groupedInput},
              rp, {17, rows, 1}, {256, 1, 1});
  } else {
    graph.add("fv51_moe_r51_and_router",
              {buffers.input, layer.sgGu, layer.qGu, scratch.xRot, moeWeights.router.plane0,
               buffers.scratch.groupedInput},
              rp, {25, rows, 1}, {256, 1, 1});
  }
  const Fv51MoeParams tp{.rows = rows, .routes_per_row = kRoutesPerToken, .out_cols = kHidden, .in_cols = kHidden};
  if (rows <= 16u) {
    graph.add("fv51_moe_topk_group_v8_any",
              {buffers.scratch.groupedInput, moeWeights.selectionBias, buffers.scratch.selectedExperts,
               buffers.scratch.routingWeights, buffers.scratch.routeRows, scratch.moeTiles, scratch.moeSortedRoutes},
              tp, {1, 1, 1}, {128, 1, 1});
    return;
  }
  graph.add("fv51_moe_topk_route",
            {buffers.scratch.groupedInput, moeWeights.selectionBias, buffers.scratch.selectedExperts,
             buffers.scratch.routingWeights, buffers.scratch.routeRows},
            tp, {rows, 1, 1}, {128, 1, 1});
  graph.add("fv51_moe_group_tiles_v4_m32",
            {buffers.scratch.selectedExperts, scratch.moeTiles, scratch.moeSortedRoutes}, tp, {1, 1, 1}, {128, 1, 1});
}

void Fv51::addMoeExperts(metal::CommandGraph &graph, const Fv51InklingWeights &weights, const Fv51LayerWeights &layer,
                         const MoeBuffers &buffers, uint32_t rows, const Fv51Scratch &scratch) {
  if (!rows) return;
  if (rows > scratch.maxRows) throw std::invalid_argument("Fv51 MoE rows exceed scratch");
  const uint32_t totalRoutes = rows * kRoutesPerToken;
  const Fv51MoeParams guParams{.rows = rows, .routes_per_row = kRoutesPerToken, .out_cols = kHidden, .in_cols = kHidden};
  if (rows == 1u) {
    graph.add("fv51_moe_gu",
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, buffers.scratch.selectedExperts, scratch.xRot,
               weights.expCb128k, scratch.moeGu},
              guParams, {kHidden / 32u, totalRoutes, 1}, {128, 1, 1});
  } else if (rows <= 16u) {
    const metal::IndirectGrid gridAny{scratch.moeTiles, 0};
    graph.add("fv51_moe_gu_any",
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes, scratch.xRot,
               weights.expCb128k, scratch.moeGu},
              guParams, {kHidden / 32u, totalRoutes, 1}, gridAny, {128, 1, 1});
  } else {
    graph.add("fv51_moe_gather_sorted_x",
              {scratch.moeSortedRoutes, scratch.xRot, scratch.sortedXRot, scratch.moeDnRot},
              guParams, {totalRoutes + 128u, 1, 1}, {128, 1, 1});
    const metal::IndirectGrid grid1{scratch.moeTiles, 0};
    const metal::IndirectGrid grid2{scratch.moeTiles, 16};
    const metal::IndirectGrid grid32{scratch.moeTiles, 32};
    graph.add("fv51_moe_gu_1r_v4",
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.sortedXRot, weights.expCb128k,
               scratch.moeGu},
              guParams, {kHidden / 32u, totalRoutes, 1}, grid1, {128, 1, 1});
    graph.add("fv51_moe_gu_2r_v4",
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.sortedXRot, weights.expCb128k,
               scratch.moeGu},
              guParams, {kHidden / 32u, std::max(1u, totalRoutes / 2u), 1}, grid2, {128, 1, 1});
    graph.add("fv51_moe_gu_mpp32_direct",
              {layer.moeGuPay, layer.moeGuAl, layer.moeMeta, scratch.moeTiles, scratch.sortedXRot, weights.expCb128k,
               scratch.moeGu},
              guParams, {18u, std::max(1u, totalRoutes / 4u), 1}, grid32, {128, 1, 1});
  }

  if (totalRoutes >= 32u) {
    graph.add("fv51_moe_swiglu_r51_v2", {scratch.moeGu, layer.sgDn, layer.qDn, scratch.moeDnRot}, guParams,
              {totalRoutes, 1, 1}, {128, 1, 1});
  } else {
    graph.add("fv51_moe_swiglu_r51", {scratch.moeGu, layer.sgDn, layer.qDn, scratch.moeDnRot}, guParams,
              {9, totalRoutes, 1}, {128, 1, 1});
  }

  const Fv51MoeParams dnParams{
      .rows = rows, .routes_per_row = kRoutesPerToken, .out_cols = kHidden, .in_cols = kIntermediate};
  if (rows == 1u) {
    graph.add("fv51_moe_dn",
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, buffers.scratch.selectedExperts, buffers.scratch.routeRows,
               scratch.moeDnRot, weights.expCb128k, buffers.scratch.expertOutput},
              dnParams, {kHidden / 32u, totalRoutes, 1}, {64, 1, 1});
  } else if (rows <= 16u) {
    const metal::IndirectGrid gridAny{scratch.moeTiles, 0};
    graph.add("fv51_moe_dn_any",
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes,
               buffers.scratch.routeRows, scratch.moeDnRot, weights.expCb128k, buffers.scratch.expertOutput},
              dnParams, {kHidden / 32u, totalRoutes, 1}, gridAny, {64, 1, 1});
  } else {
    const metal::IndirectGrid grid1{scratch.moeTiles, 0};
    const metal::IndirectGrid grid2{scratch.moeTiles, 16};
    const metal::IndirectGrid grid32{scratch.moeTiles, 32};
    graph.add("fv51_moe_dn_1r_v4",
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes,
               buffers.scratch.routeRows, scratch.moeDnRot, weights.expCb128k, buffers.scratch.expertOutput},
              dnParams, {kHidden / 32u, totalRoutes, 1}, grid1, {64, 1, 1});
    graph.add("fv51_moe_dn_2r_v4",
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes,
               buffers.scratch.routeRows, scratch.moeDnRot, weights.expCb128k, buffers.scratch.expertOutput},
              dnParams, {kHidden / 32u, std::max(1u, totalRoutes / 2u), 1}, grid2, {64, 1, 1});
    graph.add("fv51_moe_dn_mpp32_direct",
              {layer.moeDnPay, layer.moeDnAl, layer.moeMeta, scratch.moeTiles, scratch.moeSortedRoutes,
               buffers.scratch.routeRows, scratch.moeDnRot, weights.expCb128k, buffers.scratch.expertOutput},
              dnParams, {18u, std::max(1u, totalRoutes / 4u), 1}, grid32, {128, 1, 1});
  }
}

void Fv51::addMessageGates(metal::CommandGraph &graph, const MessageGateBuffers &buffers,
                           std::span<const MessageGateInput> gates, uint32_t hidden) {
  const auto count = static_cast<uint32_t>(gates.size());
  MessageGateParams p{.rows = 1,
                      .hidden = hidden,
                      .gates = count,
                      .x_stride = buffers.inputs * hidden,
                      .state_plane = buffers.planeRows * hidden,
                      .splits = 1,
                      .slices = 18u,
                      .inputs = {},
                      .messages = {}};
  for (uint32_t i = 0; i < count; ++i) {
    p.inputs[i] = gates[i].input;
    p.messages[i] = gates[i].message;
  }
  const auto slot = [&](uint32_t i) -> const MessageGateInput & { return gates[i < count ? i : 0]; };
  graph.add("fv51_msg_gate_down",
            {buffers.x, buffers.states, buffers.rows, slot(0).weights.down.plane0, slot(1).weights.down.plane0,
             slot(2).weights.down.plane0, buffers.sums},
            p, {count * 16u, 1, 1}, {128, 1, 1});
  graph.add("fv51_msg_gate_apply",
            {buffers.x, buffers.states, buffers.rows, buffers.sums, slot(0).weights.forget.plane0,
             slot(1).weights.forget.plane0, slot(2).weights.forget.plane0, slot(0).weights.gain.plane0,
             slot(1).weights.gain.plane0, slot(2).weights.gain.plane0, slot(0).norm.buffer, slot(1).norm.buffer,
             slot(2).norm.buffer, slot(0).output, slot(1).output, slot(2).output, buffers.gated, buffers.squares,
             buffers.counters},
            p, {count * 18u, 1, 1}, {128, 1, 1});
}

void Fv51::addHead(metal::CommandGraph &graph, const Fv51InklingWeights &weights, metal::MetalBuffer hidden,
                   metal::MetalBuffer logits, uint32_t vocabStride, uint32_t rows, const Fv51Scratch &scratch,
                   bool includeTail) {
  if (!rows) return;
  if (rows > scratch.maxRows) throw std::invalid_argument("Fv51 head rows exceed scratch");
  const Fv51HeadWeights &h = weights.head;
  const uint32_t vocabTokens = h.n4 + h.n3 + h.nt + h.n0;

  addR51Rotate2304(graph, hidden, h.sg, h.q9, scratch.xRot, rows);

  const Fv51LmHeadParams p0{.rows = rows,
                            .tier_rows = h.n0,
                            .perm_offset = h.n4 + h.n3 + h.nt,
                            .vocab_stride = vocabStride,
                            .vocab_tokens = vocabTokens,
                            ._pad = 0};
  const uint32_t rowBatches = (rows + 3u) / 4u;
  graph.add(rows == 1 ? "fv51_lmhead_t0" : "fv51_lmhead_t0_m", {h.t0W, hidden, h.invPerm, logits}, p0,
            {h.n0, rows == 1 ? 1u : rowBatches, 1}, {256, 1, 1});
  const Fv51LmHeadParams p1{.rows = rows,
                            .tier_rows = h.n4,
                            .perm_offset = 0,
                            .vocab_stride = vocabStride,
                            .vocab_tokens = vocabTokens,
                            ._pad = 0};
  const uint32_t rowBatches8 = (rows + 7u) / 8u;
  graph.add(rows == 1 ? "fv51_lmhead_t1_nf4" : (rows >= 5u ? "fv51_lmhead_t1_nf4_m8" : "fv51_lmhead_t1_nf4_m"),
            {h.t1Pay, h.t1Sc, scratch.xRot, h.invPerm, logits}, p1,
            {h.n4 / 32u, rows == 1 ? 1u : (rows >= 5u ? rowBatches8 : rowBatches), 1}, {192, 1, 1});

  const Fv51LmHeadParams p2{.rows = rows,
                            .tier_rows = h.n3,
                            .perm_offset = h.n4,
                            .vocab_stride = vocabStride,
                            .vocab_tokens = vocabTokens,
                            ._pad = 0};
  graph.add(rows == 1 ? "fv51_lmhead_t2_nf3" : (rows >= 5u ? "fv51_lmhead_t2_nf3_m8" : "fv51_lmhead_t2_nf3_m"),
            {h.t2Pay, h.t2Sc, scratch.xRot, h.invPerm, logits}, p2,
            {h.n3 / 32u, rows == 1 ? 1u : (rows >= 5u ? rowBatches8 : rowBatches), 1}, {192, 1, 1});

  const Fv51LmHeadParams p3{.rows = rows,
                            .tier_rows = h.nt,
                            .perm_offset = h.n4 + h.n3,
                            .vocab_stride = vocabStride,
                            .vocab_tokens = vocabTokens,
                            ._pad = 0};
  if (includeTail) {
    graph.add(rows == 1 ? "fv51_lmhead_t3_trellis" : (rows >= 5u ? "fv51_lmhead_t3_trellis_m8" : "fv51_lmhead_t3_trellis_m"),
              {h.t3Pay, h.t3Al, scratch.xRot, weights.vocabCb128k, h.invPerm, logits}, p3,
              {h.nt / 32u, rows == 1 ? 1u : (rows >= 5u ? rowBatches8 : rowBatches), 1}, {128, 1, 1});
  } else {
    graph.add("fv51_lmhead_t3_mask", {h.invPerm, logits}, p3, {(h.nt + 255u) / 256u, 1, 1}, {256, 1, 1});
  }
}

} // namespace splash::ops

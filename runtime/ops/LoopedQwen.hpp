#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "ops/Weights.hpp"

#include <cstdint>

namespace splash::ops {

// A single low-rank LoRA pair pre-folded with alpha/rank and (for core passes)
// its pass/remaining gate (1 + pass_delta[p] + rem_delta[r]):
//   delta = (x @ a^T) @ b_eff^T
// Both segments are BF16/F32 float segments dispatched via addGgufFloat.
struct LoopedLoraPair final {
  QuantizedSegment a{};     // [rank, in_dims]
  QuantizedSegment bEff{};  // [out_dims, rank]
  uint32_t rank = 0;

  [[nodiscard]] bool active() const noexcept { return rank != 0 && a.outputSize != 0 && bEff.outputSize != 0; }
};

struct LoopedWorkspaceEntryWeights final {
  metal::MetalBuffer normS;   // F32 [hidden]
  metal::MetalBuffer normA;   // F32 [hidden]
  QuantizedSegment entryA{};  // [rank, 2 * hidden]
  QuantizedSegment entryB{};  // [hidden, rank]
  uint32_t rank = 0;
};

struct LoopedWorkspacePassGates final {
  metal::MetalBuffer gsEff; // F32 [hidden] = tanh(g_state_base + g_state_pass[p] + g_state_rem[r])
  metal::MetalBuffer gmEff; // F32 [hidden] = g_mix_base + g_mix_pass[p] + g_mix_rem[r]
};

struct LoopedCrossPassMixerWeights final {
  NormWeights norm;         // F32 [hidden]
  QuantizedSegment mixA{};  // [rank, hidden]
  QuantizedSegment mixB{};  // [hidden, rank]
  uint32_t rank = 0;
};

struct LoopedCrossPassGates final {
  metal::MetalBuffer onePlusDk; // F32 [hidden] = 1 + delta_kappa + dkappa_pass[p] + dkappa_rem[r]
  metal::MetalBuffer gEff;      // F32 [hidden] = gamma + gamma_pass[p] + gamma_rem[r]
};

struct LoopedQwenOps final {
  static void addWorkspaceEntry(metal::CommandGraph &graph, const LoopedWorkspaceEntryWeights &weights,
                                const LoopedWorkspacePassGates &gates, metal::MetalBuffer anchor,
                                metal::MetalBuffer sPrev, metal::MetalBuffer sHatScratch,
                                metal::MetalBuffer concatScratch, metal::MetalBuffer lowRankScratch,
                                metal::MetalBuffer deltaScratch, metal::MetalBuffer output, uint32_t rows,
                                uint32_t hidden);

  static void addCrossPassMixer(metal::CommandGraph &graph, const LoopedCrossPassMixerWeights &weights,
                                const LoopedCrossPassGates &gates, metal::MetalBuffer x, metal::MetalBuffer mPrev,
                                metal::MetalBuffer normScratch, metal::MetalBuffer lowRankScratch,
                                metal::MetalBuffer deltaScratch, metal::MetalBuffer output, uint32_t rows,
                                uint32_t hidden);

  // Computes (input @ lora.a^T) @ lora.bEff^T and adds it into
  // dst[row, dstOffset .. dstOffset + lora.bEff.outputSize - 1].
  static void addLoraSlice(metal::CommandGraph &graph, const LoopedLoraPair &lora, metal::MetalBuffer input,
                           metal::MetalBuffer lowRankScratch, metal::MetalBuffer deltaScratch, metal::MetalBuffer dst,
                           uint32_t rows, uint32_t dstStride, uint32_t dstOffset);

  static void addSwiGlu(metal::CommandGraph &graph, metal::MetalBuffer gate, metal::MetalBuffer up,
                        metal::MetalBuffer output, uint32_t rows, uint32_t width);

  static void addLoopCdHidden(metal::CommandGraph &graph, metal::MetalBuffer mFinal, metal::MetalBuffer mRef,
                              metal::MetalBuffer output, uint32_t rows, uint32_t hidden, float omega, bool rmsMatch);

  // 4-stream Hyper-Connection (Qwen3.8-Flash-Next / qwen4_exp) FP32 variants.
  static void addHcWorkspaceEntry(metal::CommandGraph &graph, const LoopedWorkspaceEntryWeights &weights,
                                  const LoopedWorkspacePassGates &gates, metal::MetalBuffer anchor,
                                  metal::MetalBuffer sPrev, metal::MetalBuffer sHatScratch,
                                  metal::MetalBuffer concatScratch, metal::MetalBuffer lowRankScratch,
                                  metal::MetalBuffer deltaScratch, metal::MetalBuffer output, uint32_t rows,
                                  uint32_t hcCount, uint32_t hidden);

  static void addHcCrossPassMixer(metal::CommandGraph &graph, const LoopedCrossPassMixerWeights &weights,
                                  const LoopedCrossPassGates &gates, metal::MetalBuffer x, metal::MetalBuffer mPrev,
                                  metal::MetalBuffer normScratch, metal::MetalBuffer lowRankScratch,
                                  metal::MetalBuffer deltaScratch, metal::MetalBuffer output, uint32_t rows,
                                  uint32_t hcCount, uint32_t hidden);

  static void addHcLoopCdHidden(metal::CommandGraph &graph, metal::MetalBuffer mFinal, metal::MetalBuffer mRef,
                                metal::MetalBuffer output, uint32_t rows, uint32_t streamWidth, float omega,
                                bool rmsMatch);

  // Fused LoRA B addition into an FP32 destination (e.g. MoE router scores).
  static void addLoraSliceF32(metal::CommandGraph &graph, const LoopedLoraPair &lora, metal::MetalBuffer input,
                              metal::MetalBuffer lowRankScratch, metal::MetalBuffer dst, uint32_t rows,
                              uint32_t dstStride, uint32_t dstOffset);

  // Extracts routingWeights[row, sharedSlot] into sharedGateOut[row] and zeroes it in routingWeights.
  static void addExtractSharedGate(metal::CommandGraph &graph, metal::MetalBuffer routingWeights,
                                   metal::MetalBuffer sharedGateOut, uint32_t rows, uint32_t routesPerRow,
                                   uint32_t sharedSlot);

  // dst[row, col] += scale[row] * src[row, col] (BF16).
  static void addScaledBf16(metal::CommandGraph &graph, metal::MetalBuffer src, metal::MetalBuffer scale,
                            metal::MetalBuffer dst, uint32_t rows, uint32_t width);
};

} // namespace splash::ops

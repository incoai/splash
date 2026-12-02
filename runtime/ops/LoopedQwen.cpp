#include "ops/LoopedQwen.hpp"

#include "metal/abi/LoopedQwen.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = metal::CommandGraph::kDefaultThreads;
constexpr uint32_t kReduceThreads = 256;

} // namespace

void LoopedQwenOps::addWorkspaceEntry(metal::CommandGraph &graph, const LoopedWorkspaceEntryWeights &weights,
                                      const LoopedWorkspacePassGates &gates, metal::MetalBuffer anchor,
                                      metal::MetalBuffer sPrev, metal::MetalBuffer sHatScratch,
                                      metal::MetalBuffer concatScratch, metal::MetalBuffer lowRankScratch,
                                      metal::MetalBuffer deltaScratch, metal::MetalBuffer output, uint32_t rows,
                                      uint32_t hidden) {
  if (!rows || !hidden || !weights.rank) throw std::invalid_argument("invalid LoopedWorkspaceEntry dimensions");
  const uint64_t rowBf16 = uint64_t{rows} * hidden * 2;
  requireBytes(anchor, rowBf16, "looped workspace anchor");
  requireBytes(sPrev, rowBf16, "looped workspace sPrev");
  requireBytes(sHatScratch, rowBf16, "looped workspace sHat");
  requireBytes(concatScratch, rowBf16 * 2, "looped workspace concat");
  requireBytes(lowRankScratch, uint64_t{rows} * weights.rank * 2, "looped workspace lowRank");
  requireBytes(deltaScratch, rowBf16, "looped workspace delta");
  requireBytes(output, rowBf16, "looped workspace output");

  const LoopedWorkspacePrepParams prep{rows, hidden, 1e-5F, 1e-6F};
  graph.add("looped_rms_norm_concat_bf16",
            {anchor, std::move(sPrev), weights.normS, weights.normA, sHatScratch, concatScratch}, prep, {rows, 1, 1},
            {kReduceThreads, 1, 1});

  addGgufFloat(graph, concatScratch, weights.entryA, lowRankScratch, rows, weights.rank, 0, FloatOutput::BFloat16,
               FloatTile::Simdgroup);
  addGgufFloat(graph, lowRankScratch, weights.entryB, deltaScratch, rows, hidden, 0, FloatOutput::BFloat16,
               FloatTile::Simdgroup);

  const LoopedCombineParams combine{rows, hidden, 0, 0};
  const uint64_t total = uint64_t{rows} * hidden;
  graph.add("looped_workspace_entry_combine_bf16",
            {std::move(anchor), std::move(sHatScratch), std::move(deltaScratch), gates.gsEff, gates.gmEff,
             std::move(output)},
            combine, {(total + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void LoopedQwenOps::addCrossPassMixer(metal::CommandGraph &graph, const LoopedCrossPassMixerWeights &weights,
                                      const LoopedCrossPassGates &gates, metal::MetalBuffer x,
                                      metal::MetalBuffer mPrev, metal::MetalBuffer normScratch,
                                      metal::MetalBuffer lowRankScratch, metal::MetalBuffer deltaScratch,
                                      metal::MetalBuffer output, uint32_t rows, uint32_t hidden) {
  if (!rows || !hidden || !weights.rank) throw std::invalid_argument("invalid LoopedCrossPassMixer dimensions");
  const uint64_t rowBf16 = uint64_t{rows} * hidden * 2;
  requireBytes(x, rowBf16, "looped mixer x");
  requireBytes(mPrev, rowBf16, "looped mixer mPrev");
  requireBytes(normScratch, rowBf16, "looped mixer norm");
  requireBytes(lowRankScratch, uint64_t{rows} * weights.rank * 2, "looped mixer lowRank");
  requireBytes(deltaScratch, rowBf16, "looped mixer delta");
  requireBytes(output, rowBf16, "looped mixer output");

  Normalization::addRms(graph, std::move(mPrev), weights.norm, normScratch, hidden, rows);
  addGgufFloat(graph, normScratch, weights.mixA, lowRankScratch, rows, weights.rank, 0, FloatOutput::BFloat16,
               FloatTile::Simdgroup);
  addGgufFloat(graph, lowRankScratch, weights.mixB, deltaScratch, rows, hidden, 0, FloatOutput::BFloat16,
               FloatTile::Simdgroup);

  const LoopedCombineParams combine{rows, hidden, 0, 0};
  const uint64_t total = uint64_t{rows} * hidden;
  graph.add("looped_cross_pass_combine_bf16",
            {std::move(x), std::move(deltaScratch), gates.onePlusDk, gates.gEff, std::move(output)}, combine,
            {(total + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void LoopedQwenOps::addLoraSlice(metal::CommandGraph &graph, const LoopedLoraPair &lora, metal::MetalBuffer input,
                                 metal::MetalBuffer lowRankScratch, metal::MetalBuffer /*deltaScratch*/,
                                 metal::MetalBuffer dst, uint32_t rows, uint32_t dstStride, uint32_t dstOffset) {
  if (!lora.active()) return;
  const uint32_t outWidth = lora.bEff.outputSize;
  if (!rows || !outWidth || dstOffset + outWidth > dstStride)
    throw std::invalid_argument("invalid LoopedLoraSlice bounds");
  requireBytes(lowRankScratch, uint64_t{rows} * lora.rank * 2, "looped lora lowRank");
  requireBytes(dst, uint64_t{rows} * dstStride * 2, "looped lora dst");

  addGgufFloat(graph, std::move(input), lora.a, lowRankScratch, rows, lora.rank, 0, FloatOutput::BFloat16,
               FloatTile::Simdgroup);

  const LoopedLoraBAddParams params{rows, outWidth, lora.rank, dstStride, dstOffset, 0, 0, 0};
  const uint64_t total = uint64_t{rows} * outWidth;
  graph.add("looped_lora_b_add_bf16", {std::move(lowRankScratch), lora.bEff.plane0, std::move(dst)}, params,
            {(total + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void LoopedQwenOps::addSwiGlu(metal::CommandGraph &graph, metal::MetalBuffer gate, metal::MetalBuffer up,
                              metal::MetalBuffer output, uint32_t rows, uint32_t width) {
  const uint64_t total = uint64_t{rows} * width;
  if (!total || total > UINT32_MAX) throw std::invalid_argument("invalid LoopedSwiGlu size");
  requireBytes(gate, total * 2, "looped swiglu gate");
  requireBytes(up, total * 2, "looped swiglu up");
  requireBytes(output, total * 2, "looped swiglu output");
  const LoopedSwiGluParams params{static_cast<uint32_t>(total), 0, 0, 0};
  graph.add("looped_swiglu_bf16", {std::move(gate), std::move(up), std::move(output)}, params,
            {(total + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void LoopedQwenOps::addLoopCdHidden(metal::CommandGraph &graph, metal::MetalBuffer mFinal, metal::MetalBuffer mRef,
                                    metal::MetalBuffer output, uint32_t rows, uint32_t hidden, float omega,
                                    bool rmsMatch) {
  if (!rows || !hidden) throw std::invalid_argument("invalid LoopCD-Hidden size");
  const uint64_t rowBf16 = uint64_t{rows} * hidden * 2;
  requireBytes(mFinal, rowBf16, "looped cd mFinal");
  requireBytes(mRef, rowBf16, "looped cd mRef");
  requireBytes(output, rowBf16, "looped cd output");
  const LoopedCdParams params{rows, hidden, omega, rmsMatch ? 1u : 0u};
  graph.add("looped_cd_hidden_bf16", {std::move(mFinal), std::move(mRef), std::move(output)}, params, {rows, 1, 1},
            {kReduceThreads, 1, 1});
}

void LoopedQwenOps::addHcWorkspaceEntry(metal::CommandGraph &graph, const LoopedWorkspaceEntryWeights &weights,
                                        const LoopedWorkspacePassGates &gates, metal::MetalBuffer anchor,
                                        metal::MetalBuffer sPrev, metal::MetalBuffer sHatScratch,
                                        metal::MetalBuffer concatScratch, metal::MetalBuffer lowRankScratch,
                                        metal::MetalBuffer deltaScratch, metal::MetalBuffer output, uint32_t rows,
                                        uint32_t hcCount, uint32_t hidden) {
  if (!rows || !hcCount || !hidden || !weights.rank)
    throw std::invalid_argument("invalid LoopedHcWorkspaceEntry dimensions");
  const uint32_t streamWidth = hcCount * hidden;
  const uint64_t rowF32 = uint64_t{rows} * streamWidth * sizeof(float);
  const uint64_t rowBf16 = uint64_t{rows} * streamWidth * 2;
  requireBytes(anchor, rowF32, "looped hc workspace anchor");
  requireBytes(sPrev, rowF32, "looped hc workspace sPrev");
  requireBytes(sHatScratch, rowF32, "looped hc workspace sHat");
  requireBytes(concatScratch, rowBf16 * 2, "looped hc workspace concat");
  requireBytes(lowRankScratch, uint64_t{rows} * weights.rank * 2, "looped hc workspace lowRank");
  requireBytes(deltaScratch, rowF32, "looped hc workspace delta");
  requireBytes(output, rowF32, "looped hc workspace output");

  const LoopedHcNormParams prep{rows, hcCount, hidden, 1e-6F};
  graph.add("looped_hc_rms_norm_concat_f32",
            {anchor, std::move(sPrev), weights.normS, weights.normA, sHatScratch, concatScratch}, prep,
            {rows * hcCount, 1, 1}, {kReduceThreads, 1, 1});

  addGgufFloat(graph, concatScratch, weights.entryA, lowRankScratch, rows, weights.rank, 0, FloatOutput::BFloat16,
               FloatTile::Simdgroup);
  addGgufFloat(graph, lowRankScratch, weights.entryB, deltaScratch, rows, streamWidth, 0, FloatOutput::Float32,
               FloatTile::Simdgroup);

  const LoopedCombineParams combine{rows, streamWidth, 0, 0};
  const uint64_t total = uint64_t{rows} * streamWidth;
  graph.add("looped_hc_workspace_entry_combine_f32",
            {std::move(anchor), std::move(sHatScratch), std::move(deltaScratch), gates.gsEff, gates.gmEff,
             std::move(output)},
            combine, {(total + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void LoopedQwenOps::addHcCrossPassMixer(metal::CommandGraph &graph, const LoopedCrossPassMixerWeights &weights,
                                        const LoopedCrossPassGates &gates, metal::MetalBuffer x,
                                        metal::MetalBuffer mPrev, metal::MetalBuffer normScratch,
                                        metal::MetalBuffer lowRankScratch, metal::MetalBuffer deltaScratch,
                                        metal::MetalBuffer output, uint32_t rows, uint32_t hcCount, uint32_t hidden) {
  if (!rows || !hcCount || !hidden || !weights.rank)
    throw std::invalid_argument("invalid LoopedHcCrossPassMixer dimensions");
  const uint32_t streamWidth = hcCount * hidden;
  const uint64_t rowF32 = uint64_t{rows} * streamWidth * sizeof(float);
  const uint64_t rowBf16 = uint64_t{rows} * streamWidth * 2;
  requireBytes(x, rowF32, "looped hc mixer x");
  requireBytes(mPrev, rowF32, "looped hc mixer mPrev");
  requireBytes(normScratch, rowBf16, "looped hc mixer norm");
  requireBytes(lowRankScratch, uint64_t{rows} * weights.rank * 2, "looped hc mixer lowRank");
  requireBytes(deltaScratch, rowF32, "looped hc mixer delta");
  requireBytes(output, rowF32, "looped hc mixer output");

  const LoopedHcNormParams normParams{rows, hcCount, hidden, 1e-6F};
  graph.add("looped_hc_rms_norm_f32_to_bf16", {std::move(mPrev), weights.norm.buffer, normScratch}, normParams,
            {rows * hcCount, 1, 1}, {kReduceThreads, 1, 1});

  addGgufFloat(graph, normScratch, weights.mixA, lowRankScratch, rows, weights.rank, 0, FloatOutput::BFloat16,
               FloatTile::Simdgroup);
  addGgufFloat(graph, lowRankScratch, weights.mixB, deltaScratch, rows, streamWidth, 0, FloatOutput::Float32,
               FloatTile::Simdgroup);

  const LoopedCombineParams combine{rows, streamWidth, 0, 0};
  const uint64_t total = uint64_t{rows} * streamWidth;
  graph.add("looped_hc_cross_pass_combine_f32",
            {std::move(x), std::move(deltaScratch), gates.onePlusDk, gates.gEff, std::move(output)}, combine,
            {(total + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void LoopedQwenOps::addHcLoopCdHidden(metal::CommandGraph &graph, metal::MetalBuffer mFinal, metal::MetalBuffer mRef,
                                      metal::MetalBuffer output, uint32_t rows, uint32_t streamWidth, float omega,
                                      bool rmsMatch) {
  if (!rows || !streamWidth) throw std::invalid_argument("invalid HC LoopCD-Hidden size");
  const uint64_t rowF32 = uint64_t{rows} * streamWidth * sizeof(float);
  requireBytes(mFinal, rowF32, "looped hc cd mFinal");
  requireBytes(mRef, rowF32, "looped hc cd mRef");
  requireBytes(output, rowF32, "looped hc cd output");
  const LoopedCdParams params{rows, streamWidth, omega, rmsMatch ? 1u : 0u};
  graph.add("looped_hc_cd_hidden_f32", {std::move(mFinal), std::move(mRef), std::move(output)}, params, {rows, 1, 1},
            {kReduceThreads, 1, 1});
}

void LoopedQwenOps::addLoraSliceF32(metal::CommandGraph &graph, const LoopedLoraPair &lora, metal::MetalBuffer input,
                                    metal::MetalBuffer lowRankScratch, metal::MetalBuffer dst, uint32_t rows,
                                    uint32_t dstStride, uint32_t dstOffset) {
  if (!lora.active()) return;
  const uint32_t outWidth = lora.bEff.outputSize;
  if (!rows || !outWidth || dstOffset + outWidth > dstStride)
    throw std::invalid_argument("invalid LoopedLoraSliceF32 bounds");
  requireBytes(lowRankScratch, uint64_t{rows} * lora.rank * 2, "looped lora f32 lowRank");
  requireBytes(dst, uint64_t{rows} * dstStride * sizeof(float), "looped lora f32 dst");

  addGgufFloat(graph, std::move(input), lora.a, lowRankScratch, rows, lora.rank, 0, FloatOutput::BFloat16,
               FloatTile::Simdgroup);

  const LoopedLoraBAddParams params{rows, outWidth, lora.rank, dstStride, dstOffset, 0, 0, 0};
  const uint64_t total = uint64_t{rows} * outWidth;
  graph.add("looped_lora_b_add_f32", {std::move(lowRankScratch), lora.bEff.plane0, std::move(dst)}, params,
            {(total + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void LoopedQwenOps::addExtractSharedGate(metal::CommandGraph &graph, metal::MetalBuffer routingWeights,
                                         metal::MetalBuffer sharedGateOut, uint32_t rows, uint32_t routesPerRow,
                                         uint32_t sharedSlot) {
  if (!rows || sharedSlot >= routesPerRow) throw std::invalid_argument("invalid LoopedExtractSharedGate bounds");
  requireBytes(routingWeights, uint64_t{rows} * routesPerRow * sizeof(float), "looped routing weights");
  requireBytes(sharedGateOut, uint64_t{rows} * sizeof(float), "looped shared gate out");
  const LoopedExtractGateParams params{rows, routesPerRow, sharedSlot, 0};
  graph.add("looped_moe_extract_shared_gate_f32", {std::move(routingWeights), std::move(sharedGateOut)}, params,
            {(rows + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void LoopedQwenOps::addScaledBf16(metal::CommandGraph &graph, metal::MetalBuffer src, metal::MetalBuffer scale,
                                  metal::MetalBuffer dst, uint32_t rows, uint32_t width) {
  const uint64_t total = uint64_t{rows} * width;
  if (!total) throw std::invalid_argument("invalid LoopedScaledAdd size");
  requireBytes(src, total * 2, "looped scaled add src");
  requireBytes(scale, uint64_t{rows} * sizeof(float), "looped scaled add scale");
  requireBytes(dst, total * 2, "looped scaled add dst");
  const LoopedScaledAddParams params{rows, width, 0, 0};
  graph.add("looped_scaled_add_bf16", {std::move(src), std::move(scale), std::move(dst)}, params,
            {(total + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops

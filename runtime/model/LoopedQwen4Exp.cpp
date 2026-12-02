#include "model/LoopedQwen4Exp.hpp"

#include "metal/abi/Gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

metal::MetalBuffer uploadF32(metal::MetalBackend &backend, std::span<const float> data, const char *label) {
  const uint64_t bytes = data.size() * sizeof(float);
  metal::MetalBuffer buf = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  std::memcpy(buf.contents(), data.data(), bytes);
  return buf;
}

ops::QuantizedSegment uploadBf16Rows(metal::MetalBackend &backend, std::span<const float> data, uint32_t rows,
                                     uint32_t cols, const char *label) {
  if (data.size() != uint64_t{rows} * cols)
    throw std::invalid_argument(std::string(label) + ": element count mismatch");
  const uint64_t bytes = data.size() * sizeof(uint16_t);
  metal::MetalBuffer buf = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  auto *dst = static_cast<uint16_t *>(buf.contents());
  for (size_t i = 0; i < data.size(); ++i) dst[i] = looped_ref::floatToBf16(data[i]);
  return ops::QuantizedSegment::rows(GGUF_FMT_BF16, rows, cols, std::move(buf));
}

uint32_t clampSlot(uint32_t idx, uint32_t rows) noexcept {
  return rows == 0 ? 0 : std::min(idx, rows - 1);
}

ops::LoopedLoraPair loadLoraPair(metal::MetalBackend &backend, const SingleSafetensorsFile &file,
                                 const std::string &prefix, float alpha, std::optional<uint32_t> pIdx,
                                 std::optional<uint32_t> remIdx, uint32_t &maxRank,
                                 bool reorderGdnTiledInputs = false) {
  const std::string keyA = prefix + ".lora_a";
  if (!file.has(keyA)) return {};
  const std::string keyB = prefix + ".lora_b";
  const SafetensorsEntry &entA = file.require(keyA);
  const SafetensorsEntry &entB = file.require(keyB);
  if (entA.shape.size() != 2 || entB.shape.size() != 2 || entA.shape[0] != entB.shape[1])
    throw std::invalid_argument("invalid LoRA shapes for " + prefix);

  const uint32_t rank = static_cast<uint32_t>(entA.shape[0]);
  const uint32_t inDims = static_cast<uint32_t>(entA.shape[1]);
  const uint32_t outDims = static_cast<uint32_t>(entB.shape[0]);
  maxRank = std::max(maxRank, rank);

  std::vector<float> aData = file.readFloat32(keyA);
  if (reorderGdnTiledInputs) {
    constexpr uint32_t kKeyHeads = Qwen4ExpLayout{}.gdnKeyHeads;
    constexpr uint32_t kValHeads = Qwen4ExpLayout{}.gdnValueHeads;
    constexpr uint32_t kHeadDim = Qwen4ExpLayout{}.gdnHeadDimension;
    constexpr uint32_t kHeadsPerKey = kValHeads / kKeyHeads;
    if (inDims == kValHeads * kHeadDim) {
      std::vector<float> tiled(aData.size());
      for (uint32_t r = 0; r < rank; ++r) {
        const uint64_t rowBase = uint64_t{r} * inDims;
        for (uint32_t h = 0; h < kValHeads; ++h) {
          const uint32_t dstHead = (h % kHeadsPerKey) * kKeyHeads + (h / kHeadsPerKey);
          std::memcpy(tiled.data() + rowBase + uint64_t{dstHead} * kHeadDim,
                      aData.data() + rowBase + uint64_t{h} * kHeadDim, kHeadDim * sizeof(float));
        }
      }
      aData = std::move(tiled);
    }
  }
  std::vector<float> bData = file.readFloat32(keyB);

  const float scale = (alpha > 0.0F && rank > 0) ? (alpha / static_cast<float>(rank)) : 1.0F;
  std::vector<float> rankScale(rank, scale);

  if (pIdx && remIdx) {
    const std::string keyP = prefix + ".pass_delta";
    const std::string keyR = prefix + ".rem_delta";
    if (file.has(keyP) && file.has(keyR)) {
      const SafetensorsEntry &entP = file.require(keyP);
      const SafetensorsEntry &entR = file.require(keyR);
      if (entP.shape.size() == 2 && entR.shape.size() == 2 && entP.shape[1] == rank && entR.shape[1] == rank) {
        const std::vector<float> pd = file.readFloat32(keyP);
        const std::vector<float> rd = file.readFloat32(keyR);
        const uint32_t pi = clampSlot(*pIdx, static_cast<uint32_t>(entP.shape[0]));
        const uint32_t ri = clampSlot(*remIdx, static_cast<uint32_t>(entR.shape[0]));
        for (uint32_t r = 0; r < rank; ++r) {
          rankScale[r] *= (1.0F + pd[uint64_t{pi} * rank + r] + rd[uint64_t{ri} * rank + r]);
        }
      }
    }
  }

  for (uint32_t o = 0; o < outDims; ++o) {
    float *row = bData.data() + uint64_t{o} * rank;
    for (uint32_t r = 0; r < rank; ++r) row[r] *= rankScale[r];
  }

  ops::LoopedLoraPair pair;
  pair.a = uploadBf16Rows(backend, aData, rank, inDims, "loop4-lora-a");
  pair.bEff = uploadBf16Rows(backend, bData, outDims, rank, "loop4-lora-b");
  pair.rank = rank;
  return pair;
}

LoopedQwen4ExpLayerLora loadLayerLora(metal::MetalBackend &backend, const SingleSafetensorsFile &file,
                                      const std::string &basePrefix, float alpha, std::optional<uint32_t> pIdx,
                                      std::optional<uint32_t> remIdx, uint32_t &maxRank,
                                      bool reorderGdnTiledInputs) {
  LoopedQwen4ExpLayerLora out;
  out.gdnQkv = loadLoraPair(backend, file, basePrefix + "linear_attn.in_proj_qkv", alpha, pIdx, remIdx, maxRank);
  out.gdnZ = loadLoraPair(backend, file, basePrefix + "linear_attn.in_proj_z", alpha, pIdx, remIdx, maxRank);
  out.gdnB = loadLoraPair(backend, file, basePrefix + "linear_attn.in_proj_b", alpha, pIdx, remIdx, maxRank);
  out.gdnA = loadLoraPair(backend, file, basePrefix + "linear_attn.in_proj_a", alpha, pIdx, remIdx, maxRank);
  out.gdnOut = loadLoraPair(backend, file, basePrefix + "linear_attn.out_proj", alpha, pIdx, remIdx, maxRank,
                            reorderGdnTiledInputs);

  out.attnQ = loadLoraPair(backend, file, basePrefix + "self_attn.q_proj", alpha, pIdx, remIdx, maxRank);
  out.attnK = loadLoraPair(backend, file, basePrefix + "self_attn.k_proj", alpha, pIdx, remIdx, maxRank);
  out.attnV = loadLoraPair(backend, file, basePrefix + "self_attn.v_proj", alpha, pIdx, remIdx, maxRank);
  out.attnO = loadLoraPair(backend, file, basePrefix + "self_attn.o_proj", alpha, pIdx, remIdx, maxRank);

  out.moeGate = loadLoraPair(backend, file, basePrefix + "mlp.gate", alpha, pIdx, remIdx, maxRank);
  out.shGate = loadLoraPair(backend, file, basePrefix + "mlp.shared_expert.gate_proj", alpha, pIdx, remIdx, maxRank);
  out.shUp = loadLoraPair(backend, file, basePrefix + "mlp.shared_expert.up_proj", alpha, pIdx, remIdx, maxRank);
  out.shDown = loadLoraPair(backend, file, basePrefix + "mlp.shared_expert.down_proj", alpha, pIdx, remIdx, maxRank);
  return out;
}

} // namespace

LoopedQwen4ExpAdapterWeights loadLoopedQwen4ExpAdapter(metal::MetalBackend &backend, const std::filesystem::path &path,
                                                       const LoopedQwen4ExpConfig &config, uint32_t hiddenSize,
                                                       uint32_t hcCount, ops::GdnHeadOrder gdnOutputHeadOrder) {
  const LoopedQwen4ExpSchedule schedule(config);
  if (!schedule.valid()) throw std::invalid_argument("invalid LoopedQwen4ExpConfig");

  const SingleSafetensorsFile file(path);
  const uint32_t streamWidth = hcCount * hiddenSize;

  LoopedQwen4ExpAdapterWeights out;
  out.config = config;
  out.hiddenSize = hiddenSize;
  out.hcCount = hcCount;
  out.streamWidth = streamWidth;

  // 1. HCWorkspaceEntry shared weights.
  {
    const std::vector<float> normS = file.readFloat32("workspace_entry.norm_s.weight");
    const std::vector<float> normA = file.readFloat32("workspace_entry.norm_a.weight");
    if (normS.size() != streamWidth || normA.size() != streamWidth)
      throw std::invalid_argument("workspace_entry norm width mismatch (expected " + std::to_string(streamWidth) + ")");
    const SafetensorsEntry &entA = file.require("workspace_entry.entry_a");
    const SafetensorsEntry &entB = file.require("workspace_entry.entry_b");
    if (entA.shape.size() != 2 || entB.shape.size() != 2 || entA.shape[1] != uint64_t{streamWidth} * 2 ||
        entB.shape[0] != streamWidth || entA.shape[0] != entB.shape[1])
      throw std::invalid_argument("workspace_entry projection shape mismatch");

    const uint32_t rank = static_cast<uint32_t>(entA.shape[0]);
    out.maxMixerRank = std::max(out.maxMixerRank, rank);
    out.workspaceEntry.normS = uploadF32(backend, normS, "loop4-ws-norm-s");
    out.workspaceEntry.normA = uploadF32(backend, normA, "loop4-ws-norm-a");
    out.workspaceEntry.entryA =
        uploadBf16Rows(backend, file.readFloat32("workspace_entry.entry_a"), rank, streamWidth * 2, "loop4-ws-entry-a");
    out.workspaceEntry.entryB =
        uploadBf16Rows(backend, file.readFloat32("workspace_entry.entry_b"), streamWidth, rank, "loop4-ws-entry-b");
    out.workspaceEntry.rank = rank;
  }

  // 2. Per-core-step HCCrossPassMixer shared weights.
  const uint32_t coreCount = schedule.coreLayers();
  out.mixers.resize(coreCount);
  for (uint32_t i = 0; i < coreCount; ++i) {
    const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
    const std::vector<float> normW = file.readFloat32(pfx + "norm.weight");
    if (normW.size() != streamWidth) throw std::invalid_argument(pfx + "norm.weight width mismatch");
    const SafetensorsEntry &entA = file.require(pfx + "mix_a");
    const SafetensorsEntry &entB = file.require(pfx + "mix_b");
    if (entA.shape.size() != 2 || entB.shape.size() != 2 || entA.shape[1] != streamWidth ||
        entB.shape[0] != streamWidth || entA.shape[0] != entB.shape[1])
      throw std::invalid_argument(pfx + "mix projection shape mismatch");
    const uint32_t rank = static_cast<uint32_t>(entA.shape[0]);
    out.maxMixerRank = std::max(out.maxMixerRank, rank);
    out.mixers[i].norm = {uploadF32(backend, normW, "loop4-mix-norm"), true};
    out.mixers[i].mixA = uploadBf16Rows(backend, file.readFloat32(pfx + "mix_a"), rank, streamWidth, "loop4-mix-a");
    out.mixers[i].mixB = uploadBf16Rows(backend, file.readFloat32(pfx + "mix_b"), streamWidth, rank, "loop4-mix-b");
    out.mixers[i].rank = rank;
  }

  // 3. Per-pass pre-folded gates and LoRAs for pass p = 1 .. T - 1.
  const uint32_t extraPasses = schedule.extraPasses();
  out.passes.resize(extraPasses);

  const std::vector<float> gsBase = file.readFloat32("workspace_entry.g_state_base");
  const std::vector<float> gsPass = file.readFloat32("workspace_entry.g_state_pass");
  const std::vector<float> gsRem = file.readFloat32("workspace_entry.g_state_rem");
  const std::vector<float> gmBase = file.readFloat32("workspace_entry.g_mix_base");
  const std::vector<float> gmPass = file.readFloat32("workspace_entry.g_mix_pass");
  const std::vector<float> gmRem = file.readFloat32("workspace_entry.g_mix_rem");
  const uint32_t wsPassRows = static_cast<uint32_t>(file.require("workspace_entry.g_state_pass").shape[0]);
  const uint32_t wsRemRows = static_cast<uint32_t>(file.require("workspace_entry.g_state_rem").shape[0]);

  const bool reorderGdnTiled = gdnOutputHeadOrder == ops::GdnHeadOrder::Tiled;

  for (uint32_t p = 1; p < config.numPasses; ++p) {
    const uint32_t pIdx = p - 1;
    const uint32_t remIdx = config.numPasses - 1 - p;
    LoopedQwen4ExpPassWeights &pw = out.passes[pIdx];

    const uint32_t piWs = clampSlot(pIdx, wsPassRows);
    const uint32_t riWs = clampSlot(remIdx, wsRemRows);
    std::vector<float> gsEff(streamWidth);
    std::vector<float> gmEff(streamWidth);
    for (uint32_t h = 0; h < streamWidth; ++h) {
      gsEff[h] = std::tanh(gsBase[h] + gsPass[uint64_t{piWs} * streamWidth + h] +
                           gsRem[uint64_t{riWs} * streamWidth + h]);
      gmEff[h] = gmBase[h] + gmPass[uint64_t{piWs} * streamWidth + h] + gmRem[uint64_t{riWs} * streamWidth + h];
    }
    pw.workspaceGates.gsEff = uploadF32(backend, gsEff, "loop4-ws-gs-eff");
    pw.workspaceGates.gmEff = uploadF32(backend, gmEff, "loop4-ws-gm-eff");

    pw.mixerGates.resize(coreCount);
    pw.coreLoras.resize(coreCount);
    for (uint32_t i = 0; i < coreCount; ++i) {
      const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
      const std::vector<float> dkBase = file.readFloat32(pfx + "delta_kappa");
      const std::vector<float> dkPass = file.readFloat32(pfx + "dkappa_pass");
      const std::vector<float> dkRem = file.readFloat32(pfx + "dkappa_rem");
      const std::vector<float> gBase = file.readFloat32(pfx + "gamma");
      const std::vector<float> gPass = file.readFloat32(pfx + "gamma_pass");
      const std::vector<float> gRem = file.readFloat32(pfx + "gamma_rem");
      const uint32_t mPassRows = static_cast<uint32_t>(file.require(pfx + "gamma_pass").shape[0]);
      const uint32_t mRemRows = static_cast<uint32_t>(file.require(pfx + "gamma_rem").shape[0]);
      const uint32_t piM = clampSlot(pIdx, mPassRows);
      const uint32_t riM = clampSlot(remIdx, mRemRows);
      std::vector<float> onePlusDk(streamWidth);
      std::vector<float> gEff(streamWidth);
      for (uint32_t h = 0; h < streamWidth; ++h) {
        onePlusDk[h] = 1.0F + dkBase[h] + dkPass[uint64_t{piM} * streamWidth + h] +
                       dkRem[uint64_t{riM} * streamWidth + h];
        gEff[h] = gBase[h] + gPass[uint64_t{piM} * streamWidth + h] + gRem[uint64_t{riM} * streamWidth + h];
      }
      pw.mixerGates[i].onePlusDk = uploadF32(backend, onePlusDk, "loop4-mix-1pdk");
      pw.mixerGates[i].gEff = uploadF32(backend, gEff, "loop4-mix-geff");

      const std::string layerPfx = "core_steps." + std::to_string(i) + ".layer.";
      pw.coreLoras[i] = loadLayerLora(backend, file, layerPfx, config.loraAlpha, pIdx, remIdx, out.maxLoraRank,
                                      reorderGdnTiled);
    }
  }

  // 4. Coda LoRAs (layers [coreEnd, coreEnd + codaLoraLayers)).
  out.codaLoras.resize(config.codaLoraLayers);
  for (uint32_t i = 0; i < config.codaLoraLayers; ++i) {
    const std::string pfx = "coda." + std::to_string(i) + ".";
    out.codaLoras[i] = loadLayerLora(backend, file, pfx, config.loraAlpha, std::nullopt, std::nullopt,
                                     out.maxLoraRank, reorderGdnTiled);
  }

  return out;
}

} // namespace splash::model

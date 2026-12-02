#pragma once

#include "model/LoopedQwen3_8.hpp"
#include "model/Qwen4Exp.hpp"
#include "ops/LoopedQwen.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::model {

// Configuration for Looped-Qwen3.8-Flash-Next (alesha-pro/Looped-Qwen3.8-Flash-Next).
// Frozen Qwen3.8-Flash-Next (48 physical layers, 4-stream HC MoE + PLE) is split into:
//   - prelude: layers [0, coreStart)            (run once, frozen; includes PLE at layer 1)
//   - core:    layers [coreStart, coreEnd)      (run numPasses times)
//   - coda:    layers [coreEnd, weightLayers)   (run once; first codaLoraLayers get LoRA)
struct LoopedQwen4ExpConfig final {
  uint32_t numPasses = 2;
  uint32_t coreStart = 16;
  uint32_t coreEnd = 32;
  uint32_t codaLoraLayers = 8;
  float loraAlpha = 32.0F;
  float loopCdOmega = 0.0F;
  // 1-indexed reference pass (1 = s_0, numPasses - 1 = s_{T-2} i.e. "prev").
  // Zero selects "prev" (numPasses - 1) automatically when numPasses >= 2.
  uint32_t loopCdRefPass = 0;
  bool loopCdRmsMatch = true;

  [[nodiscard]] constexpr uint32_t resolvedRefPass() const noexcept {
    if (numPasses < 2) return 0;
    const uint32_t ref = loopCdRefPass ? loopCdRefPass : (numPasses - 1);
    return std::clamp(ref, 1u, numPasses - 1);
  }

  bool operator==(const LoopedQwen4ExpConfig &) const = default;
};

struct LoopedQwen4ExpSchedule final {
  static constexpr uint32_t kWeightLayers = Qwen4ExpLayout{}.layers;                  // 48
  static constexpr uint32_t kFullAttentionPeriod = Qwen4ExpLayout{}.fullAttentionPeriod; // 4

  LoopedQwen4ExpConfig config{};

  constexpr explicit LoopedQwen4ExpSchedule(const LoopedQwen4ExpConfig &cfg = {}) noexcept : config(cfg) {}

  [[nodiscard]] constexpr bool valid() const noexcept {
    return config.numPasses >= 1 && config.numPasses <= 8 &&
           config.coreStart > Qwen4ExpLayout{}.pleLayer && config.coreStart < config.coreEnd &&
           config.coreEnd < kWeightLayers &&
           (config.coreStart % kFullAttentionPeriod) == 0 &&
           (config.coreEnd % kFullAttentionPeriod) == 0;
  }

  [[nodiscard]] constexpr uint32_t coreLayers() const noexcept {
    return config.coreEnd - config.coreStart;
  }

  [[nodiscard]] constexpr uint32_t extraPasses() const noexcept {
    return config.numPasses > 1 ? config.numPasses - 1 : 0;
  }

  // Total logical application layers (48 for T=1, 64 for T=2, 80 for T=3).
  [[nodiscard]] constexpr uint32_t applications() const noexcept {
    return kWeightLayers + extraPasses() * coreLayers();
  }

  [[nodiscard]] constexpr uint32_t coreAppBegin() const noexcept { return config.coreStart; }
  [[nodiscard]] constexpr uint32_t coreAppEnd() const noexcept {
    return config.coreStart + config.numPasses * coreLayers();
  }

  [[nodiscard]] constexpr uint32_t weightLayer(uint32_t app) const noexcept {
    if (app < config.coreStart) return app;
    const uint32_t coreSpan = config.numPasses * coreLayers();
    if (app < config.coreStart + coreSpan) {
      return config.coreStart + (app - config.coreStart) % coreLayers();
    }
    return config.coreEnd + (app - config.coreStart - coreSpan);
  }

  [[nodiscard]] constexpr bool isPrelude(uint32_t app) const noexcept { return app < config.coreStart; }
  [[nodiscard]] constexpr bool isCore(uint32_t app) const noexcept {
    return app >= coreAppBegin() && app < coreAppEnd();
  }
  [[nodiscard]] constexpr bool isCoda(uint32_t app) const noexcept { return app >= coreAppEnd(); }

  // 0-indexed pass within core (0 .. T-1); 0 outside core.
  [[nodiscard]] constexpr uint32_t pass(uint32_t app) const noexcept {
    if (!isCore(app)) return 0;
    return (app - config.coreStart) / coreLayers();
  }

  // 0-indexed offset within core [0, coreLayers()); undefined outside core.
  [[nodiscard]] constexpr uint32_t coreIndex(uint32_t app) const noexcept {
    return (app - config.coreStart) % coreLayers();
  }

  [[nodiscard]] constexpr bool savesAnchor(uint32_t app) const noexcept {
    return config.numPasses > 1 && app + 1 == config.coreStart;
  }

  [[nodiscard]] constexpr bool runsWorkspaceEntry(uint32_t app) const noexcept {
    return isCore(app) && pass(app) > 0 && coreIndex(app) == 0;
  }

  [[nodiscard]] constexpr bool usesCoreAdapter(uint32_t app) const noexcept {
    return isCore(app) && pass(app) > 0;
  }

  [[nodiscard]] constexpr bool savesMPrev(uint32_t app) const noexcept {
    return config.numPasses > 1 && isCore(app) && coreIndex(app) + 1 == coreLayers() &&
           pass(app) + 1 < config.numPasses;
  }

  [[nodiscard]] constexpr bool savesCdRef(uint32_t app) const noexcept {
    if (config.numPasses < 2 || config.loopCdOmega == 0.0F) return false;
    const uint32_t refPassZeroBased = config.resolvedRefPass() - 1;
    return isCore(app) && coreIndex(app) + 1 == coreLayers() && pass(app) == refPassZeroBased;
  }

  [[nodiscard]] constexpr bool runsLoopCd(uint32_t app) const noexcept {
    return config.numPasses >= 2 && config.loopCdOmega != 0.0F && isCore(app) &&
           coreIndex(app) + 1 == coreLayers() && pass(app) + 1 == config.numPasses;
  }

  [[nodiscard]] constexpr std::optional<uint32_t> codaIndex(uint32_t app) const noexcept {
    if (config.numPasses <= 1 || !isCoda(app)) return std::nullopt;
    const uint32_t idx = app - coreAppEnd();
    if (idx < config.codaLoraLayers) return idx;
    return std::nullopt;
  }

  [[nodiscard]] constexpr uint32_t mapPhysicalToFinalApplication(uint32_t physicalLayer) const noexcept {
    if (physicalLayer < config.coreStart) return physicalLayer;
    return physicalLayer + extraPasses() * coreLayers();
  }

  // Expanded layout whose `layers` equals `applications()` for KV, QSA, and GDN state allocation.
  [[nodiscard]] constexpr Qwen4ExpLayout expandedLayout(const Qwen4ExpLayout &base = {}) const noexcept {
    Qwen4ExpLayout expanded = base;
    expanded.layers = applications();
    return expanded;
  }
};

struct LoopedQwen4ExpLayerLora final {
  // GDN mixer LoRAs (present on GDN layers)
  ops::LoopedLoraPair gdnQkv;
  ops::LoopedLoraPair gdnZ;
  ops::LoopedLoraPair gdnB;
  ops::LoopedLoraPair gdnA;
  ops::LoopedLoraPair gdnOut;

  // QSA full-attention mixer LoRAs (present on QSA layers)
  ops::LoopedLoraPair attnQ;
  ops::LoopedLoraPair attnK;
  ops::LoopedLoraPair attnV;
  ops::LoopedLoraPair attnO;

  // Sparse MoE router + shared expert LoRAs (present on all adapted layers)
  ops::LoopedLoraPair moeGate;
  ops::LoopedLoraPair shGate;
  ops::LoopedLoraPair shUp;
  ops::LoopedLoraPair shDown;

  [[nodiscard]] bool hasGdnLora() const noexcept {
    return gdnQkv.active() || gdnZ.active() || gdnB.active() || gdnA.active() || gdnOut.active();
  }
  [[nodiscard]] bool hasAttnLora() const noexcept {
    return attnQ.active() || attnK.active() || attnV.active() || attnO.active();
  }
  [[nodiscard]] bool hasMoeRouterLora() const noexcept { return moeGate.active(); }
  [[nodiscard]] bool hasSharedExpertLora() const noexcept {
    return shGate.active() || shUp.active() || shDown.active();
  }
};

struct LoopedQwen4ExpPassWeights final {
  ops::LoopedWorkspacePassGates workspaceGates;
  std::vector<ops::LoopedCrossPassGates> mixerGates; // [coreLayers]
  std::vector<LoopedQwen4ExpLayerLora> coreLoras;    // [coreLayers]
};

struct LoopedQwen4ExpAdapterWeights final {
  LoopedQwen4ExpConfig config{};
  uint32_t hiddenSize = 0;
  uint32_t hcCount = 0;
  uint32_t streamWidth = 0;
  uint32_t maxMixerRank = 0;
  uint32_t maxLoraRank = 0;

  ops::LoopedWorkspaceEntryWeights workspaceEntry;
  std::vector<ops::LoopedCrossPassMixerWeights> mixers; // [coreLayers]
  std::vector<LoopedQwen4ExpPassWeights> passes;        // [numPasses - 1], indexed by pass - 1
  std::vector<LoopedQwen4ExpLayerLora> codaLoras;       // [codaLoraLayers]
};

[[nodiscard]] LoopedQwen4ExpAdapterWeights loadLoopedQwen4ExpAdapter(
    metal::MetalBackend &backend, const std::filesystem::path &path, const LoopedQwen4ExpConfig &config,
    uint32_t hiddenSize = Qwen4ExpLayout{}.hiddenSize, uint32_t hcCount = Qwen4ExpLayout{}.hyperConnections,
    ops::GdnHeadOrder gdnOutputHeadOrder = ops::GdnHeadOrder::Grouped);

} // namespace splash::model

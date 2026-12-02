#pragma once

#include "model/Qwen3_8.hpp"
#include "ops/LoopedQwen.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace splash::model {

// Configuration for Looped-Qwen3.8-27B (jasontitus/loopedqwen v3/v3.1).
// Frozen Qwen3.8-27B (64 physical layers) is split into:
//   - prelude: layers [0, coreStart)            (run once, frozen)
//   - core:    layers [coreStart, coreEnd)      (run numPasses times)
//   - coda:    layers [coreEnd, weightLayers)   (run once; first codaLoraLayers get LoRA)
struct LoopedQwen3_8Config final {
  uint32_t numPasses = 3;
  uint32_t coreStart = 24;
  uint32_t coreEnd = 40;
  uint32_t codaLoraLayers = 12;
  float loraAlpha = 32.0F;
  float loopCdOmega = 0.15F;
  // 1-indexed reference pass (1 = s_0, numPasses - 1 = s_{T-2} i.e. "prev").
  // Zero selects "prev" (numPasses - 1) automatically when numPasses >= 2.
  uint32_t loopCdRefPass = 0;
  bool loopCdRmsMatch = true;

  [[nodiscard]] constexpr uint32_t resolvedRefPass() const noexcept {
    if (numPasses < 2) return 0;
    const uint32_t ref = loopCdRefPass ? loopCdRefPass : (numPasses - 1);
    return std::clamp(ref, 1u, numPasses - 1);
  }

  bool operator==(const LoopedQwen3_8Config &) const = default;
};

// Maps logical application layers (one per KV / GDN cache slot) to physical
// Qwen3.8-27B weight layers, loop passes, adapter indices, and DFlash2 capture
// layer IDs.
struct LoopedQwen3_8Schedule final {
  static constexpr uint32_t kWeightLayers = Qwen3_8Layout{}.layers; // 64
  static constexpr uint32_t kFullAttentionPeriod = Qwen3_8Layout{}.fullAttentionPeriod; // 4

  LoopedQwen3_8Config config{};

  constexpr explicit LoopedQwen3_8Schedule(const LoopedQwen3_8Config &cfg = {}) noexcept : config(cfg) {}

  [[nodiscard]] constexpr bool valid() const noexcept {
    return config.numPasses >= 1 && config.numPasses <= 8 &&
           config.coreStart > 0 && config.coreStart < config.coreEnd &&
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

  // Total logical application layers (e.g. 64 for T=1, 80 for T=2, 96 for T=3).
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

  // True on the last prelude layer (output becomes `anchor`).
  [[nodiscard]] constexpr bool savesAnchor(uint32_t app) const noexcept {
    return config.numPasses > 1 && app + 1 == config.coreStart;
  }

  // True on the first layer of core pass p >= 1 (runs WorkspaceEntry).
  [[nodiscard]] constexpr bool runsWorkspaceEntry(uint32_t app) const noexcept {
    return isCore(app) && pass(app) > 0 && coreIndex(app) == 0;
  }

  // True on every layer of core pass p >= 1 (runs CrossPassMixer + core LoRA).
  [[nodiscard]] constexpr bool usesCoreAdapter(uint32_t app) const noexcept {
    return isCore(app) && pass(app) > 0;
  }

  // True on the last layer of any core pass p (updates m_prev; may save m_ref).
  [[nodiscard]] constexpr bool isCorePassEnd(uint32_t app) const noexcept {
    return isCore(app) && coreIndex(app) + 1 == coreLayers();
  }

  // True on the first coda layer when LoopCD-Hidden is active.
  [[nodiscard]] constexpr bool runsLoopCd(uint32_t app) const noexcept {
    return config.numPasses >= 2 && config.loopCdOmega != 0.0F && app == coreAppEnd();
  }

  // 0-indexed coda LoRA slot [0, codaLoraLayers) when T > 1, else std::nullopt.
  [[nodiscard]] constexpr std::optional<uint32_t> codaLoraIndex(uint32_t app) const noexcept {
    if (config.numPasses <= 1 || !isCoda(app)) return std::nullopt;
    const uint32_t idx = app - coreAppEnd();
    if (idx < config.codaLoraLayers) return idx;
    return std::nullopt;
  }

  [[nodiscard]] constexpr bool isFullAttention(uint32_t app) const noexcept {
    return (weightLayer(app) + 1) % kFullAttentionPeriod == 0;
  }

  // Maps a physical Qwen3.8-27B layer ID (e.g. DFlash2 capture layers
  // [5, 19, 33, 47, 61]) to the logical application layer ID that produces its
  // final representation (prelude as-is, core on final pass T-1, coda shifted).
  [[nodiscard]] constexpr uint32_t mapPhysicalToFinalApplication(uint32_t physicalLayer) const noexcept {
    if (physicalLayer < config.coreStart) return physicalLayer;
    if (physicalLayer < config.coreEnd) {
      return config.coreStart + extraPasses() * coreLayers() + (physicalLayer - config.coreStart);
    }
    return physicalLayer + extraPasses() * coreLayers();
  }

  // Returns a Qwen3_8Layout with `layers` expanded to `applications()` so the
  // shared KV pool, GDN state storage, and geometry allocate one slot per
  // logical application layer.
  [[nodiscard]] constexpr Qwen3_8Layout expandedLayout() const noexcept {
    Qwen3_8Layout layout{};
    layout.layers = applications();
    return layout;
  }
};

// LoRA adapters attached to one physical Qwen3.8-27B layer (for a specific pass
// in core, or for a coda layer). Unused entries remain inactive (rank == 0).
struct LoopedQwen3_8LayerLora final {
  // GDN projections (only populated on GDN layers)
  ops::LoopedLoraPair gdnQkv{};
  ops::LoopedLoraPair gdnB{};
  ops::LoopedLoraPair gdnA{};
  ops::LoopedLoraPair gdnOut{};
  // Full-attention projections (only populated on Full-Attention layers)
  ops::LoopedLoraPair attnQ{};
  ops::LoopedLoraPair attnK{};
  ops::LoopedLoraPair attnV{};
  ops::LoopedLoraPair attnO{};
  // Dense MLP projections
  ops::LoopedLoraPair mlpUp{};
  ops::LoopedLoraPair mlpDown{};

  [[nodiscard]] bool hasMlpUp() const noexcept { return mlpUp.active(); }
};

struct LoopedQwen3_8AdapterWeights final {
  LoopedQwen3_8Config config{};
  uint32_t maxLoraRank = 0;
  uint32_t maxMixerRank = 0;
  uint64_t allocatedBytes = 0;

  // Present when config.numPasses > 1
  ops::LoopedWorkspaceEntryWeights workspaceEntry{};
  // Indexed by p_idx = p - 1 in [0, numPasses - 2]
  std::vector<ops::LoopedWorkspacePassGates> workspacePasses;
  // Indexed by core layer j in [0, coreLayers - 1]
  std::vector<ops::LoopedCrossPassMixerWeights> mixers;
  // Indexed by [p_idx][j]
  std::vector<std::vector<ops::LoopedCrossPassGates>> mixerGates;
  // Indexed by [p_idx][j]
  std::vector<std::vector<LoopedQwen3_8LayerLora>> coreLoras;
  // Indexed by coda layer k in [0, codaLoraLayers - 1]
  std::vector<LoopedQwen3_8LayerLora> codaLoras;
};

// Minimal standalone safetensors reader for single-file adapter checkpoints
// (`loop_adapter.safetensors`) with zero Objective-C or MLX dependency.
struct SafetensorsEntry final {
  std::string dtype; // "F32", "BF16", "F16"
  std::vector<uint64_t> shape;
  uint64_t dataOffset = 0;
  uint64_t dataBytes = 0;
};

class SingleSafetensorsFile final {
public:
  explicit SingleSafetensorsFile(const std::filesystem::path &path);

  [[nodiscard]] bool has(std::string_view name) const noexcept;
  [[nodiscard]] const SafetensorsEntry &require(std::string_view name) const;
  // Reads any F32/BF16/F16 tensor into host float32 values.
  [[nodiscard]] std::vector<float> readFloat32(std::string_view name) const;
  [[nodiscard]] size_t tensorCount() const noexcept { return entries_.size(); }

private:
  std::filesystem::path path_;
  uint64_t dataBaseOffset_ = 0;
  std::unordered_map<std::string, SafetensorsEntry> entries_;
};

// Loads `loop_adapter.safetensors` and pre-folds pass/remaining gates and
// LoRA alpha/rank scaling into GPU buffers ready for LoopedQwen3_8Target.
[[nodiscard]] LoopedQwen3_8AdapterWeights
loadLoopedQwen3_8Adapter(metal::MetalBackend &backend, const std::filesystem::path &adapterPath,
                         const LoopedQwen3_8Config &config, uint32_t hiddenSize = Qwen3_8Layout{}.hiddenSize,
                         bool gdnTiledOutput = false);

// Pure CPU reference helpers matching looped_qwen38.py exactly, used by unit
// tests to validate pre-folding and math parity without requiring model files.
namespace looped_ref {

[[nodiscard]] uint16_t floatToBf16(float v) noexcept;
[[nodiscard]] float bf16ToFloat(uint16_t bits) noexcept;

void workspaceEntry(std::span<const float> anchor, std::span<const float> sPrev, std::span<const float> normS,
                    std::span<const float> normA, std::span<const float> entryA, std::span<const float> entryB,
                    std::span<const float> gsEff, std::span<const float> gmEff, uint32_t rank,
                    std::span<float> out);

void crossPassMixer(std::span<const float> x, std::span<const float> mPrev, std::span<const float> norm,
                    std::span<const float> mixA, std::span<const float> mixB, std::span<const float> onePlusDk,
                    std::span<const float> gEff, uint32_t rank, std::span<float> out);

void loopCdHidden(std::span<const float> mFinal, std::span<const float> mRef, float omega, bool rmsMatch,
                  std::span<float> out);

} // namespace looped_ref

} // namespace splash::model

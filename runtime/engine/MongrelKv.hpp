#pragma once

#include "MongrelKvCodec.hpp"
#include "engine/Types.hpp"
#include "model/Model.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace splash::engine {

using MongrelKvErrorKind = splash::mongrelkv::ErrorKind;
using MongrelKvError = splash::mongrelkv::Error;
using MongrelKvPolicy = splash::mongrelkv::Policy;
using MongrelKvPageSpec = splash::mongrelkv::PageSpec;
using MongrelKvTargetKind = splash::mongrelkv::TargetKind;
using MongrelKvLayerKind = splash::mongrelkv::LayerKind;
using MongrelKvKvFormat = splash::mongrelkv::KvFormatHint;
using MongrelKvStateFormat = splash::mongrelkv::StateFormatHint;
using MongrelKvTargetSpec = splash::mongrelkv::TargetSpec;
using MongrelKvIsolationToken = splash::mongrelkv::IsolationToken;
using SparseMkkvLayerHydration = splash::mongrelkv::SparseMkkvLayerHydration;
using SparseMkkvHydration = splash::mongrelkv::SparseMkkvHydration;
using Qwen4QsaHydration = splash::mongrelkv::Qwen4QsaHydration;
using Qwen4GdnHydration = splash::mongrelkv::Qwen4GdnHydration;
using Qwen4MhspHydration = splash::mongrelkv::Qwen4MhspHydration;
using CascadeMambaHydration = splash::mongrelkv::CascadeMambaHydration;
using CascadeAttnHydration = splash::mongrelkv::CascadeAttnHydration;
using CascadeChspHydration = splash::mongrelkv::CascadeChspHydration;
using HydratedMongrelKvPrefix = splash::mongrelkv::HydratedPrefix;

[[nodiscard]] constexpr MongrelKvKvFormat toMongrelKvFormat(kv::Format fmt) noexcept {
  switch (fmt) {
  case kv::Format::Int8:
    return MongrelKvKvFormat::Int8;
  case kv::Format::BFloat16:
    return MongrelKvKvFormat::BFloat16;
  case kv::Format::Nvfp4:
    return MongrelKvKvFormat::Nvfp4;
  case kv::Format::Q4:
    return MongrelKvKvFormat::Q4;
  }
  return MongrelKvKvFormat::Int8;
}

[[nodiscard]] constexpr CacheSalt toCacheSalt(const MongrelKvIsolationToken &token) noexcept {
  return CacheSalt{token.saltLo, token.saltHi};
}

// Enforces immutable prefix boundaries across Splash's DFlash2 speculative draft/verify/rollback
// cycles so rejected draft steps never truncate or corrupt injected KV pages or recurrent states.
class MongrelKvPrefixGuard final {
public:
  explicit MongrelKvPrefixGuard(uint32_t injectedPrefixTokens,
                                uint32_t draftWindow = model::ExecutionLimits::draftContextTokens) noexcept
      : injectedPrefixTokens_(injectedPrefixTokens),
        committedTokens_(injectedPrefixTokens),
        draftWindow_(draftWindow) {}

  [[nodiscard]] uint32_t injectedPrefixTokens() const noexcept { return injectedPrefixTokens_; }
  [[nodiscard]] uint32_t committedTokens() const noexcept { return committedTokens_; }
  [[nodiscard]] uint32_t draftRingValidTokens() const noexcept { return draftRingValidTokens_; }

  // Plans DFlash2 draft context capture strictly past the injected prefix boundary (replayBegin = floor),
  // forcing restoresDraftState = false and clean ring reset at suffix start.
  [[nodiscard]] DraftContextPlan planSuffixDraftContext(uint32_t suffixTokens) const;

  // Clamps any speculative rollback or rewind position so [0, injectedPrefixTokens) is never crossed.
  [[nodiscard]] uint32_t clampRollbackPosition(uint32_t requestedPos) noexcept;

  // Applies one DFlash2 verify cycle (drafted proposalTokens, accepted acceptedTokens + 1 target token).
  uint32_t applyVerifyCycle(uint32_t proposalTokens, uint32_t acceptedTokens);

  // Advances committedTokens after suffix prefill past the injected prefix.
  void commitSuffixPrefill(uint32_t suffixTokens);

  // Fails closed if a write targets any logical token slot inside [0, injectedPrefixTokens).
  void checkMutablePosition(uint32_t writePos) const;

private:
  uint32_t injectedPrefixTokens_ = 0;
  uint32_t committedTokens_ = 0;
  uint32_t draftWindow_ = model::ExecutionLimits::draftContextTokens;
  uint32_t draftRingValidTokens_ = 0;
};

// Host-side atomic pool mirroring Splash's PagedKv (Component::Base + Component::Window with
// kv::kAbsentPage) and GDN/Mamba recurrent states, paired with MongrelKvPrefixGuard and zero-scrubbing.
class SplashMongrelKvPool final {
public:
  struct LayerSlot final {
    bool isGlobal = false;
    uint32_t populatedTokens = 0;
    std::vector<uint32_t> basePages;
    std::vector<uint32_t> windowPages; // kv::kAbsentPage on untouched SWA layers
    std::vector<float> k;
    std::vector<float> v;
  };

  void injectSparse(const MongrelKvTargetSpec &target, SparseMkkvHydration &&plan);
  void injectSparse(const MongrelKvTargetSpec &target, const SparseMkkvHydration &plan);
  void injectMhsp(Qwen4MhspHydration &&plan);
  void injectMhsp(const Qwen4MhspHydration &plan);
  void injectChsp(CascadeChspHydration &&plan);
  void injectChsp(const CascadeChspHydration &plan);

  void appendSuffixToken(uint32_t logicalPos, float sentinel);
  void rollbackTo(uint32_t requestedPos);
  void scrub() noexcept;

  [[nodiscard]] const std::vector<LayerSlot> &layers() const noexcept { return layers_; }
  [[nodiscard]] const std::optional<Qwen4MhspHydration> &mhspState() const noexcept { return mhsp_; }
  [[nodiscard]] const std::optional<CascadeChspHydration> &chspState() const noexcept { return chsp_; }
  [[nodiscard]] const MongrelKvPrefixGuard &guard() const noexcept { return guard_; }
  [[nodiscard]] const std::optional<MongrelKvIsolationToken> &isolation() const noexcept { return isolation_; }

private:
  std::vector<LayerSlot> layers_;
  std::optional<Qwen4MhspHydration> mhsp_;
  std::optional<CascadeChspHydration> chsp_;
  std::vector<float> suffixTokens_;
  MongrelKvPrefixGuard guard_{0};
  std::optional<MongrelKvIsolationToken> isolation_;
};

} // namespace splash::engine

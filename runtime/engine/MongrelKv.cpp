#include "engine/MongrelKv.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace splash::engine {

DraftContextPlan MongrelKvPrefixGuard::planSuffixDraftContext(uint32_t suffixTokens) const {
  if (suffixTokens > std::numeric_limits<uint32_t>::max() - injectedPrefixTokens_) {
    throw MongrelKvError(MongrelKvErrorKind::Validation, "suffix token range overflows u32");
  }
  DraftContextPlan plan =
      planDraftContext(injectedPrefixTokens_, injectedPrefixTokens_ + suffixTokens, {});
  plan.restoresDraftState = false;
  for (DraftCaptureSpan &span : plan.captureSpans) {
    if (span.begin == injectedPrefixTokens_) span.resetDraftState = true;
  }
  return plan;
}

uint32_t MongrelKvPrefixGuard::clampRollbackPosition(uint32_t requestedPos) noexcept {
  const uint32_t clamped = std::min(std::max(requestedPos, injectedPrefixTokens_), committedTokens_);
  if (clamped < committedTokens_) {
    committedTokens_ = clamped;
    const uint32_t suffixHeld = committedTokens_ - injectedPrefixTokens_;
    draftRingValidTokens_ = std::min(suffixHeld, draftWindow_);
  }
  return clamped;
}

void MongrelKvPrefixGuard::commitSuffixPrefill(uint32_t suffixTokens) {
  if (suffixTokens > std::numeric_limits<uint32_t>::max() - committedTokens_) {
    throw MongrelKvError(MongrelKvErrorKind::Validation, "committed token count overflow");
  }
  committedTokens_ += suffixTokens;
  draftRingValidTokens_ = std::min(committedTokens_ - injectedPrefixTokens_, draftWindow_);
}

uint32_t MongrelKvPrefixGuard::applyVerifyCycle(uint32_t proposalTokens, uint32_t acceptedTokens) {
  if (acceptedTokens > proposalTokens) {
    throw MongrelKvError(MongrelKvErrorKind::Validation,
                         "DFlash2 verify accepted more tokens than proposed");
  }
  const uint32_t committedDelta = acceptedTokens + 1u;
  if (committedDelta > std::numeric_limits<uint32_t>::max() - committedTokens_) {
    throw MongrelKvError(MongrelKvErrorKind::Validation, "committed token count overflow");
  }
  committedTokens_ += committedDelta;
  draftRingValidTokens_ = std::min(committedTokens_ - injectedPrefixTokens_, draftWindow_);
  return committedTokens_;
}

void MongrelKvPrefixGuard::checkMutablePosition(uint32_t writePos) const {
  if (writePos < injectedPrefixTokens_) {
    throw MongrelKvError(MongrelKvErrorKind::Validation,
                         "attempted mutation inside immutable MongrelKV injected prefix boundary");
  }
}

void SplashMongrelKvPool::injectSparse(const MongrelKvTargetSpec &target,
                                       const SparseMkkvHydration &plan) {
  if (target.layerKinds.size() != target.numLayers) {
    throw MongrelKvError(MongrelKvErrorKind::UnsupportedArchitecture,
                         "target layerKinds disagrees with numLayers");
  }
  if (plan.startPos > std::numeric_limits<uint32_t>::max() - plan.totalTokens) {
    throw MongrelKvError(MongrelKvErrorKind::Validation,
                         "sparse KV injection range startPos + totalTokens overflows u32");
  }
  const uint32_t endPos = plan.startPos + plan.totalTokens;
  const uint32_t totalPages = kv::pagesOf(endPos);
  std::vector<LayerSlot> staged(target.numLayers);
  for (uint16_t lid = 0; lid < target.numLayers; ++lid) {
    staged[lid].isGlobal = target.layerKinds[lid] == MongrelKvLayerKind::Global;
    staged[lid].basePages.assign(totalPages, kv::kAbsentPage);
    staged[lid].windowPages.assign(totalPages, kv::kAbsentPage);
  }
  for (const SparseMkkvLayerHydration &layer : plan.layers) {
    if (layer.layerId >= staged.size() || staged[layer.layerId].isGlobal != layer.isGlobal) {
      throw MongrelKvError(MongrelKvErrorKind::UnsupportedArchitecture,
                           "staged MKKV layer disagrees with pool slot");
    }
    for (float v : layer.kHtd) {
      if (!std::isfinite(v)) {
        throw MongrelKvError(MongrelKvErrorKind::Validation, "non-finite key during pool staging");
      }
    }
    for (float v : layer.vHtd) {
      if (!std::isfinite(v)) {
        throw MongrelKvError(MongrelKvErrorKind::Validation, "non-finite value during pool staging");
      }
    }
    LayerSlot &slot = staged[layer.layerId];
    slot.populatedTokens = plan.totalTokens;
    slot.k = layer.kHtd;
    slot.v = layer.vHtd;
    for (uint32_t p = 0; p < totalPages; ++p) slot.basePages[p] = p;
  }

  scrub();
  layers_ = std::move(staged);
  guard_ = MongrelKvPrefixGuard(endPos);
  isolation_ = plan.isolation;
}

void SplashMongrelKvPool::injectMhsp(const Qwen4MhspHydration &plan) {
  const auto checkFinite = [](const std::vector<float> &values, const char *label) {
    for (float v : values) {
      if (!std::isfinite(v)) {
        throw MongrelKvError(MongrelKvErrorKind::Validation,
                             std::string("non-finite ") + label);
      }
    }
  };
  for (const auto &q : plan.qsaLayers) {
    checkFinite(q.kHtd, "QSA key state");
    checkFinite(q.vHtd, "QSA value state");
    checkFinite(q.rawIndexTail, "QSA raw indexer tail");
    checkFinite(q.pooledIndexKeys, "QSA pooled indexer keys");
  }
  for (const auto &g : plan.gdnLayers) {
    checkFinite(g.convState, "GDN conv state");
    checkFinite(g.recurrentState, "GDN recurrent state");
  }
  checkFinite(plan.pleConv, "PLE conv state");
  checkFinite(plan.lastHNextn, "MHSP last_h_nextn state");
  scrub();
  mhsp_ = plan;
  guard_ = MongrelKvPrefixGuard(plan.nPos);
  isolation_ = plan.isolation;
}

void SplashMongrelKvPool::injectChsp(const CascadeChspHydration &plan) {
  const auto checkFinite = [](const std::vector<float> &values, const char *label) {
    for (float v : values) {
      if (!std::isfinite(v)) {
        throw MongrelKvError(MongrelKvErrorKind::Validation,
                             std::string("non-finite ") + label);
      }
    }
  };
  for (const auto &m : plan.mambaLayers) {
    checkFinite(m.convState, "Cascade Mamba-2 conv state");
    checkFinite(m.ssmState, "Cascade Mamba-2 SSM state");
  }
  for (const auto &a : plan.attnLayers) {
    checkFinite(a.kHtd, "Cascade attention key state");
    checkFinite(a.vHtd, "Cascade attention value state");
  }
  checkFinite(plan.lastHidden, "Cascade last_hidden state");
  scrub();
  chsp_ = plan;
  guard_ = MongrelKvPrefixGuard(plan.nPos);
  isolation_ = plan.isolation;
}

void SplashMongrelKvPool::appendSuffixToken(uint32_t logicalPos, float sentinel) {
  guard_.checkMutablePosition(logicalPos);
  if (logicalPos == std::numeric_limits<uint32_t>::max()) {
    throw MongrelKvError(MongrelKvErrorKind::Validation, "suffix logical position overflow");
  }
  const uint32_t rel = logicalPos - guard_.injectedPrefixTokens();
  if (rel >= suffixTokens_.size()) suffixTokens_.resize(size_t{rel} + 1u, 0.0f);
  suffixTokens_[rel] = sentinel;
  if (logicalPos + 1u > guard_.committedTokens()) {
    guard_.commitSuffixPrefill((logicalPos + 1u) - guard_.committedTokens());
  }
}

void SplashMongrelKvPool::rollbackTo(uint32_t requestedPos) {
  const uint32_t clamped = guard_.clampRollbackPosition(requestedPos);
  const size_t keepSuffix = clamped - guard_.injectedPrefixTokens();
  if (keepSuffix < suffixTokens_.size()) {
    splash::mongrelkv::secureZeroBytes(suffixTokens_.data() + keepSuffix,
                                       (suffixTokens_.size() - keepSuffix) * sizeof(float));
    suffixTokens_.resize(keepSuffix);
  }
}

void SplashMongrelKvPool::scrub() noexcept {
  for (auto &slot : layers_) {
    if (!slot.k.empty()) splash::mongrelkv::secureZeroBytes(slot.k.data(), slot.k.size() * sizeof(float));
    if (!slot.v.empty()) splash::mongrelkv::secureZeroBytes(slot.v.data(), slot.v.size() * sizeof(float));
    slot.k.clear();
    slot.v.clear();
    slot.basePages.clear();
    slot.windowPages.clear();
    slot.populatedTokens = 0u;
  }
  layers_.clear();
  if (mhsp_) {
    mhsp_->scrub();
    mhsp_.reset();
  }
  if (chsp_) {
    chsp_->scrub();
    chsp_.reset();
  }
  if (!suffixTokens_.empty()) {
    splash::mongrelkv::secureZeroBytes(suffixTokens_.data(), suffixTokens_.size() * sizeof(float));
  }
  suffixTokens_.clear();
  guard_ = MongrelKvPrefixGuard(0u);
  isolation_.reset();
}

} // namespace splash::engine

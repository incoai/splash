#pragma once

#include "mongrelkv.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace splash::mongrelkv {

enum class ErrorKind : uint8_t {
  Disabled,
  InvalidRequest,
  Security,
  Validation,
  UnsupportedArchitecture,
  UnsupportedRuntime,
  Io,
};

[[nodiscard]] constexpr std::string_view errorCode(ErrorKind kind) noexcept {
  switch (kind) {
  case ErrorKind::Disabled:
    return "mongrel_kv_disabled";
  case ErrorKind::InvalidRequest:
    return "invalid_mongrel_kv_request";
  case ErrorKind::Security:
    return "mongrel_kv_security_error";
  case ErrorKind::Validation:
    return "invalid_mongrel_kv_page";
  case ErrorKind::UnsupportedArchitecture:
    return "unsupported_mongrel_kv_architecture";
  case ErrorKind::UnsupportedRuntime:
    return "unsupported_mongrel_kv_runtime";
  case ErrorKind::Io:
    return "mongrel_kv_io_error";
  }
  return "invalid_mongrel_kv_request";
}

class Error final : public std::runtime_error {
public:
  Error(ErrorKind kind, std::string message)
      : std::runtime_error(std::move(message)), kind_(kind) {}

  [[nodiscard]] ErrorKind kind() const noexcept { return kind_; }
  [[nodiscard]] std::string_view code() const noexcept { return errorCode(kind_); }

private:
  ErrorKind kind_;
};

// Opt-in MongrelKV policy. Disabled by default when allowedDirs is empty.
struct Policy final {
  std::vector<std::filesystem::path> allowedDirs;
  std::optional<std::string> expectedBaseFingerprint;
  std::optional<bool> expectedIsOscarRvFolded;
  std::optional<std::string> expectedSystemPromptSha256;
  std::optional<std::string> expectedModelFingerprint;
  std::optional<std::string> expectedTokenizerFingerprint;
  std::optional<std::string> expectedAdapterFingerprint;
  std::optional<std::string> expectedPrefixTokenSha256;
  std::optional<std::string> hmacKeyEnv;
  std::vector<uint8_t> hmacKey;
  bool requireManifest = false;
  bool requireChecksum = false;
  bool requireSystemPromptSha256 = false;
  bool requireBaseFingerprint = false;
  bool strictBoltGeometry = false;
  uint32_t maxPagesPerRequest = 16;
  uint32_t maxTotalTokens = 1'048'576;

  ~Policy();
  Policy() = default;
  Policy(const Policy &) = default;
  Policy &operator=(const Policy &) = default;
  Policy(Policy &&) noexcept = default;
  Policy &operator=(Policy &&) noexcept = default;

  [[nodiscard]] bool enabled() const noexcept { return !allowedDirs.empty(); }
  [[nodiscard]] bool hasPolicyFlags() const noexcept {
    return expectedBaseFingerprint.has_value() || expectedIsOscarRvFolded.has_value() ||
           expectedSystemPromptSha256.has_value() || expectedModelFingerprint.has_value() ||
           expectedTokenizerFingerprint.has_value() || expectedAdapterFingerprint.has_value() ||
           expectedPrefixTokenSha256.has_value() || hmacKeyEnv.has_value() || !hmacKey.empty() ||
           requireManifest || requireChecksum || requireSystemPromptSha256 ||
           requireBaseFingerprint || strictBoltGeometry;
  }

  // Auto-loads <modelRoot>/mindfall_base_fingerprint.json via confined non-blocking I/O if present.
  bool loadModelDirBaseFingerprint(const std::filesystem::path &modelRoot);

  bool operator==(const Policy &other) const = default;
};

struct PageSpec final {
  std::string path;
  std::optional<std::string> manifestPath;
  std::optional<std::string> rawPath;
  std::optional<uint32_t> posOffset;
  std::optional<uint32_t> expectedCrc32;
  std::optional<std::string> expectedSha256;
  std::optional<std::string> expectedSystemPromptSha256;
  std::optional<std::string> expectedBaseFingerprint;
  std::optional<std::string> expectedModelFingerprint;
  std::optional<std::string> expectedTokenizerFingerprint;
  std::optional<std::string> expectedAdapterFingerprint;
  std::optional<std::string> expectedPrefixTokenSha256;
  std::optional<std::string> tenantId;
};

enum class TargetKind : uint8_t {
  QwenHybrid,
  HybridSparseAttention,
  Cascade3,
  Unsupported,
};

enum class LayerKind : uint8_t {
  Global,
  SlidingWindow,
  Gdn,
  Qsa,
};

enum class KvFormatHint : uint8_t {
  Int8,
  BFloat16,
  Nvfp4,
  Q4,
};

enum class StateFormatHint : uint8_t {
  Float32,
  BFloat16,
};

struct TargetSpec final {
  TargetKind kind = TargetKind::Unsupported;
  std::string family;
  uint32_t maxContextTokens = 262'144;
  KvFormatHint kvFormat = KvFormatHint::Int8;
  StateFormatHint stateFormat = StateFormatHint::Float32;

  // Hybrid Global+SWA attention fields (MKKV).
  uint16_t numLayers = 0;
  uint16_t numKvHeads = 0;
  uint16_t globalHeadDim = 0;
  uint16_t localHeadDim = 0;
  uint32_t globalRopeDim = 0;
  double globalRopeBase = 1'000'000.0;
  mk_rope_style_t ropeStyle = MK_ROPE_PROPORTIONAL;
  bool hasKNormAfterRope = false;
  std::vector<LayerKind> layerKinds;

  // Qwen4 hybrid GDN + QSA + PLE fields (MHSP).
  uint32_t hidden = 0;
  uint32_t nQsa = 0;
  uint32_t nGdn = 0;
  uint32_t idxHd = 0;
  uint32_t idxKpool = 0;
  uint32_t pleIndex = 0;
  uint32_t hc = 0;
  uint32_t gdnNk = 0;
  uint32_t gdnNv = 0;
  uint32_t gdnDk = 0;
  uint32_t gdnDv = 0;
  uint32_t gdnDconv = 0;
  uint32_t pleConvK = 0;
  uint32_t pleNgram = 0;
  int64_t pleEosToken = 248044;
  uint32_t vocab = 0;

  // Cascade 3 Mamba-2 + attention/NoPE fields (CHSP).
  uint32_t nMamba = 0;
  uint32_t nAttn = 0;
  uint32_t nHeads = 0;
  uint32_t ropeDim = 0;
  uint32_t ssmConvKernel = 0;
  uint32_t ssmInnerSize = 0;
  uint32_t ssmNGroups = 0;
  uint32_t ssmStateSize = 0;
  uint32_t ssmNHeads = 0;
  uint32_t ssmHeadDim = 0;
  std::string layerPattern;

  [[nodiscard]] static TargetSpec boltE4b(KvFormatHint kvFmt = KvFormatHint::BFloat16);
  [[nodiscard]] static TargetSpec museGlimmer(KvFormatHint kvFmt = KvFormatHint::BFloat16);
  [[nodiscard]] static TargetSpec qwen4_35b(KvFormatHint kvFmt = KvFormatHint::BFloat16,
                                            StateFormatHint stFmt = StateFormatHint::Float32);
  [[nodiscard]] static TargetSpec qwen3_8FlashNext(KvFormatHint kvFmt = KvFormatHint::BFloat16,
                                                   StateFormatHint stFmt = StateFormatHint::Float32);
  [[nodiscard]] static TargetSpec fromMhspPage(const mk_mhsp_page_t &page,
                                               KvFormatHint kvFmt = KvFormatHint::BFloat16,
                                               StateFormatHint stFmt = StateFormatHint::Float32);
  [[nodiscard]] static TargetSpec fromChspPage(const mk_chsp_page_t &page,
                                               KvFormatHint kvFmt = KvFormatHint::BFloat16);
  [[nodiscard]] static TargetSpec unsupported(std::string familyName);
};

struct IsolationToken final {
  std::string isolationKey; // "mongrelkv:<64-hex-sha256>"
  uint64_t saltLo = 0;
  uint64_t saltHi = 0;
  bool bypassPrefixCache = true;
  bool skipCachePublish = true;
  bool skipDiskTier = true;
};

struct ValidatedFinitenessFlag final {
  bool value = false;

  ValidatedFinitenessFlag() = default;
  explicit ValidatedFinitenessFlag(bool v) noexcept : value(v) {}
  ValidatedFinitenessFlag(const ValidatedFinitenessFlag &) noexcept : value(false) {}
  ValidatedFinitenessFlag &operator=(const ValidatedFinitenessFlag &) noexcept {
    value = false;
    return *this;
  }
  ValidatedFinitenessFlag(ValidatedFinitenessFlag &&other) noexcept
      : value(std::exchange(other.value, false)) {}
  ValidatedFinitenessFlag &operator=(ValidatedFinitenessFlag &&other) noexcept {
    if (this != &other) value = std::exchange(other.value, false);
    return *this;
  }
  [[nodiscard]] explicit operator bool() const noexcept { return value; }
};

struct SparseMkkvLayerHydration final {
  uint16_t layerId = 0;
  uint16_t headDim = 0;
  bool isGlobal = false;
  std::vector<float> kHtd; // [n_kv_heads, total_tokens, head_dim]
  std::vector<float> vHtd; // [n_kv_heads, total_tokens, head_dim]
};

struct SparseMkkvHydration final {
  mk_mkkv_scope_t scope = MK_SCOPE_FA_5_11_17_23;
  uint16_t nKvHeads = 0;
  uint32_t startPos = 0;
  uint32_t totalTokens = 0;
  std::vector<SparseMkkvLayerHydration> layers;
  std::vector<uint16_t> unpopulatedSwaLayers;
  uint32_t swaSkipTokens = 0;
  IsolationToken isolation;
  ValidatedFinitenessFlag finiteValidated;

  void scrub() noexcept;
  ~SparseMkkvHydration() { scrub(); }
  SparseMkkvHydration() = default;
  SparseMkkvHydration(const SparseMkkvHydration &) = default;
  SparseMkkvHydration &operator=(const SparseMkkvHydration &) = default;
  SparseMkkvHydration(SparseMkkvHydration &&) noexcept = default;
  SparseMkkvHydration &operator=(SparseMkkvHydration &&) noexcept = default;
};

struct Qwen4QsaHydration final {
  uint16_t layerId = 0;
  bool isMtp = false;
  std::vector<float> kHtd;            // [n_kv_heads, n_pos, head_dim]
  std::vector<float> vHtd;            // [n_kv_heads, n_pos, head_dim]
  std::vector<float> rawIndexTail;    // [rem, idx_hd] extracted via circular (pos & 63)
  uint32_t rawIndexTailLen = 0;
  std::vector<float> pooledIndexKeys; // [n_pool, idx_hd]
  uint32_t poolStride = 0;
  uint32_t nPool = 0;
};

struct Qwen4GdnHydration final {
  uint16_t layerId = 0;
  std::vector<float> convState;      // [(gdn_dconv - 1) * gdn_c]
  std::vector<float> recurrentState; // [gdn_nv * gdn_dv * gdn_dk] FP32
};

struct Qwen4MhspHydration final {
  uint16_t version = 0;
  mk_hybrid_recurrent_quant_t recurrentQuant = MK_RECURRENT_FP32;
  uint32_t nPos = 0;
  uint32_t tmax = 0;
  uint32_t nKvHeads = 0;
  uint32_t headDim = 0;
  uint32_t idxHd = 0;
  uint32_t pleIndex = 0;
  uint32_t hc = 0;
  uint32_t hidden = 0;
  uint32_t gdnC = 0;
  uint32_t gdnDconv = 0;
  uint32_t gdnNv = 0;
  uint32_t gdnDv = 0;
  uint32_t gdnDk = 0;
  uint32_t pleConvK = 0;
  uint32_t pleNgram = 0;
  std::vector<Qwen4QsaHydration> qsaLayers;
  std::vector<Qwen4GdnHydration> gdnLayers;
  std::vector<float> pleConv;
  std::vector<int64_t> pleTokenHistory; // exact context_len = pleNgram - 1, EOS-padded
  std::vector<float> lastHNextn;
  IsolationToken isolation;
  ValidatedFinitenessFlag finiteValidated;

  void scrub() noexcept;
  ~Qwen4MhspHydration() { scrub(); }
  Qwen4MhspHydration() = default;
  Qwen4MhspHydration(const Qwen4MhspHydration &) = default;
  Qwen4MhspHydration &operator=(const Qwen4MhspHydration &) = default;
  Qwen4MhspHydration(Qwen4MhspHydration &&) noexcept = default;
  Qwen4MhspHydration &operator=(Qwen4MhspHydration &&) noexcept = default;
};

struct CascadeMambaHydration final {
  size_t mambaIdx = 0;
  std::vector<float> convState;
  std::vector<float> ssmState; // FP32 restored
};

struct CascadeAttnHydration final {
  size_t attnIdx = 0;
  std::vector<float> kHtd;
  std::vector<float> vHtd;
};

struct CascadeChspHydration final {
  uint16_t version = 0;
  mk_hybrid_recurrent_quant_t recurrentQuant = MK_RECURRENT_FP32;
  uint32_t nPos = 0;
  uint32_t tmax = 0;
  uint32_t nKvHeads = 0;
  uint32_t headDim = 0;
  uint32_t ropeDim = 0; // 0 = pure NoPE
  std::vector<CascadeMambaHydration> mambaLayers;
  std::vector<CascadeAttnHydration> attnLayers;
  std::vector<float> lastHidden;
  IsolationToken isolation;
  ValidatedFinitenessFlag finiteValidated;

  void scrub() noexcept;
  ~CascadeChspHydration() { scrub(); }
  CascadeChspHydration() = default;
  CascadeChspHydration(const CascadeChspHydration &) = default;
  CascadeChspHydration &operator=(const CascadeChspHydration &) = default;
  CascadeChspHydration(CascadeChspHydration &&) noexcept = default;
  CascadeChspHydration &operator=(CascadeChspHydration &&) noexcept = default;
};

using HydratedPrefix = std::variant<SparseMkkvHydration, Qwen4MhspHydration, CascadeChspHydration>;

void secureZeroBytes(void *ptr, size_t len) noexcept;
void sha256(std::span<const uint8_t> data, uint8_t outDigest[MK_SHA256_BYTES]) noexcept;
void sha256Scalar(std::span<const uint8_t> data, uint8_t outDigest[MK_SHA256_BYTES]) noexcept;
[[nodiscard]] bool hasHardwareSha256() noexcept;
[[nodiscard]] uint32_t crc32(std::span<const uint8_t> data, uint32_t initialCrc = 0u) noexcept;
[[nodiscard]] std::string escapeStandardCacheSalt(std::string_view salt);
[[nodiscard]] IsolationToken computeIsolationToken(
    std::optional<std::string_view> tenantId,
    std::span<const std::string> pageSha256s,
    std::optional<std::string_view> systemPromptSha256,
    std::optional<std::string_view> baseFingerprintHex,
    uint32_t startPos);
[[nodiscard]] std::vector<float> extractMhspRawIndexTail(
    std::span<const float> ring, uint32_t nPos, uint32_t stride, uint32_t idxHd);
[[nodiscard]] std::vector<int64_t> trailingPleTokenHistory(
    std::span<const int32_t> tokHist, uint32_t ngramSize, int64_t eosTokenId);
void narrowF32CheckedInto(std::span<const float> values, std::span<uint16_t> out, bool toFp16);
[[nodiscard]] std::vector<uint16_t> narrowF32Checked(std::span<const float> values, bool toFp16);
void dequantizeMkkvToNarrowedHtd(
    const mk_mkkv_layer_view_t &layer,
    uint32_t srcTokens,
    uint32_t dstTotalTokens,
    uint32_t dstTokenOffset,
    uint16_t nKvHeads,
    bool toFp16,
    std::span<uint16_t> dstKHtd,
    std::span<uint16_t> dstVHtd);
void dequantizeHybridKvToNarrowedHtd(
    std::span<const uint8_t> kBytes,
    std::span<const uint8_t> vBytes,
    uint8_t kvType,
    uint32_t nPos,
    uint32_t nKvHeads,
    uint32_t headDim,
    bool toFp16,
    std::span<uint16_t> dstKHtd,
    std::span<uint16_t> dstVHtd);

[[nodiscard]] HydratedPrefix loadAndHydrate(
    const Policy &policy,
    const TargetSpec &target,
    std::span<const PageSpec> specs,
    std::optional<std::string_view> requestSystemPromptSha256 = std::nullopt);

} // namespace splash::mongrelkv

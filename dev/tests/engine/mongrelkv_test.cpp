#include "engine/MongrelKv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <variant>
#include <vector>

namespace {

using namespace splash::mongrelkv;
namespace eng = splash::engine;

struct Fail final : std::runtime_error {
  using std::runtime_error::runtime_error;
};

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::ostringstream _oss;                                                                     \
      _oss << __FILE__ << ":" << __LINE__ << ": CHECK failed: " << #cond;                          \
      throw Fail(_oss.str());                                                                      \
    }                                                                                              \
  } while (false)

#define CHECK_THROWS_KIND(expr, expectedKind)                                                      \
  do {                                                                                             \
    bool _caught = false;                                                                          \
    try {                                                                                          \
      (void)(expr);                                                                                \
    } catch (const Error &_e) {                                                                    \
      _caught = true;                                                                              \
      if (_e.kind() != (expectedKind)) {                                                           \
        std::ostringstream _oss;                                                                   \
        _oss << __FILE__ << ":" << __LINE__ << ": expected ErrorKind "                             \
             << static_cast<int>(expectedKind) << " got " << static_cast<int>(_e.kind())           \
             << " (" << _e.what() << ")";                                                          \
        throw Fail(_oss.str());                                                                    \
      }                                                                                            \
    }                                                                                              \
    if (!_caught) {                                                                                \
      std::ostringstream _oss;                                                                     \
      _oss << __FILE__ << ":" << __LINE__ << ": expected throw for: " << #expr;                    \
      throw Fail(_oss.str());                                                                      \
    }                                                                                              \
  } while (false)

// Minimal JSON parser for reading conformance/vectors.json dynamically.
struct JVal;
using JObj = std::map<std::string, JVal>;
using JArr = std::vector<JVal>;
struct JVal {
  std::variant<std::nullptr_t, bool, double, std::string, JArr, JObj> v;

  const JObj &obj() const { return std::get<JObj>(v); }
  const JArr &arr() const { return std::get<JArr>(v); }
  const std::string &str() const { return std::get<std::string>(v); }
  double num() const { return std::get<double>(v); }
  int64_t i64() const { return static_cast<int64_t>(std::llround(num())); }
  uint32_t u32() const { return static_cast<uint32_t>(std::llround(num())); }
  bool flag() const { return std::get<bool>(v); }
  const JVal &at(const std::string &k) const { return obj().at(k); }
  bool has(const std::string &k) const { return obj().find(k) != obj().end(); }
};

class MiniJsonParser final {
public:
  explicit MiniJsonParser(std::string_view s) : s_(s) {}
  JVal parse() {
    JVal r = parseVal();
    skipWs();
    CHECK(pos_ == s_.size());
    return r;
  }

private:
  void skipWs() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
      ++pos_;
    }
  }
  std::string parseStr() {
    skipWs();
    CHECK(pos_ < s_.size() && s_[pos_] == '"');
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return out;
      if (c == '\\') {
        CHECK(pos_ < s_.size());
        char e = s_[pos_++];
        if (e == '"' || e == '\\' || e == '/') out.push_back(e);
        else if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else out.push_back(e);
      } else {
        out.push_back(c);
      }
    }
    throw Fail("unterminated JSON string in vectors.json");
  }
  JVal parseVal() {
    skipWs();
    CHECK(pos_ < s_.size());
    char c = s_[pos_];
    if (c == '"') return JVal{parseStr()};
    if (c == '{') {
      ++pos_;
      JObj o;
      skipWs();
      if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return JVal{std::move(o)}; }
      for (;;) {
        std::string k = parseStr();
        skipWs();
        CHECK(pos_ < s_.size() && s_[pos_] == ':');
        ++pos_;
        o.emplace(std::move(k), parseVal());
        skipWs();
        if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
        CHECK(pos_ < s_.size() && s_[pos_] == '}');
        ++pos_;
        return JVal{std::move(o)};
      }
    }
    if (c == '[') {
      ++pos_;
      JArr a;
      skipWs();
      if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return JVal{std::move(a)}; }
      for (;;) {
        a.push_back(parseVal());
        skipWs();
        if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
        CHECK(pos_ < s_.size() && s_[pos_] == ']');
        ++pos_;
        return JVal{std::move(a)};
      }
    }
    if (s_.substr(pos_, 4) == "true") { pos_ += 4; return JVal{true}; }
    if (s_.substr(pos_, 5) == "false") { pos_ += 5; return JVal{false}; }
    if (s_.substr(pos_, 4) == "null") { pos_ += 4; return JVal{nullptr}; }
    const size_t start = pos_;
    while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                                s_[pos_] == '-' || s_[pos_] == '+' || s_[pos_] == '.' ||
                                s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
    }
    CHECK(pos_ > start);
    return JVal{std::stod(std::string(s_.substr(start, pos_ - start)))};
  }
  std::string_view s_;
  size_t pos_ = 0u;
};

std::filesystem::path conformanceDir() {
  if (const char *env = std::getenv("MONGRELKV_CONFORMANCE_DIR")) {
    if (*env != '\0') return std::filesystem::path(env);
  }
  return std::filesystem::path("../mongrelkv/conformance");
}

std::vector<uint8_t> readAll(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  CHECK(in.good());
  in.seekg(0, std::ios::end);
  const std::streamoff sz = in.tellg();
  CHECK(sz >= 0);
  in.seekg(0, std::ios::beg);
  std::vector<uint8_t> out(static_cast<size_t>(sz));
  if (sz > 0) in.read(reinterpret_cast<char *>(out.data()), sz);
  CHECK(in.good() || in.eof());
  return out;
}

void writeAll(const std::filesystem::path &path, const std::vector<uint8_t> &bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  CHECK(out.good());
  if (!bytes.empty()) {
    out.write(reinterpret_cast<const char *>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  }
  CHECK(out.good());
}

void writeText(const std::filesystem::path &path, std::string_view text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  CHECK(out.good());
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  CHECK(out.good());
}

std::string sha256F32Le(std::span<const float> data) {
  mk_sha256_ctx_t ctx;
  mk_sha256_init(&ctx);
  if (!data.empty()) {
    mk_sha256_update(&ctx, reinterpret_cast<const uint8_t *>(data.data()),
                     data.size() * sizeof(float));
  }
  uint8_t dig[MK_SHA256_BYTES];
  mk_sha256_final(&ctx, dig);
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_hex_encode(dig, MK_SHA256_BYTES, hex);
  return std::string(hex, MK_SHA256_HEX_LEN);
}

std::string sha256Bytes(std::span<const uint8_t> data) {
  uint8_t dig[MK_SHA256_BYTES];
  mk_sha256(data.data(), data.size(), dig);
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_hex_encode(dig, MK_SHA256_BYTES, hex);
  return std::string(hex, MK_SHA256_HEX_LEN);
}

std::string hex32(const uint8_t raw[MK_SHA256_BYTES]) {
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_hex_encode(raw, MK_SHA256_BYTES, hex);
  return std::string(hex, MK_SHA256_HEX_LEN);
}

struct TempDir final {
  std::filesystem::path path;
  TempDir() {
    std::string tmpl = (std::filesystem::temp_directory_path() / "splash_mk_test_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char *created = ::mkdtemp(buf.data());
    CHECK(created != nullptr);
    path = created;
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

void testAllPositiveVectors(const std::filesystem::path &conf, const JVal &vectors) {
  Policy policy;
  policy.allowedDirs.push_back(conf);
  policy.strictBoltGeometry = true;
  const TargetSpec bolt = TargetSpec::boltE4b(KvFormatHint::BFloat16);

  size_t mkkvCount = 0u, mhspCount = 0u, chspCount = 0u;
  for (const JVal &v : vectors.at("positive").arr()) {
    const std::string &fmt = v.at("format").str();
    const std::string &rel = v.at("path").str();
    const std::string &expSha = v.at("sha256").str();
    const uint32_t expCrc = v.at("crc32").u32();
    const uint16_t expVer = static_cast<uint16_t>(v.at("version").u32());

    const auto raw = readAll(conf / rel);
    CHECK(sha256Bytes(raw) == expSha);
    CHECK(mk_crc32(raw.data(), raw.size()) == expCrc);

    if (fmt == "MKKV") {
      ++mkkvCount;
      mk_mkkv_page_t page{};
      CHECK(mk_mkkv_parse(raw.data(), raw.size(), 1, &page) == MK_OK);
      CHECK(page.version == expVer);
      CHECK(page.n_layers == v.at("n_layers").u32());

      mk_sha256_ctx_t hctx;
      mk_sha256_init(&hctx);
      float f0 = 0.0f, f7 = 0.0f;
      for (uint16_t li = 0; li < page.n_layers; ++li) {
        const size_t n = size_t{page.n_tokens} * page.n_kv_heads * page.layers[li].head_dim;
        std::vector<float> k(n), val(n);
        CHECK(mk_mkkv_dequantize_layer(&page, li, k.data(), val.data(), n) == MK_OK);
        if (li == 0) {
          f0 = k[0];
          f7 = k[7];
        }
        mk_sha256_update(&hctx, reinterpret_cast<const uint8_t *>(k.data()), n * sizeof(float));
        mk_sha256_update(&hctx, reinterpret_cast<const uint8_t *>(val.data()), n * sizeof(float));
      }
      uint8_t dig[MK_SHA256_BYTES];
      mk_sha256_final(&hctx, dig);
      CHECK(hex32(dig) == v.at("dequant_f32_le_sha256").str());
      const auto &first8 = v.at("dequant_f32_first8").arr();
      CHECK(std::fabs(f0 - static_cast<float>(first8[0].num())) <= 1e-6f);
      CHECK(std::fabs(f7 - static_cast<float>(first8[7].num())) <= 1e-6f);
      mk_mkkv_page_free(&page);

      PageSpec spec;
      spec.path = rel;
      spec.expectedCrc32 = expCrc;
      spec.expectedSha256 = expSha;
      HydratedPrefix hydrated = loadAndHydrate(policy, bolt, std::vector<PageSpec>{spec});
      CHECK(std::holds_alternative<SparseMkkvHydration>(hydrated));
      const auto &mkkv = std::get<SparseMkkvHydration>(hydrated);
      CHECK(mkkv.layers.size() == v.at("n_layers").u32());
      CHECK(mkkv.totalTokens == v.at("n_tokens").u32());
      CHECK(mkkv.unpopulatedSwaLayers.size() == (v.at("n_layers").u32() == 5u ? 19u : 20u));
      CHECK(mkkv.isolation.isolationKey.rfind("mongrelkv:", 0) == 0);
    } else if (fmt == "MHSP") {
      ++mhspCount;
      mk_mhsp_page_t page{};
      CHECK(mk_mhsp_decode(raw.data(), raw.size(), &page) == MK_OK);
      CHECK(page.envelope.version == expVer);
      const TargetSpec target = TargetSpec::fromMhspPage(page);

      mk_sha256_ctx_t kvCtx, stCtx;
      mk_sha256_init(&kvCtx);
      mk_sha256_init(&stCtx);
      for (size_t i = 0; i < page.n_layer_rows; ++i) {
        const auto &l = page.layers[i];
        if (l.row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
          const size_t n = size_t{page.envelope.n_pos} * page.header.n_kv_heads * page.header.head_dim;
          std::vector<float> k(n), val(n);
          CHECK(mk_hybrid_kv_dequantize(l.k_bytes, l.kv_bytes_len, page.header.kv_type,
                                        page.envelope.n_pos, page.header.n_kv_heads,
                                        page.header.head_dim, k.data(), n) == MK_OK);
          CHECK(mk_hybrid_kv_dequantize(l.v_bytes, l.kv_bytes_len, page.header.kv_type,
                                        page.envelope.n_pos, page.header.n_kv_heads,
                                        page.header.head_dim, val.data(), n) == MK_OK);
          mk_sha256_update(&kvCtx, reinterpret_cast<const uint8_t *>(k.data()), n * sizeof(float));
          mk_sha256_update(&kvCtx, reinterpret_cast<const uint8_t *>(val.data()), n * sizeof(float));
        } else if (l.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
          mk_sha256_update(&stCtx, reinterpret_cast<const uint8_t *>(l.gdn_state),
                           l.gdn_state_len * sizeof(float));
        }
      }
      uint8_t kdig[MK_SHA256_BYTES], sdig[MK_SHA256_BYTES];
      mk_sha256_final(&kvCtx, kdig);
      mk_sha256_final(&stCtx, sdig);
      CHECK(hex32(kdig) == v.at("decoded_kv_f32_le_sha256").str());
      CHECK(hex32(sdig) == v.at("decoded_state_f32_le_sha256").str());
      CHECK(sha256F32Le({page.ple_conv, page.ple_conv_len}) == v.at("ple_conv_f32_le_sha256").str());

      // Verify all 4 envelope fingerprints via PageSpec!
      PageSpec spec;
      spec.path = rel;
      spec.expectedCrc32 = expCrc;
      spec.expectedSha256 = expSha;
      spec.expectedModelFingerprint = hex32(page.envelope.model_fingerprint);
      spec.expectedTokenizerFingerprint = hex32(page.envelope.tokenizer_fingerprint);
      spec.expectedAdapterFingerprint = hex32(page.envelope.adapter_fingerprint);
      spec.expectedPrefixTokenSha256 = hex32(page.envelope.prefix_token_sha256);
      mk_mhsp_page_free(&page);

      HydratedPrefix hydrated = loadAndHydrate(policy, target, std::vector<PageSpec>{spec});
      CHECK(std::holds_alternative<Qwen4MhspHydration>(hydrated));
      const auto &mhsp = std::get<Qwen4MhspHydration>(hydrated);
      CHECK(mhsp.version == expVer);
      CHECK(mhsp.nPos == v.at("n_pos").u32());
      CHECK(mhsp.qsaLayers.size() == 1u);
      CHECK(mhsp.gdnLayers.size() == 1u);
      CHECK(mhsp.pleTokenHistory.size() == size_t{mhsp.pleNgram - 1u});
    } else if (fmt == "CHSP") {
      ++chspCount;
      mk_chsp_page_t page{};
      CHECK(mk_chsp_decode(raw.data(), raw.size(), &page) == MK_OK);
      CHECK(page.envelope.version == expVer);
      CHECK(page.header.rope_dim == 0u);
      const TargetSpec target = TargetSpec::fromChspPage(page);

      mk_sha256_ctx_t kvCtx, ssmCtx;
      mk_sha256_init(&kvCtx);
      mk_sha256_init(&ssmCtx);
      for (size_t i = 0; i < page.n_attn_layers; ++i) {
        const auto &a = page.attn_layers[i];
        const size_t n = size_t{page.envelope.n_pos} * page.header.n_kv_heads * page.header.head_dim;
        std::vector<float> k(n), val(n);
        CHECK(mk_hybrid_kv_dequantize(a.k_bytes, a.kv_bytes_len, page.header.kv_type,
                                      page.envelope.n_pos, page.header.n_kv_heads,
                                      page.header.head_dim, k.data(), n) == MK_OK);
        CHECK(mk_hybrid_kv_dequantize(a.v_bytes, a.kv_bytes_len, page.header.kv_type,
                                      page.envelope.n_pos, page.header.n_kv_heads,
                                      page.header.head_dim, val.data(), n) == MK_OK);
        mk_sha256_update(&kvCtx, reinterpret_cast<const uint8_t *>(k.data()), n * sizeof(float));
        mk_sha256_update(&kvCtx, reinterpret_cast<const uint8_t *>(val.data()), n * sizeof(float));
      }
      for (size_t i = 0; i < page.n_mamba_layers; ++i) {
        const auto &m = page.mamba_layers[i];
        mk_sha256_update(&ssmCtx, reinterpret_cast<const uint8_t *>(m.ssm_state),
                         m.ssm_len * sizeof(float));
      }
      uint8_t kdig[MK_SHA256_BYTES], sdig[MK_SHA256_BYTES];
      mk_sha256_final(&kvCtx, kdig);
      mk_sha256_final(&ssmCtx, sdig);
      CHECK(hex32(kdig) == v.at("decoded_kv_f32_le_sha256").str());
      CHECK(hex32(sdig) == v.at("decoded_ssm_f32_le_sha256").str());
      CHECK(sha256F32Le({page.last_hidden, page.last_hidden_len}) ==
            v.at("last_hidden_f32_le_sha256").str());

      PageSpec spec;
      spec.path = rel;
      spec.expectedCrc32 = expCrc;
      spec.expectedSha256 = expSha;
      spec.expectedModelFingerprint = hex32(page.envelope.model_fingerprint);
      spec.expectedTokenizerFingerprint = hex32(page.envelope.tokenizer_fingerprint);
      spec.expectedAdapterFingerprint = hex32(page.envelope.adapter_fingerprint);
      spec.expectedPrefixTokenSha256 = hex32(page.envelope.prefix_token_sha256);
      mk_chsp_page_free(&page);

      HydratedPrefix hydrated = loadAndHydrate(policy, target, std::vector<PageSpec>{spec});
      CHECK(std::holds_alternative<CascadeChspHydration>(hydrated));
      const auto &chsp = std::get<CascadeChspHydration>(hydrated);
      CHECK(chsp.ropeDim == 0u);
      CHECK(chsp.mambaLayers.size() == 2u);
      CHECK(chsp.attnLayers.size() == 1u);
    }
  }
  CHECK(mkkvCount == 5u && mhspCount == 3u && chspCount == 3u);
}

void testAllNegativeVectors(const std::filesystem::path &conf, const JVal &vectors) {
  Policy policy;
  policy.allowedDirs.push_back(conf);
  policy.strictBoltGeometry = true;

  const auto &negs = vectors.at("negative").arr();
  CHECK(negs.size() >= 24u);
  for (const JVal &v : negs) {
    PageSpec spec;
    spec.path = v.at("path").str();
    const auto specs = std::vector<PageSpec>{spec};
    const std::string &fmt = v.at("format").str();
    const bool allowSecurity = v.has("expected_error") &&
                               v.at("expected_error").str() == "prefix_sha_mismatch";
    const auto checkNeg = [&](const TargetSpec &t) {
      bool caught = false;
      try {
        static_cast<void>(loadAndHydrate(policy, t, specs));
      } catch (const Error &e) {
        caught = true;
        if (allowSecurity) {
          CHECK(e.kind() == ErrorKind::Validation || e.kind() == ErrorKind::Security);
        } else {
          CHECK(e.kind() == ErrorKind::Validation);
        }
      }
      CHECK(caught);
    };
    if (fmt == "MKKV") {
      checkNeg(TargetSpec::boltE4b());
      checkNeg(TargetSpec::qwen4_35b());
    } else if (fmt == "MHSP") {
      checkNeg(TargetSpec::qwen4_35b());
      checkNeg(TargetSpec::museGlimmer());
    } else if (fmt == "CHSP") {
      checkNeg(TargetSpec::qwen4_35b());
    } else {
      checkNeg(TargetSpec::boltE4b());
    }
  }
}

void testRopeVectorsBoltPartialAndPOrig(const std::filesystem::path &conf, const JVal &vectors) {
  for (const JVal &v : vectors.at("rope").arr()) {
    const auto inBytes = readAll(conf / v.at("input_f32_path").str());
    const auto expBytes = readAll(conf / v.at("expected_f32_path").str());
    const size_t nVec = v.at("n_vectors").u32();
    const size_t hd = v.at("head_dim").u32();
    CHECK(inBytes.size() == nVec * hd * sizeof(float));
    CHECK(expBytes.size() == inBytes.size());
    std::vector<float> buf(nVec * hd), exp(nVec * hd);
    std::memcpy(buf.data(), inBytes.data(), inBytes.size());
    std::memcpy(exp.data(), expBytes.data(), expBytes.size());

    mk_rope_params_t p{};
    const std::string &style = v.at("style").str();
    if (style == "gemma4_proportional") p.style = MK_ROPE_PROPORTIONAL;
    else if (style == "neox") p.style = MK_ROPE_NEOX;
    else if (style == "norm") p.style = MK_ROPE_NORM;
    else throw Fail("unknown rope style: " + style);
    p.head_dim = hd;
    p.rope_dim = v.at("rope_dim").u32();
    p.rope_base = v.at("rope_base").num();
    p.freq_scale = v.at("freq_scale").num();
    CHECK(mk_rope_rebase_keys_f32(buf.data(), nVec, v.at("delta_pos").i64(), &p) == MK_OK);

    float maxAbs = 0.0f;
    for (size_t i = 0; i < buf.size(); ++i) maxAbs = std::max(maxAbs, std::fabs(buf[i] - exp[i]));
    CHECK(maxAbs <= 1e-6f);
    CHECK(sha256F32Le(buf) == v.at("expected_sha256").str());
  }

  // [P0-1] Regression: Bolt E4B globalRoPE MUST use rope_dim=128 (leaving 384 dims bit-exact unrotated!).
  const TargetSpec bolt = TargetSpec::boltE4b();
  CHECK(bolt.globalHeadDim == 512u);
  CHECK(bolt.globalRopeDim == 128u);
  CHECK(bolt.ropeStyle == MK_ROPE_PROPORTIONAL);
  Policy confPolicy;
  confPolicy.allowedDirs.push_back(conf);
  PageSpec s0, s64;
  s0.path = "positive/mkkv_v2_mixed_l23q8_restq4.mkkv";
  s0.posOffset = 0u;
  s64.path = s0.path;
  s64.posOffset = 64u;
  const auto h0 = std::get<SparseMkkvHydration>(
      loadAndHydrate(confPolicy, bolt, std::vector<PageSpec>{s0}));
  const auto h64 = std::get<SparseMkkvHydration>(
      loadAndHydrate(confPolicy, bolt, std::vector<PageSpec>{s64}));
  for (size_t li = 0; li < h0.layers.size(); ++li) {
    CHECK(h0.layers[li].isGlobal && h0.layers[li].headDim == 512u);
    CHECK(h0.layers[li].vHtd == h64.layers[li].vHtd);
    const size_t nVecs = size_t{h0.nKvHeads} * h0.totalTokens;
    bool rotatedChanged = false;
    for (size_t vi = 0; vi < nVecs; ++vi) {
      const size_t base = vi * 512u;
      // Exact unrotated ranges for proportional hd=512, rd=128: [64..256) and [320..512)!
      for (size_t d = 64u; d < 256u; ++d) {
        CHECK(std::memcmp(&h0.layers[li].kHtd[base + d], &h64.layers[li].kHtd[base + d],
                          sizeof(float)) == 0);
      }
      for (size_t d = 320u; d < 512u; ++d) {
        CHECK(std::memcmp(&h0.layers[li].kHtd[base + d], &h64.layers[li].kHtd[base + d],
                          sizeof(float)) == 0);
      }
      for (size_t d = 0u; d < 64u; ++d) {
        if (h0.layers[li].kHtd[base + d] != h64.layers[li].kHtd[base + d]) rotatedChanged = true;
      }
    }
    CHECK(rotatedChanged);
  }

  // Test P_orig (captured_token_origin) in MKKV manifests + multi-page composition.
  TempDir tmp;
  const auto fa22 = readAll(conf / "positive/mkkv_v1_fa_plus_22_int4.mkkv");
  const auto mixed = readAll(conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
  writeAll(tmp.path / "fa22.mkkv", fa22);
  writeText(tmp.path / "fa22.manifest.json", R"({"captured_token_origin": 10})");
  writeAll(tmp.path / "mixed.mkkv", mixed);
  writeText(tmp.path / "mixed.manifest.json", R"({"captured_token_origin": 10})");

  Policy policy;
  policy.allowedDirs.push_back(tmp.path);

  PageSpec sZero;
  sZero.path = "fa22.mkkv";
  sZero.posOffset = 10u;
  auto hZero = loadAndHydrate(policy, bolt, std::vector<PageSpec>{sZero});
  CHECK(std::get<SparseMkkvHydration>(hZero).startPos == 10u);

  PageSpec sShiftLocal = sZero;
  sShiftLocal.posOffset = 14u;
  CHECK_THROWS_KIND(loadAndHydrate(policy, bolt, std::vector<PageSpec>{sShiftLocal}),
                    ErrorKind::Validation);

  PageSpec sNeg;
  sNeg.path = "mixed.mkkv";
  sNeg.posOffset = 2u;
  auto hNeg = loadAndHydrate(policy, bolt, std::vector<PageSpec>{sNeg});
  PageSpec sBase;
  sBase.path = "mixed.mkkv";
  sBase.posOffset = 10u;
  auto hBase = loadAndHydrate(policy, bolt, std::vector<PageSpec>{sBase});
  CHECK(std::get<SparseMkkvHydration>(hNeg).layers[0].kHtd !=
        std::get<SparseMkkvHydration>(hBase).layers[0].kHtd);
  CHECK(std::get<SparseMkkvHydration>(hNeg).layers[0].vHtd ==
        std::get<SparseMkkvHydration>(hBase).layers[0].vHtd);

  TargetSpec kNormPost = bolt;
  kNormPost.hasKNormAfterRope = true;
  CHECK_THROWS_KIND(loadAndHydrate(policy, kNormPost, std::vector<PageSpec>{sNeg}),
                    ErrorKind::Validation);

  PageSpec p1;
  p1.path = "mixed.mkkv";
  p1.posOffset = 0u;
  p1.tenantId = "tenant-a";
  PageSpec p2;
  p2.path = "mixed.mkkv";
  p2.tenantId = "tenant-a";
  auto hTwo = loadAndHydrate(policy, bolt, std::vector<PageSpec>{p1, p2});
  CHECK(std::get<SparseMkkvHydration>(hTwo).totalTokens == 8u);

  PageSpec pGap = p2;
  pGap.posOffset = 12u;
  CHECK_THROWS_KIND(loadAndHydrate(policy, bolt, std::vector<PageSpec>{p1, pGap}),
                    ErrorKind::Validation);

  PageSpec pCrossTenant = p2;
  pCrossTenant.tenantId = "tenant-b";
  CHECK_THROWS_KIND(loadAndHydrate(policy, bolt, std::vector<PageSpec>{p1, pCrossTenant}),
                    ErrorKind::Security);
}

void testSecurityManifestAndHybridProvenance(const std::filesystem::path &conf,
                                             const JVal &vectors) {
  // 1. Disabled by default fails closed with ErrorKind::Disabled (zero disk I/O).
  Policy disabled;
  PageSpec anySpec;
  anySpec.path = "nonexistent.mkkv";
  CHECK_THROWS_KIND(loadAndHydrate(disabled, TargetSpec::boltE4b(), std::vector<PageSpec>{anySpec}),
                    ErrorKind::Disabled);

  // 2. Bound security bundle + model-dir mindfall_base_fingerprint.json auto-load.
  const JVal &bb = vectors.at("security").at("bound_bundle");
  Policy boundPolicy;
  boundPolicy.allowedDirs.push_back(conf);
  const std::string bundleKey = bb.at("hmac_key_utf8").str();
  boundPolicy.hmacKey.assign(bundleKey.begin(), bundleKey.end());
  boundPolicy.requireManifest = true;
  boundPolicy.requireChecksum = true;
  boundPolicy.requireSystemPromptSha256 = true;
  boundPolicy.requireBaseFingerprint = true;
  CHECK(boundPolicy.loadModelDirBaseFingerprint(conf / "security"));
  CHECK(boundPolicy.expectedBaseFingerprint == bb.at("expected_vo_basis_sha256").str());
  CHECK(boundPolicy.expectedIsOscarRvFolded.has_value() && *boundPolicy.expectedIsOscarRvFolded);

  const std::string sysSha = bb.at("expected_system_prompt_sha256").str();
  PageSpec boundSpec;
  boundSpec.path = bb.at("page_path").str();
  boundSpec.expectedCrc32 = bb.at("expected_crc32").u32();
  boundSpec.expectedSha256 = bb.at("expected_page_sha256").str();
  auto hBound = loadAndHydrate(boundPolicy, TargetSpec::boltE4b(),
                               std::vector<PageSpec>{boundSpec}, sysSha);
  CHECK(std::get<SparseMkkvHydration>(hBound).totalTokens == 4u);

  // [P0-3] Pretty-printed & reordered manifest HMAC verifies cleanly; duplicate keys, unknown keys,
  // unbound HMAC manifests, and >4 MiB manifests ALL fail closed!
  TempDir secTmp;
  writeAll(secTmp.path / "page.mkkv", readAll(conf / "security/bound_page.mkkv"));
  writeAll(secTmp.path / "page.raw", readAll(conf / "security/bound_page.raw"));

  // Pretty-print bound_page.manifest.json and confirm canonical HMAC verification succeeds!
  {
    const auto rawBoundMan = readAll(conf / "security/bound_page.manifest.json");
    std::string pretty;
    for (uint8_t b : rawBoundMan) {
      pretty.push_back(static_cast<char>(b));
      if (b == ',' || b == '{') pretty += "\n  ";
    }
    writeText(secTmp.path / "pretty.manifest.json", pretty);
    Policy p = boundPolicy;
    p.allowedDirs = {secTmp.path};
    PageSpec ps;
    ps.path = "page.mkkv";
    ps.manifestPath = "pretty.manifest.json";
    ps.rawPath = "page.raw";
    auto hPretty = loadAndHydrate(p, TargetSpec::boltE4b(), std::vector<PageSpec>{ps}, sysSha);
    CHECK(std::get<SparseMkkvHydration>(hPretty).totalTokens == 4u);
  }

  // Conformance negative security manifests: duplicate key, \uXXXX escaped duplicate key,
  // unknown top-level key, unbound HMAC manifest, >4 MiB manifest.
  if (std::filesystem::exists(conf / "security/duplicate_key_manifest.json")) {
    Policy p;
    p.allowedDirs.push_back(conf);
    const std::string gkey = "mindfall-hmac-golden-key";
    p.hmacKey.assign(gkey.begin(), gkey.end());
    PageSpec dupSpec;
    dupSpec.path = "security/bound_page.mkkv";
    dupSpec.manifestPath = "security/duplicate_key_manifest.json";
    dupSpec.rawPath = "security/bound_page.raw";
    CHECK_THROWS_KIND(loadAndHydrate(p, TargetSpec::boltE4b(), std::vector<PageSpec>{dupSpec}),
                      ErrorKind::Security);
  }
  if (std::filesystem::exists(conf / "security/unknown_field_manifest.json")) {
    Policy p;
    p.allowedDirs.push_back(conf);
    const std::string gkey = "mindfall-hmac-golden-key";
    p.hmacKey.assign(gkey.begin(), gkey.end());
    PageSpec unkSpec;
    unkSpec.path = "security/bound_page.mkkv";
    unkSpec.manifestPath = "security/unknown_field_manifest.json";
    unkSpec.rawPath = "security/bound_page.raw";
    CHECK_THROWS_KIND(loadAndHydrate(p, TargetSpec::boltE4b(), std::vector<PageSpec>{unkSpec}),
                      ErrorKind::Security);
  }
  if (std::filesystem::exists(conf / "security/unbound_hmac_manifest.json")) {
    Policy p;
    p.allowedDirs.push_back(conf);
    p.hmacKey.assign(bundleKey.begin(), bundleKey.end());
    PageSpec unbSpec;
    unbSpec.path = "security/bound_page.mkkv";
    unbSpec.manifestPath = "security/unbound_hmac_manifest.json";
    unbSpec.rawPath = "security/bound_page.raw";
    CHECK_THROWS_KIND(loadAndHydrate(p, TargetSpec::boltE4b(), std::vector<PageSpec>{unbSpec}),
                      ErrorKind::Security);
  }

  // \uXXXX-escaped duplicate key, unsigned top-level alias, and >4 MiB manifest fail closed!
  writeText(secTmp.path / "esc_dup.manifest.json",
            R"({"memory_id":1,"\u006demory_id":2})");
  writeText(secTmp.path / "alias.manifest.json",
            R"({"vo_basis_sha256":"19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420"})");
  {
    std::string huge = R"({"payload_reference":")";
    huge.append(4u * 1024u * 1024u + 16u, 'a');
    huge += R"("})";
    writeText(secTmp.path / "huge.manifest.json", huge);
  }
  Policy plainSecTmp;
  plainSecTmp.allowedDirs.push_back(secTmp.path);
  for (const char *badMan : {"esc_dup.manifest.json", "alias.manifest.json"}) {
    PageSpec bs;
    bs.path = "page.mkkv";
    bs.manifestPath = badMan;
    CHECK_THROWS_KIND(loadAndHydrate(plainSecTmp, TargetSpec::boltE4b(), std::vector<PageSpec>{bs}),
                      ErrorKind::Security);
  }
  {
    PageSpec hugeSpec;
    hugeSpec.path = "page.mkkv";
    hugeSpec.manifestPath = "huge.manifest.json";
    CHECK_THROWS_KIND(
        loadAndHydrate(plainSecTmp, TargetSpec::boltE4b(), std::vector<PageSpec>{hugeSpec}),
        ErrorKind::Validation);
  }

  // [P0-4] Hybrid captured_token_origin != 0 + 4 hybrid envelope fingerprints (MHSP & CHSP)!
  {
    writeAll(secTmp.path / "h.mhsp", readAll(conf / "positive/mhsp_v1.mhsp"));
    writeAll(secTmp.path / "c.chsp", readAll(conf / "positive/chsp_v1.chsp"));
    writeText(secTmp.path / "nonzero_origin.manifest.json", R"({"captured_token_origin": 7})");
    writeText(secTmp.path / "zero_origin.manifest.json", R"({"captured_token_origin": 0})");

    mk_mhsp_page_t mp{};
    const auto mraw = readAll(conf / "positive/mhsp_v1.mhsp");
    CHECK(mk_mhsp_decode(mraw.data(), mraw.size(), &mp) == MK_OK);
    const TargetSpec mTarget = TargetSpec::fromMhspPage(mp);
    const std::string mModel = hex32(mp.envelope.model_fingerprint);
    const std::string mTok = hex32(mp.envelope.tokenizer_fingerprint);
    const std::string mAdp = hex32(mp.envelope.adapter_fingerprint);
    const std::string mPre = hex32(mp.envelope.prefix_token_sha256);
    mk_mhsp_page_free(&mp);

    mk_chsp_page_t cp{};
    const auto craw = readAll(conf / "positive/chsp_v1.chsp");
    CHECK(mk_chsp_decode(craw.data(), craw.size(), &cp) == MK_OK);
    const TargetSpec cTarget = TargetSpec::fromChspPage(cp);
    mk_chsp_page_free(&cp);

    PageSpec mBadOrigin;
    mBadOrigin.path = "h.mhsp";
    mBadOrigin.manifestPath = "nonzero_origin.manifest.json";
    CHECK_THROWS_KIND(loadAndHydrate(plainSecTmp, mTarget, std::vector<PageSpec>{mBadOrigin}),
                      ErrorKind::Security);

    PageSpec cBadOrigin;
    cBadOrigin.path = "c.chsp";
    cBadOrigin.manifestPath = "nonzero_origin.manifest.json";
    CHECK_THROWS_KIND(loadAndHydrate(plainSecTmp, cTarget, std::vector<PageSpec>{cBadOrigin}),
                      ErrorKind::Security);

    // captured_token_origin=0 passes on MHSP & CHSP
    PageSpec mOkOrigin;
    mOkOrigin.path = "h.mhsp";
    mOkOrigin.manifestPath = "zero_origin.manifest.json";
    CHECK(std::holds_alternative<Qwen4MhspHydration>(
        loadAndHydrate(plainSecTmp, mTarget, std::vector<PageSpec>{mOkOrigin})));

    // Each of the 4 envelope digests fails closed on mismatch!
    const std::string wrongHex(64u, 'f');
    const std::string altHex = (mAdp == wrongHex) ? std::string(64u, '0') : wrongHex;
    Policy badM = plainSecTmp;
    badM.expectedModelFingerprint = wrongHex;
    CHECK_THROWS_KIND(loadAndHydrate(badM, mTarget, std::vector<PageSpec>{mOkOrigin}), ErrorKind::Security);

    Policy badT = plainSecTmp;
    badT.expectedTokenizerFingerprint = wrongHex;
    CHECK_THROWS_KIND(loadAndHydrate(badT, mTarget, std::vector<PageSpec>{mOkOrigin}), ErrorKind::Security);

    Policy badA = plainSecTmp;
    badA.expectedAdapterFingerprint = altHex;
    CHECK_THROWS_KIND(loadAndHydrate(badA, mTarget, std::vector<PageSpec>{mOkOrigin}), ErrorKind::Security);

    Policy badP = plainSecTmp;
    badP.expectedPrefixTokenSha256 = wrongHex;
    CHECK_THROWS_KIND(loadAndHydrate(badP, mTarget, std::vector<PageSpec>{mOkOrigin}), ErrorKind::Security);

    // All 4 matching succeeds!
    Policy all4 = plainSecTmp;
    all4.expectedModelFingerprint = mModel;
    all4.expectedTokenizerFingerprint = mTok;
    all4.expectedAdapterFingerprint = mAdp;
    all4.expectedPrefixTokenSha256 = mPre;
    CHECK(std::holds_alternative<Qwen4MhspHydration>(
        loadAndHydrate(all4, mTarget, std::vector<PageSpec>{mOkOrigin})));
  }

  // Standard negative security checks (corrupt CRC, wrong HMAC, sys mismatch, fp mismatch, oscar mismatch, missing .raw).
  PageSpec badCrc;
  badCrc.path = "negative/mkkv_corrupt_crc32.mkkv";
  badCrc.expectedCrc32 = bb.at("expected_crc32").u32();
  Policy plainPolicy;
  plainPolicy.allowedDirs.push_back(conf);
  CHECK_THROWS_KIND(loadAndHydrate(plainPolicy, TargetSpec::boltE4b(), std::vector<PageSpec>{badCrc}),
                    ErrorKind::Security);

  Policy badHmacPolicy = boundPolicy;
  const std::string wrongKey = "wrong-hmac-key";
  badHmacPolicy.hmacKey.assign(wrongKey.begin(), wrongKey.end());
  CHECK_THROWS_KIND(
      loadAndHydrate(badHmacPolicy, TargetSpec::boltE4b(), std::vector<PageSpec>{boundSpec}, sysSha),
      ErrorKind::Security);

  CHECK_THROWS_KIND(
      loadAndHydrate(boundPolicy, TargetSpec::boltE4b(), std::vector<PageSpec>{boundSpec},
                     std::string(64u, '0')),
      ErrorKind::Security);

  Policy badFpPolicy = boundPolicy;
  badFpPolicy.expectedBaseFingerprint = std::string(64u, 'f');
  CHECK_THROWS_KIND(
      loadAndHydrate(badFpPolicy, TargetSpec::boltE4b(), std::vector<PageSpec>{boundSpec}, sysSha),
      ErrorKind::Security);

  Policy badOscarPolicy = boundPolicy;
  badOscarPolicy.expectedIsOscarRvFolded = false;
  CHECK_THROWS_KIND(
      loadAndHydrate(badOscarPolicy, TargetSpec::boltE4b(), std::vector<PageSpec>{boundSpec}, sysSha),
      ErrorKind::Security);

  // Missing .raw sidecar & manifest-less provenance bypass
  writeAll(secTmp.path / "bare.mkkv", readAll(conf / "security/bound_page.mkkv"));
  Policy provPolicy;
  provPolicy.allowedDirs.push_back(secTmp.path);
  provPolicy.expectedSystemPromptSha256 = sysSha;
  PageSpec bareSpec;
  bareSpec.path = "bare.mkkv";
  CHECK_THROWS_KIND(
      loadAndHydrate(provPolicy, TargetSpec::boltE4b(), std::vector<PageSpec>{bareSpec}, sysSha),
      ErrorKind::Security);

  writeAll(secTmp.path / "noraw.mkkv", readAll(conf / "security/bound_page.mkkv"));
  writeAll(secTmp.path / "noraw.manifest.json", readAll(conf / "security/bound_page.manifest.json"));
  PageSpec noRawSpec;
  noRawSpec.path = "noraw.mkkv";
  CHECK_THROWS_KIND(
      loadAndHydrate(plainSecTmp, TargetSpec::boltE4b(), std::vector<PageSpec>{noRawSpec}, sysSha),
      ErrorKind::Security);

  // POSIX confinement: traversal, outside absolute, symlink, dir symlink, symlink manifest, NUL, FIFO.
  TempDir outside;
  writeAll(outside.path / "secret.mkkv", readAll(conf / "positive/mkkv_v1_bf16.mkkv"));
  writeText(outside.path / "secret.manifest.json", R"({"captured_token_origin": 0})");

  std::filesystem::create_symlink(outside.path / "secret.mkkv", secTmp.path / "link.mkkv");
  std::filesystem::create_symlink(outside.path, secTmp.path / "dirlink");
  writeAll(secTmp.path / "manlink.mkkv", readAll(conf / "positive/mkkv_v1_bf16.mkkv"));
  std::filesystem::create_symlink(outside.path / "secret.manifest.json",
                                  secTmp.path / "manlink.manifest.json");
  const auto fifoPath = secTmp.path / "pipe.mkkv";
  CHECK(::mkfifo(fifoPath.c_str(), 0600) == 0);

  const std::vector<std::string> hostilePaths = {
      "../secret.mkkv",
      (outside.path / "secret.mkkv").string(),
      "link.mkkv",
      "dirlink/secret.mkkv",
      "manlink.mkkv",
      "pipe.mkkv",
      std::string("bare.mkkv\0extra", 15),
  };
  for (const auto &hp : hostilePaths) {
    PageSpec hs;
    hs.path = hp;
    CHECK_THROWS_KIND(
        loadAndHydrate(plainSecTmp, TargetSpec::boltE4b(), std::vector<PageSpec>{hs}),
        ErrorKind::Security);
  }
}

void testMhspHelpersAndNarrowing(const std::filesystem::path &conf) {
  const uint32_t idxHd = 4u;
  std::vector<float> ring(MK_MHSP_INDEXER_RING_ENTRIES * idxHd, 0.0f);
  for (size_t s = 0; s < MK_MHSP_INDEXER_RING_ENTRIES; ++s) {
    for (uint32_t d = 0; d < idxHd; ++d) ring[s * idxHd + d] = static_cast<float>(s * 100u + d);
  }
  auto tail10 = extractMhspRawIndexTail(ring, 10u, 4u, idxHd);
  CHECK(tail10.size() == 2u * idxHd);
  CHECK(tail10[0] == 800.0f && tail10[4] == 900.0f);

  auto tail65 = extractMhspRawIndexTail(ring, 65u, 4u, idxHd);
  CHECK(tail65.size() == 1u * idxHd);
  CHECK(tail65[0] == 0.0f && tail65[3] == 3.0f);

  const std::vector<int32_t> shortHist{42};
  auto padded = trailingPleTokenHistory(shortHist, 4u, 248044);
  CHECK((padded == std::vector<int64_t>{248044, 248044, 42}));
  const std::vector<int32_t> longHist{10, 20, 30, 40, 50};
  auto trimmed = trailingPleTokenHistory(longHist, 3u, 248044);
  CHECK((trimmed == std::vector<int64_t>{40, 50}));

  // Partial-presence MHSP layer fails closed!
  TempDir partialTmp;
  auto mhspBytes = readAll(conf / "positive/mhsp_v1.mhsp");
  mk_mhsp_page_t page{};
  CHECK(mk_mhsp_decode(mhspBytes.data(), mhspBytes.size(), &page) == MK_OK);
  const TargetSpec mhspTarget = TargetSpec::fromMhspPage(page);
  const size_t tableOff = MK_HYBRID_ENVELOPE_BYTES + MK_MHSP_FIXED_HEADER_BYTES;
  const size_t payloadOff = tableOff + page.n_layer_rows * MK_MHSP_LAYER_ROW_BYTES;
  size_t curOff = payloadOff;
  bool patched = false;
  for (size_t i = 0; i < page.n_layer_rows; ++i) {
    const auto &l = page.layers[i];
    const size_t rowOff = tableOff + i * MK_MHSP_LAYER_ROW_BYTES;
    if (l.row.layer_type == MK_MHSP_LAYER_TYPE_QSA || l.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
      if (l.row.presence & MK_MHSP_PRESENCE_KV) curOff += l.kv_bytes_len * 2u;
      if (l.row.presence & MK_MHSP_PRESENCE_INDEXER) {
        curOff += (l.indexer_ring_len + l.indexer_pooled_len) * sizeof(float);
      }
    } else if (l.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
      CHECK((l.row.presence & MK_MHSP_PRESENCE_CONV) != 0u);
      const size_t convBytes = l.gdn_conv_len * sizeof(float);
      std::vector<uint8_t> partialBlob = mhspBytes;
      partialBlob[rowOff + 3u] = static_cast<uint8_t>(l.row.presence & ~MK_MHSP_PRESENCE_CONV);
      partialBlob.erase(partialBlob.begin() + static_cast<std::ptrdiff_t>(curOff),
                        partialBlob.begin() + static_cast<std::ptrdiff_t>(curOff + convBytes));
      // Update payload_bytes at envelope offset 12..16 so mk_mhsp_decode passes framing and reaches hydration!
      const uint32_t newPayloadLen = static_cast<uint32_t>(partialBlob.size() - payloadOff);
      partialBlob[12] = static_cast<uint8_t>(newPayloadLen & 0xFFu);
      partialBlob[13] = static_cast<uint8_t>((newPayloadLen >> 8u) & 0xFFu);
      partialBlob[14] = static_cast<uint8_t>((newPayloadLen >> 16u) & 0xFFu);
      partialBlob[15] = static_cast<uint8_t>((newPayloadLen >> 24u) & 0xFFu);
      writeAll(partialTmp.path / "partial_gdn.mhsp", partialBlob);
      Policy pPol;
      pPol.allowedDirs.push_back(partialTmp.path);
      PageSpec pSpec;
      pSpec.path = "partial_gdn.mhsp";
      CHECK_THROWS_KIND(loadAndHydrate(pPol, mhspTarget, std::vector<PageSpec>{pSpec}),
                        ErrorKind::Validation);
      patched = true;
      break;
    }
  }
  CHECK(patched);
  mk_mhsp_page_free(&page);

  const std::vector<float> goodVals{-1.5f, 0.0f, 3.25f, 65504.0f};
  CHECK(narrowF32Checked(goodVals, true).size() == 4u);
  CHECK(narrowF32Checked(goodVals, false).size() == 4u);
  CHECK_THROWS_KIND(narrowF32Checked(std::vector<float>{70000.0f}, true), ErrorKind::Validation);
  CHECK(narrowF32Checked(std::vector<float>{70000.0f}, false).size() == 1u);
  CHECK_THROWS_KIND(narrowF32Checked(std::vector<float>{std::numeric_limits<float>::quiet_NaN()}, true),
                    ErrorKind::Validation);
  CHECK_THROWS_KIND(narrowF32Checked(std::vector<float>{std::numeric_limits<float>::infinity()}, false),
                    ErrorKind::Validation);
}

void testArchitectureAndRuntimeMatrix(const std::filesystem::path &conf) {
  Policy policy;
  policy.allowedDirs.push_back(conf);

  PageSpec mkkvSpec;
  mkkvSpec.path = "positive/mkkv_v2_mixed_l23q8_restq4.mkkv";
  PageSpec mhspSpec;
  mhspSpec.path = "positive/mhsp_v2_int8_g32.mhsp";
  PageSpec chspSpec;
  chspSpec.path = "positive/chsp_v2_int8_g32.chsp";

  const TargetSpec qwen4 = TargetSpec::qwen4_35b();
  const TargetSpec flashNext = TargetSpec::qwen3_8FlashNext();
  const TargetSpec muse = TargetSpec::museGlimmer();
  const TargetSpec bolt = TargetSpec::boltE4b();
  const TargetSpec flint = TargetSpec::unsupported("Flint");
  const TargetSpec inkling = TargetSpec::unsupported("Inkling-2-Mini");

  for (const TargetSpec &t : {qwen4, flashNext, muse, bolt, flint, inkling}) {
    CHECK_THROWS_KIND(loadAndHydrate(policy, t, std::vector<PageSpec>{chspSpec}),
                      ErrorKind::UnsupportedArchitecture);
  }
  for (const TargetSpec &t : {muse, bolt, flint, inkling}) {
    CHECK_THROWS_KIND(loadAndHydrate(policy, t, std::vector<PageSpec>{mhspSpec}),
                      ErrorKind::UnsupportedArchitecture);
  }
  for (const TargetSpec &t : {qwen4, flashNext, flint, inkling}) {
    CHECK_THROWS_KIND(loadAndHydrate(policy, t, std::vector<PageSpec>{mkkvSpec}),
                      ErrorKind::UnsupportedArchitecture);
  }

  CHECK_THROWS_KIND(
      loadAndHydrate(policy, TargetSpec::boltE4b(KvFormatHint::Nvfp4), std::vector<PageSpec>{mkkvSpec}),
      ErrorKind::UnsupportedRuntime);
  CHECK_THROWS_KIND(
      loadAndHydrate(policy, TargetSpec::boltE4b(KvFormatHint::Q4), std::vector<PageSpec>{mkkvSpec}),
      ErrorKind::UnsupportedRuntime);

  const auto mhspRaw = readAll(conf / mhspSpec.path);
  mk_mhsp_page_t page{};
  CHECK(mk_mhsp_decode(mhspRaw.data(), mhspRaw.size(), &page) == MK_OK);
  const TargetSpec mhspBf16State =
      TargetSpec::fromMhspPage(page, KvFormatHint::BFloat16, StateFormatHint::BFloat16);
  mk_mhsp_page_free(&page);
  CHECK_THROWS_KIND(loadAndHydrate(policy, mhspBf16State, std::vector<PageSpec>{mhspSpec}),
                    ErrorKind::UnsupportedRuntime);

  CHECK_THROWS_KIND(loadAndHydrate(policy, qwen4, std::vector<PageSpec>{mhspSpec, mhspSpec}),
                    ErrorKind::InvalidRequest);
  PageSpec mhspOff = mhspSpec;
  mhspOff.posOffset = 4u;
  CHECK_THROWS_KIND(loadAndHydrate(policy, qwen4, std::vector<PageSpec>{mhspOff}),
                    ErrorKind::Validation);
}

void testDFlash2PrefixGuardPoolAndIsolation(const std::filesystem::path &conf,
                                            const JVal &vectors) {
  Policy policy;
  policy.allowedDirs.push_back(conf);

  PageSpec mkkvSpec;
  mkkvSpec.path = "positive/mkkv_v2_mixed_l23q8_restq4.mkkv";
  mkkvSpec.tenantId = "tenant-alpha";
  auto hMkkv = loadAndHydrate(policy, TargetSpec::boltE4b(), std::vector<PageSpec>{mkkvSpec});
  const auto &mkkv = std::get<SparseMkkvHydration>(hMkkv);

  eng::SplashMongrelKvPool pool;
  pool.injectSparse(TargetSpec::boltE4b(), mkkv);
  CHECK(pool.layers().size() == 24u);
  CHECK(pool.guard().injectedPrefixTokens() == 4u);
  CHECK(pool.guard().committedTokens() == 4u);

  // [P2] Regression: startPos + totalTokens u32 overflow fails closed!
  SparseMkkvHydration overflowPlan = mkkv;
  overflowPlan.startPos = std::numeric_limits<uint32_t>::max() - 1u;
  overflowPlan.totalTokens = 4u;
  CHECK_THROWS_KIND(pool.injectSparse(TargetSpec::boltE4b(), overflowPlan), ErrorKind::Validation);

  for (uint16_t lid = 0; lid < 24u; ++lid) {
    const auto &slot = pool.layers()[lid];
    if (mk_mkkv_is_global_layer(lid)) {
      CHECK(slot.isGlobal && slot.populatedTokens == 4u);
      CHECK(!slot.basePages.empty() && !slot.k.empty() && !slot.v.empty());
    } else {
      CHECK(!slot.isGlobal && slot.populatedTokens == 0u);
      CHECK(slot.windowPages.size() == 1u && slot.windowPages[0] == splash::kv::kAbsentPage);
      CHECK(slot.k.empty() && slot.v.empty());
    }
  }
  const std::vector<float> savedLayer5K = pool.layers()[5].k;

  const auto plan = pool.guard().planSuffixDraftContext(12u);
  CHECK(plan.replayBegin == 4u && plan.replayEnd == 16u && !plan.restoresDraftState);
  CHECK(!plan.captureSpans.empty() && plan.captureSpans[0].resetDraftState);

  CHECK_THROWS_KIND(pool.appendSuffixToken(0u, 1.0f), ErrorKind::Validation);
  CHECK_THROWS_KIND(pool.appendSuffixToken(3u, 1.0f), ErrorKind::Validation);
  pool.appendSuffixToken(4u, 11.0f);
  pool.appendSuffixToken(5u, 22.0f);
  CHECK(pool.guard().committedTokens() == 6u);

  pool.rollbackTo(0u);
  CHECK(pool.guard().committedTokens() == 4u);
  CHECK(pool.layers()[5].k == savedLayer5K);

  // MHSP injection + [P2] full finiteness validation across all MHSP tensors!
  const auto mhspRaw = readAll(conf / "positive/mhsp_v2_int8_g32.mhsp");
  mk_mhsp_page_t mhspRawPage{};
  CHECK(mk_mhsp_decode(mhspRaw.data(), mhspRaw.size(), &mhspRawPage) == MK_OK);
  const TargetSpec mhspTarget = TargetSpec::fromMhspPage(mhspRawPage);
  mk_mhsp_page_free(&mhspRawPage);
  PageSpec mhspSpec;
  mhspSpec.path = "positive/mhsp_v2_int8_g32.mhsp";
  auto hMhsp = loadAndHydrate(policy, mhspTarget, std::vector<PageSpec>{mhspSpec});
  const auto &mhsp = std::get<Qwen4MhspHydration>(hMhsp);
  eng::SplashMongrelKvPool mhspPool;
  mhspPool.injectMhsp(mhsp);
  CHECK(mhspPool.guard().injectedPrefixTokens() == 4u);
  CHECK(mhspPool.mhspState().has_value());
  {
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    auto badQsaK = mhsp;
    badQsaK.qsaLayers[0].kHtd[0] = nanVal;
    CHECK_THROWS_KIND(mhspPool.injectMhsp(badQsaK), ErrorKind::Validation);
    auto badGdnConv = mhsp;
    badGdnConv.gdnLayers[0].convState[0] = nanVal;
    CHECK_THROWS_KIND(mhspPool.injectMhsp(badGdnConv), ErrorKind::Validation);
    auto badPle = mhsp;
    badPle.pleConv[0] = nanVal;
    CHECK_THROWS_KIND(mhspPool.injectMhsp(badPle), ErrorKind::Validation);
    auto badNextn = mhsp;
    badNextn.lastHNextn[0] = nanVal;
    CHECK_THROWS_KIND(mhspPool.injectMhsp(badNextn), ErrorKind::Validation);
  }
  const auto savedGdn = mhspPool.mhspState()->gdnLayers[0].recurrentState;
  mhspPool.appendSuffixToken(4u, 7.0f);
  mhspPool.rollbackTo(1u);
  CHECK(mhspPool.guard().committedTokens() == 4u);
  CHECK(mhspPool.mhspState()->gdnLayers[0].recurrentState == savedGdn);
  mhspPool.scrub();
  CHECK(!mhspPool.mhspState().has_value());

  // CHSP injection + [P2] full finiteness validation across all CHSP tensors!
  const auto chspRaw = readAll(conf / "positive/chsp_v2_int8_g32.chsp");
  mk_chsp_page_t chspRawPage{};
  CHECK(mk_chsp_decode(chspRaw.data(), chspRaw.size(), &chspRawPage) == MK_OK);
  const TargetSpec chspTarget = TargetSpec::fromChspPage(chspRawPage);
  mk_chsp_page_free(&chspRawPage);
  PageSpec chspSpec;
  chspSpec.path = "positive/chsp_v2_int8_g32.chsp";
  auto hChsp = loadAndHydrate(policy, chspTarget, std::vector<PageSpec>{chspSpec});
  const auto &chsp = std::get<CascadeChspHydration>(hChsp);
  eng::SplashMongrelKvPool chspPool;
  chspPool.injectChsp(chsp);
  CHECK(chspPool.guard().injectedPrefixTokens() == 4u);
  CHECK(chspPool.chspState().has_value());
  {
    const float infVal = std::numeric_limits<float>::infinity();
    auto badConv = chsp;
    badConv.mambaLayers[0].convState[0] = infVal;
    CHECK_THROWS_KIND(chspPool.injectChsp(badConv), ErrorKind::Validation);
    auto badAttn = chsp;
    badAttn.attnLayers[0].vHtd[0] = infVal;
    CHECK_THROWS_KIND(chspPool.injectChsp(badAttn), ErrorKind::Validation);
    auto badLh = chsp;
    badLh.lastHidden[0] = infVal;
    CHECK_THROWS_KIND(chspPool.injectChsp(badLh), ErrorKind::Validation);
  }
  const auto savedSsm = chspPool.chspState()->mambaLayers[0].ssmState;
  chspPool.appendSuffixToken(4u, 9.0f);
  chspPool.rollbackTo(0u);
  CHECK(chspPool.guard().committedTokens() == 4u);
  CHECK(chspPool.chspState()->mambaLayers[0].ssmState == savedSsm);
  chspPool.scrub();
  CHECK(!chspPool.chspState().has_value());

  eng::MongrelKvPrefixGuard g(16u);
  g.commitSuffixPrefill(10u);
  CHECK(g.committedTokens() == 26u);
  CHECK(g.applyVerifyCycle(8u, 3u) == 30u);
  CHECK(g.applyVerifyCycle(8u, 0u) == 31u);
  CHECK(g.clampRollbackPosition(5u) == 16u);
  CHECK(g.clampRollbackPosition(20u) == 16u);
  CHECK_THROWS_KIND(g.applyVerifyCycle(4u, 5u), ErrorKind::Validation);

  pool.scrub();
  CHECK(pool.layers().empty() && pool.guard().injectedPrefixTokens() == 0u);

  // [P1-3] Exact normative §5 cross-language isolation salt golden vector + embedded NUL rejection!
  CHECK(escapeStandardCacheSalt("normal-key") == "normal-key");
  CHECK(escapeStandardCacheSalt("mongrelkv:deadbeef") == "standard:mongrelkv:deadbeef");
  CHECK(escapeStandardCacheSalt("MONGRELKV:DEADBEEF") == "standard:MONGRELKV:DEADBEEF");

  if (vectors.at("security").has("cache_salt_golden")) {
    const JVal &csg = vectors.at("security").at("cache_salt_golden");
    std::vector<std::string> shas;
    for (const JVal &s : csg.at("page_sha256s").arr()) shas.push_back(s.str());
    const auto tok = computeIsolationToken(
        csg.at("tenant_id").str(), shas, csg.at("system_prompt_sha256").str(),
        csg.at("base_fingerprint").str(), csg.at("pos_offset").u32());
    CHECK(tok.isolationKey == csg.at("expected_salt").str());
    // Exact LE 128-bit CacheSalt from first 16 bytes of SHA-256 hex!
    const std::string hexPart = tok.isolationKey.substr(std::strlen("mongrelkv:"));
    uint8_t digest[MK_SHA256_BYTES];
    CHECK(mk_hex_decode_32(hexPart.c_str(), digest) == MK_OK);
    uint64_t expLo = 0u, expHi = 0u;
    for (size_t i = 0; i < 8u; ++i) {
      expLo |= uint64_t{digest[i]} << (i * 8u);
      expHi |= uint64_t{digest[i + 8u]} << (i * 8u);
    }
    CHECK(tok.saltLo == expLo && tok.saltHi == expHi);
  }
  const std::vector<std::string> shas{"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"};
  CHECK_THROWS_KIND(
      computeIsolationToken(std::string_view("bad\0tenant", 10), shas, "sys1", "fp1", 0u),
      ErrorKind::Security);
  CHECK_THROWS_KIND(
      computeIsolationToken("tenant-a", shas, std::string_view("sys\0bad", 7), "fp1", 0u),
      ErrorKind::Security);
  CHECK_THROWS_KIND(
      computeIsolationToken("tenant-a", shas, "sys1", std::string_view("fp\0bad", 6), 0u),
      ErrorKind::Security);
  const std::vector<std::string> badShas{std::string("aa\0bb", 5)};
  CHECK_THROWS_KIND(computeIsolationToken("tenant-a", badShas, "sys1", "fp1", 0u),
                    ErrorKind::Security);
  CHECK_THROWS_KIND(escapeStandardCacheSalt(std::string_view("bad\0salt", 8)),
                    ErrorKind::Security);

  const auto tA = computeIsolationToken("tenant-a", shas, "sys1", "fp1", 0u);
  const auto tB = computeIsolationToken("tenant-b", shas, "sys1", "fp1", 0u);
  const auto tPos = computeIsolationToken("tenant-a", shas, "sys1", "fp1", 8u);
  const auto tSys = computeIsolationToken("tenant-a", shas, "sys2", "fp1", 0u);
  CHECK(tA.isolationKey != tB.isolationKey);
  CHECK(tA.isolationKey != tPos.isolationKey);
  CHECK(tA.isolationKey != tSys.isolationKey);
  CHECK(eng::toCacheSalt(tA) != eng::toCacheSalt(tB));
  CHECK(tA.bypassPrefixCache && tA.skipCachePublish && tA.skipDiskTier);
}

void testStandaloneUnitChecks() {
  const uint32_t idxHd = 4u;
  std::vector<float> ring(MK_MHSP_INDEXER_RING_ENTRIES * idxHd, 0.0f);
  for (size_t s = 0; s < MK_MHSP_INDEXER_RING_ENTRIES; ++s) {
    for (uint32_t d = 0; d < idxHd; ++d) ring[s * idxHd + d] = static_cast<float>(s * 100u + d);
  }
  const auto tail10 = extractMhspRawIndexTail(ring, 10u, 4u, idxHd);
  CHECK(tail10.size() == 2u * idxHd);
  CHECK(tail10[0] == 800.0f && tail10[4] == 900.0f);

  const auto tail65 = extractMhspRawIndexTail(ring, 65u, 4u, idxHd);
  CHECK(tail65.size() == 1u * idxHd);
  CHECK(tail65[0] == 0.0f && tail65[3] == 3.0f);

  const std::vector<int32_t> shortHist{42};
  CHECK((trailingPleTokenHistory(shortHist, 4u, 248044) == std::vector<int64_t>{248044, 248044, 42}));
  const std::vector<int32_t> longHist{10, 20, 30, 40, 50};
  CHECK((trailingPleTokenHistory(longHist, 3u, 248044) == std::vector<int64_t>{40, 50}));

  const std::vector<float> goodVals{-1.5f, 0.0f, 3.25f, 65504.0f};
  CHECK(narrowF32Checked(goodVals, true).size() == 4u);
  CHECK(narrowF32Checked(goodVals, false).size() == 4u);
  CHECK_THROWS_KIND(narrowF32Checked(std::vector<float>{70000.0f}, true), ErrorKind::Validation);
  CHECK(narrowF32Checked(std::vector<float>{70000.0f}, false).size() == 1u);
  CHECK_THROWS_KIND(narrowF32Checked(std::vector<float>{std::numeric_limits<float>::quiet_NaN()}, true),
                    ErrorKind::Validation);
  CHECK_THROWS_KIND(narrowF32Checked(std::vector<float>{std::numeric_limits<float>::infinity()}, false),
                    ErrorKind::Validation);

  eng::MongrelKvPrefixGuard g(16u);
  const auto plan = g.planSuffixDraftContext(10u);
  CHECK(plan.replayBegin == 16u && plan.replayEnd == 26u && !plan.restoresDraftState);
  g.commitSuffixPrefill(10u);
  CHECK(g.committedTokens() == 26u);
  CHECK(g.applyVerifyCycle(8u, 3u) == 30u);
  CHECK(g.applyVerifyCycle(8u, 0u) == 31u);
  CHECK(g.clampRollbackPosition(5u) == 16u);
  CHECK(g.clampRollbackPosition(20u) == 16u);
  CHECK_THROWS_KIND(g.applyVerifyCycle(4u, 5u), ErrorKind::Validation);

  CHECK(escapeStandardCacheSalt("normal-key") == "normal-key");
  CHECK(escapeStandardCacheSalt("mongrelkv:deadbeef") == "standard:mongrelkv:deadbeef");
  CHECK(escapeStandardCacheSalt("MONGRELKV:DEADBEEF") == "standard:MONGRELKV:DEADBEEF");
  CHECK_THROWS_KIND(escapeStandardCacheSalt(std::string_view("bad\0salt", 8)),
                    ErrorKind::Security);

  const std::vector<std::string> shas{"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"};
  CHECK_THROWS_KIND(
      computeIsolationToken(std::string_view("bad\0tenant", 10), shas, "sys1", "fp1", 0u),
      ErrorKind::Security);
  const auto tA = computeIsolationToken("tenant-a", shas, "sys1", "fp1", 0u);
  const auto tB = computeIsolationToken("tenant-b", shas, "sys1", "fp1", 0u);
  CHECK(tA.isolationKey != tB.isolationKey);
  CHECK(eng::toCacheSalt(tA) != eng::toCacheSalt(tB));
  CHECK(tA.bypassPrefixCache && tA.skipCachePublish && tA.skipDiskTier);

  Policy disabledPolicy;
  PageSpec spec;
  spec.path = "missing.mkkv";
  CHECK_THROWS_KIND(loadAndHydrate(disabledPolicy, TargetSpec::boltE4b(), std::vector<PageSpec>{spec}),
                    ErrorKind::Disabled);
}

} // namespace

int main() {
  try {
    testStandaloneUnitChecks();

    const auto conf = conformanceDir();
    if (!std::filesystem::is_directory(conf)) {
      std::cout << "splash mongrelkv C++20 standalone unit tests: ALL PASS "
                   "(conformance dir not found, skipping external vectors: "
                << conf << ")\n";
      return 0;
    }
    const auto vBytes = readAll(conf / "vectors.json");
    const std::string vText(reinterpret_cast<const char *>(vBytes.data()), vBytes.size());
    const JVal vectors = MiniJsonParser(vText).parse();

    testAllPositiveVectors(conf, vectors);
    testAllNegativeVectors(conf, vectors);
    testRopeVectorsBoltPartialAndPOrig(conf, vectors);
    testSecurityManifestAndHybridProvenance(conf, vectors);
    testMhspHelpersAndNarrowing(conf);
    testArchitectureAndRuntimeMatrix(conf);
    testDFlash2PrefixGuardPoolAndIsolation(conf, vectors);
    std::cout << "splash mongrelkv C++20 conformance & DFlash2 guard tests: ALL PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}

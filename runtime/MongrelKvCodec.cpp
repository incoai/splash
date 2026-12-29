#define MONGRELKV_IMPLEMENTATION
#include "mongrelkv.h"

#include "MongrelKvCodec.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace splash::mongrelkv {
namespace {

constexpr size_t kMaxManifestBytes = 4u * 1024u * 1024u;
constexpr uint32_t kBoltGlobalRopeDim = 128u;
constexpr double kBoltGlobalRopeBase = 1'000'000.0;

template <typename T>
void scrubVector(std::vector<T> &vec) noexcept {
  if (!vec.empty()) secureZeroBytes(vec.data(), vec.size() * sizeof(T));
  vec.clear();
  vec.shrink_to_fit();
}

ErrorKind mapMkStatus(mk_status_t st) noexcept {
  switch (st) {
  case MK_ERR_SECURITY:
  case MK_ERR_HMAC_MISMATCH:
  case MK_ERR_DIGEST_MISMATCH:
  case MK_ERR_CRC_MISMATCH:
    return ErrorKind::Security;
  case MK_ERR_IO:
    return ErrorKind::Io;
  case MK_ERR_UNSUPPORTED:
    return ErrorKind::UnsupportedArchitecture;
  default:
    return ErrorKind::Validation;
  }
}

[[noreturn]] void throwMkError(mk_status_t st, std::string_view context) {
  throw Error(mapMkStatus(st), std::string(context) + ": " + mk_status_str(st));
}

std::string sha256HexOf(std::span<const uint8_t> bytes) {
  uint8_t digest[MK_SHA256_BYTES];
  mk_sha256(bytes.data(), bytes.size(), digest);
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_hex_encode(digest, MK_SHA256_BYTES, hex);
  return std::string(hex, MK_SHA256_HEX_LEN);
}

bool isValidHex64(std::string_view value) noexcept {
  if (value.size() != MK_SHA256_HEX_LEN) return false;
  uint8_t out[MK_SHA256_BYTES];
  return mk_hex_decode_32(std::string(value).c_str(), out) == MK_OK;
}

void requireValidHex64(std::string_view value, std::string_view label) {
  if (!isValidHex64(value)) {
    throw Error(ErrorKind::Security, std::string(label) + " must be 64 hexadecimal characters");
  }
}

void decodeHex64OrThrow(std::string_view value,
                        std::string_view label,
                        uint8_t out[MK_SHA256_BYTES]) {
  requireValidHex64(value, label);
  if (mk_hex_decode_32(std::string(value).c_str(), out) != MK_OK) {
    throw Error(ErrorKind::Security, std::string(label) + " must be 64 hexadecimal characters");
  }
}

std::string trimLowerAscii(std::string_view s) {
  size_t begin = 0u;
  size_t end = s.size();
  while (begin < end &&
         (s[begin] == ' ' || s[begin] == '\t' || s[begin] == '\r' || s[begin] == '\n')) {
    ++begin;
  }
  while (end > begin &&
         (s[end - 1u] == ' ' || s[end - 1u] == '\t' || s[end - 1u] == '\r' || s[end - 1u] == '\n')) {
    --end;
  }
  std::string out;
  out.reserve(end - begin);
  for (size_t i = begin; i < end; ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
  }
  return out;
}

std::string encodeJsonString(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2u);
  out.push_back('"');
  constexpr char kHex[] = "0123456789abcdef";
  for (unsigned char c : s) {
    switch (c) {
    case '"': out += "\\\""; break;
    case '\\': out += "\\\\"; break;
    case '\b': out += "\\b"; break;
    case '\f': out += "\\f"; break;
    case '\n': out += "\\n"; break;
    case '\r': out += "\\r"; break;
    case '\t': out += "\\t"; break;
    default:
      if (c < 0x20u) {
        out += "\\u00";
        out.push_back(kHex[(c >> 4u) & 0x0Fu]);
        out.push_back(kHex[c & 0x0Fu]);
      } else {
        out.push_back(static_cast<char>(c));
      }
      break;
    }
  }
  out.push_back('"');
  return out;
}

uint64_t readLeU64(const uint8_t *p) noexcept {
  uint64_t out = 0u;
  for (size_t i = 0; i < 8u; ++i) out |= uint64_t{p[i]} << (i * 8u);
  return out;
}

struct ConfinedReadResult final {
  std::vector<uint8_t> bytes;
  std::filesystem::path matchedRoot;
  std::string matchedRelPath;
};

ConfinedReadResult readConfinedAcrossAllowedDirs(
    const std::vector<std::filesystem::path> &allowedDirs,
    const std::string &reqPath,
    size_t maxBytes,
    bool optionalNotFound,
    bool *foundOut = nullptr) {
  if (foundOut) *foundOut = false;
  if (reqPath.empty() || reqPath.find('\0') != std::string::npos) {
    throw Error(ErrorKind::Security,
                "MongrelKV path must be non-empty and contain no NUL bytes");
  }
  const bool isAbsolute = !reqPath.empty() && reqPath.front() == '/';
  mk_status_t lastStatus = MK_ERR_IO;
  bool anyRootMatchedPrefix = false;

  for (const std::filesystem::path &root : allowedDirs) {
    std::error_code ec;
    const std::filesystem::path canonRoot = std::filesystem::canonical(root, ec);
    if (ec || !std::filesystem::is_directory(canonRoot, ec)) {
      throw Error(ErrorKind::Security, "allowlisted MongrelKV directory is inaccessible");
    }
    const std::string rootStr = canonRoot.string();
    std::string relPath = reqPath;
    if (isAbsolute) {
      if (reqPath.size() <= rootStr.size() ||
          reqPath.compare(0, rootStr.size(), rootStr) != 0 ||
          reqPath[rootStr.size()] != '/') {
        continue;
      }
      anyRootMatchedPrefix = true;
      relPath = reqPath.substr(rootStr.size() + 1u);
    }
    uint8_t *raw = nullptr;
    size_t rawLen = 0u;
    const mk_status_t st =
        mk_read_file_confined(rootStr.c_str(), reqPath.c_str(), maxBytes, &raw, &rawLen);
    if (st == MK_OK) {
      ConfinedReadResult out;
      out.bytes.assign(raw, raw + rawLen);
      mk_free(raw);
      out.matchedRoot = canonRoot;
      out.matchedRelPath = std::move(relPath);
      if (foundOut) *foundOut = true;
      return out;
    }
    mk_free(raw);
    if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT) {
      throwMkError(st, "confined MongrelKV file read rejected");
    }
    lastStatus = st;
    if (isAbsolute) break;
  }

  if (isAbsolute && !anyRootMatchedPrefix) {
    throw Error(ErrorKind::Security,
                "MongrelKV path escapes configured --enable-mongrel-kv-dir allowlist");
  }
  if (optionalNotFound && lastStatus == MK_ERR_IO) return {};
  throwMkError(lastStatus, "failed to load confined MongrelKV file");
}

struct FieldDefault final {
  std::string_view name;
  std::string_view defaultJson;
};

constexpr std::array<FieldDefault, 25> kManifestRequiredFields{{
    {"memory_id", "0"},
    {"revision_id", "0"},
    {"parent_id", "null"},
    {"lineage_id", "0"},
    {"principal_scope", "[0,0]"},
    {"policy_generation", "0"},
    {"transaction_generation", "0"},
    {"valid_from_ts", "0"},
    {"valid_to_ts", "0"},
    {"content_hash", "\"\""},
    {"source_byte_ranges", "[]"},
    {"tokenizer_fingerprint", "\"\""},
    {"token_ids", "[]"},
    {"byte_token_map", "[]"},
    {"embedder_fingerprint", "\"\""},
    {"representation_kind", "\"\""},
    {"model_fingerprint", "\"\""},
    {"adapter_fingerprint", "null"},
    {"layer_set", "[]"},
    {"shape", "[]"},
    {"dtype", "\"\""},
    {"quantization", "\"\""},
    {"position_contract", "\"\""},
    {"payload_reference", "\"\""},
    {"checksum", "\"\""},
}};

enum class OptFieldMode : uint8_t {
  Opt,
  OrderedRevisions,
  ChunkSpans,
  BoolTrue,
  NonEmptyList,
  BaseFingerprint,
};

struct OptFieldSpec final {
  std::string_view name;
  OptFieldMode mode;
};

constexpr std::array<OptFieldSpec, 16> kManifestOptionalFields{{
    {"manifest_schema", OptFieldMode::Opt},
    {"ordered_revisions", OptFieldMode::OrderedRevisions},
    {"prefix_token_sha256", OptFieldMode::Opt},
    {"n_pos", OptFieldMode::Opt},
    {"tmax", OptFieldMode::Opt},
    {"enable_thinking", OptFieldMode::Opt},
    {"separator", OptFieldMode::Opt},
    {"family", OptFieldMode::Opt},
    {"question_sha256", OptFieldMode::Opt},
    {"system_prompt_sha256", OptFieldMode::Opt},
    {"chunk_spans", OptFieldMode::ChunkSpans},
    {"rank0_chunk_id", OptFieldMode::Opt},
    {"chunk_layout_unknown", OptFieldMode::BoolTrue},
    {"constituent_memory_ids", OptFieldMode::NonEmptyList},
    {"captured_token_origin", OptFieldMode::Opt},
    {"base_fingerprint", OptFieldMode::BaseFingerprint},
}};

constexpr std::array<std::string_view, 7> kBaseFingerprintKeys{{
    "schema",
    "base_model_name_or_path",
    "vo_basis_sha256",
    "is_oscar_rv_folded",
    "rotation_kind",
    "rotation_layers",
    "rotation_sha256",
}};

constexpr std::array<std::string_view, 7> kOrderedRevisionKeys{{
    "memory_id",
    "revision_id",
    "lineage_id",
    "content_hash",
    "valid_from_ts",
    "valid_to_ts",
    "repo_id",
}};

constexpr std::array<std::string_view, 3> kChunkSpanKeys{{
    "id",
    "start",
    "end",
}};

bool isAllowedTopLevelKey(std::string_view key) noexcept {
  if (key == "manifest_hmac_hex") return true;
  for (const auto &f : kManifestRequiredFields) {
    if (f.name == key) return true;
  }
  for (const auto &f : kManifestOptionalFields) {
    if (f.name == key) return true;
  }
  return false;
}

template <size_t N>
bool isAllowedNestedKey(std::string_view key, const std::array<std::string_view, N> &allowed) noexcept {
  for (std::string_view k : allowed) {
    if (k == key) return true;
  }
  return false;
}

struct ParsedManifestFields final {
  std::optional<std::string> checksum;
  std::optional<std::string> contentHash;
  std::optional<std::string> systemPromptSha256;
  std::optional<std::string> prefixTokenSha256;
  std::optional<std::string> manifestHmacHex;
  std::optional<uint32_t> capturedTokenOrigin;
  std::optional<std::string> baseFpSchema;
  std::optional<std::string> baseFpVoBasisSha256;
  std::optional<bool> baseFpIsOscarRvFolded;
  std::unordered_map<std::string, std::string> rawCanonicalFields;
};

void appendUtf8CodePoint(std::string &out, uint32_t cp) {
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp < 0x10000u) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

class StrictJsonReader final {
public:
  explicit StrictJsonReader(std::span<const uint8_t> bytes) : bytes_(bytes) {}

  void skipWs() noexcept {
    while (pos_ < bytes_.size() &&
           (bytes_[pos_] == ' ' || bytes_[pos_] == '\t' || bytes_[pos_] == '\r' || bytes_[pos_] == '\n')) {
      ++pos_;
    }
  }

  bool atEnd() noexcept {
    skipWs();
    return pos_ >= bytes_.size();
  }

  uint8_t peek() {
    skipWs();
    if (pos_ >= bytes_.size()) throw Error(ErrorKind::Validation, "unexpected end of manifest JSON");
    return bytes_[pos_];
  }

  void expect(uint8_t ch) {
    if (peek() != ch) throw Error(ErrorKind::Validation, "malformed manifest JSON syntax");
    ++pos_;
  }

  uint32_t parseHex4() {
    if (pos_ + 4u > bytes_.size()) throw Error(ErrorKind::Validation, "truncated unicode escape");
    uint32_t cp = 0u;
    for (size_t i = 0; i < 4u; ++i) {
      const uint8_t h = bytes_[pos_++];
      cp <<= 4u;
      if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
      else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10u);
      else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10u);
      else throw Error(ErrorKind::Validation, "invalid unicode escape in JSON");
    }
    return cp;
  }

  std::string parseString() {
    expect('"');
    std::string out;
    while (pos_ < bytes_.size()) {
      const uint8_t c = bytes_[pos_++];
      if (c == '"') return out;
      if (c < 0x20u) throw Error(ErrorKind::Validation, "control character in manifest JSON string");
      if (c == '\\') {
        if (pos_ >= bytes_.size()) throw Error(ErrorKind::Validation, "unterminated escape in JSON");
        const uint8_t esc = bytes_[pos_++];
        switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = parseHex4();
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (pos_ + 2u > bytes_.size() || bytes_[pos_] != '\\' || bytes_[pos_ + 1u] != 'u') {
              throw Error(ErrorKind::Validation, "unpaired high surrogate in manifest JSON");
            }
            pos_ += 2u;
            const uint32_t low = parseHex4();
            if (low < 0xDC00u || low > 0xDFFFu) {
              throw Error(ErrorKind::Validation, "invalid low surrogate in manifest JSON");
            }
            cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            throw Error(ErrorKind::Validation, "unpaired low surrogate in manifest JSON");
          }
          appendUtf8CodePoint(out, cp);
          break;
        }
        default:
          throw Error(ErrorKind::Validation, "invalid escape in manifest JSON");
        }
      } else {
        out.push_back(static_cast<char>(c));
      }
    }
    throw Error(ErrorKind::Validation, "unterminated manifest JSON string");
  }

  std::string parseNumberText() {
    skipWs();
    const size_t start = pos_;
    if (pos_ < bytes_.size() && bytes_[pos_] == '-') ++pos_;
    if (pos_ >= bytes_.size() || bytes_[pos_] < '0' || bytes_[pos_] > '9') {
      throw Error(ErrorKind::Validation, "invalid number in manifest JSON");
    }
    if (bytes_[pos_] == '0') {
      ++pos_;
      if (pos_ < bytes_.size() && bytes_[pos_] >= '0' && bytes_[pos_] <= '9') {
        throw Error(ErrorKind::Validation, "leading zero in manifest JSON number");
      }
    } else {
      while (pos_ < bytes_.size() && bytes_[pos_] >= '0' && bytes_[pos_] <= '9') ++pos_;
    }
    if (pos_ < bytes_.size() && bytes_[pos_] == '.') {
      ++pos_;
      if (pos_ >= bytes_.size() || bytes_[pos_] < '0' || bytes_[pos_] > '9') {
        throw Error(ErrorKind::Validation, "invalid fraction in manifest JSON");
      }
      while (pos_ < bytes_.size() && bytes_[pos_] >= '0' && bytes_[pos_] <= '9') ++pos_;
    }
    if (pos_ < bytes_.size() && (bytes_[pos_] == 'e' || bytes_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < bytes_.size() && (bytes_[pos_] == '+' || bytes_[pos_] == '-')) ++pos_;
      if (pos_ >= bytes_.size() || bytes_[pos_] < '0' || bytes_[pos_] > '9') {
        throw Error(ErrorKind::Validation, "invalid exponent in manifest JSON");
      }
      while (pos_ < bytes_.size() && bytes_[pos_] >= '0' && bytes_[pos_] <= '9') ++pos_;
    }
    return std::string(reinterpret_cast<const char *>(bytes_.data() + start), pos_ - start);
  }

  uint32_t parseU32FromText(std::string_view numText, std::string_view label) {
    if (numText.empty() || numText.front() == '-') {
      throw Error(ErrorKind::Validation, std::string(label) + " must be a valid u32");
    }
    uint64_t val = 0u;
    for (char ch : numText) {
      if (ch < '0' || ch > '9') {
        throw Error(ErrorKind::Validation, std::string(label) + " must be a valid u32");
      }
      const uint64_t d = static_cast<uint64_t>(ch - '0');
      if (val > (std::numeric_limits<uint64_t>::max() - d) / 10u) {
        throw Error(ErrorKind::Validation, std::string(label) + " overflows u32");
      }
      val = val * 10u + d;
    }
    if (val > std::numeric_limits<uint32_t>::max()) {
      throw Error(ErrorKind::Validation, std::string(label) + " exceeds u32 max");
    }
    return static_cast<uint32_t>(val);
  }

  void expectLiteral(std::string_view lit) {
    skipWs();
    if (pos_ + lit.size() > bytes_.size() ||
        std::memcmp(bytes_.data() + pos_, lit.data(), lit.size()) != 0) {
      throw Error(ErrorKind::Validation, "invalid literal in manifest JSON");
    }
    pos_ += lit.size();
  }

  std::string parseAnyCompact(size_t depth = 0u) {
    if (depth > 64u) throw Error(ErrorKind::Validation, "manifest JSON nesting too deep");
    const uint8_t ch = peek();
    if (ch == '"') return encodeJsonString(parseString());
    if (ch == '{') {
      ++pos_;
      std::string out = "{";
      std::unordered_set<std::string> seen;
      if (peek() == '}') {
        ++pos_;
        out.push_back('}');
        return out;
      }
      bool first = true;
      for (;;) {
        const std::string key = parseString();
        if (!seen.insert(key).second) {
          throw Error(ErrorKind::Security, "duplicate JSON key in manifest object: " + key);
        }
        expect(':');
        const std::string val = parseAnyCompact(depth + 1u);
        if (!first) out.push_back(',');
        first = false;
        out += encodeJsonString(key);
        out.push_back(':');
        out += val;
        if (peek() == ',') {
          ++pos_;
          continue;
        }
        expect('}');
        out.push_back('}');
        return out;
      }
    }
    if (ch == '[') {
      ++pos_;
      std::string out = "[";
      if (peek() == ']') {
        ++pos_;
        out.push_back(']');
        return out;
      }
      bool first = true;
      for (;;) {
        if (!first) out.push_back(',');
        first = false;
        out += parseAnyCompact(depth + 1u);
        if (peek() == ',') {
          ++pos_;
          continue;
        }
        expect(']');
        out.push_back(']');
        return out;
      }
    }
    if (ch == 't') { expectLiteral("true"); return "true"; }
    if (ch == 'f') { expectLiteral("false"); return "false"; }
    if (ch == 'n') { expectLiteral("null"); return "null"; }
    if (ch == '-' || (ch >= '0' && ch <= '9')) return parseNumberText();
    throw Error(ErrorKind::Validation, "unexpected token in manifest JSON");
  }

  template <size_t N>
  std::string parseClosedArrayOfObjects(const std::array<std::string_view, N> &allowedKeys,
                                        bool requireAllKeys,
                                        std::string_view fieldName) {
    expect('[');
    std::string out = "[";
    if (peek() == ']') {
      ++pos_;
      out.push_back(']');
      return out;
    }
    bool firstElem = true;
    for (;;) {
      if (peek() != '{') {
        throw Error(ErrorKind::Security, std::string(fieldName) + " entries must be JSON objects");
      }
      ++pos_;
      std::unordered_map<std::string, std::string> fields;
      if (peek() != '}') {
        for (;;) {
          const std::string key = parseString();
          if (!isAllowedNestedKey(key, allowedKeys)) {
            throw Error(ErrorKind::Security,
                        std::string(fieldName) + " entry contains unknown key: " + key);
          }
          if (fields.find(key) != fields.end()) {
            throw Error(ErrorKind::Security,
                        std::string(fieldName) + " entry contains duplicate key: " + key);
          }
          expect(':');
          fields.emplace(key, parseAnyCompact(2u));
          if (peek() == ',') { ++pos_; continue; }
          break;
        }
      }
      expect('}');
      if (!firstElem) out.push_back(',');
      firstElem = false;
      out.push_back('{');
      bool firstKey = true;
      for (std::string_view k : allowedKeys) {
        const auto it = fields.find(std::string(k));
        if (it == fields.end()) {
          if (requireAllKeys) {
            throw Error(ErrorKind::Security,
                        std::string(fieldName) + " entry missing required key: " + std::string(k));
          }
          continue;
        }
        if (!firstKey) out.push_back(',');
        firstKey = false;
        out += encodeJsonString(k);
        out.push_back(':');
        out += it->second;
      }
      out.push_back('}');
      if (peek() == ',') { ++pos_; continue; }
      expect(']');
      out.push_back(']');
      return out;
    }
  }

  std::string parseBaseFingerprintObject(ParsedManifestFields &out, bool requireSchema) {
    expect('{');
    std::unordered_map<std::string, std::string> fields;
    if (peek() != '}') {
      for (;;) {
        const std::string key = parseString();
        if (!isAllowedNestedKey(key, kBaseFingerprintKeys)) {
          throw Error(ErrorKind::Security,
                      "base_fingerprint contains unknown field: " + key);
        }
        if (fields.find(key) != fields.end()) {
          throw Error(ErrorKind::Security,
                      "duplicate key in base_fingerprint: " + key);
        }
        expect(':');
        if (peek() == 'n') {
          expectLiteral("null");
          fields.emplace(key, "null");
        } else if (key == "schema") {
          const std::string s = parseString();
          out.baseFpSchema = s;
          fields.emplace(key, encodeJsonString(s));
        } else if (key == "vo_basis_sha256") {
          const std::string s = parseString();
          requireValidHex64(s, "base_fingerprint.vo_basis_sha256");
          out.baseFpVoBasisSha256 = s;
          fields.emplace(key, encodeJsonString(s));
        } else if (key == "rotation_sha256") {
          const std::string s = parseString();
          requireValidHex64(s, "base_fingerprint.rotation_sha256");
          fields.emplace(key, encodeJsonString(s));
        } else if (key == "is_oscar_rv_folded") {
          if (peek() == 't') {
            expectLiteral("true");
            out.baseFpIsOscarRvFolded = true;
            fields.emplace(key, "true");
          } else if (peek() == 'f') {
            expectLiteral("false");
            out.baseFpIsOscarRvFolded = false;
            fields.emplace(key, "false");
          } else {
            throw Error(ErrorKind::Security, "is_oscar_rv_folded must be a JSON boolean");
          }
        } else if (key == "rotation_layers") {
          expect('[');
          std::string arr = "[";
          if (peek() != ']') {
            bool first = true;
            for (;;) {
              const std::string num = parseNumberText();
              if (num.find('.') != std::string::npos || num.find('e') != std::string::npos ||
                  num.find('E') != std::string::npos) {
                throw Error(ErrorKind::Security, "rotation_layers must contain integers");
              }
              if (!first) arr.push_back(',');
              first = false;
              arr += num;
              if (peek() == ',') { ++pos_; continue; }
              break;
            }
          }
          expect(']');
          arr.push_back(']');
          fields.emplace(key, std::move(arr));
        } else {
          const std::string s = parseString();
          fields.emplace(key, encodeJsonString(s));
        }
        if (peek() == ',') { ++pos_; continue; }
        break;
      }
    }
    expect('}');

    if (!out.baseFpSchema) {
      if (requireSchema) {
        throw Error(ErrorKind::Security, "base_fingerprint missing required schema field");
      }
    } else if (*out.baseFpSchema != "mindfall.base_vo_fingerprint.v1" &&
               *out.baseFpSchema != "mindfall.base_vo_fingerprint.v2") {
      throw Error(ErrorKind::Security, "unsupported base_fingerprint schema: " + *out.baseFpSchema);
    }

    std::string canon = "{";
    bool first = true;
    for (std::string_view k : kBaseFingerprintKeys) {
      const auto it = fields.find(std::string(k));
      if (it == fields.end() || it->second == "null") continue;
      if (!first) canon.push_back(',');
      first = false;
      canon += encodeJsonString(k);
      canon.push_back(':');
      canon += it->second;
    }
    canon.push_back('}');
    return canon;
  }

private:
  std::span<const uint8_t> bytes_;
  size_t pos_ = 0u;
};

ParsedManifestFields parseManifestJson(std::span<const uint8_t> bytes) {
  if (bytes.size() > kMaxManifestBytes) {
    throw Error(ErrorKind::Security, "manifest JSON exceeds 4 MiB ceiling");
  }
  StrictJsonReader r(bytes);
  ParsedManifestFields out;
  r.expect('{');
  if (r.peek() != '}') {
    for (;;) {
      const std::string key = r.parseString();
      if (!isAllowedTopLevelKey(key)) {
        throw Error(ErrorKind::Security,
                    "manifest contains unknown / unsigned top-level field: " + key);
      }
      if (out.rawCanonicalFields.find(key) != out.rawCanonicalFields.end()) {
        throw Error(ErrorKind::Security, "duplicate top-level JSON key in manifest: " + key);
      }
      r.expect(':');
      if (r.peek() == 'n') {
        r.expectLiteral("null");
        out.rawCanonicalFields.emplace(key, "null");
      } else if (key == "checksum") {
        const std::string s = r.parseString();
        out.checksum = s;
        out.rawCanonicalFields.emplace(key, encodeJsonString(s));
      } else if (key == "content_hash") {
        const std::string s = r.parseString();
        out.contentHash = s;
        out.rawCanonicalFields.emplace(key, encodeJsonString(s));
      } else if (key == "system_prompt_sha256") {
        const std::string s = r.parseString();
        out.systemPromptSha256 = s;
        out.rawCanonicalFields.emplace(key, encodeJsonString(s));
      } else if (key == "prefix_token_sha256") {
        const std::string s = r.parseString();
        out.prefixTokenSha256 = s;
        out.rawCanonicalFields.emplace(key, encodeJsonString(s));
      } else if (key == "manifest_hmac_hex") {
        const std::string s = r.parseString();
        out.manifestHmacHex = s;
        out.rawCanonicalFields.emplace(key, encodeJsonString(s));
      } else if (key == "captured_token_origin") {
        const std::string num = r.parseNumberText();
        out.capturedTokenOrigin = r.parseU32FromText(num, "captured_token_origin");
        out.rawCanonicalFields.emplace(key, num);
      } else if (key == "enable_thinking") {
        if (r.peek() == 't') {
          r.expectLiteral("true");
          throw Error(ErrorKind::Security, "manifest enable_thinking=true is forbidden");
        } else if (r.peek() == 'f') {
          r.expectLiteral("false");
          out.rawCanonicalFields.emplace(key, "false");
        } else {
          throw Error(ErrorKind::Security, "manifest enable_thinking must be boolean");
        }
      } else if (key == "chunk_layout_unknown") {
        if (r.peek() == 't') {
          r.expectLiteral("true");
          out.rawCanonicalFields.emplace(key, "true");
        } else if (r.peek() == 'f') {
          r.expectLiteral("false");
          out.rawCanonicalFields.emplace(key, "false");
        } else {
          throw Error(ErrorKind::Security, "manifest chunk_layout_unknown must be boolean");
        }
      } else if (key == "base_fingerprint") {
        const std::string canonBfp = r.parseBaseFingerprintObject(out, false);
        out.rawCanonicalFields.emplace(key, canonBfp);
      } else if (key == "ordered_revisions") {
        const std::string canonRevs =
            r.parseClosedArrayOfObjects(kOrderedRevisionKeys, true, "ordered_revisions");
        out.rawCanonicalFields.emplace(key, canonRevs);
      } else if (key == "chunk_spans") {
        const std::string canonSpans =
            r.parseClosedArrayOfObjects(kChunkSpanKeys, true, "chunk_spans");
        out.rawCanonicalFields.emplace(key, canonSpans);
      } else {
        out.rawCanonicalFields.emplace(key, r.parseAnyCompact(1u));
      }
      if (r.peek() == ',') { r.expect(','); continue; }
      break;
    }
  }
  r.expect('}');
  if (!r.atEnd()) throw Error(ErrorKind::Validation, "trailing bytes in manifest JSON");
  return out;
}

std::string buildCanonicalManifestSigningJson(const ParsedManifestFields &m) {
  std::string out = "{";
  bool first = true;
  const auto appendKv = [&](std::string_view k, std::string_view v) {
    if (!first) out.push_back(',');
    first = false;
    out += encodeJsonString(k);
    out.push_back(':');
    out += v;
  };

  for (const auto &req : kManifestRequiredFields) {
    const auto it = m.rawCanonicalFields.find(std::string(req.name));
    if (it != m.rawCanonicalFields.end()) {
      appendKv(req.name, it->second);
    } else {
      appendKv(req.name, req.defaultJson);
    }
  }

  for (const auto &opt : kManifestOptionalFields) {
    const auto it = m.rawCanonicalFields.find(std::string(opt.name));
    if (it == m.rawCanonicalFields.end() || it->second == "null") continue;
    switch (opt.mode) {
    case OptFieldMode::Opt:
    case OptFieldMode::BaseFingerprint:
      appendKv(opt.name, it->second);
      break;
    case OptFieldMode::BoolTrue:
      if (it->second == "true") appendKv(opt.name, "true");
      break;
    case OptFieldMode::NonEmptyList:
    case OptFieldMode::OrderedRevisions:
    case OptFieldMode::ChunkSpans:
      if (it->second != "[]") appendKv(opt.name, it->second);
      break;
    }
  }
  out.push_back('}');
  return out;
}

ParsedManifestFields parseBaseFingerprintJson(std::span<const uint8_t> bytes) {
  if (bytes.size() > kMaxManifestBytes) {
    throw Error(ErrorKind::Security, "base fingerprint JSON exceeds 4 MiB ceiling");
  }
  StrictJsonReader r(bytes);
  ParsedManifestFields out;
  static_cast<void>(r.parseBaseFingerprintObject(out, true));
  if (!r.atEnd()) throw Error(ErrorKind::Validation, "trailing bytes in base fingerprint JSON");
  return out;
}

struct LoadedPageBundle final {
  std::vector<uint8_t> blob;
  std::string blobSha256;
  std::optional<std::vector<uint8_t>> manifestBytes;
  std::optional<ParsedManifestFields> manifest;
  std::optional<std::vector<uint8_t>> rawSidecar;
};

LoadedPageBundle loadBundle(const Policy &policy, const PageSpec &spec) {
  if (!spec.manifestPath && !spec.rawPath) {
    if (spec.path.empty() || spec.path.find('\0') != std::string::npos) {
      throw Error(ErrorKind::Security,
                  "MongrelKV path must be non-empty and contain no NUL bytes");
    }
    const bool isAbsolute = !spec.path.empty() && spec.path.front() == '/';
    mk_status_t lastStatus = MK_ERR_IO;
    bool anyRootMatchedPrefix = false;
    for (const std::filesystem::path &root : policy.allowedDirs) {
      std::error_code ec;
      const std::filesystem::path canonRoot = std::filesystem::canonical(root, ec);
      if (ec || !std::filesystem::is_directory(canonRoot, ec)) {
        throw Error(ErrorKind::Security, "allowlisted MongrelKV directory is inaccessible");
      }
      const std::string rootStr = canonRoot.string();
      if (isAbsolute) {
        if (spec.path.size() <= rootStr.size() ||
            spec.path.compare(0, rootStr.size(), rootStr) != 0 ||
            spec.path[rootStr.size()] != '/') {
          continue;
        }
        anyRootMatchedPrefix = true;
      }
      mk_confined_bundle_t rawBundle{};
      const mk_status_t st = mk_read_confined_bundle(
          rootStr.c_str(), spec.path.c_str(), MK_MAX_PAGE_BYTES, &rawBundle);
      if (st == MK_OK) {
        LoadedPageBundle bundle;
        try {
          bundle.blob.assign(rawBundle.page_bytes, rawBundle.page_bytes + rawBundle.page_len);
          bundle.blobSha256 = sha256HexOf(bundle.blob);
          if (rawBundle.has_manifest != 0) {
            std::vector<uint8_t> mBytes(rawBundle.manifest_json,
                                        rawBundle.manifest_json + rawBundle.manifest_len);
            bundle.manifest = parseManifestJson(mBytes);
            bundle.manifestBytes = std::move(mBytes);
          }
          if (rawBundle.has_raw != 0) {
            bundle.rawSidecar = std::vector<uint8_t>(
                rawBundle.raw_bytes, rawBundle.raw_bytes + rawBundle.raw_len);
          }
        } catch (...) {
          mk_confined_bundle_free(&rawBundle);
          throw;
        }
        mk_confined_bundle_free(&rawBundle);
        return bundle;
      }
      mk_confined_bundle_free(&rawBundle);
      if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT) {
        throwMkError(st, "confined MongrelKV bundle read rejected");
      }
      lastStatus = st;
      if (isAbsolute) break;
    }
    if (isAbsolute && !anyRootMatchedPrefix) {
      throw Error(ErrorKind::Security,
                  "MongrelKV path escapes configured --enable-mongrel-kv-dir allowlist");
    }
    throwMkError(lastStatus, "failed to load confined MongrelKV bundle");
  }

  ConfinedReadResult pageRes =
      readConfinedAcrossAllowedDirs(policy.allowedDirs, spec.path, MK_MAX_PAGE_BYTES, false);
  LoadedPageBundle bundle;
  bundle.blobSha256 = sha256HexOf(pageRes.bytes);
  bundle.blob = std::move(pageRes.bytes);

  const std::vector<std::filesystem::path> singleRoot{pageRes.matchedRoot};
  if (spec.manifestPath) {
    auto mRes = readConfinedAcrossAllowedDirs(
        policy.allowedDirs, *spec.manifestPath, kMaxManifestBytes, false);
    bundle.manifest = parseManifestJson(mRes.bytes);
    bundle.manifestBytes = std::move(mRes.bytes);
  } else {
    const std::string cand1 = pageRes.matchedRelPath + ".manifest.json";
    std::filesystem::path altPath(pageRes.matchedRelPath);
    altPath.replace_extension(".manifest.json");
    const std::string cand2 = altPath.string();
    for (const std::string &cand : {cand1, cand2}) {
      bool found = false;
      auto mRes = readConfinedAcrossAllowedDirs(singleRoot, cand, kMaxManifestBytes, true, &found);
      if (found) {
        bundle.manifest = parseManifestJson(mRes.bytes);
        bundle.manifestBytes = std::move(mRes.bytes);
        break;
      }
    }
  }

  if (spec.rawPath) {
    auto rRes = readConfinedAcrossAllowedDirs(
        policy.allowedDirs, *spec.rawPath, MK_MAX_PAGE_BYTES, false);
    bundle.rawSidecar = std::move(rRes.bytes);
  } else if (bundle.manifest &&
             ((bundle.manifest->contentHash && !bundle.manifest->contentHash->empty()) ||
              (bundle.manifest->checksum && !bundle.manifest->checksum->empty()))) {
    std::filesystem::path rawAlt(pageRes.matchedRelPath);
    rawAlt.replace_extension(".raw");
    bool found = false;
    auto rRes = readConfinedAcrossAllowedDirs(
        singleRoot, rawAlt.string(), MK_MAX_PAGE_BYTES, true, &found);
    if (found) bundle.rawSidecar = std::move(rRes.bytes);
  }
  return bundle;
}

void verifyBundleSecurity(const Policy &policy,
                          const PageSpec &spec,
                          const LoadedPageBundle &bundle,
                          std::optional<std::string_view> requestSysSha) {
  if (spec.expectedSystemPromptSha256) {
    requireValidHex64(*spec.expectedSystemPromptSha256, "request expected_system_prompt_sha256");
    if (requestSysSha &&
        !mk_ct_eq_hex32(spec.expectedSystemPromptSha256->c_str(),
                        std::string(*requestSysSha).c_str())) {
      throw Error(ErrorKind::Security,
                  "request expected_system_prompt_sha256 disagrees with request system prompt");
    }
  }

  mk_security_expectations_t exp{};
  if (spec.expectedCrc32) {
    exp.check_crc32 = 1;
    exp.expected_crc32 = *spec.expectedCrc32;
  }
  if (spec.expectedSha256) {
    requireValidHex64(*spec.expectedSha256, "expected_sha256");
    exp.expected_sha256_hex = spec.expectedSha256->c_str();
  }
  const mk_status_t baseSt =
      mk_verify_page_security(bundle.blob.data(), bundle.blob.size(), &exp);
  if (baseSt != MK_OK) throwMkError(baseSt, "page integrity verification failed");

  const bool needManifest = policy.requireManifest || policy.requireChecksum ||
                            policy.requireSystemPromptSha256 || policy.requireBaseFingerprint ||
                            !policy.hmacKey.empty() || policy.expectedSystemPromptSha256.has_value() ||
                            policy.expectedBaseFingerprint.has_value() ||
                            policy.expectedIsOscarRvFolded.has_value() ||
                            spec.expectedBaseFingerprint.has_value() ||
                            spec.expectedSystemPromptSha256.has_value();
  if (needManifest && !bundle.manifest) {
    throw Error(ErrorKind::Security,
                "MongrelKV security policy requires a verified .manifest.json sidecar");
  }

  if (!policy.hmacKey.empty()) {
    if (!bundle.manifest || !bundle.manifest->manifestHmacHex ||
        bundle.manifest->manifestHmacHex->empty()) {
      throw Error(ErrorKind::Security, "manifest missing required manifest_hmac_hex");
    }
    requireValidHex64(*bundle.manifest->manifestHmacHex, "manifest_hmac_hex");
    const std::string canon = buildCanonicalManifestSigningJson(*bundle.manifest);
    const mk_status_t hst = mk_hmac_sha256_verify_hex(
        policy.hmacKey.data(), policy.hmacKey.size(),
        reinterpret_cast<const uint8_t *>(canon.data()), canon.size(),
        bundle.manifest->manifestHmacHex->c_str());
    if (hst != MK_OK) throwMkError(hst, "manifest HMAC-SHA256 verification failed");
  }

  if (bundle.manifest) {
    const ParsedManifestFields &m = *bundle.manifest;
    const bool hasContentHash = m.contentHash && !m.contentHash->empty();
    const bool hasChecksum = m.checksum && !m.checksum->empty();
    // Mandatory page-digest binding whenever HMAC authentication or requireChecksum is enabled.
    if ((!policy.hmacKey.empty() || policy.requireChecksum) && (!hasContentHash || !hasChecksum)) {
      throw Error(ErrorKind::Security,
                  "authenticated or checksum-required manifest must bind non-empty content_hash and checksum");
    }
    if (hasContentHash) {
      requireValidHex64(*m.contentHash, "manifest content_hash");
      if (!bundle.rawSidecar) {
        throw Error(ErrorKind::Security, "manifest specifies content_hash but .raw sidecar is missing");
      }
      const std::string rawSha = sha256HexOf(*bundle.rawSidecar);
      if (!mk_ct_eq_hex32(m.contentHash->c_str(), rawSha.c_str())) {
        throw Error(ErrorKind::Security, "manifest content_hash mismatch against .raw sidecar");
      }
    }
    if (hasChecksum) {
      requireValidHex64(*m.checksum, "manifest checksum");
      if (!bundle.rawSidecar) {
        throw Error(ErrorKind::Security, "manifest specifies checksum but .raw sidecar is missing");
      }
      uint8_t combined[MK_SHA256_BYTES];
      const mk_status_t cst = mk_combined_page_checksum(
          bundle.rawSidecar->data(), bundle.rawSidecar->size(),
          bundle.blob.data(), bundle.blob.size(), combined);
      if (cst != MK_OK) throwMkError(cst, "combined checksum calculation failed");
      char hex[MK_SHA256_HEX_LEN + 1u];
      mk_hex_encode(combined, MK_SHA256_BYTES, hex);
      if (!mk_ct_eq_hex32(m.checksum->c_str(), hex)) {
        throw Error(ErrorKind::Security, "manifest combined checksum mismatch");
      }
    }

    const bool hasManifestSys = m.systemPromptSha256 && !m.systemPromptSha256->empty();
    if (hasManifestSys) requireValidHex64(*m.systemPromptSha256, "manifest system_prompt_sha256");
    const auto checkSys = [&](std::string_view expected, std::string_view label) {
      requireValidHex64(expected, label);
      if (!hasManifestSys) {
        throw Error(ErrorKind::Security, "manifest missing required system_prompt_sha256");
      }
      if (!mk_ct_eq_hex32(m.systemPromptSha256->c_str(), std::string(expected).c_str())) {
        throw Error(ErrorKind::Security,
                    std::string(label) + " does not match manifest system_prompt_sha256");
      }
    };
    if (policy.requireSystemPromptSha256 && !hasManifestSys) {
      throw Error(ErrorKind::Security, "manifest missing required system_prompt_sha256");
    }
    if (policy.expectedSystemPromptSha256) {
      checkSys(*policy.expectedSystemPromptSha256, "server expected_system_prompt_sha256");
    }
    if (spec.expectedSystemPromptSha256) {
      checkSys(*spec.expectedSystemPromptSha256, "request expected_system_prompt_sha256");
    }
    if (hasManifestSys && requestSysSha) {
      checkSys(*requestSysSha, "effective request system_prompt_sha256");
    }

    const bool hasManifestFp = m.baseFpVoBasisSha256 && !m.baseFpVoBasisSha256->empty();
    if (hasManifestFp) {
      requireValidHex64(*m.baseFpVoBasisSha256, "manifest base_fingerprint.vo_basis_sha256");
    }
    const auto checkFp = [&](std::string_view expected, std::string_view label) {
      requireValidHex64(expected, label);
      if (!hasManifestFp) {
        throw Error(ErrorKind::Security, "manifest missing required base_fingerprint.vo_basis_sha256");
      }
      if (!mk_ct_eq_hex32(m.baseFpVoBasisSha256->c_str(), std::string(expected).c_str())) {
        throw Error(ErrorKind::Security,
                    std::string(label) + " does not match manifest vo_basis_sha256");
      }
    };
    if (policy.requireBaseFingerprint && !hasManifestFp) {
      throw Error(ErrorKind::Security, "manifest missing required base_fingerprint.vo_basis_sha256");
    }
    if (policy.expectedBaseFingerprint) {
      checkFp(*policy.expectedBaseFingerprint, "server expected_base_fingerprint");
    }
    if (spec.expectedBaseFingerprint) {
      checkFp(*spec.expectedBaseFingerprint, "request expected_base_fingerprint");
    }
    if (policy.expectedIsOscarRvFolded) {
      if (!m.baseFpIsOscarRvFolded) {
        throw Error(ErrorKind::Security,
                    "manifest missing required base_fingerprint.is_oscar_rv_folded");
      }
      if (*policy.expectedIsOscarRvFolded != *m.baseFpIsOscarRvFolded) {
        throw Error(ErrorKind::Security,
                    "manifest base_fingerprint.is_oscar_rv_folded disagrees with loaded model");
      }
    }
  }
}

void verifyHybridManifestAndEnvelope(const Policy &policy,
                                     const PageSpec &spec,
                                     const LoadedPageBundle &bundle,
                                     const mk_hybrid_envelope_t &env) {
  if (bundle.manifest && bundle.manifest->capturedTokenOrigin &&
      *bundle.manifest->capturedTokenOrigin != 0u) {
    throw Error(ErrorKind::Security,
                "hybrid manifest captured_token_origin must be 0 or absent");
  }

  const auto checkDigest = [](const uint8_t actual[MK_FINGERPRINT_BYTES],
                              const std::optional<std::string> &expected,
                              std::string_view label) {
    if (!expected) return;
    uint8_t want[MK_SHA256_BYTES];
    decodeHex64OrThrow(*expected, label, want);
    if (!mk_ct_eq(actual, want, MK_SHA256_BYTES)) {
      throw Error(ErrorKind::Security,
                  "hybrid envelope " + std::string(label) + " mismatch");
    }
  };

  checkDigest(env.model_fingerprint, policy.expectedModelFingerprint, "model_fingerprint");
  checkDigest(env.model_fingerprint, spec.expectedModelFingerprint, "request model_fingerprint");
  checkDigest(env.tokenizer_fingerprint, policy.expectedTokenizerFingerprint, "tokenizer_fingerprint");
  checkDigest(env.tokenizer_fingerprint, spec.expectedTokenizerFingerprint, "request tokenizer_fingerprint");
  checkDigest(env.adapter_fingerprint, policy.expectedAdapterFingerprint, "adapter_fingerprint");
  checkDigest(env.adapter_fingerprint, spec.expectedAdapterFingerprint, "request adapter_fingerprint");
  checkDigest(env.prefix_token_sha256, policy.expectedPrefixTokenSha256, "prefix_token_sha256");
  checkDigest(env.prefix_token_sha256, spec.expectedPrefixTokenSha256, "request prefix_token_sha256");

  if (bundle.manifest && bundle.manifest->prefixTokenSha256 &&
      !bundle.manifest->prefixTokenSha256->empty()) {
    checkDigest(env.prefix_token_sha256, bundle.manifest->prefixTokenSha256,
                "manifest prefix_token_sha256");
  }
}

void validateMkkvCanonicalInt8(const mk_mkkv_page_t &page) {
  const auto checkTensor = [](const uint8_t *qBytes,
                              size_t qLen,
                              const uint8_t *scalesBytes,
                              size_t scalesLen,
                              size_t nElems) {
    if (qLen != nElems) {
      throw Error(ErrorKind::Validation, "MKKV int8_g32 data length mismatch");
    }
    const size_t nGroups = (nElems + MK_MKKV_GROUP_SIZE - 1u) / MK_MKKV_GROUP_SIZE;
    if (scalesLen != nGroups * 2u) {
      throw Error(ErrorKind::Validation, "MKKV int8_g32 scale length mismatch");
    }
    for (size_t g = 0; g < nGroups; ++g) {
      const uint16_t sBits =
          static_cast<uint16_t>(scalesBytes[g * 2u]) |
          static_cast<uint16_t>(uint16_t{scalesBytes[g * 2u + 1u]} << 8u);
      if ((sBits & 0x8000u) != 0u) {
        throw Error(ErrorKind::Validation,
                    "MKKV int8_g32 contains negative or negative-zero FP16 scale");
      }
      if ((sBits & 0x7C00u) == 0x7C00u) {
        throw Error(ErrorKind::Validation, "MKKV int8_g32 contains non-finite FP16 scale");
      }
      const size_t base = g * MK_MKKV_GROUP_SIZE;
      const size_t end = std::min(base + MK_MKKV_GROUP_SIZE, nElems);
      for (size_t i = base; i < end; ++i) {
        const int8_t q = static_cast<int8_t>(qBytes[i]);
        if (q == -128) {
          throw Error(ErrorKind::Validation,
                      "MKKV int8_g32 contains non-canonical quantized value -128");
        }
        if (sBits == 0u && q != 0) {
          throw Error(ErrorKind::Validation,
                      "MKKV int8_g32 has zero scale with non-zero quantized element");
        }
      }
    }
  };

  for (uint16_t li = 0; li < page.n_layers; ++li) {
    const mk_mkkv_layer_view_t &lv = page.layers[li];
    if (lv.quant != MK_MKKV_QUANT_INT8_G32) continue;
    const size_t nElems = size_t{page.n_tokens} * page.n_kv_heads * lv.head_dim;
    checkTensor(lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len, nElems);
    checkTensor(lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len, nElems);
  }
}

void validateMhspInternalInvariants(const mk_mhsp_page_t &page) {
  if (page.envelope.n_pos > 0u) {
    if (!page.tok_hist || page.tok_hist_len != page.envelope.n_pos) {
      throw Error(ErrorKind::Validation, "MHSP tok_hist length disagrees with envelope n_pos");
    }
    mk_sha256_ctx_t ctx;
    mk_sha256_init(&ctx);
    for (size_t i = 0; i < page.tok_hist_len; ++i) {
      const uint32_t u = static_cast<uint32_t>(page.tok_hist[i]);
      const uint8_t le[4] = {
          static_cast<uint8_t>(u & 0xFFu),
          static_cast<uint8_t>((u >> 8u) & 0xFFu),
          static_cast<uint8_t>((u >> 16u) & 0xFFu),
          static_cast<uint8_t>((u >> 24u) & 0xFFu),
      };
      mk_sha256_update(&ctx, le, sizeof(le));
    }
    uint8_t digest[MK_SHA256_BYTES];
    mk_sha256_final(&ctx, digest);
    if (!mk_ct_eq(digest, page.envelope.prefix_token_sha256, MK_SHA256_BYTES)) {
      throw Error(ErrorKind::Validation,
                  "MHSP envelope prefix_token_sha256 disagrees with SHA256(le32(tok_hist))");
    }
  }
}

void validateChspInternalInvariants(const mk_chsp_page_t &page) {
  const mk_chsp_header_t &h = page.header;
  if (h.n_mamba > 0u) {
    if (h.ssm_n_heads == 0u || h.ssm_head_dim == 0u || h.ssm_state_size == 0u) {
      throw Error(ErrorKind::Validation,
                  "CHSP with n_mamba > 0 requires positive ssm_n_heads, ssm_head_dim, ssm_state_size");
    }
    const uint64_t expectedInner = uint64_t{h.ssm_n_heads} * uint64_t{h.ssm_head_dim};
    if (uint64_t{h.ssm_inner_size} != expectedInner) {
      throw Error(ErrorKind::Validation,
                  "CHSP ssm_inner_size disagrees with ssm_n_heads * ssm_head_dim");
    }
  }
  for (uint16_t i = 0; i < h.position_contract_len; ++i) {
    const uint8_t b = h.position_contract[i];
    if (b < 0x20u || b > 0x7Eu) {
      throw Error(ErrorKind::Validation,
                  "CHSP position_contract must contain printable ASCII bytes only");
    }
  }
  if (h.layer_pattern_len > 0u) {
    uint32_t patMamba = 0u;
    uint32_t patAttn = 0u;
    for (uint16_t i = 0; i < h.layer_pattern_len; ++i) {
      const uint8_t b = h.layer_pattern[i];
      if (b == 'M') {
        ++patMamba;
      } else if (b == 'A' || b == '*') {
        ++patAttn;
      } else if (b == 'E' || b == '-') {
        continue;
      } else {
        throw Error(ErrorKind::Validation, "CHSP layer_pattern contains unsupported character");
      }
    }
    if (patMamba != h.n_mamba || patAttn != h.n_attn) {
      throw Error(ErrorKind::Validation,
                  "CHSP layer_pattern layer counts disagree with header n_mamba / n_attn");
    }
  }
}

void transposeThdIntoHtd(std::span<const float> srcThd,
                         std::span<float> dstHtd,
                         size_t srcTokens,
                         size_t dstTotalTokens,
                         size_t dstTokenOffset,
                         size_t nKvHeads,
                         size_t headDim) noexcept {
  for (size_t t = 0; t < srcTokens; ++t) {
    for (size_t h = 0; h < nKvHeads; ++h) {
      const size_t srcOff = (t * nKvHeads + h) * headDim;
      const size_t dstOff = (h * dstTotalTokens + (dstTokenOffset + t)) * headDim;
      std::memcpy(dstHtd.data() + dstOff, srcThd.data() + srcOff, headDim * sizeof(float));
    }
  }
}

void checkKvFormatSupported(KvFormatHint fmt) {
  if (fmt != KvFormatHint::BFloat16 && fmt != KvFormatHint::Int8) {
    throw Error(ErrorKind::UnsupportedRuntime,
                "MongrelKV injection requires bf16 or int8 KV format; 4-bit KV formats fail closed");
  }
}

struct MkkvPageGuard final {
  mk_mkkv_page_t page{};
  ~MkkvPageGuard() { mk_mkkv_page_free(&page); }
  MkkvPageGuard() = default;
  MkkvPageGuard(const MkkvPageGuard &) = delete;
  MkkvPageGuard &operator=(const MkkvPageGuard &) = delete;
  MkkvPageGuard(MkkvPageGuard &&other) noexcept : page(other.page) { other.page = {}; }
};

struct MhspPageGuard final {
  mk_mhsp_page_t page{};
  ~MhspPageGuard() { mk_mhsp_page_free(&page); }
  MhspPageGuard() = default;
  MhspPageGuard(const MhspPageGuard &) = delete;
  MhspPageGuard &operator=(const MhspPageGuard &) = delete;
};

struct ChspPageGuard final {
  mk_chsp_page_t page{};
  ~ChspPageGuard() { mk_chsp_page_free(&page); }
  ChspPageGuard() = default;
  ChspPageGuard(const ChspPageGuard &) = delete;
  ChspPageGuard &operator=(const ChspPageGuard &) = delete;
};

HydratedPrefix hydrateMkkv(const Policy &policy,
                           const TargetSpec &target,
                           std::span<const PageSpec> specs,
                           const std::vector<LoadedPageBundle> &bundles,
                           std::optional<std::string_view> requestSysSha) {
  checkKvFormatSupported(target.kvFormat);
  if (target.layerKinds.size() != target.numLayers) {
    throw Error(ErrorKind::UnsupportedArchitecture, "target layerKinds size disagrees with numLayers");
  }
  const auto &expectedTenant = specs[0].tenantId;
  std::vector<MkkvPageGuard> decoded;
  std::vector<int64_t> deltas;
  decoded.reserve(specs.size());
  deltas.reserve(specs.size());

  uint32_t startPos = 0u, cursor = 0u, totalTokens = 0u;
  mk_mkkv_scope_t commonScope = MK_SCOPE_FA_5_11_17_23;
  uint16_t commonKvHeads = 0u;
  std::vector<uint16_t> unpopulatedSwa;

  for (size_t i = 0; i < specs.size(); ++i) {
    if (specs[i].tenantId != expectedTenant) {
      throw Error(ErrorKind::Security, "composed MKKV pages must share identical tenant_id");
    }
    verifyBundleSecurity(policy, specs[i], bundles[i], requestSysSha);
    MkkvPageGuard guard;
    const mk_status_t st = mk_mkkv_parse(bundles[i].blob.data(), bundles[i].blob.size(),
                                         policy.strictBoltGeometry ? 1 : 0, &guard.page);
    if (st != MK_OK) throwMkError(st, "MKKV binary parse failed");
    validateMkkvCanonicalInt8(guard.page);

    const uint32_t posOff = [&] {
      if (i == 0u) return specs[0].posOffset.value_or(0u);
      if (specs[i].posOffset && *specs[i].posOffset != cursor) {
        throw Error(ErrorKind::Validation,
                    "composed MKKV page pos_offset must equal contiguous cursor");
      }
      return cursor;
    }();
    if (i == 0u) {
      startPos = posOff;
      cursor = posOff;
    }
    const uint32_t pOrig =
        bundles[i].manifest && bundles[i].manifest->capturedTokenOrigin
            ? *bundles[i].manifest->capturedTokenOrigin
            : 0u;
    const int64_t deltaPos = static_cast<int64_t>(posOff) - static_cast<int64_t>(pOrig);

    if (guard.page.n_kv_heads != target.numKvHeads) {
      throw Error(ErrorKind::UnsupportedArchitecture, "MKKV n_kv_heads does not match Splash target");
    }
    std::vector<uint16_t> populated;
    populated.reserve(guard.page.n_layers);
    for (uint16_t li = 0; li < guard.page.n_layers; ++li) {
      const mk_mkkv_layer_view_t &lv = guard.page.layers[li];
      if (lv.layer_id >= target.numLayers) {
        throw Error(ErrorKind::UnsupportedArchitecture, "MKKV layer_id exceeds target numLayers");
      }
      const bool targetIsGlobal = target.layerKinds[lv.layer_id] == LayerKind::Global;
      if ((lv.is_global != 0u) != targetIsGlobal) {
        throw Error(ErrorKind::UnsupportedArchitecture,
                    "MKKV layer is_global disagrees with target schedule");
      }
      const uint16_t expectedHd = targetIsGlobal ? target.globalHeadDim : target.localHeadDim;
      if (lv.head_dim != expectedHd) {
        throw Error(ErrorKind::UnsupportedArchitecture,
                    "MKKV layer head_dim disagrees with target geometry");
      }
      if (!targetIsGlobal && deltaPos != 0) {
        throw Error(ErrorKind::Validation,
                    "MKKV local SWA layer cannot be RoPE-rebased with non-zero delta_pos");
      }
      if (targetIsGlobal && deltaPos != 0 && target.hasKNormAfterRope) {
        throw Error(ErrorKind::Validation,
                    "MKKV global layer cannot be RoPE-rebased when K-norm is post-RoPE");
      }
      populated.push_back(lv.layer_id);
    }

    if (i == 0u) {
      commonScope = guard.page.scope;
      commonKvHeads = guard.page.n_kv_heads;
      for (uint16_t lid = 0; lid < target.numLayers; ++lid) {
        if (target.layerKinds[lid] == LayerKind::SlidingWindow &&
            std::find(populated.begin(), populated.end(), lid) == populated.end()) {
          unpopulatedSwa.push_back(lid);
        }
      }
    } else if (guard.page.scope != commonScope || guard.page.n_kv_heads != commonKvHeads) {
      throw Error(ErrorKind::Validation,
                  "composed MKKV pages must share identical scope and n_kv_heads");
    }

    if (guard.page.n_tokens > std::numeric_limits<uint32_t>::max() - cursor ||
        guard.page.n_tokens > std::numeric_limits<uint32_t>::max() - totalTokens) {
      throw Error(ErrorKind::Validation, "MKKV token offset overflow");
    }
    cursor += guard.page.n_tokens;
    totalTokens += guard.page.n_tokens;
    if (cursor > policy.maxTotalTokens || cursor > target.maxContextTokens) {
      throw Error(ErrorKind::Validation, "MKKV composed end position exceeds context/policy limit");
    }
    decoded.push_back(std::move(guard));
    deltas.push_back(deltaPos);
  }

  SparseMkkvHydration plan;
  plan.scope = commonScope;
  plan.nKvHeads = commonKvHeads;
  plan.startPos = startPos;
  plan.totalTokens = totalTokens;
  plan.unpopulatedSwaLayers = std::move(unpopulatedSwa);
  plan.swaSkipTokens = totalTokens;

  const uint16_t nLayers = decoded[0].page.n_layers;
  // Pre-validate aggregate expanded FP32 K+V bytes <= MK_MAX_PAGE_BYTES (256 MiB)
  // across composed multi-page requests with overflow-checked arithmetic before allocating.
  size_t aggExpandedBytes = 0u;
  for (uint16_t li = 0; li < nLayers; ++li) {
    const mk_mkkv_layer_view_t &meta = decoded[0].page.layers[li];
    const size_t nKv = commonKvHeads;
    const size_t hd = meta.head_dim;
    const size_t totalT = totalTokens;
    if (nKv != 0u && totalT > std::numeric_limits<size_t>::max() / nKv) {
      throw Error(ErrorKind::Validation, "composed MKKV element count overflow");
    }
    const size_t kvT = nKv * totalT;
    if (kvT != 0u && hd > std::numeric_limits<size_t>::max() / kvT) {
      throw Error(ErrorKind::Validation, "composed MKKV element count overflow");
    }
    const size_t layerElems = kvT * hd;
    if (layerElems > MK_MAX_PAGE_BYTES / (2u * sizeof(float))) {
      throw Error(ErrorKind::Validation,
                  "composed MKKV expanded FP32 K+V bytes exceed 256 MiB ceiling");
    }
    const size_t layerBytes = layerElems * 2u * sizeof(float);
    if (layerBytes > MK_MAX_PAGE_BYTES - aggExpandedBytes) {
      throw Error(ErrorKind::Validation,
                  "composed MKKV expanded FP32 K+V bytes exceed 256 MiB ceiling");
    }
    aggExpandedBytes += layerBytes;
  }
  plan.layers.reserve(nLayers);
  for (uint16_t li = 0; li < nLayers; ++li) {
    const mk_mkkv_layer_view_t &meta = decoded[0].page.layers[li];
    const size_t nKv = commonKvHeads, hd = meta.head_dim, totalT = totalTokens;
    const size_t totalElems = nKv * totalT * hd;

    SparseMkkvLayerHydration outLayer;
    outLayer.layerId = meta.layer_id;
    outLayer.headDim = meta.head_dim;
    outLayer.isGlobal = meta.is_global != 0u;
    outLayer.kHtd.assign(totalElems, 0.0f);
    outLayer.vHtd.assign(totalElems, 0.0f);

    size_t tWrite = 0u;
    for (size_t pi = 0; pi < decoded.size(); ++pi) {
      const mk_mkkv_page_t &pg = decoded[pi].page;
      const size_t pgElems = size_t{pg.n_tokens} * nKv * hd;
      std::vector<float> kThd(pgElems), vThd(pgElems);
      const mk_status_t dst = mk_mkkv_dequantize_layer(&pg, li, kThd.data(), vThd.data(), pgElems);
      if (dst != MK_OK) throwMkError(dst, "MKKV layer dequantization failed");

      if (deltas[pi] != 0 && outLayer.isGlobal && target.globalRopeDim > 0u) {
        mk_rope_params_t rp{};
        rp.style = target.ropeStyle;
        rp.head_dim = hd;
        rp.rope_dim = target.globalRopeDim;
        rp.rope_base = target.globalRopeBase;
        rp.freq_scale = 1.0;
        rp.has_k_norm_after_rope = target.hasKNormAfterRope ? 1 : 0;
        const mk_status_t rst = mk_rope_rebase_keys_f32_checked(
            kThd.data(), kThd.size(), size_t{pg.n_tokens} * nKv, deltas[pi], &rp);
        if (rst != MK_OK) throwMkError(rst, "MKKV FP64 RoPE rebasing failed");
      }
      transposeThdIntoHtd(kThd, outLayer.kHtd, pg.n_tokens, totalT, tWrite, nKv, hd);
      transposeThdIntoHtd(vThd, outLayer.vHtd, pg.n_tokens, totalT, tWrite, nKv, hd);
      tWrite += pg.n_tokens;
    }
    plan.layers.push_back(std::move(outLayer));
  }

  std::vector<std::string> shas;
  shas.reserve(bundles.size());
  for (const auto &b : bundles) shas.push_back(b.blobSha256);
  std::optional<std::string_view> effSys = requestSysSha;
  if (!effSys && policy.expectedSystemPromptSha256) effSys = *policy.expectedSystemPromptSha256;
  if (!effSys) {
    for (const auto &b : bundles) {
      if (b.manifest && b.manifest->systemPromptSha256 && !b.manifest->systemPromptSha256->empty()) {
        effSys = *b.manifest->systemPromptSha256;
        break;
      }
    }
  }
  std::optional<std::string_view> effFp;
  if (policy.expectedBaseFingerprint) effFp = *policy.expectedBaseFingerprint;
  else if (specs[0].expectedBaseFingerprint) effFp = *specs[0].expectedBaseFingerprint;
  else {
    for (const auto &b : bundles) {
      if (b.manifest && b.manifest->baseFpVoBasisSha256 && !b.manifest->baseFpVoBasisSha256->empty()) {
        effFp = *b.manifest->baseFpVoBasisSha256;
        break;
      }
    }
  }
  plan.isolation = computeIsolationToken(
      expectedTenant ? std::optional<std::string_view>(*expectedTenant) : std::nullopt,
      shas, effSys, effFp, startPos);
  return plan;
}

HydratedPrefix hydrateMhsp(const Policy &policy,
                           const TargetSpec &target,
                           const PageSpec &spec,
                           const LoadedPageBundle &bundle,
                           std::optional<std::string_view> requestSysSha) {
  checkKvFormatSupported(target.kvFormat);
  if (target.stateFormat != StateFormatHint::Float32) {
    throw Error(ErrorKind::UnsupportedRuntime,
                "MHSP FP32 recurrent-state restoration requires --state-format fp32");
  }
  verifyBundleSecurity(policy, spec, bundle, requestSysSha);
  MhspPageGuard guard;
  const mk_status_t st = mk_mhsp_decode(bundle.blob.data(), bundle.blob.size(), &guard.page);
  if (st != MK_OK) throwMkError(st, "MHSP binary decode failed");
  validateMhspInternalInvariants(guard.page);
  verifyHybridManifestAndEnvelope(policy, spec, bundle, guard.page.envelope);

  const mk_mhsp_header_t &h = guard.page.header;
  const auto checkEq = [](std::string_view name, uint32_t actual, uint32_t expected) {
    if (actual != expected) {
      throw Error(ErrorKind::UnsupportedArchitecture,
                  "MHSP header " + std::string(name) + " does not match Splash Qwen target");
    }
  };
  checkEq("hidden", h.hidden, target.hidden);
  checkEq("n_layers", h.n_layers, target.numLayers);
  checkEq("n_qsa", h.n_qsa, target.nQsa);
  checkEq("n_gdn", h.n_gdn, target.nGdn);
  checkEq("n_kv_heads", h.n_kv_heads, target.numKvHeads);
  checkEq("head_dim", h.head_dim, target.globalHeadDim);
  checkEq("idx_hd", h.idx_hd, target.idxHd);
  checkEq("idx_kpool", h.idx_kpool, target.idxKpool);
  checkEq("ple_index", h.ple_index, target.pleIndex);
  checkEq("hc", h.hc, target.hc);
  checkEq("gdn_nk", h.gdn_nk, target.gdnNk);
  checkEq("gdn_nv", h.gdn_nv, target.gdnNv);
  checkEq("gdn_dk", h.gdn_dk, target.gdnDk);
  checkEq("gdn_dv", h.gdn_dv, target.gdnDv);
  checkEq("gdn_dconv", h.gdn_dconv, target.gdnDconv);
  checkEq("ple_conv_k", h.ple_conv_k, target.pleConvK);
  checkEq("ple_ngram", h.ple_ngram, target.pleNgram);
  checkEq("vocab", h.vocab, target.vocab);
  if (guard.page.envelope.n_pos > target.maxContextTokens ||
      guard.page.envelope.n_pos > policy.maxTotalTokens) {
    throw Error(ErrorKind::Validation, "MHSP n_pos exceeds target/policy context window");
  }

  Qwen4MhspHydration plan;
  plan.version = guard.page.envelope.version;
  plan.recurrentQuant = guard.page.envelope.recurrent_quant;
  plan.nPos = guard.page.envelope.n_pos;
  plan.tmax = guard.page.envelope.tmax;
  plan.nKvHeads = h.n_kv_heads;
  plan.headDim = h.head_dim;
  plan.idxHd = h.idx_hd;
  plan.pleIndex = h.ple_index;
  plan.hc = h.hc;
  plan.hidden = h.hidden;
  plan.gdnC = 2u * h.gdn_nk * h.gdn_dk + h.gdn_nv * h.gdn_dv;
  plan.gdnDconv = h.gdn_dconv;
  plan.gdnNv = h.gdn_nv;
  plan.gdnDv = h.gdn_dv;
  plan.gdnDk = h.gdn_dk;
  plan.pleConvK = h.ple_conv_k;
  plan.pleNgram = h.ple_ngram;

  for (size_t i = 0; i < guard.page.n_layer_rows; ++i) {
    const mk_mhsp_layer_t &layer = guard.page.layers[i];
    if (layer.row.layer_type != MK_MHSP_LAYER_TYPE_MTP) {
      if (layer.row.layer_id >= target.layerKinds.size()) {
        throw Error(ErrorKind::UnsupportedArchitecture, "MHSP layer_id out of range for target");
      }
      const LayerKind expectedKind = target.layerKinds[layer.row.layer_id];
      if ((expectedKind == LayerKind::Gdn && layer.row.layer_type != MK_MHSP_LAYER_TYPE_GDN) ||
          (expectedKind == LayerKind::Qsa && layer.row.layer_type != MK_MHSP_LAYER_TYPE_QSA)) {
        throw Error(ErrorKind::UnsupportedArchitecture,
                    "MHSP layer type disagrees with Splash target schedule");
      }
    }
    if (layer.row.layer_type == MK_MHSP_LAYER_TYPE_QSA ||
        layer.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
      if (!layer.k_bytes || !layer.v_bytes) {
        throw Error(ErrorKind::Validation, "MHSP attention layer missing K/V payload");
      }
      const bool isMtp = layer.row.layer_type == MK_MHSP_LAYER_TYPE_MTP;
      if (!isMtp && (plan.nPos > 0u || layer.row.n_pool > 0u) && !layer.indexer_ring) {
        throw Error(ErrorKind::Validation, "MHSP QSA layer missing required indexer state");
      }
      const size_t elems = size_t{plan.nPos} * h.n_kv_heads * h.head_dim;
      std::vector<float> kThd(elems), vThd(elems);
      if (elems > 0u) {
        mk_status_t kst = mk_hybrid_kv_dequantize(
            layer.k_bytes, layer.kv_bytes_len, h.kv_type,
            plan.nPos, h.n_kv_heads, h.head_dim, kThd.data(), elems);
        if (kst != MK_OK) throwMkError(kst, "MHSP K dequantization failed");
        mk_status_t vst = mk_hybrid_kv_dequantize(
            layer.v_bytes, layer.kv_bytes_len, h.kv_type,
            plan.nPos, h.n_kv_heads, h.head_dim, vThd.data(), elems);
        if (vst != MK_OK) throwMkError(vst, "MHSP V dequantization failed");
      }
      Qwen4QsaHydration qsa;
      qsa.layerId = layer.row.layer_id;
      qsa.isMtp = isMtp;
      qsa.poolStride = layer.row.pool_stride;
      qsa.nPool = layer.row.n_pool;
      qsa.kHtd.assign(elems, 0.0f);
      qsa.vHtd.assign(elems, 0.0f);
      if (elems > 0u) {
        transposeThdIntoHtd(kThd, qsa.kHtd, plan.nPos, plan.nPos, 0u, h.n_kv_heads, h.head_dim);
        transposeThdIntoHtd(vThd, qsa.vHtd, plan.nPos, plan.nPos, 0u, h.n_kv_heads, h.head_dim);
      }
      if (layer.indexer_ring) {
        qsa.rawIndexTail = extractMhspRawIndexTail(
            std::span<const float>(layer.indexer_ring, layer.indexer_ring_len),
            plan.nPos, layer.row.pool_stride, h.idx_hd);
        const uint32_t effStride = std::max(layer.row.pool_stride, uint32_t{1});
        qsa.rawIndexTailLen = plan.nPos % effStride;
      }
      if (layer.indexer_pooled_keys && layer.indexer_pooled_len > 0u) {
        qsa.pooledIndexKeys.assign(layer.indexer_pooled_keys,
                                   layer.indexer_pooled_keys + layer.indexer_pooled_len);
      }
      plan.qsaLayers.push_back(std::move(qsa));
    } else if (layer.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
      if (plan.nPos > 0u && (!layer.gdn_conv_state || !layer.gdn_state)) {
        throw Error(ErrorKind::Validation,
                    "MHSP GDN layer missing required conv_state or recurrent_state");
      }
      Qwen4GdnHydration gdn;
      gdn.layerId = layer.row.layer_id;
      if (layer.gdn_conv_state && layer.gdn_conv_len > 0u) {
        gdn.convState.assign(layer.gdn_conv_state, layer.gdn_conv_state + layer.gdn_conv_len);
      }
      if (layer.gdn_state && layer.gdn_state_len > 0u) {
        gdn.recurrentState.assign(layer.gdn_state, layer.gdn_state + layer.gdn_state_len);
      }
      plan.gdnLayers.push_back(std::move(gdn));
    } else {
      throw Error(ErrorKind::Validation, "unexpected MHSP layer_type");
    }
  }

  if (guard.page.ple_conv && guard.page.ple_conv_len > 0u) {
    plan.pleConv.assign(guard.page.ple_conv, guard.page.ple_conv + guard.page.ple_conv_len);
  }
  plan.pleTokenHistory = trailingPleTokenHistory(
      std::span<const int32_t>(guard.page.tok_hist, guard.page.tok_hist_len),
      h.ple_ngram, target.pleEosToken);
  if (guard.page.last_h_nextn && guard.page.last_h_nextn_len > 0u) {
    plan.lastHNextn.assign(guard.page.last_h_nextn,
                           guard.page.last_h_nextn + guard.page.last_h_nextn_len);
  }

  std::optional<std::string_view> effSys = requestSysSha;
  if (!effSys && policy.expectedSystemPromptSha256) effSys = *policy.expectedSystemPromptSha256;
  if (!effSys && bundle.manifest && bundle.manifest->systemPromptSha256 &&
      !bundle.manifest->systemPromptSha256->empty()) {
    effSys = *bundle.manifest->systemPromptSha256;
  }
  std::optional<std::string_view> effFp;
  if (policy.expectedBaseFingerprint) effFp = *policy.expectedBaseFingerprint;
  else if (spec.expectedBaseFingerprint) effFp = *spec.expectedBaseFingerprint;
  else if (bundle.manifest && bundle.manifest->baseFpVoBasisSha256 &&
           !bundle.manifest->baseFpVoBasisSha256->empty()) {
    effFp = *bundle.manifest->baseFpVoBasisSha256;
  }
  const std::array<std::string, 1> shas{bundle.blobSha256};
  plan.isolation = computeIsolationToken(
      spec.tenantId ? std::optional<std::string_view>(*spec.tenantId) : std::nullopt,
      shas, effSys, effFp, 0u);
  return plan;
}

HydratedPrefix hydrateChsp(const Policy &policy,
                           const TargetSpec &target,
                           const PageSpec &spec,
                           const LoadedPageBundle &bundle,
                           std::optional<std::string_view> requestSysSha) {
  checkKvFormatSupported(target.kvFormat);
  verifyBundleSecurity(policy, spec, bundle, requestSysSha);
  ChspPageGuard guard;
  const mk_status_t st = mk_chsp_decode(bundle.blob.data(), bundle.blob.size(), &guard.page);
  if (st != MK_OK) throwMkError(st, "CHSP binary decode failed");
  validateChspInternalInvariants(guard.page);
  verifyHybridManifestAndEnvelope(policy, spec, bundle, guard.page.envelope);

  const mk_chsp_header_t &h = guard.page.header;
  const auto checkEq = [](std::string_view name, uint32_t actual, uint32_t expected) {
    if (actual != expected) {
      throw Error(ErrorKind::UnsupportedArchitecture,
                  "CHSP header " + std::string(name) + " does not match Cascade 3 target");
    }
  };
  checkEq("hidden", h.hidden, target.hidden);
  checkEq("n_mamba", h.n_mamba, target.nMamba);
  checkEq("n_attn", h.n_attn, target.nAttn);
  checkEq("n_heads", h.n_heads, target.nHeads);
  checkEq("n_kv_heads", h.n_kv_heads, target.numKvHeads);
  checkEq("head_dim", h.head_dim, target.globalHeadDim);
  checkEq("rope_dim", h.rope_dim, target.ropeDim);
  checkEq("ssm_conv_kernel", h.ssm_conv_kernel, target.ssmConvKernel);
  checkEq("ssm_inner_size", h.ssm_inner_size, target.ssmInnerSize);
  checkEq("ssm_n_groups", h.ssm_n_groups, target.ssmNGroups);
  checkEq("ssm_state_size", h.ssm_state_size, target.ssmStateSize);
  checkEq("ssm_n_heads", h.ssm_n_heads, target.ssmNHeads);
  checkEq("ssm_head_dim", h.ssm_head_dim, target.ssmHeadDim);
  const std::string_view pat(reinterpret_cast<const char *>(h.layer_pattern), h.layer_pattern_len);
  if (pat != target.layerPattern) {
    throw Error(ErrorKind::UnsupportedArchitecture,
                "CHSP layer_pattern disagrees with Cascade 3 target");
  }
  if (guard.page.envelope.n_pos > target.maxContextTokens ||
      guard.page.envelope.n_pos > policy.maxTotalTokens) {
    throw Error(ErrorKind::Validation, "CHSP n_pos exceeds target/policy context window");
  }

  CascadeChspHydration plan;
  plan.version = guard.page.envelope.version;
  plan.recurrentQuant = guard.page.envelope.recurrent_quant;
  plan.nPos = guard.page.envelope.n_pos;
  plan.tmax = guard.page.envelope.tmax;
  plan.nKvHeads = h.n_kv_heads;
  plan.headDim = h.head_dim;
  plan.ropeDim = h.rope_dim;

  plan.mambaLayers.reserve(guard.page.n_mamba_layers);
  for (size_t i = 0; i < guard.page.n_mamba_layers; ++i) {
    const mk_chsp_mamba_layer_t &m = guard.page.mamba_layers[i];
    CascadeMambaHydration out;
    out.mambaIdx = i;
    out.convState.assign(m.conv_state, m.conv_state + m.conv_len);
    out.ssmState.assign(m.ssm_state, m.ssm_state + m.ssm_len);
    plan.mambaLayers.push_back(std::move(out));
  }

  plan.attnLayers.reserve(guard.page.n_attn_layers);
  for (size_t i = 0; i < guard.page.n_attn_layers; ++i) {
    const mk_chsp_attn_layer_t &a = guard.page.attn_layers[i];
    const size_t elems = size_t{plan.nPos} * h.n_kv_heads * h.head_dim;
    std::vector<float> kThd(elems), vThd(elems);
    if (elems > 0u) {
      mk_status_t kst = mk_hybrid_kv_dequantize(
          a.k_bytes, a.kv_bytes_len, h.kv_type,
          plan.nPos, h.n_kv_heads, h.head_dim, kThd.data(), elems);
      if (kst != MK_OK) throwMkError(kst, "CHSP K dequantization failed");
      mk_status_t vst = mk_hybrid_kv_dequantize(
          a.v_bytes, a.kv_bytes_len, h.kv_type,
          plan.nPos, h.n_kv_heads, h.head_dim, vThd.data(), elems);
      if (vst != MK_OK) throwMkError(vst, "CHSP V dequantization failed");
    }
    CascadeAttnHydration out;
    out.attnIdx = i;
    out.kHtd.assign(elems, 0.0f);
    out.vHtd.assign(elems, 0.0f);
    if (elems > 0u) {
      transposeThdIntoHtd(kThd, out.kHtd, plan.nPos, plan.nPos, 0u, h.n_kv_heads, h.head_dim);
      transposeThdIntoHtd(vThd, out.vHtd, plan.nPos, plan.nPos, 0u, h.n_kv_heads, h.head_dim);
    }
    plan.attnLayers.push_back(std::move(out));
  }

  if (guard.page.last_hidden && guard.page.last_hidden_len > 0u) {
    plan.lastHidden.assign(guard.page.last_hidden,
                           guard.page.last_hidden + guard.page.last_hidden_len);
  }
  const std::array<std::string, 1> shas{bundle.blobSha256};
  std::optional<std::string_view> effSys = requestSysSha;
  if (!effSys && policy.expectedSystemPromptSha256) effSys = *policy.expectedSystemPromptSha256;
  if (!effSys && bundle.manifest && bundle.manifest->systemPromptSha256 &&
      !bundle.manifest->systemPromptSha256->empty()) {
    effSys = *bundle.manifest->systemPromptSha256;
  }
  std::optional<std::string_view> effFp;
  if (policy.expectedBaseFingerprint) effFp = *policy.expectedBaseFingerprint;
  else if (spec.expectedBaseFingerprint) effFp = *spec.expectedBaseFingerprint;
  else if (bundle.manifest && bundle.manifest->baseFpVoBasisSha256 &&
           !bundle.manifest->baseFpVoBasisSha256->empty()) {
    effFp = *bundle.manifest->baseFpVoBasisSha256;
  }
  plan.isolation = computeIsolationToken(
      spec.tenantId ? std::optional<std::string_view>(*spec.tenantId) : std::nullopt,
      shas, effSys, effFp, 0u);
  return plan;
}

} // namespace

void secureZeroBytes(void *ptr, size_t len) noexcept {
  if (!ptr || len == 0u) return;
  auto *p = static_cast<volatile uint8_t *>(ptr);
  for (size_t i = 0; i < len; ++i) p[i] = 0u;
}

Policy::~Policy() { scrubVector(hmacKey); }

bool Policy::loadModelDirBaseFingerprint(const std::filesystem::path &modelRoot) {
  std::error_code ec;
  const std::filesystem::path canonRoot = std::filesystem::canonical(modelRoot, ec);
  if (ec || !std::filesystem::is_directory(canonRoot, ec)) return false;
  uint8_t *raw = nullptr;
  size_t rawLen = 0u;
  const mk_status_t st = mk_read_file_confined(
      canonRoot.string().c_str(), "mindfall_base_fingerprint.json", kMaxManifestBytes, &raw, &rawLen);
  if (st == MK_ERR_IO) {
    mk_free(raw);
    return false;
  }
  if (st != MK_OK) {
    mk_free(raw);
    throwMkError(st, "failed to load mindfall_base_fingerprint.json");
  }
  const std::span<const uint8_t> span(raw, rawLen);
  ParsedManifestFields parsed;
  try {
    parsed = parseBaseFingerprintJson(span);
  } catch (...) {
    mk_free(raw);
    throw;
  }
  mk_free(raw);
  if (!parsed.baseFpVoBasisSha256 || parsed.baseFpVoBasisSha256->empty()) {
    throw Error(ErrorKind::Security, "mindfall_base_fingerprint.json missing vo_basis_sha256");
  }
  requireValidHex64(*parsed.baseFpVoBasisSha256, "model mindfall_base_fingerprint.json vo_basis_sha256");
  if (expectedBaseFingerprint) {
    requireValidHex64(*expectedBaseFingerprint, "configured expected_base_fingerprint");
    if (!mk_ct_eq_hex32(expectedBaseFingerprint->c_str(), parsed.baseFpVoBasisSha256->c_str())) {
      throw Error(ErrorKind::Security,
                  "configured --mongrel-kv-expected-base-fingerprint disagrees with model directory mindfall_base_fingerprint.json");
    }
  } else {
    expectedBaseFingerprint = *parsed.baseFpVoBasisSha256;
  }
  if (parsed.baseFpIsOscarRvFolded) expectedIsOscarRvFolded = *parsed.baseFpIsOscarRvFolded;
  return true;
}

TargetSpec TargetSpec::boltE4b(KvFormatHint kvFmt) {
  TargetSpec t;
  t.kind = TargetKind::HybridSparseAttention;
  t.family = "Bolt-E4B";
  t.maxContextTokens = 131'072;
  t.kvFormat = kvFmt;
  t.numLayers = 24;
  t.numKvHeads = MK_BOLT_N_KV_HEADS;
  t.globalHeadDim = MK_BOLT_GLOBAL_HEAD_DIM;
  t.localHeadDim = MK_BOLT_LOCAL_HEAD_DIM;
  t.globalRopeDim = kBoltGlobalRopeDim;
  t.globalRopeBase = kBoltGlobalRopeBase;
  t.ropeStyle = MK_ROPE_PROPORTIONAL;
  t.layerKinds.resize(24, LayerKind::SlidingWindow);
  for (uint16_t lid = 0; lid < 24; ++lid) {
    if (mk_mkkv_is_global_layer(lid)) t.layerKinds[lid] = LayerKind::Global;
  }
  return t;
}

TargetSpec TargetSpec::museGlimmer(KvFormatHint kvFmt) {
  TargetSpec t;
  t.kind = TargetKind::HybridSparseAttention;
  t.family = "Muse-Glimmer-1.5-30B";
  t.maxContextTokens = 1'048'576;
  t.kvFormat = kvFmt;
  t.numLayers = 52;
  t.numKvHeads = 2;
  t.globalHeadDim = 128;
  t.localHeadDim = 128;
  t.globalRopeDim = 0;
  t.ropeStyle = MK_ROPE_NONE;
  t.layerKinds.resize(52, LayerKind::SlidingWindow);
  for (uint16_t lid = 0; lid < 52; ++lid) {
    if (lid % 4u == 3u) t.layerKinds[lid] = LayerKind::Global;
  }
  return t;
}

TargetSpec TargetSpec::qwen4_35b(KvFormatHint kvFmt, StateFormatHint stFmt) {
  TargetSpec t;
  t.kind = TargetKind::QwenHybrid;
  t.family = "Qwen4-35B-A3B";
  t.maxContextTokens = 1'048'576;
  t.kvFormat = kvFmt;
  t.stateFormat = stFmt;
  t.hidden = 2048;
  t.numLayers = 40;
  t.nQsa = 10;
  t.nGdn = 30;
  t.numKvHeads = 2;
  t.globalHeadDim = 256;
  t.idxHd = 128;
  t.idxKpool = 4;
  t.pleIndex = 1;
  t.hc = 4;
  t.gdnNk = 16;
  t.gdnNv = 32;
  t.gdnDk = 128;
  t.gdnDv = 128;
  t.gdnDconv = 4;
  t.pleConvK = 4;
  t.pleNgram = 3;
  t.pleEosToken = 248044;
  t.vocab = 248320;
  t.layerKinds.resize(40, LayerKind::Gdn);
  for (uint16_t lid = 0; lid < 40; ++lid) {
    if ((lid + 1u) % 4u == 0u) t.layerKinds[lid] = LayerKind::Qsa;
  }
  return t;
}

TargetSpec TargetSpec::qwen3_8FlashNext(KvFormatHint kvFmt, StateFormatHint stFmt) {
  TargetSpec t = qwen4_35b(kvFmt, stFmt);
  t.family = "Qwen3.8-Flash-Next";
  t.maxContextTokens = 262'144;
  t.hidden = 2560;
  t.numLayers = 48;
  t.nQsa = 12;
  t.nGdn = 36;
  t.gdnNv = 48;
  t.layerKinds.assign(48, LayerKind::Gdn);
  for (uint16_t lid = 0; lid < 48; ++lid) {
    if ((lid + 1u) % 4u == 0u) t.layerKinds[lid] = LayerKind::Qsa;
  }
  return t;
}

TargetSpec TargetSpec::fromMhspPage(const mk_mhsp_page_t &page,
                                    KvFormatHint kvFmt,
                                    StateFormatHint stFmt) {
  TargetSpec t;
  t.kind = TargetKind::QwenHybrid;
  t.family = "Qwen4-Custom";
  t.kvFormat = kvFmt;
  t.stateFormat = stFmt;
  t.maxContextTokens = std::max(page.envelope.tmax, page.envelope.n_pos);
  t.hidden = page.header.hidden;
  t.numLayers = static_cast<uint16_t>(page.header.n_layers);
  t.nQsa = page.header.n_qsa;
  t.nGdn = page.header.n_gdn;
  t.numKvHeads = static_cast<uint16_t>(page.header.n_kv_heads);
  t.globalHeadDim = static_cast<uint16_t>(page.header.head_dim);
  t.idxHd = page.header.idx_hd;
  t.idxKpool = page.header.idx_kpool;
  t.pleIndex = page.header.ple_index;
  t.hc = page.header.hc;
  t.gdnNk = page.header.gdn_nk;
  t.gdnNv = page.header.gdn_nv;
  t.gdnDk = page.header.gdn_dk;
  t.gdnDv = page.header.gdn_dv;
  t.gdnDconv = page.header.gdn_dconv;
  t.pleConvK = page.header.ple_conv_k;
  t.pleNgram = page.header.ple_ngram;
  t.vocab = page.header.vocab;
  t.layerKinds.assign(page.header.n_layers, LayerKind::Gdn);
  for (size_t i = 0; i < page.n_layer_rows; ++i) {
    const auto &row = page.layers[i].row;
    if (row.layer_type == MK_MHSP_LAYER_TYPE_QSA && row.layer_id < t.layerKinds.size()) {
      t.layerKinds[row.layer_id] = LayerKind::Qsa;
    }
  }
  return t;
}

TargetSpec TargetSpec::fromChspPage(const mk_chsp_page_t &page, KvFormatHint kvFmt) {
  TargetSpec t;
  t.kind = TargetKind::Cascade3;
  t.family = "Cascade-3";
  t.kvFormat = kvFmt;
  t.maxContextTokens = std::max(page.envelope.tmax, page.envelope.n_pos);
  t.hidden = page.header.hidden;
  t.nMamba = page.header.n_mamba;
  t.nAttn = page.header.n_attn;
  t.nHeads = page.header.n_heads;
  t.numKvHeads = static_cast<uint16_t>(page.header.n_kv_heads);
  t.globalHeadDim = static_cast<uint16_t>(page.header.head_dim);
  t.ropeDim = page.header.rope_dim;
  t.ssmConvKernel = page.header.ssm_conv_kernel;
  t.ssmInnerSize = page.header.ssm_inner_size;
  t.ssmNGroups = page.header.ssm_n_groups;
  t.ssmStateSize = page.header.ssm_state_size;
  t.ssmNHeads = page.header.ssm_n_heads;
  t.ssmHeadDim = page.header.ssm_head_dim;
  t.layerPattern.assign(reinterpret_cast<const char *>(page.header.layer_pattern),
                        page.header.layer_pattern_len);
  return t;
}

TargetSpec TargetSpec::unsupported(std::string familyName) {
  TargetSpec t;
  t.kind = TargetKind::Unsupported;
  t.family = std::move(familyName);
  return t;
}

void SparseMkkvHydration::scrub() noexcept {
  for (auto &layer : layers) {
    scrubVector(layer.kHtd);
    scrubVector(layer.vHtd);
  }
  layers.clear();
  totalTokens = 0u;
  swaSkipTokens = 0u;
}

void Qwen4MhspHydration::scrub() noexcept {
  for (auto &q : qsaLayers) {
    scrubVector(q.kHtd);
    scrubVector(q.vHtd);
    scrubVector(q.rawIndexTail);
    scrubVector(q.pooledIndexKeys);
  }
  qsaLayers.clear();
  for (auto &g : gdnLayers) {
    scrubVector(g.convState);
    scrubVector(g.recurrentState);
  }
  gdnLayers.clear();
  scrubVector(pleConv);
  scrubVector(pleTokenHistory);
  scrubVector(lastHNextn);
  nPos = 0u;
}

void CascadeChspHydration::scrub() noexcept {
  for (auto &m : mambaLayers) {
    scrubVector(m.convState);
    scrubVector(m.ssmState);
  }
  mambaLayers.clear();
  for (auto &a : attnLayers) {
    scrubVector(a.kHtd);
    scrubVector(a.vHtd);
  }
  attnLayers.clear();
  scrubVector(lastHidden);
  nPos = 0u;
}

std::string escapeStandardCacheSalt(std::string_view salt) {
  if (salt.find('\0') != std::string_view::npos) {
    throw Error(ErrorKind::Security, "cache_salt must not contain NUL bytes");
  }
  constexpr std::string_view kReserved = "mongrelkv:";
  if (salt.size() >= kReserved.size()) {
    bool match = true;
    for (size_t i = 0; i < kReserved.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(salt[i])) != kReserved[i]) {
        match = false;
        break;
      }
    }
    if (match) return "standard:" + std::string(salt);
  }
  return std::string(salt);
}

IsolationToken computeIsolationToken(
    std::optional<std::string_view> tenantId,
    std::span<const std::string> pageSha256s,
    std::optional<std::string_view> systemPromptSha256,
    std::optional<std::string_view> baseFingerprintHex,
    uint32_t startPos) {
  const auto checkNoNul = [](std::string_view s, std::string_view label) {
    if (s.find('\0') != std::string_view::npos) {
      throw Error(ErrorKind::Security,
                  "isolation salt " + std::string(label) + " must not contain NUL bytes");
    }
  };
  const std::string_view tenant = tenantId.value_or("");
  checkNoNul(tenant, "tenant_id");
  const std::string_view sysRaw = systemPromptSha256.value_or("");
  checkNoNul(sysRaw, "system_prompt_sha256");
  const std::string_view bfpRaw = baseFingerprintHex.value_or("");
  checkNoNul(bfpRaw, "base_fingerprint");
  const std::string normSys = trimLowerAscii(sysRaw);
  const std::string normBfp = trimLowerAscii(bfpRaw);

  // Normative MongrelKV §5 cross-language prefix-cache isolation binary transcript.
  mk_sha256_ctx_t ctx;
  mk_sha256_init(&ctx);
  constexpr std::string_view kDomain = "mongrelkv:salt_v1:";
  constexpr uint8_t kNul = 0u;
  mk_sha256_update(&ctx, reinterpret_cast<const uint8_t *>(kDomain.data()), kDomain.size());
  if (!tenant.empty()) {
    mk_sha256_update(&ctx, reinterpret_cast<const uint8_t *>(tenant.data()), tenant.size());
  }
  mk_sha256_update(&ctx, &kNul, 1u);
  const uint8_t lePos[4] = {
      static_cast<uint8_t>(startPos & 0xFFu),
      static_cast<uint8_t>((startPos >> 8u) & 0xFFu),
      static_cast<uint8_t>((startPos >> 16u) & 0xFFu),
      static_cast<uint8_t>((startPos >> 24u) & 0xFFu),
  };
  mk_sha256_update(&ctx, lePos, sizeof(lePos));
  mk_sha256_update(&ctx, &kNul, 1u);
  if (!normSys.empty()) {
    mk_sha256_update(&ctx, reinterpret_cast<const uint8_t *>(normSys.data()), normSys.size());
  }
  mk_sha256_update(&ctx, &kNul, 1u);
  if (!normBfp.empty()) {
    mk_sha256_update(&ctx, reinterpret_cast<const uint8_t *>(normBfp.data()), normBfp.size());
  }
  for (const std::string &sha : pageSha256s) {
    checkNoNul(sha, "page_sha256");
    const std::string normSha = trimLowerAscii(sha);
    mk_sha256_update(&ctx, &kNul, 1u);
    if (!normSha.empty()) {
      mk_sha256_update(&ctx, reinterpret_cast<const uint8_t *>(normSha.data()), normSha.size());
    }
  }

  uint8_t digest[MK_SHA256_BYTES];
  mk_sha256_final(&ctx, digest);
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_hex_encode(digest, MK_SHA256_BYTES, hex);

  IsolationToken token;
  token.isolationKey = "mongrelkv:" + std::string(hex, MK_SHA256_HEX_LEN);
  token.saltLo = readLeU64(digest);
  token.saltHi = readLeU64(digest + 8u);
  return token;
}

std::vector<float> extractMhspRawIndexTail(
    std::span<const float> ring, uint32_t nPos, uint32_t stride, uint32_t idxHd) {
  const size_t expected = MK_MHSP_INDEXER_RING_ENTRIES * size_t{idxHd};
  if (ring.size() != expected) {
    throw Error(ErrorKind::Validation, "MHSP indexer ring length does not match 64 * idx_hd");
  }
  const uint32_t effStride = std::max(stride, uint32_t{1});
  const uint32_t rem = nPos % effStride;
  std::vector<float> tail(size_t{rem} * idxHd, 0.0f);
  const uint32_t basePos = nPos - rem;
  for (uint32_t m = 0; m < rem; ++m) {
    const size_t slot = (basePos + m) & (MK_MHSP_INDEXER_RING_ENTRIES - 1u);
    std::memcpy(tail.data() + size_t{m} * idxHd,
                ring.data() + slot * idxHd,
                size_t{idxHd} * sizeof(float));
  }
  return tail;
}

std::vector<int64_t> trailingPleTokenHistory(
    std::span<const int32_t> tokHist, uint32_t ngramSize, int64_t eosTokenId) {
  const size_t contextLen = ngramSize > 0u ? size_t{ngramSize - 1u} : 0u;
  if (contextLen == 0u) return {};
  if (tokHist.size() >= contextLen) {
    std::vector<int64_t> out(contextLen);
    const size_t start = tokHist.size() - contextLen;
    for (size_t i = 0; i < contextLen; ++i) out[i] = tokHist[start + i];
    return out;
  }
  std::vector<int64_t> out(contextLen, eosTokenId);
  const size_t pad = contextLen - tokHist.size();
  for (size_t i = 0; i < tokHist.size(); ++i) out[pad + i] = tokHist[i];
  return out;
}

std::vector<uint16_t> narrowF32Checked(std::span<const float> values, bool toFp16) {
  std::vector<uint16_t> out;
  out.reserve(values.size());
  for (float v : values) {
    uint16_t bits = 0u;
    const mk_status_t st = toFp16 ? mk_f32_to_f16_finite(v, &bits) : mk_f32_to_bf16_finite(v, &bits);
    if (st != MK_OK) throwMkError(st, "non-finite or out-of-range activation narrowing");
    out.push_back(bits);
  }
  return out;
}

HydratedPrefix loadAndHydrate(
    const Policy &policy,
    const TargetSpec &target,
    std::span<const PageSpec> specs,
    std::optional<std::string_view> requestSystemPromptSha256) {
  if (!policy.enabled()) {
    throw Error(ErrorKind::Disabled,
                "MongrelKV page loading is disabled; pass --enable-mongrel-kv-dir <DIR>");
  }
  if (specs.empty()) {
    throw Error(ErrorKind::InvalidRequest, "at least one MongrelKV page spec is required");
  }
  if (specs.size() > policy.maxPagesPerRequest) {
    throw Error(ErrorKind::InvalidRequest, "requested page count exceeds maxPagesPerRequest");
  }

  LoadedPageBundle first = loadBundle(policy, specs[0]);
  const mk_format_t fmt = mk_detect_format(first.blob.data(), first.blob.size());
  switch (fmt) {
  case MK_FORMAT_MKKV: {
    if (target.kind != TargetKind::HybridSparseAttention) {
      verifyBundleSecurity(policy, specs[0], first, requestSystemPromptSha256);
      MkkvPageGuard probe;
      const mk_status_t pst = mk_mkkv_parse(
          first.blob.data(), first.blob.size(), policy.strictBoltGeometry ? 1 : 0, &probe.page);
      if (pst != MK_OK) throwMkError(pst, "MKKV binary parse failed");
      validateMkkvCanonicalInt8(probe.page);
      throw Error(ErrorKind::UnsupportedArchitecture,
                  "MKKV pages are unsupported on Splash target family " + target.family);
    }
    std::vector<LoadedPageBundle> bundles;
    bundles.reserve(specs.size());
    bundles.push_back(std::move(first));
    for (size_t i = 1; i < specs.size(); ++i) {
      LoadedPageBundle next = loadBundle(policy, specs[i]);
      if (mk_detect_format(next.blob.data(), next.blob.size()) != MK_FORMAT_MKKV) {
        throw Error(ErrorKind::InvalidRequest, "cannot mix non-MKKV pages inside mongrel_kv_pages");
      }
      bundles.push_back(std::move(next));
    }
    return hydrateMkkv(policy, target, specs, bundles, requestSystemPromptSha256);
  }
  case MK_FORMAT_MHSP: {
    if (target.kind != TargetKind::QwenHybrid) {
      verifyBundleSecurity(policy, specs[0], first, requestSystemPromptSha256);
      MhspPageGuard probe;
      const mk_status_t pst = mk_mhsp_decode(first.blob.data(), first.blob.size(), &probe.page);
      if (pst != MK_OK) throwMkError(pst, "MHSP binary decode failed");
      validateMhspInternalInvariants(probe.page);
      verifyHybridManifestAndEnvelope(policy, specs[0], first, probe.page.envelope);
      throw Error(ErrorKind::UnsupportedArchitecture,
                  "MHSP Qwen4 hybrid-state pages are unsupported on Splash target family " + target.family);
    }
    if (specs.size() > 1u) {
      throw Error(ErrorKind::InvalidRequest,
                  "MHSP pages cannot be composed in multi-page mongrel_kv_pages");
    }
    if (specs[0].posOffset && *specs[0].posOffset != 0u) {
      throw Error(ErrorKind::Validation, "MHSP pages require pos_offset == 0");
    }
    return hydrateMhsp(policy, target, specs[0], first, requestSystemPromptSha256);
  }
  case MK_FORMAT_CHSP: {
    if (target.kind != TargetKind::Cascade3) {
      verifyBundleSecurity(policy, specs[0], first, requestSystemPromptSha256);
      ChspPageGuard probe;
      const mk_status_t pst = mk_chsp_decode(first.blob.data(), first.blob.size(), &probe.page);
      if (pst != MK_OK) throwMkError(pst, "CHSP binary decode failed");
      validateChspInternalInvariants(probe.page);
      verifyHybridManifestAndEnvelope(policy, specs[0], first, probe.page.envelope);
      throw Error(ErrorKind::UnsupportedArchitecture,
                  "CHSP Cascade 3 pages are unsupported on Splash target family " + target.family);
    }
    if (specs.size() > 1u) {
      throw Error(ErrorKind::InvalidRequest,
                  "CHSP pages cannot be composed in multi-page mongrel_kv_pages");
    }
    if (specs[0].posOffset && *specs[0].posOffset != 0u) {
      throw Error(ErrorKind::Validation, "CHSP pages require pos_offset == 0");
    }
    return hydrateChsp(policy, target, specs[0], first, requestSystemPromptSha256);
  }
  default:
    throw Error(ErrorKind::Validation, "unrecognized MongrelKV binary page magic");
  }
}

} // namespace splash::mongrelkv

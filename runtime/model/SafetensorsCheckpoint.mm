#include "model/SafetensorsCheckpoint.hpp"
#include "Checked.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

constexpr uint64_t kMaxHeaderBytes = 100'000'000;
constexpr uint64_t kMaxMetadataBytes = uint64_t{256} << 20;
constexpr size_t kMaxTensors = size_t{1} << 20;
constexpr size_t kInitialProbeBytes = 64u << 10;
constexpr size_t kHeaderReadAlign = 4096u;
static_assert(kInitialProbeBytes % kHeaderReadAlign == 0u);
constexpr uint64_t kMaxSafeInteger = 9007199254740991ULL; // 2^53 - 1
constexpr uint32_t kEmptyHashSlot = std::numeric_limits<uint32_t>::max();
constexpr int kMaxSkipDepth = 64;

[[nodiscard]] uint64_t hashStringView(std::string_view text) noexcept {
  // Word-at-a-time 64-bit hash with Murmur3 finalizer for fast O(1) tensor name lookups.
  const char *data = text.data();
  size_t len = text.size();
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(len) * 0xbf58476d1ce4e5b9ULL);
  while (len >= 8u) {
    uint64_t word = 0;
    std::memcpy(&word, data, sizeof(word));
    h ^= word * 0x94d049bb133111ebULL;
    h = std::rotl(h, 27) * 0xbf58476d1ce4e5b9ULL;
    data += 8u;
    len -= 8u;
  }
  if (len) {
    uint64_t tail = 0;
    std::memcpy(&tail, data, len);
    h ^= tail * 0x94d049bb133111ebULL;
  }
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return h;
}

uint32_t elementBytes(std::string_view type) {
  if (type == "BF16" || type == "F16" || type == "I16" || type == "U16") return 2;
  if (type == "F32" || type == "I32" || type == "U32") return 4;
  if (type == "F64" || type == "I64" || type == "U64") return 8;
  if (type == "BOOL" || type == "I8" || type == "U8" || type == "F8_E4M3") return 1;
  throw WeightStoreError("unsupported safetensors dtype: " + std::string(type));
}

constexpr std::pair<std::string_view, TrellisCode> kOqhFormats[] = {
    {"t2", TrellisT2}, {"t2p5", TrellisT2p5}, {"t3", TrellisT3}, {"t3p5", TrellisT3p5},
    {"t4", TrellisT4}, {"t5", TrellisT5}, {"t6", TrellisT6},
};

enum class BudgetAbort : uint8_t {
  None = 0,
  Metadata,
  Tensors,
};

struct AlignedBuffer final {
  std::unique_ptr<uint8_t, decltype(&std::free)> memory{nullptr, &std::free};
  size_t capacity = 0;

  void ensure(size_t bytes) {
    if (!bytes || bytes <= capacity)
      return;
    if (bytes > std::numeric_limits<size_t>::max() - (kHeaderReadAlign - 1u))
      throw std::bad_alloc();
    const size_t aligned = (bytes + kHeaderReadAlign - 1u) & ~(kHeaderReadAlign - 1u);
    void *ptr = nullptr;
    if (posix_memalign(&ptr, kHeaderReadAlign, aligned) != 0)
      throw std::bad_alloc();
    memory.reset(static_cast<uint8_t *>(ptr));
    capacity = aligned;
  }

  [[nodiscard]] uint8_t *data() noexcept { return memory.get(); }
};

struct TensorEntry final {
  std::string name;
  uint64_t nameHash = 0;
  SourceTensor tensor;
};

// Strict RFC-8259 zero-ObjC safetensors header JSON parser.
class HeaderParser final {
public:
  HeaderParser(const char *data, size_t size) noexcept : cur_(data), end_(data + size) {}

  [[nodiscard]] BudgetAbort parseRoot(const WeightSource &file, uint64_t dataBytes, std::vector<TensorEntry> &out,
                                      size_t &tensorsSeen, std::atomic<size_t> &totalTensors, bool &hasOverlap) {
    skipWs();
    if (cur_ == end_ || *cur_ != '{')
      throw WeightStoreError("invalid safetensors JSON object");
    ++cur_;
    skipWs();
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    std::vector<uint32_t> shardSeen;
    size_t shardSeenMask = 0;
    const auto ensureShardSeen = [&](size_t nextCount) {
      const size_t want = std::max<size_t>(16u, std::bit_ceil(nextCount * 2u));
      if (want <= shardSeen.size()) return;
      std::vector<uint32_t> grown(want, kEmptyHashSlot);
      const size_t newMask = want - 1u;
      for (const uint32_t idx : shardSeen) {
        if (idx == kEmptyHashSlot) continue;
        size_t pos = static_cast<size_t>(out[idx].nameHash) & newMask;
        while (grown[pos] != kEmptyHashSlot) pos = (pos + 1u) & newMask;
        grown[pos] = idx;
      }
      shardSeen = std::move(grown);
      shardSeenMask = newMask;
    };
    bool seenMetadata = false;
    if (cur_ != end_ && *cur_ == '}') {
      ++cur_;
      skipWs();
      if (cur_ != end_)
        throw WeightStoreError("invalid safetensors JSON object");
      return BudgetAbort::None;
    }
    for (;;) {
      skipWs();
      bool keyHasNul = false;
      std::string key = parseString(keyHasNul, "invalid tensor name");
      if (keyHasNul || key.size() > 1024u)
        throw WeightStoreError("invalid tensor name");
      skipWs();
      if (cur_ == end_ || *cur_ != ':')
        throw WeightStoreError("invalid safetensors JSON object");
      ++cur_;
      skipWs();
      if (key == "__metadata__") {
        if (seenMetadata)
          throw WeightStoreError("invalid safetensors JSON object");
        seenMetadata = true;
        skipValue(0);
      } else {
        ++tensorsSeen;
        if (tensorsSeen > kMaxTensors)
          throw WeightStoreError("source tensor metadata exceeds bounds");
        if (totalTensors.fetch_add(1u, std::memory_order_relaxed) >= kMaxTensors)
          return BudgetAbort::Tensors;
        SourceTensor tensor = parseTensorRecord(file, dataBytes);
        const uint64_t h = hashStringView(key);
        ensureShardSeen(out.size() + 1u);
        size_t pos = static_cast<size_t>(h) & shardSeenMask;
        while (shardSeen[pos] != kEmptyHashSlot) {
          const TensorEntry &prev = out[shardSeen[pos]];
          if (prev.nameHash == h && prev.name == key)
            throw WeightStoreError("duplicate source tensor: " + key);
          pos = (pos + 1u) & shardSeenMask;
        }
        shardSeen[pos] = static_cast<uint32_t>(out.size());
        if (tensor.bytes)
          ranges.emplace_back(tensor.offset, tensor.offset + tensor.bytes);
        out.push_back({std::move(key), h, std::move(tensor)});
      }
      skipWs();
      if (cur_ == end_)
        throw WeightStoreError("invalid safetensors JSON object");
      if (*cur_ == ',') {
        ++cur_;
        continue;
      }
      if (*cur_ == '}') {
        ++cur_;
        break;
      }
      throw WeightStoreError("invalid safetensors JSON object");
    }
    skipWs();
    if (cur_ != end_)
      throw WeightStoreError("invalid safetensors JSON object");
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
      if (ranges[i].first < ranges[i - 1].second) {
        hasOverlap = true;
        break;
      }
    }
    return BudgetAbort::None;
  }

private:
  void skipWs() noexcept {
    while (cur_ < end_) {
      const unsigned char c = static_cast<unsigned char>(*cur_);
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
        ++cur_;
      else
        break;
    }
  }

  static void appendUtf8(std::string &out, uint32_t cp) {
    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  uint16_t parseHex4() {
    if (end_ - cur_ < 4)
      throw WeightStoreError("invalid safetensors JSON object");
    uint16_t value = 0;
    for (int i = 0; i < 4; ++i) {
      const unsigned char c = static_cast<unsigned char>(*cur_++);
      uint16_t nibble = 0;
      if (c >= '0' && c <= '9') nibble = static_cast<uint16_t>(c - '0');
      else if (c >= 'a' && c <= 'f') nibble = static_cast<uint16_t>(10 + (c - 'a'));
      else if (c >= 'A' && c <= 'F') nibble = static_cast<uint16_t>(10 + (c - 'A'));
      else throw WeightStoreError("invalid safetensors JSON object");
      value = static_cast<uint16_t>((value << 4) | nibble);
    }
    return value;
  }

  void consumeValidUtf8() {
    if (cur_ >= end_)
      throw WeightStoreError("invalid safetensors JSON object");
    const unsigned char b0 = static_cast<unsigned char>(*cur_);
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
      if (end_ - cur_ < 2)
        throw WeightStoreError("invalid safetensors JSON object");
      const unsigned char b1 = static_cast<unsigned char>(cur_[1]);
      if ((b1 & 0xC0u) != 0x80u)
        throw WeightStoreError("invalid safetensors JSON object");
      cur_ += 2;
      return;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
      if (end_ - cur_ < 3)
        throw WeightStoreError("invalid safetensors JSON object");
      const unsigned char b1 = static_cast<unsigned char>(cur_[1]);
      const unsigned char b2 = static_cast<unsigned char>(cur_[2]);
      const bool validB1 = b0 == 0xE0u ? (b1 >= 0xA0u && b1 <= 0xBFu)
                         : b0 == 0xEDu ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                       : ((b1 & 0xC0u) == 0x80u);
      if (!validB1 || (b2 & 0xC0u) != 0x80u)
        throw WeightStoreError("invalid safetensors JSON object");
      cur_ += 3;
      return;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
      if (end_ - cur_ < 4)
        throw WeightStoreError("invalid safetensors JSON object");
      const unsigned char b1 = static_cast<unsigned char>(cur_[1]);
      const unsigned char b2 = static_cast<unsigned char>(cur_[2]);
      const unsigned char b3 = static_cast<unsigned char>(cur_[3]);
      const bool validB1 = b0 == 0xF0u ? (b1 >= 0x90u && b1 <= 0xBFu)
                         : b0 == 0xF4u ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                       : ((b1 & 0xC0u) == 0x80u);
      if (!validB1 || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u)
        throw WeightStoreError("invalid safetensors JSON object");
      cur_ += 4;
      return;
    }
    throw WeightStoreError("invalid safetensors JSON object");
  }

  std::string parseString(bool &hasNul, const char *typeError) {
    if (cur_ == end_ || *cur_ != '"')
      throw WeightStoreError(typeError);
    ++cur_;
    const char *const start = cur_;
    // Fast path for unescaped ASCII/UTF-8 strings (99.99% of safetensors keys and dtypes).
    while (cur_ < end_) {
      const unsigned char c = static_cast<unsigned char>(*cur_);
      if (c < 0x80u) {
        if (c == '"') {
          std::string result(start, static_cast<size_t>(cur_ - start));
          ++cur_;
          return result;
        }
        if (c == '\\')
          break;
        if (c < 0x20u)
          throw WeightStoreError("invalid safetensors JSON object");
        ++cur_;
      } else {
        consumeValidUtf8();
      }
    }
    if (cur_ == end_)
      throw WeightStoreError("invalid safetensors JSON object");

    std::string result(start, static_cast<size_t>(cur_ - start));
    while (cur_ < end_) {
      const unsigned char c = static_cast<unsigned char>(*cur_);
      if (c >= 0x80u) {
        const char *const seqStart = cur_;
        consumeValidUtf8();
        result.append(seqStart, static_cast<size_t>(cur_ - seqStart));
        continue;
      }
      ++cur_;
      if (c == '"')
        return result;
      if (c < 0x20u)
        throw WeightStoreError("invalid safetensors JSON object");
      if (c != '\\') {
        result.push_back(static_cast<char>(c));
        continue;
      }
      if (cur_ == end_)
        throw WeightStoreError("invalid safetensors JSON object");
      const char esc = *cur_++;
      switch (esc) {
      case '"': result.push_back('"'); break;
      case '\\': result.push_back('\\'); break;
      case '/': result.push_back('/'); break;
      case 'b': result.push_back('\b'); break;
      case 'f': result.push_back('\f'); break;
      case 'n': result.push_back('\n'); break;
      case 'r': result.push_back('\r'); break;
      case 't': result.push_back('\t'); break;
      case 'u': {
        uint32_t cp = parseHex4();
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
          if (end_ - cur_ < 2 || cur_[0] != '\\' || cur_[1] != 'u')
            throw WeightStoreError("invalid safetensors JSON object");
          cur_ += 2;
          const uint32_t low = parseHex4();
          if (low < 0xDC00u || low > 0xDFFFu)
            throw WeightStoreError("invalid safetensors JSON object");
          cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
          throw WeightStoreError("invalid safetensors JSON object");
        }
        if (cp == 0u)
          hasNul = true;
        appendUtf8(result, cp);
        break;
      }
      default:
        throw WeightStoreError("invalid safetensors JSON object");
      }
    }
    throw WeightStoreError("invalid safetensors JSON object");
  }

  uint64_t parseMetadataUint64() {
    skipWs();
    if (cur_ == end_)
      throw WeightStoreError("invalid safetensors JSON object");
    const char first = *cur_;
    if (first != '-' && (first < '0' || first > '9')) {
      // Non-numeric JSON literal (true, false, null, string, array, object) -> requires integer.
      skipValue(0);
      throw WeightStoreError("safetensors metadata requires an integer");
    }
    const char *const start = cur_;
    if (*cur_ == '-')
      ++cur_;
    if (cur_ == end_)
      throw WeightStoreError("invalid safetensors JSON object");
    if (*cur_ == '0') {
      ++cur_;
      if (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9')
        throw WeightStoreError("invalid safetensors JSON object");
    } else if (*cur_ >= '1' && *cur_ <= '9') {
      while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9')
        ++cur_;
    } else {
      throw WeightStoreError("invalid safetensors JSON object");
    }
    const char *const intEnd = cur_;
    bool hasFractionOrExp = false;
    const char *fracBegin = nullptr, *fracEnd = nullptr;
    if (cur_ < end_ && *cur_ == '.') {
      hasFractionOrExp = true;
      ++cur_;
      fracBegin = cur_;
      if (cur_ == end_ || *cur_ < '0' || *cur_ > '9')
        throw WeightStoreError("invalid safetensors JSON object");
      while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9')
        ++cur_;
      fracEnd = cur_;
    }
    const char *expBegin = nullptr, *expEnd = nullptr;
    if (cur_ < end_ && (*cur_ == 'e' || *cur_ == 'E')) {
      hasFractionOrExp = true;
      ++cur_;
      expBegin = cur_;
      if (cur_ < end_ && (*cur_ == '+' || *cur_ == '-'))
        ++cur_;
      if (cur_ == end_ || *cur_ < '0' || *cur_ > '9')
        throw WeightStoreError("invalid safetensors JSON object");
      while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9')
        ++cur_;
      expEnd = cur_;
    }
    if (first == '-')
      throw WeightStoreError("invalid safetensors integer");
    if (!hasFractionOrExp) {
      uint64_t value = 0;
      const auto [ptr, ec] = std::from_chars(start, cur_, value);
      if (ec != std::errc{} || ptr != cur_ || value > kMaxSafeInteger)
        throw WeightStoreError("invalid safetensors integer");
      return value;
    }
    // Exact decimal integer validation without IEEE-754 rounding (e.g. 4.0 and 1.25e2 pass, 1.00000000000000001 fails).
    std::string digits;
    digits.reserve(static_cast<size_t>((intEnd - start) + (fracEnd - fracBegin)));
    digits.append(start, static_cast<size_t>(intEnd - start));
    if (fracBegin)
      digits.append(fracBegin, static_cast<size_t>(fracEnd - fracBegin));
    const size_t firstNonZero = digits.find_first_not_of('0');
    if (firstNonZero == std::string::npos)
      return 0;
    const size_t lastNonZero = digits.find_last_not_of('0');
    int64_t exp10 = 0;
    if (expBegin) {
      const char *p = (*expBegin == '+') ? expBegin + 1 : expBegin;
      const auto [ptr, ec] = std::from_chars(p, expEnd, exp10);
      if (ec != std::errc{} || ptr != expEnd)
        throw WeightStoreError("invalid safetensors integer");
    }
    constexpr int64_t kMaxAdjust = static_cast<int64_t>(kMaxHeaderBytes) + 20;
    if (exp10 < -kMaxAdjust || exp10 > kMaxAdjust)
      throw WeightStoreError("invalid safetensors integer");
    if (fracBegin)
      exp10 -= static_cast<int64_t>(fracEnd - fracBegin);
    exp10 += static_cast<int64_t>(digits.size() - 1u - lastNonZero);
    if (exp10 < 0 || exp10 > 20)
      throw WeightStoreError("invalid safetensors integer");
    uint64_t value = 0;
    for (size_t i = firstNonZero; i <= lastNonZero; ++i) {
      const uint64_t d = static_cast<uint64_t>(digits[i] - '0');
      if (value > (kMaxSafeInteger - d) / 10u)
        throw WeightStoreError("invalid safetensors integer");
      value = value * 10u + d;
    }
    for (int64_t e = 0; e < exp10; ++e) {
      if (value > kMaxSafeInteger / 10u)
        throw WeightStoreError("invalid safetensors integer");
      value *= 10u;
    }
    return value;
  }

  void skipValue(int depth) {
    if (depth > kMaxSkipDepth)
      throw WeightStoreError("invalid safetensors JSON object");
    skipWs();
    if (cur_ == end_)
      throw WeightStoreError("invalid safetensors JSON object");
    const char c = *cur_;
    if (c == '"') {
      bool ignoredNul = false;
      static_cast<void>(parseString(ignoredNul, "invalid safetensors JSON object"));
      return;
    }
    if (c == '{') {
      ++cur_;
      skipWs();
      if (cur_ < end_ && *cur_ == '}') {
        ++cur_;
        return;
      }
      for (;;) {
        skipWs();
        bool ignoredNul = false;
        static_cast<void>(parseString(ignoredNul, "invalid safetensors JSON object"));
        skipWs();
        if (cur_ == end_ || *cur_ != ':')
          throw WeightStoreError("invalid safetensors JSON object");
        ++cur_;
        skipValue(depth + 1);
        skipWs();
        if (cur_ == end_)
          throw WeightStoreError("invalid safetensors JSON object");
        if (*cur_ == ',') {
          ++cur_;
          continue;
        }
        if (*cur_ == '}') {
          ++cur_;
          return;
        }
        throw WeightStoreError("invalid safetensors JSON object");
      }
    }
    if (c == '[') {
      ++cur_;
      skipWs();
      if (cur_ < end_ && *cur_ == ']') {
        ++cur_;
        return;
      }
      for (;;) {
        skipValue(depth + 1);
        skipWs();
        if (cur_ == end_)
          throw WeightStoreError("invalid safetensors JSON object");
        if (*cur_ == ',') {
          ++cur_;
          continue;
        }
        if (*cur_ == ']') {
          ++cur_;
          return;
        }
        throw WeightStoreError("invalid safetensors JSON object");
      }
    }
    if (c == 't') {
      if (end_ - cur_ < 4 || std::memcmp(cur_, "true", 4) != 0)
        throw WeightStoreError("invalid safetensors JSON object");
      cur_ += 4;
      return;
    }
    if (c == 'f') {
      if (end_ - cur_ < 5 || std::memcmp(cur_, "false", 5) != 0)
        throw WeightStoreError("invalid safetensors JSON object");
      cur_ += 5;
      return;
    }
    if (c == 'n') {
      if (end_ - cur_ < 4 || std::memcmp(cur_, "null", 4) != 0)
        throw WeightStoreError("invalid safetensors JSON object");
      cur_ += 4;
      return;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      if (*cur_ == '-')
        ++cur_;
      if (cur_ == end_)
        throw WeightStoreError("invalid safetensors JSON object");
      if (*cur_ == '0') {
        ++cur_;
        if (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9')
          throw WeightStoreError("invalid safetensors JSON object");
      } else if (*cur_ >= '1' && *cur_ <= '9') {
        while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9')
          ++cur_;
      } else {
        throw WeightStoreError("invalid safetensors JSON object");
      }
      if (cur_ < end_ && *cur_ == '.') {
        ++cur_;
        if (cur_ == end_ || *cur_ < '0' || *cur_ > '9')
          throw WeightStoreError("invalid safetensors JSON object");
        while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9')
          ++cur_;
      }
      if (cur_ < end_ && (*cur_ == 'e' || *cur_ == 'E')) {
        ++cur_;
        if (cur_ < end_ && (*cur_ == '+' || *cur_ == '-'))
          ++cur_;
        if (cur_ == end_ || *cur_ < '0' || *cur_ > '9')
          throw WeightStoreError("invalid safetensors JSON object");
        while (cur_ < end_ && *cur_ >= '0' && *cur_ <= '9')
          ++cur_;
      }
      return;
    }
    throw WeightStoreError("invalid safetensors JSON object");
  }

  SourceTensor parseTensorRecord(const WeightSource &file, uint64_t dataBytes) {
    skipWs();
    if (cur_ == end_ || *cur_ != '{')
      throw WeightStoreError("invalid safetensors record");
    ++cur_;
    skipWs();

    bool hasDtype = false, hasShape = false, hasOffsets = false;
    bool dtypeHasNul = false;
    std::string dtype;
    std::vector<uint64_t> shape;
    shape.reserve(4);
    uint64_t begin = 0, end = 0;

    if (cur_ == end_ || *cur_ == '}')
      throw WeightStoreError("invalid safetensors record");

    for (;;) {
      skipWs();
      bool fieldHasNul = false;
      const std::string field = parseString(fieldHasNul, "invalid safetensors JSON object");
      skipWs();
      if (cur_ == end_ || *cur_ != ':')
        throw WeightStoreError("invalid safetensors JSON object");
      ++cur_;
      skipWs();

      if (!fieldHasNul && field == "dtype") {
        if (hasDtype || cur_ == end_ || *cur_ != '"')
          throw WeightStoreError("invalid safetensors record");
        dtypeHasNul = false;
        dtype = parseString(dtypeHasNul, "invalid safetensors record");
        hasDtype = true;
      } else if (!fieldHasNul && field == "shape") {
        if (hasShape || cur_ == end_ || *cur_ != '[')
          throw WeightStoreError("invalid safetensors record");
        ++cur_;
        shape.clear();
        skipWs();
        if (cur_ < end_ && *cur_ == ']') {
          ++cur_;
        } else {
          for (;;) {
            if (shape.size() >= 8u)
              throw WeightStoreError("source tensor metadata exceeds bounds");
            shape.push_back(parseMetadataUint64());
            skipWs();
            if (cur_ == end_)
              throw WeightStoreError("invalid safetensors JSON object");
            if (*cur_ == ',') {
              ++cur_;
              continue;
            }
            if (*cur_ == ']') {
              ++cur_;
              break;
            }
            throw WeightStoreError("invalid safetensors JSON object");
          }
        }
        hasShape = true;
      } else if (!fieldHasNul && field == "data_offsets") {
        if (hasOffsets || cur_ == end_ || *cur_ != '[')
          throw WeightStoreError("invalid safetensors record");
        ++cur_;
        skipWs();
        if (cur_ == end_ || *cur_ == ']')
          throw WeightStoreError("invalid safetensors record");
        begin = parseMetadataUint64();
        skipWs();
        if (cur_ == end_ || *cur_ != ',')
          throw WeightStoreError("invalid safetensors record");
        ++cur_;
        end = parseMetadataUint64();
        skipWs();
        if (cur_ == end_ || *cur_ != ']')
          throw WeightStoreError("invalid safetensors record");
        ++cur_;
        hasOffsets = true;
      } else {
        skipValue(0);
      }

      skipWs();
      if (cur_ == end_)
        throw WeightStoreError("invalid safetensors JSON object");
      if (*cur_ == ',') {
        ++cur_;
        continue;
      }
      if (*cur_ == '}') {
        ++cur_;
        break;
      }
      throw WeightStoreError("invalid safetensors JSON object");
    }

    if (!hasDtype || !hasShape || !hasOffsets || dtypeHasNul)
      throw WeightStoreError("invalid safetensors record");

    SourceTensor tensor;
    tensor.file = &file;
    tensor.dtype = std::move(dtype);
    tensor.bytes = elementBytes(tensor.dtype);
    tensor.shape = std::move(shape);
    for (const uint64_t dim : tensor.shape) {
      tensor.bytes = checkedMultiply<WeightStoreError>(tensor.bytes, dim, "source tensor size");
    }
    if (end < begin || end - begin != tensor.bytes || end > dataBytes)
      throw WeightStoreError("safetensors data range is invalid");
    tensor.offset = begin;
    return tensor;
  }

  const char *cur_;
  const char *end_;
};

OqhProjection projection(const SafetensorsCheckpoint &checkpoint, const std::string &name, TrellisCode code) {
  if (!trellis_words(code)) throw WeightStoreError("invalid oQh code for " + name);
  const auto &words = checkpoint.require(name + ".tq_words");
  const auto &scales = checkpoint.require(name + ".tq_rscale");
  const auto &input = checkpoint.require(name + ".tq_isign");
  const auto &output = checkpoint.require(name + ".tq_osign");
  const bool routed = name.find(".mlp.switch_mlp.") != std::string::npos;
  const bool sharedInput = routed && name.ends_with(".gate_up_proj");
  const auto invalid = [&] { return WeightStoreError("inconsistent oQh tensor type or shape: " + name); };
  if (words.dtype != "U32" || scales.dtype != "F32" || input.dtype != "U32" || output.dtype != "U32" ||
      words.shape.size() != (routed ? 3u : 2u) || input.shape.size() != (routed && !sharedInput ? 3u : 2u))
    throw invalid();
  const uint64_t experts = routed ? words.shape[0] : 1;
  const uint64_t rows = words.shape[words.shape.size() - 2];
  const uint64_t blocks = input.shape[input.shape.size() - 2], signs = input.shape.back();
  if (!experts || experts > UINT32_MAX || !rows || rows > UINT32_MAX || rows % TRELLIS_OUTPUT_BLOCK ||
      !std::has_single_bit(signs) || signs > TRELLIS_ROTATION_MAX / 32 || !blocks ||
      blocks > UINT32_MAX / (32 * signs))
    throw invalid();
  const uint32_t rotation = static_cast<uint32_t>(32 * signs);
  const uint32_t columns = static_cast<uint32_t>(blocks * rotation);
  const auto matches = [&](const SourceTensor &tensor, std::vector<uint64_t> shape) {
    if (routed) shape.insert(shape.begin(), experts);
    return tensor.shape == shape;
  };
  // The routed experts may share the input signs of gate/up; everything else is per expert.
  if ((routed && !sharedInput && input.shape[0] != experts) ||
      rotation != std::min(TRELLIS_ROTATION_MAX, columns & -columns) || !matches(scales, {rows}) ||
      !matches(output, {rows / TRELLIS_OUTPUT_BLOCK, TRELLIS_OUTPUT_BLOCK / 32}) ||
      words.shape.back() * 256 != uint64_t{columns} * code)
    throw invalid();
  return {code, static_cast<uint32_t>(rows), columns, static_cast<uint32_t>(experts), rotation, TRELLIS_OUTPUT_BLOCK,
          &words, &scales, &input, &output};
}

struct ParsedShard final {
  std::unique_ptr<WeightSource> file;
  uint64_t headerBytes = 0;
  size_t tensorsSeen = 0;
  BudgetAbort budgetAbort = BudgetAbort::None;
  bool hasOverlap = false;
  std::vector<TensorEntry> entries;
  std::exception_ptr error;
};

void loadShardHeaderImpl(std::unique_ptr<WeightSource> file, SourceContents contents, ParsedShard &out,
                         std::atomic<uint64_t> &totalMetadataBytes, std::atomic<size_t> &totalTensors,
                         AlignedBuffer &probeBuf);

void loadShardHeader(const std::filesystem::path &path, SourceContents contents, ParsedShard &out,
                     std::atomic<uint64_t> &totalMetadataBytes, std::atomic<size_t> &totalTensors,
                     AlignedBuffer &probeBuf) {
  auto file = std::make_unique<WeightSource>(path);
  try {
    loadShardHeaderImpl(std::move(file), contents, out, totalMetadataBytes, totalTensors, probeBuf);
  } catch (const WeightStoreError &error) {
    throw WeightStoreError(std::string(error.what()) + ": " + path.string());
  }
}

void loadShardHeaderImpl(std::unique_ptr<WeightSource> file, SourceContents contents, ParsedShard &out,
                         std::atomic<uint64_t> &totalMetadataBytes, std::atomic<size_t> &totalTensors,
                         AlignedBuffer &probeBuf) {
  const uint64_t fileBytes = file->bytes();
  if (fileBytes < 8)
    throw WeightStoreError("truncated safetensors file");
  // Single coalesced 4 KiB-aligned pread covers the 8-byte header length and headers up to 64 KiB in 1 syscall.
  const size_t probeLen = static_cast<size_t>(std::min<uint64_t>(fileBytes, kInitialProbeBytes));
  probeBuf.ensure(probeLen);
  readWeightBytes(file->descriptor(), 0, {probeBuf.data(), probeLen});

  uint64_t headerBytes = 0;
  std::memcpy(&headerBytes, probeBuf.data(), sizeof(headerBytes));
  if (!headerBytes || headerBytes > kMaxHeaderBytes || headerBytes > fileBytes - 8)
    throw WeightStoreError("safetensors header exceeds metadata or file bounds");
  out.headerBytes = headerBytes;
  const uint64_t prevMeta = totalMetadataBytes.fetch_add(headerBytes, std::memory_order_relaxed);
  if (prevMeta > kMaxMetadataBytes || headerBytes > kMaxMetadataBytes - prevMeta) {
    out.budgetAbort = BudgetAbort::Metadata;
    return;
  }

  file->setDataOffset(8 + headerBytes);
  const uint64_t dataBytes =
      contents == SourceContents::Headers ? std::numeric_limits<uint64_t>::max() : fileBytes - file->dataOffset();

  const char *jsonPtr = nullptr;
  AlignedBuffer largeHeader;
  if (8 + headerBytes <= probeLen) {
    jsonPtr = reinterpret_cast<const char *>(probeBuf.data() + 8);
  } else {
    // Store [0..8+headerBytes) in a 4 KiB-aligned buffer so the second pread lands at aligned offset 65536.
    const size_t totalBytes = static_cast<size_t>(8 + headerBytes);
    const size_t alignedTotal = static_cast<size_t>(
        std::min<uint64_t>(fileBytes, (static_cast<uint64_t>(totalBytes) + kHeaderReadAlign - 1u) &
                                          ~uint64_t{kHeaderReadAlign - 1u}));
    largeHeader.ensure(alignedTotal);
    std::memcpy(largeHeader.data(), probeBuf.data(), probeLen);
    readWeightBytes(file->descriptor(), probeLen, {largeHeader.data() + probeLen, alignedTotal - probeLen});
    jsonPtr = reinterpret_cast<const char *>(largeHeader.data() + 8);
  }

  HeaderParser parser(jsonPtr, static_cast<size_t>(headerBytes));
  const BudgetAbort abort =
      parser.parseRoot(*file, dataBytes, out.entries, out.tensorsSeen, totalTensors, out.hasOverlap);
  if (abort != BudgetAbort::None) {
    out.entries.clear();
    out.hasOverlap = false;
    out.budgetAbort = abort;
    return;
  }
  out.file = std::move(file);
}

// In name order. A directory that is absent or holds none is a part of the model that is not installed.
std::vector<std::filesystem::path> shardPaths(const std::filesystem::path &directory) {
  const std::string missing = "no safetensors weights in " + directory.string();
  std::error_code unreadable;
  std::filesystem::directory_iterator entries(directory, unreadable);
  if (unreadable) throw WeightStoreError(missing + ": " + unreadable.message());
  std::vector<std::filesystem::path> paths;
  for (const auto &entry : entries)
    if (entry.path().extension() == ".safetensors") {
      if (paths.size() == 1024) throw WeightStoreError("too many source shards");
      paths.push_back(entry.path());
    }
  if (paths.empty()) throw WeightStoreError(missing);
  std::sort(paths.begin(), paths.end());
  return paths;
}

} // namespace

TrellisCode oqhCode(std::string_view name) {
  for (const auto &[key, code] : kOqhFormats)
    if (key == name) return code;
  throw std::invalid_argument("unsupported oQh trellis code: " + std::string(name));
}

struct SafetensorsCheckpoint::Impl {
  std::vector<std::unique_ptr<WeightSource>> files;
  // Sorted by name; immutable after construction so &entry.tensor pointers stay valid for the checkpoint's life.
  std::vector<TensorEntry> entries;
  // Power-of-two flat open-addressing hash table into `entries` (load <= 0.5, O(1) lookup).
  std::vector<uint32_t> hashSlots;
  size_t hashMask = 0;
  std::map<std::string, OqhProjection, std::less<>> projections;
  SourceContents contents = SourceContents::Files;

  [[nodiscard]] const SourceTensor *findByName(std::string_view name) const noexcept {
    if (hashSlots.empty())
      return nullptr;
    const uint64_t h = hashStringView(name);
    const uint32_t *const slots = hashSlots.data();
    const TensorEntry *const data = entries.data();
    for (size_t pos = static_cast<size_t>(h) & hashMask;; pos = (pos + 1u) & hashMask) {
      const uint32_t idx = slots[pos];
      if (idx == kEmptyHashSlot)
        return nullptr;
      if (data[idx].nameHash == h && data[idx].name == name)
        return &data[idx].tensor;
    }
  }

  [[nodiscard]] std::vector<TensorEntry>::const_iterator lowerBound(std::string_view prefix) const noexcept {
    return std::lower_bound(entries.begin(), entries.end(), prefix,
                            [](const TensorEntry &entry, std::string_view key) noexcept {
                              return std::string_view(entry.name) < key;
                            });
  }
};

SafetensorsCheckpoint::SafetensorsCheckpoint(const std::filesystem::path &directory, SourceContents contents,
                                             const OqhManifest *manifest)
    : SafetensorsCheckpoint(shardPaths(directory), contents, manifest) {}

SafetensorsCheckpoint::SafetensorsCheckpoint(std::vector<std::filesystem::path> shardFiles, SourceContents contents,
                                             const OqhManifest *manifest)
    : impl_(std::make_unique<Impl>()) {
  if (shardFiles.empty()) throw WeightStoreError("no safetensors weights provided");
  if (shardFiles.size() > 1024) throw WeightStoreError("too many source shards");
  std::sort(shardFiles.begin(), shardFiles.end());
  impl_->contents = contents;

  const size_t shardCount = shardFiles.size();
  std::vector<ParsedShard> parsed(shardCount);
  std::atomic<uint64_t> totalMetadataBytes{0};
  std::atomic<size_t> totalTensors{0};

  if (shardCount == 1u) {
    AlignedBuffer probeBuf;
    loadShardHeader(shardFiles[0], contents, parsed[0], totalMetadataBytes, totalTensors, probeBuf);
  } else {
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t workerCount = std::min<size_t>(shardCount, std::clamp<size_t>(hw ? hw : 4u, 2u, 8u));
    std::atomic<size_t> nextIndex{0};
    std::vector<std::thread> workers;
    struct JoinGuard final {
      std::vector<std::thread> &threads;
      std::atomic<size_t> &next;
      size_t stop;
      bool stopPending = true;
      ~JoinGuard() noexcept {
        if (stopPending)
          next.store(stop, std::memory_order_relaxed);
        for (auto &t : threads) {
          if (t.joinable())
            t.join();
        }
      }
    } joinGuard{workers, nextIndex, shardCount};
    workers.reserve(workerCount);
    for (size_t w = 0; w < workerCount; ++w) {
      workers.emplace_back([&] {
        AlignedBuffer probeBuf;
        for (;;) {
          const size_t idx = nextIndex.fetch_add(1u, std::memory_order_relaxed);
          if (idx >= shardCount)
            break;
          try {
            loadShardHeader(shardFiles[idx], contents, parsed[idx], totalMetadataBytes, totalTensors, probeBuf);
          } catch (...) {
            parsed[idx].error = std::current_exception();
          }
        }
      });
    }
    joinGuard.stopPending = false;
  }

  // Merge in deterministic sorted shard order: surface shard-local errors, cross-shard duplicate
  // tensor names, and cross-shard budget bounds identically to sequential shard loading regardless
  // of worker scheduling.
  struct CrossShardSeen final {
    struct Slot final {
      uint64_t hash = 0;
      std::string_view name{};
      bool occupied = false;
    };
    std::vector<Slot> slots;
    size_t mask = 0;
    size_t count = 0;

    void reserveFor(size_t addCount) {
      const size_t want = count + addCount;
      if (!want) return;
      const size_t cap = std::max<size_t>(16u, std::bit_ceil(want * 2u));
      if (cap <= slots.size()) return;
      std::vector<Slot> grown(cap);
      const size_t newMask = cap - 1u;
      for (const Slot &s : slots) {
        if (!s.occupied) continue;
        size_t pos = static_cast<size_t>(s.hash) & newMask;
        while (grown[pos].occupied) pos = (pos + 1u) & newMask;
        grown[pos] = s;
      }
      slots = std::move(grown);
      mask = newMask;
    }

    bool insert(std::string_view name, uint64_t hash) noexcept {
      size_t pos = static_cast<size_t>(hash) & mask;
      for (;;) {
        Slot &s = slots[pos];
        if (!s.occupied) {
          s = {hash, name, true};
          ++count;
          return true;
        }
        if (s.hash == hash && s.name == name) return false;
        pos = (pos + 1u) & mask;
      }
    }
  } seenNames;

  size_t entryTotal = 0;
  uint64_t metadataBytes = 0;
  AlignedBuffer replayProbeBuf;
  for (size_t i = 0; i < shardCount; ++i) {
    const auto shardError = [&](std::string_view message) {
      return WeightStoreError(std::string(message) + ": " + shardFiles[i].string());
    };
    if (parsed[i].headerBytes > 0 && parsed[i].headerBytes > kMaxMetadataBytes - metadataBytes)
      throw shardError("safetensors header exceeds metadata or file bounds");
    if (parsed[i].tensorsSeen > kMaxTensors - entryTotal)
      throw shardError("source tensor metadata exceeds bounds");
    if (parsed[i].error)
      std::rethrow_exception(parsed[i].error);
    if (parsed[i].budgetAbort != BudgetAbort::None) {
      parsed[i] = ParsedShard{};
      std::atomic<uint64_t> seqMeta{metadataBytes};
      std::atomic<size_t> seqTensors{entryTotal};
      loadShardHeader(shardFiles[i], contents, parsed[i], seqMeta, seqTensors, replayProbeBuf);
      if (parsed[i].budgetAbort == BudgetAbort::Metadata)
        throw shardError("safetensors header exceeds metadata or file bounds");
      if (parsed[i].budgetAbort == BudgetAbort::Tensors)
        throw shardError("source tensor metadata exceeds bounds");
    }
    if (parsed[i].headerBytes > kMaxMetadataBytes - metadataBytes)
      throw shardError("safetensors header exceeds metadata or file bounds");
    if (parsed[i].entries.size() > kMaxTensors - entryTotal)
      throw shardError("source tensor metadata exceeds bounds");
    seenNames.reserveFor(parsed[i].entries.size());
    for (const TensorEntry &entry : parsed[i].entries) {
      if (!seenNames.insert(entry.name, entry.nameHash))
        throw shardError("duplicate source tensor: " + entry.name);
    }
    if (parsed[i].hasOverlap)
      throw shardError("overlapping source tensors");
    metadataBytes += parsed[i].headerBytes;
    entryTotal += parsed[i].entries.size();
  }

  impl_->files.reserve(shardCount);
  impl_->entries.reserve(entryTotal);
  for (size_t i = 0; i < shardCount; ++i) {
    impl_->files.push_back(std::move(parsed[i].file));
    for (auto &entry : parsed[i].entries) {
      impl_->entries.push_back(std::move(entry));
    }
  }

  std::sort(impl_->entries.begin(), impl_->entries.end(),
            [](const TensorEntry &a, const TensorEntry &b) noexcept { return a.name < b.name; });

  // Build flat power-of-two open-addressing hash index (load factor <= 0.5).
  if (!impl_->entries.empty()) {
    const size_t cap = std::max<size_t>(16u, std::bit_ceil(impl_->entries.size() * 2u));
    impl_->hashSlots.assign(cap, kEmptyHashSlot);
    impl_->hashMask = cap - 1u;
    for (uint32_t i = 0; i < static_cast<uint32_t>(impl_->entries.size()); ++i) {
      size_t pos = static_cast<size_t>(impl_->entries[i].nameHash) & impl_->hashMask;
      while (impl_->hashSlots[pos] != kEmptyHashSlot)
        pos = (pos + 1u) & impl_->hashMask;
      impl_->hashSlots[pos] = i;
    }
  }

  if (!manifest) return;
  // A projection must have one source: a second spelling would otherwise be silently ignored.
  const auto rejectAlias = [&](std::string_view prefix) {
    const auto alias = impl_->lowerBound(prefix);
    if (alias != impl_->entries.end() && std::string_view(alias->name).starts_with(prefix))
      throw WeightStoreError("ambiguous oQh source: " + alias->name);
  };
  if (!manifest->empty()) {
    const bool mlx = manifest->begin()->first.starts_with("language_model.model.");
    rejectAlias(mlx ? "model.layers." : "language_model.model.layers.");
    rejectAlias(mlx ? "model.embed_tokens." : "language_model.model.embed_tokens.");
    rejectAlias("model.language_model.");
  }
  for (const auto &[name, code] : *manifest) {
    // MLX scales can use a _weight_ suffix outside the dot namespace. Applying one again would change the product.
    rejectAlias(name + "_weight_");
    if (name.ends_with(".gate_up_proj")) {
      const auto parent = name.substr(0, name.rfind('.') + 1);
      for (const auto *split : {"gate_proj", "up_proj"}) {
        rejectAlias(parent + split + ".");
        rejectAlias(parent + split + "_weight_");
      }
    }
    if (const auto pos = name.find(".mlp.switch_mlp."); pos != name.npos)
      rejectAlias(name.substr(0, pos) + ".mlp.experts.");
    impl_->projections.emplace(name, projection(*this, name, code));
  }
  // Every trellis tensor must belong to a projection, even if a stale config omits it, and shadow no ordinary weight.
  for (const TensorEntry &entry : impl_->entries) {
    const std::string_view path(entry.name);
    const auto dot = path.rfind('.');
    if (dot == path.npos) continue;
    const auto suffix = path.substr(dot);
    if (suffix.starts_with(".oqh_")) throw WeightStoreError("unsupported oQh v1 tensor: " + entry.name);
    if (const auto *part = oqh(path.substr(0, dot))) {
      if (&entry.tensor != part->words && &entry.tensor != part->inputSigns && &entry.tensor != part->outputSigns &&
          &entry.tensor != part->rowScales)
        throw WeightStoreError("unexpected tensor in oQh projection: " + entry.name);
    } else if (suffix.starts_with(".tq_")) {
      throw WeightStoreError("undeclared oQh tensor: " + entry.name);
    }
  }
}

SafetensorsCheckpoint::~SafetensorsCheckpoint() = default;

bool SafetensorsCheckpoint::holdsValues() const noexcept { return impl_->contents == SourceContents::Files; }

const SourceTensor *SafetensorsCheckpoint::find(std::string_view name) const noexcept {
  return impl_->findByName(name);
}

const SourceTensor &SafetensorsCheckpoint::require(std::string_view name) const {
  const SourceTensor *tensor = find(name);
  if (!tensor) throw WeightStoreError("missing source tensor: " + std::string(name));
  return *tensor;
}

const OqhProjection *SafetensorsCheckpoint::oqh(std::string_view module) const noexcept {
  const auto found = impl_->projections.find(module);
  return found == impl_->projections.end() ? nullptr : &found->second;
}

std::vector<std::string> SafetensorsCheckpoint::names(std::string_view prefix) const {
  std::vector<std::string> result;
  for (auto it = impl_->lowerBound(prefix);
       it != impl_->entries.end() && std::string_view(it->name).starts_with(prefix); ++it) {
    result.push_back(it->name);
  }
  return result;
}

void SafetensorsCheckpoint::checkUnchanged() const {
  for (const auto &source : impl_->files)
    source->checkUnchanged();
}

} // namespace splash::model

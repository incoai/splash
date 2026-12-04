#include "model/PrefillHelperWire.hpp"
#include "AwakeClock.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <stdlib.h>
#elif defined(__linux__)
#include <sys/random.h>
#endif

namespace splash::model::helper {

namespace {

// FIPS 180-4 SHA-256 轮常量。
constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

constexpr uint32_t rotr32(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

// 功能：向字节缓冲填入密码学安全随机字节，用于双向鉴权 nonce。
// 参数：out 目标字节视图。
// 返回值：成功返回 true。
bool fillSecureRandom(std::span<uint8_t> out) {
#if defined(__APPLE__)
  arc4random_buf(out.data(), out.size());
  return true;
#elif defined(__linux__)
  size_t done = 0;
  while (done < out.size()) {
    const ssize_t n = getrandom(out.data() + done, out.size() - done, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(n);
  }
  return true;
#else
  return false;
#endif
}

// 功能：等待套接口在剩余截止时间内就绪（可读或可写）。
// 参数：fd 文件描述符；events poll 事件掩码（POLLIN/POLLOUT）；deadline 截止时间点；hasTimeout 是否启用超时。
// 返回值：就绪返回 true，超时或发生套接口错误返回 false。
bool waitSocketReady(int fd, short events, AwakeClock::time_point deadline, bool hasTimeout) {
  while (true) {
    int waitMs = -1;
    if (hasTimeout) {
      const auto now = AwakeClock::now();
      if (now >= deadline) return false;
      const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      waitMs = static_cast<int>(std::min<int64_t>(rem, std::numeric_limits<int>::max()));
    }
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = events;
    const int rc = ::poll(&pfd, 1, waitMs);
    if (rc < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (rc == 0) return false;
    if (pfd.revents & (POLLERR | POLLNVAL)) return false;
    if (pfd.revents & (events | POLLHUP)) return true;
  }
}

// 功能：循环向套接口写完指定字节区间，处理短写与 EINTR。
// 参数：fd 文件描述符；data 源字节指针；len 字节数；timeoutMs 总超时毫秒数。
// 返回值：全部写完返回 true。
bool sendAll(int fd, const uint8_t *data, size_t len, uint32_t timeoutMs) {
  const bool hasTimeout = timeoutMs > 0;
  const auto deadline = AwakeClock::now() + std::chrono::milliseconds(timeoutMs);
  size_t sent = 0;
  while (sent < len) {
    if (hasTimeout && !waitSocketReady(fd, POLLOUT, deadline, true)) return false;
    int flags = 0;
#if defined(MSG_NOSIGNAL)
    flags |= MSG_NOSIGNAL;
#endif
    const ssize_t n = ::send(fd, data + sent, len - sent, flags);
    if (n < 0) {
      if (errno == EINTR) continue;
      if ((errno == EAGAIN || errno == EWOULDBLOCK) && hasTimeout) continue;
      return false;
    }
    if (n == 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

// 功能：循环从套接口读满指定字节区间，处理短读与 EINTR。
// 参数：fd 文件描述符；data 目标字节指针；len 需读取字节数；timeoutMs 总超时毫秒数。
// 返回值：读满返回 true，对端关闭或超时返回 false。
bool recvExact(int fd, uint8_t *data, size_t len, uint32_t timeoutMs) {
  const bool hasTimeout = timeoutMs > 0;
  const auto deadline = AwakeClock::now() + std::chrono::milliseconds(timeoutMs);
  size_t got = 0;
  while (got < len) {
    if (hasTimeout && !waitSocketReady(fd, POLLIN, deadline, true)) return false;
    const ssize_t n = ::recv(fd, data + got, len - got, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      if ((errno == EAGAIN || errno == EWOULDBLOCK) && hasTimeout) continue;
      return false;
    }
    if (n == 0) return false;
    got += static_cast<size_t>(n);
  }
  return true;
}

// 轻量只读 JSON 扫描器：用于零依赖解析帧头与扁平 meta 对象。
struct JsonCursor final {
  std::string_view src;
  size_t pos = 0;

  void skipWs() {
    while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n' || src[pos] == '\r')) ++pos;
  }

  bool consume(char c) {
    skipWs();
    if (pos >= src.size() || src[pos] != c) return false;
    ++pos;
    return true;
  }

  bool parseString(std::string &out) {
    skipWs();
    if (pos >= src.size() || src[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < src.size()) {
      const char ch = src[pos++];
      if (ch == '"') return true;
      if (ch == '\\') {
        if (pos >= src.size()) return false;
        const char esc = src[pos++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(esc); break;
        }
      } else {
        out.push_back(ch);
      }
    }
    return false;
  }

  bool skipValue(size_t &startOut, size_t &endOut) {
    skipWs();
    if (pos >= src.size()) return false;
    startOut = pos;
    const char ch = src[pos];
    if (ch == '"') {
      std::string dummy;
      if (!parseString(dummy)) return false;
      endOut = pos;
      return true;
    }
    if (ch == '{' || ch == '[') {
      const char open = ch;
      const char close = (ch == '{') ? '}' : ']';
      int depth = 0;
      while (pos < src.size()) {
        const char cur = src[pos];
        if (cur == '"') {
          std::string dummy;
          if (!parseString(dummy)) return false;
          continue;
        }
        if (cur == open) ++depth;
        else if (cur == close) {
          --depth;
          ++pos;
          if (depth == 0) {
            endOut = pos;
            return true;
          }
          continue;
        }
        ++pos;
      }
      return false;
    }
    while (pos < src.size() && src[pos] != ',' && src[pos] != '}' && src[pos] != ']' &&
           !std::isspace(static_cast<unsigned char>(src[pos]))) {
      ++pos;
    }
    endOut = pos;
    return endOut > startOut;
  }

  bool parseUint64(uint64_t &out) {
    size_t s = 0, e = 0;
    if (!skipValue(s, e)) return false;
    const std::string token(src.substr(s, e - s));
    char *endPtr = nullptr;
    errno = 0;
    const unsigned long long val = std::strtoull(token.c_str(), &endPtr, 10);
    if (errno != 0 || !endPtr || *endPtr != '\0' || token.empty() || token[0] == '-') return false;
    out = static_cast<uint64_t>(val);
    return true;
  }
};

// 功能：在 JSON 对象顶层查找指定键名对应的原始值切片。
// 参数：jsonObj JSON 对象文本；targetKey 目标键名；outSlice 输出原始值切片。
// 返回值：找到返回 true。
bool findTopLevelJsonValue(std::string_view jsonObj, std::string_view targetKey, std::string_view &outSlice) {
  JsonCursor cur{jsonObj, 0};
  if (!cur.consume('{')) return false;
  cur.skipWs();
  if (cur.pos < cur.src.size() && cur.src[cur.pos] == '}') return false;
  while (true) {
    std::string key;
    if (!cur.parseString(key)) return false;
    if (!cur.consume(':')) return false;
    size_t vs = 0, ve = 0;
    if (!cur.skipValue(vs, ve)) return false;
    if (key == targetKey) {
      outSlice = jsonObj.substr(vs, ve - vs);
      return true;
    }
    cur.skipWs();
    if (cur.pos < cur.src.size() && cur.src[cur.pos] == ',') {
      ++cur.pos;
      continue;
    }
    break;
  }
  return false;
}

// 功能：解析单个张量规格 JSON 对象并验证字节数无乘法溢出。
// 参数：objSlice 张量规格 JSON 对象文本；outSpec 输出规格结构。
// 返回值：字段齐全且无溢出返回 true。
bool parseArraySpecObject(std::string_view objSlice, WireArraySpec &outSpec) {
  JsonCursor cur{objSlice, 0};
  if (!cur.consume('{')) return false;
  bool hasName = false, hasDtype = false, hasNp = false, hasShape = false;
  outSpec = {};
  cur.skipWs();
  if (cur.pos < cur.src.size() && cur.src[cur.pos] == '}') return false;
  while (true) {
    std::string key;
    if (!cur.parseString(key)) return false;
    if (!cur.consume(':')) return false;
    if (key == "name") {
      if (!cur.parseString(outSpec.name)) return false;
      hasName = true;
    } else if (key == "dtype") {
      if (!cur.parseString(outSpec.dtype)) return false;
      hasDtype = true;
    } else if (key == "np") {
      if (!cur.parseString(outSpec.npDtype)) return false;
      hasNp = true;
    } else if (key == "shape") {
      if (!cur.consume('[')) return false;
      cur.skipWs();
      if (cur.pos < cur.src.size() && cur.src[cur.pos] == ']') {
        ++cur.pos;
      } else {
        while (true) {
          uint64_t dim = 0;
          if (!cur.parseUint64(dim)) return false;
          outSpec.shape.push_back(dim);
          cur.skipWs();
          if (cur.pos < cur.src.size() && cur.src[cur.pos] == ',') {
            ++cur.pos;
            continue;
          }
          if (!cur.consume(']')) return false;
          break;
        }
      }
      hasShape = true;
    } else {
      size_t s = 0, e = 0;
      if (!cur.skipValue(s, e)) return false;
    }
    cur.skipWs();
    if (cur.pos < cur.src.size() && cur.src[cur.pos] == ',') {
      ++cur.pos;
      continue;
    }
    if (!cur.consume('}')) return false;
    break;
  }
  if (!hasName || !hasDtype || !hasNp || !hasShape) return false;
  const uint64_t elemBytes = npDtypeElementBytes(outSpec.npDtype);
  if (elemBytes == 0) return false;
  uint64_t totalElems = 1;
  for (uint64_t d : outSpec.shape) {
    if (d != 0 && totalElems > std::numeric_limits<uint64_t>::max() / d) return false;
    totalElems *= d;
  }
  if (totalElems > std::numeric_limits<uint64_t>::max() / elemBytes) return false;
  outSpec.byteSize = totalElems * elemBytes;
  return true;
}

} // namespace

std::array<uint8_t, kSha256Bytes> sha256(std::span<const uint8_t> data) {
  std::array<uint32_t, 8> h = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  const auto compress = [&](const uint8_t *block) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t{block[i * 4]} << 24) | (uint32_t{block[i * 4 + 1]} << 16) |
             (uint32_t{block[i * 4 + 2]} << 8) | uint32_t{block[i * 4 + 3]};
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = hh + S1 + ch + kSha256K[i] + w[i];
      const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  };

  size_t off = 0;
  while (off + 64 <= data.size()) {
    compress(data.data() + off);
    off += 64;
  }
  uint8_t tail[128]{};
  const size_t rem = data.size() - off;
  if (rem) std::memcpy(tail, data.data() + off, rem);
  tail[rem] = 0x80u;
  const size_t padLen = (rem + 1 + 8 <= 64) ? 64 : 128;
  const uint64_t bitLen = static_cast<uint64_t>(data.size()) * 8u;
  for (int i = 0; i < 8; ++i) tail[padLen - 1 - i] = static_cast<uint8_t>((bitLen >> (i * 8)) & 0xffu);
  compress(tail);
  if (padLen == 128) compress(tail + 64);

  std::array<uint8_t, kSha256Bytes> out{};
  for (int i = 0; i < 8; ++i) {
    out[i * 4] = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
    out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
    out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
    out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xffu);
  }
  return out;
}

std::array<uint8_t, kSha256Bytes> hmacSha256(std::span<const uint8_t> key, std::span<const uint8_t> message) {
  std::array<uint8_t, 64> blockKey{};
  if (key.size() > 64) {
    const auto hashed = sha256(key);
    std::memcpy(blockKey.data(), hashed.data(), hashed.size());
  } else if (!key.empty()) {
    std::memcpy(blockKey.data(), key.data(), key.size());
  }
  std::vector<uint8_t> inner(64 + message.size());
  for (size_t i = 0; i < 64; ++i) inner[i] = static_cast<uint8_t>(blockKey[i] ^ 0x36u);
  if (!message.empty()) std::memcpy(inner.data() + 64, message.data(), message.size());
  const auto innerHash = sha256(inner);

  std::array<uint8_t, 64 + kSha256Bytes> outer{};
  for (size_t i = 0; i < 64; ++i) outer[i] = static_cast<uint8_t>(blockKey[i] ^ 0x5cu);
  std::memcpy(outer.data() + 64, innerHash.data(), innerHash.size());
  return sha256(outer);
}

bool constantTimeEqual(std::span<const uint8_t> a, std::span<const uint8_t> b) {
  if (a.size() != b.size()) return false;
  uint8_t diff = 0;
  for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<uint8_t>(a[i] ^ b[i]);
  return diff == 0;
}

uint64_t npDtypeElementBytes(std::string_view npDtype) {
  if (npDtype.size() < 2) return 0;
  size_t pos = 0;
  if (npDtype[0] == '<' || npDtype[0] == '>' || npDtype[0] == '|' || npDtype[0] == '=') pos = 1;
  if (pos + 2 > npDtype.size()) return 0;
  const char kind = npDtype[pos];
  if (kind != 'u' && kind != 'i' && kind != 'f' && kind != 'b') return 0;
  uint64_t width = 0;
  for (size_t i = pos + 1; i < npDtype.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(npDtype[i]))) return 0;
    width = width * 10 + static_cast<uint64_t>(npDtype[i] - '0');
  }
  return (width == 1 || width == 2 || width == 4 || width == 8) ? width : 0;
}

void tuneSocket(int fd) {
  const int bufBytes = 8 << 20;
  (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bufBytes, sizeof(bufBytes));
  (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bufBytes, sizeof(bufBytes));
  const int one = 1;
  (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  (void)::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
  (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  const int idle = 10, intvl = 5, cnt = 3;
#if defined(TCP_KEEPALIVE)
  (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof(idle));
#elif defined(TCP_KEEPIDLE)
  (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
#endif
#if defined(TCP_KEEPINTVL)
  (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
#endif
#if defined(TCP_KEEPCNT)
  (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#endif
}

bool authenticateSocket(int fd, std::span<const uint8_t> token, bool isServer, uint32_t timeoutMs) {
  std::array<uint8_t, kAuthNonceBytes> mine{};
  std::array<uint8_t, kAuthNonceBytes> theirs{};
  if (!fillSecureRandom(mine)) return false;
  if (!sendAll(fd, mine.data(), mine.size(), timeoutMs)) return false;
  if (!recvExact(fd, theirs.data(), theirs.size(), timeoutMs)) return false;

  const std::string_view meLabel = isServer ? "helper" : "host";
  const std::string_view peerLabel = isServer ? "host" : "helper";
  const auto computeMac = [&](std::string_view label, std::span<const uint8_t> nonce) {
    std::vector<uint8_t> msg(label.size() + nonce.size());
    std::memcpy(msg.data(), label.data(), label.size());
    std::memcpy(msg.data() + label.size(), nonce.data(), nonce.size());
    return hmacSha256(token, msg);
  };

  const auto myAnswer = computeMac(meLabel, theirs);
  std::array<uint8_t, kSha256Bytes> peerAnswer{};
  if (!sendAll(fd, myAnswer.data(), myAnswer.size(), timeoutMs)) return false;
  if (!recvExact(fd, peerAnswer.data(), peerAnswer.size(), timeoutMs)) return false;

  const auto expected = computeMac(peerLabel, mine);
  return constantTimeEqual(peerAnswer, expected);
}

std::string escapeJsonString(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 8);
  for (char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(static_cast<unsigned char>(c)));
          out += buf;
        } else {
          out.push_back(c);
        }
        break;
    }
  }
  return out;
}

bool encodeFrameHeader(std::string_view metaJson, std::span<const WireArrayView> arrays,
                       std::vector<uint8_t> &outHeader) {
  std::string json;
  json.reserve(metaJson.size() + arrays.size() * 96 + 32);
  json += "{\"meta\":";
  json.append(metaJson.empty() ? "{}" : metaJson);
  json += ",\"arrays\":[";
  for (size_t i = 0; i < arrays.size(); ++i) {
    const WireArrayView &arr = arrays[i];
    const uint64_t elemBytes = npDtypeElementBytes(arr.spec.npDtype);
    if (elemBytes == 0) return false;
    uint64_t expectedBytes = elemBytes;
    for (uint64_t d : arr.spec.shape) {
      if (d != 0 && expectedBytes > std::numeric_limits<uint64_t>::max() / d) return false;
      expectedBytes *= d;
    }
    if (expectedBytes != arr.bytes.size()) return false;
    if (i > 0) json.push_back(',');
    json += "{\"name\":\"";
    json += escapeJsonString(arr.spec.name);
    json += "\",\"dtype\":\"";
    json += escapeJsonString(arr.spec.dtype);
    json += "\",\"np\":\"";
    json += escapeJsonString(arr.spec.npDtype);
    json += "\",\"shape\":[";
    for (size_t d = 0; d < arr.spec.shape.size(); ++d) {
      if (d > 0) json.push_back(',');
      json += std::to_string(arr.spec.shape[d]);
    }
    json += "]}";
  }
  json += "]}";
  if (json.size() > kMaxHeaderBytes) return false;
  const uint32_t len = static_cast<uint32_t>(json.size());
  outHeader.resize(4 + json.size());
  outHeader[0] = static_cast<uint8_t>(len & 0xffu);
  outHeader[1] = static_cast<uint8_t>((len >> 8) & 0xffu);
  outHeader[2] = static_cast<uint8_t>((len >> 16) & 0xffu);
  outHeader[3] = static_cast<uint8_t>((len >> 24) & 0xffu);
  std::memcpy(outHeader.data() + 4, json.data(), json.size());
  return true;
}

bool decodeFrameHeader(std::string_view headerJson, std::string &outMeta, std::vector<WireArraySpec> &outSpecs) {
  std::string_view metaSlice, arraysSlice;
  if (!findTopLevelJsonValue(headerJson, "meta", metaSlice)) return false;
  if (!findTopLevelJsonValue(headerJson, "arrays", arraysSlice)) return false;
  outMeta.assign(metaSlice);
  outSpecs.clear();

  JsonCursor cur{arraysSlice, 0};
  if (!cur.consume('[')) return false;
  cur.skipWs();
  if (cur.pos < cur.src.size() && cur.src[cur.pos] == ']') return true;
  while (true) {
    size_t vs = 0, ve = 0;
    if (!cur.skipValue(vs, ve)) return false;
    WireArraySpec spec;
    if (!parseArraySpecObject(arraysSlice.substr(vs, ve - vs), spec)) return false;
    outSpecs.push_back(std::move(spec));
    cur.skipWs();
    if (cur.pos < cur.src.size() && cur.src[cur.pos] == ',') {
      ++cur.pos;
      continue;
    }
    if (!cur.consume(']')) return false;
    break;
  }
  return true;
}

bool sendFrame(int fd, std::string_view metaJson, std::span<const WireArrayView> arrays, uint32_t timeoutMs) {
  std::vector<uint8_t> header;
  if (!encodeFrameHeader(metaJson, arrays, header)) return false;
  if (!sendAll(fd, header.data(), header.size(), timeoutMs)) return false;
  for (const WireArrayView &arr : arrays) {
    if (!arr.bytes.empty() && !sendAll(fd, arr.bytes.data(), arr.bytes.size(), timeoutMs)) return false;
  }
  return true;
}

bool recvFrame(int fd, WireFrame &outFrame, uint32_t timeoutMs, double *outPayloadSeconds) {
  uint8_t lenBuf[4]{};
  if (!recvExact(fd, lenBuf, 4, timeoutMs)) return false;
  const uint32_t headerLen = uint32_t{lenBuf[0]} | (uint32_t{lenBuf[1]} << 8) |
                             (uint32_t{lenBuf[2]} << 16) | (uint32_t{lenBuf[3]} << 24);
  if (headerLen == 0 || headerLen > kMaxHeaderBytes) return false;
  std::string headerStr(headerLen, '\0');
  if (!recvExact(fd, reinterpret_cast<uint8_t *>(headerStr.data()), headerLen, timeoutMs)) return false;

  std::vector<WireArraySpec> specs;
  outFrame = {};
  if (!decodeFrameHeader(headerStr, outFrame.metaJson, specs)) return false;

  const auto t0 = AwakeClock::now();
  outFrame.arrays.reserve(specs.size());
  for (WireArraySpec &spec : specs) {
    WireArray arr;
    arr.spec = std::move(spec);
    arr.bytes.resize(static_cast<size_t>(arr.spec.byteSize));
    if (!arr.bytes.empty() && !recvExact(fd, arr.bytes.data(), arr.bytes.size(), timeoutMs)) return false;
    outFrame.arrays.push_back(std::move(arr));
  }
  if (outPayloadSeconds) {
    *outPayloadSeconds = std::chrono::duration<double>(AwakeClock::now() - t0).count();
  }
  return true;
}

bool extractJsonString(std::string_view jsonObj, std::string_view key, std::string &outValue) {
  std::string_view slice;
  if (!findTopLevelJsonValue(jsonObj, key, slice)) return false;
  JsonCursor cur{slice, 0};
  return cur.parseString(outValue);
}

bool extractJsonInt(std::string_view jsonObj, std::string_view key, int64_t &outValue) {
  std::string_view slice;
  if (!findTopLevelJsonValue(jsonObj, key, slice)) return false;
  const std::string token(slice);
  char *endPtr = nullptr;
  errno = 0;
  const long long v = std::strtoll(token.c_str(), &endPtr, 10);
  if (errno != 0 || !endPtr || *endPtr != '\0' || token.empty()) return false;
  outValue = static_cast<int64_t>(v);
  return true;
}

bool extractJsonDouble(std::string_view jsonObj, std::string_view key, double &outValue) {
  std::string_view slice;
  if (!findTopLevelJsonValue(jsonObj, key, slice)) return false;
  const std::string token(slice);
  char *endPtr = nullptr;
  errno = 0;
  const double v = std::strtod(token.c_str(), &endPtr);
  if (errno != 0 || !endPtr || *endPtr != '\0' || token.empty() || !std::isfinite(v)) return false;
  outValue = v;
  return true;
}

bool extractJsonBool(std::string_view jsonObj, std::string_view key, bool &outValue) {
  std::string_view slice;
  if (!findTopLevelJsonValue(jsonObj, key, slice)) return false;
  if (slice == "true") {
    outValue = true;
    return true;
  }
  if (slice == "false") {
    outValue = false;
    return true;
  }
  return false;
}

} // namespace splash::model::helper

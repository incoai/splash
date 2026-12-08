#include "ops/Q4KvCodec.hpp"

#include <algorithm>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace splash::kv {
namespace {

uint32_t crc32Buf(const uint8_t *data, size_t size) noexcept {
  uint32_t c = ~0u;
  size_t i = 0;
#if defined(__ARM_FEATURE_CRC32)
  for (; i + 8 <= size; i += 8) {
    uint64_t v = 0;
    std::memcpy(&v, data + i, 8);
    c = __crc32d(c, v);
  }
  for (; i < size; ++i)
    c = __crc32b(c, data[i]);
#else
  for (; i < size; ++i) {
    c ^= data[i];
    for (int b = 0; b < 8; ++b)
      c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
  }
#endif
  return ~c;
}

inline float bf16ToF32(uint16_t bits) noexcept {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32ToBf16(float value) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &value, sizeof(u));
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

struct Q4Header final {
  uint32_t magic;
  uint32_t version;
  uint32_t crc32;
  uint32_t format;
  uint32_t attentionLayers;
  uint32_t kvHeads;
  uint32_t headDim;
  uint32_t pageCount;
  uint64_t rawBytes;
  uint32_t indexBytes;
  uint32_t scaleBytes;
  uint32_t kvBytes;
  uint32_t reserved;
};

template <typename T> void appendPod(std::vector<std::byte> &dst, const T &v) {
  const auto *p = reinterpret_cast<const std::byte *>(&v);
  dst.insert(dst.end(), p, p + sizeof(T));
}

template <typename T> T readPod(std::span<const std::byte> src, size_t &off) {
  if (off + sizeof(T) > src.size())
    throw std::runtime_error("Q4KvCodec: truncated buffer");
  T v{};
  std::memcpy(&v, src.data() + off, sizeof(T));
  off += sizeof(T);
  return v;
}

void quantizeBf16Plane(const uint16_t *src, size_t elems, std::vector<std::byte> &dst) {
  constexpr size_t kG = Q4KvCodec::kGroupSize;
  const size_t groups = elems / kG;
  const size_t start = dst.size();
  dst.resize(start + groups * (2 + kG / 2));
  auto *out = reinterpret_cast<uint8_t *>(dst.data() + start);

  for (size_t g = 0; g < groups; ++g) {
    const uint16_t *in = src + g * kG;
    float vals[kG];
    float amax = 0.0f;
    for (size_t i = 0; i < kG; ++i) {
      vals[i] = bf16ToF32(in[i]);
      const float a = std::fabs(vals[i]);
      if (a > amax)
        amax = a;
    }
    const uint16_t scaleBf16 = f32ToBf16(amax / 7.0f);
    std::memcpy(out, &scaleBf16, 2);
    out += 2;
    const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    for (size_t i = 0; i < kG; i += 2) {
      const int q0 = std::clamp(static_cast<int>(std::lround(vals[i] * inv)), -7, 7) + 8;
      const int q1 = std::clamp(static_cast<int>(std::lround(vals[i + 1] * inv)), -7, 7) + 8;
      *out++ = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
  }
}

void dequantizeBf16Plane(const uint8_t *src, size_t elems, uint16_t *dst) noexcept {
  constexpr size_t kG = Q4KvCodec::kGroupSize;
  const size_t groups = elems / kG;
  for (size_t g = 0; g < groups; ++g) {
    uint16_t scaleBf16 = 0;
    std::memcpy(&scaleBf16, src, 2);
    src += 2;
    const float scale = bf16ToF32(scaleBf16);
    uint16_t *out = dst + g * kG;
    for (size_t i = 0; i < kG; i += 2) {
      const uint8_t packed = *src++;
      const int q0 = static_cast<int>(packed & 0x0Fu) - 8;
      const int q1 = static_cast<int>(packed >> 4) - 8;
      out[i] = f32ToBf16(static_cast<float>(q0) * scale);
      out[i + 1] = f32ToBf16(static_cast<float>(q1) * scale);
    }
  }
}

void quantizeInt8Plane(const int8_t *src, size_t elems, std::vector<std::byte> &dst) {
  constexpr size_t kG = Q4KvCodec::kGroupSize;
  const size_t groups = elems / kG;
  const size_t start = dst.size();
  dst.resize(start + groups * (1 + kG / 2));
  auto *out = reinterpret_cast<uint8_t *>(dst.data() + start);

  for (size_t g = 0; g < groups; ++g) {
    const int8_t *in = src + g * kG;
    int amax = 0;
    for (size_t i = 0; i < kG; ++i) {
      const int a = in[i] < 0 ? -static_cast<int>(in[i]) : static_cast<int>(in[i]);
      if (a > amax)
        amax = a;
    }
    const uint8_t maxByte = static_cast<uint8_t>(std::min(amax, 127));
    *out++ = maxByte;
    const float inv = (maxByte > 0) ? (7.0f / static_cast<float>(maxByte)) : 0.0f;
    for (size_t i = 0; i < kG; i += 2) {
      const int q0 = std::clamp(static_cast<int>(std::lround(static_cast<float>(in[i]) * inv)), -7, 7) + 8;
      const int q1 = std::clamp(static_cast<int>(std::lround(static_cast<float>(in[i + 1]) * inv)), -7, 7) + 8;
      *out++ = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
  }
}

void dequantizeInt8Plane(const uint8_t *src, size_t elems, int8_t *dst) noexcept {
  constexpr size_t kG = Q4KvCodec::kGroupSize;
  const size_t groups = elems / kG;
  for (size_t g = 0; g < groups; ++g) {
    const float scale = static_cast<float>(*src++) / 7.0f;
    int8_t *out = dst + g * kG;
    for (size_t i = 0; i < kG; i += 2) {
      const uint8_t packed = *src++;
      const int q0 = static_cast<int>(packed & 0x0Fu) - 8;
      const int q1 = static_cast<int>(packed >> 4) - 8;
      out[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(static_cast<float>(q0) * scale)), -127, 127));
      out[i + 1] =
          static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(static_cast<float>(q1) * scale)), -127, 127));
    }
  }
}

} // namespace

std::vector<std::byte> Q4KvCodec::encodeToWire(const KvBatchInput &input, uint64_t &rawBytesOut) const {
  const uint32_t layers = layout_.attentionLayers;
  if (input.keys.size() != layers || input.values.size() != layers)
    throw std::invalid_argument("Q4KvCodec: layer count mismatch");
  const uint32_t tokens = input.pageCount * kPageTokens;
  const uint32_t width = layout_.kvHeads * layout_.headDimension;
  const size_t elemsPerPlane = static_cast<size_t>(tokens) * width;
  if (elemsPerPlane % kGroupSize != 0)
    throw std::invalid_argument("Q4KvCodec: plane elements must be a multiple of 32");

  std::vector<std::byte> idxBuf;
  bool anyIndex = false;
  for (uint32_t l = 0; l < layers; ++l) {
    if (l < input.index.size() && !input.index[l].empty()) {
      anyIndex = true;
      break;
    }
  }
  if (anyIndex) {
    for (uint32_t l = 0; l < layers; ++l) {
      const uint32_t len = l < input.index.size() ? static_cast<uint32_t>(input.index[l].size()) : 0;
      appendPod(idxBuf, len);
      if (len)
        idxBuf.insert(idxBuf.end(), input.index[l].begin(), input.index[l].end());
    }
  }

  std::vector<std::byte> scaleBuf;
  std::vector<std::byte> kvBuf;
  uint64_t rawBytes = 0;

  for (uint32_t l = 0; l < layers; ++l) {
    rawBytes += input.keys[l].size() + input.values[l].size();
    if (l < input.index.size())
      rawBytes += input.index[l].size();
    if (layout_.format == Format::BFloat16) {
      quantizeBf16Plane(reinterpret_cast<const uint16_t *>(input.keys[l].data()), elemsPerPlane, kvBuf);
      quantizeBf16Plane(reinterpret_cast<const uint16_t *>(input.values[l].data()), elemsPerPlane, kvBuf);
    } else {
      const uint32_t ksLen = l < input.kScales.size() ? static_cast<uint32_t>(input.kScales[l].size()) : 0;
      const uint32_t vsLen = l < input.vScales.size() ? static_cast<uint32_t>(input.vScales[l].size()) : 0;
      rawBytes += ksLen + vsLen;
      appendPod(scaleBuf, ksLen);
      appendPod(scaleBuf, vsLen);
      if (ksLen)
        scaleBuf.insert(scaleBuf.end(), input.kScales[l].begin(), input.kScales[l].end());
      if (vsLen)
        scaleBuf.insert(scaleBuf.end(), input.vScales[l].begin(), input.vScales[l].end());
      quantizeInt8Plane(reinterpret_cast<const int8_t *>(input.keys[l].data()), elemsPerPlane, kvBuf);
      quantizeInt8Plane(reinterpret_cast<const int8_t *>(input.values[l].data()), elemsPerPlane, kvBuf);
    }
  }

  rawBytesOut = rawBytes;

  Q4Header hdr{};
  hdr.magic = kMagic;
  hdr.version = kVersion;
  hdr.crc32 = 0;
  hdr.format = static_cast<uint32_t>(layout_.format);
  hdr.attentionLayers = layers;
  hdr.kvHeads = layout_.kvHeads;
  hdr.headDim = layout_.headDimension;
  hdr.pageCount = input.pageCount;
  hdr.rawBytes = rawBytes;
  hdr.indexBytes = static_cast<uint32_t>(idxBuf.size());
  hdr.scaleBytes = static_cast<uint32_t>(scaleBuf.size());
  hdr.kvBytes = static_cast<uint32_t>(kvBuf.size());

  std::vector<std::byte> wire;
  wire.reserve(sizeof(Q4Header) + idxBuf.size() + scaleBuf.size() + kvBuf.size());
  appendPod(wire, hdr);
  wire.insert(wire.end(), idxBuf.begin(), idxBuf.end());
  wire.insert(wire.end(), scaleBuf.begin(), scaleBuf.end());
  wire.insert(wire.end(), kvBuf.begin(), kvBuf.end());

  const uint32_t crc =
      crc32Buf(reinterpret_cast<const uint8_t *>(wire.data() + sizeof(Q4Header)), wire.size() - sizeof(Q4Header));
  std::memcpy(wire.data() + offsetof(Q4Header, crc32), &crc, sizeof(crc));
  return wire;
}

std::vector<std::vector<std::byte>>
Q4KvCodec::decodeIndexFromWire(std::span<const std::byte> wire, uint32_t attentionLayers) {
  size_t off = 0;
  const Q4Header hdr = readPod<Q4Header>(wire, off);
  if (hdr.magic != kMagic || hdr.version != kVersion || hdr.attentionLayers != attentionLayers)
    throw std::runtime_error("Q4KvCodec: invalid VKQ4 header");
  if (off + hdr.indexBytes > wire.size())
    throw std::runtime_error("Q4KvCodec: truncated index section");
  std::vector<std::vector<std::byte>> out(attentionLayers);
  if (hdr.indexBytes == 0)
    return out;
  const size_t endOff = off + hdr.indexBytes;
  for (uint32_t l = 0; l < attentionLayers; ++l) {
    const uint32_t len = readPod<uint32_t>(wire, off);
    if (off + len > endOff)
      throw std::runtime_error("Q4KvCodec: truncated layer index");
    out[l].assign(wire.begin() + static_cast<std::ptrdiff_t>(off),
                  wire.begin() + static_cast<std::ptrdiff_t>(off + len));
    off += len;
  }
  return out;
}

KvBatchInput Q4KvCodec::decodeFromWire(std::span<const std::byte> wire) const {
  size_t off = 0;
  const Q4Header hdr = readPod<Q4Header>(wire, off);
  if (hdr.magic != kMagic || hdr.version != kVersion)
    throw std::runtime_error("Q4KvCodec: invalid VKQ4 header");
  const uint32_t crc =
      crc32Buf(reinterpret_cast<const uint8_t *>(wire.data() + sizeof(Q4Header)), wire.size() - sizeof(Q4Header));
  if (crc != hdr.crc32)
    throw std::runtime_error("Q4KvCodec: CRC32 mismatch");
  if (off + hdr.indexBytes + hdr.scaleBytes + hdr.kvBytes != wire.size())
    throw std::runtime_error("Q4KvCodec: payload length mismatch");

  const uint32_t layers = hdr.attentionLayers;
  const uint32_t tokens = hdr.pageCount * kPageTokens;
  const uint32_t width = hdr.kvHeads * hdr.headDim;
  const size_t elemsPerPlane = static_cast<size_t>(tokens) * width;
  const auto fmt = static_cast<Format>(hdr.format);
  const size_t elemBytes = fmt == Format::BFloat16 ? sizeof(uint16_t) : sizeof(int8_t);

  KvBatchInput out;
  out.pageCount = hdr.pageCount;
  out.keys.resize(layers);
  out.values.resize(layers);
  out.kScales.resize(layers);
  out.vScales.resize(layers);
  out.index = decodeIndexFromWire(wire, layers);
  off += hdr.indexBytes;

  if (fmt == Format::Int8) {
    const size_t scaleEnd = off + hdr.scaleBytes;
    for (uint32_t l = 0; l < layers; ++l) {
      const uint32_t ksLen = readPod<uint32_t>(wire, off);
      const uint32_t vsLen = readPod<uint32_t>(wire, off);
      if (off + ksLen + vsLen > scaleEnd)
        throw std::runtime_error("Q4KvCodec: truncated scale section");
      out.kScales[l].assign(wire.begin() + static_cast<std::ptrdiff_t>(off),
                            wire.begin() + static_cast<std::ptrdiff_t>(off + ksLen));
      off += ksLen;
      out.vScales[l].assign(wire.begin() + static_cast<std::ptrdiff_t>(off),
                            wire.begin() + static_cast<std::ptrdiff_t>(off + vsLen));
      off += vsLen;
    }
  } else {
    off += hdr.scaleBytes;
  }

  const size_t groupBytes = fmt == Format::BFloat16 ? (2 + kGroupSize / 2) : (1 + kGroupSize / 2);
  const size_t planePackedBytes = (elemsPerPlane / kGroupSize) * groupBytes;
  const auto *kvPtr = reinterpret_cast<const uint8_t *>(wire.data() + off);

  for (uint32_t l = 0; l < layers; ++l) {
    out.keys[l].resize(elemsPerPlane * elemBytes);
    out.values[l].resize(elemsPerPlane * elemBytes);
    if (fmt == Format::BFloat16) {
      dequantizeBf16Plane(kvPtr, elemsPerPlane, reinterpret_cast<uint16_t *>(out.keys[l].data()));
      kvPtr += planePackedBytes;
      dequantizeBf16Plane(kvPtr, elemsPerPlane, reinterpret_cast<uint16_t *>(out.values[l].data()));
      kvPtr += planePackedBytes;
    } else {
      dequantizeInt8Plane(kvPtr, elemsPerPlane, reinterpret_cast<int8_t *>(out.keys[l].data()));
      kvPtr += planePackedBytes;
      dequantizeInt8Plane(kvPtr, elemsPerPlane, reinterpret_cast<int8_t *>(out.values[l].data()));
      kvPtr += planePackedBytes;
    }
  }
  return out;
}

} // namespace splash::kv

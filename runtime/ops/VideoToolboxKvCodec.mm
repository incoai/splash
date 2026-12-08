#import <CoreFoundation/CoreFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <VideoToolbox/VideoToolbox.h>
#include <compression.h>

#include "ops/VideoToolboxKvCodec.hpp"

#include <algorithm>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace splash::kv {
namespace {

constexpr uint32_t kMaxSliceHeight = 4096;
constexpr uint8_t kAnnexBStart[4] = {0x00, 0x00, 0x00, 0x01};

uint32_t crc32Update(uint32_t crc, const uint8_t *data, size_t size) noexcept {
  uint32_t c = ~crc;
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

inline float bf16ToFloat(uint16_t bits) noexcept {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t floatToBf16(float value) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &value, sizeof(u));
  const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + rounding) >> 16);
}

std::vector<std::byte> lzfseCompress(std::span<const std::byte> input) {
  if (input.empty())
    return {};
  std::vector<std::byte> out(input.size() + 4096);
  const size_t written = compression_encode_buffer(
      reinterpret_cast<uint8_t *>(out.data()), out.size(),
      reinterpret_cast<const uint8_t *>(input.data()), input.size(), nullptr, COMPRESSION_LZFSE);
  if (written == 0 || written >= input.size()) {
    // Store raw with 1-byte marker (0 = raw, 1 = LZFSE) when incompressible.
    std::vector<std::byte> raw(1 + input.size());
    raw[0] = std::byte{0};
    std::memcpy(raw.data() + 1, input.data(), input.size());
    return raw;
  }
  std::vector<std::byte> result(1 + written);
  result[0] = std::byte{1};
  std::memcpy(result.data() + 1, out.data(), written);
  return result;
}

std::vector<std::byte> lzfseDecompress(std::span<const std::byte> input, size_t expectedBytes) {
  if (expectedBytes == 0)
    return {};
  if (input.empty())
    throw std::runtime_error("VideoToolboxKvCodec: empty compressed metadata");
  const uint8_t mode = static_cast<uint8_t>(input[0]);
  if (mode == 0) {
    if (input.size() - 1 != expectedBytes)
      throw std::runtime_error("VideoToolboxKvCodec: raw metadata size mismatch");
    return std::vector<std::byte>(input.begin() + 1, input.end());
  }
  if (mode != 1)
    throw std::runtime_error("VideoToolboxKvCodec: invalid metadata compression mode");
  std::vector<std::byte> out(expectedBytes);
  const size_t decoded = compression_decode_buffer(
      reinterpret_cast<uint8_t *>(out.data()), out.size(),
      reinterpret_cast<const uint8_t *>(input.data() + 1), input.size() - 1, nullptr, COMPRESSION_LZFSE);
  if (decoded != expectedBytes)
    throw std::runtime_error("VideoToolboxKvCodec: LZFSE decompression size mismatch");
  return out;
}

template <typename T> void appendPod(std::vector<std::byte> &dst, const T &value) {
  const auto *p = reinterpret_cast<const std::byte *>(&value);
  dst.insert(dst.end(), p, p + sizeof(T));
}

template <typename T> T readPod(std::span<const std::byte> src, size_t &offset) {
  if (offset + sizeof(T) > src.size())
    throw std::runtime_error("VideoToolboxKvCodec: truncated buffer");
  T value{};
  std::memcpy(&value, src.data() + offset, sizeof(T));
  offset += sizeof(T);
  return value;
}

struct WireHeader final {
  uint32_t magic;
  uint32_t version;
  uint32_t crc32;
  uint32_t format;
  uint32_t attentionLayers;
  uint32_t kvHeads;
  uint32_t headDim;
  uint32_t pageCount;
  uint32_t width;
  uint32_t sliceHeight;
  uint32_t sliceCount;
  uint32_t sinkTokens;
  uint64_t rawBytes;
  uint32_t hevcBytes;
  uint32_t metaBytes;
  uint32_t metaUncompressedBytes;
  uint32_t indexBytes;
  uint32_t indexUncompressedBytes;
  uint32_t reserved;
};

struct LayerRange final {
  float kMin = 0.0f;
  float kMax = 0.0f;
  float vMin = 0.0f;
  float vMax = 0.0f;
};

struct EncodeCapture final {
  std::vector<std::byte> annexB;
  OSStatus status = noErr;
};

void encodeCallback(void *outputCallbackRefCon, void *sourceFrameRefCon, OSStatus status,
                    VTEncodeInfoFlags /*infoFlags*/, CMSampleBufferRef sampleBuffer) {
  auto *capture = static_cast<EncodeCapture *>(sourceFrameRefCon ? sourceFrameRefCon : outputCallbackRefCon);
  if (!capture)
    return;
  if (status != noErr || !sampleBuffer) {
    capture->status = status != noErr ? status : -1;
    return;
  }

  CMFormatDescriptionRef fmt = CMSampleBufferGetFormatDescription(sampleBuffer);
  if (fmt) {
    size_t paramCount = 0;
    if (CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fmt, 0, nullptr, nullptr, &paramCount, nullptr) == noErr) {
      for (size_t i = 0; i < paramCount; ++i) {
        const uint8_t *ps = nullptr;
        size_t psSize = 0;
        if (CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fmt, i, &ps, &psSize, nullptr, nullptr) == noErr &&
            ps && psSize > 0) {
          capture->annexB.insert(capture->annexB.end(), reinterpret_cast<const std::byte *>(kAnnexBStart),
                                 reinterpret_cast<const std::byte *>(kAnnexBStart) + 4);
          capture->annexB.insert(capture->annexB.end(), reinterpret_cast<const std::byte *>(ps),
                                 reinterpret_cast<const std::byte *>(ps) + psSize);
        }
      }
    }
  }

  CMBlockBufferRef block = CMSampleBufferGetDataBuffer(sampleBuffer);
  if (!block)
    return;
  size_t totalLen = 0;
  char *dataPtr = nullptr;
  if (CMBlockBufferGetDataPointer(block, 0, nullptr, &totalLen, &dataPtr) != noErr || !dataPtr) {
    capture->status = -2;
    return;
  }

  size_t pos = 0;
  while (pos + 4 <= totalLen) {
    uint32_t naluLen = 0;
    std::memcpy(&naluLen, dataPtr + pos, 4);
    naluLen = CFSwapInt32BigToHost(naluLen);
    pos += 4;
    if (pos + naluLen > totalLen)
      break;
    capture->annexB.insert(capture->annexB.end(), reinterpret_cast<const std::byte *>(kAnnexBStart),
                           reinterpret_cast<const std::byte *>(kAnnexBStart) + 4);
    capture->annexB.insert(capture->annexB.end(), reinterpret_cast<const std::byte *>(dataPtr + pos),
                           reinterpret_cast<const std::byte *>(dataPtr + pos + naluLen));
    pos += naluLen;
  }
}

struct DecodeCapture final {
  CVPixelBufferRef pixelBuffer = nullptr;
  OSStatus status = noErr;
};

void decodeCallback(void * /*decompressionOutputRefCon*/, void *sourceFrameRefCon, OSStatus status,
                    VTDecodeInfoFlags /*infoFlags*/, CVImageBufferRef imageBuffer, CMTime /*pts*/,
                    CMTime /*duration*/) {
  auto *capture = static_cast<DecodeCapture *>(sourceFrameRefCon);
  if (!capture)
    return;
  capture->status = status;
  if (status == noErr && imageBuffer) {
    CFRetain(imageBuffer);
    capture->pixelBuffer = imageBuffer;
  }
}

struct ParsedAnnexB final {
  std::vector<std::vector<uint8_t>> paramSets;
  std::vector<uint8_t> hvccFrame;
};

ParsedAnnexB parseAnnexB(std::span<const std::byte> data) {
  ParsedAnnexB parsed;
  const auto *bytes = reinterpret_cast<const uint8_t *>(data.data());
  const size_t n = data.size();
  parsed.hvccFrame.reserve(n);
  auto findStart = [&](size_t from) -> size_t {
    size_t p = from;
    while (p + 4 <= n) {
      const auto *hit = static_cast<const uint8_t *>(std::memchr(bytes + p, 0, n - p - 3));
      if (!hit)
        return n;
      p = static_cast<size_t>(hit - bytes);
      if (bytes[p + 1] == 0 && bytes[p + 2] == 0 && bytes[p + 3] == 1)
        return p;
      ++p;
    }
    return n;
  };
  size_t i = findStart(0);
  while (i < n) {
    const size_t naluStart = i + 4;
    const size_t next = findStart(naluStart);
    if (naluStart < next) {
      const size_t len = next - naluStart;
      const uint8_t naluType = (bytes[naluStart] >> 1) & 0x3Fu;
      if (naluType == 32 || naluType == 33 || naluType == 34) {
        parsed.paramSets.emplace_back(bytes + naluStart, bytes + next);
      } else {
        const uint32_t beLen = CFSwapInt32HostToBig(static_cast<uint32_t>(len));
        const auto *lp = reinterpret_cast<const uint8_t *>(&beLen);
        parsed.hvccFrame.insert(parsed.hvccFrame.end(), lp, lp + 4);
        parsed.hvccFrame.insert(parsed.hvccFrame.end(), bytes + naluStart, bytes + next);
      }
    }
    i = next;
  }
  return parsed;
}

void unpackIndexVector(std::span<const std::byte> raw, uint32_t layers,
                       std::vector<std::vector<std::byte>> &out) {
  out.assign(layers, {});
  if (raw.empty())
    return;
  size_t off = 0;
  for (uint32_t l = 0; l < layers; ++l) {
    const uint32_t len = readPod<uint32_t>(raw, off);
    if (off + len > raw.size())
      throw std::runtime_error("VideoToolboxKvCodec: truncated index payload");
    out[l].assign(raw.begin() + static_cast<std::ptrdiff_t>(off),
                  raw.begin() + static_cast<std::ptrdiff_t>(off + len));
    off += len;
  }
}

void fillNeutralChroma(CVPixelBufferRef pb) noexcept {
  if (CVPixelBufferGetPlaneCount(pb) < 2)
    return;
  const size_t uvHeight = CVPixelBufferGetHeightOfPlane(pb, 1);
  const size_t uvRowBytes = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
  auto *uvBase = static_cast<uint16_t *>(CVPixelBufferGetBaseAddressOfPlane(pb, 1));
  const size_t cols = uvRowBytes / sizeof(uint16_t);
  for (size_t r = 0; r < uvHeight; ++r) {
    uint16_t *row = uvBase + r * cols;
    std::fill_n(row, cols, static_cast<uint16_t>(512u << 6));
  }
}

} // namespace

struct VideoToolboxKvCodec::Impl final {
  VTCompressionSessionRef encSession = nullptr;
  uint32_t encWidth = 0;
  uint32_t encHeight = 0;
  int64_t ptsCounter = 0;

  VTDecompressionSessionRef decSession = nullptr;
  CMVideoFormatDescriptionRef decFormat = nullptr;
  std::vector<std::vector<uint8_t>> decParamSets;

  ~Impl() {
    resetEncoder();
    resetDecoder();
  }

  void resetEncoder() noexcept {
    if (encSession) {
      VTCompressionSessionInvalidate(encSession);
      CFRelease(encSession);
      encSession = nullptr;
    }
    encWidth = 0;
    encHeight = 0;
  }

  void resetDecoder() noexcept {
    if (decSession) {
      VTDecompressionSessionInvalidate(decSession);
      CFRelease(decSession);
      decSession = nullptr;
    }
    if (decFormat) {
      CFRelease(decFormat);
      decFormat = nullptr;
    }
    decParamSets.clear();
  }

  void ensureEncoder(uint32_t width, uint32_t height, float quality) {
    if (encSession && encWidth == width && encHeight == height)
      return;
    resetEncoder();

    const int32_t pixFmt = kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;
    CFNumberRef pixFmtNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &pixFmt);
    CFNumberRef wNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &width);
    CFNumberRef hNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &height);
    const void *pbKeys[] = {kCVPixelBufferPixelFormatTypeKey, kCVPixelBufferWidthKey, kCVPixelBufferHeightKey};
    const void *pbVals[] = {pixFmtNum, wNum, hNum};
    CFDictionaryRef pbAttrs = CFDictionaryCreate(kCFAllocatorDefault, pbKeys, pbVals, 3, &kCFTypeDictionaryKeyCallBacks,
                                                 &kCFTypeDictionaryValueCallBacks);
    CFRelease(pixFmtNum);
    CFRelease(wNum);
    CFRelease(hNum);

    const void *specKeys[] = {kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder};
    const void *specVals[] = {kCFBooleanTrue};
    CFDictionaryRef encSpec = CFDictionaryCreate(kCFAllocatorDefault, specKeys, specVals, 1,
                                                 &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);

    VTCompressionSessionRef session = nullptr;
    const OSStatus st = VTCompressionSessionCreate(kCFAllocatorDefault, static_cast<int32_t>(width),
                                                   static_cast<int32_t>(height), kCMVideoCodecType_HEVC, encSpec,
                                                   pbAttrs, kCFAllocatorDefault, encodeCallback, nullptr, &session);
    CFRelease(pbAttrs);
    CFRelease(encSpec);
    if (st != noErr || !session)
      throw std::runtime_error("VideoToolboxKvCodec: VTCompressionSessionCreate failed (" + std::to_string(st) + ")");

    VTSessionSetProperty(session, kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_HEVC_Main10_AutoLevel);
    VTSessionSetProperty(session, kVTCompressionPropertyKey_RealTime, kCFBooleanFalse);
    VTSessionSetProperty(session, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse);
    const int32_t gop = 32;
    CFNumberRef gopNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &gop);
    VTSessionSetProperty(session, kVTCompressionPropertyKey_MaxKeyFrameInterval, gopNum);
    CFRelease(gopNum);

    const float clampedQ = std::clamp(quality, 0.05f, 1.0f);
    CFNumberRef qNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberFloat32Type, &clampedQ);
    VTSessionSetProperty(session, kVTCompressionPropertyKey_Quality, qNum);
    CFRelease(qNum);

    VTCompressionSessionPrepareToEncodeFrames(session);
    encSession = session;
    encWidth = width;
    encHeight = height;
  }

  void ensureDecoder(const std::vector<std::vector<uint8_t>> &paramSets) {
    if (decSession && decFormat && decParamSets == paramSets)
      return;
    resetDecoder();
    if (paramSets.size() < 3)
      throw std::runtime_error("VideoToolboxKvCodec: missing HEVC VPS/SPS/PPS parameter sets");

    std::vector<const uint8_t *> ptrs(paramSets.size());
    std::vector<size_t> sizes(paramSets.size());
    for (size_t i = 0; i < paramSets.size(); ++i) {
      ptrs[i] = paramSets[i].data();
      sizes[i] = paramSets[i].size();
    }
    CMVideoFormatDescriptionRef fmt = nullptr;
    OSStatus st = CMVideoFormatDescriptionCreateFromHEVCParameterSets(
        kCFAllocatorDefault, paramSets.size(), ptrs.data(), sizes.data(), 4, nullptr, &fmt);
    if (st != noErr || !fmt)
      throw std::runtime_error("VideoToolboxKvCodec: CMVideoFormatDescriptionCreate failed (" + std::to_string(st) +
                               ")");

    const int32_t pixFmt = kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;
    CFNumberRef pixFmtNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &pixFmt);
    const void *dstKeys[] = {kCVPixelBufferPixelFormatTypeKey};
    const void *dstVals[] = {pixFmtNum};
    CFDictionaryRef dstAttrs = CFDictionaryCreate(kCFAllocatorDefault, dstKeys, dstVals, 1,
                                                  &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFRelease(pixFmtNum);

    VTDecompressionOutputCallbackRecord cb{};
    cb.decompressionOutputCallback = decodeCallback;
    cb.decompressionOutputRefCon = nullptr;

    VTDecompressionSessionRef session = nullptr;
    st = VTDecompressionSessionCreate(kCFAllocatorDefault, fmt, nullptr, dstAttrs, &cb, &session);
    CFRelease(dstAttrs);
    if (st != noErr || !session) {
      CFRelease(fmt);
      throw std::runtime_error("VideoToolboxKvCodec: VTDecompressionSessionCreate failed (" + std::to_string(st) + ")");
    }
    decFormat = fmt;
    decSession = session;
    decParamSets = paramSets;
  }
};

std::vector<std::byte> CompressedKvChunk::serialize() const {
  WireHeader hdr{};
  hdr.magic = kMagic;
  hdr.version = kVersion;
  hdr.crc32 = 0;
  hdr.format = static_cast<uint32_t>(format);
  hdr.attentionLayers = attentionLayers;
  hdr.kvHeads = kvHeads;
  hdr.headDim = headDim;
  hdr.pageCount = pageCount;
  hdr.width = width;
  hdr.sliceHeight = sliceHeight;
  hdr.sliceCount = static_cast<uint32_t>(sliceByteLengths.size());
  hdr.sinkTokens = sinkTokens;
  hdr.rawBytes = rawBytes;
  hdr.hevcBytes = static_cast<uint32_t>(hevcPayload.size());
  hdr.metaBytes = static_cast<uint32_t>(metaPayload.size());
  hdr.metaUncompressedBytes = metaUncompressedBytes;
  hdr.indexBytes = static_cast<uint32_t>(indexPayload.size());
  hdr.indexUncompressedBytes = indexUncompressedBytes;
  hdr.reserved = pagesPerFrame;

  std::vector<std::byte> wire;
  wire.reserve(sizeof(WireHeader) + sliceByteLengths.size() * sizeof(uint32_t) + indexPayload.size() +
               metaPayload.size() + hevcPayload.size());
  appendPod(wire, hdr);
  for (uint32_t len : sliceByteLengths)
    appendPod(wire, len);
  // Put sparse-attention index immediately after slice lengths so index-only reads stay tiny.
  wire.insert(wire.end(), indexPayload.begin(), indexPayload.end());
  wire.insert(wire.end(), metaPayload.begin(), metaPayload.end());
  wire.insert(wire.end(), hevcPayload.begin(), hevcPayload.end());

  const uint32_t crc =
      crc32Update(0, reinterpret_cast<const uint8_t *>(wire.data() + sizeof(WireHeader)), wire.size() - sizeof(WireHeader));
  std::memcpy(wire.data() + offsetof(WireHeader, crc32), &crc, sizeof(crc));
  return wire;
}

CompressedKvChunk CompressedKvChunk::deserialize(std::span<const std::byte> wire) {
  size_t off = 0;
  const WireHeader hdr = readPod<WireHeader>(wire, off);
  if (hdr.magic != kMagic || hdr.version != kVersion)
    throw std::runtime_error("VideoToolboxKvCodec: invalid VKTV header");
  const uint32_t crc =
      crc32Update(0, reinterpret_cast<const uint8_t *>(wire.data() + sizeof(WireHeader)), wire.size() - sizeof(WireHeader));
  if (crc != hdr.crc32)
    throw std::runtime_error("VideoToolboxKvCodec: CRC32 mismatch");

  CompressedKvChunk chunk;
  chunk.format = static_cast<Format>(hdr.format);
  chunk.attentionLayers = hdr.attentionLayers;
  chunk.kvHeads = hdr.kvHeads;
  chunk.headDim = hdr.headDim;
  chunk.pageCount = hdr.pageCount;
  chunk.width = hdr.width;
  chunk.sliceHeight = hdr.sliceHeight;
  chunk.sliceCount = hdr.sliceCount;
  chunk.pagesPerFrame = hdr.reserved;
  chunk.sinkTokens = hdr.sinkTokens;
  chunk.rawBytes = hdr.rawBytes;
  chunk.metaUncompressedBytes = hdr.metaUncompressedBytes;
  chunk.indexUncompressedBytes = hdr.indexUncompressedBytes;

  chunk.sliceByteLengths.resize(hdr.sliceCount);
  for (uint32_t i = 0; i < hdr.sliceCount; ++i)
    chunk.sliceByteLengths[i] = readPod<uint32_t>(wire, off);

  if (off + hdr.indexBytes + hdr.metaBytes + hdr.hevcBytes != wire.size())
    throw std::runtime_error("VideoToolboxKvCodec: payload length mismatch");

  chunk.indexPayload.assign(wire.begin() + static_cast<std::ptrdiff_t>(off),
                            wire.begin() + static_cast<std::ptrdiff_t>(off + hdr.indexBytes));
  off += hdr.indexBytes;
  chunk.metaPayload.assign(wire.begin() + static_cast<std::ptrdiff_t>(off),
                           wire.begin() + static_cast<std::ptrdiff_t>(off + hdr.metaBytes));
  off += hdr.metaBytes;
  chunk.hevcPayload.assign(wire.begin() + static_cast<std::ptrdiff_t>(off),
                           wire.begin() + static_cast<std::ptrdiff_t>(off + hdr.hevcBytes));
  return chunk;
}

std::vector<std::vector<std::byte>>
CompressedKvChunk::decodeIndexFromWire(std::span<const std::byte> wire, uint32_t attentionLayers) {
  size_t off = 0;
  const WireHeader hdr = readPod<WireHeader>(wire, off);
  if (hdr.magic != kMagic || hdr.version != kVersion)
    throw std::runtime_error("VideoToolboxKvCodec: invalid VKTV header");
  if (hdr.attentionLayers != attentionLayers)
    throw std::runtime_error("VideoToolboxKvCodec: layer count mismatch");
  off += static_cast<size_t>(hdr.sliceCount) * sizeof(uint32_t);
  if (off + hdr.indexBytes > wire.size())
    throw std::runtime_error("VideoToolboxKvCodec: truncated index section");
  const std::vector<std::byte> rawIdx =
      lzfseDecompress(wire.subspan(off, hdr.indexBytes), hdr.indexUncompressedBytes);
  std::vector<std::vector<std::byte>> out;
  unpackIndexVector(rawIdx, attentionLayers, out);
  return out;
}

VideoToolboxKvCodec::VideoToolboxKvCodec(Layout layout, VideoToolboxKvConfig config)
    : layout_(layout), config_(config), impl_(new Impl()) {}

VideoToolboxKvCodec::~VideoToolboxKvCodec() { delete impl_; }

CompressedKvChunk VideoToolboxKvCodec::encode(const KvBatchInput &input) {
  const uint32_t layers = layout_.attentionLayers;
  if (input.keys.size() != layers || input.values.size() != layers)
    throw std::invalid_argument("VideoToolboxKvCodec::encode: layer count mismatch");
  const uint32_t tokens = input.pageCount * kPageTokens;
  const uint32_t width = layout_.kvHeads * layout_.headDimension;
  // Prefer temporal HEVC video GOPs (I + P frames) kept at Apple Silicon Media Engine's
  // <=1280px/<=2048px high-throughput sweet spot (2 pages = 64 rows K + 64 rows V = exact
  // 64x64 HEVC CTU alignment when height fits <=1280). Fall back to spatial layer slices
  // only for very deep models (>32 attention layers) where 1 page exceeds 2048 rows.
  const uint32_t singlePageHeight = layers * 2 * kPageTokens;
  uint32_t pagesPerFrame = 0;
  uint32_t sliceCount = 0;
  uint32_t sliceHeight = 0;
  uint32_t maxLayersPerSlice = layers;
  if (singlePageHeight <= 2048) {
    pagesPerFrame = (singlePageHeight * 2 <= 1280 && input.pageCount >= 2 && (input.pageCount % 2 == 0)) ? 2u : 1u;
    sliceCount = input.pageCount / pagesPerFrame;
    sliceHeight = layers * 2 * pagesPerFrame * kPageTokens;
  } else {
    const uint32_t rowsPerLayer = 2 * tokens;
    const uint32_t totalRows = layers * rowsPerLayer;
    maxLayersPerSlice = std::max<uint32_t>(1, kMaxSliceHeight / rowsPerLayer);
    sliceCount = (layers + maxLayersPerSlice - 1) / maxLayersPerSlice;
    sliceHeight = std::min(totalRows, maxLayersPerSlice * rowsPerLayer);
  }

  CompressedKvChunk chunk;
  chunk.format = layout_.format;
  chunk.attentionLayers = layers;
  chunk.kvHeads = layout_.kvHeads;
  chunk.headDim = layout_.headDimension;
  chunk.pageCount = input.pageCount;
  chunk.width = width;
  chunk.sliceHeight = sliceHeight;
  chunk.sliceCount = sliceCount;
  chunk.pagesPerFrame = pagesPerFrame;
  // Auto-detect BOS/attention sink spikes on BF16 chunks so multi-page macro-frames
  // never let token 0..3 outliers crush dynamic range across the remaining 508 tokens.
  bool needSinks = input.preserveSinks;
  if (!needSinks && layout_.format == Format::BFloat16 && config_.sinkTokens > 0 && tokens > config_.sinkTokens) {
    const size_t sinkElems = static_cast<size_t>(config_.sinkTokens) * width;
    const size_t totalElems = static_cast<size_t>(tokens) * width;
    for (uint32_t l = 0; l < layers && !needSinks; ++l) {
      const auto *kp = reinterpret_cast<const uint16_t *>(input.keys[l].data());
      float sinkMax = 0.0f;
      float bodyMax = 0.0f;
      for (size_t i = 0; i < sinkElems; ++i)
        sinkMax = std::max(sinkMax, std::fabs(bf16ToFloat(kp[i])));
      for (size_t i = sinkElems; i < totalElems; ++i)
        bodyMax = std::max(bodyMax, std::fabs(bf16ToFloat(kp[i])));
      if (bodyMax > 0.0f && sinkMax > 2.5f * bodyMax)
        needSinks = true;
    }
  }
  chunk.sinkTokens = needSinks ? std::min(config_.sinkTokens, tokens) : 0;

  // Compute raw byte total and lossless metadata (ranges, INT8 scales, optional sinks).
  std::vector<LayerRange> ranges(layers);
  std::vector<std::byte> rawMeta;
  uint64_t rawBytes = 0;

  for (uint32_t l = 0; l < layers; ++l) {
    rawBytes += input.keys[l].size() + input.values[l].size();
    if (l < input.kScales.size())
      rawBytes += input.kScales[l].size();
    if (l < input.vScales.size())
      rawBytes += input.vScales[l].size();
    if (l < input.index.size())
      rawBytes += input.index[l].size();

    if (layout_.format == Format::BFloat16) {
      const size_t startElem = static_cast<size_t>(chunk.sinkTokens) * width;
      const size_t elems = static_cast<size_t>(tokens) * width;
      const auto *kp = reinterpret_cast<const uint16_t *>(input.keys[l].data());
      const auto *vp = reinterpret_cast<const uint16_t *>(input.values[l].data());
      float kMin = std::numeric_limits<float>::infinity();
      float kMax = -std::numeric_limits<float>::infinity();
      float vMin = std::numeric_limits<float>::infinity();
      float vMax = -std::numeric_limits<float>::infinity();
      for (size_t i = startElem; i < elems; ++i) {
        const float kv = bf16ToFloat(kp[i]);
        const float vv = bf16ToFloat(vp[i]);
        if (kv < kMin) kMin = kv;
        if (kv > kMax) kMax = kv;
        if (vv < vMin) vMin = vv;
        if (vv > vMax) vMax = vv;
      }
      if (!std::isfinite(kMin) || !std::isfinite(kMax)) {
        kMin = 0.0f;
        kMax = 0.0f;
      }
      if (!std::isfinite(vMin) || !std::isfinite(vMax)) {
        vMin = 0.0f;
        vMax = 0.0f;
      }
      ranges[l] = {kMin, kMax, vMin, vMax};
      appendPod(rawMeta, ranges[l]);
    } else {
      const uint32_t ksLen = l < input.kScales.size() ? static_cast<uint32_t>(input.kScales[l].size()) : 0;
      const uint32_t vsLen = l < input.vScales.size() ? static_cast<uint32_t>(input.vScales[l].size()) : 0;
      appendPod(rawMeta, ksLen);
      appendPod(rawMeta, vsLen);
      if (ksLen)
        rawMeta.insert(rawMeta.end(), input.kScales[l].begin(), input.kScales[l].end());
      if (vsLen)
        rawMeta.insert(rawMeta.end(), input.vScales[l].begin(), input.vScales[l].end());
    }

    if (chunk.sinkTokens > 0) {
      const size_t elemBytes = layout_.format == Format::BFloat16 ? sizeof(uint16_t) : sizeof(int8_t);
      const size_t sinkBytes = static_cast<size_t>(chunk.sinkTokens) * width * elemBytes;
      rawMeta.insert(rawMeta.end(), input.keys[l].begin(),
                     input.keys[l].begin() + static_cast<std::ptrdiff_t>(sinkBytes));
      rawMeta.insert(rawMeta.end(), input.values[l].begin(),
                     input.values[l].begin() + static_cast<std::ptrdiff_t>(sinkBytes));
    }
  }
  chunk.rawBytes = rawBytes;
  chunk.metaUncompressedBytes = static_cast<uint32_t>(rawMeta.size());
  chunk.metaPayload = lzfseCompress(rawMeta);

  // Pack sparse-attention index bytes separately so PageForm::Index restores skip VideoToolbox.
  std::vector<std::byte> rawIdx;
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
      appendPod(rawIdx, len);
      if (len)
        rawIdx.insert(rawIdx.end(), input.index[l].begin(), input.index[l].end());
    }
  }
  chunk.indexUncompressedBytes = static_cast<uint32_t>(rawIdx.size());
  chunk.indexPayload = lzfseCompress(rawIdx);

  // Encode stacked vertical slice(s) on the reusable hardware VTCompressionSession.
  impl_->ensureEncoder(width, sliceHeight, config_.quality);
  CVPixelBufferPoolRef pool = VTCompressionSessionGetPixelBufferPool(impl_->encSession);
  if (!pool)
    throw std::runtime_error("VideoToolboxKvCodec: missing encoder pixel buffer pool");

  const void *fpKeys[] = {kVTEncodeFrameOptionKey_ForceKeyFrame};
  const void *fpVals[] = {kCFBooleanTrue};
  CFDictionaryRef frameProps = CFDictionaryCreate(kCFAllocatorDefault, fpKeys, fpVals, 1,
                                                  &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);

  std::vector<std::unique_ptr<EncodeCapture>> captures;
  captures.reserve(sliceCount);

  try {
    const uint32_t frameTokens = pagesPerFrame > 0 ? (pagesPerFrame * kPageTokens) : tokens;
    for (uint32_t s = 0; s < sliceCount; ++s) {
      CVPixelBufferRef pb = nullptr;
      const CVReturn cr = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pb);
      if (cr != kCVReturnSuccess || !pb)
        throw std::runtime_error("VideoToolboxKvCodec: CVPixelBufferPoolCreatePixelBuffer failed");

      CVPixelBufferLockBaseAddress(pb, 0);
      auto *yBase = static_cast<uint16_t *>(CVPixelBufferGetBaseAddressOfPlane(pb, 0));
      const size_t yStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0) / sizeof(uint16_t);
      const uint32_t firstLayer = pagesPerFrame > 0 ? 0u : (s * maxLayersPerSlice);
      const uint32_t endLayer = pagesPerFrame > 0 ? layers : std::min(layers, firstLayer + maxLayersPerSlice);
      const uint32_t firstTok = pagesPerFrame > 0 ? (s * frameTokens) : 0u;
      const uint32_t endTok = firstTok + frameTokens;
      uint32_t outRow = 0;

      for (uint32_t l = firstLayer; l < endLayer; ++l) {
        if (layout_.format == Format::BFloat16) {
          const auto *kp = reinterpret_cast<const uint16_t *>(input.keys[l].data());
          const auto *vp = reinterpret_cast<const uint16_t *>(input.values[l].data());
          const float kMin = ranges[l].kMin;
          const float kInv = (ranges[l].kMax > kMin) ? (1023.0f / (ranges[l].kMax - kMin)) : 0.0f;
          const float vMin = ranges[l].vMin;
          const float vInv = (ranges[l].vMax > vMin) ? (1023.0f / (ranges[l].vMax - vMin)) : 0.0f;
          const uint32_t srcStartTok = chunk.sinkTokens < tokens ? chunk.sinkTokens : 0;
          for (uint32_t t = firstTok; t < endTok; ++t) {
            uint16_t *dst = yBase + static_cast<size_t>(outRow++) * yStride;
            const uint32_t srcTok = t < chunk.sinkTokens ? srcStartTok : t;
            const uint16_t *src = kp + static_cast<size_t>(srcTok) * width;
            for (uint32_t x = 0; x < width; ++x) {
              const int32_t q = std::clamp(static_cast<int32_t>(std::lround((bf16ToFloat(src[x]) - kMin) * kInv)), 0, 1023);
              dst[x] = static_cast<uint16_t>(q << 6);
            }
          }
          for (uint32_t t = firstTok; t < endTok; ++t) {
            uint16_t *dst = yBase + static_cast<size_t>(outRow++) * yStride;
            const uint32_t srcTok = t < chunk.sinkTokens ? srcStartTok : t;
            const uint16_t *src = vp + static_cast<size_t>(srcTok) * width;
            for (uint32_t x = 0; x < width; ++x) {
              const int32_t q = std::clamp(static_cast<int32_t>(std::lround((bf16ToFloat(src[x]) - vMin) * vInv)), 0, 1023);
              dst[x] = static_cast<uint16_t>(q << 6);
            }
          }
        } else {
          const auto *kp = reinterpret_cast<const int8_t *>(input.keys[l].data());
          const auto *vp = reinterpret_cast<const int8_t *>(input.values[l].data());
          for (uint32_t t = firstTok; t < endTok; ++t) {
            uint16_t *dst = yBase + static_cast<size_t>(outRow++) * yStride;
            const int8_t *src = kp + static_cast<size_t>(t) * width;
            for (uint32_t x = 0; x < width; ++x) {
              const uint32_t q10 = static_cast<uint32_t>(static_cast<int32_t>(src[x]) + 128) << 2;
              dst[x] = static_cast<uint16_t>(q10 << 6);
            }
          }
          for (uint32_t t = firstTok; t < endTok; ++t) {
            uint16_t *dst = yBase + static_cast<size_t>(outRow++) * yStride;
            const int8_t *src = vp + static_cast<size_t>(t) * width;
            for (uint32_t x = 0; x < width; ++x) {
              const uint32_t q10 = static_cast<uint32_t>(static_cast<int32_t>(src[x]) + 128) << 2;
              dst[x] = static_cast<uint16_t>(q10 << 6);
            }
          }
        }
      }
      // Pad any unused rows in the final partial slice with mid-gray.
      while (outRow < sliceHeight) {
        std::fill_n(yBase + static_cast<size_t>(outRow++) * yStride, width, static_cast<uint16_t>(512u << 6));
      }
      fillNeutralChroma(pb);
      CVPixelBufferUnlockBaseAddress(pb, 0);

      auto cap = std::make_unique<EncodeCapture>();
      const CMTime pts = CMTimeMake(impl_->ptsCounter++, 30);
      // Keyframe on frame 0 (so every chunk is independently seekable); P-frames on 1..N-1.
      CFDictionaryRef thisFrameProps = (pagesPerFrame == 0 || s == 0) ? frameProps : nullptr;
      const OSStatus st = VTCompressionSessionEncodeFrame(impl_->encSession, pb, pts, kCMTimeInvalid, thisFrameProps,
                                                          cap.get(), nullptr);
      CVPixelBufferRelease(pb);
      if (st != noErr)
        throw std::runtime_error("VideoToolboxKvCodec: VTCompressionSessionEncodeFrame failed (" + std::to_string(st) +
                                 ")");
      captures.push_back(std::move(cap));
    }

    const OSStatus fl = VTCompressionSessionCompleteFrames(impl_->encSession, kCMTimeInvalid);
    if (fl != noErr)
      throw std::runtime_error("VideoToolboxKvCodec: HEVC encode completion failed");
    for (const auto &cap : captures) {
      if (cap->status != noErr || cap->annexB.empty())
        throw std::runtime_error("VideoToolboxKvCodec: HEVC encode slice failed");
      chunk.sliceByteLengths.push_back(static_cast<uint32_t>(cap->annexB.size()));
      chunk.hevcPayload.insert(chunk.hevcPayload.end(), cap->annexB.begin(), cap->annexB.end());
    }
  } catch (...) {
    VTCompressionSessionCompleteFrames(impl_->encSession, kCMTimeInvalid);
    CFRelease(frameProps);
    throw;
  }
  CFRelease(frameProps);
  return chunk;
}

std::vector<std::vector<std::byte>> VideoToolboxKvCodec::decodeIndexOnly(const CompressedKvChunk &chunk) const {
  const std::vector<std::byte> rawIdx = lzfseDecompress(chunk.indexPayload, chunk.indexUncompressedBytes);
  std::vector<std::vector<std::byte>> out;
  unpackIndexVector(rawIdx, chunk.attentionLayers, out);
  return out;
}

KvBatchInput VideoToolboxKvCodec::decode(const CompressedKvChunk &chunk) {
  auto results = decodeBatch(std::span<const CompressedKvChunk>(&chunk, 1));
  return std::move(results.front());
}

std::vector<KvBatchInput> VideoToolboxKvCodec::decodeBatch(std::span<const CompressedKvChunk> chunks) {
  std::vector<KvBatchInput> outputs(chunks.size());
  if (chunks.empty())
    return outputs;

  struct MetaState final {
    std::vector<LayerRange> ranges;
    std::vector<std::array<uint16_t, 1024>> kLuts;
    std::vector<std::array<uint16_t, 1024>> vLuts;
    std::vector<std::vector<std::byte>> sinkK;
    std::vector<std::vector<std::byte>> sinkV;
  };
  std::vector<MetaState> metas(chunks.size());

  struct PendingSlice final {
    size_t chunkIdx = 0;
    uint32_t sliceIdx = 0;
    DecodeCapture capture;
  };
  std::vector<std::unique_ptr<PendingSlice>> pending;
  pending.reserve(chunks.size());

  // 1. Unpack lossless metadata and submit all HEVC slices asynchronously into the Media Engine.
  for (size_t ci = 0; ci < chunks.size(); ++ci) {
    const CompressedKvChunk &chunk = chunks[ci];
    const uint32_t layers = chunk.attentionLayers;
    const uint32_t tokens = chunk.pageCount * kPageTokens;
    const uint32_t width = chunk.width;
    const size_t elemBytes = chunk.format == Format::BFloat16 ? sizeof(uint16_t) : sizeof(int8_t);
    const size_t layerTensorBytes = static_cast<size_t>(tokens) * width * elemBytes;

    KvBatchInput &out = outputs[ci];
    out.pageCount = chunk.pageCount;
    out.preserveSinks = chunk.sinkTokens > 0;
    out.keys.resize(layers);
    out.values.resize(layers);
    out.kScales.resize(layers);
    out.vScales.resize(layers);
    out.index = decodeIndexOnly(chunk);

    MetaState &meta = metas[ci];
    meta.ranges.resize(layers);
    if (chunk.format == Format::BFloat16) {
      meta.kLuts.resize(layers);
      meta.vLuts.resize(layers);
    }
    meta.sinkK.resize(layers);
    meta.sinkV.resize(layers);

    const std::vector<std::byte> rawMeta = lzfseDecompress(chunk.metaPayload, chunk.metaUncompressedBytes);
    size_t metaOff = 0;
    const size_t sinkBytes = static_cast<size_t>(chunk.sinkTokens) * width * elemBytes;

    for (uint32_t l = 0; l < layers; ++l) {
      out.keys[l].resize(layerTensorBytes);
      out.values[l].resize(layerTensorBytes);
      if (chunk.format == Format::BFloat16) {
        meta.ranges[l] = readPod<LayerRange>(rawMeta, metaOff);
        const float kMin = meta.ranges[l].kMin;
        const float kScale = (meta.ranges[l].kMax - kMin) / 1023.0f;
        const float vMin = meta.ranges[l].vMin;
        const float vScale = (meta.ranges[l].vMax - vMin) / 1023.0f;
        for (uint32_t q = 0; q < 1024; ++q) {
          meta.kLuts[l][q] = floatToBf16(kMin + static_cast<float>(q) * kScale);
          meta.vLuts[l][q] = floatToBf16(vMin + static_cast<float>(q) * vScale);
        }
      } else {
        const uint32_t ksLen = readPod<uint32_t>(rawMeta, metaOff);
        const uint32_t vsLen = readPod<uint32_t>(rawMeta, metaOff);
        if (metaOff + ksLen + vsLen > rawMeta.size())
          throw std::runtime_error("VideoToolboxKvCodec: truncated scale metadata");
        out.kScales[l].assign(rawMeta.begin() + static_cast<std::ptrdiff_t>(metaOff),
                              rawMeta.begin() + static_cast<std::ptrdiff_t>(metaOff + ksLen));
        metaOff += ksLen;
        out.vScales[l].assign(rawMeta.begin() + static_cast<std::ptrdiff_t>(metaOff),
                              rawMeta.begin() + static_cast<std::ptrdiff_t>(metaOff + vsLen));
        metaOff += vsLen;
      }
      if (sinkBytes > 0) {
        if (metaOff + 2 * sinkBytes > rawMeta.size())
          throw std::runtime_error("VideoToolboxKvCodec: truncated sink metadata");
        meta.sinkK[l].assign(rawMeta.begin() + static_cast<std::ptrdiff_t>(metaOff),
                             rawMeta.begin() + static_cast<std::ptrdiff_t>(metaOff + sinkBytes));
        metaOff += sinkBytes;
        meta.sinkV[l].assign(rawMeta.begin() + static_cast<std::ptrdiff_t>(metaOff),
                             rawMeta.begin() + static_cast<std::ptrdiff_t>(metaOff + sinkBytes));
        metaOff += sinkBytes;
      }
    }

    size_t hevcOff = 0;
    for (uint32_t s = 0; s < chunk.sliceByteLengths.size(); ++s) {
      const uint32_t sLen = chunk.sliceByteLengths[s];
      if (hevcOff + sLen > chunk.hevcPayload.size())
        throw std::runtime_error("VideoToolboxKvCodec: truncated HEVC slice");
      const ParsedAnnexB parsed =
          parseAnnexB(std::span<const std::byte>(chunk.hevcPayload.data() + hevcOff, sLen));
      hevcOff += sLen;

      // Flush pending frames before recreating decoder if format parameters changed.
      if (impl_->decSession && impl_->decParamSets != parsed.paramSets)
        VTDecompressionSessionWaitForAsynchronousFrames(impl_->decSession);
      impl_->ensureDecoder(parsed.paramSets);

      CMBlockBufferRef blockBuf = nullptr;
      OSStatus st = CMBlockBufferCreateWithMemoryBlock(
          kCFAllocatorDefault, nullptr, parsed.hvccFrame.size(), kCFAllocatorDefault, nullptr, 0,
          parsed.hvccFrame.size(), 0, &blockBuf);
      if (st != noErr || !blockBuf)
        throw std::runtime_error("VideoToolboxKvCodec: CMBlockBufferCreate failed");
      CMBlockBufferReplaceDataBytes(parsed.hvccFrame.data(), blockBuf, 0, parsed.hvccFrame.size());

      CMSampleBufferRef sampleBuf = nullptr;
      const size_t sampleSize = parsed.hvccFrame.size();
      st = CMSampleBufferCreateReady(kCFAllocatorDefault, blockBuf, impl_->decFormat, 1, 0, nullptr, 1, &sampleSize,
                                     &sampleBuf);
      CFRelease(blockBuf);
      if (st != noErr || !sampleBuf)
        throw std::runtime_error("VideoToolboxKvCodec: CMSampleBufferCreateReady failed");

      auto ps = std::make_unique<PendingSlice>();
      ps->chunkIdx = ci;
      ps->sliceIdx = s;
      const VTDecodeFrameFlags flags = kVTDecodeFrame_EnableAsynchronousDecompression;
      st = VTDecompressionSessionDecodeFrame(impl_->decSession, sampleBuf, flags, &ps->capture, nullptr);
      CFRelease(sampleBuf);
      if (st != noErr)
        throw std::runtime_error("VideoToolboxKvCodec: VTDecompressionSessionDecodeFrame failed");
      pending.push_back(std::move(ps));
    }
  }

  // 2. Drain the Media Engine ONCE for the entire batch.
  if (impl_->decSession)
    VTDecompressionSessionWaitForAsynchronousFrames(impl_->decSession);

  // 3. Unpack all decoded CVPixelBuffers back to BF16 / INT8 planes.
  auto releaseAll = [&]() noexcept {
    for (auto &ps : pending) {
      if (ps->capture.pixelBuffer) {
        CVPixelBufferRelease(ps->capture.pixelBuffer);
        ps->capture.pixelBuffer = nullptr;
      }
    }
  };

  try {
    for (auto &ps : pending) {
      if (ps->capture.status != noErr || !ps->capture.pixelBuffer)
        throw std::runtime_error("VideoToolboxKvCodec: HEVC decode frame failed");

      const CompressedKvChunk &chunk = chunks[ps->chunkIdx];
      KvBatchInput &out = outputs[ps->chunkIdx];
      const MetaState &meta = metas[ps->chunkIdx];
      const uint32_t layers = chunk.attentionLayers;
      const uint32_t tokens = chunk.pageCount * kPageTokens;
      const uint32_t width = chunk.width;
      const bool temporal = chunk.pagesPerFrame > 0;
      const uint32_t frameTokens = temporal ? (chunk.pagesPerFrame * kPageTokens) : tokens;
      const uint32_t maxLayersPerSlice = temporal ? layers : std::max<uint32_t>(1, chunk.sliceHeight / (2 * tokens));
      const size_t elemBytes = chunk.format == Format::BFloat16 ? sizeof(uint16_t) : sizeof(int8_t);
      const size_t sinkBytes = static_cast<size_t>(chunk.sinkTokens) * width * elemBytes;

      CVPixelBufferLockBaseAddress(ps->capture.pixelBuffer, kCVPixelBufferLock_ReadOnly);
      const auto *yBase = static_cast<const uint16_t *>(CVPixelBufferGetBaseAddressOfPlane(ps->capture.pixelBuffer, 0));
      const size_t yStride = CVPixelBufferGetBytesPerRowOfPlane(ps->capture.pixelBuffer, 0) / sizeof(uint16_t);

      const uint32_t firstLayer = temporal ? 0u : (ps->sliceIdx * maxLayersPerSlice);
      const uint32_t endLayer = temporal ? layers : std::min(layers, firstLayer + maxLayersPerSlice);
      const uint32_t firstTok = temporal ? (ps->sliceIdx * frameTokens) : 0u;
      const uint32_t endTok = firstTok + frameTokens;
      uint32_t inRow = 0;

      static const auto kInt8Lut = []() {
        std::array<int8_t, 1024> lut{};
        for (int32_t q10 = 0; q10 < 1024; ++q10)
          lut[static_cast<size_t>(q10)] = static_cast<int8_t>(std::clamp(((q10 + 2) >> 2) - 128, -128, 127));
        return lut;
      }();

      for (uint32_t l = firstLayer; l < endLayer; ++l) {
        if (chunk.format == Format::BFloat16) {
          auto *kp = reinterpret_cast<uint16_t *>(out.keys[l].data());
          auto *vp = reinterpret_cast<uint16_t *>(out.values[l].data());
          const auto &kLut = meta.kLuts[l];
          const auto &vLut = meta.vLuts[l];
          for (uint32_t t = firstTok; t < endTok; ++t) {
            const uint16_t *src = yBase + static_cast<size_t>(inRow++) * yStride;
            uint16_t *dst = kp + static_cast<size_t>(t) * width;
            for (uint32_t x = 0; x < width; ++x)
              dst[x] = kLut[src[x] >> 6];
          }
          for (uint32_t t = firstTok; t < endTok; ++t) {
            const uint16_t *src = yBase + static_cast<size_t>(inRow++) * yStride;
            uint16_t *dst = vp + static_cast<size_t>(t) * width;
            for (uint32_t x = 0; x < width; ++x)
              dst[x] = vLut[src[x] >> 6];
          }
        } else {
          auto *kp = reinterpret_cast<int8_t *>(out.keys[l].data());
          auto *vp = reinterpret_cast<int8_t *>(out.values[l].data());
          for (uint32_t t = firstTok; t < endTok; ++t) {
            const uint16_t *src = yBase + static_cast<size_t>(inRow++) * yStride;
            int8_t *dst = kp + static_cast<size_t>(t) * width;
            for (uint32_t x = 0; x < width; ++x)
              dst[x] = kInt8Lut[src[x] >> 6];
          }
          for (uint32_t t = firstTok; t < endTok; ++t) {
            const uint16_t *src = yBase + static_cast<size_t>(inRow++) * yStride;
            int8_t *dst = vp + static_cast<size_t>(t) * width;
            for (uint32_t x = 0; x < width; ++x)
              dst[x] = kInt8Lut[src[x] >> 6];
          }
        }
        if (firstTok == 0 && sinkBytes > 0) {
          std::memcpy(out.keys[l].data(), meta.sinkK[l].data(), sinkBytes);
          std::memcpy(out.values[l].data(), meta.sinkV[l].data(), sinkBytes);
        }
      }
      CVPixelBufferUnlockBaseAddress(ps->capture.pixelBuffer, kCVPixelBufferLock_ReadOnly);
      CVPixelBufferRelease(ps->capture.pixelBuffer);
      ps->capture.pixelBuffer = nullptr;
    }
  } catch (...) {
    releaseAll();
    throw;
  }
  return outputs;
}

} // namespace splash::kv

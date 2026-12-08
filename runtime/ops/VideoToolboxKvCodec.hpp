#pragma once

#include "ops/PagedKv.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace splash::kv {

struct VideoToolboxKvConfig final {
  // VideoToolbox kVTCompressionPropertyKey_Quality in [0.05, 1.0].
  // 0.75 yields ~2.8-3.7x compression with >0.993-0.999 cosine similarity.
  float quality = 0.75f;
  // Number of leading tokens in page 0 stored losslessly as attention sinks.
  uint32_t sinkTokens = 4;
};

struct KvBatchInput final {
  // Per-attention-layer raw K/V payload bytes (pageCount * kPageTokens rows).
  std::vector<std::vector<std::byte>> keys;
  std::vector<std::vector<std::byte>> values;
  // Per-attention-layer INT8 scale bytes (empty for BF16).
  std::vector<std::vector<std::byte>> kScales;
  std::vector<std::vector<std::byte>> vScales;
  // Per-attention-layer sparse-attention pooled key index bytes (lossless).
  std::vector<std::vector<std::byte>> index;
  uint32_t pageCount = 1;
  bool preserveSinks = false;
};

struct CompressedKvChunk final {
  static constexpr uint32_t kMagic = 0x56544B56u; // "VKTV"
  static constexpr uint32_t kVersion = 2;

  Format format = Format::Int8;
  uint32_t attentionLayers = 0;
  uint32_t kvHeads = 0;
  uint32_t headDim = 0;
  uint32_t pageCount = 0;
  uint32_t width = 0;
  uint32_t sliceHeight = 0;
  uint32_t sliceCount = 0;
  uint32_t pagesPerFrame = 0; // >0: temporal HEVC GOP (I+P frames); 0: spatial layer slices
  uint32_t sinkTokens = 0;
  uint64_t rawBytes = 0;

  // Concatenated Annex-B HEVC Main10 IDR NALUs for each vertical slice.
  std::vector<uint32_t> sliceByteLengths;
  std::vector<std::byte> hevcPayload;
  // LZFSE-compressed lossless metadata (BF16 layer ranges, INT8 scales, optional sinks).
  std::vector<std::byte> metaPayload;
  uint32_t metaUncompressedBytes = 0;
  // LZFSE-compressed sparse-attention index bytes (decodable without VideoToolbox).
  std::vector<std::byte> indexPayload;
  uint32_t indexUncompressedBytes = 0;

  [[nodiscard]] std::vector<std::byte> serialize() const;
  [[nodiscard]] static CompressedKvChunk deserialize(std::span<const std::byte> wire);
  // Fast check + extraction of only the sparse-attention index from serialized bytes.
  [[nodiscard]] static std::vector<std::vector<std::byte>>
  decodeIndexFromWire(std::span<const std::byte> wire, uint32_t attentionLayers);
};

// Hardware-accelerated 10-bit monochrome HEVC KV cache codec using Apple's
// VideoToolbox.framework Media Engine. Each instance owns reusable compression
// and decompression sessions so worker threads incur zero session setup per block.
// Not thread-safe per instance: give each worker thread its own instance.
class VideoToolboxKvCodec final {
public:
  VideoToolboxKvCodec(Layout layout, VideoToolboxKvConfig config = {});
  ~VideoToolboxKvCodec();

  VideoToolboxKvCodec(const VideoToolboxKvCodec &) = delete;
  VideoToolboxKvCodec &operator=(const VideoToolboxKvCodec &) = delete;

  [[nodiscard]] const Layout &layout() const noexcept { return layout_; }
  [[nodiscard]] const VideoToolboxKvConfig &config() const noexcept { return config_; }

  [[nodiscard]] CompressedKvChunk encode(const KvBatchInput &input);
  [[nodiscard]] KvBatchInput decode(const CompressedKvChunk &chunk);
  // Pipelined batch decode: submits all chunks asynchronously into the Media Engine
  // and drains once per batch rather than once per 32-token page.
  [[nodiscard]] std::vector<KvBatchInput> decodeBatch(std::span<const CompressedKvChunk> chunks);
  [[nodiscard]] std::vector<std::vector<std::byte>> decodeIndexOnly(const CompressedKvChunk &chunk) const;

private:
  struct Impl;
  Layout layout_;
  VideoToolboxKvConfig config_;
  Impl *impl_ = nullptr;
};

} // namespace splash::kv

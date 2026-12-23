#pragma once

#include "metal/MetalBackend.hpp"
#include "model/WeightLayout.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {

namespace gguf {
struct Fill;
} // namespace gguf

class WeightStoreError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct WeightFileRecord final {
  std::string relativePath;
  std::string magic;
  uint32_t layer = 0;
  uint32_t type = 0;
  uint64_t declaredBytes = 0;
  // What the image was written from (ModelDescriptor::sourceIdentity).
  std::string contentIdentity{};
  // Each tensor it holds and the format it loads in (gguf::imageFormats,
  // vision::imageFormats): two builds that load a source in other formats
  // compute other caches from it.
  std::string formats{};
  // It computes nothing a cache holds (gguf::Image::cacheFree).
  bool cacheFree = false;
};

// The lowercase hex SHA-256 of bytes or text.
[[nodiscard]] std::string weightDigest(std::span<const uint8_t> bytes);
[[nodiscard]] std::string weightDigest(std::string_view text);
// A SHA-256 digest in lowercase hex.
[[nodiscard]] inline std::string digestHex(std::span<const uint8_t, 32> digest) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result;
  result.reserve(2 * digest.size());
  for (uint8_t byte : digest) {
    result += digits[byte >> 4];
    result += digits[byte & 15];
  }
  return result;
}

// The file of a loaded image (WeightImages): its header checked, its
// sections read in order as aligned views of the image's buffer. An image
// reserved without memory (one WeightImages loads while released) gives views
// that are handles of no memory, and the bytes its readers parse on the
// host, its header and descriptors, are those its plan writes there
// (`planned`, gguf::Image::fills): its weights' layout is read at no memory.
class WeightFile final {
public:
  WeightFile(metal::MetalBackend &backend, metal::MetalBuffer image,
             std::string relativePath, std::string_view expectedMagic,
             uint32_t expectedLayer, uint32_t expectedType,
             uint64_t declaredBytes, std::string contentIdentity,
             std::shared_ptr<const std::vector<gguf::Fill>> planned = {}, std::string formats = {},
             bool cacheFree = false);
  ~WeightFile();

  WeightFile(const WeightFile &) = delete;
  WeightFile &operator=(const WeightFile &) = delete;
  WeightFile(WeightFile &&) noexcept;
  WeightFile &operator=(WeightFile &&) noexcept;

  [[nodiscard]] metal::MetalBuffer section(uint64_t bytes,
                                            std::string_view label);
  // The next section, of `bytes` bytes, as a reader parses it on the host:
  // the image's bytes, or, while it holds no memory, those its plan writes
  // there.
  [[nodiscard]] std::span<const uint8_t> read(uint64_t bytes, std::string_view label);
  // Requires the sections read to cover the whole file.
  void finish();
  [[nodiscard]] const WeightFileRecord &record() const noexcept;

  // The Q4_K metadata planes hold one F32 pair per block in their first
  // half. Descriptors still cover the original extent and format.
  bool uniformQ4K = false;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// A norm of `width` multipliers: F32 when `float32` (a GGUF image keeps its
// norms as the GGUF stores them), bf16 otherwise; of `epsilon`, which every
// loader states (ops::NormWeights::epsilon).
[[nodiscard]] ops::NormWeights readNorm(WeightFile &file, uint32_t width,
                                        bool float32, std::string_view label,
                                        double epsilon);

// GGUF image sections: a descriptor, then plane0, optional plane1
// and metadata, each 16 KiB aligned (GgufTensorDescriptor and the layout in
// model/GgufImageLayout.hpp); or, for F32 and BF16 values, the rows as stored.
// Trellis matrices use a separate descriptor and packed planes. For those
// stacks the image's expert count must agree with the model's.
[[nodiscard]] ops::QuantizedSegment readQuantizedSegment(WeightFile &file, std::string_view label,
                                                          uint32_t experts = 1);
// A float segment, a descriptor and its rows as stored: F32 or BF16 values or
// a quantized format's native rows (the MoE router, which the float
// projection runs in fp32), or a packed oQh indexer projection.
[[nodiscard]] ops::QuantizedSegment readFloatSegment(WeightFile &file, std::string_view label);
// A single-tensor projection; its descriptor must hold the layout's sizes.
[[nodiscard]] ops::Projection readBlockProjection(WeightFile &file, uint32_t outputSize,
                                                  uint32_t inputSize, std::string_view label);
// The token table's rows as stored in a GGUF format (ops::StoredRows),
// gathered, never multiplied.
[[nodiscard]] ops::EmbeddingWeights readBlockEmbedding(WeightFile &file, uint32_t outputSize,
                                                       uint32_t inputSize, std::string_view label);

[[nodiscard]] std::string
weightManifestFingerprint(std::span<const WeightFileRecord> records);

} // namespace splash::model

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
  // Each tensor's load format: caches computed from other formats differ.
  std::string formats{};
};

[[nodiscard]] std::string weightDigest(std::span<const uint8_t> bytes);
[[nodiscard]] std::string weightDigest(std::string_view text);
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

// Reads a loaded image's sections in order as aligned views of its buffer. An image without memory
// (loaded while released) gives empty handles and reads host bytes from its plan (`planned`).
class WeightFile final {
public:
  WeightFile(metal::MetalBackend &backend, metal::MetalBuffer image,
             std::string relativePath, std::string_view expectedMagic,
             uint32_t expectedLayer, uint32_t expectedType,
             uint64_t declaredBytes, std::string contentIdentity,
             std::shared_ptr<const std::vector<gguf::Fill>> planned = {}, std::string formats = {});
  ~WeightFile();

  WeightFile(const WeightFile &) = delete;
  WeightFile &operator=(const WeightFile &) = delete;
  WeightFile(WeightFile &&) noexcept;
  WeightFile &operator=(WeightFile &&) noexcept;

  [[nodiscard]] metal::MetalBuffer section(uint64_t bytes,
                                            std::string_view label);
  [[nodiscard]] metal::MetalBuffer view(const metal::MetalBuffer &section, uint64_t offset, uint64_t bytes) const;
  // Host bytes, from the plan while the image holds no memory.
  [[nodiscard]] std::span<const uint8_t> read(uint64_t bytes, std::string_view label);
  // Throws unless every section was read.
  const WeightFileRecord &finish();

  // The head's planes are split (GGUF_FMT_SPLIT) within plane0's section, and their norms follow its metadata.
  bool splitHead = false;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// F32 multipliers when `float32`, else bf16.
[[nodiscard]] ops::NormWeights readNorm(WeightFile &file, uint32_t width,
                                        bool float32, std::string_view label,
                                        double epsilon);

// GGUF image sections: a descriptor, then plane0, optional plane1 and metadata, each 16 KiB
// aligned (model/GgufImageLayout.hpp), or F32 and BF16 rows as stored.
[[nodiscard]] ops::QuantizedSegment readQuantizedSegment(WeightFile &file, std::string_view label,
                                                          uint32_t experts = 1);
// F32 or BF16 rows, a quantized format's native rows, or a packed oQh indexer projection.
[[nodiscard]] ops::QuantizedSegment readFloatSegment(WeightFile &file, std::string_view label);
[[nodiscard]] ops::Projection readBlockProjection(WeightFile &file, uint32_t outputSize,
                                                  uint32_t inputSize, std::string_view label);
// readFloatSegment's rows with fp32 outputs, which the indexer and the message gates compute in; the steps of a loop
// adapter name their own.
[[nodiscard]] ops::Projection readFloatProjection(WeightFile &file, uint32_t outputSize, uint32_t inputSize,
                                                  std::string_view label);
// The vocabulary head, which its image ends with.
[[nodiscard]] ops::Projection readHead(WeightFile &file, uint32_t vocabulary, uint32_t inputSize);
// Rows as stored (ops::StoredRows), gathered, never multiplied.
[[nodiscard]] ops::EmbeddingWeights readBlockEmbedding(WeightFile &file, uint32_t outputSize,
                                                       uint32_t inputSize, std::string_view label);

[[nodiscard]] std::string
weightManifestFingerprint(std::span<const WeightFileRecord> records);

} // namespace splash::model

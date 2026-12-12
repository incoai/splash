#pragma once

#include "ops/SealKvStorageLayout.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace splash::ops {

// SealKV's CPTC payload encoder. The caller supplies the L=10 reconstruction
// table (the paper's 1,024 BF16 values, promoted to float); keeping the table
// as runtime data lets the Metal path use the same generated codebook.
class SealKvCodec final {
public:
  enum class Tensor : uint8_t { Key, Value };
  static constexpr uint32_t kBlockTokens = 16;
  static constexpr uint32_t kTrellisBits = 10;
  static constexpr uint32_t kCodebookEntries = 1u << kTrellisBits;
  static constexpr uint32_t kMaximumPayloadBits = 4;

  // Builds the paper's L=10 codebook from the two published multipliers.
  // The result is the full 1,024-entry BF16 table, promoted to float.
  [[nodiscard]] static std::array<float, kCodebookEntries> codebook();

  // Encodes one normalized row with tail-biting CPTC. `payloadBits` is 2 or
  // 4 in SealKV's integrated configurations. The row length must be a whole
  // number of payload symbols and the codebook must contain 1,024 entries.
  // The returned bitstream is LSB-first and holds exactly row.size() symbols.
  [[nodiscard]] static std::vector<uint8_t> encode(std::span<const float> row, uint32_t payloadBits,
                                                   std::span<const float> codebook);

  // Decodes the bitstream returned by encode. It reads the circular CPTC
  // window for each symbol and reconstructs one value through `codebook`.
  static void decode(std::span<const uint8_t> packed, uint32_t values, uint32_t payloadBits,
                     std::span<const float> codebook, std::span<float> output);

  struct Block final {
    uint32_t dimensions = 0;
    uint32_t payloadBits = 0;
    uint16_t meanScale = 0;
    std::vector<uint8_t> meanCodes;
    std::array<uint16_t, kBlockTokens> residualScales{};
    std::vector<uint8_t> payload;

    [[nodiscard]] uint64_t bytes() const noexcept {
      return sizeof(meanScale) + meanCodes.size() + sizeof(residualScales) + payload.size();
    }
  };

  // Encodes one role (keys or values) of a completed, row-major 16-token
  // block. This host reference implements BMS, BF16 scales, FP16-normalized
  // residuals, and CPTC. The production seal path will use the Metal kernel.
  [[nodiscard]] static Block encodeBlock(std::span<const float> rows, uint32_t dimensions,
                                         uint32_t payloadBits);
  static void decodeBlock(const Block &block, std::span<float> rows);
  static void storeBlock(const Block &block, Tensor tensor, const SealKvStorageLayout &layout,
                         uint32_t layer, uint32_t head, uint32_t blockBegin,
                         std::span<std::byte> storage);
  [[nodiscard]] static Block loadBlock(Tensor tensor, const SealKvStorageLayout &layout,
                                       uint32_t layer, uint32_t head, uint32_t blockBegin,
                                       std::span<const std::byte> storage);
};

} // namespace splash::ops

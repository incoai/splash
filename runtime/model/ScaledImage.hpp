#pragma once

#include "model/GgufImageLayout.hpp"

#include <string>

namespace splash::model {

struct SourceTensor;

// Image-only tag. The three planes are two-bit trits or unmodified table
// codes, channel factors (then row factors and packed gains for trits),
// and half scales for groups of 128 trits or 64 table entries.
inline constexpr uint32_t kScaledImageType = 0x314c4353; // SCL1
[[nodiscard]] GgufTensorDescriptor scaledDescriptor(uint32_t bits, uint32_t rows, uint32_t columns);

struct ScaledSection {
  std::string name;
  GgufTensorDescriptor descriptor;
  const SourceTensor *codes, *channels, *scales, *factors, *gains;
  uint64_t words = 0, parameters = 0, groups = 0;
};

void writeScaled(uint8_t *image, const ScaledSection &part);

} // namespace splash::model

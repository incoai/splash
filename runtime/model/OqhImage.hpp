#pragma once

#include "metal/abi/Trellis.h"
#include "model/GgufImageLayout.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace splash::model {

struct OqhProjection;

// An image-only tag ("OQH3"), outside the GGUF type and kernel format tables.
// Keep the descriptor footprint of every other projection. For this tag the
// four layout words are code, expert count, input and output rotation sizes.
// Each expert owns [input signs, output signs], even when all the experts'
// input signs on disk are shared. Row scales already include the code's unit.
inline constexpr uint32_t kOqhImageType = 0x3348514f;

[[nodiscard]] inline std::optional<GgufTensorDescriptor>
oqhDescriptor(uint32_t code, uint32_t outputs, uint32_t inputs, uint32_t experts, uint32_t rotIn, uint32_t rotOut) {
  if (!trellis_words(code) || !outputs || !inputs || !experts || outputs % experts || inputs % 64 ||
      inputs / 64 < trellis_tile_parts(false) || rotIn != std::min(TRELLIS_ROTATION_MAX, inputs & -inputs) ||
      rotOut != TRELLIS_OUTPUT_BLOCK || (outputs / experts) % rotOut)
    return std::nullopt;
  const uint64_t tiles = uint64_t{outputs / 16} * (inputs / 16);
  return GgufTensorDescriptor{.type = kOqhImageType,
                              .outputSize = outputs,
                              .inputSize = inputs,
                              .p0 = code,
                              .p1 = experts,
                              .metaBytes = rotIn,
                              .metaGroups = rotOut,
                              .plane0Bytes = tiles * trellis_words(code) * sizeof(uint32_t),
                              .plane1Bytes = (uint64_t{experts} * inputs + outputs) / 8,
                              .metaTotalBytes = uint64_t{outputs} * sizeof(float)};
}

// The same row range of every matrix in a checkpoint projection. The plan
// lives with its checkpoint, including across image releases and restores.
struct OqhSection final {
  std::string name;
  const OqhProjection *source;
  uint32_t first, rows;
  GgufTensorDescriptor descriptor;
  uint64_t words, signs, scales;
};

// The same per-expert signs and scales in an image or in expert staging.
void writeOqhMetadata(uint8_t *image, const OqhSection &section);
void addOqhTasks(uint8_t *image, const OqhSection &section, std::vector<std::function<void()>> &tasks);

} // namespace splash::model

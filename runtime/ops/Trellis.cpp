#include "ops/Trellis.hpp"

#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {

void requireTrellis(const QuantizedSegment &s, uint32_t experts, std::string_view label) {
  const uint64_t n = s.outputSize, k = s.inputSize;
  const bool mixed = s.trellisCode == 0 && experts > 1;
  if (!s.isTrellis() || (!mixed && !trellis_words(s.trellisCode)) || !n || !k || !experts || n % experts ||
      n / experts % TRELLIS_OUTPUT_BLOCK || s.rotOut != TRELLIS_OUTPUT_BLOCK || !trellis_rotation_block(s.rotIn) ||
      k % s.rotIn || k % 64 || k / 64 < trellis_tile_parts(false))
    throw std::invalid_argument(std::string(label) + " has invalid trellis dimensions");
  const uint64_t tileBytes = (n / 16) * (k / 16) * (mixed ? TrellisT2 : s.trellisCode) * sizeof(uint32_t);
  requireBytes(s.plane0, tileBytes + (mixed ? trellis_expert_table_bytes(experts) : 0), label);
  requireBytes(s.plane1, (k * experts + n) / 8, label);
  requireBytes(s.meta, n * sizeof(float), label);
}

QuantizedSegment QuantizedSegment::trellis(uint32_t code, uint32_t rotIn, uint32_t rotOut,
                                           uint32_t outputSize, uint32_t inputSize, metal::MetalBuffer words,
                                           metal::MetalBuffer signs, metal::MetalBuffer scales, uint32_t experts) {
  QuantizedSegment result{std::move(words), std::move(signs), std::move(scales), outputSize, inputSize,
                          0, GGUF_FMT_COUNT, Layout::Trellis, code, rotIn, rotOut};
  requireTrellis(result, experts, "trellis weights");
  return result;
}

} // namespace splash::ops

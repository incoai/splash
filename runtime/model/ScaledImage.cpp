#include "model/ScaledImage.hpp"
#include "model/WeightSource.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace splash::model {

GgufTensorDescriptor scaledDescriptor(uint32_t bits, uint32_t rows, uint32_t columns) {
  if (bits < 2 || (bits > 4 && bits != 8) || !rows || !columns || columns % 512)
    throw WeightStoreError("invalid scaled matrix shape");
  const uint64_t n = uint64_t{rows} * columns;
  return {.type = kScaledImageType, .outputSize = rows, .inputSize = columns, .p0 = bits,
          .plane0Bytes = n / 8 * bits,
          .plane1Bytes = 2ull * columns + (bits == 2 ? 2ull * rows + n / 64 : 0),
          .metaTotalBytes = n / (bits == 2 ? 64 : 32)};
}

namespace {

// Five base-three digits per byte. Encode -1, 0, 1 as signed pairs,
// first digit high in each 16-bit lane. Rows need not start on a byte.
constexpr auto trits = [] {
  std::array<uint16_t, 243> table{};
  for (unsigned i = 0; i < table.size(); ++i) {
    unsigned rest = i;
    for (unsigned j = 0; j < 5; ++j) {
      constexpr unsigned pairs[] = {3, 0, 1};
      table[i] = (table[i] << 2) | pairs[rest % 3];
      rest /= 3;
    }
  }
  return table;
}();

void unpack(const SourceTensor &source, uint32_t *out, size_t words) {
  std::array<uint8_t, 65536> chunk;
  uint64_t stream = 0;
  unsigned bits = 0;
  size_t written = 0;
  for (size_t offset = 0; offset < source.bytes;) {
    const size_t count = std::min<size_t>(chunk.size(), source.bytes - offset);
    source.read(offset, {chunk.data(), count});
    for (size_t j = 0; j < count; ++j) {
      if (chunk[j] >= trits.size()) throw WeightStoreError("invalid base-three weight byte");
      stream = (stream << 10) | trits[chunk[j]];
      bits += 10;
      if (bits >= 32) {
        bits -= 32;
        const uint32_t word = stream >> bits;
        out[written++] = (word >> 16) | (word << 16);
      }
    }
    offset += count;
  }
  const uint64_t mask = (1u << bits) - 1u;
  if (written != words || (stream & mask) != mask) throw WeightStoreError("invalid base-three padding");
}
} // namespace

void writeScaled(uint8_t *image, const ScaledSection &part) {
  auto *parameters = image + part.parameters;
  part.channels->read(0, {parameters, part.channels->bytes});
  if (!part.gains) {
    part.codes->read(0, {image + part.words, part.codes->bytes});
    part.scales->read(0, {image + part.groups, part.scales->bytes});
    return;
  }
  unpack(*part.codes, reinterpret_cast<uint32_t *>(image + part.words), part.descriptor.plane0Bytes / 4);
  parameters += part.channels->bytes;
  part.factors->read(0, {parameters, part.factors->bytes});
  part.gains->read(0, {parameters + part.factors->bytes, part.gains->bytes});
  // Expand the logarithmic scales in place, from the end to avoid overwriting unread bytes.
  auto *bytes = image + part.groups;
  part.scales->read(0, {bytes, part.scales->bytes});
  static const auto scales = [] {
    std::array<_Float16, 256> table{};
    for (int i = 0; i < 256; ++i) table[i] = std::exp2((i - 128) / 24.0f);
    return table;
  }();
  for (size_t i = part.scales->bytes; i--;) reinterpret_cast<_Float16 *>(bytes)[i] = scales[bytes[i]];
}

} // namespace splash::model

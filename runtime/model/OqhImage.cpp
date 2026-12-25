#include "model/OqhImage.hpp"

#include "metal/kernels/common/trellis.h"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <span>

namespace splash::model {
namespace {

// oQh stripes a tile's words across up to 32 neighbours, never past a 16-row boundary. Reordering a stripe at a time in
// the image itself needs no second copy of a projection.
template <uint32_t Code>
void orderTiles(uint32_t *data, uint32_t columns, uint64_t tileRows) {
  constexpr uint32_t width = 32;
  // Adjacent tiles share each word index in groups of four, and stripes always end on a group.
  constexpr uint32_t stride = TRELLIS_TILE_STRIDE;
  std::array<uint32_t, width * Code> stripe;
  for (uint64_t row = 0; row < tileRows; ++row) {
    for (uint32_t col = 0; col < columns / 16; col += width) {
      const uint32_t count = std::min(width, columns / 16 - col);
      std::memcpy(stripe.data(), data, count * Code * sizeof(uint32_t));
      for (uint32_t tile = 0; tile < count; tile += stride)
        for (uint32_t j = 0; j < stride; ++j)
          trellis_unpack_tile(data + tile * Code + j, stripe.data() + 4 * (tile + j), Code, 4 * count, stride);
      data += count * Code;
    }
  }
}

void writeWords(uint8_t *to, const OqhProjection &source, uint64_t offset, uint64_t bytes, uint64_t tileRows) {
  source.words->read(offset, {to, bytes});
  const auto write = [&](auto order) { order(reinterpret_cast<uint32_t *>(to), source.columns, tileRows); };
  switch (source.code) {
  case TrellisT2: return write(orderTiles<TrellisT2>);
  case TrellisT2p5: return write(orderTiles<TrellisT2p5>);
  case TrellisT3: return write(orderTiles<TrellisT3>);
  case TrellisT3p5: return write(orderTiles<TrellisT3p5>);
  case TrellisT4: return write(orderTiles<TrellisT4>);
  case TrellisT5: return write(orderTiles<TrellisT5>);
  case TrellisT6: return write(orderTiles<TrellisT6>);
  }
  throw WeightStoreError("unsupported oQh code in weight image");
}

} // namespace

// The checkpoint may hold one set of input signs for all experts; the image repeats it. Scales are read for as many
// experts at a time as one load step holds.
void writeOqhMetadata(uint8_t *image, const OqhSection &part) {
  const OqhProjection &source = *part.source;
  const uint64_t batch = kLoadStepBytes / (uint64_t{source.rows} * sizeof(float));
  if (!batch || source.inputSigns->bytes > kLoadStepBytes || source.outputSigns->bytes > kLoadStepBytes)
    throw WeightStoreError("oQh metadata exceeds one load step: " + part.name);
  const uint64_t in = source.columns / 8, out = part.rows / 8;
  const bool common = source.inputSigns->bytes == in;
  std::vector<uint8_t> input(common ? in : in * source.experts);
  source.inputSigns->read(0, input);
  std::vector<uint8_t> output(uint64_t{source.rows} * source.experts / 8);
  source.outputSigns->read(0, output);
  std::vector<float> scales(std::min<uint64_t>(batch, source.experts) * source.rows);
  for (uint32_t expert = 0; expert < source.experts; ++expert) {
    const uint64_t first = uint64_t{expert} * source.rows + part.first;
    uint8_t *signs = image + part.signs + expert * (in + out);
    std::memcpy(signs, input.data() + (common ? 0 : expert * in), in);
    std::memcpy(signs + in, output.data() + first / 8, out);
    if (expert % batch == 0) {
      const uint64_t values = std::min<uint64_t>(batch, source.experts - expert) * source.rows;
      source.rowScales->read((first - part.first) * sizeof(float),
                             {reinterpret_cast<uint8_t *>(scales.data()), values * sizeof(float)});
    }
    const float *rows = scales.data() + expert % batch * source.rows + part.first;
    for (float scale : std::span(rows, part.rows))
      if (!std::isfinite(scale) || scale == 0) throw WeightStoreError("invalid oQh row scale: " + part.name);
    std::memcpy(image + part.scales + uint64_t{expert} * part.rows * sizeof(float), rows, part.rows * sizeof(float));
  }
}

void addOqhTasks(uint8_t *image, const OqhSection &part, std::vector<std::function<void()>> &tasks) {
  const OqhProjection &source = *part.source;
  const uint64_t rowBytes = uint64_t{source.columns / 16} * source.code * sizeof(uint32_t);
  const uint64_t batch = kLoadStepBytes / rowBytes;
  if (!batch) throw WeightStoreError("oQh tile row exceeds one load step: " + part.name);
  // The experts of a split gate/up lie apart and need separate reads; otherwise the tensor is one range.
  const uint32_t ranges = source.rows == part.rows ? 1 : source.experts;
  const uint64_t tileRows = uint64_t{part.rows / 16} * (source.experts / ranges);
  for (uint32_t range = 0; range < ranges; ++range) {
    const uint64_t start = (uint64_t{range} * source.rows + part.first) / 16;
    for (uint64_t row = 0; row < tileRows; row += batch) {
      const uint64_t count = std::min(batch, tileRows - row);
      uint8_t *to = image + part.words + (range * tileRows + row) * rowBytes;
      tasks.emplace_back([to, &source, start, row, rowBytes, count] {
        writeWords(to, source, (start + row) * rowBytes, count * rowBytes, count);
      });
    }
  }
  tasks.emplace_back([image, &part] { writeOqhMetadata(image, part); });
}

} // namespace splash::model

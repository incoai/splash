#include "diffusion/Tiling.hpp"

#include <cstddef>
#include <utility>

namespace splash::diffusion {

std::vector<uint32_t> tileStarts(uint32_t tokens) {
  std::vector<uint32_t> starts{0};
  if (tokens <= kTile) return starts;
  constexpr uint32_t stride = kTile - kTileOverlap;
  const uint32_t overlaps = (tokens - kTile + stride - 1) / stride, spare = kTile + overlaps * stride - tokens;
  for (uint32_t i = 0; i < overlaps; ++i)
    starts.push_back(starts.back() + stride - spare / overlaps - (i < spare % overlaps));
  return starts;
}

Axis::Axis(uint32_t size, std::vector<uint32_t> tiles)
    : size(size), starts(std::move(tiles)), shares(starts.size() * size, 1.0f) {
  for (size_t tile = 1; tile < starts.size(); ++tile)
    for (uint32_t place = starts[tile], end = starts[tile - 1] + size; place < end; ++place) {
      const float share = static_cast<float>(place - starts[tile]) / static_cast<float>(end - starts[tile]);
      shares[tile * size + place - starts[tile]] = share;
      for (size_t before = 0; before < tile; ++before)
        if (place < starts[before] + size) shares[before * size + place - starts[before]] *= 1.0f - share;
    }
}

} // namespace splash::diffusion

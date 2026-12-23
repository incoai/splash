#pragma once

#include <cstdint>
#include <vector>

namespace splash::diffusion {

// MiniMax's released autoencoders see a frame in tiles of kTile x kTile tokens,
// a token being one place of a latent, and neighbouring tiles overlap by
// kTileOverlap tokens or more.
inline constexpr uint32_t kTile = 16, kTileOverlap = 4;

// The first token of each tile over `tokens` tokens: as few tiles as cover
// them, or one of all that a tile holds. What they cover more than that goes
// to their overlaps, a token each in turn.
[[nodiscard]] std::vector<uint32_t> tileStarts(uint32_t tokens);

// Tiles of one size that cover an axis, and the share each has in each place
// it covers: where tiles overlap, each fades in linearly over those before it.
struct Axis final {
  Axis(uint32_t size, std::vector<uint32_t> starts);
  [[nodiscard]] uint32_t tiles() const noexcept { return static_cast<uint32_t>(starts.size()); }

  uint32_t size;
  std::vector<uint32_t> starts;
  std::vector<float> shares;  // [tile][size]; those of one place sum to 1
};

} // namespace splash::diffusion

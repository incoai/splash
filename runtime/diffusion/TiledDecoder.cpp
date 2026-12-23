#include "diffusion/TiledDecoder.hpp"

#include "ParallelFor.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/Tiling.hpp"
#include "metal/CommandGraph.hpp"

#include <algorithm>
#include <array>
#include <future>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;

constexpr uint32_t kPatchValues = 3 * kPatch * kPatch;  // of a token in one frame
constexpr ClipGeometry kVideo{.latents = 7, .stride = kStrideLatents, .patchFrames = kHeldFrames};
constexpr ClipGeometry kPicture{.latents = 1, .stride = 1, .patchFrames = 1};
// Of a video of one latent frame, which decodes badly alone and as a longer clip.
constexpr ClipGeometry kStill{.latents = 5, .stride = kStrideLatents, .patchFrames = kHeldFrames};
// The rows of the tiles that decode at once, if one tile has no more: five of a
// video's 1797, which alone end 5 rows into one of a projection's tiles and
// together take the GPU 3% less time (16-core M5 Pro).
constexpr uint32_t kBatchRows = 9000;

ClipGeometry clipGeometry(uint32_t patchFrames) {
  for (const ClipGeometry &clip : {kVideo, kPicture})
    if (clip.patchFrames == patchFrames) return clip;
  throw std::runtime_error("the pixel decoder's patches hold " + std::to_string(patchFrames) +
                           " frames, neither a video's nor a picture's");
}

// The clips over `latentFrames`, in frames. The last may reach past them.
Axis clipAxis(const ClipGeometry &clip, uint32_t latentFrames) {
  std::vector<uint32_t> starts{0};
  for (uint32_t end = clip.latents; end < latentFrames; end += clip.stride)
    starts.push_back(starts.back() + clip.frames(clip.stride));
  return {clip.frames(clip.latents), std::move(starts)};
}

// The tiles over `tokens` tokens, in pixels.
Axis pixelAxis(uint32_t tokens) {
  std::vector<uint32_t> starts = tileStarts(tokens);
  for (uint32_t &start : starts) start *= kPatch;
  return {std::min(tokens, kTile) * kPatch, std::move(starts)};
}

// How a video is cut into what decodes on its own: clips, one after another,
// and each into tiles of its frames, row by row.
struct VideoTiling final {
  Axis clips, rows, columns;
  // The tokens down and across a tile, and those of one latent frame.
  uint32_t tokensDown = rows.size / kPatch, tokensAcross = columns.size / kPatch,
           frameTokens = tokensDown * tokensAcross;

  struct Tile final {
    uint32_t clip, row, column;
  };
  [[nodiscard]] uint32_t clipTiles() const noexcept { return rows.tiles() * columns.tiles(); }
  [[nodiscard]] uint32_t tiles() const noexcept { return clips.tiles() * clipTiles(); }
  [[nodiscard]] Tile tile(uint32_t index) const noexcept {
    return {index / clipTiles(), index % clipTiles() / columns.tiles(), index % columns.tiles()};
  }
};

// The frames that tiles still add to, a clip's worth: sums of the tiles'
// shares, fp32 [frame][color][row][column], frame f in place f % clips.size.
class Canvas final {
public:
  Canvas(const VideoTiling &tiling, const ClipGeometry &clip, uint32_t height, uint32_t width)
      : tiling_(tiling), clip_(clip), height_(height), width_(width),
        sums_(uint64_t{tiling.clips.size} * 3 * height * width), rgb_(uint64_t{3} * height * width) {}

  // Adds the pixels of a tile's tokens, [token][color][patchFrames][kPatch][kPatch].
  void add(const VideoTiling::Tile &tile, const float *pixels) {
    const auto &[clips, rows, columns, tokensDown, tokensAcross, frameTokens] = tiling_;
    const uint32_t tokenValues = clip_.patchFrames * kPatchValues;
    const float *columnShares = &columns.shares[uint64_t{tile.column} * columns.size];
    for (uint32_t latent = 0, frame = 0; latent < clip_.latents; ++latent)
      for (const uint32_t end = clip_.frames(latent + 1); frame < end; ++frame) {
        // A latent frame that holds fewer frames than it decodes to holds the last ones.
        const uint32_t patchFrame = clip_.patchFrames - (end - frame);
        for (uint32_t color = 0; color < 3; ++color)
          for (uint32_t row = 0; row < rows.size; ++row) {
            const float share = clips.shares[uint64_t{tile.clip} * clips.size + frame] *
                                rows.shares[uint64_t{tile.row} * rows.size + row];
            const uint32_t line = (color * clip_.patchFrames + patchFrame) * kPatch + row % kPatch;
            const float *from =
                pixels + uint64_t{latent * frameTokens + row / kPatch * tokensAcross} * tokenValues + line * kPatch;
            float *to = plane(clips.starts[tile.clip] + frame, color) + uint64_t{rows.starts[tile.row] + row} * width_ +
                        columns.starts[tile.column];
            for (uint32_t token = 0; token < tokensAcross; ++token, from += tokenValues)
              for (uint32_t i = 0; i < kPatch; ++i)
                to[token * kPatch + i] += share * columnShares[token * kPatch + i] * from[i];
          }
      }
  }

  // Passes on frames [first, end), which are final, and clears their places.
  void take(uint32_t first, uint32_t end, const PixelDecoder::Take &take) {
    const uint64_t pixels = uint64_t{height_} * width_;
    for (uint32_t frame = first; frame < end; ++frame) {
      for (uint32_t color = 0; color < 3; ++color) {
        float *from = plane(frame, color);
        for (uint64_t pixel = 0; pixel < pixels; ++pixel) rgb_[3 * pixel + color] = from[pixel];
        std::fill_n(from, pixels, 0.0f);
      }
      take(rgb_);
    }
  }

private:
  [[nodiscard]] float *plane(uint32_t frame, uint32_t color) {
    return &sums_[(uint64_t{frame % tiling_.clips.size} * 3 + color) * height_ * width_];
  }

  const VideoTiling &tiling_;
  const ClipGeometry &clip_;
  uint32_t height_, width_;  // of a frame, in pixels
  std::vector<float> sums_;
  std::vector<float> rgb_;
};

// The positions of the rows of `tiles` tiles, `tileRows` each: a tile's tokens
// lie by their centers, from one edge of it to the other on each axis.
std::vector<Position> positions(const ClipGeometry &clip, const VideoTiling &tiling, uint32_t tileRows,
                                uint32_t tiles) {
  const auto center = [](uint32_t i, uint32_t count) { return (2.0 * i + 1.0) / count - 1.0; };
  std::vector<Position> result;
  for (uint32_t tile = 0; tile < tiles; ++tile) {
    for (uint32_t t = 0; t < clip.latents; ++t)
      for (uint32_t y = 0; y < tiling.tokensDown; ++y)
        for (uint32_t x = 0; x < tiling.tokensAcross; ++x)
          result.push_back({center(t, clip.latents), center(y, tiling.tokensDown), center(x, tiling.tokensAcross)});
    result.resize(uint64_t{tile + 1} * tileRows);
  }
  return result;
}

} // namespace

TiledDecoder::TiledDecoder(metal::MetalBackend &backend, PixelTransformer transformer)
    : backend_(&backend), transformer_(std::move(transformer)), clip_(clipGeometry(transformer_.patchFrames())) {}

void TiledDecoder::decode(const LatentView &latent, const Progress &progress, const Take &take) {
  latent.require(kLatentChannels);
  const ClipGeometry clip = latent.frames == 1 && clip_.patchFrames == kStill.patchFrames ? kStill : clip_;
  const uint32_t hidden = transformer_.shape().hidden;
  const VideoTiling tiling{clipAxis(clip, latent.frames), pixelAxis(latent.height), pixelAxis(latent.width)};
  // A tile's rows: its tokens, and the globals.
  const uint32_t tokens = clip.latents * tiling.frameTokens, tileRows = tokens + transformer_.globals();
  const uint32_t batchTiles = std::clamp(kBatchRows / tileRows, 1u, tiling.tiles()),
                 batches = (tiling.tiles() + batchTiles - 1) / batchTiles;

  BlockStack blocks = transformer_.blocks();
  blocks.readAhead();
  const Block block(*backend_, transformer_.shape(), batchTiles * tileRows);
  std::vector<AttendingRows> attending;
  for (uint32_t tile = 0; tile < batchTiles; ++tile) {
    const RowRun rows{tile * tileRows, tileRows};
    attending.push_back({{rows}, {rows}});
  }
  BlockRows rows = transformer_.rowsAt(positions(clip, tiling, tileRows, batchTiles));
  // The rows of the even batches and of the odd ones.
  std::array<MetalBuffer, 2> residuals;
  for (MetalBuffer &residual : residuals)
    residual = backend_->allocateBuffer(uint64_t{rows.rows} * hidden * sizeof(float), metal::BufferStorage::Shared,
                                        "pixel rows");

  // A batch's tiles, none past the last batch, and the rows of its tile `i`.
  const auto tilesOf = [&](uint32_t batch) {
    return batch < batches ? std::min(batchTiles, tiling.tiles() - batch * batchTiles) : 0;
  };
  const auto rowsOf = [&](uint32_t batch, uint32_t i) {
    return static_cast<float *>(residuals[batch % 2].contents()) + uint64_t{i} * tileRows * hidden;
  };

  // Writes a batch's rows.
  std::vector<float> places(uint64_t{tokens} * kLatentChannels);
  const auto embed = [&](uint32_t batch) {
    for (uint32_t i = 0; i < tilesOf(batch); ++i) {
      const VideoTiling::Tile tile = tiling.tile(batch * batchTiles + i);
      const uint32_t t0 = tile.clip * clip.stride, y0 = tiling.rows.starts[tile.row] / kPatch,
                     x0 = tiling.columns.starts[tile.column] / kPatch;
      float *place = places.data();
      for (uint32_t t = t0; t < t0 + clip.latents; ++t)
        for (uint32_t y = y0; y < y0 + tiling.tokensDown; ++y)
          for (uint32_t x = x0; x < x0 + tiling.tokensAcross; ++x, place += kLatentChannels)
            latent.read(t, y, x, place);
      transformer_.embed(places, rowsOf(batch, i));
    }
  };

  // Turns a batch's rows to pixels, and passes on the frames they complete.
  Canvas canvas(tiling, clip, latent.height * kPatch, latent.width * kPatch);
  const uint64_t frameTokens = tiling.frameTokens, tokenValues = clip.patchFrames * kPatchValues;
  std::vector<float> pixels(batchTiles * tokens * tokenValues);
  const auto finish = [&](uint32_t batch) {
    parallelFor(uint64_t{tilesOf(batch)} * clip.latents, [&](size_t index, unsigned) {
      transformer_.finish(rowsOf(batch, static_cast<uint32_t>(index) / clip.latents) +
                              index % clip.latents * frameTokens * hidden,
                          tiling.frameTokens, &pixels[index * frameTokens * tokenValues]);
    });
    for (uint32_t i = 0; i < tilesOf(batch); ++i) {
      const uint32_t index = batch * batchTiles + i, number = tiling.tile(index).clip;
      canvas.add(tiling.tile(index), &pixels[i * tokens * tokenValues]);
      if ((index + 1) % tiling.clipTiles()) continue;
      const bool last = number + 1 == tiling.clips.tiles();
      canvas.take(tiling.clips.starts[number], last ? clip.frames(latent.frames) : tiling.clips.starts[number + 1],
                  take);
    }
  };

  // While the GPU runs a batch, the CPU finishes the one before and writes the
  // rows of the one after in their place.
  embed(0);
  embed(1);
  uint32_t done = 0;
  std::future<void> beside;
  for (uint32_t batch = 0; batch < batches; ++batch) {
    rows.rows = tilesOf(batch) * tileRows;
    rows.residual = residuals[batch % 2];
    rows.plan = AttentionPlan(*backend_, std::span(attending).first(tilesOf(batch)));
    blocks.run(
        [&](metal::CommandGraph &graph, uint32_t index, const BlockWeights &weights) {
          block.add(graph, weights, transformer_.layerScales(index), rows);
        },
        [&](uint32_t, double) { progress(Stage::Decode, ++done, batches * blocks.blocks()); }, batch + 1 < batches);
    if (beside.valid()) beside.get();
    beside = std::async(std::launch::async, [&, batch] {
      finish(batch);
      embed(batch + 2);
    });
  }
  beside.get();
}

} // namespace splash::diffusion

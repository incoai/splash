#include "diffusion/TiledEncoder.hpp"

#include "ParallelFor.hpp"
#include "diffusion/Latent.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/Noise.hpp"
#include "diffusion/Tiling.hpp"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

using model::SafetensorsCheckpoint;

// A video goes through the encoder in clips of a stride's frames, the last one of
// those that are left.
constexpr uint32_t kClipFrames = kStrideFrames;
// The most images of tiles that go side by side, unless one tile has more: a
// picture of 12 tiles took 2% longer by twos, and 13% all at once, for which
// there is more memory to allocate (16-core M5 Pro).
constexpr uint32_t kBatchImages = 4;
// The strides over time of the first levels' downsampling, each of which
// halves the image.
constexpr std::array<uint32_t, 4> kTimeStrides{1, 2, 2, 1};
static_assert(kPatch == 1u << kTimeStrides.size());
// A latent's distribution: the means of its channels, then the logarithms of
// their variances.
constexpr uint32_t kMoments = 2 * kLatentChannels;

// `outputs`: 0 for as many as it has.
Convolution loadConvolution(metal::MetalBackend &backend, const SafetensorsCheckpoint &checkpoint,
                            const std::string &name, uint32_t inputs, uint32_t outputs, uint32_t taps, Norm norm) {
  const StoredTensor weight = loadTensor(checkpoint, name + ".weight", {outputs, inputs, taps, taps, taps});
  return makeConvolution(backend, weight, loadTensor(checkpoint, name + ".bias", {weight.shape[0]}), std::move(norm),
                         Edge::Mirrored);
}

// The last convolution and the map of its outputs to moments, as one.
Convolution loadOutput(metal::MetalBackend &backend, const SafetensorsCheckpoint &checkpoint, uint32_t inputs) {
  StoredTensor weight = loadTensor(checkpoint, "encoder.conv_out.weight", {kMoments, inputs, 3, 3, 3}),
               bias = loadTensor(checkpoint, "encoder.conv_out.bias", {kMoments});
  mapOutputs(loadMap(checkpoint, "quant_conv", kMoments, kMoments), weight, bias);
  return makeConvolution(backend, weight, bias, loadGroupNorm(backend, checkpoint, "encoder.norm_out", inputs),
                         Edge::Mirrored);
}

// The tiles along `length` latent values.
struct Tiles final {
  explicit Tiles(uint32_t length) : size(std::min(length, kTile)), starts(tileStarts(length)) {}

  uint32_t size;
  std::vector<uint32_t> starts;
};

// Writes the image of a tile whose first pixel is at (top, left) of a frame, as
// normalized pixels of `channels` values, those past its colors 0.
void writeImage(const Pixels &pixels, uint32_t frame, uint32_t top, uint32_t left, const ImageSize &size,
                uint32_t channels, float *value) {
  std::vector<float> rgb(uint64_t{3} * size.width);
  for (uint32_t row = 0; row < size.height; ++row) {
    pixels.read(frame, top + row, left, size.width, rgb.data());
    for (uint32_t pixel = 0; pixel < size.width; ++pixel, value += channels)
      for (uint32_t color = 0; color < channels; ++color)
        value[color] =
            color < 3 ? (rgb[3 * pixel + color] / 255.0f - kPixelMeans[color]) / kPixelDeviations[color] : 0.0f;
  }
}

// The last tile that covers a place, and its share there: over its overlap
// with the tile before, it fades in from that one alone, unlike a decoder's
// (Axis), which fades in from all that they blend to.
struct Cover final {
  uint32_t tile;
  float share;
};
Cover cover(const Tiles &tiles, uint32_t place) {
  const auto tile = static_cast<uint32_t>(std::ranges::upper_bound(tiles.starts, place) - tiles.starts.begin()) - 1;
  if (!tile) return {0, 1.0f};
  const uint32_t overlap = tiles.starts[tile - 1] + tiles.size - tiles.starts[tile];
  return {tile, std::min(1.0f, static_cast<float>(place - tiles.starts[tile]) / static_cast<float>(overlap))};
}

// Adds a clip's tiles [tile][frame][row][column][moment], blended, to
// `moments` [frame][row][column][moment]. A tile fades in over the one above
// it, and then over the one to its left.
void addBlended(const std::vector<float> &encoded, const Tiles &rows, const Tiles &columns, uint32_t height,
                uint32_t width, std::vector<float> &moments) {
  const uint64_t tiles = rows.starts.size() * columns.starts.size(), tileFrame = uint64_t{rows.size} * columns.size,
                 frames = encoded.size() / (tiles * tileFrame * kMoments);
  uint64_t place = moments.size();
  moments.resize(place + frames * height * width * kMoments);
  for (uint64_t frame = 0; frame < frames; ++frame)
    for (uint32_t row = 0; row < height; ++row)
      for (uint32_t column = 0; column < width; ++column, place += kMoments) {
        const Cover down = cover(rows, row), right = cover(columns, column);
        const auto add = [&](uint32_t i, uint32_t j, float share) {
          const uint64_t from = ((i * columns.starts.size() + j) * frames + frame) * tileFrame +
                                (row - rows.starts[i]) * columns.size + column - columns.starts[j];
          cblas_saxpy(kMoments, share, &encoded[from * kMoments], 1, &moments[place], 1);
        };
        add(down.tile, right.tile, down.share * right.share);
        if (down.share < 1.0f) add(down.tile - 1, right.tile, (1.0f - down.share) * right.share);
        if (right.share < 1.0f) add(down.tile, right.tile - 1, 1.0f - right.share);
      }
}

// The normalized latent [channel][place] of moments [place][moment]: their means
// or, if it is `drawn`, as the release draws it, from one seed for every picture
// and video.
std::vector<float> latentOf(const std::vector<float> &moments, bool drawn) {
  constexpr uint64_t kSeed = 42;
  const uint64_t places = moments.size() / kMoments;
  std::vector<float> latent(kLatentChannels * places);
  if (drawn) Noise(kSeed).draw(latent);
  for (uint32_t channel = 0; channel < kLatentChannels; ++channel)
    for (uint64_t place = 0; place < places; ++place) {
      const float *mean = &moments[place * kMoments + channel];
      const float deviation = std::exp(0.5f * std::clamp(mean[kLatentChannels], -30.0f, 20.0f));
      float &value = latent[channel * places + place];
      value = (*mean + deviation * value - kLatentMeans[channel]) / kLatentDeviations[channel];
    }
  return latent;
}

} // namespace

TiledEncoder::TiledEncoder(metal::MetalBackend &backend, const SafetensorsCheckpoint &checkpoint, bool draws)
    : backend_(&backend), draws_(draws), input_(loadConvolution(backend, checkpoint, "encoder.conv_in", 3, 0, 3, {})) {
  const auto convolution = [&](const std::string &name, uint32_t inputs, uint32_t outputs, uint32_t taps,
                               const std::string &norm = {}) {
    return loadConvolution(backend, checkpoint, name, inputs, outputs, taps,
                           norm.empty() ? Norm{} : loadGroupNorm(backend, checkpoint, norm, inputs));
  };
  uint32_t width = input_.outputs;
  const auto level = [&] { return "encoder.down." + std::to_string(levels_.size()) + "."; };
  const auto strides = [&] { return levels_.size() < kTimeStrides.size(); };
  for (std::string name = level(); strides() || checkpoint.find(name + "block.0.conv1.weight"); name = level()) {
    Level next;
    const auto block = [&] { return name + "block." + std::to_string(next.blocks.size()) + "."; };
    for (std::string part = block(); checkpoint.find(part + "conv1.weight"); part = block()) {
      const Convolution first = convolution(part + "conv1", width, 0, 3, part + "norm1");
      const uint32_t outputs = first.outputs;
      next.blocks.push_back({first, convolution(part + "conv2", outputs, outputs, 3, part + "norm2"),
                             outputs == width ? Convolution{} : convolution(part + "nin_shortcut", width, outputs, 1)});
      width = outputs;
    }
    if (strides()) {
      next.downsampling = convolution(name + "downsample.conv", width, width, 3);
      next.downsampling.resampling = Resampling::Halved;
      next.downsampling.timeStride = kTimeStrides[levels_.size()];
    }
    levels_.push_back(std::move(next));
  }
  // A smaller encoder may lack the convolutions of some blocks, at which a level ended.
  ptrdiff_t blocks = 0;
  for (const Level &loaded : levels_) blocks += std::ssize(loaded.blocks);
  if (blocks != std::ranges::count_if(checkpoint.names("encoder.down."),
                                      [](const std::string &name) { return name.ends_with(".conv1.weight"); }))
    throw std::runtime_error("the encoder has blocks after one without its convolutions");
  output_ = loadOutput(backend, checkpoint, width);
}

TiledEncoder::Workspace TiledEncoder::workspace(const ImageSize &size) const {
  // No level holds more values than the first, whose images are the largest.
  return {.pixels = {backend_->allocateBuffer(imageBytes(size, input_.inputs), metal::BufferStorage::Shared, "pixels"),
                     {}},
          .x = allocateImages(*backend_, size, input_.outputs),
          .hidden = allocateImages(*backend_, size, input_.outputs),
          .scratch = allocateScratch(*backend_, size, input_.outputs)};
}

std::span<const float> TiledEncoder::run(const Workspace &work, ImageSize size) const {
  metal::CommandGraph graph;
  const auto &[pixels, x, hidden, scratch] = work;
  addConvolution(graph, pixels, size, input_, scratch, {}, x);
  for (const Level &level : levels_) {
    for (const ResidualBlock &block : level.blocks) addResidualBlock(graph, x, size, block, scratch, hidden, x);
    if (!level.downsampling) continue;
    addConvolution(graph, x, size, level.downsampling, scratch, {}, x);
    size = level.downsampling.output(size);
  }
  addConvolution(graph, x, size, output_, scratch, {}, {x.values, {}});
  static_cast<void>(backend_->submitCommandAsync(graph.command()).wait());
  return {static_cast<const float *>(x.values.contents()), size.pixels() * kMoments};
}

uint32_t TiledEncoder::parts(const Pixels &pixels) const {
  const uint32_t clips = (pixels.frames + kClipFrames - 1) / kClipFrames;
  return static_cast<uint32_t>(clips * tileStarts(pixels.height / kPatch).size() *
                               tileStarts(pixels.width / kPatch).size());
}

std::vector<float> TiledEncoder::encode(const Pixels &pixels,
                                        const std::function<void(uint32_t tiles)> &finished) const {
  pixels.require(3, kPatch, true);
  const uint32_t height = pixels.height / kPatch, width = pixels.width / kPatch;
  if (std::min(height, width) < 2) throw std::invalid_argument("a picture to encode has sides of 32 pixels or more");
  const Tiles rows(height), columns(width);
  const auto across = static_cast<uint32_t>(columns.starts.size()),
             tiles = static_cast<uint32_t>(rows.starts.size()) * across;
  // The next tiles that go side by side, of clips of so many frames.
  const auto batch = [&](uint32_t frames, uint32_t tile) {
    return ImageSize{std::min(std::max(kBatchImages / frames, 1u), tiles - tile), frames, rows.size * kPatch,
                     columns.size * kPatch};
  };
  const Workspace work = workspace(batch(std::min(kClipFrames, pixels.frames), 0));  // the first is the largest

  std::vector<float> moments;
  for (uint32_t first = 0; first < pixels.frames; first += kClipFrames) {
    const uint32_t frames = std::min(kClipFrames, pixels.frames - first);
    std::vector<float> encoded;
    for (uint32_t tile = 0; tile < tiles;) {
      const ImageSize size = batch(frames, tile);
      parallelFor(size.images(), [&](size_t image, unsigned) {
        const uint64_t index = tile + image / frames;
        writeImage(pixels, first + static_cast<uint32_t>(image) % frames, rows.starts[index / across] * kPatch,
                   columns.starts[index % across] * kPatch, size, input_.inputs,
                   static_cast<float *>(work.pixels.values.contents()) +
                       image * size.height * size.width * input_.inputs);
      });
      const std::span<const float> values = run(work, size);
      encoded.insert(encoded.end(), values.begin(), values.end());
      tile += size.clips;
      if (finished) finished(size.clips);
    }
    addBlended(encoded, rows, columns, height, width, moments);
  }
  return latentOf(moments, draws_);
}

} // namespace splash::diffusion

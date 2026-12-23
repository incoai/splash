#include "diffusion/Convolution.hpp"

#include "ParallelFor.hpp"
#include "diffusion/Operators.hpp"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;
using ops::requireBytes;

constexpr float kGroupEpsilon = 1e-6f;   // of a group's variance
constexpr float kPixelEpsilon = 1e-24f;  // of the sum of a pixel's squares
constexpr uint32_t kLaneChannels = 4 * 32;  // of a simdgroup's lanes
// The most of its taps' inputs that a dispatch multiplies: the 3 x 1152 of the
// widest images go in two parts, one added to the other. In one they took an
// M6, whose caches do not hold a tile's weights, 6% more of a decoding, and a
// 16-core M5 Pro 3% less.
constexpr uint32_t kPartValues = 3072;

// What makes the points of three taps down (metal/abi/Diffusion.h).
constexpr float kRoot = std::numbers::sqrt2_v<float>;
constexpr float kTapPoints[DIFFUSION_IMAGE_POINTS][3] = {
    {1, 0, 0},
    {-2.0f / 3, -kRoot / 3, -1.0f / 3},
    {-2.0f / 3, kRoot / 3, -1.0f / 3},
    {1.0f / 6, kRoot / 6, 1.0f / 3},
    {1.0f / 6, -kRoot / 6, 1.0f / 3},
    {0, 0, 1},
};

// The inputs of a column of points: whole 32, at which rows start on whole
// cache lines, or four for a picture's colors.
uint32_t pointInputs(uint32_t inputs) noexcept { return inputs < 32 ? tiles(inputs, 4) * 4 : tiles(inputs, 32) * 32; }

// The outputs of a tile (metal/abi/Diffusion.h).
uint32_t tileOutputs(uint32_t outputs) noexcept {
  const bool wide = outputs % DIFFUSION_WIDE_OUTPUTS == 0 &&
                    tiles(outputs, DIFFUSION_TILE_OUTPUTS) * DIFFUSION_TILE_OUTPUTS >= outputs + outputs / 4;
  return wide ? DIFFUSION_WIDE_OUTPUTS : DIFFUSION_TILE_OUTPUTS;
}

// Of images of the size that taps go over: the bands of one, the columns of a
// line of points, and the tiles of rows of a convolution's products.
uint32_t bands(const ImageSize &size) noexcept { return tiles(size.height, DIFFUSION_IMAGE_BAND); }
uint32_t pointColumns(const ImageSize &size) noexcept { return size.width + 2; }
uint32_t rowTiles(uint32_t bands, const ImageSize &size, bool strides) noexcept {
  return tiles(bands * pointColumns(size) / (strides ? 2 : 1), DIFFUSION_CONVOLUTION_ROWS);
}
// The points of so many bands of all images.
uint64_t pointBytes(const ImageSize &size, uint32_t channels, uint32_t bands) noexcept {
  // A convolution's last tile of rows reads past its image.
  const uint64_t lines = uint64_t{size.images()} * DIFFUSION_IMAGE_POINTS * bands;
  return (lines * pointColumns(size) + 2 * DIFFUSION_CONVOLUTION_ROWS) * pointInputs(channels) * sizeof(__fp16);
}
// The bands that points of so many bytes are of, all or in whole tiles of the
// kernel that makes them.
uint32_t heldBands(uint64_t points, const ImageSize &size, uint32_t channels) noexcept {
  const uint64_t none = pointBytes(size, channels, 0), each = pointBytes(size, channels, 1) - none,
                 held = (points - std::min(points, none)) / each;
  return held >= bands(size) ? bands(size)
                             : static_cast<uint32_t>(held) / DIFFUSION_IMAGE_POINT_BANDS * DIFFUSION_IMAGE_POINT_BANDS;
}
// The tiles of an image's sums before its band `end`, which are made `held` bands
// at a time.
uint32_t sumTiles(const ImageSize &size, uint32_t held, bool strides, uint32_t end) noexcept {
  return end / held * rowTiles(held, size, strides) + (end % held ? rowTiles(end % held, size, strides) : 0);
}
uint32_t sumTiles(const ImageSize &size, uint32_t held, bool strides) noexcept {
  return sumTiles(size, held, strides, bands(size));
}

ImageSize resampled(const ImageSize &size, Resampling resampling) noexcept {
  ImageSize result = size;
  if (resampling == Resampling::Halved) result.height /= 2, result.width /= 2;
  if (resampling == Resampling::Doubled) result.height *= 2, result.width *= 2;
  return result;
}

uint64_t sumBytes(const ImageSize &size, uint32_t rows, uint32_t channels) noexcept {
  return uint64_t{size.images()} * rows * (channels / 4) * 2 * sizeof(float);
}
uint64_t statisticsBytes(const ImageSize &size) noexcept {
  return uint64_t{size.images()} * DIFFUSION_IMAGE_GROUPS * 2 * sizeof(float);
}

uint32_t lineOf(const Images &images, const ImageSize &size, uint32_t channels) noexcept {
  return images.line ? images.line : size.width * channels;
}
void requireImages(const Images &images, const ImageSize &size, uint32_t channels, const char *what) {
  const uint64_t lines = uint64_t{size.images()} * size.height;
  requireBytes(images.values,
               ((lines - 1) * lineOf(images, size, channels) + uint64_t{size.width} * channels) *
                   (images.halves ? sizeof(__fp16) : sizeof(float)),
               what);
}

// Images that a convolution makes for another to add to.
Images withoutStatistics(Images images) {
  images.statistics = {};
  return images;
}

// What normalizes images of these sums, in so many tiles an image.
void addSummedStatistics(metal::CommandGraph &graph, const Images &images, const ImageSize &size, uint32_t channels,
                         const MetalBuffer &sums, uint32_t tiles) {
  graph.add("diffusion_image_statistics", {sums, images.statistics},
            DiffusionImageParams{.channels = channels, .height = size.height, .width = size.width, .row_tiles = tiles,
                                 .epsilon = kGroupEpsilon},
            {size.images(), 1, 1});
}

} // namespace

uint64_t imageBytes(const ImageSize &size, uint32_t channels) noexcept {
  return size.pixels() * channels * sizeof(float);
}

uint64_t pointBytes(const ImageSize &size, uint32_t channels) noexcept {
  return pointBytes(size, channels, bands(size));
}

ImageSize Convolution::output(const ImageSize &size) const noexcept {
  ImageSize result = resampled(size, resampling);
  result.frames = tiles(size.frames, timeStride);
  return result;
}

Convolution makeConvolution(metal::MetalBackend &backend, const StoredTensor &weight, const StoredTensor &bias,
                            Norm norm, Edge edge) {
  const auto outputs = static_cast<uint32_t>(weight.shape[0]), inputs = static_cast<uint32_t>(weight.shape[1]),
             taps = static_cast<uint32_t>(weight.shape.back()),
             times = weight.shape.size() > 4 ? static_cast<uint32_t>(weight.shape[2]) : 1;
  const uint32_t tile = tileOutputs(outputs), lineOutputs = tiles(outputs, tile) * tile, filled = pointInputs(inputs);
  const uint64_t count = uint64_t{times} * DIFFUSION_IMAGE_POINTS * lineOutputs * taps * filled;
  const float scale = norm.kind == Norm::Kind::None ? 1.0f / DIFFUSION_IMAGE_SCALE : 1.0f;
  Convolution result{.inputs = tiles(inputs, 4) * 4,
                     .outputs = outputs,
                     .taps = taps,
                     .norm = std::move(norm),
                     .edge = edge,
                     .values = backend.allocateBuffer(count * sizeof(__fp16), metal::BufferStorage::Shared,
                                                      "convolution weights"),
                     .bias = uploadFloats(backend, bias.values, "convolution bias")};
  auto *values = static_cast<__fp16 *>(result.values.contents());
  std::fill_n(values, count, __fp16(0));
  parallelFor(outputs, [&](size_t output, unsigned) {
    const uint32_t each = times * taps * taps;
    std::vector<float> stored(uint64_t{each} * inputs), sum(inputs);  // [time][line][tap across][input]
    for (uint32_t input = 0; input < inputs; ++input)
      for (uint32_t tap = 0; tap < each; ++tap)
        stored[uint64_t{tap} * inputs + input] = weight.values[(output * inputs + input) * each + tap];
    for (uint32_t back = 0; back < times; ++back)
      for (uint32_t point = 0; point < DIFFUSION_IMAGE_POINTS; ++point)
        for (uint32_t tap = 0; tap < taps; ++tap) {
          std::ranges::fill(sum, 0.0f);
          for (uint32_t line = 0; line < taps; ++line) {
            // A single tap is the middle one of three.
            const float factor = scale * kTapPoints[point][taps == 1 ? 1 : line];
            const float *row = &stored[uint64_t{((times - 1 - back) * taps + line) * taps + tap} * inputs];
            for (uint32_t input = 0; input < inputs; ++input) sum[input] += factor * row[input];
          }
          const uint64_t row = (uint64_t{back} * DIFFUSION_IMAGE_POINTS + point) * lineOutputs + output;
          std::ranges::copy(sum, values + (row * taps + tap) * filled);
        }
  });
  return result;
}

void mapOutputs(const AffineMap &map, StoredTensor &weight, StoredTensor &bias) {
  AffineMap mapped = map.after({std::move(weight.values), std::move(bias.values)});
  weight.values = std::move(mapped.weights);
  bias.values = std::move(mapped.bias);
  weight.shape[0] = bias.shape[0] = map.outputs();
}

Norm loadGroupNorm(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
                   const std::string &name, uint32_t channels) {
  const auto load = [&](const char *tensor) {
    return uploadFloats(backend, loadTensor(checkpoint, name + tensor, {channels}).values, "image norm");
  };
  return {Norm::Kind::Groups, load(".weight"), load(".bias")};
}

Norm loadPixelNorm(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
                   const std::string &name, uint32_t channels) {
  std::vector<float> scale = loadTensor(checkpoint, name + ".gamma", {channels, 1, 1, 1}).values;
  for (float &value : scale) value *= std::sqrt(static_cast<float>(channels));
  return {Norm::Kind::Pixels, uploadFloats(backend, scale, "image norm"), {}};
}

MetalBuffer allocateStatistics(metal::MetalBackend &backend, const ImageSize &size) {
  return backend.allocateBuffer(statisticsBytes(size), metal::BufferStorage::Private, "image statistics");
}

Images allocateImages(metal::MetalBackend &backend, const ImageSize &size, uint32_t channels) {
  return {backend.allocateBuffer(imageBytes(size, channels), metal::BufferStorage::Shared, "images"),
          allocateStatistics(backend, size)};
}

ConvolutionScratch allocateScratch(metal::MetalBackend &backend, const ImageSize &size, uint32_t channels,
                                   uint64_t mostPointBytes) {
  const uint64_t points = std::min(pointBytes(size, channels),
                                   std::max(mostPointBytes, pointBytes(size, channels, DIFFUSION_IMAGE_POINT_BANDS)));
  return {backend.allocateBuffer(points, metal::BufferStorage::Private, "image points"),
          backend.allocateBuffer(sumBytes(size, sumTiles(size, heldBands(points, size, channels), false), channels),
                                 metal::BufferStorage::Private, "image sums")};
}

namespace {

// What the dispatches of a convolution over a range of its input's bands, which
// the points buffer holds at once, have in common.
struct RangedConvolution final {
  const Images &images;
  const ImageSize &size;
  const Convolution &convolution;
  const Images &output;
  const MetalBuffer points, addend{}, sums{};

  const uint32_t inputs = pointInputs(convolution.inputs), outputs = convolution.outputs,
                 resampling = static_cast<uint32_t>(convolution.resampling);
  // The images' size as the taps go over them.
  const ImageSize result = convolution.output(size),
                  taken = convolution.resampling == Resampling::Doubled ? result : size;
  const bool strides = convolution.resampling == Resampling::Halved, summed = static_cast<bool>(output.statistics);
  const uint32_t held = heldBands(points.sizeBytes(), taken, inputs);

  void check() const {
    requireImages(images, size, convolution.inputs, "images");
    requireImages(output, result, outputs, "convolution output");
    if (!held) throw std::invalid_argument("a convolution takes the points of more lines than there is memory for");
    if (convolution.norm.kind == Norm::Kind::Groups)
      requireBytes(images.statistics, statisticsBytes(size), "image statistics");
    if (!summed) return;
    if (outputs % (4 * DIFFUSION_IMAGE_GROUPS))
      throw std::invalid_argument("a normalized image has channels in whole 128");
    requireBytes(sums, sumBytes(result, sumTiles(taken, held, strides), outputs), "image sums");
    requireBytes(output.statistics, statisticsBytes(result), "image statistics");
  }

  // The points of the bands from `first` on.
  void addPoints(metal::CommandGraph &graph, uint32_t first) const {
    const Norm &norm = convolution.norm;
    const bool byPixel = norm.kind == Norm::Kind::Pixels;
    // What a kernel does not use binds the images or the points.
    const auto orImages = [&](const MetalBuffer &buffer) { return buffer ? buffer : images.values; };
    const uint32_t channelTiles = tiles(inputs, kLaneChannels), columns = byPixel ? 1 : DIFFUSION_IMAGE_POINT_COLUMNS,
                   count = std::min(held, bands(taken) - first);
    graph.add(byPixel ? "diffusion_image_points_by_pixel" : "diffusion_image_points",
              {images.values, orImages(images.statistics), orImages(norm.scale), orImages(norm.shift), points},
              DiffusionImageParams{.channels = convolution.inputs, .height = size.height, .width = size.width,
                                   .inputs = inputs, .epsilon = kPixelEpsilon,
                                   .line = lineOf(images, size, convolution.inputs), .first_band = first,
                                   .bands = count},
              {byPixel ? 1 : channelTiles,
               tiles(pointColumns(taken), columns) * tiles(count, DIFFUSION_IMAGE_POINT_BANDS), size.images()},
              {(byPixel ? channelTiles : columns) * 32, 1, 1});
    graph.specialize({{DIFFUSION_IMAGE_CONSTANT_GROUPS, norm.kind == Norm::Kind::Groups},
                      {DIFFUSION_IMAGE_CONSTANT_RESAMPLING, resampling},
                      {DIFFUSION_IMAGE_CONSTANT_ZERO_EDGE, convolution.edge == Edge::Zero},
                      {DIFFUSION_IMAGE_CONSTANT_HALVES, images.halves}});
  }

  // The lines of the output that these make, and their sums.
  void addLines(metal::CommandGraph &graph, uint32_t first) const {
    const uint32_t count = std::min(held, bands(taken) - first), rows = rowTiles(count, taken, strides);
    const uint32_t tile = tileOutputs(outputs), values = convolution.taps * inputs,
                   part = tiles(values, summed ? 1 : tiles(values, kPartValues));
    for (uint32_t firstValue = 0; firstValue < values; firstValue += part) {
      const bool inPlace = firstValue || (addend && addend.sameView(output.values));
      const uint32_t adds = inPlace ? DIFFUSION_IMAGE_ADDS_OUTPUT : addend ? DIFFUSION_IMAGE_ADDS_ADDEND : 0;
      graph.add("diffusion_convolution_" + (summed ? "summed" : std::to_string(tile)),
                {points, convolution.values, convolution.bias, adds == DIFFUSION_IMAGE_ADDS_ADDEND ? addend : points,
                 output.values, summed ? sums : points},
                DiffusionConvolutionParams{.inputs = inputs,
                                           .first_value = firstValue,
                                           .values = part,
                                           .outputs = outputs,
                                           .taps = convolution.taps,
                                           .input_frames = size.frames,
                                           .frames = result.frames,
                                           .height = result.height,
                                           .width = result.width,
                                           .bands = count,
                                           .line = pointColumns(taken),
                                           .time_stride = convolution.timeStride,
                                           .row_tiles = rows,
                                           .images = result.images(),
                                           .output_line = lineOf(output, result, outputs),
                                           .first_line = first * DIFFUSION_IMAGE_BAND / (strides ? 2 : 1),
                                           .first_sum = sumTiles(taken, held, strides, first),
                                           .sum_tiles = sumTiles(taken, held, strides)},
                {uint64_t{rows} * result.images() * tiles(outputs, tile), 1, 1},
                {(tile == DIFFUSION_WIDE_OUTPUTS ? DIFFUSION_WIDE_SIMDGROUPS : DIFFUSION_TILE_SIMDGROUPS) * 32, 1, 1});
      graph.specialize({{DIFFUSION_IMAGE_CONSTANT_ADDS, adds},
                        {DIFFUSION_IMAGE_CONSTANT_RESAMPLING, resampling},
                        {DIFFUSION_IMAGE_CONSTANT_HALVES, output.halves}});
    }
  }

  void addStatistics(metal::CommandGraph &graph) const {
    if (summed) addSummedStatistics(graph, output, result, outputs, sums, sumTiles(taken, held, strides));
  }
};

} // namespace

void addConvolution(metal::CommandGraph &graph, const Images &images, const ImageSize &size,
                    const Convolution &convolution, const ConvolutionScratch &scratch, const MetalBuffer &addend,
                    const Images &output) {
  const RangedConvolution ranged{images, size, convolution, output, scratch.points, addend, scratch.sums};
  ranged.check();
  for (uint32_t first = 0; first < bands(ranged.taken); first += ranged.held) {
    ranged.addPoints(graph, first);
    ranged.addLines(graph, first);
  }
  ranged.addStatistics(graph);
}

void addStatistics(metal::CommandGraph &graph, const Images &image, const ImageSize &size, uint32_t channels,
                   const ConvolutionScratch &scratch) {
  const uint32_t sums = tiles(static_cast<uint32_t>(size.pixels()), DIFFUSION_IMAGE_SUM_PLACES);
  if (size.images() != 1 || image.line || image.halves || channels % (4 * DIFFUSION_IMAGE_GROUPS))
    throw std::invalid_argument("the statistics are of one fp32 image, of channels in whole 128");
  requireImages(image, size, channels, "image");
  requireBytes(scratch.sums, sumBytes(size, sums, channels), "image sums");
  graph.add("diffusion_image_sums", {image.values, scratch.sums},
            DiffusionImageParams{.channels = channels, .height = size.height, .width = size.width, .row_tiles = sums},
            {channels / kLaneChannels, sums, 1}, {DIFFUSION_TILE_SIMDGROUPS * 32, 1, 1});
  addSummedStatistics(graph, image, size, channels, scratch.sums, sums);
}

void addShortcut(metal::CommandGraph &graph, const MetalBuffer &images, const ImageShortcut &shortcut,
                 const ImageSize &size, const MetalBuffer &output) {
  const ImageSize result = resampled(size, shortcut.resampling);
  requireBytes(images, imageBytes(size, shortcut.channels), "shortcut");
  requireBytes(output, imageBytes(result, shortcut.outputs), "shortcut output");
  graph.add("diffusion_image_shortcut", {images, output},
            DiffusionShortcutParams{shortcut.channels, shortcut.outputs, result.width, shortcut.phase},
            {tiles(shortcut.outputs, kLaneChannels), tiles(result.width, DIFFUSION_IMAGE_POINT_COLUMNS), result.height},
            {DIFFUSION_IMAGE_POINT_COLUMNS * 32, 1, 1});
  graph.specialize({{DIFFUSION_IMAGE_CONSTANT_ADDS,
                     shortcut.resampling == Resampling::None ? DIFFUSION_IMAGE_ADDS_OUTPUT : 0},
                    {DIFFUSION_IMAGE_CONSTANT_RESAMPLING, static_cast<uint32_t>(shortcut.resampling)}});
}

void addResidualBlock(metal::CommandGraph &graph, const Images &images, const ImageSize &size,
                      const ResidualBlock &block, const ConvolutionScratch &scratch, const Images &hidden,
                      const Images &output) {
  addConvolution(graph, images, size, block.first, scratch, {}, hidden);
  if (block.shortcut) addConvolution(graph, images, size, block.shortcut, scratch, {}, withoutStatistics(output));
  addConvolution(graph, hidden, size, block.second, scratch, block.shortcut ? output.values : images.values, output);
}

void addResidualBlockOver(metal::CommandGraph &graph, const Images &images, const ImageSize &size,
                          const ResidualBlock &block, const ConvolutionScratch &scratch,
                          const MetalBuffer &shortcutPoints, const Images &hidden, const Images &output) {
  const Images passed = withoutStatistics(output);
  const RangedConvolution first{images, size, block.first, hidden, scratch.points, {}, scratch.sums},
      shortcut{images, size, block.shortcut, passed, shortcutPoints};
  first.check();
  shortcut.check();
  if (first.held != shortcut.held) throw std::invalid_argument("a block's convolutions go by the same lines");
  for (uint32_t band = 0; band < bands(size); band += first.held) {
    first.addPoints(graph, band);
    shortcut.addPoints(graph, band);
    first.addLines(graph, band);
    shortcut.addLines(graph, band);
  }
  first.addStatistics(graph);
  addConvolution(graph, hidden, size, block.second, scratch, output.values, output);
}

} // namespace splash::diffusion

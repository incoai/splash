#include "diffusion/RgbaCodec.hpp"

#include "ParallelFor.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/StoredWeights.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/Diffusion.h"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;
using model::SafetensorsCheckpoint;

constexpr uint32_t kLevels = 5, kDecoderBlocks = 3, kEncoderBlocks = 2;
constexpr uint32_t kColors = 4;
constexpr uint32_t kPlacePixels = 1u << (kLevels - 1);  // the pixels of a place, down and across
// The decoder's first levels, whose images are at most an eighth of the
// picture's height and width, run whole.
constexpr uint32_t kWholeLevels = 2, kBandLevels = kLevels - kWholeLevels, kBandPatch = 1u << kBandLevels;
// The lines beyond a band, of the images that each level doubles, that its
// convolutions and those after it get wrong: one more a convolution, of twice
// the lines.
constexpr std::array<uint32_t, kLevels> kDecoderMargins = [] {
  std::array<uint32_t, kLevels> margins{};
  uint32_t wrong = 1;  // by the convolution to colors
  for (uint32_t level = kLevels - 1; level >= kWholeLevels; --level)
    wrong = margins[level] = (wrong + 2 * kDecoderBlocks + 1 + 1) / 2;
  return margins;
}();

// The loader of the parts of a codec by their names.
struct Loader final {
  metal::MetalBackend &backend;
  const SafetensorsCheckpoint &checkpoint;

  // Of images that `norm` normalizes, or none.
  [[nodiscard]] Convolution convolution(const std::string &name, uint32_t inputs, uint32_t taps,
                                        const std::string &norm, Resampling resampling = Resampling::None) const {
    std::vector<uint64_t> shape{0, inputs, taps, taps};
    if (resampling == Resampling::None) shape.insert(shape.begin() + 2, 1);  // the one tap over time
    const StoredTensor weight = loadTensor(checkpoint, name + ".weight", shape);
    Convolution result = makeConvolution(backend, weight, loadTensor(checkpoint, name + ".bias", {weight.shape[0]}),
                                         norm.empty() ? Norm{} : loadPixelNorm(backend, checkpoint, norm, inputs),
                                         Edge::Zero);
    result.resampling = resampling;
    return result;
  }
  [[nodiscard]] ResidualBlock block(const std::string &name, uint32_t inputs) const {
    const Convolution first = convolution(name + ".residual.2", inputs, 3, name + ".residual.0");
    return {first, convolution(name + ".residual.6", first.outputs, 3, name + ".residual.3"),
            first.outputs == inputs ? Convolution{} : convolution(name + ".shortcut", inputs, 1, "")};
  }
  // `name`: a codec's.
  [[nodiscard]] ImageMiddle middle(const std::string &name, uint32_t channels) const {
    const std::string attention = name + ".middle.1", in = attention + ".to_qkv";
    return {block(name + ".middle.0", channels),
            {backend, checkpoint, {.norm = attention + ".norm", .queries = {in, 0, channels},
                                   .keys = {in, channels, channels}, .values = {in, 2 * channels, channels},
                                   .output = {attention + ".proj", 0, channels}}},
            block(name + ".middle.2", channels)};
  }
  // The blocks of a level, one after another.
  [[nodiscard]] std::vector<ResidualBlock> blocks(const std::string &level, uint32_t inputs, uint32_t count) const {
    std::vector<ResidualBlock> result{block(level + "0", inputs)};
    while (result.size() < count)
      result.push_back(block(level + std::to_string(result.size()), result.back().second.outputs));
    return result;
  }
};

// The images that levels run in. A level starts from one of two, which take
// turns, and is hidden behind the other between the convolutions of a block;
// what it makes lies in the third, so that its start is there for the shortcut
// past it.
struct Workspace final {
  std::array<Images, 2> turns;
  Images body;
  ConvolutionScratch scratch;

  // For the images of a level in turn, whose blocks go from `inputs` to
  // `outputs` channels.
  struct Extent final {
    ImageSize size;
    uint32_t inputs, outputs;
  };
  Workspace(metal::MetalBackend &backend, uint32_t firstLevel, std::span<const Extent> levels) {
    std::array<uint64_t, 3> bytes{};
    uint64_t points = 0;
    const auto hold = [](uint64_t &most, uint64_t needed) { most = std::max(most, needed); };
    for (uint32_t i = 0; i < levels.size(); ++i) {
      const auto &[size, inputs, outputs] = levels[i];
      hold(bytes[(firstLevel + i) % 2], imageBytes(size, inputs));
      hold(bytes[(firstLevel + i + 1) % 2], imageBytes(size, outputs));
      hold(bytes[2], imageBytes(size, outputs));
      hold(points, pointBytes(size, std::max(inputs, outputs)));
    }
    const auto allocate = [&](uint64_t size) {
      return Images{backend.allocateBuffer(size, metal::BufferStorage::Shared, "images"), {}};
    };
    turns = {allocate(bytes[0]), allocate(bytes[1])};
    body = allocate(bytes[2]);
    scratch.points = backend.allocateBuffer(points, metal::BufferStorage::Private, "image points");
  }
  [[nodiscard]] const Images &start(uint32_t level) const { return turns[level % 2]; }
  [[nodiscard]] const Images &hidden(uint32_t level) const { return turns[(level + 1) % 2]; }

  // Runs a level's blocks from its start to `body`.
  void add(metal::CommandGraph &graph, uint32_t level, const ImageSize &size,
           const std::vector<ResidualBlock> &blocks) const {
    for (const ResidualBlock &block : blocks)
      addResidualBlock(graph, &block == blocks.data() ? start(level) : body, size, block, scratch, hidden(level), body);
  }
};

// Updates the image of the smallest level.
void addMiddle(metal::CommandGraph &graph, const ImageMiddle &middle, const Images &image, const ImageSize &size,
               const Workspace &work, const Images &hidden) {
  addResidualBlock(graph, image, size, middle.before, work.scratch, hidden, image);
  middle.attention.add(graph, image, static_cast<uint32_t>(size.pixels()));
  addResidualBlock(graph, image, size, middle.after, work.scratch, hidden, image);
}

// Lines [first, first + size.height) of an image.
MetalBuffer lines(const metal::MetalBackend &backend, const MetalBuffer &image, const ImageSize &size,
                  uint32_t channels, uint32_t first) {
  const ImageSize above{1, 1, first, size.width};
  return backend.view(image, imageBytes(above, channels), imageBytes(size, channels));
}

// The bands of an image's lines, a line being kBandPatch of the picture's.
struct Bands final {
  Bands(uint32_t height, uint32_t width, uint32_t pixels)
      : height(height), count(std::min(height, (height * width * kBandPatch * kBandPatch + pixels - 1) / pixels)) {}
  uint32_t height, count;
  [[nodiscard]] uint32_t first(uint32_t band) const { return static_cast<uint32_t>(uint64_t{height} * band / count); }
};

std::string decoderLevel(uint32_t index) { return "decoder.upsamples." + std::to_string(index) + ".upsamples."; }

// The channels that each level of the decoder starts from, and those that the
// last one makes.
using DecoderChannels = std::array<uint32_t, kLevels + 1>;
DecoderChannels decoderChannels(const SafetensorsCheckpoint &checkpoint) {
  const auto outputs = [&](const std::string &convolution) {
    return static_cast<uint32_t>(checkpoint.require(convolution + ".weight").shape.at(0));
  };
  DecoderChannels channels{outputs("decoder.conv1")};
  for (uint32_t index = 0; index < kLevels; ++index)
    channels[index + 1] = outputs(decoderLevel(index) + "0.residual.2");
  return channels;
}

// With what doubles its images, which the checkpoint has at the end of the
// level before.
RgbaLevel loadDecoderLevel(const Loader &load, uint32_t index, const DecoderChannels &channels) {
  RgbaLevel level{.blocks = load.blocks(decoderLevel(index), channels[index], kDecoderBlocks),
                  .resampling = {},
                  .shortcut = {}};
  if (index) {
    const std::string name = decoderLevel(index - 1) + std::to_string(kDecoderBlocks);
    level.resampling = load.convolution(name + ".resample.1", channels[index], 3, "", Resampling::Doubled);
    // Where a video's frames would double too, a picture takes the later of the two.
    const bool later = load.checkpoint.find(name + ".time_conv.weight");
    level.shortcut = {channels[index - 1], channels[index], Resampling::Doubled, later ? 1 : DIFFUSION_PHASE_LINE};
  }
  return level;
}

// Runs a level of the decoder from the start of the one before and what that
// made of it, images of `size`, which becomes the level's.
void addDecoderLevel(metal::CommandGraph &graph, uint32_t index, const RgbaLevel &level, const Workspace &work,
                     const MetalBuffer &start, const MetalBuffer &body, ImageSize &size) {
  if (level.resampling) {
    const Images &doubled = work.start(index);
    addShortcut(graph, start, level.shortcut, size, doubled.values);
    addConvolution(graph, {body, {}}, size, level.resampling, work.scratch, doubled.values, doubled);
    size = level.resampling.output(size);
  }
  work.add(graph, index, size, level.blocks);
}

// Runs what precedes the decoder's levels, from the places of a latent to the
// start of the first level.
void addPlaces(metal::CommandGraph &graph, const Loader &load, const LatentView &latent, LatentForm form,
               uint32_t channels, const Workspace &work) {
  const ImageSize size{1, 1, latent.height, latent.width};
  std::vector<float> places(size.pixels() * kRgbaLatentChannels);
  for (uint64_t place = 0; place < size.pixels(); ++place) {
    float *values = &places[place * kRgbaLatentChannels];
    latent.read(0, static_cast<uint32_t>(place / size.width), static_cast<uint32_t>(place % size.width), values);
    if (form == LatentForm::Normalized)
      for (uint32_t channel = 0; channel < kRgbaLatentChannels; ++channel)
        values[channel] = values[channel] * kRgbaLatentDeviations[channel] + kRgbaLatentMeans[channel];
  }
  // The map before the first convolution stays apart from it: what surrounds an image are zeros after its bias.
  const MetalBuffer mapped =
      load.backend.allocateBuffer(imageBytes(size, kRgbaLatentChannels), metal::BufferStorage::Shared, "latent");
  loadMap(load.checkpoint, "conv2", kRgbaLatentChannels, kRgbaLatentChannels)
      .apply(places.data(), size.pixels(), static_cast<float *>(mapped.contents()));

  const Images &start = work.start(0);
  addConvolution(graph, {mapped, {}}, size, load.convolution("decoder.conv1", kRgbaLatentChannels, 3, ""),
                 work.scratch, {}, start);
  addMiddle(graph, load.middle("decoder", channels), start, size, work, work.hidden(0));
}

} // namespace

RgbaDecoder::RgbaDecoder(metal::MetalBackend &backend, std::shared_ptr<const SafetensorsCheckpoint> checkpoint,
                         uint32_t bandPixels, LatentForm form)
    : backend_(&backend), checkpoint_(std::move(checkpoint)), bandPixels_(bandPixels), form_(form) {}

void RgbaDecoder::decode(const LatentView &latent, const Progress &progress, const Take &take) {
  latent.require(kRgbaLatentChannels);
  const Loader load{*backend_, *checkpoint_};
  const DecoderChannels channels = decoderChannels(*checkpoint_);
  const Bands bands(latent.height * kPlacePixels / kBandPatch, latent.width * kPlacePixels / kBandPatch, bandPixels_);
  uint32_t done = 0;
  const auto run = [&](const metal::CommandGraph &graph, const std::function<void()> &beside = {}) {
    metal::CommandTicket ticket = backend_->submitCommandAsync(graph.command());
    if (beside) beside();
    static_cast<void>(ticket.wait());
    progress(Stage::Decode, ++done, kWholeLevels + bands.count * kBandLevels);
  };

  // The first levels run whole. While the GPU is at one, the weights after it are loaded.
  ImageSize size{1, 1, latent.height, latent.width};
  MetalBuffer wholeStart, wholeBody;  // the last whole level's
  std::vector<RgbaLevel> levels;      // the others
  {
    std::vector<Workspace::Extent> extents;
    for (uint32_t index = 0; index < kWholeLevels; ++index)
      extents.push_back({{1, 1, size.height << index, size.width << index}, channels[index], channels[index + 1]});
    const Workspace work(*backend_, 0, extents);
    RgbaLevel level = loadDecoderLevel(load, 0, channels);
    for (uint32_t index = 0; index < kWholeLevels; ++index) {
      metal::CommandGraph graph;  // which holds the weights it uses
      if (!index) addPlaces(graph, load, latent, form_, channels[0], work);
      addDecoderLevel(graph, index, level, work, work.hidden(index).values, work.body.values, size);
      run(graph, [&] {
        if (index + 1 < kWholeLevels)
          level = loadDecoderLevel(load, index + 1, channels);
        else
          for (uint32_t next = kWholeLevels; next < kLevels; ++next)
            levels.push_back(loadDecoderLevel(load, next, channels));
      });
    }
    wholeStart = work.start(kWholeLevels - 1).values;
    wholeBody = work.body.values;
  }

  // The others run a band at a time, from the lines around it that they need.
  std::vector<Workspace::Extent> extents;
  const uint32_t bandLines = (bands.height + bands.count - 1) / bands.count;
  for (uint32_t index = kWholeLevels; index < kLevels; ++index) {
    const uint32_t scale = 1u << (index - kWholeLevels),
                   height = std::min(bandLines * scale + 2 * kDecoderMargins[index], bands.height * scale);
    extents.push_back({{1, 1, 2 * height, 2 * size.width * scale}, channels[index], channels[index + 1]});
  }
  const Convolution output = load.convolution("decoder.head.2", channels[kLevels], 3, "decoder.head.0");
  const Workspace work(*backend_, kWholeLevels, extents);

  const uint32_t height = latent.height * kPlacePixels, width = latent.width * kPlacePixels;
  std::vector<float> pixels(uint64_t{height} * width * kColors);
  for (uint32_t band = 0; band < bands.count; ++band) {
    const uint32_t first = bands.first(band), end = bands.first(band + 1);
    MetalBuffer start = wholeStart, body = wholeBody;
    uint32_t held = 0;  // the first line that these hold
    ImageSize taken = size;
    for (uint32_t index = kWholeLevels; index < kLevels; ++index) {
      const uint32_t scale = 1u << (index - kWholeLevels), margin = kDecoderMargins[index],
                     from = first * scale - std::min(first * scale, margin),
                     to = std::min(end * scale + margin, bands.height * scale);
      taken.height = to - from;
      start = lines(*backend_, start, taken, channels[index - 1], from - held);
      body = lines(*backend_, body, taken, channels[index], from - held);
      metal::CommandGraph graph;
      addDecoderLevel(graph, index, levels[index - kWholeLevels], work, start, body, taken);
      start = work.start(index).values, body = work.body.values, held = 2 * from;
      if (index + 1 == kLevels) addConvolution(graph, work.body, taken, output, work.scratch, {}, work.hidden(index));
      run(graph);
    }
    const uint64_t skipped = uint64_t{first * kBandPatch - held} * width * kColors;
    const float *made = static_cast<const float *>(work.hidden(kLevels - 1).values.contents()) + skipped;
    parallelFor((end - first) * kBandPatch, [&](size_t line, unsigned) {
      const uint64_t values = uint64_t{width} * kColors;
      float *to = &pixels[(first * kBandPatch + line) * values];
      for (uint64_t i = 0; i < values; ++i) to[i] = made[line * values + i] * 127.5f + 127.5f;
    });
  }

  take(pixels);
}

RgbaEncoder::RgbaEncoder(metal::MetalBackend &backend, const SafetensorsCheckpoint &checkpoint, LatentForm form)
    : backend_(&backend) {
  const Loader load{backend, checkpoint};
  input_ = load.convolution("encoder.conv1", kColors, 3, "");
  uint32_t channels = input_.outputs;
  for (uint32_t index = 0; index < kLevels; ++index) {
    const std::string name = "encoder.downsamples." + std::to_string(index) + ".downsamples.";
    RgbaLevel &level = levels_.emplace_back();
    level.blocks = load.blocks(name, channels, kEncoderBlocks);
    const uint32_t outputs = level.blocks.back().second.outputs;
    if (index + 1 < kLevels)
      level.resampling = load.convolution(name + std::to_string(kEncoderBlocks) + ".resample.1", outputs, 3, "",
                                          Resampling::Halved);
    level.shortcut = {channels, outputs, level.resampling.resampling};
    channels = outputs;
  }
  middle_ = load.middle("encoder", channels);

  // The last convolution, the map after it, of which the means are the first half, and what normalizes them, as one.
  constexpr uint32_t moments = 2 * kRgbaLatentChannels;
  StoredTensor weight = loadTensor(checkpoint, "encoder.head.2.weight", {moments, channels, 1, 3, 3}),
               bias = loadTensor(checkpoint, "encoder.head.2.bias", {moments});
  AffineMap map = loadMap(checkpoint, "conv1", moments, moments);
  map.bias.resize(kRgbaLatentChannels);
  map.weights.resize(uint64_t{kRgbaLatentChannels} * moments);
  if (form == LatentForm::Normalized)
    for (uint32_t channel = 0; channel < kRgbaLatentChannels; ++channel) {
      const float deviation = kRgbaLatentDeviations[channel];
      map.bias[channel] = (map.bias[channel] - kRgbaLatentMeans[channel]) / deviation;
      for (uint32_t moment = 0; moment < moments; ++moment) map.weights[channel * moments + moment] /= deviation;
    }
  mapOutputs(map, weight, bias);
  output_ = makeConvolution(backend, weight, bias, loadPixelNorm(backend, checkpoint, "encoder.head.0", channels),
                            Edge::Zero);
}

std::vector<float> RgbaEncoder::encode(const Pixels &pixels,
                                       const std::function<void(uint32_t pictures)> &finished) const {
  pixels.require(kColors, kPlacePixels);
  const uint32_t height = pixels.height, width = pixels.width;
  ImageSize size{1, 1, height, width};
  std::vector<Workspace::Extent> extents;
  for (uint32_t index = 0; index < kLevels; ++index)
    extents.push_back({{1, 1, height >> index, width >> index}, levels_[index].shortcut.channels,
                       levels_[index].shortcut.outputs});
  const Workspace work(*backend_, 0, extents);
  const MetalBuffer input =
      backend_->allocateBuffer(imageBytes(size, kColors), metal::BufferStorage::Shared, "picture");
  auto *values = static_cast<float *>(input.contents());
  parallelFor(height, [&](size_t line, unsigned) {
    const std::span<float> row(values + line * width * kColors, uint64_t{width} * kColors);
    pixels.read(0, static_cast<uint32_t>(line), 0, width, row.data());
    for (float &value : row) value = value / 127.5f - 1.0f;
  });

  metal::CommandGraph graph;
  addConvolution(graph, {input, {}}, size, input_, work.scratch, {}, work.start(0));
  for (uint32_t index = 0; index < kLevels; ++index) {
    const RgbaLevel &level = levels_[index];
    work.add(graph, index, size, level.blocks);
    const Images &next = level.resampling ? work.hidden(index) : work.body;
    addShortcut(graph, work.start(index).values, level.shortcut, size, next.values);
    if (!level.resampling) continue;
    addConvolution(graph, work.body, size, level.resampling, work.scratch, next.values, next);
    size = level.resampling.output(size);
  }
  const Images &hidden = work.hidden(kLevels - 1);
  addMiddle(graph, middle_, work.body, size, work, hidden);
  addConvolution(graph, work.body, size, output_, work.scratch, {}, hidden);
  static_cast<void>(backend_->submitCommandAsync(graph.command()).wait());

  const auto *made = static_cast<const float *>(hidden.values.contents());
  std::vector<float> latent(size.pixels() * kRgbaLatentChannels);
  for (uint64_t i = 0; i < latent.size(); ++i)
    latent[i] = made[i % size.pixels() * kRgbaLatentChannels + i / size.pixels()];
  if (finished) finished(1);
  return latent;
}

} // namespace splash::diffusion

#include "diffusion/FluxCodec.hpp"

#include "Checked.hpp"
#include "ParallelFor.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/StoredWeights.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/Diffusion.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <future>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace splash::diffusion {
namespace {

using metal::CommandGraph;
using metal::MetalBuffer;
using model::SafetensorsCheckpoint;

// Level 0 has the picture's size, and the last an eighth of its height and width.
constexpr uint32_t kLevels = 4, kSmallest = kLevels - 1, kDecoderBlocks = 3, kEncoderBlocks = 2;
constexpr uint32_t kColors = 3, kFilledColors = 4;  // of a pixel, and with what fills them up to a whole four
// The places of the autoencoder's own latent that one of ours has, down and across.
constexpr uint32_t kSide = 2;

// How a file names the modules of its autoencoder: as released, or as
// diffusers does.
struct Names final {
  const char *before, *attention, *after;                  // of the smallest images
  const char *norm, *queries, *keys, *values, *projection;  // of their attention
  const char *shortcut, *outputNorm;
  const char *downLevel, *upLevel, *block, *halving, *doubling;
  bool smallestFirst;  // whether the decoder's levels count from the smallest images

  // Modules of a codec, `decodes` or not: a block of a level, and what halves a
  // level's images or, which a decoder has at the end of the level before, doubles
  // others to them.
  [[nodiscard]] std::string blockOf(bool decodes, uint32_t level, uint32_t index) const {
    return levelOf(decodes, level) + block + std::to_string(index);
  }
  [[nodiscard]] std::string resamplingOf(bool decodes, uint32_t level) const {
    return decodes ? levelOf(true, level + 1) + doubling : levelOf(false, level) + halving;
  }

private:
  [[nodiscard]] std::string levelOf(bool decodes, uint32_t level) const {
    return (decodes ? std::string("decoder.") + upLevel : std::string("encoder.") + downLevel) +
           std::to_string(decodes && smallestFirst ? kSmallest - level : level);
  }
};
constexpr Names kReleased{.before = "mid.block_1", .attention = "mid.attn_1", .after = "mid.block_2",
                          .norm = "norm", .queries = "q", .keys = "k", .values = "v", .projection = "proj_out",
                          .shortcut = "nin_shortcut", .outputNorm = "norm_out",
                          .downLevel = "down.", .upLevel = "up.", .block = ".block.",
                          .halving = ".downsample.conv", .doubling = ".upsample.conv", .smallestFirst = false};
constexpr Names kDiffusers{.before = "mid_block.resnets.0", .attention = "mid_block.attentions.0",
                           .after = "mid_block.resnets.1", .norm = "group_norm", .queries = "to_q", .keys = "to_k",
                           .values = "to_v", .projection = "to_out.0",
                           .shortcut = "conv_shortcut", .outputNorm = "conv_norm_out",
                           .downLevel = "down_blocks.", .upLevel = "up_blocks.", .block = ".resnets.",
                           .halving = ".downsamplers.0.conv", .doubling = ".upsamplers.0.conv", .smallestFirst = true};

// The tensors of FLUX.2's statistics, of which the last says nothing of a latent.
constexpr const char *kMeans = "bn.running_mean", *kVariances = "bn.running_var";
constexpr std::array<std::string_view, 3> kStatistics{kMeans, kVariances, "bn.num_batches_tracked"};
bool hasStatistics(const SafetensorsCheckpoint &checkpoint) { return !checkpoint.names("bn.").empty(); }

// What a file holds of an encoder or a decoder, as the shapes of its convolutions
// tell: the channels that each level starts from and makes, and the map between
// the codec and the latent, which the file names by itself or within the codec.
// It refuses a tensor that no part reads, as the pictures would lack what it is
// there for.
struct Layout final {
  Layout(const SafetensorsCheckpoint &checkpoint, const Names &names, bool decodes) {
    const std::string codec = decodes ? "decoder." : "encoder.";
    const auto outputsOf = [&](const std::string &module) {
      return static_cast<uint32_t>(checkpoint.require(module + ".weight").shape.at(0));
    };
    std::set<std::string> modules{"post_quant_conv", "quant_conv", codec + "conv_in", codec + "conv_out",
                                  codec + names.outputNorm};
    const auto addBlock = [&](const std::string &name, uint32_t channels) {
      for (const char *part : {".norm1", ".conv1", ".norm2", ".conv2"}) modules.insert(name + part);
      const uint32_t made = outputsOf(name + ".conv1");
      if (made != channels) modules.insert(name + "." + names.shortcut);
      return made;
    };
    uint32_t channels = outputsOf(codec + "conv_in");
    for (uint32_t step = 0; step < kLevels; ++step) {
      const uint32_t level = decodes ? kSmallest - step : step;
      inputs[level] = channels;
      for (uint32_t index = 0; index < (decodes ? kDecoderBlocks : kEncoderBlocks); ++index)
        channels = addBlock(names.blockOf(decodes, level, index), channels);
      outputs[level] = channels;
      if (level < kSmallest) modules.insert(names.resamplingOf(decodes, level));
    }
    const uint32_t widest = decodes ? inputs[kSmallest] : outputs[kSmallest];
    for (const char *block : {names.before, names.after})
      if (addBlock(codec + block, widest) != widest) throw std::runtime_error(codec + block + " changes its channels");
    for (const char *part : {names.norm, names.queries, names.keys, names.values, names.projection})
      modules.insert(codec + names.attention + "." + part);

    const std::string alone = decodes ? "post_quant_conv" : "quant_conv";
    for (const std::string &name : {alone, codec + alone})
      if (map.empty() && checkpoint.find(name + ".weight")) modules.insert(map = name);
    if (hasStatistics(checkpoint) && map.empty())
      throw std::runtime_error("the autoencoder has statistics of its latents but no " + alone);
    for (const std::string &name : checkpoint.names("")) {
      const size_t end = name.rfind('.');
      const std::string part = end == std::string::npos ? "" : name.substr(end);
      const bool read = ((part == ".weight" || part == ".bias") && modules.contains(name.substr(0, end))) ||
                        std::ranges::find(kStatistics, name) != kStatistics.end();
      if (!read && !name.starts_with(decodes ? "encoder." : "decoder."))
        throw std::runtime_error("the autoencoder has a tensor that nothing here reads: " + name);
    }
  }
  std::array<uint32_t, kLevels> inputs{}, outputs{};
  std::string map;  // none: empty
};

// The loader of the parts of an encoder or a decoder.
struct Loader final {
  Loader(metal::MetalBackend &backend, const SafetensorsCheckpoint &checkpoint, bool decodes)
      : backend(backend), checkpoint(checkpoint),
        names(checkpoint.names("decoder.up_blocks.").empty() ? kReleased : kDiffusers), decodes(decodes),
        codec(decodes ? "decoder." : "encoder."), layout(checkpoint, names, decodes) {}
  metal::MetalBackend &backend;
  const SafetensorsCheckpoint &checkpoint;
  const Names &names;
  const bool decodes;
  const std::string codec;
  const Layout layout;

  [[nodiscard]] StoredTensor weight(const std::string &name, uint32_t inputs, uint32_t taps) const {
    return loadTensor(checkpoint, name + ".weight", {0, inputs, taps, taps});
  }
  // Of images that `norm` normalizes, or none.
  [[nodiscard]] Convolution convolution(const std::string &name, uint32_t inputs, uint32_t taps,
                                        const std::string &norm, Resampling resampling = Resampling::None) const {
    const StoredTensor values = weight(name, inputs, taps);
    return convolution(values, loadTensor(checkpoint, name + ".bias", {values.shape[0]}), norm, resampling);
  }
  [[nodiscard]] Convolution convolution(const StoredTensor &weight, const StoredTensor &bias, const std::string &norm,
                                        Resampling resampling = Resampling::None) const {
    Convolution result = makeConvolution(
        backend, weight, bias,
        norm.empty() ? Norm{} : loadGroupNorm(backend, checkpoint, norm, static_cast<uint32_t>(weight.shape[1])),
        Edge::Zero);
    result.resampling = resampling;
    return result;
  }
  [[nodiscard]] ResidualBlock block(const std::string &name, uint32_t inputs) const {
    const Convolution first = convolution(name + ".conv1", inputs, 3, name + ".norm1");
    return {first, convolution(name + ".conv2", first.outputs, 3, name + ".norm2"),
            first.outputs == inputs ? Convolution{} : convolution(name + "." + names.shortcut, inputs, 1, "")};
  }
  [[nodiscard]] FluxLevel level(uint32_t index) const {
    FluxLevel result{.inputs = layout.inputs[index], .outputs = layout.outputs[index], .blocks = {}, .resampling = {}};
    uint32_t channels = result.inputs;
    for (uint32_t i = 0; i < (decodes ? kDecoderBlocks : kEncoderBlocks); ++i)
      channels = result.blocks.emplace_back(block(names.blockOf(decodes, index, i), channels)).second.outputs;
    if (index < kSmallest)
      result.resampling =
          decodes ? convolution(names.resamplingOf(true, index), result.inputs, 3, "", Resampling::Doubled)
                  : convolution(names.resamplingOf(false, index), result.outputs, 3, "", Resampling::Halved);
    return result;
  }
  [[nodiscard]] ImageMiddle middle(uint32_t channels) const {
    const std::string attention = codec + names.attention + ".";
    const auto all = [&](const char *module) { return OutputRange{attention + module, 0, channels}; };
    return {block(codec + names.before, channels),
            {backend, checkpoint, {.kind = Norm::Kind::Groups, .norm = attention + names.norm,
                                   .queries = all(names.queries), .keys = all(names.keys),
                                   .values = all(names.values), .output = all(names.projection)}},
            block(codec + names.after, channels)};
  }
};

// Runs a command and returns once it is done.
using Run = std::function<void(const CommandGraph &graph)>;

// The images of the smallest level, fp32, whose places attend one another.
struct SmallestImages final {
  SmallestImages(metal::MetalBackend &backend, const ImageSize &size, uint32_t channels, uint64_t pointBytes)
      : size(size), channels(channels), x(allocateImages(backend, size, channels)),
        hidden(allocateImages(backend, size, channels)),
        scratch(allocateScratch(backend, size, channels, pointBytes)) {}

  void add(CommandGraph &graph, const ResidualBlock &block) const {
    addResidualBlock(graph, x, size, block, scratch, hidden, x);
  }
  // The commands of a middle. The parts of a large image's attention take the GPU seconds in all, so each is one.
  [[nodiscard]] uint32_t middleCommands() const noexcept {
    return 2 + ImageAttention::parts(places());
  }
  void runMiddle(CommandGraph before, const ImageMiddle &middle, const Run &run) const {
    add(before, middle.before);
    const ImageAttention::Rows rows = middle.attention.addRows(before, x, places());
    run(before);
    for (uint32_t part = 0; part < ImageAttention::parts(places()); ++part) {
      CommandGraph graph;
      middle.attention.addPart(graph, rows, part);
      run(graph);
    }
    CommandGraph after;
    addStatistics(after, x, size, channels, scratch);
    add(after, middle.after);
    run(after);
  }
  [[nodiscard]] uint32_t places() const noexcept { return size.height * size.width; }

  ImageSize size;
  uint32_t channels;
  Images x, hidden;
  ConvolutionScratch scratch;
};

// The memory of the larger levels' images, fp16. A level has two of its
// outputs' channels, x and what is hidden between a block's convolutions, whose
// lines take turns.
class LevelMemory final {
public:
  // For levels of up to `widest` channels of a picture of a size.
  LevelMemory(metal::MetalBackend &backend, const ImageSize &picture, uint64_t bytes, uint32_t widest,
              uint64_t pointBytes)
      : backend_(&backend), bytes_(bytes),
        memory_(backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "level images")),
        x_(allocateStatistics(backend, picture)), hidden_(allocateStatistics(backend, picture)),
        scratch_(allocateScratch(backend, picture, widest, pointBytes)) {}

  // Bytes of a line of images of a level, and of its x.
  [[nodiscard]] static uint64_t lineBytes(const ImageSize &size, uint32_t channels) noexcept {
    return uint64_t{size.width} * channels * sizeof(__fp16);
  }
  // Images from byte `offset` on, whose lines are `line` bytes apart.
  [[nodiscard]] Images x(uint64_t offset, uint64_t line) const { return images(offset, line, x_); }
  [[nodiscard]] Images hidden(uint64_t offset, uint64_t line) const { return images(offset, line, hidden_); }
  // fp32 ones, whose lines follow one another.
  [[nodiscard]] Images plain() const { return {memory_, {}}; }
  [[nodiscard]] const ConvolutionScratch &scratch() const noexcept { return scratch_; }

private:
  [[nodiscard]] Images images(uint64_t offset, uint64_t line, const MetalBuffer &statistics) const {
    return {backend_->view(memory_, offset, bytes_ - offset), statistics, static_cast<uint32_t>(line / sizeof(__fp16)),
            true};
  }

  metal::MetalBackend *backend_;
  uint64_t bytes_;
  MetalBuffer memory_, x_, hidden_;
  ConvolutionScratch scratch_;
};

// Of the picture, halved `level` times.
ImageSize levelSize(const ImageSize &picture, uint32_t level) {
  return {1, 1, picture.height >> level, picture.width >> level};
}

// Where the images of the decoder's larger levels lie. Each level ends where the
// memory does, so that what it is made of, the level before, lies at the end of
// it: with lines no longer than the level's own, which are twice as many, those
// that a range of lines is made of are read before others are written over them.
// Images of twice the level's channels, as a level starts from, take the room of
// its two, which are then written over them, a line ahead (addResidualBlockOver).
struct DecoderPlace final {
  uint64_t line = 0, start = 0;  // bytes: from a line to the next, and to the first
  bool narrows = false;
};
struct DecoderPlaces final {
  DecoderPlaces(const ImageSize &picture, const std::array<uint32_t, kLevels> &inputs,
                const std::array<uint32_t, kLevels> &outputs) {
    for (uint32_t level = 0; level < kSmallest; ++level) {
      DecoderPlace &place = levels[level];
      const ImageSize size = levelSize(picture, level);
      place.narrows = inputs[level] == 2 * outputs[level];
      place.line = 2 * LevelMemory::lineBytes(size, outputs[level]);
      if ((!place.narrows && inputs[level] != outputs[level]) || (level && place.line > levels[level - 1].line))
        throw std::runtime_error("a decoder's level keeps its channels or halves them, to no fewer than half of the "
                                 "level before");
      bytes = std::max(bytes, (size.height + place.narrows) * place.line);
    }
    for (uint32_t level = 0; level < kSmallest; ++level)
      levels[level].start = bytes - levelSize(picture, level).height * levels[level].line;
  }
  uint64_t bytes = 0;
  std::array<DecoderPlace, kSmallest> levels;
};

// Runs a level of the decoder on what precedes it, images of `size`, and returns
// where its own lie.
Images runDecoderLevel(const FluxLevel &level, const DecoderPlace &place, const LevelMemory &memory,
                       const MetalBuffer &shortcutPoints, const Images &before, const ImageSize &size,
                       const Run &run) {
  const ImageSize result = level.resampling.output(size);
  const uint64_t beside = LevelMemory::lineBytes(result, level.outputs),
                 start = place.start - place.narrows * place.line;
  const Images doubled = memory.x(place.start, place.line), x = memory.x(start, place.line),
               hidden = memory.hidden(start + beside, place.line);
  for (const ResidualBlock &block : level.blocks) {
    CommandGraph graph;
    const bool first = &block == level.blocks.data();
    if (first) addConvolution(graph, before, size, level.resampling, memory.scratch(), {}, doubled);
    if (first && place.narrows)
      addResidualBlockOver(graph, doubled, result, block, memory.scratch(), shortcutPoints, hidden, x);
    else
      addResidualBlock(graph, x, result, block, memory.scratch(), hidden, x);
    run(graph);
  }
  return x;
}

// The places of a latent as the autoencoder has them, side x side for one, and
// back: `each` hears of every value of the latent, by its index [place][channel],
// and of its index there.
template <class Each>
void eachValue(uint32_t height, uint32_t width, const FluxStatistics &statistics, const Each &each) {
  const uint32_t channels = statistics.channels(), own = statistics.ownChannels(), side = statistics.side;
  for (uint64_t place = 0; place < uint64_t{height} * width; ++place)
    for (uint32_t channel = 0; channel < channels; ++channel) {
      const UnfoldedChannel of = unfoldedChannel(channel, side);
      const uint64_t row = place / width * side + of.row, column = place % width * side + of.column;
      each(place * channels + channel, (row * width * side + column) * own + of.channel);
    }
}

// A latent as the decoder's first convolution takes it, [row][column][channel].
MetalBuffer places(const Loader &load, const LatentView &latent, const FluxStatistics &statistics) {
  const uint32_t channels = latent.channels, own = statistics.ownChannels();
  std::vector<float> ours(channels), values(latent.values.size());
  eachValue(latent.height, latent.width, statistics, [&](uint64_t from, uint64_t to) {
    const uint64_t place = from / channels, channel = from % channels;
    if (!channel)
      latent.read(0, static_cast<uint32_t>(place / latent.width), static_cast<uint32_t>(place % latent.width),
                  ours.data());
    values[to] = ours[channel] * statistics.deviations[channel] + statistics.means[channel];
  });
  const MetalBuffer result =
      load.backend.allocateBuffer(values.size() * sizeof(float), metal::BufferStorage::Shared, "latent");
  auto *mapped = static_cast<float *>(result.contents());
  // The map stays apart from the convolution after it: what surrounds an image are zeros after its bias.
  if (!load.layout.map.empty())
    loadMap(load.checkpoint, load.layout.map, own, own).apply(values.data(), values.size() / own, mapped);
  else
    std::ranges::copy(values, mapped);
  return result;
}

// The convolution to colors, which fill a pixel up to a whole four.
Convolution loadColors(const Loader &load, uint32_t channels) {
  StoredTensor weight = load.weight("decoder.conv_out", channels, 3),
               bias = loadTensor(load.checkpoint, "decoder.conv_out.bias", {kColors});
  if (weight.shape[0] != kColors) throw std::runtime_error("the decoder does not make three colors");
  weight.shape[0] = bias.shape[0] = kFilledColors;
  weight.values.resize(weight.values.size() / kColors * kFilledColors);
  bias.values.resize(kFilledColors);
  return load.convolution(weight, bias, load.codec + load.names.outputNorm);
}

} // namespace

FluxStatistics::FluxStatistics(const SafetensorsCheckpoint &checkpoint, LatentForm form)
    : side(form == LatentForm::Own ? 1 : kSide) {
  const auto channels = static_cast<uint32_t>(checkpoint.require("decoder.conv_in.weight").shape.at(1)) * side * side;
  if (form == LatentForm::Own) {
    means.assign(channels, 0.0f);
    deviations.assign(channels, 1.0f);
  } else if (hasStatistics(checkpoint)) {
    constexpr float kEpsilon = 1e-4f;  // of FLUX.2's batch norm
    means = loadTensor(checkpoint, kMeans, {channels}).values;
    deviations = loadTensor(checkpoint, kVariances, {channels}).values;
    for (float &value : deviations) value = std::sqrt(value + kEpsilon);
  } else if (channels == kFlux1LatentChannels) {
    means.assign(channels, kFlux1LatentMean);
    deviations.assign(channels, kFlux1LatentDeviation);
  } else {
    throw std::runtime_error("the autoencoder has latents of " + std::to_string(channels / (side * side)) +
                             " channels and does not say what normalizes them");
  }
}

FluxDecoder::FluxDecoder(metal::MetalBackend &backend, std::shared_ptr<const SafetensorsCheckpoint> checkpoint,
                         uint64_t pointBytes, LatentForm form)
    : backend_(&backend), checkpoint_(std::move(checkpoint)), pointBytes_(pointBytes),
      statistics_(*checkpoint_, form) {}

void FluxDecoder::decode(const LatentView &latent, const Progress &progress, const Take &take) {
  latent.require(statistics_.channels());
  const Loader load(*backend_, *checkpoint_, true);
  const Layout &channels = load.layout;
  const ImageSize picture{1, 1, latent.height * statistics_.placePixels(), latent.width * statistics_.placePixels()};
  const DecoderPlaces places(picture, channels.inputs, channels.outputs);
  // The weights of a level are loaded while the GPU is at those before it.
  const auto loaded = [&](uint32_t level) {
    return std::async(std::launch::async, [&, level] { return load.level(level); });
  };

  std::future<FluxLevel> next = loaded(kSmallest - 1);
  const FluxLevel smallest = load.level(kSmallest);
  std::optional<SmallestImages> images(std::in_place, *backend_, levelSize(picture, kSmallest),
                                       channels.inputs[kSmallest], pointBytes_);
  if (smallest.outputs != smallest.inputs) throw std::runtime_error("the decoder's smallest images change their width");
  uint32_t done = 0;
  const uint32_t total = images->middleCommands() + 1 + kSmallest * kDecoderBlocks + 1;
  const Run run = [&](const CommandGraph &graph) {
    static_cast<void>(backend_->submitCommandAsync(graph.command()).wait());
    progress(Stage::Decode, ++done, total);
  };
  {
    CommandGraph graph;
    addConvolution(graph, {diffusion::places(load, latent, statistics_), {}}, images->size,
                   load.convolution("decoder.conv_in", statistics_.ownChannels(), 3, ""), images->scratch, {},
                   images->x);
    images->runMiddle(std::move(graph), load.middle(images->channels), run);
    CommandGraph blocks;
    for (const ResidualBlock &block : smallest.blocks) images->add(blocks, block);
    run(blocks);
  }

  // What the first of the larger levels is made of, until it is.
  Images x = images->x;
  images.reset();
  const LevelMemory memory(*backend_, picture, places.bytes, std::ranges::max(channels.inputs), pointBytes_);
  const MetalBuffer shortcutPoints = backend_->allocateBuffer(
      memory.scratch().points.sizeBytes(), metal::BufferStorage::Private, "shortcut points");
  for (uint32_t index = kSmallest; index-- > 0;) {
    const FluxLevel level = next.get();
    if (index) next = loaded(index - 1);
    x = runDecoderLevel(level, places.levels[index], memory, shortcutPoints, x, levelSize(picture, index + 1), run);
  }
  // A pixel's colors take less room than its line of x, and are written over it.
  CommandGraph graph;
  addConvolution(graph, x, picture, loadColors(load, channels.outputs[0]), memory.scratch(), {}, memory.plain());
  run(graph);

  const auto *made = static_cast<const float *>(memory.plain().values.contents());
  std::vector<float> pixels(picture.pixels() * kColors);
  parallelFor(picture.height, [&](size_t line, unsigned) {
    for (uint64_t pixel = line * picture.width; pixel < (line + 1) * picture.width; ++pixel)
      for (uint32_t color = 0; color < kColors; ++color)
        pixels[pixel * kColors + color] = made[pixel * kFilledColors + color] * 127.5f + 127.5f;
  });
  take(pixels);
}

FluxEncoder::FluxEncoder(metal::MetalBackend &backend, const SafetensorsCheckpoint &checkpoint, uint64_t pointBytes,
                         LatentForm form)
    : backend_(&backend), pointBytes_(pointBytes), statistics_(checkpoint, form) {
  const Loader load(backend, checkpoint, false);
  input_ = load.convolution("encoder.conv_in", kColors, 3, "");
  for (uint32_t index = 0; index < kLevels; ++index) levels_.push_back(load.level(index));
  const uint32_t channels = load.layout.outputs[kSmallest];
  middle_ = load.middle(channels);

  // The last convolution and the map after it, whose first half are the means, as one.
  const uint32_t means = statistics_.ownChannels();
  StoredTensor weight = load.weight("encoder.conv_out", channels, 3),
               bias = loadTensor(checkpoint, "encoder.conv_out.bias", {2 * uint64_t{means}});
  if (!load.layout.map.empty()) {
    AffineMap map = loadMap(checkpoint, load.layout.map, 2 * uint64_t{means}, 2 * uint64_t{means});
    map.weights.resize(map.weights.size() / 2);
    map.bias.resize(means);
    mapOutputs(map, weight, bias);
  } else {
    weight.values.resize(weight.values.size() / 2);
    bias.values.resize(means);
    weight.shape[0] = bias.shape[0] = means;
  }
  output_ = load.convolution(weight, bias, load.codec + load.names.outputNorm);
}

std::vector<float> FluxEncoder::encode(const Pixels &pixels,
                                       const std::function<void(uint32_t pictures)> &finished) const {
  pixels.require(kColors, statistics_.placePixels());
  const uint32_t height = pixels.height, width = pixels.width;
  const Run run = [&](const CommandGraph &graph) {
    static_cast<void>(backend_->submitCommandAsync(graph.command()).wait());
  };
  ImageSize size{1, 1, height, width};
  Images input{backend_->allocateBuffer(imageBytes(size, kFilledColors), metal::BufferStorage::Shared, "picture"), {}};
  auto *values = static_cast<float *>(input.values.contents());
  parallelFor(height, [&](size_t line, unsigned) {
    std::vector<float> row(uint64_t{width} * kColors);
    pixels.read(0, static_cast<uint32_t>(line), 0, width, row.data());
    for (uint64_t pixel = 0; pixel < width; ++pixel)
      for (uint32_t color = 0; color < kFilledColors; ++color)
        values[(line * width + pixel) * kFilledColors + color] =
            color < kColors ? row[pixel * kColors + color] / 127.5f - 1.0f : 0.0f;
  });

  // Where a level's x and hidden images lie: from the memory's start on, where
  // the level before leaves what they are made of, or behind that where a level
  // widens it. The halved images are smaller than those that they are written
  // over, and so are the lines of one than those that it is made of.
  const auto first = [&](uint32_t level, const ImageSize &at) {
    const FluxLevel &l = levels_[level];
    return l.inputs == l.outputs ? 0 : alignUp(at.height * LevelMemory::lineBytes(at, l.inputs));
  };
  const auto line = [&](uint32_t level, const ImageSize &at) {
    return 2 * LevelMemory::lineBytes(at, levels_[level].outputs);
  };
  uint64_t bytes = 0;
  uint32_t widest = 0;
  for (uint32_t level = 0; level < kSmallest; ++level) {
    const ImageSize at = levelSize(size, level);
    bytes = std::max(bytes, first(level, at) + at.height * line(level, at));
    widest = std::max(widest, levels_[level].outputs);
  }
  const SmallestImages smallest(*backend_, levelSize(size, kSmallest), levels_[kSmallest].outputs, pointBytes_);
  {
    const LevelMemory memory(*backend_, size, bytes, widest, pointBytes_);
    // The images that a level starts from.
    const auto startOf = [&](uint32_t level, const ImageSize &at) {
      const FluxLevel &l = levels_[level];
      return memory.x(0, l.inputs == l.outputs ? line(level, at) : LevelMemory::lineBytes(at, l.inputs));
    };
    CommandGraph graph;
    addConvolution(graph, input, size, input_, memory.scratch(), {}, startOf(0, size));
    for (uint32_t index = 0; index < kSmallest; ++index) {
      const FluxLevel &level = levels_[index];
      const Images x = memory.x(first(index, size), line(index, size)),
                   hidden = memory.hidden(first(index, size) + LevelMemory::lineBytes(size, level.outputs),
                                          line(index, size));
      for (const ResidualBlock &block : level.blocks) {
        addResidualBlock(graph, &block == level.blocks.data() ? startOf(index, size) : x, size, block,
                         memory.scratch(), hidden, x);
        run(graph);
        graph = {};
      }
      const ImageSize halved = level.resampling.output(size);
      addConvolution(graph, x, size, level.resampling, memory.scratch(), {},
                     index + 1 < kSmallest ? startOf(index + 1, halved) : smallest.x);
      size = halved;
    }
    run(graph);
  }
  CommandGraph graph;
  for (const ResidualBlock &block : levels_[kSmallest].blocks) smallest.add(graph, block);
  smallest.runMiddle(std::move(graph), middle_, run);
  CommandGraph last;
  addConvolution(last, smallest.x, size, output_, smallest.scratch, {}, {smallest.hidden.values, {}});
  run(last);

  const auto *made = static_cast<const float *>(smallest.hidden.values.contents());
  const uint32_t channels = statistics_.channels(), down = height / statistics_.placePixels(),
                 across = width / statistics_.placePixels();
  const uint64_t places = uint64_t{down} * across;
  std::vector<float> latent(places * channels);
  eachValue(down, across, statistics_, [&](uint64_t ours, uint64_t theirs) {
    const uint64_t channel = ours % channels;
    latent[channel * places + ours / channels] =
        (made[theirs] - statistics_.means[channel]) / statistics_.deviations[channel];
  });
  if (finished) finished(1);
  return latent;
}

} // namespace splash::diffusion

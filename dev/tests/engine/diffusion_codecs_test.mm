// The codecs of pixels (diffusion/PixelEncoder.hpp, RgbaCodec.hpp, FluxCodec.hpp,
// Autoencoder.hpp) from synthetic checkpoints of narrow models, against fp64
// references of their definitions. MiniMax's pixel decoders have a test of their
// own, diffusion_pixels_test.mm, and so have the sound's codecs,
// diffusion_sound_test.mm.
//
// - a picture: every level of the encoder on one small tile, its last
//   convolution followed by the map to moments, and the latent drawn from
//   those and normalized; and the smallest picture, through a last level much
//   wider than the first;
// - a video: two clips, whose frames see those before them in their own;
// - tiles: a picture or a video of several has its tiles' own moments, each
//   faded in over the one above it and the one to its left;
// - what a request gives (diffusion/Generator.hpp): the latents of a picture, a
//   video with its sound, a sound alone and a keyframe, in this order, each as
//   its encoder makes it, and the progress over their parts;
// - a convolution of every kind: of images as they are, with each pixel
//   normalized and with groups of channels, each edge and resampling, taps of
//   one and three, outputs that fill a tile of either width and that do not,
//   added to an image or not, over images of any size and of values past fp16,
//   fp32 or fp16 with lines apart, all at once or some lines at a time;
// - the attention of an image's places, more than are scored at a time, and
//   their shares by scores as large as a picture's reach;
// - transparent pictures: every level of the encoder and of the decoder, whole
//   and in bands, equal and unequal, with shortcuts as the release builds
//   them, and the colors alone of a picture that is opaque but for a pixel here
//   and there;
// - FLUX.1's and FLUX.2's pictures: both codecs of both, by the names of the
//   release and of diffusers, with FLUX.2's maps by themselves and within the
//   codecs, over images of several ranges of lines and of one, whose levels keep
//   their channels, halve or double them; and a file that lacks a map or has a
//   tensor that nothing reads is refused;
// - the same as ComfyUI has them (diffusion/Autoencoder.hpp): its axes, ranges
//   and statistics, pictures whose latents have odd sides, videos that are cut or
//   filled up, a latent that is the mean and one that is drawn;
// - inputs and tensors of other shapes are refused.
//
//   diffusion-codecs METALLIB
#include "DiffusionSounds.hpp"
#include "ParallelFor.hpp"
#include "TestFiles.hpp"
#include "diffusion/Autoencoder.hpp"
#include "diffusion/Convolution.hpp"
#include "diffusion/FluxCodec.hpp"
#include "diffusion/Generator.hpp"
#include "diffusion/ImageAttention.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/Noise.hpp"
#include "diffusion/RgbaCodec.hpp"
#include "diffusion/TiledEncoder.hpp"
#include "model/SsdReaders.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace splash::diffusion;
using namespace splash::test;
using splash::metal::MetalBackend;

// An encoder of levels of 128 channels, the last of `widest`.
Model pictureModel(uint64_t widest) {
  Model model("F16");
  const auto convolution = [&](const std::string &name, uint64_t outputs, uint64_t inputs, uint64_t side) {
    model.convolution(name, {outputs, inputs, side, side, side}, 2 * inputs * side * side);
  };
  const auto norm = [&](const std::string &name, uint64_t channels) {
    model.add(name + ".weight", {channels}, 0.2, 1.0);
    model.add(name + ".bias", {channels}, 0.2);
  };
  convolution("encoder.conv_in", 128, 3, 3);
  for (int level = 0; level < 6; ++level) {
    const uint64_t width = level < 5 ? 128 : widest;
    const std::string name = "encoder.down." + std::to_string(level) + ".";
    for (int block = 0; block < 2; ++block) {
      const uint64_t inputs = block ? width : 128;
      const std::string prefix = name + "block." + std::to_string(block) + ".";
      norm(prefix + "norm1", inputs);
      convolution(prefix + "conv1", width, inputs, 3);
      norm(prefix + "norm2", width);
      convolution(prefix + "conv2", width, width, 3);
      if (inputs != width) convolution(prefix + "nin_shortcut", width, inputs, 1);
    }
    if (level < 4) convolution(name + "downsample.conv", width, width, 3);
  }
  norm("encoder.norm_out", widest);
  convolution("encoder.conv_out", 48, widest, 3);
  convolution("quant_conv", 48, 48, 1);
  // Of the decoder what tells whose it is, and that it is one of videos.
  model.add("decoder.transformer_blocks.0.scale1", {8}, 1.0);
  model.add("decoder.proj_out.weight", {4 * 768, 8}, 1.0);
  return model;
}

using Frames = std::vector<Image>;

// The latent [channel][frame][row][column] of a normal distribution's moments,
// as the encoder draws it, or their means.
std::vector<double> drawn(const Frames &moments, bool draws = true) {
  const size_t plane = size_t(moments[0].height) * moments[0].width, frames = moments.size();
  std::vector<float> normal(kLatentChannels * frames * plane);
  if (draws) Noise(42).draw(normal);
  std::vector<double> latent(normal.begin(), normal.end());
  for (size_t i = 0; i < latent.size(); ++i) {
    const size_t channel = i / (frames * plane), frame = i / plane % frames, place = i % plane;
    const double *mean = &moments[frame].values[channel * plane + place];
    latent[i] = (*mean + std::exp(0.5 * std::clamp(mean[kLatentChannels * plane], -30.0, 20.0)) * latent[i] -
                 kLatentMeans[channel]) /
                kLatentDeviations[channel];
  }
  return latent;
}

// The moments of a clip, the frames of `picture` from `first` to `end`.
Frames clipReference(Model &model, const Picture &picture, size_t first, size_t end) {
  const auto convolution = [&](const std::string &name, const Frames &frames, int stride = 1, int timeStride = 1) {
    const Tensor &weight = model[name + ".weight"];
    const int taps = int(weight.shape[2]);
    Frames output;
    for (int last = 0; last < int(frames.size()); last += timeStride)
      for (int back = 0; back < std::min(last + 1, taps); ++back) {
        const Image &x = frames[size_t(last - back)];
        Image image = convolve(x, weight, back ? nullptr : &model[name + ".bias"], x.height / stride,
                               x.width / stride, stride, 1, stride == 1 && taps == 3, mirrored(x), taps - 1 - back);
        if (back) add(output.back(), image);
        else output.push_back(std::move(image));
      }
    return output;
  };
  const auto norm = [&](const std::string &name, Frames frames) {
    for (Image &x : frames)
      x = normalizedGroups(std::move(x), model[name + ".weight"].values, model[name + ".bias"].values);
    return frames;
  };
  constexpr double means[] = {0.485, 0.456, 0.406}, deviations[] = {0.229, 0.224, 0.225};
  Frames x(end - first, Image{3, int(picture.height), int(picture.width)});
  for (size_t frame = first; frame < end; ++frame)
    for (size_t i = 0; i < x[0].values.size(); ++i) {
      const size_t pixels = size_t(picture.height) * picture.width, color = i / pixels;
      x[frame - first].values[i] =
          (picture.pixels[(frame * pixels + i % pixels) * 3 + color] / 255.0 - means[color]) / deviations[color];
    }
  x = convolution("encoder.conv_in", x);
  for (int level = 0; level < 6; ++level) {
    const std::string name = "encoder.down." + std::to_string(level) + ".";
    for (int block = 0; block < 2; ++block) {
      const std::string prefix = name + "block." + std::to_string(block) + ".";
      const Frames h = convolution(prefix + "conv2",
                                   norm(prefix + "norm2", convolution(prefix + "conv1", norm(prefix + "norm1", x))));
      if (h[0].channels != x[0].channels) x = convolution(prefix + "nin_shortcut", x);
      for (size_t frame = 0; frame < x.size(); ++frame) add(x[frame], h[frame]);
    }
    if (level < 4) x = convolution(name + "downsample.conv", x, 2, level == 1 || level == 2 ? 2 : 1);
  }
  return convolution("quant_conv", convolution("encoder.conv_out", norm("encoder.norm_out", x)));
}

std::vector<double> pictureReference(Model &model, const Picture &picture, bool draws = true) {
  Frames moments;
  for (size_t first = 0; first < picture.frames; first += 17)
    std::ranges::move(clipReference(model, picture, first, std::min<size_t>(first + 17, picture.frames)),
                      std::back_inserter(moments));
  return drawn(moments, draws);
}

Picture noise(uint32_t width, uint32_t height, uint32_t frames = 1) {
  Picture picture{width, height, std::vector<uint8_t>(size_t{3} * width * height * frames), frames};
  for (uint8_t &value : picture.pixels) value = uint8_t(rng());
  return picture;
}

// What a picture or a video of several tiles has to encode to: `model`'s
// moments of each tile by itself, blended, and drawn from.
class Tiles final {
public:
  Tiles(MetalBackend &backend, const Model &model)
      : means_(moments(backend, model, 0)), variances_(moments(backend, model, kLatentChannels)) {}

  [[nodiscard]] std::vector<double> latent(const Picture &picture, const std::vector<int> &tops,
                                           const std::vector<int> &lefts) const {
    const int height = int(picture.height) / 16, width = int(picture.width) / 16;
    const int rows = std::min(height, 16), columns = std::min(width, 16);
    std::vector<std::vector<float>> tiles;
    for (const int top : tops)
      for (const int left : lefts) {
        Picture tile{uint32_t(columns) * 16, uint32_t(rows) * 16, {}, picture.frames};
        for (size_t frame = 0; frame < picture.frames; ++frame)
          for (uint32_t row = 0; row < tile.height; ++row) {
            const size_t line = frame * picture.height + top * 16 + row;
            const uint8_t *from = &picture.pixels[3 * (line * picture.width + left * 16)];
            tile.pixels.insert(tile.pixels.end(), from, from + 3 * tile.width);
          }
        tiles.push_back(means_.encode(tile));
        std::ranges::copy(variances_.encode(tile), std::back_inserter(tiles.back()));
      }
    // The last tile over a place, and its share of it with the one before.
    const auto last = [](const std::vector<int> &starts, int size, int place) {
      int tile = int(starts.size()) - 1;
      while (starts[tile] > place) --tile;
      const double overlap = tile ? starts[tile - 1] + size - starts[tile] : 0.0;
      return std::pair(tile, place - starts[tile] < overlap ? (place - starts[tile]) / overlap : 1.0);
    };
    const size_t frames = tiles[0].size() / (size_t(2 * kLatentChannels) * rows * columns);
    Frames blended(frames, Image{int(2 * kLatentChannels), height, width});
    for (int moment = 0; moment < int(2 * kLatentChannels); ++moment)
      for (size_t frame = 0; frame < frames; ++frame)
        for (int row = 0; row < height; ++row)
          for (int column = 0; column < width; ++column) {
            const auto [i, down] = last(tops, rows, row);
            const auto [j, right] = last(lefts, columns, column);
            const auto value = [&](int up, int across) {
              return double(tiles[size_t(up) * lefts.size() + across]
                                 [((moment * frames + frame) * rows + row - tops[up]) * columns + column -
                                  lefts[across]]);
            };
            double sum = value(i, j);
            if (down < 1.0) sum = sum * down + value(i - 1, j) * (1.0 - down);
            if (right < 1.0) sum = sum * right + value(i, j - 1) * (1.0 - right);
            const int channel = moment % int(kLatentChannels);
            blended[frame].at(moment, row, column) = sum * kLatentDeviations[channel] + kLatentMeans[channel];
          }
    return drawn(blended);
  }

private:
  // An encoder whose latents are the moments of `model` from `first` on,
  // normalized: without a variance none of them is drawn.
  static TiledEncoder moments(MetalBackend &backend, Model model, size_t first) {
    std::vector<double> &weight = model["quant_conv.weight"].values, &bias = model["quant_conv.bias"].values;
    std::copy_n(weight.begin() + ptrdiff_t(first * 48), kLatentChannels * 48, weight.begin());
    std::copy_n(bias.begin() + ptrdiff_t(first), kLatentChannels, bias.begin());
    std::fill(weight.begin() + kLatentChannels * 48, weight.end(), 0.0);
    std::fill(bias.begin() + kLatentChannels, bias.end(), -1000.0);
    const TemporaryDirectory directory("diffusion-pictures-moments");
    return {backend, model.write(directory.path())};
  }

  TiledEncoder means_, variances_;
};

void testPictures(MetalBackend &backend) {
  const TemporaryDirectory directory("diffusion-pictures");
  Model model = pictureModel(256);
  const std::unique_ptr<const PixelEncoder> encoder = PixelEncoder::load(backend, model.write(directory.path()));
  const Picture small = noise(96, 32), video = noise(32, 32, 22);
  requireClose(encoder->encode(small), pictureReference(model, small), 2e-3, "a picture's latent");
  requireClose(encoder->encode(video), pictureReference(model, video), 2e-3, "a video's latent");
  {
    const TemporaryDirectory other("diffusion-pictures-wide");
    Model wide = pictureModel(1024);
    const Picture smallest = noise(32, 32);
    requireClose(TiledEncoder(backend, wide.write(other.path())).encode(smallest), pictureReference(wide, smallest),
                 2e-3, "the latent of the smallest picture by a wide model");
  }

  // Four tiles down and two across, whose overlaps share what the tiles cover
  // more than they have to, the first of them the odd one; and a video whose
  // tiles go side by side in its second clip alone.
  const Tiles tiles(backend, model);
  const Picture large = noise(24 * 16, 42 * 16), wide = noise(18 * 16, 2 * 16, 19);
  requireClose(encoder->encode(large), tiles.latent(large, {0, 8, 17, 26}, {0, 8}), 1e-6,
               "the latent of a picture of several tiles");
  std::vector<uint32_t> finished;
  requireClose(encoder->encode(wide, [&](uint32_t count) { finished.push_back(count); }),
               tiles.latent(wide, {0}, {0, 2}), 1e-6, "the latent of a video of several tiles");
  require(finished == std::vector<uint32_t>{1, 1, 2} && encoder->parts(wide) == 4,
          "a video of two clips of two tiles was not heard of as it was encoded");
  rejects([&] { (void)encoder->encode(wide, [](uint32_t) { throw std::runtime_error("given up"); }); }, "given up",
          "a video's encoding was not given up");

  rejects([&] { (void)encoder->encode(noise(96, 40)); }, "multiples of 16", "a picture of 40 rows was encoded");
  const TemporaryDirectory other("diffusion-pictures-shape"), pruned("diffusion-pictures-pruned");
  Model fewer = model;
  fewer.drop("encoder.down.2.block.0.conv1.weight");
  rejects([&] { (void)TiledEncoder(backend, fewer.write(pruned.path())); }, "after one without its convolutions",
          "an encoder that lacks a block was loaded without the one after it");
  model.add("encoder.down.2.block.1.conv2.weight", {128, 64, 3, 3, 3}, 1.0);
  rejects([&] { (void)TiledEncoder(backend, model.write(other.path())); }, "encoder.down.2.block.1.conv2.weight",
          "a convolution of another width was loaded");
}

void testGiven(MetalBackend &backend) {
  const TemporaryDirectory directory("diffusion-given");
  const auto pixels = PixelEncoder::load(backend, pictureModel(128).write(directory.path() / "pixels"));
  const AudioEncoder sound(soundEncoderModel().write(directory.path() / "audio"));
  const auto samples = [](size_t count) {
    std::normal_distribution<float> normal(0.0f, 0.3f);
    std::vector<float> result(count);
    for (float &sample : result) sample = normal(rng);
    return result;
  };
  const Picture picture = noise(64, 32), video = noise(32, 32, 5), keyframe = noise(32, 64);
  const std::vector<float> beside = samples(3000), alone = samples(1400);
  const std::vector<Given> expected{
      {{{.frames = 1, .height = 2, .width = 4}, pixels->encode(picture), {}}, {}},
      {{{.frames = 2, .height = 2, .width = 2, .audio = 2}, pixels->encode(video), sound.encode(beside)}, {}},
      {{{.audio = 1}, {}, sound.encode(alone)}, {}},
      {{{.frames = 1, .height = 4, .width = 2}, pixels->encode(keyframe), {}}, 4}};

  Request request{.keyframes = {{4, keyframe}},
                  .references = {{picture, {}}, {video, beside}, {{.frames = 0}, alone}}};
  std::vector<uint32_t> finished;
  const std::vector<Given> given =
      encodeGiven(backend, directory.path(), request, [&](Stage stage, uint32_t done, uint32_t total) {
        require(stage == Stage::Text && total == 5, "the progress over what is given is of another stage or total");
        finished.push_back(done);
      });
  require(finished == std::vector<uint32_t>{0, 1, 2, 3, 4, 5}, "the progress did not count what is given by its parts");
  require(given.size() == expected.size(), "not all that is given was encoded");
  for (size_t i = 0; i < given.size(); ++i) {
    const auto &[latent, frame] = given[i];
    const auto &[size, frames, audio] = expected[i].latent;
    require(latent.size.frames == size.frames && latent.size.height == size.height &&
                latent.size.width == size.width && latent.size.audio == size.audio && latent.video == frames &&
                latent.audio == audio && frame == expected[i].keyframe,
            "what is given in place " + std::to_string(i) + " has another latent than its encoder makes");
  }
}

// What a convolution of images is made of.
struct Case final {
  int inputs, outputs, taps, height, width;
  Norm::Kind norm = Norm::Kind::None;
  Edge edge = Edge::Zero;
  Resampling resampling = Resampling::None;
  bool adds = false;
  double size = 1.0;  // of the images' values
  // Whether the images are fp16 with lines twice as far apart, and the points
  // of a few lines at a time; and whether the output's groups are summed.
  bool halves = false, ranged = false, summed = false;
};

// silu(x scale) of x with every pixel divided by the root of the sum of its
// squares.
Image normalized(Image x, const std::vector<double> &gamma, bool activates = true) {
  for (int y = 0; y < x.height; ++y)
    for (int column = 0; column < x.width; ++column) {
      double squares = 0.0;
      for (int i = 0; i < x.channels; ++i) squares += std::pow(x.at(i, y, column), 2.0);
      const double scale = std::sqrt(double(x.channels)) / std::max(std::sqrt(squares), 1e-12);
      for (int i = 0; i < x.channels; ++i) {
        double &value = x.at(i, y, column);
        value *= scale * gamma[size_t(i)];
        if (activates) value /= 1.0 + std::exp(-value);
      }
    }
  return x;
}

constexpr auto kZeros = [](int, int, int) { return 0.0; };

void testConvolution(MetalBackend &backend, const Case &c) {
  const std::string what = "a convolution of " + std::to_string(c.inputs) + " to " + std::to_string(c.outputs) +
                           " channels over " + std::to_string(c.width) + " x " + std::to_string(c.height);
  Model model("F32");
  model.convolution("conv", {uint64_t(c.outputs), uint64_t(c.inputs), 1, uint64_t(c.taps), uint64_t(c.taps)},
                    uint64_t(c.inputs * c.taps * c.taps));
  model.add("norm.gamma", {uint64_t(c.inputs), 1, 1, 1}, 0.2, 1.0);
  model.add("norm.weight", {uint64_t(c.inputs)}, 0.2, 1.0);
  model.add("norm.bias", {uint64_t(c.inputs)}, 0.5);
  const bool byPixel = c.norm == Norm::Kind::Pixels, grouped = c.norm == Norm::Kind::Groups;
  const TemporaryDirectory directory("diffusion-convolution");
  const SafetensorsCheckpoint checkpoint = model.write(directory.path());
  Convolution convolution = makeConvolution(
      backend, loadTensor(checkpoint, "conv.weight", {0, 0, 0, 0, 0}), loadTensor(checkpoint, "conv.bias", {0}),
      byPixel   ? loadPixelNorm(backend, checkpoint, "norm", uint32_t(c.inputs))
      : grouped ? loadGroupNorm(backend, checkpoint, "norm", uint32_t(c.inputs))
                : Norm{},
      c.edge);
  convolution.resampling = c.resampling;

  // The first pixel holds nothing, and one channel of the last most of what it has.
  std::normal_distribution<double> normal(0.0, c.size);
  Image x{c.inputs, c.height, c.width};
  for (double &value : x.values) value = float(normal(rng));
  for (int i = 0; i < c.inputs; ++i) x.at(i, 0, 0) = 0.0;
  x.at(c.inputs - 1, c.height - 1, c.width - 1) *= 1000.0;
  const ImageSize size{1, 1, uint32_t(c.height), uint32_t(c.width)}, result = convolution.output(size);
  Image addend{c.outputs, int(result.height), int(result.width)};
  if (c.adds)
    for (double &value : addend.values) value = float(normal(rng));

  // From and to images [row][column][channel].
  const auto stored = [&](const Image &image, bool halves) {
    const uint32_t line = uint32_t(image.width * image.channels) * (halves ? 2 : 1);
    Images images{backend.allocateBuffer(uint64_t(line) * image.height * sizeof(float),
                                         splash::metal::BufferStorage::Shared, "test image"),
                  {}, line, halves};
    for (int row = 0; row < image.height; ++row)
      for (int column = 0; column < image.width; ++column)
        for (int i = 0; i < image.channels; ++i) {
          const size_t to = size_t(row) * line + size_t(column) * image.channels + i;
          const auto value = float(image.at(i, row, column));
          if (halves) static_cast<__fp16 *>(images.values.contents())[to] = __fp16(value * DIFFUSION_IMAGE_SCALE);
          else static_cast<float *>(images.values.contents())[to] = value;
        }
    return images;
  };
  Images output = stored(addend, c.halves);
  if (c.summed)
    output.statistics = backend.allocateBuffer(2 * DIFFUSION_IMAGE_GROUPS * sizeof(float),
                                               splash::metal::BufferStorage::Shared, "test statistics");
  Images images = stored(x, c.halves);
  const ImageSize taken = c.resampling == Resampling::Doubled ? result : size;
  const ConvolutionScratch scratch =
      allocateScratch(backend, taken, uint32_t(std::max({c.inputs, c.outputs, 128})), c.ranged ? 0 : UINT64_MAX);
  splash::metal::CommandGraph graph;
  if (grouped) {
    // Of the values themselves, which an fp16 image rounds.
    Images whole = stored(x, false);
    whole.line = 0;
    whole.statistics = images.statistics = allocateImages(backend, size, uint32_t(c.inputs)).statistics;
    addStatistics(graph, whole, size, uint32_t(c.inputs), scratch);
  }
  addConvolution(graph, images, size, convolution, scratch, c.adds ? output.values : splash::metal::MetalBuffer(),
                 output);
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());

  if (byPixel) x = normalized(std::move(x), model["norm.gamma"].values);
  if (grouped) x = normalizedGroups(std::move(x), model["norm.weight"].values, model["norm.bias"].values);
  if (c.resampling == Resampling::Doubled) x = doubled(x);
  const int stride = c.resampling == Resampling::Halved ? 2 : 1;
  Image expected = convolve(x, model["conv.weight"], &model["conv.bias"], addend.height, addend.width, stride, 1,
                            c.taps == 3 && stride == 1, c.edge == Edge::Zero ? std::function(kZeros) : mirrored(x));
  add(expected, addend);
  std::vector<double> rows;
  std::vector<float> made;
  for (int row = 0; row < expected.height; ++row)
    for (int column = 0; column < expected.width; ++column)
      for (int i = 0; i < expected.channels; ++i) {
        const size_t from = size_t(row) * output.line + size_t(column) * expected.channels + i;
        rows.push_back(expected.at(i, row, column));
        made.push_back(c.halves ? static_cast<const __fp16 *>(output.values.contents())[from] / DIFFUSION_IMAGE_SCALE
                                : static_cast<const float *>(output.values.contents())[from]);
      }
  requireClose(made, rows, 2e-3, what);
  if (!c.summed) return;
  std::vector<double> statistics;
  const size_t group = expected.values.size() / DIFFUSION_IMAGE_GROUPS;
  for (auto first = expected.values.begin(); first != expected.values.end(); first += ptrdiff_t(group)) {
    const double mean = std::accumulate(first, first + ptrdiff_t(group), 0.0) / double(group);
    double square = 0.0;
    std::for_each(first, first + ptrdiff_t(group), [&](double value) { square += std::pow(value - mean, 2.0); });
    statistics.push_back(mean);
    statistics.push_back(1.0 / std::sqrt(square / double(group) + 1e-6));
  }
  const auto *found = static_cast<const float *>(output.statistics.contents());
  requireClose(std::vector<float>(found, found + statistics.size()), statistics, 2e-3, "what normalizes " + what);
}

void testConvolutions(MetalBackend &backend) {
  constexpr Norm::Kind none = Norm::Kind::None, pixels = Norm::Kind::Pixels, groups = Norm::Kind::Groups;
  for (const Case &c : std::initializer_list<Case>{
           {4, 96, 3, 32, 40},
           {144, 144, 3, 20, 36, pixels, Edge::Zero, Resampling::None, true},
           {144, 4, 3, 6, 34, pixels},
           {288, 144, 1, 10, 18},
           {64, 288, 3, 14, 6, none, Edge::Zero, Resampling::Doubled, true, 3e3},
           {32, 576, 3, 2, 2, pixels, Edge::Mirrored},
           {1152, 128, 3, 8, 10, pixels, Edge::Zero, Resampling::None, true},
           {1152, 144, 3, 6, 6, none, Edge::Mirrored, Resampling::Doubled},
           {96, 128, 3, 18, 26, none, Edge::Zero, Resampling::Halved, true},
           {128, 144, 3, 10, 12, pixels, Edge::Mirrored, Resampling::Halved},
           {128, 128, 3, 40, 22, groups, Edge::Mirrored},
           {256, 128, 3, 44, 30, groups, Edge::Zero, Resampling::None, true, 3.0, true, true},
           {256, 128, 1, 38, 14, none, Edge::Zero, Resampling::None, false, 3.0, true, true},
           {128, 256, 3, 22, 18, none, Edge::Zero, Resampling::Doubled, false, 3e3, true, true},
           {128, 128, 3, 72, 26, none, Edge::Zero, Resampling::Halved, false, 3.0, true, true},
           {128, 256, 3, 44, 30, groups, Edge::Zero, Resampling::None, true, 3.0, false, false, true},
           {256, 128, 3, 44, 30, groups, Edge::Zero, Resampling::None, true, 3.0, true, true, true},
           {256, 256, 3, 22, 14, none, Edge::Zero, Resampling::Doubled, false, 3.0, true, true, true},
           {128, 128, 3, 72, 26, none, Edge::Zero, Resampling::Halved, false, 3.0, true, true, true}})
    testConvolution(backend, c);
}

// softmax(q k^T / sqrt(channels)) v of [q | k | v].
Image attendedBy(const Image &projected) {
  const size_t channels = size_t(projected.channels) / 3, places = projected.values.size() / channels / 3;
  Image sums{int(channels), projected.height, projected.width};
  splash::parallelFor(places, [&](size_t row, unsigned) {
    std::vector<double> shares(places);
    double total = 0.0;
    for (size_t place = 0; place < places; ++place) {
      double score = 0.0;
      for (size_t i = 0; i < channels; ++i)
        score += projected.values[i * places + row] * projected.values[(channels + i) * places + place];
      total += shares[place] = std::exp(score / std::sqrt(double(channels)));
    }
    for (size_t i = 0; i < channels; ++i) {
      double sum = 0.0;
      for (size_t place = 0; place < places; ++place)
        sum += shares[place] / total * projected.values[(2 * channels + i) * places + place];
      sums.values[i * places + row] = sum;
    }
  });
  return sums;
}

// The map of a module over an image's places.
Image mapped(Model &model, const std::string &module, const Image &x) {
  Tensor weight = model[module + ".weight"];
  weight.shape.resize(4, 1);
  return convolve(x, weight, &model[module + ".bias"], x.height, x.width, 1, 1, 0, kZeros);
}

// The attention of a module `name`: x + out(softmax(q k^T / sqrt(channels)) v).
Image attended(Model &model, const std::string &name, const Image &x) {
  Image result = mapped(
      model, name + ".proj",
      attendedBy(mapped(model, name + ".to_qkv", normalized(x, model[name + ".norm.gamma"].values, false))));
  add(result, x);
  return result;
}

void addAttention(Model &model, const std::string &name, uint64_t channels) {
  model.add(name + ".norm.gamma", {channels, 1, 1}, 0.2, 1.0);
  model.convolution(name + ".to_qkv", {3 * channels, channels, 1, 1}, channels);
  model.convolution(name + ".proj", {channels, channels, 1, 1}, channels);
}

// The shares of rows of places by scores up to `most`, scaled, that lie as close
// together as fp32 tells them apart there.
void testShares(MetalBackend &backend) {
  constexpr uint32_t kRows = 64, kPlaces = 1000, kStride = 1024;
  constexpr float kScale = 0.03f;
  for (const double most : {8.0, 3e4, 3e7}) {
    const auto allocate = [&](uint64_t bytes) {
      return backend.allocateBuffer(bytes, splash::metal::BufferStorage::Shared, "test shares");
    };
    const splash::metal::MetalBuffer scores = allocate(kRows * kStride * sizeof(float)),
                                     shares = allocate(kRows * kStride * 2);
    auto *score = static_cast<float *>(scores.contents());
    std::uniform_real_distribution<double> below(0.0, 12.0), greatest(0.5 * most, most);
    for (uint32_t row = 0; row < kRows; ++row) {
      const double top = greatest(rng);
      // What lies past the places is to have no share.
      for (uint32_t place = 0; place < kStride; ++place)
        score[row * kStride + place] = float((top - (place < kPlaces ? below(rng) : -100.0)) / kScale);
    }
    splash::metal::CommandGraph graph;
    graph.add("diffusion_shares", {scores, shares}, DiffusionSharesParams{kPlaces, kStride, kScale}, {kRows, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const auto *share = static_cast<const __bf16 *>(shares.contents());
    double furthest = 0.0;
    for (uint32_t row = 0; row < kRows; ++row) {
      const float *of = score + row * kStride;
      const double high = *std::max_element(of, of + kPlaces);
      double total = 0.0;
      for (uint32_t place = 0; place < kPlaces; ++place) total += std::exp((of[place] - high) * double(kScale));
      for (uint32_t place = 0; place < kStride; ++place) {
        const double expected = place < kPlaces ? std::exp((of[place] - high) * double(kScale)) / total : 0.0,
                     found = float(share[row * kStride + place]);
        require(place < kPlaces || found == 0.0, "a place past an image's has a share");
        if (expected > 0.0) furthest = std::max(furthest, std::abs(found / expected - 1.0));
      }
    }
    std::printf("shares by scores up to %g: off by %.4f of one at most\n", most, furthest);
    require(furthest < 0.01, "the shares of an image's places are wrong by scores up to " + std::to_string(most));
  }
}

void testAttention(MetalBackend &backend) {
  constexpr int channels = 128;
  Model model("F32");
  addAttention(model, "attention", channels);
  const TemporaryDirectory directory("diffusion-attention");
  const ImageAttention attention(backend, model.write(directory.path()),
                                 {.norm = "attention.norm",
                                  .queries = {"attention.to_qkv", 0, channels},
                                  .keys = {"attention.to_qkv", channels, channels},
                                  .values = {"attention.to_qkv", 2 * channels, channels},
                                  .output = {"attention.proj", 0, channels}});
  for (const auto &[height, width] : {std::pair(2, 2), {10, 14}, {25, 42}}) {
    Image x{channels, height, width};
    std::normal_distribution<double> normal;
    for (double &value : x.values) value = float(normal(rng));
    const splash::metal::MetalBuffer image =
        backend.allocateBuffer(x.values.size() * sizeof(float), splash::metal::BufferStorage::Shared, "test image");
    const size_t places = x.values.size() / channels;
    auto *values = static_cast<float *>(image.contents());
    for (size_t i = 0; i < x.values.size(); ++i) values[i % places * channels + i / places] = float(x.values[i]);
    splash::metal::CommandGraph graph;
    attention.add(graph, {image, {}}, uint32_t(places));
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    std::vector<float> turned(x.values.size());
    for (size_t i = 0; i < turned.size(); ++i) turned[i] = values[i % places * channels + i / places];
    // Its queries, keys and shares are bf16.
    requireClose(turned, attended(model, "attention", x).values, 4e-3,
                 "the attention of " + std::to_string(places) + " places");
  }
}

// The codec of transparent pictures in miniature: its levels' widths are the
// release's by a ninth and a sixth, so that their shortcuts are its own.
constexpr int kDecoderWidths[] = {128, 128, 128, 64, 32, 16}, kEncoderWidths[] = {16, 16, 32, 64, 128, 128};
// Whether a level of the release halves or doubles a video's frames too.
bool overTime(bool decodes, int level) { return decodes ? level < 3 : level > 0 && level < 4; }

Model rgbaModel() {
  Model model("F16");
  const auto convolution = [&](const std::string &name, int outputs, int inputs, uint64_t taps) {
    model.convolution(name, {uint64_t(outputs), uint64_t(inputs), 1, taps, taps}, 2 * uint64_t(inputs) * taps * taps);
  };
  const auto block = [&](const std::string &name, int inputs, int outputs) {
    model.add(name + ".residual.0.gamma", {uint64_t(inputs), 1, 1, 1}, 0.2, 1.0);
    convolution(name + ".residual.2", outputs, inputs, 3);
    model.add(name + ".residual.3.gamma", {uint64_t(outputs), 1, 1, 1}, 0.2, 1.0);
    convolution(name + ".residual.6", outputs, outputs, 3);
    if (inputs != outputs) convolution(name + ".shortcut", outputs, inputs, 1);
  };
  for (const bool decodes : {false, true}) {
    const std::string codec = decodes ? "decoder" : "encoder";
    const int *widths = decodes ? kDecoderWidths : kEncoderWidths;
    const int middle = decodes ? widths[0] : widths[5], ends = decodes ? 4 : 128;
    convolution(codec + ".conv1", widths[0], decodes ? 64 : 4, 3);
    for (int level = 0; level < 5; ++level) {
      const std::string part = decodes ? "upsamples." : "downsamples.",
                        name = codec + "." + part + std::to_string(level) + "." + part;
      const int blocks = decodes ? 3 : 2;
      for (int i = 0; i < blocks; ++i)
        block(name + std::to_string(i), widths[i ? level + 1 : level], widths[level + 1]);
      if (level == 4) continue;
      const uint64_t width = uint64_t(widths[level + 1]);
      model.convolution(name + std::to_string(blocks) + ".resample.1", {width, width, 3, 3}, 18 * width);
      if (overTime(decodes, level)) convolution(name + std::to_string(blocks) + ".time_conv", 2, 2, 1);
    }
    block(codec + ".middle.0", middle, middle);
    addAttention(model, codec + ".middle.1", uint64_t(middle));
    block(codec + ".middle.2", middle, middle);
    model.add(codec + ".head.0.gamma", {uint64_t(widths[5]), 1, 1, 1}, 0.2, 1.0);
    convolution(codec + ".head.2", ends, widths[5], 3);
  }
  convolution("conv1", 128, 128, 1);
  convolution("conv2", 64, 64, 1);
  // Colors of every value, few of them past the ends, and an alpha of both.
  for (double &value : model["decoder.head.2.weight"].values) value *= 0.5;
  return model;
}

Image rgbaConvolution(Model &model, const std::string &name, const Image &x) {
  const Tensor &weight = model[name + ".weight"];
  return convolve(x, weight, &model[name + ".bias"], x.height, x.width, 1, 1, weight.shape.back() == 3, kZeros);
}
Image rgbaBlock(Model &model, const std::string &name, const Image &x) {
  const auto step = [&](const char *norm, const char *convolution, const Image &input) {
    return rgbaConvolution(model, name + convolution, normalized(input, model[name + norm].values));
  };
  Image y = step(".residual.3.gamma", ".residual.6", step(".residual.0.gamma", ".residual.2", x));
  add(y, y.channels == x.channels ? x : rgbaConvolution(model, name + ".shortcut", x));
  return y;
}
Image rgbaMiddle(Model &model, const std::string &codec, const Image &x) {
  return rgbaBlock(model, codec + ".middle.2",
                   attended(model, codec + ".middle.1", rgbaBlock(model, codec + ".middle.0", x)));
}

// The pixels from -1 to 1, not cut off there, of a normalized latent.
Image rgbaDecoded(Model &model, Image latent) {
  for (size_t i = 0; i < latent.values.size(); ++i) {
    const size_t channel = i / (latent.values.size() / 64);
    latent.values[i] = latent.values[i] * kRgbaLatentDeviations[channel] + kRgbaLatentMeans[channel];
  }
  const Image mapped = rgbaConvolution(model, "conv2", latent);
  Image x = rgbaMiddle(model, "decoder", rgbaConvolution(model, "decoder.conv1", mapped));
  for (int level = 0; level < 5; ++level) {
    const std::string name = "decoder.upsamples." + std::to_string(level) + ".upsamples.";
    const Image start = x;
    for (int i = 0; i < 3; ++i) x = rgbaBlock(model, name + std::to_string(i), x);
    if (level == 4) break;
    x = rgbaConvolution(model, name + "3.resample.1", doubled(x));
    // Each channel repeated, then dealt out over the output's channels, frames, rows and columns; a picture has the
    // last frame.
    const int frames = overTime(true, level) ? 2 : 1, repeats = x.channels * frames * 4 / start.channels;
    for (int i = 0; i < x.channels; ++i)
      for (int row = 0; row < x.height; ++row)
        for (int column = 0; column < x.width; ++column) {
          const int dealt = ((i * frames + frames - 1) * 2 + row % 2) * 2 + column % 2;
          x.at(i, row, column) += start.at(dealt / repeats, row / 2, column / 2);
        }
  }
  return rgbaConvolution(model, "decoder.head.2", normalized(x, model["decoder.head.0.gamma"].values));
}

Image rgbaEncoded(Model &model, const Picture &picture) {
  Image x{4, int(picture.height), int(picture.width)};
  const size_t pixels = size_t(picture.width) * picture.height;
  for (size_t i = 0; i < x.values.size(); ++i)
    x.values[i] = picture.pixels[i % pixels * 4 + i / pixels] / 255.0 * 2.0 - 1.0;
  x = rgbaConvolution(model, "encoder.conv1", x);
  for (int level = 0; level < 5; ++level) {
    const std::string name = "encoder.downsamples." + std::to_string(level) + ".downsamples.";
    const Image start = x;
    for (int i = 0; i < 2; ++i) x = rgbaBlock(model, name + std::to_string(i), x);
    if (level < 4)
      x = convolve(x, model[name + "2.resample.1.weight"], &model[name + "2.resample.1.bias"], x.height / 2,
                   x.width / 2, 2, 1, 0, kZeros);
    // Channels, frames, rows and columns laid side by side, then the means of as many as make an output's channel; a
    // picture's first frame is zeros where there are two.
    const int frames = overTime(false, level) ? 2 : 1, factor = level < 4 ? 2 : 1,
              each = start.channels * frames * factor * factor / x.channels;
    for (int i = 0; i < x.channels; ++i)
      for (int k = 0; k < each; ++k) {
        const int laid = i * each + k, place = laid % (factor * factor), frame = laid / (factor * factor) % frames;
        if (frame + 1 < frames) continue;
        for (int row = 0; row < x.height; ++row)
          for (int column = 0; column < x.width; ++column)
            x.at(i, row, column) += start.at(laid / (factor * factor * frames), row * factor + place / factor,
                                             column * factor + place % factor) / each;
      }
  }
  x = rgbaConvolution(model, "encoder.head.2",
                      normalized(rgbaMiddle(model, "encoder", x), model["encoder.head.0.gamma"].values));
  x = rgbaConvolution(model, "conv1", x);
  Image latent{64, x.height, x.width};
  for (size_t i = 0; i < latent.values.size(); ++i) {
    const size_t channel = i / (latent.values.size() / 64);
    latent.values[i] = (x.values[i] - kRgbaLatentMeans[channel]) / kRgbaLatentDeviations[channel];
  }
  return latent;
}

// The pixels of a normalized latent, by the decoder that the checkpoint tells
// or in bands of so many pixels.
std::vector<uint8_t> rgbaPixels(MetalBackend &backend, const TemporaryDirectory &model, const Image &latent,
                                uint32_t band = 0) {
  const auto checkpoint = std::make_shared<const SafetensorsCheckpoint>(model.path());
  splash::model::SsdReaders readers(1);
  const std::unique_ptr<PixelDecoder> decoder = band ? std::make_unique<RgbaDecoder>(backend, checkpoint, band)
                                                     : PixelDecoder::load(backend, readers, checkpoint);
  const std::vector<float> values(latent.values.begin(), latent.values.end());
  std::vector<uint8_t> pixels;
  uint32_t frames = 0, last = 0;
  decoder->decode({values, 1, uint32_t(latent.height), uint32_t(latent.width)},
                  [&](Stage stage, uint32_t done, uint32_t total) {
                    require(stage == Stage::Decode && done == ++last && done <= total, "the progress went astray");
                  },
                  [&](std::span<const float> made) {
                    pixels = frameBytes(made, made.size() / 4);
                    ++frames;
                  });
  require(frames == 1, "a picture has one frame");
  return pixels;
}

void testTransparentPictures(MetalBackend &backend) {
  Model model = rgbaModel();
  const TemporaryDirectory directory("diffusion-transparent"), other("diffusion-transparent-opaque");
  static_cast<void>(model.write(directory.path()));

  Picture picture{.width = 64, .height = 96, .pixels = std::vector<uint8_t>(size_t{4} * 64 * 96), .channels = 4};
  for (uint8_t &value : picture.pixels) value = uint8_t(rng());
  requireClose(PixelEncoder::load(backend, SafetensorsCheckpoint(directory.path()))->encode(picture),
               rgbaEncoded(model, picture).values, 2e-3, "the latent of a transparent picture");

  rejects([&] { (void)rgbaPixels(backend, directory, Image{65, 2, 2}); }, "of another model than its decoder",
          "a latent of other channels was decoded");
  for (const auto &[height, width] : {std::pair(6, 4), {2, 2}}) {
    Image latent{64, height, width};
    std::normal_distribution<double> normal;
    for (double &value : latent.values) value = float(normal(rng));
    const Image expected = rgbaDecoded(model, latent);
    const size_t count = expected.values.size() / 4;
    size_t inside = 0;
    for (const double value : expected.values) inside += std::abs(value) < 1.0;
    require(inside > expected.values.size() / 2, "the reference's pixels are mostly cut off");

    // The same decoder but for its alpha, which leaves so many pixels below the 240 of 255 of an opaque one.
    std::vector<double> alphas(expected.values.end() - ptrdiff_t(count), expected.values.end());
    std::ranges::sort(alphas);
    const auto writeOther = [&](size_t below) {
      Model bent = model;
      bent["decoder.head.2.bias"].values[3] += 240 / 127.5 - 1.0 - alphas[below];
      static_cast<void>(bent.write(other.path()));
    };
    writeOther(count / 50);
    require(rgbaPixels(backend, other, latent).size() == 4 * count, "a picture with a clear spot lost its alpha");
    writeOther(count / 2000);

    // Whole, in bands of 6 of the 12 lines of 8 pixels, and of 2 or 3.
    for (const uint32_t band : {0u, 64u * 48, 64u * 20}) {
      const std::vector<uint8_t> pixels = rgbaPixels(backend, directory, latent, band);
      require(pixels.size() == expected.values.size(), "a transparent picture has four bytes a pixel");
      double furthest = 0.0;
      for (size_t i = 0; i < pixels.size(); ++i) {
        const double value = expected.values[i % 4 * count + i / 4] * 127.5 + 127.5;
        furthest = std::max(furthest, std::abs(pixels[i] - std::clamp(value, 0.0, 255.0)));
      }
      require(furthest < 1.0, "a pixel in bands of " + std::to_string(band) + " is off by " + std::to_string(furthest));

      const std::vector<uint8_t> colors = rgbaPixels(backend, other, latent, band);
      require(colors.size() == 3 * count, "an opaque picture has three bytes a pixel");
      for (size_t i = 0; i < colors.size(); ++i)
        require(colors[i] == pixels[i / 3 * 4 + i % 3], "an opaque picture has other colors");
    }
  }
}

// One of FLUX's autoencoders: its names, the channels of its own latent, those of
// its levels from the picture's size down, and whether it has maps between its
// convolutions and the latent, and the latent's statistics, and names the maps
// within its codecs, as the file does that Ideogram publishes.
struct Flux final {
  bool diffusers;
  int latent;
  std::array<int, 4> levels;
  bool maps, within = false;

  // The map ahead of the decoder or after the encoder.
  [[nodiscard]] std::string map(const std::string &codec) const {
    return (within ? codec + "." : "") + (codec == "decoder" ? "post_quant_conv" : "quant_conv");
  }

  [[nodiscard]] std::string block(const std::string &codec, int level, int index) const {
    const std::string at = std::to_string(diffusers && codec == "decoder" ? 3 - level : level);
    return codec + (codec == "decoder" ? ".up" : ".down") + (diffusers ? "_blocks." : ".") + at +
           (diffusers ? ".resnets." : ".block.") + std::to_string(index);
  }
  // What changes the size of a level's images, after its blocks.
  [[nodiscard]] std::string resampling(const std::string &codec, int level) const {
    const std::string at = std::to_string(diffusers && codec == "decoder" ? 3 - level : level),
                      way = codec == "decoder" ? "up" : "down";
    return codec + "." + way + (diffusers ? "_blocks." : ".") + at + "." + way + (diffusers ? "samplers.0" : "sample") +
           ".conv";
  }
  [[nodiscard]] std::string shortcut() const { return diffusers ? ".conv_shortcut" : ".nin_shortcut"; }
  [[nodiscard]] std::string outputNorm() const { return diffusers ? ".conv_norm_out" : ".norm_out"; }
  // Of the smallest images, the block before their attention or after it.
  [[nodiscard]] std::string middle(const std::string &codec, int index) const {
    return codec + (diffusers ? ".mid_block.resnets." + std::to_string(index)
                              : ".mid.block_" + std::to_string(index + 1));
  }
  [[nodiscard]] std::string attention(const std::string &codec, const char *released, const char *renamed) const {
    return codec + (diffusers ? ".mid_block.attentions.0." : ".mid.attn_1.") + (diffusers ? renamed : released);
  }
};
constexpr const char *kAttention[][2] = {{"q", "to_q"}, {"k", "to_k"}, {"v", "to_v"}, {"proj_out", "to_out.0"}};

Model fluxModel(const Flux &flux) {
  Model model("F32");
  const auto norm = [&](const std::string &name, int channels) {
    model.add(name + ".weight", {uint64_t(channels)}, 0.2, 1.0);
    model.add(name + ".bias", {uint64_t(channels)}, 0.3);
  };
  const auto convolution = [&](const std::string &name, int inputs, int outputs, int taps) {
    model.convolution(name, {uint64_t(outputs), uint64_t(inputs), uint64_t(taps), uint64_t(taps)},
                      uint64_t(inputs * taps * taps));
  };
  const auto block = [&](const std::string &name, int inputs, int outputs) {
    norm(name + ".norm1", inputs);
    convolution(name + ".conv1", inputs, outputs, 3);
    norm(name + ".norm2", outputs);
    convolution(name + ".conv2", outputs, outputs, 3);
    if (inputs != outputs) convolution(name + flux.shortcut(), inputs, outputs, 1);
  };
  const int widest = flux.levels[3];
  for (const std::string codec : {"encoder", "decoder"}) {
    const bool decodes = codec == "decoder";
    for (const int index : {0, 1}) block(flux.middle(codec, index), widest, widest);
    norm(flux.attention(codec, "norm", "group_norm"), widest);
    for (const auto &[released, renamed] : kAttention) {
      const std::string name = flux.attention(codec, released, renamed);
      std::vector<uint64_t> shape{uint64_t(widest), uint64_t(widest)};
      if (!flux.diffusers) shape.resize(4, 1);
      model.convolution(name, shape, uint64_t(widest));
    }
    int channels = decodes ? widest : flux.levels[0];
    convolution(codec + ".conv_in", decodes ? flux.latent : 3, channels, 3);
    for (int step = 0; step < 4; ++step) {
      const int level = decodes ? 3 - step : step;
      for (int index = 0; index < (decodes ? 3 : 2); ++index)
        block(flux.block(codec, level, index), std::exchange(channels, flux.levels[size_t(level)]),
              flux.levels[size_t(level)]);
      if (step < 3) convolution(flux.resampling(codec, level), channels, channels, 3);
    }
    norm(codec + flux.outputNorm(), channels);
    convolution(codec + ".conv_out", channels, decodes ? 3 : 2 * flux.latent, 3);
  }
  // Pixels that are mostly not cut off.
  for (double &value : model["decoder.conv_out.weight"].values) value = float(value * 0.5);
  if (flux.maps) {
    convolution(flux.map("decoder"), flux.latent, flux.latent, 1);
    convolution(flux.map("encoder"), 2 * flux.latent, 2 * flux.latent, 1);
    model.add("bn.running_mean", {4 * uint64_t(flux.latent)}, 0.3);
    model.add("bn.running_var", {4 * uint64_t(flux.latent)}, 0.2, 2.0);
  }
  return model;
}

Image fluxConvolution(Model &model, const std::string &name, const Image &x) {
  return convolve(x, model[name + ".weight"], &model[name + ".bias"], x.height, x.width, 1, 1,
                  model[name + ".weight"].shape.back() == 3, kZeros);
}
Image fluxNormalized(Model &model, const std::string &name, const Image &x, bool activates = true) {
  return normalizedGroups(x, model[name + ".weight"].values, model[name + ".bias"].values, activates);
}
Image fluxBlock(Model &model, const Flux &flux, const std::string &name, const Image &x) {
  const Image hidden = fluxConvolution(model, name + ".conv1", fluxNormalized(model, name + ".norm1", x));
  Image y = fluxConvolution(model, name + ".conv2", fluxNormalized(model, name + ".norm2", hidden));
  add(y, x.channels == y.channels ? x : fluxConvolution(model, name + flux.shortcut(), x));
  return y;
}
Image fluxMiddle(Model &model, const Flux &flux, const std::string &codec, const Image &input) {
  const Image x = fluxBlock(model, flux, flux.middle(codec, 0), input),
              rows = fluxNormalized(model, flux.attention(codec, "norm", "group_norm"), x, false);
  Image projected{3 * x.channels, x.height, x.width, {}};
  for (int part = 0; part < 3; ++part) {
    const Image one = mapped(model, flux.attention(codec, kAttention[part][0], kAttention[part][1]), rows);
    projected.values.insert(projected.values.end(), one.values.begin(), one.values.end());
  }
  Image y = mapped(model, flux.attention(codec, kAttention[3][0], kAttention[3][1]), attendedBy(projected));
  add(y, x);
  return fluxBlock(model, flux, flux.middle(codec, 1), y);
}

// The mean and the deviation of channel `c` of our latent.
std::pair<double, double> fluxStatistics(Model &model, const Flux &flux, int c) {
  if (!flux.maps) return {0.1159, 1.0 / 0.3611};
  return {model["bn.running_mean"].values[size_t(c)], std::sqrt(model["bn.running_var"].values[size_t(c)] + 1e-4)};
}
// Hears of each value of our latent [4 c + 2 row + column][i][j] and of its place
// in the autoencoder's own, [c][2 i + row][2 j + column].
void eachFluxValue(Image &ours, Image &own, const std::function<void(int channel, double &ours, double &own)> &each) {
  for (int channel = 0; channel < ours.channels; ++channel)
    for (int i = 0; i < ours.height; ++i)
      for (int j = 0; j < ours.width; ++j)
        each(channel, ours.at(channel, i, j), own.at(channel / 4, 2 * i + channel / 2 % 2, 2 * j + channel % 2));
}

// The pixels of the autoencoder's own latent, -1 to 1.
Image fluxOwnDecoded(Model &model, const Flux &flux, Image x) {
  if (flux.maps) x = fluxConvolution(model, flux.map("decoder"), x);
  x = fluxMiddle(model, flux, "decoder", fluxConvolution(model, "decoder.conv_in", x));
  for (int level = 3; level >= 0; --level) {
    for (int index = 0; index < 3; ++index) x = fluxBlock(model, flux, flux.block("decoder", level, index), x);
    if (level) x = fluxConvolution(model, flux.resampling("decoder", level), doubled(x));
  }
  return fluxConvolution(model, "decoder.conv_out", fluxNormalized(model, "decoder" + flux.outputNorm(), x));
}
Image fluxDecoded(Model &model, const Flux &flux, Image latent) {
  Image own{flux.latent, 2 * latent.height, 2 * latent.width};
  eachFluxValue(latent, own, [&](int channel, double &ours, double &value) {
    const auto &[mean, deviation] = fluxStatistics(model, flux, channel);
    value = ours * deviation + mean;
  });
  return fluxOwnDecoded(model, flux, std::move(own));
}

Image fluxOwnEncoded(Model &model, const Flux &flux, const Picture &picture) {
  Image x{3, int(picture.height), int(picture.width)};
  for (size_t i = 0; i < x.values.size(); ++i)
    x.values[i] = picture.pixels[i % (x.values.size() / 3) * 3 + i / (x.values.size() / 3)] / 127.5 - 1.0;
  x = fluxConvolution(model, "encoder.conv_in", x);
  for (int level = 0; level < 4; ++level) {
    for (int index = 0; index < 2; ++index) x = fluxBlock(model, flux, flux.block("encoder", level, index), x);
    if (level == 3) break;
    const std::string name = flux.resampling("encoder", level);
    x = convolve(x, model[name + ".weight"], &model[name + ".bias"], x.height / 2, x.width / 2, 2, 1, 0, kZeros);
  }
  x = fluxMiddle(model, flux, "encoder", x);
  x = fluxConvolution(model, "encoder.conv_out", fluxNormalized(model, "encoder" + flux.outputNorm(), x));
  if (flux.maps) x = fluxConvolution(model, flux.map("encoder"), x);
  // The means of its channels come first.
  x.channels = flux.latent;
  x.values.resize(size_t(x.channels) * x.height * x.width);
  return x;
}
Image fluxEncoded(Model &model, const Flux &flux, const Picture &picture) {
  Image x = fluxOwnEncoded(model, flux, picture);
  Image latent{4 * flux.latent, x.height / 2, x.width / 2};
  eachFluxValue(latent, x, [&](int channel, double &ours, double &own) {
    const auto &[mean, deviation] = fluxStatistics(model, flux, channel);
    ours = (own - mean) / deviation;
  });
  return latent;
}

// How far the latents of FLUX's encoders and the own ones of Qwen-Image's may be: over
// 24 random models both were 0.002 of their size off in the median, and 0.0033 and
// 0.0027 at most.
constexpr double kOwnBound = 4e-3;

void testFluxPictures(MetalBackend &backend) {
  // Levels that all keep the channels of the one before or take twice or half of
  // them, as the release's do, on narrower images than its 512.
  for (const Flux &flux :
       {Flux{false, 16, {128, 256, 256, 256}, false}, Flux{true, 32, {128, 128, 256, 256}, true},
        Flux{false, 32, {128, 128, 128, 256}, true, true}}) {
    const std::string name = flux.maps ? flux.within ? "Ideogram's " : "FLUX.2's " : "FLUX.1's ";
    Model model = fluxModel(flux);
    const TemporaryDirectory directory("diffusion-flux");
    static_cast<void>(model.write(directory.path()));
    const auto checkpoint = std::make_shared<const SafetensorsCheckpoint>(directory.path());
    splash::model::SsdReaders readers(1);
    for (const auto &[height, width] : {std::pair(6, 4), {1, 2}}) {
      const Picture picture = noise(uint32_t(16 * width), uint32_t(16 * height));
      const std::vector<double> encoded = fluxEncoded(model, flux, picture).values;
      Image latent{4 * flux.latent, height, width};
      std::normal_distribution<double> normal;
      for (double &value : latent.values) value = float(normal(rng));
      const std::vector<float> values(latent.values.begin(), latent.values.end());
      const Image expected = fluxDecoded(model, flux, latent);
      size_t inside = 0;
      for (const double value : expected.values) inside += std::abs(value) < 1.0;
      require(inside > expected.values.size() / 2, "the reference's pixels are mostly cut off");

      // As a request has them, and 16 lines at a time.
      for (const bool ranged : {false, true}) {
        const std::string what = name + (ranged ? "in ranges" : "at once");
        const std::unique_ptr<PixelEncoder> encoder =
            ranged ? std::make_unique<FluxEncoder>(backend, *checkpoint, 0) : PixelEncoder::load(backend, *checkpoint);
        requireClose(encoder->encode(picture), encoded, kOwnBound, "the latent of " + what);
        const std::unique_ptr<PixelDecoder> decoder = ranged ? std::make_unique<FluxDecoder>(backend, checkpoint, 0)
                                                             : PixelDecoder::load(backend, readers, checkpoint);
        std::vector<float> pixels;
        uint32_t last = 0, steps = 0;
        decoder->decode({values, 1, uint32_t(height), uint32_t(width)},
                        [&](Stage stage, uint32_t done, uint32_t total) {
                          require(stage == Stage::Decode && done == ++last, "the progress went astray");
                          steps = total;
                        },
                        [&](std::span<const float> made) { pixels.assign(made.begin(), made.end()); });
        require(last == steps, "the progress ended early");
        require(pixels.size() == expected.values.size(), "a picture has three values a pixel");
        const size_t count = pixels.size() / 3;
        double furthest = 0.0;
        for (size_t i = 0; i < pixels.size(); ++i) {
          const double value = expected.values[i % 3 * count + i / 3] * 127.5 + 127.5;
          furthest = std::max(furthest, std::abs(pixels[i] - value));
        }
        std::printf("diffusion codec: a pixel of %s off by %.2f of 255 at most\n", what.c_str(), furthest);
        require(furthest < 1.0, "a pixel of " + what + " is off by " + std::to_string(furthest));
      }
    }
    const std::vector<float> other(4 * size_t(flux.latent) + 4);
    rejects([&] { FluxDecoder(backend, checkpoint).decode({other, 1, 1, 1}, {}, {}); },
            "of another model than its decoder", "a latent of other channels was decoded");

    const std::vector<float> one(4 * size_t(flux.latent));
    const auto refused = [&](const Model &bent, const std::string &reason, bool decodes, const char *what) {
      const TemporaryDirectory place("diffusion-flux-bent");
      static_cast<void>(bent.write(place.path()));
      const auto held = std::make_shared<const SafetensorsCheckpoint>(place.path());
      rejects([&] {
        if (decodes) FluxDecoder(backend, held).decode({one, 1, 1, 1}, {}, {});
        else (void)FluxEncoder(backend, *held);
      }, reason, what);
    };
    for (const std::string codec : {"decoder", "encoder"}) {
      Model more = model;
      more.add(codec + ".more.weight", {2}, 1.0);
      refused(more, codec + ".more.weight", codec == "decoder", "a tensor that nothing reads was passed over");
      if (!flux.maps) continue;
      Model less = model;
      for (const char *part : {".weight", ".bias"}) less.drop(flux.map(codec) + part);
      refused(less, "statistics of its latents but no", codec == "decoder", "a file without a map was read");
      Model means = model;
      means.drop("bn.running_mean");
      refused(means, "bn.running_mean", codec == "decoder", "a file without the means of its latents was read");
    }
  }
}

// A checkpoint's codecs as ComfyUI has them: it takes `latent` and `pixels` to
// what the references make of them.
void testAutoencoder(MetalBackend &backend, const Model &model, const std::string &what,
                     const std::optional<std::pair<Autoencoder::Array, Image>> &latent,
                     const std::pair<Autoencoder::Array, std::vector<double>> &pixels, std::vector<uint32_t> encoded,
                     double bound) {
  const TemporaryDirectory directory("diffusion-autoencoder");
  static_cast<void>(model.write(directory.path()));
  splash::model::SsdReaders readers(1);
  Autoencoder autoencoder(backend, readers, std::make_shared<const SafetensorsCheckpoint>(directory.path()));
  uint32_t parts = 0, all = 0;
  const auto progress = [&](Stage, uint32_t done, uint32_t total) { parts = done, all = total; };
  if (latent) {
    const auto &[given, expected] = *latent;
    const Autoencoder::Array made = autoencoder.decode(given, progress);
    std::vector<uint32_t> shape{uint32_t(expected.channels), uint32_t(expected.height), uint32_t(expected.width)};
    if (expected.height == 1) shape.erase(shape.begin() + 1);  // a sound's
    require(made.shape == shape, "ComfyUI's pixels of " + what + " have another shape");
    requireClose(made.values, expected.values, bound, "ComfyUI's pixels of " + what);
    require(all && parts == all, "the progress of " + what + " ended early");
  }
  const Autoencoder::Array made = autoencoder.encode(pixels.first, progress);
  require(made.shape == encoded, "ComfyUI's latent of " + what + " has another shape");
  requireClose(made.values, pixels.second, bound, "ComfyUI's latent of " + what);
  require(all && parts == all, "the progress of " + what + "'s encoding ended early");

  Autoencoder::Array cut = pixels.first;
  cut.values.pop_back();
  rejects([&] { (void)autoencoder.encode(cut, progress); }, "takes no", "pixels of " + what + " were cut");
}

// A picture's or a video's bytes as ComfyUI has them, [channel][frame][row][column] from -1 to 1.
Autoencoder::Array comfyPixels(const Picture &picture, bool video = false) {
  Autoencoder::Array pixels{{picture.channels, picture.height, picture.width},
                            std::vector<float>(picture.pixels.size())};
  if (video) pixels.shape.insert(pixels.shape.begin() + 1, picture.frames);
  const size_t plane = picture.pixels.size() / picture.channels;
  for (size_t i = 0; i < pixels.values.size(); ++i)
    pixels.values[i] = float(picture.pixels[i % plane * picture.channels + i / plane] / 127.5 - 1.0);
  return pixels;
}

void testAutoencoders(MetalBackend &backend) {
  std::normal_distribution<double> normal;
  const auto drawnImage = [&](int channels, int height, int width) {
    Image image{channels, height, width};
    for (double &value : image.values) value = float(normal(rng));
    return image;
  };
  const auto given = [](const Image &image) {
    return Autoencoder::Array{{uint32_t(image.channels), uint32_t(image.height), uint32_t(image.width)},
                              {image.values.begin(), image.values.end()}};
  };
  {
    Model model = rgbaModel();
    Image latent = drawnImage(64, 3, 5);
    const Image expected = rgbaDecoded(model, latent);
    Picture picture{.width = 80, .height = 48, .pixels = std::vector<uint8_t>(size_t{4} * 80 * 48), .channels = 4};
    for (uint8_t &value : picture.pixels) value = uint8_t(rng());
    Image encoded = rgbaEncoded(model, picture);
    for (Image *image : {&latent, &encoded})
      for (size_t i = 0; i < image->values.size(); ++i)
        image->values[i] = image->values[i] * kRgbaLatentDeviations[i / 15] + kRgbaLatentMeans[i / 15];
    testAutoencoder(backend, model, "a transparent picture", std::pair(given(latent), expected),
                    {comfyPixels(picture), encoded.values}, {64, 3, 5}, kOwnBound);
  }
  for (const Flux &flux : {Flux{false, 16, {128, 256, 256, 256}, false}, Flux{true, 32, {128, 128, 256, 256}, true}}) {
    Model model = fluxModel(flux);
    // FLUX.2's latent is ours, and FLUX.1's the autoencoder's own.
    const int channels = flux.maps ? 128 : 16, place = flux.maps ? 16 : 8;
    const Image latent = drawnImage(channels, 5, 3);
    const Picture picture = noise(uint32_t(3 * place), uint32_t(5 * place));
    testAutoencoder(backend, model, flux.maps ? "FLUX.2's picture" : "FLUX.1's picture",
                    std::pair(given(latent), flux.maps ? fluxDecoded(model, flux, latent)
                                                       : fluxOwnDecoded(model, flux, latent)),
                    {comfyPixels(picture), (flux.maps ? fluxEncoded(model, flux, picture)
                                                      : fluxOwnEncoded(model, flux, picture)).values},
                    {uint32_t(channels), 5, 3}, kOwnBound);
  }
  {
    Model model = pictureModel(128);
    const Picture video = noise(80, 48, 12), three = noise(80, 48, 3);
    // Without its last frames, or with more of the last one.
    const auto resized = [](const Picture &picture, uint32_t frames) {
      Picture result{picture.width, picture.height, {}, frames};
      const size_t size = picture.pixels.size() / picture.frames;
      for (uint32_t frame = 0; frame < frames; ++frame) {
        const uint8_t *from = &picture.pixels[std::min(frame, picture.frames - 1) * size];
        result.pixels.insert(result.pixels.end(), from, from + size);
      }
      return result;
    };
    for (const Picture &frames : {video, three})
      testAutoencoder(backend, model, "a video of " + std::to_string(frames.frames) + " frames", {},
                      {comfyPixels(frames, true), pictureReference(model, resized(frames, 5), false)}, {24, 2, 3, 5},
                      2e-3);
    model.add("decoder.proj_out.weight", {768, 8}, 1.0);
    const Picture picture = noise(80, 48);
    testAutoencoder(backend, model, "a picture", {}, {comfyPixels(picture, true), pictureReference(model, picture)},
                    {24, 1, 3, 5}, 2e-3);
  }
  {
    // Torch's noise of 72 values, the last 16 of which it draws anew.
    std::vector<float> values(72);
    Noise(42).draw(values);
    requireClose(std::vector<float>(values.end() - 18, values.end()),
                 {-0.81400764, -0.735992849, 0.145338014, 0.231051385, 0.00865398906, -0.142289639, 0.19707036,
                  -1.14413595, 0.338322967, 1.69917035, 2.81402707, 0.359787315, -0.0898082778, 0.458439887,
                  -0.564440012, 1.05630016, -1.46915007, 1.43315518},
                 1e-6, "the noise of no whole blocks");
  }
  {
    Model model = soundModel();
    model.merge(soundEncoderModel());
    constexpr int times = 3, samples = 2 * 800 + 123;
    const Image latent = drawnImage(32 * 2, 1, times);
    Image sound{2, 1, times * 800}, pixels{2, 1, samples}, encoded{32 * 2, 1, times};
    for (double &sample : pixels.values) sample = float(0.3 * normal(rng));
    for (int channel = 0; channel < 2; ++channel) {
      Image one{32, 1, times}, filled{1, 1, times * 800};
      for (int value = 0; value < 32; ++value)
        for (int time = 0; time < times; ++time) one.at(value, 0, time) = latent.at(2 * value + channel, 0, time);
      const Image made = soundReference(model, one);
      for (int i = 0; i < made.width; ++i) sound.at(channel, 0, i) = std::clamp(made.values[size_t(i)], -1.0, 1.0);
      std::copy_n(&pixels.at(channel, 0, 0), samples, filled.values.begin());
      const Image mean = soundLatentReference(model, filled);
      for (int value = 0; value < 32; ++value)
        for (int time = 0; time < times; ++time) encoded.at(2 * value + channel, 0, time) = mean.at(value, 0, time);
    }
    testAutoencoder(backend, model, "a sound",
                    std::pair(Autoencoder::Array{{32, 2, times}, given(latent).values}, sound),
                    {{{2, samples}, given(pixels).values}, encoded.values}, {32, 2, times}, 1e-5);
  }
  const TemporaryDirectory other("diffusion-autoencoder-none");
  Model none("F32");
  none.add("encoder.weight", {4}, 1.0);
  static_cast<void>(none.write(other.path()));
  splash::model::SsdReaders readers(1);
  rejects([&] { Autoencoder(backend, readers, std::make_shared<const SafetensorsCheckpoint>(other.path())); },
          "no autoencoder", "a file without an autoencoder was accepted");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2, "usage: diffusion-codecs METALLIB");
      MetalBackend backend(argv[1]);
      testPictures(backend);
      testGiven(backend);
      testConvolutions(backend);
      testShares(backend);
      testAttention(backend);
      testTransparentPictures(backend);
      testFluxPictures(backend);
      testAutoencoders(backend);
      std::cout << "diffusion_codecs_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_codecs_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}

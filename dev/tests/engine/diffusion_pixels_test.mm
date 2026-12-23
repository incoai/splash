// diffusion::PixelDecoder and, as ComfyUI has it, diffusion::Autoencoder against
// fp64 references on synthetic checkpoints of two narrow blocks, which read them
// as they are stored. The released decoder: a picture whose tiles overlap on both
// axes, on one of them up to three at a place, a video whose last clip reaches
// past its latent, and one of a single latent frame; the reference fades each
// tile and clip in over what lies there. Sol-H3-VAE's: a video of
// four segments, the last one filled up and in the slot that was the first's,
// whose sides end inside a window; the reference takes from the definition of
// the windows which rows attend which.
// All decode after decodes that were given up, by their progress and by who
// takes their frames. Sol-H3-VAE's hears a stop between its frames too.
//
//   diffusion-pixels METALLIB
#include "DiffusionReference.hpp"
#include "TestCheckpoint.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "diffusion/Autoencoder.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/PixelDecoder.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace splash;
using diffusion::kLatentChannels;
using diffusion::PixelDecoder;
using test::Matrix;
using test::rejects;
using test::require;

constexpr uint32_t kHidden = 256, kFeedForward = 256, kBlocks = 2, kHead = 64, kRegisters = 4;
// Rows without a place: the registers and one of zeros.
constexpr uint32_t kGlobals = kRegisters + 1;
constexpr double kEpsilon = 1e-5;

using Place = std::array<double, 3>;  // time, height, width

// A checkpoint of random weights, each a bf16, so that no rounding of the
// loader's is in what is compared, and the parts of a decoder in fp64.
class Model final {
public:
  // `blocks`: what its blocks' names begin with, before their number. Tokens
  // of patches of one frame have no place in time.
  Model(std::string blocks, uint32_t patchFrames) : blocks_(std::move(blocks)), axes_(patchFrames > 1 ? 3 : 2) {
    add("post_quant_conv.weight", {kLatentChannels, kLatentChannels, 1, 1}, 0.0, 0.2);
    add("post_quant_conv.bias", {kLatentChannels}, 0.0, 0.1);
    map("decoder.x_embedder", kHidden, kLatentChannels);
    add("decoder.register_tokens", {1, kRegisters, kHidden}, 0.0, 1.0);
    for (uint32_t block = 0; block < kBlocks; ++block) {
      const std::string at = blocks_ + std::to_string(block) + ".";
      for (const char *norm : {"norm1.weight", "norm2.weight"}) add(at + norm, {kHidden}, 1.0, 0.1);
      for (const char *scale : {"scale1", "scale2"}) add(at + scale, {kHidden}, 0.4, 0.2);
      map(at + "attn.to_qkv", 3 * kHidden, kHidden);
      map(at + "attn.to_out", kHidden, kHidden);
      map(at + "ff.w1", 2 * kFeedForward, kHidden);
      map(at + "ff.w2", kHidden, kFeedForward);
    }
    add("decoder.norm_out.weight", {kHidden}, 1.0, 0.1);
    add("decoder.norm_out.bias", {kHidden}, 0.0, 0.1);
    map("decoder.proj_out", 3 * patchFrames * 256, kHidden);
    test::writeSyntheticShard(directory_.path() / "model.safetensors", tensors_);
  }

  [[nodiscard]] const std::filesystem::path &directory() const { return directory_.path(); }

  // The rows of tokens at places of a normalized latent, [token][channel].
  [[nodiscard]] Matrix embed(Matrix places) const {
    for (size_t i = 0; i < places.size(); ++i)
      places[i] = places[i] * diffusion::kLatentDeviations[i % kLatentChannels] +
                  diffusion::kLatentMeans[i % kLatentChannels];
    return projection("decoder.x_embedder").apply(projection("post_quant_conv").apply(places));
  }
  void addGlobals(Matrix &rows) const {
    const Matrix &registers = values_.at("decoder.register_tokens");
    rows.insert(rows.end(), registers.begin(), registers.end());
    rows.resize(rows.size() + kHidden);
  }
  // Runs one block over rows at `places`, whose angles are 8 pairs of a head an axis.
  void run(uint32_t block, std::span<const Place> places, test::ReferenceRows &rows) const;
  // The patches of the rows, [row][color][frame][16][16], from 0 to 255.
  [[nodiscard]] Matrix patches(Matrix rows) const;

private:
  void add(const std::string &name, std::vector<uint64_t> shape, double mean, double deviation) {
    uint64_t count = 1;
    for (const uint64_t extent : shape) count *= extent;
    const Matrix &values = values_[name] = test::randomBf16(random_, count, deviation, mean);
    const std::vector<float> stored(values.begin(), values.end());
    const auto *bytes = reinterpret_cast<const uint8_t *>(stored.data());
    tensors_.push_back({name, "F32", std::move(shape), {bytes, bytes + stored.size() * sizeof(float)}});
  }
  void map(const std::string &module, uint64_t outputs, uint64_t inputs) {
    add(module + ".weight", {outputs, inputs}, 0.0, 1.0 / std::sqrt(double(inputs)));
    add(module + ".bias", {outputs}, 0.0, 0.1);
  }
  [[nodiscard]] test::ReferenceProjection projection(const std::string &module) const {
    return {values_.at(module + ".weight"), values_.at(module + ".bias")};
  }

  test::TemporaryDirectory directory_{"splash-diffusion-pixels"};
  std::string blocks_;
  uint32_t axes_;
  std::mt19937 random_{11};
  std::map<std::string, Matrix> values_;
  std::vector<test::SyntheticTensor> tensors_;
};

void Model::run(uint32_t block, std::span<const Place> places, test::ReferenceRows &rows) const {
  const std::string at = blocks_ + std::to_string(block) + ".";
  const uint32_t pairs = 8 * axes_;
  rows.angles.clear();
  for (const Place &place : places)
    for (uint32_t i = 0; i < 2 * pairs; ++i) {
      const uint32_t pair = i % pairs;
      const double angle = 2.0 * std::numbers::pi * place[3 - axes_ + pair / 8] *
                           std::pow(100.0, -0.125 * (pair % 8));
      rows.angles.push_back(i < pairs ? std::cos(angle) : std::sin(angle));
    }
  // The checkpoint holds each head's query, key and value one after another.
  const test::ReferenceProjection stored = projection(at + "attn.to_qkv");
  test::ReferenceProjection heads{Matrix(stored.matrix.size()), Matrix(stored.bias.size())};
  for (size_t output = 0; output < heads.outputs(); ++output) {
    const size_t part = output / kHidden, head = output % kHidden / kHead,
                 from = (head * 3 + part) * kHead + output % kHead;
    std::copy_n(&stored.matrix[from * kHidden], kHidden, &heads.matrix[output * kHidden]);
    heads.bias[output] = stored.bias[from];
  }
  const Matrix ones(kHead, 1.0);
  const test::ReferenceBlock reference{values_.at(at + "norm1.weight"), values_.at(at + "norm2.weight"), ones, ones,
                                       heads, projection(at + "attn.to_out"), projection(at + "ff.w1"),
                                       projection(at + "ff.w2")};
  // Its scales are the gates of its updates.
  Matrix modulation = test::plainModulation(kHidden);
  std::ranges::copy(values_.at(at + "scale1"), &modulation[2 * kHidden]);
  std::ranges::copy(values_.at(at + "scale2"), &modulation[5 * kHidden]);
  reference.run({.hidden = kHidden,
                 .feedForward = kFeedForward,
                 .queryHeads = kHidden / kHead,
                 .keyHeads = kHidden / kHead,
                 .headSize = kHead,
                 .rotary = 2 * pairs},
                modulation, rows);
}

Matrix Model::patches(Matrix rows) const {
  for (size_t row = 0; row < rows.size(); row += kHidden) {
    double mean = 0.0, variance = 0.0;
    for (uint32_t i = 0; i < kHidden; ++i) mean += rows[row + i] / kHidden;
    for (uint32_t i = 0; i < kHidden; ++i) variance += (rows[row + i] - mean) * (rows[row + i] - mean) / kHidden;
    for (uint32_t i = 0; i < kHidden; ++i)
      rows[row + i] = (rows[row + i] - mean) / std::sqrt(variance + kEpsilon) *
                          values_.at("decoder.norm_out.weight")[i] +
                      values_.at("decoder.norm_out.bias")[i];
  }
  constexpr std::array<double, 3> means{0.485, 0.456, 0.406}, deviations{0.229, 0.224, 0.225};
  Matrix result = projection("decoder.proj_out").apply(rows);
  const size_t patch = result.size() / (rows.size() / kHidden);
  for (size_t i = 0; i < result.size(); ++i) {
    const size_t color = i % patch / (patch / 3);
    result[i] = (result[i] * deviations[color] + means[color]) * 255.0;
  }
  return result;
}

struct Latent final {
  uint32_t frames, height, width;
  std::vector<float> values;  // [channel][frame][height][width]

  Latent(uint32_t frames, uint32_t height, uint32_t width)
      : frames(frames), height(height), width(width), values(uint64_t{kLatentChannels} * frames * height * width) {
    std::mt19937 random(5);
    std::normal_distribution<float> normal;
    for (float &value : values) value = normal(random);
  }
  // The place of a frame past the last is the last's.
  void addPlace(uint32_t t, uint32_t y, uint32_t x, Matrix &places) const {
    for (uint32_t channel = 0; channel < kLatentChannels; ++channel)
      places.push_back(values[((channel * frames + std::min(t, frames - 1)) * height + y) * width + x]);
  }
};

// Frames of pixels, [frame][row][column][color], from 0 to 255.
struct Frames final {
  uint32_t frames, rows, columns;
  Matrix values = Matrix(uint64_t{frames} * rows * columns * 3);
  double *at(uint32_t frame, uint32_t row, uint32_t column) {
    return &values[((uint64_t{frame} * rows + row) * columns + column) * 3];
  }
};

double center(uint32_t i, uint32_t count) { return 2.0 * (i + 0.5) / count - 1.0; }

// The value of a token's patch, [color][frame][16][16], that is a pixel's.
uint32_t patchValue(uint32_t patchFrames, uint32_t color, uint32_t frame, uint32_t row, uint32_t column) {
  return ((color * patchFrames + frame) * 16 + row % 16) * 16 + column % 16;
}

// What the clips of a released decoder are, as its definition says.
struct Clips final {
  uint32_t latents, patchFrames;
  std::vector<uint32_t> held;  // of the frames a clip decodes to, those that are the video's
  uint32_t frames, overlap;    // from a clip to the next, and that both hold
};
Clips videoClips() {
  // Frames 0 to 2 and 20 to 22 pad the first latent frame of every five.
  Clips clips{.latents = 7, .patchFrames = 4, .held = {}, .frames = 17, .overlap = 5};
  for (uint32_t frame = 0; frame < 28; ++frame)
    if (frame % 20 > 2) clips.held.push_back(frame);
  return clips;
}
// The frame of a single latent one is the first of five copies'.
Clips stillClips() { return {.latents = 5, .patchFrames = 4, .held = {3}, .frames = 1, .overlap = 0}; }
Clips pictureClips() { return {.latents = 1, .patchFrames = 1, .held = {0}, .frames = 1, .overlap = 0}; }

// A tile of a clip, whose first token is at (t0, y0, x0) of the latent.
Frames decodeTile(const Model &model, const Clips &clips, const Latent &latent, uint32_t t0, uint32_t y0, uint32_t x0) {
  const uint32_t height = std::min(latent.height, 16u), width = std::min(latent.width, 16u);
  Matrix values;
  std::vector<Place> places;
  for (uint32_t t = 0; t < clips.latents; ++t)
    for (uint32_t y = 0; y < height; ++y)
      for (uint32_t x = 0; x < width; ++x) {
        latent.addPlace(t0 + t, y0 + y, x0 + x, values);
        places.push_back({center(t, clips.latents), center(y, height), center(x, width)});
      }
  Matrix residual = model.embed(std::move(values));
  model.addGlobals(residual);
  places.resize(places.size() + kGlobals);
  test::ReferenceRows rows{uint32_t(places.size()), std::move(residual), std::vector<diffusion::RowClass>(places.size()), {}};
  for (uint32_t block = 0; block < kBlocks; ++block) model.run(block, places, rows);
  const Matrix patches = model.patches(std::move(rows.residual));
  Frames tile{uint32_t(clips.held.size()), height * 16, width * 16};
  for (uint32_t frame = 0; frame < tile.frames; ++frame)
    for (uint32_t row = 0; row < tile.rows; ++row)
      for (uint32_t column = 0; column < tile.columns; ++column)
        for (uint32_t color = 0; color < 3; ++color) {
          const uint32_t decoded = clips.held[frame], frames = clips.patchFrames,
                         token = (decoded / frames * height + row / 16) * width + column / 16;
          tile.at(frame, row, column)[color] =
              patches[uint64_t{token} * 3 * frames * 256 + patchValue(frames, color, decoded % frames, row, column)];
        }
  return tile;
}

// Lays `over` on `under` at (frame, row, column), fading it in over the first
// `overlap` places of axis `axis`.
void lay(Frames &under, Frames &over, std::array<uint32_t, 3> at, size_t axis, uint32_t overlap) {
  for (uint32_t frame = 0; frame < over.frames; ++frame)
    for (uint32_t row = 0; row < over.rows; ++row)
      for (uint32_t column = 0; column < over.columns; ++column) {
        const uint32_t place = std::array{frame, row, column}[axis];
        const double share = place < overlap ? double(place) / overlap : 1.0;
        double *to = under.at(at[0] + frame, at[1] + row, at[2] + column);
        for (uint32_t color = 0; color < 3; ++color)
          to[color] = to[color] * (1.0 - share) + over.at(frame, row, column)[color] * share;
      }
}

// The first tokens of the tiles that cover a latent, on each axis.
struct Tiles final {
  std::vector<uint32_t> clips, rows, columns;
};

Frames tiledReference(const Model &model, const Clips &clips, const Tiles &tiles, const Latent &latent) {
  const uint32_t held = uint32_t(clips.held.size()), rows = latent.height * 16, columns = latent.width * 16;
  Frames video{uint32_t(tiles.clips.size() - 1) * clips.frames + held, rows, columns};
  const auto overlap = [](const std::vector<uint32_t> &starts, size_t i) {
    return i ? (starts[i - 1] + 16 - starts[i]) * 16 : 0;
  };
  for (size_t index = 0; index < tiles.clips.size(); ++index) {
    Frames clip{held, rows, columns};
    for (size_t i = 0; i < tiles.rows.size(); ++i) {
      Frames row{held, std::min(rows, 256u), columns};
      for (size_t j = 0; j < tiles.columns.size(); ++j) {
        Frames tile = decodeTile(model, clips, latent, tiles.clips[index], tiles.rows[i], tiles.columns[j]);
        lay(row, tile, {0, 0, tiles.columns[j] * 16}, 2, overlap(tiles.columns, j));
      }
      lay(clip, row, {0, tiles.rows[i] * 16, 0}, 1, overlap(tiles.rows, i));
    }
    lay(video, clip, {uint32_t(index) * clips.frames, 0, 0}, 0, index ? clips.overlap : 0);
  }
  return video;
}

// The video by windows, its rows in the latent's order and then each segment's globals.
Frames windowedReference(const Model &model, const Latent &latent) {
  struct Token final {
    uint32_t t, y, x;
  };
  std::vector<Token> tokens;
  Matrix values;
  const uint32_t segments = (latent.frames + 4) / 5;
  for (uint32_t t = 0; t < 5 * segments; ++t)
    for (uint32_t y = 0; y < latent.height; ++y)
      for (uint32_t x = 0; x < latent.width; ++x) {
        tokens.push_back({t, y, x});
        latent.addPlace(t, y, x, values);
      }
  Matrix residual = model.embed(std::move(values));
  const uint32_t count = uint32_t(tokens.size()) + segments * kGlobals;
  for (uint32_t segment = 0; segment < segments; ++segment) model.addGlobals(residual);
  const auto global = [&](uint32_t segment, uint32_t i) { return uint32_t(tokens.size()) + segment * kGlobals + i; };

  test::ReferenceRows rows{count, std::move(residual), std::vector<diffusion::RowClass>(count), {}};
  for (uint32_t block = 0; block < kBlocks; ++block) {
    const uint32_t later = block % 2 ? 2 : 0, aside = block % 2 ? 8 : 0;
    const auto window = [&](const Token &token) {
      return std::array{(token.t + later) / 5, (token.y + aside) / 16, (token.x + aside) / 16};
    };
    std::vector<Place> places;
    std::map<std::array<uint32_t, 3>, std::vector<uint32_t>> windows;
    std::vector<std::vector<uint32_t>> held(segments);
    for (uint32_t i = 0; i < tokens.size(); ++i) {
      const Token &token = tokens[i];
      places.push_back({center((token.t + later) % 5, 5), center((token.y + aside) % 16, 16),
                        center((token.x + aside) % 16, 16)});
      windows[window(token)].push_back(i);
      held[token.t / 5].push_back(i);
    }
    places.resize(count);
    // Beside its tokens a window has the globals of the segments they are of.
    for (auto &[at, attended] : windows)
      for (uint32_t segment = 0; segment < segments; ++segment)
        if (std::ranges::any_of(attended, [&](uint32_t i) { return i < tokens.size() && tokens[i].t / 5 == segment; }))
          for (uint32_t i = 0; i < kGlobals; ++i) attended.push_back(global(segment, i));
    rows.attended.clear();
    for (const Token &token : tokens) rows.attended.push_back(windows.at(window(token)));
    for (uint32_t segment = 0; segment < segments; ++segment) {
      for (uint32_t i = 0; i < kGlobals; ++i) held[segment].push_back(global(segment, i));
      rows.attended.insert(rows.attended.end(), kGlobals, held[segment]);
    }
    model.run(block, places, rows);
  }

  const Matrix patches = model.patches(std::move(rows.residual));
  // Every token has four frames, of which the first three of a segment pad it.
  std::vector<uint32_t> kept;
  for (uint32_t frame = 0; frame < 4 * latent.frames; ++frame)
    if (frame % 20 > 2) kept.push_back(frame);
  Frames video{uint32_t(kept.size()), latent.height * 16, latent.width * 16};
  for (uint32_t frame = 0; frame < video.frames; ++frame)
    for (uint32_t row = 0; row < video.rows; ++row)
      for (uint32_t column = 0; column < video.columns; ++column)
        for (uint32_t color = 0; color < 3; ++color) {
          const uint32_t token = (kept[frame] / 4 * latent.height + row / 16) * latent.width + column / 16;
          video.at(frame, row, column)[color] =
              patches[uint64_t{token} * 3 * 4 * 256 + patchValue(4, color, kept[frame] % 4, row, column)];
        }
  return video;
}

// `outputs`: the frames that the latent holds, of which `expected` may have more.
void run(metal::MetalBackend &backend, model::SsdReaders &readers, const std::string &name, const Model &model,
         const Latent &latent, uint32_t outputs, const Frames &expected) {
  const auto checkpoint = std::make_shared<const model::SafetensorsCheckpoint>(model.directory());
  const std::unique_ptr<PixelDecoder> decoder = PixelDecoder::load(backend, readers, checkpoint);
  const auto decode = [&](const diffusion::Progress &progress, const PixelDecoder::Take &take) {
    decoder->decode({latent.values, latent.frames, latent.height, latent.width}, progress, take);
  };
  // Decodes that are given up leave the decoder as it was.
  rejects([&] { decode([](auto...) { throw std::runtime_error("cancelled"); }, [](auto...) {}); }, "cancelled",
          name + ": progress did not cancel the decode");
  rejects([&] { decode([](auto...) {}, [](auto...) { throw std::runtime_error("disk full"); }); }, "disk full",
          name + ": a frame that was not taken did not end the decode");
  const std::vector<float> wider(latent.values.size() / kLatentChannels * (kLatentChannels + 1));
  rejects([&] { decoder->decode({wider, latent.frames, latent.height, latent.width}, [](auto...) {}, [](auto) {}); },
          "of another model than its decoder", name + ": a latent of other channels was decoded");

  uint32_t parts = 0, allParts = 0;
  std::vector<float> frames;
  decode(
      [&](diffusion::Stage stage, uint32_t done, uint32_t total) {
        require(stage == diffusion::Stage::Decode && done > parts, name + ": progress did not go on");
        parts = done;
        allParts = total;
      },
      [&](std::span<const float> rgb) { frames.insert(frames.end(), rgb.begin(), rgb.end()); });
  require(parts == allParts, name + ": progress ended before its total");
  require(frames.size() == uint64_t{outputs} * expected.rows * expected.columns * 3,
          name + ": other frames than the latent's were decoded");
  double worst = 0.0;
  for (size_t i = 0; i < frames.size(); ++i) worst = std::max(worst, std::fabs(frames[i] - expected.values[i]));
  std::printf("diffusion pixels %s: off by %.3f of 255 at most\n", name.c_str(), worst);
  require(worst <= 0.5, name + ": a pixel differs from the reference's");

  // The same values, [color][frame][row][column] from 0 to 1.
  const diffusion::Autoencoder::Array pixels = diffusion::Autoencoder(backend, readers, checkpoint)
      .decode({{kLatentChannels, latent.frames, latent.height, latent.width}, latent.values}, [](auto...) {});
  require(pixels.shape == std::vector<uint32_t>{3, outputs, expected.rows, expected.columns},
          name + ": ComfyUI's pixels have another shape");
  const size_t plane = frames.size() / 3;
  for (size_t i = 0; i < frames.size(); ++i)
    require(pixels.values[i] == std::clamp(frames[i / plane + i % plane * 3] / 255.0f, 0.0f, 1.0f),
            name + ": ComfyUI's pixels are others than the decoder's");
}

void testAStopIsHeardAmidTheFrames(metal::MetalBackend &backend, model::SsdReaders &readers, const Model &windowed,
                                   const Latent &latent) {
  const auto decoder =
      PixelDecoder::load(backend, readers, std::make_shared<model::SafetensorsCheckpoint>(windowed.directory()));
  uint32_t frames = 0;
  rejects([&] {
    decoder->decode({latent.values, latent.frames, latent.height, latent.width},
                    [&](auto...) { if (frames) throw std::runtime_error("cancelled"); }, [&](auto) { ++frames; });
  }, "cancelled", "a decode whose frames came could not be stopped");
  // A segment holds 17.
  require(frames == 17, "a stop was heard after " + std::to_string(frames) + " frames");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2, "usage: diffusion-pixels METALLIB");
      metal::MetalBackend backend(argv[1]);
      model::SsdReaders readers(4);
      rejects([] { diffusion::LatentView(std::vector<float>(kLatentChannels * 24), 2, 3, 5); }, "a latent of",
              "a latent of another size was accepted");
      const std::string released = "decoder.transformer_blocks.";
      {
        const Model model(released, 1);
        const Latent latent(1, 29, 40);
        run(backend, readers, "picture", model, latent, 1,
            tiledReference(model, pictureClips(), {{0}, {0, 6, 13}, {0, 12, 24}}, latent));
      }
      const Model model(released, 4), windowed("decoder.blocks.", 4);
      const Latent latent(14, 4, 29), other(17, 10, 25), still(1, 3, 5);
      run(backend, readers, "video", model, latent, 47,
          tiledReference(model, videoClips(), {{0, 5, 10}, {0}, {0, 6, 13}}, latent));
      run(backend, readers, "video of one latent frame", model, still, 1,
          tiledReference(model, stillClips(), {{0}, {0}, {0}}, still));
      run(backend, readers, "video by windows", windowed, other, 56, windowedReference(windowed, other));
      testAStopIsHeardAmidTheFrames(backend, readers, windowed, other);
      std::cout << "diffusion_pixels_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_pixels_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}

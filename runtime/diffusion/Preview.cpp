#include "diffusion/Preview.hpp"

#include "AwakeClock.hpp"
#include "ParallelFor.hpp"
#include "StderrLine.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/MediaWriter.hpp"
#include "diffusion/Latent.hpp"
#include "diffusion/StoredWeights.hpp"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <exception>
#include <limits>
#include <string>
#include <system_error>
#include <utility>

namespace splash::diffusion {
namespace {

using model::SafetensorsCheckpoint;

// A preview's longest side in pixels, at most.
constexpr uint32_t kLongestSide = 512;
// The pixels whose products are computed at once, so few that they stay in a
// core's cache and that BLAS takes no more threads for them: a whole image at
// once took three times as long.
constexpr uint32_t kProductPixels = 2048;
// The threads that compute products. The cores share a few matrix units, which
// so many keep busy: a thread for each of an M5 Pro's 15 cores was no faster,
// for three times the CPU time.
constexpr uint32_t kThreads = 4;

// An image [row][column][channel] with one pixel more on each side, which the
// taps past its edges read.
struct Image final {
  uint32_t height = 0, width = 0, channels = 0;
  std::vector<float> values;

  void resize(uint32_t rows, uint32_t columns, uint32_t depth) {
    height = rows, width = columns, channels = depth;
    values.resize((size_t{height} + 2) * line());
  }
  [[nodiscard]] size_t line() const noexcept { return (size_t{width} + 2) * channels; }
  // The first pixel of a row.
  [[nodiscard]] size_t start(uint32_t y) const noexcept { return (size_t{y} + 1) * line() + channels; }
  [[nodiscard]] float *row(uint32_t y) { return &values[start(y)]; }
  [[nodiscard]] const float *row(uint32_t y) const { return &values[start(y)]; }
  // Writes the pixels on each side: those at the edge once more, or zeros.
  void surround(bool repeated) {
    const auto write = [repeated](const float *edge, size_t count, float *side) {
      if (repeated) std::copy_n(edge, count, side);
      else std::fill_n(side, count, 0.0f);
    };
    for (uint32_t y = 0; y < height; ++y) {
      float *first = row(y), *end = first + size_t{width} * channels;
      write(first, channels, first - channels);
      write(end - channels, channels, end);
    }
    float *top = values.data(), *bottom = top + (size_t{height} + 1) * line();
    write(top + line(), line(), top);
    write(bottom - line(), line(), bottom);
  }
};

struct Convolution final {
  uint32_t inputs = 0, outputs = 0, side = 0;  // taps down and across: 3 or 1
  std::vector<float> weights, bias;            // [down][across][input][output], [output]
  bool halved = false;

  // Makes of it the convolution that gives, of an image, the means over 2 x 2
  // pixels of what it gave of the image at twice its size (enlarge).
  void halve() {
    if (side == 1) return;
    halved = true;
    const size_t tap = size_t{inputs} * outputs;
    const auto fold = [&](size_t first, size_t step) {
      float *before = &weights[first * tap], *middle = before + step * tap, *after = middle + step * tap;
      for (size_t i = 0; i < tap; ++i) middle[i] += (before[i] *= 0.5f) + (after[i] *= 0.5f);
    };
    for (size_t i : {0, 1, 2}) fold(i, 3);
    for (size_t i : {0, 3, 6}) fold(i, 1);
  }
};

// `outputs`: 0 for as many as the checkpoint gives it.
Convolution loadConvolution(const SafetensorsCheckpoint &checkpoint, const std::string &name, uint32_t inputs,
                            uint32_t outputs, uint32_t side = 3) {
  StoredTaps stored = loadTaps(checkpoint, name, {outputs, inputs, side, side});
  return {inputs, stored.outputs, side, std::move(stored.weights), std::move(stored.bias)};
}

// output = convolution(input), with `residual` added if there is one, and
// through a ReLU if `rectified`. It writes the input's sides: zeros, as the model
// was trained with, and for a halved convolution the edges. The model makes up
// for the zeros at its own size alone: halved, they gave previews a dark rim.
void convolve(const Convolution &convolution, Image &input, const Image *residual, bool rectified, Image &output) {
  const auto &[inputs, outputs, side, weights, bias, halved] = convolution;
  const float least = rectified ? 0.0f : -std::numeric_limits<float>::infinity();
  input.surround(halved);
  output.resize(input.height, input.width, outputs);
  const auto compute = [&](uint32_t first, uint32_t rows) {
    // A row of a product's left matrix is the pixels under a line of taps, as
    // they lie in memory. Those of neighbours overlap, so every `side`th goes
    // into one product. They count on through the sides between the image's rows.
    const size_t pixels = rows * (size_t{input.width} + 2) - 2, width = size_t{side} * inputs;
    const float *corner = input.row(first) - side / 2 * (input.line() + inputs);
    for (size_t down = 0; down < side; ++down)
      for (size_t pixel = 0; pixel < side; ++pixel)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (pixels - pixel + side - 1) / side, outputs, width, 1.0f,
                    corner + down * input.line() + pixel * inputs, width, &weights[down * width * outputs], outputs,
                    down ? 1.0f : 0.0f, output.row(first) + pixel * outputs, side * outputs);
    for (uint32_t y = first; y < first + rows; ++y) {
      float *value = output.row(y);
      const float *add = residual ? residual->row(y) : nullptr;
      for (uint32_t x = 0; x < input.width; ++x, value += outputs)
        for (size_t channel = 0; channel < outputs; ++channel)
          value[channel] = std::max(least, value[channel] + bias[channel] + (add ? add[x * outputs + channel] : 0.0f));
    }
  };
  const uint32_t rows = std::max(1u, kProductPixels / input.width);
  parallelFor(kThreads, [&](size_t thread, unsigned) {
    for (auto first = static_cast<uint32_t>(thread) * rows; first < input.height; first += kThreads * rows)
      compute(first, std::min(rows, input.height - first));
  });
}

// Makes each pixel of an image 2 x 2.
void enlarge(const Image &input, Image &output) {
  const size_t channels = input.channels;
  output.resize(2 * input.height, 2 * input.width, input.channels);
  parallelFor(output.height, [&](size_t row, unsigned) {
    const auto y = static_cast<uint32_t>(row);
    const float *from = input.row(y / 2);
    float *to = output.row(y);
    for (uint32_t x = 0; x < output.width; ++x, to += channels) std::copy_n(from + x / 2 * channels, channels, to);
  });
}

} // namespace

// The decoder of a TAESD (github.com/madebyollin/taesd): residual blocks of
// three convolutions in stages, each after the first at twice the size of the
// one before. Its checkpoint names a module by its place in the sequence, those
// without weights left out.
//
// The enlargements that would make a preview larger than kLongestSide are
// omitted, and the convolutions after them halved instead: they compute the
// means of what they would have, as if a ReLU did the same to all the pixels of
// a mean. Such a preview is as close to the output as the means of a whole one.
class Preview::Decoder final {
public:
  Decoder(const SafetensorsCheckpoint &checkpoint, uint32_t height, uint32_t width)
      : latentHeight_(height), latentWidth_(width) {
    uint32_t place = 1, channels = kLatentChannels;
    const auto name = [&] { return std::to_string(place); };
    for (;; ++place) {  // past the enlargement between stages
      Stage &stage = stages_.emplace_back();
      stage.input = loadConvolution(checkpoint, name(), channels, 0);
      place += stages_.size() == 1 ? 2 : 1;  // a ReLU follows the first
      for (channels = stage.input.outputs; checkpoint.find(name() + ".conv.0.weight"); ++place) {
        Block &block = stage.blocks.emplace_back();
        block.first = loadConvolution(checkpoint, name() + ".conv.0", channels, 0);
        const uint32_t outputs = block.first.outputs;
        block.second = loadConvolution(checkpoint, name() + ".conv.2", outputs, outputs);
        block.third = loadConvolution(checkpoint, name() + ".conv.4", outputs, outputs);
        if (outputs != channels) block.shortcut = loadConvolution(checkpoint, name() + ".skip", channels, outputs, 1);
        channels = outputs;
      }
      if (checkpoint.find(name() + ".weight")) break;
    }
    output_ = loadConvolution(checkpoint, name(), channels, 3);

    while (enlargements_ + 1 < stages_.size() && std::max(height, width) << (enlargements_ + 1) <= kLongestSide)
      ++enlargements_;
    for (size_t omitted = enlargements_ + 1; omitted < stages_.size(); ++omitted) {
      for (size_t s = omitted; s < stages_.size(); ++s) stages_[s].halve();
      output_.halve();
    }
  }

  [[nodiscard]] uint32_t height() const noexcept { return latentHeight_ << enlargements_; }
  [[nodiscard]] uint32_t width() const noexcept { return latentWidth_ << enlargements_; }

  // What a picture is decoded in, to decode the next in it.
  using Images = std::array<Image, 3>;
  // Frame `frame` of a latent of `frames` as RGB rows. Of the frames of a video
  // that a latent frame holds, it is the last.
  [[nodiscard]] std::vector<uint8_t> decode(std::span<const float> latent, uint32_t frames, uint32_t frame,
                                            Images &images) const {
    auto &[x, hidden, next] = images;
    x.resize(latentHeight_, latentWidth_, kLatentChannels);
    const size_t plane = size_t{latentHeight_} * latentWidth_;
    for (uint32_t row = 0; row < latentHeight_; ++row) {
      float *value = x.row(row);
      for (uint32_t column = 0; column < latentWidth_; ++column)
        for (size_t channel = 0; channel < kLatentChannels; ++channel)
          *value++ = 3.0f * std::tanh(latent[(channel * frames + frame) * plane + row * latentWidth_ + column] / 3.0f);
    }
    for (uint32_t s = 0; s < stages_.size(); ++s) {
      if (s && s <= enlargements_) {
        enlarge(x, next);
        std::swap(x, next);
      }
      convolve(stages_[s].input, x, nullptr, s == 0, next);
      std::swap(x, next);
      for (const Block &block : stages_[s].blocks) {
        convolve(block.first, x, nullptr, true, next);
        convolve(block.second, next, nullptr, true, hidden);
        if (block.shortcut.side) {
          convolve(block.shortcut, x, nullptr, false, next);
          std::swap(x, next);
        }
        convolve(block.third, hidden, &x, true, next);
        std::swap(x, next);
      }
    }
    convolve(output_, x, nullptr, true, next);
    std::vector<uint8_t> rgb;
    rgb.reserve(size_t{3} * height() * width());
    for (uint32_t row = 0; row < next.height; ++row)
      for (const float value : std::span(next.row(row), size_t{3} * next.width))
        rgb.push_back(static_cast<uint8_t>(std::lround(255.0f * std::min(value, 1.0f))));
    return rgb;
  }

private:
  // relu(third(relu(second(relu(first(x))))) + shortcut(x)), without a shortcut
  // where the width stays.
  struct Block final {
    Convolution first, second, third, shortcut;
  };
  struct Stage final {
    Convolution input;
    std::vector<Block> blocks;
    void halve() {
      input.halve();
      for (Block &block : blocks)
        for (Convolution *each : {&block.first, &block.second, &block.third}) each->halve();
    }
  };

  uint32_t latentHeight_, latentWidth_;
  uint32_t enlargements_ = 0;
  std::vector<Stage> stages_;
  Convolution output_;
};

Preview::Preview(const SafetensorsCheckpoint &checkpoint, const Request &request, Take take)
    : decoder_(std::make_unique<Decoder>(checkpoint, request.height / kPatch, request.width / kPatch)),
      extension_(request.output.extension()), take_(std::move(take)), frames_(latentFrames(request.frames)) {
  std::string directory = std::filesystem::temp_directory_path() / "splash-preview-XXXXXX";
  if (!::mkdtemp(directory.data()))
    throw std::system_error(errno, std::generic_category(), "cannot make a directory for the previews");
  directory_ = directory;
}

Preview::~Preview() {
  ended_ = true;
  if (making_.valid()) making_.wait();
  std::error_code ignored;
  std::filesystem::remove_all(directory_, ignored);
}

void Preview::update(std::vector<float> latent) {
  if (making_.valid() && making_.wait_until(AwakeClock::now()) != std::future_status::ready) return;
  making_ = std::async(std::launch::async, [this, latent = std::move(latent)] {
    try {
      make(latent);
    } catch (const std::exception &error) {
      logWarning("no preview: ", error.what());
    }
  });
}

void Preview::make(std::span<const float> latent) {
  std::filesystem::path file = directory_ / std::to_string(++made_);
  file += extension_;
  const auto writer = MediaWriter::create(file, decoder_->width(), decoder_->height(), {});
  Decoder::Images images;
  std::vector<uint8_t> rgb;
  for (uint32_t frame = 0; frame < frames_; ++frame) {
    if (ended_) return;
    // One that holds a single frame looks like the one before it.
    const uint32_t held = framesHeld(frame);
    if (held > 1 || !frame) rgb = decoder_->decode(latent, frames_, frame, images);
    for (uint32_t i = 0; i < held; ++i) writer->add(rgb);
  }
  writer->finish();
  writer->publish();
  take_(file);
  std::error_code ignored;
  std::filesystem::remove(std::exchange(file_, file), ignored);
}

} // namespace splash::diffusion

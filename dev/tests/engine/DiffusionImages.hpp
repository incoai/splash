#pragma once

// Checkpoints of random weights, images and sounds in fp64 and what the codecs'
// convolutions make of them, which the tests of the codecs share.

#include "ParallelFor.hpp"
#include "TestCheckpoint.hpp"
#include "TestChecks.hpp"
#include "metal/abi/Diffusion.h"
#include "model/SafetensorsCheckpoint.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace splash::test {

using model::SafetensorsCheckpoint;

inline std::mt19937 rng(5);

struct Tensor final {
  std::vector<uint64_t> shape;
  std::vector<double> values;
};

// A checkpoint in the making, of one type of values.
class Model final {
public:
  explicit Model(std::string dtype) : dtype_(std::move(dtype)) {}
  void add(const std::string &name, std::vector<uint64_t> shape, double deviation, double mean = 0.0) {
    uint64_t count = 1;
    for (const uint64_t size : shape) count *= size;
    std::normal_distribution<double> normal(mean, deviation);
    std::vector<double> values(count);
    for (double &value : values) {
      value = normal(rng);
      value = dtype_ == "F16" ? double(__fp16(value)) : double(float(value));
    }
    tensors_[name] = {std::move(shape), std::move(values)};
  }
  // Weights that keep the size of a signal, with a bias.
  void convolution(const std::string &name, std::vector<uint64_t> shape, uint64_t summed) {
    const uint64_t outputs = shape[0];
    add(name + ".weight", std::move(shape), 1.0 / std::sqrt(double(summed)));
    add(name + ".bias", {outputs}, 0.1);
  }
  Tensor &operator[](const std::string &name) { return tensors_.at(name); }
  void drop(const std::string &name) { tensors_.erase(name); }
  void merge(const Model &other) { tensors_.insert(other.tensors_.begin(), other.tensors_.end()); }
  [[nodiscard]] SafetensorsCheckpoint write(const std::filesystem::path &directory) const {
    std::vector<SyntheticTensor> stored;
    for (const auto &[name, tensor] : tensors_) {
      SyntheticTensor &to = stored.emplace_back(name, dtype_, tensor.shape);
      const auto store = [&]<class T>(T) {
        to.data.resize(tensor.values.size() * sizeof(T));
        for (size_t i = 0; i < tensor.values.size(); ++i) {
          const T value = T(tensor.values[i]);
          std::memcpy(&to.data[i * sizeof(T)], &value, sizeof(T));
        }
      };
      if (dtype_ == "F16") store(__fp16(0));
      else store(0.0f);
    }
    writeSyntheticShard(directory / "model.safetensors", stored);
    return SafetensorsCheckpoint(directory);
  }

private:
  std::string dtype_;
  std::map<std::string, Tensor> tensors_;
};

// [channel][row][column]; a sound has one row.
struct Image final {
  int channels, height, width;
  std::vector<double> values = std::vector<double>(size_t(channels) * height * width);
  double &at(int channel, int row, int column) {
    return values[(size_t(channel) * height + row) * width + column];
  }
  [[nodiscard]] double at(int channel, int row, int column) const {
    return const_cast<Image *>(this)->at(channel, row, column);
  }
};

// The convolution of taps [output][input][time][tap row][tap column], those of
// one time, whose first tap of output (0, 0) reads (-before, -before) through
// `edge`: a place's value where the image has none.
inline Image convolve(const Image &input, const Tensor &weight, const Tensor *bias, int height, int width, int stride,
               int dilation, int before, const std::function<double(int, int, int)> &edge, int time = 0) {
  const int outputs = int(weight.shape[0]), columns = int(weight.shape.back());
  const int rows = weight.shape.size() > 3 ? columns : 1, taps = rows * columns;
  const size_t step = weight.values.size() / (size_t(outputs) * input.channels);
  // The image with all that the taps read around it.
  const int above = rows > 1 ? before : 0;
  Image filled{input.channels, (height - 1) * stride + (rows - 1) * dilation + 1,
               (width - 1) * stride + (columns - 1) * dilation + 1};
  for (int i = 0; i < input.channels; ++i)
    for (int y = 0; y < filled.height; ++y)
      for (int x = 0; x < filled.width; ++x) {
        const int row = y - above, column = x - before;
        const bool inside = row >= 0 && column >= 0 && row < input.height && column < input.width;
        filled.at(i, y, x) = inside ? input.at(i, row, column) : edge(i, row, column);
      }
  Image output{outputs, height, width};
  parallelFor(size_t(outputs), [&](size_t o, unsigned) {
    std::fill_n(&output.at(int(o), 0, 0), size_t(height) * width, bias ? bias->values[o] : 0.0);
    for (int i = 0; i < input.channels; ++i)
      for (int tap = 0; tap < taps; ++tap) {
        const double value = weight.values[(o * input.channels + i) * step + size_t(time) * taps + tap];
        for (int y = 0; y < height; ++y) {
          const double *from = &filled.at(i, y * stride + tap / columns * dilation, tap % columns * dilation);
          double *to = &output.at(int(o), y, 0);
          for (int x = 0; x < width; ++x) to[x] += value * from[x * stride];
        }
      }
  });
  return output;
}

inline void add(Image &to, const Image &image) {
  for (size_t i = 0; i < to.values.size(); ++i) to.values[i] += image.values[i];
}

template <class Value> void requireClose(const std::vector<Value> &values, const std::vector<double> &expected,
                                         double bound, const std::string &what) {
  require(values.size() == expected.size(), what + " has another size");
  double error = 0.0, size = 0.0;
  for (size_t i = 0; i < values.size(); ++i) {
    error += std::pow(double(values[i]) - expected[i], 2.0);
    size += std::pow(expected[i], 2.0);
  }
  // Written so that a value that is not a number fails too.
  require(size > 0.0 && std::sqrt(error / size) <= bound,
          what + " differs by " + std::to_string(std::sqrt(error / size)) + " of its size");
}

// The value at a place of an image or, past its edges, at the place that mirrors it.
inline auto mirrored(const Image &x) {
  return [&x](int channel, int row, int column) {
    const auto inside = [](int at, int size) { return at < 0 ? -at : at < size ? at : 2 * size - 2 - at; };
    return x.at(channel, inside(row, x.height), inside(column, x.width));
  };
}

// silu(x scale + shift) of x with every group of channels normalized over the
// image.
inline Image normalizedGroups(Image x, const std::vector<double> &scale, const std::vector<double> &shift,
                       bool activates = true) {
  const size_t group = x.values.size() / DIFFUSION_IMAGE_GROUPS, places = size_t(x.height) * x.width;
  for (size_t first = 0; first < x.values.size(); first += group) {
    double mean = 0.0, square = 0.0;
    for (size_t i = first; i < first + group; ++i) mean += x.values[i] / double(group);
    for (size_t i = first; i < first + group; ++i) square += std::pow(x.values[i] - mean, 2.0) / double(group);
    for (size_t i = first; i < first + group; ++i) {
      double &value = x.values[i];
      value = (value - mean) / std::sqrt(square + 1e-6) * scale[i / places] + shift[i / places];
      if (activates) value /= 1.0 + std::exp(-value);
    }
  }
  return x;
}

// Each place as 2 x 2.
inline Image doubled(const Image &x) {
  Image y{x.channels, 2 * x.height, 2 * x.width};
  for (int i = 0; i < y.channels; ++i)
    for (int row = 0; row < y.height; ++row)
      for (int column = 0; column < y.width; ++column) y.at(i, row, column) = x.at(i, row / 2, column / 2);
  return y;
}

} // namespace splash::test

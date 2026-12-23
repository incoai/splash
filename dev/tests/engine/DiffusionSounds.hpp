#pragma once

// Narrow models of the sound's codecs (diffusion/AudioDecoder.hpp, AudioEncoder.hpp)
// and what they make of a channel, in fp64 by their definitions.

#include "DiffusionImages.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace splash::test {

inline constexpr int kRates[] = {5, 5, 2, 2, 2, 2, 2};

inline Model soundModel() {
  Model model("F32");
  const auto activation = [&](const std::string &name, uint64_t channels) {
    model.add(name + ".act.alpha", {channels}, 0.5);
    model.add(name + ".act.beta", {channels}, 0.5);
    // A symmetric filter whose taps sum to 1.
    model.add(name + ".upsample.filter", {1, 1, 12}, 0.02, 1.0 / 12.0);
    std::vector<double> &filter = model[name + ".upsample.filter"].values;
    for (int tap = 0; tap < 6; ++tap) filter[11 - tap] = filter[tap];
  };
  model.add("latents_mean", {32}, 0.3);
  model.add("latents_std", {32}, 0.1, 1.5);
  model.convolution("dec_in_proj", {24, 32, 1}, 32);
  model.convolution("decoder.conv_pre", {16, 24, 7}, 24 * 7);
  uint64_t width = 16;
  for (int stage = 0; stage < 7; ++stage) {
    const uint64_t inputs = std::exchange(width, stage < 3 ? 16 : 8), reach = kRates[stage] == 5 ? 9 : 4;
    const std::string up = "decoder.ups." + std::to_string(stage) + ".0";
    model.add(up + ".weight", {inputs, width, reach}, 1.0 / std::sqrt(double(2 * inputs)));
    model.add(up + ".bias", {width}, 0.1);
    for (int block = 0; block < 3; ++block)
      for (int layer = 0; layer < 3; ++layer) {
        const std::string name = "decoder.resblocks." + std::to_string(3 * stage + block) + ".";
        const uint64_t taps = 3 + 4 * uint64_t(block);
        for (const char *kind : {"convs1.", "convs2."})
          model.convolution(name + kind + std::to_string(layer), {width, width, taps}, 4 * width * taps);
        for (int i : {0, 1}) activation(name + "activations." + std::to_string(2 * layer + i), width);
      }
  }
  activation("decoder.activation_post", width);
  model.add("decoder.conv_post.weight", {1, width, 7}, 0.03);
  return model;
}

// One channel of a sound, from its latent.
inline Image soundReference(Model &model, const Image &latent) {
  const auto zero = [](int, int, int) { return 0.0; };
  const auto convolution = [&](const std::string &name, const Image &x, int dilation = 1, bool biased = true) {
    const Tensor &weight = model[name + ".weight"];
    return convolve(x, weight, biased ? &model[name + ".bias"] : nullptr, 1, x.width, 1, dilation,
                    int(weight.shape[2] / 2) * dilation, zero);
  };
  const auto activation = [&](const std::string &name, const Image &x) {
    const auto &filter = model[name + ".upsample.filter"].values;
    const auto &alpha = model[name + ".act.alpha"].values, &beta = model[name + ".act.beta"].values;
    Image y{x.channels, 1, x.width};
    for (int channel = 0; channel < x.channels; ++channel) {
      // Five more rows on each side, every second of the doubled ones zero.
      std::vector<double> doubled(2 * (size_t(x.width) + 10) + 10);
      for (int row = 0; row < x.width + 10; ++row)
        for (int tap = 0; tap < 12; ++tap)
          doubled[2 * size_t(row) + tap] += 2.0 * filter[tap] * x.at(channel, 0, std::clamp(row - 5, 0, x.width - 1));
      const auto at = [&](int row) {
        const double value = doubled[size_t(std::clamp(row, 0, 2 * x.width - 1)) + 15];
        return value + std::pow(std::sin(std::exp(alpha[channel]) * value), 2.0) / std::exp(beta[channel]);
      };
      for (int row = 0; row < x.width; ++row)
        for (int tap = 0; tap < 12; ++tap) y.at(channel, 0, row) += filter[tap] * at(2 * row + tap - 5);
    }
    return y;
  };
  Image x = latent;
  for (int channel = 0; channel < 32; ++channel)
    for (int row = 0; row < x.width; ++row)
      x.at(channel, 0, row) = x.at(channel, 0, row) * model["latents_std"].values[channel] +
                              model["latents_mean"].values[channel];
  x = convolution("decoder.conv_pre", convolution("dec_in_proj", x));
  for (int stage = 0; stage < 7; ++stage) {
    const std::string name = "decoder.ups." + std::to_string(stage) + ".0";
    const Tensor &weight = model[name + ".weight"];
    const int rate = kRates[stage], outputs = int(weight.shape[1]), reach = int(weight.shape[2]);
    Image up{outputs, 1, x.width * rate};
    for (int o = 0; o < outputs; ++o) {
      for (int row = 0; row < up.width; ++row) up.at(o, 0, row) = model[name + ".bias"].values[o];
      for (int i = 0; i < x.channels; ++i)
        for (int row = 0; row < x.width; ++row)
          for (int tap = 0; tap < reach; ++tap)
            if (const int to = row * rate + tap - (reach - rate) / 2; to >= 0 && to < up.width)
              up.at(o, 0, to) += x.at(i, 0, row) * weight.values[(size_t(i) * outputs + o) * reach + tap];
    }
    Image sum{outputs, 1, up.width};
    for (int block = 0; block < 3; ++block) {
      const std::string prefix = "decoder.resblocks." + std::to_string(3 * stage + block) + ".";
      Image h = up;
      for (int layer = 0; layer < 3; ++layer) {
        const std::string n = std::to_string(layer);
        const Image inner = convolution(
            prefix + "convs1." + n, activation(prefix + "activations." + std::to_string(2 * layer), h), 2 * layer + 1);
        add(h, convolution(prefix + "convs2." + n,
                           activation(prefix + "activations." + std::to_string(2 * layer + 1), inner)));
      }
      add(sum, h);
    }
    for (double &value : sum.values) value /= 3.0;
    x = std::move(sum);
  }
  return convolution("decoder.conv_post", activation("decoder.activation_post", x), 1, false);
}

inline constexpr int kStrides[] = {2, 4, 4, 5, 5}, kDilations[] = {1, 3, 9}, kHeads = 8;

// An encoder whose heads average two neighbours into each value of the latent.
inline Model soundEncoderModel() {
  Model model("F32");
  const auto snake = [&](const std::string &name, uint64_t channels) {
    model.add(name + ".alpha", {1, channels, 1}, 0.2, 1.0);
  };
  uint64_t width = 16;
  model.convolution("encoder.block.0", {width, 1, 7}, 1);
  for (int stage = 0; stage < 5; ++stage, width *= 2) {
    const std::string name = "encoder.block." + std::to_string(stage + 1) + ".block.";
    for (int block = 0; block < 3; ++block) {
      const std::string inner = name + std::to_string(block) + ".block.";
      snake(inner + "0", width);
      model.convolution(inner + "1", {width, width, 7}, 14 * width);
      snake(inner + "2", width);
      model.convolution(inner + "3", {width, width, 1}, 2 * width);
    }
    snake(name + "3", width);
    const uint64_t taps = 2 * uint64_t(kStrides[stage]);
    model.convolution(name + "4", {2 * width, width, taps}, 2 * width * taps);
  }
  snake("encoder.block.6", width);
  model.convolution("encoder.block.7", {width, width, 3}, 3 * width);
  for (const auto &[name, channels] : {std::pair("norm1", width), {"norm3", width}, {"norm2", 32}, {"mlp.norm", 32}}) {
    model.add("pre_block." + std::string(name) + ".weight", {channels}, 0.2, 1.0);
    model.add("pre_block." + std::string(name) + ".bias", {channels}, 0.2);
  }
  model.add("pre_block.attn.qkv.weight", {3 * width, width}, 1.0 / std::sqrt(double(width)));
  for (const char *part : {"q_bias", "zero_k_bias", "v_bias"})
    model.add(std::string("pre_block.attn.") + part, {width}, 0.1);
  model.convolution("pre_block.proj", {32, width}, width);
  model.convolution("pre_block.attn.proj", {32, 32}, 1);
  for (const char *gate : {"w0", "w1"}) model.convolution(std::string("pre_block.mlp.") + gate, {64, 32}, 32);
  model.convolution("pre_block.mlp.w2", {32, 64}, 32);
  model.convolution("mean_proj", {32, 32, 1}, 32);
  model.add("latents_mean", {32}, 0.3);
  model.add("latents_std", {32}, 0.1, 1.5);
  return model;
}

// The latent of one channel of a sound.
inline Image soundLatentReference(Model &model, const Image &sound) {
  const auto convolution = [&](const std::string &name, const Image &x, int before, int dilation = 1, int stride = 1) {
    return convolve(x, model[name + ".weight"], &model[name + ".bias"], 1, x.width / stride, stride, dilation, before,
                    [](int, int, int) { return 0.0; });
  };
  const auto snake = [&](const std::string &name, Image x) {
    for (size_t i = 0; i < x.values.size(); ++i) {
      const double alpha = model[name + ".alpha"].values[i / size_t(x.width)];
      x.values[i] += std::pow(std::sin(alpha * x.values[i]), 2.0) / (alpha + 1e-9);
    }
    return x;
  };
  Image x = convolution("encoder.block.0", sound, 3);
  for (int stage = 0; stage < 5; ++stage) {
    const std::string name = "encoder.block." + std::to_string(stage + 1) + ".block.";
    for (int block = 0; block < 3; ++block) {
      const std::string inner = name + std::to_string(block) + ".block.";
      const int dilation = kDilations[block];
      const Image wide = convolution(inner + "1", snake(inner + "0", x), 3 * dilation, dilation);
      add(x, convolution(inner + "3", snake(inner + "2", wide), 0));
    }
    const int stride = kStrides[stage];
    x = convolution(name + "4", snake(name + "3", x), (stride + 1) / 2, 1, stride);
  }
  x = convolution("encoder.block.7", snake("encoder.block.6", x), 1);

  // The last block's maps and norms are of the channels of each row.
  const auto map = [](const Tensor &weight, const std::vector<double> &bias, const Image &rows) {
    Image y{int(bias.size()), 1, rows.width};
    for (int o = 0; o < y.channels; ++o)
      for (int row = 0; row < rows.width; ++row) {
        y.at(o, 0, row) = bias[o];
        for (int i = 0; i < rows.channels; ++i)
          y.at(o, 0, row) += weight.values[size_t(o) * rows.channels + i] * rows.at(i, 0, row);
      }
    return y;
  };
  const auto project = [&](const std::string &name, const Image &rows) {
    return map(model[name + ".weight"], model[name + ".bias"].values, rows);
  };
  const auto norm = [&](const std::string &name, Image rows) {
    for (int row = 0; row < rows.width; ++row) {
      double mean = 0.0, variance = 0.0;
      for (int i = 0; i < rows.channels; ++i) mean += rows.at(i, 0, row) / rows.channels;
      for (int i = 0; i < rows.channels; ++i) variance += std::pow(rows.at(i, 0, row) - mean, 2.0) / rows.channels;
      for (int i = 0; i < rows.channels; ++i)
        rows.at(i, 0, row) = (rows.at(i, 0, row) - mean) / std::sqrt(variance + 1e-5) *
                                 model[name + ".weight"].values[i] +
                             model[name + ".bias"].values[i];
    }
    return rows;
  };
  std::vector<double> bias;
  for (const char *part : {"q_bias", "zero_k_bias", "v_bias"})
    for (const double value : model[std::string("pre_block.attn.") + part].values) bias.push_back(value);
  const Image projected = map(model["pre_block.attn.qkv.weight"], bias, norm("pre_block.norm1", x));
  const int values = x.channels / kHeads, neighbours = values / 32;
  Image attended{32, 1, x.width};
  for (int head = 0; head < kHeads; ++head)
    for (int row = 0; row < x.width; ++row) {
      std::vector<double> shares(size_t(row) + 1);
      double total = 0.0;
      for (int from = 0; from <= row; ++from) {
        double score = 0.0;
        for (int i = 0; i < values; ++i)
          score += projected.at(head * values + i, 0, row) * projected.at(x.channels + head * values + i, 0, from);
        total += shares[from] = std::exp(score / std::sqrt(double(values)));
      }
      for (int from = 0; from <= row; ++from)
        for (int i = 0; i < values; ++i)
          attended.at(i / neighbours, 0, row) += shares[from] / total / (kHeads * neighbours) *
                                                 projected.at(2 * x.channels + head * values + i, 0, from);
    }
  Image y = project("pre_block.proj", norm("pre_block.norm3", x));
  add(y, project("pre_block.attn.proj", attended));
  const Image inner = norm("pre_block.mlp.norm", norm("pre_block.norm2", y));
  Image gated = project("pre_block.mlp.w0", inner);
  const Image up = project("pre_block.mlp.w1", inner);
  for (size_t i = 0; i < gated.values.size(); ++i) {
    const double value = gated.values[i], bent = value + 0.044715 * std::pow(value, 3.0);
    gated.values[i] = 0.5 * value * (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * bent)) * up.values[i];
  }
  add(y, project("pre_block.mlp.w2", gated));
  Image latent = project("mean_proj", y);
  for (int channel = 0; channel < 32; ++channel)
    for (int row = 0; row < latent.width; ++row)
      latent.at(channel, 0, row) = (latent.at(channel, 0, row) - model["latents_mean"].values[channel]) /
                                   model["latents_std"].values[channel];
  return latent;
}

} // namespace splash::test

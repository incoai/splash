#include "diffusion/AudioDecoder.hpp"

#include "ParallelFor.hpp"
#include "diffusion/AudioConvolution.hpp"
#include "diffusion/Latent.hpp"
#include "diffusion/StoredWeights.hpp"

#include <simd/simd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

// Each stage raises the rate and passes its rows through residual blocks side
// by side, whose mean goes on.
constexpr std::array<uint32_t, 7> kRates{5, 5, 2, 2, 2, 2, 2};
constexpr std::array<uint32_t, 3> kBlockTaps{3, 7, 11};
constexpr uint32_t kBlocks = kBlockTaps.size(), kBlockLayers = 3;
constexpr uint32_t kFilterTaps = 12;

[[noreturn]] void refuse(const std::string &module, const char *why) {
  throw std::runtime_error("the audio decoder's " + module + " " + why);
}

// x + amplitude sin^2(frequency x), each column with its own, computed at
// twice the rate of the rows so that the overtones it makes do not alias: a
// symmetric low-pass filter doubles the rows and halves them again. Rows past
// either end repeat the last ones.
struct Activation final {
  std::vector<float> filter, frequency, amplitude;

  void operator()(const float *input, uint32_t rows, uint32_t first, uint32_t count, float *output) const {
    const auto columns = static_cast<uint32_t>(frequency.size());
    const auto end = static_cast<int32_t>(rows) - 1;
    // Row 0 is the first that output row `first` reads.
    const uint32_t doubledRows = 2 * count + kFilterTaps - 2;
    const auto doubled = std::make_unique_for_overwrite<simd_float8[]>(doubledRows);
    for (uint32_t column = 0; column < columns; column += 8) {
      const auto at = [column](const float *row) {
        return *reinterpret_cast<const simd_packed_float8 *>(row + column);
      };
      const simd_float8 frequencies = at(frequency.data()), amplitudes = at(amplitude.data());
      for (uint32_t i = 0; i < doubledRows; ++i) {
        const int32_t place = std::clamp(static_cast<int32_t>(2 * first + i) - 5, 0, 2 * end + 1);
        const int32_t odd = place & 1, start = place / 2 + odd - 3;
        simd_float8 x = 0.0f;
#pragma clang loop unroll(full)
        for (int32_t tap = 0; tap < static_cast<int32_t>(kFilterTaps / 2); ++tap)
          x += 2.0f * filter[2 * tap + odd] * at(input + uint64_t(std::clamp(start + tap, 0, end)) * columns);
        doubled[i] = snake(x, frequencies, amplitudes);
      }
      for (uint32_t row = 0; row < count; ++row) {
        simd_float8 y = 0.0f;
#pragma clang loop unroll(full)
        for (uint32_t tap = 0; tap < kFilterTaps; ++tap) y += filter[tap] * doubled[2 * row + tap];
        *reinterpret_cast<simd_packed_float8 *>(output + uint64_t{row} * columns + column) = y;
      }
    }
  }
};

AudioActivation loadActivation(const model::SafetensorsCheckpoint &checkpoint, const std::string &name,
                               uint32_t columns) {
  if (columns % 8) refuse(name, "is not over whole eights of channels");
  Activation result{loadTensor(checkpoint, name + ".upsample.filter", {1, 1, kFilterTaps}).values,
                    loadTensor(checkpoint, name + ".act.alpha", {columns}).values,
                    loadTensor(checkpoint, name + ".act.beta", {columns}).values};
  for (float &value : result.frequency) value = std::exp(value);
  for (float &value : result.amplitude) value = std::exp(-value);
  return result;
}

// A transposed convolution that makes `rate` rows of each, as a convolution
// of three taps whose output row is those rows, one after another.
AudioConvolution loadUpsampling(const model::SafetensorsCheckpoint &checkpoint, const std::string &name,
                                uint32_t inputs, uint32_t rate) {
  const auto [shape, stored] = loadTensor(checkpoint, name + ".weight", {inputs, 0, 0});
  // An input row adds to `reach` output rows, in the middle of which are its own.
  const auto outputs = static_cast<uint32_t>(shape[1]), reach = static_cast<uint32_t>(shape[2]);
  if (reach < rate || reach > 3 * rate || (reach - rate) % 2) refuse(name, "does not raise the rate as its model does");
  const std::vector<float> bias = loadTensor(checkpoint, name + ".bias", {outputs}).values;
  AudioConvolution result{inputs, rate * outputs, 3, 1, 1, std::vector<float>(uint64_t{3} * inputs * rate * outputs),
                          {}};
  float *weight = result.weights.data();
  for (uint32_t tap = 0; tap < 3; ++tap)
    for (uint32_t input = 0; input < inputs; ++input)
      for (uint32_t row = 0; row < rate; ++row) {
        const int32_t from = static_cast<int32_t>(row + rate + (reach - rate) / 2) - static_cast<int32_t>(tap * rate);
        for (uint32_t output = 0; output < outputs; ++output, ++weight)
          if (from >= 0 && from < static_cast<int32_t>(reach))
            *weight = stored[(uint64_t{input} * outputs + output) * reach + from];
      }
  for (uint32_t row = 0; row < rate; ++row) result.bias.insert(result.bias.end(), bias.begin(), bias.end());
  return result;
}

// x + plain(second(dilated(first(x)))).
struct Layer final {
  AudioActivation first, second;
  AudioConvolution dilated, plain;
};
struct Upsampler final {
  uint32_t rate = 0, width = 0;
  AudioConvolution upsampling;
  std::array<std::array<Layer, kBlocks>, kBlockLayers> layers;
};

} // namespace

struct AudioDecoder::Impl final {
  std::vector<float> means, deviations;
  AudioConvolution embedding, input, output;
  std::vector<Upsampler> stages;
  AudioActivation activation;
  uint64_t mostValues = 0;  // that a latent time takes between two layers

  explicit Impl(const model::SafetensorsCheckpoint &checkpoint)
      : means(loadTensor(checkpoint, "latents_mean", {kSoundValues}).values),
        deviations(loadTensor(checkpoint, "latents_std", {kSoundValues}).values),
        embedding(loadAudioConvolution(checkpoint, "dec_in_proj", kSoundValues, 0, 1)),
        input(loadAudioConvolution(checkpoint, "decoder.conv_pre", embedding.outputs, 0, 7)) {
    mostValues = std::max(embedding.outputs, input.outputs);
    uint32_t width = input.outputs, rows = 1;
    for (const uint32_t rate : kRates) {
      Upsampler &stage = stages.emplace_back();
      const std::string name = "decoder.ups." + std::to_string(stages.size() - 1) + ".0";
      stage.upsampling = loadUpsampling(checkpoint, name, width, rate);
      stage.rate = rate;
      stage.width = width = stage.upsampling.outputs / rate;
      mostValues = std::max(mostValues, uint64_t{rows *= rate} * width);
    }
    activation = loadActivation(checkpoint, "decoder.activation_post", width);
    output = loadAudioConvolution(checkpoint, "decoder.conv_post", width, 1, 7);

    constexpr uint32_t layers = kBlocks * kBlockLayers;
    parallelFor(stages.size() * layers, [&](size_t index, unsigned) {
      Upsampler &stage = stages[index / layers];
      const auto block = static_cast<uint32_t>(index % kBlocks),
                 layer = static_cast<uint32_t>(index % layers / kBlocks);
      const std::string name = "decoder.resblocks." + std::to_string(index / layers * kBlocks + block) + ".";
      const auto convolution = [&](const char *kind, uint32_t dilation) {
        return loadAudioConvolution(checkpoint, name + kind + std::to_string(layer), stage.width, stage.width,
                                    kBlockTaps[block], dilation);
      };
      const auto activation = [&](uint32_t number) {
        return loadActivation(checkpoint, name + "activations." + std::to_string(number), stage.width);
      };
      stage.layers[layer][block] = {activation(2 * layer), activation(2 * layer + 1),
                                    convolution("convs1.", 1 + 2 * layer), convolution("convs2.", 1)};
    });
  }
};

AudioDecoder::AudioDecoder(const model::SafetensorsCheckpoint &checkpoint) : impl_(new Impl(checkpoint)) {}
AudioDecoder::~AudioDecoder() = default;

std::vector<float> AudioDecoder::decode(std::span<const float> latent) const {
  auto rows = static_cast<uint32_t>(latent.size() / (kSoundChannels * kSoundValues));
  if (!rows || latent.size() % (kSoundChannels * kSoundValues))
    throw std::invalid_argument("a sound's latent holds " + std::to_string(kSoundChannels * kSoundValues) +
                                " values a time, not " + std::to_string(latent.size()) + " in all");
  // The rows of each channel, of each of its residual blocks, and of what
  // these are computed through.
  std::array<AudioRows, kSoundChannels> signals;
  std::array<AudioRows, kSoundChannels * kBlocks> residuals, hidden;
  for (AudioRows &values : signals) values = allocateAudioRows(uint64_t{rows} * impl_->mostValues);
  for (AudioRows &values : residuals) values = allocateAudioRows(uint64_t{rows} * impl_->mostValues);
  for (AudioRows &values : hidden) values = allocateAudioRows(uint64_t{rows} * impl_->mostValues);

  for (uint32_t channel = 0; channel < kSoundChannels; ++channel)
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t value = 0; value < kSoundValues; ++value)
        signals[channel][uint64_t{row} * kSoundValues + value] =
            latent[(uint64_t{value} * kSoundChannels + channel) * rows + row] * impl_->deviations[value] +
            impl_->means[value];
  const auto apply = [&](const AudioActivation *activation, const AudioConvolution &convolution) {
    std::array<AudioPass, kSoundChannels> passes;
    for (uint32_t channel = 0; channel < kSoundChannels; ++channel)
      passes[channel] = {activation, &convolution, signals[channel].get(), nullptr, hidden[channel].get()};
    runAudioPasses(passes, rows);
    std::swap_ranges(signals.begin(), signals.end(), hidden.begin());
  };

  apply(nullptr, impl_->embedding);
  apply(nullptr, impl_->input);
  for (const Upsampler &stage : impl_->stages) {
    apply(nullptr, stage.upsampling);
    rows *= stage.rate;
    for (const auto &layers : stage.layers) {
      std::array<AudioPass, kSoundChannels * kBlocks> dilated, plain;
      for (uint32_t i = 0; i < kSoundChannels * kBlocks; ++i) {
        // The longest convolutions go first: none is left for one core at the end.
        const Layer &layer = layers[kBlocks - 1 - i / kSoundChannels];
        const float *input = (&layers == &stage.layers.front() ? signals[i % kSoundChannels] : residuals[i]).get();
        dilated[i] = {&layer.first, &layer.dilated, input, nullptr, hidden[i].get()};
        plain[i] = {&layer.second, &layer.plain, hidden[i].get(), input, residuals[i].get()};
      }
      runAudioPasses(dilated, rows);
      runAudioPasses(plain, rows);
    }
    parallelFor(kSoundChannels, [&](size_t channel, unsigned) {
      const float *first = residuals[channel].get(), *second = residuals[kSoundChannels + channel].get(),
                  *third = residuals[2 * kSoundChannels + channel].get();
      float *mean = signals[channel].get();
      for (uint64_t i = 0; i < uint64_t{rows} * stage.width; ++i) mean[i] = (first[i] + second[i] + third[i]) / 3.0f;
    });
  }
  apply(&impl_->activation, impl_->output);

  std::vector<float> samples(uint64_t{rows} * kSoundChannels);
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t channel = 0; channel < kSoundChannels; ++channel)
      samples[uint64_t{row} * kSoundChannels + channel] = std::clamp(signals[channel][row], -1.0f, 1.0f);
  return samples;
}

} // namespace splash::diffusion

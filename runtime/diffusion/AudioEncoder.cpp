#include "diffusion/AudioEncoder.hpp"

#include "ParallelFor.hpp"
#include "diffusion/AffineMap.hpp"
#include "diffusion/AudioConvolution.hpp"
#include "diffusion/AudioDecoder.hpp"
#include "diffusion/Latent.hpp"
#include "diffusion/StoredWeights.hpp"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <simd/simd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

// Each stage passes its rows through residual layers of these dilations and
// makes one row, twice as wide, of every so many.
constexpr std::array<uint32_t, 5> kStrides{2, 4, 4, 5, 5};
constexpr std::array<uint32_t, 3> kDilations{1, 3, 9};
constexpr uint32_t kTimeSamples = std::accumulate(kStrides.begin(), kStrides.end(), 1u, std::multiplies<>());
static_assert(kTimeSamples == kSoundRate / kSoundLatentRate);
constexpr uint32_t kHeads = 8;

// Each column has its own frequency; the amplitude is one over it.
struct Snake final {
  std::vector<float> frequency, amplitude;

  void operator()(const float *input, uint32_t, uint32_t first, uint32_t count, float *output) const {
    const size_t columns = frequency.size();
    input += first * columns;
    const auto at = [](const float *values) { return *reinterpret_cast<const simd_packed_float8 *>(values); };
    for (uint32_t row = 0; row < count; ++row, input += columns, output += columns)
      for (size_t column = 0; column < columns; column += 8)
        *reinterpret_cast<simd_packed_float8 *>(output + column) =
            snake(at(input + column), at(&frequency[column]), at(&amplitude[column]));
  }
};

AudioActivation loadSnake(const model::SafetensorsCheckpoint &checkpoint, const std::string &name, uint32_t columns) {
  Snake result{loadTensor(checkpoint, name, {1, columns, 1}).values, {}};
  for (const float frequency : result.frequency) result.amplitude.push_back(1.0f / (frequency + 1e-9f));
  return result;
}

// convolution(activation(rows)) or, if it adds, that and the rows that the
// layer before it took.
struct Layer final {
  AudioActivation activation;  // none before the first convolution
  AudioConvolution convolution;
  bool adds = false;
};

std::vector<Layer> loadLayers(const model::SafetensorsCheckpoint &checkpoint) {
  std::vector<Layer> layers;
  layers.push_back({{}, loadAudioConvolution(checkpoint, "encoder.block.0", 1, 0, 7)});
  uint32_t width = layers.front().convolution.outputs;
  if (width % 8) throw std::runtime_error("the audio encoder's encoder.block.0 does not make whole eights of channels");
  // The activation at `place` in a module, and the convolution after it.
  const auto add = [&](const std::string &module, uint32_t place, uint32_t outputs, uint32_t taps,
                       uint32_t dilation = 1, uint32_t stride = 1) {
    layers.push_back({loadSnake(checkpoint, module + std::to_string(place) + ".alpha", width),
                      loadAudioConvolution(checkpoint, module + std::to_string(place + 1), width, outputs, taps,
                                           dilation, stride)});
  };
  for (uint32_t stage = 0; stage < kStrides.size(); ++stage, width *= 2) {
    const std::string module = "encoder.block." + std::to_string(stage + 1) + ".block.";
    for (uint32_t block = 0; block < kDilations.size(); ++block) {
      const std::string inner = module + std::to_string(block) + ".block.";
      add(inner, 0, width, 7, kDilations[block]);
      add(inner, 2, width, 1);
      layers.back().adds = true;
    }
    add(module, 3, 2 * width, 2 * kStrides[stage], 1, kStrides[stage]);
  }
  add("encoder.block.", 6, width, 3);
  return layers;
}

struct LayerNorm final {
  std::vector<float> scale, shift;

  LayerNorm(const model::SafetensorsCheckpoint &checkpoint, const std::string &name, uint64_t columns)
      : scale(loadTensor(checkpoint, name + ".weight", {columns}).values),
        shift(loadTensor(checkpoint, name + ".bias", {columns}).values) {}

  [[nodiscard]] std::vector<float> apply(const float *rows, uint32_t count) const {
    const size_t columns = scale.size();
    std::vector<float> normalized(count * columns);
    parallelFor(count, [&](size_t row, unsigned) {
      const std::span<const float> values(rows + row * columns, columns);
      const double mean = std::accumulate(values.begin(), values.end(), 0.0) / double(columns);
      double variance = 0.0;
      for (const float value : values) variance += (value - mean) * (value - mean) / double(columns);
      const double inverse = 1.0 / std::sqrt(variance + 1e-5);
      for (size_t i = 0; i < columns; ++i)
        normalized[row * columns + i] = float((values[i] - mean) * inverse) * scale[i] + shift[i];
    });
    return normalized;
  }
};

// Makes the latent's values of the last convolution's rows:
//   y = skip(skipNorm(x)) + attended(attention(attentionNorm(x)))
//   mean(y + down(gelu(gate(m)) up(m))), m = innerNorm(gateNorm(y))
struct LatentBlock final {
  LayerNorm attentionNorm, skipNorm, gateNorm, innerNorm;
  AffineMap attention;  // to [query, key, value][head][values of a head]
  AffineMap attended, skip, gate, up, down, mean;

  LatentBlock(const model::SafetensorsCheckpoint &checkpoint, uint32_t width)
      : attentionNorm(checkpoint, "pre_block.norm1", width), skipNorm(checkpoint, "pre_block.norm3", width),
        gateNorm(checkpoint, "pre_block.norm2", kSoundValues),
        innerNorm(checkpoint, "pre_block.mlp.norm", kSoundValues),
        attention{loadTensor(checkpoint, "pre_block.attn.qkv.weight", {3 * width, width}).values, {}},
        attended(loadMap(checkpoint, "pre_block.attn.proj", kSoundValues, kSoundValues)),
        skip(loadMap(checkpoint, "pre_block.proj", kSoundValues, width)),
        gate(loadMap(checkpoint, "pre_block.mlp.w0", 0, kSoundValues)),
        up(loadMap(checkpoint, "pre_block.mlp.w1", gate.outputs(), kSoundValues)),
        down(loadMap(checkpoint, "pre_block.mlp.w2", kSoundValues, gate.outputs())),
        mean(loadMap(checkpoint, "mean_proj", kSoundValues, kSoundValues)) {
    for (const char *part : {"q_bias", "zero_k_bias", "v_bias"}) {
      const auto bias = loadTensor(checkpoint, std::string("pre_block.attn.") + part, {width}).values;
      attention.bias.insert(attention.bias.end(), bias.begin(), bias.end());
    }
  }

  // [count][kSoundValues]
  [[nodiscard]] std::vector<float> apply(const float *rows, uint32_t count) const {
    std::vector<float> values(uint64_t{count} * kSoundValues), sums(values.size());
    skip.apply(skipNorm.apply(rows, count).data(), count, values.data());
    attended.apply(attend(attentionNorm.apply(rows, count), count).data(), count, sums.data());
    for (size_t i = 0; i < values.size(); ++i) values[i] += sums[i];

    const std::vector<float> inner = innerNorm.apply(gateNorm.apply(values.data(), count).data(), count);
    std::vector<float> gates(count * gate.outputs()), hidden(gates.size());
    gate.apply(inner.data(), count, gates.data());
    up.apply(inner.data(), count, hidden.data());
    gelu(gates);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] *= gates[i];
    down.apply(hidden.data(), count, sums.data());
    for (size_t i = 0; i < values.size(); ++i) values[i] += sums[i];
    mean.apply(values.data(), count, sums.data());
    return sums;
  }

  // Attention of each row over itself and those before it, as the mean of the
  // heads and of neighbours in them that leaves kSoundValues.
  [[nodiscard]] std::vector<float> attend(const std::vector<float> &rows, uint32_t count) const {
    const size_t width = attention.inputs(), values = width / kHeads, neighbours = values / kSoundValues;
    std::vector<float> projected(count * attention.outputs()), shares(size_t{count} * count), sums(count * values);
    attention.apply(rows.data(), count, projected.data());
    for (uint32_t head = 0; head < kHeads; ++head) {
      const float *queries = &projected[head * values], *keys = queries + width;
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, count, values, 1.0f / std::sqrt(float(values)),
                  queries, 3 * width, keys, 3 * width, 0.0f, shares.data(), count);
      parallelFor(count, [&](size_t row, unsigned) {
        const std::span<float> line(&shares[row * count], count), seen = line.first(row + 1);
        const float greatest = std::ranges::max(seen);
        for (float &score : seen) score -= greatest;
        const int length = static_cast<int>(seen.size());
        vvexpf(seen.data(), seen.data(), &length);
        const float total = std::accumulate(seen.begin(), seen.end(), 0.0f);
        for (float &share : seen) share /= total;
        std::ranges::fill(line.subspan(seen.size()), 0.0f);
      });
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, values, count, 1.0f / float(kHeads * neighbours),
                  shares.data(), count, keys + width, 3 * width, 1.0f, sums.data(), values);
    }
    std::vector<float> means(uint64_t{count} * kSoundValues);
    for (size_t i = 0; i < sums.size(); ++i) means[i / neighbours] += sums[i];
    return means;
  }
};

} // namespace

struct AudioEncoder::Impl final {
  std::vector<float> means, deviations;
  std::vector<Layer> layers;
  LatentBlock latentBlock;

  explicit Impl(const model::SafetensorsCheckpoint &checkpoint)
      : means(loadTensor(checkpoint, "latents_mean", {kSoundValues}).values),
        deviations(loadTensor(checkpoint, "latents_std", {kSoundValues}).values), layers(loadLayers(checkpoint)),
        latentBlock(checkpoint, layers.back().convolution.outputs) {}
};

AudioEncoder::AudioEncoder(const model::SafetensorsCheckpoint &checkpoint) : impl_(new Impl(checkpoint)) {}
AudioEncoder::~AudioEncoder() = default;

std::vector<float> AudioEncoder::encode(std::span<const float> samples) const {
  if (samples.empty() || samples.size() % kSoundChannels)
    throw std::invalid_argument("a sound holds " + std::to_string(kSoundChannels) + " samples a time, not " +
                                std::to_string(samples.size()) + " in all");
  constexpr uint32_t kTimeValues = kSoundChannels * kTimeSamples;
  const auto times = static_cast<uint32_t>((samples.size() + kTimeValues - 1) / kTimeValues);
  uint32_t rows = times * kTimeSamples;
  // The rows a layer takes, and those it makes in the place of the ones that
  // the layer before it took. None has more values than the first makes.
  std::array<AudioRows, kSoundChannels> signals, made;
  const uint64_t most = uint64_t{rows} * impl_->layers.front().convolution.outputs;
  for (AudioRows &values : signals) values = allocateAudioRows(most);
  for (AudioRows &values : made) values = allocateAudioRows(most);
  for (uint32_t channel = 0; channel < kSoundChannels; ++channel)
    for (uint32_t row = 0; row < rows; ++row) {
      const size_t place = size_t{row} * kSoundChannels + channel;
      signals[channel][row] = place < samples.size() ? samples[place] : 0.0f;
    }

  for (const auto &[activation, convolution, adds] : impl_->layers) {
    std::array<AudioPass, kSoundChannels> passes;
    for (uint32_t channel = 0; channel < kSoundChannels; ++channel) {
      float *output = made[channel].get();
      passes[channel] = {activation ? &activation : nullptr, &convolution, signals[channel].get(),
                         adds ? output : nullptr, output};
    }
    runAudioPasses(passes, rows);
    rows /= convolution.stride;
    std::swap(signals, made);
  }

  std::vector<float> latent(uint64_t{times} * kSoundChannels * kSoundValues);
  for (uint32_t channel = 0; channel < kSoundChannels; ++channel) {
    const std::vector<float> values = impl_->latentBlock.apply(signals[channel].get(), times);
    for (uint32_t value = 0; value < kSoundValues; ++value)
      for (uint32_t time = 0; time < times; ++time)
        latent[(uint64_t{value} * kSoundChannels + channel) * times + time] =
            (values[uint64_t{time} * kSoundValues + value] - impl_->means[value]) / impl_->deviations[value];
  }
  return latent;
}

} // namespace splash::diffusion

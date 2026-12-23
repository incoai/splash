#include "diffusion/IdeogramDenoiser.hpp"

#include "ParallelFor.hpp"
#include "diffusion/IdeogramSequence.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/LevelModulation.hpp"
#include "diffusion/StoredWeights.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <format>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;
using model::SafetensorsCheckpoint;

constexpr double kRotaryBase = 5e6;
constexpr float kTextEpsilon = 1e-6f, kOutputEpsilon = 1e-6f;

// The layers that the CPU computes, but for the text's (Embeddings::writeText),
// and those of each block.
constexpr const char *kOutputIn = "input_proj", *kReferenceIn = "ref_latent_proj", *kTimeIn = "t_embedding.mlp_in",
                     *kTimeOut = "t_embedding.mlp_out", *kLevel = "adaln_proj", *kOutput = "final_layer.linear",
                     *kOutputScale = "final_layer.adaln_modulation";
std::string blockName(size_t block) { return "layers." + std::to_string(block) + "."; }
std::string modulationName(size_t block) { return blockName(block) + "adaln_modulation"; }

std::vector<BlockSource> blockSources(const SafetensorsCheckpoint &checkpoint) {
  std::vector<BlockSource> sources;
  while (checkpoint.find(blockName(sources.size()) + "attention.norm_q.weight")) {
    const std::string block = blockName(sources.size()), attention = block + "attention.",
                      feedForward = block + "feed_forward.";
    const auto whole = [&](const std::string &module) { return wholeModule(checkpoint, module); };
    sources.push_back({.attentionNorm = block + "attention_norm1.weight",
                       .feedForwardNorm = block + "ffn_norm1.weight",
                       .queryNorm = attention + "norm_q.weight",
                       .keyNorm = attention + "norm_k.weight",
                       .heads = {whole(attention + "qkv")},
                       .attention = {whole(attention + "o")},
                       .gate = {whole(feedForward + "w1"), whole(feedForward + "w3")},
                       .feedForward = {whole(feedForward + "w2")},
                       .attentionUpdateNorm = block + "attention_norm2.weight",
                       .feedForwardUpdateNorm = block + "ffn_norm2.weight"});
  }
  return sources;
}

BlockShape blockShape(const SafetensorsCheckpoint &checkpoint) {
  const auto rows = [&](const std::string &tensor) {
    return static_cast<uint32_t>(checkpoint.require(tensor).shape.at(0));
  };
  const uint32_t headSize = rows(blockName(0) + "attention.norm_q.weight"),
                 heads = rows(blockName(0) + "attention.qkv.weight") / 3 / headSize;
  return {.hidden = rows("input_proj.weight"),
          .feedForward = rows(blockName(0) + "feed_forward.w1.weight"),
          .queryHeads = heads,
          .keyHeads = heads,
          .headSize = headSize,
          .rotary = headSize,
          .updateNorms = true,
          .epsilon = 1e-5f};
}

// What a kind of row starts from: its layer, whose bias takes the learned rows
// that say of each whether it is the output's, and whether a reference's.
class Embeddings final {
public:
  Embeddings(const SafetensorsCheckpoint &checkpoint, std::span<const AdapterFile> adapters, uint64_t hidden)
      : checkpoint_(checkpoint), adapters_(adapters),
        output_(loadTensor(checkpoint, "embed_image_indicator.weight", {2, hidden}).values),
        reference_(loadTensor(checkpoint, "reference_latent_indicator.weight", {2, hidden}).values),
        hidden_(hidden) {}

  [[nodiscard]] AffineMap output() const { return latents(kOutputIn, kFlux2LatentChannels, 1, 0); }
  [[nodiscard]] AffineMap reference() const { return latents(kReferenceIn, 4 * kFlux2LatentChannels, 0, 1); }

  // Writes `count` tokens' rows from their states after each of `layers` layers,
  // `width` values one layer after another. The checkpoint has each value's layers
  // side by side instead. Its map takes 1 GB, of which this holds a part at a time.
  void writeText(const float *states, size_t count, size_t layers, size_t width, float *rows) const {
    constexpr uint32_t kOutputs = 512;
    const std::vector<float> norm = loadTensor(checkpoint_, "llm_cond_norm.weight", {layers * width}).values;
    for (uint32_t first = 0; first < hidden_; first += kOutputs) {
      const uint32_t outputs = std::min(kOutputs, static_cast<uint32_t>(hidden_) - first);
      AffineMap map = loadMap(checkpoint_, {"llm_cond_proj", first, outputs}, layers * width);
      std::vector<float> stored(layers * width);
      for (uint32_t output = 0; output < outputs; ++output) {
        float *const weights = &map.weights[output * stored.size()];
        std::copy_n(weights, stored.size(), stored.begin());
        for (size_t layer = 0; layer < layers; ++layer)
          for (size_t i = 0; i < width; ++i)
            weights[layer * width + i] = stored[i * layers + layer] * norm[i * layers + layer];
        map.bias[output] += output_[first + output] + reference_[first + output];
      }
      std::vector<float> part(count * outputs);
      map.applyNormalized(states, count, kTextEpsilon, false, part.data());
      for (size_t token = 0; token < count; ++token)
        std::copy_n(&part[token * outputs], outputs, rows + token * hidden_ + first);
    }
  }

private:
  [[nodiscard]] AffineMap latents(const char *module, uint32_t inputs, size_t output, size_t reference) const {
    AffineMap map = loadLayer(checkpoint_, adapters_, module, hidden_, inputs);
    orderInputs(map);
    for (size_t i = 0; i < hidden_; ++i)
      map.bias[i] += output_[output * hidden_ + i] + reference_[reference * hidden_ + i];
    return map;
  }

  const SafetensorsCheckpoint &checkpoint_;
  std::span<const AdapterFile> adapters_;
  std::vector<float> output_, reference_;  // of rows that are not, and of those that are
  uint64_t hidden_;
};

} // namespace

IdeogramDenoiser::IdeogramDenoiser(metal::MetalBackend &backend, model::SsdReaders &readers,
                                   std::shared_ptr<const SafetensorsCheckpoint> checkpoint,
                                   std::span<const AdapterFile> adapters, const AskedArithmetic &asked,
                                   bool ane, const std::optional<AneShare> &share)
    : Denoiser(backend, readers, checkpoint, adapters, blockShape(*checkpoint), blockSources(*checkpoint), asked) {
  std::map<std::string, Fp32Weights> layers;
  if (!adapters.empty()) {
    // Diffusers holds as three modules what the checkpoint joins, and has another
    // name for the attention's output.
    for (const char *layer : {kOutputIn, kReferenceIn, kTimeIn, kTimeOut, kLevel, kOutput, kOutputScale})
      layers[layer];
    const uint32_t outputs = shape_.queryHeads * shape_.headSize;
    for (size_t block = 0; block < sources_.size(); ++block) {
      const std::string attended = blockName(block) + "attention.";
      names_[attended + "to_q"] = {attended + "qkv", 0, outputs};
      names_[attended + "to_k"] = {attended + "qkv", outputs, outputs};
      names_[attended + "to_v"] = {attended + "qkv", 2 * outputs, outputs};
      names_[attended + "to_out.0"] = {attended + "o", 0, shape_.hidden};
      layers[modulationName(block)];
    }
  }
  finish(layers, ane, share);
}

// Of Qwen3-VL 8B's 36: the first, every third after it, and the last.
std::vector<uint32_t> IdeogramDenoiser::textLayers() const {
  return {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36};
}

uint64_t IdeogramDenoiser::workingBytes(const Request &request) const {
  auto rows = static_cast<uint32_t>(request.tokens.size()) - request.unread +
              IdeogramSequence::outputRows(pictureSize(request));
  for (const Request::Reference &reference : request.references)
    rows += IdeogramSequence::referenceRows(latentSize(reference));
  return stepBytes(rows) + request.steps.size() * blockTableBytes(shape_.hidden, sources_.size());
}

uint32_t IdeogramDenoiser::channels() const { return kFlux2LatentChannels; }

Sequence IdeogramDenoiser::sequenceOf(const Request &request, const MetalBuffer &text,
                                      std::span<const Given> given) const {
  std::vector<LatentSize> references;
  for (const Given &each : given) references.push_back(each.latent.size);
  IdeogramSequence sequence(static_cast<uint32_t>(request.tokens.size() - request.unread), references,
                            pictureSize(request));
  const std::span<const float> states = floats(text);
  sequence.stretches.front().values = states.subspan(states.size() / request.tokens.size() * request.unread);
  for (size_t index = 0; index < given.size(); ++index) {
    std::vector<float> latent = given[index].latent.video;
    toIdeogramStatistics(latent);
    sequence.give(sequence.stretches[1 + index], ideogramReferenceRows(latent, references[index]));
  }
  return sequence;
}

std::vector<float> IdeogramDenoiser::rowsOf(const Latent &latent) const {
  return placesOf(latent.video, kFlux2LatentChannels);
}

Latent IdeogramDenoiser::latentOf(std::span<const float> rows, const LatentSize &size) const {
  return {size, channelsOf(rows, kFlux2LatentChannels), {}};
}

void IdeogramDenoiser::toCodec(std::span<float> latent) const { fromIdeogramStatistics(latent); }

void IdeogramDenoiser::reorder(Stretch::Of of, std::span<float> values, uint32_t rows, bool out) const {
  if (!rows || values.size() % rows)
    throw std::invalid_argument(std::format("{} rows do not have as many values each of {}", rows, values.size()));
  if (of != Stretch::Of::Text) return ideogramReorder(values, rows, out);
  // The states of a token after each layer, which the checkpoint has value by value.
  const size_t layers = textLayers().size(), width = values.size() / rows / layers;
  parallelFor(rows, [&](size_t row, unsigned) {
    const std::span<float> to = values.subspan(row * layers * width, layers * width);
    const std::vector<float> from(to.begin(), to.end());
    if (out) vDSP_mtrans(from.data(), 1, to.data(), 1, width, layers);
    else vDSP_mtrans(from.data(), 1, to.data(), 1, layers, width);
  });
}

std::vector<IdeogramDenoiser::Level> IdeogramDenoiser::loadLevels(std::span<const float> sigmas) const {
  const uint64_t hidden = shape_.hidden;
  std::vector<std::vector<float>> known;
  {
    const AffineMap first = load(kTimeIn, hidden, hidden), second = load(kTimeOut, hidden, hidden),
                    projection = load(kLevel, 0, hidden);
    for (const float sigma : sigmas) known.push_back(ideogramLevel(first, second, projection, sigma));
  }
  const size_t inputs = known.front().size();
  std::vector<BlockTables> tables = blockTables(
      backend_, hidden, sources_.size(), [&](size_t block) { return load(modulationName(block), 4 * hidden, inputs); },
      known);
  std::vector<Level> levels;
  AffineMap output = load(kOutput, kFlux2LatentChannels, hidden);
  orderOutputs(output);
  const AffineMap outputScale = load(kOutputScale, hidden, inputs);
  for (size_t level = 0; level < known.size(); ++level) {
    silu(known[level]);  // for the output layer alone
    levels.push_back({std::move(tables[level]), levelOutputMap(output, outputScale, known[level])});
  }
  return levels;
}

class IdeogramDenoiser::HeldPicture final : public Held {
public:
  HeldPicture(IdeogramDenoiser &denoiser, const Sequence &sequence);
  std::vector<float> velocity(std::span<const float> values, const Step &step, const BlockStack::Finished &finished,
                              bool again) override;
  void blocks(const std::string &list, const BlockStack::Part &part, const Residual &residual, const Step &step,
              const BlockStack::Finished &finished) override;
  uint32_t turns() const override { return of_.blocks(); }

private:
  // Runs blocks over the residual that `write` fills.
  void run(const Level &level, const std::function<void()> &write, const BlockStack::Finished &finished, bool again,
           const BlockStack::Part &part = {});

  IdeogramDenoiser &of_;
  std::vector<float> started_;  // the residual that all rows but the output's start every step from
  uint32_t outputRows_ = 0;     // the output's, which are the last
  AffineMap embed_;
  BlockRows rows_;
  std::shared_ptr<const Block> block_;
};

std::unique_ptr<Denoiser::Held> IdeogramDenoiser::hold(const Sequence &sequence) {
  return std::make_unique<HeldPicture>(*this, sequence);
}

IdeogramDenoiser::HeldPicture::HeldPicture(IdeogramDenoiser &denoiser, const Sequence &sequence) : of_(denoiser) {
  using enum Stretch::Of;
  const auto output = std::ranges::find(sequence.stretches, Output, &Stretch::of);
  if (output == sequence.stretches.end() || output + 1 != sequence.stretches.end() ||
      std::ranges::any_of(sequence.stretches,
                          [](const Stretch &stretch) { return stretch.of == Filler || stretch.most < 1.0f; }))
    throw std::invalid_argument("Ideogram's model makes one output after all else, at one noise level");
  if (!sequence.controls.empty()) throw std::invalid_argument("Splash knows no ControlNets of Ideogram's model");
  const auto count = static_cast<uint32_t>(sequence.positions.size());
  const uint64_t hidden = of_.shape_.hidden;
  of_.prepare(count);
  of_.stack()->makeRoom(of_.runBytes(count));

  outputRows_ = output->rows;
  started_.resize((count - outputRows_) * hidden);
  const Embeddings embeddings(*of_.checkpoint_, of_.files_, hidden);
  std::optional<AffineMap> reference;
  float *to = started_.data();
  for (const Stretch &stretch : std::span(sequence.stretches.begin(), output)) {
    if (stretch.of == Text) {
      const size_t layers = of_.textLayers().size();
      embeddings.writeText(stretch.values.data(), stretch.rows, layers, stretch.values.size() / stretch.rows / layers,
                           to);
    } else {
      if (!reference) reference = embeddings.reference();
      embed(*reference, stretch.values, stretch.rows, to);
    }
    to += stretch.rows * hidden;
  }
  reference.reset();
  embed_ = embeddings.output();

  rows_ = blockRows(of_.backend_, of_.shape_, count);
  writeInterleavedRotary(sequence.positions, axisFrequencies(of_.shape_.rotary, kRotaryBase), floats(rows_.angles));
  block_ = of_.blockOf(rows_.rows);
  of_.stack()->readAhead();
}

void IdeogramDenoiser::HeldPicture::run(const Level &level, const std::function<void()> &write,
                                        const BlockStack::Finished &finished, bool again,
                                        const BlockStack::Part &part) {
  const auto encode = [&](metal::CommandGraph &graph, uint32_t index, const BlockWeights &weights) {
    block_->add(graph, weights, level.modulation[index], rows_, of_.updatesOf(index));
  };
  of_.run(write, encode, finished, again, {.rows = rows_.rows, .keys = rows_.rows}, part);
}

std::vector<float> IdeogramDenoiser::HeldPicture::velocity(std::span<const float> values, const Step &step,
                                                           const BlockStack::Finished &finished, bool again) {
  const Level &level = of_.levels_.at(step);
  float *const residual = floats(rows_.residual).data(), *const output = residual + started_.size();
  const auto write = [&] {
    std::ranges::copy(started_, residual);
    embed(embed_, values, outputRows_, output);
  };
  run(level, write, finished, again);
  std::vector<float> velocity(values.size());
  level.output.applyNormalized(output, outputRows_, kOutputEpsilon, true, velocity.data());
  return velocity;
}

void IdeogramDenoiser::HeldPicture::blocks(const std::string &list, const BlockStack::Part &part,
                                           const Residual &residual, const Step &step,
                                           const BlockStack::Finished &finished) {
  const List layers{0, list == "layers" ? of_.blocks() : 0, rows_.rows};
  const BlockStack::Part run = among(layers, part, residual.rows);
  this->run(of_.levels_.at(step), [&] { residual.read(0, floats(rows_.residual)); }, finished, true, run);
  residual.write(0, floats(rows_.residual));
}

} // namespace splash::diffusion

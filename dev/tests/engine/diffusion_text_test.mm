// diffusion::TextEncoder against an fp64 reference of Qwen3-VL on a synthetic
// checkpoint of four narrow layers: every row's states for a prompt of text,
// and for one of text around a picture and two frames of a video, whose tokens
// rotate by their place in the picture, take the vision tower's embeddings and
// gain the rows of its three DeepStack mergers after the first three layers. A
// picture given as two equal frames changes no bit of them. The tower has its
// size but no weights in its blocks, only the biases that end them, each its
// own, so that a merger that follows another block shows as wrong rows. The
// same of a checkpoint as Qwen-Image's, whose embeddings and layers are int8,
// which costs the states no more than bf16 does, and whose tower has other
// names. A prompt of text for Qwen3, whose checkpoint has no
// tower and which rotates by another base, up to a layer that is not its last,
// and the states after several of its layers. The same prompts as rows that
// another program gives with their places and with what their pictures add, also
// with tensors in place of the file's, which the program gives once, and with a
// LoRA of every projection of a layer. Then the prompt's progress, and what the
// encoder refuses.
//
//   diffusion-text METALLIB
#include "DiffusionCheckpoint.hpp"
#include "DiffusionReference.hpp"
#include "TestCheckpoint.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "diffusion/StoredWeights.hpp"
#include "diffusion/TextEncoder.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <numbers>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace splash;
using diffusion::kPictureToken;
using diffusion::Picture;
using test::rejects;
using test::require;
using test::Matrix;

constexpr diffusion::BlockShape kShape{.hidden = 256,
                                       .feedForward = 512,
                                       .queryHeads = 4,
                                       .keyHeads = 1,
                                       .headSize = 128,
                                       .rotary = 128,
                                       .epsilon = 1e-6f};
constexpr uint32_t kHidden = kShape.hidden, kFeedForward = kShape.feedForward, kLayers = 4, kHead = kShape.headSize,
                   kQueries = kShape.queryHeads * kHead, kKeys = kShape.keyHeads * kHead;
// The prompts' words are the vocabulary's first; the rest of it is zeros.
constexpr uint32_t kWords = 64, kVocabulary = kPictureToken + 1;
constexpr ops::VisionLayout kTower = ops::visionLayout(ops::VisionTower::Qwen, kHidden);
constexpr std::array<uint32_t, 3> kMergerBlocks{8, 16, 24};

// The text encoders, each as its denoiser's checkpoint stores it.
enum class Kind { MiniMax, QwenImage, Qwen3 };

class Model final {
public:
  Model(const std::filesystem::path &directory, Kind kind) : rotaryBase(kind == Kind::Qwen3 ? 1e6 : 5e6) {
    add("model.embed_tokens.weight", {kVocabulary, kHidden}, 0.0, 1.0, kWords);
    if (kind == Kind::QwenImage) quantize();
    const auto layerMatrix = [&](const std::string &name, uint32_t outputs, uint32_t inputs) {
      matrix(name, outputs, inputs);
      if (kind == Kind::QwenImage) quantize();
    };
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      const std::string at = "model.layers." + std::to_string(layer) + ".", attention = at + "self_attn.";
      for (const char *name : {"input_layernorm", "post_attention_layernorm"}) norm(at + name, kHidden);
      for (const char *name : {"q_norm", "k_norm"}) norm(attention + name, kHead);
      layerMatrix(attention + "q_proj", kQueries, kHidden);
      layerMatrix(attention + "k_proj", kKeys, kHidden);
      layerMatrix(attention + "v_proj", kKeys, kHidden);
      layerMatrix(attention + "o_proj", kHidden, kQueries);
      layerMatrix(at + "mlp.gate_proj", kFeedForward, kHidden);
      layerMatrix(at + "mlp.up_proj", kFeedForward, kHidden);
      layerMatrix(at + "mlp.down_proj", kHidden, kFeedForward);
    }
    if (kind != Kind::Qwen3) addTower();
    for (test::SyntheticTensor &tensor : file_)
      if (kind == Kind::QwenImage && tensor.name.starts_with("visual.")) tensor.name.insert(0, "model.");
    test::writeSyntheticShard(directory / "model.safetensors", file_);
    file_.clear();
  }

  const double rotaryBase;

  [[nodiscard]] const Matrix &operator[](const std::string &name) const { return values_.at(name); }
  // A module's weight without a bias, which another takes the place of.
  [[nodiscard]] test::ReferenceProjection projection(const std::string &module, uint32_t inputs) const {
    const Matrix &weight = (*this)[module + ".weight"];
    return {weight, Matrix(weight.size() / inputs)};
  }
  void replace(const std::string &module, Matrix weight) { values_.at(module + ".weight") = std::move(weight); }
  // rows W^T + bias, of a module whose first rows of W alone are filled.
  [[nodiscard]] Matrix project(const std::string &name, const Matrix &rows, uint32_t inputs, uint32_t outputs) const {
    const Matrix &weight = (*this)[name + ".weight"], &bias = (*this)[name + ".bias"];
    const size_t count = rows.size() / inputs;
    Matrix result(count * outputs);
    for (size_t row = 0; row < count; ++row)
      for (uint32_t n = 0; n < outputs; ++n) {
        double sum = bias[n];
        if (n < weight.size() / inputs)
          for (uint32_t k = 0; k < inputs; ++k) sum += rows[row * inputs + k] * weight[uint64_t{n} * inputs + k];
        result[row * outputs + n] = sum;
      }
    return result;
  }

private:
  void addTower() {
    add("visual.patch_embed.proj.weight", {kTower.hiddenSize, 3, 2, 16, 16}, 0.0, 0.1);
    bias("visual.patch_embed.proj", kTower.hiddenSize);
    // The later the larger, for each to count among those before it.
    for (uint32_t block = 0; block < kTower.depth; ++block)
      add("visual.blocks." + std::to_string(block) + ".mlp.linear_fc2.bias", {kTower.hiddenSize}, 0.0,
          0.05 * (block + 1));
    merger("visual.merger", kTower.hiddenSize);
    for (size_t index = 0; index < kMergerBlocks.size(); ++index)
      merger("visual.deepstack_merger_list." + std::to_string(index), kTower.mergedHiddenSize);
    for (test::SyntheticTensor &tensor : test::visionTensors(kTower)) {
      tensor.name.replace(0, std::string("vision_tower").size(), "visual");
      if (!values_.contains(tensor.name)) file_.push_back(std::move(tensor));
    }
  }
  void norm(const std::string &name, uint32_t width) { add(name + ".weight", {width}, 1.0, 0.2); }
  void bias(const std::string &name, uint32_t outputs) { add(name + ".bias", {outputs}, 0.0, 0.3); }
  void matrix(const std::string &name, uint32_t outputs, uint32_t inputs, uint32_t filled = ~0u) {
    add(name + ".weight", {outputs, inputs}, 0.0, 1.0 / std::sqrt(inputs), filled);
  }
  void merger(const std::string &name, uint32_t width) {
    norm(name + ".norm", width);
    bias(name + ".norm", width);
    // Enough rows to read every input.
    matrix(name + ".linear_fc1", kTower.mergedHiddenSize, kTower.mergedHiddenSize, 64);
    bias(name + ".linear_fc1", kTower.mergedHiddenSize);
    matrix(name + ".linear_fc2", kHidden, kTower.mergedHiddenSize);
    bias(name + ".linear_fc2", kHidden);
  }
  // A bf16 tensor of random values in its first `filled` rows and zeros in
  // the others.
  void add(const std::string &name, std::vector<uint64_t> shape, double mean, double deviation, uint32_t filled = ~0u) {
    uint64_t width = 1;
    for (size_t i = 1; i < shape.size(); ++i) width *= shape[i];
    const Matrix &values = values_[name] =
        test::randomBf16(random_, std::min<uint64_t>(filled, shape[0]) * width, deviation, mean);
    std::vector<__bf16> stored(values.begin(), values.end());
    stored.resize(shape[0] * width);
    const auto *bytes = reinterpret_cast<const uint8_t *>(stored.data());
    file_.push_back({name, "BF16", std::move(shape), {bytes, bytes + stored.size() * 2}});
  }

  // Stores the last tensor so far, a module's weight, as int8 rows.
  void quantize() {
    const std::string weight = file_.back().name, module = weight.substr(0, weight.rfind('.'));
    const uint64_t rows = file_.back().shape[0], width = file_.back().shape[1];
    auto [codes, scales] = test::quantizeRotated(values_[weight], width);
    codes.resize(rows * width);
    scales.resize(rows);
    const std::string quantization = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
    const auto *scaleBytes = reinterpret_cast<const uint8_t *>(scales.data());
    file_.back().dtype = "I8";
    file_.back().data.assign(codes.begin(), codes.end());
    file_.push_back({module + ".weight_scale", "F32", {rows, 1},
                     {scaleBytes, scaleBytes + scales.size() * sizeof(float)}});
    file_.push_back({module + ".comfy_quant", "U8", {quantization.size()},
                     {quantization.begin(), quantization.end()}});
  }

  std::mt19937 random_{7};
  std::map<std::string, Matrix> values_;
  std::vector<test::SyntheticTensor> file_;
};

using Position = std::array<uint32_t, 3>;  // time, row, column

// The angles of rows at `positions`. Pair i of a head turns by the position on
// one axis: time, row and column in turn up to pair 60, and time from there.
Matrix rotary(const std::vector<Position> &positions, double base) {
  Matrix angles;
  for (const Position &position : positions)
    for (uint32_t i = 0; i < kHead; ++i) {
      const uint32_t pair = i % (kHead / 2);
      const double angle = position[pair < 60 ? pair % 3 : 0] / std::pow(base, pair / 64.0);
      angles.push_back(i < kHead / 2 ? std::cos(angle) : std::sin(angle));
    }
  return angles;
}

test::ReferenceBlock layerBlock(const Model &model, uint32_t layer) {
  const std::string at = "model.layers." + std::to_string(layer) + ".", attention = at + "self_attn.";
  // The outputs of modules without biases, one after another.
  const auto joined = [&](std::initializer_list<std::string> modules, uint32_t inputs) {
    Matrix matrix;
    for (const std::string &module : modules) {
      const Matrix &weight = model[module + ".weight"];
      matrix.insert(matrix.end(), weight.begin(), weight.end());
    }
    Matrix bias(matrix.size() / inputs);
    return test::ReferenceProjection{std::move(matrix), std::move(bias)};
  };
  return {.attentionNorm = model[at + "input_layernorm.weight"],
          .feedForwardNorm = model[at + "post_attention_layernorm.weight"],
          .queryNorm = model[attention + "q_norm.weight"],
          .keyNorm = model[attention + "k_norm.weight"],
          .heads = joined({attention + "q_proj", attention + "k_proj", attention + "v_proj"}, kHidden),
          .attention = joined({attention + "o_proj"}, kQueries),
          .gate = joined({at + "mlp.gate_proj", at + "mlp.up_proj"}, kHidden),
          .feedForward = joined({at + "mlp.down_proj"}, kFeedForward)};
}

// A merger's rows of patches' hidden states, normalized `width` at a time.
Matrix merge(const Model &model, const std::string &name, Matrix hidden, uint32_t width) {
  for (size_t start = 0; start < hidden.size(); start += width) {
    double mean = 0.0, variance = 0.0;
    for (uint32_t i = 0; i < width; ++i) mean += hidden[start + i] / width;
    for (uint32_t i = 0; i < width; ++i) variance += std::pow(hidden[start + i] - mean, 2) / width;
    for (uint32_t i = 0; i < width; ++i)
      hidden[start + i] = (hidden[start + i] - mean) / std::sqrt(variance + 1e-6) * model[name + ".norm.weight"][i] +
                          model[name + ".norm.bias"][i];
  }
  Matrix up = model.project(name + ".linear_fc1", hidden, kTower.mergedHiddenSize, kTower.mergedHiddenSize);
  for (double &value : up) value *= 0.5 * std::erfc(-value / std::numbers::sqrt2);
  return model.project(name + ".linear_fc2", up, kTower.mergedHiddenSize, kHidden);
}

// What the tower makes of a picture: its tokens' embeddings, and the rows
// they gain after each of the first layers.
struct Seen final {
  Matrix embeddings;
  std::array<Matrix, kMergerBlocks.size()> gains;
};
Seen see(const Model &model, const Picture &picture) {
  // Patches of 16 x 16 pixels, those of a token's 2 x 2 one after another,
  // each [channel][frame][y][x] with a picture's one frame as both.
  Matrix patches;
  for (uint32_t row = 0; row < picture.height; row += 32)
    for (uint32_t column = 0; column < picture.width; column += 32)
      for (uint32_t patch = 0; patch < 4; ++patch)
        for (uint32_t value = 0; value < kTower.patchDimension; ++value) {
          const uint32_t y = row + patch / 2 * 16 + value / 16 % 16, x = column + patch % 2 * 16 + value % 16;
          const uint32_t top = value / 256 % 2 * (picture.frames - 1) * picture.height;
          patches.push_back(picture.pixels[((top + y) * picture.width + x) * 3 + value / 512] / 127.5 - 1.0);
        }
  Matrix hidden = model.project("visual.patch_embed.proj", patches, kTower.patchDimension, kTower.hiddenSize);
  Seen seen;
  for (uint32_t block = 0; block < kTower.depth; ++block) {
    const Matrix &bias = model["visual.blocks." + std::to_string(block) + ".mlp.linear_fc2.bias"];
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += bias[i % bias.size()];
    for (size_t index = 0; index < kMergerBlocks.size(); ++index)
      if (kMergerBlocks[index] == block)
        seen.gains[index] = merge(model, "visual.deepstack_merger_list." + std::to_string(index), hidden,
                                  kTower.mergedHiddenSize);
  }
  seen.embeddings = merge(model, "visual.merger", hidden, kTower.hiddenSize);
  return seen;
}

struct Prompt final {
  std::vector<uint32_t> tokens;
  std::vector<Position> positions;
  std::vector<Picture> pictures;
  std::vector<uint32_t> firstTokens;  // of each picture
  std::mt19937 random{11};

  void text(uint32_t count) {
    for (uint32_t i = 0; i < count; ++i, ++next) {
      tokens.push_back(random() % kWords);
      positions.push_back({next, next, next});
    }
  }
  // A picture of tokens, between the words that start and end it.
  void picture(uint32_t rows, uint32_t columns, uint32_t frames) {
    text(1);
    firstTokens.push_back(static_cast<uint32_t>(tokens.size()));
    for (uint32_t token = 0; token < rows * columns; ++token) {
      tokens.push_back(kPictureToken);
      positions.push_back({next, next + token / columns, next + token % columns});
    }
    next += std::max(rows, columns);
    text(1);
    Picture &picture = pictures.emplace_back(Picture{columns * 32, rows * 32, {}, frames});
    for (uint32_t i = 0; i < picture.width * picture.height * 3 * frames; ++i)
      picture.pixels.push_back(uint8_t(random()));
  }

private:
  uint32_t next = 0;
};

// The states after each of `layers` layers, one layer's after another's.
Matrix reference(const Model &model, const Prompt &prompt, const std::vector<uint32_t> &layers) {
  const auto count = static_cast<uint32_t>(prompt.tokens.size());
  test::ReferenceRows rows{count, {}, std::vector<diffusion::RowClass>(count), rotary(prompt.positions, model.rotaryBase)};
  for (uint32_t row = 0; row < count; ++row) rows.attended.push_back(test::rowRange(0, row + 1));
  Matrix &states = rows.residual;
  for (const uint32_t token : prompt.tokens)
    for (uint32_t i = 0; i < kHidden; ++i)
      states.push_back(token == kPictureToken ? 0.0 : model["model.embed_tokens.weight"][token * kHidden + i]);
  std::vector<Seen> seen;
  for (const Picture &picture : prompt.pictures) seen.push_back(see(model, picture));
  const auto gain = [&](size_t picture, const Matrix &gained) {
    for (size_t i = 0; i < gained.size(); ++i) states[prompt.firstTokens[picture] * kHidden + i] += gained[i];
  };
  for (size_t i = 0; i < seen.size(); ++i) gain(i, seen[i].embeddings);
  Matrix taken;
  for (uint32_t layer = 0; layer < layers.back(); ++layer) {
    layerBlock(model, layer).run(kShape, test::plainModulation(kHidden), rows);
    for (size_t i = 0; i < seen.size(); ++i)
      if (layer < kMergerBlocks.size()) gain(i, seen[i].gains[layer]);
    if (std::ranges::count(layers, layer + 1)) taken.insert(taken.end(), states.begin(), states.end());
  }
  return taken;
}

// The states of the prompt as rows, once they are the reference's.
void runRows(diffusion::TextEncoder &encoder, const Model &model, const Prompt &prompt, const std::string &name,
             const std::vector<uint32_t> &layers, const std::vector<diffusion::BlockAdapters> &adapters = {}) {
  const size_t count = prompt.tokens.size();
  std::vector<float> values, features;
  for (const uint32_t token : prompt.tokens)
    for (uint32_t i = 0; i < kHidden; ++i)
      values.push_back(token == kPictureToken ? 0.0f : model["model.embed_tokens.weight"][token * kHidden + i]);
  std::vector<diffusion::Position> positions;
  for (const auto &[time, row, column] : prompt.positions)
    positions.push_back({double(time), double(row), double(column)});
  std::vector<uint32_t> shown;
  std::vector<Seen> seen;
  for (size_t i = 0; i < prompt.pictures.size(); ++i) {
    const Matrix &embeddings = seen.emplace_back(see(model, prompt.pictures[i])).embeddings;
    const uint32_t first = prompt.firstTokens[i], rows = static_cast<uint32_t>(embeddings.size() / kHidden);
    std::ranges::copy(embeddings, &values[first * kHidden]);
    for (uint32_t row = 0; row < rows; ++row) shown.push_back(first + row);
  }
  for (size_t layer = 0; layer < kMergerBlocks.size(); ++layer)
    for (const Seen &picture : seen)
      features.insert(features.end(), picture.gains[layer].begin(), picture.gains[layer].end());
  uint32_t done = 0;
  const metal::MetalBuffer states = encoder.encode({values, positions, shown, features}, layers, adapters,
                                                   [&](uint32_t layer, double) { done += layer == done; });
  require(done == layers.back(), name + ": progress did not count every layer");
  Matrix expected = reference(model, prompt, layers);
  if (!layers.front()) expected.insert(expected.begin(), values.begin(), values.end());
  const auto held = diffusion::floats(states);
  require(held.size() == expected.size(), name + ": states of another size");
  const auto [row, error] = test::worstRow({held.begin(), held.end()}, expected, kHidden);
  std::printf("%s: %zu rows, off by %.4f at most (row %zu)\n", name.c_str(), count, error, row);
  require(error < 0.01, name + ": a row's states differ from the reference");
}

// The checkpoint with tensors of a small file in place of its own, as another
// program gives them. `asked` counts how often.
std::shared_ptr<const model::SafetensorsCheckpoint>
replaced(const std::shared_ptr<const model::SafetensorsCheckpoint> &checkpoint, const std::filesystem::path &file,
         std::atomic<uint32_t> &asked) {
  const auto small = std::make_shared<const model::SafetensorsCheckpoint>(file);
  std::vector<model::SafetensorsCheckpoint::Tensor> tensors;
  for (const std::string &name : small->names(""))
    tensors.push_back({name, small->require(name).dtype, small->require(name).shape});
  return std::make_shared<const model::SafetensorsCheckpoint>(
      "a program's", tensors, [small, tensors, &asked](size_t tensor, uint64_t offset, std::span<uint8_t> bytes) {
        ++asked;
        small->require(tensors[tensor].name).read(offset, bytes);
      }, checkpoint);
}

// Rows by the weights of a checkpoint, of which a program changes some.
void runChanged(metal::MetalBackend &backend, model::SsdReaders &readers, Model model, const Prompt &prompt,
                const std::filesystem::path &directory, const std::string &name, bool int8) {
  std::mt19937 random(5);
  const std::string layer = "model.layers.1.";
  test::RandomWeights weights(random);
  const auto replace = [&](const std::string &module, uint32_t outputs, uint32_t inputs) {
    model.replace(module, int8 ? weights.int8Layer(module, outputs, inputs).matrix
                               : weights.layer(module, outputs, inputs).matrix);
  };
  replace(layer + "self_attn.k_proj", kKeys, kHidden);
  replace("model.layers.2.mlp.down_proj", kHidden, kFeedForward);
  model.replace(layer + "input_layernorm", weights.norm(layer + "input_layernorm", kHidden));
  weights.write(directory / "changed.safetensors");
  std::atomic<uint32_t> asked = 0;
  diffusion::TextEncoder encoder(
      backend, readers,
      replaced(std::make_shared<const model::SafetensorsCheckpoint>(directory / "model.safetensors"),
               directory / "changed.safetensors", asked));
  runRows(encoder, model, prompt, name + ", with tensors of a program", {kLayers});
  const size_t updatable = encoder.updatable().size();
  require(updatable == 7 * kLayers, name + ": LoRAs may change " + std::to_string(updatable) + " modules");

  test::RandomWeights lora(random);
  const std::pair<std::string, uint32_t> projections[] = {
      {"self_attn.q_proj", kHidden}, {"self_attn.k_proj", kHidden}, {"self_attn.v_proj", kHidden},
      {"self_attn.o_proj", kQueries}, {"mlp.gate_proj", kHidden}, {"mlp.up_proj", kHidden},
      {"mlp.down_proj", kFeedForward}};
  for (const auto &[projection, inputs] : projections) {
    test::ReferenceProjection adapted = model.projection(layer + projection, inputs);
    lora.adapt(adapted, layer + projection, 0.5);
    model.replace(layer + projection, adapted.matrix);
  }
  lora.write(directory / "lora.safetensors");
  const diffusion::AdapterFile file{directory / "lora.safetensors"};
  const std::vector<diffusion::BlockAdapters> adapters = encoder.updatesBy({&file, 1});
  const uint32_t before = asked;
  runRows(encoder, model, prompt, name + ", and with a LoRA", {2, kLayers}, adapters);
  require(before && asked == before, name + ": a second text asked for the program's tensors again");
}

// The rows of a prompt's words and of its pictures as the encoder sees each of these
// alone, which are to have the very states of the prompt's tokens.
void runSeen(diffusion::TextEncoder &encoder, const Model &model, const Prompt &prompt,
             const std::vector<float> &states) {
  std::vector<float> values, features;
  std::vector<uint32_t> shown;
  for (const uint32_t token : prompt.tokens)
    for (uint32_t i = 0; i < kHidden; ++i)
      values.push_back(token == kPictureToken ? 0.0f : model["model.embed_tokens.weight"][token * kHidden + i]);
  std::vector<metal::MetalBuffer> seen;
  static_cast<void>(encoder.giveBack(UINT64_MAX));
  for (size_t i = 0; i < prompt.pictures.size(); ++i) {
    uint32_t blocks = 0;
    seen.push_back(encoder.see(prompt.pictures[i], [&](uint32_t done, uint32_t total) {
      require(done == ++blocks && total == kTower.depth, "a picture's progress did not count every block");
    }));
    const auto rows = diffusion::floats(seen.back()).first(diffusion::floats(seen.back()).size() / 4);
    std::ranges::copy(rows, &values[prompt.firstTokens[i] * kHidden]);
    for (uint32_t row = 0; row < rows.size() / kHidden; ++row) shown.push_back(prompt.firstTokens[i] + row);
  }
  for (size_t layer = 1; layer <= kMergerBlocks.size(); ++layer)
    for (const metal::MetalBuffer &picture : seen) {
      const auto all = diffusion::floats(picture);
      const auto gained = all.subspan(layer * all.size() / 4, all.size() / 4);
      features.insert(features.end(), gained.begin(), gained.end());
    }
  std::vector<diffusion::Position> positions;
  for (const auto &[time, row, column] : prompt.positions)
    positions.push_back({double(time), double(row), double(column)});
  const metal::MetalBuffer made = encoder.encode({values, positions, shown, features}, {}, {}, {});
  require(std::ranges::equal(diffusion::floats(made), states), "pictures seen alone give other states");
  // The tower goes as a text comes, and is what is given back first.
  const uint64_t layers = encoder.giveBack(UINT64_MAX);
  const auto see = [&] { static_cast<void>(encoder.see(prompt.pictures[0], [](auto...) {})); };
  see();
  const uint64_t tower = encoder.giveBack(1);
  require(layers && tower > layers && !encoder.giveBack(1), "the tower did not stay for the next picture alone");
  see();
  static_cast<void>(encoder.encode({values, positions, shown, features}, {}, {}, {}));
  require(encoder.giveBack(UINT64_MAX) == layers, "the tower stayed beside the layers");
}

// The prompt's states after each of `layers` layers, once they are the
// reference's.
std::vector<float> run(diffusion::TextEncoder &encoder, const Model &model, const Prompt &prompt,
                       const std::string &name, const std::vector<uint32_t> &layers = {kLayers}) {
  std::vector<uint32_t> done;
  const uint32_t parts = static_cast<uint32_t>(prompt.pictures.size()) * kTower.depth + layers.back();
  const metal::MetalBuffer result =
      encoder.encode(prompt.tokens, prompt.pictures, layers,
                     [&](diffusion::Stage stage, uint32_t part, uint32_t total) {
                       require(stage == diffusion::Stage::Text && total == parts,
                               name + ": progress of another stage or total");
                       done.push_back(part);
                     });
  require(done.size() == parts && std::ranges::is_sorted(done) && done.front() == 1 && done.back() == parts,
          name + ": progress did not count every part");
  const auto *first = static_cast<const float *>(result.contents());
  // A token's of every layer lie side by side.
  std::vector<float> states;
  for (size_t layer = 0; layer < layers.size(); ++layer)
    for (size_t token = 0; token < prompt.tokens.size(); ++token)
      states.insert(states.end(), &first[(token * layers.size() + layer) * kHidden],
                    &first[(token * layers.size() + layer) * kHidden] + kHidden);
  require(result.sizeBytes() == states.size() * sizeof(float), name + ": states of another size");
  const auto [row, error] =
      test::worstRow({states.begin(), states.end()}, reference(model, prompt, layers), kHidden);
  std::printf("%s: %zu tokens, off by %.4f at most (row %zu)\n", name.c_str(), prompt.tokens.size(), error, row);
  require(error < 0.01, name + ": a row's states differ from the reference");
  return states;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2, "usage: diffusion-text METALLIB");
      const test::TemporaryDirectory directory("diffusion-text");
      const Model model(directory.path(), Kind::MiniMax);
      metal::MetalBackend backend(argv[1]);
      model::SsdReaders readers(4);
      diffusion::TextEncoder encoder(backend, readers,
                                     std::make_shared<const model::SafetensorsCheckpoint>(directory.path()));
      Prompt text;
      text.text(150);
      run(encoder, model, text, "text");
      {  // Its layers stay in the file cache for the next prompt, where that can hold them.
        const auto file = directory.path() / "model.safetensors";
        const auto host = model::sampleFileCache();
        if (host && model::fileCacheHolds(*host, std::filesystem::file_size(file))) {
          static_cast<void>(test::cachedPages(file, true));
          run(encoder, model, text, "text from the drive");
          const std::vector<bool> pages = test::cachedPages(file, false);
          const model::SafetensorsCheckpoint checkpoint(file);
          for (const std::string &name : checkpoint.names("model.layers.")) {
            const model::SourceTensor &tensor = checkpoint.require(name);
            if (name.ends_with("mlp.up_proj.weight"))
              require(pages[(tensor.file->dataOffset() + tensor.offset) / 16384], name + " is not in the file cache");
          }
          run(encoder, model, text, "text from the file cache");
        }
      }
      Prompt pictures;
      pictures.text(5);
      pictures.picture(2, 3, 1);
      pictures.text(4);
      pictures.picture(5, 2, 2);
      pictures.text(3);
      const std::vector<float> states = run(encoder, model, pictures, "a picture and two frames");
      runSeen(encoder, model, pictures, states);
      {
        const test::TemporaryDirectory other("diffusion-text-qwen-image");
        const Model qwenImage(other.path(), Kind::QwenImage);
        diffusion::TextEncoder qwenImageEncoder(backend, readers,
                                                std::make_shared<const model::SafetensorsCheckpoint>(other.path()));
        run(qwenImageEncoder, qwenImage, pictures, "the same of a checkpoint as Qwen-Image's");
        runRows(qwenImageEncoder, qwenImage, pictures, "the same as rows", {0, 2, kLayers});
        runChanged(backend, readers, qwenImage, pictures, other.path(), "Qwen-Image's", true);
      }
      {
        const test::TemporaryDirectory other("diffusion-text-qwen3");
        const Model qwen3(other.path(), Kind::Qwen3);
        diffusion::TextEncoder qwen3Encoder(backend, readers,
                                            std::make_shared<const model::SafetensorsCheckpoint>(other.path()));
        for (const std::vector<uint32_t> &layers : std::vector<std::vector<uint32_t>>{{3}, {1, 2, 4}})
          run(qwen3Encoder, qwen3, text, "Qwen3, after " + std::to_string(layers.size()) + " of its layers", layers);
        require(qwen3Encoder.giveBack(1) > 0, "the layers' memory was not given back");
        runRows(qwen3Encoder, qwen3, text, "Qwen3, as rows", {3});
        // A table of other rows than the layers take, which the file alone would tell.
        test::writeSyntheticShard(other.path() / "wide.safetensors",
                                  {{"model.embed_tokens.weight", "BF16", {kWords, 2 * kHidden}}});
        std::atomic<uint32_t> asked = 0;
        diffusion::TextEncoder wide(
            backend, readers,
            replaced(std::make_shared<const model::SafetensorsCheckpoint>(other.path() / "model.safetensors"),
                     other.path() / "wide.safetensors", asked));
        rejects([&] { static_cast<void>(wide.encode(text.tokens, {}, {}, [](auto...) {})); }, "model.embed_tokens",
                "a table of wider rows was taken");
        rejects([&] { static_cast<void>(qwen3Encoder.see(pictures.pictures[0], [](auto...) {})); }, "visual.",
                "a text encoder without a tower saw a picture");
        runChanged(backend, readers, qwen3, text, other.path(), "Qwen3", false);
      }
      // A prompt given up in the tower leaves the encoder as it was.
      const auto cancel = [](auto...) { throw std::runtime_error("cancelled"); };
      rejects([&] { static_cast<void>(encoder.encode(pictures.tokens, pictures.pictures, {}, cancel)); }, "cancelled",
              "progress did not cancel the prompt");
      Prompt still = pictures;
      const std::vector<uint8_t> &frame = pictures.pictures[0].pixels;
      still.pictures[0].pixels.insert(still.pictures[0].pixels.end(), frame.begin(), frame.end());
      still.pictures[0].frames = 2;
      require(run(encoder, model, still, "the picture as two frames") == states,
              "two equal frames give other states than the picture");

      const auto encode = [&](const std::vector<uint32_t> &tokens, const std::vector<Picture> &given) {
        static_cast<void>(encoder.encode(tokens, given, {}, [](diffusion::Stage, uint32_t, uint32_t) {}));
      };
      const std::vector<float> values(2 * kHidden);
      const std::vector<diffusion::Position> positions(2);
      const std::vector<uint32_t> shown{2};
      const auto encodeRows = [&](const diffusion::TextRows &rows, const std::vector<uint32_t> &layers) {
        static_cast<void>(encoder.encode(rows, layers, {}, {}));
      };
      rejects([&] { encodeRows({values, std::span(positions).first(1)}, {}); }, "each at a place",
              "rows without places were accepted");
      rejects([&] { encodeRows({values, positions, shown, std::span(values).first(kHidden)}, {}); }, "show pictures",
              "what a row gains that is not there was accepted");
      rejects([&] { encodeRows({values, positions}, {2, 1}); }, "ascending", "layers in no order were accepted");
      rejects([&] { encodeRows({values, positions}, {kLayers + 1}); }, "ascending", "a missing layer was accepted");
      rejects([&] { encode({}, {}); }, "no tokens", "an empty prompt was accepted");
      rejects([&] { encode({kVocabulary}, {}); }, "vocabulary", "an unknown token was accepted");
      rejects([&] { encode(pictures.tokens, {pictures.pictures[0]}); }, "more pictures",
              "tokens of a picture that did not come were accepted");
      rejects([&] { encode(text.tokens, pictures.pictures); }, "does not fill",
              "a picture without tokens was accepted");
      std::vector<Picture> swapped{pictures.pictures[1], pictures.pictures[0]};
      rejects([&] { encode(pictures.tokens, swapped); }, "does not fill", "pictures of other sizes were accepted");
      rejects([&] { static_cast<void>(encoder.see({.width = 40, .height = 32, .pixels = std::vector<uint8_t>(3840)}, {})); },
              "whole tokens", "a picture of a part of a token was accepted");
      still.pictures[0].pixels = frame;
      rejects([&] { encode(still.tokens, still.pictures); }, "whole tokens",
              "two frames with one's pixels were accepted");
      std::cout << "diffusion_text_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_text_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}

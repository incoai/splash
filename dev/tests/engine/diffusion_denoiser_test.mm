// MiniMax-H3's denoiser against an fp64 reference on small checkpoints of random
// weights: a video with sound that is given a picture, a video with sound, a
// sound and two keyframes, whose steps add new noise, with an adapter that
// updates every projection of the refiner's blocks and of the denoiser's, of
// int8 weights and of bf16 ones; and a picture of a model without sound and
// with several output heads, whose steps follow the velocity, and again with an
// adapter that updates only what the CPU computes with. The reference takes the
// places, the noise and the steps of the latents from
// diffusion/MiniMaxSequence.hpp and Sampling.hpp, which
// diffusion_sequence_test.cpp checks. Each request then runs again after a run
// that was given up, to the same latent, and one that takes more memory than
// there is is refused. Single steps over rows that another program gives go
// against the same reference: with a noise level of its own for each row and
// without, with other output heads for the sound, and without sound or text.
//
// With `ane`, beside the Neural Engine (diffusion/AneBlock.hpp), which takes a
// fixed share of each, fails, and takes the share that the blocks find; not under
// Metal's validation layer (diffusion_block_test.mm).
//
//   diffusion-denoiser METALLIB [ane]
#include "ControlChecks.hpp"
#include "DenoiserChecks.hpp"
#include "StepsPeer.hpp"
#include "DiffusionCheckpoint.hpp"
#include "DiffusionReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "ane/Program.hpp"
#include "diffusion/Block.hpp"
#include "diffusion/Denoiser.hpp"
#include "diffusion/MiniMaxSequence.hpp"
#include "diffusion/Rotary.hpp"
#include "diffusion/Sampling.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

std::string gMetallib;  // of the kernels, for the command that the test runs

using namespace splash::diffusion;
using splash::metal::MetalBackend;
using splash::model::SafetensorsCheckpoint;
using splash::model::SsdReaders;
using splash::test::Matrix;
using splash::test::RandomWeights;
using splash::test::ReferenceBlock;
using splash::test::ReferenceNet;
using splash::test::ReferenceProjection;
using splash::test::ReferenceRows;
using splash::test::require;
using splash::test::rmsNorm;

constexpr BlockShape kShape{.hidden = 256,
                            .feedForward = 256,
                            .queryHeads = 2,
                            .keyHeads = 2,
                            .headSize = 128,
                            .rotary = 96};
constexpr uint32_t kHidden = kShape.hidden, kTextWidth = 320, kRefiners = 2, kBlocks = 3, kCurvePoints = 9;

// A denoiser as the reference computes with it.
struct Model final {
  struct Stream final {
    ReferenceProjection in, out;
  };
  ReferenceProjection text;
  std::vector<ReferenceBlock> refiners;
  Matrix textNorm;
  Stream video, audio;
  Matrix frequencies, curve;
  std::vector<ReferenceBlock> blocks;
  std::vector<ReferenceProjection> modulations;  // a block's
  Matrix outputNorm;
  ReferenceProjection outputModulation;
};

// What an adapter updates: the layers that the CPU computes with, or all.
enum class Adapted : uint8_t { Nothing, Maps, All };

// Random weights, as the reference computes with them and as the files of a
// model and of its adapter store them.
class Weights final {
public:
  // `int8`: how the denoiser's blocks are stored, or in bf16.
  Weights(Adapted adapted, bool int8) : adapted_(adapted), int8_(int8) {}

  Model model(bool sound, uint32_t outputHeads) {
    Model m;
    m.text = layer("condition_proj", kHidden, kTextWidth);
    for (uint32_t b = 0; b < kRefiners; ++b)
      m.refiners.push_back(block("token_refiner.blocks." + std::to_string(b) + ".", false));
    m.textNorm = checkpoint_.norm("token_refiner.final_norm", kHidden);
    m.video = {map("video_patch_proj", kHidden, kMiniMaxVideoRowValues),
               map("final_layer.video_out", outputHeads * kMiniMaxVideoRowValues, kHidden)};
    if (sound)
      m.audio = {map("audio_patch_proj", kHidden, kSoundValues),
                 map("final_layer.audio_out", outputHeads * kSoundValues, kHidden)};
    m.frequencies = checkpoint_.tensor("rope.inv_freq", {kShape.rotary / 6}, 0.3);
    m.curve = checkpoint_.tensor("adaln_t_table", {kCurvePoints, kMiniMaxTimeCoordinates}, 0.6);
    for (uint32_t b = 0; b < kBlocks; ++b) {
      const std::string at = "blocks." + std::to_string(b) + ".";
      m.blocks.push_back(block(at, int8_));
      m.modulations.push_back(map(at + "adaln_proj.linear", 3 * DIFFUSION_MODULATION_ROWS * kHidden,
                                  kMiniMaxTimeCoordinates));
    }
    m.outputNorm = checkpoint_.norm("final_layer.norm", kHidden);
    m.outputModulation = map("final_layer.adaln_proj.linear", 2 * kHidden, kMiniMaxTimeCoordinates);
    return m;
  }
  // Writes the model's checkpoint into a directory and its adapter, if there
  // is one, which it returns, below it.
  std::vector<AdapterFile> write(const std::filesystem::path &directory) const {
    checkpoint_.write(directory / "model.safetensors");
    if (adapted_ == Adapted::Nothing) return {};
    const AdapterFile adapter{directory / "adapter" / "adapter.safetensors"};
    adapter_.write(adapter.path);
    return {adapter};
  }

private:
  ReferenceProjection layer(const std::string &module, uint64_t outputs, uint64_t inputs) {
    ReferenceProjection result = checkpoint_.layer(module, outputs, inputs);
    result.bias = checkpoint_.tensor(module + ".bias", {outputs}, 0.1);
    return result;
  }
  ReferenceProjection map(const std::string &module, uint64_t outputs, uint64_t inputs) {
    ReferenceProjection result = layer(module, outputs, inputs);
    // Small, as wider modulations also widen what int8 blocks may be off by.
    if (adapted_ != Adapted::Nothing) adapter_.adapt(result, module, 0.2);
    return result;
  }
  // A block's projection.
  ReferenceProjection projection(const std::string &module, uint64_t outputs, uint64_t inputs, bool int8) {
    ReferenceProjection result =
        int8 ? checkpoint_.int8Layer(module, outputs, inputs) : checkpoint_.layer(module, outputs, inputs);
    if (adapted_ == Adapted::All) adapter_.adapt(result, module, 0.5);
    return result;
  }
  ReferenceBlock block(const std::string &at, bool int8) {
    constexpr uint64_t attended = kShape.queryHeads * kShape.headSize;
    return {.attentionNorm = checkpoint_.norm(at + "norm1", kHidden),
            .feedForwardNorm = checkpoint_.norm(at + "norm2", kHidden),
            .queryNorm = checkpoint_.norm(at + "attn.q_norm", kShape.headSize),
            .keyNorm = checkpoint_.norm(at + "attn.k_norm", kShape.headSize),
            .heads = projection(at + "attn.qkv_proj", 3 * attended, kHidden, int8),
            .attention = projection(at + "attn.out_proj", kHidden, attended, int8),
            .gate = projection(at + "mlp.fc1", 2 * kShape.feedForward, kHidden, int8),
            .feedForward = projection(at + "mlp.fc2", kHidden, kShape.feedForward, int8)};
  }

  Adapted adapted_;
  bool int8_;
  std::mt19937 random_{7};
  RandomWeights checkpoint_{random_}, adapter_{random_};
};

// A ControlNet of so many blocks, whose layers beside them are of 16 bits in every file.
ReferenceNet makeNet(RandomWeights &weights, uint32_t blocks, bool int8) {
  using splash::test::biasedLayer;
  constexpr uint64_t attended = kShape.queryHeads * kShape.headSize;
  const auto layer = [&](const std::string &module, uint64_t outputs, uint64_t inputs) {
    return int8 ? weights.int8Layer(module, outputs, inputs) : weights.layer(module, outputs, inputs);
  };
  ReferenceNet net{.in = biasedLayer(weights, "control_proj_in", kHidden, 2 * kMiniMaxVideoRowValues + 4),
                   .before = biasedLayer(weights, "control_blocks.0.before_proj", kHidden, kHidden),
                   .blocks = {},
                   .after = {}};
  for (uint32_t b = 0; b < blocks; ++b) {
    const std::string at = "control_blocks." + std::to_string(b) + ".";
    net.blocks.push_back({.attentionNorm = weights.norm(at + "norm1", kHidden),
                          .feedForwardNorm = weights.norm(at + "norm2", kHidden),
                          .queryNorm = weights.norm(at + "attn.q_norm", kShape.headSize),
                          .keyNorm = weights.norm(at + "attn.k_norm", kShape.headSize),
                          .heads = layer(at + "attn.qkv_proj", 3 * attended, kHidden),
                          .attention = layer(at + "attn.out_proj", kHidden, attended),
                          .gate = layer(at + "mlp.fc1", 2 * kShape.feedForward, kHidden),
                          .feedForward = layer(at + "mlp.fc2", kHidden, kShape.feedForward)});
    net.modulations.push_back(biasedLayer(weights, at + "adaln_proj.linear", 3 * DIFFUSION_MODULATION_ROWS * kHidden,
                                          kMiniMaxTimeCoordinates));
    net.after.push_back(biasedLayer(weights, at + "after_proj", kHidden, kHidden));
  }
  return net;
}

// A level's place on the model's curve of times.
Matrix coordinates(const Model &model, double sigma) {
  const double place = (1.0 - sigma) * (kCurvePoints - 1);
  const size_t point = std::min<size_t>(static_cast<size_t>(place), kCurvePoints - 2);
  Matrix result(kMiniMaxTimeCoordinates);
  for (size_t i = 0; i < kMiniMaxTimeCoordinates; ++i)
    result[i] = std::lerp(model.curve[point * kMiniMaxTimeCoordinates + i],
                          model.curve[(point + 1) * kMiniMaxTimeCoordinates + i], place - double(point));
  return result;
}

// The velocity of a stream's rows at a level, as they leave the blocks.
Matrix velocity(const Model &model, const ReferenceProjection &out, Matrix rows, double sigma,
                const std::vector<float> &heads) {
  const Matrix shiftScale = model.outputModulation.apply(coordinates(model, sigma));
  rows = rmsNorm(std::move(rows), model.outputNorm, kShape.epsilon);
  for (size_t i = 0; i < rows.size(); ++i) {
    const double *shift = &shiftScale[i % kHidden];
    rows[i] = rows[i] * (1.0 + shift[kHidden]) + shift[0];
  }
  const Matrix outputs = out.apply(rows);  // [row][head][value]
  const size_t values = out.outputs() / heads.size();
  Matrix sums(outputs.size() / heads.size());
  for (size_t i = 0; i < outputs.size(); ++i)
    sums[i / out.outputs() * values + i % values] += heads[i % out.outputs() / values] * outputs[i];
  return sums;
}

// The text's rows as they enter the blocks, of the states of all its stretches.
Matrix refined(const Model &model, const Sequence &sequence) {
  Matrix states;
  for (const Stretch &stretch : sequence.stretches)
    if (stretch.of == Stretch::Of::Text) states.insert(states.end(), stretch.values.begin(), stretch.values.end());
  if (states.empty()) return {};
  const auto tokens = sequence.rows(Stretch::Of::Text);
  ReferenceRows rows{tokens, model.text.apply(states), std::vector<RowClass>(tokens), {}};
  BlockShape refiner = kShape;
  refiner.rotary = 0;
  const Matrix plain = splash::test::plainModulation(kHidden);
  for (const ReferenceBlock &block : model.refiners) block.run(refiner, plain, rows);
  return rmsNorm(rows.residual, model.textNorm, kShape.epsilon);
}

// The velocity of the output's rows at a step, `values` as they come to it. Each
// row is modulated for its kind and its own level.
std::vector<float> reference(const Model &model, const Sequence &sequence, const Matrix &text,
                             std::span<const float> values, const Step &step, std::span<const ReferenceNet> nets = {}) {
  using enum Stretch::Of;
  const auto sound = [](const Stretch &stretch) { return stretch.kind == Stretch::Kind::Audio; };
  const auto streamOf = [&](const Stretch &stretch) -> const Model::Stream & {
    return sound(stretch) ? model.audio : model.video;
  };
  std::map<std::pair<Stretch::Kind, double>, RowClass> known;
  std::vector<std::pair<Stretch::Kind, double>> levels;  // a row's
  ReferenceRows rows{static_cast<uint32_t>(sequence.positions.size()), {}, {}, {}};
  auto token = text.begin();
  size_t value = 0;
  for (const Stretch &stretch : sequence.stretches) {
    const size_t width = streamOf(stretch).in.inputs();
    if (stretch.of == Text) {
      rows.residual.insert(rows.residual.end(), token, token + stretch.rows * kHidden);
      token += stretch.rows * kHidden;
    } else {
      const std::span<const float> from =
          stretch.of == Given ? stretch.values : values.subspan(value, stretch.rows * width);
      const Matrix embedded = streamOf(stretch).in.apply({from.begin(), from.end()});
      rows.residual.insert(rows.residual.end(), embedded.begin(), embedded.end());
      if (stretch.of == Output) value += from.size();
    }
    const double level = std::min(stretch.most, sound(stretch) ? step.audioSigma : step.sigma);
    for (uint32_t row = 0; row < stretch.rows; ++row) {
      const size_t output = levels.size() - sequence.before(Output);
      levels.push_back({stretch.kind, stretch.of == Output && !step.levels.empty() ? step.levels[output] : level});
      rows.classes.push_back(known.try_emplace(levels.back(), static_cast<RowClass>(known.size())).first->second);
    }
  }
  const std::vector<float> frequencies(model.frequencies.begin(), model.frequencies.end());
  std::vector<float> angles(sequence.positions.size() * kShape.rotary);
  writeRotary(sequence.positions, {frequencies, frequencies, frequencies}, angles);
  rows.angles.assign(angles.begin(), angles.end());

  std::vector<ReferenceRows> beside;
  for (const ReferenceNet &net : nets) {
    // Text and sound go by themselves, and what is given by nothing.
    Matrix layer = rows.residual;
    const Matrix nothing(net.in.inputs());
    auto hint = net.values.begin();
    auto to = layer.begin();
    for (const Stretch &stretch : sequence.stretches) {
      if (stretch.of != Text && !sound(stretch))
        for (uint32_t row = 0; row < stretch.rows; ++row) {
          Matrix by = nothing;
          if (stretch.of == Output) {
            by.assign(hint, hint + ptrdiff_t(by.size()));
            hint += ptrdiff_t(by.size());
          }
          std::ranges::copy(net.in.apply(by), to + ptrdiff_t(row * kHidden));
        }
      to += ptrdiff_t(size_t{stretch.rows} * kHidden);
    }
    beside.push_back({rows.rows, net.start(rows.residual, layer), rows.classes, rows.angles});
  }
  const auto tableOf = [&](const ReferenceProjection &modulation) {
    constexpr ptrdiff_t values = DIFFUSION_MODULATION_ROWS * kHidden;
    Matrix table(known.size() * values);
    for (const auto &[level, rowClass] : known) {
      const Matrix all = modulation.apply(coordinates(model, level.second));
      const auto from = all.begin() + static_cast<ptrdiff_t>(level.first) * values;
      std::copy_n(from, values, table.begin() + rowClass * values);
    }
    return table;
  };
  for (uint32_t b = 0; b < kBlocks; ++b) {
    model.blocks[b].run(kShape, tableOf(model.modulations[b]), rows);
    for (size_t net = 0; net < nets.size(); ++net)
      nets[net].follow(b, kShape, [&](size_t block) { return tableOf(nets[net].modulations[block]); }, beside[net],
                       rows.residual, 0, [&](size_t row) { return levels[row].first != Stretch::Kind::Audio; });
  }

  std::vector<float> result;
  size_t row = 0;
  for (const Stretch &stretch : sequence.stretches)
    for (uint32_t i = 0; i < stretch.rows; ++i, ++row) {
      if (stretch.of != Output) continue;
      const auto from = rows.residual.begin() + static_cast<ptrdiff_t>(row * kHidden);
      const Matrix made = velocity(model, streamOf(stretch).out, {from, from + kHidden}, levels[row].second,
                                   sound(stretch) && !step.audioHeads.empty() ? step.audioHeads : step.heads);
      result.insert(result.end(), made.begin(), made.end());
    }
  return result;
}

// The finished latent, as rows.
MiniMaxRows reference(const Model &model, const Request &request, const LatentSize &size,
                      const splash::metal::MetalBuffer &text, std::span<const Given> given,
                      std::span<const ReferenceNet> nets = {}) {
  MiniMaxSequence sequence(request.tokens, given, size);
  const auto *states = static_cast<const float *>(text.contents());
  auto stretch = sequence.stretches.begin();
  for (; stretch->of == Stretch::Of::Text; ++stretch) {
    stretch->values = {states, stretch->rows * kTextWidth};
    states += stretch->values.size();
  }
  for (const Given &each : given) {
    const MiniMaxRows rows = miniMaxGivenRows(each, request.seed);
    if (!rows.audio.empty()) sequence.give(*stretch++, rows.audio);
    if (!rows.video.empty()) sequence.give(*stretch++, rows.video);
  }
  const Matrix tokens = refined(model, sequence);

  Noise noise(request.seed), newNoise(request.seed + 1);
  Latent latent = drawLatent(noise, size, 24);
  for (const Step &step : request.steps) {
    MiniMaxRows rows = miniMaxRows(latent);
    std::vector<float> values = rows.audio;
    values.insert(values.end(), rows.video.begin(), rows.video.end());
    values = reference(model, sequence, tokens, values, step, nets);
    const auto video = values.begin() + static_cast<ptrdiff_t>(rows.audio.size());
    const Latent predicted = miniMaxLatent({{video, values.end()}, {values.begin(), video}}, size);
    if (request.renoise) renoise(latent, predicted, step, drawLatent(newNoise, size, 24));
    else advance(latent, predicted, step);
  }
  return miniMaxRows(latent);
}

struct Case final {
  std::string name;
  bool sound;
  Adapted adapted;
  Request request;
  std::vector<Given> given;  // without their latents' values
  bool int8 = true;          // the weights of its blocks, or bf16
};

void run(MetalBackend &backend, SsdReaders &readers, const Case &c, bool ane) {
  // What is given counts by what the request says of it.
  Request request = c.request;
  for (const auto &[latent, keyframe] : c.given) {
    const LatentSize &size = latent.size;
    const splash::diffusion::Picture picture{.width = size.width * 16, .height = size.height * 16,
                                             .frames = size.frames > 1 ? size.frames * 3 - 1 : size.frames};
    require(latentFrames(picture.frames) == size.frames, c.name + ": no video has as many latent frames");
    // Of both channels, 32,000 a second in 40 latent frames.
    const std::vector<float> samples(size_t{size.audio} * 2 * 32'000 / 40);
    if (keyframe) request.keyframes.push_back({*keyframe, picture});
    else request.references.push_back({picture, samples});
  }
  const splash::test::TemporaryDirectory directory("diffusion-denoiser");
  Weights weights(c.adapted, c.int8);
  const Model model = weights.model(c.sound, static_cast<uint32_t>(request.steps[0].heads.size()));
  const std::vector<AdapterFile> adapters = weights.write(directory.path());
  std::mt19937 random(11);
  std::normal_distribution<float> normal;
  const auto draw = [&] { return normal(random); };
  const size_t stateValues = request.tokens.size() * kTextWidth;
  const splash::metal::MetalBuffer text = splash::test::sharedBuffer(backend, stateValues * sizeof(float));
  std::generate_n(static_cast<float *>(text.contents()), stateValues, draw);
  const LatentSize size{latentFrames(request.frames), request.height / 16, request.width / 16,
                        c.sound ? audioFrames(request.frames) : 0};
  std::vector<Given> given = c.given;
  for (auto &[latent, keyframe] : given) {
    latent.video.resize(size_t{MiniMaxSequence::videoRows(latent.size)} * kMiniMaxVideoRowValues);
    latent.audio.resize(size_t{MiniMaxSequence::audioRows(latent.size)} * kSoundValues);
    std::ranges::generate(latent.video, draw);
    std::ranges::generate(latent.audio, draw);
  }

  const auto load = [&](std::optional<Arithmetic> attention, bool ane, const std::optional<AneShare> &share) {
    return Denoiser::load(backend, readers, std::make_shared<const SafetensorsCheckpoint>(directory.path()), adapters,
                          attention, ane, share);
  };
  const MiniMaxRows expected = reference(model, request, size, text, given);
  splash::test::eachAttending(
      backend, directory.path(), "blocks.", "attn",
      [&](const splash::test::Attending &each) { return load(each.asked, ane, splash::test::kAneShare); },
      [&](Denoiser &denoiser, const std::string &attending) {
        const std::string name = c.name + ", " + attending;
        const Latent latent =
            splash::test::checkedLatent(backend, denoiser, request, text, given, kBlocks, 0.9,
                                        ane && c.int8 ? kBlocks : 0, name);
        const MiniMaxRows rows = miniMaxRows(latent);
        const double allowed = c.int8 ? splash::test::kInt8Weights : splash::test::kBf16Weights;
        splash::test::requireCloseRows(rows.video, expected.video, kMiniMaxVideoRowValues, name, allowed);
        if (c.sound)
          splash::test::requireCloseRows(rows.audio, expected.audio, kSoundValues, name + "'s sound",
                                         allowed);
        else require(latent.audio.empty(), name + " has sound");
      });

  std::vector<ReferenceNet> nets;
  for (const bool first : {true, false}) {
    RandomWeights own(random);
    ReferenceNet net = makeNet(own, first ? 2 : 1, first && c.int8);
    net.file = directory.path() / ("net" + std::to_string(nets.size())) / "net.safetensors";
    own.write(net.file);
    net.strength = first ? 0.75f : -0.5f;
    net.places = first ? std::vector<uint32_t>{0, 2} : std::vector<uint32_t>{0};
    net.values.resize(size_t{MiniMaxSequence::videoRows(size)} * net.in.inputs());
    std::ranges::generate(net.values, draw);
    nets.push_back(std::move(net));
  }
  ReferenceNet again = nets.front();
  again.strength = 0.4f;
  std::ranges::generate(again.values, draw);
  nets.push_back(std::move(again));
  // Another program says with the file whether a video may attend sparsely.
  const bool dense = std::ranges::none_of(request.steps, [](const Step &step) { return step.density < 1.0f; });
  for (const uint32_t count : {1, 3}) {
    if (!dense || (ane && (count > 1 || !c.int8))) continue;  // whose blocks are not all of int8 weights
    const std::span<const ReferenceNet> some = std::span(nets).first(count);
    const MiniMaxRows controlled = reference(model, request, size, text, given, some);
    const std::string nameOf = count == 1 ? " by a ControlNet" : " by three ControlNets, two of one file";
    const splash::test::Controlled by{c.name + nameOf, directory.path(), adapters, request, text, given, some,
                                      {"blocks.", ".attn"}, kBlocks, kBlocks + (count == 1 ? 2 : 5)};
    const auto check = [&](const std::vector<float> &rows, const std::string &controls) {
      const auto video = rows.begin() + ptrdiff_t(controlled.audio.size());
      const double allowed = c.int8 ? splash::test::kInt8Weights : splash::test::kBf16Weights;
      splash::test::requireCloseRows({video, rows.end()}, controlled.video, kMiniMaxVideoRowValues, controls, allowed);
      if (c.sound)
        splash::test::requireCloseRows({rows.begin(), video}, controlled.audio, kSoundValues,
                                       controls + ", the sound", allowed);
    };
    if (ane) splash::test::checkControlsBesideAne([&](bool on) { return load({}, on, splash::test::kAneShare); }, by, check);
    else splash::test::checkControls(backend, readers, gMetallib, by, check);
  }

  if (!ane) splash::test::checkSteps(backend, readers, gMetallib, directory.path(), adapters, request, text, given, c.name, kHidden, {{"blocks", kBlocks}}, true);

  // So many frames that their rows alone are more than the GPU may use, of the
  // output or of a reference.
  const std::unique_ptr<Denoiser> denoiser = load({}, ane, splash::test::kAneShare);
  denoiser->requireMemory(request);
  constexpr uint32_t side = 8192;
  constexpr uint64_t frameBytes = uint64_t{side / 32 * side / 32} * kHidden * sizeof(float);
  uint32_t frames = 5;
  while (latentFrames(frames) * frameBytes <= backend.capabilities().recommendedMaxWorkingSetBytes) frames += 17;
  Request large = request, reference = request;
  large.width = large.height = side;
  large.frames = frames;
  reference.references.push_back({{.width = side, .height = side, .pixels = {}, .frames = frames}, {}});
  for (const Request &refused : {large, reference})
    splash::test::rejects([&] { denoiser->requireMemory(refused); }, "make it smaller or shorter",
                          c.name + ": a request larger than the memory was taken");
  // At a 64th of the area these frames fit, and so do 64 keyframes, which take
  // one frame each and not as many as the video.
  Request keyframed = request;
  keyframed.width = keyframed.height = side / 8;
  keyframed.frames = frames;
  keyframed.keyframes.resize(64);
  denoiser->requireMemory(keyframed);
  const auto byTheMarks = [&](bool on, const std::optional<AneShare> &share) { return load({}, on, share); };
  if (ane && c.int8) splash::test::checkNeuralEngine(byTheMarks, request, text, given, c.name);
}

// Steps over rows that another program gives, as ComfyUI does: several sequences
// held at a time, each for steps with a mask's levels and without. More of these
// are there than a byte tells apart.
void runHeld(MetalBackend &backend, SsdReaders &readers) {
  using enum Stretch::Of;
  using Kind = Stretch::Kind;
  constexpr uint32_t kHeads = 3;
  const splash::test::TemporaryDirectory directory("diffusion-denoiser");
  Weights weights(Adapted::Nothing, false);
  const Model model = weights.model(true, kHeads);
  weights.write(directory.path());
  const std::unique_ptr<Denoiser> denoiser =
      Denoiser::load(backend, readers, std::make_shared<const SafetensorsCheckpoint>(directory.path()), {}, {}, false);
  std::mt19937 random(12);
  std::normal_distribution<float> normal;
  const auto draw = [&](size_t count) {
    std::vector<float> values(count);
    std::ranges::generate(values, [&] { return normal(random); });
    return values;
  };
  const auto widthOf = [](const Stretch &stretch) {
    if (stretch.of == Text) return kTextWidth;
    return stretch.kind == Kind::Audio ? kSoundValues : kMiniMaxVideoRowValues;
  };
  const auto sequenceOf = [&](std::vector<Stretch> stretches) {
    Sequence sequence{.stretches = std::move(stretches)};
    for (Stretch &stretch : sequence.stretches) {
      if (stretch.of != Output) sequence.give(stretch, draw(stretch.rows * widthOf(stretch)));
      for (uint32_t row = 0; row < stretch.rows; ++row)
        sequence.positions.push_back({double(sequence.positions.size()), double(row % 16), double(row / 16)});
    }
    return sequence;
  };
  const Stretch text{.of = Text, .rows = 5, .kind = Kind::Text}, shown{.of = Text, .rows = 3},
      clip{.of = Given, .rows = 7, .most = 0.3f}, heard{.of = Given, .rows = 4, .kind = Kind::Audio, .most = 0.1f},
      sound{.rows = 40, .kind = Kind::Audio}, video{.rows = 300};
  struct Asked final {
    std::string name;
    Sequence sequence;
    std::unique_ptr<Denoiser::Held> held{};
  };
  std::vector<Asked> all;
  all.push_back({"text, what is given, sound and video", sequenceOf({text, shown, text, clip, heard, sound, video})});
  all.push_back({"no sound", sequenceOf({text, clip, video})});
  all.push_back({"no text", sequenceOf({heard, sound, video})});
  for (Asked &each : all) each.held = denoiser->hold(each.sequence);

  // The sound's heads are others, as where a step spans several intervals.
  Step plain{.sigma = 0.8f, .audioSigma = 0.45f, .audioHeads = {1.0f, 0.0f, 0.7f}, .heads = {1.0f, 0.4f, 0.6f}};
  for (const Asked &each : all) {
    const Matrix tokens = refined(model, each.sequence);
    Step masked = plain;
    std::vector<float> values;
    for (const Stretch &stretch : each.sequence.stretches) {
      if (stretch.of != Output) continue;
      const std::vector<float> rows = draw(stretch.rows * widthOf(stretch));
      values.insert(values.end(), rows.begin(), rows.end());
      for (uint32_t row = 0; row < stretch.rows; ++row)
        masked.levels.push_back(float(row * 100 % 257) / 256.0f *
                                (stretch.kind == Kind::Audio ? plain.audioSigma : plain.sigma));
    }
    for (const Step &step : {masked, plain, masked}) {
      const std::string name = each.name + (step.levels.empty() ? "" : ", masked");
      const std::vector<float> made = each.held->velocity(values, step, {}, false),
                               expected = reference(model, each.sequence, tokens, values, step);
      const auto compare = [&](size_t first, size_t end, size_t width, const std::string &rows) {
        const auto part = [&](const std::vector<float> &all) { return std::vector(&all[first], &all[0] + end); };
        splash::test::requireCloseRows(part(made), part(expected), width, name + rows, splash::test::kBf16Weights);
      };
      const size_t sounds = each.name == "no sound" ? 0 : sound.rows * kSoundValues;
      if (sounds) compare(0, sounds, kSoundValues, ", the sound");
      compare(sounds, values.size(), kMiniMaxVideoRowValues, "");
    }

    const auto refuses = [&](std::span<const float> given, const Step &step, const char *why) {
      splash::test::rejects([&] { static_cast<void>(each.held->velocity(given, step, {}, false)); }, why, each.name);
    };
    refuses(std::span(values).subspan(1), plain, "values, not");
    masked.levels.pop_back();
    refuses(values, masked, "noise levels");
    masked = plain;
    masked.heads.pop_back();
    refuses(values, masked, "3 output heads");
  }
  Sequence narrow = sequenceOf({clip, video});
  narrow.stretches.front().values = narrow.stretches.front().values.subspan(1);
  splash::test::rejects([&] { static_cast<void>(denoiser->hold(narrow)); }, "7 rows of 96 values each are given 671",
                        "a clip of narrower rows");
}

// A file of a model that is none of the denoisers is refused, not taken for one.
void runUnknown(MetalBackend &backend, SsdReaders &readers) {
  const splash::test::TemporaryDirectory directory("diffusion-denoiser");
  std::mt19937 random(1);
  splash::test::RandomWeights weights(random);
  weights.layer("double_blocks.0.img_attn.qkv", 24, 8);
  weights.write(directory.path() / "model.safetensors");
  const auto checkpoint = std::make_shared<const SafetensorsCheckpoint>(directory.path());
  splash::test::rejects([&] { static_cast<void>(Denoiser::load(backend, readers, checkpoint, {}, {}, false)); },
                        "no image or video model that Splash knows", "a file of another model was taken");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 3 && std::string_view(argv[2]) == "steps") return splash::diffusion::runStepsCommand(argv[1], "test");
      const bool ane = argc == 3 && std::string_view(argv[2]) == "ane";
      require(argc == 2 || ane, "usage: diffusion-denoiser METALLIB [ane]");
      if (const std::optional<std::string> reason = splash::ane::unavailable(); ane && reason) {
        std::cout << "diffusion_denoiser_test: no Neural Engine to test: " << *reason << '\n';
        return 0;
      }
      gMetallib = argv[1];
      MetalBackend backend(gMetallib);
      SsdReaders readers(4);
      const std::vector<uint32_t> tokens{1, 2, 3, kPictureToken, kPictureToken, 4, 5, 6, 7, 8};
      Request video{.tokens = tokens, .width = 96, .height = 64, .frames = 5, .renoise = true, .seed = 3};
      video.steps = {{.sigma = 1.0f, .next = 0.6f, .audioSigma = 0.8f, .audioNext = 0.3f},
                     {.sigma = 0.6f, .next = 0.0f, .audioSigma = 0.3f, .audioNext = 0.0f}};
      const LatentSize keyframe{.frames = 1, .height = 4, .width = 6};
      const std::vector<Given> given{{{{.frames = 1, .height = 8, .width = 2}, {}, {}}, {}},
                                     {{{.frames = 2, .height = 2, .width = 4, .audio = 9}, {}, {}}, {}},
                                     {{{.audio = 5}, {}, {}}, {}},
                                     {{keyframe, {}, {}}, 0},
                                     {{keyframe, {}, {}}, 4}};
      run(backend, readers, {"video", true, Adapted::All, video, given}, ane);
      // The Neural Engine takes no part of these.
      run(backend, readers, {"video of bf16 weights", true, Adapted::All, video, given, false}, ane);
      // Sparse of all keys, for which the reference holds, at the second step.
      Request large{.tokens = tokens, .width = 256, .height = 256, .frames = 5, .steps = video.steps, .seed = 4};
      large.steps[1].density = 0.9999f;
      run(backend, readers, {"larger video", true, Adapted::Nothing, large, {}}, ane);
      Request picture{.tokens = tokens, .width = 128, .height = 96, .seed = 5};
      picture.steps = {{.sigma = 1.0f, .next = 0.7f, .heads = {1.0f, 0.5f, 0.0f}},
                       {.sigma = 0.7f, .next = 0.0f, .heads = {1.0f, 0.0f, -0.5f}}};
      run(backend, readers, {"picture", false, Adapted::Nothing, picture, {}}, ane);
      run(backend, readers, {"picture with adapted maps", false, Adapted::Maps, picture, {}}, ane);
      if (!ane) runHeld(backend, readers);
      if (!ane) runUnknown(backend, readers);
      std::cout << "diffusion_denoiser_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_denoiser_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}

// Ideogram 4.6's denoiser against an fp64 reference on small checkpoints of
// random weights: a picture of a text, and one of a text with two pictures and
// a LoRA, with the names of ComfyUI in the first block and of diffusers in the
// others, of int8 weights and of bf16 ones. The reference takes the places of the
// rows, the noise and the steps of the latents from
// diffusion/IdeogramSequence.hpp and Sampling.hpp, which
// diffusion_sequence_test.cpp checks, and reads latents in the release's own
// order. A request is counted to take the memory that it does, and one that takes
// more than there is is refused.
//
// With `ane`, beside the Neural Engine (diffusion/AneBlock.hpp), which takes a
// fixed share of each, fails, and takes the share that the blocks find; not under
// Metal's validation layer (diffusion_block_test.mm).
//
//   diffusion-ideogram METALLIB [ane]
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
#include "diffusion/IdeogramSequence.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/Rotary.hpp"
#include "diffusion/Sampling.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::string gMetallib;  // of the kernels, for the command that the test runs

using namespace splash::diffusion;
using splash::metal::MetalBackend;
using splash::model::SafetensorsCheckpoint;
using splash::model::SsdReaders;
using splash::test::center;
using splash::test::Matrix;
using splash::test::RandomWeights;
using splash::test::ReferenceBlock;
using splash::test::ReferenceProjection;
using splash::test::ReferenceRows;
using splash::test::require;
using splash::test::rmsNorm;

constexpr BlockShape kShape{.hidden = 512,
                            .feedForward = 256,
                            .queryHeads = 2,
                            .keyHeads = 2,
                            .headSize = 256,
                            .rotary = 256,
                            .updateNorms = true,
                            .epsilon = 1e-5f};
constexpr uint32_t kHidden = kShape.hidden, kTextLayers = 13, kTextWidth = 24, kStates = kTextLayers * kTextWidth,
                   kBlocks = 3, kChannels = kFlux2LatentChannels, kLevelWidth = 256;

// A denoiser as the reference computes with it.
struct Model final {
  Matrix textNorm, outputRows, referenceRows;  // the last two: of rows that are not, and of those that are
  ReferenceProjection text, in, reference, out;
  ReferenceProjection first, second, level, outputScale;  // of time
  std::vector<ReferenceProjection> modulation;            // a block's
  std::vector<ReferenceBlock> blocks;
};

// `int8`: how its blocks and their modulations are stored, or in bf16.
Model makeModel(RandomWeights &weights, bool int8, RandomWeights *lora) {
  const auto projection = [&](const std::string &module, uint64_t outputs, uint64_t inputs) {
    return int8 ? weights.int8Layer(module, outputs, inputs) : weights.layer(module, outputs, inputs);
  };
  const auto biased = [&](ReferenceProjection result, const std::string &module) {
    result.bias = weights.tensor(module + ".bias", {result.bias.size()}, 0.2);
    return result;
  };
  const auto layer = [&](const std::string &module, uint64_t outputs, uint64_t inputs) {
    return biased(weights.layer(module, outputs, inputs), module);
  };
  Model m{.textNorm = weights.norm("llm_cond_norm", kStates),
          .outputRows = weights.tensor("embed_image_indicator.weight", {2, kHidden}, 0.5),
          .referenceRows = weights.tensor("reference_latent_indicator.weight", {2, kHidden}, 0.5),
          .text = layer("llm_cond_proj", kHidden, kStates),
          .in = layer("input_proj", kHidden, kChannels),
          .reference = layer("ref_latent_proj", kHidden, 4 * kChannels),
          .out = layer("final_layer.linear", kChannels, kHidden),
          .first = layer("t_embedding.mlp_in", kHidden, kHidden),
          .second = layer("t_embedding.mlp_out", kHidden, kHidden),
          .level = layer("adaln_proj", kLevelWidth, kHidden),
          .outputScale = layer("final_layer.adaln_modulation", kHidden, kLevelWidth),
          .modulation = {},
          .blocks = {}};
  if (lora) lora->adapt(m.in, "diffusion_model.input_proj", 0.5);
  constexpr uint32_t attended = kShape.queryHeads * kShape.headSize;
  for (uint32_t b = 0; b < kBlocks; ++b) {
    const std::string at = "layers." + std::to_string(b) + ".", attention = at + "attention.",
                      mlp = at + "feed_forward.", prefix = b ? "transformer." : "diffusion_model.";
    const std::string modulation = at + "adaln_modulation";
    m.modulation.push_back(biased(projection(modulation, 4 * kHidden, kLevelWidth), modulation));
    if (lora) lora->adapt(m.modulation.back(), prefix + modulation, 0.5);
    const auto adapted = [&](ReferenceProjection result, const std::string &module) {
      if (lora) lora->adapt(result, prefix + module, 0.5);
      return result;
    };
    // The outputs of modules one after another.
    const auto joined = [](std::initializer_list<ReferenceProjection> modules) {
      ReferenceProjection result;
      for (const ReferenceProjection &module : modules) {
        result.matrix.insert(result.matrix.end(), module.matrix.begin(), module.matrix.end());
        result.bias.insert(result.bias.end(), module.bias.begin(), module.bias.end());
      }
      return result;
    };
    ReferenceProjection heads = projection(attention + "qkv", 3 * attended, kHidden);
    if (b) {
      const auto part = [&](size_t index, const char *name) {
        const auto first = heads.matrix.begin() + ptrdiff_t(index * attended * kHidden);
        return adapted({{first, first + attended * kHidden}, Matrix(attended)}, attention + name);
      };
      heads = joined({part(0, "to_q"), part(1, "to_k"), part(2, "to_v")});
    } else {
      heads = adapted(std::move(heads), attention + "qkv");
    }
    m.blocks.push_back({
        .attentionNorm = weights.norm(at + "attention_norm1", kHidden),
        .feedForwardNorm = weights.norm(at + "ffn_norm1", kHidden),
        // Large, so that a row attends a few others and it shows which.
        .queryNorm = weights.tensor(attention + "norm_q.weight", {kShape.headSize}, 0.4, 2.0),
        .keyNorm = weights.tensor(attention + "norm_k.weight", {kShape.headSize}, 0.4, 2.0),
        .heads = std::move(heads),
        .attention = adapted(projection(attention + "o", kHidden, attended), attention + (b ? "to_out.0" : "o")),
        .gate = joined({adapted(projection(mlp + "w1", kShape.feedForward, kHidden), mlp + "w1"),
                        adapted(projection(mlp + "w3", kShape.feedForward, kHidden), mlp + "w3")}),
        .feedForward = adapted(projection(mlp + "w2", kHidden, kShape.feedForward), mlp + "w2"),
        .attentionUpdateNorm = weights.norm(at + "attention_norm2", kHidden),
        .feedForwardUpdateNorm = weights.norm(at + "ffn_norm2", kHidden)});
  }
  return m;
}

Matrix silu(Matrix values) {
  for (double &value : values) value /= 1.0 + std::exp(-value);
  return values;
}

// What the time of a level makes, after its last SiLU.
Matrix levelOf(const Model &model, float sigma) {
  Matrix waves(kHidden);
  for (uint32_t i = 0; i < kHidden / 2; ++i) {
    const double angle = 1e4 * (1.0f - sigma) * std::exp(-std::log(1e4) / (kHidden / 2 - 1) * i);
    waves[i] = std::sin(angle);
    waves[kHidden / 2 + i] = std::cos(angle);
  }
  return silu(model.level.apply(model.second.apply(silu(model.first.apply(waves)))));
}

// A block's table of one class.
Matrix modulation(const ReferenceProjection &map, const Matrix &level) {
  const Matrix values = map.apply(level);  // [half][scale, gate][hidden]
  Matrix table;
  for (uint32_t half = 0; half < 2; ++half) {
    const auto scale = values.begin() + 2 * half * kHidden, gate = scale + kHidden;
    table.insert(table.end(), kHidden, 0.0);
    table.insert(table.end(), scale, gate);
    std::transform(gate, gate + kHidden, std::back_inserter(table), [](double value) { return std::tanh(value); });
  }
  return table;
}

// The release's order of a latent: rows of side / 2 x side / 2 places, each
// [row][column] of the autoencoder's own places, `side` a side, [32 channels].
// Channel 4 c + 2 row + column of a place is their channel c.
struct Order final {
  uint32_t width, side;
  size_t row(uint32_t y, uint32_t x) const { return size_t{y / side} * (2 * width / side) + x / side; }
  size_t value(uint32_t y, uint32_t x, uint32_t c) const {
    return (size_t{y % side} * side + x % side) * (kChannels / 4) + c;
  }
};
// Runs body(value of the latent, value of the rows) for each.
template <class Body> void eachValue(const LatentSize &size, uint32_t side, const Body &body) {
  const Order order{size.width, side};
  const size_t values = side * side * (kChannels / 4), places = size_t{size.height} * size.width;
  for (uint32_t c = 0; c < kChannels / 4; ++c)
    for (uint32_t y = 0; y < 2 * size.height; ++y)
      for (uint32_t x = 0; x < 2 * size.width; ++x) {
        const size_t channel = 4 * c + 2 * (y % 2) + x % 2, place = size_t{y / 2} * size.width + x / 2;
        body(channel * places + place, order.row(y, x) * values + order.value(y, x, c));
      }
}

// The finished latent.
std::vector<float> reference(const Model &model, const Request &request, const LatentSize &size,
                             const splash::metal::MetalBuffer &text, std::span<const Given> given) {
  const auto tokens = static_cast<uint32_t>(request.tokens.size() - request.unread);
  std::vector<LatentSize> references;
  for (const Given &each : given) references.push_back(each.latent.size);
  const IdeogramSequence sequence(tokens, references, size);
  const auto count = static_cast<uint32_t>(sequence.positions.size());

  const auto append = [](Matrix &rows, const Matrix &more) { rows.insert(rows.end(), more.begin(), more.end()); };
  const auto add = [](Matrix rows, const Matrix &which, size_t index) {
    for (size_t i = 0; i < rows.size(); ++i) rows[i] += which[index * kHidden + i % kHidden];
    return rows;
  };
  // A value's layers side by side.
  Matrix states(size_t{tokens} * kStates);
  const auto *from = static_cast<const float *>(text.contents()) + size_t{request.unread} * kStates;
  for (size_t i = 0; i < states.size(); ++i)
    states[i] = from[i / kStates * kStates + i % kStates % kTextLayers * kTextWidth + i % kStates / kTextLayers];
  Matrix started = add(add(model.text.apply(rmsNorm(states, model.textNorm, 1e-6)), model.outputRows, 0),
                       model.referenceRows, 0);
  for (const Given &each : given) {
    const LatentSize &of = each.latent.size;
    const size_t places = size_t{of.height} * of.width;
    Matrix rows(places * kChannels);
    eachValue(of, 4, [&](size_t value, size_t to) {
      rows[to] = double(each.latent.video[value]) * kIdeogramLatentScales[value / places] +
                 kIdeogramLatentShifts[value / places];
    });
    append(started, add(add(model.reference.apply(rows), model.outputRows, 0), model.referenceRows, 1));
  }

  std::vector<float> angles(size_t{count} * kShape.rotary);
  writeInterleavedRotary(sequence.positions, axisFrequencies(kShape.rotary, 5e6), angles);
  Noise noise(request.seed);
  Latent latent = drawLatent(noise, size, kChannels);
  for (const Step &step : request.steps) {
    ReferenceRows rows{count, started, std::vector<RowClass>(count), {angles.begin(), angles.end()}};
    Matrix noisy(latent.video.size());
    eachValue(size, 2, [&](size_t value, size_t to) { noisy[to] = latent.video[value]; });
    append(rows.residual, add(add(model.in.apply(noisy), model.outputRows, 1), model.referenceRows, 0));
    const Matrix level = levelOf(model, step.sigma);
    for (uint32_t b = 0; b < kBlocks; ++b) model.blocks[b].run(kShape, modulation(model.modulation[b], level), rows);

    Matrix output(rows.residual.begin() + ptrdiff_t(started.size()), rows.residual.end());
    center(output, kHidden);
    Matrix scale = model.outputScale.apply(silu(level));
    for (double &value : scale) value += 1.0;
    const Matrix made = model.out.apply(rmsNorm(std::move(output), scale, 1e-6));
    std::vector<float> velocity(made.size());
    eachValue(size, 2, [&](size_t value, size_t at) { velocity[value] = float(made[at]); });
    advance(latent, {size, std::move(velocity), {}}, step);
  }
  const size_t places = size_t{size.height} * size.width;
  for (size_t i = 0; i < latent.video.size(); ++i)
    latent.video[i] = (latent.video[i] - kIdeogramLatentShifts[i / places]) / kIdeogramLatentScales[i / places];
  return latent.video;
}

void run(MetalBackend &backend, SsdReaders &readers, const std::string &name, const Request &request, bool adapted,
         bool int8, bool ane) {
  const splash::test::TemporaryDirectory directory("diffusion-ideogram");
  std::mt19937 random(7);
  RandomWeights weights(random), lora(random);
  const Model model = makeModel(weights, int8, adapted ? &lora : nullptr);
  weights.write(directory.path() / "model.safetensors");
  std::vector<AdapterFile> adapters;
  if (adapted) lora.write(adapters.emplace_back(directory.path() / "adapter" / "adapter.safetensors").path);

  std::normal_distribution<float> normal;
  const auto draw = [&] { return normal(random); };
  const size_t stateValues = request.tokens.size() * kStates;
  const splash::metal::MetalBuffer text = splash::test::sharedBuffer(backend, stateValues * sizeof(float));
  std::generate_n(static_cast<float *>(text.contents()), stateValues, draw);
  std::vector<Given> given;
  for (const Request::Reference &each : request.references) {
    Latent latent{latentSize(each), {}, {}};
    latent.video.resize(size_t{latent.size.height} * latent.size.width * kChannels);
    std::ranges::generate(latent.video, draw);
    given.push_back({std::move(latent), {}});
  }

  using splash::diffusion::AneShare;
  const auto load = [&](std::optional<Arithmetic> attention, bool ane, const std::optional<AneShare> &share) {
    return Denoiser::load(backend, readers, std::make_shared<const SafetensorsCheckpoint>(directory.path()), adapters,
                          attention, ane, share);
  };
  const LatentSize size{1, request.height / 16, request.width / 16};
  const std::vector<float> expected = reference(model, request, size, text, given);
  splash::test::eachAttending(
      backend, directory.path(), "layers.", "attention",
      [&](const splash::test::Attending &each) { return load(each.asked, ane, splash::test::kAneShare); },
      [&](Denoiser &denoiser, const std::string &attending) {
        const std::string both = name + ", " + attending;
        require(denoiser.textLayers().size() == kTextLayers, both + ": reads other layers of the text encoder");
        const Latent latent = splash::test::checkedLatent(backend, denoiser, request, text, given, kBlocks, 0.95,
                                                          ane && int8 ? kBlocks : 0, both);
        splash::test::requireCloseRows(placesOf(latent.video, kChannels), placesOf(expected, kChannels), kChannels, both,
                                       int8 ? splash::test::kInt8Weights : splash::test::kBf16Weights);
      });

  if (!ane) splash::test::checkSteps(backend, readers, gMetallib, directory.path(), adapters, request, text, given, name,
                                      kHidden, {{"layers", kBlocks}});

  // An output, or a reference, whose rows alone are more than the GPU may use.
  const std::unique_ptr<Denoiser> denoiser = load({}, ane, splash::test::kAneShare);
  denoiser->requireMemory(request);
  uint32_t side = 1024;
  while (uint64_t{side / 32} * (side / 32) * kHidden * sizeof(float) <=
         backend.capabilities().recommendedMaxWorkingSetBytes)
    side *= 2;
  Request large = request, edit = request;
  large.width = large.height = side;
  edit.references.push_back({{.width = side, .height = 2 * side}, {}});
  for (const Request &refused : {large, edit})
    splash::test::rejects([&] { denoiser->requireMemory(refused); }, "make it smaller or shorter",
                          name + ": a request larger than the memory was taken");
  if (ane && int8)
    splash::test::checkNeuralEngine(
        [&](bool on, const std::optional<AneShare> &share) { return load({}, on, share); }, request, text, given, name);
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 3 && std::string_view(argv[2]) == "steps") return splash::diffusion::runStepsCommand(argv[1], "test");
      const bool ane = argc == 3 && std::string_view(argv[2]) == "ane";
      require(argc == 2 || ane, "usage: diffusion-ideogram METALLIB [ane]");
      if (const std::optional<std::string> reason = splash::ane::unavailable(); ane && reason) {
        std::cout << "diffusion_ideogram_test: no Neural Engine to test: " << *reason << '\n';
        return 0;
      }
      gMetallib = argv[1];
      MetalBackend backend(gMetallib);
      SsdReaders readers(4);
      Request request{.tokens = {1, 2, 3, 4, 5, 6, 7}, .unread = 2, .width = 128, .height = 96, .seed = 3};
      request.steps = {{.sigma = 0.9994f, .next = 0.97f}, {.sigma = 0.97f, .next = 0.4f}, {.sigma = 0.4f}};
      run(backend, readers, "text", request, false, true, ane);
      request.references = {{{.width = 64, .height = 96}, {}}, {{.width = 128, .height = 32}, {}}};
      run(backend, readers, "references", request, true, true, ane);
      // The Neural Engine takes no part of these.
      run(backend, readers, "references, of bf16 weights", request, true, false, ane);
      std::cout << "diffusion_ideogram_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_ideogram_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}

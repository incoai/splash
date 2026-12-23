// Qwen-Image-2.1's denoiser against an fp64 reference on small checkpoints of
// random weights: a picture of a text, and one of a text with two pictures and
// a LoRA with the names of diffusers, which updates every layer, of int8
// weights and of bf16 ones; and pictures that go by one ControlNet and by two, of
// int8 weights and of bf16 ones. The reference runs all rows at every step, the
// prompt's too, whose keys and values the denoiser keeps. It takes the places
// and the ends of the rows, the noise and the steps of the latents from
// diffusion/QwenImageSequence.hpp and Sampling.hpp, which
// diffusion_sequence_test.cpp checks. A request is counted to take the memory
// that it does, and one that takes more than there is is refused.
//
// With `ane`, beside the Neural Engine (diffusion/AneBlock.hpp), which takes a
// fixed share of each, fails, and takes the share that the blocks find, apart for
// those that attend in int8 and in bf16; not under Metal's validation layer
// (diffusion_block_test.mm).
//
//   diffusion-qwen METALLIB [ane]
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
#include "diffusion/QwenImageSequence.hpp"
#include "diffusion/Rotary.hpp"
#include "diffusion/Sampling.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

std::string gMetallib;  // of the kernels, for the command that the test runs

using namespace splash::diffusion;
using splash::metal::MetalBackend;
using splash::model::SafetensorsCheckpoint;
using splash::model::SsdReaders;
using splash::test::center;
using splash::test::joinedLayers;
using splash::test::Matrix;
using splash::test::RandomWeights;
using splash::test::Stored;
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
                            .rotary = 128,
                            .neighbours = true,
                            .centered = true,
                            .epsilon = 1e-6f};
constexpr uint32_t kHidden = kShape.hidden, kTextWidth = 320, kBlocks = 3, kChannels = 64, kWaves = 256;

// A denoiser as the reference computes with it.
struct Model final {
  Matrix textNorm;
  ReferenceProjection textIn, textOut, in, out;
  ReferenceProjection first, second, modulation, outputScale;  // of time
  std::vector<ReferenceBlock> blocks;
};

// `as`: how its blocks are stored.
Model makeModel(RandomWeights &weights, RandomWeights *lora, Stored as) {
  const std::string time = "time_text_embed.timestep_embedder.";
  Model m{.textNorm = weights.tensor("txt_in.text_norm.weight", {kTextWidth}, 0.2),
          .textIn = weights.layer("txt_in.in_layer", kHidden, kTextWidth),
          .textOut = weights.layer("txt_in.out_layer", kHidden, kHidden),
          .in = weights.layer("img_in", kHidden, kChannels),
          .out = weights.layer("proj_out", kChannels, kHidden),
          .first = weights.layer(time + "linear_1", kHidden, kWaves),
          .second = weights.layer(time + "linear_2", kHidden, kHidden),
          .modulation = weights.layer("modulation.1", 4 * kHidden, kHidden),
          .outputScale = weights.layer("norm_out.linear", kHidden, kHidden),
          .blocks = {}};
  if (lora) {
    lora->change(m.textNorm, "txt_in.text_norm", 0.2);
    // Those of the modulation, which scales every row in every block and the errors
    // of int8 with it, are smaller.
    for (const auto &[layer, module, size] : {std::tuple{&m.textIn, std::string("txt_in.in_layer"), 0.5},
                                              {&m.textOut, "txt_in.out_layer", 0.5},
                                              {&m.in, "img_in", 0.5},
                                              {&m.out, "proj_out", 0.5},
                                              {&m.first, time + "linear_1", 0.25},
                                              {&m.second, time + "linear_2", 0.25},
                                              {&m.modulation, "modulation.1", 0.25},
                                              {&m.outputScale, "norm_out.linear", 0.5}})
      lora->adapt(*layer, module, size);
  }
  for (double &value : m.textNorm) value += 1.0;  // stored less one
  constexpr uint32_t attended = kShape.queryHeads * kShape.headSize;
  for (uint32_t b = 0; b < kBlocks; ++b) {
    const std::string at = "transformer_blocks." + std::to_string(b) + ".", attention = at + "attn.",
                      mlp = at + "img_mlp.";
    const auto layer = [&](const std::string &module, uint32_t outputs, uint32_t inputs, bool adapted = true) {
      ReferenceProjection result = weights.storedLayer(as, module, outputs, inputs);
      if (lora && adapted) lora->adapt(result, module, 0.5);
      return result;
    };
    ReferenceBlock block{.attentionNorm = Matrix(kHidden, 1.0),
                         .feedForwardNorm = Matrix(kHidden, 1.0),
                         // Large, so that a row attends a few others and it shows which.
                         .queryNorm = weights.tensor(attention + "norm_q.weight", {kShape.headSize}, 0.4, 2.0),
                         .keyNorm = weights.tensor(attention + "norm_k.weight", {kShape.headSize}, 0.4, 2.0),
                         .heads = joinedLayers({layer(attention + "to_q", attended, kHidden),
                                          layer(attention + "to_k", attended, kHidden),
                                          layer(attention + "to_v", attended, kHidden)}),
                         .attention = layer(attention + "to_out.0", kHidden, attended),
                         .gate = layer(mlp + "gate_up", 2 * kShape.feedForward, kHidden, false),
                         .feedForward = layer(mlp + "out", kHidden, kShape.feedForward)};
    if (lora) {
      lora->change(block.queryNorm, attention + "norm_q", 0.4);
      lora->change(block.keyNorm, attention + "norm_k", 0.4);
      // Whole, or as the two that it joins.
      if (b == 0) {
        lora->adapt(block.gate, mlp + "gate_up", 0.5);
      } else {
        const auto half = block.gate.matrix.begin() + kShape.feedForward * kHidden;
        ReferenceProjection gates{{block.gate.matrix.begin(), half}, Matrix(kShape.feedForward)},
            gated{{half, block.gate.matrix.end()}, Matrix(kShape.feedForward)};
        lora->adapt(gates, mlp + "gate_layer", 0.5);
        lora->adapt(gated, mlp + "proj", 0.5);
        block.gate = joinedLayers({gates, gated});
      }
    }
    m.blocks.push_back(std::move(block));
  }
  return m;
}

// A ControlNet of so many blocks. Rounded, its file joins the halves of a gate, as
// Comfy-Org's does, and not in bf16. `biased`: whether its projections have biases.
ReferenceNet makeNet(RandomWeights &weights, uint32_t blocks, Stored as, bool biased = false) {
  using splash::test::biasedLayer;
  constexpr uint32_t attended = kShape.queryHeads * kShape.headSize;
  ReferenceNet net{.in = biasedLayer(weights, "control_img_in", kHidden, 2 * kChannels + 1),
                   .before = biasedLayer(weights, "control_blocks.0.before_proj", kHidden, kHidden, as),
                   .blocks = {},
                   .after = {}};
  for (uint32_t b = 0; b < blocks; ++b) {
    const std::string at = "control_blocks." + std::to_string(b) + ".", attention = at + "attn.", mlp = at + "img_mlp.";
    const auto layer = [&](const std::string &module, uint32_t outputs, uint32_t inputs) {
      return biased ? biasedLayer(weights, module, outputs, inputs, as)
                    : weights.storedLayer(as, module, outputs, inputs);
    };
    net.blocks.push_back(
        {.attentionNorm = Matrix(kHidden, 1.0),
         .feedForwardNorm = Matrix(kHidden, 1.0),
         .queryNorm = weights.tensor(attention + "norm_q.weight", {kShape.headSize}, 0.4, 2.0),
         .keyNorm = weights.tensor(attention + "norm_k.weight", {kShape.headSize}, 0.4, 2.0),
         .heads = joinedLayers({layer(attention + "to_q", attended, kHidden),
                                layer(attention + "to_k", attended, kHidden),
                                layer(attention + "to_v", attended, kHidden)}),
         .attention = layer(attention + "to_out.0", kHidden, attended),
         .gate = as != Stored::Bf16 ? layer(mlp + "gate_up", 2 * kShape.feedForward, kHidden)
                      : joinedLayers({layer(mlp + "gate_layer", kShape.feedForward, kHidden),
                                      layer(mlp + "proj", kShape.feedForward, kHidden)}),
         .feedForward = layer(mlp + "out", kHidden, kShape.feedForward)});
    net.after.push_back(biasedLayer(weights, at + "after_proj", kHidden, kHidden, as));
  }
  return net;
}

Matrix silu(Matrix values) {
  for (double &value : values) value /= 1.0 + std::exp(-value);
  return values;
}

// What the time of a level makes, after its last SiLU.
Matrix timeEmbedding(const Model &model, float sigma) {
  const auto bf16 = [](float value) { return static_cast<float>(__bf16(value)); };
  const double time = 1000.0 * bf16(bf16(1000.0f * sigma) / 1000.0f);
  Matrix waves(kWaves);
  for (uint32_t i = 0; i < kWaves / 2; ++i) {
    const double angle = time * std::pow(1e4, -2.0 * i / kWaves);
    waves[i] = std::cos(angle);
    waves[kWaves / 2 + i] = std::sin(angle);
  }
  return silu(model.second.apply(silu(model.first.apply(waves))));
}

// The blocks' table of one class.
Matrix modulation(const Model &model, float sigma) {
  const Matrix values = model.modulation.apply(timeEmbedding(model, sigma));  // [half][scale, gate][hidden]
  Matrix table;
  for (uint32_t half = 0; half < 2; ++half) {
    const auto scale = values.begin() + 2 * half * kHidden, gate = scale + kHidden;
    table.insert(table.end(), kHidden, 0.0);
    table.insert(table.end(), scale, gate);
    std::transform(gate, gate + kHidden, std::back_inserter(table), [](double value) { return std::tanh(value); });
  }
  return table;
}

// The finished latent, as rows.
std::vector<float> reference(const Model &model, const Request &request, const LatentSize &size,
                             const splash::metal::MetalBuffer &text, std::span<const Given> given,
                             std::span<const ReferenceNet> nets = {}) {
  std::vector<LatentSize> pictures;
  for (const Given &each : given) pictures.push_back(each.latent.size);
  const QwenImageSequence sequence(std::span(request.tokens).subspan(request.unread), pictures, size);
  const auto count = static_cast<uint32_t>(sequence.positions.size()),
             promptRows = sequence.before(Stretch::Of::Output);
  const std::span stretches = std::span(sequence.stretches).first(sequence.stretches.size() - 1);
  const std::vector<uint32_t> ends = qwenImageEnds(stretches);

  Matrix prompt;
  const auto append = [](Matrix &rows, const Matrix &more) { rows.insert(rows.end(), more.begin(), more.end()); };
  const auto *states = static_cast<const float *>(text.contents()) + request.unread * kTextWidth;
  auto picture = given.begin();
  for (const Stretch &stretch : stretches) {
    const bool isPicture = stretch.of == Stretch::Of::Given;
    const uint32_t tokens = isPicture ? stretch.rows / QwenImageSequence::kTokenRows : stretch.rows;
    if (isPicture) {
      const std::vector<float> rows = placesOf((picture++)->latent.video, kChannels);
      append(prompt, model.in.apply({rows.begin(), rows.end()}));
    } else {
      Matrix values =
          model.textIn.apply(rmsNorm({states, states + tokens * kTextWidth}, model.textNorm, kShape.epsilon));
      for (double &x : values) x *= 0.5 * (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x)));
      append(prompt, model.textOut.apply(values));
    }
    states += tokens * kTextWidth;
  }

  const auto frequencies = [](uint32_t dimensions) {
    std::vector<float> result(dimensions / 2);
    for (uint32_t i = 0; i < result.size(); ++i) result[i] = float(std::pow(1e4, -2.0 * i / dimensions));
    return result;
  };
  const std::vector<float> times = frequencies(16), sides = frequencies(56);
  std::vector<float> angles(size_t{count} * kShape.rotary);
  writeRotary(sequence.positions, {times, sides, sides}, angles);
  std::vector<RowClass> classes(count);  // the prompt's, at level 0, and the output's
  std::fill(classes.begin() + promptRows, classes.end(), 1);
  std::vector<std::vector<uint32_t>> attended;
  for (uint32_t row = 0; row < count; ++row)
    attended.push_back(splash::test::rowRange(0, row < promptRows ? ends[row] : count));

  Noise noise(request.seed);
  Latent latent = drawLatent(noise, size, kChannels);
  for (const Step &step : request.steps) {
    ReferenceRows rows{count, prompt, classes, {angles.begin(), angles.end()}, attended};
    const std::vector<float> noisy = placesOf(latent.video, kChannels);
    append(rows.residual, model.in.apply({noisy.begin(), noisy.end()}));
    Matrix table = modulation(model, 0.0f);
    append(table, modulation(model, step.sigma));
    std::vector<ReferenceRows> beside;
    for (const ReferenceNet &net : nets) {
      // The prompt goes by nothing.
      Matrix layer(size_t{promptRows} * kHidden);
      append(layer, net.in.apply({net.values.begin(), net.values.end()}));
      beside.push_back({count, net.start(rows.residual, layer), classes, rows.angles, attended});
    }
    for (uint32_t block = 0; block < kBlocks; ++block) {
      model.blocks[block].run(kShape, table, rows);
      for (size_t net = 0; net < nets.size(); ++net)
        nets[net].follow(block, kShape, [&](size_t) { return table; }, beside[net], rows.residual);
    }

    Matrix output(rows.residual.begin() + size_t{promptRows} * kHidden, rows.residual.end());
    center(output, kHidden);
    Matrix scale = model.outputScale.apply(timeEmbedding(model, step.sigma));
    for (double &value : scale) value += 1.0;
    Matrix velocity = model.out.apply(rmsNorm(std::move(output), scale, kShape.epsilon));
    for (double &value : velocity) value = -value;
    advance(latent, {size, channelsOf(std::vector<float>(velocity.begin(), velocity.end()), kChannels), {}}, step);
  }
  return placesOf(latent.video, kChannels);
}

void run(MetalBackend &backend, SsdReaders &readers, const std::string &name, const Request &request, bool adapted,
         Stored as, bool ane) {
  // Whether the Neural Engine takes a share, as of all weights that are rounded, and
  // how far that or int8 alone may be off.
  const bool shared = ane && as != Stored::Bf16;
  const double allowed = as == Stored::Int8 ? splash::test::kInt8Weights : shared ? 0.04 : splash::test::kBf16Weights;
  const splash::test::TemporaryDirectory directory("diffusion-qwen");
  std::mt19937 random(7);
  RandomWeights weights(random), lora(random);
  const Model model = makeModel(weights, adapted ? &lora : nullptr, as);
  weights.write(directory.path() / "model.safetensors");
  std::vector<AdapterFile> adapters;
  if (adapted) lora.write(adapters.emplace_back(directory.path() / "adapter" / "adapter.safetensors").path);
  std::normal_distribution<float> normal;
  const auto draw = [&] { return normal(random); };
  const size_t stateValues = request.tokens.size() * kTextWidth;
  const splash::metal::MetalBuffer text = splash::test::sharedBuffer(backend, stateValues * sizeof(float));
  std::generate_n(static_cast<float *>(text.contents()), stateValues, draw);
  std::vector<Given> given;
  for (const Request::Reference &reference : request.references) {
    Latent latent{latentSize(reference), {}, {}};
    latent.video.resize(size_t{QwenImageSequence::rows(latent.size)} * kChannels);
    std::ranges::generate(latent.video, draw);
    given.push_back({std::move(latent), {}});
  }

  const auto load = [&](std::optional<Arithmetic> attention, bool ane, const std::optional<AneShare> &share) {
    return Denoiser::load(backend, readers, std::make_shared<const SafetensorsCheckpoint>(directory.path()), adapters,
                          attention, ane, share);
  };
  const std::vector<float> expected =
      reference(model, request, {1, request.height / 16, request.width / 16}, text, given);
  splash::test::eachAttending(
      backend, directory.path(), "transformer_blocks.", "attn",
      [&](const splash::test::Attending &each) { return load(each.asked, ane, splash::test::kAneShare); },
      [&](Denoiser &denoiser, const std::string &attending) {
        const std::string both = name + ", " + attending;
        const Latent latent = splash::test::checkedLatent(backend, denoiser, request, text, given, kBlocks, 0.95,
                                                          shared ? kBlocks : 0, both);
        splash::test::requireCloseRows(placesOf(latent.video, kChannels), expected, kChannels, both, allowed);
      });

  // One of them, and two whose blocks follow others.
  std::vector<ReferenceNet> nets;
  const auto addNet = [&](bool narrow, bool biased) {
    RandomWeights stored(random);
    ReferenceNet net = makeNet(stored, narrow ? 2 : 1, narrow ? as : Stored::Bf16, biased);
    net.file = directory.path() / ("net" + std::to_string(nets.size())) / "net.safetensors";
    stored.write(net.file);
    net.strength = narrow ? 0.75f : -0.5f;
    net.places = narrow ? std::vector<uint32_t>{0, 2} : std::vector<uint32_t>{0};
    net.values.resize(size_t{request.height / 16} * (request.width / 16) * (2 * kChannels + 1));
    std::ranges::generate(net.values, draw);
    nets.push_back(std::move(net));
  };
  addNet(true, false);
  addNet(false, false);
  ReferenceNet again = nets.front();
  again.strength = 0.4f;
  std::ranges::generate(again.values, draw);
  nets.push_back(std::move(again));
  for (const uint32_t count : {1, 3}) {
    if (ane && (count > 1 || !shared)) continue;  // whose blocks are not all of rounded weights
    const std::span<const ReferenceNet> some = std::span(nets).first(count);
    const std::vector<float> controlled =
        reference(model, request, {1, request.height / 16, request.width / 16}, text, given, some);
    const std::string by = count == 1 ? " by a ControlNet" : " by three ControlNets, two of one file";
    const splash::test::Controlled c{name + by, directory.path(), adapters, request, text, given, some,
                                     {"transformer_blocks.", ".attn"}, kBlocks, kBlocks + (count == 1 ? 2 : 5)};
    const auto check = [&](const std::vector<float> &rows, const std::string &controls) {
      splash::test::requireCloseRows(rows, controlled, kChannels, controls, allowed);
    };
    if (ane)
      splash::test::checkControlsBesideAne([&](bool on) { return load({}, on, splash::test::kAneShare); }, c, check);
    else splash::test::checkControls(backend, readers, gMetallib, c, check);
  }

  // One whose projections have biases, for which the Neural Engine has no place, runs on
  // the GPU beside its share of the denoiser's blocks.
  if (shared) {
    addNet(true, true);
    const std::span<const ReferenceNet> biased = std::span(nets).last(1);
    const splash::test::Controlled c{name + " by a ControlNet with biases beside the Neural Engine",
                                     directory.path(), adapters, request, text, given, biased,
                                     {"transformer_blocks.", ".attn"}, kBlocks, kBlocks + 2};
    const std::unique_ptr<Denoiser> beside = load({}, true, splash::test::kAneShare);
    const uint64_t before = splash::ane::ProgramInstrumentation::evaluations();
    const std::vector<float> rows =
        splash::test::finishedRows(*beside, *beside->hold(splash::test::sequenceOf(*beside, c, true)), c, c.turns);
    require(splash::ane::ProgramInstrumentation::evaluations() - before ==
                splash::test::kAneEvaluations * kBlocks * request.steps.size(),
            c.name + ": it takes another share");
    splash::test::requireCloseRows(
        rows, reference(model, request, {1, request.height / 16, request.width / 16}, text, given, biased), kChannels,
        c.name, allowed);
  }

  if (!ane) splash::test::checkSteps(backend, readers, gMetallib, directory.path(), adapters, request, text, given, name,
                                      kHidden, {{"transformer_blocks", kBlocks}});

  // An output, or a picture in the prompt, whose rows alone are more than the
  // GPU may use.
  const std::unique_ptr<Denoiser> denoiser = load({}, ane, splash::test::kAneShare);
  denoiser->requireMemory(request);
  uint32_t side = 1024;
  while (uint64_t{side / 16} * (side / 16) * kHidden * sizeof(float) <=
         backend.capabilities().recommendedMaxWorkingSetBytes)
    side *= 2;
  Request large = request, reference = request;
  large.width = large.height = side;
  reference.references.push_back({{.width = side, .height = 2 * side}, {}});
  for (const Request &refused : {large, reference})
    splash::test::rejects([&] { denoiser->requireMemory(refused); }, "make it smaller or shorter",
                          name + ": a request larger than the memory was taken");
  if (!shared) return;
  splash::test::checkNeuralEngine(
      [&](bool on, const std::optional<AneShare> &share) { return load({}, on, share); }, request, text, given, name);
  if (!adapted) {
    Request more = request;
    more.width = 640;
    more.height = 512;
    splash::test::checkGivenUp([&](const AneShare &most) { return load({}, true, most); }, more, request, text, name);
  }
  if (!adapted)
    splash::test::checkSharesApart(
        backend, [&](Arithmetic attention) { return load(attention, true, {}); }, request, text, given, name);
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 3 && std::string_view(argv[2]) == "steps") return splash::diffusion::runStepsCommand(argv[1], "test");
      const bool ane = argc == 3 && std::string_view(argv[2]) == "ane";
      require(argc == 2 || ane, "usage: diffusion-qwen METALLIB [ane]");
      if (const std::optional<std::string> reason = splash::ane::unavailable(); ane && reason) {
        std::cout << "diffusion_qwen_test: no Neural Engine to test: " << *reason << '\n';
        return 0;
      }
      gMetallib = argv[1];
      MetalBackend backend(gMetallib);
      SsdReaders readers(4);
      Request request{.tokens = {1, 2, 3, 4, 5, 6, 7}, .unread = 2, .width = 128, .height = 96, .seed = 3};
      request.steps = {{.sigma = 1.0f, .next = 0.978453f}, {.sigma = 0.978453f, .next = 0.4f}, {.sigma = 0.4f}};
      run(backend, readers, "text", request, false, Stored::Int8, ane);
      constexpr uint32_t picture = kPictureToken;
      request.tokens = {1, 2, 3, picture, picture, picture, picture, 4, picture, picture, picture, 5, 6};
      request.references = {{{.width = 64, .height = 64}, {}}, {{.width = 32, .height = 96}, {}}};
      run(backend, readers, "pictures", request, true, Stored::Int8, ane);
      run(backend, readers, "pictures, of NVFP4 weights", request, true, Stored::Nvfp4, ane);
      // The Neural Engine takes no part of these.
      run(backend, readers, "pictures, of bf16 weights", request, true, Stored::Bf16, ane);
      std::cout << "diffusion_qwen_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_qwen_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}

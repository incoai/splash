// Z-Image's denoiser against an fp64 reference on small checkpoints of random
// weights: a picture whose rows and whose prompt's need rows to fill them up, and
// one of rows that need none, with two LoRAs, one with the names of ComfyUI and
// one with those of diffusers, that update every kind of block, its norms and the
// layers around the blocks, of int8 weights and of bf16 ones, and of those of a GGUF
// and of an fp8 file, written out as bf16 and as int8. Attention computes in what the
// checkpoint, which marks no block, asks for, and in int8. The reference
// takes the places of the rows, the noise and the steps of the latents from
// diffusion/ZImageSequence.hpp and Sampling.hpp, which diffusion_sequence_test.cpp
// checks. A request is counted to take the memory that it does, and one that takes
// more than there is is refused.
//
// With `ane`, beside the Neural Engine (diffusion/AneBlock.hpp), which takes a
// fixed share of each block over the whole sequence, fails, and takes the share that
// the blocks find; not under Metal's validation layer (diffusion_block_test.mm).
//
//   diffusion-zimage METALLIB [ane]
#include "ControlChecks.hpp"
#include "DenoiserChecks.hpp"
#include "StepsPeer.hpp"
#include "DiffusionCheckpoint.hpp"
#include "DiffusionReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "Checked.hpp"
#include "ane/Program.hpp"
#include "diffusion/Attention.hpp"
#include "diffusion/Block.hpp"
#include "diffusion/Checkpoint.hpp"
#include "diffusion/Denoiser.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/Rotary.hpp"
#include "diffusion/Sampling.hpp"
#include "diffusion/ZImageSequence.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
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
using splash::test::Stored;
using splash::test::ReferenceBlock;
using splash::test::ReferenceNet;
using splash::test::ReferenceProjection;
using splash::test::ReferenceRows;
using splash::test::require;
using splash::test::rmsNorm;

constexpr BlockShape kShape{.hidden = 256,
                            .feedForward = 512,
                            .queryHeads = 2,
                            .keyHeads = 2,
                            .headSize = 128,
                            .rotary = 128,
                            .neighbours = true,
                            .updateNorms = true,
                            .epsilon = 1e-5f};
constexpr uint32_t kHidden = kShape.hidden, kTextWidth = 320, kTimeWidth = 256, kChannels = kFlux1LatentChannels,
                   kRefiners = 2, kBlocks = 3;

// A denoiser as the reference computes with it.
struct Model final {
  Matrix textNorm, textFill, pictureFill;
  ReferenceProjection text, in, out, outputScale;
  ReferenceProjection first, second;                     // of time
  std::vector<ReferenceBlock> textBlocks, blocks;        // the picture's refiners before the others
  std::vector<ReferenceProjection> modulations;          // a block's
};

// `comfy` and `diffusers`: LoRAs by the names of each, or none.
Model makeModel(RandomWeights &weights, Stored as, RandomWeights *comfy, RandomWeights *diffusers) {
  const auto stored = [&](const std::string &module, uint32_t outputs, uint32_t inputs) {
    return weights.storedLayer(as, module, outputs, inputs);
  };
  const auto layer = [&](const std::string &module, uint32_t outputs, uint32_t inputs) {
    ReferenceProjection result = weights.layer(module, outputs, inputs);
    if (comfy) comfy->adapt(result, module, 0.5);
    return result;
  };
  Model m{.textNorm = weights.norm("cap_embedder.0", kTextWidth),
          .textFill = weights.tensor("cap_pad_token", {1, kHidden}, 1.0),
          .pictureFill = weights.tensor("x_pad_token", {1, kHidden}, 1.0),
          .text = layer("cap_embedder.1", kHidden, kTextWidth),
          .in = layer("x_embedder", kHidden, kChannels),
          .out = layer("final_layer.linear", kChannels, kHidden),
          .outputScale = layer("final_layer.adaLN_modulation.1", kHidden, kTimeWidth),
          .first = layer("t_embedder.mlp.0", 128, kZImageWaves),
          .second = layer("t_embedder.mlp.2", kTimeWidth, 128),
          .textBlocks = {},
          .blocks = {},
          .modulations = {}};
  if (comfy) comfy->change(m.textNorm, "cap_embedder.0", 0.2);
  if (diffusers) {
    diffusers->adapt(m.in, "all_x_embedder.2-1", 0.5);
    diffusers->adapt(m.out, "all_final_layer.2-1.linear", 0.5);
    diffusers->adapt(m.outputScale, "all_final_layer.2-1.adaLN_modulation.1", 0.5);
  }
  constexpr uint32_t attended = kShape.queryHeads * kShape.headSize;
  const auto block = [&](const std::string &at) {
    const std::string attention = at + "attention.", mlp = at + "feed_forward.";
    const auto projection = [&](const std::string &module, uint32_t outputs, uint32_t inputs) {
      ReferenceProjection result = stored(module, outputs, inputs);
      if (comfy) comfy->adapt(result, module, 0.5);
      return result;
    };
    ReferenceProjection gates = projection(mlp + "w1", kShape.feedForward, kHidden),
                        gated = projection(mlp + "w3", kShape.feedForward, kHidden);
    gates.matrix.insert(gates.matrix.end(), gated.matrix.begin(), gated.matrix.end());
    gates.bias.resize(2 * kShape.feedForward);
    ReferenceBlock result{.attentionNorm = weights.norm(at + "attention_norm1", kHidden),
                          .feedForwardNorm = weights.norm(at + "ffn_norm1", kHidden),
                          // Of 1, so that a row attends some others more. Twice as large, they made
                          // four times as much of the weights' rounding: each update has the size
                          // that its norm gives it, however small what a row attends was.
                          .queryNorm = weights.tensor(attention + "q_norm.weight", {kShape.headSize}, 0.2, 1.0),
                          .keyNorm = weights.tensor(attention + "k_norm.weight", {kShape.headSize}, 0.2, 1.0),
                          .heads = projection(attention + "qkv", 3 * attended, kHidden),
                          .attention = projection(attention + "out", kHidden, attended),
                          .gate = std::move(gates),
                          .feedForward = projection(mlp + "w2", kHidden, kShape.feedForward),
                          .attentionUpdateNorm = weights.norm(at + "attention_norm2", kHidden),
                          .feedForwardUpdateNorm = weights.norm(at + "ffn_norm2", kHidden)};
    if (comfy) comfy->change(result.attentionUpdateNorm, at + "attention_norm2", 0.4);
    if (diffusers) {
      diffusers->change(result.queryNorm, attention + "norm_q", 0.2);
      diffusers->change(result.keyNorm, attention + "norm_k", 0.2);
      diffusers->adapt(result.attention, attention + "to_out.0", 0.5);
      // The queries, keys and values, which the checkpoint joins.
      const size_t part = size_t{attended} * kHidden;
      const char *const names[] = {"to_q", "to_k", "to_v"};
      for (size_t i = 0; i < 3; ++i) {
        const auto from = result.heads.matrix.begin() + ptrdiff_t(i * part);
        ReferenceProjection one{{from, from + ptrdiff_t(part)}, Matrix(attended)};
        diffusers->adapt(one, attention + names[i], 0.5);
        std::ranges::copy(one.matrix, from);
      }
    }
    return result;
  };
  m.textBlocks.push_back(block("context_refiner.0."));
  for (uint32_t b = 0; b < kRefiners + kBlocks; ++b) {
    const std::string at = b < kRefiners ? "noise_refiner." + std::to_string(b) + "."
                                         : "layers." + std::to_string(b - kRefiners) + ".";
    m.blocks.push_back(block(at));
    // Of the same weights as the blocks' projections, but with a bias.
    ReferenceProjection modulation = stored(at + "adaLN_modulation.0", 4 * kHidden, kTimeWidth);
    modulation.bias = weights.tensor(at + "adaLN_modulation.0.bias", {4 * kHidden}, 0.3);
    if (comfy) comfy->adapt(modulation, at + "adaLN_modulation.0", 0.5);
    m.modulations.push_back(std::move(modulation));
  }
  return m;
}

// A ControlNet of the first version, whose refiners make its own rows ready alone, or of
// the second, whose refiners add to the denoiser's as its other blocks do. It has the
// names of diffusers.
ReferenceNet makeNet(RandomWeights &weights, uint32_t blocks, bool second, Stored as) {
  using splash::test::biasedLayer, splash::test::joinedLayers;
  constexpr uint32_t attended = kShape.queryHeads * kShape.headSize;
  const auto layer = [&](const std::string &module, uint32_t outputs, uint32_t inputs) {
    return weights.storedLayer(as, module, outputs, inputs);
  };
  ReferenceNet net{.in = biasedLayer(weights, "control_all_x_embedder.2-1", kHidden,
                                     second ? 2 * kChannels + 4 : kChannels),
                   .before = {},
                   .blocks = {},
                   .after = {},
                   .refiners = kRefiners};
  if (second) net.before = biasedLayer(weights, "control_noise_refiner.0.before_proj", kHidden, kHidden, as);
  net.middle = biasedLayer(weights, "control_layers.0.before_proj", kHidden, kHidden, as);
  for (uint32_t b = 0; b < kRefiners + blocks; ++b) {
    const std::string at = b < kRefiners ? "control_noise_refiner." + std::to_string(b) + "."
                                         : "control_layers." + std::to_string(b - kRefiners) + ".",
                      attention = at + "attention.", mlp = at + "feed_forward.";
    net.blocks.push_back(
        {.attentionNorm = weights.norm(at + "attention_norm1", kHidden),
         .feedForwardNorm = weights.norm(at + "ffn_norm1", kHidden),
         .queryNorm = weights.tensor(attention + "norm_q.weight", {kShape.headSize}, 0.2, 1.0),
         .keyNorm = weights.tensor(attention + "norm_k.weight", {kShape.headSize}, 0.2, 1.0),
         .heads = joinedLayers({layer(attention + "to_q", attended, kHidden),
                                layer(attention + "to_k", attended, kHidden),
                                layer(attention + "to_v", attended, kHidden)}),
         .attention = layer(attention + "to_out.0", kHidden, attended),
         .gate = joinedLayers({layer(mlp + "w1", kShape.feedForward, kHidden),
                               layer(mlp + "w3", kShape.feedForward, kHidden)}),
         .feedForward = layer(mlp + "w2", kHidden, kShape.feedForward),
         .attentionUpdateNorm = weights.norm(at + "attention_norm2", kHidden),
         .feedForwardUpdateNorm = weights.norm(at + "ffn_norm2", kHidden)});
    net.modulations.push_back(biasedLayer(weights, at + "adaLN_modulation.0", 4 * kHidden, kTimeWidth, as));
    net.after.push_back(second || b >= kRefiners ? biasedLayer(weights, at + "after_proj", kHidden, kHidden, as)
                                                 : ReferenceProjection{});
  }
  return net;
}

Matrix silu(Matrix values) {
  for (double &value : values) value /= 1.0 + std::exp(-value);
  return values;
}

Matrix timeEmbedding(const Model &model, float sigma) {
  Matrix waves(kZImageWaves);
  for (uint32_t i = 0; i < kZImageWaves / 2; ++i) {
    const double angle = 1000.0 * (1.0 - sigma) * std::pow(1e4, -2.0 * i / kZImageWaves);
    waves[i] = std::cos(angle);
    waves[kZImageWaves / 2 + i] = std::sin(angle);
  }
  return model.second.apply(silu(model.first.apply(waves)));
}

// A block's table of one class, of [half][scale, gate][hidden].
Matrix table(const Matrix &values) {
  Matrix result;
  for (uint32_t half = 0; half < 2; ++half) {
    const auto scale = values.begin() + 2 * half * kHidden, gate = scale + kHidden;
    result.insert(result.end(), kHidden, 0.0);
    result.insert(result.end(), scale, gate);
    std::transform(gate, gate + kHidden, std::back_inserter(result), [](double value) { return std::tanh(value); });
  }
  return result;
}

// Fills rows up to a multiple of 32 with copies of one.
void fillUp(Matrix &rows, const Matrix &one) {
  while (rows.size() % (32 * kHidden)) rows.insert(rows.end(), one.begin(), one.end());
}

// The finished latent, as rows.
std::vector<float> reference(const Model &model, const Request &request, const LatentSize &size,
                             const splash::metal::MetalBuffer &text, std::span<const ReferenceNet> nets = {}) {
  const auto tokens = static_cast<uint32_t>(request.tokens.size());
  const ZImageSequence sequence(tokens, size);
  const auto count = static_cast<uint32_t>(sequence.positions.size());
  const auto frequencies = [](uint32_t dimensions) {
    std::vector<float> result(dimensions / 2);
    for (uint32_t i = 0; i < result.size(); ++i) result[i] = float(std::pow(256.0, -2.0 * i / dimensions));
    return result;
  };
  const std::vector<float> times = frequencies(32), sides = frequencies(48);
  std::vector<float> turned(size_t{count} * kShape.rotary);
  writeRotary(sequence.positions, {times, sides, sides}, turned);
  // Rows of the sequence from row `first` on.
  const auto rowsOf = [&](Matrix residual, uint32_t first) {
    const auto rows = static_cast<uint32_t>(residual.size() / kHidden);
    const auto angles = turned.begin() + ptrdiff_t(first) * kShape.rotary;
    return ReferenceRows{rows, std::move(residual), std::vector<RowClass>(rows),
                         {angles, angles + ptrdiff_t(rows) * kShape.rotary}};
  };

  const auto *states = static_cast<const float *>(text.contents());
  Matrix embedded = model.text.apply(rmsNorm({states, states + tokens * kTextWidth}, model.textNorm, kShape.epsilon));
  fillUp(embedded, model.textFill);
  ReferenceRows prompt = rowsOf(std::move(embedded), 0);
  for (const ReferenceBlock &block : model.textBlocks)
    block.run(kShape, splash::test::plainModulation(kHidden), prompt);

  Noise noise(request.seed);
  Latent latent = drawLatent(noise, size, kChannels, kFlux1LatentPatch);
  for (const Step &step : request.steps) {
    const Matrix time = timeEmbedding(model, step.sigma);
    const auto run = [&](size_t block, ReferenceRows &rows) {
      model.blocks[block].run(kShape, table(model.modulations[block].apply(time)), rows);
    };
    const std::vector<float> noisy = zImageRows(latent.video);
    Matrix picture = model.in.apply({noisy.begin(), noisy.end()});
    const size_t values = picture.size();
    std::vector<ReferenceRows> beside;  // the picture's alone
    for (const ReferenceNet &net : nets) {
      const Matrix layer = net.in.apply({net.values.begin(), net.values.end()});
      beside.push_back(rowsOf(net.before.bias.empty() ? layer : net.start(picture, layer), prompt.rows));
    }
    const auto tableOf = [&](const ReferenceNet &net) {
      return [&net, &time](size_t block) { return table(net.modulations[block].apply(time)); };
    };
    fillUp(picture, model.pictureFill);
    ReferenceRows refined = rowsOf(std::move(picture), prompt.rows);
    for (uint32_t block = 0; block < kRefiners; ++block) {
      run(block, refined);
      for (size_t net = 0; net < nets.size(); ++net)
        nets[net].run(block, kShape, tableOf(nets[net]), beside[net], refined.residual);
    }
    for (size_t net = 0; net < nets.size(); ++net) {
      Matrix rows = nets[net].middle.apply(beside[net].residual);
      for (size_t i = 0; i < rows.size(); ++i) rows[i] += refined.residual[i];
      beside[net].residual = std::move(rows);
    }
    Matrix joined = prompt.residual;
    joined.insert(joined.end(), refined.residual.begin(), refined.residual.end());
    ReferenceRows all = rowsOf(std::move(joined), 0);
    for (uint32_t block = 0; block < kBlocks; ++block) {
      run(kRefiners + block, all);
      for (size_t net = 0; net < nets.size(); ++net)
        nets[net].follow(block, kShape, tableOf(nets[net]), beside[net], all.residual, prompt.residual.size());
    }

    const auto first = all.residual.begin() + ptrdiff_t(prompt.residual.size());
    Matrix output(first, first + ptrdiff_t(values));
    center(output, kHidden);
    Matrix scale = model.outputScale.apply(silu(time));
    for (double &value : scale) value += 1.0;
    const Matrix velocity = model.out.apply(rmsNorm(std::move(output), scale, 1e-6));
    advance(latent, {size, zImageLatent(std::vector<float>(velocity.begin(), velocity.end())), {}}, step);
  }
  return zImageRows(latent.video);
}

// `asked`: what a request asks for.
void run(MetalBackend &backend, SsdReaders &readers, const std::string &name, const Request &request, bool adapted,
         Stored as, const AskedArithmetic &asked, bool ane) {
  // `shared`: whether the Neural Engine takes a share, as of all weights that are rounded.
  const bool packed = as != Stored::Int8 && as != Stored::Bf16, shared = ane && as != Stored::Bf16,
             matrixUnits = backend.capabilities().hasMatrixUnits(),
             int8 = as == Stored::Int8 || (packed && asked.packed == Arithmetic::Int8 && matrixUnits);
  const splash::test::TemporaryDirectory directory("diffusion-zimage");
  std::mt19937 random(7);
  RandomWeights weights(random), comfy(random), diffusers(random);
  const Model model = makeModel(weights, as, adapted ? &comfy : nullptr, adapted ? &diffusers : nullptr);
  const std::filesystem::path file = directory.path() / (as == Stored::Gguf ? "model.gguf" : "model.safetensors");
  as == Stored::Gguf ? weights.writeGguf(file) : weights.write(file);
  std::vector<AdapterFile> adapters;
  if (adapted) {
    comfy.write(adapters.emplace_back(directory.path() / "comfy" / "adapter.safetensors").path);
    diffusers.write(adapters.emplace_back(directory.path() / "diffusers" / "adapter.safetensors").path);
  }
  const auto load = [&](bool ane, const std::optional<splash::diffusion::AneShare> &share) {
    return Denoiser::load(backend, readers, openCheckpoint(backend, file), adapters, asked, ane, share);
  };
  const std::unique_ptr<Denoiser> denoiser = load(ane, splash::test::kAneShare);
  const bool rounds = asked.attention == Arithmetic::Int8 && matrixUnits;
  require(denoiser->textLayers() == std::vector<uint32_t>{35} &&
              denoiser->precision().int8Attentions == (rounds ? kRefiners + kBlocks : 0) &&
              denoiser->precision().int8Projections == (int8 ? 4 * (kRefiners + kBlocks) : 0),
          name + ": reads other layers of its text encoder, or attends in another arithmetic");

  std::normal_distribution<float> normal;
  const size_t stateValues = request.tokens.size() * kTextWidth;
  const splash::metal::MetalBuffer text = splash::test::sharedBuffer(backend, stateValues * sizeof(float));
  std::generate_n(static_cast<float *>(text.contents()), stateValues, [&] { return normal(random); });

  const Latent latent =
      splash::test::checkedLatent(backend, *denoiser, request, text, {}, kRefiners + kBlocks, 0.9,
                                  shared ? kBlocks : 0, name);
  const LatentSize size{1, request.height / 16, request.width / 16};
  // The norm of an update makes as much of what int8 attention rounds as of the rest.
  // Of a file's int8 weights the rows alone are rounded, of others the weights too.
  const double allowed = packed && (int8 || shared) ? 0.04
                         : int8         ? splash::test::kInt8Weights
                         : rounds       ? 0.02
                                        : splash::test::kBf16Weights;
  splash::test::requireCloseRows(zImageRows(latent.video), reference(model, request, size, text), kChannels, name,
                                 allowed);

  // What it holds for a run alone it gives back, all that it says, and has again for the
  // next: what the GPU alone does, and the int8 weights that it makes for the Neural
  // Engine of others.
  if (shared) {
    const std::vector<float> rows(size_t{size.height} * size.width * kChannels, 0.5f);
    const auto givesBack = [&](Denoiser &of) {
      const auto held = of.hold(of.sequenceOf(request, text, {}));
      const auto step = [&] { return held->velocity(rows, request.steps.front(), {}, true); };
      const auto made = step();
      const uint64_t before = backend.memoryStats().allocatedBytes,
                     given = of.giveBack(std::numeric_limits<uint64_t>::max()),
                     freed = before - backend.memoryStats().allocatedBytes;
      // Memory goes by whole pages, of which it counts what it asked for.
      require(freed >= given, name + ": it says to give back " + std::to_string(given) + " bytes and frees " +
                                  std::to_string(freed));
      require(step() == made, name + ": a step is another after it gave its memory back");
      return given;
    };
    constexpr uint64_t attended = kShape.queryHeads * kShape.headSize, gates = kShape.feedForward;
    uint64_t codes = 0;
    if (!int8)
      for (const auto &[outputs, inputs] : {std::pair{3 * attended, uint64_t{kHidden}}, {uint64_t{kHidden}, attended},
                                            {2 * gates, uint64_t{kHidden}}, {uint64_t{kHidden}, gates}})
        codes += splash::alignUp(outputs * inputs) + splash::alignUp(outputs * 2);
    const uint64_t alone = givesBack(*load(false, {})), beside = givesBack(*denoiser);
    require(beside == alone + codes, name + ": beside the Neural Engine it gives back " + std::to_string(beside) +
                                         " bytes, and the GPU alone " + std::to_string(alone));
  }
  if (!ane && packed && !adapted) splash::test::checkPackedWeights(gMetallib, file, matrixUnits, name);
  if (!ane && as != Stored::Gguf && (!packed || !int8))
    splash::test::checkSteps(backend, readers, gMetallib, directory.path(), adapters, request, text, {}, name, kHidden,
                             {{"noise_refiner", kRefiners, true}, {"layers", kBlocks}});

  std::vector<ReferenceNet> nets;
  for (const bool second : {true, false}) {
    RandomWeights own(random);
    ReferenceNet net = makeNet(own, second ? 2 : 1, second, second && as != Stored::Gguf ? as : Stored::Bf16);
    net.file = directory.path() / ("net" + std::to_string(nets.size())) / "net.safetensors";
    own.write(net.file);
    net.strength = second ? 0.75f : -0.5f;
    net.places = second ? std::vector<uint32_t>{0, 2} : std::vector<uint32_t>{0};
    net.values.resize(size_t{size.height} * size.width * net.in.inputs());
    std::ranges::generate(net.values, [&] { return normal(random); });
    nets.push_back(std::move(net));
  }
  ReferenceNet again = nets.front();
  again.strength = 0.4f;
  std::ranges::generate(again.values, [&] { return normal(random); });
  nets.push_back(std::move(again));
  // Those that are asked for nothing. A GGUF is no file that the checks read.
  if (!ane && !asked.attention && (!packed || (as != Stored::Gguf && !int8 && adapted)))
    for (const uint32_t count : {1, 3}) {
      const std::span<const ReferenceNet> some = std::span(nets).first(count);
      const std::vector<float> controlled = reference(model, request, size, text, some);
      const uint32_t blocks = kRefiners + kBlocks;
      splash::test::checkControls(
          backend, readers, gMetallib,
          {name + (count == 1 ? " by a ControlNet" : " by three ControlNets, two of one file"), directory.path(),
           adapters, request, text, {}, some, {"layers.", ".attention"}, blocks,
           blocks + (count == 1 ? 2 : 5) + count * kRefiners},
          [&](const std::vector<float> &rows, const std::string &controls) {
            const bool rounds = controls.find("int8 attention") != std::string::npos;
            splash::test::requireCloseRows(rows, controlled, kChannels, controls,
                                           int8     ? splash::test::kInt8Weights
                                           : rounds ? 0.02
                                                    : splash::test::kBf16Weights);
          });
    }

  // What a ControlNet's blocks make of the noise levels, where it comes once these are
  // known, it makes for all of them at its first step.
  {
    std::map<std::string, uint32_t> reads;
    std::mutex reading;
    const auto counted = splash::test::partOf(
        nets.front().file, [](const std::string &) { return true; },
        [&](const std::string &tensor) {
          const std::lock_guard lock(reading);
          if (tensor.ends_with("adaLN_modulation.0.weight")) ++reads[tensor];
        });
    std::vector<float> sigmas;
    for (const splash::diffusion::Step &step : request.steps) sigmas.push_back(step.sigma);
    denoiser->expect(sigmas);
    splash::diffusion::Sequence sequence = denoiser->sequenceOf(request, text, {});
    sequence.controls.push_back({counted, 1.0f, nets.front().places, nets.front().values});
    const auto held = denoiser->hold(sequence);
    const std::vector<float> rows(size_t{size.height} * size.width * kChannels, 0.5f);
    std::map<std::string, uint32_t> once;
    for (const splash::diffusion::Step &step : request.steps) {
      static_cast<void>(held->velocity(rows, step, {}, true));
      if (once.empty()) once = reads;
      require(!reads.empty() && reads == once, name + ": a ControlNet's modulation is read again for another step");
    }
    denoiser->forget(*counted);
  }

  // A ControlNet's blocks run over fewer rows than the Neural Engine takes a share of,
  // which it takes of the denoiser's own as without.
  if (shared) {
    const std::span<const ReferenceNet> one = std::span(nets).first(1);
    const splash::test::Controlled c{name + " by a ControlNet beside the Neural Engine", directory.path(), adapters,
                                     request, text, {}, one, {}, kRefiners + kBlocks, 2 * kRefiners + kBlocks + 2};
    const uint64_t before = splash::ane::ProgramInstrumentation::evaluations();
    const std::vector<float> rows =
        splash::test::finishedRows(*denoiser, *denoiser->hold(splash::test::sequenceOf(*denoiser, c, true)), c,
                                   c.turns);
    require(splash::ane::ProgramInstrumentation::evaluations() - before ==
                splash::test::kAneEvaluations * kBlocks * request.steps.size(),
            c.name + ": it takes another share");
    splash::test::requireCloseRows(rows, reference(model, request, size, text, one), kChannels, c.name, allowed);

    // Beside LoRAs that update every block it has no functions for blocks without
    // updates, and needs none.
    RandomWeights every(random);
    for (uint32_t block = 0; block < kBlocks; ++block) {
      splash::test::ReferenceProjection updated = model.blocks[kRefiners + block].feedForward;
      every.adapt(updated, "layers." + std::to_string(block) + ".feed_forward.w2", 0.5);
    }
    const AdapterFile lora{directory.path() / "every" / "adapter.safetensors"};
    every.write(lora.path);
    const std::unique_ptr<Denoiser> beside = Denoiser::load(backend, readers, openCheckpoint(backend, file), {&lora, 1},
                                                            asked, true, splash::test::kAneShare);
    const auto programsAfter = [&](bool controlled) {
      const auto held = beside->hold(splash::test::sequenceOf(*beside, c, controlled));
      static_cast<void>(splash::test::finishedRows(*beside, *held, c, controlled ? c.turns : c.blocks));
      return splash::ane::ProgramInstrumentation::programs();
    };
    const uint64_t programs = programsAfter(false);
    require(programsAfter(true) == programs, c.name + ": macOS compiles a program that nothing runs");
  }

  const Given picture{{size, latent.video, {}}, {}};
  splash::test::rejects([&] { static_cast<void>(denoiser->denoise(request, text, {&picture, 1}, [](auto...) {}, {})); },
                        "a prompt alone", name + ": a picture to edit was taken");
  denoiser->requireMemory(request);
  Request large = request;
  large.width = large.height = 1024;
  while (uint64_t{large.width / 16} * (large.width / 16) * kHidden * sizeof(float) <=
         backend.capabilities().recommendedMaxWorkingSetBytes)
    large.width = large.height *= 2;
  splash::test::rejects([&] { denoiser->requireMemory(large); }, "make it smaller or shorter",
                        name + ": a request larger than the memory was taken");
  if (shared) splash::test::checkNeuralEngine(load, request, text, {}, name);
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 3 && std::string_view(argv[2]) == "steps") return splash::diffusion::runStepsCommand(argv[1], "test");
      const bool ane = argc == 3 && std::string_view(argv[2]) == "ane";
      require(argc == 2 || ane, "usage: diffusion-zimage METALLIB [ane]");
      if (const std::optional<std::string> reason = splash::ane::unavailable(); ane && reason) {
        std::cout << "diffusion_zimage_test: no Neural Engine to test: " << *reason << '\n';
        return 0;
      }
      gMetallib = argv[1];
      MetalBackend backend(gMetallib);
      SsdReaders readers(4);
      Request request{.tokens = {1, 2, 3, 4, 5, 6, 7}, .width = 160, .height = 96, .seed = 3};
      request.steps = {{.sigma = 1.0f, .next = 0.9f}, {.sigma = 0.9f, .next = 0.5f}, {.sigma = 0.5f}};
      Request filled = request;
      filled.tokens.assign(32, 1);
      filled.width = 128;
      filled.height = 64;
      for (const std::optional<Arithmetic> attention : {std::optional<Arithmetic>{}, {Arithmetic::Int8}}) {
        const std::string in = attention ? ", int8 attention" : "";
        run(backend, readers, "text" + in, request, false, Stored::Int8, attention, ane);
        run(backend, readers, "with LoRAs" + in, filled, true, Stored::Int8, attention, ane);
        // The Neural Engine takes no part of these.
        run(backend, readers, "with LoRAs, of bf16 weights" + in, filled, true, Stored::Bf16, attention, ane);
      }
      for (const auto &[as, name] : {std::pair{Stored::Gguf, "a GGUF"}, {Stored::Fp8, "fp8 weights"},
                                     {Stored::Nvfp4, "NVFP4 weights"}})
        for (const Arithmetic written : {Arithmetic::Bf16, Arithmetic::Int8}) {
          const std::string in = std::string(", of ") + name + (written == Arithmetic::Int8 ? " as int8" : " as bf16");
          run(backend, readers, "text" + in, request, false, as, {std::nullopt, written}, ane);
          run(backend, readers, "with LoRAs" + in, filled, true, as, {std::nullopt, written}, ane);
        }
      std::cout << "diffusion_zimage_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_zimage_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}

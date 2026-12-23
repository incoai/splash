#pragma once

#include "DenoiserChecks.hpp"
#include "DiffusionCheckpoint.hpp"
#include "DiffusionReference.hpp"
#include "StepsPeer.hpp"
#include "TestChecks.hpp"
#include "diffusion/Denoiser.hpp"
#include "diffusion/Sampling.hpp"
#include "diffusion/Sequence.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::test {

// A ControlNet (diffusion/ControlNet.hpp) as the reference computes with it, and how
// a request goes by it.
struct ReferenceNet final {
  ReferenceProjection in, before;
  std::vector<ReferenceBlock> blocks;
  std::vector<ReferenceProjection> after;
  std::vector<ReferenceProjection> modulations{};  // a block's, of a model whose blocks have their own
  // So many blocks come first that run beside those that refine the denoiser's output,
  // and what the rows go through after them.
  uint32_t refiners = 0;
  ReferenceProjection middle{};
  std::filesystem::path file{};
  float strength = 1.0f;
  std::vector<uint32_t> places{};  // the denoiser's blocks that its own follow
  std::vector<float> values{};     // a row of them for each of the output's picture

  // What its rows start from: the denoiser's, and what `before` makes of the rows
  // that `layer` made of what they go by.
  [[nodiscard]] Matrix start(const Matrix &own, const Matrix &layer) const {
    Matrix rows = before.apply(layer);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] += own[i];
    return rows;
  }
  // Runs the block that follows the denoiser's `own`, if one does, and adds what it
  // makes to the rows of `residual` from value `first` on for which `adds` holds.
  void follow(uint32_t own, const diffusion::BlockShape &shape, const std::function<Matrix(size_t block)> &table,
              ReferenceRows &rows, Matrix &residual, size_t first = 0,
              const std::function<bool(size_t row)> &adds = {}) const {
    const auto place = std::ranges::find(places, own);
    if (place == places.end()) return;
    run(refiners + static_cast<size_t>(place - places.begin()), shape, table, rows, residual, first, adds);
  }
  void run(size_t block, const diffusion::BlockShape &shape, const std::function<Matrix(size_t block)> &table,
           ReferenceRows &rows, Matrix &residual, size_t first = 0,
           const std::function<bool(size_t row)> &adds = {}) const {
    blocks[block].run(shape, table(block), rows);
    if (after[block].bias.empty()) return;
    const Matrix added = after[block].apply(rows.residual);
    for (size_t i = 0; i < added.size(); ++i)
      if (!adds || adds(i / shape.hidden)) residual[first + i] += strength * added[i];
  }
};

// A layer with a bias.
inline ReferenceProjection biasedLayer(RandomWeights &weights, const std::string &module, uint64_t outputs,
                                       uint64_t inputs, Stored as = Stored::Bf16) {
  ReferenceProjection result = weights.storedLayer(as, module, outputs, inputs);
  result.bias = weights.tensor(module + ".bias", {outputs}, 0.1);
  return result;
}
// The outputs of modules one after another.
inline ReferenceProjection joinedLayers(std::initializer_list<ReferenceProjection> modules) {
  ReferenceProjection result;
  for (const ReferenceProjection &module : modules) {
    result.matrix.insert(result.matrix.end(), module.matrix.begin(), module.matrix.end());
    result.bias.insert(result.bias.end(), module.bias.begin(), module.bias.end());
  }
  return result;
}

// A checkpoint of those of a file's tensors that `keeps` holds for, which calls `reads`
// with the name of each that is read.
inline std::shared_ptr<const model::SafetensorsCheckpoint> partOf(
    const std::filesystem::path &file, const std::function<bool(const std::string &tensor)> &keeps,
    const std::function<void(const std::string &tensor)> &reads = [](const std::string &) {}) {
  const auto whole = std::make_shared<const model::SafetensorsCheckpoint>(file);
  std::vector<model::SafetensorsCheckpoint::Tensor> tensors;
  for (const std::string &name : whole->names("")) {
    const model::SourceTensor &tensor = whole->require(name);
    if (keeps(name)) tensors.push_back({name, tensor.dtype, tensor.shape});
  }
  return std::make_shared<const model::SafetensorsCheckpoint>(
      "a part", tensors, [whole, tensors, reads](size_t tensor, uint64_t offset, std::span<uint8_t> bytes) {
        reads(tensors[tensor].name);
        whole->require(tensors[tensor].name).read(offset, bytes);
      });
}

// The attention that a request asks for, or none, and whether the checkpoint has marks
// that its own blocks attend in int8, which a ControlNet's do not.
struct ControlledAttention final {
  std::string name;
  std::optional<diffusion::Arithmetic> asked;
  bool marked = false;
};
inline std::vector<ControlledAttention> controlledAttentions() {
  return {{"bf16 attention", {}},
          {"int8 attention", diffusion::Arithmetic::Int8},
          {"int8 attention but the nets'", {}, true}};
}

// A request that goes by ControlNets, of a denoiser whose file is model.safetensors in
// `directory`. `queries`: the module of a block's queries, before and after its number.
struct Controlled final {
  std::string name;
  std::filesystem::path directory;
  std::span<const diffusion::AdapterFile> adapters;
  const diffusion::Request &request;
  const metal::MetalBuffer &text;
  std::span<const diffusion::Given> given;
  std::span<const ReferenceNet> nets;
  std::pair<std::string, std::string> queries;
  uint32_t blocks = 0, turns = 0;  // that run without the nets and with them
};

// The finished rows of its steps, of which each must run `turns` blocks.
inline std::vector<float> finishedRows(diffusion::Denoiser &denoiser, diffusion::Denoiser::Held &held,
                                       const Controlled &c, uint32_t turns) {
  using diffusion::Latent, diffusion::Step;
  const auto velocity = [&](const Latent &latent, const Step &step) {
    uint32_t next = 0;
    const std::vector<float> made = held.velocity(denoiser.rowsOf(latent), step, [&](uint32_t place, double) {
      // The same again where the Neural Engine failed.
      require(place == next || !place, c.name + ": progress skipped a block");
      next = place + 1;
    }, true);
    require(next == turns && held.turns() == turns, c.name + ": other blocks run than the step has");
    return denoiser.latentOf(made, latent.size);
  };
  return denoiser.rowsOf(sample(c.request, denoiser.outputSize(c.request), denoiser.channels(), velocity, {},
                                denoiser.patch()));
}
// Its sequence, with the nets if they are to run.
inline diffusion::Sequence sequenceOf(const diffusion::Denoiser &denoiser, const Controlled &c, bool controlled) {
  diffusion::Sequence sequence = denoiser.sequenceOf(c.request, c.text, c.given);
  if (controlled)
    for (const ReferenceNet &net : c.nets)
      sequence.controls.push_back({std::make_shared<const model::SafetensorsCheckpoint>(net.file), net.strength,
                                   net.places, net.values});
  return sequence;
}

// Requires that the Neural Engine takes its share of a net's blocks too, of int8 weights
// all, and that where a run fails there the step is the GPU's alone. `load`: the
// denoiser beside it, or not.
inline void checkControlsBesideAne(
    const std::function<std::unique_ptr<diffusion::Denoiser>(bool ane)> &load, const Controlled &c,
    const std::function<void(const std::vector<float> &rows, const std::string &name)> &check) {
  using ane::ProgramInstrumentation;
  const auto made = [&](diffusion::Denoiser &denoiser) {
    return finishedRows(denoiser, *denoiser.hold(sequenceOf(denoiser, c, true)), c, c.turns);
  };
  const uint64_t before = ProgramInstrumentation::evaluations();
  check(made(*load(true)), c.name + " beside the Neural Engine");
  require(ProgramInstrumentation::evaluations() - before == kAneEvaluations * c.turns * c.request.steps.size(),
          c.name + ": the Neural Engine takes another share of the ControlNet's blocks");
  const std::vector<float> alone = made(*load(false));
  // Of the second block, which is the net's.
  ProgramInstrumentation::arm({.failingEvaluation = kAneEvaluations + 1});
  require(made(*load(true)) == alone, c.name + ": a run that failed on the Neural Engine shows in the latent");
}

// Requires that its steps come to the finished rows that `check` is to compare with the
// reference's, and to the same again; that those of the same request without
// ControlNets, held beside it, come to what they do alone; and that another program
// gets the same through the pipe, until it drops one of the nets.
inline void checkControls(metal::MetalBackend &backend, model::SsdReaders &readers, const std::string &metallib,
                          const Controlled &c,
                          const std::function<void(const std::vector<float> &rows, const std::string &name)> &check) {
  using diffusion::Latent, diffusion::Step, diffusion::Sequence;
  const std::filesystem::path file = c.directory / "model.safetensors";
  const auto plainFile = std::make_shared<const model::SafetensorsCheckpoint>(file);
  const std::string mark = R"({"attention": "comfy_kitchen_int8"})";
  std::vector<model::SafetensorsCheckpoint::Tensor> marks;
  for (uint32_t block = 0; block < c.blocks; ++block)
    marks.push_back({c.queries.first + std::to_string(block) + c.queries.second + ".comfy_attention.config", "U8",
                     {mark.size()}});
  const auto markedFile = std::make_shared<const model::SafetensorsCheckpoint>(
      "marks", marks, [&mark](size_t, uint64_t offset, std::span<uint8_t> bytes) {
        std::copy_n(mark.begin() + static_cast<ptrdiff_t>(offset), bytes.size(), bytes.begin());
      }, plainFile);

  for (const ControlledAttention &attention : controlledAttentions()) {
    const std::string name = c.name + ", " + attention.name;
    const auto load = [&] {
      return diffusion::Denoiser::load(backend, readers, attention.marked ? markedFile : plainFile, c.adapters,
                                       attention.asked, false);
    };
    const std::unique_ptr<diffusion::Denoiser> denoiser = load();
    const Sequence sequence = sequenceOf(*denoiser, c, true);
    const auto finished = [&](const std::function<std::vector<float>(std::vector<float>, const Step &)> &velocity) {
      const auto latentOf = [&](const Latent &latent, const Step &step) {
        return denoiser->latentOf(velocity(denoiser->rowsOf(latent), step), latent.size);
      };
      return denoiser->rowsOf(sample(c.request, denoiser->outputSize(c.request), denoiser->channels(), latentOf, {},
                                     denoiser->patch()));
    };
    const auto by = [&](diffusion::Denoiser::Held &held, uint32_t turns) {
      return finishedRows(*denoiser, held, c, turns);
    };
    const std::unique_ptr<diffusion::Denoiser> other = load();
    const std::vector<float> alone = finishedRows(*other, *other->hold(sequenceOf(*other, c, false)), c, c.blocks);
    const auto held = denoiser->hold(sequence), plain = denoiser->hold(sequenceOf(*denoiser, c, false));
    const std::vector<float> made = by(*held, c.turns);
    check(made, name);
    require(made != alone, name + ": the ControlNets add nothing");
    for (uint32_t time = 0; time < 2; ++time) {
      require(by(*plain, c.blocks) == alone, name + ": steps without ControlNets are others beside those with them");
      require(by(*held, c.turns) == made, name + ": the same steps come to another latent");
    }

    // Places that no block has, rows of another width, and a block that would add nothing.
    const auto complete = [](const std::string &tensor) {
      return tensor.find("control_noise_refiner") != std::string::npos || !tensor.ends_with(".0.after_proj.weight");
    };
    for (const auto &change :
         {std::function([&](diffusion::Control &net) { net.net = partOf(c.nets.front().file, complete); }),
          std::function([&](diffusion::Control &net) { net.after.back() = c.blocks; }),
          std::function([](diffusion::Control &net) { net.after.insert(net.after.begin(), net.after.front()); }),
          std::function([](diffusion::Control &net) { net.values = net.values.subspan(1); })}) {
      Sequence wrong = sequenceOf(*denoiser, c, true);
      change(wrong.controls.front());
      rejects([&] { static_cast<void>(denoiser->hold(wrong)); }, "a ControlNet",
              name + ": a wrong ControlNet was taken");
    }
    if (attention.marked) continue;  // which the file on the disk is not

    StepsPeer peer(metallib);
    peer.ask(@{@"do" : @"load", @"kind" : @"denoiser", @"model" : @(file.c_str()),
               @"attention_activations" : attention.asked ? @"int8" : NSNull.null, @"ane" : @NO}, "loaded");
    peer.ask(@{@"do" : @"weights", @"set" : @1, @"updates" : givenAdapters(c.adapters, peer), @"replaced" : @[]},
             "weights");
    const ToldSequence told = tell(*denoiser, sequence);
    told.hold[@"name"] = @2;
    told.hold[@"set"] = @1;
    peer.ask(told.hold, "error", told.values);
    require(peer.refusal.find("no ControlNet") != std::string::npos,
            name + ": an unknown net is refused for " + peer.refusal);
    const auto holdControlled = [&] {
      for (size_t net = 0; net < c.nets.size(); ++net)
        peer.ask(@{@"do" : @"control", @"name" : @(ToldSequence::kNets + net), @"model" : @(c.nets[net].file.c_str())},
                 "control");
      peer.ask(told.hold, "held", told.values);
    };
    holdControlled();
    const auto stepOf = [](const Step &step) -> NSDictionary * {
      NSMutableArray *heads = [NSMutableArray array];
      for (const float head : step.heads) [heads addObject:@(head)];
      return @{@"do" : @"step", @"held" : @2, @"sigma" : @(step.sigma), @"sound_sigma" : @(step.audioSigma),
               @"heads" : heads, @"schedule" : @[]};
    };
    require(finished([&](std::vector<float> values, const Step &step) {
              return peer.ask(stepOf(step), "velocity", values);
            }) == made, name + ": the steps for another program make another latent");
    peer.ask(@{@"do" : @"blocks", @"held" : @2, @"sigma" : @1, @"schedule" : @[], @"list" : @"blocks", @"first" : @0,
               @"end" : @1, @"rows" : @[ @1, @1 ], @"type" : @"F32"}, "error");
    require(peer.refusal.find("ControlNets") != std::string::npos,
            name + ": its blocks alone are refused for " + peer.refusal);
    const auto refuses = [&](const std::string &why, const std::string &what) {
      peer.ask(stepOf(c.request.steps.front()), "error", made);
      require(peer.refusal.find(why) != std::string::npos, name + ": " + what + " is refused for " + peer.refusal);
    };
    peer.ask(@{@"do" : @"drop", @"name" : @(ToldSequence::kNets)}, "dropped");
    refuses("no sequence 2", "a sequence whose ControlNet is gone");

    // A file that was written since keeps from their steps those alone that go by it,
    // until it is opened again. One that is not there takes the earlier one along.
    holdControlled();
    const ToldSequence own = tell(*denoiser, sequenceOf(*denoiser, c, false));
    own.hold[@"name"] = @3;
    own.hold[@"set"] = @1;
    peer.ask(own.hold, "held", own.values);
    const std::filesystem::path &written = c.nets.front().file;
    std::filesystem::last_write_time(written, std::filesystem::last_write_time(written) + std::chrono::seconds(1));
    refuses("written", "a sequence whose ControlNet's file is another");
    NSMutableDictionary *plainStep = [stepOf(c.request.steps.front()) mutableCopy];
    plainStep[@"held"] = @3;
    peer.ask(plainStep, "velocity", made);
    holdControlled();
    peer.ask(stepOf(c.request.steps.front()), "velocity", made);
    peer.ask(@{@"do" : @"control", @"name" : @(ToldSequence::kNets), @"model" : @"/nowhere"}, "error");
    refuses("no sequence 2", "a sequence whose ControlNet was to be replaced");
    require(peer.end() == 0, name + ": the command does not end well with its input");
  }
}

} // namespace splash::test

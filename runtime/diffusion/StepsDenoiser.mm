#include "diffusion/StepsModel.hpp"

#include "Bfloat16.hpp"
#include "ParallelFor.hpp"
#include "StderrLine.hpp"
#include "diffusion/Attention.hpp"
#include "diffusion/Checkpoint.hpp"
#include "diffusion/Denoiser.hpp"
#include "diffusion/Json.hpp"
#include "diffusion/SparseAttention.hpp"
#include "diffusion/StoredWeights.hpp"

#include <algorithm>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::diffusion {

using namespace json;

namespace {

Stretch stretch(NSDictionary *object) {
  static NSDictionary<NSString *, NSNumber *> *const kOf = @{
    @"text" : @(static_cast<int>(Stretch::Of::Text)),
    @"given" : @(static_cast<int>(Stretch::Of::Given)),
    @"output" : @(static_cast<int>(Stretch::Of::Output)),
    @"pad" : @(static_cast<int>(Stretch::Of::Filler))
  };
  NSNumber *const of = kOf[text(string(object, @"of"))];
  if (!of) refuse(@"of", "text, given, output or pad");
  Stretch stretch{.of = static_cast<Stretch::Of>(of.intValue),
                  .rows = static_cast<uint32_t>(whole(object[@"rows"], @"rows", kMostRows))};
  if (!stretch.rows) refuse(@"rows", "1 or more");
  if (object[@"kind"]) stretch.kind = static_cast<Stretch::Kind>(whole(object[@"kind"], @"kind", 2));
  if (object[@"most"]) stretch.most = level(object, @"most");
  if (stretch.of == Stretch::Of::Filler) stretch.filler = string(object, @"name");
  return stretch;
}

// Runs body(first, values) for parts of `count` values, on every core.
template <class Body> void inParts(size_t count, const Body &body) {
  constexpr size_t kPart = 1 << 18;
  parallelFor((count + kPart - 1) / kPart,
              [&](size_t part, unsigned) { body(part * kPart, std::min(kPart, count - part * kPart)); });
}

std::vector<float> weightsOf(NSDictionary *object, NSString *name) {
  std::vector<float> weights;
  for (id each in array(object, name)) weights.push_back(number(each, name).floatValue);
  return weights;
}

// What a load asks a denoiser to compute in.
AskedArithmetic asked(NSDictionary *object) {
  const auto packed = object[@"packed_weights"] ? arithmetic(object, @"packed_weights") : std::nullopt;
  return {arithmetic(object, @"attention_activations"), packed.value_or(Arithmetic::Bf16)};
}

// A denoiser, whose steps run over sequences that it holds.
class LoadedDenoiser final : public LoadedModel {
public:
  LoadedDenoiser(const Machine &machine, NSDictionary *object)
      : machine_(machine), arithmetic_(asked(object)), ane_(flag(object, @"ane")),
        sparse_(object[@"sparse_attention"] && flag(object, @"sparse_attention")) {}
  ~LoadedDenoiser() override {
    for (const auto &[number, set] : sets_) set.denoiser->keepShares();
  }

  bool packed(const model::SafetensorsCheckpoint &checkpoint) const override {
    return machine_.backend.capabilities().hasMatrixUnits() && arithmetic_.packed == Arithmetic::Bf16 &&
           holdsPacked(checkpoint);
  }

  void weights(uint64_t number, const ChangedModel &model) override {
    if (held_.contains(number) || controls_.contains(number))
      refuse(@"set", "another number than a sequence or a ControlNet has");
    Set set{.denoiser = Denoiser::load(machine_.backend, machine_.readers, model.checkpoint, model.adapters,
                                       arithmetic_, ane_),
            .ownWeights = model.changed};
    if (const Set *const file = set.ownWeights ? nullptr : ofFile(sets_)) set.denoiser->shareBlocks(*file->denoiser);
    drop(number);  // with the sequences that were held for it
    sets_.insert_or_assign(number, std::move(set));
  }

  bool answer(const std::string &asked, NSDictionary *object, Bytes &bytes) override {
    if (asked == "control") control(object);
    else if (asked == "hold") hold(object, bytes);
    else if (asked == "step") step(object, bytes);
    else if (asked == "blocks") blocks(object, bytes);
    else return false;
    return true;
  }

  bool drop(uint64_t number) override {
    if (const auto net = controls_.find(number); net != controls_.end()) {
      std::erase_if(held_, [&](const auto &each) { return std::ranges::count(each.second.controls, number) > 0; });
      for (const auto &[name, set] : sets_) set.denoiser->forget(*net->second);
      return controls_.erase(number);
    }
    if (!sets_.contains(number)) return held_.erase(number);
    std::erase_if(held_, [&](const auto &each) { return each.second.set == number; });
    return sets_.erase(number);
  }

  uint64_t giveBack(uint64_t bytes) override {
    uint64_t freed = 0;
    for (const auto &[number, set] : sets_)
      if (freed < bytes) freed += set.denoiser->giveBack(bytes - freed);
    return freed;
  }

private:
  struct Set final {
    std::unique_ptr<Denoiser> denoiser;
    bool ownWeights = false;        // some of the blocks', so that it shares none
    std::vector<float> schedule{};  // whose levels it has
  };
  struct Sequenced final {
    uint64_t set;
    uint32_t outputs;  // rows
    std::vector<uint64_t> controls;
    std::unique_ptr<Denoiser::Held> held;
  };

  // A ControlNet that is still the file which was opened.
  const std::shared_ptr<const model::SafetensorsCheckpoint> &unchanged(uint64_t name) {
    const auto &net = found(controls_, name, "ControlNet");
    net->checkUnchanged();
    return net;
  }

  // The file of a ControlNet, which sequences may go by from then on.
  void control(NSDictionary *object) {
    const uint64_t name = numbered(object, @"name");
    if (sets_.contains(name) || held_.contains(name)) refuse(@"name", "another number than a set or a sequence has");
    drop(name);
    controls_.emplace(name, openCheckpoint(machine_.backend, path(object, @"model")));
    writeEvent(event(@"control"));
  }

  void hold(NSDictionary *object, Bytes &bytes) {
    const uint64_t name = numbered(object, @"name"), set = numbered(object, @"set");
    if (sets_.contains(name) || controls_.contains(name))
      refuse(@"name", "another number than a set of weights or a ControlNet has");
    held_.erase(name);
    Denoiser &denoiser = *found(sets_, set, "set of weights").denoiser;
    Sequence sequence;
    for (id each in array(object, @"stretches")) sequence.stretches.push_back(stretch(entry(each, @"stretches")));
    if (sequence.stretches.empty()) refuse(@"stretches", "one or more");
    std::span<float> text;
    uint64_t width = 0;
    if (NSArray *states = array(object, @"text"); states.count) {
      const auto [rows, values] = shapeOf(states, @"text");
      if (rows != sequence.rows(Stretch::Of::Text)) refuse(@"text", "a row for each of its stretches'");
      text = bytes.take(rows * values);
      width = values;
    }
    NSArray *given = array(object, @"given");
    NSUInteger next = 0;
    for (Stretch &each : sequence.stretches) {
      if (each.of == Stretch::Of::Text) {
        const std::span<float> states = text.first(each.rows * width);
        denoiser.reorder(each.of, states, each.rows, false);
        each.values = states;
        text = text.subspan(states.size());
      } else if (each.of == Stretch::Of::Given) {
        if (next == given.count) refuse(@"given", "values for each stretch that is");
        const auto [rows, values] = shapeOf(given[next++], @"given");
        if (rows != each.rows) refuse(@"given", "as many rows as its stretches");
        const std::span<float> latents = bytes.take(rows * values);
        denoiser.reorder(each.of, latents, each.rows, false);
        each.values = latents;
      }
    }
    if (next != given.count) refuse(@"given", "values of a stretch each");
    std::vector<uint64_t> controls;
    if (object[@"controls"])
      for (id each in array(object, @"controls")) {
        NSDictionary *said = entry(each, @"controls");
        const auto [rows, values] = shapeOf(said[@"rows"], @"rows");
        controls.push_back(numbered(said, @"control"));
        sequence.controls.push_back({.net = unchanged(controls.back()),
                                     .strength = number(said[@"strength"], @"strength").floatValue,
                                     .after = wholes(said, @"after", kMostValues),
                                     .values = bytes.take(rows * values)});
      }
    uint64_t rows = 0;
    for (const Stretch &each : sequence.stretches) rows += each.rows;
    sequence.positions = positionsOf(bytes, rows);
    bytes.end();
    if (sparse_ && object[@"video"]) sequence.video = videoOf(object, sequence);
    held_.insert_or_assign(
        name, Sequenced{set, sequence.rows(Stretch::Of::Output), std::move(controls), denoiser.hold(sequence)});
    writeEvent(event(@"held"));
  }

  // The video that ends a sequence, {"video":[frames,rows,columns]}, if its rows may
  // attend sparsely.
  static std::optional<VideoRows> videoOf(NSDictionary *object, const Sequence &sequence) {
    const std::vector<uint32_t> size = wholes(object, @"video", kMostRows);
    if (size.size() != 3) refuse(@"video", "frames, rows and columns");
    const auto rows = static_cast<uint32_t>(sequence.positions.size());
    VideoRows video{0, size[0], size[1], size[2]};
    if (sequence.stretches.back().of != Stretch::Of::Output || sequence.stretches.back().rows != video.count())
      refuse(@"video", "the output's, whose rows are the last");
    video.first = rows - video.count();
    if (SparseAttention::takes(rows, video, SparseAttention::kDensity)) return video;
    logLine(SparseAttention::kDense);
    return std::nullopt;
  }

  // A step's levels and heads, with a level for each of the output's rows if it
  // says so, and what its schedule says of those to come.
  Step stepOf(NSDictionary *object, Set &set, const Sequenced &sequenced, Bytes &bytes) {
    Step step{.sigma = level(object, @"sigma")};
    if (NSNumber *sound = object[@"sound_sigma"]; sound && ![sound isEqual:[NSNull null]])
      step.audioSigma = level(object, @"sound_sigma");
    if (object[@"heads"]) step.heads = weightsOf(object, @"heads");
    if (object[@"sound_heads"]) step.audioHeads = weightsOf(object, @"sound_heads");
    if (object[@"levels"]) {
      if (whole(object[@"levels"], @"levels", kMostRows) != sequenced.outputs)
        refuse(@"levels", "as many as the output has rows");
      // They follow the output's values.
      const std::span<const float> all(reinterpret_cast<const float *>(bytes.all().data()),
                                       bytes.all().size() / sizeof(float));
      if (all.size() < sequenced.outputs) refuse(@"levels", "among the values that follow");
      const std::span<const float> levels = all.last(sequenced.outputs);
      if (!std::ranges::all_of(levels, [](float each) { return each >= 0.0f && each <= 1.0f; }))
        refuse(@"levels", "from 0 to 1");
      step.levels.assign(levels.begin(), levels.end());
    }
    std::vector<float> schedule;
    for (id each in array(object, @"schedule")) schedule.push_back(number(each, @"schedule").floatValue);
    if (!schedule.empty()) schedule.pop_back();  // what the last step comes to
    if (schedule != set.schedule) set.denoiser->expect(set.schedule = schedule);
    // A level between two of the schedule's belongs to the step from the first of them.
    const auto from = std::ranges::count_if(schedule, [&](float each) { return each >= step.sigma; });
    if (sparse_ && from) step.density = SparseAttention::densityAt(static_cast<size_t>(from) - 1, schedule.size());
    return step;
  }
  // Tells how far a run of blocks [first, end) is, and looks whether it was given up.
  auto telling(uint32_t first, uint32_t end) {
    return [this, first, end](uint32_t place, double) {
      tellProgress(machine_.input, place + 1 - first, end - first);
    };
  }

  void step(NSDictionary *object, Bytes &bytes) {
    const Sequenced &sequenced = found(held_, numbered(object, @"held"), "sequence");
    Set &set = found(sets_, sequenced.set, "set of weights");
    Denoiser &denoiser = *set.denoiser;
    for (const uint64_t net : sequenced.controls) unchanged(net);
    const Step step = stepOf(object, set, sequenced, bytes);
    const std::span<float> values = bytes.take(bytes.all().size() / sizeof(float) - step.levels.size());
    denoiser.reorder(Stretch::Of::Output, values, sequenced.outputs, false);
    std::vector<float> velocity = sequenced.held->velocity(values, step, telling(0, sequenced.held->turns()), true);
    denoiser.reorder(Stretch::Of::Output, velocity, sequenced.outputs, true);
    writeEvent(event(@"velocity"), velocity);
    if (!set.schedule.empty() && step.sigma <= set.schedule.back()) denoiser.keepShares();
  }

  // Blocks alone, over rows that are in the memory that both have, and stay there.
  void blocks(NSDictionary *object, Bytes &bytes) {
    const Sequenced &sequenced = found(held_, numbered(object, @"held"), "sequence");
    Set &set = found(sets_, sequenced.set, "set of weights");
    const Step step = stepOf(object, set, sequenced, bytes);
    if (!sequenced.controls.empty()) refuse(@"held", "a sequence without ControlNets, whose blocks run in whole steps");
    const std::string list = string(object, @"list");
    const auto [rows, width] = shapeOf(object[@"rows"], @"rows");
    const uint64_t values = rows * width;
    const bool narrow = [object[@"type"] isEqual:@"BF16"];
    if (!narrow && ![object[@"type"] isEqual:@"F32"]) refuse(@"type", "BF16 or F32");
    const std::optional<SharedMemory> &shared = machine_.shared;
    if (!shared || shared->bytes().size() < values * (narrow ? 2 : 4)) refuse(@"rows", "in memory that both share");
    auto *const bf16 = reinterpret_cast<uint16_t *>(shared->bytes().data());
    auto *const fp32 = reinterpret_cast<float *>(shared->bytes().data());
    const auto within = [&](size_t at, size_t count) {
      if (at + count > values) refuse(@"rows", "of as many values as the model's have");
    };
    const Denoiser::Held::Residual residual{
        .rows = static_cast<uint32_t>(rows),
        .read =
            [&](size_t at, std::span<float> to) {
              within(at, to.size());
              inParts(to.size(), [&](size_t first, size_t count) {
                for (size_t i = first; i < first + count; ++i) to[i] = narrow ? widenBfloat16(bf16[at + i]) : fp32[at + i];
              });
            },
        .write =
            [&](size_t at, std::span<const float> from) {
              within(at, from.size());
              inParts(from.size(), [&](size_t first, size_t count) {
                for (size_t i = first; i < first + count; ++i)
                  if (narrow) bf16[at + i] = roundBfloat16(from[i]);
                  else fp32[at + i] = from[i];
              });
            }};
    const BlockStack::Part part{static_cast<uint32_t>(whole(object[@"first"], @"first", UINT32_MAX)),
                                static_cast<uint32_t>(whole(object[@"end"], @"end", UINT32_MAX))};
    // A step's blocks count from the first of all lists.
    std::optional<uint32_t> first;
    sequenced.held->blocks(list, part, residual, step, [&](uint32_t index, double seconds) {
      if (!first) first = index;
      telling(*first, *first + part.end - part.first)(index, seconds);
    });
    writeEvent(event(@"blocks"));
  }

  Machine machine_;
  AskedArithmetic arithmetic_;
  bool ane_, sparse_;
  std::map<uint64_t, std::shared_ptr<const model::SafetensorsCheckpoint>> controls_;
  std::map<uint64_t, Set> sets_;
  std::map<uint64_t, Sequenced> held_;  // each gone before its set
};

} // namespace

std::unique_ptr<LoadedModel> loadDenoiser(const Machine &machine, NSDictionary *object) {
  return std::make_unique<LoadedDenoiser>(machine, object);
}

} // namespace splash::diffusion

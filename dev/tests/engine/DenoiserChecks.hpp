#pragma once

#include "AwakeClock.hpp"
#include "DiffusionReference.hpp"
#include "TestCheckpoint.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "diffusion/Attention.hpp"
#include "diffusion/Denoiser.hpp"
#include "diffusion/Noise.hpp"
#include "diffusion/Sampling.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::test {

// What blocks attend in by the marks of a checkpoint and by what a request asks
// for: a denoiser of three blocks.
struct Attending final {
  std::string name;
  std::array<std::string, 3> marks;  // a block's, of its file; empty: none
  std::optional<diffusion::Arithmetic> asked;
  size_t int8;  // so many of its blocks attend in int8, where the GPU does
};
inline std::vector<Attending> attendings() {
  using enum diffusion::Arithmetic;
  const std::string one = R"({"attention": "comfy_kitchen_int8"})",
                    several = R"([{"attention": "comfy_kitchen_sol"}, {"attention": "comfy_kitchen_int8"}])",
                    other = R"({"attention": "comfy_kitchen_spark"})";
  return {{"no block marked", {}, {}, 0},
          {"some blocks marked", {"", one, several}, {}, 2},
          {"all blocks marked", {one, one, one}, {}, 3},
          {"marks of other methods", {other, "[]", "?"}, {}, 0},
          {"int8 of none marked", {}, Int8, 3},
          {"int8 of some marked", {"", one, one}, Int8, 2},
          {"bf16 of all marked", {one, one, one}, Bf16, 0}};
}

// Loads by `load` what a checkpoint in `directory` holds beside each case's marks,
// of the blocks named `prefix`0. and so on, whose attention is `attention`, and hands
// it to `check` with the case's name: only that it attends as the case says, for one
// that a request asks for or that attends as one before it.
inline void eachAttending(const metal::MetalBackend &backend, const std::filesystem::path &directory,
                          const std::string &prefix, const std::string &attention,
                          const std::function<std::unique_ptr<diffusion::Denoiser>(const Attending &)> &load,
                          const std::function<void(diffusion::Denoiser &, const std::string &name)> &check) {
  std::set<size_t> checked;
  for (const Attending &each : attendings()) {
    std::vector<SyntheticTensor> tensors;
    for (size_t block = 0; block < each.marks.size(); ++block)
      if (const std::string &mark = each.marks[block]; !mark.empty())
        tensors.push_back({prefix + std::to_string(block) + "." + attention + ".comfy_attention.config", "U8",
                           {mark.size()}, {mark.begin(), mark.end()}});
    const std::filesystem::path marks = directory / "marks.safetensors";
    std::filesystem::remove(marks);
    if (!tensors.empty()) writeSyntheticShard(marks, tensors);
    const std::unique_ptr<diffusion::Denoiser> denoiser = load(each);
    const size_t int8 = backend.capabilities().hasMatrixUnits() ? each.int8 : 0;
    const diffusion::Denoiser::Precision precision = denoiser->precision();
    require(precision.blocks == each.marks.size() && precision.int8Attentions == int8,
            each.name + ": " + std::to_string(precision.int8Attentions) + " blocks attend in int8");
    if (checked.insert(int8).second) check(*denoiser, each.name);
  }
}

// What a finished latent's rows may be off by where the blocks' weights are int8
// (diffusion_block_test.mm), and where they are bf16, whatever the blocks attend in.
constexpr double kInt8Weights = 0.03, kBf16Weights = 0.012;
// Requires a latent's rows of `width` values to be off by no more than `allowed`.
inline void requireCloseRows(const std::vector<float> &rows, const std::vector<float> &expected, size_t width,
                             const std::string &name, double allowed = kInt8Weights) {
  require(rows.size() == expected.size(), name + " has another size");
  const auto [row, error] = worstRow({rows.begin(), rows.end()}, {expected.begin(), expected.end()}, width);
  std::printf("diffusion denoiser, %s: rows off by %.4f at most (row %zu, allowed %.3f)\n", name.c_str(), error, row,
              allowed);
  require(error <= allowed, name + " differs from the reference's");
}

// What the Neural Engine takes of each block, and its evaluations for that: of
// the heads, of the attention's output and of the feed-forward half.
constexpr diffusion::AneShare kAneShare{1, 1, true};
constexpr uint32_t kAneEvaluations = 3;

// The finished latent of a request, by a denoiser of so many blocks of which
// this requires what any does: its progress goes by blocks and may give up a
// run, whose next one makes the same latent, and each step tells of the latent
// that a request which ends with it makes. What the request is counted to take
// is `counted` or more of what it has allocated as its first block is to run,
// which has a few small tables too, and no more than that. The Neural Engine takes
// kAneShare of the last `ane` blocks of each step.
inline diffusion::Latent checkedLatent(const metal::MetalBackend &backend, diffusion::Denoiser &denoiser,
                                       const diffusion::Request &request, const metal::MetalBuffer &text,
                                       std::span<const diffusion::Given> given, uint32_t blocks, double counted,
                                       uint32_t ane, const std::string &name) {
  using diffusion::Latent, diffusion::Stage;
  const auto total = static_cast<uint32_t>(request.steps.size()) * blocks;
  const auto allocated = [&] { return static_cast<double>(backend.memoryStats().allocatedBytes); };
  const double working = static_cast<double>(denoiser.workingBytes(request));
  // Gives the run up once `most` blocks have run, if it has as many.
  const auto denoise = [&](uint32_t most) {
    const double loaded = allocated();
    uint32_t next = 0;
    Latent latent = denoiser.denoise(request, text, given, [&](Stage stage, uint32_t done, uint32_t all) {
      // The same again while the Neural Engine's program is compiled.
      require(stage == Stage::Denoise && (done == next || done + 1 == next) && all == total,
              name + ": progress skipped a block");
      if (!next && most > total) {  // of the first run, as the Neural Engine's memory stays
        const double share = working / (allocated() - loaded);
        require(share >= counted && share <= 1.0, name + ": counted " + std::to_string(share) + " of what it takes");
      }
      next = done + 1;
      require(done < most, "given up");
    }, {});
    require(next == total + 1, name + ": progress ended before its total");
    return latent;
  };
  const uint64_t evaluated = ane::ProgramInstrumentation::evaluations();
  const Latent latent = denoise(total + 1);
  require(ane::ProgramInstrumentation::evaluations() - evaluated == kAneEvaluations * ane * request.steps.size(),
          name + ": the Neural Engine takes another share");

  rejects([&] { denoise(blocks + 1); }, "given up", name + ": progress did not give up the run");
  std::vector<std::vector<float>> told;
  const auto silent = [](Stage, uint32_t, uint32_t) {};
  const Latent again = denoiser.denoise(request, text, given, silent,
                                        [&](std::vector<float> video) { told.push_back(std::move(video)); });
  require(again.video == latent.video && again.audio == latent.audio,
          name + ": the run after one that was given up made another latent");
  require(told.size() == request.steps.size() && told.back() == latent.video,
          name + ": the last step told of another latent than the finished one");
  diffusion::Request shorter = request;
  shorter.steps.pop_back();
  shorter.steps.back().next = shorter.steps.back().audioNext = 0.0f;
  require(told[told.size() - 2] == denoiser.denoise(shorter, text, given, silent, {}).video,
          name + ": a step told of another latent than one that ends with it makes");
  return latent;
}

// The share that the Mac keeps in `directory`, of heads, of updates and whether with
// the attention's output; empty if it keeps none. The next generation takes it as it
// is: blocks as small as a test's take a fifth of a millisecond, and by a tenth more or
// less each time, so that the GPU alone may seem faster than when they found it, for
// which they would find it anew. Beside a block that took no time it is not.
inline std::string heldShare(const std::filesystem::path &directory) {
  for (const auto &file : std::filesystem::directory_iterator(directory)) {
    if (!file.path().filename().string().starts_with("remembered-")) continue;
    std::string counts;
    std::getline(std::ifstream(file.path()), counts);
    counts.resize(counts.rfind(' '));
    std::ofstream(file.path()) << counts << " 1e-9";
    return counts;
  }
  return {};
}

// Requires what a denoiser that `load` makes does beside the Neural Engine where
// that fails, and where nobody gives its share.
inline void checkNeuralEngine(
    const std::function<std::unique_ptr<diffusion::Denoiser>(bool ane, const std::optional<diffusion::AneShare> &share)>
        &load,
    const diffusion::Request &request, const metal::MetalBuffer &text, std::span<const diffusion::Given> given,
    const std::string &name) {
  using ane::ProgramInstrumentation;
  const auto evaluations = [](const std::function<void()> &run) {
    const uint64_t before = ProgramInstrumentation::evaluations();
    run();
    return ProgramInstrumentation::evaluations() - before;
  };
  const auto denoise = [&](diffusion::Denoiser &denoiser, const diffusion::Request &asked) {
    diffusion::Latent latent = denoiser.denoise(asked, text, given, [](diffusion::Stage, uint32_t, uint32_t) {}, {});
    return std::pair(std::move(latent.video), std::move(latent.audio));
  };
  const std::unique_ptr<diffusion::Denoiser> gpu = load(false, {});

  // A step of which a run fails, or has a sum that is not finite, runs again on
  // the GPU alone, from the rows it started from, and so do those after it. The
  // run is of the second block, by when the first has changed the rows.
  constexpr uint64_t kFailing = kAneEvaluations + 1;
  const auto alone = denoise(*gpu, request);
  for (const ProgramInstrumentation::Faults &fault :
       {ProgramInstrumentation::Faults{.failingEvaluation = kFailing},
        ProgramInstrumentation::Faults{.poisonedEvaluation = kFailing}}) {
    ProgramInstrumentation::arm(fault);
    const std::unique_ptr<diffusion::Denoiser> failing = load(true, kAneShare);
    require(denoise(*failing, request) == alone,
            name + ": a run that failed on the Neural Engine shows in the latent");
    require(!evaluations([&] { static_cast<void>(denoise(*failing, request)); }),
            name + ": the Neural Engine goes on after a run that failed");
  }

  // A Neural Engine this slow is best left out, which the blocks of enough steps
  // find in one generation. Those after it take that as the Mac keeps it, unless
  // the GPU alone takes a tenth less than was kept, and where the Mac keeps nothing
  // they look again.
  diffusion::Request longer = request;
  longer.steps.assign(8, request.steps.front());
  const TemporaryDirectory kept("diffusion-share"), empty("diffusion-share");
  ProgramInstrumentation::keepIn(kept.path());
  ProgramInstrumentation::arm({.lag = std::chrono::milliseconds(100)});
  const std::unique_ptr<diffusion::Denoiser> searching = load(true, {});
  std::pair<std::vector<float>, std::vector<float>> made;
  const auto searches = [&] { return evaluations([&] { made = denoise(*searching, longer); }) > 0; };
  // The first may come to its end while macOS compiles the program.
  const auto deadline = AwakeClock::now() + std::chrono::seconds(120);
  std::string share;
  while (!searches() || (share = heldShare(kept.path())).empty())
    require(AwakeClock::now() < deadline, name + ": the Mac keeps no share that the blocks found");
  require(share == "0 0 0", name + ": the share that the Mac keeps is not the fastest: " + share);
  require(!searches(), name + ": the blocks do not take the share that the Mac keeps");
  require(made == denoise(*gpu, longer), name + ": the share that the Mac keeps is another");
  // A denoiser made anew asks for one program, that of its blocks' size, and all blocks
  // have their share of it from the first on but the one that shows how long the GPU
  // alone takes. So a seed gives the same from one to the next.
  for (const auto &file : std::filesystem::directory_iterator(kept.path()))
    if (file.path().filename().string().starts_with("remembered-")) std::ofstream(file.path()) << "1 1 1 1e-9";
  const auto anew = [&] {
    std::pair<std::vector<float>, std::vector<float>> latent;
    const uint64_t programs = ProgramInstrumentation::programs();
    const uint64_t count = evaluations([&] { latent = denoise(*load(true, {}), longer); });
    require(ProgramInstrumentation::programs() - programs == 1, name + ": a generation asks for more programs than one");
    return std::pair(std::move(latent), count);
  };
  const auto one = anew(), other = anew();
  require(one.second > kAneEvaluations && one.second % kAneEvaluations == 0,
          name + ": the Neural Engine does not take the share that the Mac keeps");
  require(one == other, name + ": a seed gives another latent the second time");
  ProgramInstrumentation::keepIn(empty.path());
  require(searches(), name + ": a share is taken that the Mac does not keep");
  ProgramInstrumentation::keepIn({});
}

// Requires that a step that was given up in the middle leaves nothing to the Neural
// Engine for those after it: neither for one of a sequence so small that it takes no
// share of it, which would wait for what was begun and give the Neural Engine up, nor
// for one more of the same. `load` makes the denoiser, whose blocks take two runs of a
// sequence of 257 rows or more; `large` is one, and `small` is not.
inline void checkGivenUp(const std::function<std::unique_ptr<diffusion::Denoiser>(const diffusion::AneShare &)> &load,
                         const diffusion::Request &large, const diffusion::Request &small,
                         const metal::MetalBuffer &text, const std::string &name) {
  using ane::ProgramInstrumentation;
  const std::unique_ptr<diffusion::Denoiser> denoiser = load({2, 2, true});
  const auto rowsOf = [&](const diffusion::Request &request) {
    diffusion::Noise noise(request.seed);
    return denoiser->rowsOf(
        diffusion::drawLatent(noise, denoiser->outputSize(request), denoiser->channels(), denoiser->patch()));
  };
  const std::vector<float> many = rowsOf(large), few = rowsOf(small);
  const auto first = denoiser->hold(denoiser->sequenceOf(large, text, {})),
             second = denoiser->hold(denoiser->sequenceOf(small, text, {}));
  const auto whole = [&] { return first->velocity(many, large.steps[0], {}, true); };
  static_cast<void>(whole());  // which computes the prompt
  const std::vector<float> expected = whole();
  const uint64_t before = ProgramInstrumentation::evaluations();
  require(whole() == expected, name + ": a step repeated comes to another velocity");
  const uint64_t evaluations = ProgramInstrumentation::evaluations() - before;
  require(evaluations > 0, name + ": the Neural Engine takes no share");
  rejects([&] { static_cast<void>(first->velocity(many, large.steps[0], [](uint32_t, double) { throw std::runtime_error("given up"); }, true)); },
          "given up", name + ": a step went on that was given up");
  static_cast<void>(second->velocity(few, small.steps[0], {}, true));
  const uint64_t after = ProgramInstrumentation::evaluations();
  require(whole() == expected && ProgramInstrumentation::evaluations() - after == evaluations,
          name + ": the steps after one that was given up go on without the Neural Engine, or to another velocity");
}

// Requires that the share which blocks that attend in int8 have found is not
// taken by those of bf16, which take longer and find their own. `load` makes the
// denoiser of a request, whose blocks attend in what it is given and find what
// the Neural Engine takes.
inline void checkSharesApart(const metal::MetalBackend &backend,
                             const std::function<std::unique_ptr<diffusion::Denoiser>(diffusion::Arithmetic)> &load,
                             const diffusion::Request &request, const metal::MetalBuffer &text,
                             std::span<const diffusion::Given> given, const std::string &name) {
  using ane::ProgramInstrumentation, diffusion::Arithmetic;
  if (!backend.capabilities().hasMatrixUnits()) return;
  const TemporaryDirectory kept("diffusion-shares");
  ProgramInstrumentation::keepIn(kept.path());
  // Of enough blocks to find a share in one generation.
  diffusion::Request longer = request;
  longer.steps.assign(8, request.steps.front());
  const auto deadline = AwakeClock::now() + std::chrono::seconds(60);
  // Whether blocks of a generation try the Neural Engine. The first may end while
  // macOS still compiles the program.
  const auto tries = [&](diffusion::Denoiser &denoiser) {
    const uint64_t before = ProgramInstrumentation::evaluations();
    static_cast<void>(denoiser.denoise(longer, text, given, [](diffusion::Stage, uint32_t, uint32_t) {}, {}));
    return ProgramInstrumentation::evaluations() > before;
  };
  // So slow a Neural Engine is best left out, which the Mac keeps: nothing tries it
  // from then on.
  const ProgramInstrumentation::Faults slow{.lag = std::chrono::milliseconds(100)};
  ProgramInstrumentation::arm(slow);
  const std::unique_ptr<diffusion::Denoiser> int8 = load(Arithmetic::Int8);
  while (!tries(*int8) || heldShare(kept.path()).empty())
    require(AwakeClock::now() < deadline, name + ": the Mac keeps no share for blocks that attend in int8");
  require(!tries(*int8), name + ": blocks that attend in int8 do not take the share that the Mac keeps");
  ProgramInstrumentation::arm(slow);
  const std::unique_ptr<diffusion::Denoiser> bf16 = load(Arithmetic::Bf16);
  while (!tries(*bf16))
    require(AwakeClock::now() < deadline, name + ": blocks that attend in bf16 take the share of those in int8");
  ProgramInstrumentation::keepIn({});
}

} // namespace splash::test

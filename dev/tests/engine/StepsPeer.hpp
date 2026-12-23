#pragma once

#include "TestChecks.hpp"
#include "diffusion/Denoiser.hpp"
#include "diffusion/Steps.hpp"
#include "diffusion/StoredWeights.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#import <Foundation/Foundation.h>

#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

extern char **environ;

namespace splash::test {

// The program at the other end of `splash steps` (diffusion/Steps.hpp), which a
// test runs as another process of itself: METALLIB steps.
class StepsPeer final {
public:
  explicit StepsPeer(const std::string &metallib) {
    int input[2], output[2];
    require(::pipe(input) == 0 && ::pipe(output) == 0, "no pipes");
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, input[0], STDIN_FILENO);
    posix_spawn_file_actions_adddup2(&actions, output[1], STDOUT_FILENO);
    for (const int end : {input[0], input[1], output[0], output[1]}) posix_spawn_file_actions_addclose(&actions, end);
    std::string self(4096, '\0');
    auto size = static_cast<uint32_t>(self.size());
    require(_NSGetExecutablePath(self.data(), &size) == 0, "the test does not know its own path");
    std::string library = metallib, command = "steps";
    char *const arguments[] = {self.data(), library.data(), command.data(), nullptr};
    require(::posix_spawn(&child_, self.c_str(), &actions, nullptr, arguments, environ) == 0, "no other process");
    posix_spawn_file_actions_destroy(&actions);
    ::close(input[0]);
    ::close(output[1]);
    to_ = ::fdopen(input[1], "w");
    from_ = ::fdopen(output[0], "r");
    require([next()[@"protocol"] intValue] == diffusion::kStepsProtocol, "the command speaks another protocol");
  }
  ~StepsPeer() {
    if (to_) end();
  }
  StepsPeer(const StepsPeer &) = delete;
  StepsPeer &operator=(const StepsPeer &) = delete;

  // Ends the input, and gives the command's status.
  int end() {
    ::fclose(std::exchange(to_, nullptr));
    ::fclose(from_);
    int status = 0;
    ::waitpid(child_, &status, 0);
    return status;
  }

  // Gives the tensors that the command wants, by the number of what has them.
  using Give = std::function<std::vector<uint8_t>(const std::string &tensor)>;
  std::map<int, Give> sources;
  // Why the last request that got an error did.
  std::string refusal;
  // The event that answered the last request.
  NSDictionary *answered = nil;
  // Gives the request up as the first event of this name comes.
  std::string givesUpAt;

  // Asks, and requires that the last event is the one named `answer`, whose values
  // it returns.
  std::vector<float> ask(NSDictionary *message, const std::string &answer, std::span<const float> values = {}) {
    write(message, {reinterpret_cast<const uint8_t *>(values.data()), values.size_bytes()});
    bool stopped = false;
    for (;;) {
      NSDictionary *event = next();
      const std::string name = [event[@"event"] UTF8String];
      if (name == givesUpAt && !std::exchange(stopped, true)) {
        write(@{@"do" : @"cancel"});
        continue;
      }
      if (name == "progress") continue;
      if (name == "want") {
        // It was on its way as the peer gave up, whose cancel answers it.
        if (stopped) continue;
        std::vector<uint8_t> bytes;
        for (NSString *tensor in event[@"names"]) {
          const std::vector<uint8_t> more = sources.at([event[@"id"] intValue])(tensor.UTF8String);
          bytes.insert(bytes.end(), more.begin(), more.end());
        }
        write(@{@"do" : @"take"}, bytes);
        continue;
      }
      require(name == answer, "the command answers " + name + " and not " + answer + ": " +
                                  std::string([[event description] UTF8String]));
      answered = event;
      if (name == "error") refusal = [event[@"message"] UTF8String];
      std::vector<float> result([event[@"bytes"] unsignedLongLongValue] / sizeof(float));
      require(std::fread(result.data(), sizeof(float), result.size(), from_) == result.size(), "values are missing");
      return result;
    }
  }

private:
  void write(NSDictionary *message, std::span<const uint8_t> bytes = {}) {
    NSMutableDictionary *counted = [message mutableCopy];
    if (!bytes.empty()) counted[@"bytes"] = @(bytes.size());
    NSData *line = [NSJSONSerialization dataWithJSONObject:counted options:0 error:nil];
    std::fwrite(line.bytes, 1, line.length, to_);
    std::fputc('\n', to_);
    std::fwrite(bytes.data(), 1, bytes.size(), to_);
    std::fflush(to_);
  }
  NSDictionary *next() {
    size_t length = 0;
    const char *line = ::fgetln(from_, &length);
    require(line != nullptr, "the command ended");
    return [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:line length:length] options:0 error:nil];
  }

  pid_t child_ = 0;
  std::FILE *to_ = nullptr, *from_ = nullptr;
};

// What a program that has a file's tensors named by `names` says of them, and gives.
inline NSDictionary *givenTensors(const std::shared_ptr<const model::SafetensorsCheckpoint> &file,
                                  const std::vector<std::string> &names, int number, StepsPeer &peer) {
  NSMutableDictionary *tensors = [NSMutableDictionary dictionary];
  for (const std::string &name : names) {
    const model::SourceTensor &tensor = file->require(name);
    NSMutableArray *shape = [NSMutableArray array];
    for (const uint64_t side : tensor.shape) [shape addObject:@(side)];
    tensors[@(name.c_str())] = @[ @(tensor.dtype.c_str()), shape ];
  }
  peer.sources[number] = [file](const std::string &name) {
    const model::SourceTensor &tensor = file->require(name);
    std::vector<uint8_t> bytes(tensor.bytes);
    tensor.read(0, bytes);
    return bytes;
  };
  return @{@"id" : @(number), @"tensors" : tensors};
}

// The same of LoRAs' files, whose numbers go from 10 on.
inline NSArray *givenAdapters(std::span<const diffusion::AdapterFile> adapters, StepsPeer &peer) {
  NSMutableArray *updates = [NSMutableArray array];
  for (const diffusion::AdapterFile &each : adapters) {
    const auto adapter = std::make_shared<const model::SafetensorsCheckpoint>(each.path);
    const int number = 10 + static_cast<int>(updates.count);
    NSMutableDictionary *update = [givenTensors(adapter, adapter->names(""), number, peer) mutableCopy];
    update[@"strength"] = @(each.strength);
    [updates addObject:update];
  }
  return updates;
}

// Requires that the command says of a file with packed weights when it could multiply
// them faster, `faster` on this GPU, and that a request chooses how it does.
inline void checkPackedWeights(const std::string &metallib, const std::filesystem::path &file, bool faster,
                               const std::string &name) {
  StepsPeer peer(metallib);
  const auto load = [&](id written, const char *answer) {
    NSMutableDictionary *message = [@{@"do" : @"load", @"kind" : @"denoiser", @"model" : @(file.c_str()),
                                      @"attention_activations" : NSNull.null, @"ane" : @NO} mutableCopy];
    if (written) message[@"packed_weights"] = written;
    peer.ask(message, answer);
    return [peer.answered[@"packed"] boolValue];
  };
  for (id written in @[ @"", NSNull.null, @"bf16" ])  // the first: not asked
    require(load([written isEqual:@""] ? nil : written, "loaded") == faster, name + ": the command says otherwise what 8 bits would do");
  require(!load(@"int8", "loaded"), name + ": the command offers what it does");
  load(@"int4", "error");
  require(peer.refusal.find("packed_weights") != std::string::npos, name + ": the command refuses other than what it is asked");
}

// A sequence as another program tells it: a message without its name and its set, and
// the values after it. Its ControlNets have the names from kNets on.
struct ToldSequence final {
  static constexpr int kNets = 40;
  NSMutableDictionary *hold = nil;
  std::vector<float> values;
};
inline ToldSequence tell(const diffusion::Denoiser &denoiser, const diffusion::Sequence &sequence) {
  using diffusion::Stretch;
  static NSString *const kOf[] = {@"text", @"given", @"output", @"pad"};
  NSMutableArray *stretches = [NSMutableArray array], *latents = [NSMutableArray array],
                 *controls = [NSMutableArray array];
  NSArray *states = @[];
  std::vector<float> values, later;
  for (const Stretch &stretch : sequence.stretches) {
    NSMutableDictionary *said = [@{
      @"of" : kOf[static_cast<size_t>(stretch.of)],
      @"rows" : @(stretch.rows),
      @"kind" : @(static_cast<int>(stretch.kind)),
      @"most" : @(stretch.most)
    } mutableCopy];
    if (stretch.of == Stretch::Of::Filler) said[@"name"] = @(stretch.filler.c_str());
    [stretches addObject:said];
    std::vector<float> rows(stretch.values.begin(), stretch.values.end());
    if (rows.empty()) continue;
    denoiser.reorder(stretch.of, rows, stretch.rows, true);
    NSNumber *const width = @(rows.size() / stretch.rows);
    if (stretch.of == Stretch::Of::Text) {
      states = @[ @(sequence.rows(Stretch::Of::Text)), width ];
      values.insert(values.end(), rows.begin(), rows.end());
    } else {
      [latents addObject:@[ @(stretch.rows), width ]];
      later.insert(later.end(), rows.begin(), rows.end());
    }
  }
  for (const diffusion::Control &control : sequence.controls) {
    uint32_t rows = 0;
    for (const Stretch &stretch : sequence.stretches)
      if (stretch.of == Stretch::Of::Output && stretch.kind == Stretch::Kind::Visual) rows += stretch.rows;
    NSMutableArray *after = [NSMutableArray array];
    for (const uint32_t block : control.after) [after addObject:@(block)];
    [controls addObject:@{@"control" : @(ToldSequence::kNets + controls.count), @"strength" : @(control.strength),
                          @"after" : after, @"rows" : @[ @(rows), @(control.values.size() / rows) ]}];
    later.insert(later.end(), control.values.begin(), control.values.end());
  }
  for (const diffusion::Position &at : sequence.positions)
    later.insert(later.end(), {float(at.time), float(at.height), float(at.width)});
  values.insert(values.end(), later.begin(), later.end());
  NSMutableDictionary *hold =
      [@{@"do" : @"hold", @"stretches" : stretches, @"text" : states, @"given" : latents} mutableCopy];
  if (controls.count) hold[@"controls"] = controls;
  if (const auto &video = sequence.video) hold[@"video"] = @[ @(video->frames), @(video->height), @(video->width) ];
  return {hold, std::move(values)};
}

// Blocks that a program may have run alone: the checkpoint's name of their list, how
// many they are, and whether they run over the output's rows alone, with those that
// fill them up.
struct BlockList final {
  std::string name;
  uint32_t count = 0;
  bool output = false;
};

// Memory that this process and the command share.
class SharedRows final {
public:
  explicit SharedRows(size_t values) : name_("/splash-test-" + std::to_string(::getpid())), bytes_(values * sizeof(float)) {
    const int file = ::shm_open(name_.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    require(file >= 0 && ::ftruncate(file, static_cast<off_t>(bytes_)) == 0, "no shared memory");
    memory_ = ::mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
    ::close(file);
    require(memory_ != MAP_FAILED, "shared memory does not map");
  }
  ~SharedRows() {
    ::shm_unlink(name_.c_str());
    ::munmap(memory_, bytes_);
  }
  SharedRows(const SharedRows &) = delete;
  SharedRows &operator=(const SharedRows &) = delete;
  [[nodiscard]] NSDictionary *message() const { return @{@"do" : @"share", @"name" : @(name_.c_str()), @"size" : @(bytes_)}; }
  [[nodiscard]] std::span<float> values() const { return {static_cast<float *>(memory_), bytes_ / sizeof(float)}; }

private:
  std::string name_;
  size_t bytes_;
  void *memory_ = nullptr;
};

// Requires that a request's steps, which another program has computed one by one,
// come to the latent that denoise() makes, bit for bit: with the model's file and
// adapters' files as they are, and with all weights of its blocks in place of the
// file's; and once more after a step was given up in the middle, and after `lists` of
// blocks ran alone, whose rows have `hidden` values and which come to the same
// however many run at once. `levels`: whether the model takes a noise level for each
// row of the output, and other heads for its sound.
inline void checkSteps(metal::MetalBackend &backend, model::SsdReaders &readers, const std::string &metallib,
                       const std::filesystem::path &directory, std::span<const diffusion::AdapterFile> adapters,
                       diffusion::Request request, const metal::MetalBuffer &text,
                       std::span<const diffusion::Given> given, const std::string &name,
                       uint32_t hidden = 0, const std::vector<BlockList> &lists = {}, bool levels = false) {
  using diffusion::Latent, diffusion::Step, diffusion::Stretch;
  // A request with a sparse step has them where the command would.
  const bool sparse = std::ranges::any_of(request.steps, [](const Step &step) { return step.density < 1.0f; });
  for (size_t step = 0; step < request.steps.size(); ++step)
    request.steps[step].density =
        sparse ? diffusion::SparseAttention::densityAt(step, request.steps.size()) : 1.0f;
  const std::filesystem::path file = directory / "model.safetensors";
  const auto checkpoint = std::make_shared<const model::SafetensorsCheckpoint>(file);
  const std::unique_ptr<diffusion::Denoiser> denoiser =
      diffusion::Denoiser::load(backend, readers, checkpoint, adapters, {}, false);
  const Latent expected = denoiser->denoise(request, text, given, [](auto...) {}, {});

  // The request as another program tells it.
  const diffusion::Sequence sequence = denoiser->sequenceOf(request, text, given);
  const ToldSequence told = tell(*denoiser, sequence);
  NSMutableArray *schedule = [NSMutableArray array];
  for (const Step &step : request.steps) [schedule addObject:@(step.sigma)];
  [schedule addObject:@0];

  StepsPeer peer(metallib);
  peer.ask(@{@"do" : @"load", @"kind" : @"denoiser", @"model" : @(file.c_str()), @"attention_activations" : NSNull.null,
             @"ane" : @NO, @"sparse_attention" : @(sparse)},
           "loaded");
  NSArray *updates = givenAdapters(adapters, peer);
  // Every weight that has a scale beside it, or is a matrix of a block's.
  std::vector<std::string> matrices;
  for (const std::string &tensor : checkpoint->names(""))
    if (tensor.find(".0.") != std::string::npos && !tensor.ends_with(".config") && !tensor.ends_with("_quant"))
      matrices.push_back(tensor);
  const auto denoise = [&](int held) {
    return diffusion::sample(request, denoiser->outputSize(request), denoiser->channels(),
                             [&](const Latent &latent, const Step &step) {
                               std::vector<float> rows = denoiser->rowsOf(latent);
                               const uint32_t count = sequence.rows(Stretch::Of::Output);
                               denoiser->reorder(Stretch::Of::Output, rows, count, true);
                               NSMutableArray *heads = [NSMutableArray array];
                               for (const float head : step.heads) [heads addObject:@(head)];
                               NSDictionary *message = @{
                                 @"do" : @"step", @"held" : @(held), @"sigma" : @(step.sigma),
                                 @"sound_sigma" : @(step.audioSigma), @"heads" : heads, @"schedule" : schedule
                               };
                               if (&step == &request.steps.front()) {
                                 peer.givesUpAt = "progress";
                                 peer.ask(message, "stopped", rows);
                                 peer.givesUpAt.clear();
                               }
                               std::vector<float> velocity = peer.ask(message, "velocity", rows);
                               denoiser->reorder(Stretch::Of::Output, velocity, count, false);
                               return denoiser->latentOf(velocity, latent.size);
                             },
                             {}, denoiser->patch());
  };
  for (const int set : {1, 2}) {
    NSArray *replaced = set == 1 ? @[] : @[ givenTensors(checkpoint, matrices, 5, peer) ];
    peer.ask(@{@"do" : @"weights", @"set" : @(set), @"updates" : updates, @"replaced" : replaced}, "weights");
    told.hold[@"name"] = @(20 + set);
    told.hold[@"set"] = @(set);
    require(bool(sequence.video) == sparse, name + ": a video attends otherwise than it is asked to");
    peer.ask(told.hold, "held", told.values);
    for (uint32_t time = 0; time < 2; ++time) {
      Latent latent = denoise(20 + set);
      denoiser->toCodec(latent.video);
      require(latent.video == expected.video && latent.audio == expected.audio,
              name + ": steps for another program make another latent" + (set == 2 ? " of weights that it gives" : ""));
    }
  }
  if (levels) {
    Step masked = request.steps.front();
    const uint32_t outputs = sequence.rows(Stretch::Of::Output);
    for (uint32_t row = 0; row < outputs; ++row) masked.levels.push_back(masked.sigma * static_cast<float>(row % 5) / 4.0f);
    masked.audioHeads = masked.heads;
    for (float &head : masked.audioHeads) head *= 0.5f;
    std::vector<float> rows(denoiser->rowsOf(expected));
    const std::vector<float> alone =
        denoiser->hold(sequence)->velocity(rows, masked, {}, false);
    rows.insert(rows.end(), masked.levels.begin(), masked.levels.end());
    NSMutableArray *heads = [NSMutableArray array], *soundHeads = [NSMutableArray array];
    for (const float head : masked.heads) [heads addObject:@(head)];
    for (const float head : masked.audioHeads) [soundHeads addObject:@(head)];
    NSMutableDictionary *message = [@{
      @"do" : @"step", @"held" : @21, @"sigma" : @(masked.sigma), @"sound_sigma" : @(masked.audioSigma),
      @"heads" : heads, @"sound_heads" : soundHeads, @"schedule" : schedule, @"levels" : @(outputs)
    } mutableCopy];
    require(peer.ask(message, "velocity", rows) == alone, name + ": levels of rows come to another velocity");
    message[@"levels"] = @(outputs - 1);
    peer.ask(message, "error", rows);
  }

  // The blocks alone, over rows of any values.
  const SharedRows shared(std::max<size_t>(sequence.positions.size() * hidden, 1));
  peer.ask(shared.message(), "shared");
  for (const BlockList &list : lists) {
    const auto rows = static_cast<uint32_t>(sequence.positions.size()) -
                      (list.output ? sequence.before(Stretch::Of::Output) : 0);
    const std::span<float> memory = shared.values().first(size_t{rows} * hidden);
    const auto run = [&](uint32_t first, uint32_t end, uint32_t count, NSString *type, const std::string &answer) {
      peer.ask(@{@"do" : @"blocks", @"held" : @21, @"sigma" : @(request.steps[0].sigma), @"schedule" : schedule,
                 @"list" : @(list.name.c_str()), @"first" : @(first), @"end" : @(end), @"rows" : @[ @(count), @(hidden) ],
                 @"type" : type},
               answer);
    };
    const auto fill = [&] {
      for (size_t i = 0; i < memory.size(); ++i) memory[i] = static_cast<float>(i * 37 % 64) / 32.0f - 1.0f;
    };
    fill();
    run(0, list.count, rows, @"F32", "blocks");
    const std::vector<float> together(memory.begin(), memory.end());
    fill();
    for (uint32_t block = 0; block < list.count; ++block) run(block, block + 1, rows, @"F32", "blocks");
    require(std::ranges::equal(memory, together), name + ": blocks of " + list.name + " come to others one by one");
    run(0, list.count + 1, rows, @"F32", "error");
    run(0, 1, rows + 1, @"F32", "error");
    run(0, 1, rows, @"I8", "error");
  }
  Latent after = denoise(21);
  denoiser->toCodec(after.video);
  require(after.video == expected.video, name + ": blocks that ran alone show in the steps after them");
  peer.ask(@{@"do" : @"shrink", @"wanted" : @(uint64_t{1} << 40)}, "shrunk");
  require(denoise(22).video.size() == expected.video.size(), name + ": no steps after the blocks were given back");
  const auto step = [&](int held) -> NSDictionary * {
    NSMutableArray *heads = [NSMutableArray array];
    for (const float head : request.steps.front().heads) [heads addObject:@(head)];
    return @{@"do" : @"step", @"held" : @(held), @"sigma" : @1, @"heads" : heads, @"schedule" : @[]};
  };
  // Values that are no whole rows, and a set in place of another, with which the
  // sequences held for that go.
  const std::vector<float> even = denoiser->rowsOf(expected);
  std::vector<float> uneven = even;
  uneven.push_back(0.0f);
  peer.ask(step(21), "error", uneven);
  require(peer.refusal.find("values") != std::string::npos, name + ": uneven rows are refused for " + peer.refusal);
  // No rows at all, and numbers that something else has.
  const auto refused = [&](NSDictionary *message, const char *why) {
    peer.ask(message, "error");
    require(peer.refusal.find(why) != std::string::npos, name + ": refused for " + peer.refusal + " and not for " + why);
  };
  refused(@{@"do" : @"hold", @"name" : @30, @"set" : @1, @"stretches" : @[], @"text" : @[], @"given" : @[]}, "stretches");
  refused(@{@"do" : @"hold", @"name" : @2, @"set" : @1, @"stretches" : @[ @{@"of" : @"output", @"rows" : @1} ],
            @"text" : @[], @"given" : @[]},
          "name");
  refused(@{@"do" : @"weights", @"set" : @21, @"updates" : @[], @"replaced" : @[]}, "set");
  peer.ask(step(21), "velocity", even);  // which is there as before
  peer.ask(@{@"do" : @"weights", @"set" : @1, @"updates" : @[], @"replaced" : @[]}, "weights");
  peer.ask(step(21), "error", even);
  require(peer.refusal.find("no sequence 21") != std::string::npos,
          name + ": a sequence of a set that is gone is refused for " + peer.refusal);
  // The file written over: what stays of its blocks would not go with the others.
  std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(1));
  peer.ask(step(22), "error", even);
  require(peer.refusal.find("was written") != std::string::npos,
          name + ": a file written over is refused for " + peer.refusal);
  std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) - std::chrono::seconds(1));

  peer.ask(step(99), "error");
  peer.ask(@{@"do" : @"drop", @"name" : @2}, "dropped");
  peer.ask(step(22), "error");
  require(peer.end() == 0, name + ": the command does not end well with its input");
}

} // namespace splash::test

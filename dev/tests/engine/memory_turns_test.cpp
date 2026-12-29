// The turns the draft's proposal weights and the prefill split's buffers take
// in one memory (engine::MemoryTurns), over a model of both: no weight is
// written while the split may write there, a decode only runs with every
// proposal weight written, and a long prompt's chunks with the split's
// buffers, or on the GPU alone where the split could not take them.

#include "TestChecks.hpp"
#include "TestRegistry.hpp"
#include "engine/MemoryTurns.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

using splash::test::rejects;
using splash::test::require;

constexpr uint32_t kImages = 4;

// One memory and who may use it: the split writes over all of it, and an image is the weights' again once written.
struct Memory final {
  uint32_t written = kImages, lends = 0;
  bool lent = false, split = false, serves = true, busy = false, refuse = false;
  // Whether the images are read back together beside commands, and whether they are being.
  bool beside = false, reading = false;

  MemoryTurnsConfig config() {
    MemoryTurnsConfig config;
    config.lendProposals = [this] {
      require(!split, "the weights were lent beside the split");
      reading = false; // the borrower waits for the read's end
      ++lends;
      written = 0;
      lent = true;
    };
    config.restoreProposals = [this](const metal::AllocationAdmission &admit) {
      require(lent && !split, "a weight was written while the split has its memory");
      require(!reading, "the images were asked for again while they are read");
      if (beside && written < kImages) {
        reading = true;
        return false;
      }
      if (written < kImages) {
        if (const auto admitted = admit(1, [this] { ++written; }); !admitted)
          throw metal::MetalAllocationError("refused", admitted.failure);
        return false; // its write is still to end
      }
      lent = false;
      return true;
    };
    config.proposalsLent = [this] { return lent; };
    config.readsBeside = [this] { return beside; };
    config.proposalsReading = [this] { return reading; };
    config.parkSplit = [this] {
      if (busy) return false;
      split = false;
      return true;
    };
    config.unparkSplit = [this] {
      require(lent && !written, "the split took memory that was not lent");
      return split = !refuse;
    };
    config.splitParked = [this] { return !split; };
    config.splitServes = [this] { return serves; };
    config.admit = [this](uint64_t, const std::function<void()> &allocate) -> metal::AllocationResult {
      if (refuse) return metal::AllocationFailure::EngineBudget;
      allocate();
      return {};
    };
    config.leastTokens = 600;
    return config;
  }
};

// Steps until one is ready; the steps it took.
uint32_t settle(MemoryTurns &turns, MemoryTurns::Need need) {
  for (uint32_t calls = 1;; ++calls) {
    require(calls < 40, "a turn never became ready");
    const MemoryTurns::Step step = turns.advance(need);
    if (step.ready) return calls;
    require(step.changed, "a turn waited for nothing");
  }
}
constexpr MemoryTurns::Need kDecode{.decode = true}, kPrompt{.promptTokens = 3000};

void a_long_prompt_and_its_reply_take_turns() {
  Memory memory;
  MemoryTurns turns(memory.config());
  for (uint32_t turn = 0; turn < 3; ++turn) {
    require(settle(turns, kPrompt) == 1 && memory.split && memory.lent, "a long prompt did not take the split");
    const MemoryTurns::Step next = turns.advance({.promptTokens = 1976});
    require(next.ready && !next.changed, "a prompt's next chunk changed the turn");
    // Its last chunk, shorter than what is worth a change, runs on the split it has.
    require(!turns.advance({.promptTokens = 100}).changed && memory.split, "a prompt's last chunk lost the split");
    require(settle(turns, kDecode) == kImages + 1 && memory.written == kImages && !memory.split && !memory.lent,
            "a decode ran before every proposal weight was written");
    require(!turns.advance(kDecode).changed, "a reply's next decode changed the turn");
  }
  require(turns.changes() == 6 && memory.lends == 3, "the changes were miscounted");
}

void a_prompt_takes_the_turn_back_midway() {
  Memory memory;
  MemoryTurns turns(memory.config());
  static_cast<void>(settle(turns, kPrompt));
  static_cast<void>(turns.advance(kDecode));
  static_cast<void>(turns.advance(kDecode));
  require(memory.written == 2 && memory.lent, "the reply's turn was not under way");
  static_cast<void>(settle(turns, kPrompt));
  require(memory.split && !memory.written, "the next prompt did not take the turn back");
  static_cast<void>(settle(turns, kDecode));
  require(memory.written == kImages && !memory.lent, "the turn did not end");
}

void a_short_prompt_keeps_the_proposals() {
  Memory memory;
  MemoryTurns turns(memory.config());
  const MemoryTurns::Step step = turns.advance({.promptTokens = 599});
  require(step.ready && !step.changed && !memory.lent && !memory.split, "a short prompt changed the turn");
  require(!turns.advance({}).changed, "an engine with nothing to do changed the turn");
  static_cast<void>(settle(turns, {.promptTokens = 600}));
  require(memory.split, "a prompt of the least tokens did not take the split");
}

void a_split_that_fails_or_stopped_leaves_the_gpu_alone() {
  Memory memory;
  MemoryTurns turns(memory.config());
  memory.refuse = true;
  require(settle(turns, kPrompt) == 1 && !memory.split, "a prompt waited for a split without its buffers");
  require(!turns.advance({.promptTokens = 2000}).changed && memory.lends == 1,
          "a prompt whose split failed asked again at each chunk");
  memory.refuse = false;
  static_cast<void>(settle(turns, kDecode));
  require(memory.written == kImages && !memory.lent, "weights lent for nothing were not written again");
  static_cast<void>(settle(turns, kPrompt));
  require(memory.split, "the next prompt did not ask again");
  static_cast<void>(settle(turns, kDecode));
  memory.serves = false;
  require(!turns.advance(kPrompt).changed && !memory.lent, "a stopped split took the proposals' turn");
}

void a_reply_waits_for_what_the_neural_engine_still_runs() {
  Memory memory;
  MemoryTurns turns(memory.config());
  static_cast<void>(settle(turns, kPrompt));
  memory.busy = true;
  for (uint32_t look = 0; look < 3; ++look) {
    const MemoryTurns::Step step = turns.advance(kDecode);
    require(!step.ready && !step.changed && !memory.written, "a weight was written under an evaluation");
  }
  memory.busy = false;
  static_cast<void>(settle(turns, kDecode));
  require(memory.written == kImages, "the reply did not go on once the evaluation ended");
}

void a_decode_waits_out_a_refusal() {
  Memory memory;
  MemoryTurns turns(memory.config());
  static_cast<void>(settle(turns, kPrompt));
  memory.refuse = true;
  rejects([&] { static_cast<void>(turns.advance(kDecode)); }, "refused", "a refused proposal weight was not reported");
  require(!memory.split && memory.lent, "a refused restore lost its turn");
  memory.refuse = false;
  static_cast<void>(settle(turns, kDecode));
  require(memory.written == kImages && !memory.lent, "a refused restore did not go on");
}

void images_are_read_beside_a_prompts_last_rows() {
  Memory memory;
  memory.beside = true;
  MemoryTurns turns(memory.config());
  const auto readEnds = [&] {
    require(memory.reading, "no image was being read");
    memory.reading = false;
    memory.written = kImages;
  };
  static_cast<void>(settle(turns, kPrompt));
  // The last rows run while the images are read, and ask for them once.
  MemoryTurns::Step step = turns.advance({.promptTokens = 36});
  require(step.ready && step.changed && memory.reading && !memory.split, "the last rows did not start the images' read");
  step = turns.advance({.promptTokens = 4});
  require(step.ready && !step.changed && memory.reading, "the prompt's end waited for the images, or asked again");
  // The reply goes on without proposals until the read's end.
  step = turns.advance(kDecode);
  require(step.ready && !step.changed && !step.proposes, "a reply waited for the read of its weights, or proposed with them");
  readEnds();
  step = turns.advance(kDecode);
  require(step.ready && step.changed && step.proposes && !memory.lent, "the reply did not go on once the images were read");
  require(turns.changes() == 2, "the changes were miscounted");
  // The split still ends its last evaluation: the rows run, and the images come at the next call.
  static_cast<void>(settle(turns, kPrompt));
  memory.busy = true;
  require(turns.advance({.promptTokens = 36}).ready && !memory.reading && memory.split, "the images were read under the split");
  memory.busy = false;
  // A prompt that comes meanwhile takes the turn back.
  require(turns.advance({.promptTokens = 36}).ready && memory.reading, "the images' read did not start");
  require(settle(turns, kPrompt) == 1 && memory.split && memory.lent && !memory.reading, "the next prompt waited");
  // Images written from their sources, which may run commands, never start beside the last rows.
  memory.beside = false;
  step = turns.advance({.promptTokens = 36});
  require(step.ready && !step.changed && memory.split, "images were written from their sources beside a command");
}

// A prompt the split read to its end: the images are read beside its reply's first decodes, which propose nothing.
void images_are_read_beside_a_replys_first_decodes() {
  Memory memory;
  memory.beside = true;
  MemoryTurns turns(memory.config());
  static_cast<void>(settle(turns, kPrompt));
  memory.busy = true;
  MemoryTurns::Step step = turns.advance(kDecode);
  require(!step.ready && !step.changed && !memory.reading, "the images were read under the split");
  memory.busy = false;
  step = turns.advance(kDecode);
  require(step.ready && step.changed && !step.proposes && memory.reading && !memory.split && memory.lent,
          "the reply's first decode did not start the read, waited for it, or proposed");
  for (uint32_t cycle = 0; cycle < 3; ++cycle) {
    step = turns.advance(kDecode);
    require(step.ready && !step.changed && !step.proposes, "a decode beside the read waited, or proposed");
  }
  memory.reading = false;
  memory.written = kImages;
  step = turns.advance(kDecode);
  require(step.ready && step.changed && step.proposes && !memory.lent, "the read's end did not give the proposals back");
  step = turns.advance(kDecode);
  require(step.ready && !step.changed && step.proposes && turns.changes() == 2, "the turn did not end");
  // Images written from their sources, by commands of their own, keep the reply waiting.
  static_cast<void>(settle(turns, kPrompt));
  memory.beside = false;
  for (uint32_t image = 0; image < kImages; ++image)
    require(!turns.advance(kDecode).ready, "a decode ran beside images written from their sources");
  step = turns.advance(kDecode);
  require(step.ready && step.proposes && !memory.lent, "the images' writes did not end");
  // Where replies repeat bit for bit, they wait for the read's end.
  MemoryTurnsConfig config = memory.config();
  config.decodesBeside = false;
  memory.beside = true;
  MemoryTurns waits(std::move(config));
  static_cast<void>(settle(waits, kPrompt));
  step = waits.advance(kDecode);
  require(!step.ready && step.changed && memory.reading, "a reply that repeats ran beside the read, or started none");
  step = waits.advance(kDecode);
  require(!step.ready && !step.changed, "a reply that repeats ran beside the read");
  memory.reading = false;
  memory.written = kImages;
  step = waits.advance(kDecode);
  require(step.ready && step.proposes && !memory.lent, "a reply that repeats did not go on");
}

void turns_need_every_part() {
  Memory memory;
  MemoryTurnsConfig config = memory.config();
  config.splitServes = nullptr;
  rejects([&] { MemoryTurns turns(std::move(config)); }, "lack a part", "turns without a part were made");
}

} // namespace

int main(int argc, char **argv) {
  static constexpr test::TestCase kTests[] = {
      {"a_long_prompt_and_its_reply_take_turns", a_long_prompt_and_its_reply_take_turns},
      {"a_prompt_takes_the_turn_back_midway", a_prompt_takes_the_turn_back_midway},
      {"a_short_prompt_keeps_the_proposals", a_short_prompt_keeps_the_proposals},
      {"a_split_that_fails_or_stopped_leaves_the_gpu_alone",
       a_split_that_fails_or_stopped_leaves_the_gpu_alone},
      {"a_reply_waits_for_what_the_neural_engine_still_runs",
       a_reply_waits_for_what_the_neural_engine_still_runs},
      {"a_decode_waits_out_a_refusal", a_decode_waits_out_a_refusal},
      {"images_are_read_beside_a_prompts_last_rows", images_are_read_beside_a_prompts_last_rows},
      {"images_are_read_beside_a_replys_first_decodes", images_are_read_beside_a_replys_first_decodes},
      {"turns_need_every_part", turns_need_every_part},
  };
  const test::TestGroup groups[] = {{"turns", kTests}};
  return test::runTests("memory-turns", groups, argc, argv);
}

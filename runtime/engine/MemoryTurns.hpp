#pragma once

#include "metal/Allocation.hpp"

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>

namespace splash::engine {

// The draft proposal weights are used by every decode and no prompt chunk; split buffers are used by long prompt
// chunks. Commands never use both. The split borrows weight image memory, then the weights are restored from files; no
// memory is allocated or freed at a turn. Prompts below leastTokens run chunks on the GPU alone. Kept image copies are
// restored beside the last prompt rows or first reply decodes, which run without proposals until restored. The split
// cannot serve its full prompt before that read, or the reply waits for its first words.
struct MemoryTurnsConfig final {
  // Lend proposal images together between commands; restore them in one call, true only when all are restored.
  std::function<void()> lendProposals;
  std::function<bool(const metal::AllocationAdmission &)> restoreProposals;
  std::function<bool()> proposalsLent;
  // Whether proposal restore reads images beside commands that bind none, and whether that read is active; the next
  // call ends it.
  std::function<bool()> readsBeside, proposalsReading;
  // Park split buffers, returning false while evaluations may use them; unpark returns false if buffers cannot be
  // taken.
  std::function<bool()> parkSplit, unparkSplit;
  std::function<bool()> splitParked;
  // Whether the split can serve commands when it has its buffers.
  std::function<bool()> splitServes;
  metal::AllocationAdmission admit;
  uint32_t leastTokens = 0;
  // Allow decodes without proposals while images are read. With --verify-rows all, replies repeat bit for bit, so read
  // duration is not predictable by cycle.
  bool decodesBeside = true;
};

class MemoryTurns final {
public:
  // Next command needs: whether a lane decodes or will after the prompt's last chunk, and the largest remaining prompt
  // token count for a lone lane. Ignore prompts beside a decoding lane because turns would change each command.
  struct Need final {
    bool decode = false;
    uint32_t promptTokens = 0;
  };
  // Whether the next command can be planned, whether memory changed, and whether a ready decode has proposal weights.
  // If not ready and unchanged, wait for the Neural Engine.
  struct Step final {
    bool ready = true;
    bool changed = false;
    bool proposes = true;
  };

  explicit MemoryTurns(MemoryTurnsConfig config) : config_(std::move(config)) {
    if (!config_.lendProposals || !config_.restoreProposals || !config_.proposalsLent || !config_.parkSplit ||
        !config_.unparkSplit || !config_.splitParked || !config_.splitServes || !config_.readsBeside ||
        !config_.proposalsReading || !config_.admit || !config_.leastTokens)
      throw std::invalid_argument("memory turns lack a part");
  }

  // Between commands, when no image is being written, give memory to what need requires. Restore images one call at a
  // time, only after the split releases memory. If the split cannot take memory, run prompt chunks on the GPU until the
  // next prompt.
  Step advance(Need need) {
    if (need.decode) {
      refused_ = false;
      if (!config_.proposalsLent()) return {};
      if (config_.proposalsReading()) return {config_.decodesBeside, false, false};
      if (!config_.splitParked() && !config_.parkSplit()) return {false, false};
      if (restore()) return {true, true};
      // Whether images are being read beside commands or written by the restore call.
      return {config_.decodesBeside && config_.proposalsReading(), true, false};
    }
    if (need.promptTokens && need.promptTokens < config_.leastTokens && config_.proposalsLent() && config_.readsBeside() &&
        !config_.proposalsReading()) {
      if (!config_.splitParked() && !config_.parkSplit()) return {};
      static_cast<void>(restore());
      return {true, true};
    }
    if (need.promptTokens < config_.leastTokens || refused_ || !config_.splitParked() || !config_.splitServes())
      return {};
    config_.lendProposals();
    refused_ = !config_.unparkSplit();
    changes_ += !refused_;
    return {true, true};
  }

  [[nodiscard]] uint64_t changes() const noexcept { return changes_; }
  // True when proposal images are no longer lent.
  [[nodiscard]] bool settled() const { return !config_.proposalsLent(); }

private:
  bool restore() {
    const bool back = config_.restoreProposals(config_.admit);
    changes_ += back;
    return back;
  }

  MemoryTurnsConfig config_;
  // True if the split has failed to take buffers since the last decode.
  bool refused_ = false;
  uint64_t changes_ = 0;
};

} // namespace splash::engine

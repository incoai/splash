#pragma once

#include <compare>
#include <cstdint>
#include <map>
#include <optional>

namespace splash::diffusion {

// What the Neural Engine takes of a block's rows, in runs from the first row on
// (AneBlock::runRows): through the block's heads, and through its feed-forward
// half, with the output of their attention before it if `attention`.
struct AneShare final {
  uint32_t heads = 0, updates = 0;
  bool attention = false;
  auto operator<=>(const AneShare &) const = default;
};

// A share that a search found, and the seconds that a block of the GPU alone took
// meanwhile, which other work on the GPU makes more, and the share larger.
struct FoundShare final {
  AneShare share;
  double alone = 0;
};

// Finds the share under which a block takes the least time, by the times of
// blocks that run one after the other, each with the share that next() gives:
// one to time or, while a block with that one has yet to run, the fastest so
// far. A block's time is to fall towards the best count of each of its runs and
// to rise beyond it. Counts far apart are compared first, whose times differ by
// more than a clock's noise, and seven of 21 are timed, beside the GPU alone.
//
// Other work on the Mac makes some of the times longer. So all are timed anew
// until the share that they began with is about as fast as any, and again where
// the blocks with the one that was found come to take longer, as a Neural Engine
// slows down while it works.
class ShareSearch final {
public:
  // Of up to `heads` and `updates` runs, beginning with `first`. Where an earlier
  // search found the share that is `kept`, the blocks go on with that, unless the
  // first of them shows that the GPU was busier then; `alike`: whether they take as
  // long as that one's, as otherwise it shows nothing.
  ShareSearch(uint32_t heads, uint32_t updates, const AneShare &first = {},
              const std::optional<FoundShare> &kept = std::nullopt, bool alike = true) noexcept
      : heads_(heads), updates_(updates), first_(kept ? kept->share : first), kept_(kept), settled_(kept && !alike) {}

  [[nodiscard]] AneShare next();
  // A block with `share` took `seconds`.
  void took(const AneShare &share, double seconds);
  // The blocks that next() gave shares to and that have yet to run never will.
  void abandon() noexcept { given_.reset(); }
  // Of those timed.
  [[nodiscard]] AneShare fastest() const;
  // What it found itself, before the GPU alone came to take longer if it did; none
  // until then.
  [[nodiscard]] const std::optional<FoundShare> &found() const noexcept { return found_; }

private:
  // The next one to time; none once all that it compares are.
  [[nodiscard]] std::optional<AneShare> untimed() const;
  // Has all timed anew, beginning with the fastest.
  void compareAnew();

  uint32_t heads_, updates_;
  AneShare first_;
  std::optional<FoundShare> kept_;  // until a block has told of it
  std::map<AneShare, double> seconds_;
  std::optional<AneShare> given_;  // the one to time that next() gave, until its block has run
  bool awake_ = false;             // the Neural Engine has run a block
  bool settled_;                   // the blocks go on with the fastest
  std::optional<FoundShare> found_;
};

} // namespace splash::diffusion

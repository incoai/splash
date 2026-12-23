#pragma once

#include <algorithm>

namespace splash::diffusion {

// How the drive keeps up with the GPU, which tells when a block is to stay in memory
// after it ran. A drive that only just keeps up does not for long: that of an M6 fell
// to less than half its rate after 16 seconds, and the GPU waited for 2.4 s until
// enough blocks had stayed. So a block's reads are to take half of the time until the
// GPU needs it, and one block stays each time what they take more adds up to what lies
// between two blocks. Times are in one unit, whichever.
class ReadPace final {
public:
  // The reads of a block that the GPU needed at `needed` took from `begun` to `done`.
  // More than one block's time counts for none, so that a drive that stops once keeps
  // no block for it, however long it does.
  void read(double begun, double done, double needed) noexcept {
    excess_ += std::clamp(done - begun - kPart * (needed - begun), 0.0, period_);
  }
  // So long lay between the last two blocks, which is what the drive takes for a block
  // where the GPU waits for it.
  void passed(double period) noexcept { period_ = period; }
  [[nodiscard]] bool falls() const noexcept { return excess_ > period_; }
  // A block stays, whose reads the drive is rid of.
  void relieve() noexcept { excess_ -= period_; }

private:
  static constexpr double kPart = 0.5;
  double excess_ = 0, period_ = 0;
};

} // namespace splash::diffusion

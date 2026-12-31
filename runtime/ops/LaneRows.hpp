#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/VerifyTree.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace splash::ops {

// A lane's rows among a command's packed rows, so lanes of different row counts share a dispatch.
using LaneRows = SplashLaneRows;
using TreeRow = SplashTreeRow;

// The rows of a lane the narrow GDN decode kernels hold.
inline constexpr uint32_t kNarrowLaneRows = SPLASH_GDN_NARROW_ROWS;
static_assert(kNarrowLaneRows == SPLASH_DRAFT_QUERY_ROWS && kNarrowLaneRows <= SPLASH_LONGEST_VERIFY_ROWS,
              "the narrow cap's rows run on the narrow GDN kernels");

// The least lane cap for `rows` rows over `lanes` lanes: the narrow GDN kernels', a block's or two blocks'.
[[nodiscard]] constexpr uint32_t verifyLaneCap(uint32_t rows, uint32_t lanes) noexcept {
  if (rows <= uint64_t{kNarrowLaneRows} * lanes) return kNarrowLaneRows;
  return rows <= uint64_t{SPLASH_TARGET_VERIFY_ROWS} * lanes ? SPLASH_TARGET_VERIFY_ROWS : SPLASH_LONGEST_VERIFY_ROWS;
}

// A decode step's rows, packed in lane order, each lane 1 to `laneCap` of them; a kernel's grid spans the cap.
struct StepRows final {
  uint32_t lanes = 0;
  uint32_t rows = 0;
  uint32_t laneCap = 0;
};

inline void requireStepRows(const StepRows &step) {
  if (!step.lanes || step.lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !step.laneCap ||
      step.laneCap > SPLASH_LONGEST_VERIFY_ROWS || step.rows < step.lanes ||
      step.rows > uint64_t{step.lanes} * step.laneCap)
    throw std::invalid_argument("invalid decode step rows");
}

// A command's rows as its layout on the device holds them, each sequence 1 to `bound` rows. A kernel's grid spans the
// bound; a row past its sequence's rows writes nothing.
struct LayoutRows final {
  uint32_t sequences = 0;
  uint32_t rows = 0;
  uint32_t bound = 0;
};

inline void requireLayoutRows(const LayoutRows &rows, uint32_t limit = std::numeric_limits<uint32_t>::max()) {
  if (!rows.sequences || rows.sequences > SPLASH_MAXIMUM_BATCH_WIDTH || !rows.bound || rows.bound > limit ||
      rows.rows < rows.sequences || rows.rows > uint64_t{rows.sequences} * rows.bound)
    throw std::invalid_argument("invalid layout rows");
}

} // namespace splash::ops

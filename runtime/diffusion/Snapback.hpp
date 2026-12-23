#pragma once

#include "diffusion/Request.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace splash::diffusion {

// An edit of `original`, an RGB picture of any size, made at `width` x `height`:
// resized to the original's size, and with the original's pixels but around those
// that the edit changed, into which it fades over 60 pixels. A pixel is changed
// where the mean difference of its colors, blurred, is 15 of 255 or more. The
// edit's colors are shifted to the original's by what they differ along that fade.
// Of an original without frames, of which there is the size alone, the edit is
// resized and keeps all of its pixels. The method is that of diff_snapback in
// Ideogram's code (THIRD_PARTY_NOTICES).
//
// The model makes every pixel anew, and so, over edits of edits, what none of
// them is to change would drift. An edit that changes the whole picture a little
// is in part taken back.
[[nodiscard]] std::vector<uint8_t> snapBack(std::span<const uint8_t> edit, uint32_t width, uint32_t height,
                                            const Picture &original);

} // namespace splash::diffusion

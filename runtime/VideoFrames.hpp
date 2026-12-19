#pragma once

// The frames of a video file, as AVFoundation decodes them: what a vision
// tower that takes video reads, which the server samples (server/videos.py)
// and the engine binary decodes for it in a sandbox of its own (main.mm,
// video-frames). Only a video's first video track is read; its sound and
// every other track are not.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <stdexcept>

namespace splash::video {

// A file the decoder reads but cannot take as a video: one AVFoundation
// cannot open, or that holds no video track, no frame, or a frame it cannot
// decode. Its message says which, as the client reads it.
class VideoError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// What a sampler needs of a video: the frames it shows, counted in its
// sample table without decoding any, and their rate, those frames over their
// total duration.
struct Track final {
  uint64_t frames = 0;
  double fps = 0;
};

// One decoded frame, upright: the track's transform (a phone's rotation, a
// mirror) applied, as a player shows it. Its pixels are RGB, three bytes a
// pixel, rows top down without padding, valid only while the callback runs.
struct Frame final {
  // Its presentation time, which the tests hold to its index over the rate;
  // the server times a group by its index, as the reference does.
  double seconds = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  std::span<const uint8_t> rgb;
};

// The track of the video at `path`; a VideoError where there is none.
[[nodiscard]] Track probe(const std::filesystem::path &path);

// Decodes the video at `path` in presentation order and passes `take` the
// frames whose indices `indices` names, ascending, a frame named twice twice
// over; it decodes no further than the last. A VideoError where the video
// ends before one of them or a frame does not decode.
void decode(const std::filesystem::path &path, std::span<const uint64_t> indices,
            const std::function<void(const Frame &)> &take);

} // namespace splash::video

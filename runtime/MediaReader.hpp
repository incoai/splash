#pragma once

// The frames of a video file and the sound of a video or sound file, as
// AVFoundation decodes them: what a vision tower that takes video reads, which
// the server samples (server/videos.py) and the engine binary decodes for it in
// a sandbox of its own (main.mm, video-frames), and what a generation takes a
// reference from (server/references.py; main.mm, sound-samples too). Only a file's first video track and its first sound track
// are read.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

namespace splash::media {

// A file that does not hold what is asked of it: one AVFoundation cannot open,
// or that has no video track, no frame, or a frame or a sound it cannot decode. Its message says which, as the client reads it.
class MediaError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// What a sampler needs of a video: the frames it shows, counted in its
// sample table without decoding any, and their rate, those frames over their
// total duration.
struct Track final {
  uint64_t frames = 0;
  double fps = 0;
  // The second each frame is shown at, and the one the last is shown until: a
  // screen recording's come at no constant rate.
  std::vector<double> times;
};

// One decoded frame, upright: the track's transform (a phone's rotation, a
// mirror) applied, as a player shows it. Its pixels are RGB, three bytes a
// pixel, rows top down without padding, valid only while the callback runs.
// It carries no time: the server times a group by its first frame's index
// over the rate, as the reference does.
struct Frame final {
  uint32_t width = 0;
  uint32_t height = 0;
  std::span<const uint8_t> rgb;
};

// The track of the video at `path`; a MediaError where there is none.
[[nodiscard]] Track probe(const std::filesystem::path &path);

// Decodes the video at `path` in presentation order and passes `take` the
// frames whose indices `indices` names, ascending, a frame named twice twice
// over; it decodes no further than the last. A frame has the pixels it stores,
// an HDR video's the values too, as the reference reads them, or, `asShown`,
// those macOS shows without HDR: square ones, in sRGB, without the edge a clean
// aperture hides. A MediaError where the video ends before one of them or a
// frame does not decode.
void decode(const std::filesystem::path &path, std::span<const uint64_t> indices,
            const std::function<void(const Frame &)> &take, bool asShown = false);

// A file's sound as it plays beside the picture, silent until it begins: left
// and right in turn, a mono one's on both sides, a film's centre channel too.
struct Sound final {
  // Its samples, left and right as one: how many were read, which is all of one
  // that is counted, and the first of them.
  uint64_t length = 0;
  std::vector<float> samples;
};

// The first `count` samples, at `rate` a second, of the sound of the file at
// `path`, which has none where it holds no sound track; a MediaError where the
// file or the track cannot be read. It is read to its end only where all its
// samples are to be `counted`: a file cut short may still hold the first.
[[nodiscard]] Sound sound(const std::filesystem::path &path, uint32_t rate, uint64_t count, bool counted = false);

} // namespace splash::media

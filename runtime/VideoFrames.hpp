#pragma once

// Decodes the first video track of a file with AVFoundation, for the server to sample.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <stdexcept>

namespace splash::video {

// A file that cannot be taken as a video; its message goes to the client.
class VideoError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// The frames a video shows, counted without decoding, and their rate over its total duration.
struct Track final {
  uint64_t frames = 0;
  double fps = 0;
};

// One frame, upright (the track's transform applied): RGB, three bytes a pixel, rows top down without padding,
// valid only while the callback runs.
struct Frame final {
  uint32_t width = 0;
  uint32_t height = 0;
  std::span<const uint8_t> rgb;
};

[[nodiscard]] Track probe(const std::filesystem::path &path);

// Passes `take` the frames of the ascending `indices` in presentation order, a repeated index each time.
void decode(const std::filesystem::path &path, std::span<const uint64_t> indices,
            const std::function<void(const Frame &)> &take);

} // namespace splash::video

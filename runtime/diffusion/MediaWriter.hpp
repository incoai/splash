#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace splash::diffusion {

// Stereo sound: samples from -1 to 1, left and right in turn.
struct Sound final {
  std::span<const float> samples;
  uint32_t rate = 0;  // pairs a second
};

// Writes what a generation made to the file its name asks for: a picture's
// one frame to a .png, without loss, or a video's to an .mp4, 24 a second,
// with its sound. A writer destroyed before publish() leaves nothing of it.
class MediaWriter {
public:
  // The sound comes before the frames, since the file spreads it between
  // them; no samples: none. A picture has none.
  [[nodiscard]] static std::unique_ptr<MediaWriter> create(const std::filesystem::path &output, uint32_t width,
                                                           uint32_t height, const Sound &sound);
  virtual ~MediaWriter() = default;
  // The next frame: rows top down of three sRGB bytes a pixel, or of a
  // picture four, its alpha last and its colors as they are without it. They
  // need not outlive the call. A video is encoded beside the caller, who waits only
  // while the encoder's queue of a few frames is full.
  virtual void add(std::span<const uint8_t> pixels) = 0;
  // After the last frame: the file is then whole, but has no name yet.
  virtual void finish() = 0;
  // Gives the finished file its name, in place of any file that has it.
  virtual void publish() = 0;
};

} // namespace splash::diffusion

#pragma once

#include "diffusion/Request.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace splash::diffusion {

// How a video's frames, 24 a second, lie in latent frames: of every 5 the first
// holds 1 frame and the others 4. A video has 17 n + 5 frames, and a picture 1.
inline constexpr uint32_t kVideoRate = 24, kStrideLatents = 5, kStrideFrames = 17, kHeldFrames = 4, kTailFrames = 5;
static_assert(kStrideFrames == 1 + (kStrideLatents - 1) * kHeldFrames);
[[nodiscard]] constexpr bool isVideoLength(uint32_t frames) noexcept { return frames % kStrideFrames == kTailFrames; }
// The latent frames of a video, a picture or nothing.
[[nodiscard]] constexpr uint32_t latentFrames(uint32_t frames) noexcept {
  return frames / kStrideFrames * kStrideLatents + (frames % kStrideFrames + kHeldFrames - 1) / kHeldFrames;
}
// The frames that latent frame `latentFrame` holds, and that the first `latentFrames` do.
[[nodiscard]] constexpr uint32_t framesHeld(uint32_t latentFrame) noexcept {
  return latentFrame % kStrideLatents ? kHeldFrames : 1;
}
[[nodiscard]] constexpr uint32_t videoFrames(uint32_t latentFrames) noexcept {
  return latentFrames * kHeldFrames - (latentFrames + kStrideLatents - 1) / kStrideLatents * (kHeldFrames - 1);
}

// A sound: two channels of so many samples a second, in latent frames of 32 values
// a channel.
inline constexpr uint32_t kSoundChannels = 2, kSoundRate = 32'000, kSoundValues = 32, kSoundLatentRate = 40;
// The latent frames of the sound of so many frames, rounded.
[[nodiscard]] constexpr uint32_t audioFrames(uint32_t frames) noexcept {
  return (frames * kSoundLatentRate + kVideoRate / 2) / kVideoRate;
}

// A latent's size in places: of a video or a picture, one for 16 x 16 pixels
// of each latent frame, and of its sound, one a latent frame.
struct LatentSize final {
  uint32_t frames = 0, height = 0, width = 0;  // no frames: a sound alone
  uint32_t audio = 0;                          // 0 without sound
};
// That of a reference's latent. A part of a latent frame of sound takes a
// whole one.
[[nodiscard]] inline LatentSize latentSize(const Request::Reference &reference) noexcept {
  constexpr uint32_t kFrameSamples = kSoundChannels * kSoundRate / kSoundLatentRate;
  const Picture &picture = reference.picture;
  return {latentFrames(picture.frames), picture.height / 16, picture.width / 16,
          static_cast<uint32_t>((reference.samples.size() + kFrameSamples - 1) / kFrameSamples)};
}

// That of the picture that a request makes.
[[nodiscard]] inline LatentSize pictureSize(const Request &request) noexcept {
  return {1, request.height / 16, request.width / 16};
}

// A latent as its codecs hold it, normalized: the video's or the picture's
// [channel][frame][height][width], of as many channels as its model has, and
// the sound's [kSoundValues][channel][frame].
struct Latent final {
  LatentSize size;
  std::vector<float> video, audio;
};
// The values of a latent by place, [place][channel], and back.
[[nodiscard]] std::vector<float> placesOf(std::span<const float> latent, uint32_t channels);
[[nodiscard]] std::vector<float> channelsOf(std::span<const float> places, uint32_t channels);

// A finished latent a request gives beside its text: a reference, which is a
// picture, a video with its sound or without, or a sound alone, of any size;
// or a keyframe, a picture of the output's size at one of its frames.
struct Given final {
  Latent latent;
  std::optional<uint32_t> keyframe;  // the output's frame; none for a reference
};

} // namespace splash::diffusion

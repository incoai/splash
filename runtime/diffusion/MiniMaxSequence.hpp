#pragma once

#include "diffusion/AffineMap.hpp"
#include "diffusion/Latent.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/Request.hpp"
#include "diffusion/Sequence.hpp"

#include <cstdint>
#include <span>
#include <vector>

// What MiniMax-H3's denoiser computes on the CPU around its blocks: the rows
// it runs over, a latent as rows, and what a step's time, 1 - sigma, makes of
// the blocks' modulation and the output heads.
namespace splash::diffusion {

// The rows of a request: [text | what is given | the output], and of each
// latent [sound | video or picture]. They stay the same through its steps.
// Text counts its tokens along time; each reference goes on from there after
// the one before it, and the output after the last. A picture is one unit
// long; a video and its sound start together, one latent frame of sound a
// unit. A frame covers an area of 32 x 32 whatever its aspect ratio.
struct MiniMaxSequence final : Sequence {
  // `tokens`: the prompt's; `given`: the references, in the order of the
  // prompt, and then the keyframes.
  MiniMaxSequence(std::span<const uint32_t> tokens, std::span<const Given> given, const LatentSize &output);
  // The rows of a latent's video or picture, one for 2 x 2 places of a frame,
  // and of its sound, one for a frame of each of its channels.
  [[nodiscard]] static constexpr uint32_t videoRows(const LatentSize &size) noexcept {
    return size.frames * (size.height / 2) * (size.width / 2);
  }
  [[nodiscard]] static constexpr uint32_t audioRows(const LatentSize &size) noexcept { return kSoundChannels * size.audio; }
};

// A latent as rows: [frame][y][x][channel][2][2], and [channel][frame][kSoundValues].
struct MiniMaxRows final {
  std::vector<float> video, audio;
};
inline constexpr uint32_t kMiniMaxVideoRowValues = 4 * kLatentChannels;
[[nodiscard]] MiniMaxRows miniMaxRows(const Latent &latent);
[[nodiscard]] Latent miniMaxLatent(const MiniMaxRows &rows, const LatentSize &size);

// The rows of what is given, which stay at their levels through every step:
// sound at 0, and a picture or a video at kMiniMaxGivenSigma, with the first
// noise of the seed's stream in the order of the rows.
inline constexpr float kMiniMaxGivenSigma = 0.001f;
[[nodiscard]] MiniMaxRows miniMaxGivenRows(const Given &given, uint64_t seed);

// The denoiser modulates its rows by affine maps of their time's coordinates
// on a curve, fp32 [point][kMiniMaxTimeCoordinates], whose points lie evenly
// from time 0 to 1.
inline constexpr uint32_t kMiniMaxTimeCoordinates = 8;

// What a row's modulation depends on: its modality and its noise level.
struct MiniMaxClass final {
  Stretch::Kind kind = Stretch::Kind::Visual;
  float sigma = 1.0f;
  bool operator==(const MiniMaxClass &) const = default;
};
// The classes that the rows of a step have, each once, and in `rows` which of
// them each row has. A row is at its stream's level, and at the most at its
// stretch's, or at its own if the step has one for each of the output's. Text is
// at the video's level, whatever its kind.
[[nodiscard]] std::vector<MiniMaxClass> miniMaxClasses(std::span<const Stretch> stretches, const Step &step,
                                                       std::span<uint16_t> rows);
// Writes a block's modulation of a class, bf16 [DIFFUSION_MODULATION_ROWS]
// [hidden], from its map to [Stretch::Kind][DIFFUSION_MODULATION_ROWS][hidden].
void writeMiniMaxModulation(const AffineMap &map, std::span<const float> curve, const MiniMaxClass &rowClass,
                            std::span<uint16_t> table);

// What makes a stream's velocity of its rows r as they leave the blocks:
//   heads(rmsNorm(r) (x) norm (1 + scale) + shift)
struct MiniMaxOutputLayer final {
  std::span<const float> norm;  // [hidden]
  const AffineMap &modulation;  // of time, to [shift, scale][hidden]
  const AffineMap &heads;       // hidden to [head][outputs]
};
// An output layer at one level, its heads added up by their weights, as one
// map of rmsNorm(r).
[[nodiscard]] AffineMap miniMaxOutputMap(const MiniMaxOutputLayer &layer, std::span<const float> curve, float sigma,
                                         std::span<const float> headWeights);

} // namespace splash::diffusion

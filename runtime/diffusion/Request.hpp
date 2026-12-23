#pragma once

#include "diffusion/Arithmetic.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

namespace splash::model {
class SafetensorsCheckpoint;
}

namespace splash::diffusion {

// An upright RGB picture, three bytes a pixel, rows top down, or a video's
// `frames` of one size, one after another. A transparent picture has four
// `channels`: its colors, as they are, and its alpha.
struct Picture final {
  uint32_t width = 0, height = 0;
  std::vector<uint8_t> pixels;
  uint32_t frames = 1;
  uint32_t channels = 3;
};

// A LoRA file, and how strongly it changes the model.
struct AdapterFile final {
  std::filesystem::path path;
  float strength = 1.0f;
  // Its tensors where they are in no file, whose name `path` then is.
  std::shared_ptr<const model::SafetensorsCheckpoint> tensors{};
};

// One evaluation of the denoiser, from noise level `sigma` to `next` (1 noise,
// 0 the finished latent), and the sound's own levels. `heads` weighs the
// output heads of a model that has one for each step it was distilled for:
// the first is whole, the others its corrections; one weight of 1 otherwise.
struct Step final {
  float sigma = 1.0f, next = 0.0f;
  float audioSigma = 1.0f, audioNext = 0.0f;
  // Each output row's own level, where a mask keeps some of what is there; none:
  // the above.
  std::vector<float> levels{};
  // The sound's `heads`, where they are others; none: the same.
  std::vector<float> audioHeads{};
  std::vector<float> heads{1.0f};
  // The share of a video's keys that each of its rows attends one by one, and
  // the others by summaries (diffusion/SparseAttention.hpp); 1: all of them.
  float density = 1.0f;
};

// What one generation makes, each choice made for it: the frontend picks the
// steps of the installed model and adapter, tokenizes the prompt and fits
// the pictures (server/generate.py).
struct Request final {
  // The prompt's tokens. A run of kPictureToken stands for a picture of
  // `pictures`, or a pair of a video's frames, in order, one token a merged
  // patch.
  std::vector<uint32_t> tokens;
  std::vector<Picture> pictures;
  // The states of so many of the first tokens, a system turn's, the denoiser
  // leaves out.
  uint32_t unread = 0;
  // The size of the picture or of a video's frames, multiples of 32, and the
  // frames: 1 for a picture, otherwise 17 n + 5.
  uint32_t width = 0, height = 0, frames = 1;
  // Pictures the video passes through, each at its frame and of the video's
  // size.
  struct Keyframe final {
    uint32_t frame = 0;
    Picture picture;
  };
  std::vector<Keyframe> keyframes;
  // What the output is made from, in the order of the prompt's labels, each of
  // a size and a length of its own: a picture, a video of 17 n + 5 frames with
  // its sound or without, or a sound alone, whose picture has no frames.
  struct Reference final {
    Picture picture;
    std::vector<float> samples;  // left and right in turn, 32,000 of each a second
  };
  std::vector<Reference> references;
  // The RGB picture of any size that an edit, made at `width` x `height`, is brought
  // back to (diffusion/Snapback.hpp): the output has its size, and its pixels where
  // the edit did not change them, but without frames the size alone. Of no width
  // where the output is what is made.
  Picture restored{.frames = 0};
  // The .safetensors file whose decoder makes the output's pixels
  // (diffusion/PixelDecoder.hpp).
  std::filesystem::path pixels;
  // The adapters the denoiser runs with, their updates added up.
  std::vector<AdapterFile> adapters;
  std::vector<Step> steps;
  // Whether a step goes to its next level with new noise, as Pika's adapters
  // were distilled, or along the predicted velocity.
  bool renoise = false;
  uint64_t seed = 0;
  // What the denoiser's blocks attend in; none: what its checkpoint asks for
  // (diffusion/AttentionChoice.hpp).
  std::optional<Arithmetic> attention;
  // Whether the Neural Engine may take a share of the denoiser's blocks.
  bool ane = true;
  // Whether each step makes a preview (diffusion/Preview.hpp).
  bool preview = false;
  std::filesystem::path output;  // .png or .mp4
};
inline constexpr uint32_t kPictureToken = 151655;

// Text is the prompt and then, counted anew, what else the request gives.
enum class Stage : uint8_t { Text, Denoise, Decode, Write };
// Hears how many of a stage's parts are done; throws to cancel the request.
using Progress = std::function<void(Stage stage, uint32_t done, uint32_t total)>;

} // namespace splash::diffusion

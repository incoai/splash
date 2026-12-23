#pragma once

#include "diffusion/Request.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <atomic>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <span>
#include <vector>

namespace splash::diffusion {

// A small picture or video of what a generation is going to make, made anew
// after each of its steps by a tiny decoder of the model's latents (taeh3). It
// computes on the CPU, which the denoiser leaves idle, so that the GPU goes on
// with the next step at once.
class Preview final {
public:
  // Hears of each preview's file, a .png or an .mp4 as the output is, which
  // stays until the next one is there or this ends. It is called on another
  // thread than update()'s.
  using Take = std::function<void(const std::filesystem::path &file)>;
  Preview(const model::SafetensorsCheckpoint &checkpoint, const Request &request, Take take);
  ~Preview();
  Preview(const Preview &) = delete;
  Preview &operator=(const Preview &) = delete;

  // Starts on the preview of a normalized latent, [kLatentChannels][frames]
  // [height / 16][width / 16] of the request's size, unless the one before is
  // still being made. One that fails is told of on stderr, and is none.
  void update(std::vector<float> latent);

private:
  class Decoder;
  void make(std::span<const float> latent);

  std::unique_ptr<const Decoder> decoder_;
  std::filesystem::path directory_, extension_, file_;
  Take take_;
  uint32_t frames_, made_ = 0;  // latent frames, and previews
  std::atomic<bool> ended_{false};
  std::future<void> making_;
};

} // namespace splash::diffusion

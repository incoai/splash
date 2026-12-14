#pragma once

// The prompt's text encoding (SGLang Diffusion's TextEncodingStage): Qwen3-VL-32B's prefill through decoder layer 50
// (video/model/TextEncoder.hpp), whose hidden states condition the DiT.
#include "video/model/FastH3.hpp"
#include "video/model/OriginalWeights.hpp"
#include "video/model/TextEncoder.hpp"
#include "video/pipeline/PipelineStage.hpp"

#include "StderrLine.hpp"

#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <vector>

namespace splash::video {

class TextEncodingStage final : public PipelineStage {
public:
  // directory: the encoder's checkpoint, its config.json and shards. weights, when given: the converted weights'
  // root, whose DiT's recipe (dit-<name>.original/recipe.json, video/model/OriginalWeights.hpp) may name another
  // encoder folder of the model root ("text_encoder"), which then encodes that DiT's requests (its vision tower read
  // from `directory`); the folder is planned on its first request and kept.
  TextEncodingStage(metal::MetalBackend &backend, const std::filesystem::path &directory,
                    std::filesystem::path weights = {})
      : backend_(backend), directory_(directory), weights_(std::move(weights)), encoder_(backend, directory) {}

  [[nodiscard]] wire::VideoPhase phase() const override { return wire::VideoPhase::Encode; }
  // A presentation with vision blocks (the server's for a clip from keyframes: model::TextEncoder::encode) encodes
  // the keyframes' images in its blocks' order, the first frame's and then the last frame's, on the canvas as the
  // VAE encoder takes them; its vision rows are tagged 0 for the DiT (batch.textTags). A Ref2VA presentation's blocks
  // take the references' images and video frame pairs (model::referenceVisionImages), in presentation order.
  void forward(VideoBatch &batch, StageEvents &) override {
    const auto blocks = model::TextEncoder::visionBlocks(batch.promptTokens);
    std::vector<model::TextEncoder::Image> images;
    if (!batch.references.empty())
      images = model::referenceVisionImages(batch.requestReferences());
    else if (!blocks.empty())
      for (const std::vector<uint8_t> *frame : {&batch.firstFrame, &batch.lastFrame})
        if (!frame->empty())
          images.push_back({frame->data(), static_cast<uint32_t>(batch.options.width),
                            static_cast<uint32_t>(batch.options.height)});
    model::TextEncoder &encoder = encoderFor(batch.options.dit);
    batch.hidden = encoder.encode(batch.promptTokens, images);
    batch.textTags = blocks.empty() ? std::vector<uint8_t>{} : model::TextEncoder::tags(batch.promptTokens);
    if (!blocks.empty()) {
      const auto &v = encoder.lastVision();
      splash::logLine(std::format("H3 encode vision: {} images, {} rows, tower {:.2f}s (weights {:.2f}s), tower peak "
                                  "{:.0f} MB above the encode's start",
                                  v.images, v.rows, v.seconds, v.loadSeconds, v.peakBytes / 1048576.0));
    }
  }

private:
  model::TextEncoder &encoderFor(const std::string &dit) {
    if (weights_.empty()) return encoder_;
    const std::optional<model::OriginalRecipe> recipe = model::originalRecipe(weights_ / model::ditDirectory(dit));
    if (!recipe || !recipe->textEncoder) return encoder_;
    std::unique_ptr<model::TextEncoder> &other = others_[*recipe->textEncoder];
    if (!other) {
      const std::filesystem::path folder = directory_.parent_path() / *recipe->textEncoder;
      other = std::make_unique<model::TextEncoder>(backend_, folder, directory_);
      splash::logLine(std::format("H3 text encoder {} for DiT {}", folder.string(), dit));
    }
    return *other;
  }

  metal::MetalBackend &backend_;
  const std::filesystem::path directory_, weights_;
  model::TextEncoder encoder_;
  std::map<std::string, std::unique_ptr<model::TextEncoder>> others_;
};

} // namespace splash::video

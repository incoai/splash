#include "diffusion/PixelTransformer.hpp"

#include "diffusion/LatentStatistics.hpp"
#include "diffusion/StoredWeights.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace splash::diffusion {
namespace {

constexpr uint32_t kHeadSize = 64;
constexpr uint32_t kPatchValues = 3 * kPatch * kPatch;  // in one frame
// The rotary frequencies of an axis. The first turns once over half its length.
constexpr uint32_t kFrequencies = 8;
constexpr double kRotaryBase = 100.0;

uint32_t extent(const model::SafetensorsCheckpoint &checkpoint, const std::string &tensor, size_t axis) {
  return static_cast<uint32_t>(checkpoint.require(tensor).shape.at(axis));
}

BlockShape blockShape(const model::SafetensorsCheckpoint &checkpoint, const std::string &blocks, uint32_t axes) {
  const uint32_t hidden = extent(checkpoint, "decoder.x_embedder.weight", 0), heads = hidden / kHeadSize;
  return {.hidden = hidden,
          .feedForward = extent(checkpoint, blocks + "0.ff.w2.weight", 1),
          .queryHeads = heads,
          .keyHeads = heads,
          .headSize = kHeadSize,
          .rotary = axes * kFrequencies * 2};
}

std::vector<BlockSource> blockSources(const model::SafetensorsCheckpoint &checkpoint, const std::string &blocks,
                                      const BlockShape &shape) {
  std::vector<BlockSource> sources;
  const auto next = [&] { return blocks + std::to_string(sources.size()) + "."; };
  for (std::string block = next(); checkpoint.find(block + "norm1.weight"); block = next()) {
    // The checkpoint holds each head's query, key and value one after another.
    ProjectionSource heads;
    for (uint32_t part = 0; part < 3; ++part)
      for (uint32_t head = 0; head < shape.queryHeads; ++head)
        heads.push_back({block + "attn.to_qkv", (head * 3 + part) * kHeadSize, kHeadSize});
    sources.push_back({.attentionNorm = block + "norm1.weight",
                       .feedForwardNorm = block + "norm2.weight",
                       .queryNorm = {},
                       .keyNorm = {},
                       .heads = std::move(heads),
                       .attention = {{block + "attn.to_out", 0, shape.hidden}},
                       .gate = {{block + "ff.w1", 0, 2 * shape.feedForward}},
                       .feedForward = {{block + "ff.w2", 0, shape.hidden}}});
  }
  return sources;
}

// Makes the map that of x (x) scale + shift.
void scaleInputs(AffineMap &map, std::span<const float> scale, std::span<const float> shift) {
  std::vector<float> bias(map.outputs());
  map.apply(shift.data(), 1, bias.data());
  map.bias = std::move(bias);
  for (size_t output = 0; output < map.outputs(); ++output)
    for (size_t input = 0; input < scale.size(); ++input) map.weights[output * scale.size() + input] *= scale[input];
}

} // namespace

uint32_t patchFrames(const model::SafetensorsCheckpoint &checkpoint) {
  return extent(checkpoint, "decoder.proj_out.weight", 0) / kPatchValues;
}

PixelTransformer::PixelTransformer(metal::MetalBackend &backend, model::SsdReaders &readers,
                                   std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint,
                                   const std::string &blocks)
    : backend_(&backend), readers_(&readers), checkpoint_(checkpoint),
      patchFrames_(diffusion::patchFrames(*checkpoint)), axes_(patchFrames_ > 1 ? 3 : 2),
      shape_(blockShape(*checkpoint, blocks, axes_)), sources_(blockSources(*checkpoint, blocks, shape_)) {
  // p-h3-image's has the names and the patches of a picture's, but tokens with a place in time.
  if (axes_ == 2 && checkpoint->require("post_quant_conv.weight").shape.size() > 4)
    throw std::runtime_error("the pixel decoder is one of pictures as frames of a video, which is not supported");
  const uint32_t hidden = shape_.hidden;
  for (uint32_t block = 0; block < sources_.size(); ++block) {
    const auto scales = [&](const char *name) {
      return loadTensor(*checkpoint, blocks + std::to_string(block) + name, {hidden}).values;
    };
    layerScales_.push_back(gateModulation(backend, scales(".scale1"), scales(".scale2")));
  }

  embedding_ = loadMap(*checkpoint, "decoder.x_embedder", hidden, kLatentChannels)
                   .after(loadMap(*checkpoint, "post_quant_conv", kLatentChannels, kLatentChannels));
  scaleInputs(embedding_, kLatentDeviations, kLatentMeans);

  head_ = loadMap(*checkpoint, "decoder.proj_out", patchFrames_ * kPatchValues, hidden);
  scaleInputs(head_, loadTensor(*checkpoint, "decoder.norm_out.weight", {hidden}).values,
              loadTensor(*checkpoint, "decoder.norm_out.bias", {hidden}).values);
  for (size_t output = 0; output < head_.outputs(); ++output) {
    const size_t color = output / (head_.outputs() / 3);
    const float scale = 255.0f * kPixelDeviations[color];
    for (uint32_t input = 0; input < hidden; ++input) head_.weights[output * hidden + input] *= scale;
    head_.bias[output] = head_.bias[output] * scale + 255.0f * kPixelMeans[color];
  }

  globals_ = loadTensor(*checkpoint, "decoder.register_tokens", {1, 0, hidden}).values;
  globals_.resize(globals_.size() + hidden);
}

void PixelTransformer::embed(std::span<const float> places, float *rows) const {
  const size_t tokens = places.size() / kLatentChannels;
  embedding_.apply(places.data(), tokens, rows);
  std::ranges::copy(globals_, rows + tokens * shape_.hidden);
}

BlockRows PixelTransformer::rowsAt(std::span<const Position> positions) const {
  std::array<float, kFrequencies> axis;
  for (uint32_t i = 0; i < kFrequencies; ++i)
    axis[i] = static_cast<float>(2.0 * std::numbers::pi * std::pow(kRotaryBase, -double(i) / kFrequencies));
  const std::span<const float> time = std::span(axis).first(axes_ == 3 ? kFrequencies : 0);
  const auto allocate = [&](uint64_t rowBytes, const char *label) {
    return backend_->allocateBuffer(positions.size() * rowBytes, metal::BufferStorage::Shared, label);
  };
  const BlockRows rows{.rows = static_cast<uint32_t>(positions.size()),
                       .residual = {},
                       .classes = allocate(sizeof(RowClass), "pixel row classes"),
                       .angles = allocate(shape_.rotary * sizeof(float), "pixel row angles")};
  std::memset(rows.classes.contents(), 0, rows.classes.sizeBytes());
  writeRotary(positions, {time, axis, axis},
              {static_cast<float *>(rows.angles.contents()), positions.size() * shape_.rotary});
  return rows;
}

BlockStack PixelTransformer::blocks() const {
  return BlockStack(*backend_, *readers_, checkpoint_, sources_);
}

void PixelTransformer::finish(const float *rows, uint32_t count, float *patches) const {
  head_.applyNormalized(rows, count, shape_.epsilon, true, patches);
}

} // namespace splash::diffusion

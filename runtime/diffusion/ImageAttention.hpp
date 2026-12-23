#pragma once

#include "diffusion/Convolution.hpp"
#include "diffusion/Weights.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <cstdint>
#include <string>

namespace splash::diffusion {

// The modules of an image's attention: what normalizes its places, by their size
// or in groups of channels, and its projections.
struct ImageAttentionSource final {
  Norm::Kind kind = Norm::Kind::Pixels;
  std::string norm;
  OutputRange queries, keys, values, output;
};

// The attention of an image's places over one another, in one head of all its
// channels:
//   x += out(softmax(q k^T / sqrt(channels)) v), [q | k | v] = in(norm(x))
// A head so wide has its scores computed once and kept, for a part of the
// places at a time, where those of narrow heads never leave the registers
// (diffusion/Attention.hpp).
class ImageAttention final {
public:
  ImageAttention() = default;
  ImageAttention(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
                 const ImageAttentionSource &source);

  // Of an image, fp32 [place][channel], which has statistics if its groups are
  // normalized: its places' queries, keys and values, for each part of them to
  // attend by.
  struct Rows final {
    Images image;
    uint32_t places = 0;
    metal::MetalBuffer classes, queries, keys, values;
    metal::MetalBuffer scores, shares, attended;  // of a part
  };
  [[nodiscard]] static uint32_t parts(uint32_t places) noexcept;
  [[nodiscard]] Rows addRows(metal::CommandGraph &graph, const Images &image, uint32_t places) const;
  // Updates the places of a part, which nothing else of it reads.
  void addPart(metal::CommandGraph &graph, const Rows &rows, uint32_t part) const;
  // All at once.
  void add(metal::CommandGraph &graph, const Images &image, uint32_t places) const;

private:
  metal::MetalBackend *backend_ = nullptr;
  uint32_t channels_ = 0;
  Norm groups_;                           // of groups
  metal::MetalBuffer sizes_, modulation_;  // the scale of a norm by size, and a table that changes nothing
  ProjectionWeights queries_, keys_, output_;
  metal::MetalBuffer values_;  // the weights, whose bias `output_` has taken
};

// What a picture codec's smallest images go through.
struct ImageMiddle final {
  ResidualBlock before;
  ImageAttention attention;
  ResidualBlock after;
};

} // namespace splash::diffusion

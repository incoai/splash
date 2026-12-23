#pragma once

#include "diffusion/Rotary.hpp"
#include "diffusion/SparseAttention.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
class SafetensorsCheckpoint;
}

namespace splash::diffusion {

// Rows of a sequence that follow one another and start from one layer.
struct Stretch final {
  enum class Of : uint8_t { Text, Given, Output, Filler };
  // The modalities that a model may tell apart.
  enum class Kind : uint8_t { Visual, Text, Audio };

  Of of = Of::Output;
  uint32_t rows = 0;
  Kind kind = Kind::Visual;
  // The rows are at the step's noise level, but at this one at the most.
  float most = 1.0f;
  // What the layer takes for each row, of text and of what is given. They stay
  // where they are, in memory of the sequence (Sequence::made) or of others.
  std::span<const float> values{};
  std::string filler{};  // the checkpoint's tensor that each row of Of::Filler is
};

// A ControlNet (diffusion/ControlNet.hpp) that the steps of a sequence go by.
struct Control final {
  std::shared_ptr<const model::SafetensorsCheckpoint> net;
  float strength = 1.0f;  // of all that it adds
  // The denoiser's blocks, of its last list, after which the net's add to its rows,
  // one after another. Those of its blocks that have none do not run.
  std::vector<uint32_t> after;
  // What the net's input layer takes for each row of the output's picture or video:
  // the latent of what to go by, and what else its channels hold. They stay where
  // they are, as a stretch's do.
  std::span<const float> values{};
};

// The rows that a denoiser's blocks run over, and the place of each: all that a
// step computes with but for the output's own values and its noise levels.
struct Sequence {
  std::vector<Stretch> stretches;
  std::vector<Position> positions;
  // The output's video, if its rows may attend sparsely at a step: the last ones.
  std::optional<VideoRows> video{};
  std::vector<Control> controls{};
  std::vector<std::vector<float>> made;

  // The rows of all stretches of a kind, and before the first of them.
  [[nodiscard]] uint32_t rows(Stretch::Of of) const noexcept {
    uint32_t count = 0;
    for (const Stretch &stretch : stretches) count += stretch.of == of ? stretch.rows : 0;
    return count;
  }
  [[nodiscard]] uint32_t before(Stretch::Of of) const noexcept {
    uint32_t count = 0;
    for (const Stretch &stretch : stretches) {
      if (stretch.of == of) break;
      count += stretch.rows;
    }
    return count;
  }
  // Has the stretch's values be `values`, which it keeps.
  void give(Stretch &stretch, std::vector<float> values) { stretch.values = made.emplace_back(std::move(values)); }
};

} // namespace splash::diffusion

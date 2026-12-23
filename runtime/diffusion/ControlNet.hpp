#pragma once

#include "diffusion/AffineMap.hpp"
#include "diffusion/Block.hpp"
#include "diffusion/BlockStack.hpp"
#include "diffusion/Sequence.hpp"
#include "diffusion/Weights.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace splash::diffusion {

// A ControlNet of the Fun kind: blocks of a denoiser's own kind, in a file of their
// own, over rows of their own. These start from the denoiser's as they enter its
// blocks and from the rows of a picture or video to go by (Control). What a layer
// makes of them after a block (BlockWeights::after) is added to the denoiser's rows
// after one of its blocks. The places of the rows and what the denoiser knows of a
// noise level are its own.
struct ControlNet final {
  std::vector<BlockSource> sources;
  uint32_t first = 0;  // of its blocks in the denoiser's stack
};

// Writes the rows that a ControlNet's start from: the denoiser's `own`, and what its
// input layers make of the rows that it goes by.
void startBeside(const AffineMap &in, std::span<const float> values, std::span<const float> own, std::span<float> to);
// The same of rows that go by nothing, of which the layers make `row` each.
void startBeside(std::span<const float> row, std::span<const float> own, std::span<float> to);

// The rows of a ControlNet beside those of a sequence that goes by it.
struct ControlRows final {
  std::vector<float> values;    // what the output's go by
  AffineMap in;                 // of a row of that
  metal::MetalBuffer strength;  // the gates of what its blocks add
  BlockRows rows;

  // Writes these rows, or those of them that go by `values`, beside the denoiser's.
  void start(std::span<const float> own, std::span<float> to) const { startBeside(in, values, own, to); }
  // Encodes one of its blocks over `rows`, which are these or others beside them, and the
  // layer after it, which adds to the denoiser's rows `to`. `classes`: which of the
  // gates each row has, if not those of its noise level.
  void add(metal::CommandGraph &graph, const Block &block, const BlockWeights &weights,
           const metal::MetalBuffer &modulation, const BlockRows &rows, const metal::MetalBuffer &to,
           const metal::MetalBuffer &classes = {}, const KeyRuns &runs = {}) const;
};

// Those at the places and in the classes of `own`, by `in` from what the output goes
// by. `classes`: how many of these there are to tell apart, of which the first alone
// gets what the net adds.
[[nodiscard]] ControlRows controlRows(metal::MetalBackend &backend, const Control &control, AffineMap in,
                                      const BlockRows &own, uint32_t classes = 1);
// Refuses rows to go by that are not as many as the output's picture or video has, of
// `width` values each.
void requireRows(const Control &control, uint32_t rows, size_t width);

// Which blocks run in a step, one after another: the denoiser's own, and after each
// those that add to its rows there.
class ControlOrder final {
public:
  // One of the denoiser's blocks, or of a ControlNet's.
  struct Turn final {
    static constexpr uint32_t kOwn = UINT32_MAX;
    uint32_t net = kOwn, block = 0;
    [[nodiscard]] bool own() const noexcept { return net == kOwn; }
  };
  ControlOrder() = default;
  // `first`: of a net's blocks in the stack; `after`: after which of the denoiser's
  // `own` blocks each of them runs. Throws std::invalid_argument for one that is not
  // there or comes before the one ahead of it.
  struct Net final {
    uint32_t first = 0;
    std::vector<uint32_t> after{};
  };
  ControlOrder(uint32_t own, std::span<const Net> nets);

  [[nodiscard]] uint32_t blocks() const noexcept { return static_cast<uint32_t>(turns_.size()); }
  [[nodiscard]] const Turn &at(uint32_t place) const { return turns_.at(place); }
  // As the stack takes it. It needs this order.
  [[nodiscard]] BlockStack::Part all() const noexcept { return {.order = indices_}; }

private:
  std::vector<Turn> turns_;
  std::vector<uint32_t> indices_;
};

} // namespace splash::diffusion

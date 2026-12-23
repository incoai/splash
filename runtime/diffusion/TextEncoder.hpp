#pragma once

#include "diffusion/Adapter.hpp"
#include "diffusion/Block.hpp"
#include "diffusion/BlockStack.hpp"
#include "diffusion/Request.hpp"
#include "diffusion/Rotary.hpp"
#include "diffusion/Weights.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SsdReaders.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace splash::diffusion {

class PictureTower;

// A text as the rows that go into the first layer: the embeddings of its tokens,
// and what a vision tower makes of the pictures it shows.
struct TextRows final {
  std::span<const float> values;        // [row][hidden]
  std::span<const Position> positions;  // each row's time, and its row and column in a picture
  std::span<const uint32_t> shown{};    // the rows that show pictures
  std::span<const float> features{};    // what these gain after each of the first layers, [layer][of shown][hidden]
};

// Qwen3-VL, or Qwen3, whose checkpoint holds no vision tower. Its hidden states
// after some of its layers, before any final norm, condition the denoiser. It
// rounds no activations to int8, whatever its weights.
class TextEncoder final {
public:
  TextEncoder(metal::MetalBackend &backend, model::SsdReaders &readers,
              std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint);

  // The layers that the checkpoint holds.
  [[nodiscard]] uint32_t layers() const noexcept { return static_cast<uint32_t>(sources_.size()); }
  // The modules that LoRAs may change: the layers' projections.
  [[nodiscard]] std::vector<std::string> updatable() const;
  // What LoRAs change in them (loadAdapters), none for no files.
  [[nodiscard]] std::vector<BlockAdapters> updatesBy(std::span<const AdapterFile> files) const;

  // The states of a text after so many of the layers each, in ascending order,
  // or after all for none (Denoiser::textLayers). It runs no layer past the last.

  // Of a prompt whose runs of kPictureToken stand for `pictures`, in order, each
  // of one frame or of a video's next two: fp32 [token][of `layers`][hidden].
  // The vision tower is in memory only while it runs, before the layers.
  [[nodiscard]] metal::MetalBuffer encode(std::span<const uint32_t> tokens, std::span<const Picture> pictures,
                                          std::span<const uint32_t> layers, const Progress &progress);
  // What the tower makes of one of these pictures, for the rows of a text: fp32
  // [1 + kGains][token][hidden], its tokens' rows and what they gain after each of
  // the first layers. `finished` hears of the tower's blocks, of so many. The tower
  // stays in memory for the next picture, until a text comes.
  static constexpr uint32_t kGains = 3;
  [[nodiscard]] metal::MetalBuffer see(const Picture &picture,
                                       const std::function<void(uint32_t done, uint32_t total)> &finished);
  // Of rows: fp32 [of `layers`][row][hidden]; 0 layers leave them as they are.
  // `finished`: BlockStack::run's. What another program gave of the weights stays for
  // the next text (BlockStack).
  [[nodiscard]] metal::MetalBuffer encode(const TextRows &text, std::span<const uint32_t> layers,
                                          std::span<const BlockAdapters> adapters,
                                          const BlockStack::Finished &finished);

  // Gives back `bytes` of the tower's and the layers' memory or more, if it holds as
  // many, and returns how much. They come again with the next picture or text.
  uint64_t giveBack(uint64_t bytes);

private:
  // Has a prompt's reads go through the file cache where that can hold the file.
  void chooseReads() const;
  // `layers` once they are checked, and all for none.
  [[nodiscard]] std::vector<uint32_t> taken(std::span<const uint32_t> layers) const;
  // The first `layers` layers.
  BlockStack &stackOf(uint32_t layers);
  // Runs the layers over the rows, which `gain` adds to after each of them. The
  // states of a row lie side by side (`byRow`), or those after a layer.
  using Gain = std::function<void(metal::CommandGraph &graph, uint32_t layer)>;
  [[nodiscard]] metal::MetalBuffer states(const BlockRows &rows, std::span<const uint32_t> taken, bool byRow,
                                          std::span<const BlockAdapters> adapters, const Gain &gain,
                                          const BlockStack::Finished &finished);

  metal::MetalBackend *backend_;
  model::SsdReaders *readers_;
  std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint_;
  BlockShape shape_;
  std::vector<BlockSource> sources_;
  std::unique_ptr<BlockStack> stack_;  // as many layers as the last text needed
  std::shared_ptr<PictureTower> tower_;
  metal::MetalBuffer modulation_;
};

} // namespace splash::diffusion

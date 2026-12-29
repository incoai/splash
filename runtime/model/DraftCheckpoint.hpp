#pragma once

#include "model/GgufImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"

#include <filesystem>
#include <memory>
#include <vector>

namespace splash::model {

struct DFlashDraftLayout;

// Loads a DFlash2 checkpoint (config.json and safetensors) as the draft's block
// images: projections become af4g64 planes, fractional_q4 ones Q4_K.
class DraftCheckpointLoader final {
public:
  DraftCheckpointLoader(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &directory,
                        const DFlashDraftLayout &layout);
  DraftCheckpointLoader(const DraftCheckpointLoader &) = delete;
  DraftCheckpointLoader &operator=(const DraftCheckpointLoader &) = delete;

  // Context images load prompt chunks; proposal images load only DFlashDraftWeights.
  [[nodiscard]] WeightFile layerContext(uint32_t layer);
  [[nodiscard]] WeightFile modelContext();
  [[nodiscard]] WeightFile layerProposal(uint32_t layer);
  [[nodiscard]] WeightFile modelProposal();
  // Whether proposal.bin contains kDraftMaskEmbedding after the selector codebooks.
  [[nodiscard]] bool hasMaskEmbedding() const noexcept;

private:
  struct Planned {
    explicit Planned(const std::filesystem::path &directory) : checkpoint(directory) {}
    SafetensorsCheckpoint checkpoint;
    std::vector<gguf::Image> images; // planDraftImages()
  };
  [[nodiscard]] WeightFile open(size_t index);
  [[nodiscard]] size_t layerIndex(uint32_t layer) const;

  metal::MetalBackend &backend_;
  WeightImages &images_;
  std::shared_ptr<Planned> planned_;
};

// The BF16 [hidden] embedding of the mask token, optional, in a safetensors
// file of its own.
inline constexpr std::string_view kDraftMaskEmbedding = "mask_embedding";

// Context images are layer-N.bin files followed by model.bin; proposal images follow the same pattern. The checkpoint
// must outlive images that read its tensors.
[[nodiscard]] std::vector<gguf::Image> planDraftImages(const SafetensorsCheckpoint &checkpoint,
                                                       const DFlashDraftLayout &layout);

[[nodiscard]] uint64_t draftImageBytes(const std::filesystem::path &directory, const DFlashDraftLayout &layout);

} // namespace splash::model

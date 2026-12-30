#pragma once

#include "model/ModelDescriptor.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

#include <filesystem>
#include <memory>
#include <vector>

namespace splash::model {

// Plans the vision tower's image from a safetensors checkpoint or a GGUF mmproj. Construction reads headers alone
// (SourceContents::Headers); values are converted only when the image is written.
class VisionLoader final {
public:
  VisionLoader(const std::filesystem::path &directory, VisionSource source, const ops::VisionLayout &layout,
               SourceContents contents = SourceContents::Files);
  ~VisionLoader();
  VisionLoader(const VisionLoader &) = delete;
  VisionLoader &operator=(const VisionLoader &) = delete;

  [[nodiscard]] const ops::VisionLayout &layout() const noexcept;
  [[nodiscard]] const vision::Plan &imagePlan() const noexcept;
  [[nodiscard]] ImagePlan image() const;
  // Stream only Muse Glimmer mmproj towers whose blocks have equal size; other towers stay resident.
  [[nodiscard]] std::shared_ptr<const ops::VisionStream> stream() const;
  // Writes the image once into memory it frees, so that what preparation refuses is refused at installation.
  void check() const;

private:
  struct Planned;
  std::shared_ptr<const Planned> planned_;
};

struct VisionTowerWeights final {
  ops::VisionWeights tensors;
  std::vector<WeightFileRecord> files;
  uint64_t actualAllocatedBytes = 0;
};

[[nodiscard]] VisionTowerWeights loadVisionTowerWeights(metal::MetalBackend &backend, WeightImages &images,
                                                        const VisionLoader &source, bool deferred = false);
// The stream holds no weights in memory; its rows match those written by loadVisionTowerWeights().
[[nodiscard]] VisionTowerWeights streamVisionTowerWeights(std::shared_ptr<const ops::VisionStream> stream,
                                                          const WeightImages &images, const VisionLoader &source);

// Throws unless a vision/model.bin can hold the layout.
void requireVisionLayout(const ops::VisionLayout &layout);

} // namespace splash::model

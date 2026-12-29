#pragma once

// Loads a safetensors target: its block images are written into memory and read by QwenTargetLoader.

#include "model/QwenHybridLayout.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/TargetImages.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace splash::model {

// How a family's checkpoints plan: layer images first, `layerImages` of them.
struct SafetensorsTargetPlan final {
  struct Images final {
    std::vector<gguf::Image> images;
    bool float32Norms = true;
  };
  uint32_t layerImages = 0;
  std::function<Images(const SafetensorsCheckpoint &, gguf::PlanOptions)> images;
};
// A family that plans its own images declares its overload beside its layout.
template <class Layout> [[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const Layout &layout) {
  return {layout.layers,
          [layout](const SafetensorsCheckpoint &checkpoint, gguf::PlanOptions options) {
            const safetensors::NormStorage norms = safetensors::normStorage(checkpoint, layout);
            return SafetensorsTargetPlan::Images{safetensors::planImages(checkpoint, layout, norms, options),
                                                 safetensors::float32Norms(norms, layout)};
          }};
}

template <class Layout>
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const Layout &layout,
                                                         const std::vector<gguf::IntegerScheme> &schemes) {
  SafetensorsTargetPlan plan = safetensorsTargetPlan(layout);
  if (!schemes.empty())
    plan.images = [images = std::move(plan.images), schemes](const SafetensorsCheckpoint &checkpoint,
                                                            gguf::PlanOptions options) {
      options.integerSchemes = schemes;
      return images(checkpoint, options);
    };
  return plan;
}

// The images under the two --weights modes, from the headers alone.
[[nodiscard]] inline gguf::WeightModes weightModes(const SafetensorsTargetPlan &plan,
                                                   const SafetensorsCheckpoint &checkpoint) {
  return gguf::weightModes([&](const gguf::PlanOptions &options) { return plan.images(checkpoint, options).images; },
                           plan.layerImages + 2);
}

class SafetensorsTargetLoader final : public TargetImages {
public:
  // Plans every image once. The table streams when table.cacheBytes is set, the routed experts when experts.memoryBytes
  // is.
  SafetensorsTargetLoader(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &directory,
                          const SafetensorsTargetPlan &plan, SparseRowStoreOptions table = {},
                          ExpertStoreOptions experts = {}, gguf::Float16Weights weights = gguf::Float16Weights::Published,
                          const OqhManifest &oqh = {}, bool fitq = false);

  // None when the table loads.
  [[nodiscard]] std::optional<StreamedTable> streamTable() const;
  [[nodiscard]] const SafetensorsCheckpoint &checkpoint() const noexcept { return planned_->checkpoint; }
  [[nodiscard]] bool float32Norms() const noexcept { return float32Norms_; }

private:
  struct Planned {
    Planned(const std::filesystem::path &directory, const OqhManifest &oqh, bool fitq)
        : checkpoint(directory, SourceContents::Files, &oqh, fitq) {
      if (const auto *source = checkpoint.fitq()) source->verifyConfig(directory.parent_path() / "config.json");
    }
    SafetensorsCheckpoint checkpoint;
    std::vector<gguf::Image> images;
  };
  SafetensorsTargetLoader(metal::MetalBackend &backend, WeightImages &images, std::shared_ptr<Planned> planned,
                          const SafetensorsTargetPlan &plan, SparseRowStoreOptions table, ExpertStoreOptions experts,
                          gguf::Float16Weights weights);

  std::shared_ptr<Planned> planned_;
  bool float32Norms_ = false;
};

} // namespace splash::model

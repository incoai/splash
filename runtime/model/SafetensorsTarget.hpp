#pragma once

// Source adapter for a safetensors target (MLX's, Model Optimizer's or
// compressed-tensors'): its block images (model/SafetensorsImage.hpp) are
// written into memory, and QwenTargetLoader reads them as block-quantized
// weights (BlockTargetFormat).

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

// How a family's checkpoints plan (SafetensorsTargetLoader): its images, from
// a checkpoint with what streams, and whether they hold its norms as F32, its
// layer images first, `layerImages` of them, the first MoE layer's
// `firstMoeLayer`.
struct SafetensorsTargetPlan final {
  struct Images final {
    std::vector<gguf::Image> images;
    bool float32Norms = true;
  };
  uint32_t layerImages = 0;
  uint32_t firstMoeLayer = 0;
  std::function<Images(const SafetensorsCheckpoint &, gguf::PlanOptions)> images;
  // The tokens whose rows alone its head image holds
  // (gguf::PlanOptions::headRows), which a load sets; empty for every token.
  std::vector<uint32_t> headRows{};
};
// A family whose checkpoints safetensors::planImages plans, an image a layer,
// its norms as its checkpoint stores them (safetensors::normStorage); a
// family that plans its own declares its overload beside its layout.
template <class Layout> [[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const Layout &layout) {
  return {layout.layers, layout.leadingDenseLayers,
          [layout](const SafetensorsCheckpoint &checkpoint, gguf::PlanOptions options) {
            const safetensors::NormStorage norms = safetensors::normStorage(checkpoint, layout);
            return SafetensorsTargetPlan::Images{safetensors::planImages(checkpoint, layout, norms, options),
                                                 safetensors::float32Norms(norms, layout)};
          }};
}

// Carry the same declared integer packings into both header plans, every
// sizing pass and the load, including families with their own image plan.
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

// The images of `checkpoint` under the two --weights modes
// (gguf::weightModes), from its headers alone: what the app offers the
// option by (model-check).
[[nodiscard]] inline gguf::WeightModes weightModes(const SafetensorsTargetPlan &plan,
                                                   const SafetensorsCheckpoint &checkpoint) {
  return gguf::weightModes([&](const gguf::PlanOptions &options) { return plan.images(checkpoint, options).images; },
                           plan.layerImages + 2);
}

class SafetensorsTargetLoader final : public TargetImages {
public:
  // Plans every image of the checkpoint in directory once, as its family's
  // `plan` does. With a table store (table.cacheBytes), the rows of a table
  // the family adds stream through it (streamTable()) instead of loading
  // (table()). With expert memory (experts.memoryBytes), a MoE target's
  // routed experts stream (streamedExperts()) instead of loading with their
  // layers. 16-bit projections load as `weights` says (gguf::float16Planes).
  SafetensorsTargetLoader(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &directory,
                          const SafetensorsTargetPlan &plan, SparseRowStoreOptions table = {},
                          ExpertStoreOptions experts = {}, gguf::Float16Weights weights = gguf::Float16Weights::Published,
                          const OqhManifest &oqh = {});

  // The streamed table, its store reading the table's native rows from the
  // checkpoint's open files (readRepackRows over its shards); none when the
  // table loads.
  [[nodiscard]] std::optional<StreamedTable> streamTable() const;
  // The checkpoint, for what a family reads beside its images (Flash-Next's
  // PLE hash).
  [[nodiscard]] const SafetensorsCheckpoint &checkpoint() const noexcept { return planned_->checkpoint; }
  // Whether its images hold F32 norms (safetensors::float32Norms).
  [[nodiscard]] bool float32Norms() const noexcept { return float32Norms_; }
  // The tokens of its head image's rows (SafetensorsTargetPlan::headRows).
  [[nodiscard]] std::span<const uint32_t> headRows() const noexcept { return headRows_; }

private:
  // The checkpoint and its images, which their writers share.
  struct Planned {
    Planned(const std::filesystem::path &directory, const OqhManifest &oqh)
        : checkpoint(directory, SourceContents::Files, &oqh) {}
    SafetensorsCheckpoint checkpoint;
    std::vector<gguf::Image> images;
  };
  SafetensorsTargetLoader(metal::MetalBackend &backend, WeightImages &images, std::shared_ptr<Planned> planned,
                          const SafetensorsTargetPlan &plan, SparseRowStoreOptions table, ExpertStoreOptions experts,
                          gguf::Float16Weights weights);

  std::shared_ptr<Planned> planned_;
  bool float32Norms_ = false;
  std::vector<uint32_t> headRows_;
};

} // namespace splash::model

#pragma once

// Source adapter for a Qwen GGUF.

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "model/ExpertStore.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/QwenHybridLayout.hpp"
#include "model/TargetImages.hpp"

namespace splash::model {

// The one GGUF of a target directory, or every part of a split one
// (NAME-0000K-of-0000N.gguf, K = 1..N) in split order.
[[nodiscard]] std::vector<std::filesystem::path> findTargetGgufs(const std::filesystem::path &directory);

// The images, from a GGUF's metadata with what streams: the layers' first.
struct GgufTargetPlan final {
  uint32_t layerImages = 0;
  uint32_t firstMoeLayer = 0;
  std::function<std::vector<gguf::Image>(const GgufFile &, gguf::PlanOptions)> images;
};
// For families gguf::planImages plans; a family that plans its own declares an overload beside its layout.
template <class Layout> [[nodiscard]] GgufTargetPlan ggufTargetPlan(const Layout &layout) {
  return {layout.layers, layout.leadingDenseLayers, [layout](const GgufFile &file, gguf::PlanOptions options) {
            return gguf::planImages(file, Layout::ggufArchitecture, layout, options);
          }};
}

class GgufTargetLoader final : public TargetImages {
public:
  // table.cacheBytes streams the table's rows (streamTable()); experts.memoryBytes streams a MoE
  // target's routed experts (streamedExperts()).
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                   const std::vector<std::filesystem::path> &paths, const GgufTargetPlan &plan,
                   SparseRowStoreOptions table = {}, ExpertStoreOptions experts = {},
                   gguf::Float16Weights weights = gguf::Float16Weights::Published);
  // For a draft of Hy4's (planHy4MtpImages): the images of `layers` layers, a head and an embedding, components of
  // `directory` of the model, all of which load.
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                   const std::vector<std::filesystem::path> &paths,
                   const std::function<std::vector<gguf::Image>(const GgufFile &, gguf::PlanOptions)> &plan,
                   uint32_t layers, gguf::Float16Weights weights, std::string directory);

  // None when the table loads.
  [[nodiscard]] std::optional<StreamedTable> streamTable() const;
  using TargetImages::tableOptions;
  [[nodiscard]] const GgufFile &file() const noexcept { return planned_->source.file(); }
  [[nodiscard]] const std::optional<GgufRotation> &rotation() const noexcept { return file().rotation(); }

private:
  struct Planned {
    explicit Planned(const std::vector<std::filesystem::path> &paths) : source(paths) {}
    OpenGguf source;
    std::vector<gguf::Image> images;
  };
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images, std::shared_ptr<Planned> planned,
                   const GgufTargetPlan &plan, SparseRowStoreOptions table, ExpertStoreOptions experts,
                   gguf::Float16Weights weights, std::string directory = "target/");

  std::shared_ptr<Planned> planned_;
};

} // namespace splash::model

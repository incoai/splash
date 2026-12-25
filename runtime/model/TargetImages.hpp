#pragma once

// What both loaders of a target (GgufTargetLoader, SafetensorsTargetLoader) share. Images are
// ordered: the layers', the head's, the embedding's, a table's.

#include "model/ExpertStore.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufPreparation.hpp"
#include "model/QwenHybridLayout.hpp"
#include "model/SparseRowStore.hpp"
#include "model/WeightImages.hpp"
#include "ops/KernelCalibration.hpp"

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {

class TargetImages {
public:
  // format is GGUF_FMT_*; `record` is the image's, so the weights' fingerprint is the same as when
  // the table loads.
  struct StreamedTable final {
    std::shared_ptr<SparseRowStore> store;
    uint32_t format = 0;
    WeightFileRecord record;
  };

  TargetImages(const TargetImages &) = delete;
  TargetImages &operator=(const TargetImages &) = delete;

  // Opens the head in split planes where the device has the matrix tile, which ranks it (ops::Linear::addRankedHead).
  void splitHead() {
    if (ops::KernelCalibration::of(backend_.capabilities()).matmulLanes == ops::MatmulLanes::Quads)
      gguf::splitHead((*images_)[layers_]);
  }

  [[nodiscard]] WeightFile layer(uint32_t index) {
    if (index >= layers_) throw WeightStoreError("target layer is out of range");
    return open(index);
  }
  [[nodiscard]] WeightFile head() { return open(layers_); }
  [[nodiscard]] WeightFile embedding() { return open(layers_ + 1); }
  // Refused when its rows stream.
  [[nodiscard]] WeightFile table() {
    const gguf::Image *plan = tablePlan();
    if (!plan) throw WeightStoreError("the target has no table");
    if (plan->streamedRows) throw WeightStoreError("the target's table streams");
    return open(layers_ + 2);
  }
  // A block per MoE layer, none for the leading dense layers.
  [[nodiscard]] bool streamsExperts() const noexcept { return experts_.memoryBytes != 0; }
  [[nodiscard]] const ExpertStoreOptions &expertStoreOptions() const noexcept { return experts_; }
  [[nodiscard]] StreamedBlocks streamedExperts() const {
    const std::span layers = std::span(*images_).first(layers_);
    return {gguf::streamedExperts(layers.subspan(firstMoeLayer_)), images_, {checkUnchanged_}};
  }

protected:
  // `images` is planned once constructed; `checkUnchanged` finds its sources unwritten since. It
  // begins with `layerImages` layer images. Their records are components of `directory` of the model.
  TargetImages(metal::MetalBackend &backend, WeightImages &images, std::shared_ptr<std::vector<gguf::Image>> planned,
               std::function<void()> checkUnchanged, uint32_t layerImages, uint32_t firstMoeLayer,
               SparseRowStoreOptions table, ExpertStoreOptions experts, gguf::Float16Weights weights,
               std::string directory = "target/")
      : backend_(backend), weightImages_(images), images_(std::move(planned)),
        checkUnchanged_(std::move(checkUnchanged)), layers_(layerImages), firstMoeLayer_(firstMoeLayer),
        table_(std::move(table)), experts_(experts), weights_(weights), directory_(std::move(directory)) {}
  ~TargetImages() = default;

  [[nodiscard]] gguf::PlanOptions planOptions() const noexcept {
    return {.streamExperts = experts_.memoryBytes != 0, .streamTable = table_.cacheBytes != 0, .weights = weights_};
  }
  // Null for a family without a table.
  [[nodiscard]] const gguf::Image *tablePlan() const noexcept {
    const size_t index = layers_ + 2;
    return index < images_->size() ? &(*images_)[index] : nullptr;
  }
  [[nodiscard]] const SparseRowStoreOptions &tableOptions() const noexcept { return table_; }
  // `planes`: every row is built from a quantized tensor's planes.
  [[nodiscard]] TableFileCache tableFileCache(bool planes) const {
    return tableFileCacheOf(table_.fileCache, planes, backend_.capabilities().physicalMemoryBytes);
  }
  [[nodiscard]] WeightFileRecord tableRecord(const gguf::Image &plan) const {
    return imageRecord(weightImages_, directory_, plan);
  }

private:
  [[nodiscard]] WeightFile open(size_t index) {
    return loadImage(backend_, weightImages_, directory_, {images_, &(*images_)[index]}, checkUnchanged_);
  }

  metal::MetalBackend &backend_;
  WeightImages &weightImages_;
  std::shared_ptr<std::vector<gguf::Image>> images_;
  std::function<void()> checkUnchanged_;
  uint32_t layers_ = 0, firstMoeLayer_ = 0;
  SparseRowStoreOptions table_;
  ExpertStoreOptions experts_;
  gguf::Float16Weights weights_;
  std::string directory_;
};

} // namespace splash::model

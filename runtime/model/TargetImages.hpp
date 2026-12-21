#pragma once

// What both sources' loaders of a target (GgufTargetLoader,
// SafetensorsTargetLoader) hold alike: the images they planned, each layer's
// then the head's, the embedding's and a table's, which they write into
// memory as a family reads them, and the routed experts' blocks when those
// stream. The loaders differ in their source, their planner and how a
// streamed table's rows are read.

#include "model/ExpertStore.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufPreparation.hpp"
#include "model/QwenHybridLayout.hpp"
#include "model/SparseRowStore.hpp"
#include "model/WeightImages.hpp"

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {

class TargetImages {
public:
  // A table whose rows stream from the source (a loader's streamTable()):
  // the store that reads them, their format (GGUF_FMT_*), and the record of
  // its image, which the weights' fingerprint takes as when the table loads,
  // as the rows gathered are the same.
  struct StreamedTable final {
    std::shared_ptr<SparseRowStore> store;
    uint32_t format = 0;
    WeightFileRecord record;
  };

  TargetImages(const TargetImages &) = delete;
  TargetImages &operator=(const TargetImages &) = delete;

  // Asks each image opened after it to hold its Q4_K metadata as one F32
  // scale and min term a block (WeightFile::uniformQ4K) where every
  // block_q4_K of the image repeats one 6-bit scale and one 6-bit min over
  // its eight sub-blocks; an image with a block that does not stays Q4_K as
  // written (loadImage). Only a family whose checkpoint stores one scale and
  // zero point a block asks: Muse Glimmer's packed INT4, and the Q4_K GGUF
  // its converter writes of it block for block (GgufPreparation.cpp
  // fractionalBlock). Another family's Q4_K gives each sub-block its own
  // scale and min, which the test would only refuse.
  void tryUniformQ4K() noexcept { uniformQ4K_ = true; }

  [[nodiscard]] WeightFile layer(uint32_t index) {
    if (index >= layers_) throw WeightStoreError("target layer is out of range");
    return open(index);
  }
  [[nodiscard]] WeightFile head() { return open(layers_); }
  [[nodiscard]] WeightFile embedding() { return open(layers_ + 1); }
  // The image of the table the family adds after the embedding (Qwen3.8-
  // Flash-Next's PLE n-gram table), refused when its rows stream.
  [[nodiscard]] WeightFile table() {
    const gguf::Image *plan = tablePlan();
    if (!plan) throw WeightStoreError("the target has no table");
    if (plan->streamedRows) throw WeightStoreError("the target's table streams");
    return open(layers_ + 2);
  }
  // Whether the routed experts stream, then the store's options and every
  // MoE layer's experts (a block each, those of the leading dense layers'
  // none), which read the source's open files.
  [[nodiscard]] bool streamsExperts() const noexcept { return experts_.memoryBytes != 0; }
  [[nodiscard]] const ExpertStoreOptions &expertStoreOptions() const noexcept { return experts_; }
  [[nodiscard]] StreamedBlocks streamedExperts() const {
    const std::span layers = std::span(*images_).first(layers_);
    return {gguf::streamedExperts(layers.subspan(firstMoeLayer_)), images_, {checkUnchanged_}};
  }

protected:
  // The images `images` points to, which the loader plans once constructed,
  // owned with the sources they read; `checkUnchanged` finds those sources
  // unwritten since they were planned. With a table store
  // (table.cacheBytes), the rows of a table the family adds stream instead
  // of loading; with expert memory (experts.memoryBytes), a MoE target's
  // routed experts. 16-bit projections load as `weights` says. The images
  // begin with `layerImages` layer images, the first MoE layer's
  // `firstMoeLayer`. Their records are components of `directory` of the
  // model (a Hy4 drafter's its own).
  TargetImages(metal::MetalBackend &backend, WeightImages &images, std::shared_ptr<std::vector<gguf::Image>> planned,
               std::function<void()> checkUnchanged, uint32_t layerImages, uint32_t firstMoeLayer,
               SparseRowStoreOptions table, ExpertStoreOptions experts, gguf::Float16Weights weights,
               std::string directory = "target/")
      : backend_(backend), weightImages_(images), images_(std::move(planned)),
        checkUnchanged_(std::move(checkUnchanged)), layers_(layerImages), firstMoeLayer_(firstMoeLayer),
        table_(std::move(table)), experts_(experts), weights_(weights), directory_(std::move(directory)) {}
  ~TargetImages() = default;

  // What the planner takes: whether experts and a table stream, and how
  // 16-bit projections load.
  [[nodiscard]] gguf::PlanOptions planOptions() const noexcept {
    return {.streamExperts = experts_.memoryBytes != 0, .streamTable = table_.cacheBytes != 0, .weights = weights_};
  }
  // The plan of the table's image, or null for a family without one.
  [[nodiscard]] const gguf::Image *tablePlan() const noexcept {
    const size_t index = layers_ + 2;
    return index < images_->size() ? &(*images_)[index] : nullptr;
  }
  [[nodiscard]] const SparseRowStoreOptions &tableOptions() const noexcept { return table_; }
  // How the streamed table's rows read as --ple-file-cache asks on this Mac
  // (tableFileCacheOf): `planes`, whether every row is built from a
  // quantized tensor's planes.
  [[nodiscard]] TableFileCache tableFileCache(bool planes) const {
    return tableFileCacheOf(table_.fileCache, planes, backend_.capabilities().physicalMemoryBytes);
  }
  // The record of a streamed table's image (StreamedTable::record).
  [[nodiscard]] WeightFileRecord tableRecord(const gguf::Image &plan) const {
    return imageRecord(weightImages_, directory_, plan);
  }

private:
  [[nodiscard]] WeightFile open(size_t index) {
    return loadImage(backend_, weightImages_, directory_, {images_, &(*images_)[index]}, checkUnchanged_, uniformQ4K_);
  }

  metal::MetalBackend &backend_;
  WeightImages &weightImages_;
  std::shared_ptr<std::vector<gguf::Image>> images_;
  std::function<void()> checkUnchanged_;
  bool uniformQ4K_ = false;
  uint32_t layers_ = 0, firstMoeLayer_ = 0;
  SparseRowStoreOptions table_;
  ExpertStoreOptions experts_;
  gguf::Float16Weights weights_;
  std::string directory_;
};

} // namespace splash::model

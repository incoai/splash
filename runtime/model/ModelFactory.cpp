#include "ModelFactory.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/ExpertStore.hpp"
#include "model/GgufTarget.hpp"
#include "model/LoopedQwen3_8Target.hpp"
#include "model/LoopedQwen4ExpTarget.hpp"
#include "model/QwenState.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/VisionLoader.hpp"

#include <sys/sysctl.h>

#include <array>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace splash::model {

void requireCompatibleModel(const LoadedModel &model) {
  if (!model.descriptor.valid() ||
      model.descriptor.draft != model.draft.layout ||
      !std::visit(
          [&](const auto &target) {
            return model.descriptor.target == TargetLayout{target.layout} &&
                   target.layout.vocabularySize ==
                       model.draft.layout.vocabularySize;
          },
          model.target)) {
    throw std::invalid_argument(
        "target and draft model interfaces are incompatible");
  }
}

std::unique_ptr<VisionLoader> planVisionLoader(const std::filesystem::path &root, const ModelDescriptor &descriptor) {
  if (descriptor.visionSource != VisionSource::Safetensors && descriptor.visionSource != VisionSource::Gguf)
    return nullptr;
  return std::make_unique<VisionLoader>(root / "vision", descriptor.visionSource, descriptor.vision);
}

VisionTowerWeights loadVisionWeights(metal::MetalBackend &backend, WeightImages &images,
                                     const VisionLoader *loader) {
  return loader ? loadVisionTowerWeights(backend, images, *loader) : VisionTowerWeights{};
}

namespace {

TargetWeights readTarget(metal::MetalBackend &backend, const Qwen3_8Layout &layout,
                         const QwenTargetFiles &files) {
  return loadQwen3_8Weights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const Qwen3_6MoeLayout &layout,
                         const QwenTargetFiles &files) {
  return loadQwen3_6MoeWeights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const FlintLayout &layout, const QwenTargetFiles &files) {
  return loadFlintWeights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const Inkling2LoopLayout &layout,
                         const QwenTargetFiles &files) {
  return loadInkling2LoopWeights(backend, layout, files);
}

// A family's target, and a looped Qwen4's with its adapter.
template <class Layout>
TargetWeights readTarget(metal::MetalBackend &backend, WeightImages &, const ModelDescriptor &, const Layout &layout,
                         const QwenTargetFiles &files) {
  return readTarget(backend, layout, files);
}
TargetWeights readTarget(metal::MetalBackend &backend, WeightImages &images, const ModelDescriptor &descriptor,
                         const Qwen4ExpLayout &layout, const QwenTargetFiles &files) {
  std::optional<Qwen4LoopFiles> adapter;
  if (descriptor.loopAdapter) adapter.emplace(backend, images, *descriptor.loopAdapter, layout);
  return loadQwen4ExpWeights(backend, layout, files, adapter ? &*adapter : nullptr);
}

} // namespace

SparseRowStoreOptions streamedTableRows(const Qwen3_8Layout &) { return {}; }

SparseRowStoreOptions streamedTableRows(const Qwen3_6MoeLayout &) { return {}; }

SparseRowStoreOptions streamedTableRows(const FlintLayout &) { return {}; }

StreamedParts StreamedParts::loaded(const LoadedModel &model, bool kv) noexcept {
  const SparseRowStore *table = model.streamedTable();
  return {.experts = model.expertStore() != nullptr, .tableRowBytes = table ? table->table().rowBytes : 0, .kv = kv};
}

namespace {

// The target of `descriptor` in `root`, its images loaded into `images` as
// `options` says.
TargetWeights loadTarget(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &root,
                         const ModelDescriptor &descriptor, const ModelLoadOptions &options) {
  // The weights that stream from their files read on the engine's readers.
  const ExpertStoreOptions experts{.memoryBytes = options.expertMemoryBytes,
                                   .floorBytes = options.expertFloorBytes,
                                   .floorShare = options.expertFloorShare,
                                   .readers = options.readers};
  return std::visit(
      [&](const auto &layout) -> TargetWeights {
        const std::filesystem::path directory = root / "target";
        // A streamed table's store: its memory and readers here, the rows a
        // step stages and prefetches from the family.
        SparseRowStoreOptions table = streamedTableRows(layout);
        table.cacheBytes = options.streamedTableBytes;
        table.readers = options.readers;
        table.fileCache = options.tableFileCache;
        switch (descriptor.targetSource) {
        case TargetSource::Safetensors: {
          SafetensorsTargetLoader loader(backend, images, directory, safetensorsTargetPlan(layout), table, experts,
                                         options.weights);
          return readTarget(backend, images, descriptor, layout, std::ref(loader));
        }
        case TargetSource::Gguf: {
          GgufTargetLoader loader(backend, images, findTargetGgufs(directory), ggufTargetPlan(layout), table,
                                  experts, options.weights);
          return readTarget(backend, images, descriptor, layout, std::ref(loader));
        }
        }
        throw std::invalid_argument("unknown target source");
      },
      descriptor.target);
}

} // namespace

QwenTargetGeometry plannedTargetGeometry(metal::MetalBackend &backend, const std::filesystem::path &root,
                                         const ModelDescriptor &descriptor, uint64_t streamedTableBytes,
                                         std::shared_ptr<SsdReaders> readers, gguf::Float16Weights weights,
                                         const std::optional<LoopedQwen3_8Config> &loopConfig) {
  if (!descriptor.valid()) throw std::invalid_argument("model descriptor is invalid");
  // Released before the first image, the images load reserved.
  WeightImages images(backend, descriptor.sourceIdentity);
  images.release();
  const TargetWeights target =
      loadTarget(backend, images, root, descriptor,
                 {.streamedTableBytes = streamedTableBytes, .readers = std::move(readers), .weights = weights});
  return std::visit(
      [&](const auto &w) {
        if constexpr (std::is_same_v<std::decay_t<decltype(w)>, Qwen3_8Weights>) {
          if (loopConfig && loopConfig->numPasses > 1) {
            return loopedQwen3_8Geometry(w, *loopConfig, descriptor.draft.targetLayerIds());
          }
        } else if constexpr (std::is_same_v<std::decay_t<decltype(w)>, Qwen4ExpWeights>) {
          if (loopConfig && loopConfig->numPasses > 1) {
            LoopedQwen4ExpConfig cfg4;
            cfg4.numPasses = loopConfig->numPasses;
            cfg4.loopCdOmega = loopConfig->loopCdOmega;
            cfg4.loopCdRefPass = loopConfig->loopCdRefPass;
            cfg4.loopCdRmsMatch = loopConfig->loopCdRmsMatch;
            return loopedQwen4ExpGeometry(w, cfg4, descriptor.draft.targetLayerIds());
          }
        }
        return qwenTargetGeometry(w, descriptor.draft.targetLayerIds());
      },
      target);
}

LoadedModel loadModel(metal::MetalBackend &backend,
                              const std::filesystem::path &root,
                              const ModelDescriptor &descriptor,
                              const ModelLoadOptions &options) {
  LoadedModel result;
  result.descriptor = descriptor;
  if (!result.descriptor.valid())
    throw std::invalid_argument("model descriptor is invalid");
  result.images = std::make_shared<WeightImages>(backend, result.descriptor.sourceIdentity);
  WeightImages &images = *result.images;
  // Every source's metadata is checked before the first image is written:
  // the vision tower's and the draft's here, the target's by its loader.
  const auto vision = planVisionLoader(root, result.descriptor);
  DraftCheckpointLoader draft(backend, images, root / "draft", result.descriptor.draft);
  result.target = loadTarget(backend, images, root, result.descriptor, options);
  if (!options.loopAdapterPath.empty() && options.loopConfig.numPasses > 1) {
    if (const auto *qwen38 = std::get_if<Qwen3_8Weights>(&result.target)) {
      bool gdnTiledOutput = false;
      for (const Qwen3_8LayerWeights &layer : qwen38->layers) {
        if (const auto *gdn = std::get_if<QwenGdnWeights>(&layer.mixer)) {
          gdnTiledOutput = (gdn->outputHeadOrder == ops::GdnHeadOrder::Tiled);
          break;
        }
      }
      result.loopAdapter = std::make_shared<LoopedQwen3_8AdapterWeights>(
          loadLoopedQwen3_8Adapter(backend, options.loopAdapterPath, options.loopConfig, qwen38->layout.hiddenSize,
                                   gdnTiledOutput));
    } else if (const auto *qwen4 = std::get_if<Qwen4ExpWeights>(&result.target)) {
      ops::GdnHeadOrder gdnOrder = ops::GdnHeadOrder::Grouped;
      for (const Qwen4ExpLayerWeights &layer : qwen4->layers) {
        if (const auto *gdn = std::get_if<QwenGdnWeights>(&layer.mixer)) {
          gdnOrder = gdn->outputHeadOrder;
          break;
        }
      }
      LoopedQwen4ExpConfig cfg4;
      cfg4.numPasses = options.loopConfig.numPasses;
      cfg4.loopCdOmega = options.loopConfig.loopCdOmega;
      cfg4.loopCdRefPass = options.loopConfig.loopCdRefPass;
      cfg4.loopCdRmsMatch = options.loopConfig.loopCdRmsMatch;
      result.loopAdapter4 = std::make_shared<LoopedQwen4ExpAdapterWeights>(
          loadLoopedQwen4ExpAdapter(backend, options.loopAdapterPath, cfg4, qwen4->layout.hiddenSize,
                                    qwen4->layout.hyperConnections, gdnOrder));
    } else {
      throw std::invalid_argument("--loop-adapter is only supported for Qwen3.8-27B and Qwen3.8-Flash-Next models");
    }
  }
  result.draft = loadDFlashDraftWeights(backend, draft, result.descriptor.draft);
  result.vision = loadVisionWeights(backend, images, vision.get());

  std::vector<WeightFileRecord> records(result.targetFiles().begin(),
                                        result.targetFiles().end());
  records.insert(records.end(), result.draft.files.begin(),
                 result.draft.files.end());
  records.insert(records.end(), result.vision.files.begin(),
                 result.vision.files.end());
  result.manifestFingerprintSha256 = weightManifestFingerprint(records);
  requireCompatibleModel(result);
  return result;
}

std::string stepCostsKey(const LoadedModel &model, const kv::PageStorage &kvPages,
                         const QwenStateStorage &stateStorage, const ops::ExecutionPlans &operators,
                         const metal::MetalBackend &backend, std::string_view buildId) {
  // The macOS version and build, as the kernel names them.
  const auto kernel = [](const char *name) {
    std::array<char, 64> value{};
    size_t size = value.size();
    return sysctlbyname(name, value.data(), &size, nullptr, 0) ? std::string() : std::string(value.data());
  };
  const ExpertStoreStats experts = model.expertStore() ? model.expertStore()->stats() : ExpertStoreStats{};
  const SparseRowStore *table = model.streamedTable();
  return "verify budget step costs models " + model.manifestFingerprintSha256 + " kv " +
         std::string(kv::formatName(kvPages.layout().format)) + " state " +
         std::string(ops::formatName(stateStorage.layout().target.format)) + " int8 activations " +
         std::to_string(operators.linear().int8Activations() == ops::Int8Activations::On) + " experts " +
         std::to_string(experts.capBytes) + " floor " + std::to_string(experts.floorBytes) + " table " +
         std::to_string(table ? table->committedBytes() : 0) + " device " + backend.capabilities().deviceName +
         " macos " + kernel("kern.osproductversion") + " " + kernel("kern.osversion") + " build " +
         std::string(buildId) + " lanes ";
}

} // namespace splash::model

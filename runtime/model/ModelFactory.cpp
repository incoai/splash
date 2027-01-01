#include "ModelFactory.hpp"
#include "model/DSparkDraft.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/ExpertStore.hpp"
#include "model/GgufTarget.hpp"
#include "model/LoraAdapter.hpp"
#include "model/QwenState.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/VisionLoader.hpp"
#include "StderrLine.hpp"

#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace splash::model {

std::unique_ptr<VisionLoader> planVisionLoader(const std::filesystem::path &root, const ModelDescriptor &descriptor) {
  if (!descriptor.hasVision()) return nullptr;
  return std::make_unique<VisionLoader>(root / "vision", descriptor.visionSource, descriptor.vision);
}

VisionTowerWeights loadVisionWeights(metal::MetalBackend &backend, WeightImages &images,
                                     const VisionLoader *loader, bool deferred) {
  return loader ? loadVisionTowerWeights(backend, images, *loader, deferred) : VisionTowerWeights{};
}

namespace {

template <class Layout>
TargetWeights readTarget(metal::MetalBackend &backend, WeightImages &, const ModelDescriptor &, const Layout &layout,
                         const QwenTargetFiles &files) {
  return loadTargetWeights(backend, layout, files);
}
TargetWeights readTarget(metal::MetalBackend &backend, WeightImages &images, const ModelDescriptor &descriptor,
                         const Qwen4ExpLayout &layout, const QwenTargetFiles &files) {
  std::function<WeightFile()> openLoop;
  if (descriptor.loopAdapter) openLoop = planQwen4Loop(backend, images, *descriptor.loopAdapter, layout);
  return loadTargetWeights(backend, layout, files, openLoop);
}

// DSpark, every expert loading with its layer, its images the model's draft/ components.
void loadDSpark(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &root,
                LoadedModel &result) {
  const auto *target = std::get_if<DeepSeek41Layout>(&result.descriptor.target);
  const std::optional<std::filesystem::path> path = findDSparkGguf(root / "draft");
  if (!target || !path) throw std::invalid_argument("a DSpark draft serves DeepSeek-V4.1 from its GGUF in draft/");
  DSparkLayout layout;
  {
    const OpenGguf file(std::vector<std::filesystem::path>{*path});
    layout = readDSparkLayout(file.file(), *target);
  }
  if (dsparkDraftLayout(layout) != result.descriptor.draft)
    throw std::invalid_argument("the DSpark GGUF in draft/ is not the draft the model was described with");
  const uint64_t before = backend.memoryStats().allocatedBytes;
  result.dspark.emplace(loadDSparkWeights(backend, images, *path, layout));
  result.draft.layout = result.descriptor.draft;
  result.draft.files = result.dspark->files;
  result.draft.actualAllocatedBytes = metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
}

} // namespace

StreamedParts StreamedParts::loaded(const LoadedModel &model, bool kv) noexcept {
  const SparseRowStore *table = model.streamedTable();
  return {.experts = model.expertStore() != nullptr, .tableRowBytes = table ? table->table().rowBytes : 0, .kv = kv};
}

namespace {

TargetWeights loadTarget(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &root,
                         const ModelDescriptor &descriptor, const ModelLoadOptions &options, uint64_t loanBytes = 0) {
  ExpertStoreOptions experts{.memoryBytes = options.expertMemoryBytes,
                             .lentBytes = options.expertLentBytes,
                             .floorShare = options.expertFloorShare,
                             .readers = options.readers,
                             .loanBytes = loanBytes,
                             .fileCache = options.expertFileCache,
                             .slotSizes = options.expertSlotSizes,
                             .routePrior = options.expertRoutePrior};
  // Lent memory comes and goes in eighths: a claim takes little more than it needs.
  if (experts.lentBytes)
    experts.elasticChunkBytes = std::min(kExpertElasticChunkBytes, experts.lentBytes / 8);
  // Two row groups take longer from split planes. A step of many lanes holds about four rows of each, or its block.
  const uint32_t laneRows = options.verifyRows == VerifyRows::All ? ExecutionLimits::draftQueryRows : 4;
  // DeepSeek-V4.1's steps rank no logits, so they read their head whole.
  const bool splitHead = options.lanes * laneRows <= ops::kMatrixGroupRows &&
                         !std::holds_alternative<DeepSeek41Layout>(descriptor.target);
  TargetWeights target = std::visit(
      [&](const auto &layout) -> TargetWeights {
        const std::filesystem::path directory = root / "target";
        SparseRowStoreOptions table = streamedTableRows(layout);
        table.cacheBytes = options.streamedTableBytes;
        table.readers = options.readers;
        table.fileCache = options.tableFileCache;
        switch (descriptor.targetSource) {
        case TargetSource::Safetensors: {
          const auto plan = safetensorsTargetPlan(layout, descriptor.integerSchemes);
          SafetensorsTargetLoader loader(backend, images, directory, plan, table, experts, options.weights,
                                         descriptor.oqh);
          if (splitHead) loader.splitHead();
          return readTarget(backend, images, descriptor, layout, std::ref(loader));
        }
        case TargetSource::Gguf: {
          GgufTargetLoader loader(backend, images, findTargetGgufs(directory), ggufTargetPlan(layout), table,
                                  experts, options.weights);
          if (splitHead) loader.splitHead();
          return readTarget(backend, images, descriptor, layout, std::ref(loader));
        }
        }
        throw std::invalid_argument("unknown target source");
      },
      descriptor.target);
  if (descriptor.lora)
    std::visit([&](auto &weights) { attachLoraAdapter(backend, weights, root / "lora", *descriptor.lora); }, target);
  return target;
}

} // namespace

LoadedModel plannedTarget(metal::MetalBackend &backend, const std::filesystem::path &root,
                          const ModelDescriptor &descriptor, const ModelLoadOptions &options) {
  if (!descriptor.valid()) throw std::invalid_argument("model descriptor is invalid");
  LoadedModel result;
  result.descriptor = descriptor;
  // Released before the first image, which only reserves the images' load.
  result.images = std::make_shared<WeightImages>(backend, descriptor.sourceIdentity);
  result.images->release();
  result.target = loadTarget(backend, *result.images, root, descriptor, options);
  if (descriptor.draft.dspark()) loadDSpark(backend, *result.images, root, result);
  return result;
}

QwenTargetGeometry targetGeometry(const LoadedModel &model, const ops::ExecutionPlans *operators) {
  QwenTargetGeometry geometry = std::visit(
      [&](const auto &weights) { return qwenTargetGeometry(weights, model.descriptor.draft.targetLayerIds()); },
      model.target);
  if (operators && model.dspark)
    for (uint32_t lanes = 1; lanes <= ExecutionLimits::maximumBatchWidth; ++lanes)
      geometry.draftScratchBytes.push_back(DSparkDraft::scratchBytes(
          *model.dspark, std::get<DeepSeek41Weights>(model.target).logitsProjection, *operators, lanes));
  return geometry;
}

static LoadedModel loadPlannedModel(metal::MetalBackend &backend,
                                    const std::filesystem::path &root,
                                    const ModelDescriptor &descriptor,
                                    const ModelLoadOptions &options) {
  LoadedModel result;
  result.descriptor = descriptor;
  if (!result.descriptor.valid())
    throw std::invalid_argument("model descriptor is invalid");
  result.images = std::make_shared<WeightImages>(backend, result.descriptor.sourceIdentity);
  WeightImages &images = *result.images;
  // Every source's metadata is checked before the first image is written: the target's by its loader, a LoRA
  // adapter's by the sizing before the load (streamableWeights).
  const auto vision = planVisionLoader(root, result.descriptor);
  std::optional<DraftCheckpointLoader> draft;
  if (result.descriptor.draft.dflash())
    draft.emplace(backend, images, root / "draft", result.descriptor.draft);
  result.target =
      loadTarget(backend, images, root, result.descriptor, options, vision ? vision->imagePlan().bytes : 0);
  const ExpertStore *experts = result.expertStore();
  if (experts)
    std::visit([&](auto &weights) { weights.actualAllocatedBytes -= experts->stats().loanBytes; }, result.target);
  if (draft) result.draft = loadDFlashDraftWeights(backend, *draft, result.descriptor.draft);
  if (result.descriptor.draft.dspark()) loadDSpark(backend, images, root, result);
  result.vision = loadVisionWeights(backend, images, vision.get(), experts != nullptr);

  std::vector<WeightFileRecord> records(result.targetFiles().begin(),
                                        result.targetFiles().end());
  records.insert(records.end(), result.draft.files.begin(),
                 result.draft.files.end());
  records.insert(records.end(), result.vision.files.begin(),
                 result.vision.files.end());
  result.manifestFingerprintSha256 = weightManifestFingerprint(records);
  if (result.descriptor.lora)
    result.manifestFingerprintSha256 =
        weightDigest(result.manifestFingerprintSha256 + " target " + result.targetManifestFingerprint());
  return result;
}

LoadedModel loadModel(metal::MetalBackend &backend, const std::filesystem::path &root,
                      const ModelDescriptor &descriptor, const ModelLoadOptions &options) {
  for (;;)
    try {
      return loadPlannedModel(backend, root, descriptor, options);
    } catch (const MixedQ4K &error) {
      logLine("Loading the weights again: ", error.what(), ".");
    }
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
  const bool splitHead =
      std::visit([](const auto &target) { return target.logitsProjection.shape().formats.split; }, model.target);
  return "verify budget step costs models " + model.manifestFingerprintSha256 + " kv " +
         std::string(kv::formatName(kvPages.layout().format)) + " state " +
         std::string(ops::formatName(stateStorage.layout().target.format)) + " int8 activations " +
         std::to_string(static_cast<int>(operators.linear().int8Activations())) + " split head " +
         std::to_string(splitHead) + " experts " +
         std::to_string(experts.capBytes) + " floor " + std::to_string(experts.floorBytes) + " table " +
         std::to_string(table ? table->committedBytes() : 0) + " device " + backend.capabilities().deviceName +
         " macos " + kernel("kern.osproductversion") + " " + kernel("kern.osversion") + " build " +
         std::string(buildId);
}

} // namespace splash::model

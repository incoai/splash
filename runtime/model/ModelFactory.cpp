#include "ModelFactory.hpp"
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
#include <string>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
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
                             .fileCache = options.expertFileCache};
  // Lent memory comes and goes in eighths: a claim takes little more than it needs.
  if (experts.lentBytes)
    experts.elasticChunkBytes = std::min(kExpertElasticChunkBytes, experts.lentBytes / 8);
  // Two row groups take longer from split planes. A step of many lanes holds about four rows of each, or its block.
  const uint32_t laneRows = options.verifyRows == VerifyRows::All ? ExecutionLimits::draftQueryRows : 4;
  const bool splitHead = options.lanes * laneRows <= ops::kMatrixGroupRows;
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
  return result;
}

QwenTargetGeometry targetGeometry(const LoadedModel &model) {
  return std::visit(
      [&](const auto &weights) { return qwenTargetGeometry(weights, model.descriptor.draft.targetLayerIds()); },
      model.target);
}

static LoadedModel loadPlannedModel(metal::MetalBackend &backend,
                                    const std::filesystem::path &root,
                                    const ModelDescriptor &descriptor,
                                    const ModelLoadOptions &options) {
  LoadedModel result;
  result.descriptor = descriptor;
  if (!result.descriptor.valid())
    throw std::invalid_argument("model descriptor is invalid");
  // A control vector's file is read before any weight: the forward pass of
  // Qwen3.8-Flash-Next (its hyper-connection streams), Qwen3.8-27B and
  // Qwen3.6-35B-A3B (the residual), each its architecture's first family
  // (kFamilies), applies one, no other family's does.
  std::optional<ControlVectorTable> steering;
  if (options.controlVector) {
    const auto architecture = std::visit(
        [&](const auto &layout) -> std::pair<std::string_view, std::pair<uint32_t, uint32_t>> {
          using Layout = std::decay_t<decltype(layout)>;
          if constexpr (std::is_same_v<Layout, Qwen4ExpLayout> || std::is_same_v<Layout, Qwen3_8Layout> ||
                        std::is_same_v<Layout, Qwen3_6MoeLayout>)
            if (layout.family == Layout{}.family)
              return {Layout::ggufArchitecture, std::pair{layout.layers, layout.hiddenSize}};
          throw std::invalid_argument("--control-vector steers " + std::string(Qwen4ExpLayout{}.family) + ", " +
                                      std::string(Qwen3_8Layout{}.family) + " and " +
                                      std::string(Qwen3_6MoeLayout{}.family) + " only, not " +
                                      result.descriptor.name);
        },
        result.descriptor.target);
    steering = readControlVector(options.controlVector, architecture.first, architecture.second.first,
                                 architecture.second.second);
  }
  result.images = std::make_shared<WeightImages>(backend, result.descriptor.sourceIdentity);
  WeightImages &images = *result.images;
  // Every source's metadata is checked before the first image is written: the target's by its loader, a LoRA
  // adapter's by the sizing before the load (streamableWeights).
  const auto vision = planVisionLoader(root, result.descriptor);
  DraftCheckpointLoader draft(backend, images, root / "draft", result.descriptor.draft);
  result.target =
      loadTarget(backend, images, root, result.descriptor, options, vision ? vision->imagePlan().bytes : 0);
  const ExpertStore *experts = result.expertStore();
  if (experts)
    std::visit([&](auto &weights) { weights.actualAllocatedBytes -= experts->stats().loanBytes; }, result.target);
  if (steering) {
    // Its directions are the target's: its allocation counts with theirs. A
    // Prism-rotated target's residual is not the vector's space.
    std::visit(
        [&](auto &target) {
          if (target.inputsRotated)
            throw std::invalid_argument("--control-vector cannot steer " + result.descriptor.name +
                                        ": its GGUF's inputs are Prism-rotated");
          const uint64_t before = backend.memoryStats().allocatedBytes;
          target.controlVector = loadControlVector(backend, *steering);
          target.actualAllocatedBytes += metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
        },
        result.target);
  }
  result.draft = loadDFlashDraftWeights(backend, draft, result.descriptor.draft);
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

#include "ModelFactory.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/ExpertStore.hpp"
#include "model/Gemma4Mtp.hpp"
#include "model/GgufTarget.hpp"
#include "model/LoraAdapter.hpp"
#include "model/QwenState.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/VisionLoader.hpp"
#include "ops/Organ.hpp"

#include "StderrLine.hpp"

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

TargetWeights readTarget(metal::MetalBackend &backend, const MuseGlimmerLayout &layout,
                         const QwenTargetFiles &files) {
  return loadMuseGlimmerWeights(backend, layout, files);
}

// Gemma 4's layers in its own order (loadGemma4Weights).
TargetWeights readTarget(metal::MetalBackend &backend, const Gemma4Layout &layout, const QwenTargetFiles &files) {
  return loadGemma4Weights(backend, layout, files);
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

// The run an organ file names: its directory's, past "cortex-" (cortex-<run>/organ.safetensors).
std::string organRun(const std::filesystem::path &path) {
  std::string run = path.parent_path().filename().string();
  return run.starts_with("cortex-") ? run.substr(7) : run;
}

} // namespace

std::shared_ptr<const ops::OrganSet> loadOrgans(metal::MetalBackend &backend,
                                                const std::vector<std::filesystem::path> &applied,
                                                const std::vector<std::filesystem::path> &observed, uint32_t width) {
  std::vector<ops::OrganTensors> organs;
  std::vector<std::pair<std::filesystem::path, bool>> files;
  for (const std::filesystem::path &path : applied) files.emplace_back(path, false);
  for (const std::filesystem::path &path : observed) files.emplace_back(path, true);
  for (const auto &[path, observe] : files) {
    if (path.extension() != ".safetensors" || !std::filesystem::is_regular_file(path))
      throw WeightStoreError("organ " + path.string() + " is not a .safetensors file");
    const SafetensorsCheckpoint file(path.parent_path());
    if (file.find("g") || file.find("tau_logit"))
      throw WeightStoreError("organ " + path.string() + " is of the soft-gate form, which the engine does not serve");
    const auto read = [&](std::string_view name, bool required) {
      const SourceTensor *tensor = file.find(name);
      if (!tensor) {
        if (required) throw WeightStoreError("organ " + path.string() + " holds no " + std::string(name));
        return std::vector<float>{};
      }
      if (tensor->dtype != "F32") throw WeightStoreError("organ " + path.string() + ": " + std::string(name) + " is not F32");
      std::vector<float> values(tensor->bytes / sizeof(float));
      tensor->read(0, std::span(reinterpret_cast<uint8_t *>(values.data()), values.size() * sizeof(float)));
      return values;
    };
    const SourceTensor &a = file.require("A");
    if (const SourceTensor *gate = file.find("E_vocab");
        gate && (gate->shape.size() != 2 || a.shape.size() != 2 || gate->shape[1] != a.shape[1]))
      throw WeightStoreError("organ " + path.string() + ": E_vocab is not [vocab][rank]");
    organs.push_back({.path = path.string(),
                      .run = organRun(path),
                      .rank = a.shape.size() == 2 ? static_cast<uint32_t>(a.shape[1]) : 0,
                      .observe = observe,
                      .a = read("A", true),
                      .b = read("b", true),
                      .bOut = read("B", true),
                      .mu = read("mu", false),
                      .sd = read("sd", false),
                      .eVocab = read("E_vocab", false)});
  }
  try {
    auto set = std::make_shared<const ops::OrganSet>(backend, std::move(organs), width);
    for (const ops::OrganSet::Info &organ : set->info())
      logLine("Organ · ", organ.observe ? "observe" : "apply", " · ", organ.path, " · run ", organ.run, " · rank ",
              organ.rank,
              " · form threshold, r = ", organ.standardized ? "(h - mu) / sd" : "rms(h)",
              organ.tokenGate ? " · token gate E_vocab" : "", " · params ", organ.parameters);
    return set;
  } catch (const std::invalid_argument &error) {
    throw WeightStoreError(error.what());
  }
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
                                   .readers = options.readers,
                                   .fileCache = options.expertFileCache};
  // An output keep-list's rows of the head, which a Gemma 4 MLX checkpoint
  // alone loads so (loadGemma4Weights); a DFlash2 draft proposes from the
  // same rows (DFlashDraft).
  std::vector<uint32_t> headRows;
  if (!options.outputKeepList.empty()) {
    const Gemma4Layout *gemma = std::get_if<Gemma4Layout>(&descriptor.target);
    if (!gemma || descriptor.targetSource != TargetSource::Safetensors)
      throw WeightStoreError("--output-keep-list takes a Gemma 4 MLX checkpoint");
    headRows = readGemma4OutputKeepList(options.outputKeepList, *gemma);
  }
  if ((!options.organs.empty() || !options.observedOrgans.empty()) &&
      (!std::holds_alternative<Gemma4Layout>(descriptor.target) || descriptor.targetSource != TargetSource::Safetensors))
    throw WeightStoreError("--organs and --organs-observe take a Gemma 4 MLX checkpoint");
  TargetWeights target = std::visit(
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
          SafetensorsTargetPlan plan = safetensorsTargetPlan(layout, descriptor.integerSchemes);
          plan.headRows = headRows;
          SafetensorsTargetLoader loader(backend, images, directory, plan, table, experts, options.weights,
                                         descriptor.oqh);
          TargetWeights weights = readTarget(backend, images, descriptor, layout, std::ref(loader));
          if (auto *gemma = std::get_if<Gemma4Weights>(&weights))
            gemma->mtp = loadGemma4Mtp(backend, images, directory, gemma->layout,
                                       {.depth = options.mtpDepth,
                                        .bfloat16 = options.mtpBfloat16,
                                        .keepList = options.mtpKeepList},
                                       gemma->files);
          if (auto *gemma = std::get_if<Gemma4Weights>(&weights);
              gemma && (!options.organs.empty() || !options.observedOrgans.empty()))
            gemma->organs = loadOrgans(backend, options.organs, options.observedOrgans, gemma->layout.hiddenSize);
          return weights;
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
  // The root's LoRA adapter updates the projections it names (model/LoraAdapter.hpp).
  if (descriptor.lora)
    std::visit([&](auto &weights) { attachLoraAdapter(backend, weights, root / "lora", *descriptor.lora); }, target);
  return target;
}

} // namespace

QwenTargetGeometry plannedTargetGeometry(metal::MetalBackend &backend, const std::filesystem::path &root,
                                         const ModelDescriptor &descriptor, uint64_t streamedTableBytes,
                                         std::shared_ptr<SsdReaders> readers, gguf::Float16Weights weights) {
  if (!descriptor.valid()) throw std::invalid_argument("model descriptor is invalid");
  // Released before the first image, the images load reserved.
  WeightImages images(backend, descriptor.sourceIdentity);
  images.release();
  const TargetWeights target =
      loadTarget(backend, images, root, descriptor,
                 {.streamedTableBytes = streamedTableBytes, .readers = std::move(readers), .weights = weights});
  return std::visit(
      [&](const auto &weights) { return qwenTargetGeometry(weights, descriptor.draft.targetLayerIds()); }, target);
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
  // the vision tower's, the draft's and the LoRA adapter's here, the target's
  // by its loader.
  const auto vision = planVisionLoader(root, result.descriptor);
  // A family that may run without a draft (ModelDescriptor::draftOptional)
  // and whose root has none loads no draft: its layout stays absent().
  std::optional<DraftCheckpointLoader> draft;
  if (!result.descriptor.draft.absent())
    draft.emplace(backend, images, root / "draft", result.descriptor.draft);
  if (result.descriptor.lora)
    static_cast<void>(loraAdapterBytes(root / "lora", *result.descriptor.lora,
                                       std::visit([](const auto &layout) { return loraTargetShapes(layout); },
                                                  result.descriptor.target)));
  result.target = loadTarget(backend, images, root, result.descriptor, options);
  if (const auto *gemma = std::get_if<Gemma4Weights>(&result.target)) result.descriptor.targetDrafter = gemma->mtp.has_value();
  if (draft)
    result.draft = loadDFlashDraftWeights(backend, *draft, result.descriptor.draft);
  else
    result.draft.layout = result.descriptor.draft;
  result.vision = loadVisionWeights(backend, images, vision.get());

  std::vector<WeightFileRecord> records(result.targetFiles().begin(),
                                        result.targetFiles().end());
  records.insert(records.end(), result.draft.files.begin(),
                 result.draft.files.end());
  records.insert(records.end(), result.vision.files.begin(),
                 result.vision.files.end());
  // Served routing (servedExperts) computes other K/V and step costs: a cache
  // and costs of its own.
  if (const auto *gemma = std::get_if<Gemma4Layout>(&result.descriptor.target); gemma && gemma->servedExpertsPerToken)
    records.push_back({.relativePath = "served-routing",
                       .formats = "experts " + std::to_string(gemma->servedExpertsPerToken) +
                                  (gemma->expertWeightMass ? " mass" : " raw")});
  result.manifestFingerprintSha256 = weightManifestFingerprint(records);
  result.cacheFingerprintSha256 = cacheFingerprint(std::move(records));
  // A model with a LoRA adapter keeps its namespace whole, the adapter's
  // modules in it: no keep-list shares it.
  if (result.descriptor.lora)
    result.cacheFingerprintSha256 = result.manifestFingerprintSha256 =
        weightDigest(result.manifestFingerprintSha256 + " target " + result.targetManifestFingerprint());
  requireCompatibleModel(result);
  return result;
}

std::string cacheFingerprint(std::vector<WeightFileRecord> records) {
  std::erase_if(records, [](const WeightFileRecord &record) { return record.cacheFree; });
  return weightManifestFingerprint(records);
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

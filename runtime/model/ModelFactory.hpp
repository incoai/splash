#pragma once

#include "ops/Vision.hpp"
#include "DFlashDraft.hpp"
#include "ExpertChunkLayout.hpp"
#include "GgufImage.hpp"
#include "ModelDescriptor.hpp"
#include "Qwen3_6Moe.hpp"
#include "Qwen3_8.hpp"
#include "VisionLoader.hpp"
#include "ops/PageStorage.hpp"
#include "ops/ExecutionPlans.hpp"

#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace splash::ops {
class AneFfn;
} // namespace splash::ops

namespace splash::model {

class KvBlockCache;
class KvHistoryStream;
class QwenStateStorage;
class SsdReaders;

using TargetWeights = std::variant<Qwen3_8Weights, Qwen3_6MoeWeights, Qwen4ExpWeights, FlintWeights,
                                   Inkling2LoopWeights, MuseGlimmerWeights>;

// How a decode cycle chooses its rows (--verify-rows), within each lane's retention limit.
enum class VerifyRows : uint8_t {
  // By the step costs the start measures (StepCosts::choose).
  Auto,
  // Eight rows a lane, so that a greedy or seeded request repeats its output.
  All,
};

// How a model loads: a zero streamedTableBytes or expertMemoryBytes loads that part into memory; the expert store is
// lent expertLentBytes besides, and always keeps expertFloorShare of the slots expertMemoryBytes hold.
struct ModelLoadOptions final {
  uint64_t streamedTableBytes = 0;
  TableFileCache tableFileCache = TableFileCache::Auto;
  uint64_t expertMemoryBytes = 0;
  uint64_t expertLentBytes = 0;
  double expertFloorShare = 1.0;
  bool expertFileCache = false;
  std::shared_ptr<SsdReaders> readers;
  gguf::Float16Weights weights = gguf::Float16Weights::Published;
  VerifyRows verifyRows = VerifyRows::Auto;
  uint32_t lanes = ExecutionLimits::defaultLanes;
};

struct LoadedModel final {
  ModelDescriptor descriptor;
  // The memory of every image the weights below are views of.
  std::shared_ptr<WeightImages> images;
  TargetWeights target;
  DFlashDraftWeights draft;
  // [firstProposalImage, lastProposalImage) contains proposal images that no prompt chunk reads.
  size_t firstProposalImage = 0, lastProposalImage = 0;
  VisionTowerWeights vision;
  std::string manifestFingerprintSha256;

  [[nodiscard]] const std::string &name() const noexcept {
    return descriptor.name;
  }
  [[nodiscard]] kv::Layout targetKvLayout(kv::Format format) const noexcept {
    auto layout = descriptor.targetKvLayout;
    layout.format = format;
    return layout;
  }
  [[nodiscard]] CompositeStateLayout stateLayout(ops::GdnStateFormat format, bool cachedCodes = true) const noexcept {
    auto layout = descriptor.stateLayout;
    layout.target.format = format;
    layout.target.cachedCodes = cachedCodes;
    return layout;
  }
  [[nodiscard]] uint32_t maximumContextTokens() const noexcept {
    return descriptor.capabilities.maximumContextTokens;
  }
  [[nodiscard]] uint64_t targetActualAllocatedBytes() const noexcept {
    return std::visit([](const auto &weights) {
      return weights.actualAllocatedBytes;
    }, target);
  }
  [[nodiscard]] const std::string &targetManifestFingerprint() const noexcept {
    return std::visit([](const auto &weights) -> const std::string & {
      return weights.manifestFingerprintSha256;
    }, target);
  }
  // Null unless the routed experts stream.
  [[nodiscard]] ExpertStore *expertStore() const noexcept {
    return std::visit([](const auto &weights) -> ExpertStore * { return weights.experts.get(); }, target);
  }
  [[nodiscard]] uint64_t unheldVisionBytes() const {
    if (!images || !images->deferredBytes()) return 0;
    return images->deferredBytes() - expertStore()->stats().loanBytes;
  }
  // Null unless a table streams.
  [[nodiscard]] SparseRowStore *streamedTable() const noexcept {
    return std::visit([](const auto &weights) -> SparseRowStore * { return weights.streamedTable.get(); }, target);
  }
  [[nodiscard]] std::span<const WeightFileRecord> targetFiles() const noexcept {
    return std::visit([](const auto &weights) ->
                          std::span<const WeightFileRecord> {
      return weights.files;
    }, target);
  }
};

struct RuntimeContext final {
  metal::MetalBackend &backend;
  const LoadedModel &model;
  kv::PageStorage &kvPages;
  QwenStateStorage &stateStorage;
  const ops::ExecutionPlans &operators;
  // The prefill FFN's Neural Engine split, if any.
  ops::AneFfn *aneFfn = nullptr;
  // Both or neither: what a spill-capable target's spilled K/V is read through.
  KvBlockCache *blockCache = nullptr;
  KvHistoryStream *historyStream = nullptr;
  VerifyRows verifyRows = VerifyRows::Auto;
  // The step costs an earlier start remembered on this Mac (StepCosts::text), empty without any.
  std::string recalledStepCosts{};
  std::function<void(std::string_view line)> rememberStepCosts{};
  uint32_t lanes = ExecutionLimits::defaultLanes;
  // Whether the context may reach sharded selection.
  bool shardedSelection = true;
  // Whether a group's chunks run their experts in pairs.
  bool joinsExperts = false;
  // For the deferred weights, which the memory budget counts from the start; empty takes the state storage's.
  metal::AllocationAdmission admitDeferred{};
  // The split borrows its arena from the draft (RuntimeGeometry::splitGeometry); transient workspace stays in the
  // runtime arena. The caller writes lent buffers unless the split is parked.
  std::vector<metal::MetalBuffer> splitArena{};
};

// The key measured step costs are kept under: all they depend on.
[[nodiscard]] std::string stepCostsKey(const LoadedModel &model, const kv::PageStorage &kvPages,
                                       const QwenStateStorage &stateStorage, const ops::ExecutionPlans &operators,
                                       const metal::MetalBackend &backend, std::string_view buildId);

// Null for a model without vision.
[[nodiscard]] std::unique_ptr<VisionLoader> planVisionLoader(const std::filesystem::path &root,
                                                             const ModelDescriptor &descriptor);
// Empty weights without a loader.
[[nodiscard]] VisionTowerWeights loadVisionWeights(metal::MetalBackend &backend, WeightImages &images,
                                                   const VisionLoader *loader, bool deferred = false);

[[nodiscard]] LoadedModel
loadModel(metal::MetalBackend &backend,
                 const std::filesystem::path &root,
                 const ModelDescriptor &descriptor,
                 const ModelLoadOptions &options = {});
// The target as its files' headers give it, before any weight loads: its images are reserved, of no memory.
// A table past the largest buffer needs its row cache's streamedTableBytes.
[[nodiscard]] LoadedModel plannedTarget(metal::MetalBackend &backend, const std::filesystem::path &root,
                                        const ModelDescriptor &descriptor, const ModelLoadOptions &options);
[[nodiscard]] QwenTargetGeometry targetGeometry(const LoadedModel &model);

// The FFN layers of a target whose every layer's FFN is dense, else none.
[[nodiscard]] std::vector<ops::SwiGluProjections> aneFfnLayers(const LoadedModel &model);
// One attention output projection per layer may be used by the split's programs (ops::AneLayers::Layer::output,
// attentionOutput). None when family prefill does not roll.
[[nodiscard]] std::vector<const ops::Projection *> aneAttentionOutputs(const LoadedModel &model);
// One attention gate per eligible layer may be used by the split's CPU share (ops::AneFfn::Shares::gate,
// attentionGate). None if the layer has no gate or the projection is another layer's output.
[[nodiscard]] std::vector<ops::AttentionGate> aneFfnGates(const metal::MetalBackend &backend, const LoadedModel &model);
// Allocate a full chunk's dense FFN buffers and two hidden rows for use. With lent (RuntimeContext::splitArena),
// allocate only transient workspace; the split owns the chunk buffers.
void withPrefillArena(
    metal::MetalBackend &backend, const LoadedModel &model, const ops::ExecutionPlans &operators, kv::Format format,
    uint32_t lanes, std::span<const metal::MetalBuffer> lent,
    const std::function<void(const ops::PrefillFfnBuffers &, const std::array<metal::MetalBuffer, 2> &)> &use);
// What of a model streams from the SSD; tableRowBytes is zero where the table loads.
struct StreamedParts final {
  bool experts = false;
  uint64_t tableRowBytes = 0;
  bool kv = false;

  [[nodiscard]] static StreamedParts loaded(const LoadedModel &model, bool kv = false) noexcept;
};
// The lane state and arenas of `model` with `parts` streaming, whatever streams of it as it loaded.
[[nodiscard]] ModelMemoryPlan
plannedRuntimeMemory(const LoadedModel &model,
                     const ops::ExecutionPlans &operators,
                     kv::Format kvFormat, ops::GdnStateFormat stateFormat, StreamedParts parts,
                     uint32_t lanes = ExecutionLimits::defaultLanes, bool shardedSelection = true);
// The same before the model loads, from the geometry of its plannedTarget.
[[nodiscard]] ModelMemoryPlan plannedRuntimeMemory(const ModelDescriptor &descriptor,
                                                   const QwenTargetGeometry &target,
                                                   const ops::ExecutionPlans &operators, kv::Format kvFormat,
                                                   ops::GdnStateFormat stateFormat, StreamedParts parts,
                                                   uint32_t lanes = ExecutionLimits::defaultLanes,
                                                   bool shardedSelection = true);
[[nodiscard]] std::unique_ptr<RuntimeModel>
createRuntime(RuntimeContext context);

} // namespace splash::model

#pragma once

#include "engine/AneFfnStartup.hpp"
#include "engine/Engine.hpp"
#include "engine/MemoryAudit.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/RuntimeMetrics.hpp"
#include "engine/ThermalState.hpp"
#include "engine/WeightResidency.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ExpertStoreStats.hpp"
#include "model/KvReadStats.hpp"
#include "model/Model.hpp"
#include "model/SlotFile.hpp"
#include "model/SparseRowStore.hpp"

#include <array>
#include <optional>
#include <string>

namespace splash::engine {

struct RuntimeCacheIdentity;

enum class WarmupStepStatus { Pending, Complete, MemoryLimited, Prepared };

struct WarmupReport {
  WarmupStepStatus maximumPrefill = WarmupStepStatus::Pending;
  // One per class of ops::ExecutionPlans::prefillRowClasses.
  WarmupStepStatus prefillRowClasses = WarmupStepStatus::Pending;
  std::array<WarmupStepStatus, model::ExecutionLimits::maximumBatchWidth>
      decodeBatches{};
  WarmupStepStatus compositeStateRestore = WarmupStepStatus::Pending;
  // The executor's kernel geometry for the 2048-row path.
  std::string maximumPrefillDetail;
};

// What the start fixed; holds references, so it must not outlive the values it names.
struct StatusStart final {
  const EngineMemoryPlan &plan;
  const RuntimeCacheIdentity &cacheIdentity;
  const WarmupReport &warmup;
  const MemoryAuditResult &memoryAudit;
};

// One sample of the serving runtime, taken on the loop thread.
struct StatusSample final {
  struct KvSpill final {
    KvSpillSnapshot cache;
    std::optional<model::KvBlockCacheStats> blockCache;
    std::optional<model::KvHistoryStreamStats> historyStream;
  };

  EngineSnapshot engine;
  ResourceWaitSnapshot resourceWait;
  WeightsSnapshot weights;
  RuntimeMetricsSnapshot metrics;
  model::ModelTelemetry telemetry;
  metal::MetalMemoryStats metalMemory;
  bool metalHealthy = true;
  // Empty while it is healthy.
  std::string metalFailureReason;
  uint64_t pipelinesCreatedWhileServing = 0;
  MemoryGovernorSnapshot memoryGovernor;
  AneFfnSnapshot aneFfn;
  ThermalState thermalState = ThermalState::Nominal;
  double loopMaxTickMilliseconds = 0.0;
  std::optional<model::SparseRowStats> streamedTable;
  std::optional<model::ExpertStoreStats> streamedExperts;
  // None for a target that keeps its KV in memory.
  std::optional<KvSpill> kvSpill;
  model::SlotFileDamage cacheDamage{};
  // A resident target has no start-time memory plan to supply its width.
  uint32_t residentLanes = 1;
};

// Serves both /status and the protocol's status events.
[[nodiscard]] std::string runtimeStatusJson(const StatusSample &sample, const StatusStart *start = nullptr);

} // namespace splash::engine

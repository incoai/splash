#include "engine/MemoryAudit.hpp"
#include "Checked.hpp"
#include "engine/Json.hpp"

#include <sstream>
#include <utility>

namespace splash::engine {
namespace {

MemoryAuditResult fail(MemoryAuditError error, std::string message,
                       ActualMemoryReport actual) {
  MemoryAuditResult result;
  result.error = error;
  result.message = std::move(message);
  result.actual = std::move(actual);
  return result;
}

} // namespace

std::string_view memoryAuditErrorName(MemoryAuditError error) {
  switch (error) {
  case MemoryAuditError::None:
    return "none";
  case MemoryAuditError::MissingMeasurement:
    return "missing_measurement";
  case MemoryAuditError::CategoryExceedsPlan:
    return "category_exceeds_plan";
  case MemoryAuditError::BackendAccountingMismatch:
    return "backend_accounting_mismatch";
  case MemoryAuditError::RuntimeReserveExceeded:
    return "runtime_reserve_exceeded";
  case MemoryAuditError::HardBudgetExceeded:
    return "hard_budget_exceeded";
  case MemoryAuditError::DevicePeakDeviation:
    return "device_peak_deviation";
  }
  return "unknown";
}

MemoryAuditResult auditActualMemory(const EngineMemoryPlan &plan,
                                    ActualMemoryReport actual) {
  const EngineMemoryBreakdown &budget = plan.breakdown();
  if (!actual.targetWeightsBytes || !actual.draftWeightsBytes ||
      !actual.stateAllocatedBytes || !actual.sharedPrefillBytes ||
      !actual.sharedDecodeBytes || !actual.kvAllocatedBytes ||
      !actual.backendAllocatedBytes || !actual.deviceCurrentAllocatedBytes ||
      !actual.devicePeakAllocatedBytes || !actual.backendPeakAllocatedBytes) {
    return fail(MemoryAuditError::MissingMeasurement,
                "warmup memory report is incomplete", actual);
  }

  if (actual.hostDraftBytes > actual.draftWeightsBytes ||
      actual.externalDraftBytes > actual.draftWeightsBytes - actual.hostDraftBytes ||
      ((actual.hostDraftBytes || actual.externalDraftBytes) && actual.draftWeightsBytes > budget.draftWeightsBytes))
    return fail(MemoryAuditError::CategoryExceedsPlan, "draft allocation exceeds plan", actual);
  // Weights and states have no bound of their own here; the reserves bound a buffer no category reports.
  uint64_t categorized = actual.targetWeightsBytes + (actual.draftWeightsBytes - actual.hostDraftBytes - actual.externalDraftBytes) +
                         actual.visionWeightsBytes + actual.stateAllocatedBytes;
  struct Category {
    const char *name;
    uint64_t actual;
    uint64_t planned;
  };
  const Category categories[] = {
      {"shared prefill", actual.sharedPrefillBytes, budget.sharedPrefillBytes},
      {"shared decode", actual.sharedDecodeBytes, budget.sharedDecodeBytes},
      {"KV", actual.kvAllocatedBytes, budget.kvCapacityBytes},
      {"hot KV block cache", actual.spilledKvHotBytes, budget.kvSpill.hotLimitBytes},
      {"KV history staging", actual.spilledKvStagingBytes, budget.kvSpill.stagingBytes},
      {"spilled KV readers' tables", actual.spilledKvTableBytes, budget.kvSpill.tableBytes},
      {"state staging", actual.stateStagingBytes, budget.stateStagingBytes},
      {"Neural Engine split", actual.aneFfnBytes, budget.aneFfnBytes},
  };
  for (const Category &category : categories) {
    if (category.actual > category.planned) {
      std::ostringstream message;
      message << category.name << " actual bytes " << category.actual
              << " exceed planned bytes " << category.planned;
      return fail(MemoryAuditError::CategoryExceedsPlan, message.str(), actual);
    }
    categorized += category.actual;
  }
  // Host memory: part of the hard budget, but outside Metal's footprint.
  if (actual.streamedTableBytes > budget.streamedTableBytes) {
    std::ostringstream message;
    message << "streamed table actual bytes " << actual.streamedTableBytes
            << " exceed planned bytes " << budget.streamedTableBytes;
    return fail(MemoryAuditError::CategoryExceedsPlan, message.str(), actual);
  }
  const uint64_t metalBudget = saturatingSubtract(saturatingSubtract(budget.hardBudgetBytes, actual.streamedTableBytes), actual.hostDraftBytes);
  const uint64_t dynamic = actual.stateAllocatedBytes + actual.kvAllocatedBytes + actual.spilledKvHotBytes +
                           actual.spilledKvStagingBytes + actual.spilledKvTableBytes;
  // State and KV may take the held-back bytes the expert store has not grown into.
  const uint64_t ungrownBytes = saturatingSubtract(
      budget.hostHeldBackBytes, saturatingSubtract(actual.targetWeightsBytes, budget.targetWeightsBytes));
  if (dynamic > budget.dynamicBudgetBytes + ungrownBytes) {
    return fail(MemoryAuditError::CategoryExceedsPlan,
                "allocated state, KV and the readers of spilled KV exceed the "
                "unified dynamic budget and what the expert store has not grown into",
                actual);
  }
  if (categorized > actual.backendAllocatedBytes ||
      actual.backendAllocatedBytes > actual.deviceCurrentAllocatedBytes ||
      actual.deviceCurrentAllocatedBytes > actual.devicePeakAllocatedBytes) {
    return fail(MemoryAuditError::BackendAccountingMismatch,
                "current backend/category totals are inconsistent with Metal",
                actual);
  }

  const uint64_t backendUnclassified = actual.backendAllocatedBytes - categorized;
  const uint64_t deviceUntracked =
      actual.deviceCurrentAllocatedBytes - actual.backendAllocatedBytes;
  const uint64_t reserves =
      budget.pipelineReserveBytes + budget.runtimeOverheadReserveBytes;
  if (actual.deviceCurrentAllocatedBytes > metalBudget ||
      actual.devicePeakAllocatedBytes > metalBudget ||
      actual.backendPeakAllocatedBytes + reserves > metalBudget) {
    return fail(MemoryAuditError::HardBudgetExceeded,
                "actual Metal footprint or the backend's peak with the "
                "reserves exceeds hard budget",
                actual);
  }
  if (actual.externalDraftBytes > deviceUntracked)
    return fail(MemoryAuditError::BackendAccountingMismatch, "external draft exceeds device allocation", actual);
  if (backendUnclassified + (deviceUntracked - actual.externalDraftBytes) > reserves) {
    return fail(
        MemoryAuditError::RuntimeReserveExceeded,
        "pipeline and runtime allocations exceed their explicit reserve",
        actual);
  }
  // From what was measured, not the reserves, so that only the accounting is tested.
  const uint64_t predicted = actual.backendPeakAllocatedBytes + deviceUntracked;
  const uint64_t difference = actual.devicePeakAllocatedBytes > predicted
                                  ? actual.devicePeakAllocatedBytes - predicted
                                  : predicted - actual.devicePeakAllocatedBytes;
  const uint64_t basisPoints = difference * 10'000 / predicted;
  if (basisPoints > kMaximumDevicePeakDeviationBasisPoints) {
    return fail(MemoryAuditError::DevicePeakDeviation,
                "Metal's device peak differs by more than 5% from the "
                "backend's peak plus the memory outside its buffers",
                actual);
  }

  MemoryAuditResult result;
  result.valid = true;
  result.message = "actual Metal memory fits immutable plan";
  result.actual = actual;
  result.categorizedBytes = categorized;
  result.backendUnclassifiedBytes = backendUnclassified;
  result.deviceUntrackedBytes = deviceUntracked;
  result.devicePeakDeviationBasisPoints = static_cast<uint32_t>(basisPoints);
  result.actualHeadroomBytes = metalBudget - actual.devicePeakAllocatedBytes;
  return result;
}

void writeJson(json::Writer &w, const MemoryAuditResult &audit) {
  w.object([&] {
    w.field("scope", "startup_warmup")
        .field("valid", audit.valid)
        .field("error", memoryAuditErrorName(audit.error))
        .field("categorized_bytes", audit.categorizedBytes)
        .field("backend_unclassified_bytes", audit.backendUnclassifiedBytes)
        .field("device_untracked_bytes", audit.deviceUntrackedBytes)
        .field("device_peak_deviation_basis_points", audit.devicePeakDeviationBasisPoints)
        .field("actual_headroom_bytes", audit.actualHeadroomBytes)
        .field("backend_allocated_bytes", audit.actual.backendAllocatedBytes)
        .field("device_current_allocated_bytes", audit.actual.deviceCurrentAllocatedBytes)
        .field("device_peak_allocated_bytes", audit.actual.devicePeakAllocatedBytes)
        .field("backend_peak_allocated_bytes", audit.actual.backendPeakAllocatedBytes);
  });
}

std::string MemoryAuditResult::describe() const {
  std::ostringstream out;
  out << (valid ? "memory audit valid" : "memory audit failed") << " ["
      << memoryAuditErrorName(error) << "]: " << message
      << "; peak=" << actual.devicePeakAllocatedBytes
      << "; backend_peak=" << actual.backendPeakAllocatedBytes
      << "; headroom=" << actualHeadroomBytes;
  return out.str();
}

} // namespace splash::engine

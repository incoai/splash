#include "engine/MemoryAudit.hpp"
#include "Checked.hpp"
#include "engine/Json.hpp"

#include <algorithm>
#include <limits>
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
  case MemoryAuditError::ArithmeticOverflow:
    return "arithmetic_overflow";
  }
  return "unknown";
}

MemoryAuditResult auditActualMemory(const EngineMemoryPlan &plan,
                                    ActualMemoryReport actual) {
  const EngineMemoryBreakdown &budget = plan.breakdown();
  // Vision weights are absent without a vision tower. Loading already
  // requires them for a model with vision.
  if (!actual.targetWeightsBytes || !actual.draftWeightsBytes ||
      !actual.stateAllocatedBytes || !actual.sharedPrefillBytes ||
      !actual.sharedDecodeBytes || !actual.kvAllocatedBytes ||
      !actual.backendAllocatedBytes || !actual.deviceCurrentAllocatedBytes ||
      !actual.devicePeakAllocatedBytes || !actual.backendPeakAllocatedBytes) {
    return fail(MemoryAuditError::MissingMeasurement,
                "warmup memory report is incomplete", actual);
  }

  // The plan takes the weight categories from what loaded, so they are
  // counted but have no bound of their own. A buffer a loader does not report
  // is unclassified backend memory, which the pipeline and runtime reserves
  // bound; only the arenas, KV storage, the readers of spilled KV and their
  // tables, the disk tier's state staging, the Neural Engine split and the
  // streamed table have planned category bounds.
  uint64_t categorized = 0;
  for (const uint64_t weights : {actual.targetWeightsBytes,
                                 actual.draftWeightsBytes,
                                 actual.visionWeightsBytes}) {
    if (!checkedAdd(categorized, weights, categorized)) {
      return fail(MemoryAuditError::ArithmeticOverflow,
                  "categorized memory sum overflowed", actual);
    }
  }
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
    if (!checkedAdd(categorized, category.actual, categorized)) {
      return fail(MemoryAuditError::ArithmeticOverflow,
                  "categorized memory sum overflowed", actual);
    }
  }
  // The streamed table's row cache is host memory: bounded by its plan like
  // the categories, but outside Metal's footprint. Where the plan priced it
  // outside the Metal budget (the host rule keeps it), it takes no part of
  // the hard budget here; where the plan charged it among the fixed runtime,
  // it takes its part beside Metal's footprint.
  if (actual.streamedTableBytes > budget.streamedTableBytes) {
    std::ostringstream message;
    message << "streamed table actual bytes " << actual.streamedTableBytes
            << " exceed planned bytes " << budget.streamedTableBytes;
    return fail(MemoryAuditError::CategoryExceedsPlan, message.str(), actual);
  }
  const uint64_t metalBudget =
      budget.tableOutsideMetal
          ? budget.hardBudgetBytes
          : budget.hardBudgetBytes -
                std::min(budget.hardBudgetBytes, actual.streamedTableBytes);
  uint64_t dynamic = 0;
  for (const uint64_t bytes : {actual.stateAllocatedBytes, actual.kvAllocatedBytes, actual.spilledKvHotBytes,
                               actual.spilledKvStagingBytes, actual.spilledKvTableBytes})
    if (!checkedAdd(dynamic, bytes, dynamic)) {
      return fail(MemoryAuditError::ArithmeticOverflow,
                  "elastic memory sum overflowed", actual);
    }
  if (!checkedAdd(categorized, actual.stateAllocatedBytes, categorized)) {
    return fail(MemoryAuditError::ArithmeticOverflow,
                "elastic memory sum overflowed", actual);
  }
  // The expert store starts at its floor, the chunks above it the plan's
  // all the same (hostHeldBackBytes): until it grows into them, state and
  // KV may take what it has not, which the ledger takes back for its growth.
  const uint64_t weightsGrown = actual.targetWeightsBytes > budget.targetWeightsBytes
                                    ? actual.targetWeightsBytes - budget.targetWeightsBytes
                                    : 0;
  const uint64_t ungrownBytes = budget.hostHeldBackBytes > weightsGrown ? budget.hostHeldBackBytes - weightsGrown : 0;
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

  uint64_t backendUnclassified = actual.backendAllocatedBytes - categorized;
  uint64_t deviceUntracked =
      actual.deviceCurrentAllocatedBytes - actual.backendAllocatedBytes;
  // The reserve the plan charged: a loaded start's measured untracked memory
  // (RuntimeResources), a plan made before its model loads the compile-time
  // bound the footprint defaults to. The audit bounds the unclassified memory
  // and the peak beside it by that reserve, the one the plan's fixed runtime
  // and the governor charge, so that a budget holding the plan holds its audit.
  const uint64_t reserves = budget.untrackedReserveBytes;
  uint64_t backendPeakWithReserves = 0;
  if (!checkedAdd(actual.backendPeakAllocatedBytes, reserves,
                  backendPeakWithReserves)) {
    return fail(MemoryAuditError::ArithmeticOverflow,
                "backend peak with the reserves overflowed", actual);
  }
  if (actual.deviceCurrentAllocatedBytes > metalBudget ||
      actual.devicePeakAllocatedBytes > metalBudget ||
      backendPeakWithReserves > metalBudget) {
    return fail(MemoryAuditError::HardBudgetExceeded,
                "actual Metal footprint or the backend's peak with the "
                "reserves exceeds hard budget",
                actual);
  }
  uint64_t unclassified = 0;
  if (!checkedAdd(backendUnclassified, deviceUntracked, unclassified)) {
    return fail(MemoryAuditError::ArithmeticOverflow,
                "unclassified memory sum overflowed", actual);
  }
  if (unclassified > reserves) {
    return fail(
        MemoryAuditError::RuntimeReserveExceeded,
        "pipeline and runtime allocations exceed their explicit reserve",
        actual);
  }
  // Metal's device peak holds the backend's buffers at their peak and the
  // memory outside them (pipelines, driver allocations). Predict it from the
  // backend's own peak and that memory as measured, rather than the reserves
  // that bound it, so that the rule measures the accounting rather than the
  // reserves' unused part. Within the reserves, the sum cannot overflow.
  const uint64_t predicted = actual.backendPeakAllocatedBytes + deviceUntracked;
  uint64_t difference = actual.devicePeakAllocatedBytes > predicted
                            ? actual.devicePeakAllocatedBytes - predicted
                            : predicted - actual.devicePeakAllocatedBytes;
  uint64_t basisPoints =
      difference > std::numeric_limits<uint64_t>::max() / 10'000
          ? std::numeric_limits<uint64_t>::max()
          : difference * 10'000 / predicted;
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

#pragma once

#include "engine/MemoryPlan.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace splash::json {
class Writer;
} // namespace splash::json

namespace splash::engine {

enum class MemoryAuditError {
    None,
    MissingMeasurement,
    CategoryExceedsPlan,
    BackendAccountingMismatch,
    RuntimeReserveExceeded,
    HardBudgetExceeded,
    DevicePeakDeviation,
};

[[nodiscard]] std::string_view memoryAuditErrorName(
    MemoryAuditError error);

struct ActualMemoryReport {
    uint64_t targetWeightsBytes = 0;
    uint64_t draftWeightsBytes = 0;
    uint64_t visionWeightsBytes = 0;
    // Unique allocations across active lanes, cached states and idle buffers.
    uint64_t stateAllocatedBytes = 0;
    uint64_t sharedPrefillBytes = 0;
    uint64_t sharedDecodeBytes = 0;
    uint64_t kvAllocatedBytes = 0;
    // Zero for a target that can't spill KV (KvSpillPlan).
    uint64_t spilledKvHotBytes = 0;
    uint64_t spilledKvStagingBytes = 0;
    uint64_t spilledKvTableBytes = 0;
    uint64_t stateStagingBytes = 0;
    uint64_t aneFfnBytes = 0;
    // Host memory outside Metal's (--ple-memory).
    uint64_t streamedTableBytes = 0;
    uint64_t hostDraftBytes = 0, externalDraftBytes = 0;

    uint64_t backendAllocatedBytes = 0;
    uint64_t deviceCurrentAllocatedBytes = 0;
    uint64_t devicePeakAllocatedBytes = 0;
    // Both peaks count since the weights began to load (restartPeaks).
    uint64_t backendPeakAllocatedBytes = 0;
};

struct MemoryAuditResult {
    bool valid = false;
    MemoryAuditError error = MemoryAuditError::None;
    std::string message;
    ActualMemoryReport actual;
    uint64_t categorizedBytes = 0;
    uint64_t backendUnclassifiedBytes = 0;
    uint64_t deviceUntrackedBytes = 0;
    uint32_t devicePeakDeviationBasisPoints = 0;
    uint64_t actualHeadroomBytes = 0;

    [[nodiscard]] std::string describe() const;
};

void writeJson(json::Writer &w, const MemoryAuditResult &audit);

inline constexpr uint32_t kMaximumDevicePeakDeviationBasisPoints = 500;

[[nodiscard]] MemoryAuditResult auditActualMemory(
    const EngineMemoryPlan &plan, ActualMemoryReport actual);

}  // namespace splash::engine

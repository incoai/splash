#pragma once

#include "ops/DraftAttention.hpp"
#include "ops/GDN.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/Linear.hpp"
#include "ops/MessageGate.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RelativeAttention.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops {

// The kernels of a target's layers whose choice follows a decode step's rows; `trellis` for oQh projections.
struct DecodeRowKernels final {
  bool messageGates = false;
  bool hyperNorms = false;
  bool decodeInt8 = false;
  bool trellis = false;
};

// Immutable; owned by the runtime and borrowed by models.
class ExecutionPlans final {
public:
  explicit ExecutionPlans(const DeviceCapabilities &device, Int8Activations int8Activations);
  // A decode step takes no int8 prefill path (StepKind), but for a target of Int8Activations::EveryStep.
  [[nodiscard]] const Linear &linear() const noexcept { return linear_; }
  [[nodiscard]] const Linear &decodeLinear() const noexcept { return decodeLinear_; }
  // A draft's activations stay in bf16.
  [[nodiscard]] const Linear &draftLinear() const noexcept { return draftLinear_; }
  [[nodiscard]] const Linear &draftDecodeLinear() const noexcept { return draftDecodeLinear_; }
  // A score request's prefill chunk's plans (POST /v1/score): split-free in
  // bf16 activations (Linear::splitFree), so its logits do not depend on the
  // rows that share its ragged prefill or where the prefix cache resumes it.
  // Its plans bind the chunk's prefill buffers, which hold the prefill
  // budget's rows, and no split partials or table.
  [[nodiscard]] const Linear &scoreLinear() const noexcept { return scoreLinear_; }
  [[nodiscard]] const KernelCalibration &calibration() const noexcept { return linear_.calibration(); }
  // The start's precision line. It names the int8 paths taken so far: all of them once warmup has planned every class.
  [[nodiscard]] std::string activationsDescription(kv::Layout layout, uint32_t queryHeads, uint32_t contextTokens,
                                                   std::span<const AttentionVariant> paged,
                                                   std::span<const RelativeAttentionVariant> relative) const;
  // The first rows of each class of chunks that runs kernels no smaller chunk does. Warmup must run one of each class,
  // or the kernels are compiled while a request waits.
  [[nodiscard]] std::vector<uint32_t>
  prefillRowClasses(std::optional<std::pair<MoeShape, uint32_t>> moe, bool hyperNorms = false) const;
  // The first rows of each class of decode steps that run the same kernels but for attention and GDN, which follow the
  // lane cap. Every class is timed at start, so finer ones cost start time.
  [[nodiscard]] std::vector<uint32_t> decodeRowClasses(uint32_t mostRows,
                                                       std::optional<std::pair<MoeShape, uint32_t>> moe,
                                                       DecodeRowKernels kernels = {}) const;
  // The classes a start prices from the line between their neighbours (model::StepCosts).
  [[nodiscard]] std::vector<uint32_t> betweenRowClasses(bool trellis = false) const;

  // `capacity` is the workspace bound to the command. `splitFree`, here and below, plans a score request's chunk: one
  // history split a sequence, GDN scans by tokens, one worker a gate tile, staged expert tiles, and no INT8.
  [[nodiscard]] AttentionPlan attention(std::span<const kv::ChunkedPrefillParams> sequences, uint32_t queryHeads,
                                        kv::Layout layout, AttentionWorkspace capacity, StepKind step,
                                        AttentionVariant variant = {}, bool splitFree = false) const;
  [[nodiscard]] DraftAttentionPlan draftAttention(
      DraftAttentionShape shape, uint32_t lanes) const;
  // A lane's rows of a draft's step. Alone, those past eight cost neural accelerators little: passes wait for weights.
  [[nodiscard]] uint32_t draftBlockRows(uint32_t longest, uint32_t lanes) const noexcept {
    return lanes == 1 && calibration().matmulLanes == MatmulLanes::Quads ? longest : SPLASH_DRAFT_QUERY_ROWS;
  }
  // The most rows of a draft's step of up to `lanes` lanes.
  [[nodiscard]] uint32_t draftStepRows(uint32_t longest, uint32_t lanes) const noexcept {
    return std::max(draftBlockRows(longest, 1), lanes * SPLASH_DRAFT_QUERY_ROWS);
  }
  [[nodiscard]] uint32_t draftSelectorShards(uint32_t lanes, uint32_t positions) const;
  // Per threadgroup.
  [[nodiscard]] uint32_t gdnDecodeSimdgroups(const GdnShape &shape, uint32_t lanes) const;
  [[nodiscard]] GdnPrefillPlan gdnPrefill(const GdnShape &shape, bool splitFree = false) const;
  [[nodiscard]] uint32_t hyperNormGroupRows(uint32_t rows) const;
  // A hyper-connected target's streams, in every step, round to bf16 where a prompt's activations may to int8.
  [[nodiscard]] FloatOutput hyperStreamElement() const noexcept {
    return int8PrefillPaths(calibration(), linear_.int8Activations(), StepKind::Prefill) ? FloatOutput::BFloat16
                                                                                         : FloatOutput::Float32;
  }
  [[nodiscard]] MessageGatePlan messageGate(uint32_t formatId, uint32_t gates, uint32_t rows,
                                            bool splitFree = false) const;
  // Whether a prompt sequence's rows select among that many blocks by INT8 codes (BlockIndexer::addSelect).
  [[nodiscard]] bool indexerCodes(uint32_t rows, uint64_t blocks) const noexcept;
  [[nodiscard]] MoePlan moe(MoeShape shape, uint32_t routerFormat, uint32_t rows,
                            StepKind step, bool splitFree = false) const;

  // One prompt sequence's partials, and a decode step's of up to `lanes` lanes.
  [[nodiscard]] AttentionWorkspace sequenceAttentionWorkspace(uint32_t queryHeads, kv::Layout layout) const;
  [[nodiscard]] AttentionWorkspace stepAttentionWorkspace(uint32_t queryHeads, kv::Layout layout, uint32_t lanes) const;
  [[nodiscard]] DraftAttentionWorkspace draftAttentionWorkspacePerLane(
      DraftAttentionShape shape) const;
  // Holds every plan of 1 to `maximumRows` rows, not just the largest.
  [[nodiscard]] MoeWorkspace moeWorkspace(MoeShape shape, uint32_t routerFormat, uint32_t maximumRows,
                                          StepKind step) const;

private:
  std::shared_ptr<Int8PathsTaken> taken_;
  Linear linear_;
  Linear decodeLinear_;
  Linear draftLinear_;
  Linear draftDecodeLinear_;
  Linear scoreLinear_;
};

} // namespace splash::ops

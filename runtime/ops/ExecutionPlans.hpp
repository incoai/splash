#pragma once

#include "ops/DraftAttention.hpp"
#include "ops/GDN.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/Linear.hpp"
#include "ops/MessageGate.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RelativeAttention.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops {

// The kernels whose choice a decode step's rows move, where a target's
// layers run them (ExecutionPlans::decodeRowClasses), beside its projections'
// plans and MoE blocks': message gates (MessageGate::plan) and
// hyper-connection mix norms (HyperConnection::normGroupRows), as
// its layout states them; and the int8 decode tiles where its projections'
// plans run them (UnitFormats::decodeInt8Takes: rotated PQ2_0), whose row
// groups grow with a step's rows past the decode tiles' (stagedStorageRows).
// `trellis` asks for the classes that price the steps of a target with oQh
// projections (ProjectionShape::trellis): those past the decode tiles' rows
// compute whole halves of the prefill tile (trellisStorageRows), where its
// other projections still run every class's kernels.
struct DecodeRowKernels final {
  bool messageGates = false;
  bool hyperNorms = false;
  bool decodeInt8 = false;
  bool trellis = false;
};

// The device's plans of every operator a model runs, at the runtime's
// Int8Activations, which its Linear holds and its attention plans read too.
// One runtime owns this object and production models borrow it; it never
// changes after creation.
class ExecutionPlans final {
public:
  explicit ExecutionPlans(const DeviceCapabilities &device, Int8Activations int8Activations);
  // A prefill chunk's plans, and a decode step's, which take no int8 prefill
  // path whatever its rows (StepKind).
  [[nodiscard]] const Linear &linear() const noexcept { return linear_; }
  [[nodiscard]] const Linear &decodeLinear() const noexcept { return decodeLinear_; }
  // A DFlash2 draft's plans: linear()'s in bf16 activations
  // (Int8Activations::Off), so no prefill chunk runs the int8 prefill tile.
  // The draft's prefill gains nothing from it, while its context projection,
  // the widest a prefill runs, would size the tile's scratch: 38 MB on
  // Qwen3.6-35B-A3B GGUF, whose own projections never take the tile.
  [[nodiscard]] const Linear &draftLinear() const noexcept { return draftLinear_; }
  // The draft's plans of a decode step's rows (its context projections over the
  // step's rows, DFlashDraft::addContextCommit): draftLinear's in a decode step,
  // the same plans on Apple10 and Apple11 (prefillTakes).
  [[nodiscard]] const Linear &draftDecodeLinear() const noexcept { return draftDecodeLinear_; }
  // A score request's prefill chunk's plans (POST /v1/score): split-free in
  // bf16 activations (Linear::splitFree), so its logits do not depend on the
  // rows that share its ragged prefill or where the prefix cache resumes it.
  // Its plans bind the chunk's prefill buffers, which hold the prefill
  // budget's rows, and no split partials or table.
  [[nodiscard]] const Linear &scoreLinear() const noexcept { return scoreLinear_; }
  [[nodiscard]] const KernelCalibration &calibration() const noexcept { return linear_.calibration(); }
  // What the target's plans round to int8 activations, as the start's
  // precision line names it: `bf16` with int8 activations off; else `auto`
  // and the int8 paths its plans have selected so far (Int8PathsTaken),
  // which the start reads once warmup has planned every class of chunk and
  // step, and whether its attention of `queryHeads` over `layout`'s pages, in its `paged`
  // and `relative` variants, scores INT8 queries at the end of a context of
  // `contextTokens`.
  [[nodiscard]] std::string activationsDescription(kv::Layout layout, uint32_t queryHeads, uint32_t contextTokens,
                                                   std::span<const AttentionVariant> paged,
                                                   std::span<const RelativeAttentionVariant> relative) const;
  // The fewest rows of each class of prefill chunk whose projections or MoE
  // experts run kernels of their own: each staged tile height a chunk takes,
  // the prefill tile, each set of expert passes that neither a class before
  // nor the chunk of the most rows runs, where `moe` names a MoE target's
  // blocks' shape and router format, and with `hyperNorms`, a hyper-connected
  // target's, each kernel of its mix norms (HyperConnection::normGroupRows;
  // ExecutionPlans.cpp); but not a class the most rows start, whose chunk is
  // warmup's of the most rows.
  // Startup warmup runs a chunk of each and one of the most rows;
  // kernel-selection checks that they select every projection and float
  // tile, MoE expert passes and router tile and hyper-connection mix norm a
  // chunk of any rows selects, and the kernels its prefill attention runs
  // after each history it plans.
  [[nodiscard]] std::vector<uint32_t>
  prefillRowClasses(std::optional<std::pair<MoeShape, uint32_t>> moe, bool hyperNorms = false) const;
  // The fewest rows of each class of decode step of up to `mostRows` rows,
  // at most SPLASH_MAXIMUM_STEP_ROWS, whose kernels it picks by its rows: its
  // projections' tile and staged height, as prefillRowClasses walks them, each
  // 128 rows of the prefill tile past the decode tiles' and, where `kernels` says
  // its projections take them, the int8 decode tiles' row groups, the rows'
  // part of a float projection's tile (floatTileRows), and a MoE target's
  // plan (selectMoe), its router's float tile among it, and whether the
  // step is narrow (MoePlan::narrow) where `moe` names its blocks' shape and
  // router format, and the kernels `kernels` says its layers run that follow
  // its rows: its message gates' tiles (MessageGate::plan) and its
  // hyper-connection mix norms' kernel (HyperConnection::normGroupRows).
  // A decode step's attention and GDN kernels follow its lane cap, not
  // its rows; its norms and heads follow its projections' plans. The choice
  // of a cycle's rows prices a class by a step of its last rows
  // (model::StepCosts), and the start creates that step's kernels alone, so
  // a class holds no kernel change; kernel-selection checks the tiles and
  // heights that would.
  [[nodiscard]] std::vector<uint32_t> decodeRowClasses(uint32_t mostRows,
                                                       std::optional<std::pair<MoeShape, uint32_t>> moe,
                                                       DecodeRowKernels kernels = {}) const;
  // The fewest rows of the classes among them whose projections run the tile
  // of the classes about them at another height alone: on Apple9 those of the
  // staged tile past the register tile's rows, and of its row groups, but the
  // first and last of each. Their steps cost about the rows they store, so
  // that a start measures none (model::StepCosts). A target of oQh projections
  // (DecodeRowKernels::trellis) has none of those row groups', whose rows its
  // prefill tile does not follow (decodeRowClasses).
  [[nodiscard]] std::vector<uint32_t> betweenRowClasses(bool trellis = false) const;

  // The attention of a command's sequences (PagedAttention::plan) whose
  // dispatches fit `capacity`, the workspace bound to it; `splitFree`, a
  // score request's chunk's, with one history split a sequence.
  [[nodiscard]] AttentionPlan attention(std::span<const kv::ChunkedPrefillParams> sequences, uint32_t queryHeads,
                                        kv::Layout layout, AttentionWorkspace capacity, StepKind step,
                                        AttentionVariant variant = {}, bool splitFree = false) const;
  [[nodiscard]] DraftAttentionPlan draftAttention(
      DraftAttentionShape shape, uint32_t lanes) const;
  // The shards of each proposal row's top-16 in a draft step of `lanes`
  // lanes (DraftSelector::shards).
  [[nodiscard]] uint32_t draftSelectorShards(uint32_t lanes) const;
  // The simdgroups of each threadgroup of a decode step's GDN over `lanes`
  // lanes (GDN::decodeSimdgroups).
  [[nodiscard]] uint32_t gdnDecodeSimdgroups(const GdnShape &shape, uint32_t lanes) const;
  // How a prompt's GDN layers scan: in blocks from
  // GdnKernelCalibration::prefillBlockRowsPerCore rows a core, and two blocks at
  // least; `splitFree`, a score request's chunk's, by tokens at any rows, since
  // a run's blocks start with its first row and round otherwise than one that
  // starts elsewhere.
  [[nodiscard]] GdnPrefillPlan gdnPrefill(bool splitFree = false) const;
  // The rows each threadgroup of a hyper-connection mix norm of `rows` rows
  // takes (HyperConnection::normGroupRows).
  [[nodiscard]] uint32_t hyperNormGroupRows(uint32_t rows) const;
  // The plan of a call of `gates` message gates of `rows` rows of weights in
  // `formatId` (MessageGate::plan); `splitFree`, a score request's chunk's, one
  // worker a tile's down projection on the register tiles at any rows, since
  // the workers' shares change the order a row's sums are added in.
  [[nodiscard]] MessageGatePlan messageGate(uint32_t formatId, uint32_t gates, uint32_t rows,
                                            bool splitFree = false) const;
  // The plan of `rows` rows of `step`'s work through a MoE target's blocks,
  // whose routers are in `routerFormat` (moeRouterFormat).
  // `splitFree`, a score request's chunk's: staged expert tiles and no int8
  // passes (MoeConfig::stagedTiles), as its projections take no int8 tile.
  [[nodiscard]] MoePlan moe(MoeShape shape, uint32_t routerFormat, uint32_t rows,
                            StepKind step, bool splitFree = false) const;

  // The attention workspace that holds any one sequence's partials, a
  // prompt chunk's; and a decode step's of up to `lanes` lanes
  // (PagedAttention::stepSlots).
  [[nodiscard]] AttentionWorkspace sequenceAttentionWorkspace(uint32_t queryHeads, kv::Layout layout) const;
  [[nodiscard]] AttentionWorkspace stepAttentionWorkspace(uint32_t queryHeads, kv::Layout layout, uint32_t lanes) const;
  [[nodiscard]] DraftAttentionWorkspace draftAttentionWorkspacePerLane(
      DraftAttentionShape shape) const;
  // The workspace of every MoE plan of 1 to `maximumRows` rows of `step`'s
  // work, not just the most: a prompt chunk's, or a decode step's of its
  // lanes' packed rows (moe).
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

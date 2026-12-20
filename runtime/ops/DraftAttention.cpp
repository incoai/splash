#include "ops/DraftAttention.hpp"

#include "metal/abi/DraftAttention.h"
#include "metal/abi/RoPE.h"
#include "ops/BufferExtent.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kMaximumLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
constexpr uint32_t kRows = SPLASH_DRAFT_QUERY_ROWS;
// A lane's RoPE rows hold its verify block's positions: its draft's rows take
// up to kRopeRows (8 or 16), and its context commit one per row it retains.
constexpr uint32_t kRopeRows = SPLASH_TARGET_VERIFY_ROWS;
constexpr uint32_t kWindow = SPLASH_DRAFT_SLIDING_WINDOW;
constexpr uint32_t kThreads = metal::CommandGraph::kDefaultThreads;
constexpr uint32_t kWindowThreads = SPLASH_DRAFT_CONTEXT_SIMDGROUPS * 32;
// Each split leaves a partial of its attention rows x (head dimensions + max
// + sum) fp32 values behind the grouped queries.
constexpr uint32_t kMostSplits = SPLASH_DRAFT_ATTENTION_MOST_SPLITS;

// Dispatch width of one surrounding phase per lane: one 256-thread group per
// 256 elements and at least one group per whole-group task.
uint32_t phaseGroups(uint64_t elements, uint32_t tasks = 0) {
  return static_cast<uint32_t>(
      std::max<uint64_t>((elements + kThreads - 1) / kThreads, tasks));
}

// The grouped query rows alone, without the split partials behind them.
uint64_t queryRowsBytes(const DraftAttentionPlan &plan) {
  return uint64_t{plan.lanes()} * plan.shape().queryRows * plan.shape().attentionSize * 2;
}

// One lane's keys, or values, of one layer: the kernels place a position in
// slot position % kWindow of each KV head's ring.
uint64_t ringBytes(DraftAttentionShape shape) {
  return uint64_t{shape.kvHeads} * kWindow * shape.headDimension * 2;
}

// A table of each of `lanes` lanes' key and value rings (laneTable).
void requireRings(const LaneTable &rings, uint32_t lanes, DraftAttentionShape shape) {
  requireLaneTable(rings, lanes, {{ringBytes(shape), "draft key ring"}, {ringBytes(shape), "draft value ring"}});
}

// What the context writers read: the key and value rows up to `rows`, the
// key norm and the rows' RoPE tables up to `ropeRows`
// (kernels/common/draft_context_kv.h).
void requireContextInputs(const metal::MetalBuffer &contextKv,
                          const metal::MetalBuffer &keyNorm,
                          const metal::MetalBuffer &ropeCos,
                          const metal::MetalBuffer &ropeSin, uint64_t rows,
                          uint64_t ropeRows, DraftAttentionShape shape) {
  requireBytes(contextKv, rows * (shape.qkvSize - shape.attentionSize) * 2, "draft context K/V");
  requireBytes(keyNorm, uint64_t{shape.headDimension} * 2, "draft key norm");
  const uint64_t ropeBytes = ropeRows * SPLASH_DRAFT_ROPE_PAIRS * 4;
  requireBytes(ropeCos, ropeBytes, "draft RoPE cosine");
  requireBytes(ropeSin, ropeBytes, "draft RoPE sine");
}

// The threadgroups of a context window transfer, one simdgroup per row and
// 64-value group, after checking its buffers.
metal::DispatchSize windowGroups(const metal::MetalBuffer &context, const metal::MetalBuffer &window,
                                 uint32_t rows, uint32_t width) {
  const uint64_t windowBytes = DraftAttention::contextWindowBytes(width);
  if (!rows || rows > kWindow)
    throw std::invalid_argument("a context window holds one ring's rows");
  requireBytes(context, uint64_t{rows} * width * 2, "draft context rows");
  requireBytes(window, windowBytes, "draft context window");
  const uint64_t tasks = uint64_t{rows} * (width / SPLASH_DRAFT_CONTEXT_GROUP);
  return {(tasks + SPLASH_DRAFT_CONTEXT_SIMDGROUPS - 1) / SPLASH_DRAFT_CONTEXT_SIMDGROUPS, 1, 1};
}

void requireLanes(uint32_t lanes) {
  if (!lanes || lanes > kMaximumLanes)
    throw std::invalid_argument("invalid draft batch width");
}

// A draft attention the kernels are built for (metal/abi/DraftAttention.h):
// one of their head pairs, causal or not, over a hidden state of any whole
// number of convolution groups.
// The head pairs the draft kernels are compiled for (SPLASH_DRAFT_HEAD_PAIRS)
// and their kernels' name suffixes: a pair's, and its context writers', which
// read the KV heads alone.
struct CompiledDraftHeads final {
  uint32_t queryHeads;
  uint32_t kvHeads;
  uint32_t queryRows;
  uint32_t groupQueryHeads;
  std::string_view suffix;
  std::string_view kvSuffix;
};
#define SPLASH_COMPILED_DRAFT_HEADS(q, kv, rows, gq, suffix, kv_suffix) \
  CompiledDraftHeads{q, kv, rows, gq, #suffix, #kv_suffix},
constexpr std::array kCompiledDraftHeads{SPLASH_DRAFT_HEAD_PAIRS(SPLASH_COMPILED_DRAFT_HEADS)};
#undef SPLASH_COMPILED_DRAFT_HEADS

const CompiledDraftHeads *compiledHeads(DraftAttentionShape shape) {
  for (const CompiledDraftHeads &compiled : kCompiledDraftHeads)
    if (compiled.queryHeads == shape.queryHeads && compiled.kvHeads == shape.kvHeads &&
        compiled.queryRows == shape.queryRows)
      return &compiled;
  return nullptr;
}

// Whether the kernels that compute a shape's q/k norms are compiled for
// their epsilon: every pair's for SPLASH_RMS_EPSILON, and the first pair's
// for 1e-5 as well (metal/abi/DraftAttention.h).
bool normsCompiled(DraftAttentionShape shape) {
  return shape.epsilon == SPLASH_RMS_EPSILON ||
         (shape.epsilon == SPLASH_RMS_EPSILON_E5 && shape.queryHeads == SPLASH_DRAFT_QUERY_HEADS &&
          shape.kvHeads == SPLASH_DRAFT_KV_HEADS);
}

void requireCompiledShape(DraftAttentionShape shape) {
  const bool validTaps = shape.convTaps == 2u || shape.convTaps == 4u;
  const DraftAttentionShape compiled{shape.hiddenSize,
                                     draft_dynamic_width(shape.hiddenSize, shape.convTaps),
                                     draft_qkv_width(shape.queryHeads, shape.kvHeads),
                                     draft_attention_width(shape.queryHeads),
                                     shape.queryHeads,
                                     shape.kvHeads,
                                     SPLASH_DRAFT_HEAD_DIMENSION,
                                     shape.causal,
                                     shape.epsilon,
                                     shape.convTaps,
                                     shape.queryRows};
  if (!shape.hiddenSize || shape.hiddenSize % SPLASH_DRAFT_CONVOLUTION_GROUP || !validTaps ||
      !compiledHeads(shape) || shape != compiled || !normsCompiled(shape))
    throw std::invalid_argument("unsupported compiled draft attention shape");
}

// A draft kernel's name for the shape: its head pair's suffix, or its KV
// suffix for a context writer (kvOnly); optional _nope for NoPE layers.
std::string kernelName(std::string_view name, DraftAttentionShape shape, bool kvOnly = false, bool useRope = true) {
  const CompiledDraftHeads &compiled = *compiledHeads(shape);
  return std::string(name) + std::string(kvOnly ? compiled.kvSuffix : compiled.suffix) + (useRope ? "" : "_nope");
}

// The name of a draft kernel that computes the shape's q/k norms, of the bf16
// weights `norm`: its kernelName, then its norm's epsilon's suffix
// (normKernel).
std::string normKernelName(std::string_view name, DraftAttentionShape shape, const metal::MetalBuffer &norm,
                           bool kvOnly = false, bool useRope = true) {
  if (!useRope && shape.epsilon != SPLASH_RMS_EPSILON)
    throw std::invalid_argument("NoPE draft kernels are compiled only for the default RMS epsilon");
  return normKernel(kernelName(name, shape, kvOnly, useRope), {norm, false, shape.epsilon}, shape.headDimension);
}

} // namespace

DraftAttentionWorkspace DraftAttentionPlan::workspace() const noexcept {
  const uint64_t rows = uint64_t{lanes_} * shape_.queryRows;
  const uint64_t kvBytes = rows * shape_.kvHeads * shape_.headDimension * 2;
  const uint32_t groupQHeads = draft_group_query_heads(shape_.queryHeads, shape_.kvHeads);
  const uint64_t attentionM = uint64_t{groupQHeads} * shape_.queryRows;
  const uint64_t partialBytesPerGroup = attentionM * (SPLASH_DRAFT_HEAD_DIMENSION + 2) * sizeof(float);
  const uint64_t partialBytes =
      uint64_t{lanes_} * draft_query_groups(shape_.queryHeads, shape_.kvHeads) * splits_ * partialBytesPerGroup;
  return {rows * shape_.hiddenSize * 2, rows * shape_.qkvSize * 2,
          rows * shape_.attentionSize * 2 + partialBytes, kvBytes, kvBytes};
}

DraftAttentionPlan DraftAttention::plan(DraftAttentionShape shape, uint32_t lanes, uint32_t splits) {
  requireLanes(lanes);
  requireCompiledShape(shape);
  if (!splits || splits > kMostSplits)
    throw std::invalid_argument("a draft attention plan splits a ring into 1 to its tiles");
  return {shape, lanes, splits};
}

void DraftAttention::addConvolution(metal::CommandGraph &graph,
                                    DraftConvolutionBuffers buffers,
                                    const DraftAttentionPlan &plan,
                                    DraftConvolutionStage stage) {
  // Every stage has a case, so a new one fails -Wswitch here.
  uint32_t finish = 0;
  switch (stage) {
  case DraftConvolutionStage::Prepare:
    break;
  case DraftConvolutionStage::Residual:
    finish = 1;
    break;
  }
  const auto shape = plan.shape();
  const auto workspace = plan.workspace();
  const uint32_t groups = phaseGroups(uint64_t{shape.queryRows} * shape.hiddenSize);
  const uint32_t lanes = plan.lanes();
  requireBytes(buffers.input, workspace.convolutionBytes, "draft convolution input");
  requireBytes(buffers.output, workspace.convolutionBytes, "draft convolution output");
  requireBytes(buffers.residual, workspace.convolutionBytes, "draft convolution residual");
  requireBytes(buffers.dynamic, uint64_t{lanes} * shape.queryRows * shape.dynamicSize * 2, "draft dynamic convolution");
  requireBytes(buffers.weights,
               uint64_t{SPLASH_DRAFT_CONVOLUTION_STAGES} * shape.convTaps * shape.hiddenSize * 2,
               "draft convolution weight");
  const DraftConvBatchParams params{finish, shape.hiddenSize, shape.convTaps, shape.queryRows};
  graph.add("draft_conv",
            {std::move(buffers.input), std::move(buffers.dynamic),
             std::move(buffers.weights), std::move(buffers.residual),
             std::move(buffers.output)},
            params, {groups, lanes, 1});
}

void DraftAttention::addPrepare(metal::CommandGraph &graph,
                                DraftPrepareBuffers buffers,
                                const DraftAttentionPlan &plan,
                                bool useRope) {
  const auto shape = plan.shape();
  const auto workspace = plan.workspace();
  // The prepare kernel copies one element of the value rows per thread and
  // normalizes one (row, head) per group.
  const uint32_t groups = phaseGroups(
      uint64_t{shape.queryRows} * shape.kvHeads * shape.headDimension,
      shape.queryRows * (shape.queryHeads + shape.kvHeads));
  const uint32_t lanes = plan.lanes();
  requireBytes(buffers.qkv, workspace.qkvBytes, "draft q/k/v");
  requireBytes(buffers.groupedQueries, queryRowsBytes(plan), "draft grouped queries");
  requireBytes(buffers.queryKeys, workspace.queryKeysBytes, "draft query keys");
  requireBytes(buffers.queryValues, workspace.queryValuesBytes, "draft query values");
  requireBytes(buffers.queryNorm, uint64_t{shape.headDimension} * 2, "draft query norm");
  requireBytes(buffers.keyNorm, uint64_t{shape.headDimension} * 2, "draft key norm");
  const uint64_t ropeBytes = (uint64_t{lanes - 1} * kRopeRows + shape.queryRows) * SPLASH_DRAFT_ROPE_PAIRS * 4;
  requireBytes(buffers.ropeCos, ropeBytes, "draft RoPE cosine");
  requireBytes(buffers.ropeSin, ropeBytes, "draft RoPE sine");
  const std::string kernel = normKernelName("draft_attention_qkv", shape, buffers.queryNorm, false, useRope);
  graph.add(kernel,
            {std::move(buffers.qkv), std::move(buffers.groupedQueries),
             std::move(buffers.queryNorm), std::move(buffers.keyNorm),
             std::move(buffers.ropeCos), std::move(buffers.ropeSin),
             std::move(buffers.queryKeys), std::move(buffers.queryValues)},
            {groups, lanes, 1});
}

void DraftAttention::addDecode(metal::CommandGraph &graph, DraftDecodeAttentionBuffers buffers,
                               const metal::MetalBuffer &lengths, const DraftAttentionPlan &plan) {
  const auto shape = plan.shape();
  const auto workspace = plan.workspace();
  const uint32_t lanes = plan.lanes();
  requireBytes(buffers.groupedQueries, workspace.groupedQueriesBytes, "draft grouped queries");
  requireBytes(buffers.queryKeys, workspace.queryKeysBytes, "draft query keys");
  requireBytes(buffers.queryValues, workspace.queryValuesBytes, "draft query values");
  requireBytes(lengths, sizeof(DraftAttentionBatchParams), "draft attention lengths");
  requireRings(buffers.rings, lanes, shape);
  // A grid of the query groups (3 or 4 query heads per KV head).
  const uint32_t groups = draft_query_groups(shape.queryHeads, shape.kvHeads);
  graph.add(kernelName("draft_attention_bf16_split", shape) + (shape.causal ? "_causal" : ""),
            {buffers.groupedQueries, buffers.queryKeys, buffers.queryValues, lengths}, {groups, lanes, plan.splits()});
  graph.addresses(buffers.rings);
  graph.add(kernelName("draft_attention_bf16_reduce", shape), {buffers.groupedQueries, lengths}, {groups, lanes, 1});
}

void DraftAttention::writeLengths(const metal::MetalBuffer &lengths, std::span<const uint32_t> cacheLengths,
                                  const DraftAttentionPlan &plan) {
  const uint32_t lanes = plan.lanes();
  if (cacheLengths.size() != lanes)
    throw std::invalid_argument("invalid draft attention geometry");
  requireBytes(lengths, sizeof(DraftAttentionBatchParams), "draft attention lengths");
  DraftAttentionBatchParams params{kWindow, lanes, plan.splits(), {}};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (cacheLengths[lane] > SPLASH_MAXIMUM_CONTEXT_TOKENS)
      throw std::invalid_argument("draft attention cache length exceeds limit");
    params.cache_length[lane] = cacheLengths[lane];
  }
  void *contents = lengths.contents();
  if (!contents)
    throw std::invalid_argument("draft attention lengths are not visible to the host");
  std::memcpy(contents, &params, sizeof params);
}

void DraftAttention::addAhead(metal::CommandGraph &graph, metal::MetalBuffer retained, metal::MetalBuffer laneRows,
                              metal::MetalBuffer outputTokens, metal::MetalBuffer tokens, metal::MetalBuffer positions,
                              metal::MetalBuffer lengths, std::span<const uint32_t> starts, uint32_t maskToken,
                              const DraftAttentionPlan &plan) {
  const uint32_t lanes = plan.lanes();
  if (starts.size() != lanes)
    throw std::invalid_argument("a draft's step ahead takes a start position a lane");
  requireBytes(retained, uint64_t{lanes} * sizeof(uint32_t), "draft ahead retained counts");
  requireBytes(laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "draft ahead lane rows");
  requireBytes(tokens, uint64_t{lanes} * kRows * sizeof(uint32_t), "draft ahead tokens");
  requireBytes(positions, uint64_t{lanes} * kRopeRows * sizeof(uint32_t), "draft ahead positions");
  requireBytes(lengths, sizeof(DraftAttentionBatchParams), "draft attention lengths");
  DraftAheadParams params{lanes, maskToken, kWindow, plan.splits(),
                          static_cast<uint32_t>(outputTokens.sizeBytes() / sizeof(uint32_t)), {}};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (starts[lane] > SPLASH_MAXIMUM_CONTEXT_TOKENS)
      throw std::invalid_argument("draft attention cache length exceeds limit");
    params.position[lane] = starts[lane];
  }
  graph.add("draft_ahead",
            {std::move(retained), std::move(laneRows), std::move(outputTokens), std::move(tokens),
             std::move(positions), std::move(lengths)},
            params, {1, 1, 1}, {uint64_t{lanes} * kRopeRows, 1, 1});
}

void DraftAttention::addContextPrefill(
    metal::CommandGraph &graph, metal::MetalBuffer contextKv,
    metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
    metal::MetalBuffer ropeSin, metal::MetalBuffer keys,
    metal::MetalBuffer values, uint32_t tokens, uint32_t startPosition,
    DraftAttentionShape shape, bool useRope) {
  requireCompiledShape(shape);
  if (!tokens)
    throw std::invalid_argument("invalid draft context prefill geometry");
  requireContextInputs(contextKv, keyNorm, ropeCos, ropeSin, tokens, tokens, shape);
  requireBytes(keys, ringBytes(shape), "draft key ring");
  requireBytes(values, ringBytes(shape), "draft value ring");
  const DraftContextParams params{tokens, startPosition};
  const std::string kernel = normKernelName("prefill_draft_context_kv", shape, keyNorm, true, useRope);
  graph.add(kernel,
            {std::move(contextKv), std::move(keyNorm), std::move(ropeCos),
             std::move(ropeSin), std::move(keys), std::move(values)},
            params, {uint64_t{tokens} * shape.kvHeads, 1, 1});
}

void DraftAttention::addContextCommit(
    metal::CommandGraph &graph, metal::MetalBuffer contextKv,
    metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
    metal::MetalBuffer ropeSin, const LaneTable &rings,
    metal::MetalBuffer retainedRows, metal::MetalBuffer laneRows,
    std::span<const uint32_t> startPositions, const StepRows &step,
    DraftAttentionShape shape, bool useRope) {
  const auto lanes = static_cast<uint32_t>(startPositions.size());
  requireLanes(lanes);
  requireCompiledShape(shape);
  requireStepRows(step);
  if (step.lanes != lanes)
    throw std::invalid_argument("invalid draft context commit geometry");
  // Each lane commits up to its rows of the step, at most a verify block's:
  // its context rows among the step's, its RoPE rows from its lane's first.
  const uint64_t ropeRows = uint64_t{lanes - 1} * kRopeRows + step.laneCap;
  requireContextInputs(contextKv, keyNorm, ropeCos, ropeSin, step.rows, ropeRows, shape);
  requireBytes(retainedRows, uint64_t{lanes} * sizeof(uint32_t), "draft retained rows");
  requireBytes(laneRows, uint64_t{lanes} * sizeof(LaneRows), "draft lane rows");
  requireRings(rings, lanes, shape);
  DraftContextBatchParams params{};
  std::copy(startPositions.begin(), startPositions.end(),
            std::begin(params.start_position));
  const std::string kernel = normKernelName("draft_context_kv_commit", shape, keyNorm, true, useRope);
  graph.add(kernel,
            {std::move(contextKv), std::move(keyNorm), std::move(ropeCos), std::move(ropeSin),
             std::move(retainedRows), std::move(laneRows)},
            params, {uint64_t{step.laneCap} * shape.kvHeads, lanes, 1});
  graph.addresses(rings, true);
}

uint64_t DraftAttention::contextWindowBytes(uint32_t width) {
  if (!width || width % SPLASH_DRAFT_CONTEXT_GROUP)
    throw std::invalid_argument("draft context rows are whole 64-value groups");
  return draft_context_window_bytes(width);
}

void DraftAttention::addWindowStore(metal::CommandGraph &graph,
                                    metal::MetalBuffer context,
                                    metal::MetalBuffer window, uint32_t rows,
                                    uint32_t startPosition, uint32_t width) {
  const metal::DispatchSize groups = windowGroups(context, window, rows, width);
  graph.add("prefill_draft_context_store", {std::move(context), std::move(window)},
            DraftContextWindowParams{rows, startPosition, width}, groups, {kWindowThreads, 1, 1});
}

void DraftAttention::addWindowCommit(metal::CommandGraph &graph,
                                     metal::MetalBuffer context,
                                     metal::MetalBuffer window,
                                     metal::MetalBuffer retained,
                                     metal::MetalBuffer laneRows,
                                     uint32_t contextRows, uint32_t rows,
                                     uint32_t startPosition, uint32_t width) {
  // A grid of the rows it stores, of a lane's rows of the step.
  if (!rows || rows > SPLASH_TARGET_VERIFY_ROWS || rows > contextRows)
    throw std::invalid_argument("invalid draft context window commit");
  requireBytes(context, uint64_t{contextRows} * width * 2, "draft context rows");
  const metal::DispatchSize groups = windowGroups(context, window, rows, width);
  requireBytes(retained, sizeof(uint32_t), "draft retained rows");
  requireBytes(laneRows, sizeof(LaneRows), "draft lane rows");
  graph.add("draft_context_window_commit",
            {std::move(context), std::move(window), std::move(retained), std::move(laneRows)},
            DraftContextWindowParams{rows, startPosition, width}, groups, {kWindowThreads, 1, 1});
}

void DraftAttention::addWindowLoad(metal::CommandGraph &graph,
                                   metal::MetalBuffer window,
                                   metal::MetalBuffer context, uint32_t rows,
                                   uint32_t startPosition, uint32_t width) {
  const metal::DispatchSize groups = windowGroups(context, window, rows, width);
  graph.add("prefill_draft_context_load", {std::move(window), std::move(context)},
            DraftContextWindowParams{rows, startPosition, width}, groups, {kWindowThreads, 1, 1});
}

} // namespace splash::ops

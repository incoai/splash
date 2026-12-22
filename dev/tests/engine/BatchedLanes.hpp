#pragma once

// Requests decoded together in a batch's lanes, and the state each commits:
// the checks that a lane's tokens and state are its own whichever lanes share
// its steps, which the model oracle runs on real models and the runtime
// tests on synthetic weights.

#include "TestChecks.hpp"
#include "TestLanes.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/GDN.h"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "ops/PagedKv.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::test {

// A buffer's bytes, which the host sees.
inline std::vector<uint8_t> bytesOf(const metal::MetalBuffer &buffer) {
  if (!buffer.sizeBytes()) return {};
  const auto *bytes = static_cast<const uint8_t *>(buffer.contents());
  require(bytes != nullptr, "a state buffer is not CPU-visible");
  return {bytes, bytes + buffer.sizeBytes()};
}

// A buffer's bf16 values, which the host sees.
inline const uint16_t *bfloatContents(const metal::MetalBuffer &buffer, const std::string &label) {
  require(buffer.contents() && buffer.sizeBytes() % sizeof(uint16_t) == 0,
          label + " is not CPU-visible BF16 storage");
  return static_cast<const uint16_t *>(buffer.contents());
}

// The state a decode step leaves a lane: its lengths, its GDN cell, which
// holds the state before the step's rows, and the rows it retained, which wait
// on its tape for the next step to fold in, and its draft rings' rows of the
// positions they hold, each layer's keys then values; and whether its target
// has GDN layers, whose rows wait so.
struct CommittedState final {
  model::QwenLogicalLengths lengths;
  uint32_t pendingPath = 0;
  std::vector<uint8_t> cell;
  std::vector<uint8_t> retained;
  std::vector<std::vector<uint16_t>> rings;
  bool gdn = false, draft = false;
};

// The rows lane `lane`'s latest decode step accepted, which wait on its
// current cell's tape for its next step to fold them in
// (QwenLaneMetadata::pendingPath): every GDN layer's rows of that path in its
// order, field by field (metal/abi/GDN.h), layer by layer.
inline std::vector<uint8_t> pendingGdnRows(const model::QwenStateStorage &states, uint32_t lane) {
  const model::GdnStateLayout &layout = states.layout().target;
  const uint32_t convolution = layout.convolutionChannels, kv = layout.tapeKvWidth(), heads = layout.recurrentGroups;
  const std::array<std::pair<uint64_t, uint64_t>, 4> fields{{
      {0, uint64_t{convolution} * 2},
      {gdn_tape_kv_offset(convolution), uint64_t{kv} * 2},
      {gdn_tape_decay_offset(convolution, kv), uint64_t{heads} * 4},
      {gdn_tape_beta_offset(convolution, kv, heads), uint64_t{heads} * 2},
  }};
  const auto *tape = static_cast<const uint8_t *>(states.current(lane).tape.contents());
  require(!layout.layers || tape, "a GDN tape is not CPU-visible");
  std::vector<uint8_t> rows;
  for (uint32_t layer = 0; layer < layout.layers; ++layer)
    for (const auto &[offset, rowBytes] : fields)
      for (uint32_t path = states.metadata(lane).pendingPath; path; path &= path - 1) {
        const uint8_t *row = tape + layer * layout.tapeLayerBytes() + offset + std::countr_zero(path) * rowBytes;
        rows.insert(rows.end(), row, row + rowBytes);
      }
  return rows;
}

inline CommittedState committedState(const model::QwenStateStorage &states, uint32_t lane) {
  const auto &metadata = states.metadata(lane);
  // A cell of no bytes (a target without GDN layers') holds nothing.
  CommittedState state{metadata.lengths,
                       metadata.pendingPath,
                       bytesOf(states.current(lane).stateBase),
                       pendingGdnRows(states, lane),
                       {},
                       states.layout().target.layers != 0,
                       states.layout().draft.layers != 0};
  // A ring's keys are [head][slot][dimension] and its values [head][dimension]
  // [slot]; position p is slot p % window.
  const auto layout = states.layout().draft;
  constexpr uint32_t window = model::ExecutionLimits::draftContextTokens;
  for (const auto &ring : states.draft(lane)) {
    const uint16_t *keys = bfloatContents(ring.keys, "draft keys");
    const uint16_t *values = bfloatContents(ring.values, "draft values");
    std::vector<uint16_t> keyRows, valueRows;
    for (uint32_t head = 0; head < layout.kvHeads; ++head)
      for (uint64_t position = metadata.lengths.draftBase; position < metadata.lengths.draftEnd(); ++position)
        for (uint32_t dimension = 0; dimension < layout.headDimension; ++dimension) {
          const uint64_t slot = position % window;
          keyRows.push_back(keys[(uint64_t{head} * window + slot) * layout.headDimension + dimension]);
          valueRows.push_back(values[(uint64_t{head} * layout.headDimension + dimension) * window + slot]);
        }
    state.rings.push_back(std::move(keyRows));
    state.rings.push_back(std::move(valueRows));
  }
  return state;
}

// Two commits of the same rows by the same target arithmetic leave the same
// bytes: the cells, the retained counts and the retained rows must match, so
// that the next step of either lane folds the same state, and so must the
// draft rings. The GDN kernel tests independently check the fold of each
// retained count against FP64. A target without GDN layers retains no rows:
// its cells hold nothing, or an auxiliary state its commit writes after every
// retained row (Inkling 2's convolutions').
inline void requireSameCommittedState(const CommittedState &left, const CommittedState &right,
                                      const std::string &label) {
  require(left.lengths == right.lengths && left.pendingPath && left.pendingPath == right.pendingPath,
          label + ": the logical state differs");
  require(left.cell == right.cell, label + ": the GDN cell differs");
  require(left.retained.empty() != left.gdn && left.retained == right.retained,
          label + ": the retained GDN rows differ");
  require(left.rings.size() == right.rings.size() && left.rings.empty() != left.draft,
          label + ": the two sides hold other numbers of draft rings, or a draft target holds none");
  for (size_t ring = 0; ring < left.rings.size(); ++ring)
    require(left.rings[ring] == right.rings[ring],
            label + ": the draft " + (ring % 2 ? "values" : "keys") + " of layer " + std::to_string(ring / 2) +
                " differ");
}

// The item a check hands the runtime for a request's rows: the oracle's names
// its page lists' revision and its window tables (its withRevision).
using BatchItem = std::function<ModelBatchItem(ModelBatchItem)>;

// Requests decoded together: each request's tokens of each cycle, and the
// state it committed.
struct DecodedLanes final {
  std::vector<std::vector<std::vector<uint32_t>>> outputs;
  std::vector<CommittedState> committed;
};

// Requests 700 + r of `prompts`, request r in lane lanes[r], its state lane
// the same, each on the pages its prompt and a verify block a cycle take, from
// page 40 on in request order: each prompt prefilled alone, then `cycles`
// cycles decoded together, every lane verifying its draft's whole block; the
// requests end after.
inline DecodedLanes decodeLanes(model::Runtime &executor, const model::QwenStateStorage &states,
                                std::span<const std::vector<uint32_t>> prompts, std::span<const uint32_t> lanes,
                                uint32_t cycles, const BatchItem &item, const std::string &label) {
  const auto width = static_cast<uint32_t>(prompts.size());
  // Held while the requests run: an item's page table is a view.
  std::vector<std::vector<uint32_t>> pages(width);
  for (uint32_t request = 0, page = 40; request < width; ++request)
    for (uint64_t held = 0; held < prompts[request].size() + uint64_t{cycles} * SPLASH_TARGET_VERIFY_ROWS;
         held += kv::kPageTokens)
      pages[request].push_back(page++);
  for (uint32_t request = 0; request < width; ++request) {
    const uint64_t id = 700 + request;
    const std::vector<uint32_t> &prompt = prompts[request];
    executor.beginColdRequest(
        {.id = id, .prompt = prompt, .maxNewTokens = 64, .flags = RequestIgnoreEndOfSequence}, lanes[request]);
    const auto tokens = static_cast<uint32_t>(prompt.size());
    ModelBatchItem chunk = item({id, 0, tokens, pages[request]});
    chunk.inputTokens = prompt;
    const std::vector<ModelStepResult> prefilled =
        executor
            .submit({.kind = WorkKind::Prefill, .items = {{id, tokens}}, .decodeStage = DecodeStage::Regular},
                    std::span(&chunk, 1), {})
            ->wait();
    require(prefilled.size() == 1 && prefilled[0].failure.empty() && prefilled[0].consumedPromptTokens == tokens &&
                prefilled[0].outputTokens.empty(),
            label + ": a lane's prompt failed or ended it");
  }
  DecodedLanes decoded{std::vector<std::vector<std::vector<uint32_t>>>(width), {}};
  std::vector<uint64_t> positions;
  for (const std::vector<uint32_t> &prompt : prompts) positions.push_back(prompt.size());
  for (uint32_t cycle = 0; cycle < cycles; ++cycle) {
    BatchPlan plan{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    std::vector<ModelBatchItem> items(width);
    for (uint32_t request = 0; request < width; ++request)
      items[lanes[request]] = item({700 + request, positions[request], 0, pages[request]});
    for (const ModelBatchItem &each : items) plan.items.push_back({each.requestId, 0});
    const std::vector<ModelStepResult> results = executor.decode(plan, items);
    require(results.size() == width, label + ": the batch lost a lane");
    for (uint32_t request = 0; request < width; ++request) {
      const ModelStepResult &result = results[lanes[request]];
      require(result.failure.empty() && !result.finished &&
                  result.draftedTokens == model::ExecutionLimits::draftProposalTokens,
              label + ": a lane did not verify the draft's block");
      decoded.outputs[request].push_back(result.outputTokens);
      positions[request] += result.outputTokens.size() - result.outputTokensWithoutKv;
    }
  }
  for (uint32_t request = 0; request < width; ++request)
    decoded.committed.push_back(committedState(states, lanes[request]));
  for (uint32_t request = 0; request < width; ++request) executor.end(700 + request);
  return decoded;
}

// A batch of distinct requests packs its lanes' rows lane by lane: each
// request must decode the same tokens and commit the same state, bit for bit,
// in whichever lane and state lane it sits, two cycles on, as every row
// computes alike wherever it is packed and a step's rows take the same tiles
// in any order (an expert's tile kind follows the routes the whole step makes
// to it). Request r's prompt is 160 + r tokens of `seed` from its own offset,
// so that no two lanes share a position, and it sits in lane r or, reversed,
// in lane width - 1 - r, at each checked width of two lanes or more.
inline void requireBatchedLanesMatchReordered(model::Runtime &executor, const model::QwenStateStorage &states,
                                              std::span<const uint32_t> seed, const BatchItem &item) {
  constexpr uint32_t kCycles = 2;
  constexpr uint32_t kPromptTokens = 160;
  const uint32_t most = executor.commandLimits().lanes;
  for (const uint32_t width : checkedLanes(most) | std::views::drop(1)) {
    std::vector<std::vector<uint32_t>> prompts(width);
    std::vector<uint32_t> ordered, reversed;
    for (uint32_t request = 0; request < width; ++request) {
      for (uint32_t index = 0; index < kPromptTokens + request; ++index)
        prompts[request].push_back(seed[(index + 11 * request) % seed.size()]);
      ordered.push_back(request);
      reversed.push_back(width - 1 - request);
    }
    const std::string label = "B" + std::to_string(width);
    const DecodedLanes inOrder = decodeLanes(executor, states, prompts, ordered, kCycles, item, label);
    const DecodedLanes inReverse =
        decodeLanes(executor, states, prompts, reversed, kCycles, item, label + " in reversed lanes");
    for (uint32_t request = 0; request < width; ++request) {
      const std::string which = label + ": request " + std::to_string(request);
      require(inOrder.outputs[request] == inReverse.outputs[request], which + " decoded other tokens in another lane");
      requireSameCommittedState(inOrder.committed[request], inReverse.committed[request], which + " in two lanes");
    }
    // Distinct prompts leave distinct states, so that a lane that read or
    // wrote another's would fail the comparisons above.
    require(inOrder.committed[0].cell != inOrder.committed[1].cell || inOrder.outputs[0] != inOrder.outputs[1],
            label + ": requests 0 and 1 committed the same GDN cell and decoded the same tokens");
  }
  std::cout << "batched_lanes_reordered=PASS widths=" << checkedWidths(most) << '\n';
}

} // namespace splash::test

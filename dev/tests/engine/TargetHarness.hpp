#pragma once

// A small target loaded from a fixture, with the KV pages and states of `lanes` requests for its runtimes.

#include "ClaimScope.hpp"
#include "TestChecks.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/Types.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "ops/PageStorage.hpp"

#include <cstdint>
#include <deque>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

namespace splash::test {

// A lane's logits after its prompt and after the token that selected.
struct LaneLogits final {
  std::vector<float> prompt, step;
  uint32_t firstToken = 0;
  bool operator==(const LaneLogits &) const = default;
};

class TargetHarness {
protected:
  TargetHarness(metal::MetalBackend &backend, model::LoadedModel &model, uint32_t lanes, uint32_t promptRows,
                kv::Format format = kv::Format::BFloat16, ops::Int8Activations int8 = ops::Int8Activations::Off)
      : backend_(backend), model_(model), operators_(backend.capabilities(), model.descriptor.activations(int8)),
        vocabulary_(std::visit([](const auto &layout) { return layout.vocabularySize; }, model.descriptor.target)),
        lanePages_((promptRows + 2 * kv::kPageTokens - 1) / kv::kPageTokens),
        governor_(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1, engine::queryHostMemory, 0),
        claim_(governor_, engine::ClaimClass::Floor) {
    const kv::Layout layout = model.targetKvLayout(format);
    const uint32_t extent = layout.maximumExtentPages();
    // Base page p's j-th window page is p + (j + 1) x stride.
    const uint32_t stride = lanes * lanePages_, pages = (stride * layout.blockPages() + extent - 1) / extent * extent;
    for (uint32_t table = 1; table < layout.blockPages(); ++table) windowOffsets_.push_back(table * stride);
    pages_ = std::make_unique<kv::PageStorage>(backend, governor_.allocationAdmission(), layout, pages, extent);
    for (uint32_t index = 0; index < pages / extent; ++index)
      if (!pages_->allocateExtent(index)) throw std::runtime_error("could not allocate the KV extents");
    states_ = std::make_unique<model::QwenStateStorage>(backend, governor_.allocationAdmission(),
                                                        model.stateLayout(ops::GdnStateFormat::Float32), nullptr);
    pageTable_ = laneTable(0);
  }

  [[nodiscard]] model::RuntimeContext context() { return {backend_, model_, *pages_, *states_, operators_}; }

  [[nodiscard]] std::vector<uint32_t> laneTable(uint32_t lane) const {
    std::vector<uint32_t> table(lanePages_);
    std::iota(table.begin(), table.end(), lane * lanePages_);
    return table;
  }

  // The item with the window tables of its base pages.
  ModelBatchItem windowed(ModelBatchItem item) {
    std::vector<std::vector<uint32_t>> &tables = windowTables_.emplace_back();
    for (const uint32_t offset : windowOffsets_) {
      std::vector<uint32_t> &table = tables.emplace_back();
      for (const uint32_t page : item.pageTable) table.push_back(page + offset);
    }
    item.windowTables = tables;
    return item;
  }

  // One prefill command and one decode step of every lane; a lane whose rows the command has no room for ends its
  // prompt in one of its own.
  std::vector<LaneLogits> runLanes(model::Runtime &executor, const std::vector<std::vector<uint32_t>> &prompts,
                                   uint32_t flags = 0) {
    using namespace engine;
    const auto lanes = static_cast<uint32_t>(prompts.size());
    const auto logits = [&](uint32_t lane) {
      const std::span<const float> last = model::RuntimeInstrumentation::lastLogits(executor, lane);
      return std::vector<float>(last.begin(), last.begin() + vocabulary_);
    };
    std::vector<std::vector<uint32_t>> tables;
    for (uint32_t lane = 0; lane < lanes; ++lane) tables.push_back(laneTable(lane));
    BatchPlan prefill{.kind = WorkKind::Prefill, .decodeStage = DecodeStage::Regular},
        decode{.kind = WorkKind::Decode, .decodeStage = DecodeStage::Regular};
    std::vector<ModelBatchItem> items, steps;
    uint32_t room = executor.commandLimits().commandRows;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      EngineRequest request;
      request.id = ++id_;
      request.prompt = prompts[lane];
      request.maxNewTokens = 2;
      request.flags = flags;
      executor.beginColdRequest(request.modelView(), lane);
      const auto all = static_cast<uint32_t>(prompts[lane].size());
      const uint32_t rows = all <= room ? all : room / SPLASH_ATTENTION_TILE_ROWS * SPLASH_ATTENTION_TILE_ROWS;
      room -= rows;
      prefill.items.push_back({request.id, rows, 0});
      decode.items.push_back({request.id, 0});
      items.push_back(windowed({request.id, 0, rows, tables[lane], 1}));
      items.back().inputTokens = std::span(prompts[lane]).first(rows);
      steps.push_back(windowed({request.id, all, 0, tables[lane], 1}));
    }
    std::vector<LaneLogits> result(lanes);
    std::vector<ModelStepResult> prefilled = executor.prefill(prefill, items);
    require(prefilled.size() == lanes, "a prefill of several sequences returned another count of results");
    for (uint32_t lane = 0; lane < lanes; ++lane) result[lane].prompt = logits(lane);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const uint32_t done = items[lane].tokenCount, left = static_cast<uint32_t>(prompts[lane].size()) - done;
      if (left) {
        ModelBatchItem item = windowed({items[lane].requestId, done, left, tables[lane], 1});
        item.inputTokens = std::span(prompts[lane]).subspan(done);
        prefilled[lane] = executor.prefill({.kind = WorkKind::Prefill, .items = {{item.requestId, left, done}},
                                            .decodeStage = DecodeStage::Regular}, std::span(&item, 1)).at(0);
        result[lane].prompt = logits(0);
      }
      require(prefilled[lane].failure.empty() && prefilled[lane].firstToken, "a lane's prefill failed");
      result[lane].firstToken = *prefilled[lane].firstToken;
    }
    const std::vector<ModelStepResult> decoded = executor.decode(decode, steps);
    require(decoded.size() == lanes, "a decode step of several lanes returned another count of results");
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      require(decoded[lane].failure.empty(), "a lane's decode step failed: " + decoded[lane].failure);
      result[lane].step = logits(lane);
      executor.end(items[lane].requestId);
    }
    return result;
  }

  metal::MetalBackend &backend_;
  model::LoadedModel &model_;
  ops::ExecutionPlans operators_;
  uint32_t vocabulary_, lanePages_;
  engine::MemoryGovernor governor_;
  ClaimScope claim_;
  std::unique_ptr<kv::PageStorage> pages_;
  std::unique_ptr<model::QwenStateStorage> states_;
  std::vector<uint32_t> pageTable_;
  // From a block's base page to each page of its window unit.
  std::vector<uint32_t> windowOffsets_;
  // The items name these tables.
  std::deque<std::vector<std::vector<uint32_t>>> windowTables_;
  uint64_t id_ = 0;
};

} // namespace splash::test

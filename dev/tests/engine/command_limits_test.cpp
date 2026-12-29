// What a prefill command may hold (model::commandLimits) and what a pass of it computes (prefillCommandWork).
#include "TestChecks.hpp"
#include "model/Flint.hpp"
#include "model/PromptArena.hpp"
#include "model/Qwen3_6Moe.hpp"
#include "model/Qwen3_8.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/RuntimeArenas.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <span>
#include <string>

namespace {

using namespace splash;
using splash::test::require;

constexpr uint32_t kChunk = model::ExecutionLimits::prefillTokenBudget;
constexpr uint64_t kLayerPairs = 534'774'784;

model::RuntimeGeometry geometryOf(const model::QwenTargetDimensions &layout, kv::Layout kvLayout, bool groups,
                                  bool spills) {
  constexpr std::array<uint32_t, 1> captured{1};
  model::RuntimeGeometry geometry;
  geometry.target = model::QwenTargetGeometry(layout, captured);
  geometry.target.kvLayout = kvLayout;
  if (spills)
    geometry.spilledKv = model::SparseKvShape{.blockTokens = layout.indexerBlockTokens,
                                              .selectedBlocks = layout.indexerTopBlocks,
                                              .verifyRows = model::ExecutionLimits::targetVerifyRows,
                                              .denseHistoryTokens = layout.indexerTokens()};
  geometry.target.commandRows = (groups ? model::kPrefillGroupChunks : 1) * kChunk;
  return geometry;
}

template <class Layout> model::RuntimeGeometry geometryOf(bool groups = false, bool spills = false) {
  const Layout layout;
  return geometryOf(layout, layout.kvLayout(), groups, spills);
}

// The pairs of the heaviest attention layer in the target, whatever the pass runs.
uint64_t layerPairs(const model::RuntimeGeometry &geometry, uint32_t position, uint32_t rows, uint32_t first = 0,
                    uint32_t passes = 1) {
  const std::array<model::PrefillLane, 1> lane{{{.position = position, .rows = rows}}};
  return model::prefillCommandWork(geometry.target, lane, first, passes).layerAttentionPairs;
}

void testPairCapIsTodaysPerLayerCap() {
  // A row attends to the keys before the chunk and to the chunk's up to its own.
  require(uint64_t{kChunk} * (262'144 - kChunk) + uint64_t{kChunk} * (kChunk + 1) / 2 == kLayerPairs,
          "the per-layer bound is not a full chunk's at the end of the native window");
  for (const model::RuntimeGeometry &geometry :
       {geometryOf<model::Qwen3_8Layout>(), geometryOf<model::Qwen3_6MoeLayout>(true),
        geometryOf<model::FlintLayout>(true), geometryOf<model::Qwen4ExpLayout>(true, true)})
    require(model::commandLimits(geometry, 0).attentionPairs == kLayerPairs &&
                geometry.target.attentionLayerCount() > 1,
            "a family's bound of one attention layer's pairs is not today's per-layer bound");
}

void testALeadKeepsItsLoadsWithinTheQueue() {
  model::CommandLimits limits{.layers = 30};
  require(model::leadLayers(1, limits, 4 * kChunk) == 29 && model::leadLayers(3, limits, 4 * kChunk) == 10,
          "without loads a lead ends elsewhere than with its pass or before the last layer");
  limits.expertLoads = 120;
  for (const uint32_t passes : {1U, 2U, 30U})
    for (const uint32_t rows : {600U, kChunk, 2 * kChunk, 4 * kChunk}) {
      const uint32_t pass = model::passLayers(0, passes, limits.layers).end, led = model::leadLayers(passes, limits, rows);
      require(led && pass + led * ((rows + kChunk - 1) / kChunk) <= limits.expertLoads,
              "a lead over " + std::to_string(rows) + " rows holds more loads than a command may");
    }
}

// A lead hides the reads of a streamed table's layer; where experts stream too, only joined chunks lead.
void testOnlyAStreamedTableLetsAPromptLead() {
  model::RuntimeGeometry geometry = geometryOf<model::Qwen4ExpLayout>(true);
  const auto layer = [&] { return model::commandLimits(geometry, 0).tableLayer; };
  require(!layer(), "a prompt leads without a streamed table");
  geometry.streamedTable = true;
  const uint32_t table = layer();
  require(table && table == geometry.target.pleLayer, "a prompt does not lead to the layer of its streamed table");
  geometry.streamedExperts = true;
  require(!layer(), "a chunk of streamed experts leads without scratch of its own");
  geometry.target.expertRows = 2 * kChunk;
  require(layer() == table, "a prompt does not lead over joined chunks of streamed experts");
}

void testStreamedGroupHalvesPast61K() {
  const model::RuntimeGeometry geometry = geometryOf<model::Qwen3_6MoeLayout>(true);
  require(layerPairs(geometry, 61'183, 4 * kChunk) <= kLayerPairs &&
              layerPairs(geometry, 61'184, 4 * kChunk) > kLayerPairs,
          "a streamed 35B's group of 8192 rows does not fit the bound up to position 61,183 alone");
  require(layerPairs(geometry, 128'511, 2 * kChunk) <= kLayerPairs &&
              layerPairs(geometry, 128'512, 2 * kChunk) > kLayerPairs,
          "half a streamed 35B's group does not fit the bound up to position 128,511 alone");
}

// Every pass counts a layer's pairs, one that runs no attention layer too: passes do not split a layer.
void testLayerPairsIgnorePasses() {
  const model::RuntimeGeometry geometry =
      geometryOf(model::kQwen3_5_122BLayout, model::kQwen3_5_122BLayout.kvLayout(), true, false);
  const uint64_t whole = layerPairs(geometry, 70'000, 4 * kChunk);
  require(geometry.target.layers == 48 && geometry.target.attentionLayerCount() == 12 && whole > kLayerPairs,
          "a 122B group of 8192 rows at position 70,000 kept within the bound of one layer's pairs");
  for (uint32_t pass = 0, first = 0; pass < 19; ++pass) {
    require(layerPairs(geometry, 70'000, 4 * kChunk, first, 19 - pass) == whole,
            "pass " + std::to_string(pass) + " of 19 did not count the heaviest attention layer's pairs of the target");
    first = model::passLayers(first, 19 - pass, geometry.target.layers).end;
  }
}

void testFlintHalvesPastNativeLikeDense() {
  const model::RuntimeGeometry geometry = geometryOf<model::FlintLayout>(true);
  require(layerPairs(geometry, 260'096, kChunk) == kLayerPairs && layerPairs(geometry, 260'097, kChunk) > kLayerPairs,
          "a Flint chunk past its native window kept within the bound: its full-history layers did not count");
  // A pass of sliding layers alone counts the full-history layers' pairs.
  for (uint32_t pass = 0; pass < geometry.target.layers; ++pass)
    require(layerPairs(geometry, 260'097, kChunk, pass, geometry.target.layers - pass) > kLayerPairs,
            "a Flint pass of one layer lowered the heaviest layer's pairs");
}

void testFlashNextKeepsItsGroupAtAnyDepth() {
  const model::RuntimeGeometry geometry = geometryOf<model::Qwen4ExpLayout>(true, true);
  for (const uint32_t position : {0u, 131'072u, 1'048'576u})
    require(layerPairs(geometry, position, 4 * kChunk) * 1000 <= kLayerPairs * 32,
            "a Flash-Next group at position " + std::to_string(position) + " took more than 3.2 % of the bound");
}

void testLimitsAreTheRuntimes() {
  const struct {
    model::RuntimeGeometry geometry;
    uint32_t rows, streams;
  } runtimes[] = {{geometryOf<model::Qwen3_8Layout>(), kChunk, 0},
                  {geometryOf<model::Qwen3_6MoeLayout>(), kChunk, 0},
                  {geometryOf<model::Qwen3_6MoeLayout>(true), 4 * kChunk, 0},
                  {geometryOf<model::FlintLayout>(true), 4 * kChunk, 0},
                  {geometryOf<model::Qwen4ExpLayout>(true), 4 * kChunk, 0},
                  {geometryOf<model::Qwen4ExpLayout>(true, true), 4 * kChunk, 1}};
  for (const auto &runtime : runtimes) {
    const model::CommandLimits limits = model::commandLimits(runtime.geometry, 0);
    require(limits == model::CommandLimits{.commandRows = runtime.rows,
                                           .layers = runtime.geometry.target.layers,
                                           .indexPageLanes = runtime.streams,
                                           .attentionPairs = kLayerPairs},
            "a runtime's limits are not its chunks' rows in a pass a layer and its streamed history");
    for (const uint32_t least : {512u, 640u, kChunk}) {
      const model::CommandLimits split = model::commandLimits(runtime.geometry, least);
      require(split.layers == runtime.geometry.target.layers && split.commandRows == runtime.rows,
              "a runtime with the Neural Engine's FFN split lost layers or rows of its commands");
      require(split.minimumUnitRows == least, "a runtime with the Neural Engine's FFN split from " +
                                                  std::to_string(least) + " rows planned units from " +
                                                  std::to_string(split.minimumUnitRows));
    }
  }
}

void testPassesCountTheirOwnLayers() {
  for (const model::RuntimeGeometry &geometry :
       {geometryOf<model::Qwen3_6MoeLayout>(true), geometryOf<model::FlintLayout>(true),
        geometryOf<model::Qwen4ExpLayout>(true, true)}) {
    const std::array<model::PrefillLane, 2> lanes{
        {{.position = 300, .rows = 1500}, {.position = 140'000, .rows = 3000}}};
    const model::CommandWork whole = model::prefillCommandWork(geometry.target, lanes, 0, 1);
    for (const uint32_t passes : {3u, geometry.target.layers}) {
      uint64_t summed = 0;
      for (uint32_t pass = 0, first = 0; pass < passes; ++pass) {
        const model::CommandWork work = model::prefillCommandWork(geometry.target, lanes, first, passes - pass);
        require(work.layerAttentionPairs == whole.layerAttentionPairs,
                "a pass's heaviest layer's pairs are not the command's");
        summed += work.attentionPairs;
        first = model::passLayers(first, passes - pass, geometry.target.layers).end;
      }
      require(summed == whole.attentionPairs, "a command's passes did not count its layers' pairs once each");
    }
  }
}

// Which arena a prompt command runs in (model::promptArenaOf): the split's for more rows than a usual chunk's alone,
// its constants written once a turn, and never over memory lent back or a reply's state.
void testPromptArenas() {
  using model::PromptArena;
  using model::promptArenaOf;
  constexpr uint32_t kUsual = 1024, kSplit = 2048;
  const model::PromptArenaState written{.placed = true, .held = true, .turn = 3, .writtenTurn = 3};
  model::PromptArenaState state = written;
  require(promptArenaOf(kUsual, kUsual, state) == PromptArena::Usual, "a usual chunk took the split's arena");
  require(promptArenaOf(kUsual + 1, kUsual, state) == PromptArena::Split, "a row past a usual chunk took the usual arena");
  require(promptArenaOf(kSplit, kUsual, state) == PromptArena::Split, "the split's chunk took another arena");
  state.turn = 4;
  require(promptArenaOf(kSplit, kUsual, state) == PromptArena::SplitUnwritten, "a new turn kept the lender's bytes");
  require(promptArenaOf(kUsual, kUsual, state) == PromptArena::Usual, "a usual chunk wrote the split's constants");
  state = written, state.held = false;
  splash::test::rejects([&] { static_cast<void>(promptArenaOf(kSplit, kUsual, state)); }, "lent back",
                        "a command ran over memory lent back");
  require(promptArenaOf(kUsual, kUsual, state) == PromptArena::Usual, "a usual chunk waited for the split's memory");
  // Without an arena of its own the split's larger commands run in the usual one, in several chunks.
  require(promptArenaOf(kSplit, kUsual, {}) == PromptArena::Usual, "a runtime without the split's arena chose it");
  for (const uint32_t rows : {kUsual, kSplit}) {
    state = written, state.replyInWorkspace = true;
    splash::test::rejects([&] { static_cast<void>(promptArenaOf(rows, kUsual, state)); }, "a reply's state",
                          "a prompt command overwrote a reply's state");
  }
}

} // namespace

int main() {
  try {
    testPairCapIsTodaysPerLayerCap();
    testALeadKeepsItsLoadsWithinTheQueue();
    testOnlyAStreamedTableLetsAPromptLead();
    testStreamedGroupHalvesPast61K();
    testLayerPairsIgnorePasses();
    testFlintHalvesPastNativeLikeDense();
    testFlashNextKeepsItsGroupAtAnyDepth();
    testLimitsAreTheRuntimes();
    testPassesCountTheirOwnLayers();
    testPromptArenas();
    std::cout << "command limits tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "command limits tests failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

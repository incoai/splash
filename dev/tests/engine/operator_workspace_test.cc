#include "TestChecks.hpp"
#include "TestFamilies.hpp"
#include "TestLanes.hpp"
#include "metal/abi/MoE.h"
#include "model/WeightLayout.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/LatentIndex.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/Sampling.hpp"
#include "ops/KernelCalibration.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using splash::test::attentionRow;
using splash::test::rejects;
using splash::test::require;

// kAttentionSequenceSplits hold the plan of any one sequence, and stepSlots a decode step in one dispatch.
void attention() {
  using namespace splash;
  for (const uint32_t queryHeads : {16U, 24U}) {
    const kv::Layout layout{1, queryHeads == 16 ? 2U : 4U, 256};
    const auto slots = [&](uint32_t count) { return ops::PagedAttention::workspace(count, queryHeads, layout); };
    for (const uint32_t count : {1U, 128U, 256U, 512U})
      require(slots(count).partialsBytes == uint64_t{count} * 8 * queryHeads * 256 * 4 &&
                  slots(count).statisticsBytes == uint64_t{count} * 8 * queryHeads * 2 * 4,
              "an attention workspace is not its tile splits' partials and statistics");
    const ops::AttentionWorkspace chunk = slots(ops::kAttentionSequenceSplits);
    require(chunk.partialsBytes == (queryHeads == 24 ? 48U : 32U) * uint64_t{1024 * 1024},
            "a prompt chunk's attention workspace changed");
    for (uint32_t rows = 1; rows <= 2048; ++rows)
      for (const uint32_t history : {0U, 65536U, 1'000'000U}) {
        const std::array sequence{ops::PagedAttention::chunkParams(history, rows, (history + rows + 31) / 32)};
        for (const uint32_t cores : {10U, 40U, 80U}) {
          const auto plan = ops::PagedAttention::plan(sequence, queryHeads, layout,
                                                      splash::test::onCores(ops::kApple10Attention, cores),
                                                      ops::Int8Activations::Off, chunk, ops::StepKind::Prefill);
          require(plan.dispatches().size() == 1 && plan.workspace().partialsBytes <= chunk.partialsBytes &&
                      plan.workspace().statisticsBytes <= chunk.statisticsBytes,
                  "a prompt chunk's workspace omitted the plan of a sequence of its rows");
        }
      }
    // Over the longest histories each lane wants more splits than the step can give it.
    std::array<kv::ChunkedPrefillParams, SPLASH_MAXIMUM_BATCH_WIDTH> lanes{};
    for (uint32_t lane = 0; lane < lanes.size(); ++lane)
      lanes[lane] = ops::PagedAttention::chunkParams(1'000'000 - lane, 8, (1'000'008 + 31) / 32);
    for (const uint32_t cores : {10U, 32U, 60U, 64U, 80U})
      for (const uint32_t count : splash::test::checkedLanes(lanes.size())) {
        const ops::AttentionCalibration row = splash::test::onCores(ops::kApple10Attention, cores);
        const uint32_t most = ops::PagedAttention::stepSlots(queryHeads, layout, count, row);
        const auto plan = ops::PagedAttention::plan(std::span(lanes).first(count), queryHeads, layout, row,
                                                    ops::Int8Activations::Off, slots(most), ops::StepKind::Decode);
        require(plan.dispatches().size() == 1 && plan.dispatches()[0].slots == most,
                "a decode step's lanes at the most splits do not attend in one dispatch of all the step's splits");
      }
    rejects([&] { (void)slots(0); }, "invalid attention workspace slots", "a workspace of no tile splits was sized");
    rejects([&] { (void)ops::PagedAttention::workspace(1, 0, layout); }, "no paged-attention kernel for layout",
            "a workspace of no query heads was sized");
  }
}

// stepSlots holds every step of 1 to a batch's lanes in one dispatch, on a GPU of any cores, without changing its plan.
// In a workspace smaller than the step a sparse step's lanes attend in turn.
void decodeStepWorkspace(uint32_t queryHeads, splash::kv::Layout layout) {
  using namespace splash;
  const bool sparse = layout.reads == kv::Reads::SelectedBlocks;
  constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH, kRows = SPLASH_TARGET_VERIFY_ROWS,
                     kLongest = SPLASH_MAXIMUM_CONTEXT_TOKENS - kRows, kTileRows = kv::kAttentionTileRows;
  const auto lane = [](uint32_t history, uint32_t rows) {
    return ops::PagedAttention::chunkParams(history, rows, (history + rows + 31) / 32);
  };
  const auto planIn = [&](std::span<const kv::ChunkedPrefillParams> lanes, uint32_t slots, uint32_t cores,
                          uint32_t selected = 0) {
    return ops::PagedAttention::plan(lanes, queryHeads, layout, test::onCores(ops::kApple10Attention, cores),
                                     ops::Int8Activations::Off,
                                     ops::PagedAttention::workspace(slots, queryHeads, layout), ops::StepKind::Decode,
                                     {.selectedBlocks = selected});
  };
  const auto slotsOf = [&](uint32_t lanes, uint32_t cores) {
    return ops::PagedAttention::stepSlots(queryHeads, layout, lanes, test::onCores(ops::kApple10Attention, cores));
  };
  const auto same = [](const ops::AttentionPlan &a, const ops::AttentionPlan &b) {
    return std::ranges::equal(a.sequences(), b.sequences(), {}, &ops::AttentionPlan::Sequence::splits,
                              &ops::AttentionPlan::Sequence::splits) &&
           std::ranges::equal(a.dispatches(), b.dispatches(), [](const auto &one, const auto &other) {
             return one.first == other.first && one.sequences == other.sequences && one.tiles == other.tiles &&
                    one.splits == other.splits && one.slots == other.slots;
           });
  };
  // Every core count of a Mac's GPU, and some past them.
  constexpr uint32_t kMacCores = 80;
  std::vector<uint32_t> everyCores(kMacCores);
  std::iota(everyCores.begin(), everyCores.end(), 1U);
  everyCores.insert(everyCores.end(), {96U, 128U, 256U, 1024U});
  constexpr std::array<std::array<uint32_t, 2>, 3> kHistories{{{kLongest, kLongest}, {0, 0}, {kLongest, 0}}};
  for (const uint32_t selected : sparse ? std::vector{0U, 512U} : std::vector{0U})
    for (const uint32_t cores : everyCores) {
      std::array<uint32_t, kLanes + 1> taken{};
      for (uint32_t rows = 1; rows <= kRows; ++rows)
        for (const auto [first, others] : kHistories) {
          std::vector<kv::ChunkedPrefillParams> all(kLanes, lane(others, rows));
          all.front() = lane(first, rows);
          for (uint32_t lanes = 1; lanes <= kLanes; ++lanes) {
            const std::span<const kv::ChunkedPrefillParams> step = std::span(all).first(lanes);
            const uint32_t slots = slotsOf(lanes, cores);
            const auto fails = [&](const std::string &how) {
              return std::runtime_error("a decode step's workspace " + how + ": " + std::to_string(lanes) +
                                        " lanes of " + std::to_string(rows) + " rows on " + std::to_string(cores) +
                                        " cores");
            };
            try {
              const auto held = planIn(step, slots, cores, selected);
              if (held.dispatches().size() != 1 || held.dispatches()[0].slots > slots ||
                  !same(held, planIn(step, lanes * kv::kAttentionMaximumSplits, cores, selected)))
                throw fails("does not hold its step as it plans");
              taken[lanes] = std::max(taken[lanes], held.dispatches()[0].slots);
            } catch (const std::invalid_argument &refused) {
              throw fails(std::string("is refused (") + refused.what() + ")");
            }
          }
        }
      for (uint32_t lanes = 1; lanes <= kLanes; ++lanes) {
        taken[lanes] = std::max(taken[lanes], taken[lanes - 1]);
        const uint32_t slots = slotsOf(lanes, cores);
        require(slots >= taken[lanes] && (lanes == 1 || slots >= slotsOf(lanes - 1, cores)),
                "a decode step's workspace of more lanes does not hold a step of fewer");
        if (sparse && !selected && cores <= kMacCores && slots != taken[lanes])
          require(false, "a sparse decode step's workspace is more than its steps take: " + std::to_string(lanes) +
                             " lanes on " + std::to_string(cores) + " cores");
      }
    }
  if (!sparse) return;
  // Four lanes of eight rows on 32 cores take eight splits each.
  const std::vector<kv::ChunkedPrefillParams> four(4, lane(kLongest, kTileRows));
  const auto turns = planIn(four, slotsOf(4, 32) - 1, 32);
  require(slotsOf(4, 32) == 32 && planIn(four, 32, 32).dispatches()[0].slots == 32 &&
              turns.dispatches().size() == 2 && turns.dispatches()[0].slots == 24 && turns.dispatches()[1].slots == 8,
          "a sparse decode step's lanes do not attend in turn in a workspace smaller than theirs");
  rejects([&] { (void)planIn(std::span(four).first(1), slotsOf(1, 32) - 1, 32); },
          "the attention workspace holds no sequence's splits",
          "a workspace smaller than a lane's splits was accepted");
}

void decodeStepWorkspaces() {
  for (const splash::test::AttentionGeometry &geometry : splash::test::familyAttentionGeometries())
    for (const splash::kv::Format format : splash::test::familyKvFormats(geometry))
      decodeStepWorkspace(geometry.queryHeads, geometry.layout(format));
}

// The kernels follow how a layout reads its pages, not its value order.
void attentionReads() {
  using namespace splash;
  const kv::Layout selected{.attentionLayers = 1, .kvHeads = 2, .headDimension = 256,
                            .valuesTokenMajor = true, .reads = kv::Reads::SelectedBlocks};
  constexpr ops::Int8Activations off = ops::Int8Activations::Off;
  const std::array sequences{ops::PagedAttention::chunkParams(4096, 64, 130),
                             ops::PagedAttention::chunkParams(4096, 8, 129)};
  const auto plan = [&](kv::Layout layout) {
    return ops::PagedAttention::plan(sequences, 24, layout, splash::test::onCores(ops::kApple10Attention, 16), off,
                                     ops::PagedAttention::workspace(ops::kAttentionSequenceSplits, 24, selected),
                                     ops::StepKind::Prefill);
  };
  require(plan(selected).sparse, "a reader of selected blocks did not plan the sparse kernels");
  kv::Layout everyPage = selected;
  everyPage.reads = kv::Reads::EveryPage;
  require(everyPage.valid(), "a page loop over token-major values is not a layout");
  rejects([&] { (void)plan(everyPage); }, "no paged-attention kernel for layout",
          "the page loop planned the sparse kernels of token-major values");
  kv::Layout dimensionMajor = selected;
  dimensionMajor.valuesTokenMajor = false;
  require(!dimensionMajor.valid(), "a reader of selected blocks took dimension-major values");
}

// Only a reader of selected blocks has a block index, and pages whose K/V can leave memory while it stays.
void blockIndexReader() {
  using namespace splash;
  const kv::Layout selected{.attentionLayers = 12, .kvHeads = 2, .headDimension = 256, .indexDimension = 128,
                            .valuesTokenMajor = true, .reads = kv::Reads::SelectedBlocks};
  require(selected.valid() && selected.spillable(), "a reader of selected blocks cannot spill its pages");
  kv::Layout everyPage = selected;
  everyPage.reads = kv::Reads::EveryPage;
  require(!everyPage.valid() && !everyPage.spillable(), "the page loop's layout holds a block index");
}

// Expert ids, route rows, grouped routes and the experts' slots are uint32,
// routing weights fp32 and activations bf16; a row routes its top k and each
// shared slice, which fills one tile per tileRows rows. A route takes a
// grouped row, and the grouped input and intermediate hold the tileRows - 1
// rows past them that a tile's matmul may read. The grouped input first holds
// the router's fp32 scores, one row of 256 per token, and a narrow step's
// (MoePlan::narrow) them alone: its gate/up pass reads its rows in place.
void checkMoe(splash::ops::MoeWorkspace workspace, splash::ops::MoeShape shape, uint32_t rows, uint32_t tileRows) {
  using splash::model::kBFloat16Bytes;
  constexpr uint64_t kRouterScores = 256;
  const uint64_t routes = uint64_t{rows} * (shape.expertsPerToken + shape.sharedSlices);
  const uint64_t routed = uint64_t{rows} * shape.expertsPerToken;
  const uint64_t tiles = std::min(routed / tileRows + shape.experts, routed) +
                         uint64_t{shape.sharedSlices} * ((rows + tileRows - 1) / tileRows);
  require(tiles == splash::ops::moeMaximumTiles(rows, shape, tileRows), "MoE maximum tiles changed from baseline");
  const uint64_t read = routes + tileRows - 1;
  require(workspace.selectedExpertsBytes == routes * sizeof(uint32_t) &&
              workspace.routingWeightsBytes == routes * sizeof(float) &&
              workspace.tileDescriptorsBytes == tiles * sizeof(MoeTileDescriptor) &&
              workspace.tileCountBytes == sizeof(MoeTileCount) &&
              workspace.groupedRoutesBytes == routes * sizeof(uint32_t) &&
              workspace.routeRowsBytes == routes * sizeof(uint32_t) &&
              workspace.expertSlotsBytes == uint64_t{shape.experts} * sizeof(uint32_t) &&
              workspace.groupedInputBytes ==
                  std::max(rows <= MOE_NARROW_ROWS ? 0 : read * shape.hiddenSize * kBFloat16Bytes,
                           uint64_t{rows} * kRouterScores * sizeof(float)) &&
              workspace.expertIntermediateBytes == read * shape.expertIntermediateSize * kBFloat16Bytes &&
              workspace.expertOutputBytes == routes * shape.hiddenSize * kBFloat16Bytes,
          "MoE workspace changed from baseline");
}

void moe() {
  using namespace splash::ops;
  // Flint's: two ungated shared slices behind a sigmoid router.
  constexpr MoeShape kSlices{.hiddenSize = 2048,
                             .experts = 256,
                             .expertsPerToken = 6,
                             .expertIntermediateSize = 512,
                             .router = MoeRouter::SigmoidNormalized,
                             .sharedSlices = 2,
                             .sharedGate = false};
  for (const MoeShape shape : {MoeShape{256, 8, 2, 512}, MoeShape{2048, 256, 8, 512}, kSlices}) {
    for (uint32_t rows = 1; rows <= 2048; ++rows)
      checkMoe(MoE::plan(shape, rows, {MoeExpertTile::M32}).workspace(), shape, rows, 32);
    const auto single = MoE::plan(shape, 8, {MoeExpertTile::M8}).workspace();
    for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
      const auto workspace = MoE::plan(shape, lanes * 8, {MoeExpertTile::M8}).workspace();
      checkMoe(workspace, shape, lanes * 8, 8);
      // The grouped rows, which a lane's narrow step reads in place but its
      // passes write, are the intermediate's.
      require(workspace.expertIntermediateBytes <= lanes * single.expertIntermediateBytes &&
                  workspace.tileDescriptorsBytes <=
                      lanes * single.tileDescriptorsBytes,
              "batched decode workspace exceeds per-lane allocation bound");
    }
    // A staged step of more rows than an 8-row tile's gathers: the plan reads
    // its own rows, and its grouped input holds the grouped rows; one of fewer
    // reads them in place.
    for (uint32_t rows = 1; rows <= 2 * MOE_NARROW_ROWS; ++rows) {
      const MoePlan plan = MoE::plan(shape, rows, {MoeExpertTile::M8});
      const bool narrow = rows <= MOE_NARROW_ROWS;
      require(plan.narrow() == narrow && plan.inputRows() == (narrow ? MOE_NARROW_ROWS : rows),
              "a staged step past the narrow rows read its rows in place");
      checkMoe(plan.workspace(), shape, rows, 8);
    }
    // Chained passes' counters follow the tile count: a word for each tile's
    // gate/up arrivals and one for each of its down column tiles; their
    // kernels run tiles of 8 and 32 rows alone.
    for (const MoeExpertTile tile : {MoeExpertTile::M8, MoeExpertTile::M32}) {
      const MoePlan plan = MoE::plan(shape, 64, {.expertTile = tile, .chainedPasses = true});
      require(plan.workspace().tileCountBytes ==
                  sizeof(MoeTileCount) + uint64_t{plan.maximumTiles()} * (1 + shape.hiddenSize / 64) * sizeof(uint32_t),
              "chained MoE passes' counters changed from baseline");
    }
    rejects([&] {
      (void)MoE::plan(shape, 64, {.expertTile = MoeExpertTile::M32, .int8Passes = true, .chainedPasses = true,
                                  .matrixTile = true});
    }, "invalid MoE chained passes", "chained int8 passes were planned");
    // (A routing of other than one shared slice has no 16-row passes at all.)
    rejects([&] { (void)MoE::plan(shape, 16, {.expertTile = MoeExpertTile::M16, .chainedPasses = true}); },
            shape.sharedSlices == 1 ? "invalid MoE chained passes" : "invalid MoE expert tiles",
            "chained passes on 16-row tiles were planned");
    // A plan on the matrix tile reads its rows in place at any count: its
    // grouped input holds the router's scores alone, and it reads no row more.
    for (const uint32_t rows : {17U, 64U, 2048U}) {
      const MoePlan plan = MoE::plan(shape, rows, {.expertTile = MoeExpertTile::M32, .chainedPasses = rows <= 64,
                                                   .matrixTile = true});
      require(plan.readsInPlace() && !plan.narrow() && plan.inputRows() == rows &&
                  plan.workspace().groupedInputBytes == uint64_t{rows} * shape.routerWidth() * sizeof(float),
              "a step on the matrix tile holds grouped rows");
    }
    // An int8 plan adds its rows' codes, in place too, to the matrix tile's scratch, whose intermediate then holds either
    // pass's rows.
    const auto int8 = MoE::plan(shape, 2048, {.expertTile = MoeExpertTile::M32, .int8Passes = true, .matrixTile = true})
                          .workspace();
    const uint64_t routes = uint64_t{2048} * shape.routesPerToken();
    require(int8.groupedInputBytes == uint64_t{2048} * shape.routerWidth() * sizeof(float) &&
                int8.inputCodesBytes >= uint64_t{2048} * shape.hiddenSize &&
                int8.expertIntermediateBytes >= routes * shape.expertIntermediateSize * sizeof(uint16_t),
            "an int8 MoE plan holds gathered codes, or too few of its intermediate's");
    rejects([&] { (void)MoE::plan(shape, 64, {.expertTile = MoeExpertTile::M32, .int8Passes = true}); },
            "invalid MoE int8 passes", "int8 passes without the matrix tile were planned");
    rejects([&] { (void)MoE::plan(shape, 64, {.expertTile = MoeExpertTile::M8, .matrixTile = true}); },
            "invalid MoE matrix tile", "8-row tiles on the matrix tile were planned");
    rejects([&] {
      (void)MoE::plan(shape, 64, {.expertTile = MoeExpertTile::M32, .chainedPasses = true, .matrixTile = true,
                                  .downColumnTiles = 4});
    }, "invalid MoE down threadgroups", "chained down threadgroups of several column tiles were planned");
    rejects([&] { (void)MoE::plan(shape, 64, {.expertTile = MoeExpertTile::M32, .downColumnTiles = 4}); },
            "invalid MoE down threadgroups", "staged down threadgroups of several column tiles were planned");
    rejects([&] {
      (void)MoE::plan(shape, 64, {.expertTile = MoeExpertTile::M32, .matrixTile = true, .downColumnTiles = 3});
    }, "invalid MoE down threadgroups", "down threadgroups past the hidden size were planned");
    for (const uint32_t rows : {0U, SPLASH_PREFILL_EXPERT_ROWS + 1U})
      rejects([&] { (void)MoE::plan(shape, rows, {MoeExpertTile::M32}); }, "invalid MoE rows",
              "a MoE step of no rows or past the budget was planned");
  }
  rejects([] { (void)MoE::plan({}, 1, {MoeExpertTile::M32}); },
          "invalid MoE workspace shape", "a MoE plan of an empty shape was sized");
  // No kernel routes a softmax router's two shared slices.
  MoeShape uncompiled = kSlices;
  uncompiled.router = MoeRouter::Softmax;
  rejects([&] { (void)MoE::plan(uncompiled, 1, {MoeExpertTile::M32}); }, "invalid MoE workspace shape",
          "a MoE plan of a routing no kernel compiles was sized");
  // Nor a sigmoid router past the experts its kernels route.
  uncompiled = kSlices;
  uncompiled.experts = SPLASH_MOE_EXPERT_SLOTS + 1;
  rejects([&] { (void)MoE::plan(uncompiled, 1, {MoeExpertTile::M32}); }, "invalid MoE workspace shape",
          "a MoE plan of more experts than its routing's kernels route was sized");
}

void sampling() {
  using splash::ops::DraftSelector;
  using splash::ops::Sampling;
  // Independent ABI formulas, including one lane and B1-B4 batch
  // extents. No backend, allocation or GPU graph is needed to size buffers.
  for (uint32_t rows : {1U, 8U, 16U, 24U, 32U,
                        std::numeric_limits<uint32_t>::max()}) {
    const auto workspace = Sampling::workspace(rows);
    const uint64_t count = rows;
    require(workspace.argmaxValuesBytes == count * 16 * 4 &&
                workspace.argmaxIndicesBytes == count * 16 * 4 &&
                workspace.partialMassesBytes == count * 16 * 12 &&
                workspace.vocabularyRowsBytes == count * 12,
            "target sampling workspace changed from the shipped 16-shard ABI");
  }
  for (uint32_t positions : {1U, 7U, 14U, 21U, 28U,
                             std::numeric_limits<uint32_t>::max()}) {
    const auto workspace = DraftSelector::workspace(positions);
    const uint64_t count = positions;
    // Partial values carry the 16 x 16 edge table of every position behind
    // the partials of the most shards a row takes (32: DraftSelector::shards
    // picks 2 to 32 of them by the GPU's cores).
    require(workspace.partialIdsBytes == count * 32 * 16 * 4 &&
                workspace.partialValuesBytes == count * (32 + 16) * 16 * 4 &&
                workspace.candidatesBytes == count * 16 * 4 &&
                workspace.unaryBytes == count * 16 * 4,
            "draft sampling workspace changed from the 32-shard ABI");
  }
  rejects([] { (void)Sampling::workspace(0); }, "invalid sampling workspace row count",
          "a sampling workspace of no rows was sized");
  rejects([] { (void)DraftSelector::workspace(0); },
          "invalid draft selector workspace position count",
          "a draft selector workspace of no positions was sized");
  // A family's stop tokens fill the places the kernels compare, those past
  // its list with SPLASH_NO_TOKEN, which is no stop token.
  using splash::ops::StopTokens;
  constexpr StopTokens two{248044, 248046};
  static_assert(std::ranges::equal(two.ids, std::array{248044U, 248046U, SPLASH_NO_TOKEN, SPLASH_NO_TOKEN}) &&
                std::ranges::equal(two.tokens(), std::array{248044U, 248046U}) && two.contains(248046) &&
                !two.contains(SPLASH_NO_TOKEN) && StopTokens{}.tokens().empty());
  constexpr StopTokens four{150001, 150003, 150005, 150018};
  static_assert(four.tokens().size() == SPLASH_STOP_TOKENS && four.contains(150018) && !four.contains(150002));
  rejects([] { (void)StopTokens{1, 2, 3, 4, 5}; }, "more stop tokens than the sampling kernels compare",
          "five stop tokens were taken");
  rejects([] { (void)StopTokens{1, SPLASH_NO_TOKEN}; }, "SPLASH_NO_TOKEN",
          "SPLASH_NO_TOKEN was taken as a stop token");
}

// An indexer's pieces of a prefill tile's 256 rows, a verify's 32 and a
// decode row, at every count of groups up to DeepSeek-V4.1-Flash's context
// of 2^20 tokens, which its layers from the candidate layer on compress 1:1:
// as many rows as their scores fit, and their blocks of the model's 8 groups,
// and of 3, which do not divide the scores, in the block scratch of their
// tile's rows. A piece of fewer of a tile's rows is no larger.
void latentIndex() {
  using splash::ops::LatentIndex;
  for (const uint32_t block : {8U, 3U})
    for (const uint32_t rows : {256U, 32U, 1U}) {
      const uint64_t blockBytes = LatentIndex::blockBytes(block, rows);
      for (uint32_t groups = 1; groups <= 1U << 20; ++groups) {
        const uint64_t piece = LatentIndex::pieceRows(groups, rows), blocks = (groups + block - 1) / block;
        const uint64_t scoreBytes = piece * groups * sizeof(float);
        if (!piece || piece > rows || scoreBytes > LatentIndex::kScoreBytes ||
            (piece < rows && scoreBytes + groups * sizeof(float) <= LatentIndex::kScoreBytes) ||
            piece * blocks * sizeof(float) > blockBytes)
          throw std::runtime_error("latent index piece of " + std::to_string(rows) + " rows of " +
                                   std::to_string(groups) + " groups in blocks of " + std::to_string(block) +
                                   " does not fit its scratch, or leaves rows that would");
      }
    }
  // A fresh prompt of 65,793 tokens: 255 rows of 8,225 blocks a piece.
  require(LatentIndex::pieceRows(65'793, 256) == 255 && LatentIndex::blockBytes(8, 256) >= 255 * 8'225 * 4,
          "latent index piece past 65,536 groups changed");
  rejects([] { (void)LatentIndex::pieceRows(0, 256); }, "invalid latent index piece",
          "a latent index piece of no groups was sized");
  rejects([] { (void)LatentIndex::pieceRows(1, 0); }, "invalid latent index piece",
          "a latent index piece of no rows was sized");
  rejects([] { (void)LatentIndex::blockBytes(0, 256); }, "invalid latent block scratch",
          "a latent block scratch of no groups a block was sized");
  rejects([] { (void)LatentIndex::blockBytes(8, 0); }, "invalid latent block scratch",
          "a latent block scratch of no rows was sized");
}

} // namespace

int main() {
  try {
    attention();
    decodeStepWorkspaces();
    attentionReads();
    blockIndexReader();
    moe();
    sampling();
    latentIndex();
    std::cout << "operator workspace: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << "operator workspace: FAIL: " << error.what() << '\n';
    return 1;
  }
}

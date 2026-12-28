#include "ChainRows.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "ops/AttentionPlanning.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RelativeAttention.hpp"
#include "model/RopeScaling.hpp"
#include "ops/RoPE.hpp"

#include "AttentionFixture.hpp"
#include "AttentionSplitsReference.hpp"
#include "HostKvExtents.hpp"
#include "LinearInputReference.hpp"
#include "LinearNumerics.hpp"
#include "NormReference.hpp"
#include "Nvfp4PageFormatReference.hpp"
#include "RotatedKv.hpp"
#include "StagedKvStore.hpp"
#include "TestFamilies.hpp"
#include "TestLanes.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/LaneRows.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

// So many cores that they bound no sparse step's splits.
constexpr uint32_t kManyCores = 8192;
constexpr splash::ops::AttentionCalibration kApple10Row =
    splash::test::onCores(splash::ops::kApple10Attention, kManyCores);
// As Apple9's, whose prompt chunks attend in tiles.
constexpr splash::ops::AttentionCalibration kTileRow = [] {
  splash::ops::AttentionCalibration row = kApple10Row;
  row.chunkPart.reset();
  row.chunkListPart.reset();
  return row;
}();
constexpr uint32_t kCores = 32;
constexpr splash::ops::AttentionCalibration kApple10On32Cores = splash::test::onCores(kApple10Row, kCores);
constexpr splash::ops::Int8Activations kInt8 = splash::ops::Int8Activations::On;
constexpr splash::ops::Int8Activations kBf16 = splash::ops::Int8Activations::Off;

using namespace splash;
using test::HostKvExtents;
using test::attentionRow;
using test::bf16ToFloat;
using test::floatToBf16;
using test::moveBlock;
using test::ulpBf16;

static_assert(!std::is_aggregate_v<ops::AttentionPlan> && !std::is_default_constructible_v<ops::AttentionPlan> &&
              !std::is_copy_assignable_v<ops::AttentionPlan>);

using splash::test::rejects;
using splash::test::require;

using Geometry = splash::test::AttentionGeometry;
const std::vector<Geometry> kGeometries = splash::test::familyAttentionGeometries();

// The rotated formats' readers are INT8's loop over expanded codes, so by default rot8 and rot4, which have every code
// width, run a sample of the cases on the first geometry of each reader. --all-formats runs every case of every format.
bool allFormats = false;
bool sampled(kv::Format format) { return kv::rotated(format) && !allFormats; }
bool briefly(kv::Format format) {
  return sampled(format) && test::keyBits(format) == 8 && test::valueBits(format) == 8;
}
std::vector<kv::Format> formatsOf(const Geometry &geometry) {
  std::vector<kv::Format> formats = splash::test::familyKvFormats(geometry);
  if (allFormats) return formats;
  const auto reads = [](const Geometry &each) { return each.layout(kv::Format::Int8).reads; };
  const auto first = std::find_if(kGeometries.begin(), kGeometries.end(),
                                  [&](const Geometry &each) { return reads(each) == reads(geometry); });
  std::erase_if(formats, [&](kv::Format format) {
    return kv::rotated(format) &&
           !(*first == geometry && (format == kv::Format::Rotated8 || format == kv::Format::Rotated4));
  });
  return formats;
}

constexpr uint32_t kLaneRows = ops::kNarrowLaneRows;
static_assert(kLaneRows == kv::kAttentionTileRows);

bool selectsBlocks(kv::Layout layout) { return layout.reads == kv::Reads::SelectedBlocks; }

uint32_t denseTileParts(uint32_t queryHeads, kv::Layout layout) {
  return SPLASH_ATTENTION_TILE_PARTS(queryHeads / layout.kvHeads);
}

kv::ChunkedPrefillParams sequenceOf(uint32_t history, uint32_t rows) {
  return ops::PagedAttention::chunkParams(history, rows, (history + rows + 31) / 32);
}

ops::AttentionPlan planOf(std::span<const kv::ChunkedPrefillParams> sequences, ops::StepKind step, uint32_t queryHeads,
                          kv::Layout layout, ops::Int8Activations int8 = kBf16,
                          uint32_t slots = 4 * ops::kAttentionSequenceSplits,
                          ops::AttentionCalibration calibration = kTileRow, uint32_t selectedBlocks = 0) {
  ops::AttentionWorkspace capacity = ops::PagedAttention::workspace(slots, queryHeads, layout);
  if (step == ops::StepKind::Prefill) capacity.partialsBytes += ops::PagedAttention::stageBytes(layout, calibration);
  return ops::PagedAttention::plan(sequences, queryHeads, layout, calibration, int8, capacity, step,
                                   {.selectedBlocks = selectedBlocks});
}
// The pages a prompt chunk's parts read expanded: a dense rotated format's 4-bit ones.
bool expands(kv::Layout layout) {
  return kv::rotated(layout.format) && test::valueBits(layout.format) == 4 && !selectsBlocks(layout);
}
// A chunk's parts read a rotated format's pages as INT8's.
kv::Layout chunkLayout(kv::Layout layout) {
  if (kv::rotated(layout.format)) layout.format = kv::Format::Int8;
  return layout;
}
// A decode step's one lane has the same plan (checkStepSplits).
ops::AttentionPlan planOf(kv::ChunkedPrefillParams sequence, uint32_t queryHeads, kv::Layout layout,
                          ops::Int8Activations int8 = kBf16, ops::AttentionCalibration calibration = kTileRow) {
  return planOf(std::span(&sequence, 1), ops::StepKind::Prefill, queryHeads, layout, int8,
                ops::kAttentionSequenceSplits, calibration);
}

std::string kernelPrefix(kv::Layout layout) { return std::string(kv::formatFacts(layout.format)->kernelPrefix); }

std::string pipelineName(bool split, uint32_t queryHeads, kv::Layout layout) {
  const bool sparse = selectsBlocks(layout);
  // The first compiled geometry, of four KV heads, has no suffix.
  const std::string suffix = layout.kvHeads == 4 ? "" : "_kv" + std::to_string(layout.kvHeads) + "_g" +
                                                            std::to_string(queryHeads / layout.kvHeads) +
                                                            (sparse ? "_vt" : "");
  const std::string format = kernelPrefix(layout) + "_";
  const std::string reduce =
      std::string(sparse ? "sparse_" : "") + (kv::rotated(layout.format) ? "rotated_reduce" : "reduce");
  return "attention_" + (split ? format + (sparse ? "sparse" : "split") : reduce) +
         suffix;
}

std::string locatedSplitName(uint32_t queryHeads, kv::Layout layout) {
  return "attention_" + kernelPrefix(layout) + "_sparse_located_kv" +
         std::to_string(layout.kvHeads) + "_g" + std::to_string(queryHeads / layout.kvHeads) + "_vt";
}

std::string chunkPipelineName(bool split, uint32_t queryHeads, kv::Layout layout) {
  const bool sparse = selectsBlocks(layout);
  std::string name = pipelineName(split, queryHeads, split ? chunkLayout(layout) : layout);
  const std::string from = split ? sparse ? "_sparse" : "_split" : "_reduce";
  const std::string to = split ? sparse ? "_sparse_chunk" : "_chunk" : "_chunk_reduce";
  return name.replace(name.find(from), from.size(), to);
}

ops::AttentionPlan chunkPlanOf(std::span<const kv::ChunkedPrefillParams> sequences, uint32_t queryHeads,
                               kv::Layout layout, uint32_t cores = 16, uint32_t slots = ops::kAttentionSequenceSplits) {
  return planOf(sequences, ops::StepKind::Prefill, queryHeads, layout, kBf16, slots, test::onCores(kApple10Row, cores));
}

void checkChunkPlan(uint32_t queryHeads, kv::Layout layout) {
  const bool sparse = selectsBlocks(layout), rotated = kv::rotated(layout.format);
  // No parts read a rotated format through block lists.
  if (rotated && sparse) {
    for (const uint32_t rows : {1U, 64U, 2048U}) {
      const std::array one{sequenceOf(32'768, rows)};
      const auto plan = chunkPlanOf(one, queryHeads, layout);
      require(!plan.chunk && plan.splitPipeline() == pipelineName(true, queryHeads, layout) &&
                  plan.reducePipeline() == pipelineName(false, queryHeads, layout),
              "a rotated format's prompt chunk ran in parts through block lists");
    }
    return;
  }
  const uint32_t kvHeads = layout.kvHeads, group = queryHeads / kvHeads, partRows = sparse ? 4 * group : 32;
  // INT8 query codes take a quarter of a part's partials.
  const uint64_t codes = partRows * uint64_t{layout.headDimension};
  const std::string split = chunkPipelineName(true, queryHeads, layout),
                    reduce = chunkPipelineName(false, queryHeads, layout);
  ops::AttentionWorkspace arena = ops::PagedAttention::workspace(ops::kAttentionSequenceSplits, queryHeads, layout);
  // Two passes' pages, their table and a page index's alignment.
  const uint32_t stage = expands(layout) ? 512 : 0;
  const uint64_t stageBytes = ops::PagedAttention::stageBytes(layout, kApple10Row);
  require(stageBytes == (stage ? stage * chunkLayout(layout).bytesPerLayerPage() + kv::kMaximumPhysicalTokens / 32 * 8 +
                                     (1U << SPLASH_KV_PAGE_INDEX_BITS)
                               : 0) &&
              !ops::PagedAttention::stageBytes(layout, ops::kApple9Attention),
          "a chunk's stage does not hold two passes' pages, or a format or a GPU that expands none has one");
  arena.partialsBytes += stageBytes;
  for (const uint32_t cores : {10U, 12U, 16U, 32U, 40U, 60U, 64U, 80U})
    for (uint32_t rows = 1; rows <= 2048; ++rows)
      for (const uint32_t history : {0U, 2000U, 32'768U, 1'000'000U}) {
        const std::array one{sequenceOf(history, rows)};
        const auto plan = chunkPlanOf(one, queryHeads, layout, cores);
        const uint32_t parts = (rows * group + partRows - 1) / partRows, splits = plan.sequences()[0].splits,
                       pages = (history + rows + 31) / 32;
        // Few parts do not repay the expansion of their pages, nor, past the stage, parts that leave the GPU idle.
        if (stage && (parts < 8 || (pages > stage && 2 * parts * kvHeads * layout.headDimension < 3 * 256 * cores))) {
          require(!plan.chunk && plan.splitPipeline() == pipelineName(true, queryHeads, layout) &&
                      plan.reducePipeline() == pipelineName(false, queryHeads, layout),
                  "a chunk that does not repay the expansion of its pages left the tiles");
          continue;
        }
        require(plan.chunk && plan.sparse == sparse && plan.partRows(plan.sequences()[0]) == partRows &&
                    plan.splitPipeline(plan.dispatches()[0]) == split &&
                    plan.reducePipeline(plan.dispatches()[0]) == reduce,
                "a prompt chunk's plan runs the wrong pipelines");
        require(splits >= 1 && splits <= std::min(pages, kv::kAttentionMaximumSplits),
                "a chunk's splits are none or more than its pages");
        require(plan.dispatches().size() == 1 && plan.chunkParts(plan.sequences()[0]) == parts,
                "a chunk of one sequence took more than one dispatch or other parts than its fused rows'");
        const auto groups = plan.splitGroups(plan.dispatches()[0]), reduced = plan.chunkReduceGroups(plan.sequences()[0]);
        require(groups.x == uint64_t{kvHeads} * parts * splits && groups.y == 1 && groups.z == 1 && reduced.x == kvHeads &&
                    reduced.y == uint64_t{rows} * group && reduced.z == 1,
                "a chunk's grids are not its parts' splits and its fused rows");
        const uint64_t threadgroups = uint64_t{parts} * kvHeads * splits;
        // Parts that fill the GPU four times over read a long history in passes of 4 MiB.
        const uint32_t pass = sparse ? 0 : (4 << 20) / (2 * 32 * chunkLayout(layout).dataBytesPerTokenHead()),
                       passes = (!stage || pages <= stage) &&
                                        (sparse || parts * kvHeads < 8 * cores || pages < 2 * pass)
                                    ? 1
                                    : std::min(pages / pass, 255U);
        require(plan.passPages() == pass && plan.sequences()[0].passes == passes && (passes == 1 || splits == 1),
                "a chunk does not read its history in passes of 4 MiB of a KV head");
        // From one and a half times on they take as many splits instead, or what the workspace holds.
        const uint32_t runs = !pass || passes > 1 || parts * kvHeads < 3 * cores || pages < 2 * pass ? 1 : pages / pass;
        require(splits >= std::min(runs, 64 * queryHeads / (parts * kvHeads)),
                "a chunk's splits read more than 4 MiB of a KV head");
        // Codes alone take whole slots of partials, and a part that pauses between passes leaves partials, as one of a
        // rotated format does for the reduce that turns its rows back.
        const uint64_t alone = sparse ? 0 : (threadgroups + 3) / 4 * 4;
        const uint64_t slots = splits == 1 && passes == 1 && !rotated ? alone : threadgroups * 4;
        const auto written = plan.workspace();
        require(written.partialsBytes == slots * codes + stageBytes && written.statisticsBytes == slots * partRows * 2,
                "a chunk's workspace is not its parts' codes or partials");
        require(written.partialsBytes <= arena.partialsBytes && written.statisticsBytes <= arena.statisticsBytes,
                "a chunk does not fit a prompt chunk's workspace");
      }
  if (stage) {
    // The stage holds one sequence's pages, and one that does not repay it keeps them all in tiles.
    std::vector<kv::ChunkedPrefillParams> sequences{sequenceOf(4000, 130), sequenceOf(0, 512), sequenceOf(65'536, 400)};
    const auto together = chunkPlanOf(sequences, queryHeads, layout), tails = ops::PagedAttention::lastTiles(together);
    require(together.chunk && together.dispatches().size() == 3 && tails.dispatches().size() == 3 &&
                tails.splitPipeline() == split && tails.reducePipeline() == reduce &&
                tails.sequences()[2].passes == together.sequences()[2].passes && together.sequences()[2].passes > 1 &&
                tails.chunkParts(tails.sequences()[2]) == 1,
            "sequences that expand their pages share a dispatch, or their last rows depart from their passes");
    sequences.push_back(sequenceOf(65'536, 5));
    require(!chunkPlanOf(sequences, queryHeads, layout).chunk,
            "a command of a chunk that does not repay its expansion left the tiles");
    const std::array one{sequenceOf(4000, 60)};
    const auto slots = static_cast<uint32_t>(stageBytes / ops::PagedAttention::workspace(1, queryHeads, layout).partialsBytes);
    require(chunkPlanOf(one, queryHeads, layout).chunk &&
                !ops::PagedAttention::plan(one, queryHeads, layout, kApple10Row, kBf16,
                                           ops::PagedAttention::workspace(slots, queryHeads, layout),
                                           ops::StepKind::Prefill)
                     .chunk,
            "a chunk expands its pages into a workspace that holds no stage");
    return;
  }
  const std::array sequences{sequenceOf(4000, 13), sequenceOf(0, 1), sequenceOf(65'536, 40), sequenceOf(300, 5),
                             sequenceOf(9000, 333)};
  const auto together = chunkPlanOf(sequences, queryHeads, layout);
  uint32_t slots = 0, most = 0, places = 0;
  for (size_t s = 0; s < sequences.size(); ++s) {
    const ops::AttentionPlan::Sequence &sequence = together.sequences()[s];
    places += together.chunkParts(sequence) * sequence.splits;
    slots += together.chunkShare(sequence).slots;
    most = std::max(most, sequence.splits);
  }
  require(together.dispatches().size() == 1 && together.dispatches()[0].sequences == sequences.size() &&
              together.dispatches()[0].tiles == places && together.dispatches()[0].slots == slots &&
              together.dispatches()[0].splits == most &&
              together.splitGroups(together.dispatches()[0]).x == uint64_t{kvHeads} * places,
          "a chunk's sequences that fit the workspace do not share one dispatch");
  const std::array longest{sequenceOf(9000, 13), sequenceOf(9000, 5), sequenceOf(9100, 9)};
  const auto whole = chunkPlanOf(longest, queryHeads, layout, 80);
  uint32_t largest = 0;
  for (const ops::AttentionPlan::Sequence &sequence : whole.sequences()) {
    require(sequence.splits > 1, "a short chunk after a long history does not split");
    largest = std::max(largest, whole.chunkShare(sequence).slots);
  }
  const uint32_t tileSlots = 8 * queryHeads * (sparse ? 1 : 4) / partRows;
  const auto apart = chunkPlanOf(longest, queryHeads, layout, 80, (largest + tileSlots - 1) / tileSlots);
  uint32_t next = 0;
  for (const ops::AttentionPlan::Dispatch &dispatch : apart.dispatches()) {
    require(dispatch.first == next && dispatch.sequences && dispatch.slots <= apart.workspaceSlots,
            "a chunk's dispatch does not fit its workspace or skips a sequence");
    next += dispatch.sequences;
  }
  require(next == longest.size() && apart.dispatches().size() > 1,
          "a chunk's sequences that do not fit one workspace were not dispatched in turn");
  for (const uint32_t cores : {10U, 16U, 32U, 60U, 64U, 80U}) {
    const std::vector<kv::ChunkedPrefillParams> full(SPLASH_MAXIMUM_BATCH_WIDTH, sequenceOf(4000, 5));
    const auto plan = chunkPlanOf(full, queryHeads, layout, cores);
    require(std::ranges::all_of(plan.sequences(), [](const auto &sequence) { return sequence.splits == 1; }) &&
                chunkPlanOf(std::span(full).first(1), queryHeads, layout, cores).sequences()[0].splits > 1,
            "sequences that fill the GPU together split as each does alone");
  }
  // Sequences of few rows take more of the arena than one chunk of as many rows.
  for (const uint32_t rows : {1U, 33U, 100U}) {
    const std::vector<kv::ChunkedPrefillParams> many(std::min(64U, 2048U / rows), sequenceOf(5000, rows));
    for (const uint32_t cores : {16U, 80U}) {
      const auto plan = chunkPlanOf(many, queryHeads, layout, cores);
      const ops::AttentionWorkspace written = plan.workspace();
      require(written.partialsBytes <= arena.partialsBytes && written.statisticsBytes <= arena.statisticsBytes,
              "a command's dispatches do not fit a prompt chunk's workspace");
      for (const ops::AttentionPlan::Dispatch &dispatch : plan.dispatches()) {
        uint32_t exact = 0, even = 0;
        for (const auto &sequence : plan.sequences().subspan(dispatch.first, dispatch.sequences)) {
          exact += plan.chunkParts(sequence) * sequence.splits;
          even = (even + 1) / 2 * 2 + plan.chunkParts(sequence) * sequence.splits;
        }
        const auto [shift, places] = plan.chunkPlaces(dispatch);
        require(exact <= SPLASH_ATTENTION_CHUNK_ENTRIES ? !shift && places == exact : shift == 1 && places == even,
                "a chunk's sequences leave threadgroups empty between them");
      }
    }
  }
  const auto tails = ops::PagedAttention::lastTiles(together);
  require(tails.lastRows() && !together.lastRows() && tails.splitPipeline() == split && tails.reducePipeline() == reduce,
          "the plan of a chunk's last rows departed from its kernels");
  std::vector<kv::ChunkedPrefillParams> lastRows;
  for (const kv::ChunkedPrefillParams &sequence : sequences)
    lastRows.push_back(sequenceOf(sequence.committed_tokens + sequence.chunk_tokens - 1, 1));
  const auto rowsAlone = chunkPlanOf(lastRows, queryHeads, layout);
  for (size_t s = 0; s < sequences.size(); ++s)
    require(tails.chunkParts(tails.sequences()[s]) == 1 && tails.sequences()[s].passes == 1 &&
                tails.chunkReduceGroups(tails.sequences()[s]).y == group &&
                tails.sequences()[s].splits == rowsAlone.sequences()[s].splits,
            "a chunk's last rows do not split as a chunk of them alone");
  const std::array tall{sequenceOf(0, 2048)};
  if (sparse)
    require(chunkPlanOf(tall, queryHeads, layout, 16, 1).workspace().partialsBytes == 0,
            "a sparse chunk of one split takes a workspace");
  else
    rejects([&] { (void)chunkPlanOf(tall, queryHeads, layout, 16, 1); },
            "the attention workspace holds no sequence's splits", "a workspace too small for a chunk was accepted");
  require(!planOf(sequences, ops::StepKind::Prefill, queryHeads, layout, kBf16, 4 * ops::kAttentionSequenceSplits,
                  test::onCores(ops::kApple9Attention, 10))
               .chunk,
          "an Apple9 chunk attends in parts");
}

void checkSplitRule(uint32_t queryHeads, kv::Layout layout) {
  const bool sparse = selectsBlocks(layout);
  const std::string reduce = pipelineName(false, queryHeads, layout);
  for (uint32_t rows = 1; rows <= 2048; ++rows)
    for (const uint32_t history : {0U, 4000U, 8192U, 32768U, 131072U, 1'000'000U}) {
      const auto plan = planOf(sequenceOf(history, rows), queryHeads, layout);
      const uint32_t tiles = kv::attentionTiles(rows), splits = test::attentionSplits(rows, history, sparse);
      const std::string split = pipelineName(true, queryHeads, layout);
      require(plan.sequences().size() == 1 && plan.sequences()[0].rows == rows &&
                  plan.sequences()[0].historyTokens == history && plan.sequences()[0].firstTile == 0 &&
                  plan.sequences()[0].splits == splits,
              "a sequence's splits do not follow its rows and history");
      require(plan.splitPipeline() == split && plan.reducePipeline() == reduce, "a plan runs the wrong pipelines");
      require(plan.dispatches().size() == 1, "a sequence alone took more than one dispatch");
      const ops::AttentionPlan::Dispatch &dispatch = plan.dispatches()[0];
      const auto groups = plan.splitGroups(dispatch), reduceGroups = plan.reduceGroups(dispatch);
      const uint32_t partRows = kv::kAttentionTileRows / denseTileParts(queryHeads, layout);
      require(dispatch.sequences == 1 && dispatch.tiles == tiles && dispatch.splits == splits &&
                  dispatch.slots == tiles * splits &&
                  (sparse ? groups.x == layout.kvHeads * SPLASH_SPARSE_PARTS * splits && groups.y == tiles &&
                                groups.z == 1
                          : groups.x == layout.kvHeads &&
                                groups.y == ((rows - 1) / partRows + 1) * splits && groups.z == 1) &&
                  reduceGroups.x == layout.kvHeads && reduceGroups.y == 8 * queryHeads / layout.kvHeads &&
                  reduceGroups.z == tiles,
              "a plan's split/reduce geometry disagrees");
      const uint64_t fused = uint64_t{tiles} * splits * 8 * queryHeads;
      require(plan.workspace().partialsBytes == fused * 256 * 4 && plan.workspace().statisticsBytes == fused * 2 * 4,
              "a plan's workspace is not its tiles' splits");
    }
  for (uint32_t rows = 1; rows <= kLaneRows; ++rows)
    for (const uint32_t history : {0U, 31U, 7160U, 7161U, 16'383U, 16'384U, 65'536U, 131'072U, 1'000'000U}) {
      const uint64_t pages = (uint64_t{history} + rows + 31) / 32;
      require(planOf(sequenceOf(history, rows), queryHeads, layout).sequences()[0].splits ==
                  std::clamp<uint64_t>((pages + 15) / 16, 32, 128),
              "a tile's splits are not a decode lane's");
    }
  if (!sparse)
    for (const auto [rows, history, splits] :
         {std::array{1U, 0U, 32U}, std::array{8U, 16'384U, 33U}, std::array{8U, 131'072U, 128U},
          std::array{64U, 0U, 4U}, std::array{256U, 1500U, 1U}, std::array{64U, 4096U, 4U},
          std::array{256U, 4096U, 4U}, std::array{64U, 8192U, 8U}, std::array{256U, 16'384U, 8U},
          std::array{64U, 65'536U, 32U}, std::array{256U, 131'072U, 8U}, std::array{512U, 65'536U, 4U},
          std::array{300U, 65'536U, 6U}, std::array{2048U, 131'072U, 1U}, std::array{16U, 65'536U, 32U},
          std::array{40U, 131'072U, 32U}, std::array{16U, 1000U, 16U}})
      require(planOf(sequenceOf(history, rows), queryHeads, layout).sequences()[0].splits == splits,
              "a sequence's split count changed: " + std::to_string(rows) + " rows after " + std::to_string(history));
  if (sparse) {
    const auto selectedPlan = [&](uint32_t history, uint32_t rows, uint32_t selected) {
      const kv::ChunkedPrefillParams seq = sequenceOf(history, rows);
      return ops::PagedAttention::plan(std::span(&seq, 1), queryHeads, layout, kApple10Row, kBf16,
                                       ops::PagedAttention::workspace(ops::kAttentionSequenceSplits, queryHeads, layout),
                                       ops::StepKind::Decode, {.selectedBlocks = selected});
    };
    for (const auto [rows, history, selected, splits] :
         {std::array{8U, 120U, 512U, 4U}, std::array{8U, 1920U, 512U, 32U}, std::array{1U, 131'072U, 512U, 32U},
          std::array{4U, 131'072U, 512U, 43U}, std::array{8U, 32'768U, 512U, 43U},
          std::array{8U, 131'072U, 512U, 43U}, std::array{8U, 524'288U, 512U, 43U},
          std::array{8U, 1'000'000U, 512U, 43U}, std::array{1U, 131'072U, 2048U, 43U}})
      require(selectedPlan(history, rows, selected).sequences()[0].splits == splits,
              "sparse selectedBlocks split count disagrees");
    // A sparse verify step shares four threadgroups a core; a 64-row chunk keeps its 4 splits.
    const auto onCores = [&](std::span<const kv::ChunkedPrefillParams> sequences, uint32_t cores) {
      const bool lanes = sequences.front().chunk_tokens <= SPLASH_TARGET_VERIFY_ROWS;
      return ops::PagedAttention::plan(sequences, queryHeads, layout, test::onCores(kTileRow, cores), kBf16,
                                       ops::PagedAttention::workspace(4 * ops::kAttentionSequenceSplits, queryHeads,
                                                                      layout),
                                       lanes ? ops::StepKind::Decode : ops::StepKind::Prefill,
                                       {.selectedBlocks = 512});
    };
    const uint32_t heads = layout.kvHeads;
    for (const auto [rows, lanes, cores, splits] :
         {std::array{8U, 1U, 16U, 32U / heads}, std::array{8U, 1U, 32U, std::min(32U, 64U / heads)},
          std::array{8U, 2U, 16U, 16U / heads}, std::array{16U, 1U, 16U, 16U / heads},
          std::array{16U, 1U, 32U, std::min(16U, 32U / heads)}, std::array{64U, 1U, 16U, 4U}}) {
      const std::vector<kv::ChunkedPrefillParams> sequences(lanes, sequenceOf(4096, rows));
      const auto plan = onCores(sequences, cores);
      for (const ops::AttentionPlan::Sequence &sequence : plan.sequences())
        require(sequence.splits == splits, "a sparse step's splits do not fill four threadgroups a core: " +
                                               std::to_string(rows) + " rows, " + std::to_string(lanes) +
                                               " lanes, " + std::to_string(cores) + " cores");
    }
  }
}

void checkGrouping(uint32_t queryHeads, kv::Layout layout) {
  const bool sparse = selectsBlocks(layout);
  constexpr ops::StepKind kPrompt = ops::StepKind::Prefill, kDecode = ops::StepKind::Decode;
  const std::array sequences{sequenceOf(4000, 13), sequenceOf(0, 1), sequenceOf(65'536, 40), sequenceOf(300, 5)};
  const auto together = planOf(sequences, kPrompt, queryHeads, layout, kBf16, 4 * ops::kAttentionSequenceSplits, kTileRow);
  uint32_t tiles = 0, slots = 0, most = 0;
  for (size_t s = 0; s < sequences.size(); ++s) {
    const auto alone = planOf(sequences[s], queryHeads, layout);
    require(together.sequences()[s].splits == alone.sequences()[0].splits,
            "a sequence's splits depend on the sequences beside it");
    tiles += kv::attentionTiles(sequences[s].chunk_tokens);
    slots += kv::attentionTiles(sequences[s].chunk_tokens) * alone.sequences()[0].splits;
    most = std::max(most, alone.sequences()[0].splits);
  }
  require(together.dispatches().size() == 1 && together.dispatches()[0].sequences == 4 &&
              together.dispatches()[0].tiles == tiles && together.dispatches()[0].slots == slots &&
              together.dispatches()[0].splits == most,
          "a command's sequences that fit the workspace do not share one dispatch");
  for (const uint32_t workspace : {slots - 1, slots, 300U}) {
    const auto apart = planOf(sequences, kPrompt, queryHeads, layout, kBf16, workspace, kTileRow);
    uint32_t next = 0;
    for (const ops::AttentionPlan::Dispatch &dispatch : apart.dispatches()) {
      require(dispatch.slots <= workspace && dispatch.sequences > 0, "a dispatch does not fit its workspace");
      require(dispatch.first == next, "a dispatch's sequences are not the next in order");
      next += dispatch.sequences;
    }
    require(next == sequences.size() && (workspace < slots) == (apart.dispatches().size() > 1),
            "sequences that do not fit one workspace were not dispatched in turn");
  }
  // Two sequences of 160 splits pass a dense dispatch's list; a sparse one lists none.
  const std::array listed{sequences[2], sequences[2]};
  require(planOf(listed, kPrompt, queryHeads, layout).dispatches().size() == (sparse ? 1 : 2),
          "a dense dispatch takes more splits than it lists");
  // Two chunks of the most rows fill a dispatch's tiles each.
  const kv::ChunkedPrefillParams longest = sequenceOf(0, kv::kChunkedPrefillMaximumRows);
  const std::array chunks{longest, longest};
  const auto filled = planOf(chunks, kPrompt, queryHeads, layout, kBf16, 4 * ops::kAttentionSequenceSplits, kTileRow);
  require(filled.dispatches().size() == 2 && filled.dispatches()[0].tiles == SPLASH_ATTENTION_DISPATCH_TILES &&
              filled.dispatches()[1].tiles == SPLASH_ATTENTION_DISPATCH_TILES &&
              filled.dispatches()[0].slots + filled.dispatches()[1].slots <= 4 * ops::kAttentionSequenceSplits,
          "two prompt chunks of the most rows do not take a dispatch each");
  const auto tails = ops::PagedAttention::lastTiles(together);
  require(tails.dispatches().size() == 1 && tails.dispatches()[0].tiles == sequences.size() &&
              tails.splitPipeline() == together.splitPipeline() && tails.reducePipeline() == together.reducePipeline(),
          "the last tiles' plan departed from its sequences'");
  for (size_t s = 0; s < sequences.size(); ++s)
    require(tails.sequences()[s].firstTile == kv::attentionTiles(sequences[s].chunk_tokens) - 1 &&
                tails.sequences()[s].splits == together.sequences()[s].splits,
            "a sequence's last tile does not keep its splits");
  const ops::AttentionCalibration row = sparse ? kApple10Row : kApple10On32Cores;
  const uint32_t stepSlots = ops::PagedAttention::stepSlots(queryHeads, layout, SPLASH_MAXIMUM_BATCH_WIDTH, row);
  std::array<kv::ChunkedPrefillParams, SPLASH_MAXIMUM_BATCH_WIDTH> lanes{};
  for (uint32_t lane = 0; lane < lanes.size(); ++lane) lanes[lane] = sequenceOf(1'000'000 - lane, kLaneRows);
  const auto step = planOf(lanes, kDecode, queryHeads, layout, kBf16, stepSlots, row);
  require(step.dispatches().size() == 1 && (!sparse || step.dispatches()[0].slots == stepSlots),
          "a decode step's lanes over the longest histories do not attend in one dispatch");
  for (uint32_t rows = 1; rows <= SPLASH_TARGET_VERIFY_ROWS; ++rows)
    for (const uint32_t history : {0U, 65'536U, 131'072U, SPLASH_MAXIMUM_CONTEXT_TOKENS - rows}) {
      const uint32_t tiles = kv::attentionTiles(rows);
      const uint32_t splits = planOf(sequenceOf(history, rows), queryHeads, layout).sequences()[0].splits;
      require(tiles * splits <= kv::kAttentionMaximumSplits && (tiles == 1 || splits <= 32),
              "a decode lane's splits exceed a lane's workspace: " + std::to_string(rows) + " rows after " +
                  std::to_string(history));
    }
  for (uint32_t lane = 0; lane < lanes.size(); ++lane)
    lanes[lane] = sequenceOf(SPLASH_MAXIMUM_CONTEXT_TOKENS - SPLASH_TARGET_VERIFY_ROWS - lane,
                             SPLASH_TARGET_VERIFY_ROWS);
  require(planOf(lanes, kDecode, queryHeads, layout, kBf16, stepSlots, row).dispatches().size() == 1,
          "a decode step's 16-row lanes at the longest context do not attend in one dispatch");
  for (const size_t count : {size_t{0}, size_t{SPLASH_MAXIMUM_BATCH_WIDTH + 1}}) {
    const std::vector<kv::ChunkedPrefillParams> many(count, sequenceOf(0, 8));
    for (const ops::StepKind kind : {kPrompt, kDecode})
      rejects([&] { (void)planOf(many, kind, queryHeads, layout, kBf16, stepSlots, row); }, "invalid attention sequences",
              "an attention of no sequences or more than a batch was accepted");
  }
  rejects([&] { (void)planOf(sequences, kPrompt, queryHeads, layout, kBf16, 1); },
          "the attention workspace holds no sequence's splits", "a workspace too small for a sequence was accepted");
  for (const std::vector<kv::ChunkedPrefillParams> &caps :
       {std::vector{sequenceOf(0, 8), sequenceOf(0, 16)}, std::vector{sequenceOf(0, SPLASH_TARGET_VERIFY_ROWS + 1)}})
    rejects([&] { (void)planOf(caps, kDecode, queryHeads, layout, kBf16, stepSlots, row); },
            "a decode step's lanes share a lane cap", "a decode step of two caps or a prompt chunk's rows was planned");
  rejects([&] { (void)ops::PagedAttention::chunkParams(kv::kMaximumPhysicalTokens - 7, 8, 1u << 16); },
          "context_out_of_range", "rows past the physical context were accepted");
  rejects([&] { (void)planOf(sequences[0], queryHeads + 1, layout); },
          selectsBlocks(layout) ? "no sparse attention kernel for layout" : "no paged-attention kernel for layout",
          "a query head count without a kernel was accepted");
}

// The device shares out a dense step's splits (checkListedSplits); a sparse step's lanes keep those they take alone.
void checkStepSplits(uint32_t queryHeads, kv::Layout layout) {
  const bool sparse = selectsBlocks(layout);
  const auto rowOn = [&](uint32_t cores) { return test::onCores(kTileRow, sparse ? kManyCores : cores); };
  const auto plan = [&](std::span<const kv::ChunkedPrefillParams> lanes, ops::StepKind step, uint32_t cores = kCores,
                        uint32_t slots = SPLASH_MAXIMUM_BATCH_WIDTH * kv::kAttentionMaximumSplits) {
    return planOf(lanes, step, queryHeads, layout, kInt8, slots, rowOn(cores));
  };
  const auto most = [&](uint32_t lanes, uint32_t cores) {
    return ops::PagedAttention::stepSlots(queryHeads, layout, lanes, rowOn(cores));
  };
  for (const uint32_t rows : {1U, kLaneRows, kLaneRows + 1, uint32_t{SPLASH_TARGET_VERIFY_ROWS}})
    for (const uint32_t history : {0U, 2048U, 7161U, 65'536U, 1'000'000U}) {
      const std::array one{sequenceOf(history, rows)};
      const uint32_t tiles = kv::attentionTiles(rows), pages = (history + rows + 31) / 32;
      const uint32_t splits = sparse ? plan(one, ops::StepKind::Prefill).sequences()[0].splits
                                     : std::min(pages, kv::kAttentionMaximumSplits);
      for (const uint32_t lanes : test::checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH))
        for (const uint32_t cores : {10U, kCores, 60U, 64U, 80U}) {
          const std::vector<kv::ChunkedPrefillParams> equal(lanes, one[0]);
          const auto step = plan(equal, ops::StepKind::Decode, cores);
          require(step.splitPipeline() == plan(equal, ops::StepKind::Prefill, cores).splitPipeline(),
                  "a decode step's lanes do not score the queries a prompt chunk of them would");
          require(std::ranges::all_of(step.sequences(), [&](const auto &lane) { return lane.splits == splits; }),
                  "a decode step's lanes plan other splits than one a page, or a sparse one's than alone");
          std::vector<kv::ChunkedPrefillParams> steep(lanes, sequenceOf(0, rows));
          steep.back() = one[0];
          for (const std::vector<kv::ChunkedPrefillParams> &all : {equal, steep})
            require(plan(all, ops::StepKind::Decode, cores, most(lanes, cores)).dispatches().size() == 1,
                    "a decode step's workspace does not hold its lanes in one dispatch");
          require(step.stepSplits().has_value() == !sparse, "the device lists other splits than a dense step's");
          if (!step.stepSplits()) continue;
          const SplashAttentionStepParams &listed = *step.stepSplits();
          const ops::AttentionPlan::Dispatch &dispatch = step.dispatches()[0];
          const auto groups = step.splitGroups(dispatch);
          require(step.dispatches().size() == 1 && dispatch.sequences == lanes && dispatch.tiles == lanes * tiles &&
                      dispatch.slots == std::min(lanes * tiles * splits, most(lanes, cores)) &&
                      listed.slots == dispatch.slots && groups.x == layout.kvHeads &&
                      groups.y == dispatch.slots * denseTileParts(queryHeads, layout) && groups.z == 1,
                  "a decode step's lanes do not share one dispatch of a step's splits");
          require(listed.lanes == lanes && listed.lane_cap == rows && listed.kv_heads == layout.kvHeads &&
                      listed.parts == denseTileParts(queryHeads, layout) && listed.tile.cores == cores &&
                      listed.tile.resident == 3 * cores,
                  "the device picks a step's splits for another tile, or another device's cores");
          for (uint32_t lane = 0; lane < lanes; ++lane)
            require(listed.pages[lane] == pages, "the device picks a step's splits for other pages");
        }
    }
  for (const uint32_t lanes : {0U, SPLASH_MAXIMUM_BATCH_WIDTH + 1})
    rejects([&] { (void)ops::PagedAttention::stepSlots(queryHeads, layout, lanes, kApple10On32Cores); },
            "invalid attention sequences", "a workspace of no lanes or more than a batch was sized");
  for (const ops::StepKind step : {ops::StepKind::Prefill, ops::StepKind::Decode})
    rejects([&] { (void)planOf(std::array{sequenceOf(2048, 8)}, step, queryHeads, layout, kInt8, 128,
                               test::onCores(kTileRow, 0)); },
            "a device's cores", "an attention was planned on a device of no cores");
  if (sparse) {
    const auto on = [&](uint32_t lanes, uint32_t cores) {
      return ops::PagedAttention::stepSlots(queryHeads, layout, lanes, test::onCores(kTileRow, cores));
    };
    require(layout.kvHeads == 2 && on(1, 1) == 2 && on(1, 10) == 10 && on(5, 10) == 10 && on(6, 10) == 12 &&
                on(64, 10) == 128 && on(4, kCores) == 32 && on(16, kCores) == 32 && on(17, kCores) == 34 &&
                on(64, kCores) == 128 && on(4, 40) == 40 && on(1, 80) == 80 && on(64, 80) == 128 &&
                on(1, 256) == 128 && on(2, 256) == 256,
            "a sparse decode step's most splits are another count");
    return;
  }
  const uint32_t groups = layout.kvHeads * denseTileParts(queryHeads, layout);
  require(most(1, 10) == 128 && most(1, 80) == 128 && most(2, 10) == 129 && most(64, 10) == 191 &&
              most(64, kCores) == 191 && most(4, 40) == (groups == 2 ? 163 : 131) &&
              most(64, 80) == (groups == 2 ? 256 : 223) && most(2, 80) == (groups == 2 ? 256 : 161),
          "a decode step's most splits are another count");
  const std::vector<kv::ChunkedPrefillParams> lanes(8, sequenceOf(2048, SPLASH_TARGET_VERIFY_ROWS));
  require(plan(lanes, ops::StepKind::Decode, kCores, 16).dispatches()[0].slots == 16,
          "a decode step's splits pass its workspace");
  rejects([&] { (void)plan(lanes, ops::StepKind::Decode, kCores, 15); }, "no split of every lane's tiles",
          "a workspace of fewer slots than a step's tiles was accepted");
  rejects([&] { (void)ops::PagedAttention::lastTiles(plan(lanes, ops::StepKind::Decode)); },
          "a decode step reads every row", "a decode step's last tiles were planned");
}

// Lanes that read enough run in parts, but not many beside one far longer history, whose splits the list cannot hold.
void checkLaneParts(const Geometry &geometry) {
  const auto inParts = [&](uint32_t lanes, uint32_t rows, uint32_t history, uint32_t longest) {
    std::vector<kv::ChunkedPrefillParams> step(lanes, sequenceOf(history, rows));
    step.back() = sequenceOf(longest, rows);
    const auto plan = planOf(step, ops::StepKind::Decode, geometry.queryHeads, geometry.layout(kv::Format::Int8), kBf16,
                             4 * ops::kAttentionSequenceSplits, kApple10On32Cores);
    return plan.splitPipeline().find("_lanes") != std::string::npos;
  };
  const bool crowded = geometry.queryHeads == 16 * geometry.kvHeads;
  require(!inParts(4, 16, 512, 512) && inParts(4, 16, 512, 131'072) && inParts(48, 16, 512, 131'072) &&
              inParts(64, 8, 512, 131'072) && inParts(64, 16, 2048, 2048),
          "a decode step's lanes run in parts by something else than the pages they read");
  for (const auto [lanes, longest] : {std::array{64U, 32'768U}, std::array{64U, 131'072U}, std::array{56U, 131'072U}})
    require(inParts(lanes, 16, 512, longest) != crowded, "a long history beside many lanes runs short of splits");
}

// One choice a command, by the pages of its longest split.
void checkInt8Queries(uint32_t queryHeads, kv::Layout layout) {
  const bool rotated = kv::rotated(layout.format), sparse = selectsBlocks(layout);
  const auto named = [&](bool parts, bool int8) {
    const std::string format = kernelPrefix(parts ? chunkLayout(layout) : layout);
    std::string split = parts ? chunkPipelineName(true, queryHeads, layout) : pipelineName(true, queryHeads, layout);
    if (int8 && (layout.format == kv::Format::Int8 || rotated) && !sparse)
      split.replace(split.find(format + "_"), format.size(), format + "q");
    return split;
  };
  // Chunks of 8 rows do not repay the expansion of 4-bit pages, and keep a command's others in tiles.
  const bool parts = !(rotated && sparse);
  const std::string split = named(parts, false), int8Split = named(parts, true),
                    few = named(parts && !expands(layout), false), int8Few = named(parts && !expands(layout), true);
  constexpr ops::AttentionCalibration fromEight = test::onCores(attentionRow(8), 16);
  const auto after = [&](std::vector<kv::ChunkedPrefillParams> sequences, ops::Int8Activations int8) {
    return planOf(sequences, ops::StepKind::Prefill, queryHeads, layout, int8, 4 * ops::kAttentionSequenceSplits,
                  fromEight)
        .splitPipeline();
  };
  require(after({sequenceOf(7160, 8)}, kInt8) == few &&
              after({sequenceOf(7160, 8), sequenceOf(7161, 8)}, kInt8) == int8Few &&
              after({sequenceOf(832, 64)}, kInt8) == split && after({sequenceOf(833, 64)}, kInt8) == int8Split &&
              after({sequenceOf(832, 64), sequenceOf(7161, 8)}, kInt8) == int8Few,
          "INT8 queries do not follow the pages the longest split reads");
  require(after({sequenceOf(7160, 8), sequenceOf(7161, 8)}, kBf16) == few && after({sequenceOf(833, 64)}, kBf16) == split,
          "INT8 queries ran with int8 activations off");
}

// The second of a pool's two layers, so that its region starts past the first one's in every extent.
constexpr uint32_t kLayer = 1;

// Lanes are staged one after another, `stride` rows a KV head. Lanes of one seed hold the same data in any case.
struct Case final {
  uint32_t queryHeads;
  kv::Layout layout;
  uint32_t lanes;
  std::array<uint32_t, SPLASH_MAXIMUM_BATCH_WIDTH> rows{};
  std::array<uint32_t, SPLASH_MAXIMUM_BATCH_WIDTH> seeds{};
  HostKvExtents pool;
  SplashKvLayer layer{};
  metal::MetalBuffer keys;
  metal::MetalBuffer values;
  metal::MetalBuffer queries;
  std::vector<metal::MetalBuffer> tables;
  std::array<std::vector<uint32_t>, SPLASH_MAXIMUM_BATCH_WIDTH> pages;
  std::array<kv::ChunkedPrefillParams, SPLASH_MAXIMUM_BATCH_WIDTH> stores{};
  std::vector<uint32_t> mask;
  uint32_t maskWords = 0;
  metal::MetalBuffer layoutRows{};
  // Its gates are +inf, a sigmoid of 1, unless a check sets them.
  metal::MetalBuffer packed{};
  // False: shader validation loses sums of the pairs of rows' kernel (docs/internals.md), so run gives zeros.
  bool judged = true;

  [[nodiscard]] std::span<const kv::ChunkedPrefillParams> sequences() const { return std::span(stores).first(lanes); }
  [[nodiscard]] ops::AttentionRows attentionRows() const {
    auto *entries = static_cast<SplashLaneRows *>(layoutRows.contents());
    for (uint32_t lane = 0; lane < lanes; ++lane) entries[lane] = {rowBegin(lane), rows[lane]};
    return {layoutRows, rowBegin(lanes)};
  }
  [[nodiscard]] uint32_t rowBegin(uint32_t lane) const {
    return std::accumulate(rows.begin(), rows.begin() + lane, 0U);
  }
  [[nodiscard]] uint64_t stageRow(uint32_t lane) const {
    uint64_t row = 0;
    for (uint32_t before = 0; before < lane; ++before) row += uint64_t{layout.kvHeads} * stores[before].chunk_stride;
    return row;
  }
  [[nodiscard]] uint32_t firstList(uint32_t lane, const ops::AttentionPlan &plan) const {
    uint32_t list = 0;
    for (uint32_t before = 0; before < lane; ++before) list += plan.sequences()[before].lists();
    return list;
  }
  // An INT8 history past 256 tokens then attends by pairs of rows.
  [[nodiscard]] uint32_t selectedBlocks(ops::StepKind step) const {
    return maskWords && step == ops::StepKind::Prefill ? 64 : 0;
  }

  bool attends(uint32_t lane, uint32_t row, uint32_t token) const {
    if (!maskWords) return true;
    const uint32_t block = token / SPLASH_ATTENTION_BLOCK_TOKENS;
    return mask[(uint64_t{rowBegin(lane)} + row) * maskWords + block / 32] >> (block % 32) & 1u;
  }
  uint64_t outputIndex(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension, bool last = false) const {
    return (uint64_t{last ? lane : rowBegin(lane) + row} * queryHeads + head) * 256 + dimension;
  }
  [[nodiscard]] uint64_t packedWidth() const { return (uint64_t{queryHeads} * 2 + uint64_t{layout.kvHeads} * 2) * 256; }
  // Queries [KV head][row][query head][dimension], keys [KV head][row][dimension], values [KV head][dimension][row].
  uint64_t queryIndex(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) const {
    const uint32_t group = queryHeads / layout.kvHeads;
    return (((stageRow(lane) + uint64_t{head / group} * stores[lane].chunk_stride + row) * group + head % group) *
                256 +
            dimension);
  }
  uint64_t keyIndex(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) const {
    return (stageRow(lane) + uint64_t{head} * stores[lane].chunk_stride + row) * 256 + dimension;
  }
  uint64_t valueIndex(uint32_t lane, uint32_t head, uint32_t row, uint32_t dimension) const {
    return stageRow(lane) * 256 + (uint64_t{head} * 256 + dimension) * stores[lane].chunk_stride + row;
  }

  uint32_t page(uint32_t lane, uint32_t token) const { return pages[lane][token / 32]; }

  // In a rotated format, of the turned head.
  float key(uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) const {
    return stored(SPLASH_KV_KEYS, lane, head, token, dimension);
  }
  float value(uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) const {
    return stored(SPLASH_KV_VALUES, lane, head, token, dimension);
  }

  float stored(uint32_t tensor, uint32_t lane, uint32_t head, uint32_t token, uint32_t dimension) const {
    const uint32_t id = page(lane, token), place = token % 32;
    const uint64_t index =
        tensor == SPLASH_KV_KEYS ? pool.keyElement(head, place, dimension) : pool.valueElement(head, place, dimension);
    switch (layout.format) {
    case kv::Format::BFloat16: return bf16ToFloat(pool.slab<uint16_t>(kLayer, tensor, id)[index]);
    case kv::Format::Int8:
      return pool.slab<int8_t>(kLayer, tensor, id)[index] *
             pool.slab<float>(kLayer, tensor + 1, id)[splash_kv_scale_element(head, place)];
    case kv::Format::Q4: break;  // 128-wide heads only (attention_variants_metal_test).
    case kv::Format::Nvfp4:
      return float(test::nvfp4::loadValue(pool.row<uint8_t>(kLayer, tensor, id, head, place),
                                          pool.row<uint8_t>(kLayer, tensor + 1, id, head, place), dimension));
    case kv::Format::Rotated8:
    case kv::Format::RotatedK8V4:
    case kv::Format::Rotated4:
      return float(test::storedValue(layout, tensor, pool.slab<std::byte>(kLayer, tensor, id),
                                     pool.slab<float>(kLayer, tensor + 1, id), head, place, dimension));
    }
    throw std::logic_error("a page of no format");
  }
};

enum class Values : uint8_t { Given, Nvfp4RoundTrip };

void roundTripNvfp4(std::span<float> row) {
  for (size_t first = 0; first < row.size(); first += test::nvfp4::kBlock) {
    const auto block = test::nvfp4::quantize(std::span<const float>(row).subspan(first).first<test::nvfp4::kBlock>());
    for (uint32_t d = 0; d < test::nvfp4::kBlock; ++d) row[first + d] = float(test::nvfp4::dequantize(block, d));
  }
}

metal::MetalBuffer allocate(metal::MetalBackend &backend, uint64_t bytes) {
  if (!bytes) return {};
  auto buffer = test::sharedBuffer(backend, bytes);
  std::memset(buffer.contents(), 0, bytes);
  return buffer;
}

// `bound` sizes what the host lays out; 0 is `rows`.
struct Lane final {
  uint32_t rows;
  uint32_t history;
  uint32_t seed;
  uint32_t bound = 0;
  [[nodiscard]] uint32_t most() const noexcept { return bound ? bound : rows; }
};

// Pages lie mixed over three or more extents, boundary pages first; oneExtent must give the same bits.
Case makeCase(metal::MetalBackend &backend, uint32_t queryHeads, kv::Layout layout, std::span<const Lane> lanes,
              bool oneExtent = false, Values values = Values::Given) {
  std::array<uint32_t, SPLASH_MAXIMUM_BATCH_WIDTH> pageCounts{};
  uint32_t allPages = 0, extent = 0;
  for (size_t lane = 0; lane < lanes.size(); ++lane) {
    pageCounts[lane] = (lanes[lane].history + lanes[lane].most() + 31) / 32;
    allPages += pageCounts[lane];
    extent += lanes[lane].history + lanes[lane].most();
  }
  const auto spread = HostKvExtents::spread(allPages + 2);
  const std::vector<uint32_t> ids = HostKvExtents::mixedPages(spread, allPages, extent + uint32_t(lanes.size()));
  kv::Layout poolLayout = layout;
  poolLayout.attentionLayers = kLayer + 1;
  Case data{queryHeads, layout, uint32_t(lanes.size()), {}, {},
            oneExtent ? HostKvExtents(backend, poolLayout, spread.extentPages * spread.extents, 1)
                      : HostKvExtents(backend, poolLayout, spread.extentPages, spread.extents),
            {}, {}, {}, {}, {}, {}, {}, {}, 0};
  data.layer = data.pool.layer(kLayer);
  data.layoutRows = allocate(backend, SPLASH_MAXIMUM_BATCH_WIDTH * sizeof(SplashLaneRows));
  uint32_t firstPage = 0;
  for (size_t lane = 0; lane < lanes.size(); ++lane) {
    const auto [rows, history, seed, bound] = lanes[lane];
    const uint32_t most = lanes[lane].most();
    data.rows[lane] = rows;
    data.seeds[lane] = seed;
    data.pages[lane].assign(ids.begin() + firstPage, ids.begin() + firstPage + pageCounts[lane]);
    firstPage += pageCounts[lane];
    data.tables.push_back(allocate(backend, uint64_t{pageCounts[lane]} * sizeof(SplashKvPage)));
    data.pool.writeTable(data.pages[lane], data.tables.back());
    data.stores[lane] = ops::PagedAttention::chunkParams(history, most, pageCounts[lane]);
  }
  const uint64_t staged = data.stageRow(data.lanes);
  data.keys = allocate(backend, staged * 256 * 2);
  data.values = allocate(backend, data.keys.sizeBytes());
  data.queries = allocate(backend, staged * (queryHeads / layout.kvHeads) * 256 * 2);
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    const uint32_t seed = data.seeds[lane];
    for (uint32_t token = 0; token < data.stores[lane].committed_tokens; ++token) {
      const uint32_t id = data.page(lane, token);
      for (uint32_t head = 0; head < layout.kvHeads; ++head) {
        const uint64_t slot = splash_kv_scale_element(head, token % 32);
        // INT8 scales differ by token, so that one read at another token's place shows.
        if (test::quantized(layout.format)) {
          data.pool.slab<float>(kLayer, SPLASH_KV_KEY_SCALES, id)[slot] = 0.006f * (1 + float((token + head) % 9) / 16);
          data.pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, id)[slot] =
              0.007f * (1 + float((token * 5 + head) % 11) / 16);
        }
        std::array<float, 256> keyRow{}, valueRow{};
        for (uint32_t dimension = 0; dimension < 256; ++dimension) {
          const int key = int((token * 37 + head * 101 + dimension * 17 + token * dimension * 3 + seed * 7) % 255) - 127;
          const int value =
              int((token * 53 + head * 79 + dimension * 29 + token * dimension * 5 + seed * 19) % 255) - 127;
          keyRow[dimension] = bf16ToFloat(floatToBf16(key * 0.006f));
          valueRow[dimension] = bf16ToFloat(floatToBf16(value * 0.007f));
          const uint64_t keyIndex = data.pool.keyElement(head, token % 32, dimension);
          const uint64_t valueIndex = data.pool.valueElement(head, token % 32, dimension);
          if (kv::rotated(layout.format)) {
            // Factors differ by group and token.
            for (const auto [tensor, code] : {std::pair{SPLASH_KV_KEYS, key}, std::pair{SPLASH_KV_VALUES, value}}) {
              auto *slab = data.pool.slab<uint8_t>(kLayer, tensor, id);
              auto *bytes = slab + test::elementByte(layout, tensor, head, token % 32, dimension);
              if (test::tensorBits(layout.format, tensor) == 8) {
                *bytes = uint8_t(int8_t(code));
                continue;
              }
              *bytes = uint8_t(dimension % 2 ? (*bytes & 0x0f) | (uint32_t(code) & 0xf) << 4
                                             : (*bytes & 0xf0) | (uint32_t(code) & 0xf));
              if (dimension % test::kCodeGroup == 0)
                slab[test::factorByte(layout, tensor, head, token % 32, dimension)] =
                    uint8_t(int8_t(int((token * 13 + head * 7 + dimension * 3 + seed + tensor) % 255) - 127));
            }
          } else if (layout.format == kv::Format::Int8) {
            data.pool.slab<int8_t>(kLayer, SPLASH_KV_KEYS, id)[keyIndex] = key;
            data.pool.slab<int8_t>(kLayer, SPLASH_KV_VALUES, id)[valueIndex] = value;
          }
        }
        if (values == Values::Nvfp4RoundTrip) {
          roundTripNvfp4(keyRow);
          roundTripNvfp4(valueRow);
        }
        if (layout.format == kv::Format::BFloat16)
          for (uint32_t dimension = 0; dimension < 256; ++dimension) {
            data.pool.slab<uint16_t>(kLayer, SPLASH_KV_KEYS, id)[data.pool.keyElement(head, token % 32, dimension)] =
                floatToBf16(keyRow[dimension]);
            data.pool.slab<uint16_t>(kLayer, SPLASH_KV_VALUES, id)[data.pool.valueElement(head, token % 32, dimension)] =
                floatToBf16(valueRow[dimension]);
          }
        if (layout.format == kv::Format::Nvfp4)
          for (const uint32_t tensor : {SPLASH_KV_KEYS, SPLASH_KV_VALUES})
            test::nvfp4::storeRow(tensor == SPLASH_KV_KEYS ? keyRow : valueRow,
                                  data.pool.row<uint8_t>(kLayer, tensor, id, head, token % 32),
                                  data.pool.row<uint8_t>(kLayer, tensor + 1, id, head, token % 32));
      }
    }
    for (uint32_t row = 0; row < data.rows[lane]; ++row) {
      for (uint32_t head = 0; head < layout.kvHeads; ++head) {
        std::array<float, 256> keyRow{}, valueRow{};
        for (uint32_t dimension = 0; dimension < 256; ++dimension) {
          keyRow[dimension] = bf16ToFloat(
              floatToBf16(float(int((row * 37 + head * 101 + dimension * 17 + seed * 7) % 255) - 127) * 0.006f));
          valueRow[dimension] = bf16ToFloat(
              floatToBf16(float(int((row * 53 + head * 79 + dimension * 29 + seed * 19) % 255) - 127) * 0.007f));
        }
        if (values == Values::Nvfp4RoundTrip) {
          roundTripNvfp4(keyRow);
          roundTripNvfp4(valueRow);
        }
        for (uint32_t dimension = 0; dimension < 256; ++dimension) {
          static_cast<uint16_t *>(data.keys.contents())[data.keyIndex(lane, head, row, dimension)] =
              floatToBf16(keyRow[dimension]);
          static_cast<uint16_t *>(data.values.contents())[data.valueIndex(lane, head, row, dimension)] =
              floatToBf16(valueRow[dimension]);
        }
      }
      for (uint32_t head = 0; head < queryHeads; ++head)
        for (uint32_t dimension = 0; dimension < 256; ++dimension)
          static_cast<uint16_t *>(data.queries.contents())[data.queryIndex(lane, head, row, dimension)] =
              floatToBf16(float(int((row * 43 + head * 67 + dimension * 11 + head * dimension * 7 + seed * 29) % 1019) -
                                509) /
                          1018.0f);
    }
  }
  data.packed = allocate(backend, uint64_t{data.rowBegin(data.lanes)} * data.packedWidth() * 2);
  auto *packed = static_cast<uint16_t *>(data.packed.contents());
  for (uint32_t row = 0; row < data.rowBegin(data.lanes); ++row)
    for (uint32_t head = 0; head < queryHeads; ++head)
      std::fill_n(packed + row * data.packedWidth() + (uint64_t{head} * 2 + 1) * 256, 256, uint16_t{0x7f80});
  return data;
}

// A decode step's histories differ by more than a split's pages, and still index within one extent.
std::vector<Lane> lanesOf(uint32_t count, uint32_t rows, uint32_t history) {
  std::vector<Lane> lanes;
  for (uint32_t lane = 0; lane < count; ++lane)
    lanes.push_back({rows, history + (rows == kLaneRows ? lane % 8 * 649 + lane / 8 * kv::kPageTokens : 0), lane});
  return lanes;
}

// Whole pages for every row, one block a row, blocks of one row, pages of none, and each row's own block.
void setQsaMasks(Case &data) {
  constexpr uint32_t kTopBlocks = 40, kBlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS,
                     kPageBlocks = kv::kPageTokens / kBlockTokens;
  uint32_t visible = 0;
  for (uint32_t lane = 0; lane < data.lanes; ++lane)
    visible = std::max(visible, data.stores[lane].committed_tokens + data.rows[lane]);
  data.maskWords = visible / kBlockTokens / 32 + 2;
  data.mask.assign(uint64_t{data.rowBegin(data.lanes)} * data.maskWords, 0u);
  for (uint32_t lane = 0; lane < data.lanes; ++lane)
    for (uint32_t row = 0; row < data.rows[lane]; ++row) {
      uint32_t *bits = data.mask.data() + (uint64_t{data.rowBegin(lane)} + row) * data.maskWords;
      const uint32_t complete = (data.stores[lane].committed_tokens + row + 1) / kBlockTokens;
      for (uint32_t block = 0; block <= complete; ++block) {
        const uint32_t page = block / kPageBlocks, slot = block % kPageBlocks;
        const bool take = complete <= kTopBlocks || block == complete || page % 5 == 0 ||
                          (page % 5 == 2 && slot == row % 8) || (page % 11 == 1 + row % 8 && slot % 2 == 0) ||
                          (page % 13 == 2 + row % 8 && slot == (page + row) % 8);
        if (take) bits[block / 32] |= 1u << (block % 32);
      }
    }
}

// The scalar softmax over the stored pages, for sampled rows and heads unless `every`.
void checkReference(const Case &data, const std::vector<uint16_t> &actual, bool every = false) {
  if (!data.judged) return;
  double dot = 0, actualSquared = 0, expectedSquared = 0;
  float maximumError = 0;
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    const uint32_t rows = data.rows[lane];
    std::vector<uint32_t> selectedRows{0, std::min(7U, rows - 1), rows / 2, rows - 1}, heads{0, data.queryHeads - 1};
    if (every) {
      selectedRows.resize(rows);
      std::iota(selectedRows.begin(), selectedRows.end(), 0U);
      heads.resize(data.queryHeads);
      std::iota(heads.begin(), heads.end(), 0U);
    }
    std::sort(selectedRows.begin(), selectedRows.end());
    selectedRows.erase(std::unique(selectedRows.begin(), selectedRows.end()), selectedRows.end());
    for (uint32_t row : selectedRows) {
      for (uint32_t head : heads) {
        const uint32_t kvHead = head / (data.queryHeads / data.layout.kvHeads);
        const uint32_t tokens = data.stores[lane].committed_tokens + row + 1;
        std::vector<float> scores(tokens);
        float maximum = -std::numeric_limits<float>::infinity();
        for (uint32_t token = 0; token < tokens; ++token) {
          float score = 0;
          for (uint32_t dimension = 0; dimension < 256; ++dimension)
            score += bf16ToFloat(static_cast<const uint16_t *>(
                         data.queries.contents())[data.queryIndex(lane, head, row, dimension)]) *
                     data.key(lane, kvHead, token, dimension);
          scores[token] =
              data.attends(lane, row, token) ? score * 0.0625f : -std::numeric_limits<float>::infinity();
          maximum = std::max(maximum, scores[token]);
        }
        float denominator = 0;
        for (float &score : scores) {
          score = std::exp(score - maximum);
          denominator += score;
        }
        std::vector<double> combined(256);
        for (uint32_t dimension = 0; dimension < 256; ++dimension) {
          float expected = 0;
          for (uint32_t token = 0; token < tokens; ++token)
            expected += scores[token] * data.value(lane, kvHead, token, dimension);
          combined[dimension] = expected / denominator;
        }
        if (kv::rotated(data.layout.format)) combined = test::unrotate(combined);
        for (uint32_t dimension = 0; dimension < 256; ++dimension) {
          const float expected = float(combined[dimension]);
          const float value = bf16ToFloat(actual[data.outputIndex(lane, head, row, dimension)]);
          require(std::isfinite(value), "attention output is nonfinite");
          maximumError = std::max(maximumError, std::abs(value - expected));
          dot += value * expected;
          actualSquared += value * value;
          expectedSquared += expected * expected;
        }
      }
    }
  }
  const double cosine = dot / std::sqrt(actualSquared * expectedSquared);
  if (!(maximumError < 0.02f && cosine > 0.9995))
    throw std::runtime_error("attention candidate failed scalar KV oracle: history=" +
                             std::to_string(data.stores[0].committed_tokens) + " rows=" +
                             std::to_string(data.rows[0]) + " maximum_absolute_error=" + std::to_string(maximumError) +
                             " cosine=" + std::to_string(cosine));
}

void checkEquivalent(const Case &data, const std::vector<uint16_t> &baseline,
                     const std::vector<uint16_t> &candidate) {
  float maximumError = 0;
  double dot = 0, baselineSquared = 0, candidateSquared = 0;
  for (uint32_t lane = 0; lane < data.lanes; ++lane)
    for (uint32_t head = 0; head < data.queryHeads; ++head)
      for (uint32_t row = 0; row < data.rows[lane]; ++row)
        for (uint32_t dimension = 0; dimension < 256; ++dimension) {
          const uint64_t index = data.outputIndex(lane, head, row, dimension);
          const float left = bf16ToFloat(baseline[index]);
          const float right = bf16ToFloat(candidate[index]);
          require(std::isfinite(right), "attention candidate is nonfinite");
          maximumError = std::max(maximumError, std::abs(left - right));
          dot += left * right;
          baselineSquared += left * left;
          candidateSquared += right * right;
        }
  const double cosine = dot / std::sqrt(baselineSquared * candidateSquared);
  if (!(maximumError < 0.02f && cosine > 0.9995))
    throw std::runtime_error("attention candidate differs from baseline: history=" +
                             std::to_string(data.stores[0].committed_tokens) + " rows=" +
                             std::to_string(data.rows[0]) + " maximum_absolute_error=" + std::to_string(maximumError) +
                             " cosine=" + std::to_string(cosine));
}

// From the source bits, not from GPU stores: every byte but the stored rows' stays.
std::vector<std::vector<std::byte>> expectedBf16Store(const Case &data) {
  std::vector<std::vector<std::byte>> result;
  for (uint32_t extent = 0; extent < data.pool.extentCount(); ++extent) {
    const auto bytes = data.pool.bytes(extent);
    result.emplace_back(bytes.begin(), bytes.end());
  }
  for (unsigned tensor = 0; tensor < 2; ++tensor) {
    const auto *source = static_cast<const uint16_t *>((tensor ? data.values : data.keys).contents());
    for (uint32_t lane = 0; lane < data.lanes; ++lane) {
      for (uint32_t row = 0; row < data.rows[lane]; ++row) {
        const uint32_t token = data.stores[lane].committed_tokens + row;
        const uint32_t id = data.page(lane, token);
        const auto *page = data.pool.slab<uint16_t>(kLayer, tensor ? SPLASH_KV_VALUES : SPLASH_KV_KEYS, id);
        const uint32_t extent = id / data.pool.extentPages();
        for (uint32_t head = 0; head < data.layout.kvHeads; ++head)
          for (uint32_t d = 0; d < 256; ++d) {
            const uint64_t element = tensor ? data.pool.valueElement(head, token % 32, d)
                                            : data.pool.keyElement(head, token % 32, d);
            const auto offset =
                reinterpret_cast<const std::byte *>(page + element) - data.pool.bytes(extent).data();
            const uint64_t input = tensor ? data.valueIndex(lane, head, row, d) : data.keyIndex(lane, head, row, d);
            std::memcpy(result[extent].data() + offset, source + input, sizeof(uint16_t));
          }
      }
    }
  }
  return result;
}

void checkBf16Store(const Case &data, const std::vector<std::vector<std::byte>> &expected) {
  for (uint32_t extent = 0; extent < data.pool.extentCount(); ++extent) {
    const auto bytes = data.pool.bytes(extent);
    require(std::equal(bytes.begin(), bytes.end(), expected[extent].begin()),
            "BF16 store changed source bits, history, another layer or an unused page slot");
  }
}

void addStore(metal::CommandGraph &graph, const Case &data) {
  test::addStagedStore(graph, data.layer, data.keys, data.values, ops::laneTable({data.tables}), data.sequences(),
                       data.attentionRows(), data.layout);
}

void checkBf16StoreEdges(metal::MetalBackend &backend) {
  for (const Geometry geometry : kGeometries) {
    const std::array lanes{Lane{33, 31, 0}, Lane{8, 100, 1}};
    auto data = makeCase(backend, geometry.queryHeads, geometry.layout(kv::Format::BFloat16), lanes);
    constexpr std::array<uint16_t, 12> bits{0, 0x8000, 1, 0x8001, 0x007f, 0x0080,
                                            0x4960, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc3};
    for (auto buffer : {data.keys, data.values}) {
      auto *source = static_cast<uint16_t *>(buffer.contents());
      for (uint64_t i = 0; i < buffer.sizeBytes() / 2; ++i) source[i] = bits[i % bits.size()];
    }
    const auto expected = expectedBf16Store(data);
    metal::CommandGraph graph;
    addStore(graph, data);
    (void)backend.submitCommandAsync(graph.dispatches()).wait();
    checkBf16Store(data, expected);
  }
}

using AttendedKv = std::pair<metal::MetalBuffer, SplashKvLayer>;

// `locate` gives the lists' entries locations; `stage` has lane 0 attend through the staged table and layer.
struct Run final {
  uint32_t slots = 4 * ops::kAttentionSequenceSplits;
  ops::Int8Activations int8 = kInt8;
  // Only a prompt chunk's: a decode step runs on kApple10On32Cores.
  ops::StepKind step = ops::StepKind::Prefill;
  uint32_t cores = 16;
  // Each sequence in one split, whatever shares its command.
  bool whole = false;
  // A dense decode step's lanes in a chunk's parts, whatever they read, with INT8 queries in every split or in none.
  bool laneParts = false;
  // 0 for one pass; not set, the GPU's own. Set, the queries are INT8 in every split or in none.
  std::optional<uint32_t> passPages{};
  bool lastTiles = false;
  bool testBounds = false;
  ops::LinearInput input = ops::LinearInput::Plain;
  ops::LinearScratch scratch{};
  std::function<void(ops::AttentionBlocks &)> locate{};
  std::function<AttendedKv(metal::CommandGraph &)> stage{};
};

// A dense chunk runs on the GPU's own row, on Apple9 in tiles without INT8 queries.
ops::AttentionCalibration rowOf(const metal::MetalBackend &backend, const Case &data, const Run &how) {
  if (how.step == ops::StepKind::Decode) {
    ops::AttentionCalibration lanes = test::onGpu(kApple10On32Cores, backend.capabilities().gpuClass());
    if (how.laneParts) lanes.lanePartPages = 0, lanes.int8QueriesFromPages = 1;
    return lanes;
  }
  ops::AttentionCalibration row = test::onCores(
      backend.capabilities().gpuClass() == GpuClass::Apple9 ? ops::kApple9Attention : kApple10Row, how.cores);
  if (how.whole) {
    row.cores = kManyCores;
    row.chunkPassBytes = 0;
    for (auto *part : {&row.chunkPart, &row.chunkListPart})
      if (*part) (*part)->reduceNs = 1'000'000'000;
  }
  if (how.passPages) {
    row.chunkPassBytes = *how.passPages * 2 * kv::kPageTokens * chunkLayout(data.layout).dataBytesPerTokenHead();
    if (row.int8QueriesFromPages != ops::kNever) row.int8QueriesFromPages = 1;
  }
  return row;
}

std::vector<uint16_t> run(metal::MetalBackend &backend, Case &data, const Run &how = {}) {
  const ops::AttentionPlan whole = planOf(data.sequences(), how.step, data.queryHeads, data.layout, how.int8, how.slots,
                                          rowOf(backend, data, how), data.selectedBlocks(how.step));
  const ops::AttentionPlan plan = how.lastTiles ? ops::PagedAttention::lastTiles(whole) : whole;
  require(!how.laneParts || plan.splitPipeline().find("_lanes") != std::string::npos, "lanes do not run in parts");
  data.judged = test::judges(!data.selectedBlocks(how.step) || data.layout.format != kv::Format::Int8 ||
                             data.queryHeads != 8 * data.layout.kvHeads);
  constexpr uint64_t guardBytes = 256;
  const uint64_t written = how.lastTiles ? data.lanes : data.rowBegin(data.lanes);
  // A sparse chunk of one split leaves no partials but binds their buffers.
  const ops::AttentionWorkspace workspace = plan.workspace();
  const std::array sizes{std::max<uint64_t>(workspace.partialsBytes, 4), std::max<uint64_t>(workspace.statisticsBytes, 4),
                         written * data.queryHeads * 256 * 2};
  std::array<metal::MetalBuffer, 3> backing, views;
  for (size_t i = 0; i < sizes.size(); ++i) {
    backing[i] = allocate(backend, sizes[i] + 2 * guardBytes);
    std::memset(backing[i].contents(), 0xa5, sizes[i] + 2 * guardBytes);
    views[i] = backend.view(backing[i], guardBytes, sizes[i]);
    std::memset(views[i].contents(), 0, sizes[i]);
  }
  const auto partials = views[0], statistics = views[1], output = views[2];
  const ops::AttentionOutputRows outputRows{data.packed, output,
                                            how.lastTiles ? ops::AttentionOutput::Last : ops::AttentionOutput::Every,
                                            how.scratch, how.input};
  ops::AttentionRows command = data.attentionRows();
  const bool listed = plan.stepSplits().has_value();
  if (listed) command.splits = allocate(backend, sizeof(SplashAttentionSplits));
  std::vector<ops::AttentionHistory> histories(data.lanes, {data.layer});
  std::vector<metal::MetalBuffer> tables = data.tables;
  if (how.testBounds) {
    metal::CommandGraph shortGraph;
    std::vector<kv::ChunkedPrefillParams> mismatch(data.sequences().begin(), data.sequences().end());
    mismatch[0].chunk_tokens = mismatch[0].chunk_tokens == 1 ? 2 : mismatch[0].chunk_tokens - 1;
    rejects([&] {
      (void)ops::PagedAttention::addAttention(shortGraph, plan, data.queries, partials, statistics, mismatch,
                                              ops::laneTable({tables}), histories, command, outputRows);
    },
            "attention sequences do not match the plan", "sequences of other rows than their plan's were accepted");
    require(shortGraph.empty(), "a mismatched plan partially encoded a graph");
  }
  metal::CommandGraph graph;
  ops::AttentionBlocks blocks;
  if (data.maskWords) {
    uint32_t visible = 0;
    for (uint32_t lane = 0; lane < data.lanes; ++lane)
      visible = std::max(visible, data.stores[lane].committed_tokens + data.rows[lane]);
    const uint32_t stride = visible / SPLASH_ATTENTION_BLOCK_TOKENS + 1;
    const metal::MetalBuffer masks = allocate(backend, data.mask.size() * sizeof(uint32_t));
    std::memcpy(masks.contents(), data.mask.data(), masks.sizeBytes());
    const uint32_t lists = data.firstList(data.lanes, plan);
    blocks = {allocate(backend, uint64_t{lists} * stride * sizeof(uint32_t)),
              allocate(backend, lists * sizeof(uint32_t)), stride, 0};
    for (const uint32_t listRows : {kv::kAttentionPairRows, kv::kAttentionListRows}) {
      std::vector<ops::BlockListRows> sequences;
      for (uint32_t lane = 0; lane < data.lanes; ++lane)
        if (plan.sequences()[lane].listRows == listRows)
          sequences.push_back(
              {lane, data.stores[lane].chunk_tokens, data.stores[lane].committed_tokens, data.firstList(lane, plan)});
      blocks.listRows = listRows;
      if (!sequences.empty())
        ops::PagedAttention::addBlockLists(graph, masks, data.maskWords, sequences, command, blocks);
    }
  }
  if (how.locate) {
    (void)backend.submitCommandAsync(graph.dispatches()).wait();
    graph = {};
    how.locate(blocks);
  }
  const size_t first = graph.dispatches().size();
  addStore(graph, data);
  if (how.stage) std::tie(tables[0], histories[0].kv) = how.stage(graph);
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    histories[lane].blocks = blocks;
    histories[lane].blocks.listRows = plan.sequences()[lane].listRows;
    if (blocks.stride) histories[lane].blocks.list += data.firstList(lane, plan);
  }
  if (listed) ops::PagedAttention::addStepSplits(graph, plan, command);
  const size_t attention = graph.dispatches().size();
  const ops::LaneTable pageTables = ops::laneTable({tables});
  const ops::PreparedInput prepared = ops::PagedAttention::addAttention(
      graph, plan, data.queries, partials, statistics, data.sequences(), pageTables, histories, command, outputRows);
  require(prepared.layout == how.input, "the attention left its rows in another layout than the output's");
  require(how.stage || attention == first + (listed ? 2 : 1),
          "the case's store, and the splits the device lists, should encode a dispatch each before the attention");
  // A dispatch runs once for each run of its sequences in one layer placement, on the planned partial slots.
  const auto &dispatches = graph.dispatches();
  size_t encoded = attention;
  const bool staged = plan.chunk && expands(data.layout);
  const auto checkChunk = [&](uint32_t first, uint32_t past) {
    ops::AttentionPlan::Dispatch run{.first = first};
    for (uint32_t s = first; s < past; ++s) run.add(plan.chunkShare(plan.sequences()[s]));
    const auto params = [&](const metal::ComputeDispatch &dispatch) {
      SplashAttentionChunkParams read;
      require(dispatch.bytes.size() == 1 && dispatch.bytes[0].sizeBytes == sizeof(read) &&
                  dispatch.threadsPerThreadgroup.x == data.layout.headDimension,
              "a chunk's dispatch holds other parameters or threads than its kernels take");
      std::memcpy(&read, dispatch.bytes[0].data, sizeof(read));
      const kv::AttentionParams &attention = read.attention;
      require(attention.sequences == run.sequences && attention.first_sequence == first && attention.rows == command.rows &&
                  !attention.trees && attention.last_rows == (how.lastTiles ? 1U : 0U) &&
                  (staged ? !attention.kv.offset && attention.kv.extent_pages == 2 * plan.passPages()
                          : attention.kv.offset == histories[first].kv.offset &&
                                attention.kv.extent_pages == histories[first].kv.extent_pages) &&
                  read.pass_pages == plan.passPages(),
              "a chunk's parameters do not hold its sequences");
      uint32_t place = 0, slot = 0;
      for (uint32_t d = 0; d < run.sequences; ++d) {
        const uint32_t lane = first + d;
        const SplashAttentionSequence &sequence = attention.sequence[d];
        const ops::AttentionPlan::Dispatch share = plan.chunkShare(plan.sequences()[lane]);
        require(sequence.committed_tokens == data.stores[lane].committed_tokens &&
                    sequence.row_bound == data.stores[lane].chunk_tokens && !sequence.layout_row &&
                    sequence.stage_row == data.stageRow(lane) &&
                    sequence.chunk_stride == data.stores[lane].chunk_stride &&
                    sequence.page_table_entries == data.stores[lane].page_table_entries &&
                    sequence.split_count == share.splits && sequence.first_tile == place &&
                    sequence.first_slot == slot * (kv::kAttentionListRows / plan.sequences()[lane].listRows) &&
                    read.passes[d] == plan.sequences()[lane].passes &&
                    sequence.block_stride == blocks.stride &&
                    sequence.block_list == (blocks.stride ? data.firstList(lane, plan) : 0),
                "a chunk's recorded sequences are not its plan's");
        for (uint32_t p = place; p < place + share.tiles; ++p)
          require(read.place_sequence[p >> read.entry_shift] == d, "a chunk's places do not name their sequence");
        const uint32_t step = 1U << plan.chunkPlaces(run).entryShift;
        place = (place + share.tiles + step - 1) / step * step;
        slot += share.slots;
      }
      return read;
    };
    const metal::DispatchSize groups = plan.splitGroups(run);
    uint32_t passes = 1;
    for (uint32_t s = first; s < past; ++s) passes = std::max(passes, plan.sequences()[s].passes);
    for (uint32_t pass = 0; pass < passes; ++pass) {
      if (staged) {
        const uint32_t pages = kv::pagesOf(data.stores[first].committed_tokens + data.stores[first].chunk_tokens),
                       from = pass * plan.passPages(), end = pass + 1 < passes ? from + plan.passPages() : pages;
        require(encoded < dispatches.size() && dispatches[encoded].pipelineName == "attention_rotated_expand" &&
                    dispatches[encoded].threadgroups.x == data.layout.kvHeads &&
                    dispatches[encoded].threadgroups.y == end - from && end - from <= 2 * plan.passPages(),
                "a pass of a chunk's parts does not first expand its pages");
        ++encoded;
      }
      require(encoded < dispatches.size(), "a chunk runs fewer passes than its longest history takes");
      const metal::ComputeDispatch &split = dispatches[encoded++];
      require(split.pipelineName == plan.splitPipeline(run) && split.threadgroups.x == groups.x &&
                  split.threadgroups.y == groups.y && split.threadgroups.z == groups.z &&
                  (split.addresses.buffers == pageTables) == !staged && split.addresses.buffers->size() == data.lanes &&
                  params(split).pass == pass && params(split).turns == (kv::rotated(data.layout.format) ? 1U : 0U),
              "a chunk's split departed from its plan");
    }
    for (uint32_t d = 0; d < run.sequences; ++d) {
      const ops::AttentionPlan::Sequence &sequence = plan.sequences()[first + d];
      if (sequence.splits == 1 && !kv::rotated(data.layout.format)) continue;
      require(encoded < dispatches.size(), "a chunk's sequence of several splits or turned rows has no reduce");
      const metal::DispatchSize reduced = plan.chunkReduceGroups(sequence);
      const metal::ComputeDispatch &reduce = dispatches[encoded++];
      require(reduce.pipelineName == plan.reducePipeline(run) && reduce.threadgroups.x == reduced.x &&
                  reduce.threadgroups.y == reduced.y &&
                  reduce.threadgroups.z == reduced.z && !reduce.addresses.buffers && params(reduce).sequence == d &&
                  !params(reduce).pass,
              "a chunk's reduce departed from its plan");
    }
  };
  for (const ops::AttentionPlan::Dispatch &planned : plan.dispatches()) {
    const uint32_t end = planned.first + planned.sequences;
    uint32_t slot = 0;
    for (uint32_t first = planned.first, past = first; first < end; first = past) {
      const SplashKvLayer layer = histories[first].kv;
      if (plan.chunk) {
        while (past < end && histories[past].kv.offset == layer.offset &&
               histories[past].kv.extent_pages == layer.extent_pages)
          ++past;
        checkChunk(first, past);
        continue;
      }
      ops::AttentionPlan::Dispatch run = listed ? planned : ops::AttentionPlan::Dispatch{.first = first};
      if (listed) past = end;
      for (; past < end && histories[past].kv.offset == layer.offset &&
             histories[past].kv.extent_pages == layer.extent_pages;
           ++past) {
        const ops::AttentionPlan::Sequence &sequence = plan.sequences()[past];
        const uint32_t tiles = kv::attentionTiles(sequence.rows) - sequence.firstTile;
        ++run.sequences;
        run.tiles += tiles;
        run.splits = std::max(run.splits, sequence.splits);
        run.slots += tiles * sequence.splits;
      }
      const auto checkDispatch = [&](const metal::ComputeDispatch &dispatch, metal::DispatchSize groups,
                                     std::string_view pipeline) {
        require(dispatch.pipelineName == pipeline && dispatch.threadgroups.x == groups.x &&
                    dispatch.threadgroups.y == groups.y && dispatch.threadgroups.z == groups.z &&
                    dispatch.bytes.size() == (plan.sparse || listed ? 1 : 2) &&
                    dispatch.bytes[0].sizeBytes == sizeof(kv::AttentionParams) &&
                    (!listed || dispatch.buffers.back().buffer.sameView(command.splits)),
                "production attention dispatch departed from its plan");
        kv::AttentionParams params;
        std::memcpy(&params, dispatch.bytes[0].data, sizeof(params));
        require(params.sequences == run.sequences && params.first_sequence == run.first &&
                    params.rows == command.rows && params.kv.extent_pages == layer.extent_pages &&
                    params.kv.offset == layer.offset,
                "a dispatch's parameters do not hold its sequences");
        uint32_t tile = 0, next = slot;
        for (uint32_t s = 0; s < run.sequences; ++s) {
          const uint32_t lane = run.first + s, skipped = plan.sequences()[lane].firstTile * 8;
          const SplashAttentionSequence &sequence = params.sequence[s];
          require(sequence.committed_tokens == data.stores[lane].committed_tokens + skipped &&
                      sequence.row_bound == data.stores[lane].chunk_tokens - skipped &&
                      sequence.layout_row == skipped &&
                      sequence.stage_row == data.stageRow(lane) + skipped &&
                      sequence.chunk_stride == data.stores[lane].chunk_stride &&
                      sequence.page_table_entries == data.stores[lane].page_table_entries &&
                      sequence.split_count == plan.sequences()[lane].splits && sequence.first_tile == tile &&
                      sequence.first_slot == next && sequence.block_stride == blocks.stride &&
                      sequence.block_list ==
                          (blocks.stride ? data.firstList(lane, plan) +
                                               plan.sequences()[lane].firstTile * SPLASH_SPARSE_PARTS
                                         : 0),
                  "recorded attention ABI does not describe the actual plan");
          const uint32_t tiles = kv::attentionTiles(sequence.row_bound);
          require(std::all_of(params.tile_sequence + tile, params.tile_sequence + tile + tiles,
                              [&](uint8_t named) { return named == s; }),
                  "a dispatch's tiles do not name their sequence");
          tile += tiles;
          next += tiles * data.layout.kvHeads * sequence.split_count;
        }
        if (plan.sparse || listed) return next;
        // Every part's first split comes first, then the second of those that take two, and so on.
        SplashAttentionSplits splits;
        require(dispatch.bytes[1].sizeBytes == sizeof(splits), "a dense dispatch binds no list of splits");
        std::memcpy(&splits, dispatch.bytes[1].data, sizeof(splits));
        const uint32_t parts = denseTileParts(data.queryHeads, data.layout);
        uint32_t places = 0;
        for (uint32_t split = 0; split < run.splits; ++split)
          for (uint32_t part = 0; part < run.tiles * parts; ++part) {
            const uint32_t s = params.tile_sequence[part / parts];
            if (split >= params.sequence[s].split_count) continue;
            const uint32_t offset = part - params.sequence[s].first_tile * parts;
            if (offset * (kv::kAttentionTileRows / parts) >= params.sequence[s].row_bound) continue;
            require(splits.sequence[places] == s && splits.index[places] == split &&
                        splits.part[places] + params.sequence[s].first_tile * parts == part,
                    "a dense dispatch does not list its tiles' splits in turn");
            ++places;
          }
        require(places == plan.splitGroups(run).y && splits.threadgroups[0] == data.layout.kvHeads &&
                    splits.threadgroups[1] == places && splits.threadgroups[2] == 1,
                "a dense dispatch lists other splits than its tiles'");
        for (uint32_t s = 0; s < run.sequences; ++s)
          require(splits.split_count[s] == params.sequence[s].split_count &&
                      splits.first_slot[s] == params.sequence[s].first_slot,
                  "a dense dispatch's list places a sequence's splits elsewhere");
        return next;
      };
      require(dispatches.size() >= encoded + 2, "production attention encoded fewer dispatches than its runs");
      const uint32_t next = checkDispatch(dispatches[encoded], plan.splitGroups(run),
                                          plan.splitPipeline(static_cast<bool>(blocks.locations)));
      checkDispatch(dispatches[encoded + 1], plan.reduceGroups(run),
                    std::string(plan.reducePipeline()) + ops::tableSuffix(how.input));
      require(dispatches[encoded].addresses.buffers == pageTables && !dispatches[encoded + 1].addresses.buffers,
              "a split does not reach the command's page tables, or a reduce reaches tables");
      require(listed ? dispatches[encoded].indirectThreadgroups.buffer.sameView(command.splits)
                     : !dispatches[encoded].indirectThreadgroups.buffer,
              "a split does not run the grid of the splits its device lists, or a host's dispatch a device's");
      slot = next;
      encoded += 2;
    }
  }
  require(dispatches.size() == encoded, "production attention encoded other dispatches than its runs'");
  const auto expected =
      data.layout.format == kv::Format::BFloat16 ? expectedBf16Store(data) : std::vector<std::vector<std::byte>>{};
  (void)backend.submitCommandAsync(graph.dispatches()).wait();
  if (data.layout.format == kv::Format::BFloat16) checkBf16Store(data, expected);
  for (size_t i = 0; i < sizes.size(); ++i) {
    const auto *bytes = static_cast<const uint8_t *>(backing[i].contents());
    for (uint64_t byte = 0; byte < guardBytes; ++byte)
      require(bytes[byte] == 0xa5 && bytes[guardBytes + sizes[i] + byte] == 0xa5,
              "attention scratch/output write canary changed");
  }
  if (!data.judged) return std::vector<uint16_t>(output.sizeBytes() / 2);
  const auto *values = static_cast<const uint16_t *>(output.contents());
  return {values, values + output.sizeBytes() / 2};
}

void checkPrefill(metal::MetalBackend &backend, uint32_t heads, kv::Layout layout, uint32_t history, uint32_t rows) {
  const std::array lane{Lane{rows, history, 0}};
  auto data = makeCase(backend, heads, layout, lane);
  const auto output = run(backend, data, {.testBounds = true});
  // A short chunk's parts may cut between any two query heads.
  checkReference(data, output, rows <= 17 && history <= 1023);
  checkEquivalent(data, output, run(backend, data));
  auto oneExtent = makeCase(backend, heads, layout, lane, true);
  require(run(backend, oneExtent) == output, "attention over extents differs from one extent of the same pages");
  if (rows == 1057) {
    // One history through unaligned chunks, each against its own causal oracle.
    const auto copy = [](metal::MetalBuffer buffer) {
      const auto *begin = static_cast<const uint16_t *>(buffer.contents());
      return std::vector<uint16_t>(begin, begin + buffer.sizeBytes() / 2);
    };
    const auto keys = copy(data.keys), values = copy(data.values), queries = copy(data.queries);
    const Case full = makeCase(backend, heads, layout, lane);
    uint32_t offset = 0;
    for (uint32_t chunk : {3U, 5U, 31U, 509U, 509U}) {
      data.rows[0] = chunk;
      data.stores[0].committed_tokens = history + offset;
      data.stores[0].chunk_tokens = chunk;
      for (uint32_t head = 0; head < layout.kvHeads; ++head)
        for (uint32_t row = 0; row < chunk; ++row)
          for (uint32_t d = 0; d < 256; ++d) {
            static_cast<uint16_t *>(data.keys.contents())[data.keyIndex(0, head, row, d)] =
                keys[full.keyIndex(0, head, offset + row, d)];
            static_cast<uint16_t *>(data.values.contents())[data.valueIndex(0, head, row, d)] =
                values[full.valueIndex(0, head, offset + row, d)];
          }
      for (uint32_t head = 0; head < heads; ++head)
        for (uint32_t row = 0; row < chunk; ++row)
          for (uint32_t d = 0; d < 256; ++d)
            static_cast<uint16_t *>(data.queries.contents())[data.queryIndex(0, head, row, d)] =
                queries[full.queryIndex(0, head, offset + row, d)];
      const auto chunkOutput = run(backend, data, {.testBounds = true});
      checkReference(data, chunkOutput);
      checkEquivalent(data, chunkOutput, run(backend, data));
      offset += chunk;
    }
    require(offset == rows, "chunk comparison dropped logical query rows");
  }
  std::cout << "paged attention chunk: format=" << kv::formatName(layout.format) << " q=" << heads
            << " history=" << history << " rows=" << rows << " PASS\n";
}

// Bit for bit the whole command's last row, or in a chunk that splits otherwise within the references' bound.
void checkLastTiles(metal::MetalBackend &backend, uint32_t heads, kv::Layout layout, std::span<const Lane> lanes,
                    bool masks = false, ops::Int8Activations int8 = kInt8) {
  auto data = makeCase(backend, heads, layout, lanes);
  if (masks) setQsaMasks(data);
  const std::vector<uint16_t> whole = run(backend, data, {.int8 = int8});
  const std::vector<uint16_t> tails = run(backend, data, {.int8 = int8, .lastTiles = true});
  const ops::AttentionPlan plan = planOf(data.sequences(), ops::StepKind::Prefill, heads, layout, int8, Run{}.slots,
                                         rowOf(backend, data, {}), data.selectedBlocks(ops::StepKind::Prefill));
  const uint64_t rowValues = uint64_t{heads} * layout.headDimension;
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    const uint64_t at = data.outputIndex(lane, 0, 0, 0, true), from = data.outputIndex(lane, 0, data.rows[lane] - 1, 0);
    const bool same = !plan.chunk || plan.sequences()[lane].splits == plan.sequences()[lane].lastSplits;
    float largest = 0.0f;
    for (uint64_t i = 0; i < rowValues; ++i)
      largest = std::max(largest, std::fabs(bf16ToFloat(tails[at + i]) - bf16ToFloat(whole[from + i])));
    require(same ? largest == 0.0f : largest < 0.02f,
            "the last row of lane " + std::to_string(lane) + " alone differs by " + std::to_string(largest) +
                " from its whole sequence's, in " + (same ? "as many" : "other") + " splits");
  }
  std::cout << "paged attention last tiles: format=" << kv::formatName(layout.format) << " q=" << heads
            << " lanes=" << data.lanes << (masks ? " (block lists)" : "") << " PASS\n";
}

// Lengths on both sides of a pass's edge; each sequence of a command takes its own passes.
void checkPasses(metal::MetalBackend &backend, uint32_t heads, kv::Layout layout, ops::Int8Activations int8) {
  constexpr uint32_t kPass = 8, kTokens = kPass * kv::kPageTokens;
  const auto inPasses = [&](const Case &data, const Run &how) {
    return planOf(data.sequences(), ops::StepKind::Prefill, heads, layout, int8, how.slots, rowOf(backend, data, how));
  };
  // One core keeps two or three threadgroups resident, and reads in passes from eight or twelve on.
  // Without a bound there is no stage either, so 4-bit pages take one of more than any of these histories.
  const bool stage = expands(layout);
  const Run passes{.int8 = int8, .cores = 1, .passPages = kPass}, one{.int8 = int8, .cores = 1, .passPages = stage ? 64 : 0};
  uint64_t values = 0, apart = 0;
  for (const uint32_t rows : {24U, 77U, 2 * kTokens + 40})
    for (const uint32_t end : {2 * kTokens - 32, 2 * kTokens - 31, 2 * kTokens - 1, 2 * kTokens, 2 * kTokens + 1,
                               5 * kTokens / 2 + 3, 3 * kTokens - 1, 3 * kTokens, 3 * kTokens + 1}) {
      // Few rows do not repay the expansion of 4-bit pages.
      if (end < rows || (stage && rows == 24)) continue;
      const std::array lane{Lane{rows, end - rows, 0}};
      auto data = makeCase(backend, heads, layout, lane);
      const ops::AttentionPlan plan = inPasses(data, passes);
      if (!plan.chunk) return;
      const uint32_t pages = (end + kv::kPageTokens - 1) / kv::kPageTokens;
      require(plan.sequences()[0].splits == 1 &&
                  plan.sequences()[0].passes == (pages < 2 * kPass ? 1 : pages / kPass) &&
                  inPasses(data, one).sequences()[0].passes == 1,
              "a chunk takes other passes than its history's");
      const std::vector<uint16_t> output = run(backend, data, passes), whole = run(backend, data, one);
      checkReference(data, output);
      values += whole.size();
      for (size_t i = 0; i < whole.size(); ++i) {
        if (output[i] == whole[i]) continue;
        ++apart;
        const float value = bf16ToFloat(whole[i]);
        require(std::fabs(bf16ToFloat(output[i]) - value) <= ulpBf16(value),
                "a chunk of " + std::to_string(rows) + " rows that ends at token " + std::to_string(end) +
                    " attends otherwise in passes");
      }
    }
  require(apart * 1000 < values, "a chunk's passes change more than the rounding of its sums");
  const std::array lanes{Lane{stage ? 60U : 40U, 100, 0}, Lane{stage ? 77U : 33U, 700, 1},
                         Lane{stage ? 48U : 1U, 1500, 2}, Lane{300, 1000, 3}, Lane{stage ? 50U : 24U, 1500, 4}};
  auto data = makeCase(backend, heads, layout, lanes);
  std::vector<uint32_t> taken;
  for (const ops::AttentionPlan::Sequence &sequence : inPasses(data, passes).sequences()) taken.push_back(sequence.passes);
  require(taken == (stage ? std::vector<uint32_t>{1, 3, 6, 5, 6} : std::vector<uint32_t>{1, 2, 1, 5, 6}),
          "a command's sequences do not take their own passes");
  const std::vector<uint16_t> together = run(backend, data, passes);
  checkReference(data, together);
  for (uint32_t lane = 0; lane < data.lanes; ++lane) {
    auto alone = makeCase(backend, heads, layout, std::span(lanes).subspan(lane, 1));
    const std::vector<uint16_t> output = run(backend, alone, passes);
    require(std::equal(output.begin(), output.end(), together.begin() + std::ptrdiff_t(data.outputIndex(lane, 0, 0, 0))),
            "a sequence beside others attends otherwise in its passes than alone");
  }
  Run tails = passes;
  tails.lastTiles = true;
  const std::vector<uint16_t> last = run(backend, data, tails);
  for (uint32_t lane = 0; lane < data.lanes; ++lane)
    for (uint32_t i = 0; i < heads * layout.headDimension; ++i)
      require(std::fabs(bf16ToFloat(last[data.outputIndex(lane, 0, 0, 0, true) + i]) -
                        bf16ToFloat(together[data.outputIndex(lane, 0, data.rows[lane] - 1, 0) + i])) < 0.02f,
              "a sequence's last row alone departs from its row in passes");
  std::cout << "chunk passes: format=" << kv::formatName(layout.format) << " q=" << heads
            << (int8 == kInt8 ? " int8 queries, " : ", ") << apart << " of " << values
            << " values round otherwise than in one pass PASS\n";
}

// Every third page is absent from the pool and comes from the host; a second sequence reads the pool beside it.
void checkStagedPrefill(metal::MetalBackend &backend, uint32_t heads, kv::Layout layout, uint32_t history,
                        uint32_t rows, bool masks) {
  const std::array lanes{Lane{rows, history, 0}, Lane{13, history / 2 + 5, 1}};
  auto data = makeCase(backend, heads, layout, lanes);
  if (masks) setQsaMasks(data);
  const std::vector<uint16_t> baseline = run(backend, data);
  const uint32_t pages = data.stores[0].page_table_entries, chunkFirst = history / kv::kPageTokens;
  kv::Layout stagingLayout = layout;
  stagingLayout.attentionLayers = 1;
  const uint32_t extentPages = data.pool.extentPages();
  const HostKvExtents staging(backend, stagingLayout, extentPages, pages / extentPages + 2);
  for (uint32_t extent = 0; extent < staging.extentCount(); ++extent)
    std::ranges::fill(staging.bytes(extent), std::byte{0xa5});
  std::vector<uint32_t> stagedPages(pages);
  for (uint32_t page = 0; page < pages; ++page) stagedPages[page] = staging.pageCount() - 1 - page;
  const metal::MetalBuffer stagedTable = allocate(backend, pages * sizeof(SplashKvPage)),
                           poolTable = allocate(backend, pages * sizeof(SplashKvPage));
  staging.writeTable(stagedPages, stagedTable);
  std::memcpy(poolTable.contents(), data.tables[0].contents(), poolTable.sizeBytes());
  data.pool.reachThrough(poolTable);
  for (uint32_t page = 0; page < chunkFirst; page += 3) {
    static_cast<SplashKvPage *>(poolTable.contents())[page] = SPLASH_KV_PAGE_ABSENT;
    const auto from = data.pool.layerSpans(data.pages[0][page], kLayer);
    const auto to = staging.layerSpans(stagedPages[page], 0);
    for (size_t tensor = 0; tensor < from.size(); ++tensor) std::ranges::copy(from[tensor], to[tensor].begin());
  }
  const std::vector<uint16_t> output = run(backend, data, {.stage = [&](metal::CommandGraph &graph) {
                                                             const SplashKvLayer layer = staging.layer(0);
                                                             if (chunkFirst)
                                                               ops::PagedAttention::addStageLayer(
                                                                   graph, data.layer, poolTable, layer, stagedTable, 0,
                                                                   chunkFirst, layout);
                                                             ops::PagedAttention::addStageLayer(
                                                                 graph, data.layer, poolTable, layer, stagedTable,
                                                                 chunkFirst, pages - chunkFirst, layout);
                                                             return AttendedKv{stagedTable, layer};
                                                           }});
  require(output == baseline, "attention through staged history differs from the pool's");
  for (uint32_t page = 0; page < staging.pageCount(); ++page) {
    const uint32_t listed = staging.pageCount() - 1 - page;
    const auto staged = staging.layerSpans(page, 0);
    for (size_t tensor = 0; tensor < staged.size(); ++tensor) {
      const auto unstaged = [](std::byte byte) { return byte == std::byte{0xa5}; };
      const bool kept =
          listed < pages ? std::ranges::equal(staged[tensor], data.pool.layerSpans(data.pages[0][listed], kLayer)[tensor])
                         : std::ranges::all_of(staged[tensor], unstaged);
      require(kept, "staging differs from its pool pages or changed a page it does not stage");
    }
  }
  std::cout << "staged prefill: format=" << kv::formatName(layout.format) << " q=" << heads << " history=" << history
            << " rows=" << rows << (masks ? " lists" : "") << " PASS\n";
}

// Every third entry and the step's own blocks stay with the page table.
void checkLocations(metal::MetalBackend &backend, uint32_t heads, kv::Layout layout) {
  constexpr uint32_t kBlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS, kPageBlocks = kv::kPageTokens / kBlockTokens;
  auto data = makeCase(backend, heads, layout, lanesOf(3, kLaneRows, 1023));
  setQsaMasks(data);
  const std::vector<uint16_t> baseline = run(backend, data, {.step = ops::StepKind::Decode});
  std::optional<HostKvExtents> cache;
  metal::MetalBuffer locations, cacheTable;
  std::vector<uint32_t> slots;
  uint32_t placed = 0, paged = 0;
  const std::vector<uint16_t> output = run(backend, data, {.step = ops::StepKind::Decode,
                                                           .locate = [&](ops::AttentionBlocks &blocks) {
    const auto *lists_ = static_cast<const uint32_t *>(blocks.lists.contents());
    const auto *counts = static_cast<const uint32_t *>(blocks.counts.contents());
    // The located split reaches the cache's pages through the pool's layer placement.
    kv::Layout cacheLayout = layout;
    cacheLayout.attentionLayers = kLayer + 1;
    const uint32_t extentPages = data.pool.extentPages();
    const uint32_t lists = data.lanes * SPLASH_SPARSE_PARTS;
    const uint32_t pages = (std::accumulate(counts, counts + lists, 0U) + kPageBlocks - 1) / kPageBlocks;
    cache.emplace(backend, cacheLayout, extentPages, std::max(2U, (pages + extentPages - 1) / extentPages));
    std::vector<uint32_t> cachePages(cache->pageCount());
    std::iota(cachePages.begin(), cachePages.end(), 0U);
    cacheTable = allocate(backend, cachePages.size() * sizeof(SplashKvPage));
    cache->writeTable(cachePages, cacheTable);
    slots.resize(cachePages.size() * kPageBlocks);
    std::iota(slots.begin(), slots.end(), 0U);
    std::shuffle(slots.begin(), slots.end(), std::mt19937(7));
    locations = allocate(backend, uint64_t{lists} * blocks.stride * sizeof(uint32_t));
    std::memset(locations.contents(), 0xfe, locations.sizeBytes());
    auto *located = static_cast<uint32_t *>(locations.contents());
    // A block both lists of a lane name moves once; one left to the page table stays there for both.
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> moved;
    for (uint32_t list = 0; list < lists; ++list)
      for (uint32_t entry = 0, lane = list / SPLASH_SPARSE_PARTS; entry < counts[list]; ++entry) {
        const uint32_t block = lists_[uint64_t{list} * blocks.stride + entry] >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
        uint32_t &location = located[uint64_t{list} * blocks.stride + entry];
        const auto [place, first] = moved.try_emplace({lane, block}, SPLASH_ATTENTION_PAGED);
        if (first && entry % 3 != 0 && (block + 1) * kBlockTokens <= data.stores[lane].committed_tokens) {
          place->second = slots[placed++];
          moveBlock(cacheLayout, kLayer, data.pool, data.page(lane, block * kBlockTokens), block % kPageBlocks,
                    *cache, place->second / kPageBlocks, place->second % kPageBlocks);
        }
        location = place->second;
        paged += location == SPLASH_ATTENTION_PAGED;
      }
    blocks.locations = locations;
    blocks.locationPages = cacheTable;
  }});
  const auto extent = [&](uint32_t index) { return slots[index] / kPageBlocks / cache->extentPages(); };
  bool extents = false;
  for (uint32_t index = 1; index < placed; ++index) extents |= extent(index) != extent(0);
  require(paged && extents, "the location test left no block to the page table or placed blocks in one extent");
  require(output == baseline, "attention through block locations differs from the lists alone");
  std::cout << "paged sparse lanes through locations: format=" << kv::formatName(layout.format)
            << " located=" << placed << " paged=" << paged << " PASS\n";
}

// Rows that select none of their list's first blocks take their reference from the first tokens they do see.
void checkLateRows(metal::MetalBackend &backend, uint32_t heads, kv::Layout layout, ops::Int8Activations int8) {
  constexpr uint32_t kRows = 9, kHistory = 1023, kBlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS, kGap = 40;
  const bool pairs = layout.format == kv::Format::Int8 && heads == 8 * layout.kvHeads;
  const uint32_t listRows = pairs ? kv::kAttentionPairRows : kv::kAttentionListRows;
  // More blocks than a step of the list reads, and no whole number of steps.
  const uint32_t apart = pairs ? 160 : 40;
  const std::array lane{Lane{kRows, kHistory, 0}};
  auto data = makeCase(backend, heads, layout, lane);
  data.maskWords = (kHistory + kRows) / kBlockTokens / 32 + 2;
  data.mask.assign(uint64_t{kRows} * data.maskWords, 0u);
  for (uint32_t row = 0; row < kRows; ++row) {
    const auto take = [&](uint32_t block) {
      data.mask[uint64_t{row} * data.maskWords + block / 32] |= 1u << (block % 32);
    };
    // A list's first row selects every block, so its entry e is block e. A pair's list begins with the blocks that both
    // rows select, so there the first row stops before the second's.
    const uint32_t first = row % listRows * apart;
    const uint32_t last = pairs && !first ? apart - 1 : (kHistory + row + 1) / kBlockTokens;
    for (uint32_t block = first ? first + kGap : 0; block <= last; ++block) take(block);
    if (!first) continue;
    take(first);
    for (uint32_t token = first * kBlockTokens; token < (first + 1) * kBlockTokens; ++token) {
      const uint32_t id = data.page(0, token), place = token % kv::kPageTokens;
      for (uint32_t head = 0; head < layout.kvHeads; ++head) {
        if (layout.format == kv::Format::Int8)
          data.pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, id)[splash_kv_scale_element(head, place)] = 0.0f;
        else if (layout.format == kv::Format::Nvfp4)
          test::nvfp4::storeRow(std::array<float, 256>{}, data.pool.row<uint8_t>(kLayer, SPLASH_KV_VALUES, id, head, place),
                                data.pool.row<uint8_t>(kLayer, SPLASH_KV_VALUE_SCALES, id, head, place));
        else
          for (uint32_t dimension = 0; dimension < 256; ++dimension)
            data.pool.slab<uint16_t>(kLayer, SPLASH_KV_VALUES, id)[data.pool.valueElement(head, place, dimension)] = 0;
      }
    }
  }
  for (const bool whole : {true, false}) checkReference(data, run(backend, data, {.int8 = int8, .whole = whole}), true);
}

void checkLanes(metal::MetalBackend &backend, uint32_t heads, kv::Layout layout, uint32_t history, uint32_t lanes) {
  auto data = makeCase(backend, heads, layout, lanesOf(lanes, kLaneRows, history));
  auto oneExtent = makeCase(backend, heads, layout, lanesOf(lanes, kLaneRows, history), true);
  for (const ops::StepKind step : {ops::StepKind::Decode, ops::StepKind::Prefill}) {
    const auto output = run(backend, data, {.step = step, .testBounds = true});
    checkReference(data, output);
    require(run(backend, oneExtent, {.step = step}) == output,
            "lanes' attention over extents differs from one extent of the same pages");
  }
  std::cout << "paged attention lanes: format=" << kv::formatName(layout.format) << " q=" << heads
            << " history=" << history << " lanes=" << lanes << " PASS\n";
}

// Bit for bit as alone where none is split, else within the reference's bound.
void checkMixed(metal::MetalBackend &backend, uint32_t heads, kv::Layout layout) {
  const bool masks = selectsBlocks(layout);
  for (const std::vector<Lane> &command :
       {std::vector<Lane>{{13, 4093, 0}, {1, 0, 1}, {40, 1023, 2}, {5, 33, 3}},
        std::vector<Lane>{{8, 16'384, 4}, {40, 6145, 5}, {1, 255, 6}}}) {
    auto data = makeCase(backend, heads, layout, command);
    if (masks) setQsaMasks(data);
    checkReference(data, run(backend, data, {.int8 = kBf16}));
    const std::vector<uint16_t> together = run(backend, data, {.int8 = kBf16, .whole = true});
    require(run(backend, data, {.slots = ops::kAttentionSequenceSplits, .int8 = kBf16, .whole = true}) == together,
            "sequences dispatched apart differ from one dispatch");
    checkReference(data, together);
    for (uint32_t lane = 0; lane < data.lanes; ++lane) {
      const std::array one{command[lane]};
      auto alone = makeCase(backend, heads, layout, one);
      if (masks) setQsaMasks(alone);
      const std::vector<uint16_t> output = run(backend, alone, {.int8 = kBf16, .whole = true});
      for (uint32_t head = 0; head < heads; ++head)
        for (uint32_t row = 0; row < data.rows[lane]; ++row) {
          const uint64_t at = data.outputIndex(lane, head, row, 0), from = alone.outputIndex(0, head, row, 0);
          require(std::equal(output.begin() + std::ptrdiff_t(from), output.begin() + std::ptrdiff_t(from + 256),
                             together.begin() + std::ptrdiff_t(at)),
                  "a sequence beside others attends otherwise than alone");
        }
    }
  }
  std::cout << "mixed sequences: format=" << kv::formatName(layout.format) << " q=" << heads
            << " each as alone, in one dispatch and apart PASS\n";
}

// Spare slots hold 1.5e16 or, on INT8 pages, NaNs, which no weight may take.
void checkPackedLanes(metal::MetalBackend &backend, uint32_t heads, kv::Layout layout, ops::StepKind step,
                      bool laneParts = false) {
  const Run whole{.int8 = laneParts ? kInt8 : kBf16, .step = step, .whole = true, .laneParts = laneParts};
  const auto slotFill = [&](uint32_t token) -> uint8_t {
    return layout.format == kv::Format::Int8 && token % 2 ? 0xff : 0x5a;
  };
  const bool masks = selectsBlocks(layout);
  const auto spareSlotBytes = [&](Case &data, uint32_t lane, const std::function<void(uint8_t &, uint32_t)> &visit) {
    const uint32_t first = data.stores[lane].committed_tokens + data.rows[lane],
                   end = data.stores[lane].committed_tokens + data.stores[lane].chunk_tokens;
    for (uint32_t token = first; token < end; ++token)
      for (uint32_t head = 0; head < layout.kvHeads; ++head)
        for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor)
          for (std::byte *byte : data.pool.tokenBytes(kLayer, tensor, data.page(lane, token), head, token % kv::kPageTokens))
            visit(reinterpret_cast<uint8_t &>(*byte), token);
  };
  for (const std::vector<Lane> &command :
       {std::vector<Lane>{{1, 300, 0, 8}, {8, 4093, 1, 8}, {5, 0, 2, 8}, {3, 1023, 3, 8}, {8, 0, 15, 8},
                          {2, 6145, 16, 8}, {6, 31, 17, 8}, {1, 2049, 18, 8}},
        std::vector<Lane>{{16, 2049, 4, 16}, {9, 31, 5, 16}, {1, 6145, 6, 16}, {12, 700, 7, 16}, {2, 9000, 11, 16},
                          {6, 4093, 12, 16}, {7, 1, 13, 16}, {10, 255, 14, 16}},
        std::vector<Lane>{{3, 100, 8, 16}, {16, 0, 9, 16}}, std::vector<Lane>{{13, 16'384, 10, 16}}}) {
    auto data = makeCase(backend, heads, layout, command);
    if (masks) setQsaMasks(data);
    for (uint32_t lane = 0; lane < data.lanes; ++lane) {
      for (uint32_t row = data.rows[lane]; row < data.stores[lane].chunk_tokens; ++row)
        for (uint32_t head = 0; head < layout.kvHeads; ++head)
          for (uint32_t dimension = 0; dimension < 256; ++dimension) {
            static_cast<uint16_t *>(data.keys.contents())[data.keyIndex(lane, head, row, dimension)] = 0x3f80;
            static_cast<uint16_t *>(data.values.contents())[data.valueIndex(lane, head, row, dimension)] = 0x3f80;
          }
      spareSlotBytes(data, lane, [&](uint8_t &byte, uint32_t token) { byte = slotFill(token); });
    }
    if (step == ops::StepKind::Prefill) checkReference(data, run(backend, data, {.int8 = kBf16, .step = step}));
    const std::vector<uint16_t> together = run(backend, data, whole);
    for (uint32_t lane = 0; lane < data.lanes; ++lane) {
      bool kept = true;
      spareSlotBytes(data, lane, [&](uint8_t &byte, uint32_t token) { kept = kept && byte == slotFill(token); });
      require(kept, "a lane's store wrote a slot past its rows");
    }
    checkReference(data, together);
    for (uint32_t lane = 0; lane < data.lanes; ++lane) {
      const std::array one{command[lane]};
      auto alone = makeCase(backend, heads, layout, one);
      if (masks) setQsaMasks(alone);
      const std::vector<uint16_t> output = run(backend, alone, whole);
      const bool shared = step == ops::StepKind::Decode && data.lanes > 1;
      std::vector<uint16_t> filled;
      if (shared) {
        spareSlotBytes(alone, 0, [&](uint8_t &byte, uint32_t token) { byte = slotFill(token); });
        filled = run(backend, alone, whole);
      }
      const std::vector<uint16_t> &beside = shared ? filled : together;
      for (uint32_t head = 0; head < heads; ++head)
        for (uint32_t row = 0; row < data.rows[lane]; ++row) {
          const uint64_t from = alone.outputIndex(0, head, row, 0),
                         at = shared ? from : data.outputIndex(lane, head, row, 0);
          require(std::equal(output.begin() + std::ptrdiff_t(from), output.begin() + std::ptrdiff_t(from + 256),
                             beside.begin() + std::ptrdiff_t(at)),
                  "a packed lane attends otherwise than alone, or by what its spare slots hold");
        }
    }
  }
  std::cout << "packed lanes: format=" << kv::formatName(layout.format) << " q=" << heads
            << (laneParts ? " (parts)" : step == ops::StepKind::Decode ? "" : " (chunk)")
            << " lanes of 1-16 rows at bounds 8 and 16, spare tiles and slots untouched PASS\n";
}

// Gated rows are rounded once, with Table16 beside the projection's own table. A chunk gates in its split, without it.
void checkPackedGate(metal::MetalBackend &backend, uint32_t queryHeads, kv::Layout layout, ops::StepKind step) {
  const std::vector<Lane> lanes{{1, 300, 0, 16},  {16, 31, 1, 16},  {9, 700, 2, 16},  {6, 0, 3, 16},
                                {11, 4093, 4, 16}, {3, 2049, 5, 16}, {16, 100, 6, 16}, {2, 6145, 7, 16}};
  auto data = makeCase(backend, queryHeads, layout, lanes);
  if (selectsBlocks(layout)) setQsaMasks(data);
  const std::vector<uint16_t> attention = run(backend, data, {.int8 = kBf16, .step = step});
  const uint32_t rows = data.rowBegin(data.lanes), width = queryHeads * 256;
  auto *packed = static_cast<uint16_t *>(data.packed.contents());
  const auto gateOf = [&](uint32_t row, uint32_t head, uint32_t d) -> uint16_t & {
    return packed[row * data.packedWidth() + (uint64_t{head} * 2 + 1) * 256 + d];
  };
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t head = 0; head < queryHeads; ++head)
      for (uint32_t d = 0; d < 256; ++d)
        gateOf(row, head, d) = floatToBf16(float(int((row * 7919 + head * 104729 + d * 31) % 1999) - 999) / 333.0f);
  const auto tables = [&] {
    return ops::LinearScratch{allocate(backend, ops::tableBytes(width, rows)),
                              allocate(backend, ops::tableSumsBytes(ops::LinearInput::Table16, width, rows)), {}, {}};
  };
  const std::vector<uint16_t> gated = run(backend, data, {.int8 = kBf16, .step = step});
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t head = 0; head < queryHeads; ++head)
      for (uint32_t d = 0; d < 256; ++d) {
        const uint64_t index = (uint64_t{row} * queryHeads + head) * 256 + d;
        const double product = double(bf16ToFloat(attention[index])) / (1 + std::exp(-double(bf16ToFloat(gateOf(row, head, d)))));
        require(std::fabs(bf16ToFloat(gated[index]) - product) <= ulpBf16(float(product)),
                "a gated row is not its attention row times its gate's sigmoid");
      }
  if (step == ops::StepKind::Decode) {
    const ops::LinearScratch scratch = tables(), expected = tables();
    require(run(backend, data, {.int8 = kBf16, .step = step, .input = ops::LinearInput::Table16, .scratch = scratch}) ==
                gated,
            "the rows of a table's reduce are not the plain ones");
    const metal::MetalBuffer hidden = allocate(backend, uint64_t{rows} * width * 2);
    std::copy(gated.begin(), gated.end(), static_cast<uint16_t *>(hidden.contents()));
    metal::CommandGraph graph;
    test::addReferencePreparation(graph, ops::LinearInput::Table16, hidden, expected.input, expected.sums, width,
                                  rows / kLaneRows);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    require(!std::memcmp(scratch.input.contents(), expected.input.contents(), scratch.input.sizeBytes()) &&
                !std::memcmp(scratch.sums.contents(), expected.sums.contents(), scratch.sums.sizeBytes()),
            "the reduce's table differs from the projection's preparation of its rows");
  }
  std::cout << "gated rows: format=" << kv::formatName(layout.format) << " q=" << queryHeads
            << " lanes of 1, 16, 9, 6, 11, 3, 16 and 2 rows of 16"
            << (step == ops::StepKind::Decode ? ", Table16 PASS\n" : " (chunk) PASS\n");
}

// Against fp64: BF16 within an ulp of the rotation and one of the larger input, INT8 codes within one; a rotated
// format's rows by test::checkRotatedRow.
void checkProjection(metal::MetalBackend &backend, uint32_t queryHeads, kv::Layout layout, bool float32,
                     std::span<const kv::ChunkedPrefillParams> sequences, std::span<const uint32_t> laneRows = {}) {
  constexpr uint32_t kDim = 256, kPairs = 32;
  constexpr uint16_t kFill = 0xa5a5;
  constexpr std::byte kPageFill{0xa5};
  const uint32_t kvHeads = layout.kvHeads, group = queryHeads / kvHeads;
  const bool int8 = layout.format == kv::Format::Int8, nvfp4 = layout.format == kv::Format::Nvfp4;
  std::vector<uint32_t> held;
  uint32_t rows = 0;
  uint64_t staged = 0;
  for (size_t s = 0; s < sequences.size(); ++s) {
    held.push_back(laneRows.empty() ? sequences[s].chunk_tokens : laneRows[s]);
    rows += held.back();
    staged += uint64_t{kvHeads} * sequences[s].chunk_stride;
  }
  const uint32_t packedWidth = 2 * queryHeads * kDim + 2 * kvHeads * kDim;
  auto packed = allocate(backend, uint64_t{rows} * packedWidth * 2);
  auto ropeCos = allocate(backend, uint64_t{rows} * kPairs * 4);
  auto ropeSin = allocate(backend, ropeCos.sizeBytes());
  auto queries = allocate(backend, staged * group * kDim * 2);
  std::fill_n(static_cast<uint16_t *>(queries.contents()), queries.sizeBytes() / 2, kFill);
  uint32_t allPages = 0;
  for (const kv::ChunkedPrefillParams &sequence : sequences) allPages += sequence.page_table_entries;
  const auto spread = HostKvExtents::spread(allPages);
  kv::Layout poolLayout = layout;
  poolLayout.attentionLayers = 1;
  HostKvExtents pool(backend, poolLayout, spread.extentPages, spread.extents);
  for (uint32_t extent = 0; extent < pool.extentCount(); ++extent)
    std::fill(pool.bytes(extent).begin(), pool.bytes(extent).end(), kPageFill);
  std::vector<std::vector<uint32_t>> pageIds;
  std::vector<metal::MetalBuffer> tables;
  for (uint32_t s = 0, first = 0; s < sequences.size(); first += sequences[s++].page_table_entries) {
    pageIds.emplace_back(sequences[s].page_table_entries);
    std::iota(pageIds.back().begin(), pageIds.back().end(), first);
    tables.push_back(allocate(backend, uint64_t{sequences[s].page_table_entries} * sizeof(SplashKvPage)));
    pool.writeTable(pageIds.back(), tables.back());
  }
  uint32_t state = 0x2545F491U + queryHeads + rows;
  const auto unit = [&] {
    state = state * 1664525U + 1013904223U;
    return double(state >> 8) / double(1U << 23) - 1.0;
  };
  auto *packedData = static_cast<uint16_t *>(packed.contents());
  for (uint64_t i = 0; i < packed.sizeBytes() / 2; ++i) packedData[i] = floatToBf16(float(2 * unit()));
  for (uint64_t i = 0; i < ropeCos.sizeBytes() / 4; ++i) {
    const double angle = 3.14159265358979 * unit();
    static_cast<float *>(ropeCos.contents())[i] = float(std::cos(angle));
    static_cast<float *>(ropeSin.contents())[i] = float(std::sin(angle));
  }
  const auto weight = [&](uint32_t) { return float(1.0 + 0.3 * unit()); };
  const ops::NormWeights queryNorm = test::makeNormWeights(backend, kDim, float32, weight);
  const ops::NormWeights keyNorm = test::makeNormWeights(backend, kDim, float32, weight);
  const metal::MetalBuffer layoutRows = allocate(backend, sequences.size() * sizeof(SplashLaneRows));
  for (uint32_t s = 0, first = 0; s < sequences.size(); first += held[s++])
    static_cast<SplashLaneRows *>(layoutRows.contents())[s] = {first, held[s]};
  const auto addProjection = [&](metal::CommandGraph &graph, const ops::NormWeights &keyWeights) {
    ops::PagedAttention::addProjection(graph, packed, queryNorm, keyWeights, ropeCos, ropeSin, queries,
                                       pool.layer(0), ops::laneTable({tables}), sequences, {layoutRows, rows},
                                       queryHeads, layout);
  };
  metal::CommandGraph graph;
  addProjection(graph, keyNorm);
  (void)backend.submitCommandAsync(graph.dispatches()).wait();

  const auto *queryData = static_cast<const uint16_t *>(queries.contents());
  const auto element = [&](size_t s, uint32_t token, uint32_t tensor, uint32_t head, uint32_t d) -> const std::byte * {
    const uint32_t id = pageIds[s][token / 32], slot = token % 32;
    const auto *page = pool.slab<std::byte>(0, tensor, id);
    if (tensor == SPLASH_KV_KEY_SCALES || tensor == SPLASH_KV_VALUE_SCALES)
      return page + splash_kv_scale_element(head, slot) * sizeof(float);
    const uint64_t index = tensor == SPLASH_KV_KEYS ? pool.keyElement(head, slot, d) : pool.valueElement(head, slot, d);
    return page + index * (int8 ? 1 : 2);
  };
  const auto nvfp4Row = [&](size_t s, uint32_t token, uint32_t tensor, uint32_t head) {
    return pool.row<uint8_t>(0, tensor, pageIds[s][token / 32], head, token % 32);
  };
  const auto stored = [&](size_t s, uint32_t token, uint32_t tensor, uint32_t head, uint32_t d) {
    if (nvfp4) return test::nvfp4::loadValue(nvfp4Row(s, token, tensor, head), nvfp4Row(s, token, tensor + 1, head), d);
    const std::byte *at = element(s, token, tensor, head, d);
    if (int8) {
      const std::byte *scale = element(s, token, tensor == SPLASH_KV_KEYS ? SPLASH_KV_KEY_SCALES : SPLASH_KV_VALUE_SCALES,
                                       head, 0);
      float factor = 0;
      std::memcpy(&factor, scale, sizeof(factor));
      return double(int8_t(*at)) * factor;
    }
    uint16_t bits = 0;
    std::memcpy(&bits, at, sizeof(bits));
    return double(bf16ToFloat(bits));
  };
  uint32_t rowBegin = 0;
  uint64_t stageRow = 0;
  for (size_t index = 0; index < sequences.size(); ++index) {
    const kv::ChunkedPrefillParams &sequence = sequences[index];
    const uint32_t stride = sequence.chunk_stride;
    // The slots before its rows on their first page, which hold its history's last tokens.
    for (uint32_t token = sequence.committed_tokens / 32 * 32; token < sequence.committed_tokens; ++token)
      for (uint32_t head = 0; head < kvHeads; ++head)
        for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor)
          for (const std::byte *byte : pool.tokenBytes(0, tensor, pageIds[index][token / 32], head, token % 32))
            require(*byte == kPageFill, "the attention prepare stored a key, value or scale before its sequence's rows");
    for (uint32_t row = held[index]; row < sequence.chunk_tokens; ++row)
      for (uint32_t head = 0; head < kvHeads; ++head) {
        const uint32_t token = sequence.committed_tokens + row;
        for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor)
          for (const std::byte *byte : pool.tokenBytes(0, tensor, pageIds[index][token / 32], head, token % 32))
            require(*byte == kPageFill, "the attention prepare stored a key, value or scale past its sequence's rows");
        for (uint32_t local = 0; local < group; ++local)
          for (uint32_t d = 0; d < kDim; ++d)
            require(queryData[((stageRow + uint64_t{head} * stride + row) * group + local) * kDim + d] == kFill,
                    "the attention prepare staged a query past its sequence's rows");
      }
    for (uint32_t row = 0; row < held[index]; ++row) {
      const uint32_t token = sequence.committed_tokens + row;
      const uint64_t packedRow = uint64_t{rowBegin + row} * packedWidth;
      const uint64_t rope = uint64_t{rowBegin + row} * kPairs;
      for (uint32_t head = 0; head < queryHeads + kvHeads; ++head) {
        const bool query = head < queryHeads;
        const uint32_t h = query ? head : head - queryHeads;
        const uint16_t *source = packedData + packedRow + (query ? h * 2 * kDim : 2 * queryHeads * kDim + h * kDim);
        const std::vector<double> normalized = test::rmsNorm(source, query ? queryNorm : keyNorm, kDim);
        // The norm past the pairs, the rotation within them, and the bound each output keeps to it.
        std::vector<double> reference(kDim), bound(kDim);
        for (uint32_t d = 2 * kPairs; d < kDim; ++d) {
          reference[d] = normalized[d];
          bound[d] = ulpBf16(float(normalized[d]));
        }
        for (uint32_t d = 0; d < kPairs; ++d) {
          const double first = bf16ToFloat(floatToBf16(float(normalized[d])));
          const double second = bf16ToFloat(floatToBf16(float(normalized[d + kPairs])));
          const double c = static_cast<const float *>(ropeCos.contents())[rope + d];
          const double sine = static_cast<const float *>(ropeSin.contents())[rope + d];
          reference[d] = first * c - second * sine;
          reference[d + kPairs] = second * c + first * sine;
          const double larger = ulpBf16(float(std::max(std::fabs(first), std::fabs(second))));
          bound[d] = ulpBf16(float(reference[d])) + larger;
          bound[d + kPairs] = ulpBf16(float(reference[d + kPairs])) + larger;
        }
        if (kv::rotated(layout.format)) {
          test::checkRotatedRow(
              layout, query, h, token, reference, bound, source + kvHeads * kDim,
              queryData + (((stageRow + uint64_t{h / group} * stride + row) * group + h % group) * kDim),
              [&](uint32_t tensor) { return pool.slab<std::byte>(0, tensor, pageIds[index][token / 32]); });
          continue;
        }
        if (query) {
          const uint16_t *out =
              queryData + (((stageRow + uint64_t{h / group} * stride + row) * group + h % group) * kDim);
          for (uint32_t d = 2 * kPairs; d < kDim; ++d)
            require(test::roundedOnceToBf16(out[d], normalized[d]),
                    "attention prepare norm differs from the fp64 reference");
          for (uint32_t d = 0; d < 2 * kPairs; ++d)
            require(std::fabs(bf16ToFloat(out[d]) - reference[d]) <= bound[d],
                    "attention prepare rotation differs from the fp64 reference");
          continue;
        }
        double keyScale = 0, valueScale = 0, keyMaximum = 0, valueMaximum = 0;
        for (uint32_t d = 0; d < kDim; ++d) {
          keyMaximum = std::max(keyMaximum, std::fabs(reference[d]) + bound[d]);
          valueMaximum = std::max(valueMaximum, double(std::fabs(bf16ToFloat(source[kvHeads * kDim + d]))));
        }
        // NVFP4 values are the reference's bit for bit; keys lie within their block's half step.
        std::vector<double> keyBlockScales(kDim / test::nvfp4::kBlock);
        if (nvfp4) {
          std::vector<float> values(kDim);
          for (uint32_t d = 0; d < kDim; ++d) values[d] = bf16ToFloat(source[kvHeads * kDim + d]);
          std::array<uint8_t, kDim / 2> codes{};
          std::array<uint8_t, kDim / test::nvfp4::kBlock> scales{};
          test::nvfp4::storeRow(values, codes.data(), scales.data());
          require(std::equal(codes.begin(), codes.end(), nvfp4Row(index, token, SPLASH_KV_VALUES, h)) &&
                      std::equal(scales.begin(), scales.end(), nvfp4Row(index, token, SPLASH_KV_VALUE_SCALES, h)),
                  "attention prepare NVFP4 values are not their blocks' codes and scales");
          for (uint32_t block = 0; block < keyBlockScales.size(); ++block)
            keyBlockScales[block] = test::nvfp4::scaleOf(nvfp4Row(index, token, SPLASH_KV_KEY_SCALES, h)[block]);
        }
        if (int8) {
          float factor = 0;
          std::memcpy(&factor, element(index, token, SPLASH_KV_KEY_SCALES, h, 0), sizeof(factor));
          keyScale = factor;
          std::memcpy(&factor, element(index, token, SPLASH_KV_VALUE_SCALES, h, 0), sizeof(factor));
          valueScale = factor;
          require(keyScale <= keyMaximum / 127 * (1 + 1e-6) && keyScale > 0,
                  "attention prepare key scale exceeds the largest key over 127");
          require(std::fabs(valueScale - valueMaximum / 127) <= ulpBf16(float(valueMaximum / 127)) / 256,
                  "attention prepare value scale is not the largest value over 127");
        }
        for (uint32_t d = 0; d < kDim; ++d) {
          const double key = stored(index, token, SPLASH_KV_KEYS, h, d);
          if (nvfp4) {
            require(std::fabs(key - reference[d]) <= bound[d] + keyBlockScales[d / test::nvfp4::kBlock],
                    "attention prepare NVFP4 key differs from the fp64 reference by more than its half step");
            continue;
          }
          if (d >= 2 * kPairs && !int8) {
            uint16_t bits = 0;
            std::memcpy(&bits, element(index, token, SPLASH_KV_KEYS, h, d), sizeof(bits));
            require(test::roundedOnceToBf16(bits, normalized[d]), "attention prepare key norm differs from the fp64 reference");
          } else {
            require(std::fabs(key - reference[d]) <= bound[d] + 0.51 * keyScale,
                    "attention prepare key differs from the fp64 reference");
          }
          const uint16_t valueBits = source[kvHeads * kDim + d];
          if (int8) {
            const double expected = valueScale ? double(bf16ToFloat(valueBits)) / valueScale : 0;
            require(std::fabs(stored(index, token, SPLASH_KV_VALUES, h, d) / (valueScale ? valueScale : 1) -
                              std::nearbyint(expected)) <= 1,
                    "attention prepare value code is not the value's over its scale");
          } else {
            uint16_t bits = 0;
            std::memcpy(&bits, element(index, token, SPLASH_KV_VALUES, h, d), sizeof(bits));
            require(bits == valueBits, "attention prepare value copy differs");
          }
        }
      }
    }
    rowBegin += held[index];
    stageRow += uint64_t{kvHeads} * stride;
  }
  if (float32) {
    metal::CommandGraph rejected;
    try {
      addProjection(rejected, {keyNorm.buffer, false});
      throw std::runtime_error("mixed q/k norm types were accepted");
    } catch (const std::invalid_argument &error) {
      require(std::string_view(error.what()) == "query and key norms differ in type or epsilon",
              "mixed q/k norm types rejected for the wrong reason");
    }
  }
  std::cout << "attention prepare: q=" << queryHeads << " " << kv::formatName(layout.format)
            << " sequences=" << sequences.size() << " rows=" << rows << (float32 ? " f32" : " bf16") << " norms PASS\n";
}

// Each buffer at its extent, and refused one element short.
void bufferExtents(metal::MetalBackend &backend, uint32_t queryHeads, kv::Layout layout) {
  constexpr uint32_t dimension = 256;
  const std::array sequences{ops::PagedAttention::chunkParams(100, 37, 5),
                             ops::PagedAttention::chunkParams(2000, 8, 64)};
  constexpr uint32_t rows = 45;
  const uint32_t kvHeads = layout.kvHeads, group = queryHeads / kvHeads;
  const uint64_t packedWidth = uint64_t{2 * queryHeads + 2 * kvHeads} * dimension;
  const uint64_t queryWidth = uint64_t{group} * dimension, lastStage = uint64_t{kvHeads} * 64;
  const auto staged = [&](uint32_t reach, uint64_t width) { return (lastStage + (kvHeads - 1) * 32 + reach) * width * 2; };
  const auto gateRows = [&](uint64_t count) { return ((count - 1) * packedWidth + uint64_t{queryHeads} * 2 * dimension) * 2; };
  const auto pageTable = [](const kv::ChunkedPrefillParams &chunk) {
    return uint64_t{(chunk.committed_tokens + chunk.chunk_tokens + 31) / 32} * sizeof(SplashKvPage);
  };
  const ops::NormWeights queryNorm{allocate(backend, dimension * 4), true}, keyNorm{allocate(backend, dimension * 4), true};
  using Extents = std::initializer_list<test::BufferExtent>;
  using Buffers = std::vector<metal::MetalBuffer>;
  const metal::MetalBuffer packed = allocate(backend, rows * packedWidth * 2), rope = allocate(backend, rows * 32 * 4),
                           staging = allocate(backend, staged(32, queryWidth));
  const ops::LaneTable tables = ops::laneTable(
      {std::array{allocate(backend, pageTable(sequences[0])), allocate(backend, pageTable(sequences[1]))}});
  const auto layoutOf = [&](std::initializer_list<SplashLaneRows> entries) {
    const metal::MetalBuffer buffer = allocate(backend, entries.size() * sizeof(SplashLaneRows));
    std::copy(entries.begin(), entries.end(), static_cast<SplashLaneRows *>(buffer.contents()));
    return buffer;
  };
  const metal::MetalBuffer laneRows = layoutOf({{0, 37}, {37, 8}});
  const ops::AttentionRows command{laneRows, rows};
  constexpr uint64_t layoutBytes = 2 * sizeof(SplashLaneRows);
  for (const bool key : {false, true})
    test::requireExtent(backend, (key ? keyNorm : queryNorm).buffer, dimension * 4, 4, "norm weight",
                        [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                          const ops::NormWeights query{key ? queryNorm.buffer : view, true},
                              keys{key ? view : keyNorm.buffer, true};
                          ops::PagedAttention::addProjection(graph, packed, query, keys, rope, rope, staging,
                                                             {}, tables, sequences, command, queryHeads, layout);
                        });
  test::requireExtents(backend,
                       Extents{{0, rows * packedWidth * 2, 2, "attention q/k/v"},
                               {1, uint64_t{rows} * 32 * 4, 4, "attention RoPE cosine"},
                               {2, uint64_t{rows} * 32 * 4, 4, "attention RoPE sine"},
                               {3, staged(8, queryWidth), 2, "attention query"},
                               {4, pageTable(sequences[0]), sizeof(SplashKvPage), "page table"},
                               {5, pageTable(sequences[1]), sizeof(SplashKvPage), "page table"},
                               {6, layoutBytes, sizeof(SplashLaneRows), "attention layout"}},
                       [&](metal::CommandGraph &graph, const Buffers &b) {
                         ops::PagedAttention::addProjection(graph, b[0], queryNorm, keyNorm, b[1], b[2], b[3],
                                                            {}, ops::laneTable({std::span(b).subspan(4, 2)}),
                                                            sequences, {b[6], rows}, queryHeads, layout);
                       });
  const uint32_t width = queryHeads * dimension;
  // A chunk reads a sequence's queries in whole parts.
  const uint32_t part = selectsBlocks(layout) ? kv::kAttentionListRows * group : 32;
  const auto reach = [&](uint32_t count) { return ((count * group + part - 1) / part * part + group - 1) / group; };
  const auto chunkPlan = [&](std::span<const kv::ChunkedPrefillParams> chunk) {
    return planOf(chunk, ops::StepKind::Prefill, queryHeads, layout, kBf16, 4 * ops::kAttentionSequenceSplits,
                  test::onCores(kApple10Row, 16));
  };
  const auto plan = chunkPlan(sequences);
  const std::array<ops::AttentionHistory, 2> histories{};
  test::requireExtents(backend,
                       Extents{{0, staged(reach(8), queryWidth), 2, "attention query"},
                               {1, plan.workspace().partialsBytes, 4, "attention partials"},
                               {2, plan.workspace().statisticsBytes, 4, "attention statistics"},
                               {3, pageTable(sequences[0]), sizeof(SplashKvPage), "page table"},
                               {4, pageTable(sequences[1]), sizeof(SplashKvPage), "page table"},
                               {5, layoutBytes, sizeof(SplashLaneRows), "attention layout"},
                               {6, gateRows(rows), 2, "attention gate"},
                               {7, uint64_t{rows} * width * 2, 2, "attention hidden"}},
                       [&](metal::CommandGraph &graph, const Buffers &b) {
                         (void)ops::PagedAttention::addAttention(graph, plan, b[0], b[1], b[2], sequences,
                                                                 ops::laneTable({std::span(b).subspan(3, 2)}),
                                                                 histories, {b[5], rows}, {b[6], b[7]});
                       });
  // Fewer parts may take more splits, and so more partials.
  const auto tails = ops::PagedAttention::lastTiles(plan);
  const ops::AttentionWorkspace every = plan.workspace(), last = tails.workspace();
  const metal::MetalBuffer partials = allocate(backend, std::max(every.partialsBytes, last.partialsBytes)),
                           statistics = allocate(backend, std::max(every.statisticsBytes, last.statisticsBytes));
  test::requireExtents(backend,
                       Extents{{0, gateRows(rows), 2, "attention gate"}, {1, uint64_t{2} * width * 2, 2, "attention hidden"}},
                       [&](metal::CommandGraph &graph, const Buffers &b) {
                         (void)ops::PagedAttention::addAttention(
                             graph, tails, staging, partials, statistics, sequences, tables, histories, command,
                             {b[0], b[1], ops::AttentionOutput::Last});
                       });
  rejects([&] {
    metal::CommandGraph graph;
    (void)ops::PagedAttention::addAttention(graph, plan, staging, partials, statistics, sequences, tables, histories,
                                            command, {packed, staging, ops::AttentionOutput::Last});
  }, "an attention of each sequence's last row takes the plan of its last tiles",
          "every tile's plan wrote each sequence's last row alone");
  // Lanes write the projection's table and a chunk does not. The last history splits, so that a sparse chunk has
  // partials.
  const std::array lanes{ops::PagedAttention::chunkParams(0, 8, 1), ops::PagedAttention::chunkParams(9, 8, 1),
                         ops::PagedAttention::chunkParams(2000, 8, 63)};
  const metal::MetalBuffer lanePages = allocate(backend, pageTable(lanes[2]));
  for (const ops::StepKind step : {ops::StepKind::Decode, ops::StepKind::Prefill}) {
    const auto lanePlan = step == ops::StepKind::Prefill
                              ? chunkPlan(lanes)
                              : planOf(lanes, step, queryHeads, layout, kBf16, 4 * ops::kAttentionSequenceSplits,
                                       test::onGpu(kApple10On32Cores, backend.capabilities().gpuClass()));
    const ops::AttentionWorkspace laneWorkspace = lanePlan.workspace();
    std::vector<test::BufferExtent> laneExtents{
        {0, gateRows(24), 2, "attention gate"},
        {1, uint64_t{24} * width * 2, 2, "attention hidden"},
        {2, laneWorkspace.partialsBytes, 4, "attention partials"},
        {3, laneWorkspace.statisticsBytes, 4, "attention statistics"}};
    if (!lanePlan.chunk) {
      laneExtents.push_back({4, ops::tableBytes(width, 24), 2, "linear table"});
      laneExtents.push_back({5, ops::tableSumsBytes(ops::LinearInput::Table16, width, 24), 4, "linear table sums"});
    }
    if (lanePlan.stepSplits()) {
      laneExtents.push_back({6, sizeof(SplashAttentionSplits), 4, "attention splits"});
      test::requireExtents(backend,
                           Extents{{0, lanes.size() * sizeof(SplashLaneRows), 4, "attention layout"},
                                   {1, sizeof(SplashAttentionSplits), 4, "attention splits"}},
                           [&](metal::CommandGraph &graph, const Buffers &b) {
                             ops::PagedAttention::addStepSplits(graph, lanePlan, {b[0], 24, {}, b[1]});
                           });
    }
    const metal::MetalBuffer list = allocate(backend, sizeof(SplashAttentionSplits));
    for (const uint32_t past : {0U, 25U})
      rejects([&] {
        metal::CommandGraph graph;
        ops::PagedAttention::addStepSplits(graph, lanePlan, {layoutOf({{0, 8}, {8, 8}, {16, 8}}), past, {}, list});
      }, lanePlan.stepSplits() ? "attention rows exceed their sequences' bounds" : "the host lists the splits",
              "the splits of rows past a step's lanes, or of a plan the host lists, were listed on the device");
    test::requireExtents(backend, laneExtents, [&](metal::CommandGraph &graph, const Buffers &b) {
      const std::array<ops::AttentionHistory, 3> laneHistories{};
      (void)ops::PagedAttention::addAttention(
          graph, lanePlan, staging, b[2], b[3], lanes, ops::laneTable({std::array{lanePages, lanePages, lanePages}}),
          laneHistories, {layoutOf({{0, 8}, {8, 8}, {16, 8}}), 24, {}, b.size() > 6 ? b[6] : metal::MetalBuffer{}},
          {b[0], b[1], ops::AttentionOutput::Every,
           lanePlan.chunk ? ops::LinearScratch{} : ops::LinearScratch{b[4], b[5], {}, {}}, ops::LinearInput::Table16});
    });
  }
  // A sparse chunk's last rows reach to their list's end; dense ones to their own, or a whole part where fewer.
  for (const uint32_t last : {37U, 1U}) {
    const uint32_t stride = (last + 31) / 32 * 32,
                   read = selectsBlocks(layout) ? (last + 3) / 4 * 4 : std::max(last, (32 + group - 1) / group);
    const std::array chunk{ops::PagedAttention::chunkParams(2000, last, (2000 + last + 31) / 32)};
    const auto tail = ops::PagedAttention::lastTiles(chunkPlan(chunk));
    test::requireExtents(backend,
                         Extents{{0, ((kvHeads - 1) * stride + read) * queryWidth * 2, 2, "attention query"},
                                 {1, tail.workspace().partialsBytes, 4, "attention partials"}},
                         [&](metal::CommandGraph &graph, const Buffers &b) {
                           const std::array<ops::AttentionHistory, 1> chunkHistories{};
                           (void)ops::PagedAttention::addAttention(
                               graph, tail, b[0], b[1], allocate(backend, tail.workspace().statisticsBytes), chunk,
                               ops::laneTable({std::array{allocate(backend, pageTable(chunk[0]))}}), chunkHistories,
                               {layoutOf({{0, last}}), last},
                               {allocate(backend, gateRows(last)), allocate(backend, uint64_t{width} * 2),
                                ops::AttentionOutput::Last});
                         });
  }
}

void stageEncoding(metal::MetalBackend &backend) {
  constexpr uint32_t firstPage = 5, pages = 7;
  constexpr SplashKvLayer pool{256, 1u << 20}, staged{256, 0};
  for (const kv::FormatFacts &facts : kv::kFormatFacts) {
    const kv::Layout layout{.attentionLayers = 12, .kvHeads = 2, .headDimension = 256, .format = facts.format,
                            .valuesTokenMajor = true};
    if (!layout.valid()) continue;
    const metal::MetalBuffer poolTable = test::sharedBuffer(backend, (firstPage + pages) * sizeof(SplashKvPage)),
                             stagedTable = test::sharedBuffer(backend, (firstPage + pages) * sizeof(SplashKvPage));
    metal::CommandGraph graph;
    ops::PagedAttention::addStageLayer(graph, pool, poolTable, staged, stagedTable, firstPage, pages, layout);
    require(graph.dispatches().size() == 1, "a stage encoded other than one dispatch");
    const metal::ComputeDispatch &stage = graph.dispatches()[0];
    const bool planes = layout.valueBytesPerLayerPage() != layout.dataBytesPerLayerPage();
    require(stage.pipelineName == (planes ? "paged_kv_stage_layer_planes" : "paged_kv_stage_layer") &&
                stage.threadgroups.x == pages && stage.threadgroups.y == 1 && stage.threadgroups.z == 1 &&
                stage.buffers.size() == 2 && stage.buffers[0].buffer.sameView(poolTable) &&
                stage.buffers[1].buffer.sameView(stagedTable) && stage.bytes.size() == 1 &&
                stage.bytes[0].index == 2 &&
                stage.bytes[0].sizeBytes == (planes ? sizeof(SplashKvPlanesStageParams) : sizeof(SplashKvStageParams)),
            "a stage's dispatch does not take a threadgroup a page and both tables before its parameters");
    if (planes) {
      SplashKvPlanesStageParams params;
      std::memcpy(&params, stage.bytes[0].data, sizeof(params));
      require(params.pool.extent_pages == pool.extent_pages && params.pool.offset == pool.offset &&
                  params.staged.extent_pages == staged.extent_pages && params.staged.offset == staged.offset &&
                  params.first_page == firstPage && params.key_bytes == layout.dataBytesPerLayerPage() &&
                  params.value_bytes == layout.valueBytesPerLayerPage() &&
                  params.scale_bytes == layout.scaleBytesPerLayerPage(),
              "a stage's parameters do not place its layers, its first page and its tensors' bytes");
    } else {
      SplashKvStageParams params;
      std::memcpy(&params, stage.bytes[0].data, sizeof(params));
      require(params.pool.extent_pages == pool.extent_pages && params.pool.offset == pool.offset &&
                  params.staged.extent_pages == staged.extent_pages && params.staged.offset == staged.offset &&
                  params.first_page == firstPage && params.data_bytes == layout.dataBytesPerLayerPage() &&
                  params.scale_bytes == layout.scaleBytesPerLayerPage(),
              "a stage's parameters do not place its layers, its first page and its tensors' bytes");
    }
    const uint64_t tableBytes = (firstPage + pages) * sizeof(SplashKvPage);
    test::requireExtents(backend,
                         std::initializer_list<test::BufferExtent>{
                             {0, tableBytes, sizeof(SplashKvPage), "KV stage pool table"},
                             {1, tableBytes, sizeof(SplashKvPage), "KV stage staged table"}},
                         [&](metal::CommandGraph &encoded, const std::vector<metal::MetalBuffer> &b) {
                           ops::PagedAttention::addStageLayer(encoded, pool, b[0], staged, b[1], firstPage, pages,
                                                              layout);
                         });
  }
  metal::CommandGraph refused;
  const metal::MetalBuffer table = test::sharedBuffer(backend, 64);
  rejects([&] { ops::PagedAttention::addStageLayer(refused, pool, table, staged, table, 0, 0, {}); },
          "invalid KV stage geometry", "a stage of no layout was accepted");
  rejects(
      [&] {
        ops::PagedAttention::addStageLayer(refused, pool, table, staged, table, 0, 0,
                                           {.attentionLayers = 1, .kvHeads = 2, .headDimension = 256});
      },
      "invalid KV stage geometry", "a stage of no pages was accepted");
  require(refused.empty(), "a refused stage encoded a dispatch");
}

// Lists, counts, locations and row masks bind at their places; a plan refuses those it cannot take.
void attentionBlocks(metal::MetalBackend &backend) {
  constexpr uint32_t entries = 40, first = 2;
  const std::array sequences{ops::PagedAttention::chunkParams(100, 37, 5),
                             ops::PagedAttention::chunkParams(2000, 8, 64),
                             ops::PagedAttention::chunkParams(0, 8, 1)};
  constexpr uint32_t tiles = 5 + 1 + 1;
  const kv::Layout dense{1, 2, 256, kv::Format::Int8};
  kv::Layout tokenMajor = dense;
  tokenMajor.valuesTokenMajor = true;
  tokenMajor.reads = kv::Reads::SelectedBlocks;
  constexpr ops::StepKind kPrompt = ops::StepKind::Prefill;
  rejects([&] { (void)planOf(sequences, kPrompt, 24, dense); }, "no paged-attention kernel for layout",
          "the sparse kernels took dimension-major values");
  rejects([&] { (void)planOf(sequences, kPrompt, 32, tokenMajor); }, "no sparse attention kernel for layout",
          "a group without sparse kernels took token-major values");
  const auto buffer = [&](uint64_t bytes) { return test::sharedBuffer(backend, bytes); };
  const metal::MetalBuffer staging = buffer(uint64_t{dense.kvHeads} * (64 + 32 + 32) * 12 * 256 * 2),
                           table = buffer(64 * sizeof(SplashKvPage)), laneRows = buffer(3 * sizeof(SplashLaneRows));
  const ops::LaneTable tables = ops::laneTable({std::array{table, table, table}});
  const metal::MetalBuffer hidden = buffer(uint64_t{53} * 24 * 256 * 2),
                           packed = buffer(uint64_t{53} * (2 * 24 + 2 * 2) * 256 * 2);
  for (uint32_t s = 0, row = 0; s < sequences.size(); row += sequences[s++].chunk_tokens)
    static_cast<SplashLaneRows *>(laneRows.contents())[s] = {row, sequences[s].chunk_tokens};
  const uint32_t lists = first + tiles * SPLASH_SPARSE_PARTS;
  const metal::MetalBuffer listBuffer = buffer(uint64_t{lists} * entries * 4), counts = buffer(lists * 4);
  const metal::MetalBuffer locations = buffer(uint64_t{lists} * entries * 4), locationPages = buffer(64);
  for (const auto [queryHeads, sparse] : {std::pair{16U, false}, std::pair{24U, true}, std::pair{16U, true}}) {
    const kv::Layout layout = sparse ? tokenMajor : dense;
    const auto plan = planOf(sequences, kPrompt, queryHeads, layout, kBf16, 4 * ops::kAttentionSequenceSplits,
                             sparse ? kTileRow : test::onCores(kApple10Row, 16));
    require(plan.sparse == sparse, "a plan's kernels do not take block lists as its group size states");
    const auto parts = planOf(sequences, kPrompt, queryHeads, layout, kBf16, 4 * ops::kAttentionSequenceSplits,
                              test::onCores(kApple10Row, 16));
    const ops::AttentionWorkspace tiled = plan.workspace(), parted = parts.workspace();
    const metal::MetalBuffer partials = buffer(std::max(tiled.partialsBytes, parted.partialsBytes)),
                             statistics = buffer(std::max(tiled.statisticsBytes, parted.statisticsBytes));
    // With `alone` the second sequence has no lists.
    const auto attend = [&](metal::CommandGraph &graph, ops::AttentionBlocks blocks, bool alone = false,
                            bool inParts = false) {
      std::array<ops::AttentionHistory, 3> histories{};
      uint32_t list = blocks.list;
      for (size_t s = 0; s < sequences.size(); ++s) {
        histories[s] = {{1, 0}, blocks};
        histories[s].blocks.list = list;
        if (alone && s == 1) histories[s].blocks = {};
        list += kv::attentionLists(sequences[s].chunk_tokens, kv::kAttentionListRows);
      }
      (void)ops::PagedAttention::addAttention(graph, inParts ? parts : plan, staging, partials, statistics, sequences,
                                              tables, histories, {laneRows, 37 + 8 + 8}, {packed, hidden});
    };
    if (!sparse) {
      metal::CommandGraph refused;
      rejects([&] { attend(refused, {listBuffer, counts, entries, first}); },
              "the attention kernels take no block lists", "a plan of the page loop took block lists");
      rejects([&] {
        (void)ops::PagedAttention::addAttention(refused, plan, staging, partials, statistics, sequences, tables,
                                                std::array<ops::AttentionHistory, 3>{},
                                                {laneRows, 37 + 8 + 8, buffer((37 + 8 + 8) * sizeof(SplashTreeRow))},
                                                {packed, hidden});
      }, "attention tree rows take whole blocks", "a prompt chunk's plan took tree rows");
      require(refused.empty(), "refused block lists or tree rows encoded a dispatch");
      continue;
    }
    for (const uint32_t listStride : {entries, 0U}) {
      const metal::MetalBuffer &boundLists = listStride ? listBuffer : partials;
      const metal::MetalBuffer &boundCounts = listStride ? counts : partials;
      metal::CommandGraph graph, partly;
      attend(graph, {listBuffer, counts, listStride, first});
      attend(partly, {listBuffer, counts, listStride, first}, true);
      // What is missing binds another buffer of the dispatch.
      const auto bindsLists = [&](const metal::ComputeDispatch &split, const metal::ComputeDispatch &reduce,
                                  uint32_t after) {
        constexpr uint32_t t = 3;
        return split.buffers.size() == t + 5 + after && split.buffers[t].buffer.sameView(partials) &&
               split.buffers[t + 1].buffer.sameView(laneRows) && split.buffers[t + 2].buffer.sameView(boundLists) &&
               split.buffers[t + 3].buffer.sameView(boundCounts) && split.buffers[t + 4].buffer.sameView(partials) &&
               split.bytes.size() == 1 && split.bytes[0].index == t + 5 + after &&
               split.addresses.buffers == tables && split.addresses.index == t + 6 + after &&
               reduce.buffers.size() == 8 &&
               reduce.buffers[2].buffer.sameView(packed) && reduce.buffers[3].buffer.sameView(hidden) &&
               reduce.buffers[4].buffer.sameView(hidden) && reduce.buffers[5].buffer.sameView(hidden) &&
               reduce.buffers[6].buffer.sameView(laneRows) && reduce.buffers[7].buffer.sameView(boundCounts) &&
               reduce.bytes.size() == 1 && reduce.bytes[0].index == 8;
      };
      require(bindsLists(graph.dispatches()[0], graph.dispatches()[1], 0) &&
                  bindsLists(partly.dispatches()[0], partly.dispatches()[1], 0) &&
                  graph.dispatches()[0].pipelineName == plan.splitPipeline(),
              "a sparse kernel's block lists are not bound before its parameters");
      kv::AttentionParams params, partlyParams;
      std::memcpy(&params, graph.dispatches()[0].bytes[0].data, sizeof(params));
      std::memcpy(&partlyParams, partly.dispatches()[0].bytes[0].data, sizeof(partlyParams));
      bool listed = true;
      for (uint32_t s = 0, list = first; s < sequences.size();
           list += kv::attentionLists(sequences[s++].chunk_tokens, kv::kAttentionListRows)) {
        listed &= params.sequence[s].block_stride == listStride &&
                  params.sequence[s].block_list == (listStride ? list : 0);
        listed &= s == 1 ? partlyParams.sequence[s].block_stride == 0
                         : partlyParams.sequence[s].block_stride == listStride;
      }
      require(listed, "a split's parameters do not hold its sequences' block lists");
      metal::CommandGraph refused;
      if (listStride) {
        metal::CommandGraph located;
        attend(located, {listBuffer, counts, listStride, first, locations, locationPages});
        const metal::ComputeDispatch &split = located.dispatches()[0];
        require(bindsLists(split, located.dispatches()[1], 2) && split.buffers[8].buffer.sameView(locations) &&
                    split.buffers[9].buffer.sameView(locationPages) &&
                    split.pipelineName == locatedSplitName(queryHeads, layout),
                "a located split does not bind its lists' locations and their pages before its parameters");
        rejects([&] { attend(refused, {listBuffer, counts, listStride, first, locations, {}}); },
                "attention block locations need their pages", "block locations without pages were taken");
        rejects([&] { attend(refused, {listBuffer, counts, listStride, first, locations, locationPages}, true); },
                "a located attention dispatch's sequences all read block lists",
                "a located dispatch took a sequence without lists");
      }
      require(refused.empty(), "refused block locations encoded a dispatch");
    }
    metal::CommandGraph chunk, unread;
    attend(chunk, {listBuffer, counts, entries, first}, false, true);
    const metal::ComputeDispatch &split = chunk.dispatches()[0], &reduce = chunk.dispatches()[1];
    require(split.pipelineName == chunkPipelineName(true, queryHeads, layout) && split.buffers.size() == 8 &&
                split.buffers[3].buffer.sameView(packed) && split.buffers[4].buffer.sameView(hidden) &&
                split.buffers[5].buffer.sameView(laneRows) && split.buffers[6].buffer.sameView(listBuffer) &&
                split.buffers[7].buffer.sameView(counts) && split.bytes[0].index == 8 && split.addresses.index == 9 &&
                reduce.pipelineName == chunkPipelineName(false, queryHeads, layout) && reduce.buffers.size() == 6 &&
                reduce.buffers[4].buffer.sameView(laneRows) && reduce.buffers[5].buffer.sameView(counts) &&
                reduce.bytes[0].index == 6,
            "a chunk's block lists are not bound after its layout");
    rejects([&] { attend(unread, {listBuffer, counts, entries, first, locations, locationPages}, false, true); },
            "a prompt chunk reads no located blocks", "a prompt chunk took located blocks");
    require(unread.empty(), "refused located blocks encoded a chunk");
    const std::array treeLanes{sequences[1], sequences[2]};
    const auto treePlan = planOf(treeLanes, ops::StepKind::Decode, queryHeads, layout, kBf16,
                                 4 * ops::kAttentionSequenceSplits, kApple10On32Cores);
    const metal::MetalBuffer treeRows = buffer(16 * sizeof(SplashTreeRow)), rowMasks = buffer(16 * 4),
                             treeLayout = buffer(2 * sizeof(SplashLaneRows));
    static_cast<SplashLaneRows *>(treeLayout.contents())[0] = {0, 8};
    static_cast<SplashLaneRows *>(treeLayout.contents())[1] = {8, 8};
    const auto attendTree = [&](metal::CommandGraph &graph, ops::AttentionBlocks blocks) {
      std::array<ops::AttentionHistory, 2> histories{};
      for (uint32_t s = 0; s < 2; ++s) {
        histories[s] = {{1, 0}, blocks};
        histories[s].blocks.list += s;
      }
      (void)ops::PagedAttention::addAttention(graph, treePlan, staging, partials, statistics, treeLanes,
                                              ops::laneTable({std::array{table, table}}), histories,
                                              {treeLayout, 16, treeRows}, {packed, hidden});
    };
    metal::CommandGraph masked, listless, unmasked;
    attendTree(masked, {listBuffer, counts, entries, first, {}, {}, rowMasks});
    attendTree(listless, {listBuffer, counts, 0, 0, {}, {}, rowMasks});
    constexpr uint32_t t = 3;
    require(masked.dispatches()[0].buffers[t].buffer.sameView(treeRows) &&
                masked.dispatches()[0].buffers[t + 1].buffer.sameView(treeLayout) &&
                masked.dispatches()[0].buffers[t + 4].buffer.sameView(rowMasks) &&
                listless.dispatches()[0].buffers[t + 4].buffer.sameView(partials),
            "a sparse split of tree rows does not bind their row masks after its lists' counts");
    rejects([&] { attendTree(unmasked, {listBuffer, counts, entries, first}); },
            "attention row masks buffer holds 0 bytes, needs 64", "tree rows took lists without row masks");
    require(unmasked.empty(), "tree rows' lists without row masks encoded a dispatch");
    test::requireExtent(backend, listBuffer, uint64_t{first + tiles * SPLASH_SPARSE_PARTS} * entries * 4, 4, "attention block lists",
                        [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                          attend(graph, {view, counts, entries, first});
                        });
    test::requireExtent(backend, counts, uint64_t{first + tiles * SPLASH_SPARSE_PARTS} * 4, 4, "attention block list counts",
                        [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                          attend(graph, {listBuffer, view, entries, first});
                        });
    test::requireExtent(backend, locations, uint64_t{first + tiles * SPLASH_SPARSE_PARTS} * entries * 4, 4, "attention block locations",
                        [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                          attend(graph, {listBuffer, counts, entries, first, view, locationPages});
                        });
  }
}

void blockListsMatchMasks(metal::MetalBackend &backend) {
  constexpr uint32_t rowBits = SPLASH_ATTENTION_BLOCK_ROW_BITS, blockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  constexpr uint32_t first = 2;
  struct Rows final {
    uint32_t maskRow;
    uint32_t rows;
    uint32_t firstPosition;
  };
  struct Case final {
    uint32_t stride;
    std::vector<Rows> rows;
    uint32_t listRows = kv::kAttentionListRows;
  };
  const auto buffer = [&](uint64_t bytes) { return test::sharedBuffer(backend, bytes); };
  for (Case c : {Case{4096, {{3, 8, 4095}, {11, 37, 100}, {48, 8, 4096}, {56, 12, 700}, {68, 4, 2001}}},
                 Case{4096, {{0, 70, 9000}, {70, 5, 0}}},
                 Case{4096, {{0, 71, 9000}, {71, 5, 0}}, kv::kAttentionPairRows},
                 Case{5, {{0, 8, 4096}}}, Case{4104, {{0, 8, 1'009'992}}}}) {
    const uint32_t listRows = c.listRows;
    uint32_t maskRows = 0, words = 0, lists = 0;
    std::vector<ops::BlockListRows> sequences;
    const metal::MetalBuffer laneRows = buffer(c.rows.size() * sizeof(SplashLaneRows));
    for (uint32_t s = 0; s < c.rows.size(); ++s) {
      const Rows &rows = c.rows[s];
      maskRows = std::max(maskRows, rows.maskRow + rows.rows);
      words = std::max(words, (rows.firstPosition + rows.rows) / blockTokens / 32 + 3);
      static_cast<SplashLaneRows *>(laneRows.contents())[s] = {rows.maskRow, rows.rows};
      sequences.push_back({s, rows.rows, rows.firstPosition, lists});
      lists += kv::attentionLists(rows.rows, listRows);
    }
    const ops::AttentionRows command{laneRows, maskRows};
    // About one block in three of all the words', a row's own and the next included.
    const metal::MetalBuffer mask = buffer(uint64_t{maskRows} * words * 4);
    auto *bits = static_cast<uint32_t *>(mask.contents());
    for (uint64_t word = 0; word < uint64_t{maskRows} * words; ++word)
      bits[word] = uint32_t((word * 0x9e3779b97f4a7c15ULL) >> 32) & uint32_t(word * 0x2545f491ULL >> 3);
    for (const Rows &rows : c.rows)
      for (uint32_t row = 0; row < rows.rows; ++row)
        for (const uint32_t block : {(rows.firstPosition + row) / blockTokens, (rows.firstPosition + row + 1) / blockTokens})
          bits[uint64_t{rows.maskRow + row} * words + block / 32] |= 1U << (block % 32);
    const metal::MetalBuffer listBuffer = buffer(uint64_t{first + lists + 1} * c.stride * 4),
                             counts = buffer(uint64_t{first + lists + 1} * 4);
    std::memset(listBuffer.contents(), 0xff, listBuffer.sizeBytes());
    std::memset(counts.contents(), 0xff, counts.sizeBytes());
    const ops::AttentionBlocks blocks{listBuffer, counts, c.stride, first, {}, {}, {}, listRows};
    metal::CommandGraph graph;
    ops::PagedAttention::addBlockLists(graph, mask, words, sequences, command, blocks);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *listed = static_cast<const uint32_t *>(listBuffer.contents());
    const auto *listCounts = static_cast<const uint32_t *>(counts.contents());
    for (uint32_t s = 0; s < c.rows.size(); ++s) {
      const ops::BlockListRows &sequence = sequences[s];
      for (uint32_t row0 = 0; row0 < sequence.rows; row0 += listRows) {
        const uint32_t rows = std::min(listRows, sequence.rows - row0);
        const uint32_t history = (sequence.firstPosition + row0 + rows + blockTokens - 1) / blockTokens;
        std::vector<uint32_t> expected;
        for (uint32_t block = 0; block < history; ++block) {
          uint32_t entry = block << rowBits;
          for (uint32_t row = 0; row < rows; ++row)
            if (bits[uint64_t{c.rows[s].maskRow + row0 + row} * words + block / 32] >> (block % 32) & 1U)
              entry |= 1U << row;
          if (entry & ((1U << rowBits) - 1U)) expected.push_back(entry);
        }
        if (listRows == kv::kAttentionPairRows)
          std::ranges::stable_sort(expected, {}, [](uint32_t entry) { return entry % 4 == 3 ? 0U : entry % 4; });
        const uint32_t index = first + sequence.list + row0 / listRows;
        const uint32_t kept = std::min<uint32_t>(expected.size(), c.stride);
        const uint32_t *list = listed + uint64_t{index} * c.stride;
        require(listCounts[index] == kept && std::equal(expected.begin(), expected.begin() + kept, list) &&
                    std::all_of(list + kept, list + c.stride, [](uint32_t entry) { return entry == ~0U; }),
                "a part's block list differs from its rows' masks");
      }
      for (uint32_t index = first + sequence.list + (sequence.rows + listRows - 1) / listRows;
           index < first + sequence.list + kv::attentionLists(sequence.rows, listRows); ++index)
        require(listCounts[index] == 0 && std::all_of(listed + uint64_t{index} * c.stride,
                                                      listed + uint64_t{index + 1} * c.stride,
                                                      [](uint32_t entry) { return entry == ~0U; }),
                "a tile's part past its bound did not list nothing");
    }
    require(listCounts[first - 1] == ~0U && listCounts[first + lists] == ~0U &&
                std::all_of(listed + uint64_t{first + lists} * c.stride,
                            listed + uint64_t{first + lists + 1} * c.stride,
                            [](uint32_t entry) { return entry == ~0U; }),
            "block lists were written past the dispatch's lists");
    test::requireExtent(backend, mask, uint64_t{maskRows} * words * 4, 4, "attention block mask",
                        [&](metal::CommandGraph &encoded, const metal::MetalBuffer &view) {
                          ops::PagedAttention::addBlockLists(encoded, view, words, sequences, command, blocks);
                        });
    test::requireExtent(backend, laneRows, c.rows.size() * sizeof(SplashLaneRows), sizeof(SplashLaneRows),
                        "attention layout", [&](metal::CommandGraph &encoded, const metal::MetalBuffer &view) {
                          ops::PagedAttention::addBlockLists(encoded, mask, words, sequences,
                                                             {view, command.rows}, blocks);
                        });
  }
  {
    // A list past a lane's rows gets a count of zero, and its entries stay unwritten.
    constexpr uint32_t stride = 64, words = 1;
    const metal::MetalBuffer laneRows = buffer(sizeof(SplashLaneRows)), mask = buffer(uint64_t{5} * words * 4),
                             listBuffer = buffer(uint64_t{4} * stride * 4), counts = buffer(4 * 4);
    *static_cast<SplashLaneRows *>(laneRows.contents()) = {0, 5};
    std::memset(mask.contents(), 0, mask.sizeBytes());
    for (uint32_t row = 0; row < 5; ++row) static_cast<uint32_t *>(mask.contents())[row * words] = 1U << row;
    std::memset(listBuffer.contents(), 0xff, listBuffer.sizeBytes());
    std::memset(counts.contents(), 0xff, counts.sizeBytes());
    const std::vector<ops::BlockListRows> shorter{{0, 12, 40, 0}};
    metal::CommandGraph graph;
    ops::PagedAttention::addBlockLists(graph, mask, words, shorter, {laneRows, 5}, {listBuffer, counts, stride, 0});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *listed = static_cast<const uint32_t *>(listBuffer.contents());
    const auto *listCounts = static_cast<const uint32_t *>(counts.contents());
    require(listCounts[0] == 4 && listCounts[1] == 1 && listCounts[2] == 0 && listCounts[3] == 0 &&
                std::all_of(listed + 2 * stride, listed + 4 * stride, [](uint32_t entry) { return entry == ~0U; }),
            "a sequence's tile of its bound past its rows did not list nothing");
  }
  const metal::MetalBuffer any = buffer(4096);
  const ops::BlockListRows rows{0, 8, 0, 0};
  const std::vector<ops::BlockListRows> one{rows}, none, empty{{0, 0, 0, 0}},
      tooMany(SPLASH_MAXIMUM_BATCH_WIDTH + 1, rows);
  metal::CommandGraph invalid;
  for (const auto &[sequences, words, stride] :
       {std::tuple{&none, 1U, 8U}, std::tuple{&tooMany, 1U, 8U}, std::tuple{&empty, 1U, 8U}, std::tuple{&one, 0U, 8U},
        std::tuple{&one, 1U, 0U}})
    rejects([&] { ops::PagedAttention::addBlockLists(invalid, any, words, *sequences, {any, 8}, {any, any, stride, 0}); },
            "invalid attention block lists", "invalid block lists were accepted");
  // Rows at 252 on reach 65 blocks, past one word's 32.
  const std::vector<ops::BlockListRows> wide{{0, 8, 252, 0}};
  rejects([&] { ops::PagedAttention::addBlockLists(invalid, any, 1, wide, {any, 8}, {any, any, 8, 0}); },
          "attention block masks narrower than their rows' history",
          "block masks narrower than their rows' history were accepted");
  require(invalid.empty(), "invalid block lists encoded a dispatch");
}

// Each buffer at its extent, and refused one element short.
void ropeExtents(metal::MetalBackend &backend) {
  constexpr RopeTableParams rows{37, 24, 1.0F};
  test::requireExtents(backend,
                       std::initializer_list<test::BufferExtent>{
                           {0, rows.target_rows * 3 * 4, 4, "target RoPE position"},
                           {1, rows.draft_rows * 4, 4, "draft RoPE position"},
                           {2, SPLASH_TARGET_ROPE_PAIRS * 4, 4, "target inverse frequency"},
                           {3, SPLASH_DRAFT_ROPE_PAIRS * 4, 4, "draft inverse frequency"},
                           {4, rows.target_rows * SPLASH_TARGET_ROPE_PAIRS * 4, 4, "target RoPE cosine"},
                           {5, rows.target_rows * SPLASH_TARGET_ROPE_PAIRS * 4, 4, "target RoPE sine"},
                           {6, rows.draft_rows * SPLASH_DRAFT_ROPE_PAIRS * 4, 4, "draft RoPE cosine"},
                           {7, rows.draft_rows * SPLASH_DRAFT_ROPE_PAIRS * 4, 4, "draft RoPE sine"}},
                       [&](metal::CommandGraph &graph, const std::vector<metal::MetalBuffer> &b) {
                         ops::RoPE::addTables(graph, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], rows, 2048);
                       });
  test::requireExtents(backend,
                       std::initializer_list<test::BufferExtent>{
                           {0, SPLASH_DRAFT_ROPE_PAIRS * 4, 4, "draft inverse frequency"},
                           {1, rows.draft_rows * SPLASH_DRAFT_ROPE_PAIRS * 4, 4, "draft RoPE cosine"},
                           {2, rows.draft_rows * SPLASH_DRAFT_ROPE_PAIRS * 4, 4, "draft RoPE sine"}},
                       [&](metal::CommandGraph &graph, const std::vector<metal::MetalBuffer> &b) {
                         ops::RoPE::addDraftRangeTables(graph, b[0], b[1], b[2], rows.draft_rows, 6130, 2048);
                       });
}

// A restore must rotate keys as their capture did.
void ropeRangeMatchesPositions(metal::MetalBackend &backend) {
  const auto buffer = [&](uint64_t bytes) { return test::sharedBuffer(backend, bytes); };
  constexpr uint32_t kMaximumRows = 2048;
  const metal::MetalBuffer inverse = buffer(SPLASH_DRAFT_ROPE_PAIRS * 4);
  auto *frequencies = static_cast<float *>(inverse.contents());
  for (uint32_t pair = 0; pair < SPLASH_DRAFT_ROPE_PAIRS; ++pair)
    frequencies[pair] = std::pow(1.0e6F, -float(pair) / SPLASH_DRAFT_ROPE_PAIRS);
  for (const auto [rows, start] : {std::pair{37U, 6130U}, std::pair{kMaximumRows, 260000U}}) {
    const metal::MetalBuffer targetPositions = buffer(3 * 4), draftPositions = buffer(rows * 4);
    std::memset(targetPositions.contents(), 0, 3 * 4);
    for (uint32_t row = 0; row < rows; ++row)
      static_cast<uint32_t *>(draftPositions.contents())[row] = start + row;
    const metal::MetalBuffer targetTable = buffer(SPLASH_TARGET_ROPE_PAIRS * 4);
    const uint64_t tableBytes = uint64_t{rows} * SPLASH_DRAFT_ROPE_PAIRS * 4;
    const metal::MetalBuffer cosine = buffer(tableBytes), sine = buffer(tableBytes);
    const metal::MetalBuffer rangeCosine = buffer(tableBytes), rangeSine = buffer(tableBytes);
    metal::CommandGraph graph;
    ops::RoPE::addTables(graph, targetPositions, draftPositions,
                         buffer(SPLASH_TARGET_ROPE_PAIRS * 4), inverse, targetTable,
                         buffer(SPLASH_TARGET_ROPE_PAIRS * 4), cosine, sine, {1, rows, 1.0F}, kMaximumRows);
    ops::RoPE::addDraftRangeTables(graph, inverse, rangeCosine, rangeSine, rows, start, kMaximumRows);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    require(std::memcmp(cosine.contents(), rangeCosine.contents(), tableBytes) == 0 &&
                std::memcmp(sine.contents(), rangeSine.contents(), tableBytes) == 0,
            "draft RoPE tables of a position range differ from those of its positions");
  }
  metal::CommandGraph invalid;
  rejects([&] { ops::RoPE::addDraftRangeTables(invalid, inverse, inverse, inverse, 0, 0, kMaximumRows); },
          "invalid RoPE table row count", "an empty draft RoPE range was accepted");
  rejects([&] {
            ops::RoPE::addDraftRangeTables(invalid, inverse, inverse, inverse, kMaximumRows + 1, 0, kMaximumRows);
          },
          "invalid RoPE table row count", "a draft RoPE range past its rows was accepted");
  require(invalid.empty(), "an invalid draft RoPE range encoded a dispatch");
}

// Pair i reads axis i % 3; positions go up to the KV ceiling.
void ropeTargetScaling(metal::MetalBackend &backend) {
  const auto buffer = [&](uint64_t bytes) { return test::sharedBuffer(backend, bytes); };
  constexpr uint32_t kPairs = SPLASH_TARGET_ROPE_PAIRS, kMaximumRows = 2048;
  constexpr uint32_t kLast = kv::kMaximumLogicalTokens - 1;
  const std::vector<std::array<uint32_t, 3>> positions{
      {0, 0, 0}, {1, 1, 1}, {4097, 4097, 4097}, {262143, 262143, 262143}, {262144, 262144, 262144},
      {700001, 699990, 699995}, {kLast - 7, kLast - 7, kLast - 7}, {kLast, kLast, kLast}};
  const auto rows = static_cast<uint32_t>(positions.size());
  const metal::MetalBuffer targetPositions = buffer(rows * 3 * 4);
  std::memcpy(targetPositions.contents(), positions.data(), rows * 3 * 4);
  const metal::MetalBuffer inverse = buffer(kPairs * 4), draft = buffer(SPLASH_DRAFT_ROPE_PAIRS * 4);
  const uint64_t tableBytes = uint64_t{rows} * kPairs * 4;
  double largestError = 0.0;
  for (const model::RopeScaling scaling : {model::RopeScaling{}, model::RopeScaling{4.0, 262144}}) {
    auto *frequencies = static_cast<float *>(inverse.contents());
    model::rotaryInverseFrequencies(1.0e7F, kPairs, scaling, {frequencies, kPairs});
    const float factor = scaling.attentionFactor();
    std::array<metal::MetalBuffer, 4> tables{buffer(tableBytes), buffer(tableBytes), buffer(tableBytes),
                                             buffer(tableBytes)};
    metal::CommandGraph graph;
    ops::RoPE::addTables(graph, targetPositions, draft, inverse, draft, tables[0], tables[1], draft, draft,
                         {rows, 0, 1.0F}, kMaximumRows);
    ops::RoPE::addTables(graph, targetPositions, draft, inverse, draft, tables[2], tables[3], draft, draft,
                         {rows, 0, factor}, kMaximumRows);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto value = [&](uint32_t table, uint32_t element) {
      return static_cast<const float *>(tables[table].contents())[element];
    };
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t pair = 0; pair < kPairs; ++pair) {
        const uint32_t element = row * kPairs + pair;
        const float angle = static_cast<float>(positions[row][pair % 3]) * frequencies[pair];
        largestError = std::max({largestError, std::abs(value(0, element) - std::cos(double{angle})),
                                 std::abs(value(1, element) - std::sin(double{angle}))});
        require(value(2, element) == value(0, element) * factor && value(3, element) == value(1, element) * factor,
                "the target RoPE tables are not the unscaled ones times the scale");
      }
    }
  }
  std::cout << "target RoPE tables to position " << kLast << ": largest error " << largestError << '\n';
  require(largestError < 1e-6, "the target RoPE tables lost precision at large positions");
  metal::CommandGraph invalid;
  rejects([&] {
            ops::RoPE::addTables(invalid, targetPositions, draft, inverse, draft, inverse, inverse, draft, draft,
                                 {rows, 0, 0.0F}, kMaximumRows);
          },
          "invalid target RoPE scale", "a target RoPE scale of zero was accepted");
  require(invalid.empty(), "an invalid RoPE table encoded a dispatch");
}

} // namespace

// Every byte but the moved rows' stays. The most lanes repeat eight lanes' paths over pages of three extents.
void checkPathCommit(metal::MetalBackend &backend, kv::Layout layout, bool relative) {
  layout.attentionLayers = 3;
  const auto addPathCommit = relative ? ops::RelativeAttention::addPathCommit : ops::PagedAttention::addPathCommit;
  const std::string what = std::string(relative ? "relative KV path commit " : "KV path commit ") +
                           std::string(kv::formatName(layout.format)) + " kv" +
                           std::to_string(layout.kvHeads) + " d" + std::to_string(layout.headDimension) +
                           (layout.valuesTokenMajor ? " token-major values" : "");
  constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH, kRows = SPLASH_TARGET_VERIFY_ROWS;
  // Lane 6's alternating rows cross the source page at depth 3 and the destination page at depth 6.
  const std::vector<uint32_t> committed = test::tiled(
      std::array<uint32_t, 8>{0, 25, 63, 100, 7, 30, relative ? kv::kPageTokens - 6 : 130U, 255}, kLanes);
  const std::vector<uint32_t> paths = test::tiled(
      std::array<uint32_t, 8>{0b1, 0b10001101, 0b1000001000100001, test::chainPath(kRows), test::chainPath(3),
                              0b1000000000000001, 0b0101010101010101, 0b0110000000000011},
      kLanes);
  std::vector<std::vector<uint32_t>> pages(kLanes);
  uint32_t total = 0;
  for (uint32_t lane = 0; lane < kLanes; ++lane) total += (committed[lane] + kRows + kv::kPageTokens - 1) / kv::kPageTokens;
  const HostKvExtents::Geometry geometry = HostKvExtents::spread(total);
  HostKvExtents pool(backend, layout, geometry.extentPages, geometry.extents);
  const std::vector<uint32_t> ids = HostKvExtents::mixedPages(geometry, total, 7);
  std::vector<metal::MetalBuffer> tables(kLanes);
  for (uint32_t lane = 0, next = 0; lane < kLanes; ++lane) {
    const uint32_t count = (committed[lane] + kRows + kv::kPageTokens - 1) / kv::kPageTokens;
    pages[lane].assign(ids.begin() + next, ids.begin() + next + count);
    next += count;
    tables[lane] = test::sharedBuffer(backend, count * sizeof(SplashKvPage));
    pool.writeTable(pages[lane], tables[lane]);
  }
  std::mt19937 random(layout.kvHeads * 131 + layout.headDimension + layout.valuesTokenMajor);
  for (uint32_t extent = 0; extent < pool.extentCount(); ++extent)
    for (std::byte &byte : pool.bytes(extent)) byte = std::byte(random());
  std::vector<std::vector<std::byte>> expected;
  for (uint32_t extent = 0; extent < pool.extentCount(); ++extent)
    expected.emplace_back(pool.bytes(extent).begin(), pool.bytes(extent).end());
  // The host's moves, from the bytes before them.
  const auto at = [&](std::vector<std::vector<std::byte>> &bytes, const std::byte *pooled, uint32_t page) {
    const uint32_t extent = page / pool.extentPages();
    return bytes[extent].data() + (pooled - pool.bytes(extent).data());
  };
  const std::vector<std::vector<std::byte>> before = expected;
  auto source = before;
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    for (uint32_t depth = 0, rows = paths[lane]; rows; ++depth, rows &= rows - 1) {
      const uint32_t row = static_cast<uint32_t>(std::countr_zero(rows));
      if (row == depth) continue;
      const uint32_t from = committed[lane] + row, to = committed[lane] + depth;
      const uint32_t fromPage = pages[lane][from / kv::kPageTokens], toPage = pages[lane][to / kv::kPageTokens];
      for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer)
        for (uint32_t head = 0; head < layout.kvHeads; ++head)
          for (uint32_t tensor = SPLASH_KV_KEYS; tensor <= SPLASH_KV_VALUE_SCALES; ++tensor) {
            const auto moved = pool.tokenBytes(layer, tensor, fromPage, head, from % kv::kPageTokens);
            const auto target = pool.tokenBytes(layer, tensor, toPage, head, to % kv::kPageTokens);
            for (size_t byte = 0; byte < moved.size(); ++byte)
              *at(expected, target[byte], toPage) = *at(source, moved[byte], fromPage);
          }
    }
  const metal::MetalBuffer pathBuffer = test::sharedBuffer(backend, paths.size() * sizeof(uint32_t));
  std::memcpy(pathBuffer.contents(), paths.data(), paths.size() * sizeof(uint32_t));
  metal::CommandGraph graph;
  addPathCommit(graph, layout, layout.pageSlots(), pool.extentPages(), ops::laneTable({tables}), committed, kRows,
                pathBuffer);
  (void)backend.submitCommandAsync(graph.dispatches()).wait();
  for (uint32_t extent = 0; extent < pool.extentCount(); ++extent)
    require(std::equal(expected[extent].begin(), expected[extent].end(), pool.bytes(extent).begin()),
            what + ": the pool is not the paths' rows moved to their depths and every other byte as it was");
  require(expected != before, what + ": no path moved a row");
  rejects(
      [&] {
        metal::CommandGraph refused;
        const ops::LaneTable shorter = ops::laneTable({std::array{test::sharedBuffer(backend, sizeof(SplashKvPage))}});
        addPathCommit(refused, layout, layout.pageSlots(), pool.extentPages(), shorter, std::array{31U}, 2, pathBuffer);
      },
      "page table buffer holds", what + ": a table short of a block's slots was accepted");
  std::cout << what << ": PASS\n";
}

struct DecodeStep final {
  SplashAttentionStepParams params;
  std::vector<SplashLaneRows> layout;
};
DecodeStep decodeStep(const Geometry &geometry, const ops::AttentionCalibration &gpu, uint32_t cap,
                      std::span<const uint32_t> histories, std::span<const uint32_t> rows) {
  std::vector<kv::ChunkedPrefillParams> lanes;
  for (const uint32_t history : histories) lanes.push_back(sequenceOf(history, cap));
  const auto plan = planOf(lanes, ops::StepKind::Decode, geometry.queryHeads, geometry.layout(kv::Format::Int8), kInt8,
                           SPLASH_MAXIMUM_BATCH_WIDTH * kv::kAttentionMaximumSplits, gpu);
  DecodeStep step{*plan.stepSplits(), {}};
  step.params.rows = std::accumulate(rows.begin(), rows.end(), 0U);
  for (uint32_t first = 0; const uint32_t held : rows) {
    step.layout.push_back({first, held});
    first += held;
  }
  return step;
}

const DecodeStep kStepByHand{.params = {.tile = {.cores = 4, .resident = 4, .split_ns = 10, .page_ns = 100,
                                                 .core_page_ns = 7, .queue_pages = 0},
                                        .lanes = 2, .lane_cap = 8, .rows = 16, .slots = 16, .kv_heads = 1,
                                        .parts = 1, .pages = {8, 8}},
                             .layout = {{0, 8}, {8, 8}}};

void checkStepLaw() {
  // A wave of 4 threadgroups and one of 2, each a split's time and its pages'.
  SplashAttentionTileCosts tile = kStepByHand.params.tile;
  require(test::stepNanoseconds(tile, 6, 2) == 2 * (10 + 2 * 100) && test::stepNanoseconds(tile, 4, 2) == 10 + 2 * 100,
          "the law's waves take another time");
  // A wave's busiest core holds 2 threadgroups: each page 7 more.
  SplashAttentionTileCosts halved = tile;
  halved.cores = 2;
  require(test::stepNanoseconds(halved, 4, 2) == 10 + 2 * (100 + 7), "the law's busiest core takes another time");
  // Past the resident threadgroups 2 / (2 + 2) of the time is a queue's.
  tile.queue_pages = 2;
  require(test::stepNanoseconds(tile, 6, 2) == (420 * 2 + (10 + 6 * 200 / 4 + 200 * 3 / 4) * 2) / 4 &&
              test::stepNanoseconds(tile, 4, 2) == 10 + 2 * 100,
          "the law's queue takes another time");
  // 1 split a lane takes 810 ns, 2 take 410, 3 620, 4 420 and 8 440.
  const test::ListedSplits byHand = test::listedSplits(kStepByHand.params, kStepByHand.layout);
  require(byHand.nanoseconds == 410 && byHand.splits == std::vector<uint32_t>{2, 2},
          "two lanes of 8 pages take " + std::to_string(byHand.splits[0]) + " splits in " +
              std::to_string(byHand.nanoseconds) + " ns, not 2 in 410");
  constexpr std::array kCoresChecked{10U, 16U, 20U, 32U, 40U, 64U, 80U};
  for (const Geometry geometry : kGeometries) {
    if (selectsBlocks(geometry.layout(kv::Format::Int8))) continue;
    for (const ops::AttentionCalibration &row : {kTileRow, ops::kApple9Attention})
      for (const uint32_t history : {0U, 2048U, 16'384U, 200'000U}) {
        std::map<uint32_t, std::vector<uint64_t>> times;
        for (const uint32_t cores : kCoresChecked)
          for (uint32_t lanes = 1; lanes <= SPLASH_MAXIMUM_BATCH_WIDTH; ++lanes) {
            const std::vector<uint32_t> histories(lanes, history), rows(lanes, kLaneRows);
            const DecodeStep step = decodeStep(geometry, test::onCores(row, cores), kLaneRows, histories, rows);
            const test::ListedSplits picked = test::listedSplits(step.params, step.layout);
            const std::string what = std::to_string(geometry.queryHeads) + " heads, " + std::to_string(cores) +
                                     " cores, " + std::to_string(lanes) + " lanes after " + std::to_string(history);
            for (uint32_t lane = 0; lane < lanes; ++lane)
              require(picked.splits[lane] <= step.params.pages[lane],
                      what + ": lane " + std::to_string(lane) + " takes " + std::to_string(picked.splits[lane]) +
                          " splits, past one a page");
            require(picked.slots <= std::min<uint32_t>(step.params.slots, SPLASH_ATTENTION_DISPATCH_SPLITS),
                    what + ": the step takes more slots than it holds");
            times[cores].push_back(picked.nanoseconds);
          }
        const std::string what = std::to_string(geometry.queryHeads) + " heads after " + std::to_string(history);
        for (const uint32_t cores : kCoresChecked) {
          require(std::ranges::is_sorted(times[cores]),
                  what + ", " + std::to_string(cores) + " cores: more lanes took less time");
          if (times.contains(2 * cores))
            for (size_t at = 0; at < times[cores].size(); ++at)
              require(times[2 * cores][at] <= times[cores][at],
                      what + ", " + std::to_string(at + 1) + " lanes: " + std::to_string(2 * cores) +
                          " cores took longer than " + std::to_string(cores));
        }
      }
  }
}

// Over every geometry's plans, and over inputs no plan gives, whose lists must stay within their buffer and workspace.
void checkListedSplits(metal::MetalBackend &backend) {
  struct Step final {
    SplashAttentionStepParams params;
    std::vector<SplashLaneRows> layout;
    std::string what;
  };
  std::vector<Step> steps{{kStepByHand.params, kStepByHand.layout, "two lanes of 8 pages worked out by hand"}};
  const auto planned = [&](const Geometry &geometry, const ops::AttentionCalibration &gpu, uint32_t cap,
                           std::span<const uint32_t> histories, std::span<const uint32_t> rows) {
    const DecodeStep step = decodeStep(geometry, gpu, cap, histories, rows);
    return Step{step.params, step.layout, std::to_string(geometry.queryHeads) + " heads over " +
                                              std::to_string(geometry.kvHeads) + ", " + std::to_string(gpu.cores) +
                                              " cores, " + std::to_string(rows.size()) + " lanes of " +
                                              std::to_string(cap) + " rows at most after " +
                                              std::to_string(histories[0])};
  };
  std::mt19937 random(11);
  for (const Geometry geometry : kGeometries) {
    if (selectsBlocks(geometry.layout(kv::Format::Int8))) continue;
    // The GPUs a step's splits are measured on, and those of two dies.
    for (const ops::AttentionCalibration &gpu :
         {test::onCores(ops::kApple9Attention, 10), test::onCores(kApple10Row, kCores),
          test::onCores(ops::kApple9Attention, 60), test::onCores(ops::kApple9Attention, 80),
          test::onCores(kApple10Row, 64), test::onCores(kApple10Row, 80)})
      for (uint32_t lanes = 1; lanes <= SPLASH_MAXIMUM_BATCH_WIDTH; ++lanes)
        for (const uint32_t cap : {3U, kLaneRows, uint32_t{SPLASH_TARGET_VERIFY_ROWS}})
          for (const uint32_t history : {0U, 2048U, 200'000U}) {
            std::vector<uint32_t> same(lanes, history), own(lanes), full(lanes, cap), few(lanes, 1U), some(lanes);
            few[0] = cap;
            for (uint32_t lane = 0; lane < lanes; ++lane) {
              own[lane] = random() % (history + 1);
              some[lane] = random() % (cap + 1);
            }
            steps.push_back(planned(geometry, gpu, cap, same, full));
            steps.push_back(planned(geometry, gpu, cap, same, few));
            steps.push_back(planned(geometry, gpu, cap, own, some));
            steps.push_back(planned(geometry, gpu, cap, own, std::vector<uint32_t>(lanes, 0)));
          }
  }
  // Full lanes of one tile, lanes whose second tiles hold no rows, and lanes whose tiles run in two parts.
  struct Pick final {
    uint32_t heads, cores, cap, history;
    std::vector<uint32_t> rows;
    uint32_t splits;
  };
  const size_t pinned = steps.size();
  const std::vector<Pick> picks{
        {16, 32, 8, 16'384, {8, 8}, 24},
        {16, 32, 8, 16'384, {8, 8, 8, 8}, 12},
        {16, 32, 8, 16'384, std::vector<uint32_t>(8, 8), 6},
        {16, 32, 8, 16'384, std::vector<uint32_t>(12, 8), 4},
        {16, 32, 8, 16'384, std::vector<uint32_t>(16, 8), 3},
        {16, 32, 8, 16'384, std::vector<uint32_t>(17, 8), 8},
        {16, 32, 8, 16'384, std::vector<uint32_t>(24, 8), 2},
        {16, 32, 8, 16'384, std::vector<uint32_t>(64, 8), 2},
        {24, 32, 8, 16'384, {8, 8}, 12},
        {24, 32, 8, 16'384, {8, 8, 8, 8}, 6},
        {24, 32, 8, 16'384, std::vector<uint32_t>(8, 8), 3},
        {24, 32, 8, 16'384, std::vector<uint32_t>(12, 8), 2},
        {24, 32, 8, 16'384, std::vector<uint32_t>(16, 8), 6},
        {24, 32, 8, 16'384, std::vector<uint32_t>(17, 8), 7},
        {24, 32, 8, 16'384, std::vector<uint32_t>(24, 8), 1},
        {24, 32, 8, 16'384, std::vector<uint32_t>(64, 8), 2},
        {32, 32, 8, 16'384, {8, 8, 8, 8}, 6},
        {16, 32, 16, 2'048, {16, 6, 5, 5}, 9},
        {16, 32, 16, 2'048, {16, 3, 3, 2, 2, 2, 2, 2}, 5},
        {16, 32, 16, 16'384, {16, 6, 5, 5}, 9},
        {16, 32, 16, 16'384, {16, 3, 3, 2, 2, 2, 2, 2}, 5},
        {16, 32, 16, 16'384, {16, 16, 16, 16}, 6},
        {24, 32, 16, 2'048, {16, 6, 5, 5}, 4},
        {24, 32, 16, 2'048, {16, 3, 3, 2, 2, 2, 2, 2}, 2},
        {24, 32, 16, 16'384, {16, 6, 5, 5}, 9},
        {24, 32, 16, 16'384, {16, 3, 3, 2, 2, 2, 2, 2}, 8},
        {24, 32, 16, 16'384, {16, 16, 16, 16}, 3},
        {32, 32, 16, 2'048, {16, 6, 5, 5}, 4},
        {32, 32, 16, 2'048, {16, 3, 3, 2, 2, 2, 2, 2}, 4},
        {32, 32, 16, 16'384, {16, 6, 5, 5}, 9},
        {32, 32, 16, 16'384, {16, 3, 3, 2, 2, 2, 2, 2}, 4},
        {32, 32, 16, 16'384, {16, 16, 16, 16}, 3},
        {32, 32, 8, 2'048, {3, 4, 2, 4}, 11},
        {32, 32, 8, 2'048, {3, 4, 2, 4, 3, 4, 2, 4, 3, 4, 2, 4}, 4},
        {32, 32, 8, 16'384, {3, 4, 2, 4}, 12},
        {32, 32, 8, 16'384, {3, 4, 2, 4, 3, 4, 2, 4, 3, 4, 2, 4}, 4},
        {16, 10, 16, 16'384, {16, 6, 5, 5}, 3},
        {16, 12, 16, 16'384, {16, 6, 5, 5}, 7},
        {24, 10, 16, 16'384, {16, 6, 5, 5}, 3},
        {24, 12, 16, 16'384, {16, 6, 5, 5}, 9},
        {32, 10, 8, 16'384, {3, 4, 2, 4}, 5},
        {32, 12, 8, 16'384, {3, 4, 2, 4}, 4},
        {16, 32, 8, 65'536, std::vector<uint32_t>(8, 8), 6},
        {16, 32, 8, 200'000, std::vector<uint32_t>(8, 8), 6},
        {16, 32, 8, 65'536, std::vector<uint32_t>(32, 8), 4},
        {16, 32, 8, 200'000, std::vector<uint32_t>(32, 8), 4},
        {24, 32, 8, 65'536, std::vector<uint32_t>(8, 8), 3},
        {24, 32, 8, 200'000, std::vector<uint32_t>(8, 8), 3},
        {24, 32, 8, 65'536, std::vector<uint32_t>(32, 8), 4},
        {24, 32, 8, 200'000, std::vector<uint32_t>(32, 8), 4},
  };
  for (const Pick &pick : picks) {
    const auto geometry = std::ranges::find_if(kGeometries, [&](const Geometry &one) {
      return one.queryHeads == pick.heads && !selectsBlocks(one.layout(kv::Format::Int8));
    });
    steps.push_back(planned(*geometry,
                            test::onCores(pick.cores < 12 ? ops::kApple9Attention : kTileRow, pick.cores), pick.cap,
                            std::vector<uint32_t>(pick.rows.size(), pick.history), pick.rows));
  }
  const size_t real = steps.size();
  for (uint32_t round = 0; round < 2000; ++round) {
    Step hostile = steps[random() % real];
    const auto any = [&](std::initializer_list<uint32_t> values) { return values.begin()[random() % values.size()]; };
    SplashAttentionStepParams &params = hostile.params;
    hostile.layout.resize(SPLASH_MAXIMUM_BATCH_WIDTH, {0xffff'fff0U, 0xffff'ffffU});
    switch (round % 8) {
    case 0: hostile.layout[random() % params.lanes].rows = any({params.lane_cap + 1, 17, 4096, 0x8000'0000U, 0xffff'ffffU}); break;
    case 1: hostile.layout[random() % params.lanes].first = any({params.rows, 0x7fff'ffffU, 0xffff'ffffU}); break;
    case 2: params.slots = any({0, 1, params.lanes - 1, params.lanes, 255, 257, 0xffff'ffffU}); break;
    case 3: params.lanes = any({0, SPLASH_MAXIMUM_BATCH_WIDTH + 1, 0xffff'ffffU}); break;
    case 4: params.lane_cap = any({0, 1, 17, 0xffff'ffffU}); break;
    case 5: params.parts = any({0, 3, 8, 0xffff'ffffU}); break;
    case 6: params.tile = {any({0, 1}), any({0, 1}), any({0, 48'000}), any({0, 8000}), any({0, 7200}), any({0, 1, 200})}; break;
    default: std::ranges::generate(params.pages, [&] { return any({0, 1, 128, 129, 4096, 262'144}); });
    }
    hostile.what = "hostile step " + std::to_string(round) + " of " + hostile.what;
    steps.push_back(std::move(hostile));
  }
  constexpr uint64_t guard = 64, stride = (sizeof(SplashAttentionSplits) + 2 * guard + 15) / 16 * 16,
                     rowsStride = SPLASH_MAXIMUM_BATCH_WIDTH * sizeof(SplashLaneRows);
  const metal::MetalBuffer lists = allocate(backend, steps.size() * stride), layouts = allocate(backend, steps.size() * rowsStride);
  std::memset(lists.contents(), 0xa5, lists.sizeBytes());
  metal::CommandGraph graph;
  for (size_t index = 0; index < steps.size(); ++index) {
    std::ranges::copy(steps[index].layout, static_cast<SplashLaneRows *>(layouts.contents()) + index * SPLASH_MAXIMUM_BATCH_WIDTH);
    graph.add("attention_step_splits",
              {backend.view(layouts, index * rowsStride, rowsStride),
               backend.view(lists, index * stride + guard, sizeof(SplashAttentionSplits))},
              steps[index].params, {1, 1, 1}, {SPLASH_ATTENTION_MAXIMUM_SPLITS, 1, 1});
  }
  (void)backend.submitCommandAsync(graph.dispatches()).wait();
  for (size_t index = 0; index < steps.size(); ++index) {
    const auto &[params, layout, what] = steps[index];
    const auto *bytes = static_cast<const uint8_t *>(lists.contents()) + index * stride;
    for (uint64_t byte = 0; byte < guard; ++byte)
      require(bytes[byte] == 0xa5 && bytes[guard + sizeof(SplashAttentionSplits) + byte] == 0xa5,
              "a list of splits was written past its buffer: " + what);
    const auto &list = *reinterpret_cast<const SplashAttentionSplits *>(bytes + guard);
    const test::ListedSplits expected = test::listedSplits(params, layout);
    const uint32_t listed = list.threadgroups[1];
    require(listed <= SPLASH_ATTENTION_LISTED_SPLITS && expected.slots <= std::min<uint32_t>(params.slots, SPLASH_ATTENTION_DISPATCH_SPLITS) &&
                listed <= std::max(expected.slots * std::clamp<uint32_t>(params.parts, 1, SPLASH_ATTENTION_LANE_PARTS(16U)), 1U),
            "a list's grid passes its workspace: " + what);
    require(list.threadgroups[0] == params.kv_heads && list.threadgroups[2] == 1 &&
                listed == std::max<size_t>(expected.places.size(), 1),
            "the device lists " + std::to_string(listed) + " places, not the " + std::to_string(expected.places.size()) +
                " of the least time: " + what);
    for (uint32_t lane = 0; lane < expected.splits.size(); ++lane)
      require((list.split_count[lane] == expected.splits[lane]) &&
                  list.first_slot[lane] == params.kv_heads * expected.held[lane],
              "lane " + std::to_string(lane) + " takes " + std::to_string(list.split_count[lane]) + " splits, not " +
                  std::to_string(expected.splits[lane]) + ": " + what);
    for (uint32_t place = 0; place < expected.places.size(); ++place)
      require(expected.places[place] == test::ListedSplits::Place{list.sequence[place], list.part[place], list.index[place]},
              "the device lists other splits than every part's first, then its second: " + what);
    if (index >= pinned && index < real)
      require(std::ranges::all_of(std::span(list.split_count).first(params.lanes),
                                  [&](uint32_t splits) { return splits == picks[index - pinned].splits; }),
              "the device's pick changed to " + std::to_string(list.split_count[0]) + " splits from " +
                  std::to_string(picks[index - pinned].splits) + ": " + what);
  }
  std::cout << "listed splits: " << real << " steps of the plans' and " << steps.size() - real
            << " of hostile inputs as the host lists them PASS\n";
}

// Every input of each step, as the engine compiles it, with fast math.
void checkNvfp4Codec(metal::MetalBackend &backend) {
  namespace nvfp4 = test::nvfp4;
  constexpr uint32_t kValues = 65536, kScales = 126;
  const metal::MetalBuffer values = allocate(backend, kValues * sizeof(uint16_t)),
                           scales = allocate(backend, kValues), codes = allocate(backend, uint64_t{kValues} * kScales),
                           expanded = allocate(backend, 128 * 16 * sizeof(uint16_t));
  auto *bits = static_cast<uint16_t *>(values.contents());
  for (uint32_t value = 0; value < kValues; ++value) bits[value] = uint16_t(value);
  metal::CommandGraph graph;
  graph.add("test_nvfp4_scale", {values, scales}, {kValues * 16 / 256, 1, 1}, {256, 1, 1});
  graph.add("test_nvfp4_code", {codes}, {kValues / 256, kScales, 1}, {256, 1, 1});
  graph.add("test_nvfp4_expand", {expanded}, {1, 1, 1}, {128, 1, 1});
  (void)backend.submitCommandAsync(graph.dispatches()).wait();
  const auto *scaleBytes = static_cast<const uint8_t *>(scales.contents());
  for (uint32_t value = 0; value < kValues; ++value) {
    const float x = bf16ToFloat(uint16_t(value));
    const uint8_t expected = std::isfinite(x) ? nvfp4::scaleByte(std::abs(x)) : nvfp4::kNanScale;
    require(scaleBytes[value] == expected, "NVFP4 scale of a block's largest magnitude, BF16 " + std::to_string(value) +
                                               ", is " + std::to_string(scaleBytes[value]) + ", not " +
                                               std::to_string(expected));
  }
  const auto *codeBytes = static_cast<const uint8_t *>(codes.contents());
  for (uint32_t scale = 1; scale <= kScales; ++scale)
    for (uint32_t value = 0; value < kValues; ++value) {
      const float x = bf16ToFloat(uint16_t(value));
      if (!std::isfinite(x)) continue;
      require(codeBytes[uint64_t{scale - 1} * kValues + value] == nvfp4::code(x, uint8_t(scale)),
              "NVFP4 code of BF16 " + std::to_string(value) + " at scale byte " + std::to_string(scale) + " is " +
                  std::to_string(codeBytes[uint64_t{scale - 1} * kValues + value]) + ", not the nearest magnitude's " +
                  std::to_string(nvfp4::code(x, uint8_t(scale))));
    }
  const auto *read = static_cast<const uint16_t *>(expanded.contents());
  for (uint32_t scale = 0; scale < 128; ++scale)
    for (uint32_t code = 0; code < 16; ++code) {
      const double expected = nvfp4::valueOf(uint8_t(code), uint8_t(scale));
      const uint16_t actual = read[scale * 16 + code];
      require(std::isnan(expected) ? std::isnan(bf16ToFloat(actual))
                                   : bf16ToFloat(actual) == expected && std::signbit(bf16ToFloat(actual)) == bool(code & 8),
              "NVFP4 read of code " + std::to_string(code) + " at scale byte " + std::to_string(scale) +
                  " is not its exact value");
    }
  std::cout << "NVFP4 codec: every block maximum's scale, every value's code at every scale, every code's read "
               "PASS\n";
}

// Blocks of midpoints, clipped, subnormal, zero, negative and non-finite values, whose codes are unspecified.
void checkNvfp4Store(metal::MetalBackend &backend, uint32_t queryHeads, kv::Layout layout) {
  namespace nvfp4 = test::nvfp4;
  const std::array lanes{Lane{33, 31, 0}, Lane{8, 100, 1}, Lane{40, 0, 2}};
  auto data = makeCase(backend, queryHeads, layout, lanes);
  std::mt19937 random(97);
  const auto bf16 = [](float value) { return bf16ToFloat(floatToBf16(value)); };
  const auto uniform = [&](float most) {
    return bf16(most * (float(random() % 2001) / 1000.0f - 1.0f));
  };
  uint32_t block = 0;
  const auto fill = [&](std::span<float> row) {
    for (size_t first = 0; first < row.size(); first += nvfp4::kBlock, ++block) {
      const std::span<float> values = row.subspan(first, nvfp4::kBlock);
      const double scale = nvfp4::scaleOf(uint8_t(1 + block / 8 % 126));
      switch (block % 8) {
      case 0:
        for (float &value : values) value = uniform(std::ldexp(1.0f, int(block / 8 % 48) - 30));
        break;
      case 1:
        for (float &value : values) value = uniform(float(6 * scale));
        values[block / 8 % nvfp4::kBlock] = float(block / 8 % 2 ? -6 * scale : 6 * scale);
        break;
      case 2: {
        constexpr std::array midpoints{0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0};
        values[0] = float(6 * scale);
        for (uint32_t m = 0; m < midpoints.size(); ++m) {
          const float at = float(midpoints[m] * scale);
          const uint16_t bits = floatToBf16(at);
          values[1 + m] = at;
          values[8 + m] = bf16ToFloat(uint16_t(m % 2 ? bits + 1 : bits - 1));
        }
        values[15] = float(-midpoints[block / 8 % midpoints.size()] * scale);
        break;
      }
      case 3:
        for (float &value : values) value = block / 8 % 2 ? 0.0f : uniform(0x1p-10f);
        break;
      case 4:
        for (float &value : values) value = uniform(block / 8 % 2 ? 70000.0f : 5000.0f);
        break;
      case 5:
        for (uint32_t d = 0; d < nvfp4::kBlock; ++d) values[d] = d % 2 ? -0.0f : -0x1p-20f;
        values[3] = 1.0f;
        break;
      case 6:
        for (float &value : values) value = uniform(4.0f);
        values[block / 8 % nvfp4::kBlock] = std::numeric_limits<float>::quiet_NaN();
        break;
      default:
        for (float &value : values) value = uniform(4.0f);
        values[block / 8 % nvfp4::kBlock] = block / 8 % 2 ? -std::numeric_limits<float>::infinity()
                                                         : std::numeric_limits<float>::infinity();
      }
    }
  };
  auto *keys = static_cast<uint16_t *>(data.keys.contents());
  auto *values = static_cast<uint16_t *>(data.values.contents());
  std::vector<std::vector<std::byte>> expected;
  for (uint32_t extent = 0; extent < data.pool.extentCount(); ++extent)
    expected.emplace_back(data.pool.bytes(extent).begin(), data.pool.bytes(extent).end());
  const auto in = [&](const std::byte *at, uint32_t page) {
    const uint32_t extent = page / data.pool.extentPages();
    return expected[extent].data() + (at - data.pool.bytes(extent).data());
  };
  std::vector<std::pair<std::byte *, uint32_t>> unspecified;
  for (uint32_t lane = 0; lane < data.lanes; ++lane)
    for (uint32_t row = 0; row < data.rows[lane]; ++row)
      for (uint32_t head = 0; head < layout.kvHeads; ++head)
        for (const uint32_t tensor : {SPLASH_KV_KEYS, SPLASH_KV_VALUES}) {
          std::array<float, 256> staged{};
          fill(staged);
          for (uint32_t d = 0; d < 256; ++d) {
            const uint16_t bits = floatToBf16(staged[d]);
            if (tensor == SPLASH_KV_KEYS) keys[data.keyIndex(lane, head, row, d)] = bits;
            else values[data.valueIndex(lane, head, row, d)] = bits;
            staged[d] = bf16ToFloat(bits);
          }
          const uint32_t token = data.stores[lane].committed_tokens + row, page = data.page(lane, token);
          std::array<uint8_t, 128> codes{};
          std::array<uint8_t, 16> scales{};
          nvfp4::storeRow(staged, codes.data(), scales.data());
          std::byte *codeRow = data.pool.row<std::byte>(kLayer, tensor, page, head, token % 32);
          std::byte *scaleRow = data.pool.row<std::byte>(kLayer, tensor + 1, page, head, token % 32);
          for (uint32_t byte = 0; byte < codes.size(); ++byte) {
            *in(codeRow + byte, page) = std::byte(codes[byte]);
            if (scales[byte / 8] == nvfp4::kNanScale) unspecified.emplace_back(codeRow + byte, page);
          }
          for (uint32_t byte = 0; byte < scales.size(); ++byte) *in(scaleRow + byte, page) = std::byte(scales[byte]);
        }
  metal::CommandGraph graph;
  addStore(graph, data);
  (void)backend.submitCommandAsync(graph.dispatches()).wait();
  for (const auto [at, page] : unspecified) *in(at, page) = *at;
  for (uint32_t extent = 0; extent < data.pool.extentCount(); ++extent)
    require(std::ranges::equal(data.pool.bytes(extent), expected[extent]),
            "the NVFP4 store differs from the reference's bytes, or changed a byte outside its rows");
  std::cout << "NVFP4 store: " << block << " blocks of random, every scale, midpoints +-1 ulp, tiny, zero, clipped, "
            << "signed-zero and non-finite values PASS\n";
}

void checkNvfp4MatchesBf16(metal::MetalBackend &backend, uint32_t heads, kv::Layout layout) {
  kv::Layout bf16Layout = layout;
  bf16Layout.format = kv::Format::BFloat16;
  const auto same = [&](std::span<const Lane> lanes, bool masks, const Run &how) {
    auto nvfp4 = makeCase(backend, heads, layout, lanes);
    auto bf16 = makeCase(backend, heads, bf16Layout, lanes, false, Values::Nvfp4RoundTrip);
    if (masks) {
      setQsaMasks(nvfp4);
      setQsaMasks(bf16);
    }
    require(run(backend, nvfp4, how) == run(backend, bf16, how),
            "NVFP4 attention differs from BF16's over the values its pages hold");
  };
  const std::array chunk{Lane{300, 1000, 0}}, masked{Lane{77, 6145, 0}};
  same(chunk, false, {});
  same(masked, true, {});
  same(masked, true, {.lastTiles = true});
  same(lanesOf(3, kLaneRows, 1023), true, {});
  same(lanesOf(4, kLaneRows, 4093), false, {});
  std::cout << "NVFP4 attention: bit for bit BF16's over the values its pages hold PASS\n";
}

void checkKernels(metal::MetalBackend &backend) {
  checkListedSplits(backend);
  checkBf16StoreEdges(backend);
  checkNvfp4Codec(backend);
  for (const Geometry geometry : kGeometries)
    for (const kv::Format format : test::familyKvFormats(geometry))
      if (format == kv::Format::Nvfp4) {
        checkNvfp4Store(backend, geometry.queryHeads, geometry.layout(format));
        checkNvfp4MatchesBf16(backend, geometry.queryHeads, geometry.layout(format));
      }
  std::set<std::tuple<uint32_t, uint32_t, bool, kv::Format, bool>> checked;
  model::forEachFamily([&](const auto &family) {
    // Hy4-flash's commit writes the accepted latent rows again instead.
    if (family.kvLayout().sharedKeyValue) return;
    const bool relative = !family.relativeAttention().empty();
    if (!relative && !test::attendsPages(family)) return;
    for (const kv::FormatFacts &facts : kv::kFormatFacts) {
      if (!(family.kvFormats & kv::formatBit(facts.format))) continue;
      const kv::Layout layout = test::attentionGeometry(family).layout(facts.format);
      if (checked.emplace(layout.kvHeads, layout.headDimension, layout.valuesTokenMajor, layout.format, relative).second)
        checkPathCommit(backend, layout, relative);
    }
  });
  ropeExtents(backend);
  ropeRangeMatchesPositions(backend);
  ropeTargetScaling(backend);
  for (const Geometry geometry : kGeometries)
    bufferExtents(backend, geometry.queryHeads, geometry.layout(kv::Format::Int8));
  attentionBlocks(backend);
  stageEncoding(backend);
  blockListsMatchMasks(backend);
  const std::array lanes{ops::PagedAttention::chunkParams(0, 8, 1), ops::PagedAttention::chunkParams(9, 8, 1),
                         ops::PagedAttention::chunkParams(31, 8, 2)};
  const std::array chunk{ops::PagedAttention::chunkParams(100, 37, 5)};
  const std::array mixed{ops::PagedAttention::chunkParams(0, 5, 1), ops::PagedAttention::chunkParams(3, 13, 1),
                         ops::PagedAttention::chunkParams(40, 8, 2)};
  const std::array capped{
      ops::PagedAttention::chunkParams(0, 16, 1),    ops::PagedAttention::chunkParams(9, 16, 1),
      ops::PagedAttention::chunkParams(31, 16, 2),   ops::PagedAttention::chunkParams(70, 16, 3),
      ops::PagedAttention::chunkParams(100, 16, 4),  ops::PagedAttention::chunkParams(255, 16, 9),
      ops::PagedAttention::chunkParams(500, 16, 17), ops::PagedAttention::chunkParams(1023, 16, 33)};
  constexpr std::array<uint32_t, capped.size()> cappedRows{1, 16, 9, 3, 12, 2, 16, 7};
  for (const Geometry geometry : kGeometries)
    for (const kv::Format format : formatsOf(geometry))
      for (bool float32 : splash::test::familyNorms(geometry)) {
        if (!geometry.layout(format).valid()) continue;
        for (const std::span<const kv::ChunkedPrefillParams> sequences :
             {std::span<const kv::ChunkedPrefillParams>(lanes), std::span<const kv::ChunkedPrefillParams>(chunk),
              std::span<const kv::ChunkedPrefillParams>(mixed)})
          checkProjection(backend, geometry.queryHeads, geometry.layout(format), float32, sequences);
        checkProjection(backend, geometry.queryHeads, geometry.layout(format), float32, capped, cappedRows);
      }
}

// Three steps of a split whose key scales grow from zero. In most heads the second step's weights overflow fp32 while
// its value scales are all zero, and must still raise the reference.
void checkZeroValueScales(metal::MetalBackend &backend, uint32_t heads, kv::Layout layout) {
  constexpr uint32_t kStepPages = 8;
  auto data = makeCase(backend, heads, layout, std::array{Lane{1, 3 * kStepPages * kv::kPageTokens, 0}});
  std::fill_n(static_cast<uint16_t *>(data.queries.contents()), data.queries.sizeBytes() / 2, floatToBf16(1.0f));
  const uint32_t scales = layout.kvHeads * kv::kPageTokens;
  for (uint32_t page = 0; page < 3 * kStepPages; ++page) {
    const uint32_t id = data.pages[0][page], step = page / kStepPages;
    std::fill_n(data.pool.slab<float>(kLayer, SPLASH_KV_KEY_SCALES, id), scales, float(step));
    if (step == 1) std::fill_n(data.pool.slab<float>(kLayer, SPLASH_KV_VALUE_SCALES, id), scales, 0.0f);
  }
  for (const ops::Int8Activations int8 : {kInt8, kBf16})
    checkReference(data, run(backend, data, {.int8 = int8, .whole = true, .passPages = 0}), true);
}

void checkGeometry(metal::MetalBackend &backend, const Geometry &geometry, kv::Format format) {
  const uint32_t heads = geometry.queryHeads;
  const kv::Layout layout = geometry.layout(format);
  for (const auto [history, rows] : std::array<std::array<uint32_t, 2>, 10>{
           {{0, 1}, {33, 7}, {255, 17}, {1023, 8}, {0, 2048}, {4093, 1057}, {16383, 257}, {100, 77}, {8064, 130},
            {6145, 2048}}})
    if (!sampled(format) || history == 4093 || (history == 1023 && !briefly(format)))
      checkPrefill(backend, heads, layout, history, rows);
  // In tiles, chunks take no passes.
  if (!selectsBlocks(layout))
    for (const ops::Int8Activations int8 : {kInt8, kBf16})
      if (int8 == kBf16 || format == kv::Format::Int8 || kv::rotated(format)) checkPasses(backend, heads, layout, int8);
  if (!selectsBlocks(layout) && format == kv::Format::Int8) checkZeroValueScales(backend, heads, layout);
  for (const std::vector<Lane> &lanesOfTails :
       {std::vector<Lane>{{1, 0, 0}}, std::vector<Lane>{{17, 255, 0}}, std::vector<Lane>{{1057, 4093, 0}},
        std::vector<Lane>{{256, 16383, 0}}, std::vector<Lane>{{2048, 6145, 0}},
        std::vector<Lane>{{13, 4093, 0}, {1, 0, 1}, {40, 1023, 2}, {77, 6145, 3}, {5, 300, 4}, {32, 31, 5},
                          {2, 2047, 6}, {9, 64, 7}}})
    if (!sampled(format) || lanesOfTails.size() > 1)
      checkLastTiles(backend, heads, layout, lanesOfTails);
  for (const uint32_t lanes : test::checkedLanes(SPLASH_MAXIMUM_BATCH_WIDTH)) {
    if (sampled(format) && lanes != SPLASH_MAXIMUM_BATCH_WIDTH) continue;
    if (!sampled(format)) checkLanes(backend, heads, layout, 0, lanes);
    checkLanes(backend, heads, layout, 1023, lanes);
  }
  if (!briefly(format)) {
    checkLanes(backend, heads, layout, 16384, 2);
    const std::array unevenLanes{Lane{kLaneRows, 16384, 0}, Lane{kLaneRows, 60, 1}, Lane{kLaneRows, 1023, 2}};
    auto uneven = makeCase(backend, heads, layout, unevenLanes);
    checkReference(uneven, run(backend, uneven, {.step = ops::StepKind::Decode, .testBounds = true}));
    checkMixed(backend, heads, layout);
  }
  for (const ops::StepKind step : {ops::StepKind::Prefill, ops::StepKind::Decode}) {
    if (!sampled(format)) checkPackedLanes(backend, heads, layout, step);
    if (format == kv::Format::Int8) checkPackedGate(backend, heads, layout, step);
  }
  if (!selectsBlocks(layout) && !kv::rotated(format) && heads / layout.kvHeads % 8 == 0 &&
      backend.capabilities().gpuClass() != GpuClass::Apple9)
    checkPackedLanes(backend, heads, layout, ops::StepKind::Decode, true);
  if (selectsBlocks(layout)) {
    // A chunk with a short last tile, that tile alone, and lanes of their own histories.
    const std::array chunkLane{Lane{77, 6145, 0}};
    auto prefill = makeCase(backend, heads, layout, chunkLane);
    setQsaMasks(prefill);
    for (const ops::Int8Activations int8 : {kInt8, kBf16}) {
      checkReference(prefill, run(backend, prefill, {.int8 = int8}));
      checkLastTiles(backend, heads, layout, chunkLane, true, int8);
      checkLateRows(backend, heads, layout, int8);
    }
    auto lanesCase = makeCase(backend, heads, layout, lanesOf(3, kLaneRows, 1023));
    setQsaMasks(lanesCase);
    checkReference(lanesCase, run(backend, lanesCase));
    std::cout << "paged sparse attention: format=" << kv::formatName(format) << " PASS\n";
    checkLocations(backend, heads, layout);
  }
  for (const auto [history, rows] : std::array<std::array<uint32_t, 2>, 2>{{{6145, 77}, {4096, 130}}}) {
    if (sampled(format) && history != 6145) continue;
    checkStagedPrefill(backend, heads, layout, history, rows, false);
    if (selectsBlocks(layout)) checkStagedPrefill(backend, heads, layout, history, rows, true);
  }
}

// Such as 24x4-dense-int8.
std::string sectionOf(const Geometry &geometry, kv::Format format) {
  return std::to_string(geometry.queryHeads) + "x" + std::to_string(geometry.kvHeads) +
         (selectsBlocks(geometry.layout(format)) ? "-sparse-" : "-dense-") + std::string(kv::formatName(format));
}

// Without a library the plans alone; with one the kernels too, or one SECTION of them. --long: histories past 128K.
// --all-formats: every rotated format on every geometry (formatsOf).
int main(int argc, char **argv) {
  try {
    std::vector<std::string_view> options(argv + std::min(argc, 2), argv + argc);
    const auto option = [&](std::string_view name) {
      const auto at = std::find(options.begin(), options.end(), name);
      if (at == options.end()) return false;
      options.erase(at);
      return true;
    };
    const bool long_ = option("--long");
    allFormats = option("--all-formats");
    require(options.size() <= 1 && !(long_ && !options.empty()),
            "usage: paged-attention-plan [METALLIB [--long | SECTION] [--all-formats]]");
    for (const Geometry geometry : kGeometries)
      for (const kv::Format format : test::familyKvFormats(geometry)) {
        const kv::Layout layout = geometry.layout(format);
        checkSplitRule(geometry.queryHeads, layout);
        checkChunkPlan(geometry.queryHeads, layout);
        checkGrouping(geometry.queryHeads, layout);
        checkInt8Queries(geometry.queryHeads, geometry.layout(format));
        checkStepSplits(geometry.queryHeads, geometry.layout(format));
      }
    for (const Geometry &geometry : kGeometries)
      if (!selectsBlocks(geometry.layout(kv::Format::Int8)) && geometry.queryHeads / geometry.kvHeads % 8 == 0)
        checkLaneParts(geometry);
    checkStepLaw();
    if (argc == 1) {
      std::cout << "paged attention plans: CPU PASS\n";
      return 0;
    }
    metal::MetalBackend backend(argv[1]);
    const std::string_view section = options.empty() ? "" : options.front();
    bool ran = false;
    const auto runs = [&](std::string_view name) {
      const bool chosen = section.empty() || section == name;
      ran = ran || chosen;
      return chosen;
    };
    if (runs("kernels")) checkKernels(backend);
    if (long_) {
      for (const Geometry geometry : kGeometries)
        for (const kv::Format format : formatsOf(geometry))
          for (uint32_t history : {131072U, 260096U}) {
            const kv::Layout layout = geometry.layout(format);
            if (!layout.valid()) continue;
            const std::array lane{Lane{2048, history, 0}};
            auto chunkCase = makeCase(backend, geometry.queryHeads, layout, lane);
            checkReference(chunkCase, run(backend, chunkCase, {.testBounds = true}));
            auto lanesCase = makeCase(backend, geometry.queryHeads, layout, lanesOf(4, kLaneRows, history));
            checkReference(lanesCase, run(backend, lanesCase, {.step = ops::StepKind::Decode, .testBounds = true}));
            std::cout << "long attention: format=" << kv::formatName(format) << " q=" << geometry.queryHeads
                      << " kv=" << geometry.kvHeads << " history=" << history << " PASS\n"
                      << std::flush;
          }
      std::cout << "long paged attention plans: PASS\n";
      return 0;
    }
    for (const Geometry geometry : kGeometries)
      for (const kv::Format format : formatsOf(geometry))
        if (geometry.layout(format).valid() && runs(sectionOf(geometry, format))) checkGeometry(backend, geometry, format);
    require(ran, "paged-attention-plan has no section " + std::string(section));
    std::cout << "paged attention plans: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << "paged attention plans: FAIL: " << error.what() << '\n';
    return 1;
  }
}

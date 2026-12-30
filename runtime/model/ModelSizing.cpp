#include "model/ModelSizing.hpp"

#include "model/DraftCheckpoint.hpp"
#include "model/ExpertStore.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/LoraAdapter.hpp"
#include "model/ModelFactory.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/VisionLoader.hpp"

#include <span>
#include <vector>

namespace splash::model {
namespace {

// The prompt whose table rows an automatic row cache holds.
constexpr uint64_t kTableShareTokens = 128 * 1024;

uint64_t loadedBytes(std::span<const gguf::Image> images) {
  uint64_t bytes = 0;
  for (const gguf::Image &image : images)
    bytes += gguf::loadedBytes(image);
  return bytes;
}

// What a target's weights take with every part `streams` lets stream, and what each such part adds where it loads.
template <class Layout, class Plan>
StreamableWeights targetWeights(const Layout &layout, const Plan &plan, gguf::PlanOptions streams,
                                uint32_t layerImages, uint32_t firstMoeLayer) {
  streams.streamExperts = streams.streamExperts && layout.ffnKind == QwenFfnKind::SparseMoe;
  StreamableWeights result;
  std::vector<gguf::Image> streamed;
  try {
    streamed = plan(streams);
  } catch (const GgufError &error) {
    if (!streams.streamTable)
      throw;
    // A table that cannot stream loads with the weights; any other failure recurs in the plan without it.
    result.tableRefusal = error.what();
    streams.streamTable = false;
    streamed = plan(streams);
  }
  result.loadedBytes = loadedBytes(streamed);
  for (const gguf::Image &image : streamed)
    if (image.streamedRows) {
      result.tableBytes =
          loadedBytes(plan({.streamExperts = streams.streamExperts, .weights = streams.weights})) - result.loadedBytes;
      const SparseRowStoreOptions rows = streamedTableRows(layout);
      const uint32_t rowBytes = image.streamedRows->rowBytes;
      result.tableRowBytes = rowBytes;
      const uint64_t working = SparseRowStore::workingBytes(rowBytes, rows.prefetchRows, rows.stageRows);
      // The cache keeps every prefetched row until its stage and holds at least one row.
      result.tableMinimumBytes = working + SparseRowStore::cacheBytesFor(std::max(rows.prefetchRows, 1U), rowBytes);
      // A stage takes ids for stageRows from a prefill chunk. The share reserves the same token count for every family
      // chunk.
      result.tableShareBytes =
          working + SparseRowStore::cacheBytesFor(
                        kTableShareTokens / familySplitPrefillRows(layout) * rows.stageRows, rowBytes);
    }
  if (streams.streamExperts) {
    result.expertBytes =
        loadedBytes(plan({.streamTable = result.tableBytes != 0, .weights = streams.weights})) - result.loadedBytes +
        residentExpertSlotsBytes(layout.experts);
    StreamedBlocks blocks;
    blocks.blocks = gguf::streamedExperts(
        std::span(streamed).subspan(firstMoeLayer, layerImages - firstMoeLayer));
    result.expertMinimumBytes = ExpertStore::minimumBytes(blocks, layout.moeBlockShape());
    result.expertWholeStoreBytes = ExpertStore::wholeBytes(blocks, layout.moeBlockShape());
  }
  return result;
}

} // namespace

StreamableWeights streamableWeights(const std::filesystem::path &root, const ModelDescriptor &descriptor,
                                    gguf::PlanOptions streams) {
  StreamableWeights result = std::visit(
      [&](const auto &layout) {
        const std::filesystem::path directory = root / "target";
        if (descriptor.targetSource == TargetSource::Gguf) {
          const OpenGguf target(findTargetGgufs(directory));
          const GgufTargetPlan plan = ggufTargetPlan(layout);
          return targetWeights(
              layout,
              [&](gguf::PlanOptions options) { return plan.images(target.file(), readingValues(options)); },
              streams, plan.layerImages, plan.firstMoeLayer);
        }
        const SafetensorsCheckpoint checkpoint(directory, SourceContents::Files, &descriptor.oqh);
        const SafetensorsTargetPlan plan = safetensorsTargetPlan(layout, descriptor.integerSchemes);
        return targetWeights(
            layout,
            [&](gguf::PlanOptions options) { return plan.images(checkpoint, readingValues(options)).images; },
            streams, plan.layerImages, plan.firstMoeLayer);
      },
      descriptor.target);
  result.draftBytes = draftImageBytes(root / "draft", descriptor.draft);
  result.loadedBytes += result.draftBytes;
  if (descriptor.loopAdapter)
    result.loadedBytes += qwen4LoopImageBytes(*descriptor.loopAdapter, std::get<Qwen4ExpLayout>(descriptor.target));
  if (descriptor.lora)
    result.loadedBytes += loraAdapterBytes(
        root / "lora", *descriptor.lora,
        std::visit([](const auto &layout) { return loraTargetShapes(layout); }, descriptor.target));
  // The image uses the source's stored format: Inkling mmproj Q8_0 projections use 329 MiB versus 610 MiB for BF16. A
  // streamed tower retains no image between loads.
  if (const auto vision = planVisionLoader(root, descriptor); vision && !vision->stream())
    result.loadedBytes += vision->image().bytes;
  return result;
}

} // namespace splash::model

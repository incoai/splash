#include "model/ModelSizing.hpp"

#include "model/DraftCheckpoint.hpp"
#include "model/ExpertStore.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/ModelFactory.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/VisionLoader.hpp"
#include "model/WeightSource.hpp"

#include <span>
#include <type_traits>
#include <vector>

namespace splash::model {
namespace {

// The prompt whose table rows an automatic row cache holds, every id its
// stages read: a cache hits only rows read before, and a 128K-token prompt
// reads about 1.1M distinct rows of its 2M ids. A larger cache hits no more
// often (Qwen3.8-Flash-Next, 256 MiB to 2 GiB), while each GiB more in the
// expert store makes a 24 GB Mac decode 11-23% faster: the rest goes to the
// experts.
constexpr uint64_t kTableShareTokens = 128 * 1024;

// The stores of a streamed table of rows of `rowBytes`: its smallest, and
// the share an automatic row cache takes at most.
void sizeTableStores(StreamableWeights &weights, uint64_t rowBytes, const SparseRowStoreOptions &rows) {
  const uint64_t working = SparseRowStore::workingBytes(rowBytes, rows.prefetchRows, rows.stageRows);
  weights.tableMinimumBytes = working + SparseRowStore::cacheBytesFor(1, rowBytes);
  // A stage takes a prefill chunk's ids (SparseRowStoreOptions::stageRows).
  weights.tableShareBytes =
      working + SparseRowStore::cacheBytesFor(kTableShareTokens / ExecutionLimits::prefillTokenBudget * rows.stageRows,
                                              rowBytes);
}

uint64_t loadedBytes(std::span<const gguf::Image> images) {
  uint64_t bytes = 0;
  for (const gguf::Image &image : images)
    bytes += gguf::loadedBytes(image);
  return bytes;
}

// What a target of `layout` whose images `plan` plans for what streams
// takes, while their sources are open: what loads while every part `streams`
// lets stream does, and what each such part adds where it loads instead,
// the routed experts' slot table with them. Its images begin with
// `layerImages` layer images, the first MoE layer's `firstMoeLayer`.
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
    // A table that cannot stream loads with the weights; whatever else
    // failed, the plan without it fails again.
    result.tableRefusal = error.what();
    streams.streamTable = false;
    streamed = plan(streams);
  }
  result.loadedBytes = loadedBytes(streamed);
  for (const gguf::Image &image : streamed)
    if (image.streamedRows) {
      result.tableBytes =
          loadedBytes(plan({.streamExperts = streams.streamExperts, .weights = streams.weights})) - result.loadedBytes;
      result.tableRowBytes = image.streamedRows->rowBytes;
      sizeTableStores(result, image.streamedRows->rowBytes, streamedTableRows(layout));
    }
  if (streams.streamExperts) {
    result.expertBytes =
        loadedBytes(plan({.streamTable = result.tableBytes != 0, .weights = streams.weights})) - result.loadedBytes +
        residentExpertSlotsBytes(layout.experts);
    StreamedBlocks blocks;
    blocks.blocks = gguf::streamedExperts(
        std::span(streamed).subspan(firstMoeLayer, layerImages - firstMoeLayer));
    result.expertMinimumBytes = ExpertStore::minimumBytes(blocks, layout.moeBlockShape());
  }
  return result;
}

// Hy4's Engram tables, in its target GGUF (hy4EngramTable): a table that
// only streams, through a row cache, or, where `streams` leaves it to load,
// loads whole. The hash's buffers, from the metadata, load with the weights.
void addEngramTables(StreamableWeights &weights, const GgufFile &target, const Hy4Layout &layout, bool streams) {
  if (streams) weights.loadedBytes += hy4EngramHashBytes(layout);
  weights.tableStreamsOnly = true;
  const SparseRowTable table = hy4EngramTable(target, layout.hy4).table;
  const uint64_t bytes = table.rows * table.rowBytes;
  if (streams) {
    weights.tableBytes = bytes;
    weights.tableRowBytes = table.rowBytes;
    sizeTableStores(weights, table.rowBytes, streamedTableRows(layout));
  } else {
    weights.loadedBytes += bytes;
  }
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
          StreamableWeights weights = targetWeights(
              layout,
              [&](gguf::PlanOptions options) { return plan.images(target.file(), readingValues(options)); },
              streams, plan.layerImages, plan.firstMoeLayer);
          if constexpr (std::is_same_v<std::decay_t<decltype(layout)>, Hy4Layout>) {
            addEngramTables(weights, target.file(), layout, streams.streamTable);
            if (layout.hy4.mtpEnabled) {
              const std::optional<OpenGguf> source = layout.hy4.mtpExternal
                  ? std::optional<OpenGguf>(std::in_place, findTargetGgufs(root / Hy4MtpSource::directory))
                  : std::nullopt;
              const auto images =
                  gguf::planHy4MtpImages((source ? *source : target).file(), Hy4MtpSource::layout(layout),
                                         readingValues({.weights = streams.weights}));
              // Loaded only where the routed experts load with their layers
              // (loadModel): among those.
              (streams.streamExperts ? weights.expertBytes : weights.loadedBytes) +=
                  gguf::loadedBytes(images.front()) + residentExpertSlotsBytes(layout.experts);
            }
            if (layout.hy4.dflyEnabled) {
              const OpenGguf dfly(std::vector<std::filesystem::path>{root / Hy4DflyLayout::directory / Hy4DflyLayout::fileName});
              for (const auto &image : gguf::planHy4DflyImages(dfly.file(), layout, readingValues({.weights = streams.weights})))
                weights.loadedBytes += gguf::loadedBytes(image);
            }
          }
          return weights;
        }
        const SafetensorsCheckpoint checkpoint(directory);
        const SafetensorsTargetPlan plan = safetensorsTargetPlan(layout);
        return targetWeights(
            layout,
            [&](gguf::PlanOptions options) { return plan.images(checkpoint, readingValues(options)).images; },
            streams, plan.layerImages, plan.firstMoeLayer);
      },
      descriptor.target);
  if (descriptor.draft.dflash()) result.loadedBytes += draftImageBytes(root / "draft", descriptor.draft);
  if (descriptor.loopAdapter)
    result.loadedBytes += qwen4LoopImageBytes(*descriptor.loopAdapter, std::get<Qwen4ExpLayout>(descriptor.target));
  // The tower's image as its source writes it: an Inkling mmproj's Q8_0
  // projections make its image 329 MiB against the BF16 one's 610.
  if (const auto vision = planVisionLoader(root, descriptor)) result.loadedBytes += vision->image().bytes;
  return result;
}

} // namespace splash::model

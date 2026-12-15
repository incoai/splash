#include "model/ModelSizing.hpp"

#include "model/DraftCheckpoint.hpp"
#include "model/ExpertStore.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/Hy4Gguf.hpp"
#include "model/LoraAdapter.hpp"
#include "model/ModelFactory.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/VisionLoader.hpp"

#include <span>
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

// The parts a family's GGUF target loads beside its images: Hy4's Engram
// tables, MTP block and DFly2 draft (model/Hy4Gguf.hpp), none of another
// family's.
template <class Layout>
void addGgufParts(StreamableWeights &, const std::filesystem::path &, const GgufFile &, const Layout &,
                  gguf::PlanOptions) {}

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
          addGgufParts(weights, root, target.file(), layout, streams);
          return weights;
        }
        const SafetensorsCheckpoint checkpoint(directory, SourceContents::Files, &descriptor.oqh);
        const SafetensorsTargetPlan plan = safetensorsTargetPlan(layout, descriptor.integerSchemes);
        return targetWeights(
            layout,
            [&](gguf::PlanOptions options) { return plan.images(checkpoint, readingValues(options)).images; },
            streams, plan.layerImages, plan.firstMoeLayer);
      },
      descriptor.target);
  if (descriptor.draft.dflash()) result.loadedBytes += draftImageBytes(root / "draft", descriptor.draft);
  if (descriptor.loopAdapter)
    result.loadedBytes += qwen4LoopImageBytes(*descriptor.loopAdapter, std::get<Qwen4ExpLayout>(descriptor.target));
  if (descriptor.lora)
    result.loadedBytes += loraAdapterBytes(
        root / "lora", *descriptor.lora,
        std::visit([](const auto &layout) { return loraTargetShapes(layout); }, descriptor.target));
  // The tower's image as its source writes it: an Inkling mmproj's Q8_0
  // projections make its image 329 MiB against the BF16 one's 610.
  if (const auto vision = planVisionLoader(root, descriptor)) result.loadedBytes += vision->image().bytes;
  return result;
}

void sizeTableStores(StreamableWeights &weights, uint64_t rowBytes, const SparseRowStoreOptions &rows) {
  const uint64_t working = SparseRowStore::workingBytes(rowBytes, rows.prefetchRows, rows.stageRows);
  weights.tableMinimumBytes = working + SparseRowStore::cacheBytesFor(1, rowBytes);
  // A stage takes a prefill chunk's ids (SparseRowStoreOptions::stageRows).
  weights.tableShareBytes =
      working + SparseRowStore::cacheBytesFor(kTableShareTokens / ExecutionLimits::prefillTokenBudget * rows.stageRows,
                                              rowBytes);
}

} // namespace splash::model

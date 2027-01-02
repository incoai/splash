#include "model/SafetensorsTarget.hpp"
#include "model/GgufPreparation.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/WeightSource.hpp"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <deque>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

// A streamed table's native rows in its image's order, as one file of rows back to back that
// SparseRowStore reads, through the file cache or not as TableFileCache asks.
class TableReader final : public RowReader {
public:
  TableReader(gguf::Repack table, uint64_t rowBytes, std::shared_ptr<const void> planned,
              const SafetensorsCheckpoint &checkpoint, TableFileCache fileCache)
      : table_(std::move(table)), planned_(std::move(planned)), checkpoint_(checkpoint), rowBytes_(rowBytes),
        planes_(fileCache == TableFileCache::Off ? nullptr : std::make_unique<Planes>(table_, fileCache)) {}
  WeightReads read(uint64_t offset, std::span<uint8_t> bytes) override {
    if (offset % rowBytes_ || bytes.size() % rowBytes_)
      throw SparseRowError("a streamed table is read by whole rows");
    const bool cached = planes_ && planes_->cached();
    const gguf::Repack &active = cached ? planes_->table : table_;
    if (active.format == GGUF_FMT_COUNT) {
      const gguf::TensorRows &src = active.sources.front();
      src.file->readData(src.offset + offset, bytes);
    } else {
      readRepackRows(active, offset / rowBytes_, bytes.size() / rowBytes_, bytes.data(), SourceRead::Blocks);
    }
    return cached ? WeightReads::Cached : WeightReads::Uncached;
  }
  void checkUnchanged() override { checkpoint_.checkUnchanged(); }
  [[nodiscard]] uint64_t size() const override { return table_.rows * rowBytes_; }
  [[nodiscard]] CachedSpans *cachedSpans() noexcept override {
    return planes_ && planes_->spans.bytes() ? &planes_->spans : nullptr;
  }

private:
  // The table on its shards opened again to read through the file cache; a shard that cannot be
  // opened so keeps its uncached reads.
  struct Planes final {
    Planes(const gguf::Repack &uncached, TableFileCache mode) : table(uncached), spans(reopen(), mode) {}
    [[nodiscard]] bool cached() { return spans.bytes() && spans.cached(); }
    std::vector<CachedSpans::Span> reopen();

    gguf::Repack table;
    std::vector<std::shared_ptr<const WeightSource>> sources;
    std::deque<SourceTensor> tensors;
    CachedSpans spans;
  };

  gguf::Repack table_;
  std::shared_ptr<const void> planned_; // holds the checkpoint
  const SafetensorsCheckpoint &checkpoint_;
  uint64_t rowBytes_;
  std::unique_ptr<Planes> planes_;
};

std::vector<CachedSpans::Span> TableReader::Planes::reopen() {
  std::map<const WeightSource *, const WeightSource *> reopened;
  std::set<std::pair<const WeightSource *, uint64_t>> seen;
  std::vector<CachedSpans::Span> spans;
  const auto cached = [&](const WeightSource *file) -> const WeightSource * {
    if (!file) return nullptr;
    const auto [entry, opened] = reopened.try_emplace(file, nullptr);
    if (opened)
      if (std::shared_ptr<const WeightSource> source = reopenWeightSource(*file, WeightReads::Cached))
        entry->second = sources.emplace_back(std::move(source)).get();
    return entry->second ? entry->second : file;
  };
  const auto span = [&](const WeightSource *file, uint64_t offset, uint64_t bytes) {
    if (seen.emplace(file, offset).second) spans.push_back({file, file->dataOffset() + offset, bytes});
  };
  const auto plane = [&](const SourceTensor *tensor) -> const SourceTensor * {
    if (!tensor || cached(tensor->file) == tensor->file) return tensor;
    SourceTensor &copy = tensors.emplace_back(*tensor);
    copy.file = cached(tensor->file);
    span(copy.file, copy.offset, copy.bytes);
    return &copy;
  };
  for (gguf::TensorRows &rows : table.sources) {
    for (const SourceTensor **tensor : {&rows.safetensors.codes, &rows.safetensors.scales, &rows.safetensors.biases})
      *tensor = plane(*tensor);
    // A table's rows as stored or its E4M3 values read from the tensor's file.
    if (rows.file && cached(rows.file) != rows.file) {
      rows.file = cached(rows.file);
      const uint64_t bytes = rows.fileRowBytes ? rows.fileRowBytes : rows.rowBytes;
      if (!rows.safetensors.codes)
        span(rows.file, rows.offset + rows.first * bytes, rows.rows * bytes);
    }
    // A scale the plan holds is not read.
    if (rows.scale.file && !rows.scale.value && cached(rows.scale.file) != rows.scale.file) {
      rows.scale.file = cached(rows.scale.file);
      span(rows.scale.file, rows.scale.offset, rows.scale.bytes);
    }
  }
  return spans;
}

} // namespace

SafetensorsTargetLoader::SafetensorsTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                                                 const std::filesystem::path &directory,
                                                 const SafetensorsTargetPlan &plan, SparseRowStoreOptions table,
                                                 ExpertStoreOptions experts, gguf::Float16Weights weights,
                                                 const OqhManifest &oqh)
    : SafetensorsTargetLoader(backend, images, std::make_shared<Planned>(directory, oqh), plan, std::move(table),
                              experts, weights) {}

SafetensorsTargetLoader::SafetensorsTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                                                 std::shared_ptr<Planned> planned, const SafetensorsTargetPlan &plan,
                                                 SparseRowStoreOptions table, ExpertStoreOptions experts,
                                                 gguf::Float16Weights weights)
    : TargetImages(backend, images, std::shared_ptr<std::vector<gguf::Image>>(planned, &planned->images),
                   [planned] { planned->checkpoint.checkUnchanged(); }, plan.layerImages,
                   std::move(table), experts, weights),
      planned_(std::move(planned)) {
  const gguf::PlanOptions options = readingValues(planOptions());
  SafetensorsTargetPlan::Images plannedImages = plan.images(planned_->checkpoint, options);
  planned_->images = std::move(plannedImages.images);
  float32Norms_ = plannedImages.float32Norms;
}

std::optional<TargetImages::StreamedTable> SafetensorsTargetLoader::streamTable() const {
  const gguf::Image *plan = tablePlan();
  if (!plan) return std::nullopt;
  const gguf::StreamedRows &rows = *plan->streamedRows;
  gguf::Repack table;
  table.format = rows.format;
  table.rows = rows.rows;
  table.columns = rows.columns;
  if (rows.exl3Embed) {
    table.sources.push_back(plan->copies.front().source);
  } else {
    for (const gguf::Copy &copy : plan->copies) table.sources.push_back(copy.source);
  }
  planned_->checkpoint.checkUnchanged();
  // Auto reads through the file cache only rows built from planes.
  const bool planes =
      std::ranges::all_of(table.sources, [](const gguf::TensorRows &rows) { return rows.safetensors.codes != nullptr; });
  const TableFileCache fileCache = tableFileCache(planes);
  metal::MetalBuffer exl3Signs;
  uint32_t exl3KBits = 0, exl3RowWords = 0;
  if (rows.exl3Embed) {
    const SourceTensor &signs = *rows.exl3Embed->signs;
    exl3Signs = backend().allocateBuffer(signs.bytes, metal::BufferStorage::Shared, "embed/exl3-signs");
    signs.read(0, {static_cast<uint8_t *>(exl3Signs.contents()), static_cast<size_t>(signs.bytes)});
    exl3KBits = rows.exl3Embed->kBits;
    exl3RowWords = rows.exl3Embed->rowWords;
  }
  return StreamedTable{
      std::make_shared<SparseRowStore>(
          SparseRowTable{rows.tensor, rows.rows, rows.rowBytes, 0},
          std::make_unique<TableReader>(std::move(table), rows.rowBytes, planned_, planned_->checkpoint, fileCache),
          tableOptions()),
      rows.format, tableRecord(*plan), std::move(exl3Signs), exl3KBits, exl3RowWords};
}

} // namespace splash::model

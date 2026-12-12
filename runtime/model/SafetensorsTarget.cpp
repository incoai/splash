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

// The native rows of a table that streams from a checkpoint, its shards'
// rows in order (the copies of its image), as one file of rows back to back
// that SparseRowStore reads: each read builds whole rows (readRepackRows)
// from their codes, scales and biases, or from E4M3 values and the table's
// scale, which the plan holds (gguf::TensorScale::value), or reads BF16 or
// F16 rows as stored, each piece read as the aligned blocks it lies in
// (SourceRead).
//
// With --ple-file-cache on or auto (SparseRowStoreOptions::fileCache), every
// piece of a row reads through the file cache (WeightReads::Cached) as the
// host allows (CachedSpans), on the shards opened again for it (Planes): an
// MLX row is three random reads, its codes, scales and biases ~40 MB apart in
// their own planes, where a GGUF row is one, and a row a previous process
// read is then a copy of its kept pages. A row read so counts as read through
// the file cache (SparseRowStats). A shard replaced at its path since the
// checkpoint opened it reads uncached (reopenWeightSource), as before. Off,
// every piece reads uncached, and nothing is opened again or sampled. Auto,
// the default, reads only an MLX checkpoint's table so (tableFileCacheOf),
// whose rows are built from the planes of its codes, scales and biases; a
// table of a release's 16-bit or E4M3 rows, a read of its values a row as a
// GGUF's is, reads as off (rowsFileCache).
class TableReader final : public RowReader {
public:
  TableReader(gguf::Repack table, std::shared_ptr<const void> planned, const SafetensorsCheckpoint &checkpoint,
              TableFileCache fileCache)
      : table_(std::move(table)), planned_(std::move(planned)), checkpoint_(checkpoint),
        rowBytes_(quant_stored_row_bytes(table_.format, table_.columns)),
        planes_(fileCache == TableFileCache::Off ? nullptr : std::make_unique<Planes>(table_, fileCache)) {}
  WeightReads read(uint64_t offset, std::span<uint8_t> bytes) override {
    if (offset % rowBytes_ || bytes.size() % rowBytes_)
      throw SparseRowError("a streamed table is read by whole rows");
    const bool cached = planes_ && planes_->cached();
    readRepackRows(cached ? planes_->table : table_, offset / rowBytes_, bytes.size() / rowBytes_, bytes.data(),
                   SourceRead::Blocks);
    return cached ? WeightReads::Cached : WeightReads::Uncached;
  }
  void checkUnchanged() override { checkpoint_.checkUnchanged(); }
  [[nodiscard]] uint64_t size() const override { return table_.rows * rowBytes_; }
  [[nodiscard]] CachedSpans *cachedSpans() noexcept override {
    return planes_ && planes_->spans.bytes() ? &planes_->spans : nullptr;
  }

private:
  // The table with its pieces on its shards opened again to read through the
  // file cache, and the spans they read; a shard that cannot be opened again
  // so keeps its uncached reads.
  struct Planes final {
    Planes(const gguf::Repack &uncached, TableFileCache mode) : table(uncached), spans(reopen(), mode) {}
    [[nodiscard]] bool cached() { return spans.bytes() && spans.cached(); }
    std::vector<CachedSpans::Span> reopen();

    gguf::Repack table;
    std::vector<std::shared_ptr<const WeightSource>> sources; // the shards opened again
    std::deque<SourceTensor> tensors;                         // the pieces read from them
    CachedSpans spans;
  };

  gguf::Repack table_;
  std::shared_ptr<const void> planned_; // holds the checkpoint
  const SafetensorsCheckpoint &checkpoint_;
  uint64_t rowBytes_;
  std::unique_ptr<Planes> planes_; // with --ple-file-cache on or auto
};

// How `table`'s rows read as --ple-file-cache's `mode` asks (TableReader):
// auto as off unless every row is built from a quantized tensor's planes.
TableFileCache rowsFileCache(const gguf::Repack &table, TableFileCache mode) {
  const bool planes =
      std::ranges::all_of(table.sources, [](const gguf::TensorRows &rows) { return rows.safetensors.codes != nullptr; });
  return mode == TableFileCache::Auto && !planes ? TableFileCache::Off : mode;
}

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
    for (const SourceTensor **tensor : {&rows.safetensors.codes, &rows.safetensors.scales, &rows.safetensors.biases,
                                        &rows.safetensors.bfloat16})
      *tensor = plane(*tensor);
    // A table's rows as stored or its E4M3 values read from the tensor's file.
    if (rows.file && cached(rows.file) != rows.file) {
      rows.file = cached(rows.file);
      const uint64_t bytes = rows.float8RowBytes ? rows.float8RowBytes : rows.rowBytes;
      if (!rows.safetensors.codes && !rows.safetensors.bfloat16)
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
                                                 ExpertStoreOptions experts, gguf::Float16Weights weights)
    : SafetensorsTargetLoader(backend, images, std::make_shared<Planned>(directory), plan, std::move(table),
                              experts, weights) {}

SafetensorsTargetLoader::SafetensorsTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                                                 std::shared_ptr<Planned> planned, const SafetensorsTargetPlan &plan,
                                                 SparseRowStoreOptions table, ExpertStoreOptions experts,
                                                 gguf::Float16Weights weights)
    : TargetImages(backend, images, std::shared_ptr<std::vector<gguf::Image>>(planned, &planned->images),
                   [planned] { planned->checkpoint.checkUnchanged(); }, plan.layerImages, plan.firstMoeLayer,
                   std::move(table), experts, weights),
      planned_(std::move(planned)) {
  const gguf::PlanOptions options = readingValues(planOptions());
  SafetensorsTargetPlan::Images plannedImages = plan.images(planned_->checkpoint, options);
  planned_->images = std::move(plannedImages.images);
  float32Norms_ = plannedImages.float32Norms;
}

std::optional<TargetImages::StreamedTable> SafetensorsTargetLoader::streamTable() const {
  const gguf::Image *plan = tablePlan();
  if (!plan || !plan->streamedRows) return std::nullopt;
  const gguf::StreamedRows &rows = *plan->streamedRows;
  gguf::Repack table;
  table.format = rows.format;
  table.rows = rows.rows;
  table.columns = rows.columns;
  for (const gguf::Copy &copy : plan->copies) table.sources.push_back(copy.source);
  planned_->checkpoint.checkUnchanged();
  const TableFileCache fileCache = rowsFileCache(table, tableOptions().fileCache);
  return StreamedTable{
      std::make_shared<SparseRowStore>(
          SparseRowTable{rows.tensor, rows.rows, rows.rowBytes, 0},
          std::make_unique<TableReader>(std::move(table), planned_, planned_->checkpoint, fileCache), tableOptions()),
      rows.format, tableRecord(*plan)};
}

} // namespace splash::model

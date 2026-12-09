#include "model/SafetensorsTarget.hpp"
#include "model/GgufPreparation.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/WeightSource.hpp"
#include "metal/abi/QuantFormat.h"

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
// scale, each piece read as the aligned blocks it lies in (SourceRead).
//
// With --ple-file-cache on (SparseRowStoreOptions::fileCache), a row's scales
// and biases, and its tensor scale, read through the file cache
// (WeightReads::Cached) while the host has room for their pages
// (CachedSpans), on the shards opened again for it (Planes): they are small
// pieces of their own planes ~40 MB from the codes (4 and 4 bytes of a
// 72-byte af4g64 row), so a row read uncached is three random reads where a
// GGUF row is one, and an SSD serves a fixed number of them a second. The
// planes are a ninth of an af4g64 4-bit table (Qwen4-35B-A3B's 1.28 GB),
// more with smaller groups or bits: a row whose pages are kept is one read of
// its codes. They are clean file pages outside the engine's plan, so they are
// kept only while macOS reports normal pressure and the file cache holds them
// above its floor (vm.vm_page_filecache_min), below which macOS would
// compress the engine's memory to keep them; otherwise the row reads uncached
// and they are dropped. A shard replaced at its path since the checkpoint
// opened it reads uncached (reopenWeightSource), as before. Off, the default,
// every piece reads uncached, and nothing is opened again or sampled.
class TableReader final : public RowReader {
public:
  TableReader(gguf::Repack table, std::shared_ptr<const void> planned, const SafetensorsCheckpoint &checkpoint,
              bool fileCache)
      : table_(std::move(table)), planned_(std::move(planned)), checkpoint_(checkpoint),
        rowBytes_(ggufRowBytes(kQuantFormats[table_.format], table_.columns)),
        planes_(fileCache ? std::make_unique<Planes>(table_) : nullptr) {}
  void read(uint64_t offset, std::span<uint8_t> bytes) override {
    if (offset % rowBytes_ || bytes.size() % rowBytes_)
      throw SparseRowError("a streamed table is read by whole rows");
    readRepackRows(planes_ && planes_->cached() ? planes_->table : table_, offset / rowBytes_,
                   bytes.size() / rowBytes_, bytes.data(), SourceRead::Blocks);
  }
  void checkUnchanged() override { checkpoint_.checkUnchanged(); }
  [[nodiscard]] uint64_t size() const override { return table_.rows * rowBytes_; }

private:
  // The table with its scales, biases and tensor scales on its shards opened
  // again to read through the file cache, and the spans they read; a shard
  // that cannot be opened again so keeps its uncached reads.
  struct Planes final {
    explicit Planes(const gguf::Repack &uncached) : table(uncached), spans(reopen()) {}
    [[nodiscard]] bool cached() { return spans.bytes() && spans.cached(); }
    std::vector<CachedSpans::Span> reopen();

    gguf::Repack table;
    std::vector<std::shared_ptr<const WeightSource>> sources; // the shards opened again
    std::deque<SourceTensor> tensors;                         // the scales and biases read from them
    CachedSpans spans;
  };

  gguf::Repack table_;
  std::shared_ptr<const void> planned_; // holds the checkpoint
  const SafetensorsCheckpoint &checkpoint_;
  uint64_t rowBytes_;
  std::unique_ptr<Planes> planes_; // with --ple-file-cache on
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
    rows.safetensors.scales = plane(rows.safetensors.scales);
    rows.safetensors.biases = plane(rows.safetensors.biases);
    if (rows.scale.file && cached(rows.scale.file) != rows.scale.file) {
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
  const QuantFormat &format = kQuantFormats[rows.format];
  gguf::Repack table;
  table.format = rows.format;
  table.rows = rows.rows;
  table.columns = rows.rowBytes / format.block_bytes * format.block_elements;
  for (const gguf::Copy &copy : plan->copies) table.sources.push_back(copy.source);
  planned_->checkpoint.checkUnchanged();
  return StreamedTable{
      std::make_shared<SparseRowStore>(SparseRowTable{rows.tensor, rows.rows, rows.rowBytes, 0},
                                       std::make_unique<TableReader>(std::move(table), planned_, planned_->checkpoint,
                                                                     tableOptions().fileCache),
                                       tableOptions()),
      rows.format, tableRecord(*plan)};
}

} // namespace splash::model

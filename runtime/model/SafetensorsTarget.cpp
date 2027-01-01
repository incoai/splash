#include "model/SafetensorsTarget.hpp"
#include "model/GgufPreparation.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/WeightSource.hpp"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

// A streamed table's native rows in its image's order, as one file of rows back to back that
// SparseRowStore reads, through the file cache or not as TableFileCache asks.
class TableReader final : public RowReader {
public:
  TableReader(gguf::Repack table, std::shared_ptr<const void> planned, const SafetensorsCheckpoint &checkpoint,
              TableFileCache fileCache)
      : table_(std::move(table)), planned_(std::move(planned)), checkpoint_(checkpoint),
        rowBytes_(quant_stored_row_bytes(table_.format, table_.columns)),
        planes_(fileCache == TableFileCache::Off ? nullptr : std::make_unique<Planes>(table_, fileCache)) {
    initFastPlanes();
  }
  WeightReads read(uint64_t offset, std::span<uint8_t> bytes) override {
    if (offset % rowBytes_ || bytes.size() % rowBytes_)
      throw SparseRowError("a streamed table is read by whole rows");
    const bool cached = planes_ && planes_->cached();
    readRepackRows(cached ? planes_->table : table_, offset / rowBytes_, bytes.size() / rowBytes_, bytes.data(),
                   SourceRead::Blocks);
    return cached ? WeightReads::Cached : WeightReads::Uncached;
  }
  [[nodiscard]] uint32_t planesPerRow() const noexcept override { return fastPlanes_; }
  WeightReads readPlane(uint64_t offset, uint32_t plane, std::span<uint8_t> rowScratch) override {
    if (fastPlanes_ <= 1) return RowReader::readPlane(offset, plane, rowScratch);
    if (offset % rowBytes_ || rowScratch.size() != rowBytes_)
      throw SparseRowError("a streamed table is read by whole rows");
    if (plane >= fastPlanes_) throw SparseRowError("invalid streamed table plane");
    const uint64_t row = offset / rowBytes_;
    if (row >= table_.rows) throw SparseRowError("streamed table row is out of bounds");
    const bool cached = planes_ && planes_->cached();
    const PlaneRows &p = (cached && cachedPlanes_) ? (*cachedPlanes_)[plane] : (*uncachedPlanes_)[plane];
    p.file->readFile(p.offset + row * p.rowBytes, {rowScratch.data() + planeOffset_[plane], p.rowBytes},
                     SourceRead::Blocks);
    return cached ? WeightReads::Cached : WeightReads::Uncached;
  }
  void assembleRow(uint64_t offset, std::span<uint8_t> rowScratch) const override {
    if (fastPlanes_ <= 1) return;
    if (offset % rowBytes_ || rowScratch.size() != rowBytes_)
      throw SparseRowError("a streamed table is read by whole rows");
    std::vector<uint8_t> scratch(rowScratch.begin(), rowScratch.end());
    const uint8_t *codes = scratch.data();
    const uint8_t *scales = scratch.data() + planeOffset_[1];
    const uint8_t *biases = fastPlanes_ == 3 ? scratch.data() + planeOffset_[2] : nullptr;
    if (table_.format == GGUF_FMT_MXFP8) {
      constexpr uint8_t kMaxMxfp8Exponent = 246;
      for (uint64_t b = 0; b < groups_; ++b)
        if (scales[b] > kMaxMxfp8Exponent) throw SparseRowError("non-finite MXFP8 coefficient in streamed table");
    }
    for (uint64_t b = 0; b < groups_; ++b) {
      uint8_t *out = rowScratch.data() + b * blockBytes_;
      const uint8_t *in = codes + b * codesPerBlock_;
      if (biases) {
        std::memcpy(out, scales + 2 * b, 2);
        std::memcpy(out + 2, biases + 2 * b, 2);
        std::memcpy(out + 4, in, codesPerBlock_);
      } else if (table_.format == GGUF_FMT_MXFP8) {
        out[0] = scales[b];
        std::memcpy(out + 1, in, codesPerBlock_);
      } else {
        out[0] = scales[b];
        for (uint64_t j = 0; j < 16; ++j)
          out[1 + j] = uint8_t(((in[j / 2] >> (4 * (j % 2))) & 15) | ((in[8 + j / 2] >> (4 * (j % 2))) & 15) << 4);
      }
    }
  }
  void checkUnchanged() override { checkpoint_.checkUnchanged(); }
  [[nodiscard]] uint64_t size() const override { return table_.rows * rowBytes_; }
  [[nodiscard]] CachedSpans *cachedSpans() noexcept override {
    return planes_ && planes_->spans.bytes() ? &planes_->spans : nullptr;
  }

private:
  void initFastPlanes() {
    const std::optional<std::array<PlaneRows, 3>> uncached = storedPlanes(table_);
    if (!uncached || !(*uncached)[0].file || !(*uncached)[1].file) return;
    const uint32_t count = (*uncached)[2].file ? 3u : 2u;
    const uint64_t total = (*uncached)[0].rowBytes + (*uncached)[1].rowBytes + (count == 3 ? (*uncached)[2].rowBytes : 0);
    if (total != rowBytes_) return;
    const QuantFormat &format = kQuantFormats[table_.format];
    if (!format.block_bytes || rowBytes_ % format.block_bytes) return;
    const uint64_t groups = rowBytes_ / format.block_bytes;
    if (!groups || (*uncached)[0].rowBytes % groups) return;
    uncachedPlanes_ = uncached;
    if (planes_) cachedPlanes_ = storedPlanes(planes_->table);
    fastPlanes_ = count;
    groups_ = groups;
    blockBytes_ = format.block_bytes;
    codesPerBlock_ = (*uncached)[0].rowBytes / groups;
    planeOffset_ = {0, (*uncached)[0].rowBytes, (*uncached)[0].rowBytes + (*uncached)[1].rowBytes};
  }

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
  std::optional<std::array<PlaneRows, 3>> uncachedPlanes_;
  std::optional<std::array<PlaneRows, 3>> cachedPlanes_;
  std::array<uint64_t, 3> planeOffset_{};
  uint32_t fastPlanes_ = 1;
  uint64_t groups_ = 0;
  uint64_t blockBytes_ = 0;
  uint64_t codesPerBlock_ = 0;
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
  for (const gguf::Copy &copy : plan->copies) table.sources.push_back(copy.source);
  planned_->checkpoint.checkUnchanged();
  // Auto reads through the file cache only rows built from planes.
  const bool planes =
      std::ranges::all_of(table.sources, [](const gguf::TensorRows &rows) { return rows.safetensors.codes != nullptr; });
  const TableFileCache fileCache = tableFileCache(planes);
  return StreamedTable{
      std::make_shared<SparseRowStore>(
          SparseRowTable{rows.tensor, rows.rows, rows.rowBytes, 0},
          std::make_unique<TableReader>(std::move(table), planned_, planned_->checkpoint, fileCache), tableOptions()),
      rows.format, tableRecord(*plan)};
}

} // namespace splash::model

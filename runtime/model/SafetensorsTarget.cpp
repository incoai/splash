#include "model/SafetensorsTarget.hpp"
#include "model/GgufPreparation.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/WeightSource.hpp"
#include "metal/abi/QuantFormat.h"

#include <deque>
#include <map>

namespace splash::model {
namespace {

struct ReopenedSources;

// The native rows of a table that streams from a checkpoint, its shards'
// rows in order (the copies of its image), as one file of rows back to back
// that SparseRowStore reads: each read builds whole rows (readRepackRows)
// from their codes, scales and biases, or from E4M3 values and the table's
// scale.
class TableReader final : public RowReader {
public:
  TableReader(gguf::Repack table, std::shared_ptr<const void> planned, const SafetensorsCheckpoint &checkpoint,
              std::shared_ptr<const ReopenedSources> reopened)
      : table_(std::move(table)), planned_(std::move(planned)), reopened_(std::move(reopened)),
        checkpoint_(checkpoint), rowBytes_(ggufRowBytes(kQuantFormats[table_.format], table_.columns)) {}
  void read(uint64_t offset, std::span<uint8_t> bytes) override {
    if (offset % rowBytes_ || bytes.size() % rowBytes_)
      throw SparseRowError("a streamed table is read by whole rows");
    readRepackRows(table_, offset / rowBytes_, bytes.size() / rowBytes_, bytes.data());
  }
  void checkUnchanged() override { checkpoint_.checkUnchanged(); }
  [[nodiscard]] uint64_t size() const override { return table_.rows * rowBytes_; }

private:
  gguf::Repack table_;
  std::shared_ptr<const void> planned_; // holds the checkpoint
  std::shared_ptr<const ReopenedSources> reopened_; // holds the sources table_ reads
  const SafetensorsCheckpoint &checkpoint_;
  uint64_t rowBytes_;
};

// The table's files opened again for page-cached reads, and copies of the
// tensors its rows name that read them.
struct ReopenedSources final {
  std::map<const WeightSource *, std::shared_ptr<const WeightSource>> files;
  std::map<const SourceTensor *, const SourceTensor *> tensors;
  std::deque<SourceTensor> copies; // stable addresses

  const WeightSource *file(const WeightSource *source) {
    if (!source) return nullptr;
    std::shared_ptr<const WeightSource> &reopened = files[source];
    if (!reopened) reopened = reopenWeightSource(*source, WeightReads::PageCache);
    return reopened.get();
  }
  const SourceTensor *tensor(const SourceTensor *source) {
    if (!source) return nullptr;
    const SourceTensor *&copy = tensors[source];
    if (!copy) {
      copies.push_back(*source);
      copies.back().file = file(source->file);
      copy = &copies.back();
    }
    return copy;
  }
  // Points every read of `table` at the reopened files.
  void reroute(gguf::Repack &table) {
    for (gguf::TensorRows &rows : table.sources) {
      rows.file = file(rows.file);
      rows.scale.file = file(rows.scale.file);
      gguf::SafetensorsSource &source = rows.safetensors;
      source.codes = tensor(source.codes);
      source.scales = tensor(source.scales);
      source.biases = tensor(source.biases);
      source.bfloat16 = tensor(source.bfloat16);
    }
  }
};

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
  // The table's rows are read one at a time as its memory is restored, so
  // its reads go through the page cache, not around it as loading does.
  std::shared_ptr<ReopenedSources> reopened = std::make_shared<ReopenedSources>();
  reopened->reroute(table);
  return StreamedTable{
      std::make_shared<SparseRowStore>(
          SparseRowTable{rows.tensor, rows.rows, rows.rowBytes, 0},
          std::make_unique<TableReader>(std::move(table), planned_, planned_->checkpoint, reopened), tableOptions()),
      rows.format, tableRecord(*plan)};
}

} // namespace splash::model

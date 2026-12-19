#include "model/Qwen3_8Loop.hpp"

#include "model/GgufFile.hpp"
#include "model/GgufPreparation.hpp"
#include "model/Qwen3_8.hpp"

#include <set>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

// Plans loop/adapter.bin from the release's tensors: each read once, in the
// order loadQwen3_8Weights reads them, of the shape the layout's loop gives it.
class Builder final {
public:
  explicit Builder(const SafetensorsCheckpoint &checkpoint) : checkpoint_(checkpoint), image_("adapter.bin", 0, 0) {}

  // A Gemma RMSNorm of [hidden] weights w: the F32 1 + w the kernel
  // multiplies by.
  void norm(const std::string &name, uint64_t hidden) {
    const SourceTensor &tensor = require(name, {hidden});
    image_.copy(rows(name, tensor, 1, hidden), gguf::Conversion::CenteredNorm);
  }
  // A constant block of exactly `shape`, widened to F32.
  void block(const std::string &name, const std::vector<uint64_t> &shape) {
    const SourceTensor &tensor = require(name, shape);
    uint64_t count = 1, rowValues = shape.back();
    for (size_t dimension = 0; dimension + 1 < shape.size(); ++dimension) count *= shape[dimension];
    // A converting copy reads whole 4-byte values of each row: a block whose
    // last extent is no such multiple (rel_bias's 25 columns) is one row.
    if (rowValues * (tensor.dtype == "BF16" ? 2 : 4) % 4) rowValues *= std::exchange(count, 1);
    image_.copy(rows(name, tensor, count, rowValues),
                tensor.dtype == "BF16" ? gguf::Conversion::WidenToFloat32 : gguf::Conversion::None);
  }

  // `count` tensors "<prefix>0", "<prefix>1", ... of exactly `shape`, widened to
  // F32 into one section, one after another: the stack the kernel indexes by
  // site.
  void stack(const std::string &prefix, uint32_t count, const std::vector<uint64_t> &shape) {
    // One conversion covers the whole section, so a stack holds one dtype.
    std::vector<gguf::TensorRows> sources;
    std::string dtype;
    for (uint32_t index = 0; index < count; ++index) {
      const std::string name = prefix + std::to_string(index);
      const SourceTensor &tensor = require(name, shape);
      if (dtype.empty()) dtype = tensor.dtype;
      if (tensor.dtype != dtype)
        throw WeightStoreError("the loop adapter's " + name + " is " + tensor.dtype + " where " + prefix + "0 is " +
                               dtype + ": a stack of tensors holds one dtype");
      sources.push_back(rows(name, tensor, shape.front(), shape.back()));
    }
    image_.gather(sources, dtype == "BF16" ? gguf::Conversion::WidenToFloat32 : gguf::Conversion::None);
  }

  // Throws on a tensor of the release it did not read.
  [[nodiscard]] gguf::Image finish() {
    for (const std::string &name : checkpoint_.names(""))
      if (!read_.contains(name))
        throw WeightStoreError("the loop adapter holds a tensor Splash does not run: " + name);
    return image_.finish();
  }

private:
  const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape) {
    const SourceTensor &tensor = checkpoint_.require(name);
    if (tensor.dtype != "BF16" && tensor.dtype != "F32")
      throw WeightStoreError("loop adapter tensor is not BF16 or F32: " + name);
    if (tensor.shape != shape) throw WeightStoreError("loop adapter tensor shape does not match: " + name);
    read_.insert(name);
    return tensor;
  }
  // `count` rows of `rowValues` values of `tensor`, each of its element size.
  static gguf::TensorRows rows(const std::string &name, const SourceTensor &tensor, uint64_t count,
                               uint64_t rowValues) {
    return {name, tensor.dtype == "BF16" ? ggml::kBF16 : ggml::kF32, tensor.offset, count,
            rowValues * (tensor.dtype == "BF16" ? 2 : 4), {}, tensor.file};
  }

  const SafetensorsCheckpoint &checkpoint_;
  gguf::ImageBuilder image_;
  std::set<std::string> read_;
};

gguf::Image planImage(const SafetensorsCheckpoint &checkpoint, const Qwen3_8Layout &layout) {
  const LoopResConfig &lr = layout.loopRes;
  if (!lr.enabled()) throw WeightStoreError("a LoopRes adapter loads for a looped layout");
  const uint64_t hidden = layout.hiddenSize;
  const uint64_t sites = lr.numSites();
  const uint64_t relSlots = 1 + uint64_t{lr.maxLoops} * lr.superblocks();
  Builder b(checkpoint);
  b.norm("loopres.norm_key.weight", hidden);
  b.norm("loopres.norm_query.weight", hidden);
  b.block("loopres.k_loop", {lr.numKeyIds(), hidden});
  b.block("loopres.rel_bias", {sites, lr.numHeads, relSlots});
  b.block("loopres.w_pseudo", {lr.passSlots(), sites, hidden});
  // Every site's A_q, then every site's B_q, each stack one section: a
  // section starts on the weight files' alignment, which a tensor of a few
  // rows need not fill.
  b.stack("loopres.A_q.", sites, {lr.queryRank, hidden});
  b.stack("loopres.B_q.", sites, {hidden, lr.queryRank});
  return b.finish();
}

} // namespace

Qwen3_8LoopFiles::Qwen3_8LoopFiles(metal::MetalBackend &backend, WeightImages &images,
                                   const std::filesystem::path &directory, const Qwen3_8Layout &layout)
    : backend_(backend), images_(images), planned_(std::make_shared<Planned>(directory)) {
  planned_->image = planImage(planned_->checkpoint, layout);
}

WeightFile Qwen3_8LoopFiles::open() {
  return loadImage(backend_, images_, "loop/", {planned_, &planned_->image},
                   [planned = planned_] { planned->checkpoint.checkUnchanged(); });
}

uint64_t qwen3_8LoopImageBytes(const std::filesystem::path &directory, const Qwen3_8Layout &layout) {
  const SafetensorsCheckpoint checkpoint(directory);
  return planImage(checkpoint, layout).bytes;
}

} // namespace splash::model

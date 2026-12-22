#include "model/SafetensorsImage.hpp"

#include "Bfloat16.hpp"

#include "metal/abi/QuantFormat.h"
#include "model/StateLayout.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <array>
#include <initializer_list>
#include <numeric>
#include <set>
#include <optional>
#include <string_view>
#include <utility>

namespace splash::model::safetensors {
namespace {

using gguf::Conversion;
using gguf::SafetensorsSource;
using gguf::Repack;
using gguf::TensorRows;

// The range of NVFP4's two scales, E2M1's largest value 6 times E4M3's 448,
// by which MLX's nvfp4 dequantization divides a global_scale.
constexpr float kMlxNvfp4ScaleRange = 6.0F * 448.0F;

// The native form of NVFP4 rows of `columns` elements: its blocks of 256, or
// of 64 for rows that are not whole 256-element blocks (an expert down
// projection of 1152 inputs), as a GGUF's NVFP4 takes them.
uint32_t nvfp4Form(uint64_t columns) { return columns % 256 ? GGUF_FMT_NVFP464 : GGUF_FMT_NVFP4; }

// The native form of FP8 rows of `columns` elements under a g per tensor or
// row: its blocks of 256, or of 128 for rows that are not whole 256-element
// blocks (Qwen3.8-Flash-Next's expert down projection of 640 inputs).
uint32_t fp8Form(uint64_t columns) { return columns % 256 ? GGUF_FMT_FP8128 : GGUF_FMT_FP8; }
// The rows and columns of a block-scaled FP8 tensor's blocks.
constexpr uint64_t kFp8ScaleBlock = 128;

// Native rows hold whole native blocks of the module's format; only fp8's
// (whose rows of 128 take FP8_128's) and 16-bit floats', of 256 elements,
// and NVFP4's (whose rows of 64 take NVFP4_64's) are wider than its groups.
void requireWholeBlocks(const std::string &module, uint32_t format, uint64_t columns) {
  if (columns % kQuantFormats[format].block_elements)
    throw WeightStoreError(module + "'s rows of " + std::to_string(columns) + " values are not whole " +
                           kQuantFormats[format].name + " blocks of " +
                           std::to_string(kQuantFormats[format].block_elements) + " elements");
}

const SourceTensor &requireTensor(const SafetensorsCheckpoint &checkpoint, const std::string &name,
                                  std::initializer_list<std::string_view> dtypes, const std::vector<uint64_t> &shape) {
  const SourceTensor &tensor = checkpoint.require(name);
  if (std::find(dtypes.begin(), dtypes.end(), tensor.dtype) == dtypes.end() || tensor.shape != shape)
    throw WeightStoreError("source tensor type or shape does not match: " + name);
  return tensor;
}

} // namespace

// A module's native rows as Meta's packed INT4 stores it (its quantization
// fractional_q4: meta-models/Muse-Glimmer-1.5-30B-INT4): U8 codes
// .weight_packed [rows, columns / 2], two a byte, and per 256 columns an F16
// scale s (.weight_scale) and fractional zero point o (.weight_offset)
// [rows, columns / 256], each value (code + o) s. Its rows load as the
// block_q4_K its GGUF's converter writes of each group (model/
// GgufPreparation.cpp fractionalBlock), so that the checkpoint's images are
// its Q4_K GGUF's.
TensorRows fractionalQuantized(const SafetensorsCheckpoint &checkpoint, const std::string &module,
                               uint64_t rows, uint64_t columns) {
  constexpr uint64_t group = kQuantFormats[GGUF_FMT_Q4K].block_elements;
  requireWholeBlocks(module, GGUF_FMT_Q4K, columns);
  SafetensorsSource source;
  source.codes = &requireTensor(checkpoint, module + ".weight_packed", {"U8"}, {rows, columns / 2});
  source.scales = &requireTensor(checkpoint, module + ".weight_scale", {"F16"}, {rows, columns / group});
  source.offsets = &requireTensor(checkpoint, module + ".weight_offset", {"F16"}, {rows, columns / group});
  return {module, kQuantFormats[GGUF_FMT_Q4K].ggml_type, 0, rows, ggufRowBytes(kQuantFormats[GGUF_FMT_Q4K], columns),
          {}, source.codes->file, source};
}

std::string modelPrefix(ModuleNames names) {
  switch (names) {
  case ModuleNames::Mlx: return "language_model.model.";
  case ModuleNames::MlxLm: return "model.";
  case ModuleNames::Transformers: return "model.language_model.";
  }
  return {};
}
std::string headName(ModuleNames names) { return names == ModuleNames::Mlx ? "language_model.lm_head" : "lm_head"; }

namespace {

// Plans one image from the checkpoint's tensors, which must have the dtypes
// and shapes its target reads.
class Builder {
public:
  // `norms` is how the image holds the norms (normConversion): None as
  // stored (bf16), or the F32 values WidenToFloat32 or CenteredNorm makes of
  // them.
  Builder(const SafetensorsCheckpoint &checkpoint, const QwenTargetDimensions &geometry, Conversion norms,
          std::string name, uint32_t layer, uint32_t type, gguf::PlanOptions options = {})
      : checkpoint_(checkpoint), geometry_(geometry), norms_(norms), options_(std::move(options)),
        image_(std::move(name), layer, type, options_.streamExperts) {}

  // The rows a section takes of a module: the module whole, or, where
  // moduleRows is set, rows [first, first + its rows) of a module of
  // moduleRows rows that holds two back to back (sources), which load as the
  // section's own module would.
  struct Source {
    Source(std::string name, uint64_t firstRow = 0, uint64_t allRows = 0)
        : module(std::move(name)), first(firstRow), moduleRows(allRows) {}
    Source(const char *name) : Source(std::string(name)) {}
    std::string module;
    uint64_t first = 0;
    uint64_t moduleRows = 0;
  };

  // The sources of two sections of firstRows and secondRows rows a
  // checkpoint stores as the modules `first` and `second`: those modules, or,
  // where it holds no `second` but a `first` of firstRows + secondRows rows,
  // that module's first firstRows rows and the secondRows after them
  // (mlx-community's Qwen4-35B-A3B conversions keep a hyper-connection mix's
  // injection rows after its down projection's, as llama.cpp's
  // hc_*_down_inject does).
  std::pair<Source, Source> sources(const std::string &first, uint64_t firstRows, const std::string &second,
                                    uint64_t secondRows) const {
    const SourceTensor *weight = checkpoint_.find(first + ".weight");
    const uint64_t rows = firstRows + secondRows;
    if (checkpoint_.find(second + ".weight") || !weight || weight->shape.empty() || weight->shape.front() != rows)
      return {Source(first), Source(second)};
    return {Source(first, 0, rows), Source(first, firstRows, rows)};
  }

  // An RMSNorm's weight, which the norm kernels read (ops::NormWeights), as
  // the image holds norms.
  void norm(const std::string &name, uint64_t elements) { normWeight(name + ".weight", elements, norms_); }

  // The GDN's gated norm, whose weight every checkpoint stores as the norm
  // multiplies by: as stored (bf16), or widened to F32 in images of F32
  // norms.
  void gatedNorm(const std::string &name, uint64_t elements) {
    normWeight(name + ".weight", elements, norms_ == Conversion::None ? Conversion::None : Conversion::WidenToFloat32);
  }

  // Both depthwise layouts store each channel's taps contiguously. A checkpoint
  // can retain either layout regardless of how it names its modules.
  std::vector<uint64_t> depthwise(const std::string &name, uint64_t channels, uint64_t taps) const {
    const auto &shape = checkpoint_.require(name).shape;
    if (shape.size() == 3 && shape[1] == 1) return {channels, 1, taps};
    return {channels, taps, 1};
  }

  // The GDN convolution's taps of every channel, as bf16 values
  // (bfloat16Values): q and k channels, then the value channels grouped by
  // key head.
  void convolution(const std::string &module) {
    const std::string name = module + ".weight";
    bfloat16Values(name, depthwise(name, geometry_.convolutionDimension, kGdnConvolutionTaps));
  }

  // The GDN time-step bias of every value head, as bf16 values.
  void timeBias(const std::string &name) { bfloat16Values(name, {geometry_.gdnValueHeads}); }

  // The F32 GDN decay -exp(A_log) of every value head.
  void decay(const std::string &name) {
    const SourceTensor &tensor = require(name, {"BF16", "F16", "F32"}, {geometry_.gdnValueHeads});
    image_.copy(rows(name, tensor, floatType(tensor), 1, tensor.bytes), Conversion::Decay);
  }

  // A checkpoint may fuse rows, but never rotation blocks. Slice on the
  // original matrix shape before stacking experts. Its words remain packed.
  bool trellis(const Source &module, uint64_t rows, uint64_t columns, uint64_t routedExperts = 0) {
    if (const auto *fitq = checkpoint_.fitq()) {
      const std::string name = module.module + ".weight";
      if (!fitq->hasPacked(name) || fitqLinearFallback_.contains(module.module)) return false;
      const auto matrix = *fitq->matrix(name);
      if (matrix.columns != columns || matrix.rows != (module.moduleRows ? module.moduleRows : rows))
        throw WeightStoreError("FITQ projection does not match model geometry: " + name);
      image_.fitqExperts(name, {&matrix, 1}, static_cast<uint32_t>(module.first), static_cast<uint32_t>(rows));
      return true;
    }
    const OqhProjection *source = checkpoint_.oqh(module.module);
    if (!source) return false;
    if (source->experts != (routedExperts ? routedExperts : 1) || source->columns != columns ||
        source->rows != (module.moduleRows ? module.moduleRows : rows) ||
        module.first > source->rows || rows > source->rows - module.first)
      throw WeightStoreError("oQh projection does not match model geometry: " + module.module);
    image_.trellis(module.module, *source, static_cast<uint32_t>(module.first), static_cast<uint32_t>(rows),
                   routedExperts != 0);
    return true;
  }

  // The kernels of a fused projection take trellis tiles or ordinary
  // planes. A small F32 segment can follow either (GDN alpha and beta).
  bool trellisGroup(const std::string &prefix, std::initializer_list<const char *> modules) {
    if (const auto *fitq = checkpoint_.fitq()) {
      const auto first = fitq->matrix(prefix + *modules.begin() + ".weight");
      const bool fused = first && first->kind == FitqMatrixKind::Packed && std::ranges::all_of(modules, [&](const char *m) {
        const auto matrix = fitq->matrix(prefix + m + ".weight");
        return matrix && matrix->kind == FitqMatrixKind::Packed && first->rotIn == matrix->rotIn &&
               first->inputSigns.offset == matrix->inputSigns.offset;
      });
      if (!fused)
        for (const char *module : modules) fitqLinearFallback_.insert(prefix + module);
      return fused;
    }
    const bool selected = checkpoint_.oqh(prefix + *modules.begin()) != nullptr;
    for (const char *module : modules)
      if ((checkpoint_.oqh(prefix + module) != nullptr) != selected)
        throw WeightStoreError("incomplete oQh projection group: " + prefix + module);
    return selected;
  }

  // Routed and shared experts use the same pass. A trellis block has both
  // gate/up stacks and both down projections. The router,
  // shared scalar gate and scales still use their ordinary sections.
  bool trellisExperts(const std::string &mlp) {
    if (checkpoint_.fitq()) return false; // FITQ keeps the shared expert in the original basis.
    const bool selected = trellisGroup(mlp, {"switch_mlp.gate_up_proj", "switch_mlp.down_proj",
                                             "shared_expert.gate_up_proj", "shared_expert.down_proj"});
    if (selected && geometry_.sharedExpertSlices != 1)
      throw WeightStoreError("oQh v2 requires one shared expert: " + mlp);
    return selected;
  }

  // A quantized [rows, windows * columns] tensor, its planes: of windows
  // column windows of `columns` inputs, window w's rows after window w - 1's
  // (gguf::TensorRows::windows; a shared expert's down projection as slices
  // of the routed experts' width, ops::MoeShape::sharedSlices).
  void projection(const Source &module, uint64_t rows, uint64_t columns, uint32_t windows = 1) {
    if (windows == 1 && trellis(module, rows, columns)) return;
    const TensorRows source =
        sliced(projectionRows(module.module, module.moduleRows ? module.moduleRows : rows, windows * columns, 1, columns),
               module, rows);
    Repack repack = image_.planes(gguf_format_of(source.type), windows * rows, columns, module.module);
    for (uint32_t window = 0; window < windows; ++window) {
      TensorRows rows = source;
      rows.windows = windows;
      rows.window = window;
      repack.sources.push_back(std::move(rows));
    }
    image_.repack(std::move(repack));
  }

  // The routed experts' [rows, columns] tensors of one projection (gate_proj,
  // up_proj or down_proj) under the MLP prefix `mlp`, as one tensor of
  // experts * rows rows (gguf::ImageBuilder::expertPlanes), from whichever
  // tensors the checkpoint holds them in, whatever its names: MLX's one
  // stacked module switch_mlp.<projection>; transformers' 16-bit tensor of
  // every expert's matrices (fusedExperts), experts.gate_up_proj, gate's
  // rows then up's, or experts.down_proj; or a module of each expert's,
  // experts.<e>.<projection>, which must share a format (Model Optimizer's
  // and compressed-tensors' checkpoints, and Flint's BF16 release under
  // mlx-lm's names). Experts of 16-bit modules load in one form, as a stack
  // of them would (gguf::float16Planes): MXFP8 where it holds every expert's
  // values exactly, which is asked expert by expert until one it does not.
  void experts(const std::string &mlp, const std::string &projection, uint64_t rows, uint64_t columns) {
    const uint64_t count = geometry_.experts;
    const std::string stacked = mlp + "switch_mlp." + projection;
    const bool down = projection == "down_proj";
    if (const auto *fitq = checkpoint_.fitq()) {
      const std::string suffix = down ? ".down" : ".gate_up";
      std::vector<FitqMatrix> matrices;
      matrices.reserve(count);
      for (uint64_t expert = 0; expert < count; ++expert) {
        const std::string name = mlp + "experts." + std::to_string(expert) + suffix;
        const auto matrix = fitq->matrix(name);
        if (!matrix || matrix->kind != FitqMatrixKind::Packed || matrix->rows != (down ? rows : 2 * rows) ||
            matrix->columns != columns)
          throw WeightStoreError("FITQ expert does not match model geometry: " + name);
        matrices.push_back(*matrix);
      }
      image_.fitqExperts(stacked, matrices, projection == "up_proj" ? rows : 0, rows);
      return;
    }
    const std::string fused = mlp + (down ? "experts.down_proj" : "experts.gate_up_proj");
    if (trellis(down ? Source(stacked)
                     : Source(mlp + "switch_mlp.gate_up_proj", projection == "up_proj" ? rows : 0, 2 * rows),
                 rows, columns, count))
      return;
    std::vector<TensorRows> sources;
    std::string name = stacked;
    if (checkpoint_.find(stacked + ".weight")) {
      sources.push_back(projectionRows(stacked, rows, columns, count, 0, true));
    } else if (checkpoint_.find(fused)) {
      name = fused;
      sources = fusedExperts(fused, down ? 1 : 2, projection == "up_proj", rows, columns);
    } else {
      name = mlp + "experts";
      const auto module = [&](uint64_t expert) {
        return mlp + "experts." + std::to_string(expert) + "." + projection;
      };
      gguf::PlanOptions options = options_;
      std::optional<bool> exact;
      if (options_.exactlyMxfp8)
        options.exactlyMxfp8 = [&](const WeightSource &, uint64_t, uint64_t, uint32_t) {
          for (uint64_t expert = 0; !exact; ++expert) {
            const SourceTensor &weight = checkpoint_.require(module(expert) + ".weight");
            const bool float16 = weight.dtype == "BF16" || weight.dtype == "F16";
            if (!float16 || !options_.exactlyMxfp8(*weight.file, weight.offset, weight.bytes / 2,
                                                   weight.dtype == "BF16" ? ggml::kBF16 : ggml::kF16))
              exact = false;
            else if (expert + 1 == count)
              exact = true;
          }
          return *exact;
        };
      for (uint64_t expert = 0; expert < count; ++expert) {
        const std::optional<TensorRows> source = quantized(module(expert), rows, columns);
        sources.push_back(source ? *source
                                 : float16Rows(module(expert),
                                               require(module(expert) + ".weight", {"BF16", "F16"}, {rows, columns}),
                                               columns, true, options));
        if (sources.back().type != sources.front().type)
          throw WeightStoreError(sources.back().name + " is in another format than its layer's first expert");
      }
    }
    Repack repack = image_.expertPlanes(gguf_format_of(sources.front().type), count * rows, columns, name);
    repack.sources = std::move(sources);
    image_.expertRepack(std::move(repack));
  }

  // Rows [part * rows, (part + 1) * rows) of every routed expert's [parts *
  // rows, columns] matrix in `name`, a tensor [experts, parts * rows,
  // columns] of their 16-bit values, as transformers fuses a layer's experts
  // (Qwen3_5MoeExperts: gate_up_proj, whose rows of each expert chunk(2)
  // splits into gate's then up's, and down_proj): in the form the tensor's
  // values take whole (float16Planes, which reads them once for both of
  // gate_up_proj's parts), one source of the tensor's rows where an expert's
  // are all the part's (down_proj), else one of each expert's part.
  std::vector<TensorRows> fusedExperts(const std::string &name, uint64_t parts, uint64_t part, uint64_t rows,
                                       uint64_t columns) const {
    const uint64_t experts = geometry_.experts;
    const TensorRows all =
        float16Rows(name, require(name, {"BF16", "F16"}, {experts, parts * rows, columns}), columns, true, options_);
    if (parts == 1) return {all};
    std::vector<TensorRows> sources(experts, all);
    for (uint64_t expert = 0; expert < experts; ++expert) {
      sources[expert].first = (expert * parts + part) * rows;
      sources[expert].rows = rows;
    }
    return sources;
  }

  // The routed experts' scales (gguf::ImageBuilder::expertScales): each
  // stacked MLX experts module's global scales (expertScaleValues: 1s for
  // experts of another format), and 1s for experts of a module each, whose
  // rows hold their own tensor scale, and for transformers' 16-bit tensors.
  void expertScales(const std::string &mlp) {
    std::array<gguf::ImageBuilder::ExpertScales, 3> scales;
    const std::array<std::string_view, 3> projections{"gate_proj", "up_proj", "down_proj"};
    for (size_t projection = 0; projection < projections.size(); ++projection)
      scales[projection] = expertScaleValues(mlp + "switch_mlp." + std::string(projections[projection]),
                                             geometry_.experts);
    image_.expertScales(geometry_.experts, scales);
  }

  // beta (value heads rows) | alpha (value heads rows): one tensor of their
  // shared format padded with zero rows to whole plane tiles, or else one F32
  // tensor. Beside trellis QKV and Z, always use the float segment path
  // for these few rows, even when both affine modules have the same format.
  void alphaBeta(const std::string &beta, const std::string &alpha, bool trellis) {
    const uint32_t heads = geometry_.gdnValueHeads, hidden = geometry_.hiddenSize;
    if (!trellis) {
      const std::optional<TensorRows> b = quantized(beta, heads, hidden), a = quantized(alpha, heads, hidden);
      if (b && a && b->type == a->type) {
        Repack repack = image_.planes(gguf_format_of(b->type), gguf::tiledRows(2ull * heads), hidden, alpha);
        repack.sources = {*b, *a};
        image_.repack(std::move(repack));
        return;
      }
    }
    const uint64_t rowBytes = uint64_t{hidden} * sizeof(float);
    image_.descriptor(ggml::kF32, 2ull * heads, hidden, {}, {2 * heads * rowBytes, 0, 0}, beta);
    const uint64_t destination = image_.section(2 * heads * rowBytes);
    floatRows(beta, heads, hidden, destination);
    floatRows(alpha, heads, hidden, destination + heads * rowBytes);
  }

  // Rows [first, first + rows) of an [allRows, columns] module, which the
  // float projection runs in the format the checkpoint holds it
  // (ops::QuantizedSegment), after their descriptor: a quantized module's
  // native rows, or its bf16 or F32 values, as a float kernel runs them
  // (floatKernelRows). The MoE router whole, and the Qwen4 QSA indexer's
  // queries and key, whose rows one module index_qk_proj holds (quantized in
  // MLX's conversions, bf16 in transformers' checkpoints).
  void floatSegment(const std::string &module, uint64_t allRows, uint64_t first, uint64_t rows, uint64_t columns) {
    if (trellis(Source(module, first, allRows), rows, columns)) return;
    if (std::optional<TensorRows> source = quantized(module, allRows, columns)) {
      source->first = first;
      source->rows = rows;
      image_.descriptor(source->type, rows, columns, {}, {rows * source->rowBytes, 0, 0}, module);
      image_.copy(std::move(*source));
      return;
    }
    const SourceTensor &weight = require(module + ".weight", {"BF16", "F16", "F32"}, {allRows, columns});
    TensorRows part = this->rows(module, weight, floatType(weight), allRows, weight.bytes / allRows);
    part.first = first;
    part.rows = rows;
    floatKernelRows(weight, part, rows, columns, module);
  }

  // The rows `part` of tensor `tensor`, F32 or BF16, of a [rows, columns]
  // tensor a float kernel runs (a float projection or a message gate, which
  // widen BF16 rows to the fp32 values F32 rows hold), after their
  // descriptor, in the type the kernel reads them in (gguf::floatKernelType):
  // BF16 as stored, and F32 as BF16 rows where every value of the tensor is a
  // BF16 value (lossless, half the bytes, the same outputs bit for bit), else
  // as stored; `narrows` false keeps F32 as stored (a widened source). F16
  // rows, which no float kernel reads, load as the F32 values they equal.
  void floatKernelRows(const SourceTensor &tensor, const TensorRows &part, uint64_t rows, uint64_t columns,
                       const std::string &name, bool narrows = true) {
    if (part.type == ggml::kF16) {
      image_.descriptor(ggml::kF32, rows, columns, {}, {rows * columns * 4, 0, 0}, name);
      image_.copy(part, Conversion::WidenToFloat32);
      return;
    }
    const uint32_t type =
        narrows ? gguf::floatKernelType(part.type, options_, *tensor.file, tensor.offset, tensor.bytes / sizeof(float))
                : part.type;
    image_.descriptor(type, rows, columns, {}, {rows * columns * (type == ggml::kF32 ? 4 : 2), 0, 0}, name);
    image_.copy(part, type != part.type ? Conversion::NarrowToBfloat16 : Conversion::None);
  }

  // An F32 [rows, columns] tensor (the shared-expert scalar gate, which the
  // MoE selection reads in F32).
  void floatTensor(const std::string &module, uint64_t rows, uint64_t columns) {
    const uint64_t bytes = rows * columns * sizeof(float);
    image_.descriptor(ggml::kF32, rows, columns, {}, {bytes, 0, 0}, module);
    floatRows(module, rows, columns, image_.section(bytes));
  }

  // The F32 values of a [rows, columns] module in a section of their own,
  // without a descriptor (the Qwen4 families' hyper-connection injection
  // weights, which their mix reads as rows).
  void floatValues(const Source &module, uint64_t rows, uint64_t columns) {
    floatRows(module, rows, columns, image_.section(rows * columns * sizeof(float)));
  }

  // A table of `columns` values a row stored as `modules`, each its rows'
  // share in order (pleTableModules), back to back after their descriptor,
  // and the scale it may state for every value of it (`name.weight_scale`,
  // one F32 or BF16 value; none is 1): quantized modules as their format's
  // native rows, or BF16 or F16 ones as stored, at any width (Qwen's
  // Qwen4-35B-A3B release's 128 values a row, Qwen3.8-Flash-Next's 160), as
  // a GGUF's table of them loads, which the gather reads as stored, so the
  // scale must be 1 (unitScale); or modules of E4M3 values, Model
  // Optimizer's or fine-grained FP8's table of that per-tensor scale g
  // (RadixArk's and Qwen's FP8 releases of Qwen4-35B-A3B, of 128 values a
  // row, which no FP8 row of whole 256-value blocks holds, and
  // Qwen3.8-Flash-Next's of 160), as the BF16 rows of g e4m3 that the gather
  // of FP8 rows rounds them to (TensorRows::float8RowBytes). With `stream`,
  // rows that stream from the checkpoint instead (gguf::Image::streamedRows),
  // the copies naming where each module's are.
  void table(const std::vector<std::string> &modules, const std::string &name, uint64_t columns, bool stream) {
    if (modules.empty()) throw WeightStoreError("the checkpoint holds no table modules");
    // FP8 shards share the table's one multiplier. A scale on a shard or
    // under another name would otherwise be silently ignored.
    const std::string scale = name + ".weight_scale";
    const auto rejectExtraScales = [&](const std::string &stem) {
      for (const char *suffix : {".weight_scale", ".weight_scale_inv", ".scales", ".global_scale",
                                 ".weight_scale_2", ".weight_global_scale"}) {
        const std::string key = stem + suffix;
        if (key != scale && checkpoint_.find(key))
          throw WeightStoreError("unsupported table scale " + key + "; expected only " + scale);
      }
    };
    rejectExtraScales(name);
    std::vector<TensorRows> parts;
    for (const std::string &module : modules) {
      const SourceTensor &codes = checkpoint_.require(module + ".weight");
      if (codes.shape.empty()) throw WeightStoreError("source tensor type or shape does not match: " + module);
      const uint64_t rows = codes.shape.front();
      if (codes.dtype == "F8_E4M3") {
        rejectExtraScales(module);
        parts.push_back(scaledFloat8Rows(module, rows, columns, scale));
      } else if (const std::optional<TensorRows> quantizedRows = quantized(module, rows, columns)) {
        parts.push_back(*quantizedRows);
      } else {
        const SourceTensor &values = require(module + ".weight", {"BF16", "F16"}, {rows, columns});
        parts.push_back(this->rows(module, values, values.dtype == "BF16" ? ggml::kBF16 : ggml::kF16, rows,
                                   columns * 2));
      }
      // FP8 and BF16 share a destination type but only FP8 applies the scale.
      if (parts.back().type != parts.front().type || parts.back().float8RowBytes != parts.front().float8RowBytes)
        throw WeightStoreError(module + " is in another format than the table's first module");
      holdScale(parts.back());
    }
    if (!parts.front().float8RowBytes) unitScale(scale);
    uint64_t rows = 0;
    for (const TensorRows &part : parts) rows += part.rows;
    const uint64_t rowBytes = parts.front().rowBytes;
    image_.descriptor(parts.front().type, rows, columns, {}, {rows * rowBytes, 0, 0}, modules.front());
    uint64_t destination = image_.section(rows * rowBytes);
    for (const TensorRows &part : parts) {
      image_.copyAt(destination, part, Conversion::None);
      destination += part.rows * rowBytes;
    }
    if (stream)
      streamedRows_ = gguf::StreamedRows{modules.front(), 0, 0, rows, static_cast<uint32_t>(rowBytes),
                                         gguf_format_of(parts.front().type), columns};
  }

  // A table module's E4M3 values [rows, columns] as the BF16 rows the writer
  // builds of them, each value g e4m3 for the F32 or BF16 g `scale` holds (of
  // shape [] or [1]; none is 1): BF16 rows as stored, at any width, as a
  // 16-bit table's load.
  TensorRows scaledFloat8Rows(const std::string &module, uint64_t rows, uint64_t columns,
                              const std::string &scale) const {
    const SourceTensor &values = require(module + ".weight", {"F8_E4M3"}, {rows, columns});
    TensorRows result = this->rows(module, values, ggml::kBF16, rows, columns * 2);
    result.float8RowBytes = columns;
    if (checkpoint_.find(scale)) {
      const SourceTensor &g = scalar(scale, {"F32", "BF16"});
      result.scale = {g.file, g.offset, g.bytes, rows, g.dtype == "BF16", false};
    }
    return result;
  }

  // A table module's rows with the tensor scale they share held when it is
  // one value (an FP8 table's g, an MLX nvfp4 table's global scale): read
  // once here from a checkpoint that holds values (TensorScale::value), so
  // that a streamed table's row reads its values alone, not the scale too.
  void holdScale(TensorRows &rows) const {
    gguf::TensorScale &scale = rows.scale;
    const uint64_t valueBytes = scale.bfloat16 ? 2 : 4;
    if (!scale.rowsPerValue || scale.bytes != valueBytes || !checkpoint_.holdsValues()) return;
    uint32_t bits = 0;
    scale.file->readData(scale.offset, {reinterpret_cast<uint8_t *>(&bits), valueBytes});
    scale.value = scale.g(bits);
    if (!std::isfinite(*scale.value)) throw WeightStoreError("non-finite tensor scale of " + rows.name);
  }

  // A scale a checkpoint states for every value of a table of quantized
  // modules (`name`, one F32 or BF16 value: Qwen's FP8 release's
  // ngram_embedding.weight_scale, which mlx-community's oQ conversions keep,
  // at 1), which must be 1: the gather reads the table's rows as stored. None
  // is 1, and the start that loads a checkpoint of headers alone reads it.
  void unitScale(const std::string &name) const {
    if (!checkpoint_.find(name)) return;
    const SourceTensor &tensor = scalar(name, {"F32", "BF16"});
    if (!checkpoint_.holdsValues()) return;
    float scale = 0.0F;
    if (tensor.dtype == "F32") {
      tensor.read(0, {reinterpret_cast<uint8_t *>(&scale), sizeof(scale)});
    } else {
      uint16_t value = 0;
      tensor.read(0, {reinterpret_cast<uint8_t *>(&value), sizeof(value)});
      scale = widenBfloat16(value);
    }
    if (scale != 1.0F)
      throw WeightStoreError(name + " scales the table by " + std::to_string(scale) +
                             "; Splash reads its rows as stored, which takes a scale of 1");
  }

  // F32 values the kernels read, of a tensor's bf16 values widened (Flint's
  // attention sinks, the Qwen4 PLE convolution [channels][taps], as either
  // depthwise shape holds it; bf16 in every checkpoint of them known:
  // mlx-community/flint-mixed-3-4bit, Qwen3.8-Flash-Next-4bit and -OptiQ-2bit,
  // RadixArk/Qwen4-35B-A3B-NVFP4).
  void floatVector(const std::string &name, std::vector<uint64_t> shape) {
    const SourceTensor &tensor = require(name, {"BF16", "F16"}, shape);
    image_.copy(rows(name, tensor, floatType(tensor), 1, tensor.bytes), Conversion::WidenToFloat32);
  }

  // The token table's rows, which the embedding kernel gathers: native rows
  // of its quantized format, or its bf16 or F16 rows as stored (a GGUF's F16
  // table's, which the gathers round to bf16).
  void embedding(const std::string &module) {
    const uint64_t vocabulary = geometry_.vocabularySize, hidden = geometry_.hiddenSize;
    if (const std::optional<TensorRows> source = quantized(module, vocabulary, hidden)) {
      image_.descriptor(source->type, vocabulary, hidden, {}, {vocabulary * source->rowBytes, 0, 0}, module);
      image_.copy(*source);
      return;
    }
    const SourceTensor &table = require(module + ".weight", {"BF16", "F16"}, {vocabulary, hidden});
    image_.descriptor(floatType(table), vocabulary, hidden, {}, {table.bytes, 0, 0}, module);
    image_.copy(rows(module + ".weight", table, floatType(table), vocabulary, table.bytes / vocabulary));
  }

  // A section of a family's images from its sources (planTargetImages), in
  // the form its kind takes.
  void section(const gguf::Section &section, const std::vector<SectionSource> &sources) {
    using Kind = gguf::Section::Kind;
    // The weights of a norm without any, which no source holds.
    if (section.kind == Kind::Ones) return image_.values(std::vector<float>(section.rows, 1.0F));
    const bool gathers = section.kind == Kind::Values || section.kind == Kind::Quantized;
    if (section.kind == Kind::RoutedExperts ? sources.size() != 3
                                            : sources.empty() || (sources.size() > 1 && !gathers))
      throw WeightStoreError("no source of the checkpoint holds " + section.name);
    const SectionSource &source = sources.front();
    // The weights of a norm its model's code states, which no tensor holds,
    // times its factor, each product rounded once.
    if (section.kind == Kind::Norm && source.value)
      return image_.values(std::vector<float>(section.rows, float(double{*source.value} * section.factor)));
    // A float tensor, router or small projection a tensor holds, rather than
    // a module's tensors, is its rows as stored.
    const bool tensor = checkpoint_.find(source.name) != nullptr;
    switch (section.kind) {
    case Kind::Norm:
    case Kind::Values: return sectionValues(section, sources);
    case Kind::Quantized: return sectionProjection(sources, section.rows, section.columns);
    case Kind::FloatTensor:
      return tensor ? sectionFloatTensor(source, section.rows, section.columns)
                    : moduleFloatTensor(source, section.rows, section.columns);
    case Kind::SmallProjection:
      return tensor ? sectionFloatTensor(source, section.rows, section.columns)
                    : sectionSmallProjection(source, section.rows, section.columns);
    case Kind::Router:
      return tensor ? sectionFloatTensor(source, section.rows, section.columns)
                    : floatSegment(source.name, section.rows, 0, section.rows, section.columns);
    case Kind::RoutedExperts: return sectionExperts(sources, section.rows, section.columns);
    case Kind::Ones: return;
    }
  }

  [[nodiscard]] gguf::Image finish() {
    gguf::Image image = image_.finish();
    image.streamedRows = streamedRows_;
    return image;
  }

private:
  // A Norm or Values section of `section.rows` values: the F32 values of its
  // sources' rows, gathered in order, a BF16 tensor's widened (a Norm's as
  // the image holds norms), or of one transposed source's matrix; a Norm's
  // of one source times its factor (ScaledNorm), or of one centered source
  // their 1 + w (CenteredNorm).
  void sectionValues(const gguf::Section &section, const std::vector<SectionSource> &sources) {
    const SectionSource &first = sources.front();
    const bool norm = section.kind == gguf::Section::Kind::Norm, scaled = section.factor != 1.0;
    // Muse Glimmer's centered and scaled norms are whole vectors. Widen
    // F16 directly, preserving the checkpoint values before either operation.
    if (scaled || first.centered) {
      if (!norm || (scaled && first.centered) || sources.size() != 1 || first.transposed || first.reversed ||
          first.windows != 1 || first.window || first.first || first.rows)
        throw WeightStoreError("source tensor type or shape does not match: " + first.name);
      return normWeight(first.name, section.rows, scaled ? Conversion::ScaledNorm : Conversion::CenteredNorm,
                        section.factor);
    }
    std::vector<TensorRows> parts;
    uint64_t values = 0;
    for (const SectionSource &source : sources) {
      parts.push_back(floatSourceRows(source));
      values += parts.back().rows * parts.back().imageRowBytes() / valueBytes(parts.back());
    }
    const bool transposed = first.transposed, bfloat16 = parts.front().type == ggml::kBF16;
    if (values != section.rows || (transposed && sources.size() > 1) ||
        std::ranges::any_of(parts, [&](const TensorRows &part) { return part.type != parts.front().type; }) ||
        std::ranges::any_of(sources, [&](const SectionSource &part) { return !transposed && part.windows != 1; }))
      throw WeightStoreError("source tensor type or shape does not match: " + first.name);
    image_.gather(parts,
                  transposed ? Conversion::TransposeToFloat32
                  : !bfloat16 ? Conversion::None
                  : norm      ? norms_
                              : Conversion::WidenToFloat32);
  }

  // A Quantized section [rows, columns]: the planes of its sources' rows of
  // their modules' projection rows (projectionRows), one source's after
  // another's: one source's from its first row on, several sources' each its
  // rows, laid out as a GGUF's gathered rows are
  // (gguf::ImageBuilder::gatheredPlanes).
  void sectionProjection(const std::vector<SectionSource> &sources, uint64_t rows, uint64_t columns) {
    std::vector<TensorRows> parts;
    uint64_t gathered = 0;
    for (const SectionSource &source : sources) {
      const uint64_t count = sources.size() == 1 ? rows : source.rows;
      parts.push_back(moduleRows(source, count, columns, projectionRows(source.name, moduleRows(source), columns)));
      gathered += count;
    }
    if (gathered != rows) throw WeightStoreError("source tensor type or shape does not match: " + sources.front().name);
    image_.gatheredPlanes(std::move(parts), columns);
  }

  // A FloatTensor section [rows, columns]: its source's F32 or BF16 rows as
  // a float kernel runs them after their descriptor (floatKernelRows; a
  // widened source's BF16 rows as F32, and its F32 as stored), or the F32
  // values of a transposed source.
  void sectionFloatTensor(const SectionSource &source, uint64_t rows, uint64_t columns) {
    const TensorRows part = floatSourceRows(source);
    const uint64_t partColumns = part.imageRowBytes() / valueBytes(part);
    if (source.transposed ? part.rows != columns || partColumns != rows : part.rows != rows || partColumns != columns)
      throw WeightStoreError("source tensor type or shape does not match: " + source.name);
    if (!source.transposed && !(source.widened && part.type == ggml::kBF16))
      return floatKernelRows(checkpoint_.require(source.name), part, rows, columns, source.name, !source.widened);
    image_.descriptor(ggml::kF32, rows, columns, {}, {rows * columns * 4, 0, 0}, source.name);
    image_.copy(part, source.transposed ? Conversion::TransposeToFloat32 : Conversion::WidenToFloat32);
  }

  // A FloatTensor section [rows, columns] of its source's rows of a module
  // (Inkling 2's sinks): of an unquantized one its F32 or BF16 rows as stored
  // after their descriptor, of a quantized one their F32 values, as a GGUF's
  // (gguf::Builder::floatTensor).
  void moduleFloatTensor(const SectionSource &source, uint64_t rows, uint64_t columns) {
    if (const std::optional<TensorRows> quantizedRows = quantized(source.name, moduleRows(source), columns)) {
      image_.descriptor(ggml::kF32, rows, columns, {}, {rows * columns * sizeof(float), 0, 0}, source.name);
      image_.copy(moduleRows(source, rows, columns, *quantizedRows), Conversion::DequantizeToFloat32);
      return;
    }
    SectionSource weight = source;
    weight.name += ".weight";
    sectionFloatTensor(weight, rows, columns);
  }

  // A SmallProjection section [rows, columns] of fewer rows than a plane
  // tile: its source's rows of a quantized module as planes, zero rows past
  // them to a whole tile, or of an unquantized one as its F32 or BF16 rows as
  // stored after their descriptor.
  void sectionSmallProjection(const SectionSource &source, uint64_t rows, uint64_t columns) {
    if (const std::optional<TensorRows> quantizedRows = quantized(source.name, moduleRows(source), columns)) {
      const TensorRows part = moduleRows(source, rows, columns, *quantizedRows);
      Repack repack = image_.planes(gguf_format_of(part.type), gguf::tiledRows(rows), columns, source.name);
      repack.sources.push_back(part);
      image_.repack(std::move(repack));
      return;
    }
    SectionSource weight = source;
    weight.name += ".weight";
    sectionFloatTensor(weight, rows, columns);
  }

  // A RoutedExperts section of `experts` experts `width` wide: the planes of
  // its sources' gate, up and down rows of their modules' experts
  // (projectionRows), each of a source's column window of its rows (the
  // window of a row pair Inkling 2's release interleaves gate and up in), and
  // their expert scales (expertScaleValues).
  void sectionExperts(const std::vector<SectionSource> &sources, uint64_t experts, uint64_t width) {
    const uint64_t hidden = geometry_.hiddenSize;
    std::array<gguf::ImageBuilder::ExpertScales, 3> scales;
    for (size_t projection = 0; projection < sources.size(); ++projection) {
      const SectionSource &source = sources[projection];
      const uint64_t rows = projection == 2 ? hidden : width, columns = projection == 2 ? width : hidden;
      TensorRows part = projectionRows(source.name, source.windows * rows, columns, experts, 0, true);
      if (part.scale.rowsPerValue % source.windows || !source.windows || source.window >= source.windows)
        throw WeightStoreError("source tensor type or shape does not match: " + source.name);
      part.rows /= source.windows;
      part.rowBytes *= source.windows;
      part.float16RowBytes *= source.windows;
      part.scale.rowsPerValue /= source.windows;
      part.windows = source.windows;
      part.window = source.window;
      Repack repack = image_.expertPlanes(gguf_format_of(part.type), experts * rows, columns, source.name);
      repack.sources.push_back(std::move(part));
      image_.expertRepack(std::move(repack));
      scales[projection] = expertScaleValues(source.name, experts);
    }
    image_.expertScales(experts, scales);
  }

  // The bytes of each value of F32 or BF16 rows.
  static uint64_t valueBytes(const TensorRows &rows) { return rows.type == ggml::kBF16 ? 2 : 4; }

  // The rows a source takes of its F32 or BF16 tensor, read as rows of its
  // last dimension's values, trailing dimensions of 1 aside (MLX's
  // convolution weights, [channels, taps, 1]): rows [first, first + rows)
  // (all from first for 0), in reverse with `reversed`, each its column
  // window.
  TensorRows floatSourceRows(const SectionSource &source) const {
    const SourceTensor &tensor = checkpoint_.require(source.name);
    const uint32_t type = tensor.dtype == "BF16" ? ggml::kBF16 : ggml::kF32;
    const auto last = std::find_if(tensor.shape.rbegin(), tensor.shape.rend(), [](uint64_t size) { return size != 1; });
    const uint64_t columns = tensor.shape.empty() ? 0 : last == tensor.shape.rend() ? 1 : *last,
                   rowBytes = columns * (type == ggml::kBF16 ? 2 : 4), all = rowBytes ? tensor.bytes / rowBytes : 0;
    const uint64_t rows = source.rows ? source.rows : all - std::min(all, source.first);
    if ((tensor.dtype != "BF16" && tensor.dtype != "F32") || !rows || source.first + rows > all ||
        !source.windows || source.window >= source.windows || columns % source.windows)
      throw WeightStoreError("source tensor type or shape does not match: " + source.name);
    TensorRows result = this->rows(source.name, tensor, type, rows, rowBytes);
    result.first = source.first;
    result.order.reversed = source.reversed;
    result.windows = source.windows;
    result.window = source.window;
    return result;
  }

  // The rows of a module's weight (the first dimension of its .weight, or of
  // its .weight_packed where a packed checkpoint keeps its codes apart), of
  // which a source takes a part.
  uint64_t moduleRows(const SectionSource &source) const {
    const SourceTensor *packed = checkpoint_.find(source.name + ".weight_packed");
    const SourceTensor &weight =
        packed && !checkpoint_.find(source.name + ".weight") ? *packed : checkpoint_.require(source.name + ".weight");
    if (weight.shape.size() != 2) throw WeightStoreError("source tensor type or shape does not match: " + source.name);
    return weight.shape.front();
  }
  // Rows [first, first + rows) of a module's rows `all` (a source's part of
  // them), which it takes whole.
  static TensorRows moduleRows(const SectionSource &source, uint64_t rows, uint64_t columns, TensorRows all) {
    if (source.transposed || source.windows != 1 || source.first + rows > all.rows || !columns)
      throw WeightStoreError("source tensor type or shape does not match: " + source.name);
    all.first = source.first;
    all.rows = rows;
    return all;
  }

  // The expert scales of a routed experts module (gguf::ImageBuilder::
  // expertScales), each expert's NVFP4 global scale: Inkling 2's release's
  // _weight_amax over its _weight_outer_scale_denominator, as llama.cpp's
  // converter divides them (into the .scale of its GGUFs, bit for bit), MLX's
  // global_scale over the 6 * 448 its dequantization divides it by (the
  // release's amax, which its converters keep), or mlx-lm's weight_scale_2
  // as stored; 1s for experts of any other format, and of a checkpoint of
  // headers alone, whose values the plan does not read.
  std::vector<float> expertScaleValues(const std::string &module, uint64_t experts) const {
    // The F32 values of a tensor of `count` values ([count], or one of shape []).
    const auto values = [&](const std::string &name, uint64_t count) {
      std::vector<float> result(count, 1.0F);
      const SourceTensor &tensor = count == 1 ? scalar(name, {"F32"}) : require(name, {"F32"}, {count});
      if (checkpoint_.holdsValues())
        tensor.read(0, {reinterpret_cast<uint8_t *>(result.data()), count * sizeof(float)});
      return result;
    };
    std::vector<float> scales(experts, 1.0F);
    float divisor = 1.0F;
    if (checkpoint_.find(module + "_weight_amax")) {
      scales = values(module + "_weight_amax", experts);
      divisor = values(module + "_weight_outer_scale_denominator", 1).front();
    } else if (checkpoint_.find(module + ".global_scale")) {
      scales = values(module + ".global_scale", experts);
      divisor = kMlxNvfp4ScaleRange;
    } else if (checkpoint_.find(module + ".weight_scale_2")) {
      scales = values(module + ".weight_scale_2", experts);
    }
    for (float &scale : scales) {
      scale /= divisor;
      if (!std::isfinite(scale)) throw WeightStoreError("non-finite expert scale of " + module);
    }
    return scales;
  }
  const SourceTensor &require(const std::string &name, std::initializer_list<std::string_view> dtypes,
                              const std::vector<uint64_t> &shape) const {
    return requireTensor(checkpoint_, name, dtypes, shape);
  }

  static TensorRows rows(const std::string &name, const SourceTensor &tensor, uint32_t type, uint64_t count,
                         uint64_t rowBytes) {
    return {name, type, tensor.offset, count, rowBytes, {}, tensor.file};
  }

  // A norm's weight, a bf16 one as stored or converted as `conversion` says.
  // An F32 or F16 one loads into the same values (Qwen's BF16 release of
  // Qwen3.5-122B-A10B and its GPTQ release keep their GDN gated norms in
  // F32, AWQ's and GPTQ's F16 checkpoints every norm in F16): narrowed to the
  // bf16 values they must equal where the image holds norms as stored, as
  // stored where it widens an F32 one to F32, else as converted. A plan of
  // headers alone holds norms as stored (normStorage), so a type refused
  // there would refuse before any download a checkpoint its files load.
  void normWeight(const std::string &name, uint64_t elements, Conversion conversion, double factor = 1.0) {
    const SourceTensor &tensor = require(name, {"BF16", "F16", "F32"}, {elements});
    const uint32_t type = floatType(tensor);
    image_.copy(rows(name, tensor, type, 1, tensor.bytes),
                type == ggml::kBF16                                               ? conversion
                : conversion == Conversion::None                                  ? Conversion::NarrowToBfloat16
                : type == ggml::kF32 && conversion == Conversion::WidenToFloat32 ? Conversion::None
                                                                                  : conversion,
                factor);
  }

  // A tensor's bf16 values, which the kernels read: a BF16 tensor as stored,
  // an F16 one's values, each exactly a bf16 value (AWQ's and GPTQ's F16
  // checkpoints cast bf16 weights), else refused as they are written. Its
  // header shows its type, not its values: a plan of headers alone takes it
  // (the installer's check), and the start that loads it refuses a value
  // bf16 does not hold.
  void bfloat16Values(const std::string &name, std::vector<uint64_t> shape) {
    const SourceTensor &tensor = require(name, {"BF16", "F16"}, std::move(shape));
    if (tensor.dtype == "BF16") return image_.copy(rows(name, tensor, ggml::kBF16, 1, tensor.bytes));
    image_.copy(rows(name, tensor, ggml::kF16, 1, tensor.bytes), Conversion::NarrowToBfloat16);
  }

  // The ggml type of a BF16, F16 or F32 tensor.
  static uint32_t floatType(const SourceTensor &tensor) {
    return tensor.dtype == "BF16" ? ggml::kBF16 : tensor.dtype == "F16" ? ggml::kF16 : ggml::kF32;
  }

  // The rows a projection's planes take of a module of `experts` [rows,
  // columns] matrices: its quantization's native rows, or those
  // gguf::float16Planes takes of its BF16 or F16 weight's values, as a GGUF's
  // 16-bit tensors load (`routed` experts' as theirs, a stack of them or one
  // expert's module): rows of the `planeColumns` inputs the planes hold, a
  // column window's where they hold windows of each row, whole native blocks
  // of their format (requireWholeBlocks).
  TensorRows projectionRows(const std::string &module, uint64_t rows, uint64_t columns, uint64_t experts = 1,
                            uint64_t planeColumns = 0, bool routed = false) const {
    if (const auto *fitq = checkpoint_.fitq())
      if (const auto matrix = fitq->matrix(module + ".weight")) return fitqRows(module, rows, columns, *matrix);
    if (const std::optional<TensorRows> source = quantized(module, rows, columns, experts)) return *source;
    std::vector<uint64_t> shape{rows, columns};
    if (experts > 1) shape.insert(shape.begin(), experts);
    return float16Rows(module, require(module + ".weight", {"BF16", "F16"}, shape),
                       planeColumns ? planeColumns : columns, routed, options_);
  }

  [[nodiscard]] static TensorRows fitqRows(const std::string &name, uint64_t rows, uint64_t columns,
                                           const FitqMatrix &matrix) {
    if (matrix.rows != rows || matrix.columns != columns)
      throw WeightStoreError("FITQ tensor does not match model geometry: " + name);
    const uint32_t type = matrix.kind == FitqMatrixKind::Int8Row ? kQuantFormats[GGUF_FMT_Q80].ggml_type : ggml::kBF16;
    return TensorRows{.name = name, .type = type, .rows = rows, .rowBytes = fitqRowBytes(matrix),
                      .fitq = std::make_shared<FitqMatrix>(matrix)};
  }

  // The rows the planes take of the BF16 or F16 `weight` of `module`, its
  // rows of its last dimension's values, as gguf::float16Planes takes them
  // as `options` says: rows of the `width` inputs the planes hold, whole
  // native blocks of their format (requireWholeBlocks).
  TensorRows float16Rows(const std::string &module, const SourceTensor &weight, uint64_t width, bool routed,
                         const gguf::PlanOptions &options) const {
    const uint64_t columns = weight.shape.back();
    const TensorRows source =
        gguf::float16Planes(this->rows(module, weight, weight.dtype == "BF16" ? ggml::kBF16 : ggml::kF16,
                                       weight.bytes / (columns * 2), columns * 2),
                            width, routed, options);
    requireWholeBlocks(module, gguf_format_of(source.type), width);
    return source;
  }

  // The module's native rows when the checkpoint holds it quantized, in the
  // format its tensors hold (metal/abi/QuantFormat.h); none when the
  // checkpoint holds the module's weight unquantized; a module without a
  // weight is a missing source tensor. MLX's format is the one
  // MLX infers from codes [experts, rows, columns * bits / 32] (U32) and
  // scales [experts, rows, columns / group size]: bf16 or f16, the type of
  // the weights MLX quantized, with biases of that type (affine, whose
  // native rows hold them as bf16: readRepackRows), uint8 E8M0 exponents
  // (mxfp4, 4 bits in groups of 32, or mxfp8, 8 bits in groups of 32) or
  // uint8 E4M3 scales (nvfp4, 4 bits in groups of 16). Model Optimizer's,
  // compressed-tensors' and transformers' fine-grained FP8 (floatQuantized)
  // is the one their tensor types state; the integers of GPTQ, AWQ,
  // AutoRound and compressed-tensors' pack-quantized (integerQuantized) a
  // zero-point format; Meta's fractional_q4 (fractionalQuantized) Q4_K.
  std::optional<TensorRows> quantized(const std::string &module, uint64_t rows, uint64_t columns,
                                      uint64_t experts = 1) const {
    if (const auto *fitq = checkpoint_.fitq()) {
      const auto matrix = fitq->matrix(module + ".weight");
      if (matrix && matrix->kind == FitqMatrixKind::Int8Row) return fitqRows(module, rows, columns, *matrix);
      return std::nullopt;
    }
    if (experts == 1 && checkpoint_.find(module + ".weight_offset"))
      return fractionalQuantized(checkpoint_, module, rows, columns);
    const SourceTensor *packed = checkpoint_.find(module + ".weight_packed");
    if (experts == 1 && (checkpoint_.find(module + ".qweight") || (packed && packed->dtype == "I32")))
      return integerQuantized(module, rows, columns);
    if (experts == 1 && (checkpoint_.find(module + ".weight_scale") || checkpoint_.find(module + ".weight_scale_inv")))
      return floatQuantized(module, rows, columns);
    if (experts > 1 && checkpoint_.find(module + "_weight")) return releaseExperts(module, rows, columns, experts);
    const SourceTensor &codes = checkpoint_.require(module + ".weight");
    const SourceTensor *scales = checkpoint_.find(module + ".scales");
    if (!scales) return std::nullopt;
    std::vector<uint64_t> leading{rows};
    if (experts > 1) leading.insert(leading.begin(), experts);
    const auto shaped = [&](const SourceTensor &tensor) {
      return tensor.shape.size() == leading.size() + 1 &&
             std::equal(leading.begin(), leading.end(), tensor.shape.begin()) && tensor.shape.back();
    };
    if (codes.dtype != "U32" || !shaped(codes) || !shaped(*scales) || columns % scales->shape.back() ||
        codes.shape.back() * 32 % columns)
      throw WeightStoreError("source tensor type or shape does not match: " + module);
    const uint64_t group = columns / scales->shape.back(), bits = codes.shape.back() * 32 / columns;
    // The mode MLX infers from the scales: bf16 or f16 affine's, uint8
    // nvfp4's in groups of 16, mxfp8's of 8 bits and mxfp4's otherwise.
    const bool affine = scales->dtype == "BF16" || scales->dtype == "F16";
    const std::string_view mode = affine                  ? "affine"
                                  : scales->dtype != "U8" ? ""
                                  : group == 16           ? "nvfp4"
                                  : bits == 8             ? "mxfp8"
                                                          : "mxfp4";
    uint32_t format = mlxFormat(mode, uint32_t(bits), uint32_t(group));
    if (format == GGUF_FMT_NVFP4) format = nvfp4Form(columns);
    const SourceTensor *biases = affine ? &require(module + ".biases", {scales->dtype}, scales->shape) : nullptr;
    if (format == GGUF_FMT_COUNT)
      throw WeightStoreError(module + " is " + std::to_string(bits) + "-bit in groups of " + std::to_string(group) +
                             " with " + scales->dtype + " scales; MLX weights load as " +
                             std::string(kMlxAffineFormats) + " with bf16 or f16 scales, or as " +
                             std::string(kMlxFloatFormats));
    requireWholeBlocks(module, format, columns);
    TensorRows result{module, kQuantFormats[format].ggml_type, 0, experts * rows,
                      ggufRowBytes(kQuantFormats[format], columns), {}, codes.file, {&codes, scales, biases}};
    result.safetensors.scalesFloat16 = affine && scales->dtype == "F16";
    // A projection's nvfp4 global scale, which converters that keep NVIDIA's
    // codes write: MLX's global_scale (over 6 * 448) or ModelOpt's
    // weight_scale_2, its native rows' g (experts take theirs as their expert
    // scales, expertScaleValues).
    const bool global = checkpoint_.find(module + ".global_scale") != nullptr;
    if (mode == "nvfp4" && experts == 1 && (global || checkpoint_.find(module + ".weight_scale_2"))) {
      const SourceTensor &g = scalar(module + (global ? ".global_scale" : ".weight_scale_2"), {"F32"});
      result.scale = {g.file, g.offset, g.bytes, rows, false, false, global ? kMlxNvfp4ScaleRange : 1.0F};
    }
    return result;
  }

  // A module's native rows as Inkling 2's release stores its routed experts
  // (its hf_quant_config.json's quant_method inkling2): `<module>_weight`
  // [experts, rows, ...] beside `<module>_weight_scale`, NVFP4's U8 codes, two
  // a byte, with F8_E4M3 scales per 16 elements, or MXFP8's F8_E4M3 values
  // with U8 E8M0 exponents per 32. An NVFP4 expert's global scale is its
  // expert scale (expertScaleValues), so its native rows' g is 1.
  TensorRows releaseExperts(const std::string &module, uint64_t rows, uint64_t columns, uint64_t experts) const {
    const SourceTensor &codes = checkpoint_.require(module + "_weight");
    const bool nvfp4 = codes.dtype == "U8";
    const uint32_t format = nvfp4 ? nvfp4Form(columns) : GGUF_FMT_MXFP8;
    require(module + "_weight", {nvfp4 ? "U8" : "F8_E4M3"}, {experts, rows, nvfp4 ? columns / 2 : columns});
    const SourceTensor &scales = require(module + "_weight_scale", {nvfp4 ? "F8_E4M3" : "U8"},
                                         {experts, rows, columns / (nvfp4 ? 16 : 32)});
    requireWholeBlocks(module, format, columns);
    return {module, kQuantFormats[format].ggml_type, 0, experts * rows, ggufRowBytes(kQuantFormats[format], columns),
            {}, codes.file, {&codes, &scales}};
  }

  // A module's native rows in NVFP4, FP8, MXFP4 or MXFP8 as Model Optimizer,
  // compressed-tensors and transformers' fine-grained FP8 store them. NVFP4:
  // U8 codes [rows, columns / 2] (element e in bits 4 (e % 2) of byte e / 2)
  // and F8_E4M3 scales [rows, columns / 16] beside the tensor scale g, Model
  // Optimizer's .weight with g its F32 weight_scale_2, compressed-tensors'
  // .weight_packed with g the reciprocal of its F32 weight_global_scale. FP8:
  // F8_E4M3 values [rows, columns] times an F32 or BF16 g (fp8Scale). MXFP4
  // and MXFP8 (compressed-tensors' mxfp4-pack-quantized and mxfp8-quantized,
  // Model Optimizer's MXFP8): compressed-tensors' U8 .weight_packed codes, as
  // NVFP4's, or FP8's F8_E4M3 values with a U8 weight_scale [rows, columns /
  // 32] of E8M0 exponents e, each 32 values'
  // scale 2^(e - 127) (compressed-tensors' decompress_mx_scale), as MLX's
  // mxfp4 and mxfp8 hold them, codes and exponents alike. Input scales, which
  // scale activations, play no part in weights-only kernels.
  TensorRows floatQuantized(const std::string &module, uint64_t rows, uint64_t columns) const {
    const bool packed = checkpoint_.find(module + ".weight_packed") != nullptr;
    const std::string codes = module + (packed ? ".weight_packed" : ".weight");
    const SourceTensor &weight = checkpoint_.require(codes);
    SafetensorsSource source{&weight};
    gguf::TensorScale g;
    uint32_t format;
    const bool mxfp4 = packed && weight.dtype == "U8", mxfp8 = !packed && weight.dtype == "F8_E4M3";
    // Fine-grained FP8 keeps its block scales in weight_scale_inv alone.
    const SourceTensor *exponents = checkpoint_.find(module + ".weight_scale");
    if ((mxfp4 || mxfp8) && exponents && exponents->dtype == "U8") {
      format = mxfp4 ? GGUF_FMT_MXFP4 : GGUF_FMT_MXFP8;
      require(codes, {weight.dtype}, {rows, mxfp4 ? columns / 2 : columns});
      source.scales = &require(module + ".weight_scale", {"U8"}, {rows, columns / 32});
      requireWholeBlocks(module, format, columns);
      return {module, kQuantFormats[format].ggml_type, 0, rows, ggufRowBytes(kQuantFormats[format], columns), {},
              weight.file, source};
    }
    if (weight.dtype == "U8") {
      format = nvfp4Form(columns);
      require(codes, {"U8"}, {rows, columns / 2});
      source.scales = &require(module + ".weight_scale", {"F8_E4M3"}, {rows, columns / 16});
      const SourceTensor &scale = scalar(module + (packed ? ".weight_global_scale" : ".weight_scale_2"), {"F32"});
      g = {scale.file, scale.offset, scale.bytes, rows, false, packed};
    } else if (weight.dtype == "F8_E4M3" && !packed) {
      require(codes, {"F8_E4M3"}, {rows, columns});
      g = fp8Scale(module, rows, columns);
      format = g.blocks ? GGUF_FMT_FP8128 : fp8Form(columns);
    } else {
      throw WeightStoreError(codes + " is " + weight.dtype + "; Splash loads NVFP4 (U8 codes) and FP8 (F8_E4M3 "
                             "values) as Model Optimizer, compressed-tensors and transformers store them");
    }
    requireWholeBlocks(module, format, columns);
    TensorRows result{module, kQuantFormats[format].ggml_type, 0, rows, ggufRowBytes(kQuantFormats[format], columns),
                      {}, weight.file, source};
    result.scale = g;
    return result;
  }

  // The g an FP8 module's [rows, columns] F8_E4M3 values are multiplied by:
  // an F32 or BF16 weight_scale (Model Optimizer's, compressed-tensors') or
  // weight_scale_inv (transformers' fine-grained FP8, as Qwen's FP8 releases
  // and Model Optimizer's FP8_PB_WO store it), of one value for the tensor,
  // [rows, 1] for each row (compressed-tensors' channel strategy), or
  // [ceil(rows / 128), columns / 128] for each 128 x 128 block (fine-grained
  // FP8's weight_block_size [128, 128], compressed-tensors' block strategy;
  // Model Optimizer exports FP8_PB_WO's [ceil(rows / 128), 1, columns / 128,
  // 1]), whose rows load as FP8_128 (TensorScale::blocks). A scale whose shape
  // is none of these is refused.
  gguf::TensorScale fp8Scale(const std::string &module, uint64_t rows, uint64_t columns) const {
    using Shape = std::vector<uint64_t>;
    const std::string name =
        module + (checkpoint_.find(module + ".weight_scale_inv") ? ".weight_scale_inv" : ".weight_scale");
    const SourceTensor &tensor = checkpoint_.require(name);
    const uint64_t blockRows = (rows + kFp8ScaleBlock - 1) / kFp8ScaleBlock, blocks = columns / kFp8ScaleBlock;
    uint64_t rowsPerValue = 0, rowBlocks = 0;
    if (tensor.shape.empty() || tensor.shape == Shape{1}) {
      rowsPerValue = rows;
    } else if (tensor.shape == Shape{rows, 1}) {
      rowsPerValue = 1;
    } else if (columns % kFp8ScaleBlock == 0 &&
               (tensor.shape == Shape{blockRows, blocks} || tensor.shape == Shape{blockRows, 1, blocks, 1})) {
      rowsPerValue = kFp8ScaleBlock;
      rowBlocks = blocks;
    }
    if ((tensor.dtype != "F32" && tensor.dtype != "BF16") || !rowsPerValue)
      throw WeightStoreError("source tensor type or shape does not match: " + name);
    return {tensor.file, tensor.offset, tensor.bytes, rowsPerValue, tensor.dtype == "BF16", false, 1.0F, rowBlocks};
  }

  // A module's native rows in a zero-point format (metal/abi/QuantFormat.h)
  // as GPTQ, AWQ, AutoRound and compressed-tensors' pack-quantized store them
  // (gguf::IntegerLayout), checked against the declared packing and group
  // size: compressed-tensors' I32 .weight_packed [rows, columns b / 32],
  // F16 or BF16 .weight_scale [rows, groups], unless symmetric I32
  // .weight_zero_point [rows b / 32, groups] and, ordered by activation
  // groups, I32 .weight_g_idx [columns]; GPTQ's I32 .qweight [columns b / 32,
  // rows], F16 or BF16 .scales [groups, rows], I32 .qzeros [groups, rows b /
  // 32] and maybe I32 .g_idx [columns]; AWQ's .qweight [columns, rows b /
  // 32] beside GPTQ's .scales and .qzeros. Its format takes groups of the
  // largest of 128, 64 and 32 elements that divides the checkpoint's (a
  // channel's, of every column, too), each its column group's scale and zero
  // point.
  TensorRows integerQuantized(const std::string &module, uint64_t rows, uint64_t columns) const {
    SafetensorsSource source;
    const SourceTensor *qweight = checkpoint_.find(module + ".qweight");
    if ((qweight && checkpoint_.find(module + ".weight_packed")) || checkpoint_.find(module + ".weight") ||
        checkpoint_.find(module + (qweight ? ".weight_zero_point" : ".qzeros")))
      throw WeightStoreError(module + " mixes weight or zero point packings");
    const SourceTensor &codes = qweight ? *qweight : checkpoint_.require(module + ".weight_packed");
    const SourceTensor &scales = checkpoint_.require(module + (qweight ? ".scales" : ".weight_scale"));
    const bool awq = qweight && !qweight->shape.empty() && qweight->shape.front() == columns;
    if (checkpoint_.find(module + (qweight ? ".weight_g_idx" : ".g_idx")) ||
        (awq && checkpoint_.find(module + ".g_idx")))
      throw WeightStoreError(module + " has a column index of another packing");
    source.layout = !qweight ? gguf::IntegerLayout::Rows : awq ? gguf::IntegerLayout::Awq : gguf::IntegerLayout::Gptq;
    // The code bits and the groups of a row, from the codes' and scales' shapes.
    uint64_t bits = 0, groups = 0;
    if (codes.shape.size() == 2 && scales.shape.size() == 2 && rows && columns) {
      bits = (!qweight ? codes.shape[1] * 32 / columns : awq ? codes.shape[1] * 32 / rows : codes.shape[0] * 32 / columns);
      groups = qweight ? scales.shape[0] : scales.shape[1];
    }
    if ((bits != 4 && bits != 8) || (awq && bits != 4) || !groups || columns % 32)
      throw WeightStoreError(module + " is " + std::to_string(bits) + "-bit; integer weights load as 4 or 8 bits "
                             "(AWQ's 4) in groups of a multiple of 32 elements or of whole rows");
    const uint64_t packedRows = rows * bits / 32, packedColumns = columns * bits / 32;
    if (!qweight) {
      source.codes = &require(module + ".weight_packed", {"I32"}, {rows, packedColumns});
      source.scales = &require(module + ".weight_scale", {"F16", "BF16"}, {rows, groups});
      if (checkpoint_.find(module + ".weight_zero_point"))
        source.zeros = &require(module + ".weight_zero_point", {"I32"}, {packedRows, groups});
      if (checkpoint_.find(module + ".weight_g_idx"))
        source.groups = &require(module + ".weight_g_idx", {"I32"}, {columns});
    } else {
      source.codes = &require(module + ".qweight", {"I32"}, awq ? std::vector<uint64_t>{columns, packedRows}
                                                                : std::vector<uint64_t>{packedColumns, rows});
      source.scales = &require(module + ".scales", {"F16", "BF16"}, {groups, rows});
      source.zeros = &require(module + ".qzeros", {"I32"}, {groups, packedRows});
      if (!awq && checkpoint_.find(module + ".g_idx")) source.groups = &require(module + ".g_idx", {"I32"}, {columns});
    }
    if (source.zeros && rows * bits % 32)
      throw WeightStoreError(module + " does not hold whole words of packed zero points");
    // An incomplete last group stores one scale too. 512 columns with four
    // scales can mean groups of 128 or 160. Trust only a declared packing
    // consistent with all the tensors. When multiple declarations fit, an
    // index can disambiguate their boundaries, never their zero convention.
    const auto declared = [&](std::string_view name) {
      return std::ranges::equal_range(options_.integerSchemes, name, {}, &gguf::IntegerScheme::module);
    };
    auto schemes = declared(module);
    if (schemes.empty()) schemes = declared({});
    bool symmetric = false;
    for (const gguf::IntegerScheme &scheme : schemes) {
      if (scheme.layout != source.layout || scheme.bits != bits) continue;
      const uint64_t group = scheme.group ? std::min<uint64_t>(columns, scheme.group) : columns;
      if ((columns + group - 1) / group != groups) continue;
      if (scheme.zeroPoints != bool(source.zeros) || (source.group && symmetric != scheme.symmetric))
        throw WeightStoreError(module + " zero points disagree with its quantization_config");
      if (source.group && source.group != group && !source.groups)
        throw WeightStoreError(module + " holds " + std::to_string(groups) + " groups of " + std::to_string(columns) +
                               " columns: multiple declared group sizes match without a g_idx");
      symmetric = scheme.symmetric;
      source.group = std::gcd(source.group, group);
    }
    if (!source.group)
      throw WeightStoreError(module + " has no matching integer packing, bit width and group size in quantization_config");
    // Symmetric GPTQ exporters store either the midpoint or one less.
    // Validate the tensor above, then use the same implicit midpoint as symmetric rows.
    if (symmetric) source.zeros = nullptr;
    uint32_t formatGroup = 128;
    while (formatGroup > 32 && (columns % formatGroup || source.group % formatGroup)) formatGroup /= 2;
    const uint32_t format = quant_zero_point_format_of(uint32_t(bits), formatGroup);
    requireWholeBlocks(module, format, columns);
    return {module, kQuantFormats[format].ggml_type, 0, rows, ggufRowBytes(kQuantFormats[format], columns), {},
            codes.file, source};
  }

  // A tensor of one value, of shape [] or [1].
  const SourceTensor &scalar(const std::string &name, std::initializer_list<std::string_view> dtypes) const {
    return require(name, dtypes,
                   checkpoint_.require(name).shape.empty() ? std::vector<uint64_t>{} : std::vector<uint64_t>{1});
  }

  // The F32 values of a [rows, columns] module at `destination`: its
  // quantization's values, or its bf16, F16 or F32 weight.
  void floatRows(const Source &module, uint64_t rows, uint64_t columns, uint64_t destination) {
    const uint64_t all = module.moduleRows ? module.moduleRows : rows;
    if (const std::optional<TensorRows> source = quantized(module.module, all, columns)) {
      image_.copyAt(destination, sliced(*source, module, rows), Conversion::DequantizeToFloat32);
      return;
    }
    const SourceTensor &weight = require(module.module + ".weight", {"BF16", "F16", "F32"}, {all, columns});
    const uint32_t type = floatType(weight);
    image_.copyAt(destination, sliced(this->rows(module.module, weight, type, all, weight.bytes / all), module, rows),
                  type == ggml::kF32 ? Conversion::None : Conversion::WidenToFloat32);
  }

  // The `rows` rows of `all`, a module's rows, that `source` takes: all of
  // them, or rows within the moduleRows it holds.
  static TensorRows sliced(TensorRows all, const Source &source, uint64_t rows) {
    if (!source.moduleRows) return all;
    if (source.first > source.moduleRows || rows > source.moduleRows - source.first)
      throw WeightStoreError("source tensor type or shape does not match: " + source.module);
    all.first = source.first;
    all.rows = rows;
    return all;
  }

  const SafetensorsCheckpoint &checkpoint_;
  const QwenTargetDimensions &geometry_;
  const Conversion norms_;
  const gguf::PlanOptions options_;
  gguf::ImageBuilder image_;
  std::optional<gguf::StreamedRows> streamedRows_;
  std::set<std::string, std::less<>> fitqLinearFallback_;
};

// The sections of each image, in their order, which a Builder plans, as
// each family's GGUF walk orders them (GgufImage.cpp): the mixers and FFNs
// every family's layers hold, then each family's layer and head around them,
// and the embedding.
//
// A layer's GDN or attention mixer. The queries' projection holds every
// query head's queries and, gated (attentionGate), its gate.
template <class Walk> void mixer(Walk &b, const QwenTargetDimensions &g, const std::string &prefix, bool full) {
  if (full) {
    const std::string attention = prefix + "self_attn.";
    b.trellisGroup(attention, {"q_proj", "k_proj", "v_proj"});
    const uint64_t kvRows = uint64_t{g.attentionKvHeads} * g.attentionHeadDimension;
    b.projection(attention + "q_proj", (g.attentionGate ? 2ull : 1ull) * g.attentionWidth, g.hiddenSize);
    b.projection(attention + "k_proj", kvRows, g.hiddenSize);
    b.projection(attention + "v_proj", kvRows, g.hiddenSize);
    b.norm(attention + "q_norm", g.attentionHeadDimension);
    b.norm(attention + "k_norm", g.attentionHeadDimension);
    b.projection(attention + "o_proj", g.hiddenSize, g.attentionWidth);
  } else {
    const std::string gdn = prefix + "linear_attn.";
    const bool trellis = b.trellisGroup(gdn, {"in_proj_qkv", "in_proj_z"});
    b.projection(gdn + "in_proj_qkv", g.convolutionDimension, g.hiddenSize);
    b.projection(gdn + "in_proj_z", g.attentionWidth, g.hiddenSize);
    b.alphaBeta(gdn + "in_proj_b", gdn + "in_proj_a", trellis);
    b.convolution(gdn + "conv1d");
    b.decay(gdn + "A_log");
    b.timeBias(gdn + "dt_bias");
    b.gatedNorm(gdn + "norm", g.gdnHeadDimension);
    b.projection(gdn + "out_proj", g.hiddenSize, g.attentionWidth);
  }
}

// Layer `index`'s dense FFN or sparse MoE: a MoE layer's router, routed
// experts and their scales, shared expert of its slices
// (QwenTargetDimensions::sharedExpertSlices: gate and up of slices * width
// rows, down as slices column windows of width inputs) and, where its blocks
// have one, the shared expert's scalar gate; a dense layer's SwiGLU.
template <class Walk> void ffn(Walk &b, const QwenTargetDimensions &g, const std::string &prefix, uint32_t index) {
  const std::string mlp = prefix + "mlp.";
  if (g.isMoeLayer(index)) {
    const uint64_t width = g.expertIntermediateSize, shared = uint64_t{g.sharedExpertSlices} * width;
    const bool trellis = b.trellisExperts(mlp);
    b.floatSegment(mlp + "gate", g.experts, 0, g.experts, g.hiddenSize);
    b.experts(mlp, "gate_proj", width, g.hiddenSize);
    b.experts(mlp, "up_proj", width, g.hiddenSize);
    b.experts(mlp, "down_proj", g.hiddenSize, width);
    b.expertScales(mlp);
    if (trellis) {
      const std::string fused = mlp + "shared_expert.gate_up_proj";
      b.projection({fused, 0, 2 * shared}, shared, g.hiddenSize);
      b.projection({fused, shared, 2 * shared}, shared, g.hiddenSize);
    } else {
      b.projection(mlp + "shared_expert.gate_proj", shared, g.hiddenSize);
      b.projection(mlp + "shared_expert.up_proj", shared, g.hiddenSize);
    }
    b.projection(mlp + "shared_expert.down_proj", g.hiddenSize, width, g.sharedExpertSlices);
    if (g.sharedExpertGate) b.floatTensor(mlp + "shared_expert_gate", 1, g.hiddenSize);
  } else {
    b.projection(mlp + "gate_proj", g.intermediateSize, g.hiddenSize);
    b.projection(mlp + "up_proj", g.intermediateSize, g.hiddenSize);
    b.projection(mlp + "down_proj", g.hiddenSize, g.intermediateSize);
  }
}

// One hyper-connection mix (model/Qwen4Exp.hpp Qwen4HyperWeights): its norm,
// down and up projections and, when it injects, its injection weights as F32
// rows: the modules block_inject_weight beside input_mix_weight_down, or the
// rows input_mix_weight_down holds after the down projection's (Builder::
// sources).
template <class Walk> void hyper(Walk &b, const QwenTargetDimensions &g, const std::string &stem, bool inject) {
  const uint64_t streams = g.streamWidth();
  const auto [down, injection] =
      b.sources(stem + "input_mix_weight_down", g.hyperRank, stem + "block_inject_weight", g.hyperConnections);
  b.norm(stem + "hc_norm", streams);
  b.projection(down, g.hyperRank, streams);
  b.projection(stem + "input_mix_weight_up", streams, g.hyperRank);
  if (inject) b.floatValues(injection, g.hyperConnections, streams);
}

// A layer, by what its geometry holds: before its mixer and its FFN a norm,
// or a hyper-connection mix where the residual is hyper-connected
// (Qwen3.8-Flash-Next's); after the mixer its attention's learned sinks
// (attentionSinks: Flint's self_attn.softmax_offset, one per query head,
// widened to the F32 the GGUF's attn_sinks hold) and a full-attention layer's
// QSA indexer (hasIndexer: its queries and key, rows of index_qk_proj, as
// float segments, which its float projection runs, and their norms); after the
// FFN, the PLE layer's projections, norms and convolution.
template <class Walk> void layer(Walk &b, const QwenTargetDimensions &g, const std::string &p, uint32_t index) {
  const bool full = g.isFullAttentionLayer(index);
  if (g.hyperConnected()) hyper(b, g, p + "attn_hyper_connection.", true);
  else b.norm(p + "input_layernorm", g.hiddenSize);
  mixer(b, g, p, full);
  if (g.attentionSinks) b.floatVector(p + "self_attn.softmax_offset", {g.attentionQueryHeads});
  if (full && g.hasIndexer()) {
    const std::string indexer = p + "self_attn.indexer.";
    const uint64_t queries = uint64_t{g.indexerHeads} * g.indexerHeadDimension;
    b.floatSegment(indexer + "index_qk_proj", queries + g.indexerHeadDimension, 0, queries, g.hiddenSize);
    b.floatSegment(indexer + "index_qk_proj", queries + g.indexerHeadDimension, queries, g.indexerHeadDimension,
                   g.hiddenSize);
    b.norm(indexer + "q_layernorm", g.indexerHeadDimension);
    b.norm(indexer + "k_layernorm", g.indexerHeadDimension);
  }
  if (g.hyperConnected()) hyper(b, g, p + "mlp_hyper_connection.", true);
  else b.norm(p + "post_attention_layernorm", g.hiddenSize);
  ffn(b, g, p, index);
  if (!g.pleWidth() || index != g.pleLayer) return;
  const std::string ple = p + "ple.";
  const uint64_t streams = g.streamWidth();
  b.projection(ple + "key_proj", streams, g.pleWidth());
  b.projection(ple + "value_proj", g.hiddenSize, g.pleWidth());
  b.norm(ple + "norm_key", streams);
  b.norm(ple + "norm_query", streams);
  b.norm(ple + "norm_conv", streams);
  const std::string conv = ple + "conv1d.weight";
  b.floatVector(conv, b.depthwise(conv, streams, g.pleConvolutionTaps));
}

// Walks every image, each through the walker `make(name, layer, type)` makes,
// which `done` takes once walked: the layers', the head's (before its
// projection a norm, or the final hyper-connection mix), the embedding's and,
// where the geometry has a PLE layer, its table's (ple.bin: the table of the
// modules `pleTable` names, Builder::table), whose rows stream with
// streamTable.
template <class Make, class Done>
void walkImages(const QwenTargetDimensions &g, ModuleNames names, const std::vector<std::string> &pleTable,
                bool streamTable, Make make, Done done) {
  for (uint32_t index = 0; index < g.layers; ++index) {
    auto b = make("layer-" + std::to_string(index) + ".bin", index, g.isFullAttentionLayer(index) ? 1u : 0u);
    layer(b, g, modelPrefix(names) + "layers." + std::to_string(index) + ".", index);
    done(b);
  }
  auto head = make("head.bin", g.layers, 2u);
  if (g.hyperConnected()) hyper(head, g, modelPrefix(names) + "hyper_connection_mixer.", false);
  else head.norm(modelPrefix(names) + "norm", g.hiddenSize);
  head.projection(headName(names), g.vocabularySize, g.hiddenSize);
  done(head);
  auto embedding = make("embedding.bin", g.vocabularySize, g.hiddenSize);
  embedding.embedding(modelPrefix(names) + "embed_tokens");
  done(embedding);
  if (!g.pleWidth()) return;
  auto table = make("ple.bin", g.pleLayer, gguf::kTableImageType);
  const std::string ple = layerPrefix(names, g.pleLayer) + "ple.ple_embedding.";
  if (pleTable.empty()) throw WeightStoreError("missing source tensor: " + ple + "ngram_embedding.shards.0.weight");
  table.table(pleTable, ple + "ngram_embedding", g.pleHeadDimension, streamTable);
  done(table);
}

} // namespace

ModuleNames moduleNames(const SafetensorsCheckpoint &checkpoint) {
  // The token table's weight, or its codes where a packed checkpoint keeps
  // them apart (fractional_q4's .weight_packed).
  const auto holds = [&](const std::string &table) {
    return checkpoint.find(table + ".weight") || checkpoint.find(table + ".weight_packed");
  };
  if (holds("language_model.model.embed_tokens")) return ModuleNames::Mlx;
  if (holds("model.language_model.embed_tokens")) return ModuleNames::Transformers;
  if (holds("model.embed_tokens")) return ModuleNames::MlxLm;
  throw WeightStoreError("the checkpoint holds no token table: language_model.model.embed_tokens, "
                         "model.language_model.embed_tokens or model.embed_tokens");
}

std::string layerPrefix(ModuleNames names, uint32_t layer) {
  return modelPrefix(names) + "layers." + std::to_string(layer) + ".";
}

PleTableModules pleTableModules(const SafetensorsCheckpoint &checkpoint, uint32_t layer) {
  const std::string stem = layerPrefix(moduleNames(checkpoint), layer) + "ple.ple_embedding.ngram_embedding.";
  PleTableModules table;
  std::string modules = stem;
  for (const char *shards : {"shards.", "shard_"})
    if (checkpoint.find(stem + shards + "0.weight")) modules = stem + shards;
  table.perHead = modules == stem;
  for (uint32_t index = 0; checkpoint.find(modules + std::to_string(index) + ".weight"); ++index)
    table.modules.push_back(modules + std::to_string(index));
  return table;
}

NormStorage normStorage(const SafetensorsCheckpoint &checkpoint, const QwenTargetDimensions &geometry) {
  const ModuleNames names = moduleNames(checkpoint);
  double sum = 0.0;
  uint64_t count = 0;
  for (uint32_t layer = 0; layer < geometry.layers; ++layer) {
    if (!geometry.isFullAttentionLayer(layer)) continue;
    for (const char *norm : {"self_attn.q_norm.weight", "self_attn.k_norm.weight"}) {
      const std::string name = layerPrefix(names, layer) + norm;
      const SourceTensor *tensor = checkpoint.find(name);
      if (!tensor || (tensor->dtype != "BF16" && tensor->dtype != "F16") ||
          tensor->bytes != uint64_t{geometry.attentionHeadDimension} * 2)
        throw WeightStoreError("source tensor type or shape does not match: " + name);
      if (!checkpoint.holdsValues()) continue;
      std::vector<uint16_t> values(geometry.attentionHeadDimension);
      tensor->read(0, {reinterpret_cast<uint8_t *>(values.data()), values.size() * sizeof(uint16_t)});
      for (const uint16_t value : values)
        sum += widenFloat16(value, tensor->dtype == "F16");
      count += values.size();
    }
  }
  // Of headers alone, the storage the start that reads them tells: it
  // changes how the norms convert, not which tensors the plan reads.
  if (!checkpoint.holdsValues()) return NormStorage::Multipliers;
  if (!count) throw WeightStoreError("the checkpoint holds no attention q or k norm to tell its norms' storage by");
  const double mean = sum / double(count), multipliers = geometry.attentionNormMean, below = multipliers - 1.0;
  return std::abs(mean - below) < std::abs(mean - multipliers) ? NormStorage::BelowMultipliers
                                                               : NormStorage::Multipliers;
}

namespace {

// How norms stored as `norms` says load: stored 1 below their multipliers as
// the F32 1 + w; else as the multipliers stored, widened to F32 for a
// geometry whose kernels read F32 norms alone (float32NormsOnly).
Conversion normConversion(NormStorage norms, const QwenTargetDimensions &geometry) {
  if (norms == NormStorage::BelowMultipliers) return Conversion::CenteredNorm;
  return geometry.float32NormsOnly ? Conversion::WidenToFloat32 : Conversion::None;
}

} // namespace

bool float32Norms(NormStorage norms, const QwenTargetDimensions &geometry) {
  return normConversion(norms, geometry) != Conversion::None;
}

std::vector<gguf::Image> planImages(const SafetensorsCheckpoint &checkpoint, const QwenTargetDimensions &geometry,
                                   NormStorage storage, gguf::PlanOptions options) {
  const ModuleNames names = moduleNames(checkpoint);
  const Conversion norms = normConversion(storage, geometry);
  std::vector<gguf::Image> images;
  walkImages(
      geometry, names, geometry.pleWidth() ? pleTableModules(checkpoint, geometry.pleLayer).modules
                                           : std::vector<std::string>{},
      options.streamTable,
      [&](std::string name, uint32_t layer, uint32_t type) {
        return Builder(checkpoint, geometry, norms, std::move(name), layer, type, options);
      },
      [&](Builder &b) { images.push_back(b.finish()); });
  return images;
}

std::vector<gguf::Image> planTargetImages(const SafetensorsCheckpoint &checkpoint, const QwenTargetDimensions &geometry,
                                         uint32_t layerImages, gguf::PlanOptions options,
                                         const std::function<std::vector<gguf::Section>(uint32_t)> &layer,
                                         const std::vector<gguf::Section> &head, const SectionSources &sources) {
  using Kind = gguf::Section::Kind;
  // Store norms as F32, as in the GGUF images.
  const auto builder = [&](std::string name, uint32_t index, uint32_t type) {
    return Builder(checkpoint, geometry, Conversion::WidenToFloat32, std::move(name), index, type, options);
  };
  const auto plan = [&](Builder &b, const std::vector<gguf::Section> &sections) {
    for (const gguf::Section &section : sections) b.section(section, sources(section));
  };
  std::vector<gguf::Image> images;
  for (uint32_t index = 0; index < layerImages; ++index) {
    Builder b = builder("layer-" + std::to_string(index) + ".bin", index, geometry.isFullAttentionLayer(index) ? 1u : 0u);
    plan(b, layer(index));
    images.push_back(b.finish());
  }
  Builder headImage = builder("head.bin", layerImages, 2u);
  plan(headImage, head);
  plan(headImage, {{Kind::Quantized, "output.weight", geometry.vocabularySize, geometry.hiddenSize}});
  images.push_back(headImage.finish());
  Builder embedding = builder("embedding.bin", geometry.vocabularySize, geometry.hiddenSize);
  const std::vector<SectionSource> table =
      sources({Kind::Quantized, "token_embd.weight", geometry.vocabularySize, geometry.hiddenSize});
  if (table.size() != 1) throw WeightStoreError("no source of the checkpoint holds token_embd.weight");
  embedding.embedding(table.front().name);
  images.push_back(embedding.finish());
  return images;
}

uint32_t mlxFormat(std::string_view mode, uint32_t bits, uint32_t group) noexcept {
  if (mode == "affine") return quant_affine_format_of(bits, group);
  if (mode == "mxfp4" && bits == 4 && group == 32) return GGUF_FMT_MXFP4;
  if (mode == "mxfp8" && bits == 8 && group == 32) return GGUF_FMT_MXFP8;
  if (mode == "nvfp4" && bits == 4 && group == 16) return GGUF_FMT_NVFP4;
  return GGUF_FMT_COUNT;
}

} // namespace splash::model::safetensors

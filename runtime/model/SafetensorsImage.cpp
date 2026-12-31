#include "model/SafetensorsImage.hpp"

#include "Bfloat16.hpp"

#include "metal/abi/QuantFormat.h"
#include "model/QwenHybridSections.hpp"
#include "model/StateLayout.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <cmath>
#include <array>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <string_view>
#include <utility>

namespace splash::model::safetensors {
namespace {

using gguf::Conversion;
using gguf::SafetensorsSource;
using gguf::Repack;
using gguf::RowOrigin;
using gguf::TensorRows;
using hybrid::Source;

// E2M1's largest value times E4M3's; MLX divides an nvfp4 global_scale by it.
constexpr float kMlxNvfp4ScaleRange = 6.0F * 448.0F;

// Rows that are not whole 256-element blocks take the form with blocks of 64.
uint32_t nvfp4Form(uint64_t columns) { return columns % 256 ? GGUF_FMT_NVFP464 : GGUF_FMT_NVFP4; }

// Rows that are not whole 256-element blocks take the form with blocks of 128.
uint32_t fp8Form(uint64_t columns) { return columns % 256 ? GGUF_FMT_FP8128 : GGUF_FMT_FP8; }
// The rows, and the columns, that one scale of block-scaled FP8 covers.
constexpr uint64_t kFp8ScaleBlock = 128;

// The native block can be wider than the checkpoint's own group.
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
const SourceTensor &requireScalar(const SafetensorsCheckpoint &checkpoint, const std::string &name,
                                  std::initializer_list<std::string_view> dtypes) {
  return requireTensor(checkpoint, name, dtypes,
                       checkpoint.require(name).shape.empty() ? std::vector<uint64_t>{} : std::vector<uint64_t>{1});
}

} // namespace

// Meta's fractional_q4: U8 codes, two a byte, with an F16 scale s and zero point o per 256 columns; a value is
// (code + o) s. Loads as the block_q4_K rows of the GGUF.
TensorRows fractionalQuantized(const SafetensorsCheckpoint &checkpoint, const std::string &module,
                               uint64_t rows, uint64_t columns) {
  constexpr uint64_t group = kQuantFormats[GGUF_FMT_Q4K].block_elements;
  requireWholeBlocks(module, GGUF_FMT_Q4K, columns);
  SafetensorsSource source;
  source.codes = &requireTensor(checkpoint, module + ".weight_packed", {"U8"}, {rows, columns / 2});
  source.scales = &requireTensor(checkpoint, module + ".weight_scale", {"F16"}, {rows, columns / group});
  source.offsets = &requireTensor(checkpoint, module + ".weight_offset", {"F16"}, {rows, columns / group});
  return {module, kQuantFormats[GGUF_FMT_Q4K].ggml_type, 0, rows, ggufRowBytes(kQuantFormats[GGUF_FMT_Q4K], columns),
          {}, source.codes->file, source, RowOrigin::Fractional};
}

std::optional<TensorRows> mlxQuantized(const SafetensorsCheckpoint &checkpoint, const std::string &module,
                                       uint64_t rows, uint64_t columns, uint64_t experts) {
  const SourceTensor &codes = checkpoint.require(module + ".weight");
  const SourceTensor *scales = checkpoint.find(module + ".scales");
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
  // MLX stores no mode; it follows from the scales' type, the group and the bits.
  const bool affine = scales->dtype == "BF16" || scales->dtype == "F16";
  const std::string_view mode = affine                  ? "affine"
                                : scales->dtype != "U8" ? ""
                                : group == 16           ? "nvfp4"
                                : bits == 8             ? "mxfp8"
                                                        : "mxfp4";
  uint32_t format = mlxFormat(mode, uint32_t(bits), uint32_t(group));
  if (format == GGUF_FMT_NVFP4) format = nvfp4Form(columns);
  const SourceTensor *biases =
      affine ? &requireTensor(checkpoint, module + ".biases", {scales->dtype}, scales->shape) : nullptr;
  if (format == GGUF_FMT_COUNT)
    throw WeightStoreError(module + " is " + std::to_string(bits) + "-bit in groups of " + std::to_string(group) +
                           " with " + scales->dtype + " scales; MLX weights of its kind load as " +
                           (scales->dtype == "U8" ? std::string(kMlxFloatFormats)
                                                  : std::string(kMlxAffineFormats) + " with bf16 or f16 scales"));
  requireWholeBlocks(module, format, columns);
  TensorRows result{module, kQuantFormats[format].ggml_type, 0, experts * rows,
                    ggufRowBytes(kQuantFormats[format], columns), {}, codes.file, {&codes, scales, biases},
                    RowOrigin::Safetensors};
  result.safetensors.scalesFloat16 = affine && scales->dtype == "F16";
  // The global scale is MLX's global_scale or ModelOpt's weight_scale_2. Experts take theirs as expert scales instead.
  const bool global = checkpoint.find(module + ".global_scale") != nullptr;
  if (mode == "nvfp4" && experts == 1 && (global || checkpoint.find(module + ".weight_scale_2"))) {
    const SourceTensor &g =
        requireScalar(checkpoint, module + (global ? ".global_scale" : ".weight_scale_2"), {"F32"});
    result.scale = {g.file, g.offset, g.bytes, rows, false, false, global ? kMlxNvfp4ScaleRange : 1.0F};
  }
  return result;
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

// Plans one image; every tensor it reads must have the dtype and shape the target expects.
class Builder {
public:
  static constexpr bool kModules = true;

  // `norms`: None keeps norms as stored (bf16); WidenToFloat32 or CenteredNorm makes them F32.
  Builder(const SafetensorsCheckpoint &checkpoint, const QwenTargetDimensions &geometry, Conversion norms,
          std::string name, uint32_t layer, uint32_t type, gguf::PlanOptions options = {})
      : checkpoint_(checkpoint), geometry_(geometry), norms_(norms), options_(std::move(options)),
        image_(std::move(name), layer, type, options_.streamExperts, options_.uniformQ4K) {}

  // The sources of two sections stored as two modules, or both in the one module `fused`.
  std::pair<Source, Source> sources(const std::string &fused, const std::string &first, uint64_t firstRows,
                                    const std::string &second, uint64_t secondRows) const {
    const SourceTensor *weight = checkpoint_.find(fused + ".weight");
    const uint64_t rows = firstRows + secondRows;
    if (checkpoint_.find(second + ".weight") || !weight || weight->shape.empty() || weight->shape.front() != rows)
      return {Source(first), Source(second)};
    return {Source(fused, 0, rows), Source(fused, firstRows, rows)};
  }

  // A checkpoint stores its value heads grouped.
  static gguf::RowOrder grouped(uint64_t, uint32_t) { return {}; }

  void floatNorm(const std::string &name, uint64_t elements) { normWeight(name + ".weight", elements, norms_); }

  // Stored as a plain multiplier in every checkpoint, so it is never centered.
  void gatedNorm(const std::string &name, uint64_t elements) {
    normWeight(name + ".weight", elements, norms_ == Conversion::None ? Conversion::None : Conversion::WidenToFloat32);
  }

  // Both layouts store each channel's taps contiguously, and a checkpoint may use either.
  std::vector<uint64_t> depthwiseShape(const std::string &name, uint64_t channels, uint64_t taps) const {
    const auto &shape = checkpoint_.require(name).shape;
    if (shape.size() == 3 && shape[1] == 1) return {channels, 1, taps};
    return {channels, taps, 1};
  }

  void convolution(const std::string &name, uint64_t) {
    bfloat16Values(name, depthwiseShape(name, geometry_.convolutionDimension, kGdnConvolutionTaps));
  }

  void depthwise(const std::string &name, uint64_t channels, uint64_t taps) {
    floatVector(name, depthwiseShape(name, channels, taps));
  }

  void timeBias(const std::string &name) { bfloat16Values(name, {geometry_.gdnValueHeads}); }

  // Stored as A_log; the kernels read -exp(A_log) as F32.
  void decay(const std::string &name) {
    const SourceTensor &tensor = require(name, {"BF16", "F16", "F32"}, {geometry_.gdnValueHeads});
    image_.copy(rows(name, tensor, floatType(tensor), 1, tensor.bytes), Conversion::Decay);
  }

  // `module` may hold more rows than the section takes, but never a part of a rotation block.
  bool trellis(const Source &module, uint64_t rows, uint64_t columns, uint64_t routedExperts = 0) {
    const OqhProjection *source = checkpoint_.oqh(module.name);
    if (!source) return false;
    if (source->experts != (routedExperts ? routedExperts : 1) || source->columns != columns ||
        source->rows != module.rowsOf(rows) || module.first > source->rows || rows > source->rows - module.first)
      throw WeightStoreError("oQh projection does not match model geometry: " + module.name);
    image_.trellis(module.name, *source, static_cast<uint32_t>(module.first), static_cast<uint32_t>(rows),
                   routedExperts != 0);
    return true;
  }

  // A fused projection's modules must be all trellis or all ordinary planes.
  bool trellisGroup(const std::string &prefix, std::initializer_list<const char *> modules) const {
    const bool selected = checkpoint_.oqh(prefix + *modules.begin()) != nullptr;
    for (const char *module : modules)
      if ((checkpoint_.oqh(prefix + module) != nullptr) != selected)
        throw WeightStoreError("incomplete oQh projection group: " + prefix + module);
    return selected;
  }

  // A [rows, windows * columns] tensor as planes of `columns` inputs, one column window's rows after another's.
  void projection(const Source &module, uint64_t rows, uint64_t columns, const gguf::RowOrder &order = {},
                  uint32_t windows = 1) {
    if (windows == 1 && trellis(module, rows, columns)) return;
    if (windows == 1 && !module.first && order.asStored()) {
      if (auto exl3 = findExl3Projection(checkpoint_, module.name, rows, columns)) {
        image_.exl3(module.name, std::make_shared<Exl3Projection>(std::move(*exl3)));
        return;
      }
    }
    const TensorRows source =
        sliced(projectionRows(module.name, module.rowsOf(rows), windows * columns, 1, columns), module, rows);
    Repack repack = image_.planes(gguf_format_of(source.type), windows * rows, columns, module.name);
    for (uint32_t window = 0; window < windows; ++window) {
      TensorRows rows = source;
      rows.order = order;
      rows.windows = windows;
      rows.window = window;
      repack.sources.push_back(std::move(rows));
    }
    image_.repack(std::move(repack));
  }

  void routedExperts(const std::string &mlp, uint64_t, uint64_t width, uint64_t hidden) {
    // One pass runs the routed and shared experts, so their projections must be all trellis or none.
    if (trellisGroup(mlp, {"switch_mlp.gate_up_proj", "switch_mlp.down_proj", "shared_expert.gate_up_proj",
                           "shared_expert.down_proj"}) &&
        geometry_.sharedExpertSlices != 1)
      throw WeightStoreError("oQh v2 requires one shared expert: " + mlp);
    experts(mlp, "gate_proj", width, hidden);
    experts(mlp, "up_proj", width, hidden);
    experts(mlp, "down_proj", hidden, width);
    expertScales(mlp);
  }

  // Its down projection is split into slices of the routed experts' width.
  void sharedExpert(const std::string &mlp, uint32_t slices, uint64_t width, uint64_t hidden) {
    const std::string expert = mlp + "shared_expert.", fused = expert + "gate_up_proj";
    const uint64_t rows = slices * width;
    const bool trellis = checkpoint_.oqh(fused) != nullptr;
    projection(trellis ? Source(fused, 0, 2 * rows) : Source(expert + "gate_proj"), rows, hidden);
    projection(trellis ? Source(fused, rows, 2 * rows) : Source(expert + "up_proj"), rows, hidden);
    projection(expert + "down_proj", hidden, width, {}, slices);
  }

  // One projection of every routed expert as one tensor, from whichever modules hold it: MLX's stack, transformers'
  // fused tensor, or one module per expert, which must then all share a format.
  void experts(const std::string &mlp, const std::string &projection, uint64_t rows, uint64_t columns) {
    const uint64_t count = geometry_.experts;
    const std::string stacked = mlp + "switch_mlp." + projection;
    const bool down = projection == "down_proj";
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

  // The rows of part `part` of `parts` that each expert's matrix in a fused [experts, parts * rows, columns] tensor
  // holds; gate_up_proj has gate's rows, then up's.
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

  // 1 for every expert whose rows already hold their own scale.
  void expertScales(const std::string &mlp) {
    std::array<gguf::ImageBuilder::ExpertScales, 3> scales;
    const std::array<std::string_view, 3> projections{"gate_proj", "up_proj", "down_proj"};
    for (size_t projection = 0; projection < projections.size(); ++projection)
      scales[projection] = expertScaleValues(mlp + "switch_mlp." + std::string(projections[projection]),
                                             geometry_.experts);
    image_.expertScales(geometry_.experts, scales);
  }

  // One tensor of planes if both share a format, padded with zero rows to whole tiles; else, and always beside
  // trellis projections, one F32 tensor.
  void alphaBeta(const std::string &gdn) {
    const uint32_t heads = geometry_.gdnValueHeads, hidden = geometry_.hiddenSize;
    const std::string beta = gdn + "in_proj_b", alpha = gdn + "in_proj_a";
    if (!trellisGroup(gdn, {"in_proj_qkv", "in_proj_z"})) {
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
    floatRowsAt(beta, heads, hidden, destination);
    floatRowsAt(alpha, heads, hidden, destination + heads * rowBytes);
  }

  // In the format it is stored in, for the float projection kernels.
  void floatSegment(const Source &module, uint64_t rows, uint64_t columns) {
    if (trellis(module, rows, columns)) return;
    const uint64_t all = module.rowsOf(rows);
    if (const std::optional<TensorRows> source = quantized(module.name, all, columns)) {
      image_.descriptor(source->type, rows, columns, {}, {rows * source->rowBytes, 0, 0}, module.name);
      image_.copy(sliced(*source, module, rows));
      return;
    }
    const SourceTensor &weight = require(module.name + ".weight", {"BF16", "F16", "F32"}, {all, columns});
    const TensorRows whole = this->rows(module.name, weight, floatType(weight), all, weight.bytes / all);
    floatKernelRows(weight, sliced(whole, module, rows), rows, columns, module.name);
  }

  void router(const std::string &module, uint64_t rows, uint64_t columns) { floatSegment(module, rows, columns); }

  void indexer(const std::string &prefix, uint64_t queries, uint64_t keys, uint64_t columns) {
    const std::string fused = prefix + "index_qk_proj";
    floatSegment({fused, 0, queries + keys}, queries, columns);
    floatSegment({fused, queries, queries + keys}, keys, columns);
  }

  // Rows for a float kernel, which reads only F32 and BF16: F32 is narrowed where every value is exactly a BF16
  // value, unless `narrows` is false; F16 is widened to F32.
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

  // As F32 rows, after a descriptor for a float tensor that the MoE block reads.
  void floatRows(const Source &module, uint64_t rows, uint64_t columns, bool withDescriptor) {
    const uint64_t bytes = rows * columns * sizeof(float);
    if (withDescriptor) image_.descriptor(ggml::kF32, rows, columns, {}, {bytes, 0, 0}, module.name);
    floatRowsAt(module, rows, columns, image_.section(bytes));
  }

  // A table stored as `modules`, back to back, all in one format. Only E4M3 modules take the table's scale, and load
  // as BF16; for others it must be 1. With `stream`, rows are read from the checkpoint as needed.
  void table(const std::vector<std::string> &modules, const std::string &name, uint64_t columns, bool stream) {
    if (modules.empty()) throw WeightStoreError("the checkpoint holds no table modules");
    // Any other scale would be ignored without an error, so refuse it.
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
      // FP8 and BF16 share a destination type, but only FP8 applies the scale.
      if (parts.back().type != parts.front().type || parts.back().origin != parts.front().origin)
        throw WeightStoreError(module + " is in another format than the table's first module");
      holdScale(parts.back());
    }
    if (parts.front().origin != RowOrigin::ScaledFloat8) unitScale(scale);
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

  // E4M3 values, multiplied by the scale if there is one, as BF16 rows.
  TensorRows scaledFloat8Rows(const std::string &module, uint64_t rows, uint64_t columns,
                              const std::string &scale) const {
    const SourceTensor &values = require(module + ".weight", {"F8_E4M3"}, {rows, columns});
    TensorRows result = this->rows(module, values, ggml::kBF16, rows, columns * 2);
    result.origin = RowOrigin::ScaledFloat8;
    result.fileRowBytes = columns;
    if (checkpoint_.find(scale)) {
      const SourceTensor &g = scalar(scale, {"F32", "BF16"});
      result.scale = {g.file, g.offset, g.bytes, rows, g.dtype == "BF16", false};
    }
    return result;
  }

  // Reads a tensor's single scale now, so that a streamed row needs no second read for it.
  void holdScale(TensorRows &rows) const {
    gguf::TensorScale &scale = rows.scale;
    const uint64_t valueBytes = scale.bfloat16 ? 2 : 4;
    if (!scale.rowsPerValue || scale.bytes != valueBytes || !checkpoint_.holdsValues()) return;
    uint32_t bits = 0;
    scale.file->readData(scale.offset, {reinterpret_cast<uint8_t *>(&bits), valueBytes});
    scale.value = scale.g(bits);
    if (!std::isfinite(*scale.value)) throw WeightStoreError("non-finite tensor scale of " + rows.name);
  }

  // The gather reads the rows as stored, so a scale stated for them must be 1. Headers alone cannot show it.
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

  void floatValues(const std::string &name, uint64_t elements) { floatVector(name, {elements}); }

  // Widened to F32, the type the kernels read.
  void floatVector(const std::string &name, std::vector<uint64_t> shape) {
    const SourceTensor &tensor = require(name, {"BF16", "F16"}, shape);
    image_.copy(rows(name, tensor, floatType(tensor), 1, tensor.bytes), Conversion::WidenToFloat32);
  }

  // In its quantized format, or as stored in bf16 or F16.
  void embedding(const std::string &module) {
    const uint64_t vocabulary = geometry_.vocabularySize, hidden = geometry_.hiddenSize;
    if (const auto exl3 = findExl3Embedding(checkpoint_, module, vocabulary, hidden)) {
      image_.exl3Embed(module, *exl3, vocabulary, hidden);
      if (options_.streamTable && geometry_.streamsTokenTable)
        streamedRows_ = gguf::StreamedRows{module, 0, 0, vocabulary,
                                           static_cast<uint32_t>(uint64_t{exl3->rowWords} * sizeof(uint16_t)),
                                           GGUF_FMT_COUNT, hidden,
                                           gguf::StreamedExl3Embed{exl3->signs, exl3->kBits, exl3->rowWords}};
      return;
    }
    const TensorRows source = [&] {
      if (const std::optional<TensorRows> codes = quantized(module, vocabulary, hidden)) return *codes;
      const SourceTensor &table = require(module + ".weight", {"BF16", "F16"}, {vocabulary, hidden});
      return rows(module + ".weight", table, floatType(table), vocabulary, table.bytes / vocabulary);
    }();
    image_.descriptor(source.type, vocabulary, hidden, {}, {vocabulary * source.rowBytes, 0, 0}, module);
    image_.copy(source);
    if (options_.streamTable && geometry_.streamsTokenTable)
      streamedRows_ = gguf::StreamedRows{module, 0, 0, vocabulary, static_cast<uint32_t>(source.rowBytes),
                                         gguf_format_of(source.type), hidden};
  }

  // One section of a family's image, from the sources that hold it.
  void section(const gguf::Section &section, const std::vector<SectionSource> &sources) {
    using Kind = gguf::Section::Kind;
    // No source holds these weights.
    if (section.kind == Kind::Ones) return image_.values(std::vector<float>(section.rows, 1.0F));
    const bool gathers = section.kind == Kind::Values || section.kind == Kind::ExactBfloat16 ||
                         section.kind == Kind::Quantized || section.kind == Kind::FloatTensor;
    if (section.kind == Kind::RoutedExperts ? sources.size() != (geometry_.moeBlockShape().gated() ? 3 : 2)
                                            : sources.empty() || (sources.size() > 1 && !gathers))
      throw WeightStoreError("no source of the checkpoint holds " + section.name);
    SectionSource source = sources.front();
    source.widened |= section.widened;
    // The model's code states this norm's value; compute in double, so that the product is rounded once.
    if (section.kind == Kind::Norm && source.value)
      return image_.values(std::vector<float>(section.rows, float(double{*source.value} * section.factor)));
    // The source names a float tensor itself, not a module.
    const bool tensor = checkpoint_.find(source.name) != nullptr;
    switch (section.kind) {
    case Kind::Norm:
    case Kind::Values:
    case Kind::ExactBfloat16: return sectionValues(section, sources);
    case Kind::Quantized: return sectionProjection(sources, section.rows, section.columns);
    case Kind::FloatTensor:
      if (sources.size() > 1) return gatheredFloatTensor(sources, section.rows, section.columns);
      return tensor ? sectionFloatTensor(source, section.rows, section.columns)
                    : moduleFloatTensor(source, section.rows, section.columns);
    case Kind::SmallProjection:
      return tensor ? sectionFloatTensor(source, section.rows, section.columns)
                    : sectionSmallProjection(source, section.rows, section.columns);
    case Kind::Router:
      return tensor ? sectionFloatTensor(source, section.rows, section.columns)
                    : router(source.name, section.rows, section.columns);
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
  // A Norm, Values or ExactBfloat16 section: its sources' values in order. A transposed, scaled or centered section
  // takes exactly one source.
  void sectionValues(const gguf::Section &section, const std::vector<SectionSource> &sources) {
    const SectionSource &first = sources.front();
    const bool norm = section.kind == gguf::Section::Kind::Norm, scaled = section.factor != 1.0;
    // Convert straight from the stored type, so that the checkpoint's values are rounded once.
    if (scaled || first.centered) {
      if (!norm || (scaled && first.centered) || sources.size() != 1 || first.transposed || !first.order.asStored() ||
          first.windows != 1 || first.window || first.first || first.rows)
        throw WeightStoreError("source tensor type or shape does not match: " + first.name);
      return normWeight(first.name, section.rows, scaled ? Conversion::ScaledNorm : Conversion::CenteredNorm,
                        section.factor);
    }
    const uint32_t type = section.kind == gguf::Section::Kind::ExactBfloat16 ? ggml::kBF16 : ggml::kF32;
    std::vector<gguf::Copy> copies;
    uint64_t values = 0;
    for (const SectionSource &source : sources) {
      gguf::Copy &copy = copies.emplace_back(gguf::Copy{.source = floatSourceRows(source)});
      values += copy.source.rows * copy.source.imageRowBytes() / valueBytes(copy.source);
      copy.conversion = source.transposed ? Conversion::TransposeToFloat32
                        : source.decay    ? Conversion::Decay
                        : source.logistic ? Conversion::Logistic
                                          : gguf::valueConversion(copy.source.type, type);
      if (source.logistic) copy.offset = source.logistic->offset, copy.factor = source.logistic->factor;
    }
    if (values != section.rows || (first.transposed && sources.size() > 1))
      throw WeightStoreError("source tensor type or shape does not match: " + first.name);
    image_.gather(std::move(copies));
  }

  // The planes of the sources' rows, one source's after another's.
  void sectionProjection(const std::vector<SectionSource> &sources, uint64_t rows, uint64_t columns) {
    if (checkpoint_.find(sources.front().name + ".trellis")) {
      uint64_t gathered = 0;
      for (const SectionSource &source : sources) {
        const uint64_t count = sources.size() == 1 ? rows : source.rows;
        if (source.first || source.transposed || source.windows != 1 || !source.order.asStored())
          throw WeightStoreError("EXL3 projection cannot be sliced or transposed: " + source.name);
        auto exl3 = findExl3Projection(checkpoint_, source.name, count, columns);
        if (!exl3) throw WeightStoreError("missing EXL3 projection in gathered group: " + source.name);
        image_.exl3(source.name, std::make_shared<Exl3Projection>(std::move(*exl3)));
        gathered += count;
      }
      if (gathered != rows)
        throw WeightStoreError("source tensor type or shape does not match: " + sources.front().name);
      return;
    }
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

  // Rows for a float kernel; transposed or widened sources as F32.
  void sectionFloatTensor(const SectionSource &source, uint64_t rows, uint64_t columns) {
    const TensorRows part = floatSourceRows(source);
    const uint64_t partColumns = part.imageRowBytes() / valueBytes(part);
    if (source.transposed ? part.rows != columns || partColumns != rows : part.rows != rows || partColumns != columns)
      throw WeightStoreError("source tensor type or shape does not match: " + source.name);
    if (!source.transposed && !(source.widened && part.type != ggml::kF32))
      return floatKernelRows(checkpoint_.require(source.name), part, rows, columns, source.name, !source.widened);
    image_.descriptor(ggml::kF32, rows, columns, {}, {rows * columns * 4, 0, 0}, source.name);
    image_.copy(part, source.transposed ? Conversion::TransposeToFloat32 : Conversion::WidenToFloat32);
  }

  // The same for a module: its weight as stored, or its quantized values as F32.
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

  // Several modules' rows as one float tensor: BF16 where all are, else F32.
  void gatheredFloatTensor(const std::vector<SectionSource> &sources, uint64_t rows, uint64_t columns) {
    const std::string &name = sources.front().name;
    std::vector<gguf::Copy> copies;
    uint64_t gathered = 0;
    uint32_t type = ggml::kBF16;
    for (SectionSource source : sources) {
      gguf::Copy &copy = copies.emplace_back();
      if (const std::optional<TensorRows> module = quantized(source.name, moduleRows(source), columns)) {
        copy = {.source = moduleRows(source, source.rows, columns, *module),
                .conversion = Conversion::DequantizeToFloat32};
        type = ggml::kF32;
      } else {
        source.name += ".weight";
        copy.source = floatSourceRows(source);
        const TensorRows &part = copy.source;
        if (part.imageRowBytes() / valueBytes(part) != columns)
          throw WeightStoreError("source tensor type or shape does not match: " + name);
        if (gguf::floatKernelType(part.type, options_, *part.file, part.offset + part.first * part.rowBytes,
                                  part.rows * columns) != ggml::kBF16)
          type = ggml::kF32;
      }
      gathered += copy.source.rows;
    }
    if (gathered != rows) throw WeightStoreError("source tensor type or shape does not match: " + name);
    for (gguf::Copy &copy : copies)
      if (copy.conversion == Conversion::None) copy.conversion = gguf::valueConversion(copy.source.type, type);
    image_.descriptor(type, rows, columns, {}, {rows * columns * (type == ggml::kBF16 ? 2 : 4), 0, 0}, name);
    image_.gather(std::move(copies));
  }

  // Fewer rows than a plane tile: planes padded with zero rows to a whole tile, or a float tensor.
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

  // `sources` are gate, if the experts have one, up and down; one tensor may interleave gate and up as column windows.
  void sectionExperts(const std::vector<SectionSource> &sources, uint64_t experts, uint64_t width) {
    const uint64_t hidden = geometry_.moeBlockShape().hiddenSize;
    std::array<gguf::ImageBuilder::ExpertScales, 3> scales;
    const size_t first = scales.size() - sources.size();
    const auto splitExpertModule = [](const std::string &name) -> std::optional<std::pair<std::string, std::string>> {
      const size_t pos = name.rfind(".experts.");
      if (pos == std::string::npos) return std::nullopt;
      const size_t split = pos + sizeof(".experts.") - 1;
      return std::pair{name.substr(0, split), name.substr(split)};
    };
    if (const auto firstParts = splitExpertModule(sources.front().name);
        firstParts && checkpoint_.find(firstParts->first + "0." + firstParts->second + ".trellis")) {
      if (first) {
        image_.exl3({}, nullptr, true);
        scales.front() = std::vector<float>(experts, 1.0F);
      }
      for (size_t projection = first; projection < scales.size(); ++projection) {
        const SectionSource &source = sources[projection - first];
        const auto parts = splitExpertModule(source.name);
        if (!parts || source.windows != 1)
          throw WeightStoreError("invalid EXL3 routed expert source: " + source.name);
        const uint64_t rows = projection == 2 ? hidden : width, columns = projection == 2 ? width : hidden;
        auto exl3 = findExl3Experts(checkpoint_, parts->first, parts->second, experts, rows, columns);
        if (!exl3) throw WeightStoreError("missing EXL3 routed experts: " + source.name);
        image_.exl3(source.name, std::make_shared<Exl3Projection>(std::move(*exl3)), true);
        scales[projection] = std::vector<float>(experts, 1.0F);
      }
      image_.expertScales(experts, scales);
      return;
    }
    if (first) {
      image_.expertRepack({});
      scales.front() = std::vector<float>(experts, 1.0F);
    }
    for (size_t projection = first; projection < scales.size(); ++projection) {
      const SectionSource &source = sources[projection - first];
      const uint64_t rows = projection == 2 ? hidden : width, columns = projection == 2 ? width : hidden;
      TensorRows part = projectionRows(source.name, source.windows * rows, columns, experts, 0, true);
      if (part.scale.rowsPerValue % source.windows || !source.windows || source.window >= source.windows)
        throw WeightStoreError("source tensor type or shape does not match: " + source.name);
      part.rows /= source.windows;
      part.rowBytes *= source.windows;
      part.fileRowBytes *= source.windows;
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

  static uint64_t valueBytes(const TensorRows &rows) {
    return (rows.type == ggml::kBF16 || rows.type == ggml::kF16) ? 2 : 4;
  }

  // The source's rows of an F32, BF16 or F16 tensor, taken as rows of its last dimension that is not 1.
  TensorRows floatSourceRows(const SectionSource &source) const {
    const SourceTensor &tensor = checkpoint_.require(source.name);
    const uint32_t type = tensor.dtype == "BF16" ? ggml::kBF16 : tensor.dtype == "F16" ? ggml::kF16 : ggml::kF32;
    const auto last = std::find_if(tensor.shape.rbegin(), tensor.shape.rend(), [](uint64_t size) { return size != 1; });
    const uint64_t columns = tensor.shape.empty() ? 0 : last == tensor.shape.rend() ? 1 : *last,
                   rowBytes = columns * (type == ggml::kF32 ? 4 : 2), all = rowBytes ? tensor.bytes / rowBytes : 0;
    const uint64_t rows = source.rows ? source.rows : all - std::min(all, source.first);
    if ((tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32") || !rows ||
        source.first + rows > all || !source.windows || source.window >= source.windows || columns % source.windows)
      throw WeightStoreError("source tensor type or shape does not match: " + source.name);
    TensorRows result = this->rows(source.name, tensor, type, rows, rowBytes);
    result.first = source.first;
    result.order = source.order;
    result.windows = source.windows;
    result.window = source.window;
    return result;
  }

  // The row count of the whole module, of which a source may take a part. GPTQ and AWQ store the columns first.
  uint64_t moduleRows(const SectionSource &source) const {
    const bool packed = checkpoint_.find(source.name + ".weight_packed") && !checkpoint_.find(source.name + ".weight"),
               columnsFirst = checkpoint_.find(source.name + ".qweight") != nullptr;
    const SourceTensor &tensor =
        checkpoint_.require(source.name + (columnsFirst ? ".scales" : packed ? ".weight_packed" : ".weight"));
    if (tensor.shape.size() != 2) throw WeightStoreError("source tensor type or shape does not match: " + source.name);
    return columnsFirst ? tensor.shape.back() : tensor.shape.front();
  }
  // The part of `all`, a module's rows, that the source takes.
  static TensorRows moduleRows(const SectionSource &source, uint64_t rows, uint64_t columns, TensorRows all) {
    if (source.transposed || source.windows != 1 || source.first + rows > all.rows || !columns)
      throw WeightStoreError("source tensor type or shape does not match: " + source.name);
    all.first = source.first;
    all.rows = rows;
    all.order = source.order;
    return all;
  }

  // Each expert's NVFP4 global scale, as Inkling 2's release, MLX or mlx-lm states it; 1 for other formats and for
  // a checkpoint of headers alone.
  std::vector<float> expertScaleValues(const std::string &module, uint64_t experts) const {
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

  // Checkpoints store the same norms in BF16, F16 or F32; all load as the values `conversion` gives. Do not refuse a
  // type here: the installer checks headers alone, before any download.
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

  // Kept in bf16. An F16 value that bf16 cannot hold is refused only as it is written, since headers show no values.
  void bfloat16Values(const std::string &name, std::vector<uint64_t> shape) {
    const SourceTensor &tensor = require(name, {"BF16", "F16"}, std::move(shape));
    if (tensor.dtype == "BF16") return image_.copy(rows(name, tensor, ggml::kBF16, 1, tensor.bytes));
    image_.copy(rows(name, tensor, ggml::kF16, 1, tensor.bytes), Conversion::NarrowToBfloat16);
  }

  static uint32_t floatType(const SourceTensor &tensor) {
    return tensor.dtype == "BF16" ? ggml::kBF16 : tensor.dtype == "F16" ? ggml::kF16 : ggml::kF32;
  }

  // The rows a projection's planes take of `experts` matrices, quantized or 16-bit. `planeColumns` is the width of a
  // plane's rows where it differs from the module's.
  TensorRows projectionRows(const std::string &module, uint64_t rows, uint64_t columns, uint64_t experts = 1,
                            uint64_t planeColumns = 0, bool routed = false) const {
    if (const std::optional<TensorRows> source = quantized(module, rows, columns, experts)) return *source;
    std::vector<uint64_t> shape{rows, columns};
    if (experts > 1) shape.insert(shape.begin(), experts);
    return float16Rows(module, require(module + ".weight", {"BF16", "F16"}, shape),
                       planeColumns ? planeColumns : columns, routed, options_);
  }

  // `width` is the number of inputs in a plane's row, which must be whole native blocks.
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

  // The module's native rows, or none if its weight is not quantized. The tensors' names and types tell the format.
  std::optional<TensorRows> quantized(const std::string &module, uint64_t rows, uint64_t columns,
                                      uint64_t experts = 1) const {
    if (experts == 1 && checkpoint_.find(module + ".weight_offset"))
      return fractionalQuantized(checkpoint_, module, rows, columns);
    const SourceTensor *packed = checkpoint_.find(module + ".weight_packed");
    if (experts == 1 && (checkpoint_.find(module + ".qweight") || (packed && packed->dtype == "I32")))
      return integerQuantized(module, rows, columns);
    if (experts == 1 && (checkpoint_.find(module + ".weight_scale") || checkpoint_.find(module + ".weight_scale_inv")))
      return floatQuantized(module, rows, columns);
    if (experts > 1 && checkpoint_.find(module + "_weight")) return releaseExperts(module, rows, columns, experts);
    return mlxQuantized(checkpoint_, module, rows, columns, experts);
  }

  // Inkling 2's release: codes in _weight and scales in _weight_scale, both of all experts. NVFP4 global scales are
  // returned by expertScaleValues, not here.
  TensorRows releaseExperts(const std::string &module, uint64_t rows, uint64_t columns, uint64_t experts) const {
    const SourceTensor &codes = checkpoint_.require(module + "_weight");
    const bool nvfp4 = codes.dtype == "U8";
    const uint32_t format = nvfp4 ? nvfp4Form(columns) : GGUF_FMT_MXFP8;
    require(module + "_weight", {nvfp4 ? "U8" : "F8_E4M3"}, {experts, rows, nvfp4 ? columns / 2 : columns});
    const SourceTensor &scales = require(module + "_weight_scale", {nvfp4 ? "F8_E4M3" : "U8"},
                                         {experts, rows, columns / (nvfp4 ? 16 : 32)});
    requireWholeBlocks(module, format, columns);
    return {module, kQuantFormats[format].ggml_type, 0, experts * rows, ggufRowBytes(kQuantFormats[format], columns),
            {}, codes.file, {&codes, &scales}, RowOrigin::Safetensors};
  }

  // NVFP4, FP8, MXFP4 and MXFP8 as Model Optimizer, compressed-tensors and transformers store them. Of two codes in a
  // byte the low half comes first; an MXFP exponent e scales by 2^(e - 127).
  TensorRows floatQuantized(const std::string &module, uint64_t rows, uint64_t columns) const {
    const bool packed = checkpoint_.find(module + ".weight_packed") != nullptr;
    const std::string codes = module + (packed ? ".weight_packed" : ".weight");
    const SourceTensor &weight = checkpoint_.require(codes);
    SafetensorsSource source{&weight};
    gguf::TensorScale g;
    uint32_t format;
    const bool mxfp4 = packed && weight.dtype == "U8", mxfp8 = !packed && weight.dtype == "F8_E4M3";
    // Fine-grained FP8 has a weight_scale_inv but no weight_scale.
    const SourceTensor *exponents = checkpoint_.find(module + ".weight_scale");
    if ((mxfp4 || mxfp8) && exponents && exponents->dtype == "U8") {
      format = mxfp4 ? GGUF_FMT_MXFP4 : GGUF_FMT_MXFP8;
      require(codes, {weight.dtype}, {rows, mxfp4 ? columns / 2 : columns});
      source.scales = &require(module + ".weight_scale", {"U8"}, {rows, columns / 32});
      requireWholeBlocks(module, format, columns);
      return {module, kQuantFormats[format].ggml_type, 0, rows, ggufRowBytes(kQuantFormats[format], columns), {},
              weight.file, source, RowOrigin::Safetensors};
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
    return {module, kQuantFormats[format].ggml_type, 0, rows, ggufRowBytes(kQuantFormats[format], columns), {},
            weight.file, source, RowOrigin::Safetensors, g};
  }

  // FP8's scale g: one for the tensor, one per row, or one per 128 x 128 block. weight_scale_inv multiplies too,
  // despite its name.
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

  // As compressed-tensors, GPTQ and AWQ pack them, in groups of the largest of 128, 64 and 32 that divides theirs.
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
    // The shapes alone do not tell the group size, as the last group may be incomplete: require a declared scheme that
    // fits them. Where several fit, an index can settle the boundaries, never the zero points.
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
    // Symmetric GPTQ exporters store the midpoint or one less; use the midpoint, as for other symmetric weights.
    if (symmetric) source.zeros = nullptr;
    uint32_t formatGroup = 128;
    while (formatGroup > 32 && (columns % formatGroup || source.group % formatGroup)) formatGroup /= 2;
    const uint32_t format = quant_zero_point_format_of(uint32_t(bits), formatGroup);
    requireWholeBlocks(module, format, columns);
    return {module, kQuantFormats[format].ggml_type, 0, rows, ggufRowBytes(kQuantFormats[format], columns), {},
            codes.file, source, RowOrigin::Integer};
  }

  const SourceTensor &scalar(const std::string &name, std::initializer_list<std::string_view> dtypes) const {
    return requireScalar(checkpoint_, name, dtypes);
  }

  // Writes the module's values at `destination` as F32.
  void floatRowsAt(const Source &module, uint64_t rows, uint64_t columns, uint64_t destination) {
    const uint64_t all = module.rowsOf(rows);
    if (const std::optional<TensorRows> source = quantized(module.name, all, columns)) {
      image_.copyAt(destination, sliced(*source, module, rows), Conversion::DequantizeToFloat32);
      return;
    }
    const SourceTensor &weight = require(module.name + ".weight", {"BF16", "F16", "F32"}, {all, columns});
    const uint32_t type = floatType(weight);
    image_.copyAt(destination, sliced(this->rows(module.name, weight, type, all, weight.bytes / all), module, rows),
                  type == ggml::kF32 ? Conversion::None : Conversion::WidenToFloat32);
  }

  static TensorRows sliced(TensorRows all, const Source &source, uint64_t rows) {
    if (!source.allRows) return all;
    if (source.first > source.allRows || rows > source.allRows - source.first)
      throw WeightStoreError("source tensor type or shape does not match: " + source.name);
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
};

// The layers' images, then the head's, whose sections end with the head itself, and the embedding's.
template <class Layer, class Head>
std::vector<gguf::Image> targetImages(const SafetensorsCheckpoint &checkpoint, const QwenTargetDimensions &g,
                                      uint32_t layerImages, Conversion norms, const gguf::PlanOptions &options,
                                      const Layer &layer, const Head &head, const std::string &embedding) {
  std::vector<gguf::Image> images;
  const auto image = [&](std::string name, uint32_t index, uint32_t type, const auto &add) {
    Builder b(checkpoint, g, norms, std::move(name), index, type, options);
    add(b);
    images.push_back(b.finish());
  };
  for (uint32_t index = 0; index < layerImages; ++index)
    image("layer-" + std::to_string(index) + ".bin", index, g.isFullAttentionLayer(index) ? 1u : 0u,
          [&](Builder &b) { layer(b, index); });
  image("head.bin", layerImages, 2u, head);
  image("embedding.bin", g.vocabularySize, g.hiddenSize, [&](Builder &b) { b.embedding(embedding); });
  return images;
}

} // namespace

ModuleNames moduleNames(const SafetensorsCheckpoint &checkpoint) {
  // A packed checkpoint keeps the table's codes in .weight_packed; an EXL3 checkpoint in .trellis.
  const auto holds = [&](const std::string &table) {
    return checkpoint.find(table + ".weight") || checkpoint.find(table + ".weight_packed") ||
           checkpoint.find(table + ".trellis");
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
      const SourceTensor &tensor =
          requireTensor(checkpoint, name, {"BF16", "F16", "F32"}, {geometry.attentionHeadDimension});
      if (!checkpoint.holdsValues()) continue;
      if (tensor.dtype == "F32") {
        std::vector<float> values(geometry.attentionHeadDimension);
        tensor.read(0, {reinterpret_cast<uint8_t *>(values.data()), values.size() * sizeof(float)});
        for (const float value : values) sum += value;
      } else {
        std::vector<uint16_t> values(geometry.attentionHeadDimension);
        tensor.read(0, {reinterpret_cast<uint8_t *>(values.data()), values.size() * sizeof(uint16_t)});
        for (const uint16_t value : values) sum += widenFloat16(value, tensor.dtype == "F16");
      }
      count += geometry.attentionHeadDimension;
    }
  }
  // Headers alone cannot tell; the storage changes how norms convert, not which tensors are read.
  if (!checkpoint.holdsValues()) return NormStorage::Multipliers;
  if (!count) throw WeightStoreError("the checkpoint holds no attention q or k norm to tell its norms' storage by");
  const double mean = sum / double(count), multipliers = geometry.attentionNormMean, below = multipliers - 1.0;
  return std::abs(mean - below) < std::abs(mean - multipliers) ? NormStorage::BelowMultipliers
                                                               : NormStorage::Multipliers;
}

namespace {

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
  std::vector<gguf::Image> images = targetImages(
      checkpoint, geometry, geometry.layers, norms, options,
      [&](Builder &b, uint32_t index) {
        const std::string layer = layerPrefix(names, index);
        if (geometry.isFullAttentionLayer(index)) b.trellisGroup(layer + "self_attn.", {"q_proj", "k_proj", "v_proj"});
        hybrid::layerSections(b, geometry, layer, index);
      },
      [&](Builder &b) {
        hybrid::headSections(b, geometry, modelPrefix(names));
        b.projection(headName(names), geometry.vocabularySize, geometry.hiddenSize);
      },
      modelPrefix(names) + "embed_tokens");
  if (!geometry.pleWidth()) return images;
  const std::vector<std::string> modules = pleTableModules(checkpoint, geometry.pleLayer).modules;
  const std::string table = layerPrefix(names, geometry.pleLayer) + "ple.ple_embedding.ngram_embedding";
  if (modules.empty()) throw WeightStoreError("missing source tensor: " + table + ".shards.0.weight");
  Builder b(checkpoint, geometry, norms, "ple.bin", geometry.pleLayer, gguf::kTableImageType, options);
  b.table(modules, table, geometry.pleHeadDimension, options.streamTable);
  images.push_back(b.finish());
  return images;
}

std::vector<gguf::Image> planTargetImages(const SafetensorsCheckpoint &checkpoint, const QwenTargetDimensions &geometry,
                                         uint32_t layerImages, gguf::PlanOptions options,
                                         const std::function<std::vector<gguf::Section>(uint32_t)> &layer,
                                         const std::vector<gguf::Section> &head, const SectionSources &sources) {
  using Kind = gguf::Section::Kind;
  const auto add = [&](Builder &b, const std::vector<gguf::Section> &sections) {
    for (const gguf::Section &section : sections) b.section(section, sources(section));
  };
  const std::vector<SectionSource> table =
      sources({Kind::Quantized, "token_embd.weight", geometry.vocabularySize, geometry.hiddenSize});
  if (table.size() != 1) throw WeightStoreError("no source of the checkpoint holds token_embd.weight");
  // The GGUF images hold F32 norms too.
  return targetImages(
      checkpoint, geometry, layerImages, Conversion::WidenToFloat32, options,
      [&](Builder &b, uint32_t index) { add(b, layer(index)); },
      [&](Builder &b) {
        add(b, head);
        add(b, {{Kind::Quantized, "output.weight", geometry.vocabularySize, geometry.hiddenSize}});
      },
      table.front().name);
}

uint32_t mlxFormat(std::string_view mode, uint32_t bits, uint32_t group) noexcept {
  if (mode == "affine") return quant_affine_format_of(bits, group);
  if (mode == "mxfp4" && bits == 4 && group == 32) return GGUF_FMT_MXFP4;
  if (mode == "mxfp8" && bits == 8 && group == 32) return GGUF_FMT_MXFP8;
  if (mode == "nvfp4" && bits == 4 && group == 16) return GGUF_FMT_NVFP4;
  return GGUF_FMT_COUNT;
}

} // namespace splash::model::safetensors

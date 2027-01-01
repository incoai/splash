#include "model/GgufImage.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/ManifoldHyperConnection.h"
#include "metal/abi/QuantFormat.h"
#include "model/GgufImageLayout.hpp"
#include "model/QwenHybridSections.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/StateLayout.hpp"
#include "model/WeightLayout.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <utility>

namespace splash::model::gguf {
namespace {

using hybrid::Source;

static_assert([] {
  for (uint32_t format = 0; format < GGUF_FMT_COUNT; ++format) {
    if (quant_loader_format(format)) continue;
    const QuantFormat &f = kQuantFormats[format];
    const GgmlTypeTraits *type = ggmlTypeTraits(f.ggml_type);
    if (!type || f.block_elements % type->blockElements ||
        f.block_bytes != f.block_elements / type->blockElements * type->blockBytes)
      return false;
  }
  return true;
}(), "a GGUF format's native block is a whole number of its GGUF type's blocks");
// The repack finds meta unit u in native block u.
static_assert([] {
  for (const QuantFormat &format : kQuantFormats)
    if (format.meta_groups * 32 != format.block_elements) return false;
  return true;
}(), "a meta unit is one native block");

uint32_t imageFormat(uint32_t type) { return type == ggml::kNVFP4 ? GGUF_FMT_NVFP4 : gguf_format_of(type); }
// An NVFP4, BF16 or F16 tensor whose rows are not whole 256-element blocks takes the 64-element
// form.
uint32_t imageFormat(const GgufTensor &tensor) {
  const uint32_t format = imageFormat(tensor.type);
  if (format == GGUF_FMT_BF16 || format == GGUF_FMT_F16) return quant_float16_form(format, tensor.columns());
  return format == GGUF_FMT_NVFP4 && tensor.columns() % kQuantFormats[format].block_elements ? GGUF_FMT_NVFP464
                                                                                             : format;
}

bool quantizedType(uint32_t type) { return imageFormat(type) != GGUF_FMT_COUNT; }
bool floatType(uint32_t type) { return type == ggml::kF32; }
bool float16Type(uint32_t type) { return type == ggml::kBF16 || type == ggml::kF16; }
bool normType(uint32_t type) { return floatType(type) || float16Type(type); }
bool floatProjectionType(uint32_t type) { return floatType(type) || type == ggml::kBF16; }

// Bytes of a row as the image copies it; 0 for a width that is no whole number of blocks.
uint64_t storedRowBytes(const GgufTensor &tensor) {
  return floatType(tensor.type)    ? tensor.columns() * sizeof(float)
         : float16Type(tensor.type) ? tensor.columns() * 2
                                    : quant_stored_row_bytes(imageFormat(tensor), tensor.columns());
}

bool routerType(uint32_t type) { return floatProjectionType(type) || (quantizedType(type) && type != ggml::kF16); }
bool projectionType(uint32_t type) { return floatProjectionType(type) || quantizedType(type); }

void requireTiles(uint32_t format, uint64_t rows, uint64_t columns, const std::string &name) {
  if (rows % QUANT_TILE_ROWS || columns % ggufColumnUnit(kQuantFormats[format]))
    throw GgufError("tensor is not tile aligned: " + name + " (" + std::to_string(rows) + " rows of " +
                    std::to_string(columns) + " inputs in " + kQuantFormats[format].name + ", whose rows take whole " +
                    std::to_string(ggufColumnUnit(kQuantFormats[format])) + "-input units)");
}

Repack tiledRepack(uint32_t format, uint64_t rows, uint64_t columns, const std::string &name) {
  requireTiles(format, rows, columns, name);
  Repack result;
  result.format = format;
  result.rows = rows;
  result.columns = columns;
  return result;
}

// The tensors a plan cannot load, each with its fault, for one refusal that names them all.
class Problems final {
public:
  void read(const GgufTensor &tensor) { read_.insert(tensor.name); }
  // Skips the `extraBlocks` multi-token prediction blocks after the target's `layers`.
  void addUnread(const GgufFile &file, uint32_t layers, uint64_t extraBlocks) {
    for (const GgufTensor &tensor : file.tensors())
      if (!read_.contains(tensor.name) && !inBlocks(tensor.name, layers, layers + extraBlocks))
        add(tensor.name, "unused");
  }
  void add(std::string_view tensor, std::string fault) {
    if (!added_.insert(std::string(tensor) + " (" + fault + ")").second) return;
    const size_t dot = tensor.starts_with("blk.") ? tensor.find('.', 4) : std::string_view::npos;
    const bool layered = dot != std::string_view::npos;
    if (layered) tensor.remove_prefix(dot + 1);
    const auto [entry, added] = layers_.try_emplace({std::string(tensor), std::move(fault)}, 0);
    if (added) faults_.push_back(entry);
    entry->second += layered;
  }
  [[nodiscard]] bool empty() const noexcept { return faults_.empty(); }
  bool float32Planes = false;
  [[nodiscard]] std::string refusal() const {
    return "GGUF tensors this build cannot load: " + text() +
           (float32Planes ? "; projections, experts and heads load quantized or as BF16 or F16, not F32: take the "
                            "repository's BF16 variant"
                          : "");
  }
  [[nodiscard]] std::string text() const {
    std::string result;
    for (const auto &entry : faults_) {
      const auto &[tensor, fault] = entry->first;
      result += (result.empty() ? "" : ", ") + tensor + " (" + fault + ")";
      if (const uint32_t layers = entry->second)
        result += " in " + std::to_string(layers) + (layers == 1 ? " layer" : " layers");
    }
    return result;
  }

private:
  // (tensor, fault) to the number of layers it is in, 0 for a tensor of no layer.
  using Layers = std::map<std::pair<std::string, std::string>, uint32_t>;
  // Whether `name` is blk.N. with first <= N < end.
  static bool inBlocks(std::string_view name, uint64_t first, uint64_t end) {
    if (!name.starts_with("blk.")) return false;
    uint64_t block = 0;
    const char *last = name.data() + name.size();
    const auto [at, error] = std::from_chars(name.data() + 4, last, block);
    return error == std::errc{} && at != last && *at == '.' && block >= first && block < end;
  }
  Layers layers_;
  // In the order first found.
  std::vector<Layers::const_iterator> faults_;
  std::set<std::string, std::less<>> read_, added_;
};

// A missing or unsupported tensor is added to `problems`; a wrong shape throws.
class Builder {
public:
  static constexpr bool kModules = false;

  Builder(const GgufFile &file, const QwenTargetDimensions &geometry, Problems &problems, std::string name,
          uint32_t layer, uint32_t type, PlanOptions options = {})
      : file_(file), geometry_(geometry), problems_(problems), options_(std::move(options)),
        image_(std::move(name), layer, type, options_.streamExperts, options_.uniformQ4K) {}

  // A vector the kernels read as F32, times `factor`; in another `order`, one element a row.
  void floatNorm(const std::string &name, uint64_t elements, double factor = 1.0, RowOrder order = {}) {
    const GgufTensor *tensor = find(name, normType);
    if (!tensor) return;
    if (tensor->elements() != elements) throw GgufError("unexpected shape for " + name);
    const uint64_t count = order.asStored() ? 1 : elements;
    const TensorRows rows = tensorRows(*tensor, count, tensor->bytes / count, order);
    if (factor != 1.0) return image_.copy(rows, Conversion::ScaledNorm, factor);
    image_.copy(rows, floatType(tensor->type) ? Conversion::None : Conversion::WidenToFloat32);
  }

  // The weights of an RMS norm without weights.
  void ones(uint64_t elements) { image_.values(std::vector<float>(elements, 1.0F)); }

  // The tensors `first` and `second`, or both halves of `fused` where a GGUF holds neither.
  std::pair<Source, Source> sources(const std::string &fused, const std::string &first, uint64_t firstRows,
                                    const std::string &second, uint64_t secondRows) const {
    if (file_.find(first) || file_.find(second) || !file_.find(fused)) return {Source(first), Source(second)};
    const uint64_t rows = firstRows + secondRows;
    return {Source(fused, 0, rows), Source(fused, firstRows, rows)};
  }

  // Window w holds inputs [w * columns, (w + 1) * columns), its rows after window w - 1's.
  void projection(const Source &source, uint64_t rows, uint64_t columns, RowOrder order = {},
                  uint32_t windows = 1) {
    const GgufTensor *tensor = find(source.name, quantizedType);
    if (!tensor) return;
    if (!holds(*tensor, source, rows) || tensor->columns() != windows * columns)
      throw GgufError("unexpected shape for " + source.name);
    const TensorRows sourceRows = sliced(planeRows(*tensor, tensor->rows(), columns, order), source, rows);
    Repack repack = image_.planes(gguf_format_of(sourceRows.type), windows * rows, columns, source.name);
    for (uint32_t window = 0; window < windows; ++window) {
      TensorRows part = sourceRows;
      part.windows = windows;
      part.window = window;
      repack.sources.push_back(std::move(part));
    }
    image_.repack(std::move(repack));
  }

  void gatheredRows(const std::vector<Section::Rows> &parts, uint64_t rows, uint64_t columns) {
    std::vector<TensorRows> sources;
    uint64_t gathered = 0;
    for (const Section::Rows &part : parts) {
      const GgufTensor *tensor = find(part.tensor, quantizedType);
      if (!tensor) continue;
      if (tensor->columns() != columns) throw GgufError("unexpected shape for " + part.tensor);
      sources.push_back(partOf(planeRows(*tensor, tensor->rows(), columns), part));
      gathered += part.count;
    }
    if (sources.size() < parts.size()) return;
    if (gathered != rows) throw GgufError("unexpected shape for " + parts.front().tensor);
    image_.gatheredPlanes(std::move(sources), columns);
  }

  // BF16 or F16 values that are exactly MXFP8's load as MXFP8.
  std::pair<uint32_t, TensorRows> expertRows(const GgufTensor &tensor, uint64_t rows, uint64_t columns) {
    TensorRows source = planeRows(tensor, rows, columns, {}, true);
    const uint32_t format = gguf_format_of(source.type);
    requireTiles(format, rows, columns, tensor.name);
    return {format, std::move(source)};
  }

  void expertTensor(const std::string &name, uint64_t rows, uint64_t columns) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->rows() != rows || tensor->columns() != columns) throw GgufError("unexpected shape for " + name);
    auto [format, source] = expertRows(*tensor, rows, columns);
    Repack repack = image_.expertPlanes(format, rows, columns, name);
    repack.sources.push_back(std::move(source));
    image_.expertRepack(std::move(repack));
  }

  // Gate, up and down planes, then the experts' scales; a fused ffn_gate_up_exps holds each
  // expert's gate rows, then its up rows.
  void routedExperts(const std::string &prefix, uint64_t experts, uint64_t width, uint64_t hidden) {
    const std::string fusedName = prefix + "ffn_gate_up_exps.weight", gateName = prefix + "ffn_gate_exps.weight",
                      upName = prefix + "ffn_up_exps.weight", downName = prefix + "ffn_down_exps.weight";
    const bool gated = geometry_.moeBlockShape().gated(), unfused = !gated || !file_.find(fusedName);
    if (unfused) {
      if (gated) expertTensor(gateName, experts * width, hidden);
      else image_.expertRepack({});
      expertTensor(upName, experts * width, hidden);
    } else if (const GgufTensor *fused = find(fusedName, quantizedType)) {
      if (fused->rows() != 2 * experts * width || fused->columns() != hidden)
        throw GgufError("unexpected shape for " + fusedName);
      const auto [format, rows] = expertRows(*fused, 2 * experts * width, hidden);
      for (const uint64_t up : {0, 1}) {
        Repack repack = image_.expertPlanes(format, experts * width, hidden, fusedName);
        for (uint64_t expert = 0; expert < experts; ++expert) {
          TensorRows slice = rows;
          slice.first = (2 * expert + up) * width;
          slice.rows = width;
          repack.sources.push_back(std::move(slice));
        }
        image_.expertRepack(std::move(repack));
      }
    }
    expertTensor(downName, experts * hidden, width);
    image_.expertScales(experts, {expertScale(unfused ? gateName : fusedName, experts),
                                  expertScale(unfused ? upName : fusedName, experts), expertScale(downName, experts)});
  }

  // The .scale beside an experts tensor, by which llama.cpp multiplies each expert's products.
  ImageBuilder::ExpertScales expertScale(const std::string &weight, uint64_t experts) {
    const GgufTensor *scale = file_.find(weight.substr(0, weight.size() - 7) + ".scale"); // past ".weight"
    if (!scale) return std::vector<float>(experts, 1.0F);
    problems_.read(*scale);
    if (scale->type != ggml::kF32 || scale->elements() != experts)
      throw GgufError(scale->name + " must hold one F32 value per expert for " + weight);
    return tensorRows(*scale, 1, scale->bytes);
  }

  // Each slice runs as an expert of its own: rows of gate and up, column windows of down.
  void sharedExpert(const std::string &prefix, uint32_t slices, uint64_t width, uint64_t hidden) {
    projection(prefix + "ffn_gate_shexp.weight", slices * width, hidden);
    projection(prefix + "ffn_up_shexp.weight", slices * width, hidden);
    projection(prefix + "ffn_down_shexp.weight", hidden, width, {}, slices);
  }

  // One segment of beta's rows, then alpha's, which llama.cpp may fuse (SSM_BETA_ALPHA_CAT).
  void alphaBeta(const std::string &prefix) {
    const uint32_t heads = geometry_.gdnValueHeads;
    const auto [beta, alpha] =
        sources(prefix + "beta_alpha.weight", prefix + "beta.weight", heads, prefix + "alpha.weight", heads);
    for (const Source &source : {beta, alpha})
      if (const GgufTensor *tensor = file_.find(source.name); tensor && !holds(*tensor, source, heads))
        throw GgufError("alpha/beta must be [" + std::to_string(heads) + ", hidden] rows: " + source.name);
    const auto rowsOf = [&](const Source &source) -> Section::Rows {
      return {source.name, source.first, heads, grouped(0, 1)};
    };
    gatheredFewRows({rowsOf(beta), rowsOf(alpha)}, 2ull * heads, geometry_.hiddenSize, true);
  }

  // The parts' rows in fewer rows than a plane tile. With `planes` parts of one quantized type are repacked; all others
  // become a float tensor, whose segment reads the input unrotated (requireRotation).
  void gatheredFewRows(const std::vector<Section::Rows> &parts, uint64_t rows, uint64_t columns, bool planes) {
    std::vector<std::pair<const GgufTensor *, TensorRows>> found;
    uint64_t gathered = 0;
    for (const Section::Rows &part : parts) {
      const GgufTensor *tensor = find(part.tensor, projectionType);
      if (!tensor) continue;
      if (tensor->columns() != columns) throw GgufError("unexpected shape for " + part.tensor);
      found.push_back({tensor, partRows(*tensor, part, storedRowBytes(*tensor))});
      gathered += part.count;
    }
    if (found.size() < parts.size()) return;
    if (gathered != rows) throw GgufError("unexpected shape for " + parts.front().tensor);
    const uint32_t type = found.front().first->type;
    if (planes && quantizedType(type) && !float16Type(type) &&
        std::ranges::all_of(found, [&](const auto &part) { return part.first->type == type; })) {
      Repack repack = image_.planes(imageFormat(*found.front().first), tiledRows(rows), columns, parts.front().tensor);
      for (auto &[tensor, part] : found) repack.sources.push_back(std::move(part));
      return image_.repack(std::move(repack));
    }
    const bool bfloat16 =
        std::ranges::all_of(found, [&](const auto &part) { return floatRowsType(*part.first) == ggml::kBF16; });
    image_.descriptor(bfloat16 ? ggml::kBF16 : ggml::kF32, rows, columns, {},
                      {rows * columns * (bfloat16 ? sizeof(uint16_t) : sizeof(float)), 0, 0}, parts.front().tensor);
    std::vector<Copy> copies;
    for (auto &[tensor, part] : found)
      copies.push_back({.source = std::move(part),
                        .conversion = bfloat16                 ? valueConversion(tensor->type, ggml::kBF16)
                                      : floatType(tensor->type) ? Conversion::None
                                                                : Conversion::DequantizeToFloat32});
    image_.gather(std::move(copies));
  }

  void gatedNorm(const std::string &name, uint64_t elements) { floatNorm(name, elements); }

  void depthwise(const std::string &name, uint64_t channels, uint64_t taps) { floatNorm(name, channels * taps); }

  void indexer(const std::string &prefix, uint64_t queries, uint64_t keys, uint64_t columns) {
    floatTensor(prefix + "q_proj.weight", queries, columns);
    floatTensor(prefix + "k_proj.weight", keys, columns);
  }

  // q and k channels as stored, then value channels in grouped head order.
  void convolution(const std::string &name, uint64_t keyRows) {
    const uint32_t channels = geometry_.convolutionDimension;
    if (const GgufTensor *tensor = floatVector(name, uint64_t{channels} * kGdnConvolutionTaps))
      image_.copy(tensorRows(*tensor, channels, tensor->bytes / channels, grouped(keyRows, geometry_.gdnHeadDimension)),
                  Conversion::NarrowToBfloat16);
  }

  // Stored as -exp(A_log).
  void decay(const std::string &name) { headVector(name, Conversion::None); }
  void timeBias(const std::string &name) { headVector(name, Conversion::NarrowToBfloat16); }
  void headVector(const std::string &name, Conversion conversion) {
    const uint32_t heads = geometry_.gdnValueHeads;
    if (const GgufTensor *tensor = floatVector(name, heads))
      image_.copy(tensorRows(*tensor, heads, tensor->bytes / heads, grouped(0, 1)), conversion);
  }

  void floatValues(const std::string &name, uint64_t elements) {
    if (const GgufTensor *tensor = floatVector(name, elements)) image_.copy(tensorRows(*tensor, 1, tensor->bytes));
  }

  // As `type`, F32 or BF16.
  void gatheredValues(const std::vector<Section::Rows> &parts, uint64_t elements, uint32_t type) {
    std::vector<Copy> copies;
    uint64_t values = 0;
    for (const Section::Rows &part : parts) {
      const GgufTensor *tensor = find(part.tensor, normType);
      if (!tensor) continue;
      if (part.window >= part.windows || tensor->columns() % part.windows)
        throw GgufError("unexpected shape for " + part.tensor);
      TensorRows rows = partRows(*tensor, part, storedRowBytes(*tensor));
      rows.windows = part.windows;
      rows.window = part.window;
      values += part.count * tensor->columns() / part.windows;
      copies.push_back({.source = std::move(rows), .conversion = valueConversion(tensor->type, type)});
    }
    if (copies.size() < parts.size()) return;
    if (values != elements) throw GgufError("unexpected shape for " + parts.front().tensor);
    image_.gather(std::move(copies));
  }

  void embeddingRows(const std::string &name) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->rows() != geometry_.vocabularySize || tensor->columns() != geometry_.hiddenSize)
      throw GgufError("unexpected shape for " + name);
    copiedRows(*tensor, storedRowBytes(*tensor));
  }

  // F32 or BF16 rows as stored, other types decoded to F32; `widened` turns BF16 into F32 too.
  void floatTensor(const std::string &name, uint64_t rows, uint64_t columns, bool widened = false) {
    const GgufTensor *tensor = find(name, projectionType);
    if (!tensor) return;
    if (widened || !floatProjectionType(tensor->type)) return floatRows(name, rows, columns, true);
    if (tensor->rows() != rows || tensor->columns() != columns)
      throw GgufError("expected a [" + std::to_string(rows) + ", " + std::to_string(columns) + "] tensor: " + name);
    floatKernelRows(*tensor);
  }

  // A projection of fewer rows than a plane tile; a quantized one is padded with zero rows.
  void smallProjection(const std::string &name, uint64_t rows, uint64_t columns) {
    const GgufTensor *tensor = find(name, projectionType);
    if (!tensor) return;
    if (tensor->rows() != rows || tensor->columns() != columns) throw GgufError("unexpected shape for " + name);
    if (floatProjectionType(tensor->type)) return floatKernelRows(*tensor);
    const uint32_t format = imageFormat(*tensor);
    Repack repack = image_.planes(format, tiledRows(rows), columns, name);
    repack.sources.push_back(tensorRows(*tensor, rows, ggufRowBytes(kQuantFormats[format], columns)));
    image_.repack(std::move(repack));
  }

  void router(const std::string &name, uint64_t rows, uint64_t columns) {
    const GgufTensor *tensor = find(name, routerType);
    if (!tensor) return;
    if (tensor->rows() != rows || tensor->columns() != columns)
      throw GgufError("expected a [" + std::to_string(rows) + ", " + std::to_string(columns) + "] router: " + name);
    if (floatProjectionType(tensor->type)) return floatKernelRows(*tensor);
    copiedRows(*tensor, storedRowBytes(*tensor));
  }

  // As F32 rows, after a descriptor for a float tensor that a projection or the MoE block reads.
  void floatRows(const Source &source, uint64_t rows, uint64_t columns, bool withDescriptor) {
    const GgufTensor *tensor = find(source.name, projectionType);
    if (!tensor) return;
    if (!holds(*tensor, source, rows) || tensor->columns() != columns)
      throw GgufError("expected a [" + std::to_string(rows) + ", " + std::to_string(columns) + "] tensor: " +
                      source.name);
    if (withDescriptor)
      image_.descriptor(ggml::kF32, rows, columns, {}, {rows * columns * sizeof(float), 0, 0}, source.name);
    image_.copy(sliced(tensorRows(*tensor, tensor->rows(), storedRowBytes(*tensor)), source, rows),
                floatType(tensor->type)       ? Conversion::None
                : tensor->type == ggml::kBF16 ? Conversion::WidenToFloat32
                                              : Conversion::DequantizeToFloat32);
  }

  void storedTable(const std::string &name, uint64_t columns) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->columns() != columns) throw GgufError("unexpected shape for " + name);
    copiedRows(*tensor, storedRowBytes(*tensor));
  }

  // A DeepSeek-V4.1 compressor or indexer projection [rows, columns] as
  // stored, which the float projection runs in fp32: F32 or BF16, or a
  // quantized type's native rows, of whose decoded values it gives the
  // outputs bit for bit.
  void qsaProjection(const std::string &name, uint64_t rows, uint64_t columns) {
    const GgufTensor *tensor = find(name, routerType);
    if (!tensor) return;
    if (tensor->rows() != rows || tensor->columns() != columns)
      throw GgufError("expected a [" + std::to_string(rows) + ", " + std::to_string(columns) +
                      "] compressor or indexer projection: " + name);
    copiedRows(*tensor, storedRowBytes(*tensor));
  }

  // Quantized rows [groups * N, K] repacked as `groups` tensors [N, K] of
  // their own, group g's rows from row g * N on: DeepSeek-V4.1's grouped
  // output projection, whose 3-D tensor holds a projection per group.
  void quantizedGroups(const std::string &name, uint32_t groups, uint64_t rows, uint64_t columns) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->rows() != groups * rows || tensor->columns() != columns)
      throw GgufError("unexpected shape for " + name);
    const uint32_t format = imageFormat(tensor->type);
    const TensorRows all = tensorRows(*tensor, groups * rows, ggufRowBytes(kQuantFormats[format], columns));
    for (uint32_t group = 0; group < groups; ++group) {
      Repack repack = image_.planes(format, rows, columns, name);
      TensorRows source = all;
      source.first = group * rows;
      source.rows = rows;
      repack.sources.push_back(std::move(source));
      image_.repack(std::move(repack));
    }
  }

  // A tensor a GGUF may hold for what the target does not serve, which no
  // block reads and changes nothing it computes.
  void notServed(const std::string &name) {
    if (const GgufTensor *tensor = file_.find(name)) problems_.read(*tensor);
  }

  // Value heads of headRows rows from row `from` on, in grouped order.
  RowOrder grouped(uint64_t from, uint32_t headRows) const {
    return {from, headRows, geometry_.gdnKeyHeads, geometry_.gdnValueHeads / geometry_.gdnKeyHeads};
  }

  Image finish() { return image_.finish(); }

private:
  void reject(const std::string &name, const GgufTensor *tensor) {
    problems_.add(name, tensor ? ggmlTypeName(tensor->type) : "missing");
  }

  const GgufTensor *find(const std::string &name, bool (*accepted)(uint32_t type)) {
    const GgufTensor *tensor = file_.find(name);
    if (tensor) problems_.read(*tensor);
    if (tensor && accepted(tensor->type)) return tensor;
    if (tensor && accepted == quantizedType && floatType(tensor->type)) problems_.float32Planes = true;
    reject(name, tensor);
    return nullptr;
  }

  static bool holds(const GgufTensor &tensor, const Source &source, uint64_t rows) {
    return tensor.rows() == source.rowsOf(rows) && source.first <= tensor.rows() &&
           rows <= tensor.rows() - source.first;
  }

  static TensorRows partOf(TensorRows all, const Section::Rows &part) {
    if (!part.count || part.count > all.rows || part.first > all.rows - part.count)
      throw GgufError("unexpected shape for " + part.tensor);
    all.first = part.first;
    all.rows = part.count;
    all.order = part.order;
    return all;
  }
  TensorRows partRows(const GgufTensor &tensor, const Section::Rows &part, uint64_t rowBytes) const {
    return partOf(tensorRows(tensor, tensor.rows(), rowBytes), part);
  }

  static TensorRows sliced(TensorRows all, const Source &source, uint64_t rows) {
    all.first = source.first;
    all.rows = rows;
    return all;
  }

  const GgufTensor *floatVector(const std::string &name, uint64_t elements) {
    const GgufTensor *tensor = find(name, floatType);
    if (tensor && tensor->elements() != elements) throw GgufError("unexpected shape for " + name);
    return tensor;
  }

  // NVFP4 rows are rebuilt from block_nvfp4 and a projection's .scale; its .input_scale, the
  // activation scale of W4A4, is read but unused.
  TensorRows tensorRows(const GgufTensor &tensor, uint64_t count, uint64_t rowBytes, RowOrder order = {}) const {
    if (tensor.type != ggml::kNVFP4) {
      if (!count || count * rowBytes != tensor.bytes) throw GgufError("unexpected size for " + tensor.name);
      return {tensor.name, tensor.type, tensor.offset, count, rowBytes, order, &file_.source(tensor.file)};
    }
    const QuantFormat &format = kQuantFormats[imageFormat(tensor)];
    const GgmlTypeTraits &blocks = *ggmlTypeTraits(ggml::kNVFP4);
    const uint64_t sourceRowBytes =
        rowBytes / format.block_bytes * (format.block_elements / blocks.blockElements) * blocks.blockBytes;
    if (!count || rowBytes % format.block_bytes || count * sourceRowBytes != tensor.bytes)
      throw GgufError(tensor.name + "'s rows are not whole nvfp4 blocks of " + std::to_string(format.block_elements) +
                      " elements");
    TensorRows rows{tensor.name, format.ggml_type, tensor.offset, count, rowBytes, order, &file_.source(tensor.file)};
    rows.origin = RowOrigin::GgufNvfp4;
    rows.fileRowBytes = sourceRowBytes;
    const std::string stem = tensor.name.ends_with(".weight") ? tensor.name.substr(0, tensor.name.size() - 7) : "";
    const bool experts = stem.ends_with("_exps");
    const uint64_t values = experts ? geometry_.experts : 1;
    const auto sidecar = [&](const char *suffix) -> const GgufTensor * {
      const GgufTensor *found = stem.empty() ? nullptr : file_.find(stem + suffix);
      if (!found) return nullptr;
      if (found->type != ggml::kF32 || found->elements() != values || count % values)
        throw GgufError(found->name + " must hold " + (values == 1 ? "one F32 value" : "one F32 value per expert") +
                        " for " + tensor.name);
      problems_.read(*found);
      return found;
    };
    if (const GgufTensor *scale = experts ? nullptr : sidecar(".scale"))
      rows.scale = {&file_.source(scale->file), scale->offset, scale->bytes, count};
    sidecar(".input_scale");
    return rows;
  }

  TensorRows planeRows(const GgufTensor &tensor, uint64_t count, uint64_t columns, RowOrder order = {},
                       bool experts = false) const {
    if (!float16Type(tensor.type))
      return tensorRows(tensor, count, ggufRowBytes(kQuantFormats[imageFormat(tensor)], tensor.columns()), order);
    return float16Planes(tensorRows(tensor, count, tensor.bytes / count, order), columns, experts, options_);
  }

  void copiedRows(const GgufTensor &tensor, uint64_t rowBytes) {
    const TensorRows rows = tensorRows(tensor, tensor.rows(), rowBytes);
    image_.descriptor(rows.type, tensor.rows(), tensor.columns(), {}, {rows.rows * rows.rowBytes, 0, 0}, tensor.name);
    image_.copy(rows);
  }

  uint32_t floatRowsType(const GgufTensor &tensor) const {
    return floatKernelType(tensor.type, options_, file_.source(tensor.file), tensor.offset, tensor.elements());
  }

  // Narrows F32 to BF16 where that is lossless.
  void floatKernelRows(const GgufTensor &tensor) {
    if (floatRowsType(tensor) == tensor.type) return copiedRows(tensor, storedRowBytes(tensor));
    image_.descriptor(ggml::kBF16, tensor.rows(), tensor.columns(), {},
                      {tensor.rows() * tensor.columns() * sizeof(uint16_t), 0, 0}, tensor.name);
    image_.copy(tensorRows(tensor, tensor.rows(), storedRowBytes(tensor)), Conversion::NarrowToBfloat16);
  }

  const GgufFile &file_;
  const QwenTargetDimensions &geometry_;
  Problems &problems_;
  PlanOptions options_;
  ImageBuilder image_;
};

std::string prefix(uint32_t layer) { return "blk." + std::to_string(layer) + "."; }

// A DeepSeek-V4.1 sublayer's manifold hyper-connection mix
// (DeepSeek41MixWeights): its projection's F32 rows, then its scale and base.
void mixImage(Builder &b, const std::string &stem, uint64_t streams) {
  b.floatRows(stem + "_fn.weight", MHC_MIXES, streams, false);
  b.floatNorm(stem + "_scale.weight", 3);
  b.floatNorm(stem + "_base.weight", MHC_MIXES);
}

// DeepSeek-V4.1's GGUFs (deepseek41, model/DeepSeek41.hpp), each layer in its weights' order (DeepSeek41LayerWeights).
// The image router's selection bias (exp_probs_b_vl) is not read. The head holds the output norm before the logits.
// The Engram hash lies in the metadata (engram.token_map and the ple.* arrays) and the Engram's tables in a part of the
// split (per_layer_token_embd), which stream (DeepSeek41.cpp).
void deepSeek41Layer(Builder &b, const QwenTargetDimensions &g, uint32_t index) {
  const DeepSeek41Dimensions &d = g.deepseek;
  const std::string p = prefix(index);
  const uint64_t latent = g.attentionHeadDimension, streams = uint64_t{MHC_STREAMS} * g.hiddenSize;
  if (d.has(d.engramLayers, index)) {
    b.projection(p + "engram_kv.weight", uint64_t{MHC_STREAMS + 1} * g.hiddenSize, d.engramWidth());
    b.floatRows(p + "engram_gate.weight", MHC_STREAMS, g.hiddenSize, false);
  }
  mixImage(b, p + "hc_attn", streams);
  b.floatNorm(p + "attn_norm.weight", g.hiddenSize);
  b.projection(p + "attn_q_a.weight", d.queryRank, g.hiddenSize);
  b.floatNorm(p + "attn_q_a_norm.weight", d.queryRank);
  b.projection(p + "attn_q_b.weight", g.attentionWidth, d.queryRank);
  b.projection(p + "attn_kv.weight", latent, g.hiddenSize);
  b.floatNorm(p + "attn_kv_a_norm.weight", latent);
  b.floatNorm(p + "attn_sinks.weight", g.attentionQueryHeads);
  if (d.has(d.compressorLayers, index)) {
    b.qsaProjection(p + "attn_compressor_kv.weight", latent, g.hiddenSize);
    if (d.has(d.pairedLayers, index)) b.qsaProjection(p + "attn_compressor_gate.weight", latent, g.hiddenSize);
    b.floatNorm(p + "attn_compressor_norm.weight", latent);
    b.qsaProjection(p + "indexer.attn_k.weight", d.indexerHeadDimension, latent);
    b.floatNorm(p + "indexer.k_norm.weight", d.indexerHeadDimension);
  }
  if (d.has(d.indexerLayers, index)) {
    b.qsaProjection(p + "indexer.attn_q_b.weight", uint64_t{d.indexerHeads} * d.indexerHeadDimension, d.queryRank);
    b.qsaProjection(p + "indexer.proj.weight", d.indexerHeads, g.hiddenSize);
  }
  b.quantizedGroups(p + "attn_output_a.weight", d.outputGroups, d.outputRank, d.groupWidth(g.attentionWidth));
  b.projection(p + "attn_output_b.weight", g.hiddenSize, uint64_t{d.outputGroups} * d.outputRank);
  mixImage(b, p + "hc_ffn", streams);
  b.floatNorm(p + "ffn_norm.weight", g.hiddenSize);
  // The order readMoeBlock reads: router, routed and shared experts, then the router's selection bias.
  b.router(p + "ffn_gate_inp.weight", g.experts, g.hiddenSize);
  b.routedExperts(p, g.experts, g.expertIntermediateSize, g.hiddenSize);
  b.sharedExpert(p, g.sharedExpertSlices, g.expertIntermediateSize, g.hiddenSize);
  b.floatNorm(p + "exp_probs_b.bias", g.experts);
  b.notServed(p + "exp_probs_b_vl.bias");
}

// The layers' images, then the head's, the embedding's and a PLE table's.
template <class Layer, class Head>
std::vector<Image> targetImages(const GgufFile &file, const QwenTargetDimensions &g, uint32_t layerImages,
                                PlanOptions options, const Layer &layer, const Head &head) {
  Problems problems;
  std::vector<Image> images;
  for (uint32_t index = 0; index < layerImages; ++index) {
    Builder image(file, g, problems, "layer-" + std::to_string(index) + ".bin", index,
                  g.isFullAttentionLayer(index) ? 1u : 0u, options);
    layer(image, index);
    images.push_back(image.finish());
  }
  Builder headImage(file, g, problems, "head.bin", layerImages, 2, options);
  head(headImage);
  headImage.projection({"output.weight"}, g.vocabularySize, g.hiddenSize);
  images.push_back(headImage.finish());
  Builder embedding(file, g, problems, "embedding.bin", g.vocabularySize, g.hiddenSize, options);
  const std::string tokens = "token_embd.weight";
  embedding.embeddingRows(tokens);
  images.push_back(embedding.finish());
  if (options.streamTable && g.streamsTokenTable && problems.empty())
    images.back().streamedRows = tableRows(file, tokens, g.hiddenSize);
  if (g.pleWidth()) {
    const std::string table = "per_layer_token_embd.weight";
    Builder b(file, g, problems, "ple.bin", g.pleLayer, kTableImageType, options);
    b.storedTable(table, g.pleHeadDimension);
    images.push_back(b.finish());
    if (options.streamTable && problems.empty())
      images.back().streamedRows = tableRows(file, table, g.pleHeadDimension);
  }
  // DeepSeek-V4.1's Engram tables lie in no image, as they stream from the part of the split that holds them
  // (deepSeek41EngramTables); they are checked as a family's table is.
  if (g.deepseek.engramNgram) {
    Builder b(file, g, problems, "engram.bin", g.layers, kTableImageType, options);
    b.storedTable("per_layer_token_embd.weight", g.deepseek.engramHeadDimension);
  }
  const GgufMetadata &metadata = file.metadata();
  problems.addUnread(file, layerImages,
                     metadata.unsignedValue(metadata.architecture() + ".nextn_predict_layers").value_or(0));
  if (!problems.empty()) throw GgufError(problems.refusal());
  return images;
}

void addSection(Builder &b, const QwenTargetDimensions &g, const Section &section) {
  switch (section.kind) {
  case Section::Kind::Norm: return b.floatNorm(section.name, section.rows, section.factor, section.order);
  case Section::Kind::Ones: return b.ones(section.rows);
  case Section::Kind::Values:
    return section.gathered.empty() ? b.floatValues(section.name, section.rows)
                                    : b.gatheredValues(section.gathered, section.rows, ggml::kF32);
  case Section::Kind::ExactBfloat16:
    return b.gatheredValues(section.gathered.empty() ? std::vector<Section::Rows>{{section.name, 0, 1}}
                                                     : section.gathered,
                            section.rows, ggml::kBF16);
  case Section::Kind::Quantized:
    return section.gathered.empty() ? b.projection(section.name, section.rows, section.columns, section.order)
                                    : b.gatheredRows(section.gathered, section.rows, section.columns);
  case Section::Kind::FloatTensor:
    return section.gathered.empty() ? b.floatTensor(section.name, section.rows, section.columns, section.widened)
                                    : b.gatheredFewRows(section.gathered, section.rows, section.columns, false);
  case Section::Kind::SmallProjection: return b.smallProjection(section.name, section.rows, section.columns);
  case Section::Kind::Router: return b.router(section.name, section.rows, section.columns);
  case Section::Kind::RoutedExperts:
    return b.routedExperts(section.name, section.rows, section.columns, g.moeBlockShape().hiddenSize);
  }
}

// The rotation must name every tensor whose segments read H (D x), and the token table the rotated
// gather decodes.
void requireRotation(const GgufFile &file, const QwenTargetDimensions &g, const std::vector<Image> &images) {
  const GgufRotation &rotation = *file.rotation();
  if (g.ffnKind == QwenFfnKind::SparseMoe) throw GgufError("rotated weights are supported for dense targets only");
  if (!rotation.valueHeadsGrouped)
    throw GgufError("rotated GDN inputs must keep their value heads grouped (prism.hadamard.gdn_v_grouped)");
  std::set<std::string, std::less<>> repacked;
  for (const Image &image : images)
    for (const Repack &repack : image.repacks)
      for (const TensorRows &source : repack.sources) repacked.insert(source.name);
  if (rotation.weights != repacked)
    throw GgufError("the rotation must name every quantized tensor of the target and nothing else");
  if (rotation.tables != std::set<std::string, std::less<>>{"token_embd.weight"} ||
      file.require("token_embd.weight").type != ggml::kPQ2_0)
    throw GgufError("the rotation's one token table must be token_embd.weight in PQ2_0");
}

} // namespace

std::vector<StreamedExperts> streamedExperts(std::span<const Image> layers) {
  std::vector<StreamedExperts> result;
  for (const Image &layer : layers)
    if (layer.experts) result.push_back(*layer.experts);
  return result;
}

uint64_t loadedBytes(const Image &image) { return image.streamedRows ? 0 : image.bytes; }

WeightForm weightForm(uint32_t type, WeightReader reader, Float16Weights weights, bool exactMxfp8,
                      bool exactBfloat16) noexcept {
  if (reader == WeightReader::Planes && float16Type(type))
    return exactMxfp8 ? WeightForm::Mxfp8 : weights == Float16Weights::Q8_0 ? WeightForm::Q8_0 : WeightForm::Stored;
  if (reader == WeightReader::FloatKernel && floatType(type) && exactBfloat16) return WeightForm::Bfloat16;
  return WeightForm::Stored;
}

TensorRows float16Planes(TensorRows stored, uint64_t columns, bool experts, const PlanOptions &options) {
  const uint32_t type = gguf_format_of(stored.type);
  if (type != GGUF_FMT_BF16 && type != GGUF_FMT_F16) throw GgufError("not a tensor of 16-bit floats: " + stored.name);
  const bool mxfp8 = experts && !(columns % ggufColumnUnit(kQuantFormats[GGUF_FMT_MXFP8])) && options.exactlyMxfp8 &&
                     options.exactlyMxfp8(*stored.file, stored.offset, stored.rows * stored.rowBytes / 2, stored.type);
  const uint32_t form = quant_float16_form(type, columns);
  const WeightForm loaded = weightForm(stored.type, WeightReader::Planes, options.weights, mxfp8, false);
  const uint32_t format = loaded == WeightForm::Mxfp8  ? GGUF_FMT_MXFP8
                          : loaded == WeightForm::Q8_0 ? GGUF_FMT_Q80
                                                       : form;
  if (format != form) {
    stored.origin = RowOrigin::QuantizedFloat16;
    stored.fileType = stored.type;
    stored.fileRowBytes = stored.rowBytes;
    stored.rowBytes = ggufRowBytes(kQuantFormats[format], stored.rowBytes / 2);
  }
  stored.type = kQuantFormats[format].ggml_type;
  return stored;
}

uint32_t floatKernelType(uint32_t type, const PlanOptions &options, const WeightSource &file, uint64_t offset,
                         uint64_t values) {
  const bool exact = floatType(type) && options.exactlyBfloat16 && options.exactlyBfloat16(file, offset, values);
  return weightForm(type, WeightReader::FloatKernel, options.weights, false, exact) == WeightForm::Bfloat16
             ? ggml::kBF16
             : type;
}

void splitHead(Image &image) {
  if (image.repacks.empty()) return;
  Repack &head = image.repacks.back();
  if (head.norms || !quant_splits(head.format)) return;
  head.plane1 = head.plane0 + head.rows * (head.columns / 32) * QUANT_LEADING_BYTES;
  head.norms = alignWeightOffset(image.bytes);
  image.bytes = alignWeightOffset(head.norms + head.rows * sizeof(float));
}

std::string imageFormats(const Image &image) {
  const auto typeName = [](uint32_t type) -> std::string {
    if (type == ggml::kF32) return "f32";
    const uint32_t format = gguf_format_of(type);
    return format == GGUF_FMT_COUNT ? "ggml" + std::to_string(type) : kQuantFormats[format].name;
  };
  std::vector<std::string> lines;
  const auto repack = [&](const Repack &r) {
    std::string names;
    for (const TensorRows &source : r.sources) names += (names.empty() ? "" : "+") + source.name;
    lines.push_back(names + " " + kQuantFormats[r.format].name + " " + std::to_string(r.rows) + "x" +
                    std::to_string(r.columns));
  };
  for (const Repack &r : image.repacks) repack(r);
  const auto trellis = [&](const OqhSection &part) {
    const OqhProjection &source = *part.source;
    lines.push_back(part.name + " oqh3/" + std::to_string(source.code) + " " + std::to_string(part.first) +
                    "+" + std::to_string(part.rows) + "x" + std::to_string(source.columns) + "x" +
                    std::to_string(source.experts) + " rot=" + std::to_string(source.rotIn) + "/" +
                    std::to_string(source.rotOut));
  };
  for (const OqhSection &part : image.trellis) trellis(part);
  if (image.experts) {
    if (image.experts->trellis.front().source)
      for (const auto &part : image.experts->trellis) trellis(part);
    else
      for (const Repack &r : image.experts->projections)
        if (r.rows) repack(r);
  }
  for (const Copy &copy : image.copies) {
    const std::string written = copy.conversion == Conversion::None              ? typeName(copy.source.type)
                                : copy.conversion == Conversion::NarrowToBfloat16 ? std::string("bf16")
                                                                                 : std::string("f32");
    lines.push_back(copy.source.name + " " + std::to_string(copy.source.first) + "+" +
                    std::to_string(copy.source.rows) + " " + written);
  }
  std::sort(lines.begin(), lines.end());
  std::string result;
  for (const std::string &line : lines) result += line + "\n";
  return result;
}

bool mxfp8Block(std::span<const float, 32> values, std::span<uint8_t, 33> block) noexcept {
  // A finite float's magnitude as significand * 2^exponent, the significand 24 bits wide. E4M3
  // holds 1.mmm * 2^e for e of -6 to 8, at most 1.75 * 2^8, and subnormals m * 2^-9.
  const auto split = [](uint32_t magnitude) {
    if (magnitude >= 0x00800000) return std::pair{(magnitude & 0x7FFFFF) | 0x800000, int(magnitude >> 23) - 150};
    const int shift = std::countl_zero(magnitude) - 8;
    return std::pair{magnitude << shift, -149 - shift};
  };
  uint32_t largest = 0;
  for (const float value : values) largest = std::max(largest, std::bit_cast<uint32_t>(value) & 0x7FFFFFFFU);
  if (largest >= 0x7F800000) return false;
  // The smallest exponent whose E4M3 range holds the largest magnitude, at least E8M0's 2^-127.
  int scale = -127;
  if (largest) {
    const auto [significand, exponent] = split(largest);
    scale = std::max(scale, exponent + 23 - 8 + (significand > 0xE00000));
  }
  block[0] = static_cast<uint8_t>(scale + 127);
  for (size_t i = 0; i < values.size(); ++i) {
    const uint32_t bits = std::bit_cast<uint32_t>(values[i]);
    uint8_t code = 0;
    if (const uint32_t magnitude = bits & 0x7FFFFFFFU) {
      const auto [significand, exponent] = split(magnitude);
      // A normal of exponent e >= -6 with three significand bits, or a subnormal in units of 2^-9.
      if (const int e = exponent + 23 - scale; e >= -6) {
        if (significand & 0xFFFFF) return false;
        code = static_cast<uint8_t>((e + 7) << 3 | (significand >> 20 & 7));
      } else {
        const int shift = scale - 9 - exponent;
        if (shift >= 24 || significand & ((1U << shift) - 1)) return false;
        code = static_cast<uint8_t>(significand >> shift);
      }
    }
    block[1 + i] = static_cast<uint8_t>(bits >> 24 & 0x80) | code;
  }
  return true;
}

uint64_t convertedBytes(const TensorRows &source, Conversion conversion, uint64_t sourceBytes) {
  switch (conversion) {
  case Conversion::NarrowToBfloat16: return source.type == ggml::kF16 ? sourceBytes : sourceBytes / 2;
  case Conversion::WidenToFloat32: return sourceBytes * 2;
  case Conversion::CenteredNorm: case Conversion::ScaledNorm: case Conversion::TransposeToFloat32:
  case Conversion::Decay: case Conversion::Logistic:
    return source.type == ggml::kBF16 || source.type == ggml::kF16 ? sourceBytes * 2 : sourceBytes;
  case Conversion::DequantizeToFloat32: {
    const uint64_t columns = decodedColumns(source);
    if (sourceBytes % source.rowBytes) throw GgufError("decoded bytes are not whole rows: " + source.name);
    return sourceBytes / source.rowBytes * columns * sizeof(float);
  }
  case Conversion::None: break;
  }
  return sourceBytes;
}

uint64_t decodedColumns(const TensorRows &rows) {
  const uint32_t format = gguf_format_of(rows.type);
  if (format == GGUF_FMT_COUNT) throw GgufError("not a quantized tensor: " + rows.name);
  const uint64_t block = kQuantFormats[format].block_elements;
  const uint64_t columns = rows.rowBytes * block / quant_stored_row_bytes(format, block);
  if (!columns || quant_stored_row_bytes(format, columns) != rows.rowBytes)
    throw GgufError("decoded rows are not rows as stored: " + rows.name);
  return columns;
}

ImageBuilder::ImageBuilder(std::string name, uint32_t layer, uint32_t type, bool streamExperts, bool uniformQ4K)
    : streamExperts_(streamExperts), uniformQ4K_(uniformQ4K) {
  image_.name = std::move(name);
  image_.magic = kGgufImageMagic;
  image_.layer = layer;
  image_.type = type;
  const auto header = weightFileHeader(image_.magic, layer, type);
  image_.fills.push_back({0, {header.begin(), header.end()}});
  cursor_ = residentCursor_ = header.size();
}

uint64_t ImageBuilder::section(uint64_t bytes) {
  if (!bytes) throw GgufError("empty image section in " + image_.name);
  const uint64_t start = alignWeightOffset(cursor_);
  cursor_ = start + bytes;
  residentCursor_ = alignWeightOffset(residentCursor_) + bytes;
  return start;
}

void ImageBuilder::copy(TensorRows source, Conversion conversion, double factor) {
  gather({{.source = std::move(source), .conversion = conversion, .factor = factor}});
}

void ImageBuilder::copyAt(uint64_t destination, TensorRows source, Conversion conversion, double factor) {
  image_.copies.push_back({.destination = destination, .source = std::move(source), .conversion = conversion,
                           .factor = factor});
}

void ImageBuilder::values(std::span<const float> given) {
  const auto *bytes = reinterpret_cast<const uint8_t *>(given.data());
  image_.fills.push_back({section(given.size_bytes()), {bytes, bytes + given.size_bytes()}});
}

void ImageBuilder::gather(std::vector<Copy> copies) {
  uint64_t bytes = 0;
  for (Copy &copy : copies) {
    copy.destination = bytes;
    bytes += convertedBytes(copy.source, copy.conversion, copy.source.rows * copy.source.imageRowBytes());
  }
  const uint64_t start = section(bytes);
  for (Copy &copy : copies) {
    copy.destination += start;
    image_.copies.push_back(std::move(copy));
  }
}

void ImageBuilder::descriptor(uint32_t type, uint64_t rows, uint64_t columns, const QuantFormat &format,
                              const GgufPlaneBytes &bytes, const std::string &name) {
  if (rows > std::numeric_limits<uint32_t>::max() || columns > std::numeric_limits<uint32_t>::max())
    throw GgufError("tensor is too large for its descriptor: " + name);
  const auto encoded = GgufTensorDescriptor{.type = type,
                                            .outputSize = static_cast<uint32_t>(rows),
                                            .inputSize = static_cast<uint32_t>(columns),
                                            .p0 = format.plane0_bytes,
                                            .p1 = format.plane1_bytes,
                                            .metaBytes = format.meta_bytes,
                                            .metaGroups = format.meta_groups,
                                            .plane0Bytes = bytes.plane0,
                                            .plane1Bytes = bytes.plane1,
                                            .metaTotalBytes = bytes.meta}
                           .encode();
  image_.fills.push_back({section(encoded.size()), {encoded.begin(), encoded.end()}});
}

Repack ImageBuilder::planes(uint32_t format, uint64_t rows, uint64_t columns, const std::string &name) {
  Repack result = tiledRepack(format, rows, columns, name);
  result.uniform = uniformQ4K_ && format == GGUF_FMT_Q4K;
  const QuantFormat layout = quant_planes(result.planes());
  const GgufPlaneBytes bytes = ggufPlaneBytes(layout, rows, columns);
  descriptor(layout.ggml_type, rows, columns, layout, bytes, name);
  result.plane0 = section(bytes.plane0);
  result.plane1 = bytes.plane1 ? section(bytes.plane1) : 0;
  result.meta = section(bytes.meta);
  return result;
}

void ImageBuilder::repack(Repack repack) { image_.repacks.push_back(std::move(repack)); }

void ImageBuilder::gatheredPlanes(std::vector<TensorRows> parts, uint64_t columns) {
  for (auto run = parts.begin(); run != parts.end();) {
    const auto end = std::find_if(run, parts.end(), [&](const TensorRows &part) { return part.type != run->type; });
    uint64_t rows = 0;
    for (auto part = run; part != end; ++part) rows += part->rows;
    Repack tensor = planes(gguf_format_of(run->type), rows, columns, run->name);
    tensor.sources.assign(std::make_move_iterator(run), std::make_move_iterator(end));
    repack(std::move(tensor));
    run = end;
  }
}

void ImageBuilder::trellis(const std::string &name, const OqhProjection &source, uint32_t first, uint32_t rows,
                           bool routed) {
  if (!rows || first > source.rows || rows > source.rows - first || source.experts > UINT32_MAX / rows)
    throw GgufError("invalid oQh projection slice: " + name);
  const auto d = oqhDescriptor(source.code, rows * source.experts, source.columns, source.experts, source.rotIn,
                               source.rotOut);
  if (!d || first % source.rotOut)
    throw GgufError("oQh projection must contain whole rotation blocks: " + name);
  const auto bytes = d->encode();
  if (routed && streamExperts_) {
    if (!image_.experts) image_.experts.emplace();
    auto &parts = image_.experts->trellis;
    if (expertProjections_ == parts.size())
      throw GgufError("a layer has more than three routed expert tensors: " + image_.name);
    for (const uint64_t size : {uint64_t{bytes.size()}, d->plane0Bytes, d->plane1Bytes, d->metaTotalBytes})
      residentCursor_ = alignWeightOffset(residentCursor_) + size;
    parts[expertProjections_++] = {name, &source, first, rows, *d, 0, 0, 0};
    return;
  }
  image_.fills.push_back({section(bytes.size()), {bytes.begin(), bytes.end()}});
  image_.trellis.push_back({name, &source, first, rows, *d,
                            section(d->plane0Bytes), section(d->plane1Bytes), section(d->metaTotalBytes)});
}

Repack ImageBuilder::expertPlanes(uint32_t format, uint64_t rows, uint64_t columns, const std::string &name) {
  if (!streamExperts_) return planes(format, rows, columns, name);
  // As planes() lays its sections out.
  const GgufPlaneBytes bytes = ggufPlaneBytes(kQuantFormats[format], rows, columns);
  const uint64_t descriptorBytes = GgufTensorDescriptor{}.encode().size();
  for (const uint64_t section : {descriptorBytes, bytes.plane0, bytes.plane1, bytes.meta})
    if (section) residentCursor_ = alignWeightOffset(residentCursor_) + section;
  return tiledRepack(format, rows, columns, name);
}

void ImageBuilder::expertRepack(Repack repack) {
  if (!streamExperts_) {
    if (repack.rows) this->repack(std::move(repack));
    return;
  }
  if (!image_.experts) image_.experts.emplace();
  auto &projections = image_.experts->projections;
  if (expertProjections_ == projections.size())
    throw GgufError("a layer has more than three routed expert tensors: " + image_.name);
  projections[expertProjections_++] = std::move(repack);
}

void ImageBuilder::expertScales(uint64_t experts, const std::array<ExpertScales, 3> &scales) {
  const uint64_t rowBytes = experts * sizeof(float);
  uint64_t destination = section(scales.size() * rowBytes);
  for (const ExpertScales &scale : scales) {
    if (const auto *rows = std::get_if<TensorRows>(&scale)) {
      if (rows->rows * rows->rowBytes != rowBytes)
        throw GgufError("expert scales do not hold one value per expert: " + rows->name);
      copyAt(destination, *rows, Conversion::None);
    } else {
      const std::vector<float> &values = std::get<std::vector<float>>(scale);
      if (values.size() != experts) throw GgufError("expert scales do not hold one value per expert");
      const auto *bytes = reinterpret_cast<const uint8_t *>(values.data());
      image_.fills.push_back({destination, {bytes, bytes + rowBytes}});
    }
    destination += rowBytes;
  }
}

Image ImageBuilder::finish() {
  image_.bytes = alignWeightOffset(cursor_);
  image_.residentBytes = alignWeightOffset(residentCursor_);
  return std::move(image_);
}

namespace {

void requireQwen4Metadata(MetadataCheck &check, const QwenTargetDimensions &g) {
  check.expect("hyper_connection.count", g.hyperConnections);
  check.expect("hyper_connection.low_rank", g.hyperRank);
  check.expect("attention.indexer.head_count", g.indexerHeads);
  check.expect("attention.indexer.key_length", g.indexerHeadDimension);
  check.expect("attention.indexer.top_k", g.indexerTokens());
  check.expect("ple.ngram_size", g.pleNgram);
  check.expect("ple.heads_per_ngram", g.pleHeadsPerNgram);
  check.expect("ple.conv_kernel", g.pleConvolutionTaps);
  check.expect("embedding_length_per_layer_input", g.pleHeadDimension);
  check.expectArray("attention.compress_ratios", [&](std::span<const double> ratios) {
    bool matches = ratios.size() >= g.layers;
    for (uint32_t layer = 0; matches && layer < g.layers; ++layer)
      matches = ratios[layer] == (g.isFullAttentionLayer(layer) ? g.indexerBlockTokens : 0);
    return matches;
  });
  check.expectArray("ple.layers",
                    [&](std::span<const double> layers) { return layers.size() == 1 && layers[0] == g.pleLayer; });
}

void requireFlintMetadata(MetadataCheck &check, const QwenTargetDimensions &g) {
  // llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX and _SIGMOID.
  constexpr uint64_t kSoftmaxGating = 1, kSigmoidGating = 2;
  check.expect("attention.sliding_window", g.slidingWindow);
  check.expect("leading_dense_block_count", g.leadingDenseLayers);
  check.expect("feed_forward_length", g.intermediateSize);
  check.expect("expert_shared_count", g.sharedExpertSlices);
  check.expect("expert_gating_func",
               g.moeRouter == ops::MoeRouter::SigmoidNormalized ? kSigmoidGating : kSoftmaxGating);
  check.expect("expert_weights_norm", 1);
  check.expectFloat("expert_weights_scale", 1.0);
  const auto pattern = [&g](uint64_t mask) {
    return [&g, mask](std::span<const double> values) {
      bool matches = values.size() == g.layers;
      for (uint32_t layer = 0; matches && layer < g.layers; ++layer)
        matches = values[layer] == double(layer < 64 && (mask >> layer & 1));
      return matches;
    };
  };
  check.expectArray("attention.sliding_window_pattern", pattern(g.slidingLayers));
  check.expectArray("attention.rope_pattern", pattern(~g.unrotatedLayers));
}

// The expert_gating_func of DeepSeek-V4.1's sqrt(softplus) router, as its GGUFs state it.
constexpr uint64_t kSqrtSoftplusGating = 4;

// Its arrays: each layer's compress ratio (the array also holds its draft layers'), the layers of each role, and one
// SwiGLU clamp for every expert. Its norms take its own epsilon and its RoPE YaRN's scaling.
void requireDeepSeek41Metadata(MetadataCheck &check, const QwenTargetDimensions &g) {
  const DeepSeek41Dimensions &d = g.deepseek;
  check.expectArray("attention.compress_ratios", [&](std::span<const double> ratios) {
    bool matches = ratios.size() >= g.layers;
    for (uint32_t layer = 0; matches && layer < g.layers; ++layer)
      matches = ratios[layer] == (!d.has(d.compressedLayers, layer) ? 0.0 : d.has(d.pairedLayers, layer) ? 2.0 : 1.0);
    return matches;
  });
  const auto layersOf = [&](uint64_t bits) {
    return [&g, bits](std::span<const double> ids) {
      uint64_t found = 0;
      for (const double id : ids) {
        if (id < 0 || id >= g.layers || id != std::floor(id)) return false;
        found |= uint64_t{1} << static_cast<uint32_t>(id);
      }
      return ids.size() == static_cast<size_t>(std::popcount(bits)) && found == bits;
    };
  };
  check.expectArray("attention.kv_source_layers", layersOf(d.compressorLayers));
  check.expectArray("attention.indexer.source_layers", layersOf(d.indexerLayers));
  check.expectArray("ple.layers", layersOf(d.engramLayers));
  const auto clamped = [&](std::span<const double> clamps) {
    bool same = clamps.size() >= g.layers;
    for (uint32_t layer = 0; same && layer < g.layers; ++layer) same = clamps[layer] == double(d.swigluLimit);
    return same;
  };
  check.expectArray("swiglu_clamp_exp", clamped);
  check.expectArray("swiglu_clamp_shexp", clamped);
  check.expect("attention.q_lora_rank", d.queryRank);
  check.expect("attention.output_lora_rank", d.outputRank);
  check.expect("attention.output_group_count", d.outputGroups);
  check.expect("attention.sliding_window", g.slidingWindow);
  check.expect("attention.indexer.head_count", d.indexerHeads);
  check.expect("attention.indexer.key_length", d.indexerHeadDimension);
  check.expect("attention.indexer.top_k", d.indexerTopGroups);
  check.expect("attention.indexer.candidate_source_layer", d.candidateLayer);
  check.expect("attention.indexer.candidate_block_size", d.candidateBlockGroups);
  check.expect("attention.indexer.candidate_top_k_blocks", d.candidateTopBlocks);
  check.expect("hyper_connection.count", MHC_STREAMS);
  check.expect("hyper_connection.sinkhorn_iterations", d.sinkhornIterations);
  check.expect("expert_shared_count", g.sharedExpertSlices);
  check.expect("expert_gating_func", kSqrtSoftplusGating);
  check.expect("expert_weights_norm", 1);
  // No layer routes by token hashes, which its MoE would not apply.
  check.expect("hash_layer_count", 0);
  check.expect("ple.heads_per_ngram", d.engramHeads);
  check.expect("embedding_length_per_layer_input", d.engramHeadDimension);
  check.expect("ple.ngram_size", d.engramNgram);
  check.expect("engram.pad_token_id", d.engramPadToken);
  check.expect("rope.scaling.original_context_length", d.yarnOriginalContextTokens);
  check.expectFloat("attention.layer_norm_rms_epsilon", d.normEpsilon);
  check.expectFloat("hyper_connection.epsilon", d.hcEpsilon);
  check.expectFloat("expert_weights_scale", d.routeScale);
  check.expectFloat("attention.compress_rope_freq_base", d.compressRopeTheta);
  check.expectFloat("rope.scaling.factor", d.yarnFactor);
  check.expectFloat("rope.scaling.yarn_beta_fast", d.yarnBetaFast);
  check.expectFloat("rope.scaling.yarn_beta_slow", d.yarnBetaSlow);
}

// Throws GgufError naming every key that differs from the target's geometry.
void requireMetadata(const GgufFile &file, std::string_view architecture, const QwenTargetDimensions &geometry) {
  const GgufMetadata &metadata = file.metadata();
  const std::string arch(architecture);
  MetadataCheck check(file, architecture);
  check.expect("block_count", geometry.layers + metadata.unsignedValue(arch + ".nextn_predict_layers").value_or(0));
  check.expect("embedding_length", geometry.hiddenSize);
  check.expect("attention.head_count", geometry.attentionWidth / geometry.attentionHeadDimension);
  check.expect("attention.head_count_kv", geometry.attentionKvHeads);
  check.expect("attention.key_length", geometry.attentionHeadDimension);
  check.expect("attention.value_length", geometry.attentionHeadDimension);
  // Optional where the RoPE rotates whole heads.
  if (2 * geometry.rotaryPairs != geometry.attentionHeadDimension ||
      metadata.unsignedValue(arch + ".rope.dimension_count"))
    check.expect("rope.dimension_count", 2ull * geometry.rotaryPairs);
  check.expectFloat("rope.freq_base", geometry.rotaryTheta);
  // DeepSeek-V4.1's norms take an epsilon of their own (requireDeepSeek41Metadata) and its RoPE YaRN's scaling.
  const bool deepseek = geometry.deepseek.present();
  if (!deepseek) check.expectFloat("attention.layer_norm_rms_epsilon", geometry.rmsEpsilon);
  const std::string scaled = deepseek ? "yarn" : "none";
  if (const auto scaling = metadata.stringValue(arch + ".rope.scaling.type");
      scaling ? *scaling != scaled : deepseek)
    check.mismatch("rope.scaling.type " + scaling.value_or("missing") + " (expected " + scaled + ")");
  if (geometry.gdnLayerCount()) {
    check.expect("full_attention_interval", geometry.fullAttentionPeriod);
    check.expect("ssm.conv_kernel", kGdnConvolutionTaps);
    check.expect("ssm.group_count", geometry.gdnKeyHeads);
    check.expect("ssm.time_step_rank", geometry.gdnValueHeads);
    check.expect("ssm.state_size", geometry.gdnHeadDimension);
    check.expect("ssm.inner_size", uint64_t{geometry.gdnValueHeads} * geometry.gdnHeadDimension);
  }
  if (arch == "qwen4exp") requireQwen4Metadata(check, geometry);
  else if (arch == "flint") requireFlintMetadata(check, geometry);
  else if (arch == "deepseek41") requireDeepSeek41Metadata(check, geometry);
  else if (arch != "qwen35" && arch != "qwen35moe") throw GgufError("no GGUF family plans architecture " + arch);
  if (geometry.ffnKind == QwenFfnKind::SparseMoe) {
    check.expect("expert_count", geometry.experts);
    check.expect("expert_used_count", geometry.expertsPerToken);
    check.expect("expert_feed_forward_length", geometry.expertIntermediateSize);
    // DeepSeek-V4.1's GGUFs state their shared experts as a count of routed widths (expert_shared_count).
    if (!deepseek)
      check.expect("expert_shared_feed_forward_length",
                   uint64_t{geometry.sharedExpertSlices} * geometry.expertIntermediateSize);
  } else {
    check.expect("feed_forward_length", geometry.intermediateSize);
  }
  check.finish();
}

} // namespace

MetadataCheck::MetadataCheck(const GgufFile &file, std::string_view architecture)
    : file_(file), prefix_(std::string(architecture) + ".") {
  const std::string found = file.metadata().architecture();
  if (found != architecture)
    throw GgufError("GGUF architecture is " + found + ", but the model's target is " + std::string(architecture));
}

void MetadataCheck::mismatch(const std::string &text) { mismatched_ += (mismatched_.empty() ? "" : ", ") + text; }

void MetadataCheck::expect(std::string_view key, uint64_t value) {
  const std::optional<uint64_t> found = file_.metadata().unsignedValue(prefix_ + std::string(key));
  if (found != value)
    mismatch(std::string(key) + " " + (found ? std::to_string(*found) : "missing") + " (expected " +
             std::to_string(value) + ")");
}

// Equal up to F32 rounding.
void MetadataCheck::expectFloat(std::string_view key, double value) {
  const std::optional<double> found = file_.metadata().floatValue(prefix_ + std::string(key));
  if (found && std::abs(*found - value) <= value * 1e-6) return;
  std::ostringstream text;
  text << key << ' ';
  if (found) text << *found;
  else text << "missing";
  text << " (expected " << value << ')';
  mismatch(text.str());
}

void MetadataCheck::expectArray(std::string_view key, const std::function<bool(std::span<const double>)> &matches) {
  const std::optional<std::span<const double>> values = file_.numericArray(prefix_ + std::string(key));
  if (!values || !matches(*values)) mismatch(std::string(key));
}

void MetadataCheck::finish() const {
  if (!mismatched_.empty()) throw GgufError("GGUF metadata does not match the target: " + mismatched_);
}

std::vector<Image> planImages(const GgufFile &file, std::string_view architecture,
                              const QwenTargetDimensions &geometry, PlanOptions options) {
  requireMetadata(file, architecture, geometry);
  std::vector<Image> images = targetImages(
      file, geometry, geometry.layers, options,
      [&](Builder &b, uint32_t index) {
        if (geometry.deepseek.present()) return deepSeek41Layer(b, geometry, index);
        hybrid::layerSections(b, geometry, "blk." + std::to_string(index) + ".", index);
      },
      [&](Builder &b) {
        if (geometry.deepseek.present()) return b.floatNorm("output_norm.weight", geometry.hiddenSize);
        hybrid::headSections(b, geometry, "");
      });
  if (file.rotation()) requireRotation(file, geometry, images);
  return images;
}

std::vector<Image> planDSparkImages(const GgufFile &file, const QwenTargetDimensions &g, uint32_t mainLayers,
                                    uint32_t markovRank) {
  const GgufMetadata &metadata = file.metadata();
  const std::string arch = "dflash";
  if (metadata.architecture() != arch)
    throw GgufError("GGUF architecture is " + metadata.architecture() + ", but a DSpark draft's is " + arch);
  const DeepSeek41Dimensions &d = g.deepseek;
  std::string mismatched;
  const auto mismatch = [&](std::string_view key) { mismatched += (mismatched.empty() ? "" : ", ") + std::string(key); };
  const auto expect = [&](const char *key, uint64_t value) {
    if (metadata.unsignedValue(arch + "." + key) != value) mismatch(key);
  };
  const auto expectFloat = [&](const char *key, double value) {
    const std::optional<double> found = metadata.floatValue(arch + "." + key);
    if (!found || std::abs(*found - value) > value * 1e-6) mismatch(key);
  };
  expect("block_count", g.layers);
  expect("embedding_length", g.hiddenSize);
  expect("attention.head_count", g.attentionWidth / g.attentionHeadDimension);
  expect("attention.head_count_kv", g.attentionKvHeads);
  expect("attention.key_length", g.attentionHeadDimension);
  expect("attention.value_length", g.attentionHeadDimension);
  expect("rope.dimension_count", 2ull * g.rotaryPairs);
  expect("attention.q_lora_rank", d.queryRank);
  expect("attention.output_lora_rank", d.outputRank);
  expect("attention.output_group_count", d.outputGroups);
  expect("attention.sliding_window", g.slidingWindow);
  expect("hyper_connection.count", MHC_STREAMS);
  expect("hyper_connection.sinkhorn_iterations", d.sinkhornIterations);
  expect("expert_count", g.experts);
  expect("expert_used_count", g.expertsPerToken);
  expect("expert_feed_forward_length", g.expertIntermediateSize);
  expect("expert_shared_count", g.sharedExpertSlices);
  expect("expert_gating_func", kSqrtSoftplusGating);
  expect("expert_weights_norm", 1);
  expectFloat("rope.freq_base", g.rotaryTheta);
  expectFloat("attention.layer_norm_rms_epsilon", d.normEpsilon);
  expectFloat("hyper_connection.epsilon", d.hcEpsilon);
  expectFloat("expert_weights_scale", d.routeScale);
  // Every layer attends its window alone, and clamps every SwiGLU.
  const auto every = [&](const char *key, double value) {
    const auto values = file.numericArray(arch + "." + key);
    bool same = values && values->size() == g.layers;
    for (uint32_t layer = 0; same && layer < g.layers; ++layer) same = (*values)[layer] == value;
    if (!same) mismatch(key);
  };
  every("attention.compress_ratios", 0.0);
  every("swiglu_clamp_exp", d.swigluLimit);
  every("swiglu_clamp_shexp", d.swigluLimit);
  if (!mismatched.empty()) throw GgufError("DSpark GGUF metadata does not match its target: " + mismatched);

  Problems problems;
  std::vector<Image> images;
  for (uint32_t index = 0; index < g.layers; ++index) {
    Builder layer(file, g, problems, "dspark-layer-" + std::to_string(index) + ".bin", index, 1);
    deepSeek41Layer(layer, g, index);
    images.push_back(layer.finish());
  }
  Builder head(file, g, problems, "dspark-head.bin", g.layers, 2);
  head.floatNorm("enc.output_norm.weight", g.hiddenSize);
  head.projection({"fc.weight"}, g.hiddenSize, uint64_t{mainLayers} * g.hiddenSize);
  head.floatNorm("output_norm.weight", g.hiddenSize);
  head.floatTensor("markov_w2.weight", g.vocabularySize, markovRank);
  head.floatNorm("conf_proj.weight", uint64_t{g.hiddenSize} + markovRank);
  images.push_back(head.finish());
  Builder markov(file, g, problems, "dspark-markov.bin", g.vocabularySize, markovRank);
  if (const GgufTensor *rows = file.find("markov_w1.weight"); rows && rows->rows() != g.vocabularySize)
    throw GgufError("unexpected shape for markov_w1.weight");
  markov.storedTable("markov_w1.weight", markovRank);
  images.push_back(markov.finish());
  problems.addUnread(file, g.layers, 0);
  if (!problems.empty()) throw GgufError("DSpark GGUF tensors this build cannot load: " + problems.text());
  return images;
}

std::vector<Image> planTargetImages(const GgufFile &file, const QwenTargetDimensions &geometry, uint32_t layerImages,
                                    PlanOptions options, const std::function<std::vector<Section>(uint32_t)> &layer,
                                    const std::vector<Section> &head) {
  // None of the families that name their own sections rotates their inputs.
  if (file.rotation()) throw GgufError("rotated weights are supported for Qwen's dense targets only");
  const auto add = [&](Builder &b, const std::vector<Section> &sections) {
    for (const Section &section : sections) addSection(b, geometry, section);
  };
  return targetImages(
      file, geometry, layerImages, options, [&](Builder &b, uint32_t index) { add(b, layer(index)); },
      [&](Builder &b) { add(b, head); });
}

StreamedRows tableRows(const GgufFile &file, const std::string &name, uint64_t columns) {
  const GgufTensor &tensor = file.require(name);
  if (file.rotation()) throw GgufError("the tables of a rotated GGUF do not stream: " + name);
  // The writer rebuilds NVFP4 rows, so those of the file cannot stream.
  if (!quantizedType(tensor.type) || tensor.type == ggml::kNVFP4)
    throw GgufError("a table of type " + ggmlTypeName(tensor.type) + " does not stream: " + name);
  if (tensor.columns() != columns || !tensor.rows()) throw GgufError("unexpected shape for " + name);
  const uint32_t format = imageFormat(tensor.type);
  const uint64_t rowBytes = storedRowBytes(tensor);
  if (!rowBytes || rowBytes > UINT32_MAX || tensor.rows() * rowBytes != tensor.bytes)
    throw GgufError("unexpected size for " + name);
  const WeightSource &source = file.source(tensor.file);
  StreamedRows rows;
  rows.tensor = name;
  rows.file = tensor.file;
  rows.offset = source.dataOffset() + tensor.offset;
  rows.rows = tensor.rows();
  rows.rowBytes = static_cast<uint32_t>(rowBytes);
  rows.format = format;
  rows.columns = columns;
  return rows;
}

} // namespace splash::model::gguf

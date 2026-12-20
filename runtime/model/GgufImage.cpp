#include "model/GgufImage.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/QuantFormat.h"
#include "model/GgufImageLayout.hpp"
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
// The repack and the reference find meta unit u in native block u.
static_assert([] {
  for (const QuantFormat &format : kQuantFormats)
    if (format.meta_groups * 32 != format.block_elements) return false;
  return true;
}(), "a meta unit is one native block");

// The format whose native rows hold a GGUF tensor of `type`: the table's, or
// NVFP4's for llama.cpp's NVFP4, whose block_nvfp4 rows the writer builds
// NVFP4's native rows from (TensorRows::ggufNvfp4RowBytes).
uint32_t imageFormat(uint32_t type) { return type == ggml::kNVFP4 ? GGUF_FMT_NVFP4 : gguf_format_of(type); }
// The format whose native rows hold `tensor` as stored: its type's
// (imageFormat), but the form of 64-element blocks for an NVFP4, BF16 or F16
// tensor whose rows are not whole 256-element ones (llama.cpp's NVFP4 blocks
// are 64 elements). A projection's 16-bit planes take theirs by the planes'
// width (float16Planes).
uint32_t imageFormat(const GgufTensor &tensor) {
  const uint32_t format = imageFormat(tensor.type);
  if (format == GGUF_FMT_BF16 || format == GGUF_FMT_F16) return quant_float16_form(format, tensor.columns());
  return format == GGUF_FMT_NVFP4 && tensor.columns() % kQuantFormats[format].block_elements ? GGUF_FMT_NVFP464
                                                                                             : format;
}

// A type of a format, BF16 and F16 among them: repacked into the planes
// projections multiply, or rows as stored (storedRowBytes), which the
// embedding kernels gather.
bool quantizedType(uint32_t type) { return imageFormat(type) != GGUF_FMT_COUNT; }
bool floatType(uint32_t type) { return type == ggml::kF32; }
// The 16-bit float types: a norm of one widens to F32 (floatNorm), and an
// alpha/beta pair of them is a float tensor (alphaBeta).
bool float16Type(uint32_t type) { return type == ggml::kBF16 || type == ggml::kF16; }
// alpha/beta run as one segment: of their format when both are of one
// quantized type but BF16 and F16 (one repacked tensor), else one float
// tensor, of a BF16 pair's rows as stored or of F32.
bool alphaBetaType(uint32_t type) { return quantizedType(type) || type == ggml::kF32; }
// A vector the kernels read as F32 (floatNorm): F32, or a 16-bit float type
// that widens to it.
bool normType(uint32_t type) { return floatType(type) || float16Type(type); }
// A tensor the float projection runs in fp32 (floatTensor): F32, or BF16 as
// stored.
bool floatProjectionType(uint32_t type) { return floatType(type) || type == ggml::kBF16; }

// The bytes of a row of a tensor as the image copies it: F32's values, or
// its format's rows as stored (quant_stored_row_bytes), NVFP4's native rows
// for llama.cpp's NVFP4 (Builder::tensorRows); 0 for a width that holds none.
uint64_t storedRowBytes(const GgufTensor &tensor) {
  return floatType(tensor.type)    ? tensor.columns() * sizeof(float)
         : float16Type(tensor.type) ? tensor.columns() * 2
                                    : quant_stored_row_bytes(imageFormat(tensor), tensor.columns());
}

// A MoE router, which the float projection runs in fp32 as stored (router):
// a float projection's type, or a quantized one but F16, whose native rows it
// decodes.
bool routerType(uint32_t type) { return floatProjectionType(type) || (quantizedType(type) && type != ggml::kF16); }
// A projection of fewer rows than a plane tile (smallProjection): a float
// projection's type, or a quantized one.
bool smallProjectionType(uint32_t type) { return floatProjectionType(type) || quantizedType(type); }
// A tensor the float projection runs (floatTensor) or of F32 rows
// (floatRows): a float projection's type, or any of a format, which decodes
// to F32.
bool floatTensorType(uint32_t type) { return floatProjectionType(type) || quantizedType(type); }

// Throws unless a [rows, columns] tensor in format is whole plane tiles,
// naming it, its shape and the unit its format's rows take.
void requireTiles(uint32_t format, uint64_t rows, uint64_t columns, const std::string &name) {
  if (rows % QUANT_TILE_ROWS || columns % ggufColumnUnit(kQuantFormats[format]))
    throw GgufError("tensor is not tile aligned: " + name + " (" + std::to_string(rows) + " rows of " +
                    std::to_string(columns) + " inputs in " + kQuantFormats[format].name + ", whose rows take whole " +
                    std::to_string(ggufColumnUnit(kQuantFormats[format])) + "-input units)");
}

// A repack of a [rows, columns] tensor in format, of no image section yet;
// throws unless the shape is whole plane tiles (requireTiles).
Repack tiledRepack(uint32_t format, uint64_t rows, uint64_t columns, const std::string &name) {
  requireTiles(format, rows, columns, name);
  Repack result;
  result.format = format;
  result.rows = rows;
  result.columns = columns;
  return result;
}

// The tensors a plan cannot load, each named past its layer's blk.N. with
// its fault (its type, missing, or unused) and counted in the layers it has
// it in, in the order first found: one refusal names every fault once, as
// "attn_q.weight (Q8_1) in 40 layers", however many layers. It also records
// every tensor the plan reads, so that a tensor no block reads is refused
// rather than silently dropped (a router or attention bias would change what
// the model computes).
class Problems final {
public:
  // Records `tensor` as one a block reads, whether or not its type loads, so
  // a tensor carries one fault.
  void read(const GgufTensor &tensor) { read_.insert(tensor.name); }
  // Adds every tensor of `file` the plan did not read, but those of the
  // `extraBlocks` multi-token prediction blocks after the target's `layers`
  // (nextn_predict_layers), which the target does not run.
  void addUnread(const GgufFile &file, uint32_t layers, uint64_t extraBlocks) {
    for (const GgufTensor &tensor : file.tensors())
      if (!read_.contains(tensor.name) && !inBlocks(tensor.name, layers, layers + extraBlocks))
        add(tensor.name, "unused");
  }
  // A tensor's fault counts once, however many times the plan reads it (the
  // projections a fused tensor holds each read it).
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
  // Whether a projection, routed experts or head it holds is F32, as a
  // whole-F32 GGUF's are, which its refusal tells apart (refusal).
  bool float32Planes = false;
  // The refusal of a plan of these faults.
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
  // The faults, each a tensor and what is wrong with it, and the layers each
  // is in (0 for a tensor of no layer).
  using Layers = std::map<std::pair<std::string, std::string>, uint32_t>;
  // Whether `name` is a tensor of a block blk.N. with first <= N < end.
  static bool inBlocks(std::string_view name, uint64_t first, uint64_t end) {
    if (!name.starts_with("blk.")) return false;
    uint64_t block = 0;
    const char *last = name.data() + name.size();
    const auto [at, error] = std::from_chars(name.data() + 4, last, block);
    return error == std::errc{} && at != last && *at == '.' && block >= first && block < end;
  }
  // An add finds its fault here by key: a split GGUF's parts may list any
  // number of tensors no block reads, and comparing each with every fault
  // found before it would cost the square of their number.
  Layers layers_;
  // The faults in the order first found.
  std::vector<Layers::const_iterator> faults_;
  std::set<std::string, std::less<>> read_, added_;
};

// Plans one image. A missing tensor or one of a type this build cannot load
// is added to `problems` and left out of the image, so the planner can name
// every such tensor at once; a tensor of the wrong shape throws.
class Builder {
public:
  Builder(const GgufFile &file, const QwenTargetDimensions &geometry, Problems &problems, std::string name,
          uint32_t layer, uint32_t type, PlanOptions options = {})
      : file_(file), geometry_(geometry), problems_(problems), options_(std::move(options)),
        image_(std::move(name), layer, type, options_.streamExperts) {}

  // A vector the kernels read as F32 unrounded, as the reference GGUF
  // implementation does: a norm (ops::NormWeights) or Qwen3.8-Flash-Next's PLE
  // convolution. As stored, or the F32 values a BF16 or F16 one widens to
  // exactly; with a `factor` other than 1, the F32 products of its values by
  // it (Conversion::ScaledNorm). Its elements are one row as stored, or in
  // another `order` a row each, read in it: the weights of a norm over rows
  // the image holds in that order (Section::order).
  void floatNorm(const std::string &name, uint64_t elements, double factor = 1.0, RowOrder order = {}) {
    const GgufTensor *tensor = find(name, normType);
    if (!tensor) return;
    if (tensor->elements() != elements) throw GgufError("unexpected shape for " + name);
    const uint64_t count = order.asStored() ? 1 : elements;
    const TensorRows rows = tensorRows(*tensor, count, tensor->bytes / count, order);
    if (factor != 1.0) return image_.copy(rows, Conversion::ScaledNorm, factor);
    image_.copy(rows, floatType(tensor->type) ? Conversion::None : Conversion::WidenToFloat32);
  }

  // `elements` F32 values of 1, which no tensor holds: the weights a norm
  // kernel takes for an RMS norm without weights.
  void ones(uint64_t elements) { image_.values(std::vector<float>(elements, 1.0F)); }

  // The rows a projection's image takes of a GGUF tensor: the tensor `name`
  // whole, or, where tensorRows is set, rows [first, first + its rows) of a
  // tensor of tensorRows rows that holds several projections back to back
  // (llama.cpp's fused attn_qkv_gate and ssm_beta_alpha; sources), which
  // load as the projection's own tensor would.
  struct Source {
    Source(std::string tensor, uint64_t firstRow = 0, uint64_t allRows = 0)
        : name(std::move(tensor)), first(firstRow), tensorRows(allRows) {}
    Source(const char *tensor) : Source(std::string(tensor)) {}
    std::string name;
    uint64_t first = 0;
    uint64_t tensorRows = 0;
  };

  // The sources of two projections a GGUF stores as the tensors `first` and
  // `second`, of firstRows and secondRows rows: those tensors, or, in a GGUF
  // that holds neither but `fused`, its first firstRows rows and the
  // secondRows after them. A fused tensor beside either is left unread, so
  // the plan refuses it as unused.
  std::pair<Source, Source> sources(const std::string &fused, const std::string &first, uint64_t firstRows,
                                    const std::string &second, uint64_t secondRows) const {
    if (file_.find(first) || file_.find(second) || !file_.find(fused)) return {Source(first), Source(second)};
    const uint64_t rows = firstRows + secondRows;
    return {Source(fused, 0, rows), Source(fused, firstRows, rows)};
  }

  // Quantized rows [N, windows * K] of `source` repacked into planes
  // (planeRows), rows in `order`, as `windows` column windows of K inputs,
  // window w's N rows after window w - 1's (TensorRows::windows).
  void quantized(const Source &source, uint64_t rows, uint64_t columns, RowOrder order = {},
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

  // Quantized rows [rows, columns] gathered from rows of other tensors
  // (`parts`, each rows [first, first + count) of a tensor of `columns`
  // inputs, in its order), one part after another, repacked into planes
  // (ImageBuilder::gatheredPlanes).
  void gatheredRows(const std::vector<Section::Rows> &parts, uint64_t rows, uint64_t columns) {
    std::vector<TensorRows> sources;
    uint64_t gathered = 0;
    for (const Section::Rows &part : parts) {
      const GgufTensor *tensor = find(part.tensor, quantizedType);
      if (!tensor) continue;
      if (!part.count || part.count > tensor->rows() || part.first > tensor->rows() - part.count ||
          tensor->columns() != columns)
        throw GgufError("unexpected shape for " + part.tensor);
      TensorRows slice = planeRows(*tensor, tensor->rows(), columns, part.order);
      slice.first = part.first;
      slice.rows = part.count;
      gathered += part.count;
      sources.push_back(std::move(slice));
    }
    if (sources.size() < parts.size()) return;
    if (gathered != rows) throw GgufError("unexpected shape for " + parts.front().tensor);
    image_.gatheredPlanes(std::move(sources), columns);
  }

  // The format of a routed experts' tensor [N, K] and its rows (planeRows),
  // throwing unless they are whole plane tiles: of BF16 or F16 values that are
  // exactly MXFP8's (a release's MXFP8 experts that Unsloth's UD-Q8_K_XL widens
  // to BF16), MXFP8.
  std::pair<uint32_t, TensorRows> expertRows(const GgufTensor &tensor, uint64_t rows, uint64_t columns) {
    TensorRows source = planeRows(tensor, rows, columns, {}, true);
    const uint32_t format = gguf_format_of(source.type);
    requireTiles(format, rows, columns, tensor.name);
    return {format, std::move(source)};
  }

  // One routed experts' tensor [experts * N, K] (routedExperts).
  void expertTensor(const std::string &name, uint64_t rows, uint64_t columns) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->rows() != rows || tensor->columns() != columns) throw GgufError("unexpected shape for " + name);
    auto [format, source] = expertRows(*tensor, rows, columns);
    Repack repack = image_.expertPlanes(format, rows, columns, name);
    repack.sources.push_back(std::move(source));
    image_.expertRepack(std::move(repack));
  }

  // A layer's routed experts (ImageBuilder::expertPlanes): gate and up, of
  // `experts` * width rows each, from ffn_gate_exps and ffn_up_exps or
  // the fused ffn_gate_up_exps some GGUFs store instead, each
  // expert's gate rows then its up rows, which the two take expert by expert;
  // then down, of `experts` * hidden rows, from ffn_down_exps; then their
  // scales (ImageBuilder::expertScales), each experts tensor's .scale (the
  // fused tensor's for both gate and up).
  void routedExperts(const std::string &prefix, uint64_t experts, uint64_t width, uint64_t hidden) {
    const std::string fusedName = prefix + "ffn_gate_up_exps.weight", gateName = prefix + "ffn_gate_exps.weight",
                      upName = prefix + "ffn_up_exps.weight", downName = prefix + "ffn_down_exps.weight";
    const bool unfused = !file_.find(fusedName);
    if (unfused) {
      expertTensor(gateName, experts * width, hidden);
      expertTensor(upName, experts * width, hidden);
    } else if (const GgufTensor *fused = find(fusedName, quantizedType)) {
      if (fused->rows() != 2 * experts * width || fused->columns() != hidden)
        throw GgufError("unexpected shape for " + fusedName);
      const auto [format, rows] = expertRows(*fused, 2 * experts * width, hidden);
      // Expert e's gate rows are rows 2e width.. of the fused tensor, its up rows the next width.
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

  // The rows of the F32 .scale of `experts` values beside the experts tensor
  // `weight`, read, or 1s without one: llama.cpp multiplies each expert's
  // products by its value, whatever the tensor's type.
  ImageBuilder::ExpertScales expertScale(const std::string &weight, uint64_t experts) {
    const GgufTensor *scale = file_.find(weight.substr(0, weight.size() - 7) + ".scale"); // past ".weight"
    if (!scale) return std::vector<float>(experts, 1.0F);
    problems_.read(*scale);
    if (scale->type != ggml::kF32 || scale->elements() != experts)
      throw GgufError(scale->name + " must hold one F32 value per expert for " + weight);
    return tensorRows(*scale, 1, scale->bytes);
  }

  // A layer's shared expert of `slices` slices of `width`, which the grouped
  // expert passes run as experts of their own (ops::MoeShape::sharedSlices,
  // ops::BlockExpertProjection): gate and up of slices * width rows, slice s
  // rows s * width on, and down's column windows of width inputs, window s's
  // rows from image row s * hidden on.
  void sharedExpert(const std::string &prefix, uint32_t slices, uint64_t width, uint64_t hidden) {
    quantized(prefix + "ffn_gate_shexp.weight", slices * width, hidden);
    quantized(prefix + "ffn_up_shexp.weight", slices * width, hidden);
    quantized(prefix + "ffn_down_shexp.weight", hidden, width, {}, slices);
  }

  // beta (value heads rows) | alpha (value heads rows), rows in grouped head
  // order: one tensor of their format padded with zero rows to whole plane
  // tiles when both are of one quantized type, else one float tensor of the
  // values each holds, all exactly: a pair of BF16 or of F32 holding BF16's
  // values (floatKernelType) as BF16 (the float projection reads BF16 weights
  // as it reads their F32 values), any other pair as F32, F32 as stored and
  // any other type decoded. A pair of BF16 or
  // F16 is a float tensor too: a float segment reads the input unrotated
  // (requireRotation), as Prism's BF16 alpha/beta need, and leaves the GDN
  // input projection on Apple9's register tile, which takes no F16. The two
  // halves of one fused tensor (sources) are a pair of its type.
  void alphaBeta(const Source &betaSource, const Source &alphaSource) {
    const GgufTensor *beta = find(betaSource.name, alphaBetaType), *alpha = find(alphaSource.name, alphaBetaType);
    if (!beta || !alpha) return;
    const uint32_t heads = geometry_.gdnValueHeads, hidden = geometry_.hiddenSize;
    const std::array<std::pair<const GgufTensor *, const Source *>, 2> pair{{{beta, &betaSource}, {alpha, &alphaSource}}};
    for (const auto &[t, source] : pair)
      if (!holds(*t, *source, heads) || t->columns() != hidden)
        throw GgufError("alpha/beta must be [" + std::to_string(heads) + ", hidden] rows: " + t->name);
    // A source's heads rows of rowBytes each in grouped head order.
    const auto rowsOf = [&](const GgufTensor &t, const Source &source, uint64_t rowBytes) {
      return sliced(tensorRows(t, t.rows(), rowBytes, grouped(0, 1)), source, heads);
    };
    if (beta->type != alpha->type || !quantizedType(beta->type) || float16Type(beta->type)) {
      const bool bfloat16 = floatRowsType(*beta) == ggml::kBF16 && floatRowsType(*alpha) == ggml::kBF16;
      const uint64_t rowBytes = uint64_t{hidden} * (bfloat16 ? sizeof(uint16_t) : sizeof(float));
      image_.descriptor(bfloat16 ? ggml::kBF16 : ggml::kF32, 2ull * heads, hidden, {}, {2 * heads * rowBytes, 0, 0},
                        betaSource.name);
      uint64_t destination = image_.section(2 * heads * rowBytes);
      for (const auto &[t, source] : pair) {
        if (quantizedType(t->type) && !bfloat16) {
          image_.copyAt(destination, rowsOf(*t, *source, storedRowBytes(*t)), Conversion::DequantizeToFloat32);
        } else {
          image_.copyAt(destination, rowsOf(*t, *source, t->bytes / t->rows()),
                        bfloat16 && floatType(t->type) ? Conversion::NarrowToBfloat16 : Conversion::None);
        }
        destination += heads * rowBytes;
      }
      return;
    }
    const uint32_t format = imageFormat(*beta);
    const uint64_t rowBytes = ggufRowBytes(kQuantFormats[format], hidden);
    Repack repack = image_.planes(format, tiledRows(2ull * heads), hidden, alphaSource.name);
    for (const auto &[t, source] : pair) repack.sources.push_back(rowsOf(*t, *source, rowBytes));
    image_.repack(std::move(repack));
  }

  // The convolution taps of every channel, q and k channels as stored, then
  // value channels in grouped head order, as the exact bf16 values the GDN
  // kernels read.
  void convolution(const std::string &name, uint64_t keyRows) {
    const uint32_t channels = geometry_.convolutionDimension;
    if (const GgufTensor *tensor = floatVector(name, uint64_t{channels} * kGdnConvolutionTaps))
      image_.copy(tensorRows(*tensor, channels, tensor->bytes / channels, grouped(keyRows, geometry_.gdnHeadDimension)),
                  Conversion::NarrowToBfloat16);
  }

  // A per value head F32 vector in grouped head order: as stored, or as the
  // exact bf16 values the kernels read.
  void headVector(const std::string &name, Conversion conversion) {
    const uint32_t heads = geometry_.gdnValueHeads;
    if (const GgufTensor *tensor = floatVector(name, heads))
      image_.copy(tensorRows(*tensor, heads, tensor->bytes / heads, grouped(0, 1)), conversion);
  }

  // An F32 vector the kernels read as stored (Flint's attention sinks).
  void floatValues(const std::string &name, uint64_t elements) {
    if (const GgufTensor *tensor = floatVector(name, elements)) image_.copy(tensorRows(*tensor, 1, tensor->bytes));
  }

  // `elements` F32 values gathered from rows of F32 tensors (Section::gathered).
  void gatheredValues(const std::vector<Section::Rows> &parts, uint64_t elements) {
    std::vector<TensorRows> sources;
    uint64_t values = 0;
    for (const Section::Rows &part : parts) {
      const GgufTensor *tensor = find(part.tensor, floatType);
      if (!tensor) continue;
      if (!part.count || part.count > tensor->rows() || part.first > tensor->rows() - part.count)
        throw GgufError("unexpected shape for " + part.tensor);
      TensorRows rows = tensorRows(*tensor, tensor->rows(), tensor->columns() * sizeof(float));
      rows.first = part.first;
      rows.rows = part.count;
      values += part.count * tensor->columns();
      sources.push_back(std::move(rows));
    }
    if (sources.size() < parts.size()) return;
    if (values != elements) throw GgufError("unexpected shape for " + parts.front().tensor);
    image_.gather(sources);
  }

  // Token rows as stored, gathered by the embedding kernel.
  void embeddingRows(const std::string &name) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->rows() != geometry_.vocabularySize || tensor->columns() != geometry_.hiddenSize)
      throw GgufError("unexpected shape for " + name);
    copiedRows(*tensor, storedRowBytes(*tensor));
  }

  // A tensor [rows, columns] the float projection runs in fp32 (the QSA
  // indexer's projections, Inkling 2's message gates and sink projections):
  // F32 or BF16 rows as a float kernel runs them (floatKernelRows), or
  // another type's (a GGUF that quantizes them, as AtomicChat's Q8_0 gates) as
  // the F32 values the GPU decodes them to, as the format's gather does.
  // widened, a BF16 one's widen to F32 exactly, and an F32 one stays F32.
  void floatTensor(const std::string &name, uint64_t rows, uint64_t columns, bool widened = false) {
    const GgufTensor *tensor = find(name, floatTensorType);
    if (!tensor) return;
    if (tensor->rows() != rows || tensor->columns() != columns)
      throw GgufError("expected a [" + std::to_string(rows) + ", " + std::to_string(columns) + "] tensor: " + name);
    const bool widen = widened && tensor->type == ggml::kBF16;
    if (floatProjectionType(tensor->type) && !widen) return floatKernelRows(*tensor, !widened);
    image_.descriptor(ggml::kF32, rows, columns, {}, {rows * columns * sizeof(float), 0, 0}, name);
    image_.copy(tensorRows(*tensor, rows, storedRowBytes(*tensor)),
                widen ? Conversion::WidenToFloat32 : Conversion::DequantizeToFloat32);
  }

  // A projection [rows, columns] of fewer rows than a plane tile holds: F32
  // or BF16 rows as a float kernel runs them (floatKernelRows), which the
  // float projection runs in fp32 at any rows that are whole 8-column tiles
  // of its kernels, or a quantized tensor repacked into whole plane tiles,
  // its rows past `rows` zero.
  void smallProjection(const std::string &name, uint64_t rows, uint64_t columns) {
    const GgufTensor *tensor = find(name, smallProjectionType);
    if (!tensor) return;
    if (tensor->rows() != rows || tensor->columns() != columns) throw GgufError("unexpected shape for " + name);
    if (floatProjectionType(tensor->type)) return floatKernelRows(*tensor);
    const uint32_t format = imageFormat(*tensor);
    Repack repack = image_.planes(format, tiledRows(rows), columns, name);
    repack.sources.push_back(tensorRows(*tensor, rows, ggufRowBytes(kQuantFormats[format], columns)));
    image_.repack(std::move(repack));
  }

  // The MoE router [rows, columns], which the float projection runs in fp32
  // (ops::QuantizedSegment::rows): F32 or BF16, as quantized GGUFs keep it, as
  // a float kernel runs them (floatKernelRows), or a quantized type's native
  // rows as stored, as an MLX checkpoint's quantized router loads
  // (model/SafetensorsImage.hpp).
  void router(const std::string &name, uint64_t rows, uint64_t columns) {
    const GgufTensor *tensor = find(name, routerType);
    if (!tensor) return;
    if (tensor->rows() != rows || tensor->columns() != columns)
      throw GgufError("expected a [" + std::to_string(rows) + ", " + std::to_string(columns) + "] router: " + name);
    if (floatProjectionType(tensor->type)) return floatKernelRows(*tensor);
    copiedRows(*tensor, storedRowBytes(*tensor));
  }

  // A tensor [rows, columns] as F32 rows (the hyper-connections' injection
  // weights and the MoE shared-expert scalar gate, which the select kernel
  // reads): F32 as stored, BF16 widened, and another type of a format as
  // the F32 values the GPU decodes from its rows as stored, as floatTensor's.
  // A part of a fused tensor (sources) is whole rows as stored, so whole
  // blocks of any format. withDescriptor makes it a float tensor a
  // projection or the MoE block reads, else it is its rows alone.
  void floatRows(const Source &source, uint64_t rows, uint64_t columns, bool withDescriptor) {
    const GgufTensor *tensor = find(source.name, floatTensorType);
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

  // A table's rows [rows, columns] in a GGUF format, after their descriptor
  // (a family's table, which no projection reads), as stored but for GGUF's
  // NVFP4 (tableRows). An F16 table's values reach the model rounded to
  // bf16, as the gather writes them.
  void storedTable(const std::string &name, uint64_t columns) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->columns() != columns) throw GgufError("unexpected shape for " + name);
    copiedRows(*tensor, storedRowBytes(*tensor));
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

  // The tensor `name` when it is present and of an accepted type.
  const GgufTensor *find(const std::string &name, bool (*accepted)(uint32_t type)) {
    const GgufTensor *tensor = file_.find(name);
    if (tensor) problems_.read(*tensor);
    if (tensor && accepted(tensor->type)) return tensor;
    if (tensor && accepted == quantizedType && floatType(tensor->type)) problems_.float32Planes = true;
    reject(name, tensor);
    return nullptr;
  }

  // Whether `tensor` holds the `rows` rows `source` takes of it: all its rows,
  // or rows within the tensorRows it holds.
  static bool holds(const GgufTensor &tensor, const Source &source, uint64_t rows) {
    if (!source.tensorRows) return tensor.rows() == rows;
    return tensor.rows() == source.tensorRows && source.first <= tensor.rows() && rows <= tensor.rows() - source.first;
  }

  // The `rows` rows of `all`, a tensor's rows, that `source` takes.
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

  // Rows [0, count) of `tensor` as the image holds them, rowBytes each: as
  // stored, or, of llama.cpp's NVFP4, NVFP4's native rows, which the writer
  // builds from its block_nvfp4 rows and the g of a projection's .scale
  // tensor. llama.cpp multiplies a projection's products by its .scale, of
  // one value, and an expert's by its value of an experts tensor's (_exps),
  // one per expert: the experts' are their block's whatever their type
  // (expertScale), and of a projection's only NVFP4's native rows hold one,
  // so a .scale beside any other projection is refused as unused. An NVFP4
  // weight may also carry an .input_scale of as many values, the activation
  // scale of NVIDIA's W4A4: a weights-only decode (ours, as llama.cpp's)
  // never reads it, so it is held to that count and recorded as read,
  // unused; beside any other tensor, or alone, it is refused as unused too.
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
    rows.ggufNvfp4RowBytes = sourceRowBytes;
    const std::string stem = tensor.name.ends_with(".weight") ? tensor.name.substr(0, tensor.name.size() - 7) : "";
    const bool experts = stem.ends_with("_exps");
    const uint64_t values = experts ? geometry_.experts : 1;
    // The weight's F32 tensor stem + suffix of `values` values, read, or
    // nullptr without one.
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

  // The rows [0, count) of `tensor` the planes of a projection take, planes
  // of `columns` inputs (a column window's), rows in `order`: a format's
  // native rows as stored (tensorRows), or those float16Planes takes of BF16
  // or F16 values, of routed experts with `experts`.
  TensorRows planeRows(const GgufTensor &tensor, uint64_t count, uint64_t columns, RowOrder order = {},
                       bool experts = false) const {
    if (!float16Type(tensor.type))
      return tensorRows(tensor, count, ggufRowBytes(kQuantFormats[imageFormat(tensor)], tensor.columns()), order);
    return float16Planes(tensorRows(tensor, count, tensor.bytes / count, order), columns, experts, options_);
  }

  // A tensor's rows as the image holds them (tensorRows), rowBytes each,
  // after their descriptor.
  void copiedRows(const GgufTensor &tensor, uint64_t rowBytes) {
    const TensorRows rows = tensorRows(tensor, tensor.rows(), rowBytes);
    image_.descriptor(rows.type, tensor.rows(), tensor.columns(), {}, {rows.rows * rows.rowBytes, 0, 0}, tensor.name);
    image_.copy(rows);
  }

  // The type a float kernel reads `tensor`'s rows in (floatKernelType): BF16
  // for an F32 tensor of BF16's values alone, else its own.
  uint32_t floatRowsType(const GgufTensor &tensor) const {
    return floatKernelType(tensor.type, options_, file_.source(tensor.file), tensor.offset, tensor.elements());
  }

  // The rows of an F32 or BF16 tensor a float kernel runs (a float projection
  // or a message gate, which widen BF16 rows to the fp32 values F32 rows
  // hold), in the type it reads them in (floatRowsType): BF16 as stored, and
  // F32 as BF16 rows where every value is a BF16 value (lossless, half the
  // bytes, the same outputs where the tile is unchanged: selectFloatPlan takes
  // the accelerator's tile from fewer half tiles a core for BF16 rows, so some
  // prefill chunks change tile), else as stored. `narrows` false keeps F32 as
  // stored (a call of message gates that mixes formats).
  void floatKernelRows(const GgufTensor &tensor, bool narrows = true) {
    if (!narrows || floatRowsType(tensor) == tensor.type) return copiedRows(tensor, storedRowBytes(tensor));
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

// A layer's GDN or attention mixer, which every family's layers hold. The
// queries' projection holds every query head's queries and, gated
// (attentionGate), its gate.
void mixerImage(Builder &b, const QwenTargetDimensions &g, const std::string &p, bool full) {
  if (full) {
    b.quantized(p + "attn_q.weight", (g.attentionGate ? 2ull : 1ull) * g.attentionWidth, g.hiddenSize);
    const uint64_t kvRows = uint64_t{g.attentionKvHeads} * g.attentionHeadDimension;
    b.quantized(p + "attn_k.weight", kvRows, g.hiddenSize);
    b.quantized(p + "attn_v.weight", kvRows, g.hiddenSize);
    b.floatNorm(p + "attn_q_norm.weight", g.attentionHeadDimension);
    b.floatNorm(p + "attn_k_norm.weight", g.attentionHeadDimension);
    b.quantized(p + "attn_output.weight", g.hiddenSize, g.attentionWidth);
  } else {
    const uint32_t valueRows = g.gdnValueHeads * g.gdnHeadDimension;
    const uint32_t keyRows = g.convolutionDimension - valueRows; // q and k
    // Each pair as two tensors, or as llama.cpp's fused one (ATTN_QKV_GATE,
    // SSM_BETA_ALPHA_CAT: the first's rows, then the second's).
    const auto [qkv, gate] =
        b.sources(p + "attn_qkv_gate.weight", p + "attn_qkv.weight", g.convolutionDimension, p + "attn_gate.weight",
                  valueRows);
    b.quantized(qkv, g.convolutionDimension, g.hiddenSize, b.grouped(keyRows, g.gdnHeadDimension));
    b.quantized(gate, valueRows, g.hiddenSize, b.grouped(0, g.gdnHeadDimension));
    const auto [beta, alpha] = b.sources(p + "ssm_beta_alpha.weight", p + "ssm_beta.weight", g.gdnValueHeads,
                                         p + "ssm_alpha.weight", g.gdnValueHeads);
    b.alphaBeta(beta, alpha);
    b.convolution(p + "ssm_conv1d.weight", keyRows);
    b.headVector(p + "ssm_a", Conversion::None);
    b.headVector(p + "ssm_dt.bias", Conversion::NarrowToBfloat16);
    b.floatNorm(p + "ssm_norm.weight", g.gdnHeadDimension);
    b.quantized(p + "ssm_out.weight", g.hiddenSize, valueRows);
  }
}

// Layer `index`'s dense FFN or sparse MoE, which every family's layers hold:
// a MoE layer's router, routed experts and shared expert of its slices
// (QwenTargetDimensions::sharedExpertSlices) and, where its blocks have one,
// the shared expert's scalar gate; a dense layer's SwiGLU.
void ffnImage(Builder &b, const QwenTargetDimensions &g, const std::string &p, uint32_t index) {
  if (g.isMoeLayer(index)) {
    const uint64_t routed = g.experts, width = g.expertIntermediateSize;
    b.router(p + "ffn_gate_inp.weight", routed, g.hiddenSize);
    b.routedExperts(p, routed, width, g.hiddenSize);
    b.sharedExpert(p, g.sharedExpertSlices, width, g.hiddenSize);
    if (g.sharedExpertGate) b.floatRows(p + "ffn_gate_inp_shexp.weight", 1, g.hiddenSize, true);
  } else {
    b.quantized(p + "ffn_gate.weight", g.intermediateSize, g.hiddenSize);
    b.quantized(p + "ffn_up.weight", g.intermediateSize, g.hiddenSize);
    b.quantized(p + "ffn_down.weight", g.hiddenSize, g.intermediateSize);
  }
}

// One hyper-connection mix (model/Qwen4Exp.hpp Qwen4HyperWeights): its norm,
// down and up projections, of any format (some GGUFs keep them BF16, which
// load as every 16-bit projection does, float16Planes), and, when it injects,
// its injection weights.
void hyperImage(Builder &b, const QwenTargetDimensions &g, const std::string &stem, bool inject) {
  const uint64_t streams = g.streamWidth();
  // The down projection and injection weights as two tensors, or as
  // llama.cpp's fused one (HC_ATTN_DOWN_INJECT, HC_FFN_DOWN_INJECT: down's
  // rows, then the injection's).
  const auto [down, injection] = b.sources(stem + "_down_inject.weight", stem + "_down.weight", g.hyperRank,
                                           stem + "_inject.weight", g.hyperConnections);
  b.floatNorm(stem + "_norm.weight", streams);
  b.quantized(down, g.hyperRank, streams);
  b.quantized(stem + "_up.weight", streams, g.hyperRank);
  if (inject) b.floatRows(injection, g.hyperConnections, streams, false);
}

// What a family's GGUFs hold beside the mixers and FFNs every family's layers
// hold, which requireMetadata and planImages take once from a GGUF's
// architecture (withFamily): the metadata keys and arrays they add, each
// layer's sections around its mixer and FFN, the head's before the logits,
// and the images of the tables they add after the embedding's.
//
// The Qwen3.5 hybrid's GGUFs (qwen35, qwen35moe): a norm before each layer's
// mixer and FFN and before the logits.
struct HybridGguf final {
  static constexpr std::array<std::string_view, 2> architectures{"qwen35", "qwen35moe"};
  template <class Expect, class ExpectFloat, class ExpectArray>
  static void metadata(const Expect &, const ExpectFloat &, const ExpectArray &, const QwenTargetDimensions &) {}
  static void layer(Builder &b, const QwenTargetDimensions &g, uint32_t index) {
    const std::string p = prefix(index);
    b.floatNorm(p + "attn_norm.weight", g.hiddenSize);
    mixerImage(b, g, p, g.isFullAttentionLayer(index));
    b.floatNorm(p + "post_attention_norm.weight", g.hiddenSize);
    ffnImage(b, g, p, index);
  }
  static void head(Builder &b, const QwenTargetDimensions &g) { b.floatNorm("output_norm.weight", g.hiddenSize); }
  static void tables(const GgufFile &, const QwenTargetDimensions &, PlanOptions, Problems &,
                     std::vector<Image> &) {}
};

// The Qwen4 architecture's GGUFs (qwen4exp): hyper-connection mixes in place of
// the hybrid's norms, a QSA indexer after each full-attention mixer, and the
// PLE n-gram embedding: its projections, norms and convolution after its
// layer's FFN, and its table in an image of its own.
struct Qwen4ExpGguf final {
  static constexpr std::string_view architecture = "qwen4exp";

  // Its arrays: each layer's QSA compress ratio and the PLE layer.
  template <class Expect, class ExpectFloat, class ExpectArray>
  static void metadata(const Expect &expect, const ExpectFloat &, const ExpectArray &expectArray,
                       const QwenTargetDimensions &g) {
    expect("hyper_connection.count", g.hyperConnections);
    expect("hyper_connection.low_rank", g.hyperRank);
    expect("attention.indexer.head_count", g.indexerHeads);
    expect("attention.indexer.key_length", g.indexerHeadDimension);
    expect("attention.indexer.top_k", g.indexerTokens());
    expect("ple.ngram_size", g.pleNgram);
    expect("ple.heads_per_ngram", g.pleHeadsPerNgram);
    expect("ple.conv_kernel", g.pleConvolutionTaps);
    expect("embedding_length_per_layer_input", g.pleHeadDimension);
    expectArray("attention.compress_ratios", [&](std::span<const double> ratios) {
      bool matches = ratios.size() >= g.layers;
      for (uint32_t layer = 0; matches && layer < g.layers; ++layer)
        matches = ratios[layer] == (g.isFullAttentionLayer(layer) ? g.indexerBlockTokens : 0);
      return matches;
    });
    expectArray("ple.layers",
                [&](std::span<const double> layers) { return layers.size() == 1 && layers[0] == g.pleLayer; });
  }

  static void layer(Builder &b, const QwenTargetDimensions &g, uint32_t index) {
    const std::string p = prefix(index);
    const bool full = g.isFullAttentionLayer(index);
    hyperImage(b, g, p + "hc_attn", true);
    mixerImage(b, g, p, full);
    if (full) {
      b.floatTensor(p + "indexer.q_proj.weight", uint64_t{g.indexerHeads} * g.indexerHeadDimension, g.hiddenSize);
      b.floatTensor(p + "indexer.k_proj.weight", g.indexerHeadDimension, g.hiddenSize);
      b.floatNorm(p + "indexer.q_norm.weight", g.indexerHeadDimension);
      b.floatNorm(p + "indexer.k_norm.weight", g.indexerHeadDimension);
    }
    hyperImage(b, g, p + "hc_ffn", true);
    ffnImage(b, g, p, index);
    if (index != g.pleLayer) return;
    const uint64_t streams = g.streamWidth();
    b.quantized(p + "ple_key.weight", streams, g.pleWidth());
    b.quantized(p + "ple_value.weight", g.hiddenSize, g.pleWidth());
    b.floatNorm(p + "ple_norm_key.weight", streams);
    b.floatNorm(p + "ple_norm_query.weight", streams);
    b.floatNorm(p + "ple_norm_conv.weight", streams);
    b.floatNorm(p + "ple_conv1d.weight", streams * g.pleConvolutionTaps);
  }

  static void head(Builder &b, const QwenTargetDimensions &g) { hyperImage(b, g, "output_hc", false); }

  // The PLE table's rows as stored in an image of their own (ple.bin), whose
  // rows stream from the file instead with streamTable once every tensor
  // the plan reads was found (planImages names those it misses first).
  static void tables(const GgufFile &file, const QwenTargetDimensions &g, PlanOptions options, Problems &problems,
                     std::vector<Image> &images) {
    const std::string table = "per_layer_token_embd.weight";
    Builder b(file, g, problems, "ple.bin", g.pleLayer, kTableImageType, options);
    b.storedTable(table, g.pleHeadDimension);
    Image image = b.finish();
    if (options.streamTable && problems.empty()) image.streamedRows = tableRows(file, table, g.pleHeadDimension);
    images.push_back(std::move(image));
  }
};

// Flint's GGUFs (flint): every layer attends, those sliding_window_pattern
// names over a sliding window and those rope_pattern names with RoPE, each
// with its learned sinks after its mixer (attn_sinks, an F32 per query head,
// as llama.cpp writes them); a norm before each layer's mixer and FFN
// (ffn_norm) and before the logits; and the FFN of the
// leading_dense_block_count first layers dense, of the others a MoE with a
// sigmoid router and an ungated shared expert of expert_shared_count routed
// experts' width. It has no GDN, and its scalars hold no rope.dimension_count:
// its RoPE rotates whole heads.
struct FlintGguf final {
  static constexpr std::string_view architecture = "flint";
  // llama.cpp's expert_gating_func of each router
  // (LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID).
  static constexpr uint64_t kSoftmaxGating = 1, kSigmoidGating = 2;

  // Its routing weights are the selected experts' normalized scores, which
  // nothing scales (expert_weights_scale 1). Its arrays: each layer's
  // sliding window and RoPE.
  template <class Expect, class ExpectFloat, class ExpectArray>
  static void metadata(const Expect &expect, const ExpectFloat &expectFloat, const ExpectArray &expectArray,
                       const QwenTargetDimensions &g) {
    expect("attention.sliding_window", g.slidingWindow);
    expect("leading_dense_block_count", g.leadingDenseLayers);
    expect("feed_forward_length", g.intermediateSize);
    expect("expert_shared_count", g.sharedExpertSlices);
    expect("expert_gating_func", g.moeRouter == ops::MoeRouter::SigmoidNormalized ? kSigmoidGating : kSoftmaxGating);
    expect("expert_weights_norm", 1);
    expectFloat("expert_weights_scale", 1.0);
    // Every layer attends: a layer's bit is its attention layer's.
    const auto pattern = [&g](uint64_t mask) {
      return [&g, mask](std::span<const double> values) {
        bool matches = values.size() == g.layers;
        for (uint32_t layer = 0; matches && layer < g.layers; ++layer)
          matches = values[layer] == double(layer < 64 && (mask >> layer & 1));
        return matches;
      };
    };
    expectArray("attention.sliding_window_pattern", pattern(g.slidingLayers));
    expectArray("attention.rope_pattern", pattern(~g.unrotatedLayers));
  }

  static void layer(Builder &b, const QwenTargetDimensions &g, uint32_t index) {
    const std::string p = prefix(index);
    b.floatNorm(p + "attn_norm.weight", g.hiddenSize);
    mixerImage(b, g, p, true);
    b.floatValues(p + "attn_sinks.weight", g.attentionQueryHeads);
    b.floatNorm(p + "ffn_norm.weight", g.hiddenSize);
    ffnImage(b, g, p, index);
  }
  static void head(Builder &b, const QwenTargetDimensions &g) { b.floatNorm("output_norm.weight", g.hiddenSize); }
  static void tables(const GgufFile &, const QwenTargetDimensions &, PlanOptions, Problems &,
                     std::vector<Image> &) {}
};

// Gemma 4's GGUFs (gemma4, model/Gemma4.hpp): every layer attends,
// in one of two geometries (QwenTargetDimensions::attentionGeometry) that
// the per-layer arrays attention.head_count_kv and
// attention.sliding_window_pattern state with the _swa keys; a full layer has
// no attn_v (K = V). Each layer's sections, in the order loadGemma4Weights
// reads them: attn_norm, the attention (q, k, v, q norm, k norm, output),
// post_attention_norm, the dense FFN's ffn_norm, gate, up, down and
// post_ffw_norm_1, the MoE's pre_ffw_norm_2, router input scale
// (ffn_gate_inp.scale), router (F32), routed experts and their scales,
// post_ffw_norm_2, then post_ffw_norm and layer_output_scale. The routed
// experts are the fused ffn_gate_up_exps [hidden, 2 x 704, 128] split into
// gate and up as routedExperts splits every fused GGUF (expert e's gate rows
// 2e x 704 on, its up rows the next 704: llama.cpp's gate_up view takes the
// first n_ff outputs as the gate), and ffn_down_exps, whose .scale
// (per_expert_scale) is the down projection's expert scales: llama.cpp
// multiplies each expert's down product by it (build_lora_mm_id), which the
// MoE's expert scales do. The head image holds output_norm, then rope_freqs
// (the full layers' RoPE factors, which every full layer shares), then the
// tied token table as the logits projection.
struct Gemma4Gguf final {
  static constexpr std::string_view architecture = "gemma4";

  template <class Expect, class ExpectFloat, class ExpectArray>
  static void metadata(const Expect &expect, const ExpectFloat &expectFloat, const ExpectArray &expectArray,
                       const QwenTargetDimensions &g) {
    const QwenTargetDimensions::AttentionGeometry full = g.fullAttentionGeometry();
    expect("context_length", g.nativeContextTokens);
    expect("attention.head_count", g.attentionQueryHeads);
    expect("attention.key_length", full.headDimension);
    expect("attention.value_length", full.headDimension);
    expect("attention.key_length_swa", g.attentionHeadDimension);
    expect("attention.value_length_swa", g.attentionHeadDimension);
    expect("rope.dimension_count", 2ull * full.rotaryPairs);
    expect("rope.dimension_count_swa", 2ull * g.rotaryPairs);
    expectFloat("rope.freq_base", full.rotaryTheta);
    expectFloat("rope.freq_base_swa", g.rotaryTheta);
    expect("attention.sliding_window", g.slidingWindow);
    expect("feed_forward_length", g.intermediateSize);
    expectFloat("final_logit_softcapping", g.logitSoftcap);
    // Per layer: its KV heads, and whether it slides (every layer attends).
    expectArray("attention.head_count_kv", [&g](std::span<const double> values) {
      bool matches = values.size() == g.layers;
      for (uint32_t layer = 0; matches && layer < g.layers; ++layer)
        matches = values[layer] == g.attentionGeometry(layer).kvHeads;
      return matches;
    });
    expectArray("attention.sliding_window_pattern", [&g](std::span<const double> values) {
      bool matches = values.size() == g.layers;
      for (uint32_t layer = 0; matches && layer < g.layers; ++layer)
        matches = values[layer] == double(layer < 64 && (g.slidingLayers >> layer & 1));
      return matches;
    });
  }
  // Keys llama.cpp reads as optional, which this target holds to its own: no
  // layer reads another's KV (shared_kv_layers, the E2B/E4B models') and no
  // per-layer embedding (embedding_length_per_layer_input).
  static void optionalMetadata(const GgufFile &file, MetadataCheck &check) {
    const GgufMetadata &metadata = file.metadata();
    for (const char *key : {"attention.shared_kv_layers", "embedding_length_per_layer_input"})
      if (const auto value = metadata.unsignedValue(std::string(architecture) + "." + key); value && *value)
        check.mismatch(std::string(key) + " " + std::to_string(*value) + " (expected 0)");
  }

  static void layer(Builder &b, const QwenTargetDimensions &g, uint32_t index) {
    const std::string p = prefix(index);
    const QwenTargetDimensions::AttentionGeometry a = g.attentionGeometry(index);
    const uint64_t hidden = g.hiddenSize;
    b.floatNorm(p + "attn_norm.weight", hidden);
    b.quantized(p + "attn_q.weight", a.queryWidth(), hidden);
    b.quantized(p + "attn_k.weight", a.kvWidth(), hidden);
    if (!a.sharedKv) b.quantized(p + "attn_v.weight", a.kvWidth(), hidden);
    b.floatNorm(p + "attn_q_norm.weight", a.headDimension);
    b.floatNorm(p + "attn_k_norm.weight", a.headDimension);
    b.quantized(p + "attn_output.weight", hidden, a.queryWidth());
    b.floatNorm(p + "post_attention_norm.weight", hidden);
    b.floatNorm(p + "ffn_norm.weight", hidden);
    b.quantized(p + "ffn_gate.weight", g.intermediateSize, hidden);
    b.quantized(p + "ffn_up.weight", g.intermediateSize, hidden);
    b.quantized(p + "ffn_down.weight", hidden, g.intermediateSize);
    b.floatNorm(p + "post_ffw_norm_1.weight", hidden);
    b.floatNorm(p + "pre_ffw_norm_2.weight", hidden);
    b.floatNorm(p + "ffn_gate_inp.scale", hidden);
    b.router(p + "ffn_gate_inp.weight", g.experts, hidden);
    b.routedExperts(p, g.experts, g.expertIntermediateSize, hidden);
    b.floatNorm(p + "post_ffw_norm_2.weight", hidden);
    b.floatNorm(p + "post_ffw_norm.weight", hidden);
    b.floatValues(p + "layer_output_scale.weight", 1);
  }
  static void head(Builder &b, const QwenTargetDimensions &g) {
    b.floatNorm("output_norm.weight", g.hiddenSize);
    b.floatValues("rope_freqs.weight", g.fullAttentionRotaryPairs);
  }
  // The full layers' RoPE tables are the layout's (fullAttentionRotatedPairs of
  // fullAttentionRotaryPairs rotate, RopeScaling's proportional tables), not the GGUF's rope_freqs, which the
  // head image keeps as stored: its factors must be those, 1 for a rotated pair and 1e30
  // (model::kGemma4UnrotatedFactor) for the others, or the model would compute another RoPE. A GGUF read as
  // headers alone (no data offset) holds no values to check.
  static void tables(const GgufFile &file, const QwenTargetDimensions &g, PlanOptions, Problems &problems,
                     std::vector<Image> &) {
    constexpr float kUnrotated = 1e30F;
    const GgufTensor *factors = file.find("rope_freqs.weight");
    if (!factors || factors->type != ggml::kF32 || factors->elements() != g.fullAttentionRotaryPairs ||
        !file.source(factors->file).dataOffset())
      return; // floatValues names a missing or misshapen one
    std::vector<float> values(g.fullAttentionRotaryPairs);
    file.source(factors->file)
        .readData(factors->offset, {reinterpret_cast<uint8_t *>(values.data()), values.size() * sizeof(float)});
    for (uint32_t pair = 0; pair < values.size(); ++pair)
      if (values[pair] != (pair < g.fullAttentionRotatedPairs ? 1.0F : kUnrotated)) {
        problems.add(factors->name, "pair " + std::to_string(pair) + " factor " + std::to_string(values[pair]) +
                                        ", expected 1 for the first " + std::to_string(g.fullAttentionRotatedPairs) +
                                        " pairs and 1e30 after");
        return;
      }
  }
};

// Calls `use` with what the GGUFs of `architecture` hold: the Qwen4
// architecture's (Qwen4ExpGguf), Flint's (FlintGguf), Gemma 4's (Gemma4Gguf) or
// the Qwen3.5 hybrid's (HybridGguf). Another architecture is refused, so a
// layout without a family here fails by name rather than planning as the hybrid.
template <class Use> decltype(auto) withFamily(std::string_view architecture, Use &&use) {
  if (architecture == Qwen4ExpGguf::architecture) return use(Qwen4ExpGguf{});
  if (architecture == FlintGguf::architecture) return use(FlintGguf{});
  if (architecture == Gemma4Gguf::architecture) return use(Gemma4Gguf{}); //
  if (std::ranges::find(HybridGguf::architectures, architecture) == HybridGguf::architectures.end())
    throw GgufError("no GGUF family plans architecture " + std::string(architecture));
  return use(HybridGguf{});
}

// The images of a target of `layerImages` layer images, each of which
// `layer` plans, then the head's, which `head` begins before the head, and the
// embedding's, then those `tables` adds (planImages, planTargetImages).
template <class Layer, class Head, class Tables>
std::vector<Image> targetImages(const GgufFile &file, const QwenTargetDimensions &g, uint32_t layerImages,
                                PlanOptions options, const Layer &layer, const Head &head, const Tables &tables) {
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
  headImage.quantized(g.tiedEmbeddings ? "token_embd.weight" : "output.weight", g.vocabularySize, g.hiddenSize);
  images.push_back(headImage.finish());
  Builder embedding(file, g, problems, "embedding.bin", g.vocabularySize, g.hiddenSize, options);
  embedding.embeddingRows("token_embd.weight");
  images.push_back(embedding.finish());
  tables(problems, images);
  const GgufMetadata &metadata = file.metadata();
  problems.addUnread(file, layerImages,
                     metadata.unsignedValue(metadata.architecture() + ".nextn_predict_layers").value_or(0));
  if (!problems.empty()) throw GgufError(problems.refusal());
  return images;
}

// The images of a target from a GGUF of Family (planImages).
template <class Family>
std::vector<Image> familyImages(const GgufFile &file, const QwenTargetDimensions &g, PlanOptions options) {
  return targetImages(
      file, g, g.layers, options, [&](Builder &b, uint32_t index) { Family::layer(b, g, index); },
      [&](Builder &b) { Family::head(b, g); },
      [&](Problems &problems, std::vector<Image> &images) { Family::tables(file, g, options, problems, images); });
}

// Adds `section` to the image `b` plans (Section::Kind).
void addSection(Builder &b, const QwenTargetDimensions &g, const Section &section) {
  switch (section.kind) {
  case Section::Kind::Norm: return b.floatNorm(section.name, section.rows, section.factor, section.order);
  case Section::Kind::Ones: return b.ones(section.rows);
  case Section::Kind::Values:
    return section.gathered.empty() ? b.floatValues(section.name, section.rows)
                                    : b.gatheredValues(section.gathered, section.rows);
  case Section::Kind::Quantized:
    return section.gathered.empty() ? b.quantized(section.name, section.rows, section.columns, section.order)
                                    : b.gatheredRows(section.gathered, section.rows, section.columns);
  case Section::Kind::FloatTensor: return b.floatTensor(section.name, section.rows, section.columns, section.widened);
  case Section::Kind::SmallProjection: return b.smallProjection(section.name, section.rows, section.columns);
  case Section::Kind::Router: return b.router(section.name, section.rows, section.columns);
  case Section::Kind::RoutedExperts: return b.routedExperts(section.name, section.rows, section.columns, g.hiddenSize);
  }
}

// A rotated GGUF (GgufRotation) must name exactly what the loader rotates:
// every tensor the images of a dense target repack, whose segments read
// H (D x) (ops::InputRotation) while float segments (alpha/beta as one float
// tensor) read x as it is, and the token table, which the rotated gather
// decodes from PQ2_0 rows, with the GDN value heads of the rotated inputs
// grouped.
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
  for (const Image &layer : layers) {
    if (!layer.experts) throw GgufError("a target layer's experts do not stream");
    result.push_back(*layer.experts);
  }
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
    stored.float16Type = stored.type;
    stored.float16RowBytes = stored.rowBytes;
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
      for (const Repack &r : image.experts->projections) repack(r);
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
  // A finite float's magnitude bits as significand * 2^exponent, the significand 24 bits wide (float subnormals
  // normalized). E4M3 holds 1.mmm * 2^e for e of -6 to 8, at most 1.75 * 2^8 (448), and subnormals m * 2^-9.
  const auto split = [](uint32_t magnitude) {
    if (magnitude >= 0x00800000) return std::pair{(magnitude & 0x7FFFFF) | 0x800000, int(magnitude >> 23) - 150};
    const int shift = std::countl_zero(magnitude) - 8;
    return std::pair{magnitude << shift, -149 - shift};
  };
  uint32_t largest = 0;
  for (const float value : values) largest = std::max(largest, std::bit_cast<uint32_t>(value) & 0x7FFFFFFFU);
  if (largest >= 0x7F800000) return false;
  // The exponent s of the scale 2^s: the smallest whose E4M3 range holds the largest magnitude L (448 * 2^s >= L,
  // so ilogb(L) - 8, or one more past 1.75 * 2^ilogb(L)), at least E8M0's smallest, 2^-127.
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
      // The value over the scale, significand * 2^(exponent - scale): a normal of exponent e >= -6 whose
      // significand has three bits past its leading one, or a subnormal of significand >> shift units of 2^-9.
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
  case Conversion::Decay:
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
  // Rows as stored take a native block's bytes as stored for each of its
  // elements, at any width they hold.
  const uint64_t block = kQuantFormats[format].block_elements;
  const uint64_t columns = rows.rowBytes * block / quant_stored_row_bytes(format, block);
  if (!columns || quant_stored_row_bytes(format, columns) != rows.rowBytes)
    throw GgufError("decoded rows are not rows as stored: " + rows.name);
  return columns;
}

ImageBuilder::ImageBuilder(std::string name, uint32_t layer, uint32_t type, bool streamExperts)
    : streamExperts_(streamExperts) {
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
  const uint64_t bytes = convertedBytes(source, conversion, source.rows * source.imageRowBytes());
  copyAt(section(bytes), std::move(source), conversion, factor);
}

void ImageBuilder::copyAt(uint64_t destination, TensorRows source, Conversion conversion, double factor) {
  image_.copies.push_back({destination, std::move(source), conversion, factor});
}

void ImageBuilder::values(std::span<const float> given) {
  const auto *bytes = reinterpret_cast<const uint8_t *>(given.data());
  image_.fills.push_back({section(given.size_bytes()), {bytes, bytes + given.size_bytes()}});
}

void ImageBuilder::gather(const std::vector<TensorRows> &sources, Conversion conversion, double factor) {
  uint64_t bytes = 0;
  for (const TensorRows &source : sources) bytes += convertedBytes(source, conversion, source.rows * source.rowBytes);
  uint64_t destination = section(bytes);
  for (const TensorRows &source : sources) {
    copyAt(destination, source, conversion, factor);
    destination += convertedBytes(source, conversion, source.rows * source.rowBytes);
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
  const QuantFormat &layout = kQuantFormats[format];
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
  // The sections planes() would lay out, the descriptor's and the planes',
  // count in the image's resident bytes.
  const GgufPlaneBytes bytes = ggufPlaneBytes(kQuantFormats[format], rows, columns);
  const uint64_t descriptorBytes = GgufTensorDescriptor{}.encode().size();
  for (const uint64_t section : {descriptorBytes, bytes.plane0, bytes.plane1, bytes.meta})
    if (section) residentCursor_ = alignWeightOffset(residentCursor_) + section;
  return tiledRepack(format, rows, columns, name);
}

void ImageBuilder::expertRepack(Repack repack) {
  if (!streamExperts_) return this->repack(std::move(repack));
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

// The target geometry a GGUF of `architecture` declares in its metadata, the
// architecture included, with the rotary embedding and norms the kernels
// compute: the RoPE base and rotated dimensions, the RMS epsilon and no RoPE
// scaling; and the keys and arrays of what the family adds. Throws GgufError
// naming every mismatch.
void requireMetadata(const GgufFile &file, std::string_view architecture, const QwenTargetDimensions &geometry) {
  const GgufMetadata &metadata = file.metadata();
  const std::string arch(architecture);
  MetadataCheck check(file, architecture);
  const auto expect = [&](const char *key, uint64_t value) { check.expect(key, value); };
  const auto expectFloat = [&](const char *key, double value) { check.expectFloat(key, value); };
  const auto expectArray = [&](const char *key, const auto &matches) { check.expectArray(key, matches); };
  expect("block_count", geometry.layers + metadata.unsignedValue(arch + ".nextn_predict_layers").value_or(0));
  expect("embedding_length", geometry.hiddenSize);
  // A target of two attention geometries (Gemma 4's) states its
  // attention keys per geometry and per layer, which its family checks.
  if (!geometry.twoAttentionGeometries()) {
    expect("attention.head_count", geometry.attentionWidth / geometry.attentionHeadDimension);
    expect("attention.head_count_kv", geometry.attentionKvHeads);
    expect("attention.key_length", geometry.attentionHeadDimension);
    expect("attention.value_length", geometry.attentionHeadDimension);
    // A GGUF whose RoPE rotates whole heads (Flint's) need not state the
    // rotated dimensions, but one that does states the target's.
    if (2 * geometry.rotaryPairs != geometry.attentionHeadDimension ||
        metadata.unsignedValue(arch + ".rope.dimension_count"))
      expect("rope.dimension_count", 2ull * geometry.rotaryPairs);
    expectFloat("rope.freq_base", geometry.rotaryTheta);
  }
  expectFloat("attention.layer_norm_rms_epsilon", geometry.rmsEpsilon);
  if (const auto scaling = metadata.stringValue(arch + ".rope.scaling.type"); scaling && *scaling != "none")
    check.mismatch("rope.scaling.type " + *scaling + " (expected none)");
  if (geometry.gdnLayerCount()) {
    expect("full_attention_interval", geometry.fullAttentionPeriod);
    expect("ssm.conv_kernel", kGdnConvolutionTaps);
    expect("ssm.group_count", geometry.gdnKeyHeads);
    expect("ssm.time_step_rank", geometry.gdnValueHeads);
    expect("ssm.state_size", geometry.gdnHeadDimension);
    expect("ssm.inner_size", uint64_t{geometry.gdnValueHeads} * geometry.gdnHeadDimension);
  }
  withFamily(architecture, [&](auto family) {
    family.metadata(expect, expectFloat, expectArray, geometry);
    if constexpr (requires { family.optionalMetadata(file, check); }) family.optionalMetadata(file, check);
  });
  if (geometry.ffnKind == QwenFfnKind::SparseMoe) {
    expect("expert_count", geometry.experts);
    expect("expert_used_count", geometry.expertsPerToken);
    expect("expert_feed_forward_length", geometry.expertIntermediateSize);
    // A MoE whose dense FFN runs beside it has no shared expert to state.
    if (!geometry.parallelDenseFfn)
      expect("expert_shared_feed_forward_length",
             uint64_t{geometry.sharedExpertSlices} * geometry.expertIntermediateSize);
  } else {
    expect("feed_forward_length", geometry.intermediateSize);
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

// A float equal to value up to its F32 rounding.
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

// An array, named alone, that `matches` takes.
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
  std::vector<Image> images = withFamily(
      architecture, [&](auto family) { return familyImages<decltype(family)>(file, geometry, options); });
  if (file.rotation()) requireRotation(file, geometry, images);
  return images;
}

std::vector<Image> planTargetImages(const GgufFile &file, const QwenTargetDimensions &geometry, uint32_t layerImages,
                                    PlanOptions options, const std::function<std::vector<Section>(uint32_t)> &layer,
                                    const std::vector<Section> &head) {
  const auto add = [&](Builder &b, const std::vector<Section> &sections) {
    for (const Section &section : sections) addSection(b, geometry, section);
  };
  return targetImages(
      file, geometry, layerImages, options, [&](Builder &b, uint32_t index) { add(b, layer(index)); },
      [&](Builder &b) { add(b, head); }, [](Problems &, std::vector<Image> &) {});
}

StreamedRows tableRows(const GgufFile &file, const std::string &name, uint64_t columns) {
  const GgufTensor &tensor = file.require(name);
  if (file.rotation()) throw GgufError("the tables of a rotated GGUF do not stream: " + name);
  // A table's image holds its rows as stored (storedRowBytes), but for
  // NVFP4's, which the writer rebuilds.
  if (!quantizedType(tensor.type) || tensor.type == ggml::kNVFP4)
    throw GgufError("a table of type " + ggmlTypeName(tensor.type) + " does not stream: " + name);
  if (tensor.columns() != columns || !tensor.rows()) throw GgufError("unexpected shape for " + name);
  const uint32_t format = imageFormat(tensor.type);
  const uint64_t rowBytes = storedRowBytes(tensor);
  if (!rowBytes || rowBytes > UINT32_MAX || tensor.rows() * rowBytes != tensor.bytes)
    throw GgufError("unexpected size for " + name);
  const WeightSource &source = file.source(tensor.file);
  if (tensor.offset > source.bytes() - source.dataOffset() ||
      tensor.bytes > source.bytes() - source.dataOffset() - tensor.offset)
    throw GgufError(name + " lies outside its file");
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

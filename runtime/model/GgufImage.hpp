#pragma once

// Plans the images (model/GgufImageLayout.hpp) of a target read straight
// from a GGUF of its family's architecture (each layout's ggufArchitecture:
// qwen35, qwen35moe, qwen4exp or flint), from its metadata alone: section
// offsets, the header and descriptor bytes, and the source rows each tensor
// section is written from (model/GgufPreparation.hpp). A 3-D expert tensor
// is one quantized tensor of experts * N rows.

#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "Bfloat16.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/OqhImage.hpp"
#include "model/QwenHybridLayout.hpp"

namespace splash::model::gguf {

// `rows` rows and the zero rows that pad them to whole plane tiles.
[[nodiscard]] constexpr uint64_t tiledRows(uint64_t rows) noexcept {
  return (rows + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
}

// The order of a tensor's rows in the image. Rows below `from` keep their
// order; from there on, blocks of headRows rows are value heads, which
// llama.cpp stores tiled (value head of its key head * keyHeads + key head)
// and splash groups by key head (key head * valueHeadsPerKey + value head).
// Or, `reversed`, the rows last first (Inkling 2's static convolution taps,
// which its release stores in the order llama.cpp's converter flips). Or,
// with `pairedHeadRows`, the rows are heads of that many, which the source
// stores with each head's RoPE pairs adjacent (its row 2 j the first of pair
// j, row 2 j + 1 its second) and the image holds half-split, a head's first
// rows the pairs' firsts and the rest their seconds, as the attention kernels
// rotate them (the queries and keys of Muse Glimmer's GGUFs, whose conversion
// reorders them, and the weights of their norms, a row each, which scale the
// elements of a head as the GGUF stores them).
struct RowOrder {
  uint64_t from = UINT64_MAX; // UINT64_MAX: rows as stored
  uint32_t headRows = 0;
  uint32_t keyHeads = 0;
  uint32_t valueHeadsPerKey = 0;
  bool reversed = false;
  uint32_t pairedHeadRows = 0;

  // Whether every row is read from where it is stored.
  [[nodiscard]] constexpr bool asStored() const noexcept {
    return from == UINT64_MAX && !reversed && !pairedHeadRows;
  }
};

// How a checkpoint stores the tensors of a weight [rows, columns] in a
// zero-point format (metal/abi/QuantFormat.h): b-bit codes and zero points
// packed 32 / b to an I32 word from its low bits on, along the dimension
// named, and F16 or BF16 scales, one a row and group.
//   Rows (compressed-tensors' pack-quantized): codes [rows, columns b / 32]
//     along the columns, scales [rows, groups] and zero points [rows b / 32,
//     groups] along the rows; codes and zero points signed values stored
//     2^(b-1) above them (pack_to_int32), and a symmetric tensor stores no
//     zero points: its z is 2^(b-1).
//   Gptq (GPTQ's, and AutoRound's auto_gptq): codes [columns b / 32, rows]
//     along the columns, scales [groups, rows] and zeros [groups, rows b / 32]
//     along the rows. GPTQ v1 stores each z one below. With explicit
//     symmetric GPTQ, z is the midpoint regardless of the stored zeros.
//   Awq (AutoAWQ's GEMM, and AutoRound's auto_awq): codes [columns, rows b /
//     32] and zeros [groups, rows b / 32] along the rows, in AWQ's order of a
//     word's codes (row 8 w + i at bits 4 kAwqOrder[i], vLLM's awq_triton.py
//     reverse_awq_order), scales [groups, rows].
// A column's group is column / group, or its entry of `groups` where the
// checkpoint states them (GPTQ's g_idx, compressed-tensors' weight_g_idx).
enum class IntegerLayout : uint8_t { Rows, Gptq, Awq };

// A packing the target configuration declares. A group of zero denotes
// one group per row. A named module overrides the checkpoint's defaults.
struct IntegerScheme {
  IntegerLayout layout;
  uint32_t bits;
  uint32_t group;
  bool zeroPoints;  // The packing requires a zero tensor.
  std::string module{};
  bool symmetric = false;  // GPTQ may store zeros even with a fixed midpoint.
};

// A quantized safetensors tensor's codes and scales, and an affine one's
// biases, which the writer interleaves into the native rows of its format
// (metal/abi/QuantFormat.h): per group an affine tensor's bf16 scale, its
// bias and its codes, an mxfp4 tensor's block_mxfp4, its E8M0 scale and
// codes (GGUF_FMT_MXFP4), or an mxfp8 tensor's E8M0 scale and E4M3 values;
// per 256 elements (NVFP4_64's 64) an nvfp4 tensor's E4M3 scales, its row's
// tensor scale (TensorScale) and codes, or per 256 (FP8_128's 128) an fp8
// tensor's tensor scale of them and E4M3 values; per group of a zero-point
// format its meta unit and codes, from an integer tensor's codes, scales,
// zero points and column groups, as its layout stores them in groups of
// `group` columns; or per 256 elements a fractional_q4 tensor's block_q4_K,
// from its codes, F16 scales and F16 `offsets` (each group's fractional zero
// point o: value = (code + o) s), as its GGUF's converter writes them
// (readFractionalRows). Or a BF16 weight, which the writer quantizes into
// native af4g64 rows as MLX's affine quantization rounds it (a DFlash2
// draft's projections).
struct SafetensorsSource {
  const SourceTensor *codes = nullptr, *scales = nullptr, *biases = nullptr;
  const SourceTensor *bfloat16 = nullptr;
  const SourceTensor *zeros = nullptr, *groups = nullptr;
  const SourceTensor *offsets = nullptr;
  IntegerLayout layout = IntegerLayout::Rows;
  uint64_t group = 0;
  // An MLX affine tensor whose scales and biases are F16, not BF16: its
  // reader rounds them to bf16 (readSafetensorsRows), and its rows take no
  // stored planes, which hold them as stored (storedPlanes).
  bool scalesFloat16 = false;
};
// Whether a quantized safetensors tensor may be in a format: MLX affine,
// mxfp4, mxfp8, nvfp4, fp8 (of either block size) or a zero-point format.
[[nodiscard]] constexpr bool safetensorsFormat(uint32_t format) {
  return quant_loader_format(format) || format == GGUF_FMT_MXFP4;
}

// The tensor scale g of an nvfp4 or fp8 tensor's rows: the F32 or BF16 values
// at `offset` of file's tensor data (`bytes` long), one for every
// rowsPerValue rows, or their reciprocals. Model Optimizer's weight_scale_2 or
// per-tensor fp8 weight_scale holds the tensor's g, compressed-tensors'
// weight_global_scale its 1 / g and its per-channel fp8 weight_scale each
// row's g [rows, 1], and a llama.cpp NVFP4 projection's .scale its g (an
// experts tensor's are its layer's expert scales,
// ImageBuilder::expertScales); MLX's nvfp4 global_scale holds g times the
// divisor 6 * 448 its dequantization divides by. Without one (rowsPerValue
// 0), as in MLX's own nvfp4, g is 1. With `blocks`, the values are a grid of
// `blocks` columns, the g of each native block of rowsPerValue rows: a
// block-scaled fp8 tensor's weight_scale_inv (or weight_scale) [ceil(rows /
// 128), columns / 128], which scales row r's block b by its value (r / 128,
// b), for rows of `blocks` FP8_128 blocks. A table's scale of one value
// holds its g, which its plan reads once (`value`), so that a streamed
// table's row reads its values alone.
struct TensorScale {
  const WeightSource *file = nullptr;
  uint64_t offset = 0, bytes = 0;
  uint64_t rowsPerValue = 0;
  bool bfloat16 = false, reciprocal = false;
  float divisor = 1.0F;
  uint64_t blocks = 0;
  std::optional<float> value{};

  // The g of a stored value's bits: an F32's, or a BF16's in the low 16.
  [[nodiscard]] float g(uint32_t bits) const noexcept {
    const float quotient = (bfloat16 ? widenBfloat16(uint16_t(bits)) : std::bit_cast<float>(bits)) / divisor;
    return reciprocal ? 1.0F / quotient : quotient;
  }
};

// Rows [first, first + rows) of one source tensor in image order, read from
// `file`: rows of rowBytes bytes at `offset` of its tensor data, or its
// format's native rows, which the writer builds from a quantized safetensors
// tensor's tensors (safetensors.codes or safetensors.bfloat16 set; a
// fractional_q4 tensor's into Q4_K's block_q4_K), from
// llama.cpp's NVFP4 rows (ggufNvfp4RowBytes set: rows of block_nvfp4 that long
// from `offset` on), by building a tensor of BF16 or F16 values, a GGUF's
// or a safetensors checkpoint's, into Q8_0 or, exactly, MXFP8 (float16Planes;
// float16RowBytes set: rows of float16Type values that long from `offset`
// on), or by building E4M3 values into BF16's (float8RowBytes set: rows of
// E4M3 values that long from `offset` on, each value its product by the rows'
// tensor scale rounded once to bf16, as the gather of FP8 rows rounds its
// decode: a Model Optimizer FP8 table's rows, too narrow for FP8's 256-value
// blocks). An image row is column window `window` of `windows` equal windows
// of such a row, whole native blocks: its imageRowBytes() bytes from
// window * imageRowBytes() on (a shared expert's down projection split into
// slices of the routed experts' width, ops::MoeShape::sharedSlices). One
// window is the whole row.
struct TensorRows {
  std::string name;
  uint32_t type = 0;   // ggml type, or a loader's (metal/abi/QuantFormat.h)
  uint64_t offset = 0; // in the file's tensor data
  uint64_t rows = 0;
  uint64_t rowBytes = 0;
  RowOrder order{};
  const WeightSource *file = nullptr;
  SafetensorsSource safetensors{};
  TensorScale scale{};
  uint64_t ggufNvfp4RowBytes = 0;
  uint32_t float16Type = 0;
  uint64_t float16RowBytes = 0;
  uint64_t float8RowBytes = 0;
  uint64_t first = 0; // the source row of image row 0
  uint32_t windows = 1;
  uint32_t window = 0;

  [[nodiscard]] uint64_t imageRowBytes() const noexcept { return rowBytes / windows; }
};

// Header and descriptor bytes.
struct Fill {
  uint64_t offset = 0;
  std::vector<uint8_t> bytes;
};
// How a copy writes each value: as stored, narrowed from F32 or F16 to the
// bf16 value it equals exactly (rows the kernels read as bf16), widened from
// BF16 or F16 to the F32 value it equals (rows the kernels read as F32), as
// the F32 decay -exp(A_log) of a safetensors GDN's A_log, BF16, F16 or F32, which
// float(-exp(double)) rounds once, as the F32 values of a quantized tensor's
// rows as stored (decodedColumns), which the GPU decodes as the format's
// gather does (kernels/common/gguf_embedding_formats.h) and the kernels read
// unquantized (a safetensors shared-expert gate, GDN alpha and beta of two
// types or of F16, a GGUF's quantized hyper-connection injection weights and
// shared-expert scalar gate and its quantized tensors of a float projection),
// as the F32 1 + w of a BF16, F16 or F32 RMSNorm weight w, which a checkpoint
// stores 1 below the weight the norm multiplies by (exact but where
// |w| < 2^-16 or |w| >= 2^24, which it may round once), as the F32 w * factor
// of a BF16, F16 or F32 RMSNorm weight w, the product rounded once (the norm
// a linear head reads, where its logits take a multiplier: Muse Glimmer's),
// or as the F32 values of BF16 or F32
// rows transposed, the source's rows the columns written (a checkpoint's
// matrix stored transposed of the one its image holds, as Inkling 2's
// relative bias is), every row in one step; or as BF16 rows, a quantized
// tensor's decoded and F32 rows rounded to the nearest BF16.
enum class Conversion : uint8_t {
  None,
  NarrowToBfloat16,
  WidenToFloat32,
  Decay,
  DequantizeToFloat32,
  CenteredNorm,
  ScaledNorm,
  TransposeToFloat32,
  DequantizeToBfloat16,
  RoundToBfloat16
};
// Rows written back to back, each value converted as `conversion` says, a
// ScaledNorm's by `factor`.
struct Copy {
  uint64_t destination = 0;
  TensorRows source;
  Conversion conversion = Conversion::None;
  double factor = 1.0;
};
// Quantized rows repacked into the planes of their format; the rows of the
// sources in order, then zero rows up to `rows`.
struct Repack {
  uint32_t format = 0; // GGUF_FMT_*
  uint64_t rows = 0;
  uint64_t columns = 0;
  uint64_t plane0 = 0, plane1 = 0, meta = 0; // image offsets; plane1 when the format has one
  std::vector<TensorRows> sources;
};
// A layer's routed experts when they stream from their source instead of
// loading with the layer (PlanOptions::streamExperts, model/ExpertStore.hpp):
// the repacks of gate, up and down, each of experts * N rows and of no image
// section, whose rows the store reads an expert at a time.
struct StreamedExperts {
  std::array<Repack, 3> projections; // gate, up, down
  // oQh has no GGUF repack. Gate and up are slices of one source.
  std::array<OqhSection, 3> trellis{};
};
// Where a table's rows are in its GGUF (tableRows), for reading them from the
// file (model/SparseRowStore.hpp) instead of loading the table's image: the
// rows exactly as the image would hold them, of `columns` values. A
// safetensors table's rows are those its image's copies read
// (model/SafetensorsTarget.hpp streamTable), its file and offset 0.
struct StreamedRows final {
  std::string tensor;
  uint32_t file = 0;   // the part of a split GGUF that holds it
  uint64_t offset = 0; // of row 0, from the start of that file
  uint64_t rows = 0;
  uint32_t rowBytes = 0;
  uint32_t format = 0; // its GGUF_FMT_*
  uint64_t columns = 0;
};
struct Image {
  std::string name; // layer-N.bin, head.bin, embedding.bin, a family's table's (ple.bin)
  std::string magic; // kGgufImageMagic
  uint32_t layer = 0;
  uint32_t type = 0;
  uint64_t bytes = 0;
  std::vector<Fill> fills;
  std::vector<Copy> copies;
  std::vector<Repack> repacks;
  std::vector<OqhSection> trellis;
  // A MoE layer's routed experts, when they stream: then not in the image.
  std::optional<StreamedExperts> experts;
  // Its bytes with its routed experts in it, which its record declares
  // whether they stream or not, as a streamed table's image stands in with
  // its bytes: the weights' manifest, and so the persistent cache's
  // namespace, does not depend on --expert-memory.
  uint64_t residentBytes = 0;
  // A table's rows, when they stream (PlanOptions::streamTable): then the
  // image does not load, and stands in the weights' records as when it does,
  // as the rows read are its rows.
  std::optional<StreamedRows> streamedRows;
};

// How the BF16 and F16 matrices the projection kernels read load (splash
// serve --weights), from a GGUF or a safetensors checkpoint alike: as the
// Q8_0 the reference GGUF quantization makes of their values
// (quantize_row_q8_0_ref), as 1.7.3 loaded them, which --weights auto asks
// for, or as their files store them, which --weights original does. Every decode
// cycle reads a projection whole, and Q8_0 holds a value in 1.06 bytes where
// a 16-bit plane takes 2.02.
enum class Float16Weights : uint8_t { Q8_0, Published };

// How a target's images are planned: with streamExperts, every MoE layer's
// routed experts stream (Image::experts) instead of loading with it; with
// streamTable, the rows of a table the family's GGUF holds after the
// embedding (Qwen3.8-Flash-Next's PLE n-gram table) stream
// (Image::streamedRows) instead of loading as its image; `weights` is how
// 16-bit projections load (weightForm). exactlyMxfp8 tells whether a tensor
// of `values` BF16 or F16 values (`type`) at data offset `offset` of `file`,
// a GGUF's or a checkpoint's, holds MXFP8's values exactly (mxfp8Block), as a
// release's MXFP8 weights widened do, and exactlyBfloat16 whether a tensor of
// `values` F32 values holds BF16's values alone, as a BF16 release's float
// tensors that a GGUF or MLX conversion writes as F32 do: a start's sizing
// and loader read them to tell (model/GgufPreparation.hpp readingValues), and
// without them the planner, which reads the header alone, takes no tensor to.
struct PlanOptions {
  bool streamExperts = false;
  bool streamTable = false;
  Float16Weights weights = Float16Weights::Published;
  std::function<bool(const WeightSource &file, uint64_t offset, uint64_t values, uint32_t type)> exactlyMxfp8{};
  std::function<bool(const WeightSource &file, uint64_t offset, uint64_t values)> exactlyBfloat16{};
  std::span<const IntegerScheme> integerSchemes{}; // sorted by module, empty names first (checkpoint defaults)
};

// The kernels that read a weight: the projection kernels, from planes
// (projections, routed experts, heads), or a float kernel, from rows (the
// float projection's routers, message gates, sink and small projections and
// GDN alpha and beta, which widen BF16 rows to the fp32 values F32 rows hold).
enum class WeightReader : uint8_t { Planes, FloatKernel };

// The forms a weight loads in: as its file stores it, or built from its
// values (by the writer, TensorRows::float16RowBytes and
// Conversion::NarrowToBfloat16).
enum class WeightForm : uint8_t { Stored, Mxfp8, Q8_0, Bfloat16 };

// The form a weight of `type` that `reader` reads loads in: the one rule both
// planners take every weight's form from (float16Planes, floatKernelType), in
// order:
// - BF16 or F16 values MXFP8 holds exactly (`exactMxfp8`, a routed experts'
//   tensor's, PlanOptions::exactlyMxfp8): MXFP8, lossless at half the bytes;
// - other BF16 or F16 values the projection kernels read: Q8_0, the reference
//   GGUF quantization of the values, or as stored, as `weights` (--weights)
//   says;
// - F32 values a float kernel reads, every one a BF16 value (`exactBfloat16`,
//   PlanOptions::exactlyBfloat16): BF16, lossless at half the bytes, the same
//   outputs where the tile is unchanged (selectFloatPlan takes the neural
//   accelerator's tile from 3 half tiles a core for BF16 rows against 4 for
//   F32, so some prefill chunks change tile);
// - anything else as stored.
// The two exact forms lose nothing, so they hold under either `weights`.
[[nodiscard]] WeightForm weightForm(uint32_t type, WeightReader reader, Float16Weights weights, bool exactMxfp8,
                                    bool exactBfloat16) noexcept;

// The rows the planes of a matrix the projection kernels read take of its
// BF16 or F16 values, `stored` (every row of the tensor as stored), planes of
// `columns` inputs, their type the planes' format's: of routed experts
// (`experts`, a stack of them or one expert's module) whose values MXFP8
// holds exactly (options.exactlyMxfp8, which reads them), MXFP8's native
// rows, lossless at half the bytes, whatever options.weights says; else, by
// options.weights, Q8_0's, the reference GGUF quantization of the values, or
// the values as stored in the 16-bit form whose blocks tile the planes' rows
// (quant_float16_form), the form weightForm gives them. The writer builds
// MXFP8's and Q8_0's native rows from the values
// (TensorRows::float16RowBytes). Both planners take every 16-bit
// projection's, expert's and head's planes from here, and nothing else
// (routers, gates, norms, sinks, tables) reaches it.
[[nodiscard]] TensorRows float16Planes(TensorRows stored, uint64_t columns, bool experts, const PlanOptions &options);

// The type of the rows a float kernel reads of a weight of `type`, `values`
// values at data offset `offset` of `file`, by weightForm: BF16 where they
// are F32 values that are every one a BF16 value (`options.exactlyBfloat16`,
// which reads them, where given), else `type`. Both planners take every float
// kernel's weight's type from here (routers, message gates, sink and small
// projections, GDN alpha and beta); the writer narrows such F32 rows as it
// copies them (Conversion::NarrowToBfloat16).
[[nodiscard]] uint32_t floatKernelType(uint32_t type, const PlanOptions &options, const WeightSource &file,
                                       uint64_t offset, uint64_t values);

// The MXFP8 native block of 32 values (metal/abi/QuantFormat.h: an E8M0
// exponent e, then 32 E4M3 bytes, each value 2^(e - 127) e4m3) into `block`,
// when every value is exactly one of the block's: of the smallest exponent
// whose E4M3 range holds the largest magnitude, but not below E8M0's 2^-127,
// which holds every value of any MXFP8 block, whatever its own exponent.
// False, `block` unspecified, when a value is not.
[[nodiscard]] bool mxfp8Block(std::span<const float, 32> values, std::span<uint8_t, 33> block) noexcept;

// The routed experts each layer's image streams (Image::experts), in layer
// order; throws unless every layer's do.
[[nodiscard]] std::vector<StreamedExperts> streamedExperts(std::span<const Image> layers);
// The bytes an image takes once loaded: none for a table whose rows stream.
[[nodiscard]] uint64_t loadedBytes(const Image &image);
// Each tensor an image holds and the format it loads in, one sorted line
// each: a repack's sources, format and shape, its routed experts' whether
// they stream or not, and a copy's source, rows and the type it writes. Its
// record names them (WeightFileRecord::formats), so that a build loading a
// source in other formats never shares another's persistent cache, while
// --expert-memory and a streamed table change nothing.
[[nodiscard]] std::string imageFormats(const Image &image);

// A target's weights under the two --weights modes, as the images
// `images(options)` plans of it under each (PlanOptions::weights): the bytes
// its first `weightImages` images take, its layers', the routed experts'
// with them, its head's and its embedding's, and not those of a family's
// tables after them, which stream where memory is short; and whether auto
// loads any tensor in another format than original does (imageFormats),
// which the app offers the option by. Both planners' targets alike, from
// their headers (the engine's model check).
struct WeightModes final {
  uint64_t originalBytes = 0, autoBytes = 0;
  bool differ = false;
};
template <class Images> [[nodiscard]] WeightModes weightModes(const Images &images, size_t weightImages) {
  WeightModes modes;
  const auto planned = [&](Float16Weights weights, uint64_t &bytes) {
    std::vector<std::string> formats;
    const std::vector<Image> plan = images(PlanOptions{.weights = weights});
    for (size_t index = 0; index < plan.size(); ++index) {
      formats.push_back(imageFormats(plan[index]));
      if (index < weightImages) bytes += plan[index].bytes;
    }
    return formats;
  };
  modes.differ =
      planned(Float16Weights::Q8_0, modes.autoBytes) != planned(Float16Weights::Published, modes.originalBytes);
  return modes;
}

// The destination bytes of `sourceBytes` bytes of rows copied with
// `conversion`: halved when narrowed, doubled when widened (and for the decay
// of BF16 values and a centered or scaled norm), four per element of whole
// rows when decoded to F32 (decodedColumns).
[[nodiscard]] uint64_t convertedBytes(const TensorRows &source, Conversion conversion, uint64_t sourceBytes);
// The values of each row of a copy decoded to F32: the columns whose rows as
// stored (quant_stored_row_bytes) take rows.rowBytes, whole native blocks but
// for BF16's and F16's, which hold any width; throws for rows of no such
// width.
[[nodiscard]] uint64_t decodedColumns(const TensorRows &rows);

// The header type of the image of a table a family adds (Qwen3.8-Flash-Next's
// PLE table, ple.bin), beside the layers' 0 and 1 (GDN and full attention)
// and the head's 2, which both planners give it.
inline constexpr uint32_t kTableImageType = 3;

// Lays out one image: its header block, then 16 KiB-aligned sections, each a
// descriptor, copied rows or a quantized tensor's planes. The planners of a
// GGUF target (planImages) and of a safetensors target
// (model/SafetensorsImage.hpp) build their images with it.
class ImageBuilder {
public:
  // With streamExperts, routed experts stream (expertPlanes).
  ImageBuilder(std::string name, uint32_t layer, uint32_t type, bool streamExperts = false);

  // A section of `bytes` bytes after the last one, and its offset.
  [[nodiscard]] uint64_t section(uint64_t bytes);
  // Rows copied into a section of their own, converted as `conversion` says,
  // a ScaledNorm's by `factor`.
  void copy(TensorRows source, Conversion conversion = Conversion::None, double factor = 1.0);
  // Rows of several sources copied one after another into a section of their
  // own, converted as `conversion` says, a ScaledNorm's by `factor`.
  void gather(const std::vector<TensorRows> &sources, Conversion conversion = Conversion::None, double factor = 1.0);
  // Rows copied to `destination`, inside a section already laid out.
  void copyAt(uint64_t destination, TensorRows source, Conversion conversion, double factor = 1.0);
  // A section of the F32 values a plan gives, which no tensor holds (the
  // weights of 1 of a norm without weights).
  void values(std::span<const float> given);
  // The descriptor of a tensor of `type`, quantized in `format` (a float or
  // native-rows tensor has neither per-group nor meta bytes).
  void descriptor(uint32_t type, uint64_t rows, uint64_t columns, const QuantFormat &format,
                  const GgufPlaneBytes &bytes, const std::string &name);
  // The descriptor and planes of a [rows, columns] tensor in format, whose
  // sources the caller adds before repack() takes it.
  [[nodiscard]] Repack planes(uint32_t format, uint64_t rows, uint64_t columns, const std::string &name);
  void repack(Repack repack);
  // The planes of a tensor of `columns` inputs whose rows are `parts`' rows,
  // one part after another: the parts of one type one tensor of the image,
  // and each part of another type than the one before it beginning another
  // after them, as a projection's segments each hold one format
  // (ops::Projection). Both planners' gathered rows (Section::gathered).
  void gatheredPlanes(std::vector<TensorRows> parts, uint64_t columns);
  // The same rows of each expert, in 16 x 16 FITQ tiles, without a GGUF repack.
  void trellis(const std::string &name, const OqhProjection &source, uint32_t first, uint32_t rows,
               bool routed = false);
  // A layer's routed experts' projection of experts * N rows, gate, up and
  // down in this order: as planes() and repack() lay out a tensor, or, when
  // the builder streams experts, a repack of no image section, which
  // expertRepack() keeps in Image::experts.
  [[nodiscard]] Repack expertPlanes(uint32_t format, uint64_t rows, uint64_t columns, const std::string &name);
  void expertRepack(Repack repack);
  // A MoE layer's expert scales after its routed experts
  // (ops::BlockMoeWeights::expertScales): a section of F32 [3][experts], the
  // scales of the experts' gate, up and down products, row z the `experts`
  // F32 values of scales[z]: rows copied as stored (a GGUF's .scale), or
  // values a plan gives (1s where a file holds none).
  using ExpertScales = std::variant<TensorRows, std::vector<float>>;
  void expertScales(uint64_t experts, const std::array<ExpertScales, 3> &scales);
  [[nodiscard]] Image finish();

private:
  Image image_;
  // The end of the last section, and where it would end with the routed
  // experts' sections in the image (Image::residentBytes).
  uint64_t cursor_ = 0, residentCursor_ = 0;
  bool streamExperts_ = false;
  // The routed experts' projections expertRepack() took.
  uint32_t expertProjections_ = 0;
};

// The images of a target from its GGUF of `architecture` (its family's
// layout's ggufArchitecture): each layer's, then the head's and the
// embedding's, then those of the tables its family adds (Qwen3.8-Flash-Next's
// PLE n-gram table, ple.bin). Checks first that the metadata declares the
// geometry, the architecture included, with the rotary embedding and norms
// the kernels compute (the RoPE base and rotated dimensions, the RMS epsilon
// and no RoPE scaling) and what the family adds, its arrays included, then
// each tensor's shape; throws GgufError naming every metadata mismatch, or
// every missing tensor and every tensor of a type this build cannot load. It
// reads the header alone, but what options.exactlyMxfp8 reads of 16-bit
// experts' values: every start plans from the GGUF, and the engine's model
// check from the installer's copy of its headers before any download.
[[nodiscard]] std::vector<Image> planImages(const GgufFile &file, std::string_view architecture,
                                            const QwenTargetDimensions &geometry, PlanOptions options = {});

// A GGUF's metadata held to a target's values key by key under its
// architecture's prefix, as planImages holds it: each mismatch, of a whole
// number, of a float up to its F32 rounding, or of an array `matches` refuses,
// is named, and finish() throws GgufError naming them all. Throws at once for
// a GGUF of another architecture.
class MetadataCheck final {
public:
  MetadataCheck(const GgufFile &file, std::string_view architecture);
  void expect(std::string_view key, uint64_t value);
  void expectFloat(std::string_view key, double value);
  void expectArray(std::string_view key, const std::function<bool(std::span<const double>)> &matches);
  // Names `text` among the mismatches.
  void mismatch(const std::string &text);
  void finish() const;

private:
  const GgufFile &file_;
  std::string prefix_;
  std::string mismatched_;
};

// One tensor of a GGUF and how its image holds it, for a family whose layer
// and head images planTargetImages lays out from a list of them, as
// planImages' families hold theirs: Norm, a vector of `rows` multipliers the
// kernels read as F32 (as stored, or 16-bit floats widened); Values, `rows`
// F32 values as stored; Quantized, a quantized tensor [rows, columns]
// repacked into planes; FloatTensor, a tensor [rows, columns] the float
// projection runs, F32 or BF16 rows as stored or another type's decoded to
// F32; SmallProjection, a projection [rows, columns] of fewer rows than a
// plane tile, its F32 or BF16 rows as stored or a quantized tensor repacked
// with zero rows to a whole tile; Router, a MoE router [rows, columns] as
// stored; RoutedExperts, the routed experts of the layer whose tensors' names
// begin with `name`, `rows` experts `columns` wide over `inputs` (the
// geometry's hiddenSize where 0), and their scales
// (ImageBuilder::expertScales); DraftExperts, the same with BF16 or F16
// experts as Q8_0 rows whatever --weights says, as a draft's weights load;
// FloatRows, a tensor [rows, columns] as F32 rows of any type; Bfloat16Rows,
// a tensor [rows, columns] as BF16 rows of any type; Embedding, the token
// table [vocabularySize, hiddenSize] as stored; Ones, `rows` F32 values of 1
// that no tensor holds, the weights a norm kernel takes for a norm without
// weights. A Values section may instead gather its values from rows of other
// tensors (`gathered`, each rows [first, first + count) of an F32 tensor, one
// after another), as a GGUF may keep a layer's vectors in rows of tensors
// that every layer's share; and a Quantized section its rows from rows of
// other quantized tensors, each part in its `order`, as a source may keep in
// two tensors what a kernel reads as one, their planes laid out as
// ImageBuilder::gatheredPlanes lays them out. A Quantized section's own
// tensor is read in `order`, and so are a Norm's multipliers, each a row, as
// the rows they scale are (the weights of a norm over a head whose rows a
// source stores in another order); a Norm's multipliers are written times
// `factor` (Conversion::ScaledNorm).
struct Section final {
  enum class Kind : uint8_t {
    Norm,
    Values,
    Quantized,
    FloatTensor,
    SmallProjection,
    Router,
    RoutedExperts,
    Ones,
    DraftExperts,
    FloatRows,
    Bfloat16Rows,
    Embedding
  };
  struct Rows final {
    std::string tensor;
    uint64_t first = 0;
    uint64_t count = 0;
    RowOrder order{};
  };
  Kind kind;
  std::string name;
  uint64_t rows = 0;
  uint64_t columns = 0;
  std::vector<Rows> gathered{};
  // A FloatTensor whose BF16 rows widen to F32: a message gate whose call
  // mixes BF16 and other formats, which the gates' kernels take in one.
  bool widened = false;
  RowOrder order{};
  double factor = 1.0;
  uint64_t inputs = 0;
};

// The images of a target whose family lists its images' tensors: its
// `layerImages` layer images, each of the sections `layer` lists for it, the
// head's of `head`'s sections then output.weight, and the embedding's
// (token_embd.weight), laid out as planImages lays out its families' (the
// metadata is the family's to check: MetadataCheck). Throws GgufError naming
// every missing tensor, every tensor of a type this build cannot load and
// every tensor no section reads but those of `readApart`, which the family
// reads apart from its images (a table that only streams).
[[nodiscard]] std::vector<Image> planTargetImages(const GgufFile &file, const QwenTargetDimensions &geometry,
                                                  uint32_t layerImages, PlanOptions options,
                                                  const std::function<std::vector<Section>(uint32_t)> &layer,
                                                  const std::vector<Section> &head,
                                                  const std::vector<std::string> &readApart = {});

// An image of a family's sections apart from its target's (a draft's): its
// name, and the layer and type its record states.
struct SectionImage final {
  std::string name;
  uint32_t layer = 0;
  uint32_t type = 0;
  std::vector<Section> sections;
};

// The images `images` list, in order, from a GGUF that may hold tensors they
// do not read (a draft block beside its target's layers). Throws GgufError
// naming, after `what`, every missing tensor and every tensor of a type this
// build cannot load.
[[nodiscard]] std::vector<Image> planSectionImages(const GgufFile &file, const QwenTargetDimensions &geometry,
                                                   PlanOptions options, std::string_view what,
                                                   const std::vector<SectionImage> &images);

// Where the GGUF holds the rows of the tensor `name`, a table of `columns`
// values a row whose image copies its rows as stored (a family's
// table), for reading them from the file. Throws GgufError for a tensor of a
// type its image does not copy as stored, of another width or of a rotated
// GGUF.
[[nodiscard]] StreamedRows tableRows(const GgufFile &file, const std::string &name, uint64_t columns);

} // namespace splash::model::gguf

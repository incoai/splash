#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <span>
#include <string_view>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::ops {

// How selection classes a weight unit's quantized segments together (a
// projection or a gate/up pair; FormatClassifier):
// GridLookup when every segment's register-tile operands come from grid
// lookups (IQ3_XXS, the IQ2 formats, IQ1); GridLookupOrQ2K when every one is
// GridLookup or Q2_K, at least one Q2_K; otherwise FourBitsOrMore when every
// one has at least four bits per weight (quant_four_bits) or none is
// quantized; otherwise UnderFourBits.
enum class FormatClass : uint8_t { GridLookup, GridLookupOrQ2K, UnderFourBits, FourBitsOrMore };
inline constexpr size_t kFormatClasses = 4;

// Whether a format's weights come from grid lookups.
[[nodiscard]] constexpr bool gridLookup(uint32_t format) noexcept {
  switch (format) {
  case GGUF_FMT_IQ3XXS: case GGUF_FMT_IQ2XXS: case GGUF_FMT_IQ2XS: case GGUF_FMT_IQ2S:
  case GGUF_FMT_IQ1S: case GGUF_FMT_IQ1M: return true;
  default: return false;
  }
}

// Whether the matrix tile decodes a format's weights for next to nothing beside
// the matmul that runs on them, so that a plan stays on it where the prefill
// tile's threadgroups are few (MatrixLaw::lightFromThreadgroups): MLX's, Q4_K's
// and the other formats of at most four bits a weight without a grid lookup or
// a split code. Over the 27B's down projection (5120 x 17408) on a 32-core M5
// Max the prefill tile took 2-14% more time than the matrix tile in 12 of them
// at 192 rows and 1% less to 13% more at 384; in 18 others 19% less to 13% more
// and 25% less to 4% more.
[[nodiscard]] constexpr bool lightDecode(uint32_t format) noexcept {
  switch (format) {
  case GGUF_FMT_Q4K: case GGUF_FMT_IQ4XS: case GGUF_FMT_IQ4NL: case GGUF_FMT_Q40: case GGUF_FMT_Q41:
  case GGUF_FMT_MXFP4: case GGUF_FMT_Q20: case GGUF_FMT_PQ20:
  case GGUF_FMT_AF2G32: case GGUF_FMT_AF2G64: case GGUF_FMT_AF2G128:
  case GGUF_FMT_AF3G32: case GGUF_FMT_AF3G64: case GGUF_FMT_AF3G128:
  case GGUF_FMT_AF4G32: case GGUF_FMT_AF4G64: case GGUF_FMT_AF4G128:
  case GGUF_FMT_ZP4G32: case GGUF_FMT_ZP4G64: case GGUF_FMT_ZP4G128: return true;
  default: return false;
  }
}

// The FormatClass of the quantized segments' formats it is given.
class FormatClassifier final {
public:
  constexpr void add(uint32_t format) noexcept {
    grid_ &= gridLookup(format) || format == GGUF_FMT_Q2K;
    q2k_ |= format == GGUF_FMT_Q2K;
    fourBits_ &= quant_four_bits(format);
    any_ = true;
  }
  [[nodiscard]] constexpr FormatClass formatClass() const noexcept {
    if (any_ && grid_) return q2k_ ? FormatClass::GridLookupOrQ2K : FormatClass::GridLookup;
    return fourBits_ ? FormatClass::FourBitsOrMore : FormatClass::UnderFourBits;
  }

private:
  bool grid_ = true, q2k_ = false, fourBits_ = true, any_ = false;
};

struct ProjectionShape final {
  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  // Its quantized segments multiply the rotated input (InputRotation), which
  // takes LinearScratch::rotated.
  bool rotated = false;
  // The Apple9 register tile takes all its quantized segments
  // (quant_register_tensor); a projection with one it does not take stages
  // whatever its rows (Linear::storageRows, scratchSize).
  bool registerFormats = true;
  // The FormatClass of its quantized segments, whose RegisterBoundary row
  // bounds the register tile (Linear::storageRows).
  FormatClass formatClass = FormatClass::FourBitsOrMore;
  // Every quantized segment's weights decode for next to nothing (lightDecode),
  // which keeps its plans on the matrix tile for more rows (prefillTakes); a
  // shape that names no formats bounds the plans of the most rows.
  bool lightDecode = true;
  // The bits per weight its quantized segments store together, its float
  // ones aside, in sixteenths, rounded down; 0 where it has none or they are
  // unknown, which Apple10's staged split law takes for the most a format
  // stores as it weighs a split's partials against the weights. The bits,
  // with the wave law from 4.5, decide whether a plan of one table tile of
  // rows runs the 16-row tile, never at 0 (KernelSelection.cpp).
  uint32_t weightBits16 = 0;
  // The int8 prefill tile takes all its quantized segments
  // (quant_prefill_int8_format), of which it has one at least; a shape that
  // names no formats bounds a projection the tile takes
  // (Linear::scratchSize).
  bool prefillInt8Formats = true;
  // The int8 decode tiles take all its quantized segments' formats
  // (quant_decode_int8_format), of which it has one at least: rotated, a
  // decode plan may run them (UnitFormats::decodeInt8Takes).
  bool decodeInt8Formats = false;
  // The output columns its plans are selected for, those of one of the
  // tensors side by side it holds (Projection::sideBySide) or of the view it
  // is planned as (Projection::plannedAs); 0 for its own.
  uint32_t planOutputs = 0;
  // The values of a row of its LoRA update's t = A x (ProjectionLora::values);
  // zero when no adapter applies.
  uint32_t loraValues = 0;
  // The vocabulary head can receive an update in place in its FP32 output.
  bool float32Output = false;
  // Its quantized segments are oQh tensors (QuantizedSegment::Layout::Trellis),
  // whose input rotation covers blocks of rotationBlock inputs.
  bool trellis = false;
  uint32_t rotationBlock = 0;
  // The load-time plan reserves int8 rows before the Q4_K headers are available.
  bool q4kCandidate = false;
  // Muse Glimmer's Q2_K: the int8 prefill tile also takes 16-input code sums (LinearConfig::int8Sixteens).
  bool prefillInt8Sixteens = false;
  // Its segments take Muse Glimmer's K-quant walk (GlimmerKQuant), whose formats the stock plans run on bf16.
  bool glimmerKQuant = false;
  // Its segments take Muse Glimmer's lossy decode pass (GlimmerLossy), whose int8 prefill plans take its scratch
  // (LinearConfig::int8Lossy).
  bool prefillInt8Lossy = false;
  // Its int8 prefill computes other values than the stock plans: on the uniform Q4_K tile or the K-quant walk. The
  // persistent caches' namespace names it (int8PrefillValues).
  [[nodiscard]] bool int8Walk() const noexcept { return q4kCandidate || glimmerKQuant; }
  auto operator<=>(const ProjectionShape &) const = default;
};

// What the int8 prefill of a model's projections `shapes` computes where it runs (`int8Prefill`: int8 activations on a
// device that takes the int8 prefill tile), as the persistent caches' namespace names it
// (engine::RuntimeCacheIdentity::int8Prefill): the stock plans' values (none); Glimmer's exact int8 walks'
// (ProjectionShape::int8Walk) or INT8 attention weights' (`int8Attention`), "q4k-int8"; or, where a projection rounds
// its weights to 8 bits (ProjectionShape::prefillInt8Lossy), "q4k-int8 lossy", values neither of the others computes.
[[nodiscard]] inline std::string_view int8PrefillValues(bool int8Prefill, std::span<const ProjectionShape> shapes,
                                                        bool int8Attention) noexcept {
  if (!int8Prefill) return {};
  if (std::ranges::any_of(shapes, &ProjectionShape::prefillInt8Lossy)) return "q4k-int8 lossy";
  return int8Attention || std::ranges::any_of(shapes, &ProjectionShape::int8Walk) ? "q4k-int8" : "";
}

// Prism ML's input rotation (metal/abi/Gguf.h, GGUF_ROTATION_BLOCK): a block
// projection whose weights were stored for rotated inputs multiplies H (D x)
// of its input x in its quantized segments, its float segments x itself; a
// token table stored rotated gathers its rows as D (H r). D is one int8 sign
// per input. An oQh projection's (Projection with trellis segments) rotates
// blocks of `block` inputs, the largest power of two dividing K up to
// TRELLIS_ROTATION_MAX, and reads D as bits: its segments' first K / 32 sign
// words, which they share.
struct InputRotation final {
  metal::MetalBuffer signs;
  uint32_t block = GGUF_ROTATION_BLOCK;
  bool bits = false;
  [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(signs); }
};

// The element type a projection writes: bf16, or fp32 for the vocabulary
// head's logits and a float segment's router scores.
enum class FloatOutput : uint8_t { BFloat16, Float32 };
[[nodiscard]] constexpr uint64_t elementBytes(FloatOutput type) noexcept {
  return type == FloatOutput::Float32 ? sizeof(float) : sizeof(uint16_t);
}

// A prepared tensor occupying a projection's output columns
// [columnOffset, columnOffset + outputSize), in one of three layouts. Planes:
// repacked planes in the GGUF_FMT_* format formatId (metal/abi/QuantFormat.h),
// which the block tiles read. Rows: the tensor's rows as stored, a row of
// inputSize values per output column in plane0, which the float projection
// multiplies unrounded in fp32 (kernels/shared/gguf_float.metal): F32 values
// (formatId kFloat32, which no GGUF_FMT_* format names) or BF16 values
// (GGUF_FMT_BF16), as a GGUF keeps a tensor unquantized, or a quantized
// format's native blocks, each value the fp32 its decode gives, as the token
// gather decodes it. A segment of rows is a float segment (isFloat); the MoE
// router is one, in the format its checkpoint holds it. Trellis keeps packed
// FITQ tiles, sign bits and row scales. The source container is not part of it.
struct QuantizedSegment final {
  // The formatId of F32 rows.
  static constexpr uint32_t kFloat32 = 0xffffffff;
  enum class Layout : uint8_t { Planes, Rows, Trellis };

  // FITQ tiles stay packed. Each matrix has its own input and output signs
  // and a scale per output row. Expert matrices are concatenated by plane.
  [[nodiscard]] static QuantizedSegment trellis(uint32_t code, uint32_t rotIn, uint32_t rotOut,
                                                uint32_t outputSize, uint32_t inputSize, metal::MetalBuffer words,
                                                metal::MetalBuffer signs, metal::MetalBuffer scales);

  [[nodiscard]] static QuantizedSegment planes(uint32_t formatId, uint32_t outputSize, uint32_t inputSize,
                                               metal::MetalBuffer plane0, metal::MetalBuffer plane1,
                                               metal::MetalBuffer meta);
  // Rows of F32 or BF16 values or of a quantized format's native blocks,
  // whole ones each (rowBytes); throws for F16 and any other formatId.
  [[nodiscard]] static QuantizedSegment rows(uint32_t formatId, uint32_t outputSize, uint32_t inputSize,
                                             metal::MetalBuffer rows);
  // Rows of F32 values.
  [[nodiscard]] static QuantizedSegment floats(uint32_t outputSize, uint32_t inputSize, metal::MetalBuffer values) {
    return rows(kFloat32, outputSize, inputSize, std::move(values));
  }
  // The bytes of a row of `inputSize` values in formatId's rows; 0 for a
  // formatId that has none, or a row of a partial native block.
  [[nodiscard]] static uint64_t rowBytes(uint32_t formatId, uint32_t inputSize) noexcept;

  metal::MetalBuffer plane0;
  metal::MetalBuffer plane1;
  metal::MetalBuffer meta;
  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  uint32_t columnOffset = 0;
  uint32_t formatId = kFloat32;
  Layout layout = Layout::Rows;
  uint32_t trellisCode = 0, rotIn = 0, rotOut = 0;
  // A Q4_K projection with one pair of F32 coefficients per block keeps
  // Q4_K's plans and reductions. Only the kernels and metadata stride differ.
  bool uniformQ4K = false;
  [[nodiscard]] uint32_t kernelFormat() const noexcept { return uniformQ4K ? GGUF_FMT_Q4K_UNIFORM : formatId; }
  [[nodiscard]] uint32_t metaBytes() const noexcept { return uniformQ4K ? 8u : format().meta_bytes; }

  [[nodiscard]] bool isTrellis() const noexcept { return layout == Layout::Trellis; }

  [[nodiscard]] bool isFloat() const noexcept { return layout == Layout::Rows; }
  // Rows of a quantized format, which the float projection decodes.
  [[nodiscard]] bool quantizedRows() const noexcept {
    return isFloat() && formatId != kFloat32 && formatId != GGUF_FMT_BF16;
  }
  // The plane geometry or native block of a GGUF_FMT_* format.
  [[nodiscard]] const QuantFormat &format() const noexcept { return kQuantFormats[formatId]; }
  // The kernel name suffix of its format: its kQuantFormats name, "f32" for
  // F32 rows.
  [[nodiscard]] const char *name() const noexcept;
  // The buffer bound in plane1's slot: a format without a second plane binds
  // its meta plane there, which its kernels never read as plane1.
  [[nodiscard]] const metal::MetalBuffer &plane1Slot() const noexcept { return plane1 ? plane1 : meta; }
};

struct BlockWeights final {
  std::vector<QuantizedSegment> segments;
};

// A LoRA adapter's update of a projection: a segment's output columns add
// B (A x) of the projection's input x, with the module's scale folded
// into the packed factors. `a` holds consecutive bf16 rows of shape
// [slots * rank][inputSize] so one dispatch computes every t = A x.
// Segments viewing the same tensor share a slot. The storage rank covers
// the largest slot of this projection, padded with
// zeros to whole GGUF_STAGED_STEP tiles. Without an update the rank is 0.
struct ProjectionLora final {
  struct Segment final {
    // bf16 rows [the segment's outputSize][rank]; none: no update.
    metal::MetalBuffer b;
    uint32_t slot = 0;
  };
  uint32_t rank = 0;
  uint32_t slots = 0;
  QuantizedSegment a;
  // One per segment of the projection.
  std::vector<Segment> segments;
  [[nodiscard]] explicit operator bool() const noexcept { return rank != 0; }
  // The values of a row of t.
  [[nodiscard]] uint32_t values() const noexcept { return slots * rank; }
};

// Each Q4_K header has eight 6-bit scales and minima. A projection with one pair
// repeated in every block can use four affine groups of 64 per block, exactly.
[[nodiscard]] bool uniformQ4KHeaders(std::span<const uint8_t> headers) noexcept;

// Muse Glimmer 1.5's own int8 prefill walks (Projection::enableGlimmerFormats): Q8_0 on packed codes, af4g64
// on vector loads, beside af5g64 in a mixed QKV in one pass, and Q4_K, IQ3_S and IQ3_XXS decoded to int8 codes in
// registers (kernels/common/glimmer_int8.h), and Q3_K, Q4_0, Q4_1, Q5_0 and IQ2_XXS likewise.
// GlimmerLossy: the formats of glimmerLossyFormat on the int8 tile through a decode pass a chunk that rounds their
// weights to 8 bits a 64-input group (kernels/common/glimmer_lossy.h), alone or beside Q8_0 and the K-quant walk's
// formats in a mixed projection; the loaders take it unless opted out (Int8Prefill).
enum GlimmerFormat : uint32_t { GlimmerQ80 = 1, GlimmerAffine = 2, GlimmerKQuant = 4, GlimmerLossy = 8 };
// The order of the int8 codes in a projection's scratch (ops::LinearInput::Int8): the stock tiles', the packed
// tiles of Glimmer's Q8_0 and K-quant walks (gguf_prefill_int8_quantize_packed), the nibble-order tiles
// with their 32-input code sums of its Q4_K walk (gguf_prefill_int8_quantize_nibble), or the packed tiles with
// their 16-input code sums of its Q2_K walk (gguf_prefill_int8_quantize_sixteens, LinearConfig::int8Sixteens).
enum class Int8Order : uint8_t { Stock, Packed, Nibble, Sixteens };
// Whether Glimmer's register-decoding walk takes `formatId` (GlimmerKQuant), and the order of the codes it reads:
// the 4-bit linear formats their planes' nibble order.
[[nodiscard]] constexpr bool glimmerKQuantFormat(uint32_t formatId) noexcept {
  return formatId == GGUF_FMT_Q4K || formatId == GGUF_FMT_IQ3S || formatId == GGUF_FMT_IQ3XXS ||
         formatId == GGUF_FMT_Q40 || formatId == GGUF_FMT_Q41 || formatId == GGUF_FMT_Q50 ||
         formatId == GGUF_FMT_IQ2XXS || formatId == GGUF_FMT_Q3K || formatId == GGUF_FMT_Q2K;
}
// Whether the lossy decode pass takes `formatId` (GlimmerLossy): Glimmer's formats with no exact int8 walk that gains.
[[nodiscard]] constexpr bool glimmerLossyFormat(uint32_t formatId) noexcept {
  return formatId == GGUF_FMT_Q6K || formatId == GGUF_FMT_NVFP4 || formatId == GGUF_FMT_IQ2XS ||
         formatId == GGUF_FMT_IQ2S || formatId == GGUF_FMT_IQ1M || formatId == GGUF_FMT_Q5K ||
         formatId == GGUF_FMT_Q51 || formatId == GGUF_FMT_IQ4NL || formatId == GGUF_FMT_IQ4XS ||
         formatId == GGUF_FMT_MXFP4 || formatId == GGUF_FMT_IQ1S;
}
[[nodiscard]] constexpr bool glimmerNibbleFormat(uint32_t formatId) noexcept {
  return formatId == GGUF_FMT_Q4K || formatId == GGUF_FMT_Q40 || formatId == GGUF_FMT_Q41 || formatId == GGUF_FMT_Q50;
}

// A projection of outputSize x inputSize. Its segments tile its leading
// output columns in order: each takes every input and starts where the
// previous one ends; the columns past the last are padding. A view of some of
// its segments (segmentView) keeps their columns. A default value holds no
// segments, which a reader replaces.
class Projection final {
public:
  Projection() = default;
  Projection(uint32_t output, uint32_t input, BlockWeights weights)
      : outputSize(output), inputSize(input), weights_(std::move(weights)) {
    if (weights_.segments.empty()) throw std::invalid_argument("block projection has no segments");
    uint32_t covered = 0;
    for (const QuantizedSegment &s : weights_.segments) {
      if (s.inputSize != input || s.columnOffset != covered || !s.outputSize || s.outputSize > output - covered)
        throw std::invalid_argument("block segments do not tile the projection");
      if (!s.isFloat() && s.isTrellis() != weights_.segments.front().isTrellis())
        throw std::invalid_argument("a projection cannot mix trellis and GGUF planes");
      covered += s.outputSize;
    }
    if (!isTrellis()) return;
    // oQh segments of one input share its rotation: the block and the input
    // sign words their planes 1 begin with, which the first segment's lends.
    const QuantizedSegment &first = weights_.segments.front();
    for (const QuantizedSegment &s : weights_.segments) {
      if (s.isFloat()) continue;
      if (s.rotIn != first.rotIn)
        throw std::invalid_argument("trellis segments of one projection take one input rotation");
      const void *a = first.plane1.contents(), *b = s.plane1.contents();
      if (a && b && std::memcmp(a, b, input / 8) != 0)
        throw std::invalid_argument("trellis segments of one projection take the same input signs");
    }
    rotation = {first.plane1, first.rotIn, true};
  }

  [[nodiscard]] const BlockWeights &blocks() const noexcept { return weights_; }
  [[nodiscard]] bool isTrellis() const noexcept {
    return !weights_.segments.empty() && weights_.segments.front().isTrellis();
  }
  // Only the Glimmer loader opts in. Planning reserves the codes and scales
  // by format. Execution additionally requires verification of every header.
  void enableQ4KPrefill() noexcept;
  // The loaders opt in (Int8Prefill): a projection of Q8_0 alone, of af4g64 and af5g64 alone, or of the K-quant
  // walk's formats alone (GlimmerFormat, glimmerKQuantFormat); with `lossy`, also glimmerLossyFormat's formats over
  // whole 256-input superblocks, alone or beside Q8_0 and the K-quant walk's. With `mixed`, also Q8_0 beside the
  // K-quant walk's formats alone, and either beside float segments, which run apart: Qwen3.8's GDN input projection,
  // whose alpha and beta are Q8_0 beside Q4_K or floats, and Inkling-2's query projection with its sinks.
  void enableGlimmerFormats(bool lossy = false, bool mixed = false) noexcept;
  // Takes the walks of `other`, which holds these segments and maybe float ones beside them.
  void takeInt8Walks(const Projection &other) noexcept {
    glimmerFormats_ = other.glimmerFormats_;
    q4kCandidate_ = other.q4kCandidate_;
    uniformQ4K_ = other.uniformQ4K_;
  }
  [[nodiscard]] uint32_t glimmerFormats() const noexcept { return rotation ? 0 : glimmerFormats_; }
  [[nodiscard]] bool packedInt8() const noexcept { return glimmerFormats() & GlimmerQ80; }
  // Whether the int8 prefill tile runs this projection's segments of `kernelFormat` (QuantizedSegment::kernelFormat)
  // on Glimmer's register-decoding walk: its Q4_K only where not uniform (q4kPrefill keeps the affine schedule), and
  // never compacted Q4_K (GGUF_FMT_Q4K_UNIFORM), whose blocks hold no headers.
  [[nodiscard]] bool glimmerKQuant(uint32_t kernelFormat) const noexcept {
    return (glimmerFormats() & GlimmerKQuant) && glimmerKQuantFormat(kernelFormat) &&
           !(kernelFormat == GGUF_FMT_Q4K && q4kPrefill());
  }
  // Whether the int8 prefill tile runs this projection's segments of `kernelFormat` through Glimmer's lossy decode
  // pass (GlimmerLossy), and whether any segment does.
  [[nodiscard]] bool glimmerLossy(uint32_t kernelFormat) const noexcept {
    return (glimmerFormats() & GlimmerLossy) && glimmerLossyFormat(kernelFormat);
  }
  [[nodiscard]] bool glimmerLossySegments() const noexcept {
    return std::ranges::any_of(weights_.segments,
                               [this](const QuantizedSegment &s) { return glimmerLossy(s.kernelFormat()); });
  }
  // The order of the codes the int8 prefill tile's dispatch of `kernelFormat` segments reads, and that of its last
  // dispatch, which a next plan over the same rows finds in the scratch.
  [[nodiscard]] Int8Order int8Order(uint32_t formatId) const noexcept {
    if (glimmerLossy(formatId)) return Int8Order::Packed;
    if (glimmerKQuant(formatId))
      return glimmerNibbleFormat(formatId)  ? Int8Order::Nibble
             : formatId == GGUF_FMT_Q2K     ? Int8Order::Sixteens
                                            : Int8Order::Packed;
    return formatId == GGUF_FMT_Q80 && packedInt8() ? Int8Order::Packed : Int8Order::Stock;
  }
  [[nodiscard]] Int8Order int8Order() const noexcept;
  // Whether a segment takes Glimmer's Q2_K walk, whose plans take 16-input code sums (LinearConfig::int8Sixteens).
  [[nodiscard]] bool glimmerKQuantSixteens() const noexcept {
    return std::ranges::any_of(weights_.segments, [this](const QuantizedSegment &s) {
      return int8Order(s.kernelFormat()) == Int8Order::Sixteens;
    });
  }
  [[nodiscard]] bool q4kPrefill() const noexcept { return uniformQ4K_ && !rotation; }
  [[nodiscard]] bool q4kCandidate() const noexcept { return q4kCandidate_; }

  [[nodiscard]] ProjectionShape shape() const noexcept {
    if (isTrellis()) {
      // Bits per weight in sixteenths: a code's words per 256-weight tile, times two.
      uint32_t bits16 = 0;
      for (const QuantizedSegment &s : weights_.segments) bits16 = std::max(bits16, 2 * s.trellisCode);
      return {.outputSize = outputSize, .inputSize = inputSize, .rotated = true, .registerFormats = false,
              .weightBits16 = bits16, .prefillInt8Formats = false, .planOutputs = planOutputs_,
              .float32Output = destination == FloatOutput::Float32, .trellis = true,
              .rotationBlock = rotation.block};
    }
    bool registerFormats = true, prefillInt8Formats = true, decodeInt8Formats = true, light = true;
    FormatClassifier classes;
    // The quantized segments' weights and the bytes of their native blocks.
    uint64_t weights = 0, bytes = 0;
    for (const QuantizedSegment &s : weights_.segments) {
      registerFormats &= s.isFloat() || quant_register_tensor(s.formatId, s.inputSize);
      if (s.isFloat()) continue;
      prefillInt8Formats &= quant_prefill_int8_format(s.formatId);
      decodeInt8Formats &= quant_decode_int8_format(s.formatId);
      classes.add(s.formatId);
      light &= lightDecode(s.formatId);
      const uint64_t n = uint64_t{s.outputSize} * s.inputSize;
      weights += n;
      bytes += n * s.format().block_bytes / s.format().block_elements;
    }
    return {outputSize,
            inputSize,
            static_cast<bool>(rotation),
            registerFormats,
            classes.formatClass(),
            light,
            weights ? uint32_t(128 * bytes / weights) : 0,
            weights && (prefillInt8Formats || q4kCandidate_ || (glimmerFormats() & (GlimmerKQuant | GlimmerLossy))),
            weights && decodeInt8Formats,
            planOutputs_,
            lora.values(),
            destination == FloatOutput::Float32,
            false, 0, q4kCandidate_, glimmerKQuantSixteens(), (glimmerFormats() & GlimmerKQuant) != 0,
            glimmerLossySegments()};
  }

  // Two or three projections of one input, each one unrotated tensor of one
  // shape and format, as one projection of their outputs side by side in
  // order, whose plans are those of one of them alone (planOutputs,
  // Linear::plan): every tile runs a fused projection's segments at one
  // configuration, each the bits of its own projection's on it
  // (gguf-projection), so each segment computes the bits of its tensor's own
  // plan, in one dispatch where the tiles fuse them. None for tensors of
  // other shapes or formats. Inkling-2-Mini's key and value projections of
  // one row run so (Inkling2LoopTarget).
  [[nodiscard]] static std::optional<Projection> sideBySide(std::span<const Projection *const> projections);
  // The output columns its plans are selected for: one tensor's of a
  // projection side by side, a wider view's of one planned as it, 0 for its
  // own.
  [[nodiscard]] uint32_t planOutputs() const noexcept { return planOutputs_; }
  // The projection planned as one of `columns` output columns (planOutputs):
  // a view of no more of a tensor's rows planned as a wider view of them
  // takes that view's configuration and storage rows on every device, and so
  // never more scratch than it (DFlashDraft's vocabularies). Throws for a
  // view of more rows than `columns`, which could take more.
  [[nodiscard]] Projection plannedAs(uint32_t columns) const {
    if (outputSize > columns)
      throw std::invalid_argument("a projection is planned as one of fewer output columns than its own");
    Projection result = *this;
    result.planOutputs_ = columns;
    return result;
  }

  // Rows [first, first + count) of a projection's weights.
  struct RowRange final {
    uint32_t first = 0;
    uint32_t count = 0;
  };
  // Views of a projection of one tensor (Linear.cpp): over the rows of
  // `ranges`, whole QUANT_TILE_ROWS tiles of them (an empty range holds
  // none), which become its output columns in order and multiply its input,
  // rotation and destination as it does; or, of an unrotated quantized
  // tensor, over the leading `inputs` inputs of each of its rows, whole quant
  // groups and meta units, which reads its planes as they are (planeInputs()).
  // A view of rows keeps the tensor's LoRA update over its rows; a view of
  // leading inputs has none, its caller adding the update's share of the
  // inputs it leaves out as well.
  [[nodiscard]] Projection rows(const metal::MetalBackend &backend, std::initializer_list<RowRange> ranges) const;
  [[nodiscard]] Projection leadingInputs(uint32_t inputs) const;
  // A view of its segments [first, first + count), past its last one those it
  // has, each at its own output columns of the projection's outputSize, the
  // columns of its other segments those of none: the segments one fused
  // dispatch runs of a projection of more than it takes (Linear.cpp). It
  // multiplies its input, rotation and destination as the projection does,
  // and holds no LoRA update, which Linear adds over the whole projection.
  [[nodiscard]] Projection segmentView(size_t first, size_t count) const;
  // Whether the view of leading inputs takes it: its own planes, not a view,
  // of one unrotated quantized tensor.
  [[nodiscard]] bool takesPlaneViews() const noexcept;
  // The inputs each row of the weight planes holds when the projection reads
  // only their first inputSize, a view of leadingInputs(); zero for
  // inputSize. Only the prefill residual tiles of quantized weights take such
  // a view, whose kernels read the planes' stride (Linear::add).
  [[nodiscard]] uint32_t planeInputs() const noexcept { return planeInputs_; }

  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  // fp32 only for plain decode plans (Linear::plan), which keep the tile of
  // the bf16 plan.
  FloatOutput destination = FloatOutput::BFloat16;
  InputRotation rotation;
  // Keep a decode projection on the matrix tile across row groups where
  // switching its reduction order changes the keys and values it stores.
  bool keepDecodeMatrix = false;
  // The projection's LoRA update, which Linear adds wherever it runs the
  // projection; a loader attaches it (one ProjectionLora::Segment per
  // segment).
  ProjectionLora lora;

private:
  BlockWeights weights_;
  uint32_t glimmerFormats_ = 0;
  bool q4kCandidate_ = false, uniformQ4K_ = false;
  uint32_t planeInputs_ = 0;
  uint32_t planOutputs_ = 0;
};

// A token table's rows as stored, gathered, never multiplied (Embedding.cpp):
// whole native blocks of a GGUF format (metal/abi/QuantFormat.h), or BF16 or
// F16 values at any width (quant_stored_row_bytes), which a GGUF or a
// safetensors checkpoint may keep unquantized. A default value holds no rows,
// which a reader replaces.
struct StoredRows final {
  StoredRows() = default;
  // Rows of a GGUF_FMT_*; throws for any other formatId.
  StoredRows(metal::MetalBuffer rows, uint32_t formatId);
  metal::MetalBuffer rows;
  uint32_t formatId = 0;
  // Its format's native block and kernel name suffix.
  [[nodiscard]] const QuantFormat &format() const noexcept;
};

// A token table of outputSize rows of inputSize values, which Embedding
// gathers. It is intentionally a separate type: no table may be bound as a
// projection.
class EmbeddingWeights final {
public:
  EmbeddingWeights() = default;
  EmbeddingWeights(uint32_t output, uint32_t input, StoredRows rows)
      : outputSize(output), inputSize(input), rows_(std::move(rows)) {}

  [[nodiscard]] const StoredRows &rows() const noexcept { return rows_; }

  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  // Rows stored rotated, gathered as D (H r) (InputRotation).
  InputRotation rotation;

private:
  StoredRows rows_;
};

} // namespace splash::ops

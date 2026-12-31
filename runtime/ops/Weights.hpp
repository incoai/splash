#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/Exl3.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace splash::ops {

// The table tiles of 8 rows that fit the register tile.
inline constexpr uint32_t kRegisterTableTiles = 4;

[[nodiscard]] constexpr bool gridLookup(uint32_t format) noexcept {
  switch (format) {
  case GGUF_FMT_IQ3XXS: case GGUF_FMT_IQ2XXS: case GGUF_FMT_IQ2XS: case GGUF_FMT_IQ2S:
  case GGUF_FMT_IQ1S: case GGUF_FMT_IQ1M: return true;
  default: return false;
  }
}

// The most table tiles at which the register tile is faster than the staged tile.
[[nodiscard]] constexpr uint32_t registerTiles(uint32_t format) noexcept {
  return gridLookup(format) ? 0 : format == GGUF_FMT_Q2K ? 1 : kRegisterTableTiles;
}

// Whether decoding costs next to nothing beside the matmul, so that few prefill threadgroups are not worth it.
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

// What selection reads of a unit's quantized segments, all together. The defaults stand for unknown formats.
struct SegmentFormats final {
  bool lightDecode = true;
  bool registerTakes = true;
  uint32_t registerTiles = kRegisterTableTiles;  // the most of any segment's
  bool decodeInt8Takes = false;
  // The fewest inputs one scale covers on the int8 prefill tile; 0 for none or if the tile does not take a segment.
  uint32_t prefillInt8Inputs = 0;
  // The most that one of any segment covers, where segments take the tile apart (Projection::int8BySegment).
  uint32_t segmentInt8Inputs = 0;
  bool prefillLookups = false;  // the int8 prefill tile looks up the codes of one at least
  bool matrixInt8Takes = false, int8Teams = false;
  bool split = false;           // a vocabulary head's split planes
  // Bits per weight in sixteenths, a pair's mean; 0 if unknown, which counts as the most a format stores.
  uint32_t weightBits16 = 0;
  auto operator<=>(const SegmentFormats &) const = default;
};
class Projection;
[[nodiscard]] SegmentFormats segmentFormats(std::span<const Projection *const> projections) noexcept;

struct ProjectionShape final {
  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  // The quantized segments multiply the rotated input, which needs LinearScratch::rotated.
  bool rotated = false;
  // A shape without formats must bound a projection the int8 prefill tile takes.
  SegmentFormats formats{.prefillInt8Inputs = 64, .matrixInt8Takes = true};
  // The output columns its plans are selected for, when not its own; 0 otherwise.
  uint32_t planOutputs = 0;
  // The values of a row of its LoRA update's t = A x; 0 without an adapter.
  uint32_t loraValues = 0;
  // The vocabulary head can receive an update in place in its FP32 output.
  bool float32Output = false;
  // oQh segments, whose input rotation covers blocks of rotationBlock inputs.
  bool trellis = false;
  uint32_t rotationBlock = 0;
  // EXL3 trellis segments (two-sided block-128 Hadamard, per-segment suh/svh).
  bool exl3 = false;
  auto operator<=>(const ProjectionShape &) const = default;
};

// Weights stored for rotated inputs multiply H (D x); a token table stored rotated gathers D (H r).
// D is one int8 sign per input, or for oQh segments (`bits`) one bit per input. Float segments read x itself.
struct InputRotation final {
  metal::MetalBuffer signs;
  uint32_t block = GGUF_ROTATION_BLOCK;
  bool bits = false;
  [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(signs); }
};

// fp32 is for the vocabulary head's logits and the router's scores.
enum class FloatOutput : uint8_t { BFloat16, Float32 };
[[nodiscard]] constexpr uint64_t elementBytes(FloatOutput type) noexcept {
  return type == FloatOutput::Float32 ? sizeof(float) : sizeof(uint16_t);
}

// A prepared tensor at output columns [columnOffset, columnOffset + outputSize). Planes: repacked GGUF planes.
// Rows: values or native blocks as stored, multiplied in fp32 (a "float" segment). Trellis: packed FITQ tiles.
struct QuantizedSegment final {
  // The formatId of F32 rows; no GGUF_FMT_* has this value.
  static constexpr uint32_t kFloat32 = 0xffffffff;
  enum class Layout : uint8_t { Planes, Rows, Trellis, Exl3 };

  // Each matrix has its own signs and scales; expert matrices are concatenated by plane.
  [[nodiscard]] static QuantizedSegment trellis(uint32_t code, uint32_t rotIn, uint32_t rotOut,
                                                uint32_t outputSize, uint32_t inputSize, metal::MetalBuffer words,
                                                metal::MetalBuffer signs, metal::MetalBuffer scales);
  // EXL3 matrix (or stacked expert matrices): plane0=trellis [K/16,N/16,n], plane1=suh [K] fp16, meta=svh [N] fp16.
  [[nodiscard]] static QuantizedSegment exl3(uint32_t codebook, uint32_t halfwords, uint32_t outputSize,
                                             uint32_t inputSize, metal::MetalBuffer trellis, metal::MetalBuffer suh,
                                             metal::MetalBuffer svh);

  [[nodiscard]] static QuantizedSegment planes(uint32_t formatId, uint32_t outputSize, uint32_t inputSize,
                                               metal::MetalBuffer plane0, metal::MetalBuffer plane1,
                                               metal::MetalBuffer meta);
  // F32 or BF16 values, or whole native blocks of a quantized format; throws for any other formatId.
  [[nodiscard]] static QuantizedSegment rows(uint32_t formatId, uint32_t outputSize, uint32_t inputSize,
                                             metal::MetalBuffer rows);
  [[nodiscard]] static QuantizedSegment floats(uint32_t outputSize, uint32_t inputSize, metal::MetalBuffer values) {
    return rows(kFloat32, outputSize, inputSize, std::move(values));
  }
  // 0 for a formatId without rows, or for a partial native block.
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
  uint32_t exl3Codebook = Exl3Mul1;
  // Uniform: one coefficient pair a Q4_K block; plans and reductions stay Q4_K's. Split: a head's split planes, or
  // (Leading) the first of them read alone.
  enum class Codes : uint32_t {
    Whole = 0, Uniform = GGUF_FMT_Q4K_UNIFORM, Split = GGUF_FMT_SPLIT, Leading = GGUF_FMT_LEADING
  };
  Codes codes = Codes::Whole;
  // Of split planes: fp32 [outputSize], as gguf_split_norms writes them.
  metal::MetalBuffer norms{};
  [[nodiscard]] uint32_t kernelFormat() const noexcept { return formatId + uint32_t(codes); }

  [[nodiscard]] bool isTrellis() const noexcept { return layout == Layout::Trellis; }
  [[nodiscard]] bool isExl3() const noexcept { return layout == Layout::Exl3; }

  [[nodiscard]] bool isFloat() const noexcept { return layout == Layout::Rows; }
  // Rows of a quantized format, which the float projection decodes.
  [[nodiscard]] bool quantizedRows() const noexcept {
    return isFloat() && formatId != kFloat32 && formatId != GGUF_FMT_BF16;
  }
  // Only valid for a GGUF_FMT_* format.
  [[nodiscard]] QuantFormat format() const noexcept { return quant_planes(kernelFormat()); }
  // The kernel name suffix of its format.
  [[nodiscard]] std::string name() const;
  // A format without a second plane binds its meta plane there; its kernels never read it as plane1.
  [[nodiscard]] const metal::MetalBuffer &plane1Slot() const noexcept { return plane1 ? plane1 : meta; }
};

struct BlockWeights final {
  std::vector<QuantizedSegment> segments;
};

// A LoRA update: a segment's columns add B (A x), the module's scale folded into the factors. `a` is
// [slots * rank][inputSize]; the rank covers the largest slot, padded with zeros to whole GGUF_STAGED_STEP tiles.
struct ProjectionLora final {
  struct Segment final {
    // bf16 rows [the segment's outputSize][rank]; empty for no update.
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

// Segments tile the leading output columns in order; columns past the last are padding.
class Projection final {
public:
  Projection() = default;
  Projection(uint32_t output, uint32_t input, BlockWeights weights)
      : outputSize(output), inputSize(input), weights_(std::move(weights)) {
    if (weights_.segments.empty()) throw std::invalid_argument("block projection has no segments");
    uint32_t covered = 0;
    std::optional<QuantizedSegment::Layout> quantLayout;
    for (const QuantizedSegment &s : weights_.segments) {
      if (s.inputSize != input || s.columnOffset != covered || !s.outputSize || s.outputSize > output - covered)
        throw std::invalid_argument("block segments do not tile the projection");
      if (!s.isFloat()) {
        if (!quantLayout) quantLayout = s.layout;
        else if (*quantLayout != s.layout)
          throw std::invalid_argument("a projection cannot mix quantized layouts");
      }
      covered += s.outputSize;
    }
    if (!isTrellis()) return;
    // The segments share one rotation, so all must have the first one's block and input sign words.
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
  [[nodiscard]] bool isExl3() const noexcept {
    return std::ranges::any_of(weights_.segments, &QuantizedSegment::isExl3);
  }
  [[nodiscard]] ProjectionShape shape() const noexcept {
    if (isTrellis()) {
      // Bits per weight in sixteenths: a code's words per 256-weight tile, times two.
      uint32_t bits16 = 0;
      for (const QuantizedSegment &s : weights_.segments) bits16 = std::max(bits16, 2 * s.trellisCode);
      return {.outputSize = outputSize, .inputSize = inputSize, .rotated = true,
              .formats = {.registerTakes = false, .weightBits16 = bits16}, .planOutputs = planOutputs_,
              .float32Output = destination == FloatOutput::Float32, .trellis = true,
              .rotationBlock = rotation.block};
    }
    if (isExl3()) {
      // Rate n halfwords per 256-weight tile = n/16 bpw -> n sixteenths of a bit per weight.
      uint32_t bits16 = 0;
      for (const QuantizedSegment &s : weights_.segments)
        if (s.isExl3()) bits16 = std::max(bits16, s.trellisCode);
      return {.outputSize = outputSize, .inputSize = inputSize, .rotated = true,
              .formats = {.registerTakes = false, .weightBits16 = bits16}, .planOutputs = planOutputs_,
              .float32Output = destination == FloatOutput::Float32, .exl3 = true};
    }
    const Projection *self = this;
    return {.outputSize = outputSize, .inputSize = inputSize, .rotated = static_cast<bool>(rotation),
            .formats = segmentFormats(std::span(&self, 1)), .planOutputs = planOutputs_,
            .loraValues = lora.values(), .float32Output = destination == FloatOutput::Float32};
  }

  // Projections of one input as one projection of their outputs side by side, planned as one of them alone, so that
  // each segment computes the bits of its own plan. None unless all are one unrotated tensor of one shape and format.
  [[nodiscard]] static std::optional<Projection> sideBySide(std::span<const Projection *const> projections);
  // 0 unless its plans are selected for other output columns than its own.
  [[nodiscard]] uint32_t planOutputs() const noexcept { return planOutputs_; }
  // Takes the configuration and storage rows of a view of `columns` columns, and so no more scratch than that view.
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
  // Views of a projection of one tensor: whole QUANT_TILE_ROWS tiles of its rows, which become its output columns,
  // or the leading inputs of every row, without LoRA: the caller must add that update over all inputs.
  [[nodiscard]] Projection rows(const metal::MetalBackend &backend, std::initializer_list<RowRange> ranges) const;
  [[nodiscard]] Projection leadingInputs(uint32_t inputs) const;
  // Reads split planes by their leading bits alone.
  [[nodiscard]] Projection leadingBits() const;
  // Whether Linear::addRankedHead takes it at `rows`: one row group's at most, as past it top-k ranks cost more than a
  // whole read.
  [[nodiscard]] bool ranks(uint32_t rows) const noexcept;
  // Segments [first, first + count), clipped, at their own columns, without the LoRA update.
  [[nodiscard]] Projection segmentView(size_t first, size_t count) const;
  // The same of the segments `takes` accepts, which may be none.
  template <class Takes> [[nodiscard]] Projection segmentsThat(Takes takes) const {
    Projection result = *this;
    std::erase_if(result.weights_.segments, std::not_fn(takes));
    result.lora = {};
    return result;
  }
  // Whether leadingInputs() takes it: one unrotated quantized tensor, not itself a view.
  [[nodiscard]] bool takesPlaneViews() const noexcept;
  // The inputs a row of the planes holds if the projection reads only the first of them, else 0.
  [[nodiscard]] uint32_t planeInputs() const noexcept { return planeInputs_; }

  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  // fp32 only for plain decode plans.
  FloatOutput destination = FloatOutput::BFloat16;
  InputRotation rotation;
  // Decode plans in bf16 stay on the matrix tile at any rows, as another order of sums changes the K/V they store.
  bool keepDecodeMatrix = false;
  // Long chunks run each segment the int8 prefill tile takes on it, not only a projection of such segments alone.
  bool int8BySegment = false;
  // No plan rounds its inputs to int8, whatever the setting, as its publisher does not.
  bool bf16Inputs = false;
  // Attached by a loader.
  ProjectionLora lora;

private:
  BlockWeights weights_;
  uint32_t planeInputs_ = 0;
  uint32_t planOutputs_ = 0;
};

// A token table's rows as stored: gathered, never multiplied.
struct StoredRows final {
  struct Exl3Embed final {
    metal::MetalBuffer signs; // fp16 [groups][256]
    uint32_t kBits = 0;       // 1..8 (0 when not EXL3)
    uint32_t rowWords = 0;    // uint16 words per row = groups * (1 + 16 * kBits)
  };
  StoredRows() = default;
  // Throws if formatId is no GGUF_FMT_*.
  StoredRows(metal::MetalBuffer rows, uint32_t formatId);
  [[nodiscard]] static StoredRows exl3(metal::MetalBuffer rows, metal::MetalBuffer signs, uint32_t kBits,
                                       uint32_t rowWords);
  [[nodiscard]] StoredRows withRows(metal::MetalBuffer newRows) const;
  metal::MetalBuffer rows;
  uint32_t formatId = 0;
  Exl3Embed exl3Embed{};
  [[nodiscard]] bool isExl3() const noexcept { return exl3Embed.kBits != 0; }
  [[nodiscard]] const QuantFormat &format() const noexcept;
};

// A token table. A separate type so that none can be bound as a projection.
class EmbeddingWeights final {
public:
  EmbeddingWeights() = default;
  EmbeddingWeights(uint32_t output, uint32_t input, StoredRows rows)
      : outputSize(output), inputSize(input), rows_(std::move(rows)) {}

  [[nodiscard]] const StoredRows &rows() const noexcept { return rows_; }

  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  // Set if the rows are stored rotated, to be gathered as D (H r).
  InputRotation rotation;

private:
  StoredRows rows_;
};

} // namespace splash::ops

#include "model/GgufPreparation.hpp"

#include "metal/abi/Gguf.h"
#include "metal/abi/GgufRepack.h"
#include "model/Bfloat16.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/WeightImages.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

// A chunk's rows, columns and row bytes are within the staging bound, so they
// fit the repack kernel's 32-bit parameters; its planes' distances are checked
// where it is repacked.
static_assert(kGgufRepackStagingBytes <= std::numeric_limits<uint32_t>::max());

// The source row image row `row` of `rows` is read from.
uint64_t sourceRow(const gguf::TensorRows &rows, uint64_t row) {
  const gguf::RowOrder &order = rows.order;
  if (order.reversed) return rows.first + rows.rows - 1 - row;
  if (row < order.from) return rows.first + row;
  if (!order.headRows || !order.keyHeads || !order.valueHeadsPerKey)
    throw GgufError("invalid weight row permutation");
  const uint64_t head = (row - order.from) / order.headRows;
  const uint64_t source = order.from +
      ((head % order.valueHeadsPerKey) * order.keyHeads + head / order.valueHeadsPerKey) * order.headRows +
      (row - order.from) % order.headRows;
  if (source >= rows.rows) throw GgufError("weight row permutation is out of bounds");
  return rows.first + source;
}

// Whether a source row of `rows` splits into its `windows` equal windows and
// it names one of them (gguf::TensorRows::windows), as imageRowBytes() needs.
bool validWindow(const gguf::TensorRows &rows) {
  return rows.windows && rows.window < rows.windows && rows.rowBytes % rows.windows == 0;
}

void requireRange(uint64_t offset, uint64_t bytes, uint64_t available) {
  if (offset > available || bytes > available - offset)
    throw GgufError("prepared weight section is out of bounds");
}

// How readRows reads a tensor's rows: as stored, or as its format's native
// rows, which it builds from a quantized safetensors tensor's tensors (an
// integer one's, into a zero-point format, as its layout stores them), from
// a GGUF's NVFP4 rows, by quantizing a draft's BF16 weight (into af4g64),
// from a tensor of BF16 or F16 values, a GGUF's or a checkpoint's (into
// Q8_0, Q6_K, Q5_K, Q4_K, or exactly into MXFP8), or from E4M3 values and
// their tensor scale (into BF16 rows as stored).
enum class RowReader : uint8_t {
  Stored, Safetensors, Integer, GgufNvfp4, QuantizedBfloat16, QuantizedFloat16, QuantizedQ8_0, QuantizedQ4K,
  QuantizedQ5K, ScaledFloat8
};
RowReader rowReader(const gguf::TensorRows &rows) {
  if (rows.safetensors.codes)
    return quant_zero_point_format(gguf_format_of(rows.type)) ? RowReader::Integer : RowReader::Safetensors;
  if (rows.ggufNvfp4RowBytes) return RowReader::GgufNvfp4;
  if (rows.safetensors.bfloat16) return RowReader::QuantizedBfloat16;
  if (rows.float16RowBytes) return RowReader::QuantizedFloat16;
  if (rows.q8_0RowBytes) return RowReader::QuantizedQ8_0;
  if (rows.requantRowBytes)
    return gguf_format_of(rows.type) == GGUF_FMT_Q5K ? RowReader::QuantizedQ5K : RowReader::QuantizedQ4K;
  if (rows.float8RowBytes) return RowReader::ScaledFloat8;
  return RowReader::Stored;
}

// Whether a tensor's reader reads its file's codes as whole rows of their
// tensor whatever rows of the weight it builds (readIntegerRows of codes
// stored along the columns), so that a repack reads all of a chunk's rows of
// it at once.
bool readsCodeColumns(const gguf::TensorRows &rows) {
  return rowReader(rows) == RowReader::Integer && rows.safetensors.layout != gguf::IntegerLayout::Rows;
}

// The format of the native rows a reader builds (rowReader).
const QuantFormat &nativeFormat(const gguf::TensorRows &rows) {
  const uint32_t format = gguf_format_of(rows.type);
  if (!gguf::safetensorsFormat(format)) throw GgufError("not a format the loader builds: " + rows.name);
  return kQuantFormats[format];
}

// The tensor scale g of source rows [start, start + count), each finite
// (gguf::TensorScale), row by row: a row's one, or its native blocks' with
// scale.blocks (scaleValues per row); the one the scale holds, read by the
// plan, and 1 for rows without one.
uint64_t scaleValues(const gguf::TensorScale &scale) { return std::max<uint64_t>(scale.blocks, 1); }
std::vector<float> tensorScales(const gguf::TensorRows &rows, uint64_t start, uint64_t count,
                                SourceRead read = SourceRead::Plain) {
  const gguf::TensorScale &scale = rows.scale;
  if (scale.value || !scale.rowsPerValue) return std::vector<float>(count, scale.value.value_or(1.0F));
  const uint64_t perRow = scaleValues(scale), valueBytes = scale.bfloat16 ? 2 : 4,
                 first = start / scale.rowsPerValue, at = first * perRow * valueBytes;
  std::vector<uint8_t> bytes(((start + count - 1) / scale.rowsPerValue - first + 1) * perRow * valueBytes);
  if (at > scale.bytes || bytes.size() > scale.bytes - at)
    throw GgufError("tensor scale of " + rows.name + " is out of bounds");
  scale.file->readData(scale.offset + at, bytes, read);
  std::vector<float> result(count * perRow);
  for (uint64_t row = 0; row < count; ++row)
    for (uint64_t value = 0; value < perRow; ++value) {
      uint32_t bits = 0;
      std::memcpy(&bits,
                  bytes.data() + (((start + row) / scale.rowsPerValue - first) * perRow + value) * valueBytes,
                  valueBytes);
      const float g = scale.g(bits);
      if (!std::isfinite(g)) throw GgufError("non-finite tensor scale of " + rows.name);
      result[row * perRow + value] = g;
    }
  return result;
}

// The bytes of a native block of a quantized safetensors tensor's format
// from its codes tensor and from its scales tensor; an affine tensor's
// biases take as many as its scales.
struct StoredBlock final {
  uint64_t codes = 0, scales = 0;
};
StoredBlock storedBlock(uint32_t id, const QuantFormat &format) {
  const bool affine = quant_affine_format(id), nvfp4 = id == GGUF_FMT_NVFP4 || id == GGUF_FMT_NVFP464,
             fp8 = quant_fp8_format(id);
  // An NVFP4 block's meta unit is its scales, then g (a float).
  return {format.block_bytes - (affine ? 4 : nvfp4 ? format.meta_bytes : fp8 ? QUANT_FP8_VALUES : 1),
          affine ? 2u : nvfp4 ? format.meta_bytes - 4 : fp8 ? 0u : 1u};
}

// quant_mxfp8_scale scales the kernels' E4M3 halves by 2^(e - 119).
// From e = 247 that coefficient is infinite, even for a block of zero codes.
constexpr uint8_t kMaxMxfp8Exponent = 246;

void requireMxfp8Scales(std::span<const uint8_t> scales, const std::string &name) {
  uint8_t largest = 0;
  for (uint8_t e : scales) largest = std::max(largest, e);
  if (largest > kMaxMxfp8Exponent) throw GgufError("non-finite MXFP8 coefficient of " + name);
}

// Native bytes [column, column + span) of `count` source rows of a quantized
// safetensors tensor from source row `start` on, back to back, read from its
// tensors: per native block an affine tensor's scale, bias and codes; an
// mxfp4 tensor's block_mxfp4, its exponent and its codes with element j in
// the low nibble of byte j % 16 when j < 16, else in its high nibble (MLX
// packs element j at bits 4 j of the row); an nvfp4 tensor's 16 E4M3 scales
// (NVFP4_64's 4), its row's tensor scale and its codes as stored; an fp8
// tensor's tensor scale of the block (its row's, or with scale.blocks the
// block's own) and its E4M3 values; an mxfp8 tensor's exponent and its E4M3
// values (metal/abi/QuantFormat.h). Each read as `read` reads.
void readSafetensorsRows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint64_t column, uint64_t span,
                 uint8_t *to, SourceRead read) {
  const QuantFormat &format = nativeFormat(rows);
  const uint32_t id = gguf_format_of(rows.type);
  const bool affine = quant_affine_format(id);
  const uint64_t block = format.block_bytes, groups = rows.rowBytes / block;
  const auto [codes, scaleBytes] = storedBlock(id, format);
  if (column % block || span % block)
    throw GgufError("quantized safetensors rows are read by whole blocks: " + rows.name);
  // Block scales are the g of each of scale.blocks native blocks of a source
  // row; a row of several source rows' windows (an expert's interleaved
  // pairs, sectionExperts) takes each one's in turn.
  if (rows.scale.blocks && groups % rows.scale.blocks)
    throw GgufError("block scales of " + rows.name + " do not match its rows' blocks");
  // One read of each tensor per run of rows when they are read whole, else per row.
  const uint64_t perRead = span == rows.rowBytes ? count : 1, spanBlocks = span / block;
  std::vector<uint8_t> codeBytes(perRead * spanBlocks * codes), scales(perRead * spanBlocks * scaleBytes),
      biases(affine ? perRead * spanBlocks * 2 : 0);
  const std::vector<float> g = tensorScales(rows, start, count, read);
  const uint64_t scalesPerRow = scaleValues(rows.scale);
  for (uint64_t row = 0; row < count; row += perRead) {
    const uint64_t at = (start + row) * groups + column / block;
    rows.safetensors.codes->read(at * codes, codeBytes, read);
    if (scaleBytes) rows.safetensors.scales->read(at * scaleBytes, scales, read);
    if (id == GGUF_FMT_MXFP8) requireMxfp8Scales(scales, rows.name);
    if (affine) rows.safetensors.biases->read(at * 2, biases, read);
    for (uint64_t b = 0; b < perRead * spanBlocks; ++b) {
      uint8_t *out = to + row * span + b * block;
      const uint8_t *in = codeBytes.data() + b * codes;
      const float scale = g[(row + b / spanBlocks) * scalesPerRow +
                            (rows.scale.blocks ? (column / block + b % spanBlocks) % rows.scale.blocks : 0)];
      if (affine) {
        std::memcpy(out, scales.data() + 2 * b, 2);
        std::memcpy(out + 2, biases.data() + 2 * b, 2);
        std::memcpy(out + 4, in, codes);
      } else if (id == GGUF_FMT_NVFP4 || id == GGUF_FMT_NVFP464) {
        std::memcpy(out, scales.data() + scaleBytes * b, scaleBytes);
        std::memcpy(out + scaleBytes, &scale, 4);
        std::memcpy(out + scaleBytes + 4, in, codes);
      } else if (quant_fp8_format(id)) {
        if (!std::isfinite(256.0F * scale)) throw GgufError("non-finite FP8 coefficient of " + rows.name);
        std::memcpy(out, &scale, 4);
        std::memcpy(out + QUANT_FP8_VALUES, in, codes);
      } else if (id == GGUF_FMT_MXFP8) {
        out[0] = scales[b];
        std::memcpy(out + 1, in, codes);
      } else {
        out[0] = scales[b];
        for (uint64_t j = 0; j < 16; ++j)
          out[1 + j] = uint8_t(((in[j / 2] >> (4 * (j % 2))) & 15) | ((in[8 + j / 2] >> (4 * (j % 2))) & 15) << 4);
      }
    }
  }
}

// A group of 64 BF16 weights as MLX's affine quantization rounds it to 4 bits
// (mlx.core.quantize, its Metal kernel), in float, into a native af4g64
// block: the range runs from the minimum to the maximum or 0, whichever is
// greater, the end of the range farther from zero is the bias, the scale is
// adjusted so that 0 falls on a code unless that code is 0, each code is
// round((w - bias) / scale), halves away from zero, clamped to [0, 15], and
// scale and bias are stored as BF16. The loops have no early exit, so they
// vectorize; the sign of a zero minimum or maximum, which the order of a
// vector reduction may change, does not reach any output.
void quantizeGroup(const uint8_t *weights, uint8_t *block) {
  std::array<float, 64> w;
  bool finite = true;
  for (size_t i = 0; i < w.size(); ++i) {
    uint16_t bits;
    std::memcpy(&bits, weights + 2 * i, 2);
    w[i] = widenBfloat16(bits);
    finite &= std::isfinite(w[i]);
  }
  if (!finite) throw GgufError("non-finite weight in a BF16 projection");
  float minimum = w[0], maximum = w[0];
  for (float value : w) {
    minimum = std::min(minimum, value);
    maximum = std::max(maximum, value);
  }
  maximum = std::max(0.0F, maximum);
  const bool minimumEdge = std::fabs(minimum) > std::fabs(maximum);
  float step = std::max((maximum - minimum) / 15.0F, 1e-7F);
  if (!minimumEdge) step = -step;
  const float edge = minimumEdge ? minimum : maximum;
  const float q0 = std::round(edge / step);
  float offset = 0.0F;
  if (q0 != 0.0F) {
    step = edge / q0;
    offset = edge;
  }
  std::array<uint8_t, 64> code;
  for (size_t i = 0; i < w.size(); ++i)
    code[i] = static_cast<uint8_t>(std::clamp(std::round((w[i] - offset) / step), 0.0F, 15.0F));
  const uint16_t scale = roundBfloat16(step), bias = roundBfloat16(offset);
  std::memcpy(block, &scale, 2);
  std::memcpy(block + 2, &bias, 2);
  for (size_t i = 0; i < w.size(); i += 2) block[4 + i / 2] = static_cast<uint8_t>(code[i] | code[i + 1] << 4);
}

// Native af4g64 bytes [column, column + span) of `count` rows of a BF16
// weight from source row `start` on, back to back, each group quantized as
// MLX's affine quantization rounds it. One read per run of rows when they are
// read whole, else per row.
void quantizeRows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint64_t column, uint64_t span,
                  uint8_t *to) {
  const QuantFormat &format = kQuantFormats[GGUF_FMT_AF4G64];
  if (gguf_format_of(rows.type) != GGUF_FMT_AF4G64 || column % format.block_bytes || span % format.block_bytes)
    throw GgufError("a BF16 weight is quantized into whole af4g64 groups: " + rows.name);
  const uint64_t groupBytes = format.block_elements * 2, groups = rows.rowBytes / format.block_bytes;
  const uint64_t perRead = span == rows.rowBytes ? count : 1, spanGroups = span / format.block_bytes;
  std::vector<uint8_t> weights(perRead * spanGroups * groupBytes);
  for (uint64_t row = 0; row < count; row += perRead) {
    rows.safetensors.bfloat16->read(((start + row) * groups + column / format.block_bytes) * groupBytes, weights);
    for (uint64_t group = 0; group < perRead * spanGroups; ++group)
      quantizeGroup(weights.data() + group * groupBytes, to + row * span + group * format.block_bytes);
  }
}

// The values of a block_q8_0.
constexpr uint32_t kQ8_0BlockValues = kQuantFormats[GGUF_FMT_Q80].block_elements;

// The float the bits of a BF16 or, with float16, an F16 value hold.
float widenFloat16(uint16_t bits, bool float16) {
  return float16 ? static_cast<float>(std::bit_cast<__fp16>(bits)) : widenBfloat16(bits);
}

// AWQ's order of a word's eight 4-bit codes: row 8 w + i of word w is at
// bits 4 kAwqOrder[i] (AutoAWQ packs row order_map[j], order_map {0, 2, 4,
// 6, 1, 3, 5, 7}, at bits 4 j; vLLM's awq_triton.py reverse_awq_order).
constexpr std::array<uint32_t, 8> kAwqOrder{0, 4, 1, 5, 2, 6, 3, 7};
// The bytes of the rows of an integer tensor stored along its weight's
// columns that one read takes, and the weight's rows of whose codes a load
// thread puts in place at a time (readIntegerRows).
constexpr uint64_t kIntegerSliceBytes = 4 << 20;
constexpr uint64_t kIntegerBlockRows = 256;

// Native zero-point bytes [column, column + span) of `count` rows of an
// integer tensor from source row `start` on, back to back, built from its
// tensors as its layout stores them (gguf::IntegerLayout): per group of the
// format's its meta unit, the FP32 of its F16 or BF16 scale s, exact, with
// its zero point z in the bits that are zero (QUANT_ZERO_POINT_BITS), then
// its codes as a little-endian bit string (metal/abi/QuantFormat.h), so that
// value = s * (code - z), as compressed-tensors' dequantize, vLLM's GPTQ
// q_gemm.cu and its awq_triton.py compute it. A group of the format's takes
// its columns' group's scale and zero point, which must be one group for
// all of them: a g_idx of act-order groups, whose columns the weight's
// groups would have to be permuted for, is refused. Codes stored along the
// columns (Gptq, Awq) are read as whole rows of their tensor, a slice of the
// columns at a time, so a repack reads a chunk's rows of them at once
// (readsCodeColumns), and put in place by the load threads, a block of rows
// each.
void readIntegerRows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint64_t column, uint64_t span,
                     uint8_t *to, SourceRead read) {
  using gguf::IntegerLayout;
  const uint32_t id = gguf_format_of(rows.type);
  const QuantFormat &format = kQuantFormats[id];
  const gguf::SafetensorsSource &source = rows.safetensors;
  const SourceTensor &codes = *source.codes, &scales = *source.scales;
  const uint32_t bits = quant_affine_bits(id), perWord = 32 / bits, mask = (1u << bits) - 1;
  const uint64_t group = format.block_elements, block = format.block_bytes, codeBytes = group * bits / 8;
  if (column % block || span % block || !source.group || codes.shape.size() != 2 || scales.shape.size() != 2)
    throw GgufError("integer rows are read by whole groups: " + rows.name);
  const bool byRows = source.layout == IntegerLayout::Rows, awq = source.layout == IntegerLayout::Awq;
  const uint64_t groups = span / block, firstColumn = column / block * group, width = groups * group;
  const uint64_t columns = rows.rowBytes / block * group;
  // The weight's rows, and the checkpoint's groups of a row.
  const uint64_t moduleRows = byRows ? codes.shape[0] : awq ? codes.shape[1] * perWord : codes.shape[1];
  const uint64_t sourceGroups = byRows ? scales.shape[1] : scales.shape[0];
  if (start > moduleRows || count > moduleRows - start || firstColumn + width > columns)
    throw GgufError("integer rows are out of bounds: " + rows.name);
  // The checkpoint's group of each of the format's groups in the span.
  std::vector<uint64_t> groupOf(groups);
  std::vector<int32_t> index(source.groups ? width : 0);
  if (source.groups) source.groups->read(firstColumn * 4, {reinterpret_cast<uint8_t *>(index.data()), width * 4}, read);
  for (uint64_t g = 0; g < groups; ++g) {
    groupOf[g] = (firstColumn + g * group) / source.group;
    if (source.groups) {
      const int32_t first = index[g * group];
      for (uint64_t k = 1; k < group; ++k)
        if (index[g * group + k] != first)
          throw GgufError(rows.name + " groups its columns in activation order (g_idx); Splash loads integer weights "
                                      "whose columns of a group are consecutive");
      groupOf[g] = first < 0 ? sourceGroups : uint64_t(first);
    }
    if (groupOf[g] >= sourceGroups) throw GgufError("integer group index is out of bounds: " + rows.name);
  }
  const auto [lowGroup, highGroup] = std::ranges::minmax(groupOf);
  // Codes: stored as each row's bit string, copied whole; stored along the
  // columns, a word of a row's bit string at a time, which a word of GPTQ's
  // is (its perWord consecutive columns' codes from its low bits on) and the
  // row's codes in eight words of AWQ's, eight consecutive columns', make.
  if (byRows) {
    const uint64_t rowBytes = columns * bits / 8, perRead = width == columns ? count : 1;
    std::vector<uint8_t> packed(perRead * width * bits / 8);
    for (uint64_t r = 0; r < count; r += perRead) {
      codes.read((start + r) * rowBytes + firstColumn * bits / 8, packed, read);
      for (uint64_t b = 0; b < perRead * groups; ++b)
        std::memcpy(to + (r + b / groups) * span + b % groups * block + 4, packed.data() + b * codeBytes, codeBytes);
    }
  } else {
    // The tensor's rows (packed rows) a word of a row's bit string takes,
    // whole ones of which a slice reads.
    const uint64_t rowWords = codes.shape[1], columnsPerPacked = awq ? 1 : perWord, unit = perWord / columnsPerPacked;
    const uint64_t firstPacked = firstColumn / columnsPerPacked, packedRows = width / columnsPerPacked;
    const uint64_t slice = std::max<uint64_t>(1, kIntegerSliceBytes / (rowWords * 4 * unit)) * unit;
    std::vector<uint32_t> words;
    for (uint64_t p0 = 0; p0 < packedRows; p0 += slice) {
      const uint64_t n = std::min(slice, packedRows - p0);
      words.resize(n * rowWords);
      codes.read((firstPacked + p0) * rowWords * 4, {reinterpret_cast<uint8_t *>(words.data()), words.size() * 4}, read);
      parallelFor((count + kIntegerBlockRows - 1) / kIntegerBlockRows, [&](size_t blockIndex, unsigned) {
        for (uint64_t r = blockIndex * kIntegerBlockRows; r < std::min(count, (blockIndex + 1) * kIntegerBlockRows); ++r) {
          const uint64_t row = start + r, shift = 4 * kAwqOrder[row % 8];
          for (uint64_t p = 0; p < n; p += unit) {
            uint32_t word = awq ? 0 : words[p * rowWords + row];
            if (awq)
              for (uint32_t i = 0; i < 8; ++i) word |= ((words[(p + i) * rowWords + row / 8] >> shift) & 15) << (4 * i);
            const uint64_t k = (p0 + p) * columnsPerPacked;   // the word's first column from firstColumn on
            std::memcpy(to + r * span + k / group * block + 4 + k % group * bits / 8, &word, 4);
          }
        }
      });
    }
  }
  // Scales and zero points: rows [start, start + count) of tensors by rows,
  // or groups [lowGroup, highGroup] of every row of the others, whole rows
  // of each tensor in one read.
  const bool bfloat16 = scales.dtype == "BF16";
  const uint64_t scaleRow = byRows ? sourceGroups : moduleRows;
  const uint64_t scaleFirst = byRows ? start : lowGroup, scaleRows = byRows ? count : highGroup - lowGroup + 1;
  std::vector<uint16_t> scaleValues(scaleRows * scaleRow);
  scales.read(scaleFirst * scaleRow * 2, {reinterpret_cast<uint8_t *>(scaleValues.data()), scaleValues.size() * 2}, read);
  std::vector<uint32_t> zeroWords;
  uint64_t zeroRow = 0, zeroFirst = 0;
  if (source.zeros) {
    zeroRow = source.zeros->shape.back();
    zeroFirst = byRows ? start / perWord : lowGroup;
    const uint64_t zeroRows = byRows ? (start + count - 1) / perWord - zeroFirst + 1 : scaleRows;
    zeroWords.resize(zeroRows * zeroRow);
    source.zeros->read(zeroFirst * zeroRow * 4, {reinterpret_cast<uint8_t *>(zeroWords.data()), zeroWords.size() * 4},
                       read);
  }
  for (uint64_t r = 0; r < count; ++r) {
    const uint64_t row = start + r;
    for (uint64_t g = 0; g < groups; ++g) {
      const uint64_t j = groupOf[g];
      const uint16_t stored = byRows ? scaleValues[r * scaleRow + j] : scaleValues[(j - lowGroup) * scaleRow + row];
      const float scale = widenFloat16(stored, !bfloat16);
      uint32_t zero = 1u << (bits - 1);
      if (byRows && source.zeros) {
        zero = (zeroWords[(row / perWord - zeroFirst) * zeroRow + j] >> (bits * (row % perWord))) & mask;
      } else if (awq) {
        zero = (zeroWords[(j - lowGroup) * zeroRow + row / 8] >> (4 * kAwqOrder[row % 8])) & 15;
      } else if (source.zeros) {
        zero = ((zeroWords[(j - lowGroup) * zeroRow + row / perWord] >> (bits * (row % perWord))) & mask) + 1;
      }
      if (!std::isfinite(scale)) throw GgufError("non-finite scale of " + rows.name);
      if (!std::isfinite(scale * zero)) throw GgufError("non-finite zero-point bias of " + rows.name);
      const uint32_t meta = std::bit_cast<uint32_t>(scale) | zero;
      std::memcpy(to + r * span + g * block, &meta, 4);
    }
  }
}

// A block's values as the reference quantize_row_q8_0_ref writes them into a
// block_q8_0, as GGUF's Q8_0 is made: d = max |x| / 127, stored as the
// nearest fp16, and each q = roundf(x * (1 / d)) of the unrounded d (0 when
// d is 0), halves away from zero. A value or a d fp16 does not hold is
// refused.
void quantizeQ8_0Block(const float *values, uint8_t *block, const std::string &name) {
  float maximum = 0.0F;
  bool finite = true;
  for (uint32_t i = 0; i < kQ8_0BlockValues; ++i) {
    finite &= std::isfinite(values[i]);
    maximum = std::max(maximum, std::fabs(values[i]));
  }
  const float d = maximum / 127, inverse = d != 0.0F ? 1.0F / d : 0.0F;
  const __fp16 scale = static_cast<__fp16>(d);
  if (!finite || !std::isfinite(static_cast<float>(scale)))
    throw GgufError(name + " holds a value Q8_0 cannot hold");
  std::memcpy(block, &scale, 2);
  for (uint32_t i = 0; i < kQ8_0BlockValues; ++i)
    block[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(std::round(values[i] * inverse)));
}

// The MXFP8 native block of 32 values exactly (gguf::mxfp8Block), which the
// plan took them to be (gguf::PlanOptions::exactlyMxfp8); a value it is not
// is refused.
void quantizeMxfp8Block(const float *values, uint8_t *block, const std::string &name) {
  if (!gguf::mxfp8Block(std::span<const float, 32>(values, 32), std::span<uint8_t, 33>(block, 33)))
    throw GgufError(name + " holds a value MXFP8 does not hold exactly");
  requireMxfp8Scales({block, 1}, name);
}

// One 256-value block of `format`'s native blocks, `bytes`, as their values:
// Q4_K (fp16 d, fp16 dmin, 12 scale bytes, 128 codes), Q5_K (as Q4_K with 32
// fifth-bit bytes), Q6_K (128 codes, 64 high bits, 16 int8 scales, fp16 d) or
// Q8_0 (8 blocks of an fp16 scale and 32 int8 codes). The decode is the CPU
// reference's (dev/tests/engine/GgufFormatReference.hpp).
void dequantize256(uint32_t format, const uint8_t *bytes, float *values) noexcept {
  constexpr uint32_t kGroups = 8, kGroup = 32;
  const auto half = [](const uint8_t *at) {
    uint16_t bits;
    std::memcpy(&bits, at, 2);
    return float(std::bit_cast<__fp16>(bits));
  };
  if (format == GGUF_FMT_Q4K || format == GGUF_FMT_Q5K) {
    const bool fifth = format == GGUF_FMT_Q5K;
    const float d = half(bytes), dmin = half(bytes + 2);
    for (uint32_t j = 0; j < kGroups; ++j) {
      const uint8_t *qh = bytes + 16, *ql = bytes + (fifth ? 48 : 16) + (j / 2) * 32;
      const uint32_t shift = 4 * (j % 2);
      // get_scale_min_k4's group j: its 6-bit scale and minimum.
      const uint8_t scale = j < 4 ? uint8_t(bytes[4 + j] & 63)
                                  : uint8_t((bytes[4 + j + 4] & 0xF) | ((bytes[4 + j - 4] >> 6) << 4)),
                    minimum = j < 4 ? uint8_t(bytes[4 + j + 4] & 63)
                                    : uint8_t((bytes[4 + j + 4] >> 4) | ((bytes[4 + j - 0] >> 6) << 4));
      for (uint32_t l = 0; l < kGroup; ++l) {
        const uint32_t l4 = (ql[l] >> shift) & 15, h1 = fifth ? (qh[l] >> j) & 1 : 0;
        values[j * kGroup + l] = d * scale * float(l4 + 16 * h1) - dmin * minimum;
      }
    }
    return;
  }
  if (format == GGUF_FMT_Q6K) {
    const float d = half(bytes + 208);
    for (uint32_t j = 0; j < kGroups; ++j) {
      const uint32_t n = j / 4, r = j % 4;
      const uint8_t *ql = bytes + 64 * n, *qh = bytes + 128 + 32 * n;
      // The half's own 8 int8 scales (the reference's sc = blk + 192 + 8n).
      const int8_t *scales = reinterpret_cast<const int8_t *>(bytes + 192) + 8 * n;
      for (uint32_t l = 0; l < kGroup; ++l) {
        const uint32_t l4 = (ql[l + 32 * (r & 1)] >> (4 * (r >> 1))) & 15, h2 = (qh[l] >> (2 * r)) & 3;
        const int q6 = int(l4 | (h2 << 4)) - 32;
        values[j * kGroup + l] = d * float(scales[2 * r + l / 16]) * float(q6);
      }
    }
    return;
  }
  // Q8_0: eight 34-byte blocks of the 256 values.
  for (uint32_t b = 0; b < kGroups; ++b) {
    const float d = half(bytes + b * 34);
    for (uint32_t l = 0; l < 32; ++l)
      values[b * 32 + l] = d * float(static_cast<int8_t>(bytes[b * 34 + 2 + l]));
  }
}

// Native Q4_K, Q5_K or Q3_K bytes (the format of rows.type) [column, column +
// span) of `count` rows of a dense projection or a routed expert the file
// stores as `rows.requantFormat`'s blocks (Q4_K, Q5_K, Q6_K or Q8_0), from
// source row `start` on, back to back: each 256 values decoded and built again
// as quantizeQ4KBlock, quantizeQ5KBlock or quantizeQ3KBlock rounds them. One
// read per run of rows when they are read whole, else per row.
void requantizeRows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint64_t column,
                    uint64_t span, uint8_t *to) {
  constexpr uint32_t kValues = kQuantFormats[GGUF_FMT_Q4K].block_elements;
  const uint32_t target = gguf_format_of(rows.type);
  if (target != GGUF_FMT_Q4K && target != GGUF_FMT_Q5K && target != GGUF_FMT_Q3K)
    throw GgufError("rows are built into Q4_K, Q5_K or Q3_K rows alone: " + rows.name);
  const char *const name = kQuantFormats[target].name;
  const uint32_t kBytes = kQuantFormats[target].block_bytes;
  const uint32_t source = rows.requantFormat;
  const uint32_t sourceBytes = source == GGUF_FMT_Q4K   ? kQuantFormats[GGUF_FMT_Q4K].block_bytes
                               : source == GGUF_FMT_Q5K ? kQuantFormats[GGUF_FMT_Q5K].block_bytes
                               : source == GGUF_FMT_Q6K ? kQuantFormats[GGUF_FMT_Q6K].block_bytes
                               : source == GGUF_FMT_Q80 ? kValues / 32 * kQuantFormats[GGUF_FMT_Q80].block_bytes
                                                        : 0;
  if (!sourceBytes) throw GgufError(std::string("only Q4_K, Q5_K, Q6_K or Q8_0 blocks requantize to ") + name + ": " + rows.name);
  if (column % kBytes || span % kBytes)
    throw GgufError(std::string(name) + " rows are built by whole blocks: " + rows.name);
  const uint64_t perRead = span == rows.rowBytes ? count : 1, blocks = span / kBytes;
  std::vector<uint8_t> packed(perRead * blocks * sourceBytes);
  std::vector<float> values(perRead * blocks * kValues);
  for (uint64_t row = 0; row < count; row += perRead) {
    rows.file->readData(rows.offset + (start + row) * rows.requantRowBytes + column / kBytes * sourceBytes, packed);
    for (size_t b = 0; b < packed.size() / sourceBytes; ++b)
      dequantize256(source, packed.data() + b * sourceBytes, values.data() + b * kValues);
    for (uint64_t b = 0; b < perRead * blocks; ++b) {
      uint8_t *out = to + row * span + b * kBytes;
      const std::span<const float, 256> block(values.data() + b * kValues, kValues);
      const bool held = target == GGUF_FMT_Q4K   ? gguf::quantizeQ4KBlock(block, std::span<uint8_t, 144>(out, 144))
                        : target == GGUF_FMT_Q5K ? gguf::quantizeQ5KBlock(block, std::span<uint8_t, 176>(out, 176))
                                                 : gguf::quantizeQ3KBlock(block, std::span<uint8_t, 110>(out, 110));
      if (!held) throw GgufError(rows.name + " holds a value " + name + " cannot hold");
    }
  }
}

// Native Q8_0, Q6_K, Q5_K, Q4_K or MXFP8 bytes (the format of rows.type)
// [column, column + span) of `count` rows of a tensor of BF16 or F16 values,
// a GGUF's or a checkpoint's, from source row `start` on, back to back, each
// 32 values built as quantizeQ8_0Block rounds them, each 256 as
// quantizeQ6KBlock, quantizeQ5KBlock or quantizeQ4KBlock does, or as
// quantizeMxfp8Block holds them. One read per run of rows when they are read
// whole, else per row.
void quantizeFloat16Rows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint64_t column,
                         uint64_t span, uint8_t *to) {
  const uint32_t id = gguf_format_of(rows.type);
  if (id != GGUF_FMT_Q80 && id != GGUF_FMT_Q6K && id != GGUF_FMT_Q5K && id != GGUF_FMT_Q4K &&
      id != GGUF_FMT_MXFP8)
    throw GgufError("16-bit values are built into Q8_0, Q6_K, Q5_K, Q4_K or MXFP8 rows alone: " + rows.name);
  const bool mxfp8 = id == GGUF_FMT_MXFP8, q6k = id == GGUF_FMT_Q6K, q5k = id == GGUF_FMT_Q5K,
             q4k = id == GGUF_FMT_Q4K;
  const QuantFormat &format = kQuantFormats[id];
  if (column % format.block_bytes || span % format.block_bytes)
    throw GgufError(std::string(format.name) + " rows are built by whole blocks: " + rows.name);
  const bool float16 = rows.float16Type == ggml::kF16;
  const uint64_t perRead = span == rows.rowBytes ? count : 1, blocks = span / format.block_bytes;
  std::vector<uint8_t> source(perRead * blocks * format.block_elements * 2);
  std::vector<float> values(source.size() / 2);
  for (uint64_t row = 0; row < count; row += perRead) {
    rows.file->readData(rows.offset + (start + row) * rows.float16RowBytes +
                            column / format.block_bytes * format.block_elements * 2,
                        source);
    for (size_t i = 0; i < values.size(); ++i) {
      uint16_t bits;
      std::memcpy(&bits, source.data() + 2 * i, 2);
      values[i] = widenFloat16(bits, float16);
    }
    for (uint64_t b = 0; b < perRead * blocks; ++b) {
      const float *block = values.data() + b * format.block_elements;
      uint8_t *out = to + row * span + b * format.block_bytes;
      if (q4k) {
        if (!gguf::quantizeQ4KBlock(std::span<const float, 256>(block, 256),
                                    std::span<uint8_t, 144>(out, format.block_bytes)))
          throw GgufError(rows.name + " holds a value Q4_K cannot hold");
      } else if (q6k) {
        if (!gguf::quantizeQ6KBlock(std::span<const float, 256>(block, 256),
                                    std::span<uint8_t, 210>(out, format.block_bytes)))
          throw GgufError(rows.name + " holds a value Q6_K cannot hold");
      } else if (q5k) {
        if (!gguf::quantizeQ5KBlock(std::span<const float, 256>(block, 256),
                                    std::span<uint8_t, 176>(out, format.block_bytes)))
          throw GgufError(rows.name + " holds a value Q5_K cannot hold");
      } else {
        (mxfp8 ? quantizeMxfp8Block : quantizeQ8_0Block)(block, out, rows.name);
      }
    }
  }
}

// Native Q6_K bytes (the format of rows.type) [column, column + span) of
// `count` rows of a tensor the file stores as Q8_0 blocks, from source row
// `start` on, back to back: each 256 values read as the block_q8_0 rows keep
// them (d * q, d an fp16) and built again as quantizeQ6KBlock rounds them.
// One read per run of rows when they are read whole, else per row.
void requantizeQ8_0Rows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint64_t column,
                        uint64_t span, uint8_t *to) {
  constexpr uint32_t kSourceValues = kQuantFormats[GGUF_FMT_Q80].block_elements,
                     kSourceBytes = kQuantFormats[GGUF_FMT_Q80].block_bytes,
                     kTargetValues = kQuantFormats[GGUF_FMT_Q6K].block_elements,
                     kTargetBytes = kQuantFormats[GGUF_FMT_Q6K].block_bytes;
  static_assert(kTargetValues % kSourceValues == 0, "a Q6_K block is whole Q8_0 blocks");
  if (gguf_format_of(rows.type) != GGUF_FMT_Q6K)
    throw GgufError("Q8_0 rows are built into Q6_K rows alone: " + rows.name);
  if (column % kTargetBytes || span % kTargetBytes)
    throw GgufError("Q6_K rows are built by whole blocks: " + rows.name);
  const uint64_t perRead = span == rows.rowBytes ? count : 1, blocks = span / kTargetBytes,
                 sourcePerBlock = kTargetValues / kSourceValues * kSourceBytes;
  std::vector<uint8_t> source(perRead * blocks * sourcePerBlock);
  std::vector<float> values(perRead * blocks * kTargetValues);
  for (uint64_t row = 0; row < count; row += perRead) {
    rows.file->readData(rows.offset + (start + row) * rows.q8_0RowBytes + column / kTargetBytes * sourcePerBlock,
                        source);
    for (size_t b = 0; b < source.size() / kSourceBytes; ++b) {
      uint16_t scale;
      std::memcpy(&scale, source.data() + b * kSourceBytes, 2);
      const float d = static_cast<float>(std::bit_cast<__fp16>(scale));
      for (uint32_t i = 0; i < kSourceValues; ++i) {
        const auto q = static_cast<int8_t>(source[b * kSourceBytes + 2 + i]);
        values[b * kSourceValues + i] = d * static_cast<float>(q);
      }
    }
    for (uint64_t b = 0; b < perRead * blocks; ++b) {
      if (!gguf::quantizeQ6KBlock(std::span<const float, 256>(values.data() + b * kTargetValues, kTargetValues),
                                  std::span<uint8_t, 210>(to + row * span + b * kTargetBytes, kTargetBytes)))
        throw GgufError(rows.name + " holds a value Q6_K cannot hold");
    }
  }
}

// The float an E4M3 byte holds (OCP FP8: no infinities, a NaN only at
// S.1111.111): 1.mmm * 2^(e - 7), or m * 2^-9 for e 0.
float widenFloat8(uint8_t bits) {
  const int exponent = bits >> 3 & 15, mantissa = bits & 7;
  const float magnitude = exponent == 15 && mantissa == 7 ? std::numeric_limits<float>::quiet_NaN()
                          : exponent                      ? std::ldexp(float(8 + mantissa), exponent - 10)
                                                          : std::ldexp(float(mantissa), -9);
  return bits & 0x80 ? -magnitude : magnitude;
}

// Native BF16 bytes [column, column + span) of `count` rows of E4M3 values
// from source row `start` on, back to back: each value g e4m3 for its rows'
// tensor scale g, the F32 product rounded to the nearest bf16, as the gather
// of FP8 rows rounds its decode (kernels/common/gguf_embedding_formats.h). A
// NaN is refused. One read per run of rows when they are read whole, else
// per row, the values and a scale the plan does not hold each as `read`
// says (a streamed table's row as the blocks it lies in).
void scaleFloat8Rows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint64_t column, uint64_t span,
                     uint8_t *to, SourceRead read) {
  if (column % 2 || span % 2) throw GgufError("bf16 rows are built by whole values: " + rows.name);
  const uint64_t values = span / 2, perRead = span == rows.rowBytes ? count : 1;
  const std::vector<float> g = tensorScales(rows, start, count, read);
  std::vector<uint8_t> source(perRead * values);
  for (uint64_t row = 0; row < count; row += perRead) {
    rows.file->readData(rows.offset + (start + row) * rows.float8RowBytes + column / 2, source, read);
    for (uint64_t i = 0; i < source.size(); ++i) {
      const float value = widenFloat8(source[i]) * g[row + i / values];
      if (std::isnan(value)) throw GgufError(rows.name + " holds a NaN");
      const uint16_t bits = roundBfloat16(value);
      std::memcpy(to + row * span + 2 * i, &bits, 2);
    }
  }
}

// Native NVFP4 bytes [column, column + span) of `count` rows of llama.cpp's
// NVFP4 from source row `start` on, back to back: per 256 elements the 16
// UE4M3 scales of four block_nvfp4 as the E4M3 scales they are (llama.cpp
// reads 0x7F as 0 and ignores bit 7), the row's tensor scale, and the codes with
// element e in the low nibble of byte e / 2 when e is even, else in its high
// one (metal/abi/QuantFormat.h), where a block_nvfp4 holds element j of each
// 16 in the low nibble of byte j and element j + 8 in its high one. Per 64
// elements the same in NVFP4's form of 64-element blocks: its meta unit (the
// E4M3 scales, then g) leads each native block, its codes follow.
void readGgufNvfp4Rows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint64_t column, uint64_t span,
                       uint8_t *to) {
  const QuantFormat &format = nativeFormat(rows);
  const uint64_t gAt = format.meta_bytes - sizeof(float), codesAt = format.meta_bytes;
  const GgmlTypeTraits &blocks = *ggmlTypeTraits(ggml::kNVFP4);
  const uint64_t perNative = format.block_elements / blocks.blockElements, nativeBlocks = span / format.block_bytes,
                 sourceSpan = nativeBlocks * perNative * blocks.blockBytes;
  // One read per run of rows when they are read whole (contiguous in the file), else per row.
  const uint64_t perRead = span == rows.rowBytes ? count : 1;
  std::vector<uint8_t> source(perRead * sourceSpan);
  const std::vector<float> g = tensorScales(rows, start, count);
  for (uint64_t row = 0; row < count; row += perRead) {
    rows.file->readData(rows.offset + (start + row) * rows.ggufNvfp4RowBytes +
                            column / format.block_bytes * perNative * blocks.blockBytes,
                        source);
    for (uint64_t b = 0; b < perRead * nativeBlocks; ++b) {
      uint8_t *out = to + row * span + b * format.block_bytes;
      for (uint64_t q = 0; q < perNative; ++q) {
        const uint8_t *in = source.data() + (b * perNative + q) * blocks.blockBytes;
        for (uint64_t s = 0; s < 4; ++s) {
          const uint8_t *codes = in + 4 + 8 * s;
          out[4 * q + s] = in[s] == 0x7F ? 0 : in[s] & 0x7F;
          // Elements 2 i and 2 i + 1: the low nibbles of bytes 2 i and 2 i + 1 for i < 4, else their high ones.
          uint8_t *pairs = out + codesAt + 32 * q + 8 * s;
          for (uint64_t i = 0; i < 4; ++i) {
            pairs[i] = uint8_t((codes[2 * i] & 15) | (codes[2 * i + 1] & 15) << 4);
            pairs[4 + i] = uint8_t(codes[2 * i] >> 4 | (codes[2 * i + 1] & 0xF0));
          }
        }
      }
      std::memcpy(out + gAt, &g[row + b / nativeBlocks], 4);
    }
  }
}

// Source rows [start, start + run) of `rows`, bytes [column, column + span)
// of each, back to back, by the tensor's reader.
void readSourceRows(const gguf::TensorRows &rows, uint64_t start, uint64_t run, uint64_t column, uint64_t span,
                    uint8_t *out, SourceRead read = SourceRead::Plain) {
  switch (rowReader(rows)) {
  case RowReader::Stored:
    rows.file->readData(rows.offset + start * rows.rowBytes + column, {out, run * span}, read);
    break;
  case RowReader::Safetensors: readSafetensorsRows(rows, start, run, column, span, out, read); break;
  case RowReader::Integer: readIntegerRows(rows, start, run, column, span, out, read); break;
  case RowReader::GgufNvfp4: readGgufNvfp4Rows(rows, start, run, column, span, out); break;
  case RowReader::QuantizedBfloat16: quantizeRows(rows, start, run, column, span, out); break;
  case RowReader::QuantizedFloat16: quantizeFloat16Rows(rows, start, run, column, span, out); break;
  case RowReader::QuantizedQ8_0: requantizeQ8_0Rows(rows, start, run, column, span, out); break;
  case RowReader::QuantizedQ4K: requantizeRows(rows, start, run, column, span, out); break;
  case RowReader::QuantizedQ5K: requantizeRows(rows, start, run, column, span, out); break;
  case RowReader::ScaledFloat8: scaleFloat8Rows(rows, start, run, column, span, out, read); break;
  }
}

// Image rows [first, first + count) of `rows`, bytes [column, column + span)
// of each, back to back, from their column window on. Consecutive source rows
// are read together where the bytes wanted are a whole window of each: a
// windowed tensor's as whole rows, whose window is copied out. Read a window
// at a time, Flint's shared expert down projection (47 layers of two windows
// of 2,048 rows) took 192,846 reads from its UD-Q4_K_XL GGUF and 580,819 from
// its MLX checkpoint (64 GB M5 Pro, 11-19). A column piece of a wide row is
// read row by row, as whole rows would multiply the bytes read.
void readRows(const gguf::TensorRows &rows, uint64_t first, uint64_t count, uint64_t column, uint64_t span,
              uint8_t *to, SourceRead read = SourceRead::Plain) {
  if (!validWindow(rows) || first > rows.rows || count > rows.rows - first || column > rows.imageRowBytes() ||
      span > rows.imageRowBytes() - column)
    throw GgufError("prepared weight rows are out of bounds");
  const bool wholeWindows = span == rows.imageRowBytes();
  column += rows.window * rows.imageRowBytes();
  std::vector<uint8_t> wholeRows;
  for (uint64_t row = 0; row < count;) {
    const uint64_t start = sourceRow(rows, first + row);
    uint64_t run = 1;
    if (wholeWindows)
      while (row + run < count && sourceRow(rows, first + row + run) == start + run) ++run;
    uint8_t *out = to + row * span;
    if (wholeWindows && span != rows.rowBytes) {
      wholeRows.resize(run * rows.rowBytes);
      readSourceRows(rows, start, run, 0, rows.rowBytes, wholeRows.data(), read);
      for (uint64_t r = 0; r < run; ++r) std::memcpy(out + r * span, wholeRows.data() + r * rows.rowBytes + column, span);
    } else {
      readSourceRows(rows, start, run, column, span, out, read);
    }
    row += run;
  }
}

// Value i of `values` of type F32, BF16 or F16 (ggml::k*), and the bytes
// each takes.
uint64_t floatBytes(uint32_t type) { return type == ggml::kF32 ? 4 : 2; }
float floatValue(const uint8_t *values, uint64_t i, uint32_t type) {
  if (type == ggml::kF32) {
    float value;
    std::memcpy(&value, values + 4 * i, 4);
    return value;
  }
  uint16_t bits;
  std::memcpy(&bits, values + 2 * i, 2);
  return widenFloat16(bits, type == ggml::kF16);
}

// Writes the bf16 values `count` F32 (or F16) values of `type` equal: the
// kernels read these tensors as bf16, and loading never rounds a weight.
void narrowToBfloat16(const uint8_t *values, uint64_t count, uint32_t type, uint8_t *to, const std::string &name) {
  for (uint64_t i = 0; i < count; ++i) {
    const float value = floatValue(values, i, type);
    const std::optional<uint16_t> narrowed = exactBfloat16(value);
    if (!narrowed) throw GgufError(name + " is not bf16-exact; it needs an F32 path");
    std::memcpy(to + 2 * i, &*narrowed, 2);
  }
}

// Writes the F32 values `count` BF16 (or, with float16, F16) values equal.
void widenToFloat32(const uint8_t *values, uint64_t count, bool float16, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    uint16_t bits;
    std::memcpy(&bits, values + 2 * i, 2);
    const float widened = widenFloat16(bits, float16);
    std::memcpy(to + 4 * i, &widened, 4);
  }
}

// Writes the F32 values of `rows` rows of `columns` BF16 (or F32) values
// transposed: value c of row r at index c * rows + r.
void transposeToFloat32(const uint8_t *values, uint64_t rows, uint64_t columns, bool bfloat16, uint8_t *to) {
  for (uint64_t r = 0; r < rows; ++r)
    for (uint64_t c = 0; c < columns; ++c) {
      float value;
      if (bfloat16) {
        uint16_t bits;
        std::memcpy(&bits, values + 2 * (r * columns + c), 2);
        value = widenBfloat16(bits);
      } else {
        std::memcpy(&value, values + 4 * (r * columns + c), 4);
      }
      std::memcpy(to + 4 * (c * rows + r), &value, 4);
    }
}

// Writes the F32 1 + w of `count` BF16, F16 or F32 RMSNorm weights w of
// `type`, which transformers stores 1 below the weights the norm multiplies
// by.
void centeredNorm(const uint8_t *values, uint64_t count, uint32_t type, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    const float value = 1.0F + floatValue(values, i, type);
    std::memcpy(to + 4 * i, &value, 4);
  }
}

uint64_t copiedBytes(const gguf::Copy &copy, uint64_t sourceBytes) {
  return gguf::convertedBytes(copy.source, copy.conversion, sourceBytes);
}

uint64_t copyBytes(const gguf::Copy &copy) {
  return copiedBytes(copy, copy.source.rows * copy.source.imageRowBytes());
}

// The tasks that write a copy into image, each of whole rows within
// kLoadStepBytes or, for a wider row, a piece of whole values (whole native
// blocks of the native rows a reader builds; an FP8 table's bf16 rows are
// rows as stored) of one row: a copy as stored reads in place, a converted
// one through a staging vector of the task's own. A transposed copy writes
// every row's values into each of its rows, so it is one task of all its
// rows, within kLoadStepBytes.
void addCopyTasks(uint8_t *image, const gguf::Copy &copy, std::vector<std::function<void()>> &tasks) {
  const gguf::TensorRows &rows = copy.source;
  if (copy.conversion == gguf::Conversion::TransposeToFloat32) {
    const uint64_t bytes = rows.rows * rows.imageRowBytes(), valueBytes = rows.type == ggml::kBF16 ? 2 : 4;
    if (bytes > kLoadStepBytes || rows.imageRowBytes() % valueBytes)
      throw GgufError("a transposed copy is not whole values within one step: " + rows.name);
    tasks.push_back([&copy, image, bytes, valueBytes] {
      const gguf::TensorRows &rows = copy.source;
      std::vector<uint8_t> staging(bytes);
      readRows(rows, 0, rows.rows, 0, rows.imageRowBytes(), staging.data());
      transposeToFloat32(staging.data(), rows.rows, rows.imageRowBytes() / valueBytes, valueBytes == 2,
                         image + copy.destination);
    });
    return;
  }
  const RowReader reader = rowReader(rows);
  const uint64_t unit =
      reader == RowReader::Stored || reader == RowReader::ScaledFloat8 ? 4 : nativeFormat(rows).block_bytes;
  const uint64_t span = std::min<uint64_t>(rows.rowBytes, kLoadStepBytes / unit * unit);
  const uint64_t batch = span == rows.rowBytes ? kLoadStepBytes / rows.rowBytes : 1;
  for (uint64_t first = 0; first < rows.rows; first += batch) {
    const uint64_t count = std::min(batch, rows.rows - first);
    for (uint64_t column = 0; column < rows.rowBytes; column += span) {
      const uint64_t width = std::min(span, rows.rowBytes - column);
      uint8_t *to = image + copy.destination + copiedBytes(copy, first * rows.rowBytes + column);
      tasks.push_back([&copy, first, count, column, width, to] {
        const gguf::TensorRows &rows = copy.source;
        if (copy.conversion == gguf::Conversion::None) {
          readRows(rows, first, count, column, width, to);
          return;
        }
        std::vector<uint8_t> staging(count * width);
        readRows(rows, first, count, column, width, staging.data());
        switch (copy.conversion) {
        case gguf::Conversion::NarrowToBfloat16:
          narrowToBfloat16(staging.data(), count * width / floatBytes(rows.type), rows.type, to, rows.name);
          break;
        case gguf::Conversion::WidenToFloat32:
          widenToFloat32(staging.data(), count * width / 2, rows.type == ggml::kF16, to);
          break;
        case gguf::Conversion::CenteredNorm:
          centeredNorm(staging.data(), count * width / floatBytes(rows.type), rows.type, to);
          break;
        case gguf::Conversion::Decay: {
          // An F16 A_log's F32 values, which the decay takes as an F32 one's.
          const uint64_t values = count * width / floatBytes(rows.type);
          std::vector<uint8_t> widened(rows.type == ggml::kF16 ? values * 4 : 0);
          if (rows.type == ggml::kF16) widenToFloat32(staging.data(), values, true, widened.data());
          writeGdnDecay(widened.empty() ? staging.data() : widened.data(), values, rows.type == ggml::kBF16, to);
          break;
        }
        case gguf::Conversion::DequantizeToFloat32: // decoded on the GPU (addDecodedChunks)
        case gguf::Conversion::TransposeToFloat32:  // one task of its own (above)
        case gguf::Conversion::None: break;
        }
      });
    }
  }
}

// The plane0, plane1 and meta bytes of a [rows, columns] tensor in format.
std::array<uint64_t, 3> planeBytes(const QuantFormat &format, uint64_t rows, uint64_t columns) {
  const GgufPlaneBytes bytes = ggufPlaneBytes(format, rows, columns);
  return {bytes.plane0, bytes.plane1, bytes.meta};
}

// Where a repack's plane0, plane1 and meta start in the image.
std::array<uint64_t, 3> planeOffsets(const gguf::Repack &repack) {
  return {repack.plane0, repack.plane1, repack.meta};
}

// The rows and columns of one repack step and its staging: complete rows
// where they fit, so one read and one submission cover many plane tiles;
// very wide rows split within the same bound.
struct RepackChunk {
  uint64_t rows = 0, columns = 0, inputBytes = 0;
};

RepackChunk repackChunk(const gguf::Repack &repack) {
  const QuantFormat &format = kQuantFormats[repack.format];
  RepackChunk chunk;
  chunk.columns = std::min<uint64_t>(repack.columns,
      kGgufRepackStagingBytes / (QUANT_TILE_ROWS * ggufRowBytes(format, kGgufBlockColumns)) * kGgufBlockColumns);
  if (!chunk.columns) throw GgufError("weight row exceeds the repack staging");
  const uint64_t tileBytes = QUANT_TILE_ROWS * ggufRowBytes(format, chunk.columns);
  chunk.rows = chunk.columns == repack.columns
      ? std::min<uint64_t>(repack.rows, kGgufRepackStagingBytes / tileBytes * QUANT_TILE_ROWS)
      : QUANT_TILE_ROWS;
  chunk.inputBytes = chunk.rows * ggufRowBytes(format, chunk.columns);
  return chunk;
}

// A repack's plan within an image of imageBytes: its format, tile-aligned
// shape, sources of its row width and planes inside the image.
void requireRepack(const gguf::Repack &repack, uint64_t imageBytes) {
  if (repack.format >= GGUF_FMT_COUNT || !repack.rows || repack.rows % QUANT_TILE_ROWS || !repack.columns ||
      repack.columns % ggufColumnUnit(kQuantFormats[repack.format]))
    throw GgufError("invalid prepared weight repack");
  const QuantFormat &format = kQuantFormats[repack.format];
  const uint64_t rowBytes = ggufRowBytes(format, repack.columns);
  uint64_t sourceRows = 0;
  for (const gguf::TensorRows &rows : repack.sources) {
    if (!validWindow(rows) || rows.imageRowBytes() != rowBytes)
      throw GgufError("invalid prepared weight source size");
    sourceRows += rows.rows;
  }
  if (sourceRows > repack.rows) throw GgufError("invalid prepared weight source size");
  // A format without plane1 has an empty plane1 at offset 0.
  const auto offsets = planeOffsets(repack);
  const auto sizes = planeBytes(format, repack.rows, repack.columns);
  for (size_t plane = 0; plane < sizes.size(); ++plane) requireRange(offsets[plane], sizes[plane], imageBytes);
}

// A chunk of an image's GPU writes: `stage` reads its rows into a staging
// buffer's host bytes on the load threads, and
// the dispatch of `pipeline` writes them from there into the image, the
// staging buffer bound at index `input` beside `buffers`.
struct GpuChunk {
  std::function<void(uint8_t *host)> stage;
  std::string pipeline;
  uint32_t input = 0;
  std::vector<metal::BufferBinding> buffers;
  uint32_t paramsIndex = 0;
  std::vector<uint8_t> params;
  uint64_t items = 0;
};

// The rows a load thread reads at once into a chunk's staging. A chunk is one
// tensor's rows, at most kGgufRepackStagingBytes, so this sets how many reads
// a chunk keeps in flight: 4 MiB reads left the 27B GGUF's small tensors at
// 2-3, and the layers read 4.6-5.0 GB/s against the SSD's 6.6-7. Cold loads
// by read size, two each (M5 Max 32-core, internal SSD; 27B MLX, then 27B
// UD-Q4_K_M GGUF): 4 MiB 4.49, 4.59 / 4.87, 4.69 s; 2 MiB 3.82, 3.86 / 4.25,
// 4.11; 1 MiB 3.57, 3.39 / 3.69, 3.83; 512 KiB 3.59, 3.63 / 3.85, 3.92;
// 256 KiB 4.08, 4.12 / 4.23, 4.24. Staging several chunks together in rounds
// of 64 or 128 MiB with 4 MiB reads gave 4.30, 4.19 and 4.50, 4.21 / 4.74,
// 4.48 and 4.52, 4.46 s, for four times the staging memory.
constexpr uint64_t kChunkReadBytes = 1 << 20;

template <class Params>
std::vector<uint8_t> paramBytes(const Params &params) {
  std::vector<uint8_t> bytes(sizeof(params));
  std::memcpy(bytes.data(), &params, sizeof(params));
  return bytes;
}

// A repack's chunks: threads read a chunk's rows into the staging, and the
// GPU writes their planes in place into image.
void addRepackChunks(metal::MetalBackend &backend, const metal::MetalBuffer &image, const gguf::Repack &repack,
                     const RepackChunk &chunk, std::vector<GpuChunk> &chunks) {
  const QuantFormat &format = kQuantFormats[repack.format];
  const auto offsets = planeOffsets(repack);
  for (uint64_t firstRow = 0; firstRow < repack.rows; firstRow += chunk.rows) {
    const uint64_t rows = std::min(chunk.rows, repack.rows - firstRow);
    for (uint64_t firstColumn = 0; firstColumn < repack.columns; firstColumn += chunk.columns) {
      const uint64_t columns = std::min(chunk.columns, repack.columns - firstColumn);
      const uint64_t chunkRowBytes = ggufRowBytes(format, columns);
      const uint64_t column = ggufRowBytes(format, firstColumn);
      // A plane is [rows / QUANT_TILE_ROWS][units][QUANT_TILE_ROWS] tiles and
      // a chunk starts on a tile: after the planes of the rows above it and,
      // in its tile rows, of the columns before it. The kernel writes plane1
      // and meta at their distances from plane0, which the planner placed
      // after it; a format without plane1 writes none.
      const auto lengths = planeBytes(format, rows, columns);
      const auto above = planeBytes(format, firstRow, repack.columns);
      const auto before = planeBytes(format, QUANT_TILE_ROWS, firstColumn);
      std::array<uint64_t, 3> at;
      for (size_t plane = 0; plane < at.size(); ++plane) at[plane] = offsets[plane] + above[plane] + before[plane];
      const uint64_t extent = at[2] + lengths[2] - at[0];
      if ((lengths[1] && at[1] < at[0]) || at[2] < at[0] || extent > std::numeric_limits<uint32_t>::max())
        throw GgufError("a repack's planes do not follow its plane0 within 4 GiB");
      GgufRepackParams params{};
      params.rows = static_cast<uint32_t>(rows);
      params.input_size = static_cast<uint32_t>(columns);
      params.fmt = repack.format;
      params.src_row_bytes = static_cast<uint32_t>(chunkRowBytes);
      params.dst_plane1 = lengths[1] ? static_cast<uint32_t>(at[1] - at[0]) : 0;
      params.dst_meta = static_cast<uint32_t>(at[2] - at[0]);
      // The sources' rows in image order, then zero rows, a task for each
      // run of rows within kChunkReadBytes (all of a source's that reads
      // its codes' columns, readsCodeColumns).
      const auto stage = [&repack, firstRow, rows, column, chunkRowBytes](uint8_t *host) {
        struct Read {
          const gguf::TensorRows *tensor;
          uint64_t first, count;
          uint8_t *to;
        };
        std::vector<Read> reads;
        const uint64_t batch = std::max<uint64_t>(1, kChunkReadBytes / chunkRowBytes);
        uint64_t start = 0;
        for (const gguf::TensorRows &tensor : repack.sources) {
          const uint64_t begin = std::max(firstRow, start), end = std::min(firstRow + rows, start + tensor.rows);
          const uint64_t perRead = readsCodeColumns(tensor) ? rows : batch;
          for (uint64_t row = begin; row < end; row += perRead)
            reads.push_back(
                {&tensor, row - start, std::min(perRead, end - row), host + (row - firstRow) * chunkRowBytes});
          start += tensor.rows;
        }
        parallelFor(reads.size(), [&](size_t index, unsigned) {
          const Read &read = reads[index];
          readRows(*read.tensor, read.first, read.count, column, chunkRowBytes, read.to);
        });
        if (start < firstRow + rows) {
          const uint64_t zero = std::max(start, firstRow);
          std::memset(host + (zero - firstRow) * chunkRowBytes, 0, (firstRow + rows - zero) * chunkRowBytes);
        }
      };
      // One thread per row and 32-column group, rounded up to whole
      // threadgroups: an odd number of 64-row tiles by an odd number of
      // 64-column spans leaves half a threadgroup, which the kernel bounds.
      chunks.push_back({stage, "gguf_repack", 0, {{1, backend.view(image, at[0], extent)}}, 2, paramBytes(params),
                        rows * (columns / 32)});
    }
  }
}

// The rows of a DequantizeToFloat32 copy that one run decodes: as many as the
// staging holds, whose elements the gather's 32-bit index counts (no format
// holds more than eight in a byte).
uint64_t decodedRun(const gguf::Copy &copy) {
  const gguf::TensorRows &rows = copy.source;
  const uint64_t run = std::min(rows.rows, kGgufRepackStagingBytes / rows.rowBytes);
  if (!run) throw GgufError("weight row exceeds the repack staging: " + rows.name);
  return run;
}

// A DequantizeToFloat32 copy's chunks: runs of its rows as stored staged,
// each gathered on the GPU (kernels/shared/embedding.metal,
// gguf_embed_f32_<format>) into the F32 values of its format's decode, the
// run's rows by their ids in `ids` (0, 1, ...).
void addDecodedChunks(metal::MetalBackend &backend, const metal::MetalBuffer &image, const gguf::Copy &copy,
                      const metal::MetalBuffer &ids, std::vector<GpuChunk> &chunks) {
  const gguf::TensorRows &rows = copy.source;
  const uint64_t columns = gguf::decodedColumns(rows), run = decodedRun(copy);
  const QuantFormat &format = kQuantFormats[gguf_format_of(rows.type)];
  for (uint64_t first = 0; first < rows.rows; first += run) {
    const uint64_t count = std::min(run, rows.rows - first);
    const GgufEmbedParams params{static_cast<uint32_t>(count), static_cast<uint32_t>(count),
                                 static_cast<uint32_t>(columns)};
    const metal::MetalBuffer output = backend.view(image, copy.destination + first * columns * sizeof(float),
                                                   count * columns * sizeof(float));
    // A task for each run of rows within kChunkReadBytes.
    const auto stage = [&rows, first, count](uint8_t *host) {
      const uint64_t batch = std::max<uint64_t>(1, kChunkReadBytes / rows.rowBytes);
      parallelFor((count + batch - 1) / batch, [&](size_t index, unsigned) {
        const uint64_t row = index * batch;
        readRows(rows, first + row, std::min(batch, count - row), 0, rows.rowBytes, host + row * rows.rowBytes);
      });
    };
    chunks.push_back({stage, std::string("gguf_embed_f32_") + format.name, 1, {{0, ids}, {2, output}}, 3,
                      paramBytes(params), count * columns});
  }
}

} // namespace

namespace {

// Which format a tensor's values are asked to be exactly (exactly).
enum class Exactly : uint8_t { Mxfp8, Bfloat16 };

// Whether every run of `run` of a tensor's `values` values of `valueBytes`
// bytes at data offset `offset` of `file` holds `exact`'s question, read in
// chunks on a thread per core. A start plans its target several times, its
// sizing's (model/ModelSizing.hpp) and its load's, each from a source of its
// own on the same unchanged file (WeightSource::checkUnchanged). So the cache
// is the process's, a file known by its identity whatever source holds it,
// and each tensor's values are read once for each question, the first time a
// plan asks.
bool exactly(const WeightSource &file, uint64_t offset, uint64_t values, uint64_t valueBytes, uint64_t run,
             Exactly question, const std::function<bool(const uint8_t *)> &exact) {
  static std::mutex mutex;
  static std::map<std::tuple<std::array<int64_t, 5>, uint64_t, Exactly>, bool> known;
  const std::tuple key{file.identity(), offset, question};
  {
    const std::lock_guard lock(mutex);
    if (const auto found = known.find(key); found != known.end()) return found->second;
  }
  if (values % run) return false;
  const uint64_t chunkValues = kChunkReadBytes / valueBytes / run * run;
  std::atomic<bool> holds = true;
  parallelFor((values + chunkValues - 1) / chunkValues, [&](size_t chunk, unsigned) {
    if (!holds.load(std::memory_order_relaxed)) return;
    const uint64_t first = chunk * chunkValues, count = std::min(chunkValues, values - first);
    std::vector<uint8_t> bytes(count * valueBytes);
    file.readData(offset + first * valueBytes, bytes);
    for (uint64_t at = 0; at < count && holds.load(std::memory_order_relaxed); at += run)
      if (!exact(bytes.data() + at * valueBytes)) holds.store(false, std::memory_order_relaxed);
  });
  const std::lock_guard lock(mutex);
  known.emplace(key, holds.load());
  return holds;
}

} // namespace

bool exactlyMxfp8(const WeightSource &file, uint64_t offset, uint64_t values, uint32_t type) {
  if (type != ggml::kBF16 && type != ggml::kF16) throw GgufError("not a 16-bit float tensor in " + file.path().string());
  constexpr uint64_t kBlock = 32;
  const bool float16 = type == ggml::kF16;
  return exactly(file, offset, values, 2, kBlock, Exactly::Mxfp8, [float16](const uint8_t *bytes) {
    std::array<float, kBlock> block;
    std::array<uint8_t, kBlock + 1> encoded;
    for (uint64_t i = 0; i < kBlock; ++i) {
      uint16_t bits;
      std::memcpy(&bits, bytes + 2 * i, 2);
      block[i] = widenFloat16(bits, float16);
    }
    return gguf::mxfp8Block(block, encoded) && encoded[0] <= kMaxMxfp8Exponent;
  });
}

bool exactlyBfloat16(const WeightSource &file, uint64_t offset, uint64_t values) {
  return exactly(file, offset, values, 4, 1, Exactly::Bfloat16, [](const uint8_t *bytes) {
    float value;
    std::memcpy(&value, bytes, 4);
    return exactBfloat16(value).has_value();
  });
}

void readRepackRows(const gguf::Repack &repack, uint64_t first, uint64_t count, uint8_t *to, SourceRead read) {
  uint64_t sourceRows = 0;
  for (const gguf::TensorRows &tensor : repack.sources) sourceRows += tensor.rows;
  if (first > sourceRows || count > sourceRows - first) throw GgufError("repack rows are out of bounds");
  const uint64_t rowBytes = quant_stored_row_bytes(repack.format, repack.columns);
  uint64_t start = 0;
  for (const gguf::TensorRows &tensor : repack.sources) {
    const uint64_t begin = std::max(first, start), end = std::min(first + count, start + tensor.rows);
    if (begin < end)
      readRows(tensor, begin - start, end - begin, 0, rowBytes, to + (begin - first) * rowBytes, read);
    start += tensor.rows;
  }
}

bool readsWholeSources(const gguf::Repack &repack) {
  return std::ranges::any_of(repack.sources, [](const gguf::TensorRows &rows) { return readsCodeColumns(rows); });
}

std::optional<FileRows> storedRepackRows(const gguf::Repack &repack, uint64_t first, uint64_t count) {
  const uint64_t rowBytes = ggufRowBytes(kQuantFormats[repack.format], repack.columns);
  uint64_t start = 0;
  for (const gguf::TensorRows &tensor : repack.sources) {
    if (first >= start && first - start < tensor.rows) {
      const uint64_t row = first - start;
      // A permutation (RowOrder) leaves single rows where they are.
      if (count > tensor.rows - row || rowReader(tensor) != RowReader::Stored || tensor.rowBytes != rowBytes ||
          !tensor.file || (count > 1 && (tensor.order.from < row + count || tensor.order.reversed)))
        return std::nullopt;
      return FileRows{tensor.file, tensor.file->dataOffset() + tensor.offset + sourceRow(tensor, row) * rowBytes};
    }
    start += tensor.rows;
  }
  throw GgufError("repack rows are out of bounds");
}

std::optional<std::array<PlaneRows, 3>> storedPlanes(const gguf::Repack &repack) {
  if (repack.sources.size() != 1) return std::nullopt;
  const gguf::TensorRows &rows = repack.sources.front();
  const uint32_t id = gguf_format_of(rows.type);
  if (rowReader(rows) != RowReader::Safetensors ||
      !(quant_affine_format(id) || id == GGUF_FMT_MXFP4 || id == GGUF_FMT_MXFP8) ||
      rows.order.from != UINT64_MAX ||
      rows.windows != 1 || rows.rows != repack.rows ||
      rows.rowBytes != ggufRowBytes(kQuantFormats[repack.format], repack.columns))
    return std::nullopt;
  const QuantFormat &format = nativeFormat(rows);
  const StoredBlock block = storedBlock(id, format);
  const uint64_t blocks = rows.rowBytes / format.block_bytes;
  // Plane rows of `bytes` a native block, row 0 the tensor's row rows.first.
  const auto plane = [&](const SourceTensor *tensor, uint64_t bytes) {
    if (!tensor || !bytes) return PlaneRows{};
    return PlaneRows{tensor->file, tensor->file->dataOffset() + tensor->offset + rows.first * blocks * bytes,
                     blocks * bytes};
  };
  const gguf::SafetensorsSource &source = rows.safetensors;
  return std::array{plane(source.codes, block.codes), plane(source.scales, block.scales),
                    plane(source.biases, quant_affine_format(id) ? block.scales : 0)};
}

void validateStoredPlanes(const gguf::Repack &repack) {
  if (repack.format != GGUF_FMT_MXFP8) return;
  const auto planes = storedPlanes(repack);
  if (!planes) return;
  const PlaneRows &scales = (*planes)[1];
  if (!scales.file) throw GgufError("missing MXFP8 scales of " + repack.sources.front().name);
  const uint64_t bytes = repack.rows * scales.rowBytes;
  std::vector<uint8_t> buffer(std::min(kChunkReadBytes, bytes));
  for (uint64_t at = 0; at < bytes; at += buffer.size()) {
    const auto part = std::span(buffer).first(std::min(kChunkReadBytes, bytes - at));
    scales.file->readFile(scales.offset + at, part);
    requireMxfp8Scales(part, repack.sources.front().name);
  }
}

void writeGgufImage(metal::MetalBackend &backend, const metal::MetalBuffer &image, const gguf::Image &plan) {
  const std::span<uint8_t> destination = contentsOf(image);
  if (destination.size() != plan.bytes) throw GgufError("GGUF image size differs from its plan");
  std::vector<std::pair<uint64_t, uint64_t>> extents;
  for (const gguf::Fill &fill : plan.fills) extents.emplace_back(fill.offset, fill.bytes.size());
  // Copies the CPU converts read whole 4-byte values; the GPU decodes the
  // others from their rows as stored. Only a transposed copy reads a column
  // window of its rows.
  std::vector<const gguf::Copy *> decoded;
  uint64_t staging = 0, ids = 0;
  for (const gguf::Copy &copy : plan.copies) {
    const bool decodes = copy.conversion == gguf::Conversion::DequantizeToFloat32;
    if (!copy.source.rows || !copy.source.rowBytes || !validWindow(copy.source) ||
        (copy.source.windows != 1 && copy.conversion != gguf::Conversion::TransposeToFloat32) ||
        (copy.conversion != gguf::Conversion::None && !decodes && copy.source.rowBytes % 4))
      throw GgufError("invalid prepared weight copy");
    extents.emplace_back(copy.destination, copyBytes(copy));
    if (!decodes) continue;
    decoded.push_back(&copy);
    staging = std::max(staging, decodedRun(copy) * copy.source.rowBytes);
    ids = std::max(ids, decodedRun(copy));
  }
  std::vector<RepackChunk> chunks;
  for (const gguf::Repack &repack : plan.repacks) {
    requireRepack(repack, plan.bytes);
    const auto offsets = planeOffsets(repack);
    const auto sizes = planeBytes(kQuantFormats[repack.format], repack.rows, repack.columns);
    for (size_t plane = 0; plane < sizes.size(); ++plane) extents.emplace_back(offsets[plane], sizes[plane]);
    chunks.push_back(repackChunk(repack));
    staging = std::max(staging, chunks.back().inputBytes);
  }
  zeroUnwritten(destination, std::move(extents));
  for (const gguf::Fill &fill : plan.fills)
    std::memcpy(destination.data() + fill.offset, fill.bytes.data(), fill.bytes.size());
  // Copies keep their source precision and never pass through a
  // quantization operation.
  std::vector<std::function<void()>> tasks;
  for (const gguf::Copy &copy : plan.copies)
    if (copy.conversion != gguf::Conversion::DequantizeToFloat32) addCopyTasks(destination.data(), copy, tasks);
  parallelFor(tasks.size(), [&](size_t index, unsigned) { tasks[index](); });
  if (plan.repacks.empty() && decoded.empty()) return;
  metal::MetalBuffer rowIds;
  if (!decoded.empty()) {
    rowIds = backend.allocateBuffer(ids * sizeof(uint32_t), metal::BufferStorage::Shared, "load/row-ids");
    auto *id = static_cast<uint32_t *>(rowIds.contents());
    for (uint32_t row = 0; row < ids; ++row) id[row] = row;
  }
  std::vector<GpuChunk> gpuChunks;
  for (size_t i = 0; i < plan.repacks.size(); ++i)
    addRepackChunks(backend, image, plan.repacks[i], chunks[i], gpuChunks);
  for (const gguf::Copy *copy : decoded) addDecodedChunks(backend, image, *copy, rowIds, gpuChunks);
  // Two staging buffers serve every repack and decoded copy of the image,
  // one while a single chunk has nothing to overlap.
  std::array<metal::MetalBuffer, 2> inputs;
  for (size_t i = 0; i < std::min<size_t>(2, gpuChunks.size()); ++i)
    inputs[i] = backend.allocateBuffer(staging, metal::BufferStorage::Shared, "load/rows");
  pipelineChunks(
      gpuChunks.size(),
      [&](size_t index, unsigned buffer) {
        gpuChunks[index].stage(static_cast<uint8_t *>(inputs[buffer].contents()));
      },
      [&](size_t index, unsigned buffer) {
        const GpuChunk &chunk = gpuChunks[index];
        decltype(metal::ComputeDispatch::buffers) buffers;
        buffers.insert(buffers.end(), chunk.buffers.begin(), chunk.buffers.end());
        buffers.push_back({chunk.input, inputs[buffer]});
        const metal::ComputeDispatch dispatch{chunk.pipeline,
                                              std::move(buffers),
                                              {{chunk.paramsIndex, chunk.params.data(), chunk.params.size()}},
                                              {(chunk.items + 255) / 256, 1, 1},
                                              {256, 1, 1}};
        return backend.submitCommandAsync(std::span<const metal::ComputeDispatch>(&dispatch, 1));
      });
}

WeightFile loadImage(metal::MetalBackend &backend, WeightImages &images, std::string_view prefix,
                     std::shared_ptr<const gguf::Image> plan, std::function<void()> checkUnchanged) {
  ImagePlan image{std::string(prefix) + plan->name, plan->magic, plan->layer, plan->type, plan->bytes,
                  [&backend, plan, checkUnchanged = std::move(checkUnchanged)](std::span<uint8_t>,
                                                                               const metal::MetalBuffer &buffer) {
                    writeGgufImage(backend, buffer, *plan);
                    checkUnchanged();
                  },
                  plan->residentBytes, std::shared_ptr<const std::vector<gguf::Fill>>(plan, &plan->fills),
                  gguf::imageFormats(*plan)};
  return images.load(std::move(image));
}

WeightFileRecord imageRecord(const WeightImages &images, std::string_view prefix, const gguf::Image &plan) {
  return {std::string(prefix) + plan.name, plan.magic, plan.layer, plan.type, plan.residentBytes,
          images.contentIdentity(), gguf::imageFormats(plan)};
}

} // namespace splash::model

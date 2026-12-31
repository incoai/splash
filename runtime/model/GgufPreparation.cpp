#include "MuseTable.hpp"
#include "model/GgufPreparation.hpp"

#include "Bfloat16.hpp"
#include "Checked.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/GgufRepack.h"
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
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

using gguf::RowOrigin;

static_assert(kGgufRepackStagingBytes <= std::numeric_limits<uint32_t>::max());

uint64_t sourceRow(const gguf::TensorRows &rows, uint64_t row) {
  const gguf::RowOrder &order = rows.order;
  if (order.reversed) return rows.first + rows.rows - 1 - row;
  // A head's first rows are its pairs' firsts (the source's even rows), the rest their seconds.
  if (const uint64_t head = order.pairedHeadRows) {
    if (head % 2 || rows.rows % head) throw GgufError("invalid weight row permutation");
    const uint64_t at = row % head, half = head / 2;
    return rows.first + row - at + (at < half ? 2 * at : 2 * (at - half) + 1);
  }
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

bool validWindow(const gguf::TensorRows &rows) {
  return rows.windows && rows.window < rows.windows && rows.rowBytes % rows.windows == 0;
}

void requireRange(uint64_t offset, uint64_t bytes, uint64_t available) {
  if (offset > available || bytes > available - offset)
    throw GgufError("prepared weight section is out of bounds");
}

// Whether the reader reads whole rows of codes stored along the weight's columns, so that a repack reads all of a
// chunk's rows at once.
bool readsCodeColumns(const gguf::TensorRows &rows) {
  return rows.origin == RowOrigin::Integer && rows.safetensors.layout != gguf::IntegerLayout::Rows;
}

const QuantFormat &nativeFormat(const gguf::TensorRows &rows) {
  const uint32_t format = gguf_format_of(rows.type);
  if (!gguf::safetensorsFormat(format))
    throw GgufError("not a format the loader builds: " + rows.name);
  return kQuantFormats[format];
}

// The tensor scale g of source rows [start, start + count): scaleValues per row, 1 for rows without one.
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

// Bytes a native block takes from the codes and from the scales tensor (an affine one's biases as many again).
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

// quant_mxfp8_scale multiplies by 2^(e - 119), infinite from e = 247 even for a block of zero codes.
constexpr uint8_t kMaxMxfp8Exponent = 246;

void requireMxfp8Scales(std::span<const uint8_t> scales, const std::string &name) {
  uint8_t largest = 0;
  for (uint8_t e : scales) largest = std::max(largest, e);
  if (largest > kMaxMxfp8Exponent) throw GgufError("non-finite MXFP8 coefficient of " + name);
}

// Rounds MLX's F16 scales or biases in place to the nearest bf16 (ties to even), the type native blocks hold.
void roundToBfloat16(std::span<uint8_t> values) {
  for (uint64_t at = 0; at < values.size(); at += 2) {
    uint16_t bits;
    std::memcpy(&bits, values.data() + at, 2);
    bits = roundBfloat16(widenFloat16(bits, true));
    std::memcpy(values.data() + at, &bits, 2);
  }
}

// `count` native source rows from `start` on, built from a quantized safetensors tensor's tensors (block layouts:
// metal/abi/QuantFormat.h).
void readSafetensorsRows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint8_t *to, SourceRead read) {
  const QuantFormat &format = nativeFormat(rows);
  const uint32_t id = gguf_format_of(rows.type);
  const bool affine = quant_affine_format(id), float16 = rows.safetensors.scalesFloat16;
  const uint64_t block = format.block_bytes, groups = rows.rowBytes / block, blocks = count * groups;
  const auto [codes, scaleBytes] = storedBlock(id, format);
  if (rows.rowBytes % block) throw GgufError("quantized safetensors rows are read by whole blocks: " + rows.name);
  // scale.blocks scales a source row; a row of several source rows' windows takes each one's in turn.
  if (rows.scale.blocks && groups % rows.scale.blocks)
    throw GgufError("block scales of " + rows.name + " do not match its rows' blocks");
  std::vector<uint8_t> codeBytes(blocks * codes), scales(blocks * scaleBytes), biases(affine ? blocks * 2 : 0);
  const std::vector<float> g = tensorScales(rows, start, count, read);
  const uint64_t scalesPerRow = scaleValues(rows.scale), at = start * groups;
  rows.safetensors.codes->read(at * codes, codeBytes, read);
  if (scaleBytes) rows.safetensors.scales->read(at * scaleBytes, scales, read);
  if (id == GGUF_FMT_MXFP8) requireMxfp8Scales(scales, rows.name);
  if (affine) rows.safetensors.biases->read(at * 2, biases, read);
  if (float16) {
    roundToBfloat16(scales);
    roundToBfloat16(biases);
  }
  for (uint64_t b = 0; b < blocks; ++b) {
    uint8_t *out = to + b * block;
    const uint8_t *in = codeBytes.data() + b * codes;
    const float scale = g[b / groups * scalesPerRow + b % groups % scalesPerRow];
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

void widenToFloat32(const uint8_t *values, uint64_t count, bool float16, void *to) {
  for (uint64_t i = 0; i < count; ++i) {
    uint16_t bits;
    std::memcpy(&bits, values + 2 * i, 2);
    const float widened = widenFloat16(bits, float16);
    std::memcpy(static_cast<uint8_t *>(to) + 4 * i, &widened, 4);
  }
}

// Bit for bit as mlx.core.quantize rounds to 4 bits. No early exit, so the loops vectorize.
void quantizeAffineGroup(const float *values, uint8_t *block, const std::string &name) {
  const std::span<const float, 64> w(values, 64);
  bool finite = true;
  for (float value : w) finite &= std::isfinite(value);
  if (!finite) throw GgufError(name + " holds a non-finite value");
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

constexpr uint32_t kQ8_0BlockValues = kQuantFormats[GGUF_FMT_Q80].block_elements;

// AWQ packs eight 4-bit codes a word: row 8 w + i of word w is at bits 4 kAwqOrder[i].
constexpr std::array<uint32_t, 8> kAwqOrder{0, 4, 1, 5, 2, 6, 3, 7};
// Bytes one read takes of codes stored along the columns, and the weight rows a thread puts in place at a time.
constexpr uint64_t kIntegerSliceBytes = 4 << 20;
constexpr uint64_t kIntegerBlockRows = 256;

// Native zero-point rows from an integer tensor: value = s (code - z), a group's z in the zero bits of its FP32 s
// (QUANT_ZERO_POINT_BITS). Refuses act-order groups (g_idx) that would need the columns permuted.
void readIntegerRows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint8_t *to, SourceRead read) {
  using gguf::IntegerLayout;
  const uint32_t id = gguf_format_of(rows.type);
  const QuantFormat &format = kQuantFormats[id];
  const gguf::SafetensorsSource &source = rows.safetensors;
  const SourceTensor &codes = *source.codes, &scales = *source.scales;
  const uint32_t bits = quant_affine_bits(id), perWord = 32 / bits, mask = (1u << bits) - 1;
  const uint64_t group = format.block_elements, block = format.block_bytes, codeBytes = group * bits / 8;
  if (rows.rowBytes % block || !source.group || codes.shape.size() != 2 || scales.shape.size() != 2)
    throw GgufError("integer rows are read by whole groups: " + rows.name);
  const bool byRows = source.layout == IntegerLayout::Rows, awq = source.layout == IntegerLayout::Awq;
  const uint64_t groups = rows.rowBytes / block, columns = groups * group;
  const uint64_t moduleRows = byRows ? codes.shape[0] : awq ? codes.shape[1] * perWord : codes.shape[1];
  const uint64_t sourceGroups = byRows ? scales.shape[1] : scales.shape[0];
  if (start > moduleRows || count > moduleRows - start)
    throw GgufError("integer rows are out of bounds: " + rows.name);
  std::vector<uint64_t> groupOf(groups);
  std::vector<int32_t> index(source.groups ? columns : 0);
  if (source.groups) source.groups->read(0, {reinterpret_cast<uint8_t *>(index.data()), columns * 4}, read);
  for (uint64_t g = 0; g < groups; ++g) {
    groupOf[g] = g * group / source.group;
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
  // Codes stored along the columns make a row's bit string a word at a time: a word of GPTQ's, or eight of AWQ's.
  if (byRows) {
    std::vector<uint8_t> packed(count * groups * codeBytes);
    codes.read(start * groups * codeBytes, packed, read);
    for (uint64_t b = 0; b < count * groups; ++b)
      std::memcpy(to + b * block + 4, packed.data() + b * codeBytes, codeBytes);
  } else {
    const uint64_t rowWords = codes.shape[1], columnsPerPacked = awq ? 1 : perWord, unit = perWord / columnsPerPacked;
    const uint64_t packedRows = columns / columnsPerPacked;
    const uint64_t slice = std::max<uint64_t>(1, kIntegerSliceBytes / (rowWords * 4 * unit)) * unit;
    std::vector<uint32_t> words;
    for (uint64_t p0 = 0; p0 < packedRows; p0 += slice) {
      const uint64_t n = std::min(slice, packedRows - p0);
      words.resize(n * rowWords);
      codes.read(p0 * rowWords * 4, {reinterpret_cast<uint8_t *>(words.data()), words.size() * 4}, read);
      parallelFor((count + kIntegerBlockRows - 1) / kIntegerBlockRows, [&](size_t blockIndex, unsigned) {
        for (uint64_t r = blockIndex * kIntegerBlockRows; r < std::min(count, (blockIndex + 1) * kIntegerBlockRows); ++r) {
          const uint64_t row = start + r, shift = 4 * kAwqOrder[row % 8];
          for (uint64_t p = 0; p < n; p += unit) {
            uint32_t word = awq ? 0 : words[p * rowWords + row];
            if (awq)
              for (uint32_t i = 0; i < 8; ++i) word |= ((words[(p + i) * rowWords + row / 8] >> shift) & 15) << (4 * i);
            const uint64_t k = (p0 + p) * columnsPerPacked;   // the word's first column
            std::memcpy(to + r * rows.rowBytes + k / group * block + 4 + k % group * bits / 8, &word, 4);
          }
        }
      });
    }
  }
  // Scales and zero points: rows [start, start + count), or groups [lowGroup, highGroup] of every row.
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
      std::memcpy(to + (r * groups + g) * block, &meta, 4);
    }
  }
}

// A block_q4_K holds 256 values, as a fractional_q4 group does, whose codes are two a byte.
constexpr uint64_t kQ4KBlockBytes = kQuantFormats[GGUF_FMT_Q4K].block_bytes,
                   kFractionalCodeBytes = kQuantFormats[GGUF_FMT_Q4K].block_elements / 2;

// A fractional_q4 group (code + o) s as a block_q4_K, d sc q - dmin mn: d = s, every sc 1 and every mn the m whose F16
// dmin brings dmin m nearest -s o. Q4_K keeps element j of each 64 in the low nibble of byte j for j < 32, else high.
void fractionalBlock(const uint8_t *codes, uint16_t scale, uint16_t offset, uint8_t *block, const std::string &name) {
  const double minimum = -(double{widenFloat16(scale, true)} * widenFloat16(offset, true));
  auto dmin = static_cast<__fp16>(minimum);
  uint8_t m = 1;
  double nearest = std::numeric_limits<double>::infinity();
  // An even m never beats m / 2, unless doubling its dmin overflows F16.
  const uint8_t step = std::abs(minimum) <= 65504.0 ? 2 : 1;
  for (uint8_t candidate = 1; candidate < 64; candidate += step) {
    const auto value = static_cast<__fp16>(minimum / candidate);
    if (const double error = std::fabs(double{value} * candidate - minimum); error < nearest) {
      nearest = error;
      dmin = value;
      m = candidate;
    }
  }
  if (!std::isfinite(nearest) || !std::isfinite(widenFloat16(scale, true)))
    throw GgufError(name + " holds a scale or zero point Q4_K cannot hold");
  std::memcpy(block, &scale, 2);
  std::memcpy(block + 2, &dmin, 2);
  // As get_scale_min_k4 reads them: bytes j and j + 4 hold sub-block j's low 6 bits; for j >= 4 the high 2 bits sit in
  // bits 6-7 of bytes j - 4 and j.
  for (uint64_t j = 0; j < 4; ++j) {
    block[4 + j] = 1;
    block[8 + j] = uint8_t(m | (m >> 4) << 6);
    block[12 + j] = uint8_t(1 | (m & 15) << 4);
  }
  // Transposes the nibbles of each pair of bytes into two adjacent Q4_K bytes.
  for (size_t chunk = 0; chunk < 4; ++chunk)
    for (size_t at = 0; at < 16; ++at) {
      const uint8_t lo = codes[32 * chunk + at], hi = codes[32 * chunk + at + 16];
      block[16 + 32 * chunk + 2 * at] = (lo & 15) | ((hi & 15) << 4);
      block[17 + 32 * chunk + 2 * at] = (lo >> 4) | (hi & 0xf0);
    }
}

void readFractionalRows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint8_t *to, SourceRead read) {
  if (gguf_format_of(rows.type) != GGUF_FMT_Q4K || rows.rowBytes % kQ4KBlockBytes)
    throw GgufError("fractional_q4 rows are read by whole groups: " + rows.name);
  const uint64_t groups = rows.rowBytes / kQ4KBlockBytes, at = start * groups;
  std::vector<uint8_t> codes(count * groups * kFractionalCodeBytes);
  std::vector<uint16_t> scales(count * groups), offsets(count * groups);
  const auto bytes = [](std::vector<uint16_t> &values) {
    return std::span(reinterpret_cast<uint8_t *>(values.data()), values.size() * 2);
  };
  rows.safetensors.codes->read(at * kFractionalCodeBytes, codes, read);
  rows.safetensors.scales->read(at * 2, bytes(scales), read);
  rows.safetensors.offsets->read(at * 2, bytes(offsets), read);
  for (uint64_t g = 0; g < count * groups; ++g)
    fractionalBlock(codes.data() + g * kFractionalCodeBytes, scales[g], offsets[g], to + g * kQ4KBlockBytes, rows.name);
}

// Bit for bit quantize_row_q8_0_ref: q rounds x / d by the unrounded d, halves away from zero; the stored d is fp16.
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

void quantizeMxfp8Block(const float *values, uint8_t *block, const std::string &name) {
  if (!gguf::mxfp8Block(std::span<const float, 32>(values, 32), std::span<uint8_t, 33>(block, 33)))
    throw GgufError(name + " holds a value MXFP8 does not hold exactly");
  requireMxfp8Scales({block, 1}, name);
}

// Rows of 16-bit values as Q8_0, MXFP8 or af4g64.
void quantizeFloat16Rows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint8_t *to) {
  const uint32_t id = gguf_format_of(rows.type);
  const auto quantize = id == GGUF_FMT_Q80      ? quantizeQ8_0Block
                        : id == GGUF_FMT_MXFP8  ? quantizeMxfp8Block
                        : id == GGUF_FMT_AF4G64 ? quantizeAffineGroup
                                                : nullptr;
  if (!quantize) throw GgufError("16-bit values are built into Q8_0, MXFP8 or af4g64 rows alone: " + rows.name);
  const QuantFormat &format = kQuantFormats[id];
  const uint64_t blocks = count * (rows.rowBytes / format.block_bytes);
  if (blocks * format.block_elements * 2 != count * rows.fileRowBytes)
    throw GgufError(std::string(format.name) + " rows are built by whole blocks: " + rows.name);
  std::vector<uint8_t> source(count * rows.fileRowBytes);
  rows.file->readData(rows.offset + start * rows.fileRowBytes, source);
  // One block's, af4g64's being the largest: as floats, the whole read would take twice its bytes again.
  std::array<float, kQuantFormats[GGUF_FMT_AF4G64].block_elements> values;
  for (uint64_t b = 0; b < blocks; ++b) {
    widenToFloat32(source.data() + 2 * b * format.block_elements, format.block_elements, rows.fileType == ggml::kF16,
                   values.data());
    quantize(values.data(), to + b * format.block_bytes, rows.name);
  }
}

// E4M3: 1.mmm * 2^(e - 7), or m * 2^-9 for e 0; no infinities, NaN only at S.1111.111.
float widenFloat8(uint8_t bits) {
  const int exponent = bits >> 3 & 15, mantissa = bits & 7;
  const float magnitude = exponent == 15 && mantissa == 7 ? std::numeric_limits<float>::quiet_NaN()
                          : exponent                      ? std::ldexp(float(8 + mantissa), exponent - 10)
                                                          : std::ldexp(float(mantissa), -9);
  return bits & 0x80 ? -magnitude : magnitude;
}

// E4M3 values times their tensor scale in F32, rounded to the nearest bf16 as the FP8 gather does. A NaN is refused.
void scaleFloat8Rows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint8_t *to, SourceRead read) {
  const std::vector<float> g = tensorScales(rows, start, count, read);
  std::vector<uint8_t> source(count * rows.fileRowBytes);
  rows.file->readData(rows.offset + start * rows.fileRowBytes, source, read);
  for (uint64_t i = 0; i < source.size(); ++i) {
    const float value = widenFloat8(source[i]) * g[i / rows.fileRowBytes];
    if (std::isnan(value)) throw GgufError(rows.name + " holds a NaN");
    const uint16_t bits = roundBfloat16(value);
    std::memcpy(to + 2 * i, &bits, 2);
  }
}

// Native NVFP4 rows from llama.cpp's, which interleaves its nibbles in halves of 16 elements where native ones run in
// order (metal/abi/QuantFormat.h).
void readGgufNvfp4Rows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint8_t *to) {
  const QuantFormat &format = nativeFormat(rows);
  const uint64_t gAt = format.meta_bytes - sizeof(float), codesAt = format.meta_bytes;
  const GgmlTypeTraits &blocks = *ggmlTypeTraits(ggml::kNVFP4);
  const uint64_t perNative = format.block_elements / blocks.blockElements, groups = rows.rowBytes / format.block_bytes;
  std::vector<uint8_t> source(count * rows.fileRowBytes);
  const std::vector<float> g = tensorScales(rows, start, count);
  rows.file->readData(rows.offset + start * rows.fileRowBytes, source);
  for (uint64_t b = 0; b < count * groups; ++b) {
    uint8_t *out = to + b * format.block_bytes;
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
    std::memcpy(out + gAt, &g[b / groups], 4);
  }
}

void readSourceRows(const gguf::TensorRows &rows, uint64_t start, uint64_t count, uint8_t *to, SourceRead read) {
  switch (rows.origin) {
  case RowOrigin::Stored:
    return rows.file->readData(rows.offset + start * rows.rowBytes, {to, count * rows.rowBytes}, read);
  case RowOrigin::Safetensors: return readSafetensorsRows(rows, start, count, to, read);
  case RowOrigin::Integer: return readIntegerRows(rows, start, count, to, read);
  case RowOrigin::Fractional: return readFractionalRows(rows, start, count, to, read);
  case RowOrigin::GgufNvfp4: return readGgufNvfp4Rows(rows, start, count, to);
  case RowOrigin::QuantizedFloat16: return quantizeFloat16Rows(rows, start, count, to);
  case RowOrigin::ScaledFloat8: return scaleFloat8Rows(rows, start, count, to, read);
  }
}

// Splits a head's adjacent RoPE pairs into even rows then odd rows, in place; the halves may differ in pair count.
void splitPairs(uint8_t *data, uint64_t pairs, uint64_t rowBytes) {
  if (pairs < 2) return;
  const uint64_t left = pairs / 2;
  splitPairs(data, left, rowBytes);
  splitPairs(data + 2 * left * rowBytes, pairs - left, rowBytes);
  std::rotate(data + left * rowBytes, data + 2 * left * rowBytes, data + (pairs + left) * rowBytes);
}

// Image rows [first, first + count). A windowed tensor is read as whole rows and its window copied out, as a read per
// window is far slower.
void readRows(const gguf::TensorRows &rows, uint64_t first, uint64_t count, uint8_t *to,
              SourceRead read = SourceRead::Plain) {
  if (!validWindow(rows) || first > rows.rows || count > rows.rows - first)
    throw GgufError("prepared weight rows are out of bounds");
  const uint64_t rowBytes = rows.imageRowBytes();
  // Whole paired heads are contiguous in the file: one read, not one per row.
  const uint64_t head = rows.order.pairedHeadRows;
  if (head && count && !rows.order.reversed && first % head == 0 && count % head == 0 && rows.windows == 1 &&
      rows.origin == RowOrigin::Stored) {
    readSourceRows(rows, sourceRow(rows, first), count, to, read);
    for (uint64_t row = 0; row < count; row += head)
      splitPairs(to + row * rowBytes, head / 2, rowBytes);
    return;
  }
  std::vector<uint8_t> wholeRows;
  for (uint64_t row = 0; row < count;) {
    const uint64_t start = sourceRow(rows, first + row);
    uint64_t run = 1;
    while (row + run < count && sourceRow(rows, first + row + run) == start + run) ++run;
    uint8_t *out = to + row * rowBytes;
    if (rows.windows == 1) {
      readSourceRows(rows, start, run, out, read);
    } else {
      wholeRows.resize(run * rows.rowBytes);
      readSourceRows(rows, start, run, wholeRows.data(), read);
      for (uint64_t r = 0; r < run; ++r)
        std::memcpy(out + r * rowBytes, wholeRows.data() + r * rows.rowBytes + rows.window * rowBytes, rowBytes);
    }
    row += run;
  }
}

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

// Refuses a value bf16 does not hold: loading never rounds a weight.
void narrowToBfloat16(const uint8_t *values, uint64_t count, uint32_t type, uint8_t *to, const std::string &name) {
  for (uint64_t i = 0; i < count; ++i) {
    const float value = floatValue(values, i, type);
    const std::optional<uint16_t> narrowed = exactBfloat16(value);
    if (!narrowed) throw GgufError(name + " is not bf16-exact; it needs an F32 path");
    std::memcpy(to + 2 * i, &*narrowed, 2);
  }
}

void transposeToFloat32(const uint8_t *values, uint64_t rows, uint64_t columns, uint32_t type, uint8_t *to) {
  for (uint64_t r = 0; r < rows; ++r)
    for (uint64_t c = 0; c < columns; ++c) {
      const float value = floatValue(values, r * columns + c, type);
      std::memcpy(to + 4 * (c * rows + r), &value, 4);
    }
}

// F32 1 + w: transformers stores these RMSNorm weights 1 below what the norm multiplies by.
void centeredNorm(const uint8_t *values, uint64_t count, uint32_t type, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    const float value = 1.0F + floatValue(values, i, type);
    std::memcpy(to + 4 * i, &value, 4);
  }
}

void scaledNorm(const uint8_t *values, uint64_t count, uint32_t type, double factor, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    const auto value = static_cast<float>(double{floatValue(values, i, type)} * factor);
    std::memcpy(to + 4 * i, &value, 4);
  }
}

void logistic(const uint8_t *values, uint64_t count, uint32_t type, double offset, double factor, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    const auto value = static_cast<float>(offset + factor / (1.0 + std::exp(-double{floatValue(values, i, type)})));
    std::memcpy(to + 4 * i, &value, 4);
  }
}

// Writes float(-exp(double(A_log))) as F32; throws on a non-finite decay.
void gdnDecay(const uint8_t *values, uint64_t count, uint32_t type, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    const auto decay = static_cast<float>(-std::exp(double{floatValue(values, i, type)}));
    if (!std::isfinite(decay)) throw GgufError("non-finite GDN decay");
    std::memcpy(to + 4 * i, &decay, 4);
  }
}

uint64_t copiedBytes(const gguf::Copy &copy, uint64_t sourceBytes) {
  return gguf::convertedBytes(copy.source, copy.conversion, sourceBytes);
}

uint64_t copyBytes(const gguf::Copy &copy) {
  return copiedBytes(copy, copy.source.rows * copy.source.imageRowBytes());
}

// The tasks that write a copy, each of the whole rows kLoadStepBytes hold, at least one. A transposed copy writes into
// every row, so it is one task.
// Disjoint ranges of the fixed part can be filled by independent I/O workers.
// Only the outlier tail needs an atomic reservation. Never allocate the raw
// 2.5 GiB table next to its packed form, including on an idle weight restore.
void addMuseTableTasks(uint8_t *table, const gguf::Copy &copy, std::vector<std::function<void()>> &tasks) {
  namespace mt = muse_table;
  if (copy.source.type != ggml::kBF16 || copy.source.rows != mt::rows ||
      copy.source.rowBytes != mt::width * 2 || copy.source.windows != 1)
    throw GgufError("unexpected Muse BF16 embedding layout");
  std::memcpy(table, mt::palette.data(), mt::palette.size());
  auto next = std::make_shared<std::atomic<uint64_t>>(mt::exceptions);
  constexpr uint32_t batch = 128;
  for (uint32_t first = 0; first < mt::rows; first += batch) {
    const uint32_t count = std::min(batch, mt::rows - first);
    tasks.push_back([table, &copy, next, first, count] {
      const uint32_t tiles = count * mt::tilesPerRow, begin = first * mt::tilesPerRow;
      std::vector<uint8_t> input(tiles * 512), extra(tiles * 256);
      std::vector<uint32_t> offsets(tiles);
      readRows(copy.source, first, count, input.data());
      uint32_t used = 0;
      for (uint32_t t = 0; t < tiles; ++t) {
        offsets[t] = used;
        auto *dst = table + 16 + 4 * mt::tiles + (begin + t) * mt::tileBytes;
        used += mt::encode(input.data() + t * 512, dst, extra.data() + used);
      }
      const uint64_t start = next->fetch_add(used, std::memory_order_relaxed);
      if (start + used > mt::capacity)
        throw GgufError("Muse BF16 embedding exceeds its lossless arena. Unset SPLASH_MUSE_BF16_TABLE");
      std::memcpy(table + start, extra.data(), used);
      for (auto &offset : offsets) offset += static_cast<uint32_t>(start);
      std::memcpy(table + 16 + begin * 4, offsets.data(), tiles * 4);
    });
  }
}

void addCopyTasks(uint8_t *image, const gguf::Copy &copy, std::vector<std::function<void()>> &tasks) {
  const gguf::TensorRows &rows = copy.source;
  if (copy.conversion == gguf::Conversion::MuseTable3) {
    addMuseTableTasks(image + copy.destination, copy, tasks);
    return;
  }
  if (copy.conversion == gguf::Conversion::TransposeToFloat32) {
    const uint64_t bytes = rows.rows * rows.imageRowBytes(), valueBytes = floatBytes(rows.type);
    if (rows.imageRowBytes() % valueBytes) throw GgufError("a transposed copy is not whole values: " + rows.name);
    tasks.push_back([&copy, image, bytes, valueBytes] {
      const gguf::TensorRows &rows = copy.source;
      std::vector<uint8_t> staging(bytes);
      readRows(rows, 0, rows.rows, staging.data());
      transposeToFloat32(staging.data(), rows.rows, rows.imageRowBytes() / valueBytes, rows.type,
                         image + copy.destination);
    });
    return;
  }
  const uint64_t batch = std::max<uint64_t>(1, kLoadStepBytes / rows.rowBytes);
  for (uint64_t first = 0; first < rows.rows; first += batch) {
    const uint64_t count = std::min(batch, rows.rows - first);
    uint8_t *to = image + copy.destination + copiedBytes(copy, first * rows.imageRowBytes());
    tasks.push_back([&copy, first, count, to] {
      const gguf::TensorRows &rows = copy.source;
      if (copy.conversion == gguf::Conversion::None) return readRows(rows, first, count, to);
      std::vector<uint8_t> staging(count * rows.imageRowBytes());
      readRows(rows, first, count, staging.data());
      const uint64_t values = staging.size() / floatBytes(rows.type);
      switch (copy.conversion) {
      case gguf::Conversion::NarrowToBfloat16:
        return narrowToBfloat16(staging.data(), values, rows.type, to, rows.name);
      case gguf::Conversion::WidenToFloat32:
        return widenToFloat32(staging.data(), values, rows.type == ggml::kF16, to);
      case gguf::Conversion::CenteredNorm: return centeredNorm(staging.data(), values, rows.type, to);
      case gguf::Conversion::ScaledNorm: return scaledNorm(staging.data(), values, rows.type, copy.factor, to);
      case gguf::Conversion::Logistic:
        return logistic(staging.data(), values, rows.type, copy.offset, copy.factor, to);
      case gguf::Conversion::Decay: return gdnDecay(staging.data(), values, rows.type, to);
      case gguf::Conversion::DequantizeToFloat32: // decoded on the GPU (addDecodedChunks)
      case gguf::Conversion::MuseTable3:          // scheduled separately above
      case gguf::Conversion::TransposeToFloat32:  // one task of its own (above)
      case gguf::Conversion::None: return;
      }
    });
  }
}

std::array<uint64_t, 3> planeBytes(const QuantFormat &format, uint64_t rows, uint64_t columns) {
  const GgufPlaneBytes bytes = ggufPlaneBytes(format, rows, columns);
  return {bytes.plane0, bytes.plane1, bytes.meta};
}

std::array<uint64_t, 3> planeOffsets(const gguf::Repack &repack) {
  return {repack.plane0, repack.plane1, repack.meta};
}

constexpr uint64_t kRepackChunkBytes = kGgufRepackStagingBytes - kHostPageBytes;

// The rows of one repack step: whole tiles, as many as the staging holds with the pages they lie in.
uint64_t repackRows(const gguf::Repack &repack) {
  const uint64_t tileBytes = QUANT_TILE_ROWS * ggufRowBytes(kQuantFormats[repack.format], repack.columns);
  const uint64_t rows = std::min(repack.rows, kRepackChunkBytes / tileBytes * QUANT_TILE_ROWS);
  if (!rows) throw GgufError("weight row exceeds the repack staging");
  return rows;
}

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
  const auto offsets = planeOffsets(repack);
  const auto sizes = planeBytes(quant_planes(repack.planes()), repack.rows, repack.columns);
  for (size_t plane = 0; plane < sizes.size(); ++plane) requireRange(offsets[plane], sizes[plane], imageBytes);
  if (repack.norms) requireRange(repack.norms, repack.rows * sizeof(float), imageBytes);
}

// A chunk of an image's GPU writes: load threads `stage` its rows, then `pipeline` writes them from the staging buffer,
// bound from `inputOffset` on at index `input` beside `buffers`.
struct GpuChunk {
  std::function<void(uint8_t *host)> stage;
  std::string pipeline;
  uint32_t input = 0;
  uint64_t inputOffset = 0;
  std::vector<metal::BufferBinding> buffers;
  uint32_t paramsIndex = 0;
  std::vector<uint8_t> params;
  uint64_t items = 0;
};

// The bytes a load thread reads at once into a chunk's staging: smaller keeps more reads in flight on the SSD.
constexpr uint64_t kChunkReadBytes = 1 << 20;

template <class Params>
std::vector<uint8_t> paramBytes(const Params &params) {
  std::vector<uint8_t> bytes(sizeof(params));
  std::memcpy(bytes.data(), &params, sizeof(params));
  return bytes;
}

// Reads the whole pages `bytes` at `rows` lie in: an uncached read that starts inside a 4 KiB block of its file passes
// through the file cache.
void readPages(const FileRows &rows, uint64_t bytes, uint8_t *host) {
  const uint64_t start = rows.offset / kHostPageBytes * kHostPageBytes, end = rows.offset + bytes;
  const uint64_t length = std::max(end, std::min(alignUp(end), rows.file->bytes())) - start;
  parallelFor((length + kChunkReadBytes - 1) / kChunkReadBytes, [&](size_t index, unsigned) {
    const uint64_t at = index * kChunkReadBytes;
    rows.file->readFile(start + at, {host + at, std::min(kChunkReadBytes, length - at)});
  });
}

void addRepackChunks(metal::MetalBackend &backend, const metal::MetalBuffer &image, const gguf::Repack &repack,
                     std::vector<GpuChunk> &chunks) {
  const QuantFormat format = quant_planes(repack.planes());
  const uint64_t rowBytes = ggufRowBytes(format, repack.columns), run = repackRows(repack);
  const auto offsets = planeOffsets(repack);
  for (uint64_t firstRow = 0; firstRow < repack.rows; firstRow += run) {
    const uint64_t rows = std::min(run, repack.rows - firstRow);
    // A chunk starts on a tile, after the planes of the rows above.
    const auto lengths = planeBytes(format, rows, repack.columns), above = planeBytes(format, firstRow, repack.columns);
    std::array<uint64_t, 3> at;
    for (size_t plane = 0; plane < at.size(); ++plane) at[plane] = offsets[plane] + above[plane];
    const uint64_t extent = at[2] + lengths[2] - at[0];
    if ((lengths[1] && at[1] < at[0]) || at[2] < at[0] || extent > std::numeric_limits<uint32_t>::max())
      throw GgufError("a repack's planes do not follow its plane0 within 4 GiB");
    GgufRepackParams params{};
    params.rows = static_cast<uint32_t>(rows);
    params.input_size = static_cast<uint32_t>(repack.columns);
    params.fmt = repack.planes();
    params.src_row_bytes = static_cast<uint32_t>(rowBytes);
    params.dst_plane1 = lengths[1] ? static_cast<uint32_t>(at[1] - at[0]) : 0;
    params.dst_meta = static_cast<uint32_t>(at[2] - at[0]);
    const auto stored = storedRepackRows(repack, firstRow, rows);
    const auto stage = [&repack, stored, firstRow, rows, rowBytes](uint8_t *host) {
      if (stored) return readPages(*stored, rows * rowBytes, host);
      struct Read {
        const gguf::TensorRows *tensor;
        uint64_t first, count;
        uint8_t *to;
      };
      std::vector<Read> reads;
      const uint64_t batch = std::max<uint64_t>(1, kChunkReadBytes / rowBytes);
      uint64_t start = 0;
      for (const gguf::TensorRows &tensor : repack.sources) {
        const uint64_t begin = std::max(firstRow, start), end = std::min(firstRow + rows, start + tensor.rows);
        uint64_t perRead = readsCodeColumns(tensor) ? rows : batch;
        const uint32_t head = tensor.order.pairedHeadRows;
        if (head && head <= batch && tensor.origin == RowOrigin::Stored) perRead = batch / head * head;
        for (uint64_t row = begin; row < end; row += perRead)
          reads.push_back({&tensor, row - start, std::min(perRead, end - row), host + (row - firstRow) * rowBytes});
        start += tensor.rows;
      }
      parallelFor(reads.size(), [&](size_t index, unsigned) {
        const Read &read = reads[index];
        readRows(*read.tensor, read.first, read.count, read.to);
      });
      if (start < firstRow + rows) {
        const uint64_t zero = std::max(start, firstRow);
        std::memset(host + (zero - firstRow) * rowBytes, 0, (firstRow + rows - zero) * rowBytes);
      }
    };
    // One thread per row and 32-column group; the kernel bounds the half threadgroup an odd tile count leaves.
    chunks.push_back({stage, "gguf_repack", 0, stored ? stored->offset % kHostPageBytes : 0,
                      {{1, backend.view(image, at[0], extent)}}, 2, paramBytes(params), rows * (repack.columns / 32)});
  }
}

// The rows one run decodes: as many as the staging holds, their elements within the gather's 32-bit index.
uint64_t decodedRun(const gguf::Copy &copy) {
  const gguf::TensorRows &rows = copy.source;
  const uint64_t run = std::min(rows.rows, kGgufRepackStagingBytes / rows.rowBytes);
  if (!run) throw GgufError("weight row exceeds the repack staging: " + rows.name);
  return run;
}

// Stages runs of the copy's rows as stored, each gathered on the GPU into F32 by the row ids in `ids` (0, 1, ...).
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
    const auto stage = [&rows, first, count](uint8_t *host) {
      const uint64_t batch = std::max<uint64_t>(1, kChunkReadBytes / rows.rowBytes);
      parallelFor((count + batch - 1) / batch, [&](size_t index, unsigned) {
        const uint64_t row = index * batch;
        readRows(rows, first + row, std::min(batch, count - row), host + row * rows.rowBytes);
      });
    };
    chunks.push_back({stage, std::string("gguf_embed_f32_") + format.name, 1, 0, {{0, ids}, {2, output}}, 3,
                      paramBytes(params), count * columns});
  }
}

} // namespace

namespace {

enum class Exactly : uint8_t { Mxfp8, Bfloat16 };

// Whether every run of a tensor's values passes `exact`. Cached for the process by file identity, as a start plans its
// target several times.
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
    widenToFloat32(bytes, kBlock, float16, block.data());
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
    if (begin < end) {
      if (tensor.imageRowBytes() != rowBytes) throw GgufError("invalid prepared weight source size");
      readRows(tensor, begin - start, end - begin, to + (begin - first) * rowBytes, read);
    }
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
      if (count > tensor.rows - row || tensor.origin != RowOrigin::Stored || tensor.rowBytes != rowBytes ||
          !tensor.file ||
          (count > 1 && (tensor.order.from < row + count || tensor.order.reversed || tensor.order.pairedHeadRows)))
        return std::nullopt;
      const uint64_t offset = tensor.file->dataOffset() + tensor.offset + sourceRow(tensor, row) * rowBytes;
      // The repack kernels read 16-bit values as halfwords, and a safetensors file's data may start on an odd byte.
      if (offset % sizeof(uint16_t)) return std::nullopt;
      return FileRows{tensor.file, offset};
    }
    start += tensor.rows;
  }
  throw GgufError("repack rows are out of bounds");
}

std::optional<std::array<PlaneRows, 3>> storedPlanes(const gguf::Repack &repack) {
  if (repack.sources.size() != 1) return std::nullopt;
  const gguf::TensorRows &rows = repack.sources.front();
  const uint32_t id = gguf_format_of(rows.type);
  if (rows.origin != RowOrigin::Safetensors ||
      !((quant_affine_format(id) && !rows.safetensors.scalesFloat16) || id == GGUF_FMT_MXFP4 ||
        id == GGUF_FMT_MXFP8) ||
      !rows.order.asStored() || rows.windows != 1 || rows.rows != repack.rows ||
      rows.rowBytes != ggufRowBytes(kQuantFormats[repack.format], repack.columns))
    return std::nullopt;
  const QuantFormat &format = nativeFormat(rows);
  const StoredBlock block = storedBlock(id, format);
  const uint64_t blocks = rows.rowBytes / format.block_bytes;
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
  // The CPU converts these copies, the GPU decodes the rest, whole rows alone.
  std::vector<const gguf::Copy *> decoded;
  uint64_t staging = 0, ids = 0;
  for (const gguf::Copy &copy : plan.copies) {
    const bool decodes = copy.conversion == gguf::Conversion::DequantizeToFloat32;
    if (!copy.source.rows || !copy.source.rowBytes || !validWindow(copy.source) ||
        (copy.source.windows != 1 && decodes) ||
        (copy.conversion != gguf::Conversion::None && !decodes &&
         copy.source.imageRowBytes() % floatBytes(copy.source.type)))
      throw GgufError("invalid prepared weight copy");
    extents.emplace_back(copy.destination, copyBytes(copy));
    if (!decodes) continue;
    decoded.push_back(&copy);
    staging = std::max(staging, decodedRun(copy) * copy.source.rowBytes);
    ids = std::max(ids, decodedRun(copy));
  }
  for (const gguf::Repack &repack : plan.repacks) {
    requireRepack(repack, plan.bytes);
    const auto offsets = planeOffsets(repack);
    const auto sizes = planeBytes(quant_planes(repack.planes()), repack.rows, repack.columns);
    for (size_t plane = 0; plane < sizes.size(); ++plane) extents.emplace_back(offsets[plane], sizes[plane]);
    if (repack.norms) extents.emplace_back(repack.norms, repack.rows * sizeof(float));
    const uint64_t rowBytes = ggufRowBytes(kQuantFormats[repack.format], repack.columns);
    staging = std::max(staging, alignUp(repackRows(repack) * rowBytes) + kHostPageBytes);
  }
  for (const OqhSection &part : plan.trellis) {
    extents.emplace_back(part.words, part.descriptor.plane0Bytes);
    extents.emplace_back(part.signs, part.descriptor.plane1Bytes);
    extents.emplace_back(part.scales, part.descriptor.metaTotalBytes);
  }
  zeroUnwritten(destination, std::move(extents));
  for (const gguf::Fill &fill : plan.fills)
    std::memcpy(destination.data() + fill.offset, fill.bytes.data(), fill.bytes.size());
  std::vector<std::function<void()>> tasks;
  for (const gguf::Copy &copy : plan.copies)
    if (copy.conversion != gguf::Conversion::DequantizeToFloat32) addCopyTasks(destination.data(), copy, tasks);
  for (const OqhSection &part : plan.trellis) addOqhTasks(destination.data(), part, tasks);
  parallelFor(tasks.size(), [&](size_t index, unsigned) { tasks[index](); });
  if (plan.repacks.empty() && decoded.empty()) return;
  metal::MetalBuffer rowIds;
  if (!decoded.empty()) {
    rowIds = backend.allocateBuffer(ids * sizeof(uint32_t), metal::BufferStorage::Shared, "load/row-ids");
    auto *id = static_cast<uint32_t *>(rowIds.contents());
    for (uint32_t row = 0; row < ids; ++row) id[row] = row;
  }
  std::vector<GpuChunk> gpuChunks;
  for (const gguf::Repack &repack : plan.repacks) addRepackChunks(backend, image, repack, gpuChunks);
  for (const gguf::Copy *copy : decoded) addDecodedChunks(backend, image, *copy, rowIds, gpuChunks);
  // Two staging buffers, so that one fills while the GPU reads the other.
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
        buffers.push_back({chunk.input, backend.view(inputs[buffer], chunk.inputOffset, staging - chunk.inputOffset)});
        const metal::ComputeDispatch dispatch{chunk.pipeline,
                                              std::move(buffers),
                                              {{chunk.paramsIndex, chunk.params.data(), chunk.params.size()}},
                                              {(chunk.items + 255) / 256, 1, 1},
                                              {256, 1, 1}};
        return backend.submitCommandAsync(std::span<const metal::ComputeDispatch>(&dispatch, 1));
      });
  for (const gguf::Repack &repack : plan.repacks) {
    if (!repack.norms) continue;
    const uint32_t planes = repack.planes();
    const auto offsets = planeOffsets(repack);
    const auto sizes = planeBytes(quant_planes(planes), repack.rows, repack.columns);
    const std::vector<uint8_t> params = paramBytes(GgufColumnParams{.input_size = uint32_t(repack.columns), .format = planes});
    metal::ComputeDispatch norms{"gguf_split_norms", {}, {{4, params.data(), params.size()}}, {repack.rows, 1, 1}, {32, 1, 1}};
    for (uint32_t plane = 0; plane < sizes.size(); ++plane)
      norms.buffers.push_back({plane, backend.view(image, offsets[plane], sizes[plane])});
    norms.buffers.push_back({3, backend.view(image, repack.norms, repack.rows * sizeof(float))});
    norms.constants = {planes, planes, planes};
    static_cast<void>(backend.submitCommandAsync(std::span<const metal::ComputeDispatch>(&norms, 1)).wait());
  }
}

// Whether a block is uniform and its min the scale times an fp16, nearer than the next one can be.
static bool uniformQ4KBlock(const uint8_t *block) {
  std::array<uint32_t, 4> head;
  std::memcpy(head.data(), block, sizeof(head));
  const float d = widenFloat16(uint16_t(head[0]), true),
              min = -widenFloat16(uint16_t(head[0] >> 16), true) * float(head[2] & 63);
  const auto o = static_cast<__fp16>(d == 0.0F ? 0.0F : min / d);
  return quant_uniform_q4k(head[1], head[2], head[3]) && std::fabs(d * o - min) <= std::fabs(min) * 0x1p-12F;
}

// The files a load found another block in.
static std::mutex mixedQ4KMutex;
static std::set<std::array<int64_t, 5>> mixedQ4KFiles;

bool seemUniformQ4K(std::span<const gguf::Image> images) {
  std::vector<const gguf::TensorRows *> tensors;
  for (const gguf::Image &image : images)
    for (const gguf::Repack &repack : image.repacks)
      if (repack.format == GGUF_FMT_Q4K)
        for (const gguf::TensorRows &rows : repack.sources) tensors.push_back(&rows);
  const std::lock_guard lock(mixedQ4KMutex);
  std::atomic<bool> uniform = !tensors.empty() && std::ranges::none_of(tensors, [](const gguf::TensorRows *rows) {
    return mixedQ4KFiles.contains(rows->file->identity());
  });
  constexpr uint64_t kSamples = 4;
  parallelFor(tensors.size() * kSamples, [&](size_t index, unsigned) {
    if (!uniform.load(std::memory_order_relaxed)) return;
    const gguf::TensorRows &rows = *tensors[index / kSamples];
    std::vector<uint8_t> row(rows.imageRowBytes());
    const uint64_t blocks = row.size() / kQ4KBlockBytes, at = index % kSamples;
    readRows(rows, at * (rows.rows - 1) / (kSamples - 1), 1, row.data());
    if (!uniformQ4KBlock(row.data() + at * (blocks - 1) / (kSamples - 1) * kQ4KBlockBytes))
      uniform.store(false, std::memory_order_relaxed);
  });
  return uniform;
}

// The repack kernel gives a block that is not uniform a NaN scale.
static void requireUniformQ4K(std::span<const uint8_t> image, const gguf::Image &plan) {
  if (std::ranges::none_of(plan.repacks, &gguf::Repack::uniform)) return;
  parallelFor(plan.repacks.size(), [&](size_t index, unsigned) {
    const gguf::Repack &repack = plan.repacks[index];
    if (!repack.uniform) return;
    const auto meta = image.subspan(repack.meta, planeBytes(quant_planes(repack.planes()), repack.rows, repack.columns)[2]);
    bool finite = true;
    for (size_t at = 0; at < meta.size(); at += QUANT_UNIFORM_META_BYTES) {
      uint32_t pair;
      std::memcpy(&pair, meta.data() + at, sizeof(pair));
      finite &= (pair & 0x7C00) != 0x7C00 && (pair & 0x7C000000) != 0x7C000000;
    }
    if (finite) return;
    const std::lock_guard lock(mixedQ4KMutex);
    for (const gguf::TensorRows &rows : repack.sources) mixedQ4KFiles.insert(rows.file->identity());
    throw MixedQ4K("the Q4_K blocks of " + repack.sources.front().name + " do not all have one scale and minimum");
  });
}

WeightFile loadImage(metal::MetalBackend &backend, WeightImages &images, std::string_view prefix,
                     std::shared_ptr<const gguf::Image> plan, std::function<void()> checkUnchanged) {
  ImagePlan image{std::string(prefix) + plan->name, plan->magic, plan->layer, plan->type, plan->bytes,
                  [&backend, plan, checkUnchanged = std::move(checkUnchanged)](std::span<uint8_t> bytes,
                                                                               const metal::MetalBuffer &buffer) {
                    writeGgufImage(backend, buffer, *plan);
                    checkUnchanged();
                    requireUniformQ4K(bytes, *plan);
                  },
                  plan->residentBytes, std::shared_ptr<const std::vector<gguf::Fill>>(plan, &plan->fills),
                  gguf::imageFormats(*plan)};
  WeightFile file = images.load(std::move(image));
  file.splitHead = std::ranges::any_of(plan->repacks, &gguf::Repack::norms);
  return file;
}

WeightFileRecord imageRecord(const WeightImages &images, std::string_view prefix, const gguf::Image &plan) {
  return {std::string(prefix) + plan.name, plan.magic, plan.layer, plan.type, plan.residentBytes,
          images.contentIdentity(), gguf::imageFormats(plan)};
}

} // namespace splash::model

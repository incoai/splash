#include "model/FitqCheckpoint.hpp"

#include "Bfloat16.hpp"
#include "metal/kernels/common/trellis.h"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace splash::model {
namespace {

template <class T> std::span<uint8_t> bytes(std::span<T> values) {
  return {reinterpret_cast<uint8_t *>(values.data()), values.size_bytes()};
}

std::vector<uint8_t> signBits(const SourceTensor &source, uint64_t first, uint64_t count) {
  std::vector<uint8_t> values((count + 7) / 8);
  if (source.file) source.read(first / 8, values);
  return values;
}

bool negative(const std::vector<uint8_t> &signs, uint32_t i) { return signs[i / 8] & (1u << (i % 8)); }

void hadamard(double *values, uint32_t size, uint32_t stride) {
  for (uint32_t step = 1; step < size; step *= 2)
    for (uint32_t a = 0; a < size; a += 2 * step)
      for (uint32_t j = 0; j < step; ++j) {
        double &x = values[uint64_t{a + j} * stride], &y = values[uint64_t{a + j + step} * stride];
        const double old = x;
        x = old + y;
        y = old - y;
      }
}

void checkScale(float scale) {
  if (!std::isfinite(scale) || scale == 0) throw WeightStoreError("invalid FITQ row scale");
}

void readInt8Rows(const FitqMatrix &matrix, uint64_t first, uint64_t count, uint64_t column,
                  uint64_t span, uint8_t *destination, SourceRead read) {
  const uint32_t columns = matrix.columns;
  std::vector<uint8_t> codes(count * columns);
  std::vector<uint16_t> scales(count);
  matrix.words.read(first * columns, codes, read);
  matrix.rowScales.read(first * sizeof(uint16_t), bytes(std::span(scales)), read);
  const auto &format = kQuantFormats[GGUF_FMT_Q80];
  std::vector<uint8_t> row(fitqRowBytes(matrix));
  for (uint64_t r = 0; r < count; ++r) {
    checkScale(widenFloat16(scales[r], true));
    for (uint32_t group = 0; group < columns / format.block_elements; ++group) {
      const uint8_t *in = codes.data() + r * columns + group * format.block_elements;
      uint8_t *out = row.data() + group * format.block_bytes;
      std::memcpy(out, &scales[r], sizeof(uint16_t));
      for (uint32_t j = 0; j < format.block_elements; ++j) out[sizeof(uint16_t) + j] = in[j] ^ 0x80;
    }
    std::memcpy(destination + r * span, row.data() + column, span);
  }
}

// A rotated output block needs its neighboring rows. Read one whole block
// and undo both rotations in fp64 before rounding to the engine's BF16 rows.
void readLinearRows(const FitqMatrix &matrix, uint64_t first, uint64_t count, uint64_t column,
                    uint64_t span, uint8_t *out) {
  const uint32_t k = matrix.columns, n = matrix.rotOut;
  const bool packed = matrix.kind == FitqMatrixKind::Packed;
  if (packed && n % 16) throw WeightStoreError("unsupported FITQ packed row fallback rotation");
  const uint64_t wordCount = packed ? uint64_t{n / 16} * (k / 16) * matrix.code : 0;
  std::vector<uint32_t> streams(wordCount);
  std::vector<uint8_t> codes(packed ? 0 : uint64_t{n} * k);
  std::vector<double> values(uint64_t{n} * k);
  std::vector<uint16_t> scales(n), row(k);
  const auto input = signBits(matrix.inputSigns, 0, k);
  const double factor = 1 / std::sqrt(double(matrix.rotIn) * n);
  for (uint64_t block = first / n * n; block < first + count; block += n) {
    matrix.rowScales.read(block * sizeof(uint16_t), bytes(std::span(scales)));
    // The output block's first bit need not begin on a byte boundary for the
    // smallest legal rotations. Keep the prefix bits of that byte.
    const uint32_t prefix = matrix.outputSigns.file ? block % 8 : 0;
    const auto signs = signBits(matrix.outputSigns, block - prefix, n + prefix);
    if (packed) {
      matrix.words.read(block / n * wordCount * sizeof(uint32_t), bytes(std::span(streams)));
      for (uint32_t i = 0; i < n; i += 16)
        for (uint32_t j = 0; j < k; j += 16) {
          const uint32_t *tile = streams.data() + (uint64_t{i / 16} * (k / 16) + j / 16) * matrix.code;
          for (uint32_t r = 0; r < 16; ++r)
            for (uint32_t q = 0; q < 4; ++q) {
              const uint32_t v = trellis_bytes(tile, matrix.code, r, q);
              double *at = values.data() + uint64_t{i + r} * k + j + 4 * q;
              for (uint32_t l = 0; l < 4; ++l)
                at[l] = float((v >> (8 * l)) & 255u) - trellis_centre(matrix.code);
            }
        }
    } else {
      matrix.words.read(block * k, codes);
      std::ranges::transform(codes, values.begin(), [](uint8_t v) { return double(int(v) - 128); });
    }
    for (uint32_t i = 0; i < n; ++i) {
      const float scale = widenFloat16(scales[i], true);
      checkScale(scale);
      double *at = values.data() + uint64_t{i} * k;
      for (uint32_t j = 0; j < k; ++j) at[j] = (static_cast<float>(at[j]) * matrix.unit) * scale;
      for (uint32_t j = 0; j < k; j += matrix.rotIn) hadamard(at + j, matrix.rotIn, 1);
    }
    for (uint32_t j = 0; j < k; ++j) hadamard(values.data() + j, n, k);
    for (uint64_t r = std::max(first, block); r < std::min(first + count, block + n); ++r) {
      const double signedFactor = negative(signs, r - block + prefix) ? -factor : factor;
      for (uint32_t j = 0; j < k; ++j) {
        const double value = values[(r - block) * k + j] * signedFactor;
        row[j] = roundBfloat16(static_cast<float>(negative(input, j) ? -value : value));
      }
      std::memcpy(out + (r - first) * span, bytes(std::span(row)).data() + column, span);
    }
  }
}

} // namespace

uint64_t fitqRowBytes(const FitqMatrix &matrix) {
  if (matrix.kind != FitqMatrixKind::Int8Row) return uint64_t{matrix.columns} * sizeof(uint16_t);
  const auto &format = kQuantFormats[GGUF_FMT_Q80];
  if (!matrix.columns || matrix.columns % format.block_elements) throw WeightStoreError("invalid FITQ int8 row width");
  return uint64_t{matrix.columns / format.block_elements} * format.block_bytes;
}

void readFitqRows(const FitqMatrix &matrix, uint64_t first, uint64_t rows, uint64_t column,
                  uint64_t bytesPerRow, uint8_t *destination, SourceRead read) {
  const uint64_t width = fitqRowBytes(matrix);
  if (first > matrix.rows || rows > matrix.rows - first || column > width || bytesPerRow > width - column)
    throw WeightStoreError("FITQ row read is out of bounds");
  if (!rows) return;
  if (matrix.kind == FitqMatrixKind::Int8Row) return readInt8Rows(matrix, first, rows, column, bytesPerRow, destination, read);
  readLinearRows(matrix, first, rows, column, bytesPerRow, destination);
}

} // namespace splash::model

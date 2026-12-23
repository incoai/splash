#pragma once

// The transformer block of diffusion/Block.hpp in fp64, which the engine's and
// the models of it are checked against, and random weights in the two types
// that projections have.

#include "diffusion/Block.hpp"
#include "metal/abi/Diffusion.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace splash::test {

using Matrix = std::vector<double>;

// Normal values rounded to bf16, as a kernel reads weights.
inline Matrix randomBf16(std::mt19937 &random, size_t count, double deviation, double mean = 0.0) {
  std::normal_distribution<double> normal(mean, deviation);
  Matrix values(count);
  for (double &value : values) value = static_cast<float>(__bf16(static_cast<float>(normal(random))));
  return values;
}

// Multiplies each DIFFUSION_ROTATION values by the matrix that int8 weights
// are stored under, its own inverse: H4 / 2 along each of an index's base-4
// digits.
inline void rotate(Matrix &values) {
  for (size_t step = 1; step < DIFFUSION_ROTATION; step *= 4)
    for (size_t i = 0; i < values.size(); ++i) {
      if (i / step % 4) continue;
      double &a = values[i], &b = values[i + step], &c = values[i + 2 * step], &d = values[i + 3 * step];
      const double half = (a + b + c + d) / 2.0;
      const double turned[] = {half - d, half - c, half - b, half - a};
      a = turned[0], b = turned[1], c = turned[2], d = turned[3];
    }
}

// Rows of int8 codes, with a scale each.
struct Int8Rows final {
  std::vector<int8_t> codes;
  std::vector<float> scales;
};
// Quantizes rows of `width` values, which become what their codes stand for.
inline Int8Rows quantize(Matrix &rows, size_t width) {
  Int8Rows result{std::vector<int8_t>(rows.size()), {}};
  for (size_t row = 0; row < rows.size(); row += width) {
    double most = 0.0;
    for (size_t i = row; i < row + width; ++i) most = std::max(most, std::fabs(rows[i]));
    const auto scale = static_cast<float>(most / 127.0);
    for (size_t i = row; i < row + width && scale > 0.0f; ++i) {
      result.codes[i] = static_cast<int8_t>(std::nearbyint(rows[i] / scale));
      rows[i] = double(result.codes[i]) * scale;
    }
    result.scales.push_back(scale);
  }
  return result;
}
// The same as a checkpoint stores int8 weights, their rows rotated.
inline Int8Rows quantizeRotated(Matrix &rows, size_t width) {
  rotate(rows);
  Int8Rows result = quantize(rows, width);
  rotate(rows);
  return result;
}

// A projection as one matrix, which an adapter's update is a part of.
struct ReferenceProjection final {
  Matrix matrix;  // [outputs][inputs]
  Matrix bias;    // [outputs], zeros for a projection without one

  [[nodiscard]] size_t outputs() const { return bias.size(); }
  [[nodiscard]] size_t inputs() const { return matrix.size() / bias.size(); }

  [[nodiscard]] Matrix apply(const Matrix &rows) const {
    Matrix result(rows.size() / inputs() * outputs());
    for (size_t i = 0; i < result.size(); ++i) {
      const double *row = &rows[i / outputs() * inputs()];
      result[i] = std::inner_product(row, row + inputs(), &matrix[i % outputs() * inputs()], bias[i % outputs()]);
    }
    return result;
  }
  // Adds an adapter's `up` [outputs][rank] times `down` [part][rank][inputs],
  // each of `parts` equal parts of the outputs its own rows of `down`.
  void adapt(const Matrix &up, const Matrix &down, uint32_t parts = 1) {
    const size_t rank = up.size() / outputs();
    for (size_t output = 0; output < outputs(); ++output)
      for (size_t r = 0; r < rank; ++r) {
        const double *from = &down[(output * parts / outputs() * rank + r) * inputs()];
        for (size_t i = 0; i < inputs(); ++i) matrix[output * inputs() + i] += up[output * rank + r] * from[i];
      }
  }
};

// RMSNorm(row) (x) weight, of rows as wide as `weight`.
inline Matrix rmsNorm(Matrix rows, const Matrix &weight, double epsilon) {
  const size_t width = weight.size();
  for (auto row = rows.begin(); row != rows.end(); row += ptrdiff_t(width)) {
    const double squares = std::inner_product(row, row + ptrdiff_t(width), row, 0.0);
    for (size_t i = 0; i < width; ++i) row[ptrdiff_t(i)] *= weight[i] / std::sqrt(squares / double(width) + epsilon);
  }
  return rows;
}

// Takes the mean off each row, which makes an RMSNorm of it a LayerNorm.
inline void center(Matrix &rows, size_t width) {
  for (auto row = rows.begin(); row != rows.end(); row += ptrdiff_t(width)) {
    const double mean = std::accumulate(row, row + ptrdiff_t(width), 0.0) / double(width);
    std::for_each(row, row + ptrdiff_t(width), [mean](double &value) { value -= mean; });
  }
}

// The table of one class that neither shifts nor scales, with gates of one:
// rows 2 and 5 of its DIFFUSION_MODULATION_ROWS.
inline Matrix plainModulation(size_t hidden) {
  Matrix table(DIFFUSION_MODULATION_ROWS * hidden);
  for (const size_t gate : {2, 5}) std::fill_n(table.begin() + ptrdiff_t(gate * hidden), hidden, 1.0);
  return table;
}

// The rows [first, end).
inline std::vector<uint32_t> rowRange(uint32_t first, uint32_t end) {
  std::vector<uint32_t> rows(end - first);
  std::iota(rows.begin(), rows.end(), first);
  return rows;
}

// Rows as diffusion::BlockRows holds them.
struct ReferenceRows final {
  uint32_t rows = 0;
  Matrix residual;
  std::vector<diffusion::RowClass> classes;
  Matrix angles;
  // The rows that each row attends; none: all.
  std::vector<std::vector<uint32_t>> attended{};
};

// A block with weights as diffusion::BlockWeights holds them.
struct ReferenceBlock final {
  Matrix attentionNorm, feedForwardNorm, queryNorm, keyNorm;
  ReferenceProjection heads, attention, gate, feedForward;
  Matrix attentionUpdateNorm{}, feedForwardUpdateNorm{};

  // Updates the residual of `rows`. `modulation`: the block's table
  // [class][DIFFUSION_MODULATION_ROWS][hidden].
  void run(const diffusion::BlockShape &shape, const Matrix &modulation, ReferenceRows &rows) const;
};

inline void ReferenceBlock::run(const diffusion::BlockShape &s, const Matrix &modulation, ReferenceRows &rows) const {
  Matrix &x = rows.residual;
  const size_t count = rows.rows;
  // What a half of the block modulates value `i` of the residual by: its
  // shift (part 0), its scale (1) or its gate (2).
  const auto by = [&](size_t i, uint32_t half, uint32_t part) {
    const size_t row = size_t{rows.classes[i / s.hidden]} * DIFFUSION_MODULATION_ROWS + 3 * half + part;
    return modulation[row * s.hidden + i % s.hidden];
  };
  const auto modulated = [&](const Matrix &norm, uint32_t half) {
    Matrix result = x;
    if (s.centered) center(result, s.hidden);
    result = rmsNorm(std::move(result), norm, s.epsilon);
    for (size_t i = 0; i < x.size(); ++i) result[i] = result[i] * (1.0 + by(i, half, 1)) + by(i, half, 0);
    return result;
  };
  const auto add = [&](Matrix update, const Matrix &norm, uint32_t half) {
    if (s.updateNorms) update = rmsNorm(std::move(update), norm, s.epsilon);
    for (size_t i = 0; i < x.size(); ++i) x[i] += by(i, half, 2) * update[i];
  };

  // A row's queries, then its keys and its values.
  Matrix projected = heads.apply(modulated(attentionNorm, 0));
  const auto head = [&](size_t row, uint32_t index) {
    return &projected[(row * (s.queryHeads + 2 * s.keyHeads) + index) * s.headSize];
  };
  for (size_t row = 0; row < count; ++row)
    for (uint32_t h = 0; h < s.queryHeads + s.keyHeads; ++h) {
      double *values = head(row, h);
      const Matrix normal = rmsNorm({values, values + s.headSize}, h < s.queryHeads ? queryNorm : keyNorm, s.epsilon);
      std::ranges::copy(normal, values);
      const uint32_t half = s.rotary / 2;
      const double *cosines = rows.angles.data() + row * s.rotary, *sines = cosines + half;
      for (uint32_t i = 0; i < half; ++i) {
        const uint32_t a = s.neighbours ? 2 * i : i, b = s.neighbours ? 2 * i + 1 : half + i;
        values[a] = normal[a] * cosines[i] - normal[b] * sines[i];
        values[b] = normal[b] * cosines[i] + normal[a] * sines[i];
      }
    }
  Matrix attended(count * s.queryHeads * s.headSize);
  const std::vector<uint32_t> all = rowRange(0, rows.rows);
  for (size_t row = 0; row < count; ++row)
    for (uint32_t h = 0; h < s.queryHeads; ++h) {
      const uint32_t keyHead = s.queryHeads + h / (s.queryHeads / s.keyHeads);
      double *output = &attended[(row * s.queryHeads + h) * s.headSize], total = 0.0;
      for (const uint32_t other : rows.attended.empty() ? all : rows.attended[row]) {
        const double *query = head(row, h), *value = head(other, keyHead + s.keyHeads);
        const double score = std::inner_product(query, query + s.headSize, head(other, keyHead), 0.0),
                     chance = std::exp(score / std::sqrt(double(s.headSize)));
        for (uint32_t i = 0; i < s.headSize; ++i) output[i] += chance * value[i];
        total += chance;
      }
      for (uint32_t i = 0; i < s.headSize; ++i) output[i] /= total;
    }
  add(attention.apply(attended), attentionUpdateNorm, 0);

  const Matrix gated = gate.apply(modulated(feedForwardNorm, 1));
  Matrix hidden(count * s.feedForward);
  for (size_t i = 0; i < hidden.size(); ++i) {
    const double *g = &gated[i / s.feedForward * 2 * s.feedForward + i % s.feedForward];
    hidden[i] = g[0] / (1.0 + std::exp(-g[0])) * g[s.feedForward];
  }
  add(feedForward.apply(hidden), feedForwardUpdateNorm, 1);
}

// The row of `width` values that is the furthest from the reference's, and how
// far over the size of the reference's. A NaN is further than any number.
struct WorstRow final {
  size_t row = 0;
  double error = 0.0;
};
inline WorstRow worstRow(const Matrix &rows, const Matrix &expected, size_t width) {
  WorstRow worst;
  for (size_t row = 0; row < rows.size() / width && !std::isnan(worst.error); ++row) {
    double error = 0.0, size = 0.0;
    for (size_t i = row * width; i < (row + 1) * width; ++i) {
      error += (rows[i] - expected[i]) * (rows[i] - expected[i]);
      size += expected[i] * expected[i];
    }
    if (const double relative = std::sqrt(error / size); !(relative <= worst.error)) worst = {row, relative};
  }
  return worst;
}

} // namespace splash::test

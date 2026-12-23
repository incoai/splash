#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace splash::diffusion {

// weights x + bias for each row x, in fp32 on the CPU.
struct AffineMap final {
  std::vector<float> weights, bias;  // [outputs][inputs], [outputs]

  [[nodiscard]] size_t outputs() const noexcept { return bias.size(); }
  [[nodiscard]] size_t inputs() const noexcept { return weights.size() / bias.size(); }
  // Writes the map of `count` rows to `output`, [count][outputs].
  void apply(const float *rows, size_t count, float *output) const;
  // The map of one row.
  [[nodiscard]] std::vector<float> apply(std::span<const float> row) const;
  // The map of what `first` makes of a row.
  [[nodiscard]] AffineMap after(const AffineMap &first) const;
  // Writes the map of the rows' RMSNorms without weights, or LayerNorms if
  // `centered`.
  void applyNormalized(const float *rows, size_t count, float epsilon, bool centered, float *output) const;

private:
  // Writes the rows' products with the weights.
  void multiply(const float *rows, size_t count, float *output) const;
};

// What RMSNorm multiplies a row by, or LayerNorm a row less its `mean`.
[[nodiscard]] float normalizer(const float *row, size_t width, float epsilon, float mean = 0.0f);
// The GELU with a tanh, in place, and the SiLU.
void gelu(std::span<float> values);
void silu(std::span<float> values);

} // namespace splash::diffusion

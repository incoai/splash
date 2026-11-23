#pragma once

// torch.Generator().manual_seed(seed) on the CPU and its float32 randn draws, bit for bit as torch's macOS arm64
// build computes them (ATen normal_fill, DistributionTemplates.h, torch 2.15.0): one mt19937 word per element seeded
// with seed mod 2^32, uniforms of the word's low 24 bits times 2^-24, Box-Muller over each block of 16 (u1 = 1 -
// data[j], u2 = data[j + 8], radius = sqrtf(-2 logf(u1)), theta = float(2 pi u2) in double, data[j] = radius cos,
// data[j + 8] = radius sin), and when the count is not a multiple of 16, 16 more words drawn into the last 16 places
// and transformed again. Each output is fma(value, 1, 0), which turns a -0.0 (u1 = 1) into +0.0; sin and cos come
// from one explicit __sincosf_stret call, which is what torch's build calls, so the noise does not depend on whether
// the compiler fuses sinf and cosf. It differs from model::torchRandn (video/model/ReferenceLatents.hpp) only at
// those signed zeros.
//
// The generator keeps its state: a second draw continues where torch's would, at the word after the first draw's
// (count words, 16 more after a tail), so an edit's draws (posterior noise per reference, the target noise, then
// reference noise) come from one generator as the official pipeline's do.
#include <cstddef>
#include <cstdint>
#include <random>

namespace splash::video::image {

class TorchGenerator {
public:
  explicit TorchGenerator(uint64_t seed);
  // torch.randn(count, generator=this, dtype=torch.float32) into out; count >= 16 (torch takes another path below 16
  // elements). Throws std::invalid_argument for fewer.
  void randn(size_t count, float *out);
  // mt19937 words drawn so far.
  [[nodiscard]] uint64_t words() const { return words_; }

private:
  float uniform();

  std::mt19937 engine_;
  uint64_t words_ = 0;
};

} // namespace splash::video::image

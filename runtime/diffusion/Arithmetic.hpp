#pragma once

#include <cstdint>
#include <optional>

namespace splash::diffusion {

// What the GPU computes activations in: rounded to int8, which matrix units
// multiply at twice the rate, or in bf16.
enum class Arithmetic : uint8_t { Int8, Bf16 };

// What a request asks of a denoiser: what its attention computes in, in place of what
// its checkpoint asks for, and what weights that the checkpoint has packed (a GGUF's
// and fp8 ones) are written out as: bf16 rows, or int8 ones, which are multiplied
// twice as fast and rounded once more.
struct AskedArithmetic final {
  std::optional<Arithmetic> attention;
  Arithmetic packed = Arithmetic::Bf16;
  AskedArithmetic(std::optional<Arithmetic> attention = {}, Arithmetic packed = Arithmetic::Bf16)
      : attention(attention), packed(packed) {}
};

} // namespace splash::diffusion

#pragma once

#include "ane/Program.hpp"
#include "metal/abi/Diffusion.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

// The functions of a transformer block's projections as text of a Neural
// Engine program (ane/Program.hpp): what they compute, without what runs them
// (diffusion/AneBlock.hpp). They take int8 weights and rows as the GPU does
// (diffusion/Weights.hpp), and what an adapter adds.
namespace splash::diffusion {

// The rows that a function works on at a time, and writes to a surface of their
// own. An M4's and an M5's Neural Engine take an eighth less time than for 1,024
// rows at once, or less still, and longer for 128 or 512 at a time.
inline constexpr uint32_t kAnePiece = 256;

// A matrix that a function reads or writes.
struct AneMatrix final {
  std::string name;
  ane::Surface::Element element = ane::Surface::Element::Int8;
  uint32_t rows = 0, width = 0;
};

// The shape of a projection and of an adapter's update of it (ProjectionAdapter).
struct AneProjection final {
  uint32_t inputs = 0, outputs = 0;
  uint32_t parts = 1;  // equal ones of the outputs: queries, keys, values; or gates, gated
  uint32_t values = 0;       // that an update's first projection makes of a row; 0: no update
  uint32_t valueInputs = 0;  // of its second, for the part that reads the most
  std::array<DiffusionAdapterPart, 3> reads{};  // what each part reads of them
};

struct AneFunction final {
  std::string name;
  // The rows int8 [rows][inputs] and their scales [1][rows]. Then for each
  // projection the int8 weights [outputs / parts][inputs] of each part, and
  // their scales [parts][outputs / parts]; and for an update the same of its
  // first projection, of one part, and of its second. Scales are fp16
  // (DIFFUSION_ANE_UNIT).
  std::vector<AneMatrix> inputs;
  std::vector<AneMatrix> outputs;  // fp16 [kAnePiece][outputs + DIFFUSION_ANE_ROW_END], for each kAnePiece rows
  std::string text;
};

// One projection of `rows` rows.
[[nodiscard]] AneFunction aneFunction(const std::string &name, uint32_t rows, const AneProjection &projection);
// A block's feed-forward half: down(silu(g) (x) v), [g | v] = up(rows), with
// what lies between the two rotated and quantized as the GPU does.
[[nodiscard]] AneFunction aneFunction(const std::string &name, uint32_t rows, const AneProjection &up,
                                      const AneProjection &down);

struct AneSource final {
  std::string text;
  std::vector<uint8_t> constants;
};
// The program of `functions`, whose feed-forward halves are `feedForward` wide.
[[nodiscard]] AneSource aneProgram(std::span<const AneFunction> functions, uint32_t feedForward);

} // namespace splash::diffusion

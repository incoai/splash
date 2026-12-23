#pragma once

#include "diffusion/AffineMap.hpp"
#include "diffusion/Weights.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightSource.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// How the loaders of weights read a checkpoint: as pieces small enough that
// many readers share a tensor, each converted as it is read.
namespace splash::diffusion {

// A tensor of BF16, F16 or F32 values, or of fp8 ones without a scale; any other is
// refused.
[[nodiscard]] const model::SourceTensor &floatTensor(const model::SafetensorsCheckpoint &checkpoint,
                                                     std::string_view name);

// The format of metal/abi/QuantFormat.h that a tensor's type of a GGUF names; none for
// numbers that the CPU reads.
[[nodiscard]] std::optional<uint32_t> packedType(const model::SourceTensor &tensor);
// A module's weights in a format whose rows the GPU writes out as numbers: a GGUF's,
// fp8 with a scale a row, a tensor or none, or NVFP4 as Comfy-Org stores it.
struct PackedModule final {
  uint32_t format = 0;
  uint64_t inputs = 0;
};
[[nodiscard]] std::optional<PackedModule> packedModule(const model::SafetensorsCheckpoint &checkpoint,
                                                       const std::string &module);
// How many inputs a module's weights have, a matrix, of which NVFP4 stores two in a
// column.
[[nodiscard]] uint64_t inputsOf(const model::SafetensorsCheckpoint &checkpoint, const std::string &module);
// Whether any of its modules is.
[[nodiscard]] bool holdsPacked(const model::SafetensorsCheckpoint &checkpoint);

// What values load as. Byte: as they are stored, whatever they stand for. Fp8Block,
// Nvfp4Block: whole rows in the loader's blocks of metal/abi/QuantFormat.h, whose
// codes and scales lie apart in a safetensors file.
enum class ValueType : uint8_t { Int8, Bf16, Fp32, Byte, Fp8Block, Nvfp4Block };

// Values [first, first + count) of a tensor, or its bytes, and the byte `offset`
// they load to, as `type`.
struct ValuePiece final {
  const model::SourceTensor *tensor = nullptr;
  ValueType type = ValueType::Bf16;
  uint64_t first = 0, count = 0;
  uint64_t offset = 0;
  // Fp8's scales, one a row of the tensor, or NVFP4's one, whose groups of 16 values
  // have scales of their own in another tensor.
  std::shared_ptr<const std::vector<float>> scales{};
  const model::SourceTensor *groupScales = nullptr;
  [[nodiscard]] uint64_t end() const noexcept;
  // Reads them into the memory whose byte 0 is `memory`; pieces may read at
  // once.
  void read(uint8_t *memory) const;
};

// A tensor's values in fp32, for the CPU.
[[nodiscard]] std::vector<float> readFloats(const model::SourceTensor &tensor);

// A tensor of floating-point values read whole, in fp32.
struct StoredTensor final {
  std::vector<uint64_t> shape;
  std::vector<float> values;
};
// Refuses a tensor of another shape than `shape`, whose zeros stand for any
// size.
[[nodiscard]] StoredTensor loadTensor(const model::SafetensorsCheckpoint &checkpoint, const std::string &name,
                                      const std::vector<uint64_t> &shape);
// A convolution as BLAS takes it: a matrix for each of its taps, and its bias,
// zeros where the module has none.
struct StoredTaps final {
  uint32_t outputs = 0;
  std::vector<float> weights, bias;  // [tap][input][output], [output]
};
// `shape`: that of the module's .weight, [output][input][taps, in any
// dimensions], as loadTensor takes it.
[[nodiscard]] StoredTaps loadTaps(const model::SafetensorsCheckpoint &checkpoint, const std::string &module,
                                  const std::vector<uint64_t> &shape);
// The map of a module's .weight, which may be a convolution of one tap or int8
// as a projection's, and .bias, zeros where it has none; `outputs`: 0 for as
// many as it has.
[[nodiscard]] AffineMap loadMap(const model::SafetensorsCheckpoint &checkpoint, const std::string &module,
                                uint64_t outputs, uint64_t inputs);
// The same of some of the outputs.
[[nodiscard]] AffineMap loadMap(const model::SafetensorsCheckpoint &checkpoint, const OutputRange &outputs,
                                uint64_t inputs);

// All outputs of the projection that a checkpoint names `module`.
[[nodiscard]] OutputRange wholeModule(const model::SafetensorsCheckpoint &checkpoint, const std::string &module);
// The same as a source, or none where the checkpoint has no such module.
[[nodiscard]] ProjectionSource wholeIfThere(const model::SafetensorsCheckpoint &checkpoint, const std::string &module);

// Outputs [first, first + count) of a projection, whose rows load to `offset` in a
// format of metal/abi/QuantFormat.h, for the GPU to write out (addWrittenRows).
struct PackedRows final {
  uint32_t format = 0, first = 0, count = 0;
  uint64_t offset = 0;
  // What each input is multiplied by before the weights (AWQ); none: one.
  const model::SourceTensor *inputScales = nullptr;
};
// A projection as its checkpoint stores it, checked: the pieces of each of
// its tensors, without scales for float weights and without a bias where it
// has none. Weights that some of the outputs have in a format that no projection
// multiplies are `packed`, all of them.
struct StoredProjection final {
  uint32_t outputs = 0, inputs = 0;
  std::vector<ValuePiece> values, scales, bias;
  std::vector<PackedRows> packed;
  [[nodiscard]] bool quantized() const noexcept { return !scales.empty(); }
  // Whether the Neural Engine may take a share of it: of weights that the checkpoint
  // rounds, as it multiplies int8 alone, and without a bias, which it has no place for.
  [[nodiscard]] bool shared() const noexcept { return (quantized() || !packed.empty()) && bias.empty(); }
  // Whether the GPU multiplies int8 rows, where packed ones become `written`.
  [[nodiscard]] bool int8(Arithmetic written) const noexcept {
    return quantized() || (!packed.empty() && written == Arithmetic::Int8);
  }
};
[[nodiscard]] StoredProjection storedProjection(const model::SafetensorsCheckpoint &checkpoint,
                                                const ProjectionSource &source);
// How many of the four projections of each block multiply int8 weights.
[[nodiscard]] size_t int8Projections(const model::SafetensorsCheckpoint &checkpoint,
                                     std::span<const BlockSource> blocks);

// Multiplies values, a group of DIFFUSION_ROTATION after another, by the matrix
// that int8 weights are stored under. It is its own inverse.
void rotate(std::span<float> values);

// A table [rows][width] of which some rows are read, as embeddings by a prompt:
// floating-point ones, fp8 ones with scales, NVFP4, int8 ones stored as a projection's,
// or packed ones of a GGUF, which the GPU writes out.
struct StoredTable final {
  const model::SourceTensor *values = nullptr;
  uint64_t width = 0;
  std::vector<float> scales{};  // of int8 and fp8 rows
  bool rotated = false;         // whether int8 ones are as a projection's
  const model::SafetensorsCheckpoint::Decode *decode = nullptr;  // of packed ones
  // NVFP4's scales, as a piece of it has them, and what AWQ multiplies the inputs by.
  std::shared_ptr<const std::vector<float>> scale{};
  const model::SourceTensor *groupScales = nullptr;
  std::vector<float> inputScales{};
  [[nodiscard]] uint64_t rows() const { return values->shape.at(0); }
  [[nodiscard]] bool packed() const noexcept { return decode; }
  // Rows [first, first + count) as they are stored, in fp32: finish() has the rest to do.
  [[nodiscard]] std::vector<ValuePiece> pieces(uint64_t first, uint64_t count) const;
  // Reads a row in fp32; rows may be read at once. Not of a packed table.
  void read(uint64_t row, std::span<float> to) const;
  // Writes rows of a packed table [rows][width] in fp32, on the thread that owns the GPU.
  void write(std::span<const uint32_t> rows, std::span<float> to) const;
  // Makes of a row's stored values, in fp32, what they stand for.
  void finish(uint64_t row, std::span<float> to) const;
};
[[nodiscard]] StoredTable storedTable(const model::SafetensorsCheckpoint &checkpoint, const std::string &module);

// Reads pieces that follow one another into memory of their own; no pieces
// into none.
[[nodiscard]] metal::MetalBuffer loadPieces(metal::MetalBackend &backend, std::span<const ValuePiece> pieces,
                                            std::string_view label);
// Reads a tensor of floating-point values whole, as bf16.
[[nodiscard]] metal::MetalBuffer loadBf16(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
                                          std::string_view tensor);
[[nodiscard]] metal::MetalBuffer loadBf16(metal::MetalBackend &backend, const model::SourceTensor &tensor,
                                          std::string_view label);
// fp32 weights that the CPU has read or made.
[[nodiscard]] metal::MetalBuffer uploadFloats(metal::MetalBackend &backend, std::span<const float> values,
                                              std::string_view label);
// The fp32 values of memory that the CPU and the GPU share.
[[nodiscard]] std::span<float> floats(const metal::MetalBuffer &buffer);

} // namespace splash::diffusion

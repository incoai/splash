#include "diffusion/StoredWeights.hpp"

#include "Bfloat16.hpp"
#include "Checked.hpp"
#include "ParallelFor.hpp"
#include "metal/abi/Diffusion.h"
#include "metal/abi/QuantFormat.h"
#include "model/GgufFile.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <string>
#include <utility>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;
using model::SourceTensor;

// The one quantization the kernels compute with, as a module's .comfy_quant
// declares it: metal/abi/Diffusion.h's rotation and a scale an output.
constexpr std::string_view kQuantization = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
// The same without the rotation, of a table alone.
constexpr std::string_view kPlainQuantization = R"({"format":"int8_tensorwise"})";
static_assert(DIFFUSION_ROTATION == 256);

[[noreturn]] void refuse(const std::string &name, const std::string &why) {
  throw model::WeightStoreError(name + " " + why);
}

constexpr const char *kFp8 = "F8_E4M3";
// What Comfy-Org calls the scales of fp8 weights now, and called them before.
constexpr const char *kScales[] = {".weight_scale", ".scale_weight"};
// The values that a scale of Comfy-Org's NVFP4 is for, and the rows whose scales lie
// together, and those of four groups of a row (nvfp4Scale).
constexpr uint64_t kNvfp4Group = 16, kNvfp4Rows = 128;

// The bytes that so many values load to.
constexpr uint64_t loadedBytes(ValueType type, uint64_t count) {
  const auto blocks = [&](const QuantFormat &format) { return count / format.block_elements * format.block_bytes; };
  switch (type) {
  case ValueType::Byte:
  case ValueType::Int8: return count;
  case ValueType::Bf16: return 2 * count;
  case ValueType::Fp32: return 4 * count;
  case ValueType::Fp8Block: return blocks(kQuantFormats[GGUF_FMT_FP8]);
  case ValueType::Nvfp4Block: return blocks(kQuantFormats[GGUF_FMT_NVFP4]);
  }
}

// Appends values [first, first + count) of a tensor, after the pieces so far, each of
// whole rows of `row` values.
void append(std::vector<ValuePiece> &pieces, const SourceTensor &tensor, ValueType type, uint64_t first,
            uint64_t count, uint64_t row = 1, std::shared_ptr<const std::vector<float>> scales = {}) {
  const uint64_t step = std::max<uint64_t>(model::kLoadStepBytes / loadedBytes(type, row), 1) * row;
  for (uint64_t at = 0; at < count; at += step)
    pieces.push_back({&tensor, type, first + at, std::min(step, count - at),
                      pieces.empty() ? 0 : pieces.back().end(), scales});
}

uint64_t storedBytes(const SourceTensor &tensor) {
  return tensor.dtype == "I8" || tensor.dtype == kFp8 ? 1 : tensor.dtype == "F32" ? 4 : 2;
}
uint64_t valueCount(const SourceTensor &tensor) { return tensor.bytes / storedBytes(tensor); }

// The value of a stored element, bf16 by its bits.
float widen(uint16_t bits) { return widenBfloat16(bits); }
float widen(__fp16 value) { return value; }
float widen(float value) { return value; }
float widen(int8_t value) { return value; }
struct Fp8 final { uint8_t bits; };  // E4M3
float widen(Fp8 value) { return widenFloat8(value.bits); }

// Stored elements, at any address, as `type`.
template <class Stored> void convert(const uint8_t *from, uint64_t count, ValueType type, uint8_t *to) {
  const auto value = [from](uint64_t i) {
    Stored stored;
    std::memcpy(&stored, from + i * sizeof stored, sizeof stored);
    return widen(stored);
  };
  if (type == ValueType::Bf16)
    for (uint64_t i = 0; i < count; ++i) reinterpret_cast<uint16_t *>(to)[i] = roundBfloat16(value(i));
  else
    for (uint64_t i = 0; i < count; ++i) reinterpret_cast<float *>(to)[i] = value(i);
}

// What a module declares of its weights, without spaces.
std::string quantization(const model::SafetensorsCheckpoint &checkpoint, const std::string &module) {
  const SourceTensor *tensor = checkpoint.find(module + ".comfy_quant");
  std::string declared(tensor ? tensor->bytes : 0, ' ');
  if (tensor) tensor->read(0, {reinterpret_cast<uint8_t *>(declared.data()), declared.size()});
  std::erase(declared, ' ');
  return declared;
}

// One scale a row of a module's fp8 weights, or one for all of them, or none.
std::vector<float> rowScales(const model::SafetensorsCheckpoint &checkpoint, const std::string &module,
                             uint64_t rows) {
  const std::string declared = quantization(checkpoint, module);
  if (!declared.empty() && declared.find(R"("format":"float8_e4m3fn")") == std::string::npos)
    refuse(module, "holds fp8 weights of " + declared + ", which are not read");
  const auto name = std::ranges::find_if(kScales, [&](const char *scale) { return checkpoint.find(module + scale); });
  if (name == std::end(kScales)) return std::vector<float>(rows, 1.0f);
  std::vector<float> scales = readFloats(floatTensor(checkpoint, module + *name));
  if (scales.size() == 1) scales.resize(rows, scales.front());
  if (scales.size() != rows) refuse(module, "does not hold one scale, or one an output");
  return scales;
}

// The scales of a module in NVFP4: one of fp8 for each 16 values, which lie together for
// kNvfp4Rows rows, and one for all.
struct Nvfp4Scales final {
  const SourceTensor *groups;
  std::shared_ptr<const std::vector<float>> all;
};
Nvfp4Scales nvfp4Scales(const model::SafetensorsCheckpoint &checkpoint, const std::string &module) {
  const std::string name = module + ".weight_scale";
  const SourceTensor &groups = checkpoint.require(name);
  const std::vector<float> all = readFloats(floatTensor(checkpoint, name + "_2"));
  const uint64_t rows = checkpoint.require(module + ".weight").shape[0], inputs = inputsOf(checkpoint, module);
  if (rows % kNvfp4Rows || inputs % (4 * kNvfp4Group) || groups.dtype != kFp8 ||
      groups.bytes != rows * inputs / kNvfp4Group || all.size() != 1)
    refuse(module, "does not hold a scale for each 16 values of a multiple of 64 inputs and " +
                       std::to_string(kNvfp4Rows) + " rows");
  return {&groups, std::make_shared<const std::vector<float>>(all)};
}

// Appends outputs [first, first + count) of a module to a packed projection: rows in
// the format that they are stored in, or bf16 ones for want of one.
void appendPacked(StoredProjection &stored, const model::SafetensorsCheckpoint &checkpoint, const std::string &module,
                  const PackedModule &packed, uint64_t first, uint32_t count) {
  const SourceTensor &weight = checkpoint.require(module + ".weight");
  const auto &[format, inputs] = packed;
  if (format != GGUF_FMT_BF16 && inputs % kQuantFormats[format].block_elements)
    refuse(module, "holds rows of " + std::to_string(inputs) + " values, not of whole " +
                       std::to_string(kQuantFormats[format].block_elements));
  const uint64_t before = stored.values.size(), from = first * inputs, values = count * inputs;
  if (format == GGUF_FMT_FP8) {
    append(stored.values, weight, ValueType::Fp8Block, from, values, inputs,
           std::make_shared<const std::vector<float>>(rowScales(checkpoint, module, weight.shape[0])));
  } else if (format == GGUF_FMT_NVFP4) {
    const Nvfp4Scales scales = nvfp4Scales(checkpoint, module);
    append(stored.values, weight, ValueType::Nvfp4Block, from, values, inputs, scales.all);
    for (ValuePiece &piece : std::span(stored.values).subspan(before)) piece.groupScales = scales.groups;
  } else if (format == GGUF_FMT_BF16) {
    append(stored.values, floatTensor(checkpoint, module + ".weight"), ValueType::Bf16, from, values);
  } else {
    const uint64_t rowBytes = quant_stored_row_bytes(format, inputs);
    append(stored.values, weight, ValueType::Byte, first * rowBytes, count * rowBytes);
  }
  const SourceTensor *const inputScales = checkpoint.find(module + ".pre_quant_scale");
  if (inputScales && valueCount(floatTensor(checkpoint, module + ".pre_quant_scale")) != inputs)
    refuse(module, "does not hold one scale an input");
  stored.packed.push_back({format, stored.outputs, count, stored.values[before].offset, inputScales});
}

// Reads pieces into the memory whose byte 0 is `memory`, on every core.
void read(std::span<const ValuePiece> pieces, void *memory) {
  parallelFor(pieces.size(), [&](size_t piece, unsigned) {
    pieces[piece].read(static_cast<uint8_t *>(memory));
  });
}

// Refuses a module whose int8 weights are not in the one quantization.
void requireQuantization(const model::SafetensorsCheckpoint &checkpoint, const std::string &module) {
  const std::string declared = quantization(checkpoint, module);
  if (declared != kQuantization)
    refuse(module, "holds int8 weights " + (declared.empty() ? "without a .comfy_quant" : "of " + declared) +
                       ", not of " + std::string(kQuantization));
}

const model::SafetensorsCheckpoint::Decode &decodeOf(const model::SafetensorsCheckpoint &checkpoint,
                                                     const std::string &name) {
  if (!checkpoint.decode()) refuse(name, "is in a format that a safetensors file does not have");
  return checkpoint.decode();
}

// Lays whole rows of fp8 values out as blocks of GGUF_FMT_FP8, each row's behind its
// scale of `scales`.
void layFp8(const uint8_t *from, uint64_t count, uint64_t width, const float *scales, uint8_t *to) {
  constexpr uint64_t values = kQuantFormats[GGUF_FMT_FP8].block_elements;
  for (uint64_t at = 0; at < count; at += values) {
    std::memcpy(to, scales + at / width, sizeof(float));
    std::memcpy(to + QUANT_FP8_VALUES, from + at, values);
    to += kQuantFormats[GGUF_FMT_FP8].block_bytes;
  }
}

// Where the scale for a group of 16 values of a row lies: NVIDIA's libraries have it so,
// for 128 rows at a time and 4 of their `groups`, in 32 lines of 4 rows, 32 apart.
uint64_t nvfp4Scale(uint64_t row, uint64_t group, uint64_t groups) {
  return row / kNvfp4Rows * kNvfp4Rows * groups + (group / 4 * 32 + row % 32) * 16 + row % kNvfp4Rows / 32 * 4 +
         group % 4;
}

// Whole rows of NVFP4: two codes a byte, of which the file has the first in the high
// half.
struct Nvfp4Rows final {
  const uint8_t *codes, *scales;  // of the first row, and of the first of its kNvfp4Rows
  uint64_t first, count;          // counted from that one
  uint64_t groups;                // of a row
  float scale;
};
// Lays them out as blocks of GGUF_FMT_NVFP4.
void lay(const Nvfp4Rows &rows, uint8_t *to) {
  constexpr const QuantFormat &format = kQuantFormats[GGUF_FMT_NVFP4];
  constexpr uint64_t blockGroups = format.block_elements / kNvfp4Group;
  const uint8_t *codes = rows.codes;
  for (uint64_t row = rows.first; row < rows.first + rows.count; ++row)
    for (uint64_t group = 0; group < rows.groups; group += blockGroups, to += format.block_bytes) {
      for (uint64_t i = 0; i < blockGroups; ++i) to[i] = rows.scales[nvfp4Scale(row, group + i, rows.groups)];
      std::memcpy(to + QUANT_NVFP4_G, &rows.scale, sizeof rows.scale);
      for (uint64_t i = 0; i < format.block_elements / 2; ++i, ++codes)
        to[QUANT_NVFP4_CODES + i] = static_cast<uint8_t>(*codes << 4 | *codes >> 4);
    }
}
// The numbers that they stand for.
void widen(const Nvfp4Rows &rows, float *to) {
  static constexpr float kSizes[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const uint8_t *codes = rows.codes;
  for (uint64_t row = rows.first; row < rows.first + rows.count; ++row)
    for (uint64_t group = 0; group < rows.groups; ++group) {
      const float scale = widen(Fp8{rows.scales[nvfp4Scale(row, group, rows.groups)]}) * rows.scale;
      for (uint64_t i = 0; i < kNvfp4Group; ++i) {
        const uint32_t code = i % 2 ? codes[i / 2] & 15 : codes[i / 2] >> 4;
        *to++ = (code & 8 ? -scale : scale) * kSizes[code & 7];
      }
      codes += kNvfp4Group / 2;
    }
}

// Bytes of a file's tensor data, read as the whole pages that they lie in: any other
// uncached read leaves pages in the file cache, a second copy of three quarters of the
// weights. Of a program's tensors, they alone.
class ReadBytes final {
public:
  ReadBytes(const SourceTensor &tensor, uint64_t offset, uint64_t bytes) {
    const model::WeightSource &file = *tensor.file;
    const bool pagewise = file.descriptor() >= 0;
    const uint64_t from = file.dataOffset() + tensor.offset + offset, last = from + bytes,
                   start = pagewise ? from / kHostPageBytes * kHostPageBytes : from,
                   end = pagewise ? alignUp(last) : last;
    pages_.reset(static_cast<uint8_t *>(std::aligned_alloc(kHostPageBytes, alignUp(end - start))));
    if (!pages_) throw std::bad_alloc();
    file.readFile(start, {pages_.get(), std::min(end, file.bytes()) - start});
    first_ = from - start;
  }
  [[nodiscard]] const uint8_t *data() const noexcept { return pages_.get() + first_; }

private:
  std::unique_ptr<uint8_t, decltype(&std::free)> pages_{nullptr, &std::free};
  uint64_t first_ = 0;
};

} // namespace

const SourceTensor &floatTensor(const model::SafetensorsCheckpoint &checkpoint, std::string_view name) {
  const SourceTensor &tensor = checkpoint.require(name);
  // A file that was cast to fp8 whole has its norms and biases in it too.
  const std::string module(name.substr(0, name.rfind('.')));
  const bool plain = tensor.dtype == kFp8 && std::ranges::none_of(kScales, [&](const char *scale) {
    return checkpoint.find(module + scale);
  });
  if (!plain && tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32")
    refuse(std::string(name), "holds " + tensor.dtype + " values, not BF16, F16 or F32 ones");
  return tensor;
}

std::optional<uint32_t> packedType(const SourceTensor &tensor) {
  if (tensor.dtype == "BF16" || tensor.dtype == "F16") return {};
  for (const auto &[type, traits] : model::kGgmlTypes) {
    const uint32_t format = gguf_format_of(type);
    // PQ2_0's rows are for rotated inputs of another kind.
    if (tensor.dtype == traits.name && format < GGUF_FMT_COUNT && format != GGUF_FMT_PQ20) return format;
  }
  return {};
}

std::optional<PackedModule> packedModule(const model::SafetensorsCheckpoint &checkpoint, const std::string &module) {
  const SourceTensor &weight = checkpoint.require(module + ".weight");
  if (weight.shape.size() != 2) return {};
  if (weight.dtype == kFp8) return PackedModule{GGUF_FMT_FP8, weight.shape[1]};
  if (weight.dtype == "U8" && checkpoint.find(module + ".weight_scale_2"))
    return PackedModule{GGUF_FMT_NVFP4, 2 * weight.shape[1]};
  if (const auto format = packedType(weight)) return PackedModule{*format, weight.shape[1]};
  return {};
}

uint64_t inputsOf(const model::SafetensorsCheckpoint &checkpoint, const std::string &module) {
  if (const auto packed = packedModule(checkpoint, module)) return packed->inputs;
  return checkpoint.require(module + ".weight").shape.at(1);
}

bool holdsPacked(const model::SafetensorsCheckpoint &checkpoint) {
  constexpr std::string_view weight = ".weight";
  return std::ranges::any_of(checkpoint.names(""), [&](const std::string &name) {
    return name.ends_with(weight) && packedModule(checkpoint, name.substr(0, name.size() - weight.size()));
  });
}

uint64_t ValuePiece::end() const noexcept { return offset + loadedBytes(type, count); }

void ValuePiece::read(uint8_t *memory) const {
  uint8_t *const to = memory + offset;
  if (groupScales) {
    const uint64_t groups = tensor->shape[1] * 2 / kNvfp4Group, row = first / kNvfp4Group / groups,
                   rows = count / kNvfp4Group / groups, start = row / kNvfp4Rows * kNvfp4Rows,
                   end = (row + rows + kNvfp4Rows - 1) / kNvfp4Rows * kNvfp4Rows;
    const ReadBytes codes(*tensor, first / 2, count / 2), own(*groupScales, start * groups, (end - start) * groups);
    const Nvfp4Rows read{codes.data(), own.data(), row - start, rows, groups, scales->front()};
    return type == ValueType::Nvfp4Block ? lay(read, to) : widen(read, reinterpret_cast<float *>(to));
  }
  const uint64_t width = type == ValueType::Byte ? 1 : storedBytes(*tensor);
  const ReadBytes read(*tensor, first * width, count * width);
  const uint8_t *const stored = read.data();
  if (type == ValueType::Int8 || type == ValueType::Byte || (type == ValueType::Bf16 && tensor->dtype == "BF16"))
    std::memcpy(to, stored, count * width);
  else if (type == ValueType::Fp8Block)
    layFp8(stored, count, tensor->shape[1], &scales->at(first / tensor->shape[1]), to);
  else if (tensor->dtype == "I8") convert<int8_t>(stored, count, type, to);
  else if (tensor->dtype == kFp8) convert<Fp8>(stored, count, type, to);
  else if (tensor->dtype == "BF16") convert<uint16_t>(stored, count, type, to);
  else if (tensor->dtype == "F16") convert<__fp16>(stored, count, type, to);
  else convert<float>(stored, count, type, to);
}

OutputRange wholeModule(const model::SafetensorsCheckpoint &checkpoint, const std::string &module) {
  return {module, 0, static_cast<uint32_t>(checkpoint.require(module + ".weight").shape.at(0))};
}

ProjectionSource wholeIfThere(const model::SafetensorsCheckpoint &checkpoint, const std::string &module) {
  if (!checkpoint.find(module + ".weight")) return {};
  return {wholeModule(checkpoint, module)};
}

StoredProjection storedProjection(const model::SafetensorsCheckpoint &checkpoint, const ProjectionSource &source) {
  StoredProjection stored;
  std::string_view checked;  // the last module whose quantization was, of which many ranges can come
  const bool packed = std::ranges::any_of(
      source, [&](const OutputRange &range) { return packedModule(checkpoint, range.module).has_value(); });
  for (const auto &[module, first, count] : source) {
    const SourceTensor &weight = checkpoint.require(module + ".weight");
    const SourceTensor *bias = checkpoint.find(module + ".bias");
    const bool int8 = weight.dtype == "I8";
    const uint64_t end = uint64_t{first} + count;
    if (weight.shape.size() != 2 || weight.shape[0] < end)
      refuse(module, "does not hold outputs " + std::to_string(first) + " to " + std::to_string(end));
    const PackedModule stands =
        packedModule(checkpoint, module).value_or(PackedModule{GGUF_FMT_BF16, weight.shape[1]});
    const uint64_t outputs = weight.shape[0], inputs = stands.inputs;
    if ((packed && int8) ||
        (!stored.values.empty() &&
         (inputs != stored.inputs || int8 != stored.quantized() || (bias != nullptr) != !stored.bias.empty())))
      refuse(module, "differs in its inputs, its type or its bias from the other outputs of its projection");
    if (int8) {
      if (module != checked) requireQuantization(checkpoint, module);
      checked = module;
      const SourceTensor &scale = checkpoint.require(module + ".weight_scale");
      if (scale.dtype != "F32" || scale.shape != std::vector<uint64_t>{outputs, 1})
        refuse(module, "does not hold one F32 scale an output");
      append(stored.scales, scale, ValueType::Fp32, first, count);
    }
    if (bias) {
      if (floatTensor(checkpoint, module + ".bias").shape != std::vector<uint64_t>{outputs})
        refuse(module, "does not hold one bias an output");
      append(stored.bias, *bias, ValueType::Fp32, first, count);
    }
    if (packed) appendPacked(stored, checkpoint, module, stands, first, count);
    else
      append(stored.values, int8 ? weight : floatTensor(checkpoint, module + ".weight"),
             int8 ? ValueType::Int8 : ValueType::Bf16, first * inputs, count * inputs);
    stored.outputs += count;
    stored.inputs = static_cast<uint32_t>(inputs);
  }
  if (stored.outputs % DIFFUSION_TILE_OUTPUTS || stored.inputs % DIFFUSION_ROTATION)
    refuse(source.front().module, "is part of a projection of " + std::to_string(stored.inputs) + " inputs and " +
                                      std::to_string(stored.outputs) + " outputs, not of multiples of " +
                                      std::to_string(DIFFUSION_ROTATION) + " and " +
                                      std::to_string(DIFFUSION_TILE_OUTPUTS));
  return stored;
}

size_t int8Projections(const model::SafetensorsCheckpoint &checkpoint, std::span<const BlockSource> blocks) {
  size_t int8 = 0;
  for (const BlockSource &block : blocks)
    for (const BlockProjection &projection : kBlockProjections)
      int8 += storedProjection(checkpoint, block.*projection.source).int8(block.packedArithmetic);
  return int8;
}

// A stage transforms the highest of an index's four base-4 digits and stores it
// as the lowest, so that four stages transform each and leave it in its place,
// all in runs of consecutive values.
void rotate(std::span<float> values) {
  constexpr uint32_t quarter = DIFFUSION_ROTATION / 4;
  for (size_t group = 0; group < values.size(); group += DIFFUSION_ROTATION) {
    float stored[DIFFUSION_ROTATION];
    float *from = &values[group], *to = stored;
    for (uint32_t stage = 0; stage < 4; ++stage) {
      for (uint32_t i = 0; i < quarter; ++i) {
        const float a = from[i], b = from[quarter + i], c = from[2 * quarter + i], d = from[3 * quarter + i];
        const float half = 0.5f * (a + b + c + d);
        to[4 * i] = half - d;
        to[4 * i + 1] = half - c;
        to[4 * i + 2] = half - b;
        to[4 * i + 3] = half - a;
      }
      std::swap(from, to);
    }
  }
}

std::vector<ValuePiece> StoredTable::pieces(uint64_t first, uint64_t count) const {
  std::vector<ValuePiece> pieces;
  append(pieces, *values, ValueType::Fp32, first * width, count * width, width, scale);
  for (ValuePiece &piece : pieces) piece.groupScales = groupScales;
  return pieces;
}

void StoredTable::read(uint64_t row, std::span<float> to) const {
  for (const ValuePiece &piece : pieces(row, 1)) piece.read(reinterpret_cast<uint8_t *>(to.data()));
  finish(row, to);
}

void StoredTable::finish(uint64_t row, std::span<float> to) const {
  if (!scales.empty())
    for (float &value : to) value *= scales[row];
  if (rotated) rotate(to);
  for (size_t input = 0; input < inputScales.size(); ++input) to[input] *= inputScales[input];
}

void StoredTable::write(std::span<const uint32_t> rows, std::span<float> to) const { (*decode)(*values, rows, to); }

StoredTable storedTable(const model::SafetensorsCheckpoint &checkpoint, const std::string &module) {
  const SourceTensor &weight = checkpoint.require(module + ".weight");
  if (weight.shape.size() < 2) refuse(module, "does not hold a matrix");
  StoredTable table{&weight};
  table.width = std::accumulate(weight.shape.begin() + 1, weight.shape.end(), uint64_t{1}, std::multiplies{});
  if (const std::string scales = module + ".pre_quant_scale"; checkpoint.find(scales))
    table.inputScales = loadTensor(checkpoint, scales, {inputsOf(checkpoint, module)}).values;
  const auto packed = packedModule(checkpoint, module);
  if (weight.dtype == kFp8) {
    table.scales = rowScales(checkpoint, module, weight.shape.at(0));
  } else if (packed && packed->format == GGUF_FMT_NVFP4) {
    table.width = packed->inputs;
    const Nvfp4Scales own = nvfp4Scales(checkpoint, module);
    table.groupScales = own.groups;
    table.scale = own.all;
  } else if (packed) {
    table.decode = &decodeOf(checkpoint, module);
  } else if (weight.dtype == "I8") {
    table.rotated = quantization(checkpoint, module) != kPlainQuantization;
    if (table.rotated) requireQuantization(checkpoint, module);
    if (weight.shape.size() != 2 || (table.rotated && table.width % DIFFUSION_ROTATION))
      refuse(module, "does not hold int8 rows of a multiple of " + std::to_string(DIFFUSION_ROTATION) + " values");
    table.scales = loadTensor(checkpoint, module + ".weight_scale", {weight.shape.at(0), 1}).values;
  } else {
    static_cast<void>(floatTensor(checkpoint, module + ".weight"));
  }
  return table;
}

MetalBuffer loadPieces(metal::MetalBackend &backend, std::span<const ValuePiece> pieces, std::string_view label) {
  if (pieces.empty()) return {};
  MetalBuffer buffer = backend.allocateBuffer(pieces.back().end(), metal::BufferStorage::Shared, label);
  read(pieces, buffer.contents());
  return buffer;
}

MetalBuffer loadBf16(metal::MetalBackend &backend, const SourceTensor &tensor, std::string_view label) {
  std::vector<ValuePiece> pieces;
  append(pieces, tensor, ValueType::Bf16, 0, valueCount(tensor));
  return loadPieces(backend, pieces, label);
}

MetalBuffer loadBf16(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
                     std::string_view tensor) {
  return loadBf16(backend, floatTensor(checkpoint, tensor), tensor);
}

MetalBuffer uploadFloats(metal::MetalBackend &backend, std::span<const float> values, std::string_view label) {
  MetalBuffer buffer = backend.allocateBuffer(values.size_bytes(), metal::BufferStorage::Shared, label);
  std::ranges::copy(values, static_cast<float *>(buffer.contents()));
  return buffer;
}

std::span<float> floats(const MetalBuffer &buffer) {
  return {static_cast<float *>(buffer.contents()), buffer.sizeBytes() / sizeof(float)};
}

std::vector<float> readFloats(const SourceTensor &tensor) {
  std::vector<ValuePiece> pieces;
  append(pieces, tensor, ValueType::Fp32, 0, valueCount(tensor));
  std::vector<float> values(valueCount(tensor));
  read(pieces, values.data());
  return values;
}

StoredTensor loadTensor(const model::SafetensorsCheckpoint &checkpoint, const std::string &name,
                        const std::vector<uint64_t> &shape) {
  const SourceTensor &tensor = checkpoint.require(name);
  if (!std::ranges::equal(tensor.shape, shape, [](uint64_t held, uint64_t asked) { return !asked || held == asked; }))
    refuse(name, "does not have the shape its model gives it");
  if (!packedType(tensor) || tensor.shape.size() != 2)
    return {tensor.shape, readFloats(floatTensor(checkpoint, name))};
  StoredTensor made{tensor.shape, std::vector<float>(tensor.shape[0] * tensor.shape[1])};
  std::vector<uint32_t> rows(tensor.shape[0]);
  std::iota(rows.begin(), rows.end(), 0u);
  decodeOf(checkpoint, name)(tensor, rows, made.values);
  return made;
}

StoredTaps loadTaps(const model::SafetensorsCheckpoint &checkpoint, const std::string &module,
                    const std::vector<uint64_t> &shape) {
  const auto [held, stored] = loadTensor(checkpoint, module + ".weight", shape);
  const uint64_t outputs = held[0], inputs = held[1], taps = stored.size() / (outputs * inputs);
  StoredTaps result{static_cast<uint32_t>(outputs), std::vector<float>(stored.size()), std::vector<float>(outputs)};
  if (checkpoint.find(module + ".bias")) result.bias = loadTensor(checkpoint, module + ".bias", {outputs}).values;
  parallelFor(taps, [&](size_t tap, unsigned) {
    float *weight = &result.weights[tap * inputs * outputs];
    for (uint64_t input = 0; input < inputs; ++input)
      for (uint64_t output = 0; output < outputs; ++output)
        *weight++ = stored[(output * inputs + input) * taps + tap];
  });
  return result;
}

AffineMap loadMap(const model::SafetensorsCheckpoint &checkpoint, const std::string &module, uint64_t outputs,
                  uint64_t inputs) {
  const uint64_t held = checkpoint.require(module + ".weight").shape.at(0);
  if (outputs && outputs != held)
    refuse(module, "has " + std::to_string(held) + " outputs, not " + std::to_string(outputs));
  return loadMap(checkpoint, {module, 0, static_cast<uint32_t>(held)}, inputs);
}

AffineMap loadMap(const model::SafetensorsCheckpoint &checkpoint, const OutputRange &outputs, uint64_t inputs) {
  const auto &[module, first, count] = outputs;
  const StoredTable stored = storedTable(checkpoint, module);
  if (stored.width != inputs || uint64_t{first} + count > stored.rows())
    refuse(module, "does not map " + std::to_string(inputs) + " inputs to " + std::to_string(uint64_t{first} + count) +
                       " outputs");
  AffineMap map{std::vector<float>(count * inputs), std::vector<float>(count)};
  if (checkpoint.find(module + ".bias")) {
    const std::vector<float> bias = loadTensor(checkpoint, module + ".bias", {stored.rows()}).values;
    std::copy_n(bias.begin() + first, count, map.bias.begin());
  }
  if (stored.packed()) {
    std::vector<uint32_t> rows(count);
    std::iota(rows.begin(), rows.end(), first);
    stored.write(rows, map.weights);
    return map;
  }
  read(stored.pieces(first, count), map.weights.data());
  parallelFor(count, [&](size_t output, unsigned) {
    stored.finish(first + output, std::span(map.weights).subspan(output * inputs, inputs));
  });
  return map;
}

} // namespace splash::diffusion

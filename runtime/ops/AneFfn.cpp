#include "ops/AneFfn.hpp"

#include "Bfloat16.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "metal/abi/AneFfn.h"
#include "metal/abi/QuantFormat.h"
#include "ops/BufferExtent.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

using Element = ane::Surface::Element;

// The input channels of one matmul: the ANE runs an FFN in segments faster than in one.
constexpr uint32_t kSegment = 2560;
static_assert(kSegment % ANE_FFN_INPUT_BLOCK == 0 && kSegment % ANE_FFN_INTERMEDIATE_BLOCK == 0 &&
                  kSegment % ANE_FFN_TILE == 0,
              "segments hold whole rotation blocks and packing tiles");
// The most ANE channels one matmul computes where gate and up run in blocks (gateUpInBlocks).
constexpr uint32_t kOutputBlock = 1024;
// Blocks pay from Apple11's Neural Engine on; before it they run slower or compile far longer.
constexpr bool gateUpInBlocks(uint32_t appleGpuFamily) noexcept { return appleGpuFamily >= 11; }

// The most hidden channels: ane_ffn_rotate's fewest simdgroups at their most blocks each.
constexpr uint32_t kMostHidden = ANE_FFN_INPUT_BLOCK * (ANE_FFN_ROTATE_THREADS / 32) * ANE_FFN_ROTATE_BLOCKS;
static_assert(ANE_FFN_INPUT_BLOCK % ANE_FFN_TILE == 0 && ANE_FFN_INPUT_BLOCK % ANE_FFN_WEIGHT_ROWS == 0,
              "a hidden size the rotation takes packs its last segment in whole tiles and stages down's rows whole");
// The channels a split moves in: whole rotation blocks for the ANE, whole weight-plane tiles for the GPU.
constexpr uint32_t kChannelUnit = std::max(QUANT_TILE_ROWS, ANE_FFN_INTERMEDIATE_BLOCK);
static_assert(kChannelUnit % ANE_FFN_WEIGHT_ROWS == 0,
              "the weight kernels' threadgroups take whole rows of gate's and up's ANE channels");
static_assert(kMostHidden + 1 <= AneFfn::kMostAneChannels &&
                  kSegment <= AneFfn::kMostAneChannels && AneFfn::kMaximumRows <= AneFfn::kMostAneChannels,
              "a function's other dimensions stay within the most channels every Mac compiles");
// How long an ANE evaluation may run once released. Metal fails a command buffer whose event wait stays unmet for
// supervision::kGpuWaitLimit and, once two failed so, ignores the queue's later commands.
constexpr auto kHandoffBound = std::chrono::seconds(2);
static_assert(kHandoffBound < supervision::kGpuWaitLimit);
// For compiling and loading the program, so long that only a service that stopped answering runs out of it.
constexpr auto kProgramLimit = std::chrono::seconds(210);
// For unloading the program on the idle release or loading it again, while the engine's loop waits.
constexpr auto kReloadLimit = std::chrono::seconds(10);

uint32_t gpuChannels(uint32_t intermediate, uint32_t aneUnits) {
  if (!aneUnits || aneUnits >= intermediate / kChannelUnit)
    throw std::invalid_argument("ANE FFN split leaves the GPU or the ANE no channels");
  return intermediate - aneUnits * kChannelUnit;
}

std::vector<uint32_t> segments(uint32_t channels) {
  std::vector<uint32_t> result;
  for (uint32_t begin = 0; begin < channels; begin += kSegment) result.push_back(std::min(kSegment, channels - begin));
  return result;
}

} // namespace

const char *AneFfn::unsupported(std::span<const SwiGluProjections> layers) {
  if (layers.empty()) return "ANE FFN split has no layers";
  if (!fits(static_cast<uint32_t>(layers.size()), Steps::One))
    return "ANE FFN split has more layers than the Neural Engine holds evaluations of in flight";
  const uint32_t hidden = layers.front().gate->inputSize, intermediate = layers.front().gate->outputSize;
  if (!rotateThreads(hidden)) return "ANE FFN split needs a hidden size ane_ffn_rotate takes";
  if (intermediate % kChannelUnit || intermediate < 2 * kChannelUnit)
    return "ANE FFN split needs two or more whole rotation blocks of intermediate channels";
  for (const SwiGluProjections &layer : layers) {
    for (const Projection *projection : {layer.gate, layer.up, layer.down}) {
      if (projection->lora) return "the ANE split does not apply FFN LoRA updates";
      if (!projection->takesPlaneViews())
        return "ANE FFN split needs unrotated quantized projections";
    }
    if (layer.gate->outputSize != intermediate || layer.gate->inputSize != hidden ||
        layer.up->outputSize != intermediate || layer.up->inputSize != hidden || layer.down->outputSize != hidden ||
        layer.down->inputSize != intermediate)
      return "ANE FFN split layers differ in shape";
  }
  return nullptr;
}

uint32_t AneFfn::rotateThreads(uint32_t hidden) noexcept {
  if (!hidden || hidden % ANE_FFN_INPUT_BLOCK || hidden > kMostHidden) return 0;
  const uint32_t blocks = hidden / ANE_FFN_INPUT_BLOCK;
  for (uint32_t simdgroups = ANE_FFN_ROTATE_THREADS / 32; simdgroups <= ANE_FFN_ROTATE_SIMDGROUPS; ++simdgroups)
    if (blocks % simdgroups == 0 && blocks / simdgroups <= ANE_FFN_ROTATE_BLOCKS) return 32 * simdgroups;
  return 0;
}

uint32_t AneFfn::units(std::span<const SwiGluProjections> layers) {
  if (const char *reason = unsupported(layers)) throw std::invalid_argument(reason);
  return layers.front().gate->outputSize / kChannelUnit;
}

uint32_t AneFfn::limitedUnits(uint32_t units, uint32_t programs) noexcept {
  return std::min(units - 1, programs * (kMostAneChannels / kChannelUnit));
}

std::string AneFfn::calibrationKey(std::span<const SwiGluProjections> layers, const Linear &linear) {
  if (const char *reason = unsupported(layers)) throw std::invalid_argument(reason);
  std::string key = "ane-ffn calibration";
  for (const SwiGluProjections &layer : layers)
    for (const Projection *projection : {layer.gate, layer.up, layer.down})
      key += " " + std::to_string(projection->outputSize) + "x" + std::to_string(projection->inputSize) + ":g" +
             std::to_string(projection->blocks().segments.front().kernelFormat());
  return key + " int8-activations " + (linear.int8Activations() == Int8Activations::Off ? "off" : "on");
}

namespace {

// Over gate's and up's hidden inputs, or over down's intermediate inputs.
enum class Rotation : uint8_t { Inputs, Intermediate };
std::string kernel(const char *name, Rotation rotation) {
  return std::string(name) + (rotation == Rotation::Inputs ? "_inputs" : "_intermediate");
}

// The Hadamard signs D of the rotations R = D H / sqrt(n); a block of n values takes the first n.
std::array<float, ANE_FFN_INTERMEDIATE_BLOCK> rotationSigns() {
  std::mt19937 generator(20260930);
  std::array<float, ANE_FFN_INTERMEDIATE_BLOCK> signs{};
  for (float &sign : signs) sign = (generator() & 1) ? -1.0f : 1.0f;
  return signs;
}

// The rotation as the [channels, ANE_FFN_INTERMEDIATE_BLOCK, 1, 1] weight of a grouped 1x1 convolution.
std::vector<uint8_t> rotationBlob(uint32_t channels, const std::array<float, ANE_FFN_INTERMEDIATE_BLOCK> &signs) {
  constexpr uint32_t block = ANE_FFN_INTERMEDIATE_BLOCK;
  std::vector<_Float16> values(uint64_t{channels} * block);
  const float norm = 1.0f / std::sqrt(float(block));
  for (uint32_t channel = 0; channel < channels; ++channel)
    for (uint32_t input = 0; input < block; ++input) {
      const uint32_t output = channel % block;
      const float hadamard = (std::popcount(output & input) & 1) ? -1.0f : 1.0f;
      values[uint64_t{channel} * block + input] = _Float16(signs[output] * hadamard * norm);
    }
  return ane::constantBlob(values);
}

std::string functionName(uint32_t channels, uint32_t rows) {
  return "ffn" + std::to_string(channels) + "_" + std::to_string(rows);
}

std::string dimensions(uint64_t rows, uint64_t width) {
  return "[1, 1, " + std::to_string(rows) + ", " + std::to_string(width) + "]";
}
std::string tensor(const char *type, uint64_t rows, uint64_t width) {
  return std::string("tensor<") + type + ", " + dimensions(rows, width) + ">";
}
// Written exactly: MIL rounds it to the nearest fp16.
std::string fp16(double value) {
  char text[32];
  std::snprintf(text, sizeof text, "fp16(%a)", value);
  return text;
}
// The least peak a token's rotated intermediate row is quantized against, relative to its input scale.
constexpr double kIntermediateFloor = 0x1p-9;
static_assert(ANE_FFN_INT8_PEAK / kIntermediateFloor <= 65504.0,
              "the int8 peak over the floor fits fp16");

std::vector<uint32_t> functionRows(uint32_t most) {
  std::vector<uint32_t> rows;
  for (uint32_t row = AneFfn::kMinimumRows; row <= most; row += AneFfn::kProgramStep) rows.push_back(row);
  return rows;
}

// An fp16 NaN, which the join flags where the ANE leaves it.
constexpr uint16_t kHalfNaN = 0x7e00;
// The most the RMS of the split's difference from the GPU alone may be of the RMS of what the ANE adds: int8 stays
// well below it, while a function that computes other values nears 1.
constexpr double kMaximumAneError = 0.10;

std::vector<float> bf16Values(const metal::MetalBuffer &buffer, uint64_t count) {
  const auto *bits = static_cast<const uint16_t *>(buffer.contents());
  if (!bits || buffer.sizeBytes() < count * sizeof(uint16_t))
    throw std::invalid_argument("ANE FFN check reads rows the CPU cannot");
  std::vector<float> values(count);
  for (uint64_t i = 0; i < count; ++i) values[i] = widenBfloat16(bits[i]);
  return values;
}

} // namespace

AneFfn::Planes::Planes(const Projection &projection) {
  const QuantizedSegment &segment = projection.blocks().segments.front();
  requireSegmentPlanes(segment, "ANE FFN projection");
  groups = projection.inputSize / 32;
  format = segment.kernelFormat();
  buffers = {segment.plane0, segment.plane1Slot(), segment.meta};
}

AneFfn::Shape AneFfn::shapeOf(std::span<const SwiGluProjections> layers, uint32_t aneUnits) {
  if (const char *reason = unsupported(layers)) throw std::invalid_argument(reason);
  Shape shape;
  shape.hidden = layers.front().gate->inputSize;
  shape.intermediate = layers.front().gate->outputSize;
  shape.layers = static_cast<uint32_t>(layers.size());
  shape.gpu = gpuChannels(shape.intermediate, aneUnits);
  shape.ane = shape.intermediate - shape.gpu;
  shape.inputSegments = segments(shape.hidden);
  shape.downSegments = segments(shape.ane);
  return shape;
}

std::vector<AneFfn::Shape> AneFfn::partsOf(const Shape &shape, uint32_t programs) {
  if (!programs || programs > kMostPrograms)
    throw std::invalid_argument("ANE FFN split of " + std::to_string(programs) + " programs");
  std::vector<Shape> parts;
  uint32_t end = shape.intermediate, units = shape.ane / kChannelUnit;
  for (uint32_t left = programs; left && units; --left) {
    const uint32_t taken = (units + left - 1) / left;
    Shape &part = parts.emplace_back(shape);
    part.ane = taken * kChannelUnit;
    part.intermediate = end;
    part.gpu = end -= part.ane;
    part.downSegments = segments(part.ane);
    units -= taken;
  }
  return parts;
}

uint64_t AneFfn::rowScaleBytes(const Shape &shape) {
  return uint64_t{shape.layers} * (2 * shape.ane + shape.hidden) * sizeof(_Float16);
}

template <class MakeBuffer, class MakeSurface>
AneFfn::Memory AneFfn::allocate(std::span<const Shape> parts, End end, uint32_t steps, uint32_t stepRows,
                                MakeBuffer &&buffer, MakeSurface &&surface) {
  const Shape &shape = parts.front();
  Memory memory;
  memory.signs = buffer(ANE_FFN_INTERMEDIATE_BLOCK * sizeof(float), "ane ffn signs");
  memory.codes = buffer(uint64_t{stepRows} * shape.hidden, "ane ffn input codes");
  memory.status = buffer(sizeof(uint32_t), "ane ffn status");
  if (end == End::PostNorm)
    memory.zeros = buffer(uint64_t{stepRows} * shape.hidden * sizeof(uint16_t), "ane ffn zeros");
  for (uint32_t step = 0; step < steps; ++step) {
    StepSurfaces &rows = memory.steps.emplace_back();
    for (const uint32_t width : shape.inputSegments) rows.inputs.push_back(surface(width, stepRows, Element::Int8));
    rows.tokenScale = surface(1, stepRows, Element::Float16);
    for (size_t program = 0; program < parts.size(); ++program)
      rows.partials.push_back(surface(shape.hidden + 1, stepRows, Element::Float16));
  }
  for (const Shape &part : parts)
    for (Weights &set : memory.sets.emplace_back()) {
      for (const uint32_t width : part.inputSegments) {
        set.gate.push_back(surface(part.ane, width, Element::Int8));
        set.up.push_back(surface(part.ane, width, Element::Int8));
      }
      for (const uint32_t width : part.downSegments) set.down.push_back(surface(part.hidden, width, Element::Int8));
      set.gateScale = surface(part.ane, 1, Element::Float16);
      set.upScale = surface(part.ane, 1, Element::Float16);
      set.downScale = surface(part.hidden, 1, Element::Float16);
    }
  return memory;
}

uint64_t AneFfn::plannedBytes(std::span<const SwiGluProjections> layers, Shares shares, End end) {
  uint64_t bytes = 0;
  for (const uint32_t units : {shares.oneStep, shares.twoSteps})
    if (units)
      for (const Shape &part : partsOf(shapeOf(layers, units), shares.programs)) bytes += alignUp(rowScaleBytes(part));
  static_cast<void>(allocate(
      partsOf(shapeOf(layers, shares.most()), shares.programs), end, shares.steps(), shares.stepRows(),
      [&](uint64_t size, const char *) {
        bytes += alignUp(size);
        return metal::MetalBuffer{};
      },
      [&](uint32_t rows, uint32_t width, Element element) {
        bytes += ane::Surface::bytes(rows, width, element);
        return ane::Surface{};
      }));
  return bytes;
}

// x<k>, tx: segment k's rotated int8 input rows and their token scales; wg<k>, sg and wu<k>, su: gate's and up's int8
// rows and row scales; wd<i>, sd: down's over segment i of its ANE inputs.
std::vector<AneFfn::Input> AneFfn::programInputs(const Shape &shape, const Memory &memory, uint32_t program) {
  const std::array<Weights, 2> &sets = memory.sets.at(program);
  const auto both = [&](auto member) { return std::array{&(sets[0].*member), &(sets[1].*member)}; };
  const StepSurfaces &first = memory.steps.front(), &last = memory.steps.back();
  std::vector<Input> inputs;
  for (uint32_t k = 0; k < first.inputs.size(); ++k)
    inputs.push_back({"x" + std::to_string(k), {&first.inputs[k], &last.inputs[k]}, shape.inputSegments[k], 0});
  inputs.push_back({"tx", {&first.tokenScale, &last.tokenScale}, 1, 0});
  for (uint32_t k = 0; k < first.inputs.size(); ++k) {
    const uint32_t width = shape.inputSegments[k];
    inputs.push_back({"wg" + std::to_string(k), {&sets[0].gate[k], &sets[1].gate[k]}, shape.ane, width});
    inputs.push_back({"wu" + std::to_string(k), {&sets[0].up[k], &sets[1].up[k]}, shape.ane, width});
  }
  inputs.push_back({"sg", both(&Weights::gateScale), shape.ane, 1});
  inputs.push_back({"su", both(&Weights::upScale), shape.ane, 1});
  for (uint32_t i = 0; i < shape.downSegments.size(); ++i)
    inputs.push_back({"wd" + std::to_string(i), {&sets[0].down[i], &sets[1].down[i]}, shape.hidden,
                      shape.downSegments[i]});
  inputs.push_back({"sd", both(&Weights::downScale), shape.hidden, 1});
  return inputs;
}

// int8 values are dequantized by 1 / ANE_FFN_INT8_UNIT against fp16 overflow, which the scales carry back. The
// output's last row holds each token's intermediate scale, which the join multiplies in fp32 (ane_ffn_join).
std::string AneFfn::function(const Shape &shape, std::span<const Input> inputs, const ane::Surface &output,
                             uint32_t rows, bool blocks) {
  const auto segmentCount = static_cast<uint32_t>(shape.inputSegments.size());
  const uint32_t channels = shape.ane;
  const std::string unit = fp16(1.0 / ANE_FFN_INT8_UNIT);
  std::string parameters, body;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  const auto f16 = [&](const std::string &name, uint64_t height, uint64_t width, const std::string &expression) {
    line(tensor("fp16", height, width) + " " + name + " = " + expression);
  };
  for (const Input &input : inputs) {
    const uint32_t width = input.width ? input.width : rows;
    parameters +=
        (parameters.empty() ? "" : ", ") + input.surfaces[0]->bufferType(input.rows, width) + " " + input.name;
    line(tensor(ane::Surface::milType(input.surfaces[0]->element), input.rows, width) + " " + input.name +
         "_t = tensor_buffer_to_tensor<ios17>(input = " + input.name + ")");
  }
  const auto matmul = [&](const std::string &name, const std::string &weights, const std::string &values,
                          uint64_t height, uint64_t width) {
    f16(weights + "_d", height, width, "dequantize(input = " + weights + "_t, scale = " + unit + ")");
    line(tensor("fp16", height, rows) + " " + name +
         " = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + weights + "_d, y = " + values + ")");
  };
  const auto sum = [&](const std::string &prefix, size_t terms, uint64_t height) {
    std::string total = prefix + "0";
    for (size_t term = 1; term < terms; ++term) {
      const std::string next = prefix + "_sum" + std::to_string(term);
      f16(next, height, rows, "add(x = " + total + ", y = " + prefix + std::to_string(term) + ")");
      total = next;
    }
    return total;
  };
  const auto slice = [&](const char *type, const std::string &name, const std::string &source, uint64_t begin,
                         uint64_t count, uint64_t width) {
    line(tensor(type, count, width) + " " + name + " = slice_by_size(x = " + source +
         ", begin = tensor<int32, [4]>([0, 0, " + std::to_string(begin) + ", 0]), size = tensor<int32, [4]>(" +
         dimensions(count, width) + "))");
  };
  // `count` output channels from `begin`: the segments' weight rows times their values, summed, times `scales`.
  struct Matmul final {
    std::string weights, values;
    uint32_t width;
  };
  const auto project = [&](const std::string &name, std::span<const Matmul> matmuls, const std::string &scales,
                           uint64_t begin, uint64_t count, uint64_t height) {
    const bool whole = count == height;
    std::string total;
    for (size_t term = 0; term < matmuls.size(); ++term) {
      const auto &[weights, values, width] = matmuls[term];
      const std::string product = name + "_m" + std::to_string(term);
      if (!whole) slice("int8", product + "_w", weights + "_t", begin, count, width);
      f16(product + "_wd", count, width,
          "dequantize(input = " + (whole ? weights + "_t" : product + "_w") + ", scale = " + unit + ")");
      f16(product, count, rows,
          "matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + product + "_wd, y = " + values +
              ")");
      if (term) f16(product + "_sum", count, rows, "add(x = " + total + ", y = " + product + ")");
      total = term ? product + "_sum" : product;
    }
    if (!whole) slice("fp16", name + "_scale", scales + "_t", begin, count, 1);
    f16(name, count, rows, "mul(x = " + total + ", y = " + (whole ? scales + "_t" : name + "_scale") + ")");
  };
  if (blocks) {
    std::vector<Matmul> gate, up;
    for (uint32_t k = 0; k < segmentCount; ++k) {
      const std::string index = std::to_string(k), x = "x" + index;
      f16(x + "_d", shape.inputSegments[k], rows, "dequantize(input = " + x + "_t, scale = " + unit + ")");
      gate.push_back({"wg" + index, x + "_d", shape.inputSegments[k]});
      up.push_back({"wu" + index, x + "_d", shape.inputSegments[k]});
    }
    std::string intermediate;
    for (uint64_t begin = 0; begin < channels; begin += kOutputBlock) {
      const uint64_t count = std::min<uint64_t>(kOutputBlock, channels - begin);
      const std::string b = "b" + std::to_string(begin / kOutputBlock) + "_",
                        h = channels > kOutputBlock ? b + "h" : "h";
      project(b + "gs", gate, "sg", begin, count, channels);
      project(b + "us", up, "su", begin, count, channels);
      // silu(g) = g/2 (1 + tanh(g/2)): the ANE's sigmoid is too coarse for small pre-activations.
      f16(b + "gt", count, rows, "mul(x = " + b + "gs, y = tx_t)");
      f16(b + "gh", count, rows, "mul(x = " + b + "gt, y = " + fp16(0.5) + ")");
      f16(b + "th", count, rows, "tanh(x = " + b + "gh)");
      f16(b + "tp", count, rows, "add(x = " + b + "th, y = " + fp16(1.0) + ")");
      f16(b + "silu", count, rows, "mul(x = " + b + "gh, y = " + b + "tp)");
      f16(h, count, rows, "mul(x = " + b + "silu, y = " + b + "us)");
      intermediate += (intermediate.empty() ? "" : ", ") + h;
    }
    if (channels > kOutputBlock)
      f16("h", channels, rows, "concat(axis = int32(2), interleave = bool(false), values = (" + intermediate + "))");
  } else {
    for (uint32_t k = 0; k < segmentCount; ++k) {
      const std::string x = "x" + std::to_string(k);
      f16(x + "_d", shape.inputSegments[k], rows, "dequantize(input = " + x + "_t, scale = " + unit + ")");
    }
    for (const char *projection : {"g", "u"}) {
      const std::string p = projection;
      for (uint32_t k = 0; k < segmentCount; ++k)
        matmul(p + "m" + std::to_string(k), "w" + p + std::to_string(k), "x" + std::to_string(k) + "_d", channels,
               shape.inputSegments[k]);
      f16(p + "s", channels, rows, "mul(x = " + sum(p + "m", segmentCount, channels) + ", y = s" + p + "_t)");
    }
    f16("gt", channels, rows, "mul(x = gs, y = tx_t)");
    f16("gh", channels, rows, "mul(x = gt, y = " + fp16(0.5) + ")");
    f16("th", channels, rows, "tanh(x = gh)");
    f16("tp", channels, rows, "add(x = th, y = " + fp16(1.0) + ")");
    f16("silu", channels, rows, "mul(x = gh, y = tp)");
    f16("h", channels, rows, "mul(x = silu, y = us)");
  }
  const std::string c = std::to_string(channels), r = std::to_string(rows),
                    block = std::to_string(ANE_FFN_INTERMEDIATE_BLOCK);
  line("tensor<fp16, [1, " + c + ", 1, " + r + "]> h4 = reshape(x = h, shape = tensor<int32, [4]>([1, " + c + ", 1, " +
       r + "]))");
  line("tensor<fp16, [" + c + ", " + block +
       ", 1, 1]> rotation = const()[name = string(\"rotation\"), val = tensor<fp16, [" + c + ", " + block +
       ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" +
       std::to_string(ane::kConstantOffset) + ")))]");
  line("tensor<fp16, [1, " + c + ", 1, " + r + "]> hr4 = conv(dilations = tensor<int32, [2]>([1, 1]), groups = int32(" +
       std::to_string(channels / ANE_FFN_INTERMEDIATE_BLOCK) +
       "), pad = tensor<int32, [4]>([0, 0, 0, 0]), pad_type = string(\"valid\"), strides = tensor<int32, [2]>([1, "
       "1]), weight = rotation, x = h4)");
  f16("hr", channels, rows, "reshape(x = hr4, shape = tensor<int32, [4]>(" + dimensions(channels, rows) + "))");
  f16("habs", channels, rows, "abs(x = hr)");
  f16("peak", 1, rows, "reduce_max(x = habs, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))");
  f16("floor", 1, rows, "maximum(x = peak, y = " + fp16(kIntermediateFloor) + ")");
  f16("inverse", 1, rows, "real_div(x = " + fp16(ANE_FFN_INT8_PEAK) + ", y = floor)");
  f16("hs", channels, rows, "mul(x = hr, y = inverse)");
  line(tensor("int8", channels, rows) + " hq = quantize(input = hs, scale = fp16(1), output_dtype = string(\"int8\"))");
  f16("hd", channels, rows, "dequantize(input = hq, scale = " + unit + ")");
  f16("hscale", 1, rows, "mul(x = floor, y = " + fp16(double(ANE_FFN_INT8_UNIT) / ANE_FFN_INT8_PEAK) + ")");
  if (blocks) {
    std::vector<Matmul> down;
    uint32_t input = 0;
    for (size_t i = 0; i < shape.downSegments.size(); ++i) {
      const uint32_t width = shape.downSegments[i];
      const std::string index = std::to_string(i);
      slice("fp16", "hd" + index, "hd", input, width, rows);
      down.push_back({"wd" + index, "hd" + index, width});
      input += width;
    }
    project("ds", down, "sd", 0, shape.hidden, shape.hidden);
  } else {
    uint32_t begin = 0;
    for (size_t i = 0; i < shape.downSegments.size(); ++i) {
      const uint32_t width = shape.downSegments[i];
      const std::string index = std::to_string(i), part = "hd" + index;
      f16(part, width, rows,
          "slice_by_size(x = hd, begin = tensor<int32, [4]>([0, 0, " + std::to_string(begin) +
              ", 0]), size = tensor<int32, [4]>(" + dimensions(width, rows) + "))");
      matmul("dm" + index, "wd" + index, part, shape.hidden, width);
      begin += width;
    }
    f16("ds", shape.hidden, rows, "mul(x = " + sum("dm", shape.downSegments.size(), shape.hidden) + ", y = sd_t)");
  }
  f16("yt", shape.hidden + 1, rows, "concat(axis = int32(2), interleave = bool(false), values = (ds, hscale))");
  line(output.bufferType(shape.hidden + 1, rows) +
       " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
       "strides = tensor<int64, [4]>(" + output.strides(shape.hidden + 1) + "))");
  return "    func " + functionName(shape.ane, rows) + "<ios18>(" + parameters + ") {\n" + body + "    } -> (y);\n";
}

AneFfn::AneFfn(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
               Shares shares, Rows rows, std::function<bool()> interrupted, std::optional<bool> blocks, End end)
    : AneFfn(backend, linear, layers, shares, std::move(interrupted), programRows(shares), blocks, end) {
  setRows(rows);
}

std::array<std::vector<uint32_t>, 2> AneFfn::programRows(Shares shares) {
  if (!shares.twoSteps) return {shares.oneStep ? functionRows(kMaximumRows) : std::vector<uint32_t>{}, {}};
  return {shares.oneStep ? functionRows(kTwoStepRows) : std::vector<uint32_t>{}, functionRows(kMaximumRows / 2)};
}

// A share's functions (programRows) hold every row count from kMinimumRows to its last function's.
void AneFfn::setRows(Rows rows) {
  const auto &[one, two] = shares_;
  const uint32_t lastOneStep = rows.twoSteps ? rows.twoSteps - 1 : kMaximumRows;
  if ((!rows.oneStep && !rows.twoSteps) ||
      (rows.oneStep && (!one || rows.oneStep < kMinimumRows || rows.oneStep > lastOneStep ||
                        lastOneStep > one->parts.front().evaluations.back().rows)) ||
      (rows.twoSteps && (!two || rows.twoSteps < kTwoStepRows || rows.twoSteps > kMaximumRows)))
    throw std::invalid_argument("ANE FFN split has no function of its rows");
  rows_ = rows;
}

AneFfn::AneFfn(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
               Shares shares, std::function<bool()> interrupted,
               const std::array<std::vector<uint32_t>, 2> &functionRows, std::optional<bool> blocks, End end)
    : backend_(backend), linear_(linear), end_(end), shape_(shapeOf(layers, shares.most())),
      stepRows_(functionRows[1].empty() ? kMaximumRows : functionRows[1].back()),
      rows_{shares.oneStep ? kMinimumRows : 0, shares.twoSteps ? kTwoStepRows : 0},
      steps_(shares.oneStep ? Steps::One : Steps::Two), handoff_(backend, kHandoffBound) {
  if (shares.twoSteps && !fits(static_cast<uint32_t>(layers.size()), Steps::Two))
    throw std::invalid_argument("ANE FFN split of " + std::to_string(layers.size()) +
                                " layers queues more evaluations in two steps than the Neural Engine holds in flight");
  const auto buffer = [&](uint64_t bytes, const char *label) {
    metal::MetalBuffer made = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    allocatedBytes_ += made.allocatedBytes();
    return made;
  };
  const std::vector<Shape> most = partsOf(shape_, shares.programs);
  const auto surface = [&](uint32_t rows, uint32_t width, Element element) {
    ane::Surface made = ane::Surface::create(backend_, rows, width, element);
    allocatedBytes_ += made.buffer.allocatedBytes();
    return made;
  };
  memory_ = allocate(most, end_, shares.steps(), stepRows_, buffer, surface);
  const std::array<float, ANE_FFN_INTERMEDIATE_BLOCK> signs = rotationSigns();
  std::memcpy(memory_.signs.contents(), signs.data(), sizeof signs);
  *static_cast<uint32_t *>(memory_.status.contents()) = 0;
  if (memory_.zeros) std::memset(memory_.zeros.contents(), 0, memory_.zeros.sizeBytes());

  for (const SwiGluProjections &source : layers) planes_.push_back({Planes(*source.gate), Planes(*source.up),
                                                                    Planes(*source.down)});
  std::vector<std::string> texts(most.size(), "program(1.3)\n{\n");
  // By kind of command and program.
  std::array<std::vector<std::vector<Input>>, 2> inputs;
  for (const Steps steps : {Steps::One, Steps::Two}) {
    const auto kind = static_cast<size_t>(steps);
    const uint32_t units = steps == Steps::One ? shares.oneStep : shares.twoSteps;
    if (!units != functionRows[kind].empty())
      throw std::invalid_argument("ANE FFN split has a kind of command without its share or its functions");
    if (!units) continue;
    Share &share = shares_[kind].emplace();
    share.shape = shapeOf(layers, units);
    for (const SwiGluProjections &source : layers)
      share.layers.push_back({source.gate->rows(backend_, {{0, share.shape.gpu}}),
                              source.up->rows(backend_, {{0, share.shape.gpu}}),
                              source.down->leadingInputs(share.shape.gpu)});
    for (Shape &shape : partsOf(share.shape, shares.programs)) {
      const auto program = static_cast<uint32_t>(share.parts.size());
      Part &part = share.parts.emplace_back(Part{std::move(shape), {}, {}});
      part.rowScales = buffer(rowScaleBytes(part.shape), "ane ffn row scales");
      inputs[kind].push_back(programInputs(part.shape, memory_, program));
      // Shares of the same channels share the functions of the same rows.
      for (const uint32_t rows : functionRows[kind])
        if (texts[program].find(" " + functionName(part.shape.ane, rows) + "<") == std::string::npos)
          texts[program] += function(part.shape, inputs[kind].back(), memory_.steps.front().partials[program], rows,
                                     blocks.value_or(gateUpInBlocks(backend.capabilities().appleGpuFamily)));
    }
  }
  for (size_t program = 0; program < most.size(); ++program)
    programs_.push_back(std::make_unique<ane::Program>(texts[program] + "}\n", rotationBlob(most[program].ane, signs),
                                                       ane::Program::Limits{kProgramLimit, interrupted}));
  for (size_t kind = 0; kind < shares_.size(); ++kind)
    for (size_t index = 0; shares_[kind] && index < shares_[kind]->parts.size(); ++index) {
      const ane::Program &program = *programs_[index];
      Part &part = shares_[kind]->parts[index];
      const std::vector<Input> &read = inputs[kind][index];
      for (const uint32_t rows : functionRows[kind]) {
        Evaluation &evaluation = part.evaluations.emplace_back();
        evaluation.rows = rows;
        const uint32_t procedure = program.procedure(functionName(part.shape.ane, rows));
        for (uint32_t set = 0; set < 2; ++set)
          for (uint32_t step = 0; step <= kind; ++step) {
            std::vector<ane::Surface> surfaces;
            for (const std::string &name : program.inputs(procedure)) {
              const auto input = std::ranges::find(read, name, &Input::name);
              if (input == read.end()) throw std::logic_error("ANE FFN program has an unknown input " + name);
              surfaces.push_back(*input->surfaces[input->width ? set : step]);
            }
            evaluation.bindings[set].push_back(program.bind(procedure, surfaces, memory_.steps[step].partials[index]));
          }
      }
    }

  metal::CommandGraph graph;
  const auto addScales = [&](const Part &part, uint32_t layer) {
    const Shape &channels = part.shape;
    const auto add = [&](Matrix matrix, uint32_t row, uint32_t input, uint32_t width, uint32_t rows,
                         Rotation rotation) {
      const Planes &planes = planes_[layer][static_cast<size_t>(matrix)];
      graph.add(kernel("ane_ffn_row_scale_gguf", rotation),
                {planes.buffers[0], planes.buffers[1], planes.buffers[2], rowScales(part, layer, matrix),
                 memory_.signs},
                AneFfnWeightParams{planes.groups, row, input, width, 0, 0, rows},
                {rows / ANE_FFN_WEIGHT_ROWS, 1, 1}, {ANE_FFN_WEIGHT_THREADS, 1, 1});
      graph.specialize({{ANE_FFN_CONSTANT_FORMAT, planes.format}});
    };
    add(Matrix::Gate, channels.gpu, 0, channels.hidden, channels.ane, Rotation::Inputs);
    add(Matrix::Up, channels.gpu, 0, channels.hidden, channels.ane, Rotation::Inputs);
    add(Matrix::Down, 0, channels.gpu, channels.ane, channels.hidden, Rotation::Intermediate);
  };
  for (const std::optional<Share> &share : shares_)
    if (share)
      for (const Part &part : share->parts)
        for (uint32_t layer = 0; layer < planes_.size(); ++layer) addScales(part, layer);
  static_cast<void>(backend_.submitCommandAsync(graph.dispatches()).wait());
}

double AneFfn::share(Steps steps) const noexcept {
  const std::optional<Share> &share = shares_[static_cast<size_t>(steps)];
  return share ? static_cast<double>(share->shape.ane) / share->shape.intermediate : 0.0;
}

uint32_t AneFfn::minimumRows() const noexcept { return rows_.oneStep ? rows_.oneStep : rows_.twoSteps; }

bool AneFfn::splits(uint32_t rows) const {
  return rows >= minimumRows() && rows <= kMaximumRows && !handoff_.retired() && !pause_.paused();
}

AneFfn::Steps AneFfn::steps(uint32_t rows) const noexcept {
  return rows_.twoSteps && rows >= rows_.twoSteps ? Steps::Two : Steps::One;
}

// Halves, the first the larger.
uint32_t AneFfn::firstStepRows(uint32_t rows) const {
  return splits(rows) && steps(rows) == Steps::Two ? (rows + 1) / 2 : rows;
}

const AneFfn::Share &AneFfn::share() const {
  const std::optional<Share> &share = shares_[static_cast<size_t>(steps_)];
  if (!share) throw std::logic_error("ANE FFN split takes no command of this kind");
  return *share;
}

metal::MetalBuffer AneFfn::rowScales(const Part &part, uint32_t layer, Matrix matrix) const {
  const Shape &channels = part.shape;
  const uint64_t perLayer = 2 * channels.ane + channels.hidden, before = static_cast<uint64_t>(matrix);
  return backend_.view(part.rowScales, (layer * perLayer + before * channels.ane) * sizeof(_Float16),
                       uint64_t{matrix == Matrix::Down ? channels.hidden : channels.ane} * sizeof(_Float16));
}

// The ANE's channel units go in descending order (ane_ffn_descending), so any share's are the leading ones.
void AneFfn::addWeights(metal::CommandGraph &graph, uint32_t layer, uint32_t set) const {
  const std::array<Planes, 3> &source = planes_.at(layer);
  const std::vector<Part> &parts = share().parts;
  for (size_t program = 0; program < parts.size(); ++program) {
    const Part &part = parts[program];
    const Shape &channels = part.shape;
    const Weights &target = memory_.sets[program][set];
    const auto add = [&](Matrix matrix, const ane::Surface &output, const ane::Surface &scale, uint32_t row,
                         uint32_t input, uint32_t width, uint32_t rows, Rotation rotation) {
      const Planes &planes = source[static_cast<size_t>(matrix)];
      const uint32_t scaleStride = scale.strideBytes / uint32_t{sizeof(_Float16)};
      requireBytes(output.buffer, rowBytes(rows, output.strideBytes, width, 1), "ANE FFN weight surface");
      requireBytes(scale.buffer, rowBytes(rows, scaleStride, 1, sizeof(_Float16)), "ANE FFN weight scale surface");
      graph.add(kernel("ane_ffn_weights_gguf", rotation),
                {planes.buffers[0], planes.buffers[1], planes.buffers[2], rowScales(part, layer, matrix),
                 output.buffer, scale.buffer, memory_.signs},
                AneFfnWeightParams{planes.groups, row, input, width, output.strideBytes, scaleStride, rows},
                {rows / ANE_FFN_WEIGHT_ROWS, (width + ANE_FFN_INTERMEDIATE_BLOCK - 1) / ANE_FFN_INTERMEDIATE_BLOCK, 1},
                {ANE_FFN_WEIGHT_THREADS, 1, 1});
      graph.specialize({{ANE_FFN_CONSTANT_FORMAT, planes.format}});
    };
    uint32_t input = 0;
    for (size_t k = 0; k < channels.inputSegments.size(); ++k) {
      const uint32_t width = channels.inputSegments[k];
      add(Matrix::Gate, target.gate[k], target.gateScale, channels.gpu, input, width, channels.ane, Rotation::Inputs);
      add(Matrix::Up, target.up[k], target.upScale, channels.gpu, input, width, channels.ane, Rotation::Inputs);
      input += width;
    }
    uint32_t end = channels.intermediate;
    for (size_t i = 0; i < channels.downSegments.size(); ++i) {
      const uint32_t width = channels.downSegments[i];
      add(Matrix::Down, target.down[i], target.downScale, 0, end - width, width, channels.hidden,
          Rotation::Intermediate);
      end -= width;
    }
  }
}

void AneFfn::addPack(metal::CommandGraph &graph, const metal::MetalBuffer &normalized, uint32_t rows,
                     uint32_t step) const {
  const StepSurfaces &to = memory_.steps[step];
  graph.add("ane_ffn_rotate", {normalized, memory_.signs, memory_.codes, to.tokenScale.buffer},
            AneFfnRotateParams{shape_.hidden}, {rows, 1, 1}, {rotateThreads(shape_.hidden), 1, 1});
  const uint32_t tiles = (rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  uint32_t channel = 0;
  for (size_t k = 0; k < shape_.inputSegments.size(); ++k) {
    const uint32_t width = shape_.inputSegments[k];
    graph.add("ane_ffn_pack", {memory_.codes, to.inputs[k].buffer},
              AneFfnPackParams{shape_.hidden, channel, to.inputs[k].strideBytes}, {tiles, width / ANE_FFN_TILE, 1},
              {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
    channel += width;
  }
}

bool AneFfn::begin(Steps steps) {
  steps_ = steps;
  // A command committed but never finished failed on the GPU, and its evaluations with it.
  if (std::exchange(unfinished_, false)) {
    handoff_.cancel("a command it split did not finish");
    warnStopped();
  }
  jobs_.clear();
  layersAdded_ = layersStaged_ = 0;
  pending_ = {};
  return !handoff_.retired();
}

void AneFfn::add(metal::CommandGraph &graph, uint32_t layer, const PrefillFfnBuffers &ffn,
                 metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t rows, const PostNorm *postNorm) {
  if ((postNorm != nullptr) != (end_ == End::PostNorm))
    throw std::logic_error(postNorm ? "ANE FFN split of FFNs that end on their residual given a post norm"
                                    : "ANE FFN split of FFNs that end in a post norm given none");
  if (!postNorm) {
    encode(graph, layer, ffn, residual, output, rows, Parts::Both);
    return;
  }
  if (!residual.sameView(output)) throw std::invalid_argument("ANE FFN post norm of a residual into other rows");
  Join &join = encode(graph, layer, ffn, memory_.zeros, postNorm->rows, rows, Parts::Both);
  join.residual = std::move(residual);
  join.postNorm = postNorm->weights;
}

AneFfn::Join &AneFfn::encode(metal::CommandGraph &graph, uint32_t layer, const PrefillFfnBuffers &ffn,
                             metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t rows, Parts parts) {
  if (rows < kMinimumRows || rows > stepRows_)
    throw std::invalid_argument("ANE FFN split does not take a step of these rows");
  const bool next = layer == layersAdded_,
             again = steps_ == Steps::Two && layersAdded_ && layer + 1 == layersAdded_;
  const uint32_t step = again;
  if (pending_[step]) throw std::logic_error("ANE FFN split adds a step before it joined its layer before");
  if ((!next && !again) || layer >= planes_.size())
    throw std::logic_error("ANE FFN split adds layer " + std::to_string(layer) + " after " +
                           std::to_string(layersAdded_) + " layers (begin() starts each command at layer 0)");
  const uint64_t hiddenBytes = uint64_t{rows} * shape_.hidden * sizeof(uint16_t);
  requireBytes(ffn.normalized, hiddenBytes, "ANE FFN input");
  requireBytes(output, hiddenBytes, "ANE FFN output");
  const Share &current = share();
  const uint32_t set = layer & 1;
  const bool ane = parts == Parts::Both;
  // Every part holds functions of the same rows.
  const std::vector<Evaluation> &functions = current.parts.front().evaluations;
  const auto found =
      std::ranges::find_if(functions, [&](const Evaluation &evaluation) { return evaluation.rows >= rows; });
  if (ane && found == functions.end()) throw std::invalid_argument("ANE FFN has no function of the step's rows");
  const auto index = static_cast<uint32_t>(found - functions.begin());
  if (layersStaged_ <= layer) addWeights(graph, layer, set);
  addPack(graph, ffn.normalized, rows, step);
  std::vector<uint64_t> ready, done;
  for (uint32_t program = 0; ane && program < current.parts.size(); ++program) {
    ready.push_back(handoff_.next(lane(step, program)));
    graph.signal(handoff_.event(lane(step, program)), ready.back());
  }
  const GpuPart &part = current.layers[layer];
  linear_.addSwiGlu(graph, {&part.gate, &part.up, &part.down}, ffn, residual, output, rows);
  // The next layer's weights go into the set of the layer before, whose steps have all joined by the last step's add.
  const bool stages = (again || steps_ == Steps::One) && layer + 1 < planes_.size();
  if (stages) addWeights(graph, layer + 1, set ^ 1);
  layersStaged_ = layer + 1 + stages;
  for (uint32_t program = 0; ane && program < current.parts.size(); ++program) {
    done.push_back(handoff_.next(lane(step, program)));
    jobs_.push_back({program, index, set, step, ready[program], done.back()});
  }
  layersAdded_ = layer + 1;
  return pending_[step].emplace(Join{std::move(output), rows, std::move(done)});
}

void AneFfn::join(metal::CommandGraph &graph, uint32_t step) {
  const std::optional<Join> join = std::exchange(pending_.at(step), std::nullopt);
  if (!join) return;
  for (uint32_t program = 0; program < join->done.size(); ++program)
    graph.wait(handoff_.event(lane(step, program)), join->done[program]);
  const StepSurfaces &from = memory_.steps[step];
  const uint32_t tiles = (join->rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  for (size_t program = 0; program < share().parts.size(); ++program) {
    const ane::Surface &partial = from.partials[program];
    graph.add("ane_ffn_join", {join->output, partial.buffer, from.tokenScale.buffer, memory_.status},
              AneFfnJoinParams{shape_.hidden, partial.strideBytes / uint32_t{sizeof(_Float16)}, join->rows},
              {tiles, shape_.hidden / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
  }
  if (join->postNorm)
    Normalization::addRmsResidual(graph, join->output, *join->postNorm, join->residual, shape_.hidden, join->rows);
}

metal::CommandTicket AneFfn::commit(const metal::CommandGraph &graph, metal::CommandCompletion completion) {
  if (pending_[0] || pending_[1]) throw std::logic_error("ANE FFN split commits a step it did not join");
  for (uint32_t program = 0; program < programs_.size(); ++program)
    if (const auto queued = std::ranges::count(jobs_, program, &Job::program); queued > kMostInFlight)
      throw std::logic_error("ANE FFN command queues " + std::to_string(queued) +
                             " evaluations, more than the Neural Engine holds in flight");
  const std::vector<Job> jobs = std::exchange(jobs_, {});
  unfinished_ = !jobs.empty();
  committedLayers_ = jobs.empty() ? 0 : layersAdded_;
  committedEvaluations_ = static_cast<uint32_t>(jobs.size());
  committedRows_ = 0;
  // The rows of a step count once, whatever the programs.
  for (const Job &job : jobs)
    if (!job.program) committedRows_ += share().parts.front().evaluations[job.evaluation].rows;
  if (committedLayers_) committedRows_ /= committedLayers_;
  const auto cancel = [&](const std::string &reason) {
    if (!std::exchange(unfinished_, false)) return;
    handoff_.cancel(reason);
    warnStopped();
  };
  metal::CommandTicket ticket;
  try {
    ticket = backend_.submitCommandAsync(graph.command(), std::move(completion));
  } catch (const std::exception &error) {
    cancel(std::string("its Metal command was not submitted: ") + error.what());
    throw;
  } catch (...) {
    cancel("its Metal command was not submitted");
    throw;
  }
  // After the submission, so that the GPU's first work overlaps the Neural Engine's power-on after an idle.
  for (const Job &job : jobs) queue(job);
  return ticket;
}

bool AneFfn::finish(const metal::CommandTiming &timing) {
  const std::optional<ane::Handoff::Ran> ran = completed();
  if (!ran) {
    warnStopped();
    return false;
  }
  std::string losing;
  ane_ffn::Seconds command;
  if (committedLayers_) {
    const double milliseconds = std::chrono::duration<double, std::milli>(ran->total).count();
    ++served_.commands;
    served_.evaluations += committedEvaluations_;
    served_.milliseconds += milliseconds;
    // The evaluations of a step's programs run at once.
    const auto steps = static_cast<uint32_t>(committedEvaluations_ / share().parts.size());
    const bool pipelined = steps > committedLayers_;
    losing = breaker_.judge(committedRows_, committedLayers_, pipelined, milliseconds);
    command = {timing.bufferSeconds, std::chrono::duration<double>(ran->longest).count(),
               breaker_.alone(committedRows_, committedLayers_, true).value_or(0.0) / 1000.0 / steps};
    std::ranges::sort(command.buffers);
  }
  const double median = 1000.0 * ane_ffn::median(command);
  if (const std::optional<ane_ffn::Late> late = ane_ffn::late(command))
    logWarning("Neural Engine FFN split: a buffer of a command took ", std::fixed, std::setprecision(2),
               command.buffers.back(), " s against a median of ", std::setprecision(1), median, " ms; the ",
               *late == ane_ffn::Late::NeuralEngine ? "Neural Engine was late" : "GPU was late",
               " (the longest evaluation took ", 1000.0 * command.evaluation, " ms).");
  if (losing.empty() && ane_ffn::shared(command))
    logWarning("Neural Engine FFN split: a command's median buffer took ", std::fixed, std::setprecision(1), median,
               " ms against ", 1000.0 * command.alone,
               " ms on the GPU alone; the GPU was busy with another process's work.");
  const AwakeClock::time_point now = AwakeClock::now();
  const ane_ffn::Pause::Verdict verdict = pause_.finished(now, committedLayers_ != 0, !losing.empty());
  if (verdict == ane_ffn::Pause::Verdict::Paused)
    logWarning("Neural Engine FFN split paused (", losing, "); the GPU runs the prefill FFN alone for ",
               std::chrono::duration_cast<std::chrono::minutes>(pause_.until() - now).count(),
               " min, then the split tries again.");
  if (verdict == ane_ffn::Pause::Verdict::Stopped) {
    handoff_.retire(std::move(losing));
    warnStopped();
  }
  return true;
}

std::optional<ane::Handoff::Ran> AneFfn::completed() {
  unfinished_ = false;
  std::optional<ane::Handoff::Ran> ran = handoff_.finish();
  if (std::exchange(*static_cast<uint32_t *>(memory_.status.contents()), 0u) && ran) {
    handoff_.retire("the Neural Engine's output or its scales were not finite");
    ran.reset();
  }
  return ran;
}

bool AneFfn::release() {
  if (unfinished_ || !jobs_.empty())
    throw std::logic_error("ANE FFN split released while a command it encoded is unfinished");
  if (released_ || (handoff_.retired() && !handoff_.idle())) return false;
  try {
    for (const std::unique_ptr<ane::Program> &program : programs_) program->unload({kReloadLimit, {}});
  } catch (const std::exception &error) {
    handoff_.retire(std::string("its program did not unload: ") + error.what());
    warnStopped();
    return false;
  }
  released_ = true;
  logLine("Neural Engine FFN program unloaded while idle");
  return true;
}

void AneFfn::restore() noexcept {
  if (!released_ || handoff_.retired()) return;
  released_ = false;
  const auto start = AwakeClock::now();
  std::string failure = "an unknown exception";
  try {
    for (const std::unique_ptr<ane::Program> &program : programs_) program->load({kReloadLimit, {}});
    logLine("Neural Engine FFN program reloaded in ", std::fixed, std::setprecision(2),
            millisecondsSince(start) / 1000.0, " s");
    return;
  } catch (const std::exception &error) {
    failure = error.what();
  } catch (...) {
  }
  handoff_.retire("its program did not load again: " + failure);
  warnStopped();
}

void AneFfn::warnStopped() {
  if (std::exchange(warned_, true)) return;
  logWarning("Neural Engine FFN split stopped (", handoff_.reason(),
             "); the GPU runs the prefill FFN alone until the engine restarts.");
}

void AneFfn::queue(const Job &job) {
  const ane::Program::Binding &binding =
      share().parts.at(job.program).evaluations.at(job.evaluation).bindings.at(job.set).at(job.step);
  handoff_.queue(
      job.ready, job.done,
      [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
        programs_[job.program]->enqueue(binding, event, wait, signal, std::move(report));
      },
      lane(job.step, job.program));
}

void AneFfn::fillNormalized(const metal::MetalBuffer &normalized) {
  auto *bits = static_cast<uint16_t *>(normalized.contents());
  if (!bits) throw std::invalid_argument("ANE FFN check writes rows the CPU cannot");
  std::mt19937 random(20261001);
  std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
  for (uint64_t i = 0; i < normalized.sizeBytes() / sizeof(uint16_t); ++i)
    bits[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(uniform(random)) >> 16);
}

AneFfn::Verified AneFfn::verify(std::span<const SwiGluProjections> layers, const PrefillFfnBuffers &ffn,
                                const std::array<metal::MetalBuffer, 2> &hidden) {
  if (layers.size() != planes_.size() || layers.front().gate->outputSize != shape_.intermediate)
    throw std::invalid_argument("ANE FFN split verified on other layers than its own");
  if (handoff_.retired()) throw std::runtime_error("ANE FFN split stopped (" + handoff_.reason() + ")");
  fillNormalized(ffn.normalized);
  Verified verified;
  // Layer l adds its FFN of the normalized rows to hidden[l & 1] into hidden[(l & 1) ^ 1].
  enum class Way : uint8_t { Gpu, GpuPart, Split };
  const auto forward = [&](Way way, uint32_t count, uint32_t rows, Steps steps) {
    std::memset(hidden[0].contents(), 0, hidden[0].sizeBytes());
    if (way != Way::Gpu) {
      for (const ane::Surface &partial : memory_.steps.front().partials)
        std::fill_n(static_cast<uint16_t *>(partial.buffer.contents()), partial.buffer.sizeBytes() / sizeof(uint16_t),
                    way == Way::Split ? kHalfNaN : 0);
      static_cast<void>(begin(steps));
    }
    metal::CommandGraph graph;
    for (uint32_t layer = 0; layer < count; ++layer) {
      const metal::MetalBuffer &residual = hidden[layer & 1], &output = hidden[(layer & 1) ^ 1];
      if (way == Way::Gpu)
        linear_.addSwiGlu(graph, layers[layer], ffn, residual, output, rows);
      else {
        encode(graph, layer, ffn, residual, output, rows, way == Way::Split ? Parts::Both : Parts::Gpu);
        join(graph);
      }
    }
    if (way == Way::Split) {
      static_cast<void>(commit(graph, {}).wait());
      const std::optional<ane::Handoff::Ran> ran = completed();
      if (!ran) throw ane::Refused("ANE FFN split of " + std::to_string(rows) + " rows failed (" + reason() + ")");
      verified.milliseconds += std::chrono::duration<double, std::milli>(ran->total).count();
    } else {
      static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
    }
    return bf16Values(hidden[count & 1], uint64_t{rows} * shape_.hidden);
  };
  // For every function, the split's difference from the GPU alone against what the ANE adds over the GPU's part.
  const uint32_t count = std::min<uint32_t>(2, shape_.layers);
  const std::vector<float> gpu = forward(Way::Gpu, count, stepRows_, Steps::One);
  for (const Steps steps : {Steps::One, Steps::Two}) {
    if (!shares_[static_cast<size_t>(steps)]) continue;
    const std::vector<float> part = forward(Way::GpuPart, count, stepRows_, steps);
    for (const Evaluation &evaluation : shares_[static_cast<size_t>(steps)]->parts.front().evaluations) {
      const uint32_t rows = evaluation.rows;
      const std::vector<float> split = forward(Way::Split, count, rows, steps);
      const auto fail = [&](const std::string &why) {
        handoff_.retire("its output of " + std::to_string(rows) + " rows " + why);
        throw ane::Refused("ANE FFN split's output of " + std::to_string(rows) + " rows " + why);
      };
      double difference = 0.0, contribution = 0.0;
      for (size_t i = 0; i < split.size(); ++i) {
        if (!std::isfinite(split[i])) fail("is not finite");
        difference += (double(split[i]) - gpu[i]) * (double(split[i]) - gpu[i]);
        contribution += (double(gpu[i]) - part[i]) * (double(gpu[i]) - part[i]);
      }
      const double error = std::sqrt(difference / contribution);
      if (!(error <= kMaximumAneError))
        fail("differs from the GPU alone's by " + std::to_string(100.0 * error) + "% of the Neural Engine's part");
      verified.error = std::max(verified.error, error);
    }
  }
  return verified;
}

} // namespace splash::ops

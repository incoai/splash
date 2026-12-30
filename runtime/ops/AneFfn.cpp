#include "ops/AneFfn.hpp"

#include "Bfloat16.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "metal/abi/AneFfn.h"
#include "metal/abi/QuantFormat.h"
#include "ops/AneLayers.hpp"
#include "ops/BufferExtent.hpp"
#include "ops/LoanPlaces.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iomanip>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace splash::ops {
namespace {

using Element = ane::Surface::Element;

// Segments cap gate/up inputs at 3,328 and down inputs at 3,584 channels; each segment must contain whole rotation
// blocks and packing tiles. On an M4 Pro, 512 rows took 5.6% less with two 3,328-channel gate/up groups than with one
// matmul per segment.
constexpr uint32_t kInputSegment = 3328, kDownSegment = 3584;
static_assert(kInputSegment % ANE_FFN_INPUT_BLOCK == 0 && kDownSegment % ANE_FFN_INTERMEDIATE_BLOCK == 0 &&
                  kInputSegment % ANE_FFN_TILE == 0,
              "segments hold whole rotation blocks and packing tiles");
// The most ANE channels one matmul computes where gate and up run in blocks (gateUpInBlocks).
constexpr uint32_t kOutputBlock = 1024;
// On an M4 Pro, gate/up reached 11.1 T multiply-adds/s at 15,360 channels and 9.5 T from 16,384 onward (512 rows, 6,656
// inputs).
constexpr uint32_t kWholeChannels = 15360;
// Blocks pay from Apple11's Neural Engine on; before it they run slower or compile far longer.
constexpr bool gateUpInBlocks(uint32_t appleGpuFamily) noexcept { return appleGpuFamily >= 11; }

// The most hidden channels: ane_ffn_rotate's fewest simdgroups at their most blocks each.
constexpr uint32_t kMostHidden = ANE_FFN_INPUT_BLOCK * (ANE_FFN_ROTATE_THREADS / 32) * ANE_FFN_ROTATE_BLOCKS;
static_assert(ANE_FFN_INPUT_BLOCK % ANE_FFN_TILE == 0 && ANE_FFN_INPUT_BLOCK % ANE_FFN_WEIGHT_ROWS == 0,
              "a hidden size the rotation takes packs its last segment in whole tiles and stages down's rows whole");
// The channels a split moves in: whole rotation blocks for the ANE, whole weight-plane tiles for the GPU.
constexpr uint32_t kChannelUnit = std::max(QUANT_TILE_ROWS, ANE_FFN_INTERMEDIATE_BLOCK);
static_assert(ANE_FFN_INPUT_BLOCK % ANE_FFN_WEIGHT_RUN == 0 && ANE_FFN_WEIGHT_RUN % 32 == 0 &&
                  ANE_FFN_INTERMEDIATE_BLOCK / ANE_FFN_WEIGHT_RUN <= 32 &&
                  ANE_FFN_WEIGHT_THREADS(ANE_FFN_INTERMEDIATE_BLOCK) <= 1024,
              "a weight row's threads read whole groups and lie in one simdgroup, and a threadgroup holds them");
static_assert(kChannelUnit % ANE_FFN_WEIGHT_ROWS == 0,
              "the weight kernels' threadgroups take whole rows of gate's and up's ANE channels");
static_assert(kMostHidden + 1 <= AneFfn::kMostAneChannels &&
                  std::max(kInputSegment, kDownSegment) <= AneFfn::kMostAneChannels && AneFfn::kMaximumRows <= AneFfn::kMostAneChannels,
              "a function's other dimensions stay within the most channels every Mac compiles");
// How long an ANE evaluation may run once released. Metal fails a command buffer whose event wait stays unmet for
// supervision::kGpuWaitLimit and, once two failed so, ignores the queue's later commands.
constexpr auto kHandoffBound = std::chrono::seconds(2);
static_assert(kHandoffBound < supervision::kGpuWaitLimit);
// For compiling and loading the program, so long that only a service that stopped answering runs out of it.
constexpr auto kProgramLimit = std::chrono::seconds(210);
// For unloading the program on the idle release or loading it again, while the engine's loop waits.
constexpr auto kReloadLimit = std::chrono::seconds(10);

// Returns GPU channels after assigning aneUnits and cpuUnits of kChannelUnit each. Throws if the ANE gets no units or
// the assignments exceed intermediate.
uint32_t gpuChannels(uint32_t intermediate, uint32_t aneUnits, uint32_t cpuUnits) {
  const uint32_t units = intermediate / kChannelUnit;
  if (!aneUnits || aneUnits > units || cpuUnits > units - aneUnits)
    throw std::invalid_argument("ANE FFN split gives the ANE no channels, or it and the CPU more than there are");
  return intermediate - (aneUnits + cpuUnits) * kChannelUnit;
}

// Channels computed by each gate/up matmul: all channels when running whole, otherwise kOutputBlock per matmul.
constexpr uint32_t outputBlock(uint32_t appleGpuFamily, uint32_t channels, std::optional<bool> blocks) noexcept {
  return blocks.value_or(gateUpInBlocks(appleGpuFamily)) ? kOutputBlock : channels;
}
// Number of batched whole matmuls per gate/up projection. Explicit blocks use one; otherwise channels above
// kWholeChannels are grouped by kChannelUnit.
constexpr uint32_t outputGroups(uint32_t channels, std::optional<bool> blocks) noexcept {
  return blocks || channels <= kWholeChannels ? 1 : channels / kChannelUnit;
}

// Splits hidden inputs into the fewest near equal segments, each at most kInputSegment; all but the last align to
// rotation blocks and packing tiles.
std::vector<uint32_t> evenSegments(uint32_t channels) {
  constexpr uint32_t kWhole = std::max(ANE_FFN_INPUT_BLOCK, ANE_FFN_TILE);
  const uint32_t parts = (channels + kInputSegment - 1) / kInputSegment;
  const uint32_t width = std::min(kInputSegment, ((channels + parts - 1) / parts + kWhole - 1) / kWhole * kWhole);
  std::vector<uint32_t> result;
  for (uint32_t begin = 0; begin < channels; begin += width) result.push_back(std::min(width, channels - begin));
  return result;
}

std::vector<uint32_t> segments(uint32_t channels, uint32_t segment) {
  std::vector<uint32_t> result;
  for (uint32_t begin = 0; begin < channels; begin += segment) result.push_back(std::min(segment, channels - begin));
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

uint32_t AneFfn::limitedUnits(uint32_t units) noexcept { return std::min(units - 1, kMostAneChannels / kChannelUnit); }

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
uint32_t blockOf(Rotation rotation) {
  return rotation == Rotation::Inputs ? ANE_FFN_INPUT_BLOCK : ANE_FFN_INTERMEDIATE_BLOCK;
}
std::string kernel(const char *name, Rotation rotation) {
  return std::string(name) + (rotation == Rotation::Inputs ? "_inputs" : "_intermediate");
}

std::array<float, ANE_FFN_INTERMEDIATE_BLOCK> rotationSigns() {
  std::array<float, ANE_FFN_INTERMEDIATE_BLOCK> signs{};
  std::ranges::copy(aneRotationSigns(ANE_FFN_INTERMEDIATE_BLOCK), signs.begin());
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
      values[uint64_t{channel} * block + input] = _Float16(signs[input] * hadamard * norm);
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

// Whether functions use kShortStep rows per evaluation.
bool takesShort(const AneFfn::Shares &shares) noexcept { return shares.steps > 2; }
uint32_t leastFunctionRows(const AneFfn::Shares &shares) noexcept {
  return takesShort(shares) ? AneFfn::kShortStep : AneFfn::kMinimumRows;
}
std::vector<uint32_t> functionRows(const AneFfn::Shares &shares, uint32_t most) {
  std::vector<uint32_t> rows;
  const uint32_t step = takesShort(shares) ? AneFfn::kShortStep : AneFfn::kProgramStep;
  for (uint32_t row = leastFunctionRows(shares); row <= most; row += step) rows.push_back(row);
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

AneFfn::Shape AneFfn::shapeOf(std::span<const SwiGluProjections> layers, uint32_t aneUnits, uint32_t cpuUnits) {
  if (const char *reason = unsupported(layers)) throw std::invalid_argument(reason);
  Shape shape;
  shape.hidden = layers.front().gate->inputSize;
  shape.intermediate = layers.front().gate->outputSize;
  shape.layers = static_cast<uint32_t>(layers.size());
  shape.gpu = gpuChannels(shape.intermediate, aneUnits, cpuUnits);
  shape.cpu = cpuUnits * kChannelUnit;
  shape.ane = shape.intermediate - shape.gpu - shape.cpu;
  shape.inputSegments = evenSegments(shape.hidden);
  shape.downSegments = segments(shape.ane, kDownSegment);
  return shape;
}

uint64_t AneFfn::rowScaleBytes(const Shape &shape) {
  const uint64_t ane = 2 * shape.ane + shape.hidden, cpu = shape.cpu ? 2 * shape.cpu + shape.hidden : 0;
  return shape.layers * (ane + cpu) * sizeof(_Float16);
}

uint64_t AneFfn::gateScaleBytes(const Shape &shape, uint32_t outputs) {
  return uint64_t{shape.layers} * outputs * sizeof(_Float16);
}

uint32_t AneFfn::partSteps(const Shape &shape, Shares shares) noexcept {
  if (shares.steps <= 2) return 0;
  if (shape.intermediate > shares.twoSteps * kChannelUnit + shape.cpu) return shares.steps;
  uint32_t rows = 0; // of the longest command that leaves the GPU a part
  for (const Stage &stage : shares.stages) rows = std::max(rows, stage.rows);
  return rows ? std::clamp((rows + kStepRows - 1) / kStepRows, 2U, shares.steps) : 0;
}

AneFfn::Shares AneFfn::withStages(Shares shares, uint32_t units, End end) noexcept {
  if (end != End::PostNorm || shares.steps <= 2 || shares.twoSteps + shares.cpu != units) return shares;
  // On an M4 Pro with Muse Glimmer 1.5 30B, 39 units and 3 CPU units gave the best measured latency at 28 or 31 units
  // for these stage splits. At 830 tokens, 36 units were slower than both.
  const std::array<Stage, kMostStages> stages{
      {{kShortRows, (units * 28 + 19) / 39, 3}, {3 * kStepRows, (units * 31 + 19) / 39}}};
  if (stages[0].units && stages[1].units < shares.twoSteps) shares.stages = stages;
  return shares;
}

uint32_t AneFfn::mostStepRows(Shares shares) noexcept {
  return !shares.twoSteps ? kMaximumRows : kMaximumRows / 2;
}

template <class MakeBuffer, class MakeSurface>
AneFfn::Memory AneFfn::allocate(const Shape &shape, Shares shares, End end, MakeBuffer &&buffer, MakeSurface &&surface) {
  const bool twoSteps = shares.twoSteps != 0;
  const uint32_t steps = twoSteps ? shares.steps : 1, stepRows = mostStepRows(shares);
  if (steps > kMostSteps || (twoSteps && steps < 2)) throw std::invalid_argument("ANE FFN split of steps it does not take");
  Memory memory;
  memory.rows = stepRows;
  memory.signs = buffer(ANE_FFN_INTERMEDIATE_BLOCK * sizeof(float), "ane ffn signs");
  memory.codes = buffer(uint64_t{stepRows} * shape.hidden, "ane ffn input codes");
  if (end == End::PostNorm)
    memory.zeros = buffer(uint64_t{stepRows} * shape.hidden * sizeof(uint16_t), "ane ffn zeros");
  if (end == End::PostNorm && twoSteps)
    for (uint32_t step = 0, count = partSteps(shape, shares); step < count; ++step)
      memory.parts.push_back(buffer(uint64_t{stepRows} * shape.hidden * sizeof(uint16_t), "ane ffn GPU part"));
  for (uint32_t step = 0; step < steps; ++step) {
    StepRows &rows = memory.steps.emplace_back();
    for (const uint32_t width : shape.inputSegments) rows.inputs.push_back(surface(width, stepRows, Element::Int8));
    rows.tokenScale = surface(1, stepRows, Element::Float16);
    rows.partial = surface(shape.hidden + 1, stepRows, Element::Float16);
  }
  for (Weights &set : memory.sets) {
    for (const uint32_t width : shape.inputSegments) set.gateUp.push_back(surface(2 * shape.ane, width, Element::Int8));
    for (const uint32_t width : shape.downSegments) set.down.push_back(surface(shape.hidden, width, Element::Int8));
    set.gateScale = surface(shape.ane, 1, Element::Float16);
    set.upScale = surface(shape.ane, 1, Element::Float16);
    set.downScale = surface(shape.hidden, 1, Element::Float16);
  }
  if (!shape.cpu) return memory;
  memory.cpuRows = mostStepRows(shares);
  for (uint32_t step = 0; step < steps; ++step)
    memory.cpuSteps.push_back(
        {buffer(uint64_t{memory.cpuRows} * shape.hidden, "cpu ffn rows"),
         buffer(uint64_t{memory.cpuRows} * (shape.hidden + 1) * sizeof(_Float16), "cpu ffn partial output")});
  const uint64_t weights = uint64_t{shape.cpu} * shape.hidden;
  for (CpuWeights &set : memory.cpuSets)
    set = {buffer(weights, "cpu ffn gate"), buffer(weights, "cpu ffn up"), buffer(weights, "cpu ffn down"),
           buffer(shape.cpu * sizeof(_Float16), "cpu ffn gate scales"),
           buffer(shape.cpu * sizeof(_Float16), "cpu ffn up scales"),
           buffer(shape.hidden * sizeof(_Float16), "cpu ffn down scales")};
  if (shares.gate)
    memory.gate = {buffer(uint64_t{shares.gate} * shape.hidden, "cpu attention gate"),
                   buffer(shares.gate * sizeof(_Float16), "cpu attention gate scales"),
                   buffer(uint64_t{memory.cpuRows} * shape.hidden, "cpu attention gate rows"),
                   buffer(uint64_t{memory.cpuRows} * sizeof(_Float16), "cpu attention gate row scales"),
                   buffer(uint64_t{memory.cpuRows} * shares.gate * sizeof(int32_t), "cpu attention gate output")};
  return memory;
}

uint64_t AneFfn::plannedBytes(std::span<const SwiGluProjections> layers, Shares shares, End end) {
  uint64_t bytes = keptBytes(layers, shares);
  static_cast<void>(allocate(
      shapeOf(layers, shares.most(), shares.cpu), shares, end,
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

bool AneFfn::holds(std::span<const uint64_t> loan, std::span<const SwiGluProjections> layers, Shares shares, End end) {
  LoanPlaces places({loan.begin(), loan.end()});
  bool held = true;
  static_cast<void>(allocate(
      shapeOf(layers, shares.most(), shares.cpu), shares, end,
      [&](uint64_t size, const char *) {
        held = places.take(alignUp(size)) && held;
        return metal::MetalBuffer{};
      },
      [&](uint32_t rows, uint32_t width, Element element) {
        held = places.take(ane::Surface::bytes(rows, width, element)) && held;
        return ane::Surface{};
      }));
  return held;
}

uint64_t AneFfn::keptBytes(std::span<const SwiGluProjections> layers, Shares shares) {
  uint64_t bytes = alignUp(sizeof(uint32_t));
  std::vector<uint32_t> held{shares.oneStep, shares.twoSteps};
  for (const Stage &stage : shares.stages) held.push_back(stage.units);
  for (const uint32_t units : held)
    if (units) bytes += alignUp(rowScaleBytes(shapeOf(layers, units, shares.cpu)));
  if (shares.gate) bytes += alignUp(gateScaleBytes(shapeOf(layers, shares.most(), shares.cpu), shares.gate));
  if (shares.cpu)
    bytes += cpu::MatrixFfn::plannedBytes({layers.front().gate->inputSize, shares.cpu * kChannelUnit}, mostStepRows(shares));
  return bytes;
}

// x<k>, tx: segment k's rotated int8 input rows and their token scales; wg<k>, sg and wu<k>, su: gate's and up's int8
// rows and row scales; wd<i>, sd: down's over segment i of its ANE inputs.
std::vector<AneFfn::Input> AneFfn::programInputs(const Shape &shape, const Memory &memory) {
  std::vector<Input> inputs;
  // Adds an input named name; of selects its surface for each step and weight set.
  const auto add = [&](std::string name, uint32_t rows, uint32_t width, auto &&of) {
    Input &input = inputs.emplace_back(Input{std::move(name), {}, rows, width});
    for (const StepRows &step : memory.steps)
      for (const Weights &set : memory.sets) input.surfaces.push_back(&of(step, set)); // bindingOf()'s order
  };
  using Step = const StepRows &;
  using Set = const Weights &;
  using Of = const ane::Surface &;
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k)
    add("x" + std::to_string(k), shape.inputSegments[k], 0, [k](Step step, Set) -> Of { return step.inputs[k]; });
  add("tx", 1, 0, [](Step step, Set) -> Of { return step.tokenScale; });
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k)
    add("wgu" + std::to_string(k), 2 * shape.ane, shape.inputSegments[k], [k](Step, Set set) -> Of { return set.gateUp[k]; });
  add("sg", shape.ane, 1, [](Step, Set set) -> Of { return set.gateScale; });
  add("su", shape.ane, 1, [](Step, Set set) -> Of { return set.upScale; });
  for (uint32_t i = 0; i < shape.downSegments.size(); ++i)
    add("wd" + std::to_string(i), shape.hidden, shape.downSegments[i], [i](Step, Set set) -> Of { return set.down[i]; });
  add("sd", shape.hidden, 1, [](Step, Set set) -> Of { return set.downScale; });
  return inputs;
}

// int8 values are dequantized by 1 / ANE_FFN_INT8_UNIT against fp16 overflow, which the scales carry back. The
// output's last row holds each token's intermediate scale, which the join multiplies in fp32 (ane_ffn_join).
std::string AneFfn::function(const Shape &shape, std::span<const Input> inputs, const ane::Surface &output,
                             uint32_t rows, uint32_t rowBlock, uint32_t outputBlock, uint32_t outputGroups) {
  const auto segmentCount = static_cast<uint32_t>(shape.inputSegments.size());
  const uint32_t channels = shape.ane;
  const bool blocks = outputBlock < channels;
  const std::string unit = fp16(1.0 / ANE_FFN_INT8_UNIT);
  // Builds each matmul for at most rowBlock rows unless blocks requires all rows. rows must divide evenly by the
  // selected step.
  uint32_t step = blocks ? rows : std::min(rows, rowBlock);
  if (rows % step) throw std::logic_error("ANE FFN function of rows in no whole blocks");
  std::string p;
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
  const auto batch = [](uint64_t groups, uint64_t height, uint64_t columns) {
    return "[1, " + std::to_string(groups) + ", " + std::to_string(height / groups) + ", " + std::to_string(columns) + "]";
  };
  // Dequantizes weights to fp16; when groups exceed one, reshapes rows into groups for batched matmul.
  const auto dequantized = [&](const std::string &weights, uint64_t height, uint64_t width, uint64_t groups = 1) {
    f16(weights + "_d", height, width, "dequantize(input = " + weights + "_t, scale = " + unit + ")");
    if (groups > 1)
      line("tensor<fp16, " + batch(groups, height, width) + "> " + weights + "_g = reshape(x = " + weights +
           "_d, shape = tensor<int32, [4]>(" + batch(groups, height, width) + "))");
  };
  // Multiplies groups of weight rows by the same input values as one batch.
  const auto matmul = [&](const std::string &name, const std::string &weights, const std::string &values,
                          uint64_t height, uint64_t groups = 1) {
    if (groups == 1) {
      line(tensor("fp16", height, step) + " " + name + " = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " +
           weights + "_d, y = " + values + ")");
      return;
    }
    line("tensor<fp16, " + batch(groups, height, step) + "> " + name + "_g = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " +
         weights + "_g, y = " + values + ")");
    f16(name, height, step, "reshape(x = " + name + "_g, shape = tensor<int32, [4]>(" + dimensions(height, step) + "))");
  };
  const auto sum = [&](const std::string &prefix, size_t terms, uint64_t height) {
    std::string total = prefix + "0";
    for (size_t term = 1; term < terms; ++term) {
      const std::string next = prefix + "_sum" + std::to_string(term);
      f16(next, height, step, "add(x = " + total + ", y = " + prefix + std::to_string(term) + ")");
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
    uint64_t first = 0;
  };
  const auto project = [&](const std::string &name, std::span<const Matmul> matmuls, const std::string &scales,
                           uint64_t begin, uint64_t count, uint64_t height) {
    const bool whole = count == height;
    std::string total;
    for (size_t term = 0; term < matmuls.size(); ++term) {
      const auto &[weights, values, width, firstRow] = matmuls[term];
      const std::string product = name + "_m" + std::to_string(term);
      if (!whole) slice("int8", product + "_w", weights + "_t", firstRow + begin, count, width);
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
      gate.push_back({"wgu" + index, x + "_d", shape.inputSegments[k]});
      up.push_back({"wgu" + index, x + "_d", shape.inputSegments[k], channels});
    }
    std::string intermediate;
    for (uint64_t begin = 0; begin < channels; begin += outputBlock) {
      const uint64_t count = std::min<uint64_t>(outputBlock, channels - begin);
      const std::string b = "b" + std::to_string(begin / outputBlock) + "_", h = b + "h";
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
      f16("h", channels, rows, "concat(axis = int32(2), interleave = bool(false), values = (" + intermediate + "))");
  } else {
    for (uint32_t k = 0; k < segmentCount; ++k) {
      const std::string x = "x" + std::to_string(k);
      f16(x + "_d", shape.inputSegments[k], rows, "dequantize(input = " + x + "_t, scale = " + unit + ")");
    }
      for (uint32_t k = 0; k < segmentCount; ++k)
      dequantized("wgu" + std::to_string(k), 2 * uint64_t{channels}, shape.inputSegments[k], 2 * uint64_t{outputGroups});
    for (size_t i = 0; i < shape.downSegments.size(); ++i)
      dequantized("wd" + std::to_string(i), shape.hidden, shape.downSegments[i]);
    }
  const std::string c = std::to_string(channels), block = std::to_string(ANE_FFN_INTERMEDIATE_BLOCK);
  line("tensor<fp16, [" + c + ", " + block +
       ", 1, 1]> rotation = const()[name = string(\"rotation\"), val = tensor<fp16, [" + c + ", " + block +
       ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" +
       std::to_string(ane::kConstantOffset) + ")))]");
  // Takes step tokens starting at row first from source, which has height rows.
  const auto tokens = [&](const std::string &name, const std::string &source, uint64_t height, uint32_t first) {
    f16(name, height, step, "slice_by_size(x = " + source + ", begin = tensor<int32, [4]>([0, 0, 0, " +
                                std::to_string(first) + "]), size = tensor<int32, [4]>(" + dimensions(height, step) + "))");
  };
  std::string outputs, outputScales;
  for (uint32_t first = 0; first < rows; first += step) {
    const bool whole = step == rows;
    p = whole ? "" : "r" + std::to_string(first / step) + "_";
    const std::string r = std::to_string(step);
    if (!blocks) {
      if (!whole) {
        for (uint32_t k = 0; k < segmentCount; ++k)
          tokens(p + "x" + std::to_string(k) + "_d", "x" + std::to_string(k) + "_d", shape.inputSegments[k], first);
        tokens(p + "tx", "tx_t", 1, first);
      }
      // Batches gate and up rows in one matmul per segment, using the same inputs.
      for (uint32_t k = 0; k < segmentCount; ++k)
        matmul(p + "gum" + std::to_string(k), "wgu" + std::to_string(k), p + "x" + std::to_string(k) + "_d",
               2 * uint64_t{channels}, 2 * uint64_t{outputGroups});
      const std::string both = sum(p + "gum", segmentCount, 2 * uint64_t{channels});
      for (const std::string projection : {"g", "u"}) {
        slice("fp16", p + projection + "sum", both, projection == "g" ? 0 : channels, channels, step);
        f16(p + projection + "s", channels, step, "mul(x = " + p + projection + "sum, y = s" + projection + "_t)");
      }
      f16(p + "gt", channels, step, "mul(x = " + p + "gs, y = " + (whole ? "tx_t" : p + "tx") + ")");
      f16(p + "gh", channels, step, "mul(x = " + p + "gt, y = " + fp16(0.5) + ")");
      f16(p + "th", channels, step, "tanh(x = " + p + "gh)");
      f16(p + "tp", channels, step, "add(x = " + p + "th, y = " + fp16(1.0) + ")");
      f16(p + "silu", channels, step, "mul(x = " + p + "gh, y = " + p + "tp)");
      f16(p + "h", channels, step, "mul(x = " + p + "silu, y = " + p + "us)");
    }
    line("tensor<fp16, [1, " + c + ", 1, " + r + "]> " + p + "h4 = reshape(x = " + p +
         "h, shape = tensor<int32, [4]>([1, " + c + ", 1, " + r + "]))");
    line("tensor<fp16, [1, " + c + ", 1, " + r + "]> " + p +
         "hr4 = conv(dilations = tensor<int32, [2]>([1, 1]), groups = int32(" +
       std::to_string(channels / ANE_FFN_INTERMEDIATE_BLOCK) +
       "), pad = tensor<int32, [4]>([0, 0, 0, 0]), pad_type = string(\"valid\"), strides = tensor<int32, [2]>([1, "
         "1]), weight = rotation, x = " + p + "h4)");
    f16(p + "hr", channels, step,
        "reshape(x = " + p + "hr4, shape = tensor<int32, [4]>(" + dimensions(channels, step) + "))");
    f16(p + "habs", channels, step, "abs(x = " + p + "hr)");
    f16(p + "peak", 1, step, "reduce_max(x = " + p + "habs, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))");
    f16(p + "floor", 1, step, "maximum(x = " + p + "peak, y = " + fp16(kIntermediateFloor) + ")");
    f16(p + "inverse", 1, step, "real_div(x = " + fp16(ANE_FFN_INT8_PEAK) + ", y = " + p + "floor)");
    f16(p + "hs", channels, step, "mul(x = " + p + "hr, y = " + p + "inverse)");
    line(tensor("int8", channels, step) + " " + p + "hq = quantize(input = " + p +
         "hs, scale = fp16(1), output_dtype = string(\"int8\"))");
    f16(p + "hd", channels, step, "dequantize(input = " + p + "hq, scale = " + unit + ")");
    f16(p + "hscale", 1, step,
        "mul(x = " + p + "floor, y = " + fp16(double(ANE_FFN_INT8_UNIT) / ANE_FFN_INT8_PEAK) + ")");
    std::vector<Matmul> down;
    uint32_t begin = 0;
    for (size_t i = 0; i < shape.downSegments.size(); ++i) {
      const uint32_t width = shape.downSegments[i];
      const std::string index = std::to_string(i), part = p + "hd" + index;
      slice("fp16", part, p + "hd", begin, width, step);
      if (blocks)
        down.push_back({"wd" + index, part, width});
      else
        matmul(p + "dm" + index, "wd" + index, part, shape.hidden);
      begin += width;
    }
    if (blocks)
      project("ds", down, "sd", 0, shape.hidden, shape.hidden);
    else
      f16(p + "ds", shape.hidden, step,
          "mul(x = " + sum(p + "dm", shape.downSegments.size(), shape.hidden) + ", y = sd_t)");
    outputs += (outputs.empty() ? "" : ", ") + p + "ds";
    outputScales += (outputScales.empty() ? "" : ", ") + p + "hscale";
  }
  if (step < rows) {
    f16("ds", shape.hidden, rows, "concat(axis = int32(3), interleave = bool(false), values = (" + outputs + "))");
    f16("hscale", 1, rows, "concat(axis = int32(3), interleave = bool(false), values = (" + outputScales + "))");
  }
  f16("yt", shape.hidden + 1, rows, "concat(axis = int32(2), interleave = bool(false), values = (ds, hscale))");
  line(output.bufferType(shape.hidden + 1, rows) +
       " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
       "strides = tensor<int64, [4]>(" + output.strides(shape.hidden + 1) + "))");
  return "    func " + functionName(shape.ane, rows) + "<ios18>(" + parameters + ") {\n" + body + "    } -> (y);\n";
}

AneFfn::AneFfn(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
               Shares shares, Rows rows, std::function<bool()> interrupted, std::optional<bool> blocks, End end,
               std::vector<metal::MetalBuffer> loan, std::span<const AttentionGate> gates)
    : AneFfn(backend, linear, layers, shares, std::move(interrupted), programRows(shares), blocks, end,
             std::move(loan), gates) {
  setRows(rows);
}

std::array<std::vector<uint32_t>, 2> AneFfn::programRows(Shares shares) {
  const auto upTo = [&](uint32_t most) { return functionRows(shares, most); };
  if (!shares.twoSteps) return {shares.oneStep ? upTo(kMaximumRows) : std::vector<uint32_t>{}, {}};
  return {shares.oneStep ? upTo(2 * leastFunctionRows(shares)) : std::vector<uint32_t>{}, upTo(kMaximumRows / 2)};
}

void AneFfn::setRows(Rows rows) {
  const bool takesFewer = takesShort(memoryShares_);
  const uint32_t least = takesFewer ? kLeastCommandRows : kMinimumRows;
  // Whether this share has an evaluation for every row count from least through its largest evaluation.
  const auto holds = [&](Steps steps, uint32_t count) {
    const std::optional<Share> &share = shares_[static_cast<size_t>(steps)];
    return share && !share->evaluations.empty() && count >= least && count <= share->evaluations.back().rows;
  };
  const uint32_t lastOneStep = rows.twoSteps && rows.twoSteps <= kMaximumRows ? rows.twoSteps - 1 : kMaximumRows;
  if ((rows.oneStep && (rows.oneStep > lastOneStep || !holds(Steps::One, rows.oneStep) ||
                        !holds(Steps::One, lastOneStep))) ||
      (rows.twoSteps && (rows.twoSteps < (takesFewer ? kLeastStagedRows : kTwoStepRows) || rows.twoSteps > kMaximumRows ||
                         !holds(Steps::Two, rows.twoSteps / 2) || !holds(Steps::Two, kMaximumRows / 2))) ||
      (!rows.oneStep && !rows.twoSteps))
    throw std::invalid_argument("ANE FFN split has no function of its rows");
  rows_ = rows;
}

AneFfn::AneFfn(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
               Shares shares, std::function<bool()> interrupted,
               const std::array<std::vector<uint32_t>, 2> &functionRows, std::optional<bool> blocks, End end,
               std::vector<metal::MetalBuffer> loan, std::span<const AttentionGate> gates)
    : backend_(backend), linear_(linear), end_(end), loan_(std::move(loan)), shape_(shapeOf(layers, shares.most(), shares.cpu)),
      rows_{shares.oneStep ? leastFunctionRows(shares) : 0, shares.twoSteps ? 2 * leastFunctionRows(shares) : 0},
      steps_(shares.oneStep ? Steps::One : Steps::Two), share_(static_cast<size_t>(steps_)),
      handoff_(backend, kHandoffBound) {
  for (size_t stage = 0; stage < kMostStages; ++stage) {
    const auto &[rows, units, quarters] = shares.stages[stage];
    if (!rows != !units || !quarters || quarters > 4 || (units && !shares.twoSteps) ||
        (stage && units && (!shares.stages[stage - 1].units || rows <= shares.stages[stage - 1].rows)))
      throw std::invalid_argument("ANE FFN split's stages are not ascending shares of commands of two steps");
  }
  if (shares.twoSteps && !fits(static_cast<uint32_t>(layers.size()), Steps::Two))
    throw std::invalid_argument("ANE FFN split of " + std::to_string(layers.size()) +
                                " layers queues more evaluations in two steps than the Neural Engine holds in flight");
  if (shares.gate) {
    // Whole kChannelUnit units, matching the descending order of weight rows.
    static_assert(ANE_FFN_INTERMEDIATE_BLOCK % cpu::MatrixFfn::kProductPiece == 0);
    if (!shares.cpu || shares.gate % ANE_FFN_INTERMEDIATE_BLOCK)
      throw std::invalid_argument("the CPU takes attention gates of whole units, beside a share of the FFNs");
    if (gates.size() != layers.size()) throw std::invalid_argument("the CPU's attention gates are not one a layer");
    for (const AttentionGate &layer : gates) {
      const std::vector<QuantizedSegment> &segments = layer.gate.blocks().segments;
      if (layer.gate.inputSize != shape_.hidden || segments.size() != 1 || segments.front().isFloat() ||
          segments.front().outputSize != shares.gate || layer.gate.outputSize != gates.front().gate.outputSize ||
          segments.front().columnOffset != gates.front().gate.blocks().segments.front().columnOffset)
        throw std::invalid_argument("an attention gate the CPU does not take");
      gatePlanes_.emplace_back(layer.gate);
    }
    gates_.assign(gates.begin(), gates.end());
    gateOutputs_ = shares.gate;
  }
  // The status buffer is never lent: finish() reads and clears it after each command, even during another loan.
  status_ = backend_.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "ane ffn status");
  *static_cast<uint32_t *>(status_.contents()) = 0;
  allocatedBytes_ += status_.allocatedBytes();
  allocateMemory(shares);
  const std::array<float, ANE_FFN_INTERMEDIATE_BLOCK> signs = rotationSigns();
  if (shape_.cpu) {
    // Allocates CPU matrix buffers as Metal shared memory so the split accounts for all its memory.
    matrix_ = std::make_unique<cpu::MatrixFfn>(
        cpu::MatrixFfn::Shape{shape_.hidden, shape_.cpu, gateOutputs_}, memory_.cpuRows, signs, cpu::MatrixFfn::kThreads,
        [this](uint64_t bytes) {
          matrixMemory_.push_back(backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, "cpu ffn jobs"));
          allocatedBytes_ += matrixMemory_.back().allocatedBytes();
          return matrixMemory_.back().contents();
  });
    cpuHandoff_.emplace(backend_, kHandoffBound);
    if (gateOutputs_) gateHandoff_.emplace(backend_, kHandoffBound);
  }

  for (const SwiGluProjections &source : layers) planes_.push_back({Planes(*source.gate), Planes(*source.up),
                                                                    Planes(*source.down)});
  std::string text = "program(1.3)\n{\n";
  // Functions for each share kind; staged shares use the two-step function rows.
  const auto rowsOf = [&](size_t index) -> const std::vector<uint32_t> & {
    return functionRows[std::min(index, static_cast<size_t>(Steps::Two))];
  };
  for (size_t kind = 0; kind < kLayerShare; ++kind) {
    const uint32_t units = kind == static_cast<size_t>(Steps::One)   ? shares.oneStep
                           : kind == static_cast<size_t>(Steps::Two) ? shares.twoSteps
                                                                     : shares.stages[kind - 2].units;
    if (kind < 2 && !units != functionRows[kind].empty())
      throw std::invalid_argument("ANE FFN split has a kind of command without its share or its functions");
    if (!units) continue;
    Share &share = shares_[kind].emplace();
    share.shape = shapeOf(layers, units, shares.cpu);
    share.rowScales = backend_.allocateBuffer(rowScaleBytes(share.shape), metal::BufferStorage::Shared,
                                              "ane ffn row scales");
    allocatedBytes_ += share.rowScales.allocatedBytes();
    for (const SwiGluProjections &source : layers)
      if (share.shape.gpu) share.layers.push_back({source.gate->rows(backend_, {{0, share.shape.gpu}}),
                              source.up->rows(backend_, {{0, share.shape.gpu}}),
                              source.down->leadingInputs(share.shape.gpu)});
    const std::vector<Input> inputs = programInputs(share.shape, memory_);
    // Shares of the same channels share the functions of the same rows.
    for (const uint32_t rows : rowsOf(kind))
      if (text.find(" " + functionName(share.shape.ane, rows) + "<") == std::string::npos)
        text += function(share.shape, inputs, memory_.steps.front().partial, rows, takesShort(shares) ? kShortStep : rows,
                         outputBlock(backend.capabilities().appleGpuFamily, share.shape.ane, blocks),
                         outputGroups(share.shape.ane, blocks));
  }
  program_ = std::make_unique<ane::Program>(text + "}\n", rotationBlob(shape_.ane, signs),
                                            ane::Program::Limits{kProgramLimit, std::move(interrupted)});
  for (size_t kind = 0; kind < kLayerShare; ++kind)
    if (shares_[kind])
      for (const uint32_t rows : rowsOf(kind)) shares_[kind]->evaluations.emplace_back().rows = rows;
  bindMemory();

  // Allocates shared int8 row scales for each share, for both ANE and CPU inputs.
  metal::CommandGraph graph;
  for (const std::optional<Share> &share : shares_)
    for (const Agent agent : {Agent::Ane, Agent::Cpu})
      if (share) addRowScales(graph, *share, agent);
  if (gateOutputs_) {
    gateScales_ = backend_.allocateBuffer(gateScaleBytes(shape_, gateOutputs_), metal::BufferStorage::Shared,
                                          "cpu attention gate row scales");
    allocatedBytes_ += gateScales_.allocatedBytes();
    for (uint32_t layer = 0; layer < gatePlanes_.size(); ++layer) {
      const Planes &planes = gatePlanes_[layer];
      graph.add(kernel("ane_ffn_row_scale_gguf", Rotation::Inputs),
                {planes.buffers[0], planes.buffers[1], planes.buffers[2], gateScales(layer), memory_.signs},
                AneFfnWeightParams{planes.groups, 0, 0, shape_.hidden, 0, 0, gateOutputs_},
                {gateOutputs_ / ANE_FFN_SCALE_ROWS, 1, 1}, {ANE_FFN_SCALE_THREADS, 1, 1});
      graph.specialize({{ANE_FFN_CONSTANT_FORMAT, planes.format}});
    }
  }
  static_cast<void>(backend_.submitCommandAsync(graph.dispatches()).wait());
}

void AneFfn::addRowScales(metal::CommandGraph &graph, const Share &share, Agent agent) const {
  const Shape &channels = share.shape;
  const uint32_t begin = agent == Agent::Ane ? channels.gpu + channels.cpu : channels.gpu,
                 count = agent == Agent::Ane ? channels.ane : channels.cpu;
  if (!count) return;
  for (uint32_t layer = 0; layer < planes_.size(); ++layer) {
    const auto add = [&](Matrix matrix, uint32_t row, uint32_t input, uint32_t width, uint32_t rows, Rotation rotation) {
      const Planes &planes = planes_[layer][static_cast<size_t>(matrix)];
      graph.add(kernel("ane_ffn_row_scale_gguf", rotation),
                {planes.buffers[0], planes.buffers[1], planes.buffers[2], rowScales(share, layer, matrix, agent),
                 memory_.signs},
                AneFfnWeightParams{planes.groups, row, input, width, 0, 0, rows},
                {rows / ANE_FFN_SCALE_ROWS, 1, 1}, {ANE_FFN_SCALE_THREADS, 1, 1});
      graph.specialize({{ANE_FFN_CONSTANT_FORMAT, planes.format}});
    };
    add(Matrix::Gate, begin, 0, channels.hidden, count, Rotation::Inputs);
    add(Matrix::Up, begin, 0, channels.hidden, count, Rotation::Inputs);
    add(Matrix::Down, 0, begin, count, channels.hidden, Rotation::Intermediate);
  }
}

uint64_t AneFfn::layersBytes(std::span<const SwiGluProjections> layers, const ane_products::Source &programs, const Shares &shares) {
  const uint32_t units = programs.products().at(0).outputs / 2 / kChannelUnit;
  // The buffers lent to layer steps; empty when there is no share.
  std::vector<uint64_t> loan;
  const Shape fed = shares.most() ? shapeOf(layers, shares.most(), shares.cpu) : Shape{};
  for (size_t set = 0; set < std::tuple_size_v<decltype(Memory::sets)>; ++set) {
    for (const uint32_t width : fed.inputSegments) loan.push_back(ane::Surface::bytes(2 * fed.ane, width, Element::Int8));
    for (const uint32_t width : fed.downSegments) loan.push_back(ane::Surface::bytes(fed.hidden, width, Element::Int8));
  }
  return alignUp(rowScaleBytes(shapeOf(layers, units, shares.cpu))) +
         AneLayerSteps::plannedBytes(programs, static_cast<uint32_t>(layers.size()), {.steps = shares.steps}, loan);
}

void AneFfn::lendToLayers(AneLayerSteps &steps) {
  std::vector<metal::MetalBuffer> loan;
  for (const Weights &set : memory_.sets)
    for (const std::vector<ane::Surface> *const of : {&set.gateUp, &set.down})
      for (const ane::Surface &surface : *of) loan.push_back(surface.buffer);
  steps.take(loan);
}

void AneFfn::takeLayers(std::span<const SwiGluProjections> layers, std::unique_ptr<AneLayers> programs, uint32_t ahead,
                        uint32_t leastSteps) {
  if (!programs || layers.size() != planes_.size() || programs->layers() != planes_.size())
    throw std::invalid_argument("ANE FFN split given the programs of other layers");
  if (unfinished_ || encoding()) throw std::logic_error("ANE FFN split given programs while a command is unfinished");
  if (!shares_[static_cast<size_t>(Steps::Two)]) throw std::invalid_argument("ANE FFN split of one step given programs");
  const std::vector<ane_products::Product> &products = programs->source().products();
  const uint32_t channels = products.at(0).outputs / 2;
  if (products[0].inputs() != shape_.hidden || products.at(1).outputs != shape_.hidden || channels % kChannelUnit)
    throw std::invalid_argument("ANE FFN split given the programs of layers of another shape");
  Share share;
  share.shape = shapeOf(layers, channels / kChannelUnit, shape_.cpu / kChannelUnit);
  share.rowScales = backend_.allocateBuffer(rowScaleBytes(share.shape), metal::BufferStorage::Shared,
                                            "ane ffn row scales");
  for (const SwiGluProjections &source : layers)
    if (share.shape.gpu)
      share.layers.push_back({source.gate->rows(backend_, {{0, share.shape.gpu}}),
                              source.up->rows(backend_, {{0, share.shape.gpu}}),
                              source.down->leadingInputs(share.shape.gpu)});
  if (share.shape.gpu && end_ == End::PostNorm && memory_.steps.size() > 2 && memory_.parts.size() < memory_.steps.size())
    throw std::invalid_argument("ANE FFN split given programs that leave the GPU a part of steps it holds no rows for");
  auto steps = std::make_unique<AneLayerSteps>(
      backend_, std::move(programs),
      AneLayerSteps::Options{static_cast<uint32_t>(memory_.steps.size()), 2, ahead},
      kHandoffBound);
  metal::CommandGraph graph;
  addRowScales(graph, share, Agent::Cpu);
  if (!graph.dispatches().empty()) static_cast<void>(backend_.submitCommandAsync(graph.dispatches()).wait());
  std::array<metal::ComputeDispatch, 5> warmup;
  warmup[0].pipelineName = "ane_ffn_turn";
  warmup[1].pipelineName = "ane_ffn_turned_int8";
  warmup[2].pipelineName = shape_.cpu ? "ane_ffn_join_product_cpu" : "ane_ffn_join_product";
  const bool projections = steps->outputs() && memory_.steps.size() > 2;
  if (projections) {
    warmup[3].pipelineName = "ane_ffn_rotate_wide";
    warmup[4].pipelineName = "ane_ffn_join_projection";
  }
  backend_.preparePipelines(std::span(warmup).first(projections ? 5 : 3));
  if (!parked_) lendToLayers(*steps);
  allocatedBytes_ += share.rowScales.allocatedBytes() + steps->allocatedBytes();
  shares_[kLayerShare] = std::move(share);
  layerSteps_ = std::move(steps);
  leastLayerSteps_ = leastSteps;
  }

bool AneFfn::layersTake(uint32_t rows) const noexcept {
  return layerSteps_ && !layerSteps_->retired() && steps(rows) == Steps::Two && stepCount(rows) >= leastLayerSteps_;
}

metal::MetalBuffer AneFfn::gateScales(uint32_t layer) const {
  const uint64_t bytes = uint64_t{gateOutputs_} * sizeof(_Float16);
  return backend_.view(gateScales_, layer * bytes, bytes);
}

void AneFfn::allocateMemory(Shares shares) {
  // Bytes allocated by Metal, used by the memory audit to compare against the plan.
  uint64_t bytes = 0;
  std::vector<uint64_t> sizes;
  for (const metal::MetalBuffer &lent : loan_) sizes.push_back(lent.sizeBytes());
  LoanPlaces places(std::move(sizes));
  // Takes an aligned buffer view from the loan, or returns an empty buffer when no space remains.
  const auto lent = [&](uint64_t size) {
    const auto place = places.take(size);
    return place ? backend_.view(loan_[place->first], place->second, size) : metal::MetalBuffer{};
  };
  // The loan must hold every requested buffer so the split uses only memory in its owner's plan.
  const auto requireNoLoan = [&] {
    if (!loan_.empty()) throw std::logic_error("the memory lent to the ANE FFN split does not hold its buffers");
  };
  Memory memory = allocate(
      shape_, shares, end_,
      [&](uint64_t size, const char *label) {
        if (metal::MetalBuffer view = lent(alignUp(size))) return view;
        requireNoLoan();
        metal::MetalBuffer made = backend_.allocateBuffer(size, metal::BufferStorage::Shared, label);
        bytes += made.allocatedBytes();
        return made;
      },
      [&](uint32_t rows, uint32_t width, Element element) {
        const metal::MetalBuffer view = lent(ane::Surface::bytes(rows, width, element));
        if (!view) requireNoLoan();
        ane::Surface surface = ane::Surface::create(backend_, rows, width, element, view);
        if (!view) bytes += surface.buffer.allocatedBytes();
        return surface;
      });
  const std::array<float, ANE_FFN_INTERMEDIATE_BLOCK> signs = rotationSigns();
  std::memcpy(memory.signs.contents(), signs.data(), sizeof signs);
  if (memory.zeros) std::memset(memory.zeros.contents(), 0, memory.zeros.sizeBytes());
  memory_ = std::move(memory);
  memoryShares_ = shares;
  memoryBytes_ = madeBytes_ = bytes;
  allocatedBytes_ += bytes;
}

void AneFfn::bindMemory() {
  for (std::optional<Share> &share : shares_) {
    if (!share) continue;
    const std::vector<Input> inputs = programInputs(share->shape, memory_);
    for (Evaluation &evaluation : share->evaluations) {
      const uint32_t procedure = program_->procedure(functionName(share->shape.ane, evaluation.rows));
      evaluation.bindings.clear();
      for (uint32_t binding = 0; binding < 2 * memory_.steps.size(); ++binding) {
          std::vector<ane::Surface> surfaces;
          for (const std::string &name : program_->inputs(procedure)) {
          const auto input = std::ranges::find(inputs, name, &Input::name);
          if (input == inputs.end()) throw std::logic_error("ANE FFN program has an unknown input " + name);
          surfaces.push_back(*input->surfaces.at(binding));
          }
        evaluation.bindings.push_back(program_->bind(procedure, surfaces, memory_.steps[binding / 2].partial));
        }
    }
  }
  ++turns_; // the split has its buffers and can run
}

void AneFfn::dropMemory() {
  // Drops layer step allocations first.
  if (layerSteps_) {
    const uint64_t before = layerSteps_->allocatedBytes();
    layerSteps_->drop();
    allocatedBytes_ -= before - layerSteps_->allocatedBytes();
    }
  // Bindings retain surfaces, and each surface retains its buffer memory.
  for (std::optional<Share> &share : shares_)
    if (share)
      for (Evaluation &evaluation : share->evaluations) evaluation.bindings.clear();
  memory_ = {};
  allocatedBytes_ -= std::exchange(memoryBytes_, 0);
}

bool AneFfn::park() {
  if (unfinished_ || encoding())
    throw std::logic_error("ANE FFN split parked while a command it encoded is unfinished");
  // A stopped split may still have evaluations or CPU jobs using its surfaces and buffers.
  if (parked_ || !handoff_.idle() || (cpuHandoff_ && !cpuHandoff_->idle()) || (gateHandoff_ && !gateHandoff_->idle()) ||
      (layerSteps_ && !layerSteps_->settled()) ||
      (history_ && !history_->idle()))
    return false;
  // Drops layer program memory; the next command loads the programs again.
  if (layerSteps_) layerSteps_->rest();
  dropMemory();
  parked_ = true;
  return true;
}

bool AneFfn::unpark() noexcept {
  if (!parked_) return true;
  if (handoff_.retired()) return false;
  try {
    allocateMemory(memoryShares_);
    bindMemory();
    if (layerSteps_) {
      const uint64_t before = layerSteps_->allocatedBytes();
      lendToLayers(*layerSteps_);
      allocatedBytes_ += layerSteps_->allocatedBytes() - before;
    }
    parked_ = false;
  } catch (const std::exception &error) {
    dropMemory(); // parked as before
    handoff_.retire(std::string("it did not take its buffers again: ") + error.what());
    warnStopped();
  }
  return !parked_;
}

double AneFfn::share(Steps steps) const noexcept {
  const std::optional<Share> &share = shares_[static_cast<size_t>(steps)];
  return share ? static_cast<double>(share->shape.ane) / share->shape.intermediate : 0.0;
}

uint32_t AneFfn::minimumRows() const noexcept { return rows_.oneStep ? rows_.oneStep : rows_.twoSteps; }

bool AneFfn::splits(uint32_t rows) const {
  return rows >= minimumRows() && rows <= mostCommandRows() && !parked_ && !alone_ && !handoff_.retired() && !pause_.paused() &&
         !layersLinger();
}

AneFfn::Steps AneFfn::steps(uint32_t rows) const noexcept {
  return rows_.twoSteps && rows >= rows_.twoSteps ? Steps::Two : Steps::One;
}

uint32_t AneFfn::mostCommandRows() const noexcept {
  return std::max(kMaximumRows, rows_.twoSteps ? memoryShares_.steps * kStepRows : 0);
}

uint32_t AneFfn::stepCount(uint32_t rows) const noexcept {
  if (steps(rows) == Steps::One) return 1;
  return rows <= kMaximumRows ? 2 : (rows + kStepRows - 1) / kStepRows;
}

uint32_t AneFfn::firstStepRows(uint32_t rows) const {
  const uint32_t count = splits(rows) ? stepCount(rows) : 1;
  return count == 1 ? rows : takesShort(memoryShares_) ? stepRows(rows, count) : (rows + 1) / 2;
}

const AneFfn::Share &AneFfn::share() const {
  const std::optional<Share> &share = shares_[share_];
  if (!share) throw std::logic_error("ANE FFN split takes no command of this kind");
  return *share;
}

uint32_t AneFfn::commandUnits() const { return share().shape.ane / kChannelUnit; }

metal::MetalBuffer AneFfn::rowScales(const Share &share, uint32_t layer, Matrix matrix, Agent agent) const {
  const Shape &channels = share.shape;
  const uint64_t part = static_cast<uint64_t>(matrix), anePerLayer = 2 * channels.ane + channels.hidden;
  // Row scales are laid out by layer: ANE channels first, then CPU channels; each layer stores gate, up, and down
  // scales.
  const uint32_t own = agent == Agent::Ane ? channels.ane : channels.cpu;
  const uint64_t begin = agent == Agent::Ane ? 0 : channels.layers * anePerLayer,
                 perLayer = 2 * uint64_t{own} + channels.hidden;
  return backend_.view(share.rowScales, (begin + layer * perLayer + part * own) * sizeof(_Float16),
                       uint64_t{matrix == Matrix::Down ? channels.hidden : own} * sizeof(_Float16));
}

// Stages this share's int8 weights and row scales for layer into set. ANE units are ordered descending; part selects
// dispatches before or after the midpoint.
void AneFfn::addWeights(metal::CommandGraph &graph, uint32_t layer, uint32_t set, WeightPart part) const {
  const std::array<Planes, 3> &source = planes_.at(layer);
  const Share &current = share();
  const Shape &channels = current.shape;
  const Weights &target = memory_.sets[set];
  const uint64_t all = uint64_t{3} * shape_.hidden * ((throughLayers() ? 0 : channels.ane) + channels.cpu);
  uint64_t before = 0;
  const auto takes = [&](uint32_t rows, uint32_t width) {
    const uint64_t weights = uint64_t{rows} * width, middle = 2 * std::exchange(before, before + weights) + weights;
    return part == WeightPart::All || (middle > all) == (part == WeightPart::Second);
  };
  // Writes rows into output starting at row at.
  const auto add = [&](Matrix matrix, const ane::Surface &output, uint32_t at, const ane::Surface &scale, uint32_t row,
                       uint32_t input, uint32_t width, uint32_t rows, Rotation rotation) {
    if (!takes(rows, width)) return;
    const Planes &planes = source[static_cast<size_t>(matrix)];
    const uint32_t scaleStride = scale.strideBytes / uint32_t{sizeof(_Float16)};
    const uint64_t skipped = uint64_t{at} * output.strideBytes, written = rowBytes(rows, output.strideBytes, width, 1);
    requireBytes(output.buffer, skipped + written, "ANE FFN weight surface");
    requireBytes(scale.buffer, rowBytes(rows, scaleStride, 1, sizeof(_Float16)), "ANE FFN weight scale surface");
    // The kernel writes 16 bytes at a time.
    if (output.strideBytes % 16) throw std::logic_error("ANE FFN weight surface has rows of an odd stride");
    graph.add(kernel("ane_ffn_weights_gguf", rotation),
              {planes.buffers[0], planes.buffers[1], planes.buffers[2], rowScales(current, layer, matrix, Agent::Ane),
               at ? backend_.view(output.buffer, skipped, written) : output.buffer, scale.buffer, memory_.signs},
              AneFfnWeightParams{planes.groups, row, input, width, output.strideBytes, scaleStride, rows},
              {rows / ANE_FFN_WEIGHT_ROWS, width / blockOf(rotation), 1}, {ANE_FFN_WEIGHT_THREADS(blockOf(rotation)), 1, 1});
    graph.specialize({{ANE_FFN_CONSTANT_FORMAT, planes.format}});
  };
  uint32_t input = 0;
  for (size_t k = 0; !throughLayers() && k < channels.inputSegments.size(); ++k) {
    const uint32_t width = channels.inputSegments[k];
    const uint32_t first = channels.gpu + channels.cpu;
    add(Matrix::Gate, target.gateUp[k], 0, target.gateScale, first, input, width, channels.ane, Rotation::Inputs);
    add(Matrix::Up, target.gateUp[k], channels.ane, target.upScale, first, input, width, channels.ane, Rotation::Inputs);
    input += width;
  }
  uint32_t end = channels.intermediate;
  for (size_t i = 0; !throughLayers() && i < channels.downSegments.size(); ++i) {
    const uint32_t width = channels.downSegments[i];
    add(Matrix::Down, target.down[i], 0, target.downScale, 0, end - width, width, channels.hidden,
        Rotation::Intermediate);
    end -= width;
  }
  if (!channels.cpu) return;
  // A stride of zero selects the CPU's own panels.
  const CpuWeights &own = memory_.cpuSets[set];
  const auto addOwn = [&](Matrix matrix, const metal::MetalBuffer &output, const metal::MetalBuffer &scale,
                          uint32_t row, uint32_t first, uint32_t width, uint32_t rows, Rotation rotation) {
    if (!takes(rows, width)) return;
    const Planes &planes = source[static_cast<size_t>(matrix)];
    requireBytes(output, uint64_t{rows} * width, "CPU FFN weights");
    requireBytes(scale, uint64_t{rows} * sizeof(_Float16), "CPU FFN weight scales");
    graph.add(kernel("ane_ffn_weights_gguf", rotation),
              {planes.buffers[0], planes.buffers[1], planes.buffers[2], rowScales(current, layer, matrix, Agent::Cpu),
               output, scale, memory_.signs},
              AneFfnWeightParams{planes.groups, row, first, width, 0, 1, rows},
              {rows / ANE_FFN_WEIGHT_ROWS, width / blockOf(rotation), 1}, {ANE_FFN_WEIGHT_THREADS(blockOf(rotation)), 1, 1});
    graph.specialize({{ANE_FFN_CONSTANT_FORMAT, planes.format}});
  };
  addOwn(Matrix::Gate, own.gate, own.gateScale, channels.gpu, 0, channels.hidden, channels.cpu, Rotation::Inputs);
  addOwn(Matrix::Up, own.up, own.upScale, channels.gpu, 0, channels.hidden, channels.cpu, Rotation::Inputs);
  addOwn(Matrix::Down, own.down, own.downScale, 0, channels.gpu, channels.cpu, channels.hidden,
         Rotation::Intermediate);
}

bool AneFfn::begin(Steps steps, uint32_t count, bool followed, uint32_t rows) {
  if (!rows) rows = count * kStepRows;
  followed_ = followed;
  steps_ = steps;
  share_ = static_cast<size_t>(steps);
  if (steps == Steps::Two)
    for (size_t stage = kMostStages; stage-- > 0;)
      if (const Stage &of = memoryShares_.stages[stage];
          shares_[2 + stage] && rows <= of.rows && 4 * rows <= of.quarters * heldRows(rows, count))
        share_ = 2 + stage;
  commandSteps_ = steps == Steps::One ? 1 : count;
  if (steps == Steps::Two && layerSteps_ && !layerSteps_->retired() && commandSteps_ >= leastLayerSteps_) {
    share_ = kLayerShare;
    layerSteps_->begin();
  } else if (layerSteps_ && !unfinished_ && layerSteps_->loaded() && layerSteps_->settled()) {
    // Loaded for a command that did not come.
    layerSteps_->rest();
  }
  if (commandSteps_ > 1 && (commandSteps_ < 2 || commandSteps_ > std::max(memoryShares_.steps, 2U)))
    throw std::logic_error("ANE FFN split begins a command of more steps than it holds");
  // A command committed but never finished failed on the GPU, and its evaluations with it.
  if (std::exchange(unfinished_, false)) {
    cancel("a command it split did not finish");
    warnStopped();
  }
  jobs_.clear();
  gateJobs_.clear();
  if (history_) history_->begin();
  gateStaged_.reset();
  pendingGate_.reset();
  layersAdded_ = 0;
  stepsAdded_ = 0;
  weightsLeft_ = false;
  pending_.clear();
  return !parked_ && !handoff_.retired() && !layersLinger();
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
  if (postNorm->next && postNorm->next->layout != LinearInput::Plain)
    throw std::invalid_argument("ANE FFN next norm into a table");
  encode(graph, layer, ffn, memory_.zeros, postNorm->rows, rows, Parts::Both);
  pending_.back().residual = std::move(residual);
  pending_.back().postNorm = postNorm->weights;
  pending_.back().next = postNorm->next;
}

void AneFfn::encode(metal::CommandGraph &graph, uint32_t layer, const PrefillFfnBuffers &ffn,
                             metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t rows, Parts parts) {
  if (rows < kLeastCommandRows || rows > memory_.rows)
    throw std::invalid_argument("ANE FFN split does not take a step of these rows");
  const bool next = layer == layersAdded_, again = layersAdded_ && layer + 1 == layersAdded_;
  if ((!next && !again) || layer >= planes_.size())
    throw std::logic_error("ANE FFN split adds layer " + std::to_string(layer) + " after " +
                           std::to_string(layersAdded_) + " layers (begin() starts each command at layer 0)");
  // Each layer step has its own row buffers in Memory::steps.
  const uint32_t step = next ? 0 : stepsAdded_;
  if (step >= memory_.steps.size() || step >= commandSteps_)
    throw std::logic_error("ANE FFN split adds another step of a layer than its command has");
  // With two steps, a layer may leave its second step pending. With more, the next layer waits until the last two steps
  // remain.
  if (next && layersAdded_ && commandSteps_ > 2 && stepsAdded_ != commandSteps_)
    throw std::logic_error("ANE FFN split adds a layer before every step of the one before");
  if (std::ranges::any_of(pending_, [&](const Join &join) { return join.step == step; }))
    throw std::logic_error("ANE FFN split adds a step before it joined the one whose rows it takes");
  const StepRows &own = memory_.steps[step];
  const uint64_t hiddenBytes = uint64_t{rows} * shape_.hidden * sizeof(uint16_t);
  requireBytes(ffn.normalized, hiddenBytes, "ANE FFN input");
  requireBytes(output, hiddenBytes, "ANE FFN output");
  const Share &current = share();
  const uint32_t set = layer & 1, tiles = (rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  const bool ane = parts == Parts::Both, layers = ane && throughLayers();
  const auto found =
      std::ranges::find_if(current.evaluations, [&](const Evaluation &evaluation) { return evaluation.rows >= rows; });
  if (ane && !layers && found == current.evaluations.end())
    throw std::invalid_argument("ANE FFN has no function of the step's rows");
  const auto index = layers ? 0 : static_cast<uint32_t>(found - current.evaluations.begin());
  // A command stages layer 0 weights first, then stages each next layer's weights.
  if (!layersAdded_) addWeights(graph, 0, 0, WeightPart::All);
  // Stages the remaining weights for a layer whose second step was deferred.
  if (next && std::exchange(weightsLeft_, false)) addWeights(graph, layer, set, WeightPart::Second);
  graph.add("ane_ffn_rotate", {ffn.normalized, memory_.signs, memory_.codes, own.tokenScale.buffer},
            AneFfnRotateParams{shape_.hidden}, {rows, 1, 1}, {rotateThreads(shape_.hidden), 1, 1});
  uint32_t channel = 0;
  if (layers) {
    const ane::Surface &input = layerSteps_->input(step);
    graph.add("ane_ffn_pack", {memory_.codes, input.buffer}, AneFfnPackParams{shape_.hidden, 0, input.strideBytes},
              {tiles, shape_.hidden / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
  }
  for (size_t k = 0; !layers && k < shape_.inputSegments.size(); ++k) {
    const uint32_t width = shape_.inputSegments[k];
    graph.add("ane_ffn_pack", {memory_.codes, own.inputs[k].buffer},
              AneFfnPackParams{shape_.hidden, channel, own.inputs[k].strideBytes},
              {tiles, width / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
    channel += width;
  }
  if (shape_.cpu) {
    if (rows > memory_.cpuRows) throw std::invalid_argument("CPU FFN share does not take a step of these rows");
    graph.add("ane_ffn_pack_panels", {memory_.codes, memory_.cpuSteps[step].input},
              AneFfnPanelParams{shape_.hidden, rows},
              {(rows + ANE_FFN_PANEL_GROUP_ROWS - 1) / ANE_FFN_PANEL_GROUP_ROWS, shape_.hidden / 128, 1},
              {ANE_FFN_PANEL_GROUP_ROWS * 32, 1, 1});
  }
  const uint64_t ready = ane && !layers ? handoff_.next() : 0, cpuReady = ane && shape_.cpu ? cpuHandoff_->next() : 0;
  const uint64_t product = layers ? layerSteps_->add(graph, layer, step, rows, own.tokenScale.buffer) : 0;
  if (ready) graph.signal(handoff_.ready(), ready);
  if (cpuReady) graph.signal(cpuHandoff_->ready(), cpuReady);
  // When the ANE owns all channels, its output part joins the residual directly.
  metal::MetalBuffer base = output;
  if (current.shape.gpu) {
    const GpuPart &part = current.layers[layer];
    if (commandSteps_ > 1 && !memory_.parts.empty()) base = memory_.parts.at(step);
    linear_.addSwiGlu(graph, {&part.gate, &part.up, &part.down}, ffn, residual, base, rows);
  } else {
    requireBytes(residual, hiddenBytes, "ANE FFN residual");
    base = residual;
  }
  // Joins the oldest handed-off step when the pending queue reaches its limit. Rolling puts that step's mixer before
  // its remaining work, reducing waits.
  if (pending_.size() + 1 >= (rolls() ? commandSteps_ - 1 : std::max(commandSteps_, 2U))) join(graph);
  // Stages the next layer's weights after the preceding layer's last step has joined.
  if (layer + 1 < planes_.size() && step + 2 >= commandSteps_) {
    if (commandSteps_ == 1) {
      addWeights(graph, layer + 1, set ^ 1, WeightPart::All);
    } else if (step + 2 == commandSteps_) {
      addWeights(graph, layer + 1, set ^ 1, WeightPart::First);
      weightsLeft_ = true;
    } else if (std::exchange(weightsLeft_, false)) {
      addWeights(graph, layer + 1, set ^ 1, WeightPart::Second);
    }
    // Stages the next layer's gate after the current layer's last gate; rolling stages it one step earlier.
    if (step + (rolls() ? 2 : 1) == commandSteps_) stageGate(graph, layer + 1);
  }
  const uint64_t done = layers ? product : ane ? handoff_.next() : 0, cpuDone = cpuReady ? cpuHandoff_->next() : 0;
  if (ane) jobs_.push_back({index, bindingOf(step, set), ready, done, rows, cpuReady, cpuDone});
  pending_.push_back(Join{std::move(output), std::move(base), rows, step, done, cpuDone});
  if (layers) pending_.back().program = layer;
  stepsAdded_ = step + 1;
  layersAdded_ = layer + 1;
}

// Stages layer gate weights as int8 unless this layer is already staged.
void AneFfn::stageGate(metal::CommandGraph &graph, uint32_t layer) {
  if (!gateOutputs_ || gateStaged_ == layer) return;
  if (pendingGate_) throw std::logic_error("an attention gate's weights are written before it is joined");
  const Planes &planes = gatePlanes_.at(layer);
  const CpuGate &gate = memory_.gate;
  requireBytes(gate.weights, uint64_t{gateOutputs_} * shape_.hidden, "CPU attention gate weights");
  graph.add(kernel("ane_ffn_weights_gguf", Rotation::Inputs),
            {planes.buffers[0], planes.buffers[1], planes.buffers[2], gateScales(layer), gate.weights, gate.scale,
             memory_.signs},
            AneFfnWeightParams{planes.groups, 0, 0, shape_.hidden, 0, 1, gateOutputs_},
            {gateOutputs_ / ANE_FFN_WEIGHT_ROWS, shape_.hidden / blockOf(Rotation::Inputs), 1},
            {ANE_FFN_WEIGHT_THREADS(blockOf(Rotation::Inputs)), 1, 1});
  graph.specialize({{ANE_FFN_CONSTANT_FORMAT, planes.format}});
  gateStaged_ = layer;
}

const Projection &AneFfn::addGate(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized,
                                  uint32_t rows) {
  if (!gateOutputs_) throw std::logic_error("ANE FFN split without attention gates is given one");
  if (pendingGate_) throw std::logic_error("ANE FFN split adds an attention gate before it joined the last");
  if (!rows || rows > memory_.cpuRows) throw std::invalid_argument("CPU attention gate does not take a step of these rows");
  requireBytes(normalized, uint64_t{rows} * shape_.hidden * sizeof(uint16_t), "CPU attention gate input");
  // Packs normalized rows for the command's first layer, or when the preceding layer ran no final step.
  stageGate(graph, layer);
  const CpuGate &gate = memory_.gate;
  graph.add("ane_ffn_rotate", {normalized, memory_.signs, memory_.codes, gate.tokenScale},
            AneFfnRotateParams{shape_.hidden}, {rows, 1, 1}, {rotateThreads(shape_.hidden), 1, 1});
  graph.add("ane_ffn_pack_panels", {memory_.codes, gate.input}, AneFfnPanelParams{shape_.hidden, rows},
            {(rows + ANE_FFN_PANEL_GROUP_ROWS - 1) / ANE_FFN_PANEL_GROUP_ROWS, shape_.hidden / 128, 1},
            {ANE_FFN_PANEL_GROUP_ROWS * 32, 1, 1});
  pendingGate_ = GateJob{gateHandoff_->next(), 0, rows};
  graph.signal(gateHandoff_->ready(), pendingGate_->ready);
  return gates_.at(layer).rest;
}

void AneFfn::joinGate(metal::CommandGraph &graph, const metal::MetalBuffer &packed) {
  std::optional<GateJob> job = std::exchange(pendingGate_, std::nullopt);
  if (!job) throw std::logic_error("ANE FFN split joins an attention gate it was not given");
  const Projection &gate = gates_.front().gate;
  const uint32_t column = gate.blocks().segments.front().columnOffset, stride = gate.outputSize;
  requireBytes(packed, uint64_t{job->rows} * stride * sizeof(uint16_t), "attention gate rows");
  job->done = gateHandoff_->next();
  graph.wait(gateHandoff_->done(), job->done);
  graph.add("ane_ffn_join_gate", {packed, memory_.gate.output, memory_.gate.scale, memory_.gate.tokenScale, status_}, AneFfnGateParams{job->rows, column, stride, gateOutputs_},
            {gateOutputs_ / 128, (job->rows + ANE_FFN_GATE_ROWS - 1) / ANE_FFN_GATE_ROWS, 1}, {32, ANE_FFN_GATE_ROWS, 1});
  gateJobs_.push_back(*job);
}

bool AneFfn::rolls() const noexcept { return throughLayers() && commandSteps_ > 2 && layerSteps_->outputs(); }

void AneFfn::addOutput(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &attention, uint32_t rows) {
  if (!rolls()) throw std::logic_error("ANE FFN split without attention outputs is given one");
  layerSteps_->addOutput(graph, layer, attention, memory_.codes, rows);
}

void AneFfn::joinOutput(metal::CommandGraph &graph, const metal::MetalBuffer &output) {
  if (!rolls()) throw std::logic_error("ANE FFN split without attention outputs joins one");
  layerSteps_->joinOutput(graph, output, status_);
}

void AneFfn::join(metal::CommandGraph &graph) {
  if (pending_.empty()) return;
  const std::optional<Join> step = std::move(pending_.front());
  pending_.pop_front();
  const StepRows &own = memory_.steps[step->step];
  if (step->program) layerSteps_->join(graph, step->done);
  else if (step->done) graph.wait(handoff_.done(), step->done);
  if (step->cpuDone) graph.wait(cpuHandoff_->done(), step->cpuDone);
  const uint32_t tiles = (step->rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  const metal::DispatchSize grid{tiles, shape_.hidden / ANE_FFN_TILE, 1}, threads{ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1};
  if (step->program) {
    const ane::Surface &partial = layerSteps_->partial(step->step);
    metal::BufferList buffers{step->output, partial.buffer, layerSteps_->downScale(*step->program), own.tokenScale.buffer,
                              layerSteps_->middle(step->step), status_, step->base};
    if (shape_.cpu) buffers.push_back(memory_.cpuSteps[step->step].partial);
    graph.add(shape_.cpu ? "ane_ffn_join_product_cpu" : "ane_ffn_join_product", std::move(buffers),
              AneFfnProductParams{shape_.hidden, partial.strideBytes / uint32_t{sizeof(_Float16)}, step->rows, memory_.cpuRows},
              grid, threads);
  } else {
    metal::BufferList buffers{step->output, own.partial.buffer, own.tokenScale.buffer, status_, step->base};
    if (shape_.cpu) buffers.push_back(memory_.cpuSteps[step->step].partial);
    graph.add(shape_.cpu ? "ane_ffn_join_cpu" : "ane_ffn_join", std::move(buffers),
              AneFfnJoinParams{shape_.hidden, own.partial.strideBytes / uint32_t{sizeof(_Float16)}, step->rows,
                               memory_.cpuRows},
              grid, threads);
  }
  if (step->next)
    Normalization::addRmsResidualRms(graph, step->output, *step->postNorm, step->residual, step->next->weights,
                                     step->next->output, shape_.hidden, step->rows);
  else if (step->postNorm)
    Normalization::addRmsResidual(graph, step->output, *step->postNorm, step->residual, shape_.hidden, step->rows);
}

// Binding and handoff events for one evaluation queued by feed_.
struct AneFfn::Fed final {
  ane::Program::Binding binding;
  metal::SharedEvent ready, done;
  uint64_t wait, signal;
  ane::Handoff::Report report;
};

metal::CommandTicket AneFfn::commit(const metal::CommandGraph &graph, metal::CommandCompletion completion) {
  if (!pending_.empty() || pendingGate_ || (history_ && !history_->joined()))
    throw std::logic_error("ANE FFN split commits a step it did not join");
  if (jobs_.size() > kMostInFlight && commandSteps_ <= 2)
    throw std::logic_error("ANE FFN command queues " + std::to_string(jobs_.size()) +
                           " evaluations, more than the Neural Engine holds in flight");
  const std::vector<Job> jobs = std::exchange(jobs_, {});
  const std::vector<GateJob> gates = std::exchange(gateJobs_, {});
  unfinished_ = !jobs.empty() || !gates.empty() || (history_ && !history_->empty());
  committedLayers_ = jobs.empty() ? 0 : layersAdded_;
  committedEvaluations_ = static_cast<uint32_t>(jobs.size());
  committedRows_ = 0;
  for (const Job &job : jobs)
    committedRows_ += throughLayers() ? layerSteps_->functionRows(job.rows) : share().evaluations[job.evaluation].rows;
  if (committedLayers_) committedRows_ /= committedLayers_;
  const auto unsubmitted = [&](const std::string &reason) {
    if (!std::exchange(unfinished_, false)) return;
    cancel(reason);
    warnStopped();
  };
  metal::Command command = graph.command();
  pace_.reset();
  unread_ = std::make_shared<std::atomic<bool>>(false);
  const auto host = [](const metal::EventStep &step) { return step.kind == metal::EventStep::Kind::Host; };
  if (commandSteps_ > 1 && !jobs.empty() && std::ranges::is_partitioned(command.events, host))
    command.pace = &pace_.emplace(kStepsAhead * (1 + (shape_.cpu ? 1 : 0) + (gates.empty() ? 0 : 1) + (rolls() ? 1 : 0)));
  metal::CommandTicket ticket;
  try {
    ticket = backend_.submitCommandAsync(command, std::move(completion));
  } catch (const std::exception &error) {
    unsubmitted(std::string("its Metal command was not submitted: ") + error.what());
    throw;
  } catch (...) {
    unsubmitted("its Metal command was not submitted");
    throw;
  }
  // Queues evaluations after command submission. The first request after idle waits for ANE power-up and program load
  // while GPU work runs to its first wait; later requests start when the GPU signals ready.
  for (const GateJob &job : gates) queue(job);
  if (history_) history_->queue();
  if (throughLayers()) layerSteps_->start(followed_);
  feed_ = commandSteps_ > 1 && jobs.size() > kFed && !throughLayers() ? std::make_shared<Feed>([program = program_.get()](const Fed &next) {
    program->enqueue(next.binding, next.ready, next.wait, next.done, next.signal, next.report);
  }) : nullptr;
  for (size_t index = 0; index < jobs.size(); ++index) queue(jobs[index], index >= kFed);
  return ticket;
}

bool AneFfn::finish(const metal::CommandTiming &timing) {
  gaveUp_ = unread_ && unread_->load();
  const std::optional<ane::Handoff::Ran> ran = completed();
  if (!ran) {
    if (handoff_.retired()) warnStopped();
    return gaveUp_;
  }
  if (gaveUp_) return true;
  std::string losing;
  ane_ffn::Seconds command;
  if (committedLayers_) {
    const double milliseconds = std::chrono::duration<double, std::milli>(ran->total).count();
    ++served_.commands;
    served_.evaluations += committedEvaluations_;
    served_.milliseconds += milliseconds;
    const bool pipelined = committedEvaluations_ > committedLayers_;
    losing = breaker_.judge(committedRows_, committedLayers_, pipelined, milliseconds);
    command = {timing.bufferSeconds, std::chrono::duration<double>(ran->longest).count(),
               breaker_.alone(committedRows_, committedLayers_, true).value_or(0.0) / 1000.0 / committedEvaluations_};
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

std::string AneFfn::reason() const {
  if (const std::string failure = handoff_.reason(); !failure.empty()) return failure;
  return throughLayers() ? layerSteps_->reason() : std::string{};
}

std::optional<ane::Handoff::Ran> AneFfn::completed() {
  unfinished_ = false;
  std::optional<ane::Handoff::Ran> ran = handoff_.finish();
  // No evaluation waits after a successful command; evaluations from a failed command do not start.
  dropFeed();
  if (throughLayers()) {
    const std::optional<ane::Handoff::Ran> own = layerSteps_->finish(!ran || (unread_ && unread_->load()));
    if (own && ran) *ran = *own;
    if (!own) ran.reset(), warnLayers();
  }
  if (cpuHandoff_) {
    const std::optional<ane::Handoff::Ran> own = cpuHandoff_->finish();
    if (own) served_.cpuMilliseconds += std::chrono::duration<double, std::milli>(own->total).count();
    if (!own && ran) {
      handoff_.retire("the CPU's share: " + cpuHandoff_->reason());
      ran.reset();
    }
  }
  if (gateHandoff_) {
    const std::optional<ane::Handoff::Ran> own = gateHandoff_->finish();
    if (own) served_.gateMilliseconds += std::chrono::duration<double, std::milli>(own->total).count();
    if (!own && ran) {
      handoff_.retire("the CPU's attention gate: " + gateHandoff_->reason());
      ran.reset();
    }
  }
  if (history_) {
    const std::optional<ane::Handoff::Ran> own = history_->finish();
    if (own) served_.historyMilliseconds += std::chrono::duration<double, std::milli>(own->total).count();
    if (!own && ran) {
      handoff_.retire("the CPU's part of the attention: " + history_->reason());
      ran.reset();
    }
  }
  // Rows that no consumer reads may contain arbitrary values.
  if (std::exchange(*static_cast<uint32_t *>(status_.contents()), 0u) && ran && !unread_->load()) {
    // A non-finite result retires the handoff so the next command reports whether the program caused it.
    if (throughLayers()) layerSteps_->retire("the Neural Engine's output or its scales were not finite"), warnLayers();
    else handoff_.retire("the Neural Engine's output or its scales were not finite");
    ran.reset();
  }
  return ran;
}

bool AneFfn::release() {
  if (unfinished_ || encoding())
    throw std::logic_error("ANE FFN split released while a command it encoded is unfinished");
  if (released_ || (handoff_.retired() && !handoff_.idle())) return false;
  try {
    program_->unload({kReloadLimit, {}});
    if (layerSteps_ && layerSteps_->idle()) layerSteps_->rest();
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
    program_->load({kReloadLimit, {}}, true);
    if (layerSteps_ && !layerSteps_->retired()) layerSteps_->wake();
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

void AneFfn::warnLayers() {
  logWarning("Neural Engine FFN split: the layers' own programs stopped (", layerSteps_->reason(),
             "); their weights are fed in again", layerSteps_->settled() ? "." : " once the Neural Engine reports what it was given.");
}

void AneFfn::warnStopped() {
  if (std::exchange(warned_, true)) return;
  logWarning("Neural Engine FFN split stopped (", handoff_.reason(),
             "); the GPU runs the prefill FFN alone until the engine restarts.");
}

AneFfn::~AneFfn() { dropFeed(); }

void AneFfn::dropFeed() noexcept {
  if (const std::shared_ptr<Feed> feed = std::exchange(feed_, nullptr)) feed->drop();
}

bool AneFfn::giveUp() {
  if (!unfinished_ || !pace_ || unread_->load()) return false;
  const bool given = pace_->giveUp([this, feed = feed_, unread = unread_] {
    unread->store(true, std::memory_order_release);
    // After the GPU handoff runs, giveUp() runs client jobs only when their inputs are available; other jobs do not
    // start.
    if (feed) feed->drop(true);
    if (cpuHandoff_) cpuHandoff_->giveUp();
    if (gateHandoff_) gateHandoff_->giveUp();
    if (throughLayers()) layerSteps_->giveUp();
    if (history_) history_->giveUp();
    handoff_.giveUp();
  });
  if (given) unread_->store(true, std::memory_order_release);
  return given;
}

void AneFfn::queue(const Job &job, bool fed) {
  if (job.ready) handoff_.queue(job.ready, job.done,
                 [&](const metal::SharedEvent &ready, uint64_t wait, const metal::SharedEvent &done, uint64_t signal,
                     ane::Handoff::Report report) {
                   if (feed_)
                     // This weak reference does not own the feed; the evaluation keeps the report until it completes.
                     report = [feed = std::weak_ptr(feed_), report = std::move(report)](bool success) {
                       report(success);
                       if (const std::shared_ptr<Feed> held = feed.lock()) held->ended(success);
                     };
                   const ane::Program::Binding &binding =
                       share().evaluations.at(job.evaluation).bindings.at(job.binding);
                   if (!fed || !feed_) {
                     program_->enqueue(binding, ready, wait, done, signal, std::move(report));
                     return;
                   }
                   feed_->add({binding, ready, done, wait, signal, std::move(report)});
                 });
  if (!job.cpuDone) return;
  const uint32_t step = job.binding / 2, set = job.binding % 2;
  const auto half = [](const metal::MetalBuffer &buffer) { return static_cast<_Float16 *>(buffer.contents()); };
  const auto code = [](const metal::MetalBuffer &buffer) { return static_cast<const int8_t *>(buffer.contents()); };
  const CpuWeights &weights = memory_.cpuSets[set];
  const CpuRows &rows = memory_.cpuSteps[step];
  cpuHandoff_->queue(job.cpuReady, job.cpuDone,
                     [&](const metal::SharedEvent &ready, uint64_t wait, const metal::SharedEvent &done,
                         uint64_t signal, ane::Handoff::Report report) {
                       matrix_->queue({[ready, wait] { return ready.value() >= wait; },
                                       {code(weights.gate), code(weights.up), code(weights.down),
                                        half(weights.gateScale), half(weights.upScale), half(weights.downScale)},
                                       {code(rows.input), half(memory_.steps[step].tokenScale.buffer),
                                        half(rows.partial), memory_.cpuRows, job.rows},
                                       [done, signal, report = std::move(report)] {
                                         done.signal(signal);
                                         report(true);
                                       },
                                       unread_});
                     });
}

void AneFfn::cancel(const std::string &reason) {
  dropFeed();
  if (layerSteps_ && throughLayers()) layerSteps_->cancel(reason);
  handoff_.cancel(reason);
  if (cpuHandoff_) cpuHandoff_->cancel(reason);
  if (gateHandoff_) gateHandoff_->cancel(reason);
  if (history_) history_->cancel(reason);
}

void AneFfn::setHistory(std::unique_ptr<HistoryShare> history) {
  if (unfinished_ || !jobs_.empty() || !pending_.empty())
    throw std::logic_error("ANE FFN split takes another part of the attention amid a command");
  history_ = std::move(history);
}

void AneFfn::queue(const GateJob &job) {
  const CpuGate &gate = memory_.gate;
  gateHandoff_->queue(job.ready, job.done,
                      [&](const metal::SharedEvent &ready, uint64_t wait, const metal::SharedEvent &done, uint64_t signal,
                          ane::Handoff::Report report) {
                        matrix_->queue(cpu::MatrixFfn::Product{
                            [ready, wait] { return ready.value() >= wait; },
                            static_cast<const int8_t *>(gate.weights.contents()),
                            static_cast<const int8_t *>(gate.input.contents()),
                            static_cast<int32_t *>(gate.output.contents()), job.rows,
                            [done, signal, report = std::move(report)] {
                              done.signal(signal);
                              report(true);
                            },
                            unread_});
                      });
}

void AneFfn::fillNormalized(const metal::MetalBuffer &normalized) {
  auto *bits = static_cast<uint16_t *>(normalized.contents());
  if (!bits) throw std::invalid_argument("ANE FFN check writes rows the CPU cannot");
  std::mt19937 random(20261001);
  std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
  for (uint64_t i = 0; i < normalized.sizeBytes() / sizeof(uint16_t); ++i)
    bits[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(uniform(random)) >> 16);
}

double AneFfn::verify(std::span<const SwiGluProjections> layers, const PrefillFfnBuffers &ffn,
                      const std::array<metal::MetalBuffer, 2> &hidden) {
  if (layers.size() != planes_.size() || layers.front().gate->outputSize != shape_.intermediate)
    throw std::invalid_argument("ANE FFN split verified on other layers than its own");
  if (handoff_.retired()) throw std::runtime_error("ANE FFN split stopped (" + handoff_.reason() + ")");
  fillNormalized(ffn.normalized);
  // Layer l adds its FFN of the normalized rows to hidden[l & 1] into hidden[(l & 1) ^ 1].
  enum class Way : uint8_t { Gpu, GpuPart, Split };
  const auto forward = [&](Way way, uint32_t count, uint32_t rows, size_t index) {
    std::memset(hidden[0].contents(), 0, hidden[0].sizeBytes());
    if (way != Way::Gpu) {
      for (const StepRows &step : memory_.steps)
        std::fill_n(static_cast<uint16_t *>(step.partial.buffer.contents()),
                    step.partial.buffer.sizeBytes() / sizeof(uint16_t), way == Way::Split ? kHalfNaN : 0);
      for (const CpuRows &step : memory_.cpuSteps)
        std::fill_n(static_cast<uint16_t *>(step.partial.contents()), step.partial.sizeBytes() / sizeof(uint16_t),
                    way == Way::Split ? kHalfNaN : 0);
      static_cast<void>(begin(index ? Steps::Two : Steps::One));
      share_ = index; // whatever the rows that would choose it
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
      if (!completed())
        throw ane::Refused("ANE FFN split of " + std::to_string(rows) + " rows failed (" + reason() + ")");
    } else {
      static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
    }
    return bf16Values(hidden[count & 1], uint64_t{rows} * shape_.hidden);
  };
  // For every function, the split's difference from the GPU alone against what the ANE adds over the GPU's part.
  const uint32_t count = std::min<uint32_t>(2, shape_.layers);
  // Uses the largest evaluation row count per share; splits with more than two steps do not hold 2,048 rows.
  uint32_t mostRows = 0;
  for (const std::optional<Share> &share : shares_)
    if (share && !share->evaluations.empty()) mostRows = std::max(mostRows, share->evaluations.back().rows);
  const std::vector<float> gpu = forward(Way::Gpu, count, mostRows, 0);
  double worst = 0.0;
  for (size_t index = 0; index < shares_.size(); ++index) {
    if (!shares_[index] || index == kLayerShare) continue;
    // Uses the largest evaluation's rows; CPU share memory holds no more.
    const uint32_t most = shares_[index]->evaluations.back().rows;
    const std::vector<float> part = forward(Way::GpuPart, count, most, index);
    for (const Evaluation &evaluation : shares_[index]->evaluations) {
      const uint32_t rows = evaluation.rows;
      const std::vector<float> split = forward(Way::Split, count, rows, index);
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
      worst = std::max(worst, error);
    }
  }
  return std::max(worst, gateOutputs_ ? verifyGates(ffn, hidden) : 0.0);
}

double AneFfn::verifyGates(const PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
  // Checks layer input projection on GPU into hidden[0] and with gate outputs on CPU into hidden[1]. Limits rows to
  // both buffers' capacity, less 64 rows of tile padding.
  const uint32_t stride = gates_.front().gate.outputSize, column = gates_.front().gate.blocks().segments.front().columnOffset;
  constexpr uint64_t kTilePadding = 64; // rows past the last that a tile may write
  const uint64_t held = std::min(hidden[0].sizeBytes(), hidden[1].sizeBytes()) / (uint64_t{stride} * sizeof(uint16_t));
  if (held <= kTilePadding) throw std::invalid_argument("ANE FFN check has no rows for the attention's gates");
  const uint32_t rows = static_cast<uint32_t>(std::min<uint64_t>(held - kTilePadding, memory_.cpuRows));
  double worst = 0.0;
  for (uint32_t layer = 0; layer < std::min<uint32_t>(2, shape_.layers); ++layer) {
    for (const metal::MetalBuffer &buffer : hidden)
      std::fill_n(static_cast<uint16_t *>(buffer.contents()), buffer.sizeBytes() / sizeof(uint16_t), uint16_t{0x7fc0});
    const auto project = [&](metal::CommandGraph &graph, const Projection &projection, const metal::MetalBuffer &output) {
      linear_.add(graph, {.input = ffn.normalized, .output = output, .scratch = ffn.scratch}, projection,
                  linear_.plan(projection, rows));
    };
    metal::CommandGraph alone;
    project(alone, gates_.at(layer).rest, hidden[0]);
    project(alone, gates_.at(layer).gate, hidden[0]);
    static_cast<void>(backend_.submitCommandAsync(alone.command()).wait());
    static_cast<void>(begin(shares_[0] ? Steps::One : Steps::Two));
    metal::CommandGraph graph;
    const Projection &rest = addGate(graph, layer, ffn.normalized, rows);
    project(graph, rest, hidden[1]);
    joinGate(graph, hidden[1]);
    static_cast<void>(commit(graph, {}).wait());
    const auto fail = [&](const std::string &why) {
      handoff_.retire("its attention gate of layer " + std::to_string(layer) + " " + why);
      throw ane::Refused("ANE FFN split's attention gate of layer " + std::to_string(layer) + " " + why);
    };
    if (!completed()) fail("failed (" + reason() + ")");
    const std::vector<float> gpu = bf16Values(hidden[0], uint64_t{rows} * stride),
                             split = bf16Values(hidden[1], uint64_t{rows} * stride);
    double difference = 0.0, magnitude = 0.0;
    for (uint64_t i = 0; i < split.size(); ++i) {
      if (!std::isfinite(split[i])) fail("is not finite");
      const bool gate = i % stride >= column && i % stride < column + gateOutputs_;
      if (!gate && split[i] != gpu[i]) fail("changes values beside it");
      if (!gate) continue;
      difference += (double(split[i]) - gpu[i]) * (double(split[i]) - gpu[i]);
      magnitude += double(gpu[i]) * gpu[i];
    }
    const double error = std::sqrt(difference / magnitude);
    if (!(error <= kMaximumAneError)) fail("differs from the GPU's by " + std::to_string(100.0 * error) + "%");
    worst = std::max(worst, error);
  }
  return worst;
}

} // namespace splash::ops

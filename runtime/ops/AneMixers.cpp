#include "ops/AneMixers.hpp"

#include "Bfloat16.hpp"
#include "Checked.hpp"
#include "metal/abi/AneFfn.h"
#include "metal/abi/QuantFormat.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

using Element = ane::Surface::Element;

constexpr uint32_t kChunkRows = SPLASH_PREFILL_TOKEN_BUDGET;
// For compiling and loading a program, so long that only a service that stopped answering runs out of it.
constexpr auto kProgramLimit = std::chrono::seconds(210);
// The most the RMS of a function's difference from the GPU's projection may be of the projection's: both lie within
// 0.2% of the exact one, while a function that computes other values nears 1.
constexpr double kMaximumError = 0.01;
// An fp16 NaN, which the join flags where the engine leaves it.
constexpr uint16_t kHalfNaN = 0x7e00;

// The columns its segments fill; those past them are padding.
uint32_t filled(const Projection &projection) noexcept {
  const QuantizedSegment &last = projection.blocks().segments.back();
  return last.columnOffset + last.outputSize;
}

std::string dimensions(uint64_t rows, uint64_t width) {
  return "tensor<fp16, [1, 1, " + std::to_string(rows) + ", " + std::to_string(width) + "]>";
}

std::string functionName(uint32_t channels, uint32_t rows) {
  return "mixer" + std::to_string(channels) + "_" + std::to_string(rows);
}

} // namespace

const char *AneMixers::unsupported(std::span<const Projection *const> layers) {
  if (layers.empty()) return "ANE mixers split has no layers";
  // The first layer's projections run on the GPU.
  if (kChunks * (layers.size() - 1) > kMostInFlight)
    return "ANE mixers split has more layers than the Neural Engine holds evaluations of in flight";
  std::vector<uint32_t> widths;
  for (const Projection *projection : layers) {
    if (projection->lora) return "the ANE split does not apply LoRA updates of the mixers' inputs";
    if (projection->rotation || projection->isTrellis() || projection->inputSize != layers.front()->inputSize ||
        projection->inputSize % (kSegments * ANE_FFN_ROTATION_UNIT) || filled(*projection) % ANE_FFN_TILE)
      return "ANE mixers split needs unrotated projections of one input size";
    for (const QuantizedSegment &segment : projection->blocks().segments)
      if (segment.quantizedRows()) return "ANE mixers split needs projections of block planes or plain rows";
    if (std::ranges::find(widths, filled(*projection)) == widths.end()) widths.push_back(filled(*projection));
  }
  if (widths.size() > 2) return "ANE mixers split needs at most two widths of projections";
  return nullptr;
}

std::string AneMixers::calibrationKey(std::span<const Projection *const> layers, const Linear &linear) {
  if (const char *reason = unsupported(layers)) throw std::invalid_argument(reason);
  std::string key = "ane-mixers calibration";
  for (const Projection *projection : layers) {
    key += " " + std::to_string(projection->outputSize) + "x" + std::to_string(projection->inputSize);
    for (const QuantizedSegment &segment : projection->blocks().segments)
      key += ":g" + std::to_string(segment.kernelFormat());
  }
  return key + " int8-activations " + (linear.int8Activations() == Int8Activations::Off ? "off" : "on");
}

// The first program's half is the larger. Both are whole tiles of the weights where the columns are: on an M1 Max with
// macOS 26.7, halves of an odd number of ANE_FFN_TILE columns made a prompt of 4,096 tokens take 35% longer.
AneMixers::Part AneMixers::partOf(const Projection &projection, uint32_t program) noexcept {
  const uint32_t channels = filled(projection);
  const uint32_t tile = channels < kPrograms * QUANT_TILE_ROWS ? ANE_FFN_TILE : QUANT_TILE_ROWS;
  const uint32_t first = (channels + kPrograms * tile - 1) / (kPrograms * tile) * tile;
  return program ? Part{first, channels - first} : Part{0, first};
}

template <class MakeBuffer, class MakeSurface>
AneMixers::Memory AneMixers::allocate(std::span<const Projection *const> layers, MakeBuffer &&buffer,
                                      MakeSurface &&surface) {
  const uint32_t segment = layers.front()->inputSize / kSegments;
  Memory memory;
  memory.status = buffer(sizeof(uint32_t), "ane mixers status");
  for (uint32_t chunk = 0; chunk < kChunks; ++chunk) {
    memory.scales[chunk] = buffer(kChunkRows * sizeof(float), "ane mixers row scales");
    for (ane::Surface &input : memory.inputs[chunk]) input = surface(segment, kChunkRows);
  }
  for (uint32_t program = 0; program < kPrograms; ++program) {
    uint32_t most = 0;
    for (const Projection *projection : layers) most = std::max(most, partOf(*projection, program).channels);
    for (ane::Surface &output : memory.outputs[program]) output = surface(most, kChunkRows);
    for (auto &set : memory.weights[program])
      for (ane::Surface &weights : set) weights = surface(most, segment);
  }
  return memory;
}

uint64_t AneMixers::plannedBytes(std::span<const Projection *const> layers) {
  uint64_t bytes = 0;
  static_cast<void>(allocate(
      layers,
      [&](uint64_t size, const char *) {
        bytes += alignUp(size);
        return metal::MetalBuffer{};
      },
      [&](uint32_t rows, uint32_t width) {
        bytes += ane::Surface::bytes(rows, width, Element::Float16);
        return ane::Surface{};
      }));
  return bytes;
}

// y[channel][row] = sum over the segments of w<s>[channel][input] x<s>[input][row]: the engine takes a surface's leading
// rows and row elements.
std::string AneMixers::source(uint32_t channels, uint32_t rows) const {
  const uint32_t segment = inputs_ / kSegments;
  const ane::Surface &y = memory_.outputs.front().front();
  std::string parameters, body, total;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  const auto read = [&](const std::string &name, const ane::Surface &surface, uint32_t height, uint32_t width) {
    parameters += (parameters.empty() ? "" : ", ") + surface.bufferType(height, width) + " " + name;
    line(dimensions(height, width) + " " + name + "_t = tensor_buffer_to_tensor<ios17>(input = " + name + ")");
  };
  for (uint32_t s = 0; s < kSegments; ++s) {
    const std::string index = std::to_string(s), x = "x" + index, w = "w" + index, m = "m" + index;
    read(x, memory_.inputs.front()[s], segment, rows);
    read(w, memory_.weights.front().front()[s], channels, segment);
    line(dimensions(channels, rows) + " " + m + " = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " +
         w + "_t, y = " + x + "_t)");
    if (s) line(dimensions(channels, rows) + " sum" + index + " = add(x = " + total + ", y = " + m + ")");
    total = s ? "sum" + index : m;
  }
  line(y.bufferType(channels, rows) + " y = tensor_to_tensor_buffer<ios17>(input = " + total +
       ", interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y.strides(channels) +
       "))");
  return "    func " + functionName(channels, rows) + "<ios18>(" + parameters + ") {\n" + body + "    } -> (y);\n";
}

AneMixers::AneMixers(metal::MetalBackend &backend, std::span<const Projection *const> layers, uint32_t minimumRows,
                     std::function<bool()> interrupted)
    : AneSplit(backend, "mixers", "the prefill's mixers"), minimumRows_(kMinimumRows) {
  if (const char *reason = unsupported(layers)) throw std::invalid_argument(reason);
  setMinimumRows(minimumRows);
  inputs_ = layers.front()->inputSize;
  for (const Projection *projection : layers) layers_.push_back(*projection);
  memory_ = allocate(
      layers,
      [&](uint64_t bytes, const char *label) {
        metal::MetalBuffer made = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
        allocatedBytes_ += made.allocatedBytes();
        return made;
      },
      [&](uint32_t rows, uint32_t width) {
        ane::Surface made = ane::Surface::create(backend_, rows, width, Element::Float16);
        allocatedBytes_ += made.buffer.allocatedBytes();
        return made;
      });
  status_ = memory_.status;
  *static_cast<uint32_t *>(status_.contents()) = 0;
  factors_.assign(layers_.size(), 1.0f);
  const metal::MetalBuffer peaks = backend_.allocateBuffer(
      memory_.outputs.front().front().buffer.sizeBytes() / kChunkRows * kPrograms * kSegments * sizeof(float),
      metal::BufferStorage::Shared, "ane mixers weight peaks");
  for (uint32_t layer = 0; layer < layers_.size(); ++layer) factors_[layer] = factorOf(layer, peaks);
  for (uint32_t program = 0; program < kPrograms; ++program) {
    std::vector<uint32_t> widths;
    for (const Projection &projection : layers_)
      if (const uint32_t channels = partOf(projection, program).channels;
          std::ranges::find(widths, channels) == widths.end())
        widths.push_back(channels);
    for (const uint32_t rows : kFunctionRows) {
      std::string text = "program(1.3)\n{\n";
      for (const uint32_t channels : widths) text += source(channels, rows);
      const ane::Program &loaded = *programs_.emplace_back(std::make_unique<ane::Program>(
          text + "}\n", std::span<const uint8_t>{}, ane::Program::Limits{kProgramLimit, interrupted}));
      for (const uint32_t channels : widths) {
        Function &function = functions_.emplace_back(
            Function{program, channels, rows, static_cast<uint32_t>(programs_.size()) - 1, {}});
        const uint32_t procedure = loaded.procedure(functionName(channels, rows));
        for (uint32_t set = 0; set < 2; ++set)
          for (uint32_t chunk = 0; chunk < kChunks; ++chunk) {
            std::vector<ane::Surface> surfaces;
            for (const std::string &name : loaded.inputs(procedure)) {
              const auto s = static_cast<size_t>(name.back() - '0');
              surfaces.push_back(name.front() == 'x' ? memory_.inputs[chunk].at(s) : memory_.weights[program][set].at(s));
            }
            function.bindings[set].push_back(loaded.bind(procedure, surfaces, memory_.outputs[program][chunk]));
          }
      }
    }
  }
}

float AneMixers::factorOf(uint32_t layer, const metal::MetalBuffer &peaks) const {
  metal::CommandGraph graph;
  addWeights(graph, layer);
  uint32_t count = 0;
  for (uint32_t program = 0; program < kPrograms; ++program)
    for (const ane::Surface &weights : memory_.weights[program][layer & 1]) {
      const uint32_t channels = partOf(layers_[layer], program).channels;
      graph.add("ane_mixer_peaks_f16",
                {weights.buffer, backend_.view(peaks, count * sizeof(float), channels * sizeof(float))},
                AneMixerRowsParams{inputs_ / kSegments, channels, weights.strideBytes / uint32_t{sizeof(_Float16)}, 0, 1.0f},
                {channels, 1, 1}, {32, 1, 1});
      count += channels;
    }
  static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
  const float *values = static_cast<const float *>(peaks.contents());
  // A row's products sum to at most the inputs times the largest weight, as its input's largest magnitude is one. The
  // kernel floors each peak, so zeros have a factor too.
  return std::exp2(std::floor(std::log2(65504.0f / (float(inputs_) * *std::max_element(values, values + count)))));
}

void AneMixers::setMinimumRows(uint32_t rows) {
  if (rows < kMinimumRows || rows > kMaximumRows)
    throw std::invalid_argument("ANE mixers split has no function of its rows");
  minimumRows_ = rows;
}

uint32_t AneMixers::firstStepRows(uint32_t rows) const {
  return splits(rows) ? (rows + 2 * ANE_FFN_TILE - 1) / (2 * ANE_FFN_TILE) * ANE_FFN_TILE : std::min(rows, kChunkRows);
}

const AneMixers::Function &AneMixers::function(uint32_t program, uint32_t channels, uint32_t rows) const {
  const auto found = std::ranges::find_if(functions_, [&](const Function &function) {
    return function.program == program && function.channels == channels && function.rows >= rows;
  });
  if (found == functions_.end()) throw std::invalid_argument("ANE mixers split has no function of a chunk's rows");
  return *found;
}

bool AneMixers::begin(uint32_t) {
  pending_ = {};
  return restart();
}

void AneMixers::requireJoined() const {
  if (handed(0) || handed(1)) throw std::logic_error("ANE mixers split commits a projection it did not take");
}

void AneMixers::addWeights(metal::CommandGraph &graph, uint32_t layer) const {
  const uint32_t width = inputs_ / kSegments;
  for (uint32_t program = 0; program < kPrograms; ++program) {
    const Part part = partOf(layers_[layer], program);
    for (const QuantizedSegment &source : layers_[layer].blocks().segments) {
      const uint32_t first = std::max(part.first, source.columnOffset),
                     end = std::min(part.first + part.channels, source.columnOffset + source.outputSize);
      if (first >= end) continue;
      const uint32_t rows = end - first;
      for (uint32_t s = 0; s < kSegments; ++s) {
        const ane::Surface &to = memory_.weights[program][layer & 1][s];
        const metal::MetalBuffer output =
            backend_.view(to.buffer, uint64_t{first - part.first} * to.strideBytes, uint64_t{rows} * to.strideBytes);
        const AneMixerWeightParams params{
            source.isFloat() ? inputs_ : inputs_ / 32,          first - source.columnOffset, s * width, width,
            to.strideBytes / uint32_t{sizeof(_Float16)}, rows,                          factors_[layer]};
        if (source.isFloat()) {
          graph.add(source.formatId == QuantizedSegment::kFloat32 ? "ane_mixer_weights_f32" : "ane_mixer_weights_bf16",
                    {source.plane0, output}, params, {width / 32, rows, 1}, {32, 1, 1});
          continue;
        }
        graph.add("ane_mixer_weights_gguf", {source.plane0, source.plane1Slot(), source.meta, output}, params,
                  {(rows + ANE_FFN_WEIGHT_ROWS - 1) / ANE_FFN_WEIGHT_ROWS, width / ANE_FFN_ROTATION_UNIT, 1},
                  {ANE_FFN_WEIGHT_THREADS, 1, 1});
        graph.specialize({{ANE_FFN_CONSTANT_FORMAT, source.kernelFormat()}});
      }
    }
  }
}

void AneMixers::hand(metal::CommandGraph &graph, uint32_t layer, uint32_t chunk, const metal::MetalBuffer &normalized,
                     uint32_t rows) {
  if (layer >= layers_.size() || handed(chunk))
    throw std::logic_error("ANE mixers split hands over a chunk's rows before it took its last");
  requireBytes(normalized, uint64_t{rows} * inputs_ * sizeof(uint16_t), "ANE mixers input");
  // Into the set of the layer before the last, which both chunks have taken once the first hands this one over.
  if (chunk == 0) {
    addWeights(graph, layer);
    ++layersAdded_;
  }
  const uint32_t tiles = (rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  graph.add("ane_mixer_peaks_bf16", {normalized, memory_.scales[chunk]},
            AneMixerRowsParams{inputs_, rows, inputs_, 0, 1.0f}, {rows, 1, 1}, {32, 1, 1});
  const uint32_t width = inputs_ / kSegments;
  for (uint32_t s = 0; s < kSegments; ++s) {
    const ane::Surface &to = memory_.inputs[chunk][s];
    graph.add("ane_mixer_pack", {normalized, memory_.scales[chunk], to.buffer},
              AneMixerRowsParams{inputs_, rows, to.strideBytes / uint32_t{sizeof(_Float16)}, s * width, 1.0f},
              {width / ANE_FFN_TILE, tiles, 1}, {ANE_FFN_TILE, 1, 1});
  }
  Pending &pending = pending_[chunk].emplace(Pending{layer, rows, {}});
  for (uint32_t program = 0; program < kPrograms; ++program) {
    const uint32_t lane = chunk * kPrograms + program;
    const Function &called = function(program, partOf(layers_[layer], program).channels, rows);
    const uint64_t ready = handoff_->next(lane);
    graph.signal(handoff_->event(lane), ready);
    pending.done[program] = handoff_->next(lane);
    jobs_.push_back({programs_[called.loaded].get(), called.bindings[layer & 1][chunk], lane, called.rows / kPrograms,
                     ready, pending.done[program]});
  }
}

void AneMixers::take(metal::CommandGraph &graph, uint32_t chunk, const metal::MetalBuffer &projected) {
  const std::optional<Pending> pending = std::exchange(pending_.at(chunk), std::nullopt);
  if (!pending) throw std::logic_error("ANE mixers split takes rows it did not hand over");
  const Projection &projection = layers_[pending->layer];
  requireBytes(projected, uint64_t{pending->rows} * projection.outputSize * sizeof(uint16_t), "ANE mixers output");
  for (uint32_t program = 0; program < kPrograms; ++program)
    graph.wait(handoff_->event(chunk * kPrograms + program), pending->done[program]);
  const uint32_t tiles = (pending->rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  for (uint32_t program = 0; program < kPrograms; ++program) {
    const Part part = partOf(projection, program);
    const ane::Surface &from = memory_.outputs[program][chunk];
    graph.add("ane_mixer_join", {from.buffer, memory_.scales[chunk], projected, memory_.status},
              AneMixerRowsParams{projection.outputSize, pending->rows, from.strideBytes / uint32_t{sizeof(_Float16)},
                                 part.first, 1.0f / factors_[pending->layer]},
              {part.channels / ANE_FFN_TILE, tiles, 1}, {ANE_FFN_TILE, 1, 1});
  }
}

double AneMixers::verify(const Linear &linear, const metal::MetalBuffer &normalized,
                         const metal::MetalBuffer &projected, const LinearScratch &scratch) {
  if (retired()) throw std::runtime_error("ANE mixers split stopped (" + reason() + ")");
  auto *const inputs = static_cast<uint16_t *>(normalized.contents());
  const auto *const outputs = static_cast<const uint16_t *>(projected.contents());
  if (!inputs || !outputs) throw std::invalid_argument("ANE mixers check uses rows the CPU cannot");
  // The same values each time, of a normalized row's magnitude.
  std::mt19937 random(20261226);
  std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
  for (uint64_t i = 0; i < uint64_t{kChunkRows} * inputs_; ++i)
    inputs[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(uniform(random)) >> 16);
  double worst = 0.0;
  std::vector<uint32_t> widths;
  // A layer of each width, on both chunks' surfaces at every function's rows.
  for (uint32_t layer = 0; layer < layers_.size(); ++layer) {
    const Projection &projection = layers_[layer];
    const uint32_t channels = filled(projection);
    if (std::ranges::find(widths, channels) != widths.end()) continue;
    widths.push_back(channels);
    const auto rowsOf = [&](uint32_t rows) {
      std::vector<uint16_t> values(outputs, outputs + uint64_t{rows} * projection.outputSize);
      return values;
    };
    metal::CommandGraph alone;
    linear.addProjection(alone, normalized, projection, projected, kChunkRows, scratch);
    static_cast<void>(backend_.submitCommandAsync(alone.command()).wait());
    const std::vector<uint16_t> gpu = rowsOf(kChunkRows);
    for (const uint32_t rows : kFunctionRows)
      for (uint32_t chunk = 0; chunk < kChunks; ++chunk) {
        for (uint32_t program = 0; program < kPrograms; ++program) {
          const metal::MetalBuffer &output = memory_.outputs[program][chunk].buffer;
          std::fill_n(static_cast<uint16_t *>(output.contents()), output.sizeBytes() / sizeof(uint16_t), kHalfNaN);
        }
        static_cast<void>(begin(rows));
        metal::CommandGraph graph;
        if (chunk) addWeights(graph, layer);
        hand(graph, layer, chunk, normalized, rows);
        take(graph, chunk, projected);
        static_cast<void>(commit(graph, {}).wait());
        if (!completed())
          throw ane::Refused("ANE mixers split of " + std::to_string(rows) + " rows failed (" + reason() + ")");
        const std::vector<uint16_t> engine = rowsOf(rows);
        double difference = 0.0, whole = 0.0;
        for (uint32_t row = 0; row < rows; ++row)
          for (uint32_t channel = 0; channel < channels; ++channel) {
            const uint64_t at = uint64_t{row} * projection.outputSize + channel;
            const double exact = widenBfloat16(gpu[at]), split = widenBfloat16(engine[at]);
            difference += (split - exact) * (split - exact);
            whole += exact * exact;
          }
        const double error = std::sqrt(difference / whole);
        if (!(error <= kMaximumError)) {
          const std::string why = "its output of " + std::to_string(rows) + " rows differs from the GPU alone's by " +
                                  std::to_string(100.0 * error) + "%";
          handoff_->retire(why);
          throw ane::Refused("ANE mixers split: " + why);
        }
        worst = std::max(worst, error);
      }
  }
  return worst;
}

} // namespace splash::ops

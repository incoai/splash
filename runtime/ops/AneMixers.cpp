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
// A bf16 NaN, which stays where neither the engine's columns nor the GPU's are written.
constexpr uint16_t kBfloatNaN = 0x7fc0;

// The columns its segments fill; those past them are padding.
uint32_t filled(const Projection &projection) noexcept {
  const QuantizedSegment &last = projection.blocks().segments.back();
  return last.columnOffset + last.outputSize;
}

std::string dimensions(uint64_t rows, uint64_t width) {
  return "tensor<fp16, [1, 1, " + std::to_string(rows) + ", " + std::to_string(width) + "]>";
}

std::string functionName(uint32_t channels, uint32_t rows, uint32_t copy) {
  return "mixer" + std::to_string(channels) + "_" + std::to_string(rows) + "_" + std::to_string(copy);
}

} // namespace

const char *AneMixers::unsupported(std::span<const Projection *const> layers, Side side) {
  if (layers.empty()) return "ANE mixers split has no layers";
  if (side == Side::Output && layers.size() > kMostOutputLayers)
    return "a command's hand-overs of so many layers' outputs take more command buffers than its queue holds";
  std::vector<uint32_t> widths;
  for (const Projection *projection : layers) {
    if (projection->lora) return "the ANE split does not apply LoRA updates of the mixers' inputs";
    if (projection->rotation || projection->isTrellis() || projection->inputSize != layers.front()->inputSize ||
        projection->inputSize % (segmentsOf(projection->inputSize) * ANE_FFN_ROTATION_UNIT) ||
        filled(*projection) % ANE_FFN_TILE)
      return "ANE mixers split needs unrotated projections of one input size";
    for (const QuantizedSegment &segment : projection->blocks().segments)
      if (segment.quantizedRows()) return "ANE mixers split needs projections of block planes or plain rows";
    if (std::ranges::find(widths, filled(*projection)) == widths.end()) widths.push_back(filled(*projection));
  }
  if (widths.size() > 2) return "ANE mixers split needs at most two widths of projections";
  return nullptr;
}

std::string AneMixers::calibrationKey(std::span<const Projection *const> layers, const Linear &linear,
                                      std::span<const Projection *const> outputs) {
  if (const char *reason = unsupported(layers)) throw std::invalid_argument(reason);
  std::string key = "ane-mixers calibration";
  for (const std::span<const Projection *const> side : {layers, outputs}) {
    key += " side";
    for (const Projection *projection : side) {
      key += " " + std::to_string(projection->outputSize) + "x" + std::to_string(projection->inputSize);
      for (const QuantizedSegment &segment : projection->blocks().segments)
        key += ":g" + std::to_string(segment.kernelFormat());
    }
  }
  return key + " int8-activations " + (linear.int8Activations() == Int8Activations::Off ? "off" : "on");
}

// Every segment of planes begins at one of its tiles, and those of plain rows come after them, so a cut at any multiple
// of QUANT_TILE_ROWS is one that columnsFrom() takes, inside a segment or between two.
uint32_t AneMixers::columnsOf(const Projection &projection, double share) {
  if (!(share >= kLeastShare && share <= 1.0))
    throw std::invalid_argument("ANE mixers split takes a share from a quarter to all of a projection's columns");
  const uint32_t columns = filled(projection);
  if (share == 1.0) return columns;
  const auto tiles = static_cast<uint32_t>(std::lround(share * columns / QUANT_TILE_ROWS));
  return std::clamp(tiles * QUANT_TILE_ROWS, std::min(columns, QUANT_TILE_ROWS), columns);
}

// The first program's half is the larger. Both are whole tiles of the weights where the columns are: on an M1 Max with
// macOS 26.7, halves of an odd number of ANE_FFN_TILE columns made a prompt of 4,096 tokens take 35% longer.
AneMixers::Part AneMixers::partOf(uint32_t columns, uint32_t program) noexcept {
  const uint32_t tile = columns < kPrograms * QUANT_TILE_ROWS ? ANE_FFN_TILE : QUANT_TILE_ROWS;
  const uint32_t first = (columns + kPrograms * tile - 1) / (kPrograms * tile) * tile;
  return program ? Part{first, columns - first} : Part{0, first};
}

template <class MakeBuffer, class MakeSurface>
AneMixers::Memory AneMixers::allocate(std::span<const Projection *const> layers, double share, MakeBuffer &&buffer,
                                      MakeSurface &&surface) {
  const uint32_t segments = segmentsOf(layers.front()->inputSize), segment = layers.front()->inputSize / segments;
  Memory memory;
  for (uint32_t chunk = 0; chunk < kChunks; ++chunk) {
    memory.scales[chunk] = buffer(kChunkRows * sizeof(float), "ane mixers row scales");
    for (uint32_t s = 0; s < segments; ++s) memory.inputs[chunk].push_back(surface(segment, kChunkRows));
  }
  for (uint32_t program = 0; program < kPrograms; ++program) {
    uint32_t most = 0;
    for (const Projection *projection : layers)
      most = std::max(most, partOf(columnsOf(*projection, share), program).channels);
    for (ane::Surface &output : memory.outputs[program]) output = surface(most, kChunkRows);
    for (auto &set : memory.weights[program])
      for (uint32_t s = 0; s < segments; ++s) set.push_back(surface(most, segment));
  }
  return memory;
}

uint64_t AneMixers::plannedBytes(std::span<const Projection *const> layers,
                                 std::span<const Projection *const> outputs, Shares shares) {
  // The status word's page.
  uint64_t bytes = alignUp(sizeof(uint32_t));
  for (const auto &[side, share] : {std::pair{layers, shares.inputs}, {outputs, shares.outputs}}) {
    if (side.empty()) continue;
    static_cast<void>(allocate(
        side, share,
        [&](uint64_t size, const char *) {
          bytes += alignUp(size);
          return metal::MetalBuffer{};
        },
        [&](uint32_t rows, uint32_t width) {
          bytes += ane::Surface::bytes(rows, width, Element::Float16);
          return ane::Surface{};
        }));
  }
  return bytes;
}

// y[channel][row] = sum over the segments of w<s>[channel][input] x<s>[input][row]: the engine takes a surface's leading
// rows and row elements.
std::string AneMixers::source(const Half &half, uint32_t channels, uint32_t rows, uint32_t copy) {
  const uint32_t segment = half.inputs / half.segments;
  const ane::Surface &y = half.memory.outputs.front().front();
  std::string parameters, body, total;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  const auto read = [&](const std::string &name, const ane::Surface &surface, uint32_t height, uint32_t width) {
    parameters += (parameters.empty() ? "" : ", ") + surface.bufferType(height, width) + " " + name;
    line(dimensions(height, width) + " " + name + "_t = tensor_buffer_to_tensor<ios17>(input = " + name + ")");
  };
  for (uint32_t s = 0; s < half.segments; ++s) {
    const std::string index = std::to_string(s), x = "x" + index, w = "w" + index, m = "m" + index;
    read(x, half.memory.inputs.front()[s], segment, rows);
    read(w, half.memory.weights.front().front()[s], channels, segment);
    line(dimensions(channels, rows) + " " + m + " = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " +
         w + "_t, y = " + x + "_t)");
    if (s) line(dimensions(channels, rows) + " sum" + index + " = add(x = " + total + ", y = " + m + ")");
    total = s ? "sum" + index : m;
  }
  line(y.bufferType(channels, rows) + " y = tensor_to_tensor_buffer<ios17>(input = " + total +
       ", interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + y.strides(channels) +
       "))");
  return "    func " + functionName(channels, rows, copy) + "<ios18>(" + parameters + ") {\n" + body +
         "    } -> (y);\n";
}

AneMixers::AneMixers(metal::MetalBackend &backend, std::span<const Projection *const> layers, uint32_t minimumRows,
                     std::function<bool()> interrupted, std::span<const Projection *const> outputs, Shares shares)
    : AneSplit(backend, "mixers", "the prefill's mixers"), minimumRows_(kMinimumRows), shares_(shares) {
  setMinimumRows(minimumRows);
  status_ = backend_.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "ane mixers status");
  allocatedBytes_ += status_.allocatedBytes();
  *static_cast<uint32_t *>(status_.contents()) = 0;
  for (const auto &[side, given] : {std::pair{Side::Input, layers}, {Side::Output, outputs}}) {
    if (side == Side::Output && given.empty()) continue;
    if (const char *reason = unsupported(given, side)) throw std::invalid_argument(reason);
    for (const Projection *projection : given) projections_[size_t(side)].push_back(*projection);
    prepare(side, projections_[size_t(side)], kFunctionRows, interrupted);
  }
}

void AneMixers::setShares(Shares shares, const std::function<bool()> &interrupted) { rebuild(shares, 0, interrupted); }

void AneMixers::tryShares(Shares shares, uint32_t layers, const std::function<bool()> &interrupted) {
  if (!layers || layers > projections_.front().size())
    throw std::invalid_argument("ANE mixers split tries a share on layers it does not have");
  rebuild(shares, layers, interrupted);
}

void AneMixers::rebuild(Shares shares, uint32_t trial, const std::function<bool()> &interrupted) {
  if (!jobs_.empty() || !handoff_->idle())
    throw std::logic_error("ANE mixers split changes its shares while a command it encoded is unfinished");
  if (retired()) throw std::runtime_error("ANE mixers split stopped (" + reason() + ")");
  // Checked before anything goes.
  for (const Side side : {Side::Input, Side::Output})
    for (const Projection &projection : projections_[size_t(side)])
      static_cast<void>(columnsOf(projection, shareOf(shares, side)));
  const Shares before = std::exchange(shares_, shares);
  const uint32_t tried = std::exchange(trial_, trial);
  try {
    for (const Side side : {Side::Input, Side::Output}) {
      const std::vector<Projection> &layers = projections_[size_t(side)];
      if (layers.empty() || (shareOf(shares, side) == shareOf(before, side) && trial == tried)) continue;
      prepare(side, trial ? std::span(layers).first(trial) : std::span(layers),
              trial ? std::span(kFunctionRows).last(1) : std::span(kFunctionRows), interrupted);
    }
  } catch (const std::exception &error) {
    handoff_->retire(std::string("its programs of other shares were not built: ") + error.what());
    throw;
  }
}

void AneMixers::dropOutputs() {
  if (!jobs_.empty() || !handoff_->idle())
    throw std::logic_error("ANE mixers split drops its outputs while a command it encoded is unfinished");
  Half &half = sides_[size_t(Side::Output)];
  if (half.layers.empty()) return;
  allocatedBytes_ -= half.memory.bytes;
  elasticBytes_ -= half.memory.bytes;
  // Their programs are the last ones.
  programs_.resize(half.firstProgram);
  half = {};
  projections_[size_t(Side::Output)].clear();
  outputRows_ = kPairRows + 1;
}

void AneMixers::prepare(Side side, std::span<const Projection> projections, std::span<const uint32_t> functionRows,
                        const std::function<bool()> &interrupted) {
  std::vector<const Projection *> layers;
  for (const Projection &projection : projections) layers.push_back(&projection);
  const double share = shareOf(shares_, side);
  // The build before goes first, so that the split never holds more than plannedBytes() of the larger.
  Half &half = sides_[size_t(side)];
  allocatedBytes_ -= half.memory.bytes;
  elasticBytes_ -= half.memory.bytes;
  if (!half.layers.empty()) {
    const auto first = programs_.begin() + half.firstProgram;
    programs_.erase(first, first + half.programs);
  }
  half = {};
  half.inputs = layers.front()->inputSize;
  half.segments = segmentsOf(half.inputs);
  // The inputs' programs come first.
  half.firstProgram = side == Side::Input ? 0 : static_cast<uint32_t>(programs_.size());
  half.firstLane = side == Side::Input ? 0 : kChunks * kPrograms;
  constexpr uint32_t held = kMostInFlight / kChunks;
  half.copies = (static_cast<uint32_t>(layers.size()) + held - 1) / held;
  for (const Projection *projection : layers) {
    half.layers.push_back(*projection);
    half.columns.push_back(columnsOf(*projection, share));
    half.rest.push_back(half.columns.back() < filled(*projection)
                            ? std::optional(projection->columnsFrom(backend_, half.columns.back()))
                            : std::nullopt);
  }
  allocate(side);
  allocatedBytes_ += half.memory.bytes;
  elasticBytes_ += half.memory.bytes;
  std::vector<std::unique_ptr<ane::Program>> made;
  half.factors.assign(half.layers.size(), 1.0f);
  const metal::MetalBuffer peaks = backend_.allocateBuffer(
      half.memory.outputs.front().front().buffer.sizeBytes() / kChunkRows * kPrograms * half.segments * sizeof(float),
      metal::BufferStorage::Shared, "ane mixers weight peaks");
  for (uint32_t layer = 0; layer < half.layers.size(); ++layer) half.factors[layer] = factorOf(half, layer, peaks);
  for (uint32_t copy = 0; copy < half.copies; ++copy)
    for (uint32_t program = 0; program < kPrograms; ++program) {
      std::vector<uint32_t> widths;
      for (const uint32_t columns : half.columns)
        if (const uint32_t channels = partOf(columns, program).channels;
            std::ranges::find(widths, channels) == widths.end())
          widths.push_back(channels);
      for (const uint32_t rows : functionRows) {
        std::string text = "program(1.3)\n{\n";
        for (const uint32_t channels : widths) text += source(half, channels, rows, copy);
        const ane::Program &loaded = *made.emplace_back(std::make_unique<ane::Program>(
            text + "}\n", std::span<const uint8_t>{}, ane::Program::Limits{kProgramLimit, interrupted}));
        for (const uint32_t channels : widths)
          half.functions.push_back({program, channels, rows, copy, static_cast<uint32_t>(made.size()) - 1,
                                    loaded.procedure(functionName(channels, rows, copy)), {}});
      }
    }
  half.programs = static_cast<uint32_t>(made.size());
  programs_.insert(programs_.begin() + half.firstProgram, std::make_move_iterator(made.begin()),
                   std::make_move_iterator(made.end()));
  if (Half &outputs = sides_[size_t(Side::Output)]; side == Side::Input && !outputs.layers.empty())
    outputs.firstProgram = half.programs;
  bind(half);
}

void AneMixers::allocate(Side side) {
  Half &half = sides_[size_t(side)];
  uint64_t allocated = 0;
  std::vector<const Projection *> layers;
  for (const Projection &projection : half.layers) layers.push_back(&projection);
  half.memory = allocate(
      layers, shareOf(shares_, side),
      [&](uint64_t bytes, const char *label) {
        metal::MetalBuffer made = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
        allocated += made.allocatedBytes();
        return made;
      },
      [&](uint32_t rows, uint32_t width) {
        ane::Surface made = ane::Surface::create(backend_, rows, width, Element::Float16);
        allocated += made.buffer.allocatedBytes();
        return made;
      });
  half.memory.bytes = allocated;
}

void AneMixers::bind(Half &half) {
  for (Function &function : half.functions) {
    const ane::Program &program = *programs_[half.firstProgram + function.loaded];
    for (uint32_t set = 0; set < 2; ++set) {
      function.bindings[set].clear();
      for (uint32_t chunk = 0; chunk < kChunks; ++chunk) {
        std::vector<ane::Surface> surfaces;
        for (const std::string &name : program.inputs(function.procedure)) {
          const auto s = static_cast<size_t>(name.back() - '0');
          surfaces.push_back(name.front() == 'x' ? half.memory.inputs[chunk].at(s)
                                                 : half.memory.weights[function.program][set].at(s));
        }
        function.bindings[set].push_back(
            program.bind(function.procedure, surfaces, half.memory.outputs[function.program][chunk]));
      }
    }
  }
}

void AneMixers::freeElastic() noexcept {
  for (Half &half : sides_) {
    for (Function &function : half.functions) function.bindings = {};
    half.memory = {};
  }
}

void AneMixers::allocateElastic() {
  for (const Side side : {Side::Input, Side::Output}) {
    Half &half = sides_[size_t(side)];
    if (half.layers.empty()) continue;
    allocate(side);
    bind(half);
  }
}

float AneMixers::factorOf(const Half &half, uint32_t layer, const metal::MetalBuffer &peaks) const {
  metal::CommandGraph graph;
  addWeights(graph, half, layer);
  uint32_t count = 0;
  for (uint32_t program = 0; program < kPrograms; ++program)
    for (const ane::Surface &weights : half.memory.weights[program][layer & 1]) {
      const uint32_t channels = partOf(half.columns[layer], program).channels;
      graph.add("ane_mixer_peaks_f16",
                {weights.buffer, backend_.view(peaks, count * sizeof(float), channels * sizeof(float))},
                AneMixerRowsParams{half.inputs / half.segments, channels,
                                   weights.strideBytes / uint32_t{sizeof(_Float16)}, 0, 1.0f},
                {channels, 1, 1}, {32, 1, 1});
      count += channels;
    }
  static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
  const float *values = static_cast<const float *>(peaks.contents());
  // A row's products sum to at most the inputs times the largest weight, as its input's largest magnitude is one. The
  // kernel floors each peak, so zeros have a factor too.
  return std::exp2(std::floor(std::log2(65504.0f / (float(half.inputs) * *std::max_element(values, values + count)))));
}

void AneMixers::setMinimumRows(uint32_t rows) {
  if (rows < kMinimumRows || rows > kMaximumRows)
    throw std::invalid_argument("ANE mixers split has no function of its rows");
  minimumRows_ = rows;
}

uint32_t AneMixers::firstStepRows(uint32_t rows) const {
  const uint32_t part = chunksOf(rows) * ANE_FFN_TILE;
  return splits(rows) ? (rows + part - 1) / part * ANE_FFN_TILE : std::min(rows, kChunkRows);
}

const AneMixers::Function &AneMixers::function(const Half &half, uint32_t program, uint32_t channels, uint32_t rows,
                                               uint32_t copy) {
  const auto found = std::ranges::find_if(half.functions, [&](const Function &function) {
    return function.program == program && function.channels == channels && function.rows >= rows &&
           function.copy == copy;
  });
  if (found == half.functions.end())
    throw std::invalid_argument("ANE mixers split has no function of a chunk's rows");
  return *found;
}

bool AneMixers::begin(uint32_t rows) {
  commandChunks_ = chunksOf(rows);
  for (Half &half : sides_) {
    half.pending = {};
    half.staged.reset();
  }
  return restart();
}

void AneMixers::requireJoined() const {
  for (const Half &half : sides_)
    for (const std::optional<Pending> &pending : half.pending)
      if (pending) throw std::logic_error("ANE mixers split commits a projection it did not take");
}

void AneMixers::addWeights(metal::CommandGraph &graph, const Half &half, uint32_t layer) const {
  // Metal does not know what the engine reads, so staging apart may run before the engine's last read of the weights it
  // replaces unless its buffer waits for something later. With three chunks or more it does: for a projection of rows
  // that a turn after that read's own wrote.
  const bool apart = commandChunks_ > 2;
  const uint32_t width = half.inputs / half.segments;
  for (uint32_t program = 0; program < kPrograms; ++program) {
    const Part part = partOf(half.columns[layer], program);
    for (const QuantizedSegment &source : half.layers[layer].blocks().segments) {
      const uint32_t first = std::max(part.first, source.columnOffset),
                     end = std::min(part.first + part.channels, source.columnOffset + source.outputSize);
      if (first >= end) continue;
      const uint32_t rows = end - first;
      for (uint32_t s = 0; s < half.segments; ++s) {
        const ane::Surface &to = half.memory.weights[program][layer & 1][s];
        const metal::MetalBuffer output =
            backend_.view(to.buffer, uint64_t{first - part.first} * to.strideBytes, uint64_t{rows} * to.strideBytes);
        const AneMixerWeightParams params{
            source.isFloat() ? half.inputs : half.inputs / 32,  first - source.columnOffset, s * width, width,
            to.strideBytes / uint32_t{sizeof(_Float16)}, rows,                          half.factors[layer]};
        if (source.isFloat()) {
          graph.add(source.formatId == QuantizedSegment::kFloat32 ? "ane_mixer_weights_f32" : "ane_mixer_weights_bf16",
                    {source.plane0, output}, params, {width / 32, rows, 1}, {32, 1, 1});
          if (apart) graph.apart();
          continue;
        }
        graph.add("ane_mixer_weights_gguf", {source.plane0, source.plane1Slot(), source.meta, output}, params,
                  {(rows + ANE_FFN_WEIGHT_ROWS - 1) / ANE_FFN_WEIGHT_ROWS, width / ANE_FFN_ROTATION_UNIT, 1},
                  {ANE_FFN_WEIGHT_THREADS, 1, 1});
        graph.specialize({{ANE_FFN_CONSTANT_FORMAT, source.kernelFormat()}});
        if (apart) graph.apart();
      }
    }
  }
}

void AneMixers::hand(metal::CommandGraph &graph, uint32_t layer, uint32_t chunk, const metal::MetalBuffer &normalized,
                     uint32_t rows, Side side) {
  Half &half = sides_[size_t(side)];
  if (layer >= half.layers.size() || handed(chunk, side))
    throw std::logic_error("ANE mixers split hands over a chunk's rows before it took its last");
  requireBytes(normalized, uint64_t{rows} * half.inputs * sizeof(uint16_t), "ANE mixers input");
  // Into the set of the layer before the last, which every chunk has taken once the first hands this one over.
  const bool stages = !half.staged || half.staged->layer != layer;
  if (stages) {
    addWeights(graph, half, layer);
    if (side == Side::Input) ++layersAdded_;
  }
  const uint32_t tiles = (rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  graph.add("ane_mixer_peaks_bf16", {normalized, half.memory.scales[chunk]},
            AneMixerRowsParams{half.inputs, rows, half.inputs, 0, 1.0f}, {rows, 1, 1}, {32, 1, 1});
  const uint32_t width = half.inputs / half.segments;
  for (uint32_t s = 0; s < half.segments; ++s) {
    const ane::Surface &to = half.memory.inputs[chunk][s];
    graph.add("ane_mixer_pack", {normalized, half.memory.scales[chunk], to.buffer},
              AneMixerRowsParams{half.inputs, rows, to.strideBytes / uint32_t{sizeof(_Float16)}, s * width, 1.0f},
              {width / ANE_FFN_TILE, tiles, 1}, {ANE_FFN_TILE, 1, 1});
  }
  Pending &pending = half.pending[chunk].emplace(Pending{layer, rows, {}});
  const uint32_t copy = layer % half.copies, firstLane = half.firstLane + chunk * kPrograms;
  // Nothing of this chunk's work waits for weights that another staged apart, so its hand-over does.
  if (!stages) graph.wait(handoff_->event(half.staged->lane), half.staged->ready);
  for (uint32_t program = 0; program < kPrograms; ++program) {
    const uint32_t lane = firstLane + program;
    const Function &called = function(half, program, partOf(half.columns[layer], program).channels, rows, copy);
    const uint64_t ready = handoff_->next(lane);
    if (stages && !program) half.staged = Staged{layer, lane, ready};
    graph.signal(handoff_->event(lane), ready);
    pending.done[program] = handoff_->next(lane);
    // The inputs' jobs alone count a command's rows, once a layer.
    jobs_.push_back({programs_[half.firstProgram + called.loaded].get(), called.bindings[layer & 1][chunk],
                     lane, side == Side::Input ? called.rows / kPrograms : 0, ready, pending.done[program]});
  }
}

const Projection *AneMixers::rest(uint32_t chunk, Side side) const {
  const Half &half = sides_[size_t(side)];
  const std::optional<Pending> &pending = half.pending.at(chunk);
  if (!pending) throw std::logic_error("ANE mixers split has no rest of rows it did not hand over");
  const std::optional<Projection> &rest = half.rest[pending->layer];
  return rest ? &*rest : nullptr;
}

void AneMixers::take(metal::CommandGraph &graph, uint32_t chunk, const metal::MetalBuffer &projected, Side side,
                     const metal::MetalBuffer &residual) {
  Half &half = sides_[size_t(side)];
  const std::optional<Pending> pending = std::exchange(half.pending.at(chunk), std::nullopt);
  if (!pending) throw std::logic_error("ANE mixers split takes rows it did not hand over");
  const Projection &projection = half.layers[pending->layer];
  const uint64_t bytes = uint64_t{pending->rows} * projection.outputSize * sizeof(uint16_t);
  requireBytes(projected, bytes, "ANE mixers output");
  if (residual) requireBytes(residual, bytes, "ANE mixers residual");
  for (uint32_t program = 0; program < kPrograms; ++program)
    graph.wait(handoff_->event(half.firstLane + chunk * kPrograms + program), pending->done[program]);
  const uint32_t tiles = (pending->rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  for (uint32_t program = 0; program < kPrograms; ++program) {
    const Part part = partOf(half.columns[pending->layer], program);
    const ane::Surface &from = half.memory.outputs[program][chunk];
    graph.add(residual ? "ane_mixer_join_residual" : "ane_mixer_join",
              {from.buffer, half.memory.scales[chunk], projected, status_, residual ? residual : projected},
              AneMixerRowsParams{projection.outputSize, pending->rows, from.strideBytes / uint32_t{sizeof(_Float16)},
                                 part.first, 1.0f / half.factors[pending->layer]},
              {part.channels / ANE_FFN_TILE, tiles, 1}, {ANE_FFN_TILE, 1, 1});
  }
}

double AneMixers::verify(const Linear &linear, const metal::MetalBuffer &normalized,
                         const metal::MetalBuffer &projected, const LinearScratch &scratch, Side side) {
  Half &half = sides_[size_t(side)];
  if (retired()) throw std::runtime_error("ANE mixers split stopped (" + reason() + ")");
  auto *const inputs = static_cast<uint16_t *>(normalized.contents());
  auto *const outputs = static_cast<uint16_t *>(projected.contents());
  if (!inputs || !outputs) throw std::invalid_argument("ANE mixers check uses rows the CPU cannot");
  // The same values each time, of a normalized row's magnitude.
  std::mt19937 random(20261226);
  std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
  for (uint64_t i = 0; i < uint64_t{kChunkRows} * half.inputs; ++i)
    inputs[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(uniform(random)) >> 16);
  double worst = 0.0;
  std::vector<uint32_t> widths;
  // A layer of each width, on every chunk's surfaces at every function's rows.
  for (uint32_t layer = 0; layer < half.layers.size(); ++layer) {
    const Projection &projection = half.layers[layer];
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
          const metal::MetalBuffer &output = half.memory.outputs[program][chunk].buffer;
          std::fill_n(static_cast<uint16_t *>(output.contents()), output.sizeBytes() / sizeof(uint16_t), kHalfNaN);
        }
        std::fill_n(outputs, uint64_t{rows} * projection.outputSize, kBfloatNaN);
        static_cast<void>(begin(rows));
        metal::CommandGraph graph;
        hand(graph, layer, chunk, normalized, rows, side);
        if (const Projection *const part = rest(chunk, side))
          linear.addProjection(graph, normalized, *part, projected, rows, scratch);
        take(graph, chunk, projected, side);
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

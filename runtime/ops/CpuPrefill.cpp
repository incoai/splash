#include "ops/CpuPrefill.hpp"

#include "AwakeClock.hpp"
#include "StderrLine.hpp"
#include "metal/abi/QuantFormat.h"
#include "ops/KernelCalibration.hpp"
#include "ops/RowCopy.hpp"

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace splash::ops {
namespace {

// The rows of a unit product that reads the weights back: one register tile's.
constexpr uint32_t kUnitRows = 32;
// Products that keep the GPU waiting this long, so many in a row, stop the
// split: one of a whole chunk takes about 12 ms on an M3 Pro. One alone does
// not: a Mac short of memory reads a layer's weights back from swap once, and a
// start on one stopped the split so before its first request.
constexpr auto kSlowProduct = std::chrono::milliseconds(500);
constexpr uint32_t kSlowProducts = 8;

struct Product final {
  uint32_t rows = 0, inputs = 0, outputs = 0;
};

BNNSNDArrayDescriptor matrix(void *data, size_t rows, size_t columns) {
  BNNSNDArrayDescriptor descriptor{};
  descriptor.layout = BNNSDataLayoutRowMajorMatrix;
  descriptor.size[0] = columns;
  descriptor.size[1] = rows;
  descriptor.data = data;
  descriptor.data_type = BNNSDataTypeFloat16;
  descriptor.data_scale = 1.0F;
  return descriptor;
}

// y [rows x outputs] = x [rows x inputs] w [inputs x outputs] on the calling thread.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
bool multiply(_Float16 *x, _Float16 *w, _Float16 *y, Product p) {
  const BNNSNDArrayDescriptor a = matrix(x, p.rows, p.inputs), b = matrix(w, p.inputs, p.outputs),
                              c = matrix(y, p.rows, p.outputs);
  BNNSFilterParameters parameters{};
  parameters.n_threads = 1;
  const ssize_t bytes = BNNSMatMulWorkspaceSize(false, false, 1.0F, &a, &b, &c, &parameters);
  if (bytes < 0) return false;
  std::vector<uint8_t> workspace(static_cast<size_t>(bytes));
  return BNNSMatMul(false, false, 1.0F, &a, &b, &c, workspace.empty() ? nullptr : workspace.data(), &parameters) == 0;
}

void multiply(const float *x, const float *w, float *y, Product p) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, int(p.rows), int(p.outputs), int(p.inputs), 1.0F, x,
              int(p.inputs), w, int(p.outputs), 0.0F, y, int(p.outputs));
}
#pragma clang diagnostic pop

// The CPU's columns of `outputs` at `share`, whole tiles of them.
uint32_t shareColumns(uint32_t outputs, double share) noexcept {
  const uint32_t tiles = outputs / QUANT_TILE_ROWS;
  return std::clamp<uint32_t>(uint32_t(std::lround(share * tiles)), 1, tiles - 1) * QUANT_TILE_ROWS;
}

float widen(uint16_t bf16) { return std::bit_cast<float>(uint32_t{bf16} << 16); }

uint32_t workersFor(uint32_t cores) {
  const char *text = std::getenv("SPLASH_CPU_PREFILL_WORKERS");
  const long asked = text ? std::strtol(text, nullptr, 10) : 1;
  return static_cast<uint32_t>(std::clamp<long>(asked, 1, std::max(cores, 1U)));
}

} // namespace

struct CpuPrefill::Layer final {
  // The GPU's part: the leading columns, over the layer's own planes.
  Projection leading;
  uint32_t inputs = 0, outputs = 0, share = 0;
};

// What the host steps touch, which outlives the split (EventStep: a step may
// run after its command was given up).
struct CpuPrefill::State final {
  // Of each layer, FP16 [inputs x share]: the trailing columns' weights.
  std::vector<std::vector<_Float16>> weights;
  std::vector<_Float16> x, y;
  uint32_t workers = 1;
  std::atomic<uint32_t> slow{0};   // the products over kSlowProduct since the last that was not
  std::atomic<bool> retired{false}, fail{false};
  mutable std::mutex mutex;
  std::string reason;
  Served served;

  void retire(std::string why) {
    std::lock_guard lock(mutex);
    if (retired.exchange(true)) return;
    logWarning("CPU prefill split stopped (", why, "); the GPU runs the prefill alone until the engine restarts.");
    reason = std::move(why);
  }

  // The rows of [first, first + count) in FP16; false for a product that
  // failed or a value that is not finite.
  bool half(const std::vector<_Float16> &w, const uint16_t *input, float *output, Product p, uint32_t first,
            uint32_t count) {
    _Float16 *const xs = x.data() + uint64_t{first} * p.inputs, *const ys = y.data() + uint64_t{first} * p.outputs;
    const uint16_t *const in = input + uint64_t{first} * p.inputs;
    float *const out = output + uint64_t{first} * p.outputs;
    const uint64_t inputs = uint64_t{count} * p.inputs, outputs = uint64_t{count} * p.outputs;
    for (uint64_t i = 0; i < inputs; ++i) xs[i] = static_cast<_Float16>(widen(in[i]));
    if (!multiply(xs, const_cast<_Float16 *>(w.data()), ys, {count, p.inputs, p.outputs})) return false;
    // An infinity or a NaN keeps every exponent bit; so does the largest of them all.
    uint16_t most = 0;
    for (uint64_t i = 0; i < outputs; ++i) {
      most = std::max<uint16_t>(most, std::bit_cast<uint16_t>(ys[i]) & 0x7fff);
      out[i] = static_cast<float>(ys[i]);
    }
    return most < 0x7c00;
  }

  void run(uint32_t layer, const uint16_t *input, float *output, Product p) {
    const auto start = AwakeClock::now();
    const std::vector<_Float16> &w = weights[layer];
    std::atomic<bool> ok = !fail.exchange(false);
    if (ok) {
      const uint32_t parts = std::min(workers, p.rows);
      const auto part = [&](size_t at) {
        const auto first = uint32_t(uint64_t{p.rows} * at / parts), end = uint32_t(uint64_t{p.rows} * (at + 1) / parts);
        if (!half(w, input, output, p, first, end - first)) ok = false;
      };
      if (parts == 1) {
        part(0);
      } else {
        // The host step's thread is user-interactive, which the scheduler gives the performance cores first.
        const auto *const work = &part;
        dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t at) { (*work)(at); });
      }
    }
    if (!ok) {
      const std::vector<float> wide(w.begin(), w.end());
      std::vector<float> values(uint64_t{p.rows} * p.inputs);
      std::ranges::transform(std::span(input, values.size()), values.begin(), widen);
      multiply(values.data(), wide.data(), output, p);
      retire("a product failed or was not finite in FP16");
    }
    const auto took = AwakeClock::now() - start;
    slow = took > kSlowProduct ? slow + 1 : 0;
    if (slow >= kSlowProducts) retire("its products took too long");
    std::lock_guard lock(mutex);
    ++served.products;
    served.repeated += !ok;
    served.milliseconds += std::chrono::duration<double, std::milli>(took).count();
  }
};

uint32_t CpuPrefill::performanceCores() noexcept {
  uint32_t cores = 0;
  size_t size = sizeof cores;
  return sysctlbyname("hw.perflevel0.logicalcpu", &cores, &size, nullptr, 0) == 0 ? cores : 0;
}

const char *CpuPrefill::unsupported(std::span<const Projection *const> layers) noexcept {
  if (layers.empty()) return "the CPU's share of the prefill has no attention projections";
  for (const Projection *projection : layers) {
    if (projection->lora) return "the CPU's share of the prefill does not apply LoRA updates";
    if (projection->rotation || projection->isTrellis()) return "the CPU's share of the prefill needs unrotated weights";
    if (projection->outputSize != projection->blocks().segments.back().columnOffset +
                                      projection->blocks().segments.back().outputSize)
      return "the CPU's share of the prefill needs projections without padding columns";
  }
  return nullptr;
}

double CpuPrefill::shareFor(double asked, std::span<const Projection *const> layers,
                            const DeviceCapabilities &device) noexcept {
  if (asked != kAuto) return asked;
  const bool measured = device.gpuClass() == GpuClass::Apple9 && device.plannedGpuCores() == kApple9ProCores;
  return measured && performanceCores() && !unsupported(layers) ? kShare : 0.0;
}

uint64_t CpuPrefill::plannedBytes(std::span<const Projection *const> layers, double share) noexcept {
  if (!(share > 0.0) || unsupported(layers)) return 0;
  uint64_t weights = 0, inputs = 0, most = 0;
  for (const Projection *projection : layers) {
    const uint64_t columns = shareColumns(projection->outputSize, share);
    weights += columns * projection->inputSize * sizeof(_Float16);
    inputs = std::max<uint64_t>(inputs, projection->inputSize);
    most = std::max(most, columns);
  }
  // The rows it reads, in BF16 and FP16, and those it writes, in FP32 and FP16.
  return weights + uint64_t{kMaximumRows} * (inputs * (sizeof(uint16_t) + sizeof(_Float16)) +
                                             most * (sizeof(float) + sizeof(_Float16)));
}

CpuPrefill::CpuPrefill(metal::MetalBackend &backend, const Linear &decode, std::span<const Projection *const> layers,
                       double share)
    : state_(std::make_shared<State>()) {
  if (const char *why = unsupported(layers)) throw std::invalid_argument(why);
  if (!(share > 0.0 && share <= kMostShare)) throw std::invalid_argument("the CPU's share of the prefill is out of range");
  const uint32_t cores = performanceCores();
  if (!cores) throw std::invalid_argument("this Mac names no performance cores for the CPU's share of the prefill");
  state_->workers = workersFor(cores);

  uint32_t mostInputs = 0, mostShare = 0;
  for (const Projection *projection : layers) {
    Layer &layer = layers_.emplace_back();
    layer.inputs = projection->inputSize;
    layer.outputs = projection->outputSize;
    layer.share = shareColumns(layer.outputs, share);
    // The leading columns' segments, the last of them cut: a segment's planes hold its rows' tiles in order.
    BlockWeights kept;
    for (QuantizedSegment segment : projection->blocks().segments) {
      const uint32_t end = layer.outputs - layer.share;
      if (segment.columnOffset >= end) break;
      segment.outputSize = std::min(segment.outputSize, end - segment.columnOffset);
      kept.segments.push_back(std::move(segment));
    }
    layer.leading = Projection(layer.outputs, layer.inputs, std::move(kept));
    mostInputs = std::max(mostInputs, layer.inputs);
    mostShare = std::max(mostShare, layer.share);
  }

  // The weights: unit rows through each projection's own FP32 kernels give rows [inputs][outputs].
  metal::MetalBuffer unit = backend.allocateBuffer(uint64_t{mostInputs} * mostInputs * sizeof(uint16_t),
                                                   metal::BufferStorage::Shared, "cpu prefill unit rows");
  std::memset(unit.contents(), 0, unit.sizeBytes());
  for (size_t at = 0; at < layers.size(); ++at) {
    Projection wide = *layers[at];
    wide.destination = FloatOutput::Float32;
    Layer &layer = layers_[at];
    if (layer.inputs != mostInputs || layer.inputs % kUnitRows)
      throw std::invalid_argument("the CPU's share of the prefill needs projections of one input size");
    auto *const ones = static_cast<uint16_t *>(unit.contents());
    for (uint32_t row = 0; row < layer.inputs; ++row) ones[uint64_t{row} * layer.inputs + row] = 0x3f80;
    const LinearScratchSize size = decode.scratchSize(wide.shape(), kUnitRows);
    const auto scratch = [&](uint64_t bytes) {
      metal::MetalBuffer buffer;
      if (bytes) {
        buffer = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "cpu prefill unit scratch");
        std::memset(buffer.contents(), 0, bytes);
      }
      return buffer;
    };
    const LinearScratch workspace{.input = scratch(size.input), .sums = scratch(size.sums),
                                  .partials = scratch(size.partials), .counters = scratch(size.counters)};
    const uint64_t rowBytes = uint64_t{layer.outputs} * sizeof(float);
    const metal::MetalBuffer values = backend.allocateBuffer(
        uint64_t{layer.inputs} * rowBytes, metal::BufferStorage::Shared, "cpu prefill unit products");
    metal::CommandGraph graph;
    const uint64_t inputBytes = uint64_t{kUnitRows} * layer.inputs * sizeof(uint16_t);
    for (uint32_t row = 0; row < layer.inputs; row += kUnitRows)
      decode.addProjection(graph, backend.view(unit, uint64_t{row} * layer.inputs * sizeof(uint16_t), inputBytes), wide,
                           backend.view(values, row * rowBytes, kUnitRows * rowBytes), kUnitRows, workspace);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    std::vector<_Float16> &weights = state_->weights.emplace_back(uint64_t{layer.inputs} * layer.share);
    const auto *const products = static_cast<const float *>(values.contents());
    for (uint32_t row = 0; row < layer.inputs; ++row)
      for (uint32_t column = 0; column < layer.share; ++column)
        weights[uint64_t{row} * layer.share + column] = static_cast<_Float16>(
            products[uint64_t{row} * layer.outputs + (layer.outputs - layer.share) + column]);
    if (!std::ranges::all_of(weights, [](_Float16 value) { return std::isfinite(float(value)); }))
      throw std::invalid_argument("the CPU's share of the prefill has weights past FP16");
    bytes_ += weights.size() * sizeof(_Float16);
  }

  input_ = backend.allocateBuffer(uint64_t{kMaximumRows} * mostInputs * sizeof(uint16_t), metal::BufferStorage::Shared,
                                  "cpu prefill input");
  output_ = backend.allocateBuffer(uint64_t{kMaximumRows} * mostShare * sizeof(float), metal::BufferStorage::Shared,
                                   "cpu prefill output");
  state_->x.resize(uint64_t{kMaximumRows} * mostInputs);
  state_->y.resize(uint64_t{kMaximumRows} * mostShare);
  bytes_ += input_.sizeBytes() + output_.sizeBytes() + (state_->x.size() + state_->y.size()) * sizeof(_Float16);
}

CpuPrefill::~CpuPrefill() = default;

bool CpuPrefill::takes(uint32_t rows) const noexcept {
  return rows >= kMinimumRows && rows <= kMaximumRows && !state_->retired;
}

void CpuPrefill::add(metal::CommandGraph &graph, const Linear &linear, uint32_t index, metal::MetalBuffer input,
                     metal::MetalBuffer output, uint32_t rows, LinearScratch scratch) {
  const Layer &layer = layers_.at(index);
  const uint32_t width = layer.inputs, share = layer.share, columns = layer.outputs;
  if (!rows || rows > kMaximumRows) throw std::invalid_argument("the CPU's share of the prefill takes no chunk of these rows");
  RowCopy::add(graph, input, {0, width, 0}, input_, {0, width, 0}, rows, width);
  graph.host([state = state_, index, from = input_, to = output_, product = Product{rows, width, share}] {
               state->run(index, static_cast<const uint16_t *>(from.contents()), static_cast<float *>(to.contents()),
                          product);
             },
             {}, metal::HostStepGpu::Idle, {},
             [&] { linear.addProjection(graph, input, layer.leading, output, rows, std::move(scratch)); }, {output_});
  RowCopy::add(graph, output_, {0, share, 0, FloatOutput::Float32}, output, {0, columns, columns - share}, rows, share);
}

CpuPrefill::Served CpuPrefill::served() const {
  std::lock_guard lock(state_->mutex);
  return state_->served;
}

bool CpuPrefill::retired() const noexcept { return state_->retired; }

std::string CpuPrefill::reason() const {
  std::lock_guard lock(state_->mutex);
  return state_->reason;
}

void CpuPrefill::failNext() noexcept { state_->fail = true; }

} // namespace splash::ops

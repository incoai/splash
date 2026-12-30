#include "ops/AneFfnMeasurement.hpp"

#include "AwakeClock.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops::ane_ffn {
namespace {

// Each command takes all but the last, which gives the one before it weights to stage.
constexpr uint32_t kSampledLayers = 5;
constexpr uint32_t kRuns = 3;

double median(const std::function<double()> &run) {
  std::array<double, kRuns> runs{};
  for (double &milliseconds : runs) milliseconds = run();
  std::ranges::nth_element(runs, runs.begin() + kRuns / 2);
  return runs[kRuns / 2];
}

} // namespace

Measurement::Measurement(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
                         const PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden,
                         std::function<bool()> interrupted, uint32_t cpuUnits, std::vector<metal::MetalBuffer> loan,
                         uint32_t mostAneUnits, uint32_t prefillRows)
    : backend_(backend), layers_(layers), ffn_(ffn), hidden_(hidden), interrupted_(std::move(interrupted)),
      linear_(linear), cpuUnits_(cpuUnits), loan_(std::move(loan)),
      mostAneUnits_(mostAneUnits), prefillRows_(prefillRows) {
  if (const char *reason = AneFfn::unsupported(layers)) throw std::invalid_argument(reason);
  if (cpuUnits_ >= AneFfn::units(layers)) throw std::invalid_argument("the CPU's FFN share leaves the Neural Engine none");
  if (layers.size() < 2) throw std::invalid_argument("ANE FFN split timed on fewer than two layers");
  if (!prefillRows_ || prefillRows_ > AneFfn::kMaximumRows)
    throw std::invalid_argument("ANE FFN prefill warmup row count is out of range");
  // Timing depends on the values only in their being finite.
  AneFfn::fillNormalized(ffn_.normalized);
  for (const metal::MetalBuffer &buffer : hidden_)
    if (void *data = buffer.contents()) std::memset(data, 0, buffer.sizeBytes());
}

// Milliseconds a layer over `count` layers, the median of kRuns. With `split`, the GPU's FFN runs before each split
// layer in place of a prefill's mixer, and `standIn`, its time alone, is taken away.
double Measurement::layer(std::span<const SwiGluProjections> layers, uint32_t count, uint32_t rows, AneFfn *split,
                          std::optional<double> standIn) {
  if (!count || count >= layers.size()) throw std::invalid_argument("ANE FFN layers timed without one to stage");
  const auto command = [&] {
    metal::CommandGraph graph;
    if (split && !split->begin(split->steps_))
      throw std::runtime_error("ANE FFN split stopped (" + split->reason() + ")");
    for (uint32_t index = 0; index < count; ++index) {
      if (split) {
        linear_.addSwiGlu(graph, layers[index], ffn_, hidden_[0], hidden_[1], rows);
        split->add(graph, index, ffn_, hidden_[1], hidden_[0], rows);
        split->join(graph);
      } else {
        linear_.addSwiGlu(graph, layers[index], ffn_, hidden_[1], hidden_[0], rows);
      }
    }
    const auto start = AwakeClock::now();
    if (split) {
      static_cast<void>(split->commit(graph, {}).wait());
      const std::optional<ane::Handoff::Ran> ran = split->completed();
      if (!ran)
        throw ane::Refused("ANE FFN split of " + std::to_string(rows) + " rows failed (" + split->reason() + ")");
      if (!standIn) return std::chrono::duration<double, std::milli>(ran->total).count() / count;
    } else {
      static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
    }
    return millisecondsSince(start) / count;
  };
  return usable(median(command) - standIn.value_or(0.0));
}

// The difference of a command of all but the last layer and one of the first cancels a command's fixed costs.
double Measurement::gpuPart(std::span<const SwiGluProjections> layers, AneFfn &split) {
  for (const AneFfn::StepRows &step : split.memory_.steps)
    std::memset(step.partial.buffer.contents(), 0, step.partial.buffer.sizeBytes());
  for (const AneFfn::CpuRows &step : split.memory_.cpuSteps)
    std::memset(step.partial.contents(), 0, step.partial.sizeBytes());
  const auto command = [&](uint32_t count) {
    return median([&] {
      metal::CommandGraph graph;
      if (!split.begin(split.steps_)) throw std::runtime_error("ANE FFN split stopped (" + split.reason() + ")");
      for (uint32_t index = 0; index < count; ++index) {
        split.encode(graph, index, ffn_, hidden_[index & 1], hidden_[(index & 1) ^ 1], AneFfn::kMaximumRows,
                     AneFfn::Parts::Gpu);
        split.join(graph);
      }
      const auto start = AwakeClock::now();
      static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
      return millisecondsSince(start);
    });
  };
  const auto count = static_cast<uint32_t>(layers.size() - 1);
  return usable((command(count) - command(1)) / (count - 1));
}

std::vector<SwiGluProjections> Measurement::sampled() const {
  // A model of fewer layers times some twice.
  std::vector<SwiGluProjections> layers;
  for (uint32_t index = 0; index < kSampledLayers; ++index)
    layers.push_back(layers_[index * (layers_.size() - 1) / (kSampledLayers - 1)]);
  return layers;
}

Readers Measurement::readers(std::span<const SwiGluProjections> layers, std::unique_ptr<AneFfn> &split) {
  constexpr uint32_t kRows = AneFfn::kMaximumRows, kCount = kSampledLayers - 1;
  return {[this, layers, &split](uint32_t aneUnits, bool half) {
            // No two splits are held at once.
            split.reset();
            split.reset(new AneFfn(backend_, linear_, layers, {aneUnits, 0, cpuUnits_}, interrupted_,
                                   {half ? std::vector{kRows / 2, kRows} : std::vector{kRows}, {}}, std::nullopt,
                                   AneFfn::End::Residual, loan_));
          },
          [this, layers, &split] { return gpuPart(layers, *split); },
          [this, layers](uint32_t rows) { return layer(layers, kCount, rows); },
          [this, layers, &split](uint32_t rows, double standIn) {
            return layer(layers, kCount, rows, split.get(), standIn);
          },
          [this, layers, &split](uint32_t rows) { return layer(layers, kCount, rows, split.get(), std::nullopt); }};
}

Timings Measurement::timeWithin(uint32_t most) {
  const std::vector<SwiGluProjections> layers = sampled();
  std::unique_ptr<AneFfn> split;
  const uint32_t units = AneFfn::units(layers_);
  Timings timings = ane_ffn::time(units, AneFfn::kMaximumRows, readers(layers, split),
                                  std::min({most, AneFfn::limitedUnits(units), units - cpuUnits_,
                                            mostAneUnits_ ? mostAneUnits_ : units}));
  timings.prefillRows = prefillRows_;
  timings.prefillGpuAlone = prefillRows_ == AneFfn::kMaximumRows
                                ? timings.gpuAlone
                                : layer(layers, kSampledLayers - 1, prefillRows_);
  return timings;
}

Timing Measurement::time(uint32_t aneUnits) {
  const std::vector<SwiGluProjections> layers = sampled();
  std::unique_ptr<AneFfn> split;
  return ane_ffn::time(aneUnits, AneFfn::units(layers_), AneFfn::kMaximumRows, readers(layers, split));
}

// Over the layers time() timed, so that the splits calibration compares are timed where it fitted them.
ChunkTimings Measurement::chunks(AneFfn::Shares shares) {
  const std::vector<SwiGluProjections> layers = sampled();
  const std::array<std::vector<uint32_t>, 2> functionRows = AneFfn::programRows(shares);
  const std::vector<uint32_t> &rows = functionRows[static_cast<size_t>(AneFfn::Steps::One)];
  if (rows.empty()) throw std::invalid_argument("ANE FFN chunks timed of a split without one step's share");
  AneFfn split(backend_, linear_, layers, shares, interrupted_, functionRows, std::nullopt, AneFfn::End::Residual, loan_);
  constexpr uint32_t kCount = kSampledLayers - 1;
  const auto gpu = [&](uint32_t chunk) { return ChunkTimings::Gpu{chunk, layer(layers, kCount, chunk)}; };
  const ChunkTimings::Gpu low = gpu(AneFfn::kMinimumRows), high = gpu(AneFfn::kMaximumRows);
  const ChunkTimings::Gpu prefill = prefillRows_ == AneFfn::kMaximumRows ? high
                                    : prefillRows_ == AneFfn::kMinimumRows ? low
                                                                           : gpu(prefillRows_);
  ChunkTimings timings{{low, high}, {}, prefill};
  const Line alone = gpuAlone(timings.gpu);
  for (size_t function = rows.size(); function-- > 0;)
    timings.functions.push_back({function ? rows[function - 1] + 1 : rows.front(), rows[function],
                                 layer(layers, kCount, rows[function], &split, alone(rows[function]))});
  return timings;
}

} // namespace splash::ops::ane_ffn

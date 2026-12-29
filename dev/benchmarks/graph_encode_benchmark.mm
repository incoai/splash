// Times the host side of a command without model weights: building a
// CommandGraph whose dispatches each bind k buffers and one parameter struct,
// submitCommandAsync up to its return (validation, encoding and commit), and
// the graph's destruction, for the binding counts production dispatches use.
// Every dispatch runs one no-op kernel, so GPU time stays out of the
// measurement. Each dispatch's buffers are a braced list, as production call
// sites write them, and its pipeline name is longer than a std::string holds
// inline, as production names are.
//
// It also times DecodeArena::batchSlice, copied out as its callers do, over
// every non-empty tensor and lane count of the decode arena of a Qwen3.8-27B
// target and a two-layer DFlash draft.
//
// Each figure is the median over --repeat graphs, after untimed warm-up
// graphs, in nanoseconds per dispatch (per call for batchSlice).
//
// usage: graph-encode-benchmark METALLIB [--dispatches N] [--repeat N]
// METALLIB is build/engine-tests/metal-backend.metallib, which holds the
// no-op kernel.
#include "Sweep.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/DFlashDraft.hpp"
#include "model/Qwen3_8.hpp"
#include "model/RuntimeArenas.hpp"
#include "ops/ExecutionPlans.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace splash;
using Clock = std::chrono::steady_clock;
using metal::CommandGraph;
using metal::MetalBuffer;

constexpr const char *kPipeline = "graph_encode_benchmark_noop_dispatch";
constexpr metal::DispatchSize kGroups{1, 1, 1};
constexpr uint32_t kWarmupGraphs = 3;
// The binding counts timed: the common projection and norm shapes, a sparse
// attention split's 18, and 20, the most a dispatch keeps inline: one more
// than the widest production dispatch binds, the 19 of the message gates'
// tiles in slices (message_gate_apply_*_m8_split).
using BindingCounts = std::index_sequence<3, 6, 9, 12, 18, metal::kInlineBufferBindings>;

// A production-sized parameter struct.
struct Params {
  std::array<uint32_t, 16> values{};
};

using Buffers = std::array<MetalBuffer, metal::kInlineBufferBindings>;

template <size_t... Index>
void addDispatches(CommandGraph &graph, const Buffers &buffers, uint32_t dispatches, std::index_sequence<Index...>) {
  Params params;
  for (uint32_t dispatch = 0; dispatch < dispatches; ++dispatch) {
    params.values[0] = dispatch;
    graph.add(kPipeline, {buffers[Index]...}, params, kGroups);
  }
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

double nanoseconds(Clock::duration duration) {
  return std::chrono::duration<double, std::nano>(duration).count();
}

struct GraphFigures {
  double build = 0, submit = 0, destroy = 0;
};

template <size_t Bindings>
GraphFigures timeGraphs(metal::MetalBackend &backend, const Buffers &buffers, uint32_t dispatches, uint32_t repeat) {
  std::vector<double> build, submit, destroy;
  for (uint32_t graphIndex = 0; graphIndex < kWarmupGraphs + repeat; ++graphIndex) {
    const Clock::time_point start = Clock::now();
    // Sized as the runtime sizes a graph at a site it built before.
    auto graph = std::make_unique<CommandGraph>(dispatches);
    addDispatches(*graph, buffers, dispatches, std::make_index_sequence<Bindings>{});
    const Clock::time_point built = Clock::now();
    metal::CommandTicket ticket = backend.submitCommandAsync(graph->dispatches());
    const Clock::time_point submitted = Clock::now();
    static_cast<void>(ticket.wait());
    const Clock::time_point released = Clock::now();
    graph.reset();
    const Clock::time_point destroyed = Clock::now();
    if (graphIndex < kWarmupGraphs)
      continue;
    build.push_back(nanoseconds(built - start) / dispatches);
    submit.push_back(nanoseconds(submitted - built) / dispatches);
    destroy.push_back(nanoseconds(destroyed - released) / dispatches);
  }
  return {median(build), median(submit), median(destroy)};
}

template <size_t... Bindings>
void printGraphs(metal::MetalBackend &backend, const Buffers &buffers, uint32_t dispatches, uint32_t repeat,
                 std::index_sequence<Bindings...>) {
  const auto print = [](size_t bindings, const GraphFigures &figures) {
    std::cout << std::setw(8) << bindings << std::setw(10) << figures.build << std::setw(10) << figures.submit
              << std::setw(10) << figures.destroy << std::setw(10)
              << figures.build + figures.submit + figures.destroy << '\n';
  };
  (print(Bindings, timeGraphs<Bindings>(backend, buffers, dispatches, repeat)), ...);
}

model::RuntimeGeometry qwen27bGeometry() {
  constexpr std::array<uint32_t, 2> captured{1, 3};
  const model::Qwen3_8Layout layout;
  model::RuntimeGeometry geometry;
  geometry.target = model::QwenTargetGeometry(layout, captured);
  geometry.target.kvLayout = layout.kvLayout();
  geometry.draft = model::draftLayout(layout.hiddenSize, layout.vocabularySize, 2, 1024, 10'000'000.0F, captured,
                                      {}, layout.rmsEpsilon);
  return geometry;
}

double timeBatchSlices(metal::MetalBackend &backend, uint32_t repeat) {
  const ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::On);
  const model::RuntimeGeometry geometry = qwen27bGeometry();
  const model::DecodeArena arena(backend, geometry, operators);
  std::vector<std::pair<model::DecodeTensor, uint32_t>> slices;
  for (uint32_t tensor = 0; tensor < model::decodeTensorCount; ++tensor) {
    const auto decodeTensor = static_cast<model::DecodeTensor>(tensor);
    if (!arena.batchSlice(decodeTensor, 1))
      continue;
    for (uint32_t width = 1; width <= arena.lanes(decodeTensor); ++width)
      slices.emplace_back(decodeTensor, width);
  }
  constexpr uint32_t kRounds = 100;
  std::vector<double> perCall;
  for (uint32_t round = 0; round < kWarmupGraphs + repeat; ++round) {
    const Clock::time_point start = Clock::now();
    for (uint32_t pass = 0; pass < kRounds; ++pass) {
      for (const auto &[tensor, width] : slices) {
        MetalBuffer slice = arena.batchSlice(tensor, width);
        asm volatile("" : : "r"(&slice) : "memory");
      }
    }
    if (round >= kWarmupGraphs)
      perCall.push_back(nanoseconds(Clock::now() - start) / (double(kRounds) * slices.size()));
  }
  return median(perCall);
}

} // namespace

int main(int argc, const char *argv[]) {
  try {
    if (argc < 2) {
      std::cerr << "usage: graph-encode-benchmark METALLIB [--dispatches N] [--repeat N]\n";
      return 64;
    }
    uint32_t dispatches = 1000, repeat = 25;
    for (int index = 2; index < argc; ++index) {
      const std::string_view option(argv[index]);
      if (index + 1 >= argc)
        throw std::invalid_argument(std::string(option) + " needs a value");
      if (option == "--dispatches")
        dispatches = benchmark::parseCount(argv[++index], 1, UINT32_MAX, option);
      else if (option == "--repeat")
        repeat = benchmark::parseCount(argv[++index], 1, UINT32_MAX, option);
      else
        throw std::invalid_argument("unknown option " + std::string(option));
    }
    metal::MetalBackend backend(argv[1]);
    Buffers buffers;
    for (MetalBuffer &buffer : buffers)
      buffer = backend.allocateBuffer(256, metal::BufferStorage::Shared, "graph-encode-benchmark");

    std::cout << std::fixed << std::setprecision(1) << dispatches << " dispatches a graph, median of "
              << repeat << " graphs, ns per dispatch\n"
              << "bindings     build    submit   destroy     total\n";
    printGraphs(backend, buffers, dispatches, repeat, BindingCounts{});
    std::cout << "batchSlice " << timeBatchSlices(backend, repeat) << " ns per call\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "graph-encode-benchmark: " << error.what() << '\n';
    return 1;
  }
}

// NemoChonk's delta input projection (3072 inputs, 18560 outputs, a prefill
// chunk's rows) on the Neural Engine against the GPU's kernels over the same
// Q4_K rows, with each one's time:
//   ane-projection METALLIB
// It runs the GPU and the Neural Engine: only while nothing else measures or
// serves on them. No `make test` target runs it.
#include "Bfloat16.hpp"
#include "GgufFormatReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "ane/Program.hpp"
#include "metal/abi/DeltaProduct.h"
#include "metal/abi/LatentExperts.h"
#include "model/NemoChonk.hpp"
#include "ops/AneProjection.hpp"
#include "ops/HybridText.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace splash;
using namespace splash::test;
using namespace splash::metal;
using namespace gguf_reference;

constexpr uint32_t kInputs = WIDE_WIDTH, kOutputs = GDP_PACKED_WIDTH, kRows = 2048;
// Two evaluations a layer, each within the Neural Engine's channel limit.
constexpr uint32_t kBlocks = 2, kBlock = kOutputs / kBlocks;
static_assert(kBlock * kBlocks == kOutputs && kBlock <= 16384);
// Relative RMS from the GPU's bf16 outputs, whose rounding alone is ~0.2%.
constexpr double kBound = 0.01;
constexpr uint32_t kRuns = 10;

_Float16 *row(const ane::Surface &surface, uint32_t r) {
  return reinterpret_cast<_Float16 *>(static_cast<uint8_t *>(surface.buffer.contents()) +
                                      uint64_t{r} * surface.strideBytes);
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

void run(MetalBackend &backend) {
  std::mt19937 rng(0x616E65);
  const auto surface = [&](uint32_t rows, uint32_t width) {
    return ane::Surface::create(backend, rows, width, ane::Surface::Element::Float16);
  };

  // The weights: native rows for the GPU, the same values in fp16 for the ANE.
  const auto native = makeNative(Q4K, kOutputs, kInputs, rng, [] { return f2h(1.0F / 4096); });
  ops::TextMatrix matrix{sharedBuffer(backend, native.size()), kOutputs, kInputs};
  matrix.trunkFormat = fmtName(Q4K);
  std::memcpy(matrix.values.contents(), native.data(), native.size());
  std::vector<uint16_t> widened(uint64_t{kOutputs} * kInputs);
  model::convertRawToBf16(kQuantFormats[Q4K].ggml_type,native.data(), widened.data(), kOutputs, kInputs);
  std::vector<ane::Surface> weights;
  for (uint32_t b = 0; b < kBlocks; ++b) {
    weights.push_back(surface(kBlock, kInputs));
    for (uint32_t c = 0; c < kBlock; ++c) {
      const uint16_t *from = widened.data() + (uint64_t{b} * kBlock + c) * kInputs;
      for (uint32_t k = 0; k < kInputs; ++k) row(weights[b], c)[k] = _Float16(widenBfloat16(from[k]));
    }
  }

  // The inputs: [rows][inputs] bf16 for the GPU, [inputs][rows] fp16 for the ANE.
  const auto x = sharedBuffer(backend, uint64_t{kRows} * kInputs * 2);
  const ane::Surface aneInput = surface(kInputs, kRows);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (uint32_t r = 0; r < kRows; ++r)
    for (uint32_t k = 0; k < kInputs; ++k) {
      const uint16_t v = roundBfloat16(normal(rng));
      static_cast<uint16_t *>(x.contents())[uint64_t{r} * kInputs + k] = v;
      row(aneInput, k)[r] = _Float16(widenBfloat16(v));
    }

  // The GPU.
  ops::HybridText text(backend, kRows, 64);
  const auto y = sharedBuffer(backend, uint64_t{kRows} * kOutputs * 2);
  std::vector<double> gpu;
  for (uint32_t i = 0; i <= kRuns; ++i) {
    CommandGraph graph;
    text.project(graph, matrix, x, y, kRows);
    const CommandTiming timing = backend.submitCommandAsync(graph.dispatches()).wait();
    if (i) gpu.push_back(timing.gpuSeconds * 1e3);
  }

  // The Neural Engine.
  std::vector<ane::Surface> outputs;
  for (uint32_t b = 0; b < kBlocks; ++b) outputs.push_back(surface(kBlock, kRows));
  ane::Program program(ops::aneProjectionProgram(weights[0], aneInput, outputs[0], kBlock, kInputs, kRows), {},
                       {std::chrono::seconds(120), [] { return false; }});
  const uint32_t procedure = program.procedure(ops::kAneProjectionFunction);
  std::vector<ane::Program::Binding> bindings;
  for (uint32_t b = 0; b < kBlocks; ++b) {
    std::vector<ane::Surface> inputs;
    for (const std::string &name : program.inputs(procedure)) inputs.push_back(name == "w" ? weights[b] : aneInput);
    bindings.push_back(program.bind(procedure, inputs, outputs[b]));
  }
  const SharedEvent event = backend.newSharedEvent();
  uint64_t value = 0;
  std::vector<double> ane;
  for (uint32_t i = 0; i <= kRuns; ++i) {
    const dispatch_semaphore_t done = dispatch_semaphore_create(0);
    const auto failed = std::make_shared<std::atomic<bool>>(false);
    const uint64_t first = value + 1;
    for (const auto &binding : bindings) {
      program.enqueue(binding, event, value + 1, value + 2, [done, failed](bool success) {
        if (!success) failed->store(true);
        dispatch_semaphore_signal(done);
      });
      ++value;
    }
    ++value;
    const auto start = std::chrono::steady_clock::now();
    event.signal(first);
    for (uint32_t b = 0; b < kBlocks; ++b)
      require(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)),
              "the Neural Engine did not answer in 10 s");
    require(!failed->load(), "the Neural Engine failed an evaluation");
    if (i) ane.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
  }

  // ANE block `from` against the GPU's columns of block `against`.
  const auto error = [&](uint32_t from, uint32_t against) {
    double difference = 0, reference = 0;
    for (uint32_t c = 0; c < kBlock; ++c)
      for (uint32_t r = 0; r < kRows; ++r) {
        const double g = widenBfloat16(
            static_cast<const uint16_t *>(y.contents())[uint64_t{r} * kOutputs + against * kBlock + c]);
        const double a = double(float(row(outputs[from], c)[r]));
        difference += (a - g) * (a - g);
        reference += g * g;
      }
    return std::sqrt(difference / reference);
  };
  for (uint32_t b = 0; b < kBlocks; ++b) {
    const double off = error(b, b), control = error(b, kBlocks - 1 - b);
    std::printf("block=%u rel_rms=%.5f control=%.5f bound=%.3f\n", b, off, control, kBound);
    // Negated so that a NaN fails.
    require(off <= kBound, "the Neural Engine's projection is off the GPU's");
    require(!(control <= kBound), "the control passed: the comparison sees nothing");
  }
  std::printf("rows=%u gpu_ms=%.2f ane_ms=%.2f ane_tmacs=%.2f\n", kRows, median(gpu), median(ane),
              double(kRows) * kInputs * kOutputs / (median(ane) * 1e-3) / 1e12);
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: ane-projection METALLIB");
    @autoreleasepool {
      MetalBackend backend(argv[1]);
      run(backend);
    }
    std::puts("ane projection passed");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}

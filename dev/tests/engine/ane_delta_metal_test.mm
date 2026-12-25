// NemoChonk's delta input projections on the Neural Engine (ops/AneDelta.hpp):
//   ane-delta METALLIB PACK_DIRECTORY
// The op over Q4_K, Q5_K and Q8_0 parts against the GPU's projection, then a
// prompt through the model on the synthetic pack of dev/tests/nano_pack.py with
// the split off, on, and failing, which runs it again on the GPU. It runs the
// GPU and the Neural Engine: only while nothing else measures or serves on
// them. No `make test` target runs it.
#include "Bfloat16.hpp"
#include "GgufFormatReference.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/abi/DeltaProduct.h"
#include "metal/abi/LatentExperts.h"
#include "model/NemoChonk.hpp"
#include "ops/AneDelta.hpp"
#include "ops/HybridText.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace splash;
using namespace splash::test;
using namespace splash::metal;
using namespace gguf_reference;
using model::NemoChonk;

// Relative RMS of the split's values from the GPU's.
constexpr double kBound = 0.01;
constexpr uint32_t kChunk = 512, kContext = 4096, kGroups = 4;

double relativeRms(std::span<const float> got, std::span<const float> reference) {
  double difference = 0, total = 0;
  for (size_t i = 0; i < reference.size(); ++i) {
    difference += double(got[i] - reference[i]) * (got[i] - reference[i]);
    total += double(reference[i]) * reference[i];
  }
  require(total > 0, "the reference is all zeros");
  return std::sqrt(difference / total);
}

// The projection as the loader keeps it for a mixed pack: Q, K and V as
// native rows, the gates, betas and alphas as one Q8_0 part.
ops::TextMatrix mixedProjection(MetalBackend &backend, std::mt19937 &rng) {
  ops::TextMatrix matrix{{}, GDP_PACKED_WIDTH, WIDE_WIDTH};
  uint32_t first = 0;
  const auto add = [&](ops::TextMatrix part) {
    part.first = first;
    part.stride = GDP_PACKED_WIDTH;
    first += part.outputs;
    matrix.parts.push_back(std::move(part));
  };
  const std::pair<Fmt, uint32_t> native[] = {{Q4K, GDP_Q}, {Q5K, GDP_K}, {Q4K, GDP_V}};
  for (const auto &[format, outputs] : native) {
    const auto rows = makeNative(format, outputs, WIDE_WIDTH, rng, [] { return f2h(1.0F / 4096); });
    ops::TextMatrix part{sharedBuffer(backend, rows.size()), outputs, WIDE_WIDTH};
    part.trunkFormat = fmtName(format);
    std::memcpy(part.values.contents(), rows.data(), rows.size());
    add(std::move(part));
  }
  const uint32_t tail = GDP_PACKED_WIDTH - first;
  ops::TextMatrix part{sharedBuffer(backend, uint64_t{tail} * WIDE_WIDTH), tail, WIDE_WIDTH};
  part.scales = sharedBuffer(backend, uint64_t{tail} * (WIDE_WIDTH / 32) * 2);
  for (uint64_t i = 0; i < part.values.sizeBytes(); ++i)
    static_cast<int8_t *>(part.values.contents())[i] = static_cast<int8_t>(int(rng() % 17) - 8);
  for (uint64_t i = 0; i < part.scales.sizeBytes() / 2; ++i)
    static_cast<uint16_t *>(part.scales.contents())[i] = roundBfloat16(1.0F / 4096);
  add(std::move(part));
  return matrix;
}

void testTheOperation(MetalBackend &backend) {
  std::mt19937 rng(0x616E65);
  const ops::TextMatrix matrix = mixedProjection(backend, rng);
  require(ops::AneDelta::supports(matrix), "the mixed projection is not supported");
  const auto x = sharedBuffer(backend, uint64_t{kChunk} * WIDE_WIDTH * 2);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (uint64_t i = 0; i < x.sizeBytes() / 2; ++i)
    static_cast<uint16_t *>(x.contents())[i] = roundBfloat16(normal(rng));
  const uint64_t values = uint64_t{kChunk} * GDP_PACKED_WIDTH;
  const auto y = sharedBuffer(backend, values * 2);
  ops::HybridText text(backend, kChunk, 64);
  {
    CommandGraph graph;
    text.project(graph, matrix, x, y, kChunk);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  ops::AneDelta delta(backend, {&matrix}, kChunk);
  const auto run = [&] {
    delta.start();
    CommandGraph graph;
    delta.begin(graph, 0, x);
    delta.join(graph);
    static_cast<void>(delta.commit(graph, {}).wait());
    return delta.finish();
  };
  require(run(), "the split failed");
  std::vector<float> got(values), reference(values);
  for (uint64_t i = 0; i < values; ++i) {
    got[i] = widenBfloat16(static_cast<const uint16_t *>(delta.packed().contents())[i]);
    reference[i] = widenBfloat16(static_cast<const uint16_t *>(y.contents())[i]);
  }
  const double off = relativeRms(got, reference);
  std::printf("operation rel_rms=%.5f bound=%.3f\n", off, kBound);
  // Negated so that a NaN fails.
  require(off <= kBound, "the Neural Engine's projection is off the GPU's");
  delta.failNext();
  require(!run() && delta.retired() && !delta.takes(kChunk), "a failed evaluation did not retire the split");
}

std::vector<uint32_t> promptOf(uint32_t tokens, uint32_t seed) {
  std::vector<uint32_t> prompt(tokens);
  for (uint32_t i = 0; i < tokens; ++i) prompt[i] = 1024u + (i * 37u + seed * 101u) % 2000u;
  return prompt;
}

std::vector<float> logitsOf(NemoChonk &target, std::span<const uint32_t> prompt) {
  std::vector<uint32_t> pages(NemoChonk::pageCount(kContext));
  std::iota(pages.begin(), pages.end(), 0u);
  target.reset(false);
  const NemoChonk::LaneSubmit item{0, prompt, true, pages};
  static_cast<void>(target.submitBatch({&item, 1}, {}, NemoChonk::Phase::Prefill).wait());
  target.finishStep(0);
  const auto logits = target.logits(0);
  return {logits.begin(), logits.end()};
}

void testTheModel(MetalBackend &backend, const std::filesystem::path &directory) {
  // One command of three whole chunks and a part, then one of a single chunk.
  const std::vector<uint32_t> prompts[] = {promptOf(3 * kChunk + 40, 1), promptOf(kChunk, 2)};
  const uint64_t floor = NemoChonk::minimumExpertMemoryBytes();
  const auto build = [&](bool split) {
    // With the split on, its buffers come out of the experts' memory.
    const uint64_t experts = floor + (split ? ops::AneDelta::plannedBytes(kChunk) : 0);
    auto target = std::make_unique<NemoChonk>(backend, directory, kContext, kChunk, 0, 1, true,
                                              model::NemoExpertStreaming{experts, floor}, std::nullopt, kGroups,
                                              std::filesystem::path{}, std::filesystem::path{},
                                              split);
    target->preparePipelines();
    return target;
  };
  std::vector<float> off[2];
  {
    const auto target = build(false);
    for (int p = 0; p < 2; ++p) {
      off[p] = logitsOf(*target, prompts[p]);
      require(logitsOf(*target, prompts[p]) == off[p], "the split off does not repeat itself");
    }
    require(target->aneDeltaEvaluations() == 0, "the split off ran the Neural Engine");
  }
  const auto target = build(true);
  uint64_t evaluations = 0;
  for (int p = 0; p < 2; ++p) {
    const double difference = relativeRms(logitsOf(*target, prompts[p]), off[p]);
    const uint64_t ran = target->aneDeltaEvaluations() - evaluations;
    evaluations += ran;
    std::printf("prompt=%d rel_rms=%.5f bound=%.3f evaluations=%llu\n", p, difference, kBound,
                static_cast<unsigned long long>(ran));
    require(ran > 0, "the split did not run");
    require(difference <= kBound, "the split's logits are off the GPU's");
    // The control: another prompt's logits are further off than the split's.
    require(relativeRms(off[1 - p], off[p]) > difference, "the control passed: the comparison sees nothing");
  }
  // A failed evaluation: the GPU runs the command again from the state before
  // it, bit for bit as with the split off, and every later one alone.
  target->failNextAneDelta();
  for (int p = 0; p < 2; ++p)
    require(logitsOf(*target, prompts[p]) == off[p], "the run after a failure differs from the split off");
  require(target->aneDeltaEvaluations() == evaluations, "a retired split still ran");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 3) throw std::invalid_argument("usage: ane-delta METALLIB PACK_DIRECTORY");
    @autoreleasepool {
      MetalBackend backend(argv[1]);
      testTheOperation(backend);
      testTheModel(backend, std::filesystem::path(argv[2]) / "target");
    }
    std::puts("ane delta passed");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}

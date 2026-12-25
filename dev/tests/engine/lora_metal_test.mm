// Original F32 factors over BF16 input: F32 rank intermediate, BF16 delta,
// then BF16 addition to unchanged base output. Exercises odd matrix/rank
// tails, strided fused columns, guard rows and exact buffer extents.
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/MlxLora.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace splash;
using test::require;
using test::floatToBf16;
using test::bf16ToFloat;

namespace {
metal::MetalBuffer buffer(metal::MetalBackend &backend, const void *data, uint64_t bytes) {
  auto result = test::sharedBuffer(backend, bytes);
  std::memcpy(result.contents(), data, bytes);
  return result;
}

// Each lane's F32 products and additions, followed by at most 31 SIMD
// additions, are bounded by gamma_(2*n+32) * sum(abs(products)). This is
// conservative for FMA and any SIMD reduction tree; fixtures are normal F32.
double dotError(uint32_t size, double magnitude) {
  const double operations = 2.0 * size + 32.0;
  const double unit = std::ldexp(1.0, -24);
  return operations * unit / (1.0 - operations * unit) * magnitude;
}

// This exact dyadic delta lies just above half a base-output ULP. Rounding
// the delta to BF16 first makes a tie that rounds to 0.5; collapsing the two
// casts would instead return the next BF16 value. No reduction error exists.
void checkRoundingBoundary(metal::MetalBackend &backend, uint32_t rows = 1,
                           uint32_t columns = 1, uint32_t rank = 1) {
  const uint16_t input = floatToBf16(1.0F), base = floatToBf16(0.5F);
  const float upValue = 0x1p-10F + 0x1p-21F;
  std::vector<uint16_t> inputs(rows, input), outputs(uint64_t{rows} * columns, base);
  std::vector<float> down(rank, 0.0F), up(uint64_t{columns} * rank, 0.0F);
  down[0] = 1.0F;
  for (uint32_t column = 0; column < columns; ++column) up[uint64_t{column} * rank] = upValue;
  auto update = std::make_shared<ops::LowRankUpdate>();
  update->parts.push_back({buffer(backend, down.data(), down.size() * 4),
                           buffer(backend, up.data(), up.size() * 4), rank, columns, 0, 1, 2.0F});
  ops::Projection projection(columns, 1, ops::BlockWeights{{ops::QuantizedSegment::floats(columns, 1, {})}});
  projection.lowRank = update;
  const auto x = buffer(backend, inputs.data(), inputs.size() * 2);
  const auto y = buffer(backend, outputs.data(), outputs.size() * 2);
  const auto scratch = test::sharedBuffer(backend, uint64_t{rows} * rank * 4);
  metal::CommandGraph graph;
  ops::addLowRank(graph, x, y, scratch, projection, rows);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  require(floatToBf16(0.5F + upValue * 2.0F) != base, "LoRA rounding fixture failed to distinguish cast contraction");
  const auto *result = static_cast<const uint16_t *>(y.contents());
  require(std::all_of(result, result + outputs.size(), [&](uint16_t value) { return value == base; }),
          "LoRA must round the BF16 delta before adding the BF16 base output");
  // A residual of -0.5 cancels the rounded sum. Adding it before LoRA leaves a nonzero delta.
  std::fill(outputs.begin(), outputs.end(), floatToBf16(-0.5F));
  const auto residual = buffer(backend, outputs.data(), outputs.size() * 2);
  metal::CommandGraph withResidual;
  ops::addLowRank(withResidual, x, y, scratch, projection, rows, residual);
  static_cast<void>(backend.submitCommandAsync(withResidual.dispatches()).wait());
  require(std::all_of(result, result + outputs.size(), [](uint16_t value) { return value == 0; }),
          "LoRA must round the adapted projection before adding the residual");
}

struct Shape final {
  uint32_t input, columns, adapted, offset, stride;
};

void check(metal::MetalBackend &backend, uint32_t rows, uint32_t rank, bool exact,
           Shape shape = {67, 137, 53, 3, 2}) {
  const auto [input, columns, adapted, offset, stride] = shape;
  std::vector<uint16_t> x(uint64_t{rows} * input), base(uint64_t{rows + 2} * columns);
  std::vector<float> down(uint64_t{rank} * input), up(uint64_t{adapted} * rank);
  for (size_t at = 0; at < x.size(); ++at)
    x[at] = floatToBf16(float(int(at % 13) - 6) * 0.125F);
  for (size_t at = 0; at < base.size(); ++at)
    base[at] = floatToBf16(float(int(at % 7) - 3) * 0.125F);
  for (size_t at = 0; at < down.size(); ++at)
    down[at] = float(int(at % 17) - 8) * 0.0009765625F +
               (exact ? 0.0F : float(at % 3) * 0.0000002384185791015625F);
  for (size_t at = 0; at < up.size(); ++at)
    up[at] = float(int(at % 11) - 5) * 0.00390625F +
             (exact ? 0.0F : float(at % 5) * 0.00000095367431640625F);
  auto update = std::make_shared<ops::LowRankUpdate>();
  update->parts.push_back({buffer(backend, down.data(), down.size() * 4),
                           buffer(backend, up.data(), up.size() * 4), rank, adapted, offset, stride, 2.0F});
  ops::Projection projection(columns, input, ops::BlockWeights{{ops::QuantizedSegment::floats(columns, input, {})}});
  projection.lowRank = update;
  const auto xb = buffer(backend, x.data(), x.size() * 2);
  const auto yb = buffer(backend, base.data(), base.size() * 2);
  std::vector<float> scratch(uint64_t{rows} * rank + 16, 123.0F);
  const auto rb = buffer(backend, scratch.data(), scratch.size() * 4);
  metal::CommandGraph graph;
  ops::addLowRank(graph, xb, yb, rb, projection, rows);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *result = static_cast<const uint16_t *>(yb.contents());
  const auto *intermediate = static_cast<const float *>(rb.contents());
  std::vector<float> expected(uint64_t{rows} * rank);
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t r = 0; r < rank; ++r) {
      double sum = 0, magnitude = 0;
      for (uint32_t k = 0; k < input; ++k) {
        const double product = double(bf16ToFloat(x[uint64_t{row} * input + k])) * down[uint64_t{r} * input + k];
        sum += product;
        magnitude += std::abs(product);
      }
      expected[uint64_t{row} * rank + r] = static_cast<float>(sum);
      // The exact fixture uses integral dyadics whose product/sum integer
      // numerators have fewer than 24 bits, independent of reduction order.
      require(exact ? intermediate[uint64_t{row} * rank + r] == sum
                    : std::abs(intermediate[uint64_t{row} * rank + r] - sum) <= dotError(input, magnitude),
              "LoRA down exceeds the F32 dot forward-error bound");
    }
  for (uint32_t row = 0; row < rows + 2; ++row)
    for (uint32_t column = 0; column < columns; ++column) {
      const size_t at = uint64_t{row} * columns + column;
      uint16_t wanted = base[at], delta = 0;
      double deltaProduct = 0, actualIntermediateProduct = 0, error = 0;
      float lower = bf16ToFloat(wanted), upper = lower;
      if (row < rows && column >= offset && (column - offset) % stride == 0 &&
          (column - offset) / stride < adapted) {
        double sum = 0;
        const uint32_t out = (column - offset) / stride;
        for (uint32_t r = 0; r < rank; ++r)
          sum += double(expected[uint64_t{row} * rank + r]) * up[uint64_t{out} * rank + r];
        deltaProduct = sum * 2.0;
        double magnitude = 0;
        for (uint32_t r = 0; r < rank; ++r) {
          const double product = double(intermediate[uint64_t{row} * rank + r]) * up[uint64_t{out} * rank + r];
          actualIntermediateProduct += product;
          magnitude += std::abs(product);
        }
        delta = floatToBf16(static_cast<float>(sum) * 2.0F);
        wanted = floatToBf16(bf16ToFloat(base[at]) + bf16ToFloat(delta));
        error = dotError(rank, magnitude) * 2.0;
        const auto roundOutput = [&](double value) {
          const uint16_t roundedDelta = floatToBf16(static_cast<float>(value));
          return bf16ToFloat(floatToBf16(bf16ToFloat(base[at]) + bf16ToFloat(roundedDelta)));
        };
        lower = roundOutput(actualIntermediateProduct * 2.0 - error);
        upper = roundOutput(actualIntermediateProduct * 2.0 + error);
      }
      const bool adaptedColumn = row < rows && column >= offset && (column - offset) % stride == 0 &&
                                 (column - offset) / stride < adapted;
      // An ill-conditioned F32 dot may straddle a BF16 midpoint. Permit only
      // outputs obtained by the specified two BF16 roundings within its
      // derived F32 interval. Untouched columns and exact fixtures stay exact.
      if ((exact || !adaptedColumn) ? result[at] != wanted
                                   : !(bf16ToFloat(result[at]) >= lower && bf16ToFloat(result[at]) <= upper)) {
        std::ostringstream detail;
        detail << std::setprecision(17)
               << "LoRA BF16 mismatch exact=" << exact << " rows=" << rows << " rank=" << rank
               << " row=" << row << " column=" << column
               << " expected_bits=0x" << std::hex << wanted
               << " actual_bits=0x" << result[at] << " base_bits=0x" << base[at]
               << " delta_bits=0x" << delta << std::dec
               << " reference_delta=" << deltaProduct
               << " actual_mid_delta=" << actualIntermediateProduct * 2.0
               << " f32_error_bound=" << error << " permitted_output=[" << lower << ',' << upper << ']'
               << " first_mid=" << intermediate[uint64_t{std::min(row, rows - 1)} * rank]
               << " expected=" << bf16ToFloat(wanted) << " actual=" << bf16ToFloat(result[at]);
        throw std::runtime_error(detail.str());
      }
    }
  for (size_t at = expected.size(); at < scratch.size(); ++at)
    require(intermediate[at] == 123.0F, "LoRA wrote past the rank scratch rows");
  test::requireExtent(backend, rb, uint64_t{rows} * rank * 4, 4, "LoRA rank scratch",
      [&](metal::CommandGraph &checked, const metal::MetalBuffer &rankBuffer) {
        ops::addLowRank(checked, xb, yb, rankBuffer, projection, rows);
      });
}

// Identical work counts for baseline/candidate builds. CommandTiming::gpuSeconds
// is Metal's completed command-buffer GPU interval, not host encoding/wait time.
// Each stage repeats actual operator dispatches, so any new kernel selection is
// benchmarked without reproducing its parameter ABI or threadgroup rule here.
void benchmark(metal::MetalBackend &backend) {
  constexpr uint32_t rank = 64;
  constexpr uint32_t warmups = 3, samples = 9;
  constexpr std::array<const char *, 3> stages = {"down", "up", "combined"};
  // Shapes and counts from the actual 190-module adapter header. Counts are
  // metadata for an aggregate comparison; every shape gets identical work.
  struct AdapterShape final { uint32_t input, output, modules; };
  constexpr std::array<AdapterShape, 5> shapes = {{{2048, 32, 60}, {2048, 512, 20},
      {2048, 4096, 30}, {2048, 8192, 40}, {4096, 2048, 40}}};
  for (const auto &[input, columns, modules] : shapes) {
    for (const uint32_t rows : {1, 4, 8, 16, 128, 512}) {
      const uint32_t repeats = rows < 32 ? 256 : 16;
      std::vector<uint16_t> x(uint64_t{rows} * input), base(uint64_t{rows} * columns);
      std::vector<float> down(uint64_t{rank} * input), up(uint64_t{columns} * rank);
      for (size_t i = 0; i < x.size(); ++i)
        x[i] = floatToBf16(float(int(i % 13) - 6) * 0.125F);
      for (size_t i = 0; i < base.size(); ++i)
        base[i] = floatToBf16(float(int(i % 7) - 3) * 0.125F);
      for (size_t i = 0; i < down.size(); ++i)
        down[i] = float(int(i % 17) - 8) * 0.0009765625F;
      for (size_t i = 0; i < up.size(); ++i)
        up[i] = float(int(i % 11) - 5) * 0.00390625F;
      auto update = std::make_shared<ops::LowRankUpdate>();
      update->parts.push_back({buffer(backend, down.data(), down.size() * sizeof(float)),
                               buffer(backend, up.data(), up.size() * sizeof(float)),
                               rank, columns, 0, 1, 2.0F});
      ops::Projection projection(columns, input,
          ops::BlockWeights{{ops::QuantizedSegment::floats(columns, input, {})}});
      projection.lowRank = update;
      const auto xb = buffer(backend, x.data(), x.size() * sizeof(uint16_t));
      const auto yb = buffer(backend, base.data(), base.size() * sizeof(uint16_t));
      const auto scratch = test::sharedBuffer(backend, uint64_t{rows} * rank * sizeof(float));
      metal::CommandGraph one;
      ops::addLowRank(one, xb, yb, scratch, projection, rows);
      require(one.dispatches().size() == 2, "LoRA benchmark expects down and up operator dispatches");
      backend.preparePipelines(one.dispatches());
      // Populate the F32 rank buffer for standalone up; exclude this and all
      // pipeline compilation from samples. `one` owns copied dispatch payloads.
      static_cast<void>(backend.submitCommandAsync(one.dispatches()).wait());
      std::array<std::vector<metal::ComputeDispatch>, 3> work;
      for (uint32_t copy = 0; copy < repeats; ++copy) {
        work[0].push_back(one.dispatches()[0]);
        work[1].push_back(one.dispatches()[1]);
        work[2].push_back(one.dispatches()[0]);
        work[2].push_back(one.dispatches()[1]);
      }
      const auto measure = [&](size_t stage) {
        // Restore BF16 base before each command, outside its GPU interval.
        // Repeated up dispatches add a small finite delta to the same output;
        // no allocation or host reset is included between work repetitions.
        std::memcpy(yb.contents(), base.data(), base.size() * sizeof(uint16_t));
        const double seconds = backend.submitCommandAsync(work[stage]).wait().gpuSeconds;
        require(std::isfinite(seconds) && seconds > 0.0, "LoRA benchmark has no positive GPU timing");
        return seconds * 1e6 / repeats;
      };
      for (uint32_t warm = 0; warm < warmups; ++warm)
        for (size_t stage = 0; stage < stages.size(); ++stage)
          static_cast<void>(measure(stage));
      std::array<std::vector<double>, 3> timings;
      for (uint32_t sample = 0; sample < samples; ++sample)
        for (size_t at = 0; at < stages.size(); ++at) {
          const size_t stage = sample % 2 ? stages.size() - 1 - at : at;
          timings[stage].push_back(measure(stage));
        }
      for (size_t stage = 0; stage < stages.size(); ++stage) {
        auto sorted = timings[stage];
        std::sort(sorted.begin(), sorted.end());
        std::cout << std::setprecision(12)
                  << "{\"benchmark\":\"factorized_lora\",\"stage\":\"" << stages[stage]
                  << "\",\"rows\":" << rows << ",\"input\":" << input
                  << ",\"output\":" << columns << ",\"rank\":" << rank
                  << ",\"adapter_modules\":" << modules
                  << ",\"warmup_commands\":" << warmups << ",\"samples\":" << samples
                  << ",\"work_repeats\":" << repeats
                  << ",\"dispatches_per_repeat\":" << (stage == 2 ? 2 : 1)
                  << ",\"gpu_us_per_repeat_median\":" << sorted[sorted.size() / 2]
                  << ",\"gpu_us_per_repeat_samples\":[";
        for (size_t i = 0; i < timings[stage].size(); ++i)
          std::cout << (i ? "," : "") << timings[stage][i];
        // Pipeline identifiers are operator-selected native kernel names.
        std::cout << "],\"down_pipeline\":\"" << one.dispatches()[0].pipelineName
                  << "\",\"up_pipeline\":\"" << one.dispatches()[1].pipelineName
                  << "\",\"timing_source\":\"CommandTiming.gpuSeconds\"}\n";
      }
    }
  }
}
}

void checkSideBySideLowRank(metal::MetalBackend &backend) {
  constexpr uint32_t rows = 8, input = 64, cols = 32, rank = 8;
  std::vector<uint16_t> x(uint64_t{rows} * input), baseK(uint64_t{rows} * cols), baseV(uint64_t{rows} * cols);
  std::vector<float> downK(uint64_t{rank} * input), upK(uint64_t{cols} * rank);
  std::vector<float> downV(uint64_t{rank} * input), upV(uint64_t{cols} * rank);
  for (size_t i = 0; i < x.size(); ++i) x[i] = floatToBf16(float(int(i % 11) - 5) * 0.125F);
  for (size_t i = 0; i < baseK.size(); ++i) {
    baseK[i] = floatToBf16(float(int(i % 7) - 3) * 0.25F);
    baseV[i] = floatToBf16(float(int((i + 3) % 7) - 3) * 0.25F);
  }
  for (size_t i = 0; i < downK.size(); ++i) {
    downK[i] = float(int(i % 9) - 4) * 0.03125F;
    downV[i] = float(int((i + 2) % 9) - 4) * 0.03125F;
  }
  for (size_t i = 0; i < upK.size(); ++i) {
    upK[i] = float(int(i % 5) - 2) * 0.0625F;
    upV[i] = float(int((i + 1) % 5) - 2) * 0.0625F;
  }
  auto makeProj = [&](const std::vector<float> &down, const std::vector<float> &up, float scale) {
    auto update = std::make_shared<ops::LowRankUpdate>();
    update->parts.push_back({buffer(backend, down.data(), down.size() * 4),
                             buffer(backend, up.data(), up.size() * 4), rank, cols, 0, 1, scale});
    ops::Projection p(cols, input, ops::BlockWeights{{ops::QuantizedSegment::floats(cols, input, {})}});
    p.lowRank = std::move(update);
    return p;
  };
  const ops::Projection key = makeProj(downK, upK, 0.75F), value = makeProj(downV, upV, 1.25F);
  const std::array<const ops::Projection *, 2> pair{&key, &value};
  const std::optional<ops::Projection> fused = ops::Projection::sideBySide(pair);
  require(fused && fused->lowRank && fused->lowRank->parts.size() == 2 &&
              fused->lowRank->parts[0].outputOffset == 0 && fused->lowRank->parts[1].outputOffset == cols &&
              !fused->segmentView(0, 1).lowRank,
          "sideBySide must fuse lowRank parts with shifted outputOffset and clear segmentView lowRank");
  std::vector<uint16_t> baseKV(uint64_t{rows} * 2 * cols);
  for (uint32_t r = 0; r < rows; ++r) {
    std::memcpy(&baseKV[uint64_t{r} * 2 * cols], &baseK[uint64_t{r} * cols], cols * 2);
    std::memcpy(&baseKV[uint64_t{r} * 2 * cols + cols], &baseV[uint64_t{r} * cols], cols * 2);
  }
  const auto xb = buffer(backend, x.data(), x.size() * 2);
  const auto yk = buffer(backend, baseK.data(), baseK.size() * 2);
  const auto yv = buffer(backend, baseV.data(), baseV.size() * 2);
  const auto ykv = buffer(backend, baseKV.data(), baseKV.size() * 2);
  const auto scratch = test::sharedBuffer(backend, uint64_t{rows} * rank * 4);
  metal::CommandGraph graph;
  ops::addLowRank(graph, xb, yk, scratch, key, rows);
  ops::addLowRank(graph, xb, yv, scratch, value, rows);
  ops::addLowRank(graph, xb, ykv, scratch, *fused, rows);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *rk = static_cast<const uint16_t *>(yk.contents());
  const auto *rv = static_cast<const uint16_t *>(yv.contents());
  const auto *rkv = static_cast<const uint16_t *>(ykv.contents());
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t c = 0; c < cols; ++c) {
      require(rkv[uint64_t{r} * 2 * cols + c] == rk[uint64_t{r} * cols + c],
              "sideBySide fused LoRA key slice differed from separate key projection");
      require(rkv[uint64_t{r} * 2 * cols + cols + c] == rv[uint64_t{r} * cols + c],
              "sideBySide fused LoRA value slice differed from separate value projection");
    }
  }
}

int main(int argc, char **argv) {
  const bool timings = argc == 3 && std::string(argv[2]) == "--benchmark";
  if (argc != 2 && !timings) {
    std::cerr << "usage: lora-metal-test <metallib> [--benchmark]\n";
    return 2;
  }
  try {
    metal::MetalBackend backend(argv[1]);
    if (timings) {
      benchmark(backend);
      return 0;
    }
    checkRoundingBoundary(backend);
    checkRoundingBoundary(backend, 4, 128, 8);
    checkRoundingBoundary(backend, 8, 512, 8);
    for (const uint32_t rows : {1, 4, 7, 8, 15, 16, 65, 129})
      for (const uint32_t rank : {1, 3, 64, 255, 256})
        for (const bool exact : {true, false}) check(backend, rows, rank, exact);
    // Real adapter input/output alignments, including the narrow output that
    // can expose low occupancy at four/sixteen rows. Keep the CPU oracle small.
    for (const uint32_t columns : {32, 512})
      for (const uint32_t rows : {1, 4, 8, 15, 16})
        for (const bool exact : {true, false})
          check(backend, rows, 64, exact, {2048, columns, columns, 0, 1});
    for (const bool exact : {true, false})
      check(backend, 1, 64, exact, {4096, 2048, 2048, 0, 1});
    // Aligned down-path selection and its 65-row tail, without the cost of
    // another large CPU reference. The same two-BF16-rounding oracle applies.
    for (const uint32_t rows : {32, 65})
      for (const bool exact : {true, false})
        check(backend, rows, 64, exact, {256, 128, 128, 0, 1});
    for (const uint32_t rows : {7, 8, 33})
      for (const bool exact : {true, false})
        check(backend, rows, 64, exact, {72, 300, 128, 3, 2});
    for (const uint32_t rows : {8, 16})
      for (const uint32_t rank : {8, 64, 256})
        for (const bool exact : {true, false})
          check(backend, rows, rank, exact, {72, 1044, 520, 3, 2});
    // K is eight-aligned but not sixteen-aligned; straddle the down-path
    // rows threshold. A rank-three update must retain the fallback path.
    for (const uint32_t rows : {31, 32, 33})
      for (const bool exact : {true, false})
        check(backend, rows, 64, exact, {72, 128, 128, 0, 1});
    for (const bool exact : {true, false})
      check(backend, 32, 3, exact, {256, 128, 128, 0, 1});
    checkSideBySideLowRank(backend);
    std::cout << "factorized_lora=PASS F32_factors F32_rank BF16_delta strided_columns guarded_rows side_by_side\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "factorized_lora=FAIL " << error.what() << '\n';
    return 1;
  }
}

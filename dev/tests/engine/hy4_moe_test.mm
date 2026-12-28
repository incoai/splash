#include "metal/MetalBackend.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/MoE.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace splash;
using metal::MetalBuffer;

namespace {

struct Test {
  metal::MetalBackend &backend;
  MetalBuffer allocate(size_t bytes) const {
    return backend.allocateBuffer(std::max(bytes, size_t{16}), metal::BufferStorage::Shared, "hy4-moe-test");
  }
  template<class T> MetalBuffer upload(const std::vector<T> &values) const {
    const auto buffer = allocate(values.size() * sizeof(T));
    std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
    return buffer;
  }
};

uint16_t bf16(float value) {
  const uint32_t x = std::bit_cast<uint32_t>(value);
  return uint16_t((x + 0x7fff + ((x >> 16) & 1)) >> 16);
}
float expand(uint16_t bits) { return std::bit_cast<float>(uint32_t{bits} << 16); }
float sigmoid(float x) { return 1 / (1 + std::exp(-x)); }
void close(float actual, float expected, float tolerance) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
    std::fprintf(stderr, "actual %.8g expected %.8g tolerance %.8g\n", actual, expected, tolerance);
    throw std::runtime_error("Hy4 MoE GPU result disagrees with CPU oracle");
  }
}

ops::QuantizedSegment expertMatrix(const Test &test, uint32_t experts, uint32_t out, uint32_t in,
                                    std::span<const float> firstValues, uint32_t inputColumn = 0) {
  const uint32_t inputs = in / 32;
  std::vector<uint16_t> planes(uint64_t{experts} * out * in);
  for (uint32_t e = 0; e < experts; ++e)
    planes[quant_tile_index(e * out, inputColumn / 32, inputs) * 32 + inputColumn % 32] = bf16(firstValues[e]);
  return ops::QuantizedSegment::planes(GGUF_FMT_BF16, experts * out, in, test.upload(planes), {},
                                        test.upload(std::vector<float>(uint64_t{experts} * out * (in / 256), 1.f)));
}

// A step's routes, weights and outputs (the first `rows` rows of each).
struct Outcome {
  std::vector<uint32_t> selected;
  std::vector<float> routing;
  std::vector<uint16_t> output;
};

// `duplicate` routes every row as row 0: the input of row 0 in every row.
Outcome run(Test test, uint32_t experts, uint32_t rows, bool duplicate = false) {
  constexpr uint32_t latent = 256, model = 512, intermediate = 256, k = 2;
  const ops::MoeShape shape{.hiddenSize = latent, .experts = experts, .expertsPerToken = k,
                           .expertIntermediateSize = intermediate, .router = ops::MoeRouter::SigmoidNormalized,
                           .sharedSlices = 0, .sharedGate = false, .selectionBias = true, .routedScale = 3.998f,
                           .swigluLimit = 10, .flooredRouting = true, .routerInputSize = model};
  std::vector<float> router(experts * model), bias(experts, -2.f);
  for (uint32_t e = 0; e < experts; ++e) router[e * model + model - 1] = -24.f - float(e % 4);
  bias[0] = bias[1] = 0.f;
  bias[2] = 0.1f;
  std::vector<uint16_t> input(rows * latent), routerInput(rows * model), residual(rows * latent);
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t source = duplicate ? 0 : r;
    input[r * latent] = bf16(float(1 + source % 3));
    routerInput[r * model + model - 1] = bf16(float(source & 1));
  }
  std::vector<float> gate(experts, 1), up(experts, 1), down(experts, 1);
  gate[2] = 16;
  up[2] = -16;
  down[0] = 2;
  std::vector<uint32_t> slots(experts);
  for (uint32_t e = 0; e < experts; ++e) slots[e] = e;
  ops::BlockMoeWeights weights{.router = ops::QuantizedSegment::floats(experts, model, test.upload(router)),
      .gate = {expertMatrix(test, experts, intermediate, latent, gate), {}},
      .up = {expertMatrix(test, experts, intermediate, latent, up), {}},
      .down = {expertMatrix(test, experts, latent, intermediate, down), {}},
      .expertScales = test.upload(std::vector<float>(3 * experts, 1.f)),
      .slotTable = test.upload(slots), .slots = experts, .selectionBias = test.upload(bias)};
  weights.chunks = ops::residentExpertChunks(weights);
  const ops::ExecutionPlans plans(test.backend.capabilities(), ops::Int8Activations::On);
  const auto plan = plans.moe(shape, ops::QuantizedSegment::kFloat32, rows, ops::StepKind::Decode);
  ops::MoeScratch scratch;
  for (const auto &field : ops::kMoeScratchFields)
    scratch.*field.buffer = test.allocate(plan.workspace().*field.bytes);
  const auto output = test.allocate(rows * latent * sizeof(uint16_t));
  // A narrow step's matmul reads the rows past its own (MoePlan::inputRows).
  std::vector<uint16_t> planInput(uint64_t{plan.inputRows()} * latent);
  std::copy(input.begin(), input.end(), planInput.begin());
  const ops::MoeBuffers buffers{.input = test.upload(planInput), .residual = test.upload(residual), .output = output,
                                .scratch = scratch, .routerInput = test.upload(routerInput)};
  metal::CommandGraph graph;
  ops::MoE::addRouting(graph, buffers, weights, plan);
  ops::MoE::addRouted(graph, buffers, weights, plan);
  const bool fused = std::any_of(graph.dispatches().begin(), graph.dispatches().end(), [](const auto &d) {
    return d.pipelineName == "moe_route_group_f32_e512_sigmoid_floored_biased_s0";
  });
  if (fused != (rows == 1 && experts == 512))
    throw std::runtime_error("a one-row 512-expert step alone selects and groups in one dispatch");
  static_cast<void>(test.backend.submitCommandAsync(graph.command()).wait());
  const auto *selected = static_cast<const uint32_t *>(scratch.selectedExperts.contents());
  const auto *routing = static_cast<const float *>(scratch.routingWeights.contents());
  const auto *got = static_cast<const uint16_t *>(output.contents());
  for (uint32_t r = 0; r < rows; ++r) {
    std::vector<uint32_t> order = slots;
    const uint32_t source = duplicate ? 0 : r;
    const auto prob = [&](uint32_t e) { return sigmoid(float(source & 1) * router[e * model + model - 1]); };
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return prob(a) + bias[a] > prob(b) + bias[b]; });
    // Hy4's 512-expert kernels floor the sum at 2^-14 as its router does; the
    // narrower biased selection (8 experts here) is 1.7.2's, sum + 1e-20.
    const float sum = prob(order[0]) + prob(order[1]);
    const float denominator = experts == 512 ? std::max(sum, 0x1p-14f) : sum + 1e-20f;
    float expected = 0;
    for (uint32_t a = 0; a < k; ++a) {
      const uint32_t e = order[a];
      if (selected[r * k + a] != e) throw std::runtime_error("biased sigmoid selected the wrong expert or broke a tie");
      const float w = prob(e) / denominator * shape.routedScale;
      close(routing[r * k + a], w, 1e-6f);
      const float x = expand(input[r * latent]);
      const float g = std::min(x * gate[e], 10.f), u = std::clamp(x * up[e], -10.f, 10.f);
      const float y = expand(bf16(expand(bf16(g * sigmoid(g) * u)) * down[e]));
      expected += y * w;
    }
    close(expand(got[r * latent]), expected, std::max(2e-5f, std::abs(expected) * 0.004f));
    close(expand(got[r * latent + 1]), 0.f, 0.f);
  }
  return {{selected, selected + rows * k}, {routing, routing + rows * k}, {got, got + rows * latent}};
}

// A one-row step of Hy4's 512-expert routing selects and groups in one dispatch
// (moe_route_group_f32_e512_sigmoid_floored_biased_s0): its routes, weights and output
// row bit for bit row 0 of a two-row step of the same row, which runs the
// selection and grouping kernels apart (each row's sums alone).
void oneRowFused(Test test) {
  const Outcome one = run(test, 512, 1), two = run(test, 512, 2, true);
  if (!std::equal(one.selected.begin(), one.selected.end(), two.selected.begin()) ||
      std::memcmp(one.routing.data(), two.routing.data(), one.routing.size() * sizeof(float)) ||
      !std::equal(one.output.begin(), one.output.end(), two.output.begin()))
    throw std::runtime_error("the one-row fused selection and grouping differ from the separate kernels");
}

// Model-width activations beyond the routed expert's latent width reach the
// shared expert. Its SwiGLU is unclamped, then added by the routed-up head.
void runShared(Test test, uint32_t rows) {
  constexpr uint32_t model = 3072, latent = 1536, inner = 1536, storageRows = 128;
  const auto projection = [&](uint32_t out, uint32_t in, float value, uint32_t column = 0) {
    return ops::Projection(out, in, {{expertMatrix(test, 1, out, in, std::array{value}, column)}});
  };
  const auto gate = projection(inner, model, 16.f, model - 1);
  const auto up = projection(inner, model, 2.f, model - 1);
  const auto down = projection(model, inner, 0.5f);
  const auto routedUp = projection(model, latent, 2.f);
  const ops::ExecutionPlans plans(test.backend.capabilities(), ops::Int8Activations::On);
  const auto &linear = plans.linear();
  ops::LinearScratchSize size;
  for (const auto *weight : {&gate, &up, &down, &routedUp}) size.include(linear.scratchSize(weight->shape(), rows));
  const ops::LinearScratch scratch{test.allocate(size.input), test.allocate(size.sums), test.allocate(size.partials),
                                   test.allocate(size.counters), test.allocate(size.rotated)};
  std::vector<uint16_t> tokens(storageRows * model), latents(storageRows * latent);
  for (uint32_t row = 0; row < rows; ++row) {
    tokens[row * model + model - 1] = bf16(row % 2 == 0 ? 1.f : -1.f);
    latents[row * latent] = bf16(3.f);
  }
  const auto input = test.upload(tokens), routed = test.upload(latents);
  const auto gateScratch = test.allocate(storageRows * inner * sizeof(uint16_t));
  const auto product = test.allocate(storageRows * inner * sizeof(uint16_t));
  const auto shared = test.allocate(storageRows * model * sizeof(uint16_t));
  const auto output = test.allocate(storageRows * model * sizeof(uint16_t));
  metal::CommandGraph graph;
  linear.addGateUp(graph, {&gate, &up, &down}, {input, gateScratch, product, scratch}, rows, rows);
  linear.addProjection(graph, product, down, shared, rows, scratch);
  linear.addResidualProjection(graph, routed, routedUp, shared, output, rows, scratch);
  static_cast<void>(test.backend.submitCommandAsync(graph.command()).wait());
  const auto *values = static_cast<const uint16_t *>(output.contents());
  for (uint32_t row = 0; row < rows; ++row) {
    const float x = expand(tokens[row * model + model - 1]), g = 16.f * x;
    const float hidden = expand(bf16(g * sigmoid(g) * (2.f * x)));
    const float residual = expand(bf16(hidden * 0.5f));
    close(expand(values[row * model]), expand(bf16(6.f + residual)), 0.f);
    close(expand(values[row * model + 1]), 0.f, 0.f);
  }
}

} // namespace

int main(int argc, const char **argv) {
  @autoreleasepool {
    try {
      if (argc != 2) throw std::invalid_argument("expected a metallib");
      metal::MetalBackend backend(argv[1]);
      run({backend}, 8, 2);
      run({backend}, 512, 33);
      oneRowFused({backend});
      runShared({backend}, 2);
      runShared({backend}, 73);
      std::puts("Hy4 biased sigmoid, tie/floor, latent and full-width shared expert CPU agreement passed");
      return 0;
    } catch (const std::exception &error) {
      std::fprintf(stderr, "%s\n", error.what());
      return 1;
    }
  }
}

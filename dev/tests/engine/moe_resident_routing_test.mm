// The selections that prefer experts in memory (--expert-cache-bias) against a CPU reference, for every compiled routing.
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/MoE.h"

#include "TestBuffers.hpp"
#include "TestChecks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::require;

constexpr uint32_t kRows = 300, kInputs = 512, kTopK = 8;
constexpr float kScale = 1.5f;

struct Routing final {
  const char *kernel;
  uint32_t width;
  uint32_t shared; // slices after the top k
  bool gated, sigmoid, biased;
};
constexpr std::array kRoutings{
    Routing{"moe_route_select_f32", 256, 1, true, false, false},
    Routing{"moe_route_select_f32_e512", 512, 1, true, false, false},
    Routing{"moe_route_select_f32_sigmoid_s2", 256, 2, false, true, false},
    Routing{"moe_route_select_f32_sigmoid_biased_s0", 256, 0, false, true, true},
    Routing{"moe_route_select_f32_e512_sigmoid_biased_s0", 512, 0, false, true, true},
};
// Rows of no lane lie before, between and after them.
constexpr std::array<SplashLaneRows, 2> kLanes{{{3, 100}, {150, 120}}};
bool inLane(uint32_t row) {
  return std::ranges::any_of(kLanes, [&](const SplashLaneRows &l) { return row >= l.first && row < l.first + l.rows; });
}

struct Case final {
  Routing routing;
  uint32_t experts = 0;
  std::vector<float> scores;   // [kRows][width]
  std::vector<float> bias;     // [width], of a biased selection
  std::vector<uint32_t> slots; // [experts]

  [[nodiscard]] bool held(uint32_t expert) const { return !(slots[expert] & MOE_SLOT_ABSENT); }
  [[nodiscard]] uint32_t routes() const { return kTopK + routing.shared; }
};
struct Routes final {
  std::vector<uint32_t> selected;
  std::vector<float> weights;
  std::array<uint32_t, MOE_RESIDENT_COUNTS> counts{};
};

template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &values) {
  MetalBuffer buffer = splash::test::sharedBuffer(backend, values.size() * sizeof(T));
  std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}

// The model's own selection where `keep` is ~0u.
Routes run(MetalBackend &backend, const Case &c, float bias, uint32_t keep) {
  static const std::vector<uint16_t> input(size_t{kRows} * kInputs, 0x3E80); // BF16 0.25
  static const std::vector<float> gate(kInputs, 0.01f);
  const size_t routes = size_t{kRows} * c.routes();
  const MetalBuffer selected = upload(backend, std::vector<uint32_t>(routes, ~0u));
  const MetalBuffer weights = upload(backend, std::vector<float>(routes, -1.0f));
  const MetalBuffer counts = upload(backend, std::vector<uint32_t>(MOE_RESIDENT_COUNTS, 0));
  splash::metal::BufferList buffers{upload(backend, c.scores)};
  if (c.routing.biased) buffers.push_back(upload(backend, c.bias));
  if (c.routing.gated) buffers.insert(buffers.end(), {upload(backend, input), upload(backend, gate)});
  buffers.insert(buffers.end(), {selected, weights});
  const MoeRouteParams route{kRows, kInputs, c.experts, kTopK};
  const MoeBiasedRouteParams biased{route, kScale};
  const splash::metal::DispatchSize grid{kRows, 1, 1}, group{c.routing.width, 1, 1};
  CommandGraph graph;
  if (keep != ~0u) {
    buffers.insert(buffers.end(), {upload(backend, c.slots),
                                   upload(backend, std::vector<SplashLaneRows>(kLanes.begin(), kLanes.end())), counts});
    graph.add(std::string(c.routing.kernel) + "_resident", std::move(buffers),
              MoeResidentRouteParams{biased, bias, keep, static_cast<uint32_t>(kLanes.size())}, grid, group);
  } else if (c.routing.biased) {
    graph.add(c.routing.kernel, std::move(buffers), biased, grid, group);
  } else {
    graph.add(c.routing.kernel, std::move(buffers), route, grid, group);
  }
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  Routes out{std::vector<uint32_t>(routes), std::vector<float>(routes), {}};
  std::memcpy(out.selected.data(), selected.contents(), routes * sizeof(uint32_t));
  std::memcpy(out.weights.data(), weights.contents(), routes * sizeof(float));
  std::memcpy(out.counts.data(), counts.contents(), sizeof(out.counts));
  return out;
}

// The rule on the CPU: a row's experts in rank order, by the keys the model ranks (`own`).
std::array<uint32_t, kTopK> pick(const Case &c, const std::vector<float> &own, float bias, uint32_t keep) {
  std::array<uint32_t, kTopK> winners{};
  std::vector<bool> taken(c.experts);
  for (uint32_t rank = 0; rank < kTopK; ++rank) {
    float best = -std::numeric_limits<float>::infinity();
    for (uint32_t expert = 0; expert < c.experts; ++expert) {
      const float key = rank >= keep && c.held(expert) ? own[expert] + bias : own[expert];
      if (!taken[expert] && key > best) {
        best = key;
        winners[rank] = expert;
      }
    }
    taken[winners[rank]] = true;
  }
  return winners;
}

// Checks the routes at `bias` and `keep` and returns how many of the lanes' the bias swapped.
uint64_t check(MetalBackend &backend, const Case &c, const Routes &stock, float bias, uint32_t keep, std::string name) {
  name += std::string(" ") + c.routing.kernel + " bias " + std::to_string(bias) + " keep " + std::to_string(keep);
  const Routes got = run(backend, c, bias, keep);
  const bool lacks = std::ranges::any_of(c.slots, [](uint32_t slot) { return slot & MOE_SLOT_ABSENT; });
  uint64_t counted = 0, swapped = 0;
  for (uint32_t row = 0; row < kRows; ++row) {
    const size_t at = size_t{row} * c.routes();
    // A biased selection's own keys come from the GPU's sigmoid, so its case uses scores far enough apart.
    const float *logits = c.scores.data() + size_t{row} * c.routing.width;
    const auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    std::vector<float> own(c.experts);
    for (uint32_t expert = 0; expert < c.experts; ++expert)
      own[expert] = c.routing.biased ? sigmoid(logits[expert]) + c.bias[expert] : logits[expert];
    const auto want = pick(c, own, bias, keep), best = pick(c, own, 0, kTopK);
    std::array<double, kTopK> share{};
    double sum = 0;
    for (uint32_t rank = 0; rank < kTopK; ++rank) {
      require(got.selected[at + rank] == want[rank], name + ": another expert than the rule's at row " +
                                                         std::to_string(row) + " rank " + std::to_string(rank));
      if (rank < keep)
        require(got.selected[at + rank] == stock.selected[at + rank], name + ": a rank below keep changed");
      share[rank] = c.routing.sigmoid ? sigmoid(logits[want[rank]]) : std::exp(double(logits[want[rank]]));
      sum += share[rank];
    }
    for (uint32_t rank = 0; rank < kTopK; ++rank)
      require(std::fabs(got.weights[at + rank] - share[rank] / sum * (c.routing.biased ? kScale : 1.0f)) < 3e-6,
              name + ": a weight is not of the experts' own scores");
    for (uint32_t slice = kTopK; slice < c.routes(); ++slice)
      require(got.selected[at + slice] == stock.selected[at + slice] &&
                  got.weights[at + slice] == stock.weights[at + slice],
              name + ": a shared slice's route changed");
    if (!inLane(row) || !lacks) continue;
    counted += kTopK;
    swapped += std::ranges::count_if(want, [&](uint32_t e) { return std::ranges::find(best, e) == best.end(); });
  }
  require(got.counts[MOE_RESIDENT_ROUTES] == counted && got.counts[MOE_RESIDENT_SWAPPED] == swapped,
          name + ": counted " + std::to_string(got.counts[MOE_RESIDENT_SWAPPED]) + " of " +
              std::to_string(got.counts[MOE_RESIDENT_ROUTES]) + " routes swapped, not " + std::to_string(swapped) +
              " of " + std::to_string(counted));
  if (bias == 0 || keep >= kTopK || !lacks)
    require(got.selected == stock.selected && got.weights == stock.weights, name + ": not the model's own routes");
  return swapped;
}

Case makeCase(const Routing &routing, uint32_t experts, double held, float step, uint32_t seed) {
  std::mt19937 random(seed);
  std::normal_distribution<float> normal(0.0f, 1.5f);
  std::uniform_real_distribution<float> offset(-0.1f, 0.1f);
  std::bernoulli_distribution resident(held);
  Case c{routing, experts, {}, {}, {}};
  c.scores.resize(size_t{kRows} * routing.width);
  for (float &score : c.scores) score = step > 0 ? std::round(normal(random) / step) * step : normal(random);
  if (routing.biased) {
    c.bias.resize(routing.width);
    for (float &bias : c.bias) bias = offset(random);
  }
  for (uint32_t expert = 0; expert < experts; ++expert) c.slots.push_back(resident(random) ? expert : MOE_SLOT_ABSENT);
  return c;
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: moe_resident_routing_test <metallib>\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      uint32_t seed = 1;
      for (const Routing &routing : kRoutings) {
        std::vector<std::pair<std::string, Case>> cases;
        cases.emplace_back("a third held", makeCase(routing, routing.width, 0.38, 0, seed++));
        cases.emplace_back("all held", makeCase(routing, routing.width, 1, 0, seed++));
        cases.emplace_back("none held", makeCase(routing, routing.width, 0, 0, seed++));
        cases.emplace_back("fewer experts", makeCase(routing, routing.width / 2 + 5, 0.38, 0, seed++));
        // Equal keys go to the lower expert; sums of a sigmoid and an offset are not exact ones.
        if (!routing.biased) cases.emplace_back("ties", makeCase(routing, routing.width, 0.38, 0.5f, seed++));
        for (const auto &[name, c] : cases) {
          const Routes stock = run(backend, c, 0, ~0u);
          uint64_t last = 0;
          for (const float bias : {0.0f, 0.05f, 0.3f, 2.0f})
            for (const uint32_t keep : {1u, 4u, 8u}) {
              const uint64_t swapped = check(backend, c, stock, bias, keep, name);
              if (keep != 4) continue;
              require(swapped >= last, name + ": a higher bias swapped fewer routes");
              last = swapped;
            }
          if (name == "a third held") require(last, name + ": the highest bias swapped nothing");
        }
      }
      std::cout << "moe_resident_routing_test: PASS\n";
    } catch (const std::exception &error) {
      std::cerr << "FAIL: " << error.what() << '\n';
      return 1;
    }
  }
  return 0;
}

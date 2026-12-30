#include "TestChecks.hpp"
#include "benchmarks/ExpertRouting.hpp"
#include "benchmarks/WeightCensus.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace splash;

namespace {

// Only the fourth row visits experts 2 and 3: a reader that skips no shared expert's id loses that row.
void checkRouting(uint32_t shared) {
  constexpr MoeGroupParams params{4, 2, 8, 256, 0, 0, 0, 1, 0, 0};
  std::vector<uint32_t> ids;
  for (const uint32_t first : {0U, 0U, 0U, 2U}) {
    ids.push_back(first);
    ids.push_back(first + 1);
    for (uint32_t slice = 0; slice < shared; ++slice) ids.push_back(params.experts + slice);
  }
  metal::DispatchSnapshot snapshot;
  snapshot.parameters.resize(sizeof(params));
  std::memcpy(snapshot.parameters.data(), &params, sizeof(params));
  snapshot.buffer.resize(ids.size() * sizeof(uint32_t));
  std::memcpy(snapshot.buffer.data(), ids.data(), snapshot.buffer.size());
  const auto profile = [&] { return benchmark::routingOf({&snapshot, 1}, params.top_k + shared, params.rows); };
  const auto routing = profile();
  test::require(routing.distinctByVisit.size() == 1 && routing.rows == 4 && routing.topK == 2, "wrong routed row counts");
  test::require(routing.distinct == 4 && routing.byRoutes == std::array{2., 2., 0., 0., 0.},
                "shared slices changed the routed expert histogram");
  const auto partial = benchmark::routingOf({&snapshot, 1}, params.top_k + shared, 3);
  test::require(partial.rows == 3 && partial.distinct == 2 && partial.byRoutes == std::array{0., 2., 0., 0., 0.},
                "counted the unverified tail of a step");
  test::rejects([&] { benchmark::routingOf({&snapshot, 1}, params.top_k + shared, params.rows + 1); },
                "invalid MoE routing dimensions", "accepted more verified rows than the dispatch holds");
  test::rejects([&] { benchmark::routingOf({&snapshot, 1}, params.top_k - 1, params.rows); },
                "short MoE selection", "accepted a stride shorter than top_k");
  // Two layers with different expert sizes. Only the first routes to four distinct experts.
  std::array visits{snapshot, snapshot};
  std::memcpy(visits[1].buffer.data() + 3 * (params.top_k + shared) * sizeof(uint32_t), snapshot.buffer.data(),
              params.top_k * sizeof(uint32_t));
  const auto both = benchmark::routingOf(visits, params.top_k + shared, params.rows);
  test::require(both.expertBytes(std::array<uint64_t, 2>{256, 128}) == 4 * 256 + 2 * 128,
                "routed bytes did not follow the selected experts and format of each visit");
  test::rejects([&] { static_cast<void>(both.expertBytes({})); }, "MoE visit count changed",
                "accepted a missing expert size");
  snapshot.buffer.pop_back();
  test::rejects(profile, "short MoE selection", "accepted a truncated selection");
}

void checkBoundWeights() {
  using View = benchmark::WeightCensus::View;
  std::array<uint8_t, 128> storage{};
  const std::span bytes(storage);
  const std::array<model::WeightImages::Contents, 5> images{{
      {"target/layer-2.bin", bytes.first(32)},
      {"target/head.bin", bytes.subspan(32, 32)},
      {"draft/model.bin", bytes.subspan(64, 16)},
      {"target/embedding.bin", bytes.subspan(80, 32)},
      {"loop/adapter.bin", bytes.subspan(112, 8)},
  }};
  // An aliased plane, a second view at the end of a layer, the draft, an embedding and an activation.
  const std::array views{View{&bytes[0], 16}, View{&bytes[0], 16}, View{&bytes[24], 8},
                         View{&bytes[64], 8}, View{&bytes[80], 32}, View{&bytes[120], 8}};
  benchmark::WeightCensus census;
  census.addDispatch(images, views);
  const std::array loop{View{&bytes[112], 8}};
  census.addDispatch(images, loop);
  const std::array head{View{&bytes[32], 32}};
  census.addDispatch(images, head);
  census.addDispatch(images, head);
  test::require(census.layers == 32 && census.head == 64 && census.draft == 8 && census.total() == 104,
                "weight census lost a dispatch or counted an alias, embedding or activation");
}

} // namespace

int main() {
  try {
    for (uint32_t shared : {0U, 1U, 2U}) checkRouting(shared);
    checkBoundWeights();
    std::cout << "expert_routing_test: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}

#include "TestChecks.hpp"
#include "benchmarks/ExpertRouting.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace splash;

namespace {

// Only the fourth row visits experts 2 and 3. Reading the first eight ids
// contiguously loses that row when a shared expert follows each pair.
void checkRouting(uint32_t shared) {
  constexpr MoeGroupParams params{4, 2, 8, 256, 0, 0, 0, 1, 0};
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
  test::require(routing.visits == 1 && routing.rows == 4 && routing.topK == 2, "wrong routed row counts");
  test::require(routing.distinct == 4 && routing.byRoutes == std::array{2., 2., 0., 0., 0.},
                "shared slices changed the routed expert histogram");
  const auto partial = benchmark::routingOf({&snapshot, 1}, params.top_k + shared, 3);
  test::require(partial.rows == 3 && partial.distinct == 2 && partial.byRoutes == std::array{0., 2., 0., 0., 0.},
                "counted the unverified tail of a step");
  test::rejects([&] { benchmark::routingOf({&snapshot, 1}, params.top_k + shared, params.rows + 1); },
                "invalid MoE routing dimensions", "accepted more verified rows than the dispatch holds");
  test::rejects([&] { benchmark::routingOf({&snapshot, 1}, params.top_k - 1, params.rows); },
                "short MoE selection", "accepted a stride shorter than top_k");
  snapshot.buffer.pop_back();
  test::rejects(profile, "short MoE selection", "accepted a truncated selection");
}

} // namespace

int main() {
  try {
    for (uint32_t shared : {0U, 1U, 2U}) checkRouting(shared);
    std::cout << "expert_routing_test: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}

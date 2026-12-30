#pragma once

#include "metal/BackendInstrumentation.hpp"
#include "metal/abi/MoE.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace splash::benchmark {

// Past 8 routes an expert needs a second 8-row tile.
constexpr std::array<uint32_t, 4> kRouteBins{1, 4, 8, 16};
struct Routing final {
  std::vector<uint32_t> distinctByVisit;
  uint32_t rows = 0, topK = 0;
  double distinct = 0.0;
  std::array<double, kRouteBins.size() + 1> byRoutes{};

  // Each visit reads its own format. Counting a slot once covers every row that chose it.
  [[nodiscard]] uint64_t expertBytes(std::span<const uint64_t> slotBytes) const {
    if (slotBytes.size() != distinctByVisit.size()) throw std::runtime_error("MoE visit count changed");
    return std::inner_product(slotBytes.begin(), slotBytes.end(), distinctByVisit.begin(), uint64_t{0});
  }
};

// A streamed prefetch's extra route selections never reach a grouping.
inline Routing routingOf(std::span<const metal::DispatchSnapshot> snapshots, uint32_t routesPerToken,
                         uint32_t verifiedRows) {
  Routing routing;
  for (const metal::DispatchSnapshot &snapshot : snapshots) {
    MoeGroupParams params{};
    if (snapshot.parameters.size() < sizeof(params)) throw std::runtime_error("short MoE routing parameters");
    std::memcpy(&params, snapshot.parameters.data(), sizeof(params));
    if (!verifiedRows || verifiedRows > params.rows || !params.top_k || params.top_k > params.experts)
      throw std::runtime_error("invalid MoE routing dimensions");
    routing.rows = verifiedRows;
    routing.topK = params.top_k;
    // A row holds its routed ids, then the shared slices.
    const uint64_t ids = uint64_t{params.rows} * routesPerToken;
    if (routesPerToken < params.top_k || snapshot.buffer.size() / sizeof(uint32_t) < ids)
      throw std::runtime_error("short MoE selection");
    // Lanes are packed; a grouping ignores the step's unused tail.
    std::vector<uint32_t> selected(uint64_t{verifiedRows} * params.top_k);
    for (uint64_t row = 0; row < verifiedRows; ++row) {
      const auto *source = snapshot.buffer.data() + row * routesPerToken * sizeof(uint32_t);
      std::memcpy(selected.data() + row * params.top_k, source, params.top_k * sizeof(uint32_t));
    }
    std::sort(selected.begin(), selected.end());
    uint32_t &distinct = routing.distinctByVisit.emplace_back();
    for (size_t first = 0; first < selected.size();) {
      size_t last = first;
      while (last < selected.size() && selected[last] == selected[first]) ++last;
      const auto routes = static_cast<uint32_t>(last - first);
      routing.byRoutes[std::ranges::lower_bound(kRouteBins, routes) - kRouteBins.begin()] += 1.0;
      ++distinct;
      first = last;
    }
  }
  if (!snapshots.empty()) {
    routing.distinct = std::accumulate(routing.distinctByVisit.begin(), routing.distinctByVisit.end(), 0.0) /
                       double(snapshots.size());
    for (double &bin : routing.byRoutes) bin /= double(snapshots.size());
  }
  return routing;
}

} // namespace splash::benchmark

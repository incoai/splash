#pragma once

#include "metal/BackendInstrumentation.hpp"
#include "metal/abi/MoE.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace splash::benchmark {

// A cycle's mean distinct routed experts per MoE visit and their histogram
// by routes per expert. Past 8 routes an expert needs a second 8-row tile.
constexpr std::array<uint32_t, 4> kRouteBins{1, 4, 8, 16};
struct Routing final {
  size_t visits = 0;
  uint32_t rows = 0, topK = 0;
  double distinct = 0.0;
  std::array<double, kRouteBins.size() + 1> byRoutes{};
};

// Decode groupings consume real selections. The extra route selections for
// streaming prefetch never reach them.
inline Routing routingOf(std::span<const metal::DispatchSnapshot> snapshots, uint32_t routesPerToken,
                         uint32_t verifiedRows) {
  Routing routing;
  double distinct = 0.0;
  for (const metal::DispatchSnapshot &snapshot : snapshots) {
    MoeGroupParams params{};
    if (snapshot.parameters.size() < sizeof(params)) throw std::runtime_error("short MoE routing parameters");
    std::memcpy(&params, snapshot.parameters.data(), sizeof(params));
    if (!verifiedRows || verifiedRows > params.rows || !params.top_k || params.top_k > params.experts)
      throw std::runtime_error("invalid MoE routing dimensions");
    routing.rows = verifiedRows;
    routing.topK = params.top_k;
    // A row holds the routed ids followed by the shared slices. Qwen4-35B
    // selects 8 routed experts but the next row starts 9 ids later.
    const uint64_t ids = uint64_t{params.rows} * routesPerToken;
    if (routesPerToken < params.top_k || snapshot.buffer.size() / sizeof(uint32_t) < ids)
      throw std::runtime_error("short MoE selection");
    // The selector packs lanes consecutively. The grouping ignores the
    // unused tail of a step when the draft did not fill its row budget.
    std::vector<uint32_t> selected(uint64_t{verifiedRows} * params.top_k);
    for (uint64_t row = 0; row < verifiedRows; ++row) {
      const auto *source = snapshot.buffer.data() + row * routesPerToken * sizeof(uint32_t);
      std::memcpy(selected.data() + row * params.top_k, source, params.top_k * sizeof(uint32_t));
    }
    std::sort(selected.begin(), selected.end());
    for (size_t first = 0; first < selected.size();) {
      size_t last = first;
      while (last < selected.size() && selected[last] == selected[first]) ++last;
      const auto routes = static_cast<uint32_t>(last - first);
      routing.byRoutes[std::ranges::lower_bound(kRouteBins, routes) - kRouteBins.begin()] += 1.0;
      distinct += 1.0;
      first = last;
    }
  }
  routing.visits = snapshots.size();
  if (routing.visits) {
    routing.distinct = distinct / double(routing.visits);
    for (double &bin : routing.byRoutes) bin /= double(routing.visits);
  }
  return routing;
}

} // namespace splash::benchmark

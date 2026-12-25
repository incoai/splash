#pragma once

#include "metal/MetalBackend.hpp"

#include <cstddef>
#include <map>
#include <span>
#include <stdexcept>
#include <string>

namespace splash::benchmark {

// A chain consumes the counters its grouping zeros. Keep both and any gather in one command.
inline size_t replayUnit(std::span<const metal::ComputeDispatch> remaining) {
  const auto chained = [](const std::string &name) {
    return name.starts_with("moe_expert_") && name.find("_chained") != std::string::npos;
  };
  const auto &first = remaining.front();
  if (chained(first.pipelineName)) throw std::logic_error("chained expert replay without grouping");
  if (!first.pipelineName.starts_with("moe_group_routes")) return 1;
  const size_t next = remaining.size() > 1 && remaining[1].pipelineName == "moe_gather_rows" ? 2 : 1;
  if (remaining.size() <= next || !chained(remaining[next].pipelineName)) return 1;
  if (first.buffers.size() < 3 || !first.buffers[2].buffer.sameView(remaining[next].indirectThreadgroups.buffer) ||
      (next == 2 && (remaining[1].buffers.size() < 4 ||
                     !first.buffers[2].buffer.sameView(remaining[1].buffers[3].buffer))))
    throw std::logic_error("expert replay tile count mismatch");
  return next + 1;
}

inline std::string replayLabel(std::span<const metal::ComputeDispatch> unit) {
  return (unit.size() == 1 ? "" : unit.size() == 2 ? "group+" : "group+gather+") + unit.back().pipelineName;
}

// GPU seconds per replay unit.
inline std::map<std::string, double>
replayDispatches(metal::MetalBackend &backend,
                 std::span<const metal::ComputeDispatch> dispatches) {
  std::map<std::string, double> seconds;
  while (!dispatches.empty()) {
    const auto unit = dispatches.first(replayUnit(dispatches));
    seconds[replayLabel(unit)] += backend.submitCommandAsync(unit).wait().gpuSeconds;
    dispatches = dispatches.subspan(unit.size());
  }
  return seconds;
}

} // namespace splash::benchmark

#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/MoE.hpp"

#include <functional>
#include <optional>

namespace splash::test {

// One step of a MoE block as the runtime composes it (QwenTarget's layers).
inline void addMoeStep(metal::CommandGraph &graph, const ops::MoeBuffers &buffers,
                       const ops::BlockMoeWeights &weights, const ops::MoePlan &plan) {
  ops::MoE::addRouting(graph, buffers, weights, plan);
  if (weights.loads()) {
    const ops::MoeLoadPart part{&buffers, &plan};
    const std::optional<uint32_t> nextBlock =
        weights.streamBlock + 1 < weights.stream->blocks() ? std::optional<uint32_t>(weights.streamBlock + 1)
                                                           : std::nullopt;
    const std::function<void()> resident = [&] { ops::MoE::addResident(graph, buffers, weights, plan); };
    weights.stream->addLoad(graph, {&part, 1}, weights.streamBlock, nextBlock, {&resident, 1});
  }
  ops::MoE::addRouted(graph, buffers, weights, plan);
}

} // namespace splash::test

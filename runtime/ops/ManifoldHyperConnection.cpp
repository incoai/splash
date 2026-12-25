#include "ops/ManifoldHyperConnection.hpp"

#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {

void ManifoldHyperConnection::addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding,
                                      metal::MetalBuffer streams, ManifoldHyperShape shape, uint32_t rows) {
  constexpr uint32_t kThreads = MHC_THREADS;
  if (!rows || !shape.hidden || shape.hidden > MHC_MAX_HIDDEN || !shape.iterations)
    throw std::invalid_argument("invalid manifold hyper-connection shape");
  requireBytes(embedding, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection embedding");
  requireBytes(streams, uint64_t{rows} * shape.width() * sizeof(float), "manifold hyper-connection streams");
  graph.add("mhc_init", {std::move(embedding), std::move(streams)},
            ManifoldHyperParams{rows, shape.hidden, shape.iterations, shape.hcEpsilon, shape.normEpsilon},
            {rows, (shape.hidden + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops

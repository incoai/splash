#include "diffusion/ControlNet.hpp"

#include "ParallelFor.hpp"

#include <Accelerate/Accelerate.h>

#include <format>
#include <stdexcept>
#include <utility>

namespace splash::diffusion {

void ControlRows::add(metal::CommandGraph &graph, const Block &block, const BlockWeights &weights,
                      const metal::MetalBuffer &modulation, const BlockRows &rows, const metal::MetalBuffer &to,
                      const metal::MetalBuffer &classes, const KeyRuns &runs) const {
  block.add(graph, weights, modulation, rows, nullptr, runs);
  if (weights.after)
    block.addLayer(graph, weights.after, rows.residual, to, {strength, classes ? classes : rows.classes, 0}, rows.rows);
}

ControlRows controlRows(metal::MetalBackend &backend, const Control &control, AffineMap in, const BlockRows &own,
                        uint32_t classes) {
  const size_t hidden = in.outputs();
  ControlRows made{{control.values.begin(), control.values.end()},
                   std::move(in),
                   gateModulation(backend, std::vector(hidden, control.strength), std::vector(hidden, 0.0f), classes),
                   own};
  made.rows.residual =
      backend.allocateBuffer(own.rows * hidden * sizeof(float), metal::BufferStorage::Shared, "ControlNet rows");
  return made;
}

void requireRows(const Control &control, uint32_t rows, size_t width) {
  if (control.values.size() != rows * width)
    throw std::invalid_argument(std::format("a ControlNet goes by {} rows of {} values each, not by {} values", rows,
                                            width, control.values.size()));
}

void startBeside(const AffineMap &in, std::span<const float> values, std::span<const float> own, std::span<float> to) {
  const size_t hidden = in.outputs();
  in.apply(values.data(), to.size() / hidden, to.data());
  parallelFor(to.size() / hidden, [&](size_t row, unsigned) {
    float *const values = &to[row * hidden];
    vDSP_vadd(values, 1, &own[row * hidden], 1, values, 1, hidden);
  });
}

void startBeside(std::span<const float> row, std::span<const float> own, std::span<float> to) {
  for (size_t i = 0; i < to.size(); ++i) to[i] = own[i] + row[i % row.size()];
}

ControlOrder::ControlOrder(uint32_t own, std::span<const Net> nets) {
  for (const Net &net : nets)
    for (size_t block = 0; block < net.after.size(); ++block)
      if (net.after[block] >= own || (block && net.after[block] <= net.after[block - 1]))
        throw std::invalid_argument(
            std::format("a ControlNet's block cannot follow block {} of {}", net.after[block], own));
  std::vector<uint32_t> next(nets.size());
  for (uint32_t block = 0; block < own; ++block) {
    turns_.push_back({.block = block});
    indices_.push_back(block);
    for (uint32_t net = 0; net < nets.size(); ++net) {
      uint32_t &at = next[net];
      if (at == nets[net].after.size() || nets[net].after[at] != block) continue;
      turns_.push_back({net, at});
      indices_.push_back(nets[net].first + at++);
    }
  }
}

} // namespace splash::diffusion

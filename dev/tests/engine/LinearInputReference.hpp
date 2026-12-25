#pragma once

// The input table a producer can write for its consumer, prepared by the consumer's own kernel: the reference the Metal
// tests hold those producers to, byte for byte.

#include "metal/CommandGraph.hpp"
#include "ops/Linear.hpp"

#include <cstdint>
#include <stdexcept>

namespace splash::test {

// With the dispatch that Linear::addGgufRegister issues when no producer wrote the table.
inline void addReferencePreparation(metal::CommandGraph &graph, ops::LinearInput layout,
                                    const metal::MetalBuffer &input,
                                    const metal::MetalBuffer &table,
                                    const metal::MetalBuffer &sums, uint32_t width,
                                    uint32_t lanes) {
  if (layout == ops::LinearInput::Plain)
    throw std::invalid_argument("a plain input has no table to prepare");
  graph.add("decode_linear_gguf_prepare", {input, table, sums}, width, {width / 32, lanes, 1}, {128, 1, 1});
}

} // namespace splash::test

#include "ops/DeltaProduct.hpp"

#include "ops/BufferExtent.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace splash::ops {

void DeltaProduct::add(metal::CommandGraph &graph, const DeltaProductWeights &w, const DeltaProductState &s,
                       const DeltaProductBuffers &b, uint32_t rows, bool capture) {
  if (!rows || rows > UINT32_MAX / GDP_K - GDP_TAPS)
    throw std::invalid_argument("invalid delta product row count");
  const uint32_t snapshots = capture ? rows : 1;
  for (uint32_t i = 0; i < widths.size(); ++i) {
    const uint64_t width = widths[i];
    requireBytes(w.convolution[i], width * GDP_TAPS * 2, "delta convolution");
    requireBytes(s.history[i], width * (GDP_TAPS - 1) * 2 * snapshots, "delta carry");
    requireBytes(b.projected[i], width * rows * 2, "delta projection");
    requireBytes(b.convolved[i], width * rows * 4, "delta convolved");
  }
  requireBytes(w.logA, GDP_HEADS * 2, "delta log A");
  requireBytes(w.bias, GDP_HEADS * 2, "delta bias");
  requireBytes(w.norm, GDP_OUTPUT * 2, "delta norm");
  requireBytes(s.memory, stateBytes * snapshots, "delta state");
  const uint64_t heads = uint64_t{rows} * GDP_HEADS;
  requireBytes(b.strength, heads * GDP_STEPS * 2, "delta strength");
  requireBytes(b.decay, heads * 2, "delta decay");
  requireBytes(b.gate, heads * GDP_VALUE * 2, "delta gate");
  requireBytes(b.recurrent, heads * GDP_VALUE * 4, "delta recurrent");
  requireBytes(b.output, heads * GDP_VALUE * 2, "delta output");

  for (uint32_t i = 0; i < widths.size(); ++i) {
    const DeltaConvParams p{rows, widths[i], i == 2 ? GDP_VALUE : GDP_KEY,
                            i == 0 ? 1.0F / std::sqrt(float(GDP_KEY)) : i == 1 ? 1.0F : 0.0F, snapshots};
    graph.add("delta_conv", {b.projected[i], s.history[i], w.convolution[i], b.convolved[i]}, p,
              {p.width / p.head_width, rows, 1}, {p.head_width, 1, 1});
    graph.add("delta_carry", {b.projected[i], s.history[i]}, p, {p.width / 128, 1, 1}, {128, 1, 1});
  }
  graph.add("delta_product", {b.convolved[0], b.convolved[1], b.convolved[2], b.strength, b.decay, w.logA, w.bias,
                              s.memory, b.recurrent},
            DeltaScanParams{rows, snapshots}, {GDP_OUTPUT / 4, 1, 1}, {128, 1, 1});
  graph.add("delta_gate", {b.recurrent, b.gate, w.norm, b.output}, {heads, 1, 1}, {GDP_VALUE, 1, 1});
}

void DeltaProduct::commit(const DeltaProductState &state, uint32_t acceptedRows) {
  if (!acceptedRows) throw std::invalid_argument("empty verified prefix");
  if (acceptedRows == 1) return;
  auto keep = [&](const metal::MetalBuffer &b, uint64_t bytes) {
    requireBytes(b, bytes * acceptedRows, "delta snapshot");
    auto *base = static_cast<uint8_t *>(b.contents());
    std::memcpy(base, base + (acceptedRows - 1) * bytes, bytes);
  };
  keep(state.memory, stateBytes);
  for (uint32_t i = 0; i < widths.size(); ++i)
    keep(state.history[i], widths[i] * (GDP_TAPS - 1) * 2);
}

} // namespace splash::ops

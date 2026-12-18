#include "ops/DeltaProduct.hpp"

#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace splash::ops {

void DeltaProduct::add(metal::CommandGraph &graph, const DeltaProductWeights &w, DeltaProductState &s,
                       const DeltaProductBuffers &b, uint32_t rows, bool capture) {
  if (!rows || rows > UINT32_MAX / GDP_K - GDP_TAPS)
    throw std::invalid_argument("invalid delta product row count");
  const uint32_t snapshots = capture ? rows : 1;
  const uint32_t requiredSlots = std::max(snapshots, s.slot + 1);
  const bool usePacked = static_cast<bool>(b.packed);
  if (usePacked) requireBytes(b.packed, uint64_t{rows} * GDP_PACKED_WIDTH * 2, "delta packed projection");
  for (uint32_t i = 0; i < widths.size(); ++i) {
    const uint64_t width = widths[i];
    requireBytes(w.convolution[i], width * GDP_TAPS * 2, "delta convolution");
    requireBytes(s.history[i], width * (GDP_TAPS - 1) * 2 * requiredSlots, "delta carry");
    if (!usePacked) requireBytes(b.projected[i], width * rows * 2, "delta projection");
    requireBytes(b.convolved[i], width * rows * 4, "delta convolved");
  }
  requireBytes(w.logA, GDP_HEADS * 2, "delta log A");
  requireBytes(w.bias, GDP_HEADS * 2, "delta bias");
  requireBytes(w.norm, GDP_OUTPUT * 2, "delta norm");
  requireBytes(s.memory, stateBytes * requiredSlots, "delta state");
  const uint64_t heads = uint64_t{rows} * GDP_HEADS;
  if (!usePacked) {
    requireBytes(b.strength, heads * GDP_STEPS * 2, "delta strength");
    requireBytes(b.decay, heads * 2, "delta decay");
    requireBytes(b.gate, heads * GDP_VALUE * 2, "delta gate");
  }
  requireBytes(b.recurrent, heads * GDP_VALUE * 4, "delta recurrent");
  requireBytes(b.output, heads * GDP_VALUE * 2, "delta output");

  const uint32_t readSlot = s.slot;
  if (usePacked) {
    const DeltaConvParams p{rows, 0u, 0u, 1.0F / std::sqrt(float(GDP_KEY)), snapshots, readSlot, GDP_PACKED_WIDTH, 0u};
    if (rows <= 8) {
      graph.add("delta_conv_carry_qkv",
                {b.packed, s.history[0], s.history[1], s.history[2], w.convolution[0], w.convolution[1],
                 w.convolution[2], b.convolved[0], b.convolved[1], b.convolved[2]},
                p, {GDP_HEADS + 2u * GDP_HEADS * GDP_STEPS, 1, 1}, {GDP_KEY, 1, 1});
    } else {
      graph.add("delta_conv_qkv",
                {b.packed, s.history[0], s.history[1], s.history[2], w.convolution[0], w.convolution[1],
                 w.convolution[2], b.convolved[0], b.convolved[1], b.convolved[2]},
                p, {GDP_HEADS + 2u * GDP_HEADS * GDP_STEPS, (rows + 31u) / 32u, 1}, {GDP_KEY, 1, 1});
      graph.add("delta_carry_qkv", {b.packed, s.history[0], s.history[1], s.history[2]}, p,
                {(GDP_Q + GDP_K + GDP_V) / 128u, 1, 1}, {128, 1, 1});
    }
  } else {
    for (uint32_t i = 0; i < widths.size(); ++i) {
      const DeltaConvParams p{rows, widths[i], i == 2 ? GDP_VALUE : GDP_KEY,
                              i == 0 ? 1.0F / std::sqrt(float(GDP_KEY)) : i == 1 ? 1.0F : 0.0F, snapshots, readSlot,
                              widths[i], 0u};
      graph.add("delta_conv", {b.projected[i], s.history[i], w.convolution[i], b.convolved[i]}, p,
                {p.width / p.head_width, rows, 1}, {p.head_width, 1, 1});
      graph.add("delta_carry", {b.projected[i], s.history[i]}, p, {p.width / 128, 1, 1}, {128, 1, 1});
    }
  }
  const DeltaScanParams scan{rows,
                             snapshots,
                             readSlot,
                             usePacked ? GDP_PACKED_WIDTH : GDP_HEADS * GDP_STEPS,
                             usePacked ? GDP_PACKED_BETA_OFFSET : 0u,
                             usePacked ? GDP_PACKED_WIDTH : GDP_HEADS,
                             usePacked ? GDP_PACKED_DECAY_OFFSET : 0u,
                             usePacked ? GDP_PACKED_WIDTH : GDP_OUTPUT,
                             usePacked ? GDP_PACKED_GATE_OFFSET : 0u};
  if (rows <= 16) {
    graph.add("delta_product_gate",
              {b.convolved[0], b.convolved[1], b.convolved[2], usePacked ? b.packed : b.strength,
               usePacked ? b.packed : b.decay, w.logA, w.bias, s.memory, usePacked ? b.packed : b.gate, w.norm,
               b.output},
              scan, {GDP_HEADS, 1, 1}, {256, 1, 1});
  } else {
    graph.add("delta_product",
              {b.convolved[0], b.convolved[1], b.convolved[2], usePacked ? b.packed : b.strength,
               usePacked ? b.packed : b.decay, w.logA, w.bias, s.memory, b.recurrent},
              scan, {GDP_HEADS * (GDP_VALUE / 16u), 1, 1}, {128, 1, 1});
    const DeltaGateParams gateParams{usePacked ? GDP_PACKED_WIDTH : GDP_OUTPUT,
                                     usePacked ? GDP_PACKED_GATE_OFFSET : 0u};
    graph.add("delta_gate", {b.recurrent, usePacked ? b.packed : b.gate, w.norm, b.output}, gateParams,
              {heads, 1, 1}, {GDP_VALUE, 1, 1});
  }
  if (!capture) s.slot = 0;
}

void DeltaProduct::addBatch(metal::CommandGraph &graph, const DeltaProductWeights &w,
                            std::span<const DeltaBatchLane> lanes, const DeltaProductBuffers &b, uint32_t totalRows) {
  if (lanes.empty() || lanes.size() > GDP_MAX_BATCH_LANES || !totalRows || !b.packed)
    throw std::invalid_argument("invalid delta product batch");
  requireBytes(b.packed, uint64_t{totalRows} * GDP_PACKED_WIDTH * 2, "delta batch packed");
  for (uint32_t i = 0; i < widths.size(); ++i) {
    requireBytes(w.convolution[i], uint64_t{widths[i]} * GDP_TAPS * 2, "delta convolution");
    requireBytes(b.convolved[i], uint64_t{totalRows} * widths[i] * 4, "delta batch convolved");
  }
  requireBytes(w.logA, GDP_HEADS * 2, "delta log A");
  requireBytes(w.bias, GDP_HEADS * 2, "delta bias");
  requireBytes(w.norm, GDP_OUTPUT * 2, "delta norm");
  requireBytes(b.output, uint64_t{totalRows} * GDP_OUTPUT * 2, "delta batch output");

  DeltaBatchConvParams cp{static_cast<uint32_t>(lanes.size()), 1.0F / std::sqrt(float(GDP_KEY)), {}};
  DeltaBatchScanParams sp{static_cast<uint32_t>(lanes.size()), {}};
  auto histAddrs = std::make_shared<std::vector<metal::MetalBuffer>>();
  auto memAddrs = std::make_shared<std::vector<metal::MetalBuffer>>();
  histAddrs->reserve(lanes.size() * 3);
  memAddrs->reserve(lanes.size());
  for (size_t l = 0; l < lanes.size(); ++l) {
    const auto &lane = lanes[l];
    if (!lane.state || !lane.rows || lane.rows > 8 || lane.rowOffset + lane.rows > totalRows)
      throw std::invalid_argument("invalid delta product batch lane");
    auto &s = *lane.state;
    const uint32_t snapshots = lane.capture ? lane.rows : 1u;
    const uint32_t requiredSlots = std::max(snapshots, s.slot + 1u);
    for (uint32_t i = 0; i < widths.size(); ++i) {
      requireBytes(s.history[i], uint64_t{widths[i]} * (GDP_TAPS - 1) * 2 * requiredSlots, "delta carry");
      histAddrs->push_back(s.history[i]);
    }
    requireBytes(s.memory, stateBytes * requiredSlots, "delta state");
    memAddrs->push_back(s.memory);
    const DeltaLaneMeta meta{lane.rowOffset, lane.rows, snapshots, s.slot};
    cp.lane[l] = meta;
    sp.lane[l] = meta;
    if (!lane.capture) s.slot = 0;
  }
  const uint32_t nLanes = static_cast<uint32_t>(lanes.size());
  graph.add("delta_conv_carry_qkv_batch",
            {b.packed, w.convolution[0], w.convolution[1], w.convolution[2], b.convolved[0], b.convolved[1],
             b.convolved[2]},
            cp, {GDP_HEADS + 2u * GDP_HEADS * GDP_STEPS, nLanes, 1}, {GDP_KEY, 1, 1});
  graph.addresses(std::move(histAddrs), true);

  graph.add("delta_product_gate_batch",
            {b.convolved[0], b.convolved[1], b.convolved[2], b.packed, w.logA, w.bias, w.norm, b.output},
            sp, {GDP_HEADS, nLanes, 1}, {256, 1, 1});
  graph.addresses(std::move(memAddrs), true);
}

void DeltaProduct::commit(DeltaProductState &state, uint32_t acceptedRows) {
  if (!acceptedRows) throw std::invalid_argument("empty verified prefix");
  requireBytes(state.memory, stateBytes * acceptedRows, "delta snapshot");
  for (uint32_t i = 0; i < widths.size(); ++i)
    requireBytes(state.history[i], widths[i] * (GDP_TAPS - 1) * 2 * acceptedRows, "delta snapshot");
  state.slot = acceptedRows - 1;
}

} // namespace splash::ops

#pragma once

#include "metal/CommandGraph.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// The code bridge of a DSpine draft (metal/abi/DraftBridge.h), which after each
// layer passes each block row's features to the next row. Of a step of
// `anchors.size()` lanes of SPLASH_DRAFT_QUERY_ROWS block rows `hidden` wide,
// a layer's bridge: addRead normalizes each row's raw output for the read
// projection; the projection writes each row's projection into `codes`, which
// addCodes turns into the row's code (the anchor row's, its token's codebook
// row); the code projection packs each code's [q; p; v], from which
// addMessage writes each row its predecessor's message; the write projection
// projects the messages, which addWrite adds to the raw rows, scaled by each
// row's RMS, leaving the anchor rows as they were. Its buffers are bf16 rows
// but `rms`, a float a row.
class DraftBridge final {
public:
  static void addRead(metal::CommandGraph &graph, metal::MetalBuffer raw, metal::MetalBuffer normalized,
                      metal::MetalBuffer rms, uint32_t lanes, uint32_t hidden);
  static void addCodes(metal::CommandGraph &graph, metal::MetalBuffer codes, metal::MetalBuffer codebook,
                       std::span<const uint32_t> anchors, uint32_t vocabulary);
  static void addMessage(metal::CommandGraph &graph, metal::MetalBuffer packed, metal::MetalBuffer gateBias,
                         metal::MetalBuffer message, uint32_t lanes);
  static void addWrite(metal::CommandGraph &graph, metal::MetalBuffer raw, metal::MetalBuffer written,
                       metal::MetalBuffer rms, metal::MetalBuffer output, uint32_t lanes, uint32_t hidden);
};

} // namespace splash::ops

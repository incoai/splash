#pragma once

// A residual of several streams with learned constants: h_s = keep_s h_s + sum_i gain_is u_i, then weighted sums of the
// new streams.

#include "metal/CommandGraph.hpp"
#include "metal/abi/StreamMix.h"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace splash::ops {

struct StreamShape final {
  uint32_t hidden = 0;
  uint32_t streams = 0;
  FloatOutput element = FloatOutput::Float32;
};

using StreamFactors = std::array<float, STREAM_MIX_MAXIMUM_STREAMS>;

struct StreamWrite final {
  metal::MetalBuffer rows;  // bf16 [rows][hidden]
  StreamFactors gain{};
};

struct StreamOutput final {
  NormWeights norm;         // F32, epsilon 1e-5
  metal::MetalBuffer rows;  // bf16 [rows][hidden]
  LinearScratch scratch{};
  LinearInput layout = LinearInput::Plain;  // a table's, or int8 rows' by row tiles
  bool coded = false;                       // only the int8 rows are read; `rows` keeps what it holds
};

struct StreamRead final {
  StreamFactors weights{};
  StreamOutput to;
};

// At most two writes and two reads. Unless it `stores` them, a pass's writes only reach its reads.
struct StreamPass final {
  StreamFactors keep{1.0F, 1.0F, 1.0F, 1.0F};
  std::vector<StreamWrite> writes{};
  std::vector<StreamRead> reads{};
  bool stores = true;
};

struct StreamMix final {
  static std::array<PreparedInput, 2> add(metal::CommandGraph &graph, const metal::MetalBuffer &streams,
                                          const StreamPass &pass, StreamShape shape, uint32_t rows);
};

} // namespace splash::ops

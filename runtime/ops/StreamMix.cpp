#include "ops/StreamMix.hpp"

#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

void requireShape(uint32_t hidden) {
  if (!hidden || hidden % 64 || hidden > STREAM_MIX_MAXIMUM_HIDDEN)
    throw std::invalid_argument("a stream mix takes whole 64-value spans of at most " +
                                std::to_string(STREAM_MIX_MAXIMUM_HIDDEN) + " values");
}

bool int8Rows(const StreamOutput &to) { return to.layout >= LinearInput::Int8Tiles; }

// Binds the norm, its rows and their table or int8 rows, for which the rows stand in where they are read plain.
PreparedInput bind(metal::BufferList &bindings, const StreamOutput &to, uint32_t hidden, uint32_t rows) {
  if (!to.norm.float32 || to.norm.epsilon != SPLASH_RMS_EPSILON_E5)
    throw std::invalid_argument("a stream mix norms by F32 weights and an epsilon of 1e-5");
  requireBytes(to.norm.buffer, to.norm.bytes(hidden), "stream mix norm");
  requireBytes(to.rows, uint64_t{rows} * hidden * sizeof(uint16_t), "stream mix output");
  const bool table = to.layout != LinearInput::Plain;
  if (int8Rows(to)) {
    const uint32_t storage = prefillStorageRows(rows);
    requireBytes(to.scratch.input, gguf_prefill_int8_table_bytes(hidden, storage), "stream mix codes");
    requireBytes(to.scratch.sums, gguf_int8_tiles_sums_bytes(hidden, storage), "stream mix scales");
  } else if (table) {
    if (to.layout != LinearInput::Table16) throw std::invalid_argument("a stream mix writes no such int8 rows");
    requireTableScratch(to.scratch, to.layout, hidden, rows);
  }
  if (to.coded && !int8Rows(to)) throw std::invalid_argument("a stream mix leaves out rows that are read");
  bindings.insert(bindings.end(), {to.norm.buffer, to.rows, table ? to.scratch.input : to.rows,
                                   table ? to.scratch.sums : to.rows});
  return table ? PreparedInput{to.rows, to.layout} : PreparedInput{};
}

} // namespace

std::array<PreparedInput, 2> StreamMix::add(metal::CommandGraph &graph, const metal::MetalBuffer &streams,
                                            const StreamPass &pass, StreamShape shape, uint32_t rows) {
  const auto &[hidden, count, element] = shape;
  requireShape(hidden);
  if (!count || count > STREAM_MIX_MAXIMUM_STREAMS || pass.writes.size() > STREAM_MIX_BRANCHES ||
      pass.reads.size() > STREAM_MIX_BRANCHES)
    throw std::invalid_argument("no stream mix kernel for the pass");
  const uint64_t values = uint64_t{rows} * hidden;
  requireBytes(streams, values * count * elementBytes(element), "stream mix streams");
  StreamMixParams params{};
  std::ranges::copy(pass.keep, params.keep);
  // The streams stand in for what the pass neither writes nor reads.
  metal::BufferList bindings{streams};
  for (size_t i = 0; i < pass.writes.size(); ++i) {
    requireBytes(pass.writes[i].rows, values * sizeof(uint16_t), "stream mix branch");
    std::ranges::copy(pass.writes[i].gain, params.gain[i]);
    bindings.push_back(pass.writes[i].rows);
  }
  bindings.resize(1 + STREAM_MIX_BRANCHES, streams);
  std::array<PreparedInput, 2> prepared{};
  uint32_t tables = 0, codes = 0, plain = 0;
  params.storage_rows = prefillStorageRows(rows);
  for (size_t i = 0; i < pass.reads.size(); ++i) {
    const StreamOutput &to = pass.reads[i].to;
    std::ranges::copy(pass.reads[i].weights, params.read[i]);
    prepared[i] = bind(bindings, to, hidden, rows);
    tables |= uint32_t{to.layout == LinearInput::Table16} << i;
    codes |= uint32_t{int8Rows(to)} << i;
    plain |= uint32_t{!to.coded} << i;
    if (int8Rows(to)) params.scale_inputs[i] = uint32_t(to.layout);
  }
  if (tables && codes) throw std::invalid_argument("a stream mix writes tables or int8 rows");
  bindings.resize(1 + 5 * STREAM_MIX_BRANCHES, streams);
  const std::string kernel = kernelInstance("stream_mix", element);
  const auto specialize = [&](uint32_t coded, uint32_t stored) {
    graph.specialize({{STREAM_MIX_CONSTANT_HIDDEN, hidden},
                      {STREAM_MIX_CONSTANT_TABLES, tables},
                      {STREAM_MIX_CONSTANT_STREAMS, count},
                      {STREAM_MIX_CONSTANT_WRITES, static_cast<uint32_t>(pass.writes.size())},
                      {STREAM_MIX_CONSTANT_READS, static_cast<uint32_t>(pass.reads.size())},
                      {STREAM_MIX_CONSTANT_STORES, pass.stores},
                      {STREAM_MIX_CONSTANT_CODES, coded},
                      {STREAM_MIX_CONSTANT_PLAIN, stored}});
  };
  graph.add(kernel, std::move(bindings), params, {rows, 1, 1}, {STREAM_MIX_THREADS, 1, 1});
  specialize(codes, plain);
  if (codes && graph.preparesAlternates()) {  // fewer rows leave the int8 tile
    graph.alternate(kernel);
    specialize(0, (1u << pass.reads.size()) - 1);
  }
  return prepared;
}

} // namespace splash::ops

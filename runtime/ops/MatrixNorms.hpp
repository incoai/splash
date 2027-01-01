#pragma once

// A DeepSeek-V4.1 decode step's kv and first query projection, their rows'
// norms and its key lists in one dispatch
// (kernels/decode/linear_gguf_inputs_norms.metal).

#include "metal/CommandGraph.hpp"
#include "metal/abi/MatrixNorms.h"
#include "ops/BufferExtent.hpp"
#include "ops/LatentRotation.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace splash::ops {

struct MatrixNorms final {
  // The arrival counters of one dispatch. Every dispatch starts with them at zero and leaves them so, and a command's
  // dispatches, which run one after another, share them.
  static constexpr uint64_t kArrivalBytes = uint64_t{GGUF_INPUTS} * MATRIX_NORMS_ARRIVALS * sizeof(uint32_t);
  // A dispatch the GPU gave up would leave them at some count, and the next to use them would norm a row before all of
  // its columns are there. So a command has counters of its own, of kArrivalCommands commands' in turn, which the host
  // clears as it builds the command: far more than are ever on their way at once, the few parts of a cycle and of the
  // one ahead of it.
  static constexpr uint32_t kArrivalCommands = 64;
  [[nodiscard]] static metal::MetalBuffer clearedArrivals(const metal::MetalBackend &backend,
                                                          const metal::MetalBuffer &arrivals, uint32_t command) {
    metal::MetalBuffer own = backend.view(arrivals, command % kArrivalCommands * kArrivalBytes, kArrivalBytes);
    std::memset(own.contents(), 0, kArrivalBytes);
    return own;
  }

  // The bits of Linear::addInputs of `kv` and `query`, which read the rows `normalized`, into vectors.kv and
  // vectors.query, on the plans of vectors.rows rows of a chunk of `planRows` (0: those rows), and of LatentNorms::add
  // of `vectors` and `lists` (none where null) after it. False, and no graph node added, where addInputs adds none or
  // the kernel has no room for the rows: the caller then adds the two apart.
  [[nodiscard]] static bool add(metal::CommandGraph &graph, const Linear &linear, const metal::MetalBuffer &normalized,
                                const Projection &kv, const Projection &query, const LatentNorms::Vectors &vectors,
                                const LatentNorms::KeyLists *lists, const metal::MetalBuffer &arrivals,
                                uint32_t planRows = 0) {
    const uint32_t rows = vectors.rows, k = kv.inputSize;
    if (!rows || rows > GGUF_INPUTS_ROWS || (lists && lists->rows > GGUF_INPUTS_ROWS) ||
        kv.outputSize != LATENT_ATTENTION_DIM ||
        query.outputSize != LATENT_NORMS_QUERY_WIDTH || normalized.sizeBytes() < uint64_t{GGUF_FRAGMENT_ROWS} * k * 2)
      return false;
    // The projections in addInputs' order, the one of fewer K partitions first.
    struct Part final {
      const Projection *projection;
      const metal::MetalBuffer *output;
      uint32_t splits;
    };
    std::array<Part, GGUF_INPUTS> parts{{{&kv, &vectors.kv, 0}, {&query, &vectors.query, 0}}};
    for (Part &part : parts) {
      const Projection &p = *part.projection;
      if (p.lora || p.rotation || p.planeInputs() || p.inputSize != k || p.destination != FloatOutput::BFloat16 ||
          p.blocks().segments.size() != 1)
        return false;
      const QuantizedSegment &segment = p.blocks().segments.front();
      if (segment.layout != QuantizedSegment::Layout::Planes || segment.outputSize != p.outputSize ||
          segment.columnOffset)
        return false;
      const LinearPlan plan = linear.plan(p, rows, LinearEpilogue::None, nullptr, planRows);
      part.splits = plan.configuration().splits;
      if (plan.configuration().tile != LinearTile::GgufMatrix || plan.storageRows() != GGUF_FRAGMENT_ROWS ||
          !part.splits || part.splits > GGUF_COLUMN_SPLITS)
        return false;
      requireSegmentPlanes(segment, "projection of matrix norms");
    }
    if (parts[1].splits < parts[0].splits) std::swap(parts[0], parts[1]);

    requireVectors(vectors);
    MatrixNormsParams params{};
    params.inputs.rows = rows;
    params.inputs.input_size = k;
    params.norms = {.rows = rows,
                    .first_job = LATENT_NORMS_WINDOW,
                    .window_width = LATENT_ATTENTION_DIM,
                    .query_width = LATENT_NORMS_QUERY_WIDTH,
                    .norm_epsilon = vectors.normEpsilon,
                    .zero = 0,
                    .keys = lists ? keyParams(*lists) : LatentAttentionKeysParams{}};
    params.window = parts[0].projection == &kv ? 0 : 1;
    requireBytes(arrivals, kArrivalBytes, "matrix norms arrivals");
    metal::BufferList bindings;
    const auto bind = [&](const auto &...buffers) { (bindings.push_back(buffers), ...); };
    bind(normalized);
    uint32_t tiles = 0;
    for (uint32_t i = 0; i < GGUF_INPUTS; ++i) {
      const Projection &p = *parts[i].projection;
      const QuantizedSegment &segment = p.blocks().segments.front();
      params.inputs.cols[i] = p.outputSize;
      params.inputs.fmt[i] = segment.formatId;
      params.inputs.splits[i] = parts[i].splits;
      tiles += p.outputSize / GGUF_COLUMN_COLUMNS;
      bind(segment.plane0, segment.plane1Slot(), segment.meta, *parts[i].output);
    }
    bind(vectors.kvNorm, vectors.frequencies, vectors.positions, vectors.latents, vectors.queryNorm,
         vectors.normalizedQuery);
    // Without lists their slots hold positions, untouched, and lists without limits read its first word, unused.
    const metal::MetalBuffer &unused = vectors.positions;
    if (lists)
      bind(lists->positions, lists->selected, lists->indices, lists->counts,
           lists->keys.limits ? lists->keys.limits : unused);
    else
      bind(unused, unused, unused, unused, unused);
    bind(arrivals);
    graph.add("gguf_matrix_inputs_norms_m16", std::move(bindings), params, {tiles + (lists ? 1u : 0u), 1, 1},
              {GGUF_INPUTS_THREADS, 1, 1});
    // The pipeline of the formats the two hold, as addInputs specializes its.
    const auto [low, high] = std::minmax(params.inputs.fmt[0], params.inputs.fmt[1]);
    graph.specialize({{0, low}, {1, high}, {2, high}});
    return true;
  }

private:
  // LatentNorms::add's checks.
  static void requireVectors(const LatentNorms::Vectors &vectors) {
    const uint64_t rows = vectors.rows;
    requireBytes(vectors.kv, rows * LATENT_ATTENTION_DIM * sizeof(uint16_t), "matrix norms kv");
    requireBytes(vectors.kvNorm, uint64_t{LATENT_ATTENTION_DIM} * sizeof(float), "matrix norms kv norm");
    requireBytes(vectors.frequencies, uint64_t{LATENT_NORMS_PAIRS} * sizeof(float), "matrix norms frequencies");
    requireBytes(vectors.positions, rows * sizeof(uint32_t), "matrix norms positions");
    requireBytes(vectors.latents, rows * LATENT_ATTENTION_DIM * sizeof(uint16_t), "matrix norms latents");
    requireBytes(vectors.query, rows * LATENT_NORMS_QUERY_WIDTH * sizeof(uint16_t), "matrix norms query");
    requireBytes(vectors.queryNorm, uint64_t{LATENT_NORMS_QUERY_WIDTH} * sizeof(float), "matrix norms query norm");
    requireBytes(vectors.normalizedQuery, rows * LATENT_NORMS_QUERY_WIDTH * sizeof(uint16_t),
                 "matrix norms normalized query");
  }
  static LatentAttentionKeysParams keyParams(const LatentNorms::KeyLists &lists) {
    const LatentAttention::SplitKeys &keys = lists.keys;
    const uint64_t rows = lists.rows;
    if (!rows || !keys.window || keys.ring < keys.window ||
        (lists.selectedStride && lists.selectedStride != LATENT_NORMS_SELECTED) ||
        lists.keyStride < uint64_t{keys.window} + lists.selectedStride)
      throw std::invalid_argument("invalid matrix norms key lists");
    const bool limited = static_cast<bool>(keys.limits);
    requireBytes(lists.positions, rows * sizeof(uint32_t), "matrix norms key positions");
    requireBytes(lists.selected, rows * LATENT_NORMS_SELECTED * sizeof(uint32_t), "matrix norms selected groups");
    requireBytes(lists.indices, rows * lists.keyStride * sizeof(uint32_t), "matrix norms key indices");
    requireBytes(lists.counts, rows * sizeof(uint32_t), "matrix norms key counts");
    if (limited) requireBytes(keys.limits, (uint64_t{keys.lane} + 1) * sizeof(uint32_t), "matrix norms row limits");
    return {lists.rows,     keys.window, keys.ring,  lists.selectedStride, lists.keyStride,
            keys.committed, 1,           keys.ratio, limited ? 1u : 0u,    keys.lane};
  }
};

} // namespace splash::ops

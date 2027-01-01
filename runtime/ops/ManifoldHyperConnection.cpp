#include "ops/ManifoldHyperConnection.hpp"

#include "metal/abi/ManifoldHyperStreams.h"
#include "ops/BufferExtent.hpp"
#include "ops/FixedShapes.hpp"
#include "ops/MoE.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = MHC_THREADS;

void requireShape(ManifoldHyperShape shape, uint32_t rows) {
  if (!rows || !shape.hidden || shape.hidden > MHC_MAX_HIDDEN || !shape.iterations)
    throw std::invalid_argument("invalid manifold hyper-connection shape");
}

void requireStreams(const metal::MetalBuffer &streams, ManifoldHyperShape shape, uint32_t rows) {
  requireBytes(streams, uint64_t{rows} * shape.width() * sizeof(float), "manifold hyper-connection streams");
}

void requireMixes(const metal::MetalBuffer &mixes, uint32_t rows) {
  requireBytes(mixes, uint64_t{rows} * MHC_MIXES * sizeof(float), "manifold hyper-connection mixes");
}

ManifoldHyperParams params(ManifoldHyperShape shape, uint32_t rows) {
  return {rows, shape.hidden, shape.iterations, shape.hcEpsilon, shape.normEpsilon};
}

constexpr metal::DispatchSize kAheadThreads{MHC_THREADS, 1, 1};

ManifoldAheadParams aheadParams(ManifoldHyperShape shape, uint32_t rows) {
  if (!ManifoldHyperConnection::loadsAhead(shape))
    throw std::invalid_argument("invalid manifold hyper-connection width to load ahead");
  return {params(shape, rows), 0};
}

} // namespace

void ManifoldHyperConnection::addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding,
                                      metal::MetalBuffer streams, ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireBytes(embedding, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection embedding");
  requireStreams(streams, shape, rows);
  graph.add("mhc_init", {std::move(embedding), std::move(streams)}, params(shape, rows),
            {rows, (shape.hidden + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
}

void ManifoldHyperConnection::addStreamMean(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                            metal::MetalBuffer out, uint32_t stride, uint32_t offset,
                                            ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  if (uint64_t{offset} + shape.hidden > stride) throw std::invalid_argument("invalid manifold hyper-connection mean");
  requireStreams(streams, shape, rows);
  requireBytes(out, (uint64_t{rows - 1} * stride + offset + shape.hidden) * sizeof(uint16_t),
               "manifold hyper-connection mean");
  graph.add("mhc_stream_mean", {std::move(streams), std::move(out)}, MhcMeanParams{rows, shape.hidden, stride, offset},
            {rows, (shape.hidden + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
}

uint64_t ManifoldHyperConnection::mixScratchBytes(ManifoldHyperShape shape, uint32_t rows) noexcept {
  const uint64_t chunks = (uint64_t{shape.width()} + MHC_MIX_CHUNK - 1) / MHC_MIX_CHUNK;
  return uint64_t{rows} * chunks * MHC_MIX_ROW_PARTIALS * sizeof(float);
}

static void requirePartial(const metal::MetalBuffer &fn, const metal::MetalBuffer &chunks, ManifoldHyperShape shape,
                           uint32_t rows) {
  requireBytes(fn, uint64_t{MHC_MIXES} * shape.width() * sizeof(float), "manifold hyper-connection projection");
  requireBytes(chunks, ManifoldHyperConnection::mixScratchBytes(shape, rows), "manifold hyper-connection partial sums");
}

static void requireFinish(const metal::MetalBuffer &scale, const metal::MetalBuffer &base,
                          const metal::MetalBuffer &chunks, const metal::MetalBuffer &mixes, ManifoldHyperShape shape,
                          uint32_t rows) {
  requireBytes(scale, 3 * sizeof(float), "manifold hyper-connection scale");
  requireBytes(base, MHC_MIXES * sizeof(float), "manifold hyper-connection base");
  requireBytes(chunks, ManifoldHyperConnection::mixScratchBytes(shape, rows), "manifold hyper-connection partial sums");
  requireMixes(mixes, rows);
}

static void addPartial(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer fn,
                       const metal::MetalBuffer &scale, const metal::MetalBuffer &base,
                           const metal::MetalBuffer &chunks,
                       const metal::MetalBuffer &mixes, ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireStreams(streams, shape, rows);
  requirePartial(fn, chunks, shape, rows);
  requireFinish(scale, base, chunks, mixes, shape, rows);
  const uint32_t count = (shape.width() + MHC_MIX_CHUNK - 1) / MHC_MIX_CHUNK;
  graph.add("mhc_mix_partial", {std::move(streams), std::move(fn), chunks}, params(shape, rows),
            {(rows + MHC_MIX_ROWS - 1) / MHC_MIX_ROWS, count, 1}, {kThreads, 1, 1});
}

void ManifoldHyperConnection::addMix(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer fn,
                                     metal::MetalBuffer scale, metal::MetalBuffer base, metal::MetalBuffer chunks,
                                     metal::MetalBuffer mixes, ManifoldHyperShape shape, uint32_t rows) {
  addPartial(graph, std::move(streams), std::move(fn), scale, base, chunks, mixes, shape, rows);
  graph.add("mhc_mix_finish", {std::move(chunks), std::move(scale), std::move(base), std::move(mixes)},
            params(shape, rows), {rows, 1, 1}, {32, 1, 1});
}

static void requirePreNorm(const metal::MetalBuffer &streams, const metal::MetalBuffer &mixes,
                           const metal::MetalBuffer &norm, const metal::MetalBuffer &output,
                           ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireStreams(streams, shape, rows);
  requireMixes(mixes, rows);
  requireBytes(norm, uint64_t{shape.hidden} * sizeof(float), "manifold hyper-connection norm");
  requireBytes(output, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection input");
}

void ManifoldHyperConnection::addPreNorm(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                         metal::MetalBuffer mixes, metal::MetalBuffer norm,
                                         metal::MetalBuffer output, ManifoldHyperShape shape, uint32_t rows) {
  requirePreNorm(streams, mixes, norm, output, shape, rows);
  graph.add("mhc_pre_norm", {std::move(streams), std::move(mixes), std::move(norm), std::move(output)},
            params(shape, rows), {rows, 1, 1}, {kThreads, 1, 1});
}

static void requireFinishAhead(const metal::MetalBuffer &chunks, const metal::MetalBuffer &scale,
                               const metal::MetalBuffer &base, const metal::MetalBuffer &mixes,
                               ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireBytes(chunks, ManifoldHyperConnection::mixScratchBytes(shape, rows), "manifold hyper-connection partial sums");
  requireBytes(scale, 3 * sizeof(float), "manifold hyper-connection scale");
  requireBytes(base, MHC_MIXES * sizeof(float), "manifold hyper-connection base");
  requireMixes(mixes, rows);
}

void ManifoldHyperConnection::addMixAndPreNormAhead(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                                    metal::MetalBuffer fn, metal::MetalBuffer scale,
                                                    metal::MetalBuffer base, metal::MetalBuffer chunks,
                                                    metal::MetalBuffer mixes, metal::MetalBuffer previous,
                                                    metal::MetalBuffer norm, metal::MetalBuffer output,
                                                    ManifoldHyperShape shape, uint32_t rows) {
  addPartial(graph, streams, std::move(fn), scale, base, chunks, mixes, shape, rows);
  addFinishAndPreNormAhead(graph, std::move(chunks), std::move(scale), std::move(base), std::move(mixes),
                           std::move(streams), std::move(previous), std::move(norm), std::move(output), shape, rows);
}

void ManifoldHyperConnection::addFinishAndPreNormAhead(metal::CommandGraph &graph, metal::MetalBuffer chunks,
                                                       metal::MetalBuffer scale, metal::MetalBuffer base,
                                                       metal::MetalBuffer mixes, metal::MetalBuffer streams,
                                                       metal::MetalBuffer previous, metal::MetalBuffer norm,
                                                       metal::MetalBuffer output, ManifoldHyperShape shape,
                                                       uint32_t rows) {
  requirePreNorm(streams, previous, norm, output, shape, rows);
  requireFinishAhead(chunks, scale, base, mixes, shape, rows);
  if (previous.sameView(mixes)) throw std::invalid_argument("pre-norm requires the preceding mix");
  graph.add("mhc_finish_pre_norm_ahead",
            {std::move(chunks), std::move(scale), std::move(base), std::move(mixes), std::move(streams),
             std::move(previous), std::move(norm), std::move(output)},
            aheadParams(shape, rows), {2, rows, 1}, kAheadThreads);
}

void ManifoldHyperConnection::addPreNormAhead(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                              metal::MetalBuffer mixes, metal::MetalBuffer norm,
                                              metal::MetalBuffer output, ManifoldHyperShape shape, uint32_t rows) {
  requirePreNorm(streams, mixes, norm, output, shape, rows);
  graph.add("mhc_pre_norm_ahead",
            {std::move(streams), std::move(mixes), std::move(norm), std::move(output)}, aheadParams(shape, rows),
            {rows, 1, 1}, kAheadThreads);
}

void ManifoldHyperConnection::addPost(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                      metal::MetalBuffer branch, metal::MetalBuffer mixes, ManifoldHyperShape shape,
                                      uint32_t rows) {
  requireShape(shape, rows);
  requireStreams(streams, shape, rows);
  requireBytes(branch, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection output");
  requireMixes(mixes, rows);
  graph.add("mhc_post", {std::move(streams), std::move(branch), std::move(mixes)}, params(shape, rows),
            {rows, (shape.hidden + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
}

namespace {

// How a fused pass splits a step's mix: each threadgroup takes `rows` rows of a
// chunk of 512 columns and one of the `parts` of the mix's rows that share it.
// One row or two run on 80 threadgroups, a core's one each on the largest GPUs,
// which reads the projection in half the time of mhc_mix_partial's 40; more
// rows, four at a time as there, share its reads.
struct MixTile final {
  uint32_t rows;
  uint32_t parts;
  std::string_view suffix;
};
constexpr std::array<MixTile, 3> kMixTiles{{{1, 2, "_r1_p2"}, {2, 2, "_r2_p2"}, {4, 1, "_r4_p1"}}};
// The most rows of a step the fused passes take: a lane's narrow cap.
constexpr uint32_t kFusedRows = 8;

const MixTile &mixTile(uint32_t rows) noexcept { return kMixTiles[std::min(rows, 3u) - 1]; }

void requireFused(ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  if (!ManifoldHyperConnection::fusesPasses(shape, rows, MHC_STREAM_ROUTES))
    throw std::invalid_argument("invalid manifold hyper-connection step of fused passes");
}

void requireNext(const metal::MetalBuffer &streams, const metal::MetalBuffer &next, ManifoldHyperShape shape,
                 uint32_t rows) {
  requireStreams(streams, shape, rows);
  requireStreams(next, shape, rows);
  if (next.sameView(streams)) throw std::invalid_argument("fused passes write the streams to a buffer of their own");
}

void requireCombine(const MoeCombine &combine, ManifoldHyperShape shape, uint32_t rows) {
  const MoeCombineParams &sums = combine.params;
  if (sums.rows < rows || sums.hidden_size != shape.hidden || sums.routes_per_row != MHC_STREAM_ROUTES ||
      !sums.residual)
    throw std::invalid_argument("invalid MoE combine of fused passes");
  requireBytes(combine.routeRows, uint64_t{rows} * MHC_STREAM_ROUTES * sizeof(uint32_t), "MoE route rows");
  requireBytes(combine.routingWeights, uint64_t{rows} * MHC_STREAM_ROUTES * sizeof(float), "MoE routing weights");
  requireBytes(combine.residual, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "MoE residual");
}

// A fused pass with a mix, `kernel` of the step's tile. A start prepares steps
// of some row counts only, so a graph of its preparation gets every tile.
void addMixPass(metal::CommandGraph &graph, std::string_view kernel, const metal::BufferList &buffers,
                ManifoldHyperShape shape, uint32_t rows) {
  const auto add = [&](const MixTile &tile) {
    graph.add(std::string(kernel).append(tile.suffix), buffers, ManifoldHyperStreamParams{rows, shape.hidden, 0},
              {(rows + tile.rows - 1) / tile.rows, shape.hidden / MHC_MIX_CHUNK, MHC_STREAMS * tile.parts},
              {MHC_THREADS / tile.parts, 1, 1});
  };
  const MixTile &chosen = mixTile(rows);
  if (graph.preparesAlternates())
    for (const MixTile &tile : kMixTiles)
      if (&tile != &chosen) add(tile);
  add(chosen);
}

// Such a pass that also makes the next sublayer's input: behind the mix's
// threadgroups, whose layers of the grid are the streams of each part, as many
// layers as hold a threadgroup for each stretch of a row's input, four values a
// thread.
void addInputPass(metal::CommandGraph &graph, std::string_view kernel, metal::BufferList buffers,
                  ManifoldHyperShape shape, uint32_t rows, FixedShapes *fixed) {
  const auto grid = [&](const MixTile &tile) {
    const uint32_t threads = MHC_THREADS / tile.parts, tiles = (rows + tile.rows - 1) / tile.rows;
    const uint32_t chunks = shape.hidden / MHC_MIX_CHUNK, inputs = rows * (shape.hidden / 4 / threads);
    return std::array<metal::DispatchSize, 2>{
        {{tiles, chunks, MHC_STREAMS * tile.parts + (inputs + tiles * chunks - 1) / (tiles * chunks)},
         {threads, 1, 1}}};
  };
  const auto add = [&](const MixTile &tile) {
    const auto [groups, threads] = grid(tile);
    graph.add(std::string(kernel).append(tile.suffix), buffers, aheadParams(shape, rows), groups, threads);
  };
  const MixTile &chosen = mixTile(rows);
  if (const metal::MetalBuffer *record =
          fixed && rows == 1 ? fixed->find({shape.hidden, shape.iterations, FixedShapes::word(shape.hcEpsilon),
                                            FixedShapes::word(shape.normEpsilon)})
                             : nullptr) {
    const auto [groups, threads] = grid(chosen);
    buffers.push_back(*record);
    graph.add(std::string(kernel).append("_fixed"), std::move(buffers), groups, threads);
    return;
  }
  if (graph.preparesAlternates())
    for (const MixTile &tile : kMixTiles)
      if (&tile != &chosen) add(tile);
  add(chosen);
}

void requireInput(const ManifoldHyperConnection::NextSublayer &after, const metal::MetalBuffer &next,
                  const metal::MetalBuffer &mixes, const metal::MetalBuffer &chunks, ManifoldHyperShape shape,
                  uint32_t rows) {
  if (!ManifoldHyperConnection::fusesPasses(shape, rows, MHC_STREAM_ROUTES))
    throw std::invalid_argument("invalid manifold hyper-connection step of passes that make inputs");
  requirePreNorm(next, mixes, after.norm, after.output, shape, rows);
  requireFinishAhead(chunks, after.scale, after.base, after.mixes, shape, rows);
  if (mixes.sameView(after.mixes)) throw std::invalid_argument("pre-norm requires the preceding mix");
  requireBytes(after.inputs, ManifoldHyperConnection::inputScratchBytes(rows), "manifold hyper-connection inputs");
  requireBytes(after.counts, ManifoldHyperConnection::kInputCountBytes, "manifold hyper-connection arrival counts");
}

} // namespace

bool ManifoldHyperConnection::fusesPasses(ManifoldHyperShape shape, uint32_t rows, uint32_t routesPerRow) noexcept {
  return rows && rows <= kFusedRows && shape.hidden && shape.hidden <= MHC_MAX_HIDDEN &&
         shape.hidden % MHC_MIX_CHUNK == 0 && routesPerRow == MHC_STREAM_ROUTES && loadsAhead(shape) &&
         rows <= MHC_INPUT_ROWS;
}

void ManifoldHyperConnection::addInitAndMix(metal::CommandGraph &graph, metal::MetalBuffer embedding,
                                            metal::MetalBuffer fn, metal::MetalBuffer next, metal::MetalBuffer chunks,
                                            ManifoldHyperShape shape, uint32_t rows) {
  requireFused(shape, rows);
  requireBytes(embedding, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection embedding");
  requireStreams(next, shape, rows);
  requirePartial(fn, chunks, shape, rows);
  addMixPass(graph, "mhc_init_mix", {std::move(embedding), std::move(fn), std::move(next), std::move(chunks)}, shape,
             rows);
}

void ManifoldHyperConnection::addCombineAndPost(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                                const MoeCombine &combine, metal::MetalBuffer mixes,
                                                metal::MetalBuffer next, ManifoldHyperShape shape, uint32_t rows) {
  requireFused(shape, rows);
  requireNext(streams, next, shape, rows);
  requireCombine(combine, shape, rows);
  requireMixes(mixes, rows);
  constexpr uint32_t values = 4 * MHC_COMBINE_POST_THREADS;
  graph.add("mhc_combine_post",
            {std::move(streams), combine.expertOutput, combine.routeRows, combine.routingWeights, combine.residual,
             std::move(mixes), std::move(next)},
            ManifoldHyperStreamParams{rows, shape.hidden, 0}, {rows, (shape.hidden + values - 1) / values, 1},
            {MHC_COMBINE_POST_THREADS, 1, 1});
}

void ManifoldHyperConnection::addPostMixAndInput(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                                 metal::MetalBuffer branch, metal::MetalBuffer mixes,
                                                 metal::MetalBuffer fn, metal::MetalBuffer next,
                                                 metal::MetalBuffer chunks, const NextSublayer &after,
                                                 ManifoldHyperShape shape, uint32_t rows, FixedShapes *fixed) {
  requireFused(shape, rows);
  requireNext(streams, next, shape, rows);
  requireBytes(branch, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection output");
  requirePartial(fn, chunks, shape, rows);
  requireInput(after, next, mixes, chunks, shape, rows);
  addInputPass(graph, "mhc_post_mix_input",
               {std::move(streams), std::move(branch), std::move(mixes), std::move(fn), std::move(next),
                std::move(chunks), after.scale, after.base, after.mixes, after.norm, after.output, after.inputs,
                after.counts},
               shape, rows, fixed);
}

void ManifoldHyperConnection::addCombinePostMixAndInput(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                                        const MoeCombine &combine, metal::MetalBuffer mixes,
                                                        metal::MetalBuffer fn, metal::MetalBuffer next,
                                                        metal::MetalBuffer chunks, const NextSublayer &after,
                                                        ManifoldHyperShape shape, uint32_t rows,
                                                        FixedShapes *fixed) {
  requireFused(shape, rows);
  requireNext(streams, next, shape, rows);
  requireCombine(combine, shape, rows);
  requirePartial(fn, chunks, shape, rows);
  requireInput(after, next, mixes, chunks, shape, rows);
  addInputPass(graph, "mhc_combine_post_mix_input",
               {std::move(streams), combine.expertOutput, combine.routeRows, combine.routingWeights, combine.residual,
                std::move(mixes), std::move(fn), std::move(next), std::move(chunks), after.scale, after.base,
                after.mixes, after.norm, after.output, after.inputs, after.counts},
               shape, rows, fixed);
}

} // namespace splash::ops

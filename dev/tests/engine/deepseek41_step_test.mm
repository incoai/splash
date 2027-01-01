// The kernels of a DeepSeek-V4.1 decode step that do in one dispatch what
// general kernels do in several: each one and its general form run on the same
// inputs, and every bit of every output is compared. Each case also checks that
// the operator picked the kernel it is about, so that a changed condition
// cannot leave a comparison of the general form with itself. No model file.
#include "GgufFormatReference.hpp"
#include "HostKvExtents.hpp"

#include "../../../runtime/metal/CommandGraph.hpp"
#include "../../../runtime/metal/MetalBackend.hpp"
#include "../../../runtime/ops/FixedShapes.hpp"
#include "../../../runtime/ops/Engram.hpp"
#include "../../../runtime/ops/LatentAttention.hpp"
#include "../../../runtime/ops/LatentIndex.hpp"
#include "../../../runtime/ops/LatentIndexLists.hpp"
#include "../../../runtime/ops/LatentRotation.hpp"
#include "../../../runtime/ops/Linear.hpp"
#include "../../../runtime/ops/ManifoldHyperConnection.hpp"
#include "../../../runtime/ops/MoE.hpp"
#include "../../../runtime/ops/StepEnd.hpp"
#include "../../../runtime/ops/Weights.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/ManifoldHyperStreams.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using namespace splash::ops;
namespace kv = splash::kv;
namespace test = splash::test;

int failures = 0, ran = 0, skipped = 0;
std::mt19937 rng(41);

void check(bool ok, const std::string &what) {
  std::cout << what << (ok ? " ok" : " FAIL") << '\n';
  if (!ok) ++failures;
}

uint16_t bf16(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  bits += 0x7FFF + ((bits >> 16) & 1);
  return uint16_t(bits >> 16);
}

MetalBuffer raw(MetalBackend &backend, uint64_t bytes, int fill = 0) {
  MetalBuffer buffer =
      backend.allocateBuffer(std::max<uint64_t>(bytes, 16), BufferStorage::Shared, "deepseek41-step-test");
  std::memset(buffer.contents(), fill, std::max<uint64_t>(bytes, 16));
  return buffer;
}
template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &values) {
  MetalBuffer buffer = raw(backend, values.size() * sizeof(T));
  std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}
std::vector<float> floats(size_t n, float scale) {
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (float &x : v) x = d(rng);
  return v;
}
MetalBuffer f32s(MetalBackend &backend, size_t n, float scale) { return upload(backend, floats(n, scale)); }
MetalBuffer bf16s(MetalBackend &backend, size_t n, float scale) {
  std::vector<uint16_t> v(n);
  std::normal_distribution<float> d(0.0f, scale);
  for (uint16_t &x : v) x = bf16(d(rng));
  return upload(backend, v);
}
MetalBuffer copyOf(MetalBackend &backend, const MetalBuffer &from) {
  MetalBuffer to = raw(backend, from.sizeBytes());
  std::memcpy(to.contents(), from.contents(), from.sizeBytes());
  return to;
}
void run(MetalBackend &backend, CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

// The graph runs the named kernel; a tiled or formatted kernel's name may
// carry a suffix.
void picked(const CommandGraph &graph, const std::string &kernel, const std::string &where) {
  ++ran;
  const auto dispatches = graph.dispatches();
  check(std::ranges::any_of(dispatches, [&](const auto &d) { return d.pipelineName.starts_with(kernel); }),
        where + ": runs " + kernel);
}
// Equal bytes, and written: the outputs of both sides start as 0xAB bytes.
constexpr int kUnwritten = 0xAB;
void same(const MetalBuffer &want, const MetalBuffer &got, uint64_t bytes, const std::string &what) {
  const auto *a = static_cast<const uint8_t *>(want.contents());
  const auto *b = static_cast<const uint8_t *>(got.contents());
  const bool written = std::any_of(a, a + bytes, [](uint8_t v) { return v != kUnwritten; });
  check(written && std::memcmp(a, b, bytes) == 0, what + " bitwise");
}

// ------------------------------------------------ the streams
constexpr uint32_t kHidden = 5120, kWidth = MHC_STREAMS * kHidden;
constexpr ManifoldHyperShape kShape{kHidden, 20, 1e-6f, 1e-20f};

struct Sublayer {
  MetalBuffer fn, scale, base, norm;
};
Sublayer sublayer(MetalBackend &backend) {
  return {f32s(backend, size_t{MHC_MIXES} * kWidth, 0.005f), upload(backend, std::vector<float>{1.1f, 0.9f, 1.3f}),
          f32s(backend, MHC_MIXES, 0.5f), f32s(backend, kHidden, 1.0f)};
}

enum class After { Attention, Experts };

// The routes of a step's experts, every fifth one left out.
MoeCombine experts(MetalBackend &backend, uint32_t rows) {
  const uint32_t routes = MHC_STREAM_ROUTES;
  MoeCombine combine;
  combine.params = {rows, kHidden, routes, 1};
  combine.expertOutput = bf16s(backend, size_t{rows} * routes * kHidden, 0.4f);
  std::vector<uint32_t> routeRows(size_t{rows} * routes);
  for (uint32_t i = 0; i < routeRows.size(); ++i) routeRows[i] = i % 5 == 2 ? UINT32_MAX : i;
  combine.routeRows = upload(backend, routeRows);
  combine.routingWeights = f32s(backend, size_t{rows} * routes, 0.3f);
  combine.residual = bf16s(backend, size_t{rows} * kHidden, 1.0f);
  return combine;
}

// The fused pass that opens a step, or the one after the experts that makes no
// mix, against the passes it joins.
void fusedStreams(MetalBackend &backend, uint32_t rows, bool opens) {
  using Hyper = ManifoldHyperConnection;
  const uint64_t streamBytes = uint64_t{rows} * kWidth * 4, chunkBytes = Hyper::mixScratchBytes(kShape, rows),
                 mixBytes = uint64_t{rows} * MHC_MIXES * 4;
  const Sublayer w = sublayer(backend);
  const MetalBuffer streams = f32s(backend, size_t{rows} * kWidth, 1.0f),
                    branch = bf16s(backend, size_t{rows} * kHidden, 1.0f),
                    mixes = f32s(backend, size_t{rows} * MHC_MIXES, 0.6f);
  const MoeCombine combine = experts(backend, rows);
  MetalBuffer want = copyOf(backend, streams), got = raw(backend, streamBytes, kUnwritten);
  MetalBuffer wantChunks = raw(backend, chunkBytes, kUnwritten), gotChunks = raw(backend, chunkBytes, kUnwritten);
  MetalBuffer unused = raw(backend, mixBytes), combined = raw(backend, uint64_t{rows} * kHidden * 2);
  CommandGraph general, fused;
  const std::string kernel = opens ? "mhc_init_mix" : "mhc_combine_post";
  if (opens) {
    Hyper::addInit(general, branch, want, kShape, rows);
    Hyper::addMix(general, want, w.fn, w.scale, w.base, wantChunks, unused, kShape, rows);
    Hyper::addInitAndMix(fused, branch, w.fn, got, gotChunks, kShape, rows);
  } else {
    general.add("moe_combine",
                {combine.expertOutput, combine.routeRows, combine.routingWeights, combine.residual, combined},
                combine.params, {rows, kHidden / 256, 1});
    Hyper::addPost(general, want, combined, mixes, kShape, rows);
    Hyper::addCombineAndPost(fused, streams, combine, mixes, got, kShape, rows);
  }
  const std::string at = kernel + ", " + std::to_string(rows) + " rows";
  picked(fused, kernel, at);
  run(backend, general);
  run(backend, fused);
  same(want, got, streamBytes, at + ": streams");
  if (opens) same(wantChunks, gotChunks, chunkBytes, at + ": partial sums");
}

// The passes that also make the next sublayer's input, with the step's fixed
// record at one row, against the post pass and then the mix and pre-norm.
void inputStreams(MetalBackend &backend, FixedShapes *fixed, uint32_t rows, After before) {
  using Hyper = ManifoldHyperConnection;
  const uint64_t streamBytes = uint64_t{rows} * kWidth * 4, chunkBytes = Hyper::mixScratchBytes(kShape, rows),
                 mixBytes = uint64_t{rows} * MHC_MIXES * 4, inputBytes = uint64_t{rows} * kHidden * 2;
  const Sublayer now = sublayer(backend), next = sublayer(backend);
  const MetalBuffer streams = f32s(backend, size_t{rows} * kWidth, 1.0f),
                    branch = bf16s(backend, size_t{rows} * kHidden, 1.0f),
                    mixes = f32s(backend, size_t{rows} * MHC_MIXES, 0.6f);
  MetalBuffer want = copyOf(backend, streams), got = raw(backend, streamBytes, kUnwritten);
  MetalBuffer wantChunks = raw(backend, chunkBytes, kUnwritten), gotChunks = raw(backend, chunkBytes, kUnwritten);
  MetalBuffer wantMixes = raw(backend, mixBytes, kUnwritten), gotMixes = raw(backend, mixBytes, kUnwritten);
  MetalBuffer wantInput = raw(backend, inputBytes, kUnwritten), gotInput = raw(backend, inputBytes, kUnwritten);
  const Hyper::NextSublayer after{next.scale, next.base, gotMixes, next.norm, gotInput,
                                  raw(backend, Hyper::inputScratchBytes(rows)),
                                  raw(backend, Hyper::kInputCountBytes)};
  const bool routed = before == After::Experts;
  const MoeCombine combine = experts(backend, rows);
  MetalBuffer combined = raw(backend, inputBytes);
  CommandGraph general, fused;
  if (routed)
    general.add("moe_combine",
                {combine.expertOutput, combine.routeRows, combine.routingWeights, combine.residual, combined},
                combine.params, {rows, kHidden / 256, 1});
  Hyper::addPost(general, want, routed ? combined : branch, mixes, kShape, rows);
  Hyper::addMix(general, want, now.fn, next.scale, next.base, wantChunks, wantMixes, kShape, rows);
  Hyper::addPreNorm(general, want, mixes, next.norm, wantInput, kShape, rows);
  if (routed)
    Hyper::addCombinePostMixAndInput(fused, streams, combine, mixes, now.fn, got, gotChunks, after, kShape, rows,
                                     fixed);
  else
    Hyper::addPostMixAndInput(fused, streams, branch, mixes, now.fn, got, gotChunks, after, kShape, rows, fixed);
  const std::string kernel = routed ? "mhc_combine_post_mix_input" : "mhc_post_mix_input";
  const std::string tile = rows == 1 ? "_r1_p2" : rows == 2 ? "_r2_p2" : "_r4_p1";
  const bool pinned = fixed && rows == 1;
  const std::string at = kernel + ", " + std::to_string(rows) + " rows" + (pinned ? ", fixed" : "");
  picked(fused, kernel + (pinned ? "_fixed" : tile), at);
  run(backend, general);
  run(backend, fused);
  same(want, got, streamBytes, at + ": streams");
  same(wantChunks, gotChunks, chunkBytes, at + ": partial sums");
  same(wantMixes, gotMixes, mixBytes, at + ": mixes");
  same(wantInput, gotInput, inputBytes, at + ": next input");
}

// The pre-norm that loads ahead against the one that loads as it goes.
void aheadPreNorm(MetalBackend &backend, uint32_t rows) {
  using Hyper = ManifoldHyperConnection;
  const Sublayer w = sublayer(backend);
  const uint64_t mixBytes = uint64_t{rows} * MHC_MIXES * 4, inputBytes = uint64_t{rows} * kHidden * 2;
  const MetalBuffer streams = f32s(backend, size_t{rows} * kWidth, 1.0f),
                    previous = f32s(backend, size_t{rows} * MHC_MIXES, 0.6f);
  const MetalBuffer chunks = raw(backend, Hyper::mixScratchBytes(kShape, rows));
  MetalBuffer mixes[2] = {raw(backend, mixBytes, kUnwritten), raw(backend, mixBytes, kUnwritten)};
  MetalBuffer alone[2] = {raw(backend, inputBytes, kUnwritten), raw(backend, inputBytes, kUnwritten)};
  MetalBuffer finished[2] = {raw(backend, inputBytes, kUnwritten), raw(backend, inputBytes, kUnwritten)};
  CommandGraph general, ahead;
  Hyper::addPreNorm(general, streams, previous, w.norm, alone[0], kShape, rows);
  Hyper::addPreNormAhead(ahead, streams, previous, w.norm, alone[1], kShape, rows);
  Hyper::addMix(general, streams, w.fn, w.scale, w.base, chunks, mixes[0], kShape, rows);
  Hyper::addPreNorm(general, streams, previous, w.norm, finished[0], kShape, rows);
  Hyper::addFinishAndPreNormAhead(ahead, chunks, w.scale, w.base, mixes[1], streams, previous, w.norm, finished[1],
                                  kShape, rows);
  const std::string at = "pre-norm ahead, " + std::to_string(rows) + " rows";
  picked(ahead, "mhc_pre_norm_ahead", at);
  picked(ahead, "mhc_finish_pre_norm_ahead", at);
  run(backend, general);
  run(backend, ahead);
  same(alone[0], alone[1], inputBytes, at + ": input");
  same(mixes[0], mixes[1], mixBytes, at + ": finished mixes");
  same(finished[0], finished[1], inputBytes, at + ": finished input");
}

// ------------------------------------------------ norms and rotations
constexpr uint32_t kLatent = LATENT_ATTENTION_DIM, kQuery = LATENT_NORMS_QUERY_WIDTH, kPairs = LATENT_NORMS_PAIRS;
constexpr float kEpsilon = 1e-20f;

std::vector<uint32_t> positionsFrom(uint32_t rows) {
  std::vector<uint32_t> positions(rows);
  for (uint32_t r = 0; r < rows; ++r) positions[r] = r == 0 ? 0 : 1'048'000 + 37 * r;
  return positions;
}

// Every shape addAhead takes, then the saved normalized values and the query's
// turn in place, each against the plain rotation.
void rotations(MetalBackend &backend, uint32_t rows) {
  const MetalBuffer frequencies = f32s(backend, kPairs, 0.3f), positions = upload(backend, positionsFrom(rows));
  struct Case {
    const char *kernel;
    uint32_t vectors, width;
    LatentRounding rounding;
    bool normalize, inverse, saves;
  };
  constexpr Case cases[] = {
      {"latent_rotation_ahead_group", 1, kLatent, LatentRounding::Fp4E4m3Scale, true, false, true},
      {"latent_rotation_ahead_back", 64, kLatent, LatentRounding::Fp8, false, true, false},
      {"latent_rotation_ahead_index_query", 32, LATENT_NORMS_INDEX_WIDTH, LatentRounding::Fp4Pow2Scale, false, false,
       false},
      {"latent_rotation_ahead_index_key", 1, LATENT_NORMS_INDEX_WIDTH, LatentRounding::Fp4Pow2Scale, true, false,
       false}};
  for (const Case &c : cases) {
    const uint64_t values = uint64_t{rows} * c.vectors * c.width, bytes = values * 2;
    const MetalBuffer input = f32s(backend, values, 2.0f), norm = f32s(backend, c.width, 1.0f);
    const LatentRotationShape shape{c.vectors, c.width, kPairs, c.inverse, c.rounding, c.normalize, kEpsilon};
    MetalBuffer want = raw(backend, bytes, kUnwritten), got = raw(backend, bytes, kUnwritten);
    MetalBuffer wantSaved = c.saves ? raw(backend, bytes, kUnwritten) : MetalBuffer{};
    MetalBuffer gotSaved = c.saves ? raw(backend, bytes, kUnwritten) : MetalBuffer{};
    MetalBuffer plain = raw(backend, bytes, kUnwritten);
    CommandGraph general, ahead;
    if (c.saves) LatentRotation::add(general, input, true, norm, frequencies, positions, plain, shape, rows);
    LatentRotation::add(general, input, true, norm, frequencies, positions, want, shape, rows, wantSaved);
    const std::string at = std::string(c.kernel) + ", " + std::to_string(rows) + " rows";
    check(LatentRotation::addAhead(ahead, input, true, norm, frequencies, positions, got, shape, rows, gotSaved),
          at + ": taken");
    picked(ahead, c.kernel, at);
    if (c.saves) picked(general, "latent_rotation_normalized_f32", at);
    run(backend, general);
    run(backend, ahead);
    same(want, got, bytes, at + ": rotated");
    if (c.saves) {
      same(wantSaved, gotSaved, bytes, at + ": normalized");
      same(plain, want, bytes, at + ": rotated beside the saved values");
      MetalBuffer normed = raw(backend, bytes, kUnwritten);
      CommandGraph without;
      LatentRotation::add(without, input, true, norm, frequencies, positions, normed,
                          {c.vectors, c.width, 0, false, LatentRounding::None, true, kEpsilon}, rows);
      run(backend, without);
      same(normed, wantSaved, bytes, at + ": normalized without a turn");
    }
  }
  const uint32_t heads = 64;
  const uint64_t bytes = uint64_t{rows} * heads * kLatent * 2;
  const MetalBuffer queries = bf16s(backend, uint64_t{rows} * heads * kLatent, 1.0f);
  MetalBuffer want = raw(backend, bytes, kUnwritten), got = copyOf(backend, queries);
  CommandGraph general, inPlace;
  LatentRotation::add(general, queries, false, {}, frequencies, positions, want,
                      {heads, kLatent, kPairs, false, LatentRounding::None, false, 0.0f}, rows);
  LatentRotation::addQuery(inPlace, got, frequencies, positions, heads, kLatent, kPairs, rows);
  const std::string at = "latent_query_rotate, " + std::to_string(rows) + " rows";
  picked(inPlace, "latent_query_rotate", at);
  run(backend, general);
  run(backend, inPlace);
  same(want, got, bytes, at);
}

// The joined norms, rotation and key lists against their three dispatches.
void decodeNorms(MetalBackend &backend, uint32_t rows) {
  constexpr uint32_t window = 32, ring = 48, selected = LATENT_NORMS_SELECTED, stride = window + selected;
  std::vector<uint32_t> at(rows), groups(size_t{rows} * selected, UINT32_MAX);
  for (uint32_t r = 0; r < rows; ++r) {
    at[r] = 701 + r;
    // None, a part block and all of the selection.
    const uint32_t taken = r % 3 == 0 ? 0 : r % 3 == 1 ? 197 : selected;
    for (uint32_t i = 0; i < taken; ++i) groups[size_t{r} * selected + i] = i;
  }
  const MetalBuffer kvRows = bf16s(backend, uint64_t{rows} * kLatent, 1.0f), kvNorm = f32s(backend, kLatent, 1.0f),
                    query = bf16s(backend, uint64_t{rows} * kQuery, 1.0f), queryNorm = f32s(backend, kQuery, 1.0f),
                    frequencies = f32s(backend, kPairs, 0.3f), positions = upload(backend, positionsFrom(rows)),
                    keyPositions = upload(backend, at), selection = upload(backend, groups),
                    limits = upload(backend, std::vector<uint32_t>{rows > 1 ? rows - 1 : 1});
  struct Side {
    MetalBuffer latents, query, indices, counts;
  };
  const uint64_t latentBytes = uint64_t{rows} * kLatent * 2, queryBytes = uint64_t{rows} * kQuery * 2,
                 listBytes = uint64_t{rows} * stride * 4;
  const auto side = [&] {
    return Side{raw(backend, latentBytes, kUnwritten), raw(backend, queryBytes, kUnwritten),
                raw(backend, listBytes, kUnwritten), raw(backend, uint64_t{rows} * 4, kUnwritten)};
  };
  const Side a = side(), b = side();
  // The ring wraps: 701 positions in 48 slots, the step's rows past them.
  const LatentAttention::SplitKeys keys{window, ring, 701, 2, limits, 0};
  CommandGraph general, joined;
  LatentRotation::add(general, kvRows, false, kvNorm, frequencies, positions, a.latents,
                      {1, kLatent, kPairs, false, LatentRounding::Fp8, true, kEpsilon}, rows);
  LatentRotation::add(general, query, false, queryNorm, frequencies, positions, a.query,
                      {1, kQuery, 0, false, LatentRounding::None, true, kEpsilon}, rows);
  LatentAttention::addKeys(general, keyPositions, selection, a.indices, a.counts, keys, selected, stride, rows);
  const LatentNorms::Vectors vectors{kvRows, kvNorm, frequencies, positions, b.latents,
                                     query,  queryNorm, b.query,  kEpsilon,  rows};
  const LatentNorms::KeyLists lists{keyPositions, selection, b.indices, b.counts, keys, selected, stride, rows};
  LatentNorms::add(joined, &vectors, &lists);
  const std::string where = "latent_decode_norms, " + std::to_string(rows) + " rows";
  picked(joined, "latent_decode_norms", where);
  run(backend, general);
  run(backend, joined);
  same(a.latents, b.latents, latentBytes, where + ": window latents");
  same(a.query, b.query, queryBytes, where + ": query latents");
  same(a.indices, b.indices, listBytes, where + ": key lists");
  same(a.counts, b.counts, uint64_t{rows} * 4, where + ": key counts");
}

// ------------------------------------------------ attention and the indexer
struct Pages {
  test::HostKvExtents extents;
  MetalBuffer table;
  uint32_t tokens;
  SplashKvLayer layer;
};
// `tokens` positions of latents and index keys in the second layer of a pool
// spread over extents, stored as a step stores them.
Pages pages(MetalBackend &backend, uint32_t tokens) {
  const uint32_t page = SPLASH_TARGET_KV_BLOCK_TOKENS, count = (tokens + page - 1) / page;
  const kv::Layout layout{.attentionLayers = 2, .kvHeads = 1, .headDimension = kLatent,
                          .format = kv::Format::BFloat16, .valuesTokenMajor = true};
  const auto spread = test::HostKvExtents::spread(count);
  Pages out{test::HostKvExtents(backend, layout, spread.extentPages, spread.extents),
            raw(backend, uint64_t{count} * sizeof(SplashKvPage)), count * page, {}};
  const std::vector<uint32_t> ids = test::HostKvExtents::mixedPages(spread, count, 3);
  out.extents.writeTable(ids, out.table);
  out.layer = out.extents.layer(1);
  const MetalBuffer latents = bf16s(backend, uint64_t{out.tokens} * kLatent, 1.0f),
                    indexKeys = bf16s(backend, uint64_t{out.tokens} * LATENT_INDEX_DIM, 1.0f);
  CommandGraph graph;
  LatentIndex::addStore(graph, latents, indexKeys, {out.table, out.layer}, 0, out.tokens, 1);
  run(backend, graph);
  return out;
}

// A verify step's scores and values through the tiled kernels, and their
// softmax, sum and rotation, against the paged attention and a rotation. Those
// take every row of the step's plan, since its rows set the parts a row's keys
// are summed in; the tiled kernels take the first `rows` of them.
void stepAttention(MetalBackend &backend, const Pages &pool, FixedShapes *fixed, uint32_t rows, uint32_t ringSlots,
                   uint32_t keys = LATENT_SCORES_TILED_KEYS) {
  constexpr uint32_t planned = 8;
  constexpr uint32_t heads = LATENT_SCORES_TILED_HEADS, stride = LATENT_SCORES_TILED_KEYS, window = 64;
  std::vector<uint32_t> indices(size_t{planned} * stride, 0), counts(planned);
  for (uint32_t r = 0; r < planned; ++r) {
    // One key, all keys, and part blocks.
    counts[r] = r == 0 ? keys : r == 1 ? 1 : 33 + 71 * r;
    for (uint32_t i = 0; i < counts[r]; ++i)
      indices[size_t{r} * stride + i] =
          i < window ? (uint32_t(rng() % (ringSlots + rows)) | LATENT_ATTENTION_WINDOW_KEY)
                     : uint32_t(rng() % pool.tokens);
  }
  const uint64_t values = uint64_t{rows} * heads * kLatent, plannedValues = uint64_t{planned} * heads * kLatent;
  const MetalBuffer q = bf16s(backend, plannedValues, 1.0f), step = bf16s(backend, uint64_t{planned} * kLatent, 1.0f),
                    ring = bf16s(backend, uint64_t{std::max(ringSlots, 1u)} * kLatent, 1.0f),
                    indexBuffer = upload(backend, indices), countBuffer = upload(backend, counts),
                    sinks = f32s(backend, heads, 1.0f), frequencies = f32s(backend, kPairs, 0.3f),
                    positions = upload(backend, positionsFrom(planned));
  const LatentAttention::WindowLatents latents{step, ringSlots ? ring : MetalBuffer{}, ringSlots};
  const LatentAttention::CompressedKeys compressed{{}, pool.table, pool.layer, true, planned};
  const uint64_t scoreBytes = uint64_t{planned} * heads * stride * 4;
  MetalBuffer generalScores = raw(backend, scoreBytes), stepScores = raw(backend, scoreBytes);
  MetalBuffer parts = raw(backend, LatentAttention::partBytes(heads, planned)), out = raw(backend, plannedValues * 4);
  MetalBuffer want = raw(backend, plannedValues * 2, kUnwritten), got = raw(backend, values * 2, kUnwritten);
  constexpr float scale = 0.0441941738f;
  CommandGraph general, tiled;
  LatentAttention::add(general, q, latents, compressed, indexBuffer, countBuffer, sinks, generalScores, parts, out,
                       heads, stride, scale, planned);
  LatentRotation::add(general, out, true, {}, frequencies, positions, want,
                      {heads, kLatent, kPairs, true, LatentRounding::Fp8, false, 0.0f}, planned);
  LatentAttention::addStepScores(tiled, q, latents, compressed, indexBuffer, countBuffer, stepScores, heads, stride,
                                 scale, rows, fixed);
  LatentAttention::addStepValues(tiled, stepScores, latents, compressed, indexBuffer, countBuffer, sinks, frequencies,
                                 positions, got, heads, stride, kPairs, rows, fixed);
  const std::string suffix = fixed && rows == 1 ? "_fixed" : "";
  const std::string at =
      "step attention, " + std::to_string(rows) + " rows, ring " + std::to_string(ringSlots) + suffix;
  picked(general, "latent_attention_scores_paged", at);
  picked(tiled, "latent_attention_step_scores" + suffix, at);
  picked(tiled, "latent_attention_step_values" + suffix, at);
  run(backend, general);
  run(backend, tiled);
  same(want, got, values * 2, at + ": rotated values");
}

// The indexer's tiled scores and selection against the general ones; zero
// weights make every score equal.
void indexTiles(MetalBackend &backend, const Pages &pool, uint32_t rows, uint32_t columns, bool ties) {
  constexpr uint32_t heads = LATENT_INDEX_MAX_HEADS, ratio = 2, k = 512;
  const uint32_t stride = LatentIndex::tileColumns(columns), groups = columns;
  std::vector<uint32_t> positions(rows);
  for (uint32_t r = 0; r < rows; ++r)
    positions[r] = rows == 1 ? groups * ratio - 1 : r == 0 ? ratio - 1 : groups * ratio - r;
  const MetalBuffer q = bf16s(backend, uint64_t{rows} * heads * LATENT_INDEX_DIM, 1.0f),
                    weights = ties ? raw(backend, uint64_t{rows} * heads * 4)
                                   : f32s(backend, uint64_t{rows} * heads, 1.0f),
                    at = upload(backend, positions);
  const uint64_t bytes = uint64_t{rows} * stride * 4;
  MetalBuffer want = raw(backend, bytes, kUnwritten), got = raw(backend, bytes, kUnwritten);
  const LatentIndex::PagedKeys keys{pool.table, pool.layer};
  CommandGraph general, tiled;
  LatentIndex::addScores(general, q, weights, keys, at, want, heads, groups, stride, ratio, 0.125f, rows);
  LatentIndex::addTileScores(tiled, q, weights, keys, at, got, groups, columns, ratio, 0.125f, rows);
  const std::string where =
      "indexer tiles, " + std::to_string(rows) + " rows, " + std::to_string(columns) + (ties ? " ties" : "");
  picked(tiled, "latent_index_scores_tiles", where);
  run(backend, general);
  run(backend, tiled);
  for (uint32_t r = 0; r < rows; ++r)
    same(backend.view(want, uint64_t{r} * stride * 4, uint64_t{columns} * 4),
         backend.view(got, uint64_t{r} * stride * 4, uint64_t{columns} * 4), uint64_t{columns} * 4,
         where + ": scores of row " + std::to_string(r));
  {
    const float *last = static_cast<const float *>(want.contents()) + size_t{rows - 1} * stride;
    check(std::any_of(last, last + columns, [&](float v) { return v != last[0]; }) != ties, where + ": keys read");
  }
  // Both selections read the general scores; the block maxima of both are one
  // kernel, so they are not compared.
  const uint64_t selectedBytes = uint64_t{rows} * k * 4;
  MetalBuffer wantSelected = raw(backend, selectedBytes, kUnwritten),
              gotSelected = raw(backend, selectedBytes, kUnwritten);
  CommandGraph after, afterTiled;
  LatentIndex::addSelect(after, want, wantSelected, groups, k, stride, k, rows);
  LatentIndex::addTileSelect(afterTiled, want, gotSelected, columns, k, k, rows);
  picked(afterTiled, "latent_index_select_", where);
  run(backend, after);
  run(backend, afterTiled);
  same(wantSelected, gotSelected, selectedBytes, where + ": selection");
}

// The kernels that read a lane's row count and a row's kept blocks against
// those that read neither: a count of all rows but the last and every block
// kept leave each row below the count its bits.
void filteredIndex(MetalBackend &backend, const Pages &pool, uint32_t rows, uint32_t groups) {
  constexpr uint32_t heads = LATENT_INDEX_MAX_HEADS, ratio = 2, k = 512, block = LATENT_INDEX_TILE;
  const uint32_t blocks = (groups + block - 1) / block, live = rows - 1;
  std::vector<uint32_t> positions(rows), every(size_t{rows} * blocks);
  for (uint32_t r = 0; r < rows; ++r) positions[r] = r == 0 ? ratio - 1 : groups * ratio - r;
  for (uint32_t i = 0; i < every.size(); ++i) every[i] = i % blocks;
  const MetalBuffer q = bf16s(backend, uint64_t{rows} * heads * LATENT_INDEX_DIM, 1.0f),
                    weights = f32s(backend, uint64_t{rows} * heads, 1.0f), at = upload(backend, positions),
                    count = upload(backend, std::vector<uint32_t>{live}), kept = upload(backend, every);
  const LatentIndex::Filter filter{count, 0, kept, block, blocks};
  const uint64_t scoreBytes = uint64_t{rows} * groups * 4, selectedBytes = uint64_t{rows} * k * 4,
                 blockBytes = uint64_t{rows} * blocks * 4;
  MetalBuffer scores[2], selected[2], maxima[2];
  CommandGraph general, filtered;
  for (uint32_t side = 0; side < 2; ++side) {
    scores[side] = raw(backend, scoreBytes, kUnwritten);
    selected[side] = raw(backend, selectedBytes, kUnwritten);
    maxima[side] = raw(backend, blockBytes, kUnwritten);
    CommandGraph &graph = side ? filtered : general;
    const LatentIndex::Filter with = side ? filter : LatentIndex::Filter{};
    const LatentIndex::Filter lane = side ? LatentIndex::Filter{count, 0, {}, 0, 0} : LatentIndex::Filter{};
    LatentIndex::addScores(graph, q, weights, {pool.table, pool.layer}, at, scores[side], heads, groups, groups, ratio,
                           0.125f, rows, with);
    LatentIndex::addSelect(graph, scores[side], selected[side], groups, k, groups, k, rows, with);
    LatentIndex::addBlocks(graph, scores[side], at, maxima[side], groups, groups, block, ratio, rows, lane);
  }
  const std::string where = "filtered index, " + std::to_string(rows) + " rows, " + std::to_string(groups) + " groups";
  picked(filtered, "latent_index_scores_paged_filtered", where);
  picked(filtered, "latent_index_select_filtered", where);
  picked(filtered, "latent_index_blocks_filtered", where);
  run(backend, general);
  run(backend, filtered);
  same(scores[0], scores[1], uint64_t{live} * groups * 4, where + ": scores");
  same(selected[0], selected[1], uint64_t{live} * k * 4, where + ": selection");
  same(maxima[0], maxima[1], uint64_t{live} * blocks * 4, where + ": block maxima");
}

// The selection's forms by the stride's size, from scores alone.
void selectForms(MetalBackend &backend, uint32_t columns, const std::string &kernel) {
  constexpr uint32_t rows = 2, k = 512;
  const uint32_t stride = LatentIndex::tileColumns(columns);
  std::vector<float> scores(size_t{rows} * stride, -INFINITY);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t c = 0; c < (r ? k / 2 : columns); ++c) scores[size_t{r} * stride + c] = float(int(rng() % 41) - 20);
  const MetalBuffer all = upload(backend, scores);
  const uint64_t bytes = uint64_t{rows} * k * 4;
  MetalBuffer want = raw(backend, bytes, kUnwritten), got = raw(backend, bytes, kUnwritten);
  CommandGraph general, tiled;
  LatentIndex::addSelect(general, all, want, columns, k, stride, k, rows);
  LatentIndex::addTileSelect(tiled, all, got, columns, k, k, rows);
  const std::string at = kernel + ", " + std::to_string(columns) + " groups";
  picked(tiled, kernel, at);
  run(backend, general);
  run(backend, tiled);
  same(want, got, bytes, at);
}

// ------------------------------------------------ matrices
struct Tensor {
  uint32_t outputs, inputs;
  QuantizedSegment segment;
};
Tensor makeTensor(MetalBackend &backend, gguf_reference::Fmt f, uint32_t outputs, uint32_t inputs) {
  const std::vector<uint8_t> native = gguf_reference::makeNative(f, outputs, inputs, rng);
  const auto planes = gguf_reference::repack(f, native, outputs, inputs, nullptr);
  return {outputs, inputs, QuantizedSegment::planes(f, outputs, inputs, upload(backend, planes.w0),
                                   kQuantFormats[f].plane1_bytes ? upload(backend, planes.w1) : MetalBuffer{},
                                   upload(backend, planes.meta))};
}
// Each format and size once: the largest are a hundred million weights.
std::map<std::array<uint32_t, 4>, Tensor> made;
Tensor tensor(MetalBackend &backend, gguf_reference::Fmt f, uint32_t outputs, uint32_t inputs, uint32_t copy = 0) {
  const std::array<uint32_t, 4> key{uint32_t(f), outputs, inputs, copy};
  auto found = made.find(key);
  if (found == made.end()) found = made.emplace(key, makeTensor(backend, f, outputs, inputs)).first;
  return found->second;
}
Projection projection(const Tensor &t) {
  BlockWeights blocks;
  blocks.segments.push_back(t.segment);
  return Projection(t.outputs, t.inputs, std::move(blocks));
}
LinearScratch scratchFor(MetalBackend &backend, const LinearScratchSize &size) {
  LinearScratch scratch;
  scratch.input = raw(backend, size.input);
  scratch.sums = raw(backend, size.sums);
  scratch.partials = raw(backend, size.partials);
  scratch.counters = raw(backend, size.counters);
  return scratch;
}
// The rows of a decode step's plan, whose matrix tile runs at one row too.
constexpr uint32_t kStorage = GGUF_FRAGMENT_ROWS, kPlanRows = 8;
LinearScratchSize sizeOf(const Linear &linear, const Projection &p, uint32_t rows, uint32_t planRows = kPlanRows) {
  return linear.plan(p, rows, LinearEpilogue::None, nullptr, planRows).scratchSize();
}

// The K partitions of the device's matrix plan of `p`; 0 where its plan is
// another. The joined kernels take some of these only, so a case the device
// plans otherwise is left out, and says so.
uint32_t matrixSplits(const Linear &linear, const Projection &p, uint32_t rows, uint32_t planRows = kPlanRows) {
  const LinearPlan plan = linear.plan(p, rows, LinearEpilogue::None, nullptr, planRows);
  return plan.configuration().tile == LinearTile::GgufMatrix ? plan.configuration().splits : 0;
}
bool planned(bool fits, const std::string &what) {
  if (!fits) ++skipped, std::cout << what << " skipped: this GPU plans it otherwise\n";
  return fits;
}

// The indexer's scores, choice and key lists in one dispatch, or its choice
// and lists from scores, against the dispatches they join. Ties: every score
// equal, so the choice's border falls among equal scores.
struct Choice {
  MetalBuffer scores, selected, indices, counts;
};
constexpr uint32_t kListWindow = 32, kListStride = kListWindow + LATENT_LISTS_SELECTED;
Choice choice(MetalBackend &backend, uint32_t rows, uint32_t stride) {
  return {raw(backend, uint64_t{rows} * stride * 4, kUnwritten),
          raw(backend, uint64_t{rows} * LATENT_LISTS_SELECTED * 4, kUnwritten),
          raw(backend, uint64_t{rows} * kListStride * 4, kUnwritten), raw(backend, uint64_t{rows} * 4, kUnwritten)};
}
// The groups and keys of the rows below a lane's limit, and every row's count.
void sameChoice(const Choice &want, const Choice &got, uint32_t rows, uint32_t live, const std::string &at) {
  same(want.selected, got.selected, uint64_t{live} * LATENT_LISTS_SELECTED * 4, at + ": chosen groups");
  same(want.indices, got.indices, uint64_t{live} * kListStride * 4, at + ": key lists");
  same(want.counts, got.counts, uint64_t{rows} * 4, at + ": key counts");
}

enum class Lists { Scored, Beside };

void indexLists(MetalBackend &backend, const Pages &pool, const Linear &linear, uint32_t rows, uint32_t groups,
                bool ties, Lists form, uint32_t limit = 0) {
  constexpr uint32_t heads = LATENT_INDEX_MAX_HEADS, ratio = 2, k = LATENT_LISTS_SELECTED, vectors = 64;
  const uint32_t stride = LatentIndex::tileColumns(groups);
  std::vector<uint32_t> positions(rows);
  for (uint32_t r = 0; r < rows; ++r)
    positions[r] = rows == 1 ? groups * ratio - 1 : r == 0 ? ratio - 1 : groups * ratio - r;
  const MetalBuffer q = bf16s(backend, uint64_t{rows} * heads * LATENT_INDEX_DIM, 1.0f),
                    weights = ties ? raw(backend, uint64_t{rows} * heads * 4)
                                   : f32s(backend, uint64_t{rows} * heads, 1.0f),
                    at = upload(backend, positions);
  const Choice want = choice(backend, rows, stride), got = choice(backend, rows, stride);
  const MetalBuffer limits = limit ? upload(backend, std::vector<uint32_t>{limit}) : MetalBuffer{};
  const LatentIndex::Filter filter = limit ? LatentIndex::Filter{limits, 0, {}, 0, 0} : LatentIndex::Filter{};
  const uint32_t live = limit ? limit : rows;
  const LatentAttention::SplitKeys keys{kListWindow, 48, 701, ratio, limits, 0};
  const LatentIndex::PagedKeys paged{pool.table, pool.layer};
  const LatentIndexLists::Scores scores{.queries = q, .weights = weights, .keys = paged, .positions = at,
                                        .scores = got.scores,
                                        .groups = groups,
                                        .columns = groups,
                                        .ratio = ratio,
                                        .weightScale = 0.125f,
                                        .rows = rows,
                                        .filter = filter,
                                        .highest = raw(backend, uint64_t{rows} * (stride / 4 + 64) * 4),
                                        .arrivals = raw(backend, uint64_t{rows} * 4)};
  const LatentNorms::KeyLists lists{at, got.selected, got.indices, got.counts, keys, k, kListStride, rows};
  CommandGraph general, joined;
  LatentIndex::addScores(general, q, weights, paged, at, want.scores, heads, groups, stride, ratio, 0.125f, rows,
                         filter);
  LatentIndex::addSelect(general, want.scores, want.selected, groups, k, stride, k, rows, filter);
  LatentAttention::addKeys(general, at, want.selected, want.indices, want.counts, keys, k, kListStride, rows);
  const std::string size = ", " + std::to_string(rows) + " rows, " + std::to_string(groups) + " groups" +
                           (ties ? ", ties" : "") + (limit ? ", limited" : "");
  std::string kernel = "latent_index_lists";
  MetalBuffer wantOutput, gotOutput;
  uint64_t outputBytes = 0;
  if (form == Lists::Scored) {
    LatentIndexLists::add(joined, scores, lists);
  } else {
    constexpr uint32_t inputs = 1280, width = 512, outputs = vectors * width;
    kernel = "latent_index_lists_matrix";
    const Projection p = projection(tensor(backend, gguf_reference::Q4K, outputs, inputs));
    const MetalBuffer input = bf16s(backend, uint64_t{kStorage} * inputs, 1.0f),
                      frequencies = f32s(backend, kPairs, 0.3f);
    outputBytes = uint64_t{rows} * outputs * 2;
    wantOutput = raw(backend, uint64_t{kStorage} * outputs * 2, kUnwritten);
    gotOutput = raw(backend, uint64_t{kStorage} * outputs * 2, kUnwritten);
    if (!planned(matrixSplits(linear, p, rows) == 1, kernel + size)) return;
    const auto tile = linear.matrixTile(p, input, gotOutput, rows, kPlanRows);
    check(tile.has_value(), kernel + size + ": the matrix is one tile");
    if (!tile) return;
    linear.addProjection(general, input, p, wantOutput, rows, scratchFor(backend, sizeOf(linear, p, rows)), kPlanRows);
    LatentRotation::addQuery(general, wantOutput, frequencies, at, vectors, width, kPairs, rows);
    LatentIndexLists::addBeside(joined, scores, lists, {*tile, input, gotOutput, frequencies, width, kPairs});
  }
  const std::string where = kernel + size;
  picked(joined, kernel, where);
  run(backend, general);
  run(backend, joined);
  for (uint32_t r = 0; r < live; ++r)
    same(backend.view(want.scores, uint64_t{r} * stride * 4, uint64_t{groups} * 4),
         backend.view(got.scores, uint64_t{r} * stride * 4, uint64_t{groups} * 4), uint64_t{groups} * 4,
         where + ": scores of row " + std::to_string(r));
  sameChoice(want, got, rows, live, where);
  if (form == Lists::Beside) same(wantOutput, gotOutput, outputBytes, where + ": turned matrix");
}

// The path of a sequence past the candidate blocks: the candidate layer keeps
// its best 2048 blocks of 8 groups, and a later layer scores, chooses and lists
// those alone. The tiled kernels and the joined lists against the general
// dispatches, with blocks of random maxima and, in one row, all equal.
void keptBlocks(MetalBackend &backend, const Pages &pool, uint32_t rows, uint32_t groups) {
  constexpr uint32_t heads = LATENT_INDEX_MAX_HEADS, ratio = 1, block = LATENT_INDEX_TILE, keep = 2048,
                     k = LATENT_LISTS_SELECTED, columns = keep * block;
  const uint32_t blocks = (groups + block - 1) / block, stride = LatentIndex::tileColumns(groups),
                 live = rows - 1, room = LatentIndex::tileColumns(stride / block);
  std::vector<uint32_t> positions(rows);
  for (uint32_t r = 0; r < rows; ++r) positions[r] = (groups - 5 * r) * ratio - 1;
  std::vector<float> heading = floats(uint64_t{rows} * heads, 1.0f);
  std::fill_n(heading.begin() + heads, heads, 0.0f);
  const MetalBuffer q = bf16s(backend, uint64_t{rows} * heads * LATENT_INDEX_DIM, 1.0f),
                    weights = upload(backend, heading), at = upload(backend, positions),
                    count = upload(backend, std::vector<uint32_t>{live});
  const LatentIndex::PagedKeys paged{pool.table, pool.layer};
  const LatentIndex::Filter lane{count, 0, {}, 0, 0};
  const uint64_t fullBytes = uint64_t{rows} * stride * 4, keptBytes = uint64_t{rows} * keep * 4,
                 scoreBytes = uint64_t{rows} * columns * 4, maximaBytes = uint64_t{rows} * room * 4;
  const std::string where = "kept blocks, " + std::to_string(groups) + " groups";

  // The candidate layer: every group's score, each block's highest, the choice.
  MetalBuffer wantAll = raw(backend, fullBytes, kUnwritten), gotAll = raw(backend, fullBytes, kUnwritten);
  MetalBuffer wantMaxima = raw(backend, maximaBytes, kUnwritten), gotMaxima = raw(backend, maximaBytes, kUnwritten);
  MetalBuffer wantKept = raw(backend, keptBytes, kUnwritten), gotKept = raw(backend, keptBytes, kUnwritten);
  CommandGraph general, tiled;
  LatentIndex::addScores(general, q, weights, paged, at, wantAll, heads, groups, stride, ratio, 0.125f, rows, lane);
  LatentIndex::addBlocks(general, wantAll, at, wantMaxima, groups, stride, block, ratio, rows, lane);
  LatentIndex::addSelect(general, wantMaxima, wantKept, blocks, keep, blocks, keep, rows, lane);
  LatentIndex::addTileScores(tiled, q, weights, paged, at, gotAll, groups, groups, ratio, 0.125f, rows, lane);
  LatentIndex::addTileBlocks(tiled, gotAll, at, gotMaxima, groups, ratio, rows, lane);
  LatentIndex::addTileSelect(tiled, gotMaxima, gotKept, blocks, keep, keep, rows, lane);
  picked(tiled, "latent_index_scores_tiles", where);
  run(backend, general);
  run(backend, tiled);
  same(wantKept, gotKept, uint64_t{live} * keep * 4, where + ": blocks chosen");
  auto *held = static_cast<uint32_t *>(wantKept.contents());
  check(std::find(held, held + keep, blocks - 1) != held + keep, where + ": the part block is kept");
  // The kernels read a row's kept list before its limit: a row past it holds an
  // earlier step's, as in the engine.
  std::copy_n(held, keep, held + size_t{live} * keep);

  // The candidate layer's joined lists, over every group.
  const LatentAttention::SplitKeys keys{kListWindow, 48, 701, ratio, count, 0};
  const Choice wantWhole = choice(backend, rows, stride), gotWhole = choice(backend, rows, stride);
  const auto listed = [&](const Choice &out, LatentIndex::Filter filter, uint32_t columns) {
    return LatentIndexLists::Scores{.queries = q,
                                    .weights = weights,
                                    .keys = paged,
                                    .positions = at,
                                    .scores = out.scores,
                                    .groups = groups,
                                    .columns = columns,
                                    .ratio = ratio,
                                    .weightScale = 0.125f,
                                    .rows = rows,
                                    .filter = filter,
                                    .highest = raw(backend, uint64_t{rows} * (columns / 4 + 64) * 4),
                                    .arrivals = raw(backend, uint64_t{rows} * 4)};
  };
  const auto lists_of = [&](const Choice &out) {
    return LatentNorms::KeyLists{at, out.selected, out.indices, out.counts, keys, k, kListStride, rows};
  };
  CommandGraph every, joinedEvery;
  LatentIndex::addSelect(every, wantAll, wantWhole.selected, groups, k, stride, k, rows, lane);
  LatentAttention::addKeys(every, at, wantWhole.selected, wantWhole.indices, wantWhole.counts, keys, k, kListStride,
                           rows);
  LatentIndexLists::add(joinedEvery, listed(gotWhole, lane, groups), lists_of(gotWhole));
  run(backend, every);
  run(backend, joinedEvery);
  for (uint32_t r = 0; r < live; ++r)
    same(backend.view(wantAll, uint64_t{r} * stride * 4, uint64_t{groups} * 4),
         backend.view(gotWhole.scores, uint64_t{r} * stride * 4, uint64_t{groups} * 4), uint64_t{groups} * 4,
         where + ", all groups joined: scores of row " + std::to_string(r));
  sameChoice(wantWhole, gotWhole, rows, live, where + ", all groups joined");

  // A later layer, over the kept blocks of the general choice.
  const LatentIndex::Filter filter{count, 0, wantKept, block, keep};
  MetalBuffer wantScores = raw(backend, scoreBytes, kUnwritten), gotScores = raw(backend, scoreBytes, kUnwritten);
  const Choice want = choice(backend, rows, columns), parts = choice(backend, rows, columns),
               joined = choice(backend, rows, columns);
  CommandGraph reference, pieces;
  LatentIndex::addScores(reference, q, weights, paged, at, wantScores, heads, groups, columns, ratio, 0.125f, rows,
                         filter);
  LatentIndex::addSelect(reference, wantScores, want.selected, columns, k, columns, k, rows, filter);
  LatentAttention::addKeys(reference, at, want.selected, want.indices, want.counts, keys, k, kListStride, rows);
  LatentIndex::addTileScores(pieces, q, weights, paged, at, gotScores, groups, columns, ratio, 0.125f, rows, filter);
  LatentIndex::addTileSelect(pieces, wantScores, parts.selected, columns, k, k, rows, filter);
  picked(pieces, "latent_index_scores_tiles_kept", where);
  run(backend, reference);
  run(backend, pieces);
  same(wantScores, gotScores, uint64_t{live} * columns * 4, where + ": kept scores");
  same(want.selected, parts.selected, uint64_t{live} * k * 4, where + ": kept selection");

  const LatentIndexLists::Scores scored = listed(joined, filter, columns);
  CommandGraph lists;
  LatentIndexLists::add(lists, scored, lists_of(joined));
  picked(lists, "latent_index_lists", where);
  run(backend, lists);
  same(wantScores, joined.scores, uint64_t{live} * columns * 4, where + ": joined scores");
  sameChoice(want, joined, rows, live, where + ", joined");
}

// The indexer's queries and head weights in one dispatch against its two
// float projections and the queries' rotation.
void indexQueries(MetalBackend &backend, uint32_t rows) {
  constexpr uint32_t heads = LATENT_INDEX_MAX_HEADS, dim = LATENT_INDEX_DIM, outputs = heads * dim, rank = 1280,
                     hidden = 5120, pairs = 32;
  const QuantizedSegment query = QuantizedSegment::rows(GGUF_FMT_BF16, outputs, rank,
                                                        bf16s(backend, uint64_t{outputs} * rank, 0.1f)),
                         weight = QuantizedSegment::rows(GGUF_FMT_BF16, heads, hidden,
                                                         bf16s(backend, uint64_t{heads} * hidden, 0.1f));
  const MetalBuffer latents = bf16s(backend, uint64_t{rows} * rank, 1.0f),
                    normalized = bf16s(backend, uint64_t{rows} * hidden, 1.0f),
                    frequencies = f32s(backend, pairs, 0.3f), positions = upload(backend, positionsFrom(rows));
  const uint64_t queryBytes = uint64_t{rows} * outputs * 2, weightBytes = uint64_t{rows} * heads * 4;
  MetalBuffer projected = raw(backend, queryBytes * 2);
  MetalBuffer want = raw(backend, queryBytes, kUnwritten), got = raw(backend, queryBytes, kUnwritten);
  MetalBuffer wantWeights = raw(backend, weightBytes, kUnwritten), gotWeights = raw(backend, weightBytes, kUnwritten);
  CommandGraph general, joined;
  const FloatProjection queries{&query, projected, outputs, 0, {}};
  addGgufFloat(general, latents, std::span(&queries, 1), rows, FloatOutput::Float32);
  LatentRotation::add(general, projected, true, {}, frequencies, positions, want,
                      {heads, dim, pairs, false, LatentRounding::Fp4Pow2Scale, false, 0.0f}, rows);
  const FloatProjection headWeights{&weight, wantWeights, heads, 0, {}};
  addGgufFloat(general, normalized, std::span(&headWeights, 1), rows, FloatOutput::Float32);
  check(LatentIndex::takesQueries(query, weight, heads, pairs), "latent_index_queries: taken");
  LatentIndex::addQueries(joined, latents, query, normalized, weight, frequencies, positions, got, gotWeights, heads,
                          pairs, rows);
  const std::string at = "latent_index_queries, " + std::to_string(rows) + " rows";
  picked(joined, "latent_index_queries", at);
  run(backend, general);
  run(backend, joined);
  same(want, got, queryBytes, at + ": queries");
  same(wantWeights, gotWeights, weightBytes, at + ": head weights");
}

// One row of the two matrices whose sizes a kernel has in its code.
void fixedMatrix(MetalBackend &backend, const Linear &linear, uint32_t inputs, uint32_t outputs) {
  const Projection p = projection(tensor(backend, gguf_reference::Q4K, outputs, inputs));
  const MetalBuffer input = bf16s(backend, uint64_t{kStorage} * inputs, 1.0f);
  const uint64_t bytes = uint64_t{outputs} * 2, room = kStorage * bytes;
  MetalBuffer want = raw(backend, room, kUnwritten), got = raw(backend, room, kUnwritten);
  const LinearScratch s = scratchFor(backend, sizeOf(linear, p, 1));
  CommandGraph general, fixed;
  const std::string at = "gguf_matrix_a_fixed, " + std::to_string(inputs) + "x" + std::to_string(outputs);
  if (!planned(matrixSplits(linear, p, 1) == 1, at)) return;
  linear.addProjection(general, input, p, want, 1, s, kPlanRows);
  check(linear.addProjectionFixed(fixed, input, p, got, 1, kPlanRows), at + ": taken");
  picked(fixed, "gguf_matrix_a_fixed", at);
  run(backend, general);
  run(backend, fixed);
  same(want, got, bytes, at);
}

void sharedInputs(MetalBackend &backend, const Linear &linear, uint32_t rows) {
  constexpr uint32_t inputs = 5120;
  const Projection a = projection(tensor(backend, gguf_reference::Q4K, 1536, inputs)),
                   b = projection(tensor(backend, gguf_reference::Q5K, 512, inputs));
  const MetalBuffer input = bf16s(backend, uint64_t{kStorage} * inputs, 1.0f);
  const uint64_t first = uint64_t{rows} * a.outputSize * 2, second = uint64_t{rows} * b.outputSize * 2;
  MetalBuffer want[2] = {raw(backend, first / rows * kStorage, kUnwritten),
                         raw(backend, second / rows * kStorage, kUnwritten)};
  MetalBuffer got[2] = {raw(backend, first / rows * kStorage, kUnwritten),
                         raw(backend, second / rows * kStorage, kUnwritten)};
  LinearScratchSize size = sizeOf(linear, a, rows);
  size.include(sizeOf(linear, b, rows));
  const LinearScratch s = scratchFor(backend, size);
  CommandGraph general, joined;
  linear.addProjection(general, input, a, want[0], rows, s, kPlanRows);
  linear.addProjection(general, input, b, want[1], rows, s, kPlanRows);
  const std::string at = "gguf_matrix_inputs, " + std::to_string(rows) + " rows";
  const uint32_t of[2] = {matrixSplits(linear, a, rows), matrixSplits(linear, b, rows)};
  if (!planned(of[0] && of[1] && std::max(of[0], of[1]) <= GGUF_COLUMN_SPLITS, at)) return;
  check(linear.addInputs(joined, input, {&a, &b}, {got[0], got[1]}, rows, kPlanRows), at + ": taken");
  picked(joined, "gguf_matrix_inputs", at);
  run(backend, general);
  run(backend, joined);
  same(want[0], got[0], first, at + ": first");
  same(want[1], got[1], second, at + ": second");
}

// The eight grouped output projections whose splits the kernel folds itself.
void outputFold(MetalBackend &backend, const Linear &linear, uint32_t rows, bool fixed) {
  constexpr uint32_t inputs = 4096, rank = 1024, joined = 8 * rank;
  std::vector<Projection> groups;
  for (uint32_t g = 0; g < 8; ++g) groups.push_back(projection(tensor(backend, gguf_reference::Q5K, rank, inputs, g)));
  const MetalBuffer input = bf16s(backend, uint64_t{kStorage} * 8 * inputs, 1.0f);
  const uint64_t bytes = uint64_t{kStorage} * joined * 2, read = uint64_t{rows} * joined * 2;
  MetalBuffer want = raw(backend, bytes, kUnwritten), got = raw(backend, bytes, kUnwritten);
  LinearScratchSize size = sizeOf(linear, groups.front(), rows, 8);
  size.partials = uint64_t{8} * joined * 4 * 4;
  size.counters = joined / 2;
  const LinearScratch a = scratchFor(backend, size), b = scratchFor(backend, size);
  CommandGraph general, folded;
  const std::string at = "gguf_matrix_output8_fold, " + std::to_string(rows) + " rows" + (fixed ? ", fixed" : "");
  if (!planned(matrixSplits(linear, groups.front(), rows, 8) == 4, at)) return;
  check(linear.addGroupedOutput(general, input, groups, want, rows, a, 8), at + ": general taken");
  check(linear.addGroupedOutputFold(folded, input, groups, got, rows, b, 8, fixed), at + ": taken");
  picked(folded, fixed && rows == 1 ? "gguf_matrix_output8_fold_fixed" : "gguf_matrix_output8_fold", at);
  run(backend, general);
  run(backend, folded);
  same(want, got, read, at);
}

// The query projection that turns its outputs, against the projection and then
// the turn.
void turnedQuery(MetalBackend &backend, const Linear &linear, uint32_t rows, FixedShapes *fixed) {
  constexpr uint32_t inputs = 1280, heads = 64, outputs = heads * kLatent;
  const Projection p = projection(tensor(backend, gguf_reference::Q4K, outputs, inputs));
  const MetalBuffer input = bf16s(backend, uint64_t{kStorage} * inputs, 1.0f),
                    frequencies = f32s(backend, kPairs, 0.3f), positions = upload(backend, positionsFrom(rows));
  const uint64_t bytes = uint64_t{rows} * outputs * 2;
  MetalBuffer want = raw(backend, bytes / rows * kStorage, kUnwritten),
              got = raw(backend, bytes / rows * kStorage, kUnwritten);
  const LinearScratch a = scratchFor(backend, sizeOf(linear, p, rows)),
                      b = scratchFor(backend, sizeOf(linear, p, rows));
  CommandGraph general, turned;
  linear.addProjection(general, input, p, want, rows, a, kPlanRows);
  LatentRotation::addQuery(general, want, frequencies, positions, heads, kLatent, kPairs, rows);
  const std::string suffix = fixed && rows == 1 ? "_fixed" : "_m16";
  const std::string at = "gguf_matrix_query_turned" + suffix + ", " + std::to_string(rows) + " rows";
  const uint32_t splits = matrixSplits(linear, p, rows);
  if (!planned(splits && (suffix != "_fixed" || splits == 1), at)) return;
  check(linear.addProjectionTurned(turned, input, p, got, {frequencies, positions, kLatent, kPairs},
                                   rows, b, kPlanRows, fixed),
        at + ": taken");
  picked(turned, "gguf_matrix_query_turned" + suffix, at);
  run(backend, general);
  run(backend, turned);
  same(want, got, bytes, at);
}

void floatPair(MetalBackend &backend, uint32_t rows) {
  constexpr uint32_t inputs = 512;
  const uint32_t outputs[2] = {32, 4096};
  QuantizedSegment weights[2];
  MetalBuffer in[2], want[2], got[2];
  std::array<FloatProjection, 2> joined;
  CommandGraph general, pair;
  for (uint32_t i = 0; i < 2; ++i) {
    weights[i] = QuantizedSegment::rows(GGUF_FMT_BF16, outputs[i], inputs,
                                        bf16s(backend, uint64_t{outputs[i]} * inputs, 0.1f));
    in[i] = bf16s(backend, uint64_t{rows} * inputs, 1.0f);
    const uint64_t bytes = uint64_t{rows} * outputs[i] * 4;
    want[i] = raw(backend, bytes, kUnwritten);
    got[i] = raw(backend, bytes, kUnwritten);
    const FloatProjection alone{&weights[i], want[i], outputs[i], 0, {}};
    addGgufFloat(general, in[i], std::span(&alone, 1), rows, FloatOutput::Float32);
    joined[i] = {&weights[i], got[i], outputs[i], 0, {}};
  }
  const std::string at = "gguf_float_pair_bf16_f32, " + std::to_string(rows) + " rows";
  check(addGgufFloatPair(pair, {in[0], in[1]}, joined, rows), at + ": taken");
  picked(pair, "gguf_float_pair_bf16_f32", at);
  run(backend, general);
  run(backend, pair);
  for (uint32_t i = 0; i < 2; ++i) same(want[i], got[i], uint64_t{rows} * outputs[i] * 4, at);
}

// ------------------------------------------------ routing, Engram, step end
// The few rows' routing against the router and selection of every step, and its
// fixed form against itself over all it writes.
void fewRoutes(MetalBackend &backend, FixedShapes &fixed, uint32_t rows, uint32_t live) {
  constexpr uint32_t experts = MOE_FEW_EXPERTS, inputs = MOE_FEW_INPUTS, topK = 6, slots = topK + 1;
  const MetalBuffer input = bf16s(backend, uint64_t{rows} * inputs, 1.0f),
                    router = bf16s(backend, uint64_t{experts} * inputs, 0.02f), bias = f32s(backend, experts, 0.2f);
  const uint32_t tiles = rows * topK + 1;
  struct Side {
    MetalBuffer scores, selected, weights, tiles, count, grouped, routeRows;
  };
  const uint64_t scoreBytes = uint64_t{rows} * SPLASH_MOE_WIDE_EXPERT_SLOTS * 4,
                 routedBytes = uint64_t{rows} * slots * 4;
  const auto side = [&] {
    return Side{raw(backend, scoreBytes), raw(backend, routedBytes, kUnwritten), raw(backend, routedBytes, kUnwritten),
                raw(backend, uint64_t{tiles} * sizeof(MoeTileDescriptor), kUnwritten),
                raw(backend, sizeof(MoeTileCount) + 64), raw(backend, routedBytes, kUnwritten),
                raw(backend, routedBytes, kUnwritten)};
  };
  const Side general = side(), few = side(), pinned = side();
  CommandGraph reference;
  MoeShape shape;
  shape.hiddenSize = inputs;
  shape.experts = experts;
  shape.expertsPerToken = topK;
  shape.router = MoeRouter::SqrtSoftplusNormalized;
  shape.selectionBias = true;
  shape.sharedSlices = 1;
  shape.sharedGate = false;
  shape.expertIntermediateSize = 2304;
  shape.swigluLimit = 10.0f;
  shape.routedScale = 1.5f;
  MoE::addRoutes(reference, input, QuantizedSegment::rows(GGUF_FMT_BF16, experts, inputs, router), {}, bias,
                 general.scores, general.selected, general.weights, rows, shape, {}, {}, {});
  run(backend, reference);
  const auto add = [&](const Side &s, FixedShapes *record, const std::string &kernel) {
    MoeFewRoutes routes{input, router, bias, raw(backend, sizeof(SplashLaneRows)),
                        raw(backend, uint64_t{moe_few_partials(live)} * 4), raw(backend, 4),
                        s.scores, s.selected, s.weights, s.tiles, s.count, s.grouped, s.routeRows, {}};
    static_cast<SplashLaneRows *>(routes.laneRows.contents())->rows = live;
    routes.params.group = {};
    routes.params.group.rows = rows;
    routes.params.group.tile_rows = 8;
    routes.params.group.top_k = topK;
    routes.params.group.experts = experts;
    routes.params.group.lanes = 1;
    routes.params.group.gate_up_columns = 4608;
    routes.params.group.down_columns = inputs;
    routes.params.live = live;
    routes.params.scale = 1.5f;
    CommandGraph graph;
    MoE::addFewRoutes(graph, routes, record);
    picked(graph, kernel, kernel);
    run(backend, graph);
  };
  const std::string at = "moe_few_routes, " + std::to_string(live) + " of " + std::to_string(rows) + " rows";
  add(few, nullptr, "moe_few_routes_rows");
  same(backend.view(general.selected, 0, uint64_t{live} * slots * 4),
       backend.view(few.selected, 0, uint64_t{live} * slots * 4), uint64_t{live} * slots * 4, at + ": experts");
  same(backend.view(general.weights, 0, uint64_t{live} * slots * 4),
       backend.view(few.weights, 0, uint64_t{live} * slots * 4), uint64_t{live} * slots * 4, at + ": weights");
  if (live != 1) return;
  add(pinned, &fixed, "moe_few_routes_fixed");
  same(few.selected, pinned.selected, routedBytes, at + " fixed: experts");
  same(few.weights, pinned.weights, routedBytes, at + " fixed: weights");
  same(few.tiles, pinned.tiles, uint64_t{tiles} * sizeof(MoeTileDescriptor), at + " fixed: tiles");
  same(few.count, pinned.count, sizeof(MoeTileCount), at + " fixed: tile count");
  const auto *counted = static_cast<const uint8_t *>(few.count.contents());
  check(std::any_of(counted, counted + sizeof(MoeTileCount), [](uint8_t v) { return v != 0; }),
        at + ": tile count written");
  same(few.grouped, pinned.grouped, routedBytes, at + " fixed: grouped routes");
  same(few.routeRows, pinned.routeRows, routedBytes, at + " fixed: route rows");
}

void engramGate(MetalBackend &backend, uint32_t rows) {
  const MetalBuffer streams = f32s(backend, uint64_t{rows} * kWidth, 1.5f),
                    projected = bf16s(backend, uint64_t{rows} * (MHC_STREAMS + 1) * kHidden, 0.7f),
                    weights = f32s(backend, uint64_t{MHC_STREAMS} * kHidden, 1.0f);
  MetalBuffer want = copyOf(backend, streams), got = copyOf(backend, streams);
  CommandGraph general, wide;
  Engram::addGate(general, want, projected, weights, kHidden, kEpsilon, rows);
  Engram::addWideGate(wide, got, projected, weights, kHidden, kEpsilon, rows);
  const std::string at = "engram_gate_wide, " + std::to_string(rows) + " rows";
  picked(wide, "engram_gate_wide", at);
  run(backend, general);
  run(backend, wide);
  same(want, got, uint64_t{rows} * kWidth * 4, at);
  check(std::memcmp(streams.contents(), got.contents(), uint64_t{rows} * kWidth * 4) != 0, at + ": written");
}

// The one dispatch of a lane's state against each layer's ring update and each
// source's open group.
void stateCommit(MetalBackend &backend, uint32_t rows, uint32_t committed, uint32_t retained) {
  constexpr uint32_t layers = 3, sources = 2, ring = 33, narrow = kLatent * 2, wide = kLatent * 4;
  const uint32_t layerRows = rows + 1, sourceRows = rows + 2;
  const uint64_t rings = uint64_t{layers} * ring * narrow, state = rings + uint64_t{sources} * 2 * wide;
  const MetalBuffer stateIn = bf16s(backend, state / 2, 1.0f),
                    latents = bf16s(backend, uint64_t{layers} * layerRows * kLatent, 1.0f),
                    kvRows = f32s(backend, uint64_t{sources} * sourceRows * kLatent, 1.0f),
                    gate = f32s(backend, uint64_t{sources} * sourceRows * kLatent, 1.0f),
                    counts = upload(backend, std::vector<uint32_t>{retained});
  MetalBuffer want = copyOf(backend, stateIn), got = copyOf(backend, stateIn);
  CommandGraph general, joined;
  for (uint32_t l = 0; l < layers; ++l) {
    const uint64_t at = uint64_t{l} * ring * narrow;
    LatentAttention::addRingUpdate(general, backend.view(stateIn, at, ring * narrow),
                                   backend.view(latents, uint64_t{l} * layerRows * narrow, rows * narrow),
                                   backend.view(want, at, ring * narrow), counts, committed, rows, ring, 0);
  }
  for (uint32_t s = 0; s < sources; ++s) {
    const uint64_t from = uint64_t{s} * sourceRows * wide, bytes = uint64_t{rows + 1} * wide;
    LatentAttention::addOpenCommit(general, backend.view(kvRows, from, bytes), backend.view(gate, from, bytes),
                                   backend.view(want, rings + uint64_t{s} * 2 * wide, 2 * wide), counts, committed,
                                   kLatent, 0);
  }
  StepEnd::addStateCommit(joined, {stateIn, got, latents, layerRows, kvRows, gate, sourceRows, layers, sources, ring,
                                   committed, rows, counts, 0, 0});
  const std::string at = "latent_state_commit, " + std::to_string(rows) + " rows after " + std::to_string(committed) +
                         ", " + std::to_string(retained) + " mask";
  picked(joined, "latent_state_commit", at);
  run(backend, general);
  run(backend, joined);
  check(std::memcmp(want.contents(), got.contents(), state) == 0, at + " bitwise");
  check(std::memcmp(stateIn.contents(), got.contents(), state) != 0, at + ": written");
}

// A throw fails its family of cases and the others still run.
template <class F> void family(const std::string &name, F cases) {
  try {
    cases();
  } catch (const std::exception &error) {
    check(false, name + ": " + error.what());
  }
}

void testAll(MetalBackend &backend) {
  const MetalBuffer records = raw(backend, FixedShapes::kBytes);
  FixedShapes fixed(backend, records);
  family("streams", [&] {
    for (const uint32_t rows : {1u, 2u, 5u, 8u}) {
      fusedStreams(backend, rows, true);
      fusedStreams(backend, rows, false);
      aheadPreNorm(backend, rows);
    }
    for (const After before : {After::Attention, After::Experts}) {
      for (const uint32_t rows : {1u, 2u, 5u, 8u}) inputStreams(backend, nullptr, rows, before);
      inputStreams(backend, &fixed, 1, before);
    }
  });
  family("norms, rotations and Engram", [&] {
    for (const uint32_t rows : {1u, 8u}) {
      rotations(backend, rows);
      decodeNorms(backend, rows);
      engramGate(backend, rows);
    }
  });
  family("attention and indexer", [&] {
    {
      const Pages pool = pages(backend, 2 * 1536);
      for (const uint32_t rows : {1u, 2u, 8u}) {
        stepAttention(backend, pool, nullptr, rows, 0);
        stepAttention(backend, pool, nullptr, rows, 24);
      }
      stepAttention(backend, pool, &fixed, 1, 24);
      stepAttention(backend, pool, &fixed, 1, 24, 37);
      indexTiles(backend, pool, 1, 1536, false);
      indexTiles(backend, pool, 3, 701, false);
      indexTiles(backend, pool, 2, 640, true);
      filteredIndex(backend, pool, 3, 701);
      filteredIndex(backend, pool, 8, 1536);
    }
    selectForms(backend, 8000, "latent_index_select_held_8");
    selectForms(backend, 12000, "latent_index_select_held_16");
    selectForms(backend, 20000, "latent_index_select_rounds");
  });
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Decode);
  // The matrix tile, which the matrix kernels stand for, needs simdgroup matmul
  // of quads: M5 and M6.
  const bool quads = linear.calibration().matmulLanes == MatmulLanes::Quads;
  family("float pair and queries", [&] {
    for (const uint32_t rows : {1u, 8u, 33u}) floatPair(backend, rows);
    for (const uint32_t rows : {1u, 8u, 9u}) indexQueries(backend, rows);
  });
  family("index lists", [&] {
    {
      // 16000 positions: rows of more tiles than one level of the choice holds.
      const Pages pool = pages(backend, 16000);
      indexLists(backend, pool, linear, 1, 701, false, Lists::Scored);
      indexLists(backend, pool, linear, 3, 100, false, Lists::Scored);
      indexLists(backend, pool, linear, 2, 701, true, Lists::Scored);
      indexLists(backend, pool, linear, 1, 8000, false, Lists::Scored);
      indexLists(backend, pool, linear, 3, 701, false, Lists::Scored, 2);
      if (quads)
        for (const uint32_t rows : {1u, 8u}) indexLists(backend, pool, linear, rows, 701, false, Lists::Beside);
    }
  });
  family("kept blocks", [&] {
    // Just past the 2048 blocks of 8 a row keeps, and four times that; the
    // last block is not full.
    for (const uint32_t groups : {16397u, 65541u}) keptBlocks(backend, pages(backend, groups), 3, groups);
  });
  family("matrices", [&] {
    if (quads) {
      fixedMatrix(backend, linear, 8192, 5120);
      fixedMatrix(backend, linear, 6144, 25600);
      for (const uint32_t rows : {1u, 8u}) {
        sharedInputs(backend, linear, rows);
          turnedQuery(backend, linear, rows, nullptr);
      }
      outputFold(backend, linear, 1, true);
    outputFold(backend, linear, 8, false);
      turnedQuery(backend, linear, 1, &fixed);
    } else {
      ++skipped, std::cout << "matrix kernels skipped: this GPU takes no matrix tile\n";
    }
  });
  family("routing", [&] {
    fewRoutes(backend, fixed, 1, 1);
    fewRoutes(backend, fixed, 8, 1);
    fewRoutes(backend, fixed, 8, 8);
  });
  family("state commit", [&] {
    stateCommit(backend, 1, 0, 1);
    stateCommit(backend, 8, 30, 0x1F);
    stateCommit(backend, 8, 1000, 0xFF);
  });
  made.clear();
  // A skipped case proves nothing: where the matrix tile runs, none may be.
  if (quads) check(!skipped, "every case ran on this GPU");
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: deepseek41-step-test <metallib>\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      testAll(backend);
    } catch (const std::exception &error) {
      std::cerr << "deepseek41-step-test: " << error.what() << '\n';
      return 1;
    }
    std::cout << ran << " kernel cases run, " << skipped << " skipped: "
              << (failures ? "FAILED " + std::to_string(failures) : std::string("PASSED")) << '\n';
    return failures ? 1 : 0;
  }
}

#pragma once

// A GGUF sparse MoE block for the MoE tests (gguf_moe_test.mm, the kernels;
// expert_store_test.mm, streamed experts): weights in GGUF formats with
// their reference values (GgufFormatReference.hpp), bf16 rows, and the buffers
// a plan runs in. Each draws its random values from the generator its test
// passes, which the test seeds itself: what one test draws never moves the
// inputs of another, whichever ran before it.

#include "GgufFormatReference.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ExpertStore.hpp"
#include "model/Model.hpp"
#include "ops/MoE.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace moe_fixture {

// A prefill chunk whose tiles end ragged.
inline constexpr uint32_t kRaggedChunkRows = 263;
// The most rows a test's MoE step runs, which its buffers hold: the ragged
// chunk's, or a decode step's of the most lanes where it holds more.
inline constexpr uint32_t kMaximumRows =
    std::max(kRaggedChunkRows, splash::model::ExecutionLimits::stepRows(SPLASH_MAXIMUM_BATCH_WIDTH));

inline float bf16(double value) { return float(__bf16(float(value))); }

inline splash::metal::MetalBuffer upload(splash::metal::MetalBackend &backend, const void *data, uint64_t bytes,
                                         const char *label) {
  splash::metal::MetalBuffer buffer = backend.allocateBuffer(bytes, splash::metal::BufferStorage::Shared, label);
  std::memcpy(buffer.contents(), data, bytes);
  return buffer;
}

inline splash::metal::MetalBuffer zeros(splash::metal::MetalBackend &backend, uint64_t bytes, const char *label) {
  if (!bytes) return {};
  splash::metal::MetalBuffer buffer = backend.allocateBuffer(bytes, splash::metal::BufferStorage::Shared, label);
  std::memset(buffer.contents(), 0, bytes);
  return buffer;
}

// The segments of a repacked [rows, K] tensor in format f and of [rows, K] floats.
inline splash::ops::QuantizedSegment planeSegment(splash::metal::MetalBackend &backend, gguf_reference::Fmt f,
                                                  const gguf_reference::Packed &planes, uint32_t rows, uint32_t K) {
  return splash::ops::QuantizedSegment::planes(
      f, rows, K, upload(backend, planes.w0.data(), planes.w0.size(), "gguf-plane0"),
      kQuantFormats[f].plane1_bytes ? upload(backend, planes.w1.data(), planes.w1.size(), "gguf-plane1")
                                    : splash::metal::MetalBuffer{},
      upload(backend, planes.meta.data(), planes.meta.size(), "gguf-meta"));
}
inline splash::ops::QuantizedSegment floatSegment(splash::metal::MetalBackend &backend,
                                                  const std::vector<float> &values, uint32_t rows, uint32_t K) {
  return splash::ops::QuantizedSegment::floats(rows, K, upload(backend, values.data(), values.size() * sizeof(float),
                                                               "gguf-floats"));
}

// A GGUF tensor [rows, K]: its segment, its reference fp32 values and, quantized, its native rows.
struct Tensor {
  splash::ops::QuantizedSegment segment;
  std::vector<float> values;
  std::vector<uint8_t> native;
  uint32_t rows = 0, columns = 0;
  [[nodiscard]] const float *row(uint64_t n) const { return values.data() + n * columns; }
};

inline Tensor quantized(splash::metal::MetalBackend &backend, gguf_reference::Fmt f, uint32_t rows, uint32_t K,
                        std::mt19937 &rng) {
  Tensor t;
  t.native = gguf_reference::makeNative(f, rows, K, rng);
  t.rows = rows;
  t.columns = K;
  t.segment = planeSegment(backend, f, gguf_reference::repack(f, t.native, rows, K, &t.values), rows, K);
  return t;
}

inline Tensor floating(splash::metal::MetalBackend &backend, uint32_t rows, uint32_t K, float scale,
                       std::mt19937 &rng) {
  std::normal_distribution<float> normal(0.0f, scale);
  Tensor t;
  t.rows = rows;
  t.columns = K;
  t.values.resize(uint64_t{rows} * K);
  for (float &v : t.values) v = normal(rng);
  t.segment = floatSegment(backend, t.values, rows, K);
  return t;
}

// bf16 rows in [-1, 1].
inline std::vector<float> activations(uint64_t elements, std::mt19937 &rng) {
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  std::vector<float> values(elements);
  for (float &v : values) v = bf16(unit(rng));
  return values;
}

inline splash::metal::MetalBuffer bfloatBuffer(splash::metal::MetalBackend &backend, const std::vector<float> &values,
                                               const char *label) {
  std::vector<__bf16> bits(values.begin(), values.end());
  return upload(backend, bits.data(), bits.size() * 2, label);
}

// A block of `shape`: its router, shared expert scalar gate (none without
// shape.sharedGate), routed experts' and shared expert's gate, up and down,
// the shared expert's shape.sharedSlices slices in the order the kernels read
// them (ops::BlockExpertProjection), the routed experts' scales of their
// products, their weights with expert e in slot e of one chunk of the routed
// segments (ops::residentExpertChunks), and the formats of the six
// projections.
struct Model {
  splash::ops::MoeShape shape;
  Tensor router, sharedGate;
  std::array<Tensor, 3> routed;   // gate, up, down: experts * N rows
  std::array<Tensor, 3> shared;   // sharedSlices * N rows
  std::vector<float> bias;        // a biased selection's, one an expert
  std::vector<float> scales;      // [3][experts] (ops::BlockMoeWeights::expertScales)
  splash::ops::BlockMoeWeights weights;
  std::array<gguf_reference::Fmt, 6> formats{};

  // Routed expert e's scale of projection z's products (0 gate, 1 up, 2
  // down); 1 for a shared slice (an id from shape.experts on).
  [[nodiscard]] double scale(uint32_t z, uint32_t e) const {
    return e < shape.experts ? scales[uint64_t{z} * shape.experts + e] : 1.0;
  }
};

// The first format from id i on, cyclically, in rows of K values: one whose
// column unit divides K (a GGUF stores no 256-value blocks in rows of 640,
// Qwen3.8-Flash-Next's expert down projections, which take 32-, 64- or
// 128-value blocks: its MLX shared-expert down projection is affine 8 bits in
// groups of 128).
inline gguf_reference::Fmt fitting(size_t i, uint32_t K) {
  for (size_t j = 0; j < gguf_reference::FMT_COUNT; ++j) {
    const gguf_reference::Fmt g = gguf_reference::Fmt((i + j) % gguf_reference::FMT_COUNT);
    if (K % quant_column_unit(kQuantFormats[g].block_elements) == 0) return g;
  }
  throw std::logic_error("no format fits the row");
}

// The model of `shape` in `formats` (gate, up, down, shared gate, up, down).
inline Model makeModel(splash::metal::MetalBackend &backend, const splash::ops::MoeShape &shape,
                       const std::array<gguf_reference::Fmt, 6> &formats, std::mt19937 &rng) {
  const uint32_t hidden = shape.hiddenSize, intermediate = shape.expertIntermediateSize;
  const uint32_t n[3] = {intermediate, intermediate, hidden}, k[3] = {hidden, hidden, intermediate};
  Model m;
  m.shape = shape;
  m.formats = formats;
  m.router = floating(backend, shape.experts, hidden, 0.05f, rng);
  if (shape.sharedGate) m.sharedGate = floating(backend, 1, hidden, 0.05f, rng);
  for (int p = 0; p < 3; ++p) {
    m.routed[p] = quantized(backend, m.formats[p], shape.experts * n[p], k[p], rng);
    // A block without a shared expert has no shared segments.
    if (shape.sharedSlices) m.shared[p] = quantized(backend, m.formats[3 + p], shape.sharedSlices * n[p], k[p], rng);
  }
  splash::ops::BlockMoeWeights gguf;
  gguf.router = m.router.segment;
  gguf.sharedScalarGate = m.sharedGate.segment;
  gguf.gate = {m.routed[0].segment, m.shared[0].segment};
  gguf.up = {m.routed[1].segment, m.shared[1].segment};
  gguf.down = {m.routed[2].segment, m.shared[2].segment};
  // Each expert's scales from 1/4 to 4, as a GGUF's per-expert .scale beside
  // experts of any format multiplies their products.
  std::uniform_real_distribution<float> octaves(-2.0f, 2.0f);
  for (uint32_t i = 0; i < 3 * shape.experts; ++i) m.scales.push_back(std::exp2(octaves(rng)));
  gguf.expertScales = upload(backend, m.scales.data(), m.scales.size() * sizeof(float), "moe-expert-scales");
  // Biases of the scale of the sigmoids' differences, so that they reorder
  // some of the top k.
  if (shape.selectionBias) {
    std::normal_distribution<float> spread(0.0f, 0.02f);
    for (uint32_t e = 0; e < shape.experts; ++e) m.bias.push_back(spread(rng));
    gguf.selectionBias = upload(backend, m.bias.data(), m.bias.size() * sizeof(float), "moe-selection-bias");
  }
  gguf.slotTable = splash::model::residentExpertSlots(backend, shape.experts);
  gguf.slots = shape.experts;
  gguf.chunks = splash::ops::residentExpertChunks(gguf);
  m.weights = gguf;
  return m;
}
// The six formats of format f's model: gate, up and down in f and the next
// two formats, cyclically, and the shared expert's in the three after them,
// each the next that fits its rows; with upInGateFormats, up in the gate's
// formats; with oneFormat, all six in f.
inline std::array<gguf_reference::Fmt, 6> modelFormats(const splash::ops::MoeShape &shape, int f,
                                                       bool upInGateFormats, bool oneFormat = false) {
  const uint32_t k[3] = {shape.hiddenSize, shape.hiddenSize, shape.expertIntermediateSize};
  std::array<gguf_reference::Fmt, 6> formats{};
  for (size_t i = 0; i < formats.size(); ++i)
    formats[i] = oneFormat ? gguf_reference::Fmt(f) : fitting(f + i, k[i % 3]);
  if (upInGateFormats) {
    formats[1] = formats[0];
    formats[4] = formats[3];
  }
  return formats;
}
// The model of `shape` and format f (modelFormats).
inline Model makeModel(splash::metal::MetalBackend &backend, const splash::ops::MoeShape &shape, int f,
                       bool upInGateFormats, std::mt19937 &rng) {
  return makeModel(backend, shape, modelFormats(shape, f, upInGateFormats), rng);
}

// Whether the matrix tile (ops::MoeConfig::matrixTile) reads experts of `m` by
// entry (kernels/common/quant_entries.h: the grid lookup formats), whose sums
// add a group's products in another order than the staged tile's.
inline bool readByEntry(const Model &m) {
  return std::any_of(m.formats.begin(), m.formats.begin() + (m.shape.sharedSlices ? 6 : 3),
                     [](gguf_reference::Fmt f) { return splash::ops::gridLookup(f); });
}

// The weights of `m` with its routed experts copied into a floor chunk of
// floorSlots slots and elastic chunks of chunkSlots slots each after it, the
// last of the rest (ops::ExpertChunks): slot s, which holds expert s, at slot
// s of chunk 0 below floorSlots and at slot (s - floorSlots) % chunkSlots of
// chunk 1 + (s - floorSlots) / chunkSlots from it on, each chunk one buffer
// of its nine regions in turn, as an expert store lays them out.
inline splash::ops::BlockMoeWeights chunkedWeights(splash::metal::MetalBackend &backend, const Model &m,
                                                   uint32_t floorSlots, uint32_t chunkSlots) {
  constexpr uint64_t kRegionAlignment = 16 << 10;
  const std::vector<splash::metal::MetalBuffer> &resident = *m.weights.chunks.planes();
  const uint32_t slots = m.weights.slots;
  // Each region's bytes per slot, in the chunks' order.
  std::array<uint64_t, MOE_EXPERT_CHUNK_ADDRESSES> slotBytes{};
  for (uint32_t z = 0; z < 3; ++z) {
    const splash::ops::QuantizedSegment &routed = m.routed[z].segment;
    const QuantFormat &format = kQuantFormats[routed.formatId];
    const uint64_t groups = uint64_t{routed.outputSize / slots} * (routed.inputSize / 32);
    slotBytes[3 * z] = groups * format.plane0_bytes;
    slotBytes[3 * z + 1] = groups * format.plane1_bytes;
    slotBytes[3 * z + 2] = groups / format.meta_groups * format.meta_bytes;
  }
  std::vector<splash::metal::MetalBuffer> planes;
  for (uint32_t first = 0; first < slots; first += first ? chunkSlots : floorSlots) {
    const uint64_t held = std::min(first ? chunkSlots : floorSlots, slots - first);
    std::array<uint64_t, MOE_EXPERT_CHUNK_ADDRESSES> at{};
    uint64_t bytes = 0;
    for (size_t entry = 0; entry < at.size(); ++entry) {
      at[entry] = bytes;
      bytes += (held * slotBytes[entry] + kRegionAlignment - 1) / kRegionAlignment * kRegionAlignment;
    }
    const splash::metal::MetalBuffer chunk = zeros(backend, bytes, "moe-chunk");
    for (size_t entry = 0; entry < at.size(); ++entry)
      if (slotBytes[entry])
        std::memcpy(static_cast<uint8_t *>(chunk.contents()) + at[entry],
                    static_cast<const uint8_t *>(resident[entry].contents()) + first * slotBytes[entry],
                    held * slotBytes[entry]);
    for (size_t z = 0; z < 3; ++z) {
      const splash::metal::MetalBuffer meta = backend.view(chunk, at[3 * z + 2], held * slotBytes[3 * z + 2]);
      planes.push_back(backend.view(chunk, at[3 * z], held * slotBytes[3 * z]));
      planes.push_back(slotBytes[3 * z + 1] ? backend.view(chunk, at[3 * z + 1], held * slotBytes[3 * z + 1])
                                            : meta);
      planes.push_back(meta);
    }
  }
  splash::ops::BlockMoeWeights weights = m.weights;
  weights.chunks = splash::ops::ExpertChunks::of(std::move(planes), floorSlots, chunkSlots, slots,
                                                 weights.gate.routed, weights.up.routed, weights.down.routed);
  return weights;
}

// The model's six formats, "gate/up/down/shared gate/shared up/shared down".
inline std::string formatNames(const Model &m) {
  std::string names;
  for (const gguf_reference::Fmt format : m.formats)
    names += std::string(names.empty() ? "" : "/") + gguf_reference::fmtName(format);
  return names;
}

// A step's buffers, and the fp32 values of its input and residual rows.
struct Buffers {
  splash::ops::MoeBuffers moe;
  std::vector<float> input, residual;
};

// The scratch `plan` runs in, zeroed.
inline void allocate(splash::metal::MetalBackend &backend, Buffers &b, const splash::ops::MoePlan &plan) {
  const auto &w = plan.workspace();
  for (const splash::ops::MoeScratchField &field : splash::ops::kMoeScratchFields)
    b.moe.scratch.*field.buffer = zeros(backend, w.*field.bytes, "moe-scratch");
}

} // namespace moe_fixture

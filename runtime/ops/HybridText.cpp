#include "ops/HybridText.hpp"

#include "metal/abi/DenseLinear.h"
#include "metal/abi/Gguf.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/SparseSelect.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace splash::ops {

using metal::CommandGraph;
using metal::MetalBuffer;

namespace {
constexpr uint32_t kQuery = SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
constexpr uint32_t kIndex = SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH;
constexpr uint32_t kScoreRows = 64;

uint32_t mqaSplitCount(uint32_t maxKeys, uint32_t rows) noexcept {
  if (rows > 16u || maxKeys <= SPARSE_MQA_SPLIT_KEYS) return 1u;
  return std::min<uint32_t>((maxKeys + SPARSE_MQA_SPLIT_KEYS - 1u) / SPARSE_MQA_SPLIT_KEYS, SPARSE_MQA_MAX_SPLITS);
}

const LatentInt8 *prefillInt8(const LatentWeights &w, uint32_t rows, bool isPrefill) {
  return isPrefill && rows >= 128 && !w.stream ? w.int8.get() : nullptr;
}

// Two signed half-unit E2M1 values per packed byte, low nibble first.
constexpr auto kExpertPairs = [] {
  constexpr int8_t units[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  std::array<int8_t, 512> pairs{};
  for (unsigned i = 0; i < 256; ++i) {
    pairs[2 * i] = units[i & 15];
    pairs[2 * i + 1] = units[i >> 4];
  }
  return pairs;
}();
}

HybridText::HybridText(metal::MetalBackend &backend, uint32_t rows, uint32_t context, uint32_t routes,
                       bool int8Activations)
    : backend_(backend), linear_(backend.capabilities()), capacity_(rows), context_(context), served_(routes),
      int8Activations_(int8Activations) {
  if (!rows || rows > 8192 || !context || context > 1048576 || !routes || routes > LATENT_ROUTES)
    throw std::invalid_argument("invalid hybrid workspace");
  const auto bytes = [&](uint64_t size) {
    auto buffer = backend.allocateBuffer(size, metal::BufferStorage::Shared, "hybrid text scratch");
    scratch_.push_back(buffer);
    return buffer;
  };
  auto matrix = [&](uint64_t width) { return bytes(width * DenseLinear::paddedRows(rows) * 2); };
  constexpr uint32_t page = SPLASH_TARGET_KV_BLOCK_TOKENS;
  const uint32_t count = (context + page - 1) / page;
  pages = bytes(count * 4);
  streams = bytes(uint64_t{rows} * 3 * WIDE_WIDTH * 4);
  input = matrix(WIDE_WIDTH);
  prediction = matrix(WIDE_WIDTH);
  shortcut = matrix(WIDE_WIDTH);
  update = matrix(WIDE_WIDTH);
  zeros_ = bytes(GDP_PACKED_WIDTH * 2);
  // Mixer, shared FFN and expert projections execute in sequence. Routing
  // can overlap the mixer, but only touches its own logits, IDs and latent.
  // Once the mixer and shared FFN finish, these rows can hold the
  // gathered expert input, then the contract output, then the routed sum.
  // Place the gather's 64 guard rows beyond every writer, including delta.
  const uint64_t padded = DenseLinear::paddedRows(rows);
  const uint64_t packedBytes = padded * GDP_PACKED_WIDTH * 2;
  const uint64_t routeBytes = uint64_t{rows} * LATENT_ROUTES * LATENT_WIDTH * 2;
  constexpr uint64_t guard = 64 * LATENT_WIDTH * 2;
  static_assert(GDP_PACKED_WIDTH >= LATENT_ROUTES * LATENT_WIDTH);
  const auto packed = bytes(packedBytes + guard);
  delta.packed = backend.view(packed, 0, packedBytes);
  static_assert(GDP_PACKED_WIDTH >= 12288);
  expanded_ = backend.view(delta.packed, 0, uint64_t{DenseLinear::paddedRows(rows)} * 12288 * 2);
  latent_ = matrix(LATENT_WIDTH);
  logits_ = bytes(rows * LATENT_EXPERTS * 4);
  routes_ = bytes(rows * LATENT_ROUTES * 4);
  oneRowRoutes_ = bytes(LATENT_ROUTES * 4);
  foreseenInput_ = bytes(uint64_t{kForeseenRows} * WIDE_WIDTH * 2);
  foreseenLogits_ = bytes(uint64_t{kForeseenRows} * LATENT_EXPERTS * 4);
  foreseenRoutes_ = bytes(uint64_t{kForeseenRows} * LATENT_ROUTES * 4);
  foreseenScales_ = bytes(uint64_t{kForeseenRows} * LATENT_ROUTES * 4);
  grouped_ = bytes(uint64_t{rows} * LATENT_ROUTES * 4);
  tileDescs_ = bytes((2 + uint64_t{rows} * LATENT_ROUTES / 4 + LATENT_EXPERTS) * 16);
  groupedLatent_ = backend.view(packed, packedBytes - routeBytes, routeBytes + guard);
  expertOut_ = backend.view(packed, 0, routeBytes);
  routedOut_ = backend.view(packed, 0, padded * WIDE_WIDTH * 2);
  scales_ = bytes(rows * LATENT_ROUTES * 4);
  expertHidden_ = bytes((uint64_t{rows} * LATENT_ROUTES + 64) * LATENT_HIDDEN * 2);
  // Reuse the expert hidden rows for temporary delta buffers. Keep the
  // extra 64 zero rows beyond the end intact for the tiled projections.
  constexpr auto widths = DeltaProduct::widths;
  static_assert((widths[0] + widths[1] + widths[2] + GDP_OUTPUT) * 2 <= LATENT_ROUTES * LATENT_HIDDEN);
  uint64_t offset = 0;
  for (uint32_t i = 0; i < widths.size(); ++i) {
    delta.convolved[i] = backend.view(expertHidden_, offset, uint64_t{rows} * widths[i] * 4);
    offset += delta.convolved[i].sizeBytes();
  }
  delta.recurrent = backend.view(expertHidden_, offset, uint64_t{rows} * GDP_OUTPUT * 4);
  offset += delta.recurrent.sizeBytes();
  const uint64_t usable = uint64_t{rows} * LATENT_ROUTES * LATENT_HIDDEN * 2;
  // Small workspaces can have more padding than usable rows. Fall back
  // to a separate allocation if the view would overlap the guard rows.
  auto temporary = [&](uint64_t size) {
    if (size > usable - offset) return bytes(size);
    auto view = backend.view(expertHidden_, offset, size);
    offset += size;
    return view;
  };
  const uint64_t deltaOutputStart = offset;
  delta.output = temporary(padded * GDP_OUTPUT * 2);
  initializeConstants();
  // A mixer runs either delta or sparse attention. Each finishes before
  // expert expansion, including when a host step runs alongside the mixer.
  offset = 0;
  queries_ = temporary(padded * kQuery * 2);
  keys_ = temporary(padded * SPARSE_MQA_WIDTH * 2);
  values_ = temporary(padded * SPARSE_MQA_WIDTH * 2);
  indexQ_ = temporary(padded * kIndex * 2);
  indexK_ = temporary(padded * SPARSE_INDEX_WIDTH * 2);
  indexHeads_ = temporary(padded * SPARSE_INDEX_HEADS * 2);
  positions_ = temporary(uint64_t{rows} * SPARSE_KEYS * 4);
  const uint64_t scoreStart = (offset + 127u) & ~uint64_t{127u};
  scores_ = temporary(uint64_t{std::min(rows, kScoreRows)} * context * 4);
  // INT8 projections can reuse the score tile, which is dead between projections.
  const uint64_t projectionStart = int8Activations_ ? scoreStart : offset;
  if (projectionStart < deltaOutputStart)
    unpacked_ = backend.view(expertHidden_, projectionStart, deltaOutputStart - projectionStart);
  selectScratch_ = bytes(SparseSelect::scratchBytes(std::min(rows, kScoreRows), SPARSE_KEYS));
  const uint64_t mqaSlots = uint64_t{std::min<uint32_t>(rows, 16u)} * SPARSE_MQA_MAX_SPLITS;
  mqaPartials_ = bytes(mqaSlots * SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH * 4);
  mqaMeta_ = bytes(mqaSlots * SPARSE_QUERY_HEADS * 8);
  proxyXHalf_ = bytes(uint64_t{8} * WIDE_WIDTH * 2);
  proxyXBias_ = bytes(uint64_t{8} * TEXT_PROXY_BLOCKS * 4);
  proxyCandVal_ = bytes(uint64_t{8} * (TEXT_PROXY_MAX_ROWS / TEXT_PROXY_TILE_ROWS) * 4 * 4);
  proxyCandRow_ = bytes(uint64_t{8} * (TEXT_PROXY_MAX_ROWS / TEXT_PROXY_TILE_ROWS) * 4 * 4);
  proxyExact_ = bytes(uint64_t{8} * TEXT_PROXY_TOP_CANDS * 8);
}

void HybridText::initializeConstants() const noexcept {
  constexpr uint32_t page = SPLASH_TARGET_KV_BLOCK_TOKENS;
  const uint32_t count = (context_ + page - 1) / page;
  auto *pagePtr = static_cast<uint32_t *>(pages.contents());
  for (uint32_t i = 0; i < count; ++i) pagePtr[i] = i;
  for (uint32_t i = 0; i < LATENT_ROUTES; ++i) static_cast<uint32_t *>(oneRowRoutes_.contents())[i] = i;
  std::fill_n(static_cast<uint16_t *>(zeros_.contents()), GDP_PACKED_WIDTH, uint16_t{});
  std::fill_n(static_cast<uint16_t *>(groupedLatent_.contents()) + uint64_t{capacity_} * LATENT_ROUTES * LATENT_WIDTH,
              uint64_t{64} * LATENT_WIDTH, uint16_t{});
  std::fill_n(static_cast<uint16_t *>(expertHidden_.contents()) + uint64_t{capacity_} * LATENT_ROUTES * LATENT_HIDDEN,
              uint64_t{64} * LATENT_HIDDEN, uint16_t{});
}

void HybridText::project(CommandGraph &graph, const TextMatrix &m, const MetalBuffer &x, const MetalBuffer &out,
                         uint32_t rows, bool floatOutput, TextEpilogue epilogue) const {
  if (!rows || rows > capacity_ || !m.outputs || !m.inputs || m.inputs % 4 || m.inputs > 12288 || m.outputs > 262144)
    throw std::invalid_argument("invalid hybrid projection");
  if (epilogue != TextEpilogue::None && (floatOutput || rows > 8 || m.inputs % 8 != 0))
    throw std::invalid_argument("fused text epilogue requires bf16 rows <= 8");
  requireBytes(x, uint64_t{rows} * m.inputs * 2, "text input");
  const uint64_t valueBytes = floatOutput ? 4 : 2;
  if (m.tokenRows) {
    if (!floatOutput) throw std::invalid_argument("a kept head writes fp32 logits");
    requireBytes(m.tokenRows, uint64_t{m.vocabulary} * 4, "kept head token rows");
    requireBytes(m.kept, uint64_t{rows} * m.outputs * 4, "kept head logits");
    requireBytes(out, uint64_t{rows} * m.vocabulary * 4, "text output");
    TextMatrix head = m;
    head.tokenRows = {};
    project(graph, head, x, m.kept, rows, true);
    graph.add("text_spread_kept", {m.kept, m.tokenRows, out}, TextKeptParams{rows, m.vocabulary, m.outputs},
              {(m.vocabulary + 255u) / 256u, rows, 1}, {256, 1, 1});
    return;
  }
  if (!m.parts.empty()) {
    for (const TextMatrix &part : m.parts) {
      const uint64_t at = part.first * valueBytes;
      project(graph, part, x, backend_.view(out, at, out.sizeBytes() - at), rows, floatOutput, epilogue);
    }
    return;
  }
  requireBytes(out, (uint64_t{rows - 1} * (m.stride ? m.stride : m.outputs) + m.outputs) * valueBytes, "text output");
  if (m.trunkFormat) {
    if (m.inputs % 256 != 0) throw std::invalid_argument("GGUF text matrix requires whole blocks");
    requireBytes(m.values, m.trunkRowBytes() * m.outputs, "GGUF text rows");
    const std::string name = std::string("text_project_") + m.trunkFormat;
    const TextProjectionParams p{m.inputs, m.outputs, rows, m.stride};
    const uint64_t elements = uint64_t{m.inputs} * m.outputs;
    const bool tiled = !floatOutput && m.outputs % 64 == 0;
    if (rows <= 8) {
      const char *kind = floatOutput ? "_f32_r" : epilogue == TextEpilogue::Relu2 ? "_relu2_r"
                                              : epilogue == TextEpilogue::Add     ? "_add_r"
                                                                                  : "_r";
      graph.add(name + kind + std::to_string(rows), {x, m.values, out}, p, {(m.outputs + 7u) / 8u, 1, 1},
                {128, 1, 1});
    } else if (rows >= 2048 && tiled && !m.stride && backend_.capabilities().gpuClass() != GpuClass::Apple9 &&
               m.outputs % 128 == 0 && m.outputs <= zeros_.sizeBytes() / 2 && elements * 2 <= unpacked_.sizeBytes()) {
      graph.add(std::string("text_unpack_") + m.trunkFormat, {m.values, unpacked_}, {elements / 1024, 1, 1}, {256, 1, 1});
      graph.add("dense_linear_m64n128s4_striped", {x, unpacked_, zeros_, out},
                DenseLinearParams{rows, m.outputs, m.inputs, 0},
                {m.outputs / 128u * 16u, (rows + 1023u) / 1024u, 1}, {128, 1, 1});
    } else if (const uint32_t tile = rows >= 32 ? 64u : 16u;
               tiled && x.sizeBytes() >= uint64_t{(rows + tile - 1u) / tile * tile} * m.inputs * 2) {
      graph.add(name + (tile == 64u ? "_m64" : "_m16"), {x, m.values, out}, p,
                {m.outputs / 64u, (rows + tile - 1u) / tile, 1}, {128, 1, 1});
    } else {
      graph.add(name + (floatOutput ? "_f32" : "_bf16"), {x, m.values, out}, p,
                {(m.outputs + 7u) / 8u, (rows + 7u) / 8u, 1});
    }
    return;
  }
  if (m.isQ8()) {
    if (m.inputs % 32 != 0) throw std::invalid_argument("Q8 text matrix requires inputs % 32 == 0");
    requireBytes(m.values, uint64_t{m.inputs} * m.outputs, "Q8 text codes");
    requireBytes(m.scales, uint64_t{m.inputs / 32u} * m.outputs * 2, "Q8 text scales");
    if (int8Activations_ && rows >= 64 && !floatOutput && !m.fp16Scales && m.outputs % TEXT_INT8_TILE_N == 0 &&
        m.inputs % 256 == 0) {
      const uint32_t storageRows = (rows + TEXT_INT8_ROWS - 1u) / TEXT_INT8_ROWS * TEXT_INT8_ROWS;
      const uint64_t actCodesBytes = uint64_t{storageRows} * m.inputs;
      const uint64_t actScalesOff = (actCodesBytes + 127u) & ~uint64_t{127u};
      const uint64_t actScalesBytes = uint64_t{storageRows} * (m.inputs / 64u) * 4u;
      const uint64_t actTotalBytes = actScalesOff + actScalesBytes;
      const uint64_t xBytes = uint64_t{rows} * m.inputs * 2u;
      const uint64_t outBytes = uint64_t{rows} * m.outputs * 2u;
      if (actTotalBytes <= unpacked_.sizeBytes() && !unpacked_.overlaps(x, actTotalBytes, xBytes) &&
          !unpacked_.overlaps(out, actTotalBytes, outBytes)) {
        auto actCodes = backend_.view(unpacked_, 0, actCodesBytes);
        auto actScales = backend_.view(unpacked_, actScalesOff, actScalesBytes);
        graph.add("text_quantize_x_per64", {x, actCodes, actScales}, TextInt8QuantParams{rows, m.inputs, storageRows, 0u},
                  {m.inputs / 128u, storageRows / 8u, 1u}, {256u, 1u, 1u});
        const uint32_t colTiles = m.outputs / TEXT_INT8_TILE_N;
        const uint32_t rowTiles = (rows + TEXT_INT8_TILE_M - 1u) / TEXT_INT8_TILE_M;
        graph.add("text_project_q8_int8", {std::move(actCodes), std::move(actScales), m.values, m.scales, out},
                  TextInt8GemmParams{rows, m.outputs, m.inputs, 2u}, {colTiles * rowTiles, 1u, 1u}, {256u, 1u, 1u});
        return;
      }
    }
    if (rows >= 32 && m.outputs % 64 == 0 && m.inputs % 64 == 0 &&
        x.sizeBytes() >= uint64_t{(rows + 63u) / 64u * 64u} * m.inputs * 2) {
      // At 2048 rows the accelerator reuses each unpacked matrix across
      // 32 row tiles. Smaller batches keep their fused tile.
      const uint64_t elements = uint64_t{m.inputs} * m.outputs;
      if (rows >= 2048 && !floatOutput && !m.stride && backend_.capabilities().gpuClass() != GpuClass::Apple9 &&
          m.inputs % 128 == 0 && m.outputs % 128 == 0 && m.outputs <= zeros_.sizeBytes() / 2 &&
          elements * 2 <= unpacked_.sizeBytes()) {
        graph.add("text_unpack_q8", {m.values, m.scales, unpacked_}, {elements / 1024, 1, 1}, {256, 1, 1});
        graph.add("dense_linear_m64n128s4_striped", {x, unpacked_, zeros_, out},
                  DenseLinearParams{rows, m.outputs, m.inputs, 0},
                  {m.outputs / 128u * 16u, (rows + 1023u) / 1024u, 1}, {128, 1, 1});
        return;
      }
      graph.add(floatOutput ? "text_project_q8_f32_m64" : "text_project_q8_m64", {x, m.values, m.scales, out},
                TextProjectionParams{m.inputs, m.outputs, rows, m.stride}, {m.outputs / 64u, (rows + 63u) / 64u, 1}, {128, 1, 1});
    } else if (rows >= 9 && !floatOutput && m.outputs % 64 == 0 && m.inputs % 64 == 0 &&
               x.sizeBytes() >= uint64_t{(rows + 15u) / 16u * 16u} * m.inputs * 2) {
      graph.add("text_project_q8_m16", {x, m.values, m.scales, out}, TextProjectionParams{m.inputs, m.outputs, rows, m.stride},
                {m.outputs / 64u, (rows + 15u) / 16u, 1}, {128, 1, 1});
    } else if (rows <= 4) {
      static constexpr const char *kQ8Bf16[4] = {"text_project_q8_r1", "text_project_q8_r2", "text_project_q8_r3",
                                                 "text_project_q8_r4"};
      static constexpr const char *kQ8F32[4] = {"text_project_q8_f32_r1", "text_project_q8_f32_r2",
                                                "text_project_q8_f32_r3", "text_project_q8_f32_r4"};
      static constexpr const char *kQ8Relu2[4] = {"text_project_q8_relu2_r1", "text_project_q8_relu2_r2",
                                                  "text_project_q8_relu2_r3", "text_project_q8_relu2_r4"};
      static constexpr const char *kQ8Add[4] = {"text_project_q8_add_r1", "text_project_q8_add_r2",
                                                "text_project_q8_add_r3", "text_project_q8_add_r4"};
      const char *const *table =
          floatOutput ? kQ8F32
                      : (epilogue == TextEpilogue::Relu2 ? kQ8Relu2 : (epilogue == TextEpilogue::Add ? kQ8Add : kQ8Bf16));
      graph.add(table[rows - 1], {x, m.values, m.scales, out}, TextProjectionParams{m.inputs, m.outputs, rows, m.stride},
                {(m.outputs + 7u) / 8u, 1, 1}, {128, 1, 1});
    } else if (rows <= 8) {
      // Keep rows 5..8 (prompt lookup / DFlash2 verify) on the exact FP32
      // scalar Q8 path so greedy decode stays bit-identical to rows 1..4.
      static constexpr const char *kQ8Bf16[4] = {"text_project_q8_r5", "text_project_q8_r6", "text_project_q8_r7",
                                                 "text_project_q8_r8"};
      static constexpr const char *kQ8F32[4] = {"text_project_q8_f32_r5", "text_project_q8_f32_r6",
                                                "text_project_q8_f32_r7", "text_project_q8_f32_r8"};
      static constexpr const char *kQ8Relu2[4] = {"text_project_q8_relu2_r5", "text_project_q8_relu2_r6",
                                                  "text_project_q8_relu2_r7", "text_project_q8_relu2_r8"};
      static constexpr const char *kQ8Add[4] = {"text_project_q8_add_r5", "text_project_q8_add_r6",
                                                "text_project_q8_add_r7", "text_project_q8_add_r8"};
      const char *const *table =
          floatOutput ? kQ8F32
                      : (epilogue == TextEpilogue::Relu2 ? kQ8Relu2 : (epilogue == TextEpilogue::Add ? kQ8Add : kQ8Bf16));
      graph.add(table[rows - 5], {x, m.values, m.scales, out}, TextProjectionParams{m.inputs, m.outputs, rows, m.stride},
                {(m.outputs + 3u) / 4u, 1, 1}, {128, 1, 1});
    } else {
      graph.add(floatOutput ? "text_project_q8_f32" : "text_project_q8_bf16", {x, m.values, m.scales, out},
                TextProjectionParams{m.inputs, m.outputs, rows, m.stride}, {(m.outputs + 7u) / 8u, (rows + 7u) / 8u, 1});
    }
    return;
  }
  requireBytes(m.values, uint64_t{m.inputs} * m.outputs * 2, "text matrix");
  if (rows >= 32 && !floatOutput && m.outputs % DenseLinear::kOutputMultiple == 0 &&
      m.inputs % DenseLinear::kInputMultiple == 0) {
    DenseWeights w{m.values, zeros_};
    DenseLinear::requireWeights(w, m.outputs, m.inputs, "text projection");
    linear_.add(graph, w, m.outputs, m.inputs, x, out, rows);
  } else if (rows <= 4 && m.inputs % 8 == 0) {
    static constexpr const char *kDualBf16[4] = {"text_project_bf16_r1", "text_project_bf16_r2",
                                                 "text_project_bf16_r3", "text_project_bf16_r4"};
    static constexpr const char *kDualRelu2[4] = {"text_project_bf16_relu2_r1", "text_project_bf16_relu2_r2",
                                                  "text_project_bf16_relu2_r3", "text_project_bf16_relu2_r4"};
    static constexpr const char *kDualAdd[4] = {"text_project_bf16_add_r1", "text_project_bf16_add_r2",
                                                "text_project_bf16_add_r3", "text_project_bf16_add_r4"};
    static constexpr const char *kDualF32[4] = {"text_project_f32_r1", "text_project_f32_r2",
                                                "text_project_f32_r3", "text_project_f32_r4"};
    const char *const *table = floatOutput
                                   ? kDualF32
                                   : (epilogue == TextEpilogue::Relu2 ? kDualRelu2
                                                                      : (epilogue == TextEpilogue::Add ? kDualAdd : kDualBf16));
    graph.add(table[rows - 1], {x, m.values, out}, TextProjectionParams{m.inputs, m.outputs, rows, m.stride},
              {(m.outputs + 7) / 8, 1, 1}, {128, 1, 1});
  } else if (rows <= 8 && m.inputs % 8 == 0) {
    // Keep rows 5..8 on the exact scalar BF16 path so 8-row verify stays
    // bit-identical to single-row and 4-row decode.
    static constexpr const char *kSingleBf16[4] = {"text_project_bf16_r5", "text_project_bf16_r6",
                                                   "text_project_bf16_r7", "text_project_bf16_r8"};
    static constexpr const char *kSingleRelu2[4] = {"text_project_bf16_relu2_r5", "text_project_bf16_relu2_r6",
                                                    "text_project_bf16_relu2_r7", "text_project_bf16_relu2_r8"};
    static constexpr const char *kSingleAdd[4] = {"text_project_bf16_add_r5", "text_project_bf16_add_r6",
                                                  "text_project_bf16_add_r7", "text_project_bf16_add_r8"};
    static constexpr const char *kSingleF32[4] = {"text_project_f32_r5", "text_project_f32_r6",
                                                  "text_project_f32_r7", "text_project_f32_r8"};
    const char *const *table =
        floatOutput ? kSingleF32
                    : (epilogue == TextEpilogue::Relu2 ? kSingleRelu2
                                                       : (epilogue == TextEpilogue::Add ? kSingleAdd : kSingleBf16));
    graph.add(table[rows - 5], {x, m.values, out}, TextProjectionParams{m.inputs, m.outputs, rows, m.stride},
              {(m.outputs + 3) / 4, 1, 1}, {128, 1, 1});
  } else if (rows >= GGUF_FRAGMENT_ROWS && m.inputs % GGUF_FLOAT_NA_STEP == 0 &&
             KernelCalibration::of(backend_.capabilities()).matmulLanes == MatmulLanes::Quads) {
    const GgufFloatParams p{rows, m.inputs, {m.outputs, 0}, {m.outputs, 0}, {0, 0}, 0};
    graph.add(floatOutput ? "gguf_float_na_bf16_f32" : "gguf_float_na_bf16_bf16",
              {x, m.values, out, m.values, out}, p,
              {(m.outputs + GGUF_FLOAT_NA_COLUMNS - 1u) / GGUF_FLOAT_NA_COLUMNS,
               (rows + GGUF_FLOAT_NA_ROWS - 1u) / GGUF_FLOAT_NA_ROWS, 1},
              {GGUF_FLOAT_NA_BF16_THREADS, 1, 1});
  } else if (!floatOutput && rows >= 9 && m.outputs % 64 == 0 && m.inputs % 128 == 0 &&
             x.sizeBytes() >= uint64_t{(rows + 7) / 8 * 8} * m.inputs * 2) {
    graph.add("text_project_bf16_mpp8", {x, m.values, out}, TextProjectionParams{m.inputs, m.outputs, rows, m.stride},
              {m.outputs / 64, (rows + 7) / 8, 1}, {256, 1, 1});
  } else if (rows >= GGUF_FRAGMENT_ROWS && m.outputs % GGUF_FLOAT_COLUMNS == 0 && m.inputs % 8 == 0) {
    const GgufFloatParams p{rows, m.inputs, {m.outputs, 0}, {m.outputs, 0}, {0, 0}, 0};
    graph.add(floatOutput ? "gguf_float_bf16_f32" : "gguf_float_bf16_bf16",
              {x, m.values, out, m.values, out}, p,
              {m.outputs / GGUF_FLOAT_COLUMNS, (rows + GGUF_FLOAT_ROWS - 1u) / GGUF_FLOAT_ROWS, 1},
              {GGUF_FLOAT_THREADS, 1, 1});
  } else {
    graph.add(floatOutput ? "text_project_f32" : "text_project_bf16", {x, m.values, out},
              TextProjectionParams{m.inputs, m.outputs, rows, m.stride}, {(m.outputs + 7) / 8, (rows + 7) / 8, 1});
  }
}

void HybridText::projectSplitF32Bf16(CommandGraph &graph, const TextMatrix &m, const MetalBuffer &x,
                                     const MetalBuffer &outF32, const MetalBuffer &outBf16, uint32_t out0,
                                     uint32_t out1, uint32_t rows) const {
  if (!rows || rows > 8 || m.inputs % 8 != 0 || m.outputs != out0 + out1)
    throw std::invalid_argument("invalid split f32/bf16 projection");
  requireBytes(m.values, uint64_t{m.inputs} * m.outputs * 2, "text split matrix");
  requireBytes(x, uint64_t{rows} * m.inputs * 2, "text input");
  requireBytes(outF32, uint64_t{rows} * out0 * 4, "text f32 output");
  requireBytes(outBf16, uint64_t{rows} * out1 * 2, "text bf16 output");
  static constexpr const char *kNames[8] = {
      "text_project_bf16_split_f32_bf16_r1", "text_project_bf16_split_f32_bf16_r2",
      "text_project_bf16_split_f32_bf16_r3", "text_project_bf16_split_f32_bf16_r4",
      "text_project_bf16_split_f32_bf16_r5", "text_project_bf16_split_f32_bf16_r6",
      "text_project_bf16_split_f32_bf16_r7", "text_project_bf16_split_f32_bf16_r8"};
  const uint32_t gridX = rows <= 4 ? (m.outputs + 7u) / 8u : (m.outputs + 3u) / 4u;
  graph.add(kNames[rows - 1], {x, m.values, outF32, outBf16}, TextSplit2Params{m.inputs, out0, out1, rows},
            {gridX, 1, 1}, {128, 1, 1});
}

void HybridText::projectSplit2(CommandGraph &graph, const TextMatrix &m, const MetalBuffer &x,
                               const MetalBuffer &out0Buf, const MetalBuffer &out1Buf, uint32_t out0, uint32_t out1,
                               uint32_t rows) const {
  if (!rows || rows > 8 || m.inputs % 8 != 0 || m.outputs != out0 + out1)
    throw std::invalid_argument("invalid split2 projection");
  requireBytes(m.values, uint64_t{m.inputs} * m.outputs * 2, "text split2 matrix");
  requireBytes(x, uint64_t{rows} * m.inputs * 2, "text input");
  requireBytes(out0Buf, uint64_t{rows} * out0 * 2, "text split2 output 0");
  requireBytes(out1Buf, uint64_t{rows} * out1 * 2, "text split2 output 1");
  static constexpr const char *kNames[8] = {"text_project_bf16_split2_r1", "text_project_bf16_split2_r2",
                                            "text_project_bf16_split2_r3", "text_project_bf16_split2_r4",
                                            "text_project_bf16_split2_r5", "text_project_bf16_split2_r6",
                                            "text_project_bf16_split2_r7", "text_project_bf16_split2_r8"};
  const uint32_t gridX = rows <= 4 ? (m.outputs + 7u) / 8u : (m.outputs + 3u) / 4u;
  graph.add(kNames[rows - 1], {x, m.values, out0Buf, out1Buf}, TextSplit2Params{m.inputs, out0, out1, rows},
            {gridX, 1, 1}, {128, 1, 1});
}

void HybridText::projectSplit3(CommandGraph &graph, const TextMatrix &m, const MetalBuffer &x,
                               const MetalBuffer &out0Buf, const MetalBuffer &out1Buf, const MetalBuffer &out2Buf,
                               uint32_t out0, uint32_t out1, uint32_t out2, uint32_t rows) const {
  if (!rows || rows > 8 || m.inputs % 8 != 0 || m.outputs != out0 + out1 + out2)
    throw std::invalid_argument("invalid split3 projection");
  requireBytes(x, uint64_t{rows} * m.inputs * 2, "text input");
  requireBytes(out0Buf, uint64_t{rows} * out0 * 2, "text split3 output 0");
  requireBytes(out1Buf, uint64_t{rows} * out1 * 2, "text split3 output 1");
  requireBytes(out2Buf, uint64_t{rows} * out2 * 2, "text split3 output 2");
  const uint32_t gridX = rows <= 4 ? (m.outputs + 7u) / 8u : (m.outputs + 3u) / 4u;
  if (m.isQ8()) {
    if (m.inputs % 32 != 0) throw std::invalid_argument("Q8 split3 matrix requires inputs % 32 == 0");
    requireBytes(m.values, uint64_t{m.inputs} * m.outputs, "Q8 split3 codes");
    requireBytes(m.scales, uint64_t{m.inputs / 32u} * m.outputs * 2, "Q8 split3 scales");
    static constexpr const char *kQ8Names[8] = {"text_project_q8_split3_r1", "text_project_q8_split3_r2",
                                                "text_project_q8_split3_r3", "text_project_q8_split3_r4",
                                                "text_project_q8_split3_r5", "text_project_q8_split3_r6",
                                                "text_project_q8_split3_r7", "text_project_q8_split3_r8"};
    graph.add(kQ8Names[rows - 1], {x, m.values, m.scales, out0Buf, out1Buf, out2Buf},
              TextSplit3Params{m.inputs, out0, out1, out2, rows}, {gridX, 1, 1}, {128, 1, 1});
    return;
  }
  requireBytes(m.values, uint64_t{m.inputs} * m.outputs * 2, "text split3 matrix");
  static constexpr const char *kNames[8] = {"text_project_bf16_split3_r1", "text_project_bf16_split3_r2",
                                            "text_project_bf16_split3_r3", "text_project_bf16_split3_r4",
                                            "text_project_bf16_split3_r5", "text_project_bf16_split3_r6",
                                            "text_project_bf16_split3_r7", "text_project_bf16_split3_r8"};
  graph.add(kNames[rows - 1], {x, m.values, out0Buf, out1Buf, out2Buf},
            TextSplit3Params{m.inputs, out0, out1, out2, rows}, {gridX, 1, 1}, {128, 1, 1});
}

void HybridText::embed(CommandGraph &graph, const MetalBuffer &tokens, const MetalBuffer &table, uint32_t rows) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid embedding rows");
  requireBytes(tokens, uint64_t{rows} * 4, "token IDs");
  requireBytes(table, uint64_t{262144} * WIDE_WIDTH * 2, "token table");
  graph.add("wide_embed", {tokens, table, streams}, {WIDE_WIDTH / 256, rows, 1});
}

void HybridText::embed(CommandGraph &graph, const MetalBuffer &tokens, const TextMatrix &table, uint32_t rows) const {
  if (!table.isQ8() && !table.isRows()) {
    embed(graph, tokens, table.values, rows);
    return;
  }
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid embedding rows");
  requireBytes(tokens, uint64_t{rows} * 4, "token IDs");
  if (table.isRows()) {
    requireBytes(table.values, uint64_t{262144} * table.trunkRowBytes(), "token table rows");
    graph.add(std::string("wide_embed_") + table.trunkFormat, {tokens, table.values, streams},
              {WIDE_WIDTH / 256, rows, 1});
    return;
  }
  requireBytes(table.values, uint64_t{262144} * WIDE_WIDTH, "Q8 token table codes");
  requireBytes(table.scales, uint64_t{262144} * (WIDE_WIDTH / 32u) * 2, "Q8 token table scales");
  graph.add(table.fp16Scales ? "wide_embed_q8_f16" : "wide_embed_q8", {tokens, table.values, table.scales, streams},
            {WIDE_WIDTH / 256, rows, 1});
}

void HybridText::embedRows(CommandGraph &graph, const MetalBuffer &tokens, const TextMatrix &table,
                           const MetalBuffer &out, uint32_t rows) const {
  if (!rows) throw std::invalid_argument("invalid embedding rows");
  if (!table.isQ8() && !table.isRows()) throw std::invalid_argument("expected a quantized embedding table");
  requireBytes(tokens, uint64_t{rows} * 4, "token IDs");
  if (table.isRows()) {
    requireBytes(table.values, uint64_t{262144} * table.trunkRowBytes(), "token table rows");
    requireBytes(out, uint64_t{rows} * WIDE_WIDTH * 2, "BF16 embedding rows");
    graph.add(std::string("embed_rows_") + table.trunkFormat, {tokens, table.values, out},
              {WIDE_WIDTH / 256, rows, 1});
    return;
  }
  requireBytes(table.values, uint64_t{262144} * WIDE_WIDTH, "Q8 token table codes");
  requireBytes(table.scales, uint64_t{262144} * (WIDE_WIDTH / 32u) * 2, "Q8 token table scales");
  requireBytes(out, uint64_t{rows} * WIDE_WIDTH * 2, "BF16 embedding rows");
  graph.add(table.fp16Scales ? "embed_rows_q8_f16" : "embed_rows_q8", {tokens, table.values, table.scales, out},
            {WIDE_WIDTH / 256, rows, 1});
}

void HybridText::read(CommandGraph &graph, const WideReader &r, const MetalBuffer &out, uint32_t rows) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid reader rows");
  requireBytes(r.read, 6, "read logits");
  requireBytes(r.norm, WIDE_WIDTH * 2, "read norm");
  requireBytes(out, uint64_t{rows} * WIDE_WIDTH * 2, "read output");
  graph.add("wide_read_norm", {streams, r.read, r.norm, out}, {rows, 1, 1});
}

void HybridText::readPair(CommandGraph &graph, const WideReader &ra, const MetalBuffer &outA, const WideReader &rb,
                          const MetalBuffer &outB, uint32_t rows) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid reader rows");
  requireBytes(ra.read, 6, "read logits");
  requireBytes(ra.norm, WIDE_WIDTH * 2, "read norm");
  requireBytes(outA, uint64_t{rows} * WIDE_WIDTH * 2, "read output");
  requireBytes(rb.read, 6, "read logits");
  requireBytes(rb.norm, WIDE_WIDTH * 2, "read norm");
  requireBytes(outB, uint64_t{rows} * WIDE_WIDTH * 2, "read output");
  graph.add("wide_read_norm_pair", {streams, ra.read, ra.norm, outA, rb.read, rb.norm, outB}, {rows, 1, 1});
}

void HybridText::write(CommandGraph &graph, const WideWriter &w, uint32_t rows) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid writer rows");
  requireBytes(w.write, 6, "write logits");
  requireBytes(w.retention, 6, "retention logits");
  graph.add("wide_write", {streams, update, w.write, w.retention}, {WIDE_WIDTH / 1024, rows, 1});
}

void HybridText::writeRead(CommandGraph &graph, const WideWriter &w, const WideReader &r, const MetalBuffer &out,
                           uint32_t rows) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid wide rows");
  requireBytes(w.write, 6, "write logits");
  requireBytes(w.retention, 6, "retention logits");
  requireBytes(r.read, 6, "read logits");
  requireBytes(r.norm, WIDE_WIDTH * 2, "read norm");
  requireBytes(out, uint64_t{rows} * WIDE_WIDTH * 2, "read output");
  graph.add("wide_write_read_norm", {streams, update, w.write, w.retention, r.read, r.norm, out}, {rows, 1, 1});
}

void HybridText::writeReadPair(CommandGraph &graph, const WideWriter &w, const WideReader &ra, const MetalBuffer &outA,
                               const WideReader &rb, const MetalBuffer &outB, uint32_t rows) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid wide rows");
  requireBytes(w.write, 6, "write logits");
  requireBytes(w.retention, 6, "retention logits");
  requireBytes(ra.read, 6, "read logits");
  requireBytes(ra.norm, WIDE_WIDTH * 2, "read norm");
  requireBytes(outA, uint64_t{rows} * WIDE_WIDTH * 2, "read output");
  requireBytes(rb.read, 6, "read logits");
  requireBytes(rb.norm, WIDE_WIDTH * 2, "read norm");
  requireBytes(outB, uint64_t{rows} * WIDE_WIDTH * 2, "read output");
  graph.add("wide_write_read_norm_pair",
            {streams, update, w.write, w.retention, ra.read, ra.norm, outA, rb.read, rb.norm, outB}, {rows, 1, 1});
}

void HybridText::dense(CommandGraph &graph, const TextMatrix &up, const TextMatrix &down, uint32_t rows) const {
  if (up.outputs % 256 || up.outputs > 12288 || down.inputs != up.outputs)
    throw std::invalid_argument("invalid squared ReLU projection");
  if (rows <= 8 && up.inputs % 8 == 0) {
    project(graph, up, input, expanded_, rows, false, TextEpilogue::Relu2);
  } else {
    project(graph, up, input, expanded_, rows);
    graph.add("clamped_squared_relu", {expanded_}, {uint64_t{rows} * up.outputs / 256, 1, 1});
  }
  project(graph, down, expanded_, update, rows);
}

void HybridText::routedPrepare(CommandGraph &graph, const LatentWeights &w, uint32_t rows, bool isPrefill) const {
  requireBytes(w.norm, LATENT_WIDTH * 2, "expert norm");
  requireBytes(w.bias, LATENT_EXPERTS * 4, "router bias");
  if (w.gateDown.values && rows <= 8 && w.gateDown.inputs % 8 == 0) {
    projectSplitF32Bf16(graph, w.gateDown, shortcut, logits_, latent_, w.gate.outputs, w.down.outputs, rows);
  } else {
    project(graph, w.gate, shortcut, logits_, rows, true);
    project(graph, w.down, shortcut, latent_, rows);
  }
  struct GroupParams {
    uint32_t count;
    uint32_t maxRows;
    uint32_t expandGridX;
    uint32_t contractGridX;
  };
  // Columns of the expansion a threadgroup takes: twice as many in a grid
  // format, whose lanes hold four columns.
  const uint32_t expandColumns = w.stream && !w.stream->expertSlots(w.streamLayer).expand.suffix.empty() ? 32u : 16u;
  if (rows >= 2 && rows <= 16) {
    graph.add("latent_routes_group", {logits_, w.bias, routes_, scales_, grouped_, tileDescs_},
              GroupParams{rows, 4u, LATENT_HIDDEN / expandColumns, LATENT_WIDTH / 16u}, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
    overRoutes(graph);
    return;
  }
  graph.add("latent_routes", {logits_, w.bias, routes_, scales_}, {rows, 1, 1}, {32, 1, 1});
  overRoutes(graph);
  const uint32_t count = rows * served_;
  if (rows >= 128) {
    const auto *int8 = prefillInt8(w, rows, isPrefill);
    const GroupParams params{count, 64u, LATENT_HIDDEN / (int8 ? LATENT_INT8_TILE : LATENT_EXPAND_TILE),
                             LATENT_WIDTH / LATENT_CONTRACT_TILE};
    if (int8 && int8->corrections) {
      // Retain each expert's grouped row range in the dead router logits.
      graph.add("latent_group_ranges", {routes_, grouped_, tileDescs_, logits_}, params, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
    } else {
      graph.add("latent_group", {routes_, grouped_, tileDescs_}, params, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
    }
  } else if (rows >= 2) {
    graph.add("latent_group", {routes_, grouped_, tileDescs_},
              GroupParams{count, 4u, LATENT_HIDDEN / expandColumns, LATENT_WIDTH / 16u}, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
  }
}

void HybridText::foresee(CommandGraph &graph, const WideReader &reader, const LatentWeights &next,
                         uint32_t rows) const {
  if (!rows || rows > kForeseenRows) throw std::invalid_argument("invalid foreseen rows");
  read(graph, reader, foreseenInput_, rows);
  project(graph, next.gate, foreseenInput_, foreseenLogits_, rows, true);
  graph.add("latent_routes", {foreseenLogits_, next.bias, foreseenRoutes_, foreseenScales_}, {rows, 1, 1}, {32, 1, 1});
  overRoutes(graph);
}

void HybridText::routedExecute(CommandGraph &graph, const LatentWeights &w, uint32_t rows, bool isPrefill,
                               bool combine) const {
  const uint32_t count = rows * served_;
  const auto *int8 = prefillInt8(w, rows, isPrefill);
  // Only gather once the mixer and shared FFN have released packed scratch.
  if (rows >= 128 && !int8) {
    graph.add("latent_gather_x", {latent_, grouped_, groupedLatent_}, {count, 1, 1}, {128, 1, 1});
    overRoutes(graph);
  }
  if (w.stream) {
    const auto slots = w.stream->slotTable(w.streamLayer);
    const auto chunks = w.stream->liveChunks();
    const auto &formats = w.stream->expertSlots(w.streamLayer);
    if (rows >= 128) {
      const uint32_t tiles = count / 64 + LATENT_EXPERTS;
      graph.add("latent_expand_batch_streamed" + formats.expand.suffix,
                {groupedLatent_, slots, grouped_, tileDescs_, expertHidden_}, formats.expand.at,
                {LATENT_HIDDEN / LATENT_EXPAND_TILE, tiles, 1}, metal::IndirectGrid{tileDescs_, 0},
                {LATENT_EXPAND_TILE, 1, 1});
      graph.addresses(chunks);
      graph.add("latent_contract_batch_streamed" + formats.contract.suffix,
                {expertHidden_, slots, grouped_, tileDescs_, expertOut_}, formats.contract.at,
                {LATENT_WIDTH / LATENT_CONTRACT_TILE, tiles, 1}, metal::IndirectGrid{tileDescs_, 16},
                {LATENT_CONTRACT_TILE, 1, 1});
      graph.addresses(chunks);
    } else if (rows >= 2) {
      graph.add("latent_expand_dedup_streamed" + formats.expand.suffix,
                {latent_, slots, grouped_, tileDescs_, expertHidden_}, formats.expand.at,
                {LATENT_HIDDEN / 16, count, 1}, metal::IndirectGrid{tileDescs_, 0}, {256, 1, 1});
      overRoutes(graph);
      graph.addresses(chunks);
      graph.add("latent_contract_dedup_streamed" + formats.contract.suffix,
                {expertHidden_, slots, grouped_, tileDescs_, expertOut_}, formats.contract.at,
                {LATENT_WIDTH / 16, count, 1}, metal::IndirectGrid{tileDescs_, 16}, {256, 1, 1});
      overRoutes(graph);
      graph.addresses(chunks);
    } else {
      graph.add("latent_expand_streamed" + formats.expand.suffix, {latent_, slots, routes_, expertHidden_},
                formats.expand.at, {LATENT_HIDDEN / (formats.expand.suffix.empty() ? 16u : 32u), count, 1});
      overRoutes(graph);
      graph.addresses(chunks);
      graph.add("latent_contract_streamed" + formats.contract.suffix, {expertHidden_, slots, routes_, expertOut_},
                formats.contract.at, {LATENT_WIDTH / 16, count, 1});
      overRoutes(graph);
      graph.addresses(chunks);
    }
  } else {
    constexpr uint64_t elements = uint64_t{LATENT_EXPERTS} * LATENT_HIDDEN * LATENT_WIDTH;
    for (const auto *m : {&w.expand, &w.contract}) {
      requireBytes(m->codes, elements / 2, "expert weights");
      requireBytes(m->scales, elements / 32, "expert scales");
    }
    if (rows >= 128) {
      const uint32_t tiles = count / 64 + LATENT_EXPERTS;
      if (int8) {
        // Grouping consumed the route IDs. Reuse them for activation scales
        // (one per token for W1, then one per grouped route for W2).
        const auto &xs = routes_;
        static_assert(GDP_PACKED_WIDTH * 2 >= LATENT_WIDTH * (1 + LATENT_ROUTES * 2));
        graph.add("latent_quantize_x", {latent_, delta.packed, xs}, {rows, 1, 1}, {32, 1, 1});
        graph.add("latent_gather_int8", {delta.packed, grouped_, groupedLatent_}, {count, 1, 1}, {LATENT_WIDTH / 8, 1, 1});
        graph.add("latent_expand_int8",
                  {groupedLatent_, w.expand.codes, w.expand.scales, grouped_, tileDescs_, expertHidden_, int8->expandBase, xs},
                  kExpertPairs, {LATENT_HIDDEN / LATENT_INT8_TILE, tiles, 1}, metal::IndirectGrid{tileDescs_, 0},
                  {LATENT_INT8_TILE, 1, 1});
        // Keep the FP32 scatter intact until every sparse residual is added.
        static_assert(GDP_PACKED_WIDTH * 2 >= LATENT_WIDTH * LATENT_ROUTES * 4);
        static_assert(LATENT_INT8_TILE == LATENT_CONTRACT_TILE);
        graph.add("latent_quantize_hidden", {expertHidden_, xs}, {count, 1, 1}, {32, 1, 1});
        graph.add("latent_contract_int8",
                  {expertHidden_, w.contract.codes, w.contract.scales, grouped_, tileDescs_, delta.packed,
                   int8->contractBase, xs},
                  kExpertPairs, {LATENT_WIDTH / LATENT_INT8_TILE, tiles, 1}, metal::IndirectGrid{tileDescs_, 16},
                  {LATENT_INT8_TILE, 1, 1});
        if (int8->corrections)
          graph.add("latent_correct_int8",
                    {expertHidden_, w.contract.codes, w.contract.scales, grouped_, logits_, delta.packed,
                     int8->corrections, int8->blocks, xs},
                    kExpertPairs, {int8->corrections.sizeBytes() / sizeof(LatentInt8Correction), 1, 1}, {32, 1, 1});
      } else {
        graph.add("latent_expand_batch",
                  {groupedLatent_, w.expand.codes, w.expand.scales, grouped_, tileDescs_, expertHidden_},
                  {LATENT_HIDDEN / LATENT_EXPAND_TILE, tiles, 1}, metal::IndirectGrid{tileDescs_, 0},
                  {LATENT_EXPAND_TILE, 1, 1});
        graph.add("latent_contract_batch",
                  {expertHidden_, w.contract.codes, w.contract.scales, grouped_, tileDescs_, expertOut_},
                  {LATENT_WIDTH / LATENT_CONTRACT_TILE, tiles, 1}, metal::IndirectGrid{tileDescs_, 16},
                  {LATENT_CONTRACT_TILE, 1, 1});
      }
    } else if (rows >= 2) {
      graph.add("latent_expand_dedup",
                {latent_, w.expand.codes, w.expand.scales, grouped_, tileDescs_, expertHidden_},
                {LATENT_HIDDEN / 16, count, 1}, metal::IndirectGrid{tileDescs_, 0});
      overRoutes(graph);
      graph.add("latent_contract_dedup",
                {expertHidden_, w.contract.codes, w.contract.scales, grouped_, tileDescs_, expertOut_},
                {LATENT_WIDTH / 16, count, 1}, metal::IndirectGrid{tileDescs_, 16});
      overRoutes(graph);
    } else {
      graph.add("latent_expand", {latent_, w.expand.codes, w.expand.scales, routes_, expertHidden_},
                {LATENT_HIDDEN / 16, count, 1});
      overRoutes(graph);
      graph.add("latent_contract", {expertHidden_, w.contract.codes, w.contract.scales, routes_, expertOut_},
                {LATENT_WIDTH / 16, count, 1});
      overRoutes(graph);
    }
  }
  if (combine) routedCombine(graph, w, rows, int8 != nullptr);
}

void HybridText::routedCombine(CommandGraph &graph, const LatentWeights &w, uint32_t rows, bool int8) const {
  graph.add(int8 ? "latent_combine_f32" : "latent_combine",
            {int8 ? delta.packed : expertOut_, scales_, w.norm, latent_}, {rows, 1, 1});
  overRoutes(graph);
  if (rows <= 8 && w.up.inputs % 8 == 0) {
    project(graph, w.up, latent_, update, rows, false, TextEpilogue::Add);
  } else {
    project(graph, w.up, latent_, routedOut_, rows);
    graph.add("shared_routed_sum", {update, routedOut_}, {rows * WIDE_WIDTH / 256, 1, 1});
  }
}

bool HybridText::routedSplit(CommandGraph &graph, const LatentWeights &w, uint32_t rows, const MetalBuffer &nextRoutes,
                             const std::function<void()> &mixer) const {
  if (!w.stream || !rows || rows > kForeseenRows) return false;
  const auto chunks = w.stream->liveChunks();
  const auto &formats = w.stream->expertSlots(w.streamLayer);
  const uint32_t count = rows * served_;
  const uint32_t expandColumns = formats.expand.suffix.empty() ? 16u : 32u;
  // Both passes hand the expansion's outputs over as halves, which only the
  // grid formats' kernels write and read.
  static const bool allowed = !std::getenv("NANO_NO_HALF");
  const bool halves = allowed && !formats.expand.suffix.empty() && !formats.contract.suffix.empty();
  auto experts = [&](const MetalBuffer &table, const MetalBuffer &late) {
    const metal::DispatchSize expand{LATENT_HIDDEN / expandColumns, count, 1}, contract{LATENT_WIDTH / 16, count, 1};
    auto add = [&](const char *way, const LatentMatrixSlot &m, const MetalBuffer &x, const MetalBuffer &y,
                   const metal::DispatchSize &size, uint64_t at) {
      const bool whole = rows == 1 && !late;
      const std::string name =
          std::string("latent_") + way + (halves ? "_half" : "") + (whole ? "_streamed" : "_dedup_streamed") + m.suffix;
      const MetalBuffer &tiles = late ? late : tileDescs_;
      if (whole) graph.add(name, {x, table, routes_, y}, m.at, size);
      else graph.add(name, {x, table, rows == 1 ? oneRowRoutes_ : grouped_, tiles, y}, m.at, size, metal::IndirectGrid{tiles, at}, {256, 1, 1});
      overRoutes(graph);
      graph.addresses(chunks);
    };
    add("expand", formats.expand, latent_, expertHidden_, expand, 0);
    add("contract", formats.contract, expertHidden_, expertOut_, contract, 16);
  };
  if (!w.stream->addSplitLoad(graph, w.streamLayer, rows, routes_, tileDescs_, nextRoutes, mixer,
                              [&] { experts(w.stream->presentTable(w.streamLayer), {}); }))
    return false;
  experts(w.stream->lateTable(w.streamLayer), w.stream->lateTiles(w.streamLayer));
  routedCombine(graph, w, rows);
  return true;
}

void HybridText::routed(CommandGraph &graph, const LatentWeights &w, uint32_t rows, bool isPrefill) const {
  routedPrepare(graph, w, rows, isPrefill);
  if (w.stream) w.stream->addLoad(graph, w.streamLayer, rows, isPrefill, routes_, tileDescs_);
  routedExecute(graph, w, rows, isPrefill);
}

void HybridText::attention(CommandGraph &graph, const SparseWeights &w, const SparseHistory &cache,
                           uint32_t offset, uint32_t rows, SparsePass pass) const {
  const AttentionLane single{0u, rows, offset, pages};
  attention(graph, w, cache, {&single, 1}, pass);
}

void HybridText::attention(CommandGraph &graph, const SparseWeights &w, const SparseHistory &cache,
                           std::span<const AttentionLane> lanes, SparsePass pass) const {
  if (lanes.empty()) throw std::invalid_argument("empty sparse attention batch");
  uint32_t totalRows = 0;
  bool anySparse = false;
  for (const auto &lane : lanes) {
    if (!lane.rows || lane.rowOffset != totalRows || uint64_t{lane.position} + lane.rows > context_ || !lane.pages)
      throw std::invalid_argument("invalid sparse attention range");
    totalRows += lane.rows;
    if (lane.position + lane.rows > SPARSE_KEYS) anySparse = true;
  }
  if (!totalRows || totalRows > capacity_) throw std::invalid_argument("invalid sparse attention range");
  const SparseKvFormat &kv = sparseKvFormat(cache.kv);
  const bool scaledKv = kv.scaleBytes;
  const std::string kvName(kv.name);
  const bool int8Index = int8Activations_;
  // Predictor KV at logical position k = i - 1 depends on token i, so storing
  // it at physical slot k + 1 = i keeps every token's target and predictor KV
  // on the same KvCache page and prevents continuations from mutating shared
  // prefix pages.
  const uint32_t slotBias = (pass == SparsePass::Target) ? 0u : 1u;
  auto rowView = [&](const MetalBuffer &b, uint32_t rowOff, uint32_t count, uint32_t rowBytes) {
    return backend_.view(b, uint64_t{rowOff} * rowBytes, uint64_t{count} * rowBytes);
  };
  auto norm = [&](MetalBuffer x, MetalBuffer weight, MetalBuffer bias, MetalBuffer out, uint32_t width) {
    requireBytes(weight, width * 2, "indexer weight");
    requireBytes(bias, width * 2, "indexer bias");
    graph.add("sparse_layer_norm", {std::move(x), std::move(weight), std::move(bias), std::move(out)}, width,
              {totalRows, 1, 1}, {128, 1, 1});
  };
  const bool packedKvIk = w.kvIndexK.values && totalRows <= 8 && w.kvIndexK.inputs % 8 == 0;
  if (packedKvIk) {
    projectSplit3(graph, w.kvIndexK, input, keys_, values_, indexK_, w.k.outputs, w.v.outputs, w.indexK.outputs,
                  totalRows);
  } else {
    project(graph, w.k, input, keys_, totalRows);
    project(graph, w.v, input, values_, totalRows);
  }
  const bool batchedLanes = lanes.size() > 1 && totalRows <= SPARSE_MAX_BATCH_ROWS;
  std::shared_ptr<std::vector<MetalBuffer>> pageTables;
  SparseBatchRows batchMeta{totalRows, 0u, 1u, slotBias, {}};
  uint32_t batchMaxKeys = 0;
  if (batchedLanes) {
    pageTables = std::make_shared<std::vector<MetalBuffer>>();
    pageTables->reserve(lanes.size());
    for (uint32_t l = 0; l < lanes.size(); ++l) {
      pageTables->push_back(lanes[l].pages);
      for (uint32_t r = 0; r < lanes[l].rows; ++r) {
        const uint32_t rowIdx = lanes[l].rowOffset + r;
        const uint32_t pos = lanes[l].position + r;
        batchMeta.row[rowIdx] = {pos, l, rowIdx, 0u};
        batchMaxKeys = std::max(batchMaxKeys, std::min(pos + 1u, SPARSE_KEYS));
      }
    }
  }

  // K and V share the layer's format. The index format is independent,
  // including for the predictor and short multi-request batches.
  // Without fine pages no table entry names one, and the binding only has to exist.
  const MetalBuffer &fineKeys = cache.fineKeys ? cache.fineKeys : cache.keys;
  const MetalBuffer &fineValues = cache.fineValues ? cache.fineValues : cache.values;
  auto append = [&](const MetalBuffer &x, const MetalBuffer &dest, const MetalBuffer &scales, bool index,
                    const MetalBuffer &fine = {}) {
    const uint32_t width = index ? SPARSE_INDEX_WIDTH : SPARSE_MQA_WIDTH;
    const bool bf16 = !index && !scaledKv, i8 = index && int8Index;
    requireBytes(dest, uint64_t{context_} * (index ? width : kv.bytes), "sparse cache");
    if (!bf16) {
      const uint32_t scaleBytes = index ? SparseHistory::indexScaleBytes(int8Index) : kv.scaleBytes;
      requireBytes(scales, uint64_t{context_} * scaleBytes, "sparse cache scales");
    }
    const std::string quantize = i8 ? "quantize_index_k" : "sparse_quantize_" + (index ? std::string("fp8") : kvName);
    const bool bindFine = !index && (cache.kv == SparseKv::Int8 || cache.kv == SparseKv::Int4);
    const uint32_t groups = bf16 ? width / 256u : width / 128u;
    const uint32_t threads = i8 ? 32u : 128u;
    if (batchedLanes) {
      auto p = batchMeta;
      p.score_stride = width;
      if (bf16)
        graph.add("sparse_store_batch", {x, dest}, p, {totalRows * groups, 1, 1});
      else
        graph.add(quantize + "_batch", {x, dest, scales}, p, {totalRows * groups, 1, 1}, {threads, 1, 1});
      if (bindFine) graph.alsoBind(fine);
      graph.addresses(pageTables);
    } else {
      for (const auto &lane : lanes) {
        const auto src = rowView(x, lane.rowOffset, lane.rows, width * 2);
        const SparseRows p{lane.position, lane.rows, width, 1, slotBias};
        if (bf16)
          graph.add("sparse_store", {src, dest, lane.pages}, p, {lane.rows * groups, 1, 1});
        else
          graph.add(quantize, {src, dest, scales, lane.pages}, p, {lane.rows * groups, 1, 1}, {threads, 1, 1});
        if (bindFine) graph.alsoBind(fine);
      }
    }
  };
  append(keys_, cache.keys, cache.keyScales, false, fineKeys);
  append(values_, cache.values, cache.valueScales, false, fineValues);
  if (!packedKvIk) project(graph, w.indexK, input, indexK_, totalRows);
  norm(indexK_, w.normK, w.biasK, keys_, SPARSE_INDEX_WIDTH);
  append(keys_, cache.index, cache.indexScales, true);
  if (pass == SparsePass::PredictionCache) return;
  const bool packedQHeads = anySparse && w.qHeads.values && totalRows <= 8 && w.qHeads.inputs % 8 == 0;
  if (packedQHeads) {
    projectSplit2(graph, w.qHeads, input, queries_, indexHeads_, w.q.outputs, w.heads.outputs, totalRows);
  } else {
    project(graph, w.q, input, queries_, totalRows);
  }
  if (anySparse) {
    norm(input, w.normQ, w.biasQ, expanded_, WIDE_WIDTH);
    project(graph, w.indexQ, expanded_, indexQ_, totalRows);
    if (!int8Index)
      graph.add("sparse_round", {indexQ_, expanded_, lanes.front().pages}, SparseRows{0, 0, kIndex, 1, slotBias},
                {totalRows * kIndex / 128, 1, 1}, {128, 1, 1});
    const auto &decodeQ = int8Index ? indexQ_ : expanded_;
    if (!packedQHeads) project(graph, w.heads, input, indexHeads_, totalRows);
    if (batchedLanes) {
      SparseBatchRows sparseMeta{0u, 0u, 1u, slotBias, {}};
      SparseBatchSelectParams selParams{0u, SPARSE_KEYS, 1u, 0u, {}, {}};
      uint32_t maxEnd = 0;
      for (uint32_t r = 0; r < totalRows; ++r) {
        const auto &rm = batchMeta.row[r];
        const uint32_t end = rm.position + 1u;
        if (end <= SPARSE_KEYS) continue;
        const uint32_t s = sparseMeta.total_rows++;
        sparseMeta.row[s] = rm;
        selParams.lengths[s] = end;
        selParams.dst_rows[s] = rm.src_row;
        maxEnd = std::max(maxEnd, end);
      }
      if (sparseMeta.total_rows > 0) {
        sparseMeta.score_stride = maxEnd;
        selParams.score_stride = maxEnd;
        graph.add(int8Index ? "sparse_token_scores_batch_i8" : "sparse_token_scores_batch",
                  {decodeQ, cache.index, cache.indexScales, indexHeads_, scores_},
                  sparseMeta, {(maxEnd + 31u) / 32u, sparseMeta.total_rows, 1}, {128, 1, 1});
        graph.addresses(pageTables);
        SparseSelect::addBatch(graph, scores_, positions_, sparseMeta.total_rows, selParams, selectScratch_);
      }
    } else {
      MetalBuffer qCodes, qScales;
      for (const auto &lane : lanes) {
        const uint32_t end = lane.position + lane.rows;
        if (end <= SPARSE_KEYS) continue;
        const uint32_t dense = lane.position < SPARSE_KEYS ? SPARSE_KEYS - lane.position : 0;
        for (uint32_t first = dense; first < lane.rows; first += kScoreRows) {
          const uint32_t count = std::min(kScoreRows, lane.rows - first);
          const uint32_t stride = lane.position + first + count;
          const uint32_t rowBase = lane.rowOffset + first;
          auto part = [&](const MetalBuffer &b, uint32_t bytes) {
            return backend_.view(b, uint64_t{rowBase} * bytes, uint64_t{count} * bytes);
          };
          if (int8Index && count >= 16) {
            if (!qCodes) {
              // The norm input in expanded_ is dead until MQA. Keep codes and
              // scales disjoint from each other and the BF16 queries for tails.
              qCodes = rowView(expanded_, 0, totalRows, kIndex);
              qScales = backend_.view(expanded_, qCodes.sizeBytes(), uint64_t{totalRows} * SPARSE_INDEX_HEADS * 4);
              graph.add("quantize_index_q", {indexQ_, qCodes, qScales},
                        {totalRows * SPARSE_INDEX_HEADS, 1, 1}, {32, 1, 1});
            }
            graph.add("score_i8_64",
                      {part(qCodes, kIndex), cache.index, cache.indexScales, part(indexHeads_, SPARSE_INDEX_HEADS * 2),
                       scores_, lane.pages},
                      SparseRows{lane.position + first, count, stride, 1, slotBias},
                      {(stride + 63) / 64, (count + 15) / 16, 1}, {128, 1, 1});
            graph.alsoBind(part(qScales, SPARSE_INDEX_HEADS * 4));
          } else if (count >= 16) {
            graph.add("sparse_token_scores_prefill",
                      {part(expanded_, kIndex * 2), cache.index, cache.indexScales,
                       part(indexHeads_, SPARSE_INDEX_HEADS * 2), scores_, lane.pages},
                      SparseRows{lane.position + first, count, stride, 1, slotBias},
                      {(stride + 63) / 64, (count + 15) / 16, 1}, {128, 1, 1});
          } else if (count == 1) {
            graph.add(int8Index ? "sparse_token_scores_row1_i8" : "sparse_token_scores_row1",
                      {part(decodeQ, kIndex * 2), cache.index, cache.indexScales,
                       part(indexHeads_, SPARSE_INDEX_HEADS * 2), scores_, lane.pages},
                      SparseRows{lane.position + first, 1, stride, 1, slotBias}, {(stride + 31) / 32, 1, 1},
                      {128, 1, 1});
          } else {
            graph.add(int8Index ? "sparse_token_scores_decode_i8" : "sparse_token_scores_decode",
                      {part(decodeQ, kIndex * 2), cache.index, cache.indexScales,
                       part(indexHeads_, SPARSE_INDEX_HEADS * 2), scores_, lane.pages},
                      SparseRows{lane.position + first, count, stride, 1, slotBias},
                      {(stride + 63) / 64, (count + 3) / 4, 1}, {128, 1, 1});
          }
          SparseSelect::add(graph, scores_, part(positions_, SPARSE_KEYS * 4), count,
                            {lane.position + first, stride, SPARSE_KEYS, 1, 0}, selectScratch_);
        }
      }
    }
  }
  if (cache.chosen) {
    for (const auto &lane : lanes) {
      // Rows with a shorter history take every key and choose none.
      const uint32_t dense = lane.position < SPARSE_KEYS ? SPARSE_KEYS - lane.position : 0;
      if (dense >= lane.rows) continue;
      graph.add("sparse_count_chosen",
                {rowView(positions_, lane.rowOffset + dense, lane.rows - dense, SPARSE_KEYS * 4), lane.pages,
                 cache.chosen},
                {(lane.rows - dense) * SPARSE_KEYS / 16u / 128u, 1, 1}, {128, 1, 1});
    }
  }
  if (batchedLanes) {
    const uint32_t mqaSplits = mqaSplitCount(batchMaxKeys, totalRows);
    batchMeta.splits = mqaSplits;
    if (mqaSplits > 1) {
      if (scaledKv) {
        graph.add("sparse_mqa_split_" + kvName + "_batch",
                  {queries_, cache.keys, cache.keyScales, cache.values, cache.valueScales, positions_, mqaPartials_,
                   mqaMeta_},
                  batchMeta, {mqaSplits, totalRows, 1}, {128, 1, 1});
        graph.alsoBind(fineKeys);
        graph.alsoBind(fineValues);
      } else {
        graph.add("sparse_mqa_split_bf16_batch",
                  {queries_, cache.keys, cache.values, positions_, mqaPartials_, mqaMeta_}, batchMeta,
                  {mqaSplits, totalRows, 1}, {128, 1, 1});
      }
      graph.addresses(pageTables);
      graph.add("sparse_mqa_reduce", {mqaPartials_, mqaMeta_, expanded_},
                SparseRows{0u, totalRows, 0u, mqaSplits, slotBias}, {SPARSE_QUERY_HEADS, totalRows, 1},
                {SPARSE_MQA_WIDTH, 1, 1});
    } else if (scaledKv) {
      graph.add("sparse_mqa_" + kvName + "_batch",
                {queries_, cache.keys, cache.keyScales, cache.values, cache.valueScales, positions_, expanded_},
                batchMeta, {1, totalRows, 1}, {128, 1, 1});
      graph.alsoBind(fineKeys);
      graph.alsoBind(fineValues);
      graph.addresses(pageTables);
    } else {
      graph.add("sparse_mqa_bf16_batch", {queries_, cache.keys, cache.values, positions_, expanded_}, batchMeta,
                {1, totalRows, 1}, {128, 1, 1});
      graph.addresses(pageTables);
    }
  } else {
    for (const auto &lane : lanes) {
      const uint32_t end = lane.position + lane.rows;
      const uint32_t maxKeys = std::min(end, SPARSE_KEYS);
      const uint32_t mqaSplits = mqaSplitCount(maxKeys, lane.rows);
      const SparseRows mqaParams{lane.position, lane.rows, end, mqaSplits, slotBias};
      auto laneQ = rowView(queries_, lane.rowOffset, lane.rows, kQuery * 2);
      auto lanePos = rowView(positions_, lane.rowOffset, lane.rows, SPARSE_KEYS * 4);
      auto laneOut = rowView(expanded_, lane.rowOffset, lane.rows, kQuery * 2);
      if (mqaSplits > 1) {
        if (scaledKv) {
          graph.add("sparse_mqa_split_" + kvName,
                    {laneQ, cache.keys, cache.keyScales, cache.values, cache.valueScales, lanePos,
                     mqaPartials_, mqaMeta_, lane.pages},
                    mqaParams, {mqaSplits, lane.rows, 1}, {128, 1, 1});
          graph.alsoBind(fineKeys);
          graph.alsoBind(fineValues);
        } else {
          graph.add("sparse_mqa_split_bf16",
                    {laneQ, cache.keys, cache.values, lanePos, mqaPartials_, mqaMeta_, lane.pages},
                    mqaParams, {mqaSplits, lane.rows, 1}, {128, 1, 1});
        }
        graph.add("sparse_mqa_reduce", {mqaPartials_, mqaMeta_, laneOut}, mqaParams,
                  {SPARSE_QUERY_HEADS, lane.rows, 1}, {SPARSE_MQA_WIDTH, 1, 1});
      } else if (scaledKv) {
        graph.add("sparse_mqa_" + kvName,
                  {laneQ, cache.keys, cache.keyScales, cache.values, cache.valueScales, lanePos, laneOut, lane.pages},
                  mqaParams, {1, lane.rows, 1}, {128, 1, 1});
        graph.alsoBind(fineKeys);
        graph.alsoBind(fineValues);
      } else {
        graph.add("sparse_mqa_bf16", {laneQ, cache.keys, cache.values, lanePos, laneOut, lane.pages}, mqaParams,
                  {1, lane.rows, 1}, {128, 1, 1});
      }
    }
  }
  project(graph, w.out, expanded_, update, totalRows);
}

void HybridText::predict(CommandGraph &graph, const PredictionWeights &w, const SparseHistory &cache,
                         const MetalBuffer &ids, const MetalBuffer &embedding, const MetalBuffer &hidden,
                         uint32_t offset, uint32_t rows, bool cacheOnly) const {
  const AttentionLane single{0u, rows, offset, pages};
  predict(graph, w, cache, ids, embedding, hidden, {&single, 1}, cacheOnly);
}

void HybridText::predict(CommandGraph &graph, const PredictionWeights &w, const SparseHistory &cache,
                         const MetalBuffer &ids, const MetalBuffer &embedding, const MetalBuffer &hidden,
                         std::span<const AttentionLane> lanes, bool cacheOnly) const {
  predict(graph, w, cache, ids, TextMatrix{embedding, 262144u, WIDE_WIDTH, {}}, hidden, lanes, cacheOnly);
}

void HybridText::predict(CommandGraph &graph, const PredictionWeights &w, const SparseHistory &cache,
                         const MetalBuffer &ids, const TextMatrix &embedding, const MetalBuffer &hidden,
                         std::span<const AttentionLane> lanes, bool cacheOnly) const {
  uint32_t rows = 0;
  for (const auto &lane : lanes) rows += lane.rows;
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid prediction range");
  requireBytes(ids, uint64_t{rows} * 4, "prediction tokens");
  requireBytes(hidden, uint64_t{rows} * WIDE_WIDTH * 2, "prediction hidden rows");
  for (const auto &weight : {w.normE, w.normH, w.attentionNorm, w.shortcutNorm, w.ffnNorm, w.outputNorm})
    requireBytes(weight, WIDE_WIDTH * 2, "prediction norm");
  if (embedding.isQ8()) {
    requireBytes(embedding.values, uint64_t{262144} * WIDE_WIDTH, "Q8 prediction embeddings codes");
    requireBytes(embedding.scales, uint64_t{262144} * (WIDE_WIDTH / 32u) * 2, "Q8 prediction embeddings scales");
    graph.add(embedding.fp16Scales ? "prediction_pair_q8_f16" : "prediction_pair_q8",
              {ids, embedding.values, embedding.scales, hidden, w.normE, w.normH, expanded_}, {2, rows, 1});
  } else if (embedding.isRows()) {
    requireBytes(embedding.values, uint64_t{262144} * embedding.trunkRowBytes(), "prediction embedding rows");
    graph.add(std::string("prediction_pair_") + embedding.trunkFormat,
              {ids, embedding.values, hidden, w.normE, w.normH, expanded_}, {2, rows, 1});
  } else {
    requireBytes(embedding.values, uint64_t{262144} * WIDE_WIDTH * 2, "prediction embeddings");
    graph.add("prediction_pair", {ids, embedding.values, hidden, w.normE, w.normH, expanded_}, {2, rows, 1});
  }
  project(graph, w.projection, expanded_, prediction, rows);
  auto norm = [&](MetalBuffer weight, MetalBuffer out) {
    graph.add("prediction_norm", {prediction, std::move(weight), std::move(out)}, {rows, 1, 1});
  };
  if (cacheOnly) {
    norm(w.attentionNorm, input);
    attention(graph, w.attention, cache, lanes, SparsePass::PredictionCache);
    return;
  }
  if (w.routed.stream) {
    norm(w.shortcutNorm, shortcut);
    routedPrepare(graph, w.routed, rows);
    w.routed.stream->addLoad(graph, w.routed.streamLayer, rows, false, routes_, tileDescs_, [&] {
      norm(w.attentionNorm, input);
      attention(graph, w.attention, cache, lanes, SparsePass::Prediction);
      graph.add("shared_routed_sum", {prediction, update}, {rows * WIDE_WIDTH / 256, 1, 1});
      norm(w.ffnNorm, input);
      dense(graph, w.up, w.down, rows);
    });
    routedExecute(graph, w.routed, rows);
  } else {
    norm(w.attentionNorm, input);
    attention(graph, w.attention, cache, lanes, SparsePass::Prediction);
    norm(w.shortcutNorm, shortcut);
    graph.add("shared_routed_sum", {prediction, update}, {rows * WIDE_WIDTH / 256, 1, 1});
    norm(w.ffnNorm, input);
    dense(graph, w.up, w.down, rows);
    routed(graph, w.routed, rows);
  }
  graph.add("shared_routed_sum", {prediction, update}, {rows * WIDE_WIDTH / 256, 1, 1});
  norm(w.outputNorm, prediction);
}

void HybridText::propose(CommandGraph &graph, const DraftHeadMatrix &head, const MetalBuffer &id, uint32_t allowMask,
                         float invTemperature, uint64_t seed, const MetalBuffer &draftLogits) const {
  requireBytes(id, 4, "proposal token");
  requireBytes(head.codes, uint64_t{head.outputs} * (head.inputs / 2), "draft head codes");
  requireBytes(head.scales, uint64_t{head.outputs} * (head.inputs / 32) * 2, "draft head scales");
  const bool writeLogits = static_cast<bool>(draftLogits);
  if (writeLogits) requireBytes(draftLogits, uint64_t{head.outputs} * 4, "draft logits");
  const uint32_t groups = (head.outputs + 63) / 64;
  const uint64_t bytes = uint64_t{groups} * 4;
  requireBytes(streams, bytes * 2, "proposal argmax scratch");
  auto values = backend_.view(streams, 0, bytes);
  auto indices = backend_.view(streams, bytes, bytes);
  const TextArgmaxParams p{head.inputs,
                           head.outputs,
                           1u,
                           allowMask,
                           invTemperature,
                           static_cast<uint32_t>(seed & 0xffffffffULL),
                           static_cast<uint32_t>(seed >> 32),
                           writeLogits ? 1u : 0u,
                           {}};
  graph.add("text_project_q4_argmax",
            {prediction, head.codes, head.scales, values, indices, writeLogits ? draftLogits : values}, p,
            {groups, 1, 1});
  graph.add("prediction_argmax_pairs", {values, indices, id}, TextArgmaxReduceParams{groups, 1u}, {1, 1, 1});
}

void HybridText::proposeBatch(CommandGraph &graph, const DraftHeadMatrix &head, const MetalBuffer &idsOut,
                              const MetalBuffer &rowParams, uint32_t rows, const MetalBuffer &draftLogits) const {
  if (!rows || rows > 8) throw std::invalid_argument("invalid proposal batch size");
  requireBytes(idsOut, uint64_t{rows} * 4, "proposal tokens");
  requireBytes(rowParams, uint64_t{rows} * sizeof(TextDraftRowParams), "proposal row params");
  requireBytes(head.codes, uint64_t{head.outputs} * (head.inputs / 2), "draft head codes");
  requireBytes(head.scales, uint64_t{head.outputs} * (head.inputs / 32) * 2, "draft head scales");
  const bool writeLogits = static_cast<bool>(draftLogits);
  if (writeLogits) requireBytes(draftLogits, uint64_t{rows} * head.outputs * 4, "batch draft logits");
  const uint32_t groups = (head.outputs + 63) / 64;
  const uint64_t bytes = uint64_t{rows} * groups * 4;
  requireBytes(streams, bytes * 2, "proposal batch argmax scratch");
  auto values = backend_.view(streams, 0, bytes);
  auto indices = backend_.view(streams, bytes, bytes);
  const TextArgmaxParams p{head.inputs, head.outputs, rows, 0u, 0.0f, 0u, 0u, writeLogits ? 1u : 0u, {}};
  graph.add("text_project_q4_argmax_batch",
            {prediction, head.codes, head.scales, values, indices, writeLogits ? draftLogits : values, rowParams}, p,
            {groups, 1, 1});
  graph.add("prediction_argmax_pairs", {values, indices, idsOut}, TextArgmaxReduceParams{groups, rows}, {1, rows, 1});
}

void HybridText::packProxyRows(CommandGraph &graph, const TextMatrix &head, const ProxyDraftHead &proxy,
                               const MetalBuffer &pairs, uint32_t count, bool sequential, uint32_t baseRow) const {
  if (!count || head.inputs != WIDE_WIDTH || !proxy.capacityRows || proxy.capacityRows % TEXT_PROXY_TILE_ROWS != 0)
    throw std::invalid_argument("invalid proxy draft pack");
  if (sequential && (uint64_t{baseRow} + count > proxy.capacityRows || uint64_t{baseRow} + count > head.outputs))
    throw std::invalid_argument("proxy sequential pack out of range");
  if (!sequential) requireBytes(pairs, uint64_t{count} * 8u, "proxy pack pairs");
  else if (!pairs) throw std::invalid_argument("missing proxy pack pairs buffer");
  const uint64_t tiles = proxy.capacityRows / TEXT_PROXY_TILE_ROWS;
  requireBytes(proxy.codes, tiles * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 16u, "proxy draft codes");
  requireBytes(proxy.scales, tiles * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 4u, "proxy draft scales");
  requireBytes(proxy.dv2v, uint64_t{proxy.capacityRows} * 4u, "proxy draft vocab");
  const TextProxyPackParams p{head.inputs, count, sequential ? 1u : 0u, baseRow};
  if (head.isQ8()) {
    if (head.fp16Scales) throw std::invalid_argument("proxy draft head requires BF16 Q8 scales");
    requireBytes(head.values, uint64_t{head.inputs} * head.outputs, "Q8 proxy source codes");
    requireBytes(head.scales, uint64_t{head.inputs / 32u} * head.outputs * 2u, "Q8 proxy source scales");
    graph.add("text_proxy_pack_rows_q8", {head.values, head.scales, pairs, proxy.codes, proxy.scales, proxy.dv2v}, p,
              {count, 1, 1}, {TEXT_PROXY_BLOCKS, 1, 1});
  } else {
    requireBytes(head.values, (head.trunkFormat ? head.trunkRowBytes() : uint64_t{head.inputs} * 2u) * head.outputs,
                 "proxy source weights");
    graph.add(std::string("text_proxy_pack_rows_") + (head.trunkFormat ? head.trunkFormat : "bf16"),
              {head.values, pairs, proxy.codes, proxy.scales, proxy.dv2v}, p, {count, 1, 1}, {TEXT_PROXY_BLOCKS, 1, 1});
  }
}

void HybridText::proposeProxy(CommandGraph &graph, const TextMatrix &head, const ProxyDraftHead &proxy,
                              const MetalBuffer &in, const MetalBuffer &rowParams, const MetalBuffer &idsOut,
                              const MetalBuffer &sampleDist, uint32_t rows) const {
  if (!rows || rows > 8 || head.inputs != WIDE_WIDTH || !proxy.activeRows || proxy.activeRows > proxy.capacityRows ||
      proxy.capacityRows > TEXT_PROXY_MAX_ROWS || proxy.capacityRows % TEXT_PROXY_TILE_ROWS != 0)
    throw std::invalid_argument("invalid proxy draft proposal");
  const uint32_t nTiles = (proxy.activeRows + TEXT_PROXY_TILE_ROWS - 1u) / TEXT_PROXY_TILE_ROWS;
  const uint64_t capTiles = proxy.capacityRows / TEXT_PROXY_TILE_ROWS;
  requireBytes(in, uint64_t{rows} * WIDE_WIDTH * 2u, "proxy input");
  requireBytes(rowParams, uint64_t{rows} * sizeof(TextDraftRowParams), "proxy row params");
  requireBytes(idsOut, uint64_t{rows} * 4u, "proxy ids out");
  requireBytes(sampleDist, uint64_t{rows} * sizeof(TextProxySampleDist), "proxy sample dist");
  requireBytes(proxy.codes, capTiles * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 16u, "proxy draft codes");
  requireBytes(proxy.scales, capTiles * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 4u, "proxy draft scales");
  requireBytes(proxy.dv2v, uint64_t{proxy.capacityRows} * 4u, "proxy draft vocab");
  graph.add("text_proxy_prep_x", {in, proxyXHalf_, proxyXBias_}, {1, rows, 1}, {TEXT_PROXY_BLOCKS, 1, 1});
  graph.add("text_proxy_score",
            {proxyXHalf_, proxyXBias_, proxy.codes, proxy.scales, proxy.dv2v, rowParams, proxyCandVal_, proxyCandRow_},
            TextProxyScoreParams{head.inputs, head.outputs, nTiles, rows}, {nTiles, 1, 1}, {128, 1, 1});
  const TextProxyRescoreParams rp{head.inputs, head.outputs, nTiles * 4u, rows};
  if (head.isQ8()) {
    if (head.fp16Scales) throw std::invalid_argument("proxy draft head requires BF16 Q8 scales");
    requireBytes(head.values, uint64_t{head.inputs} * head.outputs, "Q8 proxy rescore codes");
    requireBytes(head.scales, uint64_t{head.inputs / 32u} * head.outputs * 2u, "Q8 proxy rescore scales");
    graph.add("text_proxy_rescore_q8",
              {in, head.values, head.scales, proxy.dv2v, proxyCandVal_, proxyCandRow_, rowParams, idsOut, sampleDist},
              rp, {1, rows, 1}, {512, 1, 1});
  } else {
    requireBytes(head.values, (head.trunkFormat ? head.trunkRowBytes() : uint64_t{head.inputs} * 2u) * head.outputs,
                 "proxy rescore weights");
    // The K kernels also leave their candidates' exact logits (screenLogits).
    if (head.trunkFormat)
      graph.add(std::string("text_proxy_rescore_") + head.trunkFormat,
                {in, head.values, proxy.dv2v, proxyCandVal_, proxyCandRow_, rowParams, idsOut, sampleDist, proxyExact_},
                rp, {1, rows, 1}, {512, 1, 1});
    else
      graph.add("text_proxy_rescore_bf16",
                {in, head.values, proxy.dv2v, proxyCandVal_, proxyCandRow_, rowParams, idsOut, sampleDist}, rp,
                {1, rows, 1}, {512, 1, 1});
  }
  // A kept head's proxy works in its rows: the drafts leave it as token ids.
  if (head.rowTokens) {
    requireBytes(head.rowTokens, uint64_t{head.outputs} * 4, "kept head row tokens");
    graph.add("text_proxy_map_kept", {head.rowTokens, idsOut, sampleDist, rowParams}, {rows, 1, 1}, {1, 1, 1});
  }
}

void HybridText::screenLogits(CommandGraph &graph, const TextMatrix &head, const MetalBuffer &logits,
                              uint32_t rows) const {
  requireBytes(logits, uint64_t{rows} * head.vocabulary * 4, "screen logits");
  const TextKeptParams p{rows, head.vocabulary, head.outputs};
  graph.add("text_screen_off", {logits}, p, {(head.vocabulary + 255u) / 256u, rows, 1}, {256, 1, 1});
  graph.add("text_screen_put", {proxyExact_, head.rowTokens, logits}, p, {TEXT_PROXY_TOP_CANDS, rows, 1}, {1, 1, 1});
}

void HybridText::projectArgmax(CommandGraph &graph, const TextMatrix &head, const MetalBuffer &in,
                               const MetalBuffer &idsOut, uint32_t rows, uint32_t allowMask,
                               std::span<const uint32_t> rowMasks) const {
  if (!rows || rows > 8) throw std::invalid_argument("invalid argmax row count");
  if (head.isQ8()) {
    if (head.inputs % 32 != 0) throw std::invalid_argument("Q8 argmax head requires inputs % 32 == 0");
    requireBytes(head.values, uint64_t{head.inputs} * head.outputs, "Q8 argmax head codes");
    requireBytes(head.scales, uint64_t{head.inputs / 32u} * head.outputs * 2, "Q8 argmax head scales");
  } else {
    requireBytes(head.values, uint64_t{head.inputs} * head.outputs * 2, "argmax head");
  }
  requireBytes(in, uint64_t{rows} * head.inputs * 2, "argmax input");
  requireBytes(idsOut, uint64_t{rows} * 4, "argmax ids");
  const uint32_t groups = (head.outputs + 63) / 64;
  const uint64_t bytes = uint64_t{rows} * groups * 4;
  requireBytes(streams, bytes * 2, "verify argmax scratch");
  auto values = backend_.view(streams, 0, bytes);
  auto indices = backend_.view(streams, bytes, bytes);
  TextArgmaxParams p{head.inputs, head.outputs, rows, allowMask, 0.0f, 0u, 0u, 0u, {}};
  if (!allowMask) {
    if (rowMasks.size() < rows) throw std::invalid_argument("missing per-row argmax masks");
    for (uint32_t r = 0; r < rows; ++r) p.row_masks[r] = rowMasks[r];
  }
  if (head.isQ8()) {
    graph.add("text_project_q8_argmax", {in, head.values, head.scales, values, indices}, p, {groups, 1, 1});
  } else {
    graph.add("text_project_argmax", {in, head.values, values, indices}, p, {groups, 1, 1});
  }
  graph.add("prediction_argmax_pairs", {values, indices, idsOut}, TextArgmaxReduceParams{groups, rows}, {1, rows, 1});
}

void HybridText::logitsArgmax(CommandGraph &graph, const MetalBuffer &logits, const MetalBuffer &rowMasks,
                              const MetalBuffer &idsOut, uint32_t rows, uint32_t outputs) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid logits argmax rows");
  requireBytes(logits, uint64_t{rows} * outputs * 4, "logits argmax input");
  requireBytes(rowMasks, uint64_t{rows} * 4, "logits argmax masks");
  requireBytes(idsOut, uint64_t{rows} * 4, "logits argmax ids");
  constexpr uint32_t groups = 256;
  const uint64_t bytes = uint64_t{rows} * groups * 4;
  requireBytes(streams, bytes * 2, "logits argmax scratch");
  auto values = backend_.view(streams, 0, bytes);
  auto indices = backend_.view(streams, bytes, bytes);
  graph.add("text_logits_row_argmax", {logits, rowMasks, values, indices},
            TextLogitsArgmaxParams{outputs, rows, groups}, {groups, rows, 1}, {256, 1, 1});
  graph.add("prediction_argmax_pairs", {values, indices, idsOut}, TextArgmaxReduceParams{groups, rows}, {1, rows, 1});
}

void HybridText::filterLogits(CommandGraph &graph, const MetalBuffer &logits, const MetalBuffer &filterRows,
                              const MetalBuffer &summaries, const MetalBuffer &tgSums, const MetalBuffer &candidates,
                              uint32_t rows, uint32_t outputs) const {
  if (!rows || rows > capacity_) throw std::invalid_argument("invalid logits filter rows");
  constexpr uint32_t groups = TEXT_FILTER_GROUPS;
  requireBytes(logits, uint64_t{rows} * outputs * 4, "filter logits");
  requireBytes(filterRows, uint64_t{rows} * sizeof(TextLogitsFilterRow), "filter row params");
  requireBytes(summaries, uint64_t{rows} * sizeof(TextLogitsSummary), "filter summaries");
  requireBytes(tgSums, uint64_t{rows} * groups * 4, "filter sums");
  requireBytes(candidates, uint64_t{rows} * TEXT_MAX_CANDIDATES * sizeof(TextCandidate), "filter candidates");
  const uint64_t groupBytes = uint64_t{rows} * groups * 4;
  requireBytes(streams, groupBytes, "filter max scratch");
  auto groupMax = backend_.view(streams, 0, groupBytes);
  const TextLogitsFilterParams p{outputs, rows, groups, TEXT_MAX_CANDIDATES};
  graph.add("text_logits_row_max", {logits, filterRows, groupMax}, p, {groups, rows, 1}, {256, 1, 1});
  graph.add("text_logits_max_reduce", {groupMax, summaries}, p, {1, rows, 1}, {256, 1, 1});
  graph.add("text_logits_row_filter", {logits, filterRows, summaries, tgSums, candidates}, p, {groups, rows, 1},
            {256, 1, 1});
}

void HybridText::packVerifyIds(CommandGraph &graph, const MetalBuffer &anchorIds, const MetalBuffer &draftIds,
                               const MetalBuffer &meta, const MetalBuffer &targetIds, uint32_t lanes) const {
  if (!lanes || lanes > 8) throw std::invalid_argument("invalid verify pack lanes");
  graph.add("pack_verify_ids", {anchorIds, draftIds, meta, targetIds}, lanes, {1, 1, 1}, {32, 1, 1});
}

void HybridText::packDFlashVerifyIds(CommandGraph &graph, const MetalBuffer &treeTokens, const MetalBuffer &treeSizes,
                                     const MetalBuffer &meta, const MetalBuffer &targetIds, uint32_t lanes) const {
  if (!lanes || lanes > 8) throw std::invalid_argument("invalid DFlash verify pack lanes");
  graph.add("pack_dflash_verify_ids", {treeTokens, treeSizes, meta, targetIds}, lanes, {1, 1, 1}, {32, 1, 1});
}

void HybridText::packMtpCacheRows(CommandGraph &graph, const MetalBuffer &targetIds, const MetalBuffer &batchReadout,
                                  const MetalBuffer &prevReadouts, const MetalBuffer &meta,
                                  const MetalBuffer &mtpTokens, const MetalBuffer &mtpHidden, uint32_t maxCount,
                                  uint32_t lanes) const {
  if (!lanes || !maxCount) throw std::invalid_argument("invalid MTP cache pack shape");
  graph.add("pack_mtp_cache_rows", {targetIds, batchReadout, prevReadouts, meta, mtpTokens, mtpHidden},
            TextPackCacheParams{WIDE_WIDTH, lanes}, {maxCount, lanes, 1});
}

void HybridText::gatherRows(CommandGraph &graph, const MetalBuffer &src, const MetalBuffer &indices,
                            const MetalBuffer &dst, uint32_t count) const {
  if (!count) throw std::invalid_argument("invalid gather row count");
  graph.add("gather_bf16_rows", {src, indices, dst}, WIDE_WIDTH, {count, 1, 1});
}

} // namespace splash::ops

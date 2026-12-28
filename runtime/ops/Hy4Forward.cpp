#include "ops/Hy4Forward.hpp"

#include "metal/abi/BlockIndexer.h"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/AttentionPlanning.hpp"
#include "ops/BufferExtent.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/LaneTable.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace splash::ops {
namespace {

constexpr uint32_t roundedGroups(uint32_t count, uint32_t width) { return (count + width - 1) / width; }

} // namespace

namespace {

// A step's mixes: a threadgroup a (row, mix) on a decode step's rows, a
// threadgroup a row past them (a prompt chunk's), which reads the row's
// streams once for all its mixes and writes the same bits.
void addMixes(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer fn, metal::MetalBuffer scale,
              metal::MetalBuffer base, metal::MetalBuffer mixes, const Hy4MixParams &p) {
  constexpr uint32_t maxDecodeRows = SPLASH_MAXIMUM_BATCH_WIDTH * SPLASH_TARGET_VERIFY_ROWS;
  const bool chunk = p.rows > maxDecodeRows;
  graph.add(chunk ? "hy4_hc_mix_rows" : "hy4_hc_mix",
            {std::move(streams), std::move(fn), std::move(scale), std::move(base), std::move(mixes)}, p,
            {p.rows, chunk ? 1 : p.mixes, 1}, {HY4_REDUCE_THREADS, 1, 1});
}

} // namespace

void Hy4HyperConnection::addRead(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer fn,
                              metal::MetalBuffer scale, metal::MetalBuffer base, metal::MetalBuffer mixes,
                              metal::MetalBuffer read, HyperMixShape shape, uint32_t rows, bool head) {
  const uint32_t modes = head ? 1 : 2, n = modes * HY4_HC_STREAMS;
  const uint64_t rowBytes = uint64_t{shape.hidden} * sizeof(float);
  if (!rows || !shape.hidden || !(shape.normEpsilon > 0)) throw std::invalid_argument("invalid hyper mix shape");
  requireBytes(streams, rows * HY4_HC_STREAMS * rowBytes, "hyper mix streams");
  requireBytes(fn, n * HY4_HC_STREAMS * rowBytes, "hyper mix matrix");
  requireBytes(scale, modes * sizeof(float), "hyper mix scales");
  requireBytes(base, n * sizeof(float), "hyper mix bias");
  requireBytes(mixes, rows * n * sizeof(float), "hyper mix coefficients");
  requireBytes(read, rows * rowBytes, "hyper mix read");
  const Hy4MixParams p{shape.hidden, rows, n, shape.normEpsilon, shape.mixEpsilon, shape.postMagnitude};
  addMixes(graph, streams, std::move(fn), std::move(scale), std::move(base), mixes, p);
  graph.add("hy4_hc_read", {std::move(streams), std::move(mixes), std::move(read)}, p,
            {roundedGroups(shape.hidden, HY4_REDUCE_THREADS), rows, 1}, {HY4_REDUCE_THREADS, 1, 1});
}

void Hy4HyperConnection::addReadNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer fn,
                                     metal::MetalBuffer scale, metal::MetalBuffer base, metal::MetalBuffer mixes,
                                     const NormWeights &norm, metal::MetalBuffer normalized, HyperMixShape shape,
                                     uint32_t rows, bool head) {
  const uint32_t modes = head ? 1 : 2, n = modes * HY4_HC_STREAMS;
  const uint64_t rowBytes = uint64_t{shape.hidden} * sizeof(float);
  if (!rows || !shape.hidden || shape.hidden > HY4_FUSED_MAX_HIDDEN || !(shape.normEpsilon > 0) || !norm.float32)
    throw std::invalid_argument("invalid hyper mix norm shape");
  requireBytes(streams, rows * HY4_HC_STREAMS * rowBytes, "hyper mix streams");
  requireBytes(fn, n * HY4_HC_STREAMS * rowBytes, "hyper mix matrix");
  requireBytes(scale, modes * sizeof(float), "hyper mix scales");
  requireBytes(base, n * sizeof(float), "hyper mix bias");
  requireBytes(mixes, rows * n * sizeof(float), "hyper mix coefficients");
  requireBytes(norm.buffer, norm.bytes(shape.hidden), "hyper mix norm");
  requireBytes(normalized, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "hyper mix normalized read");
  const Hy4MixParams p{shape.hidden, rows, n, shape.normEpsilon, shape.mixEpsilon, shape.postMagnitude};
  addMixes(graph, streams, std::move(fn), std::move(scale), std::move(base), mixes, p);
  graph.add("hy4_hc_read_rms", {std::move(streams), std::move(mixes), norm.buffer, std::move(normalized)},
            Hy4FusedNormParams{shape.hidden, rows, n, shape.normEpsilon}, {rows, 1, 1}, {HY4_FUSED_THREADS, 1, 1});
}

void Hy4HyperConnection::addNormWrite(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                                      const NormWeights &norm, float epsilon, metal::MetalBuffer mixes,
                                      metal::MetalBuffer output, uint32_t hidden, uint32_t rows) {
  const uint32_t n = 2 * HY4_HC_STREAMS;
  const uint64_t rowBytes = uint64_t{hidden} * sizeof(float);
  if (!rows || !hidden || hidden > HY4_FUSED_MAX_HIDDEN || !(epsilon > 0) || !norm.float32)
    throw std::invalid_argument("invalid hyper norm write shape");
  requireBytes(streams, rows * HY4_HC_STREAMS * rowBytes, "hyper write streams");
  requireBytes(branch, uint64_t{rows} * hidden * sizeof(uint16_t), "hyper write branch");
  requireBytes(norm.buffer, norm.bytes(hidden), "hyper write norm");
  requireBytes(mixes, rows * n * sizeof(float), "hyper write coefficients");
  requireBytes(output, rows * HY4_HC_STREAMS * rowBytes, "hyper write output");
  graph.add("hy4_rms_hc_write", {std::move(streams), std::move(branch), norm.buffer, std::move(mixes), std::move(output)},
            Hy4FusedNormParams{hidden, rows, n, epsilon}, {rows, 1, 1}, {HY4_FUSED_THREADS, 1, 1});
}

void Hy4HyperConnection::addWrite(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                               metal::MetalBuffer mixes, metal::MetalBuffer output, uint32_t hidden, uint32_t rows) {
  const uint32_t n = 2 * HY4_HC_STREAMS;
  const uint64_t rowBytes = uint64_t{hidden} * sizeof(float);
  if (!rows || !hidden) throw std::invalid_argument("invalid hyper write shape");
  requireBytes(streams, rows * HY4_HC_STREAMS * rowBytes, "hyper write streams");
  requireBytes(branch, rows * rowBytes, "hyper write branch");
  requireBytes(mixes, rows * n * sizeof(float), "hyper write coefficients");
  requireBytes(output, rows * HY4_HC_STREAMS * rowBytes, "hyper write output");
  graph.add("hy4_hc_write", {std::move(streams), std::move(branch), std::move(mixes), std::move(output)},
            Hy4MixParams{hidden, rows, n, 0.0f, 0.0f, 0.0f},
            {roundedGroups(hidden, HY4_REDUCE_THREADS), rows, HY4_HC_STREAMS}, {HY4_REDUCE_THREADS, 1, 1});
}

void Hy4MtpOps::addInput(metal::CommandGraph &graph, metal::MetalBuffer embedding, const NormWeights &embeddingNorm,
                         metal::MetalBuffer hidden, const NormWeights &hiddenNorm, metal::MetalBuffer output,
                         uint32_t width, uint32_t rows, float epsilon) {
  const uint64_t elements = uint64_t{rows} * width;
  if (!elements || !(epsilon > 0) || !embeddingNorm.float32 || !hiddenNorm.float32)
    throw std::invalid_argument("invalid Hy4 MTP input shape");
  requireBytes(embedding, elements * sizeof(uint16_t), "Hy4 MTP embeds");
  requireBytes(hidden, elements * sizeof(uint16_t), "Hy4 MTP target hidden");
  requireBytes(output, 2 * elements * sizeof(uint16_t), "Hy4 MTP concatenated input");
  requireBytes(embeddingNorm.buffer, embeddingNorm.bytes(width), "Hy4 MTP embedding norm");
  requireBytes(hiddenNorm.buffer, hiddenNorm.bytes(width), "Hy4 MTP hidden norm");
  graph.add("hy4_mtp_input", {embedding, hidden, embeddingNorm.buffer, hiddenNorm.buffer, output},
            RuntimeRmsParams{width, rows, epsilon}, {rows, 2, 1}, {HY4_REDUCE_THREADS, 1, 1});
}

void Hy4MtpOps::addCommitHidden(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer previous,
                                metal::MetalBuffer next, metal::MetalBuffer laneRows, metal::MetalBuffer retained,
                                metal::MetalBuffer input, uint32_t width, uint32_t rows, uint32_t lane) {
  constexpr uint32_t threads = 128;
  if (!width || width % threads || !rows)
    throw std::invalid_argument("invalid Hy4 MTP retained hidden shape");
  graph.add("hy4_mtp_commit_hidden", {hidden, previous, next, laneRows, retained, input},
            std::array{width, lane}, {width / threads, rows, 1}, {threads, 1, 1});
}

void Hy4MtpOps::addTreeToken(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer tree,
                            uint32_t lane, uint32_t row) {
  graph.add("hy4_mtp_tree_token", {tokens, tree}, std::array{lane, row}, {1, 1, 1}, {1, 1, 1});
}

void Hy4MtpOps::addResidual(metal::CommandGraph &graph, metal::MetalBuffer branch, const NormWeights &norm,
                            metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t width,
                            uint32_t rows, float epsilon, bool bfloat16Residual) {
  const uint64_t elements = uint64_t{rows} * width;
  if (!elements || !(epsilon > 0) || !norm.float32) throw std::invalid_argument("invalid Hy4 MTP residual shape");
  requireBytes(branch, elements * sizeof(uint16_t), "Hy4 MTP branch");
  requireBytes(residual, elements * (bfloat16Residual ? sizeof(uint16_t) : sizeof(float)), "Hy4 MTP residual");
  requireBytes(output, elements * sizeof(float), "Hy4 MTP residual output");
  requireBytes(norm.buffer, norm.bytes(width), "Hy4 MTP residual norm");
  graph.add(bfloat16Residual ? "hy4_mtp_residual_bf16" : "hy4_mtp_residual", {branch, norm.buffer, residual, output},
            RuntimeRmsParams{width, rows, epsilon}, {rows, 1, 1}, {HY4_REDUCE_THREADS, 1, 1});
}

void Hy4DflyOps::addBlock(metal::CommandGraph &graph, metal::MetalBuffer anchors, metal::MetalBuffer tokens,
                          metal::MetalBuffer positions, const Hy4DflyParams &p) {
  if (!p.lanes || p.lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !p.block || p.block > HY4_DFLY_BLOCK ||
      p.rows != p.lanes * p.block)
    throw std::invalid_argument("invalid Hy4 DFly block");
  requireBytes(anchors, uint64_t{p.lanes} * 4, "Hy4 DFly anchors");
  requireBytes(tokens, uint64_t{p.rows} * 4, "Hy4 DFly tokens");
  requireBytes(positions, uint64_t{p.rows} * 4, "Hy4 DFly positions");
  graph.add("hy4_dfly_block", {std::move(anchors), std::move(tokens), std::move(positions)}, p, {1, 1, 1},
            {32, 1, 1});
}

void Hy4DflyOps::addFuse(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer fused,
                         metal::MetalBuffer gate, metal::MetalBuffer x, const Hy4DflyParams &p) {
  const uint64_t values = uint64_t{p.rows} * p.width;
  if (!values || !p.fusion_slots || p.fusion_slots > HY4_DFLY_FUSION_SLOTS || p.rows % p.lanes)
    throw std::invalid_argument("invalid Hy4 DFly input");
  requireBytes(embedding, values * sizeof(uint16_t), "Hy4 DFly embedding");
  requireBytes(fused, uint64_t{p.lanes} * p.width * sizeof(uint16_t), "Hy4 DFly fusion");
  requireBytes(gate, uint64_t{std::min(p.fusion_slots, p.rows / p.lanes)} * p.width * sizeof(float),
               "Hy4 DFly fusion gate");
  requireBytes(x, values * sizeof(float), "Hy4 DFly residual");
  graph.add("hy4_dfly_fuse", {std::move(embedding), std::move(fused), std::move(gate), std::move(x)}, p,
            {roundedGroups(p.width, 256), p.rows, 1}, {256, 1, 1});
}

void Hy4DflyOps::addStepKeys(metal::CommandGraph &graph, metal::MetalBuffer keys, metal::MetalBuffer counts,
                             metal::MetalBuffer kept, metal::MetalBuffer keptCounts, uint32_t rows,
                             const Hy4DflyParams &p) {
  if (!rows || !p.top_k || !p.source_stride) throw std::invalid_argument("invalid Hy4 DFly step keys");
  requireBytes(keys, uint64_t{rows} * p.source_stride * 4, "Hy4 step key lists");
  requireBytes(counts, uint64_t{rows} * 4, "Hy4 step key counts");
  requireBytes(kept, uint64_t{rows} * p.top_k * 4, "Hy4 DFly kept keys");
  requireBytes(keptCounts, uint64_t{rows} * 4, "Hy4 DFly kept counts");
  graph.add("hy4_dfly_step_keys", {std::move(keys), std::move(counts), std::move(kept), std::move(keptCounts)}, p,
            {rows, 1, 1}, {HY4_REDUCE_THREADS, 1, 1});
}

void Hy4DflyOps::addKeep(metal::CommandGraph &graph, metal::MetalBuffer kept, metal::MetalBuffer keptCounts,
                         metal::MetalBuffer laneRows, metal::MetalBuffer retained, metal::MetalBuffer laneKeys,
                         metal::MetalBuffer laneCounts, const Hy4DflyParams &p) {
  if (!p.lanes || p.lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !p.top_k || !p.step_rows)
    throw std::invalid_argument("invalid Hy4 DFly keep");
  requireBytes(kept, uint64_t{HY4_DFLY_LAYERS} * p.step_rows * p.top_k * 4, "Hy4 DFly kept keys");
  requireBytes(keptCounts, uint64_t{HY4_DFLY_LAYERS} * p.step_rows * 4, "Hy4 DFly kept counts");
  requireBytes(laneRows, uint64_t{p.lanes} * sizeof(SplashLaneRows), "Hy4 DFly lane rows");
  requireBytes(retained, uint64_t{p.lanes} * 4, "Hy4 DFly retained rows");
  uint32_t states = 0;
  for (uint32_t lane = 0; lane < p.lanes; ++lane) states = std::max(states, p.state_lanes[lane] + 1);
  requireBytes(laneKeys, uint64_t{states} * HY4_DFLY_LAYERS * p.top_k * 4, "Hy4 DFly lane keys");
  requireBytes(laneCounts, uint64_t{states} * HY4_DFLY_LAYERS * 4, "Hy4 DFly lane counts");
  graph.add("hy4_dfly_keep", {std::move(kept), std::move(keptCounts), std::move(laneRows), std::move(retained),
                              std::move(laneKeys), std::move(laneCounts)},
            p, {HY4_DFLY_LAYERS, p.lanes, 1}, {HY4_REDUCE_THREADS, 1, 1});
}

void Hy4DflyOps::addKeys(metal::CommandGraph &graph, metal::MetalBuffer laneKeys, metal::MetalBuffer laneCounts,
                         metal::MetalBuffer keys, metal::MetalBuffer counts, const Hy4DflyParams &p) {
  if (!p.rows || p.layer >= HY4_DFLY_LAYERS || p.key_stride < p.top_k + HY4_DFLY_BLOCK)
    throw std::invalid_argument("invalid Hy4 DFly key lists");
  uint32_t states = 0;
  for (uint32_t lane = 0; lane < p.lanes; ++lane) states = std::max(states, p.state_lanes[lane] + 1);
  requireBytes(laneKeys, uint64_t{states} * HY4_DFLY_LAYERS * p.top_k * 4, "Hy4 DFly lane keys");
  requireBytes(laneCounts, uint64_t{states} * HY4_DFLY_LAYERS * 4, "Hy4 DFly lane counts");
  requireBytes(keys, uint64_t{p.rows} * p.key_stride * 4, "Hy4 DFly key lists");
  requireBytes(counts, uint64_t{p.rows} * 4, "Hy4 DFly key counts");
  graph.add("hy4_dfly_keys", {std::move(laneKeys), std::move(laneCounts), std::move(keys), std::move(counts)}, p,
            {p.rows, 1, 1}, {HY4_REDUCE_THREADS, 1, 1});
}

void Hy4DflyOps::addAdd(metal::CommandGraph &graph, metal::MetalBuffer x, metal::MetalBuffer branch,
                        const Hy4DflyParams &p) {
  const uint64_t values = uint64_t{p.rows} * p.width;
  if (!values) throw std::invalid_argument("invalid Hy4 DFly residual");
  requireBytes(x, values * sizeof(float), "Hy4 DFly residual");
  requireBytes(branch, values * sizeof(uint16_t), "Hy4 DFly branch");
  graph.add("hy4_dfly_add", {std::move(x), std::move(branch)}, p, {roundedGroups(p.width, 256), p.rows, 1},
            {256, 1, 1});
}

void Hy4DflyOps::addCorrect(metal::CommandGraph &graph, metal::MetalBuffer block, metal::MetalBuffer delta,
                            metal::MetalBuffer out, const Hy4DflyParams &p) {
  if (p.slot >= HY4_DFLY_BLOCK || !p.lanes) throw std::invalid_argument("invalid Hy4 DFly correction");
  requireBytes(block, uint64_t{p.rows} * p.width * sizeof(uint16_t), "Hy4 DFly block hidden");
  requireBytes(delta, uint64_t{p.lanes} * p.width * sizeof(uint16_t), "Hy4 DFly correction");
  requireBytes(out, uint64_t{p.lanes} * p.width * sizeof(uint16_t), "Hy4 DFly corrected hidden");
  graph.add("hy4_dfly_correct", {std::move(block), std::move(delta), std::move(out)}, p,
            {roundedGroups(p.width, 256), p.lanes, 1}, {256, 1, 1});
}

void Hy4DflyOps::addLogits(metal::CommandGraph &graph, metal::MetalBuffer out, metal::MetalBuffer low,
                           metal::MetalBuffer logits, const Hy4DflyParams &p) {
  if (!p.lanes || !p.vocabulary || !p.rank || p.rank > HY4_DFLY_MOST_RANK || p.rank % 4)
    throw std::invalid_argument("invalid Hy4 DFly logit correction");
  requireBytes(out, uint64_t{p.vocabulary} * p.rank * sizeof(uint16_t), "Hy4 DFly correction rows");
  requireBytes(low, uint64_t{p.lanes} * p.rank * sizeof(uint16_t), "Hy4 DFly correction rank");
  requireBytes(logits, uint64_t{p.lanes} * p.vocabulary * sizeof(float), "Hy4 DFly logits");
  constexpr uint32_t threads = 256, rows = threads / 32 * HY4_DFLY_LOGIT_ROWS;
  graph.add("hy4_dfly_logits", {std::move(out), std::move(low), std::move(logits)}, p,
            {roundedGroups(p.vocabulary, rows), 1, 1}, {threads, 1, 1});
}

void Hy4Latent::addKv(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer norm,
                      metal::MetalBuffer output, uint32_t rows, uint32_t first, float epsilon, float theta,
                      metal::MetalBuffer positions, bool bf16Input) {
  const uint64_t values = uint64_t{rows} * HY4_KEY_WIDTH;
  if (!rows || !(epsilon > 0) || !(theta > 0)) throw std::invalid_argument("invalid Hy4 KV latent shape");
  requireBytes(input, values * (bf16Input ? sizeof(uint16_t) : sizeof(float)), "Hy4 KV projection");
  requireBytes(norm, HY4_LATENT_WIDTH * sizeof(float), "Hy4 KV norm");
  requireBytes(output, values * sizeof(uint16_t), "Hy4 KV output");
  const bool positional = bool(positions);
  if (positional) requireBytes(positions, uint64_t{rows} * 4, "Hy4 KV positions");
  graph.add("hy4_kv_latent", {input, std::move(norm), std::move(output), positional ? positions : input},
            Hy4RopeParams{rows, 1, HY4_KEY_WIDTH, first, positional, bf16Input, epsilon, theta}, {rows, 1, 1}, {HY4_REDUCE_THREADS, 1, 1});
}

void Hy4Latent::addQueryRope(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer output,
                             uint32_t rows, uint32_t heads, uint32_t queryWidth, uint32_t first, float theta,
                             metal::MetalBuffer positions, bool bf16Input) {
  const uint64_t vectors = uint64_t{rows} * heads;
  if (!vectors || queryWidth < HY4_ROPE_WIDTH || !(theta > 0)) throw std::invalid_argument("invalid Hy4 query RoPE");
  requireBytes(input, vectors * queryWidth * (bf16Input ? sizeof(uint16_t) : sizeof(float)),
               "Hy4 query RoPE input");
  requireBytes(output, vectors * HY4_KEY_WIDTH * sizeof(uint16_t), "Hy4 query RoPE output");
  const bool positional = bool(positions);
  if (positional) requireBytes(positions, uint64_t{rows} * 4, "Hy4 query positions");
  graph.add("hy4_query_rope", {input, std::move(output), positional ? positions : input},
            Hy4RopeParams{rows, heads, queryWidth, first, positional, bf16Input, 0.0f, theta}, {rows, heads, 1}, {HY4_ROPE_WIDTH / 2, 1, 1});
}

void Hy4Latent::addPerHead(metal::CommandGraph &graph, metal::MetalBuffer input, const QuantizedSegment &weight,
                           metal::MetalBuffer output, FloatOutput destination, Hy4PerHeadParams p,
                           const KernelCalibration &calibration, metal::MetalBuffer gate, bool prefill) {
  const uint64_t vectors = uint64_t{p.rows} * p.heads;
  if (!vectors || !p.input_width || p.input_width % 8 || !p.output_width || p.output_width % 8 ||
      p.input_stride < p.input_width || p.output_stride < p.output_width ||
      weight.layout != QuantizedSegment::Layout::Rows || weight.formatId != GGUF_FMT_BF16 ||
      weight.inputSize != p.input_width || weight.outputSize != uint64_t{p.heads} * p.output_width)
    throw std::invalid_argument("invalid Hy4 per-head projection");
  requireBytes(input, vectors * p.input_stride * (p.input_bf16 ? sizeof(uint16_t) : sizeof(float)),
               "Hy4 per-head input");
  requireBytes(output, vectors * p.output_stride * elementBytes(destination), "Hy4 per-head output");
  requireBytes(weight.plane0, uint64_t{weight.inputSize} * weight.outputSize * sizeof(uint16_t), "Hy4 per-head weights");
  if (gate && destination != FloatOutput::BFloat16)
    throw std::invalid_argument("Hy4 gated projection must write BF16");
  if (gate) requireBytes(gate, vectors * p.output_stride * (p.gate_bf16 ? sizeof(uint16_t) : sizeof(float)),
                         "Hy4 gate logits");
  const std::string_view suffix = gate ? "_gate" : destination == FloatOutput::BFloat16 ? "_bf16" : "_f32";
  const bool mma = selectPerHeadProjection(calibration, p.rows) == PerHeadProjectionTile::Mma;
  // A prompt chunk's attention tiles take 256 rows, fewer than a decode
  // step of the most lanes may hold, so the chunk says so.
  constexpr uint32_t maxDecodeRows = SPLASH_MAXIMUM_BATCH_WIDTH * SPLASH_TARGET_VERIFY_ROWS;
  const bool wide = p.rows > maxDecodeRows || (prefill && p.rows >= HY4_HEAD_MPP_ROWS);
  // A prefill tile of bf16 activations runs on the matmul units of a device
  // with neural accelerators, reading whole HY4_HEAD_MPP_ROWS-row tiles of its
  // input; elsewhere it takes the simdgroup tile of 16 rows.
  if (wide && (calibration.matmulLanes == MatmulLanes::Quads) && p.input_bf16 && p.input_width % HY4_HEAD_MPP_STEP == 0) {
    const uint64_t tileRows = roundedGroups(p.rows, HY4_HEAD_MPP_ROWS) * uint64_t{HY4_HEAD_MPP_ROWS};
    requireBytes(input, tileRows * p.heads * p.input_stride * sizeof(uint16_t), "Hy4 per-head input tiles");
    const auto gateInput = gate ? std::move(gate) : input;
    graph.add("hy4_per_head_mpp" + std::string(suffix), {std::move(input), weight.plane0, std::move(output), gateInput},
              p, {roundedGroups(p.rows, HY4_HEAD_MPP_ROWS), roundedGroups(p.output_width, HY4_HEAD_MPP_COLUMNS),
                  p.heads}, {HY4_HEAD_MPP_THREADS, 1, 1});
    return;
  }
  const auto pipeline = std::string(wide ? "hy4_per_head_mma16" : mma ? "hy4_per_head_mma" : "hy4_per_head_dot") +
                        std::string(suffix);
  const uint32_t rowTile = wide ? 2 * HY4_HEAD_MMA_ROWS : mma ? HY4_HEAD_MMA_ROWS : 1;
  const metal::DispatchSize groups{roundedGroups(p.output_width, mma ? HY4_HEAD_MMA_COLUMNS : 4),
                                    roundedGroups(p.rows, rowTile), p.heads};
  const auto gateInput = gate ? std::move(gate) : input;
  graph.add(pipeline, {std::move(input), weight.plane0, std::move(output), gateInput}, p, groups,
            {HY4_HEAD_MMA_THREADS, 1, 1});
}

void Hy4Latent::addQueryNormKv(metal::CommandGraph &graph, metal::MetalBuffer query, const NormWeights &queryNorm,
                               metal::MetalBuffer queryOut, uint32_t queryWidth, metal::MetalBuffer kv,
                               metal::MetalBuffer kvNorm, metal::MetalBuffer latents, uint32_t rows, float epsilon,
                               float theta, metal::MetalBuffer positions) {
  if (!rows || !queryWidth || !(epsilon > 0) || !(theta > 0) || !queryNorm.float32 || !positions)
    throw std::invalid_argument("invalid Hy4 query norm and KV latent shape");
  const uint64_t queryValues = uint64_t{rows} * queryWidth, kvValues = uint64_t{rows} * HY4_KEY_WIDTH;
  requireBytes(query, queryValues * sizeof(uint16_t), "Hy4 query rank rows");
  requireBytes(queryNorm.buffer, queryNorm.bytes(queryWidth), "Hy4 query norm");
  requireBytes(queryOut, queryValues * sizeof(uint16_t), "Hy4 normalized query rank rows");
  requireBytes(kv, kvValues * sizeof(uint16_t), "Hy4 KV projection");
  requireBytes(kvNorm, HY4_LATENT_WIDTH * sizeof(float), "Hy4 KV norm");
  requireBytes(latents, kvValues * sizeof(uint16_t), "Hy4 KV output");
  requireBytes(positions, uint64_t{rows} * 4, "Hy4 KV positions");
  graph.add("hy4_q_norm_kv_latent",
            {std::move(query), queryNorm.buffer, std::move(queryOut), std::move(kv), std::move(kvNorm),
             std::move(latents), std::move(positions)},
            Hy4QueryNormKvParams{{queryWidth, rows, epsilon}, {rows, 1, HY4_KEY_WIDTH, 0, 1, 1, epsilon, theta}},
            {rows, 2, 1}, {HY4_REDUCE_THREADS, 1, 1});
}

bool Hy4Latent::addPerHeadRope(metal::CommandGraph &graph, metal::MetalBuffer input, const QuantizedSegment &weight,
                               metal::MetalBuffer output, Hy4PerHeadParams p, uint32_t heads, uint32_t queryWidth,
                               float theta, metal::MetalBuffer positions, const KernelCalibration &calibration) {
  if (selectPerHeadProjection(calibration, p.rows) != PerHeadProjectionTile::Dot || !positions || p.heads != heads ||
      queryWidth < HY4_ROPE_WIDTH || !(theta > 0) || p.output_stride != HY4_KEY_WIDTH || !p.input_bf16)
    return false;
  const uint64_t vectors = uint64_t{p.rows} * p.heads;
  if (!vectors || !p.input_width || p.input_width % 8 || !p.output_width || p.output_width % 8 ||
      p.input_stride < p.input_width || p.output_stride < p.output_width ||
      weight.layout != QuantizedSegment::Layout::Rows || weight.formatId != GGUF_FMT_BF16 ||
      weight.inputSize != p.input_width || weight.outputSize != uint64_t{p.heads} * p.output_width)
    throw std::invalid_argument("invalid Hy4 per-head projection");
  requireBytes(input, vectors * std::max(p.input_stride, queryWidth) * sizeof(uint16_t), "Hy4 per-head input");
  requireBytes(output, vectors * p.output_stride * sizeof(uint16_t), "Hy4 per-head output");
  requireBytes(weight.plane0, uint64_t{weight.inputSize} * weight.outputSize * sizeof(uint16_t), "Hy4 per-head weights");
  requireBytes(positions, uint64_t{p.rows} * 4, "Hy4 query positions");
  graph.add("hy4_per_head_dot_bf16_rope", {input, weight.plane0, std::move(output), input, std::move(positions)},
            Hy4PerHeadRopeParams{p, {p.rows, heads, queryWidth, 0, 1, 1, 0.0f, theta}},
            {roundedGroups(p.output_width, 4) + 1, p.rows, p.heads}, {HY4_HEAD_MMA_THREADS, 1, 1});
  return true;
}

void Hy4Latent::addRotation(metal::CommandGraph &graph, metal::MetalBuffer lines, uint32_t count, uint32_t stride,
                            bool inverse, bool bfloat16, kv::Format format) {
  if (!count || stride < HY4_LATENT_WIDTH || !(inverse || bfloat16) || !kv::rotated(format))
    throw std::invalid_argument("invalid Hy4 latent rotation");
  requireBytes(lines, uint64_t{count} * stride * (bfloat16 ? sizeof(uint16_t) : sizeof(float)),
               "Hy4 rotated latents");
  // The rotated formats' one rotation (hy4_cache.metal hy4_latent_rotate).
  graph.add(std::string("hy4_latent_rotated_") + (inverse ? "unrotate" : "rotate") + (bfloat16 ? "_bf16" : "_f32"),
            {std::move(lines)}, std::array{count, stride}, {count, 1, 1}, {32, 1, 1});
}

namespace {

// A cache write's kernel for its pages' format: BF16 keys under the plain
// name, latent rows under the format's (hy4_cache.metal).
std::string cacheKernel(std::string_view name, const Hy4CacheBindings &cache) {
  return std::string(name) + (cache.format == kv::Format::BFloat16 ? "" : "_" + kernelFormat(cache.format));
}

} // namespace

void Hy4Cache::addPositions(metal::CommandGraph &graph, const Hy4CacheBindings &cache, metal::MetalBuffer positions,
                            metal::MetalBuffer counts) {
  if (cache.params.packed_rows) {
    requireBytes(cache.laneRows, uint64_t{cache.sequences} * sizeof(SplashLaneRows), "Hy4 verify lane rows");
    requireBytes(counts, uint64_t{cache.params.packed_rows} * sizeof(uint32_t), "Hy4 verify key counts");
  }
  graph.add("hy4_cache_positions", {positions, cache.laneRows ? cache.laneRows : positions, counts ? counts : positions},
            cache.params, {roundedGroups(cache.maximumRows, 32), cache.sequences, 1}, {32, 1, 1});
}

void Hy4Cache::addKeys(metal::CommandGraph &graph, const Hy4CacheBindings &cache, metal::MetalBuffer latents,
                       metal::MetalBuffer indices, metal::MetalBuffer counts) {
  graph.add(cacheKernel("hy4_cache_keys", cache), {latents, std::move(indices), std::move(counts), cache.laneRows ? cache.laneRows : latents}, cache.params,
            {cache.maximumRows, cache.sequences, 1}, {HY4_REDUCE_THREADS, 1, 1});
  graph.addresses(cache.inputs, !cache.params.window);
}

void Hy4Cache::addSelectedKeys(metal::CommandGraph &graph, const Hy4CacheBindings &cache, metal::MetalBuffer latents,
                               metal::MetalBuffer mask, uint32_t maskWords, metal::MetalBuffer indices,
                               metal::MetalBuffer counts) {
  if (cache.params.window || !maskWords || !cache.params.key_stride)
    throw std::invalid_argument("invalid Hy4 selected cache");
  graph.add(cacheKernel("hy4_cache_selected_keys", cache), {latents, std::move(mask), std::move(indices), std::move(counts), cache.laneRows ? cache.laneRows : latents},
            Hy4SelectedCacheParams{cache.params, maskWords}, {cache.maximumRows, cache.sequences, 1},
            {HY4_REDUCE_THREADS, 1, 1});
  graph.addresses(cache.inputs, true);
}

void Hy4Cache::addStore(metal::CommandGraph &graph, const Hy4CacheBindings &cache, metal::MetalBuffer latents,
                        metal::MetalBuffer retained) {
  auto params = cache.params;
  params.key_stride = bool(retained);
  graph.add(cacheKernel("hy4_cache_store", cache), {latents, retained ? retained : latents, cache.laneRows ? cache.laneRows : latents},
            params, {cache.maximumRows, cache.sequences, 1}, {HY4_KEY_WIDTH / 4, 1, 1});
  graph.addresses(cache.inputs, true);
}

void Hy4Cache::addRingUpdate(metal::CommandGraph &graph, const Hy4CacheBindings &cache, metal::MetalBuffer latents,
                             metal::MetalBuffer retained) {
  auto params = cache.params;
  params.key_stride = bool(retained);
  graph.add("hy4_cache_ring_update", {latents, retained ? retained : latents, cache.laneRows ? cache.laneRows : latents}, params,
            {cache.params.window, cache.sequences, 1}, {HY4_KEY_WIDTH / 4, 1, 1});
  graph.addresses(cache.inputs, true);
}

namespace {

// Checks that `lanes` holds a buffer of at least `bytes` for each of the
// dispatch's `count` lanes, a set of its lane table (laneTable).
std::span<const metal::MetalBuffer> checkLanes(std::span<const metal::MetalBuffer> lanes, uint32_t count,
                                               uint64_t bytes, const char *name) {
  if (lanes.size() != count || !count || count > SPLASH_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid Hy4 indexer lanes");
  for (const auto &lane : lanes) requireBytes(lane, bytes, name);
  return lanes;
}

} // namespace

void Hy4Indexer::addQuery(metal::CommandGraph &graph, const Hy4IndexBindings &bind, metal::MetalBuffer raw,
                         metal::MetalBuffer positions, metal::MetalBuffer queries) {
  const uint64_t values = uint64_t{bind.params.rows} * HY4_INDEX_HEADS * HY4_INDEX_WIDTH;
  requireBytes(raw, values * sizeof(float), "Hy4 index queries");
  requireBytes(positions, uint64_t{bind.params.rows} * sizeof(uint32_t), "Hy4 index positions");
  requireBytes(queries, values * sizeof(uint16_t), "Hy4 rotated index queries");
  graph.add("hy4_index_query", {std::move(raw), std::move(positions), std::move(queries)}, bind.params,
            {bind.params.rows, HY4_INDEX_HEADS, 1}, {HY4_INDEX_WIDTH / 2, 1, 1});
}

void Hy4Indexer::addPool(metal::CommandGraph &graph, const Hy4IndexBindings &bind, metal::MetalBuffer value,
                        metal::MetalBuffer gate, metal::MetalBuffer ape, metal::MetalBuffer norm,
                        std::span<const metal::MetalBuffer> pending, metal::MetalBuffer retained) {
  const uint64_t bytes = uint64_t{bind.params.rows} * HY4_INDEX_WIDTH * sizeof(float);
  requireBytes(value, bytes, "Hy4 index value");
  requireBytes(gate, bytes, "Hy4 index gate");
  requireBytes(ape, HY4_INDEX_GROUP * HY4_INDEX_WIDTH * sizeof(float), "Hy4 index APE");
  requireBytes(norm, HY4_INDEX_WIDTH * sizeof(float), "Hy4 index compressor norm");
  metal::BufferList bindings{value, gate, ape, norm};
  const LaneTable tables =
      laneTable({checkLanes(pending, bind.params.sequence_count, pendingBytes, "Hy4 index pending rows"),
                 checkLanes(bind.indices, bind.params.sequence_count, sizeof(SplashKvPage), "Hy4 index tables")});
  auto params = bind.params;
  params.use_lane_rows = bool(bind.laneRows);
  bindings.push_back(bind.laneRows ? bind.laneRows : value);
  params.use_retained = bool(retained);
  bindings.push_back(retained ? retained : value);
  graph.add("hy4_index_pool", std::move(bindings), params,
            {roundedGroups(bind.maximumRows + HY4_INDEX_PENDING, HY4_INDEX_GROUP), bind.params.sequence_count, 1},
            {HY4_INDEX_WIDTH, 1, 1});
  graph.addresses(tables);
}

void Hy4Indexer::addPending(metal::CommandGraph &graph, const Hy4IndexBindings &bind, metal::MetalBuffer value,
                           metal::MetalBuffer gate, std::span<const metal::MetalBuffer> pendingIn,
                           std::span<const metal::MetalBuffer> pendingOut, metal::MetalBuffer retained) {
  const uint64_t bytes = uint64_t{bind.params.rows} * HY4_INDEX_WIDTH * sizeof(float);
  requireBytes(value, bytes, "Hy4 index value");
  requireBytes(gate, bytes, "Hy4 index gate");
  if (retained) requireBytes(retained, bind.params.sequence_count * sizeof(uint32_t), "Hy4 index retained rows");
  metal::BufferList bindings{value, gate, retained ? retained : value};
  const LaneTable tables =
      laneTable({checkLanes(pendingIn, bind.params.sequence_count, pendingBytes, "Hy4 index pending input"),
                 checkLanes(pendingOut, bind.params.sequence_count, pendingBytes, "Hy4 index pending output")});
  auto params = bind.params;
  params.use_retained = bool(retained);
  params.use_lane_rows = bool(bind.laneRows);
  bindings.push_back(bind.laneRows ? bind.laneRows : value);
  graph.add("hy4_index_pending", std::move(bindings), params,
            {params.sequence_count, 1, 1}, {HY4_INDEX_WIDTH, 1, 1});
  graph.addresses(tables, true);
}

void Hy4Indexer::addScores(metal::CommandGraph &graph, const Hy4IndexBindings &bind, metal::MetalBuffer queries,
                          metal::MetalBuffer weights, metal::MetalBuffer scores, const KernelCalibration &calibration) {
  auto p = bind.params;
  p.use_lane_rows = bool(bind.laneRows);
  if (p.score_stride <= HY4_INDEX_TOP) return;
  requireBytes(queries, uint64_t{p.rows} * HY4_INDEX_HEADS * HY4_INDEX_WIDTH * sizeof(uint16_t), "Hy4 index queries");
  requireBytes(weights, uint64_t{p.rows} * HY4_INDEX_HEADS * sizeof(float), "Hy4 index weights");
  requireBytes(scores, uint64_t{p.rows} * p.score_stride * sizeof(float), "Hy4 index scores");
  metal::BufferList bindings{queries, weights};
  const LaneTable tables = laneTable({checkLanes(bind.indices, p.sequence_count, sizeof(SplashKvPage), "Hy4 index tables")});
  bindings.push_back(scores);
  bindings.push_back(bind.laneRows ? bind.laneRows : scores);
  const bool mma =
      selectHy4IndexScore(bind.maximumRows, (calibration.matmulLanes == MatmulLanes::Quads)) == Hy4IndexScoreTile::Mma;
  graph.add(mma ? "hy4_index_score_mma" : "hy4_index_score_decode", std::move(bindings), p,
            {roundedGroups(p.score_stride, mma ? HY4_INDEX_MMA_GROUPS : HY4_INDEX_DECODE_GROUPS),
             roundedGroups(bind.maximumRows, mma ? HY4_INDEX_MMA_ROWS : 1), p.sequence_count},
            {HY4_INDEX_MMA_THREADS, 1, 1});
  graph.addresses(tables);
}

void Hy4Indexer::addSelect(metal::CommandGraph &graph, const Hy4IndexBindings &bind, metal::MetalBuffer scores,
                          metal::MetalBuffer mask) {
  auto p = bind.params;
  p.use_lane_rows = bool(bind.laneRows);
  requireBytes(scores, uint64_t{p.rows} * p.score_stride * sizeof(float), "Hy4 index scores");
  requireBytes(mask, uint64_t{p.rows} * p.mask_words * sizeof(uint32_t), "Hy4 selection bitmap");
  graph.add("hy4_index_select", {scores, std::move(mask), bind.laneRows ? bind.laneRows : scores}, p,
            {bind.maximumRows, p.sequence_count, 1}, {BLOCK_INDEXER_SELECT_THREADS, 1, 1});
}

} // namespace splash::ops

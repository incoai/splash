#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/Hy4Indexer.h"
#include "ops/KernelCalibration.hpp"
#include "ops/Normalization.hpp"
#include "ops/PagedKv.hpp"

namespace splash::ops {

struct HyperMixShape final {
  uint32_t hidden;
  float normEpsilon, mixEpsilon, postMagnitude;
};

struct Hy4HyperConnection final {
  // Four (head) or eight FP32 mix coefficients per row, from four residual
  // streams. Also emits the weighted sum to be normalized by the caller.
  static void addRead(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer fn,
                      metal::MetalBuffer scale, metal::MetalBuffer base, metal::MetalBuffer mixes,
                      metal::MetalBuffer read, HyperMixShape shape, uint32_t rows, bool head = false);
  // addRead and then the read's RMS norm into `normalized` (bf16), the read
  // staged on chip: the same coefficients and normalized row bit for bit.
  static void addReadNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer fn,
                          metal::MetalBuffer scale, metal::MetalBuffer base, metal::MetalBuffer mixes,
                          const NormWeights &norm, metal::MetalBuffer normalized, HyperMixShape shape,
                          uint32_t rows, bool head = false);
  // The bf16 branch's RMS norm (fp32) and then addWrite of it, in one pass:
  // the same streams bit for bit.
  static void addNormWrite(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                           const NormWeights &norm, float epsilon, metal::MetalBuffer mixes,
                           metal::MetalBuffer output, uint32_t hidden, uint32_t rows);
  // One independent residual add per stream, weighted by its write mix.
  static void addWrite(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                       metal::MetalBuffer mixes, metal::MetalBuffer output, uint32_t hidden, uint32_t rows);
};

struct Hy4MtpOps final {
  static void addInput(metal::CommandGraph &graph, metal::MetalBuffer embedding, const NormWeights &embeddingNorm,
                       metal::MetalBuffer hidden, const NormWeights &hiddenNorm, metal::MetalBuffer output,
                       uint32_t width, uint32_t rows, float epsilon);
  static void addCommitHidden(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer previous,
                              metal::MetalBuffer next, metal::MetalBuffer laneRows, metal::MetalBuffer retained,
                              metal::MetalBuffer input, uint32_t width, uint32_t rows, uint32_t lane);
  static void addTreeToken(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer tree,
                           uint32_t lane, uint32_t row);
  static void addResidual(metal::CommandGraph &graph, metal::MetalBuffer branch, const NormWeights &norm,
                          metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t width,
                          uint32_t rows, float epsilon, bool bfloat16Residual = false);
};

// The DFly2 drafter's kernels (kernels/shared/hy4_dfly.metal); `p` carries
// the block's lanes and rows, and per call what the comment names.
struct Hy4DflyOps final {
  // tokens/positions (uint32 [rows]) of the slot-major block of each lane's
  // anchor (uint32 [lanes]) and mask tokens, at p.positions[lane] + slot.
  static void addBlock(metal::CommandGraph &graph, metal::MetalBuffer anchors, metal::MetalBuffer tokens,
                       metal::MetalBuffer positions, const Hy4DflyParams &p);
  // x (fp32 [rows][width]) = embedding (bf16), each slot s below
  // p.fusion_slots adding gate row s (fp32 [slots][width]) times its lane's
  // fused anchor (bf16 [lanes][width]).
  static void addFuse(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer fused,
                      metal::MetalBuffer gate, metal::MetalBuffer x, const Hy4DflyParams &p);
  // `rows` key lists of a step (uint32 [rows][p.source_stride], counts
  // [rows]) kept at stride p.top_k, positions alone.
  static void addStepKeys(metal::CommandGraph &graph, metal::MetalBuffer keys, metal::MetalBuffer counts,
                          metal::MetalBuffer kept, metal::MetalBuffer keptCounts, uint32_t rows,
                          const Hy4DflyParams &p);
  // Each of p.lanes lanes' kept list of every layer at its last retained row
  // into its state lane's (p.state_lanes).
  static void addKeep(metal::CommandGraph &graph, metal::MetalBuffer kept, metal::MetalBuffer keptCounts,
                      metal::MetalBuffer laneRows, metal::MetalBuffer retained, metal::MetalBuffer laneKeys,
                      metal::MetalBuffer laneCounts, const Hy4DflyParams &p);
  // The block's key lists of layer p.layer (uint32 [rows][p.key_stride]).
  static void addKeys(metal::CommandGraph &graph, metal::MetalBuffer laneKeys, metal::MetalBuffer laneCounts,
                      metal::MetalBuffer keys, metal::MetalBuffer counts, const Hy4DflyParams &p);
  // x (fp32 [rows][width]) += branch (bf16 [rows][width]).
  static void addAdd(metal::CommandGraph &graph, metal::MetalBuffer x, metal::MetalBuffer branch,
                     const Hy4DflyParams &p);
  // out (bf16 [lanes][width]) = block slot p.slot + delta (bf16 [lanes][width]).
  static void addCorrect(metal::CommandGraph &graph, metal::MetalBuffer block, metal::MetalBuffer delta,
                         metal::MetalBuffer out, const Hy4DflyParams &p);
  // logits (fp32 [lanes][p.vocabulary]) += p.scale * out (bf16
  // [p.vocabulary][p.rank]) . low (bf16 [lanes][p.rank]): DFly2.1's logit
  // correction.
  static void addLogits(metal::CommandGraph &graph, metal::MetalBuffer out, metal::MetalBuffer low,
                        metal::MetalBuffer logits, const Hy4DflyParams &p);
};

struct Hy4Latent final {
  // Raw FP32 [rows][576] into BF16 [rows][512 normalized | 64 rotated].
  static void addKv(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer norm,
                    metal::MetalBuffer output, uint32_t rows, uint32_t first, float epsilon, float theta,
                    metal::MetalBuffer positions = {}, bool bfloat16Input = false);
  // Rotate the last 64 columns of each original query into the same tail
  // of every absorbed query, leaving its already projected prefix alone.
  static void addQueryRope(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer output,
                           uint32_t rows, uint32_t heads, uint32_t queryWidth, uint32_t first, float theta,
                           metal::MetalBuffer positions = {}, bool bfloat16Input = false);
  // One projection over all rows and all heads. BF16-rounded activations
  // and BF16 weights, FP32 accumulation. Strides are per head, allowing
  // the k_b projection to leave the RoPE tail for addQueryRope. The tile
  // follows the device's `calibration` (selectPerHeadProjection). A prompt
  // chunk's rows (`prefill`) of at least a prefill tile's take that tile, as
  // do any rows past the most a decode step holds.
  static void addPerHead(metal::CommandGraph &graph, metal::MetalBuffer input, const QuantizedSegment &weight,
                         metal::MetalBuffer output, FloatOutput destination, Hy4PerHeadParams shape,
                         const KernelCalibration &calibration, metal::MetalBuffer gate = {}, bool prefill = false);
  // Normalization::addRmsWithEpsilon of the query's bf16 rank rows into bf16
  // and addKv of the bf16 KV rows, in one dispatch, bit for bit the two.
  static void addQueryNormKv(metal::CommandGraph &graph, metal::MetalBuffer query, const NormWeights &queryNorm,
                             metal::MetalBuffer queryOut, uint32_t queryWidth, metal::MetalBuffer kv,
                             metal::MetalBuffer kvNorm, metal::MetalBuffer latents, uint32_t rows, float epsilon,
                             float theta, metal::MetalBuffer positions);
  // addPerHead of k_b into bf16 and then addQueryRope of the same input into
  // the same output, in one dispatch, bit for bit the two, where addPerHead
  // runs its dot tile (decode rows); otherwise it adds nothing and returns
  // false.
  static bool addPerHeadRope(metal::CommandGraph &graph, metal::MetalBuffer input, const QuantizedSegment &weight,
                             metal::MetalBuffer output, Hy4PerHeadParams shape, uint32_t heads, uint32_t queryWidth,
                             float theta, metal::MetalBuffer positions, const KernelCalibration &calibration);
  // The first HY4_LATENT_WIDTH values of each of `count` lines of `stride`
  // values rotated as `format`, a rotated format (kv::rotated), rotates its
  // rows (kernels/common/kv_latent.h): bf16 lines, the absorbed queries and
  // DFly2's step latents, before a latent attention over its pages; with
  // `inverse`, rotated back, its output, bf16 or fp32, after.
  static void addRotation(metal::CommandGraph &graph, metal::MetalBuffer lines, uint32_t count, uint32_t stride,
                          bool inverse, bool bfloat16, kv::Format format);
};

struct Hy4CacheBindings final {
  Hy4CacheParams params{};
  // The format of the pages the writes fill (kv::Layout::format): bf16
  // keys, or latent rows (kv::Layout::latentRows); a window's rings are bf16.
  kv::Format format = kv::Format::BFloat16;
  uint32_t sequences = 0;
  uint32_t maximumRows = 0;
  // Paging: one page table per sequence. Windowing: all input rings, then
  // all output rings, in sequence order. Only the update uses the output.
  std::shared_ptr<const std::vector<metal::MetalBuffer>> inputs;
  metal::MetalBuffer laneRows{};
};

struct Hy4Cache final {
  static void addPositions(metal::CommandGraph &graph, const Hy4CacheBindings &cache,
                           metal::MetalBuffer positions, metal::MetalBuffer counts = {});
  static void addKeys(metal::CommandGraph &graph, const Hy4CacheBindings &cache, metal::MetalBuffer latents,
                      metal::MetalBuffer indices, metal::MetalBuffer counts);
  static void addSelectedKeys(metal::CommandGraph &graph, const Hy4CacheBindings &cache, metal::MetalBuffer latents,
                             metal::MetalBuffer mask, uint32_t maskWords, metal::MetalBuffer indices,
                             metal::MetalBuffer counts);
  static void addStore(metal::CommandGraph &graph, const Hy4CacheBindings &cache, metal::MetalBuffer latents,
                       metal::MetalBuffer retained = {});
  static void addRingUpdate(metal::CommandGraph &graph, const Hy4CacheBindings &cache, metal::MetalBuffer latents,
                            metal::MetalBuffer retained = {});
};

// One tile's packed rows, cache geometry and index tables. Indices in the
// table carry the backing extents for residency, as in BlockIndexer.
struct Hy4IndexBindings final {
  Hy4IndexerParams params{};
  uint32_t maximumRows = 0;
  std::span<const metal::MetalBuffer> indices;
  metal::MetalBuffer laneRows{};
};

struct Hy4Indexer final {
  static constexpr uint32_t pendingBytes = HY4_INDEX_PENDING * 2 * HY4_INDEX_WIDTH * sizeof(uint16_t);
  static void addQuery(metal::CommandGraph &graph, const Hy4IndexBindings &bind, metal::MetalBuffer raw,
                       metal::MetalBuffer positions, metal::MetalBuffer queries);
  static void addPool(metal::CommandGraph &graph, const Hy4IndexBindings &bind, metal::MetalBuffer value,
                      metal::MetalBuffer gate, metal::MetalBuffer ape, metal::MetalBuffer norm,
                      std::span<const metal::MetalBuffer> pending, metal::MetalBuffer retained = {});
  static void addPending(metal::CommandGraph &graph, const Hy4IndexBindings &bind, metal::MetalBuffer value,
                         metal::MetalBuffer gate, std::span<const metal::MetalBuffer> pendingIn,
                         std::span<const metal::MetalBuffer> pendingOut, metal::MetalBuffer retained = {});
  // The tile follows the device's `calibration` (selectHy4IndexScore).
  static void addScores(metal::CommandGraph &graph, const Hy4IndexBindings &bind, metal::MetalBuffer queries,
                        metal::MetalBuffer weights, metal::MetalBuffer scores, const KernelCalibration &calibration);
  static void addSelect(metal::CommandGraph &graph, const Hy4IndexBindings &bind, metal::MetalBuffer scores,
                        metal::MetalBuffer mask);
};

} // namespace splash::ops

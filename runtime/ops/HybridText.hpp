#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/LatentExperts.h"
#include "ops/DeltaProduct.hpp"
#include "ops/DenseLinear.hpp"
#include "ops/SparseKv.hpp"

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace splash::ops {

struct AttentionLane final {
  uint32_t rowOffset = 0;
  uint32_t rows = 0;
  uint32_t position = 0;
  metal::MetalBuffer pages;
};

struct TextMatrix final {
  metal::MetalBuffer values;
  uint32_t outputs, inputs;
  // Optional symmetric block-32 Q8_0 scales [outputs, inputs/32]; when
  // set, `values` stores int8 codes [outputs, inputs] instead of BF16 weights.
  // Scales are BF16 by default, or native GGML FP16 when `fp16Scales` is set.
  metal::MetalBuffer scales{};
  bool fp16Scales = false;
  // "q4k" or "q5k" when `values` holds a GGUF's native rows of that type.
  const char *trunkFormat = nullptr;
  // A matrix kept in parts of their own formats has its rows in `parts` and no
  // values: each part writes its outputs from column `first` of a result whose
  // rows lie `stride` values apart.
  uint32_t first = 0, stride = 0;
  std::vector<TextMatrix> parts{};
  // An output keep-list: the matrix holds `outputs` rows of a head of
  // `vocabulary` tokens. `tokenRows` (U32, one a token) is each token's row,
  // ~0 without one; `rowTokens` (U32, one a row) each row's token. project()
  // writes its fp32 rows to `kept` and spreads them over the vocabulary's;
  // proposeProxy() gives token ids.
  metal::MetalBuffer tokenRows{}, rowTokens{}, kept{};
  uint32_t vocabulary = 0;
  [[nodiscard]] bool isQ8() const noexcept { return static_cast<bool>(scales); }
  [[nodiscard]] bool isRows() const noexcept { return trunkFormat != nullptr; }
  [[nodiscard]] uint64_t trunkRowBytes() const noexcept {
    return uint64_t{inputs / 256u} * (trunkFormat[1] == '4' ? 144u : 176u);
  }
};

struct DraftHeadMatrix final {
  metal::MetalBuffer codes, scales;
  uint32_t outputs, inputs;
};

struct ProxyDraftHead final {
  metal::MetalBuffer codes, scales, dv2v;
  uint32_t capacityRows = 0;
  uint32_t activeRows = 0;
};

struct WideReader final {
  metal::MetalBuffer read, norm;
};

struct WideWriter final {
  metal::MetalBuffer write, retention;
};

struct ExpertMatrix final {
  metal::MetalBuffer codes, scales;
};

struct LatentInt8 final {
  metal::MetalBuffer expandBase, contractBase, corrections, blocks;
};

// One matrix of a streamed layer's experts: its kernels' format suffix (empty
// for MXFP4) and its place in the layer's slots.
struct LatentMatrixSlot final {
  std::string suffix;
  LatentSlotParams at{};
};
struct LatentExpertSlots final {
  LatentMatrixSlot expand, contract;
};

// Streamed routed expert store interface (implemented by
// model::LatentExpertStore). Keeps runtime/ops free of model dependencies.
class LatentExpertStream {
public:
  virtual ~LatentExpertStream() = default;
  virtual void addLoad(metal::CommandGraph &graph, uint32_t layer, uint32_t rows, bool isPrefill,
                       const metal::MetalBuffer &routes, const metal::MetalBuffer &tileDescs,
                       const std::function<void()> &beside = {}, bool groupContinue = false, uint32_t groupRows = 0,
                       const metal::MetalBuffer &nextRoutes = {}) const = 0;
  // A decode step's load in two host steps. The first finds the resident
  // experts and starts the reads of the others, while the GPU runs `mixer`;
  // the second waits for the reads, while it runs `resident`, the experts of
  // presentTable. Those of lateTable are left to run after it: lateTiles holds
  // their tiles alone, as latent_group writes a step's, and none when no expert
  // was absent. A step of one row has tiles of one row, its route's place.
  // False, with nothing added, where the store loads in one step only.
  [[nodiscard]] virtual bool addSplitLoad(metal::CommandGraph &, uint32_t /*layer*/, uint32_t /*rows*/,
                                          const metal::MetalBuffer & /*routes*/,
                                          const metal::MetalBuffer & /*tileDescs*/,
                                          const metal::MetalBuffer & /*nextRoutes*/,
                                          const std::function<void()> & /*mixer*/,
                                          const std::function<void()> & /*resident*/) const {
    return false;
  }
  [[nodiscard]] virtual metal::MetalBuffer presentTable(uint32_t) const { return {}; }
  [[nodiscard]] virtual metal::MetalBuffer lateTable(uint32_t) const { return {}; }
  [[nodiscard]] virtual metal::MetalBuffer lateTiles(uint32_t) const { return {}; }
  [[nodiscard]] virtual metal::MetalBuffer slotTable(uint32_t layer) const = 0;
  [[nodiscard]] virtual const LatentExpertSlots &expertSlots(uint32_t layer) const = 0;
  [[nodiscard]] virtual std::shared_ptr<const std::vector<metal::MetalBuffer>> liveChunks() const = 0;
};

struct LatentWeights final {
  TextMatrix gate, down, up;
  metal::MetalBuffer bias, norm;
  ExpertMatrix expand, contract;
  TextMatrix gateDown{};
  const LatentExpertStream *stream = nullptr;
  uint32_t streamLayer = 0;
  std::shared_ptr<const LatentInt8> int8{};
};

struct SparseWeights final {
  TextMatrix q, k, v, out;
  TextMatrix indexQ, indexK, heads;
  metal::MetalBuffer normQ, biasQ, normK, biasK;
  TextMatrix kvIndexK{}, qHeads{};
};

struct PredictionWeights final {
  metal::MetalBuffer normE, normH;
  TextMatrix projection;
  metal::MetalBuffer attentionNorm, shortcutNorm, ffnNorm, outputNorm;
  SparseWeights attention;
  TextMatrix up, down;
  LatentWeights routed;
};

enum class SparsePass { Target, Prediction, PredictionCache };

enum class TextEpilogue { None, Relu2, Add };

struct SparseHistory final {
  static constexpr uint32_t indexScaleBytes(bool int8) noexcept { return int8 ? 2u : 1u; }

  metal::MetalBuffer keys, keyScales;
  metal::MetalBuffer values, valueScales;
  // One 128-byte vector and either a UE8M0 (FP8) or FP16 (INT8) scale per token.
  metal::MetalBuffer index, indexScales;
  // Of the keys and values; BF16 leaves their scales empty.
  SparseKv kv = SparseKv::Fp8;
  // Four more bits a value for the INT4 pages whose table entries name a slot here; empty where none do.
  metal::MetalBuffer fineKeys = {}, fineValues = {};
  // How often each page's keys were chosen, a count a page of the pool; empty where nobody asks.
  metal::MetalBuffer chosen = {};
};

// Scratch belongs to one command at a time. Each layer consumes the preceding
// layer's residuals in place. The routed path's input survives the mixer.
class HybridText final {
public:
  // `routes`: the experts a token takes, the best of the model's order, up to
  // its own LATENT_ROUTES, which sizes the scratch whatever is served.
  HybridText(metal::MetalBackend &backend, uint32_t rows, uint32_t context, uint32_t routes = LATENT_ROUTES,
             bool int8Activations = false);
  [[nodiscard]] bool int8Activations() const noexcept { return int8Activations_; }
  [[nodiscard]] std::span<const metal::MetalBuffer> scratchBuffers() const noexcept { return scratch_; }
  void initializeConstants() const noexcept;
  void embed(metal::CommandGraph &graph, const metal::MetalBuffer &tokens, const metal::MetalBuffer &table,
             uint32_t rows) const;
  void embed(metal::CommandGraph &graph, const metal::MetalBuffer &tokens, const TextMatrix &table,
             uint32_t rows) const;
  // BF16 rows of a table in Q8_0 or in native GGUF rows.
  void embedRows(metal::CommandGraph &graph, const metal::MetalBuffer &tokens, const TextMatrix &table,
                 const metal::MetalBuffer &out, uint32_t rows) const;
  void read(metal::CommandGraph &graph, const WideReader &reader, const metal::MetalBuffer &out, uint32_t rows) const;
  void readPair(metal::CommandGraph &graph, const WideReader &readerA, const metal::MetalBuffer &outA,
                const WideReader &readerB, const metal::MetalBuffer &outB, uint32_t rows) const;
  void write(metal::CommandGraph &graph, const WideWriter &writer, uint32_t rows) const;
  void writeRead(metal::CommandGraph &graph, const WideWriter &writer, const WideReader &reader,
                 const metal::MetalBuffer &out, uint32_t rows) const;
  void writeReadPair(metal::CommandGraph &graph, const WideWriter &writer, const WideReader &readerA,
                     const metal::MetalBuffer &outA, const WideReader &readerB, const metal::MetalBuffer &outB,
                     uint32_t rows) const;
  void project(metal::CommandGraph &graph, const TextMatrix &matrix, const metal::MetalBuffer &input,
               const metal::MetalBuffer &out, uint32_t rows, bool floatOutput = false,
               TextEpilogue epilogue = TextEpilogue::None) const;
  void projectSplitF32Bf16(metal::CommandGraph &graph, const TextMatrix &matrix, const metal::MetalBuffer &input,
                           const metal::MetalBuffer &outF32, const metal::MetalBuffer &outBf16, uint32_t out0,
                           uint32_t out1, uint32_t rows) const;
  void projectSplit2(metal::CommandGraph &graph, const TextMatrix &matrix, const metal::MetalBuffer &input,
                     const metal::MetalBuffer &out0Buf, const metal::MetalBuffer &out1Buf, uint32_t out0,
                     uint32_t out1, uint32_t rows) const;
  void projectSplit3(metal::CommandGraph &graph, const TextMatrix &matrix, const metal::MetalBuffer &input,
                     const metal::MetalBuffer &out0Buf, const metal::MetalBuffer &out1Buf,
                     const metal::MetalBuffer &out2Buf, uint32_t out0, uint32_t out1, uint32_t out2,
                     uint32_t rows) const;
  void dense(metal::CommandGraph &graph, const TextMatrix &up, const TextMatrix &down, uint32_t rows) const;
  void routedPrepare(metal::CommandGraph &graph, const LatentWeights &weights, uint32_t rows,
                     bool isPrefill = false) const;
  // `int8`: routedExecute left the experts' FP32 output (LatentWeights::int8).
  void routedCombine(metal::CommandGraph &graph, const LatentWeights &w, uint32_t rows, bool int8 = false) const;
  // Without `combine` the experts' output waits in its buffer for
  // routedCombine, past the mixer (ops/AneDelta.hpp), which takes no int8 weights.
  void routedExecute(metal::CommandGraph &graph, const LatentWeights &weights, uint32_t rows, bool isPrefill = false,
                     bool combine = true) const;
  // Trades the experts' output buffer for `other`, and back again.
  void swapExpertOut(metal::MetalBuffer &other) noexcept { std::swap(expertOut_, other); }
  void routed(metal::CommandGraph &graph, const LatentWeights &weights, uint32_t rows, bool isPrefill = false) const;
  [[nodiscard]] const metal::MetalBuffer &routesBuffer() const noexcept { return routes_; }
  // The routes the next expert layer would take from the residual as it is
  // now, a layer early: a guess its store reads ahead on, which changes no
  // result. Up to kForeseenRows rows.
  static constexpr uint32_t kForeseenRows = 8;
  // The routed experts of one decode step of up to kForeseenRows rows, loaded
  // in two steps around `mixer` (LatentExpertStream::addSplitLoad); false
  // where the store does not.
  [[nodiscard]] bool routedSplit(metal::CommandGraph &graph, const LatentWeights &w, uint32_t rows,
                                 const metal::MetalBuffer &nextRoutes, const std::function<void()> &mixer) const;
  void foresee(metal::CommandGraph &graph, const WideReader &reader, const LatentWeights &next, uint32_t rows) const;
  [[nodiscard]] const metal::MetalBuffer &foreseenRoutes() const noexcept { return foreseenRoutes_; }
  [[nodiscard]] const metal::MetalBuffer &tileDescsBuffer() const noexcept { return tileDescs_; }
  void attention(metal::CommandGraph &graph, const SparseWeights &weights, const SparseHistory &cache,
                 uint32_t offset, uint32_t rows, SparsePass pass = SparsePass::Target) const;
  void attention(metal::CommandGraph &graph, const SparseWeights &weights, const SparseHistory &cache,
                 std::span<const AttentionLane> lanes, SparsePass pass = SparsePass::Target) const;
  void predict(metal::CommandGraph &graph, const PredictionWeights &weights, const SparseHistory &cache,
               const metal::MetalBuffer &ids, const metal::MetalBuffer &embedding, const metal::MetalBuffer &hidden,
               uint32_t offset, uint32_t rows, bool cacheOnly) const;
  void predict(metal::CommandGraph &graph, const PredictionWeights &weights, const SparseHistory &cache,
               const metal::MetalBuffer &ids, const metal::MetalBuffer &embedding, const metal::MetalBuffer &hidden,
               std::span<const AttentionLane> lanes, bool cacheOnly) const;
  void predict(metal::CommandGraph &graph, const PredictionWeights &weights, const SparseHistory &cache,
               const metal::MetalBuffer &ids, const TextMatrix &embedding, const metal::MetalBuffer &hidden,
               std::span<const AttentionLane> lanes, bool cacheOnly) const;
  void propose(metal::CommandGraph &graph, const DraftHeadMatrix &head, const metal::MetalBuffer &id,
               uint32_t allowMask = TEXT_ALLOW_ALL, float invTemperature = 0.0f, uint64_t seed = 0,
               const metal::MetalBuffer &draftLogits = {}) const;
  void proposeBatch(metal::CommandGraph &graph, const DraftHeadMatrix &head, const metal::MetalBuffer &idsOut,
                    const metal::MetalBuffer &rowParams, uint32_t rows,
                    const metal::MetalBuffer &draftLogits = {}) const;
  void packProxyRows(metal::CommandGraph &graph, const TextMatrix &head, const ProxyDraftHead &proxy,
                     const metal::MetalBuffer &pairs, uint32_t count, bool sequential = false,
                     uint32_t baseRow = 0) const;
  void proposeProxy(metal::CommandGraph &graph, const TextMatrix &head, const ProxyDraftHead &proxy,
                    const metal::MetalBuffer &input, const metal::MetalBuffer &rowParams,
                    const metal::MetalBuffer &idsOut, const metal::MetalBuffer &sampleDist, uint32_t rows) const;
  // The last proposeProxy's candidates, of a kept head of K rows, as rows of logits over the vocabulary.
  void screenLogits(metal::CommandGraph &graph, const TextMatrix &head, const metal::MetalBuffer &logits,
                    uint32_t rows) const;
  void projectArgmax(metal::CommandGraph &graph, const TextMatrix &head, const metal::MetalBuffer &input,
                     const metal::MetalBuffer &idsOut, uint32_t rows, uint32_t allowMask,
                     std::span<const uint32_t> rowMasks = {}) const;
  void logitsArgmax(metal::CommandGraph &graph, const metal::MetalBuffer &logits, const metal::MetalBuffer &rowMasks,
                    const metal::MetalBuffer &idsOut, uint32_t rows, uint32_t outputs) const;
  void filterLogits(metal::CommandGraph &graph, const metal::MetalBuffer &logits,
                    const metal::MetalBuffer &filterRows, const metal::MetalBuffer &summaries,
                    const metal::MetalBuffer &tgSums, const metal::MetalBuffer &candidates, uint32_t rows,
                    uint32_t outputs) const;
  void packVerifyIds(metal::CommandGraph &graph, const metal::MetalBuffer &anchorIds,
                     const metal::MetalBuffer &draftIds, const metal::MetalBuffer &meta,
                     const metal::MetalBuffer &targetIds, uint32_t lanes) const;
  void packDFlashVerifyIds(metal::CommandGraph &graph, const metal::MetalBuffer &treeTokens,
                           const metal::MetalBuffer &treeSizes, const metal::MetalBuffer &meta,
                           const metal::MetalBuffer &targetIds, uint32_t lanes) const;
  void packMtpCacheRows(metal::CommandGraph &graph, const metal::MetalBuffer &targetIds,
                        const metal::MetalBuffer &batchReadout, const metal::MetalBuffer &prevReadouts,
                        const metal::MetalBuffer &meta, const metal::MetalBuffer &mtpTokens,
                        const metal::MetalBuffer &mtpHidden, uint32_t maxCount, uint32_t lanes) const;
  void gatherRows(metal::CommandGraph &graph, const metal::MetalBuffer &src, const metal::MetalBuffer &indices,
                  const metal::MetalBuffer &dst, uint32_t count) const;

  metal::MetalBuffer prediction;

  metal::MetalBuffer streams, input, shortcut, update, pages;
  DeltaProductBuffers delta;

private:
  // Gives the last dispatch, a kernel over routes, the count served.
  void overRoutes(metal::CommandGraph &graph) const { graph.specialize({{LATENT_CONSTANT_ROUTES, served_}}); }

  metal::MetalBackend &backend_;
  DenseLinear linear_;
  uint32_t capacity_, context_, served_;
  bool int8Activations_;
  metal::MetalBuffer zeros_, expanded_, latent_, logits_, routes_, grouped_, tileDescs_, groupedLatent_, scales_,
      expertHidden_, expertOut_, routedOut_, unpacked_;
  metal::MetalBuffer foreseenInput_, foreseenLogits_, foreseenRoutes_, foreseenScales_;
  // 0, 1, 2...: the grouped routes of a step of one row.
  metal::MetalBuffer oneRowRoutes_;
  metal::MetalBuffer queries_, keys_, values_, indexQ_, indexK_, indexHeads_, scores_, positions_;
  metal::MetalBuffer selectScratch_, mqaPartials_, mqaMeta_;
  metal::MetalBuffer proxyXHalf_, proxyXBias_, proxyCandVal_, proxyCandRow_, proxyExact_;
  std::vector<metal::MetalBuffer> scratch_;
};

} // namespace splash::ops

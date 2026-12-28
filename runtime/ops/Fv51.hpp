#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Linear.hpp"
#include "ops/MessageGate.hpp"
#include "ops/MoE.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace splash::ops {

struct Fv51EmbedWeights final {
  metal::MetalBuffer tierOfTok;
  metal::MetalBuffer rowOfTok;
  metal::MetalBuffer q4Q;
  metal::MetalBuffer q4Sc;
  metal::MetalBuffer q3Q;
  metal::MetalBuffer q3Sc;
  metal::MetalBuffer tailP;
  metal::MetalBuffer tailAl;
  metal::MetalBuffer t0W;
  metal::MetalBuffer sg;
  metal::MetalBuffer q9;
  uint32_t vocabSize = 200058;
  uint32_t tailR = 7;
};

struct Fv51HeadWeights final {
  metal::MetalBuffer sg;
  metal::MetalBuffer q9;
  metal::MetalBuffer t0W;
  metal::MetalBuffer t1Pay;
  metal::MetalBuffer t1Sc;
  metal::MetalBuffer t2Pay;
  metal::MetalBuffer t2Sc;
  metal::MetalBuffer t3Pay;
  metal::MetalBuffer t3Al;
  metal::MetalBuffer invPerm;
  uint32_t n4 = 32768;
  uint32_t n3 = 65536;
  uint32_t nt = 101696;
  uint32_t n0 = 58;
};

struct Fv51LayerWeights final {
  metal::MetalBuffer sgAttnIn;
  metal::MetalBuffer qAttnIn;
  metal::MetalBuffer sgOIn;
  metal::MetalBuffer qOIn;
  metal::MetalBuffer sgGu;
  metal::MetalBuffer qGu;
  metal::MetalBuffer sgDn;
  metal::MetalBuffer qDn;

  metal::MetalBuffer qPay, qSc;
  metal::MetalBuffer kPay, kSc;
  metal::MetalBuffer vPay, vSc;
  metal::MetalBuffer oPay, oSc;
  metal::MetalBuffer ogPay, ogSc;
  metal::MetalBuffer relPay, relSc;
  uint32_t kBits = 4;
  uint32_t vBits = 4;

  // Optional rank-32 EoRA adapters (loop layers L06..L17).
  metal::MetalBuffer qEoraA, qEoraB;
  metal::MetalBuffer oEoraA, oEoraB;
  // Unquantized fp32 sink projection [24, 2304].
  QuantizedSegment sinkSegment;

  metal::MetalBuffer moeGuPay, moeGuAl;
  metal::MetalBuffer moeDnPay, moeDnAl;
  metal::MetalBuffer moeMeta;
};

struct Fv51InklingWeights final {
  metal::MetalBuffer vocabLutI8;
  metal::MetalBuffer vocabCb128k;
  metal::MetalBuffer expCb128k;
  Fv51EmbedWeights embed;
  Fv51HeadWeights head;
  std::vector<Fv51LayerWeights> layers;
};

struct Fv51Scratch final {
  metal::MetalBuffer xRot;            // half[maxRows * 3 * 3072]
  metal::MetalBuffer sortedXRot;      // half[(maxRows * 8 + 128) * 2304]
  metal::MetalBuffer eoraT;           // float[maxRows * 32]
  metal::MetalBuffer moeGu;           // float[maxRows * 8 * 2304]
  metal::MetalBuffer moeDnRot;        // half[(maxRows * 8 + 128) * 1152]
  metal::MetalBuffer moeTiles;        // uint4[4 + maxRows * 8 * 4]
  metal::MetalBuffer moeSortedRoutes; // uint32_t[maxRows * 8]
  metal::MetalBuffer routerCounter;   // atomic uint[4] (zero-init, self-resetting)
  uint32_t maxRows = 0;

  [[nodiscard]] static uint64_t requiredBytes(uint32_t maxRows) noexcept;
  [[nodiscard]] static Fv51Scratch allocate(metal::MetalBackend &backend, uint32_t maxRows);
  // Allocates only the R51 rotation buffer needed by Fv51::addHead (used by DFlashDraft).
  [[nodiscard]] static Fv51Scratch allocateHeadOnly(metal::MetalBackend &backend, uint32_t maxRows);
  [[nodiscard]] uint64_t allocatedBytes() const noexcept;
  [[nodiscard]] std::vector<metal::MetalBuffer> buffers() const;
};

struct Fv51 final {
  static void addEmbedding(metal::CommandGraph &graph, const Fv51InklingWeights &weights,
                           metal::MetalBuffer tokens, metal::MetalBuffer outHidden, uint32_t rows);

  static void addAttentionQkv(metal::CommandGraph &graph, const Fv51LayerWeights &layer,
                              const std::array<metal::MetalBuffer, 3> &inputs, metal::MetalBuffer fullPacked,
                              uint32_t fullPackedStride, metal::MetalBuffer keys, metal::MetalBuffer values,
                              const QuantizedSegment &sinkSegment, uint32_t rows, const Fv51Scratch &scratch);

  static void addAttentionOutput(metal::CommandGraph &graph, const Fv51LayerWeights &layer,
                                 metal::MetalBuffer attnHidden, metal::MetalBuffer attnOutput, uint32_t rows,
                                 const Fv51Scratch &scratch);

  static void addMoeRouting(metal::CommandGraph &graph, const Fv51LayerWeights &layer, const MoeBuffers &buffers,
                            const BlockMoeWeights &moeWeights, uint32_t rows, const Fv51Scratch &scratch);

  static void addMoeExperts(metal::CommandGraph &graph, const Fv51InklingWeights &weights,
                            const Fv51LayerWeights &layer, const MoeBuffers &buffers, uint32_t rows,
                            const Fv51Scratch &scratch);

  static void addMessageGates(metal::CommandGraph &graph, const MessageGateBuffers &buffers,
                              std::span<const MessageGateInput> gates, uint32_t hidden);

  static void addHead(metal::CommandGraph &graph, const Fv51InklingWeights &weights, metal::MetalBuffer hidden,
                      metal::MetalBuffer logits, uint32_t vocabStride, uint32_t rows, const Fv51Scratch &scratch,
                      bool includeTail = true);
};

} // namespace splash::ops

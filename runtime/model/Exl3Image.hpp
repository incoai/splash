#pragma once

#include "metal/abi/Exl3.h"
#include "model/GgufImageLayout.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace splash::model {

class SafetensorsCheckpoint;
struct SourceTensor;

// Image-only tags ("EXL3" and "EX3E").
// EXL3 descriptor layout words: p0 = rate halfwords n, p1 = expert count, metaBytes = codebook (Exl3Mul1/Exl3Mcg),
// metaGroups = EXL3_OUTPUT_BLOCK (128).
// EX3E descriptor layout words: p0 = kBits (1..8), p1 = rowWords, metaBytes = groups, metaGroups = EXL3_EMBED_GROUP.
inline constexpr uint32_t kExl3ImageType = 0x334c5845;
inline constexpr uint32_t kExl3EmbedImageType = 0x45335845;

[[nodiscard]] inline std::optional<GgufTensorDescriptor>
exl3Descriptor(uint32_t codebook, uint32_t halfwords, uint32_t outputs, uint32_t inputs, uint32_t experts) {
  if ((codebook != Exl3Mul1 && codebook != Exl3Mcg) || !exl3_valid_rate(halfwords) || !outputs || !inputs || !experts ||
      outputs % experts || (outputs / experts) % EXL3_OUTPUT_BLOCK || inputs % EXL3_HAD_DIM)
    return std::nullopt;
  const uint64_t perExpertN = outputs / experts;
  const uint64_t tilesPerExpert = uint64_t{inputs / EXL3_TILE} * (perExpertN / EXL3_TILE);
  return GgufTensorDescriptor{.type = kExl3ImageType,
                              .outputSize = outputs,
                              .inputSize = inputs,
                              .p0 = halfwords,
                              .p1 = experts,
                              .metaBytes = codebook,
                              .metaGroups = EXL3_OUTPUT_BLOCK,
                              .plane0Bytes = uint64_t{experts} * tilesPerExpert * halfwords * sizeof(uint16_t),
                              .plane1Bytes = uint64_t{experts} * inputs * sizeof(uint16_t),
                              .metaTotalBytes = uint64_t{outputs} * sizeof(uint16_t)};
}

[[nodiscard]] inline std::optional<GgufTensorDescriptor>
exl3EmbedDescriptor(uint32_t vocab, uint32_t hidden, uint32_t kBits, uint32_t rowWords) {
  const uint32_t groupWords = exl3_embed_group_halfwords(kBits);
  if (!vocab || !hidden || !groupWords) return std::nullopt;
  const uint32_t groups = (hidden + EXL3_EMBED_GROUP - 1) / EXL3_EMBED_GROUP;
  if (rowWords != groups * groupWords) return std::nullopt;
  return GgufTensorDescriptor{.type = kExl3EmbedImageType,
                              .outputSize = vocab,
                              .inputSize = hidden,
                              .p0 = kBits,
                              .p1 = rowWords,
                              .metaBytes = groups,
                              .metaGroups = EXL3_EMBED_GROUP,
                              .plane0Bytes = uint64_t{vocab} * rowWords * sizeof(uint16_t),
                              .plane1Bytes = 0,
                              .metaTotalBytes = uint64_t{groups} * EXL3_EMBED_GROUP * sizeof(uint16_t)};
}

// Tensor pointers live as long as their checkpoint. For dense layers vectors have length 1; for unstacked routed MoE
// experts they have length `experts`.
struct Exl3Projection final {
  uint32_t codebook = Exl3Mul1;
  uint32_t halfwords = 0;
  uint32_t rows = 0;    // N per expert
  uint32_t columns = 0; // K
  uint32_t experts = 1;
  std::vector<const SourceTensor *> trellis;
  std::vector<const SourceTensor *> suh;
  std::vector<const SourceTensor *> svh;
  std::vector<const SourceTensor *> outScales; // empty or null entries when absent
};

struct Exl3EmbedSource final {
  const SourceTensor *trellis = nullptr;
  const SourceTensor *signs = nullptr;
  uint32_t kBits = 0;
  uint32_t rowWords = 0;
  uint32_t groups = 0;
};

struct Exl3Section final {
  std::string name;
  std::shared_ptr<const Exl3Projection> source;
  GgufTensorDescriptor descriptor;
  uint64_t trellisOffset = 0, suhOffset = 0, svhOffset = 0;
};

[[nodiscard]] std::optional<Exl3Projection>
findExl3Projection(const SafetensorsCheckpoint &checkpoint, const std::string &module, uint64_t rows, uint64_t columns);

[[nodiscard]] std::optional<Exl3Projection>
findExl3Experts(const SafetensorsCheckpoint &checkpoint, const std::string &prefix, const std::string &suffix,
                uint64_t experts, uint64_t rows, uint64_t columns);

[[nodiscard]] std::optional<Exl3EmbedSource>
findExl3Embedding(const SafetensorsCheckpoint &checkpoint, const std::string &module, uint64_t vocab, uint64_t hidden);

void addExl3Tasks(uint8_t *image, const Exl3Section &section, std::vector<std::function<void()>> &tasks);

} // namespace splash::model

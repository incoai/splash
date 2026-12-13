#pragma once

#include "model/SafetensorsCheckpoint.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace splash::clef {

struct Span final {
  uint32_t begin = 0;
  uint32_t end = 0;
};

struct HeadConfig final {
  uint32_t hiddenSize = 2048;
  uint32_t width = 1024;
  uint32_t heads = 16;
  uint32_t feedforward = 4096;
  uint32_t routingLayers = 2;
  uint32_t layers = 4;
};

struct HeadRequest final {
  std::span<const float> hidden;
  std::span<const float> lexical;
  uint32_t seqLen = 0;
  std::span<const Span> questions;
  std::span<const Span> options;
  std::span<const uint32_t> counts;
  std::span<const uint32_t> types;
};

class ClefHead final {
public:
  ClefHead(const model::SafetensorsCheckpoint &checkpoint, HeadConfig config = {});

  [[nodiscard]] std::vector<std::vector<float>> forwardLogits(const HeadRequest &request) const;
  [[nodiscard]] std::vector<std::vector<float>> score(const HeadRequest &request) const;
  [[nodiscard]] const HeadConfig &config() const noexcept { return config_; }

private:
  struct LayerNorm final {
    std::vector<float> weight;
    std::vector<float> bias;
  };
  struct Linear final {
    uint32_t outFeatures = 0;
    uint32_t inFeatures = 0;
    std::vector<float> weight;
    std::vector<float> bias;
  };
  struct MultiheadAttention final {
    Linear inProj;
    Linear outProj;
  };
  struct EvidenceLayer final {
    LayerNorm queryNorm;
    LayerNorm memoryNorm;
    MultiheadAttention attention;
    LayerNorm feedforwardNorm;
    Linear ff0;
    Linear ff3;
  };
  struct DecoderLayer final {
    LayerNorm norm1;
    MultiheadAttention selfAttn;
    LayerNorm norm2;
    MultiheadAttention crossAttn;
    LayerNorm norm3;
    Linear linear1;
    Linear linear2;
  };

  HeadConfig config_;
  LayerNorm hiddenNorm_;
  Linear memoryProj_;
  Linear questionProj_;
  Linear optionQuestionProj_;
  Linear globalProj_;
  Linear optionContextProj_;
  Linear optionLexicalProj_;
  std::vector<float> typeEmbedding_;
  std::vector<EvidenceLayer> evidenceLayers_;
  LayerNorm optionSummaryNorm_;
  std::vector<DecoderLayer> layers_;
  LayerNorm fieldNorm_;
  LayerNorm optionNorm_;
  Linear residual0_;
  Linear residual3_;
  float priorLogitScale_ = 0.0F;
  float jointLogitScale_ = 0.0F;
  float residualGate_ = 0.0F;
};

}

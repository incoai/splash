#pragma once

#include "ops/Weights.hpp"

#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
class SafetensorsCheckpoint;
struct SourceTensor;
struct LoraAdapterLayout;
struct LoraPackingDevice;

// BF16 rows [vocab, rank] and [hidden, rank], respectively. The scale is
// folded into hiddenColumns; callers gather the token row and multiply it.
struct PreparedEmbeddingLora final {
  metal::MetalBuffer tokenRows, hiddenColumns, magnitudes;
  uint32_t rank = 0;
};

struct PreparedEmbeddingTokens final {
  metal::MetalBuffer tokenIds, rows;
  uint32_t count = 0;
  uint32_t formatId = GGUF_FMT_BF16;
};

struct PreparedSavedLoraModules final {
  std::optional<ops::Projection> head;
  std::optional<ops::QuantizedSegment> embedding;
  std::optional<PreparedEmbeddingLora> embeddingLora;
  std::optional<PreparedEmbeddingTokens> embeddingTokens;
};

// A validated plan for same-vocabulary PEFT modules_to_save replacements.
// The checkpoint must outlive the plan; prepared buffers own their storage.
class SavedLoraModulesPlan final {
public:
  [[nodiscard]] const std::set<std::string, std::less<>> &claimedTensorNames() const noexcept { return names_; }
  // Includes padding between the two independently addressable views.
  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] PreparedSavedLoraModules prepare(const LoraPackingDevice &device,
                                                const ops::EmbeddingWeights *baseEmbedding = nullptr) const;
  [[nodiscard]] PreparedSavedLoraModules prepare(metal::MetalBackend &backend) const;

private:
  friend SavedLoraModulesPlan planSavedLoraModules(const SafetensorsCheckpoint &, std::span<const std::string>,
                                                    uint32_t, uint32_t, const LoraAdapterLayout *);
  const SafetensorsCheckpoint *checkpoint_ = nullptr;
  const SourceTensor *head_ = nullptr, *embedding_ = nullptr;
  const SourceTensor *embeddingA_ = nullptr, *embeddingB_ = nullptr, *embeddingMagnitude_ = nullptr;
  const SourceTensor *tokenRows_ = nullptr;
  std::vector<uint32_t> tokenIds_;
  uint32_t hidden_ = 0, vocab_ = 0, rank_ = 0;
  float scale_ = 0;
  uint64_t bytes_ = 0;
  std::set<std::string, std::less<>> names_;
};

[[nodiscard]] SavedLoraModulesPlan planSavedLoraModules(const SafetensorsCheckpoint &checkpoint,
                                                         std::span<const std::string> modulesToSave,
                                                         uint32_t hidden, uint32_t vocab,
                                                         const LoraAdapterLayout *layout = nullptr);
} // namespace splash::model

#pragma once

#include "metal/abi/Trellis.h"
#include "model/GgufImageLayout.hpp"
#include "model/WeightSource.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

namespace splash::model {

enum class FitqMatrixKind : uint8_t { Packed, Plain8, Int8Row };

struct FitqMatrix final {
  FitqMatrixKind kind;
  uint32_t rows, columns, rotIn, rotOut;
  TrellisCode code;
  float unit;
  SourceTensor words, rowScales, inputSigns, outputSigns;
};

// The FITQ v1 header and the tensors used by Splash's text weight images.
// Returned matrices refer to the open checkpoint and must not outlive it.
class FitqCheckpoint final {
public:
  explicit FitqCheckpoint(const std::filesystem::path &path, SourceContents contents = SourceContents::Files);
  ~FitqCheckpoint();
  [[nodiscard]] bool hasPacked(std::string_view name) const noexcept;
  [[nodiscard]] FitqMatrix packed(std::string_view name) const;
  [[nodiscard]] std::optional<FitqMatrix> matrix(std::string_view name) const;
  [[nodiscard]] const SourceTensor *find(std::string_view name) const noexcept;
  [[nodiscard]] std::vector<std::string> names(std::string_view prefix) const;
  void verifyConfig(const std::filesystem::path &config) const;
  void verifyPayload() const;
  void checkUnchanged() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Original-basis rows: Q8_0's native blocks for int8row, BF16 for linear matrices.
[[nodiscard]] uint64_t fitqRowBytes(const FitqMatrix &matrix);
void readFitqRows(const FitqMatrix &matrix, uint64_t first, uint64_t rows, uint64_t column,
                  uint64_t bytesPerRow, uint8_t *destination, SourceRead read);

// Resident experts use a variable-length tile plane with a table at its start.
// Each matrix contributes the same slice of whole output blocks.
struct FitqExpertImage final {
  uint32_t first, rows, columns, experts, rotIn, rotOut, code;
  uint64_t wordBytes, signBytes, scaleBytes;
  bool operator==(const FitqExpertImage &) const = default;
  [[nodiscard]] GgufTensorDescriptor descriptor() const;
};

// The image descriptor represents a variable-length packed tile plane.
inline constexpr uint32_t kFitqExpertImageType = 0x31514546;  // FEQ1
[[nodiscard]] bool validFitqExpertDescriptor(const GgufTensorDescriptor &descriptor, uint32_t experts) noexcept;
[[nodiscard]] FitqExpertImage planFitqExperts(std::span<const FitqMatrix> matrices, uint32_t first, uint32_t rows);
void writeFitqExperts(std::span<const FitqMatrix> matrices, const FitqExpertImage &plan,
                      std::span<uint8_t> words, std::span<uint8_t> signs, std::span<uint8_t> scales);

} // namespace splash::model

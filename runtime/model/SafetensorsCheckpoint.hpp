#pragma once

#include "metal/abi/Trellis.h"
#include "model/WeightSource.hpp"

#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {

// oMLX oQh v2 declares trellis modules separately from its MLX affine ones.
using OqhManifest = std::map<std::string, TrellisCode, std::less<>>;
[[nodiscard]] TrellisCode oqhCode(std::string_view name);

// Tensor pointers live as long as their checkpoint; the encoder's unit is already folded into rowScales.
struct OqhProjection final {
  TrellisCode code;
  uint32_t rows, columns, experts;
  uint32_t rotIn, rotOut;
  const SourceTensor *words, *rowScales, *inputSigns, *outputSigns;
};

// A checkpoint's safetensors index; opening parses only its shards' headers. Under SourceContents::Headers the
// tensors' data need not lie in its files (holdsValues).
class SafetensorsCheckpoint final {
public:
  // Targets pass their manifest, empty for an ordinary checkpoint; other readers of the index pass none.
  explicit SafetensorsCheckpoint(const std::filesystem::path &directory,
                                 SourceContents contents = SourceContents::Files,
                                 const OqhManifest *manifest = nullptr);
  explicit SafetensorsCheckpoint(std::vector<std::filesystem::path> shardFiles,
                                 SourceContents contents = SourceContents::Files,
                                 const OqhManifest *manifest = nullptr);
  ~SafetensorsCheckpoint();
  [[nodiscard]] bool holdsValues() const noexcept;
  [[nodiscard]] const SourceTensor *find(std::string_view name) const noexcept;
  [[nodiscard]] const SourceTensor &require(std::string_view name) const;
  // Module names omit the tensor suffix, e.g. ".tq_words".
  [[nodiscard]] const OqhProjection *oqh(std::string_view module) const noexcept;
  [[nodiscard]] std::vector<std::string> names(std::string_view prefix) const;
  void checkUnchanged() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model

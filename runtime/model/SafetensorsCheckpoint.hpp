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

// One matrix or a stack of routed experts. Tensor pointers live as long as
// their checkpoint. The encoder's unit is already folded into rowScales.
struct OqhProjection final {
  TrellisCode code;
  uint32_t rows, columns, experts;
  uint32_t rotIn, rotOut;
  const SourceTensor *words, *rowScales, *inputSigns, *outputSigns;
};

// A checkpoint's safetensors index. Opening parses only its shards' headers;
// the images read tensor data in bounded slices, without loading the MLX
// runtime or allocating tensors. It reads no configuration: inspection checks
// the model's config.json, the target's quantization included
// (inspectModelRoot). Of headers alone (SourceContents::Headers), as the
// installer copies them before any download, its tensors' data need not lie
// in its files, and a plan reads none of their values (holdsValues).
class SafetensorsCheckpoint final {
public:
  // Targets pass their manifest, empty for ordinary checkpoints. Auxiliary
  // readers (e.g. the vision tower in the same shards) need only the index.
  explicit SafetensorsCheckpoint(const std::filesystem::path &directory,
                                 SourceContents contents = SourceContents::Files,
                                 const OqhManifest *manifest = nullptr);
  ~SafetensorsCheckpoint();
  // Whether its files hold its tensors' values: the plan of a checkpoint of
  // headers alone takes what their values decide as a start would without
  // them, and the start that loads it reads them.
  [[nodiscard]] bool holdsValues() const noexcept;
  // Tensor addresses stay stable through insertion. Views can reference
  // the original tensors, and never shadow a file or another view.
  void addView(std::string name, SourceTensor view);
  [[nodiscard]] const SourceTensor *find(std::string_view name) const noexcept;
  [[nodiscard]] const SourceTensor &require(std::string_view name) const;
  // Module names omit the tensor suffix, e.g. ".tq_words".
  [[nodiscard]] const OqhProjection *oqh(std::string_view module) const noexcept;
  // The names of its tensors that start with prefix, in order.
  [[nodiscard]] std::vector<std::string> names(std::string_view prefix) const;
  void checkUnchanged() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model

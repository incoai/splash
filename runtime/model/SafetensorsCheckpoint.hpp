#pragma once

#include "metal/abi/Trellis.h"
#include "model/WeightSource.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <span>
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

// A model's tensors by their names: those of safetensors files, of a file that another
// parser has read, as a GGUF, or of another program. Opening parses only its shards' headers;
// the images read tensor data in bounded slices, without loading the MLX
// runtime or allocating tensors. It reads no configuration: inspection checks
// the model's config.json, the target's quantization included
// (inspectModelRoot). Of headers alone (SourceContents::Headers), as the
// installer copies them before any download, its tensors' data need not lie
// in its files, and a plan reads none of their values (holdsValues).
class SafetensorsCheckpoint final {
public:
  // `directory` holds the shards, or is the one file itself. Targets pass their
  // manifest, empty for ordinary checkpoints. Auxiliary readers (e.g. the
  // vision tower in the same shards) need only the index.
  explicit SafetensorsCheckpoint(const std::filesystem::path &directory,
                                 SourceContents contents = SourceContents::Files,
                                 const OqhManifest *manifest = nullptr);
  // Tensors that another program has, by name, type and shape, in place of those
  // that `under` has of these names, if there is one, whose others it has too.
  // `read` writes the bytes [offset, offset + size) of one, from any thread, and
  // `name` stands for the file's in what is said of them.
  struct Tensor final {
    std::string name, dtype;
    std::vector<uint64_t> shape;
  };
  using Read = std::function<void(size_t tensor, uint64_t offset, std::span<uint8_t> bytes)>;
  SafetensorsCheckpoint(const std::string &name, std::span<const Tensor> tensors, Read read,
                        std::shared_ptr<const SafetensorsCheckpoint> under = nullptr);
  // The tensors that a parser of another format found in `files`, or this one in
  // those of `under`, by the names that they go by from here on. `decode` writes
  // `rows` of a tensor [rows][width] in fp32, whatever its type, on the thread that
  // owns the GPU.
  using Tensors = std::map<std::string, SourceTensor, std::less<>>;
  using Decode = std::function<void(const SourceTensor &tensor, std::span<const uint32_t> rows,
                                    std::span<float> values)>;
  SafetensorsCheckpoint(Tensors tensors, std::vector<std::shared_ptr<const WeightSource>> files, Decode decode,
                        std::shared_ptr<const SafetensorsCheckpoint> under = nullptr);
  ~SafetensorsCheckpoint();
  // Whether its files hold its tensors' values: the plan of a checkpoint of
  // headers alone takes what their values decide as a start would without
  // them, and the start that loads it reads them.
  [[nodiscard]] bool holdsValues() const noexcept;
  [[nodiscard]] const SourceTensor *find(std::string_view name) const noexcept;
  [[nodiscard]] const SourceTensor &require(std::string_view name) const;
  // Module names omit the tensor suffix, e.g. ".tq_words".
  [[nodiscard]] const OqhProjection *oqh(std::string_view module) const noexcept;
  // The names of its tensors that start with prefix, in order.
  [[nodiscard]] std::vector<std::string> names(std::string_view prefix) const;
  void checkUnchanged() const;
  // Its files' sizes, and how its reads reach them from here on (WeightSource).
  [[nodiscard]] uint64_t bytes() const noexcept;
  void setReads(WeightReads reads) const;
  // Empty of safetensors files.
  [[nodiscard]] const Decode &decode() const noexcept;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model

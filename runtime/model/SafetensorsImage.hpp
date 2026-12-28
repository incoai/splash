#pragma once

// The same sections in the same order as from a GGUF, each quantized tensor in the format the checkpoint stores.

#include "model/GgufImage.hpp"
#include "model/QwenHybridLayout.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model::safetensors {

// GGUF_FMT_COUNT for a quantization the images do not load. The two phrases name what they do load, for refusals.
[[nodiscard]] uint32_t mlxFormat(std::string_view mode, uint32_t bits, uint32_t group) noexcept;
inline constexpr std::string_view kMlxAffineFormats = "affine 2, 3, 4, 5, 6 or 8 bits in groups of 32, 64 or 128";
inline constexpr std::string_view kMlxFloatFormats = "mxfp4, mxfp8 or nvfp4";

// In the format told by the shapes and types of its codes and scales; empty without a .scales beside its .weight.
[[nodiscard]] std::optional<gguf::TensorRows> mlxQuantized(const SafetensorsCheckpoint &checkpoint,
                                                          const std::string &module, uint64_t rows, uint64_t columns,
                                                          uint64_t experts = 1);

// Meta's packed INT4 rows.
[[nodiscard]] gguf::TensorRows fractionalQuantized(const SafetensorsCheckpoint &checkpoint, const std::string &module,
                                                  uint64_t rows, uint64_t columns);

// How a checkpoint names its language-model modules.
enum class ModuleNames : uint8_t {
  Mlx,          // language_model.model.*, language_model.lm_head; experts stacked under mlp.switch_mlp
  MlxLm,        // model.*, lm_head; experts stacked as Mlx's
  Transformers  // model.language_model.*, lm_head; each expert a module mlp.experts.<e>
};

// Told by where the token table is.
[[nodiscard]] ModuleNames moduleNames(const SafetensorsCheckpoint &checkpoint);

[[nodiscard]] std::string modelPrefix(ModuleNames names);
[[nodiscard]] std::string headName(ModuleNames names);
[[nodiscard]] std::string layerPrefix(ModuleNames names, uint32_t layer);

// The modules whose rows, back to back in this order, are the layer's PLE n-gram table: equal shards, or one module a
// head (perHead). Empty where the checkpoint holds neither.
struct PleTableModules final {
  std::vector<std::string> modules;
  bool perHead = false;
};
[[nodiscard]] PleTableModules pleTableModules(const SafetensorsCheckpoint &checkpoint, uint32_t layer);

// Whether norm weights are stored as multipliers or 1 below them. No metadata or naming tells, and both kinds exist.
enum class NormStorage : uint8_t { Multipliers, BelowMultipliers };

// Told by the mean of the attention q and k norms, which lies near the model family's own or 1 below it. Reads two
// tensors per attention layer, so call it once per load. A checkpoint of headers alone counts as Multipliers.
[[nodiscard]] NormStorage normStorage(const SafetensorsCheckpoint &checkpoint, const QwenTargetDimensions &geometry);

// For weights stored below their multipliers (as 1 + w), and for kernels that read only F32.
[[nodiscard]] bool float32Norms(NormStorage norms, const QwenTargetDimensions &geometry);

// The layers' images, then the head's and the embedding's. The checkpoint must outlive them, as their rows read it.
[[nodiscard]] std::vector<gguf::Image> planImages(const SafetensorsCheckpoint &checkpoint,
                                                  const QwenTargetDimensions &geometry, NormStorage norms,
                                                  gguf::PlanOptions options = {});

// Where a checkpoint holds a section, or a part of one: a module for what may be quantized, else a tensor.
struct SectionSource final {
  std::string name;
  uint64_t first = 0, rows = 0; // rows 0: all from `first`
  // Takes column window `window` of `windows` equal ones.
  uint32_t windows = 1, window = 0;
  // Of the rows it takes, before a transposition.
  gguf::RowOrder order{};
  // widened: BF16 read as F32; centered: w stored for 1 + w; decay: A_log stored for -exp(A_log).
  bool transposed = false, widened = false, centered = false, decay = false;
  // x stored for offset + factor * sigmoid(x).
  struct Logistic final {
    double offset, factor;
  };
  std::optional<Logistic> logistic{};
  // Every weight of a norm that the checkpoint leaves to its model's code.
  std::optional<float> value{};
  // For routed experts that are modules of their own, NAME.<e>.EXPERT; empty where one module stacks them.
  std::string expert{};
};
// The sources of a section, gathered in order: gate, if there is one, up and down for routed experts, else usually one.
using SectionSources = std::function<std::vector<SectionSource>(const gguf::Section &)>;

// For a family that lists its own sections. The checkpoint must outlive the images.
[[nodiscard]] std::vector<gguf::Image>
planTargetImages(const SafetensorsCheckpoint &checkpoint, const QwenTargetDimensions &geometry, uint32_t layerImages,
                 gguf::PlanOptions options, const std::function<std::vector<gguf::Section>(uint32_t)> &layer,
                 const std::vector<gguf::Section> &head, const SectionSources &sources);

} // namespace splash::model::safetensors

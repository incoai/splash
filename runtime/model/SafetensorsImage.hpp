#pragma once

// Plans the images of a safetensors target, MLX's, Model Optimizer's or
// compressed-tensors': the sections a GGUF target's images hold
// (model/GgufImage.hpp), in their order, which writeGgufImage writes from the
// checkpoint's tensors and BlockTargetFormat reads with the GDN value heads
// grouped, as all keep them. Every quantized tensor keeps the format its
// tensors hold: MLX affine (metal/abi/QuantFormat.h), mxfp4, mxfp8 or nvfp4
// as MLX infers it, or NVFP4 or FP8 as the other two store them: projections
// and experts as planes, a quantized token table as native rows; an oQh
// module keeps its 16 x 16 FITQ tiles, its signs and its row scales
// (SafetensorsCheckpoint::oqh, gguf::ImageBuilder::trellis). A projection
// or expert of BF16 or F16 weights takes the planes gguf::float16Planes gives
// it: Q8_0's, quantized from its values as the reference GGUF quantization of
// Q8_0 rounds them, or with --weights original its own format's, its values
// as stored (experts exactly MXFP8's take MXFP8's, lossless); an unquantized
// token table is copied as its bf16 rows, and a PLE table of E4M3 values
// takes the bf16 rows of their products by its scale. Norms are bf16 as
// stored, or the F32 1 + w of a w stored 1 below, or widened (float32Norms);
// the convolution and dt_bias are copied as stored, and the GDN decay is
// float(-exp(double(A_log))). The MoE router keeps the format it is stored
// in, as native rows when quantized, which the float projection decodes; the
// shared-expert gate, which the MoE selection reads in F32, becomes the F32
// values of its quantization (or of its bf16 weights), and so do GDN alpha
// and beta unless both are quantized in one format beside qkv and z
// projections that are not oQh.

#include "model/GgufImage.hpp"
#include "model/QwenHybridLayout.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model::safetensors {

// The format of MLX quantization `mode` at `bits` in groups of `group`
// (metal/abi/QuantFormat.h): affine at the widths QuantFormat.h holds, mxfp4
// 4 bits or mxfp8 8 bits in groups of 32, or nvfp4 4 bits in groups of 16;
// GGUF_FMT_COUNT for one the images do not load. Both the configuration
// check and the images read it, and their refusals name what it takes in
// these two phrases.
[[nodiscard]] uint32_t mlxFormat(std::string_view mode, uint32_t bits, uint32_t group) noexcept;
inline constexpr std::string_view kMlxAffineFormats = "affine 2, 3, 4, 5, 6 or 8 bits in groups of 32, 64 or 128";
inline constexpr std::string_view kMlxFloatFormats = "mxfp4, mxfp8 or nvfp4";

// Meta's packed INT4 rows, shared by Muse Glimmer's target and draft.
[[nodiscard]] gguf::TensorRows fractionalQuantized(const SafetensorsCheckpoint &checkpoint, const std::string &module,
                                                  uint64_t rows, uint64_t columns);

// The names a checkpoint's language-model modules take: mlx-vlm's
// (language_model.model.*, language_model.lm_head) or mlx-lm's (model.*,
// lm_head), the routed experts of both stacked under mlp.switch_mlp; or
// transformers' (as NVIDIA's Model Optimizer keeps them:
// model.language_model.*, lm_head, each routed expert a module
// mlp.experts.<e> of its own).
enum class ModuleNames : uint8_t { Mlx, MlxLm, Transformers };

// The names the checkpoint's tensors take, by where its token table is:
// language_model.model.embed_tokens (mlx-vlm's), model.language_model.
// (transformers') or model.embed_tokens (mlx-lm's), its .weight or its
// .weight_packed.
[[nodiscard]] ModuleNames moduleNames(const SafetensorsCheckpoint &checkpoint);

// The prefix of a checkpoint's language-model modules (language_model.model.,
// model. or model.language_model.) and its head's name
// (language_model.lm_head or lm_head) by `names`.
[[nodiscard]] std::string modelPrefix(ModuleNames names);
[[nodiscard]] std::string headName(ModuleNames names);
// The prefix of layer `layer`'s modules by `names` (language_model.model.layers.N.
// and the like), for what a family reads beside its images.
[[nodiscard]] std::string layerPrefix(ModuleNames names, uint32_t layer);

// The modules that hold the rows of layer `layer`'s PLE n-gram table, in the
// table's order, as the checkpoint names them: its split_ngram_parts shards,
// equal shares of the rows, as mlx-vlm names them
// (ple.ple_embedding.ngram_embedding.shards.S: Qwen3.8-Flash-Next's MLX
// conversions) or as transformers does (ngram_embedding.shard_S: Qwen4's
// releases and the Model Optimizer checkpoints made of them); or a module a
// head (ngram_embedding.H, each head's rows: mlx-community's and unsloth's
// Qwen4-35B-A3B conversions, perHead). The table is their rows back to back
// either way, the heads' in head order. None where it holds neither.
struct PleTableModules final {
  std::vector<std::string> modules;
  bool perHead = false;
};
[[nodiscard]] PleTableModules pleTableModules(const SafetensorsCheckpoint &checkpoint, uint32_t layer);

// How a checkpoint stores its RMSNorm weights: as the multipliers the norms
// multiply by, or 1 below them, as transformers does (Qwen3.5 and later). No
// metadata records it and no naming decides it: mlx-vlm keeps
// Qwen3.8-Flash-Next's 1 below but the Qwen3.5 hybrids' as the multipliers,
// and conversions of either kind exist under every naming.
enum class NormStorage : uint8_t { Multipliers, BelowMultipliers };

// How the checkpoint stores its norms, told by its attention q and k norms,
// whose mean over every full-attention layer is a family's own
// (attentionNormMean) stored as the multipliers, and that less 1 stored
// below: the nearer of the two is the storage, so a checkpoint may lie up to
// 0.5 from its family's mean and still be read right. Every checkpoint
// measured lies within 0.001 of one of the two (Qwen3.8-27B-4bit's 1.4909,
// nvidia's 0.4909, flint-mixed-3-4bit's 1.7071; Flash-Next's were read to
// three places). The families' means, measured on their checkpoints (48 GB
// and 64 GB M5 Pro, 11-17 to 11-19; the 122B's from the Hub's bytes of its
// 24 norm tensors):
// Qwen3.8-27B 1.491 (mlx-community/Qwen3.8-27B-4bit; nvidia/Qwen3.8-27B-NVFP4,
// transformers' names, 0.491 below); Qwen3.6-35B-A3B 1.490
// (mlx-community/Qwen3.6-35B-A3B-4bit); Qwen3.5-122B-A10B 1.414
// (ornith-ai/Ornith-1.5-122B-MLX-4bit, a fine-tune of it);
// Qwen3.8-Flash-Next 1.454 (mlx-community/Qwen3.8-Flash-Next-OptiQ-2bit;
// mlx-community/Qwen3.8-Flash-Next-4bit 0.454 below); Flint 1.707
// (mlx-community/flint-mixed-3-4bit). Reads two tensors a full-attention
// layer: a loader decides it once and plans with the answer. A checkpoint of
// headers alone (SafetensorsCheckpoint::holdsValues) has its norms checked
// and is taken as one of multipliers.
[[nodiscard]] NormStorage normStorage(const SafetensorsCheckpoint &checkpoint, const QwenTargetDimensions &geometry);

// Whether the images hold the norms as F32 rather than bf16 as stored: those
// stored below their multipliers as the F32 1 + w, but the GDN's gated
// norm's widened; else, for a geometry whose kernels read F32 norms alone
// (float32NormsOnly), widened; any other's as stored.
[[nodiscard]] bool float32Norms(NormStorage norms, const QwenTargetDimensions &geometry);

// The layers' images, then the head's and the embedding's, of a target of
// `geometry` whose checkpoint stores its norms as `norms` says (normStorage),
// the norms as float32Norms holds them, the sections those its GGUF walk
// writes (model/GgufImage.hpp), in their order. The checkpoint outlives them:
// their rows read its tensors.
[[nodiscard]] std::vector<gguf::Image> planImages(const SafetensorsCheckpoint &checkpoint,
                                                  const QwenTargetDimensions &geometry, NormStorage norms,
                                                  gguf::PlanOptions options = {});

// Where a checkpoint holds (a part of) a section of a family's images
// (gguf::Section), as the family's names give it (planTargetImages): a module
// for a section of a projection, the router, the routed experts, the head or
// the token table, which its tensors quantize (or its .weight holds
// unquantized), else a tensor, read as rows of its last dimension's values;
// and the part the section takes of it: rows [first, first + rows) (rows 0:
// all from first), each row's column window `window` of `windows` (Inkling 2's
// release interleaves its experts' gate and up rows, which are windows of a
// row pair), or its values transposed, its rows the section's columns, with
// `reversed` its rows last first. A FloatTensor section of a `widened`
// source holds its BF16 rows as F32. A Norm section of a `centered` source,
// whose weights w a checkpoint stores 1 below the multipliers its norm takes
// (Muse Glimmer's, x (1 + w), whose GGUFs hold 1 + w), holds their F32 1 + w
// (gguf::Conversion::CenteredNorm). A source of a `value` holds no tensor: a
// Norm section of it holds that value for every weight, which a checkpoint
// leaves to its model's code (Muse Glimmer's q and k norms, whose GGUFs hold
// the queries' scale and 1s). A Values section of a `decay` source, a decay's
// logarithm (Nemotron-H's A_log), holds what the kernels take of it
// (gguf::Conversion::Decay). A routed experts' source of an `expertSuffix`
// names each expert's own module, `name`, its number and the suffix; one of
// no name stands for a gate the experts do not have.
struct SectionSource final {
  std::string name;
  uint64_t first = 0, rows = 0;
  uint32_t windows = 1, window = 0;
  bool transposed = false, reversed = false, widened = false, centered = false, decay = false;
  std::optional<float> value{};
  std::string expertSuffix{};
};
// A family's names for the sections of its images: the sources of a section,
// one but for the routed experts' three (gate, up and down) and a Values or a
// Quantized section's parts, which it gathers in order (a Quantized section's
// each its rows of a module, the parts of one format one tensor of the image,
// as a GGUF's gathered rows are).
using SectionSources = std::function<std::vector<SectionSource>(const gguf::Section &)>;

// The images of a target whose family lists its images' sections, as its
// GGUF plan lays them out (gguf::planTargetImages): `layerImages` layer images
// of the sections `layer` lists, the head's of `head` and then the head
// (output.weight), and the embedding's (token_embd.weight), each section of
// the sources `sources` names, its values in the kind of section's form:
// Norm and Values the F32 values of F32 or BF16 tensors (gathered, or a
// transposed one's), a Norm's of one vector (also F16) times its factor
// (gguf::Section::factor) or its 1 + w (a centered source's), or a value's;
// Quantized the planes of quantized or BF16 modules' rows, gathered, a tensor
// of each run of one format (projection rows, gguf::float16Planes's for
// BF16); FloatTensor a tensor's or an
// unquantized module's F32 or BF16 rows as stored (a widened source's as F32),
// a quantized module's F32 values or a transposed tensor's; SmallProjection a
// float module's rows as stored or a quantized one's planes padded to whole
// tiles; Router a module's rows as stored, a quantized one's native rows;
// RoutedExperts the planes of three modules' experts and their expert scales;
// the token table a quantized module's native rows or its bf16 rows. The
// checkpoint outlives them.
[[nodiscard]] std::vector<gguf::Image>
planTargetImages(const SafetensorsCheckpoint &checkpoint, const QwenTargetDimensions &geometry, uint32_t layerImages,
                 gguf::PlanOptions options, const std::function<std::vector<gguf::Section>(uint32_t)> &layer,
                 const std::vector<gguf::Section> &head, const SectionSources &sources);

} // namespace splash::model::safetensors

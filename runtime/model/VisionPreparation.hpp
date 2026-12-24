#pragma once

// The image of a vision tower (MDFV0001), as its tower plans it from a
// safetensors checkpoint or a GGUF mmproj (Qwen's in model/VisionLoader.cpp,
// Inkling's in model/InklingVision.cpp, Muse Glimmer's in
// model/MuseGlimmerVision.cpp), its writer, and the binding and reader every
// GGUF tower but Qwen's shares. A section is BF16 values: a BF16 tensor is
// copied; an F32 or F16 tensor is converted only when every value is
// exactly a BF16, and loading fails otherwise. A projection's matrix whose
// inputs are all of one quantized type its tower reads (its formats: an
// Inkling mmproj's Q8_0, a Muse Glimmer one's Q8_0 v and MLP down and Q4_1
// q and k, attention output and MLP up) is that tensor as a GGUF image holds
// one (model/GgufImageLayout.hpp): a descriptor, then its plane0 and meta
// sections, each block's codes byte for byte in the planes' order and its
// F16 scale, and a Q4_1 block's F16 offset after it, byte for byte
// (Section::quantizedPlanes, Section::planeFormat). Any other tensor of
// those types, a vector, a table or one of q, k and v beside another type,
// is refused.

#include "metal/abi/QuantFormat.h"
#include "model/WeightSource.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::metal {
class MetalBuffer;
}

namespace splash::ops {
struct DenseWeights;
struct LayerNormWeights;
struct VisionLayout;
}

namespace splash::model {
class GgufFile;
class SafetensorsCheckpoint;
class WeightFile;
}

namespace splash::model::vision {

// The prefixes a safetensors checkpoint gives a vision tower's tensors, any
// family's: MLX's vision_tower.*, transformers' model.visual.* (as Model
// Optimizer keeps a Qwen tower, and Inkling 2's release its own),
// transformers' model.vision_tower.* (mlx-community's Qwen4-35B-A3B
// conversions, Inkling 2's MLX conversions) and MLX-LM's visual.*
// (ukisai/Swift-1.5-4bit-MLX); and beside a tower, its adapter and its
// projection into the text model (Muse Glimmer's checkpoints'
// model.vision_adapter.* and model.vision_projection.*, which its Model
// Optimizer and INT4 checkpoints keep in the tower's shard, and its MLX
// conversions' vision_adapter.* and vision_projection.*), and Gemma 4's
// projector, embed_vision.*. No target's tensor has one: the installer asks
// for them (the engine's model-check) to tell the tower's shards from the
// target's.
inline constexpr std::string_view kCheckpointPrefixes[] = {
    "vision_tower.",         "model.visual.",           "model.vision_tower.", "visual.",
    "model.vision_adapter.", "model.vision_projection.", "vision_adapter.",     "vision_projection.",
    "embed_vision."};

// The checkpoint's tower tensor `name`, which preparation reads: refused
// where its module is quantized, which keeps its scales beside its packed
// weight (MLX's .scales, as GPTQ's and AWQ's; Model Optimizer's
// .weight_scale, as compressed-tensors'; a fine-grained FP8 checkpoint's
// block scales' inverses, .weight_scale_inv), or where it is missing.
[[nodiscard]] const SourceTensor &checkpointTensor(const SafetensorsCheckpoint &checkpoint, const std::string &name);

// A source tensor and the name it has in its file.
struct Input {
  std::string name;
  SourceTensor tensor;
  // Packed checkpoint projections store their per-32 F16 scale and
  // (four bits only) minimum separately from the codes.
  SourceTensor scale{}, minimum{};
};

// A section of rows x columns values, stored as storedRows x storedColumns
// (padding stays zero), written from one source tensor, from the two
// temporal frames of a GGUF patch embedding, or, stacked, from several
// tensors of rows / inputs rows each, one after another (Inkling's q, k and
// v). A section without inputs is all zero (Inkling's absent biases).
struct Section {
  // A Qwen tower's tensor's names in either source; of an Inkling tower's,
  // gguf alone, what its section holds (its mmproj tensor's name, or a label).
  std::string mlx, gguf;
  uint32_t rows, columns, storedRows, storedColumns;
  bool patch = false; // the patch embedding, whose rows the writer reorders
  uint64_t offset = 0;
  std::vector<Input> inputs{};
  bool stacked = false;
  // A projection's matrix, which its tower reads as quantized planes too
  // (ops::DenseWeights::quantized); and stored so, when its inputs are all
  // Q8_0 or all Q4_1, of whole 64-row plane tiles and unpadded columns of
  // whole blocks: the planes of planeFormat (GGUF_FMT_Q80 or GGUF_FMT_Q41).
  bool projection = false;
  bool quantizedPlanes = false;
  uint32_t planeFormat = GGUF_FMT_Q80;
  // Checkpoint layouts only. Interleave the two halves of each Q/K
  // head, and transpose [frame, channel, pixel] patch columns.
  uint32_t splitHead = 0;
  bool frameChannelPatch = false;
  // An MLX affine matrix's code width (Gemma 4's projector): its inputs are
  // its U32 codes, BF16 scales and BF16 biases, which the writer dequantizes
  // (scale x code + bias in fp32) and rounds to the nearest BF16.
  uint32_t affineBits = 0;
};

// The header (magic, block count, file kind 0) in a 16 KiB block, then
// 16 KiB-aligned sections.
struct Plan {
  uint32_t depth = 0, patchSize = 0;
  uint64_t bytes = 0;
  std::vector<Section> sections;
};

// The bytes a section takes from its offset: rows x storedColumns BF16
// values, or a quantized matrix's descriptor, plane0 and meta sections, each
// 16 KiB aligned.
[[nodiscard]] uint64_t sectionBytes(const Section &s);
// The offsets of a quantized matrix's plane0 and meta sections.
[[nodiscard]] std::pair<uint64_t, uint64_t> planeOffsets(const Section &s);
// Sets each section's offset, one after another from the header's 16 KiB
// block, each 16 KiB aligned, and the plan's bytes.
void placeSections(Plan &plan);
// Marks each projection whose inputs are all of one of a tower's quantized
// `formats` (GGUF_FMT_Q80, GGUF_FMT_Q41: the planes the writer writes) as
// stored so (quantizedPlanes, planeFormat) and places the sections again;
// throws, naming it, for an input of those types in any other section.
void placeQuantizedMatrices(Plan &plan, std::span<const uint32_t> formats);

// A GGUF tower's sections in file order, each with the mmproj tensors it is
// written from: none for a zero bias, several stacked (Section::stacked), or
// a patch embedding's two frames (Section::patch).
struct PlannedSections {
  struct Planned {
    Section section;
    std::vector<std::string> tensors;
  };
  std::vector<Planned> sections;

  // A section of rows x columns values (one column: a vector's), stored
  // with zero columns to storedColumns (0: none), from `tensors`, stacked
  // where they are several.
  void add(std::vector<std::string> tensors, std::string label, uint32_t rows, uint32_t columns = 1,
           uint32_t storedColumns = 0, bool projection = false);
  // A projection's matrix, which may be stored as quantized planes
  // (placeQuantizedMatrices), then its bias: LABEL.weight and LABEL.bias,
  // from `weights` and `biases`, or zeros where `biases` is empty.
  void affine(std::vector<std::string> weights, std::vector<std::string> biases, const std::string &label,
              uint32_t rows, uint32_t columns);
  // A LayerNorm's weight and bias of `width`: NAME.weight and NAME.bias.
  void norm(const std::string &name, uint32_t width);
  // The plan of its sections, placed and bound to no source.
  [[nodiscard]] Plan plan(uint32_t depth, uint32_t patchSize) const;
};

// Binds every section of plan, `planned`'s, to its tensors in gguf, a clip
// mmproj whose every tensor the tower uses: of its shape (a patch embedding
// frame's [patch-col, patch-row, channel, output] in GGUF order, a stacked
// part's rows of its section's), BF16, F16 or F32, or of one of the tower's
// quantized `formats` in a matrix's rows of whole blocks, which a projection
// stores as their planes (placeQuantizedMatrices). Throws naming a tensor
// it refuses, or one the tower does not use.
void bindPlannedSections(const GgufFile &gguf, const PlannedSections &planned, std::span<const uint32_t> formats,
                         uint32_t patchSize, Plan &plan);

// A GGUF tower's weights read back from its image, a section at a time in
// its plan's order (WeightFile::section).
class ImageReader {
public:
  ImageReader(WeightFile &file, const Plan &plan, uint32_t hiddenSize);

  // rows x columns BF16 values.
  [[nodiscard]] metal::MetalBuffer values(uint64_t rows, uint64_t columns, std::string_view label);
  // A projection of output x input and its bias: the planes of its format
  // where the plan stores its section, `section`, so; BF16 values otherwise.
  [[nodiscard]] ops::DenseWeights affine(uint32_t output, uint32_t input, std::string_view label,
                                         std::string_view section = {});
  // A LayerNorm's weight and bias over the tower's width.
  [[nodiscard]] ops::LayerNormWeights norm(std::string_view label);

private:
  WeightFile &file_;
  uint32_t hiddenSize_;
  // The format of each section stored as planes, by its name.
  std::map<std::string, uint32_t, std::less<>> planes_;
};

// The metadata every clip mmproj of a tower of this layout states alike,
// whatever its projector: the architecture and its projector type, under
// `typeKey` (its converter's: clip.projector_type or
// clip.vision.projector_type), its sizes, its LayerNorm epsilon (an F32, the
// tower's `epsilon`) and its normalization (mean and deviation 0.5, x / 127.5
// - 1 on the 0-255 scale); throws naming what differs. Each tower checks the
// keys of its own projector after it.
void requireClipMetadata(const GgufFile &gguf, std::string_view typeKey, std::string_view projectorType,
                         const ops::VisionLayout &layout, double epsilon);

// Each section of a bound plan and the format it loads in, Q8_0 or Q4_1
// planes or BF16 values, with its shape, one line each: what its image's
// record names (WeightFileRecord::formats).
[[nodiscard]] std::string imageFormats(const Plan &plan);

// Writes every byte of a bound plan into destination, which is its size.
void writeVision(std::span<uint8_t> destination, const Plan &plan);

} // namespace splash::model::vision

#pragma once

// The image of a vision tower (MDFV0001), as its tower plans it from a
// safetensors checkpoint or a GGUF mmproj (Qwen's in model/VisionLoader.cpp,
// Inkling's in model/InklingVision.cpp), and its writer. A section is BF16
// values: a BF16 tensor is copied; an F32 or F16 tensor is converted only
// when every value is exactly a BF16, and loading fails otherwise. A
// projection's matrix whose inputs are all Q8_0 (an Inkling or Muse Glimmer
// mmproj's) is that Q8_0 tensor as a GGUF image holds one
// (model/GgufImageLayout.hpp): a descriptor, then its plane0 and meta
// sections, each block's 32 codes and its F16 scale byte for byte
// (Section::q8Planes). An Inkling mmproj's other Q8_0 tensors, a vector, a
// table or one of q, k and v beside another type, are refused. A section that
// rounds (Section::rounds, Muse Glimmer's of an mmproj) takes values that are
// not exactly BF16 rounded to the nearest, and GGML's Q4_K and Q6_K rows, and
// Q8_0 rows of a matrix that takes no planes, dequantized and rounded so.

#include "model/WeightSource.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
class SafetensorsCheckpoint;
}

namespace splash::model::vision {

// The prefixes a safetensors checkpoint gives a vision tower's tensors, any
// family's: MLX's vision_tower.*, transformers' model.visual.* (as Model
// Optimizer keeps a Qwen tower, and Inkling 2's release its own),
// transformers' model.vision_tower.* (mlx-community's Qwen4-35B-A3B
// conversions, Inkling 2's MLX conversions), MLX-LM's visual.*
// (ukisai/Swift-1.5-4bit-MLX) and Muse Glimmer's adapter and projection
// after its tower, vision_adapter.* and vision_projection.* (the original's
// under model.). No target's tensor has one: the installer asks for them
// (the engine's model-check) to tell the tower's shards from the target's.
inline constexpr std::string_view kCheckpointPrefixes[] = {"vision_tower.",         "model.visual.",
                                                          "model.vision_tower.",   "visual.",
                                                          "vision_adapter.",       "vision_projection.",
                                                          "model.vision_adapter.", "model.vision_projection."};

// The checkpoint's tower tensor `name`, which preparation reads: refused
// where its module is quantized, which keeps its scales beside its packed
// weight (MLX's .scales, as GPTQ's and AWQ's; Model Optimizer's
// .weight_scale, as compressed-tensors'; a fine-grained FP8 checkpoint's
// block scales' inverses, .weight_scale_inv), or where it is missing.
[[nodiscard]] const SourceTensor &checkpointTensor(const SafetensorsCheckpoint &checkpoint, const std::string &name);

// A source tensor and the name it has in its file. A tensor whose rows are
// in llama.cpp's interleaved RoPE order (a Muse Glimmer mmproj's q and k)
// names its heads' rows, which the writer puts back in halves: row
// (head, 2 j + p) of the source is row (head, p * interleavedHead / 2 + j)
// of the image.
struct Input {
  std::string name;
  SourceTensor tensor;
  uint32_t interleavedHead = 0;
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
  // A projection's matrix, which its tower reads as Q8_0 planes too
  // (ops::DenseWeights::quantized); and stored so, when its inputs are all
  // Q8_0, of whole 64-row plane tiles and unpadded columns of whole blocks.
  bool projection = false;
  bool q8Planes = false;
  // mergeChannels permutes a row's columns from mlx-vlm's channel-major
  // pixel shuffle, column c * 4 + s, to the image's [patch][channel], column
  // s * mergeChannels + c (Muse Glimmer's adapter).
  uint32_t mergeChannels = 0;
  // Values that are not exactly BF16 are rounded to the nearest one, and
  // GGML blocks dequantized: a Muse Glimmer mmproj's patch embedding, which
  // llama.cpp's converter writes as the F32 sum of its frames, and its
  // K-quant matrices and Q8_0 ones that take no planes (its adapter's first
  // and its projection).
  bool rounds = false;
};

// The header (magic, block count, file kind 0) in a 16 KiB block, then
// 16 KiB-aligned sections.
struct Plan {
  uint32_t depth = 0, patchSize = 0;
  uint64_t bytes = 0;
  std::vector<Section> sections;
};

// The bytes a section takes from its offset: rows x storedColumns BF16
// values, or a Q8_0 matrix's descriptor, plane0 and meta sections, each
// 16 KiB aligned.
[[nodiscard]] uint64_t sectionBytes(const Section &s);
// The offsets of a Q8_0 matrix's plane0 and meta sections.
[[nodiscard]] std::pair<uint64_t, uint64_t> q8PlaneOffsets(const Section &s);
// Sets each section's offset, one after another from the header's 16 KiB
// block, each 16 KiB aligned, and the plan's bytes.
void placeSections(Plan &plan);
// Marks each projection whose inputs are all Q8_0, in a shape of whole plane
// tiles, as stored so (q8Planes) and places the sections again.
void placeQ8Planes(Plan &plan);
// placeQ8Planes, then throws, naming it, for a Q8_0 input of any other
// section.
void placeQ8Matrices(Plan &plan);

// Each section of a bound plan and the format it loads in, Q8_0 planes or
// BF16 values, with its shape, one line each: what its image's record names
// (WeightFileRecord::formats).
[[nodiscard]] std::string imageFormats(const Plan &plan);

// Writes every byte of a bound plan into destination, which is its size.
void writeVision(std::span<uint8_t> destination, const Plan &plan);

// The BF16 bits of `count` values, whole blocks, of a row of GGML's Q8_0,
// Q4_K or Q6_K (dtype as GGUF names it): each value as llama.cpp's
// dequantize_row_* computes it in fp32, rounded to the nearest BF16.
void dequantizeGgmlRow(std::string_view dtype, const uint8_t *source, uint16_t *destination, uint64_t count);

} // namespace splash::model::vision

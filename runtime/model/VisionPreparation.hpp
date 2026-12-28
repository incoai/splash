#pragma once

// The weight image of a vision tower: its plan, writer and reader. A section holds BF16 values or a projection's
// quantized planes; an F16 or F32 tensor loads only when every value is exactly a BF16.

#include "metal/abi/QuantFormat.h"
#include "model/GgufImage.hpp"
#include "model/WeightSource.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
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

// The name prefixes of a vision tower, its adapter and its projection in any family's checkpoint. No target's tensor
// has one, which is how the installer tells the tower's shards from the target's.
inline constexpr std::string_view kCheckpointPrefixes[] = {
    "vision_tower.",         "model.visual.",           "model.vision_tower.",   "visual.",
    "model.vision_adapter.", "model.vision_projection.", "vision_adapter.",       "vision_projection.",
    "multi_modal_projector.", "model.multi_modal_projector."};

// A source tensor, named as in its file.
struct Input {
  std::string name;
  SourceTensor tensor;
  // GGUF_FMT_*; GGUF_FMT_COUNT for BF16, F16 or F32 values.
  uint32_t format = GGUF_FMT_COUNT;
  // For a checkpoint's quantized tensor: a scale and a minimum per `group` values, apart from the codes, which are
  // then a little-endian bit string in column order.
  SourceTensor scale{}, minimum{};
  uint32_t group = 32;
  // Interleaves the halves of each head of this many rows, as a checkpoint stores q and k. 0: as stored.
  uint32_t splitHead = 0;
};

// A checkpoint's tower tensors by name; it records which were read.
class CheckpointTensors final {
public:
  explicit CheckpointTensors(const SafetensorsCheckpoint &checkpoint) : checkpoint_(checkpoint) {}

  // Accepts one of `shapes`: plain values, or MLX's affine quantization of a [rows, columns] matrix, whose F16 scales
  // round to bf16 unless the codes are 4-bit. Throws, naming the difference, for anything else.
  [[nodiscard]] Input input(const std::string &name, std::initializer_list<std::vector<uint64_t>> shapes);
  [[nodiscard]] const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape,
                                            std::string_view dtype);
  // Throws unless every tensor with one of these prefixes was read: one the tower does not take would change it.
  void requireAllRead(std::span<const std::string_view> prefixes) const;

private:
  const SafetensorsCheckpoint &checkpoint_;
  std::set<std::string, std::less<>> read_;
};

// rows x columns values, stored as storedRows x storedColumns with zero padding. Without inputs it is all zero;
// `stacked` inputs follow one another, each with an equal share of the rows.
struct Section {
  // A Qwen tensor's names in either source. Other towers use gguf alone, for the tensor's name or a label.
  std::string mlx, gguf;
  uint32_t rows, columns, storedRows, storedColumns;
  bool patch = false; // the patch embedding, whose rows the writer reorders
  uint64_t offset = 0;
  std::vector<Input> inputs{};
  bool stacked = false;
  // The side of a merger convolution, whose [channel, row, column] rows the writer reorders to [row, column, channel];
  // 0 for a matrix.
  uint32_t kernel = 0;
  // A matrix that the tower can also read as quantized planes. planeFormat is GGUF_FMT_COUNT for BF16 values.
  bool projection = false;
  uint32_t planeFormat = GGUF_FMT_COUNT;
  [[nodiscard]] bool quantizedPlanes() const noexcept { return planeFormat != GGUF_FMT_COUNT; }
  // A checkpoint's: transposes [frame, channel, pixel] patch columns.
  bool frameChannelPatch = false;
  // The mmproj tensors it is written from; none for a zero bias.
  std::vector<std::string> tensors{};
};

// A 16 KiB header block (magic, block count, file kind 0), then sections aligned to 16 KiB.
struct Plan {
  uint32_t depth = 0, patchSize = 0;
  uint64_t bytes = 0;
  std::vector<Section> sections;
};

// From the section's offset; a quantized matrix's descriptor and planes are each aligned to 16 KiB.
[[nodiscard]] uint64_t sectionBytes(const Section &s);
// plane1 is empty for a format without one.
struct PlaneOffsets {
  uint64_t plane0, plane1, meta;
};
[[nodiscard]] PlaneOffsets planeOffsets(const Section &s);
void placeSections(Plan &plan);
// Split where the inputs' formats differ. Throws, naming it, for a quantized input that cannot be stored.
void placeQuantizedMatrices(Plan &plan);

// A GGUF tower's sections in file order.
struct PlannedSections {
  std::vector<Section> sections;

  // One column for a vector; a storedColumns of 0 adds no padding; several tensors are stacked.
  void add(std::vector<std::string> tensors, std::string label, uint32_t rows, uint32_t columns = 1,
           uint32_t storedColumns = 0, bool projection = false);
  // LABEL.weight, which may be stored as quantized planes, and LABEL.bias, which is zero where `biases` is empty.
  void affine(std::vector<std::string> weights, std::vector<std::string> biases, const std::string &label,
              uint32_t rows, uint32_t columns);
  // NAME.weight and NAME.bias.
  void norm(const std::string &name, uint32_t width);
  // Placed, but bound to no source.
  [[nodiscard]] Plan plan(uint32_t depth, uint32_t patchSize) const;
};

// Throws, naming it, for a tensor of a shape or format the tower does not take, or that it does not use, but for one
// named `unread`.
void bindPlannedSections(const GgufFile &gguf, std::span<const uint32_t> formats, Plan &plan,
                         std::string_view unread = {});

// Reads a tower's weights back, one section at a time in its plan's order. The plan must outlive it.
class ImageReader {
public:
  ImageReader(WeightFile &file, const Plan &plan, uint32_t hiddenSize);

  [[nodiscard]] metal::MetalBuffer values(uint64_t rows, uint64_t columns, std::string_view label);
  // BF16 values, or the planes of the sections named `section`, in order.
  [[nodiscard]] ops::DenseWeights affine(uint32_t output, uint32_t input, std::string_view label,
                                         std::string_view section = {});
  [[nodiscard]] ops::LayerNormWeights norm(std::string_view label);

private:
  WeightFile &file_;
  uint32_t hiddenSize_;
  // Projections with any section stored as planes, by name.
  std::map<std::string, std::vector<const Section *>, std::less<>> planes_;
};

// Throws, naming what differs. `typeKey`, the projector type's key, depends on the converter. A mean and a deviation a
// channel, of pixels in [0, 1].
void requireClipMetadata(const GgufFile &gguf, std::string_view typeKey, std::string_view projectorType,
                         const ops::VisionLayout &layout, double epsilon,
                         const std::array<double, 3> &mean = {0.5, 0.5, 0.5},
                         const std::array<double, 3> &deviation = {0.5, 0.5, 0.5});

// One line per section, with its load format and shape, for the image's record.
[[nodiscard]] std::string imageFormats(const Plan &plan);

[[nodiscard]] std::vector<gguf::Fill> parsedBytes(const Plan &plan);

// `destination` must have exactly the plan's size.
void writeVision(std::span<uint8_t> destination, const Plan &plan);

} // namespace splash::model::vision

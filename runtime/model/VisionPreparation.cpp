#include "model/VisionPreparation.hpp"
#include "Bfloat16.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <span>

namespace splash::model::vision {
namespace {

// The values of a Q8_0 or Q4_1 block: one group of 32 of its planes.
constexpr uint64_t kBlockValues = 32;

// The source bytes of `columns` values of a BF16, F16 or F32 tensor.
uint64_t sourceBytes(const SourceTensor &tensor, uint64_t columns) {
  return columns * (tensor.dtype == "F32" ? 4 : 2);
}

// Converts count values of a BF16, F16 or F32 tensor to BF16 bits. False when
// a value is not exactly a BF16.
bool convert(const SourceTensor &tensor, const uint8_t *source, uint16_t *destination, uint64_t count) {
  if (tensor.dtype == "BF16") {
    std::memcpy(destination, source, count * kBFloat16Bytes);
    return true;
  }
  for (uint64_t i = 0; i < count; ++i) {
    float value;
    if (tensor.dtype == "F32") {
      std::memcpy(&value, source + i * 4, 4);
    } else {
      _Float16 half;
      std::memcpy(&half, source + i * 2, 2);
      value = static_cast<float>(half);
    }
    const auto bits = exactBfloat16(value);
    if (!bits) return false;
    destination[i] = *bits;
  }
  return true;
}

// A quantized matrix's planes (metal/abi/QuantFormat.h): its codes, and its
// scales (and a Q4_1 block's offsets).
GgufPlaneBytes planeBytes(const Section &s) { return ggufPlaneBytes(kQuantFormats[s.planeFormat], s.rows, s.columns); }

// Source bytes and patch values of one task.
struct Staging {
  std::vector<uint8_t> source;
  std::vector<uint16_t> values;
};

// A block's codes into its plane0 record, as gguf_repack writes them: a Q8_0
// block's 32 codes, after its scale, at their chunk-order slots (quant_slot);
// a Q4_1 block's 32 4-bit codes, the low nibbles of its 16 bytes after its
// scale and offset first, as pair words (gguf_store_pairs: word c holds
// slots 8c..8c+7, slot 8c + i at bit 16 (i % 2) + 4 (i / 2)).
void writeCodes(uint32_t format, const uint8_t *block, uint8_t *record) {
  if (format == GGUF_FMT_Q80) {
    for (uint32_t e = 0; e < kBlockValues; ++e) record[quant_slot(e)] = block[2 + e];
    return;
  }
  uint8_t slots[kBlockValues];
  for (uint32_t l = 0; l < kBlockValues / 2; ++l) {
    slots[quant_slot(l)] = block[4 + l] & 0x0F;
    slots[quant_slot(16 + l)] = block[4 + l] >> 4;
  }
  for (uint32_t c = 0; c < 4; ++c) {
    uint32_t word = 0;
    for (uint32_t i = 0; i < 8; ++i) word |= uint32_t{slots[8 * c + i]} << ((i & 1) * 16 + 4 * (i >> 1));
    std::memcpy(record + 4 * c, &word, 4);
  }
}

// The tasks that write a quantized matrix's planes from its rows' blocks, in
// batches of whole rows: block g of section row n is plane record
// quant_tile_index(n, g, G), its codes (writeCodes) and its meta, the
// block's scale (and a Q4_1 block's offset after it) byte for byte, as
// gguf_repack writes a tensor of its format.
void addPlaneTasks(uint8_t *image, const Section &s, std::vector<std::function<void(Staging &)>> &tasks) {
  const QuantFormat &format = kQuantFormats[s.planeFormat];
  const auto parts = static_cast<uint32_t>(s.inputs.size());
  const uint32_t partRows = s.rows / parts, groups = s.columns / kBlockValues;
  const uint64_t rowBytes = uint64_t{groups} * format.block_bytes;
  const auto [plane0, meta] = planeOffsets(s);
  const auto batchRows = static_cast<uint32_t>(std::clamp<uint64_t>(kLoadStepBytes / rowBytes, 1, partRows));
  for (uint32_t part = 0; part < parts; ++part)
    for (uint32_t row = 0; row < partRows; row += batchRows) {
      const uint32_t count = std::min(batchRows, partRows - row);
      tasks.push_back([&s, image, plane0, meta, part, partRows, row, count, groups, rowBytes](Staging &staging) {
        const QuantFormat &format = kQuantFormats[s.planeFormat];
        const Input &in = s.inputs[part];
        if (staging.source.size() < count * rowBytes) staging.source.resize(count * rowBytes);
        in.tensor.read(row * rowBytes, std::span(staging.source).first(count * rowBytes));
        for (uint32_t r = 0; r < count; ++r) {
          const uint32_t n = part * partRows + row + r;
          for (uint32_t g = 0; g < groups; ++g) {
            const uint8_t *block = staging.source.data() + r * rowBytes + g * format.block_bytes;
            const uint64_t record = quant_tile_index(n, g, groups);
            writeCodes(s.planeFormat, block, image + plane0 + record * format.plane0_bytes);
            std::memcpy(image + meta + record * format.meta_bytes, block, format.meta_bytes);
          }
        }
      });
    }
}

// The tasks that write a section in batches of whole rows converted to BF16.
// The image's patch embedding orders a row [channel, frame, patch-row,
// patch-col], over the frames its width holds (Qwen's two, Inkling's one);
// MLX and transformers' linear patch embeddings store [frame, patch-row,
// patch-col, channel] and GGUF one [channel, patch-row, patch-col] tensor per
// frame. A stacked section's inputs each write their rows of it in turn.
// Padded columns are zero; padded rows are not written.
void addSectionTasks(uint8_t *image, const Section &s, uint32_t pixels,
                     std::vector<std::function<void(Staging &)>> &tasks) {
  if (s.inputs.empty()) return;
  const auto frames = static_cast<uint32_t>(s.stacked ? 1 : s.inputs.size());
  const auto parts = static_cast<uint32_t>(s.stacked ? s.inputs.size() : 1);
  const uint32_t columns = s.columns / frames, partRows = s.rows / parts;
  uint64_t widest = 0;
  for (const auto &in : s.inputs) widest = std::max(widest, sourceBytes(in.tensor, columns));
  const uint64_t stagedRowBytes = widest + (s.patch ? uint64_t(s.columns) * kBFloat16Bytes : 0);
  const auto batchRows = static_cast<uint32_t>(std::clamp<uint64_t>(kLoadStepBytes / stagedRowBytes, 1, partRows));
  for (uint32_t part = 0; part < parts; ++part) {
    for (uint32_t row = 0; row < partRows; row += batchRows) {
      const uint32_t count = std::min(batchRows, partRows - row);
      auto *output =
          reinterpret_cast<uint16_t *>(image + s.offset) + (uint64_t(part) * partRows + row) * s.storedColumns;
      tasks.push_back([&s, pixels, frames, columns, part, row, count, output](Staging &staging) {
        // Converts count rows of one input to rows of stride BF16 values.
        const auto convertRows = [&](const Input &in, uint16_t *to, uint32_t stride) {
          const uint64_t bytes = sourceBytes(in.tensor, columns);
          if (staging.source.size() < count * bytes) staging.source.resize(count * bytes);
          in.tensor.read(row * bytes, std::span(staging.source).first(count * bytes));
          for (uint32_t r = 0; r < count; ++r)
            if (!convert(in.tensor, staging.source.data() + r * bytes, to + uint64_t(r) * stride, columns))
              throw WeightStoreError("vision tensor " + in.name + " in " + in.tensor.file->path().string() +
                                     " is not exactly representable in BF16");
        };
        if (!s.patch) {
          convertRows(s.inputs[part], output, s.storedColumns);
        } else {
          if (staging.values.size() < uint64_t(count) * s.columns) staging.values.resize(uint64_t(count) * s.columns);
          uint16_t *values = staging.values.data();
          for (uint32_t frame = 0; frame < frames; ++frame)
            convertRows(s.inputs[frame], values + uint64_t(frame) * count * columns, columns);
          const uint32_t patchFrames = s.columns / (ops::kImageChannels * pixels);
          for (uint32_t r = 0; r < count; ++r)
            for (uint32_t c = 0; c < s.columns; ++c) {
              const uint32_t channel = c / (patchFrames * pixels), frame = c / pixels % patchFrames,
                             pixel = c % pixels;
              output[uint64_t(r) * s.storedColumns + c] =
                  frames == 1 ? values[uint64_t(r) * columns + (uint64_t(frame) * pixels + pixel) * 3 + channel]
                              : values[(uint64_t(frame) * count + r) * columns + uint64_t(channel) * pixels + pixel];
            }
        }
        for (uint32_t r = 0; r < count; ++r)
          std::fill_n(output + uint64_t(r) * s.storedColumns + s.columns, s.storedColumns - s.columns, uint16_t{0});
      });
    }
  }
}

} // namespace

const SourceTensor &checkpointTensor(const SafetensorsCheckpoint &checkpoint, const std::string &name) {
  const std::string stem = name.substr(0, name.rfind('.'));
  for (const char *suffix : {".scales", ".weight_scale", ".weight_scale_inv"})
    if (const SourceTensor *quantized = checkpoint.find(stem + suffix))
      throw WeightStoreError("the vision tower is quantized (" + stem + suffix + " in " +
                             quantized->file->path().string() + "); preparation needs BF16, F16 or F32 vision weights");
  return checkpoint.require(name);
}

uint64_t sectionBytes(const Section &s) {
  if (!s.quantizedPlanes) return uint64_t(s.storedRows) * s.storedColumns * kBFloat16Bytes;
  return planeOffsets(s).second + planeBytes(s).meta - s.offset;
}

std::pair<uint64_t, uint64_t> planeOffsets(const Section &s) {
  const uint64_t plane0 = alignWeightOffset(s.offset + GgufTensorDescriptor::kBytes);
  return {plane0, alignWeightOffset(plane0 + planeBytes(s).plane0)};
}

void placeSections(Plan &plan) {
  uint64_t at = kWeightFileAlignment;
  for (Section &s : plan.sections) {
    s.offset = at;
    at = alignWeightOffset(at + sectionBytes(s));
  }
  plan.bytes = at;
}

// Whether a projection's shape takes the planes of `format`: unpadded
// columns of whole pairs of blocks (a 64-input span, ggufColumnUnit) and each
// of its `parts` stacked tensors whole 64-row plane tiles.
bool planeShape(const Section &s, size_t parts, uint32_t format) {
  return s.projection && parts && s.storedColumns == s.columns && s.rows / parts % QUANT_TILE_ROWS == 0 &&
         s.columns % ggufColumnUnit(kQuantFormats[format]) == 0;
}

void requireClipMetadata(const GgufFile &gguf, std::string_view typeKey, std::string_view projectorType,
                         const ops::VisionLayout &layout, double epsilon) {
  const GgufMetadata &metadata = gguf.metadata();
  if (metadata.architecture() != "clip" || metadata.stringValue(typeKey) != projectorType)
    throw WeightStoreError("unsupported vision GGUF architecture");
  for (const auto &[key, expected] : std::initializer_list<std::pair<const char *, uint64_t>>{
           {"clip.vision.projection_dim", layout.outputHiddenSize},
           {"clip.vision.patch_size", layout.patchSize},
           {"clip.vision.embedding_length", layout.hiddenSize},
           {"clip.vision.feed_forward_length", layout.intermediateSize},
           {"clip.vision.block_count", layout.depth},
           {"clip.vision.attention.head_count", layout.heads},
           {"clip.vision.spatial_merge_size", layout.spatialMerge}})
    if (metadata.unsignedValue(key) != expected) throw WeightStoreError(std::string("vision metadata mismatch: ") + key);
  // GGUF states the epsilon as an F32.
  const auto stated = metadata.floatValue("clip.vision.attention.layer_norm_epsilon");
  if (!stated || !std::isfinite(*stated) || static_cast<float>(*stated) != static_cast<float>(epsilon))
    throw WeightStoreError("vision LayerNorm epsilon mismatch");
  for (const char *key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
    const auto values = gguf.numericArray(key);
    if (!values || values->size() != 3 ||
        !std::all_of(values->begin(), values->end(), [](double x) { return x == 0.5; }))
      throw WeightStoreError("vision image normalization mismatch");
  }
}

void placeQuantizedMatrices(Plan &plan) {
  // The quantized types preparation reads, and the planes of each.
  const auto format = [](const Input &in) {
    return in.tensor.dtype == "Q8_0" ? GGUF_FMT_Q80 : in.tensor.dtype == "Q4_1" ? GGUF_FMT_Q41 : GGUF_FMT_COUNT;
  };
  for (Section &s : plan.sections) {
    const uint32_t first = s.inputs.empty() ? GGUF_FMT_COUNT : format(s.inputs.front());
    const auto same = [&](const Input &in) { return format(in) == first; };
    s.quantizedPlanes = first != GGUF_FMT_COUNT && planeShape(s, s.inputs.size(), first) &&
                        std::all_of(s.inputs.begin(), s.inputs.end(), same);
    if (s.quantizedPlanes) {
      s.planeFormat = first;
      continue;
    }
    for (const Input &in : s.inputs)
      if (format(in) != GGUF_FMT_COUNT)
        throw WeightStoreError("vision tensor " + in.name + " in " + in.tensor.file->path().string() + " is " +
                               in.tensor.dtype + "; preparation reads " + in.tensor.dtype +
                               " only as a projection's planes: a matrix of whole 64-row tiles and 64-value spans, "
                               "its q, k and v all " + in.tensor.dtype);
  }
  placeSections(plan);
}

std::string imageFormats(const Plan &plan) {
  std::string result;
  for (const Section &s : plan.sections)
    result += (s.gguf.empty() ? s.mlx : s.gguf) +
              (s.quantizedPlanes ? " " + std::string(kQuantFormats[s.planeFormat].name) + " " : std::string(" bf16 ")) +
              std::to_string(s.rows) + "x" + std::to_string(s.columns) + "\n";
  return result;
}

void writeVision(std::span<uint8_t> destination, const Plan &plan) {
  if (destination.size() != plan.bytes) throw WeightStoreError("vision image destination size differs");
  const auto header = weightFileHeader(kVisionMagic, plan.depth, 0);
  std::vector<std::pair<uint64_t, uint64_t>> extents{{0, header.size()}};
  for (const auto &s : plan.sections) {
    if (s.inputs.empty()) continue;
    if (!s.quantizedPlanes) {
      extents.emplace_back(s.offset, uint64_t(s.rows) * s.storedColumns * kBFloat16Bytes);
      continue;
    }
    const GgufPlaneBytes planes = planeBytes(s);
    const auto [plane0, meta] = planeOffsets(s);
    const QuantFormat &f = kQuantFormats[s.planeFormat];
    const GgufTensorDescriptor descriptor{f.ggml_type,   s.rows,        s.columns, f.plane0_bytes, f.plane1_bytes,
                                          f.meta_bytes,  f.meta_groups, planes.plane0, 0,          planes.meta};
    const auto bytes = descriptor.encode();
    std::memcpy(destination.data() + s.offset, bytes.data(), bytes.size());
    extents.insert(extents.end(), {{s.offset, bytes.size()}, {plane0, planes.plane0}, {meta, planes.meta}});
  }
  zeroUnwritten(destination, std::move(extents));
  std::memcpy(destination.data(), header.data(), header.size());
  std::vector<std::function<void(Staging &)>> tasks;
  for (const auto &s : plan.sections) {
    if (s.quantizedPlanes) addPlaneTasks(destination.data(), s, tasks);
    else addSectionTasks(destination.data(), s, plan.patchSize * plan.patchSize, tasks);
  }
  std::vector<Staging> staging(loadThreads());
  parallelFor(tasks.size(), [&](size_t index, unsigned thread) { tasks[index](staging[thread]); });
}

} // namespace splash::model::vision

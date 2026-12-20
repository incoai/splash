#include "model/VisionPreparation.hpp"
#include "Bfloat16.hpp"
#include "Checked.hpp"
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
#include <set>
#include <span>
#include <stdexcept>

namespace splash::model::vision {
namespace {

// The values of a Q8_0 or Q4_1 block: one group of 32 of its planes.
constexpr uint64_t kBlockValues = 32;

// The GGUF type of a format's tensors (Q8_0, Q4_1).
std::string typeName(uint32_t format) { return ggmlTypeName(kQuantFormats[format].ggml_type); }

// The format among a tower's quantized `formats` whose GGUF type a tensor of
// `dtype` is, GGUF_FMT_COUNT for none: how the binding and the placement
// both read a tensor's type.
uint32_t quantizedFormat(std::span<const uint32_t> formats, std::string_view dtype) {
  const auto found = std::ranges::find_if(formats, [&](uint32_t f) { return typeName(f) == dtype; });
  return found == formats.end() ? uint32_t{GGUF_FMT_COUNT} : *found;
}

// The shape a tensor of the section has in GGUF order (row length first): a
// patch embedding frame's [patch-col, patch-row, channel, output], a stacked
// part's rows of the section's, a vector's.
std::vector<uint64_t> tensorShape(const Section &s, uint32_t parts, uint32_t patchSize) {
  if (s.gguf == "v.patch_embd.weight") return {patchSize, patchSize, 3, s.rows};
  const uint64_t rows = s.rows / parts;
  if (s.columns == 1) return {rows};
  if (rows == 1) return {s.columns};
  return {s.columns, rows};
}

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
  std::vector<uint8_t> source, scales, minima;
  std::vector<uint16_t> values;
};

// Checkpoint Q and K store the first component of every rotation
// pair, then every second component. The kernel reads adjacent pairs.
uint32_t imageRow(const Section &s, uint32_t row) {
  if (!s.splitHead) return row;
  const uint32_t within = row % s.splitHead, half = s.splitHead / 2;
  return row - within + 2 * (within % half) + within / half;
}

// GGUF Q4_1 packs columns i and i+16 together. Packed checkpoints
// pair adjacent columns, low nibble first. Both write the same planes.
void writeCodes(uint32_t format, const uint8_t *codes, bool adjacent, uint8_t *record) {
  if (format == GGUF_FMT_Q80) {
    for (uint32_t e = 0; e < kBlockValues; ++e) record[quant_slot(e)] = codes[e];
    return;
  }
  uint8_t slots[kBlockValues];
  for (uint32_t l = 0; l < kBlockValues / 2; ++l) {
    slots[quant_slot(adjacent ? 2 * l : l)] = codes[l] & 0x0F;
    slots[quant_slot(adjacent ? 2 * l + 1 : 16 + l)] = codes[l] >> 4;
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
        const auto read = [&](const SourceTensor &tensor, uint64_t stride, std::vector<uint8_t> &bytes) {
          if (bytes.size() < count * stride) bytes.resize(count * stride);
          tensor.read(row * stride, std::span(bytes).first(count * stride));
        };
        const bool separate = in.scale.file != nullptr;
        const uint32_t codeBytes = format.block_bytes - format.meta_bytes;
        if (separate) {
          read(in.tensor, uint64_t{groups} * codeBytes, staging.source);
          read(in.scale, 2 * groups, staging.scales);
          if (in.minimum.file) read(in.minimum, 2 * groups, staging.minima);
        } else {
          read(in.tensor, rowBytes, staging.source);
        }
        for (uint32_t r = 0; r < count; ++r) {
          const uint32_t n = part * partRows + imageRow(s, row + r);
          for (uint32_t g = 0; g < groups; ++g) {
            const uint64_t index = uint64_t{r} * groups + g;
            const uint64_t record = quant_tile_index(n, g, groups);
            uint8_t *metadata = image + meta + record * format.meta_bytes;
            const uint8_t *codes;
            if (separate) {
              codes = staging.source.data() + index * codeBytes;
              std::memcpy(metadata, staging.scales.data() + 2 * index, 2);
              if (in.minimum.file) std::memcpy(metadata + 2, staging.minima.data() + 2 * index, 2);
            } else {
              const uint8_t *block = staging.source.data() + index * format.block_bytes;
              std::memcpy(metadata, block, format.meta_bytes);
              codes = block + format.meta_bytes;
            }
            writeCodes(s.planeFormat, codes, separate, image + plane0 + record * format.plane0_bytes);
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
    auto *output = reinterpret_cast<uint16_t *>(image + s.offset) + uint64_t{part} * partRows * s.storedColumns;
    for (uint32_t row = 0; row < partRows; row += batchRows) {
      const uint32_t count = std::min(batchRows, partRows - row);
      tasks.push_back([&s, pixels, frames, columns, part, row, count, output](Staging &staging) {
        // Converts count rows of one input to rows of stride BF16 values.
        const auto convertRows = [&](const Input &in, uint16_t *to, uint32_t stride) {
          const uint64_t bytes = sourceBytes(in.tensor, columns);
          if (staging.source.size() < count * bytes) staging.source.resize(count * bytes);
          in.tensor.read(row * bytes, std::span(staging.source).first(count * bytes));
          for (uint32_t r = 0; r < count; ++r) {
            const uint64_t target = s.patch ? r : imageRow(s, row + r);
            if (!convert(in.tensor, staging.source.data() + r * bytes, to + target * stride, columns))
              throw WeightStoreError("vision tensor " + in.name + " in " + in.tensor.file->path().string() +
                                     " is not exactly representable in BF16");
          }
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
              const uint64_t source = s.frameChannelPatch ? (frame * 3 + channel) * pixels + pixel
                                      : frames == 1       ? (frame * pixels + pixel) * 3 + channel
                                                          : uint64_t(frame) * count * columns + channel * pixels + pixel;
              output[uint64_t{row + r} * s.storedColumns + c] = values[uint64_t(r) * columns + source];
            }
        }
        for (uint32_t r = 0; r < count; ++r) {
          auto *padding = output + uint64_t{row + r} * s.storedColumns + s.columns;
          std::fill_n(padding, s.storedColumns - s.columns, uint16_t{0});
        }
      });
    }
  }
}

// The tasks that write an MLX affine matrix (Section::affineBits) in batches
// of whole rows: each row's codes, lowest bits first across its U32 words,
// times its group's scale plus its bias in fp32 (unfused, as MLX's CPU
// dequantize computes it), rounded to the nearest BF16.
void addAffineTasks(uint8_t *image, const Section &s, std::vector<std::function<void(Staging &)>> &tasks) {
  const SourceTensor &codes = s.inputs[0].tensor, &scales = s.inputs[1].tensor, &biases = s.inputs[2].tensor;
  const uint32_t bits = s.affineBits, groups = static_cast<uint32_t>(scales.shape[1]);
  const uint64_t codeBytes = codes.shape[1] * 4, groupBytes = uint64_t{groups} * kBFloat16Bytes;
  const uint64_t rowBytes = codeBytes + 2 * groupBytes;
  const auto batchRows = static_cast<uint32_t>(std::clamp<uint64_t>(kLoadStepBytes / rowBytes, 1, s.rows));
  for (uint32_t row = 0; row < s.rows; row += batchRows) {
    const uint32_t count = std::min(batchRows, s.rows - row);
    auto *output = reinterpret_cast<uint16_t *>(image + s.offset) + uint64_t(row) * s.storedColumns;
    tasks.push_back([&, bits, groups, codeBytes, groupBytes, row, count, output](Staging &staging) {
#pragma clang fp contract(off)
      const uint64_t codeSpan = count * codeBytes, groupSpan = count * groupBytes;
      if (staging.source.size() < codeSpan + 2 * groupSpan) staging.source.resize(codeSpan + 2 * groupSpan);
      uint8_t *bytes = staging.source.data();
      codes.read(row * codeBytes, std::span(bytes, codeSpan));
      scales.read(row * groupBytes, std::span(bytes + codeSpan, groupSpan));
      biases.read(row * groupBytes, std::span(bytes + codeSpan + groupSpan, groupSpan));
      const uint32_t group = s.columns / groups;
      for (uint32_t r = 0; r < count; ++r) {
        const uint8_t *words = bytes + r * codeBytes;
        const auto bf16 = [&](uint64_t at, uint32_t g) {
          uint16_t value;
          std::memcpy(&value, bytes + at + (uint64_t(r) * groups + g) * kBFloat16Bytes, 2);
          return widenBfloat16(value);
        };
        for (uint32_t c = 0; c < s.columns; ++c) {
          const uint64_t bit = uint64_t(c) * bits;
          uint64_t window = 0;
          std::memcpy(&window, words + bit / 32 * 4, std::min<uint64_t>(8, codeBytes - bit / 32 * 4));
          const auto code = static_cast<float>(window >> (bit % 32) & ((1u << bits) - 1));
          const float product = code * bf16(codeSpan, c / group);
          output[uint64_t(r) * s.storedColumns + c] = roundBfloat16(product + bf16(codeSpan + groupSpan, c / group));
        }
        std::fill_n(output + uint64_t(r) * s.storedColumns + s.columns, s.storedColumns - s.columns, uint16_t{0});
      }
    });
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

void placeQuantizedMatrices(Plan &plan, std::span<const uint32_t> formats) {
  if (std::ranges::any_of(formats, [](uint32_t f) { return f != GGUF_FMT_Q80 && f != GGUF_FMT_Q41; }))
    throw std::logic_error("the vision image's writer writes Q8_0 and Q4_1 planes alone");
  const auto format = [&](const Input &in) -> uint32_t {
    if (!in.scale.file) return quantizedFormat(formats, in.tensor.dtype);
    const uint32_t packed = in.minimum.file ? GGUF_FMT_Q41 : GGUF_FMT_Q80;
    if (std::ranges::find(formats, packed) == formats.end())
      throw WeightStoreError("unsupported packed vision tensor: " + in.name);
    return packed;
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

void PlannedSections::add(std::vector<std::string> tensors, std::string label, uint32_t rows, uint32_t columns,
                          uint32_t storedColumns, bool projection) {
  const bool stacked = tensors.size() > 1;
  sections.push_back({{.mlx = {},
                       .gguf = std::move(label),
                       .rows = rows,
                       .columns = columns,
                       .storedRows = rows,
                       .storedColumns = storedColumns ? storedColumns : columns,
                       .stacked = stacked,
                       .projection = projection},
                      std::move(tensors)});
}

void PlannedSections::affine(std::vector<std::string> weights, std::vector<std::string> biases,
                             const std::string &label, uint32_t rows, uint32_t columns) {
  add(std::move(weights), label + ".weight", rows, columns, 0, true);
  add(std::move(biases), label + ".bias", rows);
}

void PlannedSections::norm(const std::string &name, uint32_t width) {
  add({name + ".weight"}, name + ".weight", width);
  add({name + ".bias"}, name + ".bias", width);
}

Plan PlannedSections::plan(uint32_t depth, uint32_t patchSize) const {
  Plan result{depth, patchSize, 0, {}};
  for (const Planned &planned : sections) result.sections.push_back(planned.section);
  placeSections(result);
  return result;
}

void bindPlannedSections(const GgufFile &gguf, const PlannedSections &planned, std::span<const uint32_t> formats,
                         uint32_t patchSize, Plan &plan) {
  if (planned.sections.size() != plan.sections.size()) throw std::logic_error("vision plan mismatch");
  // The types it reads, as a refusal names them: BF16, F16, F32 or Q8_0.
  std::vector<std::string> types{"BF16", "F16", "F32"};
  for (const uint32_t format : formats) types.push_back(typeName(format));
  std::string reads = types.front();
  for (size_t index = 1; index < types.size(); ++index)
    reads += (index + 1 == types.size() ? " or " : ", ") + types[index];
  std::set<std::string, std::less<>> used;
  for (size_t index = 0; index < plan.sections.size(); ++index) {
    Section &s = plan.sections[index];
    const std::vector<std::string> &tensors = planned.sections[index].tensors;
    const auto shape = tensorShape(s, static_cast<uint32_t>(s.stacked ? tensors.size() : 1), patchSize);
    for (const std::string &name : tensors) {
      const GgufTensor &t = gguf.require(name);
      if (t.dims != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
      const std::string dtype = ggmlTypeName(t.type);
      const auto refusal = [&](const std::string &what) {
        return WeightStoreError("vision tensor " + name + " in " + gguf.source().path().string() + " is " + dtype +
                                "; preparation reads " + what);
      };
      const uint32_t quantized = quantizedFormat(formats, dtype);
      if (quantized == GGUF_FMT_COUNT && dtype != "BF16" && dtype != "F16" && dtype != "F32") throw refusal(reads);
      // A block holds a run of a row's values and the writer converts whole
      // blocks, so a row is whole blocks: not a vector's, of one value each.
      if (quantized != GGUF_FMT_COUNT && s.columns % kQuantFormats[quantized].block_elements)
        throw refusal(dtype + " only in a matrix's rows of whole blocks of " +
                      std::to_string(kQuantFormats[quantized].block_elements) + " values");
      used.insert(name);
      s.inputs.push_back({name, {&gguf.source(), dtype, t.dims, t.offset, t.bytes}});
    }
  }
  std::string unused;
  for (const auto &t : gguf.tensors())
    if (!used.contains(t.name)) unused += (unused.empty() ? "" : ", ") + t.name;
  if (!unused.empty())
    throw WeightStoreError("mmproj tensors the vision tower does not use: " + unused + " (" +
                           gguf.source().path().string() + ")");
  placeQuantizedMatrices(plan, formats);
}

ImageReader::ImageReader(WeightFile &file, const Plan &plan, uint32_t hiddenSize)
    : file_(file), hiddenSize_(hiddenSize) {
  for (const Section &s : plan.sections)
    if (s.quantizedPlanes) planes_.emplace(s.gguf, s.planeFormat);
}

metal::MetalBuffer ImageReader::values(uint64_t rows, uint64_t columns, std::string_view label) {
  return file_.section(
      checkedMultiply<WeightStoreError>(checkedMultiply<WeightStoreError>(rows, columns, "vision weight elements"),
                                        kBFloat16Bytes, "vision weight bytes"),
      label);
}

ops::DenseWeights ImageReader::affine(uint32_t output, uint32_t input, std::string_view label,
                                      std::string_view section) {
  ops::DenseWeights weights;
  if (const auto found = planes_.find(section); found != planes_.end()) {
    weights.quantized = readQuantizedSegment(file_, label);
    if (weights.quantized.formatId != found->second || weights.quantized.outputSize != output ||
        weights.quantized.inputSize != input)
      throw WeightStoreError("vision " + typeName(found->second) +
                             " matrix does not match the layout: " + std::string(label));
  } else {
    weights.weight = values(output, input, label);
  }
  weights.bias = values(output, 1, label);
  return weights;
}

ops::LayerNormWeights ImageReader::norm(std::string_view label) {
  return {values(hiddenSize_, 1, label), values(hiddenSize_, 1, label)};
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
    else if (s.affineBits) addAffineTasks(destination.data(), s, tasks);
    else addSectionTasks(destination.data(), s, plan.patchSize * plan.patchSize, tasks);
  }
  std::vector<Staging> staging(loadThreads());
  parallelFor(tasks.size(), [&](size_t index, unsigned thread) { tasks[index](staging[thread]); });
}

} // namespace splash::model::vision

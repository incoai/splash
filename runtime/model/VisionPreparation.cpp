#include "model/VisionPreparation.hpp"
#include "Bfloat16.hpp"
#include "Checked.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <set>
#include <span>
#include <stdexcept>

namespace splash::model::vision {
namespace {

// The values of a plane's group, and of a Q8_0 or Q4_1 block.
constexpr uint32_t kBlockValues = 32;

// A GGUF type's name (Q8_0) or an MLX affine format's (af4g64).
std::string typeName(uint32_t format) {
  return quant_affine_format(format) ? kQuantFormats[format].name : ggmlTypeName(kQuantFormats[format].ggml_type);
}

// GGUF_FMT_COUNT if `dtype` is none of `formats`.
uint32_t quantizedFormat(std::span<const uint32_t> formats, std::string_view dtype) {
  const auto found = std::ranges::find_if(formats, [&](uint32_t f) { return typeName(f) == dtype; });
  return found == formats.end() ? uint32_t{GGUF_FMT_COUNT} : *found;
}

// In GGUF order, row length first.
std::vector<uint64_t> tensorShape(const Section &s, uint32_t parts, uint32_t patchSize) {
  if (s.gguf == "v.patch_embd.weight") return {patchSize, patchSize, 3, s.rows};
  if (s.kernel) return {s.kernel, s.kernel, s.columns / (s.kernel * s.kernel), s.rows};
  const uint64_t rows = s.rows / parts;
  if (s.columns == 1) return {rows};
  if (rows == 1) return {s.columns};
  return {s.columns, rows};
}

uint64_t sourceBytes(const SourceTensor &tensor, uint64_t columns) {
  return columns * (tensor.dtype == "F32" ? 4 : 2);
}

// False when a value is not exactly a BF16.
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

// Of the stored rows, padding included.
GgufPlaneBytes planeBytes(const Section &s) {
  return ggufPlaneBytes(kQuantFormats[s.planeFormat], s.storedRows, s.columns);
}

// One per thread, so that tasks reuse their buffers.
struct Staging {
  std::vector<uint8_t> source, scales, minima;
  std::vector<uint16_t> values;
};

// Checkpoint Q and K store the first component of every rotation pair, then every second one; the kernel reads pairs.
uint32_t imageRow(const Input &in, uint32_t row) {
  if (!in.splitHead) return row;
  const uint32_t within = row % in.splitHead, half = in.splitHead / 2;
  return row - within + 2 * (within % half) + within / half;
}

// Eight codes of Bits bits each, packed as a little-endian bit string in column order.
template <uint32_t Bits>
std::array<uint8_t, 8> eightCodes(const uint8_t *codes) {
  uint64_t word = 0;
  std::memcpy(&word, codes, Bits);
  std::array<uint8_t, 8> result;
  for (uint32_t i = 0; i < 8; ++i) result[i] = static_cast<uint8_t>(word >> (Bits * i) & ((1U << Bits) - 1));
  return result;
}

// Four-bit fields are packed in pair order, all others as a bit string.
template <uint32_t Bits>
void packSlots(const uint8_t *slots, uint8_t *plane) {
  constexpr uint32_t perWord = 32 / Bits;
  for (uint32_t w = 0; w < Bits; ++w) {
    uint32_t word = 0;
    for (uint32_t i = 0; i < perWord; ++i)
      word |= uint32_t{slots[w * perWord + i]} << (Bits == 4 ? (i & 1) * 16 + 4 * (i >> 1) : Bits * i);
    std::memcpy(plane + 4 * w, &word, 4);
  }
}

// plane0 holds the Low low bits of each code, plane1 the High others. The widths are compile-time for speed.
template <uint32_t Low, uint32_t High>
void writeCodes(const uint8_t *codes, uint8_t *plane0, uint8_t *plane1) {
  uint8_t lows[kBlockValues], highs[kBlockValues];
  for (uint32_t e = 0; e < kBlockValues; e += 8) {
    const std::array<uint8_t, 8> eight = eightCodes<Low + High>(codes + e / 8 * (Low + High));
    for (uint32_t i = 0; i < 8; ++i) {
      lows[quant_slot(e + i)] = eight[i] & ((1U << Low) - 1);
      if constexpr (High) highs[quant_slot(e + i)] = static_cast<uint8_t>(eight[i] >> Low);
    }
  }
  packSlots<Low>(lows, plane0);
  if constexpr (High) packSlots<High>(highs, plane1);
}
using CodeWriter = void (*)(const uint8_t *, uint8_t *, uint8_t *);
CodeWriter codeWriter(uint32_t format) {
  switch (quant_plane_bytes(format) / 4) {
  case 2: return writeCodes<2, 0>;
  case 3: return writeCodes<2, 1>;
  case 4: return writeCodes<4, 0>;
  case 5: return writeCodes<4, 1>;
  case 6: return writeCodes<4, 2>;
  case 8: return writeCodes<8, 0>;
  }
  throw std::logic_error("no vision plane writer of this width");
}

// A Q4_1 block holds columns i and i + 16 in byte i.
std::array<uint8_t, 16> columnOrder(const uint8_t *codes) {
  std::array<uint8_t, 16> result;
  for (uint32_t i = 0; i < 8; ++i) {
    result[i] = static_cast<uint8_t>((codes[2 * i] & 15) | codes[2 * i + 1] << 4);
    result[8 + i] = static_cast<uint8_t>(codes[2 * i] >> 4 | (codes[2 * i + 1] & 0xF0));
  }
  return result;
}

// Code e of a checkpoint's block of 32, of `bits` bits each.
uint32_t codeAt(const uint8_t *codes, uint32_t bits, uint32_t e) {
  uint64_t word = 0;
  std::memcpy(&word, codes + e / 8 * bits, bits);
  return static_cast<uint32_t>(word >> (e % 8 * bits) & ((1U << bits) - 1));
}

// Rows of a tensor whose scales and minima are stored apart from its codes.
struct SeparateRows {
  const uint8_t *codes, *scales, *minima; // minima null for a format without them
  uint32_t codeBytes, rowGroups;          // of a block of 32, and a row's scales
};
SeparateRows readSeparate(const Input &in, uint32_t row, uint32_t count, uint32_t columns, Staging &staging) {
  const auto read = [&](const SourceTensor &tensor, uint64_t stride, std::vector<uint8_t> &bytes) {
    if (bytes.size() < count * stride) bytes.resize(count * stride);
    tensor.read(row * stride, std::span(bytes).first(count * stride));
    return bytes.data();
  };
  const uint32_t codeBytes = quant_plane_bytes(in.format), rowGroups = columns / in.group;
  return {read(in.tensor, uint64_t{columns / kBlockValues} * codeBytes, staging.source),
          read(in.scale, 2 * uint64_t{rowGroups}, staging.scales),
          in.minimum.file ? read(in.minimum, 2 * uint64_t{rowGroups}, staging.minima) : nullptr, codeBytes, rowGroups};
}

// Writes a quantized matrix's planes in batches of whole rows. Scales and offsets stay byte for byte, except an affine
// tensor's F16 ones, which round to bf16. Padded rows are zero.
void addPlaneTasks(uint8_t *image, const Section &s, std::vector<std::function<void(Staging &)>> &tasks) {
  const QuantFormat &format = kQuantFormats[s.planeFormat];
  const CodeWriter write = codeWriter(s.planeFormat);
  const auto parts = static_cast<uint32_t>(s.inputs.size());
  const uint32_t partRows = s.rows / parts, groups = s.columns / kBlockValues;
  const PlaneOffsets at = planeOffsets(s);
  struct Records {
    uint8_t *plane0, *plane1, *meta;
  };
  const auto records = [image, at, &format, groups](uint32_t n, uint32_t g) {
    const uint64_t record = quant_tile_index(n, g, groups);
    return Records{image + at.plane0 + record * format.plane0_bytes, image + at.plane1 + record * format.plane1_bytes,
                   image + at.meta +
                       quant_tile_index(n, g / format.meta_groups, groups / format.meta_groups) * format.meta_bytes};
  };
  const uint64_t rowBytes = ggufRowBytes(format, s.columns);
  const auto batchRows = static_cast<uint32_t>(std::clamp<uint64_t>(kLoadStepBytes / rowBytes, 1, partRows));
  for (uint32_t part = 0; part < parts; ++part)
    for (uint32_t row = 0; row < partRows; row += batchRows) {
      const uint32_t count = std::min(batchRows, partRows - row);
      tasks.push_back([&s, &format, write, records, part, partRows, row, count, groups, rowBytes](Staging &staging) {
        const Input &in = s.inputs[part];
        if (!in.scale.file) { // a GGUF's blocks of 32, the meta unit first
          if (staging.source.size() < count * rowBytes) staging.source.resize(count * rowBytes);
          in.tensor.read(row * rowBytes, std::span(staging.source).first(count * rowBytes));
          for (uint32_t r = 0; r < count; ++r)
            for (uint32_t g = 0; g < groups; ++g) {
              const Records to = records(part * partRows + imageRow(in, row + r), g);
              const uint8_t *block = staging.source.data() + r * rowBytes + uint64_t{g} * format.block_bytes;
              const uint8_t *codes = block + format.meta_bytes;
              std::memcpy(to.meta, block, format.meta_bytes);
              write(s.planeFormat == GGUF_FMT_Q41 ? columnOrder(codes).data() : codes, to.plane0, to.plane1);
            }
          return;
        }
        const SeparateRows rows = readSeparate(in, row, count, s.columns, staging);
        const bool rounds = quant_affine_format(s.planeFormat) && in.scale.dtype == "F16";
        const auto coefficient = [rounds](const uint8_t *from, uint64_t index, uint8_t *to) {
          uint16_t bits;
          std::memcpy(&bits, from + 2 * index, 2);
          if (rounds) bits = roundBfloat16(widenFloat16(bits, true));
          std::memcpy(to, &bits, 2);
        };
        for (uint32_t r = 0; r < count; ++r)
          for (uint32_t g = 0; g < groups; ++g) {
            const Records to = records(part * partRows + imageRow(in, row + r), g);
            write(rows.codes + (uint64_t{r} * groups + g) * rows.codeBytes, to.plane0, to.plane1);
            if (g % format.meta_groups) continue;
            const uint64_t group = uint64_t{r} * rows.rowGroups + g * kBlockValues / in.group;
            coefficient(rows.scales, group, to.meta);
            if (rows.minima) coefficient(rows.minima, group, to.meta + 2);
          }
      });
    }
  if (s.storedRows == s.rows) return;
  tasks.push_back([&s, &format, records, groups](Staging &) {
    for (uint32_t n = s.rows; n < s.storedRows; ++n)
      for (uint32_t g = 0; g < groups; ++g) {
        const Records to = records(n, g);
        std::memset(to.plane0, 0, format.plane0_bytes);
        std::memset(to.plane1, 0, format.plane1_bytes);
        std::memset(to.meta, 0, format.meta_bytes);
      }
  });
}

// Writes a section as BF16, in batches of whole rows. The image orders a patch row [channel, frame, patch-row,
// patch-col]; sources differ. Padded columns are zero; padded rows are not written.
void addSectionTasks(uint8_t *image, const Section &s, uint32_t pixels,
                     std::vector<std::function<void(Staging &)>> &tasks) {
  if (s.inputs.empty()) return;
  const auto frames = static_cast<uint32_t>(s.stacked ? 1 : s.inputs.size());
  const auto parts = static_cast<uint32_t>(s.stacked ? s.inputs.size() : 1);
  const uint32_t columns = s.columns / frames, partRows = s.rows / parts;
  uint64_t widest = 0;
  for (const auto &in : s.inputs) widest = std::max(widest, sourceBytes(in.tensor, columns));
  const uint64_t stagedRowBytes = widest + (s.patch || s.kernel ? uint64_t(s.columns) * kBFloat16Bytes : 0);
  const auto batchRows = static_cast<uint32_t>(std::clamp<uint64_t>(kLoadStepBytes / stagedRowBytes, 1, partRows));
  for (uint32_t part = 0; part < parts; ++part) {
    auto *output = reinterpret_cast<uint16_t *>(image + s.offset) + uint64_t{part} * partRows * s.storedColumns;
    for (uint32_t row = 0; row < partRows; row += batchRows) {
      const uint32_t count = std::min(batchRows, partRows - row);
      tasks.push_back([&s, pixels, frames, columns, part, row, count, output](Staging &staging) {
        const auto convertRows = [&](const Input &in, uint16_t *to, uint32_t stride) {
          const auto target = [&](uint32_t r) {
            return to + uint64_t{s.patch || s.kernel ? r : imageRow(in, row + r)} * stride;
          };
          if (in.format != GGUF_FMT_COUNT) {
            const SeparateRows rows = readSeparate(in, row, count, columns, staging);
            const bool float16 = in.scale.dtype == "F16";
            const auto coefficient = [float16](const uint8_t *from, uint64_t index) {
              uint16_t bits;
              std::memcpy(&bits, from + 2 * index, 2);
              return widenFloat16(bits, float16);
            };
            for (uint32_t r = 0; r < count; ++r)
              for (uint32_t c = 0; c < columns; ++c) {
                const uint64_t block = (uint64_t{r} * columns + c) / kBlockValues,
                               group = uint64_t{r} * rows.rowGroups + c / in.group;
                const uint32_t code = codeAt(rows.codes + block * rows.codeBytes, rows.codeBytes / 4, c % kBlockValues);
                target(r)[c] = roundBfloat16(coefficient(rows.scales, group) * static_cast<float>(code) +
                                             coefficient(rows.minima, group));
              }
            return;
          }
          const uint64_t bytes = sourceBytes(in.tensor, columns);
          if (staging.source.size() < count * bytes) staging.source.resize(count * bytes);
          in.tensor.read(row * bytes, std::span(staging.source).first(count * bytes));
          for (uint32_t r = 0; r < count; ++r)
            if (!convert(in.tensor, staging.source.data() + r * bytes, target(r), columns))
              throw WeightStoreError("vision tensor " + in.name + " in " + in.tensor.file->path().string() +
                                     " is not exactly representable in BF16");
        };
        if (s.kernel) {
          if (staging.values.size() < uint64_t(count) * s.columns) staging.values.resize(uint64_t(count) * s.columns);
          convertRows(s.inputs[part], staging.values.data(), s.columns);
          const uint32_t area = s.kernel * s.kernel, channels = s.columns / area;
          for (uint32_t r = 0; r < count; ++r)
            for (uint32_t c = 0; c < s.columns; ++c)
              output[uint64_t{row + r} * s.storedColumns + c] =
                  staging.values[uint64_t(r) * s.columns + c % channels * area + c / channels];
        } else if (!s.patch) {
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

} // namespace

Input CheckpointTensors::input(const std::string &name, std::initializer_list<std::vector<uint64_t>> shapes) {
  const std::string stem = name.substr(0, name.rfind('.'));
  const SourceTensor &tensor = checkpoint_.require(name);
  // A module's scales belong to its weight, not to its bias.
  const bool weight = name.ends_with(".weight");
  const SourceTensor *scales = weight ? checkpoint_.find(stem + ".scales") : nullptr;
  if (scales && tensor.dtype == "U32" && scales->dtype != "U8") {
    // The caller's shape is that of the matrix the codes stand for.
    for (const std::vector<uint64_t> &shape : shapes) {
      if (shape.size() != 2 || tensor.shape.empty() || shape.front() != tensor.shape.front()) continue;
      const gguf::SafetensorsSource source =
          safetensors::mlxQuantized(checkpoint_, stem, shape[0], shape[1])->safetensors;
      const auto group = static_cast<uint32_t>(shape[1] / source.scales->shape.back());
      const auto bits = static_cast<uint32_t>(source.codes->shape.back() * 32 / shape[1]);
      read_.insert({name, stem + ".scales", stem + ".biases"});
      return {name, *source.codes,
              source.scalesFloat16 && bits == 4 ? GGUF_FMT_Q41 : quant_affine_format_of(bits, group), *source.scales,
              *source.biases, group};
    }
    throw WeightStoreError("vision tensor shape mismatch: " + name);
  }
  for (const char *suffix : {".scales", ".weight_scale", ".weight_scale_inv"})
    if (const SourceTensor *quantized = weight ? checkpoint_.find(stem + suffix) : nullptr)
      throw WeightStoreError("the vision tower is quantized (" + stem + suffix + " in " +
                             quantized->file->path().string() +
                             "); preparation reads BF16, F16, F32 or MLX affine vision weights");
  if (std::ranges::find(shapes, tensor.shape) == shapes.end())
    throw WeightStoreError("vision tensor shape mismatch: " + name);
  if (tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32")
    throw WeightStoreError("vision tensor " + name + " in " + tensor.file->path().string() + " is " + tensor.dtype +
                           "; preparation reads BF16, F16, F32 or MLX affine vision weights");
  read_.insert(name);
  return {name, tensor};
}

const SourceTensor &CheckpointTensors::require(const std::string &name, const std::vector<uint64_t> &shape,
                                               std::string_view dtype) {
  const SourceTensor &tensor = checkpoint_.require(name);
  if (tensor.shape != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
  if (tensor.dtype != dtype) throw WeightStoreError("unsupported vision tensor type: " + name + " is " + tensor.dtype);
  read_.insert(name);
  return tensor;
}

void CheckpointTensors::requireAllRead(std::span<const std::string_view> prefixes) const {
  std::string unused;
  for (const std::string_view prefix : prefixes)
    for (const std::string &name : checkpoint_.names(prefix))
      if (!read_.contains(name)) unused += (unused.empty() ? "" : ", ") + name;
  if (!unused.empty()) throw WeightStoreError("checkpoint tensors the vision tower does not use: " + unused);
}

uint64_t sectionBytes(const Section &s) {
  if (!s.quantizedPlanes()) return uint64_t(s.storedRows) * s.storedColumns * kBFloat16Bytes;
  return planeOffsets(s).meta + planeBytes(s).meta - s.offset;
}

PlaneOffsets planeOffsets(const Section &s) {
  const GgufPlaneBytes planes = planeBytes(s);
  const uint64_t plane0 = alignWeightOffset(s.offset + GgufTensorDescriptor::kBytes);
  const uint64_t plane1 = alignWeightOffset(plane0 + planes.plane0);
  return {plane0, plane1, alignWeightOffset(plane1 + planes.plane1)};
}

void placeSections(Plan &plan) {
  uint64_t at = kWeightFileAlignment;
  for (Section &s : plan.sections) {
    s.offset = at;
    at = alignWeightOffset(at + sectionBytes(s));
  }
  plan.bytes = at;
}

void requireClipMetadata(const GgufFile &gguf, std::string_view typeKey, std::string_view projectorType,
                         const ops::VisionLayout &layout, double epsilon, const std::array<double, 3> &mean,
                         const std::array<double, 3> &deviation) {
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
  // GGUF states these as F32.
  const auto same = [](double stated, double expected) {
    return static_cast<float>(stated) == static_cast<float>(expected);
  };
  const auto stated = metadata.floatValue("clip.vision.attention.layer_norm_epsilon");
  if (!stated || !same(*stated, epsilon)) throw WeightStoreError("vision LayerNorm epsilon mismatch");
  for (const auto &[key, expected] :
       {std::pair{"clip.vision.image_mean", &mean}, std::pair{"clip.vision.image_std", &deviation}}) {
    const auto values = gguf.numericArray(key);
    if (!values || !std::ranges::equal(*values, *expected, same))
      throw WeightStoreError("vision image normalization mismatch");
  }
}

void placeQuantizedMatrices(Plan &plan) {
  std::vector<Section> placed;
  for (Section &s : plan.sections) {
    const auto quantized = [](const Input &in) { return in.format != GGUF_FMT_COUNT; };
    const auto refuse = [&](const Input &in) {
      const std::string type = typeName(in.format);
      throw WeightStoreError("vision tensor " + in.name + " in " + in.tensor.file->path().string() + " is " + type +
                             "; preparation reads " + type +
                             " only as a projection's planes: a matrix of whole 64-row tiles and spans of " +
                             std::to_string(ggufColumnUnit(kQuantFormats[in.format])) + " values");
    };
    // The writer converts affine values to BF16, but not a GGUF's blocks.
    if (!s.projection)
      for (const Input &in : s.inputs)
        if (quantized(in) && !in.minimum.file) refuse(in);
    if (!s.projection || std::ranges::none_of(s.inputs, quantized)) {
      placed.push_back(std::move(s));
      continue;
    }
    const auto partRows = static_cast<uint32_t>(s.rows / s.inputs.size()), padding = s.storedRows - s.rows;
    for (size_t first = 0, end; first < s.inputs.size(); first = end) {
      const Input &in = s.inputs[first];
      for (end = first + 1; end < s.inputs.size() && s.inputs[end].format == in.format;) ++end;
      Section run = s;
      run.inputs.assign(s.inputs.begin() + first, s.inputs.begin() + end);
      run.rows = partRows * static_cast<uint32_t>(end - first);
      run.storedRows = run.rows + padding;
      run.planeFormat = in.format;
      if (quantized(in) && (s.storedColumns != s.columns || run.storedRows % QUANT_TILE_ROWS ||
                            s.columns % ggufColumnUnit(kQuantFormats[in.format])))
        refuse(in);
      placed.push_back(std::move(run));
    }
  }
  plan.sections = std::move(placed);
  placeSections(plan);
}

void PlannedSections::add(std::vector<std::string> tensors, std::string label, uint32_t rows, uint32_t columns,
                          uint32_t storedColumns, bool projection) {
  const bool stacked = tensors.size() > 1;
  sections.push_back({.mlx = {},
                      .gguf = std::move(label),
                      .rows = rows,
                      .columns = columns,
                      .storedRows = rows,
                      .storedColumns = storedColumns ? storedColumns : columns,
                      .stacked = stacked,
                      .projection = projection,
                      .tensors = std::move(tensors)});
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
  Plan result{depth, patchSize, 0, sections};
  placeSections(result);
  return result;
}

void bindPlannedSections(const GgufFile &gguf, std::span<const uint32_t> formats, Plan &plan,
                         std::string_view unread) {
  // As a refusal names them: "BF16, F16, F32 or Q8_0".
  std::vector<std::string> types{"BF16", "F16", "F32"};
  for (const uint32_t format : formats) types.push_back(typeName(format));
  std::string reads = types.front();
  for (size_t index = 1; index < types.size(); ++index)
    reads += (index + 1 == types.size() ? " or " : ", ") + types[index];
  std::set<std::string, std::less<>> used;
  for (Section &s : plan.sections) {
    const auto shape = tensorShape(s, static_cast<uint32_t>(s.stacked ? s.tensors.size() : 1), plan.patchSize);
    for (const std::string &name : s.tensors) {
      const GgufTensor &t = gguf.require(name);
      if (t.dims != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
      const std::string dtype = ggmlTypeName(t.type);
      const auto refusal = [&](const std::string &what) {
        return WeightStoreError("vision tensor " + name + " in " + gguf.source().path().string() + " is " + dtype +
                                "; preparation reads " + what);
      };
      const uint32_t quantized = quantizedFormat(formats, dtype);
      if (quantized == GGUF_FMT_COUNT && dtype != "BF16" && dtype != "F16" && dtype != "F32") throw refusal(reads);
      // The writer converts whole blocks, so each row must be whole blocks.
      if (quantized != GGUF_FMT_COUNT && s.columns % kQuantFormats[quantized].block_elements)
        throw refusal(dtype + " only in a matrix's rows of whole blocks of " +
                      std::to_string(kQuantFormats[quantized].block_elements) + " values");
      used.insert(name);
      s.inputs.push_back({name, {&gguf.source(), dtype, t.dims, t.offset, t.bytes}, quantized});
    }
  }
  std::string unused;
  for (const GgufTensor &t : gguf.tensors())
    if (!used.contains(t.name) && t.name != unread) unused += (unused.empty() ? "" : ", ") + t.name;
  if (!unused.empty())
    throw WeightStoreError("mmproj tensors the vision tower does not use: " + unused + " (" +
                           gguf.source().path().string() + ")");
  placeQuantizedMatrices(plan);
}

ImageReader::ImageReader(WeightFile &file, const Plan &plan, uint32_t hiddenSize)
    : file_(file), hiddenSize_(hiddenSize) {
  for (const Section &s : plan.sections)
    if (s.quantizedPlanes()) planes_[s.gguf];
  for (const Section &s : plan.sections)
    if (const auto found = planes_.find(s.gguf); found != planes_.end()) found->second.push_back(&s);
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
    uint32_t outputs = 0;
    for (const Section *s : found->second) {
      weights.quantized.push_back(
          s->quantizedPlanes()
              ? readQuantizedSegment(file_, label)
              : ops::QuantizedSegment::rows(GGUF_FMT_BF16, s->rows, input, values(s->rows, input, label)));
      const ops::QuantizedSegment &tensor = weights.quantized.back();
      outputs += tensor.outputSize;
      if ((s->quantizedPlanes() && tensor.formatId != s->planeFormat) || tensor.inputSize != input)
        throw WeightStoreError("vision matrix does not match its plan: " + std::string(label));
    }
    if (outputs != output) throw WeightStoreError("vision matrix does not match the layout: " + std::string(label));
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
    result += (s.gguf.empty() ? s.mlx : s.gguf) + " " +
              (s.quantizedPlanes() ? kQuantFormats[s.planeFormat].name : "bf16") + " " + std::to_string(s.rows) +
              "x" + std::to_string(s.columns) + "\n";
  return result;
}

std::vector<gguf::Fill> parsedBytes(const Plan &plan) {
  const auto header = weightFileHeader(kVisionMagic, plan.depth, 0);
  std::vector<gguf::Fill> result{{0, {header.begin(), header.end()}}};
  for (const auto &s : plan.sections) {
    if (!s.quantizedPlanes()) continue;
    const GgufPlaneBytes planes = planeBytes(s);
    const QuantFormat &f = kQuantFormats[s.planeFormat];
    const auto descriptor =
        GgufTensorDescriptor{f.ggml_type,  s.storedRows,  s.columns,     f.plane0_bytes, f.plane1_bytes,
                             f.meta_bytes, f.meta_groups, planes.plane0, planes.plane1,  planes.meta}.encode();
    result.push_back({s.offset, {descriptor.begin(), descriptor.end()}});
  }
  return result;
}

void writeVision(std::span<uint8_t> destination, const Plan &plan) {
  if (destination.size() != plan.bytes) throw WeightStoreError("vision image destination size differs");
  const std::vector<gguf::Fill> parsed = parsedBytes(plan);
  std::vector<std::pair<uint64_t, uint64_t>> extents;
  for (const gguf::Fill &fill : parsed) extents.emplace_back(fill.offset, fill.bytes.size());
  for (const auto &s : plan.sections) {
    if (s.inputs.empty()) continue;
    if (!s.quantizedPlanes()) {
      extents.emplace_back(s.offset, uint64_t(s.rows) * s.storedColumns * kBFloat16Bytes);
      continue;
    }
    const GgufPlaneBytes planes = planeBytes(s);
    const PlaneOffsets at = planeOffsets(s);
    extents.insert(extents.end(),
                   {{at.plane0, planes.plane0}, {at.plane1, planes.plane1}, {at.meta, planes.meta}});
  }
  zeroUnwritten(destination, std::move(extents));
  for (const gguf::Fill &fill : parsed)
    std::memcpy(destination.data() + fill.offset, fill.bytes.data(), fill.bytes.size());
  std::vector<std::function<void(Staging &)>> tasks;
  for (const auto &s : plan.sections) {
    if (s.quantizedPlanes()) addPlaneTasks(destination.data(), s, tasks);
    else addSectionTasks(destination.data(), s, plan.patchSize * plan.patchSize, tasks);
  }
  std::vector<Staging> staging(loadThreads());
  parallelFor(tasks.size(), [&](size_t index, unsigned thread) { tasks[index](staging[thread]); });
}

} // namespace splash::model::vision

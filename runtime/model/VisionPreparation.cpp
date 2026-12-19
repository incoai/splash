#include "model/VisionPreparation.hpp"
#include "model/Bfloat16.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightStore.hpp"
#include "ops/Vision.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace splash::model::vision {
namespace {

// A Q8_0 block: an F16 scale and 32 int8 quants.
constexpr uint64_t kQ8Values = 32, kQ8BlockBytes = 34;
// GGML's K-quant super-blocks of 256 values (ggml-common.h): Q4_K's two F16
// scales (d, dmin), 12 bytes of 6-bit scales and mins and 128 bytes of
// nibbles; Q6_K's 128 bytes of low nibbles, 64 of high bit pairs, 16 signed
// scales and an F16 d.
constexpr uint64_t kSuperBlock = 256;
constexpr uint64_t kQ4KBlockBytes = 2 + 2 + 12 + kSuperBlock / 2;
constexpr uint64_t kQ6KBlockBytes = kSuperBlock / 2 + kSuperBlock / 4 + kSuperBlock / 16 + 2;

// The values and bytes of a block of a GGML dtype a rounding section
// dequantizes (Section::rounds), or {0, 0} for a float dtype.
std::pair<uint64_t, uint64_t> blockOf(const SourceTensor &tensor) {
  if (tensor.dtype == "Q8_0") return {kQ8Values, kQ8BlockBytes};
  if (tensor.dtype == "Q4_K") return {kSuperBlock, kQ4KBlockBytes};
  if (tensor.dtype == "Q6_K") return {kSuperBlock, kQ6KBlockBytes};
  return {0, 0};
}

// The source bytes of `columns` values of a BF16, F16 or F32 tensor, or of
// whole blocks of a GGML one.
uint64_t sourceBytes(const SourceTensor &tensor, uint64_t columns) {
  if (const auto [values, bytes] = blockOf(tensor); values) {
    if (columns % values) throw WeightStoreError(tensor.dtype + " vision tensor rows must be whole blocks");
    return columns / values * bytes;
  }
  return columns * (tensor.dtype == "F32" ? 4 : 2);
}

float widenHalf(const uint8_t *bytes) {
  _Float16 half;
  std::memcpy(&half, bytes, 2);
  return static_cast<float>(half);
}

// GGML's get_scale_min_k4: the 6-bit scale and min of Q4_K's sub-block j.
std::pair<uint8_t, uint8_t> scaleMinK4(uint32_t j, const uint8_t *q) {
  if (j < 4) return {uint8_t(q[j] & 63), uint8_t(q[j + 4] & 63)};
  return {uint8_t((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)), uint8_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4))};
}

// A Q4_K super-block's 256 values, as GGML's dequantize_row_q4_K computes
// them in fp32 (d1 * q - m1, one expression as GGML writes it), rounded to
// BF16.
void dequantizeQ4K(const uint8_t *block, uint16_t *destination) {
  const float d = widenHalf(block), dmin = widenHalf(block + 2);
  const uint8_t *scales = block + 4, *q = block + 16;
  for (uint32_t j = 0, is = 0; j < kSuperBlock; j += 64, q += 32, is += 2) {
    const auto [sc1, m1] = scaleMinK4(is, scales);
    const auto [sc2, m2] = scaleMinK4(is + 1, scales);
    const float d1 = d * sc1, min1 = dmin * m1, d2 = d * sc2, min2 = dmin * m2;
    for (uint32_t l = 0; l < 32; ++l) {
      destination[j + l] = roundBfloat16(d1 * float(q[l] & 0xF) - min1);
      destination[j + 32 + l] = roundBfloat16(d2 * float(q[l] >> 4) - min2);
    }
  }
}

// A Q6_K super-block's 256 values, as GGML's dequantize_row_q6_K computes
// them in fp32, rounded to BF16.
void dequantizeQ6K(const uint8_t *block, uint16_t *destination) {
  const uint8_t *ql = block, *qh = block + kSuperBlock / 2;
  const auto *sc = reinterpret_cast<const int8_t *>(block + kSuperBlock / 2 + kSuperBlock / 4);
  const float d = widenHalf(block + kQ6KBlockBytes - 2);
  for (uint32_t n = 0; n < kSuperBlock; n += 128, ql += 64, qh += 32, sc += 8)
    for (uint32_t l = 0; l < 32; ++l) {
      const uint32_t is = l / 16;
      const int q1 = int((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const int q3 = int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      destination[n + l] = roundBfloat16(d * float(sc[is]) * float(q1));
      destination[n + l + 32] = roundBfloat16(d * float(sc[is + 2]) * float(q2));
      destination[n + l + 64] = roundBfloat16(d * float(sc[is + 4]) * float(q3));
      destination[n + l + 96] = roundBfloat16(d * float(sc[is + 6]) * float(q4));
    }
}

// Converts count values of a BF16, F16 or F32 tensor to BF16 bits. False when
// a value is not exactly a BF16, unless `rounds`, which rounds it to the
// nearest and dequantizes a GGML Q8_0, Q4_K or Q6_K row as GGML does in fp32
// (dequantizeGgmlRow); without `rounds` such a row is refused.
bool convert(const SourceTensor &tensor, const uint8_t *source, uint16_t *destination, uint64_t count,
             bool rounds) {
  if (blockOf(tensor).first) {
    if (!rounds) return false;
    dequantizeGgmlRow(tensor.dtype, source, destination, count);
    return true;
  }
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
    if (!bits && !rounds) return false;
    destination[i] = bits ? *bits : roundBfloat16(value);
  }
  return true;
}

// A Q8_0 matrix's planes (metal/abi/QuantFormat.h): its codes and scales.
GgufPlaneBytes q8Planes(const Section &s) { return ggufPlaneBytes(kQuantFormats[GGUF_FMT_Q80], s.rows, s.columns); }

// The source row of image row r of an input of interleaved heads
// (Input::interleavedHead), counted from a head's first row; r itself
// without them.
uint32_t interleavedSource(uint32_t r, uint32_t head) {
  if (!head) return r;
  const uint32_t within = r % head, half = head / 2;
  return r - within + (within < half ? 2 * within : 2 * (within - half) + 1);
}

// Source bytes and patch values of one task.
struct Staging {
  std::vector<uint8_t> source;
  std::vector<uint16_t> values;
};

// The tasks that write a Q8_0 matrix's planes from its rows' blocks, in
// batches of whole rows: block g of section row n is plane record
// quant_tile_index(n, g, G), its codes at their chunk-order slots
// (quant_slot) and its scale's two bytes in meta, as gguf_repack writes a
// Q8_0 tensor's. An input of interleaved heads has its rows put back in
// halves, so a batch holds whole heads.
void addQ8Tasks(uint8_t *image, const Section &s, std::vector<std::function<void(Staging &)>> &tasks) {
  const auto parts = static_cast<uint32_t>(s.inputs.size());
  const uint32_t partRows = s.rows / parts, groups = s.columns / kQ8Values;
  const uint64_t rowBytes = groups * kQ8BlockBytes;
  const auto [plane0, meta] = q8PlaneOffsets(s);
  uint32_t head = 1;
  for (const auto &in : s.inputs) head = std::max(head, in.interleavedHead);
  const auto batchRows = static_cast<uint32_t>(
      std::min<uint64_t>(std::max<uint64_t>(kLoadStepBytes / rowBytes / head, 1) * head, partRows));
  for (uint32_t part = 0; part < parts; ++part)
    for (uint32_t row = 0; row < partRows; row += batchRows) {
      const uint32_t count = std::min(batchRows, partRows - row);
      tasks.push_back([&s, image, plane0, meta, part, partRows, row, count, groups, rowBytes](Staging &staging) {
        const Input &in = s.inputs[part];
        if (staging.source.size() < count * rowBytes) staging.source.resize(count * rowBytes);
        in.tensor.read(row * rowBytes, std::span(staging.source).first(count * rowBytes));
        for (uint32_t r = 0; r < count; ++r) {
          const uint32_t n = part * partRows + row + r;
          for (uint32_t g = 0; g < groups; ++g) {
            const uint8_t *block =
                staging.source.data() + interleavedSource(r, in.interleavedHead) * rowBytes + g * kQ8BlockBytes;
            const uint64_t record = quant_tile_index(n, g, groups);
            uint8_t *codes = image + plane0 + record * kQ8Values;
            for (uint32_t e = 0; e < kQ8Values; ++e) codes[quant_slot(e)] = block[2 + e];
            std::memcpy(image + meta + record * 2, block, 2);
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
// frame. A stacked section's inputs each write their rows of it in turn. An
// input of interleaved heads (Input::interleavedHead) has each head's rows
// put back in halves, and a section's mergeChannels permutes each row's
// columns; a batch then holds whole heads. Padded columns are zero; padded
// rows are not written.
void addSectionTasks(uint8_t *image, const Section &s, uint32_t pixels,
                     std::vector<std::function<void(Staging &)>> &tasks) {
  if (s.inputs.empty()) return;
  const auto frames = static_cast<uint32_t>(s.stacked ? 1 : s.inputs.size());
  const auto parts = static_cast<uint32_t>(s.stacked ? s.inputs.size() : 1);
  const uint32_t columns = s.columns / frames, partRows = s.rows / parts;
  uint64_t widest = 0;
  for (const auto &in : s.inputs) widest = std::max(widest, sourceBytes(in.tensor, columns));
  const uint64_t stagedRowBytes = widest + (s.patch ? uint64_t(s.columns) * kBFloat16Bytes : 0);
  uint32_t head = 1;
  for (const auto &in : s.inputs) head = std::max(head, in.interleavedHead);
  const auto batchRows = static_cast<uint32_t>(
      std::min<uint64_t>(std::max<uint64_t>(kLoadStepBytes / stagedRowBytes / head, 1) * head, partRows));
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
            if (!convert(in.tensor, staging.source.data() + r * bytes, to + uint64_t(r) * stride, columns, s.rounds))
              throw WeightStoreError("vision tensor " + in.name + " in " + in.tensor.file->path().string() +
                                     " is not exactly representable in BF16");
        };
        if (!s.patch && !s.inputs[part].interleavedHead && !s.mergeChannels) {
          // An unstacked section of several inputs (a Muse Glimmer mmproj's
          // patch frames) holds each input's columns after the last's.
          for (uint32_t frame = 0; frame < frames; ++frame)
            convertRows(s.inputs[part + frame], output + uint64_t(frame) * columns, s.storedColumns);
        } else if (!s.patch) {
          const Input &in = s.inputs[part];
          if (staging.values.size() < uint64_t(count) * columns) staging.values.resize(uint64_t(count) * columns);
          convertRows(in, staging.values.data(), columns);
          for (uint32_t r = 0; r < count; ++r) {
            const uint16_t *source = staging.values.data() + uint64_t(interleavedSource(r, in.interleavedHead)) * columns;
            uint16_t *to = output + uint64_t(r) * s.storedColumns;
            if (!s.mergeChannels) {
              std::copy_n(source, columns, to);
              continue;
            }
            const uint32_t blocks = columns / s.mergeChannels;
            for (uint32_t c = 0; c < s.mergeChannels; ++c)
              for (uint32_t b = 0; b < blocks; ++b)
                to[uint64_t(b) * s.mergeChannels + c] = source[uint64_t(c) * blocks + b];
          }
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

void dequantizeGgmlRow(std::string_view dtype, const uint8_t *source, uint16_t *destination, uint64_t count) {
  if (dtype == "Q8_0") {
    for (uint64_t block = 0; block < count / kQ8Values; ++block) {
      const uint8_t *bytes = source + block * kQ8BlockBytes;
      const float scale = widenHalf(bytes);
      for (uint32_t i = 0; i < kQ8Values; ++i)
        destination[block * kQ8Values + i] =
            roundBfloat16(scale * static_cast<float>(static_cast<int8_t>(bytes[2 + i])));
    }
    return;
  }
  if (dtype != "Q4_K" && dtype != "Q6_K") throw WeightStoreError("no GGML dequantization of " + std::string(dtype));
  const bool q4 = dtype == "Q4_K";
  const uint64_t bytes = q4 ? kQ4KBlockBytes : kQ6KBlockBytes;
  for (uint64_t block = 0; block < count / kSuperBlock; ++block)
    (q4 ? dequantizeQ4K : dequantizeQ6K)(source + block * bytes, destination + block * kSuperBlock);
}

const SourceTensor &checkpointTensor(const SafetensorsCheckpoint &checkpoint, const std::string &name) {
  const std::string stem = name.substr(0, name.rfind('.'));
  for (const char *suffix : {".scales", ".weight_scale", ".weight_scale_inv"})
    if (const SourceTensor *quantized = checkpoint.find(stem + suffix))
      throw WeightStoreError("the vision tower is quantized (" + stem + suffix + " in " +
                             quantized->file->path().string() + "); preparation needs BF16, F16 or F32 vision weights");
  return checkpoint.require(name);
}

uint64_t sectionBytes(const Section &s) {
  if (!s.q8Planes) return uint64_t(s.storedRows) * s.storedColumns * kBFloat16Bytes;
  return q8PlaneOffsets(s).second + q8Planes(s).meta - s.offset;
}

std::pair<uint64_t, uint64_t> q8PlaneOffsets(const Section &s) {
  const uint64_t plane0 = alignWeightOffset(s.offset + GgufTensorDescriptor::kBytes);
  return {plane0, alignWeightOffset(plane0 + q8Planes(s).plane0)};
}

void placeSections(Plan &plan) {
  uint64_t at = kWeightFileAlignment;
  for (Section &s : plan.sections) {
    s.offset = at;
    at = alignWeightOffset(at + sectionBytes(s));
  }
  plan.bytes = at;
}

namespace {

// Whether a projection's shape takes Q8_0 planes: unpadded columns of whole
// pairs of blocks (a 64-input span, ggufColumnUnit) in their source order (no
// mergeChannels) and each of its `parts` stacked tensors whole 64-row plane
// tiles.
bool q8Shape(const Section &s, size_t parts) {
  return s.projection && parts && !s.mergeChannels && s.storedColumns == s.columns &&
         s.rows / parts % QUANT_TILE_ROWS == 0 && s.columns % ggufColumnUnit(kQuantFormats[GGUF_FMT_Q80]) == 0;
}

bool q8Input(const Input &in) { return in.tensor.dtype == "Q8_0"; }

} // namespace

void placeQ8Planes(Plan &plan) {
  for (Section &s : plan.sections)
    s.q8Planes = q8Shape(s, s.inputs.size()) && std::all_of(s.inputs.begin(), s.inputs.end(), q8Input);
  placeSections(plan);
}

void placeQ8Matrices(Plan &plan) {
  placeQ8Planes(plan);
  for (const Section &s : plan.sections) {
    if (s.q8Planes) continue;
    for (const Input &in : s.inputs)
      if (q8Input(in))
        throw WeightStoreError("vision tensor " + in.name + " in " + in.tensor.file->path().string() +
                               " is Q8_0; preparation reads Q8_0 only as a projection's planes: a matrix of whole "
                               "64-row tiles and 64-value spans, its q, k and v all Q8_0");
  }
}

std::string imageFormats(const Plan &plan) {
  std::string result;
  for (const Section &s : plan.sections)
    result += (s.gguf.empty() ? s.mlx : s.gguf) + (s.q8Planes ? " q80 " : " bf16 ") + std::to_string(s.rows) + "x" +
              std::to_string(s.columns) + "\n";
  return result;
}

void writeVision(std::span<uint8_t> destination, const Plan &plan) {
  if (destination.size() != plan.bytes) throw WeightStoreError("vision image destination size differs");
  const auto header = weightFileHeader(kVisionMagic, plan.depth, 0);
  std::vector<std::pair<uint64_t, uint64_t>> extents{{0, header.size()}};
  for (const auto &s : plan.sections) {
    if (s.inputs.empty()) continue;
    if (!s.q8Planes) {
      extents.emplace_back(s.offset, uint64_t(s.rows) * s.storedColumns * kBFloat16Bytes);
      continue;
    }
    const GgufPlaneBytes planes = q8Planes(s);
    const auto [plane0, meta] = q8PlaneOffsets(s);
    const GgufTensorDescriptor descriptor{ggml::kQ8_0, s.rows, s.columns, 32, 0, 2, 1, planes.plane0, 0, planes.meta};
    const auto bytes = descriptor.encode();
    std::memcpy(destination.data() + s.offset, bytes.data(), bytes.size());
    extents.insert(extents.end(), {{s.offset, bytes.size()}, {plane0, planes.plane0}, {meta, planes.meta}});
  }
  zeroUnwritten(destination, std::move(extents));
  std::memcpy(destination.data(), header.data(), header.size());
  std::vector<std::function<void(Staging &)>> tasks;
  for (const auto &s : plan.sections) {
    if (s.q8Planes) addQ8Tasks(destination.data(), s, tasks);
    else addSectionTasks(destination.data(), s, plan.patchSize * plan.patchSize, tasks);
  }
  std::vector<Staging> staging(loadThreads());
  parallelFor(tasks.size(), [&](size_t index, unsigned thread) { tasks[index](staging[thread]); });
}

} // namespace splash::model::vision

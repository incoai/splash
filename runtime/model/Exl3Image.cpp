#include "model/Exl3Image.hpp"

#include "Bfloat16.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace splash::model {
namespace {

uint16_t floatToFp16(float value) noexcept {
  const __fp16 h = static_cast<__fp16>(value);
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

void readSvh(uint8_t *dst, const SourceTensor &svh, const SourceTensor *outScales, uint32_t rows) {
  svh.read(0, {dst, uint64_t{rows} * sizeof(uint16_t)});
  if (!outScales) return;
  std::vector<uint16_t> scales(rows);
  outScales->read(0, {reinterpret_cast<uint8_t *>(scales.data()), uint64_t{rows} * sizeof(uint16_t)});
  auto *out = reinterpret_cast<uint16_t *>(dst);
  for (uint32_t i = 0; i < rows; ++i)
    out[i] = floatToFp16(widenFloat16(out[i], true) * widenFloat16(scales[i], true));
}

} // namespace

std::optional<Exl3Projection>
findExl3Projection(const SafetensorsCheckpoint &checkpoint, const std::string &module, uint64_t rows,
                   uint64_t columns) {
  const SourceTensor *trellis = checkpoint.find(module + ".trellis");
  if (!trellis) return std::nullopt;
  const auto invalid = [&] { return WeightStoreError("inconsistent EXL3 tensor type or shape: " + module); };
  if ((trellis->dtype != "I16" && trellis->dtype != "U16") || trellis->shape.size() != 3 || !rows || !columns ||
      rows > UINT32_MAX || columns > UINT32_MAX || rows % EXL3_OUTPUT_BLOCK || columns % EXL3_HAD_DIM)
    throw invalid();
  if (trellis->shape[0] != columns / EXL3_TILE || trellis->shape[1] != rows / EXL3_TILE ||
      trellis->shape[2] > UINT32_MAX || !exl3_valid_rate(static_cast<uint32_t>(trellis->shape[2])))
    throw invalid();
  const SourceTensor &suh = checkpoint.require(module + ".suh");
  const SourceTensor &svh = checkpoint.require(module + ".svh");
  if (suh.dtype != "F16" || suh.shape != std::vector<uint64_t>{columns} ||
      svh.dtype != "F16" || svh.shape != std::vector<uint64_t>{rows})
    throw invalid();
  const bool mul1 = checkpoint.find(module + ".mul1") != nullptr;
  const bool mcg = checkpoint.find(module + ".mcg") != nullptr;
  if (mul1 == mcg) throw WeightStoreError("EXL3 module must declare exactly one of .mul1 or .mcg: " + module);
  const SourceTensor *outScales = checkpoint.find(module + ".out_scales");
  if (outScales && (outScales->dtype != "F16" || outScales->shape != std::vector<uint64_t>{rows}))
    throw invalid();
  Exl3Projection result;
  result.codebook = mcg ? Exl3Mcg : Exl3Mul1;
  result.halfwords = static_cast<uint32_t>(trellis->shape[2]);
  result.rows = static_cast<uint32_t>(rows);
  result.columns = static_cast<uint32_t>(columns);
  result.experts = 1;
  result.trellis = {trellis};
  result.suh = {&suh};
  result.svh = {&svh};
  if (outScales) result.outScales = {outScales};
  return result;
}

std::optional<Exl3Projection>
findExl3Experts(const SafetensorsCheckpoint &checkpoint, const std::string &prefix, const std::string &suffix,
                uint64_t experts, uint64_t rows, uint64_t columns) {
  if (!experts || experts > UINT32_MAX || !checkpoint.find(prefix + "0." + suffix + ".trellis")) return std::nullopt;
  Exl3Projection combined;
  combined.trellis.reserve(experts);
  combined.suh.reserve(experts);
  combined.svh.reserve(experts);
  for (uint64_t e = 0; e < experts; ++e) {
    const std::string name = prefix + std::to_string(e) + "." + suffix;
    const auto part = findExl3Projection(checkpoint, name, rows, columns);
    if (!part) throw WeightStoreError("missing EXL3 routed expert tensor: " + name);
    if (e == 0) {
      combined.codebook = part->codebook;
      combined.halfwords = part->halfwords;
      combined.rows = part->rows;
      combined.columns = part->columns;
      combined.experts = static_cast<uint32_t>(experts);
    } else if (part->codebook != combined.codebook || part->halfwords != combined.halfwords) {
      throw WeightStoreError("EXL3 routed experts must share codebook and bitrate: " + name);
    }
    if (!part->outScales.empty())
      throw WeightStoreError("EXL3 routed experts with out_scales are not supported: " + name);
    combined.trellis.push_back(part->trellis.front());
    combined.suh.push_back(part->suh.front());
    combined.svh.push_back(part->svh.front());
  }
  return combined;
}

std::optional<Exl3EmbedSource>
findExl3Embedding(const SafetensorsCheckpoint &checkpoint, const std::string &module, uint64_t vocab, uint64_t hidden) {
  const SourceTensor *trellis = checkpoint.find(module + ".trellis");
  const SourceTensor *signs = checkpoint.find(module + ".signs");
  if (!trellis && !signs) return std::nullopt;
  const auto invalid = [&] { return WeightStoreError("inconsistent EXL3 embedding tensor type or shape: " + module); };
  if (!trellis || !signs || (trellis->dtype != "I16" && trellis->dtype != "U16") || signs->dtype != "F16" ||
      trellis->shape.size() != 2 || signs->shape.size() != 2 || !vocab || !hidden)
    throw invalid();
  const uint64_t groups = (hidden + EXL3_EMBED_GROUP - 1) / EXL3_EMBED_GROUP;
  if (trellis->shape[0] != vocab || signs->shape != std::vector<uint64_t>{groups, EXL3_EMBED_GROUP})
    throw invalid();
  const uint64_t rowWords = trellis->shape[1];
  if (!rowWords || rowWords > UINT32_MAX || rowWords % groups) throw invalid();
  const uint64_t groupWords = rowWords / groups;
  if (groupWords < 17 || (groupWords - 1) % 16) throw invalid();
  const uint32_t kBits = static_cast<uint32_t>((groupWords - 1) / 16);
  if (!exl3_embed_group_halfwords(kBits)) throw invalid();
  return Exl3EmbedSource{trellis, signs, kBits, static_cast<uint32_t>(rowWords), static_cast<uint32_t>(groups)};
}

void addExl3Tasks(uint8_t *image, const Exl3Section &section, std::vector<std::function<void()>> &tasks) {
  const Exl3Projection &src = *section.source;
  const uint64_t slotTrel = section.descriptor.plane0Bytes / src.experts;
  const uint64_t slotSuh = section.descriptor.plane1Bytes / src.experts;
  const uint64_t slotSvh = section.descriptor.metaTotalBytes / src.experts;
  const uint64_t inTiles = src.columns / EXL3_TILE;
  const uint64_t outTiles = src.rows / EXL3_TILE;
  const uint64_t tileBytes = uint64_t{src.halfwords} * sizeof(uint16_t);
  const auto repackToTileMajor = [inTiles, outTiles, tileBytes](uint8_t *dst, const SourceTensor &trel) {
    const uint64_t rowBytes = outTiles * tileBytes;
    const uint64_t stepTk = std::max<uint64_t>(1, kLoadStepBytes / std::max<uint64_t>(1, rowBytes));
    std::vector<uint8_t> buf(std::min(inTiles, stepTk) * rowBytes);
    for (uint64_t tk0 = 0; tk0 < inTiles; tk0 += stepTk) {
      const uint64_t count = std::min(stepTk, inTiles - tk0);
      trel.read(tk0 * rowBytes, {buf.data(), count * rowBytes});
      for (uint64_t k = 0; k < count; ++k) {
        const uint8_t *srcRow = buf.data() + k * rowBytes;
        for (uint64_t tn = 0; tn < outTiles; ++tn)
          std::memcpy(dst + (tn * inTiles + tk0 + k) * tileBytes, srcRow + tn * tileBytes, tileBytes);
      }
    }
  };
  if (src.experts == 1) {
    const SourceTensor *trel = src.trellis.front();
    const uint64_t rowBytes = outTiles * tileBytes;
    const uint64_t stepTk = std::max<uint64_t>(1, kLoadStepBytes / std::max<uint64_t>(1, rowBytes));
    for (uint64_t tk0 = 0; tk0 < inTiles; tk0 += stepTk) {
      const uint64_t count = std::min(stepTk, inTiles - tk0);
      uint8_t *dst = image + section.trellisOffset;
      tasks.emplace_back([dst, trel, tk0, count, inTiles, outTiles, tileBytes, rowBytes] {
        std::vector<uint8_t> buf(count * rowBytes);
        trel->read(tk0 * rowBytes, {buf.data(), buf.size()});
        for (uint64_t k = 0; k < count; ++k) {
          const uint8_t *srcRow = buf.data() + k * rowBytes;
          for (uint64_t tn = 0; tn < outTiles; ++tn)
            std::memcpy(dst + (tn * inTiles + tk0 + k) * tileBytes, srcRow + tn * tileBytes, tileBytes);
        }
      });
    }
    tasks.emplace_back([image, section, slotSuh] {
      const Exl3Projection &s = *section.source;
      s.suh.front()->read(0, {image + section.suhOffset, slotSuh});
      readSvh(image + section.svhOffset, *s.svh.front(), s.outScales.empty() ? nullptr : s.outScales.front(), s.rows);
    });
    return;
  }
  const uint32_t perTask = static_cast<uint32_t>(std::max<uint64_t>(1, kLoadStepBytes / std::max<uint64_t>(1, slotTrel)));
  for (uint32_t first = 0; first < src.experts; first += perTask) {
    const uint32_t end = std::min(src.experts, first + perTask);
    tasks.emplace_back([image, section, first, end, slotTrel, slotSuh, slotSvh, repackToTileMajor] {
      const Exl3Projection &s = *section.source;
      for (uint32_t e = first; e < end; ++e) {
        repackToTileMajor(image + section.trellisOffset + uint64_t{e} * slotTrel, *s.trellis[e]);
        s.suh[e]->read(0, {image + section.suhOffset + uint64_t{e} * slotSuh, slotSuh});
        s.svh[e]->read(0, {image + section.svhOffset + uint64_t{e} * slotSvh, slotSvh});
      }
    });
  }
}

} // namespace splash::model

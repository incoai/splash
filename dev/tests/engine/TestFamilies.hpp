#pragma once

#include "model/ModelDescriptor.hpp"
#include "ops/GDN.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace splash::test {

// The shapes of every family Splash serves (model::kFamilies), each once, so that a new family's kernels are tested
// with no edit here.

// A family's GDN shape.
template <class Family> [[nodiscard]] ops::GdnShape gdnShape(const Family &family) {
  return {family.gdnKeyHeads,          family.gdnValueHeads,  family.gdnHeadDimension,
          family.convolutionDimension, family.packedGdnWidth, family.gdnSigmoidGate};
}

// Whether a family has GDN layers, not recurrent ones of another operator.
template <class Family> [[nodiscard]] bool hasGdn(const Family &family) {
  return family.gdnLayerCount() && !family.deltaProduct.heads;
}

// Each family's GDN shape, of the families with GDN layers.
[[nodiscard]] inline std::vector<ops::GdnShape> familyGdnShapes() {
  std::vector<ops::GdnShape> shapes;
  model::forEachFamily([&](const auto &family) {
    if (!hasGdn(family)) return;
    const ops::GdnShape shape = gdnShape(family);
    if (std::find(shapes.begin(), shapes.end(), shape) == shapes.end()) shapes.push_back(shape);
  });
  return shapes;
}

// A family's full attention: its query heads over the KV heads and head
// dimension of its pages, and how it reads them.
struct AttentionGeometry final {
  uint32_t queryHeads;
  uint32_t kvHeads;
  uint32_t headDimension;
  kv::Reads reads;

  // Its pages of one attention layer in `format`, in its reader's value order.
  [[nodiscard]] kv::Layout layout(kv::Format format) const {
    return {.attentionLayers = 1, .kvHeads = kvHeads, .headDimension = headDimension, .format = format,
            .valuesTokenMajor = kv::valuesTokenMajorFor(reads), .reads = reads};
  }
  bool operator==(const AttentionGeometry &) const = default;
};
// The Apple10 row whose dense splits score INT8 queries from int8QueriesFromPages pages a split: kNever keeps bf16
// ones, 1 takes INT8 in every split.
[[nodiscard]] constexpr ops::AttentionCalibration attentionRow(uint32_t int8QueriesFromPages) noexcept {
  ops::AttentionCalibration row = ops::kApple10Attention;
  row.int8QueriesFromPages = int8QueriesFromPages;
  return row;
}

[[nodiscard]] constexpr ops::AttentionCalibration onCores(ops::AttentionCalibration row, uint32_t cores) noexcept {
  row.cores = cores;
  return row;
}

// The row on `gpu`: M3 and M4 have no kernels that attend in parts.
[[nodiscard]] constexpr ops::AttentionCalibration onGpu(ops::AttentionCalibration row, GpuClass gpu) noexcept {
  if (gpu == GpuClass::Apple9) row.chunkPart.reset();
  return row;
}

// ops::PagedAttention's rule, written out: one tile takes a split per 16 pages, between 32 and 128; each of more tiles
// one per 32 pages, or its share of 32 to 256. A sparse sequence of several tiles takes the 32's shares alone. A dense
// one of more than 128 tiles runs them in two parts where the first 128 then take two splits; `tail` is the second's.
struct AttentionSplits final {
  uint32_t splits = 0, tail = 0;
};
[[nodiscard]] constexpr AttentionSplits attentionParts(uint32_t rows, uint32_t history, bool sparse,
                                                       uint32_t windowTokens = 0) noexcept {
  const uint32_t windowPages = (windowTokens + 7 + 31) / 32 + 1;
  const uint32_t tiles = (rows + 7) / 8;
  uint64_t pages = sparse && tiles > 1 ? 0 : (uint64_t{history} + rows + 31) / 32;
  if (windowTokens) pages = std::min<uint64_t>(pages, windowPages);
  const auto of = [&](uint32_t part) {
    const uint32_t fewest = std::clamp(32U / part, 1U, 32U);
    const uint32_t most = std::clamp(256U / part, fewest, 32U);
    const auto splits = static_cast<uint32_t>(part == 1 ? std::clamp<uint64_t>((pages + 15) / 16, 32, 128)
                                                        : std::clamp<uint64_t>(pages / 32, fewest, most));
    return windowTokens ? std::min(splits, windowPages) : splits;
  };
  if (sparse || tiles <= 128 || of(128) < 2) return {of(tiles), 0};
  return {of(128), of(tiles - 128)};
}
[[nodiscard]] constexpr uint32_t attentionSplits(uint32_t rows, uint32_t history, bool sparse,
                                                 uint32_t windowTokens = 0) noexcept {
  return attentionParts(rows, history, sparse, windowTokens).splits;
}

// Whether a family attends through ops::PagedAttention, not an operator of its own.
template <class Family> [[nodiscard]] bool attendsPages(const Family &family) {
  return family.relativeAttention().empty() && family.kvLayout().reads != kv::Reads::SelectedTokens;
}
// A family's attention geometry.
template <class Family> [[nodiscard]] AttentionGeometry attentionGeometry(const Family &family) {
  const kv::Layout layout = family.kvLayout();
  return {family.attentionQueryHeads, layout.kvHeads, layout.headDimension, layout.reads};
}
// Each family's full attention of 256-wide heads; heads of 128 run in attention_variants_metal_test.
[[nodiscard]] inline std::vector<AttentionGeometry> familyAttentionGeometries() {
  std::vector<AttentionGeometry> geometries;
  model::forEachFamily([&](const auto &family) {
    const AttentionGeometry geometry = attentionGeometry(family);
    if (!attendsPages(family) || geometry.headDimension != 256) return;
    if (std::find(geometries.begin(), geometries.end(), geometry) == geometries.end())
      geometries.push_back(geometry);
  });
  return geometries;
}

// The KV formats of a geometry's families, in kv::kFormatFacts' order.
[[nodiscard]] inline std::vector<kv::Format> familyKvFormats(const AttentionGeometry &geometry) {
  kv::Formats formats = 0;
  model::forEachFamily([&](const auto &family) {
    if (attendsPages(family) && attentionGeometry(family) == geometry) formats |= family.kvFormats;
  });
  std::vector<kv::Format> result;
  for (const kv::FormatFacts &facts : kv::kFormatFacts)
    if (formats & kv::formatBit(facts.format)) result.push_back(facts.format);
  return result;
}

// The norms that the families `runs` takes store: bf16 first where one loads an MLX checkpoint that keeps them so, then
// F32. Shapes of F32 norms alone have kernels for no other.
template <class Runs> [[nodiscard]] std::vector<bool> normsOfFamilies(Runs runs) {
  bool bfloat16 = false;
  model::forEachFamily([&](const auto &family) {
    if (runs(family)) bfloat16 = bfloat16 || !family.float32NormsOnly;
  });
  return bfloat16 ? std::vector<bool>{false, true} : std::vector<bool>{true};
}
// The norms the families of a GDN shape store.
[[nodiscard]] inline std::vector<bool> familyNorms(const ops::GdnShape &shape) {
  return normsOfFamilies([&](const auto &family) { return hasGdn(family) && gdnShape(family) == shape; });
}
// The norms the families of an attention geometry store, of those whose
// layers attend through the shared attention.
[[nodiscard]] inline std::vector<bool> familyNorms(const AttentionGeometry &geometry) {
  return normsOfFamilies(
      [&](const auto &family) { return attendsPages(family) && attentionGeometry(family) == geometry; });
}

} // namespace splash::test

// What a MoE plan takes from its blocks' formats (ops/KernelSelection.hpp):
// the routers' format, whether the experts take the int8 passes and whether
// most of them decode by grid lookups, over blocks that hold segments no
// GGUF_FMT_* format names: an oQh block's, whose formatId is GGUF_FMT_COUNT,
// and unset ones, whose formatId is F32 rows'. Under the sanitizers no rule
// may index the formats' table by either.
#include "TestChecks.hpp"
#include "ops/KernelSelection.hpp"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <vector>

// The buffer views' members the sources use: these blocks' planes are none.
namespace splash::metal {
struct MetalBuffer::Impl {};
MetalBuffer::MetalBuffer() = default;
MetalBuffer::~MetalBuffer() = default;
MetalBuffer::MetalBuffer(const MetalBuffer &) = default;
MetalBuffer &MetalBuffer::operator=(const MetalBuffer &) = default;
MetalBuffer::MetalBuffer(MetalBuffer &&) noexcept = default;
MetalBuffer &MetalBuffer::operator=(MetalBuffer &&) noexcept = default;
MetalBuffer::operator bool() const noexcept { return static_cast<bool>(impl_); }
} // namespace splash::metal

using namespace splash;
using splash::test::require;

namespace {

ops::QuantizedSegment experts(uint32_t format) {
  ops::QuantizedSegment segment;
  segment.formatId = format;
  if (format != ops::QuantizedSegment::kFloat32)
    segment.layout = format == GGUF_FMT_COUNT ? ops::QuantizedSegment::Layout::Trellis
                                              : ops::QuantizedSegment::Layout::Planes;
  return segment;
}

// A block whose gate and up experts are in one format and down's in another.
ops::BlockMoeWeights block(uint32_t gateUp, uint32_t down, uint32_t router = ops::QuantizedSegment::kFloat32) {
  ops::BlockMoeWeights weights;
  weights.router.formatId = router;
  weights.gate = weights.up = {experts(gateUp), experts(gateUp)};
  weights.down = {experts(down), experts(down)};
  return weights;
}

std::vector<const ops::BlockMoeWeights *> pointers(const std::vector<ops::BlockMoeWeights> &blocks) {
  std::vector<const ops::BlockMoeWeights *> result;
  for (const ops::BlockMoeWeights &weights : blocks) result.push_back(&weights);
  return result;
}

// Most routed expert tensors in the grid lookup formats, whatever the others
// are in: Q2_K, which the register tile's laws class with them, is none.
void gridLookups() {
  constexpr uint32_t oqh = GGUF_FMT_COUNT, unset = ops::QuantizedSegment::kFloat32;
  const auto lookups = [](const std::vector<ops::BlockMoeWeights> &blocks) {
    return ops::moeGridLookupExperts(pointers(blocks));
  };
  for (const uint32_t format : {GGUF_FMT_IQ3XXS, GGUF_FMT_IQ2XXS, GGUF_FMT_IQ2XS, GGUF_FMT_IQ2S, GGUF_FMT_IQ1S,
                                GGUF_FMT_IQ1M}) {
    require(lookups({block(format, format)}) && lookups({block(format, GGUF_FMT_Q4K)}),
            "experts in a grid lookup format are not taken for them");
    require(!lookups({block(format, format), block(GGUF_FMT_Q4K, GGUF_FMT_Q4K)}) &&
                !lookups({block(GGUF_FMT_Q4K, format)}),
            "experts of which half or fewer decode by grid lookups are taken for them");
    require(lookups({block(format, format), block(format, format), block(oqh, oqh)}) &&
                lookups({block(format, format), block(format, oqh)}) &&
                !lookups({block(format, format), block(oqh, oqh)}),
            "oQh experts count as grid lookups, or not among the tensors");
  }
  for (const uint32_t format : {GGUF_FMT_Q2K, GGUF_FMT_Q3K, GGUF_FMT_Q4K, GGUF_FMT_Q80, GGUF_FMT_AF4G64})
    require(!lookups({block(format, format)}), "experts of another format are taken for grid lookups");
  require(!lookups({block(oqh, oqh)}) && !lookups({block(unset, unset)}) && !lookups({}),
          "experts of no GGUF format are taken for grid lookups");
}

// The int8 passes' experts and the routers' format over the same blocks.
void otherRules() {
  constexpr uint32_t oqh = GGUF_FMT_COUNT, unset = ops::QuantizedSegment::kFloat32;
  const ops::MoeShape shape{2048, 256, 8, 512};
  const auto takes = [&](const std::vector<ops::BlockMoeWeights> &blocks) {
    return ops::moeInt8Experts(shape, pointers(blocks));
  };
  require(takes({block(GGUF_FMT_AF4G64, GGUF_FMT_AF5G64)}) &&
              !takes({block(GGUF_FMT_AF4G64, GGUF_FMT_AF4G64), block(oqh, oqh)}) && !takes({block(unset, unset)}),
          "the int8 passes take experts of no format of theirs");
  // Their gate/up pass decodes the gate and the up in one format: a block whose up is in another, as an MLX
  // target's bits a module may make it, keeps the bf16 passes, its routed and shared experts alike.
  for (const bool sharedToo : {false, true}) {
    ops::BlockMoeWeights mixed = block(GGUF_FMT_AF4G64, GGUF_FMT_AF4G64);
    mixed.up.routed = experts(GGUF_FMT_AF5G64);
    if (sharedToo) mixed.up.shared = experts(GGUF_FMT_AF5G64);
    require(!takes({mixed}) && !takes({block(GGUF_FMT_AF4G64, GGUF_FMT_AF4G64), mixed}),
            "the int8 passes take a block whose gate and up are in other formats");
  }
  const std::vector<ops::BlockMoeWeights> routed{block(oqh, oqh, GGUF_FMT_BF16), block(oqh, oqh, GGUF_FMT_BF16),
                                                 block(unset, unset)};
  require(ops::moeRouterFormat(pointers(routed)) == GGUF_FMT_BF16 &&
              ops::moeRouterFormat(pointers({block(oqh, oqh)})) == ops::QuantizedSegment::kFloat32,
          "a target's router format is not most of its blocks'");
}

} // namespace

int main() {
  try {
    gridLookups();
    otherRules();
  } catch (const std::exception &error) {
    std::cerr << "moe_formats_test: FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "moe_formats_test: PASS\n";
}

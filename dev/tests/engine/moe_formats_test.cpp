// What a MoE plan takes from its blocks' formats (ops/KernelSelection.hpp). An oQh or unset segment's formatId is past
// the formats' table, which the sanitizers see a rule index.
#include "TestChecks.hpp"
#include "ops/KernelSelection.hpp"

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

// These blocks' planes are none.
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
  segment.outputSize = 1;
  if (format != ops::QuantizedSegment::kFloat32)
    segment.layout = format == GGUF_FMT_COUNT ? ops::QuantizedSegment::Layout::Trellis
                                              : ops::QuantizedSegment::Layout::Planes;
  return segment;
}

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

// Q2_K, which the register tile's laws class with the grid lookup formats, is none.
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

void otherRules() {
  constexpr uint32_t oqh = GGUF_FMT_COUNT, unset = ops::QuantizedSegment::kFloat32;
  constexpr uint32_t whole = ops::kInt8PassRoutesPerExpert, gateUp = ops::kInt8GateUpRoutesPerExpert;
  ops::BlockMoeWeights shared = block(GGUF_FMT_AF4G64, GGUF_FMT_AF4G64);
  shared.up.shared.outputSize = shared.down.shared.outputSize = 512;
  ops::BlockMoeWeights sharedQ80 = shared, sharedQ6K = shared;
  sharedQ80.up.shared.formatId = sharedQ80.down.shared.formatId = GGUF_FMT_Q80;
  sharedQ6K.up.shared.formatId = GGUF_FMT_Q6K;
  const std::vector<std::pair<std::vector<ops::BlockMoeWeights>, uint32_t>> cases{
      {{block(GGUF_FMT_AF4G64, GGUF_FMT_AF5G64), shared}, whole},
      {{block(GGUF_FMT_AF6G64, GGUF_FMT_AF6G64)}, whole},
      {{block(GGUF_FMT_AF4G64, GGUF_FMT_AF4G64), block(oqh, oqh)}, gateUp},
      {{block(GGUF_FMT_Q4K, GGUF_FMT_Q5K)}, gateUp}, {{block(GGUF_FMT_IQ3XXS, GGUF_FMT_Q6K)}, gateUp},
      {{sharedQ80}, gateUp}, {{sharedQ6K}, 0}, {{block(GGUF_FMT_Q6K, GGUF_FMT_Q4K)}, 0},
      {{block(oqh, oqh), block(unset, unset)}, 0}, {{}, 0}};
  for (const auto &[blocks, routes] : cases)
    require(ops::moeInt8Routes(pointers(blocks)) == routes, "the int8 passes take other experts than their formats'");
  // Ungated blocks, whose passes take int8 rows each by its own format.
  const auto ungated = [](uint32_t up, uint32_t down) {
    ops::BlockMoeWeights weights = block(up, down);
    weights.gate = {};
    return weights;
  };
  const ops::BlockMoeWeights both = ungated(GGUF_FMT_IQ1S, GGUF_FMT_IQ1M),
                             down = ungated(GGUF_FMT_IQ2XS, GGUF_FMT_IQ3XXS),
                             up = ungated(GGUF_FMT_IQ3S, GGUF_FMT_IQ2S),
                             neither = ungated(GGUF_FMT_IQ2S, GGUF_FMT_MXFP4);
  require(ops::moeInt8GateUp(both) && ops::moeInt8Down(both) && !ops::moeInt8GateUp(down) && ops::moeInt8Down(down) &&
              ops::moeInt8GateUp(up) && !ops::moeInt8Down(up) && !ops::moeInt8GateUp(neither) &&
              !ops::moeInt8Down(neither),
          "ungated experts take int8 rows by other formats than theirs");
  for (const ops::BlockMoeWeights &one : {both, down, up})
    require(ops::moeInt8Routes(pointers({neither, one})) == ops::kInt8UngatedRoutesPerExpert,
            "a pass of ungated experts that takes int8 rows does not run");
  require(!ops::moeInt8Routes(pointers({neither})) && ops::moeCodedIntermediate(pointers({both, down})) &&
              !ops::moeCodedIntermediate(pointers({both, up})) && !ops::moeCodedIntermediate(pointers({shared})) &&
              !ops::moeCodedIntermediate({}),
          "the intermediate is coded for other down passes than those on int8 rows");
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

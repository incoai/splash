// The cached form of GDN recurrent layers (ops::StateCodec) against a CPU
// reference, byte for byte: the codes and bf16 scales of every block, and the
// values decoded from them, over fp32 and bf16 running states of every
// family's GDN rows, layers apart by their own strides, and of rows whose
// threads leave most of their threadgroup idle, which write nothing past
// their layer. A block is two threads' halves, so blocks whose largest
// magnitude lies in either half, in both, or nowhere (zeros) check the
// halves' shared scale. Every decoded value is within half its block's step
// of the value coded, and each case's state within the bound measured on the
// models: a relative error of 1%. A block that holds NaN or an infinity in
// either half restores as NaN, every value of it, and the blocks around it
// as the reference codes them, whether the codec coded it or the decode fold
// that stores a reply state's codes (state_code_pair, through
// state_codec_test.metal's kernel).
#include "Bfloat16.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/StateCodec.hpp"

#include "StateCodecReference.hpp"
#include "TestBuffers.hpp"
#include "TestFamilies.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::ops::GdnStateFormat;
using splash::ops::StateCodec;
using splash::ops::StateCodecShape;
using splash::test::require;

constexpr uint32_t kBlock = SPLASH_STATE_CODEC_BLOCK;
using splash::test::codecBf16;
using splash::test::codecWiden;

class Random final {
public:
  explicit Random(uint64_t seed) : state_(seed) {}
  float unit() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>((state_ >> 40) & 0xFFFFFF) / 8388608.0F - 1.0F;
  }

private:
  uint64_t state_;
};

template <class T> T *data(const MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

void submit(MetalBackend &backend, const CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

// A running state of `shape`: rows of values whose magnitudes vary by row,
// as value rows of a GDN state do, with blocks whose largest magnitude lies
// in the first half, the second, or both, and blocks of zeros.
std::vector<float> stateValues(const StateCodecShape &shape, uint64_t seed) {
  Random random(seed);
  std::vector<float> values(uint64_t{shape.layers} * shape.rows * shape.columns);
  for (uint64_t row = 0; row < uint64_t{shape.layers} * shape.rows; ++row) {
    const float magnitude = std::ldexp(1.0F, static_cast<int>(row % 23) - 14);
    for (uint32_t block = 0; block < shape.columns / kBlock; ++block) {
      float *values16 = values.data() + row * shape.columns + block * kBlock;
      const uint32_t kind = static_cast<uint32_t>(row * 7 + block) % 5;
      for (uint32_t i = 0; i < kBlock; ++i)
        values16[i] = kind == 4 ? 0.0F : magnitude * random.unit();
      // The largest magnitude in the first half, the second, or in both.
      if (kind == 0) values16[3] = 1.5F * magnitude;
      if (kind == 1) values16[kBlock - 2] = -1.5F * magnitude;
      if (kind == 2) values16[5] = values16[kBlock - 5] = 1.25F * magnitude;
    }
  }
  return values;
}

void runCase(MetalBackend &backend, uint32_t rows, uint32_t layers, GdnStateFormat format, uint64_t padding) {
  const std::string label = std::to_string(rows) + " rows x " + std::to_string(layers) + " layers " +
                            std::string(splash::ops::formatName(format)) + " state: ";
  const uint32_t columns = 128;
  const uint64_t element = splash::ops::elementBytes(format);
  StateCodecShape shape{layers, rows, columns, 0, 0, format};
  shape.stateLayerBytes = shape.stateBytes() + padding;
  shape.codesLayerBytes = shape.codesBytes() + padding;
  require(shape.valid(), label + "the shape is not valid");
  std::vector<float> values = stateValues(shape, rows * 31 + layers);
  if (format == GdnStateFormat::BFloat16)
    for (float &value : values) value = codecWiden(codecBf16(value));

  MetalBuffer state = splash::test::sharedBuffer(backend, uint64_t{layers} * shape.stateLayerBytes);
  MetalBuffer codes = splash::test::sharedBuffer(backend, uint64_t{layers} * shape.codesLayerBytes);
  MetalBuffer decoded = splash::test::sharedBuffer(backend, uint64_t{layers} * shape.stateLayerBytes);
  // What the codec leaves alone: the bytes between layers.
  constexpr uint8_t kUntouched = 0x5A;
  std::memset(codes.contents(), kUntouched, codes.sizeBytes());
  std::memset(decoded.contents(), kUntouched, decoded.sizeBytes());
  const uint64_t layerValues = uint64_t{rows} * columns;
  for (uint32_t layer = 0; layer < layers; ++layer)
    for (uint64_t i = 0; i < layerValues; ++i) {
      std::byte *at = data<std::byte>(state) + layer * shape.stateLayerBytes + i * element;
      const float value = values[layer * layerValues + i];
      if (format == GdnStateFormat::Float32)
        std::memcpy(at, &value, 4);
      else {
        const uint16_t narrow = codecBf16(value);
        std::memcpy(at, &narrow, 2);
      }
    }
  CommandGraph graph;
  StateCodec::addQuantize(graph, state, codes, shape);
  StateCodec::addDequantize(graph, codes, decoded, shape);
  require(graph.dispatches().size() == 2, label + "a codec is not one dispatch each way");
  submit(backend, graph);

  double squaredError = 0.0, squaredNorm = 0.0;
  for (uint32_t layer = 0; layer < layers; ++layer) {
    const auto *layerCodes = data<int8_t>(codes) + layer * shape.codesLayerBytes;
    const std::vector<uint8_t> reference =
        splash::test::stateCodesReference(values.data() + layer * layerValues, rows, columns);
    require(std::memcmp(layerCodes, reference.data(), reference.size()) == 0,
            label + "the codes and scales of layer " + std::to_string(layer) + " are not the reference's");
    const auto *layerScales = reinterpret_cast<const uint16_t *>(layerCodes + state_codec_scales_offset(rows, columns));
    const std::byte *layerDecoded = data<std::byte>(decoded) + layer * shape.stateLayerBytes;
    for (uint64_t index = 0; index < layerValues; ++index) {
      const float value = values[layer * layerValues + index];
      const float step = codecWiden(layerScales[index / kBlock]);
      const float exact = static_cast<float>(layerCodes[index]) * step;
      float got = 0.0F;
      if (format == GdnStateFormat::Float32) {
        std::memcpy(&got, layerDecoded + index * 4, 4);
        require(got == exact, label + "a decoded value is not its code times its scale");
      } else {
        uint16_t narrow = 0;
        std::memcpy(&narrow, layerDecoded + index * 2, 2);
        require(narrow == codecBf16(exact), label + "a decoded bf16 value is not its code times its scale, rounded");
        got = codecWiden(narrow);
      }
      // Half a step, and the bf16 rounding of a bf16 state's value.
      const double bound = 0.5 * step * (1.0 + 1e-6) +
                           (format == GdnStateFormat::BFloat16 ? std::ldexp(std::fabs(exact), -8) : 0.0);
      require(std::fabs(double(got) - value) <= bound,
              label + "a decoded value is further than half a step from the value coded");
      squaredError += (double(got) - value) * (double(got) - value);
      squaredNorm += double(value) * value;
    }
  }
  const auto untouched = [&](const MetalBuffer &buffer, uint64_t layerStride, uint64_t layerBytes) {
    for (uint32_t layer = 0; layer < layers; ++layer)
      for (uint64_t at = layer * layerStride + layerBytes; at < (layer + 1) * layerStride; ++at)
        if (data<uint8_t>(buffer)[at] != kUntouched)
          return false;
    return true;
  };
  require(untouched(codes, shape.codesLayerBytes, shape.codesBytes()) &&
              untouched(decoded, shape.stateLayerBytes, shape.stateBytes()),
          label + "the codec wrote past a layer");
  const double relative = std::sqrt(squaredError / squaredNorm);
  require(relative < 0.01, label + "the state's relative error exceeds 1%");
  std::cout << label << "codes, scales and decoded values are the reference's, relative error " << relative << '\n';
}

// A state that is not finite stays so: a block holding NaN, +inf or -inf in
// either thread's half restores as NaN, every value of it, where its largest
// finite magnitude, or zero, would make one a finite value the state never
// held; the blocks around it code as the reference codes them. With `fold`
// the decode fold codes the state, sixteen lanes a block, whose first holds its
// first value and whose last its last one, where the values not finite lie.
void nonFiniteBlocks(MetalBackend &backend, GdnStateFormat format, bool fold) {
  const std::string label = std::string(splash::ops::formatName(format)) +
                            (fold ? " state the decode fold codes" : " state") + " with values not finite: ";
  constexpr uint32_t rows = 8, columns = 128, blocksPerRow = columns / kBlock;
  StateCodecShape shape{1, rows, columns, 0, 0, format};
  shape.stateLayerBytes = shape.stateBytes();
  shape.codesLayerBytes = shape.codesBytes();
  std::vector<float> values = stateValues(shape, 5);
  // Block by block: NaN, +inf and -inf, each in the first half and in the
  // second, alone, beside finite values or in a block otherwise of zeros.
  const float kinds[] = {NAN, INFINITY, -INFINITY};
  std::vector<bool> finite(rows * blocksPerRow, true);
  for (uint32_t kind = 0; kind < 6; ++kind) {
    const uint32_t block = 3 * kind + 1;
    float *at = values.data() + block * kBlock;
    if (kind >= 3) std::fill(at, at + kBlock, 0.0F);
    at[kind % 2 ? kBlock - 1 : 0] = kinds[kind % 3];
    finite[block] = false;
  }
  if (format == GdnStateFormat::BFloat16)
    for (float &value : values) value = codecWiden(codecBf16(value));
  const uint64_t element = splash::ops::elementBytes(format);
  MetalBuffer state = splash::test::sharedBuffer(backend, shape.stateBytes());
  MetalBuffer codes = splash::test::sharedBuffer(backend, shape.codesBytes());
  MetalBuffer decoded = splash::test::sharedBuffer(backend, shape.stateBytes());
  for (uint64_t i = 0; i < values.size(); ++i) {
    if (format == GdnStateFormat::Float32)
      std::memcpy(data<std::byte>(state) + i * element, &values[i], 4);
    else {
      const uint16_t narrow = codecBf16(values[i]);
      std::memcpy(data<std::byte>(state) + i * element, &narrow, 2);
    }
  }
  CommandGraph graph;
  if (fold) {
    MetalBuffer wide = splash::test::sharedBuffer(backend, values.size() * sizeof(float));
    std::memcpy(wide.contents(), values.data(), values.size() * sizeof(float));
    require(finite.size() % 2 == 0, label + "a simdgroup of the fold codes two blocks");
    graph.add(format == GdnStateFormat::Float32 ? "test_state_code_pair_f32" : "test_state_code_pair_bf16",
              {wide, codes}, static_cast<uint32_t>(state_codec_scales_offset(rows, columns)), {finite.size() / 2, 1, 1},
              {32, 1, 1});
  } else {
    StateCodec::addQuantize(graph, state, codes, shape);
  }
  StateCodec::addDequantize(graph, codes, decoded, shape);
  submit(backend, graph);
  // The reference of the finite blocks, the others zeros.
  std::vector<float> finiteValues = values;
  for (uint32_t block = 0; block < finite.size(); ++block)
    if (!finite[block]) std::fill_n(finiteValues.begin() + block * kBlock, kBlock, 0.0F);
  const std::vector<uint8_t> reference = splash::test::stateCodesReference(finiteValues.data(), rows, columns);
  const auto *scales = reinterpret_cast<const uint16_t *>(data<uint8_t>(codes) + state_codec_scales_offset(rows, columns));
  const auto *referenceScales =
      reinterpret_cast<const uint16_t *>(reference.data() + state_codec_scales_offset(rows, columns));
  for (uint32_t block = 0; block < finite.size(); ++block) {
    const std::string where = label + "block " + std::to_string(block) + " ";
    for (uint32_t i = 0; i < kBlock; ++i) {
      const uint64_t index = uint64_t{block} * kBlock + i;
      float got = 0.0F;
      if (format == GdnStateFormat::Float32)
        std::memcpy(&got, data<std::byte>(decoded) + index * 4, 4);
      else {
        uint16_t narrow = 0;
        std::memcpy(&narrow, data<std::byte>(decoded) + index * 2, 2);
        got = codecWiden(narrow);
      }
      if (!finite[block])
        require(std::isnan(got), where + "restored a value as " + std::to_string(got) + ", not NaN");
      else
        require(data<uint8_t>(codes)[index] == reference[index] && std::isfinite(got),
                where + "of finite values did not code as the reference beside one that is not finite");
    }
    if (finite[block])
      require(scales[block] == referenceScales[block], where + "has another scale than the reference's");
  }
  std::cout << label << "its blocks that are not restore as NaN\n";
}

// Each buffer at the extent the codec reaches and one element/byte short:
// both inputs and outputs of quantize, dequantize, and state_copy across
// aligned and unaligned strides, plus copy destination stride rejection.
void bufferExtents(MetalBackend &backend, GdnStateFormat format) {
  const uint64_t element = splash::ops::elementBytes(format);
  for (const auto [statePad, codesPad] :
       std::initializer_list<std::pair<uint64_t, uint64_t>>{{4096, 4096}, {1, 1}, {2, 4}}) {
    StateCodecShape shape{2, 256, 128, 0, 0, format};
    shape.stateLayerBytes = shape.stateBytes() + statePad;
    shape.codesLayerBytes = shape.codesBytes() + codesPad;
    const uint64_t stateExtent = shape.stateLayerBytes + shape.stateBytes();
    const uint64_t codesExtent = shape.codesLayerBytes + shape.codesBytes();
    const MetalBuffer state = splash::test::sharedBuffer(backend, stateExtent);
    const MetalBuffer codes = splash::test::sharedBuffer(backend, codesExtent);
    const uint64_t stateStep = (stateExtent % element == 0) ? element : 1;
    const uint64_t codesStep = (codesExtent % 2 == 0) ? 2 : 1;
    splash::test::requireExtent(backend, state, stateExtent, stateStep, "state codec state",
                                [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                  StateCodec::addQuantize(graph, buffer, codes, shape);
                                });
    splash::test::requireExtent(backend, codes, codesExtent, codesStep, "state codec codes",
                                [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                  StateCodec::addQuantize(graph, state, buffer, shape);
                                });
    splash::test::requireExtent(backend, codes, codesExtent, codesStep, "state codec codes",
                                [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                  StateCodec::addDequantize(graph, buffer, state, shape);
                                });
    splash::test::requireExtent(backend, state, stateExtent, stateStep, "state codec state",
                                [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                  StateCodec::addDequantize(graph, codes, buffer, shape);
                                });
    StateCodecShape copyShape = shape;
    copyShape.codesLayerBytes = shape.stateBytes() + codesPad;
    const uint64_t dstExtent = copyShape.codesLayerBytes + copyShape.stateBytes();
    const MetalBuffer dst = splash::test::sharedBuffer(backend, dstExtent);
    splash::test::requireExtent(backend, state, stateExtent, 1, "state copy source",
                                [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                  StateCodec::addCopy(graph, buffer, dst, copyShape);
                                });
    splash::test::requireExtent(backend, dst, dstExtent, 1, "state copy destination",
                                [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                  StateCodec::addCopy(graph, state, buffer, copyShape);
                                });
  }
  // StateCodecShape::valid() allows codesLayerBytes >= codesBytes(), which is
  // smaller than stateBytes(); StateCodec::addCopy must reject it.
  {
    StateCodecShape shortCopy{2, 1, 32, 0, 0, format};
    shortCopy.stateLayerBytes = shortCopy.stateBytes();
    shortCopy.codesLayerBytes = shortCopy.stateBytes() - 1;
    require(shortCopy.valid(), "shortCopy should be valid for quantize/dequantize");
    const MetalBuffer buf = splash::test::sharedBuffer(backend, 2 * shortCopy.stateBytes());
    CommandGraph refused;
    splash::test::rejects([&] { StateCodec::addCopy(refused, buf, buf, shortCopy); }, "invalid state copy shape",
                          "state_copy accepted codesLayerBytes < stateBytes()");
    require(refused.empty(), "rejected state_copy encoded a dispatch");
  }
}

void verifyUnalignedQuantizeCase(MetalBackend &backend, const StateCodecShape &shape, uint64_t stateOffset,
                                 uint64_t codesOffset, uint64_t decodedOffset, uint64_t seed, uint64_t tailGuard,
                                 const std::string &label) {
  require(shape.valid(), label + "shape invalid");
  const uint64_t element = splash::ops::elementBytes(shape.format);
  const uint64_t layerValues = uint64_t{shape.rows} * shape.columns;
  const uint64_t blocksPerLayer = layerValues / kBlock;
  std::vector<float> values = stateValues(shape, seed);
  // Exercise every block interaction on every layer (both aligned and unaligned):
  //   block 0: finite, max magnitude in first half only
  //   block 1: finite, max magnitude in second half only
  //   block 2: all-zero (including -0.0F)
  //   block 3/4: NaN in first half only / second half only
  //   block 5/6: +Inf in first half only / second half only
  //   block 7/8: -Inf in first half only / second half only
  //   block 9+: finite blocks untouched by adjacent non-finite blocks
  for (uint32_t layer = 0; layer < shape.layers; ++layer) {
    float *layerData = values.data() + layer * layerValues;
    if (blocksPerLayer >= 1) {
      for (uint32_t i = 0; i < kBlock; ++i) layerData[i] *= 0.25F;
      layerData[5] = 2.0F;
    }
    if (blocksPerLayer >= 2) {
      for (uint32_t i = 0; i < kBlock; ++i) layerData[kBlock + i] *= 0.25F;
      layerData[kBlock + kBlock - 3] = -2.0F;
    }
    if (blocksPerLayer >= 3) {
      for (uint32_t i = 0; i < kBlock; ++i) layerData[2 * kBlock + i] = (i & 1) ? -0.0F : 0.0F;
    }
    if (blocksPerLayer >= 4) layerData[3 * kBlock + 3] = std::numeric_limits<float>::quiet_NaN();
    if (blocksPerLayer >= 5) layerData[4 * kBlock + kBlock - 4] = std::numeric_limits<float>::quiet_NaN();
    if (blocksPerLayer >= 6) layerData[5 * kBlock + 7] = std::numeric_limits<float>::infinity();
    if (blocksPerLayer >= 7) layerData[6 * kBlock + kBlock - 2] = std::numeric_limits<float>::infinity();
    if (blocksPerLayer >= 8) layerData[7 * kBlock + 11] = -std::numeric_limits<float>::infinity();
    if (blocksPerLayer >= 9) layerData[8 * kBlock + kBlock - 6] = -std::numeric_limits<float>::infinity();
  }
  if (shape.format == GdnStateFormat::BFloat16)
    for (float &value : values)
      if (std::isfinite(value)) value = codecWiden(codecBf16(value));

  constexpr uint8_t kSentinel = 0x5A;
  const uint64_t stateExtent = uint64_t{shape.layers - 1} * shape.stateLayerBytes + shape.stateBytes();
  const uint64_t codesExtent = uint64_t{shape.layers - 1} * shape.codesLayerBytes + shape.codesBytes();
  // When tailGuard == 0, the backing MTLBuffer itself ends at exactExtent so
  // Metal Shader Validation catches any 1-byte over-read or over-write past the
  // last layer; when tailGuard > 0, sentinel checks also verify trailing bytes.
  MetalBuffer stateBacking = splash::test::sharedBuffer(backend, stateOffset + stateExtent + tailGuard);
  MetalBuffer codesBacking = splash::test::sharedBuffer(backend, codesOffset + codesExtent + tailGuard);
  MetalBuffer decodedBacking = splash::test::sharedBuffer(backend, decodedOffset + stateExtent + tailGuard);
  std::memset(stateBacking.contents(), kSentinel, stateBacking.sizeBytes());
  std::memset(codesBacking.contents(), kSentinel, codesBacking.sizeBytes());
  std::memset(decodedBacking.contents(), kSentinel, decodedBacking.sizeBytes());

  for (uint32_t layer = 0; layer < shape.layers; ++layer)
    for (uint64_t i = 0; i < layerValues; ++i) {
      std::byte *at = data<std::byte>(stateBacking) + stateOffset + layer * shape.stateLayerBytes + i * element;
      const float value = values[layer * layerValues + i];
      if (shape.format == GdnStateFormat::Float32)
        std::memcpy(at, &value, 4);
      else {
        const uint16_t narrow = codecBf16(value);
        std::memcpy(at, &narrow, 2);
      }
    }

  MetalBuffer state = backend.view(stateBacking, stateOffset, stateExtent);
  MetalBuffer codes = backend.view(codesBacking, codesOffset, codesExtent);
  MetalBuffer decoded = backend.view(decodedBacking, decodedOffset, stateExtent);

  CommandGraph graph;
  StateCodec::addQuantize(graph, state, codes, shape);
  StateCodec::addDequantize(graph, codes, decoded, shape);
  submit(backend, graph);

  const auto checkRange = [&](const MetalBuffer &buf, uint64_t begin, uint64_t end, const std::string &what) {
    const auto *bytes = data<uint8_t>(buf);
    for (uint64_t pos = begin; pos < end; ++pos)
      require(bytes[pos] == kSentinel, label + what + " sentinel corrupted at byte " + std::to_string(pos));
  };
  checkRange(codesBacking, 0, codesOffset, "codes leading");
  checkRange(codesBacking, codesOffset + codesExtent, codesBacking.sizeBytes(), "codes trailing");
  checkRange(decodedBacking, 0, decodedOffset, "decoded leading");
  checkRange(decodedBacking, decodedOffset + stateExtent, decodedBacking.sizeBytes(), "decoded trailing");

  const uint64_t scalesOffset = state_codec_scales_offset(shape.rows, shape.columns);
  for (uint32_t layer = 0; layer < shape.layers; ++layer) {
    const auto *layerCodes = data<uint8_t>(codesBacking) + codesOffset + layer * shape.codesLayerBytes;
    const std::vector<uint8_t> reference =
        splash::test::stateCodesReference(values.data() + layer * layerValues, shape.rows, shape.columns);
    require(std::memcmp(layerCodes, reference.data(), reference.size()) == 0,
            label + "codes/scales mismatch on layer " + std::to_string(layer));
    if (layer + 1 < shape.layers) {
      checkRange(codesBacking, codesOffset + layer * shape.codesLayerBytes + shape.codesBytes(),
                 codesOffset + (layer + 1) * shape.codesLayerBytes, "codes inter-layer " + std::to_string(layer));
      checkRange(decodedBacking, decodedOffset + layer * shape.stateLayerBytes + shape.stateBytes(),
                 decodedOffset + (layer + 1) * shape.stateLayerBytes, "decoded inter-layer " + std::to_string(layer));
    }
    const std::byte *layerDecoded = data<std::byte>(decodedBacking) + decodedOffset + layer * shape.stateLayerBytes;
    for (uint64_t block = 0; block < blocksPerLayer; ++block) {
      uint16_t scale = 0;
      std::memcpy(&scale, layerCodes + scalesOffset + block * 2, 2);
      const float widenedScale = codecWiden(scale);
      for (uint32_t j = 0; j < kBlock; ++j) {
        const uint64_t i = block * kBlock + j;
        const float exact = static_cast<float>(static_cast<int8_t>(layerCodes[i])) * widenedScale;
        if (shape.format == GdnStateFormat::Float32) {
          float got = 0.0F;
          std::memcpy(&got, layerDecoded + i * 4, 4);
          require(std::isnan(exact) ? std::isnan(got) : (got == exact),
                  label + "decoded f32 mismatch on layer " + std::to_string(layer));
        } else {
          uint16_t got = 0;
          std::memcpy(&got, layerDecoded + i * 2, 2);
          require(std::isnan(exact) ? std::isnan(codecWiden(got)) : (got == codecBf16(exact)),
                  label + "decoded bf16 mismatch on layer " + std::to_string(layer));
        }
      }
    }
  }
}

uint8_t copyTestByte(uint32_t layer, uint64_t index) {
  uint64_t x = (uint64_t{layer + 1} * 0x9E3779B97F4A7C15ULL) ^ (index * 0xBF58476D1CE4E5B9ULL);
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  return static_cast<uint8_t>((x ^ (x >> 31)) & 0xFFU);
}

void verifyUnalignedCopyCase(MetalBackend &backend, const StateCodecShape &shape, uint64_t fromOffset,
                             uint64_t toOffset, uint64_t tailGuard, const std::string &label) {
  require(shape.valid(), label + "shape invalid");
  constexpr uint8_t kFromSentinel = 0x33;
  constexpr uint8_t kToSentinel = 0xA5;
  const uint64_t fromExtent = uint64_t{shape.layers - 1} * shape.stateLayerBytes + shape.stateBytes();
  const uint64_t toExtent = uint64_t{shape.layers - 1} * shape.codesLayerBytes + shape.stateBytes();
  MetalBuffer fromBacking = splash::test::sharedBuffer(backend, fromOffset + fromExtent + tailGuard);
  MetalBuffer toBacking = splash::test::sharedBuffer(backend, toOffset + toExtent + tailGuard);
  std::memset(fromBacking.contents(), kFromSentinel, fromBacking.sizeBytes());
  std::memset(toBacking.contents(), kToSentinel, toBacking.sizeBytes());
  for (uint32_t layer = 0; layer < shape.layers; ++layer)
    for (uint64_t i = 0; i < shape.stateBytes(); ++i)
      data<uint8_t>(fromBacking)[fromOffset + layer * shape.stateLayerBytes + i] = copyTestByte(layer, i);

  MetalBuffer from = backend.view(fromBacking, fromOffset, fromExtent);
  MetalBuffer to = backend.view(toBacking, toOffset, toExtent);
  CommandGraph graph;
  StateCodec::addCopy(graph, from, to, shape);
  submit(backend, graph);

  const auto checkSentinel = [&](uint64_t begin, uint64_t end, const std::string &what) {
    const auto *bytes = data<uint8_t>(toBacking);
    for (uint64_t pos = begin; pos < end; ++pos)
      require(bytes[pos] == kToSentinel, label + what + " sentinel corrupted at byte " + std::to_string(pos));
  };
  checkSentinel(0, toOffset, "to leading");
  checkSentinel(toOffset + toExtent, toBacking.sizeBytes(), "to trailing");
  for (uint32_t layer = 0; layer < shape.layers; ++layer) {
    require(std::memcmp(data<uint8_t>(fromBacking) + fromOffset + layer * shape.stateLayerBytes,
                        data<uint8_t>(toBacking) + toOffset + layer * shape.codesLayerBytes, shape.stateBytes()) == 0,
            label + "copied bytes mismatch on layer " + std::to_string(layer));
    if (layer + 1 < shape.layers)
      checkSentinel(toOffset + layer * shape.codesLayerBytes + shape.stateBytes(),
                    toOffset + (layer + 1) * shape.codesLayerBytes, "to inter-layer " + std::to_string(layer));
  }
}

// Shapes and buffer views whose layer strides or base offsets are unaligned
// (8-byte, 4-byte, 2-byte, and 1-byte): exercises every alignment tier in
// state_quantize, state_dequantize, and state_copy — including the 4-byte
// char4 fallback, 2-byte-only state strides, asymmetric copy strides,
// unaligned layer-0 base offsets, multi-layer residue sweeps, multi-threadgroup
// dispatches, single-half non-finite shuffle propagation in both directions,
// minimum 1-block shapes, and physically exact MTLBuffer allocations.
void oddLayerStride(MetalBackend &backend, GdnStateFormat format) {
  const std::string fmt(splash::ops::formatName(format));
  // 9 blocks (288 elements) per layer:
  //   stateBytes = 1152 (fp32) / 576 (bf16), both 16-byte aligned;
  //   codesBytes = 288 + 18 = 306 (2-byte aligned, mod 16 == 2, mod 4 == 2).
  constexpr uint32_t kCols = 288;
  const uint64_t elem = splash::ops::elementBytes(format);
  const uint64_t baseState = uint64_t{kCols} * elem;
  const uint64_t baseCodes = state_codec_layer_bytes(1, kCols); // 306
  // Align codesStride up to 16 (320) and 4-but-not-16 (308).
  const uint64_t codesAlign16 = baseCodes + 14; // 320 (% 16 == 0)
  const uint64_t codesAlign4 = baseCodes + 2;   // 308 (% 16 == 4, % 4 == 0 -> char4 path)
  const uint64_t codesAlign2 = baseCodes;       // 306 (tight zero-padding, % 4 == 2)
  const uint64_t codesAlign1 = baseCodes + 1;   // 307 (% 4 == 3, odd scale address)

  struct StrideCase {
    uint32_t layers;
    uint64_t stateStride;
    uint64_t codesStride;
  };
  const std::initializer_list<StrideCase> strideCases = {
      {2, baseState, codesAlign2},     // tight zero-padding: vec4 state + byte codes + 2B scale
      {2, baseState, codesAlign4},     // vec4 state + 4B char4 codes + 2B scale
      {2, baseState, codesAlign1},     // vec4 state + byte codes + 1B scale
      {2, baseState + 8, codesAlign16},// fp32: 4B scalar + char4 codes; bf16: 8B fast path
      {2, baseState + 4, codesAlign16},// scalar state + 16B->char4 codes + 2B scale
      {2, baseState + 2, codesAlign16},// fp32: 2B->byte state; bf16: 2B scalar + char4 codes
      {2, baseState + 1, codesAlign16},// 1B byte state + 16B->char4 codes + 2B scale
      {2, baseState + 4, codesAlign1}, // scalar state + byte codes + 1B scale
      {2, baseState + 2, codesAlign1}, // 2B state (fp32 byte / bf16 scalar) + byte codes + 1B scale
      {5, baseState + 1, codesAlign1}, // 5-layer sweep across all mod-4 residues (0,1,2,3,0)
  };
  for (const StrideCase &c : strideCases) {
    const StateCodecShape shape{c.layers, 1, kCols, c.stateStride, c.codesStride, format};
    const std::string label = fmt + " " + std::to_string(c.layers) + "L strides (" + std::to_string(c.stateStride) +
                              ", " + std::to_string(c.codesStride) + "): ";
    // Run with trailing sentinels (catches stray writes) and with physically
    // exact backing allocations (lets Metal Shader Validation catch over-reads).
    verifyUnalignedQuantizeCase(backend, shape, 0, 0, 0, 77 + c.stateStride + c.codesStride, 32, label);
    verifyUnalignedQuantizeCase(backend, shape, 0, 0, 0, 77 + c.stateStride + c.codesStride, 0, label + "exact: ");
  }
  std::cout << fmt << " unaligned layer-stride matrix (" << strideCases.size() << " cases x exact+guarded) matches reference\n";

  // Minimum single-block shape (rows=1, cols=32): codesBytes = 34 (% 4 == 2).
  {
    const uint64_t minState = uint64_t{kBlock} * elem;
    const uint64_t minCodes = state_codec_layer_bytes(1, kBlock); // 34
    for (const auto [sStride, cStride] : std::initializer_list<std::pair<uint64_t, uint64_t>>{
             {minState, minCodes},         // tight zero-padding 1-block
             {minState + 1, minCodes + 1}, // odd-stride 1-block
         }) {
      const StateCodecShape shape{3, 1, kBlock, sStride, cStride, format};
      verifyUnalignedQuantizeCase(backend, shape, 0, 0, 0, 313 + sStride + cStride, 0,
                                  fmt + " 1-block exact strides (" + std::to_string(sStride) + ", " +
                                      std::to_string(cStride) + "): ");
    }
    const StateCodecShape copyMin{3, 1, kBlock, minState + 1, minState + 2, format};
    verifyUnalignedCopyCase(backend, copyMin, 0, 0, 0, fmt + " 1-block exact state_copy: ");
  }

  // Unaligned base buffer views (layer 0 itself is unaligned via MetalBuffer view offset).
  // Exercises element-aligned (4B/2B) and arbitrary byte-aligned (1B/2B/4B) base views on
  // state, codes, and decoded buffers.
  struct OffsetCase {
    uint32_t layers;
    uint64_t stateOff;
    uint64_t codesOff;
    uint64_t decodedOff;
  };
  const std::initializer_list<OffsetCase> offsetCases = {
      {1, 0, 4, 0},       // 1L: aligned state, 4B codes offset (char4 branch on layer 0)
      {1, 0, 2, 0},       // 1L: aligned state, 2B codes offset (byte codes, 2B scale)
      {1, 0, 1, 0},       // 1L: aligned state, 1B codes offset (byte codes, 1B scale)
      {1, elem, 0, elem}, // 1L: scalar-aligned state offset (4B fp32 / 2B bf16), aligned codes (char4)
      {2, elem, 1, 0},    // 2L: unaligned base + aligned stride
      {2, 0, 4, elem},    // 2L: asymmetric quantize/dequantize state offsets
      {1, 1, 1, 1},       // 1L: 1-byte base offset on all buffers
      {1, 2, 2, 2},       // 1L: 2-byte base offset on all buffers
  };
  for (const OffsetCase &o : offsetCases) {
    const StateCodecShape shape{o.layers, 1, kCols, baseState, codesAlign16, format};
    const std::string label = fmt + " " + std::to_string(o.layers) + "L base offsets (" + std::to_string(o.stateOff) +
                              ", " + std::to_string(o.codesOff) + ", " + std::to_string(o.decodedOff) + "): ";
    const uint64_t seed = 503 + o.stateOff * 17 + o.codesOff * 31 + o.decodedOff * 53;
    verifyUnalignedQuantizeCase(backend, shape, o.stateOff, o.codesOff, o.decodedOff, seed, 32, label);
    verifyUnalignedQuantizeCase(backend, shape, o.stateOff, o.codesOff, o.decodedOff, seed, 0, label + "exact: ");
  }
  // Reverse transition: layer 0 is 1-byte unaligned (offset 1) and layer 1 lands
  // on a 16-byte aligned boundary (offset 1 + stride == base + 16), exercising
  // unaligned->fast-path switching within a single dispatch.
  {
    const StateCodecShape shape{2, 1, kCols, baseState + 15, codesAlign16 + 15, format};
    verifyUnalignedQuantizeCase(backend, shape, 1, 1, 1, 709 + baseState, 32,
                                fmt + " 2L unaligned-to-aligned transition: ");
    verifyUnalignedQuantizeCase(backend, shape, 1, 1, 1, 709 + baseState, 0,
                                fmt + " 2L unaligned-to-aligned transition exact: ");
  }
  std::cout << fmt << " unaligned base-offset matrix (" << (offsetCases.size() + 1)
            << " cases x exact+guarded) matches reference\n";

  // Multi-row, multi-threadgroup (296 threads across 2 threadgroups, leaving
  // 216 idle tail threads) with odd and 4-byte-aligned layer strides.
  {
    constexpr uint32_t kRows = 37, kWideCols = 128;
    const uint64_t wideState = uint64_t{kRows} * kWideCols * elem;
    const uint64_t wideCodes = state_codec_layer_bytes(kRows, kWideCols); // 5032 (% 16 == 8, % 4 == 0)
    for (const auto [sStride, cStride] : std::initializer_list<std::pair<uint64_t, uint64_t>>{
             {wideState, wideCodes},         // tight 4B-aligned codes across 2 threadgroups (char4)
             {wideState + 1, wideCodes + 1}, // odd strides across 3 layers and 2 threadgroups
         }) {
      const StateCodecShape shape{3, kRows, kWideCols, sStride, cStride, format};
      const std::string label = fmt + " 37x128x3L strides (" + std::to_string(sStride) + ", " +
                                std::to_string(cStride) + "): ";
      verifyUnalignedQuantizeCase(backend, shape, 0, 0, 0, 911 + sStride + cStride, 32, label);
      verifyUnalignedQuantizeCase(backend, shape, 0, 0, 0, 911 + sStride + cStride, 0, label + "exact: ");
    }
    std::cout << fmt << " multi-threadgroup unaligned quantize/dequantize matches reference\n";
  }

  // state_copy: symmetric & asymmetric layer strides, 5-layer residue sweep,
  // unaligned base offsets, and multi-threadgroup unaligned copy.
  struct CopyCase {
    uint32_t layers;
    uint64_t fromStride;
    uint64_t toStride;
    uint64_t fromOff;
    uint64_t toOff;
  };
  const std::initializer_list<CopyCase> copyCases = {
      {2, baseState, baseState, 0, 0},           // 16B aligned fast path
      {2, baseState + 4, baseState + 4, 0, 0},   // 4B symmetric -> uint tier
      {2, baseState, baseState + 4, 0, 0},       // 16B src, 4B dst -> uint tier
      {2, baseState + 4, baseState, 0, 0},       // 4B src, 16B dst -> uint tier
      {2, baseState + 2, baseState + 2, 0, 0},   // 2B symmetric -> byte tier
      {2, baseState, baseState + 2, 0, 0},       // 16B src, 2B dst -> byte tier
      {2, baseState + 2, baseState, 0, 0},       // 2B src, 16B dst -> byte tier
      {2, baseState, baseState + 1, 0, 0},       // 16B src, 1B dst -> byte tier
      {2, baseState + 1, baseState, 0, 0},       // 1B src, 16B dst -> byte tier
      {2, baseState + 4, baseState + 1, 0, 0},   // 4B src, 1B dst -> byte tier
      {2, baseState + 1, baseState + 4, 0, 0},   // 1B src, 4B dst -> byte tier
      {5, baseState + 1, baseState + 1, 0, 0},   // 5-layer residue sweep (mod 4: 0,1,2,3,0)
      {1, baseState, baseState, 0, 4},           // base offset: 16B src, 4B dst
      {1, baseState, baseState, 4, 0},           // base offset: 4B src, 16B dst
      {1, baseState, baseState, 0, 2},           // base offset: 16B src, 2B dst
      {1, baseState, baseState, 2, 0},           // base offset: 2B src, 16B dst
      {1, baseState, baseState, 0, 1},           // base offset: 16B src, 1B dst
      {1, baseState, baseState, 1, 0},           // base offset: 1B src, 16B dst
      {2, baseState + 4, baseState + 1, 1, 4},   // combined asymmetric offsets + strides
      {2, baseState + 15, baseState + 15, 1, 1}, // reverse transition: layer 0 byte tier -> layer 1 uint4 fast path
  };
  for (const CopyCase &c : copyCases) {
    const StateCodecShape shape{c.layers, 1, kCols, c.fromStride, c.toStride, format};
    const std::string label = fmt + " state_copy " + std::to_string(c.layers) + "L strides (" +
                              std::to_string(c.fromStride) + ", " + std::to_string(c.toStride) + ") offsets (" +
                              std::to_string(c.fromOff) + ", " + std::to_string(c.toOff) + "): ";
    verifyUnalignedCopyCase(backend, shape, c.fromOff, c.toOff, 32, label);
    verifyUnalignedCopyCase(backend, shape, c.fromOff, c.toOff, 0, label + "exact: ");
  }
  {
    constexpr uint32_t kRows = 37, kWideCols = 128;
    const uint64_t wideState = uint64_t{kRows} * kWideCols * elem;
    const StateCodecShape shape{3, kRows, kWideCols, wideState + 1, wideState + 4, format};
    verifyUnalignedCopyCase(backend, shape, 0, 0, 32, fmt + " state_copy 37x128x3L asymmetric: ");
    verifyUnalignedCopyCase(backend, shape, 0, 0, 0, fmt + " state_copy 37x128x3L asymmetric exact: ");
  }
  std::cout << fmt << " state_copy unaligned matrix (" << (copyCases.size() + 1)
            << " cases x exact+guarded) matches reference\n";
}

void run(const std::string &metallib) {
  MetalBackend backend(metallib);
  for (GdnStateFormat format : {GdnStateFormat::Float32, GdnStateFormat::BFloat16}) {
    bufferExtents(backend, format);
    oddLayerStride(backend, format);
    for (const splash::ops::GdnShape &gdn : splash::test::familyGdnShapes()) {
      const uint32_t rows = gdn.valueHeads * gdn.headDimension;
      runCase(backend, rows, 1, format, 0);
      runCase(backend, rows, 3, format, 16384);
    }
    // Rows whose threads leave a threadgroup of 256 mostly idle: 24 threads
    // in one, and 296 over two.
    runCase(backend, 3, 3, format, 4096);
    runCase(backend, 37, 3, format, 4096);
    nonFiniteBlocks(backend, format, false);
    nonFiniteBlocks(backend, format, true);
  }
  std::cout << "state_codec_metal_test passed\n";
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: state_codec_metal_test <metallib>\n";
      return 2;
    }
    try {
      run(argv[1]);
    } catch (const std::exception &error) {
      std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
      return 1;
    }
  }
  return 0;
}

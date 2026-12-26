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

// Each buffer at the extent the codec reaches and one element short: the
// last layer's values and its codes and scales.
void bufferExtents(MetalBackend &backend, GdnStateFormat format) {
  StateCodecShape shape{2, 256, 128, 0, 0, format};
  shape.stateLayerBytes = shape.stateBytes() + 4096;
  shape.codesLayerBytes = shape.codesBytes() + 4096;
  const uint64_t stateExtent = shape.stateLayerBytes + shape.stateBytes();
  const uint64_t codesExtent = shape.codesLayerBytes + shape.codesBytes();
  const MetalBuffer state = splash::test::sharedBuffer(backend, stateExtent);
  const MetalBuffer codes = splash::test::sharedBuffer(backend, codesExtent);
  const uint64_t element = splash::ops::elementBytes(format);
  splash::test::requireExtent(backend, state, stateExtent, element, "state codec state",
                              [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                StateCodec::addQuantize(graph, buffer, codes, shape);
                              });
  splash::test::requireExtent(backend, codes, codesExtent, 2, "state codec codes",
                              [&](CommandGraph &graph, const MetalBuffer &buffer) {
                                StateCodec::addDequantize(graph, buffer, state, shape);
                              });
}

// Shapes whose layer strides are unaligned (2-byte, 4-byte, and 1-byte):
// exercises scalar and byte-wise fallbacks across quantize, dequantize, scale
// reads/writes, zero/non-finite blocks, inter-layer padding sentinels, and
// state_copy without misaligned vector accesses.
void oddLayerStride(MetalBackend &backend, GdnStateFormat format) {
  const uint64_t element = splash::ops::elementBytes(format);
  constexpr uint32_t kCols = 96; // three 32-element blocks per layer (finite, all-zero, non-finite)
  for (const auto [stateStride, codesStride] :
       std::initializer_list<std::pair<uint64_t, uint64_t>>{{384, 106}, {388, 107}, {385, 107}}) {
    const std::string label = std::string(splash::ops::formatName(format)) + " strides (" +
                              std::to_string(stateStride) + ", " + std::to_string(codesStride) + "): ";
    const StateCodecShape shape{2, 1, kCols, stateStride, codesStride, format};
    require(shape.valid(), label + "shape invalid");
    std::vector<float> values = stateValues(shape, 77 + stateStride + codesStride);
    // Both aligned layer 0 and unaligned layer 1 exercise finite (block 0),
    // all-zero (block 1), and non-finite NaN/Inf (block 2).
    for (uint32_t layer = 0; layer < 2; ++layer) {
      for (uint32_t i = 32; i < 64; ++i) values[layer * kCols + i] = 0.0F;
      values[layer * kCols + 67] = std::numeric_limits<float>::quiet_NaN();
      values[layer * kCols + 82] = std::numeric_limits<float>::infinity();
    }
    if (format == GdnStateFormat::BFloat16)
      for (float &value : values)
        if (std::isfinite(value)) value = codecWiden(codecBf16(value));
    MetalBuffer state = splash::test::sharedBuffer(backend, 2 * shape.stateLayerBytes);
    MetalBuffer codes = splash::test::sharedBuffer(backend, 2 * shape.codesLayerBytes);
    MetalBuffer decoded = splash::test::sharedBuffer(backend, 2 * shape.stateLayerBytes);
    std::memset(codes.contents(), 0x5A, codes.sizeBytes());
    std::memset(decoded.contents(), 0x5A, decoded.sizeBytes());
    for (uint32_t layer = 0; layer < 2; ++layer)
      for (uint32_t i = 0; i < kCols; ++i) {
        std::byte *at = data<std::byte>(state) + layer * shape.stateLayerBytes + i * element;
        const float value = values[layer * kCols + i];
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
    submit(backend, graph);
    for (uint32_t layer = 0; layer < 2; ++layer) {
      const auto *layerCodes = data<uint8_t>(codes) + layer * shape.codesLayerBytes;
      const std::vector<uint8_t> reference =
          splash::test::stateCodesReference(values.data() + layer * kCols, 1, kCols);
      require(std::memcmp(layerCodes, reference.data(), reference.size()) == 0,
              label + "codes/scales mismatch on layer " + std::to_string(layer));
      for (uint64_t pad = shape.codesBytes(); pad < shape.codesLayerBytes; ++pad)
        require(layerCodes[pad] == 0x5A, label + "codes padding corrupted on layer " + std::to_string(layer));
      const std::byte *layerDecoded = data<std::byte>(decoded) + layer * shape.stateLayerBytes;
      for (uint64_t pad = shape.stateBytes(); pad < shape.stateLayerBytes; ++pad)
        require(std::to_integer<uint8_t>(layerDecoded[pad]) == 0x5A,
                label + "decoded padding corrupted on layer " + std::to_string(layer));
      for (uint32_t block = 0; block < 3; ++block) {
        uint16_t scale = 0;
        std::memcpy(&scale, layerCodes + kCols + block * 2, 2);
        const float widenedScale = codecWiden(scale);
        for (uint32_t j = 0; j < 32; ++j) {
          const uint32_t i = block * 32 + j;
          const float exact = static_cast<float>(static_cast<int8_t>(layerCodes[i])) * widenedScale;
          if (format == GdnStateFormat::Float32) {
            float got = 0.0F;
            std::memcpy(&got, layerDecoded + i * 4, 4);
            require(std::isnan(exact) ? std::isnan(got) : (got == exact), label + "decoded f32 mismatch");
          } else {
            uint16_t got = 0;
            std::memcpy(&got, layerDecoded + i * 2, 2);
            require(std::isnan(exact) ? std::isnan(codecWiden(got)) : (got == codecBf16(exact)),
                    label + "decoded bf16 mismatch");
          }
        }
      }
    }
    std::cout << label << "unaligned fallback matches reference\n";
  }
  for (const uint64_t copyStride : {uint64_t{388}, uint64_t{385}}) {
    const std::string label =
        std::string(splash::ops::formatName(format)) + " state_copy stride=" + std::to_string(copyStride) + ": ";
    const StateCodecShape shape{2, 1, kCols, copyStride, copyStride, format};
    require(shape.valid(), label + "shape invalid");
    MetalBuffer from = splash::test::sharedBuffer(backend, 2 * copyStride);
    MetalBuffer to = splash::test::sharedBuffer(backend, 2 * copyStride);
    std::memset(from.contents(), 0x33, from.sizeBytes());
    std::memset(to.contents(), 0xA5, to.sizeBytes());
    for (uint32_t layer = 0; layer < 2; ++layer)
      for (uint64_t i = 0; i < shape.stateBytes(); ++i)
        data<uint8_t>(from)[layer * copyStride + i] = static_cast<uint8_t>(layer * 97 + i * 13 + 7);
    CommandGraph graph;
    StateCodec::addCopy(graph, from, to, shape);
    submit(backend, graph);
    for (uint32_t layer = 0; layer < 2; ++layer) {
      require(std::memcmp(data<uint8_t>(from) + layer * copyStride, data<uint8_t>(to) + layer * copyStride,
                          shape.stateBytes()) == 0,
              label + "copied bytes mismatch on layer " + std::to_string(layer));
      for (uint64_t pad = shape.stateBytes(); pad < copyStride; ++pad)
        require(data<uint8_t>(to)[layer * copyStride + pad] == 0xA5,
                label + "state_copy padding corrupted on layer " + std::to_string(layer));
    }
    std::cout << label << "matches reference\n";
  }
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

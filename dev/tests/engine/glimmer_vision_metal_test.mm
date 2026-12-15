// Muse Glimmer's vision tower (ops::GlimmerVision of kMuseGlimmerVisionLayout)
// against an fp32 CPU reference of mlx-vlm's muse_glimmer vision path
// (dev/tools/glimmer_vision_reference.py, which is checked against mlx-vlm
// itself), on random weights of a four-block tower: three window blocks and
// a full one. The reference works in raster order and finds each patch's
// window by its grid coordinates, independently of the kernels' window-major
// order. A 34x36 grid has four windows (32x32, 32x4, 2x32 and 2x4) and a
// position resample past the table's edge; a 4x6 grid one partial window;
// both go through the same scratch arena, twice each, bit for bit. Then the
// buffers the encoder checks, each refused one element short.
//
//   glimmer-vision METALLIB

#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/GlimmerVision.h"
#include "model/MuseGlimmer.hpp"
#include "ops/GlimmerVision.hpp"
#include "ops/Vision.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace splash;
using ops::ImageGrid;
using ops::DenseWeights;
using ops::VisionLayout;
using ops::LayerNormWeights;
using ops::VisionWeights;
using test::bf16ToFloat;
using test::floatToBf16;
using test::require;

constexpr uint32_t kDepth = 4;
constexpr uint64_t kBf16Bytes = 2;
constexpr float kEpsilon = 1e-5F;

// A tensor's bf16 values, which the GPU reads, and their fp32 widening,
// which the reference reads.
struct Tensor {
  std::vector<uint16_t> bits;
  std::vector<float> values;
  metal::MetalBuffer buffer;
};

class Random {
public:
  Tensor tensor(metal::MetalBackend &backend, uint64_t count, float mean, float spread) {
    std::normal_distribution<float> value(mean, spread);
    Tensor result;
    result.bits.resize(count);
    result.values.resize(count);
    for (uint64_t i = 0; i < count; ++i) {
      result.bits[i] = spread == 0 && mean == 0 ? 0 : floatToBf16(value(engine_));
      result.values[i] = bf16ToFloat(result.bits[i]);
    }
    result.buffer = test::sharedBuffer(backend, count * kBf16Bytes);
    std::memcpy(result.buffer.contents(), result.bits.data(), count * kBf16Bytes);
    return result;
  }
  std::vector<uint8_t> pixels(uint64_t count) {
    std::uniform_int_distribution<int> value(0, 255);
    std::vector<uint8_t> result(count);
    for (uint8_t &pixel : result) pixel = static_cast<uint8_t>(value(engine_));
    return result;
  }

private:
  std::mt19937 engine_{20261117};
};

struct HostNorm {
  Tensor weight, bias;
};
struct HostBlock {
  HostNorm norm1, norm2;
  Tensor qkv, qkvBias, proj, projBias, fc1, fc1Bias, fc2, fc2Bias;
};
struct HostTower {
  VisionLayout layout;
  Tensor patch, zeroHidden, positions, adapterUp, adapterDown, projection, zeroAdapter, zeroOutput;
  HostNorm pre, post;
  std::vector<HostBlock> blocks;
  VisionWeights gpu;
};

HostTower makeTower(metal::MetalBackend &backend, Random &random) {
  HostTower tower;
  VisionLayout &l = tower.layout;
  l = ops::visionLayout(ops::VisionTower::MuseGlimmer, model::MuseGlimmerLayout{}.hiddenSize);
  l.depth = kDepth;
  const uint64_t hidden = l.hiddenSize, adapter = l.projectorHiddenSize;
  const auto norm = [&] {
    return HostNorm{random.tensor(backend, hidden, 1.0F, 0.1F), random.tensor(backend, hidden, 0.0F, 0.05F)};
  };
  const auto matrix = [&](uint64_t rows, uint64_t columns) {
    return random.tensor(backend, rows * columns, 0.0F, 1.0F / std::sqrt(float(columns)));
  };
  // The patch embedding's padding columns are zero, as preparation writes
  // them.
  tower.patch = matrix(hidden, l.paddedPatchDimension);
  for (uint64_t row = 0; row < hidden; ++row)
    for (uint64_t column = l.patchDimension; column < l.paddedPatchDimension; ++column) {
      tower.patch.bits[row * l.paddedPatchDimension + column] = 0;
      tower.patch.values[row * l.paddedPatchDimension + column] = 0;
    }
  std::memcpy(tower.patch.buffer.contents(), tower.patch.bits.data(), tower.patch.bits.size() * kBf16Bytes);
  tower.zeroHidden = random.tensor(backend, hidden, 0, 0);
  tower.positions = random.tensor(backend, uint64_t{l.positionGridSide} * l.positionGridSide * hidden, 0, 1.0F);
  tower.pre = norm();
  for (uint32_t b = 0; b < kDepth; ++b) {
    HostBlock block{norm(),
                    norm(),
                    matrix(3 * hidden, hidden),
                    random.tensor(backend, 3 * hidden, 0, 0.05F),
                    matrix(hidden, hidden),
                    random.tensor(backend, hidden, 0, 0.05F),
                    matrix(l.intermediateSize, hidden),
                    random.tensor(backend, l.intermediateSize, 0, 0.05F),
                    matrix(hidden, l.intermediateSize),
                    random.tensor(backend, hidden, 0, 0.05F)};
    tower.blocks.push_back(std::move(block));
  }
  tower.post = norm();
  tower.adapterUp = matrix(adapter, l.mergedHiddenSize);
  tower.adapterDown = matrix(adapter, adapter);
  tower.projection = matrix(l.outputHiddenSize, adapter);
  tower.zeroAdapter = random.tensor(backend, adapter, 0, 0);
  tower.zeroOutput = random.tensor(backend, l.outputHiddenSize, 0, 0);

  VisionWeights &w = tower.gpu;
  w.layout = l;
  w.patchEmbedding = {tower.patch.buffer, tower.zeroHidden.buffer};
  w.positionTable = tower.positions.buffer;
  w.inputNorm = {tower.pre.weight.buffer, tower.pre.bias.buffer};
  for (const HostBlock &block : tower.blocks)
    w.blocks.push_back({{block.norm1.weight.buffer, block.norm1.bias.buffer},
                        {block.qkv.buffer, block.qkvBias.buffer},
                        {block.proj.buffer, block.projBias.buffer},
                        {block.norm2.weight.buffer, block.norm2.bias.buffer},
                        {block.fc1.buffer, block.fc1Bias.buffer},
                        {block.fc2.buffer, block.fc2Bias.buffer}});
  w.mergerNorm = {tower.post.weight.buffer, tower.post.bias.buffer};
  w.mergerUpProjection = {tower.adapterUp.buffer, tower.zeroAdapter.buffer};
  w.mergerDownProjection = {tower.adapterDown.buffer, tower.zeroAdapter.buffer};
  w.outputProjection = {tower.projection.buffer, tower.zeroOutput.buffer};
  return tower;
}

// output[M, N] = input[M, K] weight[N, K]^T (+ bias[N]); `stride` is the
// weight's row length when it holds more columns than K reads.
std::vector<float> linear(const std::vector<float> &input, uint32_t rows, const std::vector<float> &weight,
                          uint32_t outputs, uint32_t inputs, const std::vector<float> *bias = nullptr,
                          uint32_t stride = 0) {
  std::vector<float> output(uint64_t{rows} * outputs);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, int(rows), int(outputs), int(inputs), 1.0F, input.data(),
              int(inputs), weight.data(), int(stride ? stride : inputs), 0.0F, output.data(), int(outputs));
  if (bias)
    for (uint64_t r = 0; r < rows; ++r)
      for (uint32_t c = 0; c < outputs; ++c) output[r * outputs + c] += (*bias)[c];
  return output;
}

void layerNorm(std::vector<float> &x, uint32_t width, const HostNorm &norm) {
  for (uint64_t row = 0; row < x.size() / width; ++row) {
    float *values = x.data() + row * width;
    double mean = 0, variance = 0;
    for (uint32_t c = 0; c < width; ++c) mean += values[c];
    mean /= width;
    for (uint32_t c = 0; c < width; ++c) variance += (values[c] - mean) * (values[c] - mean);
    const double inverse = 1.0 / std::sqrt(variance / width + kEpsilon);
    for (uint32_t c = 0; c < width; ++c)
      values[c] = float((values[c] - mean) * inverse) * norm.weight.values[c] + norm.bias.values[c];
  }
}

float gelu(float x) { return 0.5F * x * (1.0F + std::erf(x * 0.70710678F)); }

// The fp32 language rows of an image, raster order of the merged grid.
std::vector<float> reference(const HostTower &tower, ImageGrid grid, const std::vector<uint8_t> &pixels) {
  const VisionLayout &l = tower.layout;
  const uint32_t H = grid.height, W = grid.width, tokens = H * W, hidden = l.hiddenSize, p = l.patchSize;
  const uint32_t head = l.headDimension, side = l.positionGridSide, window = SPLASH_GLIMMER_VISION_WINDOW;
  // Patch rows [frame, channel, row, col], each frame the image.
  std::vector<float> patches(uint64_t{tokens} * l.patchDimension);
  for (uint32_t t = 0; t < tokens; ++t)
    for (uint32_t f = 0; f < l.patchDimension; ++f) {
      const uint32_t within = f % (3 * p * p), channel = within / (p * p), r = within / p % p, c = within % p;
      const uint8_t pixel = pixels[((uint64_t(t / W) * p + r) * W * p + uint64_t(t % W) * p + c) * 3 + channel];
      patches[uint64_t(t) * l.patchDimension + f] = (float(pixel) / 255.0F - 0.5F) / 0.5F;
    }
  std::vector<float> x =
      linear(patches, tokens, tower.patch.values, hidden, l.patchDimension, nullptr, l.paddedPatchDimension);
  // The position table at half-pixel centers, taps outside weighing nothing.
  const auto taps = [&](uint32_t index, uint32_t size, int *tap, float *weight) {
    const float source = (float(index) + 0.5F) * (float(side) / float(size)) - 0.5F;
    const float lower = std::floor(source), fraction = source - lower;
    for (int o = 0; o < 2; ++o) {
      tap[o] = int(lower) + o;
      weight[o] = tap[o] < 0 || tap[o] >= int(side) ? 0.0F : (o ? fraction : 1.0F - fraction);
    }
  };
  for (uint32_t t = 0; t < tokens; ++t) {
    int rt[2], ct[2];
    float rw[2], cw[2];
    taps(t / W, H, rt, rw);
    taps(t % W, W, ct, cw);
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) {
        if (rw[a] * cw[b] == 0) continue;
        const float *row = tower.positions.values.data() + (uint64_t(rt[a]) * side + ct[b]) * hidden;
        for (uint32_t d = 0; d < hidden; ++d) x[uint64_t(t) * hidden + d] += rw[a] * cw[b] * row[d];
      }
  }
  layerNorm(x, hidden, tower.pre);
  // RoPE of the 1-indexed (col, row), angles [col, row, col, row].
  std::vector<float> cosines(uint64_t{tokens} * head), sines(uint64_t{tokens} * head);
  for (uint32_t t = 0; t < tokens; ++t)
    for (uint32_t d = 0; d < head; ++d) {
      const uint32_t frequency = d % (head / 4);
      const float inverse = 1.0F / std::pow(10000.0F, float(2 * frequency) / float(head / 2));
      const float angle = float(((d / (head / 4)) & 1 ? t / W : t % W) + 1) * inverse;
      cosines[uint64_t(t) * head + d] = std::cos(angle);
      sines[uint64_t(t) * head + d] = std::sin(angle);
    }
  const uint32_t across = (W + window - 1) / window;
  for (uint32_t b = 0; b < l.depth; ++b) {
    const HostBlock &block = tower.blocks[b];
    std::vector<float> n = x;
    layerNorm(n, hidden, block.norm1);
    std::vector<float> qkv = linear(n, tokens, block.qkv.values, 3 * hidden, hidden, &block.qkvBias.values);
    for (uint32_t t = 0; t < tokens; ++t)
      for (uint32_t part = 0; part < 2; ++part)
        for (uint32_t h = 0; h < l.heads; ++h) {
          float *v = qkv.data() + uint64_t(t) * 3 * hidden + part * hidden + h * head;
          std::vector<float> rotated(head);
          for (uint32_t d = 0; d < head; ++d) {
            const float other = d < head / 2 ? -v[d + head / 2] : v[d - head / 2];
            rotated[d] = v[d] * cosines[uint64_t(t) * head + d] + other * sines[uint64_t(t) * head + d];
          }
          std::copy(rotated.begin(), rotated.end(), v);
        }
    // The tokens of each attention group: the window of a window block.
    std::vector<std::vector<uint32_t>> groups;
    if (ops::GlimmerVision::fullAttention(b, l.depth)) {
      groups.emplace_back(tokens);
      for (uint32_t t = 0; t < tokens; ++t) groups[0][t] = t;
    } else {
      groups.resize(across * ((H + window - 1) / window));
      for (uint32_t t = 0; t < tokens; ++t) groups[(t / W / window) * across + t % W / window].push_back(t);
    }
    std::vector<float> context(uint64_t{tokens} * hidden);
    for (const auto &members : groups) {
      const uint32_t n = uint32_t(members.size());
      for (uint32_t h = 0; h < l.heads; ++h) {
        std::vector<float> q(uint64_t{n} * head), k(q.size()), v(q.size()), scores(uint64_t{n} * n), out(q.size());
        for (uint32_t i = 0; i < n; ++i)
          for (uint32_t d = 0; d < head; ++d) {
            const uint64_t at = uint64_t(members[i]) * 3 * hidden + h * head + d;
            q[uint64_t(i) * head + d] = qkv[at];
            k[uint64_t(i) * head + d] = qkv[at + hidden];
            v[uint64_t(i) * head + d] = qkv[at + 2 * hidden];
          }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, int(n), int(n), int(head),
                    1.0F / std::sqrt(float(head)), q.data(), int(head), k.data(), int(head), 0.0F, scores.data(),
                    int(n));
        for (uint32_t i = 0; i < n; ++i) {
          float *row = scores.data() + uint64_t(i) * n;
          const float top = *std::max_element(row, row + n);
          double sum = 0;
          for (uint32_t j = 0; j < n; ++j) sum += (row[j] = std::exp(row[j] - top));
          for (uint32_t j = 0; j < n; ++j) row[j] = float(row[j] / sum);
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, int(n), int(head), int(n), 1.0F, scores.data(),
                    int(n), v.data(), int(head), 0.0F, out.data(), int(head));
        for (uint32_t i = 0; i < n; ++i)
          std::copy_n(out.data() + uint64_t(i) * head, head, context.data() + uint64_t(members[i]) * hidden + h * head);
      }
    }
    std::vector<float> projected = linear(context, tokens, block.proj.values, hidden, hidden, &block.projBias.values);
    for (uint64_t i = 0; i < x.size(); ++i) x[i] += projected[i];
    n = x;
    layerNorm(n, hidden, block.norm2);
    std::vector<float> up = linear(n, tokens, block.fc1.values, l.intermediateSize, hidden, &block.fc1Bias.values);
    for (float &value : up) value = gelu(value);
    std::vector<float> down =
        linear(up, tokens, block.fc2.values, hidden, l.intermediateSize, &block.fc2Bias.values);
    for (uint64_t i = 0; i < x.size(); ++i) x[i] += down[i];
  }
  layerNorm(x, hidden, tower.post);
  // mlx-vlm's pixel shuffle: feature d * 4 + s, s = 2 * row + col in the
  // block. The tower's adapter weight holds column s * hidden + d instead.
  const uint32_t merged = grid.mergedTokens(), mergedWidth = W / 2, wide = l.mergedHiddenSize;
  std::vector<float> shuffled(uint64_t{merged} * wide), up(uint64_t{l.projectorHiddenSize} * wide);
  for (uint32_t m = 0; m < merged; ++m)
    for (uint32_t s = 0; s < 4; ++s) {
      const uint32_t t = (m / mergedWidth * 2 + s / 2) * W + m % mergedWidth * 2 + s % 2;
      for (uint32_t d = 0; d < hidden; ++d) shuffled[uint64_t(m) * wide + d * 4 + s] = x[uint64_t(t) * hidden + d];
    }
  for (uint32_t o = 0; o < l.projectorHiddenSize; ++o)
    for (uint32_t s = 0; s < 4; ++s)
      for (uint32_t d = 0; d < hidden; ++d)
        up[uint64_t(o) * wide + d * 4 + s] = tower.adapterUp.values[uint64_t(o) * wide + s * hidden + d];
  std::vector<float> a = linear(shuffled, merged, up, l.projectorHiddenSize, wide);
  for (float &value : a) value = gelu(value);
  a = linear(a, merged, tower.adapterDown.values, l.projectorHiddenSize, l.projectorHiddenSize);
  for (float &value : a) value = gelu(value);
  std::vector<float> out = linear(a, merged, tower.projection.values, l.outputHiddenSize, l.projectorHiddenSize);
  for (uint32_t m = 0; m < merged; ++m) {
    float *row = out.data() + uint64_t(m) * l.outputHiddenSize;
    double squares = 0;
    for (uint32_t c = 0; c < l.outputHiddenSize; ++c) squares += double(row[c]) * row[c];
    const double inverse = 1.0 / std::sqrt(squares / l.outputHiddenSize + kEpsilon);
    for (uint32_t c = 0; c < l.outputHiddenSize; ++c) row[c] = float(row[c] * inverse);
  }
  return out;
}

std::vector<uint16_t> encode(metal::MetalBackend &backend, const ops::GlimmerVision &vision, const VisionLayout &layout,
                             ImageGrid grid, const std::vector<uint8_t> &pixels) {
  const metal::MetalBuffer image = test::sharedBuffer(backend, pixels.size());
  std::memcpy(image.contents(), pixels.data(), pixels.size());
  const uint64_t words = uint64_t{grid.mergedTokens()} * layout.outputHiddenSize;
  const metal::MetalBuffer embeddings = test::sharedBuffer(backend, words * kBf16Bytes);
  metal::CommandGraph graph;
  vision.encode(graph, grid, image, embeddings);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *bits = static_cast<const uint16_t *>(embeddings.contents());
  return {bits, bits + uint64_t{grid.mergedTokens()} * layout.outputHiddenSize};
}

void check(metal::MetalBackend &backend, const HostTower &tower, const ops::GlimmerVision &vision, ImageGrid grid,
           Random &random) {
  const VisionLayout &l = tower.layout;
  const std::vector<uint8_t> pixels = random.pixels(grid.pixelBytes(l.patchSize));
  const std::vector<uint16_t> first = encode(backend, vision, l, grid, pixels);
  require(encode(backend, vision, l, grid, pixels) == first, "a second encode differs");
  const std::vector<float> expected = reference(tower, grid, pixels);
  double error = 0, norm = 0, worstCosine = 1;
  for (uint32_t m = 0; m < grid.mergedTokens(); ++m) {
    double dot = 0, a = 0, b = 0;
    for (uint32_t c = 0; c < l.outputHiddenSize; ++c) {
      const double want = expected[uint64_t(m) * l.outputHiddenSize + c];
      const double got = bf16ToFloat(first[uint64_t(m) * l.outputHiddenSize + c]);
      require(std::isfinite(got), "a non-finite embedding");
      error += (got - want) * (got - want);
      norm += want * want;
      dot += got * want, a += got * got, b += want * want;
    }
    worstCosine = std::min(worstCosine, dot / std::sqrt(a * b));
  }
  const double relative = std::sqrt(error / norm);
  std::cout << "grid " << grid.height << "x" << grid.width << ": relative error " << relative
            << ", worst row cosine " << worstCosine << '\n';
  // bf16 activations between the fp32 residual's updates leave about 0.5%
  // and a worst row cosine above 0.99998; attending the whole image in the
  // window blocks leaves 12%, and reading the position table's edge for the
  // taps outside it a worst row cosine of 0.9997.
  require(relative < 0.01 && worstCosine > 0.9999, "the tower differs from the fp32 reference");
}

void checkBounds(metal::MetalBackend &backend, const HostTower &tower, const ops::GlimmerVision &vision) {
  const VisionLayout &l = tower.layout;
  constexpr ImageGrid grid{4, 6};
  const metal::MetalBuffer pixels = test::sharedBuffer(backend, grid.pixelBytes(l.patchSize));
  const uint64_t embeddingBytes = uint64_t{grid.mergedTokens()} * l.outputHiddenSize * kBf16Bytes;
  const metal::MetalBuffer embeddings = test::sharedBuffer(backend, embeddingBytes);
  test::requireExtent(backend, pixels, grid.pixelBytes(l.patchSize), 1, "image pixel",
                      [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                        vision.encode(graph, grid, view, embeddings);
                      });
  test::requireExtent(backend, embeddings, embeddingBytes, kBf16Bytes, "image embedding",
                      [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                        vision.encode(graph, grid, pixels, view);
                      });
  // A weight of the wrong extent is refused when the encoder is built.
  VisionWeights shortened = tower.gpu;
  shortened.outputProjection.weight =
      backend.view(tower.projection.buffer, 0, tower.projection.buffer.sizeBytes() - kBf16Bytes);
  test::rejects([&] { ops::GlimmerVision(backend, shortened, 64); }, "vision output projection weight buffer holds",
                "a short projection was accepted");
  shortened = tower.gpu;
  shortened.blocks.pop_back();
  test::rejects([&] { ops::GlimmerVision(backend, shortened, 64); }, "vision tower holds", "a missing block was accepted");
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: glimmer-vision METALLIB");
    metal::MetalBackend backend(argv[1]);
    Random random;
    const HostTower tower = makeTower(backend, random);
    const ops::GlimmerVision vision(backend, tower.gpu, 34 * 36);
    check(backend, tower, vision, {34, 36}, random);
    check(backend, tower, vision, {4, 6}, random);
    check(backend, tower, vision, {34, 36}, random);
    checkBounds(backend, tower, vision);
    std::cout << "Muse Glimmer vision tower: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "glimmer-vision: " << error.what() << '\n';
    return 1;
  }
}

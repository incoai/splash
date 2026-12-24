#include "metal/MetalBackend.hpp"
#include "ops/Hy4Forward.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/LatentAttention.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace splash;
using metal::MetalBuffer;

namespace {

uint16_t bf16(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
float expand(uint16_t bits) { return std::bit_cast<float>(uint32_t{bits} << 16); }
float value(size_t i) { return std::sin(double(i + 1) * 17.3) * 0.31; }
float sigmoid(float x) { return 1 / (1 + std::exp(-x)); }
// Whether a step's latent attention on the device of `calibration` takes the
// matmul units' passes: their matrix passes.
bool mppPasses(uint32_t rows, uint32_t stride, const ops::KernelCalibration &calibration) {
  return ops::LatentAttention::matmulUnits(stride, calibration) &&
         ops::LatentAttention::matrixValues(rows, stride, calibration);
}
// A latent attention weight as the passes use it: the matrix passes of a step
// on the matmul units multiply fp16 weights, scaled; the simdgroup passes fp32.
double attentionWeight(double weight, uint32_t rows, uint32_t stride, const ops::KernelCalibration &calibration) {
  constexpr double scale = LATENT_ATTENTION_MPP_WEIGHT_SCALE;
  return mppPasses(rows, stride, calibration) ? double(static_cast<_Float16>(weight * scale)) / scale : weight;
}

void close(float actual, float expected, float tolerance = 3e-5f) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
    std::fprintf(stderr, "actual %.8g, expected %.8g, tolerance %.8g\n", actual, expected, tolerance);
    throw std::runtime_error("GPU result differs from the CPU reference");
  }
}

class Buffers {
public:
  explicit Buffers(metal::MetalBackend &backend) : backend_(backend) {}
  template <class T> MetalBuffer make(size_t n) {
    return backend_.allocateBuffer(n * sizeof(T), metal::BufferStorage::Shared, "hy4-correctness");
  }
  template <class T> MetalBuffer upload(const std::vector<T> &data) {
    auto buffer = make<T>(data.size());
    std::memcpy(buffer.contents(), data.data(), buffer.sizeBytes());
    return buffer;
  }
  void run(metal::CommandGraph &graph) { static_cast<void>(backend_.submitCommandAsync(graph.command()).wait()); }
  // The latent attention's unit modes a test runs: the simdgroup passes every
  // Mac takes without neural accelerators, and, on a Mac with them, the
  // matmul units' passes too (ops::LatentAttention::matmulUnits), each
  // against the CPU.
  [[nodiscard]] std::vector<bool> unitModes() const {
    if (device().matmulLanes != ops::MatmulLanes::Quads) return {false};
    return {false, true};
  }
  // The device's calibration, and that calibration in one of those modes.
  [[nodiscard]] ops::KernelCalibration device() const { return ops::KernelCalibration::of(backend_.capabilities()); }
  [[nodiscard]] ops::KernelCalibration calibration(bool units) const {
    ops::KernelCalibration result = device();
    result.matmulLanes = units ? ops::MatmulLanes::Quads : ops::MatmulLanes::Pairs;
    return result;
  }
private:
  metal::MetalBackend &backend_;
};

std::vector<float> data(size_t size, size_t first = 0) {
  std::vector<float> out(size);
  for (size_t i = 0; i < size; ++i) out[i] = value(first + i);
  return out;
}

[[maybe_unused]] void checkHyper(Buffers &buffers) {
  constexpr uint32_t rows = 3, hidden = 137, width = 4 * hidden;
  const ops::HyperMixShape shape{hidden, 0.003f, 0.0003f, 2.0f};
  const auto streams = data(rows * width), branch = data(rows * hidden, 98), scales = data(2, 32);
  const auto gpuStreams = buffers.upload(streams), gpuBranch = buffers.upload(branch);
  for (const bool head : {false, true}) {
    const uint32_t mixes = head ? 4 : 8;
    const auto matrix = data(mixes * width, 103), bias = data(mixes, 925);
    const auto coeff = buffers.make<float>(rows * mixes), read = buffers.make<float>(rows * hidden);
    const auto out = buffers.make<float>(streams.size());
    metal::CommandGraph graph;
    ops::Hy4HyperConnection::addRead(graph, gpuStreams, buffers.upload(matrix), buffers.upload(scales),
                                     buffers.upload(bias), coeff, read, shape, rows, head);
    if (!head) ops::Hy4HyperConnection::addWrite(graph, gpuStreams, gpuBranch, coeff, out, hidden, rows);
    buffers.run(graph);
    for (uint32_t r = 0; r < rows; ++r) {
      const float *x = streams.data() + r * width;
      const float rms = std::sqrt(std::inner_product(x, x + width, x, 0.0) / width + shape.normEpsilon);
      float mix[8];
      for (uint32_t m = 0; m < mixes; ++m) {
        const float sum = std::inner_product(x, x + width, matrix.data() + m * width, 0.0);
        const bool post = m >= 4;
        mix[m] = (post ? shape.postMagnitude : 1) * sigmoid(sum / rms * scales[post] + bias[m]) + shape.mixEpsilon;
        close(static_cast<const float *>(coeff.contents())[r * mixes + m], mix[m]);
      }
      for (uint32_t d = 0; d < hidden; ++d) {
        float combined = 0;
        for (uint32_t s = 0; s < 4; ++s) {
          combined += mix[s] * x[s * hidden + d];
          if (!head)
            close(static_cast<const float *>(out.contents())[(r * 4 + s) * hidden + d],
                  x[s * hidden + d] + mix[4 + s] * branch[r * hidden + d]);
        }
        close(static_cast<const float *>(read.contents())[r * hidden + d], combined);
      }
    }
  }
}

// A prompt chunk's mixes (hy4_hc_mix_rows, a threadgroup a row, past a decode
// step's rows) against the same rows in steps of a decode step's rows
// (hy4_hc_mix, a threadgroup a row and mix), bit for bit, at a ragged width
// and Hy4's, both mix counts.
[[maybe_unused]] void checkChunkMixes(Buffers &buffers) {
  constexpr uint32_t kStep = SPLASH_MAXIMUM_BATCH_WIDTH * SPLASH_TARGET_VERIFY_ROWS;
  for (const uint32_t hidden : {137u, 3072u}) {
    for (const uint32_t rows : {kStep + 1, 2 * kStep + 9}) {
      const uint32_t width = 4 * hidden;
      const ops::HyperMixShape shape{hidden, 1e-5f, 1e-6f, 2.0f};
      const auto streams = data(rows * width);
      const auto scales = buffers.upload(data(2, 32));
      for (const bool head : {false, true}) {
        const uint32_t mixes = head ? 4 : 8;
        const auto matrix = buffers.upload(data(mixes * width, 103)), bias = buffers.upload(data(mixes, 925));
        const auto run = [&](uint32_t first, uint32_t count) {
          const auto x = buffers.upload(std::vector<float>(streams.begin() + first * width,
                                                           streams.begin() + (first + count) * width));
          const auto coeff = buffers.make<float>(count * mixes), read = buffers.make<float>(count * hidden);
          metal::CommandGraph graph;
          ops::Hy4HyperConnection::addRead(graph, x, matrix, scales, bias, coeff, read, shape, count, head);
          const bool chunk = std::any_of(graph.dispatches().begin(), graph.dispatches().end(), [](const auto &d) {
            return d.pipelineName == "hy4_hc_mix_rows";
          });
          if (chunk != (count > kStep)) throw std::runtime_error("hyper mix ran the other kernel");
          buffers.run(graph);
          const auto *values = static_cast<const float *>(coeff.contents());
          return std::vector<float>(values, values + count * mixes);
        };
        const std::vector<float> chunk = run(0, rows);
        for (uint32_t first = 0; first < rows; first += kStep) {
          const uint32_t count = std::min(kStep, rows - first);
          const std::vector<float> step = run(first, count);
          if (std::memcmp(step.data(), chunk.data() + first * mixes, step.size() * sizeof(float)))
            throw std::runtime_error("a chunk's hyper mixes differ from its rows' in decode steps");
        }
      }
    }
  }
}

// The fused HC read + RMS and RMS + HC write passes against the separate
// kernels they replace, bit for bit, at a ragged width and Hy4's.
[[maybe_unused]] void checkFusedHyper(Buffers &buffers) {
  for (const uint32_t hidden : {137u, 3072u}) {
    for (const uint32_t rows : {1u, 3u, 9u}) {
      const uint32_t width = 4 * hidden;
      const ops::HyperMixShape shape{hidden, 1e-5f, 1e-6f, 2.0f};
      const auto streams = buffers.upload(data(rows * width));
      const auto scales = buffers.upload(data(2, 32)), norm = buffers.upload(data(hidden, 67));
      std::vector<uint16_t> branchBits(rows * hidden);
      const auto branchValues = data(rows * hidden, 98);
      std::transform(branchValues.begin(), branchValues.end(), branchBits.begin(), bf16);
      const auto branch = buffers.upload(branchBits);
      for (const bool head : {false, true}) {
        const uint32_t mixes = head ? 4 : 8;
        const auto matrix = buffers.upload(data(mixes * width, 103)), bias = buffers.upload(data(mixes, 925));
        const ops::NormWeights weights{norm, true};
        std::vector<MetalBuffer> normalized, written, coefficients;
        for (const bool fused : {false, true}) {
          const auto coeff = buffers.make<float>(rows * mixes), read = buffers.make<float>(rows * hidden);
          const auto out = buffers.make<uint16_t>(rows * hidden), wide = buffers.make<float>(rows * hidden);
          const auto next = buffers.make<float>(rows * width);
          metal::CommandGraph graph;
          if (fused) {
            ops::Hy4HyperConnection::addReadNorm(graph, streams, matrix, scales, bias, coeff, weights, out, shape,
                                                 rows, head);
            if (!head)
              ops::Hy4HyperConnection::addNormWrite(graph, streams, branch, weights, shape.normEpsilon, coeff, next,
                                                    hidden, rows);
          } else {
            ops::Hy4HyperConnection::addRead(graph, streams, matrix, scales, bias, coeff, read, shape, rows, head);
            ops::Normalization::addRmsWithEpsilon(graph, read, weights, out, hidden, rows, shape.normEpsilon,
                                                  ops::FloatOutput::BFloat16);
            if (!head) {
              ops::Normalization::addRmsWithEpsilon(graph, branch, weights, wide, hidden, rows, shape.normEpsilon,
                                                    ops::FloatOutput::Float32, true);
              ops::Hy4HyperConnection::addWrite(graph, streams, wide, coeff, next, hidden, rows);
            }
          }
          buffers.run(graph);
          normalized.push_back(out);
          written.push_back(next);
          coefficients.push_back(coeff);
        }
        if (std::memcmp(coefficients[0].contents(), coefficients[1].contents(), coefficients[0].sizeBytes()) ||
            std::memcmp(normalized[0].contents(), normalized[1].contents(), normalized[0].sizeBytes()) ||
            (!head && std::memcmp(written[0].contents(), written[1].contents(), written[0].sizeBytes())))
          throw std::runtime_error("fused hyper-connection passes differ from the separate kernels");
        // And the normalized read against the CPU.
        const auto x = data(rows * width), m = data(mixes * width, 103), b = data(mixes, 925), w = data(hidden, 67);
        const auto sc = data(2, 32);
        for (uint32_t r = 0; r < rows; ++r) {
          const float *xr = x.data() + r * width;
          const double rms = std::sqrt(std::inner_product(xr, xr + width, xr, 0.0) / width + shape.normEpsilon);
          float mix[4];
          for (uint32_t k = 0; k < 4; ++k)
            mix[k] = sigmoid(std::inner_product(xr, xr + width, m.data() + k * width, 0.0) / rms * sc[0] + b[k]) +
                     shape.mixEpsilon;
          std::vector<double> read(hidden);
          double squares = 0;
          for (uint32_t d = 0; d < hidden; ++d) {
            for (uint32_t k = 0; k < 4; ++k) read[d] += mix[k] * xr[k * hidden + d];
            squares += read[d] * read[d];
          }
          const double inverse = 1 / std::sqrt(squares / hidden + shape.normEpsilon);
          for (uint32_t d = 0; d < hidden; ++d)
            close(expand(static_cast<const uint16_t *>(normalized[1].contents())[r * hidden + d]),
                  read[d] * inverse * w[d], std::max(2e-3, std::abs(read[d] * inverse * w[d]) * 0.01));
        }
      }
    }
  }
}

[[maybe_unused]] void checkNorm(Buffers &buffers) {
  constexpr uint32_t rows = 3, width = 559;
  const auto input = data(rows * width), weights = data(width, 67);
  for (float epsilon : {1e-5f, 0.17f}) {
    metal::CommandGraph graph;
    const auto source = buffers.upload(input), weight = buffers.upload(weights);
    const auto out = buffers.make<float>(input.size()), shortOut = buffers.make<uint16_t>(input.size());
    ops::Normalization::addRmsWithEpsilon(graph, source, {weight, true}, out, width, rows, epsilon,
                                          ops::FloatOutput::Float32);
    ops::Normalization::addRmsWithEpsilon(graph, source, {weight, true}, shortOut, width, rows, epsilon,
                                          ops::FloatOutput::BFloat16);
    buffers.run(graph);
    for (uint32_t r = 0; r < rows; ++r) {
      const float *x = input.data() + r * width;
      const float rms = std::sqrt(std::inner_product(x, x + width, x, 0.0) / width + epsilon);
      for (uint32_t j = 0; j < width; ++j) {
        const float expected = x[j] * weights[j] / rms;
        close(static_cast<const float *>(out.contents())[r * width + j], expected);
        close(expand(static_cast<const uint16_t *>(shortOut.contents())[r * width + j]), expected, 0.001f);
      }
    }
  }
}

[[maybe_unused]] void checkMtp(Buffers &buffers) {
  constexpr uint32_t rows = 3, width = 559, elements = rows * width;
  constexpr float epsilon = 1e-5f;
  const auto en = data(width, 7), hn = data(width, 92);
  const auto e = data(elements, 29), h = data(elements, 84);
  std::vector<uint16_t> eb(elements), hb(elements);
  std::transform(e.begin(), e.end(), eb.begin(), bf16);
  std::transform(h.begin(), h.end(), hb.begin(), bf16);
  const auto embedding = buffers.upload(eb), hidden = buffers.upload(hb);
  const ops::NormWeights enWeight{buffers.upload(en), true}, hnWeight{buffers.upload(hn), true};
  const auto concat = buffers.make<uint16_t>(2 * elements);
  const auto residual = buffers.upload(h), widened = buffers.make<float>(elements);
  metal::CommandGraph graph;
  ops::Hy4MtpOps::addInput(graph, embedding, enWeight, hidden, hnWeight, concat, width, rows, epsilon);
  ops::Hy4MtpOps::addResidual(graph, embedding, enWeight, residual, residual, width, rows, epsilon);
  ops::Hy4MtpOps::addResidual(graph, embedding, enWeight, hidden, widened, width, rows, epsilon, true);
  buffers.run(graph);
  const auto reciprocalRms = [&](const auto &values, uint32_t row) {
    double sum = 0.0;
    for (uint32_t i = 0; i < width; ++i) {
      const double value = expand(values[row * width + i]);
      sum += value * value;
    }
    return 1.0 / std::sqrt(sum / width + epsilon);
  };
  const auto *joined = static_cast<const uint16_t *>(concat.contents());
  for (uint32_t row = 0; row < rows; ++row) {
    const double er = reciprocalRms(eb, row), hr = reciprocalRms(hb, row);
    for (uint32_t i = 0; i < width; ++i) {
      const uint32_t at = row * width + i;
      const float ev = expand(eb[at]) * en[i] * er, hv = expand(hb[at]) * hn[i] * hr;
      close(expand(joined[2 * row * width + i]), ev, 0.002f);
      close(expand(joined[(2 * row + 1) * width + i]), hv, 0.002f);
      close(static_cast<const float *>(residual.contents())[at], h[at] + ev);
      close(static_cast<const float *>(widened.contents())[at], expand(hb[at]) + ev);
    }
  }
}

[[maybe_unused]] void checkKv(Buffers &buffers) {
  constexpr uint32_t rows = 4, first = 511, width = HY4_KEY_WIDTH, normWidth = HY4_LATENT_WIDTH;
  constexpr float epsilon = 0.005f, theta = 10000.0f;
  const auto input = data(rows * width), norm = data(normWidth, 768);
  const auto out = buffers.make<uint16_t>(input.size());
  metal::CommandGraph graph;
  ops::Hy4Latent::addKv(graph, buffers.upload(input), buffers.upload(norm), out, rows, first, epsilon, theta);
  const auto query = buffers.make<uint16_t>(input.size());
  ops::Hy4Latent::addQueryRope(graph, buffers.upload(input), query, rows, 1, width, first, theta);
  buffers.run(graph);
  for (uint32_t r = 0; r < rows; ++r) {
    const float *x = input.data() + r * width;
    const auto got = static_cast<const uint16_t *>(out.contents()) + r * width;
    const float rms = std::sqrt(std::inner_product(x, x + normWidth, x, 0.0) / normWidth + epsilon);
    for (uint32_t i = 0; i < normWidth; ++i) close(expand(got[i]), x[i] * norm[i] / rms, 0.001f);
    for (uint32_t pair = 0; pair < HY4_ROPE_WIDTH / 2; ++pair) {
      const uint32_t i = normWidth + 2 * pair;
      const double angle = (first + r) * std::pow(theta, -double(pair) / (HY4_ROPE_WIDTH / 2));
      const double cs = std::cos(angle), sn = std::sin(angle);
      close(expand(got[i]), x[i] * cs - x[i + 1] * sn, 0.001f);
      close(expand(got[i + 1]), x[i] * sn + x[i + 1] * cs, 0.001f);
      const auto q = static_cast<const uint16_t *>(query.contents()) + r * width;
      close(expand(q[i]), expand(got[i]));
      close(expand(q[i + 1]), expand(got[i + 1]));
    }
  }
}

// The query rank's RMS norm and the KV latent rows in one dispatch (addQueryNormKv) against the two kernels it
// replaces, bit for bit, and against the CPU, at a ragged rank width and positions of their own.
[[maybe_unused]] void checkQueryNormKv(Buffers &buffers) {
  constexpr uint32_t width = HY4_KEY_WIDTH, normWidth = HY4_LATENT_WIDTH, rank = 559;
  constexpr float epsilon = 0.005f, theta = 10000.0f;
  for (const uint32_t rows : {1u, 3u, 5u}) {
    std::vector<uint16_t> kvBits(rows * width), qBits(rows * rank);
    const auto kvValues = data(rows * width, 17), qValues = data(rows * rank, 333);
    std::transform(kvValues.begin(), kvValues.end(), kvBits.begin(), bf16);
    std::transform(qValues.begin(), qValues.end(), qBits.begin(), bf16);
    std::vector<uint32_t> where(rows);
    for (uint32_t r = 0; r < rows; ++r) where[r] = 1000 + 37 * r * r;
    const auto kv = buffers.upload(kvBits), q = buffers.upload(qBits), positions = buffers.upload(where);
    const auto kvNormValues = data(normWidth, 768), qNormValues = data(rank, 41);
    const auto kvNorm = buffers.upload(kvNormValues);
    const ops::NormWeights qNorm{buffers.upload(qNormValues), true};
    std::vector<MetalBuffer> latents, normed;
    for (const bool fused : {false, true}) {
      latents.push_back(buffers.make<uint16_t>(rows * width));
      normed.push_back(buffers.make<uint16_t>(rows * rank));
      metal::CommandGraph graph;
      if (fused) {
        ops::Hy4Latent::addQueryNormKv(graph, q, qNorm, normed.back(), rank, kv, kvNorm, latents.back(), rows, epsilon,
                                       theta, positions);
        if (graph.dispatches().size() != 1) throw std::runtime_error("the query norm and KV latent take one dispatch");
      } else {
        ops::Normalization::addRmsWithEpsilon(graph, q, qNorm, normed.back(), rank, rows, epsilon,
                                              ops::FloatOutput::BFloat16, true);
        ops::Hy4Latent::addKv(graph, kv, kvNorm, latents.back(), rows, 0, epsilon, theta, positions, true);
      }
      buffers.run(graph);
    }
    if (std::memcmp(latents[0].contents(), latents[1].contents(), latents[0].sizeBytes()) ||
        std::memcmp(normed[0].contents(), normed[1].contents(), normed[0].sizeBytes()))
      throw std::runtime_error("the fused query norm and KV latent differ from the separate kernels");
    for (uint32_t r = 0; r < rows; ++r) {
      const auto *got = static_cast<const uint16_t *>(latents[1].contents()) + r * width;
      double squares = 0;
      for (uint32_t i = 0; i < normWidth; ++i) squares += double(expand(kvBits[r * width + i])) * expand(kvBits[r * width + i]);
      const double inverse = 1 / std::sqrt(squares / normWidth + epsilon);
      for (uint32_t i = 0; i < normWidth; ++i)
        close(expand(got[i]), expand(kvBits[r * width + i]) * inverse * kvNormValues[i], 0.002f);
      for (uint32_t pair = 0; pair < HY4_ROPE_WIDTH / 2; ++pair) {
        const uint32_t i = normWidth + 2 * pair;
        const double angle = where[r] * std::pow(theta, -double(pair) / (HY4_ROPE_WIDTH / 2));
        const double even = expand(kvBits[r * width + i]), odd = expand(kvBits[r * width + i + 1]);
        close(expand(got[i]), even * std::cos(angle) - odd * std::sin(angle), 0.002f);
        close(expand(got[i + 1]), even * std::sin(angle) + odd * std::cos(angle), 0.002f);
      }
      const auto *qn = static_cast<const uint16_t *>(normed[1].contents()) + r * rank;
      double qs = 0;
      for (uint32_t i = 0; i < rank; ++i) qs += double(expand(qBits[r * rank + i])) * expand(qBits[r * rank + i]);
      const double qi = 1 / std::sqrt(qs / rank + epsilon);
      for (uint32_t i = 0; i < rank; ++i) close(expand(qn[i]), expand(qBits[r * rank + i]) * qi * qNormValues[i], 0.002f);
    }
  }
}

// k_b's per-head projection and the query RoPE in one dispatch (addPerHeadRope) against addPerHead and
// addQueryRope, bit for bit, at the decode rows of the dot tile, three heads and a ragged query width; the first
// row count of the row tile (selectPerHeadProjection) is refused.
[[maybe_unused]] void checkPerHeadRope(Buffers &buffers) {
  constexpr uint32_t heads = 3, in = 200, out = 512, queryWidth = in + HY4_ROPE_WIDTH;
  constexpr float theta = 10000.0f;
  const ops::KernelCalibration calibration = buffers.device();
  for (uint32_t rows = 1; rows < calibration.hy4.perHeadMmaMinimumRows; ++rows) {
    const auto x = data(rows * heads * queryWidth, 11), w = data(heads * in * out, 91);
    std::vector<uint16_t> wb(w.size()), xb(x.size());
    std::transform(w.begin(), w.end(), wb.begin(), bf16);
    std::transform(x.begin(), x.end(), xb.begin(), bf16);
    const auto weights = ops::QuantizedSegment::rows(GGUF_FMT_BF16, heads * out, in, buffers.upload(wb));
    const auto input = buffers.upload(xb);
    std::vector<uint32_t> where(rows);
    for (uint32_t r = 0; r < rows; ++r) where[r] = 77 + 1013 * r;
    const auto positions = buffers.upload(where);
    const Hy4PerHeadParams shape{rows, heads, in, out, queryWidth, HY4_KEY_WIDTH, 1, 0};
    std::vector<MetalBuffer> outputs;
    for (const bool fused : {false, true}) {
      outputs.push_back(buffers.make<uint16_t>(rows * heads * HY4_KEY_WIDTH));
      std::memset(outputs.back().contents(), 0xFF, outputs.back().sizeBytes());
      metal::CommandGraph graph;
      if (fused) {
        if (!ops::Hy4Latent::addPerHeadRope(graph, input, weights, outputs.back(), shape, heads, queryWidth, theta,
                                            positions, calibration) ||
            graph.dispatches().size() != 1)
          throw std::runtime_error("the per-head projection and query RoPE take one dispatch at decode rows");
      } else {
        ops::Hy4Latent::addPerHead(graph, input, weights, outputs.back(), ops::FloatOutput::BFloat16, shape,
                                   calibration);
        ops::Hy4Latent::addQueryRope(graph, input, outputs.back(), rows, heads, queryWidth, 0, theta, positions, true);
      }
      buffers.run(graph);
    }
    if (std::memcmp(outputs[0].contents(), outputs[1].contents(), outputs[0].sizeBytes()))
      throw std::runtime_error("the fused per-head projection and query RoPE differ from the separate kernels");
    const auto *got = static_cast<const uint16_t *>(outputs[1].contents());
    for (uint32_t rh = 0; rh < rows * heads; ++rh) {
      for (uint32_t c = 0; c < out; c += 37) {
        double sum = 0;
        for (uint32_t i = 0; i < in; ++i) sum += expand(xb[rh * queryWidth + i]) * expand(wb[((rh % heads) * out + c) * in + i]);
        close(expand(got[rh * HY4_KEY_WIDTH + c]), sum, std::max(3e-5, std::abs(sum) * 0.004));
      }
      for (uint32_t pair = 0; pair < HY4_ROPE_WIDTH / 2; ++pair) {
        const double angle = where[rh / heads] * std::pow(theta, -double(pair) / (HY4_ROPE_WIDTH / 2));
        const double even = expand(xb[rh * queryWidth + in + 2 * pair]), odd = expand(xb[rh * queryWidth + in + 2 * pair + 1]);
        close(expand(got[rh * HY4_KEY_WIDTH + out + 2 * pair]), even * std::cos(angle) - odd * std::sin(angle), 0.002f);
        close(expand(got[rh * HY4_KEY_WIDTH + out + 2 * pair + 1]), even * std::sin(angle) + odd * std::cos(angle), 0.002f);
      }
    }
  }
  metal::CommandGraph graph;
  const auto weights = ops::QuantizedSegment::rows(GGUF_FMT_BF16, heads * out, in, buffers.make<uint16_t>(heads * in * out));
  const uint32_t tile = calibration.hy4.perHeadMmaMinimumRows;
  const auto wide = buffers.make<uint16_t>(tile * heads * HY4_KEY_WIDTH), positions = buffers.make<uint32_t>(tile);
  if (ops::Hy4Latent::addPerHeadRope(graph, wide, weights, wide, {tile, heads, in, out, queryWidth, HY4_KEY_WIDTH, 1, 0},
                                     heads, queryWidth, theta, positions, calibration))
    throw std::runtime_error("the per-head RoPE pass takes rows past the dot tile");
}

[[maybe_unused]] void checkHead(Buffers &buffers) {
  constexpr uint32_t heads = 3;
  // bf16 inputs past the decode rows run the tile on the matmul units, which
  // reads whole HY4_HEAD_MPP_ROWS-row tiles of its input, or without them the
  // simdgroup tile of 16 rows.
  for (const bool units : buffers.unitModes())
  for (const auto [rows, bf16Input] : {std::pair{1u, false}, {2u, false}, {3u, false}, {4u, false}, {7u, false}, {13u, false}, {129u, false}, {65u, true},
                                       {129u, true}, {256u, true}}) {
    for (const bool key : {false, true}) {
      const uint32_t in = key ? 192 : 512, out = key ? 512 : 256;
      const uint32_t inputStride = key ? 256 : in, outputStride = key ? 576 : out;
      const uint32_t tileRows = (rows + HY4_HEAD_MPP_ROWS - 1) / HY4_HEAD_MPP_ROWS * HY4_HEAD_MPP_ROWS;
      const auto x = data(tileRows * heads * inputStride, 11), w = data(heads * in * out, 91);
      std::vector<uint16_t> wb(w.size()), xb(x.size());
      std::transform(w.begin(), w.end(), wb.begin(), bf16);
      std::transform(x.begin(), x.end(), xb.begin(), bf16);
      const auto weights = ops::QuantizedSegment::rows(GGUF_FMT_BF16, heads * out, in, buffers.upload(wb));
      const auto gate = key ? std::vector<float>{} : data(rows * heads * outputStride, 2421);
      const auto output = buffers.make<uint16_t>(rows * heads * outputStride);
      metal::CommandGraph graph;
      ops::Hy4Latent::addPerHead(graph, bf16Input ? buffers.upload(xb) : buffers.upload(x), weights, output,
                                 ops::FloatOutput::BFloat16,
                                 {rows, heads, in, out, inputStride, outputStride, bf16Input ? 1u : 0u, 0},
                                 buffers.calibration(units), key ? MetalBuffer{} : buffers.upload(gate));
      buffers.run(graph);
      for (uint32_t rh = 0; rh < rows * heads; ++rh) {
        for (uint32_t c = 0; c < out; ++c) {
          double sum = 0;
          for (uint32_t i = 0; i < in; ++i)
            sum += expand(bf16(x[rh * inputStride + i])) * expand(wb[((rh % heads) * out + c) * in + i]);
          const uint32_t j = rh * outputStride + c;
          if (!key) sum *= sigmoid(gate[j]);
          const float got = expand(static_cast<const uint16_t *>(output.contents())[j]);
          close(got, sum, std::max(3e-5, std::abs(sum) * 0.004));
        }
      }
    }
  }
}

// Hy4's cached attention (ring keys through the address table) against the
// CPU. A step of at least latentMppMinimumRows rows takes the matrix passes (on
// the matmul units), fewer its keys in parts: ragged heads, counts and
// strides that fill no tile, one stride past several key tiles and value
// steps, and past a decode step's rows an odd count of rows, whose last row a
// 32-head layer pairs with none.
// The widest stride also runs with a large score scale, a peaked softmax
// whose smallest weights are far below fp16's normal range.
[[maybe_unused]] void checkCachedAttention(Buffers &buffers) {
  constexpr uint32_t key = HY4_KEY_WIDTH, valueWidth = HY4_LATENT_WIDTH;
  for (const bool units : buffers.unitModes())
  for (const auto [stride, scale] : {std::pair{69u, 1.f / 16}, std::pair{301u, 1.f / 16}, std::pair{301u, 3.f}}) {
  const ops::KernelCalibration calibration = buffers.calibration(units);
  const auto kData = data(stride * key, 92);
  std::vector<uint16_t> keys(kData.size());
  std::transform(kData.begin(), kData.end(), keys.begin(), bf16);
  const auto pool = buffers.upload(keys);
  for (const uint32_t heads : {5u, 32u, 33u, 64u}) {
    const auto sink = data(heads, 150);
    for (const uint32_t rows : {1u, 2u, 3u, 4u, 16u, 19u, 37u, ops::kLatentUnpairedRows + 3}) {
      if (stride > 69 && !ops::LatentAttention::matrixValues(rows, stride, calibration)) continue;
      if (scale > 1 && heads % 32) continue;
      const auto qData = data(rows * heads * key, 18);
      std::vector<uint16_t> q(qData.size());
      std::transform(qData.begin(), qData.end(), q.begin(), bf16);
      std::vector<uint32_t> pooled(rows * stride), ringed(rows * stride), counts(rows);
      for (uint32_t r = 0; r < rows; ++r) {
        counts[r] = r == 0 ? stride : 1 + (17 * r) % stride;
        // Every third row's keys in another order, so that the paired rows
        // of a 32-head layer differ part way and stage their own.
        for (uint32_t j = 0; j < stride; ++j) {
          const uint32_t place = r % 3 == 1 && j >= 40 ? stride + 39 - j : j;
          pooled[r * stride + j] = place;
          ringed[r * stride + j] = HY4_KEY_RING | place;
        }
      }
      const auto parts = std::max(uint64_t{16}, ops::LatentAttention::partBytes(heads, rows, stride, calibration));
      const ops::LatentAttention::CachedKeys cached{
          std::make_shared<std::vector<MetalBuffer>>(std::vector<MetalBuffer>{pool})};
      const auto output = buffers.make<float>(rows * heads * valueWidth);
      {
        const auto score = buffers.make<float>(ops::LatentAttention::scoreBytes(heads, rows, stride, calibration) / sizeof(float));
        std::memset(score.contents(), 0, score.sizeBytes());
        metal::CommandGraph graph;
        ops::LatentAttention::add(graph, buffers.upload(q), pool, cached, buffers.upload(ringed),
                                  buffers.upload(counts), buffers.upload(sink), score, buffers.make<uint8_t>(parts),
                                  output, heads, stride, scale, rows, false, calibration);
        buffers.run(graph);
      }
      if (ops::LatentAttention::matrixValues(rows, stride, calibration)) {
        // The bf16 values of the matrix pass are its fp32 values rounded.
        const auto half = buffers.make<uint16_t>(rows * heads * valueWidth);
        metal::CommandGraph graph;
        ops::LatentAttention::add(graph, buffers.upload(q), pool, cached, buffers.upload(ringed),
                                  buffers.upload(counts), buffers.upload(sink),
                                  buffers.make<float>(ops::LatentAttention::scoreBytes(heads, rows, stride, calibration) / sizeof(float)),
                                  buffers.make<uint8_t>(parts), half, heads, stride, scale, rows, true, calibration);
        buffers.run(graph);
        const auto *wide = static_cast<const float *>(output.contents());
        const auto *narrow = static_cast<const uint16_t *>(half.contents());
        for (size_t i = 0; i < size_t(rows) * heads * valueWidth; ++i)
          if (narrow[i] != bf16(wide[i])) throw std::runtime_error("bf16 latent values differ from the fp32 ones");
      }
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t h = 0; h < heads; ++h) {
          std::vector<double> weights(counts[r]);
          double denom = std::exp(sink[h]);
          for (uint32_t j = 0; j < counts[r]; ++j) {
            double dot = 0;
            for (uint32_t d = 0; d < key; ++d)
              dot += expand(q[(r * heads + h) * key + d]) * expand(keys[pooled[r * stride + j] * key + d]);
            weights[j] = std::exp(dot * scale);
            denom += weights[j];
          }
          for (uint32_t d = 0; d < valueWidth; ++d) {
            // The fp16 weights of the matrix passes round from the GPU's
            // fp32 weights, which may fall to either side of a rounding
            // step: up to one fp16 step of each weight more.
            double acc = 0, magnitude = 0;
            for (uint32_t j = 0; j < counts[r]; ++j) {
              const double v = expand(keys[pooled[r * stride + j] * key + d]);
              acc += attentionWeight(weights[j] / denom, rows, stride, calibration) * v;
              magnitude += weights[j] / denom * std::abs(v);
            }
            const float tolerance =
                5e-5f + (mppPasses(rows, stride, calibration) ? float(magnitude) / 2048 : 0.0f);
            const float got = static_cast<const float *>(output.contents())[(r * heads + h) * valueWidth + d];
            if (!std::isfinite(got) || std::abs(got - acc) > tolerance)
              std::fprintf(stderr, "units %d stride %u scale %g heads %u rows %u: row %u head %u value %u\n",
                           int(units), stride, scale, heads, rows, r, h, d);
            close(got, acc, tolerance);
          }
        }
      }
    }
  }
  }
}

// The DFly2 drafter's kernels at ragged sizes: three lanes, a width and a
// top-k that fill no threadgroup, state lanes out of order; a block of
// `slots` slots a lane whose first `fusionSlots` take the fused anchor
// (DFly2's 8 and 1, DFly2.1's 7 and 3).
[[maybe_unused]] void checkDflyBlock(Buffers &buffers, uint32_t slots, uint32_t fusionSlots) {
  constexpr uint32_t lanes = 3, width = 559, topK = 37, stepRows = 11, stride = 41;
  const uint32_t rows = lanes * slots;
  Hy4DflyParams p{};
  p.lanes = lanes;
  p.rows = rows;
  p.block = slots;
  p.fusion_slots = fusionSlots;
  p.mask_token = 120009;
  p.top_k = topK;
  p.source_stride = stride;
  p.key_stride = topK + HY4_DFLY_BLOCK;
  p.step_rows = stepRows;
  p.width = width;
  const std::array<uint32_t, lanes> positions{5, 100, 77}, states{2, 0, 3};
  for (uint32_t i = 0; i < lanes; ++i) {
    p.positions[i] = positions[i];
    p.state_lanes[i] = states[i];
  }
  // Block tokens and positions.
  const auto anchors = buffers.upload(std::vector<uint32_t>{11, 22, 33});
  const auto tokens = buffers.make<uint32_t>(rows), places = buffers.make<uint32_t>(rows);
  // Input: embedding + gate s * fused on each fused slot s.
  const auto e = data(rows * width, 3), f = data(lanes * width, 41), g = data(fusionSlots * width, 77);
  std::vector<uint16_t> eb(e.size()), fb(f.size());
  std::transform(e.begin(), e.end(), eb.begin(), bf16);
  std::transform(f.begin(), f.end(), fb.begin(), bf16);
  const auto embedding = buffers.upload(eb), fused = buffers.upload(fb), gate = buffers.upload(g);
  const auto x = buffers.make<float>(rows * width);
  // Step keys: every layer's lists of stepRows rows at stride `stride`, lane bits set.
  std::vector<uint32_t> stepKeys(stepRows * stride), stepCounts(stepRows);
  for (uint32_t r = 0; r < stepRows; ++r) {
    stepCounts[r] = r == 4 ? topK + 3 : (r * 7) % (topK + 1);
    for (uint32_t i = 0; i < stride; ++i) stepKeys[r * stride + i] = (r % 4) << HY4_KEY_LANE_SHIFT | (r * 1000 + i);
  }
  const auto keysIn = buffers.upload(stepKeys), countsIn = buffers.upload(stepCounts);
  const auto kept = buffers.make<uint32_t>(HY4_DFLY_LAYERS * stepRows * topK);
  const auto keptCounts = buffers.make<uint32_t>(HY4_DFLY_LAYERS * stepRows);
  // Keep: lane l's rows start at laneRows[l].first; retained masks of 1, 3 and 0 rows.
  const std::vector<uint32_t> laneRows{0, 3, 3, 4, 7, 2}, retained{0b1, 0b111, 0};
  const auto laneRowsBuffer = buffers.upload(laneRows), retainedBuffer = buffers.upload(retained);
  const auto laneKeys = buffers.make<uint32_t>(4 * HY4_DFLY_LAYERS * topK);
  std::vector<uint32_t> staleCounts(4 * HY4_DFLY_LAYERS, 999);
  const auto laneCounts = buffers.upload(staleCounts);
  const auto keys = buffers.make<uint32_t>(rows * p.key_stride), counts = buffers.make<uint32_t>(rows);
  // Correction residual and the FFN's add.
  const auto h = data(rows * width, 11), dl = data(lanes * width, 63);
  std::vector<uint16_t> hb(h.size()), db(dl.size());
  std::transform(h.begin(), h.end(), hb.begin(), bf16);
  std::transform(dl.begin(), dl.end(), db.begin(), bf16);
  const auto block = buffers.upload(hb), delta = buffers.upload(db), corrected = buffers.make<uint16_t>(lanes * width);
  const auto branch = buffers.upload(hb);
  metal::CommandGraph graph;
  ops::Hy4DflyOps::addBlock(graph, anchors, tokens, places, p);
  ops::Hy4DflyOps::addFuse(graph, embedding, fused, gate, x, p);
  ops::Hy4DflyOps::addAdd(graph, x, branch, p);
  // Layer 0's slot of the kept lists (a view of their first stepRows rows).
  ops::Hy4DflyOps::addStepKeys(graph, keysIn, countsIn, kept, keptCounts, stepRows, p);
  buffers.run(graph);
  const auto *tokenOut = static_cast<const uint32_t *>(tokens.contents());
  const auto *placeOut = static_cast<const uint32_t *>(places.contents());
  const auto *xOut = static_cast<const float *>(x.contents());
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t slot = r / lanes, lane = r % lanes;
    if (tokenOut[r] != (slot ? 120009u : (lane + 1) * 11u) || placeOut[r] != positions[lane] + slot)
      throw std::runtime_error("DFly block tokens or positions differ");
    for (uint32_t c = 0; c < width; ++c) {
      float expected = expand(eb[r * width + c]);
      if (slot < fusionSlots) expected += g[slot * width + c] * expand(fb[lane * width + c]);
      expected += expand(hb[r * width + c]);
      close(xOut[r * width + c], expected, 1e-6f);
    }
  }
  const auto *keptOut = static_cast<const uint32_t *>(kept.contents());
  const auto *keptCountOut = static_cast<const uint32_t *>(keptCounts.contents());
  for (uint32_t r = 0; r < stepRows; ++r) {
    const uint32_t n = std::min(stepCounts[r], topK);
    if (keptCountOut[r] != n) throw std::runtime_error("DFly kept counts differ");
    for (uint32_t i = 0; i < n; ++i)
      if (keptOut[r * topK + i] != r * 1000 + i) throw std::runtime_error("DFly kept keys differ");
  }
  // The other layers' kept lists, derived from layer 0's so the keep reads distinct ones.
  auto *keptAll = static_cast<uint32_t *>(kept.contents());
  auto *keptCountAll = static_cast<uint32_t *>(keptCounts.contents());
  for (uint32_t layer = 1; layer < HY4_DFLY_LAYERS; ++layer)
    for (uint32_t r = 0; r < stepRows; ++r) {
      keptCountAll[layer * stepRows + r] = keptCountAll[r] > layer ? keptCountAll[r] - layer : 0;
      for (uint32_t i = 0; i < topK; ++i) keptAll[(layer * stepRows + r) * topK + i] = keptAll[r * topK + i] + layer;
    }
  metal::CommandGraph second;
  ops::Hy4DflyOps::addKeep(second, kept, keptCounts, laneRowsBuffer, retainedBuffer, laneKeys, laneCounts, p);
  for (uint32_t layer = 0; layer < HY4_DFLY_LAYERS; ++layer) {
    Hy4DflyParams q = p;
    q.layer = layer;
    const auto layerKeys = buffers.make<uint32_t>(rows * p.key_stride), layerCounts = buffers.make<uint32_t>(rows);
    ops::Hy4DflyOps::addKeys(second, laneKeys, laneCounts, layerKeys, layerCounts, q);
    if (layer == 2) {
      ops::Hy4DflyOps::addKeys(second, laneKeys, laneCounts, keys, counts, q);
    }
  }
  for (uint32_t slot = 1; slot < slots; ++slot) {
    Hy4DflyParams q = p;
    q.slot = slot;
    if (slot == 4) ops::Hy4DflyOps::addCorrect(second, block, delta, corrected, q);
  }
  buffers.run(second);
  const auto *laneKeyOut = static_cast<const uint32_t *>(laneKeys.contents());
  const auto *laneCountOut = static_cast<const uint32_t *>(laneCounts.contents());
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const uint32_t first = laneRows[2 * lane], held = laneRows[2 * lane + 1];
    const uint32_t retainedRows = std::min(uint32_t(std::popcount(retained[lane])), held);
    for (uint32_t layer = 0; layer < HY4_DFLY_LAYERS; ++layer) {
      const uint32_t at = states[lane] * HY4_DFLY_LAYERS + layer;
      if (!retainedRows) {
        if (laneCountOut[at] != 0) throw std::runtime_error("DFly keep of no retained rows differs");
        continue;
      }
      const uint32_t row = layer * stepRows + first + retainedRows - 1;
      if (laneCountOut[at] != std::min(keptCountAll[row], topK)) throw std::runtime_error("DFly lane counts differ");
      for (uint32_t i = 0; i < laneCountOut[at]; ++i)
        if (laneKeyOut[at * topK + i] != keptAll[row * topK + i]) throw std::runtime_error("DFly lane keys differ");
    }
  }
  const auto *keyOut = static_cast<const uint32_t *>(keys.contents());
  const auto *countOut = static_cast<const uint32_t *>(counts.contents());
  for (uint32_t r = 0; r < rows; ++r) {
    // The lane's picks, then the block's slots up to the row's own (causal).
    const uint32_t lane = r % lanes, at = states[lane] * HY4_DFLY_LAYERS + 2, n = laneCountOut[at];
    const uint32_t own = r / lanes + 1;
    if (countOut[r] != n + own) throw std::runtime_error("DFly key counts differ");
    for (uint32_t i = 0; i < n; ++i)
      if (keyOut[r * p.key_stride + i] != (lane << HY4_KEY_LANE_SHIFT | laneKeyOut[at * topK + i]))
        throw std::runtime_error("DFly paged keys differ");
    for (uint32_t slot = 0; slot < own; ++slot)
      if (keyOut[r * p.key_stride + n + slot] != (HY4_KEY_STEP | (slot * lanes + lane)))
        throw std::runtime_error("DFly block keys differ");
  }
  const auto *correctedOut = static_cast<const uint16_t *>(corrected.contents());
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t c = 0; c < width; ++c)
      close(expand(correctedOut[lane * width + c]),
            expand(bf16(expand(hb[(4 * lanes + lane) * width + c]) + expand(db[lane * width + c]))), 0.0f);
}

// DFly2.1's logit correction: logits += scale * out . low, over a ragged
// vocabulary, for lanes that fill fewer and more than a threadgroup's staged
// lanes, at every rank a multiple of 4 holds up to the largest.
[[maybe_unused]] void checkDflyLogits(Buffers &buffers, uint32_t lanes, uint32_t rank) {
  constexpr uint32_t vocabulary = 1001;
  const auto o = data(vocabulary * rank, 5), l = data(lanes * rank, 9), z = data(lanes * vocabulary, 13);
  std::vector<uint16_t> ob(o.size()), lb(l.size());
  std::transform(o.begin(), o.end(), ob.begin(), bf16);
  std::transform(l.begin(), l.end(), lb.begin(), bf16);
  const auto out = buffers.upload(ob), low = buffers.upload(lb), logits = buffers.upload(z);
  Hy4DflyParams p{};
  p.lanes = lanes;
  p.vocabulary = vocabulary;
  p.rank = rank;
  p.scale = 0.37f;
  metal::CommandGraph graph;
  ops::Hy4DflyOps::addLogits(graph, out, low, logits, p);
  buffers.run(graph);
  const auto *result = static_cast<const float *>(logits.contents());
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t v = 0; v < vocabulary; ++v) {
      double sum = 0.0;
      for (uint32_t r = 0; r < rank; ++r) sum += double(expand(ob[v * rank + r])) * expand(lb[lane * rank + r]);
      close(result[lane * vocabulary + v], float(z[lane * vocabulary + v] + 0.37 * sum), 1e-4f);
    }
}

[[maybe_unused]] void checkDfly(Buffers &buffers) {
  checkDflyBlock(buffers, HY4_DFLY_BLOCK, 1);
  checkDflyBlock(buffers, HY4_DFLY_BLOCK - 1, HY4_DFLY_FUSION_SLOTS);
  checkDflyLogits(buffers, 3, HY4_DFLY_MOST_RANK);
  checkDflyLogits(buffers, 19, 36);
}

} // namespace

int main(int argc, const char **argv) {
  @autoreleasepool {
    try {
      if (argc != 2) throw std::invalid_argument("expected the path to splash.metallib");
      metal::MetalBackend backend(argv[1]);
      Buffers buffers(backend);
      HY4_CASE(buffers);
#ifdef HY4_CHECK_FUSED
      checkFusedHyper(buffers);
      checkChunkMixes(buffers);
#endif
#ifdef HY4_CHECK_MTP
      checkMtp(buffers);
#endif
#ifdef HY4_CHECK_QUERY_KV
      checkQueryNormKv(buffers);
#endif
#ifdef HY4_CHECK_HEAD_ROPE
      checkPerHeadRope(buffers);
#endif
      std::puts("Hy4 Metal CPU-oracle agreement passed");
      return 0;
    } catch (const std::exception &error) {
      std::fprintf(stderr, "%s\n", error.what());
      return 1;
    }
  }
}

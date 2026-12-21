// Nemotron-H (Nemotron-Labs-Cascade-3-30B-A3B) Metal GPU numerical parity and
// synthetic end-to-end target/runtime tests against exact FP64 CPU references
// matching Hugging Face modeling_nemotron_h.py:
// 1. Mamba-2 prefill scan + grouped RMSNorm (norm_before_gate=False, eps=1e-5)
//    and chunked-prefill invariance on Cascade-3's exact geometry
//    (groups=8, heads=64, head_dim=64, state_dim=128).
// 2. Mamba-2 multi-lane batched decode + pending-path tape fold + prefix-cache
//    state fold (Mamba2::addDecode, Mamba2::addFold).
// 3. Ungated ReLU^2 MoE (128 experts, top-6 biased sigmoid router scaled by
//    2.5, non-256-aligned hidden width) + MoE::addReluSquared.
// 4. NoPE unnormed 32Q/2KV/128D PagedAttention (BF16 and INT8 KV) + eps=1e-5
//    RMSNorm (width=2688, staged and streaming paths).
// 5. End-to-end synthetic 3-layer ("ME*") NemotronHTarget + draftless Runtime
//    loaded from a Hugging Face safetensors checkpoint (BF16 A_log, per-expert
//    experts.{e}.{up,down}_proj, F32 e_score_correction_bias) through prefill,
//    chunked prefill, and multi-step draftless decode against full-model FP64
//    CPU logits; and the same model as an MLX mixed-precision conversion
//    (stacked switch_mlp experts, 4/5/6/8-bit affine g64 modules as oMLX's
//    oQ4 of Nemotron 3.5 Lightning mixes them).

#include "HostKvExtents.hpp"
#include "LinearNumerics.hpp"
#include "MoeFixture.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestCheckpoint.hpp"
#include "TestFiles.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/Types.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Mamba2.h"
#include "model/Bfloat16.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/ModelFactory.hpp"
#include "model/NemotronH.hpp"
#include "model/NemotronHTarget.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SlotFile.hpp"
#include "model/WeightImages.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/LaneRows.hpp"
#include "ops/Linear.hpp"
#include "ops/Mamba2.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"
#include "ops/PageStorage.hpp"
#include "ops/PagedAttention.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace splash;
using namespace splash::engine;
using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::test::bf16ToFloat;
using splash::test::floatToBf16;
using splash::test::require;

class Random final {
public:
  explicit Random(uint64_t seed) : state_(seed) {}
  uint32_t next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(state_ >> 33);
  }
  float unit() { return static_cast<float>(next() & 0xFFFFFFu) / 8388608.0F - 1.0F; }
  float scaled(float s) { return unit() * s; }

private:
  uint64_t state_;
};

double silu(double x) { return x / (1.0 + std::exp(-x)); }
double softplus(double x) {
  if (x > 20.0) return x;
  if (x < -80.0) return 0.0;
  return std::log(1.0 + std::exp(x));
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double bf16Round(double x) { return bf16ToFloat(floatToBf16(static_cast<float>(x))); }

MetalBuffer zeroBuf(MetalBackend &backend, uint64_t bytes, const char *label) {
  MetalBuffer buf = backend.allocateBuffer(std::max<uint64_t>(bytes, 16), BufferStorage::Shared, label);
  std::memset(buf.contents(), 0, buf.sizeBytes());
  return buf;
}

template <class T>
MetalBuffer uploadVec(MetalBackend &backend, const std::vector<T> &values, const char *label) {
  MetalBuffer buf = backend.allocateBuffer(values.size() * sizeof(T), BufferStorage::Shared, label);
  std::memcpy(buf.contents(), values.data(), values.size() * sizeof(T));
  return buf;
}

void runGraph(MetalBackend &backend, const CommandGraph &graph) {
  (void)backend.submitCommandAsync(graph.dispatches()).wait();
}

// ---- Exact FP64 CPU reference for NemotronHMamba2Mixer ----------------------

struct CpuMamba2Weights final {
  ops::Mamba2Shape shape;
  std::vector<float> convW;   // [convDim, 4]
  std::vector<float> convB;   // [convDim]
  std::vector<float> a;       // [heads], already -exp(A_log)
  std::vector<float> dtBias;  // [heads]
  std::vector<float> d;       // [heads]
  std::vector<float> norm;    // [inner]
};

struct CpuMamba2State final {
  std::vector<uint16_t> conv; // [3, convDim] bf16
  std::vector<double> rec;    // [heads, P, N] fp64
};

struct CpuMamba2StepOut final {
  std::vector<double> yGated;       // [inner]
  std::vector<uint16_t> rawXbc;     // [convDim]
  std::vector<double> bAct;         // [groups * N]
  std::vector<double> xAct;         // [inner]
  std::vector<double> decay;        // [heads]
  std::vector<double> dt;           // [heads]
};

CpuMamba2StepOut cpuMamba2Step(const CpuMamba2Weights &w, const uint16_t *packedRow, CpuMamba2State &state) {
  const uint32_t groups = w.shape.groups, heads = w.shape.heads;
  const uint32_t P = w.shape.headDimension, N = w.shape.stateDimension;
  const uint32_t inner = w.shape.innerSize(), convDim = w.shape.convolutionDimension();
  const uint32_t headsPerGroup = heads / groups;
  const uint16_t *zRow = packedRow;
  const uint16_t *xbcRow = packedRow + inner;
  const uint16_t *dtRow = packedRow + inner + convDim;

  CpuMamba2StepOut out;
  out.rawXbc.assign(xbcRow, xbcRow + convDim);
  std::vector<double> convAct(convDim);
  for (uint32_t ch = 0; ch < convDim; ++ch) {
    const double h0 = bf16ToFloat(state.conv[0 * convDim + ch]);
    const double h1 = bf16ToFloat(state.conv[1 * convDim + ch]);
    const double h2 = bf16ToFloat(state.conv[2 * convDim + ch]);
    const double raw = bf16ToFloat(xbcRow[ch]);
    const double acc = double(w.convW[ch * 4 + 0]) * h0 + double(w.convW[ch * 4 + 1]) * h1 +
                       double(w.convW[ch * 4 + 2]) * h2 + double(w.convW[ch * 4 + 3]) * raw + double(w.convB[ch]);
    convAct[ch] = silu(acc);
    state.conv[0 * convDim + ch] = state.conv[1 * convDim + ch];
    state.conv[1 * convDim + ch] = state.conv[2 * convDim + ch];
    state.conv[2 * convDim + ch] = xbcRow[ch];
  }

  out.xAct.assign(convAct.begin(), convAct.begin() + inner);
  out.bAct.assign(convAct.begin() + inner, convAct.begin() + inner + groups * N);
  const double *cAct = convAct.data() + inner + groups * N;

  out.yGated.resize(inner);
  out.dt.resize(heads);
  out.decay.resize(heads);
  for (uint32_t h = 0; h < heads; ++h) {
    const uint32_t g = h / headsPerGroup;
    const double dt = softplus(double(bf16ToFloat(dtRow[h])) + double(w.dtBias[h]));
    const double decay = std::exp(dt * double(w.a[h]));
    out.dt[h] = dt;
    out.decay[h] = decay;
    for (uint32_t p = 0; p < P; ++p) {
      const double xVal = out.xAct[h * P + p];
      const double dx = dt * xVal;
      double acc = 0.0;
      double *sRow = state.rec.data() + (uint64_t{h} * P + p) * N;
      for (uint32_t n = 0; n < N; ++n) {
        sRow[n] = sRow[n] * decay + dx * out.bAct[g * N + n];
        acc += sRow[n] * cAct[g * N + n];
      }
      const double yRaw = acc + double(w.d[h]) * xVal;
      out.yGated[h * P + p] = yRaw * silu(double(bf16ToFloat(zRow[h * P + p])));
    }
  }
  return out;
}

void cpuMamba2Fold(const ops::Mamba2Shape &shape, const CpuMamba2StepOut &row, CpuMamba2State &state) {
  const uint32_t groups = shape.groups, heads = shape.heads;
  const uint32_t P = shape.headDimension, N = shape.stateDimension;
  const uint32_t convDim = shape.convolutionDimension(), headsPerGroup = heads / groups;
  for (uint32_t ch = 0; ch < convDim; ++ch) {
    state.conv[0 * convDim + ch] = state.conv[1 * convDim + ch];
    state.conv[1 * convDim + ch] = state.conv[2 * convDim + ch];
    state.conv[2 * convDim + ch] = row.rawXbc[ch];
  }
  for (uint32_t h = 0; h < heads; ++h) {
    const uint32_t g = h / headsPerGroup;
    const double decay = row.decay[h], dt = row.dt[h];
    for (uint32_t p = 0; p < P; ++p) {
      const double dx = dt * row.xAct[h * P + p];
      double *sRow = state.rec.data() + (uint64_t{h} * P + p) * N;
      for (uint32_t n = 0; n < N; ++n) sRow[n] = sRow[n] * decay + dx * row.bAct[g * N + n];
    }
  }
}

std::vector<double> cpuGroupNorm(const std::vector<double> &y, const std::vector<float> &normW, uint32_t rows,
                                 const ops::Mamba2Shape &shape, double eps) {
  const uint32_t groups = shape.groups, gw = shape.normWidth(), inner = shape.innerSize();
  std::vector<double> out(uint64_t{rows} * inner);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t g = 0; g < groups; ++g) {
      const uint64_t base = uint64_t{r} * inner + uint64_t{g} * gw;
      double sumSq = 0.0;
      for (uint32_t i = 0; i < gw; ++i) sumSq += y[base + i] * y[base + i];
      const double inv = 1.0 / std::sqrt(sumSq / double(gw) + eps);
      for (uint32_t i = 0; i < gw; ++i) out[base + i] = y[base + i] * inv * double(normW[uint64_t{g} * gw + i]);
    }
  }
  return out;
}

CpuMamba2Weights makeMamba2Weights(Random &rng, const ops::Mamba2Shape &shape) {
  CpuMamba2Weights w;
  w.shape = shape;
  w.convW.resize(uint64_t{shape.convolutionDimension()} * 4);
  w.convB.resize(shape.convolutionDimension());
  w.a.resize(shape.heads);
  w.dtBias.resize(shape.heads);
  w.d.resize(shape.heads);
  w.norm.resize(shape.innerSize());
  for (float &v : w.convW) v = rng.scaled(0.25F);
  for (float &v : w.convB) v = rng.scaled(0.15F);
  for (float &v : w.a) v = -std::exp(rng.scaled(1.5F));
  for (float &v : w.dtBias) v = rng.scaled(1.0F) - 1.5F;
  for (float &v : w.d) v = 0.5F + rng.scaled(0.4F);
  for (float &v : w.norm) v = 0.8F + rng.scaled(0.3F);
  return w;
}

ops::Mamba2Weights uploadMamba2Weights(MetalBackend &backend, const CpuMamba2Weights &w) {
  return {uploadVec(backend, w.convW, "m2-convW"), uploadVec(backend, w.convB, "m2-convB"),
          uploadVec(backend, w.a, "m2-a"),         uploadVec(backend, w.dtBias, "m2-dtBias"),
          uploadVec(backend, w.d, "m2-d"),         uploadVec(backend, w.norm, "m2-norm")};
}

// ---- Test 1: Mamba-2 prefill + grouped RMSNorm + chunked invariance ---------

void testMamba2PrefillAndNorm(MetalBackend &backend) {
  const ops::Mamba2Shape shape{8, 64, 64, 128};
  Random rng(0xCA5CADE3ULL);
  const CpuMamba2Weights cpuW = makeMamba2Weights(rng, shape);
  const ops::Mamba2Weights gpuW = uploadMamba2Weights(backend, cpuW);
  const uint32_t convDim = shape.convolutionDimension(), inner = shape.innerSize(), packedW = shape.packedWidth();
  const uint64_t recCount = uint64_t{shape.heads} * shape.headDimension * shape.stateDimension;

  for (const uint32_t tokens : {1U, 3U, 7U, 13U}) {
    const uint32_t rowBegin = tokens == 7U ? 2U : 0U;
    const uint32_t totalRows = rowBegin + tokens;
    std::vector<uint16_t> packed(uint64_t{totalRows} * packedW);
    for (uint16_t &v : packed) v = floatToBf16(rng.scaled(0.6F));

    CpuMamba2State initState;
    initState.conv.resize(3ULL * convDim);
    for (uint16_t &v : initState.conv) v = floatToBf16(rng.scaled(0.4F));
    initState.rec.resize(recCount);
    std::vector<float> recInF32(recCount);
    for (uint64_t i = 0; i < recCount; ++i) {
      recInF32[i] = rng.scaled(0.3F);
      initState.rec[i] = recInF32[i];
    }

    CpuMamba2State cpuState = initState;
    std::vector<double> cpuY(uint64_t{totalRows} * inner, 0.0);
    for (uint32_t t = 0; t < tokens; ++t) {
      const uint32_t row = rowBegin + t;
      const CpuMamba2StepOut step = cpuMamba2Step(cpuW, packed.data() + uint64_t{row} * packedW, cpuState);
      std::copy(step.yGated.begin(), step.yGated.end(), cpuY.begin() + uint64_t{row} * inner);
    }
    const std::vector<double> cpuNorm = cpuGroupNorm(cpuY, cpuW.norm, totalRows, shape, SPLASH_RMS_EPSILON_E5);

    MetalBuffer gpuPacked = uploadVec(backend, packed, "m2-packed");
    MetalBuffer gpuConvIn = uploadVec(backend, initState.conv, "m2-convIn");
    MetalBuffer gpuRecIn = uploadVec(backend, recInF32, "m2-recIn");
    MetalBuffer gpuConvOut = zeroBuf(backend, initState.conv.size() * 2, "m2-convOut");
    MetalBuffer gpuRecOut = zeroBuf(backend, recCount * 4, "m2-recOut");
    MetalBuffer gpuY = zeroBuf(backend, uint64_t{totalRows} * inner * 4, "m2-y");
    MetalBuffer gpuHidden = zeroBuf(backend, uint64_t{totalRows} * inner * 2, "m2-hidden");

    CommandGraph graph;
    ops::Mamba2::addPrefill(graph, gpuPacked, gpuW, {gpuConvIn, gpuRecIn, gpuConvOut, gpuRecOut}, gpuY, rowBegin,
                            tokens, shape);
    ops::Mamba2::addGroupNorm(graph, gpuY, gpuW.norm, gpuHidden, totalRows, SPLASH_RMS_EPSILON_E5, shape);
    runGraph(backend, graph);

    // Conv history must match bit-for-bit.
    require(std::memcmp(gpuConvOut.contents(), cpuState.conv.data(), cpuState.conv.size() * 2) == 0,
            "Mamba-2 prefill conv history mismatch for tokens=" + std::to_string(tokens));

    // FP32 recurrent state and gated outputs.
    const auto *gotRec = static_cast<const float *>(gpuRecOut.contents());
    double maxRecErr = 0.0;
    for (uint64_t i = 0; i < recCount; ++i) {
      require(std::isfinite(gotRec[i]), "Mamba-2 prefill recurrent state non-finite");
      maxRecErr = std::max(maxRecErr, std::fabs(double(gotRec[i]) - cpuState.rec[i]));
    }
    require(maxRecErr < 1e-4, "Mamba-2 prefill recurrent state error too large: " + std::to_string(maxRecErr));

    const auto *gotY = static_cast<const float *>(gpuY.contents());
    double maxYErr = 0.0;
    for (uint64_t i = uint64_t{rowBegin} * inner; i < uint64_t{totalRows} * inner; ++i) {
      require(std::isfinite(gotY[i]), "Mamba-2 prefill y non-finite");
      maxYErr = std::max(maxYErr, std::fabs(double(gotY[i]) - cpuY[i]));
    }
    require(maxYErr < 2e-4, "Mamba-2 prefill y error too large: " + std::to_string(maxYErr));

    // Grouped RMSNorm BF16 output.
    const auto *gotHidden = static_cast<const uint16_t *>(gpuHidden.contents());
    for (uint64_t i = uint64_t{rowBegin} * inner; i < uint64_t{totalRows} * inner; ++i) {
      const double got = bf16ToFloat(gotHidden[i]), ref = cpuNorm[i];
      const double tol = std::max(std::fabs(ref) * 0.015625, 2e-3);
      require(std::fabs(got - ref) <= tol,
              "Mamba-2 group norm mismatch at " + std::to_string(i) + ": got " + std::to_string(got) + " ref " +
                  std::to_string(ref));
    }

    // Chunked prefill invariance for tokens == 13 (5 + 8).
    if (tokens == 13U) {
      MetalBuffer midConv = zeroBuf(backend, initState.conv.size() * 2, "m2-midConv");
      MetalBuffer midRec = zeroBuf(backend, recCount * 4, "m2-midRec");
      MetalBuffer splitConv = zeroBuf(backend, initState.conv.size() * 2, "m2-splitConv");
      MetalBuffer splitRec = zeroBuf(backend, recCount * 4, "m2-splitRec");
      MetalBuffer splitY = zeroBuf(backend, uint64_t{totalRows} * inner * 4, "m2-splitY");
      CommandGraph g;
      ops::Mamba2::addPrefill(g, gpuPacked, gpuW, {gpuConvIn, gpuRecIn, midConv, midRec}, splitY, 0, 5, shape);
      ops::Mamba2::addPrefill(g, gpuPacked, gpuW, {midConv, midRec, splitConv, splitRec}, splitY, 5, 8, shape);
      runGraph(backend, g);
      require(std::memcmp(splitConv.contents(), gpuConvOut.contents(), initState.conv.size() * 2) == 0,
              "Mamba-2 chunked prefill conv state diverged");
      const auto *sRec = static_cast<const float *>(splitRec.contents());
      const auto *sY = static_cast<const float *>(splitY.contents());
      for (uint64_t i = 0; i < recCount; ++i)
        require(std::fabs(sRec[i] - gotRec[i]) < 1e-5F, "Mamba-2 chunked prefill recurrent state diverged");
      for (uint64_t i = 0; i < uint64_t{totalRows} * inner; ++i)
        require(std::fabs(sY[i] - gotY[i]) < 1e-5F, "Mamba-2 chunked prefill y diverged");
    }
  }
  std::cout << "PASS Mamba-2 prefill, grouped RMSNorm (eps=1e-5), and chunked invariance\n";
}

// ---- Test 2: Mamba-2 batched decode + pending-path fold + prefix fold -------

void testMamba2DecodeAndFold(MetalBackend &backend) {
  const ops::Mamba2Shape shape{8, 64, 64, 128};
  Random rng(0xDEC0DE55ULL);
  const uint32_t layers = 2, lanes = 3;
  const std::array<CpuMamba2Weights, 2> cpuW{makeMamba2Weights(rng, shape), makeMamba2Weights(rng, shape)};
  const std::array<ops::Mamba2Weights, 2> gpuW{uploadMamba2Weights(backend, cpuW[0]),
                                               uploadMamba2Weights(backend, cpuW[1])};
  const uint32_t convDim = shape.convolutionDimension(), inner = shape.innerSize(), packedW = shape.packedWidth();
  const uint64_t recCount = uint64_t{shape.heads} * shape.headDimension * shape.stateDimension;

  model::GdnStateLayout layout{.layers = layers,
                               .convolutionHistory = SPLASH_GDN_CONVOLUTION_TAPS - 1,
                               .convolutionChannels = convDim,
                               .recurrentGroups = shape.heads,
                               .recurrentRows = shape.headDimension,
                               .recurrentColumns = shape.stateDimension,
                               .format = ops::GdnStateFormat::Float32,
                               .cachedCodes = false};
  const ops::GdnStateStrides strides = layout.strides();
  const uint64_t cellBytes = layout.cellBytes();
  const uint64_t layerTapeBytes = ops::mamba2TapeLayerBytes(shape);
  const uint64_t slotTapeBytes = uint64_t{layers} * layerTapeBytes;

  // Per-lane ping-pong cells (parity 0 -> parity 1 -> parity 0) + tape (2 slots per lane).
  std::array<MetalBuffer, lanes> cellA, cellB;
  std::array<std::array<CpuMamba2State, layers>, lanes> cpuCommitted;
  for (uint32_t l = 0; l < lanes; ++l) {
    cellA[l] = zeroBuf(backend, cellBytes, "m2-cellA");
    cellB[l] = zeroBuf(backend, cellBytes, "m2-cellB");
    auto *base = static_cast<uint8_t *>(cellA[l].contents());
    for (uint32_t ly = 0; ly < layers; ++ly) {
      cpuCommitted[l][ly].conv.resize(3ULL * convDim);
      cpuCommitted[l][ly].rec.resize(recCount);
      auto *cPtr = reinterpret_cast<uint16_t *>(base + uint64_t{ly} * strides.convolutionLayerBytes);
      auto *rPtr = reinterpret_cast<float *>(base + strides.convolutionStateBytes +
                                             uint64_t{ly} * strides.recurrentLayerBytes);
      for (uint64_t i = 0; i < 3ULL * convDim; ++i) {
        cPtr[i] = floatToBf16(rng.scaled(0.35F));
        cpuCommitted[l][ly].conv[i] = cPtr[i];
      }
      for (uint64_t i = 0; i < recCount; ++i) {
        rPtr[i] = rng.scaled(0.25F);
        cpuCommitted[l][ly].rec[i] = rPtr[i];
      }
    }
  }
  MetalBuffer tape = zeroBuf(backend, uint64_t{lanes} * 2 * slotTapeBytes, "m2-tape");

  // Step 1: lane rows = {1, 2, 4}, totalRows = 7, pendingPath = {0, 0, 0}.
  const std::array<SplashLaneRows, lanes> laneRows1{{{0, 1}, {1, 2}, {3, 4}}};
  const uint32_t totalRows1 = 7;
  MetalBuffer gpuLaneRows1 =
      uploadVec(backend, std::vector<SplashLaneRows>(laneRows1.begin(), laneRows1.end()), "m2-lr1");

  std::array<std::array<std::vector<CpuMamba2StepOut>, layers>, lanes> step1Trace;
  std::array<std::vector<uint16_t>, layers> packed1;
  std::array<std::vector<double>, layers> cpuY1;
  for (uint32_t ly = 0; ly < layers; ++ly) {
    packed1[ly].resize(uint64_t{totalRows1} * packedW);
    for (uint16_t &v : packed1[ly]) v = floatToBf16(rng.scaled(0.5F));
    cpuY1[ly].resize(uint64_t{totalRows1} * inner);
    for (uint32_t l = 0; l < lanes; ++l) {
      CpuMamba2State cur = cpuCommitted[l][ly];
      for (uint32_t t = 0; t < laneRows1[l].rows; ++t) {
        const uint32_t row = laneRows1[l].first + t;
        CpuMamba2StepOut s = cpuMamba2Step(cpuW[ly], packed1[ly].data() + uint64_t{row} * packedW, cur);
        std::copy(s.yGated.begin(), s.yGated.end(), cpuY1[ly].begin() + uint64_t{row} * inner);
        step1Trace[l][ly].push_back(std::move(s));
      }
    }
  }

  for (uint32_t ly = 0; ly < layers; ++ly) {
    MetalBuffer gpuPacked = uploadVec(backend, packed1[ly], "m2-d1-packed");
    MetalBuffer gpuY = zeroBuf(backend, uint64_t{totalRows1} * inner * 4, "m2-d1-y");
    std::array<uint64_t, lanes> pendTape{}, stepTape{};
    std::array<uint32_t, lanes> pendPath{0, 0, 0};
    for (uint32_t l = 0; l < lanes; ++l) {
      pendTape[l] = (uint64_t{l} * 2 + 1) * slotTapeBytes;
      stepTape[l] = (uint64_t{l} * 2 + 0) * slotTapeBytes;
    }
    CommandGraph g;
    ops::Mamba2::addDecode(g, gpuPacked, gpuW[ly], cellA, cellB, tape, pendTape, stepTape, pendPath, gpuY,
                           gpuLaneRows1, totalRows1, ly, strides, shape);
    runGraph(backend, g);
    const auto *gotY = static_cast<const float *>(gpuY.contents());
    double maxErr = 0.0;
    uint64_t maxIdx = 0;
    for (uint64_t i = 0; i < uint64_t{totalRows1} * inner; ++i) {
      const double e = std::fabs(double(gotY[i]) - cpuY1[ly][i]);
      if (e > maxErr) { maxErr = e; maxIdx = i; }
    }
    require(maxErr < 2e-4, "Mamba-2 decode step 1 y error: " + std::to_string(maxErr) + " at ly=" + std::to_string(ly) +
                               " row=" + std::to_string(maxIdx / inner) + " col=" + std::to_string(maxIdx % inner) +
                               " got=" + std::to_string(gotY[maxIdx]) + " ref=" + std::to_string(cpuY1[ly][maxIdx]));
  }

  // Verify Mamba2::addFold on lane 2 for rows = 1, 2, 3 across both layers.
  for (const uint32_t foldRows : {1U, 2U, 3U}) {
    MetalBuffer folded = zeroBuf(backend, cellBytes, "m2-folded");
    CommandGraph g;
    ops::Mamba2::addFold(g, cellB[2], tape, folded, (uint64_t{2} * 2 + 0) * slotTapeBytes, foldRows, layers, strides,
                         shape);
    runGraph(backend, g);
    const auto *fBase = static_cast<const uint8_t *>(folded.contents());
    for (uint32_t ly = 0; ly < layers; ++ly) {
      CpuMamba2State expected = cpuCommitted[2][ly];
      for (uint32_t r = 0; r < foldRows; ++r) cpuMamba2Fold(shape, step1Trace[2][ly][r], expected);
      const auto *gotConv = fBase + uint64_t{ly} * strides.convolutionLayerBytes;
      require(std::memcmp(gotConv, expected.conv.data(), expected.conv.size() * 2) == 0,
              "Mamba-2 fold conv mismatch for rows=" + std::to_string(foldRows));
      const auto *gotRec = reinterpret_cast<const float *>(fBase + strides.convolutionStateBytes +
                                                           uint64_t{ly} * strides.recurrentLayerBytes);
      double maxErr = 0.0;
      for (uint64_t i = 0; i < recCount; ++i)
        maxErr = std::max(maxErr, std::fabs(double(gotRec[i]) - expected.rec[i]));
      require(maxErr < 1e-4, "Mamba-2 fold recurrent state error: " + std::to_string(maxErr));
    }
  }

  // Step 2: fold pending masks {0b1, 0b11, 0b101} (single, contiguous, non-contiguous) into cellA and decode 1 row/lane.
  const std::array<uint32_t, lanes> pendPath2{0b1u, 0b11u, 0b101u};
  const std::array<SplashLaneRows, lanes> laneRows2{{{0, 1}, {1, 1}, {2, 1}}};
  const uint32_t totalRows2 = 3;
  MetalBuffer gpuLaneRows2 =
      uploadVec(backend, std::vector<SplashLaneRows>(laneRows2.begin(), laneRows2.end()), "m2-lr2");

  for (uint32_t ly = 0; ly < layers; ++ly) {
    std::vector<uint16_t> packed2(uint64_t{totalRows2} * packedW);
    for (uint16_t &v : packed2) v = floatToBf16(rng.scaled(0.5F));
    std::vector<double> cpuY2(uint64_t{totalRows2} * inner);
    for (uint32_t l = 0; l < lanes; ++l) {
      uint32_t mask = pendPath2[l];
      while (mask) {
        const uint32_t k = static_cast<uint32_t>(__builtin_ctz(mask));
        mask &= mask - 1u;
        cpuMamba2Fold(shape, step1Trace[l][ly][k], cpuCommitted[l][ly]);
      }
      CpuMamba2State cur = cpuCommitted[l][ly];
      CpuMamba2StepOut s = cpuMamba2Step(cpuW[ly], packed2.data() + uint64_t{l} * packedW, cur);
      std::copy(s.yGated.begin(), s.yGated.end(), cpuY2.begin() + uint64_t{l} * inner);
    }

    MetalBuffer gpuPacked = uploadVec(backend, packed2, "m2-d2-packed");
    MetalBuffer gpuY = zeroBuf(backend, uint64_t{totalRows2} * inner * 4, "m2-d2-y");
    std::array<uint64_t, lanes> pendTape{}, stepTape{};
    for (uint32_t l = 0; l < lanes; ++l) {
      pendTape[l] = (uint64_t{l} * 2 + 0) * slotTapeBytes;
      stepTape[l] = (uint64_t{l} * 2 + 1) * slotTapeBytes;
    }
    CommandGraph g;
    ops::Mamba2::addDecode(g, gpuPacked, gpuW[ly], cellB, cellA, tape, pendTape, stepTape, pendPath2, gpuY,
                           gpuLaneRows2, totalRows2, ly, strides, shape);
    runGraph(backend, g);

    // Check committed cellA after pending fold and step-2 y outputs.
    for (uint32_t l = 0; l < lanes; ++l) {
      const auto *base = static_cast<const uint8_t *>(cellA[l].contents());
      require(std::memcmp(base + uint64_t{ly} * strides.convolutionLayerBytes, cpuCommitted[l][ly].conv.data(),
                          cpuCommitted[l][ly].conv.size() * 2) == 0,
              "Mamba-2 decode step 2 committed conv mismatch on lane " + std::to_string(l));
      const auto *gotRec = reinterpret_cast<const float *>(base + strides.convolutionStateBytes +
                                                           uint64_t{ly} * strides.recurrentLayerBytes);
      double maxRecErr = 0.0;
      for (uint64_t i = 0; i < recCount; ++i)
        maxRecErr = std::max(maxRecErr, std::fabs(double(gotRec[i]) - cpuCommitted[l][ly].rec[i]));
      require(maxRecErr < 1e-4, "Mamba-2 decode step 2 committed state error: " + std::to_string(maxRecErr));
    }
    const auto *gotY = static_cast<const float *>(gpuY.contents());
    double maxYErr = 0.0;
    for (uint64_t i = 0; i < uint64_t{totalRows2} * inner; ++i)
      maxYErr = std::max(maxYErr, std::fabs(double(gotY[i]) - cpuY2[i]));
    require(maxYErr < 2e-4, "Mamba-2 decode step 2 y error: " + std::to_string(maxYErr));
  }
  std::cout << "PASS Mamba-2 batched decode, pending-path tape fold, and prefix-cache fold\n";
}

// ---- Test 3: Ungated ReLU^2 MoE (128 experts, top-6 biased sigmoid) ---------

void testUngatedRelu2Moe(MetalBackend &backend) {
  // Non-256-aligned hiddenSize (384 = 256 + 128) tests tail guards in moe_gather_rows / moe_combine,
  // while 128 experts + top-6 biased sigmoid + scale 2.5 matches Cascade-3's exact routing kernel.
  const ops::MoeShape shape{.hiddenSize = 384,
                            .experts = 128,
                            .expertsPerToken = 6,
                            .expertIntermediateSize = 192,
                            .router = ops::MoeRouter::SigmoidNormalized,
                            .sharedSlices = 0,
                            .sharedGate = false,
                            .selectionBias = true,
                            .routedScale = 2.5F,
                            .ungatedRelu2 = true};
  require(shape.valid(), "ungated ReLU^2 MoE shape must be valid");

  moe_fixture::Tensor router = moe_fixture::floating(backend, shape.experts, shape.hiddenSize, 0.25F);
  moe_fixture::Tensor up = moe_fixture::quantized(backend, gguf_reference::Fmt(GGUF_FMT_Q80),
                                                  shape.experts * shape.expertIntermediateSize, shape.hiddenSize);
  moe_fixture::Tensor down = moe_fixture::quantized(backend, gguf_reference::Fmt(GGUF_FMT_Q80),
                                                    shape.experts * shape.hiddenSize, shape.expertIntermediateSize);
  std::vector<float> bias(shape.experts);
  Random rng(0x30E128ULL);
  for (float &b : bias) b = rng.scaled(0.3F);
  std::vector<float> scales(3ULL * shape.experts, 1.0F);
  std::vector<uint32_t> slotTable(shape.experts);
  std::iota(slotTable.begin(), slotTable.end(), 0u);

  ops::BlockMoeWeights weights;
  weights.router = router.segment;
  weights.up.routed = up.segment;
  weights.down.routed = down.segment;
  weights.selectionBias = uploadVec(backend, bias, "moe-bias");
  weights.expertScales = uploadVec(backend, scales, "moe-scales");
  weights.slotTable = uploadVec(backend, slotTable, "moe-slots");
  weights.slots = shape.experts;
  weights.chunks = ops::residentExpertChunks(weights);

  const ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);
  for (const auto &[stepKind, rows] : {std::pair{ops::StepKind::Decode, 1U}, std::pair{ops::StepKind::Decode, 4U},
                                       std::pair{ops::StepKind::Prefill, 9U}}) {
    const ops::MoePlan plan = plans.moe(shape, ops::QuantizedSegment::kFloat32, rows, stepKind);
    const std::vector<float> inputVals = moe_fixture::activations(uint64_t{rows} * shape.hiddenSize);
    const std::vector<float> residualVals = moe_fixture::activations(uint64_t{rows} * shape.hiddenSize);

    // Exact FP64 CPU reference matching NemotronHTopkRouter + NemotronHMOE.
    std::vector<double> cpuOut(uint64_t{rows} * shape.hiddenSize, 0.0);
    for (uint32_t r = 0; r < rows; ++r) {
      std::vector<double> scores(shape.experts), biased(shape.experts);
      for (uint32_t e = 0; e < shape.experts; ++e) {
        double logit = 0.0;
        for (uint32_t k = 0; k < shape.hiddenSize; ++k)
          logit += double(inputVals[uint64_t{r} * shape.hiddenSize + k]) * double(router.row(e)[k]);
        scores[e] = sigmoid(logit);
        biased[e] = scores[e] + double(bias[e]);
      }
      std::vector<uint32_t> order(shape.experts);
      std::iota(order.begin(), order.end(), 0u);
      std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return biased[a] > biased[b]; });
      double sumW = 0.0;
      for (uint32_t k = 0; k < shape.expertsPerToken; ++k) sumW += scores[order[k]];
      for (uint32_t h = 0; h < shape.hiddenSize; ++h)
        cpuOut[uint64_t{r} * shape.hiddenSize + h] = residualVals[uint64_t{r} * shape.hiddenSize + h];
      for (uint32_t k = 0; k < shape.expertsPerToken; ++k) {
        const uint32_t e = order[k];
        const double w = scores[e] / (sumW + 1e-20) * double(shape.routedScale);
        std::vector<double> inter(shape.expertIntermediateSize);
        for (uint32_t i = 0; i < shape.expertIntermediateSize; ++i) {
          double acc = 0.0;
          const float *uRow = up.row(uint64_t{e} * shape.expertIntermediateSize + i);
          for (uint32_t c = 0; c < shape.hiddenSize; ++c)
            acc += double(inputVals[uint64_t{r} * shape.hiddenSize + c]) * double(uRow[c]);
          const double act = std::max(bf16Round(acc), 0.0);
          inter[i] = bf16Round(act * act);
        }
        for (uint32_t h = 0; h < shape.hiddenSize; ++h) {
          double acc = 0.0;
          const float *dRow = down.row(uint64_t{e} * shape.hiddenSize + h);
          for (uint32_t i = 0; i < shape.expertIntermediateSize; ++i) acc += inter[i] * double(dRow[i]);
          cpuOut[uint64_t{r} * shape.hiddenSize + h] += w * bf16Round(acc);
        }
      }
    }

    const ops::MoeWorkspace ws = plan.workspace();
    ops::MoeScratch scratch;
    for (const ops::MoeScratchField &field : ops::kMoeScratchFields)
      if (const uint64_t bytes = ws.*(field.bytes)) scratch.*(field.buffer) = zeroBuf(backend, bytes, field.name);

    MetalBuffer gpuIn = moe_fixture::bfloatBuffer(backend, inputVals, "moe-in");
    MetalBuffer gpuRes = moe_fixture::bfloatBuffer(backend, residualVals, "moe-res");
    MetalBuffer gpuOut = zeroBuf(backend, uint64_t{rows} * shape.hiddenSize * 2, "moe-out");

    ops::MoeBuffers buffers{.input = gpuIn, .residual = gpuRes, .output = gpuOut, .scratch = scratch};
    CommandGraph g;
    ops::MoE::addRouting(g, buffers, weights, plan);
    ops::MoE::addRouted(g, buffers, weights, plan);
    runGraph(backend, g);

    const auto *got = static_cast<const uint16_t *>(gpuOut.contents());
    double maxAbs = 0.0, maxRef = 0.0;
    uint64_t worstI = 0;
    for (uint64_t i = 0; i < uint64_t{rows} * shape.hiddenSize; ++i) {
      const double gVal = bf16ToFloat(got[i]), rVal = cpuOut[i];
      require(std::isfinite(gVal), "ungated ReLU^2 MoE output non-finite");
      maxRef = std::max(maxRef, std::fabs(rVal));
      if (std::fabs(gVal - rVal) > maxAbs) { maxAbs = std::fabs(gVal - rVal); worstI = i; }
    }
    const double relToScale = maxAbs / std::max(maxRef, 1.0);
    require(relToScale < 0.02,
            "ungated ReLU^2 MoE mismatch for rows=" + std::to_string(rows) +
                " relToScale=" + std::to_string(relToScale) + " at " + std::to_string(worstI));
  }

  // Test standalone MoE::addReluSquared at Cascade-3's shared-expert intermediate width (3712).
  const uint64_t count = 5ULL * 3712;
  std::vector<uint16_t> vals(count);
  for (uint64_t i = 0; i < count; ++i) vals[i] = floatToBf16(rng.scaled(3.0F));
  MetalBuffer gpuVals = uploadVec(backend, vals, "relu2-vals");
  CommandGraph g;
  ops::MoE::addReluSquared(g, gpuVals, count);
  runGraph(backend, g);
  const auto *gotVals = static_cast<const uint16_t *>(gpuVals.contents());
  for (uint64_t i = 0; i < count; ++i) {
    const float x = std::max(bf16ToFloat(vals[i]), 0.0F);
    require(gotVals[i] == floatToBf16(x * x), "MoE::addReluSquared bit mismatch at " + std::to_string(i));
  }
  std::cout << "PASS ungated ReLU^2 MoE (128 experts, top-6 biased sigmoid x2.5) and addReluSquared\n";
}

// ---- Test 4: NoPE unnormed 32Q/2KV/128D Attention + eps=1e-5 RMSNorm --------

void testNopeAttentionAndE5Norm(MetalBackend &backend) {
  // RMSNorm with SPLASH_RMS_EPSILON_E5 (1e-5) on Cascade-3's hiddenSize = 2688
  // across both staged (rows=1) and streaming (rows=17) paths.
  Random rng(0xE5002688ULL);
  const uint32_t width = 2688;
  std::vector<float> normW(width);
  for (float &v : normW) v = 0.7F + rng.scaled(0.3F);
  ops::NormWeights gpuNormW{uploadVec(backend, normW, "norm-e5-w"), true};

  for (const uint32_t rows : {1U, 17U}) {
    // Small magnitude (~2e-3) so 1e-5 vs 1e-6 changes inverse RMS by >1.7x.
    std::vector<uint16_t> in(uint64_t{rows} * width);
    for (uint16_t &v : in) v = floatToBf16(rng.scaled(0.002F));
    MetalBuffer gpuIn = uploadVec(backend, in, "norm-e5-in");
    MetalBuffer gpuOut = zeroBuf(backend, in.size() * 2, "norm-e5-out");
    CommandGraph g;
    ops::Normalization::addRms(g, gpuIn, gpuNormW, gpuOut, width, rows, {}, ops::LinearInput::Plain,
                               SPLASH_RMS_EPSILON_E5);
    runGraph(backend, g);
    const auto *got = static_cast<const uint16_t *>(gpuOut.contents());
    for (uint32_t r = 0; r < rows; ++r) {
      double sumSq = 0.0;
      for (uint32_t c = 0; c < width; ++c) {
        const double x = bf16ToFloat(in[uint64_t{r} * width + c]);
        sumSq += x * x;
      }
      const double invE5 = 1.0 / std::sqrt(sumSq / double(width) + double(SPLASH_RMS_EPSILON_E5));
      for (uint32_t c = 0; c < width; ++c) {
        const double ref = bf16ToFloat(in[uint64_t{r} * width + c]) * invE5 * double(normW[c]);
        const double gVal = bf16ToFloat(got[uint64_t{r} * width + c]);
        const double tol = std::max(std::fabs(ref) * 0.015625, 2e-5);
        require(std::fabs(gVal - ref) <= tol, "RMSNorm e5 mismatch");
      }
    }
  }

  // NoPE unnormed 32Q/2KV/128D PagedAttention (BF16 and INT8 KV).
  constexpr uint32_t qHeads = 32, kvHeads = 2, headDim = 128, group = qHeads / kvHeads;
  constexpr uint32_t packedStride = (qHeads + 2 * kvHeads) * headDim;
  constexpr uint32_t tokens = 19;
  const ops::AttentionVariant variant{.rotated = false, .windowTokens = 0};
  const ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);

  for (const kv::Format fmt : {kv::Format::BFloat16, kv::Format::Int8}) {
    const kv::Layout layout{.attentionLayers = 1, .kvHeads = kvHeads, .headDimension = headDim, .format = fmt};
    const uint32_t pagesPerSeq = (tokens + kv::kPageTokens - 1) / kv::kPageTokens;
    test::HostKvExtents extents(backend, layout, std::max<uint32_t>(pagesPerSeq, 4), 1);

    std::vector<uint16_t> packed(uint64_t{tokens} * packedStride);
    for (uint16_t &v : packed) v = floatToBf16(rng.scaled(0.5F));

    constexpr uint32_t chunkStride = 32;
    MetalBuffer gpuPacked = uploadVec(backend, packed, "attn-packed");
    MetalBuffer gpuQueries = zeroBuf(backend, uint64_t{chunkStride} * qHeads * headDim * 2, "attn-q");
    MetalBuffer gpuOut = zeroBuf(backend, uint64_t{tokens} * qHeads * headDim * 2, "attn-out");

    std::vector<uint32_t> pageIds(pagesPerSeq);
    std::iota(pageIds.begin(), pageIds.end(), 0u);
    MetalBuffer gpuPageTable = zeroBuf(backend, uint64_t{pagesPerSeq} * sizeof(SplashKvPage), "attn-pt");
    extents.writeTable(pageIds, gpuPageTable);
    SplashLaneRows lr{0, tokens};
    MetalBuffer gpuLayout = uploadVec(backend, std::vector<SplashLaneRows>{lr}, "attn-lr");

    const kv::ChunkedPrefillParams chunk = ops::PagedAttention::chunkParams(0, tokens, chunkStride, pagesPerSeq);
    const ops::AttentionRows rows{gpuLayout, tokens};
    const ops::AttentionHistory history{extents.layer(0), gpuPageTable};
    const ops::AttentionWorkspace ws = ops::PagedAttention::workspace(ops::kAttentionSequenceSplits, qHeads, layout);
    const ops::AttentionPlan plan = plans.attention({&chunk, 1}, qHeads, layout, ws, variant);
    MetalBuffer partials = zeroBuf(backend, ws.partialsBytes, "attn-partials");
    MetalBuffer stats = zeroBuf(backend, ws.statisticsBytes, "attn-stats");

    CommandGraph g;
    ops::PagedAttention::addProjection(g, gpuPacked, {}, {}, {}, {}, gpuQueries, extents.layer(0), {&gpuPageTable, 1},
                                       {&chunk, 1}, rows, qHeads, layout, variant);
    ops::PagedAttention::addAttention(g, plan, gpuQueries, partials, stats, {&chunk, 1}, {&history, 1}, rows,
                                      {.packed = gpuPacked, .hidden = gpuOut});
    runGraph(backend, g);

    // Exact FP64 causal GQA reference (NoPE, no Q/K norm, no gate).
    const double scale = 1.0 / std::sqrt(double(headDim));
    const auto *gotOut = static_cast<const uint16_t *>(gpuOut.contents());
    double maxErr = 0.0;
    for (uint32_t t = 0; t < tokens; ++t) {
      for (uint32_t qh = 0; qh < qHeads; ++qh) {
        const uint32_t kh = qh / group;
        const uint16_t *q = packed.data() + uint64_t{t} * packedStride + uint64_t{qh} * headDim;
        std::vector<double> logits(t + 1);
        double maxL = -std::numeric_limits<double>::infinity();
        for (uint32_t s = 0; s <= t; ++s) {
          const uint16_t *k = packed.data() + uint64_t{s} * packedStride + uint64_t{qHeads + kh} * headDim;
          double dot = 0.0;
          for (uint32_t d = 0; d < headDim; ++d) dot += double(bf16ToFloat(q[d])) * double(bf16ToFloat(k[d]));
          logits[s] = dot * scale;
          maxL = std::max(maxL, logits[s]);
        }
        double denom = 0.0;
        for (double &l : logits) {
          l = std::exp(l - maxL);
          denom += l;
        }
        for (uint32_t d = 0; d < headDim; ++d) {
          double acc = 0.0;
          for (uint32_t s = 0; s <= t; ++s) {
            const uint16_t *v = packed.data() + uint64_t{s} * packedStride + uint64_t{qHeads + kvHeads + kh} * headDim;
            acc += (logits[s] / denom) * double(bf16ToFloat(v[d]));
          }
          const double gVal = bf16ToFloat(gotOut[(uint64_t{t} * qHeads + qh) * headDim + d]);
          require(std::isfinite(gVal), "NoPE 32Q/2KV attention output non-finite");
          maxErr = std::max(maxErr, std::fabs(gVal - acc));
        }
      }
    }
    const double tol = fmt == kv::Format::BFloat16 ? 0.015 : 0.04;
    require(maxErr < tol, "NoPE 32Q/2KV attention error too large (" + std::string(kv::formatName(fmt)) +
                              "): " + std::to_string(maxErr));
  }
  std::cout << "PASS NoPE unnormed 32Q/2KV/128D PagedAttention (BF16+INT8) and eps=1e-5 RMSNorm\n";
}

// ---- Test 5: Synthetic 3-layer ("ME*") NemotronHTarget + draftless Runtime --

std::vector<uint8_t> toBf16Bytes(const std::vector<float> &vals) {
  std::vector<uint8_t> out(vals.size() * 2);
  for (size_t i = 0; i < vals.size(); ++i) {
    const uint16_t bits = floatToBf16(vals[i]);
    std::memcpy(out.data() + 2 * i, &bits, 2);
  }
  return out;
}

std::vector<uint8_t> toF32Bytes(const std::vector<float> &vals) {
  std::vector<uint8_t> out(vals.size() * 4);
  std::memcpy(out.data(), vals.data(), out.size());
  return out;
}

// An MLX affine quantization of `vals` (rows of `cols`) in `bits` bits and
// groups of 64, as mlx.core.quantize writes it: each row's codes a
// little-endian bit string packed into U32 words, and per group a bf16 scale
// and bias (its minimum), value = code * scale + bias in fp32. `vals` becomes
// the values the tensors hold, which the CPU reference then multiplies by.
struct MlxAffine final {
  std::vector<uint8_t> codes, scales, biases;
};
MlxAffine quantizeMlxAffine(std::vector<float> &vals, uint64_t cols, uint32_t bits) {
  constexpr uint64_t group = 64;
  const uint64_t rows = vals.size() / cols, groups = cols / group, levels = (uint64_t{1} << bits) - 1;
  MlxAffine out{std::vector<uint8_t>(rows * cols * bits / 8), {}, {}};
  for (uint64_t r = 0; r < rows; ++r)
    for (uint64_t g = 0; g < groups; ++g) {
      float *v = vals.data() + r * cols + g * group;
      const auto [lo, hi] = std::minmax_element(v, v + group);
      const uint16_t scale = floatToBf16(std::max(*hi - *lo, 1e-6F) / float(levels)), bias = floatToBf16(*lo);
      const float s = bf16ToFloat(scale), z = bf16ToFloat(bias);
      out.scales.insert(out.scales.end(), {uint8_t(scale), uint8_t(scale >> 8)});
      out.biases.insert(out.biases.end(), {uint8_t(bias), uint8_t(bias >> 8)});
      for (uint64_t i = 0; i < group; ++i) {
        const auto code = uint32_t(std::clamp(std::nearbyint((v[i] - z) / s), 0.0F, float(levels)));
        v[i] = std::fma(float(code), s, z);
        const uint64_t at = (r * cols + g * group + i) * bits;
        for (uint32_t b = 0; b < bits; ++b)
          if (code >> b & 1u) out.codes[(at + b) / 8] |= uint8_t(1u << ((at + b) % 8));
      }
    }
  return out;
}

std::vector<double> matvec(const std::vector<float> &w, const std::vector<double> &x, uint32_t rows, uint32_t cols) {
  std::vector<double> y(rows, 0.0);
  for (uint32_t r = 0; r < rows; ++r) {
    double acc = 0.0;
    const float *row = w.data() + uint64_t{r} * cols;
    for (uint32_t c = 0; c < cols; ++c) acc += double(row[c]) * x[c];
    y[r] = acc;
  }
  return y;
}

std::vector<double> rmsNorm(const std::vector<double> &x, const std::vector<float> &w, double eps) {
  double sumSq = 0.0;
  for (double v : x) sumSq += v * v;
  const double inv = 1.0 / std::sqrt(sumSq / double(x.size()) + eps);
  std::vector<double> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inv * double(w[i]);
  return out;
}

// The MLX bits of a mixed-precision conversion's modules, as oMLX's oQ4 of
// NVIDIA-Nemotron-3.5-Lightning-30B-A3B mixes them (its config.json's
// quantization: 4-bit affine in groups of 64, routed experts included, with
// 5-, 6- and 8-bit overrides), so that the fused attention input holds 4-bit
// queries beside 5-bit keys and values, as its layers 5 and 12 do.
struct MixedBits final {
  uint32_t embeddings = 8, inProj = 6, outProj = 5, experts = 4, sharedUp = 8, sharedDown = 6;
  uint32_t q = 4, k = 5, v = 5, o = 5, head = 8;
};

// A MoE block's weights, its experts' and its shared expert's, and its exact
// FP64 output of one normed row (without its residual), with how far the last
// chosen expert's biased score lies above the next one's.
struct CpuMoeWeights final {
  std::vector<float> gate, bias;
  std::vector<std::vector<float>> up, down;
  std::vector<float> sharedUp, sharedDown;
};
struct CpuMoeOut final {
  std::vector<double> row;
  double margin = 0.0;
};
CpuMoeOut cpuMoe(const model::NemotronHLayout &layout, const CpuMoeWeights &w, const std::vector<double> &n) {
  const uint32_t H = layout.hiddenSize, E = layout.experts, EI = layout.expertIntermediateSize,
                 SI = layout.intermediateSize, K = layout.expertsPerToken;
  const auto expert = [&](const std::vector<float> &up, const std::vector<float> &down, uint32_t width) {
    std::vector<double> inter = matvec(up, n, width, H);
    for (double &v : inter) {
      const double r = std::max(v, 0.0);
      v = r * r;
    }
    return matvec(down, inter, H, width);
  };
  CpuMoeOut out{expert(w.sharedUp, w.sharedDown, SI)};
  const std::vector<double> logits = matvec(w.gate, n, E, H);
  std::vector<double> scores(E), biased(E);
  for (uint32_t e = 0; e < E; ++e) {
    scores[e] = sigmoid(logits[e]);
    biased[e] = scores[e] + double(w.bias[e]);
  }
  std::vector<uint32_t> order(E);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return biased[a] > biased[b]; });
  out.margin = biased[order[K - 1]] - biased[order[K]];
  double sum = 0.0;
  for (uint32_t k = 0; k < K; ++k) sum += scores[order[k]];
  for (uint32_t k = 0; k < K; ++k) {
    const double weight = scores[order[k]] / (sum + 1e-20) * double(layout.expertRoutedScale);
    const std::vector<double> row = expert(w.up[order[k]], w.down[order[k]], EI);
    for (uint32_t h = 0; h < H; ++h) out.row[h] += weight * row[h];
  }
  return out;
}

// The synthetic model with an MTP head, for testMtpHead: its checkpoint's
// directory, the head's weights, and the target's FP64 reference.
struct MtpFixture final {
  // The target's logits, final-normed hidden row and routing margin at each
  // position of `tokens`; with `leaks`, its Mamba-2 state takes besides, after
  // position p, the rows of tokens leaks[p], as a broken rollback would.
  struct Forward final {
    std::vector<std::vector<double>> logits, hidden;
    std::vector<double> margins;
  };
  using Leaks = std::map<size_t, std::vector<uint32_t>>;

  model::NemotronHLayout layout;
  std::filesystem::path root;
  std::function<Forward(std::span<const uint32_t> tokens, const Leaks &leaks)> forward;
  std::vector<float> embeddings, vocabulary;
  std::vector<float> fusion, embeddingNorm, hiddenNorm, attentionNorm, query, key, value, output, moeNorm, finalNorm;
  CpuMoeWeights moe;
  std::string name;
};
void testMtpHead(MetalBackend *backend, const MtpFixture &fixture);

// Whether the synthetic model holds an MTP head: none, or one that
// testMtpHead checks.
enum class Mtp : uint8_t { None, Head };

// The token the synthetic target with an MTP head mostly selects after `v`:
// one cycle through the whole vocabulary, so that a decode repeats nothing its
// lookup index could match before its head's chain.
constexpr uint32_t nextToken(uint32_t v, uint32_t vocabulary) { return (5 * v + 3) % vocabulary; }
// The fixture's scales, chosen by its references (checkMtpReferences): the
// target's margins are wide, the head errs on some drafts at either depth, and
// its attention weighs enough that a wrong context row shows.
constexpr float kMtpLayerScale = 0.2F, kMtpVocabularyScale = 0.35F, kMtpFusionNoise = 0.3F,
                kMtpAttentionScale = 0.15F;

// Without a device only an MTP head's references run, on the CPU.
void testSyntheticEndToEndRuntime(MetalBackend *device, std::optional<MixedBits> mlx = std::nullopt,
                                  Mtp mtp = Mtp::None) {
  // Small 3-layer ("ME*") Nemotron-H model exercising every mixer type, HF
  // safetensors planning (BF16 A_log, per-expert experts.{e}.{up,down}_proj,
  // F32 e_score_correction_bias), NemotronHTarget, and draftless Runtime!
  // With `mlx`, an MLX mixed-precision conversion of it instead: stacked
  // switch_mlp.fc1/fc2 experts, [conv, 4, 1] conv1d, and each projection,
  // the token table and the head affine-quantized in the bits `mlx` gives,
  // the experts 1856 inputs wide (29 groups, as the release's are).
  model::NemotronHLayout layout;
  layout.layers = 3;
  layout.layerPattern = "ME*";
  layout.attentionLayerMask = model::nemotronPatternMask(layout.layerPattern, '*');
  layout.recurrentLayerMask = model::nemotronPatternMask(layout.layerPattern, 'M');
  layout.unrotatedLayers = 1u;
  layout.hiddenSize = 256;
  layout.vocabularySize = 512;
  layout.intermediateSize = 256;
  layout.experts = 16;
  layout.expertsPerToken = 6;
  layout.expertIntermediateSize = mlx ? 1856 : 128;
  layout.nativeContextTokens = 4096;
  model::requireNemotronHLayout(layout);

  const uint32_t H = layout.hiddenSize, V = layout.vocabularySize;
  const uint32_t E = layout.experts, EI = layout.expertIntermediateSize, SI = layout.intermediateSize;
  const ops::Mamba2Shape mShape = layout.mamba2Shape();
  const uint32_t packedM = mShape.packedWidth(), convDim = mShape.convolutionDimension(), inner = mShape.innerSize();
  const uint32_t qDim = layout.attentionWidth, kvDim = layout.attentionKvHeads * layout.attentionHeadDimension;

  Random rng(0x5EED330BULL);
  const auto makeBf16Vec = [&](uint64_t n, float scale) {
    std::vector<float> v(n);
    for (float &x : v) x = bf16ToFloat(floatToBf16(rng.scaled(scale)));
    return v;
  };
  const auto makePosBf16Vec = [&](uint64_t n, float center, float spread) {
    std::vector<float> v(n);
    for (float &x : v) x = bf16ToFloat(floatToBf16(center + rng.scaled(spread)));
    return v;
  };

  // Generate all weights (exact BF16 quantized values so CPU & GPU see identical weights).
  // Those an MLX conversion quantizes are not const: they become the values
  // its tensors hold.
  auto emb = makeBf16Vec(uint64_t{V} * H, 0.3F);
  const auto norm0 = makePosBf16Vec(H, 0.9F, 0.2F);
  auto inProj = makeBf16Vec(uint64_t{packedM} * H, 0.08F);
  const auto convW = makeBf16Vec(uint64_t{convDim} * 4, 0.2F);
  const auto convB = makeBf16Vec(convDim, 0.1F);
  const auto aLog = makeBf16Vec(mShape.heads, 0.8F);
  const auto dtBias = makePosBf16Vec(mShape.heads, -1.2F, 0.5F);
  const auto dParam = makePosBf16Vec(mShape.heads, 0.6F, 0.2F);
  const auto mNorm = makePosBf16Vec(inner, 0.9F, 0.2F);
  auto outProj = makeBf16Vec(uint64_t{H} * inner, 0.04F);

  const auto norm1 = makePosBf16Vec(H, 0.9F, 0.2F);
  const auto gateW = makeBf16Vec(uint64_t{E} * H, 0.15F);
  std::vector<float> gateBias(E);
  for (float &b : gateBias) b = rng.scaled(0.25F);
  std::vector<std::vector<float>> expUp(E), expDown(E);
  for (uint32_t e = 0; e < E; ++e) {
    expUp[e] = makeBf16Vec(uint64_t{EI} * H, 0.08F);
    expDown[e] = makeBf16Vec(uint64_t{H} * EI, 0.08F);
  }
  auto shUp = makeBf16Vec(uint64_t{SI} * H, 0.08F);
  auto shDown = makeBf16Vec(uint64_t{H} * SI, 0.08F);

  const auto norm2 = makePosBf16Vec(H, 0.9F, 0.2F);
  auto qProj = makeBf16Vec(uint64_t{qDim} * H, 0.08F);
  auto kProj = makeBf16Vec(uint64_t{kvDim} * H, 0.08F);
  auto vProj = makeBf16Vec(uint64_t{kvDim} * H, 0.08F);
  auto oProj = makeBf16Vec(uint64_t{H} * qDim, 0.04F);

  const auto normF = makePosBf16Vec(H, 0.95F, 0.15F);
  auto lmHead = makeBf16Vec(uint64_t{V} * H, 0.12F);

  // With an MTP head, a target the head can follow: its vocabulary head holds
  // token v's embedding in the row of the token after v (kNextToken), and its
  // layers add little enough to v's embedding that it mostly selects that
  // one. The random model's own tokens no head could draft.
  if (mtp == Mtp::Head) {
    const auto scale = [](std::vector<float> &values, float by) {
      for (float &x : values) x = bf16ToFloat(floatToBf16(x * by));
    };
    scale(outProj, kMtpLayerScale);
    for (std::vector<float> &expert : expDown) scale(expert, kMtpLayerScale);
    scale(shDown, kMtpLayerScale);
    scale(oProj, kMtpLayerScale);
    for (uint32_t v = 0; v < V; ++v)
      for (uint32_t h = 0; h < H; ++h) {
        float &x = lmHead[uint64_t{nextToken(v, V)} * H + h];
        x = bf16ToFloat(floatToBf16(kMtpVocabularyScale * emb[uint64_t{v} * H + h] + 0.05F * x));
      }
  }

  // Build synthetic HF safetensors checkpoint (matching real Cascade-3 dtypes & names).
  std::vector<test::SyntheticTensor> tensors;
  const auto addBf16 = [&](std::string name, std::vector<uint64_t> shp, const std::vector<float> &vals) {
    tensors.push_back({std::move(name), "BF16", std::move(shp), toBf16Bytes(vals)});
  };
  // A module's weight: BF16, or with `mlx` its affine codes, scales and
  // biases in `bits`, `vals` becoming the values they hold ([experts,] rows,
  // cols as MLX shapes them).
  const auto addModule = [&](const std::string &module, std::vector<uint64_t> shp, std::vector<float> &vals,
                             uint32_t bits) {
    if (!mlx) return addBf16(module + ".weight", std::move(shp), vals);
    const uint64_t cols = shp.back();
    MlxAffine q = quantizeMlxAffine(vals, cols, bits);
    std::vector<uint64_t> words = shp, groups = shp;
    words.back() = cols * bits / 32;
    groups.back() = cols / 64;
    tensors.push_back({module + ".weight", "U32", words, std::move(q.codes)});
    tensors.push_back({module + ".scales", "BF16", groups, std::move(q.scales)});
    tensors.push_back({module + ".biases", "BF16", groups, std::move(q.biases)});
  };
  addModule("backbone.embeddings", {V, H}, emb, mlx ? mlx->embeddings : 0);
  addBf16("backbone.layers.0.norm.weight", {H}, norm0);
  addModule("backbone.layers.0.mixer.in_proj", {packedM, H}, inProj, mlx ? mlx->inProj : 0);
  addBf16("backbone.layers.0.mixer.conv1d.weight",
          mlx ? std::vector<uint64_t>{convDim, 4, 1} : std::vector<uint64_t>{convDim, 1, 4}, convW);
  addBf16("backbone.layers.0.mixer.conv1d.bias", {convDim}, convB);
  addBf16("backbone.layers.0.mixer.A_log", {mShape.heads}, aLog);
  addBf16("backbone.layers.0.mixer.dt_bias", {mShape.heads}, dtBias);
  addBf16("backbone.layers.0.mixer.D", {mShape.heads}, dParam);
  addBf16("backbone.layers.0.mixer.norm.weight", {inner}, mNorm);
  addModule("backbone.layers.0.mixer.out_proj", {H, inner}, outProj, mlx ? mlx->outProj : 0);

  addBf16("backbone.layers.1.norm.weight", {H}, norm1);
  addBf16("backbone.layers.1.mixer.gate.weight", {E, H}, gateW);
  tensors.push_back({"backbone.layers.1.mixer.gate.e_score_correction_bias", "F32", {E}, toF32Bytes(gateBias)});
  const auto addExperts = [&](const std::string &mixer, std::vector<std::vector<float>> &ups,
                              std::vector<std::vector<float>> &downs) {
    if (!mlx) {
      for (uint32_t e = 0; e < E; ++e) {
        addBf16(mixer + "experts." + std::to_string(e) + ".up_proj.weight", {EI, H}, ups[e]);
        addBf16(mixer + "experts." + std::to_string(e) + ".down_proj.weight", {H, EI}, downs[e]);
      }
      return;
    }
    // Stacked [E, rows, cols] as switch_mlp.fc1 (up) and fc2 (down), each
    // expert's values read back from the stack once quantized.
    for (auto [module, experts, rows, cols] :
         {std::tuple{"fc1", &ups, uint64_t{EI}, uint64_t{H}}, std::tuple{"fc2", &downs, uint64_t{H}, uint64_t{EI}}}) {
      std::vector<float> stacked;
      for (const std::vector<float> &expert : *experts) stacked.insert(stacked.end(), expert.begin(), expert.end());
      addModule(mixer + "switch_mlp." + module, {E, rows, cols}, stacked, mlx->experts);
      for (uint32_t e = 0; e < E; ++e)
        std::copy_n(stacked.begin() + int64_t(e * rows * cols), rows * cols, (*experts)[e].begin());
    }
  };
  addExperts("backbone.layers.1.mixer.", expUp, expDown);
  addModule("backbone.layers.1.mixer.shared_experts.up_proj", {SI, H}, shUp, mlx ? mlx->sharedUp : 0);
  addModule("backbone.layers.1.mixer.shared_experts.down_proj", {H, SI}, shDown, mlx ? mlx->sharedDown : 0);

  addBf16("backbone.layers.2.norm.weight", {H}, norm2);
  addModule("backbone.layers.2.mixer.q_proj", {qDim, H}, qProj, mlx ? mlx->q : 0);
  addModule("backbone.layers.2.mixer.k_proj", {kvDim, H}, kProj, mlx ? mlx->k : 0);
  addModule("backbone.layers.2.mixer.v_proj", {kvDim, H}, vProj, mlx ? mlx->v : 0);
  addModule("backbone.layers.2.mixer.o_proj", {H, qDim}, oProj, mlx ? mlx->o : 0);

  addBf16("backbone.norm_f.weight", {H}, normF);
  addModule("lm_head", {V, H}, lmHead, mlx ? mlx->head : 0);

  // The MTP head: its fusion passes the token's normed embedding through, of
  // which the target's vocabulary head tells the token after it, beside
  // random parts of it and of the hidden row, large enough that the head
  // often errs; its blocks are random.
  MtpFixture head;
  if (mtp == Mtp::Head) {
    head.fusion = makeBf16Vec(uint64_t{H} * 2 * H, kMtpFusionNoise);
    for (uint32_t h = 0; h < H; ++h) {
      float &x = head.fusion[uint64_t{h} * 2 * H + h];
      x = bf16ToFloat(floatToBf16(x + 1.0F));
    }
    head.embeddingNorm = makePosBf16Vec(H, 0.9F, 0.2F);
    head.hiddenNorm = makePosBf16Vec(H, 0.9F, 0.2F);
    head.attentionNorm = makePosBf16Vec(H, 0.9F, 0.2F);
    head.query = makeBf16Vec(uint64_t{qDim} * H, 0.16F);
    head.key = makeBf16Vec(uint64_t{kvDim} * H, 0.16F);
    head.value = makeBf16Vec(uint64_t{kvDim} * H, 0.08F);
    head.output = makeBf16Vec(uint64_t{H} * qDim, kMtpAttentionScale);
    head.moeNorm = makePosBf16Vec(H, 0.9F, 0.2F);
    head.moe.gate = makeBf16Vec(uint64_t{E} * H, 0.15F);
    head.moe.bias.resize(E);
    for (float &b : head.moe.bias) b = rng.scaled(0.25F);
    for (uint32_t e = 0; e < E; ++e) {
      head.moe.up.push_back(makeBf16Vec(uint64_t{EI} * H, 0.08F));
      head.moe.down.push_back(makeBf16Vec(uint64_t{H} * EI, mlx ? 0.004F : 0.016F));
    }
    head.moe.sharedUp = makeBf16Vec(uint64_t{SI} * H, 0.08F);
    head.moe.sharedDown = makeBf16Vec(uint64_t{H} * SI, 0.016F);
    head.finalNorm = makePosBf16Vec(H, 0.95F, 0.15F);

    addModule("mtp.layers.0.eh_proj", {H, 2 * H}, head.fusion, mlx ? 4 : 0);
    addBf16("mtp.layers.0.enorm.weight", {H}, head.embeddingNorm);
    addBf16("mtp.layers.0.hnorm.weight", {H}, head.hiddenNorm);
    addBf16("mtp.layers.0.norm.weight", {H}, head.attentionNorm);
    addModule("mtp.layers.0.mixer.q_proj", {qDim, H}, head.query, mlx ? 4 : 0);
    addModule("mtp.layers.0.mixer.k_proj", {kvDim, H}, head.key, mlx ? 4 : 0);
    addModule("mtp.layers.0.mixer.v_proj", {kvDim, H}, head.value, mlx ? 4 : 0);
    addModule("mtp.layers.0.mixer.o_proj", {H, qDim}, head.output, mlx ? 4 : 0);
    addBf16("mtp.layers.1.norm.weight", {H}, head.moeNorm);
    addModule("mtp.layers.1.mixer.gate", {E, H}, head.moe.gate, mlx ? 4 : 0);
    tensors.push_back({"mtp.layers.1.mixer.gate.e_score_correction_bias", "F32", {E}, toF32Bytes(head.moe.bias)});
    addExperts("mtp.layers.1.mixer.", head.moe.up, head.moe.down);
    addModule("mtp.layers.1.mixer.shared_experts.up_proj", {SI, H}, head.moe.sharedUp, mlx ? 4 : 0);
    addModule("mtp.layers.1.mixer.shared_experts.down_proj", {H, SI}, head.moe.sharedDown, mlx ? 4 : 0);
    addBf16("mtp.layers.1.final_layernorm.weight", {H}, head.finalNorm);
  }

  const test::TemporaryDirectory tmp("splash-nemotron-e2e");
  test::writeSyntheticShard(tmp.path() / "target" / "model.safetensors", tensors);

  // Full-model exact FP64 CPU reference over any token sequence, and each
  // position's routing margin: how far its last chosen expert's biased score
  // lies above the next one's (a near tie the GPU's rounding may break the
  // other way, routing that row alone through another expert).
  std::vector<double> routingMargins;
  std::vector<std::vector<double>> finalHidden;
  const CpuMoeWeights targetMoe{gateW, gateBias, expUp, expDown, shUp, shDown};
  const auto cpuForwardSequence = [&](std::span<const uint32_t> tokens,
                                      const MtpFixture::Leaks &leaks = {}) -> std::vector<std::vector<double>> {
    CpuMamba2Weights cpuM;
    cpuM.shape = mShape;
    cpuM.convW = convW;
    cpuM.convB = convB;
    cpuM.a.resize(mShape.heads);
    for (uint32_t i = 0; i < mShape.heads; ++i) cpuM.a[i] = static_cast<float>(-std::exp(double(aLog[i])));
    cpuM.dtBias = dtBias;
    cpuM.d = dParam;
    cpuM.norm = mNorm;

    CpuMamba2State mState;
    mState.conv.assign(3ULL * convDim, 0);
    mState.rec.assign(uint64_t{mShape.heads} * mShape.headDimension * mShape.stateDimension, 0.0);

    const uint32_t T = static_cast<uint32_t>(tokens.size());
    std::vector<std::vector<double>> seq(T, std::vector<double>(H));
    for (uint32_t t = 0; t < T; ++t) {
      const float *row = emb.data() + uint64_t{tokens[t]} * H;
      for (uint32_t h = 0; h < H; ++h) seq[t][h] = row[h];
    }

    // Layer 0: Mamba-2
    const auto mambaStep = [&](const std::vector<double> &row) {
      const std::vector<double> n = rmsNorm(row, norm0, SPLASH_RMS_EPSILON_E5);
      const std::vector<double> proj = matvec(inProj, n, packedM, H);
      std::vector<uint16_t> projBf(packedM);
      for (uint32_t i = 0; i < packedM; ++i) projBf[i] = floatToBf16(static_cast<float>(proj[i]));
      return cpuMamba2Step(cpuM, projBf.data(), mState);
    };
    for (uint32_t t = 0; t < T; ++t) {
      const CpuMamba2StepOut step = mambaStep(seq[t]);
      if (const auto leaked = leaks.find(t); leaked != leaks.end())
        for (const uint32_t token : leaked->second) {
          const float *row = emb.data() + uint64_t{token} * H;
          static_cast<void>(mambaStep(std::vector<double>(row, row + H)));
        }
      const std::vector<double> normed = cpuGroupNorm(step.yGated, mNorm, 1, mShape, SPLASH_RMS_EPSILON_E5);
      const std::vector<double> out = matvec(outProj, normed, H, inner);
      for (uint32_t h = 0; h < H; ++h) seq[t][h] += out[h];
    }

    // Layer 1: Ungated ReLU^2 MoE + Shared Expert
    routingMargins.assign(T, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
      const CpuMoeOut out = cpuMoe(layout, targetMoe, rmsNorm(seq[t], norm1, SPLASH_RMS_EPSILON_E5));
      routingMargins[t] = out.margin;
      for (uint32_t h = 0; h < H; ++h) seq[t][h] += out.row[h];
    }

    // Layer 2: NoPE unnormed 32Q/2KV/128D Attention
    std::vector<std::vector<double>> qs(T), ks(T), vs(T);
    for (uint32_t t = 0; t < T; ++t) {
      const std::vector<double> n = rmsNorm(seq[t], norm2, SPLASH_RMS_EPSILON_E5);
      qs[t] = matvec(qProj, n, qDim, H);
      ks[t] = matvec(kProj, n, kvDim, H);
      vs[t] = matvec(vProj, n, kvDim, H);
    }
    const uint32_t qHeads = layout.attentionQueryHeads, kvHeads = layout.attentionKvHeads;
    const uint32_t headDim = layout.attentionHeadDimension, group = qHeads / kvHeads;
    const double scale = 1.0 / std::sqrt(double(headDim));
    for (uint32_t t = 0; t < T; ++t) {
      std::vector<double> attnOut(qDim, 0.0);
      for (uint32_t qh = 0; qh < qHeads; ++qh) {
        const uint32_t kh = qh / group;
        std::vector<double> scores(t + 1);
        double maxS = -std::numeric_limits<double>::infinity();
        for (uint32_t s = 0; s <= t; ++s) {
          double dot = 0.0;
          for (uint32_t d = 0; d < headDim; ++d) dot += qs[t][qh * headDim + d] * ks[s][kh * headDim + d];
          scores[s] = dot * scale;
          maxS = std::max(maxS, scores[s]);
        }
        double denom = 0.0;
        for (double &sc : scores) {
          sc = std::exp(sc - maxS);
          denom += sc;
        }
        for (uint32_t d = 0; d < headDim; ++d) {
          double acc = 0.0;
          for (uint32_t s = 0; s <= t; ++s) acc += (scores[s] / denom) * vs[s][kh * headDim + d];
          attnOut[qh * headDim + d] = acc;
        }
      }
      const std::vector<double> o = matvec(oProj, attnOut, H, qDim);
      for (uint32_t h = 0; h < H; ++h) seq[t][h] += o[h];
    }

    // Final norm + lm_head -> logits per position.
    std::vector<std::vector<double>> allLogits(T);
    finalHidden.assign(T, {});
    for (uint32_t t = 0; t < T; ++t) {
      finalHidden[t] = rmsNorm(seq[t], normF, SPLASH_RMS_EPSILON_E5);
      allLogits[t] = matvec(lmHead, finalHidden[t], V, H);
    }
    return allLogits;
  };

  if (mtp == Mtp::Head) {
    head.layout = layout;
    head.root = tmp.path();
    head.embeddings = emb;
    head.vocabulary = lmHead;
    head.name = mlx ? "MLX 4/5/6/8-bit affine g64" : "HF BF16";
    head.forward = [&](std::span<const uint32_t> tokens, const MtpFixture::Leaks &leaks) {
      auto logits = cpuForwardSequence(tokens, leaks);
      return MtpFixture::Forward{std::move(logits), finalHidden, routingMargins};
    };
    return testMtpHead(device, head);
  }
  MetalBackend &backend = *device;

  // Plan and load through Splash's real SafetensorsTargetLoader + loadNemotronHWeights!
  auto images = std::make_shared<model::WeightImages>(backend, "synthetic-nemotron-h");
  const model::SafetensorsTargetPlan plan = model::safetensorsTargetPlan(layout);
  model::SafetensorsTargetLoader loader(backend, *images, tmp.path() / "target", plan);

  model::LoadedModel loaded;
  loaded.descriptor = model::makeModelDescriptor("Nemotron-Cascade-3-Synthetic", layout, model::DFlashDraftLayout{},
                                                 ops::visionLayout(layout.visionTower, layout.hiddenSize),
                                                 model::TargetSource::Safetensors, model::VisionSource::None);
  require(loaded.descriptor.valid(), "synthetic Nemotron-H descriptor must be valid");
  loaded.images = images;
  loaded.target = model::loadNemotronHWeights(backend, layout, std::ref(loader));
  loaded.manifestFingerprintSha256 = "synthetic";

  // Verify ModelFactory::stateLayout preserves cachedCodes=false even when caller passes cachedCodes=true!
  const model::CompositeStateLayout stateLayout = loaded.stateLayout(ops::GdnStateFormat::Float32, true);
  require(!stateLayout.target.cachedCodes && stateLayout.target.format == ops::GdnStateFormat::Float32,
          "Nemotron-H stateLayout must keep exact FP32 cached states");

  // Run draftless model::Runtime: prefill 5 tokens + 3 consecutive decode steps!
  MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1, queryHostMemory, 0);
  MemoryGovernor::Scope claim(governor, governor.ledger().open({.cls = ClaimClass::Floor}));
  const kv::Layout kvLayout = loaded.targetKvLayout(kv::Format::BFloat16);
  const uint32_t extent = kvLayout.minimumExtentPages();
  kv::PageStorage pages(backend, governor.allocationAdmission(), kvLayout, extent, extent);
  require(static_cast<bool>(pages.allocateExtent(0)), "could not allocate KV extent");
  model::QwenStateStorage states(backend, governor.allocationAdmission(), stateLayout, nullptr);
  const ops::ExecutionPlans operators(backend.capabilities(), ops::Int8Activations::Off);
  model::RuntimeContext context{backend, loaded, pages, states, operators};
  model::Runtime runtime(context);

  const std::vector<uint32_t> prompt{7, 42, 13, 255, 99};
  std::vector<uint32_t> fullTokens = prompt;
  std::vector<uint32_t> pageTable{0, 1, 2, 3};

  EngineRequest req;
  req.id = 1;
  req.prompt = prompt;
  req.maxNewTokens = 8;
  req.flags = RequestIgnoreEndOfSequence;
  runtime.beginColdRequest(req.modelView(), 0);

  BatchPlan prefillPlan{
      .kind = WorkKind::Prefill, .items = {{req.id, static_cast<uint32_t>(prompt.size()), 0}}, .decodeStage = DecodeStage::Regular};
  ModelBatchItem prefillItem{req.id, 0, static_cast<uint32_t>(prompt.size()), pageTable, 1};
  prefillItem.inputTokens = prompt;
  const std::vector<ModelStepResult> prefilled = runtime.prefill(prefillPlan, {&prefillItem, 1});
  require(prefilled.size() == 1 && prefilled[0].failure.empty() && prefilled[0].firstToken.has_value(),
          "Nemotron-H synthetic prefill failed: " + (prefilled.empty() ? "" : prefilled[0].failure));

  const auto checkLogits = [&](std::span<const float> got, const std::vector<double> &ref,
                               const std::string &label) -> uint32_t {
    require(got.size() >= V, label + ": short logits");
    double maxErr = 0.0;
    uint32_t argGot = 0, argRef = 0;
    for (uint32_t i = 0; i < V; ++i) {
      require(std::isfinite(got[i]), label + ": non-finite logit");
      maxErr = std::max(maxErr, std::fabs(double(got[i]) - ref[i]));
      if (got[i] > got[argGot]) argGot = i;
      if (ref[i] > ref[argRef]) argRef = i;
    }
    require(maxErr < 0.08 && argGot == argRef,
            label + ": logits maxErr=" + std::to_string(maxErr) + " argGot=" + std::to_string(argGot) +
                " argRef=" + std::to_string(argRef));
    return argGot;
  };

  auto refAll = cpuForwardSequence(fullTokens);
  const uint32_t firstTok = checkLogits(model::RuntimeInstrumentation::lastLogits(runtime, 0), refAll.back(), "prefill");
  require(*prefilled[0].firstToken == firstTok, "prefill firstToken mismatch");
  fullTokens.push_back(firstTok);

  // 3 consecutive draftless decode steps: each step commits fullTokens.back()
  // and computes exact logits for the next token, carrying Mamba-2 + KV state.
  uint64_t pos = prompt.size();
  for (uint32_t step = 0; step < 3; ++step) {
    BatchPlan decPlan{.kind = WorkKind::Decode, .items = {{req.id, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem decItem{req.id, pos, 0, pageTable, 1};
    const std::vector<ModelStepResult> decoded = runtime.decode(decPlan, {&decItem, 1});
    require(decoded.size() == 1 && decoded[0].failure.empty() && decoded[0].outputTokens.size() == 1 &&
                decoded[0].outputTokens[0] == fullTokens.back(),
            "Nemotron-H draftless decode step " + std::to_string(step) + " failed");
    refAll = cpuForwardSequence(fullTokens);
    const uint32_t nextTok = checkLogits(model::RuntimeInstrumentation::lastLogits(runtime, 0), refAll.back(),
                                         "decode step " + std::to_string(step));
    fullTokens.push_back(nextTok);
    ++pos;
  }
  runtime.end(req.id);

  // Verify 2-chunk prefill (2 tokens + 3 tokens) produces identical logits to 1-chunk prefill!
  EngineRequest req2;
  req2.id = 2;
  req2.prompt = prompt;
  req2.maxNewTokens = 4;
  req2.flags = RequestIgnoreEndOfSequence;
  runtime.beginColdRequest(req2.modelView(), 0);
  {
    BatchPlan p1{.kind = WorkKind::Prefill, .items = {{req2.id, 2, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem i1{req2.id, 0, 2, pageTable, 1};
    i1.inputTokens = std::span(prompt).subspan(0, 2);
    const auto r1 = runtime.prefill(p1, {&i1, 1});
    require(r1.size() == 1 && r1[0].failure.empty(), "chunked prefill part 1 failed");
    BatchPlan p2{.kind = WorkKind::Prefill, .items = {{req2.id, 3, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem i2{req2.id, 2, 3, pageTable, 1};
    i2.inputTokens = std::span(prompt).subspan(2, 3);
    const auto r2 = runtime.prefill(p2, {&i2, 1});
    require(r2.size() == 1 && r2[0].failure.empty() && r2[0].firstToken == firstTok,
            "chunked prefill part 2 token diverged");
    const auto refChunk = cpuForwardSequence(prompt);
    checkLogits(model::RuntimeInstrumentation::lastLogits(runtime, 0), refChunk.back(), "chunked prefill");
  }
  runtime.end(req2.id);

  // Lookup chains verified without a draft: a cycle lays a lane's anchor and
  // the chain its lookup proposes, and keeps the longest verified prefix; a
  // rejected row's Mamba-2 state never reaches the lane (its tape folds the
  // accepted path alone). Greedy tokens match the anchors-alone decode bit
  // for bit, and the same run with the rejected rows folded must not. The
  // random model rarely repeats three tokens of its context, which a lookup
  // match needs (LookupIndex::kMinimumMatch), so its own chains seldom start:
  // given chains of the anchors-alone tokens, every other one wrong at its
  // third token, make cycles that accept and reject rows whatever it repeats.
  enum class Lookup : uint8_t { Off, On, Given, Broken };
  // A row's logits within the decode checks' distance of the FP64 reference.
  constexpr double kRowTolerance = 0.08;
  // Biased scores of a row's last chosen and next expert within this of each
  // other: a routing near tie.
  constexpr double kRoutingTie = 5e-3;
  struct Decoded final {
    std::vector<uint32_t> tokens;
    uint32_t cycles = 0, accepted = 0, rejectedCycles = 0, proposedCycles = 0, laidRows = 0;
    // With `rows` checked: the largest distance of any laid row's logits
    // from the FP64 reference of the tokens up to its own.
    double rowError = 0.0;
    // Rows past the tolerance at a routing near tie, and the widest margin.
    uint32_t routingTies = 0;
    double widestTie = 0.0;
    // Each checked cycle's rows laid and kept and each row's distance.
    std::vector<std::string> trace;
  };
  const auto decodeWith = [&](uint64_t id, const std::vector<uint32_t> &tokens, uint32_t count, Lookup mode,
                              const std::vector<uint32_t> &known = {}, bool rows = false) {
    Decoded out;
    model::RuntimeInstrumentation::forceStepRows(runtime, mode == Lookup::Off ? std::optional(1U) : std::nullopt);
    model::RuntimeInstrumentation::foldRejectedRows(runtime, mode == Lookup::Broken);
    if (mode == Lookup::Given || mode == Lookup::Broken)
      model::RuntimeInstrumentation::proposeLookupChains(runtime, [&](uint64_t) {
        // This cycle's anchor is known[n]: the chain is what follows it.
        const size_t n = out.tokens.size();
        std::vector<uint32_t> chain;
        for (size_t i = n + 1; i < known.size() && chain.size() < 6; ++i) chain.push_back(known[i]);
        if (out.cycles % 2 && chain.size() > 2) chain[2] = (chain[2] + 1) % V;
        return chain;
      });
    EngineRequest r;
    r.id = id;
    r.prompt = tokens;
    r.maxNewTokens = count + model::ExecutionLimits::targetVerifyRows;
    r.flags = RequestIgnoreEndOfSequence;
    runtime.beginColdRequest(r.modelView(), 0);
    BatchPlan p{.kind = WorkKind::Prefill,
                .items = {{r.id, static_cast<uint32_t>(tokens.size()), 0}},
                .decodeStage = DecodeStage::Regular};
    ModelBatchItem item{r.id, 0, static_cast<uint32_t>(tokens.size()), pageTable, 1};
    item.inputTokens = tokens;
    const auto pre = runtime.prefill(p, {&item, 1});
    require(pre.size() == 1 && pre[0].failure.empty(), "lookup decode prefill failed");
    uint64_t at = tokens.size();
    while (out.tokens.size() < count) {
      BatchPlan d{.kind = WorkKind::Decode, .items = {{r.id, 0}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem di{r.id, at, 0, pageTable, 1};
      const auto step = runtime.decode(d, {&di, 1});
      require(step.size() == 1 && step[0].failure.empty() && !step[0].outputTokens.empty(),
              "lookup decode cycle failed: " + (step.empty() ? std::string() : step[0].failure));
      const auto kept = static_cast<uint32_t>(step[0].outputTokens.size());
      const uint32_t laid = model::RuntimeInstrumentation::lastVerifyRows(runtime, 0);
      ++out.cycles;
      out.accepted += kept - 1;
      out.laidRows += laid;
      if (!model::RuntimeInstrumentation::lookupChain(runtime, r.id).empty()) ++out.proposedCycles;
      if (laid > kept) ++out.rejectedCycles;
      // Row d holds the anchor's d - 1 chain tokens past it: its logits are
      // the reference's at the last of them, whatever the rows before it
      // left behind if a rollback leaked.
      if (rows && out.rowError < 1.0) {
        std::vector<uint32_t> sequence = tokens;
        sequence.insert(sequence.end(), out.tokens.begin(), out.tokens.end());
        sequence.push_back(step[0].outputTokens[0]);
        const std::span<const uint32_t> chain = model::RuntimeInstrumentation::lookupChain(runtime, r.id);
        require(chain.size() + 1 >= laid, "a cycle laid more rows than its chain");
        sequence.insert(sequence.end(), chain.begin(), chain.begin() + (laid - 1));
        const auto reference = cpuForwardSequence(sequence);
        const std::span<const float> logits = model::RuntimeInstrumentation::lastLogits(runtime, 0);
        std::ostringstream trace;
        trace << "c" << out.cycles - 1 << " at " << sequence.size() - laid << " laid " << laid << " kept " << kept
              << ":" << std::fixed << std::setprecision(3);
        for (uint32_t row = 0; row < laid; ++row) {
          const size_t position = reference.size() - laid + row;
          double error = 0.0;
          for (uint32_t i = 0; i < V; ++i)
            error = std::max(error, std::fabs(double(logits[uint64_t{row} * V + i]) - reference[position][i]));
          trace << ' ' << error;
          // A row whose experts the reference nearly ties is routed as the
          // GPU rounds, which may differ: its distance is the tie's, not the
          // step's (its state is the Mamba-2 layer's, before the routing).
          if (error >= kRowTolerance && routingMargins[position] < kRoutingTie) {
            ++out.routingTies;
            out.widestTie = std::max(out.widestTie, routingMargins[position]);
            trace << " (routing tie, margin " << std::scientific << routingMargins[position] << std::fixed << ')';
            continue;
          }
          out.rowError = std::max(out.rowError, error);
        }
        out.trace.push_back(trace.str());
      }
      out.tokens.insert(out.tokens.end(), step[0].outputTokens.begin(), step[0].outputTokens.end());
      at += kept - step[0].outputTokensWithoutKv;
    }
    out.tokens.resize(count);
    runtime.end(r.id);
    model::RuntimeInstrumentation::proposeLookupChains(runtime, {});
    model::RuntimeInstrumentation::foldRejectedRows(runtime, false);
    model::RuntimeInstrumentation::forceStepRows(runtime, std::nullopt);
    return out;
  };
  {
    constexpr uint32_t kCount = 40;
    std::vector<uint32_t> repeated, novel;
    for (uint32_t i = 0; i < 49; ++i) repeated.push_back((i % 7) * 37 + 11);
    for (uint32_t i = 0; i < 20; ++i) novel.push_back((i * 101 + 3) % V);
    uint64_t id = 10;
    const auto line = [](const char *what, const Decoded &d, bool rows) {
      std::cout << "    " << what << ": " << d.tokens.size() << " tokens in " << d.cycles << " cycles, " << d.laidRows
                << " rows laid, " << d.proposedCycles << " cycles proposed a chain, " << d.accepted
                << " lookup tokens accepted, " << d.rejectedCycles << " cycles with rejected rows";
      if (rows)
        std::cout << ", rows' logits within " << d.rowError << " of FP64 but " << d.routingTies
                  << " rows at a routing near tie (widest margin " << d.widestTie << ")";
      std::cout << '\n';
    };
    // The tokens of `other` are the anchors-alone decode's up to a first
    // difference, if any, where the reference ranks the two within twice a
    // row's tolerance: a near tie that a step of other rows, whose kernels
    // round otherwise, breaks the other way. Past it the two decode
    // different histories.
    const auto sameUpToTie = [&](const std::vector<uint32_t> &prompt, const Decoded &off, const Decoded &other,
                                 const std::string &label) {
      const size_t at = static_cast<size_t>(std::ranges::mismatch(off.tokens, other.tokens).in1 - off.tokens.begin());
      if (at == off.tokens.size()) return std::string("same tokens");
      std::vector<uint32_t> sequence = prompt;
      sequence.insert(sequence.end(), off.tokens.begin(), off.tokens.begin() + int64_t(at));
      const std::vector<double> reference = cpuForwardSequence(sequence).back();
      const double gap = std::fabs(reference[off.tokens[at]] - reference[other.tokens[at]]);
      const double margin = routingMargins.back();
      require(gap < 2 * kRowTolerance || margin < kRoutingTie,
              label + ": token " + std::to_string(at) + " differs from anchors alone, " + std::to_string(gap) +
                  " apart in the FP64 reference at routing margin " + std::to_string(margin) + ": not a near tie");
      return "same up to a near tie at token " + std::to_string(at) + " (" + std::to_string(gap) +
             " apart, routing margin " + std::to_string(margin) + ")";
    };
    const bool rows = !mlx;
    for (const auto &[name, tokens] : {std::pair{"repeated", repeated}, std::pair{"novel", novel}}) {
      const std::string label = std::string("lookup ") + name;
      const Decoded off = decodeWith(id++, tokens, kCount, Lookup::Off, {}, rows);
      const Decoded on = decodeWith(id++, tokens, kCount, Lookup::On);
      const Decoded given = decodeWith(id++, tokens, kCount, Lookup::Given, off.tokens, rows);
      const Decoded broken = decodeWith(id++, tokens, kCount, Lookup::Broken, off.tokens, rows);
      std::cout << "  " << label << ":\n";
      line("anchors alone", off, rows);
      line("own lookup", on, false);
      line("given chains", given, rows);
      line("given, rejected rows folded", broken, rows);
      require(off.cycles == kCount && off.accepted == 0 && off.laidRows == kCount,
              label + ": the anchors-alone decode laid more than its anchors");
      const std::string ownTokens = sameUpToTie(tokens, off, on, label + " own lookup");
      require(given.accepted > 0 && given.laidRows > given.cycles,
              label + ": given chains were not verified (no row past an anchor laid or accepted)");
      require(given.rejectedCycles > 0, label + ": no given row was rejected: the rollback was not exercised");
      for (size_t c = 0; rows && c < given.trace.size(); ++c)
        if ((given.rowError >= kRowTolerance && c < 12) || given.trace[c].find("routing tie") != std::string::npos)
          std::cout << "      " << given.trace[c] << '\n';
      require(!rows || given.rowError < kRowTolerance,
              label + ": a verified row's logits are " + std::to_string(given.rowError) + " from the FP64 reference");
      const std::string givenTokens = sameUpToTie(tokens, off, given, label + " given chains");
      std::cout << "    own lookup: " << ownTokens << "; given chains: " << givenTokens << '\n';
      // Negative control: with the rejected rows' Mamba-2 state folded, the
      // next rows' logits must leave the reference, or this test could not
      // see a broken rollback.
      if (rows) {
        require(broken.rejectedCycles > 0 && broken.rowError >= kRowTolerance,
                label + ": folding rejected rows kept every row's logits within " + std::to_string(broken.rowError) +
                    " of FP64: the test cannot see a broken rollback");
        std::cout << "    negative control: rejected rows folded put a row's logits " << broken.rowError
                  << " from FP64 (tolerance " << kRowTolerance << "): caught\n";
      }
    }
  }

  // Verify draftless bootstrap warmupCompositeStateRestore() (prefill -> snapshot -> restore -> continue -> decode).
  const auto restoredWarmup = runtime.warmupCompositeStateRestore();
  require(!restoredWarmup.detail.empty(), "draftless warmupCompositeStateRestore returned empty detail");

  std::cout << "PASS synthetic 3-layer (ME*) NemotronHTarget + draftless Runtime (prefill, chunked, 3x decode, restore)"
            << (mlx ? ", MLX mixed 4/5/6/8-bit affine g64" : ", HF BF16") << '\n';
}

// ---- Test 6: the MTP head ---------------------------------------------------

// The most context rows a head attends (NemotronHMtpHead).
constexpr size_t kMtpWindow = model::kNemotronMtpRing - model::kNemotronMtpHidden;
// A row's logits within this of the FP64 reference, the target's or the
// head's: testMtpHead's references hold the head's own bf16 rounding to a
// third of it, and each broken state past it.
constexpr double kMtpTolerance = 0.15;
constexpr double kMtpRoutingTie = 5e-3;
// The longest prompt, past the head's ring, and the pages of a lane that
// decodes the most tokens after it, whose last verify block reaches past
// them, as the engine reserves a lane's.
constexpr uint32_t kMtpLongPrompt = model::kNemotronMtpRing + 40, kMtpMostTokens = 64;
constexpr uint32_t kMtpPages =
    (kMtpLongPrompt + kMtpMostTokens + 2 * model::ExecutionLimits::targetVerifyRows + kv::kPageTokens - 1) /
    kv::kPageTokens;

uint32_t argmax(std::span<const double> values) {
  return static_cast<uint32_t>(std::ranges::max_element(values) - values.begin());
}
double topGap(std::vector<double> values) {
  std::ranges::partial_sort(values, values.begin() + 2, std::greater<>());
  return values[0] - values[1];
}

// The head's exact FP64 reference (NemotronHMtpHead): the K/V row of each
// context position, and a chain's logits. With `rounds`, its rows round to
// bf16 where the kernels store them, which tells how far rounding alone moves
// its logits.
class MtpReference final {
public:
  MtpReference(const MtpFixture &fixture, bool rounds) : f_(fixture), rounds_(rounds) {}

  struct Row final {
    std::vector<double> fused, normed, key, value;
  };
  // The row of a token after the hidden row before it.
  [[nodiscard]] Row row(uint32_t token, const std::vector<double> &hidden) const {
    const uint32_t H = f_.layout.hiddenSize;
    const float *embedded = f_.embeddings.data() + uint64_t{token} * H;
    std::vector<double> input = norm({embedded, embedded + H}, f_.embeddingNorm);
    const std::vector<double> before = norm(stored(hidden), f_.hiddenNorm);
    input.insert(input.end(), before.begin(), before.end());
    Row out;
    out.fused = stored(matvec(f_.fusion, input, H, 2 * H));
    out.normed = norm(out.fused, f_.attentionNorm);
    const uint32_t kv = f_.layout.attentionKvHeads * f_.layout.attentionHeadDimension;
    out.key = stored(matvec(f_.key, out.normed, kv, H));
    out.value = stored(matvec(f_.value, out.normed, kv, H));
    return out;
  }
  // The context rows of `tokens` and their target's hidden rows: row t of
  // token t + 1 and hidden row t.
  [[nodiscard]] std::vector<Row> context(std::span<const uint32_t> tokens,
                                         const std::vector<std::vector<double>> &hidden) const {
    std::vector<Row> rows;
    for (size_t t = 0; t + 1 < tokens.size(); ++t) rows.push_back(row(tokens[t + 1], hidden[t]));
    return rows;
  }

  struct Step final {
    std::vector<double> logits;
    double margin = 0.0;
  };
  // A chain from `anchor` after `context`'s last kMtpWindow rows and the
  // hidden row that selected it, each later step's token `drafted`'s or,
  // past those, the step before's own.
  [[nodiscard]] std::vector<Step> chain(std::span<const Row> context, uint32_t anchor, std::vector<double> hidden,
                                        uint32_t steps, std::span<const uint32_t> drafted = {}) const {
    const model::NemotronHLayout &l = f_.layout;
    const uint32_t H = l.hiddenSize, D = l.attentionHeadDimension, Q = l.attentionQueryHeads, K = l.attentionKvHeads;
    std::vector<const Row *> rows;
    for (const Row &r : context.last(std::min(context.size(), kMtpWindow))) rows.push_back(&r);
    std::deque<Row> own;
    std::vector<Step> out;
    uint32_t token = anchor;
    for (uint32_t s = 0; s < steps; ++s) {
      if (s) token = s <= drafted.size() ? drafted[s - 1] : argmax(out.back().logits);
      const Row &r = own.emplace_back(row(token, hidden));
      rows.push_back(&r);
      const std::vector<double> query = stored(matvec(f_.query, r.normed, l.attentionWidth, H));
      std::vector<double> attended(l.attentionWidth, 0.0);
      for (uint32_t q = 0; q < Q; ++q) {
        const uint32_t at = q / (Q / K) * D;
        std::vector<double> weights;
        for (const Row *key : rows) {
          double dot = 0.0;
          for (uint32_t d = 0; d < D; ++d) dot += query[q * D + d] * key->key[at + d];
          weights.push_back(dot / std::sqrt(double(D)));
        }
        const double top = std::ranges::max(weights);
        double sum = 0.0;
        for (double &w : weights) sum += w = std::exp(w - top);
        for (size_t k = 0; k < rows.size(); ++k)
          for (uint32_t d = 0; d < D; ++d) attended[q * D + d] += weights[k] / sum * rows[k]->value[at + d];
      }
      std::vector<double> x = matvec(f_.output, stored(std::move(attended)), H, l.attentionWidth);
      for (uint32_t h = 0; h < H; ++h) x[h] += r.fused[h];
      x = stored(std::move(x));
      const CpuMoeOut moe = cpuMoe(l, f_.moe, norm(x, f_.moeNorm));
      for (uint32_t h = 0; h < H; ++h) x[h] += moe.row[h];
      hidden = norm(stored(std::move(x)), f_.finalNorm);
      out.push_back({matvec(f_.vocabulary, hidden, l.vocabularySize, H), moe.margin});
    }
    return out;
  }

private:
  [[nodiscard]] std::vector<double> stored(std::vector<double> values) const {
    if (rounds_)
      for (double &v : values) v = bf16Round(v);
    return values;
  }
  [[nodiscard]] std::vector<double> norm(const std::vector<double> &row, const std::vector<float> &weights) const {
    return stored(rmsNorm(row, weights, SPLASH_RMS_EPSILON_E5));
  }

  const MtpFixture &f_;
  bool rounds_;
};

double distance(std::span<const double> a, std::span<const double> b) {
  double most = 0.0;
  for (size_t i = 0; i < a.size(); ++i) most = std::max(most, std::fabs(a[i] - b[i]));
  return most;
}

std::vector<uint32_t> joined(std::vector<uint32_t> a, std::span<const uint32_t> b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// The context rows a broken head ring holds that keeps the rejected row after
// position `kept` - 1's in the place of the last committed one.
void keepRejected(std::vector<MtpReference::Row> &context, MtpReference::Row rejected) {
  context.back() = std::move(rejected);
}

// What the references alone tell of the fixture, on the CPU: decoded at
// depth 2 it accepts and rejects drafts at both depths, the head's bf16
// rounding stays well inside kMtpTolerance, and a rejected row left in the
// target's Mamba-2 state or in the head's ring moves logits past it. So the
// checks on the GPU below can fail where they must.
void checkMtpReferences(const MtpFixture &fixture, const std::vector<uint32_t> &prompt, uint32_t count) {
  std::vector<uint32_t> tokens = prompt;
  double gap = std::numeric_limits<double>::infinity();
  while (tokens.size() < prompt.size() + count + model::kDefaultMtpDepth) {
    const std::vector<double> logits = fixture.forward(tokens, {}).logits.back();
    gap = std::min(gap, topGap(logits));
    tokens.push_back(argmax(logits));
  }
  const auto target = fixture.forward(tokens, {});
  const MtpReference exact(fixture, false), rounded(fixture, true);
  const auto context = exact.context(tokens, target.hidden), roundedContext = rounded.context(tokens, target.hidden);
  std::array<uint32_t, 2> accepted{}, rejected{};
  uint32_t cycles = 0;
  double rounding = 0.0, leakedRing = 0.0, leakedState = 0.0;
  MtpFixture::Leaks leaks;
  for (size_t at = prompt.size(); at < prompt.size() + count; ++cycles) {
    // The pending token is tokens[at], selected from hidden row at - 1.
    const auto rows = std::span(context).first(at - 1), near = std::span(roundedContext).first(at - 1);
    const auto chain = exact.chain(rows, tokens[at], target.hidden[at - 1], 2);
    const std::array<uint32_t, 2> drafts{argmax(chain[0].logits), argmax(chain[1].logits)};
    const auto roundedChain = rounded.chain(near, tokens[at], target.hidden[at - 1], 2, drafts);
    for (uint32_t s = 0; s < 2; ++s)
      if (chain[s].margin >= kMtpRoutingTie)
        rounding = std::max(rounding, distance(chain[s].logits, roundedChain[s].logits));
    uint32_t kept = 1;
    while (kept <= 2 && drafts[kept - 1] == tokens[at + kept]) ++accepted[kept++ - 1];
    if (kept <= 2) {
      ++rejected[kept - 1];
      for (uint32_t d = kept; d <= 2; ++d) leaks[at + kept - 1].push_back(drafts[d - 1]);
      const size_t next = at + kept;
      std::vector<MtpReference::Row> broken(context.begin(), context.begin() + ptrdiff_t(next - 1));
      keepRejected(broken, exact.row(drafts[kept - 1], target.hidden[next - 1]));
      leakedRing = std::max(leakedRing, distance(exact.chain(broken, tokens[next], target.hidden[next - 1], 1)[0].logits,
                                                 exact.chain(std::span(context).first(next - 1), tokens[next],
                                                             target.hidden[next - 1], 1)[0].logits));
    }
    at += kept;
  }
  const auto leaked = fixture.forward(tokens, leaks);
  for (size_t t = prompt.size(); t < tokens.size(); ++t)
    leakedState = std::max(leakedState, distance(leaked.logits[t], target.logits[t]));
  std::cout << "  references, " << fixture.name << ": " << cycles << " cycles for " << count << " tokens, accepted "
            << accepted[0] << '/' << accepted[1] << ", rejected " << rejected[0] << '/' << rejected[1]
            << " by depth; least top-2 gap " << gap << "; head rounding " << rounding << ", rejected row in the ring "
            << leakedRing << ", in the Mamba-2 state " << leakedState << " (tolerance " << kMtpTolerance << ")\n";
  require(accepted[0] && accepted[1] && rejected[0] && rejected[1],
          "the MTP fixture does not accept and reject drafts at both depths");
  require(3 * rounding < kMtpTolerance, "the MTP head's own rounding is no small part of the tolerance");
  require(leakedRing > 2 * kMtpTolerance && leakedState > 2 * kMtpTolerance,
          "a broken rollback stays within the tolerance: the MTP test could not see one");
}

// The synthetic model loaded with chains of `depth` tokens, 0 without its
// head, and a runtime of it.
class MtpHarness final {
public:
  MtpHarness(MetalBackend &backend, const MtpFixture &fixture, uint32_t depth)
      : fixture_(fixture), images_(std::make_shared<model::WeightImages>(backend, "synthetic-nemotron-mtp")),
        model_(load(backend, depth)),
        governor_(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1, queryHostMemory, 0),
        claim_(governor_, governor_.ledger().open({.cls = ClaimClass::Floor})),
        pages_(backend, governor_.allocationAdmission(), kvLayout(), kvLayout().minimumExtentPages(),
               kvLayout().minimumExtentPages()),
        states_(backend, governor_.allocationAdmission(), stateLayout(),
                std::make_shared<model::SlotFile>(
                    model::SlotFile::slotBytesFor(stateLayout().cachedBytes()),
                    std::make_shared<model::DiskBudget>(4 * model::SlotFile::slotBytesFor(stateLayout().cachedBytes())))),
        operators_(backend.capabilities(), ops::Int8Activations::Off) {
    require(kvLayout().minimumExtentPages() >= 2 * pageTable_.size() && pages_.allocateExtent(0),
            "could not allocate the MTP test's KV extent");
    runtime_.emplace(model::RuntimeContext{backend, model_, pages_, states_, operators_});
  }

  [[nodiscard]] model::Runtime &runtime() { return *runtime_; }

  void begin(uint64_t id, const std::vector<uint32_t> &prompt, uint32_t count) {
    require(prompt.size() <= kMtpLongPrompt && count <= kMtpMostTokens, "an MTP test request outgrows its page table");
    EngineRequest request;
    request.id = id;
    request.prompt = prompt;
    request.maxNewTokens = count + model::ExecutionLimits::targetVerifyRows;
    request.flags = RequestIgnoreEndOfSequence;
    runtime().beginColdRequest(request.modelView(), 0);
  }
  // Prefills prompt rows [first, end) in one command, capturing `captures`.
  ModelStepResult prefill(uint64_t id, const std::vector<uint32_t> &prompt, uint32_t first, uint32_t end,
                          std::vector<StateCapture> captures = {}) {
    BatchPlan plan{.kind = WorkKind::Prefill, .items = {{id, end - first, 0}}, .decodeStage = DecodeStage::Regular};
    ModelBatchItem item{id, first, end - first, pageTable_, 1};
    item.inputTokens = std::span(prompt).subspan(first, end - first);
    item.stateCaptures = std::move(captures);
    std::vector<ModelStepResult> results = runtime().prefill(plan, {&item, 1});
    require(results.size() == 1 && results[0].failure.empty(), "MTP test prefill failed");
    return std::move(results[0]);
  }

  struct Cycle final {
    size_t at = 0;                // its anchor's position
    std::vector<uint32_t> laid;   // its rows' tokens
    uint32_t kept = 0;
    std::vector<double> rows;     // its kept rows' logits
    std::vector<double> head;     // the head's last step's logits; none where it drafted none
  };
  struct Decoded final {
    std::vector<uint32_t> tokens;
    std::vector<Cycle> cycles;
  };
  enum class Break : uint8_t { None, FoldRejected, KeepRejectedInRing };
  // A state a decode captures at `boundary`, once its rows reach it: into a
  // reservation, or as a reply staged in idle prefill workspace, which the
  // end of its request saves (Runtime::finishReply).
  struct Capture final {
    uint32_t boundary = 0;
    bool reply = false;
    std::shared_ptr<const CompositeState> state;
    // The lane's own auxiliary state after the cycle that reached it.
    std::vector<uint8_t> lane;
  };
  // Whether later requests take KV pages of their own, which leave those a
  // cached state's prompt wrote as the engine's cache does.
  void usePagesApart(bool apart) { std::iota(pageTable_.begin(), pageTable_.end(), apart ? kMtpPages : 0u); }

  // At least `count` tokens of request `id`, whose prompt of `prompt` tokens
  // is prefilled, at the rows its cycles choose or at `rows` a cycle.
  Decoded decode(uint64_t id, size_t prompt, uint32_t count, std::optional<uint32_t> rows = std::nullopt,
                 Break broken = Break::None, Capture *capture = nullptr) {
    using Instrumentation = model::RuntimeInstrumentation;
    const uint32_t V = fixture_.layout.vocabularySize;
    Instrumentation::forceStepRows(runtime(), rows);
    Instrumentation::foldRejectedRows(runtime(), broken == Break::FoldRejected);
    const auto *target = dynamic_cast<const model::NemotronHTarget *>(&Instrumentation::target(runtime()));
    require(target != nullptr, "the MTP test's target is not Nemotron-H's");
    Decoded out;
    while (out.tokens.size() < count) {
      Cycle &cycle = out.cycles.emplace_back();
      cycle.at = prompt + out.tokens.size();
      BatchPlan plan{.kind = WorkKind::Decode, .items = {{id, 0}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem item{id, cycle.at, 0, pageTable_, 1};
      const bool reaches = capture && capture->boundary > cycle.at &&
                           capture->boundary <= cycle.at + model::ExecutionLimits::targetVerifyRows;
      if (reaches) {
        metal::AllocationFailure refusal{};
        auto reservation = capture->reply ? runtime().borrowReply(id)
                                          : runtime().reserveState(id, capture->boundary, refusal);
        require(reservation != nullptr, "no room for a state the MTP test's decode captures");
        item.stateCaptures.push_back({capture->boundary, std::move(reservation)});
      }
      const std::vector<ModelStepResult> step = runtime().decode(plan, {&item, 1});
      require(step.size() == 1 && step[0].failure.empty() && !step[0].outputTokens.empty(),
              "MTP test decode cycle failed: " + (step.empty() ? std::string() : step[0].failure));
      const std::span<const uint32_t> laid = Instrumentation::lastVerifyTokens(runtime(), 0);
      cycle.laid.assign(laid.begin(), laid.end());
      cycle.kept = static_cast<uint32_t>(step[0].outputTokens.size());
      const std::span<const float> logits = Instrumentation::lastLogits(runtime(), 0);
      cycle.rows.assign(logits.begin(), logits.begin() + ptrdiff_t(uint64_t{cycle.kept} * V));
      if (target->mtpHead() && cycle.laid.size() > 1 && Instrumentation::lookupChain(runtime(), id).empty()) {
        const std::span<const float> head = target->mtpHead()->logits();
        cycle.head.assign(head.begin(), head.end());
      }
      out.tokens.insert(out.tokens.end(), step[0].outputTokens.begin(), step[0].outputTokens.end());
      if (reaches && cycle.at + cycle.kept >= capture->boundary) {
        capture->lane = state(id);
        if (!capture->reply) {
          require(step[0].capturedStates.size() == 1, "a decode past its state's boundary captured none");
          capture->state = step[0].capturedStates[0];
        }
      }
      if (broken == Break::KeepRejectedInRing && cycle.laid.size() > cycle.kept) {
        // The first rejected row's slot over the last committed row's.
        auto *ring = static_cast<uint8_t *>(Instrumentation::auxiliaryState(runtime(), id).contents());
        const uint64_t bytes = uint64_t{fixture_.layout.mtpKvWidth()} * sizeof(uint16_t);
        const auto slot = [&](size_t position) { return ring + position % model::kNemotronMtpRing * bytes; };
        const size_t next = cycle.at + cycle.kept;
        std::memcpy(slot(next - 2), slot(next - 1), bytes);
      }
    }
    Instrumentation::forceStepRows(runtime(), std::nullopt);
    Instrumentation::foldRejectedRows(runtime(), false);
    return out;
  }
  // The auxiliary state of request `id`, as bytes.
  [[nodiscard]] std::vector<uint8_t> state(uint64_t id) {
    const MetalBuffer buffer = model::RuntimeInstrumentation::auxiliaryState(runtime(), id);
    const auto *bytes = static_cast<const uint8_t *>(buffer.contents());
    return {bytes, bytes + buffer.sizeBytes()};
  }

private:
  [[nodiscard]] model::LoadedModel load(MetalBackend &backend, uint32_t depth) {
    model::LoadedModel loaded;
    loaded.descriptor = model::withMtpHead(
        model::makeModelDescriptor("Nemotron-MTP-Synthetic", fixture_.layout, model::DFlashDraftLayout{},
                                   ops::visionLayout(fixture_.layout.visionTower, fixture_.layout.hiddenSize),
                                   model::TargetSource::Safetensors, model::VisionSource::None),
        fixture_.root, depth);
    const auto &layout = std::get<model::NemotronHLayout>(loaded.descriptor.target);
    require(loaded.descriptor.valid() && layout.mtpDepth == depth, "the synthetic MTP head was not attached");
    model::SafetensorsTargetLoader loader(backend, *images_, fixture_.root / "target",
                                          model::safetensorsTargetPlan(layout));
    loaded.images = images_;
    loaded.target = model::loadNemotronHWeights(backend, layout, std::ref(loader));
    loaded.manifestFingerprintSha256 = "synthetic";
    return loaded;
  }
  [[nodiscard]] kv::Layout kvLayout() const { return model_.targetKvLayout(kv::Format::BFloat16); }
  [[nodiscard]] model::CompositeStateLayout stateLayout() const {
    return model_.stateLayout(ops::GdnStateFormat::Float32);
  }

  const MtpFixture &fixture_;
  std::shared_ptr<model::WeightImages> images_;
  model::LoadedModel model_;
  std::vector<uint32_t> pageTable_ = [] {
    std::vector<uint32_t> pages(kMtpPages);
    std::iota(pages.begin(), pages.end(), 0u);
    return pages;
  }();
  MemoryGovernor governor_;
  MemoryGovernor::Scope claim_;
  kv::PageStorage pages_;
  model::QwenStateStorage states_;
  ops::ExecutionPlans operators_;
  std::optional<model::Runtime> runtime_;
};

// How far a decode's logits lie from the FP64 references of its own tokens:
// the target's kept rows', and the head's last steps', over the cycles whose
// chain has as many steps as `heads` counts them by. Rows at a routing near
// tie are left out, which rounding may route through another expert.
struct MtpErrors final {
  double target = 0.0, head = 0.0;
  std::array<uint32_t, 2> heads{};
  uint32_t ties = 0, accepted = 0, rejected = 0;
};
MtpErrors mtpErrors(const MtpFixture &fixture, const std::vector<uint32_t> &prompt,
                    const MtpHarness::Decoded &decoded) {
  const uint32_t V = fixture.layout.vocabularySize;
  const std::vector<uint32_t> tokens = joined(prompt, decoded.tokens);
  const auto target = fixture.forward(tokens, {});
  const MtpReference reference(fixture, false);
  const auto context = reference.context(tokens, target.hidden);
  MtpErrors out;
  for (const MtpHarness::Cycle &cycle : decoded.cycles) {
    out.accepted += cycle.kept - 1;
    out.rejected += cycle.laid.size() > cycle.kept;
    for (uint32_t row = 0; row < cycle.kept; ++row) {
      if (target.margins[cycle.at + row] < kMtpRoutingTie) {
        ++out.ties;
        continue;
      }
      out.target = std::max(out.target, distance(std::span(cycle.rows).subspan(uint64_t{row} * V, V),
                                                 target.logits[cycle.at + row]));
    }
    if (cycle.head.empty()) continue;
    const auto steps = static_cast<uint32_t>(cycle.laid.size() - 1);
    const auto drafted = std::span(cycle.laid).subspan(1);
    const auto chain = reference.chain(std::span(context).first(cycle.at - 1), tokens[cycle.at],
                                       target.hidden[cycle.at - 1], steps, drafted);
    // A tie of the target's own at the hidden row the chain starts from gives
    // it another row too.
    if (target.margins[cycle.at - 1] < kMtpRoutingTie ||
        std::ranges::any_of(chain, [](const auto &step) { return step.margin < kMtpRoutingTie; })) {
      ++out.ties;
      continue;
    }
    ++out.heads.at(steps - 1);
    out.head = std::max(out.head, distance(cycle.head, chain.back().logits));
    // Each drafted token is the largest logit's, up to a near tie.
    for (uint32_t s = 0; s < steps; ++s) {
      const std::vector<double> &logits = chain[s].logits;
      if (out.head < kMtpTolerance)
        require(logits[argmax(logits)] - logits[drafted[s]] < 2 * kMtpTolerance,
                "the head's draft at step " + std::to_string(s + 1) + " is not its greedy token");
    }
  }
  return out;
}

// The slots two head states differ in, as "ring 3-5 7; hidden 2": K/V rows,
// then hidden rows; empty for equal states.
std::string stateDifference(const model::NemotronHLayout &layout, const std::vector<uint8_t> &a,
                            const std::vector<uint8_t> &b) {
  require(a.size() == b.size() && a.size() >= layout.mtpRingBytes() + uint64_t{model::kNemotronMtpHidden} *
                                                                          layout.hiddenSize * sizeof(uint16_t),
          "an MTP head's state is cut");
  std::string out;
  const auto part = [&](const char *name, uint64_t begin, uint32_t slots, uint64_t bytes) {
    std::string runs;
    for (uint32_t slot = 0; slot < slots;) {
      const auto differs = [&](uint32_t at) {
        const auto from = ptrdiff_t(begin + at * bytes);
        return at < slots && !std::equal(a.begin() + from, a.begin() + from + ptrdiff_t(bytes), b.begin() + from);
      };
      if (!differs(slot)) {
        ++slot;
        continue;
      }
      const uint32_t first = slot;
      while (differs(slot)) ++slot;
      runs += " " + std::to_string(first) + (slot - first > 1 ? "-" + std::to_string(slot - 1) : "");
    }
    if (!runs.empty()) out += (out.empty() ? "" : "; ") + std::string(name) + runs;
  };
  part("ring", 0, model::kNemotronMtpRing, uint64_t{layout.mtpKvWidth()} * sizeof(uint16_t));
  part("hidden", layout.mtpRingBytes(), model::kNemotronMtpHidden, uint64_t{layout.hiddenSize} * sizeof(uint16_t));
  return out;
}

void testMtpHead(MetalBackend *device, const MtpFixture &fixture) {
  std::vector<uint32_t> prompt{7, 42, 13, 255, 99, 301, 17, 444, 80, 5, 210, 63};
  constexpr uint32_t kCount = 48;
  checkMtpReferences(fixture, prompt, kCount);
  if (!device) return;
  using Break = MtpHarness::Break;
  uint64_t id = 1;
  const auto report = [&](const char *what, const MtpHarness::Decoded &decoded, const MtpErrors &errors) {
    std::cout << "    " << what << ": " << decoded.cycles.size() << " cycles for " << decoded.tokens.size()
              << " tokens, accepted " << errors.accepted << ", cycles with a rejected draft " << errors.rejected
              << "; from FP64: target rows " << errors.target << ", head " << errors.head << " over " << errors.heads[0]
              << " chains of 1 and " << errors.heads[1] << " of 2; " << errors.ties << " routing ties left out\n";
  };
  const auto run = [&](MtpHarness &harness, const std::vector<uint32_t> &tokens, uint32_t count,
                       std::optional<uint32_t> rows = std::nullopt, Break broken = Break::None) {
    harness.begin(id, tokens, count);
    static_cast<void>(harness.prefill(id, tokens, 0, static_cast<uint32_t>(tokens.size())));
    MtpHarness::Decoded decoded = harness.decode(id, tokens.size(), count, rows, broken);
    harness.runtime().end(id++);
    return decoded;
  };

  MtpHarness drafting(*device, fixture, model::kDefaultMtpDepth);
  const MtpHarness::Decoded on = run(drafting, prompt, kCount);
  const MtpErrors errors = mtpErrors(fixture, prompt, on);
  report("depth 2", on, errors);
  require(errors.accepted && errors.rejected && errors.heads[1],
          "the MTP head's chains were not both accepted and rejected");
  require(errors.target < kMtpTolerance, "a verified row's logits left the FP64 reference");
  require(errors.head < kMtpTolerance, "the MTP head's second step's logits left the FP64 reference");
  // The runtime's own counts of that request.
  const model::HeadDraftCounts counts = model::RuntimeInstrumentation::headTotals(drafting.runtime());
  const auto total = [](const auto &values) { return std::accumulate(values.begin(), values.end(), uint64_t{0}); };
  require(counts.requests == 1 && total(counts.accepted) <= errors.accepted && counts.drafted[1] <= counts.drafted[0] &&
              counts.verified == counts.drafted && counts.accepted[0] && counts.accepted[1] <= counts.accepted[0] &&
              counts.accepted[0] < counts.verified[0],
          "the runtime's counts are not its cycles'");

  // Steps of two rows draft one token: the first step's logits.
  const MtpHarness::Decoded one = run(drafting, prompt, kCount / 2, 2);
  const MtpErrors first = mtpErrors(fixture, prompt, one);
  report("depth 1 (steps of 2 rows)", one, first);
  require(first.heads[0] && first.target < kMtpTolerance && first.head < kMtpTolerance,
          "the MTP head's first step's logits left the FP64 reference");

  // Greedy tokens without the head's weights or state, up to a near tie.
  {
    MtpHarness plain(*device, fixture, 0);
    const MtpHarness::Decoded off = run(plain, prompt, kCount, 1);
    require(off.cycles.size() == kCount, "a target without its MTP head laid more than its anchors");
    for (const MtpHarness::Decoded *other : {&on, &one}) {
      const size_t count = std::min(off.tokens.size(), other->tokens.size());
      const size_t at = static_cast<size_t>(
          std::mismatch(off.tokens.begin(), off.tokens.begin() + ptrdiff_t(count), other->tokens.begin()).first -
          off.tokens.begin());
      if (at == count) continue;
      const auto reference = fixture.forward(joined(prompt, std::span(off.tokens).first(at)), {});
      const double gap =
          std::fabs(reference.logits.back()[off.tokens[at]] - reference.logits.back()[other->tokens[at]]);
      require(gap < 2 * kMtpTolerance || reference.margins.back() < kMtpRoutingTie,
              "token " + std::to_string(at) + " differs from the decode without the head, " + std::to_string(gap) +
                  " apart in the FP64 reference: not a near tie");
      std::cout << "    same tokens as without the head up to a near tie at token " << at << " (" << gap << " apart)\n";
    }
  }

  // Past the ring: its oldest slots are written again, and the head attends
  // its window alone.
  {
    std::vector<uint32_t> longPrompt = prompt;
    while (longPrompt.size() < kMtpLongPrompt)
      longPrompt.push_back(nextToken(longPrompt.back(), fixture.layout.vocabularySize) ^ (longPrompt.size() % 7 == 0));
    const MtpHarness::Decoded past = run(drafting, longPrompt, 12, 3);
    const MtpErrors wrapped = mtpErrors(fixture, longPrompt, past);
    report("past the ring", past, wrapped);
    require(wrapped.heads[1] && wrapped.target < kMtpTolerance && wrapped.head < kMtpTolerance,
            "the MTP head's logits past its ring left the FP64 reference");
  }

  // A restored state brings the head's whole state back, and the decode after
  // it is the one without the restore, bit for bit.
  {
    constexpr uint32_t kPage = 8 * kv::kPageTokens; // the state's boundary, a page's end
    std::vector<uint32_t> paged = prompt;
    while (paged.size() < kPage + 20) paged.push_back(nextToken(paged.back(), fixture.layout.vocabularySize) ^ 1U);
    const auto size = static_cast<uint32_t>(paged.size());
    drafting.begin(id, paged, 16);
    static_cast<void>(drafting.prefill(id, paged, 0, kPage));
    const std::shared_ptr<const CompositeState> cached = drafting.runtime().snapshot(id);
    require(cached != nullptr, "the MTP test's state was not cached");
    const std::vector<uint8_t> atBoundary = drafting.state(id);
    static_cast<void>(drafting.prefill(id, paged, kPage, size));
    const std::vector<uint8_t> state = drafting.state(id);
    const MtpHarness::Decoded straight = drafting.decode(id, size, 16);
    drafting.runtime().end(id++);
    // Another prompt's rows fill the lane's pooled cells, both of them, so that
    // a state left behind is not taken for a restored one; on pages of its
    // own, as a restored lane attends the K/V its prefix's pages keep.
    const auto refillCells = [&] {
      drafting.usePagesApart(true);
      static_cast<void>(run(drafting, prompt, 4));
      drafting.usePagesApart(false);
    };
    const auto same = [&](const char *what, const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
      const std::string difference = stateDifference(fixture.layout, a, b);
      require(difference.empty(), std::string(what) + ": the MTP head's state differs in " + difference);
    };
    const auto finished = [](auto &ticket) {
      while (!ticket.ready()) std::this_thread::yield();
      return ticket.finish();
    };
    // Request `id` of `tokens` restored from `from` at `boundary`, its head
    // state there `expected`, then prefilled to its end and decoded; its
    // state at the prompt's end and its decode.
    const auto restored = [&](const char *what, const std::vector<uint32_t> &tokens, uint32_t boundary,
                              const std::shared_ptr<const CompositeState> &from, const std::vector<uint8_t> &expected) {
      refillCells();
      const auto end = static_cast<uint32_t>(tokens.size());
      drafting.begin(id, tokens, 16);
      if (const auto read = drafting.runtime().beginRestore(id, boundary, from, true, {}))
        require(finished(*read), std::string(what) + ": the state file's read failed");
      same(what, drafting.state(id), expected);
      drafting.runtime().setDraftContextPlan(id, planDraftContext(boundary, end, {}));
      static_cast<void>(drafting.prefill(id, tokens, boundary, end));
      std::pair<std::vector<uint8_t>, MtpHarness::Decoded> out{drafting.state(id), {}};
      out.second = drafting.decode(id, end, 16);
      drafting.runtime().end(id++);
      const MtpErrors from64 = mtpErrors(fixture, tokens, out.second);
      report(what, out.second, from64);
      require(from64.heads[1] && from64.target < kMtpTolerance && from64.head < kMtpTolerance,
              std::string(what) + ": the MTP head's logits left the FP64 reference");
      return out;
    };
    const auto asStraight = [&](const char *what, const std::shared_ptr<const CompositeState> &from) {
      const auto [again, decoded] = restored(what, paged, kPage, from, atBoundary);
      same(what, again, state);
      require(decoded.tokens == straight.tokens && decoded.cycles.size() == straight.cycles.size() &&
                  decoded.cycles.back().head == straight.cycles.back().head,
              std::string(what) + ": the MTP head drafts other chains than without the restore");
    };
    asStraight("restored from memory", cached);
    {
      const std::unique_ptr<StateOffload> write = cached->offload({});
      require(write && finished(*write), "the MTP test's state was not written to its file");
      asStraight("restored from the state file", write->state());
    }

    // A state captured inside a command's rows holds the rows before it, of
    // which the lane's own state after them all still holds each K/V row.
    drafting.begin(id, paged, 16);
    metal::AllocationFailure refusal{};
    auto reservation = drafting.runtime().reserveState(id, kPage, refusal);
    require(reservation != nullptr, "no room for the MTP test's inside state");
    const ModelStepResult whole = drafting.prefill(id, paged, 0, size, {{kPage, std::move(reservation)}});
    require(whole.capturedStates.size() == 1, "a prompt captured no state inside its rows");
    std::vector<uint8_t> uncut = drafting.state(id);
    drafting.runtime().end(id++);
    refillCells();
    drafting.begin(id, paged, 16);
    require(!drafting.runtime().beginRestore(id, kPage, whole.capturedStates[0], true, {}), "a state in memory was read");
    std::vector<uint8_t> inside = drafting.state(id);
    drafting.runtime().end(id++);
    const uint64_t rows = uint64_t{kPage - 1} * fixture.layout.mtpKvWidth() * sizeof(uint16_t);
    require(std::any_of(inside.begin(), inside.begin() + ptrdiff_t(rows), [](uint8_t byte) { return byte != 0; }) &&
                std::equal(inside.begin(), inside.begin() + ptrdiff_t(rows), uncut.begin()),
            "a state captured inside a prompt does not hold the MTP head's rows before it");
    static_cast<void>(restored("captured inside a prompt", paged, kPage, whole.capturedStates[0], inside));

    // States a decode captures where its rows reach a page's end, in a
    // reservation and staged as a reply: each is the lane's own after that
    // cycle, and a next turn restored from it drafts from the reply's rows.
    for (const bool reply : {false, true}) {
      drafting.begin(id, paged, kMtpMostTokens);
      static_cast<void>(drafting.prefill(id, paged, 0, size));
      MtpHarness::Capture capture{.boundary = (size / kv::kPageTokens + 1) * kv::kPageTokens, .reply = reply};
      const MtpHarness::Decoded turn = drafting.decode(id, size, 24, std::nullopt, Break::None, &capture);
      if (reply) {
        require(drafting.runtime().stagedReply(id) == capture.boundary, "a decode staged no reply state");
        capture.state = drafting.runtime().finishReply(id, [](uint64_t) {});
      }
      drafting.runtime().end(id++);
      require(capture.state != nullptr, "a decode captured no state");
      std::vector<uint32_t> next = joined(paged, turn.tokens);
      next.resize(capture.boundary);
      for (const uint32_t token : {9U, 77U, 150U, 31U}) next.push_back(token);
      static_cast<void>(restored(reply ? "staged by a decode as a reply" : "captured by a decode", next,
                                 capture.boundary, capture.state, capture.lane));
    }
  }

  // Negative controls: a rejected row folded into the target's Mamba-2 state
  // or kept in the head's ring must leave the references.
  const MtpHarness::Decoded folded = run(drafting, prompt, kCount, std::nullopt, Break::FoldRejected);
  const MtpErrors foldedErrors = mtpErrors(fixture, prompt, folded);
  report("control, rejected rows folded", folded, foldedErrors);
  require(foldedErrors.rejected && foldedErrors.target >= kMtpTolerance,
          "folding rejected rows kept every row within the tolerance: the test cannot see a broken rollback");
  const MtpHarness::Decoded kept = run(drafting, prompt, kCount, std::nullopt, Break::KeepRejectedInRing);
  const MtpErrors keptErrors = mtpErrors(fixture, prompt, kept);
  report("control, rejected row in the ring", kept, keptErrors);
  require(keptErrors.rejected && keptErrors.head >= kMtpTolerance && keptErrors.target < kMtpTolerance,
          "a rejected row in the head's ring kept its logits within the tolerance, or changed the target's");
  std::cout << "PASS Nemotron-H MTP head (FP64 logits at both steps, depth 2 as without it, ring wrap, restore, "
               "negative controls), "
            << fixture.name << '\n';
}

} // namespace

// METALLIB alone runs every suite, the MLX conversions' last; with mtp or
// mtp-mlx the MTP head's alone, of the Hugging Face or the MLX checkpoint.
// `references` in the metallib's place runs the MTP fixtures' FP64
// references, which need no device.
int main(int argc, char **argv) {
  const std::string_view suite = argc == 3 ? argv[2] : "";
  if (argc < 2 || argc > 3 || (argc == 3 && suite != "mtp" && suite != "mtp-mlx")) {
    std::cerr << "usage: " << argv[0] << " METALLIB [mtp|mtp-mlx] | references\n";
    return 2;
  }
  @autoreleasepool {
    try {
      if (argc == 2 && std::string_view(argv[1]) == "references") {
        testSyntheticEndToEndRuntime(nullptr, std::nullopt, Mtp::Head);
        testSyntheticEndToEndRuntime(nullptr, MixedBits{}, Mtp::Head);
        return EXIT_SUCCESS;
      }
      MetalBackend backend(argv[1]);
      if (suite.empty()) {
        testMamba2PrefillAndNorm(backend);
        testMamba2DecodeAndFold(backend);
        testUngatedRelu2Moe(backend);
        testNopeAttentionAndE5Norm(backend);
        testSyntheticEndToEndRuntime(&backend);
      }
      if (suite != "mtp-mlx") testSyntheticEndToEndRuntime(&backend, std::nullopt, Mtp::Head);
      if (suite.empty()) testSyntheticEndToEndRuntime(&backend, MixedBits{});
      if (suite != "mtp") testSyntheticEndToEndRuntime(&backend, MixedBits{}, Mtp::Head);
      return EXIT_SUCCESS;
    } catch (const std::exception &error) {
      std::cerr << "FAIL nemotron-h-metal: " << error.what() << '\n';
      return EXIT_FAILURE;
    }
  }
}

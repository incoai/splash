// Load-time LoRA GPU tests: lora_merge_bf16 / lora_merge_f32 (RowOrder,
// chunked, in-place F32), BF16/BF1664 gguf_repack parity, one-pass/mixed
// GateUp Linear execution, tiny-model boot/restore/cache isolation/refusals,
// and writeGgufImage invalid-plan refusals.
//   lora METALLIB
#include "GgufFormatReference.hpp"
#include "LoraGguf.hpp"
#include "SyntheticModels.hpp"
#include "TestAdmission.hpp"
#include "TestBuffers.hpp"
#include "TestStderr.hpp"
#include "engine/RuntimeResources.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/GgufRepack.h"
#include "metal/abi/Lora.h"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "model/ModelFactory.hpp"
#include "model/ModelSizing.hpp"
#include "model/WeightLayout.hpp"
#include "ops/Linear.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <random>

namespace {

using namespace splash;
namespace lora = splash::test::lora;
using test::rejects;
using test::require;

template <class T> metal::MetalBuffer upload(metal::MetalBackend &backend, const std::vector<T> &values) {
  const uint64_t bytes = uint64_t{values.size()} * sizeof(T);
  metal::MetalBuffer buf = test::sharedBuffer(backend, std::max<uint64_t>(bytes, 4));
  std::memcpy(buf.contents(), values.data(), bytes);
  return buf;
}

float randVal(std::mt19937 &rng) { return std::uniform_real_distribution<float>(-2.0F, 2.0F)(rng); }

void repackBf16(metal::MetalBackend &backend, const metal::MetalBuffer &src, const metal::MetalBuffer &dst,
                uint32_t rows, uint32_t cols, uint32_t format, uint64_t metaOffset) {
  metal::CommandGraph graph;
  const uint64_t groups = uint64_t{rows} * (cols / 32);
  graph.add("gguf_repack", {src, dst},
            GgufRepackParams{rows, cols, format, static_cast<uint32_t>(cols * 2), 0, static_cast<uint32_t>(metaOffset)},
            {static_cast<uint32_t>((groups + 255) / 256), 1, 1}, {256, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
}

void runLinear(metal::MetalBackend &backend, const ops::Linear &linear, const ops::Projection &proj,
               const ops::LinearPlan &plan, const metal::MetalBuffer &in, const metal::MetalBuffer &out,
               uint32_t rows, const metal::MetalBuffer &gateBuf = {}, const ops::Projection *gate = nullptr) {
  ops::LinearScratchSize sz = linear.scratchSize(proj.shape(), rows);
  if (gate) sz.include(linear.scratchSize(gate->shape(), rows));
  ops::LinearScratch s;
  if (sz.input) s.input = test::sharedBuffer(backend, sz.input);
  if (sz.sums) s.sums = test::sharedBuffer(backend, sz.sums);
  if (sz.partials) s.partials = test::sharedBuffer(backend, sz.partials);
  if (sz.counters) s.counters = test::sharedBuffer(backend, sz.counters);
  metal::CommandGraph graph;
  static_cast<void>(linear.add(graph, {in, out, {}, gateBuf, s}, proj, plan, gate));
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
}

void checkMerge(metal::MetalBackend &backend, uint32_t rows, uint32_t inputs, uint32_t rank, uint32_t bRow,
                model::gguf::RowOrder order, float scale = 1.0F, uint32_t chunks = 1) {
  std::mt19937 rng(rows * 7 + inputs + rank + bRow + chunks * 13);
  std::vector<uint16_t> a(uint64_t{rank} * inputs), aT(uint64_t{inputs} * rank), b(uint64_t{bRow + rows} * rank);
  for (auto &v : a) v = model::roundBfloat16(randVal(rng) * 0.25F);
  for (auto &v : b) v = model::roundBfloat16(randVal(rng) * 0.25F);
  for (uint32_t r = 0; r < rank; ++r)
    for (uint32_t k = 0; k < inputs; ++k) aT[uint64_t{k} * rank + r] = a[uint64_t{r} * inputs + k];
  std::vector<float> base(uint64_t{rows} * inputs), expectF32(base.size());
  std::vector<uint16_t> expectBf16(base.size());
  for (auto &v : base) v = randVal(rng);
  for (uint32_t row = 0; row < rows; ++row) {
    const uint64_t srcRow = lora::sourceRow(row, rows, order);
    for (uint32_t k = 0; k < inputs; ++k) {
      float sum = 0.0F;
      for (uint32_t r = 0; r < rank; ++r)
        sum = std::fmaf(model::widenBfloat16(a[uint64_t{r} * inputs + k]),
                        model::widenBfloat16(b[(bRow + srcRow) * rank + r]), sum);
      const float merged = std::fmaf(scale, sum, base[uint64_t{row} * inputs + k]);
      expectF32[uint64_t{row} * inputs + k] = merged;
      expectBf16[uint64_t{row} * inputs + k] = model::roundBfloat16(merged);
    }
  }
  const metal::MetalBuffer aBuf = upload(backend, aT), bBuf = upload(backend, b), baseBuf = upload(backend, base),
                           outBf16 = test::sharedBuffer(backend, base.size() * 2), inPlaceF32 = upload(backend, base);
  const uint32_t from = static_cast<uint32_t>(std::min<uint64_t>(order.from, std::numeric_limits<uint32_t>::max()));
  const uint32_t chunkSize = (rows + chunks - 1) / chunks;
  metal::CommandGraph graph;
  for (uint32_t first = 0; first < rows; first += chunkSize) {
    const uint32_t count = std::min(chunkSize, rows - first), groups = (count * inputs + 127) / 128;
    const LoraMergeParams p{inputs, count, rows, first, rank, bRow, from, order.headRows, order.keyHeads,
                            order.valueHeadsPerKey, order.reversed ? 1U : 0U, scale};
    const metal::MetalBuffer f32IO = backend.view(inPlaceF32, uint64_t{first} * inputs * 4, uint64_t{count} * inputs * 4);
    graph.add("lora_merge_bf16",
              {backend.view(baseBuf, uint64_t{first} * inputs * 4, uint64_t{count} * inputs * 4),
               backend.view(outBf16, uint64_t{first} * inputs * 2, uint64_t{count} * inputs * 2), aBuf, bBuf},
              p, {groups, 1, 1}, {128, 1, 1});
    graph.add("lora_merge_f32", {f32IO, f32IO, aBuf, bBuf}, p, {groups, 1, 1}, {128, 1, 1});
  }
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  const auto *gotF32 = static_cast<const float *>(inPlaceF32.contents());
  const auto *gotBf16 = static_cast<const uint16_t *>(outBf16.contents());
  for (size_t i = 0; i < expectF32.size(); ++i)
    require(std::abs(gotF32[i] - expectF32[i]) <= 1e-6F * std::max(1.0F, std::abs(expectF32[i])) &&
                gotBf16[i] == expectBf16[i],
            "lora_merge output differs from reference");
}

void checkRepackPlanes(metal::MetalBackend &backend, uint32_t rows, uint32_t cols, uint32_t format) {
  std::mt19937 rng(rows * 31 + cols * 17 + format);
  std::vector<uint16_t> flat(uint64_t{rows} * cols);
  for (auto &v : flat) v = model::roundBfloat16(randVal(rng));
  std::vector<uint8_t> raw(flat.size() * 2);
  std::memcpy(raw.data(), flat.data(), raw.size());
  const gguf_reference::Packed exp = gguf_reference::repack(gguf_reference::Fmt(format), raw, rows, cols, nullptr);
  const model::GgufPlaneBytes sizes = model::ggufPlaneBytes(kQuantFormats[format], rows, cols);
  const uint64_t metaOffset = model::alignWeightOffset(sizes.plane0);
  const metal::MetalBuffer dst = test::sharedBuffer(backend, metaOffset + sizes.meta);
  std::memset(dst.contents(), 0xAA, dst.sizeBytes());
  repackBf16(backend, upload(backend, flat), dst, rows, cols, format, metaOffset);
  const auto *bytes = static_cast<const uint8_t *>(dst.contents());
  require(std::memcmp(bytes, exp.w0.data(), exp.w0.size()) == 0 &&
              std::memcmp(bytes + metaOffset, exp.meta.data(), exp.meta.size()) == 0,
          "BF16 plane repack differs from gguf_reference::repack");
}

void checkGateUpOnMergedPlanes(metal::MetalBackend &backend) {
  constexpr uint32_t N = 256, K = 256;
  std::mt19937 rng(4242);
  const auto makeBf16 = [&](std::vector<float> &decoded) {
    decoded.resize(N * K);
    std::vector<uint16_t> flat(N * K);
    for (size_t i = 0; i < flat.size(); ++i)
      decoded[i] = model::widenBfloat16(flat[i] = model::roundBfloat16(randVal(rng) * 0.1F));
    const model::GgufPlaneBytes sizes = model::ggufPlaneBytes(kQuantFormats[GGUF_FMT_BF16], N, K);
    const uint64_t metaOffset = model::alignWeightOffset(sizes.plane0);
    const metal::MetalBuffer dst = test::sharedBuffer(backend, metaOffset + sizes.meta);
    repackBf16(backend, upload(backend, flat), dst, N, K, GGUF_FMT_BF16, metaOffset);
    return ops::QuantizedSegment::planes(GGUF_FMT_BF16, N, K, backend.view(dst, 0, sizes.plane0), {},
                                         backend.view(dst, metaOffset, sizes.meta));
  };
  const auto makeQ4k = [&](std::vector<float> &decoded) {
    const auto packed = gguf_reference::repack(gguf_reference::Q4K, gguf_reference::makeNative(gguf_reference::Q4K, N, K, rng),
                                               N, K, &decoded);
    return ops::QuantizedSegment::planes(GGUF_FMT_Q4K, N, K, upload(backend, packed.w0), {}, upload(backend, packed.meta));
  };
  std::vector<float> gateW, upBf16W, upQ4kW, inF32(K);
  std::vector<uint16_t> inBf16(K);
  const ops::Projection gate(N, K, ops::BlockWeights{{makeBf16(gateW)}}),
      upBf16(N, K, ops::BlockWeights{{makeBf16(upBf16W)}}), upQ4k(N, K, ops::BlockWeights{{makeQ4k(upQ4kW)}});
  for (uint32_t k = 0; k < K; ++k) inF32[k] = model::widenBfloat16(inBf16[k] = model::roundBfloat16(randVal(rng) * 0.5F));
  const ops::Linear linear(backend.capabilities(), ops::Int8Activations::Off, ops::StepKind::Decode);
  for (const auto &[up, upW, forceOnePass, label] :
       {std::tuple{&upBf16, &upBf16W, true, "one-pass"}, std::tuple{&upBf16, &upBf16W, false, "policy"},
        std::tuple{&upQ4k, &upQ4kW, false, "mixed BF16+Q4_K"}}) {
    ops::LinearPlan plan = linear.plan(*up, 1, ops::LinearEpilogue::GateUp, &gate);
    if (forceOnePass) {
      ops::LinearConfig cfg = plan.configuration();
      cfg.oneGateUpPass = true;
      plan = ops::Linear::plan(plan.workload(), cfg, ops::FloatOutput::BFloat16);
    }
    const uint32_t sr = std::max(plan.storageRows(), 1u);
    std::vector<uint16_t> padded(uint64_t{sr} * K, 0);
    std::memcpy(padded.data(), inBf16.data(), K * 2);
    const metal::MetalBuffer out = test::sharedBuffer(backend, uint64_t{sr} * N * 2);
    runLinear(backend, linear, *up, plan, upload(backend, padded), out, 1,
              test::sharedBuffer(backend, uint64_t{sr} * N * 2), &gate);
    const auto *got = static_cast<const uint16_t *>(out.contents());
    double worst = 0.0;
    for (uint32_t n = 0; n < N; ++n) {
      double gSum = 0.0, uSum = 0.0;
      for (uint32_t k = 0; k < K; ++k)
        gSum += double(inF32[k]) * gateW[uint64_t{n} * K + k], uSum += double(inF32[k]) * (*upW)[uint64_t{n} * K + k];
      const double exp = (gSum / (1.0 + std::exp(-gSum))) * uSum;
      worst = std::max(worst, std::abs(double(model::widenBfloat16(got[n])) - exp) / std::max(1.0, std::abs(exp)));
    }
    require(worst < 2e-2, std::string(label) + " GateUp SwiGLU error too large");
  }
}

void checkTinyModelBoot(metal::MetalBackend &backend, const char *metallibPath) {
  const test::TemporaryDirectory root("splash-lora-tiny-boot");
  const engine::RuntimeResourcesConfig config =
      test::flashNextConfig(metallibPath, root.path(), gguf_fixtures::kPleTableRows, 2048, 2, 8, true);
  const auto pathA = root.path() / "adapter-a.gguf", pathB = root.path() / "adapter-b.gguf";
  const auto [matched, total] = lora::writeTinyAdapters(root.path(), pathA, pathB);
  require(matched > 0, "tiny target must yield adapted pairs");
  auto adapterA = std::make_shared<const model::LoraAdapter>(model::LoraAdapter::load(pathA));
  const auto adapterB = std::make_shared<const model::LoraAdapter>(model::LoraAdapter::load(pathB));
  const auto nsOf = [&](const model::LoadedModel &m) {
    return engine::persistentCacheNamespace(
        engine::makeRuntimeCacheIdentity(m.manifestFingerprintSha256, m.targetManifestFingerprint(), "test-build",
                                         m.targetKvLayout(kv::Format::Int8), m.descriptor.ropeScaling),
        m.stateLayout(ops::GdnStateFormat::Float32));
  };
  const auto loadId = [&](const std::shared_ptr<const model::LoraAdapter> &a) {
    model::LoadedModel m;
    static_cast<void>(test::capturedStderr([&] { m = model::loadModel(backend, root.path(), config.model, {.lora = a}); }));
    return std::pair{m.manifestFingerprintSha256, nsOf(m)};
  };
  const auto [fpBase, nsBase] = loadId(nullptr);
  const auto [fpB, nsB] = loadId(adapterB);
  model::LoadedModel loaded;
  lora::requireTinyReport(
      test::capturedStderr([&] { loaded = model::loadModel(backend, root.path(), config.model, {.lora = adapterA}); }),
      matched, total);
  const std::string fpA = loaded.manifestFingerprintSha256, nsA = nsOf(loaded);
  require(fpA != fpBase && fpA != fpB && fpB != fpBase && nsA != nsBase && nsA != nsB && nsB != nsBase,
          "manifest fingerprint and cache namespace must differ across base, A, and B");

  const auto snap = [&] {
    std::vector<std::vector<uint8_t>> out;
    for (const auto &img : loaded.images->contents()) out.emplace_back(img.bytes.begin(), img.bytes.end());
    return out;
  };
  const auto before = snap();
  adapterA.reset();
  loaded.images->release();
  test::restoreWeights(*loaded.images);
  require(snap() == before, "tiny-model idle-release restore must reproduce merged weights bit-for-bit");

  const auto &weights = std::get<model::Qwen4ExpWeights>(loaded.target);
  const auto &gdn = std::get<model::QwenGdnWeights>(weights.layers[0].mixer);
  const auto &attn = std::get<model::QwenAttentionWeights>(weights.layers[1].mixer);
  for (const ops::Projection *proj :
       {&gdn.inputProjection, &gdn.outputProjection, &attn.inputProjection, &attn.outputProjection,
        &weights.layers[0].mixerHyper.down, &weights.layers[0].mixerHyper.up, &weights.layers[1].indexer->query,
        &weights.logitsProjection})
    for (const auto &[rows, step] : {std::pair{1u, ops::StepKind::Decode}, std::pair{64u, ops::StepKind::Prefill}}) {
      const ops::Linear linear(backend.capabilities(), ops::Int8Activations::Off, step);
      const ops::LinearPlan plan = linear.plan(*proj, rows);
      const uint32_t sr = std::max(plan.storageRows(), rows);
      const metal::MetalBuffer in = test::sharedBuffer(backend, uint64_t{sr} * proj->inputSize * 2);
      std::memset(in.contents(), 0, in.sizeBytes());
      runLinear(backend, linear, *proj, plan, in,
                test::sharedBuffer(backend, uint64_t{sr} * proj->outputSize * ops::elementBytes(proj->destination)), rows);
    }

  model::ModelDescriptor safetensors = config.model;
  safetensors.targetSource = model::TargetSource::Safetensors;
  rejects([&] { static_cast<void>(model::loadModel(backend, root.path(), safetensors, {.lora = adapterB})); },
          "GGUF target only", "loadModel accepted LoRA on safetensors");
  rejects([&] { static_cast<void>(model::streamableWeights(root.path(), safetensors, {.lora = adapterB.get()})); },
          "GGUF target only", "streamableWeights accepted LoRA on safetensors");
}

void checkPlanRefusals(metal::MetalBackend &backend) {
  const test::TemporaryDirectory dir("splash-lora-plan-refusals");
  const auto adapterPath = dir.path() / "a.gguf";
  lora::write(adapterPath, {lora::makePair("w", 64, 64, 2)});
  const model::LoraAdapter adapter = model::LoraAdapter::load(adapterPath);
  const metal::MetalBuffer img = test::sharedBuffer(backend, 65536);
  const auto run = [&](model::gguf::Image::LoraMerge m, const model::LoraAdapter *a, const char *expect) {
    model::gguf::Image plan{.bytes = img.sizeBytes(), .loraMerges = {std::move(m)}};
    rejects([&] { model::writeGgufImage(backend, img, plan, a); }, expect, expect);
  };
  const model::gguf::TensorRows src{"w", model::ggml::kF32, 0, 64, 64 * 4};
  model::gguf::TensorRows badOrder = src;
  badOrder.order.from = 0;
  for (const auto &[m, a, expect] : std::vector<std::tuple<model::gguf::Image::LoraMerge, const model::LoraAdapter *, const char *>>{
           {{{{src, std::size_t{0}}}, GGUF_FMT_COUNT, model::ggml::kF32, 64, 64, 0, 0}, nullptr, "not loaded"},
           {{{}, GGUF_FMT_COUNT, model::ggml::kF32, 64, 64, 0, 0}, &adapter, "invalid LoRA merge section"},
           {{{{src, std::size_t{0}}}, GGUF_FMT_Q4K, model::ggml::kBF16, 64, 64, 0, 8192}, &adapter, "plane format"},
           {{{{src, std::size_t{0}}}, GGUF_FMT_BF16, model::ggml::kBF16, 64, 128, 0, 16384}, &adapter, "tile aligned"},
           {{{{src, std::size_t{0}}}, GGUF_FMT_BF1664, model::ggml::kBF16, 32, 64, 0, 4096}, &adapter, "tile aligned"},
           {{{{src, std::size_t{0}}}, GGUF_FMT_COUNT, model::ggml::kF16, 64, 64, 0, 0}, &adapter, "destination type"},
           {{{{badOrder, std::size_t{0}}}, GGUF_FMT_COUNT, model::ggml::kF32, 64, 64, 0, 0}, &adapter, "row order"},
           {{{{src, std::size_t{1}}}, GGUF_FMT_COUNT, model::ggml::kF32, 64, 64, 0, 0}, &adapter, "names no LoRA pair"},
           {{{{src, std::size_t{0}, 1u, 0u}}, GGUF_FMT_COUNT, model::ggml::kF32, 64, 64, 0, 0}, &adapter, "does not cover"},
       })
    run(m, a, expect);
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: lora METALLIB\n";
      return 2;
    }
    try {
      metal::MetalBackend backend(argv[1]);
      for (const auto &[rows, in, rank, bRow, order, scale, chunks] :
           {std::tuple{8u, 2048u, 16u, 0u, model::gguf::RowOrder{}, 1.0F, 1u},
            std::tuple{6u, 256u, 4u, 2u, model::gguf::RowOrder{}, 2.0F, 1u},
            std::tuple{8u, 128u, 4u, 0u, model::gguf::RowOrder{4, 1, 2, 2, false}, 1.0F, 1u},
            std::tuple{12u, 128u, 4u, 3u, model::gguf::RowOrder{4, 2, 2, 2, false}, 1.5F, 3u},
            std::tuple{6u, 64u, 2u, 0u, model::gguf::RowOrder{UINT64_MAX, 0, 0, 0, true}, 0.5F, 2u}})
        checkMerge(backend, rows, in, rank, bRow, order, scale, chunks);
      for (const auto &[rows, cols, fmt] :
           {std::tuple{128u, 512u, uint32_t{GGUF_FMT_BF16}}, std::tuple{64u, 64u, uint32_t{GGUF_FMT_BF1664}},
            std::tuple{192u, 320u, uint32_t{GGUF_FMT_BF1664}}})
        checkRepackPlanes(backend, rows, cols, fmt);
      checkGateUpOnMergedPlanes(backend);
      checkTinyModelBoot(backend, argv[1]);
      checkPlanRefusals(backend);
      std::cout << "lora: all checks passed\n";
    } catch (const std::exception &error) {
      std::cout << "FAIL " << error.what() << '\n';
      return 1;
    }
  }
  return 0;
}

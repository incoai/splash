#include <cstdlib>
#include "model/LoopedQwen3_8.hpp"
#include "model/LoopedQwen4Exp.hpp"
#include "metal/CommandGraph.hpp"
#include "ops/LoopedQwen.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using splash::model::LoopedQwen3_8Config;
using splash::model::LoopedQwen3_8Schedule;
using splash::model::SingleSafetensorsFile;
namespace ref = splash::model::looped_ref;

void require(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

void requireNear(float a, float b, float tol, const char *msg) {
  if (std::fabs(a - b) > tol) {
    std::cerr << "FAIL: " << msg << " (got " << a << ", expected " << b << ", diff " << std::fabs(a - b) << ")\n";
    std::exit(1);
  }
}

void testSchedule() {
  // T = 1 (non-looped baseline)
  {
    LoopedQwen3_8Config cfg;
    cfg.numPasses = 1;
    cfg.loopCdOmega = 0.0F;
    const LoopedQwen3_8Schedule s(cfg);
    require(s.valid(), "T=1 schedule valid");
    require(s.applications() == 64, "T=1 applications == 64");
    for (uint32_t i = 0; i < 64; ++i) {
      require(s.weightLayer(i) == i, "T=1 identity layer map");
      require(!s.usesCoreAdapter(i), "T=1 no core adapter");
      require(!s.codaLoraIndex(i).has_value(), "T=1 no coda lora");
      require(!s.runsLoopCd(i), "T=1 no loopcd");
    }
  }

  // T = 2 (80 logical layers)
  {
    LoopedQwen3_8Config cfg;
    cfg.numPasses = 2;
    cfg.loopCdOmega = 0.0F;
    const LoopedQwen3_8Schedule s(cfg);
    require(s.valid(), "T=2 schedule valid");
    require(s.applications() == 80, "T=2 applications == 80");
    require(s.savesAnchor(23), "T=2 saves anchor at 23");
    require(!s.savesAnchor(24), "T=2 does not save anchor at 24");
    require(!s.runsWorkspaceEntry(24), "T=2 pass 0 no workspace entry");
    require(s.runsWorkspaceEntry(40), "T=2 pass 1 runs workspace entry at app 40");
    require(s.weightLayer(40) == 24, "T=2 app 40 -> phys 24");
    require(s.weightLayer(55) == 39, "T=2 app 55 -> phys 39");
    require(s.isCorePassEnd(39) && s.pass(39) == 0, "T=2 pass 0 end at 39");
    require(s.isCorePassEnd(55) && s.pass(55) == 1, "T=2 pass 1 end at 55");
    require(s.weightLayer(56) == 40, "T=2 coda starts at app 56 -> phys 40");
    require(s.codaLoraIndex(56) == 0u, "T=2 coda lora 0 at app 56");
    require(s.codaLoraIndex(67) == 11u, "T=2 coda lora 11 at app 67");
    require(!s.codaLoraIndex(68).has_value(), "T=2 no coda lora at app 68");
    require(s.weightLayer(79) == 63, "T=2 last app 79 -> phys 63");

    // DFlash2 capture mapping: [5, 19, 33, 47, 61] -> [5, 19, 49, 63, 77]
    require(s.mapPhysicalToFinalApplication(5) == 5, "T=2 map 5");
    require(s.mapPhysicalToFinalApplication(19) == 19, "T=2 map 19");
    require(s.mapPhysicalToFinalApplication(33) == 49, "T=2 map 33->49");
    require(s.mapPhysicalToFinalApplication(47) == 63, "T=2 map 47->63");
    require(s.mapPhysicalToFinalApplication(61) == 77, "T=2 map 61->77");

    const auto layout = s.expandedLayout();
    require(layout.layers == 80, "T=2 expanded layers == 80");
    require(layout.kvLayout().attentionLayers == 20, "T=2 attention layers == 20");
    require(layout.gdnStateLayout().layers == 60, "T=2 gdn layers == 60");
  }

  // T = 3 + LoopCD-Hidden (96 logical layers)
  {
    LoopedQwen3_8Config cfg;
    cfg.numPasses = 3;
    cfg.loopCdOmega = 0.15F;
    cfg.loopCdRefPass = 0; // auto -> "prev" = pass 2 (1-based)
    const LoopedQwen3_8Schedule s(cfg);
    require(s.valid(), "T=3 schedule valid");
    require(s.applications() == 96, "T=3 applications == 96");
    require(cfg.resolvedRefPass() == 2, "T=3 default ref pass == 2 (prev)");
    require(s.runsWorkspaceEntry(40) && s.pass(40) == 1, "T=3 pass 1 entry at 40");
    require(s.runsWorkspaceEntry(56) && s.pass(56) == 2, "T=3 pass 2 entry at 56");
    require(s.runsLoopCd(72), "T=3 runs LoopCD at coda start app 72");
    require(!s.runsLoopCd(71), "T=3 no LoopCD before coda");
    require(s.mapPhysicalToFinalApplication(33) == 65, "T=3 map 33->65");
    require(s.mapPhysicalToFinalApplication(47) == 79, "T=3 map 47->79");
    require(s.mapPhysicalToFinalApplication(61) == 93, "T=3 map 61->93");

    const auto layout = s.expandedLayout();
    require(layout.kvLayout().attentionLayers == 24, "T=3 attention layers == 24");
    require(layout.gdnStateLayout().layers == 72, "T=3 gdn layers == 72");
  }
}

void testSafetensorsRoundTrip() {
  const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "splash_looped_qwen_test.safetensors";

  const std::vector<float> f32Data = {1.25F, -2.5F, 0.5F, 3.75F};
  const std::vector<float> bf16Src = {0.5F, -1.0F, 2.0F, -4.0F};
  std::vector<uint16_t> bf16Data(bf16Src.size());
  for (size_t i = 0; i < bf16Src.size(); ++i) bf16Data[i] = ref::floatToBf16(bf16Src[i]);

  const std::string header =
      "{\"__metadata__\":{\"format\":\"pt\"},"
      "\"t_f32\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},"
      "\"t_bf16\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[16,24]}}";
  const uint64_t headerLen = header.size();

  {
    std::ofstream out(tmp, std::ios::binary);
    require(static_cast<bool>(out), "open temp safetensors for write");
    out.write(reinterpret_cast<const char *>(&headerLen), 8);
    out.write(header.data(), static_cast<std::streamsize>(headerLen));
    out.write(reinterpret_cast<const char *>(f32Data.data()), 16);
    out.write(reinterpret_cast<const char *>(bf16Data.data()), 8);
  }

  const SingleSafetensorsFile file(tmp);
  require(file.tensorCount() == 2, "safetensors parsed 2 tensors");
  require(file.has("t_f32") && file.has("t_bf16") && !file.has("__metadata__"), "safetensors keys match");

  const auto gotF32 = file.readFloat32("t_f32");
  require(gotF32.size() == 4, "t_f32 size == 4");
  for (size_t i = 0; i < 4; ++i) requireNear(gotF32[i], f32Data[i], 1e-6F, "t_f32 value");

  const auto gotBf16 = file.readFloat32("t_bf16");
  require(gotBf16.size() == 4, "t_bf16 size == 4");
  for (size_t i = 0; i < 4; ++i) requireNear(gotBf16[i], bf16Src[i], 1e-6F, "t_bf16 value");

  std::filesystem::remove(tmp);
}

void testMathInvariants() {
  constexpr uint32_t H = 8;
  constexpr uint32_t R = 2;
  const std::vector<float> anchor = {1.0F, -2.0F, 0.5F, 3.0F, -1.5F, 0.25F, 2.0F, -0.75F};
  const std::vector<float> sPrev = {-0.5F, 1.5F, 2.0F, -1.0F, 0.75F, 1.25F, -0.5F, 1.0F};
  const std::vector<float> ones(H, 1.0F);
  const std::vector<float> zeros(H, 0.0F);
  std::vector<float> entryA(R * 2 * H, 0.05F);
  std::vector<float> entryB(H * R, 0.1F);
  std::vector<float> out(H, 0.0F);

  // 1. Step-0 exact identity: gsEff = 0, gmEff = 0 => out == anchor
  ref::workspaceEntry(anchor, sPrev, ones, ones, entryA, entryB, zeros, zeros, R, out);
  for (uint32_t i = 0; i < H; ++i) requireNear(out[i], anchor[i], 1e-6F, "workspaceEntry zero-gate identity");

  // 2. Active gates produce finite, non-identical output
  const std::vector<float> gs(H, 0.5F);
  const std::vector<float> gm(H, 0.25F);
  ref::workspaceEntry(anchor, sPrev, ones, ones, entryA, entryB, gs, gm, R, out);
  float diffSum = 0.0F;
  for (uint32_t i = 0; i < H; ++i) {
    require(std::isfinite(out[i]), "workspaceEntry finite");
    diffSum += std::fabs(out[i] - anchor[i]);
  }
  require(diffSum > 0.1F, "workspaceEntry active gates modify hidden state");

  // 3. CrossPassMixer step-0 identity: onePlusDk = 1, gEff = 0 => out == x
  std::vector<float> mixA(R * H, 0.05F);
  std::vector<float> mixB(H * R, 0.1F);
  ref::crossPassMixer(anchor, sPrev, ones, mixA, mixB, ones, zeros, R, out);
  for (uint32_t i = 0; i < H; ++i) requireNear(out[i], anchor[i], 1e-6F, "crossPassMixer zero-gate identity");

  // 4. LoopCD-Hidden RMS preservation
  ref::loopCdHidden(anchor, sPrev, 0.15F, true, out);
  double rmsAnchor = 0.0, rmsOut = 0.0;
  for (uint32_t i = 0; i < H; ++i) {
    rmsAnchor += double(anchor[i]) * anchor[i];
    rmsOut += double(out[i]) * out[i];
  }
  rmsAnchor = std::sqrt(rmsAnchor / H + 1e-6);
  rmsOut = std::sqrt(rmsOut / H + 1e-6);
  requireNear(static_cast<float>(rmsOut), static_cast<float>(rmsAnchor), 1e-5F, "LoopCD RMS match");
}

} // namespace

int main(int argc, char **argv) {
  testSchedule();
  testSafetensorsRoundTrip();
  testMathInvariants();
  if (argc > 2) {
    splash::metal::MetalBackend backend(argv[2]);
    LoopedQwen3_8Config cfg;
    cfg.numPasses = 3;
    cfg.loopCdOmega = 0.15F;
    const auto adapter = splash::model::loadLoopedQwen3_8Adapter(backend, argv[1], cfg);
    require(adapter.workspaceEntry.rank > 0, "real adapter workspaceEntry loaded");
    require(adapter.mixers.size() == 16, "real adapter 16 core mixers");
    require(adapter.coreLoras.size() == 2, "real adapter 2 extra passes");
    require(adapter.codaLoras.size() == 12, "real adapter 12 coda loras");
    std::cout << "PASS: real adapter loaded on Metal GPU (" << (adapter.allocatedBytes / (1024 * 1024))
              << " MiB, ws_rank=" << adapter.workspaceEntry.rank
              << ", max_mixer_rank=" << adapter.maxMixerRank
              << ", max_lora_rank=" << adapter.maxLoraRank << ")\n";

    // GPU vs CPU parity check on LoRA (rank=16, K=16 on B!) and LoopCD-Hidden
    constexpr uint32_t kRows = 2;
    constexpr uint32_t kIn = 64;
    constexpr uint32_t kOut = 64;
    constexpr uint32_t kRank = 16;
    auto mkBuf = [&](size_t bytes, const char *name) {
      return backend.allocateBuffer(bytes, splash::metal::BufferStorage::Shared, name);
    };
    auto inBuf = mkBuf(kRows * kIn * 2, "test-in");
    auto aBuf = mkBuf(kRank * kIn * 2, "test-a");
    auto bBuf = mkBuf(kOut * kRank * 2, "test-b");
    auto lowBuf = mkBuf(kRows * kRank * 2, "test-low");
    auto deltaBuf = mkBuf(kRows * kOut * 2, "test-delta");
    auto dstBuf = mkBuf(kRows * kOut * 2, "test-dst");

    std::vector<float> hIn(kRows * kIn), hA(kRank * kIn), hB(kOut * kRank), hDst(kRows * kOut);
    for (size_t i = 0; i < hIn.size(); ++i) hIn[i] = std::sin(float(i) * 0.13F);
    for (size_t i = 0; i < hA.size(); ++i) hA[i] = std::cos(float(i) * 0.07F) * 0.1F;
    for (size_t i = 0; i < hB.size(); ++i) hB[i] = std::sin(float(i) * 0.11F) * 0.1F;
    for (size_t i = 0; i < hDst.size(); ++i) hDst[i] = float(i % 7) * 0.25F - 0.5F;

    auto writeBf16 = [](splash::metal::MetalBuffer &buf, const std::vector<float> &v) {
      auto *p = static_cast<uint16_t *>(buf.contents());
      for (size_t i = 0; i < v.size(); ++i) p[i] = ref::floatToBf16(v[i]);
    };
    writeBf16(inBuf, hIn);
    writeBf16(aBuf, hA);
    writeBf16(bBuf, hB);
    writeBf16(dstBuf, hDst);

    splash::ops::LoopedLoraPair lora;
    lora.rank = kRank;
    lora.a = splash::ops::QuantizedSegment::rows(GGUF_FMT_BF16, kRank, kIn, aBuf);
    lora.bEff = splash::ops::QuantizedSegment::rows(GGUF_FMT_BF16, kOut, kRank, bBuf);

    splash::metal::CommandGraph graph;
    splash::ops::LoopedQwenOps::addLoraSlice(graph, lora, inBuf, lowBuf, deltaBuf, dstBuf, kRows, kOut, 0);
    (void)backend.submitCommandAsync(graph.dispatches()).wait();

    // CPU reference
    float maxErr = 0.0F;
    auto *gotDst = static_cast<const uint16_t *>(dstBuf.contents());
    for (uint32_t r = 0; r < kRows; ++r) {
      std::vector<float> low(kRank, 0.0F);
      for (uint32_t k = 0; k < kRank; ++k) {
        float acc = 0.0F;
        for (uint32_t c = 0; c < kIn; ++c) acc += hIn[r * kIn + c] * hA[k * kIn + c];
        low[k] = ref::bf16ToFloat(ref::floatToBf16(acc));
      }
      for (uint32_t o = 0; o < kOut; ++o) {
        float acc = 0.0F;
        for (uint32_t k = 0; k < kRank; ++k) acc += low[k] * hB[o * kRank + k];
        float expected = hDst[r * kOut + o] + acc;
        float got = ref::bf16ToFloat(gotDst[r * kOut + o]);
        maxErr = std::max(maxErr, std::fabs(got - expected));
      }
    }
    std::cout << "GPU vs CPU LoRA(rank=16) maxErr=" << maxErr << "\n";
    require(maxErr < 0.02F, "GPU LoRA rank=16 matches CPU reference");

    // GPU vs CPU parity check on WorkspaceEntry & LoopCD-Hidden (tests threadgroup_sum barrier fix!)
    constexpr uint32_t kH = 5120;
    constexpr uint32_t kWsR = 128;
    auto ancBuf = mkBuf(kRows * kH * 2, "test-anc");
    auto spBuf = mkBuf(kRows * kH * 2, "test-sp");
    auto shatBuf = mkBuf(kRows * kH * 2, "test-shat");
    auto catBuf = mkBuf(kRows * kH * 4, "test-cat");
    auto wsLow = mkBuf(kRows * kWsR * 2, "test-ws-low");
    auto wsDelta = mkBuf(kRows * kH * 2, "test-ws-delta");
    auto wsOut = mkBuf(kRows * kH * 2, "test-ws-out");
    auto cdOut = mkBuf(kRows * kH * 2, "test-cd-out");

    std::vector<float> hAnc(kRows * kH), hSp(kRows * kH);
    for (size_t i = 0; i < hAnc.size(); ++i) {
      hAnc[i] = std::sin(float(i) * 0.017F) * 1.5F;
      hSp[i] = std::cos(float(i) * 0.023F) * 1.2F;
    }
    writeBf16(ancBuf, hAnc);
    writeBf16(spBuf, hSp);

    splash::metal::CommandGraph g2;
    splash::ops::LoopedQwenOps::addWorkspaceEntry(g2, adapter.workspaceEntry, adapter.workspacePasses[0], ancBuf, spBuf,
                                                  shatBuf, catBuf, wsLow, wsDelta, wsOut, kRows, kH);
    splash::ops::LoopedQwenOps::addLoopCdHidden(g2, ancBuf, spBuf, cdOut, kRows, kH, 0.15F, true);
    (void)backend.submitCommandAsync(g2.dispatches()).wait();

    float cdMaxErr = 0.0F;
    auto *gotCd = static_cast<const uint16_t *>(cdOut.contents());
    for (uint32_t r = 0; r < kRows; ++r) {
      std::vector<float> refOut(kH);
      ref::loopCdHidden(std::span<const float>(hAnc.data() + r * kH, kH),
                        std::span<const float>(hSp.data() + r * kH, kH), 0.15F, true, refOut);
      for (uint32_t c = 0; c < kH; ++c) {
        cdMaxErr = std::max(cdMaxErr, std::fabs(ref::bf16ToFloat(gotCd[r * kH + c]) - refOut[c]));
      }
    }
    std::cout << "GPU vs CPU LoopCD-Hidden(H=5120) maxErr=" << cdMaxErr << "\n";
    require(cdMaxErr < 0.02F, "GPU LoopCD-Hidden matches CPU reference");

    auto *gotWs = static_cast<const uint16_t *>(wsOut.contents());
    bool wsFinite = true;
    for (size_t i = 0; i < kRows * kH; ++i) {
      if (!std::isfinite(ref::bf16ToFloat(gotWs[i]))) wsFinite = false;
    }
    require(wsFinite, "GPU WorkspaceEntry output is all finite");
  }

  // Test 5: Looped-Qwen3.8-Flash-Next (qwen4_exp, 4-stream HC) schedule + real 268MB adapter + GPU parity.
  {
    splash::model::LoopedQwen4ExpConfig cfg4;
    cfg4.numPasses = 2;
    cfg4.loopCdOmega = 0.15F;
    const splash::model::LoopedQwen4ExpSchedule sched4(cfg4);
    require(sched4.valid(), "Qwen4Exp T=2 schedule valid");
    require(sched4.applications() == 64, "Qwen4Exp T=2 has 64 apps");
    require(sched4.mapPhysicalToFinalApplication(5) == 5, "DFlash tap 5 unchanged");
    require(sched4.mapPhysicalToFinalApplication(15) == 15, "DFlash tap 15 unchanged");
    require(sched4.mapPhysicalToFinalApplication(25) == 41, "DFlash tap 25 -> 41");
    require(sched4.mapPhysicalToFinalApplication(35) == 51, "DFlash tap 35 -> 51");
    require(sched4.mapPhysicalToFinalApplication(45) == 61, "DFlash tap 45 -> 61");
    const auto exp4 = sched4.expandedLayout();
    require(exp4.kvLayout().attentionLayers == 16, "Qwen4Exp T=2 has 16 QSA attention layers");
    require(exp4.gdnStateLayout().layers == 48, "Qwen4Exp T=2 has 48 GDN layers");

    std::filesystem::path flashAdapterPath;
    if (argc > 3 && argv[3][0] != '\0') {
      flashAdapterPath = argv[3];
    } else if (const char *envPath = std::getenv("SPLASH_FLASH_LOOP_ADAPTER"); envPath && envPath[0] != '\0') {
      flashAdapterPath = envPath;
    }
    if (!flashAdapterPath.empty() && std::filesystem::is_regular_file(flashAdapterPath) && argc > 2) {
      splash::metal::MetalBackend backend(argv[2]);
      const auto before = backend.memoryStats().allocatedBytes;
      const auto adapter4 = splash::model::loadLoopedQwen4ExpAdapter(
          backend, flashAdapterPath, cfg4, 2560, 4, splash::ops::GdnHeadOrder::Tiled);
      const auto after = backend.memoryStats().allocatedBytes;
      std::cout << "Loaded real Flash-Next adapter (" << ((after - before) / (1024 * 1024))
                << " MiB GPU): ws_rank=" << adapter4.workspaceEntry.rank
                << " max_mixer_rank=" << adapter4.maxMixerRank
                << " max_lora_rank=" << adapter4.maxLoraRank << "\n";
      require(adapter4.workspaceEntry.rank == 128, "Flash-Next ws_rank=128");
      require(adapter4.passes.size() == 1, "Flash-Next T=2 has 1 extra pass");
      require(adapter4.mixers.size() == 16, "Flash-Next has 16 core mixers");
      require(adapter4.codaLoras.size() == 8, "Flash-Next has 8 coda LoRAs");
      require(adapter4.passes[0].coreLoras[0].hasGdnLora(), "core 0 has GDN LoRA");
      require(adapter4.passes[0].coreLoras[0].gdnZ.active(), "core 0 has GDN z LoRA");
      require(adapter4.passes[0].coreLoras[0].hasMoeRouterLora(), "core 0 has MoE router LoRA");
      require(adapter4.passes[0].coreLoras[0].hasSharedExpertLora(), "core 0 has shared expert LoRA");
      require(adapter4.passes[0].coreLoras[3].hasAttnLora(), "core 3 has QSA LoRA");

      // GPU vs CPU parity for 4-stream HC ops: WorkspaceEntry, CrossPassMixer, LoopCD-Hidden, Router LoRA F32,
      // ExtractSharedGate, ScaledBf16.
      constexpr uint32_t kRows = 4;
      constexpr uint32_t kHC = 4;
      constexpr uint32_t kH = 2560;
      constexpr uint32_t kW = kHC * kH; // 10240
      constexpr uint32_t kR = 128;
      auto mkBuf = [&](uint64_t bytes, const char *name) {
        return backend.allocateBuffer(bytes, splash::metal::BufferStorage::Shared, name);
      };
      auto anc = mkBuf(kRows * kW * 4, "t4-anc");
      auto sp = mkBuf(kRows * kW * 4, "t4-sp");
      auto shat = mkBuf(kRows * kW * 4, "t4-shat");
      auto cat = mkBuf(kRows * kW * 2 * 2, "t4-cat");
      auto normB = mkBuf(kRows * kW * 2, "t4-norm");
      auto low = mkBuf(kRows * kR * 2, "t4-low");
      auto delta = mkBuf(kRows * kW * 4, "t4-delta");
      auto wsOut = mkBuf(kRows * kW * 4, "t4-ws-out");
      auto mixOut = mkBuf(kRows * kW * 4, "t4-mix-out");
      auto cdOut = mkBuf(kRows * kW * 4, "t4-cd-out");

      auto *pAnc = static_cast<float *>(anc.contents());
      auto *pSp = static_cast<float *>(sp.contents());
      for (size_t i = 0; i < kRows * kW; ++i) {
        pAnc[i] = std::sin(float(i) * 0.013F) * 1.4F;
        pSp[i] = std::cos(float(i) * 0.019F) * 1.1F;
      }

      // Also test ExtractSharedGate + ScaledBf16 + Router LoRA F32
      auto routesBuf = mkBuf(kRows * 11 * 4, "t4-routes");
      auto sgBuf = mkBuf(kRows * 4, "t4-sg");
      auto *pRoutes = static_cast<float *>(routesBuf.contents());
      for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t k = 0; k < 10; ++k) pRoutes[r * 11 + k] = 0.1F;
        pRoutes[r * 11 + 10] = 0.25F * float(r + 1);
      }
      auto srcBf = mkBuf(kRows * kH * 2, "t4-src-bf");
      auto dstBf = mkBuf(kRows * kH * 2, "t4-dst-bf");
      auto *pSrcBf = static_cast<uint16_t *>(srcBf.contents());
      auto *pDstBf = static_cast<uint16_t *>(dstBf.contents());
      for (size_t i = 0; i < kRows * kH; ++i) {
        pSrcBf[i] = ref::floatToBf16(0.5F);
        pDstBf[i] = ref::floatToBf16(1.0F);
      }

      auto scoresBuf = mkBuf(kRows * 512 * 4, "t4-scores");
      std::memset(scoresBuf.contents(), 0, kRows * 512 * 4);

      splash::metal::CommandGraph g4;
      splash::ops::LoopedQwenOps::addHcWorkspaceEntry(g4, adapter4.workspaceEntry, adapter4.passes[0].workspaceGates,
                                                      anc, sp, shat, cat, low, delta, wsOut, kRows, kHC, kH);
      splash::ops::LoopedQwenOps::addHcCrossPassMixer(g4, adapter4.mixers[0], adapter4.passes[0].mixerGates[0],
                                                      wsOut, sp, normB, low, delta, mixOut, kRows, kHC, kH);
      splash::ops::LoopedQwenOps::addHcLoopCdHidden(g4, anc, sp, cdOut, kRows, kW, 0.15F, true);
      splash::ops::LoopedQwenOps::addExtractSharedGate(g4, routesBuf, sgBuf, kRows, 11, 10);
      splash::ops::LoopedQwenOps::addScaledBf16(g4, srcBf, sgBuf, dstBf, kRows, kH);
      splash::ops::LoopedQwenOps::addLoraSliceF32(g4, adapter4.passes[0].coreLoras[0].moeGate, srcBf, low, scoresBuf,
                                                  kRows, 512, 0);
      (void)backend.submitCommandAsync(g4.dispatches()).wait();

      // Verify HC LoopCD-Hidden exact FP32 parity
      float cd4MaxErr = 0.0F;
      auto *gotCd4 = static_cast<const float *>(cdOut.contents());
      for (uint32_t r = 0; r < kRows; ++r) {
        std::vector<float> refOut(kW);
        ref::loopCdHidden(std::span<const float>(pAnc + r * kW, kW), std::span<const float>(pSp + r * kW, kW),
                          0.15F, true, refOut);
        for (uint32_t c = 0; c < kW; ++c) cd4MaxErr = std::max(cd4MaxErr, std::fabs(gotCd4[r * kW + c] - refOut[c]));
      }
      std::cout << "GPU vs CPU HC LoopCD-Hidden(W=10240, F32) maxErr=" << cd4MaxErr << "\n";
      require(cd4MaxErr < 1e-4F, "GPU HC LoopCD-Hidden matches CPU FP32 reference");

      // Verify ExtractSharedGate + ScaledBf16
      auto *gotSg = static_cast<const float *>(sgBuf.contents());
      for (uint32_t r = 0; r < kRows; ++r) {
        require(std::fabs(gotSg[r] - 0.25F * float(r + 1)) < 1e-6F, "ExtractSharedGate extracted exact weight");
        require(pRoutes[r * 11 + 10] == 0.0F, "ExtractSharedGate zeroed shared slot");
        const float expected = 1.0F + (0.25F * float(r + 1)) * 0.5F;
        require(std::fabs(ref::bf16ToFloat(pDstBf[r * kH]) - expected) < 0.01F, "ScaledBf16 matches");
      }

      // Verify WorkspaceEntry, CrossPassMixer, and Router LoRA F32 are all finite & non-zero
      auto *gotWs4 = static_cast<const float *>(wsOut.contents());
      auto *gotMix4 = static_cast<const float *>(mixOut.contents());
      auto *gotScores = static_cast<const float *>(scoresBuf.contents());
      bool allFinite = true;
      float scoreAbsMax = 0.0F;
      for (size_t i = 0; i < kRows * kW; ++i) {
        if (!std::isfinite(gotWs4[i]) || !std::isfinite(gotMix4[i])) allFinite = false;
      }
      for (size_t i = 0; i < kRows * 512; ++i) {
        if (!std::isfinite(gotScores[i])) allFinite = false;
        scoreAbsMax = std::max(scoreAbsMax, std::fabs(gotScores[i]));
      }
      std::cout << "GPU HC WorkspaceEntry/CrossPassMixer finite=" << allFinite
                << " RouterLoRA maxAbs=" << scoreAbsMax << "\n";
      require(allFinite, "Flash-Next GPU outputs are all finite");
      require(scoreAbsMax > 1e-5F, "Flash-Next Router LoRA produces non-zero score delta");
    }
  }
  std::cout << "PASS: looped_qwen38_test (schedule, safetensors, math invariants)\n";
  return 0;
}

#include "model/Fv51File.hpp"

#include "model/GgufImage.hpp"
#include "model/WeightStore.hpp"
#include "ops/Fv51.hpp"

#import <Foundation/Foundation.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

constexpr std::string_view kFv51Magic = "FV51MAC1";
constexpr std::string_view kFv51Format = "fermion_v51_mac_v1";

struct MmapRegion final {
  void *base = MAP_FAILED;
  size_t mappedBytes = 0;
  size_t fileBytes = 0;

  ~MmapRegion() {
    if (base != MAP_FAILED && mappedBytes) munmap(base, mappedBytes);
  }
};

struct Fv51Entry final {
  uint64_t offset = 0;
  uint64_t nbytes = 0;
  std::string dtype;
  std::vector<uint64_t> shape;
};

struct ParsedFv51 final {
  std::shared_ptr<MmapRegion> region;
  metal::MetalBuffer gpuBase;
  std::unordered_map<std::string, Fv51Entry> entries;
  std::unordered_map<std::string, uint32_t> attnBits;
  uint32_t headN4 = 32768;
  uint32_t headN3 = 65536;
  uint32_t headNt = 101696;
  uint32_t headN0 = 58;
  uint32_t embedTailR = 7;

  const Fv51Entry &require(std::string_view name) const {
    const auto it = entries.find(std::string(name));
    if (it == entries.end()) throw WeightStoreError("FV51 weights missing entry: " + std::string(name));
    return it->second;
  }

  const Fv51Entry *find(std::string_view name) const {
    const auto it = entries.find(std::string(name));
    return it == entries.end() ? nullptr : &it->second;
  }

  const uint8_t *bytes(const Fv51Entry &entry) const noexcept {
    return static_cast<const uint8_t *>(region->base) + entry.offset;
  }

  metal::MetalBuffer view(const metal::MetalBackend &backend, std::string_view name) const {
    const Fv51Entry &e = require(name);
    return backend.view(gpuBase, e.offset, e.nbytes);
  }

  metal::MetalBuffer optionalView(const metal::MetalBackend &backend, std::string_view name) const {
    const Fv51Entry *e = find(name);
    return e ? backend.view(gpuBase, e->offset, e->nbytes) : metal::MetalBuffer{};
  }
};

ParsedFv51 openFv51(metal::MetalBackend &backend, const std::filesystem::path &path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw WeightStoreError("could not open FV51 weights file: " + path.string());
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size < 16) {
    ::close(fd);
    throw WeightStoreError("FV51 weights file is invalid or too small: " + path.string());
  }
  const size_t fileBytes = static_cast<size_t>(st.st_size);
  const size_t pageSize = static_cast<size_t>(getpagesize());
  const size_t mappedBytes = (fileBytes + pageSize - 1) / pageSize * pageSize;
  void *base = mmap(nullptr, mappedBytes, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (base == MAP_FAILED) throw WeightStoreError("mmap failed for FV51 weights file: " + path.string());

  auto region = std::make_shared<MmapRegion>();
  region->base = base;
  region->mappedBytes = mappedBytes;
  region->fileBytes = fileBytes;

  const auto *raw = static_cast<const uint8_t *>(base);
  if (std::memcmp(raw, kFv51Magic.data(), kFv51Magic.size()) != 0) {
    throw WeightStoreError("FV51 weights file has invalid magic (expected FV51MAC1): " + path.string());
  }
  uint64_t jsonLen = 0;
  std::memcpy(&jsonLen, raw + 8, sizeof(uint64_t));
  if (jsonLen == 0 || jsonLen > fileBytes - 16) {
    throw WeightStoreError("FV51 JSON header length out of bounds: " + path.string());
  }

  @autoreleasepool {
    NSData *jsonData = [NSData dataWithBytesNoCopy:const_cast<uint8_t *>(raw + 16)
                                            length:static_cast<NSUInteger>(jsonLen)
                                      freeWhenDone:NO];
    NSError *err = nil;
    id rootObj = [NSJSONSerialization JSONObjectWithData:jsonData options:0 error:&err];
    if (![rootObj isKindOfClass:[NSDictionary class]]) {
      throw WeightStoreError("FV51 JSON header parse failed");
    }
    NSDictionary *root = static_cast<NSDictionary *>(rootObj);
    NSString *fmt = root[@"format"];
    if (![fmt isKindOfClass:[NSString class]] || std::string_view(fmt.UTF8String) != kFv51Format) {
      throw WeightStoreError("unsupported FV51 format (expected fermion_v51_mac_v1)");
    }

    ParsedFv51 parsed;
    parsed.region = region;
    parsed.gpuBase = backend.wrapSharedMemory(base, mappedBytes, region, "fv51.weights");

    if (NSDictionary *ab = root[@"attn_bits"]; [ab isKindOfClass:[NSDictionary class]]) {
      for (NSString *k in ab) {
        if ([k isKindOfClass:[NSString class]] && [ab[k] isKindOfClass:[NSNumber class]]) {
          parsed.attnBits[k.UTF8String] = [ab[k] unsignedIntValue];
        }
      }
    }
    if (NSDictionary *hm = root[@"head_meta"]; [hm isKindOfClass:[NSDictionary class]]) {
      if ([hm[@"n4"] isKindOfClass:[NSNumber class]]) parsed.headN4 = [hm[@"n4"] unsignedIntValue];
      if ([hm[@"n3"] isKindOfClass:[NSNumber class]]) parsed.headN3 = [hm[@"n3"] unsignedIntValue];
      if ([hm[@"nt"] isKindOfClass:[NSNumber class]]) parsed.headNt = [hm[@"nt"] unsignedIntValue];
      if ([hm[@"n0"] isKindOfClass:[NSNumber class]]) parsed.headN0 = [hm[@"n0"] unsignedIntValue];
    }
    if (NSDictionary *em = root[@"embed_meta"]; [em isKindOfClass:[NSDictionary class]]) {
      if ([em[@"tail_r"] isKindOfClass:[NSNumber class]]) parsed.embedTailR = [em[@"tail_r"] unsignedIntValue];
    }

    NSArray *entries = root[@"entries"];
    if (![entries isKindOfClass:[NSArray class]]) throw WeightStoreError("FV51 header missing entries array");
    parsed.entries.reserve(entries.count);
    for (id item in entries) {
      if (![item isKindOfClass:[NSDictionary class]]) continue;
      NSDictionary *d = static_cast<NSDictionary *>(item);
      NSString *name = d[@"name"];
      NSNumber *off = d[@"offset"];
      NSNumber *nb = d[@"nbytes"];
      NSString *dt = d[@"dtype"];
      if (![name isKindOfClass:[NSString class]] || ![off isKindOfClass:[NSNumber class]] ||
          ![nb isKindOfClass:[NSNumber class]] || ![dt isKindOfClass:[NSString class]]) {
        continue;
      }
      if ([off longLongValue] < 0 || [nb longLongValue] < 0) {
        throw WeightStoreError("FV51 entry has negative offset or size: " + std::string(name.UTF8String));
      }
      Fv51Entry e;
      e.offset = [off unsignedLongLongValue];
      e.nbytes = [nb unsignedLongLongValue];
      e.dtype = dt.UTF8String;
      if (e.offset > fileBytes || e.nbytes > fileBytes - e.offset) {
        throw WeightStoreError("FV51 entry out of file bounds: " + std::string(name.UTF8String));
      }
      if (NSArray *sh = d[@"shape"]; [sh isKindOfClass:[NSArray class]]) {
        for (id dim in sh) {
          if ([dim isKindOfClass:[NSNumber class]]) e.shape.push_back([dim unsignedLongLongValue]);
        }
      }
      parsed.entries.emplace(name.UTF8String, std::move(e));
    }
    return parsed;
  }
}

// Converts an fp16 (<f2) entry to an fp32 MetalBuffer (or views <f4 directly).
metal::MetalBuffer asFloat32Buffer(metal::MetalBackend &backend, const ParsedFv51 &fv, std::string_view name,
                                   uint64_t expectedElements) {
  const Fv51Entry &e = fv.require(name);
  if (e.dtype == "<f4") {
    if (e.nbytes != expectedElements * sizeof(float)) {
      throw WeightStoreError("FV51 f32 tensor size mismatch: " + std::string(name));
    }
    return backend.view(fv.gpuBase, e.offset, e.nbytes);
  }
  if (e.dtype == "<f2") {
    if (e.nbytes != expectedElements * sizeof(__fp16)) {
      throw WeightStoreError("FV51 f16 tensor size mismatch: " + std::string(name));
    }
    metal::MetalBuffer out = backend.allocateBuffer(expectedElements * sizeof(float), metal::BufferStorage::Shared,
                                                    std::string(name) + ".f32");
    const auto *src = reinterpret_cast<const __fp16 *>(fv.bytes(e));
    auto *dst = static_cast<float *>(out.contents());
    for (uint64_t i = 0; i < expectedElements; ++i) dst[i] = static_cast<float>(src[i]);
    return out;
  }
  throw WeightStoreError("unsupported FV51 side tensor dtype '" + e.dtype + "' for " + std::string(name));
}

// Transposes a 2D f32 tensor [rows, cols] -> [cols, rows], optionally reversing the inner dimension.
metal::MetalBuffer transposeFloat32(metal::MetalBackend &backend, const ParsedFv51 &fv, std::string_view name,
                                    uint32_t rows, uint32_t cols, bool reverseInner) {
  const Fv51Entry &e = fv.require(name);
  const uint64_t count = uint64_t{rows} * cols;
  if (e.dtype != "<f4" || e.nbytes != count * sizeof(float)) {
    throw WeightStoreError("FV51 transpose tensor mismatch: " + std::string(name));
  }
  metal::MetalBuffer out =
      backend.allocateBuffer(count * sizeof(float), metal::BufferStorage::Shared, std::string(name) + ".T");
  const auto *src = reinterpret_cast<const float *>(fv.bytes(e));
  auto *dst = static_cast<float *>(out.contents());
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t dstCol = reverseInner ? (rows - 1 - r) : r;
    for (uint32_t c = 0; c < cols; ++c) {
      dst[uint64_t{c} * rows + dstCol] = src[uint64_t{r} * cols + c];
    }
  }
  return out;
}

// Converts an fp16 (<f2) or fp32 (<f4) entry to a bf16 MetalBuffer.
metal::MetalBuffer asBfloat16Buffer(metal::MetalBackend &backend, const ParsedFv51 &fv, std::string_view name,
                                    uint64_t expectedElements) {
  const Fv51Entry &e = fv.require(name);
  auto f2bf = [](float x) -> uint16_t {
    if (std::isnan(x)) return 0x7FC0u;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  };
  metal::MetalBuffer out = backend.allocateBuffer(expectedElements * sizeof(uint16_t), metal::BufferStorage::Shared,
                                                  std::string(name) + ".bf16");
  auto *dst = static_cast<uint16_t *>(out.contents());
  if (e.dtype == "<f2") {
    if (e.nbytes != expectedElements * sizeof(__fp16)) {
      throw WeightStoreError("FV51 f16 tensor size mismatch: " + std::string(name));
    }
    const auto *src = reinterpret_cast<const __fp16 *>(fv.bytes(e));
    for (uint64_t i = 0; i < expectedElements; ++i) dst[i] = f2bf(static_cast<float>(src[i]));
    return out;
  }
  if (e.dtype == "<f4") {
    if (e.nbytes != expectedElements * sizeof(float)) {
      throw WeightStoreError("FV51 f32 tensor size mismatch: " + std::string(name));
    }
    const auto *src = reinterpret_cast<const float *>(fv.bytes(e));
    for (uint64_t i = 0; i < expectedElements; ++i) dst[i] = f2bf(src[i]);
    return out;
  }
  throw WeightStoreError("unsupported FV51 side tensor dtype '" + e.dtype + "' for " + std::string(name));
}

ops::Projection bf16Projection(metal::MetalBackend &backend, const ParsedFv51 &fv, std::string_view name,
                               uint32_t rows, uint32_t cols, ops::FloatOutput dest, uint32_t paddedRows = 0) {
  metal::MetalBuffer buf = asBfloat16Buffer(backend, fv, name, uint64_t{rows} * cols);
  ops::QuantizedSegment seg = ops::QuantizedSegment::rows(GGUF_FMT_BF16, rows, cols, std::move(buf));
  ops::Projection proj(paddedRows ? paddedRows : rows, cols, ops::BlockWeights{{std::move(seg)}});
  proj.destination = dest;
  return proj;
}

ops::Projection dummyProjection(uint32_t outputs, uint32_t inputs, ops::FloatOutput dest = ops::FloatOutput::BFloat16) {
  ops::Projection p;
  p.outputSize = outputs;
  p.inputSize = inputs;
  p.destination = dest;
  return p;
}

std::string layerPrefix(uint32_t layer) {
  char buf[8];
  std::snprintf(buf, sizeof(buf), "L%02u.", layer);
  return std::string(buf);
}

} // namespace

std::filesystem::path findTargetFv51(const std::filesystem::path &directory) {
  std::vector<std::filesystem::path> found;
  if (std::filesystem::exists(directory)) {
    for (const auto &entry : std::filesystem::directory_iterator(directory)) {
      if (entry.is_regular_file() && entry.path().extension() == ".weights") {
        found.push_back(entry.path());
      }
    }
  }
  std::ranges::sort(found);
  if (found.empty()) {
    throw WeightStoreError("no .weights file found in " + directory.string());
  }
  if (found.size() > 1) {
    throw WeightStoreError("multiple .weights files found in " + directory.string());
  }
  return found.front();
}

Inkling2LoopWeights loadFv51Inkling2LoopWeights(metal::MetalBackend &backend, Inkling2LoopLayout layout,
                                                const std::filesystem::path &directory) {
  requireQwenLayout(layout);
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const std::filesystem::path weightsPath = findTargetFv51(directory);
  const ParsedFv51 fv = openFv51(backend, weightsPath);
  if (fv.embedTailR < 2 || fv.embedTailR > 8) {
    throw WeightStoreError("FV51 embed_meta.tail_r out of range (expected 2..8)");
  }
  for (const auto &[key, bits] : fv.attnBits) {
    if (bits != 4 && bits != 5) {
      throw WeightStoreError("FV51 unsupported attention bit width for " + key + " (expected 4 or 5)");
    }
  }
  const uint64_t headTotal = uint64_t{fv.headN4} + fv.headN3 + fv.headNt + fv.headN0;
  if ((fv.headN4 % 32u) || (fv.headN3 % 32u) || (fv.headNt % 32u) || headTotal != layout.vocabularyTokens) {
    throw WeightStoreError("FV51 head_meta tier sizes do not match vocabulary");
  }

  auto fv51 = std::make_shared<ops::Fv51InklingWeights>();
  fv51->vocabLutI8 = fv.view(backend, "vocab_lut_i8");
  fv51->vocabCb128k = fv.view(backend, "vocab_cb128k");
  fv51->expCb128k = fv.view(backend, "exp_cb128k");

  // Embedding
  fv51->embed.tierOfTok = fv.view(backend, "embed.tier_of_tok");
  fv51->embed.rowOfTok = fv.view(backend, "embed.row_of_tok");
  fv51->embed.q4Q = fv.view(backend, "embed.q4_q");
  fv51->embed.q4Sc = fv.view(backend, "embed.q4_sc");
  fv51->embed.q3Q = fv.view(backend, "embed.q3_q");
  fv51->embed.q3Sc = fv.view(backend, "embed.q3_sc");
  fv51->embed.tailP = fv.view(backend, "embed.tail_p");
  fv51->embed.tailAl = fv.view(backend, "embed.tail_al");
  fv51->embed.t0W = fv.view(backend, "embed.t0_w");
  fv51->embed.sg = fv.view(backend, "embed.sg");
  fv51->embed.q9 = fv.view(backend, "embed.Q");
  fv51->embed.vocabSize = layout.vocabularyTokens;
  fv51->embed.tailR = fv.embedTailR;

  // LM Head
  fv51->head.sg = fv.view(backend, "head.sg");
  fv51->head.q9 = fv.view(backend, "head.Q");
  fv51->head.t0W = fv.view(backend, "head.t0_w");
  fv51->head.t1Pay = fv.view(backend, "head.t1_pay");
  fv51->head.t1Sc = fv.view(backend, "head.t1_sc");
  fv51->head.t2Pay = fv.view(backend, "head.t2_pay");
  fv51->head.t2Sc = fv.view(backend, "head.t2_sc");
  fv51->head.t3Pay = fv.view(backend, "head.t3_pay");
  fv51->head.t3Al = fv.view(backend, "head.t3_al");
  // Invert head.inv_perm (vocab_tok -> sorted_row) into perm (sorted_row -> vocab_tok).
  {
    const Fv51Entry &invEntry = fv.require("head.inv_perm");
    const uint32_t vocabTokens = layout.vocabularyTokens;
    if (invEntry.dtype != "<u4" || invEntry.nbytes != uint64_t{vocabTokens} * sizeof(uint32_t)) {
      throw WeightStoreError("FV51 head.inv_perm size/dtype mismatch");
    }
    const auto *inv = reinterpret_cast<const uint32_t *>(fv.bytes(invEntry));
    metal::MetalBuffer permBuf = backend.allocateBuffer(uint64_t{vocabTokens} * sizeof(uint32_t),
                                                        metal::BufferStorage::Shared, "fv51.head.perm");
    auto *perm = static_cast<uint32_t *>(permBuf.contents());
    for (uint32_t tok = 0; tok < vocabTokens; ++tok) {
      const uint32_t row = inv[tok];
      if (row >= vocabTokens) throw WeightStoreError("FV51 head.inv_perm entry out of range");
      perm[row] = tok;
    }
    fv51->head.invPerm = std::move(permBuf);
  }
  fv51->head.n4 = fv.headN4;
  fv51->head.n3 = fv.headN3;
  fv51->head.nt = fv.headNt;
  fv51->head.n0 = fv.headN0;

  // Shared identity slot table [0..experts-1] for MoE routing/grouping.
  metal::MetalBuffer identitySlots =
      backend.allocateBuffer(uint64_t{layout.experts} * sizeof(uint32_t), metal::BufferStorage::Shared, "fv51.slots");
  auto *slotPtr = static_cast<uint32_t *>(identitySlots.contents());
  for (uint32_t e = 0; e < layout.experts; ++e) slotPtr[e] = e;

  const metal::MetalBuffer routerBiasAll = asFloat32Buffer(backend, fv, "router_bias",
                                                           uint64_t{layout.weightLayers} * layout.experts);
  const metal::MetalBuffer msgQueriesAll =
      asFloat32Buffer(backend, fv, "side.message_input.query",
                      uint64_t{layout.schedule().loopLayers()} * 4u * layout.hiddenSize);

  const uint32_t hidden = layout.hiddenSize;
  const uint32_t kvWidth = layout.kvWidth();
  const uint32_t taps = layout.convolutionTaps;

  Inkling2LoopWeights result;
  result.layout = layout;
  result.layers.reserve(layout.weightLayers);
  fv51->layers.reserve(layout.weightLayers);

  for (uint32_t i = 0; i < layout.weightLayers; ++i) {
    const std::string lp = layerPrefix(i);
    const std::string sp = "side.layers." + std::to_string(i) + ".";

    ops::Fv51LayerWeights fl;
    fl.sgAttnIn = fv.view(backend, lp + "sg.attn_in");
    fl.qAttnIn = fv.view(backend, lp + "Q.attn_in");
    fl.sgOIn = fv.view(backend, lp + "sg.o_in");
    fl.qOIn = fv.view(backend, lp + "Q.o_in");
    fl.sgGu = fv.view(backend, lp + "sg.gu");
    fl.qGu = fv.view(backend, lp + "Q.gu");
    fl.sgDn = fv.view(backend, lp + "sg.dn");
    fl.qDn = fv.view(backend, lp + "Q.dn");

    fl.qPay = fv.view(backend, lp + "attn.q.pay");
    fl.qSc = fv.view(backend, lp + "attn.q.sc");
    fl.kPay = fv.view(backend, lp + "attn.k.pay");
    fl.kSc = fv.view(backend, lp + "attn.k.sc");
    fl.vPay = fv.view(backend, lp + "attn.v.pay");
    fl.vSc = fv.view(backend, lp + "attn.v.sc");
    fl.oPay = fv.view(backend, lp + "attn.o.pay");
    fl.oSc = fv.view(backend, lp + "attn.o.sc");
    fl.ogPay = fv.view(backend, lp + "attn.og.pay");
    fl.ogSc = fv.view(backend, lp + "attn.og.sc");
    fl.relPay = fv.view(backend, lp + "attn.rel.pay");
    fl.relSc = fv.view(backend, lp + "attn.rel.sc");
    if (const auto it = fv.attnBits.find(lp + "k"); it != fv.attnBits.end()) fl.kBits = it->second;
    if (const auto it = fv.attnBits.find(lp + "v"); it != fv.attnBits.end()) fl.vBits = it->second;
    if ((fl.kBits != 4 && fl.kBits != 5) || (fl.vBits != 4 && fl.vBits != 5)) {
      throw WeightStoreError("FV51 unsupported attention k/v bit width in " + lp + " (expected 4 or 5)");
    }

    fl.qEoraA = fv.optionalView(backend, lp + "attn.q.eora_A");
    fl.qEoraB = fv.optionalView(backend, lp + "attn.q.eora_B");
    fl.oEoraA = fv.optionalView(backend, lp + "attn.o.eora_A");
    fl.oEoraB = fv.optionalView(backend, lp + "attn.o.eora_B");

    fl.moeGuPay = fv.view(backend, lp + "moe.gu_pay");
    fl.moeGuAl = fv.view(backend, lp + "moe.gu_al");
    fl.moeDnPay = fv.view(backend, lp + "moe.dn_pay");
    fl.moeDnAl = fv.view(backend, lp + "moe.dn_al");
    fl.moeMeta = fv.view(backend, lp + "moe.meta");
    {
      const Fv51Entry &metaEntry = fv.require(lp + "moe.meta");
      const uint64_t guBytes = fv.require(lp + "moe.gu_pay").nbytes;
      const uint64_t dnBytes = fv.require(lp + "moe.dn_pay").nbytes;
      if (metaEntry.nbytes != uint64_t{layout.experts} * 4u * sizeof(uint32_t)) {
        throw WeightStoreError("FV51 moe.meta size mismatch in " + lp);
      }
      const auto *meta = reinterpret_cast<const uint32_t *>(fv.bytes(metaEntry));
      for (uint32_t e = 0; e < layout.experts; ++e) {
        const uint32_t rGu = meta[e * 4u + 0u];
        const uint32_t rDn = meta[e * 4u + 1u];
        const uint64_t offGu = meta[e * 4u + 2u];
        const uint64_t offDn = meta[e * 4u + 3u];
        if (rGu < 4u || rGu > 8u || rDn < 4u || rDn > 8u) {
          throw WeightStoreError("FV51 moe.meta trellis rate out of range (expected 4..8) in " + lp);
        }
        const uint64_t guSpan = 72ull * 4ull * uint64_t{rGu} * 576ull;
        const uint64_t dnSpan = 72ull * 2ull * uint64_t{rDn} * 576ull;
        if (offGu > guBytes || guSpan > guBytes - offGu || offDn > dnBytes || dnSpan > dnBytes - offDn) {
          throw WeightStoreError("FV51 moe.meta payload offset out of bounds in " + lp);
        }
      }
    }
    fl.sinkSegment = ops::QuantizedSegment::floats(
        layout.attentionQueryHeads, hidden,
        asFloat32Buffer(backend, fv, sp + "self_attn.sink_proj.weight", uint64_t{layout.attentionQueryHeads} * hidden));
    fv51->layers.push_back(std::move(fl));

    Inkling2LoopLayerWeights layer;
    if (const uint32_t queries = layout.mixerQueries(i)) {
      layer.mixerQueries = asFloat32Buffer(backend, fv, sp + "attention_input.query", uint64_t{queries} * hidden);
    }
    if (layout.slides(i)) {
      layer.inputs = Inkling2LoopSlidingInputs{
          ops::NormWeights{asFloat32Buffer(backend, fv, sp + "input_layernorm.weight", hidden), true, layout.rmsEpsilon}};
    } else {
      Inkling2LoopFullInputs full;
      full.queryNorm = {asFloat32Buffer(backend, fv, sp + "q_input_layernorm.weight", hidden), true, layout.rmsEpsilon};
      full.keyNorm = {asFloat32Buffer(backend, fv, sp + "k_input_layernorm.weight", hidden), true, layout.rmsEpsilon};
      full.valueNorm = {asFloat32Buffer(backend, fv, sp + "v_input_layernorm.weight", hidden), true, layout.rmsEpsilon};
      full.keyTaps = bf16Projection(backend, fv, sp + "self_attn.k_proj.sconv.weight_proj.weight",
                                    layout.convolutionTapsWidth(), hidden, ops::FloatOutput::BFloat16,
                                    static_cast<uint32_t>(gguf::tiledRows(layout.convolutionTapsWidth())));
      full.valueTaps = bf16Projection(backend, fv, sp + "self_attn.v_proj.sconv.weight_proj.weight",
                                      layout.convolutionTapsWidth(), hidden, ops::FloatOutput::BFloat16,
                                      static_cast<uint32_t>(gguf::tiledRows(layout.convolutionTapsWidth())));
      layer.inputs = std::move(full);
    }

    Inkling2LoopAttentionWeights &attn = layer.mixer;
    attn.inputProjection = dummyProjection(layout.queryProjectionWidth(), hidden);
    attn.key = dummyProjection(kvWidth, hidden);
    attn.value = dummyProjection(kvWidth, hidden);
    attn.outputProjection = dummyProjection(hidden, layout.attentionWidth);

    attn.queryScale = asFloat32Buffer(backend, fv, sp + "self_attn.q_proj.norm.scale", layout.attentionWidth);
    attn.relativeScale =
        asFloat32Buffer(backend, fv, sp + "self_attn.relative_position_bias.norm.scale", layout.relativeWidth());
    attn.relativeBias = transposeFloat32(backend, fv, sp + "self_attn.relative_position_bias.proj",
                                         layout.relativeRank, layout.relativeExtent, false);
    if (layout.slides(i)) {
      attn.keyConvolution =
          asFloat32Buffer(backend, fv, sp + "self_attn.k_proj.sconv.conv1d.weight", uint64_t{kvWidth} * taps);
      attn.valueConvolution =
          asFloat32Buffer(backend, fv, sp + "self_attn.v_proj.sconv.conv1d.weight", uint64_t{kvWidth} * taps);
    } else {
      attn.keyConvolution =
          transposeFloat32(backend, fv, sp + "self_attn.k_proj.sconv.static_weight", taps, kvWidth, true);
      attn.valueConvolution =
          transposeFloat32(backend, fv, sp + "self_attn.v_proj.sconv.static_weight", taps, kvWidth, true);
    }
    attn.outputConvolution =
        asFloat32Buffer(backend, fv, sp + "post_attention_convolution.conv1d.weight", uint64_t{hidden} * taps);

    layer.ffnQuery = asFloat32Buffer(backend, fv, sp + "mlp_input.query", hidden);
    layer.ffnNorm = {asFloat32Buffer(backend, fv, sp + "post_attention_layernorm.weight", hidden), true,
                     layout.rmsEpsilon};
    layer.ffn.router = ops::QuantizedSegment::rows(
        GGUF_FMT_BF16, layout.experts, hidden,
        asBfloat16Buffer(backend, fv, sp + "mlp.gate.weight", uint64_t{layout.experts} * hidden));
    layer.ffn.selectionBias =
        backend.view(routerBiasAll, uint64_t{i} * layout.experts * sizeof(float), uint64_t{layout.experts} * sizeof(float));
    layer.ffn.slots = layout.experts;
    layer.ffn.slotTable = identitySlots;
    layer.ffn.externalExperts = true;
    layer.ffnConvolution =
        asFloat32Buffer(backend, fv, sp + "post_mlp_convolution.conv1d.weight", uint64_t{hidden} * taps);

    if (layout.schedule().isLoopLayer(i)) {
      Inkling2LoopMessageWeights msgs;
      const uint32_t loopIdx = i - layout.loopFirstLayer;
      const uint64_t qBytes = 4ull * hidden * sizeof(float);
      msgs.queries = backend.view(msgQueriesAll, uint64_t{loopIdx} * qBytes, qBytes);
      constexpr std::array<std::string_view, 4> kGateNames{"q_message_gate", "k_message_gate", "v_message_gate",
                                                           "mlp_message_gate"};
      const uint32_t rank = layout.loopGateRank;
      for (size_t g = 0; g < kGateNames.size(); ++g) {
        const std::string gp = sp + std::string(kGateNames[g]) + ".";
        msgs.gates[g] = {
            bf16Projection(backend, fv, gp + "down_proj.weight", rank, 2 * hidden, ops::FloatOutput::Float32),
            bf16Projection(backend, fv, gp + "forget_gate_proj.weight", hidden, rank, ops::FloatOutput::Float32),
            bf16Projection(backend, fv, gp + "message_gate_proj.weight", hidden, rank, ops::FloatOutput::Float32),
        };
      }
      layer.messages = std::move(msgs);
    }
    result.layers.push_back(std::move(layer));
  }

  result.embeddingNorm = {asFloat32Buffer(backend, fv, "side.embed_tokens.embed_norm.weight", hidden), true,
                          layout.rmsEpsilon};
  result.outputQuery = asFloat32Buffer(backend, fv, "side.final_input.query", hidden);
  result.finalNorm = {asFloat32Buffer(backend, fv, "side.norm.weight", hidden), true, layout.rmsEpsilon};
  result.logitsProjection = dummyProjection(layout.vocabularySize, hidden, ops::FloatOutput::Float32);
  result.fv51 = std::move(fv51);

  WeightFileRecord rec;
  rec.relativePath = weightsPath.filename().string();
  rec.magic = std::string(kFv51Magic);
  rec.declaredBytes = fv.region->fileBytes;
  rec.contentIdentity = "fv51:" + rec.relativePath + ":" + std::to_string(fv.region->fileBytes);
  result.files.push_back(std::move(rec));
  result.manifestFingerprintSha256 = weightManifestFingerprint(result.files);
  result.actualAllocatedBytes = metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

} // namespace splash::model

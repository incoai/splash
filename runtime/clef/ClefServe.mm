#include "clef/ClefServe.hpp"

#include "clef/ClefHead.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/Bfloat16.hpp"
#include "model/DFlashDraft.hpp"
#include "model/ExpertStore.hpp"
#include "model/ImagePositions.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/QwenState.hpp"
#include "model/QwenTarget.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/SsdReaders.hpp"
#include "model/VisionLoader.hpp"
#include "model/WeightImages.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/PageStorage.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/PagedKv.hpp"
#include "ops/RoPE.hpp"
#include "ops/RowCopy.hpp"

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#import <Foundation/Foundation.h>
#include <Accelerate/Accelerate.h>
#include <mach-o/dyld.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::clef {
namespace {

constexpr uint32_t kMaxContextTokens = 16384;
constexpr uint64_t kMiB = uint64_t{1} << 20;
constexpr uint64_t kGiB = uint64_t{1} << 30;
constexpr uint64_t kDefaultPleCacheBytes = 512 * kMiB;
constexpr uint64_t kMinExpertMemoryBytes = 4 * kGiB;
constexpr uint64_t kMaxDefaultExpertMemoryBytes = 16 * kGiB;

std::filesystem::path executableDirectory() {
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::string buffer(size, '\0');
  if (_NSGetExecutablePath(buffer.data(), &size) != 0)
    throw std::runtime_error("unable to locate splash executable");
  return std::filesystem::weakly_canonical(std::filesystem::path(buffer.c_str())).parent_path();
}

uint64_t hostMemoryBytes() {
  uint64_t bytes = 0;
  size_t length = sizeof(bytes);
  if (sysctlbyname("hw.memsize", &bytes, &length, nullptr, 0) != 0 || bytes == 0) return 32 * kGiB;
  return bytes;
}

uint64_t parseByteSize(std::string_view text, std::string_view flag) {
  if (text.empty()) throw std::invalid_argument(std::string(flag) + " requires a byte size");
  uint64_t multiplier = 1;
  char suffix = text.back();
  if (suffix == 'K' || suffix == 'k') {
    multiplier = uint64_t{1} << 10;
    text.remove_suffix(1);
  } else if (suffix == 'M' || suffix == 'm') {
    multiplier = kMiB;
    text.remove_suffix(1);
  } else if (suffix == 'G' || suffix == 'g') {
    multiplier = kGiB;
    text.remove_suffix(1);
  }
  if (text.empty()) throw std::invalid_argument(std::string(flag) + " has no digits");
  uint64_t value = 0;
  for (char ch : text) {
    if (ch < '0' || ch > '9') throw std::invalid_argument(std::string(flag) + " is not a valid size");
    const uint64_t digit = static_cast<uint64_t>(ch - '0');
    if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10)
      throw std::invalid_argument(std::string(flag) + " overflows uint64");
    value = value * 10 + digit;
  }
  if (value > std::numeric_limits<uint64_t>::max() / multiplier)
    throw std::invalid_argument(std::string(flag) + " overflows uint64");
  return value * multiplier;
}

struct Options final {
  std::filesystem::path checkpoint;
  std::filesystem::path metallib;
  uint64_t expertMemoryBytes = 0;
  bool expertMemorySet = false;
  uint64_t pleMemoryBytes = kDefaultPleCacheBytes;
};

Options parseOptions(int argc, char **argv) {
  Options options;
  for (int i = 2; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const auto nextValue = [&](std::string_view flag) -> std::string_view {
      if (i + 1 >= argc) throw std::invalid_argument(std::string(flag) + " requires a value");
      return argv[++i];
    };
    if (arg == "--checkpoint") {
      options.checkpoint = std::filesystem::path(nextValue(arg));
    } else if (arg == "--metallib") {
      options.metallib = std::filesystem::path(nextValue(arg));
    } else if (arg == "--expert-memory") {
      options.expertMemoryBytes = parseByteSize(nextValue(arg), arg);
      options.expertMemorySet = true;
    } else if (arg == "--ple-memory") {
      options.pleMemoryBytes = parseByteSize(nextValue(arg), arg);
    } else {
      throw std::invalid_argument("unknown serve-clef argument: " + std::string(arg));
    }
  }
  if (options.checkpoint.empty()) throw std::invalid_argument("serve-clef requires --checkpoint");
  if (options.metallib.empty()) options.metallib = executableDirectory() / "splash.metallib";
  if (!options.expertMemorySet) {
    const uint64_t target = hostMemoryBytes() / 8;
    options.expertMemoryBytes = std::clamp(target, kMinExpertMemoryBytes, kMaxDefaultExpertMemoryBytes);
  }
  return options;
}

NSDictionary *readJsonObject(const std::filesystem::path &path) {
  NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
  if (!data) throw std::invalid_argument("missing Clef checkpoint file: " + path.string());
  NSError *error = nil;
  id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
  if (![parsed isKindOfClass:[NSDictionary class]])
    throw std::invalid_argument("invalid JSON object in " + path.string());
  return static_cast<NSDictionary *>(parsed);
}

uint64_t requireJsonInt(NSDictionary *dict, NSString *key, const std::string &context) {
  id value = dict[key];
  if (![value isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
    throw std::invalid_argument(context + " missing integer field " + std::string([key UTF8String]));
  const double real = [value doubleValue];
  if (!std::isfinite(real) || real < 0 || std::floor(real) != real)
    throw std::invalid_argument(context + " invalid integer field " + std::string([key UTF8String]));
  return [value unsignedLongLongValue];
}

void validateCheckpoint(const std::filesystem::path &directory) {
  if (!std::filesystem::is_regular_file(directory / "joint_head.safetensors"))
    throw std::invalid_argument("missing joint_head.safetensors in " + directory.string());
  if (!std::filesystem::is_regular_file(directory / "model.safetensors.index.json"))
    throw std::invalid_argument("missing model.safetensors.index.json in " + directory.string());

  NSDictionary *headCfg = readJsonObject(directory / "joint_head_config.json");
  if (requireJsonInt(headCfg, @"hidden_size", "joint_head_config.json") != 2048 ||
      requireJsonInt(headCfg, @"width", "joint_head_config.json") != 1024 ||
      requireJsonInt(headCfg, @"heads", "joint_head_config.json") != 16 ||
      requireJsonInt(headCfg, @"feedforward", "joint_head_config.json") != 4096 ||
      requireJsonInt(headCfg, @"routing_layers", "joint_head_config.json") != 2 ||
      requireJsonInt(headCfg, @"layers", "joint_head_config.json") != 4)
    throw std::invalid_argument("expected Cloudflare/clef-2 joint_head_config.json");

  NSDictionary *cfg = readJsonObject(directory / "config.json");
  id textObj = cfg[@"text_config"];
  if (![textObj isKindOfClass:[NSDictionary class]])
    throw std::invalid_argument("expected text_config in Clef-2 config.json");
  NSDictionary *text = static_cast<NSDictionary *>(textObj);
  if (requireJsonInt(text, @"hidden_size", "config.json") != 2048 ||
      requireJsonInt(text, @"num_hidden_layers", "config.json") != 40 ||
      requireJsonInt(text, @"vocab_size", "config.json") != 248320 ||
      requireJsonInt(text, @"num_experts", "config.json") != 256 ||
      requireJsonInt(text, @"num_experts_per_tok", "config.json") != 8 ||
      requireJsonInt(text, @"split_ngram_parts", "config.json") != 128)
    throw std::invalid_argument("expected Cloudflare/clef-2 Qwen4-35B-A3B text_config");
}

void emitJson(NSDictionary *payload) {
  NSError *error = nil;
  NSData *json = [NSJSONSerialization dataWithJSONObject:payload options:0 error:&error];
  if (!json) throw std::runtime_error("failed to serialize JSON response");
  std::fwrite(json.bytes, 1, json.length, stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

model::QwenTargetPrefillBuffers makePrefillBuffers(const model::PrefillArena &arena) {
  model::QwenTargetPrefillBuffers buffers;
  const model::TargetArena &target = arena.target();
  const auto t = [&](model::TargetTensor tensor) { return target.get(tensor, 0); };
  buffers.hidden = {t(model::TargetTensor::Hidden0), t(model::TargetTensor::Hidden1)};
  buffers.normalized = t(model::TargetTensor::Normalized);
  buffers.gdnPacked = t(model::TargetTensor::GdnPacked);
  buffers.gdnQueries = t(model::TargetTensor::GdnQueries);
  buffers.gdnKeys = t(model::TargetTensor::GdnKeys);
  buffers.gdnValues = t(model::TargetTensor::GdnValues);
  buffers.gdnDecay = t(model::TargetTensor::GdnDecay);
  buffers.gdnBeta = t(model::TargetTensor::GdnBeta);
  buffers.recurrent = t(model::TargetTensor::Recurrent);
  buffers.gdnHidden = t(model::TargetTensor::GdnHidden);
  buffers.gdnOutput = t(model::TargetTensor::GdnOutput);
  buffers.denseIntermediate = t(model::TargetTensor::Intermediate);
  buffers.fullPacked = t(model::TargetTensor::FullPacked);
  buffers.fullQueries = t(model::TargetTensor::FullQueries);
  buffers.attentionPartials = t(model::TargetTensor::AttentionPartials);
  buffers.attentionStatistics = t(model::TargetTensor::AttentionStatistics);
  buffers.attentionHidden = t(model::TargetTensor::AttentionHidden);
  buffers.attentionOutput = t(model::TargetTensor::AttentionOutput);
  buffers.ropeCos = t(model::TargetTensor::RopeCos);
  buffers.ropeSin = t(model::TargetTensor::RopeSin);
  buffers.moe = target.moeScratch(0);
  buffers.linearScratch = {.input = arena.get(model::PrefillTensor::LinearTable),
                           .sums = arena.get(model::PrefillTensor::LinearSums),
                           .partials = arena.get(model::PrefillTensor::LinearPartials),
                           .counters = arena.get(model::PrefillTensor::LinearCounters),
                           .rotated = arena.get(model::PrefillTensor::LinearRotated)};
  buffers.captured = arena.get(model::PrefillTensor::Captured, 0);
  buffers.denseGateScratch = arena.get(model::PrefillTensor::GateIntermediate);
  buffers.ropeInverseFrequencies = arena.get(model::PrefillTensor::TargetInverseFrequencies);
  buffers.laneRows = arena.get(model::PrefillTensor::LaneLayout, 0);
  return buffers;
}

struct ClefImage final {
  ImageSpan span;
  metal::MetalBuffer embeddings;
};

// Each image is encoded once. Its embedding rows can straddle prefill chunks.
std::vector<ClefImage> encodeImages(NSArray *records, std::span<const uint32_t> ids,
                                    metal::MetalBackend &backend, const ops::VisionWeights &vision) {
  if (!records) return {};
  if (![records isKindOfClass:[NSArray class]]) throw std::invalid_argument("expected an array of Clef images");
  if (!records.count) return {};
  std::vector<ImageSpan> spans;
  NSMutableArray<NSData *> *payloads = [NSMutableArray arrayWithCapacity:records.count];
  uint32_t maxPatches = 0;
  uint64_t totalBytes = 0;
  for (NSDictionary *record in records) {
    if (![record isKindOfClass:[NSDictionary class]]) throw std::invalid_argument("invalid Clef image");
    const auto field = [&](NSString *name) {
      const auto value = requireJsonInt(record, name, "Clef image");
      if (value > kMaxContextTokens) throw std::invalid_argument("image field out of range");
      return static_cast<uint32_t>(value);
    };
    const ops::ImageGrid grid{field(@"grid_height"), field(@"grid_width")};
    spans.push_back({field(@"start"), grid.mergedTokens(), grid.height, grid.width});
    maxPatches = std::max(maxPatches, static_cast<uint32_t>(grid.patches()));
    NSString *encoded = record[@"pixels"];
    if (![encoded isKindOfClass:[NSString class]]) throw std::invalid_argument("expected base64 RGB pixels");
    NSData *data = [[NSData alloc] initWithBase64EncodedString:encoded options:0];
    if (!data || data.length != grid.pixelBytes(vision.layout.patchSize))
      throw std::invalid_argument("image pixels do not match the patch grid");
    [payloads addObject:data];
    totalBytes += data.length;
  }
  if (auto error = imageSpansValidationError(spans, ids.size(), totalBytes, vision.layout.patchSize))
    throw std::invalid_argument(std::string(*error));

  const auto encoder = ops::ImageEncoder::make(backend, vision, maxPatches);
  std::vector<ClefImage> result;
  for (const auto &span : spans) {
    if (!std::all_of(ids.begin() + span.offset, ids.begin() + span.end(),
                     [](uint32_t token) { return token == model::kQwen4_35BLayout.pleImageToken; }))
      throw std::invalid_argument("image span must cover image placeholder tokens");
    NSData *data = payloads[result.size()];
    auto pixels = backend.allocateBuffer(data.length, metal::BufferStorage::Shared, "clef-image-pixels");
    std::memcpy(pixels.contents(), data.bytes, data.length);
    const uint64_t bytes = uint64_t{span.tokens} * vision.layout.outputHiddenSize * sizeof(uint16_t);
    auto embeddings = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "clef-image-embeddings");
    metal::CommandGraph graph;
    encoder->encode(graph, span.grid(), pixels, embeddings);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    result.push_back({span, std::move(embeddings)});
  }
  return result;
}

// Frozen attention features for an extractive head. Each field contributes
// four query positions; the source tokens supply the keys exactly once.
// No candidate values, hidden-state dump or vocabulary projection.
struct PointerReadout final {
  static constexpr auto layout = model::kQwen4_35BLayout;
  static constexpr uint32_t dim = layout.attentionHeadDimension, heads = layout.attentionQueryHeads;
  static constexpr uint32_t groups = layout.attentionKvHeads, taps = 4;
  static constexpr uint32_t layers = layout.layers / layout.fullAttentionPeriod;
  static constexpr uint32_t qWidth = 2 * heads * dim, kWidth = groups * dim;
  static_assert(qWidth + 2 * kWidth == layout.packedFullWidth);
  Span source;
  std::span<const Span> queries;
  uint32_t n, m;
  metal::MetalBuffer keys, probes;

  PointerReadout(metal::MetalBackend &backend, uint32_t length, std::span<const Span> spans)
      : source(spans.front()), queries(spans.subspan(1)), n(source.end - source.begin), m(taps * queries.size()) {
    if (source.end <= source.begin || source.end > length || length > kMaxContextTokens ||
        queries.empty() || queries.size() > 32 || uint64_t{n} * queries.size() > 32768)
      throw std::invalid_argument("invalid Clef pointer dimensions");
    for (Span q : queries)
      if (q.begin < source.end || q.end > length || q.begin >= q.end || q.end - q.begin != taps)
        throw std::invalid_argument("invalid Clef pointer query");
    keys = backend.allocateBuffer(uint64_t{layers} * n * kWidth * 2, metal::BufferStorage::Shared, "pointer-keys");
    probes = backend.allocateBuffer(uint64_t{layers} * m * qWidth * 2, metal::BufferStorage::Shared, "pointer-queries");
  }

  void capture(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &packed,
               uint32_t pos, uint32_t rows) const {
    auto copy = [&](Span range, uint32_t offset, metal::MetalBuffer target, uint32_t to, uint32_t width) {
      const uint32_t lo = std::max(range.begin, pos), hi = std::min(range.end, pos + rows);
      if (lo < hi)
        ops::RowCopy::add(graph, packed, {lo - pos, layout.packedFullWidth, offset}, target,
                          {to + lo - range.begin, width, 0}, hi - lo, width);
    };
    copy(source, qWidth, keys, layer * n, kWidth);
    for (uint32_t i = 0; i < queries.size(); ++i)
      copy(queries[i], 0, probes, layer * m + i * taps, qWidth);
  }

  // Match the checkpoint's per-head RMS weights and text RoPE. Keep
  // pre-softmax affinities: absolute evidence strength matters for abstention.
  std::vector<float> project(const model::Qwen4ExpWeights &weights) const {
    constexpr uint32_t pairs = layout.rotaryPairs;
    std::vector<float> rope((n + m) * 2 * pairs);
    for (uint32_t r = 0; r < n + m; ++r) {
      const uint32_t pos = r < n ? source.begin + r : queries[(r - n) / taps].begin + (r - n) % taps;
      for (uint32_t i = 0; i < pairs; ++i) {
        const float angle = pos * std::pow(layout.rotaryTheta, -float(i) / pairs);
        rope[2 * (r * pairs + i)] = std::cos(angle);
        rope[2 * (r * pairs + i) + 1] = std::sin(angle);
      }
    }
    auto prepare = [&](float *dst, const uint16_t *src, const ops::NormWeights &norm, uint32_t row) {
      const auto *scale = static_cast<const float *>(norm.buffer.contents());
      float sum = 0;
      for (uint32_t d = 0; d < dim; ++d) {
        const float x = model::widenBfloat16(src[d]);
        sum += x * x;
        dst[d] = x * scale[d];
      }
      const float inv = 1.0F / std::sqrt(sum / dim + 1e-6F);
      for (uint32_t d = 0; d < dim; ++d) dst[d] *= inv;
      for (uint32_t i = 0; i < pairs; ++i) {
        const float c = rope[2 * (row * pairs + i)], s = rope[2 * (row * pairs + i) + 1];
        const float x = dst[i], y = dst[i + pairs];
        dst[i] = x * c - y * s;
        dst[i + pairs] = y * c + x * s;
      }
    };
    const auto *k = static_cast<const uint16_t *>(keys.contents());
    const auto *q = static_cast<const uint16_t *>(probes.contents());
    std::vector<float> key(n * dim), query(m * dim), scores(layers * heads * m * n);
    for (uint32_t l = 0; l < layers; ++l) {
      const auto &mix = std::get<model::QwenAttentionWeights>(weights.layers[(l + 1) * layout.fullAttentionPeriod - 1].mixer);
      if (!mix.keyNorm.float32 || !mix.queryNorm.float32) throw std::runtime_error("expected Clef F32 attention norms");
      for (uint32_t h = 0; h < heads; ++h) {
        if (h % (heads / groups) == 0)
          for (uint32_t r = 0; r < n; ++r)
            prepare(key.data() + r * dim, k + (l * n + r) * kWidth + h / (heads / groups) * dim, mix.keyNorm, r);
        for (uint32_t r = 0; r < m; ++r)
          prepare(query.data() + r * dim, q + (l * m + r) * qWidth + 2 * h * dim, mix.queryNorm, n + r);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, dim, 1.0F / std::sqrt(float(dim)),
                    query.data(), dim, key.data(), dim, 0.0F, scores.data() + (l * heads + h) * m * n, n);
      }
    }
    return scores;
  }
};

struct ClefEngine final {
  metal::MetalBackend backend;
  model::WeightImages images;
  std::shared_ptr<model::SsdReaders> readers;
  model::SafetensorsCheckpoint checkpoint;
  const model::SourceTensor *lmHead = nullptr;
  ClefHead head;
  model::Qwen4ExpLayout layout;
  model::Qwen4ExpWeights weights;
  model::VisionTowerWeights vision;
  model::QwenTargetGeometry targetGeom;
  ops::ExecutionPlans operators;
  model::RuntimeGeometry runtimeGeom;
  model::PrefillArena prefillArena;
  std::unique_ptr<model::QwenTarget> target;
  uint32_t maxPages = 0;
  uint32_t extentPages = 0;
  uint32_t allocatedExtents = 0;
  kv::PageStorage kvPages;
  metal::MetalBuffer pageTableBuffer;
  metal::MetalBuffer indexTableBuffer;
  std::array<metal::MetalBuffer, 2> stateBases;
  std::array<model::GdnParityBuffers, 2> states;

  ClefEngine(const Options &options)
      : backend(options.metallib.string()),
        images(backend, "clef-2"),
        readers(std::make_shared<model::SsdReaders>(8u)),
        checkpoint(options.checkpoint),
        lmHead(&checkpoint.require("lm_head.weight")),
        head(checkpoint),
        layout(model::kQwen4_35BLayout),
        weights(loadWeights(options)),
        vision(model::loadVisionTowerWeights(backend, images,
            model::VisionLoader(options.checkpoint, model::VisionSource::Safetensors,
                                ops::visionLayout(ops::VisionTower::Qwen, layout.hiddenSize)))),
        targetGeom(buildTargetGeometry()),
        operators(backend.capabilities(), ops::Int8Activations::Off),
        runtimeGeom(buildRuntimeGeometry()),
        prefillArena(backend, runtimeGeom, operators),
        target(model::makeQwenTarget(weights, targetGeom, backend, operators, 1)),
        maxPages((kMaxContextTokens + kv::kPageTokens - 1) / kv::kPageTokens),
        extentPages(targetGeom.kvLayout.extentPagesFor(maxPages)),
        kvPages(backend, metal::admittedWithin, targetGeom.kvLayout,
                ((maxPages + extentPages - 1) / extentPages) * extentPages, extentPages),
        pageTableBuffer(backend.allocateBuffer(uint64_t{kvPages.pageCount()} * sizeof(uint64_t),
                                               metal::BufferStorage::Shared, "clef-page-table")),
        indexTableBuffer(backend.allocateBuffer(uint64_t{kvPages.pageCount()} * sizeof(uint64_t),
                                                metal::BufferStorage::Shared, "clef-index-table")) {
    if (lmHead->dtype != "BF16" || lmHead->shape != std::vector<uint64_t>{layout.vocabularySize, layout.hiddenSize})
      throw std::invalid_argument("expected BF16 [248320, 2048] lm_head.weight");
    const uint64_t cellBytes = targetGeom.stateLayout.cellBytes();
    for (size_t i = 0; i < 2; ++i) {
      stateBases[i] = backend.allocateBuffer(cellBytes, metal::BufferStorage::Shared, "clef-gdn-state");
      states[i] = model::gdnCellBuffers(backend, stateBases[i], targetGeom.stateLayout);
    }
  }

  model::Qwen4ExpWeights loadWeights(const Options &options) {
    model::SparseRowStoreOptions tableOpts = model::streamedTableRows(layout);
    tableOpts.cacheBytes = options.pleMemoryBytes;
    tableOpts.readers = readers;

    model::ExpertStoreOptions expertOpts{};
    if (options.expertMemoryBytes > 0) {
      expertOpts.memoryBytes = options.expertMemoryBytes;
      expertOpts.floorBytes = options.expertMemoryBytes;
      expertOpts.readers = readers;
    }

    model::SafetensorsTargetLoader loader(backend, images, options.checkpoint, model::safetensorsTargetPlan(layout),
                                          tableOpts, expertOpts, model::gguf::Float16Weights::Published);
    return model::loadQwen4ExpWeights(backend, layout, std::ref(loader));
  }

  model::QwenTargetGeometry buildTargetGeometry() {
    static constexpr std::array<uint32_t, 2> kCapture{15, 27};
    model::QwenTargetGeometry g = model::qwenTargetGeometry(weights, kCapture);
    g.kvLayout = layout.kvLayout();
    g.kvLayout.format = kv::Format::BFloat16;
    g.stateLayout = layout.gdnStateLayout();
    g.stateLayout.format = ops::GdnStateFormat::Float32;
    g.lanes = 1;
    g.shardedSelection = false;
    if (weights.experts) g.moeInt8Experts = false;
    return g;
  }

  model::RuntimeGeometry buildRuntimeGeometry() {
    model::RuntimeGeometry g;
    g.target = targetGeom;
    g.draft = model::DFlashDraftLayout{};
    g.draft.layers = 1;
    g.draft.hiddenSize = 64;
    g.draft.kvHeads = 1;
    g.draft.attentionHeadDimension = 64;
    g.draft.attentionSize = 64;
    g.draft.qkvSize = 192;
    g.draft.rotaryTheta = layout.rotaryTheta;
    g.draft.targetLayerCount = 2;
    g.prefillChunks = 1;
    g.prefillChunkRows = model::kPrefillRows;
    g.streamedExperts = weights.experts != nullptr;
    g.targetScratch = model::qwenTargetScratchBytes(layout, targetGeom, 1,
                                                    weights.streamedTable ? weights.streamedTable->table().rowBytes : 0);
    g.layout = layout;
    return g;
  }

  void ensurePagesAllocated(uint32_t pageCount) {
    const uint32_t neededExtents = (pageCount + extentPages - 1) / extentPages;
    while (allocatedExtents < neededExtents) {
      const metal::AllocationResult result = kvPages.allocateExtent(allocatedExtents, kv::PageForm::Full);
      if (!result)
        throw std::runtime_error(std::string("failed to allocate KV extent for Clef prefill: ") +
                                 metal::allocationFailureName(result.failure));
      ++allocatedExtents;
    }
  }

  std::vector<float> runBackbone(std::span<const uint32_t> ids, NSArray *records, PointerReadout *pointer = nullptr,
                                 std::vector<uint16_t> *taps = nullptr, int layer = -1) {
    if (ids.empty()) throw std::invalid_argument("Clef input is empty");
    if (ids.size() > kMaxContextTokens) throw std::invalid_argument("Clef input exceeds 16384 tokens");
    const uint32_t seqLen = static_cast<uint32_t>(ids.size());
    for (uint32_t id : ids)
      if (id >= layout.vocabularySize)
        throw std::invalid_argument("Clef token id out of range");

    const auto pictures = encodeImages(records, ids, backend, vision.tensors);
    const uint32_t pageCount = (seqLen + kv::kPageTokens - 1) / kv::kPageTokens;
    ensurePagesAllocated(pageCount);

    std::vector<uint32_t> pages(pageCount);
    for (uint32_t i = 0; i < pageCount; ++i) pages[i] = i;
    kvPages.clearPages(pages);
    kvPages.writeEntries(pages, 0, pageTableBuffer);
    kvPages.writeIndexEntries(pages, 0, indexTableBuffer);
    std::memset(stateBases[0].contents(), 0, stateBases[0].sizeBytes());

    const uint32_t hiddenSize = layout.hiddenSize;
    std::vector<float> hidden(static_cast<size_t>(seqLen) * hiddenSize);

    model::QwenTargetPrefillBuffers buffers = makePrefillBuffers(prefillArena);
    const metal::MetalBuffer inputTokensBuf = prefillArena.get(model::PrefillTensor::InputTokens, 0);
    const metal::MetalBuffer targetPosBuf = prefillArena.get(model::PrefillTensor::TargetPositions, 0);
    const metal::MetalBuffer draftPosBuf = prefillArena.get(model::PrefillTensor::DraftPositions, 0);
    const metal::MetalBuffer targetInvFreq = prefillArena.get(model::PrefillTensor::TargetInverseFrequencies);
    const metal::MetalBuffer draftInvFreq = prefillArena.get(model::PrefillTensor::DraftInverseFrequencies);
    const metal::MetalBuffer draftCos = prefillArena.get(model::PrefillTensor::DraftRopeCos, 0);
    const metal::MetalBuffer draftSin = prefillArena.get(model::PrefillTensor::DraftRopeSin, 0);

    model::QwenTargetRequest request;
    request.tokens = ids;
    request.rotary = [&pictures](uint64_t p) { return model::imageRopePosition(pictures, p); };

    const uint32_t chunkCap = model::kPrefillRows;
    uint32_t pos = 0;
    uint32_t chunkIdx = 0;
    while (pos < seqLen) {
      const uint32_t rows = std::min(chunkCap, seqLen - pos);
      *static_cast<SplashLaneRows *>(buffers.laneRows.contents()) = {0, rows};
      auto *tokPtr = static_cast<uint32_t *>(inputTokensBuf.contents());
      std::memcpy(tokPtr, ids.data() + pos, rows * sizeof(uint32_t));
      auto *posPtr = static_cast<uint32_t *>(targetPosBuf.contents());
      for (uint32_t r = 0; r < rows; ++r) {
        const auto rotary = request.rotary(pos + r);
        std::copy(rotary.begin(), rotary.end(), posPtr + 3 * r);
      }

      const uint32_t chunkPages = (pos + rows + kv::kPageTokens - 1) / kv::kPageTokens;
      const uint32_t stagedRows = (rows + model::kTileRows - 1) / model::kTileRows * model::kTileRows;
      const model::GdnParityBuffers &inState = states[chunkIdx & 1];
      const model::GdnParityBuffers &outState = states[(chunkIdx + 1) & 1];

      model::QwenTargetPrefillSequence sequence{};
      sequence.lane = 0;
      sequence.rowBegin = 0;
      sequence.rows = rows;
      sequence.tokens = ids.subspan(pos, rows);
      sequence.request = request;
      sequence.chunk = ops::PagedAttention::chunkParams(pos, rows, stagedRows, chunkPages);
      sequence.pageTables = std::span(&pageTableBuffer, 1);
      sequence.indexTable = indexTableBuffer;
      sequence.convolutionIn = inState.convolutionLayers;
      sequence.convolutionOut = outState.convolutionLayers;
      sequence.recurrentIn = inState.recurrentLayers;
      sequence.recurrentOut = outState.recurrentLayers;
      sequence.auxiliaryIn = inState.auxiliary;
      sequence.auxiliaryOut = outState.auxiliary;

      if (taps && layer != 2) {
        sequence.captureCount = 1;
        sequence.captures[0] = {0, 0, rows};
      }
      if (pointer)
        buffers.observeQkv = [=](metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &packed) {
          pointer->capture(graph, layer, packed, pos, rows);
        };
      const model::QwenTargetPrefillChunk chunk{buffers, std::span(&sequence, 1), rows, nullptr};
      metal::CommandGraph graph;
      ops::RoPE::addTables(graph, targetPosBuf, draftPosBuf, targetInvFreq, draftInvFreq, buffers.ropeCos,
                           buffers.ropeSin, draftCos, draftSin,
                           {.target_rows = rows,
                            .draft_rows = 0,
                            .target_scale = targetGeom.ropeScaling.attentionFactor()},
                           chunkCap, targetGeom.rotaryPairs);
      target->addEmbedding(graph, inputTokensBuf, buffers.hidden[0], rows);
      std::vector<model::QwenTargetImageRows> imageRows;
      for (const auto &picture : pictures) {
        const uint32_t begin = std::max(pos, picture.span.offset);
        const uint32_t end = std::min(pos + rows, picture.span.end());
        if (begin >= end) continue;
        ops::RowCopy::add(graph, picture.embeddings, {begin - picture.span.offset, hiddenSize, 0},
                          buffers.hidden[0], {begin - pos, hiddenSize, 0}, end - begin, hiddenSize);
        imageRows.push_back({begin - pos, end - begin});
      }
      sequence.imageRows = imageRows;
      model::SpilledKvReads spilled;
      const std::vector<metal::MetalBuffer> outputs =
          target->addPrefill(graph, std::span(&chunk, 1), kvPages, spilled, {0, layout.layers}, nullptr);
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());

      const auto *bf16Out = static_cast<const uint16_t *>(outputs[0].contents());
      float *dst = hidden.data() + static_cast<size_t>(pos) * hiddenSize;
      const size_t elems = static_cast<size_t>(rows) * hiddenSize;
      for (size_t i = 0; i < elems; ++i) dst[i] = model::widenBfloat16(bf16Out[i]);
      if (taps) {
        // The first two taps are the next mix after blocks 16 and 28.
        // Layer index 2 selects the final mix instead.
        const auto *mid = static_cast<const uint16_t *>(buffers.captured.contents());
        for (uint32_t row = 0; row < rows; ++row) {
          if (layer == 0)
            taps->insert(taps->end(), mid + 2 * row * hiddenSize, mid + (2 * row + 1) * hiddenSize);
          else if (layer == 1)
            taps->insert(taps->end(), mid + (2 * row + 1) * hiddenSize, mid + 2 * (row + 1) * hiddenSize);
          else
            taps->insert(taps->end(), bf16Out + row * hiddenSize, bf16Out + (row + 1) * hiddenSize);
        }
      }

      pos += rows;
      ++chunkIdx;
    }
    return hidden;
  }

  std::vector<float> gatherLexical(std::span<const uint32_t> ids, std::span<const Span> options) const {
    const uint32_t hiddenSize = layout.hiddenSize;
    const uint64_t rowBytes = uint64_t{hiddenSize} * sizeof(uint16_t);
    size_t totalTokens = 0;
    for (const Span s : options) {
      if (s.end <= s.begin || s.end > ids.size())
        throw std::invalid_argument("Clef option span out of range");
      totalTokens += (s.end - s.begin);
    }
    std::vector<float> lexical(totalTokens * hiddenSize);
    std::vector<uint16_t> raw(hiddenSize);
    size_t outRow = 0;
    for (const Span s : options) {
      for (uint32_t pos = s.begin; pos < s.end; ++pos, ++outRow) {
        const uint32_t tokenId = ids[pos];
        if (tokenId >= layout.vocabularySize)
          throw std::invalid_argument("Clef token id out of range");
        lmHead->read(uint64_t{tokenId} * rowBytes, {reinterpret_cast<uint8_t *>(raw.data()), rowBytes});
        float *dst = lexical.data() + outRow * hiddenSize;
        for (uint32_t d = 0; d < hiddenSize; ++d) dst[d] = model::widenBfloat16(raw[d]);
      }
    }
    return lexical;
  }

  std::vector<std::vector<float>> score(std::span<const uint32_t> ids, std::span<const Span> questions,
                                        std::span<const Span> options, std::span<const uint32_t> counts,
                                        std::span<const uint32_t> types, NSArray *records) {
    const std::vector<float> hidden = runBackbone(ids, records);
    const std::vector<float> lexical = gatherLexical(ids, options);
    return head.score(HeadRequest{
        .hidden = hidden,
        .lexical = lexical,
        .seqLen = static_cast<uint32_t>(ids.size()),
        .questions = questions,
        .options = options,
        .counts = counts,
        .types = types,
    });
  }
};

std::vector<uint32_t> parseUintArray(NSDictionary *dict, NSString *key) {
  id obj = dict[key];
  if (![obj isKindOfClass:[NSArray class]])
    throw std::invalid_argument("missing array field " + std::string([key UTF8String]));
  NSArray *arr = static_cast<NSArray *>(obj);
  std::vector<uint32_t> out;
  out.reserve(arr.count);
  for (id item in arr) {
    if (![item isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)item) == CFBooleanGetTypeID())
      throw std::invalid_argument("invalid integer in " + std::string([key UTF8String]));
    const long long v = [item longLongValue];
    if (v < 0 || v > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument("integer out of range in " + std::string([key UTF8String]));
    out.push_back(static_cast<uint32_t>(v));
  }
  return out;
}

std::vector<Span> parseSpanArray(NSDictionary *dict, NSString *key) {
  id obj = dict[key];
  if (![obj isKindOfClass:[NSArray class]])
    throw std::invalid_argument("missing span array field " + std::string([key UTF8String]));
  NSArray *arr = static_cast<NSArray *>(obj);
  std::vector<Span> out;
  out.reserve(arr.count);
  for (id pairObj in arr) {
    if (![pairObj isKindOfClass:[NSArray class]] || [pairObj count] != 2)
      throw std::invalid_argument("invalid span pair in " + std::string([key UTF8String]));
    NSArray *pair = static_cast<NSArray *>(pairObj);
    for (NSUInteger j = 0; j < 2; ++j) {
      id item = pair[j];
      if (![item isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)item) == CFBooleanGetTypeID())
        throw std::invalid_argument("invalid span integer in " + std::string([key UTF8String]));
    }
    const long long b = [pair[0] longLongValue];
    const long long e = [pair[1] longLongValue];
    if (b < 0 || e < 0 || b > std::numeric_limits<uint32_t>::max() || e > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument("span out of range in " + std::string([key UTF8String]));
    out.push_back(Span{static_cast<uint32_t>(b), static_cast<uint32_t>(e)});
  }
  return out;
}

}

int serve(int argc, char **argv) {
  @autoreleasepool {
    std::unique_ptr<ClefEngine> engine;
    try {
      const Options options = parseOptions(argc, argv);
      validateCheckpoint(options.checkpoint);
      engine = std::make_unique<ClefEngine>(options);
      emitJson(@{@"ready" : @YES, @"backend" : @"metal", @"vision" : @YES, @"pointer" : @1,
                 @"pointer_layers" : @[@16, @28, @40]});
    } catch (const std::exception &error) {
      emitJson(@{@"error" : [NSString stringWithUTF8String:error.what()]});
      return 1;
    }

    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      @autoreleasepool {
        try {
          NSData *data = [NSData dataWithBytes:line.data() length:line.size()];
          NSError *jsonError = nil;
          id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jsonError];
          if (![parsed isKindOfClass:[NSDictionary class]])
            throw std::invalid_argument("Clef request must be a JSON object");
          NSDictionary *req = static_cast<NSDictionary *>(parsed);
          const std::vector<uint32_t> ids = parseUintArray(req, @"ids");
          if (req[@"pointer"]) {
            const auto spans = parseSpanArray(req, @"pointer");
            if (spans.empty()) throw std::invalid_argument("missing Clef pointer source");
            PointerReadout pointer(engine->backend, ids.size(), spans);
            const bool capture = req[@"pointer_layer"] != nil;
            const int layer = [req[@"pointer_layer"] intValue];
            std::vector<uint16_t> taps;
            if (capture) {
              if (layer < 0 || layer > 2) throw std::invalid_argument("invalid pointer layer");
              taps.reserve(ids.size() * engine->layout.hiddenSize);
            }
            engine->runBackbone(ids, nil, &pointer, capture ? &taps : nullptr, layer);
            auto scores = pointer.project(engine->weights);
            NSData *bytes = [NSData dataWithBytesNoCopy:scores.data()
                                                 length:scores.size() * sizeof(float) freeWhenDone:NO];
            NSMutableDictionary *reply = [@{@"affinities" : [bytes base64EncodedStringWithOptions:0],
                                            @"tokens" : @(ids.size())} mutableCopy];
            if (capture) {
              NSData *states = [NSData dataWithBytesNoCopy:taps.data()
                                                    length:taps.size() * sizeof(uint16_t) freeWhenDone:NO];
              reply[@"pointer_hidden"] = [states base64EncodedStringWithOptions:0];
            }
            emitJson(reply);
            continue;
          }
          const std::vector<Span> questions = parseSpanArray(req, @"questions");
          const std::vector<Span> options = parseSpanArray(req, @"options");
          const std::vector<uint32_t> counts = parseUintArray(req, @"counts");
          const std::vector<uint32_t> types = parseUintArray(req, @"types");

          const auto probs = engine->score(ids, questions, options, counts, types, req[@"images"]);
          NSMutableArray *rows = [NSMutableArray arrayWithCapacity:probs.size()];
          for (const std::vector<float> &row : probs) {
            NSMutableArray *vals = [NSMutableArray arrayWithCapacity:row.size()];
            for (float p : row) [vals addObject:@(static_cast<double>(p))];
            [rows addObject:vals];
          }
          emitJson(@{@"probabilities" : rows, @"tokens" : @(ids.size())});
        } catch (const std::invalid_argument &error) {
          emitJson(@{@"error" : [NSString stringWithUTF8String:error.what()], @"status" : @400});
        } catch (const std::exception &error) {
          emitJson(@{@"error" : [NSString stringWithUTF8String:error.what()], @"status" : @500});
        }
      }
    }
    return 0;
  }
}

}

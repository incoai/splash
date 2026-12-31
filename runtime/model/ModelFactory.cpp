#include "ModelFactory.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/ExpertStore.hpp"
#include "model/GgufTarget.hpp"
#include "model/LoraAdapter.hpp"
#include "model/QwenState.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/VisionLoader.hpp"
#include "StderrLine.hpp"

#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "metal/abi/QuantFormat.h"

namespace splash::model {

std::unique_ptr<VisionLoader> planVisionLoader(const std::filesystem::path &root, const ModelDescriptor &descriptor) {
  if (!descriptor.hasVision()) return nullptr;
  return std::make_unique<VisionLoader>(root / "vision", descriptor.visionSource, descriptor.vision);
}

VisionTowerWeights loadVisionWeights(metal::MetalBackend &backend, WeightImages &images,
                                     const VisionLoader *loader, bool deferred) {
  return loader ? loadVisionTowerWeights(backend, images, *loader, deferred) : VisionTowerWeights{};
}

namespace {

template <class Layout>
TargetWeights readTarget(metal::MetalBackend &backend, WeightImages &, const ModelDescriptor &, const Layout &layout,
                         const QwenTargetFiles &files) {
  return loadTargetWeights(backend, layout, files);
}
TargetWeights readTarget(metal::MetalBackend &backend, WeightImages &images, const ModelDescriptor &descriptor,
                         const Qwen4ExpLayout &layout, const QwenTargetFiles &files) {
  std::function<WeightFile()> openLoop;
  if (descriptor.loopAdapter) openLoop = planQwen4Loop(backend, images, *descriptor.loopAdapter, layout);
  return loadTargetWeights(backend, layout, files, openLoop);
}

} // namespace

StreamedParts StreamedParts::loaded(const LoadedModel &model, bool kv) noexcept {
  const SparseRowStore *table = model.streamedTable();
  return {.experts = model.expertStore() != nullptr, .tableRowBytes = table ? table->table().rowBytes : 0, .kv = kv};
}

namespace {

TargetWeights loadTarget(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &root,
                         const ModelDescriptor &descriptor, const ModelLoadOptions &options, uint64_t loanBytes = 0) {
  ExpertStoreOptions experts{.memoryBytes = options.expertMemoryBytes,
                             .lentBytes = options.expertLentBytes,
                             .floorShare = options.expertFloorShare,
                             .readers = options.readers,
                             .loanBytes = loanBytes,
                             .fileCache = options.expertFileCache};
  // Lent memory comes and goes in eighths: a claim takes little more than it needs.
  if (experts.lentBytes)
    experts.elasticChunkBytes = std::min(kExpertElasticChunkBytes, experts.lentBytes / 8);
  // Two row groups take longer from split planes. A step of many lanes holds about four rows of each, or its block.
  const uint32_t laneRows = options.verifyRows == VerifyRows::All ? ExecutionLimits::draftQueryRows : 4;
  const bool splitHead = options.lanes * laneRows <= ops::kMatrixGroupRows;
  TargetWeights target = std::visit(
      [&](const auto &layout) -> TargetWeights {
        const std::filesystem::path directory = root / "target";
        SparseRowStoreOptions table = streamedTableRows(layout);
        table.cacheBytes = options.streamedTableBytes;
        table.readers = options.readers;
        table.fileCache = options.tableFileCache;
        switch (descriptor.targetSource) {
        case TargetSource::Safetensors: {
          const auto plan = safetensorsTargetPlan(layout, descriptor.integerSchemes);
          SafetensorsTargetLoader loader(backend, images, directory, plan, table, experts, options.weights,
                                         descriptor.oqh);
          if (splitHead) loader.splitHead();
          return readTarget(backend, images, descriptor, layout, std::ref(loader));
        }
        case TargetSource::Gguf: {
          GgufTargetLoader loader(backend, images, findTargetGgufs(directory), ggufTargetPlan(layout), table,
                                  experts, options.weights);
          if (splitHead) loader.splitHead();
          return readTarget(backend, images, descriptor, layout, std::ref(loader));
        }
        }
        throw std::invalid_argument("unknown target source");
      },
      descriptor.target);
  if (descriptor.lora)
    std::visit([&](auto &weights) { attachLoraAdapter(backend, weights, root / "lora", *descriptor.lora); }, target);
  return target;
}

} // namespace

LoadedModel plannedTarget(metal::MetalBackend &backend, const std::filesystem::path &root,
                          const ModelDescriptor &descriptor, const ModelLoadOptions &options) {
  if (!descriptor.valid()) throw std::invalid_argument("model descriptor is invalid");
  LoadedModel result;
  result.descriptor = descriptor;
  // Released before the first image, which only reserves the images' load.
  result.images = std::make_shared<WeightImages>(backend, descriptor.sourceIdentity);
  result.images->release();
  result.target = loadTarget(backend, *result.images, root, descriptor, options);
  return result;
}

QwenTargetGeometry targetGeometry(const LoadedModel &model) {
  return std::visit(
      [&](const auto &weights) { return qwenTargetGeometry(weights, model.descriptor.draft.targetLayerIds()); },
      model.target);
}

std::optional<std::vector<uint16_t>> recoverUnderflowedQ6kRow(std::span<const uint8_t> raw, uint32_t width) {
  constexpr uint32_t kQ6kBlockElems = 256, kQ6kBlockBytes = 210;
  if (!width || width % kQ6kBlockElems != 0) return std::nullopt;
  const uint32_t blocks = width / kQ6kBlockElems;
  if (raw.size() != uint64_t{blocks} * kQ6kBlockBytes) return std::nullopt;

  bool underflowed = false;
  for (uint32_t b = 0; b < blocks && !underflowed; ++b) {
    const uint8_t *blk = raw.data() + uint64_t{b} * kQ6kBlockBytes;
    const uint16_t dBits = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8);
    if ((dBits & 0x7FFFu) != 0) continue;
    for (uint32_t s = 0; s < 16; ++s) {
      if (blk[192 + s] != 0) {
        underflowed = true;
        break;
      }
    }
  }
  if (!underflowed) return std::nullopt;

  // fp16 rounds |d| < 2^-25 (~2.98e-8) to +-0.0; 0.7 * 2^-25 sits in the middle of the underflow band.
  const float kUnderflowScale = std::ldexp(0.7f, -25);
  std::vector<uint16_t> recovered(width);
  for (uint32_t b = 0; b < blocks; ++b) {
    const uint8_t *blk = raw.data() + uint64_t{b} * kQ6kBlockBytes;
    const uint16_t dBits = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8);
    float d = 0.0f;
    if ((dBits & 0x7FFFu) == 0) {
      d = (dBits & 0x8000u) ? -kUnderflowScale : kUnderflowScale;
    } else {
      _Float16 h;
      std::memcpy(&h, &dBits, sizeof(h));
      d = static_cast<float>(h);
    }
    for (uint32_t l = 0; l < kQ6kBlockElems; ++l) {
      const uint32_t n = l / 128, r = l % 128, quarter = r / 32, pos = r % 32;
      const uint32_t lo = (blk[n * 64 + (quarter & 1) * 32 + pos] >> ((quarter >> 1) * 4)) & 15u;
      const uint32_t hi = (blk[128 + n * 32 + pos] >> (2 * quarter)) & 3u;
      const auto sc = static_cast<int8_t>(blk[192 + n * 8 + 2 * quarter + pos / 16]);
      const float v = d * static_cast<float>(sc) * static_cast<float>(static_cast<int>(lo | (hi << 4)) - 32);
      uint32_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      recovered[b * kQ6kBlockElems + l] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    }
  }
  return recovered;
}

static LoadedModel loadPlannedModel(metal::MetalBackend &backend,
                                    const std::filesystem::path &root,
                                    const ModelDescriptor &descriptor,
                                    const ModelLoadOptions &options) {
  LoadedModel result;
  result.descriptor = descriptor;
  if (!result.descriptor.valid())
    throw std::invalid_argument("model descriptor is invalid");
  result.images = std::make_shared<WeightImages>(backend, result.descriptor.sourceIdentity);
  WeightImages &images = *result.images;
  // Every source's metadata is checked before the first image is written: the target's by its loader, a LoRA
  // adapter's by the sizing before the load (streamableWeights).
  const auto vision = planVisionLoader(root, result.descriptor);
  DraftCheckpointLoader draft(backend, images, root / "draft", result.descriptor.draft);
  result.target =
      loadTarget(backend, images, root, result.descriptor, options, vision ? vision->imagePlan().bytes : 0);
  const ExpertStore *experts = result.expertStore();
  if (experts)
    std::visit([&](auto &weights) { weights.actualAllocatedBytes -= experts->stats().loanBytes; }, result.target);
  result.draft = loadDFlashDraftWeights(backend, draft, result.descriptor.draft);
  if (!result.draft.maskEmbedding) {
    // Low-norm unused mask tokens (e.g. NemoChonk token 999, max ~1e-4) underflow Q6_K's fp16 superblock scale `d`
    // (|d| < 2^-25) to +-0.0 while keeping their sign bit, int8 sub-block scales, and 6-bit codes intact. Without a
    // shipped mask_embedding.safetensors, decoding the row with d=+-0 collapses the draft mask input to zero.
    const uint32_t maskToken = std::visit([](const auto &l) { return l.maskToken; }, result.descriptor.target);
    const ops::EmbeddingWeights &table =
        std::visit([](const auto &w) -> const ops::EmbeddingWeights & { return w.tokenEmbedding; }, result.target);
    const uint32_t width = result.draft.layout.hiddenSize;
    constexpr uint32_t kQ6kBlockElems = 256, kQ6kBlockBytes = 210;
    if (table.rows().formatId == GGUF_FMT_Q6K && maskToken < table.outputSize && table.inputSize == width &&
        width % kQ6kBlockElems == 0) {
      const uint64_t rowBytes = uint64_t{width / kQ6kBlockElems} * kQ6kBlockBytes;
      std::vector<uint8_t> raw;
      if (SparseRowStore *stream = result.streamedTable()) {
        if (stream->table().rowBytes == rowBytes) {
          raw.resize(rowBytes);
          uint32_t slot = 0;
          stream->stage(std::span(&maskToken, 1), raw, std::span(&slot, 1), SparseRowUse::Decode);
        }
      } else if (const auto *base = static_cast<const uint8_t *>(table.rows().rows.contents())) {
        if (uint64_t{maskToken + 1} * rowBytes <= table.rows().rows.sizeBytes()) {
          raw.assign(base + uint64_t{maskToken} * rowBytes, base + uint64_t{maskToken + 1} * rowBytes);
        }
      }
      if (const auto recovered = recoverUnderflowedQ6kRow(raw, width)) {
        const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
        result.draft.maskEmbedding =
            backend.allocateBuffer(uint64_t{width} * kBFloat16Bytes, metal::BufferStorage::Shared,
                                   "recovered-mask-embedding");
        std::memcpy(result.draft.maskEmbedding.contents(), recovered->data(), uint64_t{width} * kBFloat16Bytes);
        result.draft.actualAllocatedBytes +=
            metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
        logLine("Draft mask token ", maskToken,
                " has underflowed Q6_K scales; recovered mask embedding from its quantized codes.");
      }
    }
  }
  result.vision = loadVisionWeights(backend, images, vision.get(), experts != nullptr);

  std::vector<WeightFileRecord> records(result.targetFiles().begin(),
                                        result.targetFiles().end());
  records.insert(records.end(), result.draft.files.begin(),
                 result.draft.files.end());
  records.insert(records.end(), result.vision.files.begin(),
                 result.vision.files.end());
  result.manifestFingerprintSha256 = weightManifestFingerprint(records);
  if (result.descriptor.lora)
    result.manifestFingerprintSha256 =
        weightDigest(result.manifestFingerprintSha256 + " target " + result.targetManifestFingerprint());
  return result;
}

LoadedModel loadModel(metal::MetalBackend &backend, const std::filesystem::path &root,
                      const ModelDescriptor &descriptor, const ModelLoadOptions &options) {
  for (;;)
    try {
      return loadPlannedModel(backend, root, descriptor, options);
    } catch (const MixedQ4K &error) {
      logLine("Loading the weights again: ", error.what(), ".");
    }
}

std::string stepCostsKey(const LoadedModel &model, const kv::PageStorage &kvPages,
                         const QwenStateStorage &stateStorage, const ops::ExecutionPlans &operators,
                         const metal::MetalBackend &backend, std::string_view buildId) {
  // The macOS version and build, as the kernel names them.
  const auto kernel = [](const char *name) {
    std::array<char, 64> value{};
    size_t size = value.size();
    return sysctlbyname(name, value.data(), &size, nullptr, 0) ? std::string() : std::string(value.data());
  };
  const ExpertStoreStats experts = model.expertStore() ? model.expertStore()->stats() : ExpertStoreStats{};
  const SparseRowStore *table = model.streamedTable();
  const bool splitHead =
      std::visit([](const auto &target) { return target.logitsProjection.shape().formats.split; }, model.target);
  return "verify budget step costs models " + model.manifestFingerprintSha256 + " kv " +
         std::string(kv::formatName(kvPages.layout().format)) + " state " +
         std::string(ops::formatName(stateStorage.layout().target.format)) + " int8 activations " +
         std::to_string(static_cast<int>(operators.linear().int8Activations())) + " split head " +
         std::to_string(splitHead) + " experts " +
         std::to_string(experts.capBytes) + " floor " + std::to_string(experts.floorBytes) + " table " +
         std::to_string(table ? table->committedBytes() : 0) + " device " + backend.capabilities().deviceName +
         " macos " + kernel("kern.osproductversion") + " " + kernel("kern.osversion") + " build " +
         std::string(buildId);
}

} // namespace splash::model

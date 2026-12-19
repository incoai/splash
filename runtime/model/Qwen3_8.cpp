#include "model/Qwen3_8.hpp"
#include "model/Qwen3_8Loop.hpp"
#include "model/QwenTargetLoader.hpp"

#include <cstring>
#include <map>

namespace splash::model {
namespace {

// Attaches a Prism ML GGUF's input rotation, which gguf::planImages checked
// names every quantized tensor of the target and its token table: every block
// projection multiplies H (D x) (ops::InputRotation), the token table gathers
// D (H r), and the GDN writes its value heads grouped, the order of the
// rotated output projection's inputs. One signs buffer per input width; the
// manifest fingerprint covers the signs.
void rotateInputs(metal::MetalBackend &backend, Qwen3_8Weights &weights, const GgufRotation &rotation) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  std::map<uint32_t, metal::MetalBuffer> signs;
  std::string identity = weights.manifestFingerprintSha256 + " input rotation";
  for (const auto &[width, values] : rotation.signs) {
    metal::MetalBuffer buffer = backend.allocateBuffer(width, metal::BufferStorage::Shared, "rotation-signs");
    std::memcpy(buffer.contents(), values.data(), width);
    identity += " " + std::to_string(width) + ":" +
                weightDigest(std::span(reinterpret_cast<const uint8_t *>(values.data()), values.size()));
    signs.emplace(width, std::move(buffer));
  }
  const auto signsOf = [&](uint32_t width) {
    const auto found = signs.find(width);
    if (found == signs.end()) throw WeightStoreError("the rotation has no signs of width " + std::to_string(width));
    return found->second;
  };
  const auto rotate = [&](ops::Projection &projection) { projection.rotation.signs = signsOf(projection.inputSize); };
  for (auto &layer : weights.layers) {
    std::visit([&](auto &mixer) {
      rotate(mixer.inputProjection);
      rotate(mixer.outputProjection);
    }, layer.mixer);
    if (auto *gdn = std::get_if<QwenGdnWeights>(&layer.mixer)) gdn->outputHeadOrder = ops::GdnHeadOrder::Grouped;
    rotate(layer.gateProjection);
    rotate(layer.upProjection);
    rotate(layer.downProjection);
  }
  rotate(weights.logitsProjection);
  weights.tokenEmbedding.rotation.signs = signsOf(weights.tokenEmbedding.inputSize);
  weights.manifestFingerprintSha256 = weightDigest(identity);
  weights.actualAllocatedBytes += metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
}

} // namespace

const ops::BlockMoeWeights *qwenMoeBlock(const Qwen3_8LayerWeights &) noexcept { return nullptr; }
std::optional<ops::SwiGluProjections> denseFfn(const Qwen3_8LayerWeights &layer) noexcept {
  return ops::SwiGluProjections{&layer.gateProjection, &layer.upProjection, &layer.downProjection};
}

Qwen3_8Weights loadQwen3_8Weights(metal::MetalBackend &backend, Qwen3_8Layout layout,
                                  const QwenTargetFiles &files, Qwen3_8LoopFiles *loop) {
  const auto readFfn = [&](WeightFile &file, Qwen3_8LayerWeights &layer, const BlockTargetFormat &format, uint32_t) {
    layer.gateProjection =
        format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
    layer.upProjection =
        format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
    layer.downProjection =
        format.projection(file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
  };
  Qwen3_8Weights weights = loadQwenTarget<Qwen3_8Weights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        Qwen3_8Weights result;
        result.layout = layout;
        const uint32_t physical = layout.weightLayerCount();
        std::vector<Qwen3_8LayerWeights> base;
        base.reserve(physical);
        for (uint32_t index = 0; index < physical; ++index) {
          const bool fullAttention = layout.isFullAttentionLayer(index);
          WeightFile file = loader.layer(index);
          auto &layer = base.emplace_back();
          layer.inputNorm = format.norm(file, layout.hiddenSize, "input-norm");
          layer.mixer = readQwenMixer(file, format, layout, fullAttention);
          layer.postAttentionNorm = format.norm(file, layout.hiddenSize, "post-attention-norm");
          readFfn(file, layer, format, index);
          file.finish();
          result.files.push_back(file.record());
        }
        if (layout.loopRes.enabled()) {
          // The routing weights: a GGUF's own tables, or a LoopRes adapter's folder.
          const auto *gguf = std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files);
          if (!gguf && !loop) throw WeightStoreError("LoopRes needs a GGUF checkpoint or a LoopRes adapter folder");
          WeightFile file = gguf ? gguf->get().table() : loop->open();
          LoopResWeights routing;
          routing.config = layout.loopRes;
          const uint64_t hidden = layout.hiddenSize;
          const LoopResConfig &lr = layout.loopRes;
          const uint64_t sites = lr.numSites();
          const uint64_t keyIds = lr.numKeyIds();
          const uint64_t relSlots = 1 + uint64_t{lr.maxLoops} * lr.superblocks();
          routing.normKey = readNorm(file, layout.hiddenSize, true, "loopres-norm-key", SPLASH_RMS_EPSILON);
          routing.normQuery = readNorm(file, layout.hiddenSize, true, "loopres-norm-query", SPLASH_RMS_EPSILON);
          routing.kLoop = file.section(keyIds * hidden * kFloat32Bytes, "loopres-k-loop");
          routing.relBias = file.section(sites * lr.numHeads * relSlots * kFloat32Bytes, "loopres-rel-bias");
          routing.wPseudo = file.section(sites * lr.passSlots() * hidden * kFloat32Bytes, "loopres-w-pseudo");
          routing.aQ = file.section(sites * lr.queryRank * hidden * kFloat32Bytes, "loopres-a-q");
          routing.bQ = file.section(sites * hidden * lr.queryRank * kFloat32Bytes, "loopres-b-q");
          file.finish();
          result.files.push_back(file.record());
          result.loopRes = std::move(routing);
        }
        // The applications: each runs the weights of its physical layer.
        result.layers.resize(layout.layers);
        for (uint32_t application = 0; application < layout.layers; ++application)
          result.layers[application] = base[layout.weightLayer(application)];
        readQwenTargetHead(result, layout, loader, format);
        return result;
      });
  if (const auto *gguf = std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files))
    if (const std::optional<GgufRotation> &rotation = gguf->get().rotation()) rotateInputs(backend, weights, *rotation);
  return weights;
}

} // namespace splash::model

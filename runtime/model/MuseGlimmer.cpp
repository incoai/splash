#include "model/MuseGlimmer.hpp"

#include "model/QwenTargetLoader.hpp"
#include "model/SparseRowStore.hpp"

#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace splash::model {

// A layer image holds the layer's input norm, its attention
// (readQwenAttention: its gates follow every head's queries, in the q
// tensor's segment or one of their own, MuseGlimmerGguf.cpp) and the
// attention's post norm, the norm before its FFN, the FFN's gate, up and down
// and the FFN's post norm; the head's image the weights of 1 of the token
// rows' norm before what every normed head's holds (readQwenTargetHead), as
// its GGUFs' plan lays them out. Its norms are of the layout's epsilon, as
// the format reads them, and its post norms of the post norms': the constants
// their kernels are compiled for.
MuseGlimmerWeights loadMuseGlimmerWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                                          const QwenTargetFiles &files) {
  return loadQwenTarget<MuseGlimmerWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        loader.tryUniformQ4K();
        const uint32_t hidden = layout.hiddenSize;
        // Opt-in until the int8 tile's Q4_K bound is measured beyond the 64-core M5 Ultra
        // (ProjectionCalibration::q4kInt8FromTiles); unset, every plan is the stock one.
        // The same switch takes INT8 page products in attention (PagedAttention::glimmerInt8PV), and Q8_0 and affine
        // projections onto Glimmer's own int8 walks (Projection::enableGlimmerFormats).
        const char *opt = std::getenv("SPLASH_GLIMMER_INT8_PREFILL");
        const bool enabled = opt && std::string_view(opt) == "1";
        // With it, the formats with no exact int8 walk run on weights rounded to 8 bits a 64-input group
        // (GlimmerLossy); SPLASH_GLIMMER_INT8_LOSSY=0 keeps them on the stock plans, the exact walks only.
        const char *lossyOpt = std::getenv("SPLASH_GLIMMER_INT8_LOSSY");
        const bool lossy = !(lossyOpt && std::string_view(lossyOpt) == "0");
        MuseGlimmerWeights result;
        result.layout = layout;
        result.layers.reserve(layout.layers);
        for (uint32_t index = 0; index < layout.layers; ++index) {
          WeightFile file = loader.layer(index);
          MuseGlimmerLayerWeights &layer = result.layers.emplace_back();
          layer.inputNorm = format.norm(file, hidden, "input-norm");
          layer.mixer = readQwenAttention(file, format, layout);
          // The matrix and prefill tiles reduce K in different orders.
          // Muse's INT8 KV magnifies that rounding when a lane joins a
          // wider decode. Keep the Q4_K QKV reduction across batches.
          auto &qkv = layer.mixer.inputProjection;
          qkv.keepDecodeMatrix = std::ranges::any_of(qkv.blocks().segments, [](const auto &segment) {
            return segment.formatId == GGUF_FMT_Q4K;
          });
          layer.attentionPostNorm = format.norm(file, hidden, "attention-post-norm", layout.postNormEpsilon);
          layer.ffnNorm = format.norm(file, hidden, "ffn-norm");
          layer.gateProjection = format.projection(file, layout.intermediateSize, hidden, "mlp-gate");
          layer.upProjection = format.projection(file, layout.intermediateSize, hidden, "mlp-up");
          layer.downProjection = format.projection(file, hidden, layout.intermediateSize, "mlp-down");
          layer.ffnPostNorm = format.norm(file, hidden, "ffn-post-norm", layout.postNormEpsilon);
          if (enabled) {
            for (auto *p : {&layer.mixer.inputProjection, &layer.mixer.outputProjection, &layer.gateProjection,
                            &layer.upProjection, &layer.downProjection}) {
              p->enableQ4KPrefill();
              p->enableGlimmerFormats(lossy);
            }
          }
          file.finish();
          result.files.push_back(file.record());
        }
        readQwenTargetHead(result, layout, loader, format, [&](WeightFile &file) {
          result.tokenNorm = format.norm(file, hidden, "token-norm");
        });
        return result;
      });
}

const ops::BlockMoeWeights *qwenMoeBlock(const MuseGlimmerLayerWeights &) noexcept { return nullptr; }
std::optional<ops::SwiGluProjections> denseFfn(const MuseGlimmerLayerWeights &layer) noexcept { return layer.ffn(); }

SparseRowStoreOptions streamedTableRows(const MuseGlimmerLayout &) { return {}; }

} // namespace splash::model

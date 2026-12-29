#include "model/Flint.hpp"

#include "model/QwenTargetLoader.hpp"

namespace splash::model {

// Reads a layer image's sections in the order of hybrid::layerSections.
FlintWeights loadTargetWeights(metal::MetalBackend &backend, FlintLayout layout, const QwenTargetFiles &files) {
  return loadQwenTarget<FlintWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &experts) {
        return readQwenTargetWeights<FlintWeights>(
            layout, loader, format,
            [&](WeightFile &file, FlintLayerWeights &layer, uint32_t index) {
              if (layout.isMoeLayer(index)) layer.ffn = readMoeBlock(file, layout, experts, layout.moeBlock(index));
              else layer.ffn = readDenseFfn(file, format, layout);
            });
      });
}

} // namespace splash::model

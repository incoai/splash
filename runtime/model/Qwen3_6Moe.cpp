#include "Qwen3_6Moe.hpp"
#include "model/QwenTargetLoader.hpp"

namespace splash::model {

Qwen3_6MoeWeights loadTargetWeights(metal::MetalBackend &backend, Qwen3_6MoeLayout layout,
                                    const QwenTargetFiles &files) {
  return loadQwenTarget<Qwen3_6MoeWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &experts) {
        return readQwenTargetWeights<Qwen3_6MoeWeights>(
            layout, loader, format,
            [&](WeightFile &file, Qwen3_6MoeLayerWeights &layer, uint32_t index) {
              layer.ffn = readMoeBlock(file, layout, experts, index);
            });
      });
}

} // namespace splash::model

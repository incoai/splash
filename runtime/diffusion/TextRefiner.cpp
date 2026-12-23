#include "diffusion/TextRefiner.hpp"

#include "diffusion/Adapter.hpp"
#include "diffusion/BlockStack.hpp"

#include <cstring>
#include <vector>

namespace splash::diffusion {

void refineText(metal::MetalBackend &backend, model::SsdReaders &readers,
                const std::shared_ptr<const model::SafetensorsCheckpoint> &checkpoint,
                std::span<const BlockSource> blocks, std::span<const BlockAdapters> adapters, BlockShape shape,
                const metal::MetalBuffer &residual, const metal::MetalBuffer &angles) {
  if (!angles) shape.rotary = 0;
  shape.int8Attention = shape.bf16Attention = false;  // ops::DenseAttention, as these blocks run once
  const auto count = static_cast<uint32_t>(residual.sizeBytes() / (shape.hidden * sizeof(float)));
  const BlockRows rows{count, residual,
                       backend.allocateBuffer(count * sizeof(RowClass), metal::BufferStorage::Shared, "text classes"),
                       angles};
  std::memset(rows.classes.contents(), 0, rows.classes.sizeBytes());
  const Block block(backend, shape, count, adapterValues(adapters));
  const metal::MetalBuffer modulation = plainModulation(backend, shape.hidden);
  BlockStack(backend, readers, checkpoint, {blocks.begin(), blocks.end()})
      .run([&](metal::CommandGraph &graph, uint32_t index, const BlockWeights &weights) {
        block.add(graph, weights, modulation, rows, adaptersOf(adapters, index));
      });
}

} // namespace splash::diffusion

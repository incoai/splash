#pragma once

// What a model's weights take, sized from its files before it loads: what always loads, and each part that may stream.

#include "model/GgufImage.hpp"
#include "model/ModelDescriptor.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace splash::model {

struct SparseRowStoreOptions;

struct StreamableWeights final {
  // The images that load while every part below streams, and the draft's of them.
  uint64_t loadedBytes = 0;
  uint64_t draftBytes = 0;
  // A MoE target's routed experts and their slot table; zero for a dense FFN.
  uint64_t expertBytes = 0;
  uint64_t expertMinimumBytes = 0;
  uint64_t expertWholeStoreBytes = 0;
  // The table a target may stream: whole, its smallest row cache, the most an automatic one takes, and a row; or zero.
  uint64_t tableBytes = 0;
  uint64_t tableMinimumBytes = 0;
  uint64_t tableShareBytes = 0;
  uint64_t tableRowBytes = 0;
  std::string_view tableName = "table";
  // Whether an automatic table loads where memory holds it (engine::StreamedMemoryInputs::tableLoads).
  bool tableLoads = false;
  // Why the table cannot stream; it is then among loadedBytes.
  std::string tableRefusal;
  // It never loads whole (Hy4's Engram table).
  bool tableStreamsOnly = false;
};

// The row caches of a streamed table whose steps stage rows as `rows` says.
void sizeTableStores(StreamableWeights &weights, uint32_t rowBytes, const SparseRowStoreOptions &rows);

// Planned from the metadata alone; a part `streams` does not let stream is among the images that load.
[[nodiscard]] StreamableWeights streamableWeights(const std::filesystem::path &root,
                                                  const ModelDescriptor &descriptor, gguf::PlanOptions streams);

} // namespace splash::model

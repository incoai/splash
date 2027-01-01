#pragma once

// What a model's weights take, sized from its files before it loads: what always loads, and each part that may stream.

#include "model/GgufImage.hpp"
#include "model/ModelDescriptor.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace splash::model {

// The sizes a store's streamed GGUF layouts share where a size each does not
// fit (ExpertStoreOptions::slotSizes): two, which the store takes where its
// memory holds each its share, else one. On DeepSeek-V4.1-Flash-1214's IQ1_M
// GGUF, of seven layouts, two hold 11% more slots than one in the same bytes,
// and three 2% more than two.
inline constexpr uint32_t kExpertSharedSlotSizes = 2;

struct StreamableWeights final {
  // The images that load while every part below streams, and the draft's of them.
  uint64_t loadedBytes = 0;
  uint64_t draftBytes = 0;
  // A MoE target's routed experts and their slot table; zero for a dense FFN.
  uint64_t expertBytes = 0;
  uint64_t expertMinimumBytes = 0;
  uint64_t expertWholeStoreBytes = 0;
  // The smallest store of shared slot sizes (kExpertSharedSlotSizes), less than expertMinimumBytes where the streamed
  // experts have several layouts.
  uint64_t expertSharedMinimumBytes = 0;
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
  // Whether the table only streams (DeepSeek-V4.1's Engram tables, which its
  // target reads through their store alone): never loaded whole.
  bool tableStreamsOnly = false;
};

// Planned from the metadata alone; a part `streams` does not let stream is among the images that load.
[[nodiscard]] StreamableWeights streamableWeights(const std::filesystem::path &root,
                                                  const ModelDescriptor &descriptor, gguf::PlanOptions streams);

} // namespace splash::model

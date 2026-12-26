#pragma once

#include "ops/Weights.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {
class SafetensorsCheckpoint;
struct SourceTensor;
struct LoraPackingDevice;

// The resolver maps a PEFT-prefix-stripped model path to its logical slice in
// the physical projection. Columns are offsets in that projection's output.
struct DecoderLoraTarget final {
  uint32_t layer = 0, projection = 0, column = 0, rows = 0, inputs = 0;
};
using DecoderLoraResolver = std::function<std::optional<DecoderLoraTarget>(std::string_view)>;

// Nonzero only when a GDN output consumes value heads in tiled order.
struct DecoderLoraInputOrder final {
  uint32_t keyHeads = 0, valueHeads = 0, headDimension = 0;
};
using DecoderLoraOrder = std::function<DecoderLoraInputOrder(const DecoderLoraTarget &)>;

struct PreparedDecoderLoraModule final {
  uint32_t layer = 0, projection = 0;
  ops::ProjectionReplacement replacement;
};

// Build a view of one output range of a packed replacement, for consumers
// that execute separate projections (e.g. QSA query and key). Prepare once;
// weight and bias storage remains owned by the original Metal buffers.
[[nodiscard]] ops::ProjectionReplacement sliceDecoderLoraReplacement(const ops::ProjectionReplacement &source,
                                                                      uint32_t firstColumn, uint32_t columns);

class DecoderLoraModulesPlan final {
public:
  struct Entry final {
    std::string module;
    DecoderLoraTarget target;
    const SourceTensor *weight = nullptr, *bias = nullptr;
  };
  [[nodiscard]] const std::set<std::string, std::less<>> &claimedTensorNames() const noexcept { return names_; }
  [[nodiscard]] std::span<const Entry> entries() const noexcept { return entries_; }
  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] std::vector<PreparedDecoderLoraModule> prepare(const LoraPackingDevice &device,
                                                               const DecoderLoraOrder &order = {}) const;
private:
  friend DecoderLoraModulesPlan planDecoderLoraModules(const SafetensorsCheckpoint &,
                                                       std::span<const std::string>, const DecoderLoraResolver &);
  const SafetensorsCheckpoint *checkpoint_ = nullptr;
  std::vector<Entry> entries_;
  std::set<std::string, std::less<>> names_;
  uint64_t bytes_ = 0;
};

[[nodiscard]] DecoderLoraModulesPlan planDecoderLoraModules(const SafetensorsCheckpoint &checkpoint,
                                                             std::span<const std::string> modulesToSave,
                                                             const DecoderLoraResolver &resolver);
} // namespace splash::model

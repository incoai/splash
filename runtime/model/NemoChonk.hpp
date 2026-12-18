#pragma once

#include "metal/MetalBackend.hpp"
#include "ops/PagedKv.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace splash {
struct ModelRequest;
}

namespace splash::model {

class WeightMemory;

struct NemoDraftOptions final {
  uint32_t allowMask = 0;
  float invTemperature = 0.0f;
  uint64_t seed = 0;
};

// A single causal text sequence. The returned logits live until the next call.
class NemoChonk final {
public:
  static constexpr std::string_view family = "NemoChonk-Nano-95B-A7B";
  static constexpr uint32_t vocabulary = 262144;
  static constexpr uint32_t maximumContext = 1048576;
  static constexpr uint32_t predictionDepth = 3;
  static constexpr uint32_t imagePatchPixels = 14;
  static void inspect(const std::filesystem::path &directory, bool vision);
  NemoChonk(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context, uint32_t chunk, uint32_t imagePatches = 0);
  ~NemoChonk();
  WeightMemory &weightMemory() noexcept;
  uint64_t visionArenaBytes() const noexcept;
  void reset(bool predict = false);
  void prepareImages(const ModelRequest &request);
  void dropImages();
  using DraftOptions = NemoDraftOptions;
  [[nodiscard]] metal::CommandTicket submit(std::span<const uint32_t> tokens, bool last,
                                             std::span<const uint32_t> pages, metal::CommandCompletion completion,
                                             uint32_t proposals = 0, DraftOptions options = {});
  [[nodiscard]] uint32_t proposal(uint32_t index) const;
  [[nodiscard]] uint32_t verifiedArgmax(uint32_t index) const;
  [[nodiscard]] std::span<const float> verifiedLogits(uint32_t index) const;
  [[nodiscard]] std::span<const float> draftLogits(uint32_t index) const;
  void commit(uint32_t acceptedProposals);
  [[nodiscard]] std::span<const float> logits() const;
  static uint64_t pageBytes();
  static constexpr uint32_t pageCount(uint32_t context) {
    // The engine reserves a complete verify block at the last position,
    // even for a target that uses only its first row.
    return (context + SPLASH_SPECULATIVE_SCRATCH_TOKENS + kv::kPageTokens - 1) / kv::kPageTokens;
  }
  void copyPage(uint32_t from, uint32_t to);
  void clearPage(uint32_t page);
  [[nodiscard]] std::span<const float> append(std::span<const uint32_t> tokens);
  [[nodiscard]] uint32_t length() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model

#pragma once

// A llama.cpp-format LoRA adapter GGUF: per 2-D base tensor a low-rank BF16
// pair A [rank][inputs] and B [outputs][rank] scaled by alpha / rank.
// Non-2-D and bare tensors are recorded in skipped() for start-up reporting.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {

class LoraError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct LoraPair final {
  std::string tensor;
  float scale = 1.0F; // alpha / rank
  uint32_t rank = 0;
  uint32_t inputs = 0;
  uint32_t outputs = 0;
  std::vector<uint16_t> a; // BF16 [rank][inputs]
  std::vector<uint16_t> b; // BF16 [outputs][rank]
};

struct LoraSkipped final {
  std::string tensor;
  std::string reason;
};

class LoraAdapter final {
public:
  [[nodiscard]] static LoraAdapter load(const std::filesystem::path &path);
  LoraAdapter(LoraAdapter &&) noexcept = default;
  LoraAdapter &operator=(LoraAdapter &&) noexcept = default;
  LoraAdapter(const LoraAdapter &) = delete;
  LoraAdapter &operator=(const LoraAdapter &) = delete;

  [[nodiscard]] const std::filesystem::path &path() const noexcept { return path_; }
  [[nodiscard]] float alpha() const noexcept { return alpha_; }
  [[nodiscard]] std::span<const LoraPair> pairs() const noexcept { return pairs_; }
  [[nodiscard]] std::span<const LoraSkipped> skipped() const noexcept { return skipped_; }
  [[nodiscard]] const LoraPair *find(std::string_view tensor) const noexcept;
  [[nodiscard]] std::size_t size() const noexcept { return pairs_.size(); }
  [[nodiscard]] std::string fingerprint() const;

private:
  LoraAdapter() = default;
  std::vector<LoraPair> pairs_;
  std::vector<LoraSkipped> skipped_;
  std::map<std::string, std::size_t, std::less<>> index_;
  float alpha_ = 0.0F;
  std::filesystem::path path_;
};

} // namespace splash::model

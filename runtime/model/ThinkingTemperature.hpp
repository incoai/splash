#pragma once

#include "model/ModelDescriptor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace splash::model {

// Opt-in phase-aware sampling temperature schedule:
// - thinkingTemperature applies while inside a reasoning block (<think>...</think>).
// - outputTemperature applies outside reasoning blocks (final answer / tool calls).
// - When annealTokens > 0, temperature cosine-anneals from thinkingTemperature
//   (or the request's base temperature) toward outputTemperature (or the
//   request's base temperature) over the first annealTokens generated thinking tokens.
// - Never overrides greedy requests (requestTemperature <= 0.0F).
struct ThinkingTemperatureConfig final {
  std::optional<float> thinkingTemperature;
  std::optional<float> outputTemperature;
  uint32_t annealTokens = 0;
  std::vector<uint32_t> startTokens;
  std::optional<uint32_t> endToken;
  // Optional secondary token that also ends reasoning (e.g., Qwen's
  // <tool_call> = 248058 when a model emits a tool call without </think>).
  std::optional<uint32_t> alsoEndToken;

  [[nodiscard]] bool enabled() const noexcept {
    return thinkingTemperature.has_value() || outputTemperature.has_value();
  }

  bool operator==(const ThinkingTemperatureConfig &) const = default;
};

struct ThinkingDelimiters final {
  std::vector<uint32_t> startTokens;
  uint32_t endToken = 0;
  std::optional<uint32_t> alsoEndToken;
};

// Default reasoning delimiters for each supported target family when the
// launcher does not supply them explicitly via CLI flags.
[[nodiscard]] inline ThinkingDelimiters
defaultThinkingDelimiters(const TargetLayout &target) {
  return std::visit(
      [](const auto &layout) -> ThinkingDelimiters {
        using Layout = std::decay_t<decltype(layout)>;
        if constexpr (std::is_same_v<Layout, FlintLayout>) {
          return {{150006U}, 150007U, std::nullopt};
        } else if constexpr (std::is_same_v<Layout, Inkling2LoopLayout>) {
          return {{200001U, 200008U}, 200010U, std::nullopt};
        } else {
          // Qwen3.5 / Qwen3.8 / Qwen4 families (<think>=248068, </think>=248069, <tool_call>=248058).
          return {{248068U}, 248069U, 248058U};
        }
      },
      target);
}

struct ThinkingTemperatureState final {
  bool inThinking = false;
  uint32_t thinkingTokensGenerated = 0;
  uint32_t startMatchCount = 0;

  void reset() noexcept {
    inThinking = false;
    thinkingTokensGenerated = 0;
    startMatchCount = 0;
  }

  // Scans the prompt from the end to determine whether generation starts inside
  // an already-open reasoning block (e.g., Qwen's generation prompt ending with
  // `<think>`). Stops at the most recent start sequence or end token.
  void initializeFromPrompt(std::span<const uint32_t> prompt,
                            const ThinkingTemperatureConfig &config) noexcept {
    reset();
    if (!config.enabled() || !config.endToken || config.startTokens.empty())
      return;
    const uint32_t endId = *config.endToken;
    const size_t startLen = config.startTokens.size();
    for (size_t i = prompt.size(); i-- > 0;) {
      if (prompt[i] == endId || (config.alsoEndToken && prompt[i] == *config.alsoEndToken)) {
        inThinking = false;
        return;
      }
      if (i + 1 >= startLen && prompt[i] == config.startTokens[startLen - 1]) {
        bool matched = true;
        for (size_t j = 0; j + 1 < startLen; ++j) {
          if (prompt[i + 1 - startLen + j] != config.startTokens[j]) {
            matched = false;
            break;
          }
        }
        if (matched) {
          inThinking = true;
          return;
        }
      }
    }
  }

  // Updates phase state as target-selected tokens commit in order.
  // Supports single-token (Qwen, Flint) and multi-token (Inkling 2) openings,
  // as well as re-entering reasoning blocks.
  void observeCommitted(std::span<const uint32_t> tokens,
                        const ThinkingTemperatureConfig &config) noexcept {
    if (!config.enabled())
      return;
    const size_t startLen = config.startTokens.size();
    for (const uint32_t token : tokens) {
      if ((config.endToken && token == *config.endToken) ||
          (config.alsoEndToken && token == *config.alsoEndToken)) {
        inThinking = false;
        startMatchCount = 0;
        continue;
      }
      if (!inThinking && startLen > 0) {
        if (token == config.startTokens[startMatchCount]) {
          ++startMatchCount;
          if (startMatchCount == startLen) {
            inThinking = true;
            thinkingTokensGenerated = 0;
            startMatchCount = 0;
          }
        } else {
          startMatchCount = (token == config.startTokens[0]) ? 1U : 0U;
        }
        continue;
      }
      if (inThinking) {
        ++thinkingTokensGenerated;
      }
    }
  }

  // Returns the effective sampling temperature for the current phase.
  // Preserves greedy decoding (requestTemperature <= 0.0F) verbatim.
  [[nodiscard]] float
  effectiveTemperature(float requestTemperature,
                       const ThinkingTemperatureConfig &config) const noexcept {
    if (!config.enabled() || requestTemperature <= 0.0F)
      return requestTemperature;
    if (inThinking) {
      const float startTemp = config.thinkingTemperature.value_or(requestTemperature);
      if (config.annealTokens > 0U) {
        const float targetTemp = config.outputTemperature.value_or(requestTemperature);
        const float progress = std::min(
            1.0F, static_cast<float>(thinkingTokensGenerated) /
                      static_cast<float>(config.annealTokens));
        constexpr float kPi = 3.14159265358979323846F;
        const float cosine = 0.5F * (1.0F + std::cos(kPi * progress));
        return targetTemp + (startTemp - targetTemp) * cosine;
      }
      return startTemp;
    }
    return config.outputTemperature.value_or(requestTemperature);
  }
};

} // namespace splash::model

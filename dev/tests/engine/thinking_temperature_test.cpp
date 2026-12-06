// Unit tests for opt-in thinking/output phase temperature scheduling and cosine
// annealing (runtime/model/ThinkingTemperature.hpp).

#include "TestChecks.hpp"
#include "model/ThinkingTemperature.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

using namespace splash::model;
using splash::test::require;

bool approxEqual(float a, float b, float eps = 1e-5F) noexcept {
  return std::fabs(a - b) <= eps;
}

void testDisabledPassThrough() {
  const ThinkingTemperatureConfig cfg{};
  require(!cfg.enabled(), "default config must be disabled");
  ThinkingTemperatureState state;
  const std::vector<uint32_t> prompt{1, 2, 248068};
  state.initializeFromPrompt(prompt, cfg);
  require(!state.inThinking, "disabled config must not enter thinking");
  require(state.effectiveTemperature(0.7F, cfg) == 0.7F, "disabled must pass through temperature");
  require(state.effectiveTemperature(0.0F, cfg) == 0.0F, "disabled must pass through greedy");
  const std::vector<uint32_t> gen{248068, 10, 20, 248069};
  state.observeCommitted(gen, cfg);
  require(!state.inThinking && state.thinkingTokensGenerated == 0U,
          "disabled config must not mutate state");
}

void testGreedyNonInterference() {
  ThinkingTemperatureConfig cfg;
  cfg.thinkingTemperature = 0.85F;
  cfg.outputTemperature = 0.45F;
  cfg.annealTokens = 400U;
  cfg.startTokens = {248068U};
  cfg.endToken = 248069U;

  ThinkingTemperatureState state;
  const std::vector<uint32_t> prompt{10, 248068U};
  state.initializeFromPrompt(prompt, cfg);
  require(state.inThinking, "prompt ending with <think> starts in thinking");
  require(state.effectiveTemperature(0.0F, cfg) == 0.0F,
          "greedy temperature=0 must never be overridden in thinking");

  const std::vector<uint32_t> close{100U, 248069U};
  state.observeCommitted(close, cfg);
  require(!state.inThinking, "closing </think> exits thinking");
  require(state.effectiveTemperature(0.0F, cfg) == 0.0F,
          "greedy temperature=0 must never be overridden in output");
}

void testTwoPhaseQwenTransitions() {
  ThinkingTemperatureConfig cfg;
  cfg.thinkingTemperature = 0.75F;
  cfg.outputTemperature = 0.45F;
  cfg.startTokens = {248068U};
  cfg.endToken = 248069U;

  // Prompt already ends inside <think>
  ThinkingTemperatureState state;
  state.initializeFromPrompt(std::vector<uint32_t>{1, 2, 248068U, 198U}, cfg);
  require(state.inThinking, "prompt with unclosed <think> should start in thinking");
  require(approxEqual(state.effectiveTemperature(0.7F, cfg), 0.75F),
          "thinking phase should use thinkingTemperature");

  // Commit thinking tokens, then </think>, then output tokens
  state.observeCommitted(std::vector<uint32_t>{10U, 11U, 12U}, cfg);
  require(state.inThinking && state.thinkingTokensGenerated == 3U,
          "thinking tokens should increment counter");
  require(approxEqual(state.effectiveTemperature(0.7F, cfg), 0.75F),
          "2-phase mode keeps constant thinkingTemperature");

  state.observeCommitted(std::vector<uint32_t>{13U, 248069U, 14U}, cfg);
  require(!state.inThinking, "</think> should switch to output phase");
  require(approxEqual(state.effectiveTemperature(0.7F, cfg), 0.45F),
          "output phase should use outputTemperature");

  // Prompt with closed <think>...</think> starts in output phase
  state.initializeFromPrompt(std::vector<uint32_t>{1, 248068U, 5, 248069U, 9}, cfg);
  require(!state.inThinking, "prompt with closed </think> should start in output phase");
  require(approxEqual(state.effectiveTemperature(0.7F, cfg), 0.45F),
          "closed prompt uses outputTemperature");
}

void testCosineAnnealing() {
  ThinkingTemperatureConfig cfg;
  cfg.thinkingTemperature = 0.85F;
  cfg.outputTemperature = 0.45F;
  cfg.annealTokens = 400U;
  cfg.startTokens = {248068U};
  cfg.endToken = 248069U;

  ThinkingTemperatureState state;
  state.initializeFromPrompt(std::vector<uint32_t>{248068U}, cfg);
  require(approxEqual(state.effectiveTemperature(0.7F, cfg), 0.85F),
          "t=0 must equal thinkingTemperature");

  std::vector<uint32_t> chunk(200U, 42U);
  state.observeCommitted(chunk, cfg);
  require(state.thinkingTokensGenerated == 200U, "counter at midpoint");
  require(approxEqual(state.effectiveTemperature(0.7F, cfg), 0.65F),
          "t=N/2 cosine midpoint must equal average (0.65)");

  state.observeCommitted(chunk, cfg);
  require(state.thinkingTokensGenerated == 400U, "counter at end of anneal");
  require(approxEqual(state.effectiveTemperature(0.7F, cfg), 0.45F),
          "t=N must reach outputTemperature");

  state.observeCommitted(std::vector<uint32_t>{42U, 42U}, cfg);
  require(approxEqual(state.effectiveTemperature(0.7F, cfg), 0.45F),
          "t>N must clamp at outputTemperature");
}

void testMultiTokenInklingAndReentry() {
  ThinkingTemperatureConfig cfg;
  cfg.thinkingTemperature = 0.8F;
  cfg.outputTemperature = 0.4F;
  cfg.annealTokens = 10U;
  cfg.startTokens = {200001U, 200008U};
  cfg.endToken = 200010U;

  ThinkingTemperatureState state;
  state.initializeFromPrompt(std::vector<uint32_t>{10U, 200001U, 200009U}, cfg);
  require(!state.inThinking, "partial start sequence must not trigger thinking");

  // Overlapping prefix: 200001, 200001, 200008 should still match [200001, 200008]
  state.observeCommitted(std::vector<uint32_t>{200001U, 200001U, 200008U}, cfg);
  require(state.inThinking && state.thinkingTokensGenerated == 0U,
          "overlapping multi-token start must enter thinking at count 0");
  require(approxEqual(state.effectiveTemperature(0.7F, cfg), 0.8F),
          "start of Inkling thinking block uses thinkingTemperature");

  state.observeCommitted(std::vector<uint32_t>{1U, 2U, 3U, 4U, 5U}, cfg);
  require(approxEqual(state.effectiveTemperature(0.7F, cfg), 0.6F),
          "midpoint of Inkling annealing");

  state.observeCommitted(std::vector<uint32_t>{200010U, 99U}, cfg);
  require(!state.inThinking, "end_message exits thinking");
  require(approxEqual(state.effectiveTemperature(0.7F, cfg), 0.4F),
          "output phase after end_message");

  // Re-entry resets thinkingTokensGenerated
  state.observeCommitted(std::vector<uint32_t>{200001U, 200008U}, cfg);
  require(state.inThinking && state.thinkingTokensGenerated == 0U,
          "re-entering thinking resets annealing counter");
  require(approxEqual(state.effectiveTemperature(0.7F, cfg), 0.8F),
          "re-entry restarts at thinkingTemperature");

  // Prompt ending with multi-token start sequence
  state.initializeFromPrompt(std::vector<uint32_t>{1U, 200001U, 200008U, 55U}, cfg);
  require(state.inThinking, "prompt with open multi-token start enters thinking");
}

void testSingleSidedPassThrough() {
  ThinkingTemperatureConfig thinkOnly;
  thinkOnly.thinkingTemperature = 0.85F;
  thinkOnly.startTokens = {248068U};
  thinkOnly.endToken = 248069U;

  ThinkingTemperatureState state;
  state.initializeFromPrompt(std::vector<uint32_t>{248068U}, thinkOnly);
  require(approxEqual(state.effectiveTemperature(0.6F, thinkOnly), 0.85F),
          "think-only overrides thinking");
  state.observeCommitted(std::vector<uint32_t>{248069U}, thinkOnly);
  require(approxEqual(state.effectiveTemperature(0.6F, thinkOnly), 0.6F),
          "think-only passes through request temperature in output");

  ThinkingTemperatureConfig outputOnly;
  outputOnly.outputTemperature = 0.35F;
  outputOnly.startTokens = {248068U};
  outputOnly.endToken = 248069U;

  state.initializeFromPrompt(std::vector<uint32_t>{248068U}, outputOnly);
  require(approxEqual(state.effectiveTemperature(0.6F, outputOnly), 0.6F),
          "output-only passes through request temperature in thinking");
  state.observeCommitted(std::vector<uint32_t>{248069U}, outputOnly);
  require(approxEqual(state.effectiveTemperature(0.6F, outputOnly), 0.35F),
          "output-only overrides output");
}

void testDefaultDelimitersByFamily() {
  const auto qwen = defaultThinkingDelimiters(TargetLayout{Qwen3_8Layout{}});
  require(qwen.startTokens == std::vector<uint32_t>{248068U} && qwen.endToken == 248069U &&
              qwen.alsoEndToken == 248058U,
          "Qwen3.8 delimiters");
  const auto qwen4 = defaultThinkingDelimiters(TargetLayout{Qwen4ExpLayout{}});
  require(qwen4.startTokens == std::vector<uint32_t>{248068U} && qwen4.endToken == 248069U &&
              qwen4.alsoEndToken == 248058U,
          "Qwen4 delimiters");
  const auto flint = defaultThinkingDelimiters(TargetLayout{FlintLayout{}});
  require(flint.startTokens == std::vector<uint32_t>{150006U} && flint.endToken == 150007U &&
              !flint.alsoEndToken.has_value(),
          "Flint delimiters");
  const auto ink = defaultThinkingDelimiters(TargetLayout{Inkling2LoopLayout{}});
  require(ink.startTokens == (std::vector<uint32_t>{200001U, 200008U}) && ink.endToken == 200010U &&
              !ink.alsoEndToken.has_value(),
          "Inkling2 delimiters");
}

void testAlsoEndTokenToolCall() {
  ThinkingTemperatureConfig cfg;
  cfg.thinkingTemperature = 0.9F;
  cfg.outputTemperature = 0.6F;
  cfg.startTokens = {248068U};
  cfg.endToken = 248069U;
  cfg.alsoEndToken = 248058U;

  ThinkingTemperatureState state;
  state.initializeFromPrompt(std::vector<uint32_t>{1U, 248068U}, cfg);
  require(state.inThinking && approxEqual(state.effectiveTemperature(0.7F, cfg), 0.9F),
          "starts in thinking");
  // Model emits <tool_call> directly without closing </think>
  state.observeCommitted(std::vector<uint32_t>{10U, 248058U, 11U}, cfg);
  require(!state.inThinking && approxEqual(state.effectiveTemperature(0.7F, cfg), 0.6F),
          "<tool_call> must transition to outputTemperature");
}

} // namespace

int main() {
  testDisabledPassThrough();
  testGreedyNonInterference();
  testTwoPhaseQwenTransitions();
  testCosineAnnealing();
  testMultiTokenInklingAndReentry();
  testSingleSidedPassThrough();
  testDefaultDelimitersByFamily();
  testAlsoEndTokenToolCall();
  std::cout << "thinking_temperature_test: PASS\n";
  return 0;
}

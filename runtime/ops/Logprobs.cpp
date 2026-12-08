#include "ops/Logprobs.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace splash::ops {

Logprobs::Logprobs(metal::MetalBackend &backend)
    : gpuAvailable_(backend.hasFunction(kKernelName)) {}

void Logprobs::addRows(metal::CommandGraph &graph,
                       const metal::MetalBuffer &logits,
                       const metal::MetalBuffer &rowIndices,
                       const metal::MetalBuffer &selectedTokens,
                       const metal::MetalBuffer &outputs, uint32_t vocabulary,
                       uint32_t rowCount, uint32_t topK,
                       uint32_t rowStride) const {
  if (!gpuAvailable_)
    throw std::logic_error("GPU logprobs kernel is not available in loaded metallib");
  if (rowCount == 0 || vocabulary == 0)
    return;
  const uint32_t stride = rowStride ? rowStride : vocabulary;
  if (stride < vocabulary)
    throw std::invalid_argument("logprobs row stride is smaller than vocabulary");
  const uint32_t clampedTopK =
      std::min<uint32_t>(topK, SPLASH_LOGPROBS_MAX_TOP);
  const LogprobsRowParams params{vocabulary, rowCount, clampedTopK, stride};
  graph.add(kKernelName, {logits, rowIndices, selectedTokens, outputs}, params,
            {rowCount, 1, 1}, {kThreadsPerGroup, 1, 1});
}

std::string Logprobs::decodeOutput(const LogprobsRowOutput &raw, uint32_t topK,
                                   LogprobRowResult &out) {
  if (raw.invalid != 0 || !std::isfinite(raw.selected_logprob)) {
    return "logprobs GPU kernel produced a non-finite logit row";
  }
  const uint32_t count = std::min<uint32_t>(
      raw.top_count, std::min<uint32_t>(topK, SPLASH_LOGPROBS_MAX_TOP));
  out.logprob = raw.selected_logprob;
  out.topCount = count;
  for (uint32_t i = 0; i < count; ++i) {
    if (!std::isfinite(raw.top_logprobs[i]))
      return "logprobs GPU kernel produced a non-finite top logprob";
    out.topTokens[i] = raw.top_tokens[i];
    out.topLogprobs[i] = raw.top_logprobs[i];
  }
  return {};
}

std::string Logprobs::extractCpu(std::span<const float> logitsRow,
                                 uint32_t selectedToken, uint32_t topK,
                                 LogprobRowResult &out) {
  const uint32_t vocabulary = static_cast<uint32_t>(logitsRow.size());
  if (selectedToken >= vocabulary) {
    std::ostringstream message;
    message << "selected token " << selectedToken
            << " is outside vocabulary " << vocabulary;
    return message.str();
  }
  float maximum = -std::numeric_limits<float>::infinity();
  uint32_t validCount = 0;
  for (uint32_t token = 0; token < vocabulary; ++token) {
    const float value = logitsRow[token];
    if (value == -std::numeric_limits<float>::infinity())
      continue;
    if (!std::isfinite(value)) {
      std::ostringstream message;
      message << "non-finite logit at token " << token
              << " while extracting logprobs";
      return message.str();
    }
    if (value > maximum)
      maximum = value;
    ++validCount;
  }
  if (validCount == 0 || !std::isfinite(maximum))
    return "no finite logits while extracting logprobs";
  const float selectedLogit = logitsRow[selectedToken];
  if (!std::isfinite(selectedLogit)) {
    std::ostringstream message;
    message << "selected token " << selectedToken
            << " has a non-finite logit while extracting logprobs";
    return message.str();
  }
  double sumExp = 0.0;
  for (uint32_t token = 0; token < vocabulary; ++token) {
    const float value = logitsRow[token];
    if (value == -std::numeric_limits<float>::infinity())
      continue;
    sumExp += std::exp(static_cast<double>(value) - static_cast<double>(maximum));
  }
  if (!(sumExp > 0.0) || !std::isfinite(sumExp))
    return "non-finite softmax normalizer while extracting logprobs";
  const double lse = static_cast<double>(maximum) + std::log(sumExp);
  const float selectedLogprob =
      static_cast<float>(std::min(0.0, static_cast<double>(selectedLogit) - lse));
  if (!std::isfinite(selectedLogprob))
    return "non-finite selected logprob";
  out.logprob = selectedLogprob;
  out.topCount = 0;
  const uint32_t clampedTopK =
      std::min<uint32_t>(topK, std::min<uint32_t>(SPLASH_LOGPROBS_MAX_TOP, validCount));
  if (clampedTopK == 0)
    return {};
  struct Candidate {
    float logit;
    uint32_t token;
  };
  auto better = [](const Candidate &a, const Candidate &b) noexcept {
    return a.logit > b.logit || (a.logit == b.logit && a.token < b.token);
  };
  std::vector<Candidate> top;
  top.reserve(clampedTopK);
  for (uint32_t token = 0; token < vocabulary; ++token) {
    const float value = logitsRow[token];
    if (value == -std::numeric_limits<float>::infinity())
      continue;
    const Candidate candidate{value, token};
    if (top.size() < clampedTopK) {
      top.push_back(candidate);
      std::push_heap(top.begin(), top.end(), better);
    } else if (better(candidate, top.front())) {
      std::pop_heap(top.begin(), top.end(), better);
      top.back() = candidate;
      std::push_heap(top.begin(), top.end(), better);
    }
  }
  std::sort(top.begin(), top.end(), better);
  out.topCount = static_cast<uint32_t>(top.size());
  for (uint32_t i = 0; i < out.topCount; ++i) {
    const float lp =
        static_cast<float>(std::min(0.0, static_cast<double>(top[i].logit) - lse));
    out.topTokens[i] = top[i].token;
    out.topLogprobs[i] = lp;
  }
  return {};
}

} // namespace splash::ops

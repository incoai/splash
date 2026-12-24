#include "ops/Organ.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace splash::ops {

OrganSet::OrganSet(metal::MetalBackend &backend, std::vector<OrganTensors> organs, uint32_t width) : width_(width) {
  if (organs.empty() || organs.size() > kMaximumOrgans)
    throw std::invalid_argument("--organ takes 1 to " + std::to_string(kMaximumOrgans) + " organs");
  if (!width || width > SPLASH_ORGAN_MAXIMUM_WIDTH)
    throw std::invalid_argument("organs take a hidden width of at most " + std::to_string(SPLASH_ORGAN_MAXIMUM_WIDTH));
  std::vector<float> values;
  params_.width = width;
  params_.organs = static_cast<uint32_t>(organs.size());
  for (size_t at = 0; at < organs.size(); ++at) {
    OrganTensors &organ = organs[at];
    const uint64_t rank = organ.rank;
    const bool standardized = !organ.mu.empty() || !organ.sd.empty();
    if (!rank || rank > SPLASH_ORGAN_MAXIMUM_RANK || organ.a.size() != width * rank || organ.b.size() != rank ||
        organ.bOut.size() != rank * width ||
        (standardized && (organ.mu.size() != width || organ.sd.size() != width)) || organ.eVocab.size() % rank)
      throw std::invalid_argument("organ " + organ.path + ": A, b, B (and mu, sd, E_vocab) are not [" +
                                  std::to_string(width) + "][r], [r], [r][" + std::to_string(width) + "] (and [" +
                                  std::to_string(width) + "], [vocab][r]) of one rank r in 1.." +
                                  std::to_string(SPLASH_ORGAN_MAXIMUM_RANK));
    OrganLayout &layout = params_.organ[at];
    const auto append = [&](const std::vector<float> &tensor) {
      for (const float value : tensor)
        if (!std::isfinite(value)) throw std::invalid_argument("organ " + organ.path + " holds a value not finite");
      const auto offset = static_cast<uint32_t>(values.size());
      values.insert(values.end(), tensor.begin(), tensor.end());
      return offset;
    };
    layout.rank = organ.rank;
    layout.a = append(organ.a);
    layout.b = append(organ.b);
    layout.b_out = append(organ.bOut);
    layout.standardized = standardized;
    layout.observe = organ.observe;
    writes_ = writes_ || !organ.observe;
    if (standardized) {
      layout.mu = append(organ.mu);
      layout.sd = append(organ.sd);
    }
    const bool tokenGate = !organ.eVocab.empty();
    if (tokenGate) {
      layout.e = append(organ.eVocab);
      layout.e_rows = static_cast<uint32_t>(organ.eVocab.size() / rank);
    }
    tokenGated_ = tokenGated_ || tokenGate;
    info_.push_back({std::move(organ.path), std::move(organ.run), organ.rank,
                     organ.a.size() + organ.b.size() + organ.bOut.size() + organ.eVocab.size(), standardized,
                     organ.observe, tokenGate});
  }
  weights_ = backend.allocateBuffer(values.size() * sizeof(float), metal::BufferStorage::Shared, "organ weights");
  std::memcpy(weights_.contents(), values.data(), values.size() * sizeof(float));
  counters_ = backend.allocateBuffer(kCounters * 2 * sizeof(uint32_t), metal::BufferStorage::Shared, "organ counts");
  std::memset(counters_.contents(), 0, kCounters * 2 * sizeof(uint32_t));
}

void OrganSet::add(metal::CommandGraph &graph, metal::MetalBuffer hidden, uint32_t rows,
                   metal::MetalBuffer tokens) const {
  if (!rows) return;
  if (hidden.sizeBytes() < uint64_t{rows} * width_ * sizeof(uint16_t))
    throw std::logic_error("organ rows lie past their buffer");
  if (tokenGated_ && (!tokens || tokens.sizeBytes() < uint64_t{rows} * sizeof(uint32_t)))
    throw std::logic_error("a token-gated organ's rows have no input tokens");
  OrganParams params = params_;
  params.rows = rows;
  // Without a token gate the kernel reads no token: the counters stand in for them.
  graph.add("organ_apply_bf16", {std::move(hidden), weights_, counters_, tokenGated_ ? std::move(tokens) : counters_},
            params, {rows, 1, 1}, {SPLASH_ORGAN_THREADS, 1, 1});
}

std::vector<uint64_t> OrganSet::counts() const {
  const auto *words = static_cast<const volatile uint32_t *>(counters_.contents());
  std::vector<uint64_t> result(2 + info_.size());
  for (size_t at = 0; at < result.size(); ++at)
    result[at] = uint64_t{words[2 * at + 1]} << 32 | words[2 * at];
  return result;
}

} // namespace splash::ops

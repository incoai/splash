#pragma once

// CORTEX organs (--organ): small trained modules at the after-final-norm site of a target, each a file
// cortex-<run>/organ.safetensors of fp32 A [width][rank], b [rank], B [rank][width] and optional mu, sd [width].
// Threshold form: r = (h - mu) / sd, or h rsqrt(mean(h^2) + 1e-6) without mu; z = r A + b;
// h' = h + relu(z) B, h the final-normed hidden row before the head. Where every z <= 0 the row is not
// written (h' = h bit for bit). Several organs each read the same h; their writes add. An observing organ
// (--organs-observe) counts where it fires and writes nothing. A token gate (`E_vocab` [vocab][rank])
// adds E_vocab[t] to z, t the row's input token: the token fed in at its position. dev/tools/organ_train.py
// trains the files (docs/organs.md); kernels/shared/organ.metal computes them.

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Organ.h"

#include <cstdint>
#include <string>
#include <vector>

namespace splash::ops {

struct OrganTensors final {
  // Its file, and the training run it names (cortex-<run>).
  std::string path, run;
  uint32_t rank = 0;
  // Counts where it fires and never writes (--organs-observe).
  bool observe = false;
  // A [width][rank], b [rank], B [rank][width]; mu and sd [width] or empty; E_vocab [vocab][rank] or empty.
  std::vector<float> a, b, bOut, mu, sd, eVocab;
};

class OrganSet final {
public:
  static constexpr uint32_t kMaximumOrgans = SPLASH_ORGAN_MAXIMUM;
  static constexpr uint32_t kCounters = SPLASH_ORGAN_COUNTERS;

  // Throws std::invalid_argument for none, too many, a rank past SPLASH_ORGAN_MAXIMUM_RANK, a width past
  // SPLASH_ORGAN_MAXIMUM_WIDTH, or tensors of other shapes than `width` and their rank give.
  OrganSet(metal::MetalBackend &backend, std::vector<OrganTensors> organs, uint32_t width);

  // Rewrites `rows` bf16 rows of `hidden`, each of the set's width, in place; `tokens` holds each row's input token
  // (uint32), which a token gate reads: a set with one throws std::logic_error without them.
  void add(metal::CommandGraph &graph, metal::MetalBuffer hidden, uint32_t rows, metal::MetalBuffer tokens) const;

  [[nodiscard]] uint32_t size() const noexcept { return static_cast<uint32_t>(info_.size()); }
  struct Info final {
    std::string path, run;
    uint32_t rank = 0;
    uint64_t parameters = 0;
    bool standardized = false, observe = false, tokenGate = false;
  };
  [[nodiscard]] const std::vector<Info> &info() const noexcept { return info_; }
  // Whether some organ writes (one not observing alone).
  [[nodiscard]] bool writes() const noexcept { return writes_; }
  // Whether some organ has a token gate, which reads each row's input token.
  [[nodiscard]] bool tokenGated() const noexcept { return tokenGated_; }
  // The counts since the load, which every dispatch adds to on the GPU: [0] rows seen, [1] rows any organ fired
  // in, [2 + i] rows organ i fired in. Read while commands run, a count may lag theirs.
  [[nodiscard]] std::vector<uint64_t> counts() const;

private:
  std::vector<Info> info_;
  uint32_t width_ = 0;
  bool writes_ = false, tokenGated_ = false;
  metal::MetalBuffer weights_, counters_;
  OrganParams params_{};
};

} // namespace splash::ops

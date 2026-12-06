#pragma once

// The routed experts a load keeps of a MoE target (splash serve
// --expert-limit, --expert-importance): per layer, the first `limit` ids of
// the layer's saliency-ordered importance list, sorted by expert id and
// compacted into the indices 0 to limit - 1 the served model routes over -
// the same cut an expert slicing tool writes to a weights file, taken at load
// time instead, so a target whose files hold `fileExperts` experts of every
// layer serves as one holding `limit`. What the gather reads is the kept ids'
// contiguous runs of their tensors' rows, one expert a block.

#include <cstdint>
#include <filesystem>
#include <utility>
#include <vector>

namespace splash::model {

struct ExpertPrune final {
  // The experts every layer keeps, and the experts the target's files hold
  // (the importance lists' length, which the plan holds the GGUF's
  // expert_count to).
  uint32_t limit = 0, fileExperts = 0;
  // The importance manifest the kept ids were read from (withExpertLimit),
  // which a start names as it serves them.
  std::filesystem::path source;
  // Per layer, the kept experts' ids sorted; a layer without one keeps none.
  std::vector<std::vector<uint32_t>> keep;

  // The kept ids' contiguous runs, each its first expert id and its count:
  // what one expert tensor's rows are gathered from, run by run.
  [[nodiscard]] std::vector<std::pair<uint32_t, uint32_t>> runs(uint32_t layer) const {
    const std::vector<uint32_t> &ids = keep.at(layer);
    std::vector<std::pair<uint32_t, uint32_t>> result;
    for (size_t i = 0; i < ids.size();) {
      size_t end = i + 1;
      while (end < ids.size() && ids[end] == ids[end - 1] + 1) ++end;
      result.emplace_back(ids[i], uint32_t(end - i));
      i = end;
    }
    return result;
  }
};

} // namespace splash::model
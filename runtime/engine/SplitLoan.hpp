#pragma once

#include "engine/AneFfnStartup.hpp"
#include "model/ModelFactory.hpp"
#include "model/RuntimeArenas.hpp"
#include "ops/AneFfn.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

// Draft image memory lent to the split: image range and placement of split memory.
namespace splash::engine {

// First index of the shortest suffix at or after from that hold accepts; empty if none fits.
[[nodiscard]] inline std::optional<size_t> fewestLast(std::span<const uint64_t> sizes, size_t from,
                                                      const std::function<bool(std::span<const uint64_t>)> &hold) {
  for (size_t first = sizes.size(); first-- > from;)
    if (hold(sizes.subspan(first))) return first;
  return std::nullopt;
}

// Location of a memory piece: buffer index and byte offset.
struct LentPlace final {
  size_t buffer = 0;
  uint64_t offset = 0;
  bool operator==(const LentPlace &) const = default;
};
// Place each whole piece in order in the first buffer with room after earlier pieces. Return empty if any piece cannot
// fit. The split uses remaining bytes in each buffer.
[[nodiscard]] inline std::optional<std::vector<LentPlace>> placePieces(std::span<const uint64_t> sizes,
                                                                       std::span<const uint64_t> pieces) {
  std::vector<uint64_t> taken(sizes.size());
  std::vector<LentPlace> places;
  for (const uint64_t piece : pieces) {
    size_t at = 0;
    while (at < sizes.size() && piece > sizes[at] - taken[at]) ++at;
    if (at == sizes.size()) return std::nullopt;
    places.push_back({at, taken[at]});
    taken[at] += piece;
  }
  return places;
}

// Bytes remaining in each buffer after placing pieces at places.
[[nodiscard]] inline std::vector<uint64_t> leftPast(std::span<const uint64_t> sizes, std::span<const uint64_t> pieces,
                                                    std::span<const LentPlace> places) {
  std::vector<uint64_t> left(sizes.begin(), sizes.end());
  for (size_t piece = 0; piece < pieces.size(); ++piece) left[places[piece].buffer] -= pieces[piece];
  return left;
}

// Largest share up to most that lends accepts; smaller shares must also fit because calibration may choose any. Zero
// means no share fits.
[[nodiscard]] inline uint32_t mostLent(uint32_t most, const std::function<bool(uint32_t)> &lends) {
  while (most && !lends(most)) --most;
  return most;
}

struct SplitLoan final {
  // Inclusive range of draft weight images lent to the split.
  std::pair<size_t, size_t> images;
  // Bytes used by the split chunk arena in each lent image, at its start; empty when chunks use the usual arena.
  std::vector<metal::MetalBuffer> arena;
  // Bytes left in each image for split buffers.
  std::vector<metal::MetalBuffer> split;
};

// Split chunk arena pieces borrowed from draft memory for lanes; its arena takes no other pieces. Each carried tensor
// holds one row per lane.
[[nodiscard]] inline std::vector<uint64_t> splitArenaPieces(const model::LoadedModel &loaded,
                                                            const ops::ExecutionPlans &operators, kv::Format format,
                                                            uint32_t lanes) {
  // Prompt arena size does not depend on state format or sharded selection.
  const model::RuntimeGeometry geometry = model::RuntimeGeometry::from(
      loaded, format, ops::GdnStateFormat::Float32, model::StreamedParts::loaded(loaded), lanes);
  const model::RuntimeGeometry split = geometry.splitGeometry().value();
  // Bytes not held by idle tensors in the usual arena.
  if (split.sharesRows) return model::splitArenaPlan(geometry, split, operators).lentBytes();
  // Workspace pieces except the transient part, which uses the usual arena.
  std::vector<uint64_t> pieces = model::prefillArenaLayout(split, operators).pieces();
  pieces.erase(pieces.begin());
  return pieces;
}

// Shortest suffix of draft proposal images that holds the split chunk arena for lanes and split buffers for every
// share; empty if none fits.
[[nodiscard]] inline std::optional<SplitLoan>
splitLoan(metal::MetalBackend &backend, const model::LoadedModel &loaded, const ops::ExecutionPlans &operators,
          kv::Format format, uint32_t lanes, std::span<const ops::SwiGluProjections> layers,
          std::span<const ops::AneFfn::Shares> shares, ops::AneFfn::End end) {
  std::vector<uint64_t> sizes;
  for (const metal::MetalBuffer &image : loaded.images->buffers(0, loaded.lastProposalImage))
    sizes.push_back(image.sizeBytes());
  const std::vector<uint64_t> pieces = splitArenaPieces(loaded, operators, format, lanes);
  const auto first = fewestLast(sizes, loaded.firstProposalImage, [&](std::span<const uint64_t> last) {
    const auto places = placePieces(last, pieces);
    if (!places) return false;
    const std::vector<uint64_t> left = leftPast(last, pieces, *places);
    for (const ops::AneFfn::Shares &share : shares) {
      if (!ops::AneFfn::holds(left, layers, share, end)) return false;
      if (share.oneStep && share.twoSteps &&
          !ops::AneFfn::holds(left, layers, {share.oneStep, 0, share.cpu, share.gate, share.steps}, end))
        return false;
    }
    return true;
  });
  if (!first) return std::nullopt;
  SplitLoan loan{.images = {*first, loaded.lastProposalImage}, .arena = {}, .split = {}};
  const std::vector<metal::MetalBuffer> images = loaded.images->buffers(*first, loaded.lastProposalImage);
  const std::span<const uint64_t> last = std::span(sizes).subspan(*first);
  const std::vector<LentPlace> places = placePieces(last, pieces).value();
  for (size_t piece = 0; piece < pieces.size(); ++piece)
    loan.arena.push_back(backend.view(images[places[piece].buffer], places[piece].offset, pieces[piece]));
  const std::vector<uint64_t> left = leftPast(last, pieces, places);
  for (size_t image = 0; image < images.size(); ++image)
    if (left[image]) loan.split.push_back(backend.view(images[image], last[image] - left[image], left[image]));
  return loan;
}

} // namespace splash::engine

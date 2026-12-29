#pragma once

// How a size of an expert store lays its slots out in chunks: floor chunks it always keeps, then elastic ones it gives
// back from the last on.

#include "metal/abi/MoE.h"
#include "model/WeightLayout.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>

namespace splash::model {

// An elastic chunk's bytes, unless MOE_EXPERT_MAX_CHUNKS needs larger ones.
inline constexpr uint64_t kExpertElasticChunkBytes = 1ULL << 30;

// A slot's bytes of plane0, plane1 and meta of gate, up and down, each plane in a region of its own.
using ExpertSlotPlanes = std::array<std::array<uint64_t, 3>, 3>;

// Chunk 0 holds floorSlots slots, each later one chunkSlots, the last the rest; the first floorChunks are never given
// back, but the loan's, the last of them. Only the last chunk, or a floor before a loan, pads its regions.
struct ExpertChunkLayout final {
  uint32_t slots = 0;
  uint32_t floorSlots = 0;
  uint32_t chunkSlots = 0;
  uint32_t chunks = 0;
  uint32_t floorChunks = 1;
  uint32_t loanChunks = 0;
  uint32_t slotsWithoutLoan = 0;

  [[nodiscard]] uint32_t loanSlots() const noexcept { return first(floorChunks) - first(floorChunks - loanChunks); }
  [[nodiscard]] ExpertChunkLayout withLoanChunk() const noexcept {
    return {slots + chunkSlots, floorSlots, chunkSlots, chunks + 1, floorChunks + 1, loanChunks + 1,
            slotsWithoutLoan};
  }
  [[nodiscard]] ExpertChunkLayout withoutLoan() const noexcept {
    ExpertChunkLayout own = *this;
    if (!loanChunks) return own;
    own.floorChunks -= loanChunks;
    if (slotsWithoutLoan < slots)
      own.chunks = std::max(own.floorChunks, 1 + (slotsWithoutLoan - floorSlots) / chunkSlots);
    own.loanChunks = 0;
    return own;
  }
  [[nodiscard]] uint32_t first(uint32_t chunk) const noexcept {
    if (chunk == 0) return 0;
    return static_cast<uint32_t>(std::min<uint64_t>(slots, floorSlots + uint64_t{chunk - 1} * chunkSlots));
  }
  [[nodiscard]] uint32_t held(uint32_t chunk) const noexcept { return first(chunk + 1) - first(chunk); }
  [[nodiscard]] uint32_t chunkOf(uint32_t slot) const noexcept {
    return slot < floorSlots ? 0 : 1 + (slot - floorSlots) / chunkSlots;
  }
};

namespace detail {

// The fewest slots whose every plane fills whole regions, and their bytes.
struct ExpertSlotGroup final {
  uint64_t slots = 1;
  uint64_t bytes = 0;
};

[[nodiscard]] inline ExpertSlotGroup expertSlotGroup(const ExpertSlotPlanes &planes) noexcept {
  ExpertSlotGroup group;
  uint64_t slotBytes = 0;
  for (const std::array<uint64_t, 3> &projection : planes)
    for (const uint64_t plane : projection) {
      if (plane) group.slots = std::lcm(group.slots, kWeightFileAlignment / std::gcd(plane, kWeightFileAlignment));
      slotBytes += plane;
    }
  group.bytes = group.slots * slotBytes;
  return group;
}

[[nodiscard]] inline std::invalid_argument tooManyExpertChunks(uint32_t slots) {
  return std::invalid_argument("a size of " + std::to_string(slots) + " expert slots takes more than " +
                               std::to_string(MOE_EXPERT_MAX_CHUNKS) + " of the device's largest buffers");
}

} // namespace detail

// Lays out a streamed size in buffers of at most `largest` bytes; the floor is `floor` slots, at least `minimum`, and a
// loan's whole chunks, or every slot up to `most` if it holds them. Later chunks are of `smallest` slots or more, but
// the last may hold fewer. Throws for too many chunks.
[[nodiscard]] inline ExpertChunkLayout streamedExpertChunkLayout(const ExpertSlotPlanes &planes, uint32_t slots,
                                                                 uint32_t floor, uint32_t minimum,
                                                                 uint64_t largest, uint64_t elasticBytes,
                                                                 uint64_t loanSlots = 0,
                                                                 uint64_t most = UINT64_MAX, uint32_t smallest = 1) {
  if (!slots || minimum > slots) throw std::invalid_argument("invalid streamed expert size");
  const detail::ExpertSlotGroup group = detail::expertSlotGroup(planes);
  const auto alignUp = [&](uint64_t value) { return (value + group.slots - 1) / group.slots * group.slots; };
  const auto alignDown = [&](uint64_t value) { return value / group.slots * group.slots; };
  const uint64_t largestSlots = largest / group.bytes * group.slots;
  const uint64_t least = std::min<uint64_t>(std::max(alignUp(minimum), group.slots), slots);
  const uint64_t kept = std::min<uint64_t>(std::max(floor >= slots ? slots : alignDown(floor), least), slots);
  const uint64_t floorSlots = std::min(kept, largestSlots);
  if (!floorSlots) throw detail::tooManyExpertChunks(slots);
  const uint64_t above = slots - floorSlots,
                 loan = kept == floorSlots ? alignDown(std::min(loanSlots, most - floorSlots)) : 0;
  const uint64_t fewest = alignUp((above + MOE_EXPERT_MAX_CHUNKS - 2) / (MOE_EXPERT_MAX_CHUNKS - 1));
  const uint64_t leastChunk = std::min(alignUp(smallest), largestSlots);
  uint64_t chunkSlots =
      std::min(std::max({fewest, elasticBytes / group.bytes * group.slots, leastChunk}), largestSlots);
  if (chunkSlots < fewest) throw detail::tooManyExpertChunks(slots);
  // The loan's chunks divide the slots above the floor, which whole regions may cut by a 32nd. The store takes back one
  // chunk at a time, so twice as many must hold a sixteenth more of the loan.
  uint64_t loanChunks = 0;
  const uint64_t cut = above ? above : loan, fewestParts = (cut + chunkSlots - 1) / chunkSlots;
  double best = 0.0;
  for (uint64_t parts = fewestParts; loan && parts + 2 < MOE_EXPERT_MAX_CHUNKS && cut / parts >= leastChunk; ++parts) {
    const uint64_t chunk = alignDown(cut / parts);
    if (32 * parts * chunk < 31 * cut) continue;
    // Beside the floor's chunk and those that hold the slots above it, up to two more than `parts`.
    const uint64_t own = 1 + (above + chunk - 1) / chunk;
    // A loan up to the last slot takes the last chunk too, which may be smaller.
    const uint64_t odd = floorSlots + loan == most ? chunk - 1 : 0;
    const uint64_t fit = std::min((loan + odd) / chunk, MOE_EXPERT_MAX_CHUNKS - own);
    const double held = double(std::min(fit * chunk, loan)) / double(loan);
    const double worth = held - double(parts) / (16.0 * double(fewestParts));
    if (worth <= best) continue;
    best = worth;
    chunkSlots = chunk;
    loanChunks = fit;
  }
  const uint64_t all = std::min(slots + loanChunks * chunkSlots, most), rest = all - floorSlots;
  if (!rest) return {slots, slots, slots, 1, 1, 0, slots};
  const uint64_t elastic = rest < smallest ? leastChunk : std::min(chunkSlots, rest);
  return {static_cast<uint32_t>(all), static_cast<uint32_t>(floorSlots), static_cast<uint32_t>(elastic),
          static_cast<uint32_t>(1 + (rest + elastic - 1) / elastic),
          static_cast<uint32_t>(1 + (kept - floorSlots + elastic - 1) / elastic + loanChunks),
          static_cast<uint32_t>(loanChunks), slots};
}

// The one chunk of a size of one block, which keeps every expert; throws when they take more than `largest` bytes.
[[nodiscard]] inline ExpertChunkLayout wholeExpertChunkLayout(const ExpertSlotPlanes &planes, uint32_t slots,
                                                              uint64_t largest) {
  if (!slots) throw std::invalid_argument("invalid expert size");
  uint64_t bytes = 0;
  for (const std::array<uint64_t, 3> &projection : planes)
    for (const uint64_t plane : projection) bytes += alignWeightOffset(uint64_t{slots} * plane);
  if (bytes > largest)
    throw std::invalid_argument("a size of one block's " + std::to_string(slots) + " experts takes " +
                                std::to_string(bytes) + " bytes, more than the device's largest buffer");
  return {slots, slots, slots, 1, 1, 0, slots};
}

} // namespace splash::model

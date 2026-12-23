#include "diffusion/WindowedDecoder.hpp"

#include "ParallelFor.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "metal/CommandGraph.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;

// The latent frames of a segment and of a window, a window's tokens down and
// across, and by how much every other block shifts them.
constexpr uint32_t kSegment = kStrideLatents, kWindow = 16, kFrameShift = 2, kTokenShift = 8;
// The segments whose queries, keys and values are in memory: one, and those
// that its windows reach into.
constexpr uint32_t kSlots = 3;

// Places [first, end) of an axis.
struct Range final {
  uint32_t first, end;
};
// The windows of `size` places over `count`, the first `shift` places early.
std::vector<Range> windows(uint32_t count, uint32_t size, uint32_t shift) {
  std::vector<Range> result;
  for (uint32_t first = 0, end = size - shift; first < count; first = end, end += size)
    result.push_back({first, std::min(end, count)});
  return result;
}

// Where the rows of a segment lie: those of its frames, and then its globals.
// A frame's tokens go by bands of kTokenShift down, where the windows' edges
// fall, and in a band column by column, so that a window's rows in a band
// follow one another.
struct SegmentLayout final {
  uint32_t height, width;  // of the latent
  uint32_t globals;

  [[nodiscard]] uint32_t tokens() const noexcept { return kSegment * height * width; }
  [[nodiscard]] uint32_t rows() const noexcept { return tokens() + globals; }
  [[nodiscard]] uint32_t bandHeight(uint32_t band) const noexcept { return std::min(kTokenShift, height - band); }
  [[nodiscard]] uint32_t row(uint32_t frame, uint32_t y, uint32_t x) const noexcept {
    const uint32_t band = y / kTokenShift * kTokenShift;
    return (frame * height + band) * width + x * bandHeight(band) + y - band;
  }

  // What the rows of one of `segments` attend in a block that shifts the
  // windows, or in one that does not.
  [[nodiscard]] std::vector<AttendingRows> attending(uint32_t segment, uint32_t segments, bool shifted) const;
  // The positions of a segment's rows in their windows.
  [[nodiscard]] std::vector<Position> positions(bool shifted) const;
};

std::vector<AttendingRows> SegmentLayout::attending(uint32_t segment, uint32_t segments, bool shifted) const {
  const auto slot = [&](uint32_t of) { return of % kSlots * rows(); };
  // The globals come first: the many keys of their one tile then take the GPU
  // time beside the windows, and not after them.
  std::vector<AttendingRows> result{{{{tokens(), globals}}, {{slot(segment), rows()}}}};
  for (const Range times : windows(segments * kSegment, kSegment, shifted ? kFrameShift : 0)) {
    const uint32_t firstSegment = times.first / kSegment, lastSegment = (times.end - 1) / kSegment;
    if (segment < firstSegment || segment > lastSegment) continue;
    for (const Range down : windows(height, kWindow, shifted ? kTokenShift : 0))
      for (const Range across : windows(width, kWindow, shifted ? kTokenShift : 0)) {
        AttendingRows window;
        for (uint32_t time = times.first; time < times.end; ++time)
          for (uint32_t band = down.first; band < down.end; band += kTokenShift) {
            const RowRun run{row(time % kSegment, band, across.first), (across.end - across.first) * bandHeight(band)};
            window.keys.push_back({slot(time / kSegment) + run.row, run.rows});
            if (time / kSegment == segment) window.queries.push_back(run);
          }
        for (uint32_t of = firstSegment; of <= lastSegment; ++of)
          window.keys.push_back({slot(of) + tokens(), globals});
        result.push_back(std::move(window));
      }
  }
  return result;
}

std::vector<Position> SegmentLayout::positions(bool shifted) const {
  // A place's center in its window, whole even where the border cuts it.
  const auto center = [&](uint32_t i, uint32_t size, uint32_t shift) {
    return (2.0 * ((i + (shifted ? shift : 0)) % size) + 1.0) / size - 1.0;
  };
  std::vector<Position> result(rows());
  for (uint32_t frame = 0; frame < kSegment; ++frame)
    for (uint32_t y = 0; y < height; ++y)
      for (uint32_t x = 0; x < width; ++x)
        result[row(frame, y, x)] = {center(frame, kSegment, kFrameShift), center(y, kWindow, kTokenShift),
                                    center(x, kWindow, kTokenShift)};
  return result;
}

// Writes the frames of a patch, [color][patchFrames][kPatch][kPatch], from
// `first` on, to their place `to` in frames of three values a pixel.
void writePatch(const float *patch, uint32_t patchFrames, uint32_t first, float *to, uint64_t frameValues,
                uint64_t lineValues) {
  for (uint32_t frame = first; frame < patchFrames; ++frame, to += frameValues)
    for (uint32_t color = 0; color < 3; ++color)
      for (uint32_t line = 0; line < kPatch; ++line) {
        const float *from = patch + ((color * patchFrames + frame) * kPatch + line) * kPatch;
        float *values = to + line * lineValues + color;
        for (uint32_t i = 0; i < kPatch; ++i) values[3 * i] = from[i];
      }
}

} // namespace

WindowedDecoder::WindowedDecoder(metal::MetalBackend &backend, PixelTransformer transformer)
    : backend_(&backend), transformer_(std::move(transformer)) {
  if (transformer_.patchFrames() != kHeldFrames)
    throw std::runtime_error("the pixel decoder's patches hold " + std::to_string(transformer_.patchFrames()) +
                             " frames, not a video's");
}

void WindowedDecoder::decode(const LatentView &latent, const Progress &progress, const Take &take) {
  latent.require(kLatentChannels);
  BlockStack blocks = transformer_.blocks();
  blocks.readAhead();
  const SegmentLayout layout{latent.height, latent.width, transformer_.globals()};
  const uint32_t hidden = transformer_.shape().hidden, segments = (latent.frames + kSegment - 1) / kSegment;
  const uint64_t segmentBytes = uint64_t{layout.rows()} * hidden * sizeof(float);
  const MetalBuffer residual =
      backend_->allocateBuffer(segments * segmentBytes, metal::BufferStorage::Shared, "pixel rows");
  // The rows of each segment, for the blocks that do not shift the windows and for those that do.
  std::array<std::vector<BlockRows>, 2> rows;
  for (const bool shifted : {false, true}) {
    rows[shifted].assign(segments, transformer_.rowsAt(layout.positions(shifted)));
    for (uint32_t segment = 0; segment < segments; ++segment) {
      BlockRows &of = rows[shifted][segment];
      of.residual = backend_->view(residual, segment * segmentBytes, segmentBytes);
      of.plan = AttentionPlan(*backend_, layout.attending(segment, segments, shifted));
      of.slot = segment % kSlots;
    }
  }
  const auto rowsOf = [&](uint32_t segment) { return static_cast<float *>(rows[0][segment].residual.contents()); };

  // The model knows no segment of fewer frames, so the last one repeats the latent's last frame.
  parallelFor(segments, [&](size_t index, unsigned) {
    const auto segment = static_cast<uint32_t>(index);
    std::vector<float> places(uint64_t{layout.tokens()} * kLatentChannels);
    for (uint32_t frame = 0; frame < kSegment; ++frame)
      for (uint32_t y = 0; y < latent.height; ++y)
        for (uint32_t x = 0; x < latent.width; ++x)
          latent.read(segment * kSegment + frame, y, x, &places[uint64_t{layout.row(frame, y, x)} * kLatentChannels]);
    transformer_.embed(places, rowsOf(segment));
  });

  // A part of the progress is a segment through one block, or to its pixels:
  // all of them to pixels take about as long as a block or two.
  const uint32_t blockParts = blocks.blocks() * segments, parts = blockParts + segments;
  {
    // Its workspace goes before the pixels take memory.
    const Block block(*backend_, transformer_.shape(), layout.rows(), 0, std::min(segments, kSlots));
    blocks.run(
        [&](metal::CommandGraph &graph, uint32_t index, const BlockWeights &weights) {
          // A segment's update reads both its neighbours as they were before
          // theirs: the one after it has its heads by then, and the one before it
          // still has them.
          const std::vector<BlockRows> &all = rows[index % 2];
          const MetalBuffer &scales = transformer_.layerScales(index);
          for (uint32_t segment = 0; segment <= segments; ++segment) {
            if (segment < segments) block.addHeads(graph, weights, scales, all[segment]);
            if (segment) block.addUpdates(graph, weights, scales, all[segment - 1]);
          }
        },
        [&](uint32_t index, double) { progress(Stage::Decode, (index + 1) * segments, parts); });
  }

  const uint32_t bands = (latent.height + kTokenShift - 1) / kTokenShift;
  const uint64_t patchValues = uint64_t{3} * kHeldFrames * kPatch * kPatch,
                 lineValues = uint64_t{3} * latent.width * kPatch, frameValues = lineValues * latent.height * kPatch;
  std::vector<float> rgb(kStrideFrames * frameValues);
  for (uint32_t segment = 0; segment < segments; ++segment) {
    const uint32_t latentFrames = std::min(kSegment, latent.frames - segment * kSegment);
    parallelFor(uint64_t{latentFrames} * bands, [&](size_t index, unsigned) {
      const uint32_t frame = static_cast<uint32_t>(index) / bands, band = index % bands * kTokenShift,
                     down = layout.bandHeight(band), tokens = down * latent.width;
      std::vector<float> patches(tokens * patchValues);
      transformer_.finish(rowsOf(segment) + uint64_t{layout.row(frame, band, 0)} * hidden, tokens, patches.data());
      for (uint32_t token = 0; token < tokens; ++token)
        writePatch(&patches[token * patchValues], kHeldFrames, kHeldFrames - framesHeld(frame),
                   &rgb[videoFrames(frame) * frameValues +
                        (band + token % down) * kPatch * lineValues + token / down * kPatch * 3],
                   frameValues, lineValues);
    });
    for (uint32_t frame = 0; frame < frames(latentFrames); ++frame) take({&rgb[frame * frameValues], frameValues});
    progress(Stage::Decode, blockParts + segment + 1, parts);
  }
}

} // namespace splash::diffusion

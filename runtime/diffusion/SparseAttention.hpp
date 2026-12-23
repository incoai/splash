#pragma once

#include "diffusion/Attention.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"

#include <cstddef>
#include <cstdint>

namespace splash::diffusion {

// The rows of a video that end a sequence: line after line, frame after frame.
struct VideoRows final {
  uint32_t first = 0;
  uint32_t frames = 0, height = 0, width = 0;
  [[nodiscard]] uint32_t count() const noexcept { return frames * height * width; }
};

// The attention of a long video's rows over the keys that matter most to them
// (kernels/diffusion/sparse_attention.metal), in the arithmetic of the
// SelfAttention that it stands in for. A block of 64 queries attends row by row a
// share of the video's keys, the blocks of 32 whose summaries hold the most of its
// mean query's attention, and each other block by its summary, as Spark-Attn does
// (arXiv 2611.24256). What a block is made of decides how much of the attention a
// share holds: some heads look along the frames, others at the same place through
// time. So a block is a run of rows in one of two orders, the video's own and
// through time, whichever lets the head's blocks hold more. Spark-Attn's own order,
// of rows sorted by their keys on the CPU, holds less: at a fifth of the keys the
// output of 44 heads of seven blocks was off by 0.087 on the mean in it and is by
// 0.067 in these.
//
// The rest of the sequence, and the rows of the video before the first whole
// block and after the last, are attended by all rows, and attend all.
class SparseAttention final {
public:
  SparseAttention(metal::MetalBackend &backend, uint32_t heads, uint32_t rows, const VideoRows &video);
  // Of a sequence of `rows` rows whose last ones are the video's.
  [[nodiscard]] static uint64_t workspaceBytes(uint32_t heads, uint32_t rows, const VideoRows &video) noexcept;
  // Whether it takes such a sequence at `density`: a video of one block or more, and
  // of no more blocks of keys than it finds the greatest among (DIFFUSION_SPARSE_BLOCKS).
  [[nodiscard]] static bool takes(uint32_t rows, const VideoRows &video, float density) noexcept;
  // What a command says where it does not.
  static constexpr const char *kDense =
      "All steps attend densely: the video has too many rows to attend sparsely, or too few.";
  // The density of the steps that attend sparsely, and which of a video's do: all but
  // the first fifth, rounded up, which lay it out.
  static constexpr float kDensity = 0.2f;
  [[nodiscard]] static constexpr float densityAt(size_t step, size_t steps) noexcept {
    return step < (steps + 4) / 5 ? 1.0f : kDensity;
  }
  // The keys that a row attends one by one, or by a summary.
  [[nodiscard]] static uint32_t keys(uint32_t rows, const VideoRows &video, float density) noexcept;
  // The rows that a head's queries, keys and values hold, as the summaries
  // follow the sequence's.
  [[nodiscard]] static uint32_t headRows(uint32_t rows, const VideoRows &video) noexcept;

  // As addCodes() and addAttended() of `attention` for all rows, of headRows() rows
  // a head. `density`: the share of the video's keys that a row attends one by one.
  // In bf16 the heads' tensors come out as others, and so does `spare`, which is as
  // large as one of them.
  void add(metal::CommandGraph &graph, const SelfAttention &attention, const HeadTensors &heads,
           const metal::MetalBuffer &spare, const metal::MetalBuffer &output, float density) const;

private:
  metal::MetalBackend *backend_;
  uint32_t heads_, rows_, headRows_;
  VideoRows video_;
  metal::MetalBuffer order_, orders_, queries_, anchors_, masses_, shares_, routes_;
};

} // namespace splash::diffusion

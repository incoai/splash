#pragma once

#include "metal/MetalBackend.hpp"
#include "model/GgufImage.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightSource.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>

namespace splash::model {

// The Metal staging of one repack step; an image's writer holds two (pipelineChunks).
inline constexpr uint64_t kGgufRepackStagingBytes = 32 << 20;

// Stages chunk i into buffer i % 2 while the GPU command of chunk i - 1 runs, one command in flight at a time.
// A stage that throws leaves that command to its ticket's destruction, which waits for it.
template <class Stage, class Submit>
void pipelineChunks(size_t count, Stage &&stage, Submit &&submit) {
  std::optional<decltype(submit(size_t{0}, 0U))> pending;
  for (size_t chunk = 0; chunk < count; ++chunk) {
    const unsigned buffer = chunk % 2;
    stage(chunk, buffer);
    if (pending) static_cast<void>(pending->wait());
    pending.emplace(submit(chunk, buffer));
  }
  if (pending) static_cast<void>(pending->wait());
}

void writeGgufImage(metal::MetalBackend &backend, const metal::MetalBuffer &image, const gguf::Image &plan);

// Loads `plan` into `images` as component `prefix` + its name; `checkUnchanged` then finds its sources unwritten since.
[[nodiscard]] WeightFile loadImage(metal::MetalBackend &backend, WeightImages &images, std::string_view prefix,
                                   std::shared_ptr<const gguf::Image> plan, std::function<void()> checkUnchanged);
// The record loadImage gives `plan`, for an image whose rows stream instead.
[[nodiscard]] WeightFileRecord imageRecord(const WeightImages &images, std::string_view prefix,
                                           const gguf::Image &plan);

// Whether every 32 values of a BF16 or F16 tensor are exactly an MXFP8 block's with a finite kernel coefficient.
[[nodiscard]] bool exactlyMxfp8(const WeightSource &file, uint64_t offset, uint64_t values, uint32_t type);
[[nodiscard]] bool exactlyBfloat16(const WeightSource &file, uint64_t offset, uint64_t values);
// Whether a few blocks of each Q4_K tensor are uniform (quant_uniform_q4k). Loading checks them all, and throws
// MixedQ4K for a file that this then says no to.
[[nodiscard]] bool seemUniformQ4K(std::span<const gguf::Image> images);
class MixedQ4K final : public WeightStoreError {
public:
  using WeightStoreError::WeightStoreError;
};
// `options` with these readers; a start's sizing and its load must plan with the same ones.
[[nodiscard]] inline gguf::PlanOptions readingValues(gguf::PlanOptions options) {
  options.exactlyMxfp8 = exactlyMxfp8;
  options.exactlyBfloat16 = exactlyBfloat16;
  options.seemUniformQ4K = seemUniformQ4K;
  return options;
}

// Rows [first, first + count) of a repack, back to back into `to` as native rows, or as stored for a streamed table.
// Any thread may call it.
void readRepackRows(const gguf::Repack &repack, uint64_t first, uint64_t count, uint8_t *to,
                    SourceRead read = SourceRead::Plain);

// Whether reading any rows of a repack's source reads all of its codes (GPTQ, AWQ), so that whole sources read best.
[[nodiscard]] bool readsWholeSources(const gguf::Repack &repack);

// Where rows [first, first + count) lie in a file, for a repack kernel to read there; none when they are built,
// permuted, span two sources or start on an odd byte.
struct FileRows final {
  const WeightSource *file = nullptr;
  uint64_t offset = 0;
};
[[nodiscard]] std::optional<FileRows> storedRepackRows(const gguf::Repack &repack, uint64_t first, uint64_t count);

// Where a plane's row 0 is, from the file's start, and its bytes a row, 0 for a format without that plane.
struct PlaneRows final {
  const WeightSource *file = nullptr;
  uint64_t offset = 0;
  uint64_t rowBytes = 0;
  uint32_t windows = 1;
  uint32_t window = 0;
  [[nodiscard]] uint64_t rowStride() const noexcept { return rowBytes * windows; }
};
// The planes of a repack of one MLX affine tensor of bf16 scales and biases, or one mxfp4, mxfp8, or
// unit-tensor-scale nvfp4/nvfp464 tensor (including interleaved windows); else none.
[[nodiscard]] std::optional<std::array<PlaneRows, 3>> storedPlanes(const gguf::Repack &repack);

// Checks a streamed expert's stored MXFP8 exponents, which bypass the row reader, before the GPU uses them.
void validateStoredPlanes(const gguf::Repack &repack);

} // namespace splash::model

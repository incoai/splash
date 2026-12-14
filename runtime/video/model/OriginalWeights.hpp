#pragma once

// The recipe's steps on the original bf16 weights (pika-6 step 0; fasth3-8 steps 0 and 1 when its engine side is
// taken up). A DiT dit-<name>/ may have a sibling folder dit-<name>.original/ that holds:
//   recipe.json                 {"format": "h3-orig12-recipe-v1", "original_steps": [0, ...],
//                                "adapter_source": "<the vendor's LoRA file, F32>" (optional),
//                                "text_encoder": "<a folder of the model root, beside encoder/>" (optional)}
//   orig12-blockNN.safetensors  per block, the four linears of the int8 path (qkv [q | k | v], with a sparse VSA
//                                DiT [q | k | v | compression gate], each part head-major; out, fc1 [gate |
//                                value], fc2), unrotated and unquantized, in the lossless 12-bit form of
//                                video/model/Bf16Planes.hpp: tensors blocks.N.orig.<t>.{e, l, c, pi, pe}
// Without that folder nothing changes: no step runs on the original weights.
//
// Those weights are not resident: OriginalStream reads a block's planes into a ring of bf16 slots ahead of the GPU,
// decoding on the reader threads (Bf16Planes decode + patch), for the original steps' forwards only; the ring is
// freed after the last one. The int8 stream (WeightStream) keeps its own ring and sequence, which original forwards
// do not advance.
#include "model/SsdReaders.hpp"
#include "video/metal/Encoder.hpp"
#include "video/model/Bf16Planes.hpp"
#include "video/model/WeightFiles.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace splash::video::model {

struct OriginalRecipe {
  std::filesystem::path folder;           // dit-<name>.original/
  std::set<int32_t> originalSteps;        // steps on the original weights
  std::optional<std::filesystem::path> adapterSource;
  std::optional<std::string> textEncoder;  // a folder of the model root
};
// The recipe beside the DiT directory `ditDir`, or nothing when there is no dit-<name>.original/ folder. Throws for a
// folder whose recipe.json is unreadable or names no steps.
[[nodiscard]] std::optional<OriginalRecipe> originalRecipe(const std::filesystem::path &ditDir);

// One 12-bit tensor of a block: its planes on disk, its table and patches in memory.
struct PlanesTensor {
  const SourceTensor *l = nullptr, *c = nullptr;
  bf16planes::Table table{};
  std::vector<uint32_t> patchIndex;  // ascending, ending with the sentinel 0xFFFFFFFF (not counted in patches)
  std::vector<uint8_t> patchExponent;
  uint64_t weights = 0;
  size_t patches = 0;
};

class OriginalStream {
public:
  enum Tensor { Qkv = 0, Out, Fc1, Fc2, kTensors };

  struct Slot {
    metal::MetalBuffer tensor[kTensors];  // bf16, the 16-bit kernels' weights
    int64_t fill = -1;
    std::shared_ptr<splash::model::SsdReaders::Batch> read;
  };

  // Opens the folder's 50 block files and starts reading the first blocks of `forwards` forwards on the original
  // weights. qkvParts: 3, or 4 with the compression gate's rows (a sparse VSA DiT).
  OriginalStream(metal::MetalBackend &backend, const OriginalRecipe &recipe, int32_t forwards, int32_t qkvParts);
  ~OriginalStream();
  OriginalStream(const OriginalStream &) = delete;
  OriginalStream &operator=(const OriginalStream &) = delete;

  // As WeightStream's: the next block's slot, its read finished, handed back once its command completed.
  Slot &next();
  void waitRead(Slot &slot);
  void release(Slot &slot);
  [[nodiscard]] double waitMs() const { return waitMs_; }
  [[nodiscard]] double readGb() const { return readBytes_ / 1e9; }
  [[nodiscard]] size_t slotBytes() const;

private:
  struct Piece {
    const PlanesTensor *tensor;
    int slotTensor;
    uint64_t first, count;  // weights, first even
  };
  void fill(Slot &slot, int64_t n);

  SafetensorsCheckpoint checkpoint_;
  std::vector<PlanesTensor> tensors_;           // block * kTensors + tensor
  std::vector<std::vector<Piece>> pieces_;      // block -> pieces
  std::vector<Slot> slots_;
  splash::model::SsdReaders readers_;
  int64_t sequence_ = 0, end_ = 0;              // positions block + 50 forward; end_: 50 x forwards
  uint64_t readBytes_ = 0;
  double waitMs_ = 0;
};

} // namespace splash::video::model

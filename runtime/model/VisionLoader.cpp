#include "model/VisionLoader.hpp"
#include "metal/abi/Vision.h"
#include "model/GgufFile.hpp"
#include "model/InklingVision.hpp"
#include "model/MuseGlimmerVision.hpp"
#include "model/QwenVision.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightLayout.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <string_view>
#include <cerrno>
#include <functional>
#include <memory>
#include <optional>
#include <system_error>

namespace splash::model {
namespace {

using vision::Plan;

// The sections of a Qwen tower in file order.
Plan qwenPlan(const ops::VisionLayout &l) {
  Plan result{l.depth, l.patchSize, 0, {}};
  auto &sections = result.sections;
  const auto add = [&](std::string mlx, std::string gguf, uint32_t rows, uint32_t columns = 1,
                       uint32_t paddedRows = 0, uint32_t paddedColumns = 0) {
    sections.push_back({"vision_tower." + mlx, std::move(gguf), rows, columns, paddedRows ? paddedRows : rows,
                        paddedColumns ? paddedColumns : columns});
    sections.back().tensors = {sections.back().gguf};
  };
  const auto affine = [&](const std::string &mlx, const std::string &gguf, uint32_t rows, uint32_t columns,
                          uint32_t paddedRows = 0, uint32_t paddedColumns = 0) {
    add(mlx + ".weight", gguf + ".weight", rows, columns, paddedRows, paddedColumns);
    sections.back().projection = true;
    add(mlx + ".bias", gguf + ".bias", rows, 1, paddedRows);
  };
  const auto norm = [&](const std::string &mlx, const std::string &gguf) {
    add(mlx + ".weight", gguf + ".weight", l.hiddenSize);
    add(mlx + ".bias", gguf + ".bias", l.hiddenSize);
  };
  affine("patch_embed.proj", "v.patch_embd", l.hiddenSize, l.patchDimension);
  sections.front().patch = true;
  // One weight a temporal frame.
  sections.front().tensors.push_back("v.patch_embd.weight.1");
  add("pos_embed.weight", "v.position_embd.weight", l.positionGridSide * l.positionGridSide, l.hiddenSize);
  for (uint32_t i = 0; i < l.depth; ++i) {
    const auto mlx = "blocks." + std::to_string(i) + ".", gguf = "v.blk." + std::to_string(i) + ".";
    norm(mlx + "norm1", gguf + "ln1");
    affine(mlx + "attn.qkv", gguf + "attn_qkv", 3 * l.hiddenSize, l.hiddenSize);
    affine(mlx + "attn.proj", gguf + "attn_out", l.hiddenSize, l.hiddenSize);
    norm(mlx + "norm2", gguf + "ln2");
    affine(mlx + "mlp.linear_fc1", gguf + "ffn_up", l.intermediateSize, l.hiddenSize, l.paddedIntermediateSize);
    affine(mlx + "mlp.linear_fc2", gguf + "ffn_down", l.hiddenSize, l.intermediateSize, 0, l.paddedIntermediateSize);
  }
  norm("merger.norm", "v.post_ln");
  affine("merger.linear_fc1", "mm.0", l.mergedHiddenSize, l.mergedHiddenSize);
  affine("merger.linear_fc2", "mm.2", l.outputHiddenSize, l.mergedHiddenSize);
  vision::placeSections(result);
  return result;
}

// Binds the tower under the prefix that holds its patch embedding. MLX's Conv3d patch weight is in another order than
// the image's; the two other shapes are in it already.
void bindCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout, Plan &plan) {
  const uint64_t p = layout.patchSize;
  const std::string mlxPrefix = "vision_tower.";
  const auto holds = [&](std::string_view prefix) {
    return checkpoint.find(std::string(prefix) + "patch_embed.proj.weight") != nullptr;
  };
  // Without a match MLX's prefix, which the refusal then names.
  const auto found = std::ranges::find_if(vision::kCheckpointPrefixes, holds);
  const std::string prefix =
      found == std::ranges::end(vision::kCheckpointPrefixes) ? mlxPrefix : std::string(*found);
  vision::CheckpointTensors source(checkpoint);
  for (auto &s : plan.sections) {
    const std::string name = prefix + s.mlx.substr(mlxPrefix.size());
    if (s.patch) {
      const std::vector<uint64_t> mlxPatch{s.rows, 2, p, p, 3}, imagePatch{s.rows, 3, 2, p, p},
          flatPatch{s.rows, 3 * 2 * p * p};
      s.inputs.push_back(source.input(name, {mlxPatch, imagePatch, flatPatch}));
      // Only MLX's order needs reordering.
      s.patch = s.inputs.back().tensor.shape == mlxPatch;
    } else {
      s.inputs.push_back(source.input(name, {s.columns == 1 ? std::vector<uint64_t>{s.rows}
                                                            : std::vector<uint64_t>{s.rows, s.columns}}));
    }
  }
  vision::placeQuantizedMatrices(plan);
}

void requireMmprojMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  vision::requireClipMetadata(gguf, "clip.projector_type", "qwen3vl_merger", layout, SPLASH_VISION_NORM_EPSILON);
  if (gguf.metadata().unsignedValue("clip.use_gelu") != 1)
    throw WeightStoreError("vision metadata mismatch: clip.use_gelu");
  // A deepstack block feeds the language model through tensors this tower does not have.
  const auto deepstack = gguf.numericArray("clip.vision.is_deepstack_layers");
  if (!deepstack || deepstack->size() != layout.depth)
    throw WeightStoreError("vision metadata must list clip.vision.is_deepstack_layers per block");
  if (std::any_of(deepstack->begin(), deepstack->end(), [](double x) { return x != 0; }))
    throw WeightStoreError("vision deepstack layers are unsupported");
}

void bindMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMmprojMetadata(gguf, layout);
  vision::bindPlannedSections(gguf, {}, plan);
}

// How a tower's image is laid out, bound to either kind of source and read back.
struct TowerImage {
  Plan (*plan)(const ops::VisionLayout &);
  void (*bindCheckpoint)(const SafetensorsCheckpoint &, const ops::VisionLayout &, Plan &);
  void (*bindMmproj)(const GgufFile &, const ops::VisionLayout &, Plan &);
  ops::VisionWeights (*read)(WeightFile &, const ops::VisionLayout &, const Plan &);
};

const TowerImage &towerImage(const ops::VisionLayout &layout) {
  static constexpr TowerImage kQwen{qwenPlan, bindCheckpoint, bindMmproj, readQwenVision};
  static constexpr TowerImage kInkling{inklingVisionPlan, bindInklingCheckpoint, bindInklingMmproj, readInklingVision};
  static constexpr TowerImage kMuseGlimmer{museGlimmerVisionPlan, bindMuseGlimmerCheckpoint,
                                           bindMuseGlimmerMmproj, readMuseGlimmerVision};
  if (layout.tower == ops::VisionTower::MuseGlimmer) return kMuseGlimmer;
  return layout.tower == ops::VisionTower::Inkling ? kInkling : kQwen;
}

} // namespace

// Shared with the image's writer, which outlives the loader's call.
struct VisionLoader::Planned {
  ops::VisionLayout layout;
  std::unique_ptr<SafetensorsCheckpoint> checkpoint;
  std::unique_ptr<WeightSource> mmproj;
  Plan plan;
  void checkUnchanged() const {
    if (checkpoint) checkpoint->checkUnchanged();
    else mmproj->checkUnchanged();
  }
};

VisionLoader::VisionLoader(const std::filesystem::path &directory, VisionSource source,
                           const ops::VisionLayout &layout, SourceContents contents) {
  requireVisionLayout(layout);
  auto planned = std::make_shared<Planned>();
  planned->layout = layout;
  const TowerImage &tower = towerImage(layout);
  planned->plan = tower.plan(layout);
  if (source == VisionSource::Safetensors) {
    planned->checkpoint = std::make_unique<SafetensorsCheckpoint>(directory, contents);
    tower.bindCheckpoint(*planned->checkpoint, layout, planned->plan);
  } else if (source == VisionSource::Gguf) {
    planned->mmproj = std::make_unique<WeightSource>(directory / "mmproj.gguf");
    const GgufFile mmproj(std::array<WeightSource *, 1>{planned->mmproj.get()}, contents);
    tower.bindMmproj(mmproj, layout, planned->plan);
  } else {
    throw WeightStoreError("only MLX and GGUF vision sources are written into images");
  }
  planned_ = std::move(planned);
}

VisionLoader::~VisionLoader() = default;

const ops::VisionLayout &VisionLoader::layout() const noexcept { return planned_->layout; }

const vision::Plan &VisionLoader::imagePlan() const noexcept { return planned_->plan; }

ImagePlan VisionLoader::image() const {
  return {"vision/model.bin", std::string(kVisionMagic), planned_->layout.depth, 0, planned_->plan.bytes,
          [planned = planned_](std::span<uint8_t> bytes, const metal::MetalBuffer &) {
            vision::writeVision(bytes, planned->plan);
            planned->checkUnchanged();
          },
          0, std::make_shared<const std::vector<gguf::Fill>>(vision::parsedBytes(planned_->plan)),
          vision::imageFormats(planned_->plan)};
}

namespace {

// A Muse Glimmer stream uses two block-sized slots, alternating blocks so one is never written while in use.
class MuseGlimmerStream final : public ops::VisionStream {
public:
  MuseGlimmerStream(ops::VisionLayout layout, MuseGlimmerVisionParts parts, std::function<void()> checkUnchanged)
      : layout_(layout), parts_(std::make_shared<const MuseGlimmerVisionParts>(std::move(parts))),
        checkUnchanged_(std::move(checkUnchanged)) {}

  [[nodiscard]] uint64_t bytes() const noexcept override {
    return parts_->ends.bytes + kSlots * parts_->blocks.front().bytes;
  }

  [[nodiscard]] Opened open(metal::MetalBackend &backend) const override {
    // Runner-held handles keep slot buffers alive; do not rewrite a slot until its block is no longer held.
    struct Slots {
      std::array<metal::MetalBuffer, kSlots> buffers;
      std::array<std::optional<uint32_t>, kSlots> holds;
    };
    const auto slots = std::make_shared<Slots>();
    const metal::MetalBuffer ends =
        backend.allocateBuffer(parts_->ends.bytes, metal::BufferStorage::Shared, "vision tower ends");
    for (metal::MetalBuffer &slot : slots->buffers)
      slot = backend.allocateBuffer(parts_->blocks.front().bytes, metal::BufferStorage::Shared, "vision tower block");
    vision::writeVision(contentsOf(ends), parts_->ends);

    Opened opened;
    opened.slots = slots->buffers;
    opened.load = [slots, parts = parts_, checkUnchanged = checkUnchanged_](uint32_t block) {
      const uint32_t slot = block % kSlots;
      if (slots->holds[slot] == block) return;
      slots->holds[slot].reset();
      vision::writeVision(contentsOf(slots->buffers[slot]), parts->blocks.at(block));
      checkUnchanged();
      slots->holds[slot] = block;
    };
    opened.weights.layout = layout_;
    const auto file = [&](const metal::MetalBuffer &buffer, const vision::Plan &plan) {
      return WeightFile(backend, buffer, "vision/model.bin", kVisionMagic, layout_.depth, 0, plan.bytes, {});
    };
    WeightFile endsFile = file(ends, parts_->ends);
    readMuseGlimmerEnds(endsFile, layout_, parts_->ends, opened.weights);
    endsFile.finish();
    std::array<ops::VisionBlock, kSlots> views;
    for (uint32_t slot = 0; slot < kSlots; ++slot) {
      opened.load(slot);
      WeightFile block = file(slots->buffers[slot], parts_->blocks[slot]);
      views[slot] = readMuseGlimmerBlock(block, layout_, parts_->blocks[slot], slot);
      block.finish();
    }
    for (uint32_t index = 0; index < layout_.depth; ++index) opened.weights.blocks.push_back(views[index % kSlots]);
    return opened;
  }

private:
  ops::VisionLayout layout_;
  std::shared_ptr<const MuseGlimmerVisionParts> parts_;
  std::function<void()> checkUnchanged_;
};

} // namespace

std::shared_ptr<const ops::VisionStream> VisionLoader::stream() const {
  if (planned_->layout.tower != ops::VisionTower::MuseGlimmer || !planned_->mmproj ||
      planned_->layout.depth < ops::VisionStream::kSlots)
    return nullptr;
  std::optional<MuseGlimmerVisionParts> parts = splitMuseGlimmerVision(planned_->plan);
  if (!parts) return nullptr;
  // Keep the source open while any stream reads from it.
  return std::make_shared<const MuseGlimmerStream>(planned_->layout, std::move(*parts),
                                                   [planned = planned_] { planned->checkUnchanged(); });
}

void VisionLoader::check() const {
  const ImagePlan plan = image();
  const uint64_t bytes = plan.bytes;
  void *memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  if (memory == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "cannot map the vision image");
  const std::unique_ptr<void, std::function<void(void *)>> mapped(memory, [bytes](void *m) { munmap(m, bytes); });
  plan.write(std::span<uint8_t>(static_cast<uint8_t *>(memory), bytes), {});
}

VisionTowerWeights loadVisionTowerWeights(metal::MetalBackend &backend, WeightImages &images,
                                          const VisionLoader &source, bool deferred) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const ops::VisionLayout &layout = source.layout();
  VisionTowerWeights result;
  WeightFile file = images.load(source.image(), deferred);
  result.tensors = towerImage(layout).read(file, layout, source.imagePlan());
  result.files.push_back(file.finish());
  result.actualAllocatedBytes =
      images.deferredBytes() + metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

VisionTowerWeights streamVisionTowerWeights(std::shared_ptr<const ops::VisionStream> stream, const WeightImages &images,
                                            const VisionLoader &source) {
  const ImagePlan image = source.image();
  VisionTowerWeights result;
  result.tensors.layout = source.layout();
  result.tensors.stream = std::move(stream);
  result.files.push_back({image.component, image.magic, image.layer, image.type, image.bytes, images.contentIdentity(),
                          image.formats});
  return result;
}

// The writer relies on these relations: padding only adds rows or columns, and patch frames, patch padding and the
// projector's middle matrix are as in the tower's own layout.
void requireVisionLayout(const ops::VisionLayout &layout) {
  const ops::VisionLayout own = ops::visionLayout(layout.tower, layout.outputHiddenSize);
  const uint32_t frames = own.patchDimension / (ops::kImageChannels * own.patchSize * own.patchSize);
  if (!layout.depth || !layout.hiddenSize || !layout.patchDimension || !layout.intermediateSize ||
      !layout.paddedIntermediateSize || !layout.mergedHiddenSize || !layout.outputHiddenSize || !layout.heads ||
      !layout.headDimension || !layout.positionGridSide || !layout.patchSize || !layout.spatialMerge ||
      layout.heads * layout.headDimension != layout.hiddenSize ||
      layout.paddedIntermediateSize < layout.intermediateSize ||
      layout.mergedHiddenSize != layout.hiddenSize * layout.spatialMerge * layout.spatialMerge ||
      layout.patchDimension != ops::kImageChannels * frames * layout.patchSize * layout.patchSize ||
      layout.paddedPatchDimension < layout.patchDimension ||
      (own.paddedPatchDimension == own.patchDimension && layout.paddedPatchDimension != layout.patchDimension) ||
      (own.projectorHiddenSize != 0) != (layout.projectorHiddenSize != 0))
    throw WeightStoreError("vision layout is inconsistent");
}

} // namespace splash::model

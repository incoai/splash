#include "model/VisionLoader.hpp"
#include "metal/abi/Vision.h"
#include "model/Gemma4Vision.hpp"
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
#include <set>
#include <system_error>

namespace splash::model {
namespace {

using vision::Plan;
using vision::Section;

// The sections of a Qwen tower's layout, in file order, placed after the
// header block.
Plan qwenPlan(const ops::VisionLayout &l) {
  Plan result{l.depth, l.patchSize, 0, {}};
  auto &sections = result.sections;
  const auto add = [&](std::string mlx, std::string gguf, uint32_t rows, uint32_t columns = 1,
                       uint32_t paddedRows = 0, uint32_t paddedColumns = 0) {
    sections.push_back({"vision_tower." + mlx, std::move(gguf), rows, columns, paddedRows ? paddedRows : rows,
                        paddedColumns ? paddedColumns : columns});
  };
  const auto affine = [&](const std::string &mlx, const std::string &gguf, uint32_t rows, uint32_t columns,
                          uint32_t paddedRows = 0, uint32_t paddedColumns = 0) {
    add(mlx + ".weight", gguf + ".weight", rows, columns, paddedRows, paddedColumns);
    add(mlx + ".bias", gguf + ".bias", rows, 1, paddedRows);
  };
  const auto norm = [&](const std::string &mlx, const std::string &gguf) {
    add(mlx + ".weight", gguf + ".weight", l.hiddenSize);
    add(mlx + ".bias", gguf + ".bias", l.hiddenSize);
  };
  affine("patch_embed.proj", "v.patch_embd", l.hiddenSize, l.patchDimension);
  sections.front().patch = true;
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
  uint64_t at = kWeightFileAlignment;
  for (auto &s : sections) {
    s.offset = at;
    at = alignWeightOffset(at + uint64_t(s.storedRows) * s.storedColumns * kBFloat16Bytes);
  }
  result.bytes = at;
  return result;
}

// A source tensor of a dtype preparation reads.
vision::Input input(std::string name, SourceTensor tensor) {
  if (tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32")
    throw WeightStoreError("vision tensor " + name + " in " + tensor.file->path().string() + " is " + tensor.dtype +
                           "; preparation reads BF16, F16 or F32");
  return {std::move(name), std::move(tensor)};
}

// A safetensors checkpoint's unquantized tower, under the prefix whose patch
// embedding it holds (vision::kCheckpointPrefixes). The patch embedding's
// order its shape tells: MLX's Conv3d weight [output, frame, patch-row,
// patch-col, channel], which preparation reorders, or transformers' [output,
// channel, frame, patch-row, patch-col], in the image's order already, or
// that weight flattened to [output, channel * frame * patch-row * patch-col]
// (mlx-community's Qwen4-35B-A3B conversions, equal to the release's Conv3d
// weight flattened, read 12-03), both of which the writer copies as stored.
void bindCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout, Plan &plan) {
  const uint64_t p = layout.patchSize;
  const std::string mlxPrefix = "vision_tower.";
  const auto holds = [&](std::string_view prefix) {
    return checkpoint.find(std::string(prefix) + "patch_embed.proj.weight") != nullptr;
  };
  // Of none, MLX's, which a refusal then names.
  const auto found = std::ranges::find_if(vision::kCheckpointPrefixes, holds);
  const std::string prefix =
      found == std::ranges::end(vision::kCheckpointPrefixes) ? mlxPrefix : std::string(*found);
  for (auto &s : plan.sections) {
    const std::string name = prefix + s.mlx.substr(mlxPrefix.size());
    const SourceTensor &tensor = vision::checkpointTensor(checkpoint, name);
    const std::vector<uint64_t> mlxPatch{s.rows, 2, p, p, 3}, imagePatch{s.rows, 3, 2, p, p},
        flatPatch{s.rows, 3 * 2 * p * p};
    const bool matches = s.patch            ? tensor.shape == mlxPatch || tensor.shape == imagePatch ||
                                                  tensor.shape == flatPatch
                         : s.columns == 1 ? tensor.shape == std::vector<uint64_t>{s.rows}
                                          : tensor.shape == std::vector<uint64_t>{s.rows, s.columns};
    if (!matches) throw WeightStoreError("vision tensor shape mismatch: " + name);
    // A patch embedding in the image's order needs no reordering.
    if (s.patch && tensor.shape != mlxPatch) s.patch = false;
    s.inputs.push_back(input(name, tensor));
  }
}

// The metadata of a clip qwen3vl_merger mmproj of this layout, with no
// deepstack block.
void requireMmprojMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  vision::requireClipMetadata(gguf, "clip.projector_type", "qwen3vl_merger", layout, SPLASH_VISION_NORM_EPSILON);
  if (gguf.metadata().unsignedValue("clip.use_gelu") != 1)
    throw WeightStoreError("vision metadata mismatch: clip.use_gelu");
  // Each block must be declared: a deepstack block feeds the language model
  // through tensors this tower does not have.
  const auto deepstack = gguf.numericArray("clip.vision.is_deepstack_layers");
  if (!deepstack || deepstack->size() != layout.depth)
    throw WeightStoreError("vision metadata must list clip.vision.is_deepstack_layers per block");
  if (std::any_of(deepstack->begin(), deepstack->end(), [](double x) { return x != 0; }))
    throw WeightStoreError("vision deepstack layers are unsupported");
}

// GGUF: a qwen3vl_merger mmproj describing this tower, all of whose tensors
// preparation uses. The patch embedding is one [channel, patch-row,
// patch-col] weight per temporal frame (v.patch_embd.weight and .weight.1).
void bindMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMmprojMetadata(gguf, layout);
  const uint64_t p = layout.patchSize;
  std::set<std::string, std::less<>> used;
  for (auto &s : plan.sections) {
    for (uint32_t frame = 0; frame < (s.patch ? 2u : 1u); ++frame) {
      std::string name = s.gguf + (frame ? ".1" : "");
      const GgufTensor &t = gguf.require(name);
      const std::vector<uint64_t> shape = s.patch          ? std::vector<uint64_t>{p, p, 3, s.rows}
                                          : s.columns == 1 ? std::vector<uint64_t>{s.rows}
                                                           : std::vector<uint64_t>{s.columns, s.rows};
      if (t.dims != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
      const std::string dtype = ggmlTypeName(t.type);
      used.insert(name);
      s.inputs.push_back(input(std::move(name), {&gguf.source(), dtype, t.dims, t.offset, t.bytes}));
    }
  }
  std::string unused;
  for (const auto &t : gguf.tensors())
    if (!used.contains(t.name)) unused += (unused.empty() ? "" : ", ") + t.name;
  if (!unused.empty())
    throw WeightStoreError("mmproj tensors the vision tower does not use: " + unused + " (" +
                           gguf.source().path().string() + ")");
}

// A tower's image: its sections, a safetensors checkpoint's binding to them
// or a GGUF mmproj's (none of Gemma 4's, prepared from MLX alone), and its
// weights read back.
struct TowerImage {
  Plan (*plan)(const ops::VisionLayout &);
  void (*bindCheckpoint)(const SafetensorsCheckpoint &, const ops::VisionLayout &, Plan &);
  void (*bindMmproj)(const GgufFile &, const ops::VisionLayout &, Plan &);
  ops::VisionWeights (*read)(WeightFile &, const ops::VisionLayout &, const Plan &);
};

// The image of the layout's tower.
const TowerImage &towerImage(const ops::VisionLayout &layout) {
  static constexpr TowerImage kQwen{
      qwenPlan, bindCheckpoint, bindMmproj,
      [](WeightFile &file, const ops::VisionLayout &tower, const Plan &) { return readQwenVision(file, tower); }};
  static constexpr TowerImage kInkling{inklingVisionPlan, bindInklingCheckpoint, bindInklingMmproj, readInklingVision};
  static constexpr TowerImage kMuseGlimmer{museGlimmerVisionPlan, bindMuseGlimmerCheckpoint,
                                           bindMuseGlimmerMmproj, readMuseGlimmerVision};
  static constexpr TowerImage kGemma4{
      gemma4VisionPlan, bindGemma4Checkpoint, nullptr,
      [](WeightFile &file, const ops::VisionLayout &tower, const Plan &) { return readGemma4Vision(file, tower); }};
  if (layout.tower == ops::VisionTower::Gemma4) return kGemma4;
  if (layout.tower == ops::VisionTower::MuseGlimmer) return kMuseGlimmer;
  return layout.tower == ops::VisionTower::Inkling ? kInkling : kQwen;
}

} // namespace

// The source and the plan bound to it, which the image's writer shares.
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
  } else if (source == VisionSource::Gguf && tower.bindMmproj) {
    planned->mmproj = std::make_unique<WeightSource>(directory / "mmproj.gguf");
    const GgufFile mmproj(std::array<WeightSource *, 1>{planned->mmproj.get()}, contents);
    tower.bindMmproj(mmproj, layout, planned->plan);
  } else {
    throw WeightStoreError(!tower.bindMmproj ? "Gemma 4's vision tower is prepared only from an MLX checkpoint"
                                             : "only MLX and GGUF vision sources are written into images");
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
          0, {}, vision::imageFormats(planned_->plan)};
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
                                          const VisionLoader &source) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const ops::VisionLayout &layout = source.layout();
  VisionTowerWeights result;
  WeightFile file = images.load(source.image());
  result.tensors = towerImage(layout).read(file, layout, source.imagePlan());
  file.finish();
  result.files.push_back(file.record());
  result.actualAllocatedBytes =
      metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

// The writer relies on the patch embedding's width, RGB patches of as many
// frames as its tower's own layout's hold (two of a Qwen or Muse Glimmer
// tower, one of Inkling's or Gemma 4's), whose stored width adds zero columns
// only where its tower's own does, and on padding that only adds rows or
// columns; a projector of three matrices has a width between them where its
// tower's own has one (Muse Glimmer's), and none other has. Gemma 4's pooling
// averages its windows, so its projector reads the tower's width.
void requireVisionLayout(const ops::VisionLayout &layout) {
  const bool pooled = layout.tower == ops::VisionTower::Gemma4;
  const ops::VisionLayout own = ops::visionLayout(layout.tower, layout.outputHiddenSize);
  const uint32_t frames = own.patchDimension / (ops::kImageChannels * own.patchSize * own.patchSize);
  if (!layout.depth || !layout.hiddenSize || !layout.patchDimension || !layout.intermediateSize ||
      !layout.paddedIntermediateSize || !layout.mergedHiddenSize || !layout.outputHiddenSize || !layout.heads ||
      !layout.headDimension || !layout.positionGridSide || !layout.patchSize || !layout.spatialMerge ||
      layout.heads * layout.headDimension != layout.hiddenSize ||
      layout.paddedIntermediateSize < layout.intermediateSize ||
      layout.mergedHiddenSize != layout.hiddenSize * (pooled ? 1 : layout.spatialMerge * layout.spatialMerge) ||
      layout.patchDimension != ops::kImageChannels * frames * layout.patchSize * layout.patchSize ||
      layout.paddedPatchDimension < layout.patchDimension ||
      (own.paddedPatchDimension == own.patchDimension && layout.paddedPatchDimension != layout.patchDimension) ||
      (own.projectorHiddenSize != 0) != (layout.projectorHiddenSize != 0))
    throw WeightStoreError("vision layout is inconsistent");
}

} // namespace splash::model

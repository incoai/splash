#include "model/Qwen4Loop.hpp"

#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufPreparation.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <memory>
#include <set>
#include <string>
#include <utility>

namespace splash::model {
namespace {

std::vector<uint32_t> mixerLayers(const Qwen4ExpLayout &layout) {
  std::vector<uint32_t> layers;
  for (uint32_t layer = 0; layer < 64; ++layer)
    if (layout.loopMixerLayers >> layer & 1) layers.push_back(layer);
  return layers;
}

// Plans loop/adapter.bin: each tensor once, in the order readQwen4Loop reads them.
class Builder {
public:
  explicit Builder(const SafetensorsCheckpoint &checkpoint) : checkpoint_(checkpoint), image_("adapter.bin", 0, 0) {}

  // An RMSNorm's weights w, stored as the 1 + w the norm kernel multiplies by.
  void norm(const std::string &name, uint64_t streams, uint64_t hidden) {
    const SourceTensor &tensor = require(name, {streams, hidden});
    image_.copy(rows(name, tensor, 1), gguf::Conversion::CenteredNorm);
  }
  void gate(const std::string &name, uint64_t streams, uint64_t hidden) {
    const SourceTensor &tensor = require(name, {streams, hidden});
    image_.copy(rows(name, tensor, 1),
                tensor.dtype == "BF16" ? gguf::Conversion::WidenToFloat32 : gguf::Conversion::None);
  }
  // The release stores projections transposed, [inputs][outputs].
  void projection(const std::string &name, uint64_t outputs, uint64_t inputs) {
    const SourceTensor &tensor = require(name, {inputs, outputs});
    image_.descriptor(ggml::kF32, outputs, inputs, {}, {outputs * inputs * 4, 0, 0}, name);
    image_.copy(rows(name, tensor, inputs), gguf::Conversion::TransposeToFloat32);
  }

  // Throws on a tensor of the release it neither read nor finds in `unread`.
  [[nodiscard]] gguf::Image finish(const std::set<std::string> &unread) {
    for (const std::string &name : checkpoint_.names(""))
      if (!read_.contains(name) && !unread.contains(name))
        throw WeightStoreError("the loop adapter holds a tensor Splash does not run: " + name);
    return image_.finish();
  }

private:
  const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape) {
    const SourceTensor &tensor = checkpoint_.require(name);
    if (tensor.dtype != "F32" && tensor.dtype != "BF16")
      throw WeightStoreError("loop adapter tensor is not F32 or BF16: " + name);
    if (tensor.shape != shape) throw WeightStoreError("loop adapter tensor shape does not match: " + name);
    read_.insert(name);
    return tensor;
  }
  static gguf::TensorRows rows(const std::string &name, const SourceTensor &tensor, uint64_t count) {
    return {name, tensor.dtype == "BF16" ? ggml::kBF16 : ggml::kF32, tensor.offset, count, tensor.bytes / count, {},
            tensor.file};
  }

  const SafetensorsCheckpoint &checkpoint_;
  gguf::ImageBuilder image_;
  std::set<std::string> read_;
};

// The projections' rank: at most the target's mix rank, and whole groups of 8 for the float kernels.
uint32_t loopRank(const SafetensorsCheckpoint &checkpoint, const Qwen4ExpLayout &layout) {
  const SourceTensor &down = checkpoint.require("workspace_entry.entry_a_t");
  if (down.shape.size() != 2 || !down.shape[1] || down.shape[1] % 8 || down.shape[1] > layout.hyperRank)
    throw WeightStoreError("the loop adapter's rank is not a multiple of 8 up to the target's mix rank");
  return static_cast<uint32_t>(down.shape[1]);
}

gguf::Image planImage(const SafetensorsCheckpoint &checkpoint, const Qwen4ExpLayout &layout) {
  if (!layout.looped()) throw WeightStoreError("a loop adapter loads for a looped layout");
  const uint64_t streams = layout.hyperConnections, hidden = layout.hiddenSize, width = layout.streamWidth();
  const uint32_t rank = loopRank(checkpoint, layout);
  Builder b(checkpoint);
  b.norm("workspace_entry.norm_s.weight", streams, hidden);
  b.norm("workspace_entry.norm_a.weight", streams, hidden);
  b.projection("workspace_entry.entry_a_t", rank, 2 * width);
  b.projection("workspace_entry.entry_b_t", width, rank);
  for (const uint32_t layer : mixerLayers(layout)) {
    const std::string mixer = "mixer." + std::to_string(layer) + ".";
    b.norm(mixer + "norm.weight", streams, hidden);
    b.projection(mixer + "mix_a_t", rank, width);
    b.projection(mixer + "mix_b_t", width, rank);
  }
  // The gates come with tanh applied; the release ships the raw values of some beside them.
  std::set<std::string> raw;
  for (uint32_t pass = 1; pass < layout.loopPasses; ++pass) {
    const std::string prefix = "pass." + std::to_string(pass) + ".";
    b.gate(prefix + "workspace_entry.gs_tanh", streams, hidden);
    b.gate(prefix + "workspace_entry.gm_tanh", streams, hidden);
    raw.insert(prefix + "workspace_entry.gm");
    for (const uint32_t layer : mixerLayers(layout)) {
      const std::string mixer = prefix + "mixer." + std::to_string(layer) + ".";
      b.gate(mixer + "one_plus_dkappa_tanh", streams, hidden);
      b.gate(mixer + "gamma_tanh", streams, hidden);
      raw.insert(mixer + "one_plus_dkappa");
      raw.insert(mixer + "gamma");
    }
  }
  return b.finish(raw);
}

} // namespace

std::function<WeightFile()> planQwen4Loop(metal::MetalBackend &backend, WeightImages &images,
                                          const std::filesystem::path &directory, const Qwen4ExpLayout &layout) {
  const auto checkpoint = std::make_shared<const SafetensorsCheckpoint>(directory);
  const auto image = std::make_shared<const gguf::Image>(planImage(*checkpoint, layout));
  return [&backend, &images, checkpoint, image] {
    return loadImage(backend, images, "loop/", image, [checkpoint] { checkpoint->checkUnchanged(); });
  };
}

Qwen4LoopWeights readQwen4Loop(WeightFile &file, const Qwen4ExpLayout &layout) {
  const uint32_t width = layout.streamWidth();
  const uint64_t gateBytes = uint64_t{width} * sizeof(float);
  Qwen4LoopWeights loop;
  // The only epsilon their kernels compute (ops::HyperConnection).
  loop.exitNorm = readNorm(file, width, true, "loop-exit-norm", SPLASH_RMS_EPSILON);
  loop.anchorNorm = readNorm(file, width, true, "loop-anchor-norm", SPLASH_RMS_EPSILON);
  ops::QuantizedSegment down = readFloatSegment(file, "loop-entry-down");
  const uint32_t rank = down.outputSize;
  loop.entryDown = {rank, 2 * width, ops::BlockWeights{{std::move(down)}}};
  loop.entryUp = readFloatProjection(file, width, rank, "loop-entry-up");
  for (const uint32_t layer : mixerLayers(layout)) {
    Qwen4LoopMixer &mixer = loop.mixers.emplace_back();
    mixer.layer = layer;
    mixer.norm = readNorm(file, width, true, "loop-mixer-norm", SPLASH_RMS_EPSILON);
    mixer.down = readFloatProjection(file, rank, width, "loop-mixer-down");
    mixer.up = readFloatProjection(file, width, rank, "loop-mixer-up");
  }
  const auto gates = [&] {
    Qwen4LoopGates gates;
    gates.first = file.section(gateBytes, "loop-gate");
    gates.second = file.section(gateBytes, "loop-gate");
    return gates;
  };
  for (uint32_t pass = 1; pass < layout.loopPasses; ++pass) {
    Qwen4LoopPass &weights = loop.passes.emplace_back();
    weights.entry = gates();
    for (size_t mixer = 0; mixer < loop.mixers.size(); ++mixer) weights.mixers.push_back(gates());
  }
  return loop;
}

uint64_t qwen4LoopImageBytes(const std::filesystem::path &directory, const Qwen4ExpLayout &layout) {
  const SafetensorsCheckpoint checkpoint(directory);
  return planImage(checkpoint, layout).bytes;
}

} // namespace splash::model

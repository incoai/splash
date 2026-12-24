#pragma once

// Muse Glimmer's target (model/MuseGlimmer.hpp): the interface the runtime
// drives (model/QwenTarget.hpp) over the family's own layer loop. Its
// residual stream is fp32 (QwenTargetDimensions::residualElement). A step,
// a prompt chunk's rows or a decode step's alike, norms its rows before the
// first layer, its token rows and the image rows written over them, in
// place; each layer then attends through the shared attention
// (QwenTarget::addPrefillMixer, given no residual, so its output projection
// writes the attention's output as it is), adds the output's post norm to
// the stream with the FFN's norm in one dispatch
// (ops::Normalization::addRmsResidualRms), runs its dense SwiGLU and adds that
// output's post norm to the stream with the next layer's input norm, or a
// decode step's final norm (QwenTarget::addPrefillPostNormedFfn, split with
// the Neural Engine in a prefill the split takes, ops::AneFfn, whose join
// runs the post norm alone), each in place on the stream, which every layer
// keeps in buffers.hidden[0]. The layers the draft reads copy their output
// rows into the captured rows, rounded to bf16, and the shared head
// (QwenTarget::addHead) reads the final norm, whose logits take the family's
// softcap; their multiplier is in the final norm's weights.
// It keeps no step scratch of its own. A prompt chunk's last layer runs its
// output work on the rows the runtime reads alone, as the other families'
// does (QwenTarget::planOutputRows): the shared mixer writes those rows'
// attention output, and the post norm adds it to their rows of the stream,
// gathered into buffers.hidden[1] (QwenTarget::addReadResidual).

#include "model/MuseGlimmer.hpp"
#include "model/QwenTarget.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

class MuseGlimmerTarget final : public QwenTarget {
public:
  MuseGlimmerTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                    metal::MetalBackend &backend, const ops::ExecutionPlans &operators);

  // The Neural Engine's split of its FFNs, `aneFfn`, runs their post norms
  // after its joins (ops::AneFfn::End::PostNorm), which the shared layer loop
  // places (addPrefillLayers).
  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;
  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
                    metal::MetalBuffer tokens) const override;

private:
  // The shared prefill's layer loop runs the family's
  // (QwenTarget::addPrefillLayers).
  friend class QwenTarget;

  // A step's family state: the next layer's input norm, or a decode step's
  // final norm, where the layer before, or the command before, wrote it with
  // its FFN's post norm (QwenTarget::addPrefillPostNormedFfn).
  struct PrefillStep : QwenTarget::PrefillStep {
    std::optional<ops::PreparedInput> normalized{};
  };

  // A step's rows through the norm without weights its token rows pass,
  // in place: after the runtime gathered the tokens' rows and wrote the
  // images' rows over their placeholders, so each row passes it once, a text
  // row and an image row alike, as the model norms both. Its draft's rows of
  // its own tokens are gathered apart, as stored (addDraftEmbedding).
  void addPrefillBegin(PrefillStep &step) const;
  // Every layer attends, with its own KV layer.
  [[nodiscard]] bool attends(uint32_t) const { return true; }
  // A layer of the stream in buffers.hidden[0], in place.
  void addPrefillLayer(PrefillStep &step, uint32_t index) const;
  // No layer holds a MoE block; the draft reads its layers' output rows.
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t) const { return nullptr; }
  void addPrefillExperts(PrefillStep &step, uint32_t index) const;
  // A decode step's head reads every row's final norm.
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const;

  const MuseGlimmerWeights &weights_;
};

} // namespace splash::model

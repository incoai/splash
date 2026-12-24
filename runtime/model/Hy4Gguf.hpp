#pragma once

// Hy4-flash's GGUFs beside its target's plan (ggufTargetPlan, model/Hy4.hpp):
// its MTP block's and its DFly2 draft's images, how they load beside the
// target (loadHy4Drafts) and what they and its Engram tables take before it
// loads (addGgufParts).

#include "model/DFlashDraft.hpp"
#include "model/GgufImage.hpp"
#include "model/Hy4.hpp"

#include <filesystem>
#include <vector>

namespace splash::model {

class WeightImages;
struct StreamableWeights;

// The MTP block's images, from a Hy4-flash GGUF that holds the block: the
// block's (mtp.bin), then the target's head and embedding, which it reads
// when the target loads none.
[[nodiscard]] std::vector<gguf::Image> planHy4MtpImages(const GgufFile &file, const QwenTargetDimensions &geometry,
                                                        gguf::PlanOptions options = {});

// What a DFly2 draft's GGUF records of its drafter (dev/tools/hy4_dfly_gguf.py),
// checked against what this build serves: DFly2's defaults where a key is
// absent (Hy4DflyWeights).
struct Hy4DflyVariant final {
  uint32_t blockSlots = HY4_DFLY_BLOCK, fusionSlots = 1;
  bool sampleFromAnchor = false;
  uint32_t correctionRank = 0;
  bool confidenceWithCorrection = false;
};
[[nodiscard]] Hy4DflyVariant hy4DflyVariant(const GgufFile &file);

// The images of a DFly2 draft's GGUF (architecture hy4-dfly,
// dev/tools/hy4_dfly_gguf.py): each of its five layers', then its head's
// (MTP fusion, hidden or logit correction, final norm), then its confidence
// head's in the embedding's place. It borrows the target's token embedding
// and vocabulary head.
[[nodiscard]] std::vector<gguf::Image> planHy4DflyImages(const GgufFile &file, const QwenTargetDimensions &geometry,
                                                         gguf::PlanOptions options = {});

// The drafts of the model in `root` into `target`: its MTP block, from its
// GGUF or the one in mtp/ (Hy4MtpSource), where it loads beside routed
// experts that do not stream, and its DFly2 draft, where it has one.
void loadHy4Drafts(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &root,
                   const Hy4Layout &layout, bool expertsStream, gguf::Float16Weights weights, Hy4Weights &target);

// The draft's weights in the target's (loadHy4Drafts): the MTP block's and
// DFly2's memory and files. Without either the model decodes without a
// draft, and `layout` becomes none.
[[nodiscard]] DFlashDraftWeights takeHy4Drafts(Hy4Weights &target, DFlashDraftLayout &layout);

// What the parts beside the target's images take (streamableWeights): its
// Engram tables, which only stream, through a row cache, or, where `streams`
// leaves them to load, load whole, with the hash's buffers; the MTP block,
// among the routed experts where they stream; and the DFly2 draft.
void addGgufParts(StreamableWeights &weights, const std::filesystem::path &root, const GgufFile &target,
                  const Hy4Layout &layout, gguf::PlanOptions streams);

} // namespace splash::model

#pragma once

// A GLP control vector (the GLP spec,
// https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md): per-layer
// directions applied as a projection,
//
//   h <- h - sum_j alpha_{L,j} (h . d_{L,j}) d_{L,j}
//
// where d_{L,j} is a unit-norm direction of the layer's orthonormal basis and
// alpha_{L,j} = alpha_default * dir_scales[j] * layer_scales[L]. The file is a
// GGUF v3 container whose `glp.*` metadata says which operation the data is
// for; the operation travels with the data because an additive consumer loading
// a projective direction applies cleanly and is silently wrong.
//
// This build implements glp.mode=project at spec_version 1, 2 and 3:
//   - 1 and 2: hook_point residual_stream_post_layer, rank 1 or rank k (rank k
//     and the alpha-scaling keys need 2), direction.N at layer N;
//   - 3: hook_point hc_fold_pre_engram (the hyper-connection fold consuming
//     layer N's FFN write, with the companion attention output writer), also
//     with rank k and scales.
// Everything else is refused with a named error rather than approximated. A
// file with no glp.* metadata is a legacy llama.cpp additive control vector,
// which this build has no path for, so it is refused too.
//
// Directions are verified on load, never renormalized: a direction that is
// not unit norm, or a rank-k basis that is not orthonormal, is refused. When
// the file carries glp.content_sha256, it is verified over the exact direction
// tensor bytes in canonical layer,direction order.
//
// A project file is never merged with another control vector: two projections
// do not compose into a projection along the sum of their directions, so a
// caller names one file.

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace splash::model {

// A GLP file this build cannot apply, with the rule it broke.
class GlpError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// Where the projection is applied (GLP.md, "Recognised values").
enum class GlpHookPoint : uint8_t {
  // The accumulated residual after the layer's writes are folded in.
  ResidualStreamPostLayer,
  // The hyper-connection fold consuming layer N's FFN write, after the fold
  // and before Engram/memory injection; paired with the attention output
  // writer armed with the same directions and alpha.
  HcFoldPreEngram,
};

// The GLP contract this build implements, as the file states it.
struct GlpVector final {
  // The effective alpha_default: glp.alpha_default, or the caller's override.
  // Never folded into the directions: projection is quadratic in the
  // direction's norm, so a strength baked into the data would not mean what a
  // caller expects. The per-direction and per-layer scales still multiply it.
  float alpha = 1.0F;
  // The direction width and layer count the file was checked against: the
  // model's hidden size for hc_fold_pre_engram, and its residual-stream width
  // for residual_stream_post_layer (hidden, or streams x hidden on a
  // hyper-connected target).
  uint32_t hidden = 0;
  uint32_t layers = 0;
  // The file's spec_version (1, 2 or 3) and apply site.
  uint32_t specVersion = 0;
  GlpHookPoint hookPoint = GlpHookPoint::ResidualStreamPostLayer;
  // Directions per layer, k. 1 for a rank-1 file.
  uint32_t rank = 1;
  // Whether the file declares its basis orthonormal (required for rank > 1).
  bool orthonormal = false;
  // directions[layer] holds the layer's k unit-norm directions flattened,
  // [k][hidden], empty for a layer the file does not steer. direction.N is
  // direction 0 of layer N; direction.N.j is direction j >= 1. For
  // hc_fold_pre_engram, direction.N applies at the fold consuming layer N's
  // FFN write, the final fold included.
  std::vector<std::vector<float>> directions;
  // Per-direction alpha multiplier, k values, default 1.0.
  std::vector<float> dirScales;
  // Per-layer alpha multiplier, layers values, default 1.0.
  std::vector<float> layerScales;
  // Provenance, informational: glp.base_model, glp.base_revision and
  // glp.content_sha256 (verified when present), empty when omitted.
  std::string baseModel;
  std::string baseRevision;
  std::string contentSha256;

  // Reads `path` and validates it against the model's `hidden`, `layers` and
  // residual `streamWidth` (the loaded target's; zero means hidden), with
  // `alpha` replacing glp.alpha_default (never the per-direction or per-layer
  // scales) when given. A residual_stream_post_layer file's directions are
  // streamWidth values; an hc_fold_pre_engram file's are hidden values.
  // Throws GlpError for a file this build cannot apply, naming the rule and
  // the value that broke it.
  [[nodiscard]] static GlpVector load(const std::filesystem::path &path, uint32_t hidden, uint32_t layers,
                                      std::optional<float> alpha = std::nullopt, uint32_t streamWidth = 0);

  // The layers the file steers, ascending.
  [[nodiscard]] std::vector<uint32_t> steeredLayers() const;
  // The same vector applied at layers first..last only (--steer-layers),
  // the file still read and checked whole: its other layers' directions are
  // left out. Throws GlpError for a range past the model or one the file
  // steers no layer of.
  [[nodiscard]] GlpVector withLayers(uint32_t first, uint32_t last) const;
  // A digest of what the start applies: every steered layer's directions,
  // scales and alpha, which a request's cache keys carry.
  [[nodiscard]] uint64_t identity() const;
  // alpha_{layer,index} = alpha * dir_scales[index] * layer_scales[layer].
  // Throws std::out_of_range for a layer or index the vector does not hold.
  [[nodiscard]] float alphaFor(uint32_t layer, uint32_t index) const;
  // Layer `layer`'s direction `index` (`hidden` values: the site's direction
  // width), empty when the layer is not steered or the index is past `rank`.
  [[nodiscard]] std::span<const float> direction(uint32_t layer, uint32_t index) const;
};

} // namespace splash::model

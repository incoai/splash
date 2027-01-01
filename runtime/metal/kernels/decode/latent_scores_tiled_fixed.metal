#include "metal/abi/LatentScoresTiled.h"
#include "metal/kernels/common/fixed_shapes.h"

// latent_attention_step_scores for one row of DeepSeek-V4.1 with its shapes in its
// code: the text of
// kernels/shared/latent_scores_tiled.metal, whose first loads wait for no
// parameters. Buffer 7 holds the record of the rest (common/fixed_shapes.h):
// the scale, the ring's slots, the keys' place in an extent, and the zero.
inline LatentScoresTiledParams scores_tiled_fixed(device const uint4 *words, uint simdgroup) {
  const uint4 w = fixed_record(words, simdgroup).low;
  return {{1, LATENT_SCORES_TILED_HEADS, LATENT_SCORES_TILED_KEYS, as_type<float>(w.x), 0, w.y, {0, w.z}}, w.w};
}
#define SCORES_TILED_PARAMS device const uint4 *words [[buffer(7)]]
#define SCORES_TILED_START const LatentScoresTiledParams p = scores_tiled_fixed(words, sg);
#include "metal/kernels/shared/latent_scores_tiled.metal"

using LatentScoresTiledFixedKernel = void(device const bfloat *, device const bfloat *, device const SplashKvPage *,
                                          device const uint *, device const uint *, device float *,
                                          device const bfloat *, device const uint4 *, uint3, uint, uint);
template [[host_name("latent_attention_step_scores_fixed")]] kernel LatentScoresTiledFixedKernel
    latent_scores_tiled<1, 2, 4, 32>;

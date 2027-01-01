#include "metal/abi/LatentStepValues.h"
#include "metal/kernels/common/fixed_shapes.h"

// latent_attention_step_values, for one row of DeepSeek-V4.1 with its shapes in its
// code: the text of
// kernels/shared/latent_attention_step_values.metal, whose first loads wait for no
// parameters. Buffer 10 holds the record of latent_attention_step_scores_fixed. The
// zero comes from memory, and with it what the text computes from the splits;
// that the turn is the inverse one stays unknown to the compiler too.
inline LatentStepParams step_fixed(device const uint4 *words, uint simdgroup) {
  const uint4 w = fixed_record(words, simdgroup).low;
  return {1, 64, LATENT_STEP_KEYS, LATENT_STEP_SPLITS + w.w, w.y, 32, 1 + w.w, {0, w.z}};
}
#define STEP_PARAMS device const uint4 *words [[buffer(10)]]
#define STEP_START const LatentStepParams p = step_fixed(words, sg);
#include "metal/kernels/shared/latent_attention_step_values.metal"

using LatentTightFixedKernel = void(device const float *, device const bfloat *, device const SplashKvPage *,
                                    device const uint *, device const uint *, device const float *,
                                    device const bfloat *, device const float *, device const uint *, device bfloat *,
                                    device const uint4 *, uint3, uint, uint);
template [[host_name("latent_attention_step_values_fixed")]] kernel LatentTightFixedKernel
    latent_step_values<StepChains<8, 2, 64>>;

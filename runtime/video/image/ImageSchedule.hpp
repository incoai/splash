#pragma once

// MiniMax-H3-Image's denoising schedule: the explicit sigma grid of its DiT (pdd_config.json sample_sigmas, which the
// installer writes as the manifest's image.sigmas), through the official float32 round trip
// (before_denoise.py:677-682, then the scheduler's set_timesteps with shift_provided_sigmas false):
//   t_i      = float32(1 - sigma_i) in double, for every sigma but the last (0)
//   sigma'_i = float32(1) - t_i, and sigma' ends at 0
//   step i conditions every text and target row on float32(1) - sigma'_i and runs output head i;
// and the velocity form of the Euler update (scheduling_minimax_h3.py:334-338): x + (sigma'_i - sigma'_i+1) * v, the
// difference, the product and the sum each rounded to float32. The adaLN tables hold the installer's timesteps
// (image.adaln.timesteps): the steps' and the references' fixed 0.999.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace splash::video::image {

struct ImageSchedule {
  std::vector<float> sigmas;        // [steps + 1] sigma', strictly decreasing, ending at 0
  std::vector<float> timesteps;     // [steps] the timestep step i conditions on
  std::vector<float> table;         // the adaLN tables' timesteps, as installed
  std::vector<int32_t> tableRows;   // [steps] the table row of each step's timestep

  [[nodiscard]] int32_t steps() const { return int32_t(timesteps.size()); }

  // sampleSigmas: the grid, ending at 0; tableTimesteps: the tables' timesteps. Throws std::invalid_argument for a
  // grid that does not decrease strictly to 0 or a step's timestep the tables lack.
  static ImageSchedule of(const std::vector<double> &sampleSigmas, const std::vector<double> &tableTimesteps);
  // The schedule of a DiT directory's manifest.json image entry (steps, sigmas, sampler "euler-velocity",
  // adaln.timesteps).
  static ImageSchedule fromManifest(const std::string &ditDir);
};

// x[i] += (sigma - sigmaNext) * v[i] for i < n, each operation rounded to float32 (no fused multiply-add).
void velocityStep(float *x, const float *v, size_t n, float sigma, float sigmaNext);

} // namespace splash::video::image

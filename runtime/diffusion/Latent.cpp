#include "diffusion/Latent.hpp"

#include <Accelerate/Accelerate.h>

namespace splash::diffusion {

std::vector<float> placesOf(std::span<const float> latent, uint32_t channels) {
  std::vector<float> places(latent.size());
  vDSP_mtrans(latent.data(), 1, places.data(), 1, latent.size() / channels, channels);
  return places;
}

std::vector<float> channelsOf(std::span<const float> places, uint32_t channels) {
  std::vector<float> latent(places.size());
  vDSP_mtrans(places.data(), 1, latent.data(), 1, channels, places.size() / channels);
  return latent;
}

} // namespace splash::diffusion

#pragma once

#include "diffusion/Latent.hpp"
#include "diffusion/Noise.hpp"
#include "diffusion/Request.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

// How a latent gets from noise to the finished one, whichever model predicts
// its way. At level sigma it is x = (1 - sigma) x0 + sigma noise, and a model
// predicts its velocity x0 - noise.
namespace splash::diffusion {

// The next noise of `stream` for a latent whose video has so many channels:
// the video's, then the sound's, each in its codec's order. A channel may be one
// of `patch` x `patch` places that other tools draw noise for, as FLUX.1's are
// (diffusion/LatentStatistics.hpp): it is in their order then, places of a line
// next to one another.
[[nodiscard]] Latent drawLatent(Noise &stream, const LatentSize &size, uint32_t channels, uint32_t patch = 1);
// Takes finished values to level `sigma`.
void addNoise(std::span<float> values, std::span<const float> noise, float sigma);

// Takes a latent from a step's levels to its next ones, along the velocity
// predicted at them.
void advance(Latent &latent, const Latent &velocity, const Step &step);
// Takes a latent along the velocity to level 0, and from there to the step's
// next levels with new noise.
void renoise(Latent &latent, const Latent &velocity, const Step &step, const Latent &noise);

// What a model predicts of a latent at a step's levels.
using Velocity = std::function<Latent(const Latent &latent, const Step &step)>;
// Hears after a step of the video's or the picture's finished latent, as far as
// that step can tell; none may listen.
using Take = std::function<void(std::vector<float> latent)>;
// The finished latent of a request's steps, from its seed's noise.
[[nodiscard]] Latent sample(const Request &request, const LatentSize &size, uint32_t channels,
                            const Velocity &velocity, const Take &take, uint32_t patch = 1);

} // namespace splash::diffusion

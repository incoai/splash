#pragma once

#include "diffusion/Latent.hpp"
#include "diffusion/Preview.hpp"
#include "diffusion/Request.hpp"
#include "metal/MetalBackend.hpp"

#include <filesystem>
#include <vector>

namespace splash::diffusion {

// Writes the request's output, whole or not at all, with the model installed
// at `model`: text_encoder/ and denoiser/, pixels/ if the request gives
// pictures or videos, audio/ for a model that makes sound, and preview/ if the
// request has previews, each a directory with a model.safetensors. (What else
// is there is the frontend's: the request names the files of it that it takes,
// among them the one that decodes the pixels.)
void generate(metal::MetalBackend &backend, const std::filesystem::path &model, Request request,
              const Progress &progress, const Preview::Take &preview);

// The part of it that encodes what a request gives: the latents of its
// references and then of its keyframes, by encoders that are gone after them.
// It frees the pixels and samples of each, a gigabyte for 15 s of 1344 x 768,
// as soon as they are encoded.
[[nodiscard]] std::vector<Given> encodeGiven(metal::MetalBackend &backend, const std::filesystem::path &model,
                                             Request &request, const Progress &progress);

} // namespace splash::diffusion

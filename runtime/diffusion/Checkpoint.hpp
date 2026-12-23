#pragma once

#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <filesystem>
#include <memory>

namespace splash::diffusion {

// The tensors of a model's file by the names that ComfyUI's model of it has, whatever
// the format: those of safetensors files as they are, torchao's fp8 weights as
// Comfy-Org's, and a GGUF's without the prefix that some have, with the types that
// GGUF has for them and the shapes of safetensors. A GGUF of a text encoder by
// llama.cpp has names of its own; one of Qwen3-VL, whose vision tower llama.cpp has in
// another file, is refused. `backend` writes out the values that the CPU
// computes with (model::SafetensorsCheckpoint::decode), and has to outlive it.
[[nodiscard]] std::shared_ptr<const model::SafetensorsCheckpoint> openCheckpoint(metal::MetalBackend &backend,
                                                                                 const std::filesystem::path &path);

} // namespace splash::diffusion

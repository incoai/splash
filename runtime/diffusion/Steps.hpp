#pragma once

#include <filesystem>
#include <string>

namespace splash::diffusion {

// steps: computes for another program that takes a latent through the steps
// itself, as ComfyUI does, until standard input ends.
//
// Each side writes messages: a line of JSON, and after it as many bytes as its
// `bytes` says, if it has one. The first is `ready`. Each message of the other
// program gets one last event, but `cancel` none. docs/steps.md lists them.
// Between two blocks the command looks for `cancel`, and gives up what it does.
//
// The other program names a file, sets of LoRAs for it, and sequences of rows
// (diffusion/Sequence.hpp) that the steps run over: rows as the checkpoint's own
// input layers take them, and their places. So what a latent, a reference or a
// size is stays with that program. LoRAs' tensors come through the pipe as they
// are read, and stay there.
inline constexpr int kStepsProtocol = 1;
int runStepsCommand(const std::filesystem::path &metallib, const std::string &version);

} // namespace splash::diffusion

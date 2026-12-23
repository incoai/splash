#pragma once

#include <filesystem>

namespace splash::diffusion {

// generate MODEL_DIR: makes the picture or the video its standard input asks
// for with the `model` at MODEL_DIR (diffusion/Generator.hpp), and ends.
//
// The request is a line of JSON, a Request's members by name
// (diffusion/Request.hpp), and after it, in the line's order, the RGB rows of
// `pictures`, those of `keyframes`, of each of `references` its rows, of RGB or
// RGBA by their channels, and then its fp32 samples, of which the line counts a
// channel's, and last those of `restored`, if it has a frame:
//   {"tokens":[..],"unread":n,"pictures":[{"width":w,"height":h,"frames":n}],
//    "width":w,"height":h,"frames":n,
//    "keyframes":[{"frame":n,"width":w,"height":h}],
//    "references":[{"frames":n,"width":w,"height":h,"channels":3|4,"samples":n}],
//    "restored":{"width":w,"height":h,"frames":0|1}|null,
//    "pixels":"/path.safetensors",
//    "adapters":[{"path":"/path.safetensors","strength":s}],
//    "steps":[{"sigma":s,"next":n,"audio_sigma":s,"audio_next":n,"heads":[..]}],
//    "renoise":false,"seed":n,"attention_activations":"int8"|"bf16"|null,
//    "sparse_attention":false,"ane":true,"preview":false,"output":"/path.mp4"}
// With `sparse_attention` all steps of a video but the first ones attend sparsely
// (SparseAttention::densityAt).
// Standard output gets a line of JSON for each event, the last either done,
// with status 0, or error, with status 1:
//   {"event":"progress","stage":"text|denoise|decode|write","done":n,"total":n}
//   {"event":"preview","file":"/path/1.mp4"}
//   {"event":"done","output":"/path.mp4","seconds":s}
//   {"event":"error","message":".."}
// SIGINT, SIGTERM or the end of the input stops the command, which then
// leaves no output and tells no last event.
int runGenerateCommand(const std::filesystem::path &metallib, const std::filesystem::path &model);

// Throws unless the GPU can run the kernels of a generation.
void requireGenerateDevice(const std::filesystem::path &metallib);

} // namespace splash::diffusion

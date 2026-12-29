#pragma once

// The native side of `splash serve` for Cohere Transcribe 2: one process
// loads the model once and transcribes audio chunks sent over stdin/stdout
// (server/transcribe.py). It is an engine-assembly command of its own, not
// the token-generation engine, since transcription is a whole-utterance
// encoder-decoder pass rather than a scheduled prompt/decode stream.

#include <filesystem>
#include <string>

namespace splash::engine {

// `asr-native MODEL_DIRECTORY`, with the metallib beside the executable.
// The caller checks the command line and model root; throws std::exception
// naming what the model root lacks or cannot load.
[[nodiscard]] int serveAsrNative(int argc, char **argv,
                                 const std::filesystem::path &metallibPath);

} // namespace splash::engine

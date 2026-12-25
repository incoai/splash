#pragma once

#include "metal/MetalBackend.hpp"
#include "model/Inkling2Loop.hpp"

#include <filesystem>

namespace splash::model {

// Finds the single *.weights file in `directory` (e.g. target/neutrino-2-mac.weights).
[[nodiscard]] std::filesystem::path findTargetFv51(const std::filesystem::path &directory);

// Loads an Inkling-2-Mini model in Fermion Research's FV51MAC1 format
// (neutrino-2-mac.weights), zero-copy mapping the packed weight blobs onto
// Metal shared memory and converting/transposing the small side tensors into
// Splash's Inkling2LoopWeights representation.
[[nodiscard]] Inkling2LoopWeights loadFv51Inkling2LoopWeights(metal::MetalBackend &backend,
                                                              Inkling2LoopLayout layout,
                                                              const std::filesystem::path &directory);

} // namespace splash::model

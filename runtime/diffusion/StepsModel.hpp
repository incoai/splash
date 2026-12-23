#pragma once

#include "diffusion/Request.hpp"
#include "diffusion/StepsPipe.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SsdReaders.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// What `splash steps` (diffusion/Steps.hpp) computes with once it has a file loaded.
namespace splash::diffusion {

// What everything that a session loads runs on.
struct Machine final {
  metal::MetalBackend &backend;
  model::SsdReaders &readers;
  Input &input;
  std::optional<SharedMemory> &shared;
};

// A model with the changes to its weights that a workflow made: a checkpoint, whose
// tensors may be the other program's in place of the file's (`changed`), and LoRAs.
struct ChangedModel final {
  std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint;
  bool changed = false;
  std::vector<AdapterFile> adapters;
};

// What a file is, with the sets of weights that the other program told of, by the
// numbers it gave them.
class LoadedModel {
public:
  virtual ~LoadedModel() = default;
  // What LoRAs may change of it; none said: all.
  [[nodiscard]] virtual std::optional<std::vector<std::string>> updatable(
      const std::shared_ptr<const model::SafetensorsCheckpoint> &) const {
    return std::nullopt;
  }
  // Whether it could multiply the checkpoint's weights faster than it is asked to.
  [[nodiscard]] virtual bool packed(const model::SafetensorsCheckpoint &) const { return false; }
  virtual void weights(uint64_t set, const ChangedModel &model) = 0;
  // Does what a message asks, but for one that is not for such a file.
  virtual bool answer(const std::string &asked, NSDictionary *object, Bytes &bytes) = 0;
  // Forgets a set of weights, or what else has the number.
  virtual bool drop(uint64_t number) = 0;
  // Gives back `bytes` of memory or more, if it holds as many, and returns how much.
  virtual uint64_t giveBack(uint64_t bytes) = 0;
};

// A denoiser, as a message asks for it.
[[nodiscard]] std::unique_ptr<LoadedModel> loadDenoiser(const Machine &machine, NSDictionary *object);

// What has a number, or a refusal that names `what`.
template <class Value> Value &found(std::map<uint64_t, Value> &all, uint64_t number, const char *what) {
  const auto at = all.find(number);
  if (at == all.end()) throw std::invalid_argument("there is no " + std::string(what) + " " + std::to_string(number));
  return at->second;
}
// The set of weights that the file has itself, if there is one.
template <class Set> const Set *ofFile(const std::map<uint64_t, Set> &sets) {
  const auto at = std::ranges::find_if(sets, [](const auto &each) { return !each.second.ownWeights; });
  return at == sets.end() ? nullptr : &at->second;
}

} // namespace splash::diffusion

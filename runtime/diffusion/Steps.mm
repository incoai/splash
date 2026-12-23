#include "diffusion/Steps.hpp"

#include "IdleSleepAssertion.hpp"
#include "diffusion/Autoencoder.hpp"
#include "diffusion/BlockStack.hpp"
#include "diffusion/Checkpoint.hpp"
#include "diffusion/Json.hpp"
#include "diffusion/Operators.hpp"
#include "diffusion/StepsModel.hpp"
#include "diffusion/StepsPipe.hpp"
#include "diffusion/StoredWeights.hpp"
#include "diffusion/TextEncoder.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SsdReaders.hpp"

#import <Foundation/Foundation.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::diffusion {

using namespace json;

namespace {

NSArray *numbers(std::span<const uint32_t> values) {
  NSMutableArray *result = [NSMutableArray array];
  for (const uint32_t value : values) [result addObject:@(value)];
  return result;
}

// A text encoder.
class LoadedText final : public LoadedModel {
public:
  explicit LoadedText(const Machine &machine) : machine_(machine) {}

  [[nodiscard]] std::optional<std::vector<std::string>> updatable(
      const std::shared_ptr<const model::SafetensorsCheckpoint> &checkpoint) const override {
    return TextEncoder(machine_.backend, machine_.readers, checkpoint).updatable();
  }

  void weights(uint64_t number, const ChangedModel &model) override {
    Set set{.ownWeights = model.changed};
    if (const Set *const file = set.ownWeights ? nullptr : ofFile(sets_)) set.encoder = file->encoder;
    else set.encoder = std::make_shared<TextEncoder>(machine_.backend, machine_.readers, model.checkpoint);
    set.updates = set.encoder->updatesBy(model.adapters);
    sets_.insert_or_assign(number, std::move(set));
  }

  bool answer(const std::string &asked, NSDictionary *object, Bytes &bytes) override {
    if (asked != "encode" && asked != "see") return false;
    const Set &set = found(sets_, numbered(object, @"set"), "set of weights");
    if (asked == "see") see(*set.encoder, object, bytes);
    else encode(set, object, bytes);
    return true;
  }

  bool drop(uint64_t number) override { return sets_.erase(number); }
  uint64_t giveBack(uint64_t bytes) override {
    uint64_t freed = 0;
    for (const auto &[number, set] : sets_)
      if (freed < bytes) freed += set.encoder->giveBack(bytes - freed);
    return freed;
  }

private:
  struct Set final {
    std::shared_ptr<TextEncoder> encoder{};
    std::vector<BlockAdapters> updates{};
    bool ownWeights = false;
  };

  // {"do":"see","set":n,"shape":[frames,height,width]}: a picture's one frame, or the next two of a
  // video, of RGB values from 0 to 255.
  void see(TextEncoder &encoder, NSDictionary *object, Bytes &bytes) {
    const std::vector<uint32_t> shape = wholes(object, @"shape", kMostRows);
    if (shape.size() != 3) refuse(@"shape", "frames, height and width");
    Picture picture{.width = shape[2], .height = shape[1], .pixels = {}, .frames = shape[0]};
    const std::span<const float> values = bytes.rest();
    picture.pixels.resize(values.size());
    std::ranges::transform(values, picture.pixels.begin(), [](float value) {
      return static_cast<uint8_t>(std::nearbyint(std::clamp(value, 0.0f, 255.0f)));
    });
    const metal::MetalBuffer seen =
        encoder.see(picture, [&](uint32_t done, uint32_t total) { tellProgress(machine_.input, done, total); });
    const std::span<const float> rows = floats(seen);
    const uint32_t kinds = 1 + TextEncoder::kGains, tokens = picture.height / 32 * (picture.width / 32);
    writeEvent(@{@"event" : @"seen", @"shape" : @[ @(kinds), @(tokens), @(rows.size() / kinds / tokens) ]}, rows);
  }

  // {"do":"encode","set":n,"rows":[n,values],"layers":[..],"shown":[row,..],"features":n}: the rows and
  // their places, and what the shown ones gain after each of the first `features` layers.
  void encode(const Set &set, NSDictionary *object, Bytes &bytes) {
    const auto [rows, width] = shapeOf(object[@"rows"], @"rows");
    TextRows text{.values = bytes.take(rows * width), .positions = {}};
    const std::vector<Position> positions = positionsOf(bytes, rows);
    text.positions = positions;
    std::vector<uint32_t> shown;
    if (object[@"shown"]) {
      shown = wholes(object, @"shown", kMostRows);
      text.shown = shown;
      text.features = bytes.take(whole(object[@"features"], @"features", kMostValues) * shown.size() * width);
    }
    bytes.end();
    const std::vector<uint32_t> layers = wholes(object, @"layers", kMostValues);
    if (layers.empty()) refuse(@"layers", "one or more");
    const uint32_t total = std::max(layers.back(), 1u);
    const metal::MetalBuffer states =
        set.encoder->encode(text, layers, set.updates, [&](uint32_t layer, double) {
          tellProgress(machine_.input, layer + 1, total);
        });
    writeEvent(event(@"states"), floats(states));
  }

  Machine machine_;
  std::map<uint64_t, Set> sets_;
};

// An autoencoder, of pictures, videos or sounds.
class LoadedPixels final : public LoadedModel {
public:
  explicit LoadedPixels(const Machine &machine) : machine_(machine) {}

  [[nodiscard]] std::optional<std::vector<std::string>> updatable(
      const std::shared_ptr<const model::SafetensorsCheckpoint> &) const override {
    return std::vector<std::string>{};
  }

  void weights(uint64_t number, const ChangedModel &model) override {
    if (!model.adapters.empty()) throw std::invalid_argument("an autoencoder takes no LoRAs");
    sets_.insert_or_assign(
        number, std::make_unique<Autoencoder>(machine_.backend, machine_.readers, model.checkpoint));
  }

  bool answer(const std::string &asked, NSDictionary *object, Bytes &bytes) override {
    const bool decodes = asked == "decode";
    if (!decodes && asked != "encode") return false;
    Autoencoder &codec = *found(sets_, numbered(object, @"set"), "set of weights");
    Autoencoder::Array from{wholes(object, @"shape", kMostRows), {}};
    const std::span<const float> values = bytes.rest();
    from.values.assign(values.begin(), values.end());
    const auto progress = [&](Stage, uint32_t done, uint32_t total) {
      tellProgress(machine_.input, done, total);
    };
    const Autoencoder::Array made = decodes ? codec.decode(from, progress) : codec.encode(from, progress);
    writeEvent(@{@"event" : text(asked), @"shape" : numbers(made.shape)}, made.values);
    return true;
  }

  bool drop(uint64_t number) override { return sets_.erase(number); }
  // It keeps no blocks that could be given back.
  uint64_t giveBack(uint64_t) override { return 0; }

private:
  Machine machine_;
  std::map<uint64_t, std::unique_ptr<Autoencoder>> sets_;
};

// What the other program had the command load.
class Session final {
public:
  Session(std::filesystem::path metallib, Input &input) : metallib_(std::move(metallib)), input_(input) {}

  [[nodiscard]] bool healthy() const { return !backend_ || backend_->healthy(); }

  void answer(Message &message) {
    // The Mac stays awake while it works.
    idleSleep_.hold(true);
    const std::unique_ptr<IdleSleepAssertion, void (*)(IdleSleepAssertion *)> end(
        &idleSleep_, [](IdleSleepAssertion *held) { held->hold(false); });
    NSDictionary *const object = message.object;
    id const named = object[@"do"];
    const std::string asked = [named isKindOfClass:[NSString class]] ? [named UTF8String] : "nothing";
    if (asked == "load") return load(object);
    if (!loaded_) throw std::invalid_argument("no model is loaded");
    if (asked == "weights") {
      checkpoint_->checkUnchanged();
      return weights(object);
    }
    if (asked == "share") return share(object);
    if (asked == "drop") {
      if (!loaded_->drop(numbered(object, @"name"))) refuse(@"name", "one that was given");
      return writeEvent(event(@"dropped"));
    }
    if (asked == "shrink") {
      const uint64_t wanted = whole(object[@"wanted"], @"wanted", std::numeric_limits<int64_t>::max());
      return writeEvent(@{@"event" : @"shrunk", @"freed" : @(loaded_->giveBack(wanted))});
    }
    checkpoint_->checkUnchanged();  // of whose blocks some are in memory, and others read now
    if (!loaded_->answer(asked, object, message.bytes))
      throw std::invalid_argument("this version of Splash does not do that with this file: " + asked);
  }

private:
  void load(NSDictionary *object) {
    loaded_.reset();
    if (!backend_) {
      backend_.emplace(metallib_.string(), metal::kResidencyKeepAliveSeconds, kBlockTimeoutSeconds);
      requireTileLayout(*backend_);
    }
    checkpoint_ = openCheckpoint(*backend_, path(object, @"model"));
    const Machine machine{*backend_, readers_, input_, shared_};
    id const kind = object[@"kind"];
    if ([kind isEqual:@"denoiser"]) loaded_ = loadDenoiser(machine, object);
    else if ([kind isEqual:@"text"]) loaded_ = std::make_unique<LoadedText>(machine);
    else if ([kind isEqual:@"pixels"]) loaded_ = std::make_unique<LoadedPixels>(machine);
    else refuse(@"kind", "denoiser, text or pixels");
    NSMutableDictionary *loaded = [event(@"loaded") mutableCopy];
    if (const std::optional<std::vector<std::string>> modules = loaded_->updatable(checkpoint_)) {
      loaded[@"updates"] = [NSMutableArray array];
      for (const std::string &module : *modules) [loaded[@"updates"] addObject:text(module)];
    }
    if (loaded_->packed(*checkpoint_)) loaded[@"packed"] = @YES;
    writeEvent(loaded);
  }

  void weights(NSDictionary *object) {
    ChangedModel model{.checkpoint = checkpoint_, .changed = [array(object, @"replaced") count] > 0, .adapters = {}};
    for (id each in array(object, @"replaced"))
      model.checkpoint = GivenTensors::checkpoint(
          std::make_shared<GivenTensors>(input_, entry(each, @"replaced"), true), std::move(model.checkpoint));
    std::vector<std::shared_ptr<GivenTensors>> given;
    for (id each in array(object, @"updates")) {
      NSDictionary *update = entry(each, @"updates");
      const auto &tensors = given.emplace_back(std::make_shared<GivenTensors>(input_, update, false));
      model.adapters.push_back({.path = tensors->name(),
                                .strength = number(update[@"strength"], @"strength").floatValue,
                                .tensors = GivenTensors::checkpoint(tensors)});
    }
    for (const auto &tensors : given) tensors->fetch();
    loaded_->weights(numbered(object, @"set"), model);
    // The blocks have theirs in a form of their own. Those of the layers around them
    // come again where one is read, and stay, as they are few.
    for (const auto &tensors : given) tensors->letGo();
    writeEvent(event(@"weights"));
  }

  void share(NSDictionary *object) {
    const std::string name = string(object, @"name");
    shared_.reset();
    shared_.emplace(name, whole(object[@"size"], @"size", std::numeric_limits<int64_t>::max()));
    writeEvent(event(@"shared"));
  }

  std::filesystem::path metallib_;
  Input &input_;
  IdleSleepAssertion idleSleep_;
  std::optional<metal::MetalBackend> backend_;
  model::SsdReaders readers_{model::kSsdReaders};
  std::shared_ptr<const model::SafetensorsCheckpoint> checkpoint_;
  std::optional<SharedMemory> shared_;
  std::unique_ptr<LoadedModel> loaded_;
};

} // namespace

int runStepsCommand(const std::filesystem::path &metallib, const std::string &version) {
  // A closed output fails the write to it, and ends the command.
  std::signal(SIGPIPE, SIG_IGN);
  Input input;
  Session session(metallib, input);
  try {
    writeEvent(@{@"event" : @"ready", @"protocol" : @(kStepsProtocol), @"version" : text(version)});
    for (;;) {
      @autoreleasepool {
        Message message = input.next();
        try {
          // One that comes after what it was to stop has ended.
          if ([message.object[@"do"] isEqual:@"cancel"]) continue;
          input.begin();
          session.answer(message);
        } catch (const Stopped &) {
          writeEvent(event(@"stopped"));
        } catch (const Closed &) {
          throw;
        } catch (const Confused &) {
          throw;
        } catch (const std::exception &error) {
          if (std::ferror(stdout)) throw;  // nobody reads any more
          writeEvent(@{@"event" : @"error", @"message" : text(error.what())});
          // The GPU may never end a command the backend gave up on, and teardown
          // would wait for it.
          if (!session.healthy()) _exit(EXIT_FAILURE);
        }
      }
    }
  } catch (const Closed &) {
    return EXIT_SUCCESS;
  }
}

} // namespace splash::diffusion

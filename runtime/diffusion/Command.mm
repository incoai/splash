#include "diffusion/Command.hpp"

#include "AwakeClock.hpp"
#include "IdleSleepAssertion.hpp"
#include "diffusion/BlockStack.hpp"
#include "diffusion/Generator.hpp"
#include "diffusion/Json.hpp"
#include "diffusion/Latent.hpp"
#include "diffusion/Operators.hpp"
#include "diffusion/SparseAttention.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Vision.hpp"

#import <Foundation/Foundation.h>

#include <poll.h>
#include <strings.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace splash::diffusion {

using namespace json;

namespace {

// The longest side and video a request may ask for: more than any model makes,
// and small enough for every count of pixels and rows computed from them.
constexpr uint32_t kMaximumExtent = 16'384;
// The samples a channel of the sound of a video that long.
constexpr uint32_t kMaximumSamples = kMaximumExtent / kVideoRate * kSoundRate;
// The pixels a side goes by: a text encoder's token holds 32 x 32, and a
// denoiser's row as many or a quarter of them.
constexpr uint32_t kSideStep = 32;

// Whether a stop signal came. The generation ends as it next reports
// progress, so that it takes its files with it.
std::atomic<bool> gStopSignal{false};

// Whether whoever writes the input is gone.
bool inputClosed() {
  pollfd input{.fd = STDIN_FILENO, .events = POLLHUP, .revents = 0};
  return ::poll(&input, 1, 0) > 0 && (input.revents & POLLHUP);
}

void reportProgress(Stage stage, uint32_t done, uint32_t total) {
  if (gStopSignal || inputClosed()) throw Stopped();
  static NSString *const kStages[] = {@"text", @"denoise", @"decode", @"write"};
  writeEvent(@{
    @"event" : @"progress",
    @"stage" : kStages[static_cast<size_t>(stage)],
    @"done" : @(done),
    @"total" : @(total)
  });
}

// A preview that nobody hears of is no failure to tell: the generation ends as
// it next reports progress.
void reportPreview(const std::filesystem::path &file) {
  tell(@{@"event" : @"preview", @"file" : text(file.string())});
}

uint32_t side(NSDictionary *object, NSString *name) {
  const uint64_t pixels = whole(object[name], name, kMaximumExtent);
  if (pixels == 0 || pixels % kSideStep) refuse(name, "a multiple of " + std::to_string(kSideStep));
  return static_cast<uint32_t>(pixels);
}

Step step(NSDictionary *object) {
  Step step{.sigma = level(object, @"sigma"),
            .next = level(object, @"next"),
            .audioSigma = level(object, @"audio_sigma"),
            .audioNext = level(object, @"audio_next"),
            .heads = {}};
  for (id weight in array(object, @"heads")) step.heads.push_back(number(weight, @"heads").floatValue);
  if (step.heads.empty()) refuse(@"heads", "one weight or more");
  return step;
}

// The frames of a picture, 1, or of a video.
uint32_t frameCount(id value) {
  const auto frames = static_cast<uint32_t>(whole(value, @"frames", kMaximumExtent));
  if (frames != 1 && !isVideoLength(frames)) refuse(@"frames", "1 for a picture or 17 n + 5 for a video");
  return frames;
}

// The channels of a picture the denoiser is given: RGB, or RGBA.
uint32_t channelCount(id value) {
  const auto channels = static_cast<uint32_t>(whole(value, @"channels", 4));
  if (channels < 3) refuse(@"channels", "3, or 4 with alpha");
  return channels;
}

// A picture of a size whose pixels are still to be read.
Picture blank(NSDictionary *object, uint32_t frames, uint32_t channels = 3) {
  Picture picture{.width = side(object, @"width"),
                  .height = side(object, @"height"),
                  .pixels = {},
                  .frames = frames,
                  .channels = channels};
  picture.pixels.resize(size_t{channels} * frames * picture.width * picture.height);
  return picture;
}

// A reference whose pixels and samples are still to be read.
Request::Reference blankReference(NSDictionary *object) {
  Request::Reference reference;
  // A sound alone has no frames.
  if ([object[@"frames"] isEqual:@0]) reference.picture.frames = 0;
  else reference.picture = blank(object, frameCount(object[@"frames"]), channelCount(object[@"channels"]));
  reference.samples.resize(kSoundChannels * whole(object[@"samples"], @"samples", kMaximumSamples));
  return reference;
}

// The picture that an edit is brought back to, of any size, whose pixels are still to
// be read, or without frames its size alone; none for null.
Picture blankRestored(id value) {
  if ([value isEqual:[NSNull null]]) return {.frames = 0};
  NSDictionary *object = entry(value, @"restored");
  const auto extent = [&](NSString *name) {
    const auto pixels = static_cast<uint32_t>(whole(object[name], name, kMaximumExtent));
    if (!pixels) refuse(name, "1 or more");
    return pixels;
  };
  Picture picture{.width = extent(@"width"), .height = extent(@"height"), .pixels = {},
                  .frames = static_cast<uint32_t>(whole(object[@"frames"], @"frames", 1))};
  picture.pixels.resize(size_t{3} * picture.width * picture.height * picture.frames);
  return picture;
}

// Reads what comes next of the input.
template <class Value> void readValues(std::vector<Value> &values) {
  if (std::fread(values.data(), sizeof(Value), values.size(), stdin) != values.size()) throw Stopped();
}

std::filesystem::path outputPath(NSDictionary *object, uint32_t frames) {
  const std::filesystem::path output = path(object, @"output");
  const char *extension = frames == 1 ? ".png" : ".mp4";
  if (strcasecmp(output.extension().c_str(), extension) != 0)
    refuse(@"output", std::string(frames == 1 ? "a picture's " : "a video's ") + extension);
  // Known now, not after minutes of work.
  if (const std::filesystem::path directory = output.parent_path(); ::access(directory.c_str(), W_OK) != 0)
    throw std::system_error(errno, std::generic_category(), "cannot write to " + directory.string());
  return output;
}

// The input's line and the pixels and samples after it. It reads those as soon
// as it knows their sizes, so that whoever is still writing them comes to read
// what else is wrong with the request.
Request readRequest() {
  size_t length = 0;
  const char *line = fgetln(stdin, &length);
  if (!line) throw Stopped();
  id object = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:line length:length] options:0 error:nil];
  if (![object isKindOfClass:[NSDictionary class]])
    throw std::invalid_argument("a request must be a JSON object on a line of its own");
  Request request;
  for (id picture in array(object, @"pictures")) {
    const uint64_t frames = whole(entry(picture, @"pictures")[@"frames"], @"frames", ops::kVideoGroupFrames);
    request.pictures.push_back(blank(picture, static_cast<uint32_t>(frames)));
  }
  NSArray *keyframes = array(object, @"keyframes");
  for (id keyframe in keyframes) request.keyframes.push_back({.picture = blank(entry(keyframe, @"keyframes"), 1)});
  for (id reference in array(object, @"references"))
    request.references.push_back(blankReference(entry(reference, @"references")));
  request.restored = blankRestored(object[@"restored"]);
  for (Picture &picture : request.pictures) readValues(picture.pixels);
  for (Request::Keyframe &keyframe : request.keyframes) readValues(keyframe.picture.pixels);
  for (Request::Reference &reference : request.references) {
    readValues(reference.picture.pixels);
    readValues(reference.samples);
  }
  readValues(request.restored.pixels);

  for (id token in array(object, @"tokens"))
    request.tokens.push_back(static_cast<uint32_t>(whole(token, @"tokens", UINT32_MAX)));
  request.unread = static_cast<uint32_t>(whole(object[@"unread"], @"unread", request.tokens.size()));
  request.width = side(object, @"width");
  request.height = side(object, @"height");
  request.frames = frameCount(object[@"frames"]);
  for (size_t index = 0; index < request.keyframes.size(); ++index) {
    Request::Keyframe &keyframe = request.keyframes[index];
    keyframe.frame = static_cast<uint32_t>(whole(keyframes[index][@"frame"], @"frame", request.frames - 1));
    if (keyframe.picture.width != request.width || keyframe.picture.height != request.height)
      refuse(@"keyframes", "of the video's size");
  }
  request.pixels = path(object, @"pixels");
  for (id each in array(object, @"adapters")) {
    NSDictionary *adapter = entry(each, @"adapters");
    request.adapters.push_back(
        {.path = path(adapter, @"path"), .strength = number(adapter[@"strength"], @"strength").floatValue});
  }
  for (id each in array(object, @"steps")) request.steps.push_back(step(entry(each, @"steps")));
  if (request.steps.empty()) refuse(@"steps", "one or more");
  if (flag(object, @"sparse_attention"))
    for (size_t step = 0; step < request.steps.size(); ++step)
      request.steps[step].density = SparseAttention::densityAt(step, request.steps.size());
  request.renoise = flag(object, @"renoise");
  request.seed = whole(object[@"seed"], @"seed", UINT64_MAX);
  request.attention = arithmetic(object, @"attention_activations");
  request.ane = flag(object, @"ane");
  request.preview = flag(object, @"preview");
  request.output = outputPath(object, request.frames);
  return request;
}

} // namespace

int runGenerateCommand(const std::filesystem::path &metallib, const std::filesystem::path &model) {
  // A closed output fails the write to it, and the generation with it.
  std::signal(SIGPIPE, SIG_IGN);
  std::optional<metal::MetalBackend> backend;
  try {
    Request request = readRequest();
    const std::filesystem::path output = request.output;
    // Until now a signal had nothing to take back.
    for (const int number : {SIGINT, SIGTERM}) std::signal(number, [](int) { gStopSignal = true; });
    IdleSleepAssertion idleSleep;
    idleSleep.hold(true);
    const auto start = AwakeClock::now();
    backend.emplace(metallib.string(), metal::kResidencyKeepAliveSeconds, kBlockTimeoutSeconds);
    generate(*backend, model, std::move(request), reportProgress, reportPreview);
    writeEvent(@{
      @"event" : @"done",
      @"output" : text(output.string()),
      @"seconds" : @(millisecondsSince(start) / 1000)
    });
    return EXIT_SUCCESS;
  } catch (const Stopped &) {
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    tell(@{@"event" : @"error", @"message" : text(error.what())});
    // The GPU may never end a command the backend gave up on, and teardown
    // would wait for it.
    if (backend && !backend->healthy()) _exit(EXIT_FAILURE);
    return EXIT_FAILURE;
  }
}

void requireGenerateDevice(const std::filesystem::path &metallib) {
  metal::MetalBackend backend(metallib.string());
  requireTileLayout(backend);
}

} // namespace splash::diffusion

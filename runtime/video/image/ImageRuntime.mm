#include "video/image/ImageRuntime.hpp"

#include "AwakeClock.hpp"
#include "StderrLine.hpp"
#include "engine/FdTransport.hpp"
#include "engine/NativeArguments.hpp"
#include "metal/Allocation.hpp"
#include "metal/abi/video/ImageABI.h"
#include "video/image/ImageDit.hpp"
#include "video/image/ImageTilePlan.hpp"
#include "video/image/ImageVaeDecoder.hpp"
#include "video/metal/DeviceProfile.hpp"
#include "video/model/WeightFiles.hpp"
#include "video/ops/WindowAttention.hpp"

#import <Foundation/Foundation.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <format>
#include <map>
#include <system_error>
#include <utility>

namespace splash::video::image {
namespace {

constexpr uint32_t kHiddenSize = model::TextEncoder::kHiddenSize;

bool allFinite(const std::vector<float> &values) {
  return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

// The assembly's record: an image model's, with its variants. Returns the weights' directory.
std::filesystem::path recordedWeights(const std::filesystem::path &modelRoot) {
  inAutoreleasePool([&] {
    const std::filesystem::path path = modelRoot / "model.json";
    NSData *data = [NSData dataWithContentsOfFile:@(path.c_str())];
    NSDictionary *record = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![record isKindOfClass:[NSDictionary class]] || ![record[@"target_format"] isEqual:@"h3-image"])
      throw std::invalid_argument(path.string() + " records no image model (target_format h3-image)");
    NSDictionary *image = record[@"image"];
    NSArray *variants = [image isKindOfClass:[NSDictionary class]] ? image[@"variants"] : nil;
    if (![variants isKindOfClass:[NSArray class]] || variants.count == 0)
      throw std::invalid_argument(path.string() + " records no image variant");
    std::string names;
    for (id variant in variants)
      if ([variant isKindOfClass:[NSString class]])
        names += std::string(names.empty() ? "" : " ") + [(NSString *)variant UTF8String];
    id modelName = record[@"model"];
    const std::string name =
        [modelName isKindOfClass:[NSString class]] ? [(NSString *)modelName UTF8String] : "(unnamed)";
    logLine("H3 image model ", name, " variants ", names);
  });
  return modelRoot / "weights";
}

// Every weights/dit-<name>/ whose manifest.json has an image entry, by name.
std::vector<ImageDitEntry> imageDits(const std::filesystem::path &weights) {
  std::vector<ImageDitEntry> dits;
  std::error_code error;
  for (const std::filesystem::directory_entry &entry : std::filesystem::directory_iterator(weights, error)) {
    const std::string file = entry.path().filename().string();
    if (!entry.is_directory() || !file.starts_with("dit-") || !wire::validDitName(file.substr(4))) continue;
    if (!std::filesystem::is_regular_file(entry.path() / "manifest.json")) continue;
    inAutoreleasePool([&] {
      NSDictionary *manifest = model::readManifest(entry.path() / "manifest.json");
      NSDictionary *image = manifest[@"image"];
      if (![image isKindOfClass:[NSDictionary class]]) return;
      NSString *vae = image[@"vae"];
      if (![vae isKindOfClass:[NSString class]])
        throw std::invalid_argument((entry.path() / "manifest.json").string() + ": no image.vae");
      const std::filesystem::path vaeManifest = weights / [vae UTF8String];
      if (!std::filesystem::is_regular_file(vaeManifest))
        throw std::invalid_argument((entry.path() / "manifest.json").string() + ": its VAE decoder " +
                                    vaeManifest.string() + " is missing");
      dits.push_back({file.substr(4), entry.path(), vaeManifest.parent_path(),
                      ImageSchedule::fromManifest(entry.path().string())});
    });
  }
  if (error) throw std::invalid_argument("cannot read " + weights.string() + ": " + error.message());
  if (dits.empty())
    throw std::invalid_argument(weights.string() + " holds no image DiT (a DiT directory with an image manifest)");
  std::sort(dits.begin(), dits.end(), [](const ImageDitEntry &a, const ImageDitEntry &b) { return a.name < b.name; });
  return dits;
}

// The VAE decoder's device bytes for a canvas: its weights (the blob) and what ImageVaeDecoder allocates, at its
// constructor (per batch of tiles: residual, fp16 input, attention output, SwiGLU output, int8 input, row scales,
// Q / K / V, RoPE tables) and per decode (latents, the proj_out ring, tile records, the uint8 canvas).
uint64_t vaeBytes(const ImageDitEntry &dit, const ImageGeometry &g, int32_t batch) {
  constexpr uint64_t D = H3_IMAGE_VAE_HIDDEN, F = H3_IMAGE_VAE_FFN, H = H3_IMAGE_VAE_HEADS, HD = H3_IMAGE_VAE_HEAD_DIM;
  constexpr uint64_t NP = H3_IMAGE_VAE_PATCH_OUT, C = H3_IMAGE_VAE_LATENT, P = H3_IMAGE_VAE_PATCH;
  constexpr uint64_t R = H3_IMAGE_VAE_ROTARY, rows = H3_IMAGE_VAE_TILE_ROWS, padded = (rows + 31) / 32 * 32;
  constexpr uint64_t suffix = H3_IMAGE_VAE_REGISTERS + 1;
  std::error_code error;
  const uint64_t blob = std::filesystem::file_size(dit.vae / "image_vae_dec.bin", error);
  if (error) throw std::invalid_argument("cannot read " + (dit.vae / "image_vae_dec.bin").string());
  const uint64_t B = static_cast<uint64_t>(std::max(batch, 1)), M = B * rows;
  const uint64_t fixed = M * D * 4 + 2 * M * D * 2 + M * F * 2 + M * F + M * 4 + 3 * B * H * padded * HD * 2 +
                         2 * rows * R * 4 + 256 + 16;
  const ImageTilePlan plan = ImageTilePlan::of(g.height, g.width);
  const uint64_t ntx = static_cast<uint64_t>(plan.tilesX()), tiles = ntx * static_cast<uint64_t>(plan.tilesY());
  const uint64_t S = static_cast<uint64_t>(plan.heights[0] / P) * static_cast<uint64_t>(plan.widths[0] / P) + suffix;
  const uint64_t ring = ((ntx + B - 1) / B + 1) * B;
  const uint64_t perDecode = uint64_t(g.latentHeight) * uint64_t(g.latentWidth) * C * 4 + ring * S * NP * 4 +
                             tiles * sizeof(ImageVaeTile) + uint64_t(g.width) * uint64_t(g.height) * 3;
  return blob + fixed + perDecode;
}

double gib(uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0); }

} // namespace

ImageRuntime::ImageRuntime(metal::MetalBackend &backend, const std::filesystem::path &modelRoot)
    : backend_(backend), weights_(recordedWeights(modelRoot)), dits_(imageDits(weights_)),
      profile_(&selectImageProfile(backend.capabilities())), shared_(&device::selectProfile(backend.capabilities())),
      encoder_(backend, modelRoot / "encoder") {
  logImageProfile(*profile_, backend.capabilities());
  for (const ImageDitEntry &d : dits_)
    logLine(std::format("H3 image DiT {} steps {} VAE {}", d.name, d.schedule.steps(), d.vae.string()));
}

wire::ImageReadyEvent ImageRuntime::ready() const {
  // Text-to-image only: decodeImageFrame refuses a request with references.
  return {.maxConcurrentRequests = 1,
          .maxPromptTokens = model::TextEncoder::kMaximumPresentationTokens,
          .maxCanvasSide = static_cast<uint32_t>(kMaxImageCanvasSide),
          .maxReferences = 0,
          .maxCanvasPixels = static_cast<uint64_t>(kMaxImageCanvasPixels)};
}

std::optional<uint32_t> ImageRuntime::ditSteps(std::string_view name) const {
  for (const ImageDitEntry &d : dits_)
    if (d.name == name) return static_cast<uint32_t>(d.schedule.steps());
  return std::nullopt;
}

const ImageDitEntry &ImageRuntime::dit(std::string_view name) const {
  for (const ImageDitEntry &d : dits_)
    if (d.name == name) return d;
  throw std::invalid_argument("the image engine serves no DiT " + std::string(name));
}

std::vector<float> ImageRuntime::encode(std::span<const uint32_t> tokens) {
  if (!model::TextEncoder::visionBlocks(tokens).empty())
    throw std::invalid_argument("a text-to-image prompt holds no vision blocks");
  // The hidden states are the token ids' alone: the process has one encoder, and a request gives it nothing else.
  const auto kept =
      std::ranges::find_if(kept_, [&](const auto &entry) { return std::ranges::equal(entry.first, tokens); });
  if (kept != kept_.end()) {
    kept_.splice(kept_.begin(), kept_, kept);
    logLine(std::format("H3 image encode: {} rows, kept", tokens.size()));
    return kept->second;
  }
  const auto t0 = AwakeClock::now();
  std::vector<float> hidden = encoder_.encode(tokens);
  logLine(std::format("H3 image encode: {} rows, {:.2f}s", tokens.size(), millisecondsSince(t0) / 1e3));
  kept_.emplace_front(std::vector<uint32_t>(tokens.begin(), tokens.end()), hidden);
  if (kept_.size() > kKeptPrompts) kept_.pop_back();
  return hidden;
}

ImageRuntime::Prepared ImageRuntime::prepare(const wire::ImageRequestFrame &request, const std::vector<float> &hidden) {
  const ImageDitEntry &d = dit(request.dit);
  const ImageGeometry geometry =
      ImageGeometry::of(static_cast<int32_t>(request.width), static_cast<int32_t>(request.height));
  const auto textRows = static_cast<int32_t>(hidden.size() / kHiddenSize);
  const auto t0 = AwakeClock::now();
  Prepared p;
  p.dit = &d;
  p.inputs = ImagePrep::run(backend_, d.directory.string(), d.schedule, geometry, hidden.data(), textRows,
                            request.seed);
  p.weights = model::DitWeights::load(backend_, d.directory.string());
  p.heads = std::make_unique<ImageHeads>(ImageHeads::load(backend_, d.directory.string()));
  if (p.heads->count() < p.inputs.schedule.steps())
    throw std::invalid_argument(std::format("the DiT {} holds {} output heads for {} steps", d.name, p.heads->count(),
                                            p.inputs.schedule.steps()));
  logLine(std::format("H3 image prepare {}x{} L={} rows={} seed={} {:.2f}s", geometry.width, geometry.height, textRows,
                      p.inputs.layout.rows(), request.seed, millisecondsSince(t0) / 1e3));
  return p;
}

ImageMemoryEstimate ImageRuntime::memory(const Prepared &p) const {
  ImageMemoryEstimate m;
  const ImagePrepared &in = p.inputs;
  m.activations = ImageDit::activationBytes(in.geometry, in.layout.textRows);
  // model::WeightStream's slots: per slot tensor the largest of its streamed tensors, kStreamSlots times; the QKFIX
  // slots when the DiT has QKFIX blocks.
  std::map<int, uint64_t> slot;
  uint64_t qkfix = 0;
  for (const model::StreamedTensor &t : p.weights->streamed()) {
    const uint64_t end = t.slotOffset + t.tensor->bytes;
    if (t.slotTensor >= 0)
      slot[t.slotTensor] = std::max(slot[t.slotTensor], end);
    else
      qkfix = std::max(qkfix, end);
  }
  uint64_t perSlot = 0;
  for (const auto &entry : slot) perSlot += entry.second;
  if (!p.weights->streamed().empty())
    m.streamSlots = perSlot * device::kStreamSlots +
                    (p.weights->qkfixBlocks().empty() ? 0 : qkfix * device::kStreamQkFixSlots);
  m.ditResident = p.weights->residentBytes() + p.heads->bytes();
  m.vae = vaeBytes(*p.dit, in.geometry, shared_->vaeBatch);
  m.inUse = backend_.refreshMemoryStats().deviceCurrentAllocatedBytes;
  m.budget = backend_.capabilities().recommendedMaxWorkingSetBytes;
  return m;
}

void ImageRuntime::checkMemory(const Prepared &p) const {
  const ImageMemoryEstimate m = memory(p);
  const std::string figures =
      std::format("DiT {:.2f} GiB (in use {:.2f}, activations {:.2f}, stream slots {:.2f}), decode {:.2f} GiB "
                  "(VAE {:.2f}), working set {:.2f} GiB",
                  gib(m.ditPhase()), gib(m.inUse), gib(m.activations), gib(m.streamSlots), gib(m.decodePhase()),
                  gib(m.vae), gib(m.budget));
  logLine("H3 image memory: ", figures);
  if (!m.fits())
    throw ImageRefused("image_memory_exceeded",
                       std::format("the {}x{} image needs more GPU memory than this Mac's working set: {}",
                                   p.inputs.geometry.width, p.inputs.geometry.height, figures));
}

std::vector<float> ImageRuntime::denoise(Prepared &p, ImageEvents &events) {
  ImagePrepared &in = p.inputs;
  const int32_t steps = in.schedule.steps();
  ImageDitInputs inputs;
  inputs.textRows = in.layout.textRows;
  inputs.slots = in.layout.slots.data();
  inputs.rope = in.rope.data();
  inputs.text = in.text.data();
  std::vector<float> x = in.noise;
  std::vector<float> v(x.size());
  {
    ImageDit dit(backend_, in.geometry, inputs, std::move(p.weights), *p.heads, *profile_, *shared_);
    // the DiT holds its own copies of the text and the RoPE rows
    in.text = {};
    in.rope = {};
    for (int32_t step = 0; step < steps; ++step) {
      ForwardStats stats;
      dit.forward(step, in.adaBlocks.data() + size_t(step) * in.adaBlocksPerStep(),
                  in.adaFinal.data() + size_t(step) * in.adaFinalPerStep(), x.data(), v.data(), stats);
      if (!allFinite(v)) logWarning("H3 image non-finite velocity at step ", step);
      velocityStep(x.data(), v.data(), x.size(), in.schedule.sigmas[size_t(step)],
                   in.schedule.sigmas[size_t(step) + 1]);
      logLine(std::format("H3 step {}/{} wall {:.1f}s blocks {:.1f}s (GPU {:.1f}s) stream wait {:.2f}s "
                          "({} waits) read {:.1f} GB device_MB={:.0f}",
                          step + 1, steps, stats.wallMs / 1e3, stats.blocksSpanMs / 1e3, stats.blocksGpuMs / 1e3,
                          stats.stream.waitMs / 1e3, stats.stream.waits, stats.stream.readGb, stats.deviceMb));
      events.progress(static_cast<uint32_t>(step + 1));
      if (events.cancelled()) throw ImageCancelled{};
    }
  }
  p.heads.reset();
  in.adaBlocks = {};
  in.adaFinal = {};
  return x;
}

std::vector<uint8_t> ImageRuntime::decode(const ImageDitEntry &d, const ImageGeometry &g,
                                          const std::vector<float> &rows) {
  const std::vector<float> latents = latentsOfRows(g, rows.data());
  ImageVaeDecoder decoder(backend_, d.vae.string(), *shared_);
  std::vector<uint8_t> rgb;
  decoder.decode(latents.data(), g.latentHeight, g.latentWidth, rgb);
  const ImageVaeDecodeStats &s = decoder.lastStats();
  logLine(std::format("H3 image decode {}x{}: {} tiles in {} commands, wall {:.2f}s GPU {:.2f}s device_MB={:.0f}",
                      g.width, g.height, s.tiles, s.commands, s.wallS, s.gpuS, s.deviceMb));
  if (s.nonfinite) logWarning("H3 image decode: ", s.nonfinite, " non-finite values");
  return rgb;
}

std::vector<uint8_t> ImageRuntime::generate(const wire::ImageRequestFrame &request, ImageEvents &events) {
  try {
    const ImageDitEntry &d = dit(request.dit);
    std::vector<float> hidden;
    inAutoreleasePool([&] {
      events.start(wire::VideoPhase::Encode, 1);
      hidden = encode(request.promptTokens);
      events.complete();
    });
    if (events.cancelled()) throw ImageCancelled{};
    Prepared prepared;
    inAutoreleasePool([&] {
      events.start(wire::VideoPhase::Prepare, 1);
      prepared = prepare(request, hidden);
      hidden = {};
      checkMemory(prepared);
      events.complete();
    });
    if (events.cancelled()) throw ImageCancelled{};
    std::vector<float> rows;
    inAutoreleasePool([&] {
      events.start(wire::VideoPhase::Denoise, static_cast<uint32_t>(d.schedule.steps()));
      rows = denoise(prepared, events);
      events.complete();
    });
    if (events.cancelled()) throw ImageCancelled{};
    std::vector<uint8_t> rgb;
    inAutoreleasePool([&] {
      events.start(wire::VideoPhase::Decode, 1);
      rgb = decode(d, prepared.inputs.geometry, rows);
      events.complete();
    });
    return rgb;
  } catch (const metal::MetalBackendError &error) {
    // A command buffer or device failure leaves the GPU in doubt.
    throw ImageEngineFault(error.what());
  }
}

bool servesImage(const std::filesystem::path &modelRoot) {
  bool served = false;
  inAutoreleasePool([&] {
    NSData *data = [NSData dataWithContentsOfFile:@((modelRoot / "model.json").c_str())];
    NSDictionary *record = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    served = [record isKindOfClass:[NSDictionary class]] && [record[@"target_format"] isEqual:@"h3-image"];
  });
  return served;
}

int serve(const std::filesystem::path &metallib, int argc, char **argv) {
  if (argc != 3) throw engine::UsageError("an image model's engine takes its model directory alone");
  const std::filesystem::path modelRoot = argv[2];
  installImageStopHandlers();
  std::unique_ptr<metal::MetalBackend> backend;
  std::unique_ptr<ImageRuntime> runtime;
  using Kind = protocol::StartFailureKind;
  Kind kind = Kind::Device;
  try {
    if (metal::probeDeviceCapabilities().appleGpuFamily < 10)
      throw std::runtime_error("the image engine runs on an Apple10 GPU (M5) or later");
    kind = Kind::Internal;
    backend = std::make_unique<metal::MetalBackend>(metallib.string());
    ops::checkRegisterLayout(*backend);
    runtime = std::make_unique<ImageRuntime>(*backend, modelRoot);
  } catch (const std::exception &error) {
    // As the video engine's start: stderr, then the reason in place of ImageReady.
    writeStderrLine(std::string("error: ") + error.what());
    try {
      announceImageStartFailure(STDOUT_FILENO, kind, error.what());
    } catch (const std::exception &) {
    }
    return static_cast<int>(engine::NativeProcessExit::EngineFailure);
  }
  return serveImageStream(*runtime, STDIN_FILENO, STDOUT_FILENO);
}

} // namespace splash::video::image

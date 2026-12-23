#include "diffusion/Generator.hpp"

#include "StderrLine.hpp"
#include "diffusion/Attention.hpp"
#include "diffusion/AudioDecoder.hpp"
#include "diffusion/AudioEncoder.hpp"
#include "diffusion/Checkpoint.hpp"
#include "diffusion/Denoiser.hpp"
#include "diffusion/MediaWriter.hpp"
#include "diffusion/Operators.hpp"
#include "diffusion/PixelDecoder.hpp"
#include "diffusion/PixelEncoder.hpp"
#include "diffusion/Snapback.hpp"
#include "diffusion/SparseAttention.hpp"
#include "diffusion/TextEncoder.hpp"
#include "model/WeightSource.hpp"

#include <algorithm>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace splash::diffusion {

std::vector<Given> encodeGiven(metal::MetalBackend &backend, const std::filesystem::path &model, Request &request,
                               const Progress &progress) {
  // The released decoder's file, whichever one decodes: of the int8 files the fast
  // decoder's rounds the same encoder further, and a video from a picture encoded by
  // that was 22 dB from the seed's own, not 39. Both 16-bit files hold it in F16.
  std::unique_ptr<PixelEncoder> pixels;
  if (!request.keyframes.empty() ||
      std::ranges::any_of(request.references, [](const auto &reference) { return reference.picture.frames > 0; }))
    pixels = PixelEncoder::load(backend, model::SafetensorsCheckpoint(model / "pixels"));
  std::optional<AudioEncoder> sound;
  if (std::ranges::any_of(request.references, [](const auto &reference) { return !reference.samples.empty(); }))
    sound.emplace(model::SafetensorsCheckpoint(model / "audio"));

  // The parts of pictures and videos, and each sound.
  uint32_t done = 0, total = 0;
  for (const Request::Reference &reference : request.references)
    total += (reference.picture.frames ? pixels->parts(reference.picture) : 0) + !reference.samples.empty();
  for (const Request::Keyframe &keyframe : request.keyframes) total += pixels->parts(keyframe.picture);
  const auto finished = [&](uint32_t parts) { progress(Stage::Text, done += parts, total); };

  std::vector<Given> given;
  const auto add = [&](Request::Reference reference, std::optional<uint32_t> keyframe) {
    Latent latent{latentSize(reference), {}, {}};
    if (latent.size.frames) latent.video = pixels->encode(reference.picture, finished);
    if (latent.size.audio) {
      latent.audio = sound->encode(reference.samples);
      finished(1);
    }
    given.push_back({std::move(latent), keyframe});
  };
  if (total) finished(0);
  for (Request::Reference &reference : request.references) add(std::move(reference), {});
  for (Request::Keyframe &keyframe : request.keyframes) add({std::move(keyframe.picture), {}}, keyframe.frame);
  return given;
}

namespace {

// What the denoiser computes in, for the log. `chosen`: whether this GPU leaves a
// choice of what its blocks attend in.
std::string described(const Denoiser::Precision &precision, bool chosen) {
  const auto arithmetic = [](size_t int8, size_t all, const char *what) -> std::string {
    if (!int8) return "bf16";
    if (int8 == all) return "int8";
    return "int8 in " + std::to_string(int8) + " of " + std::to_string(all) + what + " and bf16 in the others";
  };
  return "the denoiser's attention " + arithmetic(precision.int8Attentions, precision.blocks, " blocks") +
         (chosen ? " (--attention-activations)" : ", as on every GPU without matrix units") + ", its projections " +
         arithmetic(precision.int8Projections, 4 * precision.blocks, "") +
         (precision.ane ? "; the Neural Engine multiplies its share in int8 (--disable-ane)" : "") + ".";
}

// How many of a request's steps, `sparse`, attend sparsely, where any is to.
std::string describedSteps(const std::vector<Step> &steps, size_t sparse) {
  if (std::ranges::none_of(steps, [](const Step &step) { return step.density < 1.0f; })) return "";
  if (!sparse) return std::string(" ") + SparseAttention::kDense;
  return " " + std::to_string(sparse) + " of " + std::to_string(steps.size()) + " steps attend sparsely.";
}

} // namespace

void generate(metal::MetalBackend &backend, const std::filesystem::path &model, Request request,
              const Progress &progress, const Preview::Take &preview) {
  requireTileLayout(backend);
  model::SsdReaders readers{model::kSsdReaders};
  const auto checkpoint = [&](const char *part) {
    return openCheckpoint(backend, model / part);
  };

  // They stay until the output is there.
  std::optional<Preview> previews;
  if (request.preview) previews.emplace(*checkpoint("preview"), request, preview);

  Latent latent;
  {  // The prompt's states and the denoiser are gone before the decoders come.
    const std::unique_ptr<Denoiser> denoiser =
        Denoiser::load(backend, readers, checkpoint("denoiser"), request.adapters, request.attention, request.ane);
    denoiser->requireMemory(request);  // known now, not after minutes of encoding
    const DeviceCapabilities &gpu = backend.capabilities();
    logLine("Runtime precision on GPU family ", gpu.appleGpuFamily, " with ", gpu.gpuCoreCount, " cores: ",
            described(denoiser->precision(), gpu.hasMatrixUnits()),
            describedSteps(request.steps, denoiser->sparseSteps(request)));
    const metal::MetalBuffer text = TextEncoder(backend, readers, checkpoint("text_encoder"))
                                        .encode(request.tokens, request.pictures, denoiser->textLayers(), progress);
    request.pictures.clear();  // which nothing else reads
    const std::vector<Given> given = encodeGiven(backend, model, request, progress);
    latent = denoiser->denoise(request, text, given, progress,
                               previews ? [&](std::vector<float> finished) { previews->update(std::move(finished)); }
                                        : Take{});
  }

  const bool restores = request.restored.width > 0;
  const uint32_t width = restores ? request.restored.width : request.width,
                 height = restores ? request.restored.height : request.height;
  // The CPU decodes the sound, which the file begins with, beside the first frames.
  const std::shared_future<std::unique_ptr<MediaWriter>> writer = std::async(std::launch::async, [&] {
    std::vector<float> samples;
    if (!latent.audio.empty()) samples = AudioDecoder(*checkpoint("audio")).decode(latent.audio);
    return MediaWriter::create(request.output, width, height, {samples, kSoundRate});
  });
  PixelDecoder::load(backend, readers, std::make_shared<const model::SafetensorsCheckpoint>(request.pixels))
      ->decode({latent.video, latent.size.frames, latent.size.height, latent.size.width}, progress,
               [&](std::span<const float> frame) {
                 const std::vector<uint8_t> pixels = frameBytes(frame, uint64_t{request.width} * request.height);
                 writer.get()->add(restores ? snapBack(pixels, request.width, request.height, request.restored)
                                            : pixels);
               });
  progress(Stage::Write, 0, 1);
  writer.get()->finish();
  // The last word that may stop the request, whose file has no name yet.
  progress(Stage::Write, 1, 1);
  writer.get()->publish();
}

} // namespace splash::diffusion

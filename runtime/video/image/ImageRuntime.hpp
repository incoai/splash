#pragma once

// The engine process of an image model: `serve-native MODEL_DIRECTORY` of an assembly whose record names an h3-image
// model (servesImage). It speaks the image stream on stdin and stdout (video/protocol/ImageProtocol.hpp): it
// announces ImageReady, then takes ImageRequests one at a time, and Cancels; every other client frame ends the stream.
//
// A text-to-image request runs four stages on the GPU of this process, each announced by VideoProgress as it starts
// and as it completes:
//   Encode    the text encoder (video/model/TextEncoder.hpp) on the prompt tokens: hidden_states[50], f32 [L][5120];
//             the encoder streams its weights a layer at a time and holds none once the call returns. The hidden
//             states of the last kKeptPrompts prompts are kept: another request of one of them skips the encode
//   Prepare   ImagePrep::run (refined text, RoPE, adaLN rows of every step, the seed's noise), the DiT's weights
//             (model::DitWeights::load) and output heads (ImageHeads::load), then the memory check: the activation
//             plan, the weight stream's slots and the VAE decoder's working set against the device's recommended
//             working set; a request that does not fit is refused (ImageRefused) once the DiT's resident weights
//             and the heads are loaded, before the DiT's activations, the stream slots or the VAE decoder are allocated
//   Denoise   ImageDit, one forward per step with head i at step i and the velocity Euler update (velocityStep), a
//             progress event per step
//   Decode    ImageVaeDecoder on the final latents: uint8 RGB of the canvas, the request's ImageOutput
// A Cancel stops the request at the next stage boundary or denoising step: the DiT forward and the VAE decode each run
// as one call, so a Cancel waits for the one in flight. A request with references (editing) is refused: the engine
// announces maxReferences 0, and decodeImageFrame refuses a reference count other than 0.
//
// The serve loop (ImageServer.mm) runs any ImageStages, so its protocol behaviour is tested without a GPU
// (dev/tests/engine/image_server_test.mm); ImageRuntime is the model's.
#include "metal/MetalBackend.hpp"
#include "video/image/ImageGeometry.hpp"
#include "video/image/ImageHeads.hpp"
#include "video/image/ImagePrep.hpp"
#include "video/image/ImageProfile.hpp"
#include "video/image/ImageSchedule.hpp"
#include "video/model/DitWeights.hpp"
#include "video/model/TextEncoder.hpp"
#include "video/protocol/ImageProtocol.hpp"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::video::image {

// Runs body in an autorelease pool and rethrows its exception once the pool is popped: an exception that leaves an
// @autoreleasepool block skips the pop.
template <class Body> void inAutoreleasePool(Body &&body) {
  std::exception_ptr failure;
  @autoreleasepool {
    try {
      body();
    } catch (...) {
      failure = std::current_exception();
    }
  }
  if (failure) std::rethrow_exception(failure);
}

// A request stopped by its Cancel.
struct ImageCancelled final {};

// A request the engine refuses with an error code of its own (a request error): the memory check's refusal.
class ImageRefused final : public std::runtime_error {
public:
  ImageRefused(std::string code, const std::string &message) : std::runtime_error(message), code_(std::move(code)) {}
  [[nodiscard]] const std::string &code() const { return code_; }

private:
  std::string code_;
};

// A failure that leaves the GPU in doubt (a Metal command or device failure): the engine reports it and exits.
class ImageEngineFault final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// What a request's client hears while its stages run: each phase as it starts (step 0 of `steps`) and as it
// completes (its last step), and the steps in between.
class ImageEvents {
public:
  virtual ~ImageEvents() = default;
  virtual void start(wire::VideoPhase phase, uint32_t steps) = 0;
  virtual void progress(uint32_t step) = 0;
  virtual void complete() = 0;
  [[nodiscard]] virtual bool cancelled() const = 0;
};

// What the serve loop runs a request on.
class ImageStages {
public:
  virtual ~ImageStages() = default;
  // The bounds the engine announces, which checkImageRequest applies.
  [[nodiscard]] virtual wire::ImageReadyEvent ready() const = 0;
  // The denoising steps of the DiT of that name, or nothing for a DiT the engine does not serve.
  [[nodiscard]] virtual std::optional<uint32_t> ditSteps(std::string_view dit) const = 0;
  // The image of an admitted request, uint8 RGB [height][width][3] of its canvas. Throws ImageCancelled once
  // events.cancelled(), ImageRefused for a refusal of its own code, std::invalid_argument for a request it cannot
  // render (invalid_image_request), ImageEngineFault for a GPU in doubt, any other std::exception for a failure
  // (image_engine_failed).
  [[nodiscard]] virtual std::vector<uint8_t> generate(const wire::ImageRequestFrame &request, ImageEvents &events) = 0;
};

// The serve loop (ImageServer.mm): announces stages.ready() on `output`, then reads client frames from `input` until
// it ends, a stop signal or a protocol-fatal frame, and runs one request at a time on a worker thread. The process's
// exit status (engine::NativeProcessExit). An ImageEngineFault ends the process (EX_SOFTWARE) after its Error.
[[nodiscard]] int serveImageStream(ImageStages &stages, int input, int output);
// SIGTERM, SIGINT and SIGHUP stop the loop at its next read; SIGPIPE is ignored.
void installImageStopHandlers();
// A start that failed, in place of ImageReady.
void announceImageStartFailure(int output, protocol::StartFailureKind kind, const std::string &message);

// A DiT of the assembly: weights/dit-<name>/ whose manifest.json has an image entry.
struct ImageDitEntry {
  std::string name;
  std::filesystem::path directory;  // weights/dit-<name>
  std::filesystem::path vae;        // the VAE decoder's directory: the manifest's image.vae's, under weights/
  ImageSchedule schedule;
};

// The memory check's figures, bytes.
struct ImageMemoryEstimate {
  uint64_t activations = 0;  // the DiT's activation plan (ImageDit::activationBytes)
  uint64_t streamSlots = 0;  // the weight stream's slots and QKFIX slots, as model::WeightStream allocates them
  uint64_t ditResident = 0;  // the DiT's resident weights and the heads, already allocated
  uint64_t vae = 0;          // the VAE decoder's weights and working set (an estimate)
  uint64_t inUse = 0;        // the device's allocation at the check
  uint64_t budget = 0;       // the device's recommended working set
  [[nodiscard]] uint64_t ditPhase() const { return inUse + activations + streamSlots; }
  [[nodiscard]] uint64_t decodePhase() const {
    return (inUse > ditResident ? inUse - ditResident : 0) + vae;
  }
  [[nodiscard]] bool fits() const { return ditPhase() <= budget && decodePhase() <= budget; }
};

class ImageRuntime final : public ImageStages {
public:
  // The model of the assembly at modelRoot: its record (model.json, target format h3-image, an image entry with
  // variants), each weights/dit-*/ with an image manifest entry (its schedule, its VAE directory), and the text
  // encoder of encoder/; the image row and the video row of the backend's device (selectImageProfile,
  // device::selectProfile), the image row logged. Loads no weight. Throws
  // std::invalid_argument for an assembly it cannot serve.
  ImageRuntime(metal::MetalBackend &backend, const std::filesystem::path &modelRoot);
  ImageRuntime(const ImageRuntime &) = delete;
  ImageRuntime &operator=(const ImageRuntime &) = delete;

  [[nodiscard]] wire::ImageReadyEvent ready() const override;
  [[nodiscard]] std::optional<uint32_t> ditSteps(std::string_view dit) const override;
  [[nodiscard]] std::vector<uint8_t> generate(const wire::ImageRequestFrame &request, ImageEvents &events) override;

  // The stages one at a time, as generate runs them:
  // hidden_states[50] of the prompt, f32 [tokens][5120].
  [[nodiscard]] std::vector<float> encode(std::span<const uint32_t> tokens);
  // The prompts whose hidden states encode keeps, the least recently used going first: a prompt's other seeds and
  // sizes take them with no weight read and no GPU work (a 29-token prompt's are 0.6 MB, a 4,096-token one's 84 MB).
  static constexpr size_t kKeptPrompts = 8;
  // A request's DiT inputs, weights and heads.
  struct Prepared {
    const ImageDitEntry *dit = nullptr;
    ImagePrepared inputs;
    std::unique_ptr<model::DitWeights> weights;
    std::unique_ptr<ImageHeads> heads;
  };
  // Prepare of a text-to-image request on its hidden states; steps 0 or the DiT's.
  [[nodiscard]] Prepared prepare(const wire::ImageRequestFrame &request, const std::vector<float> &hidden);
  // The memory check of prepared inputs; throws ImageRefused ("image_memory_exceeded") when they do not fit.
  [[nodiscard]] ImageMemoryEstimate memory(const Prepared &prepared) const;
  void checkMemory(const Prepared &prepared) const;
  // The final latents of prepared inputs, the target rows fp32 [targetRows][96]; events.progress(i + 1) after step i.
  // The DiT, its weights and its heads are freed when it returns.
  [[nodiscard]] std::vector<float> denoise(Prepared &prepared, ImageEvents &events);
  // uint8 RGB [height][width][3] of the final latents' rows.
  [[nodiscard]] std::vector<uint8_t> decode(const ImageDitEntry &dit, const ImageGeometry &geometry,
                                            const std::vector<float> &rows);

  [[nodiscard]] const ImageDitEntry &dit(std::string_view name) const;
  [[nodiscard]] const ImageProfile &profile() const { return *profile_; }
  [[nodiscard]] const device::Profile &shared() const { return *shared_; }

private:
  metal::MetalBackend &backend_;
  std::filesystem::path weights_;
  std::vector<ImageDitEntry> dits_;
  const ImageProfile *profile_ = nullptr;
  const device::Profile *shared_ = nullptr;
  model::TextEncoder encoder_;
  // Token ids and their hidden states, the most recently used first (encode).
  std::list<std::pair<std::vector<uint32_t>, std::vector<float>>> kept_;
};

// Whether the assembly at modelRoot holds an image model: its model.json's target_format is h3-image.
[[nodiscard]] bool servesImage(const std::filesystem::path &modelRoot);

// The engine process on an Apple10 GPU (M5) or later, after the register-layout check, of the image model at
// argv[2]: serves until the client ends the stream or a stop signal. A start that fails sends StartFailed. The
// process's exit status (engine::NativeProcessExit).
[[nodiscard]] int serve(const std::filesystem::path &metallib, int argc, char **argv);

} // namespace splash::video::image

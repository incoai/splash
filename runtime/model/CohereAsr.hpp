#pragma once

// Cohere Transcribe 2 (CohereLabs/cohere-transcribe-2.0 and its Nano sibling):
// a FastConformer encoder feeding a Transformer decoder with a fixed prompt
// (language and transcript mode) and greedy decoding. The model is loaded
// from a prepared model root (config.json, target/*.safetensors and
// tokenizer/tokenizer.json) and runs on Metal through MetalBackend. Its
// configuration is validated by the same rules as every upstream model
// (ModelDescriptor.mm), and the runtime loads the tensors that check lists.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#ifdef __OBJC__
@class NSDictionary;
#endif

namespace splash::model {

struct CohereAsrConfig final {
  // Encoder (FastConformer).
  uint32_t encoderLayers = 0;
  uint32_t encoderHidden = 0;
  uint32_t encoderHeads = 0;
  uint32_t encoderHeadDim = 0;
  uint32_t encoderIntermediate = 0;
  uint32_t convKernel = 0;
  uint32_t subsamplingFactor = 0;
  uint32_t subsamplingChannels = 0;
  uint32_t subsamplingKernel = 0;
  uint32_t subsamplingStride = 0;
  uint32_t melBins = 0;
  float encoderRmsNormEps = 0.0F;
  float residualScale = 0.0F;
  double encoderRopeTheta = 0.0;
  // Decoder (Transformer).
  uint32_t decoderLayers = 0;
  uint32_t decoderHidden = 0;
  uint32_t decoderHeads = 0;
  uint32_t decoderKvHeads = 0;
  uint32_t decoderHeadDim = 0;
  uint32_t decoderIntermediate = 0;
  uint32_t decoderMaxPositions = 0;
  uint32_t vocabSize = 0;
  uint32_t padTokenId = 0;
  uint32_t eosTokenId = 0;
  uint32_t decoderStartTokenId = 0;
  float decoderRmsNormEps = 0.0F;
  double decoderRopeTheta = 0.0;
  // Alignment heads.
  uint32_t alignmentWordTimestampLayer = 0;
  uint32_t alignmentWordBoundaryLayer = 0;
  uint32_t alignmentVocabularySize = 0;
  uint32_t alignmentHidden = 0;
  uint32_t alignmentKernel = 0;
  std::vector<uint32_t> alignmentDilations;
  // Third-party MLX affine checkpoints hold the model under MLX's module
  // names with linear and embedding weights quantized in groups of
  // `quantizationGroupSize` to `quantizationBits` bits; zero bits selects
  // the release BF16 checkpoint layout.
  bool mlxLayout = false;
  uint32_t quantizationBits = 0;
  uint32_t quantizationGroupSize = 0;
};

// One source tensor the runtime reads from the checkpoint, its shape in
// checkpoint order and its stored type (BF16, F32 or U32 for MLX affine
// quantization codes).
struct CohereAsrTensorSpec final {
  std::string name;
  std::vector<uint64_t> shape;
  const char *dtype;
};

// How the prepared root's layout is validated: the config.json, its encoder,
// decoder and alignment heads, and the tensor list from its checkpoint.
#ifdef __OBJC__
[[nodiscard]] CohereAsrConfig cohereAsrConfigFromDictionary(NSDictionary *config);
#endif
[[nodiscard]] std::vector<CohereAsrTensorSpec> cohereAsrTensorSpecs(const CohereAsrConfig &config);
// The family name the engine reports for these configurations.
inline constexpr std::string_view kCohereAsrFamily = "Cohere-Transcribe-2.0";

class CohereAsr final {
public:
  struct Options final {
    // One of the 14 language codes, or empty to detect the language.
    std::string language;
    // "verbatim" (default) or "clean".
    std::string transcriptMode{"verbatim"};
    // Zero uses the model's generation limit (512 positions including the
    // prompt).
    uint32_t maxNewTokens = 0;
    // Whether to run the alignment heads (word timestamp head and word
    // boundary head) and return their logits.
    bool alignment = false;
    // False runs the encoder (through the deeper alignment layer when
    // alignment is requested) and alignment heads alone, for forced
    // alignment of a given transcript.
    bool decode = true;
  };

  // Logits of the word timestamp head (log-softmax over 14965 classes per
  // encoder frame) and the word boundary head (raw logits per spectrogram
  // frame), float32 in row-major order.
  struct Alignment final {
    uint32_t frames = 0;
    uint32_t classes = 0;
    uint32_t boundaryFrames = 0;
    std::vector<float> logProbs;
    std::vector<float> boundaryLogits;
  };

  struct Result final {
    std::string text;
    std::vector<uint32_t> tokens;
    std::optional<Alignment> alignment;
  };

  // Loads config.json, target/*.safetensors and tokenizer/tokenizer.json
  // from modelRoot; throws std::exception naming what is missing or
  // unsupported.
  explicit CohereAsr(const std::filesystem::path &modelRoot,
                     const std::filesystem::path &metallibPath);
  ~CohereAsr();
  CohereAsr(const CohereAsr &) = delete;
  CohereAsr &operator=(const CohereAsr &) = delete;

  [[nodiscard]] const CohereAsrConfig &config() const noexcept;

  // Transcribes one 16 kHz mono float32 chunk of at most 35 seconds.
  [[nodiscard]] Result transcribe(std::span<const float> samples,
                                  const Options &options);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model

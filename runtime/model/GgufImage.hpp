#pragma once

// Plans the images (model/GgufImageLayout.hpp) of a target read straight from a GGUF, from its metadata alone.

#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "Bfloat16.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/OqhImage.hpp"
#include "model/QwenHybridLayout.hpp"

namespace splash::model::gguf {

[[nodiscard]] constexpr uint64_t tiledRows(uint64_t rows) noexcept {
  return (rows + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
}

// The order of a tensor's rows in the image: from `from` on, tiled value heads grouped by key head; or `reversed`; or,
// in heads of pairedHeadRows, adjacent RoPE pairs made half-split.
struct RowOrder {
  uint64_t from = UINT64_MAX; // rows as stored
  uint32_t headRows = 0;
  uint32_t keyHeads = 0;
  uint32_t valueHeadsPerKey = 0;
  bool reversed = false;
  uint32_t pairedHeadRows = 0;

  [[nodiscard]] constexpr bool asStored() const noexcept {
    return from == UINT64_MAX && !reversed && !pairedHeadRows;
  }
};

// Rows (compressed-tensors) packs codes along the columns, stored 2^(b-1) above signed values; Gptq does so transposed,
// v1 with each zero point one below; Awq packs along the rows in AWQ's own order.
enum class IntegerLayout : uint8_t { Rows, Gptq, Awq };

// A group of zero is one group per row; a named module overrides the checkpoint's defaults.
struct IntegerScheme {
  IntegerLayout layout;
  uint32_t bits;
  uint32_t group;
  bool zeroPoints;
  std::string module{};
  bool symmetric = false;  // GPTQ may store zeros even with a fixed midpoint.
};

// A quantized safetensors tensor's parts.
struct SafetensorsSource {
  const SourceTensor *codes = nullptr, *scales = nullptr, *biases = nullptr;
  const SourceTensor *zeros = nullptr, *groups = nullptr;
  const SourceTensor *offsets = nullptr;
  IntegerLayout layout = IntegerLayout::Rows;
  uint64_t group = 0;
  // F16 scales and biases, which the reader rounds to bf16, so the rows take no stored planes.
  bool scalesFloat16 = false;
};
[[nodiscard]] constexpr bool safetensorsFormat(uint32_t format) {
  return quant_loader_format(format) || format == GGUF_FMT_MXFP4;
}

// The tensor scale g of an nvfp4 or fp8 tensor's rows, a value every rowsPerValue rows; 1 where that is 0. With
// `blocks`, the values are a grid of that many columns, one per native block.
struct TensorScale {
  const WeightSource *file = nullptr;
  uint64_t offset = 0, bytes = 0;
  uint64_t rowsPerValue = 0;
  bool bfloat16 = false, reciprocal = false;
  float divisor = 1.0F;
  uint64_t blocks = 0;
  std::optional<float> value{};

  // `bits` are an F32's, or a BF16's in the low 16.
  [[nodiscard]] float g(uint32_t bits) const noexcept {
    const float quotient = (bfloat16 ? widenBfloat16(uint16_t(bits)) : std::bit_cast<float>(bits)) / divisor;
    return reciprocal ? 1.0F / quotient : quotient;
  }
};

// What a tensor's rows are made from: its rows as stored; the parts in `safetensors` (Safetensors, Integer,
// Fractional); or the file's rows of another type.
enum class RowOrigin : uint8_t { Stored, Safetensors, Integer, Fractional, GgufNvfp4, QuantizedFloat16, ScaledFloat8 };

// Rows of one source tensor in image order. An image row is window `window` of `windows` equal windows of a source row.
struct TensorRows {
  std::string name;
  uint32_t type = 0;   // ggml type, or a loader's (metal/abi/QuantFormat.h)
  uint64_t offset = 0; // in the file's tensor data
  uint64_t rows = 0;
  uint64_t rowBytes = 0;
  RowOrder order{};
  const WeightSource *file = nullptr;
  SafetensorsSource safetensors{};
  RowOrigin origin = RowOrigin::Stored;
  TensorScale scale{};
  uint32_t fileType = 0;     // ggml type of the values QuantizedFloat16 reads
  uint64_t fileRowBytes = 0; // where the rows are built from the file's rows of another type
  uint64_t first = 0;        // the source row of image row 0
  uint32_t windows = 1;
  uint32_t window = 0;

  [[nodiscard]] uint64_t imageRowBytes() const noexcept { return rowBytes / windows; }
};

struct Fill {
  uint64_t offset = 0;
  std::vector<uint8_t> bytes;
};
// Each rounded once to F32: Decay is -exp(A_log), CenteredNorm 1 + w, ScaledNorm w * factor, Logistic
// offset + factor / (1 + exp(-x)). TransposeToFloat32 takes every row in one step.
enum class Conversion : uint8_t {
  None,
  NarrowToBfloat16,
  WidenToFloat32,
  Decay,
  DequantizeToFloat32,
  CenteredNorm,
  ScaledNorm,
  Logistic,
  TransposeToFloat32,
  DequantizeToBfloat16,
  RoundToBfloat16
};
struct Copy {
  uint64_t destination = 0;
  TensorRows source;
  Conversion conversion = Conversion::None;
  double factor = 1.0, offset = 0.0;
};
// The sources' rows in order, then zero rows up to `rows`.
struct Repack {
  uint32_t format = 0; // GGUF_FMT_*
  uint64_t rows = 0;
  uint64_t columns = 0;
  uint64_t plane0 = 0, plane1 = 0, meta = 0; // image offsets; plane1 when the format has one
  std::vector<TensorRows> sources;
  // The offset of the norms of split planes (GGUF_FMT_SPLIT), which fill plane0's section; 0 for whole ones.
  uint64_t norms = 0;
  // Q4_K planes as GGUF_FMT_Q4K_UNIFORM's.
  bool uniform = false;
  [[nodiscard]] uint32_t planes() const noexcept {
    return uniform ? GGUF_FMT_Q4K_UNIFORM : norms ? format | GGUF_FMT_SPLIT : format;
  }
};
// Repacks of no image section, whose rows the store reads an expert at a time.
struct StreamedExperts {
  std::array<Repack, 3> projections; // gate, of no rows where the experts have none, up, down
  // oQh has no GGUF repack. Gate and up are slices of one source.
  std::array<OqhSection, 3> trellis{};
};
// Where a table's rows are in its GGUF, for reading them from the file instead of loading the image.
struct StreamedRows final {
  std::string tensor;
  uint32_t file = 0;   // the part of a split GGUF that holds it
  uint64_t offset = 0; // of row 0, from the start of that file
  uint64_t rows = 0;
  uint32_t rowBytes = 0;
  uint32_t format = 0; // its GGUF_FMT_*
  uint64_t columns = 0;
};
struct Image {
  std::string name;
  std::string magic;
  uint32_t layer = 0;
  uint32_t type = 0;
  uint64_t bytes = 0;
  std::vector<Fill> fills;
  std::vector<Copy> copies;
  std::vector<Repack> repacks;
  std::vector<OqhSection> trellis;
  std::optional<StreamedExperts> experts;
  // Its bytes with its routed experts, streamed or not, so that the persistent cache's namespace does not depend on
  // --expert-memory.
  uint64_t residentBytes = 0;
  // A table's rows, when they stream: then the image does not load.
  std::optional<StreamedRows> streamedRows;
};

// How BF16 and F16 projections load (--weights): as the Q8_0 of their values (auto), or as stored (original).
enum class Float16Weights : uint8_t { Q8_0, Published };

// The predicates read a tensor's values to tell whether the format holds them all; without them none counts as exact.
struct PlanOptions {
  bool streamExperts = false;
  bool streamTable = false;
  Float16Weights weights = Float16Weights::Published;
  std::function<bool(const WeightSource &file, uint64_t offset, uint64_t values, uint32_t type)> exactlyMxfp8{};
  std::function<bool(const WeightSource &file, uint64_t offset, uint64_t values)> exactlyBfloat16{};
  std::span<const IntegerScheme> integerSchemes{}; // sorted by module, empty names first (checkpoint defaults)
  // Whether the images' Q4_K tensors seem to hold only uniform blocks, by reading a few; `uniformQ4K` plans them so.
  std::function<bool(std::span<const Image> images)> seemUniformQ4K{};
  bool uniformQ4K = false;
};

// `plan`(options)'s images, with uniform Q4_K planes where all their Q4_K tensors take them.
template <class Plan> [[nodiscard]] std::vector<Image> planUniformQ4K(PlanOptions options, const Plan &plan) {
  std::vector<Image> images = plan(options);
  if (!options.seemUniformQ4K || !options.seemUniformQ4K(images)) return images;
  options.uniformQ4K = true;
  return plan(options);
}

// The projection kernels read planes, a float kernel rows.
enum class WeightReader : uint8_t { Planes, FloatKernel };

enum class WeightForm : uint8_t { Stored, Mxfp8, Q8_0, Bfloat16 };

// The form a weight loads in, for both planners: the exact forms lose nothing, so they hold under either `weights`.
[[nodiscard]] WeightForm weightForm(uint32_t type, WeightReader reader, Float16Weights weights, bool exactMxfp8,
                                    bool exactBfloat16) noexcept;

// The planes of `stored`'s BF16 or F16 values, in the form weightForm gives them.
[[nodiscard]] TensorRows float16Planes(TensorRows stored, uint64_t columns, bool experts, const PlanOptions &options);

// The type of the rows a float kernel reads of a weight, by weightForm.
[[nodiscard]] uint32_t floatKernelType(uint32_t type, const PlanOptions &options, const WeightSource &file,
                                       uint64_t offset, uint64_t values);

// An E8M0 exponent then 32 E4M3 bytes; false, `block` unspecified, when a value is not exact in it.
[[nodiscard]] bool mxfp8Block(std::span<const float, 32> values, std::span<uint8_t, 33> block) noexcept;

// In layer order, of the layers that have routed experts.
[[nodiscard]] std::vector<StreamedExperts> streamedExperts(std::span<const Image> layers);
// None for a table whose rows stream.
[[nodiscard]] uint64_t loadedBytes(const Image &image);
// Each tensor and the format it loads in, one sorted line each, which keeps persistent caches of other formats apart.
[[nodiscard]] std::string imageFormats(const Image &image);
// Splits the planes of a head image's last repack, the head, where its codes are 8-bit integers.
void splitHead(Image &image);

// The bytes of a target's first `weightImages` images by --weights, and whether any tensor's format differs.
struct WeightModes final {
  uint64_t originalBytes = 0, autoBytes = 0;
  bool differ = false;
};
template <class Images> [[nodiscard]] WeightModes weightModes(const Images &images, size_t weightImages) {
  WeightModes modes;
  const auto planned = [&](Float16Weights weights, uint64_t &bytes) {
    std::vector<std::string> formats;
    const std::vector<Image> plan = images(PlanOptions{.weights = weights});
    for (size_t index = 0; index < plan.size(); ++index) {
      formats.push_back(imageFormats(plan[index]));
      if (index < weightImages) bytes += plan[index].bytes;
    }
    return formats;
  };
  modes.differ =
      planned(Float16Weights::Q8_0, modes.autoBytes) != planned(Float16Weights::Published, modes.originalBytes);
  return modes;
}

// F32 or BF16 `loaded` values of F32, BF16 or F16 ones; narrowing throws for a value that BF16 does not hold.
[[nodiscard]] constexpr Conversion valueConversion(uint32_t stored, uint32_t loaded) noexcept {
  return stored == loaded        ? Conversion::None
         : loaded == ggml::kBF16 ? Conversion::NarrowToBfloat16
                                 : Conversion::WidenToFloat32;
}
[[nodiscard]] uint64_t convertedBytes(const TensorRows &source, Conversion conversion, uint64_t sourceBytes);
// The values of each row of a copy decoded to F32; throws for rows that are not whole native blocks.
[[nodiscard]] uint64_t decodedColumns(const TensorRows &rows);

// Beside the layers' 0 and 1 (GDN and full attention) and the head's 2.
inline constexpr uint32_t kTableImageType = 3;

// Lays out one image: its header block, then 16 KiB-aligned sections.
class ImageBuilder {
public:
  ImageBuilder(std::string name, uint32_t layer, uint32_t type, bool streamExperts = false, bool uniformQ4K = false);

  // A section of `bytes` bytes after the last one; returns its offset.
  [[nodiscard]] uint64_t section(uint64_t bytes);
  void copy(TensorRows source, Conversion conversion = Conversion::None, double factor = 1.0);
  // One section of the copies' values back to back; it sets their destinations.
  void gather(std::vector<Copy> copies);
  // Copies to `destination`, inside a section already laid out.
  void copyAt(uint64_t destination, TensorRows source, Conversion conversion, double factor = 1.0);
  // A section of F32 values that no tensor holds.
  void values(std::span<const float> given);
  void descriptor(uint32_t type, uint64_t rows, uint64_t columns, const QuantFormat &format,
                  const GgufPlaneBytes &bytes, const std::string &name);
  // The caller adds the sources before repack() takes it.
  [[nodiscard]] Repack planes(uint32_t format, uint64_t rows, uint64_t columns, const std::string &name);
  void repack(Repack repack);
  // One tensor of the image for each run of `parts` of one type, as a projection's segments each hold one format.
  void gatheredPlanes(std::vector<TensorRows> parts, uint64_t columns);
  void trellis(const std::string &name, const OqhProjection &source, uint32_t first, uint32_t rows,
               bool routed = false);
  // Gate, up and down in this order, each of experts * N rows, an empty one for experts without a gate; a repack of no
  // image section when experts stream.
  [[nodiscard]] Repack expertPlanes(uint32_t format, uint64_t rows, uint64_t columns, const std::string &name);
  void expertRepack(Repack repack);
  // A section of F32 [3][experts], the scales of the experts' gate, up and down products.
  using ExpertScales = std::variant<TensorRows, std::vector<float>>;
  void expertScales(uint64_t experts, const std::array<ExpertScales, 3> &scales);
  [[nodiscard]] Image finish();

private:
  Image image_;
  // The end of the last section, and where it would end with the routed experts in the image.
  uint64_t cursor_ = 0, residentCursor_ = 0;
  bool streamExperts_ = false, uniformQ4K_ = false;
  uint32_t expertProjections_ = 0;
};

// Its layers', head's, embedding's, then its family's tables'. The GgufError names every mismatch or missing tensor.
[[nodiscard]] std::vector<Image> planImages(const GgufFile &file, std::string_view architecture,
                                            const QwenTargetDimensions &geometry, PlanOptions options = {});

// Collects every mismatch of a GGUF's metadata, which finish() throws; another architecture throws at once.
class MetadataCheck final {
public:
  MetadataCheck(const GgufFile &file, std::string_view architecture);
  void expect(std::string_view key, uint64_t value);
  void expectFloat(std::string_view key, double value);
  void expectArray(std::string_view key, const std::function<bool(std::span<const double>)> &matches);
  void mismatch(const std::string &text);
  void finish() const;

private:
  const GgufFile &file_;
  std::string prefix_;
  std::string mismatched_;
};

// One tensor of an image: FloatTensor and SmallProjection run unquantized, the latter padded to a whole tile; Ones are
// the weights of a norm without weights; Values load as F32, ExactBfloat16 as BF16, which must hold them; FloatRows and
// Bfloat16Rows hold any type's rows as F32 or BF16; DraftExperts are RoutedExperts whose 16-bit rows load as Q8_0;
// `gathered` takes rows of other tensors instead.
struct Section final {
  enum class Kind : uint8_t {
    Norm, Values, ExactBfloat16, Quantized, FloatTensor, SmallProjection, Router, RoutedExperts, Ones, DraftExperts,
    FloatRows, Bfloat16Rows, Embedding
  };
  // Of values, column window `window` of `windows` equal ones.
  struct Rows final {
    std::string tensor;
    uint64_t first = 0;
    uint64_t count = 0;
    RowOrder order{};
    uint32_t windows = 1, window = 0;
  };
  Kind kind;
  std::string name;
  uint64_t rows = 0;
  uint64_t columns = 0;
  std::vector<Rows> gathered{};
  // A FloatTensor whose BF16 rows widen to F32, as the gates' kernels take one format a call.
  bool widened = false;
  RowOrder order{};
  double factor = 1.0;
};

// For a family that lists its images' tensors and checks the metadata itself. `readApart` are tensors that it reads
// without an image.
[[nodiscard]] std::vector<Image> planTargetImages(const GgufFile &file, const QwenTargetDimensions &geometry,
                                                  uint32_t layerImages, PlanOptions options,
                                                  const std::function<std::vector<Section>(uint32_t)> &layer,
                                                  const std::vector<Section> &head,
                                                  const std::vector<std::string> &readApart = {});

// An image apart from the target's, such as a draft's, with the layer and type of its record.
struct SectionImage final {
  std::string name;
  uint32_t layer = 0;
  uint32_t type = 0;
  std::vector<Section> sections;
};

// The GGUF may hold tensors that `images` do not read. `what` names the images in a refusal.
[[nodiscard]] std::vector<Image> planSectionImages(const GgufFile &file, const QwenTargetDimensions &geometry,
                                                   PlanOptions options, std::string_view what,
                                                   const std::vector<SectionImage> &images);

// Where the GGUF holds the rows of table `name`; throws GgufError for a tensor its image would not copy as stored.
[[nodiscard]] StreamedRows tableRows(const GgufFile &file, const std::string &name, uint64_t columns);

} // namespace splash::model::gguf

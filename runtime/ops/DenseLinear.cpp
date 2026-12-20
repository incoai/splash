#include "DenseLinear.hpp"

#include "metal/abi/DenseLinear.h"
#include "metal/abi/Gguf.h"
#include "ops/BufferExtent.hpp"
#include "ops/Linear.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops {
namespace {

// A tile of rows x columns outputs on `simdgroups` simdgroups over static
// 128-wide input chunks, the kernel `name` and its epilogues'
// (kernels/shared/dense_linear.metal).
struct DenseTile final {
  uint32_t rows, columns, simdgroups;
  const char *name;
};
constexpr DenseTile kEight{64, 64, 8, "dense_linear_m64n64s8"};
constexpr DenseTile kSquare{64, 64, 4, "dense_linear_m64n64s4"};
constexpr DenseTile kWide{64, 128, 4, "dense_linear_m64n128s4"};
constexpr uint32_t kRowTile = 64;

// The rule, its thresholds the device's DenseTileCalibration: a projection of
// many inputs whose grid gives each core enough 64 x 64 output tiles runs
// 64 x 128 tiles, which read each input row once for 128 outputs, the traffic
// a long sum is bound by; one of a single row tile, which reads each weight
// once, or of few tiles per core runs 64 x 64 tiles on eight simdgroups,
// keeping the most simdgroups in flight; the rest run them on four. Each
// device class's thresholds are measured (KernelCalibration.hpp).
const DenseTile &tileOf(const KernelCalibration &calibration, uint32_t rows, uint32_t outputs,
                        uint32_t inputs) noexcept {
  const DenseTileCalibration &d = calibration.denseTile;
  // The grid's half 64 x 64 tiles, against a threshold's per core.
  const uint64_t halves = 2 * uint64_t{(rows + kRowTile - 1) / kRowTile} * (outputs / 64);
  const auto atLeast = [&](uint32_t perCore) { return halves >= uint64_t{perCore} * calibration.cores; };
  if (inputs >= d.wideInputs && atLeast(d.wideFromHalves)) return kWide;
  return rows <= kRowTile || !atLeast(d.eightBelowHalves) ? kEight : kSquare;
}

const char *epilogueSuffix(DenseEpilogue epilogue) noexcept {
  switch (epilogue) {
  case DenseEpilogue::None:
    return "";
  case DenseEpilogue::GeluTanh:
    return "_gelu_tanh";
  case DenseEpilogue::GeluErf:
    return "_gelu_erf";
  case DenseEpilogue::Residual:
    return "_residual";
  case DenseEpilogue::ScaledResidual:
    return "_scaled_residual";
  case DenseEpilogue::Fp32:
    return "_f32";
  }
  return "";
}

} // namespace

DenseLinear::DenseLinear(const DeviceCapabilities &device) noexcept : calibration_(KernelCalibration::of(device)) {}

// A quantized projection runs the bf16 GGUF prefill tile at every row count,
// not the int8 one a text model's Q8_0 prefill takes past 64 rows: rounding a
// tower's inputs to int8 per 64 of them moved Inkling 2's embeddings 3.6-12%
// relative RMS from its BF16-rounded tower (a token at cosine 0.91, 640 x 960
// images and larger, a 20-core M5 Pro), where its Q8_0 values themselves move
// them 1.2-2.3%, as BF16 rounding does.
std::string DenseLinear::kernel(uint32_t rows, uint32_t outputSize, uint32_t inputSize, DenseEpilogue epilogue,
                                uint32_t format) const {
  if (format == QuantizedSegment::kFloat32)
    return std::string(tileOf(calibration_, rows, outputSize, inputSize).name) + epilogueSuffix(epilogue);
  return std::string("gguf_prefill_") + kQuantFormats[format].name + "_dense" + epilogueSuffix(epilogue);
}

uint32_t DenseLinear::paddedRows(uint32_t rows) noexcept { return (rows + kRowTile - 1) / kRowTile * kRowTile; }

void DenseLinear::requireWeights(const DenseWeights &weights, uint32_t outputSize, uint32_t inputSize,
                                 const std::string &name) {
  static_assert(kOutputMultiple % kWide.columns == 0 && kOutputMultiple % kEight.columns == 0 &&
                    kOutputMultiple % kSquare.columns == 0,
                "an output multiple fills every tile's columns");
  if (!outputSize || outputSize % kOutputMultiple || !inputSize || inputSize % kInputMultiple)
    throw std::invalid_argument(name + " is " + std::to_string(outputSize) + " x " + std::to_string(inputSize) +
                                ", not whole multiples of the dense tiles' " + std::to_string(kOutputMultiple) +
                                " x " + std::to_string(kInputMultiple));
  if (weights.isQuantized()) {
    const QuantizedSegment &q = weights.quantized;
    // The formats the dense instances are compiled for (gguf_linear.metal).
    if ((q.formatId != GGUF_FMT_Q80 && q.formatId != GGUF_FMT_Q41) || q.outputSize != outputSize ||
        q.inputSize != inputSize)
      throw std::invalid_argument(name + " is not Q8_0 or Q4_1 planes of " + std::to_string(outputSize) + " x " +
                                  std::to_string(inputSize));
    requireSegmentPlanes(q, name);
  } else {
    requireBytes(weights.weight, uint64_t{outputSize} * inputSize * 2, name + " weight");
  }
  requireBytes(weights.bias, uint64_t{outputSize} * 2, name + " bias");
  if (weights.scale) requireBytes(weights.scale, uint64_t{outputSize} * 2, name + " scale");
}

void DenseLinear::add(metal::CommandGraph &graph, const DenseWeights &weights, uint32_t outputSize,
                      uint32_t inputSize, const metal::MetalBuffer &input, const metal::MetalBuffer &output,
                      uint32_t rows, DenseEpilogue epilogue) const {
  // The weights and their sizes are requireWeights', which their owner checks once.
  requireBytes(input, uint64_t{paddedRows(rows)} * inputSize * 2, "dense input");
  const bool scaled = epilogue == DenseEpilogue::ScaledResidual;
  const uint64_t outputBytes =
      scaled || epilogue == DenseEpilogue::Residual || epilogue == DenseEpilogue::Fp32 ? 4 : 2;
  // The GGUF prefill tiles store no fp32 rows but a residual's.
  if (epilogue == DenseEpilogue::Fp32 && weights.isQuantized())
    throw std::invalid_argument("an fp32 dense output needs bf16 weights");
  requireBytes(output, uint64_t{rows} * outputSize * outputBytes, "dense output");
  if (!weights.isQuantized()) {
    const DenseTile &tile = tileOf(calibration_, rows, outputSize, inputSize);
    std::vector<metal::MetalBuffer> buffers{input, weights.weight, weights.bias, output};
    if (scaled) buffers.push_back(weights.scale);
    graph.add(std::string(tile.name) + epilogueSuffix(epilogue), std::move(buffers),
              DenseLinearParams{rows, outputSize, inputSize, 0},
              {(rows + tile.rows - 1) / tile.rows, outputSize / tile.columns, 1}, {tile.simdgroups * 32, 1, 1});
    // The tiles other rows take: either 64 x 64 one, and the 64 x 128 one
    // where the projection has its inputs (tileOf).
    if (graph.preparesAlternates())
      for (const DenseTile *other : {&kEight, &kSquare, &kWide})
        if (other != &tile && (other != &kWide || inputSize >= calibration_.denseTile.wideInputs))
          graph.alternate(std::string(other->name) + epilogueSuffix(epilogue));
    return;
  }
  // The planes' tile: the output's bias, and its scale where the epilogue
  // reads one (the bias, unread, otherwise). It stores its row groups' whole
  // rows where the output holds them (prefillStorageRows), else those up to the
  // last whole 32 and the rest on the bounded instance (gguf_linear.metal),
  // whose one row group reads all the weights again: 31 rows past 2016 of a
  // [1024 x 4096] projection took 120 us more on the tile of 128 rows before it
  // (20-core M5 Pro).
  const QuantizedSegment &q = weights.quantized;
  const std::string name = kernel(rows, outputSize, inputSize, epilogue, q.formatId);
  const uint32_t whole = output.sizeBytes() >= uint64_t{prefillStorageRows(rows)} * outputSize * outputBytes
                             ? rows
                             : rows / GGUF_PREFILL_SHORT_ROWS * GGUF_PREFILL_SHORT_ROWS;
  const auto dispatch = [&](const std::string &instance, uint32_t first, uint32_t end) {
    const uint32_t groups = gguf_prefill_groups(end - first, gguf_prefill_most_whole_groups(end - first));
    graph.add(instance, {input, q.plane0, q.plane1Slot(), q.meta, output, weights.bias, scaled ? weights.scale : weights.bias},
              DenseQuantizedParams{inputSize, end, first, outputSize},
              {uint64_t{outputSize} / GGUF_TILE_COLUMNS * groups, 1, 1}, {GGUF_STAGED_THREADS, 1, 1});
  };
  if (whole) dispatch(name, 0, whole);
  if (whole < rows) dispatch(name + "_bounded", whole, rows);
  // The instance other rows and outputs take.
  if (graph.preparesAlternates())
    graph.alternate(whole ? name + "_bounded" : name);
}

} // namespace splash::ops

// GPU time of one GGUF projection through ops::Linear on the decode tiles at the row counts their plans step by: the
// column tile at one and two rows, and at 8 to 64 rows (R8-R64) the Apple9 register tile where it holds them (up to 32)
// and the staged tile (on the device policy's walk, a plan of 8 rows on its 8- and 16-row tiles, a gate/up pair in two
// passes and, a rotated PQ2_0 one where the walks spread and the one-pass tile holds the rows, in one: pair), at every
// K split, the measurements behind the tile rule and split law of runtime/ops/KernelCalibration.hpp:
//   gguf-projection-benchmark <metallib> <fmt[+fmt+fmt]> <N[+N+N]> <K> [none|residual|gateup|logits|mix|low] [rounds]
//                             [prefill=R[,R...]|rows=R[,R...]]
// One segment per format and width, up to three (four for prefill), each a multiple of 64 columns.
// Fused segments take no epilogue. SPLASH_GLIMMER_INT8_PREFILL=1 takes Muse Glimmer 1.5's walks on the int8 prefill
// tile (Projection::enableGlimmerFormats) where the weights' formats have one, their lossy decode pass too unless
// SPLASH_GLIMMER_INT8_LOSSY=0; GGUF_PROJECTION_Q4K=pairs keeps a Q4_K block's eight scale and minimum pairs.
// With rows=, it times a decode step's tiles at those row counts alone, up to a step's most rows (512): the matrix tile
// at each, the staged tile and its row groups up to the device's most (ops::stagedRowGroups), and past 32 rows the bf16
// prefill tile (prefill) beside them; a gate/up pair takes at most 64 rows. mix and low are a hyper-connection
// mix's up projection of four streams of columns with the stream average as its epilogue, and its down projection with
// the low step (LinearEpilogue::HyperMix and HyperLow), on the tiles that apply them, and on each tile followed by the
// step's own dispatch (+apart).
// With prefill=, it times the bf16 prefill tile instead, one case per chunk of R rows (more than 32), the staged tile
// and its row groups up to the device's most at every K split on the policy's walk too, and past 64 the decode tiles'
// two passes, a plan of 64 rows and one of the rest (passes64), and for segments the int8 prefill tile takes
// (quant_prefill_int8_format or uniform Q4_K) that tile (prefill int8) and its GEMM alone on the codes
// the scratch holds (int8 codes, as a SwiGLU's up runs on its gate's); gateup is then the up projection's gated
// epilogue, and logits the vocabulary head's plain projection into fp32 rows, on the decode tiles alone. Each median
// is followed by the first and third quartiles of its rounds. The weights stay DRAM-cold: a command streams every copy of a ring of at least 384 MiB once, each
// projection with the next copy (decode gate/up: the gate and up weights of two copies). The register tile reads the
// activation table its producers write alongside their output (LinearBuffers::prepared), prepared once and not timed.
// The cases run in ABBA order after a warm-up; printed are the medians of `rounds` (20) commands in ms per projection,
// the device policy's choice marked with * (a prefill chunk's; ^ a decode step's where it differs). Widths emulate core counts: the policy's split law counts threadgroups per
// core. GGUF_PROJECTION_CASES=prefix[,prefix...] times only the decode cases whose label starts with one, and the
// policy's.
// PQ2_0 projections of whole rotation blocks run rotated, as Prism's are stored, their decode cases also on the int8
// tiles of 16 rows on (int8, int8pair: LinearConfig::decodeInt8; past 32 rows in row groups, int8RowGroups), each time
// including the input's rotation, and in prefill mode at each chunk of up to 128 rows (int8-<rows>).
// The float formats float-bf16 and float-f32, and float-<fmt> for the native rows of a quantized format (an MLX
// checkpoint's quantized router), time the float projection (ops::addGgufFloat: the router's, the QSA indexer's, F32
// alpha/beta) instead, one tensor per width of any multiple of 8 columns, two in one dispatch as the
// indexer's query and key run, on both float tiles at one to four lanes or each prefill chunk of R rows (the
// accelerator tile from 16 rows), their grids with the column tiles on x or the row tiles (rows first:
// ops::selectFloatPlan), what the device takes for every width marked with *.
#include "../tests/engine/GgufFormatReference.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Gguf.h"
#include "ops/HyperConnection.hpp"
#include "ops/KernelSelection.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace splash;
using namespace splash::ops;
using namespace gguf_reference;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;

namespace {

constexpr uint64_t kRingBytes = 384ull << 20;
constexpr uint32_t kMinimumCopies = 3, kMaximumLanes = 4, kLaneRows = 8;
constexpr double kWarmupSeconds = 0.1;

// The copies of `bytes` of weights in a ring of at least kRingBytes, so that every copy a command reads comes from
// DRAM whatever the tensor's size.
uint32_t ringCopies(uint64_t bytes) {
  return uint32_t(std::max<uint64_t>((kRingBytes + bytes - 1) / bytes, kMinimumCopies));
}

std::vector<std::string> split(const std::string &text, char separator) {
  std::vector<std::string> parts;
  std::stringstream stream(text);
  for (std::string part; std::getline(stream, part, separator);) parts.push_back(part);
  return parts;
}

MetalBuffer upload(MetalBackend &backend, const std::vector<uint8_t> &bytes) {
  MetalBuffer buffer = backend.allocateBuffer(bytes.size(), metal::BufferStorage::Shared, "projection operand");
  std::memcpy(buffer.contents(), bytes.data(), bytes.size());
  return buffer;
}

// One plan, printed on its line (L<lanes> or R<rows>) under its label; an int8 prefill plan on the codes the scratch
// already holds when `codes` (LinearInput::Int8, as a SwiGLU's up runs after its gate).
struct Case {
  std::string line, label;
  LinearPlan plan;
  bool chosen;
  std::vector<double> ms;
  bool codes = false;
  // A chunk of more rows than the decode tiles hold as two passes on them: `plan` over its first
  // kMaximumDecodeTileRows rows, then `rest` over the others, each reading the weights.
  std::optional<LinearPlan> rest{};
  // A hyper-connection projection's plain plan, then its step in a dispatch of its own (HyperConnection::addMix,
  // addLow).
  bool apart = false;
};

// One float projection's tile at `rows` rows, printed as a Case.
struct FloatCase {
  std::string line, label;
  FloatPlan plan;
  uint32_t rows;
  bool chosen;
  std::vector<double> ms;
};

// Warms each case up, times it `rounds` times in ABBA order with `time` (ms per projection of a command of `copies`)
// and prints the medians under `heading`.
template <typename C, typename Time>
void measure(std::vector<C> &cases, uint32_t rounds, uint32_t copies, Time time, const std::string &heading) {
  for (C &c : cases)
    for (double spent = 0; spent < kWarmupSeconds * 1e3;) spent += time(c) * copies;
  for (uint32_t r = 0; r < rounds; ++r)
    for (size_t i = 0; i < cases.size(); ++i) {
      C &c = cases[r % 2 ? cases.size() - 1 - i : i];
      c.ms.push_back(time(c));
    }
  std::printf("%s", heading.c_str());
  for (size_t i = 0; i < cases.size(); ++i) {
    C &c = cases[i];
    if (!i || c.line != cases[i - 1].line) std::printf("%s  %s", i ? "\n" : "", c.line.c_str());
    std::sort(c.ms.begin(), c.ms.end());
    // The median, then the first and last quartiles: the spread.
    std::printf(" | %s%s %.4f (%.4f-%.4f)", c.label.c_str(), c.chosen ? "*" : "", c.ms[c.ms.size() / 2],
                c.ms[c.ms.size() / 4], c.ms[c.ms.size() * 3 / 4]);
  }
  std::printf("\n");
}

std::string heading(const MetalBackend &backend, const char *formats, const char *widths, uint32_t K,
                    const std::string &epilogue, uint32_t copies, uint64_t bytes, uint32_t rounds) {
  const DeviceCapabilities &device = backend.capabilities();
  char line[512];
  std::snprintf(line, sizeof line, "%s (GPU family %u, %u cores, probed %.1f GB/s): %s %sx%u %s, %u weight copies of "
                "%.1f MB, median ms of %u rounds:\n", device.deviceName.c_str(), device.appleGpuFamily,
                device.gpuCoreCount, device.memoryBytesPerSecond / 1e9, formats, widths, K, epilogue.c_str(), copies,
                bytes / 1e6, rounds);
  return line;
}

// The float projections of one float format (float-bf16, float-f32, float-<fmt>) of `widths` columns each, the
// segments of one fp32 destination row, at one to four lanes or each of `prefillRows`.
void floatProjections(MetalBackend &backend, const char *formatList, const char *widthList,
                      const std::vector<std::string> &formats, const std::vector<std::string> &widths, uint32_t K,
                      LinearEpilogue epilogue, uint32_t rounds, const std::vector<uint32_t> &prefillRows) {
  if (!std::all_of(formats.begin(), formats.end(), [&](const std::string &f) { return f == formats.front(); }) ||
      epilogue != LinearEpilogue::None)
    throw std::invalid_argument("float projections take one float format and no epilogue");
  const std::string name = formats.front().substr(std::string("float-").size());
  // A quantized format's native rows, or F32 or BF16 values.
  const bool native = name != "bf16" && name != "f32";
  const Fmt format = native ? fmtNamed(name) : Fmt(0);
  if (native && (format >= FMT_COUNT || float16(format)))
    throw std::invalid_argument("float-" + name + ": native rows take a quantized format");
  const uint32_t type = native ? uint32_t(format) : name == "bf16" ? GGUF_FMT_BF16 : QuantizedSegment::kFloat32;
  const uint32_t valueBytes = type == GGUF_FMT_BF16 ? 2 : 4;
  std::mt19937 rng(9);
  std::normal_distribution<float> normal(0.0f, 0.05f);
  std::vector<uint32_t> sizes;
  uint32_t N = 0;
  for (const std::string &width : widths) {
    sizes.push_back(uint32_t(std::stoul(width)));
    if (!sizes.back() || sizes.back() % 8 || !K || K % 8) throw std::invalid_argument("bad float tensor " + width);
    N += sizes.back();
  }
  const uint64_t bytes = native ? uint64_t{N} * rowBytes(format, K) : uint64_t{N} * K * valueBytes;
  std::vector<std::vector<uint8_t>> tensors;
  for (const uint32_t size : sizes) {
    if (native) {
      tensors.push_back(makeNative(format, size, K, rng));
      continue;
    }
    std::vector<uint8_t> &values = tensors.emplace_back(uint64_t{size} * K * valueBytes);
    for (uint64_t i = 0; i < uint64_t{size} * K; ++i) {
      const float value = normal(rng);
      const __bf16 half = __bf16(value);
      std::memcpy(values.data() + i * valueBytes, valueBytes == 2 ? static_cast<const void *>(&half) : &value,
                  valueBytes);
    }
  }
  const uint32_t copies = ringCopies(bytes);
  std::vector<std::vector<QuantizedSegment>> ring(copies);
  for (std::vector<QuantizedSegment> &segments : ring)
    for (uint32_t i = 0, offset = 0; i < sizes.size(); offset += sizes[i++]) {
      segments.push_back(QuantizedSegment::rows(type, sizes[i], K, upload(backend, tensors[i])));
      segments.back().columnOffset = offset;
    }
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  std::vector<FloatCase> cases;
  std::vector<uint32_t> lines = prefillRows;
  if (lines.empty())
    for (uint32_t lanes = 1; lanes <= kMaximumLanes; ++lanes) lines.push_back(lanes * kLaneRows);
  // What the device takes for `rows` rows into `n` columns (Linear::floatPlan).
  const auto plan = [&](uint32_t rows, uint32_t n) { return selectFloatPlan(linear.calibration(), rows, n, type, K); };
  for (const uint32_t rows : lines)
    for (const FloatTile tile : {FloatTile::Simdgroup, FloatTile::NeuralAccelerator}) {
      const bool accelerator = tile == FloatTile::NeuralAccelerator;
      if (accelerator && !floatAcceleratorRuns(rows, K)) continue;
      const bool chosen = std::all_of(sizes.begin(), sizes.end(), [&](uint32_t n) { return plan(rows, n).tile == tile; });
      for (const bool rowsFirst : {false, true})
        cases.push_back({(prefillRows.empty() ? "L" + std::to_string(rows / kLaneRows) : "R" + std::to_string(rows)),
                         std::string(accelerator ? "accelerator" : "simdgroup") + (rowsFirst ? " rows first" : ""),
                         {tile, rowsFirst}, rows, chosen && rowsFirst == plan(rows, N).rowsFirst, {}});
    }
  const uint32_t rows = *std::max_element(lines.begin(), lines.end());
  const MetalBuffer input = backend.allocateBuffer(uint64_t{rows} * K * 2, metal::BufferStorage::Shared, "input");
  const MetalBuffer output = backend.allocateBuffer(uint64_t{rows} * N * 4, metal::BufferStorage::Shared, "output");
  {
    std::uniform_real_distribution<float> unit(-1.f, 1.f);
    auto *x = static_cast<__bf16 *>(input.contents());
    for (uint64_t i = 0; i < uint64_t{rows} * K; ++i) x[i] = __bf16(unit(rng));
  }
  uint32_t next = 0;
  const auto time = [&](FloatCase &c) {
    CommandGraph graph;
    for (uint32_t i = 0; i < copies; ++i, ++next) {
      std::vector<FloatProjection> projections;
      for (const QuantizedSegment &s : ring[next % copies])
        projections.push_back({&s, output, N, s.columnOffset, c.plan});
      addGgufFloat(graph, input, projections, c.rows, FloatOutput::Float32);
    }
    return backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds * 1e3 / copies;
  };
  measure(cases, rounds, copies, time, heading(backend, formatList, widthList, K, "none", copies, bytes, rounds));
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    const std::string prefillOption = "prefill=", rowsOption = "rows=";
    const std::string option = argc == 8 ? argv[7] : "";
    const bool prefill = option.rfind(prefillOption, 0) == 0, decodeRows = option.rfind(rowsOption, 0) == 0;
    if (argc < 5 || argc > 8 || (argc == 8 && !prefill && !decodeRows)) {
      std::cerr << "usage: gguf-projection-benchmark <metallib> <fmt[+fmt+fmt]> <N[+N+N]> <K> "
                   "[none|residual|gateup|logits|mix|low] [rounds] [prefill=R[,R...]|rows=R[,R...]]\n";
      return 2;
    }
    const std::vector<std::string> formats = split(argv[2], '+'), widths = split(argv[3], '+');
    const uint32_t K = uint32_t(std::stoul(argv[4])), rounds = argc > 6 ? uint32_t(std::stoul(argv[6])) : 20;
    const std::string epilogueName = argc > 5 ? argv[5] : "none";
    // The decode rows timed: the row counts the decode tiles' plans step by, or rows=.
    std::vector<uint32_t> prefillRows, rowCounts{1, 2, 8, 16, 24, 32, 40, 48, 56, 64};
    if (prefill)
      for (const std::string &rows : split(option.substr(prefillOption.size()), ','))
        prefillRows.push_back(uint32_t(std::stoul(rows)));
    if (decodeRows) {
      rowCounts.clear();
      for (const std::string &rows : split(option.substr(rowsOption.size()), ','))
        rowCounts.push_back(uint32_t(std::stoul(rows)));
    }
    // logits: the vocabulary head's plain projection into fp32 rows (ops::Projection::destination).
    const bool logits = epilogueName == "logits";
    // mix and low: a hyper-connection mix's up and down projections.
    const bool hyper = epilogueName == "mix" || epilogueName == "low";
    const FloatOutput destination = logits ? FloatOutput::Float32 : FloatOutput::BFloat16;
    const LinearEpilogue epilogue = epilogueName == "mix"      ? LinearEpilogue::HyperMix
                                  : epilogueName == "low"      ? LinearEpilogue::HyperLow
                                  : epilogueName == "residual" ? LinearEpilogue::Residual
                                  : epilogueName != "gateup"   ? LinearEpilogue::None
                                  : prefill                    ? LinearEpilogue::UpWithGate
                                                               : LinearEpilogue::GateUp;
    if (formats.size() != widths.size() || formats.size() > (prefill ? 4u : 3u) ||
        (formats.size() > 1 && epilogue != LinearEpilogue::None) ||
        (epilogue == LinearEpilogue::None && epilogueName != "none" && !logits) || !rounds || (hyper && !decodeRows) ||
        (prefill && (prefillRows.empty() ||
                     std::any_of(prefillRows.begin(), prefillRows.end(), [](uint32_t r) { return r <= 32; }))) ||
        std::any_of(rowCounts.begin(), rowCounts.end(), [&](uint32_t r) {
          return !r || r > (epilogue == LinearEpilogue::GateUp ? kMaximumDecodeTileRows : SPLASH_MAXIMUM_STEP_ROWS);
        })) {
      std::cerr << "one format per width, at most three (four for prefill), fused projections take no epilogue; "
                   "prefill takes chunks of more than 32 rows, rows= steps of 1 to 512, a gate/up pair of 64, mix and "
                   "low rows= alone\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      if (formats.front().rfind("float-", 0) == 0) {
        floatProjections(backend, argv[2], argv[3], formats, widths, K, epilogue, rounds, prefillRows);
        return 0;
      }
      std::mt19937 rng(9);
      // One image of the projection's segments, uploaded once per copy of the ring.
      struct Image { Fmt format; uint32_t N, offset; Packed planes; };
      std::vector<Image> images;
      uint32_t N = 0;
      uint64_t bytes = 0;
      for (size_t i = 0; i < formats.size(); ++i) {
        const Fmt f = fmtNamed(formats[i]);
        const uint32_t n = uint32_t(std::stoul(widths[i]));
        if (f == FMT_COUNT || !n || n % GGUF_TILE_COLUMNS || !K || K % 64)
          throw std::invalid_argument("bad segment " + formats[i]);
        auto native = makeNative(f, n, K, rng);
        // Glimmer's own checkpoint repeats one pair a Q4_K block; GGUF_PROJECTION_Q4K=pairs keeps eight, as other
        // Q4_K files hold them (Glimmer's K-quant walk).
        const char *q4k = std::getenv("GGUF_PROJECTION_Q4K");
        if (prefill && f == Q4K && !(q4k && std::string(q4k) == "pairs")) uniformQ4K(native);
        images.push_back({f, n, N, repack(f, native, n, K, nullptr)});
        N += n;
        for (const std::vector<uint8_t> *plane : {&images.back().planes.w0, &images.back().planes.w1,
                                                  &images.back().planes.meta})
          bytes += plane->size();
      }
      const uint32_t copies = ringCopies(bytes);
      // Rotated PQ2_0 projections (InputRotation), random signs.
      const bool rotated = K % GGUF_ROTATION_BLOCK == 0 &&
                           std::all_of(images.begin(), images.end(), [](const Image &i) { return i.format == PQ20; });
      MetalBuffer signs;
      if (rotated) {
        signs = backend.allocateBuffer(K, metal::BufferStorage::Shared, "rotation signs");
        auto *d = static_cast<int8_t *>(signs.contents());
        for (uint32_t k = 0; k < K; ++k) d[k] = rng() & 1 ? 1 : -1;
      }
      std::vector<Projection> ring;
      for (uint32_t c = 0; c < copies; ++c) {
        BlockWeights weights;
        for (const Image &image : images) {
          const Packed &p = image.planes;
          weights.segments.push_back(
              QuantizedSegment::planes(image.format, image.N, K, upload(backend, p.w0),
                                       kQuantFormats[image.format].plane1_bytes ? upload(backend, p.w1) : MetalBuffer{},
                                       upload(backend, p.meta)));
          weights.segments.back().columnOffset = image.offset;
        }
        ring.emplace_back(N, K, std::move(weights));
        ring.back().rotation.signs = signs;
        ring.back().destination = destination;
      }
      const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill),
          decodeLinear(backend.capabilities(), Int8Activations::On, StepKind::Decode);
      const bool fine = linear.calibration().projection.fineStagedRows;
      const uint32_t mostStagedRows = fine ? kMaximumFineStagedRows : kMaximumStagedRows;
      // Compare with the stock plan on the very same weights. Only the forced
      // int8 cases opt into the uniform-header interpretation.
      const Projection stock = ring.front();
      if (prefill && linear.calibration().projection.prefillInt8)
        for (Projection &p : ring) {
          p.enableQ4KPrefill();
          if (const char *glimmer = std::getenv("SPLASH_GLIMMER_INT8_PREFILL"); glimmer && std::string(glimmer) == "1") {
            const char *lossy = std::getenv("SPLASH_GLIMMER_INT8_LOSSY");
            p.enableGlimmerFormats(!(lossy && std::string(lossy) == "0"));
          }
        }
      if (prefill) std::printf("Glimmer walks on the weights: %u\n", ring.front().glimmerFormats());
      std::vector<Case> cases;
      for (const uint32_t rows : prefillRows) {
        const LinearWorkload w{{N, K}, rows, epilogue};
        // The policy's plan, a prefill chunk's, or a decode step's for the vocabulary head's fp32 rows.
        const LinearConfig policy = (logits ? decodeLinear : linear).plan(w, stock).configuration();
        const LinearConfig config{.tile = LinearTile::GgufPrefill};
        if (!logits)
          cases.push_back({"R" + std::to_string(rows), "prefill", Linear::plan(w, config, FloatOutput::BFloat16),
                           config == policy, {}});
        if (!logits && (ring.front().q4kPrefill() || ring.front().glimmerLossySegments()) &&
            policy.tile == LinearTile::GgufMatrix)
          cases.push_back({"R" + std::to_string(rows), "matrix", Linear::plan(w, policy, destination), true, {}});
        const bool regular = std::ranges::all_of(images, [](const Image &i) { return quant_prefill_int8_format(i.format); });
        if (!logits &&
            (regular || ring.front().q4kPrefill() || (ring.front().glimmerFormats() & (GlimmerKQuant | GlimmerLossy)))) {
          const LinearConfig int8{.tile = LinearTile::GgufPrefillInt8,
                                  .int8Sixteens = ring.front().glimmerKQuantSixteens(),
                                  .int8Lossy = ring.front().glimmerLossySegments()};
          cases.push_back({"R" + std::to_string(rows), "prefill int8", Linear::plan(w, int8, FloatOutput::BFloat16),
                           int8 == policy, {}});
          cases.push_back({"R" + std::to_string(rows), "int8 codes", Linear::plan(w, int8, FloatOutput::BFloat16),
                           false, {}, true});
        }
        // Chunks of more rows on the decode tiles in two passes, each on the device policy's plan of its rows
        // (passes64), as the vocabulary head runs a decode step past them.
        if (rows > kMaximumDecodeTileRows) {
          const LinearPlan first = linear.plan({{N, K}, kMaximumDecodeTileRows, epilogue}, stock);
          cases.push_back({"R" + std::to_string(rows), "passes64", first, false, {}, false,
                           linear.plan({{N, K}, rows - kMaximumDecodeTileRows, epilogue}, stock)});
        }
        // Chunks the staged tile or its row groups hold (stagedRowGroups) on them too, on a decode step's walk, at
        // every split; a decode step's plan marked ^.
        const LinearConfig decode = rows <= mostStagedRows ? decodeLinear.plan(w, ring.front()).configuration()
                                                           : LinearConfig{};
        for (uint32_t splits = 1; rows <= mostStagedRows && splits <= LinearConfig::kMaximumSplits; splits *= 2) {
          if (!stagedTakesSplits(K, splits)) continue;
          const LinearConfig staged{.tile = LinearTile::GgufStaged, .splits = splits, .spread = decode.spread,
                                    .fineRows = fine};
          cases.push_back({"R" + std::to_string(rows),
                           "staged" + std::to_string(stagedTileRows(rows, fine)) + " S" + std::to_string(splits) +
                               (staged == decode ? "^" : ""),
                           Linear::plan(w, staged, destination), staged == policy, {}});
          // A rotated PQ2_0 projection's int8 tiles at the same plan, in their row groups (int8RowGroups).
          LinearConfig int8 = staged;
          int8.decodeInt8 = true;
          int8.fineRows = false;
          if (rotated && decodeInt8TakesSplits(K, splits))
            cases.push_back({"R" + std::to_string(rows),
                             "int8-" + std::to_string(stagedStorageRows(rows, false, true)) + " S" +
                                 std::to_string(splits) + (int8 == decode ? "^" : ""),
                             Linear::plan(w, int8, destination), int8 == policy, {}});
        }
      }
      // The decode tiles at the row counts their plans step by.
      const Projection *pairGate = epilogue == LinearEpilogue::GateUp ? &ring.front() : nullptr;
      for (const uint32_t rows : prefill ? std::vector<uint32_t>{} : rowCounts) {
        const LinearWorkload w{{N, K}, rows, epilogue};
        const std::string line = "R" + std::to_string(rows);
        // A hyper-connection projection's policy is its plain plan's (Linear::takesHyperMix, takesHyperLow).
        const LinearConfig policy =
            decodeLinear.plan(hyper ? LinearWorkload{w.matrix, rows, LinearEpilogue::None} : w, ring.front(), pairGate)
                .configuration();
        // A hyper-connection projection on a tile: with its step as the epilogue where the tile applies it, and the
        // plain plan followed by the step.
        const auto addHyper = [&](const std::string &label, const LinearConfig &config) {
          const LinearPlan plain = Linear::plan({w.matrix, rows, LinearEpilogue::None}, config, FloatOutput::BFloat16);
          const bool takes = epilogue == LinearEpilogue::HyperMix ? Linear::takesHyperMix(plain, ring.front())
                                                                  : Linear::takesHyperLow(plain, ring.front());
          if (takes)
            cases.push_back({line, label, Linear::plan(w, config, FloatOutput::BFloat16), config == policy, {}});
          cases.push_back({line, label + " +apart", plain, config == policy && !takes, {}, false, {}, true});
        };
        // Past the matrix tile's one row group the prefill tile too.
        if (rows > kMatrixGroupRows) {
          const LinearConfig whole{.tile = LinearTile::GgufPrefill};
          if (hyper) addHyper("prefill", whole);
          else cases.push_back({line, "prefill", Linear::plan(w, whole, destination), whole == policy, {}});
        }
        // The column tile at every K split that keeps a group per simdgroup.
        for (uint32_t splits = 1; rows <= GGUF_COLUMN_ROWS && splits <= LinearConfig::kMaximumSplits &&
                                  K / 32 >= splits * GGUF_COLUMN_SPLITS;
             splits *= 2) {
          const LinearConfig column{.tile = LinearTile::GgufColumn, .splits = splits,
                                    .oneGateUpPass = pairGate != nullptr};
          if (hyper) {
            addHyper("column S" + std::to_string(splits), column);
            continue;
          }
          cases.push_back({line, "column S" + std::to_string(splits), Linear::plan(w, column, FloatOutput::BFloat16),
                           column == policy, {}});
        }
        if (rows <= GGUF_COLUMN_ROWS) continue;
        // The matrix tile, on a family whose calibration plans it (Linear refuses it elsewhere), at every K split
        // that keeps a group per simdgroup (a gate/up as its two passes).
        for (uint32_t splits = 1; !pairGate && splits <= LinearConfig::kMaximumSplits &&
                                  linear.calibration().matmulLanes == MatmulLanes::Quads &&
                                  K / 32 >= splits * GGUF_COLUMN_SPLITS;
             splits *= 2) {
          const LinearConfig matrix{.tile = LinearTile::GgufMatrix, .splits = splits};
          if (hyper) {
            addHyper("matrix S" + std::to_string(splits), matrix);
            continue;
          }
          cases.push_back({line, "matrix S" + std::to_string(splits), Linear::plan(w, matrix, FloatOutput::BFloat16),
                           matrix == policy, {}});
        }
        // The staged tile walks K as the policy's staged plans do (where the device registers a plan, those it
        // runs on more rows).
        const LinearConfig wide =
            linear.plan({{N, K}, kMaximumDecodeTileRows, hyper ? LinearEpilogue::None : epilogue}, ring.front(), pairGate)
                .configuration();
        for (const LinearTile tile : {LinearTile::GgufRegister, LinearTile::GgufStaged})
          for (uint32_t splits = 1; splits <= LinearConfig::kMaximumSplits; splits *= 2) {
            const bool registerTile = tile == LinearTile::GgufRegister;
            // The register tile holds up to four table tiles and takes the weights of quant_register_tensor only, a
            // coefficient unit of each format per split (quant_register_unit); the staged tile stagedTakesSplits.
            if (registerTile && (rows > kMaximumRegisterRows || !std::all_of(images.begin(), images.end(),
                                                                             [&](const Image &i) {
                                                                               return quant_register_tensor(i.format, K) &&
                                                                                      K / quant_register_unit(i.format) >=
                                                                                          splits;
                                                                             })))
              continue;
            if (!registerTile && (!stagedTakesSplits(K, splits) || rows > mostStagedRows)) continue;
            if (hyper) {
              if (registerTile) continue;
              addHyper("staged S" + std::to_string(splits),
                       {.tile = tile, .splits = splits, .spread = wide.spread, .fineRows = fine});
              continue;
            }
            // A plan of 8 rows stages on the 8-row tile and on the 16-row tile (staged16); a gate/up pair on the
            // staged tile runs as two passes and, a rotated PQ2_0 one where the walks spread and the one-pass tile holds
            // the rows, also in one pass (pair).
            for (const bool onePass : {false, true}) {
              if (onePass && (registerTile || !pairGate || !rotated || !wide.spread || rows > kMaximumPairRows)) continue;
              for (const bool sixteenRows : {false, true}) {
                if (sixteenRows && (registerTile || rows > GGUF_TABLE16_ROWS)) continue;
                const LinearConfig config{.tile = tile, .splits = splits, .spread = !registerTile && wide.spread,
                                          .oneGateUpPass = onePass, .sixteenRows = sixteenRows,
                                          .fineRows = !registerTile && fine};
                const LinearPlan plan = Linear::plan(w, config, FloatOutput::BFloat16);
                cases.push_back({line,
                                 std::string(registerTile ? "register" : onePass ? "pair" : "staged") +
                                     (sixteenRows ? "16" : "") + " S" + std::to_string(splits),
                                 plan, config == policy, {}});
                // The int8 tiles at the same plan where they take it: 16 to 32 rows, whole PQ2_0 blocks per split.
                if (rotated && !registerTile && decodeInt8TakesSplits(K, splits) && plan.storageRows() >= 16) {
                  LinearConfig int8 = config;
                  int8.decodeInt8 = true;
                  int8.fineRows = false;
                  cases.push_back({line,
                                   std::string(onePass ? "int8pair" : "int8") + (sixteenRows ? "16" : "") + " S" +
                                       std::to_string(splits),
                                   Linear::plan(w, int8, FloatOutput::BFloat16), int8 == policy, {}});
                }
              }
            }
          }
      }
      // GGUF_PROJECTION_CASES=prefix[,prefix...] keeps the cases whose label starts with one of them, and the
      // policy's: a tile's variants in one speed hold without the plans they do not change.
      if (const char *only = std::getenv("GGUF_PROJECTION_CASES")) {
        const std::vector<std::string> prefixes = split(only, ',');
        std::erase_if(cases, [&](const Case &c) {
          return !c.chosen && std::none_of(prefixes.begin(), prefixes.end(),
                                           [&](const std::string &x) { return c.label.rfind(x, 0) == 0; });
        });
      }
      // Buffers of the widest plan; the scratch of the plan that needs the most.
      LinearScratchSize size;
      uint64_t rows = 0;
      for (const Case &c : cases) {
        size.include(c.plan.scratchSize());
        rows = std::max<uint64_t>(rows, c.plan.storageRows());
        // The second pass views the rows from kMaximumDecodeTileRows on, its plan's storage rows.
        if (c.rest) {
          size.include(c.rest->scratchSize());
          rows = std::max<uint64_t>(rows, kMaximumDecodeTileRows + c.rest->storageRows());
        }
      }
      const auto zeros = [&](uint64_t n) {
        if (!n) return MetalBuffer{};
        MetalBuffer b = backend.allocateBuffer(n, metal::BufferStorage::Shared, "projection scratch");
        std::memset(b.contents(), 0, n);
        return b;
      };
      MetalBuffer input = zeros(rows * K * 2), output = zeros(rows * N * elementBytes(destination)), residual = zeros(rows * N * 2),
                  gate = zeros(rows * N * 2);
      {
        std::uniform_real_distribution<float> unit(-1.f, 1.f);
        auto *x = static_cast<__bf16 *>(input.contents());
        for (uint64_t i = 0; i < rows * K; ++i) x[i] = __bf16(unit(rng));
      }
      // A rotated projection's rotated rows, as production sizes them.
      const ProjectionShape shape = ring.front().shape();
      const LinearScratch scratch{
          zeros(size.input), zeros(size.sums), zeros(size.partials), zeros(size.counters),
          rotated ? zeros(prefill ? linear.scratchSize(shape, SPLASH_PREFILL_TOKEN_BUDGET).rotated
                                  : decodeLinear.scratchSize(shape, *std::ranges::max_element(rowCounts)).rotated)
                  : MetalBuffer{}};
      // The register tile's table, prepared by its widest plan, whose plans of fewer rows read its leading tiles.
      PreparedInput table;
      const Case *widest = nullptr;
      for (const Case &c : cases)
        if (c.plan.input() == LinearInput::Table16 && (!widest || c.plan.storageRows() > widest->plan.storageRows()))
          widest = &c;
      if (widest) {
        CommandGraph graph;
        table = linear.add(graph, {.input = input, .output = output, .residual = residual, .gateScratch = gate,
                                   .scratch = scratch}, ring.front(), widest->plan,
                           epilogue == LinearEpilogue::GateUp ? &ring.front() : nullptr);
        static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      }
      uint32_t next = 0;
      const auto time = [&](Case &c) {
        CommandGraph graph;
        // Cases alternate and can overwrite scratch with another stride or layout.
        // Prepare the exact input of this case outside its timed command.
        if (c.codes) {
          CommandGraph prepare;
          addGgufPrefillInt8Quantize(prepare, input, scratch.input, scratch.sums, K, c.plan.workload().rows,
                                     c.plan.storageRows(), ring.front().int8Order());
          static_cast<void>(backend.submitCommandAsync(prepare.dispatches()).wait());
        }
        const LinearBuffers b{.input = input, .output = output,
                              .residual = epilogue == LinearEpilogue::Residual || epilogue == LinearEpilogue::HyperMix
                                              ? residual : MetalBuffer{},
                              .gateScratch = gate, .scratch = scratch,
                              .prepared = c.codes ? PreparedInput{input, LinearInput::Int8, ring.front().int8Order()}
                                          : c.plan.input() == LinearInput::Table16 ? table
                                                                                   : PreparedInput{}};
        const uint32_t step = epilogue == LinearEpilogue::GateUp ? 2 : 1;
        // The views of a pass's rows from row `first`, its plan's storage rows.
        const auto rowsFrom = [&](const MetalBuffer &buffer, uint32_t first, uint32_t width, const LinearPlan &plan) {
          return buffer ? backend.view(buffer, uint64_t{first} * width * 2, uint64_t{plan.storageRows()} * width * 2)
                        : MetalBuffer{};
        };
        for (uint32_t i = 0; i < copies / step; ++i, next += step) {
          if (c.rest) {
            for (const auto &[first, plan] : {std::pair<uint32_t, const LinearPlan *>{0, &c.plan},
                                              {kMaximumDecodeTileRows, &*c.rest}})
              static_cast<void>(linear.add(graph,
                                           {.input = rowsFrom(b.input, first, K, *plan),
                                            .output = rowsFrom(b.output, first, N * uint32_t(elementBytes(destination)) / 2, *plan),
                                            .residual = rowsFrom(b.residual, first, N, *plan),
                                            .gateScratch = rowsFrom(b.gateScratch, first, N, *plan),
                                            .scratch = scratch},
                                           ring[next % copies], *plan));
            continue;
          }
          if (c.apart) {
            const uint32_t rows = c.plan.workload().rows, width = std::max(N, K);
            const HyperShape shape{width / HYPER_CONNECTION_MAXIMUM_STREAMS, HYPER_CONNECTION_MAXIMUM_STREAMS,
                                   std::min(N, K)};
            static_cast<void>(linear.add(graph, {.input = input, .output = gate, .scratch = scratch},
                                         ring[next % copies], c.plan));
            if (epilogue == LinearEpilogue::HyperMix)
              static_cast<void>(HyperConnection::addMix(graph, residual, gate, output, shape, rows));
            else
              static_cast<void>(HyperConnection::addLow(graph, gate, shape, rows));
            continue;
          }
          static_cast<void>(linear.add(graph, b, ring[next % copies], c.plan,
                                       step > 1 ? &ring[(next + 1) % copies] : nullptr));
        }
        return backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds * 1e3 / (copies / step);
      };
      measure(cases, rounds, copies, time, heading(backend, argv[2], argv[3], K, epilogueName, copies, bytes, rounds));
    } catch (const std::exception &e) {
      std::cerr << "gguf-projection-benchmark: " << e.what() << '\n';
      return 1;
    }
    return 0;
  }
}

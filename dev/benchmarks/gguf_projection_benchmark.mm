// GPU time of one GGUF projection on the tiles and K splits its plans choose from, the measurements behind
// runtime/ops/KernelCalibration.hpp:
//   gguf-projection-benchmark <metallib> <fmt[+fmt+fmt]> <N[+N+N]> <K> [none|residual|gateup|logits|mix|low] [rounds]
//                             [prefill=R[,R...]|rows=R[,R...]]
// One segment per format and width, up to three, fused, each a multiple of 64 columns. The default times the decode
// tiles at 1, 2 and 8 to 64 rows; rows= a decode step's tiles at those counts (to 512); prefill= the prefill tiles at
// chunks of R rows (past 32), the int8 one also on the codes a gate left (int8 codes); it runs by segment where it takes
// only some on this GPU.
// mix and low are a hyper-connection's up and down projections with their epilogues, and each tile with the step's own
// dispatch (+apart).
// Printed are the medians and quartiles of `rounds` (20) commands in ms a projection, in ABBA order; * marks the step's
// plan and, among a chunk's staged cases, ^ a decode step's. A command streams each copy of a ring of 384 MiB once, so
// the weights stay DRAM-cold. GGUF_PROJECTION_CASES=prefix[,prefix...] times only the step's plan and the cases whose
// labels start with one.
// PQ2_0 projections of whole rotation blocks run rotated, with the int8 tiles beside (int8, int8pair).
// float-bf16, float-f32 and float-<fmt> time the float projection (ops::addGgufFloat) on both float tiles and grids.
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
constexpr uint32_t kMinimumCopies = 3;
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

// One plan, printed on its line (R<rows>) under its label; an int8 prefill plan on the codes the scratch
// already holds when `codes`, as a SwiGLU's up runs after its gate.
struct Case {
  std::string line, label;
  LinearPlan plan;
  bool chosen;
  std::vector<double> ms;
  bool codes = false;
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
// segments of one fp32 destination row, at each of `rowCounts`.
void floatProjections(MetalBackend &backend, const char *formatList, const char *widthList,
                      const std::vector<std::string> &formats, const std::vector<std::string> &widths, uint32_t K,
                      LinearEpilogue epilogue, uint32_t rounds, const std::vector<uint32_t> &rowCounts) {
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
  // What the device takes for `rows` rows into `n` columns (Linear::floatPlan).
  const auto plan = [&](uint32_t rows, uint32_t n) { return selectFloatPlan(linear.calibration(), rows, n, type, K); };
  for (const uint32_t rows : rowCounts)
    for (const FloatTile tile : {FloatTile::Simdgroup, FloatTile::NeuralAccelerator}) {
      const bool accelerator = tile == FloatTile::NeuralAccelerator;
      if (accelerator && !floatAcceleratorRuns(rows, K)) continue;
      const bool chosen = std::all_of(sizes.begin(), sizes.end(), [&](uint32_t n) { return plan(rows, n).tile == tile; });
      for (const bool rowsFirst : {false, true})
        cases.push_back({"R" + std::to_string(rows),
                         std::string(accelerator ? "accelerator" : "simdgroup") + (rowsFirst ? " rows first" : ""),
                         {tile, rowsFirst}, rows, chosen && rowsFirst == plan(rows, N).rowsFirst, {}});
    }
  const uint32_t rows = *std::ranges::max_element(rowCounts);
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
    const std::string option = argc == 8 ? argv[7] : "";
    const bool prefill = option.rfind("prefill=", 0) == 0, decodeRows = option.rfind("rows=", 0) == 0;
    if (argc < 5 || argc > 8 || (argc == 8 && !prefill && !decodeRows)) {
      std::cerr << "usage: gguf-projection-benchmark <metallib> <fmt[+fmt+fmt]> <N[+N+N]> <K> "
                   "[none|residual|gateup|logits|mix|low] [rounds] [prefill=R[,R...]|rows=R[,R...]]\n";
      return 2;
    }
    const std::vector<std::string> formats = split(argv[2], '+'), widths = split(argv[3], '+');
    const uint32_t K = uint32_t(std::stoul(argv[4])), rounds = argc > 6 ? uint32_t(std::stoul(argv[6])) : 20;
    const std::string epilogueName = argc > 5 ? argv[5] : "none";
    // The rows timed: the counts the decode tiles' plans step by, or those given.
    std::vector<uint32_t> rowCounts{1, 2, 8, 16, 24, 32, 40, 48, 56, 64};
    if (prefill || decodeRows) {
      rowCounts.clear();
      for (const std::string &rows : split(option.substr(option.find('=') + 1), ','))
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
    if (formats.size() != widths.size() || formats.size() > 3 ||
        (formats.size() > 1 && epilogue != LinearEpilogue::None) ||
        (epilogue == LinearEpilogue::None && epilogueName != "none" && !logits) || !rounds || (hyper && !decodeRows) ||
        rowCounts.empty() || std::any_of(rowCounts.begin(), rowCounts.end(), [&](uint32_t r) {
          return prefill ? r <= 32
                         : !r || r > (epilogue == LinearEpilogue::GateUp ? kMaximumDecodeTileRows : SPLASH_MAXIMUM_STEP_ROWS);
        })) {
      std::cerr << "one format per width, at most three, fused projections take no epilogue; prefill takes chunks "
                   "of more than 32 rows, rows= steps of 1 to 512, a gate/up pair of 64, mix and low rows= alone\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      if (formats.front().rfind("float-", 0) == 0) {
        floatProjections(backend, argv[2], argv[3], formats, widths, K, epilogue, rounds, rowCounts);
        return 0;
      }
      std::mt19937 rng(9);
      // One image of the projection's segments, uploaded once per copy of the ring.
      struct Image { Fmt format; bool uniform; uint32_t N, offset; Packed planes; };
      std::vector<Image> images;
      uint32_t N = 0;
      uint64_t bytes = 0;
      for (size_t i = 0; i < formats.size(); ++i) {
        const bool uniform = formats[i] == "q4ku";
        const Fmt parsed = uniform ? Q4KU : fmtNamed(formats[i]);
        const uint32_t n = uint32_t(std::stoul(widths[i]));
        if (parsed == FMT_COUNT || !n || n % GGUF_TILE_COLUMNS || !K || K % 64 || (uniform && K % 256))
          throw std::invalid_argument("bad segment " + formats[i]);
        const Fmt f = uniform ? Q4K : parsed;
        std::vector<uint8_t> native = makeNative(f, n, K, rng);
        if (uniform)
          for (size_t at = 0; at < native.size(); at += kQuantFormats[Q4K].block_bytes) {
            uint8_t *scale = native.data() + at + 4;
            const uint32_t s = 1, m = rng() % 64;
            uint16_t d[2];
            std::memcpy(d, native.data() + at, sizeof(d));
            d[1] = f2h(h2f(d[0]) / 4);
            std::memcpy(native.data() + at, d, sizeof(d));
            std::fill_n(scale, 4, s);
            std::fill_n(scale + 4, 4, m | ((m >> 4) << 6));
            std::fill_n(scale + 8, 4, (s & 15) | ((m & 15) << 4));
          }
        Packed planes = repack(f, native, n, K, nullptr);
        if (uniform) {
          std::vector<uint8_t> pairs(planes.meta.size() / 4);
          for (size_t at = 0; at < planes.meta.size(); at += 16) {
            uint16_t d[2];
            std::memcpy(d, planes.meta.data() + at, sizeof(d));
            const uint16_t pair[] = {d[0],
                                     f2h(-h2f(d[1]) * (planes.meta[at + 8] & 63) / h2f(d[0]))};
            std::memcpy(pairs.data() + at / 4, pair, sizeof(pair));
          }
          planes.meta = std::move(pairs);
        }
        images.push_back({f, uniform, n, N, std::move(planes)});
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
          if (image.uniform) weights.segments.back().codes = QuantizedSegment::Codes::Uniform;
          weights.segments.back().columnOffset = image.offset;
        }
        ring.emplace_back(N, K, std::move(weights));
        ring.back().rotation.signs = signs;
        ring.back().destination = destination;
      }
      const auto takesInt8 = [&](const QuantizedSegment &s) {
        return int8PrefillTakes(KernelCalibration::of(backend.capabilities()), s);
      };
      const auto taken = std::ranges::count_if(ring.front().blocks().segments, takesInt8);
      const bool bySegment = taken && taken < std::ssize(images);
      for (Projection &p : ring) p.int8BySegment = bySegment;
      // The head runs a decode step's plans at a chunk's rows too.
      const Linear linear(backend.capabilities(), Int8Activations::On,
                          prefill && !logits ? StepKind::Prefill : StepKind::Decode),
          decodeLinear(backend.capabilities(), Int8Activations::On, StepKind::Decode);
      // Linear refuses the matrix and int8 prefill tiles on other lanes.
      const bool quads = linear.calibration().matmulLanes == MatmulLanes::Quads;
      std::vector<Case> cases;
      for (const uint32_t rows : prefill ? rowCounts : std::vector<uint32_t>{}) {
        const LinearWorkload w{{N, K}, rows, epilogue};
        const LinearConfig policy = linear.plan(w, ring.front()).configuration();
        const LinearConfig config{.tile = LinearTile::GgufPrefill};
        if (!logits)
          cases.push_back({"R" + std::to_string(rows), "prefill", Linear::plan(w, config, destination),
                           config == policy, {}});
        if (!logits && quads && (bySegment || std::all_of(images.begin(), images.end(), [](const Image &i) {
              return quant_prefill_int8_inputs(i.format) != 0;
            }))) {
          const LinearConfig int8{.tile = LinearTile::GgufPrefillInt8};
          cases.push_back({"R" + std::to_string(rows), "prefill int8", Linear::plan(w, int8, destination),
                           int8 == policy, {}});
          cases.push_back({"R" + std::to_string(rows), "int8 codes", Linear::plan(w, int8, destination),
                           false, {}, true});
        }
        // Chunks the staged tile or its row groups hold (stagedRowGroups) on them too, at every split; a decode step's
        // plan marked ^.
        const LinearConfig decode = rows <= kMaximumStagedRows ? decodeLinear.plan(w, ring.front()).configuration()
                                                               : LinearConfig{};
        for (uint32_t splits = 1; rows <= kMaximumStagedRows && splits <= LinearConfig::kMaximumSplits; splits *= 2) {
          if (!stagedTakesSplits(K, splits)) continue;
          const LinearConfig staged{.tile = LinearTile::GgufStaged, .splits = splits};
          if (!quads)
            cases.push_back({"R" + std::to_string(rows),
                             "staged" + std::to_string(stagedTileRows(rows)) + " S" + std::to_string(splits) +
                                 (staged == decode ? "^" : ""),
                             Linear::plan(w, staged, destination), staged == policy, {}});
          // A rotated PQ2_0 projection's int8 tiles at the same plan, in their row groups (int8RowGroups).
          LinearConfig int8 = staged;
          int8.decodeInt8 = true;
          if (rotated && decodeInt8TakesSplits(K, splits))
            cases.push_back({"R" + std::to_string(rows),
                             "int8-" + std::to_string(int8StorageRows(rows)) + " S" +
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
          const LinearPlan plain = Linear::plan({w.matrix, rows, LinearEpilogue::None}, config, destination);
          const bool takes = epilogue == LinearEpilogue::HyperMix ? Linear::takesHyperMix(plain, ring.front())
                                                                  : Linear::takesHyperLow(plain, ring.front());
          if (takes)
            cases.push_back({line, label, Linear::plan(w, config, destination), config == policy, {}});
          cases.push_back({line, label + " +apart", plain, config == policy && !takes, {}, false, true});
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
          cases.push_back({line, "column S" + std::to_string(splits), Linear::plan(w, column, destination),
                           column == policy, {}});
        }
        if (rows <= GGUF_COLUMN_ROWS) continue;
        // The matrix tile at every K split that keeps a group per simdgroup (a gate/up as its two passes).
        for (uint32_t splits = 1; quads && !pairGate && splits <= LinearConfig::kMaximumSplits &&
                                  K / 32 >= splits * GGUF_COLUMN_SPLITS;
             splits *= 2) {
          const LinearConfig matrix{.tile = LinearTile::GgufMatrix, .splits = splits};
          if (hyper) {
            addHyper("matrix S" + std::to_string(splits), matrix);
            continue;
          }
          cases.push_back({line, "matrix S" + std::to_string(splits), Linear::plan(w, matrix, destination),
                           matrix == policy, {}});
        }
        if (quads && !hyper && !pairGate && rows <= kMatrixGroupRows &&
            std::all_of(images.begin(), images.end(),
                        [&](const Image &i) { return quant_matrix_int8_format(i.format) && K % 256 == 0; })) {
          const LinearConfig int8{.tile = LinearTile::GgufMatrixInt8};
          cases.push_back({line, "matrix int8", Linear::plan(w, int8, destination), int8 == policy, {}});
          cases.push_back({line, "matrix int8 codes", Linear::plan(w, int8, destination), false, {}, true});
        }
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
            if (!registerTile && !stagedTakesSplits(K, splits)) continue;
            if (hyper) {
              if (registerTile || quads || rows > kMaximumStagedRows) continue;
              addHyper("staged S" + std::to_string(splits), {.tile = tile, .splits = splits});
              continue;
            }
            const LinearConfig config{.tile = tile, .splits = splits};
            if (registerTile || (!quads && rows <= kMaximumStagedRows))
              cases.push_back({line, std::string(registerTile ? "register" : "staged") + " S" + std::to_string(splits),
                               Linear::plan(w, config, destination), config == policy, {}});
            // A rotated PQ2_0 projection's int8 tiles at the same plan, a gate/up pair's also in one pass.
            if (!rotated || registerTile || !decodeInt8TakesSplits(K, splits)) continue;
            for (const bool onePass : {false, true}) {
              if (onePass && (!pairGate || rows > kMaximumPairRows)) continue;
              const LinearConfig int8{.tile = tile, .splits = splits, .oneGateUpPass = onePass, .decodeInt8 = true};
              cases.push_back({line, std::string(onePass ? "int8pair" : "int8") + " S" + std::to_string(splits),
                               Linear::plan(w, int8, destination), int8 == policy, {}});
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
        const LinearBuffers b{.input = input, .output = output,
                              .residual = epilogue == LinearEpilogue::Residual || epilogue == LinearEpilogue::HyperMix
                                              ? residual : MetalBuffer{},
                              .gateScratch = gate, .scratch = scratch,
                              .prepared =
                                  c.codes
                                                              ? PreparedInput{
                                                                    input,
                                                                    c.plan.configuration().tile == LinearTile::GgufMatrixInt8
                                                                        ? int8MatrixInput(
                                                                              images.back().uniform ? GGUF_FMT_Q4K_UNIFORM
                                                                                                    : images.back().format)
                                                                        : c.plan.configuration().tile == LinearTile::GgufPrefillInt8 &&
                                                                                  c.plan.configuration().splits == 1 &&
                                                                                  linear.calibration().projection.int8Pair4 &&
                                                                                  quant_prefill_int8_pair4_format(
                                                                                      images.back().uniform ? GGUF_FMT_Q4K_UNIFORM
                                                                                                            : images.back().format)
                                                                              ? LinearInput::Int8TilePairs64
                                                                              : int8PrefillInput(
                                                                                    images.back().uniform ? GGUF_FMT_Q4K_UNIFORM
                                                                                                          : images.back().format)}
                                  : c.plan.input() == LinearInput::Table16 ? table
                                                                           : PreparedInput{}};
        const uint32_t step = epilogue == LinearEpilogue::GateUp ? 2 : 1;
        for (uint32_t i = 0; i < copies / step; ++i, next += step) {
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

// The Neural Engine's share of a long history's attention (ops::AneAttention).
//   ane-attention METALLIB [order|split]
// - order: does an evaluation of one program that is queued but not due hold
//   back another program's that is due? The prefill's dense FFNs and its
//   attention are two programs on one Neural Engine.
// - split: the attention of a chunk with the Neural Engine's pieces against
//   the GPU alone's.
#include "AneProgramFixture.hpp"
#include "HostKvExtents.hpp"
#include "LinearNumerics.hpp"
#include "TestChecks.hpp"
#include "ops/AneAttention.hpp"
#include "ops/ExecutionPlans.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>

namespace {

using namespace splash;
using test::require;

struct Outcome final {
  std::mutex mutex;
  std::condition_variable changed;
  std::optional<bool> result;
  double milliseconds = 0.0;
};

void order(metal::MetalBackend &backend) {
  test::AneSum first(backend), second(backend);
  std::mt19937 random(1);
  first.fill(random);
  second.fill(random);
  const ane::Program::Limits limits{std::chrono::seconds(60), [] { return false; }};
  ane::Program one(first.mil("attention_order_a"), {}, limits), two(second.mil("attention_order_b"), {}, limits);
  const auto a = first.bind(one, "attention_order_a"), b = second.bind(two, "attention_order_b");
  require(first.evaluate(one, a, std::chrono::seconds(5)) == true && second.evaluate(two, b, std::chrono::seconds(5)) == true,
          "the two sums do not run");
  const metal::SharedEvent held = backend.newSharedEvent();
  auto late = std::make_shared<Outcome>();
  one.enqueue(a, held, 1, 2, [late](bool ok) {
    std::lock_guard lock(late->mutex);
    late->result = ok;
    late->changed.notify_all();
  });
  const auto start = AwakeClock::now();
  const std::optional<bool> due = second.evaluate(two, b, std::chrono::seconds(3));
  const double waited = std::chrono::duration<double, std::milli>(AwakeClock::now() - start).count();
  held.signal(1);
  std::unique_lock lock(late->mutex);
  late->changed.wait_until(lock, AwakeClock::now() + std::chrono::seconds(5), [&] { return late->result.has_value(); });
  std::printf("order: a due evaluation behind another program's that is not due: %s after %.2f ms; that one then %s\n",
              due ? (*due ? "ran" : "failed") : "did not run", waited, late->result == true ? "ran" : "did not run");
}

kv::Layout poolLayout() { return {.attentionLayers = 1, .kvHeads = 8, .headDimension = 256, .format = kv::Format::Int8}; }
kv::Layout fullLayout() {
  kv::Layout layout = poolLayout();
  layout.kvHeads = ANE_ATTENTION_KV_HEADS;
  layout.headDimension = ANE_ATTENTION_HEAD_DIMENSION;
  layout.pageKvHeads = 8;
  layout.pageHeadDimension = 256;
  return layout;
}

// One full layer's attention of a chunk with and without the Neural Engine's
// pieces, over random INT8 pages, at each history, chunk and count of pieces:
// - the output rows lie within kError relative RMS of the GPU alone's, with
//   scores that spread by about 2 and by about 12 (maxima near 40, where a
//   step of FP16 is 1/32); no row is off by more than kRowError of its own;
// - commands of a layer each, one after another, and of four layers in one;
// - a history without a whole piece, a short chunk and a command not begun
//   take no piece; an evaluation that fails is reported and stops the split.
// The wall time of each is printed.
constexpr double kError = 0.01, kRowError = 0.05;

struct Layer final {
  metal::MetalBackend &backend;
  ops::ExecutionPlans operators;
  test::HostKvExtents pool;
  metal::MetalBuffer table, queries, partials, statistics;
  uint32_t entries;
  static constexpr uint32_t kRows = ops::AneAttention::kMaximumRows;
  static constexpr uint32_t kQueryHeads = ANE_ATTENTION_KV_HEADS * ANE_ATTENTION_GROUP;
  static constexpr uint32_t kWidth = kQueryHeads * ANE_ATTENTION_HEAD_DIMENSION;

  metal::MetalBuffer buffer(uint64_t bytes) const {
    metal::MetalBuffer made = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "ane attention test");
    std::memset(made.contents(), 0, made.sizeBytes());
    return made;
  }

  Layer(metal::MetalBackend &backend, uint32_t tokens, test::HostKvExtents::Geometry spread)
      : backend(backend), operators(backend.capabilities(), ops::Int8Activations::Off),
        pool(backend, poolLayout(), spread.extentPages, spread.extents), entries((tokens + 31) / 32) {
    std::mt19937_64 random(7);
    const std::vector<uint32_t> ids = test::HostKvExtents::mixedPages(spread, entries, 3);
    for (const uint32_t id : ids) {
      const auto spans = pool.layerSpans(id, 0);
      for (const std::span<std::byte> codes : {spans[SPLASH_KV_KEYS], spans[SPLASH_KV_VALUES]})
        for (size_t at = 0; at + 8 <= codes.size(); at += 8) {
          const uint64_t bits = random();
          std::memcpy(codes.data() + at, &bits, 8);
        }
      for (const std::span<std::byte> scales : {spans[SPLASH_KV_KEY_SCALES], spans[SPLASH_KV_VALUE_SCALES]})
        for (size_t at = 0; at + 4 <= scales.size(); at += 4) {
          const float scale = 0.008f * (1.0f + float(random() % 9) / 16);
          std::memcpy(scales.data() + at, &scale, 4);
        }
    }
    table = buffer(uint64_t{entries} * sizeof(SplashKvPage));
    pool.writeTable(ids, table);
    queries = buffer(uint64_t{kRows} * kWidth * 2);
    const ops::AttentionWorkspace workspace =
        ops::PagedAttention::workspace(ops::kAttentionSequenceSplits, kQueryHeads, fullLayout());
    partials = buffer(workspace.partialsBytes);
    statistics = buffer(workspace.statisticsBytes);
  }

  void ask(float scale) {
    std::mt19937_64 random(11);
    auto *values = static_cast<uint16_t *>(queries.contents());
    for (uint64_t at = 0; at < uint64_t{kRows} * kWidth; ++at)
      values[at] = test::floatToBf16(scale * (float(random() >> 40) / 0x1p23f - 1.0f));
  }

  // The layer's rows, `pieces` of the history on the Neural Engine.
  void encode(metal::CommandGraph &graph, ops::AneAttention *ane, uint32_t history, uint32_t rows,
              const metal::MetalBuffer &layoutRows, const metal::MetalBuffer &output) const {
    const uint32_t stride = (rows + 31) / 32 * 32, pieces = ane ? ane->pieces(history, rows) : 0,
                   taken = pieces * ANE_ATTENTION_PIECE_TOKENS, pages = taken / 32;
    const std::array sequences{ops::PagedAttention::chunkParams(history - taken, rows, stride, entries - pages)};
    const std::array histories{ops::AttentionHistory{pool.layer(0), {}}};
    const auto view = [&](uint32_t skip) {
      const uint64_t bytes = uint64_t{skip} * sizeof(SplashKvPage);
      return ops::laneTable({std::vector<metal::MetalBuffer>{backend.view(table, bytes, table.sizeBytes() - bytes)}});
    };
    const ops::AttentionPlan plan = operators.attention(
        sequences, kQueryHeads, fullLayout(), {partials.sizeBytes(), statistics.sizeBytes()}, ops::StepKind::Prefill, {});
    std::optional<ops::AttentionJoin> join;
    if (pieces) join = ane->add(graph, queries, rows, stride, view(0), pool.layer(0), pieces, history - taken);
    ops::PagedAttention::addAttention(graph, plan, queries, partials, statistics, sequences, view(pages), histories,
                                      {layoutRows, rows}, {{}, output}, {}, join ? &*join : nullptr);
  }
};

void split(metal::MetalBackend &backend) {
  constexpr uint32_t kMostHistory = 32768;
  const uint32_t tokens = kMostHistory + Layer::kRows;
  Layer layer(backend, tokens, test::HostKvExtents::spread((tokens + 31) / 32));
  const auto started = std::chrono::steady_clock::now();
  ops::AneAttention ane(backend);
  std::printf("split: started in %.2f s, %llu bytes, planned %llu; a piece for 1024, 1536 and 2048 rows takes %.1f, "
              "%.1f and %.1f ms\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
              static_cast<unsigned long long>(ane.bytes()),
              static_cast<unsigned long long>(ops::AneAttention::plannedBytes()), ane.pieceMilliseconds(1024),
              ane.pieceMilliseconds(1536), ane.pieceMilliseconds(2048));
  // The plan counts whole pages, of which the status word takes four bytes.
  require(ane.bytes() <= ops::AneAttention::plannedBytes() && ops::AneAttention::plannedBytes() - ane.bytes() < 16384,
          "the split allocates other bytes than planned");
  const metal::MetalBuffer alone = layer.buffer(uint64_t{Layer::kRows} * Layer::kWidth * 2),
                           shared = layer.buffer(alone.sizeBytes()), layoutRows = layer.buffer(sizeof(SplashLaneRows));
  const auto run = [&](ops::AneAttention *with, uint32_t history, uint32_t rows, const metal::MetalBuffer &output,
                       uint32_t layers = 1) {
    *static_cast<SplashLaneRows *>(layoutRows.contents()) = {0, rows};
    metal::CommandGraph graph;
    if (with) with->begin();
    for (uint32_t at = 0; at < layers; ++at) layer.encode(graph, with, history, rows, layoutRows, output);
    metal::CommandTicket ticket = backend.submitCommandAsync(graph.command());
    if (with) with->commit();
    return ticket.wait().wallSeconds * 1000.0;
  };
  const auto compare = [&](uint32_t rows, const std::string &what) {
    const auto *a = static_cast<const uint16_t *>(alone.contents()), *b = static_cast<const uint16_t *>(shared.contents());
    double error = 0, square = 0, worst = 0;
    for (uint32_t row = 0; row < rows * Layer::kQueryHeads; ++row) {
      double rowError = 0, rowSquare = 0;
      for (uint32_t d = 0; d < ANE_ATTENTION_HEAD_DIMENSION; ++d, ++a, ++b) {
        const double x = test::bf16ToFloat(*a), y = test::bf16ToFloat(*b);
        rowError += (x - y) * (x - y);
        rowSquare += x * x;
      }
      error += rowError, square += rowSquare;
      worst = std::max(worst, std::sqrt(rowError / rowSquare));
    }
    const double rms = std::sqrt(error / square);
    std::printf("split: %s: %.3f%% relative RMS from the GPU alone's, the worst row %.3f%%\n", what.c_str(), 100 * rms,
                100 * worst);
    require(rms <= kError && worst <= kRowError, what + ": the rows are not the GPU alone's");
  };
  for (const float scale : {0.15f, 0.9f}) {
    layer.ask(scale);
    for (const auto &[history, rows] : std::vector<std::pair<uint32_t, uint32_t>>{
             {4096, 2048}, {4097, 1024}, {5000, 1391}, {8192, 2048}, {12301, 1537}, {16384, 2048}}) {
      static_cast<void>(run(nullptr, history, rows, alone));
      for (uint32_t pieces = 1; pieces <= history / ANE_ATTENTION_PIECE_TOKENS; ++pieces) {
        ane.force(pieces);
        static_cast<void>(run(&ane, history, rows, shared));
        require(ane.finish(), "the split failed: " + ane.reason());
        compare(rows, "scale " + std::to_string(scale).substr(0, 4) + " history " + std::to_string(history) + " rows " +
                          std::to_string(rows) + " pieces " + std::to_string(pieces));
      }
    }
  }
  ane.force({});
  // Four layers a command, as a chunk of the model has them that read every
  // row; the pieces follow the rates.
  for (const uint32_t history : {8192U, 12288U, 16384U, 24576U, 32768U}) {
    double gpu = INFINITY, both = INFINITY;
    uint64_t pieces = 0;
    for (uint32_t repeat = 0; repeat < 3; ++repeat) {
      gpu = std::min(gpu, run(nullptr, history, 2048, alone, 4));
      const uint64_t before = ane.served().pieces;
      both = std::min(both, run(&ane, history, 2048, shared, 4));
      require(ane.finish(), "the split failed: " + ane.reason());
      pieces = ane.served().pieces - before;
    }
    std::printf("split: 4 layers of 2048 rows after %u tokens: the GPU alone %.1f ms, shared %.1f ms, %llu pieces; "
                "%.1f ms a piece, %.2f us a token of 2048 rows on the GPU\n",
                history, gpu, both, static_cast<unsigned long long>(pieces), ane.pieceMilliseconds(2048),
                2048e3 * ane.tokenMilliseconds());
    compare(2048, "4 layers after " + std::to_string(history));
  }
  ane.force(1);
  require(!ane.pieces(8192, 2048), "a command not begun takes a piece");
  ane.begin();
  require(!ane.pieces(4095, 2048) && !ane.pieces(8192, 1023) && ane.pieces(4096, 1024) == 1,
          "the split takes other chunks than it says");
  require(!ops::AneAttention::choose(4095, 2048, 55, 5e-6) && !ops::AneAttention::choose(4096, 2048, 80, 5e-6) &&
              ops::AneAttention::choose(16384, 2048, 55, 5e-6) == 2 &&
              ops::AneAttention::choose(40960, 2048, 55, 5e-6) == ANE_ATTENTION_PIECES &&
              !ops::AneAttention::choose(1U << 20, 2048, 55, 5e-6),
          "the split chooses other pieces");
  ane.failNext();
  static_cast<void>(run(&ane, 8192, 2048, shared));
  require(!ane.finish() && ane.retired(), "a failed evaluation went unnoticed");
  static_cast<void>(run(nullptr, 8192, 2048, alone));
  static_cast<void>(run(&ane, 8192, 2048, shared));
  require(ane.finish() && !std::memcmp(alone.contents(), shared.contents(), alone.sizeBytes()),
          "a stopped split is not the GPU alone's bits");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2 || argc == 3, "usage: ane-attention METALLIB [order|split]");
      const std::string mode = argc == 3 ? argv[2] : "";
      metal::MetalBackend backend(argv[1]);
      if (const auto why = ane::unavailable()) {
        std::printf("SKIP ane-attention: %s\n", why->c_str());
        return 0;
      }
      if (mode.empty() || mode == "order") order(backend);
      if (mode.empty() || mode == "split") split(backend);
      std::printf("PASS ane-attention\n");
      return 0;
    } catch (const std::exception &error) {
      std::fprintf(stderr, "FAIL ane-attention: %s\n", error.what());
      return 1;
    }
  }
}

// Times the draft's attention core (DraftAttention::addDecode) by lanes and splits, to fit its attention law: `layers`
// layers of distinct rings of random values in one command, every lane's cache at `cache` tokens.
//
//   draft-attention-sweep METALLIB [--lanes 1,2,4,8] [--splits 1,2,...,16]
//                         [--cache 4096] [--layers 5] [--rounds 15]
//
// Prints the median and least GPU microseconds a layer over `rounds` interleaved rounds. With --layers 20 the rings
// come from memory, as they do in a cycle.

#include "Sweep.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/DraftAttention.h"
#include "ops/DraftAttention.hpp"
#include "ops/KernelCalibration.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using splash::benchmark::bfloatRows;
using splash::benchmark::parseList;
using splash::benchmark::timeInterleaved;
using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::ComputeDispatch;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using namespace splash::ops;

namespace {

constexpr uint32_t kRows = SPLASH_DRAFT_QUERY_ROWS;
constexpr uint32_t kWindow = SPLASH_DRAFT_SLIDING_WINDOW;
constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;

struct Layer final {
  MetalBuffer queries;
  LaneTable rings;
  MetalBuffer queryKeys;
  MetalBuffer queryValues;
};

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2)
      throw std::invalid_argument("usage: draft-attention-sweep METALLIB [--lanes L,...] [--splits S,...] "
                                  "[--cache N] [--layers N] [--rounds N]");
    std::vector<uint32_t> laneCounts{1, 2, 4, 8};
    std::vector<uint32_t> splitCounts;
    for (uint32_t splits = 1; splits <= SPLASH_DRAFT_ATTENTION_MOST_SPLITS; ++splits) splitCounts.push_back(splits);
    uint32_t cache = 2 * kWindow, layers = 5, rounds = 15;
    for (int index = 2; index < argc; index += 2) {
      const std::string option = argv[index];
      if (index + 1 >= argc) throw std::invalid_argument(option + " takes a value");
      const std::string value = argv[index + 1];
      if (option == "--lanes") laneCounts = parseList(value, 1, kLanes, option);
      else if (option == "--splits") splitCounts = parseList(value, 1, SPLASH_DRAFT_ATTENTION_MOST_SPLITS, option);
      else if (option == "--cache") cache = static_cast<uint32_t>(std::stoul(value));
      else if (option == "--layers") layers = static_cast<uint32_t>(std::stoul(value));
      else if (option == "--rounds") rounds = static_cast<uint32_t>(std::stoul(value));
      else throw std::invalid_argument("unknown option " + option);
    }
    if (!layers || !rounds) throw std::invalid_argument("--layers and --rounds take at least 1");

    MetalBackend backend(argv[1]);
    const auto &device = backend.capabilities();
    const KernelCalibration calibration = KernelCalibration::of(device);
    const uint32_t cores = calibration.cores;
    std::cout << "device " << device.deviceName << ", " << cores << " GPU cores, cache " << cache << " tokens, "
              << layers << " layers a command, " << rounds << " rounds\n";

    constexpr uint32_t hidden = 2304;
    const DraftAttentionShape shape{hidden,
                                    draft_dynamic_width(hidden),
                                    draft_qkv_width(SPLASH_DRAFT_QUERY_HEADS, SPLASH_DRAFT_KV_HEADS),
                                    draft_attention_width(SPLASH_DRAFT_QUERY_HEADS),
                                    SPLASH_DRAFT_QUERY_HEADS,
                                    SPLASH_DRAFT_KV_HEADS,
                                    SPLASH_DRAFT_HEAD_DIMENSION};
    const uint64_t ringElements = uint64_t{SPLASH_DRAFT_KV_HEADS} * kWindow * SPLASH_DRAFT_HEAD_DIMENSION;
    // One ring tile past the ring, as the cycle's rings are followed by other
    // tensors: a tile read past it would not fault.
    const uint64_t tailElements = uint64_t{SPLASH_DRAFT_ATTENTION_TILE} * SPLASH_DRAFT_HEAD_DIMENSION;

    for (const uint32_t lanes : laneCounts) {
      const uint64_t queryBytes =
          DraftAttention::plan(shape, lanes, SPLASH_DRAFT_ATTENTION_MOST_SPLITS).workspace().groupedQueriesBytes;
      std::vector<Layer> stream(layers);
      for (uint32_t layer = 0; layer < layers; ++layer) {
        Layer &l = stream[layer];
        l.queries = bfloatRows(backend, queryBytes / 2, layer * 31 + lanes, "draft queries");
        std::vector<MetalBuffer> keys, values;
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          keys.push_back(bfloatRows(backend, ringElements + tailElements, layer * 977 + lane * 7 + 1, "draft keys"));
          values.push_back(
              bfloatRows(backend, ringElements + tailElements, layer * 977 + lane * 7 + 2, "draft values"));
        }
        l.rings = laneTable({keys, values});
        l.queryKeys = bfloatRows(backend, uint64_t{lanes} * SPLASH_DRAFT_KV_HEADS * kRows * SPLASH_DRAFT_HEAD_DIMENSION,
                                 layer * 13 + 3, "draft query keys");
        l.queryValues = bfloatRows(backend, uint64_t{lanes} * SPLASH_DRAFT_KV_HEADS * SPLASH_DRAFT_HEAD_DIMENSION * kRows,
                                   layer * 13 + 4, "draft query values");
      }
      const std::vector<uint32_t> cacheLengths(lanes, cache);
      std::vector<CommandGraph> graphs;
      std::vector<std::vector<ComputeDispatch>> commands;
      for (const uint32_t splits : splitCounts) {
        const DraftAttentionPlan plan = DraftAttention::plan(shape, lanes, splits);
        const MetalBuffer lengths =
            backend.allocateBuffer(sizeof(DraftAttentionBatchParams), BufferStorage::Shared, "draft attention lengths");
        DraftAttention::writeLengths(lengths, cacheLengths, plan);
        CommandGraph graph;
        for (const Layer &l : stream)
          DraftAttention::addDecode(graph, {l.queries, l.rings, l.queryKeys, l.queryValues}, lengths, plan);
        commands.emplace_back(graph.dispatches().begin(), graph.dispatches().end());
        graphs.push_back(std::move(graph));
      }
      const std::vector<std::vector<double>> microseconds = timeInterleaved(backend, commands, rounds, layers);
      for (size_t index = 0; index < splitCounts.size(); ++index) {
        const std::vector<double> &times = microseconds[index];
        std::printf("lanes %u splits %2u: median %8.1f us a layer, least %8.1f\n", lanes, splitCounts[index],
                    times[times.size() / 2], times.front());
      }
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "draft-attention-sweep: " << error.what() << '\n';
    return 1;
  }
}

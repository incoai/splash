// Times the draft selector's top-16 pass and the whole selector (DraftSelector::add) by lanes and shards, to fit
// DraftSelector::shards: each lane's seven proposal rows of random logits over Inkling-2-Mini's head.
//
//   draft-selector-sweep METALLIB [--lanes 1,2,4,8] [--shards 2,4,8,16,32]
//                        [--tokens 200058] [--stride 200064] [--repeats 4]
//                        [--rounds 15]
//
// Prints the median and least GPU microseconds a selection over `rounds` interleaved rounds, and the shards the law
// takes on this GPU.

#include "Sweep.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Sampling.h"
#include "ops/DraftSelector.hpp"
#include "ops/KernelCalibration.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <iterator>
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

constexpr uint32_t kPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
constexpr uint32_t kRank = SPLASH_DRAFT_SELECTOR_RANK;
constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
constexpr uint32_t kBlock = SPLASH_TARGET_VERIFY_ROWS;
constexpr uint32_t kChain = SPLASH_TREE_CHAIN_TOKENS;
constexpr uint32_t kAgreements = SPLASH_TREE_AGREEMENTS;
constexpr uint32_t kChildren = SPLASH_TREE_CHILDREN;

uint32_t nextRandom(uint64_t &state) {
  state = state * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<uint32_t>(state >> 33);
}

MetalBuffer zeroed(MetalBackend &backend, uint64_t bytes, const char *label) {
  MetalBuffer buffer = backend.allocateBuffer(std::max<uint64_t>(bytes, 4), BufferStorage::Shared, label);
  std::memset(buffer.contents(), 0, buffer.sizeBytes());
  return buffer;
}

// Logits of a peaked row: noise uniform in [-2, 2) with a few dozen tokens
// lifted, as a draft's rows are.
MetalBuffer logitRows(MetalBackend &backend, uint64_t rows, uint32_t stride, uint32_t tokens, uint64_t seed) {
  MetalBuffer buffer = backend.allocateBuffer(rows * stride * sizeof(float), BufferStorage::Shared, "draft logits");
  auto *values = static_cast<float *>(buffer.contents());
  uint64_t state = seed * 2654435761ULL + 1;
  for (uint64_t row = 0; row < rows; ++row) {
    float *r = values + row * stride;
    for (uint32_t column = 0; column < stride; ++column) {
      const float u = static_cast<float>(nextRandom(state) & 0xFFFF) / 65536.0F;
      r[column] = column < tokens ? 4.0F * (u - 0.5F) : INFINITY;
    }
    for (uint32_t lifted = 0; lifted < 48; ++lifted)
      r[nextRandom(state) % tokens] = 8.0F + static_cast<float>(nextRandom(state) % 1024) / 64.0F;
  }
  return buffer;
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2)
      throw std::invalid_argument("usage: draft-selector-sweep METALLIB [--lanes L,...] [--shards S,...] "
                                  "[--tokens N] [--stride N] [--repeats N] [--rounds N]");
    std::vector<uint32_t> laneCounts{1, 2, 4, 8};
    std::vector<uint32_t> shardCounts;
    for (uint32_t shards = 2; shards <= SPLASH_DRAFT_SAMPLING_MOST_SHARDS; shards *= 2) shardCounts.push_back(shards);
    uint32_t tokens = 200058, stride = 200064, repeats = 4, rounds = 15;
    for (int index = 2; index < argc; index += 2) {
      const std::string option = argv[index];
      if (index + 1 >= argc) throw std::invalid_argument(option + " takes a value");
      const std::string value = argv[index + 1];
      if (option == "--lanes") laneCounts = parseList(value, 1, kLanes, option);
      else if (option == "--shards") shardCounts = parseList(value, 2, SPLASH_DRAFT_SAMPLING_MOST_SHARDS, option);
      else if (option == "--tokens") tokens = static_cast<uint32_t>(std::stoul(value));
      else if (option == "--stride") stride = static_cast<uint32_t>(std::stoul(value));
      else if (option == "--repeats") repeats = static_cast<uint32_t>(std::stoul(value));
      else if (option == "--rounds") rounds = static_cast<uint32_t>(std::stoul(value));
      else throw std::invalid_argument("unknown option " + option);
    }
    if (!tokens || stride < tokens) throw std::invalid_argument("--stride holds at least --tokens columns");
    if (!repeats || !rounds) throw std::invalid_argument("--repeats and --rounds take at least 1");

    MetalBackend backend(argv[1]);
    const auto &device = backend.capabilities();
    const KernelCalibration calibration = KernelCalibration::of(device);
    const uint32_t cores = calibration.cores;
    std::cout << "device " << device.deviceName << ", " << cores << " GPU cores, " << tokens << " tokens in rows of "
              << stride << ", " << repeats << " selections a command, " << rounds << " rounds\n";

    const DraftSelector selector(tokens);
    const DraftCodebooks codebooks{bfloatRows(backend, uint64_t{tokens} * kRank, 1, "draft predecessor codebook"),
                                   bfloatRows(backend, uint64_t{tokens} * kRank, 2, "draft successor codebook")};
    for (const uint32_t lanes : laneCounts) {
      const DraftSelectorWorkspace workspace = DraftSelector::workspace(lanes * kPositions);
      const uint64_t treeRows = uint64_t{lanes} * kBlock;
      std::vector<DraftSelectorBuffers> selections;
      for (uint32_t repeat = 0; repeat < repeats; ++repeat)
        selections.push_back(
            {logitRows(backend, uint64_t{lanes} * kPositions, stride, tokens, uint64_t{lanes} * 131 + repeat),
             zeroed(backend, workspace.partialIdsBytes, "draft selector partial id"),
             zeroed(backend, workspace.partialValuesBytes, "draft selector partial value"),
             zeroed(backend, workspace.candidatesBytes, "draft candidate"),
             zeroed(backend, workspace.unaryBytes, "draft candidate score"),
             bfloatRows(backend, uint64_t{lanes} * kPositions * kRank, 3 + repeat, "draft selector hidden"),
             zeroed(backend, uint64_t{lanes} * kChain * sizeof(uint32_t), "draft tree chain token"),
             zeroed(backend, uint64_t{lanes} * kChain * kAgreements * sizeof(float), "draft tree chain rate"),
             zeroed(backend, treeRows * sizeof(uint32_t), "draft tree token"),
             zeroed(backend, treeRows * sizeof(TreeRow), "draft tree row"),
             zeroed(backend, treeRows * 2 * sizeof(float), "draft tree score"),
             zeroed(backend, uint64_t{lanes} * sizeof(uint32_t), "draft tree size"),
             zeroed(backend, treeRows * sizeof(float), "draft tree cap"),
             {}, {}, {}});
      std::vector<DraftTreeLane> trees;
      for (uint32_t lane = 0; lane < lanes; ++lane) trees.push_back({lane + 1, kBlock - 1, 0, kChildren});
      const uint32_t chosen = DraftSelector::shards(lanes, cores, kDraftTopThreadgroupsPerFourCores);
      const DraftLogits logits = DraftLogits::of({}, tokens, stride, lanes);
      // The top-16 pass alone, then the whole selector, at each shard count.
      std::vector<CommandGraph> selectors;
      std::vector<std::vector<ComputeDispatch>> commands;
      for (const uint32_t shards : shardCounts) {
        CommandGraph &whole = selectors.emplace_back();
        for (const DraftSelectorBuffers &buffers : selections)
          selector.add(whole, buffers, codebooks, logits, trees, shards);
        std::ranges::copy_if(whole.dispatches(), std::back_inserter(commands.emplace_back()), [](const auto &dispatch) {
          return dispatch.pipelineName == "draft_select_top16_sharded";
        });
        commands.emplace_back(whole.dispatches().begin(), whole.dispatches().end());
      }
      const std::vector<std::vector<double>> microseconds = timeInterleaved(backend, commands, rounds, repeats);
      for (size_t index = 0; index < shardCounts.size(); ++index) {
        const std::vector<double> &top = microseconds[2 * index], &whole = microseconds[2 * index + 1];
        std::printf("lanes %u shards %2u: top-16 median %7.1f us, least %7.1f; selector median %7.1f us, least %7.1f%s\n",
                    lanes, shardCounts[index], top[top.size() / 2], top.front(), whole[whole.size() / 2], whole.front(),
                    shardCounts[index] == chosen ? "  (law)" : "");
      }
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "draft-selector-sweep: " << error.what() << '\n';
    return 1;
  }
}

#import <Foundation/Foundation.h>
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"
#include <cassert>
#include <iostream>
#include "model/DSpine2Weights.hpp"

using namespace splash::model;
int main(int argc, char **argv) {
  @autoreleasepool {
    assert(argc == 3);
    try {
      DSpine2Weights weights(argv[1], SourceContents::Files);
      if (std::string_view(argv[2]) != "valid") {
        std::cerr << "accepted invalid checkpoint: " << argv[2] << '\n';
        return 1;
      }
      std::array<uint8_t, 2> value{};
      weights.read("layers.4.qsa_reader.q_proj.weight", 0, value);
      assert(value[0] == 0x80 && value[1] == 0x3f);
      weights.read("bridge.cluster_valid_mask", 262142, value);
      assert(value[0] == 1 && value[1] == 0);
      assert(weights.bytes() == 1217461496);
      std::cout << "244 bindings, BF16 and BOOL payload reads OK\n";
    } catch (const WeightStoreError &e) {
      if (std::string_view(argv[2]) == "valid" || std::string_view(e.what()).find(argv[2]) == std::string_view::npos) throw;
      std::cout << "rejected: " << e.what() << '\n';
    }
  }
}

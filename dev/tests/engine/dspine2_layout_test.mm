#import <Foundation/Foundation.h>
#include <cassert>
#include <stdexcept>
#include "model/ModelDescriptor.hpp"
#include "model/DSpine2Config.h"

int main(int argc, char **argv) {
  @autoreleasepool {
    NSData *data = [[NSFileHandle fileHandleWithStandardInput] readDataToEndOfFile];
    NSDictionary *config = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    assert([config[@"architectures"] isEqual:@[@"Qwen4DSpine2DraftModel"]]);
    auto layout = splash::model::readDSpine2Layout(config);
    assert(layout.qsaLayers.back() == 39 && layout.captureLayers.front() == 20);
    assert(layout.gdnLayers[2] == 34 && layout.gdnLayers[4] == 38);
    for (NSString *key in @[@"gdn_modes", @"qsa_target_layers", @"num_proposals"]) {
      NSMutableDictionary *bad = [config mutableCopy];
      NSMutableDictionary *inner = [bad[@"dspine2_config"] mutableCopy];
      inner[key] = @0;
      bad[@"dspine2_config"] = inner;
      try { (void)splash::model::readDSpine2Layout(bad); assert(false); }
      catch (const std::invalid_argument &) {}
    }
    puts("DSpine2 b8 layout and invalid mappings OK");
    assert(argc == 2);
    using namespace splash::model;
    SafetensorsCheckpoint checkpoint(argv[1], SourceContents::Headers);
    assert(checkpoint.names("").size() == 244);
    assert(checkpoint.require("bridge.core_ids").dtype == "I64");
    assert(checkpoint.require("bridge.cluster_valid_mask").dtype == "BOOL");
    assert(checkpoint.require("layers.0.qsa_reader.q_proj.weight").shape ==
           std::vector<uint64_t>({8192, 2048}));
    assert(!checkpoint.find("layers.2.gdn_reader.kv_proj.weight"));
    assert(checkpoint.require("layers.3.gdn_reader.kv_proj.weight").shape ==
           std::vector<uint64_t>({6144, 2048}));
    puts("244 native tensor headers; QSA, readonly vs WY GDN and bridge OK");
  }
}

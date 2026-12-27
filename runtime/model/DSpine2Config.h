#pragma once
#import <Foundation/Foundation.h>
#include "DSpine2.hpp"
#include <stdexcept>
#include <string>

namespace splash::model {
inline DSpine2Layout readDSpine2Layout(NSDictionary *config) {
  auto check = [](NSDictionary *object, NSDictionary *expected) {
    if (![object isKindOfClass:NSDictionary.class])
      throw std::invalid_argument("missing DSpine2 config");
    for (NSString *key in expected)
      if (![object[key] isEqual:expected[key]])
        throw std::invalid_argument(std::string("unsupported DSpine2 ") + key.UTF8String);
  };
  check(config, @{@"architectures": @[@"Qwen4DSpine2DraftModel"],
                  @"hidden_size": @2048, @"vocab_size": @248320, @"num_hidden_layers": @5,
                  @"intermediate_size": @6144, @"block_size": @8, @"num_proposals": @7,
                  @"num_attention_heads": @16, @"num_key_value_heads": @2, @"head_dim": @256,
                  @"is_causal": @YES, @"rope_theta": @10000000, @"partial_rotary_factor": @0.25});
  check(config[@"dspine2_config"], @{
    @"version": @2, @"block_size": @8, @"num_proposals": @7,
    @"target_layer_ids": @[@19, @23, @27, @31, @35],
    @"qsa_target_layers": @[@23, @27, @31, @35, @39],
    @"qsa_head_dim": @256, @"qsa_rotary_dim": @64, @"qsa_num_heads": @16,
    @"qsa_num_kv_heads": @2, @"enable_clsm_gdn": @YES, @"enable_qsp_bridge": @YES,
    @"gdn_layer_map": @[NSNull.null, NSNull.null, @34, @34, @38],
    @"gdn_modes": @[@"none", @"none", @"readonly", @"inblock_wy", @"inblock_wy"],
    @"tail_mode": @"causal_dual", @"qsp_core_k": @8192, @"qsp_num_clusters": @1024,
    @"qsp_cluster_cap": @256, @"aux_fusion_rank": @512, @"ctx_slot_rank": @512});
  return {};
}
}

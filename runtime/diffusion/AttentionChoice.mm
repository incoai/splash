#include "diffusion/AttentionChoice.hpp"

#include "diffusion/Attention.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <string>

namespace splash::diffusion {
namespace {

// ComfyUI's name for attention in int8. A mark that names another method asks for
// nothing that Splash has.
constexpr NSString *kInt8Method = @"comfy_kitchen_int8";

// Whether the checkpoint marks a block's attention, the module that holds its
// queries, for int8: by a JSON object, or one of an array of them.
bool asksForInt8(const model::SafetensorsCheckpoint &checkpoint, const BlockSource &block) {
  const std::string &queries = block.heads.front().module;
  const model::SourceTensor *tensor =
      checkpoint.find(queries.substr(0, queries.rfind('.')) + ".comfy_attention.config");
  if (!tensor || !tensor->bytes) return false;
  NSMutableData *stored = [NSMutableData dataWithLength:tensor->bytes];
  tensor->read(0, {static_cast<uint8_t *>(stored.mutableBytes), stored.length});
  id value = [NSJSONSerialization JSONObjectWithData:stored options:0 error:nil];
  NSArray *methods = [value isKindOfClass:[NSArray class]] ? value : value ? @[ value ] : @[];
  for (id method in methods)
    if ([method isKindOfClass:[NSDictionary class]] && [method[@"attention"] isEqual:kInt8Method]) return true;
  return false;
}

} // namespace

void chooseAttention(const metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
                     std::optional<Arithmetic> asked, std::span<BlockSource> blocks, BlockShape &shape) {
  const auto give = [&](const auto &int8) {
    for (BlockSource &block : blocks)
      block.attentionArithmetic = int8(block) ? Arithmetic::Int8 : Arithmetic::Bf16;
  };
  if (asked == Arithmetic::Bf16 || !backend.capabilities().hasMatrixUnits()) {
    give([](const BlockSource &) { return false; });
  } else {
    give([&](const BlockSource &block) { return asksForInt8(checkpoint, block); });
    if (asked && !int8Attentions(blocks)) give([](const BlockSource &) { return true; });
  }
  shape.int8Attention = int8Attentions(blocks) > 0;
  shape.bf16Attention = int8Attentions(blocks) < blocks.size();
}

size_t int8Attentions(std::span<const BlockSource> blocks) noexcept {
  return static_cast<size_t>(std::ranges::count(blocks, Arithmetic::Int8, &BlockSource::attentionArithmetic));
}

} // namespace splash::diffusion

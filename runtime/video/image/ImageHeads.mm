#include "video/image/ImageHeads.hpp"

#include "metal/abi/video/Layout.h"
#include "video/model/WeightFiles.hpp"

#import <Foundation/Foundation.h>

#include <stdexcept>

namespace splash::video::image {
namespace {

constexpr int64_t kD = H3_DIT_HIDDEN, kOut = kImageHeadOutputs;

// A manifest entry's string, or a throw naming it.
std::string text(NSDictionary *entry, NSString *key, const std::string &what) {
  id value = [entry isKindOfClass:[NSDictionary class]] ? entry[key] : nil;
  if (![value isKindOfClass:[NSString class]]) throw std::invalid_argument(what + " is not a string");
  return [(NSString *)value UTF8String];
}

} // namespace

ImageHeads ImageHeads::load(metal::MetalBackend &backend, const std::string &ditDir) {
  const std::string path = ditDir + "/manifest.json";
  NSDictionary *manifest = model::readManifest(path);
  NSDictionary *image = manifest[@"image"];
  NSDictionary *heads = [image isKindOfClass:[NSDictionary class]] ? image[@"heads"] : nil;
  if (![heads isKindOfClass:[NSDictionary class]]) throw std::invalid_argument(path + ": no image.heads entry");
  const std::string weightName = text(heads, @"weight", path + ": image.heads.weight");
  const std::string biasName = text(heads, @"bias", path + ": image.heads.bias");
  const model::SafetensorsCheckpoint checkpoint(ditDir);
  const model::SourceTensor &found = checkpoint.require(weightName);
  if (found.shape.size() != 3 || found.shape[0] < 1 || found.shape[0] > 64 || found.shape[1] != uint64_t(kOut) ||
      found.shape[2] != uint64_t(kD))
    throw std::invalid_argument(path + ": " + weightName + " is not [steps][96][5376]");
  const int64_t steps = static_cast<int64_t>(found.shape[0]);
  const model::SourceTensor &weight = model::tensor(checkpoint, weightName, "F32", {steps, kOut, kD});
  const model::SourceTensor &bias = model::tensor(checkpoint, biasName, "F32", {steps, kOut});
  ImageHeads h;
  h.count_ = static_cast<int32_t>(steps);
  h.weight_ = allocate(backend, weight.bytes, "image output heads");
  h.bias_ = allocate(backend, bias.bytes, "image output head biases");
  model::read(weight, h.weight_.contents());
  model::read(bias, h.bias_.contents());
  return h;
}

ImageHeads::ImageHeads(metal::MetalBackend &backend, const float *weight, const float *bias, int32_t count)
    : count_(count) {
  weight_ = upload(backend, weight, uint64_t(count) * kOut * kD * 4, "image output heads");
  bias_ = upload(backend, bias, uint64_t(count) * kOut * 4, "image output head biases");
}

BufferView ImageHeads::weight(int32_t step) const {
  return BufferView{weight_, uint64_t(step) * kOut * kD * 4};
}

BufferView ImageHeads::bias(int32_t step) const {
  return BufferView{bias_, uint64_t(step) * kOut * 4};
}

size_t ImageHeads::bytes() const { return weight_.sizeBytes() + bias_.sizeBytes(); }

} // namespace splash::video::image

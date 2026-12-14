#include "video/model/Adapter.hpp"

#include "metal/abi/video/Layout.h"
#include "video/model/DitWeights.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace splash::video::model {
namespace {

constexpr int64_t D = H3_DIT_HIDDEN, F = H3_DIT_FFN, C = H3_DIT_INNER, QKV = H3_DIT_QKV;
constexpr char kFormat[] = "h3-lora-v1";

struct Manifest {
  int32_t rank = 0;
  double scale = 1.0;
  std::string name;
};

Manifest readAdapterManifest(const std::filesystem::path &dir) {
  NSDictionary *m = readManifest(dir / "manifest.json");
  if (![m[@"format"] isEqual:[NSString stringWithUTF8String:kFormat]])
    throw std::invalid_argument((dir / "manifest.json").string() + ": not an adapter of format " + kFormat);
  Manifest out;
  const std::optional<int64_t> rank = integer(m[@"rank"]);
  NSNumber *scale = m[@"scale"];
  if (!rank || *rank <= 0 || *rank % 128 || ![scale isKindOfClass:[NSNumber class]])
    throw std::invalid_argument((dir / "manifest.json").string() + ": rank (a multiple of 128) and scale");
  if (*rank != 128) throw std::invalid_argument("the LoRA kernels take rank 128 adapters");
  out.rank = static_cast<int32_t>(*rank);
  out.scale = scale.doubleValue;
  NSString *name = m[@"name"];
  out.name = [name isKindOfClass:[NSString class]] ? name.UTF8String : dir.filename().string();
  return out;
}

} // namespace

std::vector<AdapterSpec> adapterSpecs(const std::filesystem::path &ditDir,
                                      const std::optional<std::vector<AdapterSpec>> &override) {
  if (override) return *override;
  @autoreleasepool {
    NSDictionary *m = readManifest(ditDir / "manifest.json");
    NSArray *list = m[@"adapters"];
    std::vector<AdapterSpec> out;
    if (!list) return out;
    if (![list isKindOfClass:[NSArray class]])
      throw std::invalid_argument((ditDir / "manifest.json").string() + ": adapters must be a list");
    for (id e in list) {
      // a converter's record of the adapters merged at conversion (VDN-H3: their names) is not a runtime adapter
      if (![e isKindOfClass:[NSDictionary class]]) continue;
      NSString *path = e[@"path"];
      NSNumber *scale = e[@"scale"];
      if (![path isKindOfClass:[NSString class]] || (scale && ![scale isKindOfClass:[NSNumber class]]))
        throw std::invalid_argument((ditDir / "manifest.json").string() + ": adapters are {path, scale}");
      std::filesystem::path p(path.UTF8String);
      out.push_back({p.is_absolute() ? p : ditDir / p, scale ? scale.doubleValue : 1.0});
    }
    return out;
  }
}

AdapterSpec parseAdapterSpec(const std::string &text) {
  const size_t colon = text.rfind(':');
  if (colon == std::string::npos || colon + 1 == text.size()) return {text, 1.0};
  char *end = nullptr;
  const double scale = std::strtod(text.c_str() + colon + 1, &end);
  if (end == text.c_str() + colon + 1 || *end) return {text, 1.0};  // a path with a colon
  return {text.substr(0, colon), scale};
}

std::unique_ptr<Adapter> Adapter::load(metal::MetalBackend &backend, const AdapterSpec &spec,
                                       const std::set<int> &qkfixBlocks, int32_t fc1Run) {
  auto out = std::unique_ptr<Adapter>(new Adapter());
  Manifest m;
  @autoreleasepool {
    m = readAdapterManifest(spec.path);
  }
  out->rank_ = m.rank;
  out->scale_ = static_cast<float>(m.scale * spec.scale);
  out->name_ = m.name;
  const SafetensorsCheckpoint checkpoint(spec.path);
  const int64_t r = m.rank;
  auto resident = [&](const std::string &name, const std::vector<int64_t> &shape) {
    const SourceTensor &source = tensor(checkpoint, name, "BF16", shape);
    metal::MetalBuffer buffer = allocate(backend, source.bytes, name);
    read(source, buffer.contents());
    out->residentBytes_ += buffer.sizeBytes();
    return buffer;
  };
  out->blocks_.resize(H3_DIT_BLOCKS);
  for (int i = 0; i < H3_DIT_BLOCKS; ++i) {
    AdapterBlock &b = out->blocks_[i];
    const std::string p = "blocks." + std::to_string(i) + ".lora.";
    b.qkv = {resident(p + "qkv.a", {3 * r, D}), resident(p + "qkv.b", {QKV, r}), 3, int32_t(QKV), int32_t(D)};
    b.out = {resident(p + "out.a", {r, C}), resident(p + "out.b", {D, r}), 1, int32_t(D), int32_t(C)};
    b.fc1 = {resident(p + "fc1.a", {r, D}), resident(p + "fc1.b", {2 * F, r}), 1, int32_t(2 * F), int32_t(D)};
    orderFc1Rows(b.fc1.b.contents(), uint64_t(r) * 2, fc1Run);
    b.fc2 = {resident(p + "fc2.a", {r, F}), resident(p + "fc2.b", {D, r}), 1, int32_t(D), int32_t(F)};
    if (qkfixBlocks.count(i)) b.qkvPlain = resident(p + "qkv.a_plain", {3 * r, D});
  }
  return out;
}

namespace {

// F32 -> bf16 bits, round to nearest even (torch's .to(torch.bfloat16)); NaN kept quiet.
uint16_t bfloat16Bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, 4);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((bits >> 16) | 0x40);
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

} // namespace

void Adapter::loadPlain(metal::MetalBackend &backend, const std::filesystem::path &vendorFile) {
  const SafetensorsCheckpoint checkpoint(vendorFile.parent_path());
  const int64_t r = rank_;
  std::vector<float> values;
  auto plain = [&](const std::vector<std::string> &names, int64_t K) {
    metal::MetalBuffer buffer = allocate(backend, uint64_t(names.size()) * r * K * 2, "lora A plain");
    auto *out = static_cast<uint16_t *>(buffer.contents());
    for (size_t s = 0; s < names.size(); ++s) {
      const SourceTensor &source = tensor(checkpoint, names[s], "F32", {r, K});
      values.resize(size_t(r * K));
      read(source, values.data());
      for (size_t i = 0; i < values.size(); ++i) out[s * size_t(r * K) + i] = bfloat16Bits(values[i]);
    }
    residentBytes_ += buffer.sizeBytes();
    return buffer;
  };
  for (int i = 0; i < H3_DIT_BLOCKS; ++i) {
    AdapterBlock &b = blocks_.at(i);
    const std::string p = "transformer_blocks." + std::to_string(i) + ".", a = ".lora_A.default.weight";
    b.qkvPlainAll = plain({p + "attn.to_q" + a, p + "attn.to_k" + a, p + "attn.to_v" + a}, D);
    b.outPlain = plain({p + "attn.to_out.0" + a}, C);
    b.fc1Plain = plain({p + "ff.net.0.proj" + a}, D);
    b.fc2Plain = plain({p + "ff.net.2" + a}, F);
    if (b.qkvPlain && std::memcmp(b.qkvPlain.contents(), b.qkvPlainAll.contents(), size_t(3 * r * D * 2)) != 0)
      throw std::runtime_error("the vendor LoRA's q / k / v A of block " + std::to_string(i) +
                               " differs from the adapter's qkv.a_plain: not the same adapter");
  }
}

void Adapter::freePlain() {
  for (AdapterBlock &b : blocks_)
    for (metal::MetalBuffer *buffer : {&b.qkvPlainAll, &b.outPlain, &b.fc1Plain, &b.fc2Plain})
      if (*buffer) {
        residentBytes_ -= buffer->sizeBytes();
        *buffer = metal::MetalBuffer{};
      }
}

std::vector<Adapter::RefinerBlock> Adapter::refiner(const AdapterSpec &spec, int blocks, float *scale) {
  Manifest m;
  @autoreleasepool {
    m = readAdapterManifest(spec.path);
  }
  *scale = static_cast<float>(m.scale * spec.scale);
  const SafetensorsCheckpoint checkpoint(spec.path);
  std::vector<RefinerBlock> out;
  if (!checkpoint.find("refiner.0.qkv.a")) return out;
  const int64_t r = m.rank;
  auto get = [&](const std::string &name, const std::vector<int64_t> &shape) {
    const SourceTensor &source = tensor(checkpoint, name, "BF16", shape);
    std::vector<uint16_t> v(source.bytes / 2);
    read(source, v.data());
    return v;
  };
  out.resize(blocks);
  for (int i = 0; i < blocks; ++i) {
    const std::string p = "refiner." + std::to_string(i) + ".";
    RefinerBlock &b = out[i];
    b.qkv = {get(p + "qkv.a", {3 * r, D}), get(p + "qkv.b", {QKV, 3 * r}), int32_t(3 * r)};
    b.out = {get(p + "out.a", {r, C}), get(p + "out.b", {D, r}), int32_t(r)};
    b.fc1 = {get(p + "fc1.a", {r, D}), get(p + "fc1.b", {2 * F, r}), int32_t(r)};
    b.fc2 = {get(p + "fc2.a", {r, F}), get(p + "fc2.b", {D, r}), int32_t(r)};
  }
  return out;
}

} // namespace splash::video::model

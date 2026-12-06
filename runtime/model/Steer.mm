#include "model/Steer.hpp"

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Steer.h"
#include "model/WeightSource.hpp"
#include "ops/Steer.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <Foundation/Foundation.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace splash::model {
namespace {

constexpr uint64_t kMaxSteerHeaderBytes = 64ULL << 20;
constexpr uint64_t kMaxSteerFileBytes = 4ULL << 30;
constexpr uint64_t kDigestChunkBytes = 1ULL << 20;

float parseStrictFloat(std::string_view text, std::string_view name) {
  if (text.empty() || std::isspace(static_cast<unsigned char>(text.front())))
    throw std::invalid_argument(std::string("--steer ") + std::string(name) + " requires a finite number");
  const std::string copy(text);
  errno = 0;
  char *end = nullptr;
  const float value = std::strtof(copy.c_str(), &end);
  if (errno == ERANGE || end != copy.c_str() + copy.size() || !std::isfinite(value))
    throw std::invalid_argument(std::string("--steer ") + std::string(name) + " requires a finite number");
  return value;
}

bool parseBoolFlag(std::string_view text, std::string_view name) {
  if (text == "0") return false;
  if (text == "1") return true;
  throw std::invalid_argument(std::string("--steer ") + std::string(name) + " requires 0 or 1");
}

uint32_t parsePositiveUint(NSString *value, std::string_view field) {
  if (![value isKindOfClass:[NSString class]])
    throw std::runtime_error(std::string("steer metadata requires string ") + std::string(field));
  const char *s = value.UTF8String;
  if (!s || !*s || std::isspace(static_cast<unsigned char>(*s)))
    throw std::runtime_error(std::string("steer metadata requires positive integer ") + std::string(field));
  errno = 0;
  char *end = nullptr;
  const unsigned long long parsed = std::strtoull(s, &end, 10);
  if (errno != 0 || *end != '\0' || parsed == 0 || parsed > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error(std::string("steer metadata requires positive integer ") + std::string(field));
  return static_cast<uint32_t>(parsed);
}

uint64_t parseJsonUint64(id value, std::string_view what) {
  if (![value isKindOfClass:[NSNumber class]])
    throw std::runtime_error(std::string("steer tensor header requires integer ") + std::string(what));
  const int64_t signedValue = [value longLongValue];
  if (signedValue < 0)
    throw std::runtime_error(std::string("steer tensor header requires nonnegative ") + std::string(what));
  return static_cast<uint64_t>(signedValue);
}

struct TensorSlice final {
  std::vector<uint64_t> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
};

struct SiteLayout final {
  bool present = false;
  uint32_t rank = 0;
  std::optional<TensorSlice> inTensor;
  std::optional<TensorSlice> outTensor;
  std::optional<TensorSlice> scaleTensor;
  bool scalePerRank = false;
};

enum class SteerFormat {
  Safetensors,
  RawF32,
};

struct ParsedSteerFile final {
  SteerFormat format = SteerFormat::Safetensors;
  uint64_t dataOffset = 0;
  bool metaPreserveNorm = false;
  SiteLayout attn;
  SiteLayout ffn;
};

SteerFormat steerFormatFor(const std::filesystem::path &path) {
  const std::string ext = path.extension().string();
  if (ext == ".safetensors") return SteerFormat::Safetensors;
  if (ext == ".f32") return SteerFormat::RawF32;
  throw std::runtime_error("--steer requires a .safetensors or .f32 file: " + path.string());
}

std::string computeSha256(const WeightSource &source) {
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  std::vector<uint8_t> buffer(std::min<uint64_t>(source.bytes(), kDigestChunkBytes));
  for (uint64_t pos = 0; pos < source.bytes(); pos += buffer.size()) {
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(buffer.size(), source.bytes() - pos));
    source.readFile(pos, std::span<uint8_t>(buffer.data(), chunk));
    CC_SHA256_Update(&ctx, buffer.data(), static_cast<CC_LONG>(chunk));
  }
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(digest, &ctx);
  std::string hex;
  hex.reserve(CC_SHA256_DIGEST_LENGTH * 2);
  for (unsigned char byte : digest)
    hex += std::format("{:02x}", byte);
  return hex;
}

ParsedSteerFile inspectSafetensors(const WeightSource &source, uint32_t layers, uint32_t hiddenSize) {
  const uint64_t totalBytes = source.bytes();
  if (totalBytes < 8 || totalBytes > kMaxSteerFileBytes)
    throw std::runtime_error("steer safetensors file size out of range: " + source.path().string());

  uint8_t lenBytes[8]{};
  source.readFile(0, lenBytes);
  uint64_t headerBytes = 0;
  for (int i = 0; i < 8; ++i)
    headerBytes |= static_cast<uint64_t>(lenBytes[i]) << (8 * i);
  if (headerBytes < 2 || headerBytes > kMaxSteerHeaderBytes || 8 + headerBytes > totalBytes)
    throw std::runtime_error("invalid steer safetensors header bounds: " + source.path().string());

  std::vector<uint8_t> jsonBytes(headerBytes);
  source.readFile(8, jsonBytes);
  NSError *error = nil;
  NSData *data = [NSData dataWithBytesNoCopy:jsonBytes.data() length:jsonBytes.size() freeWhenDone:NO];
  id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
  if (![root isKindOfClass:[NSDictionary class]])
    throw std::runtime_error("steer safetensors header is not valid JSON: " + source.path().string());

  NSDictionary *dict = static_cast<NSDictionary *>(root);
  id metaRaw = dict[@"__metadata__"];
  if (![metaRaw isKindOfClass:[NSDictionary class]])
    throw std::runtime_error("steer safetensors requires __metadata__: " + source.path().string());
  NSDictionary *meta = static_cast<NSDictionary *>(metaRaw);

  auto requireMetaStr = [&](NSString *key) -> std::string {
    id val = meta[key];
    if (![val isKindOfClass:[NSString class]])
      throw std::runtime_error(std::string("steer metadata missing string key: ") + key.UTF8String);
    return static_cast<NSString *>(val).UTF8String;
  };
  if (requireMetaStr(@"format") != "steer_v1")
    throw std::runtime_error("steer metadata format must be steer_v1: " + source.path().string());
  if (requireMetaStr(@"site") != "subblock")
    throw std::runtime_error("steer metadata site must be subblock: " + source.path().string());
  const uint32_t fileHidden = parsePositiveUint(meta[@"hidden_size"], "hidden_size");
  const uint32_t fileLayers = parsePositiveUint(meta[@"num_layers"], "num_layers");
  if (fileHidden != hiddenSize || fileLayers != layers)
    throw std::runtime_error("steer file dimensions (" + std::to_string(fileLayers) + "x" +
                             std::to_string(fileHidden) + ") do not match model (" + std::to_string(layers) + "x" +
                             std::to_string(hiddenSize) + ")");

  const std::string preserveStr = requireMetaStr(@"preserve_norm");
  ParsedSteerFile parsed;
  parsed.format = SteerFormat::Safetensors;
  parsed.dataOffset = 8 + headerBytes;
  parsed.metaPreserveNorm = parseBoolFlag(preserveStr, "metadata preserve_norm");

  const uint64_t dataRegionBytes = totalBytes - parsed.dataOffset;
  auto readSlice = [&](NSString *name) -> std::optional<TensorSlice> {
    id entryRaw = dict[name];
    if (!entryRaw) return std::nullopt;
    if (![entryRaw isKindOfClass:[NSDictionary class]])
      throw std::runtime_error(std::string("steer tensor entry must be object: ") + name.UTF8String);
    NSDictionary *entry = static_cast<NSDictionary *>(entryRaw);
    id dtype = entry[@"dtype"];
    if (![dtype isKindOfClass:[NSString class]] || ![static_cast<NSString *>(dtype) isEqualToString:@"F32"])
      throw std::runtime_error(std::string("steer tensor must be F32: ") + name.UTF8String);
    id shapeRaw = entry[@"shape"];
    id offsetsRaw = entry[@"data_offsets"];
    if (![shapeRaw isKindOfClass:[NSArray class]] || ![offsetsRaw isKindOfClass:[NSArray class]] ||
        [static_cast<NSArray *>(offsetsRaw) count] != 2)
      throw std::runtime_error(std::string("steer tensor requires shape and data_offsets: ") + name.UTF8String);
    TensorSlice slice;
    uint64_t numel = 1;
    for (id dim in static_cast<NSArray *>(shapeRaw)) {
      const uint64_t d = parseJsonUint64(dim, "shape");
      slice.shape.push_back(d);
      if (d == 0 || numel > std::numeric_limits<uint64_t>::max() / d)
        throw std::runtime_error(std::string("steer tensor shape overflow: ") + name.UTF8String);
      numel *= d;
    }
    NSArray *offsets = static_cast<NSArray *>(offsetsRaw);
    const uint64_t begin = parseJsonUint64(offsets[0], "data_offsets[0]");
    const uint64_t end = parseJsonUint64(offsets[1], "data_offsets[1]");
    if (end < begin || end > dataRegionBytes || (end - begin) != numel * sizeof(float))
      throw std::runtime_error(std::string("steer tensor byte range mismatch: ") + name.UTF8String);
    slice.offset = begin;
    slice.bytes = end - begin;
    return slice;
  };

  for (id keyRaw in dict) {
    if (![keyRaw isKindOfClass:[NSString class]])
      throw std::runtime_error("steer safetensors header key must be string");
    const std::string key = static_cast<NSString *>(keyRaw).UTF8String;
    if (key == "__metadata__" || key == "attn_in" || key == "attn_out" || key == "attn_scale" ||
        key == "ffn_in" || key == "ffn_out" || key == "ffn_scale")
      continue;
    throw std::runtime_error("unsupported tensor in steer safetensors: " + key);
  }

  auto buildSite = [&](NSString *inKey, NSString *outKey, NSString *scaleKey, const char *siteName) -> SiteLayout {
    SiteLayout site;
    site.inTensor = readSlice(inKey);
    site.outTensor = readSlice(outKey);
    site.scaleTensor = readSlice(scaleKey);
    if (!site.inTensor) {
      if (site.outTensor || site.scaleTensor)
        throw std::runtime_error(std::string("steer ") + siteName + " out/scale present without in tensor");
      return site;
    }
    if (site.inTensor->shape.size() != 3 || site.inTensor->shape[0] != layers ||
        site.inTensor->shape[2] != hiddenSize || site.inTensor->shape[1] == 0 ||
        site.inTensor->shape[1] > SPLASH_MAXIMUM_STEER_RANK)
      throw std::runtime_error(std::string("steer ") + siteName + "_in must have shape [num_layers, K, hidden_size]");
    site.present = true;
    site.rank = static_cast<uint32_t>(site.inTensor->shape[1]);
    if (site.outTensor && site.outTensor->shape != site.inTensor->shape)
      throw std::runtime_error(std::string("steer ") + siteName + "_out shape must match " + siteName + "_in");
    if (site.scaleTensor) {
      const auto &sShape = site.scaleTensor->shape;
      if (sShape == std::vector<uint64_t>{layers}) {
        site.scalePerRank = false;
      } else if (sShape == std::vector<uint64_t>{layers, site.rank}) {
        site.scalePerRank = true;
      } else {
        throw std::runtime_error(std::string("steer ") + siteName + "_scale must have shape [num_layers] or [num_layers, K]");
      }
    }
    return site;
  };

  parsed.attn = buildSite(@"attn_in", @"attn_out", @"attn_scale", "attn");
  parsed.ffn = buildSite(@"ffn_in", @"ffn_out", @"ffn_scale", "ffn");
  if (!parsed.attn.present && !parsed.ffn.present)
    throw std::runtime_error("steer safetensors contains neither attn_in nor ffn_in");
  return parsed;
}

ParsedSteerFile inspectSteerFile(const WeightSource &source, uint32_t layers, uint32_t hiddenSize) {
  if (steerFormatFor(source.path()) == SteerFormat::Safetensors)
    return inspectSafetensors(source, layers, hiddenSize);
  const uint64_t expectedBytes = uint64_t{layers} * hiddenSize * sizeof(float);
  if (source.bytes() != expectedBytes)
    throw std::runtime_error("raw .f32 steering file must hold " + std::to_string(expectedBytes) +
                             " bytes (layers * hidden_size * 4), got " + std::to_string(source.bytes()));
  ParsedSteerFile parsed;
  parsed.format = SteerFormat::RawF32;
  parsed.metaPreserveNorm = false;
  parsed.ffn.present = true;
  parsed.ffn.rank = 1;
  return parsed;
}

struct EffectiveScales final {
  float attnScale = 0.0f;
  float ffnScale = 0.0f;
  bool preserveNorm = false;
};

EffectiveScales effectiveScales(const SteerSpec &spec, const ParsedSteerFile &file) {
  const float baseScale = spec.scale.value_or(1.0f);
  if (file.format == SteerFormat::RawF32) {
    return {
        .attnScale = baseScale * spec.attn.value_or(0.0f),
        .ffnScale = baseScale * spec.ffn.value_or(1.0f),
        .preserveNorm = spec.preserveNorm.value_or(false),
    };
  }
  return {
      .attnScale = file.attn.present ? (baseScale * spec.attn.value_or(1.0f)) : 0.0f,
      .ffnScale = file.ffn.present ? (baseScale * spec.ffn.value_or(1.0f)) : 0.0f,
      .preserveNorm = spec.preserveNorm.value_or(file.metaPreserveNorm),
  };
}

void validateFiniteFloats(const float *values, uint64_t count, const char *what) {
  for (uint64_t i = 0; i < count; ++i) {
    if (!std::isfinite(values[i]))
      throw std::runtime_error(std::string("non-finite float in ") + what);
  }
}

metal::MetalBuffer uploadFloatSlice(metal::MetalBackend &backend, const WeightSource &source,
                                    uint64_t absoluteOffset, uint64_t byteCount, const char *label) {
  metal::MetalBuffer buf = backend.allocateBuffer(byteCount, metal::BufferStorage::Shared, label);
  source.readFile(absoluteOffset, std::span<uint8_t>(static_cast<uint8_t *>(buf.contents()), byteCount));
  validateFiniteFloats(static_cast<const float *>(buf.contents()), byteCount / sizeof(float), label);
  return buf;
}

class SteerBankImpl final : public SteerBank {
public:
  SteerBankImpl(uint32_t layers, uint32_t hiddenSize)
      : layers_(layers), hiddenSize_(hiddenSize) {}

  [[nodiscard]] uint32_t layers() const noexcept override { return layers_; }
  [[nodiscard]] uint32_t hiddenSize() const noexcept override { return hiddenSize_; }

  void addProject(metal::CommandGraph &graph, metal::MetalBuffer branch,
                  uint32_t rows, uint32_t layerIndex, bool attn) const override {
    if (layerIndex >= layers_)
      throw std::out_of_range("steer layer index out of range");
    const auto &entries = attn ? attnEntries_ : ffnEntries_;
    for (const Entry &entry : entries) {
      if (!entry.layerActive[layerIndex]) continue;
      ops::Steer::addProject(graph, branch, rows, hiddenSize_,
                             {entry.qRows, entry.pRows, entry.scales, entry.rank,
                              layerIndex * entry.rank * hiddenSize_,
                              layerIndex * entry.rank, entry.siteScale, entry.preserveNorm});
    }
  }

  struct Entry final {
    metal::MetalBuffer qRows;
    metal::MetalBuffer pRows;
    metal::MetalBuffer scales;
    uint32_t rank = 0;
    float siteScale = 0.0f;
    bool preserveNorm = false;
    std::vector<uint8_t> layerActive;
  };

  uint32_t layers_ = 0;
  uint32_t hiddenSize_ = 0;
  std::vector<Entry> attnEntries_;
  std::vector<Entry> ffnEntries_;
};

} // namespace

SteerSpec parseSteerSpec(std::string_view spec) {
  if (spec.empty())
    throw std::invalid_argument("--steer requires FILE[:scale=S,attn=A,ffn=F,norm=0|1]");
  const size_t lastSlash = spec.rfind('/');
  const size_t searchFrom = lastSlash == std::string_view::npos ? 0 : lastSlash + 1;
  const size_t colon = spec.find(':', searchFrom);

  SteerSpec parsed;
  if (colon == std::string_view::npos) {
    parsed.path = std::filesystem::path(spec);
    return parsed;
  }
  const std::string_view pathPart = spec.substr(0, colon);
  const std::string_view modsPart = spec.substr(colon + 1);
  if (pathPart.empty() || modsPart.empty())
    throw std::invalid_argument("--steer requires FILE[:scale=S,attn=A,ffn=F,norm=0|1]");
  parsed.path = std::filesystem::path(pathPart);

  std::unordered_set<std::string> seen;
  size_t pos = 0;
  while (pos <= modsPart.size()) {
    const size_t comma = modsPart.find(',', pos);
    const std::string_view token =
        comma == std::string_view::npos ? modsPart.substr(pos) : modsPart.substr(pos, comma - pos);
    const size_t eq = token.find('=');
    if (token.empty() || eq == std::string_view::npos || eq == 0 || eq + 1 == token.size())
      throw std::invalid_argument("--steer modifier must be key=value: " + std::string(token));
    const std::string key(token.substr(0, eq));
    const std::string_view val = token.substr(eq + 1);
    if (!seen.insert(key).second)
      throw std::invalid_argument("--steer duplicate modifier: " + key);
    if (key == "scale") {
      parsed.scale = parseStrictFloat(val, "scale");
    } else if (key == "attn") {
      parsed.attn = parseStrictFloat(val, "attn");
    } else if (key == "ffn") {
      parsed.ffn = parseStrictFloat(val, "ffn");
    } else if (key == "norm") {
      parsed.preserveNorm = parseBoolFlag(val, "norm");
    } else {
      throw std::invalid_argument("--steer unknown modifier: " + key);
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return parsed;
}

std::vector<SteerSpec> resolveSteerSpecs(
    std::span<const SteerSpec> specs, uint32_t layers, uint32_t hiddenSize) {
  std::vector<SteerSpec> resolved;
  resolved.reserve(specs.size());
  for (SteerSpec item : specs) {
    if (item.path.empty())
      throw std::invalid_argument("--steer path must not be empty");
    item.path = std::filesystem::absolute(item.path);
    if (!std::filesystem::is_regular_file(item.path))
      throw std::runtime_error("--steer file not found: " + item.path.string());
    const WeightSource source(item.path);
    static_cast<void>(inspectSteerFile(source, layers, hiddenSize));
    item.digest = computeSha256(source);
    resolved.push_back(std::move(item));
  }
  return resolved;
}

uint64_t steerImageBytes(std::span<const SteerSpec> specs, uint32_t layers, uint32_t hiddenSize) {
  uint64_t bytes = 0;
  for (const SteerSpec &spec : specs) {
    const WeightSource source(spec.path);
    const ParsedSteerFile file = inspectSteerFile(source, layers, hiddenSize);
    const EffectiveScales eff = effectiveScales(spec, file);
    if (file.format == SteerFormat::RawF32) {
      if (eff.attnScale != 0.0f || eff.ffnScale != 0.0f) {
        bytes += uint64_t{layers} * hiddenSize * sizeof(float);
        bytes += uint64_t{layers} * sizeof(float);
      }
      continue;
    }
    auto siteBytes = [&](const SiteLayout &site, float scale) -> uint64_t {
      if (!site.present || scale == 0.0f) return 0;
      uint64_t total = uint64_t{layers} * site.rank * hiddenSize * sizeof(float);
      if (site.outTensor) total *= 2;
      total += uint64_t{layers} * site.rank * sizeof(float);
      return total;
    };
    bytes += siteBytes(file.attn, eff.attnScale);
    bytes += siteBytes(file.ffn, eff.ffnScale);
  }
  return bytes;
}

std::shared_ptr<const SteerBank> loadSteerBank(
    metal::MetalBackend &backend, std::span<const SteerSpec> specs,
    uint32_t layers, uint32_t hiddenSize) {
  auto bank = std::make_shared<SteerBankImpl>(layers, hiddenSize);
  for (const SteerSpec &spec : specs) {
    const WeightSource source(spec.path);
    const ParsedSteerFile file = inspectSteerFile(source, layers, hiddenSize);
    const EffectiveScales eff = effectiveScales(spec, file);
    if (file.format == SteerFormat::RawF32) {
      if (eff.attnScale == 0.0f && eff.ffnScale == 0.0f) continue;
      metal::MetalBuffer vec = uploadFloatSlice(
          backend, source, 0, uint64_t{layers} * hiddenSize * sizeof(float), "steer.f32.vectors");
      metal::MetalBuffer scales = backend.allocateBuffer(
          uint64_t{layers} * sizeof(float), metal::BufferStorage::Shared, "steer.f32.scales");
      float *scaleDst = static_cast<float *>(scales.contents());
      std::fill(scaleDst, scaleDst + layers, 1.0f);
      const auto *vecVals = static_cast<const float *>(vec.contents());
      std::vector<uint8_t> layerActive(layers, 0);
      for (uint32_t l = 0; l < layers; ++l) {
        const float *row = vecVals + uint64_t{l} * hiddenSize;
        if (std::any_of(row, row + hiddenSize, [](float v) { return v != 0.0f; }))
          layerActive[l] = 1;
      }
      if (eff.attnScale != 0.0f)
        bank->attnEntries_.push_back({vec, vec, scales, 1u, eff.attnScale, eff.preserveNorm, layerActive});
      if (eff.ffnScale != 0.0f)
        bank->ffnEntries_.push_back({vec, vec, scales, 1u, eff.ffnScale, eff.preserveNorm, std::move(layerActive)});
      continue;
    }

    auto loadSite = [&](const SiteLayout &site, float siteScale, const char *tag,
                        std::vector<SteerBankImpl::Entry> &out) {
      if (!site.present || siteScale == 0.0f) return;
      metal::MetalBuffer qRows = uploadFloatSlice(
          backend, source, file.dataOffset + site.inTensor->offset, site.inTensor->bytes, tag);
      metal::MetalBuffer pRows = site.outTensor
          ? uploadFloatSlice(backend, source, file.dataOffset + site.outTensor->offset,
                             site.outTensor->bytes, tag)
          : qRows;
      const uint64_t scaleCount = uint64_t{layers} * site.rank;
      metal::MetalBuffer scales = backend.allocateBuffer(
          scaleCount * sizeof(float), metal::BufferStorage::Shared, "steer.scales");
      float *dst = static_cast<float *>(scales.contents());
      if (!site.scaleTensor) {
        std::fill(dst, dst + scaleCount, 1.0f);
      } else if (site.scalePerRank) {
        source.readFile(file.dataOffset + site.scaleTensor->offset,
                        std::span<uint8_t>(reinterpret_cast<uint8_t *>(dst), site.scaleTensor->bytes));
        validateFiniteFloats(dst, scaleCount, "steer scales");
      } else {
        std::vector<float> layerScales(layers);
        source.readFile(file.dataOffset + site.scaleTensor->offset,
                        std::span<uint8_t>(reinterpret_cast<uint8_t *>(layerScales.data()),
                                           site.scaleTensor->bytes));
        validateFiniteFloats(layerScales.data(), layers, "steer scales");
        for (uint32_t l = 0; l < layers; ++l)
          std::fill(dst + uint64_t{l} * site.rank, dst + uint64_t{l + 1} * site.rank, layerScales[l]);
      }
      std::vector<uint8_t> layerActive(layers, 0);
      for (uint32_t l = 0; l < layers; ++l) {
        const float *row = dst + uint64_t{l} * site.rank;
        if (std::any_of(row, row + site.rank, [](float v) { return v != 0.0f; }))
          layerActive[l] = 1;
      }
      out.push_back({std::move(qRows), std::move(pRows), std::move(scales),
                     site.rank, siteScale, eff.preserveNorm, std::move(layerActive)});
    };
    loadSite(file.attn, eff.attnScale, "steer.attn", bank->attnEntries_);
    loadSite(file.ffn, eff.ffnScale, "steer.ffn", bank->ffnEntries_);
  }
  return bank;
}

} // namespace splash::model

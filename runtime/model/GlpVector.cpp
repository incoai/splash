#include "model/GlpVector.hpp"

#include "model/GgufFile.hpp"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>

namespace splash::model {
namespace {

constexpr std::string_view kSpecUrl = "https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md";

// A direction must already be unit norm; fp32 producers round a little, and
// anything past this is a file this build refuses rather than renormalizes.
constexpr double kUnitNormTolerance = 1e-4;
// Pairwise |d_i . d_j| of an orthonormal rank-k basis.
constexpr double kOrthonormalTolerance = 1e-4;

// A file this build cannot apply, with the rule it broke and where the rule
// is written.
[[noreturn]] void refuse(const std::string &message) {
  throw GlpError(message + " (GLP spec: " + std::string(kSpecUrl) + ")");
}

// Whether the file's metadata holds `key` with any value type, arrays
// included (so a wrong-typed key is not silently absent or defaulted).
bool metadataHas(const GgufFile &file, std::string_view key) { return file.hasKey(key); }

std::string_view trim(std::string_view text) {
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' ||
                           text.front() == '\n'))
    text.remove_prefix(1);
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' ||
                           text.back() == '\n'))
    text.remove_suffix(1);
  return text;
}

std::vector<std::string_view> split(std::string_view text, char delimiter) {
  std::vector<std::string_view> parts;
  size_t start = 0;
  while (true) {
    const size_t at = text.find(delimiter, start);
    if (at == std::string_view::npos) {
      parts.push_back(text.substr(start));
      return parts;
    }
    parts.push_back(text.substr(start, at - start));
    start = at + 1;
  }
}

std::optional<float> parseFloat(std::string_view text) {
  text = trim(text);
  if (text.empty()) return std::nullopt;
  const std::string owned(text);
  errno = 0;
  char *end = nullptr;
  const float value = std::strtof(owned.c_str(), &end);
  if (end != owned.c_str() + owned.size() || errno == ERANGE || !std::isfinite(value)) return std::nullopt;
  return value;
}

std::optional<uint32_t> parseUnsigned(std::string_view text) {
  text = trim(text);
  if (text.empty()) return std::nullopt;
  uint32_t value = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) return std::nullopt;
  return value;
}

std::string lowercase(std::string_view text) {
  std::string result(text);
  for (char &author : result)
    if (author >= 'A' && author <= 'F') author = static_cast<char>(author - 'A' + 'a');
  return result;
}

bool isHex64(std::string_view text) {
  if (text.size() != 64) return false;
  for (const char value : text) {
    const bool digit = value >= '0' && value <= '9';
    const bool lower = value >= 'a' && value <= 'f';
    const bool upper = value >= 'A' && value <= 'F';
    if (!digit && !lower && !upper) return false;
  }
  return true;
}

void hashBytes(CC_SHA256_CTX &context, std::span<const uint8_t> bytes) {
  constexpr size_t kPieceBytes = size_t{1} << 30;
  for (size_t at = 0; at < bytes.size(); at += kPieceBytes)
    CC_SHA256_Update(&context, bytes.data() + at,
                     static_cast<CC_LONG>(std::min(kPieceBytes, bytes.size() - at)));
}

std::string sha256Hex(CC_SHA256_CTX &context) {
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(digest, &context);
  constexpr char digits[] = "0123456789abcdef";
  std::string result;
  result.reserve(2 * CC_SHA256_DIGEST_LENGTH);
  for (const unsigned char byte : digest) {
    result += digits[byte >> 4];
    result += digits[byte & 15];
  }
  return result;
}

std::string directionLabel(uint32_t layer, uint32_t index) {
  std::string label = "direction." + std::to_string(layer);
  if (index) label += "." + std::to_string(index);
  return label;
}

struct DirectionName final {
  uint32_t layer = 0;
  uint32_t index = 0;
  bool explicitIndex = false;
};

// direction.N -> (N, 0); direction.N.j -> (N, j), j >= 1. A leading zero is
// refused so that direction.01 cannot alias direction.1, and anything else is
// no direction name at all.
std::optional<DirectionName> parseDirectionName(std::string_view name) {
  constexpr std::string_view prefix = "direction.";
  if (!name.starts_with(prefix)) return std::nullopt;
  const std::string_view rest = name.substr(prefix.size());
  const size_t dot = rest.find('.');
  const std::string_view layerText = rest.substr(0, dot);
  const std::string_view indexText = dot == std::string_view::npos ? std::string_view{} : rest.substr(dot + 1);
  const auto number = [](std::string_view text, uint32_t &value) {
    if (text.empty() || (text.size() > 1 && text.front() == '0')) return false;
    uint32_t parsed = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) return false;
    value = parsed;
    return true;
  };
  DirectionName parsed;
  if (!number(layerText, parsed.layer)) return std::nullopt;
  if (dot != std::string_view::npos) {
    parsed.explicitIndex = true;
    if (!number(indexText, parsed.index)) return std::nullopt;
  }
  return parsed;
}

// The file's alpha_default, or the caller's override, as a finite float.
float readAlpha(const GgufMetadata &metadata, std::optional<float> override) {
  float alpha = 1.0F;
  if (const std::optional<double> value = metadata.floatValue("glp.alpha_default")) {
    if (!std::isfinite(*value) || std::abs(*value) > std::numeric_limits<float>::max())
      refuse("glp.alpha_default is not a finite float");
    alpha = static_cast<float>(*value);
  }
  if (override) {
    if (!std::isfinite(*override)) throw std::invalid_argument("GLP alpha override is not finite");
    alpha = *override;
  }
  return alpha;
}

std::vector<float> readDirScales(const GgufFile &file, uint32_t specVersion, uint32_t rank) {
  const GgufMetadata &metadata = file.metadata();
  std::vector<float> scales(rank, 1.0F);
  const std::optional<std::string> text = metadata.stringValue("glp.dir_scales");
  if (!text && metadataHas(file, "glp.dir_scales")) refuse("glp.dir_scales is not a string");
  if (!text) return scales;
  if (specVersion < 2) refuse("glp.dir_scales requires glp.spec_version 2");
  const std::vector<std::string_view> entries = split(*text, ',');
  if (entries.size() != rank)
    refuse("glp.dir_scales holds " + std::to_string(entries.size()) + " values, glp.rank is " +
           std::to_string(rank));
  for (uint32_t index = 0; index < rank; ++index) {
    const std::optional<float> value = parseFloat(entries[index]);
    if (!value) refuse("glp.dir_scales value '" + std::string(trim(entries[index])) + "' is not a finite float");
    scales[index] = *value;
  }
  return scales;
}

std::vector<float> readLayerScales(const GgufFile &file, uint32_t specVersion, uint32_t layers) {
  const GgufMetadata &metadata = file.metadata();
  std::vector<float> scales(layers, 1.0F);
  const std::optional<std::string> text = metadata.stringValue("glp.layer_scales");
  if (!text && metadataHas(file, "glp.layer_scales")) refuse("glp.layer_scales is not a string");
  if (!text) return scales;
  if (specVersion < 2) refuse("glp.layer_scales requires glp.spec_version 2");
  std::vector<bool> seen(layers, false);
  for (const std::string_view entry : split(*text, ',')) {
    const std::string_view trimmed = trim(entry);
    const size_t colon = trimmed.find(':');
    if (colon == std::string_view::npos || trimmed.find(':', colon + 1) != std::string_view::npos)
      refuse("glp.layer_scales entry '" + std::string(trimmed) + "' is not L:m");
    const std::optional<uint32_t> layer = parseUnsigned(trimmed.substr(0, colon));
    const std::optional<float> multiplier = parseFloat(trimmed.substr(colon + 1));
    if (!layer || !multiplier)
      refuse("glp.layer_scales entry '" + std::string(trimmed) + "' is not L:m with a finite multiplier");
    if (*layer >= layers)
      refuse("glp.layer_scales names layer " + std::to_string(*layer) + ", past the model's " +
             std::to_string(layers) + " layers");
    if (seen[*layer]) refuse("glp.layer_scales names layer " + std::to_string(*layer) + " twice");
    seen[*layer] = true;
    scales[*layer] = *multiplier;
  }
  return scales;
}

} // namespace

GlpVector GlpVector::load(const std::filesystem::path &path, uint32_t hidden, uint32_t layers,
                          std::optional<float> alpha, uint32_t streamWidth) {
  if (!hidden || !layers) throw std::invalid_argument("a GLP vector needs the model's hidden size and layers");
  try {
    const OpenGguf file({path});
    const GgufMetadata &metadata = file.file().metadata();

    // 1. The operation travels with the data. Absence means add, which this
    // build has no path for; an unknown value is fatal, never a fallback.
    const std::optional<std::string> mode = metadata.stringValue("glp.mode");
    if (!mode && metadataHas(file.file(), "glp.mode")) refuse("glp.mode is not a string");
    if (!mode)
      refuse("no glp.mode: a legacy llama.cpp additive control vector, which this build does not apply; "
             "re-export it as glp.mode=project");
    if (*mode == "add")
      refuse("glp.mode add (additive) is not implemented: this build applies project mode only "
             "(h <- h - alpha (h . d) d)");
    if (*mode != "project") refuse("glp.mode '" + *mode + "' not supported: this build implements project only");

    // 2. The contract version, which says how to read the rest.
    const std::optional<uint64_t> spec = metadata.unsignedValue("glp.spec_version");
    if (!spec && metadataHas(file.file(), "glp.spec_version"))
      refuse("glp.spec_version is not an unsigned integer");
    if (!spec) refuse("glp.spec_version is missing: this build implements 1, 2 and 3");
    if (*spec < 1 || *spec > 3)
      refuse("glp.spec_version " + std::to_string(*spec) + " not supported: this build implements 1, 2 and 3");
    const uint32_t specVersion = static_cast<uint32_t>(*spec);

    // 3. The apply site. A vector is calibrated for one site; applying it at
    // another degrades silently, so a mismatch is fatal.
    const std::optional<std::string> hookValue = metadata.stringValue("glp.hook_point");
    if (!hookValue && metadataHas(file.file(), "glp.hook_point")) refuse("glp.hook_point is not a string");
    const std::string hookText = hookValue.value_or("residual_stream_post_layer");
    GlpHookPoint hookPoint = GlpHookPoint::ResidualStreamPostLayer;
    if (hookText == "residual_stream_post_layer") {
      hookPoint = GlpHookPoint::ResidualStreamPostLayer;
    } else if (hookText == "hc_fold_pre_engram") {
      if (specVersion < 3)
        refuse("glp.hook_point hc_fold_pre_engram requires glp.spec_version 3, not " + std::to_string(specVersion));
      hookPoint = GlpHookPoint::HcFoldPreEngram;
    } else if (hookText == "ffn_out_pre_residual" || hookText == "attn_out_pre_residual") {
      refuse("glp.hook_point '" + hookText +
             "' is not applied by this build: it applies residual_stream_post_layer and hc_fold_pre_engram");
    } else {
      refuse("glp.hook_point '" + hookText +
             "' not supported: this build applies residual_stream_post_layer and hc_fold_pre_engram");
    }

    // The direction width each site's tensors hold: the residual stream's
    // complete row at the post-layer site, the mean over its copies at an hc
    // fold. A target without a streamWidth passes hidden alone.
    const uint32_t directionWidth =
        hookPoint == GlpHookPoint::ResidualStreamPostLayer && streamWidth ? streamWidth : hidden;

    // 4. Rank and the alpha-scaling keys. Rank > 1 and both scales are version
    // 2+; a version-1 reader would otherwise apply them with the wrong alphas.
    uint32_t rank = 1;
    if (const std::optional<uint64_t> rankValue = metadata.unsignedValue("glp.rank"); rankValue) {
      if (*rankValue == 0) refuse("glp.rank 0 is invalid: the rank is 1 or more");
      if (*rankValue > std::numeric_limits<uint32_t>::max())
        refuse("glp.rank " + std::to_string(*rankValue) + " is too large");
      rank = static_cast<uint32_t>(*rankValue);
    } else if (metadataHas(file.file(), "glp.rank")) {
      refuse("glp.rank is not an unsigned integer");
    }
    if (rank > 1 && specVersion < 2)
      refuse("glp.rank " + std::to_string(rank) + " requires glp.spec_version 2, not " +
             std::to_string(specVersion));
    const std::vector<float> dirScales = readDirScales(file.file(), specVersion, rank);
    const std::vector<float> layerScales = readLayerScales(file.file(), specVersion, layers);

    const std::optional<uint64_t> orthonormalValue = metadata.unsignedValue("glp.orthonormal");
    if (!orthonormalValue && metadataHas(file.file(), "glp.orthonormal"))
      refuse("glp.orthonormal is not a boolean");
    if (orthonormalValue && *orthonormalValue > 1) refuse("glp.orthonormal is not a boolean");
    const bool orthonormal = orthonormalValue.value_or(0) == 1;

    const float strength = readAlpha(metadata, alpha);

    // 5. The directions. Every tensor is F32, 1-D, the site's direction width;
    // names are direction.N (j=0) and direction.N.j (j>=1), contiguous 0..k-1
    // for every steered layer.
    const std::vector<GgufTensor> &tensors = file.file().tensors();
    if (tensors.empty()) refuse("holds no direction.N tensors");
    struct Entry final {
      DirectionName name;
      const GgufTensor *tensor = nullptr;
    };
    std::vector<Entry> entries;
    entries.reserve(tensors.size());
    std::map<std::pair<uint32_t, uint32_t>, const GgufTensor *> seen;
    for (const GgufTensor &tensor : tensors) {
      const std::optional<DirectionName> name = parseDirectionName(tensor.name);
      if (!name) refuse("unexpected tensor '" + tensor.name + "': a GLP file holds direction.N tensors only");
      if (name->explicitIndex && name->index == 0)
        refuse("tensor '" + tensor.name + "' is not direction.N.j with j >= 1: direction.N is direction 0");
      if (name->layer == 0 && hookPoint == GlpHookPoint::HcFoldPreEngram)
        refuse("direction.0 is invalid for glp.hook_point hc_fold_pre_engram: layer 0's FFN write does not fold "
               "through this path");
      const std::string label = directionLabel(name->layer, name->index);
      if (name->layer > layers)
        refuse(label + " applies past the model's " + std::to_string(layers) + " layers");
      if (name->index > 0 && specVersion < 2)
        refuse(label + " requires glp.spec_version 2, not " + std::to_string(specVersion));
      if (name->index > 0 && rank == 1)
        refuse("tensor '" + tensor.name + "' is direction " + std::to_string(name->index) + " of layer " +
               std::to_string(name->layer) + ", but glp.rank is 1");
      if (name->index >= rank)
        refuse("tensor '" + tensor.name + "' is direction " + std::to_string(name->index) + " of layer " +
               std::to_string(name->layer) + ", past glp.rank " + std::to_string(rank));
      if (tensor.type != ggml::kF32) refuse(label + " is " + ggmlTypeName(tensor.type) + ", not F32");
      if (tensor.dims.size() != 1) refuse(label + " is not 1-D");
      if (tensor.dims[0] != directionWidth)
        refuse(label + " holds " + std::to_string(tensor.dims[0]) + " values, the model's " +
               (hookPoint == GlpHookPoint::ResidualStreamPostLayer && directionWidth != hidden
                    ? "residual stream width"
                    : "hidden size") +
               " is " + std::to_string(directionWidth));
      const auto key = std::pair{name->layer, name->index};
      if (!seen.emplace(key, &tensor).second) refuse(label + " appears twice");
      entries.push_back({*name, &tensor});
    }
    std::sort(entries.begin(), entries.end(), [](const Entry &left, const Entry &right) {
      return std::tie(left.name.layer, left.name.index) < std::tie(right.name.layer, right.name.index);
    });
    for (size_t first = 0; first < entries.size();) {
      const uint32_t layer = entries[first].name.layer;
      size_t end = first;
      while (end < entries.size() && entries[end].name.layer == layer) ++end;
      for (uint32_t index = 0; index < rank; ++index) {
        if (first + index >= end || entries[first + index].name.index != index)
          refuse("layer " + std::to_string(layer) + " is missing " + directionLabel(layer, index) +
                 ": a rank-" + std::to_string(rank) + " layer holds contiguous directions 0.." +
                 std::to_string(rank - 1));
      }
      first = end;
    }

    const std::optional<std::string> declaredHashText = metadata.stringValue("glp.content_sha256");
    if (!declaredHashText && metadataHas(file.file(), "glp.content_sha256"))
      refuse("glp.content_sha256 is not a string");
    std::optional<std::string> declaredHash;
    if (declaredHashText) {
      if (!isHex64(*declaredHashText))
        refuse("glp.content_sha256 is not a 64-character hex SHA-256: '" + *declaredHashText + "'");
      declaredHash = *declaredHashText;
    }
    CC_SHA256_CTX sha;
    if (declaredHash) CC_SHA256_Init(&sha);

    std::vector<std::vector<float>> loaded(size_t{layers} + 1);
    for (const Entry &entry : entries) {
      const uint32_t layer = entry.name.layer, index = entry.name.index;
      const std::string label = directionLabel(layer, index);
      const GgufTensor &tensor = *entry.tensor;
      std::vector<float> values(directionWidth);
      file.file().source(tensor.file).readData(
          tensor.offset,
          std::span<uint8_t>(reinterpret_cast<uint8_t *>(values.data()),
                             uint64_t{directionWidth} * sizeof(float)));
      if (declaredHash)
        hashBytes(sha, std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(values.data()),
                                                uint64_t{directionWidth} * sizeof(float)));
      double squares = 0.0;
      for (const float value : values) {
        if (!std::isfinite(value)) refuse(label + " holds a non-finite value");
        squares += double{value} * value;
      }
      const double norm = std::sqrt(squares);
      if (!(std::abs(norm - 1.0) <= kUnitNormTolerance))
        refuse(label + " has norm " + std::to_string(norm) +
               ", not 1: GLP directions are unit norm and are not renormalized on load");
      std::vector<float> &layerDirections = loaded[layer];
      if (layerDirections.empty()) layerDirections.assign(uint64_t{rank} * directionWidth, 0.0F);
      std::copy(values.begin(), values.end(), layerDirections.begin() + uint64_t{index} * directionWidth);
    }

    if (declaredHash) {
      const std::string computed = sha256Hex(sha);
      if (lowercase(*declaredHash) != computed)
        refuse("glp.content_sha256 mismatch: the file declares " + *declaredHash +
               ", the direction tensor bytes hash to " + computed);
    }

    if (rank > 1) {
      if (!orthonormalValue)
        refuse("glp.orthonormal is required for rank " + std::to_string(rank) +
               ": a rank-k basis must declare and pass the orthonormality check");
      if (!orthonormal)
        refuse("glp.orthonormal is false: a rank-" + std::to_string(rank) + " basis must be orthonormal");
      for (uint32_t layer = 0; layer <= layers; ++layer) {
        const std::vector<float> &layerDirections = loaded[layer];
        if (layerDirections.empty()) continue;
        for (uint32_t first = 0; first < rank; ++first)
          for (uint32_t second = first + 1; second < rank; ++second) {
            double dot = 0.0;
            for (uint32_t column = 0; column < directionWidth; ++column)
              dot += double{layerDirections[uint64_t{first} * directionWidth + column]} *
                     layerDirections[uint64_t{second} * directionWidth + column];
            if (std::abs(dot) > kOrthonormalTolerance)
              refuse("directions " + std::to_string(first) + " and " + std::to_string(second) + " of layer " +
                     std::to_string(layer) + " are not orthonormal (dot = " + std::to_string(dot) + ")");
          }
      }
    }

    GlpVector vector;
    vector.alpha = strength;
    vector.hidden = directionWidth;
    vector.layers = layers;
    vector.specVersion = specVersion;
    vector.hookPoint = hookPoint;
    vector.rank = rank;
    vector.orthonormal = orthonormal;
    vector.dirScales = dirScales;
    vector.layerScales = layerScales;
    vector.directions.resize(layers);
    for (uint32_t layer = 0; layer < layers; ++layer) vector.directions[layer] = std::move(loaded[layer]);
    vector.baseModel = metadata.stringValue("glp.base_model").value_or("");
    vector.baseRevision = metadata.stringValue("glp.base_revision").value_or("");
    vector.contentSha256 = declaredHash.value_or("");
    return vector;
  } catch (const GgufError &error) {
    throw GlpError(std::string("not a GGUF v3 control vector: ") + error.what());
  }
}

GlpVector GlpVector::withLayers(uint32_t first, uint32_t last) const {
  if (first > last || last >= layers)
    throw GlpError("--steer-layers " + std::to_string(first) + "-" + std::to_string(last) +
                   " is not a range of the model's layers 0-" + std::to_string(layers - 1));
  GlpVector kept = *this;
  for (uint32_t layer = 0; layer < kept.directions.size(); ++layer)
    if (layer < first || layer > last) kept.directions[layer].clear();
  if (kept.steeredLayers().empty())
    throw GlpError("--steer-layers " + std::to_string(first) + "-" + std::to_string(last) +
                   " holds none of the layers the file steers");
  return kept;
}

uint64_t GlpVector::identity() const {
  // FNV-1a over the bytes the start applies: alpha, the scales, and each
  // steered layer's number and directions.
  uint64_t hash = 0xcbf29ce484222325ULL;
  const auto add = [&hash](const void *bytes, size_t size) {
    const auto *values = static_cast<const unsigned char *>(bytes);
    for (size_t index = 0; index < size; ++index) {
      hash ^= values[index];
      hash *= 0x100000001b3ULL;
    }
  };
  add(&alpha, sizeof alpha);
  add(dirScales.data(), dirScales.size() * sizeof(float));
  add(layerScales.data(), layerScales.size() * sizeof(float));
  for (uint32_t layer = 0; layer < directions.size(); ++layer) {
    if (directions[layer].empty()) continue;
    add(&layer, sizeof layer);
    add(directions[layer].data(), directions[layer].size() * sizeof(float));
  }
  return hash;
}

std::vector<uint32_t> GlpVector::steeredLayers() const {
  std::vector<uint32_t> steered;
  for (uint32_t layer = 0; layer < directions.size(); ++layer)
    if (!directions[layer].empty()) steered.push_back(layer);
  return steered;
}

float GlpVector::alphaFor(uint32_t layer, uint32_t index) const {
  if (layer >= layers) throw std::out_of_range("GLP layer");
  if (index >= rank) throw std::out_of_range("GLP direction");
  const float directionScale = index < dirScales.size() ? dirScales[index] : 1.0F;
  const float layerScale = layer < layerScales.size() ? layerScales[layer] : 1.0F;
  return alpha * directionScale * layerScale;
}

std::span<const float> GlpVector::direction(uint32_t layer, uint32_t index) const {
  if (layer >= directions.size() || index >= rank || directions[layer].empty()) return {};
  return std::span<const float>(directions[layer].data() + uint64_t{index} * hidden, hidden);
}

} // namespace splash::model

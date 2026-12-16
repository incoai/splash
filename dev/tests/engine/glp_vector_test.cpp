// The GLP reader (model/GlpVector.hpp): synthetic GLP GGUFs of spec_version 1,
// 2 and 3, as the producer writes them, parsed and checked against the model's
// hidden size and layers, and every refusal path. The fixture
// dev/tests/fixtures/glp/synthetic-glp.gguf is a real producer's file (the GLP
// writer's GGUF v3 layout), which the producer's own inspect accepts.

#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "model/GlpVector.hpp"
#include "model/GgufFile.hpp"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
namespace gguf = splash::test::gguf;
using splash::model::GlpError;
using splash::model::GlpHookPoint;
using splash::model::GlpVector;
using splash::test::rejects;
using splash::test::require;

constexpr uint32_t kHidden = 8, kLayers = 4;

gguf::Tensor f32Tensor(std::string name, std::vector<uint64_t> dims, const std::vector<float> &values) {
  gguf::Bytes data;
  for (const float value : values) gguf::append<float>(data, value);
  return {std::move(name), std::move(dims), splash::model::ggml::kF32, std::move(data)};
}

// A unit-norm axis direction of `width` values: axis 0 and axis 1 are
// orthonormal.
gguf::Tensor directionOfWidth(std::string name, uint32_t width, uint32_t axis = 0, float scale = 1.0F) {
  std::vector<float> values(width, 0.0F);
  values[axis] = scale;
  return f32Tensor(std::move(name), {width}, values);
}

// A unit-norm axis direction at the model's hidden width.
gguf::Tensor direction(std::string name, uint32_t axis = 0, float scale = 1.0F) {
  return directionOfWidth(std::move(name), kHidden, axis, scale);
}

// A unit-norm direction from raw components (the rest zero).
gguf::Tensor unitDirection(std::string name, std::vector<double> raw) {
  double squares = 0.0;
  for (const double value : raw) squares += value * value;
  const double norm = std::sqrt(squares);
  std::vector<float> values(kHidden, 0.0F);
  for (size_t index = 0; index < raw.size() && index < kHidden; ++index)
    values[index] = static_cast<float>(raw[index] / norm);
  return f32Tensor(std::move(name), {kHidden}, values);
}

std::string tensorHash(const std::vector<gguf::Tensor> &ordered) {
  CC_SHA256_CTX context;
  CC_SHA256_Init(&context);
  for (const gguf::Tensor &tensor : ordered)
    CC_SHA256_Update(&context, tensor.data.data(), static_cast<CC_LONG>(tensor.data.size()));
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

// The metadata of a v1 project file at the post-layer residual stream.
std::vector<gguf::Key> keys() {
  return {gguf::stringKey("glp.mode", "project"),
          gguf::uint32Key("glp.spec_version", 1),
          gguf::stringKey("glp.hook_point", "residual_stream_post_layer"),
          gguf::uint32Key("glp.rank", 1),
          gguf::float32Key("glp.alpha_default", 4.0F),
          gguf::stringKey("glp.base_model", "splash/synthetic"),
          gguf::stringKey("glp.base_revision", "0123456789abcdef")};
}

// `keys` with the value of `name` replaced, or the key removed when `value`
// is null.
std::vector<gguf::Key> with(std::vector<gguf::Key> fileKeys, std::string_view name,
                            const std::optional<gguf::Key> &value) {
  std::erase_if(fileKeys, [&](const gguf::Key &key) { return key.name == name; });
  if (value) fileKeys.push_back(*value);
  return fileKeys;
}

std::vector<gguf::Key> withHash(std::vector<gguf::Key> fileKeys,
                                const std::vector<gguf::Tensor> &canonicalTensors) {
  return with(std::move(fileKeys), "glp.content_sha256",
              gguf::stringKey("glp.content_sha256", tensorHash(canonicalTensors)));
}

std::filesystem::path write(const std::filesystem::path &directory, const std::string &name,
                            const std::vector<gguf::Key> &fileKeys, const std::vector<gguf::Tensor> &tensors) {
  const std::filesystem::path path = directory / (name + ".gguf");
  splash::test::writeFile(path, gguf::file(fileKeys, tensors));
  return path;
}

// A v1 project file's directions, checked without renormalization, and its
// metadata.
void checkProject(const std::filesystem::path &directory) {
  const auto path = write(directory, "project", keys(), {direction("direction.1", 0), direction("direction.3", 1)});
  const GlpVector vector = GlpVector::load(path, kHidden, kLayers);
  require(vector.alpha == 4.0F && vector.hidden == kHidden && vector.layers == kLayers,
          "a project file's alpha or geometry changed");
  require(vector.specVersion == 1 && vector.hookPoint == GlpHookPoint::ResidualStreamPostLayer && vector.rank == 1,
          "a v1 project file's contract metadata changed");
  require(vector.directions.size() == kLayers, "a project file's layer count changed");
  require(vector.direction(0, 0).empty() && vector.direction(1, 0).size() == kHidden &&
              vector.direction(2, 0).empty() && vector.direction(3, 0).size() == kHidden,
          "direction.N did not land at layer N");
  require(vector.steeredLayers() == std::vector<uint32_t>{1, 3}, "a project file's steered layers changed");
  for (const uint32_t layer : {1U, 3U}) {
    double squares = 0.0;
    for (const float value : vector.direction(layer, 0)) squares += double{value} * value;
    require(std::abs(std::sqrt(squares) - 1.0) < 1e-6, "a direction is not unit norm after loading");
  }
  require(vector.direction(1, 0)[0] == 1.0F && vector.direction(3, 0)[1] == 1.0F,
          "the loaded direction did not keep its exact bytes");
  require(vector.baseModel == "splash/synthetic" && vector.baseRevision == "0123456789abcdef" &&
              vector.contentSha256.empty(),
          "a project file's provenance changed");
  // The caller's alpha replaces alpha_default.
  require(GlpVector::load(path, kHidden, kLayers, 0.5F).alpha == 0.5F, "the alpha override did not apply");

  // The v1 defaults: no hook_point is the post-layer stream, no rank is 1, no
  // alpha_default is 1.0.
  const auto defaults = write(directory, "defaults",
                              with(with(with(keys(), "glp.hook_point", std::nullopt), "glp.rank", std::nullopt),
                                   "glp.alpha_default", std::nullopt),
                              {direction("direction.2", 0)});
  const GlpVector plain = GlpVector::load(defaults, kHidden, kLayers);
  require(plain.alpha == 1.0F && plain.steeredLayers() == std::vector<uint32_t>{2},
          "a v1 file's defaults changed");

  // direction.0 is valid for residual_stream_post_layer and applies at layer
  // 0's output.
  const auto layerZero = write(directory, "layer-zero", keys(), {direction("direction.0", 1)});
  const GlpVector zero = GlpVector::load(layerZero, kHidden, kLayers);
  require(zero.steeredLayers() == std::vector<uint32_t>{0} && zero.direction(0, 0)[1] == 1.0F,
          "direction.0 did not load at layer 0");

  // A direction at N == layers has no layer to apply at, and is validated
  // then left unapplied, as llama.cpp's applier does.
  const auto lastLayer = write(directory, "last-layer", keys(), {direction("direction.4", 0)});
  require(GlpVector::load(lastLayer, kHidden, kLayers).steeredLayers().empty(),
          "direction.4 of a 4-layer model was applied");
}

// Rank-k, orthonormality and the v2 alpha scales.
void checkV2(const std::filesystem::path &directory) {
  const auto path = write(
      directory, "rank-2",
      with(with(with(with(with(keys(), "glp.spec_version", gguf::uint32Key("glp.spec_version", 2)), "glp.rank",
                            gguf::uint32Key("glp.rank", 2)),
                       "glp.orthonormal", gguf::boolKey("glp.orthonormal", true)),
                  "glp.dir_scales", gguf::stringKey("glp.dir_scales", "1.0,0.5")),
             "glp.layer_scales", gguf::stringKey("glp.layer_scales", "1:2.0,3:0.25")),
      {direction("direction.1", 0), direction("direction.1.1", 1), direction("direction.3", 0),
       direction("direction.3.1", 1)});
  const GlpVector vector = GlpVector::load(path, kHidden, kLayers);
  require(vector.rank == 2 && vector.orthonormal && vector.specVersion == 2,
          "a rank-2 v2 file's metadata changed");
  require(vector.steeredLayers() == std::vector<uint32_t>{1, 3}, "a rank-2 file's layers changed");
  require(vector.direction(1, 0)[0] == 1.0F && vector.direction(1, 1)[1] == 1.0F &&
              vector.direction(3, 0)[0] == 1.0F && vector.direction(3, 1)[1] == 1.0F,
          "rank-k directions did not land at their layer and direction index");
  require(vector.alphaFor(1, 0) == 8.0F && vector.alphaFor(1, 1) == 4.0F && vector.alphaFor(3, 0) == 1.0F &&
              vector.alphaFor(3, 1) == 0.5F,
          "alpha_default * dir_scales * layer_scales changed");
  // A caller override replaces alpha_default only; the scales still multiply.
  const GlpVector overridden = GlpVector::load(path, kHidden, kLayers, 2.0F);
  require(overridden.alpha == 2.0F && overridden.alphaFor(1, 0) == 4.0F && overridden.alphaFor(1, 1) == 2.0F &&
              overridden.alphaFor(3, 0) == 0.5F && overridden.alphaFor(3, 1) == 0.25F,
          "the alpha override changed the scales or kept the file's alpha_default");

  // A rank-k basis with non-axis unit vectors passes the orthonormality check.
  const auto rotated = write(
      directory, "rank-2-rotated",
      with(with(with(keys(), "glp.spec_version", gguf::uint32Key("glp.spec_version", 2)), "glp.rank",
                gguf::uint32Key("glp.rank", 2)),
           "glp.orthonormal", gguf::boolKey("glp.orthonormal", true)),
      {unitDirection("direction.2", {2.0, 1.0}), unitDirection("direction.2.1", {-1.0, 2.0})});
  const GlpVector rotatedVector = GlpVector::load(rotated, kHidden, kLayers);
  require(rotatedVector.steeredLayers() == std::vector<uint32_t>{2} && rotatedVector.rank == 2,
          "an orthonormal rotated rank-2 basis was refused");
}

// Spec_version 3's hc fold site, including the final layer's direction and
// rank-k/scales under version 3.
void checkV3(const std::filesystem::path &directory) {
  const auto keys3 = [&] {
    return with(with(keys(), "glp.spec_version", gguf::uint32Key("glp.spec_version", 3)), "glp.hook_point",
                gguf::stringKey("glp.hook_point", "hc_fold_pre_engram"));
  };
  const auto rank1 = write(directory, "v3-rank-1", keys3(),
                           {direction("direction.1", 0), direction("direction.3", 1)});
  const GlpVector one = GlpVector::load(rank1, kHidden, kLayers);
  require(one.specVersion == 3 && one.hookPoint == GlpHookPoint::HcFoldPreEngram && one.rank == 1,
          "a v3 hc fold file's metadata changed");
  require(one.steeredLayers() == std::vector<uint32_t>{1, 3} && one.direction(3, 0)[1] == 1.0F,
          "direction.N did not map to layer N's fold, the final layer included");

  const auto rank2 = write(
      directory, "v3-rank-2",
      with(with(with(with(keys3(), "glp.rank", gguf::uint32Key("glp.rank", 2)), "glp.orthonormal",
                     gguf::boolKey("glp.orthonormal", true)),
                "glp.dir_scales", gguf::stringKey("glp.dir_scales", "2.0,0.5")),
           "glp.layer_scales", gguf::stringKey("glp.layer_scales", "3:0.5")),
      {direction("direction.1", 0), direction("direction.1.1", 1), direction("direction.3", 0),
       direction("direction.3.1", 1)});
  const GlpVector two = GlpVector::load(rank2, kHidden, kLayers);
  require(two.specVersion == 3 && two.hookPoint == GlpHookPoint::HcFoldPreEngram && two.rank == 2 &&
              two.orthonormal,
          "a v3 rank-2 hc fold file's metadata changed");
  require(two.alphaFor(1, 0) == 8.0F && two.alphaFor(1, 1) == 2.0F && two.alphaFor(3, 0) == 4.0F &&
              two.alphaFor(3, 1) == 1.0F,
          "v3 rank-k alpha scales changed");

  // A version-3 file at the residual hook is still the v1/v2 site.
  const auto residual3 = write(
      directory, "v3-residual",
      with(keys3(), "glp.hook_point", gguf::stringKey("glp.hook_point", "residual_stream_post_layer")),
      {direction("direction.2", 0)});
  const GlpVector residual = GlpVector::load(residual3, kHidden, kLayers);
  require(residual.hookPoint == GlpHookPoint::ResidualStreamPostLayer && residual.specVersion == 3,
          "a v3 residual_stream_post_layer file was not read as the residual site");
}

// A hyper-connected target's residual_stream_post_layer directions span its
// concatenated stream-major row (hyperConnections * hiddenSize values), while
// its hc_fold_pre_engram directions stay one hidden row wide.
void checkStreamWidth(const std::filesystem::path &directory) {
  constexpr uint32_t kStreamWidth = 4 * kHidden;
  const auto residualPath = write(directory, "stream-residual", keys(),
                                  {directionOfWidth("direction.1", kStreamWidth, 0),
                                   directionOfWidth("direction.2", kStreamWidth, kHidden + 1)});
  const GlpVector residual = GlpVector::load(residualPath, kHidden, kLayers, std::nullopt, kStreamWidth);
  require(residual.hidden == kStreamWidth && residual.direction(1, 0).size() == kStreamWidth &&
              residual.direction(2, 0).size() == kStreamWidth && residual.direction(1, 0)[0] == 1.0F &&
              residual.direction(2, 0)[kHidden + 1] == 1.0F,
          "a residual_stream_post_layer file was not read at the model's stream width");

  const auto hcPath = write(directory, "stream-hc",
                            with(with(keys(), "glp.spec_version", gguf::uint32Key("glp.spec_version", 3)),
                                 "glp.hook_point", gguf::stringKey("glp.hook_point", "hc_fold_pre_engram")),
                            {direction("direction.1", 1)});
  const GlpVector hc = GlpVector::load(hcPath, kHidden, kLayers, std::nullopt, kStreamWidth);
  require(hc.hidden == kHidden && hc.direction(1, 0).size() == kHidden && hc.direction(1, 0)[1] == 1.0F,
          "an hc_fold_pre_engram file did not keep the model's hidden width");

  const auto rank2Keys = with(with(with(keys(), "glp.spec_version", gguf::uint32Key("glp.spec_version", 2)),
                                   "glp.rank", gguf::uint32Key("glp.rank", 2)),
                              "glp.orthonormal", gguf::boolKey("glp.orthonormal", true));
  const auto rank2Path = write(directory, "stream-rank-2", rank2Keys,
                               {directionOfWidth("direction.1", kStreamWidth, 0),
                                directionOfWidth("direction.1.1", kStreamWidth, 1)});
  const GlpVector rank2 = GlpVector::load(rank2Path, kHidden, kLayers, std::nullopt, kStreamWidth);
  require(rank2.rank == 2 && rank2.hidden == kStreamWidth && rank2.direction(1, 1).size() == kStreamWidth,
          "a rank-2 residual_stream_post_layer file did not use stream width");

  const auto narrowResidual = write(directory, "stream-residual-narrow", keys(),
                                    {directionOfWidth("direction.1", kHidden, 0)});
  rejects([&] { (void)GlpVector::load(narrowResidual, kHidden, kLayers, std::nullopt, kStreamWidth); },
          "residual stream width is " + std::to_string(kStreamWidth),
          "a hidden-width residual file was accepted at stream width");
  const GlpVector singleRow = GlpVector::load(narrowResidual, kHidden, kLayers, std::nullopt, kHidden);
  require(singleRow.hidden == kHidden && singleRow.direction(1, 0)[0] == 1.0F,
          "a single-row target's residual file did not remain hidden width");

  const auto wideHc = write(directory, "stream-hc-wide",
                            with(with(keys(), "glp.spec_version", gguf::uint32Key("glp.spec_version", 3)),
                                 "glp.hook_point", gguf::stringKey("glp.hook_point", "hc_fold_pre_engram")),
                            {directionOfWidth("direction.1", kStreamWidth, 0)});
  rejects([&] { (void)GlpVector::load(wideHc, kHidden, kLayers, std::nullopt, kStreamWidth); },
          "hidden size is " + std::to_string(kHidden), "a stream-width hc file was accepted at hidden width");
}

// glp.content_sha256 covers the exact tensor bytes in canonical layer,j order.
void checkHashes(const std::filesystem::path &directory) {
  const std::vector<gguf::Tensor> canonical{direction("direction.1", 0), direction("direction.1.1", 1),
                                            direction("direction.3", 0), direction("direction.3.1", 1)};
  const auto keys2 = with(with(with(with(keys(), "glp.spec_version", gguf::uint32Key("glp.spec_version", 2)),
                                     "glp.rank", gguf::uint32Key("glp.rank", 2)),
                                "glp.orthonormal", gguf::boolKey("glp.orthonormal", true)),
                           "glp.content_sha256", std::nullopt);
  // File order differs from canonical order; the canonical bytes still verify.
  const std::vector<gguf::Tensor> scrambled{canonical[3], canonical[1], canonical[2], canonical[0]};
  const auto valid = write(directory, "hash-valid", withHash(keys2, canonical), scrambled);
  const GlpVector vector = GlpVector::load(valid, kHidden, kLayers);
  require(vector.contentSha256 == tensorHash(canonical), "the verified content hash was not kept");

  const auto mismatch = write(directory, "hash-mismatch",
                              with(keys2, "glp.content_sha256",
                                   gguf::stringKey("glp.content_sha256", std::string(64, '0'))),
                              canonical);
  rejects([&] { (void)GlpVector::load(mismatch, kHidden, kLayers); }, "glp.content_sha256 mismatch",
          "a wrong content hash was accepted");

  const auto malformed = write(directory, "hash-malformed",
                               with(keys2, "glp.content_sha256", gguf::stringKey("glp.content_sha256", "00")),
                               canonical);
  rejects([&] { (void)GlpVector::load(malformed, kHidden, kLayers); }, "64-character hex SHA-256",
          "a malformed content hash was accepted");

  const auto wrongType = write(directory, "hash-type",
                               with(keys2, "glp.content_sha256", gguf::uint32Key("glp.content_sha256", 7)),
                               canonical);
  rejects([&] { (void)GlpVector::load(wrongType, kHidden, kLayers); }, "glp.content_sha256 is not a string",
          "a non-string content hash was ignored");
}

// Every file this build refuses, with the rule its error names.
// --steer-layers: a window of the file's layers keeps theirs and leaves out
// the rest, the file read whole; the identity follows what is applied.
void checkLayerWindow(const std::filesystem::path &directory) {
  const auto path = write(directory, "window", keys(), {direction("direction.1", 0), direction("direction.3", 1)});
  const GlpVector whole = GlpVector::load(path, kHidden, kLayers);
  const GlpVector window = whole.withLayers(2, 3);
  require(window.steeredLayers() == std::vector<uint32_t>{3} && std::ranges::equal(window.direction(3, 0), whole.direction(3, 0)) &&
              window.alpha == whole.alpha,
          "a layer window did not keep its layers' directions alone");
  require(whole.withLayers(0, kLayers - 1).identity() == whole.identity(),
          "a window of every layer changed what the start applies");
  require(window.identity() != whole.identity(), "a narrower window kept the whole vector's identity");
  rejects([&] { (void)whole.withLayers(2, 2); }, "none of the layers the file steers", "a window the file steers nothing in");
  rejects([&] { (void)whole.withLayers(1, kLayers); }, "is not a range of the model's layers", "a window past the model");
}

void checkRefusals(const std::filesystem::path &directory) {
  const auto refuse = [&](const std::string &name, const std::vector<gguf::Key> &fileKeys,
                          const std::vector<gguf::Tensor> &tensors, std::string_view expected) {
    const auto path = write(directory, name, fileKeys, tensors);
    rejects([&] { (void)GlpVector::load(path, kHidden, kLayers); }, expected, name);
  };
  const std::vector<gguf::Tensor> one{direction("direction.1", 0)};
  const auto v2Keys = [&] {
    return with(keys(), "glp.spec_version", gguf::uint32Key("glp.spec_version", 2));
  };
  const auto v3HcKeys = [&] {
    return with(with(keys(), "glp.spec_version", gguf::uint32Key("glp.spec_version", 3)), "glp.hook_point",
                gguf::stringKey("glp.hook_point", "hc_fold_pre_engram"));
  };
  const auto rank2Keys = [&](std::vector<gguf::Key> fileKeys, bool orthonormal = true,
                             const std::string &scales = "") {
    fileKeys = with(std::move(fileKeys), "glp.rank", gguf::uint32Key("glp.rank", 2));
    if (orthonormal) fileKeys = with(std::move(fileKeys), "glp.orthonormal", gguf::boolKey("glp.orthonormal", true));
    if (!scales.empty()) fileKeys = with(std::move(fileKeys), "glp.dir_scales", gguf::stringKey("glp.dir_scales", scales));
    return fileKeys;
  };
  const std::vector<gguf::Tensor> rank2{direction("direction.1", 0), direction("direction.1.1", 1)};

  // The operation travels with the data: absence is add, and an unknown mode
  // is fatal, never a fallback.
  refuse("legacy", {}, one, "no glp.mode");
  refuse("mode-type", with(keys(), "glp.mode", gguf::uint32Key("glp.mode", 1)), one, "glp.mode is not a string");
  refuse("add", with(keys(), "glp.mode", gguf::stringKey("glp.mode", "add")), one, "glp.mode add");
  refuse("unknown-mode", with(keys(), "glp.mode", gguf::stringKey("glp.mode", "banana")), one, "glp.mode 'banana'");

  // The contract version and conflicting version/key combinations.
  refuse("spec-missing", with(keys(), "glp.spec_version", std::nullopt), one, "glp.spec_version is missing");
  refuse("spec-4", with(keys(), "glp.spec_version", gguf::uint32Key("glp.spec_version", 4)), one,
         "glp.spec_version 4");
  refuse("v1-rank-2", with(keys(), "glp.rank", gguf::uint32Key("glp.rank", 2)), one,
         "glp.rank 2 requires glp.spec_version 2");
  refuse("v1-dir-scales", with(keys(), "glp.dir_scales", gguf::stringKey("glp.dir_scales", "1.0")), one,
         "glp.dir_scales requires glp.spec_version 2");
  refuse("v1-layer-scales", with(keys(), "glp.layer_scales", gguf::stringKey("glp.layer_scales", "1:0.5")), one,
         "glp.layer_scales requires glp.spec_version 2");
  refuse("v1-rank-2-tensor", keys(), rank2, "requires glp.spec_version 2");
  refuse("v2-hc-hook", with(v2Keys(), "glp.hook_point", gguf::stringKey("glp.hook_point", "hc_fold_pre_engram")),
         one, "requires glp.spec_version 3");
  refuse("v3-direction-0", v3HcKeys(), {direction("direction.0", 0)}, "direction.0 is invalid");

  // The apply site.
  refuse("ffn-out", with(keys(), "glp.hook_point", gguf::stringKey("glp.hook_point", "ffn_out_pre_residual")), one,
         "ffn_out_pre_residual");
  refuse("attn-out", with(v3HcKeys(), "glp.hook_point",
                          gguf::stringKey("glp.hook_point", "attn_out_pre_residual")),
         one, "attn_out_pre_residual");
  refuse("unknown-hook", with(keys(), "glp.hook_point", gguf::stringKey("glp.hook_point", "banana")), one,
         "glp.hook_point 'banana'");

  // Rank metadata, contiguous j, orthonormality and rank-k refusal paths.
  refuse("rank-0", with(keys(), "glp.rank", gguf::uint32Key("glp.rank", 0)), one, "glp.rank 0");
  refuse("rank-1-with-j1", v2Keys(), rank2, "glp.rank is 1");
  refuse("rank-2-missing-j1", rank2Keys(v2Keys()), {direction("direction.1", 0)}, "missing direction.1.1");
  refuse("rank-2-missing-j0", rank2Keys(v2Keys()), {direction("direction.1.1", 1)}, "missing direction.1");
  refuse("rank-3-missing", with(rank2Keys(v2Keys()), "glp.rank", gguf::uint32Key("glp.rank", 3)), rank2,
         "missing direction.1.2");
  refuse("rank-past", rank2Keys(v2Keys()), {direction("direction.1", 0), direction("direction.1.1", 1),
                                            direction("direction.1.2", 2)},
         "past glp.rank 2");
  refuse("explicit-j0", keys(), {direction("direction.1", 0), direction("direction.1.0", 0)}, "direction.N is direction 0");
  refuse("duplicate", keys(), {direction("direction.1", 0), direction("direction.1", 1)}, "duplicate GGUF tensor");
  refuse("orthonormal-missing", rank2Keys(v2Keys(), false), rank2, "glp.orthonormal is required");
  refuse("orthonormal-false",
         with(rank2Keys(v2Keys(), false), "glp.orthonormal", gguf::boolKey("glp.orthonormal", false)), rank2,
         "glp.orthonormal is false");
  refuse("basis-not-orthonormal", rank2Keys(v2Keys()),
         {direction("direction.1", 0), unitDirection("direction.1.1", {1.0, 1.0})}, "not orthonormal");
  refuse("dir-scales-count", rank2Keys(v2Keys(), true, "1.0"), rank2, "glp.dir_scales holds 1 values");
  refuse("dir-scales-malformed", rank2Keys(v2Keys(), true, "1.0,x"), rank2, "is not a finite float");
  refuse("dir-scales-nan", rank2Keys(v2Keys(), true, "1.0,nan"), rank2, "is not a finite float");
  refuse("layer-scales-malformed",
         with(rank2Keys(v2Keys()), "glp.layer_scales", gguf::stringKey("glp.layer_scales", "1:")), rank2,
         "is not L:m");
  refuse("layer-scales-past-model",
         with(rank2Keys(v2Keys()), "glp.layer_scales", gguf::stringKey("glp.layer_scales", "9:0.5")), rank2,
         "past the model's 4 layers");
  refuse("layer-scales-duplicate",
         with(rank2Keys(v2Keys()), "glp.layer_scales",
              gguf::stringKey("glp.layer_scales", "1:0.5,1:0.25")),
         rank2, "twice");

  // The layer mapping and the tensor contract.
  refuse("past-layers", keys(), {direction("direction.5", 0)}, "past the model's 4 layers");
  refuse("leading-zero", keys(), {direction("direction.01", 0)}, "unexpected tensor 'direction.01'");
  refuse("unexpected-tensor", keys(), {direction("weight", 0)}, "unexpected tensor 'weight'");
  refuse("no-tensors", keys(), {}, "holds no direction.N tensors");
  refuse("f16", keys(), {{"direction.1", {kHidden}, 1, gguf::Bytes(kHidden * 2)}}, "not F32");
  refuse("two-dimensional", keys(),
         {f32Tensor("direction.1", {kHidden, 1}, std::vector<float>(kHidden, 1.0F))}, "not 1-D");
  refuse("wrong-hidden", keys(),
         {f32Tensor("direction.1", {kHidden + 1}, std::vector<float>(kHidden + 1, 1.0F))}, "hidden size");
  refuse("zero-norm", keys(), {direction("direction.1", 0, 0.0F)}, "norm 0");
  refuse("non-finite", keys(),
         {f32Tensor("direction.1", {kHidden}, std::vector<float>(kHidden, std::numeric_limits<float>::quiet_NaN()))},
         "non-finite");
  // The reader verifies unit norm; it never renormalizes a file into shape.
  refuse("unit-norm-2", keys(), {direction("direction.1", 0, 2.0F)}, "not renormalized on load");
  refuse("unit-norm-off", keys(), {direction("direction.1", 0, 1.0005F)}, "not renormalized on load");
  refuse("alpha-non-finite",
         with(keys(), "glp.alpha_default",
              gguf::float32Key("glp.alpha_default", std::numeric_limits<float>::quiet_NaN())),
         one, "glp.alpha_default is not a finite float");

  // Array-typed metadata is present, not absent: mode/spec/hook/scales/content
  // hash arrays are refused rather than defaulted, including skipped string
  // arrays and long numeric arrays.
  refuse("mode-array", with(keys(), "glp.mode", gguf::int32ArrayKey("glp.mode", {1})), one,
         "glp.mode is not a string");
  refuse("spec-array", with(keys(), "glp.spec_version", gguf::int32ArrayKey("glp.spec_version", {1})), one,
         "glp.spec_version is not an unsigned integer");
  refuse("hook-array",
         with(keys(), "glp.hook_point", gguf::stringArrayKey("glp.hook_point", {"hc_fold_pre_engram"})), one,
         "glp.hook_point is not a string");
  refuse("rank-array", with(keys(), "glp.rank", gguf::int32ArrayKey("glp.rank", {1})), one,
         "glp.rank is not an unsigned integer");
  refuse("rank-long-array",
         with(keys(), "glp.rank", gguf::int32ArrayKey("glp.rank", std::vector<int32_t>(1025, 1))), one,
         "glp.rank is not an unsigned integer");
  refuse("orthonormal-array", with(keys(), "glp.orthonormal", gguf::boolArrayKey("glp.orthonormal", {true})), one,
         "glp.orthonormal is not a boolean");
  refuse("dir-scales-array",
         with(v2Keys(), "glp.dir_scales", gguf::stringArrayKey("glp.dir_scales", {"1.0"})), one,
         "glp.dir_scales is not a string");
  refuse("layer-scales-array",
         with(v2Keys(), "glp.layer_scales", gguf::stringArrayKey("glp.layer_scales", {"1:0.5"})), one,
         "glp.layer_scales is not a string");
  refuse("hash-array", with(keys(), "glp.content_sha256", gguf::stringArrayKey("glp.content_sha256", {"00"})), one,
         "glp.content_sha256 is not a string");

  // A file that is not a GGUF at all.
  const std::filesystem::path text = directory / "text.gguf";
  splash::test::writeFile(text, std::string_view("not a gguf"));
  rejects([&] { (void)GlpVector::load(text, kHidden, kLayers); }, "not a GGUF v3 control vector", "text file");

  // A non-finite override is the caller's error, not the file's.
  const auto path = write(directory, "override", keys(), one);
  rejects([&] { (void)GlpVector::load(path, kHidden, kLayers, std::numeric_limits<float>::quiet_NaN()); },
          "alpha override is not finite", "non-finite override");
}

// The producer's own file: 3 layers of 8 values, alpha 2.5, unit directions,
// for a model of 4 layers (direction.3 is the last applied), with a valid
// content hash.
void checkFixture(const std::filesystem::path &path) {
  const GlpVector vector = GlpVector::load(path, 8, 4);
  require(vector.alpha == 2.5F && vector.hidden == 8 && vector.layers == 4, "the fixture's geometry changed");
  require(vector.specVersion == 1 && vector.hookPoint == GlpHookPoint::ResidualStreamPostLayer && vector.rank == 1,
          "the fixture's contract metadata changed");
  require(vector.steeredLayers() == std::vector<uint32_t>{1, 2, 3}, "the fixture's layers changed");
  require(vector.baseModel == "splash/synthetic" && vector.baseRevision == "0000000000000000000000000000000000000000",
          "the fixture's provenance changed");
  require(vector.contentSha256 == "a0d4b1ac2d4ef79c8d437c2c001523d14e46ed92ecb9d27abcc1e3a8c66a915d",
          "the fixture's content hash changed");
  for (const uint32_t layer : {1U, 2U, 3U}) {
    double squares = 0.0;
    for (const float value : vector.direction(layer, 0)) squares += double{value} * value;
    require(std::abs(std::sqrt(squares) - 1.0) < 1e-6, "a fixture direction is not unit norm");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2) throw std::runtime_error("usage: glp-vector FIXTURE.gguf");
    const splash::test::TemporaryDirectory directory("splash-glp-vector");
    checkProject(directory.path());
    checkV2(directory.path());
    checkV3(directory.path());
    checkStreamWidth(directory.path());
    checkHashes(directory.path());
    checkRefusals(directory.path());
    checkLayerWindow(directory.path());
    checkFixture(argv[1]);
    std::cout << "GLP reader tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

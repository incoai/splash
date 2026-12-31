#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace splash::model;
using splash::test::rejects;
using splash::test::require;
namespace {
void shard(const std::filesystem::path &path, std::string_view header, size_t bytes = 16) {
  const uint64_t length = header.size();
  std::vector<uint8_t> file(sizeof length);
  std::memcpy(file.data(), &length, sizeof length);
  file.insert(file.end(), header.begin(), header.end());
  for (size_t i = 0; i < bytes; ++i) file.push_back(static_cast<uint8_t>(i + 1));
  splash::test::writeFile(path, file);
}
constexpr auto valid = R"({"a":{"dtype":"U32","shape":[2,2],"data_offsets":[0,16]}})";

void testDigestCancellation() {
  const splash::test::TemporaryDirectory directory("splash-digest-cancellation");
  const auto &root = directory.path();
  constexpr auto large = R"({"a":{"dtype":"U8","shape":[1048577],"data_offsets":[0,1048577]}})";
  shard(root / "first.safetensors", large, 1048577);
  shard(root / "second.safetensors",
        R"({"b":{"dtype":"U32","shape":[2,2],"data_offsets":[0,16]}})");
  SafetensorsCheckpoint source(root);
  const auto digest = source.contentDigest();
  require(source.contentDigest([] {}) == digest, "cancellation check changed digest");

  int checks = 0;
  rejects([&] {
    (void)source.contentDigest([&] {
      if (++checks == 4) throw std::runtime_error("cancelled during shard");
    });
  }, "cancelled during shard", "hashing ignored cancellation during a shard");
  require(checks == 4, "hashing continued after cancellation");

  checks = 0;
  rejects([&] {
    (void)source.contentDigest([&] {
      if (++checks == 5) throw std::runtime_error("cancelled between shards");
    });
  }, "cancelled between shards", "hashing ignored cancellation between shards");
  require(checks == 5, "hashing continued after cancellation between shards");
}

void testOqh() {
  require(oqhCode("t2") == TrellisT2 && oqhCode("t2p5") == TrellisT2p5 && oqhCode("t3") == TrellisT3 &&
              oqhCode("t3p5") == TrellisT3p5 && oqhCode("t4") == TrellisT4 && oqhCode("t5") == TrellisT5 &&
              oqhCode("t6") == TrellisT6, "oQh code differs from the tile ABI");
  const splash::test::TemporaryDirectory directory("splash-oqh-checkpoint");
  const auto &root = directory.path();
  const auto file = root / "model.safetensors";
  // 128 x 576 at 3.5 bits, nine input rotations of 64 columns.
  const std::string dense =
      R"({"x.tq_words":{"dtype":"U32","shape":[128,63],"data_offsets":[0,32256]},)"
      R"("x.tq_rscale":{"dtype":"F32","shape":[128],"data_offsets":[32256,32768]},)"
      R"("x.tq_isign":{"dtype":"U32","shape":[9,2],"data_offsets":[32768,32840]},)"
      R"("x.tq_osign":{"dtype":"U32","shape":[1,4],"data_offsets":[32840,32856]}})";
  const OqhManifest manifest{{"x", TrellisT3p5}}, empty;
  shard(file, dense, 32856);
  for (auto contents : {SourceContents::Headers, SourceContents::Files}) {
    SafetensorsCheckpoint source(root, contents, &manifest);
    const auto *x = source.oqh("x");
    require(x && !source.oqh("y") && x->code == TrellisT3p5 &&
                x->rotIn == 64 && x->rotOut == 128 &&
                x->rows == 128 && x->columns == 576 && x->experts == 1 &&
                x->words == source.find("x.tq_words") && x->rowScales == source.find("x.tq_rscale") &&
                x->inputSigns == source.find("x.tq_isign") && x->outputSigns == source.find("x.tq_osign"),
            "oQh projection metadata differs");
  }
  rejects([&] { SafetensorsCheckpoint invalid(root, SourceContents::Headers, &empty); },
          "undeclared oQh tensor", "unlisted trellis data accepted");
  const OqhManifest wrong{{"x", TrellisT4}};
  rejects([&] { SafetensorsCheckpoint invalid(root, SourceContents::Headers, &wrong); },
          "inconsistent oQh", "wrong trellis code accepted");
  const auto bad = [&](std::string_view from, std::string_view to, std::string_view error) {
    auto header = dense;
    header.replace(header.find(from), from.size(), to);
    shard(file, header, 0);
    rejects([&] { SafetensorsCheckpoint invalid(root, SourceContents::Headers, &manifest); },
            error, "bad oQh projection accepted");
  };
  bad("F32", "U32", "inconsistent oQh");
  bad("[1,4]", "[2,2]", "inconsistent oQh");
  bad("[9,2]", "[6,3]", "inconsistent oQh");
  bad("tq_rscale", "scales", "missing source tensor: x.tq_rscale");
  bad("{", R"({"x.weight":{"dtype":"U32","shape":[1],"data_offsets":[32856,32860]},)", "unexpected tensor");

  // Gate and up share a single input sign vector across experts.
  const std::string stack =
      R"({"a.mlp.switch_mlp.gate_up_proj.tq_words":{"dtype":"U32","shape":[2,128,64],"data_offsets":[0,65536]},)"
      R"("a.mlp.switch_mlp.gate_up_proj.tq_rscale":{"dtype":"F32","shape":[2,128],"data_offsets":[65536,66560]},)"
      R"("a.mlp.switch_mlp.gate_up_proj.tq_isign":{"dtype":"U32","shape":[1,16],"data_offsets":[66560,66624]},)"
      R"("a.mlp.switch_mlp.gate_up_proj.tq_osign":{"dtype":"U32","shape":[2,1,4],"data_offsets":[66624,66656]}})";
  shard(file, stack, 0);
  const OqhManifest experts{{"a.mlp.switch_mlp.gate_up_proj", TrellisT4}};
  SafetensorsCheckpoint source(root, SourceContents::Headers, &experts);
  const auto *pair = source.oqh(experts.begin()->first);
  require(pair && pair->experts == 2 && pair->columns == 512 &&
              pair->rotIn == 512 && pair->inputSigns->shape.size() == 2,
          "stacked oQh projection metadata differs");
  auto down = stack;
  for (size_t at; (at = down.find("gate_up_proj")) != down.npos;)
    down.replace(at, 12, "down_proj");
  shard(file, down, 0);
  const OqhManifest perExpert{{"a.mlp.switch_mlp.down_proj", TrellisT4}};
  rejects([&] { SafetensorsCheckpoint invalid(root, SourceContents::Headers, &perExpert); },
          "inconsistent oQh", "shared input signs on a routed down projection accepted");
  for (const std::string alias : {"a.mlp.switch_mlp.gate_proj.weight", "a.mlp.switch_mlp.up_proj.scales",
                                  "a.mlp.switch_mlp.gate_proj_weight_amax",
                                  "a.mlp.switch_mlp.up_proj_weight_outer_scale_denominator",
                                  "a.mlp.switch_mlp.gate_up_proj_weight_amax",
                                  "a.mlp.experts.0.gate_proj.weight", "language_model.model.embed_tokens.weight"}) {
    const std::string duplicate = "{\"" + alias +
        R"(":{"dtype":"U32","shape":[1],"data_offsets":[66656,66660]},)" + stack.substr(1);
    shard(file, duplicate, 0);
    rejects([&] { SafetensorsCheckpoint invalid(root, SourceContents::Headers, &experts); },
            "ambiguous oQh source", "second spelling of an oQh projection accepted");
  }
}
}
int main() {
  try {
    testOqh();
    testDigestCancellation();
    const splash::test::TemporaryDirectory directory("splash-safetensors-checkpoint");
    const std::filesystem::path &root = directory.path();
    shard(root / "model.safetensors", valid);
    SafetensorsCheckpoint source(root);
    const auto index = root / "adapter_model.safetensors.index.json";
    {
      std::ofstream file(index);
      file << R"({"weight_map":{"a":"model.safetensors"}})";
    }
    { SafetensorsCheckpoint indexed(root); }
    for (const auto *bad : {R"({"weight_map":{"a":"missing.safetensors"}})",
                            R"({"weight_map":{"other":"model.safetensors"}})",
                            R"({"weight_map":{}})", R"({"weight_map":[]})"}) {
      { std::ofstream file(index); file << bad; }
      rejects([&] { SafetensorsCheckpoint invalid(root); }, "invalid adapter safetensors index",
              "invalid adapter index accepted");
    }
    std::filesystem::resize_file(index, (uint64_t{256} << 20) + 1);
    rejects([&] { SafetensorsCheckpoint invalid(root); }, "invalid adapter safetensors index",
            "oversized adapter index accepted");
    std::filesystem::remove(index);
    require(source.require("a").shape == std::vector<uint64_t>({2, 2}), "shape changed");
    std::array<uint8_t, 4> data{};
    source.require("a").read(7, data);
    require(data == std::array<uint8_t, 4>{8, 9, 10, 11}, "bounded slice differs");
    rejects([&] { source.require("a").read(14, data); }, "source tensor read is out of bounds",
            "out-of-bounds read accepted");
    rejects([&] { (void)source.require("missing"); }, "missing source tensor: missing", "missing tensor accepted");
    // Rewriting a shard in place, even with the same content, writes the
    // file the checkpoint holds.
    shard(root / "model.safetensors", valid);
    rejects([&] { source.checkUnchanged(); }, "written while the model is loaded", "written source accepted");
    shard(root / "extra.safetensors", valid);
    rejects([&] { SafetensorsCheckpoint invalid(root); }, "duplicate source tensor: a",
            "duplicate tensor accepted");
    // A damaged shard is named.
    shard(root / "extra.safetensors", valid, 8);
    rejects([&] { SafetensorsCheckpoint invalid(root); },
            "safetensors data range is invalid: " + (root / "extra.safetensors").string(), "a cut shard was not named");
    std::filesystem::remove(root / "extra.safetensors");
    for (const auto &[header, error] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
             {R"({"a\u0000b":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})", "invalid tensor name"},
             {R"({"a":{"dtype":"U32\u0000b","shape":[4],"data_offsets":[0,16]}})", "invalid safetensors record"},
             {R"({"a":{"dtype":"U32","shape":[2,2],"data_offsets":[0,15]}})", "safetensors data range is invalid"},
             {R"({"a":{"dtype":"U32","shape":[2,2],"data_offsets":[1,17]}})", "safetensors data range is invalid"},
             {R"({"a":{"dtype":"U32","shape":[true,4],"data_offsets":[0,16]}})",
              "safetensors metadata requires an integer"},
             {R"({"a":{"dtype":"U32","shape":[1,1,1,1,1,1,1,1,4],"data_offsets":[0,16]}})",
              "source tensor metadata exceeds bounds"},
             {R"({"a":{"dtype":"U32","shape":[4503599627370496,4096],"data_offsets":[0,16]}})",
              "source tensor size overflows"},
             {R"({"a":{"dtype":"U32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"U32","shape":[2],"data_offsets":[8,16]}})",
              "overlapping source tensors"},
             {R"({"a":{"dtype":"FP4","shape":[4],"data_offsets":[0,16]}})", "unsupported safetensors dtype: FP4"}}) {
      shard(root / "model.safetensors", header);
      rejects([&] { SafetensorsCheckpoint invalid(root); }, error,
              "malformed tensor accepted: " + std::string(header));
    }
    shard(root / "model.safetensors", valid, 8);
    rejects([&] { SafetensorsCheckpoint invalid(root); }, "safetensors data range is invalid",
            "truncated tensor accepted");
    // A part of an installed model that is absent, or holds no shard, is a
    // weight error that names its directory, never the filesystem's.
    std::filesystem::create_directories(root / "empty");
    for (const auto &[part, error] : std::initializer_list<std::pair<std::filesystem::path, std::string>>{
             {root / "vision", "no safetensors weights in " + (root / "vision").string() + ": "},
             {root / "empty", "no safetensors weights in " + (root / "empty").string()}}) {
      try {
        SafetensorsCheckpoint missing(part);
        throw std::runtime_error("a source without shards was read: " + part.string());
      } catch (const WeightStoreError &refused) {
        require(std::string_view(refused.what()).find(error) != std::string_view::npos,
                "a source without shards was refused as \"" + std::string(refused.what()) + "\"");
      }
    }
    std::cout << "safetensors checkpoint: bounded reads, metadata, written and malformed sources PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

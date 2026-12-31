#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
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

void testStrictJsonAndUtf8() {
  const splash::test::TemporaryDirectory directory("splash-safetensors-strict-json");
  const auto &root = directory.path();
  const auto file = root / "model.safetensors";

  // Valid multi-byte UTF-8 (2-, 3-, and 4-byte) in both unescaped fast path and escaped path,
  // plus valid UTF-16 surrogate pair (U+1F600 == \xF0\x9F\x98\x80) and valid exact integer floats (0.0, 4.0, 1e0).
  {
    const std::string utf8Header =
        "{\"__metadata__\":{\"note\":\"caf\xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 \\n\xC3\xA9\","
        "\"nested\":[[[[[[[[[1]]]]]]]]]},"
        "\"k_\xC3\xA9_\xE2\x82\xAC_\xF0\x9F\x98\x80\":{\"dtype\":\"U32\",\"shape\":[1e0,4.0],\"data_offsets\":[0.0,16]},"
        "\"esc\\n_\xC3\xA9_\\uD83D\\uDE00\":{\"dtype\":\"U32\",\"shape\":[4.0],\"data_offsets\":[16,32]}}   \t\r\n";
    shard(file, utf8Header, 32);
    SafetensorsCheckpoint cp(root);
    require(cp.find("k_\xC3\xA9_\xE2\x82\xAC_\xF0\x9F\x98\x80") != nullptr, "valid UTF-8 key missing");
    require(cp.find("esc\n_\xC3\xA9_\xF0\x9F\x98\x80") != nullptr, "valid escaped UTF-8/surrogate key missing");
    require(cp.require("k_\xC3\xA9_\xE2\x82\xAC_\xF0\x9F\x98\x80").shape == std::vector<uint64_t>({1, 4}),
            "exact integer float shape mismatch");
  }

  // Invalid UTF-8 sequences in both unescaped fast path and escaped path (and inside __metadata__).
  const std::vector<std::string> invalidUtf8Seqs = {
      "\x80",                 // lone continuation
      "\xBF",                 // lone continuation (upper bound)
      "\xC0\x80",             // overlong NUL
      "\xC1\xBF",             // overlong 2-byte
      "\xE0\x80\x80",         // overlong 3-byte NUL
      "\xE0\x9F\xBF",         // overlong 3-byte
      "\xED\xA0\x80",         // UTF-8 surrogate U+D800
      "\xED\xBF\xBF",         // UTF-8 surrogate U+DFFF
      "\xF0\x80\x80\x80",     // overlong 4-byte NUL
      "\xF0\x8F\xBF\xBF",     // overlong 4-byte
      "\xF4\x90\x80\x80",     // > U+10FFFF (U+110000)
      "\xF5\x80\x80\x80",     // invalid lead byte > 0xF4
      "\xC2",                 // truncated 2-byte
      "\xE2\x82",             // truncated 3-byte
      "\xF0\x9F\x98",         // truncated 4-byte
      "\xE2\x82\x20",         // invalid 3rd continuation byte
  };
  for (const std::string &badSeq : invalidUtf8Seqs) {
    // Fast path (unescaped key)
    const std::string fastKey = "{\"" + badSeq + "\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    shard(file, fastKey, 16);
    rejects([&] { SafetensorsCheckpoint invalid(root); }, "invalid safetensors JSON object",
            "invalid UTF-8 accepted in fast path");

    // Escaped path (invalid UTF-8 after an escape sequence)
    const std::string escKey = "{\"a\\n" + badSeq + "\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    shard(file, escKey, 16);
    rejects([&] { SafetensorsCheckpoint invalid(root); }, "invalid safetensors JSON object",
            "invalid UTF-8 accepted in escaped path");

    // Inside __metadata__ string value
    const std::string metaBad = "{\"__metadata__\":{\"k\":\"" + badSeq + "\"}}";
    shard(file, metaBad, 0);
    rejects([&] { SafetensorsCheckpoint invalid(root); }, "invalid safetensors JSON object",
            "invalid UTF-8 accepted in __metadata__");
  }

  // Truncated multi-byte UTF-8 right at buffer EOF (no closing quote).
  shard(file, "{\"a\xE2\x82", 0);
  rejects([&] { SafetensorsCheckpoint invalid(root); }, "invalid safetensors JSON object",
          "EOF-truncated UTF-8 accepted");

  // Unpaired / malformed UTF-16 surrogates.
  for (std::string_view header : {
           std::string_view(R"({"a\uD800":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})"),
           std::string_view(R"({"a\uD800x":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})"),
           std::string_view(R"({"a\uD800\u0041":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})"),
           std::string_view(R"({"a\uDC00":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})"),
           std::string_view(R"({"a\uDC00\uD800":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})"),
       }) {
    shard(file, header, 16);
    rejects([&] { SafetensorsCheckpoint invalid(root); }, "invalid safetensors JSON object",
            "unpaired UTF-16 surrogate accepted: " + std::string(header));
  }

  // Deeply nested __metadata__ (> 64 levels of objects or arrays).
  {
    std::string deepObj = R"({"__metadata__":)";
    for (int i = 0; i < 65; ++i) deepObj += R"({"a":)";
    deepObj += "1";
    for (int i = 0; i < 65; ++i) deepObj += "}";
    deepObj += "}";
    shard(file, deepObj, 0);
    rejects([&] { SafetensorsCheckpoint invalid(root); }, "invalid safetensors JSON object",
            "deeply nested __metadata__ object accepted");

    std::string deepArr = R"({"__metadata__":)";
    deepArr.append(65, '[');
    deepArr += "1";
    deepArr.append(65, ']');
    deepArr += "}";
    shard(file, deepArr, 0);
    rejects([&] { SafetensorsCheckpoint invalid(root); }, "invalid safetensors JSON object",
            "deeply nested __metadata__ array accepted");
  }

  // Trailing garbage, malformed numbers, underflowing floats, and duplicate keys.
  for (const auto &[header, error] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
           {R"({} garbage)", "invalid safetensors JSON object"},
           {R"({"a":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}} 123)", "invalid safetensors JSON object"},
           {R"({"a":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}},)", "invalid safetensors JSON object"},
           {R"({"a":{"dtype":"U32","shape":[1e-400],"data_offsets":[0,0]}})", "invalid safetensors integer"},
           {R"({"a":{"dtype":"U32","shape":[1e-324],"data_offsets":[0,0]}})", "invalid safetensors integer"},
           {R"({"a":{"dtype":"U32","shape":[-0],"data_offsets":[0,0]}})", "invalid safetensors integer"},
           {R"({"a":{"dtype":"U32","shape":[01],"data_offsets":[0,4]}})", "invalid safetensors JSON object"},
           {R"({"a":{"dtype":"U32","shape":[+1],"data_offsets":[0,4]}})", "invalid safetensors JSON object"},
           {R"({"a":{"dtype":"U32","shape":[.5],"data_offsets":[0,4]}})", "invalid safetensors JSON object"},
           {R"({"a":{"dtype":"U32","shape":[1.],"data_offsets":[0,4]}})", "invalid safetensors JSON object"},
           {R"({"a":{"dtype":"U32\u0000x","dtype":"U32","shape":[4],"data_offsets":[0,16]}})",
            "invalid safetensors record"},
           {R"({"a":{"dtype":"U32","dtype":"U32","shape":[4],"data_offsets":[0,16]}})",
            "invalid safetensors record"},
           {R"({"a":{"dtype":"U32","shape":[2],"shape":[4],"data_offsets":[0,16]}})",
            "invalid safetensors record"},
           {R"({"a":{"dtype":"U32","shape":[4],"data_offsets":[0,8],"data_offsets":[0,16]}})",
            "invalid safetensors record"},
           {R"({"__metadata__":{},"__metadata__":{}})", "invalid safetensors JSON object"},
       }) {
    shard(file, header, 16);
    rejects([&] { SafetensorsCheckpoint invalid(root); }, error,
            "malformed header accepted: " + std::string(header));
  }
}

void testLargeHeaderEmptyAndPrefixBounds() {
  const splash::test::TemporaryDirectory directory("splash-safetensors-large-empty");
  const auto &root = directory.path();

  // Empty {} checkpoint.
  {
    const auto emptyDir = root / "empty_json";
    std::filesystem::create_directories(emptyDir);
    shard(emptyDir / "model.safetensors", "{}", 0);
    SafetensorsCheckpoint cp(emptyDir);
    require(cp.find("a") == nullptr, "empty checkpoint returned tensor");
    require(cp.names("").empty(), "empty checkpoint names(\"\") non-empty");
    require(cp.names("zzz").empty(), "empty checkpoint names(\"zzz\") non-empty");
    rejects([&] { (void)cp.require("a"); }, "missing source tensor: a", "empty checkpoint require succeeded");
  }

  // Prefix bounds on names("").
  {
    const auto prefixDir = root / "prefix";
    std::filesystem::create_directories(prefixDir);
    const std::string header =
        R"({"c.w":{"dtype":"U32","shape":[1],"data_offsets":[12,16]},)"
        R"("b.x":{"dtype":"U32","shape":[1],"data_offsets":[8,12]},)"
        R"("a.w":{"dtype":"U32","shape":[1],"data_offsets":[0,4]},)"
        R"("b.w":{"dtype":"U32","shape":[1],"data_offsets":[4,8]}})";
    shard(prefixDir / "model.safetensors", header, 16);
    SafetensorsCheckpoint cp(prefixDir);
    require(cp.names("") == std::vector<std::string>({"a.w", "b.w", "b.x", "c.w"}), "names(\"\") mismatch");
    require(cp.names("b.") == std::vector<std::string>({"b.w", "b.x"}), "names(\"b.\") mismatch");
    require(cp.names("0").empty(), "names(\"0\") non-empty");
    require(cp.names("zzz").empty(), "names(\"zzz\") non-empty");
  }

  // > 64 KiB header (exercises 4 KiB-aligned second pread at offset 65536) with payload and at EOF.
  {
    const auto largeDir = root / "large_header";
    std::filesystem::create_directories(largeDir);
    const std::string pad(70000, 'p');
    const std::string largeWithData =
        "{\"__metadata__\":{\"pad\":\"" + pad +
        "\"},\"big.w\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    require(largeWithData.size() > 65536u, "test header should exceed 64 KiB");
    shard(largeDir / "model.safetensors", largeWithData, 16);
    SafetensorsCheckpoint cp(largeDir);
    std::array<uint8_t, 4> slice{};
    cp.require("big.w").read(4, slice);
    require(slice == std::array<uint8_t, 4>{5, 6, 7, 8}, "> 64 KiB header payload mismatch");

    // > 64 KiB header ending right at EOF (0 payload bytes, non-4K-multiple file size).
    const std::string largeEof =
        "{\"__metadata__\":{\"pad\":\"" + pad +
        "\"},\"empty.w\":{\"dtype\":\"U32\",\"shape\":[0],\"data_offsets\":[0,0]}}";
    shard(largeDir / "model.safetensors", largeEof, 0);
    SafetensorsCheckpoint cpEof(largeDir);
    require(cpEof.require("empty.w").bytes == 0u, "> 64 KiB EOF header tensor bytes mismatch");
  }
}

void testMultiShardParallelOrdering() {
  const splash::test::TemporaryDirectory directory("splash-safetensors-multishard");
  const auto &root = directory.path();

  // Happy path across 8 shards (including > 64 KiB header on shard 0).
  const auto okDir = root / "ok";
  std::filesystem::create_directories(okDir);
  const std::string pad(70000, 'x');
  for (int i = 0; i < 8; ++i) {
    const std::string idx = std::to_string(i);
    std::string header = "{";
    if (i == 0) header += "\"__metadata__\":{\"pad\":\"" + pad + "\"},";
    header += "\"t" + idx + "\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    shard(okDir / ("shard-0" + idx + ".safetensors"), header, 16);
  }
  {
    SafetensorsCheckpoint cp(okDir);
    require(cp.names("").size() == 8u, "multi-shard tensor count mismatch");
    require(cp.names("t").size() == 8u, "multi-shard prefix count mismatch");
    require(cp.names("zzz").empty(), "multi-shard past-end prefix non-empty");
    for (int i = 0; i < 8; ++i) {
      std::array<uint8_t, 4> data{};
      cp.require("t" + std::to_string(i)).read(0, data);
      require(data == std::array<uint8_t, 4>{1, 2, 3, 4}, "multi-shard read mismatch");
    }
  }

  // Deterministic error ordering across 8 parallel shards: shard-02..shard-07 each have distinct errors.
  const auto errDir = root / "err";
  std::filesystem::create_directories(errDir);
  std::vector<std::filesystem::path> reversedPaths;
  for (int i = 0; i < 8; ++i) {
    const auto p = errDir / ("shard-0" + std::to_string(i) + ".safetensors");
    reversedPaths.push_back(p);
    if (i < 2) {
      std::string header = "{";
      if (i == 0) header += "\"__metadata__\":{\"pad\":\"" + pad + "\"},";
      header += "\"ok" + std::to_string(i) + "\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
      shard(p, header, 16);
    } else if (i == 7) {
      splash::test::writeFile(p, std::vector<uint8_t>{1, 2, 3}); // truncated
    } else {
      const std::string header =
          "{\"bad" + std::to_string(i) + "\":{\"dtype\":\"BAD_SHARD_0" + std::to_string(i) +
          "\",\"shape\":[4],\"data_offsets\":[0,16]}}";
      shard(p, header, 16);
    }
  }
  std::reverse(reversedPaths.begin(), reversedPaths.end());
  for (int iter = 0; iter < 25; ++iter) {
    rejects([&] { SafetensorsCheckpoint invalid(errDir); }, "unsupported safetensors dtype: BAD_SHARD_02",
            "multi-shard directory error ordering was non-deterministic");
    rejects([&] { SafetensorsCheckpoint invalid(reversedPaths); }, "unsupported safetensors dtype: BAD_SHARD_02",
            "multi-shard vector error ordering was non-deterministic");
  }

  // Cross-shard duplicate precedence over later malformed shard, later budget exhaustion, and later lexicographically
  // smaller duplicate (both directory and reversed-vector paths).
  {
    const auto dupMalformedDir = root / "dup-before-malformed";
    std::filesystem::create_directories(dupMalformedDir);
    const auto s0 = dupMalformedDir / "shard-00.safetensors";
    const auto s1 = dupMalformedDir / "shard-01.safetensors";
    const auto s2 = dupMalformedDir / "shard-02.safetensors";
    shard(s0, R"({"z":{"dtype":"U32","shape":[4],"data_offsets":[0,16]},"a":{"dtype":"U32","shape":[4],"data_offsets":[16,32]}})", 32);
    shard(s1, R"({"z":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})", 16);
    shard(s2, R"({"bad":{"dtype":"BAD","shape":[4],"data_offsets":[0,16]}})", 16);
    const std::vector<std::filesystem::path> rev{s2, s1, s0};
    const std::string expectedDup = "duplicate source tensor: z: " + s1.string();
    for (int iter = 0; iter < 25; ++iter) {
      rejects([&] { SafetensorsCheckpoint invalid(dupMalformedDir); }, expectedDup,
              "duplicate in shard-01 lost precedence to malformed shard-02");
      rejects([&] { SafetensorsCheckpoint invalid(rev); }, expectedDup,
              "reversed vector duplicate in shard-01 lost precedence to malformed shard-02");
    }

    // Two duplicates with opposite lexical vs shard order: shard-01 repeats "z", shard-02 repeats "a".
    shard(s2, R"({"a":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})", 16);
    for (int iter = 0; iter < 25; ++iter) {
      rejects([&] { SafetensorsCheckpoint invalid(dupMalformedDir); }, expectedDup,
              "earlier shard duplicate 'z' lost precedence to lexicographically earlier 'a' in later shard");
      rejects([&] { SafetensorsCheckpoint invalid(rev); }, expectedDup,
              "reversed vector earlier shard duplicate 'z' lost precedence to 'a'");
    }

    // Cross-shard duplicate in shard-01 beats intra-shard range overlap in shard-01 (both directory and reversed-vector).
    shard(s1, R"({"z":{"dtype":"U32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})", 16);
    shard(s2, R"({"c":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})", 16);
    rejects([&] { SafetensorsCheckpoint invalid(dupMalformedDir); }, expectedDup,
            "cross-shard duplicate in shard-01 lost precedence to intra-shard overlap in shard-01");
    rejects([&] { SafetensorsCheckpoint invalid(rev); }, expectedDup,
            "reversed vector cross-shard duplicate in shard-01 lost precedence to intra-shard overlap");
    // Positive control: once shard-01's duplicate "z" is renamed to "y", intra-shard overlap in shard-01 surfaces.
    shard(s1, R"({"y":{"dtype":"U32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})", 16);
    rejects([&] { SafetensorsCheckpoint invalid(dupMalformedDir); }, "overlapping source tensors: " + s1.string(),
            "positive control did not surface intra-shard overlap in shard-01");
    rejects([&] { SafetensorsCheckpoint invalid(rev); }, "overlapping source tensors: " + s1.string(),
            "reversed vector positive control did not surface intra-shard overlap in shard-01");

    // Duplicate in shard-01 before metadata budget exhaustion in shard-02 (3 x 90 MiB = 270 MiB > 256 MiB kMaxMetadataBytes,
    // each individual header < 100 MB kMaxHeaderBytes).
    {
      const std::string hugeMeta(90ULL * 1024 * 1024, 'm');
      shard(s0, "{\"__metadata__\":{\"pad\":\"" + hugeMeta + "\"},\"z\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[0,16]}}", 16);
      shard(s1, "{\"__metadata__\":{\"pad\":\"" + hugeMeta + "\"},\"z\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[0,16]}}", 16);
      shard(s2, "{\"__metadata__\":{\"pad\":\"" + hugeMeta + "\"},\"c\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[0,16]}}", 16);
      rejects([&] { SafetensorsCheckpoint invalid(dupMalformedDir); }, expectedDup,
              "duplicate in shard-01 lost precedence to metadata budget exhaustion in shard-02");
      rejects([&] { SafetensorsCheckpoint invalid(rev); }, expectedDup,
              "reversed vector duplicate lost precedence to metadata budget exhaustion in shard-02");
      // Positive control: renaming shard-01's "z" -> "b" actually triggers 256 MiB metadata budget exhaustion on shard-02.
      shard(s1, "{\"__metadata__\":{\"pad\":\"" + hugeMeta + "\"},\"b\":{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[0,16]}}", 16);
      rejects([&] { SafetensorsCheckpoint invalid(dupMalformedDir); },
              "safetensors header exceeds metadata or file bounds: " + s2.string(),
              "positive control did not trigger 256 MiB metadata budget exhaustion on shard-02");
      rejects([&] { SafetensorsCheckpoint invalid(rev); },
              "safetensors header exceeds metadata or file bounds: " + s2.string(),
              "reversed vector positive control did not trigger 256 MiB metadata budget exhaustion on shard-02");
    }
  }

  // Exact dtype whitelist, exact decimal integer parsing without double rounding or exponent sentinel/overflow, and
  // 65,528 / 65,529 JSON probe boundary.
  {
    const auto strictDir = root / "strict-contract";
    std::filesystem::create_directories(strictDir);
    const auto p = strictDir / "model.safetensors";
    for (const std::string_view badDtype : {"F8_E5M2", "F8_E8M0"}) {
      shard(p, "{\"a\":{\"dtype\":\"" + std::string(badDtype) + "\",\"shape\":[16],\"data_offsets\":[0,16]}}", 16);
      rejects([&] { SafetensorsCheckpoint invalid(strictDir); },
              "unsupported safetensors dtype: " + std::string(badDtype), "widened dtype accepted");
    }
    const std::string millionZeros(999'999, '0');
    const std::string badCancelHighShape =
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[0." + millionZeros + "1e99999999999999999999],\"data_offsets\":[0,1]}}";
    const std::string badCancelHighOffset =
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,0." + millionZeros + "1e9223372036854775807]}}";
    const std::string badCancelLowShape =
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[10" + millionZeros + "e-99999999999999999999],\"data_offsets\":[0,1]}}";
    for (const std::string_view badIntHeader : {
             std::string_view(R"({"a":{"dtype":"U8","shape":[1.00000000000000001],"data_offsets":[0,1]}})"),
             std::string_view(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1.00000000000000001]}})"),
             std::string_view(R"({"a":{"dtype":"U8","shape":[9007199254740992],"data_offsets":[0,0]}})"),
             std::string_view(R"({"a":{"dtype":"U8","shape":[1.1e-9223372036854775808],"data_offsets":[0,1]}})"),
             std::string_view(R"({"a":{"dtype":"U8","shape":[10e9223372036854775807],"data_offsets":[0,1]}})"),
             std::string_view(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[1.0e-9223372036854775808,1]}})"),
             std::string_view(badCancelHighShape),
             std::string_view(badCancelHighOffset),
             std::string_view(badCancelLowShape)}) {
      shard(p, badIntHeader, 16);
      rejects([&] { SafetensorsCheckpoint invalid(strictDir); }, "invalid safetensors integer",
              "inexact or out-of-range integer accepted");
    }
    shard(p, R"({"a":{"dtype":"U8","shape":[1.6e1],"data_offsets":[0.0e99999999999999999999,16.0]}})", 16);
    {
      SafetensorsCheckpoint exactFloatInt(strictDir);
      require(exactFloatInt.require("a").shape == std::vector<uint64_t>{16}, "exact decimal float integer rejected");
    }
    shard(p, R"({"z0":{"dtype":"U8","shape":[0.0e-99999999999999999999,4],"data_offsets":[0,0]}})", 0);
    {
      SafetensorsCheckpoint zeroExp(strictDir);
      require(zeroExp.require("z0").bytes == 0u, "zero significand with extreme negative exponent rejected");
    }
    shard(p, R"({"empty":{"dtype":"U8","shape":[0,9007199254740991],"data_offsets":[0,0]}})", 0);
    {
      SafetensorsCheckpoint maxSafeDim(strictDir);
      require(maxSafeDim.require("empty").shape[1] == 9007199254740991ULL, "2^53 - 1 safe integer rejected");
    }
    for (const size_t targetJsonBytes : {size_t{65528}, size_t{65529}}) {
      const std::string prefix = R"({"__metadata__":{"pad":")";
      const std::string suffix = R"("},"a":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})";
      const std::string filler(targetJsonBytes - prefix.size() - suffix.size(), 'x');
      const std::string hdr = prefix + filler + suffix;
      require(hdr.size() == targetJsonBytes, "probe boundary header size mismatch");
      shard(p, hdr, 16);
      SafetensorsCheckpoint boundaryCp(strictDir);
      require(boundaryCp.require("a").bytes == 16u, "65,528/65,529 probe boundary failed");
    }
    // Intra-shard duplicate with identical [0,16) offsets must surface "duplicate source tensor: a" (not overlap),
    // and intra-shard duplicate in shard-00 must beat malformed shard-01.
    shard(p, R"({"a":{"dtype":"U32","shape":[4],"data_offsets":[0,16]},"a":{"dtype":"U32","shape":[4],"data_offsets":[0,16]}})", 16);
    rejects([&] { SafetensorsCheckpoint invalid(strictDir); }, "duplicate source tensor: a: " + p.string(),
            "intra-shard duplicate with identical offsets reported overlap instead of duplicate");
    const auto p2 = strictDir / "z-bad.safetensors";
    shard(p, R"({"a":{"dtype":"U32","shape":[4],"data_offsets":[0,16]},"a":{"dtype":"U32","shape":[4],"data_offsets":[16,32]}})", 32);
    shard(p2, R"({"bad":{"dtype":"BAD","shape":[4],"data_offsets":[0,16]}})", 16);
    rejects([&] { SafetensorsCheckpoint invalid(strictDir); }, "duplicate source tensor: a: " + p.string(),
            "intra-shard duplicate in shard 0 lost precedence to malformed shard 1");
    std::filesystem::remove(p2);

    // Public vector<path> constructor bounds: empty vector and >1024 shards.
    rejects([&] { SafetensorsCheckpoint invalid(std::vector<std::filesystem::path>{}); },
            "no safetensors weights provided", "empty shard vector accepted");
    rejects([&] { SafetensorsCheckpoint invalid(std::vector<std::filesystem::path>(1025, p)); },
            "too many source shards", "1025 shard vector accepted");
  }
}
}
int main() {
  try {
    testOqh();
    testStrictJsonAndUtf8();
    testLargeHeaderEmptyAndPrefixBounds();
    testMultiShardParallelOrdering();
    const splash::test::TemporaryDirectory directory("splash-safetensors-checkpoint");
    const std::filesystem::path &root = directory.path();
    shard(root / "model.safetensors", valid);
    SafetensorsCheckpoint source(root);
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

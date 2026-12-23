// The weights of image and video models that the GPU writes out (diffusion/
// Checkpoint.hpp, StoredWeights.hpp, BlockStack.hpp, diffusion_written_rows), from
// synthetic files:
//
// - blocks of a GGUF in every type that a projection takes, one type beside another
//   and beside 16-bit and fp32 numbers in one projection, as bf16 rows, which are the
//   values that llama.cpp gives rounded once, and as int8 ones, which are those of
//   Comfy-Org's int8 weights made of the same values, with the scales for the GPU and
//   for the Neural Engine;
// - the same of fp8 files: Comfy-Org's, with one scale, by its name of now and of
//   before, or with none, and torchao's, with a scale a row; and of Comfy-Org's NVFP4,
//   whose codes and scales lie in an order of their own, with a scale an input, too;
// - what the CPU computes with of such files: maps, whole and in part, tables and
//   tensors;
// - the names that a file has: behind a prefix, llama.cpp's of a text encoder, and
//   the shape that a GGUF states apart; and what is refused, by name.
//
//   diffusion-packed METALLIB
#include "DiffusionReference.hpp"
#include "GgufFormatReference.hpp"
#include "TestBuffers.hpp"
#include "TestCheckpoint.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "diffusion/BlockStack.hpp"
#include "diffusion/Checkpoint.hpp"
#include "diffusion/StoredWeights.hpp"
#include "metal/abi/Diffusion.h"
#include "ops/RowCopy.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace splash::diffusion;
namespace gguf = splash::test::gguf;
using gguf_reference::Fmt;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::model::SafetensorsCheckpoint;
using splash::test::Matrix;
using splash::test::rejects;
using splash::test::require;
using splash::test::SyntheticTensor;
using splash::test::TemporaryDirectory;

std::mt19937 rng(5);
constexpr uint32_t kInputs = 512, kRows = 64;

// The formats that a GGUF's projections have here.
std::vector<Fmt> formats() {
  std::vector<Fmt> formats;
  for (const auto &[type, traits] : splash::model::kGgmlTypes)
    if (const auto format = splash::diffusion::packedType({nullptr, traits.name, {}, 0, 0})) formats.push_back(Fmt(*format));
  return formats;
}

// Modules of `kInputs` inputs, whose names the tests make, and their values in fp32.
struct Modules final {
  std::map<std::string, std::vector<float>> values;
  std::vector<gguf::Tensor> stored;

  void add(const std::string &name, uint32_t type, std::vector<uint8_t> data, std::vector<float> held,
           uint64_t width = kInputs) {
    stored.push_back({name, {width, held.size() / width}, type, std::move(data)});
    values[name] = std::move(held);
  }
  void packed(const std::string &name, Fmt format, uint32_t rows) {
    std::vector<uint8_t> data = gguf_reference::makeNative(format, rows, kInputs, rng);
    std::vector<float> held(size_t{rows} * kInputs);
    const size_t bytes = data.size() / rows;
    for (uint32_t row = 0; row < rows; ++row)
      gguf_reference::rowValues(format, &data[row * bytes], kInputs, &held[size_t{row} * kInputs]);
    add(name, kQuantFormats[format].ggml_type, std::move(data), std::move(held));
  }
  template <class T> void numbers(const std::string &name, uint32_t type, uint32_t rows, uint64_t width = kInputs) {
    std::normal_distribution<float> normal(0.0f, 0.05f);
    std::vector<uint8_t> data(rows * width * sizeof(T));
    std::vector<float> held(rows * width);
    for (size_t i = 0; i < held.size(); ++i) {
      const T number = T(normal(rng));
      std::memcpy(&data[i * sizeof number], &number, sizeof number);
      held[i] = float(number);
    }
    add(name, type, std::move(data), std::move(held), width);
  }
  void write(const std::filesystem::path &path, std::vector<gguf::Key> keys = {}) const {
    splash::test::writeFile(path, gguf::file(keys, stored));
  }
};

// Compares what the GPU finds of a block's heads, `what`, with these values.
void checkHeads(MetalBackend &backend, const std::string &what, BlockStack &stack, std::span<const float> expected,
                bool int8) {
  const auto outputs = static_cast<uint32_t>(expected.size() / kInputs);
  const MetalBuffer values = splash::test::sharedBuffer(backend, expected.size() * 2),
                    scales = splash::test::sharedBuffer(backend, outputs * sizeof(float)),
                    halves = splash::test::sharedBuffer(backend, outputs * sizeof(__fp16));
  for (int time = 0; time < 2; ++time)
    stack.run([&](splash::metal::CommandGraph &graph, uint32_t, const BlockWeights &block) {
      const ProjectionWeights &w = block.heads;
      require(w.outputs == outputs && w.inputs == kInputs && w.quantized() == int8, what + ": another projection");
      const uint32_t width = kInputs / (int8 ? 2 : 1);  // two-byte values
      splash::ops::RowCopy::add(graph, w.values, {0, width, 0}, values, {0, width, 0}, outputs, width);
      if (!int8) return;
      splash::ops::RowCopy::add(graph, w.scales, {0, 2 * outputs, 0}, scales, {0, 2 * outputs, 0}, 1, 2 * outputs);
      splash::ops::RowCopy::add(graph, w.aneScales, {0, outputs, 0}, halves, {0, outputs, 0}, 1, outputs);
    });
  if (!int8) {
    const auto *const made = static_cast<const __bf16 *>(values.contents());
    for (size_t i = 0; i < expected.size(); ++i)
      require(float(made[i]) == float(__bf16(expected[i])),
              what + ": value " + std::to_string(i) + " is " + std::to_string(float(made[i])) + ", not " +
                  std::to_string(expected[i]));
    return;
  }
  Matrix rows(expected.begin(), expected.end());
  const splash::test::Int8Rows wanted = splash::test::quantizeRotated(rows, kInputs);
  const auto *const codes = static_cast<const int8_t *>(values.contents());
  for (size_t i = 0; i < expected.size(); ++i)  // a value halfway between two codes may take either
    require(std::abs(int(codes[i]) - int(wanted.codes[i])) <= 1, what + ": code " + std::to_string(i) + " differs");
  for (uint32_t row = 0; row < outputs; ++row) {
    const float scale = static_cast<const float *>(scales.contents())[row];
    require(std::abs(scale - wanted.scales[row]) <= 1e-5f * wanted.scales[row], what + ": a scale differs");
    require(static_cast<const __fp16 *>(halves.contents())[row] == __fp16(scale * DIFFUSION_ANE_UNIT),
            what + ": the Neural Engine's scale differs");
  }
}

// A block whose heads are these ranges; the other projections are `plain`'s.
BlockSource blockOf(const ProjectionSource &heads, Arithmetic packed = Arithmetic::Bf16) {
  return {.attentionNorm = {}, .feedForwardNorm = {}, .queryNorm = {}, .keyNorm = {}, .heads = heads,
          .attention = {{"plain", 0, 128}}, .gate = {{"plain", 0, 128}}, .feedForward = {{"plain", 0, 128}},
          .packedArithmetic = packed};
}

// Runs it in both arithmetics.
void checkBlock(MetalBackend &backend, splash::model::SsdReaders &readers, const std::string &what,
                const std::shared_ptr<const SafetensorsCheckpoint> &checkpoint, const ProjectionSource &heads,
                const std::map<std::string, std::vector<float>> &values) {
  std::vector<float> expected;
  for (const auto &[module, first, count] : heads) {
    const std::span held = std::span(values.at(module + ".weight")).subspan(first * kInputs, count * kInputs);
    // Numbers beside packed rows are bf16 before anything else.
    const bool packed = packedModule(*checkpoint, module).has_value();
    std::ranges::transform(held, std::back_inserter(expected),
                           [&](float value) { return packed ? value : float(__bf16(value)); });
  }
  for (const Arithmetic arithmetic : {Arithmetic::Bf16, Arithmetic::Int8}) {
    const bool int8 = arithmetic == Arithmetic::Int8;
    const BlockSource source = blockOf(heads, arithmetic);
    BlockStack stack(backend, readers, checkpoint, {source});
    require(int8Projections(*checkpoint, std::span(&source, 1)) == int8, what + ": counts other int8 projections");
    checkHeads(backend, what + (int8 ? " as int8" : " as bf16"), stack, expected, int8);
  }
}

void testGguf(MetalBackend &backend, splash::model::SsdReaders &readers) {
  const TemporaryDirectory directory("diffusion-packed");
  Modules modules;
  modules.numbers<__bf16>("plain.weight", 30, 128);
  modules.numbers<__fp16>("half.weight", 1, kRows);
  modules.numbers<float>("float.weight", 0, kRows);
  for (const Fmt format : formats()) modules.packed(std::string(kQuantFormats[format].name) + ".weight", format, 2 * kRows);
  modules.write(directory.path() / "model.gguf");
  const auto checkpoint = openCheckpoint(backend, directory.path() / "model.gguf");
  for (const Fmt format : formats()) {
    const std::string name = kQuantFormats[format].name;
    checkBlock(backend, readers, name, checkpoint, {{name, 0, 2 * kRows}}, modules.values);
  }
  // Types side by side, and parts of modules in another order.
  checkBlock(backend, readers, "types side by side", checkpoint,
             {{"q4k", 32, 96}, {"half", 0, kRows}, {"q80", 0, 32}, {"float", 0, kRows}, {"plain", 0, kRows}, {"q6k", 64, kRows}},
             modules.values);

  // What the CPU computes with.
  for (const char *const name : {"q80", "q4k", "q2k"}) {
    const std::vector<float> &values = modules.values.at(std::string(name) + ".weight");
    const AffineMap whole = loadMap(*checkpoint, name, 2 * kRows, kInputs),
                    part = loadMap(*checkpoint, {name, 40, 24}, kInputs);
    require(whole.weights == values && std::ranges::equal(part.weights, std::span(values).subspan(40 * kInputs, 24 * kInputs)),
            std::string(name) + ": a map has other weights");
    const std::vector<uint32_t> rows{7, 0, 127, 7};
    std::vector<float> read(rows.size() * kInputs);
    const StoredTable table = storedTable(*checkpoint, name);
    require(table.packed() && table.rows() == 2 * kRows, std::string(name) + ": another table");
    table.write(rows, read);
    for (size_t i = 0; i < rows.size(); ++i)
      require(std::ranges::equal(std::span(read).subspan(i * kInputs, kInputs),
                                 std::span(values).subspan(rows[i] * kInputs, kInputs)),
              std::string(name) + ": a row of the table differs");
    require(loadTensor(*checkpoint, std::string(name) + ".weight", {0, kInputs}).values == values,
            std::string(name) + ": a tensor has other values");
  }
  rejects([&] { static_cast<void>(storedProjection(*checkpoint, {{"q4k", 0, 64}})); }, "not of multiples of 256 and 128",
          "a part of a tile was loaded");
}

// The memory for what the GPU writes of a file's blocks goes with the file.
void testLetGo(MetalBackend &backend, splash::model::SsdReaders &readers, const std::filesystem::path &path) {
  const auto own = openCheckpoint(backend, path), other = openCheckpoint(backend, path);
  const BlockSource plain = blockOf({{"plain", 0, 128}});
  BlockStack stack(backend, readers, own, {plain, plain});
  const MetalBuffer seen = splash::test::sharedBuffer(backend, kInputs * 2);
  const auto run = [&](const std::vector<uint32_t> &order) {
    stack.run(
        [&](splash::metal::CommandGraph &graph, uint32_t, const BlockWeights &block) {
          splash::ops::RowCopy::add(graph, block.heads.values, {0, kInputs, 0}, seen, {0, kInputs, 0}, 1, kInputs);
        },
        {}, false, {.first = 0, .end = static_cast<uint32_t>(order.size()), .order = order});
    return backend.memoryStats().allocatedBytes;
  };
  const uint64_t alone = run({0, 1});
  require(stack.include(other, std::vector{blockOf({{"one", 0, 128}})}) == 2, "the other file's block has another place");
  require(run({0, 2, 1}) >= alone + 128 * kInputs * 2, "nothing was written out");
  stack.exclude(*other);
  require(run({0, 1}) == alone, "what was written out of a file that is gone stays");
}

// E4M3 rows and what they stand for.
struct Fp8 final {
  std::vector<uint8_t> codes;
  std::vector<float> values;
  Fp8(uint32_t rows, std::span<const float> scales) : codes(size_t{rows} * kInputs), values(codes.size()) {
    for (size_t i = 0; i < codes.size(); ++i) {
      codes[i] = uint8_t(rng());
      if ((codes[i] & 127) == 127) codes[i] ^= 1;  // no number
      values[i] = gguf_reference::e4m3(codes[i]) * scales[scales.size() == 1 ? 0 : i / kInputs];
    }
  }
};

void testFp8(MetalBackend &backend, splash::model::SsdReaders &readers) {
  const TemporaryDirectory directory("diffusion-fp8");
  std::vector<SyntheticTensor> tensors;
  std::map<std::string, std::vector<float>> values;
  const auto add = [&]<class T>(const std::string &name, const char *dtype, std::vector<uint64_t> shape,
                                const std::vector<T> &held) {
    const auto *const bytes = reinterpret_cast<const uint8_t *>(held.data());
    tensors.push_back({name, dtype, std::move(shape), {bytes, bytes + held.size() * sizeof(T)}});
  };
  std::vector<__bf16> plain(128 * kInputs);
  std::ranges::generate(plain, [&] { return __bf16(float(rng() % 1000) / 1e4f - 0.05f); });
  add("plain.weight", "BF16", {128, kInputs}, plain);
  values["plain.weight"].assign(plain.begin(), plain.end());
  std::uniform_real_distribution<float> scale(0.0002f, 0.002f);
  // By the parts that a file names the codes and the scales by.
  struct Kind final {
    std::string name, codes, scales;
    size_t count;  // of scales
    std::vector<uint64_t> shape;
  };
  for (const auto &[name, codes, scales, count, shape] :
       {Kind{"one", ".weight", ".weight_scale", 1, {}}, Kind{"before", ".weight", ".scale_weight", 1, {1}},
        Kind{"none", ".weight", "", 1, {}}, Kind{"rows", "._weight_qdata", "._weight_scale", 128, {128, 1}}}) {
    std::vector<float> held(count, 1.0f);
    if (!scales.empty()) std::ranges::generate(held, [&] { return scale(rng); });
    const Fp8 made(128, held);
    add(name + codes, "F8_E4M3", {128, kInputs}, made.codes);
    if (!scales.empty()) add(name + scales, "F32", shape, held);
    values[name + ".weight"] = made.values;
  }
  // NVFP4: codes of four bits, the first in a byte's high half, a scale of fp8 for 16
  // values, and one for all; those of a second module go with a scale an input.
  for (const std::string name : {"nvfp4", "awq"}) {
    constexpr uint32_t kGroups = kInputs / 16;
    std::vector<uint8_t> codes(256 * kInputs / 2), groups(256 * kGroups);
    std::ranges::generate(codes, [&] { return uint8_t(rng()); });
    std::ranges::generate(groups, [&] { return uint8_t(0x30 + rng() % 0x30); });
    const std::vector<float> whole{scale(rng) / 100};
    std::vector<__bf16> inputs(kInputs);
    std::ranges::generate(inputs, [&] { return __bf16(name == "awq" ? 0.5f + float(rng() % 1000) / 800 : 1.0f); });
    std::vector<float> &held = values[name + ".weight"];
    for (uint32_t row = 0; row < 256; ++row)
      for (uint32_t i = 0; i < kInputs; ++i) {
        const uint8_t pair = codes[(row * kInputs + i) / 2], code = i % 2 ? pair & 15 : pair >> 4;
        // As ck.from_blocked finds the scale of a row's group: tiles of 128 rows by 4
        // groups, each [32][4][4], of row 32 b + a at [a][b].
        const uint32_t group = i / 16, tile = row / 128 * (kGroups / 4) + group / 4, within = row % 128;
        const float fine = gguf_reference::e4m3(groups[tile * 512 + within % 32 * 16 + within / 32 * 4 + group % 4]);
        held.push_back(float(kFP4Values[code]) * (fine / 256.0f * (128.0f * whole[0])) * float(inputs[i]));
      }
    add(name + ".weight", "U8", {256, kInputs / 2}, codes);
    add(name + ".weight_scale", "F8_E4M3", {256, kGroups}, groups);
    add(name + ".weight_scale_2", "F32", {}, whole);
    if (name == "awq") add(name + ".pre_quant_scale", "BF16", {kInputs}, inputs);
  }
  // A file that was cast to fp8 whole has its norms and biases in it, too.
  const Fp8 cast(128 / kInputs + 1, std::array{1.0f});
  add("cast.bias", "F8_E4M3", {128}, std::vector(cast.codes.begin(), cast.codes.begin() + 128));
  add("norm.weight", "F8_E4M3", {128}, std::vector(cast.codes.begin(), cast.codes.begin() + 128));
  // Scales of another kind than fp8's, which ComfyUI's mxfp8 has.
  const Fp8 other(128, std::array{1.0f});
  const std::string mx = R"({"format": "mxfp8"})";
  add("cast.weight", "F8_E4M3", {128, kInputs}, other.codes);
  for (const std::string name : {"mx", "bytes"}) {
    add(name + ".weight", "F8_E4M3", {128, kInputs}, other.codes);
    add(name + ".weight_scale", "U8", {128, kInputs / 32}, std::vector<uint8_t>(128 * kInputs / 32));
  }
  add("mx.comfy_quant", "U8", {mx.size()}, std::vector<char>(mx.begin(), mx.end()));
  // Groups of 16 values that are no fours, whose scales would lie beyond the module's.
  add("odd.weight", "U8", {128, 40}, std::vector<uint8_t>(128 * 40));
  add("odd.weight_scale", "F8_E4M3", {128, 5}, std::vector<uint8_t>(128 * 5));
  add("odd.weight_scale_2", "F32", {}, std::vector{1.0f});
  add("sideless.weight", "BF16", {}, std::vector<__bf16>(1));
  // A table of int8 rows as they are.
  std::vector<int8_t> table(8 * kInputs);
  std::ranges::generate(table, [&] { return int8_t(rng() % 255 - 127); });
  const std::vector<float> tableScales{1, 2, 3, 4, 5, 6, 7, 8};
  const std::string plainly = R"({"format": "int8_tensorwise"})";
  add("table.weight", "I8", {8, kInputs}, table);
  add("table.weight_scale", "F32", {8, 1}, tableScales);
  add("table.comfy_quant", "U8", {plainly.size()}, std::vector<char>(plainly.begin(), plainly.end()));
  splash::test::writeSyntheticShard(directory.path() / "model.safetensors", tensors);

  const auto checkpoint = openCheckpoint(backend, directory.path() / "model.safetensors");
  checkBlock(backend, readers, "nvfp4", checkpoint, {{"nvfp4", 0, 256}}, values);
  checkBlock(backend, readers, "nvfp4 with scales of its inputs, in parts beside others", checkpoint,
             {{"awq", 64, 128}, {"one", 0, 64}, {"plain", 0, 64}, {"nvfp4", 96, 128}}, values);
  testLetGo(backend, readers, directory.path() / "model.safetensors");
  std::vector<float> read(kInputs);
  storedTable(*checkpoint, "table").read(5, read);
  for (uint32_t i = 0; i < kInputs; ++i)
    require(read[i] == 6.0f * table[5 * kInputs + i], "a table of int8 rows that are not rotated differs");
  for (const std::string name : {"nvfp4", "awq"}) {
    const std::span held(values.at(name + ".weight"));
    require(inputsOf(*checkpoint, name) == kInputs, name + ": a column of NVFP4 holds two values");
    const AffineMap map = loadMap(*checkpoint, {name, 100, 100}, kInputs);
    std::vector<float> row(kInputs);
    storedTable(*checkpoint, name).read(200, row);
    for (size_t i = 0; i < map.weights.size(); ++i)
      require(std::abs(map.weights[i] - held[100 * kInputs + i]) <= 1e-6f * std::abs(held[100 * kInputs + i]),
              name + ": a map of NVFP4 has other weights");
    require(row == loadMap(*checkpoint, {name, 200, 1}, kInputs).weights,
            name + ": a row of a table of NVFP4 differs");
  }
  const std::span norm(cast.values.data(), 128);
  require(std::ranges::equal(loadTensor(*checkpoint, "norm.weight", {128}).values, norm) &&
              std::ranges::equal(loadMap(*checkpoint, "cast", 128, kInputs).bias, norm),
          "a norm or a bias in fp8 has other values");
  rejects([&] { static_cast<void>(storedProjection(*checkpoint, {{"mx", 0, 128}})); }, "mxfp8",
          "weights of another format were taken for fp8");
  rejects([&] { static_cast<void>(loadMap(*checkpoint, "odd", 128, 80)); }, "multiple of 64 inputs",
          "NVFP4 of five groups a row was taken");
  rejects([&] { static_cast<void>(storedTable(*checkpoint, "sideless")); }, "sideless", "a table without sides was taken");
  rejects([&] { static_cast<void>(storedProjection(*checkpoint, {{"bytes", 0, 128}})); }, "holds U8 values",
          "bytes were taken for scales");
  for (const std::string name : {"one", "before", "none", "rows"}) {
    checkBlock(backend, readers, "fp8, scales: " + name, checkpoint, {{name, 64, 64}, {"plain", 0, 32}, {name, 0, 32}}, values);
    const AffineMap map = loadMap(*checkpoint, {name, 3, 100}, kInputs);
    require(std::ranges::equal(map.weights, std::span(values.at(name + ".weight")).subspan(3 * kInputs, 100 * kInputs)),
            name + ": a map of fp8 has other weights");
    std::vector<float> row(kInputs);
    storedTable(*checkpoint, name).read(9, row);
    require(std::ranges::equal(row, std::span(values.at(name + ".weight")).subspan(9 * kInputs, kInputs)),
            name + ": a row of a table of fp8 differs");
  }
}

void testNames(MetalBackend &backend) {
  const TemporaryDirectory directory("diffusion-names");
  Modules prefixed;
  prefixed.packed("model.diffusion_model.layers.0.w.weight", Fmt(GGUF_FMT_Q4K), 8);
  prefixed.numbers<float>("vae.other", 0, 2);
  prefixed.numbers<float>("model.diffusion_model.taps.weight", 0, 6, 8);
  prefixed.write(directory.path() / "prefixed.gguf",
                 {gguf::int32ArrayKey("comfy.gguf.orig_shape.model.diffusion_model.taps.weight", {2, 3, 2, 4})});
  const auto image = openCheckpoint(backend, directory.path() / "prefixed.gguf");
  require(image->names("") == std::vector<std::string>{"layers.0.w.weight", "taps.weight"}, "a prefix stays");
  require(image->require("layers.0.w.weight").shape == std::vector<uint64_t>{8, kInputs} &&
              image->require("taps.weight").shape == std::vector<uint64_t>{2, 3, 2, 4},
          "a GGUF's tensor has another shape");
  image->checkUnchanged();
  // Sides whose product is past 64 bits, and others than the values are for.
  for (const auto &[sides, says] : {std::pair{std::vector<int32_t>{65536, 65536, 65536, 65536}, "overflows"},
                                    {{2, 3, 2, 5}, "other values than its shape"}}) {
    prefixed.write(directory.path() / "wrong.gguf",
                   {gguf::int32ArrayKey("comfy.gguf.orig_shape.model.diffusion_model.taps.weight", sides)});
    rejects([&] { static_cast<void>(openCheckpoint(backend, directory.path() / "wrong.gguf")); }, says,
            "a GGUF's tensor was taken for another shape");
  }

  const std::vector<std::pair<std::string, std::string>> names{
      {"token_embd", "model.embed_tokens"},
      {"output_norm", "model.norm"},
      {"blk.3.attn_norm", "model.layers.3.input_layernorm"},
      {"blk.3.ffn_norm", "model.layers.3.post_attention_layernorm"},
      {"blk.3.attn_q", "model.layers.3.self_attn.q_proj"},
      {"blk.3.attn_k", "model.layers.3.self_attn.k_proj"},
      {"blk.3.attn_v", "model.layers.3.self_attn.v_proj"},
      {"blk.3.attn_output", "model.layers.3.self_attn.o_proj"},
      {"blk.3.attn_q_norm", "model.layers.3.self_attn.q_norm"},
      {"blk.3.attn_k_norm", "model.layers.3.self_attn.k_norm"},
      {"blk.3.ffn_gate", "model.layers.3.mlp.gate_proj"},
      {"blk.3.ffn_up", "model.layers.3.mlp.up_proj"},
      {"blk.3.ffn_down", "model.layers.3.mlp.down_proj"}};
  Modules text;
  for (const auto &[theirs, ours] : names) text.numbers<float>(theirs + ".weight", 0, 1);
  text.write(directory.path() / "text.gguf", {gguf::stringKey("general.architecture", "qwen3")});
  const auto encoder = openCheckpoint(backend, directory.path() / "text.gguf");
  for (const auto &[theirs, ours] : names)
    require(encoder->find(ours + ".weight"), theirs + " is not " + ours);
  text.write(directory.path() / "apart.gguf", {gguf::stringKey("general.architecture", "qwen3vl")});
  rejects([&] { static_cast<void>(openCheckpoint(backend, directory.path() / "apart.gguf")); },
          "vision tower in a file of its own", "a Qwen3-VL without its tower was taken for a Qwen3");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2, "usage: diffusion-packed METALLIB");
      MetalBackend backend(argv[1]);
      splash::model::SsdReaders readers(4);
      testGguf(backend, readers);
      testFp8(backend, readers);
      testNames(backend);
      std::cout << "diffusion_packed_test: PASS, " << formats().size() << " types of a GGUF, and fp8 and NVFP4\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_packed_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}

// The weights of image and video generation (diffusion/StoredWeights.hpp,
// BlockStack.hpp, Adapter.hpp) from synthetic checkpoints, whose tensors lie
// at odd offsets of their files:
//
// - tensors of every floating-point type, as bf16 and as fp32, maps of them,
//   with biases and without, and of rows' norms, tables of embeddings, and
//   projections of parts of one or several int8 or floating-point modules;
// - the types, shapes and quantizations that are refused, by name;
// - a stack of blocks of two sizes, run over and over, from a drive that reads
//   ahead and from one the GPU waits for, whose blocks come to stay in memory:
//   the GPU reads each block's own weights in each run, also after a run that
//   was given up, of which it runs no further block, and after a read that
//   failed;
// - adapters: the updates of int8 and bf16 projections and of modules in fp32
//   that a stack of files makes, each with names and a scale of its own, against
//   the sum of the files' own products in fp64, the ranks that each part of the
//   outputs reads, the two sizes that blocks of many ranks come in, and the files
//   that are refused;
// - the marks of blocks that attend in int8, beside their queries whatever a
//   model names the attention.
//
//   diffusion-weights METALLIB
#include "DiffusionReference.hpp"
#include "TestBuffers.hpp"
#include "TestCheckpoint.hpp"
#include "AwakeClock.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "diffusion/Adapter.hpp"
#include "diffusion/Attention.hpp"
#include "diffusion/AttentionChoice.hpp"
#include "diffusion/BlockStack.hpp"
#include "diffusion/StoredWeights.hpp"
#include "ops/RowCopy.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <latch>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace splash::diffusion;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::model::SafetensorsCheckpoint;
using splash::model::SsdReaders;
using splash::test::Matrix;
using splash::test::quantize;
using splash::test::randomBf16;
using splash::test::rejects;
using splash::test::require;
using splash::test::SyntheticTensor;
using splash::test::TemporaryDirectory;

std::mt19937 rng(11);

template <class T> std::span<const T> contents(const MetalBuffer &buffer) {
  return {static_cast<const T *>(buffer.contents()), buffer.sizeBytes() / sizeof(T)};
}

// 67 bytes, after which tensors lie at odd offsets.
const std::string kConvrot = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";

// A checkpoint in the making, and the values of its tensors.
class Weights final {
public:
  void bytes(const std::string &name, const std::string &dtype, std::vector<uint64_t> shape,
             std::vector<uint8_t> data) {
    tensors_.push_back({name, dtype, std::move(shape), std::move(data)});
  }
  void floats(const std::string &name, const std::string &dtype, std::vector<uint64_t> shape,
              std::vector<float> values = {}) {
    uint64_t count = 1;
    for (const uint64_t dimension : shape) count *= dimension;
    if (values.empty()) {
      std::normal_distribution<float> normal(0.0f, 0.3f);
      values.resize(count);
      for (float &value : values) value = normal(rng);
    }
    std::vector<uint8_t> data;
    const auto store = [&]<class T>(T) {
      data.resize(count * sizeof(T));
      for (uint64_t i = 0; i < count; ++i) {
        const T stored = T(values[i]);
        std::memcpy(&data[i * sizeof(T)], &stored, sizeof(T));
        values[i] = float(stored);
      }
    };
    if (dtype == "F32") store(0.0f);
    else if (dtype == "F16") store(__fp16(0.0f));
    else store(__bf16(0.0f));
    bytes(name, dtype, std::move(shape), std::move(data));
    values_[name] = std::move(values);
  }
  void int8(const std::string &module, uint64_t outputs, uint64_t inputs, const std::string &quantization = kConvrot) {
    std::vector<uint8_t> data(outputs * inputs);
    for (uint8_t &value : data) value = uint8_t(int8_t(int(rng() % 255) - 127));
    values_[module + ".weight"].assign(reinterpret_cast<int8_t *>(data.data()),
                                       reinterpret_cast<int8_t *>(data.data()) + data.size());
    bytes(module + ".weight", "I8", {outputs, inputs}, std::move(data));
    bytes(module + ".comfy_quant", "U8", {quantization.size()}, {quantization.begin(), quantization.end()});
    floats(module + ".weight_scale", "F32", {outputs, 1});
  }
  // A module of `dtype` weights.
  void module(const std::string &name, const std::string &dtype, uint64_t outputs, uint64_t inputs) {
    if (dtype == "I8") int8(name, outputs, inputs);
    else floats(name + ".weight", dtype, {outputs, inputs});
  }

  [[nodiscard]] const std::vector<float> &values(const std::string &name) const { return values_.at(name); }
  // Written to `path`, a directory's model.safetensors or a file of its own.
  void write(const std::filesystem::path &path) const { splash::test::writeSyntheticShard(path, tensors_); }
  // As another program has them, in place of those of `under`. No read may go past
  // the end of a tensor.
  // `refuses`: whether the program gives none for now.
  [[nodiscard]] std::shared_ptr<const SafetensorsCheckpoint>
  given(std::shared_ptr<const SafetensorsCheckpoint> under = nullptr,
        const std::atomic<bool> *refuses = nullptr) const {
    std::vector<SafetensorsCheckpoint::Tensor> tensors;
    for (const SyntheticTensor &tensor : tensors_) tensors.push_back({tensor.name, tensor.dtype, tensor.shape});
    return std::make_shared<const SafetensorsCheckpoint>(
        "given by a program", tensors,
        [held = tensors_, refuses](size_t tensor, uint64_t offset, std::span<uint8_t> bytes) {
          require(!refuses || !*refuses, "the program gives nothing");
          const std::vector<uint8_t> &data = held.at(tensor).data;
          require(offset + bytes.size() <= data.size(), "a read goes past the end of a given tensor");
          std::copy_n(&data[offset], bytes.size(), bytes.begin());
        },
        std::move(under));
  }

private:
  std::vector<SyntheticTensor> tensors_;
  std::map<std::string, std::vector<float>> values_;
};

// A projection read whole, as a stack of blocks reads it in parts.
ProjectionWeights loadProjection(MetalBackend &backend, const SafetensorsCheckpoint &checkpoint,
                                 const ProjectionSource &source) {
  const StoredProjection stored = storedProjection(checkpoint, source);
  return {stored.outputs, stored.inputs, loadPieces(backend, stored.values, "values"),
          loadPieces(backend, stored.scales, "scales"), loadPieces(backend, stored.bias, "bias")};
}

void testTensors(MetalBackend &backend) {
  const TemporaryDirectory directory("diffusion-tensors");
  Weights weights;
  weights.bytes("odd", "U8", {1}, {0});
  // More values than one read takes.
  for (const std::string dtype : {"BF16", "F16", "F32"}) weights.floats(dtype, dtype, {3001, 1000});
  weights.floats("map.weight", "F16", {3, 2, 1, 1});
  weights.floats("map.bias", "F32", {3});
  weights.floats("unbiased.weight", "BF16", {3, 2});
  weights.int8("int8", 3, 512);
  weights.floats("int8.bias", "F32", {3});
  weights.int8("narrow", 3, 128);
  weights.write(directory.path() / "model.safetensors");
  const SafetensorsCheckpoint checkpoint(directory.path());
  for (const std::string dtype : {"BF16", "F16", "F32"}) {
    const std::vector<float> &expected = weights.values(dtype);
    const StoredTensor fp32 = loadTensor(checkpoint, dtype, {0, 1000});
    require(fp32.shape == std::vector<uint64_t>{3001, 1000} && fp32.values == expected,
            dtype + " values differ as fp32");
    const MetalBuffer bf16 = loadBf16(backend, checkpoint, dtype);
    require(std::ranges::equal(contents<__bf16>(bf16), expected, {}, [](__bf16 value) { return float(value); },
                               [](float value) { return float(__bf16(value)); }),
            dtype + " values differ as bf16");
  }
  rejects([&] { (void)loadBf16(backend, checkpoint, "odd"); }, "odd holds U8 values", "U8 values loaded as bf16");
  rejects([&] { (void)loadTensor(checkpoint, "none", {}); }, "none", "a tensor that is not there was loaded");
  rejects([&] { (void)loadTensor(checkpoint, "F16", {3000, 1000}); }, "F16 does not have the shape",
          "a tensor of another shape was loaded");

  const AffineMap map = loadMap(checkpoint, "map", 0, 2);
  require(map.weights == weights.values("map.weight") && map.bias == weights.values("map.bias"),
          "a map's values differ");
  rejects([&] { (void)loadMap(checkpoint, "map", 3, 3); }, "map does not map 3 inputs to 3 outputs",
          "a map of other inputs was loaded");
  const AffineMap unbiased = loadMap(checkpoint, "unbiased", 0, 2);
  require(unbiased.weights == weights.values("unbiased.weight") && unbiased.bias == std::vector<float>(3),
          "a map without a bias differs");

  // The rows that int8 codes stand for, rotated back.
  splash::test::Matrix rows(weights.values("int8.weight").begin(), weights.values("int8.weight").end());
  for (size_t i = 0; i < rows.size(); ++i) rows[i] *= weights.values("int8.weight_scale")[i / 512];
  splash::test::rotate(rows);
  const AffineMap int8 = loadMap(checkpoint, "int8", 3, 512);
  require(int8.bias == weights.values("int8.bias") &&
              std::ranges::equal(int8.weights, rows, [](float a, double b) { return std::abs(a - b) < 1e-3; }),
          "a map of int8 weights differs");
  // Some of the outputs.
  const AffineMap some = loadMap(checkpoint, {"int8", 1, 2}, 512);
  require(std::ranges::equal(some.weights, std::span(int8.weights).subspan(512)) &&
              std::ranges::equal(some.bias, std::span(int8.bias).subspan(1)),
          "a map of some outputs differs");
  rejects([&] { (void)loadMap(checkpoint, {"int8", 2, 2}, 512); }, "int8 does not map 512 inputs to 4 outputs",
          "outputs that a module does not have were loaded");
  rejects([&] { (void)loadMap(checkpoint, "narrow", 3, 128); }, "narrow does not hold int8 rows of a multiple of 256",
          "int8 weights of a part of a rotation were loaded");
}

// A map of rows' RMSNorms and LayerNorms, whose mean is not small, against fp64.
void testNormalizedMaps() {
  constexpr size_t kRows = 3, kInputs = 300, kOutputs = 5;
  constexpr float kEpsilon = 0.5f;
  const auto random = [](size_t count, float mean) {
    std::normal_distribution<float> normal(mean, 1.0f);
    std::vector<float> values(count);
    for (float &value : values) value = normal(rng);
    return values;
  };
  const AffineMap map{random(kOutputs * kInputs, 0.1f), random(kOutputs, 0.0f)};
  const std::vector<float> rows = random(kRows * kInputs, 2.0f);
  for (const bool centered : {false, true}) {
    std::vector<float> output(kRows * kOutputs);
    map.applyNormalized(rows.data(), kRows, kEpsilon, centered, output.data());
    for (size_t row = 0; row < kRows; ++row) {
      std::vector<double> values(&rows[row * kInputs], &rows[row * kInputs] + kInputs);
      const double mean = centered ? std::reduce(values.begin(), values.end()) / kInputs : 0.0;
      double square = 0.0;
      for (double &value : values) {
        value -= mean;
        square += value * value / kInputs;
      }
      for (size_t i = 0; i < kOutputs; ++i) {
        const double sum = std::inner_product(values.begin(), values.end(), &map.weights[i * kInputs], 0.0);
        require(std::abs(output[row * kOutputs + i] - (sum / std::sqrt(square + kEpsilon) + map.bias[i])) < 1e-4,
                centered ? "a map of LayerNorms differs" : "a map of RMSNorms differs");
      }
    }
  }
}

// Tables of embeddings, against what their stored rows stand for.
void testTables() {
  constexpr uint64_t kRows = 5, kWidth = 512;
  const TemporaryDirectory directory("diffusion-tables");
  Weights weights;
  weights.floats("floats.weight", "F16", {kRows, kWidth});
  weights.int8("int8", kRows, kWidth);
  weights.int8("groups", kRows, kWidth, R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64})");
  weights.write(directory.path() / "model.safetensors");
  const SafetensorsCheckpoint checkpoint(directory.path());
  for (const std::string module : {"floats", "int8"}) {
    const StoredTable table = storedTable(checkpoint, module);
    require(table.rows() == kRows, module + ": the table has other rows");
    for (uint64_t row = 0; row < kRows; ++row) {
      const auto stored = weights.values(module + ".weight").begin() + row * kWidth;
      Matrix expected(stored, stored + kWidth);
      if (module == "int8") {
        for (double &value : expected) value *= weights.values("int8.weight_scale")[row];
        splash::test::rotate(expected);
      }
      std::vector<float> values(kWidth);
      table.read(row, values);
      require(std::ranges::equal(values, expected, [](float a, double b) { return std::abs(a - b) < 1e-4; }),
              module + ": a row of the table differs");
    }
  }
  rejects([&] { (void)storedTable(checkpoint, "groups"); }, "\"convrot_groupsize\":64",
          "a table of another rotation was loaded");
}

void testProjections(MetalBackend &backend) {
  const TemporaryDirectory directory("diffusion-projections");
  Weights weights;
  weights.int8("a", 256, 512, R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})");
  weights.int8("b", 384, 512);
  weights.floats("b.bias", "F32", {384});
  for (const std::string dtype : {"BF16", "F16", "F32"}) {
    weights.floats(dtype + ".weight", dtype, {256, 512});
    weights.floats(dtype + ".bias", dtype, {256});
  }
  weights.int8("narrow", 128, 384);
  weights.int8("groups", 128, 256, R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64})");
  weights.floats("scaled.weight", "BF16", {128, 256});
  weights.write(directory.path() / "model.safetensors");
  const SafetensorsCheckpoint checkpoint(directory.path());

  // Every stored tensor of a projection, against its ranges' rows.
  const auto check = [&](const ProjectionSource &source, uint32_t outputs, uint32_t inputs, bool int8, bool biased) {
    const ProjectionWeights loaded = loadProjection(backend, checkpoint, source);
    require(loaded.outputs == outputs && loaded.inputs == inputs && loaded.quantized() == int8 &&
                bool(loaded.bias) == biased,
            source.front().module + ": the projection has another shape");
    std::vector<float> values, scales, bias;
    for (const auto &[module, first, count] : source) {
      const auto rows = [&](std::vector<float> &to, const std::string &tensor, uint64_t width) {
        const auto from = weights.values(module + tensor).begin();
        to.insert(to.end(), from + first * width, from + (first + count) * width);
      };
      rows(values, ".weight", inputs);
      if (int8) rows(scales, ".weight_scale", 1);
      if (biased) rows(bias, ".bias", 1);
    }
    require(int8 ? std::ranges::equal(contents<int8_t>(loaded.values), values) &&
                       std::ranges::equal(contents<float>(loaded.scales), scales)
                 : std::ranges::equal(contents<__bf16>(loaded.values), values, {},
                                      [](__bf16 value) { return float(value); },
                                      [](float value) { return float(__bf16(value)); }),
            source.front().module + ": the projection's weights differ");
    require(!biased || std::ranges::equal(contents<float>(loaded.bias), bias),
            source.front().module + ": the projection's biases differ");
  };
  check({{"b", 0, 384}}, 384, 512, true, true);
  check({{"b", 256, 128}, {"b", 0, 64}, {"b", 192, 64}}, 256, 512, true, true);
  check({{"a", 64, 128}, {"a", 0, 128}}, 256, 512, true, false);
  for (const std::string dtype : {"BF16", "F16", "F32"})
    check({{dtype, 128, 128}, {dtype, 0, 128}}, 256, 512, false, true);

  const auto refuses = [&](const ProjectionSource &source, std::string_view expected, const std::string &message) {
    rejects([&] { (void)loadProjection(backend, checkpoint, source); }, expected, message);
  };
  refuses({{"a", 0, 200}}, "a is part of a projection of 512 inputs and 200 outputs", "a part of a tile was loaded");
  refuses({{"a", 128, 256}}, "a does not hold outputs 128 to 384", "outputs past a module's were loaded");
  refuses({{"narrow", 0, 128}}, "not of multiples of 256 and 128", "int8 rows of a part of a rotation were loaded");
  refuses({{"groups", 0, 128}}, "\"convrot_groupsize\":64", "another rotation was loaded");
  refuses({{"a", 0, 128}, {"b", 0, 128}}, "b differs", "outputs with and without biases were joined");
  refuses({{"a", 0, 128}, {"scaled", 0, 128}}, "scaled differs", "int8 and bf16 outputs were joined");
}

// The sources of blocks of `modules` each named "<block>.<module>".
BlockSource blockSource(const std::string &block, uint32_t heads, uint32_t hidden, uint32_t gate) {
  return {.attentionNorm = block + "norm1.weight",
          .feedForwardNorm = {},
          .queryNorm = {},
          .keyNorm = block + "key_norm.weight",
          .heads = {{block + "heads", 0, heads}},
          .attention = {{block + "attention", 0, hidden}},
          .gate = {{block + "gate", 0, gate}},
          .feedForward = {{block + "down", 0, hidden}}};
}

// A checkpoint of blocks, int8 and F16 in turn, of 256 hidden values.
std::vector<BlockSource> writeBlocks(Weights &weights, uint32_t count) {
  std::vector<BlockSource> sources;
  for (uint32_t index = 0; index < count; ++index) {
    const std::string block = std::to_string(index) + ".", dtype = index % 2 ? "F16" : "I8";
    weights.floats(block + "norm1.weight", "BF16", {256});
    weights.floats(block + "key_norm.weight", "BF16", {128});
    weights.module(block + "heads", dtype, 768, 256);
    weights.module(block + "attention", dtype, 256, 256);
    weights.module(block + "gate", dtype, 1024, 256);
    weights.module(block + "down", dtype, 256, 512);
    sources.push_back(blockSource(block, 768, 256, 1024));
  }
  return sources;
}

void testStack(MetalBackend &backend) {
  constexpr uint32_t kBlocks = 9;
  const TemporaryDirectory directory("diffusion-blocks");
  Weights weights;
  const std::vector<BlockSource> sources = writeBlocks(weights, kBlocks);
  weights.write(directory.path() / "model.safetensors");
  const auto checkpoint = std::make_shared<const SafetensorsCheckpoint>(directory.path());
  require(int8Projections(*checkpoint, sources) == (kBlocks + 1) / 2 * 4, "other projections count as int8");
  constexpr std::array kMembers{&BlockWeights::heads, &BlockWeights::attention, &BlockWeights::gate,
                                &BlockWeights::feedForward};
  constexpr std::array kSources{&BlockSource::heads, &BlockSource::attention, &BlockSource::gate,
                                &BlockSource::feedForward};
  std::vector<std::vector<uint8_t>> expected;  // each block's values, one projection after another
  uint64_t widest = 0, all = 0;
  for (const BlockSource &source : sources) {
    std::vector<uint8_t> &bytes = expected.emplace_back();
    for (const auto projection : kSources) {
      const MetalBuffer values = loadProjection(backend, *checkpoint, source.*projection).values;
      bytes.insert(bytes.end(), contents<uint8_t>(values).begin(), contents<uint8_t>(values).end());
    }
    widest = std::max<uint64_t>(widest, bytes.size());
    all += bytes.size();
  }
  const MetalBuffer seen = splash::test::sharedBuffer(backend, kBlocks * widest);
  // Copies the values of a block, as the GPU finds them, to its part of `seen`.
  const auto encode = [&](splash::metal::CommandGraph &graph, uint32_t index, const BlockWeights &block) {
    uint32_t at = index * static_cast<uint32_t>(widest / 2);
    for (const auto member : kMembers) {
      const MetalBuffer &values = (block.*member).values;
      const auto count = static_cast<uint32_t>(values.sizeBytes() / 2);
      splash::ops::RowCopy::add(graph, values, {0, count, 0}, seen, {0, at + count, at}, 1, count);
      at += count;
    }
  };
  const auto run = [&](BlockStack &stack, const std::string &what, bool again = true) {
    std::memset(seen.contents(), 0, seen.sizeBytes());
    std::vector<uint32_t> encoded, finished;
    stack.run(
        [&](splash::metal::CommandGraph &graph, uint32_t index, const BlockWeights &block) {
          encoded.push_back(index);
          const auto ones = contents<__bf16>(block.feedForwardNorm);
          require(ones.size() == 256 && std::ranges::count(ones, __bf16(1.0f)) == 256,
                  what + ": the weights of a norm that a model leaves out are not ones");
          encode(graph, index, block);
        },
        [&](uint32_t index, double) { finished.push_back(index); }, again);
    std::vector<uint32_t> order(stack.blocks());
    std::iota(order.begin(), order.end(), 0);
    require(encoded == order && finished == order, what + ": the blocks did not run once each, in order");
    for (const uint32_t index : order)
      require(std::ranges::equal(contents<uint8_t>(seen).subspan(index * widest, expected[index].size()),
                                 expected[index]),
              what + ": the GPU read other weights than block " + std::to_string(index) + "'s");
  };

  // A drive that reads ahead, and one the GPU always waits for: its one reader
  // hangs until the test ends, and the thread that waits for a block reads it.
  std::latch ended(1);
  SsdReaders readers(4), hung(1);
  const auto hang = hung.start(1, [&](size_t) { ended.wait(); }, 1);
  const std::unique_ptr<std::latch, void (*)(std::latch *)> end(&ended, [](std::latch *latch) { latch->count_down(); });
  constexpr uint32_t kRuns = 60;
  const auto allocated = [&] { return backend.memoryStats().allocatedBytes; };
  for (SsdReaders *drive : {&readers, &hung}) {
    const uint64_t before = allocated();
    const std::string what = drive == &hung ? "a slow drive" : "a fast drive";
    BlockStack stack(backend, *drive, checkpoint, sources);
    stack.readAhead();
    require(stack.blocks() == kBlocks, what + ": the stack holds other blocks");
    for (uint32_t last = 0; last < kBlocks; ++last) {
      const std::string message = "given up after block " + std::to_string(last);
      std::memset(seen.contents(), 0, seen.sizeBytes());
      rejects([&] { stack.run(encode, [&](uint32_t index, double) { require(index != last, message); }, true); }, message,
              what + ": a run that was given up went on");
      require(!backend.commandInFlight(), what + ": a run that was given up left the GPU running");
      require(std::ranges::all_of(contents<uint8_t>(seen).subspan((last + 1) * widest), std::logical_not<>()),
              what + ": the GPU ran another block of a run that was given up");
      run(stack, what + ", " + message);
    }
    for (uint32_t pass = 2 * kBlocks; pass < kRuns; ++pass) run(stack, what);
    if (drive != &hung) continue;
    const uint64_t held = allocated() - before;
    require(held >= all, "a stack the GPU waits for does not come to stay in memory");
    // It gives back what it is asked for, a block at a time, and then all.
    const uint64_t given = stack.giveBack(2 * widest);
    require(given >= 2 * widest && given < 4 * widest && allocated() - before == held - given,
            "a stack gives back more than it is asked for, or keeps it");
    run(stack, what + ", after it gave blocks back");
    const uint64_t rest = stack.giveBack(UINT64_MAX);
    require(rest >= all - given && allocated() - before < widest,
            "a stack that gives back all that it can keeps some");
    require(!stack.giveBack(UINT64_MAX), "a stack gives back what it does not hold");
    run(stack, what + ", after it gave all back");
  }

  // A drive that keeps up, but takes most of the time that the GPU gives it for a
  // block: some stay before the GPU has to wait (ReadPace). None do for one that reads
  // in no time. A block's reads come after a task that ends as three quarters of the
  // time to encode it have passed.
  for (const bool late : {true, false}) {
    SsdReaders drive(1);
    const uint64_t before = allocated();
    BlockStack stack(backend, drive, checkpoint, sources);
    // Not asleep, which may last several times as long.
    const auto pass = [](uint32_t milliseconds) {
      const auto end = splash::AwakeClock::now() + std::chrono::milliseconds(milliseconds);
      while (splash::AwakeClock::now() < end) {}
    };
    std::atomic<uint32_t> encoded = 0;
    std::vector<std::shared_ptr<SsdReaders::Batch>> tasks;
    for (uint32_t time = 0; time < 3; ++time)
      stack.run(
          [&](splash::metal::CommandGraph &graph, uint32_t index, const BlockWeights &block) {
            pass(15);
            ++encoded;
            pass(5);
            encode(graph, index, block);
          },
          [&](uint32_t, double) {
            if (late) tasks.push_back(drive.start(1, [&, next = encoded + 1](size_t) {
              while (encoded < next) std::this_thread::yield();
            }, 1));
          },
          true);
    encoded = UINT32_MAX;
    for (const auto &task : tasks) drive.finish(*task);
    const uint64_t held = (allocated() - before) / widest;
    require(late ? held >= 4 : held < 4,
            "of " + std::to_string(kBlocks) + " blocks from a drive that " + (late ? "only just keeps up " : "has time ") +
                std::to_string(held) + " are in memory");
  }

  // Blocks that another program gives, of which a few go back after each run, and
  // which it refuses for one run.
  for (const uint32_t back : {1u, 2u, 3u}) {
    std::atomic<bool> refuses = false;
    BlockStack given(backend, readers, weights.given(nullptr, &refuses), sources);
    const std::string what = "blocks of a program, " + std::to_string(back) + " given back a run";
    for (uint32_t pass = 0; pass < 6; ++pass) {
      run(given, what);
      require(given.giveBack(back * widest) >= back * widest, what + ": the blocks do not stay");
    }
    static_cast<void>(given.giveBack(UINT64_MAX));
    for (uint32_t pass = 0; pass < 20; ++pass) {
      refuses = true;
      rejects([&] { given.run(encode, {}, true); }, "gives nothing", what + ": a block that was refused ran");
      refuses = false;
      run(given, what + ", after a refusal");
      static_cast<void>(given.giveBack(UINT64_MAX));
    }
  }

  // A stack that runs once, of which no block is worth keeping; two blocks,
  // which the slots hold; a stack that never runs; and one whose file loses its
  // blocks.
  {
    const uint64_t before = allocated();
    BlockStack once(backend, hung, checkpoint, sources);
    run(once, "one run", false);
    require(allocated() - before < 3 * widest, "a block that does not run again stays in memory");
  }
  BlockStack two(backend, readers, checkpoint, {sources.begin(), sources.begin() + 2});
  for (uint32_t pass = 0; pass < 2; ++pass) run(two, "two blocks");
  { BlockStack(backend, readers, checkpoint, sources).readAhead(); }
  BlockStack stack(backend, readers, checkpoint, sources);
  stack.readAhead();
  std::filesystem::resize_file(directory.path() / "model.safetensors", 1 << 20);
  for (uint32_t pass = 0; pass < 2; ++pass)
    rejects([&] { stack.run(encode); }, "model.safetensors", "a block that cannot be read ran");
}

// Blocks of two files in one stack, those of the second wider by the layers before and
// after them, which run by orders that name some of each, or one twice in a row: with a
// drive that reads ahead and with one that the GPU waits for, so that all come to stay,
// each in memory of its own size, whichever file came first.
void testIncludedBlocks(MetalBackend &backend) {
  const TemporaryDirectory directory("diffusion-blocks");
  const auto blocks = [&](const std::string &name, uint32_t count, bool layers) {
    Weights weights;
    std::vector<BlockSource> sources = writeBlocks(weights, count);
    if (layers)
      for (uint32_t index = 0; index < count; ++index) {
        const std::string block = std::to_string(index) + ".";
        weights.module(block + "after", index % 2 ? "I8" : "F16", 8192, 256);
        sources[index].after = {{block + "after", 0, 8192}};
        if (index) continue;
        weights.module(block + "before", "F16", 256, 256);
        sources[index].before = {{block + "before", 0, 256}};
      }
    weights.write(directory.path() / name / "model.safetensors");
    return std::pair(std::make_shared<const SafetensorsCheckpoint>(directory.path() / name), std::move(sources));
  };
  const auto [own, ownSources] = blocks("own", 5, false);
  const auto [other, otherSources] = blocks("other", 3, true);
  constexpr std::array kMembers{&BlockWeights::heads,       &BlockWeights::attention, &BlockWeights::gate,
                                &BlockWeights::feedForward, &BlockWeights::before,    &BlockWeights::after};
  constexpr std::array kSources{&BlockSource::heads,       &BlockSource::attention, &BlockSource::gate,
                                &BlockSource::feedForward, &BlockSource::before,    &BlockSource::after};
  std::vector<std::vector<uint8_t>> expected;
  const auto expect = [&](const SafetensorsCheckpoint &checkpoint, const std::vector<BlockSource> &sources) {
    for (const BlockSource &source : sources) {
      std::vector<uint8_t> &bytes = expected.emplace_back();
      for (const auto projection : kSources) {
        if ((source.*projection).empty()) continue;
        const MetalBuffer values = loadProjection(backend, checkpoint, source.*projection).values;
        bytes.insert(bytes.end(), contents<uint8_t>(values).begin(), contents<uint8_t>(values).end());
      }
    }
  };
  expect(*own, ownSources);
  expect(*other, otherSources);
  uint64_t widest = 0, all = 0, ownWidest = 0, allOwn = 0;
  for (const std::vector<uint8_t> &bytes : expected) {
    if (&bytes == &expected[ownSources.size()]) ownWidest = widest, allOwn = all;
    widest = std::max<uint64_t>(widest, bytes.size());
    all += bytes.size();
  }
  const MetalBuffer seen = splash::test::sharedBuffer(backend, expected.size() * widest);
  using Order = std::vector<uint32_t>;
  // Runs the places [first, end) of an order.
  const auto run = [&](BlockStack &stack, const Order &order, uint32_t first, uint32_t end, const std::string &what) {
    std::memset(seen.contents(), 0, seen.sizeBytes());
    uint32_t encoded = first, finished = first;
    stack.run(
        [&](splash::metal::CommandGraph &graph, uint32_t place, const BlockWeights &block) {
          require(place == encoded++, what + ": the places of the order did not come one after another");
          const uint32_t index = order[place];
          require(bool(block.after) == (index >= 5) && bool(block.before) == (index == 5),
                  what + ": a block has other layers beside it");
          uint32_t at = index * static_cast<uint32_t>(widest / 2);
          for (const auto member : kMembers) {
            if (!(block.*member)) continue;
            const MetalBuffer &values = (block.*member).values;
            const auto count = static_cast<uint32_t>(values.sizeBytes() / 2);
            splash::ops::RowCopy::add(graph, values, {0, count, 0}, seen, {0, at + count, at}, 1, count);
            at += count;
          }
        },
        [&](uint32_t place, double) { require(place == finished++, what + ": another block has finished"); }, true,
        {.first = first, .end = end, .order = order});
    require(encoded == end && finished == end, what + ": not all places of the order ran");
    for (uint32_t index = 0; index < expected.size(); ++index) {
      const auto part = contents<uint8_t>(seen).subspan(index * widest, expected[index].size());
      const bool runs = std::find(order.begin() + first, order.begin() + end, index) != order.begin() + end;
      require(runs ? std::ranges::equal(part, expected[index]) : std::ranges::all_of(part, std::logical_not<>()),
              what + ": the GPU read other weights than block " + std::to_string(index) + "'s");
    }
  };

  std::latch ended(1);
  SsdReaders readers(4), hung(1);
  const auto hang = hung.start(1, [&](size_t) { ended.wait(); }, 1);
  const std::unique_ptr<std::latch, void (*)(std::latch *)> end(&ended, [](std::latch *latch) { latch->count_down(); });
  const auto allocated = [&] { return backend.memoryStats().allocatedBytes; };
  const Order alone{0, 1, 2, 3, 4}, both{0, 5, 1, 2, 6, 3, 7, 4}, some{0, 7, 1, 2, 3, 4},
      twice{0, 5, 5, 1, 2, 6, 6, 3, 4, 7, 7};
  for (const auto &[drive, late] : {std::pair(&readers, true), {&hung, true}, {&hung, false}}) {
    const std::string what = std::string(drive == &hung ? "two files on a slow drive" : "two files on a fast drive") +
                             (late ? "" : ", both from the first run on");
    const uint64_t before = allocated();
    BlockStack stack(backend, *drive, own, ownSources);
    uint64_t rest = allocated() - before + (expected.size() << 14);  // norms and scales, and whole pages
    if (late) run(stack, alone, 0, 5, what + ", before the second");
    const uint64_t sofar = allocated();
    require(stack.include(other, otherSources) == 5 && stack.include(other, otherSources) == 5 && stack.blocks() == 5,
            what + ": the second file's blocks lie elsewhere");
    rest += allocated() - sofar;
    stack.readAhead(both);
    for (uint32_t pass = 0; pass < 40; ++pass) {
      run(stack, both, 0, 8, what);
      if (pass % 3 == 0) run(stack, alone, 0, 5, what + ", the first alone");
      if (pass % 5 == 0) run(stack, some, 0, 6, what + ", another order");
      run(stack, twice, 0, 11, what + ", some twice");
      run(stack, twice, 0, 2, what + ", one of two");
      run(stack, twice, 2, 11, what + ", and the other");
      run(stack, both, 0, 3, what + ", a part");
      run(stack, both, 3, 8, what + ", the other part");
    }
    if (drive == &hung) require(allocated() - before >= all, what + ": the blocks do not come to stay");
    require(allocated() - before < all + 2 * widest + rest, what + ": blocks take more memory than their own size");
    stack.exclude(*other);
    stack.exclude(*other);
    require(allocated() - before < allOwn + 2 * ownWidest + rest, what + ": blocks that were let go stay");
    for (uint32_t pass = 0; pass < 3; ++pass) run(stack, alone, 0, 5, what + ", without the second again");
    static_cast<void>(stack.giveBack(UINT64_MAX));
    require(stack.include(other, otherSources) == 8, what + ": the second file's blocks have the place of others");
  }
}

// Element (i, j) of the matrix int8 weights are rotated by.
double hadamard(uint32_t i, uint32_t j) {
  double sign = 1.0 / 16.0;
  for (uint32_t digit = 0; digit < 4; ++digit, i /= 4, j /= 4)
    if (i % 4 + j % 4 == 3) sign = -sign;
  return sign;
}

// An adapter's file in the making, and how it names a module's tensors.
struct LoraFile final {
  std::string prefix;
  float strength = 1.0f;
  std::string a = ".lora_A.weight", b = ".lora_B.weight";
  Weights tensors{};
  [[nodiscard]] std::string name(std::string module) const {
    if (prefix == "lora_unet_") std::ranges::replace(module, '.', '_');
    return prefix + module;
  }
};

// An update of a module, as the test computes it: scale B A.
struct Lora final {
  std::string module;
  uint32_t rank;
  double scale;
  std::vector<float> a, b;
};

// Adds to `file` an update of a module of the given shape, whose B is zero
// where `reads(output, column)` is false and else of the given deviation, with
// an alpha if one is given.
Lora addLora(LoraFile &file, const std::string &module, uint32_t outputs, uint32_t inputs, uint32_t rank,
             bool (*reads)(uint32_t output, uint32_t column), float alpha = 0.0f, float deviation = 0.1f) {
  const std::string name = file.name(module), a = name + file.a, b = name + file.b;
  std::normal_distribution<float> normal(0.0f, deviation);
  std::vector<float> values(uint64_t{outputs} * rank);
  for (uint32_t output = 0; output < outputs; ++output)
    for (uint32_t column = 0; column < rank; ++column)
      if (reads(output, column)) values[uint64_t{output} * rank + column] = normal(rng);
  file.tensors.floats(a, "BF16", {rank, inputs});
  file.tensors.floats(b, "F32", {outputs, rank}, std::move(values));
  if (alpha) file.tensors.floats(name + ".alpha", "F32", {}, {alpha});
  return {module, rank, double(file.strength) * (alpha ? alpha / rank : 1.0f), file.tensors.values(a),
          file.tensors.values(b)};
}

// A projection's weights as its kernels compute with them, int8 ones rotated
// back if `turned`.
std::vector<double> matrix(const ProjectionWeights &weights, bool turned) {
  const uint64_t inputs = weights.inputs;
  std::vector<double> stored(weights.outputs * inputs), result(stored.size());
  for (uint64_t i = 0; i < stored.size(); ++i)
    stored[i] = weights.quantized()
                    ? double(contents<int8_t>(weights.values)[i]) * contents<float>(weights.scales)[i / inputs]
                    : double(float(contents<__bf16>(weights.values)[i]));
  if (!turned) return stored;
  for (uint64_t start = 0; start < stored.size(); start += DIFFUSION_ROTATION)
    for (uint32_t i = 0; i < DIFFUSION_ROTATION; ++i)
      for (uint32_t j = 0; j < DIFFUSION_ROTATION; ++j) result[start + i] += hadamard(i, j) * stored[start + j];
  return result;
}

// The products of rows and a matrix's rows, both of `width` values.
Matrix products(const Matrix &rows, const auto &matrix, size_t width) {
  const size_t outputs = matrix.size() / width;
  Matrix result(rows.size() / width * outputs);
  for (size_t i = 0; i < result.size(); ++i) {
    const double *const row = &rows[i / outputs * width];
    result[i] = std::inner_product(row, row + width, &matrix[i % outputs * width], 0.0);
  }
  return result;
}

// The update that a module's loaded adapter makes of random rows, `up` times
// what `down` makes of them, for int8 rounded to int8 with one scale a row,
// against the sum of the module's loras.
void checkUpdate(const ProjectionAdapter &adapter, const std::string &module, std::span<const uint32_t> ends,
                 uint32_t inputs, bool int8, std::span<const Lora> loras) {
  const auto &[down, up, parts] = adapter;
  require(down.outputs % DIFFUSION_TILE_OUTPUTS == 0 && down.inputs == inputs && up.outputs == ends.back() &&
              down.quantized() == int8 && up.quantized() == int8,
          module + ": the adapter has another shape or type");
  const Matrix rows = randomBf16(rng, size_t{32} * inputs, 1.0), b = matrix(up, false);
  Matrix values = products(rows, matrix(down, int8), inputs), expected(size_t{32} * up.outputs);
  if (int8) (void)quantize(values, down.outputs);
  for (const Lora &lora : loras) {
    if (lora.module != module) continue;
    const Matrix update = products(products(rows, lora.a, inputs), lora.b, lora.rank);
    for (size_t i = 0; i < expected.size(); ++i) expected[i] += lora.scale * update[i];
  }
  double error = 0.0, size = 0.0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const size_t output = i % up.outputs;
    const auto &[start, count] = parts[std::ranges::upper_bound(ends, output) - ends.begin()];
    require(count && start + count <= down.outputs && count <= up.inputs,
            module + ": a part of the outputs reads past the adapter's values");
    const double *const read = &values[i / up.outputs * down.outputs + start];
    const double actual = std::inner_product(read, read + count, &b[output * up.inputs], 0.0);
    error += (actual - expected[i]) * (actual - expected[i]);
    size += expected[i] * expected[i];
  }
  error = std::sqrt(error / size);
  std::printf("diffusion adapter of %s: update off by %.4f\n", module.c_str(), error);
  require(error <= (int8 ? 0.02 : 0.004), module + ": the update differs from the files'");
}

// Values that updates were added to, against the sum of the parts in fp64.
void checkSum(std::span<const float> values, const std::vector<double> &expected, const std::string &what) {
  double most = 0.0;
  for (size_t i = 0; i < values.size(); ++i) most = std::max(most, std::abs(values[i] - expected[i]));
  require(values.size() == expected.size() && most < 1e-6, what + " differs from the sum of its updates");
}

// Updates of blocks whose ranks differ come in two sizes, by which they take the
// least work. The halves of the feed-forward part go together, as one function
// computes them.
void testAdapterSizes(MetalBackend &backend) {
  const TemporaryDirectory directory("diffusion-adapter-sizes");
  struct Ranks final {
    uint32_t gate, feedForward, attention;
  };
  constexpr Ranks kRanks[] = {{40, 40, 10}, {100, 40, 64}, {130, 100, 0}, {190, 40, 60}};
  const auto all = [](uint32_t, uint32_t) { return true; };
  Weights model;
  LoraFile file;
  std::vector<BlockSource> blocks;
  std::vector<Lora> loras;
  for (const Ranks &ranks : kRanks) {
    const std::string block = "blocks." + std::to_string(blocks.size()) + ".";
    for (const auto &[name, outputs, inputs, rank] :
         {std::tuple{"heads", 768u, 512u, 0u}, {"attention", 512u, 512u, ranks.attention},
          {"gate", 512u, 512u, ranks.gate}, {"down", 512u, 256u, ranks.feedForward}}) {
      model.module(block + name, "I8", outputs, inputs);
      if (rank) loras.push_back(addLora(file, block + name, outputs, inputs, rank, all));
    }
    model.floats(block + "norm1.weight", "BF16", {512});
    model.floats(block + "key_norm.weight", "BF16", {128});
    blocks.push_back(blockSource(block, 768, 512, 512));
  }
  model.write(directory.path() / "model" / "model.safetensors");
  const AdapterFile adapter{directory.path() / "adapter.safetensors", file.strength};
  file.tensors.write(adapter.path);
  const std::vector<BlockAdapters> loaded = loadAdapters(
      backend, {&adapter, 1}, SafetensorsCheckpoint(directory.path() / "model"), blocks, {});
  const uint32_t gate[] = {256, 512}, whole[] = {512};
  for (size_t index = 0; index < loaded.size(); ++index) {
    const BlockAdapters &block = loaded[index];
    const std::string name = "blocks." + std::to_string(index) + ".";
    const bool lesser = index < 2;
    require(block.gate.up.inputs == (lesser ? 128 : 192) && block.feedForward.up.inputs == (lesser ? 64 : 128),
            name + ": the feed-forward half's updates have another size");
    checkUpdate(block.gate, name + "gate", gate, 512, true, loras);
    checkUpdate(block.feedForward, name + "down", whole, 256, true, loras);
    require(static_cast<bool>(block.attention) == (kRanks[index].attention > 0) && !block.heads,
            name + ": a projection without an update has an adapter");
    if (!block.attention) continue;
    require(block.attention.up.inputs == 64, name + ": the attention's update has another size");
    checkUpdate(block.attention, name + "attention", whole, 512, true, loras);
  }
}

void testAdapters(MetalBackend &backend) {
  const TemporaryDirectory directory("diffusion-adapters");
  // Heads of 512 queries, 128 keys and 128 values.
  Weights model;
  std::vector<BlockSource> blocks;
  for (const std::string block : {"blocks.0.", "refiner.0."}) {
    for (const auto &[name, outputs, inputs] :
         {std::tuple{"heads", 768, 512}, {"attention", 512, 512}, {"gate", 512, 512}, {"down", 512, 256}})
      model.module(block + name, blocks.empty() ? "I8" : "BF16", outputs, inputs);
    model.floats(block + "norm1.weight", "BF16", {512});
    model.floats(block + "key_norm.weight", "BF16", {128});
    blocks.push_back(blockSource(block, 768, 512, 512));
  }
  model.floats("blocks.0.map.weight", "F16", {24, 8});
  model.floats("blocks.0.map.bias", "F16", {24});
  model.floats("norm.weight", "BF16", {24});
  model.write(directory.path() / "model" / "model.safetensors");
  const SafetensorsCheckpoint checkpoint(directory.path() / "model");

  const auto all = [](uint32_t, uint32_t) { return true; };
  // Queries, keys and values fused, each with 40 columns of its own; the
  // columns after those are zero.
  const auto fused = [](uint32_t output, uint32_t column) {
    return column / 40 == (output < 512 ? 0u : output < 640 ? 1u : 2u);
  };
  LoraFile first{"diffusion_model.", 0.75f},
      second{"transformer.", -0.5f, ".lora_A.default.weight", ".lora_B.default.weight"},
      third{"lora_unet_", 0.25f, ".lora_down.weight", ".lora_up.weight"},
      fourth{"", 0.5f, ".lora.down.weight", ".lora.up.weight"};
  // The third file's update of the gates is as large as the second's, by an A
  // that its alpha makes 200 times smaller.
  const std::vector<Lora> loras{addLora(first, "blocks.0.heads", 768, 512, 130, fused, 60.0f),
                                addLora(first, "blocks.0.gate", 512, 512, 64, all, 64.0f),
                                addLora(first, "blocks.0.down", 512, 256, 16, all, 8.0f),
                                addLora(first, "refiner.0.heads", 768, 512, 120, fused, 60.0f),
                                addLora(first, "refiner.0.gate", 512, 512, 8, all, 8.0f),
                                addLora(second, "blocks.0.gate", 512, 512, 4, all),
                                addLora(second, "blocks.0.attention", 512, 512, 70, all),
                                addLora(second, "refiner.0.heads", 768, 512, 4, all),
                                addLora(second, "blocks.0.map", 24, 8, 3, all, 2.0f),
                                addLora(third, "blocks.0.gate", 512, 512, 4, all, 0.04f, 20.0f),
                                addLora(third, "blocks.0.map", 24, 8, 2, all),
                                addLora(fourth, "blocks.0.map", 24, 8, 2, all)};
  first.tensors.floats("diffusion_model.blocks.0.map.diff", "F32", {24, 8});
  first.tensors.floats("diffusion_model.blocks.0.map.diff_b", "F32", {24});
  first.tensors.floats("diffusion_model.norm.diff", "F32", {24});
  first.tensors.floats("diffusion_model.blocks.0.key_norm.diff", "F32", {128});
  second.tensors.floats("transformer.blocks.0.key_norm.diff", "BF16", {128});
  second.tensors.floats("transformer.blocks.0.map.bias.diff", "BF16", {24});
  std::vector<AdapterFile> files;
  for (const LoraFile &file : {first, second, third, fourth}) {
    files.push_back({directory.path() / (file.prefix + "safetensors"), file.strength});
    file.tensors.write(files.back().path);
  }
  AffineMap map = loadMap(checkpoint, "blocks.0.map", 0, 8);
  std::vector<float> norm = loadTensor(checkpoint, "norm.weight", {24}).values;
  const std::map<std::string, Fp32Weights> fp32{{"blocks.0.map", {map.weights, map.bias}}, {"norm", {norm, {}}}};
  const std::vector<BlockAdapters> loaded = loadAdapters(backend, files, checkpoint, blocks, fp32);
  // The same of layers that are loaded after them, each where it is used; one file
  // alone updates the norm.
  AffineMap late = loadMap(checkpoint, "blocks.0.map", 0, 8);
  std::vector<float> lateNorm = loadTensor(checkpoint, "norm.weight", {24}).values;
  (void)loadAdapters(backend, files, checkpoint, blocks, {{"blocks.0.map", {}}, {"norm", {}}});
  updateModules(files, checkpoint, {{"blocks.0.map", {late.weights, late.bias}}});
  updateModules(files, checkpoint, {{"norm", {lateNorm, {}}}});
  require(late.weights == map.weights && late.bias == map.bias && lateNorm == norm,
          "a layer loaded later has other updates");
  require(loaded.size() == 2, "the adapters are not those of the blocks");
  const uint32_t heads[] = {512, 640, 768}, gate[] = {256, 512}, whole[] = {512};
  checkUpdate(loaded[0].heads, "blocks.0.heads", heads, 512, true, loras);
  checkUpdate(loaded[0].gate, "blocks.0.gate", gate, 512, true, loras);
  checkUpdate(loaded[0].attention, "blocks.0.attention", whole, 512, true, loras);
  checkUpdate(loaded[0].feedForward, "blocks.0.down", whole, 256, true, loras);
  checkUpdate(loaded[1].heads, "refiner.0.heads", heads, 512, false, loras);
  checkUpdate(loaded[1].gate, "refiner.0.gate", gate, 512, false, loras);
  require(!loaded[1].attention && !loaded[1].feedForward, "a projection without an update has an adapter");
  // A part computes with the ranks it reads alone, and shared ones are there
  // once.
  require(loaded[0].heads.up.inputs == 64, "queries, keys and values read each other's ranks");
  require(loaded[0].gate.down.outputs == 128, "gates and values do not share their ranks");
  require(adapterValues(loaded) == loaded[0].heads.down.outputs && adapterValues({}) == 0,
          "the widest adapter is another");

  // The same files as tensors of another program.
  std::vector<AdapterFile> given;
  for (const LoraFile &file : {first, second, third, fourth})
    given.push_back({"a program's", file.strength, file.tensors.given()});
  const std::vector<BlockAdapters> same = loadAdapters(backend, given, checkpoint, blocks, {{"blocks.0.map", {}}, {"norm", {}}});
  for (size_t block = 0; block < loaded.size(); ++block)
    for (const auto projection : {&BlockAdapters::heads, &BlockAdapters::attention, &BlockAdapters::gate,
                                  &BlockAdapters::feedForward})
      for (const auto side : {&ProjectionAdapter::down, &ProjectionAdapter::up})
        require(std::ranges::equal(contents<uint8_t>((loaded[block].*projection.*side).values),
                                   contents<uint8_t>((same[block].*projection.*side).values)),
                "LoRAs that a program gives update a block in another way than their files");

  const auto plus = [](std::vector<double> sum, double scale, const std::vector<float> &values) {
    for (size_t i = 0; i < sum.size(); ++i) sum[i] += scale * values[i];
    return sum;
  };
  const auto stored = [&](const std::string &name) {
    return std::vector<double>(model.values(name).begin(), model.values(name).end());
  };
  std::vector<double> weight = plus(stored("blocks.0.map.weight"), 0.75,
                                    first.tensors.values("diffusion_model.blocks.0.map.diff"));
  for (const Lora &lora : loras)
    for (size_t i = 0; lora.module == "blocks.0.map" && i < weight.size(); ++i)
      for (uint32_t r = 0; r < lora.rank; ++r)
        weight[i] += lora.scale * lora.b[i / 8 * lora.rank + r] * lora.a[r * 8 + i % 8];
  checkSum(map.weights, weight, "a map's weight");
  checkSum(map.bias,
           plus(plus(stored("blocks.0.map.bias"), 0.75, first.tensors.values("diffusion_model.blocks.0.map.diff_b")),
                -0.5, second.tensors.values("transformer.blocks.0.map.bias.diff")),
           "a map's bias");
  checkSum(norm, plus(stored("norm.weight"), 0.75, first.tensors.values("diffusion_model.norm.diff")), "a norm");
  const std::vector<double> keyNorm =
      plus(plus(stored("blocks.0.key_norm.weight"), 0.75,
                first.tensors.values("diffusion_model.blocks.0.key_norm.diff")),
           -0.5, second.tensors.values("transformer.blocks.0.key_norm.diff"));
  const auto adapted = contents<__bf16>(loaded[0].keyNorm);
  for (size_t i = 0; i < keyNorm.size(); ++i)
    require(std::abs(float(adapted[i]) - keyNorm[i]) <= std::abs(keyNorm[i]) / 256 + 1e-6,
            "a block's norm differs from the sum of its updates");
  require(!loaded[0].attentionNorm && !loaded[1].keyNorm, "a norm that no file changes was made anew");

  // At a strength of 0 a file changes nothing, not even how the sums are rounded.
  std::vector<AdapterFile> off = files;
  for (AdapterFile &file : off) file.strength = 0.0f;
  const std::vector<float> mapped = map.weights, normed = norm;
  for (const BlockAdapters &block : loadAdapters(backend, off, checkpoint, blocks, fp32))
    require(!block.heads && !block.attention && !block.gate && !block.feedForward,
            "a LoRA at a strength of 0 updates a projection");
  require(map.weights == mapped && norm == normed, "a LoRA at a strength of 0 updates a layer in fp32");

  // Refusals say which file it is, and then `expected`.
  const auto refuses = [&](const std::string &name, const std::string &expected, const LoraFile &file) {
    const AdapterFile adapter{directory.path() / (name + ".safetensors"), file.strength};
    file.tensors.write(adapter.path);
    rejects([&] { (void)loadAdapters(backend, {&adapter, 1}, checkpoint, blocks, fp32); },
            "adapter " + adapter.path.string() + " " + expected, "an adapter was loaded: " + name);
  };
  refuses("empty", "holds no LoRA", {});
  LoraFile stray, difference, shape, unpruned, vector, wide, unbiased, half;
  addLora(stray, "blocks.0.gate", 512, 512, 4, all, 1.0f);
  addLora(stray, "blocks.0.adaln", 512, 512, 4, all, 1.0f);
  const std::string named = "holds what is no LoRA of this model: ";
  refuses("stray", named + "blocks.0.adaln.alpha and 2 more", stray);
  difference.tensors.floats("blocks.0.gate.diff", "F32", {512, 512});
  refuses("difference", named + "blocks.0.gate.diff", difference);
  addLora(shape, "blocks.0.gate", 256, 512, 4, all);
  refuses("shape", "holds no two matrices that fit blocks.0.gate", shape);
  addLora(unpruned, "blocks.0.map", 24, 2688, 4, all);
  refuses("unpruned", "is no LoRA of this model: blocks.0.map has 2688 inputs in it, not 8", unpruned);
  addLora(vector, "norm", 24, 1, 1, all);
  refuses("vector", "holds no two matrices that fit norm", vector);
  wide.tensors.floats("blocks.0.map.diff", "F32", {24, 2688});
  refuses("wide", "holds a difference that does not fit blocks.0.map", wide);
  unbiased.tensors.floats("norm.diff_b", "F32", {24});
  refuses("unbiased", "holds a difference that does not fit norm", unbiased);
  half.tensors.floats("blocks.0.gate.lora_A.weight", "F16", {4, 512});
  refuses("half", "holds no two matrices that fit blocks.0.gate", half);

  // Another tensor than one floating-point value, for an alpha.
  for (const uint64_t count : {0, 2}) {
    LoraFile alphas;
    addLora(alphas, "blocks.0.gate", 512, 512, 4, all);
    alphas.tensors.floats("blocks.0.gate.alpha", "F32", {count});
    refuses("alphas", "holds no single alpha for blocks.0.gate", alphas);
  }
  LoraFile integer;
  addLora(integer, "blocks.0.gate", 512, 512, 4, all);
  integer.tensors.bytes("blocks.0.gate.alpha", "I64", {}, std::vector<uint8_t>(8));
  refuses("integer", "does not load: blocks.0.gate.alpha holds I64 values", integer);

  // Values that are not finite: of each matrix, of a strength and of a scale.
  constexpr float infinity = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  for (const auto &[a, b] : {std::pair{infinity, 1.0f}, {nan, 1.0f}, {1.0f, infinity}, {1.0f, nan}}) {
    LoraFile broken;
    broken.tensors.floats("blocks.0.gate.lora_A.weight", "F32", {1, 512}, std::vector<float>(512, a));
    broken.tensors.floats("blocks.0.gate.lora_B.weight", "F32", {512, 1}, std::vector<float>(512, b));
    refuses("broken", "holds a value that is not finite", broken);
  }
  LoraFile strong{.strength = infinity}, scaled;
  strong.tensors.floats("norm.diff", "F32", {24});
  refuses("strong", "is given a strength that is not finite", strong);
  addLora(scaled, "blocks.0.gate", 512, 512, 4, all, infinity);
  refuses("scaled", "scales blocks.0.gate by a value that is not finite", scaled);

  std::vector<BlockSource> parts{blocks[1]};
  parts[0].gate = {{"refiner.0.gate", 0, 256}, {"refiner.0.gate", 256, 256}};
  rejects([&] { (void)loadAdapters(backend, files, checkpoint, parts, {}); }, "a part of refiner.0.gate",
          "a projection of a module's parts was adapted");
}

// Tensors of another program in place of a file's: some of a module's, and a type
// that the file has not.
void testGivenTensors(MetalBackend &backend) {
  const TemporaryDirectory directory("diffusion-given");
  Weights stored, given;
  for (const std::string module : {"a", "b"}) stored.int8(module, 256, 512);
  stored.floats("norm.weight", "BF16", {24});
  stored.write(directory.path() / "model.safetensors");
  given.floats("b.weight", "F32", {256, 512});
  given.floats("b.alpha", "F32", {});
  const auto file = std::make_shared<const SafetensorsCheckpoint>(directory.path());
  const auto over = given.given(file);
  require(over->names("").size() == file->names("").size() + 1 && over->find("b.weight")->dtype == "F32" &&
              over->find("a.weight")->file == file->find("a.weight")->file,
          "given tensors hide others than those of their names");
  const auto same = [](const MetalBuffer &loaded, const std::vector<float> &values, const auto &as) {
    const auto held = contents<std::decay_t<decltype(as)>>(loaded);
    return std::ranges::equal(held, values, [](auto a, float b) { return float(a) == float(decltype(a)(b)); });
  };
  const ProjectionWeights a = loadProjection(backend, *over, {{"a", 0, 256}}),
                          b = loadProjection(backend, *over, {{"b", 0, 256}});
  require(a.quantized() && same(a.values, stored.values("a.weight"), int8_t{}), "a file's weights are others");
  require(!b.quantized() && same(b.values, given.values("b.weight"), __bf16{}), "given weights are not taken");
  require(loadTensor(*over, "norm.weight", {24}).values == stored.values("norm.weight") &&
              loadTensor(*over, "b.alpha", {}).values == given.values("b.alpha"),
          "a tensor is another one's");
}

void testAttentionMarks(const MetalBackend &backend) {
  const splash::test::TemporaryDirectory directory("diffusion-marks");
  const std::string mark = R"([{"attention": "comfy_kitchen_int8"}])";
  std::vector<SyntheticTensor> tensors;
  for (const char *attention : {"blocks.0.attn", "layers.1.attention", "blocks.2.mlp"})
    tensors.push_back({std::string(attention) + ".comfy_attention.config", "U8", {mark.size()},
                       {mark.begin(), mark.end()}});
  splash::test::writeSyntheticShard(directory.path() / "model.safetensors", tensors);
  std::vector<BlockSource> blocks(3);
  blocks[0].heads = {{"blocks.0.attn.qkv_proj"}};
  blocks[1].heads = {{"layers.1.attention.to_q"}, {"layers.1.attention.to_k"}, {"layers.1.attention.to_v"}};
  blocks[2].heads = {{"blocks.2.attn.qkv_proj"}};
  BlockShape shape;
  chooseAttention(backend, SafetensorsCheckpoint(directory.path()), {}, blocks, shape);
  const Arithmetic marked = backend.capabilities().hasMatrixUnits() ? Arithmetic::Int8 : Arithmetic::Bf16;
  require(blocks[0].attentionArithmetic == marked && blocks[1].attentionArithmetic == marked &&
              blocks[2].attentionArithmetic == Arithmetic::Bf16,
          "blocks attend in another arithmetic than their marks ask for");
  require(shape.int8Attention == (marked == Arithmetic::Int8) && shape.bf16Attention,
          "a shape tells of other attention");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2, "usage: diffusion-weights METALLIB");
      MetalBackend backend(argv[1]);
      testTensors(backend);
      testNormalizedMaps();
      testTables();
      testProjections(backend);
      testStack(backend);
      testIncludedBlocks(backend);
      testAdapters(backend);
      testAdapterSizes(backend);
      testGivenTensors(backend);
      testAttentionMarks(backend);
      std::cout << "diffusion_weights_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_weights_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}

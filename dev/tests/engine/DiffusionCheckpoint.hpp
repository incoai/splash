#pragma once

#include "DiffusionReference.hpp"
#include "GgufFormatReference.hpp"
#include "TestCheckpoint.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "model/GgufFile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::test {

// How a layer is stored: in bf16, or rounded, by Comfy-Org to int8, fp8 or NVFP4, or in a
// GGUF.
enum class Stored : uint8_t { Int8, Bf16, Gguf, Fp8, Nvfp4 };

// A safetensors file of random weights, each of which its maker gets as the
// reference computes with it (DiffusionReference.hpp).
class RandomWeights final {
public:
  explicit RandomWeights(std::mt19937 &random) : random_(random) {}

  // A tensor of bf16 values.
  Matrix tensor(const std::string &name, std::vector<uint64_t> shape, double deviation, double mean = 0.0) {
    uint64_t count = 1;
    for (const uint64_t extent : shape) count *= extent;
    Matrix values = randomBf16(random_, count, deviation, mean);
    addBf16(name, std::move(shape), values);
    return values;
  }
  Matrix norm(const std::string &module, uint64_t width) { return tensor(module + ".weight", {width}, 0.2, 1.0); }
  // A layer without a bias, whose outputs are as large as its inputs.
  ReferenceProjection layer(const std::string &module, uint64_t outputs, uint64_t inputs) {
    return {tensor(module + ".weight", {outputs, inputs}, 1.0 / std::sqrt(double(inputs))), Matrix(outputs)};
  }
  // The same in int8, as Comfy-Org publishes them.
  ReferenceProjection int8Layer(const std::string &module, uint64_t outputs, uint64_t inputs) {
    ReferenceProjection result{randomBf16(random_, outputs * inputs, 1.0 / std::sqrt(double(inputs))), Matrix(outputs)};
    const Int8Rows rows = quantizeRotated(result.matrix, inputs);
    add(module + ".weight", "I8", {outputs, inputs}, rows.codes);
    add(module + ".weight_scale", "F32", {outputs, 1}, rows.scales);
    const std::string quantization = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
    add(module + ".comfy_quant", "U8", {quantization.size()}, quantization);
    return result;
  }
  // The same in GGUF's Q8_0, for writeGguf, whose rows are whole blocks of 32 values.
  ReferenceProjection q8Layer(const std::string &module, uint64_t outputs, uint64_t inputs) {
    return packed(module, "Q8_0", outputs, inputs, [&](const std::vector<float> &values, Matrix &held) {
      const std::vector<uint8_t> blocks = gguf_reference::quantizeQ8_0(values);
      std::vector<float> row(inputs);
      for (uint64_t at = 0; at < outputs; ++at) {
        gguf_reference::rowValues(gguf_reference::Q80, &blocks[at * blocks.size() / outputs], uint32_t(inputs), row.data());
        std::ranges::copy(row, held.begin() + at * inputs);
      }
      return blocks;
    });
  }
  // The same in fp8 with one scale, as Comfy-Org publishes it.
  ReferenceProjection fp8Layer(const std::string &module, uint64_t outputs, uint64_t inputs) {
    std::vector<float> scale(1);
    ReferenceProjection result =
        packed(module, "F8_E4M3", outputs, inputs, [&](const std::vector<float> &values, Matrix &held) {
          scale[0] = most(values) / 448.0f;
          std::vector<uint8_t> codes;
          for (size_t i = 0; i < values.size(); ++i) {
            const uint32_t code = nearest(values[i], 126, [&](uint32_t c) { return gguf_reference::e4m3(uint8_t(c)) * scale[0]; });
            codes.push_back(uint8_t(code | (values[i] < 0.0f ? 128 : 0)));
            held[i] = gguf_reference::e4m3(codes[i]) * scale[0];
          }
          return codes;
        });
    add(module + ".weight_scale", "F32", {}, scale);
    return result;
  }
  // The same in Comfy-Org's NVFP4: two values a byte, a scale of fp8 for 16 of them and
  // one for all. As ck.from_blocked finds the scale of a row's group: tiles of 128 rows
  // by 4 groups, each [32][4][4], of row 32 b + a at [a][b].
  ReferenceProjection nvfp4Layer(const std::string &module, uint64_t outputs, uint64_t inputs) {
    const uint64_t groups = inputs / 16;
    std::vector<uint8_t> scales(outputs * groups);
    std::vector<float> all(1);
    ReferenceProjection result =
        packed(module, "U8", outputs, inputs, [&](const std::vector<float> &values, Matrix &held) {
          static constexpr float kSizes[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f}, kLargest = 6.0f;
          all[0] = most(values) / (448.0f * kLargest);
          std::vector<uint8_t> codes(values.size() / 2);
          for (uint64_t row = 0; row < outputs; ++row)
            for (uint64_t group = 0; group < groups; ++group) {
              const uint64_t at = row * inputs + group * 16;
              uint8_t scale = 1;
              while (gguf_reference::e4m3(scale) * all[0] * kLargest < most(std::span(values).subspan(at, 16)) && scale < 126) ++scale;
              const uint64_t tile = row / 128 * (groups / 4) + group / 4, within = row % 128;
              scales[tile * 512 + within % 32 * 16 + within / 32 * 4 + group % 4] = scale;
              const float unit = gguf_reference::e4m3(scale) * all[0];
              for (uint64_t i = at; i < at + 16; ++i) {
                const uint32_t code = nearest(values[i], 7, [&](uint32_t c) { return kSizes[c] * unit; }),
                               sign = values[i] < 0.0f ? 8 : 0;
                codes[i / 2] |= uint8_t((code | sign) << (i % 2 ? 0 : 4));
                held[i] = (sign ? -unit : unit) * kSizes[code];
              }
            }
          return codes;
        }, 2);
    add(module + ".weight_scale", "F8_E4M3", {outputs, groups}, scales);
    add(module + ".weight_scale_2", "F32", {}, all);
    return result;
  }
  // The layer as a file has it, of which one in GGUF keeps some in bf16.
  ReferenceProjection storedLayer(Stored as, const std::string &module, uint64_t outputs, uint64_t inputs) {
    switch (as) {
    case Stored::Int8: return int8Layer(module, outputs, inputs);
    case Stored::Fp8: return fp8Layer(module, outputs, inputs);
    case Stored::Nvfp4: return nvfp4Layer(module, outputs, inputs);
    case Stored::Gguf:
      if (!module.ends_with(".w3")) return q8Layer(module, outputs, inputs);
      [[fallthrough]];
    case Stored::Bf16: return layer(module, outputs, inputs);
    }
  }
  // A LoRA's update of a module, of rank 4 and `size` times that of its
  // weights, which `projection` takes.
  void adapt(ReferenceProjection &projection, const std::string &module, double size) {
    const uint64_t outputs = projection.outputs(), inputs = projection.inputs();
    const Matrix down = tensor(module + ".lora_A.weight", {4, inputs}, 1.0 / std::sqrt(double(inputs))),
                 up = tensor(module + ".lora_B.weight", {outputs, 4}, size / 2);
    projection.adapt(up, down);
  }
  // A LoRA's difference of a norm, which `weight` takes, still of bf16 values.
  void change(Matrix &weight, const std::string &module, double deviation) {
    const Matrix changes = randomBf16(random_, weight.size(), deviation);
    std::vector<float> differences;
    for (size_t i = 0; i < weight.size(); ++i) {
      const float changed = __bf16(float(weight[i] + changes[i]));
      differences.push_back(changed - float(weight[i]));
      weight[i] = changed;
    }
    add(module + ".diff", "F32", {weight.size()}, differences);
  }

  void write(const std::filesystem::path &file) const { writeSyntheticShard(file, tensors_); }
  // As a GGUF, whose types take the place of safetensors' of the same names.
  void writeGguf(const std::filesystem::path &file) const {
    std::vector<gguf::Tensor> tensors;
    for (const SyntheticTensor &tensor : tensors_) {
      const auto type = std::ranges::find(model::kGgmlTypes, tensor.dtype,
                                          [](const auto &each) { return std::string(each.second.name); });
      tensors.push_back({tensor.name, {tensor.shape.rbegin(), tensor.shape.rend()}, type->first, tensor.data});
    }
    writeFile(file, gguf::file({}, tensors));
  }

private:
  [[nodiscard]] static float most(std::span<const float> values) {
    return std::abs(*std::ranges::max_element(values, {}, [](float value) { return std::abs(value); }));
  }
  // The code up to `last` whose size is nearest to a value's.
  template <class Size> [[nodiscard]] static uint32_t nearest(float value, uint32_t last, const Size &size) {
    const float asked = std::abs(value);
    uint32_t code = 0;
    while (code < last && size(code + 1) <= asked) ++code;
    return code + (code < last && size(code + 1) - asked < asked - size(code));
  }
  // A layer whose values `store` makes bytes of, and puts what these mean in place;
  // `held`: how many a column holds.
  template <class Store>
  ReferenceProjection packed(const std::string &module, const char *dtype, uint64_t outputs, uint64_t inputs,
                             const Store &store, uint64_t held = 1) {
    ReferenceProjection result{randomBf16(random_, outputs * inputs, 1.0 / std::sqrt(double(inputs))), Matrix(outputs)};
    const std::vector<uint8_t> bytes = store({result.matrix.begin(), result.matrix.end()}, result.matrix);
    add(module + ".weight", dtype, {outputs, inputs / held}, bytes);
    return result;
  }
  template <class Values>
  void add(const std::string &name, const char *dtype, std::vector<uint64_t> shape, const Values &values) {
    const auto *bytes = reinterpret_cast<const uint8_t *>(std::data(values));
    tensors_.push_back({name, dtype, std::move(shape), {bytes, bytes + std::size(values) * sizeof *std::data(values)}});
  }
  void addBf16(const std::string &name, std::vector<uint64_t> shape, const Matrix &values) {
    add(name, "BF16", std::move(shape), std::vector<__bf16>(values.begin(), values.end()));
  }

  std::mt19937 &random_;
  std::vector<SyntheticTensor> tensors_;
};

} // namespace splash::test

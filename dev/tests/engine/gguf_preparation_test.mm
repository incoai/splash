// What the GPU and the loaders write of GGUF and safetensors weights, against the CPU reference and golden hashes.
#include "GgufFixtures.hpp"
#include "Inkling2Fixtures.hpp"
#include "MoeFixture.hpp"
#include "MuseGlimmerCheckpoints.hpp"
#include "MuseGlimmerFixtures.hpp"
#include "NemoChonkFixtures.hpp"
#include "MoeStep.hpp"
#include "OqhFixture.hpp"
#include "TestAdmission.hpp"
#include "TestCheckpoint.hpp"
#include "model/GgufPreparation.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/GgufTarget.hpp"
#include "model/Inkling2Loop.hpp"
#include "model/ModelSizing.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/Qwen3_8.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "ops/ExecutionPlans.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <tuple>
#include <utility>

using namespace gguf_fixtures;
using namespace gguf_reference;

namespace {

namespace ops = splash::ops;
using splash::metal::MetalBackend;

// The source row image row n reads: order's grouped value heads read llama.cpp's tiled ones.
uint64_t sourceRow(uint64_t n, const model::gguf::RowOrder &order) {
  if (n < order.from) return n;
  const uint64_t head = (n - order.from) / order.headRows;
  const uint64_t source = (head % order.valueHeadsPerKey) * order.keyHeads + head / order.valueHeadsPerKey;
  return order.from + source * order.headRows + (n - order.from) % order.headRows;
}

// Rows of `bytes` (rowBytes each) in image order.
std::vector<uint8_t> orderedRows(const std::vector<uint8_t> &bytes, uint64_t rowBytes,
                                 const model::gguf::RowOrder &order) {
  std::vector<uint8_t> out(bytes.size());
  for (uint64_t n = 0; n < bytes.size() / rowBytes; ++n)
    std::memcpy(out.data() + n * rowBytes, bytes.data() + sourceRow(n, order) * rowBytes, rowBytes);
  return out;
}

// The bf16 upper halves of F32 values.
std::vector<uint8_t> bfloat16Halves(const std::vector<uint8_t> &floats) {
  std::vector<uint8_t> out;
  for (size_t i = 0; i < floats.size(); i += 4) out.insert(out.end(), floats.begin() + i + 2, floats.begin() + i + 4);
  return out;
}

std::vector<uint8_t> slice(const std::vector<uint8_t> &bytes, uint64_t offset, uint64_t size) {
  if (offset > bytes.size() || size > bytes.size() - offset) return {};
  return {bytes.begin() + offset, bytes.begin() + offset + size};
}

// Loads every image of the GGUF at path into images: the layers', the head's
// and the embedding's, its 16-bit projections as `weights` says.
void loadImages(MetalBackend &backend, model::WeightImages &images, const std::filesystem::path &path,
                const model::QwenTargetDimensions &geometry,
                model::gguf::Float16Weights weights = model::gguf::Float16Weights::Q8_0) {
  const model::GgufTargetPlan plan{geometry.layers,
                                   [&](const model::GgufFile &file, model::gguf::PlanOptions options) {
                                     return model::gguf::planImages(file, architecture(geometry), geometry, options);
                                   }};
  model::GgufTargetLoader loader(backend, images, {path}, plan, {}, {}, weights);
  for (uint32_t layer = 0; layer < geometry.layers; ++layer) static_cast<void>(loader.layer(layer));
  static_cast<void>(loader.head());
  static_cast<void>(loader.embedding());
}

std::vector<std::vector<uint8_t>> bytesOf(const model::WeightImages &images) {
  std::vector<std::vector<uint8_t>> result;
  for (const auto &image : images.contents()) result.emplace_back(image.bytes.begin(), image.bytes.end());
  return result;
}

// Every byte of each image the loader writes, its 16-bit projections as `weights` says.
std::vector<std::vector<uint8_t>>
preparedImages(MetalBackend &backend, const std::filesystem::path &path, const model::QwenTargetDimensions &geometry,
               model::gguf::Float16Weights weights = model::gguf::Float16Weights::Q8_0) {
  model::WeightImages images(backend, "fixture");
  loadImages(backend, images, path, geometry, weights);
  return bytesOf(images);
}

// Each image of a plan, as written, by its digest.
std::vector<std::string> digestsOf(MetalBackend &backend, const std::vector<model::gguf::Image> &plans) {
  std::vector<std::string> digests;
  for (const model::gguf::Image &plan : plans) {
    const auto image = backend.allocateBuffer(plan.bytes, splash::metal::BufferStorage::Shared, "image");
    model::writeGgufImage(backend, image, plan);
    digests.push_back(model::weightDigest(model::contentsOf(image)));
  }
  return digests;
}

std::vector<model::gguf::Image> planned(const std::filesystem::path &path,
                                        const model::QwenTargetDimensions &geometry) {
  model::WeightSource source(path);
  const model::GgufFile gguf(source);
  return model::gguf::planImages(gguf, architecture(geometry), geometry);
}

// Again once the images were released and restored.
void checkGoldenImages(MetalBackend &backend, const std::filesystem::path &path,
                       const model::QwenTargetDimensions &geometry, const std::string &name, const Goldens &hashes) {
  model::WeightImages images(backend, "fixture");
  loadImages(backend, images, path, geometry);
  const auto loaded = bytesOf(images);
  for (const auto &image : images.contents())
    checkGolden(hashes, name + "/" + std::string(image.component), image.bytes,
                "golden prepared bytes: " + name + "/" + std::string(image.component));
  const auto goldens = std::count_if(hashes.begin(), hashes.end(), [&](const auto &golden) {
    return golden.first.starts_with(name + "/");
  });
  check(uint64_t(goldens) == loaded.size(), "every golden " + name + " image is prepared");
  images.release();
  splash::test::restoreWeights(images);
  check(bytesOf(images) == loaded, "restored " + name + " images are the bytes loaded");
}

// The dense target: the F32 norms, the convolution, decay and time bias in
// grouped head order, the bf16-exact rule and the golden images.
void checkDense(MetalBackend &backend, const std::filesystem::path &directory, const Goldens &hashes) {
  SmallTarget target = smallTarget(false);
  const model::QwenTargetDimensions &g = target.geometry;
  const auto path = directory / "dense.gguf";
  writeGguf(path, target.tensors, g);
  const std::vector<model::gguf::Image> images = planned(path, g);
  const std::vector<std::vector<uint8_t>> prepared = preparedImages(backend, path, g);
  checkGoldenImages(backend, path, g, "dense", hashes);

  for (size_t index = 0; index < images.size(); ++index)
    for (const model::gguf::Copy &copy : images[index].copies)
      if (isNorm(copy.source.name)) {
        const auto &values = target.data(copy.source.name);
        check(slice(prepared[index], copy.destination, values.size()) == values,
              "prepared norm is the GGUF's F32 values as stored: " + copy.source.name);
      }
  const auto prepares = [&](const char *name, model::gguf::Conversion conversion) {
    const model::gguf::Copy *copy = copyOf(images[0], name);
    if (!copy || copy->conversion != conversion) return false;
    const auto &values = target.data(name);
    const auto ordered = orderedRows(values, values.size() / copy->source.rows, copy->source.order);
    const auto expected =
        conversion == model::gguf::Conversion::NarrowToBfloat16 ? bfloat16Halves(ordered) : ordered;
    return slice(prepared[0], copy->destination, expected.size()) == expected;
  };
  check(prepares("blk.0.ssm_conv1d.weight", model::gguf::Conversion::NarrowToBfloat16),
        "prepared convolution: exact bf16 in grouped head order");
  check(prepares("blk.0.ssm_a", model::gguf::Conversion::None), "prepared decay: F32 in grouped head order");
  check(prepares("blk.0.ssm_dt.bias", model::gguf::Conversion::NarrowToBfloat16),
        "prepared time bias: exact bf16 in grouped head order");

  for (const std::string name : {"blk.0.ssm_conv1d.weight", "blk.0.ssm_dt.bias"}) {
    std::vector<Tensor> inexact = target.tensors;
    const float value = 1.0f + 0x1p-10f;
    std::memcpy(tensorNamed(inexact, name).data.data() + 12, &value, 4);
    writeGguf(path, inexact, g);
    std::string refused;
    try {
      static_cast<void>(preparedImages(backend, path, g));
    } catch (const model::GgufError &error) {
      refused = error.what();
    }
    check(refused.find(name) != std::string::npos && refused.find("bf16") != std::string::npos,
          "preparation refuses to round " + name + " to bf16");
  }
}

// A pair of one type as its planes, of two types as F32. The expected row order comes from the geometry.
void checkQuantizedAlphaBeta(MetalBackend &backend, const std::filesystem::path &directory) {
  std::vector<uint32_t> formats;
  for (uint32_t format = 0; format < GGUF_FMT_COUNT; ++format)
    if (ggufType(format)) formats.push_back(format);
  for (bool moe : {false, true})
    for (size_t index = 0; index < formats.size(); ++index) {
      const uint32_t format = formats[index];
      SmallTarget target = smallTarget(moe);
      const model::QwenTargetDimensions &g = target.geometry;
      // Grouped value head v of key head k is llama.cpp's tiled row v * keyHeads + k.
      const auto grouped = [&](const std::vector<uint8_t> &tiled, uint64_t stride) {
        std::vector<uint8_t> rows;
        for (uint32_t key = 0; key < g.gdnKeyHeads; ++key)
          for (uint32_t value = 0; value < g.gdnValueHeads / g.gdnKeyHeads; ++value) {
            const uint64_t source = (value * g.gdnKeyHeads + key) * stride;
            rows.insert(rows.end(), tiled.begin() + source, tiled.begin() + source + stride);
          }
        return rows;
      };
      // A tensor of format f's native rows, and their F32 values.
      uint32_t seed = 1200 + 2 * format;
      const auto store = [&](const char *name, uint32_t f, std::vector<uint8_t> &values) {
        Tensor &tensor = tensorNamed(target.tensors, name);
        tensor.type = *ggufType(f);
        std::vector<uint8_t> native = fixture(Fmt(f), g.gdnValueHeads, g.hiddenSize, ++seed);
        // llama.cpp's NVFP4 without a .scale tensor: g is 1.
        if (f == NVFP4) setTensorScales(native, NVFP4, g.hiddenSize, [](uint32_t) { return 1.0f; });
        tensor.data = f == NVFP4 ? blockNvfp4Rows(native) : native;
        values.resize(uint64_t{g.gdnValueHeads} * g.hiddenSize * sizeof(float));
        for (uint32_t row = 0; row < g.gdnValueHeads; ++row)
          rowValues(Fmt(f), native.data() + row * uint64_t{rowBytes(Fmt(f), g.hiddenSize)}, g.hiddenSize,
                    reinterpret_cast<float *>(values.data()) + uint64_t{row} * g.hiddenSize);
        return native;
      };
      const Fmt f = Fmt(format);
      const uint32_t stride = rowBytes(f, g.hiddenSize);
      std::vector<uint8_t> rows, betaValues, alphaValues;
      for (const auto &[name, values] :
           {std::pair{"blk.0.ssm_beta.weight", &betaValues}, std::pair{"blk.0.ssm_alpha.weight", &alphaValues}}) {
        const std::vector<uint8_t> ordered = grouped(store(name, format, *values), stride);
        rows.insert(rows.end(), ordered.begin(), ordered.end());
      }
      const std::string arch = architecture(g);
      // A pair of one 16-bit float type is a float tensor (checkFloatAlphaBeta).
      if (!float16(f)) {
        rows.resize(QUANT_TILE_ROWS * stride);
        const Packed expected = repack(f, rows, QUANT_TILE_ROWS, g.hiddenSize, nullptr);
        const auto path = directory / (arch + "-" + fmtName(format) + ".gguf");
        writeGguf(path, target.tensors, g);
        const auto images = planned(path, g);
        const auto prepared = preparedImages(backend, path, g);
        const auto *pair = repackOf(images[0], "blk.0.ssm_beta.weight");
        if (!pair) throw std::runtime_error("the plan has no quantized alpha/beta tensor");
        const auto matches = [&](uint64_t offset, const std::vector<uint8_t> &bytes) {
          return slice(prepared[0], offset, bytes.size()) == bytes;
        };
        check(pair->format == format && matches(pair->plane0, expected.w0) &&
                  (!kQuantFormats[format].plane1_bytes || matches(pair->plane1, expected.w1)) &&
                  matches(pair->meta, expected.meta),
              std::string("prepared ") + fmtName(format) + " alpha/beta and zero rows match the CPU reference (" +
                  arch + ")");
      }

      // The same beta beside an alpha of another type.
      std::string partner = "F32";
      if (moe) {
        const uint32_t next = formats[(index + 1) % formats.size()];
        static_cast<void>(store("blk.0.ssm_alpha.weight", next, alphaValues));
        partner = fmtName(next);
      } else {
        Tensor &alpha = tensorNamed(target.tensors, "blk.0.ssm_alpha.weight");
        alpha.type = model::ggml::kF32;
        alpha.data = alphaValues = floatValues(uint64_t{g.gdnValueHeads} * g.hiddenSize, ++seed);
      }
      const uint64_t floatStride = uint64_t{g.hiddenSize} * sizeof(float);
      std::vector<uint8_t> values = grouped(betaValues, floatStride);
      const std::vector<uint8_t> alphaRows = grouped(alphaValues, floatStride);
      values.insert(values.end(), alphaRows.begin(), alphaRows.end());
      const auto mixedPath = directory / (arch + "-" + fmtName(format) + "-" + partner + ".gguf");
      writeGguf(mixedPath, target.tensors, g);
      const auto images = planned(mixedPath, g);
      const auto *beta = copyOf(images[0], "blk.0.ssm_beta.weight");
      check(beta && slice(preparedImages(backend, mixedPath, g)[0], beta->destination, values.size()) == values,
            std::string("prepared ") + fmtName(format) + " beta beside a " + partner +
                " alpha: GGML's F32 values of both, beta then alpha rows (" + arch + ")");
    }
}

// The MoE layer: the F32 alpha/beta tensor, the golden images and tensor offsets past 4 GiB.
void checkMoe(MetalBackend &backend, const std::filesystem::path &directory, const Goldens &hashes) {
  SmallTarget target = smallTarget(true);
  const model::QwenTargetDimensions &g = target.geometry;
  const auto path = directory / "moe.gguf";
  writeGguf(path, target.tensors, g);
  checkGoldenImages(backend, path, g, "moe", hashes);
  const std::vector<model::gguf::Image> images = planned(path, g);
  const auto *beta = copyOf(images[0], "blk.0.ssm_beta.weight"), *alpha = copyOf(images[0], "blk.0.ssm_alpha.weight");
  if (!beta || !alpha) throw std::runtime_error("the plan has no F32 alpha/beta tensor");

  const auto load = [&] { return preparedImages(backend, path, g).front(); };
  const auto image = load();
  const uint64_t rowBytes = uint64_t{g.hiddenSize} * sizeof(float);
  std::vector<uint8_t> gates = orderedRows(target.data(beta->source.name), rowBytes, beta->source.order);
  const auto alphaRows = orderedRows(target.data(alpha->source.name), rowBytes, alpha->source.order);
  gates.insert(gates.end(), alphaRows.begin(), alphaRows.end());
  check(slice(image, beta->destination, gates.size()) == gates,
        "prepared F32 alpha/beta tensor: beta then alpha rows in grouped order");

  const auto fusedPath = directory / "moe-fused.gguf";
  writeGguf(fusedPath, withFusedGateUp(target.tensors, 0, g.experts), g);
  check(preparedImages(backend, fusedPath, g) == preparedImages(backend, path, g),
        "llama.cpp's fused ffn_gate_up_exps prepares into the images of the gate and up tensors it holds");

  // The file is sparse and its old location zeroed, so that a truncated offset cannot read the right data.
  constexpr uint64_t kDisplacement = uint64_t{1} << 32;
  for (const std::string name : {"blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_inp.weight"}) {
    writeGguf(path, target.tensors, g);
    model::WeightSource source(path);
    const model::GgufFile original(source);
    const uint64_t offset = source.dataOffset() + original.require(name).offset;
    std::vector<Tensor> displaced = target.tensors;
    Tensor &moved = tensorNamed(displaced, name);
    moved.data.assign(moved.data.size(), 0);
    moved.displacement = kDisplacement;
    const auto bytes = test_gguf::file(metadata(g), displaced);
    {
      std::ofstream stream(path, std::ios::binary | std::ios::trunc);
      stream.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
      stream.seekp(static_cast<std::streamoff>(offset + kDisplacement));
      stream.write(reinterpret_cast<const char *>(target.data(name).data()), target.data(name).size());
    }
    check(load() == image, "loader keeps weights exact beyond 4 GiB: " + name);
  }
}

// Each prepares into the images of the tensors it holds.
void checkFusedTensors(MetalBackend &backend, const std::filesystem::path &directory) {
  // `name` as a tensor of `type` of random values.
  const auto retype = [](std::vector<Tensor> &tensors, const std::string &name, uint32_t type, uint32_t seed) {
    Tensor &tensor = tensorNamed(tensors, name);
    tensor.type = type;
    std::vector<Tensor> one{tensor};
    randomize(one, seed);
    tensor.data = std::move(one.front().data);
  };
  struct Case {
    std::string name;
    SmallTarget target;
  };
  std::vector<Case> cases;
  cases.push_back({"qwen35, Q8_0 alpha/beta", smallTarget(false)});
  retype(cases.back().target.tensors, "blk.0.attn_gate.weight", kQ4_K, 1601);
  cases.push_back({"qwen35moe, F32 alpha/beta", smallTarget(true)});
  retype(cases.back().target.tensors, "blk.0.attn_gate.weight", kQ8_0, 1602);
  cases.push_back({"qwen35moe, BF16 alpha/beta", cases.back().target});
  for (const char *name : {"blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"})
    retype(cases.back().target.tensors, name, model::ggml::kBF16, 1603);
  for (const uint32_t hyper : {kQ8_0, kQ4_K, uint32_t{model::ggml::kBF16}}) {
    SmallTarget target;
    target.geometry = qwen4ExpGeometry();
    TensorTypes types = qwen4ExpTypes();
    for (const char *name : {"hc_attn_down.weight", "hc_attn_inject.weight", "hc_ffn_down.weight",
                             "hc_ffn_inject.weight", "output_hc_down.weight"})
      types[name] = hyper;
    for (const char *name : {"hc_attn_up.weight", "hc_ffn_up.weight", "output_hc_up.weight"})
      types[name] = hyper == kQ4_K ? kQ8_0 : hyper;
    target.tensors = targetTensors(target.geometry, types);
    randomize(target.tensors, 1610 + hyper);
    cases.push_back({"qwen4exp, " + model::ggmlTypeName(hyper) + " down/injection", std::move(target)});
  }
  for (size_t index = 0; index < cases.size(); ++index) {
    const Case &c = cases[index];
    const model::QwenTargetDimensions &g = c.target.geometry;
    const auto separate = directory / ("separate-" + std::to_string(index) + ".gguf");
    const auto fused = directory / ("fused-" + std::to_string(index) + ".gguf");
    std::vector<Tensor> fusedTensors = withFusedLayers(c.target.tensors, g);
    writeGguf(separate, c.target.tensors, g);
    writeGguf(fused, fusedTensors, g);
    const std::vector<std::vector<uint8_t>> prepared = preparedImages(backend, fused, g);
    check(prepared == preparedImages(backend, separate, g),
          "llama.cpp's fused tensors prepare into the images of the tensors they hold (" + c.name + ")");
    if (!g.hyperConnected()) continue;
    // Injection rows prepare into their F32 values, bit for bit.
    model::WeightSource source(fused);
    const std::vector<model::gguf::Image> images = model::gguf::planImages(
        model::GgufFile(source), architecture(g), g,
        model::readingValues({.weights = model::gguf::Float16Weights::Q8_0}));
    const uint32_t columns = g.streamWidth();
    bool exact = true;
    for (uint32_t layer = 0; layer < g.layers; ++layer)
      for (const char *mix : {"hc_attn", "hc_ffn"}) {
        const Tensor &tensor =
            tensorNamed(fusedTensors, "blk." + std::to_string(layer) + "." + mix + "_down_inject.weight");
        const Fmt f = Fmt(gguf_format_of(tensor.type));
        const uint64_t stride = rowBytes(f, columns);
        std::vector<uint8_t> expected(uint64_t{g.hyperConnections} * columns * sizeof(float));
        for (uint32_t row = 0; row < g.hyperConnections; ++row)
          rowValues(f, tensor.data.data() + (uint64_t{g.hyperRank} + row) * stride, columns,
                    reinterpret_cast<float *>(expected.data()) + uint64_t{row} * columns);
        const model::gguf::Copy *copy = copyOf(images[layer], tensor.name);
        exact = exact && copy && slice(prepared[layer], copy->destination, expected.size()) == expected;
      }
    check(exact, "prepared injection rows are GGML's F32 values of them (" + c.name + ")");
  }
}

// The router's rows as stored, the scalar gate and the norms as F32 values.
void checkSixteenBitFloats(MetalBackend &backend, const std::filesystem::path &directory, Fmt gate) {
  SmallTarget target = smallTarget(true);
  const model::QwenTargetDimensions &g = target.geometry;
  const auto path = directory / "moe-16-bit-floats.gguf";
  const struct Case {
    std::string name;
    Fmt format;
    uint32_t rows;
    bool asStored;
  } cases[] = {{"blk.0.ffn_gate_inp.weight", BF16, g.experts, true},
               {"blk.0.ffn_gate_inp_shexp.weight", gate, 1, false},
               {"blk.0.attn_norm.weight", F16, 1, false},
               {"blk.0.post_attention_norm.weight", BF16, 1, false}};
  std::map<std::string, std::vector<uint8_t>> expected;
  uint32_t seed = 980;
  for (const Case &c : cases) {
    Tensor &tensor = tensorNamed(target.tensors, c.name);
    tensor.type = *ggufType(c.format);
    tensor.data = fixture(c.format, c.rows, g.hiddenSize, ++seed);
    std::vector<uint8_t> &bytes = expected[c.name];
    if (c.asStored) {
      bytes = tensor.data;
      continue;
    }
    bytes.resize(uint64_t{c.rows} * g.hiddenSize * sizeof(float));
    for (uint32_t row = 0; row < c.rows; ++row)
      rowValues(c.format, tensor.data.data() + row * uint64_t{rowBytes(c.format, g.hiddenSize)}, g.hiddenSize,
                reinterpret_cast<float *>(bytes.data()) + uint64_t{row} * g.hiddenSize);
  }
  writeGguf(path, target.tensors, g);
  const std::vector<model::gguf::Image> images = planned(path, g);
  const std::vector<uint8_t> image = preparedImages(backend, path, g).front();
  for (const Case &c : cases) {
    const auto *copy = copyOf(images[0], c.name);
    using model::gguf::Conversion;
    const auto conversion = c.asStored        ? Conversion::None
                            : c.format == Q80 ? Conversion::DequantizeToFloat32
                                              : Conversion::WidenToFloat32;
    check(copy && copy->conversion == conversion && slice(image, copy->destination, expected[c.name].size()) ==
                                                         expected[c.name],
          std::string("prepared ") + fmtName(c.format) + " " + c.name +
              (c.asStored ? ": its rows as stored" : ": the F32 values it holds"));
  }
}

// Its native rows as stored, which the float projection decodes.
void checkQuantizedRouter(MetalBackend &backend, const std::filesystem::path &directory) {
  for (const Fmt f : {Q80, Q4K}) {
    SmallTarget target = smallTarget(true);
    const model::QwenTargetDimensions &g = target.geometry;
    const auto path = directory / (std::string("moe-router-") + fmtName(f) + ".gguf");
    const std::string name = "blk.0.ffn_gate_inp.weight";
    Tensor &tensor = tensorNamed(target.tensors, name);
    tensor.type = *ggufType(f);
    tensor.data = fixture(f, g.experts, g.hiddenSize, 990 + f);
    writeGguf(path, target.tensors, g);
    const std::vector<model::gguf::Image> images = planned(path, g);
    const std::vector<uint8_t> image = preparedImages(backend, path, g).front();
    const auto *copy = copyOf(images[0], name);
    check(copy && copy->conversion == model::gguf::Conversion::None &&
              slice(image, copy->destination, tensor.data.size()) == tensor.data,
          std::string("prepared ") + fmtName(f) + " router: its native rows as stored");
  }
}

// Planned with a look at the values they load as BF16; from the header alone, or with one other value, as stored.
void checkBfloat16Values(MetalBackend &backend, const std::filesystem::path &directory) {
  using model::gguf::Conversion;
  using model::gguf::Float16Weights;
  SmallTarget target = smallTarget(true);
  const model::QwenTargetDimensions &g = target.geometry;
  const std::string router = "blk.0.ffn_gate_inp.weight", beta = "blk.0.ssm_beta.weight",
                    alpha = "blk.0.ssm_alpha.weight";
  for (const std::string &name : {router, beta, alpha}) {
    Tensor &tensor = tensorNamed(target.tensors, name);
    if (tensor.type != model::ggml::kF32) throw std::runtime_error("the MoE fixture's " + name + " is not F32");
    for (size_t value = 0; value < tensor.data.size(); value += 4) tensor.data[value] = tensor.data[value + 1] = 0;
  }
  const auto plan = [&](const std::filesystem::path &path, model::gguf::PlanOptions options) {
    model::WeightSource source(path);
    return model::gguf::planImages(model::GgufFile(source), architecture(g), g, options);
  };
  // The bytes the image holds of an F32 tensor's copy: its rows in the copy's
  // order, as their BF16 halves where it narrows them.
  const auto expected = [](const std::vector<uint8_t> &values, const model::gguf::Copy &copy) {
    const std::vector<uint8_t> ordered = orderedRows(values, values.size() / copy.source.rows, copy.source.order);
    return copy.conversion == Conversion::NarrowToBfloat16 ? bfloat16Halves(ordered) : ordered;
  };
  const auto path = directory / "moe-bfloat16-values.gguf";
  writeGguf(path, target.tensors, g);
  for (const Float16Weights weights : {Float16Weights::Q8_0, Float16Weights::Published}) {
    const std::string mode = weights == Float16Weights::Q8_0 ? " under q8" : " as published";
    const std::vector<model::gguf::Image> reading = plan(path, model::readingValues({.weights = weights})),
                                          header = plan(path, {.weights = weights});
    const std::vector<uint8_t> image = preparedImages(backend, path, g, weights).front();
    const model::gguf::Copy *routerCopy = copyOf(reading[0], router), *routerHeader = copyOf(header[0], router);
    check(routerCopy && routerCopy->conversion == Conversion::NarrowToBfloat16 && routerHeader &&
              routerHeader->conversion == Conversion::None &&
              slice(image, routerCopy->destination, target.data(router).size() / 2) ==
                  expected(target.data(router), *routerCopy),
          "an F32 router of BF16's values alone loads as its BF16 rows, from its header alone as stored" + mode);
    const model::gguf::Copy *betaCopy = copyOf(reading[0], beta), *alphaCopy = copyOf(reading[0], alpha),
                            *betaHeader = copyOf(header[0], beta);
    bool pair = betaCopy && alphaCopy && betaHeader && betaCopy->conversion == Conversion::NarrowToBfloat16 &&
                alphaCopy->conversion == Conversion::NarrowToBfloat16 && betaHeader->conversion == Conversion::None;
    if (pair) {
      std::vector<uint8_t> rows = expected(target.data(beta), *betaCopy);
      const std::vector<uint8_t> alphaRows = expected(target.data(alpha), *alphaCopy);
      rows.insert(rows.end(), alphaRows.begin(), alphaRows.end());
      pair = alphaCopy->destination == betaCopy->destination + alphaRows.size() &&
             slice(image, betaCopy->destination, rows.size()) == rows;
    }
    check(pair, "an F32 alpha/beta pair of BF16's values alone loads as one BF16 tensor of the beta then the alpha "
                "rows in grouped head order, from its header alone as F32" +
                    mode);
  }

  std::vector<Tensor> other = target.tensors;
  const float value = 1.0f + 0x1p-10f;
  for (const std::string &name : {router, alpha}) std::memcpy(tensorNamed(other, name).data.data() + 12, &value, 4);
  const auto otherPath = directory / "moe-one-other-value.gguf";
  writeGguf(otherPath, other, g);
  const std::vector<model::gguf::Image> otherPlans = plan(otherPath, model::readingValues({}));
  const std::vector<uint8_t> otherImage = preparedImages(backend, otherPath, g).front();
  const model::gguf::Copy *routerCopy = copyOf(otherPlans[0], router), *betaCopy = copyOf(otherPlans[0], beta),
                          *alphaCopy = copyOf(otherPlans[0], alpha);
  check(routerCopy && routerCopy->conversion == Conversion::None &&
            slice(otherImage, routerCopy->destination, tensorNamed(other, router).data.size()) ==
                expected(tensorNamed(other, router).data, *routerCopy),
        "an F32 router holding one value BF16 does not hold loads as stored");
  check(betaCopy && alphaCopy && betaCopy->conversion == Conversion::None &&
            alphaCopy->conversion == Conversion::None &&
            slice(otherImage, betaCopy->destination, tensorNamed(other, beta).data.size()) ==
                expected(tensorNamed(other, beta).data, *betaCopy) &&
            slice(otherImage, alphaCopy->destination, tensorNamed(other, alpha).data.size()) ==
                expected(tensorNamed(other, alpha).data, *alphaCopy),
        "an F32 alpha/beta pair whose alpha holds one value BF16 does not hold loads as one F32 tensor as stored");
}

// Searches every E8M0 exponent, the smallest first.
std::optional<std::array<uint8_t, 33>> searchedMxfp8Block(const float *values) {
  std::map<float, uint8_t> codes; // each positive finite E4M3 value's code, 0 among them
  for (uint32_t code = 0; code < 0x7F; ++code) codes.emplace(gguf_reference::e4m3(uint8_t(code)), uint8_t(code));
  for (int e = 0; e < 255; ++e) {
    std::array<uint8_t, 33> block{uint8_t(e)};
    bool held = true;
    for (uint32_t i = 0; held && i < 32; ++i) {
      const auto found = codes.find(std::fabs(float(std::ldexp(double(values[i]), 127 - e))));
      held = found != codes.end() && std::ldexp(double(found->first), e - 127) == std::fabs(double(values[i]));
      if (held) block[1 + i] = uint8_t(found->second | (std::signbit(values[i]) ? 0x80 : 0));
    }
    if (held) return block;
  }
  return std::nullopt;
}

// Random codes at each exponent, a value one bit too precise or too small for it, zeros, infinities and NaNs.
void checkMxfp8Blocks() {
  std::mt19937 rng(1420);
  uint32_t blocks = 0, agreed = 0, exact = 0;
  const auto agree = [&](const std::array<float, 32> &values) {
    std::array<uint8_t, 33> block{};
    const bool held = model::gguf::mxfp8Block(values, block);
    const std::optional<std::array<uint8_t, 33>> searched = searchedMxfp8Block(values.data());
    ++blocks;
    exact += held;
    agreed += held == searched.has_value() && (!held || block == *searched);
  };
  for (int e = 0; e < 255; ++e)
    for (int trial = 0; trial < 4; ++trial) {
      std::array<float, 32> values;
      for (float &value : values) {
        uint8_t code = uint8_t(rng() % 0x7F | (rng() % 2 ? 0x80 : 0));
        if (trial % 2) code &= 0x8F;
        value = float(std::ldexp(double(gguf_reference::e4m3(code)), e - 127));
      }
      if (!std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); })) continue;
      agree(values);
      std::array<float, 32> wider = values, smaller = values;
      const size_t at = rng() % 32;
      if (values[at] != 0.0F)
        wider[at] = float(values[at] + std::ldexp(std::copysign(1.0, values[at]), std::ilogb(values[at]) - 4));
      smaller[at] = float(std::ldexp(1.0, e - 127 - 10));
      agree(wider);
      agree(smaller);
    }
  std::array<float, 32> zeros{};
  for (size_t i = 0; i < zeros.size(); i += 2) zeros[i] = -0.0F;
  agree(zeros);
  for (const float special : {INFINITY, NAN}) {
    std::array<float, 32> values{};
    values[5] = special;
    agree(values);
  }
  check(agreed == blocks && exact > blocks / 3 && exact < blocks * 2 / 3,
        "MXFP8 blocks take the exponent and codes a search of every exponent finds, " + std::to_string(exact) +
            " of " + std::to_string(blocks) + " exact");
}

// MXFP8's values load as MXFP8, others as Q8_0 or as stored by --weights.
void checkFloatExperts(MetalBackend &backend, const std::filesystem::path &directory) {
  SmallTarget target = smallTarget(true);
  model::QwenTargetDimensions &g = target.geometry;
  g.hiddenSize = 320;
  TensorTypes types;
  for (const char *name : {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ffn_gate_shexp.weight",
                           "ffn_up_shexp.weight", "ffn_down_shexp.weight", "output.weight", "token_embd.weight"})
    types[name] = kQ8_0;
  for (const char *name : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
    types[name] = *ggufType(BF16);
  target.tensors = targetTensors(g, types);
  randomize(target.tensors, 1400);
  const uint32_t width = g.expertIntermediateSize;
  const struct Expert {
    std::string name;
    uint32_t rows, columns;
  } experts[] = {{"blk.0.ffn_gate_exps.weight", g.experts * width, g.hiddenSize},
                 {"blk.0.ffn_up_exps.weight", g.experts * width, g.hiddenSize},
                 {"blk.0.ffn_down_exps.weight", g.experts * g.hiddenSize, width}};
  // Each case: MXFP8's values in BF16, then other values in BF16 and in F16, and the format each tensor's planes
  // take (320-input rows in the 64-element form, 256-input ones in the type's own).
  struct Case {
    bool mxfp8;
    Fmt type, wide, narrow;
  };
  using model::gguf::Float16Weights;
  for (const Float16Weights weights : {Float16Weights::Q8_0, Float16Weights::Published})
    for (const Case c :
         {Case{true, BF16, MXFP8, MXFP8}, Case{false, BF16, BF16, BF1664}, Case{false, F16, F16, F1664}}) {
      const bool mxfp8 = c.mxfp8, q8 = weights == Float16Weights::Q8_0;
      std::mt19937 rng(1410);
      std::map<std::string, Packed> expected;
      for (const Expert &e : experts) {
        Tensor &tensor = tensorNamed(target.tensors, e.name);
        tensor.type = *ggufType(c.type);
        std::vector<float> values(uint64_t{e.rows} * e.columns);
        if (mxfp8) {
          const std::vector<uint8_t> native = makeNative(MXFP8, e.rows, e.columns, rng);
          for (uint32_t row = 0; row < e.rows; ++row)
            rowValues(MXFP8, native.data() + uint64_t{row} * rowBytes(MXFP8, e.columns), e.columns,
                      values.data() + uint64_t{row} * e.columns);
          for (size_t i = 0; i < values.size(); ++i) {
            const uint16_t bits = f2bf(values[i]);
            std::memcpy(tensor.data.data() + 2 * i, &bits, 2);
            if (bf2f(bits) != values[i]) throw std::runtime_error("an MXFP8 value no BF16 holds");
          }
        } else {
          // Values of the scale makeNative draws for a 16-bit tensor, which F16 and Q8_0 hold.
          tensor.data = makeNative(c.type, e.rows, e.columns, rng);
          for (size_t i = 0; i < values.size(); ++i) {
            uint16_t bits;
            std::memcpy(&bits, tensor.data.data() + 2 * i, 2);
            values[i] = c.type == F16 ? h2f(bits) : bf2f(bits);
          }
        }
        std::vector<uint8_t> rows;
        if (mxfp8) {
          for (size_t at = 0; at < values.size(); at += 32) {
            const auto block = searchedMxfp8Block(values.data() + at);
            if (!block) throw std::runtime_error("no exponent holds an MXFP8 block");
            rows.insert(rows.end(), block->begin(), block->end());
          }
        }
        const Fmt format = mxfp8 ? MXFP8 : q8 ? Q80 : e.columns == 256 ? c.wide : c.narrow;
        expected[e.name] =
            repack(format, mxfp8 ? rows : q8 ? quantizeQ8_0(values) : tensor.data, e.rows, e.columns, nullptr);
      }
      const std::string kind = std::string(mxfp8 ? "mxfp8" : fmtName(c.type)) + (q8 ? "-q8" : "-published");
      const auto path = directory / ("moe-16-bit-experts-" + kind + ".gguf");
      writeGguf(path, target.tensors, g);
      model::WeightSource source(path);
      const model::GgufFile gguf(source);
      const std::vector<model::gguf::Image> images =
          model::gguf::planImages(gguf, architecture(g), g, {.weights = weights, .exactlyMxfp8 = model::exactlyMxfp8});
      const std::vector<model::gguf::Image> headerOnly =
          model::gguf::planImages(gguf, architecture(g), g, {.weights = weights});
      const std::vector<uint8_t> image = preparedImages(backend, path, g, weights).front();
      for (const Expert &e : experts) {
        const model::gguf::Repack *planes = repackOf(images[0], e.name), *fallback = repackOf(headerOnly[0], e.name);
        const Fmt format = mxfp8 ? MXFP8 : q8 ? Q80 : e.columns == 256 ? c.wide : c.narrow;
        // A plan of the header alone loads the values as other values do.
        const Fmt stored =
            q8 ? Q80 : c.type == F16 ? (e.columns == 256 ? F16 : F1664) : (e.columns == 256 ? BF16 : BF1664);
        const Packed &want = expected[e.name];
        check(planes && Fmt(planes->format) == format && fallback && Fmt(fallback->format) == stored &&
                  slice(image, planes->plane0, want.w0.size()) == want.w0 &&
                  slice(image, planes->meta, want.meta.size()) == want.meta,
              std::string(fmtName(c.type)) + " experts of " + (mxfp8 ? "MXFP8's" : "other") + " values prepare into " +
                  fmtName(format) + " planes " + (q8 ? "under q8" : "as published") + ": " + e.name);
      }
    }
  // Experts of 16-bit rows that are not whole 64-value blocks (a down
  // projection of 96 inputs) are refused, naming the tensor and its width.
  SmallTarget narrow = smallTarget(true);
  narrow.geometry.hiddenSize = 320;
  narrow.geometry.expertIntermediateSize = 96;
  narrow.tensors = targetTensors(narrow.geometry, types);
  randomize(narrow.tensors, 1420);
  const auto path = directory / "moe-bf16-experts-narrow.gguf";
  writeGguf(path, narrow.tensors, narrow.geometry);
  model::WeightSource source(path);
  const model::GgufFile gguf(source);
  std::string error;
  try {
    static_cast<void>(model::gguf::planImages(gguf, architecture(narrow.geometry), narrow.geometry));
  } catch (const model::GgufError &refusal) {
    error = refusal.what();
  }
  check(error.find("blk.0.ffn_down_exps.weight") != std::string::npos && error.find("96 inputs") != std::string::npos,
        "BF16 experts of rows that are not whole 64-value blocks are refused by name and width: " + error);
}

// Also 320 values wide, no whole 256-value blocks.
void checkFloatAlphaBeta(MetalBackend &backend, const std::filesystem::path &directory) {
  for (const uint32_t hidden : {512u, 320u})
    for (const Fmt f : {BF16, F16}) {
      SmallTarget target = smallTarget(true);
      model::QwenTargetDimensions &g = target.geometry;
      if (hidden != g.hiddenSize) {
        g.hiddenSize = hidden;
        TensorTypes types;
        for (const char *name : {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ffn_gate_exps.weight",
                                 "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight",
                                 "ffn_up_shexp.weight", "ffn_down_shexp.weight", "output.weight", "token_embd.weight"})
          types[name] = kQ8_0;
        target.tensors = targetTensors(g, types);
        randomize(target.tensors, 1300);
      }
      const std::string what = std::string(fmtName(f)) + " alpha/beta " + std::to_string(hidden) + " wide";
      const auto path = directory / ("moe-" + std::string(fmtName(f)) + "-" + std::to_string(hidden) + ".gguf");
      const bool stored = f == BF16;
      std::map<std::string, std::vector<uint8_t>> rows; // the BF16 rows as stored, or the F32 values of the F16 ones
      uint32_t seed = 960;
      for (const std::string name : {"blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"}) {
        Tensor &tensor = tensorNamed(target.tensors, name);
        tensor.type = *ggufType(f);
        tensor.data = fixture(f, g.gdnValueHeads, g.hiddenSize, ++seed);
        std::vector<uint8_t> &values = rows[name];
        if (stored) {
          values = tensor.data;
          continue;
        }
        values.resize(uint64_t{g.gdnValueHeads} * g.hiddenSize * sizeof(float));
        for (uint32_t row = 0; row < g.gdnValueHeads; ++row)
          rowValues(f, tensor.data.data() + row * uint64_t{rowBytes(f, g.hiddenSize)}, g.hiddenSize,
                    reinterpret_cast<float *>(values.data()) + uint64_t{row} * g.hiddenSize);
      }
      writeGguf(path, target.tensors, g);
      const std::vector<model::gguf::Image> images = planned(path, g);
      const auto *beta = copyOf(images[0], "blk.0.ssm_beta.weight");
      const auto *alpha = copyOf(images[0], "blk.0.ssm_alpha.weight");
      if (!beta || !alpha) throw std::runtime_error("the plan has no alpha/beta tensor");
      const auto conversion = stored ? model::gguf::Conversion::None : model::gguf::Conversion::DequantizeToFloat32;
      check(beta->conversion == conversion && alpha->conversion == conversion &&
                alpha->destination == beta->destination + rows[beta->source.name].size(),
            "planner makes " + what + " one " + (stored ? "BF16" : "F32") + " tensor");
      const std::vector<uint8_t> image = preparedImages(backend, path, g).front();
      const uint64_t rowSize = uint64_t{g.hiddenSize} * (stored ? sizeof(uint16_t) : sizeof(float));
      std::vector<uint8_t> gates = orderedRows(rows[beta->source.name], rowSize, beta->source.order);
      const auto alphaRows = orderedRows(rows[alpha->source.name], rowSize, alpha->source.order);
      gates.insert(gates.end(), alphaRows.begin(), alphaRows.end());
      check(slice(image, beta->destination, gates.size()) == gates,
            "prepared " + what + ": " + (stored ? "their rows as stored" : "their F32 values") +
                ", beta then alpha rows in grouped order");
    }
}

// The segments of a block projection of `n` x `k`, by output width.
bool blockProjection(const ops::Projection &p, uint32_t n, uint32_t k, std::vector<uint32_t> widths) {
  if (p.outputSize != n || p.inputSize != k || p.blocks().segments.size() != widths.size()) return false;
  uint32_t offset = 0;
  for (size_t i = 0; i < widths.size(); ++i) {
    const ops::QuantizedSegment &s = p.blocks().segments[i];
    if (s.columnOffset != offset || s.outputSize != widths[i] || s.inputSize != k) return false;
    offset += widths[i];
  }
  return true;
}

// `epsilon` is the layout's, which its GGUF states and its norms' kernels are compiled for.
void checkDenseTarget(MetalBackend &backend, const std::filesystem::path &directory, double epsilon) {
  model::Qwen3_8Layout layout;
  layout.rmsEpsilon = epsilon;
  layout.layers = 4;
  layout.hiddenSize = 256;
  layout.vocabularySize = 256;
  // Not the Qwen tokenizer's 248,320 tokens: its draft proposes from all of them.
  layout.draftVocabulary = {};
  layout.narrowDraftVocabulary = {};
  layout.gdnKeyHeads = 1;
  layout.gdnValueHeads = 2;
  layout.gdnHeadDimension = 128;
  layout.convolutionDimension = 512; // q and k of one head, v of two
  layout.packedGdnWidth = 1280;      // qkv | z | alpha-beta and one padding tile
  layout.attentionWidth = 256;
  layout.attentionQueryHeads = 2;
  layout.attentionKvHeads = 2;
  layout.attentionHeadDimension = 128;
  layout.packedFullWidth = 1024;     // q and its gate | k | v
  layout.intermediateSize = 512;
  const uint32_t hidden = layout.hiddenSize, valueRows = layout.gdnValueHeads * layout.gdnHeadDimension;
  const uint32_t kvRows = layout.attentionKvHeads * layout.attentionHeadDimension;
  const auto target = directory / "target";
  std::filesystem::create_directory(target);
  writeGguf(target / "target.gguf",
            targetTensors(layout, {{"attn_q.weight", kQ8_0},
                                   {"attn_k.weight", kQ4_K},
                                   {"attn_v.weight", kQ6_K},
                                   {"attn_output.weight", kQ8_0},
                                   {"attn_qkv.weight", kQ8_0},
                                   {"attn_gate.weight", kQ4_K},
                                   {"ssm_beta.weight", kIQ4_XS},
                                   {"ssm_alpha.weight", kIQ4_XS},
                                   {"ssm_out.weight", kQ8_0},
                                   {"ffn_gate.weight", model::ggml::kF16},
                                   {"ffn_up.weight", kQ4_K},
                                   {"ffn_down.weight", kQ6_K},
                                   {"output.weight", kQ6_K},
                                   {"token_embd.weight", kIQ4_XS}}),
            layout);
  model::WeightImages images(backend, "fixture");
  const model::gguf::Float16Weights published = model::gguf::Float16Weights::Published;
  model::GgufTargetLoader files(backend, images, model::findTargetGgufs(target), model::ggufTargetPlan(layout), {}, {},
                                published);
  const model::Qwen3_8Weights weights = model::loadTargetWeights(backend, layout, files);
  check(weights.layers.size() == layout.layers, "GGUF target: every layer");
  check(weights.finalNorm.float32 && weights.finalNorm.epsilon == epsilon,
        "GGUF target: F32 final norm of the layout's epsilon");
  check(blockProjection(weights.logitsProjection, layout.vocabularySize, hidden, {layout.vocabularySize}) &&
            std::string_view(weights.logitsProjection.blocks().segments.front().name()) == "q6k" &&
            weights.logitsProjection.destination == ops::FloatOutput::Float32,
        "GGUF target: logits a Q6_K block projection of vocabulary x hidden into fp32");
  check(weights.tokenEmbedding.rows().formatId == GGUF_FMT_IQ4XS &&
            weights.tokenEmbedding.outputSize == layout.vocabularySize && weights.tokenEmbedding.inputSize == hidden,
        "GGUF target: token table IQ4_XS blocks of vocabulary x hidden");
  const std::array<uint32_t, 2> captured{1, layout.layers - 1};
  const model::QwenTargetGeometry geometry = model::qwenTargetGeometry(weights, captured);
  check(geometry.valid(), "GGUF target: a valid target geometry");
  {
    // It holds no memory and has the geometry of its load, from which a start plans its arenas.
    const uint64_t before = backend.memoryStats().allocatedBytes;
    model::WeightImages reserved(backend, "fixture");
    reserved.release();
    model::GgufTargetLoader planned(backend, reserved, model::findTargetGgufs(target), model::ggufTargetPlan(layout),
                                    {}, {}, published);
    const model::QwenTargetGeometry read =
        model::qwenTargetGeometry(model::loadTargetWeights(backend, layout, planned), captured);
    check(backend.memoryStats().allocatedBytes == before && read.prefillProjections == geometry.prefillProjections &&
              read.decodeProjections == geometry.decodeProjections &&
              read.gateUpProjections == geometry.gateUpProjections && read.moeRouterFormat == geometry.moeRouterFormat,
          "GGUF target: its reserved images held memory, or gave another geometry than its load");
  }
  for (uint32_t index = 0; index < weights.layers.size(); ++index) {
    const auto &layer = weights.layers[index];
    const std::string at = "GGUF target layer " + std::to_string(index) + ": ";
    check(layer.inputNorm.float32 && layer.postAttentionNorm.float32 && layer.inputNorm.epsilon == epsilon &&
              layer.postAttentionNorm.epsilon == epsilon,
          at + "F32 input and post-attention norms of the layout's epsilon");
    check(blockProjection(layer.ffn.gate, layout.intermediateSize, hidden, {layout.intermediateSize}) &&
              layer.ffn.gate.blocks().segments.front().formatId == GGUF_FMT_F16,
          at + "gate F16 block projection");
    check(blockProjection(layer.ffn.up, layout.intermediateSize, hidden, {layout.intermediateSize}) &&
              layer.ffn.up.blocks().segments.front().formatId == GGUF_FMT_Q4K,
          at + "up Q4_K block projection");
    check(blockProjection(layer.ffn.down, hidden, layout.intermediateSize, {hidden}),
          at + "down block projection");
    if (const auto *gdn = std::get_if<model::QwenGdnWeights>(&layer.mixer)) {
      check(blockProjection(gdn->inputProjection, layout.packedGdnWidth, hidden,
                            {layout.convolutionDimension, valueRows, QUANT_TILE_ROWS}) &&
                gdn->inputProjection.blocks().segments[2].formatId == GGUF_FMT_IQ4XS,
            at + "GDN input segments qkv | z | IQ4_XS alpha-beta tile");
      check(blockProjection(gdn->outputProjection, hidden, valueRows, {hidden}), at + "GDN output block projection");
      check(gdn->mixerNorm.float32 && gdn->mixerNorm.epsilon == epsilon, at + "F32 GDN norm of the layout's epsilon");
      check(gdn->outputHeadOrder == ops::GdnHeadOrder::Tiled, at + "GDN output in the GGUF's tiled head order");
    } else {
      const auto &attention = std::get<model::QwenAttentionWeights>(layer.mixer);
      check(blockProjection(attention.inputProjection, layout.packedFullWidth, hidden,
                            {2 * layout.attentionWidth, kvRows, kvRows}),
            at + "attention input segments q and gate | k | v");
      check(blockProjection(attention.outputProjection, hidden, layout.attentionWidth, {hidden}),
            at + "attention output block projection");
      check(attention.queryNorm.float32 && attention.keyNorm.float32 && attention.queryNorm.epsilon == epsilon &&
                attention.keyNorm.epsilon == epsilon,
            at + "F32 query and key norms of the layout's epsilon");
    }
  }
}

// A DeepSeek-V4.1 target read from a GGUF through the production loader
// (model/DeepSeek41.cpp) in the order the planner lays its images out
// (GgufImage.cpp planImages): each layer's parts of its roles alone, its
// output groups block projections of their own, its compressor's and
// indexer's projections into fp32, of BF16 or Q8_0 (`qsa`) rows as stored
// (in `qsaFormat`), its compressor's gate of them or of `gate` rows (in
// `gateFormat`), which the float projection runs, its Engram gate's F32
// weights, the head's logits into fp32 and the Engram hash the metadata states, each
// Engram layer's offsets from its first row in the tables. The loader reads
// every section of every image, or throws.
void checkDeepSeekTarget(MetalBackend &backend, const std::filesystem::path &directory, uint32_t qsa,
                         uint32_t qsaFormat, std::optional<uint32_t> gate = {}, uint32_t gateFormat = GGUF_FMT_COUNT) {
  if (!gate) gateFormat = qsaFormat;
  const model::QwenTargetDimensions g = deepseekGeometry();
  const model::DeepSeek41Layout layout{model::QwenHybridLayout{g, "DeepSeek-V4.1-Flash"}};
  const model::DeepSeek41Dimensions &d = layout.deepseek;
  const std::vector<Tensor> tensors = deepseekTensors(g, qsa, gate);
  const auto target = directory / ("deepseek41-" + std::string(model::ggmlTypeTraits(qsa)->name) +
                                   (gate ? "-" + std::string(model::ggmlTypeTraits(*gate)->name) : ""));
  // The rows of a compressor or indexer projection as stored, into fp32.
  const auto qsaRows = [&](const ops::Projection &projection, uint32_t format) {
    const auto &segments = projection.blocks().segments;
    return projection.destination == ops::FloatOutput::Float32 && segments.size() == 1 &&
           segments.front().isFloat() && segments.front().formatId == format;
  };
  std::filesystem::create_directory(target);
  splash::test::writeFile(target / "target.gguf", test_gguf::file(deepseekMetadata(g), tensors));
  model::WeightImages images(backend, "fixture");
  model::GgufTargetLoader files(backend, images, model::findTargetGgufs(target), model::ggufTargetPlan(layout));
  const model::DeepSeek41Weights weights = model::loadTargetWeights(backend, layout, files);
  check(weights.layers.size() == layout.layers, "DeepSeek-V4.1 target: every layer");
  const uint32_t hidden = layout.hiddenSize, latent = layout.attentionHeadDimension;
  for (uint32_t index = 0; index < weights.layers.size(); ++index) {
    const model::DeepSeek41LayerWeights &layer = weights.layers[index];
    const std::string at = "DeepSeek-V4.1 target layer " + std::to_string(index) + ": ";
    const auto has = [&](uint64_t layers) { return model::DeepSeek41Dimensions::has(layers, index); };
    check(bool(layer.engram) == has(d.engramLayers) && bool(layer.compressor) == has(d.compressorLayers) &&
              (!layer.compressor || bool(layer.compressor->gate) == has(d.pairedLayers)) &&
              bool(layer.indexer) == has(d.indexerLayers),
          at + "the parts of its roles alone");
    check(blockProjection(layer.queryA, d.queryRank, hidden, {d.queryRank}) &&
              blockProjection(layer.queryB, layout.attentionWidth, d.queryRank, {layout.attentionWidth}) &&
              blockProjection(layer.kv, latent, hidden, {latent}) && layer.queryNorm.float32 && layer.kvNorm.float32,
          at + "query latent, queries and latent block projections with F32 norms");
    bool groups = layer.outputA.size() == d.outputGroups;
    for (const ops::Projection &group : layer.outputA)
      groups = groups && blockProjection(group, d.outputRank, d.groupWidth(layout.attentionWidth), {d.outputRank});
    check(groups && blockProjection(layer.outputB, hidden, d.outputGroups * d.outputRank, {hidden}),
          at + "output groups block projections of their own, then theirs");
    if (layer.compressor)
      check(qsaRows(layer.compressor->kv, qsaFormat) && layer.compressor->kv.outputSize == latent &&
                (!layer.compressor->gate || qsaRows(*layer.compressor->gate, gateFormat)) &&
                qsaRows(layer.compressor->indexKey, qsaFormat) && layer.compressor->indexKey.inputSize == latent,
            at + "compressor and index key rows as stored into fp32");
    if (layer.indexer)
      check(qsaRows(layer.indexer->query, qsaFormat) && qsaRows(layer.indexer->weights, qsaFormat) &&
                layer.indexer->query.outputSize == d.indexerHeads * d.indexerHeadDimension &&
                layer.indexer->weights.outputSize == d.indexerHeads,
            at + "indexer queries and head weights rows as stored into fp32");
    if (layer.engram)
      check(blockProjection(layer.engram->kv, (MHC_STREAMS + 1) * hidden, d.engramWidth(), {(MHC_STREAMS + 1) * hidden}) &&
                layer.engram->gate.sizeBytes() == uint64_t{MHC_STREAMS} * hidden * 4,
            at + "Engram projection of its gathered rows into a key per stream and a value, and F32 gate weights");
    check(layer.attentionMix.fn.sizeBytes() == uint64_t{MHC_MIXES} * MHC_STREAMS * hidden * 4 &&
              layer.ffnMix.base.sizeBytes() == MHC_MIXES * 4 &&
              layer.ffn.selectionBias.sizeBytes() == uint64_t{layout.experts} * 4 &&
              layer.sinks.sizeBytes() == uint64_t{layout.attentionQueryHeads} * 4,
          at + "F32 mixes, sinks and router bias");
  }
  check(weights.finalNorm.float32 && weights.logitsProjection.destination == ops::FloatOutput::Float32 &&
            blockProjection(weights.logitsProjection, layout.vocabularySize, hidden, {layout.vocabularySize}),
        "DeepSeek-V4.1 target: F32 final norm and fp32 logits");
  // Heads 0 to 3 are the first Engram layer's, from row 0; heads 4 to 7 the
  // second's, from the first's 1009 + 1012 + 1015 + 1018 rows on.
  const model::EngramHashTables hash = weights.engramHash();
  check(hash.tokenMap.size() == layout.vocabularySize && hash.tokenMap[5] == 26 && hash.multipliers.size() == 6 &&
            hash.multipliers[1] == (int64_t{1} << 40) + 3 && hash.primes.size() == 8 && hash.primes[7] == 1030 &&
            hash.offsets.size() == 8 && hash.offsets[2] == 1009 + 1012 && hash.offsets[4] == 0 &&
            hash.offsets[5] == 1021 && weights.engramFirstRows == std::vector<uint32_t>{0, 4054} && hash.layers == 2 &&
            hash.ngram == d.engramNgram && hash.heads == d.engramHeads,
        "DeepSeek-V4.1 target: the Engram hash the metadata states, each layer's offsets from its first row");
}

// Norms of their stated epsilons, heads and their norms half split, and logits scaled by their multiplier.
void checkMuseGlimmerTarget(MetalBackend &backend, const std::filesystem::path &directory) {
  const model::MuseGlimmerLayout layout = museGlimmerLayout(256, 256, 256);
  const uint32_t hidden = layout.hiddenSize, headRows = layout.attentionHeadDimension;
  const uint32_t kvRows = layout.attentionKvHeads * headRows;
  std::vector<Tensor> tensors = museGlimmerTensors(layout, museGlimmerTypes());
  tensorNamed(tensors, "blk.1.attn_q.weight").type = kQ6_K;
  tensorNamed(tensors, "blk.2.attn_k_norm.weight").type = model::ggml::kF16;
  randomize(tensors, 2100);
  const auto target = directory / "muse-glimmer";
  std::filesystem::create_directory(target);
  writeMuseGlimmerGguf(target / "target.gguf", tensors, layout);
  model::WeightImages images(backend, "fixture");
  model::GgufTargetLoader files(backend, images, model::findTargetGgufs(target), model::ggufTargetPlan(layout));
  const model::MuseGlimmerWeights weights = model::loadTargetWeights(backend, layout, files);
  check(weights.layers.size() == layout.layers, "Muse Glimmer target: every layer");
  const std::array<uint32_t, 2> captured{1, layout.layers - 1};
  check(model::qwenTargetGeometry(weights, captured).valid(), "Muse Glimmer target: a valid target geometry");
  // A norm's F32 weights of `epsilon`, the values of the tensor `name`.
  const auto norm = [&](const ops::NormWeights &read, const std::string &name, double epsilon) {
    const std::vector<uint8_t> &values = tensorNamed(tensors, name).data;
    return read.float32 && read.epsilon == epsilon && read.buffer.sizeBytes() >= values.size() &&
           !std::memcmp(read.buffer.contents(), values.data(), values.size());
  };
  // As stored, or half split from adjacent pairs.
  const auto headOf = [&](const Tensor &tensor, uint64_t stride, uint32_t head, bool paired) {
    std::vector<uint8_t> rows;
    for (uint32_t row = 0; row < headRows; ++row) {
      const uint32_t source = !paired ? row : row < headRows / 2 ? 2 * row : 2 * (row - headRows / 2) + 1;
      const auto at = tensor.data.begin() + (uint64_t{head} * headRows + source) * stride;
      rows.insert(rows.end(), at, at + stride);
    }
    return rows;
  };
  // Every head's rows of a projection's tensor, in heads of headOf.
  const auto headsOf = [&](const Tensor &tensor, uint32_t heads, bool paired) {
    const uint64_t stride = rowBytes(Fmt(gguf_format_of(tensor.type)), hidden);
    std::vector<uint8_t> rows;
    for (uint32_t head = 0; head < heads; ++head) {
      const std::vector<uint8_t> one = headOf(tensor, stride, head, paired);
      rows.insert(rows.end(), one.begin(), one.end());
    }
    return rows;
  };
  // Widened from F16 and half split as the head's rows they scale.
  const auto headNorm = [&](const ops::NormWeights &read, const std::string &name) {
    const Tensor &tensor = tensorNamed(tensors, name);
    const bool f16 = tensor.type == model::ggml::kF16;
    const std::vector<uint8_t> stored = headOf(tensor, f16 ? 2 : 4, 0, true);
    std::vector<float> values(headRows);
    for (uint32_t i = 0; i < headRows; ++i) {
      if (!f16) {
        std::memcpy(&values[i], stored.data() + 4 * i, 4);
        continue;
      }
      uint16_t half;
      std::memcpy(&half, stored.data() + 2 * i, 2);
      values[i] = h2f(half);
    }
    return read.float32 && read.epsilon == SPLASH_RMS_EPSILON_E5 &&
           read.buffer.sizeBytes() >= values.size() * sizeof(float) &&
           !std::memcmp(read.buffer.contents(), values.data(), values.size() * sizeof(float));
  };
  // Whether a segment's planes are the CPU reference's of `rows` in format f.
  const auto planes = [&](const ops::QuantizedSegment &segment, Fmt f, const std::vector<uint8_t> &rows) {
    const Packed expected = repack(f, rows, uint32_t(rows.size() / rowBytes(f, hidden)), hidden, nullptr);
    const auto holds = [](const splash::metal::MetalBuffer &plane, const std::vector<uint8_t> &bytes) {
      return plane.sizeBytes() >= bytes.size() && !std::memcmp(plane.contents(), bytes.data(), bytes.size());
    };
    return segment.formatId == uint32_t(f) && holds(segment.plane0, expected.w0) &&
           (!kQuantFormats[f].plane1_bytes || holds(segment.plane1, expected.w1)) &&
           holds(segment.meta, expected.meta);
  };
  for (uint32_t index = 0; index < weights.layers.size(); ++index) {
    const model::MuseGlimmerLayerWeights &layer = weights.layers[index];
    const std::string p = "blk." + std::to_string(index) + ".";
    const std::string at = "Muse Glimmer target layer " + std::to_string(index) + ": ";
    const model::QwenAttentionWeights *attention = &layer.mixer;
    check(norm(layer.inputNorm, p + "attn_norm.weight", SPLASH_RMS_EPSILON_E5) &&
              norm(layer.ffnNorm, p + "ffn_norm.weight", SPLASH_RMS_EPSILON_E5) &&
              ops::normKernel("norm_rms_f32_input", layer.inputNorm, hidden) == "norm_rms_f32_input_e5_f32",
          at + "F32 norms of the target's epsilon, each its tensor's values");
    check(headNorm(attention->queryNorm, p + "attn_q_norm.weight") &&
              headNorm(attention->keyNorm, p + "attn_k_norm.weight"),
          at + "F32 q and k norms of the target's epsilon, each weight beside the half-split row it scales");
    check(norm(layer.attentionPostNorm, p + "post_attention_norm.weight", SPLASH_RMS_EPSILON_E8) &&
              norm(layer.ffnPostNorm, p + "post_ffw_norm.weight", SPLASH_RMS_EPSILON_E8) &&
              ops::normKernel("norm_rms_residual", layer.ffnPostNorm, hidden) == "norm_rms_residual_e8_f32",
          at + "F32 post norms of their own epsilon, each its tensor's values");
    const Tensor &query = tensorNamed(tensors, p + "attn_q.weight");
    const Tensor &gate = tensorNamed(tensors, p + "attn_gate.weight");
    const bool apart = query.type != gate.type;
    const std::vector<uint32_t> inputs =
        apart ? std::vector<uint32_t>{layout.attentionWidth, layout.attentionWidth, kvRows, kvRows}
              : std::vector<uint32_t>{2 * layout.attentionWidth, kvRows, kvRows};
    check(blockProjection(attention->inputProjection, layout.packedFullWidth, hidden, inputs) &&
              blockProjection(attention->outputProjection, hidden, layout.attentionWidth, {hidden}) &&
              blockProjection(layer.ffn.gate, layout.intermediateSize, hidden, {layout.intermediateSize}) &&
              blockProjection(layer.ffn.up, layout.intermediateSize, hidden, {layout.intermediateSize}) &&
              blockProjection(layer.ffn.down, hidden, layout.intermediateSize, {hidden}),
          at + "attention input segments q and gate (or q | gate) | k | v, its output and a dense FFN");
    const std::vector<uint8_t> queries = headsOf(query, layout.attentionQueryHeads, true),
                               gates = headsOf(gate, layout.attentionQueryHeads, false),
                               keys = headsOf(tensorNamed(tensors, p + "attn_k.weight"), layout.attentionKvHeads, true);
    const std::vector<ops::QuantizedSegment> &segments = attention->inputProjection.blocks().segments;
    const Fmt queryFormat = Fmt(gguf_format_of(query.type)), gateFormat = Fmt(gguf_format_of(gate.type));
    std::vector<uint8_t> both = queries;
    both.insert(both.end(), gates.begin(), gates.end());
    check(apart ? segments.size() == 4 && planes(segments[0], queryFormat, queries) &&
                      planes(segments[1], gateFormat, gates)
                : segments.size() == 3 && planes(segments[0], queryFormat, both),
          at + "the queries' planes every head's half-split query rows, then every head's gate rows" +
              (apart ? ", each of its own format" : ""));
    check(segments.size() >= 3 && planes(segments[segments.size() - 2], Fmt(GGUF_FMT_Q4K), keys),
          at + "the keys' planes their half-split rows");
  }
  // The final norm times the multiplier and the token rows' norm of 1s, as loaded and as a restore writes them again.
  const std::vector<uint8_t> &stored = tensorNamed(tensors, "output_norm.weight").data;
  const auto headNorms = [&] {
    const auto *scaled = static_cast<const float *>(weights.finalNorm.buffer.contents());
    const auto *token = static_cast<const float *>(weights.tokenNorm.buffer.contents());
    bool matches = weights.finalNorm.float32 && weights.finalNorm.epsilon == SPLASH_RMS_EPSILON_E5 &&
                   weights.tokenNorm.float32 && weights.tokenNorm.epsilon == SPLASH_RMS_EPSILON_E5 &&
                   weights.finalNorm.buffer.sizeBytes() >= stored.size() &&
                   weights.tokenNorm.buffer.sizeBytes() >= stored.size();
    for (uint32_t i = 0; matches && i < hidden; ++i) {
      float value;
      std::memcpy(&value, stored.data() + 4 * i, 4);
      matches = scaled[i] == static_cast<float>(double{value} * layout.logitMultiplier) && token[i] == 1.0F;
    }
    return matches;
  };
  check(headNorms(), "Muse Glimmer target: the final norm times the logits' multiplier, the token rows' norm of 1s");
  images.release();
  splash::test::restoreWeights(images);
  check(headNorms(), "Muse Glimmer target: restored images hold the scaled final norm and the token rows' norm");
}

// Each form loads what the GGUF of the same values does.
void checkMuseGlimmerCheckpoints(MetalBackend &backend, const std::filesystem::path &directory) {
  using model::gguf::Float16Weights;
  const model::MuseGlimmerLayout g = museGlimmerLayout(256, 256, 256);
  const auto written = [&](const std::vector<model::gguf::Image> &plans) { return digestsOf(backend, plans); };
  for (const MuseGlimmerForm form : kMuseGlimmerForms) {
    const std::string kind = weightsName(form);
    const bool bf16 = form == MuseGlimmerForm::Bf16;
    std::vector<splash::test::SyntheticTensor> tensors = museGlimmerCheckpoint(g, form);
    seedCheckpoint(tensors, 2201 + uint32_t(form));
    const auto root = directory / ("muse-glimmer-" + kind);
    splash::test::writeSyntheticShard(root / "model.safetensors", tensors);
    const auto path = directory / ("muse-glimmer-" + kind + ".gguf");
    writeMuseGlimmerGguf(path, museGlimmerConverted(g, tensors, form), g);
    {
      const model::SafetensorsCheckpoint checkpoint(root);
      model::WeightSource source(path);
      const model::GgufFile gguf(source);
      std::vector<std::string> published;
      for (const Float16Weights weights : {Float16Weights::Published, Float16Weights::Q8_0}) {
        const std::string mode = weights == Float16Weights::Q8_0 ? " under --weights auto" : " as published";
        const std::vector<std::string> images =
            written(model::safetensorsTargetPlan(g).images(checkpoint, {.weights = weights}).images);
        check(images.size() == g.layers + 2 &&
                  images == written(model::ggufTargetPlan(g).images(gguf, {.weights = weights})),
              "a " + kind + " Muse Glimmer checkpoint writes its GGUF's images" + mode);
        if (weights == Float16Weights::Q8_0)
          check((images == published) == !bf16, "a " + kind + " Muse Glimmer checkpoint writes " +
                                                     (bf16 ? "other" : "the same") + " images under --weights auto");
        published = images;
      }
    }
    model::WeightImages images(backend, "fixture");
    model::SafetensorsTargetLoader files(backend, images, root, model::safetensorsTargetPlan(g));
    const model::MuseGlimmerWeights weights = model::loadTargetWeights(backend, g, files);
    const auto uniform = [](const ops::Projection &projection) {
      return projection.blocks().segments.front().codes == ops::QuantizedSegment::Codes::Uniform;
    };
    check(uniform(weights.logitsProjection) == (form == MuseGlimmerForm::Int4),
          "only Muse's INT4 projections have uniform coefficients");
    if (form == MuseGlimmerForm::Int4) {
      const auto &head = weights.logitsProjection.blocks().segments.front();
      const std::vector<uint8_t> &scales = checkpointBytes(tensors, "lm_head.weight_scale"),
                                 &offsets = checkpointBytes(tensors, "lm_head.weight_offset");
      const auto *meta = static_cast<const uint8_t *>(head.meta.contents());
      bool own = head.meta.sizeBytes() == scales.size() + offsets.size();
      for (uint32_t row = 0, blocks = head.inputSize / 256; own && row < head.outputSize; ++row)
        for (uint32_t block = 0; block < blocks; ++block) {
          const uint64_t from = 2 * (row * blocks + block), to = 4 * quant_tile_index(row, block, blocks);
          own &= !std::memcmp(meta + to, scales.data() + from, 2) && !std::memcmp(meta + to + 2, offsets.data() + from, 2);
        }
      check(own, "Muse's INT4 keeps its checkpoint's own scales and zero points");
      model::WeightImages converted(backend, "fixture");
      model::GgufTargetLoader input(backend, converted, {path}, model::ggufTargetPlan(g));
      const auto gguf = model::loadTargetWeights(backend, g, input);
      check(bytesOf(images) == bytesOf(converted), "Muse's GGUF and INT4 load alike");
      const auto before = bytesOf(images);
      images.release();
      splash::test::restoreWeights(images);
      check(before == bytesOf(images), "restoring the INT4 images repeats the compact layout");

      // Blocks that planning does not sample: a subgroup of another scale, and a min beside a scale of 0.
      for (const bool zero : {false, true}) {
        auto mixed = museGlimmerConverted(g, tensors, form);
        uint8_t *block = tensorNamed(mixed, "blk.0.ffn_down.weight").data.data() + g.intermediateSize / 256 * 144;
        if (zero) block[0] = block[1] = 0;
        else block[4] ^= 2;
        const auto fallback = directory / (zero ? "zero-scale.gguf" : "different-subgroup.gguf");
        writeMuseGlimmerGguf(fallback, mixed, g);
        const auto load = [&] {
          model::WeightImages alternate(backend, "fixture");
          model::GgufTargetLoader files(backend, alternate, {fallback}, model::ggufTargetPlan(g));
          const auto changed = model::loadTargetWeights(backend, g, files);
          return uniform(changed.logitsProjection) || uniform(changed.layers[0].ffn.down);
        };
        bool refused = false;
        try {
          static_cast<void>(load());
        } catch (const model::MixedQ4K &) {
          refused = true;
        }
        check(refused && !load(), "a block that is not uniform loads the file again with ordinary metadata");
      }
    }
    const std::array<uint32_t, 2> captured{1, g.layers - 1};
    bool norms = weights.layers.size() == g.layers && weights.finalNorm.float32 && weights.tokenNorm.float32 &&
                 weights.finalNorm.epsilon == SPLASH_RMS_EPSILON_E5;
    for (const model::MuseGlimmerLayerWeights &layer : weights.layers)
      norms = norms && layer.inputNorm.float32 && layer.mixer.queryNorm.float32 && layer.mixer.keyNorm.float32 &&
              layer.inputNorm.epsilon == SPLASH_RMS_EPSILON_E5 &&
              layer.mixer.queryNorm.epsilon == SPLASH_RMS_EPSILON_E5 &&
              layer.attentionPostNorm.epsilon == SPLASH_RMS_EPSILON_E8 && layer.ffnPostNorm.float32;
    check(norms && model::qwenTargetGeometry(weights, captured).valid(),
          "Muse Glimmer's target loads from a " + kind + " checkpoint, its norms F32, of their epsilons");
  }
  std::vector<splash::test::SyntheticTensor> mlx = museGlimmerCheckpoint(g, MuseGlimmerForm::Mlx);
  seedCheckpoint(mlx, 2204);
  const auto mlxRoot = directory / "muse-glimmer-MLX";
  const auto prepared = [&](const auto &root, const auto &tensors) {
    splash::test::writeSyntheticShard(root / "model.safetensors", tensors);
    const model::SafetensorsCheckpoint checkpoint(root);
    return written(model::safetensorsTargetPlan(g).images(checkpoint, {}).images);
  };
  const auto canonical = prepared(mlxRoot, mlx);
  check(canonical == prepared(directory / "muse-glimmer-MLX-named", transformersNamed(mlx)) &&
            canonical == prepared(directory / "muse-glimmer-MLX-root", rootHead(mlx)),
        "Muse Glimmer's MLX head and trunk names preserve every prepared image");

  // Cover all four centered norms and the scaled final norm with independent
  // F32 values, including F16 values that would change if rounded to BF16.
  auto halfNorms = museGlimmerMlx128(g);
  seedCheckpoint(halfNorms, 2205);
  auto floatNorms = halfNorms;
  for (auto &tensor : floatNorms) {
    if (tensor.shape.size() != 1) continue;
    tensor.dtype = "F32";
    std::vector<uint8_t> data(tensor.shape[0] * sizeof(float));
    for (uint64_t i = 0; i < tensor.shape[0]; ++i) {
      uint16_t bits;
      std::memcpy(&bits, tensor.data.data() + 2 * i, 2);
      const float value = h2f(bits);
      std::memcpy(data.data() + 4 * i, &value, 4);
    }
    tensor.data = std::move(data);
  }
  check(prepared(directory / "muse-glimmer-MLX128-f16", halfNorms) ==
            prepared(directory / "muse-glimmer-MLX128-f32", floatNorms),
        "Muse Glimmer's F16 norms give the same centered and scaled images as their F32 values");
  model::WeightImages images(backend, "fixture");
  model::SafetensorsTargetLoader files(backend, images, mlxRoot, model::safetensorsTargetPlan(g));
  const model::MuseGlimmerWeights weights = model::loadTargetWeights(backend, g, files);
  check(weights.layers.size() == g.layers && weights.finalNorm.float32 &&
            model::qwenTargetGeometry(weights, std::array<uint32_t, 2>{1, g.layers - 1}).valid(),
        "Muse Glimmer's target loads from an MLX conversion, its norms F32");
  // A conversion of 8-bit queries beside a 4-bit gate in layer 1: the loader
  // reads its queries and its gate as two segments of the attention input.
  std::vector<splash::test::SyntheticTensor> mixed = museGlimmerCheckpoint(g, MuseGlimmerForm::Mlx);
  for (splash::test::SyntheticTensor &tensor : mixed)
    if (tensor.name == "language_model.model.layers.1.self_attn.q_proj.weight")
      tensor.shape = {g.attentionWidth, g.hiddenSize / 4};
  seedCheckpoint(mixed, 2205);
  const auto mixedRoot = directory / "muse-glimmer-MLX-mixed";
  splash::test::writeSyntheticShard(mixedRoot / "model.safetensors", mixed);
  model::WeightImages mixedImages(backend, "fixture");
  model::SafetensorsTargetLoader mixedFiles(backend, mixedImages, mixedRoot, model::safetensorsTargetPlan(g));
  const model::MuseGlimmerWeights mixedWeights = model::loadTargetWeights(backend, g, mixedFiles);
  check(mixedWeights.layers.size() == g.layers &&
            mixedWeights.layers[1].mixer.inputProjection.blocks().segments.size() == 4 &&
            mixedWeights.layers[0].mixer.inputProjection.blocks().segments.size() == 3,
        "Muse Glimmer's target loads an MLX conversion's 8-bit queries and 4-bit gate as two segments");
}

// The tensor data section's offset in the executor's source file: not zero, so reads must add it.
constexpr uint64_t kSourceOffset = 96;

// Whole plane tiles of rows; `windows` column windows follow one another.
struct Shape {
  uint32_t rows, K;
  model::gguf::RowOrder order;
  uint32_t windows = 1;
};

// The planes of a tensor's rows against the CPU reference's. blockNvfp4: stored as llama.cpp's NVFP4 rows.
void checkRepack(MetalBackend &backend, const std::filesystem::path &directory, Fmt f, const Shape &shape,
                 uint32_t seed, bool blockNvfp4 = false) {
  const QuantFormat &layout = kQuantFormats[f];
  const uint32_t windows = shape.windows, rows = shape.rows * windows, K = shape.K;
  const uint32_t stride = rowBytes(f, windows * K), windowBytes = rowBytes(f, K);
  std::vector<uint8_t> native = fixture(f, shape.rows, windows * K, seed);
  // llama.cpp's NVFP4 without a .scale tensor: g is 1.
  if (blockNvfp4) setTensorScales(native, f, windows * K, [](uint32_t) { return 1.0f; });
  const std::vector<uint8_t> ordered = orderedRows(native, stride, shape.order);
  std::vector<uint8_t> windowRows;
  for (uint32_t window = 0; window < windows; ++window)
    for (uint32_t row = 0; row < shape.rows; ++row) {
      const auto at = ordered.begin() + uint64_t{row} * stride + uint64_t{window} * windowBytes;
      windowRows.insert(windowRows.end(), at, at + windowBytes);
    }
  const Packed expected = repack(f, windowRows, rows, K, nullptr);
  const uint64_t plane0 = model::kWeightFileAlignment, plane1 = model::alignWeightOffset(plane0 + expected.w0.size());
  const uint64_t meta = layout.plane1_bytes ? model::alignWeightOffset(plane1 + expected.w1.size()) : plane1;
  const uint64_t bytes = model::alignWeightOffset(meta + expected.meta.size()) + model::kWeightFileAlignment;
  const std::string what = std::string("prepared ") + fmtName(f) + " rows=" + std::to_string(rows) +
                           " K=" + std::to_string(K) + (shape.order.from == UINT64_MAX ? "" : " permuted") +
                           (windows == 1 ? "" : " windows=" + std::to_string(windows)) +
                           (blockNvfp4 ? " from llama.cpp NVFP4" : "");
  const auto inputPath = directory / "repack-source";
  try {
    // A safetensors file's 16-bit values may start between two words.
    const bool halves = layout.ggml_type == model::ggml::kBF16 || layout.ggml_type == model::ggml::kF16;
    const uint64_t dataOffset = kSourceOffset + (halves ? 2 : 0);
    std::vector<uint8_t> input(dataOffset, 0);
    const std::vector<uint8_t> stored = blockNvfp4 ? blockNvfp4Rows(native, f) : native;
    input.insert(input.end(), stored.begin(), stored.end());
    splash::test::writeFile(inputPath, input);
    model::WeightSource source(inputPath);
    source.setDataOffset(dataOffset);
    model::gguf::Repack step;
    step.format = f;
    step.rows = rows;
    step.columns = K;
    step.plane0 = plane0;
    step.plane1 = layout.plane1_bytes ? plane1 : 0;
    step.meta = meta;
    for (uint32_t window = 0; window < windows; ++window) {
      model::gguf::TensorRows sources{"fixture", layout.ggml_type, 0, shape.rows, stride, shape.order, &source};
      sources.windows = windows;
      sources.window = window;
      if (blockNvfp4) {
        sources.origin = model::gguf::RowOrigin::GgufNvfp4;
        sources.fileRowBytes = uint64_t{windows} * K / 64 * kBlockNvfp4Bytes;
      }
      step.sources.push_back(sources);
    }
    model::gguf::Image plan;
    plan.bytes = bytes;
    plan.repacks.push_back(step);
    const auto image = backend.allocateBuffer(bytes, splash::metal::BufferStorage::Shared, "repack-output");
    // The writer writes every byte: none of these is left.
    std::memset(image.contents(), 0xFF, bytes);
    const auto before = backend.memoryStats();
    model::writeGgufImage(backend, image, plan);
    const auto after = backend.memoryStats();
    check(after.allocatedBytes == before.allocatedBytes, "repack releases its staging buffers");
    check(after.peakAllocatedBytes <=
              std::max(before.peakAllocatedBytes, before.allocatedBytes + 2 * model::kGgufRepackStagingBytes),
          "repack staging stays within two repack stagings");
    const auto actual = model::contentsOf(image);
    std::vector<uint8_t> reference(bytes, 0);
    std::copy(expected.w0.begin(), expected.w0.end(), reference.begin() + plane0);
    if (layout.plane1_bytes) std::copy(expected.w1.begin(), expected.w1.end(), reference.begin() + plane1);
    std::copy(expected.meta.begin(), expected.meta.end(), reference.begin() + meta);
    check(std::equal(actual.begin(), actual.end(), reference.begin(), reference.end()), what);
  } catch (const std::exception &error) {
    check(false, what + ": " + error.what());
  }
}

// A source begins partway through a file. Compare whole heads (including
// an odd number of pairs) and slices across heads to the stored row IDs.
void checkPairedHeadReads(const std::filesystem::path &directory) {
  constexpr uint64_t rowBytes = 144, offset = 19, first = 3;
  for (uint32_t head : {2u, 6u, 128u}) {
    const uint32_t rows = 3 * head;
    std::vector<uint8_t> input(offset + (first + rows) * rowBytes);
    for (size_t i = 0; i < input.size(); ++i) input[i] = uint8_t(i * 29 + i / rowBytes);
    const auto path = directory / "paired-heads";
    splash::test::writeFile(path, input);
    model::WeightSource source(path);
    model::gguf::Repack step;
    step.format = GGUF_FMT_Q4K;
    step.columns = 256;
    step.rows = rows;
    step.sources.push_back({"query", kQuantFormats[step.format].ggml_type, offset, rows, rowBytes,
                            {.pairedHeadRows = head}, &source});
    step.sources.front().first = first;
    std::vector<uint8_t> expected(rows * rowBytes), actual(rows * rowBytes);
    for (uint32_t i = 0; i < rows; ++i) {
      const uint32_t at = (i / head) * head + (2 * i) % head + (i % head >= head / 2);
      std::memcpy(expected.data() + i * rowBytes, input.data() + offset + (first + at) * rowBytes, rowBytes);
    }
    model::readRepackRows(step, 0, rows, actual.data());
    check(actual == expected, "paired heads read in order");
    model::readRepackRows(step, head - 1, head + 2, actual.data());
    check(std::equal(actual.begin(), actual.begin() + (head + 2) * rowBytes,
                     expected.begin() + (head - 1) * rowBytes), "read across partial paired heads");
    ++step.sources.front().first;
    splash::test::rejects([&] { model::readRepackRows(step, 0, rows, actual.data()); },
                          "truncated", "a truncated paired head was accepted");
  }
}

void checkExecutor(MetalBackend &backend, const std::filesystem::path &directory) {
  const Shape shapes[] = {{512, 1024, {}}, {768, 1280, {256, 16, 8, 4}}, {768, 8448, {128, 16, 8, 5}}};
  for (int s = 0; s < 3; ++s)
    for (int f = 0; f < FMT_COUNT; ++f) checkRepack(backend, directory, Fmt(f), shapes[s], 100 + 8 * s + f);
  // Widths that are no whole superblock, and an odd number of tiles and spans, which half fills the last threadgroup.
  for (int f = 0; f < FMT_COUNT; ++f)
    for (const Shape &shape : {Shape{192, 320, {}}, Shape{64, 64, {}}, Shape{192, 640, {}}, Shape{64, 128, {}},
                               Shape{192, 384, {}}})
      if (shape.K % 256 && shape.K % model::ggufColumnUnit(kQuantFormats[f]) == 0)
        checkRepack(backend, directory, Fmt(f), shape, 300 + f + shape.K);
  // Several bounded row batches.
  for (Fmt format : {Q3K, Q80}) checkRepack(backend, directory, format, {8704, 2048, {}}, 741);
  // Column windows, permuted rows too.
  for (int f = 0; f < FMT_COUNT; ++f)
    if (512 % model::ggufColumnUnit(kQuantFormats[f]) == 0) {
      checkRepack(backend, directory, Fmt(f), {2048, 512, {}, 2}, 500 + f);
      checkRepack(backend, directory, Fmt(f), {768, 512, {256, 16, 8, 4}, 3}, 600 + f);
    }
  checkRepack(backend, directory, NVFP4, {2048, 512, {}, 2}, 744, true);
  checkRepack(backend, directory, NVFP4, {768, 512, {256, 16, 8, 4}, 3}, 745, true);
  // llama.cpp's NVFP4 rows that are not whole 256-element blocks (an expert down projection of 1152
  // inputs) as NVFP4's form of 64-element blocks.
  checkRepack(backend, directory, NVFP464, {256, 1152, {}}, 746, true);
}

// Chunk i is staged while chunk i - 1's command runs, and submitted after it. A stage that throws submits nothing more.
void checkPipelineOrder() {
  std::vector<std::string> events;
  struct Ticket {
    std::vector<std::string> *events;
    size_t chunk;
    bool ended = false;
    Ticket(std::vector<std::string> *events, size_t chunk) : events(events), chunk(chunk) {}
    Ticket(Ticket &&other) noexcept : events(std::exchange(other.events, nullptr)), chunk(other.chunk),
                                      ended(other.ended) {}
    Ticket &operator=(Ticket &&) = delete;
    ~Ticket() {
      if (events && !ended) events->push_back("destroy " + std::to_string(chunk));
    }
    int wait() {
      ended = true;
      events->push_back("wait " + std::to_string(chunk));
      return 0;
    }
  };
  const auto run = [&](size_t count, size_t failing) {
    events.clear();
    try {
      model::pipelineChunks(
          count,
          [&](size_t chunk, unsigned buffer) {
            events.push_back("stage " + std::to_string(chunk) + " in " + std::to_string(buffer));
            if (chunk == failing) throw std::runtime_error("stage failed");
          },
          [&](size_t chunk, unsigned buffer) {
            events.push_back("submit " + std::to_string(chunk) + " from " + std::to_string(buffer));
            return Ticket(&events, chunk);
          });
    } catch (const std::runtime_error &) {
      events.push_back("failed");
    }
  };
  run(3, SIZE_MAX);
  check(events == std::vector<std::string>{"stage 0 in 0", "submit 0 from 0", "stage 1 in 1", "wait 0",
                                           "submit 1 from 1", "stage 2 in 0", "wait 1", "submit 2 from 0", "wait 2"},
        "the next chunk is staged while the last chunk's command runs, one command in flight");
  run(3, 2);
  check(events == std::vector<std::string>{"stage 0 in 0", "submit 0 from 0", "stage 1 in 1", "wait 0",
                                           "submit 1 from 1", "stage 2 in 0", "destroy 1", "failed"},
        "a stage that fails ends the command in flight by its ticket and submits no other");
  run(0, SIZE_MAX);
  check(events.empty(), "no chunk, no command");
}

// The load names the truncation and gives its memory back once the first chunk's command ended.
void checkFailedLoad(MetalBackend &backend, const std::filesystem::path &directory) {
  const Fmt f = Q80;
  const uint32_t rows = 32768, K = 2048; // 71 MB of rows: three chunks of the 32 MiB staging
  const QuantFormat &layout = kQuantFormats[f];
  const uint64_t stride = rowBytes(f, K);
  const std::vector<uint8_t> native = fixture(f, rows, K, 901);
  const auto path = directory / "truncated-source";
  std::vector<uint8_t> input(kSourceOffset, 0);
  input.insert(input.end(), native.begin(), native.begin() + native.size() / 2);
  splash::test::writeFile(path, input);
  model::WeightSource source(path);
  source.setDataOffset(kSourceOffset);
  const auto planes = model::ggufPlaneBytes(layout, rows, K);
  auto plan = std::make_shared<model::gguf::Image>();
  plan->name = "truncated.bin";
  model::gguf::Repack step;
  step.format = f;
  step.rows = rows;
  step.columns = K;
  step.plane0 = model::kWeightFileAlignment;
  step.plane1 = 0;
  step.meta = model::alignWeightOffset(step.plane0 + planes.plane0);
  step.sources.push_back({"fixture", layout.ggml_type, 0, rows, stride, {}, &source});
  plan->repacks.push_back(step);
  plan->bytes = model::alignWeightOffset(step.meta + planes.meta) + model::kWeightFileAlignment;
  plan->residentBytes = plan->bytes;
  model::WeightImages images(backend, "fixture");
  const uint64_t before = backend.memoryStats().allocatedBytes;
  std::string error;
  try {
    static_cast<void>(model::loadImage(backend, images, "", plan, [] {}));
  } catch (const std::exception &failure) {
    error = failure.what();
  }
  check(error.find("truncated") != std::string::npos, "a source truncated inside the second chunk fails the load");
  check(images.contents().empty(), "a load that failed keeps no image");
  check(backend.memoryStats().allocatedBytes == before, "a load that failed gives back its image and stagings");
}

// Two layers compete for exactly one layer's slots. Different words and
// metadata make a stale hit observable even at the same slot.
void checkOqhStreaming(MetalBackend &backend, ops::MoeShape shape, ops::BlockMoeWeights a,
                       const model::gguf::StreamedExperts &source, ops::BlockMoeWeights b,
                       const model::gguf::StreamedExperts &secondSource) {
  using splash::test::require;
  const uint32_t h = shape.hiddenSize, count = shape.experts;
  // Each row selects its own expert and its neighbor, visiting every slot.
  std::vector<float> router(count * h);
  for (uint32_t i = 0; i < count; ++i) {
    router[i * h + i] = 2;
    router[i * h + (i + 1) % count] = 1;
  }
  shape.trellisExperts = true;
  const ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);
  a.router = moe_fixture::floatSegment(backend, router, count, h);
  b.router = a.router;
  const auto run = [&](const ops::BlockMoeWeights &w, bool decode, bool partial = false) {
    const uint32_t rows = decode ? count : 33;
    const auto plan = plans.moe(shape, ops::QuantizedSegment::kFloat32, rows,
                                decode ? ops::StepKind::Decode : ops::StepKind::Prefill);
    moe_fixture::Buffers buffers;
    moe_fixture::allocate(backend, buffers, plan);
    auto &m = buffers.moe;
    std::vector<float> x(plan.inputRows() * h);
    for (uint32_t row = 0; row < rows; ++row) x[row * h + row % count] = 1;
    m.input = moe_fixture::bfloatBuffer(backend, x, "input");
    m.residual = moe_fixture::zeros(backend, rows * h * 2, "residual");
    m.output = moe_fixture::zeros(backend, rows * h * 2, "output");
    if (decode) {
      const uint32_t first = partial ? 2 : rows / 2;
      const SplashLaneRows lanes[]{{0, first}, {first, partial ? 1u : rows / 2}};
      m.lanes = 2;
      m.laneRows = moe_fixture::upload(backend, lanes, sizeof(lanes), "lanes");
    }
    splash::metal::CommandGraph graph;
    splash::test::addMoeStep(graph, m, w, plan);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const auto *bits = static_cast<const uint16_t *>(m.output.contents());
    for (uint32_t i = 0; i < rows * h; ++i) require((bits[i] & 0x7f80) != 0x7f80, "nonfinite oQh expert");
    return std::vector<uint16_t>(bits, bits + rows * h);
  };
  const auto verify = [&](const ops::BlockMoeWeights &w, const ops::BlockMoeWeights &reference) {
    const auto *table = static_cast<const uint32_t *>(w.slotTable.contents());
    const auto &planes = *w.chunks.planes();
    require(planes.size() == MOE_EXPERT_CHUNK_ADDRESSES, "expected a single oQh chunk");
    for (uint32_t e = 0; e < count; ++e) {
      require(table[e] < count, "missing routed oQh expert");
      size_t index = 0;
      for (const auto *p : {&reference.gate.routed, &reference.up.routed, &reference.down.routed})
        for (const auto *plane : {&p->plane0, &p->plane1, &p->meta}) {
          const auto bytes = plane->sizeBytes() / count;
          const auto *got = static_cast<const uint8_t *>(planes[index++].contents()) + table[e] * bytes;
          const auto *want = static_cast<const uint8_t *>(plane->contents()) + e * bytes;
          require(!std::memcmp(got, want, bytes), "wrong oQh slot words, signs or scales");
        }
    }
  };
  model::StreamedBlocks blocks;
  blocks.blocks = {source};
  const auto readers = std::make_shared<model::SsdReaders>(2);
  const auto options = [&] {
    return model::ExpertStoreOptions{.memoryBytes = model::ExpertStore::minimumBytes(blocks, shape), .readers = readers};
  };
  const auto expected = run(a, true);
  require(expected != run(b, true), "oQh fixture cannot distinguish layers");
  {
    model::ExpertStore fixed(backend, blocks, shape, options());
    auto lone = a;
    fixed.bind(0, lone);
    require(!lone.stream && run(lone, true) == expected, "fixed oQh slots differ from resident experts");
    verify(lone, a);
  }
  blocks.blocks.push_back(secondSource);
  model::ExpertStore store(backend, blocks, shape, options());
  auto first = a, second = b;
  store.bind(0, first);
  store.bind(1, second);
  require(first.stream && second.stream && store.stats().slots == count, "oQh fixture must recycle slots");
  const auto step = [&](bool layerB, bool decode, bool cold) {
    const auto &w = layerB ? second : first, &ref = layerB ? b : a;
    const auto before = store.stats().uses[decode];
    require(run(w, decode) == run(ref, decode), "streamed oQh differs from resident experts");
    verify(w, ref);
    const auto after = store.stats().uses[decode];
    require(after.routed - before.routed == count && after.read - before.read == (cold ? count : 0),
            "wrong oQh expert cache hits");
  };
  // Rows 0 to 2, lanes of two rows and one, route experts 7, 0, 1 and 2.
  // The full batch must reuse those slots and fetch the remaining four.
  require(run(first, true, true) == run(a, true, true) && store.stats().uses[1].read == 4, "partial oQh decode");
  require(run(first, true) == expected && store.stats().uses[1].read == count, "mixed hits and misses");
  step(false, true, false);
  step(true, false, true);
  step(true, true, false);
  step(false, false, true);
  store.release();
  splash::test::restoreWeights(store);
  step(false, true, true);
}

// Split a fused projection for every expert and a QSA projection for the
// float path. Ordinal source words distinguish stripes, matrices and slices.
void checkOqhImage(MetalBackend &backend, const std::filesystem::path &directory) {
  auto [g, root, manifest] = splash::test::oqhTarget(directory, 8);
  const auto planner = model::safetensorsTargetPlan(g);
  model::WeightImages images(backend, "fixture");
  model::SafetensorsTargetLoader loader(backend, images, root, planner, {}, {},
                                        model::gguf::Float16Weights::Published, manifest);
  const model::BlockTargetFormat format{.float32Norms = loader.float32Norms(), .rmsEpsilon = g.rmsEpsilon};
  const model::MoeExperts experts{.resident = model::residentExpertSlots(backend, g.experts)};
  auto firstLayer = loader.layer(0);
  static_cast<void>(format.norm(firstLayer, g.hiddenSize, "input-norm"));
  const auto mixer = model::readQwenMixer(firstLayer, format, g, false);
  const auto &input = std::get<model::QwenGdnWeights>(mixer).inputProjection;
  const auto &segments = input.blocks().segments;
  check(segments.size() == 3 && segments[0].isTrellis() && segments[1].isTrellis() &&
            segments[2].isFloat() && segments[2].formatId == ops::QuantizedSegment::kFloat32 &&
            segments[2].columnOffset == 1536 && segments[2].outputSize == 16,
        "a trellis GDN keeps matching affine beta and alpha as one float segment");
  static_cast<void>(format.norm(firstLayer, g.hiddenSize, "post-attention-norm"));
  check(!model::readMoeBlock(firstLayer, g, experts, 0).chunks.empty(), "ordinary MLX experts keep GGUF chunks");
  firstLayer.finish();
  const auto readLayer = [&](model::SafetensorsTargetLoader &target) {
    auto file = target.layer(1);
    static_cast<void>(format.norm(file, g.hiddenSize, "input-norm"));
    static_cast<void>(model::readQwenAttention(file, format, g));
    const auto query = model::readFloatSegment(file, "query"), key = model::readFloatSegment(file, "key");
    for (const char *norm : {"q-norm", "k-norm"}) static_cast<void>(format.norm(file, 128, norm));
    static_cast<void>(format.norm(file, g.hiddenSize, "post-attention-norm"));
    const auto ffn = model::readMoeBlock(file, g, experts, 1);
    check(!ffn.chunks.empty() && file.finish().formats.find("oqh3/24") != std::string::npos,
          "oQh binds resident expert chunks and identifies the code in the weight manifest");
    return std::tuple{query, key, ffn};
  };
  const auto [query, key, ffn] = readLayer(loader);
  const auto verify = [](const ops::QuantizedSegment &s, uint32_t count, uint32_t rows, uint32_t first,
                         uint32_t n, uint32_t k, TrellisCode code, uint32_t firstWord, bool shared) {
    check(s.isTrellis() && s.trellisCode == code && s.inputSize == k && s.outputSize == count * rows &&
              s.rotIn == k && s.rotOut == 128 && s.plane0.sizeBytes() == count * rows * k / 256 * code * 4 &&
              s.plane1.sizeBytes() == count * (k + rows) / 8 && s.meta.sizeBytes() == count * rows * 4,
          "oQh descriptor and compact plane sizes");
    const auto *words = static_cast<const uint32_t *>(s.plane0.contents());
    const auto *signs = static_cast<const uint32_t *>(s.plane1.contents());
    const auto *scales = static_cast<const float *>(s.meta.contents());
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t at = i * n + first, base = i * (k + rows) / 32;
      // The first two FITQ words of each tile are adjacent in the source
      // uint4 and four words apart in the prepared image for both widths.
      for (uint32_t tile = 0; tile < k / 16; ++tile) {
        const auto *group = words + i * rows * k / 256 * code + tile / 4 * 4 * code;
        const uint32_t word = at * k / 256 * code + firstWord * (k / 16) + tile * 4;
        check(group[tile % 4] == word && group[4 + tile % 4] == word + 1, "oQh interleaved K tiles");
      }
      check(signs[base] == (shared ? 0 : i * k / 32) && signs[base + k / 32] == at / 32 &&
              scales[i * rows] == at + 1 && scales[(i + 1) * rows - 1] == at + rows,
            "oQh per-matrix signs and folded scales");
    }
  };
  verify(query, 1, 512, 0, 640, 512, TrellisT6, 20, true);
  verify(key, 1, 128, 512, 640, 512, TrellisT6, 20, true);
  verify(ffn.gate.routed, g.experts, 256, 0, 512, 512, TrellisT3, 0, true);
  verify(ffn.up.routed, g.experts, 256, 256, 512, 512, TrellisT3, 0, true);
  verify(ffn.down.routed, g.experts, 512, 0, 512, 256, TrellisT4, 16, false);
  verify(ffn.up.shared, 1, 256, 256, 512, 512, TrellisT6, 20, true);
  const auto loaded = bytesOf(images);
  images.release();
  splash::test::restoreWeights(images);
  check(loaded == bytesOf(images), "oQh image restore reproduces compact bytes");
  const auto streamed = planner.images(loader.checkpoint(), {.streamExperts = true});
  auto [other, secondRoot, codes] = splash::test::oqhTarget(directory / "second", g.experts, 17);
  model::WeightImages secondImages(backend, "second");
  model::SafetensorsTargetLoader second(backend, secondImages, secondRoot, planner, {}, {},
                                       model::gguf::Float16Weights::Published, codes);
  const auto next = planner.images(second.checkpoint(), {.streamExperts = true});
  checkOqhStreaming(backend, g.moeBlockShape(), ffn, streamed.images.at(1).experts.value(),
                    std::get<2>(readLayer(second)), next.images.at(1).experts.value());
  g.indexerHeads = 3;
  splash::test::rejects([&] { model::safetensorsTargetPlan(g).images(loader.checkpoint(), {}); },
                        "model geometry", "oQh indexer with a different number of heads");
}

// Against the reference's planes of the native rows and MLX's own values.
void checkMlxSources(MetalBackend &backend, const std::filesystem::path &directory, const char *fixture) {
  for (const MlxTensor &tensor : mlxFixture(fixture)) {
    const Fmt f = tensor.format();
    const QuantFormat &layout = kQuantFormats[f];
    const uint32_t rows = tensor.rows, K = tensor.columns, groups = K / tensor.group;
    const auto root = directory / (std::string("mlx-") + fmtName(f));
    std::vector<splash::test::SyntheticTensor> shard{
        {"m.weight", "U32", {rows, K * tensor.bits / 32}, tensor.weight},
        {"m.scales", tensor.affine() ? "BF16" : "U8", {rows, groups}, tensor.scales}};
    if (tensor.affine()) shard.push_back({"m.biases", "BF16", {rows, groups}, tensor.biases});
    splash::test::writeSyntheticShard(root / "model.safetensors", shard);
    const model::SafetensorsCheckpoint checkpoint(root);
    const model::SourceTensor &codes = checkpoint.require("m.weight");
    const model::gguf::TensorRows source{
        "m", layout.ggml_type, 0, rows, rowBytes(f, K), {}, codes.file,
        {&codes, &checkpoint.require("m.scales"), tensor.affine() ? &checkpoint.require("m.biases") : nullptr},
        model::gguf::RowOrigin::Safetensors};
    const std::vector<uint8_t> native = tensor.native();
    std::vector<uint8_t> tile = native;
    tile.resize(size_t(QUANT_TILE_ROWS) * rowBytes(f, K), 0);
    const Packed expected = repack(f, tile, QUANT_TILE_ROWS, K, nullptr);

    model::gguf::ImageBuilder builder("mlx.bin", 0, 0);
    model::gguf::Repack planes = builder.planes(f, QUANT_TILE_ROWS, K, "m");
    planes.sources.push_back(source);
    const model::gguf::Repack step = planes;
    builder.repack(std::move(planes));
    const uint64_t nativeAt = builder.section(native.size());
    builder.copyAt(nativeAt, source, model::gguf::Conversion::None);
    const uint64_t valuesAt = builder.section(tensor.values.size());
    builder.copyAt(valuesAt, source, model::gguf::Conversion::DequantizeToFloat32);
    const model::gguf::Image plan = builder.finish();
    const auto image = backend.allocateBuffer(plan.bytes, splash::metal::BufferStorage::Shared, "mlx-image");
    model::writeGgufImage(backend, image, plan);
    const auto actual = model::contentsOf(image);
    const auto holds = [&](uint64_t at, const std::vector<uint8_t> &bytes) {
      return at + bytes.size() <= actual.size() && std::equal(bytes.begin(), bytes.end(), actual.begin() + at);
    };
    const std::string name = std::string("MLX ") + (tensor.affine() ? "" : tensor.mode + " as ") + fmtName(f);
    check(holds(step.plane0, expected.w0) && (!layout.plane1_bytes || holds(step.plane1, expected.w1)) &&
              holds(step.meta, expected.meta),
          name + ": planes from its codes and scales");
    check(holds(nativeAt, native), name + ": the token gather's native rows");
    // The tensor as two column windows (a shared expert's down projection in
    // its slices): window 1's rows after window 0's, from whole rows read.
    if ((K / 2) % model::ggufColumnUnit(layout) == 0) {
      const uint64_t stride = rowBytes(f, K), half = rowBytes(f, K / 2);
      std::vector<uint8_t> windowRows;
      for (uint64_t window = 0; window < 2; ++window)
        for (uint64_t row = 0; row < rows; ++row) {
          const auto at = native.begin() + static_cast<std::ptrdiff_t>(row * stride + window * half);
          windowRows.insert(windowRows.end(), at, at + static_cast<std::ptrdiff_t>(half));
        }
      windowRows.resize(size_t(2 * QUANT_TILE_ROWS) * half, 0);
      const Packed windowed = repack(f, windowRows, 2 * QUANT_TILE_ROWS, K / 2, nullptr);
      model::gguf::ImageBuilder windowBuilder("mlx-windows.bin", 0, 0);
      model::gguf::Repack windowPlanes = windowBuilder.planes(f, 2 * QUANT_TILE_ROWS, K / 2, "m");
      for (uint32_t window = 0; window < 2; ++window) {
        model::gguf::TensorRows slice = source;
        slice.windows = 2;
        slice.window = window;
        windowPlanes.sources.push_back(slice);
      }
      const model::gguf::Repack windowStep = windowPlanes;
      windowBuilder.repack(std::move(windowPlanes));
      const model::gguf::Image windowPlan = windowBuilder.finish();
      const auto windowImage = backend.allocateBuffer(windowPlan.bytes, splash::metal::BufferStorage::Shared,
                                                      "mlx-windows-image");
      model::writeGgufImage(backend, windowImage, windowPlan);
      const auto written = model::contentsOf(windowImage);
      const auto windowHolds = [&](uint64_t at, const std::vector<uint8_t> &bytes) {
        return at + bytes.size() <= written.size() && std::equal(bytes.begin(), bytes.end(), written.begin() + at);
      };
      check(windowHolds(windowStep.plane0, windowed.w0) &&
                (!layout.plane1_bytes || windowHolds(windowStep.plane1, windowed.w1)) &&
                windowHolds(windowStep.meta, windowed.meta),
            name + ": planes of its two column windows");
    }
    // NVFP4 and permuted rows are built, the others read as stored.
    model::gguf::Repack exact = step;
    exact.rows = rows;
    const auto stored = model::storedPlanes(exact);
    const auto fileHolds = [&](const model::PlaneRows &plane, const std::vector<uint8_t> &bytes) {
      if (!plane.file || plane.rowBytes * rows != bytes.size()) return false;
      std::vector<uint8_t> read(bytes.size());
      plane.file->readFile(plane.offset, read);
      return read == bytes;
    };
    if (f == gguf_reference::NVFP4)
      check(!stored, name + ": no planes read as stored");
    else
      check(stored && fileHolds((*stored)[0], tensor.weight) && fileHolds((*stored)[1], tensor.scales) &&
                (tensor.affine() ? fileHolds((*stored)[2], tensor.biases) : !(*stored)[2].rowBytes),
            name + ": its planes as the checkpoint stores them");
    exact.sources.front().order = {0, 1, 1, 1};
    check(!model::storedPlanes(exact), name + ": permuted rows have no stored planes");
    // By value: MLX writes an mxfp4 code of -0 as -0, the kernels as +0.
    std::vector<float> expectedValues(tensor.values.size() / 4), values(expectedValues.size());
    std::memcpy(expectedValues.data(), tensor.values.data(), tensor.values.size());
    std::memcpy(values.data(), actual.data() + valuesAt, tensor.values.size());
    check(values == expectedValues, name + ": dequantized to MLX's F32 values");
  }
}

// Each 128 x 128 block's own scale, bit for bit.
void checkBlockFp8Sources(MetalBackend &backend, const std::filesystem::path &directory) {
  std::mt19937 rng(11);
  const QuantFormat &layout = kQuantFormats[FP8128];
  const uint32_t rows = 192, K = 768, blocks = K / 128, blockRows = (rows + 127) / 128, width = K / 2;
  for (const bool bfloat16 : {false, true}) {
    std::vector<uint8_t> native = makeNative(FP8128, rows, K, rng), grid;
    std::vector<float> scales(size_t(blockRows) * blocks);
    for (float &g : scales) {
      g = std::uniform_real_distribution<float>(0.00002f, 0.00012f)(rng);
      if (bfloat16) {
        const uint16_t bits = f2bf(g);
        g = bf2f(bits);
        grid.insert(grid.end(), {uint8_t(bits), uint8_t(bits >> 8)});
      } else {
        const auto *bytes = reinterpret_cast<const uint8_t *>(&g);
        grid.insert(grid.end(), bytes, bytes + 4);
      }
    }
    setBlockScales(native, FP8128, K, [&](uint32_t r, uint32_t b) { return scales[r / 128 * blocks + b]; });
    std::vector<uint8_t> values;
    std::vector<float> blockValues(size_t(rows) * K);
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t b = 0; b < blocks; ++b) {
        const uint8_t *blk = native.data() + (size_t(r) * blocks + b) * layout.block_bytes + kFp8Values;
        values.insert(values.end(), blk, blk + 128);
        for (uint32_t e = 0; e < 128; ++e)
          blockValues[size_t(r) * K + 128 * b + e] = e4m3(blk[e]) * scales[r / 128 * blocks + b];
      }
    const std::string name = std::string(bfloat16 ? "BF16" : "F32") + " block-scaled FP8";
    const auto root = directory / ("fine-grained-fp8-" + std::string(bfloat16 ? "bf16" : "f32"));
    splash::test::writeSyntheticShard(root / "model.safetensors",
                                      {{"m.weight", "F8_E4M3", {rows, K}, values},
                                       {"m.weight_scale_inv", bfloat16 ? "BF16" : "F32", {blockRows, blocks}, grid}});
    const model::SafetensorsCheckpoint checkpoint(root);
    const model::SourceTensor &weight = checkpoint.require("m.weight"), &g = checkpoint.require("m.weight_scale_inv");
    model::gguf::TensorRows source{"m", layout.ggml_type, 0, rows, rowBytes(FP8128, K), {}, weight.file, {&weight},
                                   model::gguf::RowOrigin::Safetensors};
    source.scale = {g.file, g.offset, g.bytes, 128, bfloat16, false, 1.0F, blocks};
    std::vector<float> reference;
    const Packed expected = repack(FP8128, native, rows, K, &reference);
    check(reference == blockValues, name + ": the reference's values are e4m3 times their blocks' scales");
    // Each window's rows: the native blocks of its columns.
    std::vector<uint8_t> windows;
    for (uint32_t w = 0; w < 2; ++w)
      for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t *row = native.data() + size_t(r) * rowBytes(FP8128, K) + w * rowBytes(FP8128, width);
        windows.insert(windows.end(), row, row + rowBytes(FP8128, width));
      }
    const Packed windowed = repack(FP8128, windows, 2 * rows, width, nullptr);
    constexpr uint32_t kFirst = 64;
    const Packed tail = repack(
        FP8128, std::vector<uint8_t>(native.begin() + size_t(kFirst) * rowBytes(FP8128, K), native.end()),
        rows - kFirst, K, nullptr);

    model::gguf::ImageBuilder builder("fp8128.bin", 0, 0);
    model::gguf::Repack planes = builder.planes(FP8128, rows, K, "m");
    planes.sources.push_back(source);
    const model::gguf::Repack whole = planes;
    builder.repack(std::move(planes));
    model::gguf::Repack slices = builder.planes(FP8128, 2 * rows, width, "m");
    for (uint32_t w = 0; w < 2; ++w) {
      model::gguf::TensorRows window = source;
      window.windows = 2;
      window.window = w;
      slices.sources.push_back(window);
    }
    const model::gguf::Repack sliced = slices;
    builder.repack(std::move(slices));
    model::gguf::Repack part = builder.planes(FP8128, rows - kFirst, K, "m");
    part.sources.push_back(source);
    part.sources.back().first = kFirst;
    part.sources.back().rows = rows - kFirst;
    const model::gguf::Repack later = part;
    builder.repack(std::move(part));
    const uint64_t nativeAt = builder.section(native.size());
    builder.copyAt(nativeAt, source, model::gguf::Conversion::None);
    const uint64_t valuesAt = builder.section(reference.size() * 4);
    builder.copyAt(valuesAt, source, model::gguf::Conversion::DequantizeToFloat32);
    const model::gguf::Image plan = builder.finish();
    const auto image = backend.allocateBuffer(plan.bytes, splash::metal::BufferStorage::Shared, "fp8128-image");
    model::writeGgufImage(backend, image, plan);
    const auto actual = model::contentsOf(image);
    const auto holds = [&](uint64_t at, const std::vector<uint8_t> &bytes) {
      return at + bytes.size() <= actual.size() && std::equal(bytes.begin(), bytes.end(), actual.begin() + at);
    };
    check(holds(whole.plane0, expected.w0) && holds(whole.meta, expected.meta), name + ": planes from its tensors");
    check(holds(sliced.plane0, windowed.w0) && holds(sliced.meta, windowed.meta),
          name + ": planes of two column windows, each under its blocks' scales");
    check(holds(later.plane0, tail.w0) && holds(later.meta, tail.meta),
          name + ": planes of its rows from 64 on, each under its block row's scales");
    check(holds(nativeAt, native), name + ": native rows of its block scales and values");
    std::vector<float> decoded(reference.size());
    std::memcpy(decoded.data(), actual.data() + valuesAt, decoded.size() * 4);
    check(decoded == blockValues, name + ": dequantized to e4m3 times their blocks' scales in F32");
  }
}

// Loaded and streamed alike, each value rounded once.
void checkFloat8Table(MetalBackend &backend, const std::filesystem::path &directory) {
  std::mt19937 rng(13);
  constexpr uint32_t kRows = 6;
  constexpr float kScale = 0.005126953125F;
  for (const uint32_t width : {128u, 160u}) {
    std::vector<uint8_t> codes(size_t(kRows) * width), scale(4), expected(codes.size() * 2);
    for (uint8_t &code : codes)
      do code = uint8_t(rng());
      while ((code & 0x7F) == 0x7F);
    std::memcpy(scale.data(), &kScale, 4);
    for (size_t i = 0; i < codes.size(); ++i) {
      const uint16_t bits = splash::test::floatToBf16(e4m3(codes[i]) * kScale);
      std::memcpy(expected.data() + 2 * i, &bits, 2);
    }
    const std::string name = "an FP8 table of " + std::to_string(width) + " values a row";
    const auto root = directory / ("fp8-table-" + std::to_string(width));
    splash::test::writeSyntheticShard(root / "model.safetensors", {{"t.weight", "F8_E4M3", {kRows, width}, codes},
                                                                   {"t.weight_scale", "F32", {1}, scale}});
    const model::SafetensorsCheckpoint checkpoint(root);
    const model::SourceTensor &values = checkpoint.require("t.weight"), &g = checkpoint.require("t.weight_scale");
    model::gguf::TensorRows source{"t", model::ggml::kBF16, values.offset, kRows, uint64_t{width} * 2, {},
                                   values.file};
    source.origin = model::gguf::RowOrigin::ScaledFloat8;
    source.fileRowBytes = width;
    source.scale = {g.file, g.offset, g.bytes, kRows, false, false};
    model::gguf::ImageBuilder builder("ple.bin", 0, 0);
    const uint64_t at = builder.section(expected.size());
    builder.copyAt(at, source, model::gguf::Conversion::None);
    const model::gguf::Image plan = builder.finish();
    const auto image = backend.allocateBuffer(plan.bytes, splash::metal::BufferStorage::Shared, "fp8-table");
    model::writeGgufImage(backend, image, plan);
    const auto actual = model::contentsOf(image);
    check(at + expected.size() <= actual.size() && std::equal(expected.begin(), expected.end(), actual.begin() + at),
          name + " loads as the bf16 rows of g e4m3, each rounded once");
    model::gguf::Repack rows;
    rows.format = GGUF_FMT_BF16;
    rows.rows = kRows;
    rows.columns = width;
    rows.sources = {source};
    std::vector<uint8_t> streamed(expected.size());
    model::readRepackRows(rows, 0, kRows, streamed.data());
    check(streamed == expected, name + " streams the rows it loads");
  }
}

// Model Optimizer's scale names and compressed-tensors', which stores NVFP4's inverted.
void checkFloatSources(MetalBackend &backend, const std::filesystem::path &directory) {
  std::mt19937 rng(7);
  for (const bool compressed : {false, true})
    for (const Fmt f : {NVFP4, FP8, FP8128}) {
      const QuantFormat &layout = kQuantFormats[f];
      const uint32_t rows = 96, K = 1280, blocks = K / layout.block_elements;
      // The rows padded with zero rows to whole tiles.
      const uint32_t tiled = (rows + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
      std::vector<uint8_t> native = makeNative(f, rows, K, rng);
      // compressed-tensors' g in every block: the F32 reciprocal of a global
      // scale (NVFP4), or each row's bf16 scale (FP8).
      const float global = std::uniform_real_distribution<float>(1e4f, 1e5f)(rng);
      std::vector<uint8_t> globalScale(4), rowScales(2 * rows);
      std::memcpy(globalScale.data(), &global, 4);
      for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t bits = f2bf(std::uniform_real_distribution<float>(0.0005f, 0.004f)(rng));
        std::memcpy(rowScales.data() + 2 * r, &bits, 2);
      }
      if (compressed)
        setTensorScales(native, f, K, [&](uint32_t r) {
          return f == NVFP4 ? 1.0f / global : bf2f(uint16_t(rowScales[2 * r] | rowScales[2 * r + 1] << 8));
        });
      else if (f == FP8128)   // Model Optimizer's one g for the tensor, where makeNative draws FP8_128's per block
        setTensorScales(native, f, K, [g = blockScale(native.data(), 0)](uint32_t) { return g; });
      std::vector<uint8_t> codes, scales, scale(4);
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t b = 0; b < blocks; ++b) {
          const uint8_t *blk = native.data() + (size_t(r) * blocks + b) * layout.block_bytes;
          if (f == NVFP4) {
            scales.insert(scales.end(), blk, blk + 16);
            codes.insert(codes.end(), blk + kNvfp4Codes, blk + kNvfp4Codes + 128);
          } else {
            codes.insert(codes.end(), blk + kFp8Values, blk + kFp8Values + layout.block_elements);
          }
        }
      std::memcpy(scale.data(), native.data() + (f == NVFP4 ? kNvfp4Scale : 0), 4);
      const std::string convention = compressed ? "compressed-tensors" : "Model Optimizer";
      const auto root = directory / ((compressed ? "compressed-tensors-" : "modelopt-") + std::string(fmtName(f)));
      using splash::test::SyntheticTensor;
      const std::vector<SyntheticTensor> shard =
          f == NVFP4 && compressed ? std::vector<SyntheticTensor>{{"m.weight_packed", "U8", {rows, K / 2}, codes},
                                                                  {"m.weight_scale", "F8_E4M3", {rows, K / 16}, scales},
                                                                  {"m.weight_global_scale", "F32", {1}, globalScale}}
          : f == NVFP4 ? std::vector<SyntheticTensor>{{"m.weight", "U8", {rows, K / 2}, codes},
                                                      {"m.weight_scale", "F8_E4M3", {rows, K / 16}, scales},
                                                      {"m.weight_scale_2", "F32", {}, scale}}
          : compressed ? std::vector<SyntheticTensor>{{"m.weight", "F8_E4M3", {rows, K}, codes},
                                                      {"m.weight_scale", "BF16", {rows, 1}, rowScales}}
                       : std::vector<SyntheticTensor>{{"m.weight", "F8_E4M3", {rows, K}, codes},
                                                      {"m.weight_scale", "F32", {}, scale}};
      splash::test::writeSyntheticShard(root / "model.safetensors", shard);
      const model::SafetensorsCheckpoint checkpoint(root);
      const model::SourceTensor &weight = checkpoint.require(f == NVFP4 && compressed ? "m.weight_packed" : "m.weight");
      const model::SourceTensor &g = checkpoint.require(fp8(f)      ? "m.weight_scale"
                                                        : compressed ? "m.weight_global_scale"
                                                                     : "m.weight_scale_2");
      model::gguf::TensorRows source{"m", layout.ggml_type, 0, rows, rowBytes(f, K), {}, weight.file,
                                     {&weight, f == NVFP4 ? &checkpoint.require("m.weight_scale") : nullptr},
                                     model::gguf::RowOrigin::Safetensors};
      // compressed-tensors' NVFP4 holds 1 / g, and its FP8 each row's g.
      source.scale = {g.file, g.offset, g.bytes, compressed && fp8(f) ? 1 : rows, g.dtype == "BF16",
                      compressed && f == NVFP4};
      std::vector<uint8_t> tile = native;
      tile.resize(size_t(tiled) * rowBytes(f, K), 0);
      std::vector<float> reference;
      const Packed expected = repack(f, tile, tiled, K, &reference);
      reference.resize(size_t(rows) * K);

      model::gguf::ImageBuilder builder("float.bin", 0, 0);
      model::gguf::Repack planes = builder.planes(f, tiled, K, "m");
      planes.sources.push_back(source);
      const model::gguf::Repack step = planes;
      builder.repack(std::move(planes));
      const uint64_t nativeAt = builder.section(native.size());
      builder.copyAt(nativeAt, source, model::gguf::Conversion::None);
      const uint64_t valuesAt = builder.section(reference.size() * 4);
      builder.copyAt(valuesAt, source, model::gguf::Conversion::DequantizeToFloat32);
      const model::gguf::Image plan = builder.finish();
      const auto image = backend.allocateBuffer(plan.bytes, splash::metal::BufferStorage::Shared, "float-image");
      model::writeGgufImage(backend, image, plan);
      const auto actual = model::contentsOf(image);
      const auto holds = [&](uint64_t at, const std::vector<uint8_t> &bytes) {
        return at + bytes.size() <= actual.size() && std::equal(bytes.begin(), bytes.end(), actual.begin() + at);
      };
      const std::string name = convention + " " + fmtName(f);
      check(holds(step.plane0, expected.w0) && holds(step.meta, expected.meta), name + ": planes from its tensors");
      check(holds(nativeAt, native), name + ": native rows of its scales, tensor scale and codes");
      std::vector<float> values(reference.size());
      std::memcpy(values.data(), actual.data() + valuesAt, values.size() * 4);
      check(values == reference, name + ": dequantized to its F32 values");
    }
  // RMSNorm weights a transformers checkpoint stores 1 below the norm's: the F32 1 + w, exact for these bf16 values.
  std::vector<uint8_t> weights(2 * 512);
  for (size_t i = 0; i < weights.size(); i += 2) {
    const uint16_t bits = f2bf(std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng));
    std::memcpy(weights.data() + i, &bits, 2);
  }
  const auto root = directory / "centered-norm";
  splash::test::writeSyntheticShard(root / "model.safetensors", {{"n.weight", "BF16", {512}, weights}});
  const model::SafetensorsCheckpoint checkpoint(root);
  const model::SourceTensor &norm = checkpoint.require("n.weight");
  model::gguf::ImageBuilder builder("norm.bin", 0, 0);
  builder.copy({"n.weight", model::ggml::kBF16, norm.offset, 1, norm.bytes, {}, norm.file},
               model::gguf::Conversion::CenteredNorm);
  const model::gguf::Image plan = builder.finish();
  const auto image = backend.allocateBuffer(plan.bytes, splash::metal::BufferStorage::Shared, "norm-image");
  model::writeGgufImage(backend, image, plan);
  const auto actual = model::contentsOf(image);
  std::vector<float> expected(512), got(512);
  for (size_t i = 0; i < expected.size(); ++i) {
    uint16_t bits;
    std::memcpy(&bits, weights.data() + 2 * i, 2);
    expected[i] = 1.0f + bf2f(bits);
  }
  std::memcpy(got.data(), actual.data() + plan.copies.front().destination, got.size() * 4);
  check(got == expected, "transformers RMSNorm weight read as the F32 1 + w");
  // F32 weights (a looped Qwen4 adapter's norms): the F32 1 + w of each.
  std::vector<uint8_t> floats(4 * 512);
  std::vector<float> wide(512);
  for (size_t i = 0; i < wide.size(); ++i) {
    wide[i] = std::uniform_real_distribution<float>(-0.01f, 0.01f)(rng);
    expected[i] = 1.0f + wide[i];
  }
  std::memcpy(floats.data(), wide.data(), floats.size());
  const auto wideRoot = directory / "centered-norm-f32";
  splash::test::writeSyntheticShard(wideRoot / "model.safetensors", {{"n.weight", "F32", {512}, floats}});
  const model::SafetensorsCheckpoint wideCheckpoint(wideRoot);
  const model::SourceTensor &wideNorm = wideCheckpoint.require("n.weight");
  model::gguf::ImageBuilder wideBuilder("norm.bin", 0, 0);
  wideBuilder.copy({"n.weight", model::ggml::kF32, wideNorm.offset, 1, wideNorm.bytes, {}, wideNorm.file},
                   model::gguf::Conversion::CenteredNorm);
  const model::gguf::Image widePlan = wideBuilder.finish();
  const auto wideImage = backend.allocateBuffer(widePlan.bytes, splash::metal::BufferStorage::Shared, "norm-image");
  model::writeGgufImage(backend, wideImage, widePlan);
  std::memcpy(got.data(), model::contentsOf(wideImage).data() + widePlan.copies.front().destination, got.size() * 4);
  check(got == expected, "an F32 RMSNorm weight read as the F32 1 + w");
  // A loop adapter's down projection of rank 136, past a load step's bytes.
  constexpr uint64_t inputs = 16384, rank = 136;
  static_assert(inputs * rank * 2 > model::kLoadStepBytes);
  std::vector<uint16_t> stored(inputs * rank);
  for (size_t i = 0; i < stored.size(); ++i) stored[i] = f2bf(float(i % 251) - float(i / rank % 127));
  std::vector<uint8_t> storedBytes(2 * stored.size());
  std::memcpy(storedBytes.data(), stored.data(), storedBytes.size());
  const auto adapterRoot = directory / "transposed";
  splash::test::writeSyntheticShard(adapterRoot / "model.safetensors", {{"a_t", "BF16", {inputs, rank}, storedBytes}});
  const model::SafetensorsCheckpoint adapter(adapterRoot);
  const model::SourceTensor &down = adapter.require("a_t");
  model::gguf::ImageBuilder adapterBuilder("adapter.bin", 0, 0);
  adapterBuilder.copy({"a_t", model::ggml::kBF16, down.offset, inputs, 2 * rank, {}, down.file},
                      model::gguf::Conversion::TransposeToFloat32);
  const model::gguf::Image adapterPlan = adapterBuilder.finish();
  const auto adapterImage =
      backend.allocateBuffer(adapterPlan.bytes, splash::metal::BufferStorage::Shared, "adapter-image");
  model::writeGgufImage(backend, adapterImage, adapterPlan);
  std::vector<float> rows(inputs * rank);
  std::memcpy(rows.data(), model::contentsOf(adapterImage).data() + adapterPlan.copies.front().destination,
              rows.size() * 4);
  bool transposed = true;
  for (uint64_t r = 0; r < rank; ++r)
    for (uint64_t i = 0; i < inputs; ++i) transposed &= rows[r * inputs + i] == bf2f(stored[i * rank + r]);
  check(transposed, "a transposed tensor past a load step's bytes did not load as its F32 output rows");
}

// Along the rows (compressed-tensors) and along the columns (GPTQ, AWQ).
void checkIntegerSources(MetalBackend &backend, const std::filesystem::path &directory) {
  using model::gguf::IntegerLayout;
  std::mt19937 rng(11);
  constexpr uint32_t rows = 96, K = 1280, group = 128, groups = K / group;
  constexpr uint32_t tiled = (rows + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
  const char *names[] = {"compressed-tensors", "GPTQ", "AWQ"};
  for (const IntegerLayout layout : {IntegerLayout::Rows, IntegerLayout::Gptq, IntegerLayout::Awq})
    for (const uint32_t bits : {4u, 8u}) {
      if (layout == IntegerLayout::Awq && bits == 8) continue;   // AWQ packs 4 bits alone
      const Fmt f = Fmt(quant_zero_point_format_of(bits, group));
      const uint64_t perWord = 32 / bits, stride = rowBytes(f, K);
      const bool byRows = layout == IntegerLayout::Rows, awq = layout == IntegerLayout::Awq;
      const auto random = [&](const std::vector<uint64_t> &shape) {
        std::vector<uint8_t> data(4 * shape[0] * shape[1]);
        for (uint8_t &byte : data) byte = uint8_t(rng());
        return data;
      };
      std::vector<uint8_t> scales(2 * rows * groups);
      for (size_t at = 0; at < scales.size(); at += 2) {
        const uint16_t scale = f2h(std::uniform_real_distribution<float>(0.002F, 0.02F)(rng));
        std::memcpy(scales.data() + at, &scale, 2);
      }
      const std::vector<uint64_t> codeShape = byRows ? std::vector<uint64_t>{rows, K / perWord}
                                              : awq  ? std::vector<uint64_t>{K, rows / perWord}
                                                     : std::vector<uint64_t>{K / perWord, rows};
      const std::vector<uint64_t> scaleShape = byRows ? std::vector<uint64_t>{rows, groups}
                                                      : std::vector<uint64_t>{groups, rows};
      const std::vector<uint64_t> zeroShape = byRows ? std::vector<uint64_t>{rows / perWord, groups}
                                                     : std::vector<uint64_t>{groups, rows / perWord};
      const auto root = directory / (std::string("integer-") + names[int(layout)] + "-" + fmtName(f));
      splash::test::writeSyntheticShard(root / "model.safetensors", {{"m.codes", "I32", codeShape, random(codeShape)},
                                                                     {"m.scales", "F16", scaleShape, scales},
                                                                     {"m.zeros", "I32", zeroShape, random(zeroShape)}});
      const model::SafetensorsCheckpoint checkpoint(root);
      const model::SourceTensor &codes = checkpoint.require("m.codes");
      model::gguf::TensorRows source{"m", kQuantFormats[f].ggml_type, 0, rows, stride, {}, codes.file,
                                     {&codes, &checkpoint.require("m.scales")}, model::gguf::RowOrigin::Integer};
      source.safetensors.zeros = &checkpoint.require("m.zeros");
      source.safetensors.layout = layout;
      source.safetensors.group = group;
      // The loader's native rows, and the CPU reference's planes and values of them.
      model::gguf::Repack whole;
      whole.format = f;
      whole.rows = rows;
      whole.columns = K;
      whole.sources = {source};
      std::vector<uint8_t> native(rows * stride);
      model::readRepackRows(whole, 0, rows, native.data());
      std::vector<uint8_t> tile = native;
      tile.resize(size_t(tiled) * stride, 0);
      std::vector<float> values;
      const Packed expected = repack(f, tile, tiled, K, &values);

      model::gguf::ImageBuilder builder("integer.bin", 0, 0);
      model::gguf::Repack planes = builder.planes(f, tiled, K, "m");
      planes.sources.push_back(source);
      const model::gguf::Repack step = planes;
      builder.repack(std::move(planes));
      const uint64_t nativeAt = builder.section(native.size());
      builder.copyAt(nativeAt, source, model::gguf::Conversion::None);
      const uint64_t valuesAt = builder.section(uint64_t(rows) * K * 4);
      builder.copyAt(valuesAt, source, model::gguf::Conversion::DequantizeToFloat32);
      const model::gguf::Image plan = builder.finish();
      const auto image = backend.allocateBuffer(plan.bytes, splash::metal::BufferStorage::Shared, "integer-image");
      model::writeGgufImage(backend, image, plan);
      const auto actual = model::contentsOf(image);
      const auto holds = [&](uint64_t at, const void *bytes, uint64_t size) {
        return at + size <= actual.size() && !std::memcmp(actual.data() + at, bytes, size);
      };
      const std::string name = std::string(names[int(layout)]) + " " + fmtName(f);
      check(holds(step.plane0, expected.w0.data(), expected.w0.size()) &&
                (!kQuantFormats[f].plane1_bytes || holds(step.plane1, expected.w1.data(), expected.w1.size())) &&
                holds(step.meta, expected.meta.data(), expected.meta.size()),
            name + ": planes from its codes, scales and zero points");
      check(holds(nativeAt, native.data(), native.size()), name + ": the token gather's native rows");
      check(holds(valuesAt, values.data(), uint64_t(rows) * K * 4), name + ": dequantized to the reference's F32 values");
    }
}

// A .scale with one value goes into the rows' g, one with a value an expert into the expert scales.
void checkGgufNvfp4(MetalBackend &backend, const std::filesystem::path &directory) {
  std::mt19937 rng(41);
  struct Converted final {
    std::string name;
    uint32_t rows, columns, scales; // scales: the .scale tensor's values
    model::gguf::RowOrder order{};
    std::vector<uint8_t> native{};
  };
  // The planner's refusal of these tensors.
  const auto refusal = [](const std::filesystem::path &path, const std::vector<Tensor> &tensors,
                          const model::QwenTargetDimensions &g) {
    writeGguf(path, tensors, g);
    try {
      static_cast<void>(planned(path, g));
    } catch (const model::GgufError &error) {
      return std::string(error.what());
    }
    return std::string();
  };
  for (const bool moe : {false, true}) {
    SmallTarget target = smallTarget(moe);
    const model::QwenTargetDimensions &g = target.geometry;
    const uint32_t valueRows = g.gdnValueHeads * g.gdnHeadDimension;
    std::vector<Converted> tensors =
        moe ? std::vector<Converted>{{"blk.0.ffn_gate_exps.weight", g.experts * g.expertIntermediateSize, g.hiddenSize,
                                      g.experts}}
            : std::vector<Converted>{{"blk.0.ffn_up.weight", g.intermediateSize, g.hiddenSize, 1},
                                     {"blk.0.attn_qkv.weight", g.convolutionDimension, g.hiddenSize, 1,
                                      {g.convolutionDimension - valueRows, g.gdnHeadDimension, g.gdnKeyHeads,
                                       g.gdnValueHeads / g.gdnKeyHeads}}};
    for (Converted &c : tensors) {
      c.native = makeNative(NVFP4, c.rows, c.columns, rng);
      std::vector<float> scales(c.scales);
      for (float &scale : scales) scale = std::uniform_real_distribution<float>(0.5f, 2.0f)(rng);
      // A projection's rows hold its .scale as g; an experts tensor's hold 1 (its .scale is the layer's).
      setTensorScales(c.native, NVFP4, c.columns,
                      [&](uint32_t r) { return moe ? 1.0F : scales[r / (c.rows / c.scales)]; });
      Tensor &tensor = tensorNamed(target.tensors, c.name);
      tensor.type = model::ggml::kNVFP4;
      tensor.data = blockNvfp4Rows(c.native);
      std::vector<uint8_t> values(scales.size() * 4);
      std::memcpy(values.data(), scales.data(), values.size());
      target.tensors.push_back({c.name.substr(0, c.name.size() - 7) + ".scale", {c.scales}, 0, values});
    }
    std::vector<uint8_t> table;
    if (!moe) {
      Tensor &tokens = tensorNamed(target.tensors, "token_embd.weight");
      tokens.type = model::ggml::kNVFP4;
      tokens.data = table = blockNvfp4Fixture(g.vocabularySize, g.hiddenSize, 43);
    }
    const auto path = directory / (std::string(moe ? "moe" : "dense") + "-nvfp4.gguf");
    writeGguf(path, target.tensors, g);
    const auto images = planned(path, g);
    const auto prepared = preparedImages(backend, path, g);
    for (const Converted &c : tensors) {
      const model::gguf::Repack *planes = repackOf(images[0], c.name);
      const Packed expected =
          repack(NVFP4, orderedRows(c.native, rowBytes(NVFP4, c.columns), c.order), c.rows, c.columns, nullptr);
      check(planes && planes->format == GGUF_FMT_NVFP4 &&
                slice(prepared[0], planes->plane0, expected.w0.size()) == expected.w0 &&
                slice(prepared[0], planes->meta, expected.meta.size()) == expected.meta,
            "llama.cpp NVFP4 " + c.name + " prepares into the planes of its NVFP4 rows" +
                (moe ? ", g 1" : ", its .scale as g"));
    }
    if (moe) {
      // Gate's scales, then up's and down's 1s.
      const std::string scale = "blk.0.ffn_gate_exps.scale";
      const model::gguf::Copy *copy = copyOf(images[0], scale);
      std::vector<uint8_t> expected = target.data(scale);
      const std::vector<float> ones(2 * g.experts, 1.0F);
      expected.insert(expected.end(), reinterpret_cast<const uint8_t *>(ones.data()),
                      reinterpret_cast<const uint8_t *>(ones.data() + ones.size()));
      check(copy && slice(prepared[0], copy->destination, expected.size()) == expected,
            "llama.cpp NVFP4 experts' .scale prepares into the layer's expert scales, 1s for the others");
    }
    if (!moe) {
      const model::gguf::Copy *copy = copyOf(images.back(), "token_embd.weight");
      const uint64_t stride = rowBytes(NVFP4, g.hiddenSize);
      const std::vector<uint8_t> native =
          copy ? slice(prepared.back(), copy->destination, g.vocabularySize * stride) : std::vector<uint8_t>{};
      std::vector<float> values(size_t(g.vocabularySize) * g.hiddenSize);
      for (uint32_t r = 0; copy && r < g.vocabularySize; ++r)
        rowValues(NVFP4, native.data() + r * stride, g.hiddenSize, values.data() + size_t(r) * g.hiddenSize);
      check(copy && values == blockNvfp4Values(table),
            "a llama.cpp NVFP4 token table prepares into native rows of its values, each scale byte read as "
            "llama.cpp reads it");
    }
    // A .scale of another count than one, or one per expert of an experts tensor.
    const std::string scale = moe ? "blk.0.ffn_gate_exps.scale" : "blk.0.ffn_up.scale";
    std::vector<Tensor> twoValues = target.tensors;
    tensorNamed(twoValues, scale) = {scale, {2}, 0, std::vector<uint8_t>(8, 0)};
    check(refusal(path, twoValues, g).find(scale + (moe ? " must hold one F32 value per expert for "
                                                        : " must hold one F32 value for ")) != std::string::npos,
          "a .scale tensor of another count than its weight's is refused: " + scale);
    if (moe) continue;
    // A .scale beside a projection of another type, which llama.cpp would apply.
    std::vector<Tensor> beside = target.tensors;
    beside.push_back({"blk.0.ffn_gate.scale", {1}, 0, std::vector<uint8_t>{0x00, 0x00, 0x80, 0x3F}});
    check(refusal(path, beside, g).find("ffn_gate.scale (unused) in 1 layer") != std::string::npos,
          "a .scale tensor beside a projection of another type than NVFP4 is refused");
  }
}

// The release's and each MLX converter's names and layouts load what the GGUF of the same values does.
void checkInkling2Checkpoints(MetalBackend &backend, const std::filesystem::path &directory) {
  model::Inkling2LoopLayout g = inkling2EngineLayout();
  g.attentionWidth = 512;
  g.attentionQueryHeads = 4;
  g.attentionKvHeads = 1;
  g.packedFullWidth = g.queryProjectionWidth();
  g.relativeExtent = 32;
  const uint64_t hidden = g.hiddenSize, width = g.attentionWidth, kv = g.kvWidth(), rel = g.relativeWidth(),
                 heads = g.attentionQueryHeads, taps = g.convolutionTaps, tapRows = g.convolutionTapsWidth(),
                 experts = g.experts, expert = g.expertIntermediateSize, rank = g.loopGateRank,
                 vocabulary = g.vocabularySize, loops = g.loopEndLayer - g.loopFirstLayer;
  enum Naming { Release, OMlx, MlxVlm, MlxLm, kNamings };
  using Names = std::array<std::string, kNamings>;
  const Names models{"model.llm.", "model.", "model.language_model.", "language_model.model."};
  std::array<std::vector<splash::test::SyntheticTensor>, kNamings> shards;
  std::vector<Tensor> gguf;
  std::mt19937 rng(1500);
  const auto draw = [&](uint64_t count, float deviation) {
    std::normal_distribution<float> value(0.0f, deviation);
    std::vector<float> values(count);
    for (float &v : values) v = value(rng);
    return values;
  };
  // The F32 bytes of values; their BF16 bytes, to whose values they round.
  const auto floatBytes = [](const std::vector<float> &values) {
    std::vector<uint8_t> bytes(values.size() * 4);
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
  };
  const auto bfloatBytes = [](std::vector<float> &values) {
    std::vector<uint8_t> bytes(values.size() * 2);
    for (size_t i = 0; i < values.size(); ++i) {
      const uint16_t bits = f2bf(values[i]);
      values[i] = bf2f(bits);
      std::memcpy(bytes.data() + 2 * i, &bits, 2);
    }
    return bytes;
  };
  // The transpose of a [rows, columns] matrix, its rows last first with `reversed`.
  const auto transposed = [](const std::vector<float> &values, uint64_t rows, uint64_t columns, bool reversed) {
    std::vector<float> result(values.size());
    for (uint64_t r = 0; r < rows; ++r)
      for (uint64_t c = 0; c < columns; ++c)
        result[(reversed ? columns - 1 - c : c) * rows + r] = values[r * columns + c];
    return result;
  };
  const auto concat = [](std::initializer_list<const std::vector<uint8_t> *> parts) {
    std::vector<uint8_t> bytes;
    for (const std::vector<uint8_t> *part : parts) bytes.insert(bytes.end(), part->begin(), part->end());
    return bytes;
  };
  const auto prefixed = [](const Names &prefixes, const Names &names) {
    Names result;
    for (int naming = 0; naming < kNamings; ++naming) result[naming] = prefixes[naming] + names[naming];
    return result;
  };
  const auto put = [&](Naming naming, std::string name, std::string dtype, std::vector<uint64_t> shape,
                       std::vector<uint8_t> bytes) {
    shards[naming].push_back({std::move(name), std::move(dtype), std::move(shape), std::move(bytes)});
  };
  // A tensor every checkpoint holds by its own name, and the GGUF's F32 tensor of its values.
  const auto everywhere = [&](const Names &names, const std::string &dtype, const std::vector<uint64_t> &shape,
                              const std::vector<uint8_t> &bytes, const std::string &ggufName,
                              std::vector<uint64_t> dims, const std::vector<float> &values) {
    for (int naming = 0; naming < kNamings; ++naming) put(Naming(naming), names[naming], dtype, shape, bytes);
    gguf.push_back({ggufName, std::move(dims), model::ggml::kF32, floatBytes(values)});
  };
  // BF16 values may be stored transposed, `reversed` with the transpose's rows last first.
  const auto f32 = [&](const Names &names, const std::vector<uint64_t> &shape, const std::string &ggufName,
                       std::vector<uint64_t> dims, float deviation) {
    const std::vector<float> values =
        draw(std::accumulate(shape.begin(), shape.end(), uint64_t{1}, std::multiplies<>()), deviation);
    everywhere(names, "F32", shape, floatBytes(values), ggufName, std::move(dims), values);
  };
  const auto bf16 = [&](const Names &names, const std::vector<uint64_t> &shape, const std::string &ggufName,
                        uint64_t rows, uint64_t columns, float deviation, bool transpose = false,
                        bool reversed = false) {
    std::vector<float> values = draw(rows * columns, deviation);
    static_cast<void>(bfloatBytes(values));
    std::vector<float> stored = transpose ? transposed(values, rows, columns, reversed) : values;
    everywhere(names, "BF16", shape, bfloatBytes(stored), ggufName,
               rows == 1 ? std::vector<uint64_t>{columns} : std::vector<uint64_t>{columns, rows}, values);
  };
  // Each checkpoint in its converter's shape.
  const auto convolution = [&](const Names &names, uint64_t channels, const std::string &ggufName) {
    std::vector<float> values = draw(channels * taps, 0.25f);
    const std::vector<uint8_t> bytes = bfloatBytes(values);
    const std::array<std::vector<uint64_t>, kNamings> shapes{
        {{channels, 1, taps}, {channels, taps}, {channels, taps, 1}, {channels, taps, 1}}};
    for (int naming = 0; naming < kNamings; ++naming) put(Naming(naming), names[naming], "BF16", shapes[naming], bytes);
    gguf.push_back({ggufName, {taps, channels}, model::ggml::kF32, floatBytes(values)});
  };
  // A BF16 projection [rows, columns]: its values and bytes.
  const auto projection = [&](uint64_t rows, uint64_t columns) {
    std::vector<float> values = draw(rows * columns, 1.0f / std::sqrt(float(columns)));
    std::vector<uint8_t> bytes = bfloatBytes(values);
    return std::pair{std::move(values), std::move(bytes)};
  };
  // Rows select(r), r < count, of rows of rowBytes each.
  const auto pick = [](const std::vector<uint8_t> &bytes, uint64_t rowBytes, uint64_t count, auto select) {
    std::vector<uint8_t> rows;
    for (uint64_t r = 0; r < count; ++r) {
      const auto from = bytes.begin() + int64_t(select(r) * rowBytes);
      rows.insert(rows.end(), from, from + int64_t(rowBytes));
    }
    return rows;
  };
  // Each gate's BF16 bytes, by the release's name and the GGUF's.
  std::map<std::string, std::vector<uint8_t>> bfloatGates;
  // Each gate's down projection's BF16 bytes, by the GGUF's name.
  std::map<std::string, std::vector<uint8_t>> bfloatDowns;
  std::vector<float> crossQueries(2 * loops * hidden), crossKvQueries(2 * loops * hidden), messageQueries;
  for (uint32_t layer = 0; layer < g.weightLayers; ++layer) {
    const std::string l = std::to_string(layer), gp = "blk." + l + ".";
    const Names p = prefixed(models, {"layers." + l + ".", "layers." + l + ".", "layers." + l + ".", "layers." + l + "."});
    const bool full = !g.slides(layer);
    if (const uint32_t queries = g.mixerQueries(layer)) {
      Names names = prefixed(p, {"", "attn_input.query", "attention_input.query", "attention_input.query"});
      names[Release] = models[Release] + "attn_res.attn_queries." + std::to_string(layer - 1);
      f32(names, {queries, hidden}, gp + "attn_res_query.weight",
          queries == 1 ? std::vector<uint64_t>{hidden} : std::vector<uint64_t>{hidden, queries}, 0.5f);
    }
    if (!full)
      bf16(prefixed(p, {"attn_norm.weight", "attn_norm.weight", "input_layernorm.weight", "input_layernorm.weight"}),
           {hidden}, gp + "attn_norm.weight", 1, hidden, 1.0f);
    for (const std::string input : {"q", "k", "v"})
      if (full)
        bf16(prefixed(p, {input + "_input_norm.weight", input + "_input_norm.weight", input + "_input_layernorm.weight",
                          input + "_input_layernorm.weight"}),
             {hidden}, gp + "attn_" + input + "_inp_norm.weight", 1, hidden, 1.0f);
    const auto attention = [&](const char *release, const char *mlx, const std::string &ggufName, uint64_t rows,
                               uint64_t columns) {
      const std::vector<uint8_t> bytes = projection(rows, columns).second;
      put(Release, p[Release] + release + ".weight", "BF16", {rows, columns}, bytes);
      for (const Naming naming : {MlxVlm, MlxLm})
        put(naming, p[naming] + "self_attn." + mlx + ".weight", "BF16", {rows, columns}, bytes);
      gguf.push_back({gp + ggufName + ".weight", {columns, rows}, model::ggml::kBF16, bytes});
      return bytes;
    };
    const std::vector<uint8_t> q = attention("attn.wq_du", "q_proj", "attn_q", width, hidden),
                               gate = attention("attn.gate_attn", "gate_proj", "attn_gate", width, hidden),
                               relative = attention("attn.wr_du", "r_proj", "attn_rel", rel, hidden),
                               sinks = attention("attn.attn_sink_proj", "sink_proj", "attn_sink_proj", heads, hidden),
                               k = attention("attn.wk_dv", "k_proj", "attn_k", kv, hidden),
                               v = attention("attn.wv_dv", "v_proj", "attn_v", kv, hidden);
    // The tensor scale g as each converter stores one.
    {
      const std::vector<uint8_t> native = makeNative(NVFP4, uint32_t(hidden), uint32_t(width), rng);
      std::vector<uint8_t> codes, scales;
      for (uint64_t at = 0; at < native.size(); at += kQuantFormats[NVFP4].block_bytes) {
        scales.insert(scales.end(), native.begin() + int64_t(at), native.begin() + int64_t(at + kNvfp4Scale));
        codes.insert(codes.end(), native.begin() + int64_t(at + kNvfp4Codes),
                     native.begin() + int64_t(at + kQuantFormats[NVFP4].block_bytes));
      }
      const float amax = std::uniform_real_distribution<float>(0.5f, 8.0f)(rng), g = amax / 2688.0f;
      const std::string release = p[Release] + "attn.wo_ud";
      put(Release, release + ".weight", "U8", {hidden, width / 2}, codes);
      put(Release, release + ".weight_scale", "F8_E4M3", {hidden, width / 16}, scales);
      put(Release, release + ".weight_scale_2", "F32", {}, floatBytes({g}));
      for (const Naming naming : {OMlx, MlxVlm, MlxLm}) {
        const std::string module = p[naming] + (naming == OMlx ? "attn.o_proj" : "self_attn.o_proj");
        put(naming, module + ".weight", "U32", {hidden, width / 8}, codes);
        put(naming, module + ".scales", "U8", {hidden, width / 16}, scales);
        if (naming == MlxLm) put(naming, module + ".weight_scale_2", "F32", {}, floatBytes({g}));
        else put(naming, module + ".global_scale", "F32", {}, floatBytes({amax}));
      }
      gguf.push_back({gp + "attn_output.weight", {width, hidden}, model::ggml::kNVFP4, blockNvfp4Rows(native)});
      gguf.push_back({gp + "attn_output.scale", {1}, model::ggml::kF32, floatBytes({g})});
    }
    // oMLX's fused projections: a sliding layer's in_proj; a full layer's
    // q_proj, and its k_proj and v_proj with their taps' projections.
    if (!full) {
      put(OMlx, p[OMlx] + "attn.in_proj.weight", "BF16", {2 * width + 2 * kv + rel + heads, hidden},
          concat({&q, &k, &v, &relative, &gate, &sinks}));
    } else {
      const std::vector<uint8_t> kTaps = attention("attn.k_sconv.weight_proj", "k_sconv.weight_proj",
                                                   "attn_k_conv_proj", tapRows, hidden),
                                 vTaps = attention("attn.v_sconv.weight_proj", "v_sconv.weight_proj",
                                                   "attn_v_conv_proj", tapRows, hidden);
      put(OMlx, p[OMlx] + "attn.q_proj.weight", "BF16", {2 * width + rel + heads, hidden},
          concat({&q, &relative, &gate, &sinks}));
      put(OMlx, p[OMlx] + "attn.k_proj.weight", "BF16", {kv + tapRows, hidden}, concat({&k, &kTaps}));
      put(OMlx, p[OMlx] + "attn.v_proj.weight", "BF16", {kv + tapRows, hidden}, concat({&v, &vTaps}));
    }
    bf16(prefixed(p, {"attn.q_l2_clip.scale", "attn.q_scale", "self_attn.q_l2_clip.scale", "self_attn.q_scale"}),
         {heads, g.attentionHeadDimension}, gp + "attn_q_clip.weight", heads, g.attentionHeadDimension, 0.1f);
    bf16(prefixed(p, {"attn.rel_l2_clip.scale", "attn.r_scale", "self_attn.rel_l2_clip.scale", "self_attn.rel_scale"}),
         {heads, g.relativeRank}, gp + "attn_rel_clip.weight", heads, g.relativeRank, 0.1f);
    bf16(prefixed(p, {"attn.rel_logits_proj.proj", "attn.rel_proj", "self_attn.rel_logits_proj.proj",
                      "self_attn.rel_proj"}),
         {g.relativeRank, g.relativeExtent}, gp + "attn_rel_bias.weight", g.relativeExtent, g.relativeRank, 0.1f,
         true);
    for (const std::string input : {"k", "v"}) {
      const std::string sconv = "attn." + input, mlx = "self_attn." + input + "_sconv.";
      if (full)
        bf16(prefixed(p, {sconv + "_sconv.static_w", sconv + "_static", mlx + "static_weight", mlx + "static_weight"}),
             {taps, kv}, gp + "attn_" + input + "_conv.weight", kv, taps, 0.25f, true, true);
      else
        convolution(prefixed(p, {sconv + "_sconv.weight", sconv + "_conv", mlx + "conv1d.weight", mlx + "conv.weight"}),
                    kv, gp + "attn_" + input + "_conv.weight");
    }
    convolution(prefixed(p, {"attn_sconv.weight", "attn_conv", "post_attention_convolution.conv1d.weight",
                             "attn_sconv.conv.weight"}),
                hidden, gp + "attn_post_conv.weight");
    {
      Names names = prefixed(p, {"", "mlp_input.query", "mlp_input.query", "mlp_input.query"});
      names[Release] = models[Release] + "attn_res.mlp_queries." + l;
      f32(names, {hidden}, gp + "ffn_res_query.weight", {hidden}, 0.5f);
    }
    bf16(prefixed(p, {"mlp_norm.weight", "mlp_norm.weight", "post_attention_layernorm.weight",
                      "post_attention_layernorm.weight"}),
         {hidden}, gp + "ffn_norm.weight", 1, hidden, 1.0f);
    {
      // The router BF16, as the release stores it, and its rows as stored.
      std::vector<float> router = draw(experts * hidden, 0.01f);
      const std::vector<uint8_t> bytes = bfloatBytes(router);
      const Names names = prefixed(p, {"mlp.gate.weight", "mlp.router_weight", "mlp.gate.weight", "mlp.gate_weight"});
      for (int naming = 0; naming < kNamings; ++naming) put(Naming(naming), names[naming], "BF16", {experts, hidden}, bytes);
      gguf.push_back({gp + "ffn_gate_inp.weight", {hidden, experts}, model::ggml::kBF16, bytes});
    }
    f32(prefixed(p, {"mlp.gate.bias", "mlp.router_bias", "mlp.gate.e_score_correction_bias",
                     "mlp.e_score_correction_bias"}),
        {experts}, gp + "exp_probs_b.bias", {experts}, 1.0f);
    convolution(prefixed(p, {"mlp_sconv.weight", "mlp_conv", "post_mlp_convolution.conv1d.weight",
                             "mlp_sconv.conv.weight"}),
                hidden, gp + "ffn_post_conv.weight");

    // Gate rows then up rows of each expert, and its down rows; MLX's codes in U32 words.
    const bool mxfp8 = layer + g.blockResidualPeriod >= g.weightLayers;
    const uint64_t valuesPerByte = mxfp8 ? 1 : 2, group = mxfp8 ? 32 : 16;
    struct Experts final {
      Fmt format;
      std::vector<uint8_t> native, codes{}, scales{};
    };
    const auto expertRows = [&](uint64_t rows, uint64_t columns) {
      const Fmt format = mxfp8 ? MXFP8 : columns % 256 ? NVFP464 : NVFP4;
      const QuantFormat &layout = kQuantFormats[format];
      Experts result{format, makeNative(format, uint32_t(experts * rows), uint32_t(columns), rng)};
      // A block's NVFP4 scales (before its g) or MXFP8 exponent, then its codes.
      for (uint64_t at = 0; at < result.native.size(); at += layout.block_bytes) {
        const auto block = result.native.begin() + int64_t(at);
        result.scales.insert(result.scales.end(), block, block + (mxfp8 ? 1 : layout.meta_bytes - 4));
        result.codes.insert(result.codes.end(), block + layout.meta_bytes, block + layout.block_bytes);
      }
      return result;
    };
    const Experts gateUp = expertRows(2 * expert, hidden), down = expertRows(hidden, expert);
    const auto releaseExperts = [&](const std::string &module, const std::vector<uint8_t> &codes,
                                    const std::vector<uint8_t> &scales, uint64_t rows, uint64_t columns) {
      put(Release, module + "_weight", mxfp8 ? "F8_E4M3" : "U8", {experts, rows, columns / valuesPerByte}, codes);
      put(Release, module + "_weight_scale", mxfp8 ? "U8" : "F8_E4M3", {experts, rows, columns / group}, scales);
    };
    const auto mlxExperts = [&](Naming naming, const std::string &module, const std::vector<uint8_t> &codes,
                                const std::vector<uint8_t> &scales, uint64_t rows, uint64_t columns) {
      put(naming, module + ".weight", "U32", {experts, rows, columns / valuesPerByte / 4}, codes);
      put(naming, module + ".scales", "U8", {experts, rows, columns / group}, scales);
    };
    // The release's w13 interleaves gate and up a row each, as oMLX's w13
    // and mlx-vlm's gate_up_proj keep them; mlx-lm's holds them apart.
    const uint64_t gateUpCodes = gateUp.codes.size() / (experts * 2 * expert),
                   gateUpScales = gateUp.scales.size() / (experts * 2 * expert);
    const auto interleaved = [&](uint64_t r) {
      return r / (2 * expert) * 2 * expert + r % 2 * expert + r % (2 * expert) / 2;
    };
    const std::vector<uint8_t> w13 = pick(gateUp.codes, gateUpCodes, experts * 2 * expert, interleaved),
                               w13Scales = pick(gateUp.scales, gateUpScales, experts * 2 * expert, interleaved);
    releaseExperts(p[Release] + "mlp.experts.w13", w13, w13Scales, 2 * expert, hidden);
    releaseExperts(p[Release] + "mlp.experts.w2", down.codes, down.scales, hidden, expert);
    mlxExperts(OMlx, p[OMlx] + "mlp.experts.w13", w13, w13Scales, 2 * expert, hidden);
    mlxExperts(OMlx, p[OMlx] + "mlp.experts.w2", down.codes, down.scales, hidden, expert);
    mlxExperts(MlxVlm, p[MlxVlm] + "mlp.experts.gate_up_proj", w13, w13Scales, 2 * expert, hidden);
    mlxExperts(MlxVlm, p[MlxVlm] + "mlp.experts.down_proj", down.codes, down.scales, hidden, expert);
    const std::array<std::string, 2> halves{"mlp.switch_mlp.gate_proj", "mlp.switch_mlp.up_proj"};
    for (const uint64_t up : {0, 1}) {
      const auto half = [&](uint64_t r) { return r / expert * 2 * expert + up * expert + r % expert; };
      mlxExperts(MlxLm, p[MlxLm] + halves[up], pick(gateUp.codes, gateUpCodes, experts * expert, half),
                 pick(gateUp.scales, gateUpScales, experts * expert, half), expert, hidden);
    }
    mlxExperts(MlxLm, p[MlxLm] + "mlp.switch_mlp.down_proj", down.codes, down.scales, hidden, expert);
    if (mxfp8) {
      // Q8_0 in the GGUF, which has no MXFP8 type.
      gguf.push_back({gp + "ffn_gate_up_exps.weight", {hidden, 2 * expert, experts}, kQ8_0,
                      fixture(Q80, uint32_t(experts * 2 * expert), uint32_t(hidden), layer)});
      gguf.push_back({gp + "ffn_down_exps.weight", {expert, hidden, experts}, kQ8_0,
                      fixture(Q80, uint32_t(experts * hidden), uint32_t(expert), layer)});
    } else {
      // The release stores amax and its denominator, MLX amax, mlx-lm and the GGUF their quotient.
      std::uniform_real_distribution<float> amax(0.5f, 8.0f);
      std::vector<float> gateUpAmax(experts), downAmax(experts), gateUpScale(experts), downScale(experts);
      for (uint64_t e = 0; e < experts; ++e) {
        gateUpAmax[e] = amax(rng);
        downAmax[e] = amax(rng);
        gateUpScale[e] = gateUpAmax[e] / 2688.0f;
        downScale[e] = downAmax[e] / 2688.0f;
      }
      for (const auto &[module, values] : {std::pair{"mlp.experts.w13", &gateUpAmax}, {"mlp.experts.w2", &downAmax}}) {
        put(Release, p[Release] + module + "_weight_amax", "F32", {experts}, floatBytes(*values));
        put(Release, p[Release] + module + "_weight_outer_scale_denominator", "F32", {1}, floatBytes({2688.0f}));
      }
      put(OMlx, p[OMlx] + "mlp.experts.w13.global_scale", "F32", {experts}, floatBytes(gateUpAmax));
      put(OMlx, p[OMlx] + "mlp.experts.w2.global_scale", "F32", {experts}, floatBytes(downAmax));
      put(MlxVlm, p[MlxVlm] + "mlp.experts.gate_up_proj.global_scale", "F32", {experts}, floatBytes(gateUpAmax));
      put(MlxVlm, p[MlxVlm] + "mlp.experts.down_proj.global_scale", "F32", {experts}, floatBytes(downAmax));
      for (const std::string &half : halves)
        put(MlxLm, p[MlxLm] + half + ".weight_scale_2", "F32", {experts}, floatBytes(gateUpScale));
      put(MlxLm, p[MlxLm] + "mlp.switch_mlp.down_proj.weight_scale_2", "F32", {experts}, floatBytes(downScale));
      gguf.push_back({gp + "ffn_gate_up_exps.weight", {hidden, 2 * expert, experts}, model::ggml::kNVFP4,
                      blockNvfp4Rows(gateUp.native, gateUp.format)});
      gguf.push_back({gp + "ffn_gate_up_exps.scale", {experts}, model::ggml::kF32, floatBytes(gateUpScale)});
      gguf.push_back({gp + "ffn_down_exps.weight", {expert, hidden, experts}, model::ggml::kNVFP4,
                      blockNvfp4Rows(down.native, down.format)});
      gguf.push_back({gp + "ffn_down_exps.scale", {experts}, model::ggml::kF32, floatBytes(downScale)});
    }
    if (!g.schedule().isLoopLayer(layer)) continue;

    // oMLX stores the gates transposed; the release keeps two lists of message queries, mlx-vlm and mlx-lm one.
    std::vector<float> loopDown, loopGainForget;
    for (const auto &[input, controller, messageGate] :
         {std::tuple{"q", "attn", "q"}, std::tuple{"k", "k", "k"}, std::tuple{"v", "v", "v"},
          std::tuple{"ffn", "mlp", "mlp"}}) {
      std::array<std::vector<float>, 3> projections;
      for (const auto &[index, name, mlx, rows, columns] :
           {std::tuple{0, "down", "down_proj", rank, 2 * hidden}, std::tuple{1, "forget", "forget_gate_proj", hidden, rank},
            std::tuple{2, "gain", "message_gate_proj", hidden, rank}}) {
        projections[index] = draw(rows * columns, 0.1f);
        const std::vector<uint8_t> bfloat = bfloatBytes(projections[index]), bytes = floatBytes(projections[index]);
        const std::string release = p[Release] + "controllers." + controller + "." + name + "_weight",
                          converted = gp + "loop_" + input + "_ctrl_" + name + ".weight";
        put(Release, release, "F32", {rows, columns}, bytes);
        for (const Naming naming : {MlxVlm, MlxLm}) {
          const bool narrow = naming == MlxVlm && index == 0;
          put(naming, p[naming] + messageGate + "_message_gate." + mlx + ".weight", narrow ? "BF16" : "F32",
              {rows, columns}, narrow ? bfloat : bytes);
        }
        gguf.push_back({converted, {columns, rows}, model::ggml::kF32, bytes});
        bfloatGates[release] = bfloatGates[converted] = bfloat;
        if (index == 0) bfloatDowns[converted] = bfloat;
      }
      const std::vector<float> downT = transposed(projections[0], rank, 2 * hidden, false),
                               forgetT = transposed(projections[1], hidden, rank, false),
                               gainT = transposed(projections[2], hidden, rank, false);
      loopDown.insert(loopDown.end(), downT.begin(), downT.end());
      for (uint64_t r = 0; r < rank; ++r) {
        loopGainForget.insert(loopGainForget.end(), gainT.begin() + int64_t(r * hidden),
                              gainT.begin() + int64_t((r + 1) * hidden));
        loopGainForget.insert(loopGainForget.end(), forgetT.begin() + int64_t(r * hidden),
                              forgetT.begin() + int64_t((r + 1) * hidden));
      }
    }
    put(OMlx, p[OMlx] + "loop_down", "F32", {4, 2, hidden, rank}, floatBytes(loopDown));
    put(OMlx, p[OMlx] + "loop_gain_forget", "F32", {4, rank, 2 * hidden}, floatBytes(loopGainForget));
    const std::vector<float> queries = draw(4 * hidden, 0.5f);
    const uint64_t index = layer - g.loopFirstLayer;
    std::copy_n(queries.begin(), hidden, crossQueries.begin() + int64_t(2 * index * hidden));
    std::copy_n(queries.begin() + int64_t(hidden), 2 * hidden, crossKvQueries.begin() + int64_t(2 * index * hidden));
    std::copy_n(queries.begin() + int64_t(3 * hidden), hidden, crossQueries.begin() + int64_t((2 * index + 1) * hidden));
    messageQueries.insert(messageQueries.end(), queries.begin(), queries.end());
    put(OMlx, p[OMlx] + "loop_message.query", "F32", {4, hidden}, floatBytes(queries));
    gguf.push_back({gp + "loop_msg_query.weight", {hidden, 4}, model::ggml::kF32, floatBytes(queries)});
  }
  put(Release, models[Release] + "middle_cycle_cross_pass_queries", "F32", {2 * loops, hidden}, floatBytes(crossQueries));
  put(Release, models[Release] + "middle_cycle_cross_pass_kv_queries", "F32", {2 * loops, hidden},
      floatBytes(crossKvQueries));
  for (const Naming naming : {MlxVlm, MlxLm})
    put(naming, models[naming] + "message_input.query", "F32", {loops, 4, hidden}, floatBytes(messageQueries));

  // The head's norms and query, the head and the token table.
  bf16(prefixed(models, {"embed_norm.weight", "embed_norm.weight", "embed_norm.weight", "embed_norm.weight"}), {hidden},
       "token_embd_norm.weight", 1, hidden, 1.0f);
  f32(prefixed(models, {"attn_res.output_query", "final_input.query", "final_input.query", "final_input.query"}),
      {hidden}, "output_res_query.weight", {hidden}, 0.5f);
  bf16(prefixed(models, {"norm.weight", "norm.weight", "norm.weight", "norm.weight"}), {hidden}, "output_norm.weight",
       1, hidden, 1.0f);
  const std::vector<uint8_t> headBytes = projection(vocabulary, hidden).second;
  const auto [table, tableBytes] = projection(vocabulary, hidden);
  const Names headNames{models[Release] + "unembed.weight", "lm_head.weight", "lm_head.weight",
                        "language_model.lm_head.weight"};
  const Names tableNames = prefixed(models, {"embed.weight", "embed.weight", "embed_tokens.weight", "embed_tokens.weight"});
  for (int naming = 0; naming < kNamings; ++naming) {
    put(Naming(naming), headNames[naming], "BF16", {vocabulary, hidden}, headBytes);
    put(Naming(naming), tableNames[naming], "BF16", {vocabulary, hidden}, tableBytes);
  }
  gguf.push_back({"output.weight", {hidden, vocabulary}, model::ggml::kBF16, headBytes});
  gguf.push_back({"token_embd.weight", {hidden, vocabulary}, model::ggml::kBF16, tableBytes});

  const auto written = [&](const std::vector<model::gguf::Image> &plans) { return digestsOf(backend, plans); };
  // The release's and its GGUF's images as published, which the checks after
  // the two passes compare with: the Q8_0 pass writes other images.
  std::vector<std::string> publishedRelease, publishedGguf;
  const std::array<const char *, kNamings> namings{"its release's", "oMLX's", "mlx-vlm's", "mlx-lm's"};
  const auto path = directory / "inkling2.gguf";
  splash::test::writeFile(path, test_gguf::file(inkling2Metadata(g), gguf));
  using model::gguf::Float16Weights;
  for (const Float16Weights weights : {Float16Weights::Published, Float16Weights::Q8_0}) {
    const std::string mode = weights == Float16Weights::Q8_0 ? " under q8" : " as published";
    std::vector<std::string> release;
    for (int naming = 0; naming < kNamings; ++naming) {
      const auto root = directory / ("inkling2-" + std::to_string(naming));
      splash::test::writeSyntheticShard(root / "target" / "model.safetensors", shards[naming]);
      const model::SafetensorsCheckpoint checkpoint(root / "target");
      const std::vector<model::gguf::Image> plans =
          model::safetensorsTargetPlan(g).images(checkpoint, {.weights = weights}).images;
      const std::vector<std::string> digests = written(plans);
      if (naming == Release) release = digests;
      check(digests.size() == g.weightLayers + 2 && digests == release,
            std::string("an Inkling-2-Mini checkpoint in ") + namings[naming] +
                " names and layouts writes the release's images" + mode);
      // A model of it, with a draft, is sized as its plan loads it
      // (streamableWeights), as the server sizes the model it serves.
      if (naming != Release) continue;
      model::DFlashDraftLayout draft;
      draft.layers = 2;
      draft.hiddenSize = g.hiddenSize;
      draft.vocabularySize = g.vocabularySize;
      draft.dynamicSize = draft.qkvSize = 256;
      draft.attentionSize = draft.intermediateSize = draft.selectorRank = 256;
      draft.attentionHeadDimension = 64;
      draft.kvHeads = 2;
      draft.targetLayers = {1, 3};
      draft.targetLayerCount = 2;
      splash::test::writeSyntheticShard(root / "draft" / "model.safetensors", splash::test::draftTensors(draft));
      const model::ModelDescriptor descriptor =
          model::makeModelDescriptor("Inkling-2-Mini", g, draft, ops::visionLayout(g.visionTower, g.hiddenSize),
                                     model::TargetSource::Safetensors,
                                     model::VisionSource::None);
      // The fixture's F32 gates hold BF16's values.
      uint64_t planned = model::draftImageBytes(root / "draft", draft), header = planned;
      for (const model::gguf::Image &plan :
           model::safetensorsTargetPlan(g).images(checkpoint, model::readingValues({.weights = weights})).images)
        planned += model::gguf::loadedBytes(plan);
      for (const model::gguf::Image &plan : plans) header += model::gguf::loadedBytes(plan);
      check(model::streamableWeights(root, descriptor, {.weights = weights}).loadedBytes == planned &&
                planned < header,
            "an Inkling-2-Mini checkpoint is sized as its plan loads it, its F32 gates of BF16's values as BF16" +
                mode);
    }
    model::WeightSource source(path);
    const std::vector<std::string> converted =
        written(model::ggufTargetPlan(g).images(model::GgufFile(source), {.weights = weights}));
    bool same = converted.size() == release.size();
    for (size_t image = 0; same && image < converted.size(); ++image)
      same = converted[image] == release[image] ||
             (image < g.weightLayers && image + g.blockResidualPeriod >= g.weightLayers);
    check(same, "Inkling-2-Mini's release writes its GGUF's images, but its MXFP8 experts'" + mode);
    if (weights == Float16Weights::Published) {
      publishedRelease = release;
      publishedGguf = converted;
    }
  }

  // The release's own format, BF16 gates in every call: kept as stored, so
  // its images are not the F32 release's but those of its GGUF of BF16 gates.
  std::vector<splash::test::SyntheticTensor> bfloatShard = shards[Release];
  std::vector<Tensor> bfloatGguf = gguf;
  for (splash::test::SyntheticTensor &tensor : bfloatShard)
    if (const auto found = bfloatGates.find(tensor.name); found != bfloatGates.end()) {
      tensor.dtype = "BF16";
      tensor.data = found->second;
    }
  for (Tensor &tensor : bfloatGguf)
    if (const auto found = bfloatGates.find(tensor.name); found != bfloatGates.end()) {
      tensor.type = model::ggml::kBF16;
      tensor.data = found->second;
    }
  splash::test::writeSyntheticShard(directory / "inkling2-bf16-gates" / "target" / "model.safetensors", bfloatShard);
  const model::SafetensorsCheckpoint bfloatCheckpoint(directory / "inkling2-bf16-gates" / "target");
  const std::vector<std::string> kept = written(model::safetensorsTargetPlan(g).images(bfloatCheckpoint, {}).images);
  const auto bfloatPath = directory / "inkling2-bf16-gates.gguf";
  splash::test::writeFile(bfloatPath, test_gguf::file(inkling2Metadata(g), bfloatGguf));
  model::WeightSource bfloatSource(bfloatPath);
  const std::vector<std::string> keptConverted =
      written(model::ggufTargetPlan(g).images(model::GgufFile(bfloatSource), {}));
  bool keeps = kept != publishedRelease && keptConverted.size() == kept.size();
  for (size_t image = 0; keeps && image < kept.size(); ++image)
    keeps = keptConverted[image] == kept[image] ||
            (image < g.weightLayers && image + g.blockResidualPeriod >= g.weightLayers);
  check(keeps, "an Inkling-2-Mini checkpoint of BF16 gates keeps them, as its GGUF does");

  // Beside gates of other formats, BF16 gates widen to F32, so the images are the F32 GGUF's.
  std::vector<Tensor> mixedGguf = gguf;
  for (Tensor &tensor : mixedGguf)
    if (const auto found = bfloatDowns.find(tensor.name); found != bfloatDowns.end()) {
      tensor.type = model::ggml::kBF16;
      tensor.data = found->second;
    }
  const auto mixedPath = directory / "inkling2-mixed-gates.gguf";
  splash::test::writeFile(mixedPath, test_gguf::file(inkling2Metadata(g), mixedGguf));
  model::WeightSource mixedSource(mixedPath);
  check(written(model::ggufTargetPlan(g).images(model::GgufFile(mixedSource), {})) == publishedGguf,
        "an Inkling-2-Mini GGUF whose gates mix BF16 and F32 widens them to its F32 GGUF's images");

  // A look at the values loads them as BF16; one other value keeps its whole call F32.
  const std::vector<Tensor> &exactGguf = gguf;
  model::WeightSource exactSource(path);
  const model::GgufFile exactFile(exactSource);
  const model::gguf::PlanOptions reading = model::readingValues({});
  const std::vector<model::gguf::Image> exactPlans = model::ggufTargetPlan(g).images(exactFile, reading),
                                        headerPlans = model::ggufTargetPlan(g).images(exactFile, {});
  const std::string firstGate = "blk." + std::to_string(g.loopFirstLayer) + ".loop_q_ctrl_down.weight";
  const auto conversionOf = [&](const std::vector<model::gguf::Image> &plans, const std::string &name) {
    for (const model::gguf::Image &image : plans)
      if (const model::gguf::Copy *copy = copyOf(image, name)) return std::optional(copy->conversion);
    return std::optional<model::gguf::Conversion>();
  };
  check(written(exactPlans) == keptConverted &&
            conversionOf(exactPlans, firstGate) == model::gguf::Conversion::NarrowToBfloat16 &&
            conversionOf(headerPlans, firstGate) == model::gguf::Conversion::None,
        "an Inkling-2-Mini GGUF of F32 gates holding BF16's values loads them as BF16 rows, its BF16 gates' images; "
        "planned from its header alone, as stored");
  const model::SafetensorsCheckpoint exactCheckpoint(directory / ("inkling2-" + std::to_string(MlxVlm)) / "target");
  check(written(model::safetensorsTargetPlan(g).images(exactCheckpoint, reading).images) == kept,
        "an mlx-vlm Inkling-2-Mini checkpoint of F32 gates holding BF16's values beside BF16 down projections loads "
        "them all as BF16 rows, its release's BF16 gates' images");
  std::vector<Tensor> oneOther = exactGguf;
  {
    Tensor &gate = tensorNamed(oneOther, firstGate);
    const float other = 1.0f + 0x1p-10f;
    std::memcpy(gate.data.data(), &other, 4);
  }
  const auto otherPath = directory / "inkling2-one-other-gate.gguf";
  splash::test::writeFile(otherPath, test_gguf::file(inkling2Metadata(g), oneOther));
  model::WeightSource otherSource(otherPath);
  const std::vector<model::gguf::Image> otherPlans =
      model::ggufTargetPlan(g).images(model::GgufFile(otherSource), reading);
  const std::string layer = "blk." + std::to_string(g.loopFirstLayer) + ".";
  check(conversionOf(otherPlans, layer + "loop_v_ctrl_gain.weight") == model::gguf::Conversion::None &&
            conversionOf(otherPlans, layer + "loop_ffn_ctrl_gain.weight") == model::gguf::Conversion::NarrowToBfloat16,
        "an Inkling-2-Mini GGUF call of gates one of which holds another value loads them all F32, as stored; "
        "its other calls as BF16 rows");
}

// The converter's file and oQ's MLX conversion of one target write the same images, a head's updates side by side as
// oQ's rows lie, and load its blocks.
void checkNemoChonk(MetalBackend &backend, const std::filesystem::path &directory) {
  using Names = splash::test::NemoChonkFixtureNames;
  const model::NemoChonkLayout g{splash::test::nemoChonkFixtureSizes()};
  const auto root = [&](Names names) { return directory / ("nemochonk-" + std::to_string(int(names))); };
  for (const Names names : {Names::Gguf, Names::OQ}) splash::test::writeNemoChonkFixture(root(names), names);
  const model::OpenGguf gguf(model::findTargetGgufs(root(Names::Gguf)));
  const model::SafetensorsCheckpoint checkpoint(root(Names::OQ));
  for (const model::gguf::Float16Weights weights :
       {model::gguf::Float16Weights::Published, model::gguf::Float16Weights::Q8_0}) {
    // The experts, which no two containers hold in one format here, stay out of the images.
    const model::gguf::PlanOptions options = model::readingValues({.streamExperts = true, .weights = weights});
    const std::vector<std::string> converted =
        digestsOf(backend, model::ggufTargetPlan(g).images(gguf.file(), options));
    check(digestsOf(backend, model::safetensorsTargetPlan(g).images(checkpoint, options).images) == converted,
          std::string("a NemoChonk checkpoint by oQ's names writes its GGUF's images") +
              (weights == model::gguf::Float16Weights::Q8_0 ? " under --weights auto" : " as published"));
  }

  model::WeightImages images(backend, "fixture");
  model::GgufTargetLoader files(backend, images, model::findTargetGgufs(root(Names::Gguf)), model::ggufTargetPlan(g));
  const model::NemoChonkWeights weights = model::loadTargetWeights(backend, g, files);
  const auto *delta = std::get_if<model::NemoChonkDeltaWeights>(&weights.layers[0].mixer);
  const auto &convolution = checkpoint.require("language_model.model.layers.0.self_attn.conv1d.weight");
  std::vector<uint8_t> taps(convolution.bytes);
  convolution.read(0, taps);
  check(delta && delta->inputProjection.outputSize == g.deltaProduct.packedWidth &&
            !std::memcmp(delta->rule.convolution.contents(), taps.data(), taps.size()) &&
            static_cast<const float *>(delta->rule.decay.contents())[g.sizes.deltaHeads - 1] == float(-std::exp(8.0)),
        "NemoChonk target: a delta product's inputs, its filters by head and its decays");
  const auto *attention = std::get_if<model::NemoChonkAttentionWeights>(&weights.layers[2].mixer);
  check(attention && attention->indexer.query.outputSize == 512 && attention->indexer.key.outputSize == 128 &&
            attention->indexer.headWeights.outputSize == g.indexerHeads &&
            attention->indexer.headWeights.formatId == ops::QuantizedSegment::kFloat32 &&
            attention->indexer.keyNorm.bias.sizeBytes() == 128 * 2,
        "NemoChonk target: an attention's indexer, its head weights F32");
  const model::NemoChonkLayerWeights &dense = weights.layers[0], &bare = weights.layers[1], &mixing = weights.layers[2];
  check(dense.ffn && !dense.mixture && !bare.ffn && !bare.ffnRead && mixing.ffn && mixing.mixture &&
            !mixing.mixture->experts.gate.routed.outputSize &&
            mixing.mixture->experts.up.routed.formatId == splash::test::nemoChonkExpertFormats(2).first &&
            mixing.mixture->experts.down.routed.formatId == splash::test::nemoChonkExpertFormats(2).second,
        "NemoChonk target: a dense FFN, none, and a mixture of experts without a gate");
  // A store reads every expert, a GGUF's blocks as stored and a checkpoint's from their codes and scales.
  const auto streams = [&](auto &&files) {
    const std::shared_ptr<model::ExpertStore> store = model::loadTargetWeights(backend, g, files).experts;
    while (store->fillFree()) {}
    return store->whole() && store->stats().failure.empty();
  };
  const model::ExpertStoreOptions experts{.memoryBytes = 256 << 20,
                                          .readers = std::make_shared<model::SsdReaders>(model::kSsdReaders)};
  model::WeightImages storeImages(backend, "fixture"), checkpointImages(backend, "fixture");
  check(streams(model::GgufTargetLoader(backend, storeImages, model::findTargetGgufs(root(Names::Gguf)),
                                        model::ggufTargetPlan(g), {}, experts)) &&
            streams(model::SafetensorsTargetLoader(backend, checkpointImages, root(Names::OQ),
                                                   model::safetensorsTargetPlan(g), {}, experts)),
        "NemoChonk target: a store of its experts, from a GGUF and from a checkpoint");
  // The rows a streamed token table stages are those of the table as it loads.
  const auto sameRows = [&](auto &&loaded, auto &&streamed) {
    const model::NemoChonkWeights whole = model::loadTargetWeights(backend, g, loaded),
                                  staged = model::loadTargetWeights(backend, g, streamed);
    const ops::StoredRows &table = whole.tokenEmbedding.rows();
    if (!staged.streamedTable || staged.tokenEmbedding.rows().formatId != table.formatId) return false;
    const uint32_t rowBytes = staged.streamedTable->table().rowBytes;
    std::vector<uint32_t> ids(g.vocabularySize), slots(ids.size());
    for (uint32_t id = 0; id < ids.size(); ++id) ids[id] = (id * 7) % g.vocabularySize;
    std::vector<uint8_t> rows(ids.size() * uint64_t{rowBytes});
    staged.streamedTable->stage(ids, rows, slots, model::SparseRowUse::Prefill);
    return std::ranges::all_of(std::views::iota(size_t{0}, ids.size()), [&](size_t at) {
      return !std::memcmp(rows.data() + slots[at] * uint64_t{rowBytes},
                          static_cast<const uint8_t *>(table.rows.contents()) + ids[at] * uint64_t{rowBytes}, rowBytes);
    });
  };
  model::SparseRowStoreOptions table = model::streamedTableRows(g);
  table.cacheBytes = 32 << 20;
  table.readers = experts.readers;
  std::array<std::unique_ptr<model::WeightImages>, 4> each;
  for (auto &own : each) own = std::make_unique<model::WeightImages>(backend, "fixture");
  const auto ggufPath = model::findTargetGgufs(root(Names::Gguf));
  check(sameRows(model::GgufTargetLoader(backend, *each[0], ggufPath, model::ggufTargetPlan(g)),
                 model::GgufTargetLoader(backend, *each[1], ggufPath, model::ggufTargetPlan(g), table)) &&
            sameRows(model::SafetensorsTargetLoader(backend, *each[2], root(Names::OQ), model::safetensorsTargetPlan(g)),
                     model::SafetensorsTargetLoader(backend, *each[3], root(Names::OQ), model::safetensorsTargetPlan(g),
                                                    table)),
        "NemoChonk target: the rows of its streamed token table, from a GGUF and from a checkpoint");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 4) {
      std::fprintf(stderr, "usage: gguf-preparation METALLIB GOLDENS MLX_FIXTURE\n");
      return 2;
    }
    const splash::test::TemporaryDirectory directory("splash-gguf-preparation");
    const Goldens hashes = goldens(argv[2], @"gguf_images");
    MetalBackend backend(argv[1]);
    checkPairedHeadReads(directory.path());
    checkPipelineOrder();
    checkMxfp8Blocks();
    // First of the GPU's, so that the peak allocation it checks against is its own.
    checkExecutor(backend, directory.path());
    guarded("a load that fails mid-image", [&] { checkFailedLoad(backend, directory.path()); });
    guarded("preparation of the dense target", [&] { checkDense(backend, directory.path(), hashes); });
    guarded("preparation of the MoE target", [&] { checkMoe(backend, directory.path(), hashes); });
    guarded("preparation of BF16 and F16 alpha/beta", [&] { checkFloatAlphaBeta(backend, directory.path()); });
    guarded("preparation of llama.cpp's fused tensors", [&] { checkFusedTensors(backend, directory.path()); });
    guarded("preparation of 16-bit float routers, gates and norms",
            [&] {
              for (const Fmt gate : {BF16, Q80}) checkSixteenBitFloats(backend, directory.path(), gate);
            });
    guarded("preparation of quantized routers", [&] { checkQuantizedRouter(backend, directory.path()); });
    guarded("preparation of F32 tensors of BF16's values", [&] { checkBfloat16Values(backend, directory.path()); });
    guarded("preparation of BF16 experts", [&] { checkFloatExperts(backend, directory.path()); });
    guarded("preparation of quantized alpha/beta", [&] { checkQuantizedAlphaBeta(backend, directory.path()); });
    guarded("llama.cpp NVFP4", [&] { checkGgufNvfp4(backend, directory.path()); });
    guarded("the target loader", [&] {
      for (const double epsilon : {SPLASH_RMS_EPSILON, SPLASH_RMS_EPSILON_E5})
        checkDenseTarget(backend, directory.path(), epsilon);
    });
    guarded("the DeepSeek-V4.1 target loader",
            [&] { checkDeepSeekTarget(backend, directory.path(), model::ggml::kBF16, GGUF_FMT_BF16); });
    guarded("the DeepSeek-V4.1 target loader, Q8_0 compressors and indexers",
            [&] { checkDeepSeekTarget(backend, directory.path(), kQ8_0, GGUF_FMT_Q80); });
    guarded("the DeepSeek-V4.1 target loader, a Q5_K compressor gate", [&] {
      checkDeepSeekTarget(backend, directory.path(), kQ8_0, GGUF_FMT_Q80, kQ5_K, GGUF_FMT_Q5K);
    });
    guarded("the target loader on Muse Glimmer", [&] { checkMuseGlimmerTarget(backend, directory.path()); });
    guarded("Muse Glimmer's checkpoints", [&] { checkMuseGlimmerCheckpoints(backend, directory.path()); });
    guarded("oQh compact images", [&] { checkOqhImage(backend, directory.path()); });
    guarded("MLX sources", [&] { checkMlxSources(backend, directory.path(), argv[3]); });
    guarded("NVFP4 and FP8 sources", [&] { checkFloatSources(backend, directory.path()); });
    guarded("block-scaled FP8 sources", [&] { checkBlockFp8Sources(backend, directory.path()); });
    guarded("an FP8 PLE table", [&] { checkFloat8Table(backend, directory.path()); });
    guarded("integer sources", [&] { checkIntegerSources(backend, directory.path()); });
    guarded("Inkling-2-Mini's checkpoints", [&] { checkInkling2Checkpoints(backend, directory.path()); });
    guarded("NemoChonk's checkpoints", [&] { checkNemoChonk(backend, directory.path()); });
    std::printf("%s (%d failures)\n", failures ? "GGUF preparation tests FAILED" : "GGUF preparation tests passed",
                failures);
    return failures ? 1 : 0;
  }
}

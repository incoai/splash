// The GGUF image planner on the small dense and MoE targets, a rotated dense
// one, a small Flash-Next one, a small Flint one and a small Inkling-2-Mini
// one, whose family lists its images' tensors (gguf::planTargetImages): where
// each tensor goes and in which row
// order, which F32 tensors it narrows to bf16, in which 16-bit form it keeps
// a float projection's values (also a safetensors checkpoint's), where a
// streamed table's rows are, which part of a split GGUF each tensor is read
// from, and the sources it refuses; and the safetensors planner on a small
// Qwen4 target in transformers' layout and on the integer checkpoints of
// GPTQ, AWQ and compressed-tensors.
//   gguf-planner
#include "GgufFixtures.hpp"
#include "Inkling2Fixtures.hpp"
#include "TestCheckpoint.hpp"
#include "TestChecks.hpp"
#include "metal/abi/Gguf.h"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/Inkling2Loop.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/WeightStore.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <tuple>
#include <utility>

using namespace gguf_fixtures;

// The preads taken while gCountReads is set, and those of them that do not
// start on a 4 KiB block: the engine's library, linked in, reads its sources
// with pread, which this definition takes before the system's.
static std::atomic<bool> gCountReads{false};
static std::atomic<uint64_t> gReads{0}, gUnalignedReads{0};
extern "C" ssize_t pread(int descriptor, void *buffer, size_t bytes, off_t offset) {
  using Pread = ssize_t (*)(int, void *, size_t, off_t);
  static const Pread system = reinterpret_cast<Pread>(dlsym(RTLD_NEXT, "pread"));
  if (gCountReads.load(std::memory_order_relaxed)) {
    ++gReads;
    if (offset % 4096) ++gUnalignedReads;
  }
  return system(descriptor, buffer, bytes, offset);
}

namespace {

// Q8_1, a type the loader does not read.
constexpr uint32_t kQ8_1 = ggmlType("Q8_1");

// The images of the GGUF at path, planned for geometry; the planner's error
// when it refuses the file.
struct Plan {
  std::vector<model::gguf::Image> images;
  std::optional<std::string> error;
};

Plan plan(const std::filesystem::path &path, const model::QwenTargetDimensions &geometry,
          model::gguf::PlanOptions options = {}) {
  try {
    model::WeightSource source(path);
    const model::GgufFile gguf(source);
    return {model::gguf::planImages(gguf, architecture(geometry), geometry, options), std::nullopt};
  } catch (const model::GgufError &error) {
    return {{}, error.what()};
  }
}

// The same repack: format, shape and sources' rows.
bool sameRepack(const model::gguf::Repack &left, const model::gguf::Repack &right) {
  if (left.format != right.format || left.rows != right.rows || left.columns != right.columns ||
      left.sources.size() != right.sources.size())
    return false;
  for (size_t index = 0; index < left.sources.size(); ++index) {
    const model::gguf::TensorRows &a = left.sources[index], &b = right.sources[index];
    if (a.name != b.name || a.offset != b.offset || a.first != b.first || a.rows != b.rows || a.rowBytes != b.rowBytes)
      return false;
  }
  return true;
}

// With streamed experts each layer's routed experts are the repacks the
// resident plan writes, out of the image, which keeps every other section and
// declares the resident image's bytes.
bool streamsExperts(const Plan &resident, const Plan &streamed) {
  if (resident.error || streamed.error || resident.images.size() != streamed.images.size()) return false;
  for (size_t index = 0; index < resident.images.size(); ++index) {
    const model::gguf::Image &whole = resident.images[index], &image = streamed.images[index];
    // Either declares the resident image's bytes (the weights' manifest).
    if (whole.residentBytes != whole.bytes || image.residentBytes != whole.bytes) return false;
    std::vector<const model::gguf::Repack *> routed, rest;
    for (const model::gguf::Repack &repack : whole.repacks)
      (repack.sources.front().name.find("_exps.") != std::string::npos ? routed : rest).push_back(&repack);
    if (routed.empty()) {
      if (image.experts || image.bytes != whole.bytes) return false;
      continue;
    }
    if (!image.experts || routed.size() != 3 || image.repacks.size() != rest.size() || image.bytes >= whole.bytes)
      return false;
    for (size_t projection = 0; projection < 3; ++projection)
      if (!sameRepack(*routed[projection], image.experts->projections[projection])) return false;
    for (size_t other = 0; other < rest.size(); ++other)
      if (!sameRepack(*rest[other], image.repacks[other])) return false;
  }
  return true;
}

// Whether a refusal names every part.
bool names(const Plan &result, std::initializer_list<std::string_view> parts) {
  return result.error && std::all_of(parts.begin(), parts.end(), [&](std::string_view part) {
           return result.error->find(part) != std::string::npos;
         });
}

// The plan's copy of the named tensor in any image, or nullptr.
const model::gguf::Copy *copyIn(const Plan &result, const std::string &name) {
  for (const model::gguf::Image &image : result.images)
    if (const auto *copy = copyOf(image, name)) return copy;
  return nullptr;
}

// Value heads regrouped from llama.cpp's tiled order from row `from` on.
bool grouped(const model::gguf::RowOrder &order, uint64_t from, uint32_t headRows,
             const model::QwenTargetDimensions &g) {
  return order.from == from && order.headRows == headRows && order.keyHeads == g.gdnKeyHeads &&
         order.valueHeadsPerKey == g.gdnValueHeads / g.gdnKeyHeads;
}

// A copy of the tensor's rows as the GGUF stores them.
bool asStored(const model::gguf::Copy *copy, const test_gguf::Bytes &data) {
  return copy && copy->conversion == model::gguf::Conversion::None && copy->source.order.from == UINT64_MAX &&
         copy->source.rows * copy->source.rowBytes == data.size();
}

// The rows of a MoE layer's expert scales (gguf::ImageBuilder::expertScales),
// gate's, up's and down's: the .scale tensor each copies as stored, or "1" for
// a row of 1s; none unless the image holds three such rows of `experts`
// values back to back.
std::vector<std::string> expertScaleRows(const model::gguf::Image &image, uint64_t experts) {
  const uint64_t rowBytes = experts * sizeof(float);
  std::map<uint64_t, std::string> rows;
  for (const model::gguf::Copy &copy : image.copies)
    if (copy.source.name.ends_with(".scale") && copy.conversion == model::gguf::Conversion::None &&
        copy.source.rows * copy.source.rowBytes == rowBytes)
      rows[copy.destination] = copy.source.name;
  const std::vector<float> ones(experts, 1.0F);
  for (const model::gguf::Fill &fill : image.fills)
    if (fill.bytes.size() == rowBytes && !std::memcmp(fill.bytes.data(), ones.data(), rowBytes))
      rows[fill.offset] = "1";
  std::vector<std::string> names;
  for (const auto &[offset, name] : rows) {
    if (offset != rows.begin()->first + names.size() * rowBytes) return {};
    names.push_back(name);
  }
  return names.size() == 3 ? names : std::vector<std::string>{};
}

void checkDense(const std::filesystem::path &directory) {
  SmallTarget target = smallTarget(false);
  const model::QwenTargetDimensions &g = target.geometry;
  const auto path = directory / "dense.gguf";
  writeGguf(path, target.tensors, g);
  const Plan dense = plan(path, g);
  check(!dense.error, "planner plans the dense target" + (dense.error ? ": " + *dense.error : ""));
  if (dense.error) return;
  const model::gguf::Image &gdn = dense.images[0];

  for (const Tensor &tensor : target.tensors)
    if (isNorm(tensor.name))
      check(asStored(copyIn(dense, tensor.name), tensor.data), "planner keeps F32 values as stored: " + tensor.name);

  const uint32_t keyRows = g.convolutionDimension - g.gdnValueHeads * g.gdnHeadDimension;
  const auto *convolution = copyOf(gdn, "blk.0.ssm_conv1d.weight");
  check(convolution && convolution->conversion == model::gguf::Conversion::NarrowToBfloat16 &&
            convolution->source.rows == g.convolutionDimension &&
            grouped(convolution->source.order, keyRows, g.gdnHeadDimension, g),
        "planner narrows the convolution to bf16 and groups its value heads");
  const auto *decay = copyOf(gdn, "blk.0.ssm_a");
  check(decay && decay->conversion == model::gguf::Conversion::None && grouped(decay->source.order, 0, 1, g),
        "planner keeps the decay F32 and groups its value heads");
  const auto *bias = copyOf(gdn, "blk.0.ssm_dt.bias");
  check(bias && bias->conversion == model::gguf::Conversion::NarrowToBfloat16 && grouped(bias->source.order, 0, 1, g),
        "planner narrows the time bias to bf16 and groups its value heads");

  // A token table of every type the gathers read, F16 and BF16 among them, but llama.cpp's NVFP4, whose rows the
  // writer converts: copied as stored.
  std::vector<uint32_t> tableTypes;
  for (uint32_t format = 0; format < GGUF_FMT_COUNT; ++format)
    if (const std::optional<uint32_t> type = ggufType(format); type && *type != model::ggml::kNVFP4)
      tableTypes.push_back(*type);
  for (const uint32_t type : tableTypes) {
    std::vector<Tensor> tensors = target.tensors;
    Tensor &table = tensorNamed(tensors, "token_embd.weight");
    const model::GgmlTypeTraits &traits = *model::ggmlTypeTraits(type);
    table.type = type;
    table.data.resize(uint64_t{g.vocabularySize} * g.hiddenSize / traits.blockElements * traits.blockBytes);
    writeGguf(path, tensors, g);
    const Plan tables = plan(path, g);
    check(!tables.error && asStored(copyIn(tables, "token_embd.weight"), table.data),
          "planner copies a token table as stored: " + model::ggmlTypeName(type) +
              (tables.error ? ": " + *tables.error : ""));
  }

  // A key or value projection of other than attentionKvHeads heads.
  for (const std::string name : {"blk.1.attn_k.weight", "blk.1.attn_v.weight"}) {
    for (uint64_t rows : {uint64_t{g.attentionHeadDimension}, uint64_t{3} * g.attentionHeadDimension}) {
      std::vector<Tensor> malformed = target.tensors;
      Tensor &t = tensorNamed(malformed, name);
      t.dims[1] = rows;
      t.data.resize(rows * gguf_reference::rowBytes(Fmt(gguf_format_of(t.type)), g.hiddenSize));
      writeGguf(path, malformed, g);
      check(names(plan(path, g), {"shape", name}),
            "planner refuses mismatched KV rows by name: " + name + " rows=" + std::to_string(rows));
    }
  }

  // A projection of F32 values, as a whole-F32 GGUF holds them, is a type the
  // planes do not hold: refused by name, and the refusal names the variant
  // that loads. Another type's refusal says nothing of F32.
  std::vector<Tensor> float32 = target.tensors;
  Tensor &key = tensorNamed(float32, "blk.1.attn_k.weight");
  key.type = model::ggml::kF32;
  key.data.resize(key.dims[0] * key.dims[1] * sizeof(float));
  writeGguf(path, float32, g);
  check(names(plan(path, g), {"attn_k.weight (F32) in 1 layer",
                              "; projections, experts and heads load quantized or as BF16 or F16, not F32: take "
                              "the repository's BF16 variant"}),
        "planner refuses an F32 projection naming the variant that loads");
  key.type = kQ8_1;
  key.data.resize(key.dims[0] * key.dims[1] / 32 * 36);
  writeGguf(path, float32, g);
  const Plan other = plan(path, g);
  check(names(other, {"attn_k.weight (Q8_1) in 1 layer"}) && other.error->find("F32") == std::string::npos,
        "planner names F32 where no F32 projection is refused");
}

// alpha/beta of any one GGUF tensor type of a format but BF16 and F16
// (GGUF's NVFP4 as NVFP4), on either architecture: one plane tile of rows of
// that format, the beta then the alpha rows at its native row bytes in grouped
// head order; a BF16 pair, one BF16 tensor of the beta then the alpha rows as
// stored; a pair of two types or of F16, one F32 tensor of the beta then the
// alpha rows, each decoded unless F32; a type the loader does not read,
// refused by name.
void checkQuantizedAlphaBeta(const std::filesystem::path &directory) {
  for (bool moe : {false, true}) {
    const SmallTarget target = smallTarget(moe);
    const model::QwenTargetDimensions &g = target.geometry;
    const auto path = directory / "alpha-beta.gguf";
    const auto tensorsWith = [&](uint32_t betaType, uint32_t alphaType) {
      std::vector<Tensor> tensors = target.tensors;
      for (const char *name : {"blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"}) {
        Tensor &tensor = tensorNamed(tensors, name);
        tensor.type = tensor.name.ends_with("_beta.weight") ? betaType : alphaType;
        const model::GgmlTypeTraits &traits = *model::ggmlTypeTraits(tensor.type);
        tensor.data.resize(uint64_t{g.gdnValueHeads} * g.hiddenSize / traits.blockElements * traits.blockBytes);
      }
      return tensors;
    };
    for (uint32_t format = 0; format < GGUF_FMT_COUNT; ++format) {
      const std::optional<uint32_t> stored = ggufType(format);
      if (!stored || format == GGUF_FMT_BF16 || format == GGUF_FMT_F16) continue;
      const uint32_t type = *stored;
      writeGguf(path, tensorsWith(type, type), g);
      const Plan result = plan(path, g);
      const auto *pair = result.error ? nullptr : repackOf(result.images[0], "blk.0.ssm_beta.weight");
      // Rows of the format's native blocks (llama.cpp's NVFP4 as NVFP4's).
      const auto heads = [&](const model::gguf::TensorRows &rows, const char *name) {
        return rows.name == name && rows.type == kQuantFormats[format].ggml_type && rows.rows == g.gdnValueHeads &&
               rows.rowBytes == gguf_reference::rowBytes(Fmt(format), g.hiddenSize) && grouped(rows.order, 0, 1, g);
      };
      check(pair && pair->format == format && pair->rows == QUANT_TILE_ROWS && pair->columns == g.hiddenSize &&
                pair->sources.size() == 2 && heads(pair->sources[0], "blk.0.ssm_beta.weight") &&
                heads(pair->sources[1], "blk.0.ssm_alpha.weight"),
            "planner alpha/beta: one plane tile of " + model::ggmlTypeName(type) + " beta then alpha rows (" +
                architecture(g) + ")" + (result.error ? ": " + *result.error : ""));
    }
    using model::gguf::Conversion;
    for (const auto &[beta, alpha] : {std::pair{kIQ4_XS, kQ8_0}, std::pair{kQ4_K, model::ggml::kF32},
                                      std::pair{model::ggml::kBF16, model::ggml::kNVFP4},
                                      std::pair{model::ggml::kF32, model::ggml::kBF16},
                                      std::pair{model::ggml::kF16, kQ8_0},
                                      std::pair{model::ggml::kBF16, model::ggml::kBF16},
                                      std::pair{model::ggml::kF16, model::ggml::kF16}}) {
      writeGguf(path, tensorsWith(beta, alpha), g);
      const Plan result = plan(path, g);
      const bool bfloat16 = beta == model::ggml::kBF16 && alpha == model::ggml::kBF16;
      const auto conversion = [&](uint32_t type) {
        return type == model::ggml::kF32 || bfloat16 ? Conversion::None : Conversion::DequantizeToFloat32;
      };
      const uint64_t rows = uint64_t{g.gdnValueHeads} * g.hiddenSize * (bfloat16 ? sizeof(uint16_t) : sizeof(float));
      const auto *b = copyIn(result, "blk.0.ssm_beta.weight"), *a = copyIn(result, "blk.0.ssm_alpha.weight");
      check(b && a && b->conversion == conversion(beta) && a->conversion == conversion(alpha) &&
                a->destination == b->destination + rows && grouped(b->source.order, 0, 1, g) &&
                grouped(a->source.order, 0, 1, g) && !repackOf(result.images[0], "blk.0.ssm_beta.weight"),
            std::string("planner makes alpha/beta one ") + (bfloat16 ? "BF16" : "F32") + " tensor: " +
                model::ggmlTypeName(beta) + " beta, " + model::ggmlTypeName(alpha) + " alpha" +
                (result.error ? ": " + *result.error : ""));
    }
    writeGguf(path, tensorsWith(kQ8_0, kQ8_1), g);
    check(names(plan(path, g), {"ssm_alpha.weight (Q8_1) in 1 layer"}) &&
              !names(plan(path, g), {"ssm_beta.weight"}),
          "planner refuses an alpha of a type it does not read by its name alone");
  }
}

void checkMoe(const std::filesystem::path &directory) {
  SmallTarget target = smallTarget(true);
  const model::QwenTargetDimensions &g = target.geometry;
  const auto path = directory / "moe.gguf";

  model::QwenTargetDimensions wrongExperts = g;
  wrongExperts.experts = 5;
  writeGguf(path, target.tensors, wrongExperts);
  check(names(plan(path, g), {"expert_count"}), "planner names a metadata mismatch");
  model::QwenTargetDimensions dense = g;
  dense.ffnKind = model::QwenFfnKind::Dense;
  dense.intermediateSize = g.expertIntermediateSize;
  writeGguf(path, target.tensors, dense);
  check(names(plan(path, g), {"architecture", architecture(dense), architecture(g)}),
        "planner checks the architecture against the model's target");

  writeGguf(path, target.tensors, g);
  const Plan moe = plan(path, g);
  check(!moe.error, "planner plans the MoE target" + (moe.error ? ": " + *moe.error : ""));
  if (moe.error) return;
  const model::gguf::Image &layer = moe.images[0];
  const auto *beta = copyOf(layer, "blk.0.ssm_beta.weight"), *alpha = copyOf(layer, "blk.0.ssm_alpha.weight");
  check(beta && alpha && alpha->destination == beta->destination + target.data(beta->source.name).size() &&
            grouped(beta->source.order, 0, 1, g) && grouped(alpha->source.order, 0, 1, g) &&
            beta->conversion == model::gguf::Conversion::None && alpha->conversion == model::gguf::Conversion::None,
        "planner F32 alpha/beta tensor: beta then alpha rows in grouped order");
  for (const std::string name : {"blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_inp_shexp.weight"})
    check(asStored(copyOf(layer, name), target.data(name)), "planner copies the F32 tensor as stored: " + name);

  // 16-bit floats as some GGUFs store them: a BF16 router as stored, which the
  // float projection runs; a BF16 shared-expert scalar gate and BF16 and F16
  // norms widened to the F32 values they hold, and a Q8_0 scalar gate decoded
  // to them. A router of another type is refused by name.
  {
    const auto sixteenPath = directory / "moe-16-bit-floats.gguf";
    std::vector<Tensor> sixteen = target.tensors;
    const std::pair<std::string, uint32_t> types[] = {{"blk.0.ffn_gate_inp.weight", model::ggml::kBF16},
                                                      {"blk.0.ffn_gate_inp_shexp.weight", model::ggml::kBF16},
                                                      {"blk.0.attn_norm.weight", model::ggml::kF16},
                                                      {"blk.0.post_attention_norm.weight", model::ggml::kBF16}};
    for (const auto &[name, type] : types) {
      Tensor &tensor = tensorNamed(sixteen, name);
      tensor.type = type;
      tensor.data.resize(tensor.data.size() / 2);
    }
    writeGguf(sixteenPath, sixteen, g);
    const Plan narrow = plan(sixteenPath, g);
    check(!narrow.error, "planner plans 16-bit float routers, gates and norms" +
                             (narrow.error ? ": " + *narrow.error : ""));
    if (!narrow.error) {
      const auto *router = copyOf(narrow.images[0], "blk.0.ffn_gate_inp.weight");
      check(asStored(router, tensorNamed(sixteen, "blk.0.ffn_gate_inp.weight").data) &&
                router->source.type == model::ggml::kBF16,
            "planner keeps a BF16 router as stored");
      for (const auto &[name, type] : types) {
        if (name == "blk.0.ffn_gate_inp.weight") continue;
        const auto *copy = copyOf(narrow.images[0], name);
        check(copy && copy->conversion == model::gguf::Conversion::WidenToFloat32,
              "planner widens the " + model::ggmlTypeName(type) + " " + name + " to F32");
      }
    }
    // A Q8_0 scalar gate, as quantized GGUFs store it: its native
    // rows, decoded to the F32 values they hold.
    Tensor &gate = tensorNamed(sixteen, "blk.0.ffn_gate_inp_shexp.weight");
    gate.type = kQ8_0;
    gate.data.resize(gguf_reference::rowBytes(gguf_reference::Q80, g.hiddenSize));
    writeGguf(sixteenPath, sixteen, g);
    const Plan decoded = plan(sixteenPath, g);
    const auto *decodedGate = decoded.error ? nullptr : copyOf(decoded.images[0], gate.name);
    check(decodedGate && decodedGate->conversion == model::gguf::Conversion::DequantizeToFloat32 &&
              decodedGate->source.rows == 1 && decodedGate->source.rowBytes == gate.data.size(),
          "planner decodes a Q8_0 shared-expert scalar gate to F32" + (decoded.error ? ": " + *decoded.error : ""));
    tensorNamed(sixteen, "blk.0.ffn_gate_inp.weight").type = model::ggml::kF16;
    writeGguf(sixteenPath, sixteen, g);
    check(names(plan(sixteenPath, g), {"ffn_gate_inp.weight (F16) in 1 layer"}),
          "planner refuses an F16 router by name");

    // A BF16 router of 320 columns, not whole blocks of the 256 values BF16's
    // planes hold: rows of its values as stored all the same. The tensors of
    // hidden inputs are Q8_0, whose planes tile 64 columns.
    model::QwenTargetDimensions narrowHidden = g;
    narrowHidden.hiddenSize = 320;
    TensorTypes narrowTypes{{"ffn_gate_inp.weight", model::ggml::kBF16}};
    for (const char *name : {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ffn_gate_exps.weight",
                             "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight",
                             "ffn_up_shexp.weight", "ffn_down_shexp.weight", "output.weight", "token_embd.weight"})
      narrowTypes[name] = kQ8_0;
    std::vector<Tensor> narrowTensors = targetTensors(narrowHidden, narrowTypes);
    writeGguf(sixteenPath, narrowTensors, narrowHidden);
    const Plan narrowPlan = plan(sixteenPath, narrowHidden);
    const auto *narrowRouter =
        narrowPlan.error ? nullptr : copyOf(narrowPlan.images[0], "blk.0.ffn_gate_inp.weight");
    check(asStored(narrowRouter, tensorNamed(narrowTensors, "blk.0.ffn_gate_inp.weight").data) &&
              narrowRouter->source.rowBytes == narrowHidden.hiddenSize * sizeof(uint16_t),
          "planner keeps a BF16 router of 320 columns as stored" +
              (narrowPlan.error ? ": " + *narrowPlan.error : ""));
  }

  // Each quantized tensor is repacked on its own, a 3-D expert tensor as one
  // tensor of experts * N rows.
  size_t quantized = 0;
  for (const Tensor &tensor : target.tensors) {
    if (!tensor.name.starts_with("blk.0.") || gguf_format_of(tensor.type) == GGUF_FMT_COUNT) continue;
    ++quantized;
    const uint64_t rows = tensor.dims[1] * (tensor.dims.size() > 2 ? tensor.dims[2] : 1);
    const auto *repack = repackOf(layer, tensor.name);
    check(repack && repack->sources.size() == 1 && repack->rows == rows && repack->columns == tensor.dims[0] &&
              repack->sources[0].rows == rows,
          "planner repacks " + tensor.name + " as " + std::to_string(rows) + " rows of " +
              std::to_string(tensor.dims[0]));
  }
  check(layer.repacks.size() == quantized, "planner repacks only the layer's quantized tensors");
  const Plan streamed = plan(path, g, {.streamExperts = true});
  check(streamsExperts(moe, streamed),
        "planner leaves streamed experts out of the layers' images, as the repacks it would write, and declares the "
        "images' bytes with them");
  // So the weights' manifest, the persistent cache's namespace, is the same with and without --expert-memory: the
  // target's loader records each image with its resident bytes (GgufTargetLoader::open).
  const auto manifest = [](const Plan &planned) {
    std::vector<model::WeightFileRecord> records;
    for (const model::gguf::Image &image : planned.images)
      records.push_back({"target/" + image.name, image.magic, image.layer, image.type, image.residentBytes, "sources",
                         model::gguf::imageFormats(image)});
    return model::weightManifestFingerprint(records);
  };
  check(manifest(moe) == manifest(streamed), "planner gives the weights the same manifest whether the experts stream or not");
  // Each image's record names the format every tensor loads in: a build that loads the same source in another
  // format (one routed expert projection here, with the image's bytes unchanged) gets another manifest, and so
  // another persistent cache; the same formats give the same manifest.
  check(manifest(plan(path, g)) == manifest(moe), "planner gives the same source in the same formats the same manifest");
  Plan otherFormat = moe;
  for (model::gguf::Repack &repack : otherFormat.images[0].repacks)
    if (repack.sources.front().name.find("_exps.") != std::string::npos) {
      repack.format = repack.format == GGUF_FMT_Q80 ? GGUF_FMT_BF16 : GGUF_FMT_Q80;
      break;
    }
  check(otherFormat.images[0].residentBytes == moe.images[0].residentBytes && manifest(otherFormat) != manifest(moe),
        "planner gives the same source loaded in another format, of the same bytes, another manifest");
  const std::string formats = moe.error ? "" : model::gguf::imageFormats(moe.images[0]);
  check(formats.find("blk.0.ffn_down_exps.weight") != std::string::npos &&
            formats == model::gguf::imageFormats(streamed.images[0]),
        "planner names a layer's routed experts among its image's formats whether they stream or not");

  // llama.cpp's fused ffn_gate_up_exps: the gate tensor takes each expert's first width rows of it, the up tensor
  // the next width; one of a type the loader does not read is refused by name.
  const uint64_t width = g.expertIntermediateSize;
  std::vector<Tensor> fused = withFusedGateUp(target.tensors, 0, g.experts);
  writeGguf(path, fused, g);
  const Plan fusedPlan = plan(path, g);
  std::vector<const model::gguf::Repack *> halves;
  if (!fusedPlan.error)
    for (const model::gguf::Repack &repack : fusedPlan.images[0].repacks)
      if (repack.sources.front().name == "blk.0.ffn_gate_up_exps.weight") halves.push_back(&repack);
  bool split = halves.size() == 2;
  for (size_t half = 0; split && half < 2; ++half) {
    split = halves[half]->rows == g.experts * width && halves[half]->sources.size() == g.experts;
    for (uint64_t expert = 0; split && expert < g.experts; ++expert) {
      const model::gguf::TensorRows &rows = halves[half]->sources[expert];
      split = rows.first == (2 * expert + half) * width && rows.rows == width &&
              rows.rowBytes == gguf_reference::rowBytes(Fmt(gguf_format_of(rows.type)), g.hiddenSize);
    }
  }
  check(split, "planner splits llama.cpp's fused gate/up experts into each expert's gate and up rows" +
                   (fusedPlan.error ? ": " + *fusedPlan.error : ""));
  check(streamsExperts(fusedPlan, plan(path, g, {.streamExperts = true})),
        "planner streams fused gate/up experts as each expert's gate and up rows");
  tensorNamed(fused, "blk.0.ffn_gate_up_exps.weight").type = kQ8_1;
  tensorNamed(fused, "blk.0.ffn_gate_up_exps.weight").data.resize(2 * g.experts * width * g.hiddenSize / 32 * 36);
  writeGguf(path, fused, g);
  check(names(plan(path, g), {"ffn_gate_up_exps.weight (Q8_1) in 1 layer"}),
        "planner refuses a fused gate/up experts tensor of a type it does not read by name");
}

// llama.cpp's fused tensors (withFusedLayers): the plan of a GGUF holding them is the plan of the separate tensors,
// each part read as its rows of the fused tensor, the first part's from row 0 and the second's after them. A fused
// tensor beside either of its parts is refused as unused; one of the wrong shape, and one of a type its parts do
// not read, by name, once a layer however many parts read it.
void checkFusedTensors(const std::filesystem::path &directory) {
  SmallTarget target = smallTarget(true);
  const model::QwenTargetDimensions &g = target.geometry;
  Tensor &gate = tensorNamed(target.tensors, "blk.0.attn_gate.weight");
  gate.type = kQ8_0;
  gate.data = fixture(gguf_reference::Q80, uint32_t(gate.dims[1]), uint32_t(gate.dims[0]), 1650);
  const auto path = directory / "fused.gguf";
  writeGguf(path, target.tensors, g);
  const Plan separate = plan(path, g);
  // A plan's images, copies and repacks, of their rows by their type, count, size and order alone.
  const auto layout = [](const Plan &result) {
    std::ostringstream text;
    const auto rows = [&](const model::gguf::TensorRows &r) {
      text << ' ' << r.type << ' ' << r.rows << ' ' << r.rowBytes << ' ' << r.order.from << ' ' << r.order.headRows
           << ' ' << r.windows << ' ' << r.window;
    };
    for (const model::gguf::Image &image : result.images) {
      text << image.name << ' ' << image.bytes << '\n';
      for (const model::gguf::Copy &copy : image.copies) {
        text << "copy " << copy.destination << ' ' << int(copy.conversion);
        rows(copy.source);
        text << '\n';
      }
      for (const model::gguf::Repack &repack : image.repacks) {
        text << "repack " << repack.format << ' ' << repack.rows << ' ' << repack.columns << ' ' << repack.plane0
             << ' ' << repack.plane1 << ' ' << repack.meta;
        for (const model::gguf::TensorRows &source : repack.sources) rows(source);
        text << '\n';
      }
    }
    return text.str();
  };
  // The first row each source of the fused tensor `name` reads, lowest first.
  const auto firsts = [](const Plan &result, const std::string &name) {
    std::vector<uint64_t> found;
    for (const model::gguf::Image &image : result.images) {
      for (const model::gguf::Copy &copy : image.copies)
        if (copy.source.name == name) found.push_back(copy.source.first);
      for (const model::gguf::Repack &repack : image.repacks)
        for (const model::gguf::TensorRows &source : repack.sources)
          if (source.name == name) found.push_back(source.first);
    }
    std::ranges::sort(found);
    return found;
  };
  std::vector<Tensor> fused = withFusedLayers(target.tensors, g);
  writeGguf(path, fused, g);
  const Plan fusedPlan = plan(path, g);
  check(!separate.error && !fusedPlan.error && layout(fusedPlan) == layout(separate),
        "planner plans llama.cpp's fused attn_qkv_gate and ssm_beta_alpha as the tensors they hold" +
            (fusedPlan.error ? ": " + *fusedPlan.error : ""));
  check(firsts(fusedPlan, "blk.0.attn_qkv_gate.weight") == std::vector<uint64_t>{0, g.convolutionDimension} &&
            firsts(fusedPlan, "blk.0.ssm_beta_alpha.weight") == std::vector<uint64_t>{0, g.gdnValueHeads},
        "planner reads attn_qkv's rows and then attn_gate's of attn_qkv_gate, beta's and then alpha's of "
        "ssm_beta_alpha");

  // Hyper-connections: each mix's down projection and injection weights of hc_*_down_inject, of Q8_0 or, as
  // llama-quantize's default type selection stores them, of Q4_K, the injection rows decoded to F32 from their rows
  // as stored. The up projections, of 64 inputs, are Q8_0.
  const model::QwenTargetDimensions hyper = qwen4ExpGeometry();
  for (const uint32_t type : {kQ8_0, kQ4_K}) {
    TensorTypes types = qwen4ExpTypes();
    for (const char *name : {"hc_attn_up.weight", "hc_ffn_up.weight", "output_hc_down.weight", "output_hc_up.weight"})
      types[name] = kQ8_0;
    for (const char *name :
         {"hc_attn_down.weight", "hc_attn_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight"})
      types[name] = type;
    std::vector<Tensor> hyperTensors = targetTensors(hyper, types);
    randomize(hyperTensors, 1660);
    const auto hyperPath = directory / "fused-hyper.gguf";
    writeGguf(hyperPath, hyperTensors, hyper);
    const Plan hyperSeparate = plan(hyperPath, hyper);
    writeGguf(hyperPath, withFusedLayers(hyperTensors, hyper), hyper);
    const Plan hyperFused = plan(hyperPath, hyper);
    const std::string typeName = model::ggmlTypeName(type);
    check(!hyperSeparate.error && !hyperFused.error && layout(hyperFused) == layout(hyperSeparate) &&
              firsts(hyperFused, "blk.1.hc_ffn_down_inject.weight") == std::vector<uint64_t>{0, hyper.hyperRank},
          "planner plans llama.cpp's fused " + typeName +
              " hc_*_down_inject as each mix's down projection and injection weights" +
              (hyperSeparate.error ? ": " + *hyperSeparate.error : hyperFused.error ? ": " + *hyperFused.error : ""));
    const model::gguf::Copy *injection =
        hyperFused.error ? nullptr : copyOf(hyperFused.images[1], "blk.1.hc_ffn_down_inject.weight");
    check(injection && injection->conversion == model::gguf::Conversion::DequantizeToFloat32 &&
              injection->source.first == hyper.hyperRank && injection->source.rows == hyper.hyperConnections &&
              injection->source.rowBytes == gguf_reference::rowBytes(Fmt(gguf_format_of(type)), hyper.streamWidth()),
          "planner decodes the " + typeName + " injection rows of hc_*_down_inject from their rows as stored");
  }

  std::vector<Tensor> both = fused;
  both.push_back(gate);
  writeGguf(path, both, g);
  check(names(plan(path, g), {"attn_qkv_gate.weight (unused) in 1 layer", "attn_qkv.weight (missing) in 1 layer"}),
        "planner refuses a fused tensor beside one of its parts as unused");

  std::vector<Tensor> shorter = fused;
  Tensor &cut = tensorNamed(shorter, "blk.0.attn_qkv_gate.weight");
  cut.dims[1] -= 32;
  cut.data.resize(cut.data.size() - 32 * cut.data.size() / (cut.dims[1] + 32));
  writeGguf(path, shorter, g);
  check(names(plan(path, g), {"unexpected shape for blk.0.attn_qkv_gate.weight"}),
        "planner refuses a fused tensor of the wrong shape by name");

  Tensor &unread = tensorNamed(fused, "blk.0.attn_qkv_gate.weight");
  unread.type = kQ8_1;
  unread.data.resize(unread.dims[1] * unread.dims[0] / 32 * 36);
  writeGguf(path, fused, g);
  check(names(plan(path, g), {"attn_qkv_gate.weight (Q8_1) in 1 layer"}),
        "planner refuses a fused tensor of a type it does not read by name, once a layer");
}

// The rotary embedding and norms the kernels compute: a GGUF declares their
// RoPE base, rotated dimensions and RMS epsilon, and no RoPE scaling.
void checkRotary(const std::filesystem::path &directory) {
  const SmallTarget target = smallTarget(false);
  const model::QwenTargetDimensions &g = target.geometry;
  const auto path = directory / "rotary.gguf";
  const auto planned = [&](const std::vector<test_gguf::Key> &keys) {
    splash::test::writeFile(path, test_gguf::file(keys, target.tensors));
    return plan(path, g);
  };
  const std::string scaling = architecture(g) + ".rope.scaling.type";
  std::vector<test_gguf::Key> keys = metadata(g);
  keys.push_back(test_gguf::stringKey(scaling, "none"));
  check(!planned(keys).error, "planner accepts a GGUF that declares no RoPE scaling");
  keys.back() = test_gguf::stringKey(scaling, "yarn");
  check(names(planned(keys), {"rope.scaling.type yarn (expected none)"}), "planner refuses RoPE scaling");

  model::QwenTargetDimensions other = g;
  other.rotaryPairs = 64;
  other.rotaryTheta = 1e6F;
  keys = metadata(other);
  for (test_gguf::Key &key : keys)
    if (key.name.ends_with(".attention.layer_norm_rms_epsilon")) key = test_gguf::float32Key(key.name, 1e-5F);
  check(names(planned(keys), {"rope.dimension_count 128 (expected 64)", "rope.freq_base 1e+06 (expected 1e+07)",
                              "attention.layer_norm_rms_epsilon 1e-05 (expected 1e-06)"}),
        "planner names another rotated width, RoPE base and RMS epsilon");

  keys = metadata(g);
  std::erase_if(keys, [](const test_gguf::Key &key) {
    return key.name.find(".rope.") != std::string::npos || key.name.ends_with(".layer_norm_rms_epsilon");
  });
  check(names(planned(keys), {"rope.dimension_count missing", "rope.freq_base missing",
                              "attention.layer_norm_rms_epsilon missing"}),
        "planner requires the rotary and norm metadata");
}

// The prism.hadamard metadata of a rotation of explicit signs, every
// rotated input one rotation block wide, of the weights and the token table.
std::vector<test_gguf::Key> rotationKeys(const std::vector<std::string> &weights) {
  const auto key = [](const char *name) { return std::string("prism.hadamard.") + name; };
  return {test_gguf::uint32Key(key("version"), 1),
          test_gguf::uint32Key(key("block_size"), GGUF_ROTATION_BLOCK),
          test_gguf::stringKey(key("transform"), "normalized-sylvester-walsh-hadamard"),
          test_gguf::stringKey(key("axis"), "input-last-dimension"),
          test_gguf::stringKey(key("sign_mode"), "explicit"),
          test_gguf::boolKey(key("gdn_v_grouped"), true),
          test_gguf::int32ArrayKey(key("sign_widths"), {GGUF_ROTATION_BLOCK}),
          test_gguf::int32ArrayKey(key("sign_values"), std::vector<int32_t>(GGUF_ROTATION_BLOCK, 1)),
          test_gguf::stringArrayKey(key("weight_names"), weights),
          test_gguf::stringArrayKey(key("inverse_weight_names"), {"token_embd.weight"})};
}

// A dense target stored for rotated inputs, every rotated input one rotation
// block wide: the rotation must name exactly the tensors the planner repacks,
// so quantized alpha/beta (Q8_0 and IQ4_XS here), whose segment reads the
// rotated input, and not F32 ones, nor BF16 (Prism's) or F16 ones, which load
// as F32. A rotation the kernels do not run, or of a MoE target, is refused.
void checkRotation(const std::filesystem::path &directory) {
  model::QwenTargetDimensions g;
  g.layers = 2;
  g.hiddenSize = GGUF_ROTATION_BLOCK;
  g.vocabularySize = 256;
  g.intermediateSize = GGUF_ROTATION_BLOCK;
  g.gdnKeyHeads = 4;
  g.gdnValueHeads = 16;
  g.gdnHeadDimension = 64;
  g.convolutionDimension = 1536; // q and k of 4 heads, v of 16
  g.attentionWidth = GGUF_ROTATION_BLOCK; // four query heads of 256
  g.attentionKvHeads = 1;
  g.attentionHeadDimension = 256;
  g.rotaryPairs = 32;
  g.rotaryTheta = 1e7F;
  g.fullAttentionPeriod = 2; // layer 1
  const auto path = directory / "rotated.gguf";
  // The target of geometry `t` with PQ2_0 projections and token table, its
  // other quantized tensors of `types`, and a rotation that names every
  // quantized tensor of one rotation block's width but the table, alpha/beta
  // only when `namesAlphaBeta`, with `changes` in place of the rotation keys
  // they name or added.
  const auto planned = [&](const model::QwenTargetDimensions &t, TensorTypes types, bool namesAlphaBeta,
                           const std::vector<test_gguf::Key> &changes = {}) {
    for (const char *name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_qkv.weight",
                             "attn_gate.weight", "ssm_out.weight", "ffn_gate.weight", "ffn_up.weight",
                             "ffn_down.weight", "output.weight", "token_embd.weight"})
      types[name] = model::ggml::kPQ2_0;
    const std::vector<Tensor> tensors = targetTensors(t, types);
    std::vector<std::string> weights;
    for (const Tensor &tensor : tensors)
      if (gguf_format_of(tensor.type) != GGUF_FMT_COUNT && tensor.name != "token_embd.weight" &&
          tensor.dims.size() == 2 && tensor.dims[0] == GGUF_ROTATION_BLOCK &&
          (namesAlphaBeta || !(tensor.name.ends_with("_alpha.weight") || tensor.name.ends_with("_beta.weight"))))
        weights.push_back(tensor.name);
    std::vector<test_gguf::Key> keys = metadata(t);
    std::vector<test_gguf::Key> rotation = rotationKeys(weights);
    for (const test_gguf::Key &change : changes) {
      const auto same = std::find_if(rotation.begin(), rotation.end(),
                                     [&](const test_gguf::Key &key) { return key.name == change.name; });
      if (same == rotation.end()) rotation.push_back(change);
      else *same = change;
    }
    keys.insert(keys.end(), rotation.begin(), rotation.end());
    splash::test::writeFile(path, test_gguf::file(keys, tensors));
    return plan(path, t);
  };
  const auto alphaBeta = [](uint32_t type) {
    return TensorTypes{{"ssm_beta.weight", type}, {"ssm_alpha.weight", type}};
  };
  for (uint32_t type : {model::ggml::kF32, model::ggml::kBF16, model::ggml::kF16}) {
    const Plan floats = planned(g, alphaBeta(type), false);
    check(!floats.error, "planner plans a rotation of " + model::ggmlTypeName(type) + " alpha/beta" +
                             (floats.error ? ": " + *floats.error : ""));
  }
  for (uint32_t type : {kQ8_0, kIQ4_XS}) {
    const std::string gates = model::ggmlTypeName(type) + " alpha/beta";
    const Plan named = planned(g, alphaBeta(type), true);
    check(!named.error, "planner plans a rotation that names " + gates + (named.error ? ": " + *named.error : ""));
    check(names(planned(g, alphaBeta(type), false), {"the rotation must name every quantized tensor"}),
          "planner refuses a rotation that leaves out " + gates);
  }
  const auto key = [](const char *name) { return std::string("prism.hadamard.") + name; };
  for (const auto &[change, refusal] : std::vector<std::pair<test_gguf::Key, std::string_view>>{
           {test_gguf::uint32Key(key("version"), 2), "unsupported prism.hadamard.version"},
           {test_gguf::uint32Key(key("seed"), 7), "unsupported rotation metadata: prism.hadamard.seed"},
           {test_gguf::stringKey(key("sign_mode"), "identity"), "unsupported rotation: the kernels run explicit signs"},
           {test_gguf::boolKey(key("gdn_v_grouped"), false), "rotated GDN inputs must keep their value heads grouped"}})
    check(names(planned(g, alphaBeta(model::ggml::kF32), false, {change}), {refusal}),
          "planner refuses a rotation whose " + change.name + " the kernels do not run");
  model::QwenTargetDimensions moe = g;
  moe.ffnKind = model::QwenFfnKind::SparseMoe;
  moe.experts = 4;
  moe.expertsPerToken = 2;
  moe.expertIntermediateSize = 256;
  TensorTypes experts = alphaBeta(model::ggml::kF32);
  for (const char *name : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
                           "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
    experts[name] = kQ4_K;
  check(names(planned(moe, experts, false), {"rotated weights are supported for dense targets only"}),
        "planner refuses a rotated MoE target");
}

// The rows of a table that streams (gguf::tableRows), Flash-Next's PLE table
// (--ple-memory): where the file holds them, as its image copies them, BF16's
// and F16's 160 values as stored though no whole native block; refused for a
// type its image does not copy as stored and for another width.
void checkPleTableRows(const std::filesystem::path &directory) {
  const uint32_t columns = model::Qwen4ExpLayout{}.pleHeadDimension;
  std::mt19937 rng(7);
  const auto planned = [&](uint32_t type, uint64_t tableColumns, uint64_t rows, uint64_t rowBytes,
                           std::optional<model::gguf::StreamedRows> &out, test_gguf::Bytes &table) {
    table.resize(rows * rowBytes);
    for (uint8_t &byte : table) byte = uint8_t(rng());
    const auto path = directory / "ple.gguf";
    // A tensor before the table, so that it starts past the data's start.
    test_gguf::Bytes before(4 * 90);
    splash::test::writeFile(path,
                            test_gguf::file({}, {{"token_embd.weight", {columns, 4}, kIQ4_NL, before},
                                                 {"per_layer_token_embd.weight", {tableColumns, rows}, type, table}}));
    model::WeightSource source(path);
    const model::GgufFile gguf(source);
    try {
      out = model::gguf::tableRows(gguf, "per_layer_token_embd.weight", columns);
      return std::string();
    } catch (const model::GgufError &error) {
      return std::string(error.what());
    }
  };
  std::optional<model::gguf::StreamedRows> rows;
  test_gguf::Bytes table;
  check(planned(kIQ4_NL, columns, 1000, 90, rows, table).empty() && rows && rows->rows == 1000 &&
            rows->rowBytes == 90 && rows->format == GGUF_FMT_IQ4NL && rows->file == 0 &&
            rows->tensor == "per_layer_token_embd.weight",
        "an IQ4_NL PLE table streams as 90-byte rows");
  if (rows) {
    test_gguf::Bytes read(table.size());
    const int file = open((directory / "ple.gguf").c_str(), O_RDONLY);
    const bool same = file >= 0 && pread(file, read.data(), read.size(), off_t(rows->offset)) == ssize_t(read.size()) &&
                      read == table;
    if (file >= 0) close(file);
    check(same, "the streamed PLE rows are where the file holds the table");
  }
  rows.reset();
  check(planned(kQ8_0, columns, 100, 170, rows, table).empty() && rows && rows->rowBytes == 170 &&
            rows->format == GGUF_FMT_Q80,
        "a Q8_0 PLE table streams as 170-byte rows");
  for (const uint32_t type : {model::ggml::kBF16, model::ggml::kF16}) {
    rows.reset();
    check(planned(type, columns, 100, 320, rows, table).empty() && rows && rows->rowBytes == 320 &&
              rows->format == gguf_format_of(type),
          "a " + model::ggmlTypeName(type) + " PLE table streams as 320-byte rows");
  }
  rows.reset();
  check(planned(0, columns, 10, uint64_t{columns} * 4, rows, table).find("does not stream") != std::string::npos,
        "an F32 PLE table does not stream");
  check(planned(kIQ4_NL, 128, 10, 72, rows, table).find("unexpected shape") != std::string::npos,
        "a PLE table of another width does not stream");
}

// The plan's repack of the named tensor in any image, or nullptr.
const model::gguf::Repack *repackIn(const Plan &result, const std::string &name) {
  for (const model::gguf::Image &image : result.images)
    if (const auto *repack = repackOf(image, name)) return repack;
  return nullptr;
}

// The values a tensor of BF16 or F16 bits (`type`) holds.
std::vector<float> float16Values(const test_gguf::Bytes &bits, uint32_t type) {
  std::vector<float> values(bits.size() / 2);
  for (size_t i = 0; i < values.size(); ++i) {
    const uint16_t h = uint16_t(bits[2 * i] | bits[2 * i + 1] << 8);
    values[i] = type == model::ggml::kF16 ? gguf_reference::h2f(h) : gguf_reference::bf2f(h);
  }
  return values;
}

// Qwen3.8-Flash-Next's hyper-connection projections (GgufImage.cpp
// hyperImage) on the small qwen4exp target (qwen4ExpGeometry): of BF16 or
// F16, under --weights auto Q8_0 planes whose rows the reader
// builds as the reference GGUF quantization of Q8_0 does from the values
// (gguf_reference::quantizeQ8_0, which gguf-reference pins to it), and under
// original planes of their own format whose rows are the tensor's as stored,
// the up projection's 64 inputs in the 16-bit form of 64-element blocks; of
// Q8_0, the rows as stored under either; of F32, refused.
void checkHyperConnections(const std::filesystem::path &directory) {
  const model::QwenTargetDimensions g = qwen4ExpGeometry();
  const auto path = directory / "hyper.gguf";
  // The plan's rows read `source`, which the last plan opened.
  std::unique_ptr<model::WeightSource> source;
  const auto planned = [&](const TensorTypes &hyperTypes, std::vector<Tensor> &tensors,
                           model::gguf::PlanOptions options = {}) -> Plan {
    TensorTypes types = qwen4ExpTypes();
    types.insert(hyperTypes.begin(), hyperTypes.end());
    tensors = targetTensors(g, types);
    // Random native blocks and F32 values, and BF16 or F16 ones of q8_0Values.
    uint32_t seed = 1300;
    for (Tensor &tensor : tensors) {
      uint64_t count = 1;
      for (uint64_t dim : tensor.dims) count *= dim;
      const uint32_t format = gguf_format_of(tensor.type);
      tensor.data.clear();
      if (tensor.type == model::ggml::kBF16 || tensor.type == model::ggml::kF16)
        for (float value : q8_0Values(count, ++seed)) {
          const uint16_t bits =
              tensor.type == model::ggml::kF16 ? gguf_reference::f2h(value) : splash::test::floatToBf16(value);
          tensor.data.insert(tensor.data.end(), {uint8_t(bits), uint8_t(bits >> 8)});
        }
      else if (format == GGUF_FMT_COUNT) tensor.data = floatValues(count, ++seed, readAsBfloat16(tensor));
      else tensor.data = fixture(Fmt(format), uint32_t(count / tensor.dims[0]), uint32_t(tensor.dims[0]), ++seed);
    }
    source.reset();
    writeGguf(path, tensors, g);
    try {
      source = std::make_unique<model::WeightSource>(path);
      const model::GgufFile gguf(*source);
      return {model::gguf::planImages(gguf, architecture(g), g, options), std::nullopt};
    } catch (const model::GgufError &error) {
      return {{}, error.what()};
    }
  };
  using model::gguf::Float16Weights;
  for (const Float16Weights weights : {Float16Weights::Q8_0, Float16Weights::Published}) {
    const bool q8 = weights == Float16Weights::Q8_0;
    std::vector<Tensor> tensors;
    const Plan mixed = planned({{"hc_attn_down.weight", model::ggml::kBF16}, {"hc_attn_up.weight", model::ggml::kBF16},
                                {"hc_ffn_down.weight", model::ggml::kF16}, {"hc_ffn_up.weight", model::ggml::kF16},
                                {"output_hc_down.weight", kQ8_0}, {"output_hc_up.weight", kQ8_0}},
                               tensors, {.weights = weights});
    check(!mixed.error, "planner plans a target of BF16, F16 and Q8_0 hyper-connections" +
                            (mixed.error ? ": " + *mixed.error : ""));
    if (mixed.error) return;
    std::vector<std::string> projections{"output_hc_down.weight", "output_hc_up.weight"};
    for (uint32_t layer = 0; layer < g.layers; ++layer)
      for (const char *stem : {"hc_attn_down", "hc_attn_up", "hc_ffn_down", "hc_ffn_up"})
        projections.push_back("blk." + std::to_string(layer) + "." + stem + ".weight");
    for (const std::string &name : projections) {
      const Tensor &tensor = tensorNamed(tensors, name);
      const uint64_t rows = tensor.dims[1], columns = tensor.dims[0];
      const model::gguf::Repack *repack = repackIn(mixed, name);
      // Q8_0 as stored; a 16-bit projection the reference Q8_0 of its values under q8, else a down projection
      // (1024 inputs) in its type's format and an up projection (64 inputs) in the type's form of 64-element
      // blocks, as stored.
      const bool stored = tensor.type == kQ8_0, up = name.ends_with("_up.weight");
      const uint32_t format = stored || q8                     ? GGUF_FMT_Q80
                              : tensor.type == model::ggml::kF16 ? (up ? GGUF_FMT_F1664 : GGUF_FMT_F16)
                                                                 : (up ? GGUF_FMT_BF1664 : GGUF_FMT_BF16);
      const bool built = !stored && q8;
      const std::vector<uint8_t> expected =
          built ? gguf_reference::quantizeQ8_0(float16Values(tensor.data, tensor.type)) : tensor.data;
      std::vector<uint8_t> rowsRead(expected.size());
      const bool shaped = repack && repack->format == format && repack->rows == rows && repack->columns == columns &&
                          repack->sources.size() == 1 &&
                          repack->sources[0].rowBytes == model::ggufRowBytes(kQuantFormats[format], columns) &&
                          (built ? repack->sources[0].float16Type == tensor.type &&
                                       repack->sources[0].float16RowBytes == columns * 2
                                 : !repack->sources[0].float16RowBytes);
      if (shaped) model::readRepackRows(*repack, 0, rows, rowsRead.data());
      check(shaped && rowsRead == expected,
            "planner repacks " + model::ggmlTypeName(tensor.type) + " " + name +
                (built ? " as the reference Q8_0 of its values" : std::string(" as stored, in ") + kQuantFormats[format].name));
    }
    check(names(planned({{"hc_ffn_up.weight", model::ggml::kF32}}, tensors, {.weights = weights}),
                {"hc_ffn_up.weight (F32) in 2 layers"}),
          "planner refuses an F32 hyper-connection projection by name");
  }
}

// Qwen3.8-Flash-Next's PLE embedding on the small qwen4exp target
// (qwen4ExpGeometry): its projections, norms and convolution in the layer it
// feeds, and its table's rows as stored in an image of their own after the
// embedding's. With the table streamed, that image loads none of its bytes
// but stays planned, for the weights' records, its rows where the file holds
// them, and every other image is the same. A table that does not stream,
// GGUF's NVFP4, which the writer rebuilds, is refused by name where it
// would, and loads in its image, which the weights' sizes fall back on
// (model::streamableWeights). A BF16 or F16 table of Flash-Next's 160 values
// loads and streams as stored. A GGUF that declares another PLE layer is
// refused.
void checkPleTable(const std::filesystem::path &directory) {
  const model::QwenTargetDimensions g = qwen4ExpGeometry();
  TensorTypes types = qwen4ExpTypes();
  for (const char *name : {"hc_attn_down.weight", "hc_attn_up.weight", "hc_ffn_down.weight", "hc_ffn_up.weight",
                           "output_hc_down.weight", "output_hc_up.weight"})
    types[name] = kQ8_0;
  std::vector<Tensor> tensors = targetTensors(g, types);
  const auto path = directory / "ple.gguf";
  writeGguf(path, tensors, g);
  const Plan loaded = plan(path, g), streamed = plan(path, g, {.streamTable = true});
  for (const Plan *result : {&loaded, &streamed})
    check(!result->error, "planner plans the PLE embedding" + (result->error ? ": " + *result->error : ""));
  if (loaded.error || streamed.error) return;
  const std::string p = "blk." + std::to_string(g.pleLayer) + ".";
  const model::gguf::Image &layer = loaded.images[g.pleLayer];
  check(repackOf(layer, p + "ple_key.weight") && repackOf(layer, p + "ple_value.weight") &&
            copyOf(layer, p + "ple_norm_key.weight") && copyOf(layer, p + "ple_norm_query.weight") &&
            copyOf(layer, p + "ple_norm_conv.weight") && copyOf(layer, p + "ple_conv1d.weight"),
        "planner plans the PLE projections, norms and convolution in the layer they feed");
  const model::gguf::Image &table = loaded.images.back();
  check(loaded.images.size() == g.layers + 3 && table.name == "ple.bin" && !table.streamedRows &&
            model::gguf::loadedBytes(table) == table.bytes &&
            asStored(copyOf(table, "per_layer_token_embd.weight"),
                     tensorNamed(tensors, "per_layer_token_embd.weight").data),
        "planner copies the PLE table's rows as stored into an image after the embedding's");
  const model::gguf::Image &streamedTable = streamed.images.back();
  const std::optional<model::gguf::StreamedRows> &rows = streamedTable.streamedRows;
  bool same = streamed.images.size() == loaded.images.size();
  for (size_t index = 0; same && index + 1 < loaded.images.size(); ++index)
    same = !streamed.images[index].streamedRows && streamed.images[index].bytes == loaded.images[index].bytes;
  check(same && rows && rows->tensor == "per_layer_token_embd.weight" && rows->rows == kPleTableRows &&
            rows->rowBytes == gguf_reference::rowBytes(Fmt(GGUF_FMT_Q80), g.pleHeadDimension) &&
            rows->format == GGUF_FMT_Q80 &&
            model::gguf::loadedBytes(streamedTable) == 0 && streamedTable.bytes == table.bytes,
        "planner streams the PLE table's rows instead of loading its image, which its record keeps");
  // NVFP4 rows are whole blocks of 256 values.
  model::QwenTargetDimensions wide = g;
  wide.pleHeadDimension = 256;
  TensorTypes rebuilt = types;
  rebuilt["per_layer_token_embd.weight"] = model::ggml::kNVFP4;
  writeGguf(path, targetTensors(wide, rebuilt), wide);
  const Plan whole = plan(path, wide), refused = plan(path, wide, {.streamTable = true});
  check(!whole.error && whole.images.back().name == "ple.bin" && !whole.images.back().streamedRows &&
            model::gguf::loadedBytes(whole.images.back()) && refused.error &&
            refused.error->find("does not stream: per_layer_token_embd.weight") != std::string::npos,
        "planner loads an NVFP4 PLE table and refuses by name to stream it" +
            (whole.error ? ": " + *whole.error : std::string()));
  model::QwenTargetDimensions flashNext = g;
  flashNext.pleHeadDimension = 160;
  for (const uint32_t type : {model::ggml::kBF16, model::ggml::kF16}) {
    TensorTypes float16 = types;
    float16["per_layer_token_embd.weight"] = type;
    std::vector<Tensor> wideTensors = targetTensors(flashNext, float16);
    writeGguf(path, wideTensors, flashNext);
    const Plan copied = plan(path, flashNext), stream = plan(path, flashNext, {.streamTable = true});
    const std::optional<model::gguf::StreamedRows> streamedRows =
        stream.error ? std::nullopt : stream.images.back().streamedRows;
    check(!copied.error && asStored(copyOf(copied.images.back(), "per_layer_token_embd.weight"),
                                    tensorNamed(wideTensors, "per_layer_token_embd.weight").data) &&
              streamedRows && streamedRows->rowBytes == 320 && streamedRows->format == gguf_format_of(type),
          "planner loads and streams a " + model::ggmlTypeName(type) + " PLE table of 160 values as stored" +
              (copied.error ? ": " + *copied.error : stream.error ? ": " + *stream.error : std::string()));
  }
  model::QwenTargetDimensions other = g;
  other.pleLayer = 1;
  splash::test::writeFile(path, test_gguf::file(metadata(other), tensors));
  check(names(plan(path, g), {"ple.layers"}), "planner refuses a GGUF that declares another PLE layer");
}

// The dense target split in two as GGUF's split files store it, half
// its tensors in each part, last part written first: findTargetGgufs takes
// the parts in split order, past a file that is not a GGUF, and refuses
// another GGUF beside them, parts of another count, or parts of several
// names, as the installer does (upstream.split_order). The plan of the parts
// writes the whole file's images, each tensor read from the part that holds
// it, at its offset in that part.
void checkSplit(const std::filesystem::path &directory) {
  SmallTarget target = smallTarget(false);
  const model::QwenTargetDimensions &g = target.geometry;
  const auto whole = directory / "whole.gguf";
  writeGguf(whole, target.tensors, g);
  const auto split = directory / "split";
  std::filesystem::create_directory(split);
  const std::vector<std::filesystem::path> parts{split / "target-00001-of-00002.gguf",
                                                 split / "target-00002-of-00002.gguf"};
  const auto half = target.tensors.begin() + target.tensors.size() / 2;
  const std::vector<Tensor> held[2]{{target.tensors.begin(), half}, {half, target.tensors.end()}};
  std::map<std::string, uint32_t> partOf;
  for (uint16_t number : {1, 0}) {
    std::vector<test_gguf::Key> keys = number ? std::vector<test_gguf::Key>{} : metadata(g);
    for (test_gguf::Key &key : test_gguf::splitKeys(number, 2, int32_t(target.tensors.size())))
      keys.push_back(std::move(key));
    splash::test::writeFile(parts[number], test_gguf::file(keys, held[number]));
    for (const Tensor &tensor : held[number]) partOf[tensor.name] = number;
  }
  splash::test::writeFile(split / "target-00002-of-00002.gguf.incomplete", "a download in progress");
  check(model::findTargetGgufs(split) == parts, "findTargetGgufs takes a split GGUF's parts in split order");
  const auto refused = [&] {
    try {
      (void)model::findTargetGgufs(split);
    } catch (const model::GgufError &error) {
      return std::string_view(error.what()).find("not the parts of one split GGUF") != std::string_view::npos;
    }
    return false;
  };
  std::filesystem::copy_file(whole, split / "whole.gguf");
  check(refused(), "findTargetGgufs refuses another GGUF beside a split GGUF's parts");
  std::filesystem::remove(split / "whole.gguf");
  std::filesystem::rename(parts[1], split / "target-00002-of-00003.gguf");
  check(refused(), "findTargetGgufs refuses the parts of a split GGUF of another count");
  std::filesystem::rename(split / "target-00002-of-00003.gguf", parts[1]);
  // Whether the other name sorts before the first part's or after it.
  for (const auto &[other, listed] : {std::pair{"other", "other, target"}, std::pair{"tested", "target, tested"}}) {
    const auto renamed = split / (std::string(other) + "-00002-of-00002.gguf");
    std::filesystem::rename(parts[1], renamed);
    std::string refusal;
    try {
      (void)model::findTargetGgufs(split);
    } catch (const model::GgufError &error) {
      refusal = error.what();
    }
    std::filesystem::rename(renamed, parts[1]);
    check(refusal == "target directory mixes the parts of several split GGUFs (" + std::string(listed) +
                         "); a split GGUF is the parts of one name, NAME-0000K-of-0000N.gguf: " + split.string(),
          "findTargetGgufs refuses the parts of several names");
  }

  // Both plans read their files, which stay open.
  const model::OpenGguf wholeGguf({whole}), splitGguf(model::findTargetGgufs(split));
  const model::GgufFile &file = splitGguf.file();
  const std::vector<model::gguf::Image> reference = model::gguf::planImages(wholeGguf.file(), architecture(g), g),
                                        images = model::gguf::planImages(file, architecture(g), g);
  // Whether a source of the parts' plan reads the part that holds its
  // tensor, whose bytes are at the source's offset in that part.
  bool partRead[2]{};
  const auto fromItsPart = [&](const model::gguf::TensorRows &rows) {
    const uint32_t number = partOf.at(rows.name);
    const test_gguf::Bytes &data = target.data(rows.name);
    test_gguf::Bytes read(data.size());
    if (rows.file != &file.source(number)) return false;
    rows.file->readData(rows.offset, read);
    partRead[number] = true;
    return read == data;
  };
  bool same = images.size() == reference.size();
  for (size_t index = 0; same && index < images.size(); ++index) {
    const model::gguf::Image &image = images[index], &expected = reference[index];
    same = image.name == expected.name && image.bytes == expected.bytes &&
           image.fills.size() == expected.fills.size() && image.copies.size() == expected.copies.size() &&
           image.repacks.size() == expected.repacks.size();
    for (size_t fill = 0; same && fill < image.fills.size(); ++fill)
      same = image.fills[fill].offset == expected.fills[fill].offset &&
             image.fills[fill].bytes == expected.fills[fill].bytes;
    for (size_t copy = 0; same && copy < image.copies.size(); ++copy)
      same = image.copies[copy].destination == expected.copies[copy].destination &&
             image.copies[copy].source.name == expected.copies[copy].source.name &&
             fromItsPart(image.copies[copy].source);
    for (size_t at = 0; same && at < image.repacks.size(); ++at) {
      const model::gguf::Repack &repack = image.repacks[at], &wholeRepack = expected.repacks[at];
      uint64_t rows = 0;
      for (const model::gguf::TensorRows &source : repack.sources) rows += source.rows;
      same = repack.format == wholeRepack.format && repack.columns == wholeRepack.columns &&
             repack.plane0 == wholeRepack.plane0 && repack.sources.size() == wholeRepack.sources.size() &&
             std::all_of(repack.sources.begin(), repack.sources.end(), fromItsPart);
      if (!same) break;
      // The rows the GPU repacks, which each source reads from its file.
      std::vector<uint8_t> read(rows * model::ggufRowBytes(kQuantFormats[repack.format], repack.columns)),
          wholeRead(read.size());
      model::readRepackRows(repack, 0, rows, read.data());
      model::readRepackRows(wholeRepack, 0, rows, wholeRead.data());
      same = read == wholeRead;
    }
  }
  check(same && partRead[0] && partRead[1],
        "planner reads each tensor of a split GGUF from its part into the whole file's images");
}

// The dense target's tensors in the first part of a split GGUF, and in each
// of seven more parts as many tensors as one file may list (16,384,
// GgufFile), none of which a block reads, the parts' headers alone, as the
// installer's model check reads them: the plan names each unread tensor once,
// in the order the parts list them, within half a second. It took 5.4 s
// while each was compared with every one named before it.
void checkSplitUnread(const std::filesystem::path &directory) {
  const SmallTarget target = smallTarget(false);
  const model::QwenTargetDimensions &g = target.geometry;
  constexpr uint16_t kParts = 8;
  constexpr uint32_t kUnread = 16384;
  const auto split = directory / "unread";
  std::filesystem::create_directory(split);
  std::vector<std::filesystem::path> parts;
  std::string expected = "GGUF tensors this build cannot load: ";
  for (uint16_t number = 0; number < kParts; ++number) {
    std::vector<test_gguf::Key> keys = number ? std::vector<test_gguf::Key>{} : metadata(g);
    for (test_gguf::Key &key :
         test_gguf::splitKeys(number, kParts, int32_t(target.tensors.size() + (kParts - 1) * kUnread)))
      keys.push_back(std::move(key));
    std::vector<Tensor> tensors = number ? std::vector<Tensor>{} : target.tensors;
    for (uint32_t index = 0; number && index < kUnread; ++index) {
      tensors.push_back({"unread." + std::to_string(number) + "." + std::to_string(index), {1}, model::ggml::kF32, {}});
      expected += (number == 1 && !index ? "" : ", ") + tensors.back().name + " (unused)";
    }
    parts.push_back(split / ("part-" + std::to_string(number) + ".gguf"));
    splash::test::writeFile(parts.back(), test_gguf::file(keys, tensors));
  }
  const model::OpenGguf gguf(parts, model::SourceContents::Headers);
  std::string refusal;
  const auto start = std::chrono::steady_clock::now();
  try {
    (void)model::gguf::planImages(gguf.file(), architecture(g), g);
  } catch (const model::GgufError &error) {
    refusal = error.what();
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  check(refusal == expected, "planner names each tensor no block reads in a split GGUF's parts once, in their order");
  check(ms < splash::test::timeBound(500),
        "planner refuses " + std::to_string((kParts - 1) * kUnread) + " tensors no block reads in " +
            std::to_string(ms) + " ms");
}

// A small flint target, its GGUF as llama.cpp writes Flint's: four layers
// that attend, 1 and 2 over a sliding window with RoPE and 0 and 3 over every
// key without, as its two layer patterns state, each with its sinks after its
// attention and its norm before the FFN named ffn_norm; layers 0 and 1 a
// dense FFN, 2 and 3 a MoE of four experts, routed by sigmoid, whose shared
// expert is two routed experts wide and has no gate.
model::QwenTargetDimensions flintGeometry() {
  model::QwenTargetDimensions g;
  g.layers = 4;
  g.hiddenSize = 256;
  g.vocabularySize = 256;
  g.attentionWidth = 512; // four query heads of 128
  g.attentionQueryHeads = 4;
  g.attentionKvHeads = 1;
  g.attentionHeadDimension = 128;
  g.attentionGate = false;
  g.rotaryPairs = 64;
  g.rotaryTheta = 1e4F;
  g.slidingWindow = 33;
  g.slidingLayers = 0b0110;
  g.unrotatedLayers = 0b1001;
  g.fullAttentionPeriod = 1;
  g.ffnKind = model::QwenFfnKind::SparseMoe;
  g.intermediateSize = 256;
  g.experts = 4;
  g.expertsPerToken = 2;
  g.expertIntermediateSize = 256;
  g.moeRouter = splash::ops::MoeRouter::SigmoidNormalized;
  g.sharedExpertSlices = 2;
  g.sharedExpertGate = false;
  g.leadingDenseLayers = 2;
  return g;
}

// Flint's GGUF plans its layers as llama.cpp writes them: every layer's
// attention (ungated queries) and sinks, the norm before the FFN, the
// leading layers' dense FFN and the others' MoE, whose shared expert runs as
// two slices of the routed width and has no gate; its streamed experts are
// the MoE layers' alone. Its metadata names each mismatch, its layer
// patterns' among them, scaled routing weights and a RoPE over part of a
// head, and its tensors a missing sink, sinks of BF16 (llama.cpp writes them
// F32) and a router bias no block reads, which the plan refuses rather
// than drops.
void checkFlint(const std::filesystem::path &directory) {
  const model::QwenTargetDimensions g = flintGeometry();
  std::vector<Tensor> tensors = targetTensors(
      g, {{"attn_q.weight", kQ8_0},         {"attn_k.weight", kQ8_0},         {"attn_v.weight", kQ8_0},
          {"attn_output.weight", kQ8_0},    {"ffn_gate.weight", kQ8_0},       {"ffn_up.weight", kQ8_0},
          {"ffn_down.weight", kQ8_0},       {"ffn_gate_exps.weight", kQ4_K},  {"ffn_up_exps.weight", kQ4_K},
          {"ffn_down_exps.weight", kQ5_K},  {"ffn_gate_shexp.weight", kQ8_0}, {"ffn_up_shexp.weight", kQ8_0},
          {"ffn_down_shexp.weight", kQ8_0}, {"output.weight", kQ8_0},         {"token_embd.weight", kQ8_0}});
  randomize(tensors, 1100);
  const auto path = directory / "flint.gguf";
  const auto planned = [&](const std::vector<test_gguf::Key> &keys, const std::vector<Tensor> &written,
                           model::gguf::PlanOptions options = {}) {
    splash::test::writeFile(path, test_gguf::file(keys, written));
    return plan(path, g, options);
  };
  const Plan flint = planned(metadata(g), tensors);
  check(!flint.error && flint.images.size() == g.layers + 2,
        "planner plans the Flint target" + (flint.error ? ": " + *flint.error : ""));
  if (flint.error) return;
  for (uint32_t layer = 0; layer < g.layers; ++layer) {
    const model::gguf::Image &image = flint.images[layer];
    const std::string p = "blk." + std::to_string(layer) + ".";
    const auto *query = repackOf(image, p + "attn_q.weight");
    check(query && query->rows == g.attentionWidth && image.type == 1,
          "planner plans layer " + std::to_string(layer) + "'s queries without a gate");
    for (const std::string name : {"attn_norm.weight", "attn_sinks.weight", "ffn_norm.weight"})
      check(asStored(copyOf(image, p + name), tensorNamed(tensors, p + name).data),
            "planner copies the F32 tensor as stored: " + p + name);
    const bool moe = layer >= g.leadingDenseLayers;
    check(bool(repackOf(image, p + "ffn_gate.weight")) != moe && bool(copyOf(image, p + "ffn_gate_inp.weight")) == moe,
          "planner plans layer " + std::to_string(layer) + "'s " + (moe ? "MoE" : "dense FFN"));
    if (!moe) continue;
    const auto *gate = repackOf(image, p + "ffn_gate_shexp.weight");
    const auto *down = repackOf(image, p + "ffn_down_shexp.weight");
    check(gate && gate->rows == 2 * g.expertIntermediateSize && down && down->rows == 2 * g.hiddenSize &&
              down->columns == g.expertIntermediateSize && down->sources.size() == 2 &&
              down->sources[0].windows == 2 && down->sources[0].window == 0 && down->sources[1].window == 1,
          "planner plans layer " + std::to_string(layer) + "'s shared expert as two slices of the routed width");
  }
  const auto expertsOf = [](const Plan &result) {
    std::vector<bool> streams;
    for (uint32_t layer = 0; layer < 4; ++layer) streams.push_back(result.images[layer].experts.has_value());
    return streams;
  };
  const Plan streamed = planned(metadata(g), tensors, {.streamExperts = true});
  check(!streamed.error && streamsExperts(flint, streamed) &&
            expertsOf(streamed) == std::vector<bool>{false, false, true, true} &&
            model::gguf::streamedExperts(std::span(streamed.images).subspan(2, 2)).size() == 2,
        "planner streams the experts of the MoE layers alone");

  const auto withKey = [&](const test_gguf::Key &replacement) {
    std::vector<test_gguf::Key> keys = metadata(g);
    for (test_gguf::Key &key : keys)
      if (key.name == replacement.name) key = replacement;
    return keys;
  };
  check(names(planned(withKey(test_gguf::boolArrayKey("flint.attention.rope_pattern", {true, true, true, false})),
                      tensors),
              {"does not match the target: attention.rope_pattern"}),
        "planner names a RoPE pattern of other layers");
  std::vector<test_gguf::Key> unpatterned = metadata(g);
  std::erase_if(unpatterned, [](const test_gguf::Key &key) { return key.name.ends_with("_pattern"); });
  check(names(planned(unpatterned, tensors),
              {"attention.sliding_window_pattern, attention.rope_pattern"}),
        "planner names each missing layer pattern");
  check(names(planned(withKey(test_gguf::uint32Key("flint.expert_gating_func", 1)), tensors),
              {"expert_gating_func 1 (expected 2)"}),
        "planner refuses a softmax router");
  check(names(planned(withKey(test_gguf::uint32Key("flint.leading_dense_block_count", 1)), tensors),
              {"leading_dense_block_count 1 (expected 2)"}),
        "planner names other leading dense layers");
  check(names(planned(withKey(test_gguf::float32Key("flint.expert_weights_scale", 2.5F)), tensors),
              {"expert_weights_scale 2.5 (expected 1)"}),
        "planner refuses scaled routing weights");
  // Its GGUFs state no rotated dimensions; one that does states the whole
  // head's.
  std::vector<test_gguf::Key> rotary = metadata(g);
  rotary.push_back(test_gguf::uint32Key("flint.rope.dimension_count", 2 * g.rotaryPairs));
  check(!planned(rotary, tensors).error, "planner plans a Flint GGUF that states its rotated dimensions");
  rotary.back() = test_gguf::uint32Key("flint.rope.dimension_count", g.rotaryPairs);
  check(names(planned(rotary, tensors), {"rope.dimension_count 64 (expected 128)"}),
        "planner names a RoPE over part of the head");
  std::vector<Tensor> sinkless = tensors;
  std::erase_if(sinkless, [](const Tensor &tensor) { return tensor.name == "blk.3.attn_sinks.weight"; });
  check(names(planned(metadata(g), sinkless), {"attn_sinks.weight (missing) in 1 layer"}),
        "planner names a missing sink");
  std::vector<Tensor> bfloat16Sinks = tensors;
  Tensor &sinks = tensorNamed(bfloat16Sinks, "blk.3.attn_sinks.weight");
  sinks.type = model::ggml::kBF16;
  sinks.data.resize(sizeof(uint16_t) * g.attentionQueryHeads);
  check(names(planned(metadata(g), bfloat16Sinks), {"attn_sinks.weight (BF16) in 1 layer"}),
        "planner refuses sinks of BF16");
  std::vector<Tensor> biased = tensors;
  biased.push_back({"blk.2.ffn_exp_probs_b.bias", {g.experts}, model::ggml::kF32, test_gguf::Bytes(4 * g.experts)});
  check(names(planned(metadata(g), biased), {"ffn_exp_probs_b.bias (unused) in 1 layer"}),
        "planner refuses a router bias no block reads");
  // The multi-token prediction block the header declares after the target's
  // layers is not the target's to read; a block past those is refused.
  std::vector<test_gguf::Key> predicting = withKey(test_gguf::uint32Key("flint.block_count", g.layers + 1));
  predicting.push_back(test_gguf::uint32Key("flint.nextn_predict_layers", 1));
  for (const uint32_t block : {g.layers, g.layers + 1}) {
    std::vector<Tensor> withBlock = tensors;
    withBlock.push_back({"blk." + std::to_string(block) + ".nextn.eh_proj.weight", {g.hiddenSize}, model::ggml::kF32,
                         test_gguf::Bytes(4 * g.hiddenSize)});
    const Plan plan = planned(predicting, withBlock);
    check(block == g.layers ? !plan.error : names(plan, {"nextn.eh_proj.weight (unused) in 1 layer"}),
          "planner leaves the declared prediction block alone and refuses one past it");
  }
  // A BF16 shared expert whose two slices are 384 inputs wide: the down tensor's rows of 768 values are whole
  // 256-value blocks, its planes' rows of 384 are not, so as published the planes take BF16's form of 64-element
  // blocks, as every 16-bit row that is not whole 256-value blocks does; under q8, Q8_0's, each slice built from its
  // window of the values.
  model::QwenTargetDimensions sliced = flintGeometry();
  sliced.expertIntermediateSize = 384;
  std::vector<Tensor> slicedTensors = targetTensors(
      sliced, {{"attn_q.weight", kQ8_0},        {"attn_k.weight", kQ8_0},         {"attn_v.weight", kQ8_0},
               {"attn_output.weight", kQ8_0},   {"ffn_gate.weight", kQ8_0},       {"ffn_up.weight", kQ8_0},
               {"ffn_down.weight", kQ8_0},      {"ffn_gate_exps.weight", kQ8_0},  {"ffn_up_exps.weight", kQ8_0},
               {"ffn_down_exps.weight", kQ8_0}, {"ffn_gate_shexp.weight", kQ8_0}, {"ffn_up_shexp.weight", kQ8_0},
               {"ffn_down_shexp.weight", model::ggml::kBF16}, {"output.weight", kQ8_0}, {"token_embd.weight", kQ8_0}});
  randomize(slicedTensors, 1101);
  splash::test::writeFile(path, test_gguf::file(metadata(sliced), slicedTensors));
  for (const auto [weights, format] : {std::pair{model::gguf::Float16Weights::Published, GGUF_FMT_BF1664},
                                       std::pair{model::gguf::Float16Weights::Q8_0, GGUF_FMT_Q80}}) {
    const Plan slices = plan(path, sliced, {.weights = weights});
    const model::gguf::Repack *slicedDown =
        slices.error ? nullptr : repackOf(slices.images[2], "blk.2.ffn_down_shexp.weight");
    check(slicedDown && slicedDown->format == format && slicedDown->columns == 384 &&
              slicedDown->rows == 2 * sliced.hiddenSize && slicedDown->sources.size() == 2 &&
              slicedDown->sources[1].window == 1 &&
              slicedDown->sources[0].float16RowBytes == (format == GGUF_FMT_Q80 ? 768 * 2 : 0),
          std::string("planner holds a BF16 shared expert's two 384-input slices in ") + kQuantFormats[format].name +
              (slices.error ? ": " + *slices.error : ""));
  }
}

// llama.cpp NVFP4 weights each beside an F32 .scale and the .input_scale of
// NVIDIA's W4A4 activations, of one value or one per expert of an experts
// tensor: the planner reads the .input_scale, which a weights-only decode
// does not apply, and plans the file. An .input_scale beside a weight of
// another type is refused as unused, and one of another count than its
// .scale by name.
void checkNvfp4InputScale(const std::filesystem::path &directory) {
  // `name` as llama.cpp NVFP4, beside an F32 .scale and .input_scale of
  // `values` values each.
  const auto nvfp4 = [](std::vector<Tensor> &tensors, const std::string &name, uint64_t values) {
    Tensor &weight = tensorNamed(tensors, name);
    uint64_t rows = 1;
    for (size_t i = 1; i < weight.dims.size(); ++i) rows *= weight.dims[i];
    weight.type = model::ggml::kNVFP4;
    weight.data = blockNvfp4Fixture(uint32_t(rows), uint32_t(weight.dims[0]), 47);
    const std::string stem = name.substr(0, name.size() - std::string_view(".weight").size());
    for (const char *suffix : {".scale", ".input_scale"})
      tensors.push_back({stem + suffix, {values}, model::ggml::kF32, floatValues(values, 48)});
  };
  for (const bool moe : {false, true}) {
    SmallTarget target = smallTarget(moe);
    const model::QwenTargetDimensions &g = target.geometry;
    const std::string kind = moe ? "MoE" : "dense";
    std::vector<Tensor> &tensors = target.tensors;
    if (moe) {
      for (const char *name : {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"})
        nvfp4(tensors, name, g.experts);
      for (const char *name : {"blk.0.attn_gate.weight", "blk.0.ffn_up_shexp.weight", "output.weight"})
        nvfp4(tensors, name, 1);
    } else {
      for (const char *name : {"blk.0.attn_gate.weight", "blk.0.ffn_up.weight", "blk.1.attn_output.weight"})
        nvfp4(tensors, name, 1);
    }
    const auto path = directory / (kind + "-nvfp4-input-scale.gguf");
    const auto planned = [&](const std::vector<Tensor> &withTensors) {
      writeGguf(path, withTensors, g);
      return plan(path, g);
    };
    const Plan scaled = planned(tensors);
    check(!scaled.error, "planner plans the " + kind + " target's NVFP4 weights beside an .input_scale" +
                             (scaled.error ? ": " + *scaled.error : ""));
    // One of another count than its .scale.
    const std::string input = moe ? "blk.0.ffn_gate_exps.input_scale" : "blk.0.ffn_up.input_scale";
    const uint64_t other = moe ? 1 : 2;
    std::vector<Tensor> miscounted = tensors;
    tensorNamed(miscounted, input) = {input, {other}, model::ggml::kF32, floatValues(other, 49)};
    check(names(planned(miscounted),
                {input + (moe ? " must hold one F32 value per expert for " : " must hold one F32 value for ")}),
          "planner refuses an .input_scale of another count than its .scale: " + input);
    if (moe) continue;
    // One beside a Q4_K weight.
    std::vector<Tensor> beside = tensors;
    beside.push_back({"blk.0.attn_qkv.input_scale", {1}, model::ggml::kF32, floatValues(1, 50)});
    check(tensorNamed(beside, "blk.0.attn_qkv.weight").type == kQ4_K &&
              names(planned(beside), {"attn_qkv.input_scale (unused) in 1 layer"}),
          "planner refuses an .input_scale beside a Q4_K weight as unused");
    // One with no weight.
    std::vector<Tensor> alone = tensors;
    alone.push_back({"blk.0.attn_k_proj.input_scale", {1}, model::ggml::kF32, floatValues(1, 51)});
    check(names(planned(alone), {"attn_k_proj.input_scale (unused) in 1 layer"}),
          "planner refuses an .input_scale with no weight as unused");
  }
}

// A small inkling2_loop target, its GGUF as llama.cpp's converter writes
// Inkling-2-Mini's: six weight layers of 256, layers 2 and 3 looped twice
// (blocks of two layers), so eight applications; layers 1, 3 and 5 attend
// every key, the others slide; four query heads of 128 over one KV head, a
// relative score of 16 per head; four experts of 256, their fused gate and
// up and their down NVFP4 with an F32 .scale per expert but in the last block,
// Q5_K and Q8_0 (inkling2Tensors); 250 of its 256 vocabulary rows tokens.
model::Inkling2LoopLayout inkling2Layout() {
  model::Inkling2LoopLayout g;
  g.weightLayers = 6;
  g.loopFirstLayer = 2;
  g.loopEndLayer = 4;
  g.loopPasses = 2;
  g.blockResidualPeriod = 2;
  g.slidingWeightLayers = 0b010101;
  g.layers = g.schedule().applications();
  g.hiddenSize = 256;
  g.vocabularySize = 256;
  g.vocabularyTokens = 250;
  g.attentionWidth = 512;
  g.attentionQueryHeads = 4;
  g.attentionKvHeads = 1;
  g.attentionHeadDimension = 128;
  g.packedFullWidth = g.queryProjectionWidth();
  g.relativeExtent = 32;
  g.slidingWindow = 33;
  g.slidingLayers = g.schedule().slidingApplications();
  g.unrotatedLayers = (uint64_t{1} << g.layers) - 1;
  g.experts = 4;
  g.expertsPerToken = 2;
  g.expertIntermediateSize = 256;
  return g;
}

// The bytes a copy's or a repack's source rows hold in their file: its rows
// as stored (NVFP4's or a float's that the writer converts) and its tensor
// scale's values.
std::vector<uint8_t> sourceBytes(const model::gguf::TensorRows &rows) {
  const uint64_t stored = rows.ggufNvfp4RowBytes ? rows.ggufNvfp4RowBytes
                          : rows.float16RowBytes ? rows.float16RowBytes
                                                 : rows.rowBytes;
  std::vector<uint8_t> bytes(rows.rows * stored + rows.scale.bytes);
  rows.file->readData(rows.offset + rows.first * stored, std::span(bytes).first(rows.rows * stored));
  if (rows.scale.bytes)
    rows.scale.file->readData(rows.scale.offset, std::span(bytes).subspan(rows.rows * stored));
  return bytes;
}
// Whether two plans write the same images: the same sections and fills, the
// same bytes copied to each place, converted alike (copies as stored compared
// by the bytes they write, however many copies write them), and the same
// repacks of sources reading the same bytes.
bool samePlannedImages(const std::vector<model::gguf::Image> &left, const std::vector<model::gguf::Image> &right) {
  // Each copy's source bytes at its destination, and its conversion there.
  const auto copied = [](const model::gguf::Image &image) {
    std::pair<std::vector<uint8_t>, std::map<uint64_t, model::gguf::Conversion>> result{
        std::vector<uint8_t>(image.bytes), {}};
    for (const model::gguf::Fill &fill : image.fills)
      std::copy(fill.bytes.begin(), fill.bytes.end(), result.first.begin() + int64_t(fill.offset));
    for (const model::gguf::Copy &copy : image.copies) {
      const std::vector<uint8_t> bytes = sourceBytes(copy.source);
      std::copy(bytes.begin(), bytes.end(), result.first.begin() + int64_t(copy.destination));
      if (copy.conversion != model::gguf::Conversion::None) result.second[copy.destination] = copy.conversion;
    }
    return result;
  };
  const auto sameRows = [](const model::gguf::TensorRows &a, const model::gguf::TensorRows &b) {
    return a.type == b.type && a.rows == b.rows && a.rowBytes == b.rowBytes && a.order.from == b.order.from &&
           a.windows == b.windows && a.window == b.window && a.scale.rowsPerValue == b.scale.rowsPerValue &&
           sourceBytes(a) == sourceBytes(b);
  };
  if (left.size() != right.size()) return false;
  for (size_t index = 0; index < left.size(); ++index) {
    const model::gguf::Image &a = left[index], &b = right[index];
    if (a.name != b.name || a.layer != b.layer || a.type != b.type || a.bytes != b.bytes ||
        a.residentBytes != b.residentBytes || a.repacks.size() != b.repacks.size() || copied(a) != copied(b))
      return false;
    for (size_t i = 0; i < a.repacks.size(); ++i) {
      const model::gguf::Repack &x = a.repacks[i], &y = b.repacks[i];
      if (x.format != y.format || x.rows != y.rows || x.columns != y.columns || x.plane0 != y.plane0 ||
          x.plane1 != y.plane1 || x.meta != y.meta || x.sources.size() != y.sources.size())
        return false;
      for (size_t source = 0; source < x.sources.size(); ++source)
        if (!sameRows(x.sources[source], y.sources[source])) return false;
    }
  }
  return true;
}

// Inkling-2-Mini's GGUF plans an image per weight layer (not per
// application), then the head's and the embedding's: each layer's queries,
// gate and relative scores beside its BF16 sink projection as stored (a
// quantized one's F32 values), a full layer's BF16 tap projections, a loop
// layer's F32 gates as stored (a quantized one's F32 values), its
// experts and their scales (each experts tensor's .scale, NVFP4's not in its
// rows' g, or 1s without one, also beside experts of other formats), and the
// experts that stream its layers'. Its metadata names each mismatch (a head
// count of a layer, the loop's passes, the tokens) and its tensors a missing
// sink projection and a shared expert no section reads.
void checkInkling2(const std::filesystem::path &directory) {
  const model::Inkling2LoopLayout g = inkling2Layout();
  std::vector<Tensor> tensors = inkling2Tensors(g, 1200);
  const auto path = directory / "inkling2.gguf";
  const auto planned = [&](const std::vector<test_gguf::Key> &keys, const std::vector<Tensor> &written,
                           model::gguf::PlanOptions options = {}) -> Plan {
    splash::test::writeFile(path, test_gguf::file(keys, written));
    try {
      model::WeightSource source(path);
      const model::GgufFile gguf(source);
      return {model::ggufTargetPlan(g).images(gguf, options), std::nullopt};
    } catch (const model::GgufError &error) {
      return {{}, error.what()};
    }
  };
  const Plan plan = planned(inkling2Metadata(g), tensors);
  check(!plan.error && plan.images.size() == g.weightLayers + 2,
        "planner plans the Inkling-2-Mini target, an image per weight layer" + (plan.error ? ": " + *plan.error : ""));
  if (plan.error) return;
  for (uint32_t layer = 0; layer < g.weightLayers; ++layer) {
    const model::gguf::Image &image = plan.images[layer];
    const std::string p = "blk." + std::to_string(layer) + ".", which = "layer " + std::to_string(layer) + "'s ";
    const auto *rel = repackOf(image, p + "attn_rel.weight");
    const std::string sinks = p + "attn_sink_proj.weight";
    check(image.type == 1 && rel && rel->rows == g.relativeWidth() &&
              asStored(copyOf(image, sinks), tensorNamed(tensors, sinks).data),
          "planner plans " + which + "relative scores and its BF16 sink projection as stored");
    check(bool(copyOf(image, p + "attn_k_conv_proj.weight")) == !g.slides(layer) &&
              bool(copyOf(image, p + "attn_norm.weight")) == g.slides(layer) &&
              bool(copyOf(image, p + "attn_res_query.weight")) == (layer != 0),
          "planner plans " + which + "input norms, taps and block mix queries by its kind");
    const bool looped = layer >= g.loopFirstLayer && layer < g.loopEndLayer;
    check(bool(copyOf(image, p + "loop_q_ctrl_down.weight")) == looped &&
              bool(copyOf(image, p + "loop_msg_query.weight")) == looped,
          "planner plans " + which + "message gates where it loops");
    const auto *gate = repackOf(image, p + "ffn_gate_up_exps.weight");
    const auto *down = repackOf(image, p + "ffn_down_exps.weight");
    // NVFP4 experts with a scale per expert but in the last block, whose are Q5_K and Q8_0.
    const bool nvfp4 = layer + g.blockResidualPeriod < g.weightLayers;
    const std::string gateUp = p + "ffn_gate_up_exps.scale", downScale = p + "ffn_down_exps.scale";
    check(gate && down && gate->sources.size() == g.experts &&
              gate->format == (nvfp4 ? GGUF_FMT_NVFP4 : GGUF_FMT_Q5K) &&
              down->format == (nvfp4 ? GGUF_FMT_NVFP4 : GGUF_FMT_Q80) && !gate->sources.front().scale.rowsPerValue &&
              !down->sources.front().scale.rowsPerValue &&
              expertScaleRows(image, g.experts) ==
                  (nvfp4 ? std::vector<std::string>{gateUp, gateUp, downScale} : std::vector<std::string>(3, "1")),
          "planner reads " + which + "experts and their scales, the fused gate/up's for gate and up, 1s without");
  }
  const Plan streamed = planned(inkling2Metadata(g), tensors, {.streamExperts = true});
  check(!streamed.error && streamsExperts(plan, streamed) &&
            expertScaleRows(streamed.images[0], g.experts) == expertScaleRows(plan.images[0], g.experts),
        "planner streams the experts of every weight layer, their scales in its image");
  // A .scale beside experts of any format, as Unsloth keeps beside the experts it quantized from NVFP4 to others.
  {
    std::vector<Tensor> scaled = tensors;
    const std::string p = "blk." + std::to_string(g.weightLayers - 1) + ".";
    for (const char *experts : {"ffn_gate_up_exps", "ffn_down_exps"}) {
      Tensor scale = tensorNamed(tensors, "blk.0." + std::string(experts) + ".scale");
      scale.name = p + experts + ".scale";
      scaled.push_back(std::move(scale));
    }
    const Plan quantized = planned(inkling2Metadata(g), scaled);
    check(!quantized.error &&
              expertScaleRows(quantized.images[g.weightLayers - 1], g.experts) ==
                  std::vector<std::string>{p + "ffn_gate_up_exps.scale", p + "ffn_gate_up_exps.scale",
                                           p + "ffn_down_exps.scale"},
          "planner reads the scales of Q5_K and Q8_0 experts" + (quantized.error ? ": " + *quantized.error : ""));
  }
  // Experts 320 wide: the down projection's NVFP4 rows are not whole 256-element blocks, and take NVFP4's form of
  // 64-element blocks; the gate and up, of 256 inputs, NVFP4's own.
  {
    model::Inkling2LoopLayout wide = g;
    wide.expertIntermediateSize = 320;
    splash::test::writeFile(path, test_gguf::file(inkling2Metadata(wide), inkling2Tensors(wide, 1300)));
    model::WeightSource source(path);
    const model::GgufFile gguf(source);
    const std::vector<model::gguf::Image> images = model::ggufTargetPlan(wide).images(gguf, {});
    const auto *down = repackOf(images[0], "blk.0.ffn_down_exps.weight");
    const auto *gate = repackOf(images[0], "blk.0.ffn_gate_up_exps.weight");
    check(down && gate && down->format == GGUF_FMT_NVFP464 && down->columns == 320 &&
              gate->format == GGUF_FMT_NVFP4,
          "planner holds NVFP4 rows that are not whole 256-element blocks in NVFP4's 64-element form");
  }

  // The engine test's target (Inkling2Fixtures.hpp inkling2EngineLayout), of seeded values: a layout its loader
  // takes, and a GGUF that plans.
  {
    const model::Inkling2LoopLayout engine = inkling2EngineLayout();
    model::requireInkling2Layout(engine);
    writeInkling2Gguf(path, engine, 1400);
    model::WeightSource source(path);
    const model::GgufFile gguf(source);
    check(model::ggufTargetPlan(engine).images(gguf, {}).size() == engine.weightLayers + 2,
          "planner plans the engine test's Inkling-2-Mini target");
  }
  const auto withKey = [&](const test_gguf::Key &replacement) {
    std::vector<test_gguf::Key> keys = inkling2Metadata(g);
    for (test_gguf::Key &key : keys)
      if (key.name == replacement.name) key = replacement;
    return keys;
  };
  std::vector<int32_t> heads(g.weightLayers, int32_t(g.attentionQueryHeads));
  heads[3] = 8;
  check(names(planned(withKey(test_gguf::int32ArrayKey("inkling2_loop.attention.head_count", heads)), tensors),
              {"does not match the target: attention.head_count"}),
        "planner names a layer's other head count");
  check(names(planned(withKey(test_gguf::uint32Key("inkling2_loop.loop.count", 3)), tensors),
              {"loop.count 3 (expected 2)"}),
        "planner names other loop passes");
  check(names(planned(withKey(test_gguf::uint32Key("inkling2_loop.vocab_size_unpadded", 256)), tensors),
              {"vocab_size_unpadded 256 (expected 250)"}),
        "planner names other tokens of the vocabulary");
  std::vector<Tensor> sinkless = tensors;
  std::erase_if(sinkless, [](const Tensor &tensor) { return tensor.name == "blk.4.attn_sink_proj.weight"; });
  check(names(planned(inkling2Metadata(g), sinkless), {"attn_sink_proj.weight (missing) in 1 layer"}),
        "planner names a missing sink projection");
  std::vector<Tensor> shared = tensors;
  shared.push_back({"blk.1.ffn_gate_shexp.weight", {g.hiddenSize, g.expertIntermediateSize}, kQ8_0,
                    test_gguf::Bytes(g.hiddenSize * g.expertIntermediateSize / 32 * 34)});
  check(names(planned(inkling2Metadata(g), shared), {"ffn_gate_shexp.weight (unused) in 1 layer"}),
        "planner refuses a shared expert no section reads");

  // Quantized message gates, as AtomicChat's Q8_0 and Q5_0, and sink projections, as llama-quantize's files keep
  // them in their queries' format: each the F32 values it decodes to, a float tensor, so that no sink projection is a
  // fourth quantized segment of its packed projection.
  {
    std::vector<Tensor> quantized = tensors;
    const std::string p = "blk." + std::to_string(g.loopFirstLayer) + ".";
    for (const auto &[stem, format] :
         {std::pair{p + "loop_q_ctrl_", gguf_reference::Q80}, std::pair{p + "loop_ffn_ctrl_", gguf_reference::Q50}})
      for (const char *part : {"down.weight", "forget.weight", "gain.weight"}) {
        Tensor &gate = tensorNamed(quantized, stem + part);
        gate.type = kQuantFormats[format].ggml_type;
        gate.data = fixture(format, uint32_t(gate.dims[1]), uint32_t(gate.dims[0]), 1250);
      }
    const std::array sinkFormats{gguf_reference::Q80, gguf_reference::Q4K, gguf_reference::IQ4NL};
    for (uint32_t layer = 0; layer < sinkFormats.size(); ++layer) {
      Tensor &sinks = tensorNamed(quantized, "blk." + std::to_string(layer) + ".attn_sink_proj.weight");
      sinks.type = kQuantFormats[sinkFormats[layer]].ggml_type;
      sinks.data = fixture(sinkFormats[layer], uint32_t(sinks.dims[1]), uint32_t(sinks.dims[0]), 1260 + layer);
    }
    const Plan gates = planned(inkling2Metadata(g), quantized);
    const auto decoded = [&](uint32_t layer, const std::string &name) {
      const model::gguf::Copy *copy = gates.error ? nullptr : copyOf(gates.images[layer], name);
      return copy && copy->conversion == model::gguf::Conversion::DequantizeToFloat32 &&
             copy->source.rows == tensorNamed(quantized, name).dims[1] && !repackOf(gates.images[layer], name);
    };
    const uint32_t loop = g.loopFirstLayer;
    check(!gates.error && decoded(loop, p + "loop_q_ctrl_down.weight") &&
              decoded(loop, p + "loop_ffn_ctrl_gain.weight") &&
              asStored(copyOf(gates.images[loop], p + "loop_k_ctrl_down.weight"),
                       tensorNamed(quantized, p + "loop_k_ctrl_down.weight").data),
          "planner decodes Q8_0 and Q5_0 message gates to F32, F32 ones as stored" +
              (gates.error ? ": " + *gates.error : ""));
    bool sinksDecoded = !gates.error;
    for (uint32_t layer = 0; layer < sinkFormats.size(); ++layer)
      sinksDecoded &= decoded(layer, "blk." + std::to_string(layer) + ".attn_sink_proj.weight");
    check(sinksDecoded, "planner decodes Q8_0, Q4_K and IQ4_NL sink projections to F32");
  }

  // Unsloth's own layout of the same tensors (inkling2): its images are the converter's, byte for byte, its
  // message queries gathered from its two shared tensors; its metadata is held per application and by its own
  // loop keys, and its converter's names are refused.
  {
    const std::vector<Tensor> unslothTensors = unslothInkling2Tensors(g, tensors);
    const auto unslothPath = directory / "inkling2-unsloth.gguf";
    splash::test::writeFile(path, test_gguf::file(inkling2Metadata(g), tensors));
    splash::test::writeFile(unslothPath, test_gguf::file(inkling2Metadata(g, true), unslothTensors));
    model::WeightSource converterSource(path), unslothSource(unslothPath);
    const model::GgufFile converter(converterSource), unsloth(unslothSource);
    for (const bool stream : {false, true})
      check(samePlannedImages(model::ggufTargetPlan(g).images(converter, {.streamExperts = stream}),
                              model::ggufTargetPlan(g).images(unsloth, {.streamExperts = stream})),
            std::string("planner plans Unsloth's layout as the converter's") + (stream ? ", experts streamed" : ""));
  }
  const auto withUnslothKey = [&](const test_gguf::Key &replacement) {
    std::vector<test_gguf::Key> keys = inkling2Metadata(g, true);
    for (test_gguf::Key &key : keys)
      if (key.name == replacement.name) key = replacement;
    return keys;
  };
  const std::vector<Tensor> unslothTensors = unslothInkling2Tensors(g, tensors);
  check(names(planned(withUnslothKey(test_gguf::uint32Key("inkling2.num_loops", 3)), unslothTensors),
              {"num_loops 3 (expected 2)"}),
        "planner names Unsloth's layout's other loop passes");
  std::vector<bool> sliding(g.layers, true);
  check(names(planned(withUnslothKey(test_gguf::boolArrayKey("inkling2.attention.sliding_window_pattern", sliding)),
                      unslothTensors),
              {"does not match the target: attention.sliding_window_pattern"}),
        "planner holds Unsloth's layout's sliding layers per application");
  check(names(planned(inkling2Metadata(g, true), tensors),
              {"loop_attn_down.weight (missing)", "loop_q_ctrl_down.weight (unused)",
               "loop_res_query.weight (missing)"}),
        "planner reads Unsloth's layout by its own names");
}

// A family's Values section gathered from rows of other tensors
// (gguf::Section::gathered), as a GGUF may keep a layer's vectors in rows of
// tensors every layer's share: one section of the rows in the order listed,
// each part a copy of its tensor's rows as stored, the shared tensors read by
// every layer that gathers from them; rows past a tensor's are refused, and a
// missing tensor is named.
void checkGatheredValues(const std::filesystem::path &directory) {
  const model::Inkling2LoopLayout g = inkling2Layout();
  const uint64_t hidden = g.hiddenSize;
  std::vector<Tensor> tensors;
  for (Tensor &tensor : inkling2Tensors(g, 1500))
    if (tensor.name == "output.weight" || tensor.name == "token_embd.weight") tensors.push_back(std::move(tensor));
  tensors.push_back({"shared_a.weight", {hidden, 3}, model::ggml::kF32, floatValues(hidden * 3, 1501)});
  tensors.push_back({"shared_b.weight", {hidden, 2}, model::ggml::kF32, floatValues(hidden * 2, 1502)});
  const auto path = directory / "gathered.gguf";
  using Kind = model::gguf::Section::Kind;
  // Layer l's rows: shared_a's row l + 1, shared_b's rows 0 and 1, shared_a's row l.
  const auto gathered = [&](const std::vector<Tensor> &written, uint64_t first) -> Plan {
    splash::test::writeFile(path, test_gguf::file({test_gguf::stringKey("general.architecture", "test")}, written));
    try {
      model::WeightSource source(path);
      const model::GgufFile gguf(source);
      return {model::gguf::planTargetImages(
                  gguf, g, 2, {},
                  [&](uint32_t layer) {
                    return std::vector<model::gguf::Section>{
                        {Kind::Values, "gathered", 4 * hidden, 0,
                         {{"shared_a.weight", first + layer, 1},
                          {"shared_b.weight", 0, 2},
                          {"shared_a.weight", layer, 1}}}};
                  },
                  {}),
              std::nullopt};
    } catch (const model::GgufError &error) {
      return {{}, error.what()};
    }
  };
  const Plan plan = gathered(tensors, 1);
  check(!plan.error && plan.images.size() == 4, "planner gathers a section from rows of shared tensors" +
                                                    (plan.error ? ": " + *plan.error : ""));
  if (plan.error) return;
  for (uint32_t layer = 0; layer < 2; ++layer) {
    const std::vector<model::gguf::Copy> &copies = plan.images[layer].copies;
    const uint64_t row = hidden * sizeof(float);
    const std::vector<std::tuple<std::string, uint64_t, uint64_t, uint64_t>> expected{
        {"shared_a.weight", layer + 1, 1, 0}, {"shared_b.weight", 0, 2, row}, {"shared_a.weight", layer, 1, 3 * row}};
    bool rows = copies.size() == expected.size();
    for (size_t part = 0; rows && part < copies.size(); ++part) {
      const auto &[name, first, count, offset] = expected[part];
      const model::gguf::Copy &copy = copies[part];
      rows = copy.source.name == name && copy.source.first == first && copy.source.rows == count &&
             copy.source.rowBytes == row && copy.conversion == model::gguf::Conversion::None &&
             copy.destination == copies.front().destination + offset;
    }
    check(rows, "planner copies layer " + std::to_string(layer) + "'s gathered rows in order into one section");
  }
  check(names(gathered(tensors, 2), {"unexpected shape for shared_a.weight"}),
        "planner refuses gathered rows past their tensor's");
  std::vector<Tensor> missing = tensors;
  std::erase_if(missing, [](const Tensor &tensor) { return tensor.name == "shared_b.weight"; });
  check(names(gathered(missing, 1), {"shared_b.weight (missing)"}), "planner names a missing gathered tensor");
}

// A safetensors checkpoint's BF16 or F16 module loads as stored, in the 16-bit
// form whose blocks tile the width its planes hold (quant_float16_form): an
// MLX Flint's leading dense down projection of 320 inputs, as published, in
// bf1664 or f1664, and its shared expert's down projection, two slices of the
// routed width 384, in bf1664, though its whole rows (768) are whole 256-value
// blocks; under q8 both in Q8_0, each slice the reference quantization of its
// window of the values. A module whose planes hold a width of no whole
// 64-value blocks, slices of 96, is refused under either, naming it and that
// width.
void checkSafetensorsFloat16Widths(const std::filesystem::path &directory) {
  const auto flint = [](uint32_t expertWidth) {
    model::FlintLayout g;
    g.layers = 4;
    g.hiddenSize = 256;
    g.vocabularySize = 256;
    g.attentionWidth = 512;
    g.attentionQueryHeads = 4;
    g.attentionKvHeads = 1;
    g.attentionHeadDimension = 128;
    g.packedFullWidth = 512 + 2 * 128;
    g.slidingWindow = 33;
    g.slidingLayers = 0b0110;
    g.unrotatedLayers = 0b1001;
    g.firstDraftMaskToken = 240;
    g.lastDraftMaskToken = 255;
    g.maskToken = 240;
    g.stopTokens = {1, 2};
    g.intermediateSize = 320;
    g.experts = 8;
    g.expertsPerToken = 2;
    g.expertIntermediateSize = expertWidth;
    g.leadingDenseLayers = 2;
    return g;
  };
  const auto bitsAndGroup = [](const std::string &module) {
    return module.find(".switch_mlp.") != std::string::npos ? std::pair{3u, 64u} : std::pair{4u, 64u};
  };
  const std::filesystem::path root = directory / "safetensors-float16";
  std::filesystem::create_directories(root);
  // The checkpoint with `modules` unquantized in `dtype`: normal draws, kept
  // by name as their 16-bit bits. The plan's rows read `checkpoint`, which
  // the last plan opened.
  std::map<std::string, std::vector<uint16_t>> values;
  std::unique_ptr<model::SafetensorsCheckpoint> checkpoint;
  const auto planned = [&](const model::FlintLayout &g, const std::string &dtype,
                           std::initializer_list<std::string> modules,
                           model::gguf::Float16Weights weights) -> Plan {
    std::vector<splash::test::SyntheticTensor> tensors;
    std::mt19937 rng(1700);
    std::normal_distribution<float> draw(0.0f, 0.05f);
    values.clear();
    for (splash::test::SyntheticTensor &tensor : splash::test::mlxTargetTensors(g, bitsAndGroup)) {
      const auto module = std::find_if(modules.begin(), modules.end(), [&](const std::string &name) {
        return tensor.name.starts_with(name + ".");
      });
      if (module == modules.end()) {
        tensors.push_back(std::move(tensor));
        continue;
      }
      if (!tensor.name.ends_with(".weight")) continue; // its scales and biases
      std::vector<uint64_t> shape = tensor.shape;
      shape.back() = shape.back() * 32 / bitsAndGroup(*module).first;
      uint64_t count = 1;
      for (uint64_t dim : shape) count *= dim;
      std::vector<uint16_t> &bits = values[*module];
      bits.resize(count);
      for (uint16_t &value : bits)
        value = dtype == "F16" ? gguf_reference::f2h(draw(rng)) : splash::test::floatToBf16(draw(rng));
      std::vector<uint8_t> data(count * 2);
      std::memcpy(data.data(), bits.data(), data.size());
      tensors.push_back({tensor.name, dtype, std::move(shape), std::move(data)});
    }
    checkpoint.reset();
    splash::test::writeSyntheticShard(root / "model.safetensors", tensors);
    try {
      checkpoint = std::make_unique<model::SafetensorsCheckpoint>(root);
      return {model::safetensors::planImages(*checkpoint, g, model::safetensors::normStorage(*checkpoint, g),
                                             {.weights = weights}),
              std::nullopt};
    } catch (const std::exception &error) {
      return {{}, error.what()};
    }
  };
  const auto repackOf = [](const Plan &result, uint32_t layer,
                           const std::string &module) -> const model::gguf::Repack * {
    if (result.error || layer >= result.images.size()) return nullptr;
    for (const model::gguf::Repack &repack : result.images[layer].repacks)
      if (!repack.sources.empty() && repack.sources.front().name == module) return &repack;
    return nullptr;
  };
  // Whether the repack's planned rows are the module's values as stored, or
  // with q8 the reference Q8_0 of them: row r of window w its row r's columns
  // [w * width, (w + 1) * width).
  const auto plannedRows = [&](const model::gguf::Repack &repack, const std::string &module, uint32_t windows,
                               bool q8, const std::string &dtype) {
    const uint64_t width = repack.columns, sourceRows = repack.rows / windows;
    const uint64_t rowBytes = model::ggufRowBytes(kQuantFormats[repack.format], width);
    std::vector<uint8_t> rows(repack.rows * rowBytes);
    model::readRepackRows(repack, 0, repack.rows, rows.data());
    const std::vector<uint16_t> &bits = values.at(module);
    for (uint64_t row = 0; row < repack.rows; ++row) {
      const uint16_t *window = bits.data() + (row % sourceRows) * windows * width + (row / sourceRows) * width;
      test_gguf::Bytes stored(width * 2);
      std::memcpy(stored.data(), window, stored.size());
      const std::vector<uint8_t> expected =
          q8 ? gguf_reference::quantizeQ8_0(float16Values(stored, dtype == "F16" ? model::ggml::kF16
                                                                                  : model::ggml::kBF16))
             : std::vector<uint8_t>(stored.begin(), stored.end());
      if (expected.size() != rowBytes || std::memcmp(rows.data() + row * rowBytes, expected.data(), rowBytes))
        return false;
    }
    return true;
  };
  const std::string dense = "model.layers.0.mlp.down_proj", shared = "model.layers.2.mlp.shared_expert.down_proj";
  using model::gguf::Float16Weights;
  for (const Float16Weights weights : {Float16Weights::Q8_0, Float16Weights::Published})
    for (const auto &[dtype, stored] : {std::pair{std::string("BF16"), GGUF_FMT_BF1664},
                                        std::pair{std::string("F16"), GGUF_FMT_F1664}}) {
      const bool q8 = weights == Float16Weights::Q8_0;
      const uint32_t form = q8 ? GGUF_FMT_Q80 : stored;
      const Plan result = planned(flint(384), dtype, {dense, shared}, weights);
      check(!result.error, "planner plans an MLX Flint of " + dtype + " down projections" +
                               (result.error ? ": " + *result.error : ""));
      const model::gguf::Repack *down = repackOf(result, 0, dense);
      check(down && down->format == form && down->columns == 320 && plannedRows(*down, dense, 1, q8, dtype),
            "planner loads a " + dtype + " module 320 wide as its values in " + kQuantFormats[form].name);
      const model::gguf::Repack *slices = repackOf(result, 2, shared);
      check(slices && slices->format == form && slices->columns == 384 && slices->rows == 2 * 256 &&
                plannedRows(*slices, shared, 2, q8, dtype),
            "planner loads a " + dtype + " shared expert of two 384-wide slices as its values in " +
                kQuantFormats[form].name);
    }
  const Plan narrow = planned(flint(96), "BF16", {"model.layers.2.mlp.switch_mlp.down_proj", shared},
                              Float16Weights::Published);
  check(names(narrow, {"model.layers.2.mlp.", "rows of 96 values are not whole bf1664 blocks of 64 elements"}),
        "planner refuses a BF16 module whose planes hold 96 inputs, naming it and its width" +
            (narrow.error ? ": " + *narrow.error : ""));
  const Plan narrowQ8 =
      planned(flint(96), "BF16", {"model.layers.2.mlp.switch_mlp.down_proj", shared}, Float16Weights::Q8_0);
  check(names(narrowQ8, {"model.layers.2.mlp.", "96 inputs in q80"}),
        "planner refuses a BF16 module whose Q8_0 planes would hold 96 inputs, naming it and its width" +
            (narrowQ8.error ? ": " + *narrowQ8.error : ""));
}

// An MLX checkpoint's affine modules in groups of 128 at widths of an odd
// number of groups, no whole 256-input superblock, as Qwen3.8-Flash-Next's
// MLX releases hold their shared expert's down projection (8 bits in groups
// of 128 at 640, issue #872): an MLX Flint whose dense down projection takes
// 384 inputs and whose shared expert's down projection two slices of 640, in
// every affine bit width in groups of 128, loads them in their own format. The
// plan's rows are the checkpoint's groups as stored, as native blocks (s, z,
// the codes), and the CPU reference reads each weight from them as MLX does,
// s * q + z. (No MLX tensor holds part of a group: mlx.core.quantize takes
// rows of whole groups, and a width that is not one reads as another group
// size, which the loader refuses by its scales.)
// A small Flint of experts `expertWidth` wide: two dense layers whose down
// projection takes 384 inputs, then MoE layers whose shared expert's down
// projection takes two slices of the experts' width.
model::FlintLayout smallFlint(uint32_t expertWidth) {
  model::FlintLayout g;
  g.layers = 4;
  g.hiddenSize = 256;
  g.vocabularySize = 256;
  g.attentionWidth = 512;
  g.attentionQueryHeads = 4;
  g.attentionKvHeads = 1;
  g.attentionHeadDimension = 128;
  g.packedFullWidth = 512 + 2 * 128;
  g.slidingWindow = 33;
  g.slidingLayers = 0b0110;
  g.unrotatedLayers = 0b1001;
  g.firstDraftMaskToken = 240;
  g.lastDraftMaskToken = 255;
  g.maskToken = 240;
  g.stopTokens = {1, 2};
  g.intermediateSize = 384;
  g.experts = 8;
  g.expertsPerToken = 2;
  g.expertIntermediateSize = expertWidth;
  g.leadingDenseLayers = 2;
  return g;
}

void checkSafetensorsAffineGroups128(const std::filesystem::path &directory) {
  const auto flint = smallFlint;
  const std::string dense = "model.layers.0.mlp.down_proj", shared = "model.layers.2.mlp.shared_expert.down_proj";
  const std::filesystem::path root = directory / "safetensors-affine-g128";
  std::filesystem::create_directories(root);
  // Each down projection's stored codes, scales and biases, by module.
  struct Stored {
    std::vector<uint8_t> weight, scales, biases;
  };
  std::map<std::string, Stored> stored;
  std::unique_ptr<model::SafetensorsCheckpoint> checkpoint;
  const auto planned = [&](const model::FlintLayout &g, uint32_t bits) -> Plan {
    const auto bitsAndGroup = [&](const std::string &module) {
      return module.ends_with("down_proj") ? std::pair{bits, 128u} : std::pair{4u, 64u};
    };
    std::mt19937 rng(872 + bits);
    std::normal_distribution<float> draw(0.0f, 0.02f);
    std::uniform_int_distribution<uint32_t> byte(0, 255);
    stored.clear();
    std::vector<splash::test::SyntheticTensor> tensors = splash::test::mlxTargetTensors(g, bitsAndGroup);
    for (splash::test::SyntheticTensor &tensor : tensors) {
      const std::string module = tensor.name.substr(0, tensor.name.rfind('.'));
      if (module != dense && module != shared) continue;
      uint64_t count = 1;
      for (uint64_t dim : tensor.shape) count *= dim;
      tensor.data.resize(count * (tensor.dtype == "U32" ? 4 : 2));
      if (tensor.dtype == "U32") {
        for (uint8_t &value : tensor.data) value = uint8_t(byte(rng));
        stored[module].weight = tensor.data;
        continue;
      }
      for (uint64_t at = 0; at < count; ++at) {
        const uint16_t value = splash::test::floatToBf16(draw(rng));
        std::memcpy(tensor.data.data() + 2 * at, &value, 2);
      }
      (tensor.name.ends_with(".scales") ? stored[module].scales : stored[module].biases) = tensor.data;
    }
    checkpoint.reset();
    splash::test::writeSyntheticShard(root / "model.safetensors", tensors);
    try {
      checkpoint = std::make_unique<model::SafetensorsCheckpoint>(root);
      return {model::safetensors::planImages(*checkpoint, g, model::safetensors::normStorage(*checkpoint, g)),
              std::nullopt};
    } catch (const std::exception &error) {
      return {{}, error.what()};
    }
  };
  const auto repackOf = [](const Plan &result, uint32_t layer,
                           const std::string &module) -> const model::gguf::Repack * {
    if (result.error || layer >= result.images.size()) return nullptr;
    for (const model::gguf::Repack &repack : result.images[layer].repacks)
      if (!repack.sources.empty() && repack.sources.front().name == module) return &repack;
    return nullptr;
  };
  // Whether the repack's planned rows are the module's stored groups as native blocks, row r of window w its row
  // r's columns [w * width, (w + 1) * width), and the CPU reference's values of them MLX's, fma(q, s, z).
  const auto exact = [&](const model::gguf::Repack &repack, const std::string &module, uint32_t windows) {
    const gguf_reference::Fmt f = gguf_reference::Fmt(repack.format);
    const uint32_t width = uint32_t(repack.columns), sourceRows = uint32_t(repack.rows / windows);
    const uint32_t bits = quant_affine_bits(f), K = width * windows;
    const Stored &s = stored.at(module);
    const std::vector<uint8_t> whole = gguf_reference::mlxNative(f, sourceRows, K, s.weight, s.scales, s.biases);
    const uint64_t rowBytes = model::ggufRowBytes(kQuantFormats[f], width);
    std::vector<uint8_t> rows(repack.rows * rowBytes), expected(rows.size());
    model::readRepackRows(repack, 0, repack.rows, rows.data());
    for (uint64_t row = 0; row < repack.rows; ++row)
      std::memcpy(expected.data() + row * rowBytes,
                  whole.data() + (row % sourceRows) * windows * rowBytes + (row / sourceRows) * rowBytes, rowBytes);
    if (rows != expected) return false;
    std::vector<float> values;
    gguf_reference::repack(f, rows, uint32_t(repack.rows), width, &values);
    for (uint64_t row = 0; row < repack.rows; ++row)
      for (uint32_t k = 0; k < width; ++k) {
        const uint64_t r = row % sourceRows, column = (row / sourceRows) * width + k, group = column / 128;
        uint16_t sb, zb;
        std::memcpy(&sb, s.scales.data() + 2 * (r * (K / 128) + group), 2);
        std::memcpy(&zb, s.biases.data() + 2 * (r * (K / 128) + group), 2);
        const uint32_t code = gguf_reference::affineCode(s.weight.data() + r * (K * bits / 8), bits, uint32_t(column));
        const float mlx = std::fma(float(code), splash::test::bf16ToFloat(sb), splash::test::bf16ToFloat(zb));
        if (std::memcmp(&mlx, &values[row * width + k], 4)) return false;
      }
    return true;
  };
  for (const uint32_t bits : {2u, 3u, 4u, 5u, 6u, 8u}) {
    const uint32_t format = quant_affine_format_of(bits, 128);
    const std::string name = kQuantFormats[format].name;
    const Plan result = planned(flint(640), bits);
    check(!result.error, "planner plans an MLX Flint of " + name + " down projections at 384 and 640 inputs" +
                             (result.error ? ": " + *result.error : ""));
    const model::gguf::Repack *down = repackOf(result, 0, dense);
    check(down && down->format == format && down->columns == 384 && exact(*down, dense, 1),
          "planner keeps an " + name + " module 384 wide as its groups, which the CPU reference reads as MLX does");
    const model::gguf::Repack *slices = repackOf(result, 2, shared);
    check(slices && slices->format == format && slices->columns == 640 && slices->rows == 2 * 256 &&
              exact(*slices, shared, 2),
          "planner keeps an " + name + " shared expert of two 640-wide slices as its groups, which the CPU "
          "reference reads as MLX does");
  }
}

// A finite stored scale need not give finite projection and embedding
// coefficients. The codes here would decode to all zeros in real arithmetic.
void checkScaleOverflow(const std::filesystem::path &directory) {
  const auto root = directory / "scale-overflow";
  std::vector<uint8_t> exponents(256);
  std::iota(exponents.begin(), exponents.end(), 0);
  // The largest BF16 values that encode exactly with e = 246 and e = 247.
  std::vector<uint8_t> wide(2 * 32 * 2);
  wide[0] = 0x60;
  wide[64] = 0x70;
  wide[1] = wide[65] = 0x7f;
  splash::test::writeSyntheticShard(root / "model.safetensors",
                                    {{"codes", "I32", {1, 4}, std::vector<uint8_t>(16, 0x88)},
                                     {"scale", "BF16", {1, 1}, {0, 0x7e}}, // 2^125
                                     {"fp8", "F8_E4M3", {1, 128}},
                                     {"mx", "F8_E4M3", {256, 32}},
                                     {"exponents", "U8", {256, 1}, exponents},
                                     {"wide", "BF16", {2, 32}, wide}});
  const model::SafetensorsCheckpoint checkpoint(root);
  for (const uint32_t f : {GGUF_FMT_ZP4G32, GGUF_FMT_FP8128}) {
    const bool integer = quant_zero_point_format(f);
    const auto &codes = checkpoint.require(integer ? "codes" : "fp8");
    const auto &format = kQuantFormats[f];
    model::gguf::TensorRows source{format.name, format.ggml_type, 0, 1, format.block_bytes, {}, codes.file, {&codes}};
    if (integer) {
      source.safetensors.scales = &checkpoint.require("scale");
      source.safetensors.group = 32; // implicit zero point 8
    } else {
      source.scale.value = 0x1p120F;
    }
    const model::gguf::Repack repack{.format = f, .rows = 1, .columns = format.block_elements, .sources = {source}};
    std::vector<uint8_t> row(format.block_bytes);
    std::string error;
    try {
      model::readRepackRows(repack, 0, 1, row.data());
    } catch (const model::GgufError &e) {
      error = e.what();
    }
    check(error.find(integer ? "non-finite zero-point bias" : "non-finite FP8 coefficient") != std::string::npos,
          std::string(format.name) + " refuses an overflowing coefficient");
  }
  // Streamed experts' planes bypass the row reader. Check each path on
  // one row of the scale tensor at a time, including nonzero offsets.
  const auto &codes = checkpoint.require("mx"), &scales = checkpoint.require("exponents");
  const auto &format = kQuantFormats[GGUF_FMT_MXFP8];
  model::gguf::TensorRows source{"mx", format.ggml_type, 0, 1, format.block_bytes, {}, codes.file, {&codes, &scales}};
  model::gguf::Repack repack{.format = GGUF_FMT_MXFP8, .rows = 1, .columns = 32, .sources = {source}};
  for (bool planes : {false, true}) {
    bool exact = true;
    for (uint32_t e = 0; e < 256; ++e) {
      repack.sources.front().first = e;
      std::array<uint8_t, 33> row{};
      try {
        if (planes)
          model::validateStoredPlanes(repack);
        else
          model::readRepackRows(repack, 0, 1, row.data());
        exact &= e <= 246 && (planes || row[0] == e);
      } catch (const model::GgufError &error) {
        exact &= e >= 247 && std::string_view(error.what()) == "non-finite MXFP8 coefficient of mx";
      }
    }
    check(exact, std::string("MXFP8 ") + (planes ? "stored planes" : "rows") + " accept exactly exponents 0-246");
  }
  const auto &values = checkpoint.require("wide");
  check(model::exactlyMxfp8(*values.file, values.offset, 32, model::ggml::kBF16) &&
            !model::exactlyMxfp8(*values.file, values.offset + 64, 32, model::ggml::kBF16),
        "BF16 experts use MXFP8 only with finite kernel coefficients");
}

// The integer checkpoints of GPTQ, AWQ, AutoRound and compressed-tensors'
// pack-quantized (model/GgufImage.hpp IntegerLayout), each in its own tensor
// names and packing: a small MLX Flint whose dense down projection (256 rows,
// 384 inputs), gate projection (384 rows, 256 inputs) and shared expert's
// down projection (two slices of 640) one layout stores, in 4 and 8 bits, in
// groups of 32, 64 and 128 and of whole rows, with and without zero points
// and column groups (g_idx). Each loads in the zero-point format of its bits
// and the largest of 128, 64 and 32 that divides its group, and the CPU
// reference's value of every weight of its planned rows is, bit for bit, the
// one its method's own dequantization computes from the stored tensors:
// compressed-tensors 0.17's unpack_from_int32 and dequantize ((x_q -
// zero_point) * scale, both stored 2^(b-1) above their signed values), vLLM's
// GPTQ (fixed midpoint for symmetric weights, q_gemm.cu's v1 z + 1 otherwise) and awq_triton.py
// ((q - z) * s, codes and zeros in reverse_awq_order), and its rows read in
// runs from any row on are the same rows. A g_idx that keeps each group's
// columns together loads its groups as it orders them; one of act-order
// groups, a 3-bit tensor and 8-bit AWQ are refused. And
// compressed-tensors' MXFP4 and MXFP8 and Model Optimizer's MXFP8 load as the
// same native rows as MLX's mxfp4 and mxfp8 of the same codes and exponents.
void checkSafetensorsIntegers(const std::filesystem::path &directory) {
  using splash::test::SyntheticTensor;
  enum class Method { CompressedTensors, Gptq, Awq };
  struct Case {
    Method method;
    uint32_t bits;
    int32_t group;   // -1: a whole row (a channel's scale)
    bool zeros = true, bfloat16 = false;
    enum Index { None, Trivial, Shuffled, ActOrder } index = None;
    bool symmetric = false; // GPTQ's sym, independent of the stored zero points
    std::optional<uint32_t> qzerosWord{};
  };
  const model::FlintLayout g = smallFlint(640);
  const std::vector<std::pair<std::string, std::pair<uint64_t, uint64_t>>> modules{
      {"model.layers.0.mlp.down_proj", {256, 384}},
      {"model.layers.0.mlp.gate_proj", {384, 256}},
      {"model.layers.2.mlp.shared_expert.down_proj", {256, 1280}}};
  const std::filesystem::path root = directory / "safetensors-integers";
  std::filesystem::create_directories(root);
  std::unique_ptr<model::SafetensorsCheckpoint> checkpoint;
  // A module's stored tensors by name, as its method writes them.
  std::map<std::string, std::vector<uint8_t>> stored;
  const auto word = [](const std::vector<uint8_t> &data, uint64_t index) {
    uint32_t value;
    std::memcpy(&value, data.data() + 4 * index, 4);
    return value;
  };
  const auto scaleAt = [](const std::vector<uint8_t> &data, uint64_t index, bool bfloat16) {
    uint16_t value;
    std::memcpy(&value, data.data() + 2 * index, 2);
    return bfloat16 ? splash::test::bf16ToFloat(value) : gguf_reference::h2f(value);
  };
  // The method's value of weight (row, column) of module `name` of rows x columns.
  const auto methodValue = [&](const Case &c, const std::string &name, uint64_t rows, uint64_t columns, uint64_t row,
                               uint64_t column) {
    const uint32_t b = c.bits, perWord = 32 / b, mask = (1u << b) - 1;
    const uint64_t group = c.group < 0 ? columns : uint64_t(c.group), groups = (columns + group - 1) / group;
    uint64_t j = column / group;
    if (c.index != Case::None) j = word(stored.at(name + (c.method == Method::Gptq ? ".g_idx" : ".weight_g_idx")), column);
    switch (c.method) {
    case Method::CompressedTensors: {   // unpack_from_int32: unsigned less 2^(b-1); dequantize
      const int q = int((word(stored.at(name + ".weight_packed"), row * (columns / perWord) + column / perWord) >>
                         (b * (column % perWord))) & mask) - int(1u << (b - 1));
      const int zp = c.zeros ? int((word(stored.at(name + ".weight_zero_point"), row / perWord * groups + j) >>
                                    (b * (row % perWord))) & mask) - int(1u << (b - 1))
                             : 0;
      return float(q - zp) * scaleAt(stored.at(name + ".weight_scale"), row * groups + j, c.bfloat16);
    }
    case Method::Gptq: {
      const int q = int((word(stored.at(name + ".qweight"), column / perWord * rows + row) >> (b * (column % perWord))) & mask);
      const uint32_t zeros = word(stored.at(name + ".qzeros"), j * (rows / perWord) + row / perWord);
      const int z = c.symmetric ? int(1u << (b - 1)) : int((zeros >> (b * (row % perWord))) & mask) + 1;
      return float(q - z) * scaleAt(stored.at(name + ".scales"), j * rows + row, c.bfloat16);
    }
    case Method::Awq: {   // awq_triton.py: shifts = reverse_awq_order * 4
      constexpr uint32_t reverse[8] = {0, 4, 1, 5, 2, 6, 3, 7};
      const uint32_t shift = 4 * reverse[row % 8];
      const int q = int((word(stored.at(name + ".qweight"), column * (rows / 8) + row / 8) >> shift) & 15);
      const int z = int((word(stored.at(name + ".qzeros"), j * (rows / 8) + row / 8) >> shift) & 15);
      return float(q - z) * scaleAt(stored.at(name + ".scales"), j * rows + row, c.bfloat16);
    }
    }
    return 0.0F;
  };
  // The checkpoint of the case's modules, every other module MLX's 4 bits in groups of 64.
  const auto planned = [&](const Case &c, uint32_t seed, uint32_t otherGroup = 0) -> Plan {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> bits32;
    std::uniform_real_distribution<float> scale(0.002F, 0.02F);
    stored.clear();
    std::vector<SyntheticTensor> tensors;
    for (SyntheticTensor &tensor : splash::test::mlxTargetTensors(g, [](const std::string &) {
           return std::pair{4u, 64u};
         })) {
      const std::string module = tensor.name.substr(0, tensor.name.rfind('.'));
      if (std::ranges::none_of(modules, [&](const auto &entry) { return entry.first == module; }))
        tensors.push_back(std::move(tensor));
    }
    for (const auto &[name, shape] : modules) {
      const auto [rows, columns] = shape;
      const uint32_t perWord = 32 / c.bits;
      // A remainder of a row's columns is a group of its own, as compressed-tensors stores it (ceil).
      const uint64_t group = c.group < 0 ? columns : uint64_t(c.group), groups = (columns + group - 1) / group;
      const auto add = [&](const std::string &suffix, const std::string &dtype, std::vector<uint64_t> dims) {
        uint64_t count = dtype == "I32" ? 4 : 2;
        for (uint64_t dim : dims) count *= dim;
        std::vector<uint8_t> data(count);
        if (dtype == "I32") {
          for (uint64_t at = 0; at < count; at += 4) {
            const uint32_t value = suffix == ".qzeros" && c.qzerosWord ? *c.qzerosWord : bits32(rng);
            std::memcpy(data.data() + at, &value, 4);
          }
        } else {
          for (uint64_t at = 0; at < count; at += 2) {
            const uint16_t value = c.bfloat16 ? splash::test::floatToBf16(scale(rng)) : gguf_reference::f2h(scale(rng));
            std::memcpy(data.data() + at, &value, 2);
          }
        }
        stored[name + suffix] = data;
        tensors.push_back({name + suffix, dtype, std::move(dims), std::move(data)});
      };
      const auto groupIndex = [&](const std::string &suffix) {
        // Column k's group: its own (Trivial), its group's in a shuffled order of the groups (Shuffled), or the
        // groups dealt out column by column (ActOrder).
        std::vector<uint32_t> order(groups);
        std::iota(order.begin(), order.end(), 0u);
        if (c.index == Case::Shuffled) std::shuffle(order.begin(), order.end(), rng);
        std::vector<uint8_t> data(columns * 4);
        for (uint64_t k = 0; k < columns; ++k) {
          const uint32_t value = c.index == Case::ActOrder ? uint32_t(k % groups) : order[k / group];
          std::memcpy(data.data() + 4 * k, &value, 4);
        }
        stored[name + suffix] = data;
        tensors.push_back({name + suffix, "I32", {columns}, std::move(data)});
      };
      switch (c.method) {
      case Method::CompressedTensors:
        add(".weight_packed", "I32", {rows, columns / perWord});
        add(".weight_scale", c.bfloat16 ? "BF16" : "F16", {rows, groups});
        if (c.zeros) add(".weight_zero_point", "I32", {rows / perWord, groups});
        if (c.index != Case::None) groupIndex(".weight_g_idx");
        tensors.push_back({name + ".weight_shape", "I64", {2}});
        break;
      case Method::Gptq:
        add(".qweight", "I32", {columns / perWord, rows});
        if (c.zeros) add(".qzeros", "I32", {groups, rows / perWord});
        add(".scales", c.bfloat16 ? "BF16" : "F16", {groups, rows});
        if (c.index != Case::None) groupIndex(".g_idx");
        break;
      case Method::Awq:
        add(".qweight", "I32", {columns, rows / perWord});
        add(".qzeros", "I32", {groups, rows / perWord});
        add(".scales", c.bfloat16 ? "BF16" : "F16", {groups, rows});
        break;
      }
    }
    checkpoint.reset();
    splash::test::writeSyntheticShard(root / "model.safetensors", tensors);
    try {
      checkpoint = std::make_unique<model::SafetensorsCheckpoint>(root);
      using model::gguf::IntegerLayout;
      const auto layout = c.method == Method::Gptq ? IntegerLayout::Gptq
                          : c.method == Method::Awq ? IntegerLayout::Awq : IntegerLayout::Rows;
      const bool zeroPoints = c.method == Method::Gptq || c.zeros;
      std::vector<model::gguf::IntegerScheme> schemes{
          {layout, c.bits, c.group < 0 ? 0u : uint32_t(c.group), zeroPoints, {}, c.symmetric}};
      if (otherGroup) schemes.push_back({layout, c.bits, otherGroup, zeroPoints, {}, c.symmetric});
      return {model::safetensors::planImages(*checkpoint, g, model::safetensors::normStorage(*checkpoint, g),
                                             {.integerSchemes = schemes}),
              std::nullopt};
    } catch (const std::exception &error) {
      return {{}, error.what()};
    }
  };
  const auto repackOf = [](const Plan &result, const std::string &module) -> const model::gguf::Repack * {
    for (const model::gguf::Image &image : result.images)
      for (const model::gguf::Repack &repack : image.repacks)
        if (!repack.sources.empty() && repack.sources.front().name == module) return &repack;
    return nullptr;
  };
  // Whether every weight of the module's planned rows is its method's value, bit for bit; a refusal to read them
  // in `error`.
  const auto exact = [&](const Case &c, const model::gguf::Repack &repack, const std::string &name, uint64_t rows,
                         uint64_t columns, std::string *error = nullptr) {
    const uint64_t windows = repack.rows / rows, width = repack.columns;
    const uint64_t rowBytes = model::ggufRowBytes(kQuantFormats[repack.format], width);
    std::vector<uint8_t> native(repack.rows * rowBytes);
    try {
      model::readRepackRows(repack, 0, repack.rows, native.data());
    } catch (const std::exception &refused) {
      if (error) *error = refused.what();
      return false;
    }
    std::vector<float> values;
    gguf_reference::repack(gguf_reference::Fmt(repack.format), native, uint32_t(repack.rows), uint32_t(width), &values);
    for (uint64_t row = 0; row < repack.rows; ++row)
      for (uint64_t k = 0; k < width; ++k) {
        const float method = methodValue(c, name, rows, columns, row % rows, row / rows * width + k);
        if (std::memcmp(&method, &values[row * width + k], 4)) return false;
      }
    return windows * width == columns;
  };
  // Whether the repack's rows read in runs that start and end on any row, as its load's chunks and a streamed
  // expert's pieces read them, are its rows read at once: codes stored along the columns, and zero points packed
  // along the rows, from any row on.
  const auto piecewise = [](const model::gguf::Repack &repack) {
    const uint64_t rowBytes = model::ggufRowBytes(kQuantFormats[repack.format], repack.columns);
    std::vector<uint8_t> whole(repack.rows * rowBytes), pieces(whole.size());
    model::readRepackRows(repack, 0, repack.rows, whole.data());
    for (uint64_t first = 0, run = 1; first < repack.rows; first += run, run = run % 61 * 3 + 1)
      model::readRepackRows(repack, first, std::min(run, repack.rows - first), pieces.data() + first * rowBytes);
    return pieces == whole;
  };
  const std::vector<Case> cases{
      {Method::CompressedTensors, 4, 128, false, true},
      {Method::CompressedTensors, 4, 32, true, true},
      {Method::CompressedTensors, 8, 128, false, true},
      {Method::CompressedTensors, 8, 64, true, false},
      {Method::CompressedTensors, 4, -1, false, true},
      {Method::CompressedTensors, 4, 128, false, true, Case::Trivial},
      {Method::Gptq, 4, 128},
      {Method::Gptq, 4, 32},
      {Method::Gptq, 8, 32},
      {Method::Gptq, 8, 128, true, true},
      {Method::Gptq, 4, -1},
      {Method::Gptq, 4, 128, true, false, Case::Trivial},
      {Method::Gptq, 4, 64, true, false, Case::Shuffled},
      {Method::Awq, 4, 128},
      {Method::Awq, 4, 32},
      {Method::Awq, 4, 64, true, true},
      {Method::CompressedTensors, 4, 96, false, true},
      {Method::CompressedTensors, 4, 256, true, true},
      {Method::Gptq, 4, 160, true, false, Case::Trivial},
      {Method::CompressedTensors, 4, 160, false, true},
      {Method::CompressedTensors, 4, 160, true, true, Case::Trivial},
      // The same stored 8 means 8 with sym, but 9 without it. A v1 exporter can store 7 for symmetric 8.
      {Method::Gptq, 4, 128, true, false, Case::None, true, 0x88888888u},
      {Method::Gptq, 4, 128, true, false, Case::None, true, 0x77777777u},
      {Method::Gptq, 4, 128, true, false, Case::None, false, 0x88888888u},
      {Method::Gptq, 8, 128, true, false, Case::None, true, 0x80808080u},
      {Method::Gptq, 8, 64, true, true, Case::Shuffled, true}};
  const char *methods[] = {"compressed-tensors", "GPTQ", "AWQ"};
  uint32_t seed = 1300;
  for (const Case &c : cases) {
    const std::string label = std::string(methods[int(c.method)]) + " " + std::to_string(c.bits) + "-bit in groups of " +
                              (c.group < 0 ? std::string("whole rows") : std::to_string(c.group)) +
                              (c.symmetric || !c.zeros ? ", symmetric" : "") +
                              (c.qzerosWord ? ", stored zero " + std::to_string(*c.qzerosWord & ((1u << c.bits) - 1)) : "") +
                              (c.bfloat16 ? ", bf16 scales" : ", fp16 scales") +
                              (c.index == Case::Trivial ? ", its g_idx" : c.index == Case::Shuffled ? ", groups reordered by its g_idx" : "");
    const Plan result = planned(c, ++seed);
    check(!result.error, "planner plans " + label + (result.error ? ": " + *result.error : ""));
    for (const auto &[name, shape] : modules) {
      const model::gguf::Repack *repack = repackOf(result, name);
      const uint64_t group = c.group < 0 ? shape.second : uint64_t(c.group);
      const uint32_t formatGroup = group % 128 == 0 ? 128 : group % 64 == 0 ? 64 : 32;
      check(repack && repack->format == quant_zero_point_format_of(c.bits, formatGroup) &&
                exact(c, *repack, name, shape.first, shape.second),
            label + ": " + name + " loads as " + kQuantFormats[quant_zero_point_format_of(c.bits, formatGroup)].name +
                ", each weight its method's value");
      check(repack && piecewise(*repack), label + ": " + name + "'s rows read in runs from any row are its rows");
    }
  }
  {
    const Plan missing = planned({Method::Gptq, 4, 128, false, false, Case::None, true}, 1398);
    check(missing.error && missing.error->find(".qzeros") != std::string::npos,
          "symmetric GPTQ still requires qzeros" + (missing.error ? ": " + *missing.error : ""));
  }
  // Act-order groups: planned (the plan reads no g_idx), refused when the rows are read.
  {
    const Case c{Method::Gptq, 4, 128, true, false, Case::ActOrder};
    const Plan result = planned(c, 1399);
    const model::gguf::Repack *repack = result.error ? nullptr : repackOf(result, modules.front().first);
    std::string error;
    check(repack && !exact(c, *repack, modules.front().first, 256, 384, &error) &&
              error.find("activation order") != std::string::npos,
          "loader refuses GPTQ whose g_idx deals its columns out to act-order groups" +
              (error.empty() ? std::string() : ": " + error));
  }
  // Groups of 256 over the 384 columns of the first module, two of them: the shapes tell groups of 192, which
  // would take columns 192-255 into the second group. If both 192 and 256 are declared, refuse the ambiguity
  // unless a g_idx gives each column's group, by which each weight is its method's value.
  for (const Method method : {Method::CompressedTensors, Method::Gptq}) {
    Case c{method, 4, 256};
    const std::string label = std::string(methods[int(method)]) + " 4-bit in groups of 256 over 384 columns";
    const Plan refused = planned(c, 1410 + int(method), 192);
    check(refused.error && refused.error->find(modules.front().first + " holds 2 groups of 384 columns") !=
                               std::string::npos,
          "planner refuses " + label + " without a g_idx" + (refused.error ? ": " + *refused.error : ""));
    c.index = Case::Trivial;
    const Plan result = planned(c, 1420 + int(method), 192);
    const model::gguf::Repack *repack = result.error ? nullptr : repackOf(result, modules.front().first);
    check(repack && exact(c, *repack, modules.front().first, 256, 384),
          "planner loads " + label + " by its g_idx, each weight its method's value" +
              (result.error ? ": " + *result.error : ""));
  }
  for (const Case &c : {Case{Method::Gptq, 3, 128}, Case{Method::Awq, 8, 128}, Case{Method::CompressedTensors, 2, 32}}) {
    const Plan result = planned(c, 1400 + c.bits);
    check(result.error && result.error->find("integer weights load as 4 or 8 bits") != std::string::npos,
          std::string("planner refuses ") + methods[int(c.method)] + " " + std::to_string(c.bits) + "-bit" +
              (result.error ? ": " + *result.error : ""));
  }

  // MXFP4 and MXFP8: MLX's modules against compressed-tensors' and Model Optimizer's of the same bytes.
  for (const bool mxfp8 : {false, true}) {
    std::mt19937 rng(1500 + mxfp8);
    const auto [rows, columns] = modules.front().second;
    const std::string name = modules.front().first;
    std::vector<uint8_t> codes(rows * columns / (mxfp8 ? 1 : 2)), exponents(rows * columns / 32);
    for (uint8_t &byte : codes) byte = uint8_t(rng());
    if (mxfp8)
      for (uint8_t &byte : codes)
        if ((byte & 0x7F) == 0x7F) byte ^= 1;
    for (uint8_t &byte : exponents) byte = uint8_t(110 + rng() % 20);
    const auto nativeRows = [&](bool mlx) -> std::optional<std::pair<uint32_t, std::vector<uint8_t>>> {
      std::vector<SyntheticTensor> tensors;
      for (SyntheticTensor &tensor : splash::test::mlxTargetTensors(g, [](const std::string &) {
             return std::pair{4u, 64u};
           }))
        if (tensor.name.substr(0, tensor.name.rfind('.')) != name) tensors.push_back(std::move(tensor));
      if (mlx) {
        tensors.push_back({name + ".weight", "U32", {rows, columns * (mxfp8 ? 8 : 4) / 32}, codes});
        tensors.push_back({name + ".scales", "U8", {rows, columns / 32}, exponents});
      } else {
        tensors.push_back({name + (mxfp8 ? ".weight" : ".weight_packed"), mxfp8 ? "F8_E4M3" : "U8",
                           {rows, columns / (mxfp8 ? 1 : 2)}, codes});
        tensors.push_back({name + ".weight_scale", "U8", {rows, columns / 32}, exponents});
      }
      checkpoint.reset();
      splash::test::writeSyntheticShard(root / "model.safetensors", tensors);
      try {
        checkpoint = std::make_unique<model::SafetensorsCheckpoint>(root);
        const Plan result{model::safetensors::planImages(*checkpoint, g, model::safetensors::normStorage(*checkpoint, g)),
                          std::nullopt};
        const model::gguf::Repack *repack = repackOf(result, name);
        if (!repack) return std::nullopt;
        std::vector<uint8_t> native(repack->rows * model::ggufRowBytes(kQuantFormats[repack->format], repack->columns));
        model::readRepackRows(*repack, 0, repack->rows, native.data());
        return std::pair{repack->format, native};
      } catch (const std::exception &) {
        return std::nullopt;
      }
    };
    const auto mlx = nativeRows(true), packed = nativeRows(false);
    check(mlx && packed && mlx->first == (mxfp8 ? GGUF_FMT_MXFP8 : GGUF_FMT_MXFP4) && *mlx == *packed,
          std::string(mxfp8 ? "compressed-tensors' and Model Optimizer's MXFP8 (F8_E4M3 values, U8 exponents)"
                            : "compressed-tensors' MXFP4 (U8 codes, U8 exponents)") +
              " load as the native rows MLX's of the same bytes do");
  }
}

// The rule every 16-bit weight loads by (gguf::float16Planes), on a GGUF and
// on a safetensors checkpoint of BF16 and F16 weights of each kind, planned
// as a start plans them, their values read (model::exactlyMxfp8): under
// --weights auto a projection, the head and routed experts whose
// values MXFP8 does not hold exactly load as the Q8_0 the reference GGUF
// quantization makes of their values, as 1.7.3 loaded a checkpoint's; under
// original as stored; experts whose values MXFP8 holds exactly load as
// MXFP8 under either. A router, a shared-expert gate, a norm and the token
// table load as stored, or widened as they always are, under either. So the
// two give a source of 16-bit projections two weights' manifests, and so two
// persistent caches, and a source of none one.
void checkFloat16Weights(const std::filesystem::path &directory) {
  using model::gguf::Float16Weights;
  const uint32_t bf16 = model::ggml::kBF16, f16 = model::ggml::kF16;
  // `count` values as the bits of `type` (BF16 or F16): q8_0Values, or with
  // `mxfp8` values every MXFP8 block holds exactly (0, +-0.5, +-1).
  const auto bitsOf = [](uint64_t count, uint32_t type, uint32_t seed, bool mxfp8) {
    const std::vector<float> drawn = q8_0Values(count, seed);
    test_gguf::Bytes bytes;
    for (uint64_t i = 0; i < count; ++i) {
      const float value = mxfp8 ? float(int((i * 7 + seed) % 5) - 2) * 0.5F : drawn[i];
      const uint16_t h = type == model::ggml::kF16 ? gguf_reference::f2h(value) : splash::test::floatToBf16(value);
      bytes.insert(bytes.end(), {uint8_t(h), uint8_t(h >> 8)});
    }
    return bytes;
  };
  // Whether a repack's rows are `bits` as stored, or with q8 the reference
  // Q8_0 of their values.
  const auto rowsAre = [](const model::gguf::Repack *repack, const test_gguf::Bytes &bits, uint32_t type, bool q8) {
    if (!repack) return false;
    const std::vector<uint8_t> expected =
        q8 ? gguf_reference::quantizeQ8_0(float16Values(bits, type)) : std::vector<uint8_t>(bits.begin(), bits.end());
    std::vector<uint8_t> rows(expected.size());
    if (repack->rows * model::ggufRowBytes(kQuantFormats[repack->format], repack->columns) != rows.size())
      return false;
    model::readRepackRows(*repack, 0, repack->rows, rows.data());
    return rows == expected;
  };
  const auto manifest = [](const std::vector<model::gguf::Image> &images) {
    std::vector<model::WeightFileRecord> records;
    for (const model::gguf::Image &image : images)
      records.push_back({"target/" + image.name, image.magic, image.layer, image.type, image.residentBytes, "sources",
                         model::gguf::imageFormats(image)});
    return model::weightManifestFingerprint(records);
  };
  const auto sameFormats = [](const std::vector<model::gguf::Image> &a, const std::vector<model::gguf::Image> &b) {
    bool same = a.size() == b.size();
    for (size_t image = 0; same && image < a.size(); ++image)
      same = model::gguf::imageFormats(a[image]) == model::gguf::imageFormats(b[image]);
    return same;
  };

  // A GGUF: the MoE target's GDN projections, a shared-expert projection and
  // the head 16-bit, its routed experts BF16 of MXFP8's values (gate) or of
  // others (up, and down in F16), and a BF16 router, shared-expert gate, norm
  // and token table.
  SmallTarget target = smallTarget(true);
  const model::QwenTargetDimensions &g = target.geometry;
  const std::map<std::string, std::pair<uint32_t, bool>> sixteen{
      {"blk.0.attn_qkv.weight", {bf16, false}},       {"blk.0.ssm_out.weight", {f16, false}},
      {"blk.0.ffn_gate_shexp.weight", {bf16, false}}, {"output.weight", {bf16, false}},
      {"blk.0.ffn_gate_exps.weight", {bf16, true}},   {"blk.0.ffn_up_exps.weight", {bf16, false}},
      {"blk.0.ffn_down_exps.weight", {f16, false}},   {"blk.0.ffn_gate_inp.weight", {bf16, false}},
      {"blk.0.ffn_gate_inp_shexp.weight", {bf16, false}}, {"blk.0.attn_norm.weight", {bf16, false}},
      {"token_embd.weight", {bf16, false}}};
  std::vector<Tensor> tensors = target.tensors;
  uint32_t seed = 2600;
  for (Tensor &tensor : tensors)
    if (const auto found = sixteen.find(tensor.name); found != sixteen.end()) {
      uint64_t count = 1;
      for (uint64_t dim : tensor.dims) count *= dim;
      tensor.type = found->second.first;
      tensor.data = bitsOf(count, tensor.type, ++seed, found->second.second);
    }
  const auto path = directory / "sixteen-bit.gguf";
  writeGguf(path, tensors, g);
  model::WeightSource source(path);
  const model::GgufFile gguf(source);
  const auto planned = [&](const model::GgufFile &file, model::gguf::PlanOptions options) {
    options.exactlyMxfp8 = model::exactlyMxfp8;
    return model::gguf::planImages(file, architecture(g), g, options);
  };
  const std::vector<model::gguf::Image> q8 = planned(gguf, {.weights = Float16Weights::Q8_0}),
                                        published = planned(gguf, {.weights = Float16Weights::Published});
  check(sameFormats(planned(gguf, {}), published), "planner loads a GGUF's 16-bit projections as stored by default");
  for (const bool isQ8 : {true, false}) {
    const std::vector<model::gguf::Image> &images = isQ8 ? q8 : published;
    const std::string mode = isQ8 ? " under q8" : " as published";
    const auto repack = [&](const std::string &name) { return repackOf(images[name == "output.weight"], name); };
    const auto data = [&](const std::string &name) { return tensorNamed(tensors, name).data; };
    for (const auto &[name, stored] : {std::pair{std::string("blk.0.attn_qkv.weight"), GGUF_FMT_BF16},
                                       std::pair{std::string("blk.0.ssm_out.weight"), GGUF_FMT_F16},
                                       std::pair{std::string("blk.0.ffn_gate_shexp.weight"), GGUF_FMT_BF16},
                                       std::pair{std::string("output.weight"), GGUF_FMT_BF16},
                                       std::pair{std::string("blk.0.ffn_up_exps.weight"), GGUF_FMT_BF16},
                                       std::pair{std::string("blk.0.ffn_down_exps.weight"), GGUF_FMT_F16}}) {
      const uint32_t format = isQ8 ? GGUF_FMT_Q80 : stored;
      check(repack(name) && repack(name)->format == format,
            "planner loads the GGUF's " + name + mode + " in " + kQuantFormats[format].name);
    }
    // The rows, but those of attn_qkv, whose value heads the plan regroups.
    for (const std::string name : {"blk.0.ssm_out.weight", "output.weight", "blk.0.ffn_up_exps.weight"})
      check(rowsAre(repack(name), data(name), sixteen.at(name).first, isQ8),
            "planner's rows of the GGUF's " + name + mode + " are " +
                (isQ8 ? "the reference Q8_0 of its values" : "its values as stored"));
    check(repack("blk.0.ffn_gate_exps.weight") && repack("blk.0.ffn_gate_exps.weight")->format == GGUF_FMT_MXFP8,
          "planner loads the GGUF's experts of MXFP8's values as MXFP8" + mode);
    const auto *router = copyOf(images[0], "blk.0.ffn_gate_inp.weight");
    check(asStored(router, data("blk.0.ffn_gate_inp.weight")) && router->source.type == bf16 &&
              asStored(copyOf(images[g.layers + 1], "token_embd.weight"), data("token_embd.weight")),
          "planner keeps the GGUF's BF16 router and token table as stored" + mode);
    for (const std::string name : {"blk.0.ffn_gate_inp_shexp.weight", "blk.0.attn_norm.weight"}) {
      const auto *copy = copyOf(images[0], name);
      check(copy && copy->conversion == model::gguf::Conversion::WidenToFloat32,
            "planner widens the GGUF's BF16 " + name + " to F32" + mode);
    }
  }
  check(manifest(q8) != manifest(published),
        "a GGUF of 16-bit projections has two weights' manifests, one under q8 and one as published");
  {
    // smallTarget's own GGUF holds no 16-bit tensor: one manifest.
    const auto plain = directory / "no-16-bit.gguf";
    writeGguf(plain, target.tensors, g);
    model::WeightSource plainSource(plain);
    const model::GgufFile plainGguf(plainSource);
    check(manifest(planned(plainGguf, {.weights = Float16Weights::Q8_0})) ==
              manifest(planned(plainGguf, {.weights = Float16Weights::Published})),
          "a GGUF of no 16-bit projection has one weights' manifest under q8 and as published");
  }

  // An MLX Flint (with a shared-expert gate) whose attention queries of layer
  // 0, head, layer 2's routed gate experts (MXFP8's values) and up experts
  // (others) and shared-expert gate are BF16; its router and norms are BF16 as
  // every MLX checkpoint's are.
  model::FlintLayout flint;
  flint.layers = 4;
  flint.hiddenSize = 256;
  flint.vocabularySize = 256;
  flint.attentionWidth = 512;
  flint.attentionQueryHeads = 4;
  flint.attentionKvHeads = 1;
  flint.attentionHeadDimension = 128;
  flint.packedFullWidth = 512 + 2 * 128;
  flint.slidingWindow = 33;
  flint.slidingLayers = 0b0110;
  flint.unrotatedLayers = 0b1001;
  flint.firstDraftMaskToken = 240;
  flint.lastDraftMaskToken = 255;
  flint.maskToken = 240;
  flint.stopTokens = {1, 2};
  flint.intermediateSize = 256;
  flint.experts = 8;
  flint.expertsPerToken = 2;
  flint.expertIntermediateSize = 256;
  flint.leadingDenseLayers = 2;
  flint.sharedExpertGate = true;
  const auto bitsAndGroup = [](const std::string &) { return std::pair{4u, 64u}; };
  const std::map<std::string, bool> modules{{"model.layers.0.self_attn.q_proj", false},
                                            {"lm_head", false},
                                            {"model.layers.2.mlp.switch_mlp.gate_proj", true},
                                            {"model.layers.2.mlp.switch_mlp.up_proj", false},
                                            {"model.layers.2.mlp.shared_expert_gate", false}};
  std::map<std::string, test_gguf::Bytes> bits;
  std::vector<splash::test::SyntheticTensor> shard;
  for (splash::test::SyntheticTensor &tensor : splash::test::mlxTargetTensors(flint, bitsAndGroup)) {
    const std::string module = tensor.name.substr(0, tensor.name.rfind('.'));
    const auto found = modules.find(module);
    if (found == modules.end()) {
      shard.push_back(std::move(tensor));
      continue;
    }
    if (!tensor.name.ends_with(".weight")) continue; // its scales and biases
    std::vector<uint64_t> shape = tensor.shape;
    shape.back() = shape.back() * 32 / 4;
    uint64_t count = 1;
    for (uint64_t dim : shape) count *= dim;
    bits[module] = bitsOf(count, bf16, ++seed, found->second);
    shard.push_back({tensor.name, "BF16", std::move(shape), std::vector<uint8_t>(bits[module].begin(), bits[module].end())});
  }
  const std::filesystem::path root = directory / "sixteen-bit-mlx";
  std::filesystem::create_directories(root);
  splash::test::writeSyntheticShard(root / "model.safetensors", shard);
  const model::SafetensorsCheckpoint checkpoint(root);
  const auto checkpointPlan = [&](model::gguf::PlanOptions options) {
    options.exactlyMxfp8 = model::exactlyMxfp8;
    return model::safetensors::planImages(checkpoint, flint, model::safetensors::normStorage(checkpoint, flint),
                                          options);
  };
  const std::vector<model::gguf::Image> mlxQ8 = checkpointPlan({.weights = Float16Weights::Q8_0}),
                                        mlxPublished = checkpointPlan({.weights = Float16Weights::Published});
  check(sameFormats(checkpointPlan({}), mlxPublished),
        "planner loads a checkpoint's 16-bit projections as stored by default");
  // What the app offers --weights by (model-check): a checkpoint with 16-bit
  // projections plans otherwise under auto, one of quantized modules alike.
  check(model::weightModes(model::safetensorsTargetPlan(flint), checkpoint).differ,
        "a checkpoint with BF16 projections was found to load alike under --weights auto");
  const std::filesystem::path quantizedRoot = directory / "quantized-mlx";
  std::filesystem::create_directories(quantizedRoot);
  splash::test::writeSyntheticShard(quantizedRoot / "model.safetensors",
                                    splash::test::mlxTargetTensors(flint, bitsAndGroup));
  check(!model::weightModes(model::safetensorsTargetPlan(flint), model::SafetensorsCheckpoint(quantizedRoot)).differ,
        "a checkpoint of quantized modules was found to load otherwise under --weights auto");
  for (const bool isQ8 : {true, false}) {
    const std::vector<model::gguf::Image> &images = isQ8 ? mlxQ8 : mlxPublished;
    const std::string mode = isQ8 ? " under q8" : " as published";
    for (const auto &[module, image] : {std::pair{std::string("model.layers.0.self_attn.q_proj"), 0u},
                                        std::pair{std::string("lm_head"), uint32_t(flint.layers)},
                                        std::pair{std::string("model.layers.2.mlp.switch_mlp.up_proj"), 2u}}) {
      const model::gguf::Repack *repack = repackOf(images[image], module);
      const uint32_t format = isQ8 ? GGUF_FMT_Q80 : GGUF_FMT_BF16;
      check(repack && repack->format == format && rowsAre(repack, bits[module], bf16, isQ8),
            "planner loads the checkpoint's BF16 " + module + mode + " as " +
                (isQ8 ? "the reference Q8_0 of its values" : "its values as stored"));
    }
    const model::gguf::Repack *exact = repackOf(images[2], "model.layers.2.mlp.switch_mlp.gate_proj");
    check(exact && exact->format == GGUF_FMT_MXFP8,
          "planner loads the checkpoint's experts of MXFP8's values as MXFP8" + mode);
    const auto *router = copyOf(images[2], "model.layers.2.mlp.gate");
    const auto *gate = copyOf(images[2], "model.layers.2.mlp.shared_expert_gate");
    check(router && router->conversion == model::gguf::Conversion::None && router->source.type == bf16 && gate &&
              gate->conversion == model::gguf::Conversion::WidenToFloat32,
          "planner keeps the checkpoint's BF16 router as stored and widens its shared-expert gate" + mode);
    const auto *norm = copyOf(images[0], "model.layers.0.input_layernorm.weight");
    const auto *q8Norm = copyOf(mlxQ8[0], "model.layers.0.input_layernorm.weight");
    check(norm && q8Norm && norm->conversion == q8Norm->conversion && norm->source.type == bf16,
          "planner loads the checkpoint's BF16 norms alike" + mode);
  }
  check(manifest(mlxQ8) != manifest(mlxPublished),
        "a checkpoint of 16-bit projections has two weights' manifests, one under q8 and one as published");

  // The same checkpoint in transformers' names, each routed expert a module of
  // its own, as Model Optimizer and compressed-tensors store them: every
  // expert's module of MXFP8's values loads as MXFP8, as the stack of them
  // does, and of other values as Q8_0 under q8.
  std::vector<splash::test::SyntheticTensor> perExpert;
  const std::string stacked = ".mlp.switch_mlp.";
  for (const splash::test::SyntheticTensor &tensor : shard) {
    const std::string name =
        tensor.name.starts_with("model.") ? "model.language_model." + tensor.name.substr(6) : tensor.name;
    const size_t at = name.find(stacked);
    if (at == std::string::npos) {
      perExpert.push_back({name, tensor.dtype, tensor.shape, tensor.data});
      continue;
    }
    const std::vector<uint64_t> shape(tensor.shape.begin() + 1, tensor.shape.end());
    const uint64_t bytes = tensor.data.size() / tensor.shape.front();
    for (uint64_t expert = 0; expert < tensor.shape.front(); ++expert)
      perExpert.push_back({name.substr(0, at) + ".mlp.experts." + std::to_string(expert) + "." +
                               name.substr(at + stacked.size()),
                           tensor.dtype, shape,
                           bytes ? std::vector<uint8_t>(tensor.data.begin() + expert * bytes,
                                                        tensor.data.begin() + (expert + 1) * bytes)
                                 : std::vector<uint8_t>{}});
  }
  const std::filesystem::path perExpertRoot = directory / "sixteen-bit-per-expert";
  std::filesystem::create_directories(perExpertRoot);
  splash::test::writeSyntheticShard(perExpertRoot / "model.safetensors", perExpert);
  const model::SafetensorsCheckpoint expertModules(perExpertRoot);
  for (const auto &[weights, other] :
       {std::pair{Float16Weights::Q8_0, GGUF_FMT_Q80}, std::pair{Float16Weights::Published, GGUF_FMT_BF16}}) {
    const std::vector<model::gguf::Image> images = model::safetensors::planImages(
        expertModules, flint, model::safetensors::normStorage(expertModules, flint),
        {.weights = weights, .exactlyMxfp8 = model::exactlyMxfp8});
    const model::gguf::Repack *exact = repackOf(images[2], "model.language_model.layers.2.mlp.experts.0.gate_proj");
    const model::gguf::Repack *inexact = repackOf(images[2], "model.language_model.layers.2.mlp.experts.0.up_proj");
    check(exact && exact->format == GGUF_FMT_MXFP8 && exact->sources.size() == flint.experts && inexact &&
              inexact->format == other,
          std::string("planner loads each expert's module of MXFP8's values as MXFP8, as their stack, and of others "
                      "in ") +
              kQuantFormats[other].name);
  }
}

// The small qwen4exp target made a MoE (qwen4ExpGeometry: layer 0 a GDN layer
// that feeds the PLE, layer 1 full attention) in transformers' names, as
// RadixArk's NVFP4 checkpoint of Qwen4-35B-A3B lays it out
// (checkQwen4Transformers), its PLE table the tensors `table` adds under its
// stem ...ple.ple_embedding.ngram_embedding.
model::QwenTargetDimensions qwen4TransformersGeometry() {
  model::QwenTargetDimensions g = qwen4ExpGeometry();
  g.ffnKind = model::QwenFfnKind::SparseMoe;
  g.experts = 4;
  g.expertsPerToken = 2;
  g.expertIntermediateSize = 128;
  g.float32NormsOnly = true;
  g.attentionNormMean = 1.49F;
  return g;
}
std::vector<splash::test::SyntheticTensor>
qwen4TransformersTensors(const model::QwenTargetDimensions &g,
                         const std::function<void(std::vector<splash::test::SyntheticTensor> &, const std::string &)>
                             &table,
                         bool float16 = false) {
  const uint64_t hidden = g.hiddenSize, streams = g.streamWidth();
  std::vector<splash::test::SyntheticTensor> tensors;
  const auto bfloat16 = [&](const std::string &name, std::vector<uint64_t> shape, std::vector<uint8_t> data = {}) {
    tensors.push_back({name, float16 ? "F16" : "BF16", std::move(shape), std::move(data)});
  };
  const auto nvfp4 = [&](const std::string &module, uint64_t rows, uint64_t inputs) {
    tensors.push_back({module + ".weight", "U8", {rows, inputs / 2}});
    tensors.push_back({module + ".weight_scale", "F8_E4M3", {rows, inputs / 16}});
    tensors.push_back({module + ".weight_scale_2", "F32", {}});
    tensors.push_back({module + ".input_scale", "F32", {}});
  };
  const auto hyper = [&](const std::string &stem, bool inject) {
    bfloat16(stem + "hc_norm.weight", {streams});
    bfloat16(stem + "input_mix_weight_down.weight", {g.hyperRank, streams});
    bfloat16(stem + "input_mix_weight_up.weight", {streams, g.hyperRank});
    if (inject) bfloat16(stem + "block_inject_weight.weight", {g.hyperConnections, streams});
  };
  std::vector<uint8_t> half;
  for (uint32_t at = 0; at < g.attentionHeadDimension; ++at)
    half.insert(half.end(), {0x00, uint8_t(float16 ? 0x38 : 0x3F)});   // 0.5
  const std::string language = "model.language_model.";
  for (uint32_t layer = 0; layer < g.layers; ++layer) {
    const std::string p = language + "layers." + std::to_string(layer) + ".";
    hyper(p + "attn_hyper_connection.", true);
    if (g.isFullAttentionLayer(layer)) {
      const std::string a = p + "self_attn.";
      const uint64_t kv = uint64_t{g.attentionKvHeads} * g.attentionHeadDimension;
      bfloat16(a + "q_proj.weight", {2ull * g.attentionWidth, hidden});
      bfloat16(a + "k_proj.weight", {kv, hidden});
      bfloat16(a + "v_proj.weight", {kv, hidden});
      bfloat16(a + "q_norm.weight", {g.attentionHeadDimension}, half);
      bfloat16(a + "k_norm.weight", {g.attentionHeadDimension}, half);
      bfloat16(a + "o_proj.weight", {hidden, g.attentionWidth});
      bfloat16(a + "indexer.index_qk_proj.weight", {uint64_t{g.indexerHeads + 1} * g.indexerHeadDimension, hidden});
      bfloat16(a + "indexer.q_layernorm.weight", {g.indexerHeadDimension});
      bfloat16(a + "indexer.k_layernorm.weight", {g.indexerHeadDimension});
    } else {
      const std::string l = p + "linear_attn.";
      bfloat16(l + "in_proj_qkv.weight", {g.convolutionDimension, hidden});
      bfloat16(l + "in_proj_z.weight", {g.attentionWidth, hidden});
      bfloat16(l + "in_proj_b.weight", {g.gdnValueHeads, hidden});
      bfloat16(l + "in_proj_a.weight", {g.gdnValueHeads, hidden});
      bfloat16(l + "conv1d.weight", {g.convolutionDimension, 1, model::kGdnConvolutionTaps});
      bfloat16(l + "A_log", {g.gdnValueHeads});
      bfloat16(l + "dt_bias", {g.gdnValueHeads});
      // Layer 0's gated norm F32, as Qwen's GPTQ release keeps them.
      if (layer == 0) tensors.push_back({l + "norm.weight", "F32", {g.gdnHeadDimension}});
      else bfloat16(l + "norm.weight", {g.gdnHeadDimension});
      bfloat16(l + "out_proj.weight", {hidden, g.attentionWidth});
    }
    hyper(p + "mlp_hyper_connection.", true);
    const std::string m = p + "mlp.";
    bfloat16(m + "gate.weight", {g.experts, hidden});
    for (uint32_t expert = 0; expert < g.experts; ++expert) {
      const std::string e = m + "experts." + std::to_string(expert) + ".";
      nvfp4(e + "gate_proj", g.expertIntermediateSize, hidden);
      nvfp4(e + "up_proj", g.expertIntermediateSize, hidden);
      nvfp4(e + "down_proj", hidden, g.expertIntermediateSize);
    }
    bfloat16(m + "shared_expert.gate_proj.weight", {g.expertIntermediateSize, hidden});
    bfloat16(m + "shared_expert.up_proj.weight", {g.expertIntermediateSize, hidden});
    bfloat16(m + "shared_expert.down_proj.weight", {hidden, g.expertIntermediateSize});
    bfloat16(m + "shared_expert_gate.weight", {1, hidden});
    if (layer != g.pleLayer) continue;
    const std::string e = p + "ple.";
    bfloat16(e + "key_proj.weight", {streams, g.pleWidth()});
    bfloat16(e + "value_proj.weight", {hidden, g.pleWidth()});
    for (const char *norm : {"norm_key", "norm_query", "norm_conv"}) bfloat16(e + norm + ".weight", {streams});
    bfloat16(e + "conv1d.weight", {streams, 1, g.pleConvolutionTaps});
    table(tensors, e + "ple_embedding.ngram_embedding.");
  }
  hyper(language + "hyper_connection_mixer.", false);
  bfloat16("lm_head.weight", {g.vocabularySize, hidden});
  bfloat16(language + "embed_tokens.weight", {g.vocabularySize, hidden});
  return tensors;
}

// FP8 table shards share one optional scale. A BF16 shard beside them
// already has the image's type but does not take that scale. Neither order
// can describe a table, even before the installer has any tensor values.
void checkPleTableFormats(const std::filesystem::path &directory) {
  const auto g = qwen4TransformersGeometry();
  const auto checkTable = [&](int bf16, const std::string &extra, const std::string &expected) {
    const auto tensors = qwen4TransformersTensors(g, [&](auto &out, const std::string &stem) {
      for (int i = 0; i < 4; ++i)
        out.push_back({stem + "shard_" + std::to_string(i) + ".weight", i == bf16 ? "BF16" : "F8_E4M3",
                       {5, g.pleHeadDimension}});
      if (!extra.empty()) out.push_back({stem + extra, "F32", {1}, {0, 0, 0, 64}}); // 2
    });
    for (auto contents : {model::SourceContents::Headers, model::SourceContents::Files}) {
      const auto path = directory / "model.safetensors";
      if (contents == model::SourceContents::Headers) splash::test::writeSyntheticHeader(path, tensors);
      else splash::test::writeSyntheticShard(path, tensors);
      const model::SafetensorsCheckpoint checkpoint(directory, contents);
      for (bool stream : {false, true}) {
        std::string refused;
        try {
          static_cast<void>(model::safetensors::planImages(
              checkpoint, g, model::safetensors::NormStorage::BelowMultipliers, {.streamTable = stream}));
        } catch (const model::WeightStoreError &error) {
          refused = error.what();
        }
        check(expected.empty() ? refused.empty() : refused.find(expected) != std::string::npos,
              std::string("PLE FP8 table") + (bf16 < 0 ? "" : " with BF16 shard " + std::to_string(bf16)) +
                  (extra.empty() ? " unscaled" : " with " + extra) +
                  (contents == model::SourceContents::Headers ? " (headers)" : " (files)") +
                  (stream ? " streamed" : " loaded") + (refused.empty() ? "" : ": " + refused));
      }
    }
  };
  checkTable(-1, "", "");
  checkTable(-1, "weight_scale", "");
  for (int bf16 : {0, 1}) checkTable(bf16, "weight_scale", "another format");
  for (const char *scale : {"shard_1.weight_scale", "shard_1.weight_scale_inv", "shard_1.scales", "weight_scale_inv",
                            "shard_1.global_scale", "shard_1.weight_scale_2", "shard_1.weight_global_scale"})
    checkTable(-1, scale, scale);
}

// The small qwen4exp target made a MoE (qwen4ExpGeometry: layer 0 a GDN layer
// that feeds the PLE, layer 1 full attention) in transformers' names, as
// RadixArk's NVFP4 checkpoint of Qwen4-35B-A3B lays it out (Model Optimizer):
// each routed expert's projections NVFP4 modules of their own; the
// hyper-connection mixes (block_inject_weight beside input_mix_weight_down),
// attention, its QSA indexer's index_qk_proj, GDN, router, shared expert and
// its gate, PLE projections, head and token table bf16; both convolutions
// [channels, 1, taps]; the attention q and k norms 0.5, nearer the 0.49 of
// norms stored 1 below the family's 1.49 than 1.49 itself; and the PLE table
// FP8, rows of E4M3 values in shards ngram_embedding.shard_S under one
// per-tensor ngram_embedding.weight_scale (RadixArk's 0.005126953125), in
// rows of the target's width or of 160, Qwen3.8-Flash-Next-FP8's. Every
// tensor plans: the convolutions as the MLX shape of their bytes holds them,
// the indexer's queries and key the bf16 rows of index_qk_proj as float
// segments, and the table the shards' rows back to back as bf16 rows as
// stored, each value g e4m3 rounded once, loaded or streamed.
// With float16, every unquantized tensor F16, as AWQ's and GPTQ's F16
// checkpoints hold them (cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit): the norms load
// as their F32 1 + w, the convolution and time bias as the bf16 values they
// equal, the router, gate and indexer as F32 rows and the token table as
// stored.
void checkQwen4Transformers(const std::filesystem::path &directory, uint32_t tableWidth, bool float16 = false) {
  model::QwenTargetDimensions g = qwen4TransformersGeometry();
  g.pleHeadDimension = tableWidth;
  const bool blocks = tableWidth % 64 == 0;
  const std::string width = " of " + std::to_string(tableWidth) + " values";
  constexpr uint64_t kShards = 4, kShardRows = 5;
  constexpr float kScale = 0.005126953125F;
  const uint64_t streams = g.streamWidth(), columns = g.pleHeadDimension;
  const std::string language = "model.language_model.";
  // The table's E4M3 values, any but the NaNs 0x7F and 0xFF.
  std::mt19937 rng(4135);
  std::vector<uint8_t> table(kShards * kShardRows * columns);
  for (uint8_t &value : table) {
    value = static_cast<uint8_t>(rng());
    if ((value & 0x7F) == 0x7F) value ^= 1;
  }
  const std::vector<splash::test::SyntheticTensor> tensors =
      qwen4TransformersTensors(g, [&](std::vector<splash::test::SyntheticTensor> &out, const std::string &stem) {
        for (uint64_t shard = 0; shard < kShards; ++shard) {
          const auto rows = table.begin() + shard * kShardRows * columns;
          out.push_back({stem + "shard_" + std::to_string(shard) + ".weight", "F8_E4M3", {kShardRows, columns},
                         std::vector<uint8_t>(rows, rows + kShardRows * columns)});
        }
        std::vector<uint8_t> scale(sizeof kScale);
        std::memcpy(scale.data(), &kScale, sizeof kScale);
        out.push_back({stem + "weight_scale", "F32", {1}, std::move(scale)});
      },
      float16);
  const std::filesystem::path root =
      directory / ("qwen4-transformers-" + std::to_string(tableWidth) + (float16 ? "-f16" : ""));
  splash::test::writeSyntheticShard(root / "model.safetensors", tensors);
  const model::SafetensorsCheckpoint checkpoint(root);
  check(model::safetensors::normStorage(checkpoint, g) == model::safetensors::NormStorage::BelowMultipliers,
        "planner reads Qwen4's transformers norms as stored below their multipliers");
  for (const bool stream : {false, true}) {
    const std::string mode = width + (stream ? " (table streamed)" : "") + (float16 ? " (F16)" : "");
    std::vector<model::gguf::Image> images;
    try {
      images = model::safetensors::planImages(checkpoint, g, model::safetensors::NormStorage::BelowMultipliers,
                                              {.streamTable = stream});
    } catch (const std::exception &error) {
      check(false, std::string("planner refused Qwen4's transformers layout: ") + error.what());
      return;
    }
    check(images.size() == g.layers + 3,
          "planner makes Qwen4's transformers layers, head, embedding and table images" + mode);
    const model::gguf::Copy *gated = copyOf(images[0], language + "layers.0.linear_attn.norm.weight");
    check(gated && gated->source.type == model::ggml::kF32 && gated->conversion == model::gguf::Conversion::None,
          "planner keeps an F32 gated norm as stored in images of F32 norms" + mode);
    const model::gguf::Copy *gdn = copyOf(images[0], language + "layers.0.linear_attn.conv1d.weight");
    const model::gguf::Copy *ple = copyOf(images[0], language + "layers.0.ple.conv1d.weight");
    check(gdn &&
              gdn->conversion == (float16 ? model::gguf::Conversion::NarrowToBfloat16 : model::gguf::Conversion::None) &&
              gdn->source.rowBytes == g.convolutionDimension * model::kGdnConvolutionTaps * 2 && ple &&
              ple->conversion == model::gguf::Conversion::WidenToFloat32 &&
              ple->source.rowBytes == streams * g.pleConvolutionTaps * 2,
          "planner copies Qwen4's transformers convolutions [channels, 1, taps] as their bytes" + mode);
    const std::string qk = language + "layers.1.self_attn.indexer.index_qk_proj";
    const uint64_t queries = uint64_t{g.indexerHeads} * g.indexerHeadDimension;
    std::vector<std::pair<uint64_t, uint64_t>> indexer;
    for (const model::gguf::Copy &copy : images[1].copies)
      if (copy.source.name == qk &&
          copy.source.type == (float16 ? model::ggml::kF16 : model::ggml::kBF16) &&
          copy.conversion == (float16 ? model::gguf::Conversion::WidenToFloat32 : model::gguf::Conversion::None))
        indexer.emplace_back(copy.source.first, copy.source.rows);
    check(indexer == std::vector<std::pair<uint64_t, uint64_t>>{{0, queries}, {queries, g.indexerHeadDimension}},
          "planner takes Qwen4's bf16 indexer queries and key as index_qk_proj's rows" + mode);
    if (float16) {
      const model::gguf::Copy *norm = copyOf(images[0], language + "layers.0.mlp_hyper_connection.hc_norm.weight");
      const model::gguf::Copy *bias = copyOf(images[0], language + "layers.0.linear_attn.dt_bias");
      const model::gguf::Copy *router = copyOf(images[0], language + "layers.0.mlp.gate");
      const model::gguf::Copy *table = copyOf(images[g.layers + 1], language + "embed_tokens.weight");
      check(norm && norm->source.type == model::ggml::kF16 &&
                norm->conversion == model::gguf::Conversion::CenteredNorm && bias &&
                bias->conversion == model::gguf::Conversion::NarrowToBfloat16 && router &&
                router->conversion == model::gguf::Conversion::WidenToFloat32 && table &&
                table->source.type == model::ggml::kF16 && table->conversion == model::gguf::Conversion::None,
            "planner loads F16 norms as 1 + w, the time bias as bf16, the router as F32 and the table as stored" +
                mode);
    }
    const model::gguf::Image &plan = images.back();
    model::gguf::Repack rows;
    rows.format = GGUF_FMT_BF16;
    rows.rows = kShards * kShardRows;
    rows.columns = columns;
    for (const model::gguf::Copy &copy : plan.copies) rows.sources.push_back(copy.source);
    const bool streamed = plan.streamedRows && plan.streamedRows->format == GGUF_FMT_BF16 &&
                          plan.streamedRows->rows == rows.rows && plan.streamedRows->rowBytes == columns * 2 &&
                          plan.streamedRows->columns == columns;
    check(plan.name == "ple.bin" && rows.sources.size() == kShards &&
              std::ranges::all_of(rows.sources,
                                  [&](const model::gguf::TensorRows &source) {
                                    return source.type == model::ggml::kBF16 && source.rows == kShardRows &&
                                           source.rowBytes == columns * 2;
                                  }) &&
              streamed == stream,
          "planner takes Qwen4's FP8 table shards as bf16 rows as stored" + mode);
    if (rows.sources.size() != kShards) continue;
    std::vector<uint8_t> written(rows.rows * columns * 2);
    model::readRepackRows(rows, 0, rows.rows, written.data());
    uint64_t differing = 0;
    for (uint64_t value = 0; value < table.size(); ++value) {
      uint16_t bits = 0;
      std::memcpy(&bits, written.data() + 2 * value, 2);
      differing += bits != splash::test::floatToBf16(gguf_reference::e4m3(table[value]) * kScale);
    }
    check(differing == 0, "planner's Qwen4 FP8 table rows are each value g e4m3 rounded once to bf16 (" +
                              std::to_string(differing) + " differ)" + mode);
    if (!stream) continue;
    // A streamed table's row reads its E4M3 values alone, as the 4 KiB blocks
    // they lie in (SourceRead::Blocks), as a step reads it: the plan read
    // the scale they share once (TensorScale::value).
    std::vector<uint8_t> row(columns * 2);
    gReads = 0;
    gUnalignedReads = 0;
    gCountReads = true;
    for (uint64_t r = 0; r < rows.rows; ++r) model::readRepackRows(rows, r, 1, row.data(), model::SourceRead::Blocks);
    gCountReads = false;
    check(gReads == rows.rows && gUnalignedReads == 0,
          "planner's streamed Qwen4 FP8 table reads a row's values alone as the blocks they lie in (" +
              std::to_string(gReads.load()) + " reads of " + std::to_string(rows.rows) + " rows, " +
              std::to_string(gUnalignedReads.load()) + " not of blocks)" + mode);
  }
  // Its shards' headers alone plan the images its files plan, loaded or
  // streamed, without reading a value; and so do those of the table as MLX's
  // 8-bit rows in groups of 64 under the per-tensor scale of 1 an oQ
  // conversion keeps, which a start reads (unitScale), at a width of whole
  // groups.
  std::vector<splash::test::SyntheticTensor> affineTable;
  for (const splash::test::SyntheticTensor &tensor : tensors) {
    if (tensor.name.find(".ngram_embedding.") == std::string::npos) {
      affineTable.push_back(tensor);
    } else if (tensor.name.ends_with(".weight")) {
      const std::string module = tensor.name.substr(0, tensor.name.size() - std::string_view(".weight").size());
      affineTable.push_back({module + ".weight", "U32", {kShardRows, columns / 4}});
      affineTable.push_back({module + ".scales", "BF16", {kShardRows, columns / 64}});
      affineTable.push_back({module + ".biases", "BF16", {kShardRows, columns / 64}});
    } else {
      const float one = 1.0F;
      std::vector<uint8_t> scale(sizeof one);
      std::memcpy(scale.data(), &one, sizeof one);
      affineTable.push_back({tensor.name, "F32", {1}, std::move(scale)});
    }
  }
  struct Table final {
    std::string_view name, directory;
    const std::vector<splash::test::SyntheticTensor> *tensors;
  };
  std::vector<Table> tables{{"FP8", "fp8", &tensors}};
  if (blocks) tables.push_back({"8-bit MLX", "mlx8", &affineTable});
  for (const Table &table : tables) {
    const std::string suffix =
        std::string(table.directory) + "-" + std::to_string(tableWidth) + (float16 ? "-f16" : "");
    const std::filesystem::path files = directory / ("qwen4-transformers-files-" + suffix),
                                headers = directory / ("qwen4-transformers-headers-" + suffix);
    splash::test::writeSyntheticShard(files / "model.safetensors", *table.tensors);
    splash::test::writeSyntheticHeader(headers / "model.safetensors", *table.tensors);
    for (const bool stream : {false, true}) {
      const auto planned = [&](const model::SafetensorsCheckpoint &checkpoint) {
        std::vector<std::string> result;
        for (const model::gguf::Image &image : model::safetensors::planImages(
                 checkpoint, g, model::safetensors::NormStorage::BelowMultipliers, {.streamTable = stream}))
          result.push_back(image.name + " " + std::to_string(image.bytes) + " " + model::gguf::imageFormats(image));
        return result;
      };
      std::vector<std::string> fromHeaders, fromFiles;
      std::string refused;
      try {
        fromFiles = planned(model::SafetensorsCheckpoint(files));
        fromHeaders = planned(model::SafetensorsCheckpoint(headers, model::SourceContents::Headers));
      } catch (const std::exception &error) {
        refused = error.what();
      }
      check(refused.empty() && !fromFiles.empty() && fromHeaders == fromFiles,
            "a Qwen4 checkpoint of transformers names and its " + std::string(table.name) +
                " table plans from its headers alone the images its files plan" + width +
                (float16 ? " (F16)" : "") + (stream ? " (streamed)" : "") +
                (refused.empty() ? "" : ": " + refused));
    }
  }
}

// The MLX tensors of a MoE's routed experts as NVFP4, in place of the affine
// ones of tensors (mlxTargetTensors): each switch_mlp module's U32 codes and
// U8 E4M3 scales in groups of 16, its gate and up projections beside MLX's
// global_scale of each expert (2688, its 6 * 448 range: g 1) and its down
// projection beside mlx-lm's weight_scale_2 (1), the values the plan reads as
// the experts' scales (expertScaleValues).
std::vector<splash::test::SyntheticTensor>
withNvfp4Experts(const std::vector<splash::test::SyntheticTensor> &tensors) {
  const auto floats = [](uint64_t count, float value) {
    std::vector<uint8_t> bytes(count * sizeof(float));
    for (uint64_t at = 0; at < count; ++at) std::memcpy(bytes.data() + at * sizeof(float), &value, sizeof(float));
    return bytes;
  };
  std::vector<splash::test::SyntheticTensor> result;
  for (const splash::test::SyntheticTensor &tensor : tensors) {
    if (tensor.name.find(".switch_mlp.") == std::string::npos) {
      result.push_back(tensor);
      continue;
    }
    if (!tensor.name.ends_with(".weight")) continue;
    const std::string module = tensor.name.substr(0, tensor.name.size() - std::string_view(".weight").size());
    const uint64_t experts = tensor.shape[0], rows = tensor.shape[1], columns = tensor.shape[2] * 8;
    result.push_back({module + ".weight", "U32", {experts, rows, columns / 8}});
    result.push_back({module + ".scales", "U8", {experts, rows, columns / 16}});
    const bool down = module.ends_with("down_proj");
    result.push_back({module + (down ? ".weight_scale_2" : ".global_scale"), "F32", {experts},
                      floats(experts, down ? 1.0F : 2688.0F)});
  }
  return result;
}

// A safetensors checkpoint of its shards' headers alone, as the installer
// copies them before any download (SourceContents::Headers), plans the
// images its files plan, the same images of the same formats and bytes,
// without reading a value: of an MLX target of each family's layout (4-bit in
// groups of 64, a MoE's router and shared-expert gate 8-bit, as
// mlx-community's releases keep them), whose q and k norms tell multipliers,
// and of a MoE whose routed experts are NVFP4 beside the global scales its
// files' plan reads (withNvfp4Experts). Its tensors' data lies past its
// files, which a checkpoint of whole files refuses, and a tensor it lacks is
// refused alike, by name.
void checkSafetensorsHeaders(const std::filesystem::path &directory) {
  const auto releaseBits = [](const std::string &module) {
    return module.ends_with(".gate") || module.ends_with("shared_expert_gate") ? std::pair{8u, 64u}
                                                                                : std::pair{4u, 64u};
  };
  const auto images = [](const model::SafetensorsCheckpoint &checkpoint, const auto &layout) {
    std::vector<std::string> result;
    for (const model::gguf::Image &image :
         model::safetensors::planImages(checkpoint, layout, model::safetensors::normStorage(checkpoint, layout)))
      result.push_back(image.name + " " + std::to_string(image.bytes) + " " + model::gguf::imageFormats(image));
    return result;
  };
  const auto planned = [&](const auto &layout, const std::string &name, auto made) {
    const std::filesystem::path files = directory / ("safetensors-files-" + name),
                                headers = directory / ("safetensors-headers-" + name);
    std::vector<splash::test::SyntheticTensor> tensors = made(splash::test::mlxTargetTensors(layout, releaseBits));
    splash::test::writeSyntheticShard(files / "model.safetensors", tensors);
    splash::test::writeSyntheticHeader(headers / "model.safetensors", tensors);
    const model::SafetensorsCheckpoint whole(files), header(headers, model::SourceContents::Headers);
    check(whole.holdsValues() && !header.holdsValues() &&
              model::safetensors::normStorage(header, layout) == model::safetensors::NormStorage::Multipliers,
          "a checkpoint of headers alone holds no values to read: " + name);
    check(images(header, layout) == images(whole, layout),
          "a checkpoint of headers alone plans the images its files plan: " + name);
    std::string refused;
    try {
      const model::SafetensorsCheckpoint asFiles(headers);
    } catch (const std::exception &error) {
      refused = error.what();
    }
    check(refused == "safetensors data range is invalid",
          "a checkpoint of headers alone opened as files was not refused: " + name);
    const std::string dropped = tensors[tensors.size() / 2].name;
    std::erase_if(tensors, [&](const splash::test::SyntheticTensor &tensor) { return tensor.name == dropped; });
    splash::test::writeSyntheticHeader(headers / "model.safetensors", tensors);
    refused.clear();
    try {
      const model::SafetensorsCheckpoint lacking(headers, model::SourceContents::Headers);
      static_cast<void>(images(lacking, layout));
    } catch (const std::exception &error) {
      refused = error.what();
    }
    check(refused.find(dropped) != std::string::npos,
          "a checkpoint of headers alone lacking " + dropped + " was not refused by name: " + refused);
  };
  const auto asSaved = [](std::vector<splash::test::SyntheticTensor> tensors) { return tensors; };
  planned(model::Qwen3_8Layout{}, "dense", asSaved);
  planned(model::Qwen3_6MoeLayout{}, "moe", asSaved);
  planned(model::Qwen3_6MoeLayout{}, "moe-nvfp4-experts", withNvfp4Experts);
}

// A checkpoint of transformers' fine-grained FP8, as Qwen's FP8 releases store
// it (F8_E4M3 values beside a BF16 weight_scale_inv per 128 x 128 block, and
// no weight_scale), plans each module it quantizes and the projections read
// as FP8_128, the routed and shared experts' too, from its files and from its
// shards' headers alone, as the model check plans it before any download: no
// weight_scale is the MX exponents' absence, not a missing tensor.
void checkFineGrainedFp8(const std::filesystem::path &directory) {
  const auto fp8128 = [](const std::string &) -> uint32_t { return GGUF_FMT_FP8128; };
  const auto planned = [&](const auto &layout, const std::string &name) {
    const std::vector<splash::test::SyntheticTensor> tensors =
        splash::test::floatTargetTensors(layout, fp8128, splash::test::FloatCheckpoint::FineGrainedFp8);
    const std::filesystem::path files = directory / ("fine-grained-fp8-files-" + name),
                                headers = directory / ("fine-grained-fp8-headers-" + name);
    splash::test::writeSyntheticShard(files / "model.safetensors", tensors);
    splash::test::writeSyntheticHeader(headers / "model.safetensors", tensors);
    std::set<std::string> quantized, read;
    for (const splash::test::SyntheticTensor &tensor : tensors)
      if (tensor.name.ends_with(".weight_scale_inv"))
        quantized.insert(tensor.name.substr(0, tensor.name.size() - std::string_view(".weight_scale_inv").size()));
    bool fp8 = true;
    std::vector<std::string> fromFiles, fromHeaders;
    std::string refused;
    try {
      const model::SafetensorsCheckpoint whole(files), header(headers, model::SourceContents::Headers);
      const model::safetensors::NormStorage norms = model::safetensors::normStorage(whole, layout);
      for (const model::gguf::Image &image : model::safetensors::planImages(whole, layout, norms)) {
        fromFiles.push_back(image.name + " " + std::to_string(image.bytes) + " " + model::gguf::imageFormats(image));
        const auto readBy = [&](const model::gguf::Repack &repack) {
          for (const model::gguf::TensorRows &rows : repack.sources)
            if (quantized.contains(rows.name)) read.insert(rows.name), fp8 &= repack.format == GGUF_FMT_FP8128;
        };
        for (const model::gguf::Repack &repack : image.repacks) readBy(repack);
        if (image.experts)
          for (const model::gguf::Repack &repack : image.experts->projections) readBy(repack);
      }
      for (const model::gguf::Image &image : model::safetensors::planImages(header, layout, norms))
        fromHeaders.push_back(image.name + " " + std::to_string(image.bytes) + " " + model::gguf::imageFormats(image));
    } catch (const std::exception &error) {
      refused = error.what();
    }
    check(refused.empty() && fp8 && read == quantized &&
              fromHeaders == fromFiles,
          "a fine-grained FP8 checkpoint plans its projections as FP8_128 from its files and its headers: " + name +
              (refused.empty() ? "" : ": " + refused));
  };
  planned(model::Qwen3_8Layout{}, "dense");
  planned(model::Qwen3_6MoeLayout{}, "moe");
}

// A checkpoint that keeps every tensor it does not quantize in F16, as
// AutoAWQ's and GPTQ's casts do (cyankiwi's AWQ of Qwen3.6-35B-A3B, an
// F16 input_layernorm among 131 F16 norms), plans from its shards' headers
// alone, as the model check plans it before any download, the tensors it
// plans from its files. Headers tell no norm storage, so their plan holds
// the norms as stored, where the files' holds them 1 below as F32.
void checkSixteenBitNorms(const std::filesystem::path &directory) {
  const auto fp8 = [](const std::string &) -> uint32_t { return GGUF_FMT_FP8; };
  const auto sources = [](const std::vector<model::gguf::Image> &images) {
    std::set<std::string> names;
    for (const model::gguf::Image &image : images) {
      for (const model::gguf::Copy &copy : image.copies) names.insert(copy.source.name);
      for (const model::gguf::Repack &repack : image.repacks)
        for (const model::gguf::TensorRows &rows : repack.sources) names.insert(rows.name);
      if (image.experts)
        for (const model::gguf::Repack &repack : image.experts->projections)
          for (const model::gguf::TensorRows &rows : repack.sources) names.insert(rows.name);
    }
    return names;
  };
  const auto planned = [&](const auto &layout, const std::string &name) {
    std::vector<splash::test::SyntheticTensor> tensors =
        splash::test::floatTargetTensors(layout, fp8, splash::test::FloatCheckpoint::ModelOptimizer);
    for (splash::test::SyntheticTensor &tensor : tensors) {
      if (tensor.dtype != "BF16") continue;
      tensor.dtype = "F16";
      for (size_t at = 0; at < tensor.data.size(); at += 2) {
        const uint16_t value = uint16_t(tensor.data[at] | tensor.data[at + 1] << 8);
        const uint16_t half = std::bit_cast<uint16_t>(static_cast<__fp16>(std::bit_cast<float>(uint32_t{value} << 16)));
        tensor.data[at] = uint8_t(half), tensor.data[at + 1] = uint8_t(half >> 8);
      }
    }
    const std::filesystem::path files = directory / ("sixteen-bit-norms-files-" + name),
                                headers = directory / ("sixteen-bit-norms-headers-" + name);
    splash::test::writeSyntheticShard(files / "model.safetensors", tensors);
    splash::test::writeSyntheticHeader(headers / "model.safetensors", tensors);
    std::set<std::string> fromFiles, fromHeaders;
    std::string refused;
    try {
      const model::SafetensorsCheckpoint whole(files), header(headers, model::SourceContents::Headers);
      fromFiles = sources(
          model::safetensors::planImages(whole, layout, model::safetensors::normStorage(whole, layout)));
      fromHeaders = sources(
          model::safetensors::planImages(header, layout, model::safetensors::normStorage(header, layout)));
    } catch (const std::exception &error) {
      refused = error.what();
    }
    check(refused.empty() && !fromFiles.empty() && fromHeaders == fromFiles,
          "a checkpoint of F16 norms plans from its headers the tensors it plans from its files: " + name +
              (refused.empty() ? "" : ": " + refused));
  };
  planned(model::Qwen3_8Layout{}, "dense");
  planned(model::Qwen3_6MoeLayout{}, "moe");
}

// What an image's plan writes, short of the GPU's repacks: its bytes with its
// fills and every copy written as stored in place, each converted copy's
// destination, conversion and rows as stored after them, then each repack's
// format, shape, planes and native rows (readRepackRows), from which the GPU
// writes the planes alike. Two plans the same here write the same image.
std::vector<uint8_t> written(const model::gguf::Image &image) {
  std::vector<uint8_t> bytes(image.bytes);
  const auto append = [&](const void *data, size_t size) {
    const auto *at = static_cast<const uint8_t *>(data);
    bytes.insert(bytes.end(), at, at + size);
  };
  // A source's rows: as stored, read in place, or the native rows a repack
  // of them alone builds.
  const auto storedRows = [](const model::gguf::TensorRows &rows) {
    std::vector<uint8_t> out(rows.rows * rows.imageRowBytes());
    if (!rows.safetensors.codes && !rows.safetensors.bfloat16 && !rows.ggufNvfp4RowBytes && !rows.float16RowBytes &&
        !rows.float8RowBytes) {
      if (rows.windows != 1 || rows.order.from != UINT64_MAX || rows.order.reversed)
        throw std::runtime_error("written() reads rows as stored in order alone: " + rows.name);
      rows.file->readData(rows.offset + rows.first * rows.rowBytes, out);
      return out;
    }
    model::gguf::Repack alone;
    alone.format = gguf_format_of(rows.type);
    alone.rows = rows.rows;
    alone.columns = model::gguf::decodedColumns(rows);
    alone.sources = {rows};
    model::readRepackRows(alone, 0, rows.rows, out.data());
    return out;
  };
  std::vector<uint8_t> converted;
  for (const model::gguf::Fill &fill : image.fills)
    std::memcpy(bytes.data() + fill.offset, fill.bytes.data(), fill.bytes.size());
  for (const model::gguf::Copy &copy : image.copies) {
    const std::vector<uint8_t> rows = storedRows(copy.source);
    if (copy.conversion == model::gguf::Conversion::None) {
      std::memcpy(bytes.data() + copy.destination, rows.data(), rows.size());
      continue;
    }
    append(&copy.destination, sizeof copy.destination);
    append(&copy.conversion, sizeof copy.conversion);
    append(&copy.source.type, sizeof copy.source.type);
    append(rows.data(), rows.size());
  }
  std::vector<const model::gguf::Repack *> repacks;
  for (const model::gguf::Repack &repack : image.repacks) repacks.push_back(&repack);
  if (image.experts)
    for (const model::gguf::Repack &repack : image.experts->projections) repacks.push_back(&repack);
  for (const model::gguf::Repack *repack : repacks) {
    uint64_t sourceRows = 0;
    for (const model::gguf::TensorRows &source : repack->sources) sourceRows += source.rows;
    for (const uint64_t value : {uint64_t{repack->format}, repack->rows, repack->columns, repack->plane0,
                                 repack->plane1, repack->meta, sourceRows})
      append(&value, sizeof value);
    std::vector<uint8_t> rows(sourceRows * quant_stored_row_bytes(repack->format, repack->columns));
    model::readRepackRows(*repack, 0, sourceRows, rows.data());
    append(rows.data(), rows.size());
  }
  return bytes;
}

// The native rows of an image's repacks whose first source's name holds
// `part`, in order, each followed by its format.
std::vector<std::vector<uint8_t>> repackRows(const model::gguf::Image &image, std::string_view part) {
  std::vector<std::vector<uint8_t>> result;
  for (const model::gguf::Repack &repack : image.repacks) {
    if (repack.sources.front().name.find(part) == std::string::npos) continue;
    result.emplace_back(repack.rows * quant_stored_row_bytes(repack.format, repack.columns));
    model::readRepackRows(repack, 0, repack.rows, result.back().data());
    result.back().push_back(uint8_t(repack.format));
  }
  return result;
}

// The routed experts of BF16 values a safetensors checkpoint holds in any of
// its layouts (Builder::experts), the tensors it holds telling which: MLX's
// stacked switch_mlp modules, transformers' one tensor of every expert,
// experts.gate_up_proj [experts, 2 rows, columns] of each expert's gate rows
// then its up rows (Qwen3.6-35B-A3B's, Qwen4-35B-A3B's and the other Qwen
// MoE releases') and experts.down_proj [experts, rows, columns], or a module
// of each expert's, under transformers' names or, as Flint's BF16 release
// stores them, mlx-lm's. The small MoE target's experts (256 x 512, down 512
// x 256) and an MLX Flint's (384 x 256, down 256 x 384, its 16-bit form of
// 64-element blocks): every layout of the same values writes the same images
// (written), the target's experts the rows its GGUF of those BF16 experts
// writes, under --weights auto and original, as a start plans them (their
// values read): MXFP8 where MXFP8 holds every expert's values exactly, else
// Q8_0 or as stored, a module of each expert's too where all but one
// expert's are MXFP8's (which refused, as of experts of two formats, before
// the experts of 16-bit modules loaded as one stack of them does).
void checkSafetensorsExpertLayouts(const std::filesystem::path &directory) {
  using model::gguf::Float16Weights;
  enum class Values { Other, Mxfp8, AllButOneMxfp8 };
  // `count` BF16 values of `experts` experts: q8_0Values, or MXFP8's (0,
  // +-0.5, +-1), or MXFP8's but expert 1's.
  const auto bitsOf = [](uint64_t count, uint64_t experts, Values kind, uint32_t seed) {
    const std::vector<float> drawn = q8_0Values(count, seed);
    std::vector<uint8_t> bytes(count * 2);
    for (uint64_t i = 0; i < count; ++i) {
      const bool mxfp8 = kind == Values::Mxfp8 || (kind == Values::AllButOneMxfp8 && i / (count / experts) != 1);
      const uint16_t bits = splash::test::floatToBf16(mxfp8 ? float(int((i * 7 + seed) % 5) - 2) * 0.5F : drawn[i]);
      std::memcpy(bytes.data() + 2 * i, &bits, 2);
    }
    return bytes;
  };
  using Tensors = std::vector<splash::test::SyntheticTensor>;
  // Each layout's plan of the checkpoint `tensors`, by name.
  const auto planned = [&](const std::string &name, const Tensors &tensors, const auto &geometry,
                           std::optional<model::safetensors::NormStorage> norms, Float16Weights weights) {
    const std::filesystem::path root = directory / ("expert-layouts-" + name);
    splash::test::writeSyntheticShard(root / "model.safetensors", tensors);
    const model::SafetensorsCheckpoint checkpoint(root);
    const std::vector<model::gguf::Image> images = model::safetensors::planImages(
        checkpoint, geometry, norms ? *norms : model::safetensors::normStorage(checkpoint, geometry),
        {.weights = weights, .exactlyMxfp8 = model::exactlyMxfp8});
    std::vector<std::vector<uint8_t>> result;
    for (const model::gguf::Image &image : images) result.push_back(written(image));
    return result;
  };
  const auto plannedOrError = [&](const std::string &name, const Tensors &tensors, const auto &geometry,
                                  std::optional<model::safetensors::NormStorage> norms, Float16Weights weights,
                                  std::string &error) {
    try {
      return planned(name, tensors, geometry, norms, weights);
    } catch (const std::exception &refusal) {
      error = name + ": " + refusal.what();
      return std::vector<std::vector<uint8_t>>{};
    }
  };
  const auto plain = [](const std::string &) { return std::pair{4u, 64u}; };

  // The small MoE target: MLX's names and stacked experts, transformers'
  // names (the convolution [channels, 1, taps]) with fused or per-expert
  // tensors, and its GGUF; its experts 256 wide, and 384 (down's rows of no
  // whole 256-value block, BF16's form of 64-element blocks as stored, as
  // Qwen3.8-Flash-Next's 640).
  const std::string mlx = "language_model.model.layers.0.mlp.", hf = "model.language_model.layers.0.mlp.";
  const std::array<std::string, 3> projections{"gate_proj", "up_proj", "down_proj"};
  const auto transformersName = [](std::string name) {
    if (name.starts_with("language_model.model.")) return "model.language_model." + name.substr(21);
    if (name.starts_with("language_model.lm_head.")) return name.substr(15);
    return name;
  };
  for (const uint32_t expertWidth : {256u, 384u}) {
    SmallTarget target = smallTarget(true);
    model::QwenTargetDimensions &g = target.geometry;
    if (g.expertIntermediateSize != expertWidth) {
      // Its tensors of that width, in their types, of zeros: the experts take
      // their values below, and no other tensor's values are compared.
      TensorTypes types;
      for (const Tensor &tensor : target.tensors) types[tensor.name] = tensor.type;
      g.expertIntermediateSize = expertWidth;
      target.tensors = targetTensors(g, types);
    }
    const uint64_t experts = g.experts, width = g.expertIntermediateSize, hidden = g.hiddenSize;
    const std::string wide = " (experts " + std::to_string(width) + " wide)";
    for (const Values kind : {Values::Other, Values::Mxfp8, Values::AllButOneMxfp8}) {
      // gate, up [experts, width, hidden] and down [experts, hidden, width].
      std::array<std::vector<uint8_t>, 3> bits;
      for (size_t p = 0; p < 3; ++p) bits[p] = bitsOf(experts * width * hidden, experts, kind, 3100 + uint32_t(p));
      const uint64_t matrix = width * hidden * 2; // bytes of an expert's matrix
      Tensors stacked, fused, perExpert;
      for (splash::test::SyntheticTensor &tensor : splash::test::mlxTargetTensors(g, plain)) {
        if (tensor.name.find(".switch_mlp.") != std::string::npos) continue;
        splash::test::SyntheticTensor renamed = tensor;
        renamed.name = transformersName(tensor.name);
        if (tensor.name.ends_with("conv1d.weight")) renamed.shape = {tensor.shape[0], 1, tensor.shape[1]};
        stacked.push_back(std::move(tensor));
        fused.push_back(renamed);
        perExpert.push_back(std::move(renamed));
      }
      std::vector<uint8_t> gateUp;
      for (uint64_t e = 0; e < experts; ++e)
        for (size_t p = 0; p < 2; ++p)
          gateUp.insert(gateUp.end(), bits[p].begin() + e * matrix, bits[p].begin() + (e + 1) * matrix);
      fused.push_back({hf + "experts.gate_up_proj", "BF16", {experts, 2 * width, hidden}, gateUp});
      fused.push_back({hf + "experts.down_proj", "BF16", {experts, hidden, width}, bits[2]});
      for (size_t p = 0; p < 3; ++p) {
        const std::vector<uint64_t> shape = p == 2 ? std::vector<uint64_t>{hidden, width}
                                                   : std::vector<uint64_t>{width, hidden};
        stacked.push_back({mlx + "switch_mlp." + projections[p] + ".weight", "BF16",
                           {experts, shape[0], shape[1]}, bits[p]});
        for (uint64_t e = 0; e < experts; ++e)
          perExpert.push_back({hf + "experts." + std::to_string(e) + "." + projections[p] + ".weight", "BF16", shape,
                               {bits[p].begin() + e * matrix, bits[p].begin() + (e + 1) * matrix}});
      }
      std::vector<Tensor> gguf = target.tensors;
      for (const auto &[name, p] : {std::pair{"blk.0.ffn_gate_exps.weight", 0},
                                    std::pair{"blk.0.ffn_up_exps.weight", 1},
                                    std::pair{"blk.0.ffn_down_exps.weight", 2}}) {
        Tensor &tensor = tensorNamed(gguf, name);
        tensor.type = model::ggml::kBF16;
        tensor.data = test_gguf::Bytes(bits[p].begin(), bits[p].end());
      }
      const auto ggufPath = directory / "expert-layouts.gguf";
      writeGguf(ggufPath, gguf, g);
      const std::string values = kind == Values::Other ? "other values"
                                 : kind == Values::Mxfp8 ? "MXFP8's values"
                                                         : "MXFP8's values but one expert's";
      for (const Float16Weights weights : {Float16Weights::Q8_0, Float16Weights::Published}) {
        const std::string mode = weights == Float16Weights::Q8_0 ? " under q8" : " as published";
        const auto norms = model::safetensors::NormStorage::Multipliers;
        std::string error;
        const auto mlxImages = plannedOrError("mlx", stacked, g, norms, weights, error);
        const auto fusedImages = plannedOrError("fused", fused, g, norms, weights, error);
        const auto perExpertImages = plannedOrError("per-expert", perExpert, g, norms, weights, error);
        check(error.empty() && !mlxImages.empty() && mlxImages == fusedImages && mlxImages == perExpertImages,
              "a checkpoint's BF16 experts of " + values + " write the same images stacked, fused and per expert" +
                  mode + wide + (error.empty() ? "" : ": " + error));
        // The plans read their files, which they hold open.
        model::WeightSource source(ggufPath);
        const model::GgufFile file(source);
        const std::vector<model::gguf::Image> ggufPlan = model::gguf::planImages(
            file, architecture(g), g, {.weights = weights, .exactlyMxfp8 = model::exactlyMxfp8});
        const model::SafetensorsCheckpoint checkpoint(directory / "expert-layouts-fused");
        const std::vector<model::gguf::Image> fusedPlan = model::safetensors::planImages(
            checkpoint, g, norms, {.weights = weights, .exactlyMxfp8 = model::exactlyMxfp8});
        // Gate's and up's rows of hidden values, down's of width.
        const auto formatOf = [&](uint64_t columns) {
          if (kind == Values::Mxfp8) return uint32_t{GGUF_FMT_MXFP8};
          return weights == Float16Weights::Q8_0 ? uint32_t{GGUF_FMT_Q80} : quant_float16_form(GGUF_FMT_BF16, columns);
        };
        const std::array<uint32_t, 3> formats{formatOf(hidden), formatOf(hidden), formatOf(width)};
        const auto ours = repackRows(fusedPlan[0], ".mlp.experts.");
        const bool same = ours.size() == 3 && ours == repackRows(ggufPlan[0], "_exps.") &&
                          ours[0].back() == formats[0] && ours[1].back() == formats[1] && ours[2].back() == formats[2];
        check(same, "a checkpoint's fused BF16 experts of " + values + " are its GGUF's expert rows in " +
                        kQuantFormats[formats[0]].name + ", down's in " + kQuantFormats[formats[2]].name + mode + wide);
      }
    }
  }

  // An MLX Flint's experts stacked, and as Flint's BF16 release stores them,
  // a module of each expert's under mlx-lm's names.
  model::FlintLayout flint;
  flint.layers = 4;
  flint.hiddenSize = 256;
  flint.vocabularySize = 256;
  flint.attentionWidth = 512;
  flint.attentionQueryHeads = 4;
  flint.attentionKvHeads = 1;
  flint.attentionHeadDimension = 128;
  flint.packedFullWidth = 512 + 2 * 128;
  flint.slidingWindow = 33;
  flint.slidingLayers = 0b0110;
  flint.unrotatedLayers = 0b1001;
  flint.firstDraftMaskToken = 240;
  flint.lastDraftMaskToken = 255;
  flint.maskToken = 240;
  flint.stopTokens = {1, 2};
  flint.intermediateSize = 256;
  flint.experts = 8;
  flint.expertsPerToken = 2;
  flint.expertIntermediateSize = 384;
  flint.leadingDenseLayers = 2;
  for (const Values kind : {Values::Other, Values::Mxfp8}) {
    Tensors stacked, perExpert;
    uint32_t seed = 3200;
    for (splash::test::SyntheticTensor &tensor : splash::test::mlxTargetTensors(flint, plain)) {
      const size_t at = tensor.name.find(".switch_mlp.");
      if (at == std::string::npos) {
        perExpert.push_back(tensor);
        stacked.push_back(std::move(tensor));
        continue;
      }
      if (!tensor.name.ends_with(".weight")) continue; // its scales and biases
      std::vector<uint64_t> shape = tensor.shape;
      shape.back() = shape.back() * 32 / 4;
      const std::vector<uint8_t> bits = bitsOf(shape[0] * shape[1] * shape[2], shape[0], kind, ++seed);
      stacked.push_back({tensor.name, "BF16", shape, bits});
      const uint64_t matrix = bits.size() / shape[0];
      for (uint64_t e = 0; e < shape[0]; ++e)
        perExpert.push_back({tensor.name.substr(0, at) + ".experts." + std::to_string(e) +
                                 tensor.name.substr(at + 11),
                             "BF16", {shape[1], shape[2]},
                             {bits.begin() + e * matrix, bits.begin() + (e + 1) * matrix}});
    }
    for (const Float16Weights weights : {Float16Weights::Q8_0, Float16Weights::Published}) {
      std::string error;
      const auto mlxImages = plannedOrError("flint-mlx", stacked, flint, std::nullopt, weights, error);
      const auto releaseImages = plannedOrError("flint-release", perExpert, flint, std::nullopt, weights, error);
      check(error.empty() && !mlxImages.empty() && mlxImages == releaseImages,
            std::string("an MLX Flint's BF16 experts of ") + (kind == Values::Mxfp8 ? "MXFP8's" : "other") +
                " values write the same images as a module of each expert's under mlx-lm's names" +
                (weights == Float16Weights::Q8_0 ? " under q8" : " as published") +
                (error.empty() ? "" : ": " + error));
    }
  }
}

// A checkpoint's PLE n-gram table of BF16 or F16 shards loads as stored, at
// any width, as a GGUF's table of those values does: Qwen's Qwen4-35B-A3B
// release's 128 values a row (rows of BF16's 256-value blocks would be no
// whole one) and Qwen3.8-Flash-Next's 160. The table image is the bytes the
// GGUF's writes (written); streamed, its rows are where its shards hold them,
// of the table's width (StreamedRows::columns), which the streamed table
// reads as its rows as stored (readRepackRows over the image's copies, as
// SafetensorsTargetLoader::streamTable reads them).
void checkSafetensorsFloat16Tables(const std::filesystem::path &directory) {
  constexpr uint64_t kShards = 4, kShardRows = 5;
  for (const uint64_t columns : {128, 160})
    for (const uint32_t type : {model::ggml::kBF16, model::ggml::kF16}) {
      const std::string name = model::ggmlTypeName(type) + " table of " + std::to_string(columns) + " values";
      model::QwenTargetDimensions g = qwen4TransformersGeometry();
      g.pleHeadDimension = uint32_t(columns);
      std::mt19937 rng(4200 + uint32_t(columns) + type);
      std::vector<uint8_t> table(kShards * kShardRows * columns * 2);
      for (uint8_t &byte : table) byte = uint8_t(rng());
      const std::filesystem::path root = directory / ("float16-table-" + std::to_string(columns) + "-" +
                                                      model::ggmlTypeName(type));
      splash::test::writeSyntheticShard(
          root / "model.safetensors",
          qwen4TransformersTensors(g, [&](std::vector<splash::test::SyntheticTensor> &out, const std::string &stem) {
            const uint64_t shardBytes = kShardRows * columns * 2;
            for (uint64_t shard = 0; shard < kShards; ++shard)
              out.push_back({stem + "shard_" + std::to_string(shard) + ".weight", type == model::ggml::kBF16 ? "BF16" : "F16",
                             {kShardRows, columns},
                             {table.begin() + shard * shardBytes, table.begin() + (shard + 1) * shardBytes}});
          }));
      // The GGUF of the dense target with that table.
      model::QwenTargetDimensions dense = qwen4ExpGeometry();
      dense.pleHeadDimension = uint32_t(columns);
      TensorTypes types = qwen4ExpTypes();
      for (const char *hyper : {"hc_attn_down.weight", "hc_attn_up.weight", "hc_ffn_down.weight", "hc_ffn_up.weight",
                                "output_hc_down.weight", "output_hc_up.weight"})
        types[hyper] = kQ8_0;
      types["per_layer_token_embd.weight"] = type;
      std::vector<Tensor> ggufTensors = targetTensors(dense, types, kShards * kShardRows);
      tensorNamed(ggufTensors, "per_layer_token_embd.weight").data = test_gguf::Bytes(table.begin(), table.end());
      const auto path = directory / "float16-table.gguf";
      writeGguf(path, ggufTensors, dense);
      model::WeightSource source(path);
      const model::GgufFile gguf(source);
      const model::SafetensorsCheckpoint checkpoint(root);
      for (const bool stream : {false, true}) {
        const std::string mode = stream ? " (streamed)" : "";
        std::string error;
        std::vector<model::gguf::Image> ours, theirs;
        try {
          ours = model::safetensors::planImages(checkpoint, g, model::safetensors::NormStorage::BelowMultipliers,
                                                {.streamTable = stream});
          theirs = model::gguf::planImages(gguf, architecture(dense), dense, {.streamTable = stream});
        } catch (const std::exception &refusal) {
          error = refusal.what();
        }
        check(error.empty() && ours.back().name == "ple.bin" && theirs.back().name == "ple.bin" &&
                  written(ours.back()) == written(theirs.back()),
              "planner loads a checkpoint's " + name + " as the image its GGUF's writes" + mode +
                  (error.empty() ? "" : ": " + error));
        if (!error.empty() || !stream) continue;
        const std::optional<model::gguf::StreamedRows> &rows = ours.back().streamedRows;
        model::gguf::Repack streamed;
        if (rows) {
          streamed.format = rows->format;
          streamed.rows = rows->rows;
          streamed.columns = rows->columns;
          for (const model::gguf::Copy &copy : ours.back().copies) streamed.sources.push_back(copy.source);
        }
        std::vector<uint8_t> read(table.size());
        if (rows && rows->rows * rows->rowBytes == read.size()) model::readRepackRows(streamed, 0, rows->rows, read.data());
        check(rows && rows->format == gguf_format_of(type) && rows->rows == kShards * kShardRows &&
                  rows->rowBytes == columns * 2 && rows->columns == columns && read == table,
              "planner streams a checkpoint's " + name + " as its shards' rows as stored");
      }
    }
}

// A checkpoint's F32 norm weights (Qwen3.5-122B-A10B's release keeps its GDN
// gated norms in F32) load into the values their BF16 ones would: in images
// of norms as stored (bf16), narrowed to the bf16 values they must equal; in
// images of F32 norms, as stored where a BF16 one widens (the gated norm)
// and centered as a BF16 one is (1 + w).
void checkSafetensorsFloat32Norms(const std::filesystem::path &directory) {
  SmallTarget target = smallTarget(true);
  const model::QwenTargetDimensions &g = target.geometry;
  const std::string layer = "language_model.model.layers.0.";
  const std::string gated = layer + "linear_attn.norm.weight", input = layer + "input_layernorm.weight";
  std::vector<splash::test::SyntheticTensor> tensors =
      splash::test::mlxTargetTensors(g, [](const std::string &) { return std::pair{4u, 64u}; });
  for (splash::test::SyntheticTensor &tensor : tensors)
    if (tensor.name == gated || tensor.name == input) {
      const float value = 1.5F;
      tensor.dtype = "F32";
      tensor.data.resize(tensor.shape.front() * sizeof value);
      for (uint64_t at = 0; at < tensor.shape.front(); ++at)
        std::memcpy(tensor.data.data() + at * sizeof value, &value, sizeof value);
    }
  const std::filesystem::path root = directory / "float32-norms";
  splash::test::writeSyntheticShard(root / "model.safetensors", tensors);
  const model::SafetensorsCheckpoint checkpoint(root);
  using model::gguf::Conversion;
  using model::safetensors::NormStorage;
  for (const auto &[storage, gatedConversion, inputConversion] :
       {std::tuple{NormStorage::Multipliers, Conversion::NarrowToBfloat16, Conversion::NarrowToBfloat16},
        std::tuple{NormStorage::BelowMultipliers, Conversion::None, Conversion::CenteredNorm}}) {
    const std::string mode = storage == NormStorage::Multipliers ? " of norms as stored" : " of F32 norms";
    std::vector<model::gguf::Image> images;
    std::string error;
    try {
      images = model::safetensors::planImages(checkpoint, g, storage);
    } catch (const std::exception &refusal) {
      error = refusal.what();
    }
    const model::gguf::Copy *gatedCopy = images.empty() ? nullptr : copyOf(images[0], gated);
    const model::gguf::Copy *inputCopy = images.empty() ? nullptr : copyOf(images[0], input);
    check(gatedCopy && gatedCopy->source.type == model::ggml::kF32 && gatedCopy->conversion == gatedConversion &&
              inputCopy && inputCopy->source.type == model::ggml::kF32 && inputCopy->conversion == inputConversion,
          "planner loads a checkpoint's F32 gated and input norms into the values of its BF16 ones in an image" +
              mode + (error.empty() ? "" : ": " + error));
  }
}

// --weights q4k-dense, q4k, q5k-dense and q5k: a dense projection's Q8_0
// planes load as Q4_K or Q5_K,
// and the output head's as Q6_K (q4k-dense, q5k-dense) or Q4_K/Q5_K (q4k,
// q5k); the routed experts
// and the shared expert's planes are not the dense tier and keep their
// formats. The byte counts the modes leave are printed.
void checkDenseWeights(const std::filesystem::path &directory) {
  using model::gguf::Float16Weights;
  SmallTarget target;
  target.geometry = qwen4ExpGeometry();
  target.geometry.ffnKind = model::QwenFfnKind::SparseMoe;
  target.geometry.experts = 4;
  target.geometry.expertsPerToken = 2;
  target.geometry.expertIntermediateSize = 256;
  TensorTypes types = qwen4ExpTypes();
  for (const char *name : {"hc_attn_down.weight", "hc_attn_inject.weight", "hc_ffn_down.weight",
                           "hc_ffn_inject.weight", "output_hc_down.weight", "hc_attn_up.weight", "hc_ffn_up.weight",
                           "output_hc_up.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                           "ffn_down_shexp.weight"})
    types[name] = kQ8_0;
  for (const char *layer : {"blk.0.", "blk.1."}) {
    for (const char *name : {"ffn_gate_exps.weight", "ffn_up_exps.weight"})
      types[std::string(layer) + name] = kQ4_K;
    types[std::string(layer) + "ffn_down_exps.weight"] = kIQ4_XS;
  }
  target.tensors = targetTensors(target.geometry, types);
  randomize(target.tensors, 1970);
  const std::filesystem::path path = directory / "dense-q4k.gguf";
  writeGguf(path, target.tensors, target.geometry);
  const auto plan = [&](Float16Weights weights) {
    return model::gguf::planImages(model::GgufFile(*std::make_shared<model::WeightSource>(path)),
                                   architecture(target.geometry), target.geometry,
                                   model::readingValues({.weights = weights}));
  };
  const auto formatOf = [](const std::vector<model::gguf::Image> &images, const std::string &tensor) {
    for (const model::gguf::Image &image : images)
      for (const model::gguf::Repack &repack : image.repacks)
        for (const model::gguf::TensorRows &source : repack.sources)
          if (source.name == tensor) return repack.format;
    return GGUF_FMT_COUNT;
  };
  const auto bytes = [](const std::vector<model::gguf::Image> &images, bool head) {
    uint64_t total = 0;
    for (const model::gguf::Image &image : images)
      for (const model::gguf::Repack &repack : image.repacks) {
        bool experts = false, isHead = false;
        for (const model::gguf::TensorRows &source : repack.sources) {
          experts |= source.name.find("_exps.weight") != std::string::npos;
          isHead |= source.name == "output.weight";
        }
        if (experts || isHead != head) continue;
        total += repack.rows * model::ggufRowBytes(kQuantFormats[repack.format], repack.columns);
      }
    return total;
  };
  struct Case {
    Float16Weights weights;
    uint32_t dense, head;
    const char *name;
  };
  uint64_t denseBytes[5] = {}, headBytes[5] = {};
  int at = 0;
  for (const Case &c : {Case{Float16Weights::Q6_K, GGUF_FMT_Q6K, GGUF_FMT_Q6K, "q6k"},
                        Case{Float16Weights::Q5_K_Dense, GGUF_FMT_Q5K, GGUF_FMT_Q6K, "q5k-dense"},
                        Case{Float16Weights::Q5_K, GGUF_FMT_Q5K, GGUF_FMT_Q5K, "q5k"},
                        Case{Float16Weights::Q4_K_Dense, GGUF_FMT_Q4K, GGUF_FMT_Q6K, "q4k-dense"},
                        Case{Float16Weights::Q4_K, GGUF_FMT_Q4K, GGUF_FMT_Q4K, "q4k"}}) {
    const std::vector<model::gguf::Image> images = plan(c.weights);
    const uint32_t attention = formatOf(images, "blk.1.attn_output.weight"),
                   gdn = formatOf(images, "blk.0.ssm_out.weight"),
                   shared = formatOf(images, "blk.0.ffn_up_shexp.weight"),
                   experts = formatOf(images, "blk.0.ffn_down_exps.weight"), head = formatOf(images, "output.weight");
    const auto named = [](uint32_t format) {
      return format < GGUF_FMT_COUNT ? std::string(gguf_reference::fmtName(format)) : std::string("no plane");
    };
    const std::string formats = "attn " + named(attention) + ", gdn " + named(gdn) + ", shexp " + named(shared) +
                                ", exps " + named(experts) + ", head " + named(head);
    check(attention == c.dense && gdn == c.dense && shared == c.dense && head == c.head &&
              experts == GGUF_FMT_IQ4XS,
          std::string("--weights ") + c.name + " loads a dense projection as " + named(c.dense) + ", the head as " +
              named(c.head) + ", and a routed expert as stored [" + formats + "]");
    denseBytes[at] = bytes(images, false);
    headBytes[at] = bytes(images, true);
    std::printf("  %-9s dense %llu B, head %llu B\n", c.name, (unsigned long long)denseBytes[at],
                (unsigned long long)headBytes[at]);
    ++at;
  }
  check(denseBytes[3] == denseBytes[4] && denseBytes[3] < denseBytes[1],
        "--weights q4k-dense and q4k read the same dense bytes, fewer than q5k's");
  check(headBytes[3] == headBytes[0] && headBytes[4] < headBytes[3],
        "--weights q4k-dense keeps the head's q6k bytes, q4k takes fewer");
  check(denseBytes[1] == denseBytes[2] && denseBytes[0] > denseBytes[1] && denseBytes[1] > denseBytes[3],
        "--weights q5k-dense and q5k read the same dense bytes, between q6k's and q4k's");
  check(headBytes[1] == headBytes[0] && headBytes[2] < headBytes[1] && headBytes[2] > headBytes[4],
        "--weights q5k-dense keeps the head's q6k bytes, q5k takes fewer, more than q4k's");
  // Whole 256-value blocks alone: a dense projection 320 wide (not whole Q5_K
  // blocks) loads as Q8_0 under q5k, and a Q8_0 row Q5_K blocks do not tile is
  // refused as Q5_K.
  const model::gguf::TensorRows narrow{"narrow", model::ggml::kBF16, 0, 1, 320 * 2, {}, nullptr};
  const model::gguf::TensorRows asQ8 =
      model::gguf::float16Planes(narrow, 320, false, {.weights = Float16Weights::Q5_K});
  check(asQ8.type == kQuantFormats[GGUF_FMT_Q80].ggml_type,
        "--weights q5k leaves a dense projection 320 wide as Q8_0, its rows not whole 256-value blocks");
  const model::gguf::TensorRows q8{"q8", kQuantFormats[GGUF_FMT_Q80].ggml_type, 0, 1,
                                   model::ggufRowBytes(kQuantFormats[GGUF_FMT_Q80], 320), {}, nullptr};
  bool refused = false;
  try {
    [[maybe_unused]] const model::gguf::TensorRows requantized =
        model::gguf::requantPlanes(q8, 320, GGUF_FMT_Q80, GGUF_FMT_Q5K);
  } catch (const std::exception &) {
    refused = true;
  }
  check(refused, "a Q8_0 row 320 wide is refused as Q5_K, its rows not whole 256-value blocks");
}

// --expert-weights q3k: a routed down projection stored as Q4_K, Q5_K or Q6_K
// loads as Q3_K, its gate and up projections as q4k's, and the shared expert
// and every dense tensor keep their formats; the down planes lose the bytes
// the formats differ by, and the gate/up planes do not move from q4k's.
void checkExpertQ3KDown(const std::filesystem::path &directory) {
  using model::gguf::ExpertWeights;
  SmallTarget target;
  target.geometry = qwen4ExpGeometry();
  target.geometry.ffnKind = model::QwenFfnKind::SparseMoe;
  target.geometry.experts = 4;
  target.geometry.expertsPerToken = 2;
  target.geometry.expertIntermediateSize = 256;
  TensorTypes types = qwen4ExpTypes();
  types["blk.0.ffn_gate_exps.weight"] = kQ6_K;
  types["blk.0.ffn_up_exps.weight"] = kQ5_K;
  types["blk.0.ffn_down_exps.weight"] = kQ4_K;
  types["blk.1.ffn_gate_exps.weight"] = kQ5_K;
  types["blk.1.ffn_up_exps.weight"] = kQ6_K;
  types["blk.1.ffn_down_exps.weight"] = kQ6_K;
  for (const char *name : {"hc_attn_down.weight", "hc_attn_inject.weight", "hc_ffn_down.weight",
                           "hc_ffn_inject.weight", "output_hc_down.weight", "hc_attn_up.weight", "hc_ffn_up.weight",
                           "output_hc_up.weight"})
    types[name] = kQ8_0;
  for (const char *name : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
    types[name] = kQ8_0;
  target.tensors = targetTensors(target.geometry, types);
  randomize(target.tensors, 1980);
  const std::filesystem::path path = directory / "expert-q3k-down.gguf";
  writeGguf(path, target.tensors, target.geometry);
  const Plan q4k = plan(path, target.geometry, {.expertWeights = ExpertWeights::Q4_K});
  const Plan q3k = plan(path, target.geometry, {.expertWeights = ExpertWeights::Q3_K});
  check(!q4k.error && !q3k.error,
        std::string("planner loads the q3k-down fixture: ") + (q4k.error ? *q4k.error : *q3k.error));
  const auto formatOf = [](const std::vector<model::gguf::Image> &images, const std::string &tensor) {
    for (const model::gguf::Image &image : images)
      for (const model::gguf::Repack &repack : image.repacks)
        for (const model::gguf::TensorRows &source : repack.sources)
          if (source.name == tensor) return repack.format;
    return GGUF_FMT_COUNT;
  };
  const auto bytes = [](const std::vector<model::gguf::Image> &images, bool down) {
    uint64_t total = 0;
    for (const model::gguf::Image &image : images)
      for (const model::gguf::Repack &repack : image.repacks)
        for (const model::gguf::TensorRows &source : repack.sources)
          if (source.name.find("_exps.weight") != std::string::npos &&
              (source.name.find("ffn_down_exps.weight") != std::string::npos) == down) {
            total += repack.rows * model::ggufRowBytes(kQuantFormats[repack.format], repack.columns);
            break;
          }
    return total;
  };
  const auto totalBytes = [](const std::vector<model::gguf::Image> &images) {
    uint64_t total = 0;
    for (const model::gguf::Image &image : images) total += image.bytes;
    return total;
  };
  for (const bool down : {false, true}) {
    const char *role = down ? "down" : "gate/up";
    check(formatOf(q3k.images, std::string("blk.0.ffn_") + (down ? "down" : "gate") + "_exps.weight") ==
                  (down ? GGUF_FMT_Q3K : GGUF_FMT_Q4K) &&
              formatOf(q3k.images, std::string("blk.1.ffn_") + (down ? "down" : "gate") + "_exps.weight") ==
                  (down ? GGUF_FMT_Q3K : GGUF_FMT_Q4K) &&
              formatOf(q3k.images, "blk.0.ffn_down_shexp.weight") == GGUF_FMT_Q80,
          std::string("--expert-weights q3k loads a routed ") + role + " as " +
              (down ? "Q3_K" : "Q4_K") + ", and the shared expert as stored");
  }
  const uint64_t q4Down = bytes(q4k.images, true), q3Down = bytes(q3k.images, true),
                 q4GateUp = bytes(q4k.images, false), q3GateUp = bytes(q3k.images, false);
  const uint64_t q4Total = totalBytes(q4k.images), q3Total = totalBytes(q3k.images);
  std::printf("  q4k down %llu B, gate/up %llu B, image %llu B\n", (unsigned long long)q4Down,
              (unsigned long long)q4GateUp, (unsigned long long)q4Total);
  std::printf("  q3k down %llu B, gate/up %llu B, image %llu B\n", (unsigned long long)q3Down,
              (unsigned long long)q3GateUp, (unsigned long long)q3Total);
  check(q3Down < q4Down && q3GateUp == q4GateUp && q3Total < q4Total,
        "q3k's down planes are fewer bytes than q4k's, its gate/up planes the same, and its image smaller");
}

// The fixture's native rows with their block scales in a model's range: the
// fixtures' random headers run to fp16's 65504, which a Q4_K cannot hold.
std::vector<uint8_t> realisticScales(std::vector<uint8_t> native, gguf_reference::Fmt f) {
  const uint16_t scale = gguf_reference::f2h(0.001F);
  for (size_t at = 0; at < native.size(); at += kQuantFormats[f].block_bytes) {
    if (f == gguf_reference::Q6K)
      std::memcpy(native.data() + at + gguf_reference::kQ6KD, &scale, 2);
    else {
      std::memcpy(native.data() + at, &scale, 2);
      if (f == gguf_reference::Q5K) std::memcpy(native.data() + at + 2, &scale, 2);
    }
  }
  return native;
}

// A Q5_K, Q6_K and Q8_0 expert's rows requantized to Q4_K by the production
// reader (readRepackRows, no GPU), against the CPU reference's Q4_K blocks of
// the source blocks' own values: the reader's block strides, offsets and
// decode, byte for byte.
void checkExpertQ4KRows(const std::filesystem::path &directory) {
  constexpr uint32_t kRows = 8, K = 512;
  const QuantFormat &q4k = kQuantFormats[GGUF_FMT_Q4K];
  for (const gguf_reference::Fmt source : {gguf_reference::Q5K, gguf_reference::Q6K, gguf_reference::Q80}) {
    const std::vector<uint8_t> native = realisticScales(fixture(source, kRows, K, 1960 + source), source);
    std::vector<float> values(kRows * K);
    for (uint32_t r = 0; r < kRows; ++r)
      gguf_reference::rowValues(source, native.data() + r * gguf_reference::rowBytes(source, K), K,
                                values.data() + r * K);
    std::vector<uint8_t> expected;
    bool held = true;
    for (uint32_t r = 0; r < kRows && held; ++r)
      for (uint32_t b = 0; b < K / q4k.block_elements && held; ++b) {
        std::array<uint8_t, 144> block{};
        held = model::gguf::quantizeQ4KBlock(
            std::span<const float, 256>(values.data() + r * K + b * q4k.block_elements, q4k.block_elements),
            std::span<uint8_t, 144>(block.data(), 144));
        expected.insert(expected.end(), block.begin(), block.end());
      }
    if (!held) {
      check(false, "the Q4_K reference built a value Q4_K cannot hold");
      continue;
    }
    const auto path = directory / ("expert-q4k-rows-" + std::to_string(int(source)));
    std::vector<uint8_t> input(96, 0);
    input.insert(input.end(), native.begin(), native.end());
    splash::test::writeFile(path, input);
    model::WeightSource file(path);
    file.setDataOffset(96);
    model::gguf::Repack step;
    step.format = GGUF_FMT_Q4K;
    step.rows = kRows;
    step.columns = K;
    model::gguf::TensorRows rows{"fixture", q4k.ggml_type, 0, kRows, model::ggufRowBytes(q4k, K), {}, &file};
    rows.requantFormat = source;
    rows.requantRowBytes = gguf_reference::rowBytes(source, K);
    step.sources.push_back(rows);
    std::vector<uint8_t> got(expected.size(), 0xAA);
    model::readRepackRows(step, 0, kRows, got.data());
    const auto mismatch = std::mismatch(got.begin(), got.end(), expected.begin(), expected.end());
    const uint64_t first = uint64_t(mismatch.first - got.begin());
    check(mismatch.first == got.end(),
          std::string(gguf_reference::fmtName(source)) + " expert rows requantized to Q4_K, byte for byte" +
              (mismatch.first == got.end()
                   ? ""
                   : " (first difference at " + std::to_string(first) + " of " + std::to_string(got.size()) +
                         ", block " + std::to_string(first / 144) + ", got " + std::to_string(int(*mismatch.first)) +
                         " expected " + std::to_string(int(*mismatch.second)) + ")"));
  }
}

// A Q4_K, Q5_K and Q6_K down projection's rows requantized to Q3_K by the
// production reader (readRepackRows, no GPU), against the CPU reference's
// Q3_K blocks of the source blocks' own values: the reader's block strides,
// offsets and decode, byte for byte.
void checkExpertQ3KRows(const std::filesystem::path &directory) {
  constexpr uint32_t kRows = 8, K = 512;
  const QuantFormat &q3k = kQuantFormats[GGUF_FMT_Q3K];
  for (const gguf_reference::Fmt source : {gguf_reference::Q4K, gguf_reference::Q5K, gguf_reference::Q6K}) {
    const std::vector<uint8_t> native = realisticScales(fixture(source, kRows, K, 2000 + source), source);
    std::vector<float> values(kRows * K);
    for (uint32_t r = 0; r < kRows; ++r)
      gguf_reference::rowValues(source, native.data() + r * gguf_reference::rowBytes(source, K), K,
                                values.data() + r * K);
    std::vector<uint8_t> expected;
    bool held = true;
    for (uint32_t r = 0; r < kRows && held; ++r)
      for (uint32_t b = 0; b < K / q3k.block_elements && held; ++b) {
        std::array<uint8_t, 110> block{};
        held = model::gguf::quantizeQ3KBlock(
            std::span<const float, 256>(values.data() + r * K + b * q3k.block_elements, q3k.block_elements),
            std::span<uint8_t, 110>(block.data(), 110));
        expected.insert(expected.end(), block.begin(), block.end());
      }
    if (!held) {
      check(false, "the Q3_K reference built a value Q3_K cannot hold");
      continue;
    }
    const auto path = directory / ("expert-q3k-rows-" + std::to_string(int(source)));
    std::vector<uint8_t> input(96, 0);
    input.insert(input.end(), native.begin(), native.end());
    splash::test::writeFile(path, input);
    model::WeightSource file(path);
    file.setDataOffset(96);
    model::gguf::Repack step;
    step.format = GGUF_FMT_Q3K;
    step.rows = kRows;
    step.columns = K;
    model::gguf::TensorRows rows{"fixture", q3k.ggml_type, 0, kRows, model::ggufRowBytes(q3k, K), {}, &file};
    rows.requantFormat = source;
    rows.requantRowBytes = gguf_reference::rowBytes(source, K);
    step.sources.push_back(rows);
    std::vector<uint8_t> got(expected.size(), 0xAA);
    model::readRepackRows(step, 0, kRows, got.data());
    const auto mismatch = std::mismatch(got.begin(), got.end(), expected.begin(), expected.end());
    const uint64_t first = uint64_t(mismatch.first - got.begin());
    check(mismatch.first == got.end(),
          std::string(gguf_reference::fmtName(source)) + " down rows requantized to Q3_K, byte for byte" +
              (mismatch.first == got.end()
                   ? ""
                   : " (first difference at " + std::to_string(first) + " of " + std::to_string(got.size()) +
                         ", block " + std::to_string(first / 110) + ", got " + std::to_string(int(*mismatch.first)) +
                         " expected " + std::to_string(int(*mismatch.second)) + ")"));
  }
}

// A Q5_K, Q6_K and Q8_0 tensor's rows requantized to Q5_K by the production
// reader (readRepackRows, no GPU), against the CPU reference's Q5_K blocks of
// the source blocks' own values: the reader's block strides, offsets and
// decode, byte for byte.
void checkDenseQ5KRows(const std::filesystem::path &directory) {
  constexpr uint32_t kRows = 8, K = 512;
  const QuantFormat &q5k = kQuantFormats[GGUF_FMT_Q5K];
  for (const gguf_reference::Fmt source : {gguf_reference::Q5K, gguf_reference::Q6K, gguf_reference::Q80}) {
    const std::vector<uint8_t> native = realisticScales(fixture(source, kRows, K, 1990 + source), source);
    std::vector<float> values(kRows * K);
    for (uint32_t r = 0; r < kRows; ++r)
      gguf_reference::rowValues(source, native.data() + r * gguf_reference::rowBytes(source, K), K,
                                values.data() + r * K);
    std::vector<uint8_t> expected;
    bool held = true;
    for (uint32_t r = 0; r < kRows && held; ++r)
      for (uint32_t b = 0; b < K / q5k.block_elements && held; ++b) {
        std::array<uint8_t, 176> block{};
        held = model::gguf::quantizeQ5KBlock(
            std::span<const float, 256>(values.data() + r * K + b * q5k.block_elements, q5k.block_elements),
            std::span<uint8_t, 176>(block.data(), 176));
        expected.insert(expected.end(), block.begin(), block.end());
      }
    if (!held) {
      check(false, "the Q5_K reference built a value Q5_K cannot hold");
      continue;
    }
    const auto path = directory / ("dense-q5k-rows-" + std::to_string(int(source)));
    std::vector<uint8_t> input(96, 0);
    input.insert(input.end(), native.begin(), native.end());
    splash::test::writeFile(path, input);
    model::WeightSource file(path);
    file.setDataOffset(96);
    model::gguf::Repack step;
    step.format = GGUF_FMT_Q5K;
    step.rows = kRows;
    step.columns = K;
    model::gguf::TensorRows rows{"fixture", q5k.ggml_type, 0, kRows, model::ggufRowBytes(q5k, K), {}, &file};
    rows.requantFormat = source;
    rows.requantRowBytes = gguf_reference::rowBytes(source, K);
    step.sources.push_back(rows);
    std::vector<uint8_t> got(expected.size(), 0xAA);
    model::readRepackRows(step, 0, kRows, got.data());
    const auto mismatch = std::mismatch(got.begin(), got.end(), expected.begin(), expected.end());
    const uint64_t first = uint64_t(mismatch.first - got.begin());
    check(mismatch.first == got.end(),
          std::string(gguf_reference::fmtName(source)) + " dense rows requantized to Q5_K, byte for byte" +
              (mismatch.first == got.end()
                   ? ""
                   : " (first difference at " + std::to_string(first) + " of " + std::to_string(got.size()) +
                         ", block " + std::to_string(first / 176) + ", got " + std::to_string(int(*mismatch.first)) +
                         " expected " + std::to_string(int(*mismatch.second)) + ")"));
  }
}

// --expert-weights q4k: a routed expert stored above Q4_K loads as Q4_K's
// planes, whole 256-value blocks, and IQ4_XS, Q4_K and every dense tensor keep
// theirs; the expert planes lose the bytes the formats differ by.
void checkExpertWeights(const std::filesystem::path &directory) {
  using model::gguf::ExpertWeights;
  SmallTarget target;
  target.geometry = qwen4ExpGeometry();
  // Its two layers routed: the fixture's Qwen4 is otherwise dense.
  target.geometry.ffnKind = model::QwenFfnKind::SparseMoe;
  target.geometry.experts = 4;
  target.geometry.expertsPerToken = 2;
  target.geometry.expertIntermediateSize = 256;
  TensorTypes types = qwen4ExpTypes();
  for (const uint32_t above : {kQ5_K, kQ6_K}) {
    for (const char *name : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
      types[std::string("blk.0.") + name] = above;
    types["blk.1.ffn_gate_exps.weight"] = kIQ4_XS;
    types["blk.1.ffn_up_exps.weight"] = kQ4_K;
    types["blk.1.ffn_down_exps.weight"] = kIQ4_XS;
    // The hyper-connection projections the fixture holds as F32 unless a test
    // names them, as the release's are Q8_0: dense, so Q6_K's role leaves them.
    for (const char *name : {"hc_attn_down.weight", "hc_attn_inject.weight", "hc_ffn_down.weight",
                             "hc_ffn_inject.weight", "output_hc_down.weight", "hc_attn_up.weight", "hc_ffn_up.weight",
                             "output_hc_up.weight"})
      types[name] = kQ8_0;
    // The shared expert's slices are not routed experts: they load as stored.
    for (const char *name : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
      types[name] = kQ8_0;
    target.tensors = targetTensors(target.geometry, types);
    randomize(target.tensors, 1950 + above);
    const std::filesystem::path path = directory / ("expert-q4k-" + std::to_string(above) + ".gguf");
    writeGguf(path, target.tensors, target.geometry);
    const Plan stored = plan(path, target.geometry, {.expertWeights = ExpertWeights::Published});
    const Plan q4k = plan(path, target.geometry, {.expertWeights = ExpertWeights::Q4_K});
    check(!stored.error && !q4k.error, std::string("planner loads the ") + model::ggmlTypeName(above) +
                                           " expert fixture: " + (stored.error ? *stored.error : *q4k.error));
    // The routed experts' repacks of both loads, in image order.
    const auto experts = [](const std::vector<model::gguf::Image> &images) {
      std::vector<const model::gguf::Repack *> result;
      for (const model::gguf::Image &image : images)
        for (const model::gguf::Repack &repack : image.repacks)
          for (const model::gguf::TensorRows &source : repack.sources)
            if (source.name.find("_exps.weight") != std::string::npos) {
              result.push_back(&repack);
              break;
            }
      return result;
    };
    const auto expertBytes = [](const std::vector<model::gguf::Image> &images) {
      uint64_t bytes = 0;
      for (const model::gguf::Image &image : images)
        for (const model::gguf::Repack &repack : image.repacks)
          for (const model::gguf::TensorRows &source : repack.sources)
            if (source.name.find("_exps.weight") != std::string::npos)
              bytes += repack.rows * model::ggufRowBytes(kQuantFormats[repack.format], repack.columns);
      return bytes;
    };
    const std::vector<const model::gguf::Repack *> before = experts(stored.images), after = experts(q4k.images);
    bool everyAbove = before.size() == 6 && after.size() == 6;   // 3 tensors a layer, 2 MoE layers
    for (size_t index = 0; index < after.size() && index < before.size(); ++index) {
      // Layer 0's three experts are the fixture's "above" type, layer 1's are
      // IQ4_XS, Q4_K and IQ4_XS; the sources keep image order.
      const int layer = int(index / 3);
      const uint32_t expected = layer == 0 ? GGUF_FMT_Q4K
                                           : (index % 3 == 1 ? GGUF_FMT_Q4K : GGUF_FMT_IQ4XS);
      everyAbove &= after[index]->format == expected && after[index]->rows == before[index]->rows &&
                    after[index]->columns == before[index]->columns;
    }
    check(everyAbove, std::string("planner loads the ") + model::ggmlTypeName(above) +
                          " experts as Q4_K and IQ4_XS and Q4_K experts as stored");
    // The shared expert's planes are its own, and keep their format.
    const auto shared = [](const std::vector<model::gguf::Image> &images) {
      std::vector<uint32_t> result;
      for (const model::gguf::Image &image : images)
        for (const model::gguf::Repack &repack : image.repacks)
          for (const model::gguf::TensorRows &source : repack.sources)
            if (source.name.find("_shexp.weight") != std::string::npos) result.push_back(repack.format);
      return result;
    };
    const bool sharedUnchanged =
        !shared(stored.images).empty() && shared(stored.images) == shared(q4k.images);
    check(sharedUnchanged, "--expert-weights q4k leaves the shared expert's planes as stored");
    const uint64_t storedBytes = expertBytes(stored.images), q4kBytes = expertBytes(q4k.images);
    check(q4kBytes < storedBytes, "--expert-weights q4k takes " + std::to_string(storedBytes - q4kBytes) +
                                      " of " + std::to_string(storedBytes) + " expert bytes (" +
                                      std::to_string(100 * (storedBytes - q4kBytes) / storedBytes) + "%)");
    const std::string typeName = model::ggmlTypeName(above);
    std::printf("  experts as %s: %llu bytes stored, %llu as Q4_K (%lld saved)\n", typeName.c_str(),
                (unsigned long long)storedBytes, (unsigned long long)q4kBytes,
                (long long)(storedBytes - q4kBytes));
  }
}

} // namespace

int main() {
  @autoreleasepool {
    const splash::test::TemporaryDirectory directory("splash-gguf-planner");
    guarded("planner on the dense target", [&] { checkDense(directory.path()); });
    guarded("planner --weights q4k-dense and q4k", [&] { checkDenseWeights(directory.path()); });
    guarded("planner dense rows requantized to Q5_K", [&] { checkDenseQ5KRows(directory.path()); });
    guarded("planner --expert-weights q4k rows", [&] { checkExpertQ4KRows(directory.path()); });
    guarded("planner --expert-weights q4k", [&] { checkExpertWeights(directory.path()); });
    guarded("planner --expert-weights q3k down", [&] { checkExpertQ3KDown(directory.path()); });
    guarded("planner q3k down rows", [&] { checkExpertQ3KRows(directory.path()); });
    guarded("planner on the MoE target", [&] { checkMoe(directory.path()); });
    guarded("planner on quantized alpha/beta", [&] { checkQuantizedAlphaBeta(directory.path()); });
    guarded("planner on llama.cpp's fused tensors", [&] { checkFusedTensors(directory.path()); });
    guarded("planner on the rotary metadata", [&] { checkRotary(directory.path()); });
    guarded("planner on a rotated target", [&] { checkRotation(directory.path()); });
    guarded("planner on a streamed PLE table", [&] { checkPleTableRows(directory.path()); });
    guarded("planner on Flash-Next hyper-connections", [&] { checkHyperConnections(directory.path()); });
    guarded("planner on Flash-Next's PLE table", [&] { checkPleTable(directory.path()); });
    guarded("planner on a split GGUF", [&] { checkSplit(directory.path()); });
    guarded("planner on a split GGUF's unread tensors", [&] { checkSplitUnread(directory.path()); });
    guarded("planner on Flint", [&] { checkFlint(directory.path()); });
    guarded("planner on NVFP4 activation scales", [&] { checkNvfp4InputScale(directory.path()); });
    guarded("planner on gathered values", [&] { checkGatheredValues(directory.path()); });
    guarded("planner on Inkling-2-Mini", [&] { checkInkling2(directory.path()); });
    guarded("planner on a safetensors checkpoint's 16-bit widths",
            [&] { checkSafetensorsFloat16Widths(directory.path()); });
    guarded("planner on a safetensors checkpoint's affine groups of 128",
            [&] { checkSafetensorsAffineGroups128(directory.path()); });
    guarded("overflowing coefficients", [&] { checkScaleOverflow(directory.path()); });
    guarded("planner on integer checkpoints and MX floats", [&] { checkSafetensorsIntegers(directory.path()); });
    guarded("planner on 16-bit weights under --weights", [&] { checkFloat16Weights(directory.path()); });
    guarded("planner on Qwen4's transformers layout", [&] {
      for (const uint32_t width : {qwen4TransformersGeometry().pleHeadDimension, 160u})
        checkQwen4Transformers(directory.path(), width);
    });
    guarded("planner on Qwen4's transformers layout in F16", [&] {
      checkQwen4Transformers(directory.path(), qwen4TransformersGeometry().pleHeadDimension, true);
    });
    guarded("PLE table formats", [&] { checkPleTableFormats(directory.path() / "table-formats"); });
    guarded("planner on a safetensors checkpoint's headers", [&] { checkSafetensorsHeaders(directory.path()); });
    guarded("planner on a fine-grained FP8 checkpoint", [&] { checkFineGrainedFp8(directory.path()); });
    guarded("planner on a checkpoint of F16 norms", [&] { checkSixteenBitNorms(directory.path()); });
    guarded("planner on a checkpoint's expert layouts", [&] { checkSafetensorsExpertLayouts(directory.path()); });
    guarded("planner on a checkpoint's 16-bit tables", [&] { checkSafetensorsFloat16Tables(directory.path()); });
    guarded("planner on a checkpoint's F32 norms", [&] { checkSafetensorsFloat32Norms(directory.path()); });
    std::printf("%s (%d failures)\n", failures ? "GGUF planner tests FAILED" : "GGUF planner tests passed", failures);
    return failures ? 1 : 0;
  }
}

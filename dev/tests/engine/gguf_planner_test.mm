// The GGUF image planner on the small dense and MoE targets, a rotated dense
// one, a small Flash-Next one, a small Flint one and a small Inkling-2-Mini
// and a small Muse Glimmer one, whose families list their images' tensors
// (gguf::planTargetImages): where each tensor goes and in which row
// order, which F32 tensors it narrows to bf16, in which 16-bit form it keeps
// a float projection's values (also a safetensors checkpoint's), where a
// streamed table's rows are, which part of a split GGUF each tensor is read
// from, and the sources it refuses; and the safetensors planner on a small
// Qwen4 target in transformers' layout, on the integer checkpoints of GPTQ,
// AWQ and compressed-tensors and on a small Muse Glimmer's checkpoints.
//   gguf-planner
#include "Checked.hpp"
#include "GgufFixtures.hpp"
#include "Inkling2Fixtures.hpp"
#include "MuseGlimmerCheckpoints.hpp"
#include "MuseGlimmerFixtures.hpp"
#include "OqhFixture.hpp"
#include "TestCheckpoint.hpp"
#include "TestChecks.hpp"
#include "metal/abi/Gguf.h"
#include "model/ExpertStore.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/Hy4Gguf.hpp"
#include "model/Hy4Vision.hpp"
#include "model/Inkling2Loop.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightStore.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <fstream>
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
  return copy && copy->conversion == model::gguf::Conversion::None && copy->source.order.asStored() &&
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
// RoPE base, rotated dimensions and RMS epsilon, and no RoPE scaling. The
// epsilon is its geometry's: a geometry of another its norms' kernels are
// compiled for plans from a GGUF that states that one.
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

  other = g;
  other.rmsEpsilon = SPLASH_RMS_EPSILON_E5;
  splash::test::writeFile(path, test_gguf::file(metadata(other), target.tensors));
  const Plan stated = plan(path, other);
  check(!stated.error, "planner plans a geometry of another RMS epsilon from a GGUF that states it" +
                           (stated.error ? ": " + *stated.error : ""));
  splash::test::writeFile(path, test_gguf::file(metadata(g), target.tensors));
  check(names(plan(path, other), {"attention.layer_norm_rms_epsilon 1e-06 (expected 1e-05)"}),
        "planner names an RMS epsilon that is not its geometry's");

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

// Muse Glimmer's own GGUF plan (model/MuseGlimmerGguf.cpp), of a small layout
// of its family's attention: each layer's queries' projection holds every
// head's query rows, then every head's gate rows from the gate's own tensor,
// one tensor of the image, the queries' and the keys' rows of each head
// half-split where the GGUF stores their RoPE pairs adjacent, which the rows
// read back show; its norms and post norms as stored, in the order its loader
// reads them, and its q and k norms' weights a row each, half-split as the
// rows they scale (an F16 one's widened); the head's image the weights of 1
// of the token rows' norm and the final norm times the logits' multiplier.
// Queries and gates of two types, as third-party quantizations give them
// (q6_k beside q4_k, q4_k beside iq2_xxs, four types in a layer, f16 beside
// q8_0), plan as two tensors, each its rows exactly, and F16 queries under
// --weights auto as Q8_0 rows of the one tensor a Q8_0 gate joins. Its
// metadata names each mismatch, a missing gate is a problem by name, and a
// GGUF that states no RoPE base of its sliding layers plans.
void checkMuseGlimmer(const std::filesystem::path &directory) {
  const model::MuseGlimmerLayout g = museGlimmerLayout(256, 256, 256);
  std::vector<Tensor> tensors = museGlimmerTensors(g, museGlimmerTypes());
  tensorNamed(tensors, "blk.2.attn_k_norm.weight").type = model::ggml::kF16;
  randomize(tensors, 1200);
  const auto path = directory / "muse-glimmer.gguf";
  // The plan's rows read `source`, which the last plan opened.
  std::unique_ptr<model::WeightSource> source;
  const auto planned = [&](const std::vector<test_gguf::Key> &keys, const std::vector<Tensor> &written) -> Plan {
    source.reset();
    splash::test::writeFile(path, test_gguf::file(keys, written));
    try {
      source = std::make_unique<model::WeightSource>(path);
      const model::GgufFile gguf(*source);
      return {model::ggufTargetPlan(g).images(gguf, {}), std::nullopt};
    } catch (const model::GgufError &error) {
      return {{}, error.what()};
    }
  };
  const Plan muse = planned(museGlimmerMetadata(g), tensors);
  check(!muse.error && muse.images.size() == g.layers + 2,
        "planner plans the Muse Glimmer target" + (muse.error ? ": " + *muse.error : ""));
  if (muse.error) return;
  // The source row an image row of heads whose pairs the GGUF stores
  // adjacent is read from: a head's pairs' firsts, its even rows, then their
  // seconds, its odd ones.
  const uint64_t headRows = g.attentionHeadDimension, pairs = g.rotaryPairs;
  const auto pairedRow = [&](uint64_t row) {
    const uint64_t at = row % headRows;
    return row - at + (at < pairs ? 2 * at : 2 * (at - pairs) + 1);
  };
  // `count` image rows of `tensor`, of `rowBytes` bytes each, from its row
  // `first` on: as stored, or with `paired` in that order.
  const auto rowsOf = [&](const Tensor &tensor, uint64_t rowBytes, uint64_t first, uint64_t count, bool paired) {
    test_gguf::Bytes rows;
    for (uint64_t row = 0; row < count; ++row) {
      const auto at = tensor.data.begin() + (first + (paired ? pairedRow(row) : row)) * rowBytes;
      rows.insert(rows.end(), at, at + rowBytes);
    }
    return rows;
  };
  const uint64_t rowBytes = gguf_reference::rowBytes(Fmt(gguf_format_of(kQ4_K)), g.hiddenSize);
  for (uint32_t layer = 0; layer < g.layers; ++layer) {
    const model::gguf::Image &image = muse.images[layer];
    const std::string p = "blk." + std::to_string(layer) + ".", at = "planner plans layer " + std::to_string(layer);
    const Tensor &query = tensorNamed(tensors, p + "attn_q.weight"), &key = tensorNamed(tensors, p + "attn_k.weight");
    const Tensor &gate = tensorNamed(tensors, p + "attn_gate.weight");
    const auto *queries = repackOf(image, p + "attn_q.weight");
    const bool together = queries && queries->rows == 2 * g.attentionWidth && queries->columns == g.hiddenSize &&
                          queries->sources.size() == 2 && image.type == 1 && queries->sources[0].name == query.name &&
                          queries->sources[1].name == gate.name && !queries->sources[0].first &&
                          !queries->sources[1].first && queries->sources[0].rows == g.attentionWidth &&
                          queries->sources[1].rows == g.attentionWidth &&
                          queries->sources[0].order.pairedHeadRows == headRows &&
                          !queries->sources[1].order.pairedHeadRows;
    check(together, at + "'s queries as every head's query rows, then every head's gate's, one tensor");
    test_gguf::Bytes expected = rowsOf(query, rowBytes, 0, g.attentionWidth, true);
    const test_gguf::Bytes gateRows = rowsOf(gate, rowBytes, 0, g.attentionWidth, false);
    expected.insert(expected.end(), gateRows.begin(), gateRows.end());
    test_gguf::Bytes read(expected.size());
    if (together) model::readRepackRows(*queries, 0, queries->rows, read.data());
    check(together && read == expected, at + "'s queries half-split and its gates as stored, by their rows");
    const auto *keys = repackOf(image, p + "attn_k.weight");
    const bool keyed = keys && keys->rows == headRows * g.attentionKvHeads && keys->sources.size() == 1 &&
                       keys->sources[0].order.pairedHeadRows == headRows;
    read.assign(key.data.size(), 0);
    if (keyed) model::readRepackRows(*keys, 0, keys->rows, read.data());
    check(keyed && read == rowsOf(key, rowBytes, 0, headRows * g.attentionKvHeads, true),
          at + "'s keys half-split, by their rows");
    const auto *values = repackOf(image, p + "attn_v.weight");
    check(values && values->sources.size() == 1 && values->sources[0].order.asStored(),
          at + "'s values as stored");
    for (const std::string name :
         {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"})
      check(asStored(copyOf(image, p + name), tensorNamed(tensors, p + name).data),
            "planner copies the F32 norm as stored: " + p + name);
    // A q or k norm's weights, one an element of a head: a row each, read
    // half-split as the head's rows they scale are; layer 2's F16 k norm's
    // widened.
    for (const std::string name : {"attn_q_norm.weight", "attn_k_norm.weight"}) {
      const Tensor &norm = tensorNamed(tensors, p + name);
      const bool f16 = norm.type == model::ggml::kF16;
      const model::gguf::Copy *copy = copyOf(image, p + name);
      check(copy && copy->source.rows == headRows && copy->source.rowBytes == norm.data.size() / headRows &&
                copy->source.order.pairedHeadRows == headRows &&
                copy->conversion ==
                    (f16 ? model::gguf::Conversion::WidenToFloat32 : model::gguf::Conversion::None),
            "planner reads the norm's weights half-split, a row each: " + p + name);
    }
    // The image's sections in the order its loader reads them: the post
    // norms after the attention's output and the FFN's down projection.
    const auto *output = repackOf(image, p + "attn_output.weight"), *down = repackOf(image, p + "ffn_down.weight");
    const auto *afterAttention = copyOf(image, p + "post_attention_norm.weight");
    const auto *beforeFfn = copyOf(image, p + "ffn_norm.weight"), *afterFfn = copyOf(image, p + "post_ffw_norm.weight");
    check(output && down && afterAttention && beforeFfn && afterFfn && output->meta < afterAttention->destination &&
              afterAttention->destination < beforeFfn->destination && beforeFfn->destination < down->plane0 &&
              down->meta < afterFfn->destination,
          at + "'s post norms after its attention and its FFN");
  }
  // The head's image: the token rows' norm of 1s, then the final norm times
  // the multiplier, before the head.
  const model::gguf::Image &head = muse.images[g.layers];
  const auto *finalNorm = copyOf(head, "output_norm.weight");
  check(finalNorm && finalNorm->conversion == model::gguf::Conversion::ScaledNorm &&
            finalNorm->factor == g.logitMultiplier,
        "planner scales the final norm by the logits' multiplier");
  const std::vector<float> ones(g.hiddenSize, 1.0F);
  check(finalNorm && std::ranges::any_of(head.fills, [&](const model::gguf::Fill &fill) {
          return fill.offset < finalNorm->destination && fill.bytes.size() == ones.size() * sizeof(float) &&
                 !std::memcmp(fill.bytes.data(), ones.data(), fill.bytes.size());
        }),
        "planner begins the head's image with the weights of 1 of the token rows' norm");

  const auto withKey = [&](const test_gguf::Key &replacement) {
    std::vector<test_gguf::Key> keys = museGlimmerMetadata(g);
    for (test_gguf::Key &key : keys)
      if (key.name == replacement.name) key = replacement;
    return keys;
  };
  check(names(planned(withKey(test_gguf::boolArrayKey("muse-glimmer.attention.sliding_window_pattern",
                                                      {true, true, false, true})),
                      tensors),
              {"does not match the target: attention.sliding_window_pattern"}),
        "planner names a sliding window pattern of other layers");
  check(names(planned(withKey(test_gguf::float32Key("muse-glimmer.logit_scale", 0.5F)), tensors),
              {"logit_scale 0.5 (expected 0.196116)"}),
        "planner names another logit scale");
  check(names(planned(withKey(test_gguf::float32Key("muse-glimmer.final_logit_softcapping", 30.0F)), tensors),
              {"final_logit_softcapping 30 (expected 20)"}),
        "planner names another softcap");
  check(names(planned(withKey(test_gguf::float32Key("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-6F)),
                      tensors),
              {"attention.layer_norm_rms_epsilon 1e-06 (expected 1e-05)"}),
        "planner names another RMS epsilon");
  check(names(planned(withKey(test_gguf::uint32Key("muse-glimmer.attention.sliding_window", 4096)), tensors),
              {"attention.sliding_window 4096 (expected 2048)"}),
        "planner names another window");
  check(names(planned(withKey(test_gguf::float32Key("muse-glimmer.rope.freq_base_swa", 1e4F)), tensors),
              {"rope.freq_base_swa 10000 (expected 500000)"}),
        "planner names another RoPE base of the sliding layers");
  check(names(planned(withKey(test_gguf::uint32Key("muse-glimmer.attention.head_count_kv", 4)), tensors),
              {"attention.head_count_kv 4 (expected 2)"}),
        "planner names other KV heads");
  std::vector<test_gguf::Key> oneBase = museGlimmerMetadata(g);
  std::erase_if(oneBase, [](const test_gguf::Key &key) { return key.name.ends_with("rope.freq_base_swa"); });
  check(!planned(oneBase, tensors).error, "planner plans a Muse Glimmer GGUF that states one RoPE base");
  std::vector<Tensor> ungated = tensors;
  std::erase_if(ungated, [](const Tensor &tensor) { return tensor.name == "blk.2.attn_gate.weight"; });
  check(names(planned(museGlimmerMetadata(g), ungated), {"attn_gate.weight (missing) in 1 layer"}),
        "planner names a missing gate");

  // Each layer's queries, gate, keys and values of a third-party quantization's types: bartowski's Q4_K_M (q6_k
  // beside q4_k) and IQ2_XXS (q4_k beside iq2_xxs, values q6_k), four types (an IQ3_S mix's), and F16 queries beside
  // a Q8_0 gate.
  constexpr uint32_t kIQ2_XXS = ggmlType("IQ2_XXS"), kIQ3_XXS = ggmlType("IQ3_XXS");
  const std::array<std::array<uint32_t, 4>, 4> types{{{kQ6_K, kQ4_K, kQ5_K, kQ6_K},
                                                      {kQ4_K, kIQ2_XXS, kQ4_K, kQ6_K},
                                                      {kIQ3_S, kIQ3_XXS, kQ5_K, kQ6_K},
                                                      {model::ggml::kF16, kQ8_0, kQ4_K, kQ8_0}}};
  std::vector<Tensor> mixed = tensors;
  uint32_t seed = 1250;
  for (uint32_t layer = 0; layer < g.layers; ++layer)
    for (size_t i = 0; i < 4; ++i) {
      Tensor &tensor = tensorNamed(mixed, "blk." + std::to_string(layer) + "." +
                                              std::array{"attn_q", "attn_gate", "attn_k", "attn_v"}[i] + ".weight");
      tensor.type = types[layer][i];
      tensor.data.clear();
      // F16 values of q8_0Values, finite, the others random blocks.
      if (tensor.type == model::ggml::kF16)
        for (const float value : q8_0Values(tensor.dims[0] * tensor.dims[1], ++seed)) {
          const uint16_t bits = gguf_reference::f2h(value);
          tensor.data.insert(tensor.data.end(), {uint8_t(bits), uint8_t(bits >> 8)});
        }
      else
        tensor.data = fixture(Fmt(gguf_format_of(tensor.type)), uint32_t(tensor.dims[1]), uint32_t(tensor.dims[0]),
                              ++seed);
    }
  for (const model::gguf::Float16Weights weights :
       {model::gguf::Float16Weights::Published, model::gguf::Float16Weights::Q8_0}) {
    const bool q8 = weights == model::gguf::Float16Weights::Q8_0;
    const std::string mode = q8 ? " under q8" : " as published";
    source.reset();
    splash::test::writeFile(path, test_gguf::file(museGlimmerMetadata(g), mixed));
    std::vector<model::gguf::Image> images;
    try {
      source = std::make_unique<model::WeightSource>(path);
      images = model::ggufTargetPlan(g).images(model::GgufFile(*source), {.weights = weights});
    } catch (const model::GgufError &error) {
      check(false, "planner plans queries and gates of two types" + mode + ": " + error.what());
      continue;
    }
    for (uint32_t layer = 0; layer < g.layers; ++layer) {
      const model::gguf::Image &image = images[layer];
      const std::string p = "blk." + std::to_string(layer) + ".", at = "planner plans mixed layer " +
                                                                    std::to_string(layer) + mode;
      const Tensor &query = tensorNamed(mixed, p + "attn_q.weight"), &gate = tensorNamed(mixed, p + "attn_gate.weight");
      // A tensor's rows of `columns` inputs in the image: as stored, half-split, or F16 ones as Q8_0.
      const auto imageRows = [&](const Tensor &tensor, bool paired) {
        const bool f16 = tensor.type == model::ggml::kF16;
        const uint64_t bytes = f16 ? 2 * g.hiddenSize : gguf_reference::rowBytes(Fmt(gguf_format_of(tensor.type)),
                                                                                 g.hiddenSize);
        const test_gguf::Bytes rows = rowsOf(tensor, bytes, 0, g.attentionWidth, paired);
        return f16 && q8 ? gguf_reference::quantizeQ8_0(float16Values(rows, tensor.type)) : rows;
      };
      // F16 queries under q8 join the Q8_0 gate; any other two types plan as two tensors.
      const bool joined = query.type == model::ggml::kF16 && q8;
      const auto *queries = repackOf(image, query.name), *gates = repackOf(image, gate.name);
      const uint32_t queryFormat = query.type == model::ggml::kF16 ? (q8 ? GGUF_FMT_Q80 : GGUF_FMT_F16)
                                                                   : gguf_format_of(query.type);
      test_gguf::Bytes expected = imageRows(query, true), gateExpected = imageRows(gate, false);
      if (joined) {
        expected.insert(expected.end(), gateExpected.begin(), gateExpected.end());
        test_gguf::Bytes read(expected.size());
        const bool shaped = queries && !gates && queries->format == GGUF_FMT_Q80 &&
                            queries->rows == 2 * g.attentionWidth && queries->sources.size() == 2 &&
                            queries->sources[0].float16Type == model::ggml::kF16 &&
                            queries->sources[1].name == gate.name;
        if (shaped) model::readRepackRows(*queries, 0, queries->rows, read.data());
        check(shaped && read == expected, at + ": F16 queries as Q8_0 rows of one tensor with their Q8_0 gate");
        continue;
      }
      test_gguf::Bytes read(expected.size()), gateRead(gateExpected.size());
      const bool shaped = queries && gates && queries->format == queryFormat &&
                          gates->format == gguf_format_of(gate.type) && queries->rows == g.attentionWidth &&
                          gates->rows == g.attentionWidth && queries->sources.size() == 1 &&
                          gates->sources.size() == 1 && queries->sources[0].order.pairedHeadRows == headRows &&
                          !gates->sources[0].order.pairedHeadRows && queries->meta < gates->plane0;
      if (shaped) {
        model::readRepackRows(*queries, 0, queries->rows, read.data());
        model::readRepackRows(*gates, 0, gates->rows, gateRead.data());
      }
      check(shaped && read == expected && gateRead == gateExpected,
            at + ": queries half-split, then the gate as stored, two tensors of their own types");
    }
  }
}

// Muse Glimmer's checkpoints (model/MuseGlimmerSafetensors.cpp), its
// release's BF16 one, its Model Optimizer one of NVFP4 projections, head and
// token table and its packed INT4 one of fractional_q4 projections, head and
// token table, of a small layout of its family's attention, planned from
// their headers as a start plans them (with its integer packings): images of
// the names, types and bytes of those of its GGUF of the same values
// (museGlimmerConverted), their planes of the same formats, shapes and rows,
// under either --weights; each layer's queries' projection q_proj's rows,
// then gate_proj's, and its keys' rows as stored, half-split as the image
// holds them; its four layer norms the F32 1 + w of their weights,
// its q and k norms, which no tensor holds, the queries' scale and 1s; the
// head's image the weights of 1 of the token rows' norm and the final norm
// times the logits' multiplier. Only the BF16 one loads otherwise under
// --weights auto. Its MLX conversions, by mlx-vlm's names, plan as the same
// tensors by transformers' names do, queries and a gate of two formats as
// two tensors. A missing norm, a norm or queries of another shape and ambiguous
// or incomplete MLX heads are refused by name.
void checkMuseGlimmerCheckpoints(const std::filesystem::path &directory) {
  using model::gguf::Float16Weights;
  const model::MuseGlimmerLayout g = museGlimmerLayout(256, 256, 256);
  const uint64_t head = g.attentionHeadDimension;
  const model::SafetensorsTargetPlan plan = model::safetensorsTargetPlan(g, {});
  // A checkpoint of `tensors` written as headers alone.
  const auto headers = [&](const std::string &name, const std::vector<splash::test::SyntheticTensor> &tensors) {
    splash::test::writeSyntheticHeader(directory / name / "model.safetensors", tensors);
    return model::SafetensorsCheckpoint(directory / name, model::SourceContents::Headers);
  };
  for (const MuseGlimmerForm form : kMuseGlimmerForms) {
    const std::string kind = weightsName(form), name = "muse-glimmer-" + kind;
    std::vector<splash::test::SyntheticTensor> tensors = museGlimmerCheckpoint(g, form);
    seedCheckpoint(tensors, 1301 + uint32_t(form));
    const auto path = directory / (name + ".gguf");
    writeMuseGlimmerGguf(path, museGlimmerConverted(g, tensors, form), g);
    model::WeightSource source(path);
    const model::GgufFile gguf(source);
    const model::SafetensorsCheckpoint checkpoint = headers(name, museGlimmerCheckpoint(g, form));
    for (const Float16Weights weights : {Float16Weights::Published, Float16Weights::Q8_0}) {
      const std::string mode = weights == Float16Weights::Q8_0 ? " under --weights auto" : " as published";
      const model::SafetensorsTargetPlan::Images images = plan.images(checkpoint, {.weights = weights});
      const std::vector<model::gguf::Image> converted = model::ggufTargetPlan(g).images(gguf, {.weights = weights});
      bool same = images.float32Norms && images.images.size() == converted.size();
      for (size_t index = 0; same && index < converted.size(); ++index) {
        const model::gguf::Image &image = images.images[index], &other = converted[index];
        same = image.name == other.name && image.layer == other.layer && image.type == other.type &&
               image.bytes == other.bytes && image.repacks.size() == other.repacks.size();
        for (size_t at = 0; same && at < other.repacks.size(); ++at) {
          const model::gguf::Repack &repack = image.repacks[at], &expected = other.repacks[at];
          same = repack.format == expected.format && repack.rows == expected.rows &&
                 repack.columns == expected.columns && repack.plane0 == expected.plane0 &&
                 repack.meta == expected.meta && repack.sources.size() == expected.sources.size();
          for (size_t part = 0; same && part < expected.sources.size(); ++part)
            same = repack.sources[part].first == expected.sources[part].first &&
                   repack.sources[part].rows == expected.sources[part].rows;
        }
      }
      check(same, "planner lays out a " + kind + " Muse Glimmer checkpoint as its GGUF" + mode);
    }
    const std::vector<model::gguf::Image> images = plan.images(checkpoint, {}).images;
    for (uint32_t layer = 0; layer < g.layers; ++layer) {
      const model::gguf::Image &image = images[layer];
      const std::string p = "model.language_model.layers." + std::to_string(layer) + ".";
      const std::string at = "planner plans " + kind + " checkpoint layer " + std::to_string(layer);
      const auto *queries = repackOf(image, p + "self_attn.q_proj");
      bool whole = queries && queries->sources.size() == 2;
      for (size_t part = 0; whole && part < 2; ++part) {
        const model::gguf::TensorRows &rows = queries->sources[part];
        whole = rows.name == p + (part ? "self_attn.gate_proj" : "self_attn.q_proj") && rows.first == 0 &&
                rows.rows == g.attentionWidth && !rows.order.pairedHeadRows;
      }
      const auto *keys = repackOf(image, p + "self_attn.k_proj");
      check(whole && keys && keys->sources.size() == 1 && !keys->sources[0].order.pairedHeadRows,
            at + "'s queries q_proj's rows, then gate_proj's, and its keys as stored");
      bool centered = true;
      for (const char *norm : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                               "post_feedforward_layernorm"}) {
        const model::gguf::Copy *copy = copyOf(image, p + norm + ".weight");
        centered = centered && copy && copy->conversion == model::gguf::Conversion::CenteredNorm;
      }
      check(centered, at + "'s layer norms as the F32 1 + w of their weights");
      const auto holds = [&](float value) {
        const std::vector<float> values(head, value);
        return std::ranges::any_of(image.fills, [&](const model::gguf::Fill &fill) {
          return fill.bytes.size() == values.size() * sizeof(float) &&
                 !std::memcmp(fill.bytes.data(), values.data(), fill.bytes.size());
        });
      };
      check(holds(model::MuseGlimmerLayout::queryScale) && holds(1.0F),
            at + "'s q and k norms the queries' scale and 1s, which no tensor holds");
    }
    const model::gguf::Image &headImage = images[g.layers];
    const model::gguf::Copy *finalNorm = copyOf(headImage, "model.language_model.norm.weight");
    const std::vector<float> ones(g.hiddenSize, 1.0F);
    check(finalNorm && finalNorm->conversion == model::gguf::Conversion::ScaledNorm &&
              finalNorm->factor == g.logitMultiplier &&
              std::ranges::any_of(headImage.fills,
                                  [&](const model::gguf::Fill &fill) {
                                    return fill.offset < finalNorm->destination &&
                                           fill.bytes.size() == ones.size() * sizeof(float) &&
                                           !std::memcmp(fill.bytes.data(), ones.data(), fill.bytes.size());
                                  }),
          "planner begins a " + kind +
              " checkpoint's head image with the token rows' norm of 1s, then the final norm times the multiplier");
    const bool bf16 = form == MuseGlimmerForm::Bf16;
    check(model::weightModes(plan, checkpoint).differ == bf16,
          "planner loads a " + kind + " Muse Glimmer checkpoint " + (bf16 ? "otherwise" : "the same") +
              " under --weights auto");
  }

  // Refused by name, as a start refuses each.
  const auto refuses = [&](const std::string &tensor, std::vector<splash::test::SyntheticTensor> tensors,
                           const std::string &error, const std::string &what) {
    std::string refusal;
    try {
      static_cast<void>(plan.images(headers("muse-glimmer-refused", tensors), {}));
    } catch (const model::WeightStoreError &thrown) {
      refusal = thrown.what();
    }
    check(refusal.find(error) != std::string::npos && refusal.find(tensor) != std::string::npos,
          "planner refuses a Muse Glimmer checkpoint " + what + (refusal.empty() ? "" : ": " + refusal));
  };
  // An MLX conversion (4-bit affine in groups of 64, by mlx-vlm's names):
  // its images those of the same tensors by transformers' names, section by
  // section, each layer's queries its q_proj's rows, then its gate_proj's,
  // the same under either --weights.
  const std::vector<splash::test::SyntheticTensor> mlx = museGlimmerCheckpoint(g, MuseGlimmerForm::Mlx);
  const model::SafetensorsCheckpoint mlxCheckpoint = headers("muse-glimmer-MLX", mlx);
  const std::vector<model::gguf::Image> mlxImages = plan.images(mlxCheckpoint, {}).images;
  const std::vector<model::gguf::Image> named =
      plan.images(headers("muse-glimmer-MLX-named", transformersNamed(mlx)), {}).images;
  bool same = mlxImages.size() == named.size() && mlxImages.size() == g.layers + 2;
  for (size_t index = 0; same && index < named.size(); ++index) {
    const model::gguf::Image &image = mlxImages[index], &other = named[index];
    same = image.name == other.name && image.bytes == other.bytes && image.repacks.size() == other.repacks.size() &&
           image.copies.size() == other.copies.size();
    for (size_t at = 0; same && at < other.repacks.size(); ++at)
      same = image.repacks[at].format == GGUF_FMT_AF4G64 && image.repacks[at].format == other.repacks[at].format &&
             image.repacks[at].rows == other.repacks[at].rows && image.repacks[at].plane0 == other.repacks[at].plane0 &&
             image.repacks[at].meta == other.repacks[at].meta;
    for (size_t at = 0; same && at < other.copies.size(); ++at)
      same = image.copies[at].conversion == other.copies[at].conversion &&
             image.copies[at].destination == other.copies[at].destination;
  }
  const auto *mlxQueries = repackOf(mlxImages.front(), "language_model.model.layers.0.self_attn.q_proj");
  check(same && mlxQueries && mlxQueries->sources.size() == 2 &&
            mlxQueries->sources[1].name == "language_model.model.layers.0.self_attn.gate_proj" &&
            !model::weightModes(plan, mlxCheckpoint).differ,
        "planner lays out an MLX Muse Glimmer conversion as the same tensors by transformers' names");
  auto topHead = rootHead(mlx);
  const auto duplicate = [&](const std::string &plane) {
    for (const auto &tensor : mlx)
      if (tensor.name == "language_model.lm_head." + plane) topHead.push_back(tensor);
  };
  duplicate("biases");
  refuses("lm_head", topHead, "holds both", "with a stray nested head bias");
  duplicate("weight");
  duplicate("scales");
  refuses("lm_head", topHead, "holds both", "with both head names");
  topHead = rootHead(mlx);
  std::erase_if(topHead, [](const auto &tensor) { return tensor.name == "lm_head.scales"; });
  refuses("lm_head", topHead, "needs affine", "without the root head scales");

  topHead = rootHead(mlx);
  for (auto &tensor : topHead)
    if (tensor.name == "lm_head.scales") tensor.dtype = "U8";
  refuses("lm_head", topHead, "needs affine", "with a non-affine root head");

  // An MLX conversion of 8-bit queries beside a 4-bit gate in a layer (as
  // avi0n's and VisualInference's give a layer's attention more bits): its
  // queries and its gate two tensors of the image, each of its own format.
  std::vector<splash::test::SyntheticTensor> mixed = mlx;
  const std::string mixedQueries = "language_model.model.layers.1.self_attn.q_proj";
  for (splash::test::SyntheticTensor &tensor : mixed)
    if (tensor.name == mixedQueries + ".weight") tensor.shape = {g.attentionWidth, g.hiddenSize / 4};
  const std::vector<model::gguf::Image> mixedImages = plan.images(headers("muse-glimmer-MLX-mixed", mixed), {}).images;
  const auto *mixedQueryRows = repackOf(mixedImages[1], mixedQueries);
  const auto *mixedGates = repackOf(mixedImages[1], "language_model.model.layers.1.self_attn.gate_proj");
  check(mixedQueryRows && mixedGates && mixedQueryRows != mixedGates && mixedQueryRows->format == GGUF_FMT_AF8G64 &&
            mixedGates->format == GGUF_FMT_AF4G64 && mixedQueryRows->rows == g.attentionWidth &&
            mixedGates->rows == g.attentionWidth && mixedQueryRows->sources.size() == 1 &&
            mixedGates->sources.size() == 1,
        "planner lays out an MLX conversion's 8-bit queries and 4-bit gate as two tensors of their own formats");

  const std::string layer1 = "model.language_model.layers.1.", layer2 = "model.language_model.layers.2.";
  std::vector<splash::test::SyntheticTensor> unnormed = museGlimmerCheckpoint(g, MuseGlimmerForm::Bf16);
  std::erase_if(unnormed,
                [&](const auto &tensor) { return tensor.name == layer2 + "post_feedforward_layernorm.weight"; });
  refuses(layer2 + "post_feedforward_layernorm.weight", unnormed, "missing source tensor: ", "without a post norm");
  std::vector<splash::test::SyntheticTensor> reshaped = museGlimmerCheckpoint(g, MuseGlimmerForm::Bf16);
  for (splash::test::SyntheticTensor &tensor : reshaped)
    if (tensor.name == layer1 + "input_layernorm.weight") tensor.shape = {g.hiddenSize / 2};
    else if (tensor.name == layer2 + "self_attn.q_proj.weight") tensor.shape = {g.attentionWidth / 2, g.hiddenSize};
  refuses(layer1 + "input_layernorm.weight", reshaped, "source tensor type or shape does not match: ",
          "of a norm of another shape");
  std::erase_if(reshaped, [&](const auto &tensor) { return tensor.name == layer1 + "input_layernorm.weight"; });
  reshaped.push_back({layer1 + "input_layernorm.weight", "BF16", {g.hiddenSize}});
  refuses(layer2 + "self_attn.q_proj", reshaped, "source tensor type or shape does not match: ",
          "of queries of another shape");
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
// With mlxPleTaps, the PLE convolution [channels, taps, 1], MLX's shape,
// beside the GDN's [channels, 1, taps]: both plan as their bytes, each
// channel's taps in order.
void checkQwen4Transformers(const std::filesystem::path &directory, uint32_t tableWidth, bool float16 = false,
                            bool mlxPleTaps = false) {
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
  std::vector<splash::test::SyntheticTensor> tensors =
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
  if (mlxPleTaps) {
    for (auto &tensor : tensors)
      if (tensor.name.ends_with(".ple.conv1d.weight")) std::swap(tensor.shape[1], tensor.shape[2]);
  }
  const std::filesystem::path root = directory / ("qwen4-transformers-" + std::to_string(tableWidth) +
                                                  (float16 ? "-f16" : "") + (mlxPleTaps ? "-mlx-ple" : ""));
  splash::test::writeSyntheticShard(root / "model.safetensors", tensors);
  const model::SafetensorsCheckpoint checkpoint(root);
  check(model::safetensors::normStorage(checkpoint, g) == model::safetensors::NormStorage::BelowMultipliers,
        "planner reads Qwen4's transformers norms as stored below their multipliers");
  for (const bool stream : {false, true}) {
    const std::string mode = width + (stream ? " (table streamed)" : "") + (float16 ? " (F16)" : "") +
                             (mlxPleTaps ? " (MLX PLE taps)" : "");
    std::vector<model::gguf::Image> images;
    try {
      images = model::safetensors::planImages(checkpoint, g, model::safetensors::NormStorage::BelowMultipliers,
                                              {.streamTable = stream});
    } catch (const std::exception &error) {
      check(false, "planner refused Qwen4's transformers layout" + mode + ": " + error.what());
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
          "planner copies Qwen4's GDN and PLE taps in channel order" + mode);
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
                (float16 ? " (F16)" : "") + (mlxPleTaps ? " (MLX PLE taps)" : "") + (stream ? " (streamed)" : "") +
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
// of a MoE whose routed experts are NVFP4 beside the global scales its
// files' plan reads (withNvfp4Experts), and of a MoE whose affine scales and
// biases are F16, as MLX keeps them for F16 weights (issue #1172). Its
// tensors' data lies past its files, which a checkpoint of whole files
// refuses, and a tensor it lacks is refused alike, by name.
void checkSafetensorsHeaders(const std::filesystem::path &directory) {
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
    std::vector<splash::test::SyntheticTensor> tensors =
        made(splash::test::mlxTargetTensors(layout, splash::test::releaseBits));
    splash::test::writeSyntheticShard(files / "model.safetensors", tensors);
    splash::test::writeSyntheticHeader(headers / "model.safetensors", tensors);
    const model::SafetensorsCheckpoint whole(files), header(headers, model::SourceContents::Headers);
    check(whole.holdsValues() && !header.holdsValues() &&
              model::safetensors::normStorage(header, layout) == model::safetensors::NormStorage::Multipliers,
          "a checkpoint of headers alone holds no values to read: " + name);
    check(images(header, layout) == images(whole, layout),
          "a checkpoint of headers alone plans the images its files plan: " + name);
    // Some MLX checkpoints keep the transformers tap axis under MLX module names.
    for (auto &tensor : tensors)
      if (tensor.name.ends_with(".conv1d.weight")) std::swap(tensor.shape[1], tensor.shape[2]);
    splash::test::writeSyntheticHeader(headers / "model.safetensors", tensors);
    const model::SafetensorsCheckpoint tapsLast(headers, model::SourceContents::Headers);
    check(images(tapsLast, layout) == images(whole, layout), "the depthwise tap axis changed the image plan: " + name);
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
  const auto withFloat16Scales = [](std::vector<splash::test::SyntheticTensor> tensors) {
    for (splash::test::SyntheticTensor &tensor : tensors)
      if (tensor.name.ends_with(".scales") || tensor.name.ends_with(".biases")) tensor.dtype = "F16";
    return tensors;
  };
  planned(model::Qwen3_8Layout{}, "dense", asSaved);
  planned(model::Qwen3_6MoeLayout{}, "moe", asSaved);
  planned(model::Qwen3_6MoeLayout{}, "moe-nvfp4-experts", withNvfp4Experts);
  planned(model::Qwen3_6MoeLayout{}, "moe-f16-scales", withFloat16Scales);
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
      if (rows.windows != 1 || !rows.order.asStored())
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

// An MLX checkpoint whose affine scales and biases are F16, as MLX writes
// them where it quantized F16 weights (ukisai/Swift-Qwen4-35B-A3B-MLX-4bit's,
// issue #1172), writes the images (written) of its BF16 twin, whose scales
// and biases are its F16 ones rounded to the nearest bf16, most of these
// drawn values moving: the small MoE target, its routed experts loaded and
// streamed. The CPU builds its streamed experts' rows, where the GPU builds
// the twin's from their planes as stored (storedPlanes).
void checkSafetensorsFloat16Scales(const std::filesystem::path &directory) {
  const model::QwenTargetDimensions g = smallTarget(true).geometry;
  std::mt19937 rng(1172);
  std::normal_distribution<float> draw(0.0f, 0.02f);
  std::vector<splash::test::SyntheticTensor> float16 = splash::test::mlxTargetTensors(g, splash::test::releaseBits),
                                             bfloat16;
  uint64_t values = 0, rounded = 0;
  for (splash::test::SyntheticTensor &tensor : float16) {
    bfloat16.push_back(tensor);
    if (!tensor.name.ends_with(".scales") && !tensor.name.ends_with(".biases")) continue;
    uint64_t count = 1;
    for (uint64_t dim : tensor.shape) count *= dim;
    tensor.dtype = "F16";
    tensor.data.resize(2 * count);
    bfloat16.back().data.resize(2 * count);
    for (uint64_t at = 0; at < count; ++at) {
      const uint16_t half = gguf_reference::f2h(draw(rng));
      const uint16_t twin = splash::test::floatToBf16(gguf_reference::h2f(half));
      rounded += splash::test::bf16ToFloat(twin) != gguf_reference::h2f(half);
      std::memcpy(tensor.data.data() + 2 * at, &half, 2);
      std::memcpy(bfloat16.back().data.data() + 2 * at, &twin, 2);
    }
    values += count;
  }
  splash::test::writeSyntheticShard(directory / "f16-scales" / "model.safetensors", float16);
  splash::test::writeSyntheticShard(directory / "bf16-scales" / "model.safetensors", bfloat16);
  // Each image written, and of each streamed projection whether the GPU
  // builds it from its planes as stored.
  const auto planned = [&](const std::string &name, bool stream) {
    const model::SafetensorsCheckpoint checkpoint(directory / name);
    std::pair<std::vector<std::vector<uint8_t>>, std::vector<bool>> result;
    for (const model::gguf::Image &image : model::safetensors::planImages(
             checkpoint, g, model::safetensors::NormStorage::Multipliers, {.streamExperts = stream})) {
      result.first.push_back(written(image));
      if (image.experts)
        for (const model::gguf::Repack &projection : image.experts->projections)
          result.second.push_back(model::storedPlanes(projection).has_value());
    }
    return result;
  };
  for (const bool stream : {false, true}) {
    const auto [ours, oursStored] = planned("f16-scales", stream);
    const auto [twin, twinStored] = planned("bf16-scales", stream);
    const std::string mode = stream ? " (experts streamed)" : "";
    check(rounded && !ours.empty() && ours == twin,
          "an MLX checkpoint of F16 scales and biases writes the images of its BF16 twin, " +
              std::to_string(rounded) + " of its " + std::to_string(values) + " values rounded" + mode);
    if (stream)
      check(!twinStored.empty() && oursStored == std::vector<bool>(twinStored.size(), false) &&
                twinStored == std::vector<bool>(twinStored.size(), true),
            "the GPU builds streamed experts from their planes as stored where their scales are BF16 alone");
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

NSDictionary *hy4Fixture(const std::filesystem::path &path) {
  NSData *data = [NSData dataWithContentsOfFile:@(path.c_str())];
  NSDictionary *fixture = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
  if (![fixture isKindOfClass:NSDictionary.class]) throw std::runtime_error("cannot read " + path.string());
  return fixture;
}

// Hy4-flash's hy_v4_flash mmproj, as AngelSlim publishes it
// (mmproj-Hy4-flash-bf16.gguf, the fixture's header) and
// dev/tools/hy4_mmproj_gguf.py writes it: every tensor planned into the
// tower, from its header alone; a missing tensor, an extra one or another
// projector refused.
void checkHy4Vision(const std::filesystem::path &directory) {
  const auto fixture = std::filesystem::path("dev/tests/fixtures/model-configs/hy4-flash");
  const auto root = directory / "hy4-vision";
  std::filesystem::create_directory(root);
  NSDictionary *metadata = hy4Fixture(fixture / "mmproj-metadata.json");
  NSDictionary *tensorTable = hy4Fixture(fixture / "mmproj-tensors.json");
  std::vector<test_gguf::Key> keys;
  for (NSString *name in metadata) {
    const std::string key = name.UTF8String;
    if (key.starts_with("general.sampling.")) continue;
    id value = metadata[name];
    if ([value isKindOfClass:NSString.class]) {
      keys.push_back(test_gguf::stringKey(key, [value UTF8String]));
    } else if ([value isKindOfClass:NSArray.class]) {
      std::vector<float> entries;
      for (NSNumber *entry in value) entries.push_back(entry.floatValue);
      keys.push_back(test_gguf::float32ArrayKey(key, entries));
    } else if (CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) {
      keys.push_back(test_gguf::boolKey(key, [value boolValue]));
    } else if (key.ends_with("epsilon")) {
      keys.push_back(test_gguf::float32Key(key, [value floatValue]));
    } else {
      keys.push_back(test_gguf::uint32Key(key, [value unsignedIntValue]));
    }
  }
  std::vector<Tensor> tensors;
  for (NSString *name in tensorTable) {
    NSArray *entry = tensorTable[name];
    const std::string_view type = [entry[0] UTF8String];
    const auto found = std::ranges::find_if(model::kGgmlTypes, [&](const auto &item) {
      return item.second.name == type;
    });
    if (found == model::kGgmlTypes.end()) throw std::runtime_error("unknown Hy4 mmproj tensor type");
    Tensor tensor{.name = name.UTF8String, .type = found->first};
    for (NSNumber *extent in entry[1]) tensor.dims.push_back(extent.unsignedLongLongValue);
    tensors.push_back(std::move(tensor));
  }
  check(tensors.size() == 441, "the Hy4 mmproj fixture lists its 441 tensors");
  // The tower's image plan bound to the mmproj's header alone.
  const auto plan = [&](const std::vector<test_gguf::Key> &k, const std::vector<Tensor> &t) {
    splash::test::writeFile(root / "mmproj.gguf", test_gguf::file(k, t));
    model::WeightSource source(root / "mmproj.gguf");
    model::WeightSource *const sources[] = {&source};
    model::vision::Plan bound = model::hy4VisionPlan(splash::ops::kHy4VisionLayout);
    model::bindHy4Mmproj(model::GgufFile(sources, model::SourceContents::Headers), splash::ops::kHy4VisionLayout,
                         bound);
    return bound;
  };
  const model::vision::Plan bound = plan(keys, tensors);
  check(std::ranges::all_of(bound.sections,
                            [](const model::vision::Section &s) {
                              return std::ranges::all_of(s.inputs,
                                                         [](const model::vision::Input &in) { return in.tensor.file; });
                            }),
        "Hy4's published mmproj header binds every tensor of the tower's image");
  auto missing = tensors;
  std::erase_if(missing, [](const Tensor &t) { return t.name == "v.image_newline"; });
  splash::test::rejects([&] { (void)plan(keys, missing); }, "v.image_newline", "Hy4 mmproj without its newline");
  auto extra = tensors;
  extra.push_back({.name = "v.post_ln.weight", .dims = {1152}, .type = extra.front().type});
  splash::test::rejects([&] { (void)plan(keys, extra); }, "v.post_ln.weight", "Hy4 mmproj with an unused tensor");
  auto other = keys;
  for (auto &key : other)
    if (key.name == "clip.projector_type") key = test_gguf::stringKey("clip.projector_type", "qwen3vl_merger");
  splash::test::rejects([&] { (void)plan(other, tensors); }, "architecture", "Hy4 tower from another projector");
}

void checkHy4(const std::filesystem::path &directory) {
  const auto fixture = std::filesystem::path("dev/tests/fixtures/model-configs/hy4-flash");
  const auto root = directory / "hy4";
  std::filesystem::create_directory(root);
  std::filesystem::copy_file(fixture / "config.json", root / "config.json");
  splash::test::writeFile(root / "model.json",
                          R"({"version":1,"model":"Hy4","target_format":"gguf","vision_format":"none"})");
  const auto descriptor = model::inspectModelRoot(root);
  const auto &layout = std::get<model::Hy4Layout>(descriptor.target);

  NSDictionary *metadata = hy4Fixture(fixture / "gguf-metadata.json");
  NSDictionary *tensorTable = hy4Fixture(fixture / "gguf-tensors.json");
  auto keys = test_gguf::splitKeys(0, 2, static_cast<int32_t>(tensorTable.count));
  keys.push_back(test_gguf::stringKey("general.architecture", model::Hy4Layout::ggufArchitecture));
  for (NSString *name in metadata) {
    const std::string key = name.UTF8String;
    if (!key.starts_with("hy_v4_flash.")) continue;
    id value = metadata[name];
    if ([value isKindOfClass:NSArray.class]) {
      if (key.ends_with("swiglu_clamp_exp")) {
        std::vector<float> entries;
        for (NSNumber *entry in value) entries.push_back(entry.floatValue);
        keys.push_back(test_gguf::float32ArrayKey(key, entries));
      } else {
        std::vector<uint64_t> entries;
        for (NSNumber *entry in value) entries.push_back(entry.unsignedLongLongValue);
        keys.push_back(test_gguf::uint64ArrayKey(key, entries));
      }
    } else {
      NSNumber *number = value;
      if (key.find(".freq_base") != std::string::npos || key.ends_with("epsilon") ||
          key.ends_with("magnitude") || key.ends_with("weights_scale"))
        keys.push_back(test_gguf::float32Key(key, number.floatValue));
      else
        keys.push_back(test_gguf::uint32Key(key, number.unsignedIntValue));
    }
  }
  std::vector<Tensor> trunk, table;
  for (NSString *name in tensorTable) {
    NSArray *entry = tensorTable[name];
    const std::string_view type = [entry[0] UTF8String];
    const auto found = std::ranges::find_if(model::kGgmlTypes, [&](const auto &item) {
      return item.second.name == type;
    });
    if (found == model::kGgmlTypes.end()) throw std::runtime_error("unknown Hy4 fixture tensor type");
    Tensor tensor{.name = name.UTF8String, .type = found->first};
    for (NSNumber *extent in entry[1]) tensor.dims.push_back(extent.unsignedLongLongValue);
    (tensor.name == "per_layer_token_embd.weight" ? table : trunk).push_back(std::move(tensor));
  }
  const std::vector<std::filesystem::path> paths{root / "hy4-00001-of-00002.gguf", root / "hy4-00002-of-00002.gguf"};
  const auto last = test_gguf::splitKeys(1, 2, static_cast<int32_t>(tensorTable.count));
  const auto planHeaders = [&](model::gguf::PlanOptions options = {}) {
    splash::test::writeFile(paths[0], test_gguf::file(keys, trunk));
    splash::test::writeFile(paths[1], test_gguf::file(last, table));
    const model::OpenGguf file(paths, model::SourceContents::Headers);
    const std::vector<model::gguf::Image> images =
        model::ggufTargetPlan(layout).images(file.file(), options);
    const auto engram = model::hy4EngramTable(file.file(), layout.hy4);
    check(engram.format == GGUF_ROW_F8_E4M3 && engram.table.rowBytes == 96 &&
              engram.table.rows == 660'006'416, "Hy4 preserves F8 Engram row dimensions");
    return images;
  };
  const auto images = planHeaders();
  check(images.size() == 44 && images[41].name == "layer-41.bin" && images[42].name == "head.bin" &&
            images[43].name == "embedding.bin",
        "Hy4 plans all trunk weights, omitting the MTP block and the SSD table");
  {
    const model::OpenGguf file(paths, model::SourceContents::Headers);
    const auto draft = model::planHy4MtpImages(file.file(), layout);
    check(draft.size() == 3 && draft.front().layer == layout.layers && draft.front().name == "mtp.bin" &&
              !draft.front().experts && draft.front().residentBytes >= 3'850'371'072 &&
              draft.front().residentBytes < 7'247'757'312 && model::hy4MtpHeads(file.file(), layout) == 32,
          "standalone Hy4 MTP plans the draft block and its BF16 experts as resident Q8_0");
  }
  // Table rows can share the trunk's part or occupy one of their own.
  Tensor mixedTable = table.front();
  mixedTable.type = kQuantFormats[GGUF_FMT_Q40].ggml_type;
  trunk.push_back(mixedTable);
  const Tensor other = trunk.front();
  trunk.erase(trunk.begin());
  splash::test::writeFile(paths[0], test_gguf::file(keys, trunk));
  splash::test::writeFile(paths[1], test_gguf::file(last, {other}));
  {
    const model::OpenGguf file(paths, model::SourceContents::Headers);
    const auto table = model::hy4EngramTable(file.file(), layout.hy4);
    check(table.format == GGUF_FMT_Q40 && table.table.rowBytes == 54 &&
              file.file().require("per_layer_token_embd.weight").file == 0,
          "Hy4 streams Q4_0 Engram from a part with other weights");
    check(model::ggufTargetPlan(layout).images(file.file(), {}).size() == 44,
          "Hy4 plans a table sharing a split with trunk weights");
  }
  trunk.pop_back();
  trunk.insert(trunk.begin(), other);

  const auto streamed = planHeaders({.streamExperts = true});
  check(!streamed.front().experts && streamed[1].experts &&
            streamed[1].experts->projections[0].columns == 1536,
        "Hy4 streams routed experts in latent width and holds a dense first layer");
  model::StreamedBlocks blocks;
  blocks.blocks = model::gguf::streamedExperts(std::span(streamed).subspan(1, 41));
  check(model::ExpertStore::minimumBytes(blocks, layout.moeBlockShape()) > 0,
        "Hy4 plans an expert store before its latent router is compiled");

  // AngelSlim's SPARK-4Bit-Fast stores the hyper-connection mixes as
  // llama.cpp's NVFP4: they decode to F32 as the model loads, as the F32 ones
  // copy as stored.
  {
    std::vector<std::pair<Tensor *, uint32_t>> mixes;
    for (Tensor &tensor : trunk)
      if (tensor.name.ends_with("hc_attn_fn.weight") || tensor.name.ends_with("hc_ffn_fn.weight") ||
          tensor.name == "output_hc_fn.weight")
        mixes.emplace_back(&tensor, std::exchange(tensor.type, model::ggml::kNVFP4));
    const auto decoded = planHeaders();
    const auto copyNamed = [&](const std::string &name) -> const model::gguf::Copy * {
      for (const model::gguf::Image &image : decoded)
        if (const auto *copy = copyOf(image, name)) return copy;
      return nullptr;
    };
    const model::gguf::Copy *mix = copyNamed("blk.3.hc_attn_fn.weight");
    const model::gguf::Copy *head = copyNamed("output_hc_fn.weight");
    check(mixes.size() == 2 * 42 + 1 && mix && head && mix->source.type == QUANT_NVFP4_TYPE &&
              mix->source.rows == 8 && mix->source.ggufNvfp4RowBytes == 12288 / 64 * 36 &&
              mix->conversion == model::gguf::Conversion::DequantizeToFloat32 && head->source.rows == 4 &&
              head->conversion == model::gguf::Conversion::DequantizeToFloat32,
          "Hy4 decodes NVFP4 hyper-connection mixes to F32 rows as they load");
    for (auto &[tensor, type] : mixes) tensor->type = type;
  }

  const auto output = std::ranges::find(trunk, "output.weight", &Tensor::name);
  if (output == trunk.end()) throw std::runtime_error("Hy4 fixture has no output projection");
  output->type = model::ggml::kF8_E4M3;
  splash::test::rejects([&] { (void)planHeaders(); }, "F8_E4M3", "Hy4 accepted F8 in the trunk");
}

// A streamed expert keeps the same input signs, output signs and row
// scales as its rows of the resident projection. Check every word against
// the source ordinals, including the boundary between successive experts.
void checkOqhMetadata(model::OqhSection part, bool down) {
  const auto &d = part.descriptor;
  constexpr uint32_t guard = 0xdeadbeef;
  part.signs = sizeof(uint32_t);
  part.scales = part.signs + d.plane1Bytes;
  std::vector<uint32_t> storage((part.scales + d.metaTotalBytes) / 4 + 1, guard);
  model::writeOqhMetadata(reinterpret_cast<uint8_t *>(storage.data()), part);
  splash::test::require(storage.front() == guard && storage.back() == guard, "oQh metadata overran its bounds");
  const auto *signs = storage.data() + 1, *scales = storage.data() + part.scales / 4;
  for (uint32_t expert = 0; expert < d.p1; ++expert) {
    const uint32_t first = expert * part.source->rows + part.first;
    for (uint32_t word = 0; word < d.inputSize / 32; ++word)
      splash::test::require(*signs++ == (down ? expert * d.inputSize / 32 : 0) + word, "oQh expert input sign");
    for (uint32_t word = 0; word < part.rows / 32; ++word)
      splash::test::require(*signs++ == first / 32 + word, "oQh expert output sign");
    for (uint32_t row = 0; row < part.rows; ++row)
      splash::test::require(std::bit_cast<float>(*scales++) == float(first + row + 1), "oQh expert row scale");
  }
}

void checkOqhStreaming(const std::filesystem::path &directory) {
  using model::ExpertStore;
  const auto [g, root, manifest] = splash::test::oqhTarget(directory);
  const auto plan = model::safetensorsTargetPlan(g);
  const auto shape = g.moeBlockShape();
  uint64_t lastScale = 0;
  for (auto contents : {model::SourceContents::Headers, model::SourceContents::Files}) {
    const model::SafetensorsCheckpoint checkpoint(root, contents, &manifest);
    const auto resident = plan.images(checkpoint, {}).images;
    const auto streamed = plan.images(checkpoint, {.streamExperts = true}).images;
    for (uint32_t layer = 0; layer < g.layers; ++layer) {
      const auto &full = resident.at(layer), &image = streamed.at(layer);
      splash::test::require(!full.experts && image.experts && image.bytes < full.bytes &&
                                image.residentBytes == full.bytes &&
                                model::gguf::imageFormats(full) == model::gguf::imageFormats(image),
                            "streaming changed the expert image identity or retained its routed sections");
    }
    const auto &layer = streamed[1];
    check(model::gguf::imageFormats(layer).find("oqh3/24") != std::string::npos &&
              resident[1].trellis.size() == layer.trellis.size() + 3 &&
              std::ranges::none_of(layer.trellis, [](const auto &p) { return p.source->experts > 1; }),
          "only routed oQh projections move to the store");
    model::StreamedBlocks mixed{.blocks = model::gguf::streamedExperts(std::span(streamed).first(g.layers))};
    const auto &mlx = mixed.blocks.at(0), &oqh = mixed.blocks.at(1);
    check(!mlx.trellis[0].source && !mlx.projections[0].sources.empty(), "a mixed layer keeps its MLX repack");
    uint64_t arenaBytes = 0, metadataBytes = 0;
    for (uint32_t z = 0; z < 3; ++z) {
      const auto &part = oqh.trellis[z];
      const bool down = z == 2;
      const uint32_t n = down ? 512 : 256, k = down ? 256 : 512, code = down ? TrellisT4 : TrellisT3;
      const auto &d = part.descriptor;
      splash::test::require(part.source && part.source == checkpoint.oqh(part.name) &&
                                part.source->code == code && part.source->experts == g.experts &&
                                part.first == (z == 1 ? n : 0) && part.rows == n &&
                                d.type == model::kOqhImageType && d.p0 == code && d.p1 == g.experts &&
                                d.outputSize == n * g.experts && d.inputSize == k &&
                                d.plane0Bytes == g.experts * n * k / 256 * code * 4 &&
                                d.plane1Bytes == g.experts * (n + k) / 8 && d.metaTotalBytes == g.experts * n * 4,
                            "incorrect streamed oQh source slice or plane extents");
      for (uint64_t bytes : {d.plane0Bytes, d.plane1Bytes, d.metaTotalBytes})
        arenaBytes += model::alignWeightOffset(bytes);
      metadataBytes += d.plane1Bytes + d.metaTotalBytes;
      if (checkpoint.holdsValues()) checkOqhMetadata(part, down);
    }
    const auto &scales = *oqh.trellis[1].source->rowScales;
    lastScale = scales.file->dataOffset() + scales.offset + scales.bytes - sizeof(float);
    // The image has three extra aligned descriptors. A store holds one
    // block of slots per distinct layout, even when two layers share one.
    check(resident[1].bytes - layer.bytes == arenaBytes + 3 * model::kWeightFileAlignment,
          "resident credit includes the three oQh descriptors");
    const auto arena = [&](const model::StreamedBlocks &blocks) {
      return ExpertStore::minimumBytes(blocks, shape) - ExpertStore::fixedBytes(blocks, shape);
    };
    check(arena({.blocks = {oqh}}) == arenaBytes && arena({.blocks = {oqh, oqh}}) == arenaBytes &&
              arena(mixed) == arena({.blocks = {mlx}}) + arenaBytes,
          "the oQh minimum holds nine aligned planes per distinct layout");

    const auto fixed = [&](const model::StreamedBlocks &blocks) { return ExpertStore::fixedBytes(blocks, shape); };
    // Signs and scales share the tail of the page-aligned staging buffer.
    const uint64_t growth = splash::alignUp(2 * metadataBytes) - splash::alignUp(metadataBytes);
    check(fixed({.blocks = {oqh, oqh}}) - fixed({.blocks = {oqh}}) ==
              growth + 2 * g.experts * sizeof(uint32_t),
          "each additional oQh block pays for its signs, scales and two slot tables");
    // The two Metal tables cross a page independently. Repeating an MLX
    // block grows the tables alone, with no per-block oQh metadata.
    model::StreamedBlocks tables;
    tables.blocks.resize(splash::kHostPageBytes / (g.experts * sizeof(uint32_t)), mlx);
    const uint64_t onePage = fixed(tables);
    tables.blocks.push_back(mlx);
    check(fixed(tables) == onePage + 2 * splash::kHostPageBytes,
          "each slot table must pay for its second page");

    const auto reject = [&](auto corrupt, const char *why = "streamed oQh experts") {
      model::StreamedBlocks bad{.blocks = {oqh}};
      corrupt(bad.blocks.front().trellis);
      splash::test::rejects([&] { static_cast<void>(ExpertStore::minimumBytes(bad, shape)); }, why,
                            "invalid streamed expert accepted by sizing");
    };
    reject([](auto &parts) { parts = {}; }, "streamed experts do not match the MoE shape");
    for (size_t i = 0; i < 3; ++i) reject([&](auto &parts) { parts[i].source = nullptr; });
    reject([](auto &parts) { ++parts[1].first; });
    reject([](auto &parts) { --parts[2].descriptor.plane1Bytes; });
  }

  // A bad scale at the very end of the last up slice must fail even
  // when no request has routed to that expert yet.
  {
    std::fstream file(root / "model.safetensors", std::ios::in | std::ios::out | std::ios::binary);
    const float zero = 0;
    file.seekp(lastScale).write(reinterpret_cast<const char *>(&zero), sizeof(zero));
    splash::test::require(bool(file), "could not corrupt the last expert scale");
  }
  const model::SafetensorsCheckpoint bad(root, model::SourceContents::Files, &manifest);
  const auto images = plan.images(bad, {.streamExperts = true}).images;
  splash::test::rejects([&] { checkOqhMetadata(images.at(1).experts.value().trellis[1], false); },
                        "invalid oQh row scale", "streamed zero expert scale accepted");
}

} // namespace

int main() {
  @autoreleasepool {
    const splash::test::TemporaryDirectory directory("splash-gguf-planner");
    guarded("planner on the dense target", [&] { checkDense(directory.path()); });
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
    guarded("planner on Hy4-flash", [&] { checkHy4(directory.path()); });
    guarded("planner on Hy4-flash's mmproj", [&] { checkHy4Vision(directory.path()); });
    guarded("planner on Muse Glimmer", [&] { checkMuseGlimmer(directory.path()); });
    guarded("planner on Muse Glimmer's checkpoints", [&] { checkMuseGlimmerCheckpoints(directory.path()); });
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
    guarded("Qwen4 GDN and PLE with different tap axes", [&] {
      checkQwen4Transformers(directory.path(), qwen4TransformersGeometry().pleHeadDimension, false, true);
    });
    guarded("PLE table formats", [&] { checkPleTableFormats(directory.path() / "table-formats"); });
    guarded("planner on a safetensors checkpoint's headers", [&] { checkSafetensorsHeaders(directory.path()); });
    guarded("planner on a fine-grained FP8 checkpoint", [&] { checkFineGrainedFp8(directory.path()); });
    guarded("streamed oQh expert layout", [&] { checkOqhStreaming(directory.path()); });
    guarded("planner on a checkpoint of F16 norms", [&] { checkSixteenBitNorms(directory.path()); });
    guarded("planner on a checkpoint's expert layouts", [&] { checkSafetensorsExpertLayouts(directory.path()); });
    guarded("planner on a checkpoint's F16 scales", [&] { checkSafetensorsFloat16Scales(directory.path()); });
    guarded("planner on a checkpoint's 16-bit tables", [&] { checkSafetensorsFloat16Tables(directory.path()); });
    guarded("planner on a checkpoint's F32 norms", [&] { checkSafetensorsFloat32Norms(directory.path()); });
    std::printf("%s (%d failures)\n", failures ? "GGUF planner tests FAILED" : "GGUF planner tests passed", failures);
    return failures ? 1 : 0;
  }
}

#include "diffusion/Checkpoint.hpp"

#include "Checked.hpp"
#include "ParallelFor.hpp"
#include "diffusion/StoredWeights.hpp"
#include "metal/CommandGraph.hpp"
#include "model/GgufFile.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"
#include "ops/Embedding.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::diffusion {
namespace {

using metal::MetalBuffer;
using model::SafetensorsCheckpoint;
using model::SourceTensor;
using Names = std::span<const std::pair<std::string_view, std::string_view>>;

// What stable-diffusion.cpp and ComfyUI's own checkpoints put before a denoiser's names.
constexpr std::string_view kPrefix = "model.diffusion_model.";
// The architectures of text encoders that llama.cpp names, and what the parts of its
// names stand for.
constexpr std::array<std::string_view, 2> kTextArchitectures{"qwen3", "qwen3vl"};
constexpr std::array<std::pair<std::string_view, std::string_view>, 13> kTextParts{{
    {"token_embd.", "model.embed_tokens."},
    {"output_norm.", "model.norm."},
    {"output.", "lm_head."},
    {"blk.", "model.layers."},
    {".attn_norm.", ".input_layernorm."},
    {".ffn_norm.", ".post_attention_layernorm."},
    {".attn_q_norm.", ".self_attn.q_norm."},
    {".attn_k_norm.", ".self_attn.k_norm."},
    {".attn_q.", ".self_attn.q_proj."},
    {".attn_k.", ".self_attn.k_proj."},
    {".attn_v.", ".self_attn.v_proj."},
    {".attn_output.", ".self_attn.o_proj."},
    {".ffn_", ".mlp."},
}};
// torchao's names of a weight's codes and scales, for Comfy-Org's.
constexpr std::array<std::pair<std::string_view, std::string_view>, 2> kTorchaoParts{
    {{"._weight_qdata", ".weight"}, {"._weight_scale", ".weight_scale"}}};

// A name with each of the parts that it has replaced.
std::string renamed(std::string name, Names parts) {
  for (const auto &[from, to] : parts) {
    const size_t at = name.find(from);
    if (at != std::string::npos && (at == 0 || from.front() == '.')) name.replace(at, from.size(), to);
  }
  return name;
}
// llama.cpp has the feed-forward's as ffn_gate, ffn_up and ffn_down.
std::string renamedText(std::string name) {
  name = renamed(std::move(name), kTextParts);
  if (const size_t mlp = name.find(".mlp."); mlp != std::string::npos)
    name.insert(name.find('.', mlp + 5), "_proj");
  return name;
}

// The sides of a tensor, the longest strides first. A tensor of more than GGUF takes
// has them in the metadata.
std::vector<uint64_t> shapeOf(const model::GgufFile &file, const model::GgufTensor &tensor) {
  if (const auto sides = file.numericArray("comfy.gguf.orig_shape." + tensor.name)) {
    std::vector<uint64_t> shape(sides->begin(), sides->end());
    uint64_t values = 1;
    for (const uint64_t side : shape)
      values = checkedMultiply<model::GgufError>(values, side, tensor.name + "'s shape");
    if (values == tensor.elements()) return shape;
    throw model::GgufError(tensor.name + " has other values than its shape");
  }
  return {tensor.dims.rbegin(), tensor.dims.rend()};
}

// Writes rows of a tensor in a format of metal/abi/QuantFormat.h as the GPU's gather
// of token rows gives them.
void decode(metal::MetalBackend &backend, const SourceTensor &tensor, std::span<const uint32_t> rows,
            std::span<float> values) {
  const uint32_t format = packedType(tensor).value();
  const uint64_t width = tensor.shape.back(), rowBytes = quant_stored_row_bytes(format, width);
  const auto count = static_cast<uint32_t>(rows.size());
  if (!rowBytes || values.size() != count * width || *std::ranges::max_element(rows) >= tensor.shape.front())
    throw model::WeightStoreError("no such rows of " + tensor.dtype + " values");
  const auto shared = [&](uint64_t bytes) {
    return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "rows to write out");
  };
  const MetalBuffer stored = shared(count * rowBytes), order = shared(rows.size_bytes()),
                    made = shared(values.size_bytes());
  // Rows that follow one another in the file are one read.
  struct Run final {
    uint32_t first = 0, rows = 0;  // of those asked for
  };
  const uint64_t most = std::max<uint64_t>(model::kLoadStepBytes / rowBytes, 1);
  std::vector<Run> runs;
  for (uint32_t row = 0; row < count; ++row) {
    if (runs.empty() || rows[row] != rows[row - 1] + 1 || runs.back().rows == most) runs.push_back({row, 0});
    ++runs.back().rows;
  }
  parallelFor(runs.size(), [&](size_t index, unsigned) {
    const auto &[first, length] = runs[index];
    tensor.read(rows[first] * rowBytes,
                {static_cast<uint8_t *>(stored.contents()) + first * rowBytes, length * rowBytes});
  });
  auto *const place = static_cast<uint32_t *>(order.contents());
  std::iota(place, place + count, 0u);
  metal::CommandGraph graph;
  ops::Embedding::add(graph, order, {count, static_cast<uint32_t>(width), ops::StoredRows(stored, format)}, made, count,
                      ops::FloatOutput::Float32);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  std::memcpy(values.data(), made.contents(), values.size_bytes());
}

std::shared_ptr<const SafetensorsCheckpoint> openGguf(metal::MetalBackend &backend,
                                                      const std::filesystem::path &path) {
  const auto opened = std::make_shared<const model::OpenGguf>(std::vector{path});
  const model::GgufFile &file = opened->file();
  const std::shared_ptr<const model::WeightSource> source(opened, &file.source());
  const bool prefixed = std::ranges::any_of(
      file.tensors(), [](const model::GgufTensor &tensor) { return tensor.name.starts_with(kPrefix); });
  const std::string architecture = file.metadata().architecture();
  const bool text = std::ranges::count(kTextArchitectures, architecture) && file.find("token_embd.weight");
  // Without its tower a Qwen3-VL looks like a Qwen3, whose rotations are others.
  if (architecture == "qwen3vl" && std::ranges::none_of(file.tensors(), [](const model::GgufTensor &tensor) {
        return tensor.name.find("visual.") != std::string::npos;
      }))
    throw model::GgufError(path.filename().string() + " has its vision tower in a file of its own. Take the "
                                                      "safetensors file, which has both");
  SafetensorsCheckpoint::Tensors tensors;
  for (const model::GgufTensor &tensor : file.tensors()) {
    if (prefixed && !tensor.name.starts_with(kPrefix)) continue;
    const std::string name = tensor.name.substr(prefixed ? kPrefix.size() : 0);
    tensors.insert_or_assign(text ? renamedText(name) : name,
                             SourceTensor{source.get(), model::ggmlTypeName(tensor.type),
                                          shapeOf(file, tensor), tensor.offset, tensor.bytes});
  }
  return std::make_shared<const SafetensorsCheckpoint>(
      std::move(tensors), std::vector{source},
      [&backend](const SourceTensor &tensor, std::span<const uint32_t> rows, std::span<float> values) {
        decode(backend, tensor, rows, values);
      });
}

// Whether a file is a GGUF, whatever its name.
bool isGguf(const std::filesystem::path &path) {
  std::array<char, 4> magic{};
  if (!std::filesystem::is_regular_file(path)) return false;
  std::ifstream(path, std::ios::binary).read(magic.data(), magic.size());
  return std::string_view(magic.data(), magic.size()) == "GGUF";
}

} // namespace

std::shared_ptr<const SafetensorsCheckpoint> openCheckpoint(metal::MetalBackend &backend,
                                                            const std::filesystem::path &path) {
  if (isGguf(path)) return openGguf(backend, path);
  const auto stored = std::make_shared<const SafetensorsCheckpoint>(path);
  const std::vector<std::string> names = stored->names("");
  if (std::ranges::none_of(names, [](const std::string &name) { return name.ends_with(kTorchaoParts[0].first); }))
    return stored;
  SafetensorsCheckpoint::Tensors tensors;
  for (const std::string &name : names)
    tensors.insert_or_assign(renamed(name, kTorchaoParts), stored->require(name));
  return std::make_shared<const SafetensorsCheckpoint>(
      std::move(tensors), std::vector<std::shared_ptr<const model::WeightSource>>{}, stored->decode(), stored);
}

} // namespace splash::diffusion

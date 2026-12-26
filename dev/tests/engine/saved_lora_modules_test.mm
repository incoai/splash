#include "TestFiles.hpp"
#include "metal/abi/Lora.h"
#include "model/ModelDescriptor.hpp"
#include "model/LoraAdapter.hpp"
#include "ops/Embedding.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/SavedLoraModules.hpp"
#include "model/WeightStore.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash;
namespace {
struct Tensor {
  std::string name, dtype;
  std::vector<uint64_t> shape;
  std::vector<uint8_t> data;
};
Tensor tensor(std::string name, std::string dtype, std::vector<float> values,
              std::vector<uint64_t> shape = {2, 3}) {
  Tensor result{std::move(name), std::move(dtype), std::move(shape), {}};
  for (float value : values) {
    if (result.dtype == "F32" || result.dtype == "I32") {
      const uint32_t bits = std::bit_cast<uint32_t>(value);
      for (unsigned i = 0; i < 4; ++i) result.data.push_back(uint8_t(bits >> (8 * i)));
    } else {
      const uint16_t bits = result.dtype == "BF16" ? uint16_t(std::bit_cast<uint32_t>(value) >> 16)
                                                     : std::bit_cast<uint16_t>(static_cast<_Float16>(value));
      result.data.push_back(uint8_t(bits));
      result.data.push_back(uint8_t(bits >> 8));
    }
  }
  return result;
}
void checkpoint(const std::filesystem::path &directory, const std::vector<Tensor> &tensors) {
  std::filesystem::create_directories(directory);
  std::ostringstream json;
  json << "{";
  uint64_t offset = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto &t = tensors[i];
    json << (i ? "," : "") << '"' << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
    for (size_t d = 0; d < t.shape.size(); ++d) json << (d ? "," : "") << t.shape[d];
    json << "],\"data_offsets\":[" << offset << ',' << offset + t.data.size() << "]}";
    offset += t.data.size();
  }
  json << '}';
  std::string header = json.str();
  while (header.size() % 8) header.push_back(' ');
  std::ofstream out(directory / "adapter_model.safetensors", std::ios::binary);
  const uint64_t length = header.size();
  out.write(reinterpret_cast<const char *>(&length), 8);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const auto &t : tensors) out.write(reinterpret_cast<const char *>(t.data.data()), t.data.size());
  if (!out) throw std::runtime_error("writing checkpoint fixture failed");
}
void require(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}
template<class F> void rejects(F f) {
  try { f(); } catch (const model::WeightStoreError &) { return; }
  throw std::runtime_error("expected saved module rejection");
}
float bf16(uint16_t value) { return std::bit_cast<float>(uint32_t(value) << 16); }
} // namespace

int main(int argc, char **argv) {
  if (argc != 2) { std::cerr << "usage: saved-lora-modules METALLIB\n"; return 2; }
  try {
    test::TemporaryDirectory temp("saved-lora-modules");
    metal::MetalBackend backend(argv[1]);
    const std::vector<float> headValues{1, -2, 3, 4, -5, 6};
    const std::vector<float> embedValues{7, -8, 9, 10, -11, 12};
    const std::string headName = "base_model.model.lm_head.modules_to_save.default.weight";
    const std::string embedName = "base_model.model.model.embed_tokens.weight";
    const auto path = temp.path() / "saved";
    checkpoint(path, {tensor(headName, "F16", headValues), tensor(embedName, "F32", embedValues)});
    model::SafetensorsCheckpoint saved(path);
    const std::vector<std::string> selectors{"lm_head", "model.embed_tokens"};
    const auto plan = model::planSavedLoraModules(saved, selectors, 3, 2);
    require(plan.claimedTensorNames().contains(headName) && plan.claimedTensorNames().contains(embedName),
            "replacement tensors were not claimed");
    const auto prepared = plan.prepare(backend);
    require(prepared.head && prepared.embedding, "replacement missing");
    const auto &head = prepared.head->blocks().segments.front();
    require(head.formatId == ops::QuantizedSegment::kFloat32 && head.outputSize == 2 && head.inputSize == 3 &&
                prepared.head->destination == ops::FloatOutput::Float32,
            "incorrect F16 head layout");
    const auto *headRows = static_cast<const float *>(head.plane0.contents());
    const auto *embedRows = static_cast<const float *>(prepared.embedding->plane0.contents());
    for (size_t i = 0; i < headValues.size(); ++i) {
      require(headRows[i] == headValues[i], "F16 head values changed");
      require(embedRows[i] == embedValues[i], "F32 embedding values changed");
    }
    rejects([&] { (void)model::planSavedLoraModules(saved, {}, 3, 2); }); // wrapper requires selection
    rejects([&] { (void)model::planSavedLoraModules(saved, selectors, 4, 2); });
    rejects([&] { (void)model::planSavedLoraModules(saved, std::vector<std::string>{"q_proj"}, 3, 2); });
    rejects([&] { (void)model::planSavedLoraModules(saved, std::vector<std::string>{"lm_head", "model.lm_head"}, 3, 2); });

    const auto plainPath = temp.path() / "plain";
    checkpoint(plainPath, {tensor("model.embed_tokens.weight", "BF16", embedValues)});
    model::SafetensorsCheckpoint plain(plainPath);
    const auto noSelection = model::planSavedLoraModules(plain, {}, 3, 2);
    require(noSelection.claimedTensorNames().empty() && !noSelection.bytes(), "ordinary base tensor was claimed");
    const auto onlyEmbedding = model::planSavedLoraModules(plain, std::vector<std::string>{"embed_tokens"}, 3, 2)
                                   .prepare(backend);
    const auto *nativeRows = static_cast<const uint16_t *>(onlyEmbedding.embedding->plane0.contents());
    for (size_t i = 0; i < embedValues.size(); ++i) require(bf16(nativeRows[i]) == embedValues[i], "BF16 changed");
    rejects([&] { (void)model::planSavedLoraModules(plain, std::vector<std::string>{"lm_head"}, 3, 2); });

    const auto factorPath = temp.path() / "factors";
    const std::string factorPrefix = "base_model.model.model.embed_tokens.lora_embedding_";
    const auto a = tensor(factorPrefix + "A", "F32", {1, 2, 3, 4}, {2, 2});
    const auto b = tensor(factorPrefix + "B.weight", "F16", {1, 2, 3, 4, 5, 6}, {3, 2});
    checkpoint(factorPath, {a, b, tensor(headName, "BF16", headValues)});
    model::SafetensorsCheckpoint factors(factorPath);
    model::LoraAdapterLayout layout(1, 1.0f);
    layout.rankPattern["embed_tokens"] = 2;
    layout.alphaPattern["embed_tokens"] = 4;
    layout.targetModulesKind = model::LoraAdapterLayout::TargetModules::List;
    layout.targetModules = {"q_proj"};
    rejects([&] { (void)model::planSavedLoraModules(
        factors, std::vector<std::string>{"lm_head"}, 3, 2, &layout); });
    layout.targetModulesKind = model::LoraAdapterLayout::TargetModules::AllLinear;
    rejects([&] { (void)model::planSavedLoraModules(
        factors, std::vector<std::string>{"lm_head"}, 3, 2, &layout); });
    layout.targetModulesKind = model::LoraAdapterLayout::TargetModules::List;
    layout.targetModules = {"embed_tokens"};
    const auto factorPlan = model::planSavedLoraModules(
        factors, std::vector<std::string>{"lm_head"}, 3, 2, &layout);
    require(factorPlan.claimedTensorNames().contains(a.name) && factorPlan.claimedTensorNames().contains(b.name),
            "embedding factors were not claimed");
    const auto factorPrepared = factorPlan.prepare(backend);
    require(factorPrepared.head && factorPrepared.embeddingLora, "head and embedding factors cannot coexist");
    const auto &embeddingLora = *factorPrepared.embeddingLora;
    require(embeddingLora.rank == 2, "embedding rank pattern was ignored");
    const auto *tokenRows = static_cast<const uint16_t *>(embeddingLora.tokenRows.contents());
    const auto *hiddenColumns = static_cast<const uint16_t *>(embeddingLora.hiddenColumns.contents());
    const float expectedA[]{1, 3, 2, 4};
    for (size_t i = 0; i < 4; ++i) require(bf16(tokenRows[i]) == expectedA[i], "embedding A not transposed");
    for (size_t i = 0; i < 6; ++i) require(bf16(hiddenColumns[i]) == float(2 * (i + 1)), "embedding B scale incorrect");
    rejects([&] { (void)model::planSavedLoraModules(factors, std::vector<std::string>{"lm_head"}, 3, 2); });
    rejects([&] { (void)model::planSavedLoraModules(factors, std::vector<std::string>{"lm_head"}, 3, 3, &layout); });

    const auto conflictPath = temp.path() / "conflict";
    checkpoint(conflictPath, {a, b, tensor(embedName, "BF16", embedValues)});
    model::SafetensorsCheckpoint conflict(conflictPath);
    rejects([&] { (void)model::planSavedLoraModules(
        conflict, std::vector<std::string>{"embed_tokens"}, 3, 2, &layout); });
    const auto incompletePath = temp.path() / "incomplete";
    checkpoint(incompletePath, {a});
    model::SafetensorsCheckpoint incomplete(incompletePath);
    rejects([&] { (void)model::planSavedLoraModules(incomplete, {}, 3, 2, &layout); });

    const auto badPath = temp.path() / "bad";
    checkpoint(badPath, {tensor("lm_head.weight", "I32", headValues)});
    model::SafetensorsCheckpoint bad(badPath);
    rejects([&] { (void)model::planSavedLoraModules(bad, std::vector<std::string>{"lm_head"}, 3, 2); });
    layout.useDora = true;
    rejects([&] { (void)model::planSavedLoraModules(factors, std::vector<std::string>{"lm_head"}, 3, 2, &layout); });

    const std::string magnitudeName = "base_model.model.model.embed_tokens.lora_magnitude_vector.weight";
    const auto doraPath = temp.path() / "embedding-dora";
    checkpoint(doraPath, {a, b, tensor(magnitudeName, "F32", {1, 1, 1}, {3})});
    model::SafetensorsCheckpoint doraCheckpoint(doraPath);
    const auto doraPlan = model::planSavedLoraModules(doraCheckpoint, {}, 3, 2, &layout);
    require(doraPlan.claimedTensorNames().contains(magnitudeName), "embedding DoRA magnitude not claimed");
    const auto allocate = [&](uint64_t size, const char *label) {
      return backend.allocateBuffer(size, metal::BufferStorage::Shared, label);
    };
    model::LoraAdapterLayout extension(1, 1);
    extension.firstAddedToken = 1;
    extension.addedTokens = {"blueberry"};
    const auto extended = model::planSavedLoraModules(saved, selectors, 3, 4, &extension).prepare(backend);
    const auto *padded = static_cast<const float *>(extended.head->blocks().segments[0].plane0.contents());
    require(padded[5] == headValues.back() && padded[6] == 0 &&
            static_cast<const float *>(extended.embedding->plane0.contents())[5] == embedValues.back(),
            "new token weights lost at the logical vocabulary boundary");
    rejects([&] { (void)model::planSavedLoraModules(plain, {}, 3, 4, &extension); });
    rejects([&] { (void)model::planSavedLoraModules(saved, selectors, 3, 1, &extension); });
    auto packedLogits = allocate(16, "packed saved head");
    auto baseLogits = allocate(16, "packed base head");
    auto logits = allocate(32, "two owners");
    auto index = allocate(4, "second row");
    *static_cast<uint32_t *>(index.contents()) = 1;
    auto *scores = static_cast<float *>(logits.contents());
    auto *baseScores = static_cast<float *>(baseLogits.contents());
    std::fill_n(baseScores, 4, 5.0f);
    auto *packedScores = static_cast<float *>(packedLogits.contents());
    std::fill_n(packedScores, 4, 42.0f);
    baseScores[0] = -INFINITY;
    packedScores[0] = -INFINITY;
    metal::CommandGraph finish;
    finish.add("lora_scatter_f32_rows", {baseLogits, logits, index},
               LoraHeadScatterParams{{1, 4, 0, 2, 0}, 4, 20.0f}, {1, 1, 1}, {256, 1, 1});
    finish.add("lora_scatter_f32_rows", {packedLogits, logits, index},
               LoraHeadScatterParams{{1, 4, 0, 2, 1}, 2, 20.0f}, {1, 1, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(finish.command()).wait());
    require(scores[0] == -20.0f && scores[4] == -20.0f,
            "Muse softcap did not finish valid negative infinity");
    for (uint32_t t = 1; t < 4; ++t)
      require(std::fabs(scores[t] - 20.0f * std::tanh(5.0f / 20.0f)) < 1e-5f,
              "Muse softcap changed the other owner's valid scores");
    require(std::fabs(scores[5] - 20.0f * std::tanh(42.0f / 20.0f)) < 1e-5f,
            "Muse softcap changed the saved owner's valid scores");
    require(scores[6] == -INFINITY && scores[7] == -INFINITY,
            "Muse softcap made saved owner's invalid tokens selectable");
    metal::CommandGraph plainScatter;
    plainScatter.add("lora_scatter_f32_rows", {packedLogits, logits, index},
                     LoraHeadScatterParams{{1, 4, 0, 2, 1}, 2, 0.0f}, {1, 1, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(plainScatter.command()).wait());
    require(scores[4] == -INFINITY && scores[5] == 42.0f && scores[6] == -INFINITY &&
            scores[0] == -20.0f, "unsoftcapped scatter changed logits or another owner");
    auto table = allocate(12, "test embedding table");
    const uint16_t baseRows[]{0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0};
    std::memcpy(table.contents(), baseRows, sizeof(baseRows));
    const ops::EmbeddingWeights base(2, 3, ops::StoredRows(table, GGUF_FMT_BF16));
    const model::LoraPackingDevice device{allocate, [&](metal::CommandGraph graph) {
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    }};
    const auto doraPrepared = doraPlan.prepare(device, &base);
    const auto &dora = *doraPrepared.embeddingLora;
    const auto *ratio = static_cast<const float *>(dora.magnitudes.contents());
    const float firstRow[]{15, 32, 49}, secondRow[]{24, 49, 74};
    for (size_t i = 0; i < 3; ++i)
      require(std::fabs(ratio[i] - 1 / std::hypot(firstRow[i], secondRow[i])) < 0.0001f,
              "embedding DoRA did not normalize across vocabulary");

    const auto tokenPath = temp.path() / "trainable-tokens";
    const std::string tokenName = "base_model.model.model.embed_tokens.token_adapter.trainable_tokens_delta";
    checkpoint(tokenPath, {tensor(tokenName, "F32", {9, 8, 7}, {1, 3})});
    model::SafetensorsCheckpoint tokenCheckpoint(tokenPath);
    model::LoraAdapterLayout tokenLayout(1, 1);
    tokenLayout.trainableTokens = {1};
    const auto tokenPlan = model::planSavedLoraModules(tokenCheckpoint, {}, 3, 2, &tokenLayout);
    require(tokenPlan.claimedTensorNames().contains(tokenName), "trainable rows not claimed");
    const auto tokenPrepared = tokenPlan.prepare(backend);
    require(tokenPrepared.embeddingTokens.has_value(), "trainable rows not packed");
    auto ids = allocate(16, "test token ids");
    const uint32_t idsData[]{1, 1, 0, 1};
    std::memcpy(ids.contents(), idsData, sizeof(idsData));
    auto owners = allocate(8, "test owner indices");
    const uint32_t ownerData[]{101, 103};
    std::memcpy(owners.contents(), ownerData, sizeof(ownerData));
    auto output = allocate(24, "test embedding output");
    metal::CommandGraph graph;
    ops::Embedding::add(graph, ids, base, output, 4);
    const auto &tokens = *tokenPrepared.embeddingTokens;
    ops::Embedding::addTokenRowsOwned(graph, ids, tokens.tokenIds, tokens.rows, output, 4, 3, tokens.count,
                                      2, 0, owners, 100, ops::FloatOutput::BFloat16, tokens.formatId);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const auto *actual = static_cast<const uint16_t *>(output.contents());
    const float expected[]{4,5,6, 9,8,7, 1,2,3, 9,8,7};
    for (size_t i = 0; i < 12; ++i) require(bf16(actual[i]) == expected[i], "owner token replacement incorrect");
    metal::CommandGraph doraGraph;
    ops::Embedding::add(doraGraph, ids, base, output, 4);
    ops::Embedding::addLoraOwned(doraGraph, ids, dora.tokenRows, dora.hiddenColumns, dora.magnitudes, output,
                                 4, 2, 3, dora.rank, 2, 0, owners, 100);
    static_cast<void>(backend.submitCommandAsync(doraGraph.command()).wait());
    for (size_t i = 0; i < 3; ++i) {
      require(bf16(actual[i]) == float(i + 4), "DoRA changed an unowned row");
      require(std::fabs(bf16(actual[3 + i]) - secondRow[i] * ratio[i]) < 0.01f,
              "owner-selected embedding DoRA output incorrect");
      require(bf16(actual[6 + i]) == float(i + 1), "DoRA changed an unowned token");
      require(std::fabs(bf16(actual[9 + i]) - secondRow[i] * ratio[i]) < 0.01f,
              "indexed embedding DoRA output incorrect");
    }
    const auto combinedPath = temp.path() / "embedding-dora-and-tokens";
    checkpoint(combinedPath, {a, b, tensor(magnitudeName, "F32", {1, 1, 1}, {3}),
                               tensor(tokenName, "F32", {9, 8, 7}, {1, 3})});
    model::SafetensorsCheckpoint combinedCheckpoint(combinedPath);
    layout.trainableTokens = {1};
    const auto combined = model::planSavedLoraModules(combinedCheckpoint, {}, 3, 2, &layout).prepare(device, &base);
    const auto &combinedLora = *combined.embeddingLora;
    const auto &combinedTokens = *combined.embeddingTokens;
    const auto *combinedRatio = static_cast<const float *>(combinedLora.magnitudes.contents());
    const float replacedRow[]{29, 52, 75};
    for (size_t i = 0; i < 3; ++i)
      require(std::fabs(combinedRatio[i] - 1 / std::hypot(firstRow[i], replacedRow[i])) < 0.0001f,
              "embedding DoRA norm omitted trainable token replacement");
    metal::CommandGraph combinedGraph;
    ops::Embedding::add(combinedGraph, ids, base, output, 4);
    ops::Embedding::addTokenRowsOwned(combinedGraph, ids, combinedTokens.tokenIds, combinedTokens.rows, output,
                                      4, 3, combinedTokens.count, 2, 0, owners, 100,
                                      ops::FloatOutput::BFloat16, combinedTokens.formatId);
    ops::Embedding::addLoraOwned(combinedGraph, ids, combinedLora.tokenRows, combinedLora.hiddenColumns,
                                 combinedLora.magnitudes, output, 4, 2, 3, combinedLora.rank, 2, 0, owners, 100);
    static_cast<void>(backend.submitCommandAsync(combinedGraph.command()).wait());
    for (size_t i = 0; i < 3; ++i)
      require(std::fabs(bf16(actual[3 + i]) - replacedRow[i] * combinedRatio[i]) < 0.01f,
              "combined embedding DoRA and token replacement incorrect");
    // Muse keeps its residual stream in FP32. Exercise each request-owned
    // embedding path together, with distinct owners and sums between BF16
    // representable numbers so an accidental BF16 output is observable.
    const uint16_t preciseBits[]{0x3f81, 0x4001, 0x4041, 0x4081, 0x40a1, 0x40c1};
    const float preciseRows[]{bf16(preciseBits[0]), bf16(preciseBits[1]), bf16(preciseBits[2]),
                              bf16(preciseBits[3]), bf16(preciseBits[4]), bf16(preciseBits[5])};
    auto preciseTable = allocate(sizeof(preciseBits), "precise embedding table");
    std::memcpy(preciseTable.contents(), preciseBits, sizeof(preciseBits));
    const ops::EmbeddingWeights preciseBase(2, 3, ops::StoredRows(preciseTable, GGUF_FMT_BF16));
    const ops::EmbeddingWeights savedTable(2, 3, ops::StoredRows(prepared.embedding->plane0, prepared.embedding->formatId));
    auto floatOutput = allocate(13 * sizeof(float), "fp32 owner output and guard");
    auto *floats = static_cast<float *>(floatOutput.contents());
    floats[12] = 12345.0f;
    auto firstOwner = allocate(sizeof(uint32_t), "saved owner");
    auto lastOwner = allocate(sizeof(uint32_t), "token owner");
    auto loraOwners = allocate(2 * sizeof(uint32_t), "embedding lora owners");
    *static_cast<uint32_t *>(firstOwner.contents()) = 101;
    *static_cast<uint32_t *>(lastOwner.contents()) = 103;
    const uint32_t loraIndices[]{100, 102};
    std::memcpy(loraOwners.contents(), loraIndices, sizeof(loraIndices));
    metal::CommandGraph floatGraph;
    ops::Embedding::add(floatGraph, ids, preciseBase, floatOutput, 4, ops::FloatOutput::Float32);
    ops::Embedding::addOwned(floatGraph, ids, savedTable, floatOutput, 4, 1, 0, firstOwner, 100,
                             ops::FloatOutput::Float32);
    ops::Embedding::addTokenRowsOwned(floatGraph, ids, tokens.tokenIds, tokens.rows, floatOutput, 4, 3,
                                      tokens.count, 1, 0, lastOwner, 100, ops::FloatOutput::Float32, tokens.formatId);
    ops::Embedding::addLoraOwned(floatGraph, ids, embeddingLora.tokenRows, embeddingLora.hiddenColumns, {},
                                 floatOutput, 4, 2, 3, embeddingLora.rank, 2, 0, loraOwners, 100,
                                 ops::FloatOutput::Float32);
    static_cast<void>(backend.submitCommandAsync(floatGraph.command()).wait());
    const float expectedFloat[]{preciseRows[3] + 20, preciseRows[4] + 44, preciseRows[5] + 68,
                                10, -11, 12,
                                preciseRows[0] + 14, preciseRows[1] + 30, preciseRows[2] + 46,
                                9, 8, 7};
    for (size_t i = 0; i < 12; ++i)
      require(floats[i] == expectedFloat[i], "FP32 embedding owner update or precision incorrect");
    require(floats[12] == 12345.0f, "FP32 embedding update wrote past output");

    // DoRA writes its normalized result into FP32 without BF16 rounding.
    const auto preciseDora = doraPlan.prepare(device, &preciseBase);
    const auto &preciseUpdate = *preciseDora.embeddingLora;
    const auto *preciseRatio = static_cast<const float *>(preciseUpdate.magnitudes.contents());
    for (size_t i = 0; i < 3; ++i) {
      const float delta0[] = {14, 30, 46}, delta1[] = {20, 44, 68};
      const float expectedRatio = 1.0f / std::hypot(preciseRows[i] + delta0[i], preciseRows[3 + i] + delta1[i]);
      require(std::fabs(preciseRatio[i] - expectedRatio) < 1e-7f, "FP32 embedding DoRA norm lost precision");
    }
    metal::CommandGraph floatDoraGraph;
    ops::Embedding::add(floatDoraGraph, ids, preciseBase, floatOutput, 4, ops::FloatOutput::Float32);
    ops::Embedding::addLoraOwned(floatDoraGraph, ids, preciseUpdate.tokenRows, preciseUpdate.hiddenColumns,
                                 preciseUpdate.magnitudes, floatOutput, 4, 2, 3, preciseUpdate.rank,
                                 2, 0, owners, 100, ops::FloatOutput::Float32);
    static_cast<void>(backend.submitCommandAsync(floatDoraGraph.command()).wait());
    for (size_t i = 0; i < 3; ++i) {
      const float delta1[] = {20, 44, 68};
      require(floats[i] == preciseRows[3 + i] && floats[6 + i] == preciseRows[i],
              "FP32 DoRA changed another owner's rows");
      require(std::fabs(floats[3 + i] - (preciseRows[3 + i] + delta1[i]) * preciseRatio[i]) < 1e-6f &&
              std::fabs(floats[9 + i] - (preciseRows[3 + i] + delta1[i]) * preciseRatio[i]) < 1e-6f,
              "FP32 embedding DoRA output incorrect");
    }
    require(floats[12] == 12345.0f, "FP32 embedding DoRA wrote past output");
    // F16 stored rows expose values between BF16 numbers. Norm preparation
    // must gather them into FP32 scratch before applying the LoRA factors,
    // both with and without a trainable-token replacement.
    const float halfValues[]{1.00390625f, 2.0078125f, 3.0078125f,
                             4.015625f, 5.015625f, 6.015625f};
    uint16_t halfBits[6];
    for (size_t i = 0; i < 6; ++i) halfBits[i] = std::bit_cast<uint16_t>(static_cast<_Float16>(halfValues[i]));
    auto halfTable = allocate(sizeof(halfBits), "f16 norm base");
    std::memcpy(halfTable.contents(), halfBits, sizeof(halfBits));
    const ops::EmbeddingWeights halfBase(2, 3, ops::StoredRows(halfTable, GGUF_FMT_F16));
    auto normIds = allocate(2 * sizeof(uint32_t), "norm token ids");
    const uint32_t normIdValues[]{0, 1};
    std::memcpy(normIds.contents(), normIdValues, sizeof(normIdValues));
    auto normScratch = allocate(7 * sizeof(float), "fp32 norm scratch and guard");
    auto normPartials = allocate(4 * sizeof(float), "norm partials and guard");
    auto normRatios = allocate(4 * sizeof(float), "norm ratios and guard");
    for (const bool replace : {false, true}) {
      auto *scratchValues = static_cast<float *>(normScratch.contents());
      auto *partialValues = static_cast<float *>(normPartials.contents());
      auto *ratioValues = static_cast<float *>(normRatios.contents());
      scratchValues[6] = partialValues[3] = ratioValues[3] = 12345.0f;
      std::fill_n(ratioValues, 3, 1.0f);
      metal::CommandGraph normGraph;
      ops::Embedding::addDoraNorm(normGraph, halfBase, dora.tokenRows, dora.hiddenColumns, normRatios,
                                  normIds, normScratch, normPartials, dora.rank,
                                  replace ? tokens.tokenIds : metal::MetalBuffer{},
                                  replace ? tokens.rows : metal::MetalBuffer{}, replace ? tokens.count : 0,
                                  ops::FloatOutput::Float32, tokens.formatId);
      static_cast<void>(backend.submitCommandAsync(normGraph.command()).wait());
      const float delta0[]{14, 30, 46}, delta1[]{20, 44, 68}, replacement[]{9, 8, 7};
      for (size_t i = 0; i < 3; ++i) {
        const float second = replace ? replacement[i] : halfValues[3 + i];
        const float expectedRatio = 1.0f / std::hypot(halfValues[i] + delta0[i], second + delta1[i]);
        require(std::fabs(ratioValues[i] - expectedRatio) < 3e-8f,
                "FP32 DoRA norm rounded stored rows or ignored token replacement");
        require(scratchValues[i] == halfValues[i] && scratchValues[3 + i] == second,
                "FP32 DoRA scratch lost gathered or replaced rows");
      }
      require(scratchValues[6] == 12345.0f && partialValues[3] == 12345.0f && ratioValues[3] == 12345.0f,
              "FP32 DoRA norm wrote past its buffers");
    }
    // Both replacement forms must retain the source precision through packing and gathering.
    for (const std::string dtype : {"F16", "F32"}) {
      const float adjacent = dtype == "F16" ? 1.0f + 0x1p-10f : 1.0f + 0x1p-20f;
      const auto precisionPath = temp.path() / ("precision-" + dtype);
      checkpoint(precisionPath, {tensor(embedName, dtype, {1, adjacent, 2, 1, adjacent, 2}),
                                 tensor(tokenName, dtype, {1, adjacent, 2}, {1, 3})});
      model::SafetensorsCheckpoint precisionCheckpoint(precisionPath);
      model::LoraAdapterLayout precisionLayout(1, 1);
      precisionLayout.trainableTokens = {1};
      const auto precisionPlan = model::planSavedLoraModules(precisionCheckpoint,
          std::vector<std::string>{"embed_tokens"}, 3, 2, &precisionLayout);
      const auto precision = precisionPlan.prepare(backend);
      const uint32_t format = ops::QuantizedSegment::kFloat32;
      require(precision.embedding && precision.embedding->formatId == format && precision.embeddingTokens &&
              precision.embeddingTokens->formatId == format, "saved embedding source format lost");
      require(precision.embedding->plane0.sizeBytes() == 6 * sizeof(float) &&
              precision.embeddingTokens->rows.sizeBytes() == 3 * sizeof(float),
              "saved embedding source accounting incorrect");
      const ops::EmbeddingWeights replacementTable(2, 3,
          ops::StoredRows(precision.embedding->plane0, precision.embedding->formatId));
      metal::CommandGraph precisionGraph;
      ops::Embedding::add(precisionGraph, ids, base, floatOutput, 4, ops::FloatOutput::Float32);
      ops::Embedding::addOwned(precisionGraph, ids, replacementTable, floatOutput, 4, 1, 0, firstOwner, 100,
                               ops::FloatOutput::Float32);
      const auto &preciseTokens = *precision.embeddingTokens;
      ops::Embedding::addTokenRowsOwned(precisionGraph, ids, preciseTokens.tokenIds, preciseTokens.rows, floatOutput,
                                       4, 3, preciseTokens.count, 1, 0, lastOwner, 100,
                                       ops::FloatOutput::Float32, preciseTokens.formatId);
      static_cast<void>(backend.submitCommandAsync(precisionGraph.command()).wait());
      require(floats[3] == 1 && floats[4] == adjacent && floats[9] == 1 && floats[10] == adjacent,
              "saved or trainable embedding rows lost source precision");
      require(floats[0] == 4 && floats[6] == 1, "saved embedding changed another owner");
    }
    // Exercise first/last hits, misses, invalid owner slots and strided columns
    // in both contiguous and indexed row selections.
    for (uint32_t width : {3u, 513u}) {
      const uint32_t inputValues[]{7, 8, 42, 99, UINT32_MAX};
      const uint32_t selectedValues[]{7, 99, 42};
      const uint32_t ownerValues[]{101, 102, 103, 104, 99, 105};
      auto input = allocate(sizeof(inputValues), "token row inputs");
      auto selected = allocate(sizeof(selectedValues), "selected token ids");
      auto selection = allocate(sizeof(ownerValues), "token row owners");
      std::memcpy(input.contents(), inputValues, sizeof(inputValues));
      std::memcpy(selected.contents(), selectedValues, sizeof(selectedValues));
      std::memcpy(selection.contents(), ownerValues, sizeof(ownerValues));
      for (uint32_t format : {uint32_t(GGUF_FMT_BF16), uint32_t(GGUF_FMT_F16),
                              uint32_t(ops::QuantizedSegment::kFloat32)}) {
        const bool sourceFloat = format == ops::QuantizedSegment::kFloat32;
        auto replacements = allocate(uint64_t(3) * width * (sourceFloat ? 4 : 2), "token row replacements");
        for (uint32_t r = 0; r < 3; ++r) {
          for (uint32_t col = 0; col < width; ++col) {
            const float value = float(10 * (r + 1) + col % 4) + (sourceFloat ? 0x1p-10f : 0.0f);
            const size_t offset = size_t(r) * width + col;
            if (sourceFloat) static_cast<float *>(replacements.contents())[offset] = value;
            else if (format == GGUF_FMT_F16)
              static_cast<uint16_t *>(replacements.contents())[offset] =
                  std::bit_cast<uint16_t>(static_cast<_Float16>(value));
            else static_cast<uint16_t *>(replacements.contents())[offset] = uint16_t(std::bit_cast<uint32_t>(value) >> 16);
          }
        }
        for (auto element : {ops::FloatOutput::BFloat16, ops::FloatOutput::Float32}) {
          const bool outputFloat = element == ops::FloatOutput::Float32;
          auto result = allocate((uint64_t(5) * width + 1) * (outputFloat ? 4 : 2), "token row result");
          for (bool indexed : {false, true}) {
            if (outputFloat) std::fill_n(static_cast<float *>(result.contents()), 5 * width + 1, -1.0f);
            else std::fill_n(static_cast<uint16_t *>(result.contents()), 5 * width + 1, uint16_t(0xbf80));
            metal::CommandGraph tokenGraph;
            ops::Embedding::addTokenRowsOwned(tokenGraph, input, selected, replacements, result, 5, width, 3,
                                              indexed ? 6 : 5, 0, indexed ? selection : metal::MetalBuffer{},
                                              100, element, format);
            static_cast<void>(backend.submitCommandAsync(tokenGraph.command()).wait());
            for (uint32_t row = 0; row < 5; ++row) {
              for (uint32_t col = 0; col < width; ++col) {
                const int match = row == 0 && !indexed ? 0 : row == 2 ? 2 : row == 3 ? 1 : -1;
                float expectedValue = match < 0 ? -1.0f : float(10 * (match + 1) + col % 4);
                if (match >= 0 && sourceFloat && outputFloat) expectedValue += 0x1p-10f;
                const size_t offset = size_t(row) * width + col;
                const float value = outputFloat ? static_cast<const float *>(result.contents())[offset]
                                                : bf16(static_cast<const uint16_t *>(result.contents())[offset]);
                require(value == expectedValue, "trainable token row lookup or selection incorrect");
              }
            }
            require(outputFloat ? static_cast<const float *>(result.contents())[5 * width] == -1.0f
                                : bf16(static_cast<const uint16_t *>(result.contents())[5 * width]) == -1.0f,
                    "trainable token row wrote past output");
          }
        }
      }
    }
    tokenLayout.trainableTokens = {2};
    rejects([&] { (void)model::planSavedLoraModules(tokenCheckpoint, {}, 3, 2, &tokenLayout); });
    tokenLayout.trainableTokens = {1, 1};
    rejects([&] { (void)model::planSavedLoraModules(tokenCheckpoint, {}, 3, 2, &tokenLayout); });
    std::cout << "saved LoRA modules ok\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

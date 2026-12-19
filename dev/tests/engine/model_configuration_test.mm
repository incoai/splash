// The rules an upstream model's configuration is held to before any of its
// weights load (model/ModelDescriptor.mm), at every start and by the
// installer's check before any weight download, on configs built like each
// supported family's: the MLX target's config.json and its DFlash2 draft's,
// read from FIXTURES (dev/tests/fixtures/model-configs/<family>), and the
// config the installer derives from a GGUF's metadata with the headers it
// copies. Also the descriptor a context past the native window makes of one,
// and YaRN's rotary frequencies.
//
//   model-configuration FIXTURES

#include "GgufFixtures.hpp"
#include "TestCheckpoint.hpp"
#include "TestChecks.hpp"
#include "TestDrafts.hpp"
#include "TestFiles.hpp"
#include "TestModel.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/RopeScaling.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

namespace {

using namespace splash;
using test::rejects;
using test::require;
namespace test_gguf = test::gguf;

// An upstream model as its assembly records it: model.json, the target's
// config.json and the draft's.
struct SourceModel final {
  std::string record, config, draft;

  // This model with the first `from` of one of its files replaced by `to`.
  [[nodiscard]] SourceModel with(std::string SourceModel::*file, std::string_view from,
                                 std::string_view to) const {
    SourceModel result = *this;
    std::string &text = result.*file;
    const size_t at = text.find(from);
    require(at != std::string::npos, "the source model has no " + std::string(from));
    text.replace(at, from.size(), to);
    return result;
  }
};

std::string text(const std::filesystem::path &path) {
  const auto bytes = test::readFile(path);
  return {bytes.begin(), bytes.end()};
}

// The family's MLX model as the fixtures hold it, text only.
SourceModel mlxModel(const std::filesystem::path &fixtures, std::string_view family) {
  return {R"({"version":1,"model":"community/fine-tune","target_format":"mlx-affine","vision_format":"none"})",
          text(fixtures / family / "config.json"), text(fixtures / family / "draft" / "config.json")};
}

// The config the installer derives from a GGUF of each family's target.
constexpr std::string_view kDenseGgufConfig =
    R"({"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":5120,)"
    R"("max_position_embeddings":262144,"num_attention_heads":24,"num_key_value_heads":4,)"
    R"("head_dim":256,"num_hidden_layers":64,"vocab_size":248320}})";
constexpr std::string_view kMoeGgufConfig =
    R"({"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text","hidden_size":2048,)"
    R"("max_position_embeddings":262144,"num_attention_heads":16,"num_key_value_heads":2,)"
    R"("head_dim":256,"num_experts":256,"num_hidden_layers":40,"vocab_size":248320}})";
// Qwen3.5-122B-A10B's, of the same model type, from unsloth's
// Ornith-1.5-122B GGUF (its MTP layer left out of the layers).
constexpr std::string_view kLargeMoeGgufConfig =
    R"({"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text","hidden_size":3072,)"
    R"("max_position_embeddings":262144,"num_attention_heads":32,"num_key_value_heads":2,)"
    R"("head_dim":256,"num_experts":256,"num_hidden_layers":48,"vocab_size":248320}})";

// The descriptor inspection makes of model's assembly, with the LoRA adapter
// of `adapter`, its adapter_config.json, where one is given.
model::ModelDescriptor inspect(const SourceModel &model, std::string_view adapter = {}) {
  const test::TemporaryDirectory root("splash-source-model");
  std::filesystem::create_directory(root.path() / "draft");
  test::writeFile(root.path() / "model.json", model.record);
  test::writeFile(root.path() / "config.json", model.config);
  test::writeFile(root.path() / "draft" / "config.json", model.draft);
  if (!adapter.empty()) {
    std::filesystem::create_directory(root.path() / "lora");
    test::writeFile(root.path() / "lora" / "adapter_config.json", adapter);
  }
  return model::inspectModelRoot(root.path());
}

void refuses(const SourceModel &model, std::string_view error, const std::string &message) {
  rejects([&] { static_cast<void>(inspect(model)); }, error, message);
}

void testOqhConfig(const std::filesystem::path &fixtures) {
  SourceModel source = mlxModel(fixtures, "qwen4-35b-a3b");
  source.config = text(fixtures / "qwen4-35b-a3b" / "mlx-config.json");
  require(inspect(source).oqh.empty(), "ordinary MLX acquired a trellis projection");
  const std::string declaration =
      R"({"omlx_oqh":{"version":2,"tensors":{"language_model.model.layers.0.mlp.switch_mlp.gate_up_proj":{"code":"t3p5"},)"
      R"("language_model.model.layers.3.self_attn.k_proj":{"code":"t6"}}},)";
  const auto with = source.with(&SourceModel::config, "{", declaration);
  const auto manifest = inspect(with).oqh;
  require(manifest.size() == 2 &&
              manifest.at("language_model.model.layers.0.mlp.switch_mlp.gate_up_proj") == TrellisT3p5 &&
              manifest.at("language_model.model.layers.3.self_attn.k_proj") == TrellisT6,
          "oQh projections did not survive an MLX affine declaration");
  const auto adapter = R"({"peft_type":"LORA","r":8,"lora_alpha":16,"target_modules":["gate_proj"]})";
  require(inspect(source, adapter).lora.has_value(), "ordinary Qwen4 lost LoRA support");
  rejects([&] { static_cast<void>(inspect(with, adapter)); }, "LoRA adapters are not supported with oQh",
          "oQh with a runtime LoRA adapter passed model inspection");
  refuses(with.with(&SourceModel::config, R"("version":2)", R"("version":1)"), "unsupported oQh version",
          "oQh v1 loaded as trellis");
  refuses(with.with(&SourceModel::config, "t3p5", "t7"), "unsupported oQh trellis code", "unknown oQh code accepted");
  refuses(with.with(&SourceModel::config, "layers.3.", "layers.0."), "unsupported oQh module",
          "an attention projection on a GDN layer was accepted");
  refuses(source.with(&SourceModel::config, "{", R"({"omlx_oqh":{"version":2,"tensors":{}},)"),
          "omlx_oqh tensors must not be empty", "empty oQh manifest accepted");
  refuses(mlxModel(fixtures, "qwen3.8-27b").with(&SourceModel::config, "{", declaration),
          "oQh version 2 requires Qwen4-35B-A3B", "oQh on another target accepted");
}

// Each family's MLX config and draft config make its descriptor, with the
// vision tower when the record names one.
void testFamilies(const std::filesystem::path &fixtures) {
  const SourceModel dense = mlxModel(fixtures, "qwen3.8-27b");
  const model::ModelDescriptor denseDescriptor = inspect(dense);
  require(denseDescriptor.name == "community/fine-tune" &&
              std::holds_alternative<model::Qwen3_8Layout>(denseDescriptor.target) &&
              denseDescriptor.targetSource == model::TargetSource::Safetensors && !denseDescriptor.hasVision() &&
              denseDescriptor.draft == test::qwen3_8Draft(),
          "an MLX Qwen3.8-27B made another descriptor");
  // The sources' identity is the digest of the record naming them.
  require(denseDescriptor.sourceIdentity == model::weightDigest(dense.record) &&
              inspect(dense.with(&SourceModel::record, "community/fine-tune", "community/other"))
                      .sourceIdentity != denseDescriptor.sourceIdentity,
          "the sources' identity is not the digest of the record naming them");
  require(inspect(dense.with(&SourceModel::record, R"("none")", R"("safetensors")")).visionSource ==
              model::VisionSource::Safetensors,
          "an MLX Qwen3.8-27B with its vision tower made another descriptor");
  const SourceModel moe = mlxModel(fixtures, "qwen3.6-35b-a3b");
  const model::ModelDescriptor moeDescriptor =
      inspect(moe.with(&SourceModel::record, R"("none")", R"("safetensors")"));
  require(std::holds_alternative<model::Qwen3_6MoeLayout>(moeDescriptor.target) &&
              moeDescriptor.visionSource == model::VisionSource::Safetensors &&
              moeDescriptor.draft == test::qwen3_6MoeDraft(),
          "an MLX Qwen3.6-35B-A3B made another descriptor");
  // Qwen3.5-122B-A10B's model type is the Qwen3.6-35B-A3B's: its sizes
  // name its family (describeSourceModel).
  const model::ModelDescriptor largeMoeDescriptor =
      inspect(mlxModel(fixtures, "qwen3.5-122b-a10b").with(&SourceModel::record, R"("none")", R"("safetensors")"));
  require(largeMoeDescriptor.target == model::TargetLayout{model::kQwen3_5_122BLayout} &&
              largeMoeDescriptor.visionSource == model::VisionSource::Safetensors &&
              largeMoeDescriptor.vision.outputHiddenSize == 3072 &&
              largeMoeDescriptor.draft == test::qwen3_5_122BDraft(),
          "an MLX Qwen3.5-122B-A10B made another descriptor");
  // Qwen3.8-Flash-Next's GGUF config, with its draft's.
  const model::ModelDescriptor flashDescriptor =
      inspect(mlxModel(fixtures, "qwen3.8-flash-next").with(&SourceModel::record, R"("mlx-affine")", R"("gguf")"));
  require(std::holds_alternative<model::Qwen4ExpLayout>(flashDescriptor.target) &&
              flashDescriptor.targetSource == model::TargetSource::Gguf &&
              flashDescriptor.draft == test::flashNextDraft(),
          "a GGUF Qwen3.8-Flash-Next made another descriptor");
  // Its KV pages also hold the QSA indexer's pooled keys and its states the
  // PLE convolution's history and the indexer's pending keys, which another
  // family's do not.
  const model::Qwen4ExpLayout flash;
  require(flashDescriptor.targetKvLayout.indexDimension == flash.indexerHeadDimension &&
              flashDescriptor.stateLayout.target.auxiliaryBytes ==
                  flash.pleHistoryBytes() + flash.indexerPendingBytes() &&
              flash.pleHistoryBytes() && flash.indexerPendingBytes() == 12 * 3 * 128 * 2 &&
              !denseDescriptor.targetKvLayout.indexDimension &&
              !denseDescriptor.stateLayout.target.auxiliaryBytes,
          "a family's cache layouts do not hold what it adds");
  // Its full-attention layers select blocks, so its K/V may spill: a verify
  // row attends 512 blocks of 4 tokens, and a row with at most 2,048 tokens
  // of history attends them through its page table, the shape the engine's
  // tests take (TestModel.hpp). Another family's rows attend every token. A
  // descriptor stating another shape than its target's is invalid.
  require(flashDescriptor.capabilities.sparseKv == test::sparseKvShape() &&
              !denseDescriptor.capabilities.sparseKv && !moeDescriptor.capabilities.sparseKv,
          "a family's descriptor does not state the sparse KV its attention reads");
  model::ModelDescriptor undeclared = flashDescriptor;
  undeclared.capabilities.sparseKv.reset();
  require(flashDescriptor.valid() && !undeclared.valid(),
          "a descriptor stating another sparse KV than its target's was valid");
  // The attention kernels read blocks of 4 tokens: a target whose indexer
  // pools other blocks is invalid, whatever it states.
  model::ModelDescriptor otherBlocks = flashDescriptor;
  std::get<model::Qwen4ExpLayout>(otherBlocks.target).indexerBlockTokens = 8;
  otherBlocks.capabilities.sparseKv->blockTokens = 8;
  otherBlocks.capabilities.sparseKv->denseHistoryTokens = 4'096;
  require(!otherBlocks.valid(), "a target whose blocks are not the attention kernels' was valid");
  // Qwen4-35B-A3B, the architecture's family of Qwen3.6-35B-A3B's sizes, from
  // its GGUF config, from its MLX config, whose model type is qwen4_moe_text,
  // and from RadixArk's Model Optimizer one (RadixArk/Qwen4-35B-A3B-NVFP4 at
  // 7d83fac3c8f038eebf69d6373e332853fb5001a7: NVFP4 experts and the PLE table
  // FP8, the rest left bf16): its own layout, block-sparse attention over an
  // index of its pages, hyper-connected streams, and RadixArk's draft;
  // Flash-Next's config still makes Flash-Next's layout.
  for (const auto &[file, source] : {std::pair{"config.json", model::TargetSource::Gguf},
                                     std::pair{"mlx-config.json", model::TargetSource::Safetensors},
                                     std::pair{"modelopt-config.json", model::TargetSource::Safetensors}}) {
    SourceModel qwen4 = mlxModel(fixtures, "qwen4-35b-a3b");
    qwen4.config = text(fixtures / "qwen4-35b-a3b" / file);
    if (source == model::TargetSource::Gguf) qwen4 = qwen4.with(&SourceModel::record, R"("mlx-affine")", R"("gguf")");
    const model::ModelDescriptor descriptor = inspect(qwen4);
    const auto *layout = std::get_if<model::Qwen4ExpLayout>(&descriptor.target);
    require(layout && *layout == model::kQwen4_35BLayout && descriptor.targetSource == source &&
                descriptor.draft == test::qwen4_35bDraft() && layout->hyperConnected() &&
                descriptor.targetKvLayout.reads == kv::Reads::SelectedBlocks &&
                descriptor.targetKvLayout.indexDimension == layout->indexerHeadDimension &&
                descriptor.capabilities.sparseKv == test::sparseKvShape() && descriptor.valid(),
            std::string("Qwen4-35B-A3B's ") + file + " made another descriptor");
  }
  require(std::get<model::Qwen4ExpLayout>(flashDescriptor.target) == model::Qwen4ExpLayout{},
          "Qwen3.8-Flash-Next's config made another family's layout");
  // A draft states its own layers, intermediate size, rotary base and the
  // target layers it reads.
  constexpr std::array<uint32_t, 6> ownLayers{5, 19, 33, 47, 61, 63};
  require(inspect(dense.with(&SourceModel::draft, R"("num_hidden_layers": 5)", R"("num_hidden_layers": 3)")
                      .with(&SourceModel::draft, "\"sliding_attention\",\n    \"sliding_attention\",\n", "")
                      .with(&SourceModel::draft, R"("intermediate_size": 17408)", R"("intermediate_size": 8192)")
                      .with(&SourceModel::draft, R"("rope_theta": 10000000)", R"("rope_theta": 1000000)")
                      .with(&SourceModel::draft, "61\n", "61,\n      63\n"))
                  .draft == model::draftLayout(5120, 248320, 3, 8192, 1e6F, ownLayers),
          "a draft's own sizes were not its descriptor's");
  // The model type names the family; the sizes every source's config states
  // tell its target from other models of the architecture, which Splash does
  // not serve, such as Qwen3.5-4B.
  constexpr std::string_view supported =
      "; supported: Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B (Ornith-1.5-122B), Qwen3.8-Flash-Next";
  struct Refused final {
    std::string_view from, to, difference;
  };
  for (const Refused &refused : std::initializer_list<Refused>{
           {R"("hidden_size": 5120)", R"("hidden_size": 2560)", "text config hidden_size: safetensors 2560, Qwen3.8-27B 5120"},
           {R"("num_hidden_layers": 64)", R"("num_hidden_layers": 32)",
            "text config num_hidden_layers: safetensors 32, Qwen3.8-27B 64"},
           {R"("model_type": "qwen3_5_text")", R"("model_type": "gemma3_text")", "text model type gemma3_text"},
           {R"("text_config")", R"("unused")", "its config has no text_config"},
       })
    refuses(dense.with(&SourceModel::config, refused.from, refused.to),
            "no supported model has this architecture (" + std::string(refused.difference) + ")" +
                std::string(supported),
            "a config of another model was accepted with " + std::string(refused.to));
  // A config of a model type of several families and the sizes of none is
  // refused as it differs from the one it matches furthest.
  refuses(mlxModel(fixtures, "qwen3.5-122b-a10b")
              .with(&SourceModel::config, R"("num_hidden_layers": 48)", R"("num_hidden_layers": 40)"),
          "no supported model has this architecture (text config num_hidden_layers: safetensors 40, "
          "Qwen3.5-122B-A10B 48)" +
              std::string(supported),
          "a config of no family's sizes was accepted");
  // One that differs from every family in the first size, the hidden size,
  // matches none further than the first family of its model type, and is
  // refused as it differs from that one.
  refuses(moe.with(&SourceModel::config, R"("hidden_size": 2048)", R"("hidden_size": 4096)"),
          "no supported model has this architecture (text config hidden_size: safetensors 4096, "
          "Qwen3.6-35B-A3B 2048)" +
              std::string(supported),
          "a config of no family's hidden size was accepted");
}

// A descriptor states where its weights come from: one that leaves either
// source unset, which hasVision would read as a vision tower, is not valid;
// nor is one whose draft reads past the target's last layer.
void testSources() {
  const auto described = [](model::TargetSource target, model::VisionSource vision,
                            const model::DFlashDraftLayout &draft = test::qwen3_8Draft()) {
    return model::makeModelDescriptor("sources", model::Qwen3_8Layout{}, draft, test::qwen3_8Vision(), target,
                                      vision);
  };
  require(described(model::TargetSource::Safetensors, model::VisionSource::None).valid(),
          "a descriptor of its sources was not valid");
  require(!described(model::TargetSource{}, model::VisionSource::None).valid() &&
              !described(model::TargetSource::Safetensors, model::VisionSource{}).valid(),
          "a descriptor without a source was valid");
  constexpr std::array<uint32_t, 2> pastLastLayer{5, 64};
  require(!described(model::TargetSource::Safetensors, model::VisionSource::None,
                     model::draftLayout(5120, 248320, 5, 17408, 1e7F, pastLastLayer))
               .valid(),
          "a descriptor whose draft reads past the target's last layer was valid");
}

// Each config is checked where the descriptor is made, once, and each number
// by one rule: a JSON number, never a boolean, of the model's value, which a
// whole number may also spell as a float.
void testOneRulePerValue(const std::filesystem::path &fixtures) {
  const SourceModel source = mlxModel(fixtures, "qwen3.8-27b");
  static_cast<void>(
      inspect(source.with(&SourceModel::config, R"("rope_theta": 10000000)", R"("rope_theta": 1e7)")
                  .with(&SourceModel::draft, R"("block_size": 8)", R"("block_size": 8.0)")));
  // Transformers also reads the rope type from the older `type` key.
  static_cast<void>(
      inspect(source.with(&SourceModel::config, R"("rope_type": "default")", R"("type": "default")")));
  // A GGUF's config, which the installer derives from its metadata, holds
  // only the sizes the descriptor shares with it.
  SourceModel gguf = source.with(&SourceModel::record, R"("mlx-affine")", R"("gguf")");
  gguf.config = kDenseGgufConfig;
  require(inspect(gguf).targetSource == model::TargetSource::Gguf, "a GGUF's derived config was refused");
  // A difference names the source that states the value beside the family.
  refuses(gguf.with(&SourceModel::config, R"("hidden_size":5120)", R"("hidden_size":4096)"),
          "(text config hidden_size: GGUF 4096, Qwen3.8-27B 5120)", "a GGUF of another width was accepted");

  struct Refused final {
    std::string SourceModel::*file;
    std::string_view from, to, error;
  };
  for (const Refused &refused : std::initializer_list<Refused>{
           {&SourceModel::record, R"("version":1)", R"("version":2)",
            "model record version mismatch: assembly 2, runtime 1"},
           {&SourceModel::config, R"("num_hidden_layers": 64)", R"("num_hidden_layers": true)",
            "text config num_hidden_layers must be a number"},
           {&SourceModel::config, R"("head_dim": 256,)", "", "text config head_dim must be a number"},
           {&SourceModel::config, R"("linear_num_value_heads": 48)", R"("linear_num_value_heads": 47)",
            "text config linear_num_value_heads mismatch: safetensors 47, runtime 48"},
           {&SourceModel::config, R"("attn_output_gate": true)", R"("attn_output_gate": 1)",
            "text config attn_output_gate must be true"},
           {&SourceModel::config, R"("rope_type": "default")", R"("type": "yarn")",
            "text config rope_parameters type mismatch"},
           {&SourceModel::config, R"("full_attention")", R"("linear_attention")",
            "text config layer_types 3 must be full_attention"},
           {&SourceModel::draft, "[\n      5,", "[\n      5.9,",
            "draft config target_layer_ids 0 must be a whole number"},
           {&SourceModel::draft, "61\n", "61,\n      1\n", "a DFlash2 draft reads 1 to 8 target layers, ascending"},
           {&SourceModel::draft, "61\n", "61,\n      64\n",
            "draft config target_layer_ids names a layer past the target's"},
           {&SourceModel::draft, R"("intermediate_size": 17408)", R"("intermediate_size": 17416)",
            "a DFlash2 draft's intermediate size is a positive multiple of 64"},
           {&SourceModel::draft, R"("num_hidden_layers": 5)", R"("num_hidden_layers": 0)",
            "a DFlash2 draft has at least one layer"},
           {&SourceModel::draft, R"("rope_theta": 10000000)", R"("rope_theta": -1)",
            "a DFlash2 draft's rotary theta is positive"},
           {&SourceModel::draft, R"("num_attention_heads": 32)", R"("num_attention_heads": 16)",
            "a DFlash2 draft's attention has 16 query heads over 8 KV heads; the draft kernels are built for 32 "
            "over 8 and 16 over 2"},
           {&SourceModel::draft, R"("selector_top_k": 16)", R"("selector_top_k": 8)",
            "draft config dflash_config selector_top_k mismatch"},
           {&SourceModel::draft, R"("selector_top_k": 16)",
            R"("selector_top_k": 16, "target_hidden_reduction": "stream_mean")",
            "draft config dflash_config target_hidden_reduction mismatch: checkpoint stream_mean, runtime none"},
           {&SourceModel::draft, R"("is_causal": false)", R"("is_causal": 0)",
            "draft config is_causal must be true or false"},
           {&SourceModel::draft, R"("num_target_layers": 64)", R"("num_target_layers": 65)",
            "draft config num_target_layers mismatch: checkpoint 65, runtime 64"},
           {&SourceModel::draft, R"("selector_top_k": 16)", R"("selector_top_k": 16, "output_multiplier": 2.0)",
            "draft config dflash_config output_multiplier mismatch: checkpoint 2, runtime 1"},
           {&SourceModel::draft, R"("selector_top_k": 16)", R"("selector_top_k": 16, "input_embedding_scale": 0.5)",
            "draft config dflash_config input_embedding_scale mismatch: checkpoint 0.5, runtime 1"},
           // A draft layer of full attention, which the kernels would slide.
           {&SourceModel::draft, "\"sliding_attention\"\n  ]", "\"full_attention\"\n  ]",
            "draft config layer_types 4 must be sliding_attention"},
           {&SourceModel::draft, "\"sliding_attention\",\n    \"sliding_attention\"\n  ]", "\"sliding_attention\"\n  ]",
            "draft config layer_types count mismatch: checkpoint 4, runtime 5"},
           {&SourceModel::draft, R"("layer_types")", R"("layer_kinds")", "draft config layer_types must be an array"},
           // The draft's window: the 2048 keys its rings hold.
           {&SourceModel::draft, R"("sliding_window": 2048)", R"("sliding_window": 4096)",
            "draft config sliding_window mismatch: checkpoint 4096, runtime 2048"},
       })
    refuses(source.with(refused.file, refused.from, refused.to), refused.error,
            "an upstream config was accepted with " + std::string(refused.to));
  // A file past a megabyte is not a record or a config, and is not read.
  refuses(source.with(&SourceModel::config, R"("architectures")",
                      R"("padding": ")" + std::string(1 << 20, ' ') + R"(", "architectures")"),
          "upstream model config exceeds 1048576 bytes", "an oversized config was read");
}

// The model with a transformers quantization_config in place of MLX's
// objects: its "quantization" object renamed, which no check reads, and its
// "quantization_config" object replaced.
SourceModel withQuantizationConfig(const SourceModel &model, std::string_view quantizationConfig) {
  SourceModel result = model.with(&SourceModel::config, R"("quantization": {)", R"("unused": {)");
  std::string &config = result.config;
  const size_t at = config.find(R"("quantization_config": {)");
  require(at != std::string::npos, "the source model has no quantization_config");
  size_t end = config.find('{', at);
  for (int depth = 0; end < config.size(); ++end)
    if (config[end] == '{')
      ++depth;
    else if (config[end] == '}' && --depth == 0)
      break;
  config.replace(at, end + 1 - at, R"("quantization_config": )" + std::string(quantizationConfig));
  return result;
}

// An MLX target's quantization is MLX's own object: the object and each
// module's own entry name affine 2, 3, 4, 5, 6 or 8 bits in groups of 32, 64 or
// 128, mxfp4, mxfp8 or nvfp4; an entry is affine unless it names its mode, and
// takes its mode's default bits and group size (affine 4 and 64, mxfp4 4 and
// 32, mxfp8 8 and 32, nvfp4 4 and 16) when it omits them, as MLX loads it. The
// entry false, which MLX writes for a module it leaves unquantized, is
// accepted for every module: the images load a projection or the head left so
// as its 16-bit values (model/SafetensorsImage.hpp). A Model Optimizer target's is its
// quantization_config: NVFP4 in groups of 16 or per-tensor FP8 for each layer
// it quantizes. So is a compressed-tensors target's: each config group NVFP4
// or FP8 per channel or tensor. A GGUF target has none (above).
void testQuantization(const std::filesystem::path &fixtures) {
  const SourceModel dense = mlxModel(fixtures, "qwen3.8-27b");
  const SourceModel moe = mlxModel(fixtures, "qwen3.6-35b-a3b");
  static_cast<void>(inspect(dense));
  static_cast<void>(inspect(moe));
  // The dense object and the MoE's leading fields, as mxfp4.
  const std::string_view affine = R"("group_size": 64,
    "bits": 4,
    "mode": "affine")";
  const std::string_view mxfp4 = R"("group_size": 32,
    "bits": 4,
    "mode": "mxfp4")";
  const std::string_view nvfp4 = R"("group_size": 16,
    "bits": 4,
    "mode": "nvfp4")";
  // The MoE router's entry.
  const std::string_view router = R"("group_size": 64,
      "bits": 8)";
  // The object's first key, before which a module's entry is added.
  const std::string_view object = R"("quantization": {)";
  // The MoE's first router and shared-expert gate entries.
  const std::string_view routerEntry = R"("language_model.model.layers.0.mlp.gate": {
      "group_size": 64,
      "bits": 8
    })";
  const std::string_view sharedGateEntry = R"("language_model.model.layers.0.mlp.shared_expert_gate": {
      "group_size": 64,
      "bits": 8
    })";
  const std::string unquantizedTable = std::string(object) + R"("language_model.model.embed_tokens": false,)";
  struct Accepted final {
    const SourceModel &model;
    std::string_view from, to;
  };
  for (const Accepted &accepted : std::initializer_list<Accepted>{
           {dense, R"("bits": 4)", R"("bits": 8)"},
           {dense, R"("bits": 4)", R"("bits": 3)"},
           {dense, R"("group_size": 64)", R"("group_size": 128)"},
           {dense, affine, mxfp4},
           {dense, affine, nvfp4},
           // The router 4-bit; under an mxfp4 object, its 8-bit entry stays affine.
           {moe, R"("bits": 8)", R"("bits": 4)"},
           {moe, affine, mxfp4},
           // An entry of only its bits takes affine's group of 64.
           {moe, router, R"("bits": 8)"},
           // An entry of only its mode: mxfp4, 4-bit in groups of 32, or mxfp8, 8-bit in groups of 32.
           {moe, router, R"("mode": "mxfp4")"},
           {moe, router, R"("mode": "mxfp8")"},
           // Modules the images also read unquantized (as F32).
           {moe, routerEntry, R"("language_model.model.layers.0.mlp.gate": false)"},
           {moe, sharedGateEntry, R"("language_model.model.layers.0.mlp.shared_expert_gate": false)"},
           // A bf16 token table, which the gather reads as stored.
           {dense, object, unquantizedTable},
           {dense, object, R"("quantization": {
    "language_model.model.layers.0.linear_attn.in_proj_a": false,
    "language_model.model.layers.0.linear_attn.in_proj_b": false,)"},
       })
    static_cast<void>(inspect(accepted.model.with(&SourceModel::config, accepted.from, accepted.to)));
  struct Refused final {
    const SourceModel &model;
    std::string_view from, to, error;
  };
  for (const Refused &refused : std::initializer_list<Refused>{
           // MLX's own object, not the copy of it mlx-lm writes as a
           // quantization_config, which names no method.
           {dense, R"("quantization": {)", R"("unused": {)", "quantization_config quant_method must be a string"},
           {dense, R"("bits": 4)", R"("bits": 7)",
            "quantization is affine 7-bit in groups of 64; MLX weights load as affine 2, 3, 4, 5, 6 or 8 bits in "
            "groups of 32, 64 or 128, or as mxfp4, mxfp8 or nvfp4"},
           {dense, R"("group_size": 64)", R"("group_size": 16)", "quantization is affine 4-bit in groups of 16"},
           // A group past a byte is no format (4 bits in groups of 320 are not af5g64).
           {dense, R"("group_size": 64)", R"("group_size": 320)", "quantization is affine 4-bit in groups of 320"},
           {dense, R"("mode": "affine")", R"("mode": "nvfp4")", "quantization is nvfp4 4-bit in groups of 64"},
           {moe, R"("bits": 8
    },)", R"("bits": 8, "mode": "mxfp8"
    },)", "quantization language_model.model.layers.0.mlp.gate is mxfp8 8-bit in groups of 64"},
       })
    refuses(refused.model.with(&SourceModel::config, refused.from, refused.to), refused.error,
            "an MLX quantization was accepted with " + std::string(refused.to));
  // A checkpoint that states no quantization, or states null, holds its
  // weights unquantized, as the releases of every family do, whatever its
  // dtype keys say: the images load them as 16-bit weights and refuse a
  // tensor of another type by name. A transformers quantization_config of a
  // method the images do not load is refused by its name.
  const auto unquantizedCheckpoint = [&](const SourceModel &model) {
    return withQuantizationConfig(model, "null").with(&SourceModel::config, R"("quantization_config")",
                                                      R"("unused_config")");
  };
  for (const SourceModel &model : {dense, moe}) {
    static_cast<void>(inspect(unquantizedCheckpoint(model)));
    static_cast<void>(inspect(withQuantizationConfig(model, "null")));
  }
  static_cast<void>(inspect(unquantizedCheckpoint(dense).with(&SourceModel::config, R"("dtype": "bfloat16")",
                                                              R"("dtype": "float32")")));
  for (const std::string_view method : {"bitsandbytes", "hqq"})
    refuses(withQuantizationConfig(dense, R"({"quant_method": ")" + std::string(method) + R"(", "bits": 4})"),
            "quantization_config quant_method " + std::string(method) +
                " is no method Splash loads: it loads checkpoints of quant_method modelopt",
            "a quantization_config of " + std::string(method) + " was accepted");
  refuses(withQuantizationConfig(dense, R"(["gptq"])"), "quantization_config must be an object",
          "a quantization_config of no object was accepted");
  // A projection of each kind and the head left unquantized, which the images
  // load as their 16-bit values.
  struct Unquantized final {
    const SourceModel &model;
    std::string module;
  };
  for (const Unquantized &unquantized : std::initializer_list<Unquantized>{
           {dense, "language_model.model.layers.3.self_attn.q_proj"},
           {dense, "language_model.model.layers.0.linear_attn.in_proj_qkv"},
           {dense, "language_model.model.layers.0.mlp.up_proj"},
           {dense, "language_model.lm_head"},
           // By mlx-lm's names, which a config does not tell from mlx-vlm's.
           {dense, "model.layers.3.self_attn.q_proj"},
           {dense, "lm_head"},
           {moe, "language_model.model.layers.0.mlp.switch_mlp.down_proj"},
           {moe, "language_model.model.layers.0.mlp.shared_expert.gate_proj"},
       })
    static_cast<void>(inspect(unquantized.model.with(&SourceModel::config, object,
                                                     std::string(object) + "\"" + unquantized.module + "\": false,")));
  // Model Optimizer, as NVIDIA's releases state it: NVFP4 or FP8 for every
  // layer its ignore patterns leave, or each layer's own by quantized_layers,
  // a MoE layer's routed experts the one layer mlp.experts; a projection, the
  // head or an expert's projection left out of the layers or named by an
  // ignore pattern loads as Q8_0. Another algorithm or group size is refused.
  const auto modelOptimizer = [&](const SourceModel &model, std::string_view quantization) {
    return withQuantizationConfig(model, R"({"quant_method": "modelopt", )" + std::string(quantization) + "}");
  };
  // The MoE fixture's quantized_layers but `leftOut`: its 40 layers, each
  // fourth full attention.
  const auto moeLayers = [](std::string_view leftOut) {
    std::string layers = R"("quantized_layers": {"lm_head": {"quant_algo": "FP8"})";
    for (int layer = 0; layer < 40; ++layer) {
      const std::string prefix = "model.language_model.layers." + std::to_string(layer) + ".";
      std::vector<std::string> modules{"mlp.experts", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
                                       "mlp.shared_expert.down_proj"};
      if (layer % 4 == 3)
        modules.insert(modules.end(), {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"});
      else
        modules.insert(modules.end(), {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"});
      for (const std::string &module : modules)
        if (prefix + module != leftOut)
          layers += R"(, ")" + prefix + module + R"(": {"quant_algo": "W4A16_NVFP4", "group_size": 16})";
    }
    return R"("quant_algo": "MIXED_PRECISION", "ignore": ["mtp*"], )" + layers + "}";
  };
  for (const auto &[model, accepted] : std::initializer_list<std::pair<const SourceModel &, std::string>>{
           {dense, R"("quant_algo": "NVFP4", "group_size": 16, "ignore": ["mtp*", "model.visual*"])"},
           {dense, R"("quant_algo": "W4A16_NVFP4", "group_size": 16)"},
           {dense, R"("quant_algo": "FP8")"},
           // FP8 in 128 x 128 blocks, of the group size stated or not, and by the name early composed
           // Qwen3.8-Flash-Next checkpoints give it.
           {dense, R"("quant_algo": "FP8_PB_WO")"},
           {dense, R"("quant_algo": "MIXED_PRECISION", "quantized_layers": {"lm_head": {"quant_algo": "FP8_PB_WO", )"
                   R"("group_size": 128}, "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4", )"
                   R"("group_size": 16}})"},
           {dense, R"("quant_algo": "FP8_BLOCK_SCALES")"},
           {moe, moeLayers("")},
           {moe, R"("quant_algo": "NVFP4", "ignore": ["mtp*", "*mlp.gate", "*shared_expert_gate"])"},
           // Projections left unquantized.
           {dense, R"("quant_algo": "NVFP4", "ignore": ["*.self_attn.q_proj"])"},
           {dense, R"("quant_algo": "MIXED_PRECISION", "quantized_layers": {"lm_head": {"quant_algo": "NVFP4"}})"},
           // MXFP8, as local-inference-lab's Flash-Next release states its attention and shared experts.
           {dense, R"("quant_algo": "MXFP8")"},
           {moe, R"("quant_algo": "MIXED_PRECISION", "quantized_layers": {"lm_head": )"
                 R"({"quant_algo": "MXFP8", "group_size": 32}})"},
           {moe, moeLayers("model.language_model.layers.0.mlp.experts")},
           {moe, R"("quant_algo": "NVFP4", "ignore": ["*.experts.*.down_proj"])"},
       })
    static_cast<void>(inspect(modelOptimizer(model, accepted)));
  struct RefusedModelOptimizer final {
    const SourceModel &model;
    std::string quantization;
    std::string_view error;
  };
  for (const RefusedModelOptimizer &refused : std::initializer_list<RefusedModelOptimizer>{
           {dense, R"("quant_algo": "W4A8_AWQ")",
            "quantization_config is W4A8_AWQ; Model Optimizer weights load as NVFP4, W4A16_NVFP4, FP8, FP8_PB_WO or "
            "MXFP8"},
           {dense, R"("quant_algo": "FP8_PB_WO", "group_size": 64)",
            "quantization_config is FP8_PB_WO in blocks of 64; Model Optimizer block FP8 loads in blocks of 128"},
           {dense, R"("quant_algo": "NVFP4", "group_size": 32)", "quantization_config is NVFP4 in groups of 32"},
           {dense, R"("quant_algo": "MXFP8", "group_size": 16)", "quantization_config is MXFP8 in groups of 16"},
           // local-inference-lab's Flash-Next NVFP4 experts, whose scales Model Optimizer's default does not hold.
           {dense, R"("quant_algo": "MIXED_PRECISION", "quantized_layers": {"lm_head": )"
                   R"({"quant_algo": "NVFP4", "group_size": 16, "weight_scale_encoding": "csf"}})",
            "quantization_config quantized_layers lm_head encodes its scales as csf"},
           {dense, R"("quant_algo": "MIXED_PRECISION", "quantized_layers": {"lm_head": {"quant_algo": "INT4_AWQ"}})",
            "quantization_config quantized_layers lm_head is INT4_AWQ"},
       })
    refuses(modelOptimizer(refused.model, refused.quantization), refused.error,
            "a Model Optimizer quantization was accepted with " + refused.quantization.substr(0, 200));
  // compressed-tensors, as unsloth's NVFP4 releases state it: FP8 per channel
  // for the attention and GDN projections and the head, NVFP4 for the FFN and
  // the experts, the last layers' experts FP8; or every projection NVFP4 by
  // class; a projection no group targets or an ignore entry names loads as
  // Q8_0. A group of another format or ordered by activation groups is
  // refused.
  const auto compressedTensors = [&](const SourceModel &model, std::string_view groups, std::string_view ignore) {
    return withQuantizationConfig(
        model,
        std::string(R"({"quant_method": "compressed-tensors", "format": "mixed-precision", "config_groups": {)") +
            std::string(groups) + R"(}, "ignore": )" + std::string(ignore) + "}");
  };
  const std::string ignore = R"(["re:^mtp.*", "model.language_model.layers.0.linear_attn.in_proj_a"])";
  const std::string fp8Group =
      R"("group_0": {"format": "float-quantized", "targets": ["re:.*self_attn\\.(q|k|v|o)_proj$", )"
      R"("re:.*linear_attn\\.(in_proj_qkv|in_proj_z|out_proj)$", "re:.*lm_head", )"
      R"("re:.*layers\\.(38|39)\\.mlp\\.experts\\.\\d+\\.(gate|up|down)_proj$"], )"
      R"("weights": {"num_bits": 8, "type": "float", "strategy": "channel", "symmetric": true}})";
  const auto nvfp4Group = [](std::string_view targets, std::string_view weights = R"("group_size": 16)") {
    return std::string(R"("group_1": {"format": "nvfp4-pack-quantized", "targets": )") + std::string(targets) +
           R"(, "weights": {"num_bits": 4, "type": "float", "strategy": "tensor_group", )" + std::string(weights) +
           "}}";
  };
  const std::string ffn = nvfp4Group(R"(["re:.*mlp\\.(gate|up|down)_proj$", )"
                                     R"("re:.*mlp\\.experts\\.\\d+\\.(gate|up|down)_proj$", )"
                                     R"("re:.*shared_expert\\.(gate|up|down)_proj$"])",
                                     R"("group_size": 16, "symmetric": true, "actorder": "static")");
  static_cast<void>(inspect(compressedTensors(dense, fp8Group + ", " + ffn, ignore)));
  static_cast<void>(inspect(compressedTensors(moe, fp8Group + ", " + ffn, ignore)));
  static_cast<void>(inspect(compressedTensors(dense, nvfp4Group(R"(["Linear"])"), "[]")));
  // FP8 in 128 x 128 blocks, as llm-compressor's FP8_BLOCK scheme writes it.
  const auto fp8Blocks = [](std::string_view structure) {
    return R"("group_0": {"format": "float-quantized", "targets": ["Linear"], "weights": {"num_bits": 8, )"
           R"("type": "float", "strategy": "block", "block_structure": )" +
           std::string(structure) + R"(, "group_size": null, "symmetric": true, "actorder": null}})";
  };
  static_cast<void>(inspect(compressedTensors(dense, fp8Blocks("[128, 128]"), "[]")));
  // Projections left unquantized: the head, and the experts' down projections.
  static_cast<void>(inspect(compressedTensors(dense, fp8Group + ", " + ffn, R"(["lm_head"])")));
  static_cast<void>(inspect(compressedTensors(
      moe,
      fp8Group + ", " +
          nvfp4Group(R"(["re:.*mlp\\.experts\\.\\d+\\.(gate|up)_proj$", "re:.*shared_expert\\.(gate|up|down)_proj$"])"),
      ignore)));
  // Integers (pack-quantized), as RedHatAI's, cyankiwi's, lued's and nicosuter's Qwen3.8-27B releases state them:
  // 4 or 8 bits by group or channel, symmetric or not, static or no actorder; MXFP4 and MXFP8 by group of 32, as
  // RedHatAI's MXFP4 and intel-ai's MXFP8 releases state them, and a mixed-precision checkpoint's groups of either
  // by their schemes alone (intel-ai's Flash-Next MXFP4 release).
  const auto integerGroup = [](std::string_view weights, std::string_view format = R"("format": "pack-quantized", )") {
    return std::string(R"("group_0": {)") + std::string(format) +
           R"("targets": ["Linear"], "input_activations": null, "weights": {"actorder": null, )" +
           R"("block_structure": null, "dynamic": false, "observer": "memoryless_minmax", "observer_kwargs": {}, )" +
           R"("scale_dtype": null, )" + std::string(weights) + "}}";
  };
  for (const std::string &weights : std::initializer_list<std::string>{
           R"("group_size": 128, "num_bits": 4, "strategy": "group", "symmetric": true, "type": "int", "zp_dtype": null)",
           R"("group_size": 32, "num_bits": 4, "strategy": "group", "symmetric": false, "type": "int", )"
           R"("zp_dtype": "torch.int8")",
           R"("group_size": 128, "num_bits": 8, "strategy": "group", "symmetric": true, "type": "int", "zp_dtype": null)",
           R"("group_size": null, "num_bits": 4, "strategy": "channel", "symmetric": true, "type": "int", )"
           R"("zp_dtype": null)"})
    static_cast<void>(inspect(compressedTensors(dense, integerGroup(weights), R"(["lm_head"])")));
  static_cast<void>(inspect(compressedTensors(
      dense, integerGroup(R"("group_size": 32, "num_bits": 4, "strategy": "group", "symmetric": true, "type": "float")",
                          R"("format": "mxfp4-pack-quantized", )"),
      R"(["lm_head"])")));
  static_cast<void>(inspect(compressedTensors(
      dense, integerGroup(R"("group_size": 32, "num_bits": 8, "strategy": "group", "symmetric": true, "type": "float")",
                          R"("format": "mxfp8-quantized", )"),
      R"(["lm_head"])")));
  // intel-ai's MXFP8 release: its group's format null, the checkpoint's mxfp8-quantized.
  static_cast<void>(inspect(withQuantizationConfig(
      dense, R"({"quant_method": "compressed-tensors", "format": "mxfp8-quantized", "config_groups": {)" +
                 integerGroup(R"("group_size": 32, "num_bits": 8, "strategy": "group", "symmetric": true, )"
                              R"("type": "float")",
                              R"("format": null, )") +
                 R"(}, "ignore": ["lm_head"], "provider": "auto-round"})")));
  static_cast<void>(inspect(compressedTensors(
      moe, integerGroup(R"("group_size": 32, "num_bits": 4, "strategy": "group", "symmetric": true, "type": "float")", ""),
      R"(["lm_head"])")));
  struct RefusedGroups final {
    const SourceModel &model;
    std::string groups, ignore;
    std::string_view error;
  };
  for (const RefusedGroups &refused : std::initializer_list<RefusedGroups>{
           // Minachist's Flash-Next INT4-Mixed holds 6-bit groups.
           {dense, integerGroup(R"("group_size": 64, "num_bits": 6, "strategy": "group", "symmetric": true, )"
                                R"("type": "int")"),
            "[]",
            "quantization_config config_groups group_0 weights is 6-bit integers in groups of 64; integer weights "
            "load as 4 or 8 bits"},
           {dense, integerGroup(R"("group_size": 48, "num_bits": 4, "strategy": "group", "symmetric": true, )"
                                R"("type": "int")"),
            "[]", "quantization_config config_groups group_0 weights is 4-bit integers in groups of 48"},
           {dense, integerGroup(R"("group_size": 128, "num_bits": 4, "strategy": "tensor", "symmetric": true, )"
                                R"("type": "int")"),
            "[]", "quantization_config config_groups group_0 is pack-quantized: int 4-bit by tensor in groups of 128"},
           {dense, integerGroup(R"("group_size": 32, "num_bits": 4, "strategy": "group", "symmetric": false, )"
                                R"("type": "float")",
                                R"("format": "mxfp4-pack-quantized", )"),
            "[]", "quantization_config config_groups group_0 is asymmetric or ordered by activation groups"},
           {dense, nvfp4Group(R"(["Linear"])", R"("group_size": 32)"), "[]",
            "quantization_config config_groups group_1 is nvfp4-pack-quantized: float 4-bit by tensor_group in "
            "groups of 32"},
           {dense, nvfp4Group(R"(["Linear"])", R"("group_size": 16, "actorder": "group")"), "[]",
            "quantization_config config_groups group_1 is asymmetric or ordered by activation groups"},
           {dense, fp8Blocks("[64, 64]"), "[]",
            "quantization_config config_groups group_0 is float-quantized: float 8-bit by block; compressed-tensors "
            "weights load as NVFP4 (nvfp4-pack-quantized: float 4-bit by tensor_group in groups of 16), FP8 "
            "(float-quantized: float 8-bit by channel, tensor or block of [128, 128]), MXFP4 or MXFP8"},
           // compressed-tensors' alias of actorder group.
           {dense, nvfp4Group(R"(["Linear"])", R"("group_size": 16, "actorder": "dynamic")"), "[]",
            "quantization_config config_groups group_1 is asymmetric or ordered by activation groups"},
       })
    refuses(compressedTensors(refused.model, refused.groups, refused.ignore), refused.error,
            "a compressed-tensors quantization was accepted with " + refused.groups);
  // Its transforms (QuIP's and SpinQuant's Hadamard rotations): one at a weight's input or output is in the values
  // stored; one at a module's input or output, or at attention's queries or keys, runs at inference, which Splash
  // does not, so it is refused. compressed-tensors 0.17 writes an empty transform_config into every config.
  const auto transformed = [&](std::string_view transform) {
    return withQuantizationConfig(
        dense, R"({"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {)" +
                   integerGroup(R"("group_size": 128, "num_bits": 4, "strategy": "group", "symmetric": true, )"
                                R"("type": "int")") +
                   R"(}, "ignore": ["lm_head"], "sparsity_config": {}, "transform_config": )" +
                   std::string(transform) + "}");
  };
  for (const std::string_view accepted :
       {R"({})", R"(null)",
        R"({"config_groups": {"u": {"type": "hadamard", "apply": [{"targets": ["Linear"], "location": )"
        R"("weight_input", "inverse": true}, {"targets": ["Linear"], "location": "weight_output"}]}}})"})
    static_cast<void>(inspect(transformed(accepted)));
  for (const auto &[transform, error] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
           {R"({"config_groups": {"v": {"type": "hadamard", "apply": [{"targets": ["re:.*down_proj$"], )"
            R"("location": "weight_input"}, {"targets": ["re:.*down_proj$"], "location": "input", )"
            R"("inverse": true}]}}})",
            "quantization_config transform_config config_groups v is a hadamard transform at input; Splash loads "
            "transforms at a weight's input or output (weight_input, weight_output), which its stored values hold"},
           {R"({"config_groups": {"r3": {"type": "random-hadamard", "apply": [{"targets": ["re:.*self_attn$"], )"
            R"("location": "q_attn"}]}}})",
            "quantization_config transform_config config_groups r3 is a random-hadamard transform at q_attn"},
           {R"({"config_groups": {"u": {"type": "hadamard", "apply": [{"targets": ["Linear"]}]}}})",
            "quantization_config transform_config config_groups u apply location"},
           {R"([1])", "quantization_config transform_config must be an object"},
       })
    refuses(transformed(transform), error,
            "a compressed-tensors quantization was accepted with transform_config " + std::string(transform));
  // transformers' fine-grained FP8, as Qwen's FP8 releases state it: E4M3 in
  // 128 x 128 blocks, its scales float or ue8m0, the block size stated or
  // not (transformers' default) or null (a scale per tensor). Another block
  // size, value format or scale format is refused.
  const auto fineGrained = [&](const SourceModel &model, std::string_view quantization) {
    return withQuantizationConfig(model, R"({"quant_method": "fp8", )" + std::string(quantization) + "}");
  };
  for (const auto &[model, accepted] : std::initializer_list<std::pair<const SourceModel &, std::string_view>>{
           {dense, R"("activation_scheme": "dynamic", "fmt": "e4m3", "weight_block_size": [128, 128], )"
                   R"("modules_to_not_convert": ["lm_head", "model.visual.blocks.0.attn.proj"])"},
           {moe, R"("weight_per_tensor": false, "act_per_tensor": false, "activation_scheme": "dynamic", )"
                 R"("weight_block_size": [128, 128])"},
           {dense, R"("activation_scheme": "dynamic")"},
           {dense, R"("weight_block_size": null, "scale_fmt": "float")"},
           {dense, R"("weight_block_size": [128, 128], "scale_fmt": "ue8m0")"},
       })
    static_cast<void>(inspect(fineGrained(model, accepted)));
  struct RefusedFineGrained final {
    std::string_view quantization, error;
  };
  for (const RefusedFineGrained &refused : std::initializer_list<RefusedFineGrained>{
           {R"("weight_block_size": [64, 64])",
            "quantization_config weight_block_size must be [128, 128]; fine-grained FP8 loads in blocks of 128 x 128"},
           {R"("weight_block_size": [1, 128])", "quantization_config weight_block_size must be [128, 128]"},
           {R"("weight_block_size": 128)", "quantization_config weight_block_size must be [128, 128]"},
           {R"("fmt": "e5m2")", "quantization_config fmt is e5m2; fine-grained FP8 loads E4M3 weights"},
           {R"("scale_fmt": "e4m3")", "quantization_config scale_fmt is e4m3; fine-grained FP8 loads scales of float "
                                      "or ue8m0"},
       })
    refuses(fineGrained(dense, refused.quantization), refused.error,
            "a fine-grained FP8 quantization was accepted with " + std::string(refused.quantization));
  // GPTQ, as Qwen's Qwen3.5-122B-A10B-GPTQ-Int4 (AutoGPTQ's) and GPTQModel's releases state it: 4 or 8 bits in
  // groups of a multiple of 32 or of whole rows (-1), its v1 checkpoint format, columns in their stored order unless
  // its groups are static, and a dynamic entry of its own bits and group size or leaving modules unquantized.
  const auto gptq = [&](const SourceModel &model, std::string_view quantization) {
    return withQuantizationConfig(model, R"({"quant_method": "gptq", )" + std::string(quantization) + "}");
  };
  for (const std::string_view accepted : {
           R"("bits": 4, "group_size": 128, "damp_percent": 0.01, "desc_act": false, "static_groups": false, )"
           R"("sym": true, "true_sequential": true, "dynamic": {"-:.*shared_expert.*": {}}, )"
           R"("modules_to_not_convert": [])",
           R"("bits": 4, "checkpoint_format": "gptq", "desc_act": false, "format": "gptq", "group_size": 32, )"
           R"("lm_head": false, "dynamic": {"+:.*down_proj.*": {"bits": 8, "group_size": 32}}, "sym": true)",
           R"("bits": 8, "checkpoint_format": "gptq", "desc_act": false, "group_size": 32, "sym": false)",
           R"("bits": 4, "group_size": -1, "desc_act": true, "sym": true)",
           R"("bits": 4, "group_size": 128, "desc_act": true, "static_groups": true, "sym": true)",
           R"("bits": 4, "group_size": 128, "desc_act": false, "dynamic": {"+:.*layers\\.0\\..*": )"
           R"({"desc_act": true, "static_groups": true}, "+:.*down_proj.*": {"desc_act": true, "group_size": -1}})"})
    static_cast<void>(inspect(gptq(dense, accepted)));
  struct RefusedMethod final {
    std::string quantization;
    std::string_view error;
  };
  for (const RefusedMethod &refused : std::initializer_list<RefusedMethod>{
           {R"("bits": 4, "group_size": 128, "checkpoint_format": "gptq_v2")",
            "quantization_config checkpoint_format is gptq_v2; GPTQ weights load in its v1 format (gptq)"},
           {R"("bits": 4, "group_size": 128, "desc_act": true)", "quantization_config desc_act: GPTQ ordered by "
                                                                 "activation groups its columns out of order"},
           {R"("bits": 3, "group_size": 128)", "quantization_config is 3-bit integers in groups of 128"},
           {R"("bits": 4, "group_size": 16)", "quantization_config is 4-bit integers in groups of 16"},
           {R"("bits": 4, "group_size": 128, "dynamic": {"+:.*down_proj.*": {"bits": 2}})",
            "quantization_config dynamic +:.*down_proj.* is 2-bit integers in groups of 128"},
           // A dynamic entry's own act order, or the checkpoint's under a group size of its own, as GPTQModel
           // applies to the modules the entry matches.
           {R"("bits": 4, "group_size": 128, "desc_act": false, "dynamic": {"+:.*layers\\.0\\..*": {"desc_act": true}})",
            "quantization_config dynamic +:.*layers\\.0\\..* desc_act: GPTQ ordered by activation groups its columns "
            "out of order"},
           {R"("bits": 4, "group_size": -1, "desc_act": true, "dynamic": {"+:.*down_proj.*": {"group_size": 128}})",
            "quantization_config dynamic +:.*down_proj.* desc_act: GPTQ ordered by activation groups"},
           {R"("bits": 4, "group_size": 128, "dynamic": {"+:.*down_proj.*": {"desc_act": "yes"}})",
            "quantization_config dynamic +:.*down_proj.* desc_act"},
       })
    refuses(gptq(dense, refused.quantization), refused.error,
            "a GPTQ quantization was accepted with " + refused.quantization);
  // AWQ (AutoAWQ's), as QuantTrio's and cyankiwi's releases state it: 4 bits, GEMM, with zero points.
  const auto awq = [&](const SourceModel &model, std::string_view quantization) {
    return withQuantizationConfig(model, R"({"quant_method": "awq", )" + std::string(quantization) + "}");
  };
  static_cast<void>(inspect(awq(moe, R"("bits": 4, "group_size": 128, "version": "gemm", "zero_point": true, )"
                                     R"("modules_to_not_convert": ["mlp.gate", "shared_expert"])")));
  static_cast<void>(inspect(awq(dense, R"("zero_point": true, "group_size": 32, "bits": 4, "version": "GEMM")")));
  for (const RefusedMethod &refused : std::initializer_list<RefusedMethod>{
           {R"("bits": 4, "group_size": 128, "version": "gemv", "zero_point": true)",
            "quantization_config version is gemv; AWQ weights load in its GEMM packing (gemm)"},
           {R"("bits": 4, "group_size": 128, "version": "gemm", "zero_point": false)",
            "quantization_config zero_point is false"},
           {R"("bits": 8, "group_size": 128, "version": "gemm", "zero_point": true)",
            "quantization_config is 8-bit AWQ"},
       })
    refuses(awq(dense, refused.quantization), refused.error,
            "an AWQ quantization was accepted with " + refused.quantization);
  // AutoRound (Intel's), as its Qwen3.5-122B-A10B and Flash-Next W4A16 releases state it: integers packed as
  // GPTQ's or AWQ's, an extra_config entry its own bits, 16 leaving a module unquantized.
  const auto autoRound = [&](const SourceModel &model, std::string_view quantization) {
    return withQuantizationConfig(model, R"({"quant_method": "auto-round", )" + std::string(quantization) + "}");
  };
  for (const std::string_view accepted : {
           R"("autoround_version": "0.12.0", "bits": 4, "data_type": "int", "group_size": 128, )"
           R"("packing_format": "auto_round:auto_gptq", "sym": true, "extra_config": )"
           R"({"model.language_model.layers.0.mlp.shared_expert.down_proj": {"bits": 16, "data_type": "float"}, )"
           R"("model.language_model.layers.1.mlp.down_proj": {"bits": 8, "group_size": 128}})",
           R"("bits": 4, "group_size": 128, "packing_format": "auto_round:auto_awq", "sym": false)",
           R"("bits": 4, "group_size": 128, "sym": true)"})
    static_cast<void>(inspect(autoRound(dense, accepted)));
  for (const RefusedMethod &refused : std::initializer_list<RefusedMethod>{
           {R"("bits": 8, "group_size": 32, "data_type": "mx_fp", "packing_format": "auto_round:auto_gptq")",
            "quantization_config is mx_fp; AutoRound weights load as integers (int)"},
           {R"("bits": 4, "group_size": 128, "packing_format": "auto_round:fp8")",
            "quantization_config packing_format is auto_round:fp8"},
           {R"("bits": 4, "group_size": 128, "extra_config": {"lm_head": {"bits": 2}})",
            "quantization_config extra_config lm_head is 2-bit integers in groups of 128"},
       })
    refuses(autoRound(dense, refused.quantization), refused.error,
            "an AutoRound quantization was accepted with " + refused.quantization);
}

// The vision tower the record names is the family's, over RGB patches of two
// frames, without deepstack layers; a text-only installation reads none.
void testVisionConfig(const std::filesystem::path &fixtures) {
  const SourceModel text = mlxModel(fixtures, "qwen3.8-27b");
  require(!inspect(text.with(&SourceModel::config, R"("vision_config")", R"("unused")")).hasVision(),
          "a text-only installation read the vision config");
  const SourceModel vision = text.with(&SourceModel::record, R"("none")", R"("safetensors")");
  struct Refused final {
    std::string_view from, to, error;
  };
  for (const Refused &refused : std::initializer_list<Refused>{
           {R"("vision_config")", R"("unused")", "vision config must be an object"},
           {R"("out_hidden_size": 5120)", R"("out_hidden_size": 2048)",
            "vision config out_hidden_size mismatch"},
           {R"("in_channels": 3)", R"("in_channels": 4)", "vision config in_channels mismatch"},
           {R"("hidden_act": "gelu_pytorch_tanh")", R"("hidden_act": "gelu")", "vision config hidden_act mismatch"},
           {R"("deepstack_visual_indexes": [])", R"("deepstack_visual_indexes": [8])",
            "vision deepstack layers are unsupported"},
       })
    refuses(vision.with(&SourceModel::config, refused.from, refused.to), refused.error,
            "a vision config was accepted with " + std::string(refused.to));
}

// A GGUF MoE target is served by the routed experts its config states, which
// the installer derives from the header, fewer than its family's in a pruned
// release: a multiple of 8 from the experts each token takes to the family's
// (ggufRoutedExperts). Every other dimension stays the family's, and a config
// without the count, which an earlier release derived, states the family's.
// An MLX target's count is the family's.
void testPrunedExperts(const std::filesystem::path &fixtures) {
  // The family's layout with `experts` routed experts.
  const auto withExperts = [](auto layout, uint32_t experts) -> model::TargetLayout {
    layout.experts = experts;
    return layout;
  };
  const SourceModel flash =
      mlxModel(fixtures, "qwen3.8-flash-next").with(&SourceModel::record, R"("mlx-affine")", R"("gguf")");
  const auto flashWith = [&](uint32_t experts) {
    return flash.with(&SourceModel::config, R"("num_experts": 512)",
                      R"("num_experts": )" + std::to_string(experts));
  };
  const model::ModelDescriptor pruned = inspect(flashWith(256));
  require(pruned.valid() && pruned.target == withExperts(model::Qwen4ExpLayout{}, 256) &&
              pruned.draft == test::flashNextDraft(),
          "a pruned Qwen3.8-Flash-Next GGUF was not described as its family with its experts");
  for (const uint32_t experts : {16U, 512U})
    require(inspect(flashWith(experts)).target == withExperts(model::Qwen4ExpLayout{}, experts),
            "a Qwen3.8-Flash-Next GGUF of " + std::to_string(experts) + " experts was not served by them");
  require(inspect(flash.with(&SourceModel::config, R"("num_experts": 512,)", "")).target ==
              model::TargetLayout{model::Qwen4ExpLayout{}},
          "a GGUF config without its experts did not state the family's");
  for (const uint32_t experts : {8U, 12U, 520U})
    refuses(flashWith(experts),
            "(text config num_experts: GGUF " + std::to_string(experts) +
                ", Qwen3.8-Flash-Next a multiple of 8 from 16 to 512)",
            "a Qwen3.8-Flash-Next GGUF of " + std::to_string(experts) + " experts was accepted");
  refuses(flash.with(&SourceModel::config, R"("num_experts": 512)", R"("num_experts": true)"),
          "text config num_experts must be a number", "a GGUF config's experts were read from a boolean");
  // Qwen3.6-35B-A3B's, by its own experts and the experts each token takes.
  SourceModel moe = mlxModel(fixtures, "qwen3.6-35b-a3b").with(&SourceModel::record, R"("mlx-affine")", R"("gguf")");
  moe.config = kMoeGgufConfig;
  const auto moeWith = [&](uint32_t experts) {
    return moe.with(&SourceModel::config, R"("num_experts":256)", R"("num_experts":)" + std::to_string(experts));
  };
  for (const uint32_t experts : {8U, 128U})
    require(inspect(moeWith(experts)).target == withExperts(model::Qwen3_6MoeLayout{}, experts),
            "a Qwen3.6-35B-A3B GGUF of " + std::to_string(experts) + " experts was not served by them");
  refuses(moeWith(264), "(text config num_experts: GGUF 264, Qwen3.6-35B-A3B a multiple of 8 from 8 to 256)",
          "a Qwen3.6-35B-A3B GGUF of more experts than its family's was accepted");
  refuses(mlxModel(fixtures, "qwen3.6-35b-a3b")
              .with(&SourceModel::config, R"("num_experts": 256)", R"("num_experts": 128)"),
          "text config num_experts mismatch: safetensors 128, runtime 256",
          "an MLX target of other experts than its family's was accepted");
}

// A GGUF target's headers as the installer copies them before any download:
// the metadata of each part, the first's describing the model, and the
// tensors of each, without data.
struct GgufHeaders final {
  std::vector<std::vector<test_gguf::Key>> keys;
  std::vector<std::vector<test_gguf::Tensor>> tensors;

  // These headers with `key` in place of the first part's key of its name,
  // or added.
  [[nodiscard]] GgufHeaders with(test_gguf::Key key) const {
    GgufHeaders result = *this;
    std::vector<test_gguf::Key> &keys = result.keys.front();
    const auto found =
        std::find_if(keys.begin(), keys.end(), [&](const test_gguf::Key &k) { return k.name == key.name; });
    if (found == keys.end()) keys.push_back(std::move(key));
    else *found = std::move(key);
    return result;
  }
  // These headers with `change` applied to every tensor, but those it
  // returns false for, which are left out.
  template <class Change> [[nodiscard]] GgufHeaders changed(Change change) const {
    GgufHeaders result = *this;
    for (auto &part : result.tensors) {
      std::vector<test_gguf::Tensor> kept;
      for (test_gguf::Tensor &tensor : part)
        if (change(tensor)) kept.push_back(std::move(tensor));
      part = std::move(kept);
    }
    return result;
  }
  // These headers split into `count` parts, as GGUF's split files store
  // them: every part's split keys, the first part's other keys, the tensors
  // dealt to the parts in turn.
  [[nodiscard]] GgufHeaders split(uint16_t count) const {
    GgufHeaders result;
    const std::vector<test_gguf::Tensor> &all = tensors.front();
    for (uint16_t part = 0; part < count; ++part) {
      std::vector<test_gguf::Key> partKeys = part ? std::vector<test_gguf::Key>{} : keys.front();
      for (test_gguf::Key &key : test_gguf::splitKeys(part, count, int32_t(all.size())))
        partKeys.push_back(std::move(key));
      result.keys.push_back(std::move(partKeys));
      result.tensors.emplace_back();
      for (size_t index = part; index < all.size(); index += count) result.tensors.back().push_back(all[index]);
    }
    return result;
  }
};

// The headers of a GGUF of the target `layout` describes: its metadata
// (gguf_fixtures::metadata) and its tensors, Q8_0 where the planner reads a
// format and F32 elsewhere.
GgufHeaders ggufHeaders(const model::QwenTargetDimensions &layout, uint32_t head = gguf_fixtures::kQ8_0) {
  gguf_fixtures::TensorTypes types;
  for (const char *name :
       {"token_embd.weight", "output.weight", "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight",
        "ffn_down.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
        "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "hc_attn_down.weight",
        "hc_attn_up.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "output_hc_down.weight",
        "output_hc_up.weight", "ple_key.weight", "ple_value.weight", "per_layer_token_embd.weight"})
    types[name] = gguf_fixtures::kQ8_0;
  types["output.weight"] = head;
  return {{gguf_fixtures::metadata(layout)}, {gguf_fixtures::tensorTable(layout, types)}};
}

// The headers of a released GGUF a family's fixtures hold
// (dev/tests/fixtures/model-configs/<family>): its metadata
// (gguf-metadata.json, each number a U32 or, written with a fraction or an
// exponent, an F32) and its tensor table (gguf-tensors.json, a tensor's ggml
// type and extents, innermost first).
GgufHeaders releasedGgufHeaders(const std::filesystem::path &family) {
  const auto json = [&](const char *name) {
    const auto bytes = test::readFile(family / name);
    NSDictionary *object = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:bytes.data()
                                                                                   length:bytes.size()]
                                                           options:0
                                                             error:nil];
    require([object isKindOfClass:[NSDictionary class]], (family / name).string() + " is not a JSON object");
    return object;
  };
  const auto sorted = [](NSDictionary *object) {
    return [object.allKeys sortedArrayUsingSelector:@selector(compare:)];
  };
  NSDictionary *metadata = json("gguf-metadata.json"), *tensors = json("gguf-tensors.json");
  std::vector<test_gguf::Key> keys;
  for (NSString *name in sorted(metadata)) {
    id value = metadata[name];
    if ([value isKindOfClass:[NSString class]])
      keys.push_back(test_gguf::stringKey(name.UTF8String, [value UTF8String]));
    else if (CFNumberIsFloatType((__bridge CFNumberRef)value))
      keys.push_back(test_gguf::float32Key(name.UTF8String, [value floatValue]));
    else
      keys.push_back(test_gguf::uint32Key(name.UTF8String, [value unsignedIntValue]));
  }
  std::vector<test_gguf::Tensor> table;
  for (NSString *name in sorted(tensors)) {
    NSArray *entry = tensors[name];
    const std::string type = [entry[0] UTF8String];
    const auto found =
        std::ranges::find_if(model::kGgmlTypes, [&](const auto &known) { return known.second.name == type; });
    require(found != model::kGgmlTypes.end(), "a released GGUF's tensor is of an unknown type " + type);
    std::vector<uint64_t> dims;
    for (NSNumber *extent in entry[1]) dims.push_back(extent.unsignedLongLongValue);
    table.push_back({name.UTF8String, std::move(dims), found->first, {}});
  }
  return {{std::move(keys)}, {std::move(table)}};
}

// The installer's check before any weight download (the engine's
// model-check): the family of a target's configuration, alone while its
// draft is not chosen and then with the draft's, by the rules a start
// applies, a GGUF's with the headers it copied, which the planner plans the
// target from as at every start. It refuses the fine-tunes an installer's
// narrower copy of those rules let through.
void testConfigurationCheck(const std::filesystem::path &fixtures) {
  const test::TemporaryDirectory directory("splash-model-check");
  uint32_t checks = 0;
  // Whether the last check found weights --weights auto loads otherwise.
  std::optional<model::gguf::WeightModes> weights;
  const auto check = [&](std::string_view targetFormat, std::string_view visionFormat, std::string_view config,
                         const std::optional<GgufHeaders> &headers, std::optional<std::string_view> draft) {
    // Each check's files in a directory of their own.
    const std::filesystem::path root = directory.path() / std::to_string(++checks);
    std::filesystem::create_directory(root);
    test::writeFile(root / "config.json", config);
    std::optional<std::filesystem::path> headerDirectory, draftConfig;
    if (headers) {
      std::filesystem::create_directory(headerDirectory.emplace(root / "target"));
      const size_t parts = headers->keys.size();
      for (size_t part = 0; part < parts; ++part) {
        const std::string name =
            parts == 1 ? "model.gguf"
                       : "model-0000" + std::to_string(part + 1) + "-of-0000" + std::to_string(parts) + ".gguf";
        test::writeFile(*headerDirectory / name, test_gguf::file(headers->keys[part], headers->tensors[part]));
      }
    }
    if (draft) test::writeFile(draftConfig.emplace(root / "draft.json"), *draft);
    weights.reset();
    return std::string(model::inspectSourceConfiguration(targetFormat, visionFormat, root / "config.json",
                                                         headerDirectory, draftConfig, &weights));
  };
  const SourceModel dense = mlxModel(fixtures, "qwen3.8-27b");
  const SourceModel moe = mlxModel(fixtures, "qwen3.6-35b-a3b");
  require(check("mlx-affine", "safetensors", dense.config, std::nullopt, dense.draft) == "Qwen3.8-27B" &&
              check("mlx-affine", "safetensors", moe.config, std::nullopt, moe.draft) == "Qwen3.6-35B-A3B",
          "a family's configuration was not found to be its family");
  // Before its draft is chosen, the target alone; then the draft must be the
  // family's.
  require(check("mlx-affine", "none", moe.config, std::nullopt, std::nullopt) == "Qwen3.6-35B-A3B",
          "a target without its draft was refused");
  rejects([&] { static_cast<void>(check("mlx-affine", "none", moe.config, std::nullopt, dense.draft)); },
          "draft config hidden_size mismatch: checkpoint 5120, runtime 2048", "another family's draft was accepted");
  // A GGUF's config with the headers the installer copies, which the planner
  // checks as in the GGUF at every start: what the config does not hold,
  // such as the RoPE scaling, the epsilon, the FFN widths, the experts each
  // token takes and every tensor.
  const GgufHeaders denseHeaders = ggufHeaders(model::Qwen3_8Layout{});
  const GgufHeaders moeHeaders = ggufHeaders(model::Qwen3_6MoeLayout{});
  require(check("gguf", "none", kDenseGgufConfig, denseHeaders, dense.draft) == "Qwen3.8-27B" &&
              check("gguf", "none", kMoeGgufConfig, moeHeaders, std::nullopt) == "Qwen3.6-35B-A3B",
          "a GGUF's derived config and headers were not found to be its family");
  // A GGUF none of whose tensors is 16-bit loads the same under either
  // --weights, in as many bytes; one with a BF16 head does not: its head's
  // planes take BF16's 516 bytes a 256-value block as stored and Q8_0's 34 a
  // 32-value block under auto, each plane in whole weight-file alignments; a
  // checkpoint's weights the check does not read.
  require(weights && !weights->differ && weights->originalBytes == weights->autoBytes,
          "a GGUF of quantized tensors was found to load otherwise under --weights auto");
  const model::Qwen3_8Layout denseLayout;
  const auto headPlanes = [&](uint32_t format) {
    const model::GgufPlaneBytes planes =
        model::ggufPlaneBytes(kQuantFormats[format], denseLayout.vocabularySize, denseLayout.hiddenSize);
    return planes.plane0 + planes.plane1 + planes.meta;
  };
  const uint64_t headBytes = headPlanes(GGUF_FMT_BF16) - headPlanes(GGUF_FMT_Q80);
  const auto bf16Head = [&] {
    return weights && weights->differ && weights->originalBytes > weights->autoBytes &&
           weights->originalBytes - weights->autoBytes + 3 * model::kWeightFileAlignment > headBytes &&
           weights->originalBytes - weights->autoBytes < headBytes + 3 * model::kWeightFileAlignment;
  };
  require(check("gguf", "none", kDenseGgufConfig, ggufHeaders(model::Qwen3_8Layout{}, gguf_fixtures::ggmlType("BF16")),
                std::nullopt) == "Qwen3.8-27B" &&
              bf16Head(),
          "a GGUF with a BF16 head was not found to load otherwise under --weights auto");
  require(check("mlx-affine", "none", moe.config, std::nullopt, std::nullopt) == "Qwen3.6-35B-A3B" && !weights,
          "a checkpoint's check named what --weights auto does to weights it did not read");
  // A safetensors target with its shards' headers alone, as the installer
  // reads them before any download: an MLX Qwen3.8-27B 4-bit in groups of 64
  // (test::mlxTargetTensors), planned as every start plans its checkpoint,
  // which loads the same under either --weights, or with its head BF16 does
  // not; one that lacks a tensor is refused, naming it, as its start would
  // refuse it.
  const auto shards = [&](const std::vector<test::SyntheticTensor> &tensors) {
    const std::filesystem::path root = directory.path() / std::to_string(++checks), target = root / "target";
    std::filesystem::create_directories(target);
    test::writeFile(root / "config.json", dense.config);
    test::writeSyntheticHeader(target / "model.safetensors", tensors);
    weights.reset();
    return std::string(
        model::inspectSourceConfiguration("mlx-affine", "none", root / "config.json", target, std::nullopt, &weights));
  };
  const auto fourBit = [](const std::string &) { return std::pair{4u, 64u}; };
  std::vector<test::SyntheticTensor> checkpoint = test::mlxTargetTensors(model::Qwen3_8Layout{}, fourBit);
  require(shards(checkpoint) == "Qwen3.8-27B" && weights && !weights->differ &&
              weights->originalBytes == weights->autoBytes,
          "a checkpoint's headers were not found to plan as its family's");
  std::vector<test::SyntheticTensor> unquantizedHead;
  for (const test::SyntheticTensor &tensor : checkpoint)
    if (!tensor.name.starts_with("language_model.lm_head."))
      unquantizedHead.push_back(tensor);
    else if (tensor.name.ends_with(".weight"))
      unquantizedHead.push_back({tensor.name, "BF16", {tensor.shape[0], tensor.shape[1] * 8}});
  require(shards(unquantizedHead) == "Qwen3.8-27B" && bf16Head(),
          "a checkpoint with a BF16 head was not found to load otherwise under --weights auto");
  std::erase_if(checkpoint, [](const test::SyntheticTensor &tensor) {
    return tensor.name.starts_with("language_model.model.layers.3.self_attn.o_proj.");
  });
  rejects([&] { static_cast<void>(shards(checkpoint)); },
          "safetensors weights this build cannot load: missing source tensor: "
          "language_model.model.layers.3.self_attn.o_proj.weight",
          "a checkpoint's headers lacking a projection were accepted");

  // The 35B shared expert's down projection has 512 inputs. Both 128 and
  // 160 give four scale columns, but only 128 gives four full groups.
  const std::string module = "language_model.model.layers.0.mlp.shared_expert.down_proj";
  auto partial = test::mlxTargetTensors(model::Qwen3_6MoeLayout{}, fourBit);
  std::erase_if(partial, [&](const auto &tensor) { return tensor.name.starts_with(module + "."); });
  const auto packed = [&](std::string_view bits, std::string_view group, std::string_view symmetric) {
    return withQuantizationConfig(moe,
        R"({"quant_method":"compressed-tensors","format":"pack-quantized","config_groups":{"g":{"targets":["Linear"],)"
        R"("weights":{"type":"int","strategy":"group","num_bits":)" + std::string(bits) +
        R"(,"group_size":)" + std::string(group) + R"(,"symmetric":)" + std::string(symmetric) + "}}}}");
  };
  const auto integer = [&](const SourceModel &source) {
    const auto root = directory.path() / std::to_string(++checks);
    std::filesystem::create_directories(root / "target");
    test::writeFile(root / "config.json", source.config);
    test::writeSyntheticHeader(root / "target" / "model.safetensors", partial);
    std::optional<model::gguf::WeightModes> modes;
    static_cast<void>(model::inspectSourceConfiguration("mlx-affine", "none", root / "config.json", root / "target",
                                                         std::nullopt, &modes));
    return modes.value().originalBytes;
  };
  const size_t original = partial.size();
  partial.push_back({module + ".weight_packed", "I32", {2048, 64}});
  partial.push_back({module + ".weight_scale", "BF16", {2048, 4}});
  partial.push_back({module + ".weight_shape", "I64", {2}});
  const auto symmetric = packed("4", "128", "true"), asymmetric = packed("4", "128", "false");
  const uint64_t full = integer(symmetric);
  require(integer(packed("4", "160", "true")) > full, "a short integer group planned the wrong number of scales");
  const auto mismatch = [&](const SourceModel &source, std::string_view reason = "has no matching integer packing") {
    rejects([&] { integer(source); }, module + " " + std::string(reason),
            "a packed projection was accepted despite a conflict: " + std::string(reason));
  };
  const auto wrongIndex = [&](const SourceModel &source, const std::string &suffix) {
    partial.push_back({module + suffix, "I32", {512}});
    mismatch(source, "has a column index of another packing");
    partial.pop_back();
  };
  wrongIndex(symmetric, ".g_idx");
  mismatch(asymmetric, "zero points disagree");
  refuses(packed("4", "128", "null"), "weights symmetric must be true or false", "an unspecified zero was assumed");
  const auto named = symmetric.with(&SourceModel::config, R"("targets":["Linear"])",
                                   R"("targets":["language_model.model.layers.0.mlp.shared_expert.down_proj"])");
  require(integer(named) == full, "a named integer target did not match its module");
  mismatch(named.with(&SourceModel::config, "shared_expert.down_proj", "shared_expert.gate_proj"));
  partial.push_back({module + ".qzeros", "I32", {4, 256}});
  mismatch(symmetric, "mixes weight or zero point packings");
  partial.pop_back();
  mismatch(packed("8", "128", "true"));
  mismatch(packed("4", "64", "true"));
  mismatch(withQuantizationConfig(moe, "null"));
  partial.push_back({module + ".weight_zero_point", "I32", {256, 4}});
  require(integer(asymmetric) == full, "an explicit zero point changed the number of native groups");
  mismatch(symmetric, "zero points disagree");

  partial.resize(original);
  partial.push_back({module + ".qweight", "I32", {64, 2048}});
  partial.push_back({module + ".scales", "F16", {4, 2048}});
  partial.push_back({module + ".qzeros", "I32", {4, 256}});
  const auto gptq = withQuantizationConfig(moe, R"({"quant_method":"gptq","bits":4,"group_size":128})");
  const auto awq = withQuantizationConfig(
      moe, R"({"quant_method":"awq","bits":4,"group_size":128,"version":"gemm","zero_point":true})");
  require(integer(gptq) == full, "a GPTQ projection did not load in its declared groups");
  const auto fixed = gptq.with(&SourceModel::config, R"("bits":4)", R"("bits":4,"sym":true)");
  require(integer(fixed) == full, "symmetric GPTQ did not accept a stored zero tensor");
  refuses(fixed.with(&SourceModel::config, R"("sym":true)", R"("sym":1)"), "sym must be true or false",
          "an invalid GPTQ zero convention was accepted");
  wrongIndex(gptq, ".weight_g_idx");
  refuses(gptq.with(&SourceModel::config, R"("group_size":128)", R"("group_size":128.5)"), "must be a whole number",
          "a fractional group size was rounded down");
  const auto dynamic = withQuantizationConfig(
      moe, R"({"quant_method":"gptq","bits":8,"group_size":128,"dynamic":{"+:.*down_proj$":{"bits":4,"group_size":128}}})");
  require(integer(dynamic) == full, "a declared dynamic packing did not match");
  const auto ambiguous = dynamic.with(&SourceModel::config, R"("bits":8,"group_size":128)",
                                      R"("bits":4,"group_size":160)");
  mismatch(ambiguous, "holds 4 groups of 512 columns");
  partial.push_back({module + ".g_idx", "I32", {512}});
  require(integer(ambiguous) > full, "an index disambiguating 128 and 160 did not allow 32-column blocks");
  const auto inherited = ambiguous.with(&SourceModel::config, R"("dynamic")", R"("sym":true,"dynamic")");
  require(integer(inherited) > full, "a dynamic GPTQ scheme did not inherit sym");
  mismatch(inherited.with(&SourceModel::config, R"("bits":4,"group_size":128)", R"("bits":4,"group_size":128,"sym":false)"),
           "zero points disagree");
  partial.pop_back();
  const auto rounded = withQuantizationConfig(
      moe, R"({"quant_method":"auto-round","bits":8,"group_size":128,"extra_config":{)"
           R"("language_model.model.layers.0.mlp.shared_expert.down_proj":{"bits":4}}})");
  require(integer(rounded) == full, "a named AutoRound packing did not match");
  mismatch(rounded.with(&SourceModel::config, "shared_expert.down_proj", "shared_expert.gate_proj"));
  const auto pattern = rounded.with(&SourceModel::config, module, ".*down_proj$");
  require(integer(pattern) == full, "an AutoRound pattern with a distinct packing did not match");
  const auto mixed = withQuantizationConfig(
      moe, R"({"quant_method":"auto-round","bits":4,"group_size":128,"extra_config":{".*down_proj$":{"group_size":160}}})");
  mismatch(mixed, "holds 4 groups of 512 columns");
  partial.push_back({module + ".g_idx", "I32", {512}});
  require(integer(mixed) > full, "an AutoRound pattern's group boundary was lost despite its index");
  partial.pop_back();
  const auto literal = mixed.with(&SourceModel::config, R"("extra_config":{)",
                                  R"("extra_config":{"language_model.model.layers.0.mlp.shared_expert.down_proj":{"group_size":128},)");
  require(integer(literal) == full, "a pattern displaced a literal AutoRound override");
  mismatch(rounded.with(&SourceModel::config, R"("bits":4)", R"("bits":16)"));
  mismatch(awq);
  mismatch(symmetric);
  mismatch(withQuantizationConfig(moe, "null"));
  mismatch(withQuantizationConfig(moe,
      R"({"quant_method":"gptq","bits":4,"group_size":128,"checkpoint_format":"gptq_v2"})")
               .with(&SourceModel::config, R"("unused": {)", R"("quantization": {)"));
  partial[original].shape = {512, 256};
  require(integer(awq) == full, "an AWQ projection did not load in its declared groups");
  mismatch(gptq);
  wrongIndex(awq, ".g_idx");
  wrongIndex(awq, ".weight_g_idx");
  partial.push_back({module + ".weight_packed", "I32", {2048, 64}});
  mismatch(awq, "mixes weight or zero point packings");

  // A split GGUF's headers, each part's under its name; a part alone is not
  // the target.
  require(check("gguf", "none", kMoeGgufConfig, moeHeaders.split(3), std::nullopt) == "Qwen3.6-35B-A3B",
          "a split GGUF's headers were not found to be its family");
  GgufHeaders firstPart = moeHeaders.split(2);
  firstPart.keys.pop_back();
  firstPart.tensors.pop_back();
  rejects([&] { static_cast<void>(check("gguf", "none", kMoeGgufConfig, firstPart, std::nullopt)); },
          "the GGUF's split.count does not match its 1 file", "a split GGUF's first part alone was accepted");
  // Qwen3.5-122B-A10B, of the same model type and GGUF architecture as the
  // Qwen3.6-35B-A3B, as its sizes tell; its draft, trained to fill a block
  // of 16, drafts the kernels' eight rows, and a block of fewer is refused.
  // Each family refuses the other's draft.
  const SourceModel largeMoe = mlxModel(fixtures, "qwen3.5-122b-a10b");
  require(check("mlx-affine", "safetensors", largeMoe.config, std::nullopt, largeMoe.draft) == "Qwen3.5-122B-A10B" &&
              check("gguf", "none", kLargeMoeGgufConfig, ggufHeaders(model::kQwen3_5_122BLayout), largeMoe.draft) ==
                  "Qwen3.5-122B-A10B",
          "a Qwen3.5-122B-A10B's configuration was not found to be its family");
  // Qwen's release of it (release-config.json: Qwen/Qwen3.5-122B-A10B's
  // config.json at dc4d348443bc), of BF16 weights, states
  // tie_word_embeddings at its top level alone, where transformers'
  // composite config keeps it: the text model's keys a text_config leaves
  // out are read there, and held to the family's alike; one a text_config
  // states is its own.
  SourceModel release = largeMoe;
  release.config = text(fixtures / "qwen3.5-122b-a10b" / "release-config.json");
  require(check("mlx-affine", "none", release.config, std::nullopt, largeMoe.draft) == "Qwen3.5-122B-A10B",
          "Qwen's Qwen3.5-122B-A10B release config was not found to be its family");
  rejects([&] {
    static_cast<void>(check(
        "mlx-affine", "none",
        release.with(&SourceModel::config, R"("tie_word_embeddings": false)", R"("tie_word_embeddings": true)").config,
        std::nullopt, largeMoe.draft));
  }, "text config tie_word_embeddings must be false", "a release's tied head at its top level was accepted");
  require(check("mlx-affine", "none",
                moe.with(&SourceModel::config, R"("architectures": [)",
                         R"("tie_word_embeddings": true, "architectures": [)")
                    .config,
                std::nullopt, moe.draft) == "Qwen3.6-35B-A3B",
          "a text_config's own tie_word_embeddings did not stand over its config's");
  rejects([&] { static_cast<void>(check("mlx-affine", "none", moe.config, std::nullopt, largeMoe.draft)); },
          "draft config hidden_size mismatch: checkpoint 3072, runtime 2048", "a larger family's draft was accepted");
  rejects([&] { static_cast<void>(check("mlx-affine", "none", largeMoe.config, std::nullopt, moe.draft)); },
          "draft config hidden_size mismatch: checkpoint 2048, runtime 3072", "a smaller family's draft was accepted");
  rejects([&] {
    static_cast<void>(check("mlx-affine", "none", largeMoe.config, std::nullopt,
                            largeMoe.with(&SourceModel::draft, R"("block_size": 16)", R"("block_size": 4)").draft));
  }, "draft config dflash_config block_size is less than the 8 rows a cycle drafts",
          "a draft of a block shorter than the kernels' rows was accepted");
  rejects([&] { static_cast<void>(check("gguf", "none", kDenseGgufConfig, std::nullopt, std::nullopt)); },
          "a GGUF target is checked with its headers", "a GGUF was checked without its headers");
  const auto replaced = [](std::string json, std::string_view from, std::string_view to) {
    const size_t at = json.find(from);
    require(at != std::string::npos, "the config has no " + std::string(from));
    return json.replace(at, from.size(), to);
  };
  // Qwen3.8-Flash-Next from a GGUF: its metadata also states the
  // hyper-connections, the QSA indexer and the PLE n-gram embedding.
  const std::string flashConfig = text(fixtures / "qwen3.8-flash-next" / "config.json");
  const GgufHeaders flashHeaders = ggufHeaders(model::Qwen4ExpLayout{});
  const std::string flashDraft = text(fixtures / "qwen3.8-flash-next" / "draft" / "config.json");
  require(check("gguf", "none", flashConfig, flashHeaders, std::nullopt) == "Qwen3.8-Flash-Next" &&
              check("gguf", "none", flashConfig, flashHeaders, flashDraft) == "Qwen3.8-Flash-Next",
          "Qwen3.8-Flash-Next's GGUF config and headers were not found to be its family");
  rejects([&] { static_cast<void>(check("gguf", "none", flashConfig, flashHeaders, dense.draft)); },
          "draft config hidden_size mismatch: checkpoint 5120, runtime 2560", "another family's draft was accepted");
  // Its draft reads the mean of a layer's streams, which a config states or
  // leaves to the target.
  const auto flashDraftWith = [&](std::string_view to) {
    std::string draft = flashDraft;
    const std::string_view from = R"("target_hidden_reduction": "stream_mean",)";
    return draft.replace(draft.find(from), from.size(), to);
  };
  require(check("gguf", "none", flashConfig, flashHeaders, flashDraftWith("")) == "Qwen3.8-Flash-Next",
          "a Qwen3.8-Flash-Next draft without target_hidden_reduction was refused");
  const std::string otherReduction = flashDraftWith(R"("target_hidden_reduction": "none",)");
  rejects([&] { static_cast<void>(check("gguf", "none", flashConfig, flashHeaders, otherReduction)); },
          "draft config dflash_config target_hidden_reduction mismatch: checkpoint none, runtime stream_mean",
          "a draft of another reduction was accepted");
  const std::string nextMix = flashDraftWith(R"("target_hidden_reduction": "next_layer_mix",)");
  rejects([&] { static_cast<void>(check("gguf", "none", flashConfig, flashHeaders, nextMix)); },
          "draft config dflash_config target_hidden_reduction mismatch: checkpoint next_layer_mix, runtime stream_mean",
          "a Qwen3.8-Flash-Next draft reading the next layer's mix was accepted");
  // mlx-community's MLX checkpoint (its quantization trimmed to a few
  // layers' entries) is the family too, with its vision tower; the GGUF's
  // config, which holds the sizes alone, is no MLX checkpoint's.
  const std::string flashMlxConfig = text(fixtures / "qwen3.8-flash-next" / "mlx-config.json");
  require(check("mlx-affine", "safetensors", flashMlxConfig, std::nullopt, flashDraft) == "Qwen3.8-Flash-Next" &&
              check("mlx-affine", "none", flashMlxConfig, std::nullopt, std::nullopt) == "Qwen3.8-Flash-Next",
          "Qwen3.8-Flash-Next's MLX config was not found to be its family");
  rejects([&] { static_cast<void>(check("mlx-affine", "none", flashConfig, std::nullopt, std::nullopt)); },
          "text config", "Qwen3.8-Flash-Next's GGUF config was accepted as an MLX checkpoint's");
  // Its scalars and its arrays, each layer's QSA compress ratio and the PLE
  // layer, are the planner's.
  std::vector<int32_t> ratios(48, 0);
  for (uint32_t layer = 3; layer < ratios.size(); layer += 4) ratios[layer] = 4;
  std::vector<int32_t> shifted = ratios;
  std::rotate(shifted.begin(), shifted.begin() + 1, shifted.end());
  for (const auto &[key, error] : std::initializer_list<std::pair<test_gguf::Key, std::string_view>>{
           {test_gguf::uint32Key("qwen4exp.hyper_connection.count", 2),
            "GGUF metadata does not match the target: hyper_connection.count 2 (expected 4)"},
           {test_gguf::uint32Key("qwen4exp.attention.indexer.top_k", 1024),
            "GGUF metadata does not match the target: attention.indexer.top_k 1024 (expected 2048)"},
           {test_gguf::int32ArrayKey("qwen4exp.attention.compress_ratios", shifted),
            "GGUF metadata does not match the target: attention.compress_ratios"},
           {test_gguf::int32ArrayKey("qwen4exp.ple.layers", {2}),
            "GGUF metadata does not match the target: ple.layers"}})
    rejects([&] { static_cast<void>(check("gguf", "none", flashConfig, flashHeaders.with(key), std::nullopt)); },
            error, "Qwen3.8-Flash-Next accepted a header the kernels do not compute: " + key.name);
  // One refusal names every mismatch, a scalar's and an array's.
  const GgufHeaders mismatched = flashHeaders.with(test_gguf::uint32Key("qwen4exp.hyper_connection.count", 2))
                                     .with(test_gguf::int32ArrayKey("qwen4exp.ple.layers", {2}));
  rejects([&] { static_cast<void>(check("gguf", "none", flashConfig, mismatched, std::nullopt)); },
          "GGUF metadata does not match the target: hyper_connection.count 2 (expected 4), ple.layers",
          "a header's scalar and array mismatches were not named in one refusal");
  // A pruned release, such as its Coder GGUF of 256 of the 512 routed
  // experts: the config derived from the header states the header's count,
  // which the header and its expert tensors hold it to, and every other value
  // stays the family's.
  model::Qwen4ExpLayout coder;
  coder.experts = 256;
  const std::string coderConfig = replaced(flashConfig, R"("num_experts": 512)", R"("num_experts": 256)");
  require(check("gguf", "none", coderConfig, ggufHeaders(coder), std::nullopt) == "Qwen3.8-Flash-Next" &&
              check("gguf", "none", coderConfig, ggufHeaders(coder), flashDraft) == "Qwen3.8-Flash-Next",
          "a pruned Qwen3.8-Flash-Next GGUF's config and headers were not found to be its family");
  rejects([&] { static_cast<void>(check("gguf", "none", coderConfig, flashHeaders, std::nullopt)); },
          "GGUF metadata does not match the target: expert_count 512 (expected 256)",
          "a config of other experts than its header's was accepted");
  struct RefusedHeader final {
    std::string_view config;
    const GgufHeaders &headers;
    test_gguf::Key key;
    std::string_view error;
  };
  for (const RefusedHeader &refused : std::initializer_list<RefusedHeader>{
           {kMoeGgufConfig, moeHeaders, test_gguf::uint32Key("qwen35moe.expert_used_count", 16),
            "GGUF metadata does not match the target: expert_used_count 16 (expected 8)"},
           {kDenseGgufConfig, denseHeaders, test_gguf::stringKey("qwen35.rope.scaling.type", "yarn"),
            "GGUF metadata does not match the target: rope.scaling.type yarn (expected none)"},
           {kDenseGgufConfig, denseHeaders, test_gguf::float32Key("qwen35.attention.layer_norm_rms_epsilon", 1e-5F),
            "GGUF metadata does not match the target: attention.layer_norm_rms_epsilon 1e-05 (expected 1e-06)"},
           {kDenseGgufConfig, denseHeaders, test_gguf::uint32Key("qwen35.feed_forward_length", 18944),
            "GGUF metadata does not match the target: feed_forward_length 18944 (expected 17408)"}})
    rejects([&] {
      static_cast<void>(check("gguf", "none", refused.config, refused.headers.with(refused.key), std::nullopt));
    }, refused.error, "a GGUF header was accepted with " + refused.key.name);
  // Every tensor the planner reads must be in a header and of a type it
  // loads; one refusal names each tensor and fault once, with the layers
  // that have it, and a tensor outside the layers by its name.
  const GgufHeaders missing =
      moeHeaders.changed([](const test_gguf::Tensor &tensor) { return tensor.name != "blk.3.attn_q.weight"; });
  const GgufHeaders unloadable = moeHeaders.changed([](test_gguf::Tensor &tensor) {
    if (tensor.name.ends_with(".ffn_gate_exps.weight")) tensor.type = gguf_fixtures::ggmlType("Q8_1");
    if (tensor.name == "token_embd.weight") tensor.type = gguf_fixtures::ggmlType("F32");
    return true;
  });
  rejects([&] { static_cast<void>(check("gguf", "none", kMoeGgufConfig, missing, std::nullopt)); },
          "GGUF tensors this build cannot load: attn_q.weight (missing) in 1 layer",
          "a GGUF missing a tensor was accepted");
  rejects([&] { static_cast<void>(check("gguf", "none", kMoeGgufConfig, unloadable, std::nullopt)); },
          "GGUF tensors this build cannot load: ffn_gate_exps.weight (Q8_1) in 40 layers, token_embd.weight (F32)",
          "a GGUF of experts and a token table of types the planner does not load was accepted");
  // Muse Glimmer: the config the installer derives from unsloth's
  // UD-Q4_K_XL with that GGUF's header, whose 731 tensors the planner plans
  // as at every start, alone and with z-lab's draft. Its header
  // states the sliding layers' period (4); a flag a layer, as other
  // converters write them, is the same 39 of 52 layers. The header's window,
  // pattern, epsilon, logit scale and softcap are the planner's, and a gate
  // of another type than its layer's queries, which the planner interleaves
  // with them, is refused.
  const std::string glimmerConfig = text(fixtures / "muse glimmer" / "config.json");
  const std::string glimmerDraft = text(fixtures / "muse glimmer" / "draft" / "config.json");
  const GgufHeaders glimmerHeaders = releasedGgufHeaders(fixtures / "muse glimmer");
  require(glimmerHeaders.tensors.front().size() == 731 &&
              check("gguf", "none", glimmerConfig, glimmerHeaders, std::nullopt) == "Muse Glimmer" &&
              check("gguf", "none", glimmerConfig, glimmerHeaders, glimmerDraft) == "Muse Glimmer",
          "Muse Glimmer's GGUF config and header were not found to be its family");
  std::vector<bool> slides(model::kMuseGlimmerLayers);
  for (uint32_t layer = 0; layer < slides.size(); ++layer) slides[layer] = layer % 4 != 3;
  require(check("gguf", "none", glimmerConfig,
                glimmerHeaders.with(test_gguf::boolArrayKey("muse-glimmer.attention.sliding_window_pattern", slides)),
                glimmerDraft) == "Muse Glimmer",
          "a Muse Glimmer header of a sliding flag a layer was refused");
  // Its MLX release's config is checked as it states itself; the
  // installer's from a GGUF, which states what the GGUF's header holds, is
  // not an MLX config.
  require(check("mlx-affine", "none", text(fixtures / "muse glimmer" / "mlx-config.json"), std::nullopt,
                glimmerDraft) == "Muse Glimmer",
          "Muse Glimmer's MLX config was not found to be its family");
  rejects([&] { static_cast<void>(check("mlx-affine", "none", glimmerConfig, std::nullopt, std::nullopt)); },
          "text config post_norm_eps must be a number", "a GGUF's derived Muse Glimmer config was accepted from MLX");
  rejects([&] { static_cast<void>(check("gguf", "none", glimmerConfig, glimmerHeaders, dense.draft)); },
          "draft config hidden_size mismatch: checkpoint 5120, runtime 6656", "another family's draft was accepted");
  std::vector<bool> shiftedSlides = slides;
  std::rotate(shiftedSlides.begin(), shiftedSlides.begin() + 1, shiftedSlides.end());
  for (const auto &[key, error] : std::initializer_list<std::pair<test_gguf::Key, std::string_view>>{
           {test_gguf::uint32Key("muse-glimmer.attention.sliding_window_pattern", 3),
            "GGUF metadata does not match the target: attention.sliding_window_pattern"},
           {test_gguf::boolArrayKey("muse-glimmer.attention.sliding_window_pattern", shiftedSlides),
            "GGUF metadata does not match the target: attention.sliding_window_pattern"},
           {test_gguf::uint32Key("muse-glimmer.attention.sliding_window", 4096),
            "GGUF metadata does not match the target: attention.sliding_window 4096 (expected 2048)"},
           {test_gguf::float32Key("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-6F),
            "GGUF metadata does not match the target: attention.layer_norm_rms_epsilon 1e-06 (expected 1e-05)"},
           {test_gguf::float32Key("muse-glimmer.logit_scale", 0.125F),
            "GGUF metadata does not match the target: logit_scale 0.125 (expected 0.196116)"},
           {test_gguf::float32Key("muse-glimmer.final_logit_softcapping", 30.0F),
            "GGUF metadata does not match the target: final_logit_softcapping 30 (expected 20)"}})
    rejects([&] { static_cast<void>(check("gguf", "none", glimmerConfig, glimmerHeaders.with(key), std::nullopt)); },
            error, "Muse Glimmer accepted a header the kernels do not compute: " + key.name);
  const GgufHeaders otherGate = glimmerHeaders.changed([](test_gguf::Tensor &tensor) {
    if (tensor.name == "blk.7.attn_gate.weight") tensor.type = gguf_fixtures::kQ5_K;
    return true;
  });
  // A gate of another type than its queries, as unsloth's dynamic quants
  // store some layers', loads as stored, a segment of its own.
  require(check("gguf", "none", glimmerConfig, otherGate, glimmerDraft) == "Muse Glimmer",
          "a Muse Glimmer gate of another type than its queries was refused");
  const GgufHeaders unnormed = glimmerHeaders.changed(
      [](const test_gguf::Tensor &tensor) { return tensor.name != "blk.51.post_ffw_norm.weight"; });
  rejects([&] { static_cast<void>(check("gguf", "none", glimmerConfig, unnormed, std::nullopt)); },
          "GGUF tensors this build cannot load: post_ffw_norm.weight (missing) in 1 layer",
          "a Muse Glimmer GGUF without a post-FFN norm was accepted");
  struct Refused final {
    const SourceModel &model;
    std::string SourceModel::*file;
    std::string_view from, to, error;
  };
  for (const Refused &refused : std::initializer_list<Refused>{
           {dense, &SourceModel::config, R"("rope_type": "default")", R"("rope_type": "yarn")",
            "text config rope_parameters rope_type mismatch: safetensors yarn, runtime default"},
           {dense, &SourceModel::config, R"("tie_word_embeddings": false)", R"("tie_word_embeddings": true)",
            "text config tie_word_embeddings must be false"},
           {dense, &SourceModel::config, R"("rms_norm_eps": 1e-06)", R"("rms_norm_eps": 1e-05)",
            "text config rms_norm_eps mismatch: safetensors 1e-05, runtime 1e-06"},
           // The JSON true equals 1, the first layer this draft reads, in Python.
           {moe, &SourceModel::draft, "[\n      1,", "[\n      true,",
            "draft config target_layer_ids 0 must be a number"},
       }) {
    const SourceModel changed = refused.model.with(refused.file, refused.from, refused.to);
    rejects([&] { static_cast<void>(check("mlx-affine", "safetensors", changed.config, std::nullopt, changed.draft)); },
            refused.error, "a fine-tune was accepted with " + std::string(refused.to));
  }
}

} // namespace

// A family served for a context past its 262,144-token window takes YaRN by
// the context over the native window (servedFor), the factor Qwen gives for
// a context, and that context as its window, up to the 1,010,000 tokens Qwen
// validates; within the native window, and for auto, it is served as it is.
// A family that states no YaRN window serves no context past its native
// one. YaRN's rotary frequencies follow its reference computation
// (beta_fast 32, beta_slow 1), here for the targets' 32 pairs of base 10^7,
// whose correction range runs from pair 14 to pair 22: below it each
// frequency is kept, above it divided by the factor, between them blended.
void testYarn(const std::filesystem::path &fixtures) {
  for (const SourceModel &source :
       {mlxModel(fixtures, "qwen3.8-27b"), mlxModel(fixtures, "qwen3.6-35b-a3b"),
        mlxModel(fixtures, "qwen3.8-flash-next").with(&SourceModel::record, R"("mlx-affine")", R"("gguf")")}) {
    const model::ModelDescriptor native = inspect(source);
    require(native.capabilities.maximumContextTokens == 262144 && !native.ropeScaling.yarn(),
            "a model served without YaRN has another window or a RoPE scaling");
    for (const uint32_t context : {0U, 1U, 262144U}) {
      const model::ModelDescriptor served = model::servedFor(native, context);
      require(served.valid() && served.capabilities.maximumContextTokens == 262144 && !served.ropeScaling.yarn(),
              "a context of " + std::to_string(context) + " tokens was not served by the native window");
    }
    for (const auto [context, factor] : {std::pair{262145U, 1.000003814697265625}, {300000U, 1.1444091796875},
                                         {524288U, 2.0}, {1000000U, 3.814697265625}, {1010000U, 3.85284423828125}}) {
      const model::ModelDescriptor scaled = model::servedFor(native, context);
      require(scaled.valid() && scaled.capabilities.maximumContextTokens == context &&
                  scaled.ropeScaling == model::RopeScaling{factor, 262144},
              "a context of " + std::to_string(context) + " tokens was not served with YaRN by its ratio to the "
              "native window");
      rejects([&] { static_cast<void>(model::servedFor(scaled, context)); }, "already scaled",
              "a model's RoPE was scaled twice");
    }
    rejects([&] { static_cast<void>(model::servedFor(native, 1010001)); }, "serves at most 1010000 tokens",
            "a context past YaRN's window was served");
    // A model is valid only with the window its scaling serves, and within
    // YaRN's: by 4 that is 1,048,576 tokens, past the 1,010,000.
    model::ModelDescriptor beyond = native;
    beyond.ropeScaling = {4.0, 262144};
    for (const uint32_t window : {1010000U, 1048576U}) {
      beyond.capabilities.maximumContextTokens = window;
      require(!beyond.valid(), "a model scaled by 4 was valid with a window of " + std::to_string(window) + " tokens");
    }
    // A context over a native window it does not divide, whose factor is
    // inexact, is served whole.
    model::ModelDescriptor other = native;
    std::visit([](auto &layout) { layout.nativeContextTokens = 100000; }, other.target);
    other.capabilities.maximumContextTokens = 100000;
    require(model::servedFor(other, 100002).capabilities.maximumContextTokens == 100002,
            "a context over another native window was not served whole");
    model::ModelDescriptor unserved = native;
    std::visit([](auto &layout) { layout.yarnContextTokens = 0; }, unserved.target);
    rejects([&] { static_cast<void>(model::servedFor(unserved, 262145)); }, "serves at most 262144 tokens",
            "a family without a YaRN window was served with YaRN");
  }

  constexpr uint32_t kPairs = 32;
  constexpr float kTheta = 1.0e7F;
  std::array<float, kPairs> plain{}, scaled{};
  model::rotaryInverseFrequencies(kTheta, kPairs, {}, plain);
  for (uint32_t pair = 0; pair < kPairs; ++pair)
    require(plain[pair] == std::pow(kTheta, -static_cast<float>(pair) / kPairs),
            "the frequencies without YaRN changed");
  const model::RopeScaling yarn{4.0, 262144};
  model::rotaryInverseFrequencies(kTheta, kPairs, yarn, scaled);
  for (uint32_t pair = 0; pair < kPairs; ++pair) {
    if (pair <= 14)
      require(scaled[pair] == plain[pair], "YaRN changed a frequency it keeps");
    else if (pair >= 22)
      require(scaled[pair] == plain[pair] / 4.0F, "YaRN did not divide a frequency it interpolates");
  }
  // The reference computation's float32 values of the blended pairs.
  for (const auto [pair, expected] : {std::pair{15U, 4.7423981595784426e-04}, {18U, 7.217386882985011e-05},
                                      {21U, 8.759770025790203e-06}})
    require(std::abs(scaled[pair] - expected) <= 1e-6 * expected,
            "YaRN blended pair " + std::to_string(pair) + " to another frequency");
  require(yarn.attentionFactor() == 1.13862943649292F && model::RopeScaling{}.attentionFactor() == 1.0F,
          "YaRN's attention factor is not 0.1 ln(factor) + 1");
}

// Flint's configs are flat, its GGUF config the release's config.json or
// one the installer derives with the release's keys of it: the layout's
// values hold each key to it by name, and its draft names the mask token,
// one of Flint's reserved tokens, which the descriptor's layout then holds.
void testFlint(const std::filesystem::path &fixtures) {
  const SourceModel flint =
      mlxModel(fixtures, "flint").with(&SourceModel::record, R"("mlx-affine")", R"("gguf")");
  const model::ModelDescriptor descriptor = inspect(flint);
  const auto *layout = std::get_if<model::FlintLayout>(&descriptor.target);
  require(layout && descriptor.targetSource == model::TargetSource::Gguf && descriptor.family() == "Flint" &&
              layout->maskToken == 150019 && descriptor.draft == test::flintDraft() && descriptor.valid(),
          "a GGUF Flint made another descriptor");
  // Its 35 sliding layers read a window of the 512 keys before a row's, its
  // 14 others every key, the 49 attention layers' K/V in one page.
  require(descriptor.targetKvLayout.attentionLayers == 49 && descriptor.targetKvLayout.windowTokens == 512 &&
              std::popcount(descriptor.targetKvLayout.windowedLayers) == 35 && !descriptor.stateLayout.target.layers,
          "Flint's KV and state layouts are not its layers'");
  const auto masked = [&](uint32_t token) {
    return flint.with(&SourceModel::draft, R"("mask_token_id": 150019)",
                      R"("mask_token_id": )" + std::to_string(token));
  };
  require(std::get<model::FlintLayout>(inspect(masked(150143)).target).maskToken == 150143,
          "a Flint draft's last reserved mask token was not its layout's");
  for (const uint32_t token : {150018u, 150144u, 248077u})
    refuses(masked(token), "is not one of the target's reserved tokens 150019 to 150143",
            "a Flint draft's mask token outside the reserved tokens was accepted");
  // mlx-community's MLX Flint (its quantization trimmed to a few layers'
  // entries) makes the same layout from safetensors, and so does the
  // release's config.json, which states no quantization: its BF16
  // checkpoint's.
  SourceModel mlx = flint.with(&SourceModel::record, R"("gguf")", R"("mlx-affine")");
  require(inspect(mlx).target == descriptor.target, "the release's Flint made another descriptor than its GGUF");
  mlx.config = text(fixtures / "flint" / "mlx-config.json");
  const model::ModelDescriptor mlxDescriptor = inspect(mlx);
  require(mlxDescriptor.targetSource == model::TargetSource::Safetensors && mlxDescriptor.family() == "Flint" &&
              mlxDescriptor.target == descriptor.target && mlxDescriptor.valid(),
          "an MLX Flint made another descriptor than its GGUF");
  // Each key Flint's values make is held to them by name.
  struct Refused final {
    std::string_view from, to, error;
  };
  for (const Refused &refused : std::initializer_list<Refused>{
           {R"("sliding_window": 513)", R"("sliding_window": 512)", "text config sliding_window mismatch"},
           {R"("sliding_attention")", R"("full_attention")", "text config layer_types 2 must be sliding_attention"},
           {"\n    48\n  ]", "\n    47\n  ]", "text config no_rope_layer_indices mismatch"},
           {R"("softmax_type": "learnable")", R"("softmax_type": "vanilla")", "text config softmax_type mismatch"},
           {R"("router_score_function": "sigmoid")", R"("router_score_function": "softmax")",
            "text config router_score_function mismatch"},
           {R"("norm_topk_prob": true)", R"("norm_topk_prob": false)", "text config norm_topk_prob must be true"},
           {R"("shared_expert_intermediate_size": 1024)", R"("shared_expert_intermediate_size": 512)",
            "text config shared_expert_intermediate_size mismatch"},
           {R"("intermediate_size": 6144)", R"("intermediate_size": 4096)", "text config intermediate_size mismatch"},
           {"\n    0,\n    1\n  ],", "\n    0\n  ],", "text config mlp_only_layers mismatch"},
           {"150018\n  ]", "150017\n  ]", "text config eos_token_id mismatch"},
           {R"("rope_theta": 10000.0)", R"("rope_theta": 1000000.0)", "text config rope_theta mismatch"},
           {R"("tie_word_embeddings": false)", R"("tie_word_embeddings": true)",
            "text config tie_word_embeddings must be false"}})
    refuses(flint.with(&SourceModel::config, refused.from, refused.to), refused.error,
            "a Flint config with " + std::string(refused.to) + " was accepted");
  // A family whose head takes no finish, whose drafts read its layers'
  // outputs and its token table's rows as stored, refuses a draft trained
  // otherwise.
  for (const std::string_view stated :
       {R"("final_logit_softcapping": 30.0,)", R"("valid_vocab_size": 150000,)", R"("capture_final_norm": true,)",
        R"("embedding_normalization": "folded_rmsnorm",)"})
    refuses(flint.with(&SourceModel::draft, R"("block_size": 8,)", R"("block_size": 8, )" + std::string(stated)),
            "draft config dflash_config", "a Flint draft with " + std::string(stated) + " was accepted");
  // A flat config is read only for a family whose configs are flat, and
  // Flint's only flat.
  refuses(flint.with(&SourceModel::config, R"("model_type": "flint")", R"("model_type": "qwen3_5_moe_text")"),
          "its config has no text_config", "a flat Qwen config was accepted");
  SourceModel nested = flint;
  nested.config = R"({"model_type":"flint_vl","text_config":)" + flint.config + "}";
  refuses(nested, "no supported model has this architecture (text model type flint)",
          "a Flint config under text_config was accepted");
}

// Inkling-2-Mini's config, nested in text_config: its release's config.json
// and the one the installer derives from its GGUF (the release's keys the
// header holds, and max_position_embeddings, num_experts and eos_token_id in
// text_config), each a GGUF target of its family's layout: 24 weight layers
// its steps run as 48 applications; the release's is its safetensors target's
// too, its quantization_config Model Optimizer's NVFP4. Its clip is held as
// an F32, as its header states it; another loop or another layer count is
// refused by name. Its DFlash2 draft reads the rows applications 5, 23 and 41
// read and the final norm's, id 48, its token rows through the table's norm
// and its head's finish, the softcap after its selector's edges and the
// 200,058 tokens, with mask token 200056. Its release's config states the
// softcap and the mask token and leaves the rest to its target; its preview
// revisions' (preview-config.json, b1d989ba's) states them too
// (capture_final_norm, embedding_normalization, valid_vocab_size) and makes
// the same draft, as it does without any one of them. Each value a config
// states is held to the family's by name.
void testInkling2(const std::filesystem::path &fixtures) {
  const SourceModel release{
      R"({"version":1,"model":"community/fine-tune","target_format":"gguf","vision_format":"none"})",
      text(fixtures / "inkling-2-mini" / "config.json"), text(fixtures / "inkling-2-mini" / "draft" / "config.json")};
  const model::ModelDescriptor descriptor = inspect(release);
  const auto *layout = std::get_if<model::Inkling2LoopLayout>(&descriptor.target);
  require(layout && *layout == model::Inkling2LoopLayout{} && descriptor.family() == "Inkling-2-Mini" &&
              descriptor.targetSource == model::TargetSource::Gguf && descriptor.valid() &&
              layout->weightLayers == 24 && layout->layers == 48 && descriptor.targetKvLayout.attentionLayers == 48 &&
              descriptor.stateLayout.target.auxiliaryBytes == 1'916'928 && descriptor.draft == test::inkling2Draft(),
          "the release's Inkling-2-Mini config made another descriptor");
  const SourceModel preview{release.record, release.config,
                            text(fixtures / "inkling-2-mini" / "draft" / "preview-config.json")};
  require(inspect(preview).draft == descriptor.draft, "the preview's Inkling-2-Mini draft config made another draft");
  for (const std::string_view stated : {R"("capture_final_norm": true,)",
                                        R"("embedding_normalization": "folded_rmsnorm",)",
                                        ",\n    \"valid_vocab_size\": 200058"})
    require(inspect(preview.with(&SourceModel::draft, stated, "")).draft == descriptor.draft,
            "an Inkling-2-Mini draft config without " + std::string(stated) + " made another draft");
  struct Refused final {
    std::string_view from, to, error;
  };
  for (const Refused &refused : std::initializer_list<Refused>{
           {R"("capture_final_norm": true)", R"("capture_final_norm": false)",
            "draft config dflash_config capture_final_norm must be true"},
           {"41,\n      48\n", "41\n", "draft config dflash_config capture_final_norm must be false"},
           {"48\n", "49\n", "draft config target_layer_ids names a layer past the target's"},
           {R"("embedding_normalization": "folded_rmsnorm")", R"("embedding_normalization": "none")",
            "draft config dflash_config embedding_normalization mismatch: checkpoint none, runtime folded_rmsnorm"},
           {R"("final_logit_softcapping": 30.0)", R"("final_logit_softcapping": 50.0)",
            "draft config dflash_config final_logit_softcapping mismatch: checkpoint 50, runtime 30"},
           {R"("selector_softcap_mode": "after_correction")", R"("selector_softcap_mode": "before_correction")",
            "draft config dflash_config selector_softcap_mode mismatch"},
           {R"("valid_vocab_size": 200058)", R"("valid_vocab_size": 201024)",
            "draft config dflash_config valid_vocab_size mismatch: checkpoint 201024, runtime 200058"},
           {R"("mask_token_id": 200056)", R"("mask_token_id": 200055)",
            "draft config dflash_config mask_token_id mismatch: checkpoint 200055, runtime 200056"}})
    refuses(preview.with(&SourceModel::draft, refused.from, refused.to), refused.error,
            "an Inkling-2-Mini draft with " + std::string(refused.to) + " was accepted");
  refuses(release.with(&SourceModel::draft, R"("final_logit_softcapping": 30.0,)", ""),
          "draft config dflash_config final_logit_softcapping must be a number",
          "an Inkling-2-Mini draft without its softcap was accepted");
  const SourceModel derived = release
                                  .with(&SourceModel::config, R"("qk_l2_clip_threshold": 22.627416997969522)",
                                        R"("qk_l2_clip_threshold": 22.627417)")
                                  .with(&SourceModel::config, R"("model_max_length": 1048576,)",
                                        R"("model_max_length": 1048576, "max_position_embeddings": 1048576,)"
                                        R"( "num_experts": 128, "eos_token_id": 200006,)");
  require(inspect(derived).target == descriptor.target, "the derived Inkling-2-Mini config made another descriptor");
  refuses(derived.with(&SourceModel::config, R"("num_experts": 128, "eos_token_id": 200006)",
                       R"("num_experts": 128, "eos_token_id": 200007)"),
          "text config eos_token_id mismatch", "another stop token was accepted");
  // The release states its stop token at its config's top level alone,
  // which its text model's keys are read from where a text_config leaves
  // them out.
  refuses(release.with(&SourceModel::config, R"("eos_token_id": 200006)", R"("eos_token_id": 200007)"),
          "text config eos_token_id mismatch", "the release's other stop token was accepted");
  refuses(release.with(&SourceModel::config, R"("qk_l2_clip_threshold": 22.627416997969522)",
                       R"("qk_l2_clip_threshold": 22.7)"),
          "text config qk_l2_clip_threshold mismatch", "another query clip was accepted");
  refuses(release.with(&SourceModel::config, R"("core_end": 18)", R"("core_end": 12)"),
          "text config loop_config core_end mismatch", "another loop was accepted");
  refuses(release.with(&SourceModel::config, R"("num_hidden_layers": 24)", R"("num_hidden_layers": 48)"),
          "text config num_hidden_layers", "its applications as its layers were accepted");
  const model::ModelDescriptor checkpoint = inspect(release.with(&SourceModel::record, R"("gguf")", R"("mlx-affine")"));
  require(checkpoint.target == descriptor.target && checkpoint.targetSource == model::TargetSource::Safetensors &&
              checkpoint.valid(),
          "the release's Inkling-2-Mini config made another descriptor as a safetensors target");
  // ddalcu/Inkling-2-Mini-MLX-8bit's config: MLX affine 8-bit in groups of
  // 64, a text_config and a vision_config that name no model type, and no
  // width the tower projects into. Each is its checkpoint's (inkling2_loop's
  // text model and tower), so it serves the release's model with its tower;
  // in a checkpoint of another model type the text_config is another model.
  const SourceModel eightBit =
      release.with(&SourceModel::record, R"("target_format":"gguf","vision_format":"none")",
                   R"("target_format":"mlx-affine","vision_format":"safetensors")")
          .with(&SourceModel::config,
                "\"quantization_config\": {\n    \"quant_method\": \"modelopt\",\n    \"quant_algo\": \"NVFP4\"",
                R"("quantization": {"group_size": 64, "bits": 8, "mode": "affine")")
          .with(&SourceModel::config, R"("model_type": "inkling2_loop_text",)", "")
          .with(&SourceModel::config, R"("model_type": "inkling2_vision",)", "")
          .with(&SourceModel::config, R"("text_hidden_size": 2304,)", "");
  const model::ModelDescriptor eightBitDescriptor = inspect(eightBit);
  require(eightBitDescriptor.target == descriptor.target && eightBitDescriptor.hasVision() &&
              eightBitDescriptor.valid(),
          "an Inkling-2-Mini checkpoint whose sub-configs name no model type made another descriptor");
  refuses(eightBit.with(&SourceModel::config, R"("model_type": "inkling2_loop",)", R"("model_type": "gemma3",)"),
          "text model type gemma3_text", "a text_config of no model type in another checkpoint was accepted");
  refuses(eightBit.with(&SourceModel::config, R"("posemb_grid_size": 32,)",
                        R"("posemb_grid_size": 32, "text_hidden_size": 2048,)"),
          "vision config text_hidden_size mismatch", "a tower projecting into another width was accepted");
}

// RadixArk's Qwen4-35B-A3B draft, as released: 16 query heads over 2 KV
// heads, causal, the options it leaves unset null (num_target_layers,
// final_logit_softcapping, projector_type, attention_value_scale, ...),
// which read as absent. Its config also states what the draft kernels run,
// which each must be: a key stating another is refused. It reads a target of
// Qwen3.6-35B-A3B's width, vocabulary and mask token, which Qwen4-35B-A3B
// shares. The other families' drafts keep 32 over 8, the whole block seen.
void testDraftHeads(const std::filesystem::path &fixtures) {
  SourceModel source = mlxModel(fixtures, "qwen3.6-35b-a3b");
  const model::ModelDescriptor incoai = inspect(source);
  require(incoai.draft.attentionShape() == ops::DraftAttentionShape{2048, 512, 6144, 4096, 32, 8, 128, false},
          "the incoai Qwen3.6-35B-A3B draft changed its attention");
  source.draft = text(fixtures / "qwen4-35b-a3b" / "draft" / "config.json");
  const model::ModelDescriptor radix = inspect(source);
  require(radix.draft == test::qwen4_35bDraft() &&
              radix.draft.attentionShape() == ops::DraftAttentionShape{2048, 512, 2560, 2048, 16, 2, 128, true} &&
              radix.draft.stateLayout().kvHeads == 2,
          "RadixArk's Qwen4-35B-A3B draft made another layout");
  struct Refused final {
    std::string_view from, to, error;
  };
  for (const Refused &refused : std::initializer_list<Refused>{
           {R"("num_key_value_heads": 2)", R"("num_key_value_heads": 8)",
            "a DFlash2 draft's attention has 16 query heads over 8 KV heads"},
           {R"("is_causal": true)", R"("is_causal": "yes")", "draft config is_causal must be true or false"},
           {R"("num_target_layers": null)", R"("num_target_layers": 48)",
            "draft config num_target_layers mismatch: checkpoint 48, runtime 40"},
           {R"("attention_value_scale": null)", R"("attention_value_scale": 0.5)",
            "draft config dflash_config attention_value_scale is unsupported"},
           {R"("projector_type": null)", R"("projector_type": "mlp")",
            "draft config dflash_config projector_type is unsupported"},
           {R"("attention_mode": "gqa")", R"("attention_mode": "mha")",
            "draft config dflash_config attention_mode mismatch: checkpoint mha, runtime gqa"},
           {R"("final_logit_softcapping": null)", R"("final_logit_softcapping": 30.0)",
            "draft config dflash_config final_logit_softcapping mismatch: checkpoint 30, runtime 0"},
           {R"("draft_vocab_size": 248320)", R"("draft_vocab_size": 32000)",
            "draft config draft_vocab_size mismatch: checkpoint 32000, runtime 248320"},
           {R"("use_gemma_norm": false)", R"("use_gemma_norm": true)", "draft config use_gemma_norm must be false"},
           {R"("rope_is_neox_style": true)", R"("rope_is_neox_style": false)",
            "draft config rope_is_neox_style must be true"},
           {R"("partial_rotary_factor": 1.0,
  "rope_scaling")",
            R"("partial_rotary_factor": 0.5,
  "rope_scaling")",
            "draft config partial_rotary_factor mismatch: checkpoint 0.5, runtime 1"},
           {R"("rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,)",
            R"("rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.25,)",
            "draft config rope_parameters partial_rotary_factor mismatch: checkpoint 0.25, runtime 1"},
           {R"("rope_type": "default",
    "use_fope": false
  },
  "rope_is_neox_style")",
            R"("rope_type": "default",
    "use_fope": true
  },
  "rope_is_neox_style")",
            "draft config rope_parameters use_fope must be false"},
       })
    refuses(source.with(&SourceModel::draft, refused.from, refused.to), refused.error,
            "RadixArk's draft config was accepted with " + std::string(refused.to));
}

// Qwen4-35B-A3B's drafts read at each id the mix the next layer's mixer
// reads (QwenTargetDimensions::draftReadsNextMix), as RadixArk's was trained:
// its config leaves target_hidden_reduction to the target, may state
// next_layer_mix and is refused stating stream_mean; it reads no id of the
// target's last layer, which no mixer follows.
void testNextLayerMix(const std::filesystem::path &fixtures) {
  const std::filesystem::path family = fixtures / "qwen4-35b-a3b";
  const SourceModel source{
      R"({"version":1,"model":"community/qwen4","target_format":"mlx-affine","vision_format":"none"})",
      text(family / "mlx-config.json"), text(family / "draft" / "config.json")};
  const model::ModelDescriptor radix = inspect(source);
  require(std::visit([](const auto &layout) { return layout.family; }, radix.target) == "Qwen4-35B-A3B" &&
              std::visit([](const auto &layout) { return layout.draftReadsNextMix; }, radix.target) &&
              radix.draft == test::qwen4_35bDraft(),
          "RadixArk's draft of Qwen4-35B-A3B's checkpoint did not read the next layer's mix");
  constexpr std::string_view selector = R"("selector_top_k": 16,)";
  static_cast<void>(inspect(source.with(&SourceModel::draft, selector,
                                        R"("selector_top_k": 16, "target_hidden_reduction": "next_layer_mix",)")));
  refuses(source.with(&SourceModel::draft, selector,
                      R"("selector_top_k": 16, "target_hidden_reduction": "stream_mean",)"),
          "draft config dflash_config target_hidden_reduction mismatch: checkpoint stream_mean, runtime next_layer_mix",
          "a Qwen4-35B-A3B draft reading the stream mean was accepted");
  refuses(source.with(&SourceModel::draft, R"(31,
      35
    ])",
                      R"(31,
      39
    ])"),
          "draft config target_layer_ids names the target's last layer or past it, which no next layer's mix follows",
          "a Qwen4-35B-A3B draft reading its last layer's next mix was accepted");
}

// Muse Glimmer's config is the one the installer derives from its GGUF's
// header (its configs nest under text_config): the layout's values hold each
// key it states to them by name, its 1e-5 epsilon, logit scale and softcap
// among them, and those a release's config states beside them (q scale,
// post-norm epsilon, RoPE base, activation, untied head). Its DFlash2 draft
// states the family's epsilon, and states the target's logit scale and
// softcap — as z-lab's released draft does — or states neither, as Meta's
// assistant of 1.5 does, DFlashDraft running its target's finish on its
// proposals either way; a draft stating another scale or softcap is
// refused, as is one of a scale beside a target whose logits take none.
void testMuseGlimmer(const std::filesystem::path &fixtures) {
  const SourceModel glimmer =
      mlxModel(fixtures, "muse glimmer").with(&SourceModel::record, R"("mlx-affine")", R"("gguf")");
  const model::ModelDescriptor descriptor = inspect(glimmer);
  const auto *layout = std::get_if<model::MuseGlimmerLayout>(&descriptor.target);
  require(layout && *layout == model::MuseGlimmerLayout{} && descriptor.targetSource == model::TargetSource::Gguf &&
              descriptor.family() == "Muse Glimmer" && descriptor.draft == test::museGlimmerDraft() &&
              descriptor.valid(),
          "a GGUF Muse Glimmer made another descriptor");
  const ops::LogitFinishValues finish = layout->logitFinish();
  require(finish.scale == 0.19611613513818404F && finish.softcap == 20.0F && finish.tokens == layout->tokens(),
          "Muse Glimmer's logit finish is not its scale and softcap");
  // Its 39 sliding layers read a window of the 2047 keys before a row's,
  // its 13 others (3, 7, ..., 51) every key, the 52 layers' K/V in one page.
  const kv::Layout &kv = descriptor.targetKvLayout;
  require(kv.attentionLayers == 52 && kv.kvHeads == 2 && kv.headDimension == 128 && kv.windowTokens == 2047 &&
              kv.windowedLayers == model::kMuseGlimmerSlidingLayers && std::popcount(kv.windowedLayers) == 39 &&
              !kv.windowed(3) && !descriptor.stateLayout.target.layers,
          "Muse Glimmer's KV and state layouts are not its layers'");
  // Its MLX release (mlx-community/Muse-Glimmer-30B-4bit's config.json)
  // makes the descriptor the GGUF's does, from safetensors.
  const SourceModel mlx{std::string(mlxModel(fixtures, "muse glimmer").record),
                        text(fixtures / "muse glimmer" / "mlx-config.json"), glimmer.draft};
  const model::ModelDescriptor mlxDescriptor = inspect(mlx);
  require(mlxDescriptor.target == descriptor.target && mlxDescriptor.draft == descriptor.draft &&
              mlxDescriptor.targetSource == model::TargetSource::Safetensors && !mlxDescriptor.hasVision() &&
              mlxDescriptor.targetKvLayout == descriptor.targetKvLayout && mlxDescriptor.valid(),
          "an MLX Muse Glimmer made another descriptor than its GGUF");
  // Its text config states one stop token, its text model's end of text,
  // and the config all; it states the rest of what the kernels compute,
  // each layer's RoPE base among them (0: NoPE), and must; its quantization
  // may name a module's own format, as an oQ mixed checkpoint's does (a
  // module it leaves unquantized loads as Q8_0, as every family's does).
  require(inspect(mlx.with(&SourceModel::config, R"("quantization": {)",
                           R"("quantization": {"language_model.model.layers.5.self_attn.o_proj": )"
                           R"({"bits": 5, "group_size": 64, "mode": "affine"},)"))
                  .valid(),
          "an MLX Muse Glimmer of a module's own format was refused");
  struct MlxRefused final {
    std::string_view from, to, error;
  };
  for (const MlxRefused &refused : std::initializer_list<MlxRefused>{
           {R"("eos_token_id": 200001,)", R"("eos_token_id": 200008,)",
            "text config eos_token_id mismatch: safetensors 200008, runtime 200001"},
           {"200008\n    ],", "200007\n    ],",
            "config eos_token_id mismatch: safetensors [200001, 200007], runtime [200001, 200008]"},
           {R"("qk_scale_factor": 3.87,)", "", "text config qk_scale_factor must be a number"},
           {R"("post_norm_eps": 1e-08,)", R"("post_norm_eps": 1e-06,)",
            "text config post_norm_eps mismatch: safetensors 1e-06"},
           {"500000.0,\n            0,", "500000.0,\n            500000.0,",
            "text config layer_rope_theta 3 mismatch: safetensors 500000, runtime 0"},
           {R"("layer_rope_theta": [)", R"("layer_rope_theta": [0,)",
            "text config layer_rope_theta count mismatch: safetensors 53, runtime 52"},
           {R"("rope_type": "default")", R"("rope_type": "yarn")",
            "text config rope_parameters rope_type mismatch: safetensors yarn, runtime default"},
           {R"("hidden_activation": "silu",)", "", "text config hidden_activation must be a string"},
       })
    refuses(mlx.with(&SourceModel::config, refused.from, refused.to), refused.error,
            "an MLX Muse Glimmer was accepted with " + std::string(refused.to));
  // A release's config states more than the installer's, each held to the
  // layout where it is stated.
  const SourceModel release = glimmer.with(
      &SourceModel::config, R"("sliding_window": 2048,)",
      R"("sliding_window": 2048, "qk_scale_factor": 3.87, "post_norm_eps": 1e-08, "hidden_act": "silu",)"
      R"( "attention_bias": false, "tie_word_embeddings": false, "rope_parameters": {"rope_theta": 500000.0},)");
  require(inspect(release).target == model::TargetLayout{model::MuseGlimmerLayout{}},
          "a Muse Glimmer config stating its q scale, post-norm epsilon, RoPE base and head was refused");
  struct Refused final {
    const SourceModel &model;
    std::string SourceModel::*file;
    std::string_view from, to, error;
  };
  for (const Refused &refused : std::initializer_list<Refused>{
           {glimmer, &SourceModel::config, R"("sliding_window": 2048)", R"("sliding_window": 4096)",
            "text config sliding_window mismatch: GGUF 4096, runtime 2048"},
           {glimmer, &SourceModel::config, R"("sliding_attention")", R"("full_attention")",
            "text config layer_types 0 must be sliding_attention"},
           {glimmer, &SourceModel::config, R"("full_attention")", R"("sliding_attention")",
            "text config layer_types 3 must be full_attention"},
           {glimmer, &SourceModel::config, "200008\n    ]", "200007\n    ]", "text config eos_token_id mismatch"},
           {glimmer, &SourceModel::config, R"("intermediate_size": 19968)", R"("intermediate_size": 17408)",
            "text config intermediate_size mismatch: GGUF 17408, runtime 19968"},
           {glimmer, &SourceModel::config, R"("output_multiplier": 0.1961161345243454)", R"("output_multiplier": 0.25)",
            "text config output_multiplier mismatch: GGUF 0.25"},
           {glimmer, &SourceModel::config, R"("final_logit_softcapping": 20.0)", R"("final_logit_softcapping": 30.0)",
            "text config final_logit_softcapping mismatch: GGUF 30"},
           {glimmer, &SourceModel::config, R"("rms_norm_eps": 9.999999747378752e-06)", R"("rms_norm_eps": 1e-06)",
            "text config rms_norm_eps mismatch: GGUF 1e-06"},
           {release, &SourceModel::config, R"("qk_scale_factor": 3.87)", R"("qk_scale_factor": 4)",
            "text config qk_scale_factor mismatch: GGUF 4"},
           {release, &SourceModel::config, R"("post_norm_eps": 1e-08)", R"("post_norm_eps": 1e-06)",
            "text config post_norm_eps mismatch: GGUF 1e-06"},
           {release, &SourceModel::config, R"("rope_theta": 500000.0)", R"("rope_theta": 1000000.0)",
            "text config rope_parameters rope_theta mismatch: GGUF 1000000"},
           {release, &SourceModel::config, R"("hidden_act": "silu")", R"("hidden_act": "gelu")",
            "text config activation mismatch"},
           {release, &SourceModel::config, R"("tie_word_embeddings": false)", R"("tie_word_embeddings": true)",
            "text config tie_word_embeddings must be false"},
           // Its draft: the family's epsilon, the target's mask token, and
           // its logits' scale and softcap, each the target's.
           {glimmer, &SourceModel::draft, R"("rms_norm_eps": 1e-05)", R"("rms_norm_eps": 1e-06)",
            "draft config rms_norm_eps mismatch: checkpoint 1e-06"},
           {glimmer, &SourceModel::draft, R"("mask_token_id": 201818)", R"("mask_token_id": 201819)",
            "draft config dflash_config mask_token_id mismatch: checkpoint 201819, runtime 201818"},
           {glimmer, &SourceModel::draft, R"("output_multiplier": 0.19611613513818404)", R"("output_multiplier": 0.25)",
            "draft config dflash_config output_multiplier mismatch: checkpoint 0.25"},
           {glimmer, &SourceModel::draft, R"("final_logit_softcapping": 20.0)", R"("final_logit_softcapping": 30.0)",
            "draft config dflash_config final_logit_softcapping mismatch: checkpoint 30"},
           // Its finish runs before the selector, as its drafts were trained.
           {glimmer, &SourceModel::draft, R"("selector_top_k": 16,)",
            R"("selector_top_k": 16, "selector_softcap_mode": "after_correction",)",
            "selector_softcap_mode is not taken"},
       })
    refuses(refused.model.with(refused.file, refused.from, refused.to), refused.error,
            "a Muse Glimmer source was accepted with " + std::string(refused.to));
  // A draft stating no finish of its own, as Meta's assistant of 1.5 does,
  // takes its target's: its descriptor is the stated one's.
  const model::ModelDescriptor unstated = inspect(glimmer
              .with(&SourceModel::draft, R"("final_logit_softcapping": 20.0,)", "")
              .with(&SourceModel::draft, R"("output_multiplier": 0.19611613513818404,)", ""));
  require(unstated.valid() && unstated.draft == descriptor.draft,
          "a Muse Glimmer draft stating no scale or softcap was refused");
  refuses(mlxModel(fixtures, "qwen3.8-27b")
              .with(&SourceModel::draft, R"("block_size": 8)", R"("output_multiplier": 0.5, "block_size": 8)"),
          "draft config dflash_config output_multiplier mismatch: checkpoint 0.5, runtime 1",
          "a Qwen3.8-27B draft whose logits take a scale was accepted");
}

// Muse Glimmer 1.5's config, the one the installer derives from its GGUF's
// header at the runtime's native window, makes the 1.5 family's layout
// value; Meta's assistant, stating no finish of its own, reads as its
// target's, and one stating another's is still refused.
void testMuseGlimmer15(const std::filesystem::path &fixtures) {
  const SourceModel glimmer =
      mlxModel(fixtures, "muse glimmer 1.5").with(&SourceModel::record, R"("mlx-affine")", R"("gguf")");
  const model::ModelDescriptor descriptor = inspect(glimmer);
  const auto *layout = std::get_if<model::MuseGlimmerLayout>(&descriptor.target);
  require(layout && *layout == model::kMuseGlimmer15Layout && layout->nativeContextTokens == 1'048'576 &&
              descriptor.targetSource == model::TargetSource::Gguf &&
              descriptor.family() == "Muse Glimmer 1.5" && descriptor.draft == test::museGlimmer15Draft() &&
              descriptor.valid(),
          "a GGUF Muse Glimmer 1.5 made another descriptor");
  refuses(glimmer.with(&SourceModel::draft, R"("block_size": 16,)",
                       R"("block_size": 16, "output_multiplier": 0.25,)"),
          "draft config dflash_config output_multiplier mismatch: checkpoint 0.25",
          "a Muse Glimmer 1.5 draft stating another scale was accepted");
  refuses(glimmer.with(&SourceModel::draft, R"("mask_token_id": 201818,)",
                       R"("mask_token_id": 201818, "final_logit_softcapping": 30.0,)"),
          "draft config dflash_config final_logit_softcapping mismatch: checkpoint 30",
          "a Muse Glimmer 1.5 draft stating another softcap was accepted");
}

// Looped-Qwen4-35B-A3B's adapter manifest (mlx/default_t3), as released.
constexpr std::string_view kLoopManifest =
    R"({"format": "mlx_serve_looped_qwen4_exp_v1", "num_passes": 3, "core_start": 12, "core_end": 28,)"
    R"( "hc_count": 4, "hidden_size": 2048, "mixer_layers": [15, 19, 23, 27], "mixer_source": "core_exit",)"
    R"( "s_hat_mode": "rms_match", "delta_rms_match": true, "sushi_compat": false, "strip_zero_loras": true,)"
    R"( "max_trained_passes": 3, "coda_lora_layers": 0, "gate_lora_rank": 16, "loop_cd_omega": 0.0,)"
    R"( "loop_cd_ref": "first", "has_dflash_bridges": false, "dtype": "bfloat16", "tensor_count": 54})";

// A loop adapter over Qwen4-35B-A3B (withLoopAdapter): its layout runs 72
// layer applications of its 40 weight layers, KV and state of each, its
// draft reads the last pass's rows and its source identity counts the
// adapter's files; a manifest of another loop or recurrence, and a target of
// another family, are refused.
void testLoopAdapter(const std::filesystem::path &fixtures) {
  const std::filesystem::path family = fixtures / "qwen4-35b-a3b";
  const model::ModelDescriptor base = inspect(SourceModel{
      R"({"version":1,"model":"community/qwen4","target_format":"mlx-affine","vision_format":"none"})",
      text(family / "mlx-config.json"), text(family / "draft" / "config.json")});
  const test::TemporaryDirectory adapter("splash-loop-adapter");
  const auto withManifest = [&](std::string_view from, std::string_view to) {
    std::string manifest(kLoopManifest);
    if (!from.empty()) manifest.replace(manifest.find(from), from.size(), to);
    test::writeFile(adapter.path() / "loop_adapter_mlx.json", manifest);
    test::writeFile(adapter.path() / "loop_adapter_mlx.safetensors", "weights");
    return model::withLoopAdapter(base, adapter.path());
  };
  const model::ModelDescriptor looped = withManifest("", "");
  const auto &layout = std::get<model::Qwen4ExpLayout>(looped.target);
  constexpr std::array<uint32_t, 5> lastPass{51, 55, 59, 63, 67};
  require(looped.valid() && layout.layers == 72 && layout.weightLayout() == model::kQwen4_35BLayout &&
              looped.targetKvLayout == layout.kvLayout() && looped.targetKvLayout.attentionLayers == 18 &&
              looped.stateLayout.target.layers == 54 && looped.loopAdapter == adapter.path() &&
              std::ranges::equal(looped.draft.targetLayerIds(), lastPass) &&
              looped.sourceIdentity != base.sourceIdentity,
          "a loop adapter over Qwen4-35B-A3B made another descriptor");
  require(!base.loopAdapter && std::get<model::Qwen4ExpLayout>(base.target) == model::kQwen4_35BLayout,
          "a Qwen4-35B-A3B without an adapter is not its family's");
  model::ModelDescriptor unlooped = looped;
  unlooped.loopAdapter.reset();
  require(!unlooped.valid(), "a looped target without its adapter was valid");
  for (const auto &[from, to, error] : std::initializer_list<std::array<std::string_view, 3>>{
           {"mlx_serve_looped_qwen4_exp_v1", "mlx_serve_looped_qwen4_exp_v2", "loop adapter format mismatch"},
           {R"("hidden_size": 2048)", R"("hidden_size": 2560)", "loop adapter hidden_size mismatch"},
           {R"("loop_cd_omega": 0.0)", R"("loop_cd_omega": 0.15)", "loop adapter loop_cd_omega mismatch"},
           {R"("core_exit")", R"("layer_tap")", "loop adapter mixer_source mismatch"},
           {R"("delta_rms_match": true)", R"("delta_rms_match": false)", "delta_rms_match must be true"},
           {R"("sushi_compat": false)", R"("sushi_compat": true)", "sushi_compat must be false"},
           {R"("num_passes": 3)", R"("num_passes": 1)", "does not fit"},
           {R"("core_end": 28)", R"("core_end": 27)", "does not fit"},
           {R"("core_start": 12)", R"("core_start": 0)", "does not fit"},
           {"[15, 19, 23, 27]", "[15, 19, 23, 31]", "does not fit"}})
    rejects([&] { static_cast<void>(withManifest(from, to)); }, error,
            "a loop adapter manifest with " + std::string(to) + " was accepted");
  rejects([&] { static_cast<void>(model::withLoopAdapter(looped, adapter.path())); }, "does not fit",
          "a loop adapter over a looped target was accepted");
  const model::ModelDescriptor dense = inspect(mlxModel(fixtures, "qwen3.8-27b"));
  rejects([&] { static_cast<void>(model::withLoopAdapter(dense, adapter.path())); }, "a Qwen4 target alone",
          "a loop adapter over Qwen3.8-27B was accepted");
}

// A root's LoRA adapter is a plain PEFT LoRA, whose rank and scale the
// descriptor takes, and its modules' own from rank_pattern and alpha_pattern;
// a configuration that changes what a module computes is refused by the key
// that does.
void testLoraAdapter(const std::filesystem::path &fixtures) {
  const SourceModel dense = mlxModel(fixtures, "qwen3.8-27b");
  require(!inspect(dense).lora, "a root without an adapter describes one");
  // As peft saves a plain adapter: the keys of its variants present, and off.
  const std::string plain =
      R"({"peft_type":"LORA","r":32,"lora_alpha":64,"use_dora":false,"use_rslora":false,"bias":"none",)"
      R"("lora_bias":false,"fan_in_fan_out":false,"rank_pattern":{},"alpha_pattern":{},"modules_to_save":null,)"
      R"("target_modules":["q_proj","v_proj"],"base_model_name_or_path":"Qwen/Qwen3.8-27B"})";
  const auto with = [&](std::string_view from, std::string_view to) {
    std::string text = plain;
    const size_t at = text.find(from);
    require(at != std::string::npos, "the adapter config has no " + std::string(from));
    return text.replace(at, from.size(), to);
  };
  require(inspect(dense, plain).lora == model::LoraAdapterLayout{32, 2.0f},
          "a plain adapter's rank and scale are not its r and lora_alpha / r");
  // PEFT initializes the layers before restoring A and B. Only the original
  // base plus the saved factors can be reproduced by an additive adapter.
  const auto initialized = [&](std::string_view value) {
    return inspect(dense, with(R"("r":32)", R"("r":32,"init_lora_weights":)" + std::string(value))).lora;
  };
  for (const auto value : {"true", "false", "null", R"("gaussian")", R"("eva")", R"("orthogonal")",
                           R"("mica")", R"("nora")", R"(true,"loftq_config":{"loftq_bits":4})"})
    require(initialized(value) == model::LoraAdapterLayout{32, 2.0f}, "a plain LoRA initialization was refused");
  for (const auto value : {R"("pissa")", R"("pissa_niter_16")", R"("olora")", R"("corda")", R"("loftq")",
                           R"("loftq","loftq_config":{"loftq_bits":4})", R"("unknown")", "1"})
    rejects([&] { static_cast<void>(initialized(value)); }, "init_lora_weights",
            "an unsupported LoRA initialization was accepted: " + std::string(value));
  // rsLoRA scales by alpha over the rank's root.
  model::LoraAdapterLayout rsLora(16, 2.0f);
  rsLora.alpha = 8;
  rsLora.rsLora = true;
  require(inspect(dense, with(R"("r":32,"lora_alpha":64,"use_dora":false,"use_rslora":false)",
                              R"("r":16,"lora_alpha":8,"use_dora":false,"use_rslora":true)"))
                  .lora == rsLora,
          "an rsLoRA adapter's scale is not lora_alpha over the root of r");
  // rank_pattern and alpha_pattern: each key's rank or alpha, as written; the
  // modules take them as PEFT matches the keys (model/LoraAdapter.cpp).
  model::LoraAdapterLayout patterned(32, 2.0f);
  patterned.rankPattern = {{"linear_attn.out_proj", 8}, {"model.language_model.layers.3.self_attn.o_proj", 256}};
  patterned.alphaPattern = {{"linear_attn.out_proj", 16}, {"mlp.gate", 32}};
  require(inspect(dense, with(R"("rank_pattern":{},"alpha_pattern":{})",
                              R"("rank_pattern":{"linear_attn.out_proj":8,)"
                              R"("model.language_model.layers.3.self_attn.o_proj":256},)"
                              R"("alpha_pattern":{"linear_attn.out_proj":16,"mlp.gate":32})"))
                  .lora == patterned,
          "an adapter's rank_pattern and alpha_pattern are not its layout's");
  // layers_to_transform and layers_pattern choose the layers PEFT trains, whose
  // modules alone its file holds: the plain adapter's layout.
  for (const std::string_view layers : {R"("layers_to_transform":[0,2],"layers_pattern":"layers",)",
                                        R"("layers_to_transform":3,"layers_pattern":["layers"],)"})
    require(inspect(dense, with(R"("modules_to_save":null,)", std::string(layers) + R"("modules_to_save":null,)"))
                    .lora == model::LoraAdapterLayout{32, 2.0f},
            "an adapter of the layers " + std::string(layers) + " is not the plain adapter's layout");
  for (const auto &[from, to, what] : std::initializer_list<std::array<std::string_view, 3>>{
           {R"("rank_pattern":{})", R"("rank_pattern":{"q_proj":257})", "rank_pattern rank of q_proj is not in"},
           {R"("rank_pattern":{})", R"("rank_pattern":{"q_proj":0})", "rank_pattern rank of q_proj is not in"},
           {R"("rank_pattern":{})", R"("rank_pattern":{"q_proj":1.5})", "rank_pattern rank of q_proj is not in"},
           {R"("alpha_pattern":{})", R"("alpha_pattern":{"q_proj":0})", "alpha_pattern alpha of q_proj is not positive"},
           {R"("rank_pattern":{})", R"("rank_pattern":{"layers\\.[0-3]\\.q_proj":8})",
            "rank_pattern key \"layers\\.[0-3]\\.q_proj\" is not a module name Splash matches"},
           {R"("rank_pattern":{})", R"("rank_pattern":["q_proj"])", "rank_pattern is not an object"}})
    rejects([&] { static_cast<void>(inspect(dense, with(from, to))); }, std::string(what),
            "an adapter whose " + std::string(what) + " was accepted");
  for (const auto &[from, to, key] : std::initializer_list<std::array<std::string_view, 3>>{
           {R"("use_dora":false)", R"("use_dora":true)", "use_dora"},
           {R"("modules_to_save":null)", R"("kasa_config":{})", "kasa_config"},
           {R"("bias":"none")", R"("bias":"all")", "bias"},
           {R"("lora_bias":false)", R"("lora_bias":true)", "lora_bias"},
           {R"("fan_in_fan_out":false)", R"("fan_in_fan_out":true)", "fan_in_fan_out"},
           {R"("modules_to_save":null)", R"("modules_to_save":["lm_head"])", "modules_to_save"}})
    rejects([&] { static_cast<void>(inspect(dense, with(from, to))); },
            "the LoRA adapter sets " + std::string(key) + ", which Splash does not apply",
            "an adapter with " + std::string(key) + " was accepted");
  // Every such key at once; routed experts' target_parameters with the modules Splash applies.
  rejects([&] {
            static_cast<void>(inspect(dense, with(R"("use_dora":false,"use_rslora":false,"bias":"none",)",
                                                  R"("use_dora":true,"use_rslora":false,"bias":"all",)")));
          },
          "the LoRA adapter sets use_dora, bias, which Splash does not apply", "an adapter of two variants was accepted");
  rejects([&] {
            static_cast<void>(inspect(
                dense, with(R"("modules_to_save":null,)",
                            R"("modules_to_save":null,"target_parameters":["mlp.experts.gate_up_proj","mlp.experts.down_proj"],)")));
          },
          "the LoRA adapter sets target_parameters (mlp.experts.gate_up_proj, mlp.experts.down_proj: LoRA of routed "
          "experts, which Splash runs none of; it applies lm_head and the decoder layers' self_attn q_proj",
          "an adapter of routed experts was accepted");
  rejects([&] { static_cast<void>(inspect(dense, with(R"("peft_type":"LORA")", R"("peft_type":"LOHA")"))); },
          "is not a PEFT LoRA", "an adapter of another kind was accepted");
  for (const std::string_view rank : {R"("r":0,)", R"("r":257,)", R"("r":1.5,)"})
    rejects([&] { static_cast<void>(inspect(dense, with(R"("r":32,)", rank))); }, "the LoRA adapter's rank is not in",
            "an adapter of a rank Splash does not take was accepted");
  rejects([&] { static_cast<void>(inspect(dense, with(R"("lora_alpha":64)", R"("lora_alpha":0)"))); },
          "its alpha is not positive", "an adapter without a scale was accepted");
  for (const char *field : {"", R"("use_rslora":null,)"})
    require(inspect(dense, with(R"("use_rslora":false,)", field)).lora == model::LoraAdapterLayout{32, 2.0f},
            "an unset use_rslora changed the plain adapter's scale");
  for (const std::string value : {"1", "0", "2", "-1", "0.125", R"("false")"})
    rejects([&] { static_cast<void>(inspect(dense, with(R"("use_rslora":false)", R"("use_rslora":)" + value))); },
            "use_rslora must be true or false", value + " accepted as use_rslora");
  rejects([&] {
            static_cast<void>(
                inspect(dense, with(R"("use_dora":false)", R"("use_dora":false,"alora_invocation_tokens":[1])")));
          },
          "the LoRA adapter sets alora_invocation_tokens, which Splash does not apply",
          "an adapter with alora_invocation_tokens was accepted");
  // The modules are the Qwen layers': a family of other layers takes none.
  const SourceModel inkling{
      R"({"version":1,"model":"community/fine-tune","target_format":"gguf","vision_format":"none"})",
      text(fixtures / "inkling-2-mini" / "config.json"), text(fixtures / "inkling-2-mini" / "draft" / "config.json")};
  rejects([&] { static_cast<void>(inspect(inkling, plain)); }, "Splash applies no LoRA adapter to Inkling-2-Mini",
          "an Inkling-2-Mini adapter was accepted");
  // Nor does Muse Glimmer, whose queries hold its attention gate's rows.
  const SourceModel glimmer =
      mlxModel(fixtures, "muse glimmer").with(&SourceModel::record, R"("mlx-affine")", R"("gguf")");
  rejects([&] { static_cast<void>(inspect(glimmer, plain)); }, "Splash applies no LoRA adapter to Muse Glimmer",
          "a Muse Glimmer adapter was accepted");
}

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: model-configuration FIXTURES");
    testFamilies(argv[1]);
    testOqhConfig(argv[1]);
    testLoraAdapter(argv[1]);
    testSources();
    testOneRulePerValue(argv[1]);
    testQuantization(argv[1]);
    testVisionConfig(argv[1]);
    testPrunedExperts(argv[1]);
    testConfigurationCheck(argv[1]);
    testYarn(argv[1]);
    testFlint(argv[1]);
    testInkling2(argv[1]);
    testNextLayerMix(argv[1]);
    testLoopAdapter(argv[1]);
    testDraftHeads(argv[1]);
    testMuseGlimmer(argv[1]);
    testMuseGlimmer15(argv[1]);
    std::cout << "model configuration: every family, LoRA adapters, sources, one rule per value, quantization, vision, "
                 "pruned experts, the installer's check, YaRN, Flint, Inkling-2-Mini, the next layer's mix, loop "
                 "adapters, draft heads, Muse Glimmer, Muse Glimmer 1.5 PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

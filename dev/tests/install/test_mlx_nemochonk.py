"""Header-only Nano MLX checkpoint, real model inspection and Tekken reconstruction."""

import json
import tempfile
import unittest
from pathlib import Path

from dev.tests.fixture_files import write_safetensors_header
from dev.tests.install.test_gguf_nemochonk import (
    DENSE_BLOCKS,
    MOE_BLOCKS,
    SPARSE_BLOCKS,
    cached_tekken_vocab,
)
from install import assembly, gguf, local, models
from server.tekken import Tekken


def nano_config():
    dsa = dict(
        topk=2048,
        n_heads=4,
        head_dim=128,
        norm_eps=1e-6,
        fp8_indexer=True,
        fp8_kv_cache=False,
    )
    text = dict(
        model_type="mistral_large5",
        vocab_size=262144,
        hidden_size=3072,
        num_hidden_layers=40,
        max_position_embeddings=1048576,
        hybrid_layer_pattern="M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        head_dim=256,
        v_head_dim=256,
        bos_token_id=1,
        eos_token_id=2,
        wide_residual_max_forget=0.1,
        num_key_value_heads=1,
        num_attention_heads=16,
        num_residual_streams=3,
        activation_tanh_clamp_scale=16,
        rms_norm_eps=1e-5,
        linear_num_householder=3,
        linear_conv_kernel_dim=4,
        linear_num_key_heads=24,
        linear_num_value_heads=24,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        n_routed_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=4096,
        moe_latent_size=768,
        n_shared_experts=1,
        routed_scaling_factor=3.16,
        use_load_balancing_bias=True,
        router_bias_space="score",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        index_topk=2048,
        index_n_heads=4,
        index_head_dim=128,
        indexer_norm_eps=1e-6,
        mtp_config=dict(
            n_layers=1,
            depth=3,
            is_moe=True,
            norm_strategy="megatron",
            target_activation_layers="-1",
            shortcut_moe=True,
            nope="nope",
            dsa=dsa,
        ),
    )
    return dict(
        model_type="mistral_large5",
        text_config=text,
        quantization=dict(bits=2, group_size=64, mode="affine"),
    )


def checkpoint(config):
    tensors = {}

    def add(name, shape, kind="BF16"):
        tensors["language_model." + name] = (kind, shape)

    def dense(name, rows, cols):
        add(name + ".weight", [rows, cols // 4], "U32")
        for piece in ("scales", "biases"):
            add(name + "." + piece, [rows, cols // 64])
        config["quantization"]["language_model." + name] = dict(
            mode="affine", bits=8, group_size=64
        )

    def connection(prefix, name):
        for part in ("read", "write", "retention"):
            add(prefix + name + "_wide_residual." + part + "_logit", [3], "F32")

    for emb in ("model.embed_tokens", "lm_head"):
        dense(emb, 262144, 3072)
    add("model.norm.weight", [3072])
    add("model.wide_residual_readout.read_logit", [3], "F32")
    for n in ("norm", "norm_h", "norm_e"):
        add("mtp." + n + ".weight", [3072])
    add("mtp.eagle_linear.weight", [3072, 6144])
    for i in range(41):
        mtp = i == 40
        p = "mtp.layers.0." if mtp else f"model.layers.{i}."
        if not mtp:
            connection(p, "attention")
        add(p + "input_layernorm.weight", [3072])
        a = p + "self_attn."
        if i in SPARSE_BLOCKS or mtp:
            dense(a + "qkv_proj", 4608, 3072)
            dense(a + "o_proj", 3072, 4096)
            ix = a + "indexer."
            dense(ix + "wq_b", 512, 3072)
            for item in ("weight", "bias"):
                add(ix + "k_norm." + item, [128])
                add(ix + "q_input_norm." + item, [3072])
            add(ix + "wk.weight", [128, 3072])
            add(ix + "weights_proj.weight", [4, 3072])
        else:
            dense(a + "wqkv_gate", 18432, 3072)
            dense(a + "o_proj", 3072, 1536)
            add(a + "w_decay_beta.weight", [96, 3072])
            add(a + "conv1d.weight", [16896, 4, 1])
            add(a + "o_norm.weight", [1536])
            for k in ("dt_bias", "A_log"):
                add(a + k, [24], "F32")
        if i not in MOE_BLOCKS and i not in DENSE_BLOCKS and not mtp:
            continue
        if not mtp:
            connection(p, "ffn")
        add(p + "post_attention_layernorm.weight", [3072])
        m = p + "mlp."
        if i in DENSE_BLOCKS:
            dense(m + "w1", 12288, 3072)
            dense(m + "w2", 3072, 12288)
            continue
        if not mtp:
            add(m + "shortcut_wide_residual.read_logit", [3], "F32")
        add(m + "shortcut_norm.weight", [3072])
        add(m + "gate.weight", [512, 3072])
        add(m + "router_biases", [512], "F32")
        add(m + "routed_expert_norm.weight", [768])
        dense(m + "routed_expert_down_proj", 768, 3072)
        dense(m + "routed_expert_up_proj", 3072, 768)
        for name, rows, cols in [("w1", 4096, 768), ("w2", 768, 4096)]:
            dense(
                m + "shared_experts." + name,
                rows if name == "w1" else 3072,
                3072 if name == "w1" else cols,
            )
            stem = m + "switch_mlp." + name
            add(stem + ".weight", [512, rows, cols // (8 if mtp else 16)], "U32")
            if mtp:
                config["quantization"]["language_model." + stem] = dict(
                    bits=4, group_size=32, mode="mxfp4"
                )
                add(stem + ".scales", [512, rows, cols // 32], "U8")
            else:
                add(stem + ".scales", [512, rows, cols // 64])
                add(stem + ".biases", [512, rows, cols // 64])
    return tensors


class NanoMlxTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.target = self.root / "model"
        self.target.mkdir()
        self.config = nano_config()
        self.tensors = checkpoint(self.config)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (self.target / name).write_text("{}")

    def prepare(self):
        (self.target / "config.json").write_text(json.dumps(self.config))
        write_safetensors_header(self.target / "model.safetensors", self.tensors)
        return local.prepare_local_model(self.target, models_dir=self.root / "models")

    def test_local_text_model_embedded_predictor(self):
        root = self.prepare()
        record = assembly.verify(root)
        self.assertEqual(record["target_format"], "mistral")
        self.assertEqual(record["vision_format"], "none")
        self.assertEqual(
            record["reasoning"],
            {"thinks": True, "default": "high", "efforts": ["low", "high", "max"]},
        )
        self.assertEqual(assembly.vocabulary(root), 262144)
        self.assertTrue(
            (root / "target/model.safetensors").samefile(
                self.target / "model.safetensors"
            )
        )
        self.assertFalse((root / "draft").exists())

    def test_bf16_indexer_and_explicit_expert_overrides(self):
        # Some conversions leave all nine indexer query projections in
        # BF16 and declare the main expert quantization on each bank.
        quant = self.config["quantization"]
        for key in list(self.tensors):
            if key.endswith(".indexer.wq_b.weight"):
                stem = key.removesuffix(".weight")
                del quant[stem]
                del self.tensors[stem + ".scales"], self.tensors[stem + ".biases"]
                self.tensors[key] = "BF16", [512, 3072]
            elif ".switch_mlp." in key and key.endswith(".biases"):
                quant[key.removesuffix(".biases")] = dict(
                    bits=2, group_size=64, mode="affine"
                )
        record = assembly.verify(self.prepare())
        self.assertEqual(record["target_format"], "mistral")
        self.assertEqual(record["vision_format"], "none")

    def test_wrong_quantization_group(self):
        self.config["quantization"]["group_size"] = 32
        with self.assertRaisesRegex(models.ModelError, "affine 2-bit"):
            self.prepare()

    def test_wrong_predictor_quantization(self):
        name = "language_model.mtp.layers.0.mlp.switch_mlp.w1"
        self.config["quantization"][name]["mode"] = "affine"
        with self.assertRaisesRegex(models.ModelError, "unsupported MLX quantization"):
            self.prepare()

    def test_wrong_expert_packing(self):
        key = "language_model.model.layers.3.mlp.switch_mlp.w1.weight"
        self.tensors[key] = ("U32", [512, 4096, 96])
        with self.assertRaisesRegex(models.ModelError, "experts.w1.weight"):
            self.prepare()

    def test_missing_expert_bias(self):
        del self.tensors["language_model.model.layers.3.mlp.switch_mlp.w1.biases"]
        with self.assertRaisesRegex(models.ModelError, "biases"):
            self.prepare()

    def test_wrong_fused_projection(self):
        self.tensors["language_model.model.layers.0.self_attn.w_decay_beta.weight"] = (
            "BF16",
            [95, 3072],
        )
        with self.assertRaisesRegex(models.ModelError, "projection slice"):
            self.prepare()

    def test_unknown_tekken_split_rule(self):
        data = dict(model=dict(type="BPE"), pre_tokenizer=dict(type="ByteLevel"))
        (self.target / "tokenizer.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "pre-tokenizer"):
            Tekken(self.target / "tekken.json")

    def test_tekken_ids_instead_of_dictionary_order(self):
        tokens, _ = cached_tekken_vocab()
        vocab = {p: i for i, p in reversed(list(enumerate(tokens)))}
        data = dict(
            model=dict(type="BPE", vocab=vocab),
            pre_tokenizer=dict(
                type="Sequence",
                pretokenizers=[
                    dict(
                        type="Split",
                        pattern=dict(Regex=gguf.TEKKEN_NUM3_PATTERN),
                        behavior="Isolated",
                        invert=False,
                    ),
                    dict(type="ByteLevel", add_prefix_space=False, use_regex=False),
                ],
            ),
        )
        file = self.target / "tokenizer.json"
        file.write_text(json.dumps(data))
        tok = Tekken(self.target / "tekken.json")
        self.assertEqual(len(tok), 262144)
        self.assertEqual(tok.convert_tokens_to_ids("[INST]"), 3)
        self.assertEqual(tok.convert_tokens_to_ids("[/THINK]"), 35)
        vocab["[INST]"] = 1
        file.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "index"):
            Tekken(self.target / "tekken.json")

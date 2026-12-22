"""Nemotron-Labs Cascade-3 (Nemotron-H) GGUF metadata, Tekken tokenizer
derivation, and draftless assembly / upstream resolution tests."""

import io
import json
import tempfile
import unittest
from pathlib import Path

from tokenizers import pre_tokenizers

from dev.tests.installer_fixtures import (
    CONFIGS,
    CONTROL,
    NORMAL,
    USER_DEFINED,
    selection,
    write_gguf,
)
from install import assembly, families, gguf, hub, models, upstream

PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
TEMPLATE = (CONFIGS.parent / "chat_templates/nemotron_cascade3.jinja").read_text()
HF_CONFIG = json.loads((CONFIGS / "nemotron-cascade-3-30b-a3b/config.json").read_text())


def _nemotron_metadata(*, pre="pixtral", add_bos=False):
    kv_heads = [2 if c == "*" else 0 for c in PATTERN]
    ffn_len = [1856 if c == "E" else 0 for c in PATTERN]
    alphabet = list(pre_tokenizers.ByteLevel.alphabet())
    tokens = [
        "<unk>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[TOOL_CALLS]",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        *alphabet,
        "he",
    ]
    token_types = [
        *(CONTROL for _ in range(12)),
        *(USER_DEFINED for _ in range(4)),
        *(NORMAL for _ in alphabet),
        NORMAL,
    ]
    values = {
        "general.architecture": "nemotron_h_moe",
        "nemotron_h_moe.block_count": len(PATTERN),
        "nemotron_h_moe.context_length": 1048576,
        "nemotron_h_moe.embedding_length": 2688,
        "nemotron_h_moe.attention.head_count": 32,
        "nemotron_h_moe.attention.head_count_kv": kv_heads,
        "nemotron_h_moe.feed_forward_length": ffn_len,
        "nemotron_h_moe.attention.key_length": 128,
        "nemotron_h_moe.attention.value_length": 128,
        "nemotron_h_moe.attention.layer_norm_rms_epsilon": 1e-5,
        "nemotron_h_moe.ssm.conv_kernel": 4,
        "nemotron_h_moe.ssm.inner_size": 4096,
        "nemotron_h_moe.ssm.state_size": 128,
        "nemotron_h_moe.ssm.time_step_rank": 64,
        "nemotron_h_moe.ssm.group_count": 8,
        "nemotron_h_moe.expert_count": 128,
        "nemotron_h_moe.expert_used_count": 6,
        "nemotron_h_moe.expert_feed_forward_length": 1856,
        "nemotron_h_moe.expert_shared_count": 1,
        "nemotron_h_moe.expert_shared_feed_forward_length": 3712,
        "nemotron_h_moe.expert_weights_norm": True,
        "nemotron_h_moe.expert_weights_scale": 2.5,
        "nemotron_h_moe.expert_group_count": 1,
        "nemotron_h_moe.expert_group_used_count": 1,
        "nemotron_h_moe.vocab_size": 131072,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": pre,
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": token_types,
        "tokenizer.ggml.merges": ["h e"],
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 11,
        "tokenizer.ggml.padding_token_id": 0,
        "tokenizer.ggml.add_bos_token": add_bos,
        "tokenizer.ggml.add_eos_token": False,
        "tokenizer.chat_template": TEMPLATE,
    }
    return values


def _read_metadata(values):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nemotron.gguf"
        write_gguf(path, values)
        raw = path.read_bytes()
    return gguf.Metadata(io.BytesIO(raw))


class NemotronGgufTests(unittest.TestCase):
    def test_model_config_reconstructs_cascade3_layout(self):
        meta = _read_metadata(_nemotron_metadata())
        config = gguf.model_config(meta)
        self.assertEqual(config["model_type"], "nemotron_h")
        self.assertEqual(config["hybrid_override_pattern"], PATTERN)
        self.assertEqual(config["hidden_size"], 2688)
        self.assertEqual(config["num_hidden_layers"], 52)
        self.assertEqual(config["num_attention_heads"], 32)
        self.assertEqual(config["num_key_value_heads"], 2)
        self.assertEqual(config["head_dim"], 128)
        self.assertEqual(config["mamba_num_heads"], 64)
        self.assertEqual(config["mamba_head_dim"], 64)
        self.assertEqual(config["ssm_state_size"], 128)
        self.assertEqual(config["n_groups"], 8)
        self.assertEqual(config["conv_kernel"], 4)
        self.assertEqual(config["n_routed_experts"], 128)
        self.assertEqual(config["num_experts_per_tok"], 6)
        self.assertEqual(config["moe_intermediate_size"], 1856)
        self.assertEqual(config["n_shared_experts"], 1)
        self.assertEqual(config["moe_shared_expert_intermediate_size"], 3712)
        self.assertTrue(config["norm_topk_prob"])
        self.assertAlmostEqual(config["routed_scaling_factor"], 2.5, places=6)
        self.assertAlmostEqual(config["layer_norm_epsilon"], 1e-5, places=9)
        self.assertEqual(config["mlp_hidden_act"], "relu2")
        self.assertEqual(config["mamba_hidden_act"], "silu")
        self.assertEqual(config["eos_token_id"], 11)
        # Engine model-check accepts the derived flat config (at Cascade-3's
        # 131072 vocabulary) as Nemotron-Cascade-3-30B-A3B.
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(json.dumps(config | {"vocab_size": 131072}))
            out = json.loads(
                models.run_engine(
                    ["model-check", "mlx-affine", "none", str(cfg_path)],
                    "nemotron config check",
                )
            )
            self.assertEqual(out["family"], "Nemotron-Cascade-3-30B-A3B")

    def test_invalid_per_layer_arrays_are_rejected(self):
        # Layer 5 cannot be both attention and FFN.
        bad = _nemotron_metadata()
        bad["nemotron_h_moe.feed_forward_length"][5] = 1856
        with self.assertRaisesRegex(models.ModelError, "both attention and FFN"):
            gguf.model_config(_read_metadata(bad))

        # No attention layers.
        no_attn = _nemotron_metadata()
        no_attn["nemotron_h_moe.attention.head_count_kv"] = [0] * len(PATTERN)
        with self.assertRaisesRegex(models.ModelError, "attention.head_count_kv"):
            gguf.model_config(_read_metadata(no_attn))

        # Wrong array length.
        short = _nemotron_metadata()
        short["nemotron_h_moe.feed_forward_length"] = [0] * 10
        with self.assertRaisesRegex(
            models.ModelError, "per-layer Nemotron-H block arrays"
        ):
            gguf.model_config(_read_metadata(short))

    def test_tekken_tokenizer_profiles_and_bos_post_processor(self):
        for pre in ("pixtral", "tekken"):
            files = gguf.tokenizer_files(
                _read_metadata(_nemotron_metadata(pre=pre, add_bos=True))
            )
            tok = json.loads(files["tokenizer/tokenizer.json"])
            self.assertTrue(tok["model"]["ignore_merges"])
            self.assertEqual(tok["post_processor"]["type"], "TemplateProcessing")
            cfg = json.loads(files["tokenizer/tokenizer_config.json"])
            self.assertEqual(cfg["bos_token"], "<s>")
            self.assertEqual(cfg["eos_token"], "<|im_end|>")
            self.assertEqual(
                files["tokenizer/chat_template.jinja"].decode("utf-8"), TEMPLATE
            )

        # Non-Tekken profiles still refuse add_bos_token=True.
        bad = _nemotron_metadata(pre="qwen35", add_bos=True)
        with self.assertRaisesRegex(models.ModelError, "add_bos_token"):
            gguf.tokenizer_files(_read_metadata(bad))

    def test_draftless_assembly_and_vocabulary(self):
        family = families.named("Nemotron-Cascade-3-30B-A3B")
        self.assertIsNotNone(family)
        self.assertEqual(family.draft_repo, "")

        # _well_formed accepts draftless Nemotron record without "draft" source,
        # but still rejects drafted families missing "draft".
        base_record = {
            "version": 1,
            "model": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
            "family": "Nemotron-Cascade-3-30B-A3B",
            "target_format": "mlx-affine",
            "vision_format": "none",
            "sources": {"target": {"repo": "nvidia/x", "revision": "a" * 40}},
            "files": {},
        }
        self.assertTrue(assembly._well_formed(base_record))
        self.assertFalse(
            assembly._well_formed(base_record | {"family": "Qwen3.6-35B-A3B"})
        )

        # vocabulary() reads flat config.json when draft/config.json is absent.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(HF_CONFIG))
            self.assertEqual(assembly.vocabulary(root), 131072)

    def test_resolve_draft_handles_draftless_family(self):
        family = families.named("Nemotron-Cascade-3-30B-A3B")
        target = type("Target", (), {"listed": True})()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(
                upstream._resolve_draft(
                    family,
                    selection(root, model="nvidia/Nemotron-Labs-Cascade-3-30B-A3B"),
                    None,
                    target,
                )
            )
            with self.assertRaisesRegex(models.ModelError, "no default draft"):
                upstream._resolve_draft(
                    family,
                    selection(
                        root,
                        model="nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
                        draft_revision="a" * 40,
                    ),
                    None,
                    target,
                )
        # _changes handles draft=None cleanly.
        installed = {
            "family": "Nemotron-Cascade-3-30B-A3B",
            "target_format": "mlx-affine",
            "quantizable_weights": True,
            "reasoning": True,
            "sources": {"target": {"repo": "nvidia/x", "revision": "a" * 40}},
        }
        self.assertEqual(upstream._changes(installed, family, None), [])
        with_old_draft = {
            "family": "Nemotron-Cascade-3-30B-A3B",
            "target_format": "mlx-affine",
            "quantizable_weights": True,
            "reasoning": True,
            "sources": {
                "target": {"repo": "nvidia/x", "revision": "a" * 40},
                "draft": {"repo": "org/d", "revision": "b" * 40},
            },
        }
        self.assertEqual(
            upstream._changes(with_old_draft, family, None),
            ["its draft was removed"],
        )
        # assembly_record omits draft when draft is None.
        repo = hub.Repository("nvidia/x", "a" * 40, frozenset())
        tgt = type(
            "Target",
            (),
            {
                "family": family,
                "format": "mlx-affine",
                "vision_format": "none",
                "vision_note": None,
                "quantizable_weights": True,
                "metadata_digest": None,
                "listed": True,
                "files": {},
            },
        )()
        rec = upstream.assembly_record("nvidia/x", tgt, repo, None)
        self.assertEqual(set(rec["sources"]), {"target"})


KINDS = {"M": "mamba", "E": "moe", "*": "attention"}


class NemotronConfigTests(unittest.TestCase):
    """The engine's check (model-check) of a Nemotron-H config.json whose
    layer schedule is a layers_block_type list, as transformers 4.57's
    configs state it, in place of hybrid_override_pattern."""

    def check(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(config))
            return upstream.check_model("mlx-affine", "none", path)

    def listed(self, kinds, **changes):
        config = {k: v for k, v in HF_CONFIG.items() if k != "hybrid_override_pattern"}
        return config | {"layers_block_type": kinds} | changes

    def test_layers_block_type_states_the_pattern(self):
        cascade = families.named("Nemotron-Cascade-3-30B-A3B")
        kinds = [KINDS[c] for c in PATTERN]
        self.assertIs(self.check(self.listed(kinds)), cascade)
        # MTP layers described beside a backbone that has none are not its own.
        self.assertIs(
            self.check(
                self.listed(
                    kinds,
                    mtp_layers_block_type=["attention", "moe"],
                    num_nextn_predict_layers=0,
                )
            ),
            cascade,
        )

    def test_a_differing_or_unknown_layer_list_is_refused(self):
        kinds = [KINDS[c] for c in PATTERN]
        with self.assertRaisesRegex(models.ModelError, "layer pattern mismatch"):
            self.check(self.listed(["attention", *kinds[1:]]))
        with self.assertRaisesRegex(models.ModelError, "unknown layer kind: hybrid"):
            self.check(self.listed(["hybrid", *kinds[1:]]))


if __name__ == "__main__":
    unittest.main()

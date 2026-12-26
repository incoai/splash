"""NemoChonk Nano GGUFs (general.architecture nemochonk): derived config,
Tekken v15 tokenizer derivation, Pixtral mmproj validation, companion MTP
selection, engine model-check / vision-check, and local/upstream assembly."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from dev.tests.installer_fixtures import (
    CONTROL,
    GGML,
    NORMAL,
    FakeHub,
    selection,
    write_target,
)
from install import assembly, families, gguf, local, models, upstream
from server.tekken import Tekken

SPARSE_BLOCKS = {3, 7, 12, 17, 22, 27, 32, 36}
DENSE_BLOCKS = {0, 1, 38, 39}
MOE_BLOCKS = {
    3,
    4,
    5,
    7,
    8,
    9,
    10,
    12,
    13,
    14,
    15,
    17,
    18,
    19,
    20,
    22,
    23,
    24,
    25,
    27,
    28,
    29,
    30,
    32,
    33,
    34,
    36,
    37,
}


def _byte_to_gpt2():
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codes = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            codes.append(256 + extra)
            extra += 1
    return {byte: chr(code) for byte, code in zip(printable, codes, strict=True)}


_B2U = _byte_to_gpt2()


def tekken_vocab(size=262144):
    """Minimal valid Tekken v15 vocabulary (1000 control tokens + unique
    byte-level BPE pieces covering all 256 bytes)."""
    special = [f"<SPECIAL_{i}>" for i in range(gguf.TEKKEN_SPECIAL_TOKENS)]
    for index, text in gguf.TEKKEN_REQUIRED_CONTROLS.items():
        special[index] = text
    special[6] = "[/AVAILABLE_TOOLS]"
    special[7] = "[TOOL_RESULTS]"
    special[8] = "[/TOOL_RESULTS]"
    special[11] = "<pad>"
    special[14] = "[PREFIX]"
    special[15] = "[MIDDLE]"
    special[16] = "[SUFFIX]"
    special[17] = "[SYSTEM_PROMPT]"
    special[18] = "[/SYSTEM_PROMPT]"
    special[19] = "[TOOL_CONTENT]"
    special[24] = "[AUDIO]"
    special[25] = "[BEGIN_AUDIO]"
    special[33] = "[CALL_ID]"
    special[36] = "[MODEL_SETTINGS]"
    special[37] = "[/MODEL_SETTINGS]"
    regular = [_B2U[b] for b in range(256)]
    # Fill remaining regular tokens with unique 2-byte and 3-byte sequences.
    need = size - gguf.TEKKEN_SPECIAL_TOKENS - len(regular)
    i = 0
    while len(regular) < size - gguf.TEKKEN_SPECIAL_TOKENS:
        a = i & 0xFF
        b = (i >> 8) & 0xFF
        c = (i >> 16) & 0xFF
        if i < 65536:
            regular.append(_B2U[a] + _B2U[b])
        else:
            regular.append(_B2U[a] + _B2U[b] + _B2U[c])
        i += 1
    assert len(regular) == size - gguf.TEKKEN_SPECIAL_TOKENS and need >= 0
    tokens = special + regular
    types = [CONTROL] * gguf.TEKKEN_SPECIAL_TOKENS + [NORMAL] * len(regular)
    return tokens, types


_CACHED_VOCAB = None


def cached_tekken_vocab():
    global _CACHED_VOCAB
    if _CACHED_VOCAB is None:
        _CACHED_VOCAB = tekken_vocab()
    return _CACHED_VOCAB


def nemochonk_metadata(*, mtp_layers=0):
    tokens, types = cached_tekken_vocab()
    meta = {
        "general.architecture": "nemochonk",
        "nemochonk.block_count": 40 + mtp_layers,
        "nemochonk.embedding_length": 3072,
        "nemochonk.context_length": 1048576,
        "nemochonk.attention.head_count": 16,
        "nemochonk.attention.head_count_kv": [
            1 if i in SPARSE_BLOCKS else 0 for i in range(40)
        ],
        "nemochonk.attention.key_length": 256,
        "nemochonk.attention.value_length": 256,
        "nemochonk.attention.layer_norm_rms_epsilon": 1e-5,
        "nemochonk.feed_forward_length": [
            12288 if i in DENSE_BLOCKS else 0 for i in range(40)
        ],
        "nemochonk.expert_feed_forward_length": [
            4096 if i in MOE_BLOCKS else 0 for i in range(40)
        ],
        "nemochonk.expert_count": 512,
        "nemochonk.expert_used_count": 10,
        "nemochonk.expert_shared_count": 1,
        "nemochonk.moe_latent_size": 768,
        "nemochonk.expert_weights_scale": 3.16,
        "nemochonk.expert_weights_norm": True,
        "nemochonk.expert_gating_func": 2,
        "nemochonk.hyper_connection.count": 3,
        "nemochonk.ssm.conv_kernel": 4,
        "nemochonk.ssm.group_count": 24,
        "nemochonk.ssm.state_size": 128,
        "nemochonk.ssm.time_step_rank": 24,
        "nemochonk.ssm.inner_size": 1536,
        "nemochonk.attention.indexer.head_count": 4,
        "nemochonk.attention.indexer.key_length": 128,
        "nemochonk.attention.indexer.top_k": 2048,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "tekken-num3",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
        "tokenizer.ggml.unknown_token_id": 0,
        "tokenizer.ggml.add_bos_token": True,
        "tokenizer.ggml.add_eos_token": False,
    }
    if mtp_layers:
        meta["nemochonk.nextn_predict_layers"] = mtp_layers
    return meta


def _pad4(extents, pad):
    if not pad:
        return list(extents)
    return list(extents) + [1] * (4 - len(extents))


def _sparse_tensors(prefix, linear_kind, pad):
    lk = GGML[linear_kind]
    f32 = GGML["F32"]
    return [
        (f"{prefix}attn_q.weight", _pad4([3072, 4096], pad), lk),
        (f"{prefix}attn_k.weight", _pad4([3072, 256], pad), lk),
        (f"{prefix}attn_v.weight", _pad4([3072, 256], pad), lk),
        (f"{prefix}attn_output.weight", _pad4([4096, 3072], pad), lk),
        (f"{prefix}indexer.attn_q_b.weight", _pad4([3072, 512], pad), lk),
        (f"{prefix}indexer.attn_k.weight", _pad4([3072, 128], pad), lk),
        (f"{prefix}indexer.proj.weight", _pad4([3072, 4], pad), f32),
        (f"{prefix}indexer.q_norm.weight", _pad4([3072], pad), f32),
        (f"{prefix}indexer.q_norm.bias", _pad4([3072], pad), f32),
        (f"{prefix}indexer.k_norm.weight", _pad4([128], pad), f32),
        (f"{prefix}indexer.k_norm.bias", _pad4([128], pad), f32),
    ]


def _moe_tensors(prefix, linear_kind, pad):
    lk = GGML[linear_kind]
    f32 = GGML["F32"]
    mx = GGML["MXFP4"]
    return [
        (f"{prefix}ffn_up_shexp.weight", _pad4([3072, 4096], pad), lk),
        (f"{prefix}ffn_down_shexp.weight", _pad4([4096, 3072], pad), lk),
        (f"{prefix}ffn_gate_inp.weight", _pad4([3072, 512], pad), f32),
        (f"{prefix}ffn_latent_down.weight", _pad4([3072, 768], pad), lk),
        (f"{prefix}ffn_latent_up.weight", _pad4([768, 3072], pad), lk),
        (f"{prefix}exp_probs_b.bias", _pad4([512], pad), f32),
        (f"{prefix}ffn_routed_norm.weight", _pad4([768], pad), f32),
        (f"{prefix}ffn_up_exps.weight", _pad4([768, 4096, 512], pad), mx),
        (f"{prefix}ffn_down_exps.weight", _pad4([4096, 768, 512], pad), mx),
    ]


def nemochonk_target_tensors(linear_kind="BF16", *, pad4=True):
    lk = GGML[linear_kind]
    f32 = GGML["F32"]
    tensors = [
        ("token_embd.weight", _pad4([3072, 262144], pad4), lk),
        ("hc_head_read.weight", _pad4([3], pad4), f32),
        ("output_norm.weight", _pad4([3072], pad4), f32),
        ("output.weight", _pad4([3072, 262144], pad4), lk),
    ]
    for b in range(40):
        p = f"blk.{b}."
        tensors += [
            (f"{p}attn_norm.weight", _pad4([3072], pad4), f32),
            (f"{p}hc_attn_read.weight", _pad4([3], pad4), f32),
            (f"{p}hc_attn_write.weight", _pad4([3], pad4), f32),
            (f"{p}hc_attn_mix.weight", _pad4([3, 3], pad4), f32),
        ]
        if b in SPARSE_BLOCKS:
            tensors += _sparse_tensors(p, linear_kind, pad4)
        else:
            tensors += [
                (f"{p}attn_q.weight", _pad4([3072, 3072], pad4), lk),
                (f"{p}attn_k.weight", _pad4([3072, 9216], pad4), lk),
                (f"{p}attn_v.weight", _pad4([3072, 4608], pad4), lk),
                (f"{p}attn_gate.weight", _pad4([3072, 1536], pad4), lk),
                (f"{p}ssm_beta.weight", _pad4([3072, 72], pad4), lk),
                (f"{p}ssm_alpha.weight", _pad4([3072, 24], pad4), lk),
                (f"{p}ssm_conv1d.weight", _pad4([4, 16896], pad4), f32),
                (f"{p}ssm_a.weight", _pad4([24], pad4), f32),
                (f"{p}ssm_dt.bias", _pad4([24], pad4), f32),
                (f"{p}ssm_norm.weight", _pad4([1536], pad4), f32),
                (f"{p}attn_output.weight", _pad4([1536, 3072], pad4), lk),
            ]
        if b in DENSE_BLOCKS or b in MOE_BLOCKS:
            tensors += [
                (f"{p}ffn_norm.weight", _pad4([3072], pad4), f32),
                (f"{p}hc_ffn_read.weight", _pad4([3], pad4), f32),
                (f"{p}hc_ffn_write.weight", _pad4([3], pad4), f32),
                (f"{p}hc_ffn_mix.weight", _pad4([3, 3], pad4), f32),
            ]
        if b in DENSE_BLOCKS:
            tensors += [
                (f"{p}ffn_up.weight", _pad4([3072, 12288], pad4), lk),
                (f"{p}ffn_down.weight", _pad4([12288, 3072], pad4), lk),
            ]
        elif b in MOE_BLOCKS:
            tensors += [
                (f"{p}hc_moe_read.weight", _pad4([3], pad4), f32),
                (f"{p}ffn_pre_exp_norm.weight", _pad4([3072], pad4), f32),
            ] + _moe_tensors(p, linear_kind, pad4)
    return tensors


def nemochonk_mtp_tensors(linear_kind="BF16", *, pad4=False):
    lk = GGML[linear_kind]
    f32 = GGML["F32"]
    p = "blk.40."
    return (
        [
            (f"{p}nextn.enorm.weight", _pad4([3072], pad4), f32),
            (f"{p}nextn.hnorm.weight", _pad4([3072], pad4), f32),
            (f"{p}nextn.eh_proj.weight", _pad4([6144, 3072], pad4), lk),
            (f"{p}attn_norm.weight", _pad4([3072], pad4), f32),
            (f"{p}ffn_pre_exp_norm.weight", _pad4([3072], pad4), f32),
            (f"{p}ffn_norm.weight", _pad4([3072], pad4), f32),
            (f"{p}nextn.shared_head_norm.weight", _pad4([3072], pad4), f32),
        ]
        + _sparse_tensors(p, linear_kind, pad4)
        + _moe_tensors(p, linear_kind, pad4)
    )


def pixtral_metadata():
    return {
        "general.architecture": "clip",
        "clip.projector_type": "pixtral",
        "clip.use_silu": True,
        "clip.rope.freq_base": 10000.0,
        "clip.vision.block_count": 30,
        "clip.vision.embedding_length": 2048,
        "clip.vision.attention.head_count": 16,
        "clip.vision.feed_forward_length": 6144,
        "clip.vision.projection_dim": 3072,
        "clip.vision.patch_size": 14,
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.image_size": 1540,
        "clip.vision.attention.layer_norm_epsilon": 1e-5,
        "clip.vision.image_mean": [
            0.48145467042922974,
            0.45782750844955444,
            0.40821072459220886,
        ],
        "clip.vision.image_std": [
            0.2686295509338379,
            0.2613025903701782,
            0.27577710151672363,
        ],
    }


def pixtral_tensors(weight_kind="BF16"):
    wk = GGML[weight_kind]
    f32 = GGML["F32"]
    tensors = [
        (
            "v.patch_embd.weight",
            [14, 14, 3, 2048],
            f32 if weight_kind == "BF16" else wk,
        ),
        ("v.pre_ln.weight", [2048], f32),
        ("mm.input_norm.weight", [2048], f32),
        ("mm.patch_merger.weight", [8192, 2048], f32 if weight_kind == "BF16" else wk),
        ("mm.1.weight", [2048, 3072], wk),
        ("mm.2.weight", [3072, 3072], wk),
        ("v.token_embd.img_break", [3072], f32),
    ]
    for i in range(30):
        p = f"v.blk.{i}."
        tensors += [
            (f"{p}ln1.weight", [2048], f32),
            (f"{p}attn_q.weight", [2048, 2048], wk),
            (f"{p}attn_k.weight", [2048, 2048], wk),
            (f"{p}attn_v.weight", [2048, 2048], wk),
            (f"{p}attn_out.weight", [2048, 2048], wk),
            (f"{p}ln2.weight", [2048], f32),
            (f"{p}ffn_gate.weight", [2048, 6144], wk),
            (f"{p}ffn_up.weight", [2048, 6144], wk),
            (f"{p}ffn_down.weight", [6144, 2048], wk),
        ]
    return tensors


def write_sparse_mmproj(path, metadata, tensors):
    """Write a GGUF header and sparsely extend it past the largest tensor
    payload so SourceContents::Files checks pass with zero disk footprint."""
    write_target(path, metadata, tensors)
    size = path.stat().st_size
    aligned = (size + 31) & ~31
    max_bytes = 0
    for _, dims, kind in tensors:
        elems = 1
        for d in dims:
            elems *= d
        bpe = 4 if kind == GGML["F32"] else 2
        max_bytes = max(max_bytes, elems * bpe)
    os.truncate(path, aligned + max_bytes)
    return path


class NemoChonkGgufTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_derived_config_and_tekken_tokenizer(self):
        target_path = write_target(
            self.root / "nano.gguf",
            nemochonk_metadata(),
            nemochonk_target_tensors("BF16"),
        )
        vision_path = write_target(
            self.root / "mmproj-BF16.gguf", pixtral_metadata(), pixtral_tensors("BF16")
        )
        derived = gguf.derived_files(target_path, vision_path)
        self.assertEqual(set(derived), set(gguf.TEKKEN_DERIVED_FILES))

        config = json.loads(derived["config.json"])
        self.assertEqual(config["model_type"], "nemochonk")
        text = config["text_config"]
        self.assertEqual(text["model_type"], "nemochonk")
        self.assertEqual(text["num_hidden_layers"], 40)
        self.assertEqual(text["hidden_size"], 3072)
        self.assertEqual(text["vocab_size"], 262144)
        self.assertEqual(text["num_key_value_heads"], 1)
        self.assertEqual(text["attention_layers"], sorted(SPARSE_BLOCKS))
        self.assertEqual(text["dense_layers"], sorted(DENSE_BLOCKS))
        self.assertEqual(text["moe_layers"], sorted(MOE_BLOCKS))
        self.assertEqual(config["vision_config"]["model_type"], "pixtral")
        self.assertEqual(config["vision_config"]["patch_size"], 14)

        tekken_path = self.root / "tekken.json"
        tekken_path.write_bytes(derived["tokenizer/tekken.json"])
        tok = Tekken(tekken_path)
        self.assertEqual(len(tok), 262144)
        self.assertEqual(tok.eos_token_id, 2)
        self.assertEqual(tok.convert_tokens_to_ids("[INST]"), 3)
        self.assertEqual(tok.convert_tokens_to_ids("[/THINK]"), 35)

    def test_tekken_derivation_refuses_corrupt_control_token(self):
        meta = nemochonk_metadata()
        bad_tokens = list(meta["tokenizer.ggml.tokens"])
        bad_tokens[35] = "[WRONG]"
        meta["tokenizer.ggml.tokens"] = bad_tokens
        path = write_target(self.root / "bad.gguf", meta, ())
        with self.assertRaisesRegex(models.ModelError, "control token"):
            gguf.derived_files(path)

    def test_pixtral_processor_validation(self):
        family = families.named("NemoChonk-Nano-95B-A7B")
        vision_path = write_target(
            self.root / "mmproj-BF16.gguf", pixtral_metadata(), pixtral_tensors("BF16")
        )
        proc = gguf.processor_config(gguf.Metadata(vision_path, tensors=True))
        upstream._validate_processor(proc, family)
        bad = proc | {"image_mean": [0.5, 0.5, 0.5]}
        with self.assertRaises(models.ModelError):
            upstream._validate_processor(bad, family)

    def test_engine_model_check_and_vision_check_bf16_and_q8(self):
        for label, kind, want_quantizable in (
            ("UD-Q8_K_XL", "BF16", True),
            ("UD-Q4_K_XL", "Q8_0", False),
        ):
            case_dir = self.root / label
            target_dir = case_dir / "target"
            pred_dir = case_dir / "predictor"
            vision_dir = case_dir / "vision"
            target_dir.mkdir(parents=True)
            pred_dir.mkdir(parents=True)
            vision_dir.mkdir(parents=True)

            target_file = write_target(
                target_dir / f"nano-{label}.gguf",
                nemochonk_metadata(),
                nemochonk_target_tensors(kind, pad4=True),
            )
            write_target(
                pred_dir / "mtp.gguf",
                {"general.architecture": "nemochonk"},
                nemochonk_mtp_tensors(kind, pad4=(kind == "Q8_0")),
            )
            mmproj_kind = "BF16" if kind == "BF16" else "F16"
            mmproj_file = write_target(
                vision_dir / "mmproj.gguf",
                pixtral_metadata(),
                pixtral_tensors(mmproj_kind),
            )
            config_path = case_dir / "config.json"
            config_path.write_bytes(
                models.json_bytes(
                    gguf.model_config(
                        gguf.Metadata(target_file),
                        gguf.Metadata(mmproj_file, tensors=True),
                    )
                )
            )
            checked = upstream._model_check(
                "gguf", "gguf", config_path, target_dir, None
            )
            self.assertEqual(checked["family"], "NemoChonk-Nano-95B-A7B")
            self.assertEqual(checked["quantizable_weights"], want_quantizable)
            models.run_engine(
                [
                    "vision-check",
                    "gguf",
                    "gguf",
                    str(config_path),
                    str(case_dir),
                    "headers",
                ],
                "vision check",
            )

    def test_low_bit_pack_drafts_with_its_mtp_file_and_loads_only_the_layer(self):
        """The types of unsloth's UD-IQ2_XXS pack with its Q8_0 MTP file, which
        repeats the embedding and the head: neither copy is planned."""
        kinds = {
            "token_embd": "Q4_K",
            "output": "Q5_K",
            "attn_k": "Q4_K",
            "attn_gate": "Q6_K",
            "ffn_up": "IQ4_XS",
            "ffn_down": "Q4_K",
        }
        kept = {"ssm_beta", "ssm_alpha", "ffn_latent_down", "ffn_latent_up"}

        def packed(name, extents, kind):
            block, _, part = name.removesuffix(".weight").rpartition(".")
            if part in ("ffn_up_exps", "ffn_down_exps"):
                even = int(block.rpartition(".")[2]) % 2
                pairs = {
                    "ffn_up_exps": ("IQ2_XXS", "IQ2_XS"),
                    "ffn_down_exps": ("IQ1_S", "IQ2_S"),
                }
                return name, extents, GGML[pairs[part][even]]
            if kind != GGML["Q8_0"] or part in kept:
                return name, extents, kind
            if "indexer" in name or (
                part in ("attn_k", "attn_v") and extents[1] == 256
            ):
                return name, extents, kind
            return name, extents, GGML[kinds.get(part, "Q5_K")]

        target = [packed(*t) for t in nemochonk_target_tensors("Q8_0")]
        layer = nemochonk_mtp_tensors("Q8_0")
        copies = [
            (name, [3072, 262144], GGML["Q8_0"])
            for name in ("token_embd.weight", "output.weight")
        ]
        planned = {}
        for label, predictor in (
            ("none", None),
            ("layer", layer),
            ("file", copies + layer),
        ):
            case_dir = self.root / label
            (case_dir / "target").mkdir(parents=True)
            path = write_target(
                case_dir / "target/nano.gguf", nemochonk_metadata(), target
            )
            if predictor:
                (case_dir / "predictor").mkdir()
                write_target(
                    case_dir / "predictor/mtp.gguf",
                    {"general.architecture": "nemochonk"},
                    predictor,
                )
            config_path = case_dir / "config.json"
            config_path.write_bytes(
                models.json_bytes(gguf.model_config(gguf.Metadata(path)))
            )
            checked = upstream._model_check(
                "gguf", "none", config_path, path.parent, None
            )
            planned[label] = checked["weight_bytes"]["auto"]
        self.assertEqual(planned["file"], planned["layer"])
        # The experts in MXFP4, 1.59 GiB, and the rest of the layer.
        experts = 2 * 512 * 768 * 4096 // 32 * 17
        self.assertGreater(planned["layer"] - planned["none"], experts)
        self.assertLess(planned["layer"] - planned["none"], experts + (128 << 20))

    def test_upstream_selects_matching_mtp_and_vision_without_external_draft(self):
        def populate(repo_dir):
            (repo_dir / "UD-Q8_K_XL").mkdir(parents=True)
            (repo_dir / "UD-Q4_K_XL").mkdir(parents=True)
            (repo_dir / "mtp").mkdir(parents=True)
            write_target(
                repo_dir / "UD-Q8_K_XL/Nano-UD-Q8_K_XL.gguf",
                nemochonk_metadata(),
                nemochonk_target_tensors("BF16"),
            )
            write_target(
                repo_dir / "UD-Q4_K_XL/Nano-UD-Q4_K_XL.gguf",
                nemochonk_metadata(),
                nemochonk_target_tensors("Q8_0"),
            )
            write_target(
                repo_dir / "mtp-Nano-Q8_0.gguf",
                {"general.architecture": "nemochonk"},
                nemochonk_mtp_tensors("Q8_0", pad4=True),
            )
            write_target(
                repo_dir / "mtp/mtp-Nano-BF16.gguf",
                {"general.architecture": "nemochonk"},
                nemochonk_mtp_tensors("BF16", pad4=False),
            )
            write_sparse_mmproj(
                repo_dir / "mmproj-BF16.gguf",
                pixtral_metadata(),
                pixtral_tensors("BF16"),
            )
            write_sparse_mmproj(
                repo_dir / "mmproj-F16.gguf",
                pixtral_metadata(),
                pixtral_tensors("F16"),
            )

        hub_fake = FakeHub(self, self.root / "hub")
        hub_fake.publish("unsloth/Nano-GGUF", "a" * 40, populate)
        for variant, expected_mtp, expected_quant in (
            ("UD-Q8_K_XL", "mtp/mtp-Nano-BF16.gguf", True),
            ("UD-Q4_K_XL", "mtp-Nano-Q8_0.gguf", False),
        ):
            models_dir = self.root / f"models-{variant}"
            chosen = selection(
                models_dir, f"unsloth/Nano-GGUF:{variant}", language_only=False
            )
            outcome = upstream.prepare(chosen)
            self.assertEqual(outcome, upstream.UPDATED)
            record = assembly.verify(chosen.link)
            self.assertEqual(record["family"], "NemoChonk-Nano-95B-A7B")
            self.assertEqual(record["target_format"], "gguf")
            self.assertEqual(record["vision_format"], "gguf")
            self.assertEqual(set(record["sources"]), {"target"})
            self.assertEqual(record["quantizable_weights"], expected_quant)
            self.assertEqual(record["reasoning"], Tekken.reasoning)
            self.assertIn(assembly.GGUF_PREDICTOR, record["files"])
            self.assertTrue(
                record["files"][assembly.GGUF_PREDICTOR]["path"].endswith(
                    expected_mtp.rsplit("/", 1)[-1]
                )
            )
            self.assertIn(assembly.GGUF_VISION, record["files"])
            self.assertTrue(
                record["files"][assembly.GGUF_VISION]["path"].endswith(
                    "mmproj-BF16.gguf"
                )
            )
            self.assertIn("tokenizer/tekken.json", record["files"])
            self.assertNotIn("tokenizer/tokenizer.json", record["files"])
            self.assertEqual(assembly.vocabulary(chosen.link), 262144)

    def test_upstream_falls_back_to_text_only_without_mmproj_or_mtp(self):
        def populate(root):
            root.mkdir(parents=True, exist_ok=True)
            write_target(
                root / "Nano-Q8.gguf",
                nemochonk_metadata(),
                nemochonk_target_tensors("Q8_0"),
            )

        hub_fake = FakeHub(self, self.root / "hub")
        hub_fake.publish("community/Nano-TextOnly-GGUF", "b" * 40, populate)
        models_dir = self.root / "models-textonly"
        chosen = selection(
            models_dir, "community/Nano-TextOnly-GGUF", language_only=False
        )
        self.assertEqual(upstream.prepare(chosen), upstream.UPDATED)
        record = assembly.verify(chosen.link)
        self.assertEqual(record["vision_format"], "none")
        self.assertNotIn(assembly.GGUF_PREDICTOR, record["files"])
        self.assertIn("vision_unavailable", record)

    def test_prepare_local_model_pairs_companion_mtp_and_optional_dflash2(self):
        local_dir = self.root / "local-nano"
        variant_dir = local_dir / "UD-Q4_K_XL"
        variant_dir.mkdir(parents=True)
        gguf_file = write_target(
            variant_dir / "Nano-UD-Q4_K_XL.gguf",
            nemochonk_metadata(),
            nemochonk_target_tensors("Q8_0"),
        )
        write_target(
            local_dir / "mtp-Nano-Q8_0.gguf",
            {"general.architecture": "nemochonk"},
            nemochonk_mtp_tensors("Q8_0", pad4=True),
        )
        models_dir = self.root / "local-models"
        prepared = local.prepare_local_model(gguf_file, models_dir=models_dir)
        record = assembly.verify(prepared)
        self.assertEqual(record["family"], "NemoChonk-Nano-95B-A7B")
        self.assertEqual(record["vision_format"], "none")
        self.assertIn(assembly.GGUF_PREDICTOR, record["files"])
        self.assertIn("tokenizer/tekken.json", record["files"])
        self.assertEqual(assembly.vocabulary(prepared), 262144)

        # Valid local DFlash2 checkpoint is accepted and verified by model-check.
        valid_draft = self.root / "valid-dflash2"
        valid_draft.mkdir()
        (valid_draft / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["DFlash2DraftModel"],
                    "hidden_size": 3072,
                    "vocab_size": 262144,
                    "head_dim": 128,
                    "sliding_window": 2048,
                    "rms_norm_eps": 1e-6,
                    "hidden_act": "silu",
                    "attention_bias": False,
                    "tie_word_embeddings": False,
                    "num_hidden_layers": 5,
                    "intermediate_size": 6144,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "is_causal": False,
                    "layer_types": ["sliding_attention"] * 5,
                    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
                    "dflash_config": {
                        "block_size": 8,
                        "conv_group_size": 16,
                        "conv_kernel_size": 2,
                        "selector_rank": 256,
                        "selector_top_k": 16,
                        "mask_token_id": 500,
                        "target_layer_ids": [5, 21, 39, 57, 72],
                    },
                }
            )
        )
        (valid_draft / "model.safetensors").write_bytes(
            (2).to_bytes(8, "little") + b"{}"
        )
        prepared_draft = local.prepare_local_model(
            gguf_file, draft=valid_draft, models_dir=models_dir
        )
        draft_record = assembly.verify(prepared_draft)
        self.assertEqual(set(draft_record["sources"]), {"target", "draft"})
        self.assertIn("draft/model.safetensors", draft_record["files"])

        # TensorFold block_readout 40-block 24Q/8KV 16-row 4-tap NoPE draft is accepted.
        tf_draft = self.root / "tensorfold-dflash2"
        tf_draft.mkdir()
        tf_cfg = {
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 3072,
            "vocab_size": 262144,
            "draft_vocab_size": 262144,
            "head_dim": 128,
            "sliding_window": 4096,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": False,
            "num_hidden_layers": 5,
            "num_target_layers": 40,
            "intermediate_size": 12288,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "is_causal": False,
            "layer_types": ["sliding_attention"] * 4 + ["full_attention"],
            "no_rope_layers": [4],
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "dflash_config": {
                "block_size": 16,
                "conv_group_size": 16,
                "conv_kernel_size": 4,
                "selector_rank": 256,
                "selector_top_k": 32,
                "mask_token_id": 999,
                "tap_mode": "block_readout",
                "target_layer_ids": [0, 10, 19, 29, 39],
            },
        }
        (tf_draft / "config.json").write_text(json.dumps(tf_cfg))
        (tf_draft / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
        prepared_tf = local.prepare_local_model(
            gguf_file, draft=tf_draft, models_dir=models_dir
        )
        tf_record = assembly.verify(prepared_tf)
        self.assertEqual(set(tf_record["sources"]), {"target", "draft"})
        self.assertIn("draft/model.safetensors", tf_record["files"])

        # Out-of-range no_rope_layers index is rejected by model-check.
        bad_nope = self.root / "bad-nope-dflash2"
        bad_nope.mkdir()
        bad_nope_cfg = dict(tf_cfg, no_rope_layers=[5])
        (bad_nope / "config.json").write_text(json.dumps(bad_nope_cfg))
        (bad_nope / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
        with self.assertRaisesRegex(models.ModelError, "no_rope_layers"):
            local.prepare_local_model(gguf_file, draft=bad_nope, models_dir=models_dir)

        # Incompatible draft target_layer_ids is rejected by model-check.
        bad_draft = self.root / "bad-dflash2"
        bad_draft.mkdir()
        bad_cfg = json.loads((valid_draft / "config.json").read_text())
        bad_cfg["dflash_config"]["target_layer_ids"] = [1, 2, 3, 4, 5]
        (bad_draft / "config.json").write_text(json.dumps(bad_cfg))
        (bad_draft / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
        with self.assertRaisesRegex(models.ModelError, "target_layer_ids"):
            local.prepare_local_model(gguf_file, draft=bad_draft, models_dir=models_dir)


if __name__ == "__main__":
    unittest.main()

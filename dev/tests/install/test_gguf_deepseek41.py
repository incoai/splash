"""DeepSeek-V4.1's GGUFs (general.architecture deepseek41) in llama.cpp's
layout: the configuration and tokenizer the installer derives from the headers
of the IQ1_M files of ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
(revision 65d53bc8be65123e255ff02f3ded958b6dbf54fd), the engine's check of
their tensors, the last part of six, the Engram tables, which every variant
shares as a file of its own name, and the selection of their split files at
the repository's root. Their metadata (but the token map's 129280 entries) and
the tensor table of all six parts, read from the files' headers, are fixtures
(dev/tests/fixtures/model-configs/deepseek-v4.1-flash), and so is the
config.json of the release they were made from,
deepseek-ai/DeepSeek-V4.1-Flash-1017 (revision
1bae0e1088993b9b82de08f59de5be5a34e42170). So is the tensor table of the six
parts of ggml-org/DeepSeek-V4.1-Flash-1017-GGUF's Q2_K (revision
33ccae11627e538a0df9440caa15cdceace0c185, gguf-tensors-Q2_K.json), whose
compressors and indexers are Q8_0."""

import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tokenizers import Tokenizer, pre_tokenizers

from dev.tests import fixture_files
from dev.tests.installer_fixtures import (
    CONFIGS,
    CONTROL,
    DEEPSEEK,
    GGML,
    NORMAL,
    USER_DEFINED,
)
from install import assembly, gguf, local, models, upstream

FIXTURES = CONFIGS / DEEPSEEK.name.lower()
TEMPLATE = (CONFIGS.parent / "chat_templates/deepseek41.jinja").read_text()
ENGRAM = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
SOURCE = "1bae0e1088993b9b82de08f59de5be5a34e42170"
VOCABULARY = 129280
# DeepSeek's added tokens the tests read, at their IDs and of the types the
# real files give them: its control tokens, its roles among them, special,
# and the tags its template writes in text, user-defined and not special.
ADDED = {
    0: ("<｜begin▁of▁sentence｜>", CONTROL),
    1: ("<｜end▁of▁sentence｜>", CONTROL),
    2: ("<｜▁pad▁｜>", CONTROL),
    128799: ("<｜System｜>", CONTROL),
    128803: ("<｜User｜>", CONTROL),
    128804: ("<｜Assistant｜>", CONTROL),
    128821: ("<think>", USER_DEFINED),
    128822: ("</think>", USER_DEFINED),
    128825: ("｜DSML｜", USER_DEFINED),
}
# The keys of DeepSeek's config.json no GGUF header states: training
# settings, the router's top-k method its correction bias implies, the
# vocabularies the Engram hash's primes and token map were made from, and
# the DSpark and MTP layers the GGUFs leave out.
UNSTATED = {
    "attention_bias",
    "attention_dropout",
    "hidden_act",
    "initializer_range",
    "tie_word_embeddings",
    "topk_method",
    "use_cache",
    "engram_vocab_size",
    "engram_compressed_vocab_size",
    "num_nextn_predict_layers",
    "dspark_block_size",
    "dspark_markov_rank",
    "dspark_n_routed_experts",
    "dspark_noise_token_id",
    "dspark_num_experts_per_tok",
    "dspark_target_layer_ids",
}
# The Engram tables' one tensor, the rows of every Engram layer's heads.
TABLE = ("per_layer_token_embd.weight", [256, 768022850], GGML["IQ4_NL"])


def header_values():
    """The first file's metadata: the fixture's, a token map onto the Engram
    hash's compressed ids, and a tokenizer of DeepSeek's 129280 tokens, the
    added tokens the tests read at their IDs."""
    metadata = json.loads((FIXTURES / "gguf-metadata.json").read_text())
    tokens = [f"[base{index}]" for index in range(VOCABULARY)]
    types = [NORMAL] * VOCABULARY
    base = sorted(pre_tokenizers.ByteLevel.alphabet()) + ["12", "123"]
    tokens[3 : 3 + len(base)] = base
    for index, (text, kind) in ADDED.items():
        tokens[index], types[index] = text, kind
    return metadata | {
        "deepseek41.engram.token_map": [token % 99092 for token in range(VOCABULARY)],
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "joyai-llm",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": ["1 2", "12 3"],
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 1,
        "tokenizer.ggml.padding_token_id": 1,
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.ggml.add_eos_token": False,
        "tokenizer.chat_template": TEMPLATE,
    }


def tensor_table(fixture="gguf-tensors.json"):
    """The real files' tensors: name, extents and type, in their order."""
    return [
        (name, extents, GGML[kind])
        for name, (kind, extents) in json.loads(
            (FIXTURES / fixture).read_text()
        ).items()
    ]


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


class DeepSeek41GgufTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def metadata(self, values=None, tensors=(), name="deepseek41.gguf"):
        path = fixture_files.write_gguf(
            self.root / name,
            header_values() if values is None else values,
            [(tensor, extents, kind, b"") for tensor, extents, kind in tensors],
        )
        return gguf.Metadata(path, tensors=True)

    def shared_part(self, values=None, name=ENGRAM):
        """The Engram tables' file, the last of six parts, which states no
        architecture of its own."""
        values = {
            "general.name": "DeepSeek-V4.1-Flash-1017 Engram tables",
            "deepseek41.engram.source": SOURCE,
            "split.no": 5,
            "split.count": 6,
            "split.tensors.count": len(tensor_table()),
        } | (values or {})
        return self.metadata(values, [TABLE], name=name)

    def test_the_derived_config_is_deepseek_s_own(self):
        config = gguf.model_config(self.metadata())
        release = json.loads((FIXTURES / "config.json").read_text())
        self.assertEqual(config["model_type"], release["model_type"])
        text, expected = config["text_config"], release["text_config"]
        # Every key of the release's text config but those no header states,
        # each of the header's value (its floats at f32), and the routed
        # experts again as num_experts, by which the engine plans a GGUF MoE.
        self.assertEqual(set(expected) - set(text), UNSTATED)
        self.assertEqual(set(text) - set(expected), {"num_experts", "eos_token_id"})
        for key in set(expected) & set(text):
            value = expected[key]
            if isinstance(value, float):
                self.assertEqual(text[key], f32(value), key)
            elif key == "rope_scaling":
                self.assertEqual(
                    text[key],
                    {
                        k: f32(v) if isinstance(v, float) else v
                        for k, v in value.items()
                    },
                )
            else:
                self.assertEqual(text[key], value, key)
        self.assertEqual(text["num_experts"], expected["n_routed_experts"])
        self.assertEqual(text["eos_token_id"], release["eos_token_id"])

    def test_metadata_the_config_cannot_state_is_refused(self):
        offsets = header_values()["deepseek41.ple.head_offsets"]
        for key, value, refusal in (
            ("deepseek41.expert_gating_func", 2, "expert gating function"),
            ("deepseek41.rope.scaling.type", "linear", "RoPE scaling"),
            ("deepseek41.swiglu_clamp_shexp", [7.0] * 40, "SwiGLU clamps"),
            ("deepseek41.attention.kv_source_layers", [8, 2], "kv_source_layers"),
            ("deepseek41.ple.layers", [1, 40], "ple.layers"),
            # Each head's rows follow the one before's in the one table.
            ("deepseek41.ple.head_offsets", [0, *offsets[2:], 0], "head_offsets"),
            ("deepseek41.ple.head_vocab_sizes", [16000057] * 47, "head_vocab_sizes"),
            # The layout ISTA-DASLab published before llama.cpp's.
            ("deepseek41.engram.file", ENGRAM, "until October 27, 2026"),
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(models.ModelError, refusal):
                    gguf.model_config(self.metadata(header_values() | {key: value}))

    def test_the_derived_tokenizer_splits_as_deepseek_s(self):
        files = gguf.tokenizer_files(self.metadata())
        backend = json.loads(files["tokenizer/tokenizer.json"])
        # DeepSeek's three splits, then byte-level BPE, without a normalizer.
        self.assertIsNone(backend["normalizer"])
        self.assertEqual(
            [part["type"] for part in backend["pre_tokenizer"]["pretokenizers"]],
            ["Split", "Split", "Split", "ByteLevel"],
        )
        tokenizer = Tokenizer.from_str(files["tokenizer/tokenizer.json"].decode())
        pieces = tokenizer.pre_tokenizer.pre_tokenize_str
        for text, spans in (
            # Digits in runs of three; a run of Han and katakana apart.
            ("12345", [(0, 3), (3, 5)]),
            ("中文テストabc", [(0, 5), (5, 8)]),
            # A punctuation mark opens the letters after it, and a run of
            # punctuation keeps its newlines.
            (".dotfile", [(0, 8)]),
            ("a, b!\n\n", [(0, 1), (1, 2), (2, 4), (4, 7)]),
        ):
            self.assertEqual([span for _, span in pieces(text)], spans, text)
        # Control tokens are special; the tags the template writes are text.
        self.assertEqual(
            tokenizer.encode("<｜User｜><think>｜DSML｜<｜end▁of▁sentence｜>").ids,
            [128803, 128821, 128825, 1],
        )
        self.assertEqual(files["tokenizer/chat_template.jinja"].decode(), TEMPLATE)

    def check(self, tensors):
        """The family the engine's check finds in a header of tensors (the
        real files' as one file, as it reads a split GGUF's as one)."""
        headers = self.root / "target"
        headers.mkdir(exist_ok=True)
        fixture_files.write_gguf(
            headers / "model.gguf",
            header_values(),
            [(tensor, extents, kind, b"") for tensor, extents, kind in tensors],
        )
        config = self.root / "config.json"
        config.write_bytes(models.json_bytes(gguf.model_config(self.metadata())))
        return upstream.check_model("gguf", "none", config, gguf_headers=headers)

    def test_the_engine_plans_every_tensor_of_the_real_files(self):
        self.assertIs(self.check(tensor_table()), DEEPSEEK)

    def test_the_engine_plans_q8_0_compressors_and_indexers(self):
        # ggml-org's Q2_K stores the compressors' and indexers' projections
        # as Q8_0, which the float projection runs as stored.
        table = tensor_table("gguf-tensors-Q2_K.json")
        self.assertIn(("blk.2.indexer.attn_k.weight", [512, 128], GGML["Q8_0"]), table)
        self.assertIs(self.check(table), DEEPSEEK)

    def test_the_engine_plans_q5_k_compressor_gates(self):
        # orcarouter's abliterated Mix-256G stores the compressors' gates of
        # layers 2, 8 and 14 as Q5_K beside Q8_0 compressors and indexers.
        gates = {f"blk.{layer}.attn_compressor_gate.weight" for layer in (2, 8, 14)}
        table = [
            (name, extents, GGML["Q5_K"] if name in gates else kind)
            for name, extents, kind in tensor_table("gguf-tensors-Q2_K.json")
        ]
        self.assertEqual(
            sum(kind == GGML["Q5_K"] for name, _, kind in table if name in gates), 3
        )
        self.assertIs(self.check(table), DEEPSEEK)

    def test_the_engine_refuses_what_it_does_not_read(self):
        table = tensor_table()
        without_gate = [t for t in table if t[0] != "blk.2.attn_compressor_gate.weight"]
        sinks_q8 = [
            (name, extents, GGML["Q8_0"] if name == "blk.0.attn_sinks.weight" else kind)
            for name, extents, kind in table
        ]
        for tensors, refusal in (
            (without_gate, r"attn_compressor_gate\.weight \(missing\) in 1 layer"),
            (sinks_q8, r"attn_sinks\.weight \(Q8_0\) in 1 layer"),
        ):
            with self.subTest(refusal=refusal):
                with self.assertRaisesRegex(models.ModelError, refusal):
                    self.check(tensors)

    def test_the_engram_tables_are_the_last_part_by_their_header(self):
        first = self.metadata(
            header_values()
            | {
                "split.count": 6,
                "split.no": 0,
                "split.tensors.count": len(tensor_table()),
            }
        )
        self.assertTrue(gguf.last_part(first, self.shared_part()))
        for values in (
            {"split.no": 4},
            {"split.count": 7},
            {"split.tensors.count": 1042},
            {"general.architecture": "deepseek41"},
        ):
            with self.subTest(values=values):
                self.assertFalse(
                    gguf.last_part(first, self.shared_part(values, name="other.gguf"))
                )

    def test_a_later_part_is_no_target(self):
        with self.assertRaisesRegex(models.ModelError, "part 6 of a split GGUF"):
            gguf.model_config(self.shared_part())

    def test_split_files_at_the_root_select_their_variant(self):
        def parts(variant, count=6):
            return [
                f"DeepSeek-V4.1-Flash-1017-GSQ-RCO-{variant}-{k:05d}-of-{count:05d}.gguf"
                for k in range(1, count)
            ]

        files = {
            *parts("IQ1_M"),
            *parts("IQ2_XXS"),
            *parts("IQ2_XS"),
            ENGRAM,
            "mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf",
            "README.md",
        }
        # Each variant's parts but the last, the Engram tables they share,
        # which the installer finds by the headers (upstream.shared_last_part),
        # by its name's -VARIANT ending, as the Engram tables' name leaves the
        # variants only the words of the model's name in common.
        for variant in ("IQ1_M", "IQ2_XXS", "IQ2_XS"):
            with self.subTest(variant=variant):
                self.assertEqual(
                    upstream.select_gguf(files, variant, shared_last=True),
                    (parts(variant), True),
                )
        with self.assertRaisesRegex(models.ModelError, "incomplete"):
            upstream.select_gguf(files, "IQ1_M")
        incomplete = files - {parts("IQ1_M")[2]}
        with self.assertRaisesRegex(models.ModelError, "incomplete"):
            upstream.select_gguf(incomplete, "IQ1_M", shared_last=True)
        # The Engram tables alone end in their own variant; the configuration
        # then refuses them as no target (test_a_later_part_is_no_target).
        self.assertEqual(upstream.select_gguf(files, "IQ4_NL"), ([ENGRAM], True))
        self.assertEqual(
            upstream.last_part_name(parts("IQ1_M")[0]),
            "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00006-of-00006.gguf",
        )

    def test_local_files_prepare_with_their_shared_last_part_and_no_draft(self):
        directory = self.root / "DeepSeek-V4.1-Flash-GGUF"
        directory.mkdir()
        tensors = [tensor for tensor in tensor_table() if tensor[0] != TABLE[0]]
        names = [f"DeepSeek-V4.1-Flash-IQ1_M-{k:05d}-of-00003.gguf" for k in (1, 2)]
        split = {"split.count": 3, "split.tensors.count": len(tensors) + 1}
        for number, name in enumerate(names):
            self.metadata(
                (header_values() if number == 0 else {}) | split | {"split.no": number},
                tensors[number::2],
                name=f"{directory.name}/{name}",
            )
        # The Engram tables, the third part, under a name of their own.
        self.shared_part(split | {"split.no": 2}, name=f"{directory.name}/{ENGRAM}")
        last = "target/DeepSeek-V4.1-Flash-IQ1_M-00003-of-00003.gguf"
        with (
            mock.patch.object(upstream, "check_model", return_value=DEEPSEEK),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            for target, linked in (
                (directory / names[1], False),
                (directory, False),
                # With llama.cpp's link to them beside the other parts.
                (directory, True),
            ):
                if linked:
                    (directory / Path(last).name).symlink_to(ENGRAM)
                with self.subTest(target=target.name, linked=linked):
                    record = assembly.verify(
                        local.prepare_local_model(target, models_dir=self.root / "m")
                    )
                    self.assertEqual(record["family"], "DeepSeek-V4.1-Flash")
                    self.assertEqual(
                        record["sources"]["draft"],
                        {"repo": models.NO_DRAFT, "revision": None},
                    )
                    self.assertLessEqual(
                        {*("target/" + name for name in names), last},
                        set(record["files"]),
                    )
                    self.assertFalse(
                        any(
                            n.startswith(("draft/", "engram/")) for n in record["files"]
                        )
                    )

    def test_ds4_single_file_target_and_dspark_prepare(self):
        """验证 ds4 单文件布局的 DeepSeek-V4.1（MXFP4 + 分层 E4M3/E8M0 Engram）及单文件 DSpark GGUF
        能够无损派生 config/tokenizer 并通过 engine model-check 与 prepare_local_model。"""
        base = header_values()
        ds4_types = [NORMAL] * VOCABULARY
        ds4_types[0] = ds4_types[1] = ds4_types[2] = CONTROL
        primes = base["deepseek41.ple.head_vocab_sizes"]
        layer_rows = [sum(primes[:24]), sum(primes[24:])]
        ds4_values = {
            "general.architecture": "deepseek41",
            "general.alignment": 16384,
            "deepseek41.engram.encoding": "e4m3_e8m0_32_row264",
            "deepseek41.engram.layer_ids": [1, 14],
            "deepseek41.engram.rows": layer_rows,
            "deepseek41.engram.compressed_vocab_size": 99092,
            "deepseek41.engram.pad_id": 2,
            "deepseek41.engram.token_map": base["deepseek41.engram.token_map"],
            "deepseek41.engram.primes": primes,
            "deepseek41.engram.multipliers": base["deepseek41.ple.layer_multipliers"],
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.pre": "joyai-llm",
            "tokenizer.ggml.tokens": base["tokenizer.ggml.tokens"],
            "tokenizer.ggml.token_type": ds4_types,
            "tokenizer.ggml.merges": base["tokenizer.ggml.merges"],
            "tokenizer.ggml.bos_token_id": 0,
            "tokenizer.ggml.eos_token_id": 1,
            "tokenizer.ggml.add_bos_token": True,
            "tokenizer.ggml.add_eos_token": False,
            "deepseek41.vocab_size": VOCABULARY,
            "deepseek41.hidden_size": 5120,
            "deepseek41.moe_intermediate_size": 2304,
            "deepseek41.num_hidden_layers": 40,
            "deepseek41.num_attention_heads": 64,
            "deepseek41.num_key_value_heads": 1,
            "deepseek41.head_dim": 512,
            "deepseek41.qk_rope_head_dim": 64,
            "deepseek41.q_lora_rank": 1280,
            "deepseek41.o_lora_rank": 1024,
            "deepseek41.o_groups": 8,
            "deepseek41.n_routed_experts": 384,
            "deepseek41.n_shared_experts": 1,
            "deepseek41.num_experts_per_tok": 6,
            "deepseek41.max_position_embeddings": 1048576,
            "deepseek41.sliding_window": 128,
            "deepseek41.index_n_heads": 32,
            "deepseek41.index_head_dim": 128,
            "deepseek41.index_topk": 512,
            "deepseek41.candidate_source_layer_id": 20,
            "deepseek41.candidate_topk_blocks": 2048,
            "deepseek41.candidate_block_size": 8,
            "deepseek41.hc_mult": 4,
            "deepseek41.hc_sinkhorn_iters": 20,
            "deepseek41.rope_theta": 10000,
            "deepseek41.compress_rope_theta": 160000,
            "deepseek41.rms_norm_eps": 1e-20,
            "deepseek41.hc_eps": 1e-6,
            "deepseek41.swiglu_limit": 10.0,
            "deepseek41.routed_scaling_factor": 1.5,
            "deepseek41.scoring_func": "sqrtsoftplus",
            "deepseek41.norm_topk_prob": True,
            "deepseek41.compress_ratios": [0, 0, *([2] * 18), *([1] * 20)],
            "deepseek41.kv_source_layer_ids": [2, 8, 14, 20],
            "deepseek41.index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "deepseek41.rope_scaling.factor": 16.0,
            "deepseek41.rope_scaling.beta_fast": 32.0,
            "deepseek41.rope_scaling.beta_slow": 1.0,
            "deepseek41.rope_scaling.original_max_position_embeddings": 65536.0,
        }
        # 构造 ds4 张量表：将 engram_gate 拆成 q_norm/k_norm，F16 压缩/索引/HC，I8 分层 Engram，MXFP4 专家。
        ds4_tensors = []
        f16_suffixes = (
            "hc_attn_fn.weight",
            "hc_ffn_fn.weight",
            "attn_compressor_kv.weight",
            "attn_compressor_gate.weight",
            "indexer.attn_k.weight",
            "indexer.attn_q_b.weight",
            "indexer.proj.weight",
            "engram_kv.weight",
        )
        for name, extents, kind in tensor_table():
            if name == TABLE[0]:
                continue
            if name.endswith("engram_gate.weight"):
                stem = name.removesuffix("engram_gate.weight")
                ds4_tensors.append((stem + "engram_q_norm.weight", [5120, 4], GGML["F32"]))
                ds4_tensors.append((stem + "engram_k_norm.weight", [5120, 4], GGML["F32"]))
                continue
            if name.endswith(f16_suffixes) or name == "token_embd.weight":
                kind = GGML["F16"]
            elif name.endswith("_exps.weight"):
                kind = GGML["MXFP4"]
            elif name.endswith(("_shexp.weight", "output.weight")):
                kind = GGML["Q8_0"]
            ds4_tensors.append((name, extents, kind))
        ds4_tensors.append(("blk.1.engram_embd.weight", [264, layer_rows[0]], 24))
        ds4_tensors.append(("blk.14.engram_embd.weight", [264, layer_rows[1]], 24))

        meta = self.metadata(ds4_values, ds4_tensors, name="ds4-target.gguf")
        # 1) 派生配置与官方 DeepSeek-V4.1 完全一致（llama.cpp 夹具的 compress_ratios 含 3 个 MTP 占位 0）
        derived = gguf.model_config(meta)
        expected = gguf.model_config(self.metadata())
        expected["text_config"]["compress_ratios"] = expected["text_config"][
            "compress_ratios"
        ][:40]
        self.assertEqual(derived, expected)
        # 2) 派生分词器正确处理扩展词元与内置 DeepSeek-V4.1 模板
        tok_files = gguf.tokenizer_files(meta)
        tokenizer = Tokenizer.from_str(tok_files["tokenizer/tokenizer.json"].decode())
        self.assertEqual(
            tokenizer.encode("<｜User｜><think>｜DSML｜<｜end▁of▁sentence｜>").ids,
            [128803, 128821, 128825, 1],
        )
        self.assertEqual(tok_files["tokenizer/chat_template.jinja"].decode(), TEMPLATE)
        # 3) 真实原生 build/splash model-check 通过全部 1046 张量规划
        headers = self.root / "ds4-headers"
        headers.mkdir()
        fixture_files.write_gguf(
            headers / "ds4-target.gguf",
            ds4_values,
            [(n, e, k, b"") for n, e, k in ds4_tensors],
        )
        config_path = self.root / "ds4-config.json"
        config_path.write_bytes(models.json_bytes(derived))
        self.assertIs(
            upstream.check_model("gguf", "none", config_path, gguf_headers=headers),
            DEEPSEEK,
        )
        # 4) 单文件目标 + 单文件 DSpark GGUF 通过 prepare_local_model
        dspark_file = self.root / "DeepSeek-V4.1-Flash-1017-DSpark-MXFP4-uncensored.gguf"
        fixture_files.write_gguf(
            dspark_file,
            {"general.architecture": "deepseek41-dspark"},
            [],
        )
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            prepared = local.prepare_local_model(
                self.root / "ds4-target.gguf",
                draft=dspark_file,
                models_dir=self.root / "ds4-models",
            )
            record = assembly.verify(prepared)
            self.assertEqual(record["family"], "DeepSeek-V4.1-Flash")
            self.assertIn("draft/" + dspark_file.name, record["files"])


if __name__ == "__main__":
    unittest.main()

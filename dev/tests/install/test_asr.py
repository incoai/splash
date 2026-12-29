"""Cohere Transcribe 2 in the installer: family lookup, the audio processor
check, records without a draft, and the engine's model check of its config."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from install import assembly, families, models, upstream

RELEASED_CONFIG = {
    "architectures": ["CohereAsrV2ForConditionalGeneration"],
    "model_type": "cohere_asr_v2",
    "dtype": "bfloat16",
    "encoder_config": {
        "model_type": "cohere_asr_v2_encoder",
        "hidden_size": 768,
        "num_hidden_layers": 24,
        "num_attention_heads": 8,
        "intermediate_size": 2304,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": True,
        "rms_norm_eps": 2.44140625e-10,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "convolution_bias": True,
        "conv_kernel_size": 9,
        "subsampling_factor": 8,
        "subsampling_conv_channels": 256,
        "subsampling_conv_kernel_size": 3,
        "subsampling_conv_stride": 2,
        "num_mel_bins": 128,
        "attention_output_bias": True,
        "feed_forward_residual_scale": 0.5,
        "qk_norm": True,
        "subsampling_act": "silu",
    },
    "decoder_config": {
        "model_type": "cohere_asr_v2_decoder",
        "vocab_size": 16384,
        "hidden_size": 1024,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 3072,
        "hidden_act": "silu",
        "rms_norm_eps": 2.44140625e-10,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "attention_bias": False,
        "mlp_bias": False,
        "max_position_embeddings": 4096,
        "pad_token_id": 2,
        "bos_token_id": 4,
        "eos_token_id": 3,
        "encoder_hidden_size": 768,
    },
    "vocab_size": 16384,
    "tie_word_embeddings": True,
    "is_encoder_decoder": True,
    "pad_token_id": 2,
    "bos_token_id": 4,
    "eos_token_id": 3,
    "decoder_start_token_id": 13764,
    "alignment_head_config": {
        "model_type": "cohere_asr_v2_alignment_head",
        "word_timestamp_layer": 8,
        "vocab_size": 14965,
        "word_boundary_layer": 18,
        "hidden_size": 256,
        "kernel_size": 5,
        "word_boundary_dilations": [1, 2, 4, 8],
    },
}

RELEASED_PROCESSOR = {
    "feature_extractor": {
        "feature_extractor_type": "CohereAsrFeatureExtractor",
        "feature_size": 128,
        "sampling_rate": 16000,
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 160,
        "preemphasis": 0.97,
        "padding_value": 0.0,
        "dither": 1e-5,
        "max_audio_clip_s": 35,
        "overlap_chunk_second": 5,
        "padding_side": "right",
        "return_attention_mask": True,
    },
    "processor_class": "CohereAsrV2Processor",
    "subsampling_factor": 8,
}


class CohereAsrInstallerTests(unittest.TestCase):
    def test_family_is_named_as_audio_and_kept_out_of_chat_families(self):
        family = families.named("Cohere-Transcribe-2.0")
        self.assertIsNotNone(family)
        self.assertTrue(family.audio)
        self.assertFalse(family.vision)
        self.assertIsNone(family.draft_repo)
        self.assertIsNone(family.chat_format)
        self.assertEqual(family.sampling.temperature, 0.0)
        self.assertNotIn(family, families.FAMILIES)

    def test_processor_config_matches_the_released_extractor(self):
        family = families.named("Cohere-Transcribe-2.0")
        upstream._validate_asr_processor(copy.deepcopy(RELEASED_PROCESSOR), family)
        for key, value in (
            ("feature_size", 80),
            ("sampling_rate", 8000),
            ("n_fft", 400),
            ("max_audio_clip_s", 30),
        ):
            processor = copy.deepcopy(RELEASED_PROCESSOR)
            processor["feature_extractor"][key] = value
            with self.subTest(key=key):
                with self.assertRaises(models.ModelError):
                    upstream._validate_asr_processor(processor, family)
        with self.assertRaises(models.ModelError):
            upstream._validate_asr_processor({}, family)

    def test_record_without_draft_verifies_only_for_an_audio_family(self):
        record = {
            "version": 1,
            "model": "CohereLabs/cohere-transcribe-2.0",
            "family": "Cohere-Transcribe-2.0",
            "target_format": "mlx-affine",
            "vision_format": "none",
            "sources": {
                "target": {
                    "repo": "CohereLabs/cohere-transcribe-2.0",
                    "revision": "a" * 40,
                }
            },
            "files": {},
        }
        self.assertTrue(assembly._well_formed(record))
        record["family"] = "Qwen4-35B-A3B"
        self.assertFalse(assembly._well_formed(record))

    def test_install_audio_keeps_its_source_files_without_a_draft(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            config = root / "config.json"
            config.write_text(json.dumps(RELEASED_CONFIG))
            repo = upstream.hub.Repository.local_files(
                "example/audio", {"config.json": config}
            )
            selection = models.Selection.of(root / "models", repo.name)
            target = upstream.Target(
                "mlx-affine",
                "none",
                config,
                root,
                families.named("Cohere-Transcribe-2.0"),
                {"config.json": "config.json"},
            )
            with (
                mock.patch.object(upstream, "inspect_target", return_value=target),
                mock.patch.object(
                    upstream, "_weights_auto_changes", return_value=False
                ),
            ):
                upstream._install(selection, repo, None)
            record = assembly.verify(selection.link)
            self.assertEqual(record["sources"], {"target": repo.identity()})
            self.assertEqual(
                [entry["path"] for entry in assembly.source_files(record)],
                [str(config)],
            )

    def test_changes_take_no_draft_for_an_audio_family(self):
        installed = {
            "version": 1,
            "model": "CohereLabs/cohere-transcribe-2.0",
            "family": "Cohere-Transcribe-2.0",
            "target_format": "mlx-affine",
            "vision_format": "none",
            "sources": {
                "target": {
                    "repo": "CohereLabs/cohere-transcribe-2.0",
                    "revision": "a" * 40,
                }
            },
            "files": {},
            "quantizable_weights": False,
            "reasoning": None,
        }
        family = families.named("Cohere-Transcribe-2.0")
        self.assertEqual(upstream._changes(installed, family, None), [])

    def test_audio_update_without_a_draft_reports_whether_it_kept_the_old_install(self):
        selection = mock.Mock(repo_id="example/audio", model="example/audio")
        target = upstream.hub.Repository(selection.repo_id, "b" * 40, ["config.json"])
        installed = {
            "sources": {"target": {"revision": "a" * 40}},
            "vision_format": "none",
        }
        for error, expected in (
            (None, upstream.UPDATED),
            (OSError("offline"), upstream.KEPT),
        ):
            with (
                self.subTest(expected=expected),
                mock.patch.object(
                    upstream, "_install", return_value=None, side_effect=error
                ),
                mock.patch.object(assembly, "source", return_value=target),
                mock.patch.object(upstream, "_retain_installed", return_value=None),
            ):
                self.assertEqual(
                    upstream._install_commit(selection, target, installed), expected
                )
                self.assertEqual(
                    upstream._start_as_installed(
                        selection, installed, None, ["metadata"], True
                    ),
                    expected,
                )

    def test_engine_model_check_accepts_config_and_refuses_unsupported(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "config.json"
            path.write_text(json.dumps(RELEASED_CONFIG))
            checked = json.loads(
                models.run_engine(
                    ["model-check", "mlx-affine", "none", str(path)], "model check"
                )
            )
            self.assertEqual(checked["family"], "Cohere-Transcribe-2.0")
            self.assertNotIn("weight_bytes", checked)
            unsupported = copy.deepcopy(RELEASED_CONFIG)
            unsupported["encoder_config"]["hidden_size"] = 1000
            path.write_text(json.dumps(unsupported))
            with self.assertRaises(models.EngineRefusal):
                models.run_engine(
                    ["model-check", "mlx-affine", "none", str(path)], "model check"
                )
            no_draft = copy.deepcopy(RELEASED_CONFIG)
            no_draft["decoder_config"]["num_key_value_heads"] = 3
            path.write_text(json.dumps(no_draft))
            with self.assertRaises(models.EngineRefusal):
                models.run_engine(
                    ["model-check", "mlx-affine", "none", str(path)], "model check"
                )

    def test_quantized_mlx_config_is_accepted_and_validated(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "config.json"
            quantized = copy.deepcopy(RELEASED_CONFIG)
            quantized["quantization"] = {
                "mode": "affine",
                "bits": 4,
                "group_size": 64,
            }
            quantized["quantization_config"] = dict(quantized["quantization"])
            path.write_text(json.dumps(quantized))
            checked = json.loads(
                models.run_engine(
                    ["model-check", "mlx-affine", "none", str(path)], "model check"
                )
            )
            self.assertEqual(checked["family"], "Cohere-Transcribe-2.0")
            for change in (
                {"bits": 5},
                {"group_size": 32},
                {"mode": "mxfp4"},
            ):
                unsupported = copy.deepcopy(quantized)
                unsupported["quantization"].update(change)
                unsupported["quantization_config"] = dict(unsupported["quantization"])
                path.write_text(json.dumps(unsupported))
                with self.subTest(change=change):
                    with self.assertRaises(models.EngineRefusal):
                        models.run_engine(
                            ["model-check", "mlx-affine", "none", str(path)],
                            "model check",
                        )

    def test_mlx_target_requires_and_links_the_alignment_tokenizer(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            names = {
                "config.json",
                "processor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "alignment_tokenizer/tokenizer.json",
                "alignment_tokenizer/tokenizer_config.json",
            }
            for name in names:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if name == "config.json":
                    path.write_text(json.dumps(RELEASED_CONFIG))
                elif name == "processor_config.json":
                    path.write_text(json.dumps(RELEASED_PROCESSOR))
                else:
                    path.write_text("{}")

            class Repo:
                name = "third-party/cohere-transcribe-2.0-mlx"

                def __init__(self, files):
                    self.files = set(files)

                def file(self, name):
                    return root / name

                def identity(self):
                    return {"repo": self.name, "revision": "a" * 40}

            repo = Repo(names)
            headers = root / "headers"
            headers.mkdir()
            with (
                mock.patch.object(
                    upstream, "_weight_files", return_value=["model.safetensors"]
                ),
                mock.patch.object(
                    upstream, "safetensors_headers", return_value=headers
                ),
                mock.patch.object(upstream, "check_headers"),
            ):
                target = upstream.mlx_target(repo, False, scratch)
                self.assertEqual(target.family.name, "Cohere-Transcribe-2.0")
                self.assertEqual(target.format, "mlx-affine")
                self.assertEqual(
                    target.files["alignment_tokenizer/tokenizer.json"],
                    "alignment_tokenizer/tokenizer.json",
                )
                self.assertEqual(
                    target.files["alignment_tokenizer/tokenizer_config.json"],
                    "alignment_tokenizer/tokenizer_config.json",
                )
                repo.files.remove("alignment_tokenizer/tokenizer_config.json")
                with self.assertRaises(models.ModelError) as caught:
                    upstream.mlx_target(repo, False, scratch)
                self.assertIn(
                    "alignment_tokenizer/tokenizer_config.json", str(caught.exception)
                )


if __name__ == "__main__":
    unittest.main()

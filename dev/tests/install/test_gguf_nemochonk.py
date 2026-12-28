"""Mistral 5 Nano's GGUFs: the configuration and tokenizer derived from the header of
ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF's IQ3_XXS file."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from tokenizers import Tokenizer, pre_tokenizers

from dev.tests import fixture_files
from dev.tests.installer_fixtures import CONFIGS, CONTROL, GGML, NORMAL, write_target
from install import families, gguf, hub, models, upstream

FIXTURES = CONFIGS / "nemochonk-nano-95b-a7b"
TEMPLATE = "{{ bos_token }}{{ messages }}"
CONTROLS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]"]


def header_values(**changes):
    """The header's metadata with a tokenizer that holds "abc" whole though no merge makes
    it; `changes` by the architecture's key, None for one left out."""
    tokens = [*CONTROLS, *sorted(pre_tokenizers.ByteLevel.alphabet()), "ab", "abc"]
    kinds = [CONTROL] * len(CONTROLS) + [NORMAL] * (len(tokens) - len(CONTROLS))
    values = json.loads((FIXTURES / "gguf-metadata.json").read_text()) | {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "tekken-num3",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": kinds,
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
        "tokenizer.ggml.add_bos_token": True,
        "tokenizer.chat_template": TEMPLATE,
    }
    values |= {f"nemochonk.{key}": value for key, value in changes.items()}
    return {key: value for key, value in values.items() if value is not None}


# The header its publishers' projectors share.
PROJECTOR = {
    "general.architecture": "clip",
    "clip.projector_type": "pixtral",
    "clip.vision.projection_dim": 3072,
    "clip.vision.image_size": 1540,
    "clip.vision.patch_size": 14,
    "clip.vision.embedding_length": 2048,
    "clip.vision.feed_forward_length": 6144,
    "clip.vision.block_count": 30,
    "clip.vision.attention.head_count": 16,
    "clip.vision.attention.layer_norm_epsilon": 1e-5,
    "clip.vision.image_mean": [0.48145466, 0.4578275, 0.40821073],
    "clip.vision.image_std": [0.26862954, 0.26130258, 0.27577711],
    "clip.vision.spatial_merge_size": 2,
    "clip.use_silu": True,
}


class NemoChonkGgufTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "nemochonk.gguf"

    def metadata(self, **changes):
        return gguf.Metadata(write_target(self.path, header_values(**changes), ()))

    def text_config(self, **changes):
        return gguf.model_config(self.metadata(**changes))["text_config"]

    def test_the_derived_config_is_the_release_s_own(self):
        derived = gguf.model_config(self.metadata())
        derived["text_config"]["vocab_size"] = 262144
        self.assertEqual(derived, json.loads((FIXTURES / "config.json").read_text()))

    def test_a_layer_s_sizes_are_those_of_the_layers_that_have_them(self):
        values = json.loads((FIXTURES / "gguf-metadata.json").read_text())
        arrays = {
            key.removeprefix("nemochonk."): value
            for key, value in values.items()
            if type(value) is list
        }
        plain = self.text_config()
        # A file that holds the MTP layer counts it as a block, in the arrays too.
        with_mtp = {
            "block_count": 41,
            "nextn_predict_layers": 1,
            **{key: [*sizes, 1] for key, sizes in arrays.items()},
        }
        self.assertEqual(self.text_config(**with_mtp), plain)
        for key, sizes in arrays.items():
            other = next(at for at, size in enumerate(sizes) if size)
            for changed in (
                [0] * len(sizes),
                sizes[:-1],
                [*sizes[:other], sizes[other] + 1, *sizes[other + 1 :]],
            ):
                with (
                    self.subTest(key=key, changed=changed),
                    self.assertRaisesRegex(models.ModelError, key),
                ):
                    self.text_config(**{key: changed})
        # At once, before a pattern of that length is made.
        with self.assertRaisesRegex(models.ModelError, "head_count_kv"):
            self.text_config(block_count=2**31 - 1)
        both = [1] * 40
        with self.assertRaisesRegex(models.ModelError, "feed_forward_length"):
            self.text_config(feed_forward_length=both, expert_feed_forward_length=both)
        with self.assertRaisesRegex(models.ModelError, "router_bias_space"):
            self.text_config(router_bias_space=None)

    def test_the_tokenizer_splits_as_tekken_does(self):
        files = gguf.tokenizer_files(self.metadata())
        tokenizer = Tokenizer.from_str(files["tokenizer/tokenizer.json"].decode())
        pieces = tokenizer.pre_tokenizer.pre_tokenize_str
        for text, spans in (
            # Digits by threes from the right, and a contraction apart.
            ("1234567", [(0, 1), (1, 4), (4, 7)]),
            ("12", [(0, 2)]),
            ("don't", [(0, 3), (3, 5)]),
        ):
            with self.subTest(text=text):
                self.assertEqual([span for _, span in pieces(text)], spans)

        def encoded(text):
            return tokenizer.encode(text, add_special_tokens=False).tokens

        self.assertEqual(encoded("abc"), ["abc"])
        self.assertEqual(encoded("e\u0301"), ["e", "Ì", "ģ"])
        self.assertEqual(encoded("[THINK]a[/THINK]"), ["[THINK]", "a", "[/THINK]"])
        self.assertEqual(tokenizer.encode("a").tokens, ["<s>", "a"])
        self.assertEqual(files["tokenizer/chat_template.jinja"].decode(), TEMPLATE)

    def projector(self, name="mmproj-BF16.gguf", matrix="BF16", **changes):
        """A projector's header in the test's folder: the text model's row for a row
        break, a norm and a matrix of type `matrix`."""
        table = [
            ("v.token_embd.img_break", [3072], GGML["F32"], b""),
            ("mm.input_norm.weight", [2048], GGML["F32"], b""),
            ("mm.1.weight", [2048, 3072], GGML[matrix], b""),
        ]
        values = PROJECTOR | {f"clip.vision.{key}": v for key, v in changes.items()}
        fixture_files.write_gguf(self.path.parent / name, values, table)

    def test_its_projector_describes_the_release_s_tower(self):
        family = families.named("NemoChonk-Nano-95B-A7B")
        self.projector("mmproj-Q8_0.gguf", "Q8_0")
        self.projector()
        repo = hub.Repository.local_directory(self.path.parent)
        name, header = upstream.select_vision(repo, family)
        self.assertEqual(name, "mmproj-BF16.gguf")
        upstream._validate_processor(gguf.processor_config(header), family)
        release = json.loads((FIXTURES / "mlx-config.json").read_text())
        config = gguf.model_config(self.metadata(), header)
        for key in ("head_dim", "num_channels"):
            del release["vision_config"][key]
        for key in ("vision_config", *gguf.projector_config(header)):
            self.assertEqual(config[key], release[key], key)

    def test_a_processor_that_prepares_images_otherwise_is_refused(self):
        family = families.named("NemoChonk-Nano-95B-A7B")
        for change in (
            {"image_size": 1024},
            {"patch_size": 16},
            {"image_mean": [0.5] * 3},
        ):
            with self.subTest(change=change):
                self.projector(**change)
                path = self.path.parent / "mmproj-BF16.gguf"
                header = gguf.Metadata(path, tensors=True)
                with self.assertRaisesRegex(models.ModelError, "preprocessing"):
                    upstream._validate_processor(gguf.processor_config(header), family)

    def test_the_family_s_sampling_is_the_header_s(self):
        metadata = self.metadata()
        stated = {
            name: metadata.values[f"general.sampling.{key}"]
            for name, key in (
                ("temperature", "temp"),
                ("top_p", "top_p"),
                ("top_k",) * 2,
            )
        }
        stated["min_p"] = gguf.real(metadata, "general.sampling.min_p")
        self.assertEqual(asdict(families.NEMOCHONK_SAMPLING), stated)


if __name__ == "__main__":
    unittest.main()

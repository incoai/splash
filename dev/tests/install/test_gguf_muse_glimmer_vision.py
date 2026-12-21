"""Muse Glimmer 1.5's vision config, derived from its projector's header.

The header is meta-models/Muse-Glimmer-1.5-30B-GGUF's
mmproj-Muse-Glimmer-1.5-30B-INT4.gguf (revision 916bf4e) as the Hub's page of
the file shows it: its 20 keys and its 810 tensors' names, shapes and types,
without their data. What the derivation gives is held to the release's own
config.json (meta-models/Muse-Glimmer-1.5-30B at revision 4bc2b40) and to the
image_processor of its processor_config.json at that revision, as read from
the Hub on 2026-12-18 (PROCESSOR).
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from dev.tests import fixture_files
from dev.tests.installer_fixtures import CONFIGS, GGML
from install import families, gguf, models, upstream
from server import images

RELEASE = json.loads((CONFIGS / "muse-glimmer-1.5-30b/config.json").read_text())
PROCESSOR = {
    "do_convert_rgb": True,
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "image_mean": [0.5, 0.5, 0.5],
    "image_processor_type": "MuseGlimmerImageProcessor",
    "image_std": [0.5, 0.5, 0.5],
    "max_image_tokens": 4096,
    "merge_size": 2,
    "patch_size": 14,
    "resample": 1,
    "rescale_factor": 0.00392156862745098,
    "temporal_patch_size": 2,
}
# What the installer reads of it (upstream._validate_processor), which the
# projector's header derives (gguf.processor_config).
READ = {
    key: PROCESSOR[key]
    for key in (
        "patch_size",
        "temporal_patch_size",
        "merge_size",
        "image_mean",
        "image_std",
    )
}
# A block's tensors: (name, shape as GGUF lists it, type).
BLOCK = (
    ("ln1.weight", [1536], "F32"),
    ("ln1.bias", [1536], "F32"),
    ("attn_q.weight", [1536, 1536], "Q4_1"),
    ("attn_q.bias", [1536], "F32"),
    ("attn_k.weight", [1536, 1536], "Q4_1"),
    ("attn_k.bias", [1536], "F32"),
    ("attn_v.weight", [1536, 1536], "Q8_0"),
    ("attn_v.bias", [1536], "F32"),
    ("attn_out.weight", [1536, 1536], "Q4_1"),
    ("attn_out.bias", [1536], "F32"),
    ("ln2.weight", [1536], "F32"),
    ("ln2.bias", [1536], "F32"),
    ("ffn_up.weight", [1536, 8960], "Q4_1"),
    ("ffn_up.bias", [8960], "F32"),
    ("ffn_down.weight", [8960, 1536], "Q8_0"),
    ("ffn_down.bias", [1536], "F32"),
)


def metadata(**changed):
    return {
        "general.architecture": "clip",
        "general.type": "mmproj",
        "general.name": "Muse Glimmer 1.5 30B vision projector (for INT4)",
        "general.size_label": "1.9B",
        "general.file_type": 3,
        "general.quantization_version": 2,
        "clip.has_vision_encoder": True,
        "clip.vision.projection_dim": 6656,
        "clip.vision.image_size": 896,
        "clip.vision.patch_size": 14,
        "clip.vision.embedding_length": 1536,
        "clip.vision.feed_forward_length": 8960,
        "clip.vision.block_count": 50,
        "clip.vision.attention.head_count": 16,
        "clip.vision.attention.layer_norm_epsilon": 1e-5,
        "clip.vision.image_mean": [0.5, 0.5, 0.5],
        "clip.vision.image_std": [0.5, 0.5, 0.5],
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.projector_type": "muse-glimmer-1.5",
        "clip.use_gelu": True,
    } | changed


def tensors(table=1024, frames=2):
    result = [
        ("mm.0.weight", [6144, 4096], "BF16"),
        ("mm.1.weight", [4096, 4096], "BF16"),
        ("mm.2.weight", [4096, 6656], "BF16"),
        ("v.patch_embd.weight", [14, 14, 3, 1536], "F32"),
    ]
    if frames == 2:
        result.append(("v.patch_embd.weight.1", [14, 14, 3, 1536], "F32"))
    result.append(("v.position_embd.weight", [1536, table], "F32"))
    for block in range(50):
        result += [
            (f"v.blk.{block}.{name}", shape, kind) for name, shape, kind in BLOCK
        ]
    for norm in ("post_ln", "pre_ln"):
        result += [
            (f"v.{norm}.bias", [1536], "F32"),
            (f"v.{norm}.weight", [1536], "F32"),
        ]
    return [(name, shape, GGML[kind], b"") for name, shape, kind in result]


class MuseGlimmerVisionConfigTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def projector(self, values=None, table=None):
        path = fixture_files.write_gguf(
            self.root / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
            metadata() if values is None else values,
            table if table is not None else tensors(),
        )
        return gguf.Metadata(path, tensors=True)

    def test_the_header_is_the_published_one_s(self):
        header = self.projector()
        self.assertEqual(len(header.values), 20)
        self.assertEqual(len(header.tensors), 810)

    def test_the_projector_derives_the_release_s_vision_config(self):
        self.assertEqual(gguf.vision_config(self.projector()), RELEASE["vision_config"])

    def test_the_projector_states_the_release_s_adapter(self):
        self.assertEqual(
            gguf.projector_config(self.projector()),
            {
                key: RELEASE[key]
                for key in (
                    "out_hidden_size",
                    "projector_hidden_size",
                    "projector_hidden_act",
                )
            },
        )

    def test_a_header_without_clip_use_gelu_derives_the_same(self):
        """Some converters leave clip.use_gelu out; the projector type fixes
        the activation, so the header derives the same configs."""
        values = metadata()
        del values["clip.use_gelu"]
        header = self.projector(values)
        self.assertEqual(gguf.vision_config(header), RELEASE["vision_config"])
        self.assertEqual(gguf.processor_config(header), READ)

    def test_the_projector_derives_the_release_s_processor(self):
        self.assertEqual(gguf.processor_config(self.projector()), READ)

    def test_a_tower_of_two_temporal_slots_takes_the_processor(self):
        muse = SimpleNamespace(
            image_format=images.ImageFormat(
                "muse", 14, images.prepare, temporal_patch=2
            )
        )
        upstream._validate_processor(PROCESSOR, muse)
        upstream._validate_processor(gguf.processor_config(self.projector()), muse)
        # Another tower's patches, or slots, are not its.
        for family in (families.named("Qwen3.8-27B"), families.named("Inkling-2-Mini")):
            with (
                self.subTest(family=family.name),
                self.assertRaisesRegex(models.ModelError, "preprocessing"),
            ):
                upstream._validate_processor(PROCESSOR, family)
        one = SimpleNamespace(
            image_format=images.ImageFormat("muse", 14, images.prepare)
        )
        with self.assertRaisesRegex(models.ModelError, "preprocessing"):
            upstream._validate_processor(PROCESSOR, one)

    def test_a_projector_of_another_type_or_header_is_refused(self):
        for values, table, message in (
            # A projector of type muse-glimmer, the converter's for 1.0's
            # tower and 1.5's alike, whose header tells neither apart.
            (
                metadata(**{"clip.vision.projector_type": "muse-glimmer"}),
                None,
                "architecture",
            ),
            (metadata(**{"clip.vision.image_size": 448}), None, "position grid"),
            (None, tensors(table=1000), "position grid"),
            (None, tensors(frames=1), "two frames"),
            (metadata(**{"clip.use_gelu": False}), None, "architecture"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(models.ModelError, message),
            ):
                gguf.vision_config(self.projector(values, table))

    def test_other_projectors_state_nothing_beside_their_vision_config(self):
        values = metadata(**{"clip.vision.projector_type": "inkling2v"})
        self.assertEqual(gguf.projector_config(self.projector(values)), {})


if __name__ == "__main__":
    unittest.main()

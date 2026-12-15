"""Muse Glimmer's MLX checkpoints (mlx-vlm's muse_glimmer): the config.json of
the release mlx-community/Muse-Glimmer-30B-4bit is a fixture
(dev/tests/fixtures/model-configs/muse glimmer/mlx-config.json), which the
engine checks as at every start. An installation of one links the shards that
hold its text model's tensors as its target and those of its vision tower,
adapter and projection as its vision, unless --language-only."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from dev.tests.installer_fixtures import (
    CONFIGS,
    FakeHub,
    draft_dir,
    mlx_shards,
    prepared_towers,
    selection,
)
from install import assembly, families, local, models, upstream

FAMILY = families.named("Muse Glimmer")
CONFIG = CONFIGS / "muse glimmer" / "mlx-config.json"
REPO = "mlx-community/Muse-Glimmer-30B-4bit"
# Where its tensors lie, as the release's index places them: its text model
# in the first three shards (every tensor not named here in the first), its
# vision tower from the third on, and the tower's adapter and projection in
# the fourth.
SHARDS = {
    "language_model.model.embed_tokens.weight": "model-00001-of-00004.safetensors",
    "language_model.model.layers.30.mlp.up_proj.weight": "model-00002-of-00004.safetensors",
    "language_model.lm_head.weight": "model-00003-of-00004.safetensors",
    "vision_tower.layers.0.attn.qkv.weight": "model-00003-of-00004.safetensors",
    "vision_tower.layers.49.mlp.fc2.weight": "model-00004-of-00004.safetensors",
    "vision_adapter.fc1.weight": "model-00004-of-00004.safetensors",
    "vision_projection.weight": "model-00004-of-00004.safetensors",
}
TEXT_SHARDS = [f"model-0000{n}-of-00004.safetensors" for n in (1, 2, 3)]
VISION_SHARDS = [f"model-0000{n}-of-00004.safetensors" for n in (3, 4)]
# The release's image processor (processor_config.json): 14-pixel patches of
# two frames merged 2x2, at most 4096 merged tokens an image, as Splash
# prepares Muse Glimmer's images (server/glimmer_images.py, GLIMMER_IMAGES).
PROCESSOR = {
    "image_processor": {
        "image_mean": [0.5, 0.5, 0.5],
        "image_processor_type": "MuseGlimmerImageProcessor",
        "image_std": [0.5, 0.5, 0.5],
        "max_image_tokens": 4096,
        "merge_size": 2,
        "patch_size": 14,
        "rescale_factor": 0.00392156862745098,
        "temporal_patch_size": 2,
    },
    "processor_class": "MuseGlimmerProcessor",
}


def glimmer_mlx(root, processor=None):
    """The release's files at root: its config, tokenizer, processor
    configuration (or `processor`'s image_processor), shard index and
    shards, each the header of its tensors (mlx_shards), its text model's
    the release's own."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(CONFIG.read_text())
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (root / name).write_text("{}")
    (root / "model.safetensors").touch()
    mlx_shards(root, FAMILY, SHARDS, TEXT_SHARDS[0])
    (root / "processor_config.json").write_text(
        json.dumps(
            PROCESSOR
            if processor is None
            else {"image_processor": PROCESSOR["image_processor"] | processor}
        )
    )
    return root


class GlimmerMlxTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        prepared_towers(self)

    def test_a_repository_installs_its_tower_unless_language_only(self):
        # The engine checks the release's config, its tower's and the draft
        # against the family's; language_only reads neither the tower's
        # processor nor the shard of its tower alone.
        draft = draft_dir(self.root / "draft", FAMILY)
        for language_only, vision, vision_shards in (
            (False, "enabled", VISION_SHARDS),
            (True, "disabled", []),
        ):
            with self.subTest(language_only=language_only):
                fake = FakeHub(self, self.root / vision / "hub")
                fake.publish(REPO, "a" * 40, glimmer_mlx)
                chosen = selection(
                    self.root / vision,
                    REPO,
                    language_only=language_only,
                    draft_model=str(draft),
                )
                with (
                    contextlib.redirect_stdout(io.StringIO()) as output,
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    upstream.prepare(chosen)
                self.assertIn(
                    f"as Muse Glimmer (mlx-affine); draft {draft}; vision {vision}.",
                    output.getvalue(),
                )
                record = assembly.verify(chosen.link, full=True)
                self.assertEqual(
                    (
                        record["family"],
                        record["target_format"],
                        record["vision_format"],
                    ),
                    (
                        "Muse Glimmer",
                        "mlx-affine",
                        "safetensors" if vision_shards else "none",
                    ),
                )
                self.assertEqual(
                    sorted(p.name for p in (chosen.link / "target").iterdir()),
                    TEXT_SHARDS,
                )
                linked = chosen.link / "vision"
                self.assertEqual(
                    sorted(p.name for p in linked.iterdir()) if linked.exists() else [],
                    vision_shards,
                )
                self.assertEqual(
                    sorted(n for n in fake.downloads if n.endswith(".safetensors")),
                    [
                        f"{REPO}/{name}"
                        for name in sorted({*TEXT_SHARDS, *vision_shards})
                    ],
                )

    def test_local_files_serve_images(self):
        target = glimmer_mlx(self.root / "model")
        draft = draft_dir(self.root / "draft", FAMILY)
        with contextlib.redirect_stdout(io.StringIO()):
            prepared = local.prepare_local_model(
                target, draft, models_dir=self.root / "models"
            )
        record = assembly.verify(prepared)
        self.assertEqual(
            (record["family"], record["vision_format"]),
            ("Muse Glimmer", "safetensors"),
        )
        self.assertEqual(
            sorted(p.name for p in (prepared / "target").iterdir()), TEXT_SHARDS
        )
        self.assertEqual(
            sorted(p.name for p in (prepared / "vision").iterdir()), VISION_SHARDS
        )

    def test_a_processor_of_another_preprocessing_refuses_the_vision_alone(self):
        # Qwen's 16-pixel patches, or more tokens an image than Splash
        # prepares, are not Muse Glimmer's preprocessing: the tower is
        # refused, and the text serves with language_only.
        draft = draft_dir(self.root / "draft", FAMILY)
        for index, processor in enumerate(
            ({"patch_size": 16}, {"max_image_tokens": 16384})
        ):
            with self.subTest(processor=processor):
                target = glimmer_mlx(self.root / f"model{index}", processor)
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaisesRegex(
                        models.VisionError,
                        "unsupported vision preprocessing configuration; "
                        "pass language_only=True",
                    ),
                ):
                    local.prepare_local_model(
                        target, draft, models_dir=self.root / "models"
                    )
                with contextlib.redirect_stdout(io.StringIO()):
                    prepared = local.prepare_local_model(
                        target,
                        draft,
                        models_dir=self.root / "models",
                        language_only=True,
                    )
                self.assertEqual(assembly.verify(prepared)["vision_format"], "none")


if __name__ == "__main__":
    unittest.main()

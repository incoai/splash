"""The projectors an installation of Muse Glimmer 1.5 selects and reads: its
publisher's, of Q4_1 and Q8_0 matrices, and others' of the same tower."""

import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from dev.tests import fixture_files
from dev.tests.install.test_gguf_muse_glimmer import header_values
from dev.tests.install.test_gguf_muse_glimmer_vision import RELEASE, metadata, tensors
from dev.tests.installer_fixtures import (
    GGML,
    FakeHub,
    draft_dir,
    prepared_towers,
    selection,
    tensor_table,
    write_gguf,
    write_target,
)
from install import assembly, families, gguf, hub, local, models, upstream

# meta-models/Muse-Glimmer-1.5-30B-GGUF's files: its target, a DFlash draft of
# it in GGUF and its projector.
GGUF_REPO = "meta-models/Muse-Glimmer-1.5-30B-GGUF"
TARGET = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DRAFT = "dflash-" + TARGET
INT4 = "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
MUSE = families.named("Muse-Glimmer-1.5-30B")


def retyped(**types):
    """The published projector's tensor table with the types `types` names replaced."""
    swap = {GGML[old]: GGML[new] for old, new in types.items()}
    return [
        (name, shape, swap.get(kind, kind), data)
        for name, shape, kind, data in tensors()
    ]


# The types other publishers store its Q4_1, Q8_0 and BF16 tensors in; none stores Q4_K.
BF16 = retyped(Q4_1="BF16", Q8_0="BF16")
F16 = retyped(Q4_1="F16", Q8_0="F16", BF16="F16")
Q8_0 = retyped(Q4_1="Q8_0")
Q4_K = retyped(Q4_1="Q4_K")
# The converter's earlier form for 1.0's tower and 1.5's alike: one patch embedding that
# sums the two frames'.
SUMMED = (
    metadata(**{"clip.vision.projector_type": "muse-glimmer"}),
    [entry for entry in BF16 if entry[0] != "v.patch_embd.weight.1"],
)


class MuseGlimmerProjectorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def repository(self, projectors, name="repository", *, target=False):
        """A directory that reads as GGUF_REPO, headers alone, with projectors (file
        name: tensor table, or header and table)."""
        root = self.root / name
        root.mkdir()
        if target:
            write_target(root / TARGET, header_values(), tensor_table(MUSE))
        else:
            write_gguf(root / TARGET, {"general.architecture": "muse-glimmer"})
        write_gguf(root / DRAFT, {"general.architecture": "dflash-draft"})
        for file, table in projectors.items():
            values, table = table if isinstance(table, tuple) else (metadata(), table)
            fixture_files.write_gguf(root / file, values, table)
        return hub.Repository.local_directory(root)

    def test_its_publisher_s_projector_is_read_by_its_weight_types(self):
        # Its blocks' matrices in Q4_1 and Q8_0, its projector in BF16 and the
        # rest in F32: a Q4_1 projector, by its types, whatever its name says.
        misnamed = "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
        repo = self.repository({INT4: tensors(), misnamed: tensors()})
        for name in (INT4, misnamed):
            header, precision, kind = upstream.read_projector(repo, name)
            self.assertEqual((precision, kind), ("Q4_1", "clip: BF16, F32, Q4_1, Q8_0"))
            self.assertEqual(len(header.tensors), 810)

    def test_its_publisher_s_repository_installs_its_projector(self):
        # Of the repository's three files, the projector is the one named
        # mmproj; the family's tower takes it, and other towers do not.
        repo = self.repository({INT4: tensors()}, target=True)
        name, header = upstream.select_vision(repo, MUSE)
        self.assertEqual(
            (name, header.values["clip.vision.projector_type"]),
            (INT4, "muse-glimmer-1.5"),
        )
        other = "(clip: BF16, F32, Q4_1, Q8_0, projector type muse-glimmer-1.5)"
        for family in ("Qwen3.8-27B", "Inkling-2-Mini"):
            with (
                self.subTest(family=family),
                self.assertRaisesRegex(
                    models.VisionError, re.escape(f"({INT4} {other})") + "$"
                ),
            ):
                upstream.select_vision(repo, families.named(family))
        # Nor does another family's tower take one of its weight types.
        exact = self.repository({INT4: BF16}, "exact")
        with self.assertRaisesRegex(
            models.VisionError, "projector type muse-glimmer-1.5"
        ):
            upstream.select_vision(exact, families.named("Qwen3.8-27B"))
        # The configuration derived holds the release's vision config and adapter.
        upstream._validate_processor(gguf.processor_config(header), MUSE)
        config = json.loads(
            gguf.derived_files(repo.file(TARGET), repo.file(INT4))["config.json"]
        )
        self.assertEqual(config["vision_config"], RELEASE["vision_config"])
        for key in ("out_hidden_size", "projector_hidden_size", "projector_hidden_act"):
            self.assertEqual(config[key], RELEASE[key], key)

    def test_a_repository_s_most_exact_projector_is_selected(self):
        # By their types, not their names: Unsloth's Q4_K_M is a Q4_1 projector.
        mmproj = "mmproj-Muse-Glimmer-1.5-30B-{}.gguf".format
        for index, (projectors, chosen) in enumerate(
            (
                (
                    {
                        mmproj("BF16"): BF16,
                        mmproj("Q4_K_M"): tensors(),
                        mmproj("Q8_0"): Q8_0,
                    },
                    mmproj("BF16"),
                ),
                ({mmproj("Q4_K_M"): tensors()}, mmproj("Q4_K_M")),
                ({mmproj("bf16"): BF16, mmproj("f16"): F16}, mmproj("bf16")),
                ({mmproj("BF16"): BF16, mmproj("Q8_0"): Q8_0}, mmproj("BF16")),
                ({mmproj("f16"): F16, INT4: tensors()}, mmproj("f16")),
                ({mmproj("Q8_0"): Q8_0, INT4: tensors()}, mmproj("Q8_0")),
                ({mmproj("Q4_K"): Q4_K, INT4: tensors()}, INT4),
                # A summed BF16 projector beside the publisher's Q4_1 one.
                ({mmproj("bf16"): SUMMED, INT4: tensors()}, INT4),
            )
        ):
            with self.subTest(projectors=sorted(projectors)):
                repo = self.repository(projectors, str(index))
                self.assertEqual(upstream.select_vision(repo, MUSE)[0], chosen)

    def test_local_files_take_its_publisher_s_projector(self):
        # A local GGUF target of the family takes the projector named for it
        # (local._projector), which another family's refuses.
        repo = self.repository({INT4: tensors()})
        mmproj = repo.file(INT4)
        self.assertEqual(local._projector(mmproj, repo, MUSE)[0], INT4)
        with self.assertRaisesRegex(
            models.VisionError,
            re.escape(
                f"{mmproj} (clip: BF16, F32, Q4_1, Q8_0, projector type "
                "muse-glimmer-1.5) is not a vision projector Splash loads for "
                "Qwen3.8-27B, a qwen3vl_merger vision projector of BF16, F32, "
                "F16 or Q8_0 weights"
            ),
        ):
            local._projector(mmproj, repo, families.named("Qwen3.8-27B"))
        # Nor a summed one, whatever its weight types.
        summed = self.repository({"mmproj-bf16.gguf": SUMMED}, "summed")
        with self.assertRaisesRegex(
            models.VisionError,
            re.escape(
                "(clip: BF16, F32, projector type muse-glimmer) is not a vision "
                "projector Splash loads for Muse-Glimmer-1.5-30B, a "
                "muse-glimmer-1.5 vision projector of BF16, F32, F16, Q8_0 or "
                "Q4_1 weights"
            ),
        ):
            local._projector(summed.file("mmproj-bf16.gguf"), summed, MUSE)

    def test_an_installation_links_its_projector_and_derives_its_vision(self):
        """The draft is the family's release, not the repository's draft GGUF."""
        prepared_towers(self)
        fake = FakeHub(self, self.root / "hub")

        def publish(root):
            repo = self.repository({INT4: tensors()}, "published", target=True)
            root.mkdir(parents=True)
            for name in (TARGET, DRAFT, INT4):
                shutil.copyfile(repo.file(name), root / name)

        fake.publish(GGUF_REPO, "a" * 40, publish)
        draft = draft_dir(self.root / "draft", MUSE)
        chosen = selection(
            self.root, GGUF_REPO, language_only=False, draft_model=str(draft)
        )
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            upstream.prepare(chosen)
        self.assertIn(
            f"as Muse-Glimmer-1.5-30B (gguf); draft {draft}; vision enabled.",
            output.getvalue(),
        )
        record = assembly.verify(chosen.link, full=True)
        self.assertEqual(
            (record["family"], record["vision_format"]), (MUSE.name, "gguf")
        )
        self.assertEqual(
            (chosen.link / assembly.GGUF_VISION).read_bytes(),
            (fake.remote / GGUF_REPO / ("a" * 40) / INT4).read_bytes(),
        )
        config = json.loads((chosen.link / "config.json").read_text())
        self.assertEqual(config["vision_config"], RELEASE["vision_config"])
        self.assertEqual(
            sorted(fake.downloads), sorted(f"{GGUF_REPO}/{n}" for n in (TARGET, INT4))
        )

    def test_a_repository_of_a_summed_projector_alone_serves_text(self):
        prepared_towers(self)
        fake = FakeHub(self, self.root / "hub")
        summed = "mmproj-Muse-Glimmer-1.5-30B-bf16.gguf"

        def publish(root):
            repo = self.repository({}, "published", target=True)
            root.mkdir(parents=True)
            for name in (TARGET, DRAFT):
                shutil.copyfile(repo.file(name), root / name)
            fixture_files.write_gguf(root / summed, *SUMMED)

        fake.publish(GGUF_REPO, "b" * 40, publish)
        draft = draft_dir(self.root / "draft", MUSE)
        chosen = selection(
            self.root, GGUF_REPO, language_only=False, draft_model=str(draft)
        )
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            upstream.prepare(chosen)
        self.assertIn("vision disabled", output.getvalue())
        record = assembly.verify(chosen.link, full=True)
        self.assertEqual(
            (record["family"], record["vision_format"]), (MUSE.name, "none")
        )
        self.assertIn(summed, record["vision_unavailable"])
        self.assertNotIn(f"{GGUF_REPO}/{summed}", fake.downloads)

    def test_a_refusal_by_towers_that_read_fewer_sources_is_asked_again(self):
        repo = "lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit"
        record = {
            "family": MUSE.name,
            "target_format": "mlx-affine",
            "vision_format": "none",
            "vision_unavailable": (
                "its vision tower: vision tensor shape mismatch: "
                "vision_tower.layers.0.attn.q_proj.weight"
            ),
        }
        chosen = selection(self.root, repo, language_only=False)
        self.assertTrue(upstream._lacks_tower(chosen, record))
        text = selection(self.root, repo, language_only=True)
        self.assertFalse(upstream._lacks_tower(text, record))
        # As 1.9.2 recorded it, whose Muse Glimmer and Inkling 2 towers read as much.
        record["tower_sources"] = 2
        self.assertFalse(upstream._lacks_tower(chosen, record))

    def test_local_files_install_its_publisher_s_projector(self):
        repo = self.repository({INT4: tensors()}, target=True)
        prepared_towers(self)
        draft = draft_dir(self.root / "draft", MUSE)
        with contextlib.redirect_stdout(io.StringIO()):
            link = local.prepare_local_model(
                repo.file(TARGET),
                draft,
                mmproj=repo.file(INT4),
                models_dir=self.root / "models",
            )
        self.assertEqual(assembly.verify(link)["vision_format"], "gguf")
        self.assertTrue((link / assembly.GGUF_VISION).is_file())


if __name__ == "__main__":
    unittest.main()

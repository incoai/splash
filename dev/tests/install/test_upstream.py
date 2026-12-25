import _thread
import contextlib
import dataclasses
import errno
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx
from huggingface_hub.errors import IncompleteSnapshotError, RepositoryNotFoundError

from dev.tests import fixture_files
from dev.tests.install.test_cached import cached_main, qwen4_gguf, vision_target
from dev.tests.installer_fixtures import (
    CONFIGS,
    DENSE,
    DRAFT_COMMIT,
    FLINT,
    GGUF_CONFIGS,
    INKLING,
    ISTA,
    ISTA_FIRST,
    ISTA_TABLES,
    MODEL,
    MOE,
    PROCESSOR,
    QWEN4,
    RADIXARK_DRAFT,
    RELEASE,
    RELEASE_TEMPLATE,
    TIKTOKEN_FILES,
    FakeHub,
    blob_bytes,
    borrowing,
    cached_snapshot,
    draft_dir,
    fake_hub,
    family_config,
    fixture,
    gguf_config,
    http_error,
    ista_qwen4,
    linked_table,
    listing,
    missing_repository,
    missing_revision,
    mlx_shards,
    mlx_target,
    pin_owners,
    pins,
    prepared_towers,
    qwen_tower,
    safetensors_tensors,
    selection,
    tensor_table,
    tiktoken_target,
    tokenizer_release,
    write_target,
)
from install import assembly, families, hub, models, paths, upstream

CHECK_VISION = upstream.check_vision  # the engine's, which tests stand in for
# The engine's refusal of a model of no family Splash serves, naming what
# tells it apart.
UNSUPPORTED = (
    "no supported model has this architecture [(]{}[)]; "
    "supported: Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B [(]Ornith-1.5-122B[)], Qwen3.8-Flash-Next"
)


def gguf_variants(root):
    """A GGUF repository of two variants, :Q4_K_M and :Q8_0, at root."""
    root.mkdir(parents=True, exist_ok=True)
    for name in ("model-Q4_K_M.gguf", "model-Q8_0.gguf"):
        write_target(root / name, fixture(native=True), tensor_table())


def change_attributes(path):
    """Change path's attributes alone, as an extended attribute, a permission
    or another link does: its change time moves, and its content, size and
    modification time stay."""
    os.chmod(path, path.stat().st_mode)


class UpstreamTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "hub"
        prepared_towers(self)

    @staticmethod
    def prepare(chosen):
        """upstream.prepare's output and warnings."""
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()) as warnings,
        ):
            upstream.prepare(chosen)
        return output.getvalue(), warnings.getvalue()

    def test_every_family_names_its_own_draft_repository(self):
        repos = [family.draft_repo for family in families.FAMILIES]
        # The drafts a family named before are no family's now.
        repos += [repo for family in families.FAMILIES for repo in family.former_drafts]
        for repo in repos:
            with self.subTest(repo=repo):
                self.assertEqual(models.validate_repo_id(repo), repo)
        self.assertEqual(len(set(repos)), len(repos))

    def test_a_former_draft_stands_in_until_a_start_reaches_the_hub(self):
        """Without the Hub, a Qwen4-35B-A3B model installs from a Hub cache
        that holds RadixArk's draft, the family's before 1.8.0, and not
        incoai's, its draft now, with RadixArk's, in a line that names it
        and says how incoai's is had: a start pinned to a target commit
        never asks for the draft again, and is told only which it takes; a
        draft the selection names is refused, as before. Its next start that
        reaches the Hub moves it to incoai's, fetching it, as the app's check
        for updates does."""
        fake = FakeHub(self, self.cache)
        repo, own, former = (
            "someone/Qwen4-35B-A3B-GGUF",
            QWEN4.draft_repo,
            RADIXARK_DRAFT,
        )
        fake.publish(repo, "a" * 40, qwen4_gguf)
        fake.publish(own, DRAFT_COMMIT, lambda p: draft_dir(p, QWEN4))
        cached_main(self.cache, repo, "a" * 40, qwen4_gguf)
        cached_main(self.cache, former, "b" * 40, lambda p: draft_dir(p, QWEN4))
        chosen = selection(self.root, repo + ":Q2_0")
        pinned = selection(self.root, repo + ":Q2_0", revision="a" * 40)
        lacks = (
            f"Drafting with {former}@{'b' * 12}, Qwen4-35B-A3B's former draft: "
            f"the Hub cache lacks its draft, {own}"
        )
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            output, _ = self.prepare(chosen)
            self.assertIn(
                f"{lacks}; a later start that reaches the Hub installs it.\n", output
            )
            output, _ = self.prepare(pinned)
            self.assertIn(f"{lacks}.\n", output)
            with self.assertRaisesRegex(models.ModelError, f"cannot resolve {own}: "):
                self.prepare(selection(self.root, repo + ":Q2_0", draft_model=own))
        for installed in (chosen, pinned):
            self.assertEqual(
                assembly.verify(installed.link)["sources"]["draft"],
                {"repo": former, "revision": "b" * 40},
            )
        self.assertEqual((fake.requests, fake.downloads), ([], []))
        output, _ = self.prepare(chosen)
        self.assertIn(
            f"Updating {repo}:Q2_0: its draft is now {own}@{DRAFT_COMMIT[:12]}.", output
        )
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["draft"],
            {"repo": own, "revision": DRAFT_COMMIT},
        )
        self.assertEqual(
            sorted(fake.downloads), [f"{own}/config.json", f"{own}/model.safetensors"]
        )

    def test_the_engine_says_what_weights_auto_changes_of_an_assemblys_target(self):
        # What the app offers --weights by is the engine's answer, asked of
        # the target's files linked as the assembly links them; where the
        # engine does not say, nothing is said.
        root = self.root / "files"
        root.mkdir()
        files = {}
        for name in ("config.json", "target/model.safetensors", "tokenizer/t.json"):
            files[name] = root / name.replace("/", "-")
            files[name].write_bytes(name.encode())
        seen = {}

        def engine(arguments, purpose):
            target = Path(arguments[-1])
            seen.update(
                arguments=arguments[:-1],
                target={
                    str(p.relative_to(target)): p.read_bytes() for p in target.iterdir()
                },
            )
            return '{"family": "Qwen3.8-27B", "quantizable_weights": true}'

        with mock.patch.object(models, "run_engine", engine):
            self.assertIs(upstream._weights_auto_changes("mlx-affine", files), True)
        self.assertEqual(
            seen,
            {
                "arguments": [
                    "model-check",
                    "mlx-affine",
                    "none",
                    str(files["config.json"]),
                ],
                "target": {"model.safetensors": b"target/model.safetensors"},
            },
        )
        for said in ('{"family": "Qwen3.8-27B"}', models.ModelError("refused")):
            with mock.patch.object(models, "run_engine", side_effect=[said]):
                self.assertIsNone(upstream._weights_auto_changes("mlx-affine", files))

    def test_an_assembly_records_what_its_template_makes_of_reasoning(self):
        # The server's own report (chat_templates.tokenizer_reasoning), asked
        # of the assembly's tokenizer files linked as it links them; nothing
        # where the tokenizer does not load.
        from server import chat_templates

        root = self.root / "files"
        root.mkdir()
        files = {}
        for name in ("config.json", "tokenizer/tokenizer.json", "target/m.gguf"):
            files[name] = root / name.replace("/", "-")
            files[name].write_bytes(name.encode())
        seen = {}

        def reasoning(directory, chat_format):
            seen.update(
                files={p.name: p.read_bytes() for p in Path(directory).iterdir()},
                chat_format=chat_format,
            )
            return {"thinks": True, "efforts": [], "default": None}

        with mock.patch.object(chat_templates, "tokenizer_reasoning", reasoning):
            self.assertEqual(
                upstream._reasoning(MOE.name, files),
                {"thinks": True, "efforts": [], "default": None},
            )
        self.assertEqual(
            seen,
            {
                "files": {"tokenizer.json": b"tokenizer/tokenizer.json"},
                "chat_format": MOE.chat_format,
            },
        )
        # A tokenizer.json that is none.
        self.assertIsNone(upstream._reasoning(MOE.name, files))

    def test_family_is_identified_by_architecture_not_name(self):
        # The engine's check (its model-check command), with and without the
        # draft, of each family's MLX checkpoint (Inkling 2's and Muse
        # Glimmer's release's).
        for family in families.FAMILIES:
            config = mlx_target(self.root / family.name, family) / "config.json"
            draft = draft_dir(self.root / family.name / "draft", family)
            vision = "safetensors" if family.vision else "none"
            for arguments in ({}, {"draft": draft / "config.json"}):
                self.assertIs(
                    upstream.check_model("mlx-affine", vision, config, **arguments),
                    family,
                )

        # The GGUF_CONFIGS families load from a GGUF too: the config the
        # installer derives from it and its header name the family, with and
        # without its draft (Flint's flat config, its release's keys, and a
        # test draft naming one of its reserved tokens as its mask; Inkling
        # 2's and Muse Glimmer's release drafts), and another family's draft
        # is refused.
        def headers(family):
            directory = self.root / family.name / "target"
            directory.mkdir(parents=True, exist_ok=True)
            write_target(
                directory / "model.gguf", fixture(family=family), tensor_table(family)
            )
            return {"headers": directory}

        for family in GGUF_CONFIGS:
            configs = CONFIGS / family.name.lower()
            gguf_check = headers(family)
            for arguments in ({}, {"draft": configs / "draft" / "config.json"}):
                self.assertIs(
                    upstream.check_model(
                        "gguf",
                        "none",
                        gguf_config(family),
                        **gguf_check,
                        **arguments,
                    ),
                    family,
                )
        # Inkling 2's GGUF in Unsloth's own layout (the root files of
        # unsloth/Inkling-2-Mini-GGUF) names its family too.
        unsloth = self.root / "inkling2" / "target"
        unsloth.mkdir(parents=True)
        write_target(
            unsloth / "model.gguf",
            fixture(family=INKLING, metadata="gguf-metadata-inkling2.json"),
            tensor_table(INKLING, "gguf-tensors-inkling2.json"),
        )
        configs = CONFIGS / INKLING.name.lower()
        self.assertIs(
            upstream.check_model(
                "gguf",
                "none",
                configs / "config.json",
                headers=unsloth,
                draft=configs / "draft" / "config.json",
            ),
            INKLING,
        )
        flash = families.named("Qwen3.8-Flash-Next")
        configs = CONFIGS / flash.name.lower()
        gguf_check = headers(flash)
        with self.assertRaisesRegex(
            models.ModelError, "draft config hidden_size mismatch: checkpoint 5120"
        ):
            upstream.check_model(
                "gguf",
                "none",
                configs / "config.json",
                draft=draft_dir(self.root / "draft", DENSE) / "config.json",
                **gguf_check,
            )
        # A differing size or model type is another model, whatever the
        # repository is called; the engine names it. A field a family's
        # fine-tune could change is refused as a mismatch.
        for changes, refusal in (
            (
                {"num_hidden_layers": 48},
                UNSUPPORTED.format(
                    "text config num_hidden_layers: safetensors 48, Qwen3.8-27B 64"
                ),
            ),
            (
                {"max_position_embeddings": 131072},
                UNSUPPORTED.format(
                    "text config max_position_embeddings: safetensors 131072, "
                    "Qwen3.8-27B 262144"
                ),
            ),
            (
                {"vocab_size": 151936},
                UNSUPPORTED.format(
                    "text config vocab_size: safetensors 151936, Qwen3.8-27B 248320"
                ),
            ),
            (
                {"head_dim": 128},
                UNSUPPORTED.format(
                    "text config head_dim: safetensors 128, Qwen3.8-27B 256"
                ),
            ),
            (
                {"model_type": "qwen3_moe"},
                UNSUPPORTED.format("text model type qwen3_moe"),
            ),
            (
                {"num_experts": 128},
                "num_experts mismatch: safetensors 128, runtime 256",
            ),
        ):
            family = MOE if "num_experts" in changes else DENSE
            root = mlx_target(self.root / "changed", family, changes=changes)
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(models.ModelError, refusal),
            ):
                upstream.check_model("mlx-affine", "none", root / "config.json")
        (self.root / "changed/config.json").write_text(
            json.dumps({"hidden_size": 5120})
        )
        with self.assertRaisesRegex(
            models.ModelError, UNSUPPORTED.format("its config has no text_config")
        ):
            upstream.check_model(
                "mlx-affine", "none", self.root / "changed/config.json"
            )

    def test_a_family_without_a_known_draft_is_refused(self):
        config = mlx_target(self.root / "target", MOE) / "config.json"
        with (
            mock.patch.object(families, "FAMILIES", (DENSE,)),
            self.assertRaisesRegex(
                models.ModelError,
                "no DFlash2 draft is known for the Qwen3.6-35B-A3B family",
            ),
        ):
            upstream.check_model("mlx-affine", "none", config)

    def test_gguf_selection_passes_over_mtp_heads_and_importance_matrices(self):
        # ggml-org/Qwen4-35B-A3B-GGUF's files: an MTP head beside each quant
        # and an importance matrix at the root are no targets, so each
        # quant's name selects it; so is its BF16 file.
        files = {
            "Qwen4-35B-A3B-BF16.gguf",
            "Qwen4-35B-A3B-Q4_K_M.gguf",
            "Qwen4-35B-A3B-Q6_K.gguf",
            "Qwen4-35B-A3B-Q8_0.gguf",
            "imatrix-Qwen4-35B-A3B.gguf",
            "mmproj-Qwen4-35B-A3B-BF16.gguf",
            "mtp-Qwen4-35B-A3B-BF16.gguf",
            "mtp-Qwen4-35B-A3B-Q4_K_M.gguf",
            "mtp-Qwen4-35B-A3B-Q8_0.gguf",
        }
        for variant in ("Q4_K_M", "Q6_K", "Q8_0", "BF16"):
            self.assertEqual(
                upstream.select_gguf(files, variant),
                ([f"Qwen4-35B-A3B-{variant}.gguf"], False),
            )
        self.assertEqual(
            [target.files for target in upstream.root_targets(files)],
            [
                (f"Qwen4-35B-A3B-{variant}.gguf",)
                for variant in ("BF16", "Q4_K_M", "Q6_K", "Q8_0")
            ],
        )
        # unsloth's Flash-Next repository keeps an MTP head at its root too.
        self.assertEqual(
            upstream.select_gguf(
                {
                    "Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00001.gguf",
                    "mtp-Qwen3.8-Flash-Next-Q8_0.gguf",
                },
                "Q8_0",
            ),
            (["Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00001.gguf"], False),
        )

    def test_gguf_selection_passes_over_a_draft_beside_its_target(self):
        # meta-models/Muse-Glimmer-1.5-30B-GGUF's files: its target, a DFlash
        # draft of it in GGUF, which is no target, and its vision projector.
        # The target is the repository's one, which no :VARIANT, its quant
        # and the words before it select alike; the draft's name selects
        # nothing.
        target = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        draft = "dflash-" + target
        files = {target, draft, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"}
        self.assertTrue(upstream.companion_named(draft))
        self.assertEqual(
            [found.files for found in upstream.root_targets(files)], [(target,)]
        )
        for variant in (None, "Q4_K", "INT4-Q4_K", "int4-q4_k"):
            with self.subTest(variant=variant):
                self.assertEqual(
                    upstream.select_gguf(files, variant), ([target], False)
                )
        with self.assertRaisesRegex(
            models.ModelError,
            r"^no single GGUF matches :dflash-Muse-Glimmer-1\.5-30B-INT4-Q4_K "
            r"\(GGUF targets: Muse-Glimmer-1\.5-30B-INT4-Q4_K\)$",
        ):
            upstream.select_gguf(files, draft.removesuffix(".gguf"))
        # Other publishers' repositories of it, their GGUF files as the Hub
        # listed them on 12-18: drafts named dflash-MODEL-QUANT.gguf at the
        # root or in a dflash/ folder (unsloth's), beside targets of some of
        # the same quants. No target holds a draft's file: a quant published
        # as a target and a draft selects the target, one published only as
        # a draft selects nothing, and nor does the drafts' folder.
        model = "Muse-Glimmer-1.5-30B"

        def repository(targets, drafts, projectors, other=()):
            return (
                {f"{model}-{quant}.gguf" for quant in targets}
                | {f"dflash-{model}-{quant}.gguf" for quant in drafts}
                | {f"mmproj-{model}-{quant}.gguf" for quant in projectors}
                | set(other)
            )

        bf16_parts = [
            f"{model}-bf16/{model}-bf16-0000{n}-of-00002.gguf" for n in (1, 2)
        ]
        for publisher, files, selected in (
            (
                "unsloth",
                repository(
                    ("BF16", "NVFP4", "Q8_0", "UD-Q4_K_XL"),
                    ("Q4_K_M",),
                    ("BF16", "Q4_K_M", "Q8_0"),
                    [
                        f"dflash/dflash-{model}-{quant}.gguf"
                        for quant in ("BF16", "NVFP4", "Q8_0")
                    ],
                ),
                {
                    "Q8_0": [f"{model}-Q8_0.gguf"],
                    "UD-Q4_K_XL": [f"{model}-UD-Q4_K_XL.gguf"],
                    "Q4_K_M": None,
                    "dflash": None,
                },
            ),
            (
                "bartowski",
                repository(
                    (
                        *("IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_M", "IQ3_XS"),
                        *("IQ3_XXS", "IQ4_NL", "IQ4_XS", "Q2_K", "Q3_K_L", "Q3_K_M"),
                        *("Q3_K_S", "Q4_0", "Q4_1", "Q4_K_L", "Q4_K_M", "Q4_K_S"),
                        *("Q5_K_M", "Q5_K_S", "Q6_K", "Q6_K_L", "Q8_0"),
                    ),
                    ("Q4_0", "Q8_0", "bf16"),
                    ("bf16", "f16"),
                    [*bf16_parts, f"{model}-imatrix.gguf"],
                ),
                {
                    "Q4_0": [f"{model}-Q4_0.gguf"],
                    "Q8_0": [f"{model}-Q8_0.gguf"],
                    f"{model}-bf16": bf16_parts,
                    "bf16": None,
                },
            ),
            (
                "ggml-org",
                repository(
                    ("BF16", "Q4_K_M", "Q8_0"),
                    ("BF16", "Q4_0", "Q8_0"),
                    ("BF16", "Q8_0"),
                ),
                {
                    "BF16": [f"{model}-BF16.gguf"],
                    "Q4_K_M": [f"{model}-Q4_K_M.gguf"],
                    "Q8_0": [f"{model}-Q8_0.gguf"],
                    "Q4_0": None,
                },
            ),
        ):
            targets = upstream.root_targets(files) + upstream.folder_targets(files)
            self.assertFalse(
                [name for found in targets for name in found.files if "dflash" in name]
            )
            for variant, chosen in selected.items():
                with self.subTest(publisher=publisher, variant=variant):
                    if chosen is not None:
                        self.assertEqual(
                            upstream.select_gguf(files, variant), (chosen, False)
                        )
                        continue
                    with self.assertRaisesRegex(
                        models.ModelError, f"^no single GGUF matches :{variant} "
                    ):
                        upstream.select_gguf(files, variant)

    def test_gguf_selection_takes_the_one_name_ending_in_dot_variant(self):
        # mradermacher/Qwen4-35B-A3B-GGUF's files, named MODEL.QUANT.gguf:
        # each quant's name is the only one ending in .QUANT, which selects
        # it as a choice by its ending, reported; the variant past the words
        # the names share still names it.
        quants = (
            *("IQ4_XS", "Q2_K", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q4_K_M"),
            *("Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0"),
        )
        files = {f"Qwen4-35B-A3B.{quant}.gguf" for quant in quants}
        files |= {".gitattributes", "README.md"}
        for quant in quants:
            selected = [f"Qwen4-35B-A3B.{quant}.gguf"]
            with self.subTest(quant=quant):
                for variant in (quant, quant.lower()):
                    self.assertEqual(
                        upstream.select_gguf(files, variant), (selected, True)
                    )
                self.assertEqual(
                    upstream.select_gguf(files, f"A3B.{quant}"), (selected, False)
                )
        # Only a whole word after the dot is the ending; a repository of one
        # name needs no report.
        for variant in ("K_M", "4_K_M", "Q4_K"):
            with (
                self.subTest(variant=variant),
                self.assertRaisesRegex(
                    models.ModelError, f"^no single GGUF matches :{variant} "
                ),
            ):
                upstream.select_gguf(files, variant)
        self.assertEqual(
            upstream.select_gguf({"Qwen4-35B-A3B.Q8_0.gguf"}, "Q8_0"),
            (["Qwen4-35B-A3B.Q8_0.gguf"], False),
        )
        # A dash ending wins over dot endings, as before them; never one of
        # several names ending so after a dot.
        self.assertEqual(
            upstream.select_gguf(files | {"Qwen4-35B-A3B-UD-Q4_K_M.gguf"}, "Q4_K_M"),
            (["Qwen4-35B-A3B-UD-Q4_K_M.gguf"], True),
        )
        other = "Qwen4-35B-A3B-Base.Q4_K_M.gguf"
        with self.assertRaisesRegex(
            models.ModelError,
            rf"^no single GGUF matches :Q4_K_M .*{re.escape(other[:-5])}, ",
        ):
            upstream.select_gguf(files | {other}, "Q4_K_M")

    def test_an_importance_matrix_named_after_its_model_is_no_target(self):
        # mradermacher/Qwen4-35B-A3B-i1-GGUF's files: its importance matrix,
        # MODEL.imatrix.gguf, is no target, so the repository holds none.
        files = {".gitattributes", "Qwen4-35B-A3B.imatrix.gguf", "README.md"}
        self.assertEqual(upstream.root_targets(files), [])
        for variant in (None, "imatrix"):
            with (
                self.subTest(variant=variant),
                self.assertRaisesRegex(models.ModelError, r"\(GGUF targets: none\)$"),
            ):
                upstream.select_gguf(files, variant)
        # A name whose last word, after a dot or a dash, is imatrix is one;
        # a model whose name holds the word elsewhere is not.
        for name, companion in (
            ("Qwen4-35B-A3B.imatrix.gguf", True),
            ("Qwen4-35B-A3B-imatrix.gguf", True),
            ("imatrix-Qwen4-35B-A3B.gguf", True),
            ("Qwen3.8-27B-iMatrix-NVFP4.gguf", False),
            ("Qwen4-35B-A3B.Q4_K_M.gguf", False),
        ):
            with self.subTest(name=name):
                self.assertEqual(upstream.companion_named(name), companion)
        # The repository is refused for holding no target, before any
        # header is read.
        fake = FakeHub(self, self.cache)

        def repository(root):
            root.mkdir(parents=True)
            (root / "Qwen4-35B-A3B.imatrix.gguf").write_bytes(b"not a GGUF")
            (root / "README.md").touch()

        fake.publish("owner/model-i1-GGUF", "a" * 40, repository)
        with self.assertRaisesRegex(models.ModelError, r"\(GGUF targets: none\)$"):
            self.prepare(selection(self.root, "owner/model-i1-GGUF"))
        self.assertEqual(fake.range_reads, [])

    def test_a_variant_folder_of_one_whole_gguf_is_its_target(self):
        # DevQuasar/Qwen.Qwen4-35B-A3B-GGUF's files: each variant's folder
        # holds one whole GGUF, but Q8_0's, which holds a split GGUF's parts;
        # the projector and MTP head at the root are no targets.
        whole = ("Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K")
        q8_0 = [
            f"Q8_0/Qwen.Qwen4-35B-A3B.f16.gguf.Q8_0.gguf-0000{n}-of-00005.gguf"
            for n in range(1, 6)
        ]
        files = {f"{quant}/Qwen.Qwen4-35B-A3B.f16.gguf.{quant}.gguf" for quant in whole}
        files |= {
            *q8_0,
            ".gitattributes",
            "README.md",
            "mmproj-Qwen.Qwen4-35B-A3B.f16.gguf",
            "mtp-Qwen.Qwen4-35B-A3B.f16.gguf",
        }
        for quant in whole:
            with self.subTest(quant=quant):
                self.assertEqual(
                    upstream.select_gguf(files, quant),
                    ([f"{quant}/Qwen.Qwen4-35B-A3B.f16.gguf.{quant}.gguf"], False),
                )
        self.assertEqual(upstream.select_gguf(files, "Q8_0"), (q8_0, False))
        listed = "Q2_K, Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0 (split, 5 parts)"
        for variant, choice in (
            (None, "select a GGUF with OWNER/REPO:VARIANT"),
            ("MTP", "no single GGUF matches :MTP"),
        ):
            with (
                self.subTest(variant=variant),
                self.assertRaisesRegex(
                    models.ModelError,
                    f"^{re.escape(f'{choice} (GGUF targets: {listed})')}$",
                ),
            ):
                upstream.select_gguf(files, variant)
        # A projector, MTP head or importance matrix beside the whole GGUF in
        # its folder leaves it the folder's target, as beside a split GGUF's
        # parts.
        one = "Q4_K_M/Model.Q4_K_M.gguf"
        parts = [f"Q4_K_M/Model-Q4_K_M-0000{n}-of-00002.gguf" for n in (1, 2)]
        for companion in ("mmproj-F16.gguf", "mtp-Model.gguf", "Model.imatrix.gguf"):
            for target in ([one], parts):
                with self.subTest(companion=companion, target=target):
                    self.assertEqual(
                        upstream.select_gguf(
                            {*target, f"Q4_K_M/{companion}"}, "Q4_K_M"
                        ),
                        (target, False),
                    )
        # A folder of several GGUF files that are not one split GGUF's parts
        # is still refused, and not among the targets a refusal lists.
        for other in ("Q4_K_M/Model-v2.Q4_K_M.gguf", parts[0]):
            with (
                self.subTest(other=other),
                self.assertRaisesRegex(
                    models.ModelError,
                    "is not one part of the split GGUF in Q4_K_M/ "
                    r"\(NAME-0000K-of-0000N\.gguf\)$",
                ),
            ):
                upstream.select_gguf({one, other}, "Q4_K_M")
        self.assertEqual(upstream.selectable_folders({one, parts[0]}), [])

    def test_gguf_selection_is_exact_and_takes_split_variant_folders(self):
        files = {
            "Qwen3.8-27B-UD-Q4_K_M.gguf",
            "Qwen3.8-27B-Q4_0.gguf",
            "Qwen3.8-27B-Q8_0.gguf",
            "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
            "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf",
            "mmproj-F16.gguf",
            "mmproj-BF16.gguf",
        }
        self.assertEqual(
            upstream.select_gguf(files, "UD-Q4_K_M"),
            (["Qwen3.8-27B-UD-Q4_K_M.gguf"], False),
        )
        self.assertEqual(
            upstream.select_gguf(files, "q4_0"), (["Qwen3.8-27B-Q4_0.gguf"], False)
        )
        # Q4_K_M names the plain file; without one, the one file ending so,
        # which the caller reports, and never one of several.
        both = files | {"Qwen3.8-27B-Q4_K_M.gguf"}
        self.assertEqual(
            upstream.select_gguf(both, "Q4_K_M"), (["Qwen3.8-27B-Q4_K_M.gguf"], False)
        )
        self.assertEqual(
            upstream.select_gguf(files, "Q4_K_M"),
            (["Qwen3.8-27B-UD-Q4_K_M.gguf"], True),
        )
        # The one file ending so is the only target :VARIANT selects: an MTP
        # head's folder is none.
        self.assertEqual(
            upstream.select_gguf(
                {"Qwen3.8-27B-UD-Q4_K_M.gguf", "MTP/mtp-Qwen3.8-27B-Q4_0.gguf"},
                "Q4_K_M",
            ),
            (["Qwen3.8-27B-UD-Q4_K_M.gguf"], False),
        )
        # A refusal lists the targets :VARIANT selects: a folder that holds a
        # whole split GGUF, not an incomplete one, nor an MTP head's folder,
        # which :MTP cannot select.
        with self.assertRaisesRegex(
            models.ModelError,
            "no single GGUF matches :Q4_K_M .*Qwen3.8-27B-UD-Q4_K_M, "
            r"Qwen3.8-27B-XL-Q4_K_M\)$",
        ):
            upstream.select_gguf(files | {"Qwen3.8-27B-XL-Q4_K_M.gguf"}, "Q4_K_M")
        with self.assertRaisesRegex(
            models.ModelError,
            "^no single GGUF matches :IQ2_XXS .*Qwen3.8-27B-UD-Q4_K_M, "
            r"BF16 \(split, 2 parts\)\)$",
        ):
            upstream.select_gguf(
                files | {"BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf"}, "IQ2_XXS"
            )
        # An MTP head's folder holds no target for :MTP to name.
        with self.assertRaisesRegex(models.ModelError, "^no single GGUF matches :MTP "):
            upstream.select_gguf(files, "MTP")
        # A projector is never a target, however its publisher names it.
        self.assertEqual(
            upstream.select_gguf({"Model-PQ2_0.gguf", "Model-mmproj-BF16.gguf"}, None),
            (["Model-PQ2_0.gguf"], False),
        )
        # A variant no root file names may be a folder of a split GGUF's
        # parts, which must all be present.
        self.assertEqual(
            upstream.select_gguf(
                files | {"BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf"}, "BF16"
            ),
            (
                [
                    "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf",
                    "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf",
                ],
                False,
            ),
        )
        with self.assertRaisesRegex(models.ModelError, "incomplete"):
            upstream.select_gguf(files, "BF16")
        # The folder :VARIANT names exactly wins over a root name that only
        # ends in -VARIANT, beside one root name or several; a choice by that
        # ending among several targets, folders included, is reported.
        folder = [f"Q4_K_M/Qwen3.8-27B-Q4_K_M-0000{n}-of-00002.gguf" for n in (1, 2)]
        for repository in (files | {*folder}, {"Qwen3.8-27B-UD-Q4_K_M.gguf", *folder}):
            with self.subTest(files=sorted(repository)):
                self.assertEqual(
                    upstream.select_gguf(repository, "Q4_K_M"), (folder, False)
                )
        bf16 = [f"BF16/Qwen3.8-27B-BF16-0000{n}-of-00002.gguf" for n in (1, 2)]
        self.assertEqual(
            upstream.select_gguf({"Qwen3.8-27B-UD-Q4_K_M.gguf", *bf16}, "Q4_K_M"),
            (["Qwen3.8-27B-UD-Q4_K_M.gguf"], True),
        )
        # Two files of one part number are not one GGUF's parts.
        parts = {
            "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf",
            "BF16/Qwen3.8-27B-BF16-00001-of-00003.gguf",
        }
        with self.assertRaisesRegex(
            models.ModelError, "are both part 1 of the split GGUF in BF16/"
        ):
            upstream.select_gguf(files | parts, "BF16")
        # Nor are the parts of several names, in whichever order their names
        # and numbers sort; the engine refuses them alike (findTargetGgufs).
        for first, second in (("A", "B"), ("B", "A")):
            parts = {
                f"BF16/{first}-00001-of-00002.gguf",
                f"BF16/{second}-00002-of-00002.gguf",
            }
            with (
                self.subTest(parts=sorted(parts)),
                self.assertRaisesRegex(
                    models.ModelError,
                    "^the split GGUF in BF16/ mixes the parts of several split "
                    r"GGUFs \(A, B\); a split GGUF is the parts of one name, "
                    r"NAME-0000K-of-0000N\.gguf$",
                ),
            ):
                upstream.select_gguf(parts, "BF16")
        # A repository of one GGUF has no shared name to strip, and needs no
        # variant.
        for variant in ("UD-Q4_K_M", "Q4_K_M", None):
            self.assertEqual(
                upstream.select_gguf({"Qwen3.8-27B-UD-Q4_K_M.gguf"}, variant),
                (["Qwen3.8-27B-UD-Q4_K_M.gguf"], False),
            )
        for variant in (None, "Q4", "missing"):
            with (
                self.subTest(variant=variant),
                self.assertRaisesRegex(models.ModelError, "Qwen3.8-27B-Q8_0, "),
            ):
                upstream.select_gguf(files, variant)
        # The native loader finds a target by its .gguf extension alone.
        for variant in ("Q4_K_M", None):
            with (
                self.subTest(variant=variant),
                self.assertRaisesRegex(models.ModelError, r"\(GGUF targets: none\)$"),
            ):
                upstream.select_gguf({"Qwen3.8-27B-Q4_K_M.GGUF"}, variant)
        # A refusal lists the folder targets too, which are all of a
        # repository that keeps every variant in a folder.
        iq3 = [f"IQ3_S/Model-IQ3_S-0000{n}-of-00002.gguf" for n in (1, 2)]
        folders = {*iq3, "IQ3_S/mmproj-F16.gguf", "mmproj-F16.gguf", "README.md"}
        self.assertEqual(upstream.select_gguf(folders, "IQ3_S"), (iq3, False))
        for variant, choice in (
            ("Q2_0", "no single GGUF matches :Q2_0"),
            (None, "select a GGUF with OWNER/REPO:VARIANT"),
        ):
            with (
                self.subTest(variant=variant),
                self.assertRaisesRegex(
                    models.ModelError,
                    f"^{re.escape(choice)} "
                    r"\(GGUF targets: IQ3_S \(split, 2 parts\)\)$",
                ),
            ):
                upstream.select_gguf(folders, variant)

    def test_a_shared_ngram_table_is_each_root_split_gguf_s_last_part(self):
        # ISTA-DASLab's Qwen4-35B-A3B GSQ-RCO repository: each build's first
        # part at the root, the n-gram table, its last part, once in ngram/.
        builds = ("IQ2_S", "IQ3_S", "IQ3_XXS", "Q2_K_XL")
        first = {b: f"Qwen4-35B-A3B-GSQ-RCO-{b}-00001-of-00002.gguf" for b in builds}
        q8_0, bf16 = (f"ngram/Qwen4-35B-A3B-ngram-{t}.gguf" for t in ("Q8_0", "BF16"))
        files = {
            *first.values(),
            q8_0,
            bf16,
            "mmproj-Qwen4-35B-A3B-BF16.gguf",
            "README.md",
        }
        for build in builds:
            with self.subTest(build=build):
                self.assertEqual(
                    upstream.select_gguf(files, build), ([first[build], bf16], False)
                )
        # Only one table, whatever its type, serves every build; several
        # without a BF16 or a Q8_0 one name none.
        self.assertEqual(
            upstream.select_gguf(files - {bf16}, "IQ3_XXS"),
            ([first["IQ3_XXS"], q8_0], False),
        )
        f16, q4_0 = (f"ngram/Qwen4-35B-A3B-ngram-{t}.gguf" for t in ("F16", "Q4_0"))
        with self.assertRaisesRegex(
            models.ModelError,
            "the split GGUF Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS is incomplete",
        ):
            upstream.select_gguf(files - {q8_0, bf16} | {f16, q4_0}, "IQ3_XXS")
        # A prefix of several builds names none of them, and the listing
        # counts each build's table among its parts.
        with self.assertRaisesRegex(
            models.ModelError,
            r"^no single GGUF matches :IQ3 \(GGUF targets: "
            r"Qwen4-35B-A3B-GSQ-RCO-IQ2_S \(split, 2 parts\), ",
        ):
            upstream.select_gguf(files, "IQ3")
        # A build whose own parts are whole, or that lacks another part than
        # its last, takes no table.
        whole = {
            "Qwen4-35B-A3B-GSQ-RCO-Q4_K-00001-of-00002.gguf",
            "Qwen4-35B-A3B-GSQ-RCO-Q4_K-00002-of-00002.gguf",
        }
        self.assertEqual(
            upstream.select_gguf(files | whole, "Q4_K"), (sorted(whole), False)
        )
        with self.assertRaisesRegex(models.ModelError, "incomplete"):
            upstream.select_gguf(
                {"M-Q4_K-00002-of-00003.gguf", "M-Q4_K-00003-of-00003.gguf", q8_0},
                "Q4_K",
            )
        # The native loader finds the table under its build's last part's name.
        self.assertEqual(
            upstream.part_names([first["IQ3_XXS"], bf16]),
            [first["IQ3_XXS"], "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"],
        )
        self.assertEqual(upstream.part_names(sorted(whole)), sorted(whole))

    def test_a_split_gguf_takes_the_bf16_table_unless_its_variant_names_another(self):
        # ISTA-DASLab's Qwen4-35B-A3B GSQ-RCO repository at 5ad37d06, of the
        # sizes the Hub lists: they quantized each build against the BF16
        # table and keep the Q8_0 one for small disks.
        builds = {"IQ2_S": 13386391840, "IQ3_XXS": 15537914144}
        first = {b: f"Qwen4-35B-A3B-GSQ-RCO-{b}-00001-of-00002.gguf" for b in builds}
        q8_0, bf16 = (f"ngram/Qwen4-35B-A3B-ngram-{t}.gguf" for t in ("Q8_0", "BF16"))
        sizes = {first[b]: size for b, size in builds.items()}
        sizes |= {q8_0: 21760487616, bf16: 40960917696}
        files = set(sizes) | {"mmproj-Qwen4-35B-A3B-BF16.gguf", "README.md"}
        build = first["IQ3_XXS"]
        for variant, table in (
            ("IQ3_XXS", bf16),
            ("IQ3_XXS-ngram-BF16", bf16),
            ("IQ3_XXS-ngram-Q8_0", q8_0),
            ("iq3_xxs-NGRAM-q8_0", q8_0),
        ):
            with self.subTest(variant=variant):
                self.assertEqual(
                    upstream.select_gguf(files, variant), ([build, table], False)
                )
        # Without a BF16 table Q8_0 is taken, and a variant names any other.
        f16 = "ngram/Qwen4-35B-A3B-ngram-F16.gguf"
        for variant, table in (("IQ3_XXS", q8_0), ("IQ3_XXS-ngram-F16", f16)):
            with self.subTest(variant=variant, tables="Q8_0 and F16"):
                self.assertEqual(
                    upstream.select_gguf(files - {bf16} | {f16}, variant),
                    ([build, table], False),
                )
        # A repository of one table takes it, by its type or without one;
        # another type names no target.
        for variant in ("IQ3_XXS", "IQ3_XXS-ngram-Q8_0"):
            with self.subTest(variant=variant, tables="Q8_0"):
                self.assertEqual(
                    upstream.select_gguf(files - {bf16}, variant),
                    ([build, q8_0], False),
                )
        with self.assertRaisesRegex(
            models.ModelError, r"^no single GGUF matches :IQ3_XXS-ngram-BF16 "
        ):
            upstream.select_gguf(files - {bf16}, "IQ3_XXS-ngram-BF16")
        # The tables' folder holds no target, though it holds one GGUF.
        with self.assertRaisesRegex(
            models.ModelError,
            r"^no single GGUF matches :ngram \(GGUF targets: [^;]*-IQ3_XXS "
            r"\(split, 2 parts\)\)$",
        ):
            upstream.select_gguf(files - {bf16}, "ngram")
        # The listing names each target's size with the table it takes, and
        # the tables, with how a variant takes the other.
        with self.assertRaisesRegex(
            models.ModelError,
            re.escape(
                "select a GGUF with OWNER/REPO:VARIANT (GGUF targets: "
                "Qwen4-35B-A3B-GSQ-RCO-IQ2_S (split, 2 parts, 54.35 GB), "
                "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (split, 2 parts, 56.50 GB); a "
                f"split GGUF's last part: {bf16} (40.96 GB) by default, "
                f"{q8_0} (21.76 GB) by :VARIANT-ngram-Q8_0)"
            ),
        ):
            upstream.select_gguf(files, None, sizes)
        with self.assertRaisesRegex(
            models.ModelError,
            re.escape(
                "no single GGUF matches :IQ-ngram-Q8_0 (GGUF targets: "
                "Qwen4-35B-A3B-GSQ-RCO-IQ2_S (split, 2 parts, 35.15 GB), "
                "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (split, 2 parts, 37.30 GB))"
            ),
        ):
            upstream.select_gguf(files, "IQ-ngram-Q8_0", sizes)

    def test_an_installation_keeps_its_n_gram_table_through_an_update(self):
        fake = fake_hub(self, self.cache)
        fake.publish(ISTA, "a" * 40, ista_qwen4)
        chosen = selection(self.root, ISTA + ":IQ3_XXS")
        # 1.7.8 took the Q8_0 table.
        with mock.patch.object(upstream, "TABLE_TYPES", ("Q8_0",)):
            self.prepare(chosen)
        self.assertEqual(linked_table(chosen.link), ISTA_TABLES["Q8_0"])
        # A start of the commit, and one of a new commit, keep it and fetch
        # no other table.
        output, _ = self.prepare(chosen)
        self.assertIn("is already installed", output)
        fake.publish(ISTA, "b" * 40, ista_qwen4)
        fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertIn(f"{ISTA} moved from {'a' * 12} to {'b' * 12}.", output)
        # The fixture's table is of a few bytes; no other table is named.
        self.assertIn(f"its last part {ISTA_TABLES['Q8_0']} (0.00 GB).\n", output)
        record = assembly.verify(chosen.link)
        self.assertEqual(record["sources"]["target"]["revision"], "b" * 40)
        self.assertEqual(linked_table(chosen.link), ISTA_TABLES["Q8_0"])
        self.assertNotIn(f"{ISTA}/{ISTA_TABLES['BF16']}", fake.downloads)
        # So does one that no longer verifies, as a copy to another Mac or
        # disk can change a file's modification time: its record names it.
        record = assembly.verify(chosen.link)
        first = Path(record["files"]["target/" + ISTA_FIRST]["path"]).resolve()
        times = first.stat()
        os.utime(first, ns=(times.st_atime_ns, times.st_mtime_ns + 1))
        fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertIn(f"Reinstalling {ISTA}:IQ3_XXS: resolved model file", output)
        self.assertEqual(linked_table(chosen.link), ISTA_TABLES["Q8_0"])
        self.assertEqual(fake.downloads, [])
        # A new installation takes the BF16 table, naming how :VARIANT takes
        # the Q8_0 one, and :VARIANT-ngram-Q8_0 the Q8_0 one, which the cache
        # holds.
        fresh = selection(self.root / "fresh", ISTA + ":IQ3_XXS")
        output, _ = self.prepare(fresh)
        self.assertRegex(
            output,
            re.escape(
                f"Selected 2 split files {ISTA_FIRST} ... from {ISTA}, its last "
                f"part {ISTA_TABLES['BF16']} ("
            )
            + r"\d+\.\d\d GB\); "
            + re.escape(f":IQ3_XXS-ngram-Q8_0 takes {ISTA_TABLES['Q8_0']} (")
            + r"\d+\.\d\d GB\)\.\n",
        )
        self.assertEqual(linked_table(fresh.link), ISTA_TABLES["BF16"])
        self.assertIn(f"{ISTA}/{ISTA_TABLES['BF16']}", fake.downloads)
        fake.downloads.clear()
        small = selection(self.root / "fresh", ISTA + ":IQ3_XXS-ngram-Q8_0")
        self.prepare(small)
        self.assertEqual(linked_table(small.link), ISTA_TABLES["Q8_0"])
        self.assertEqual(fake.downloads, [])

    def test_bonsai_25_pq2_0_is_its_plain_file(self):
        files = {
            "Ternary-Bonsai-2.5-27B-PQ2_0.gguf",
            "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
            "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",
            "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
            "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
            "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
            "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf",
            "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf",
        }
        # A variant names its own file, never the file whose name only starts
        # with it, and no projector is a target.
        self.assertEqual(
            upstream.select_gguf(files, "PQ2_0"),
            (["Ternary-Bonsai-2.5-27B-PQ2_0.gguf"], False),
        )

    def test_a_root_split_gguf_is_one_target(self):
        parts = [f"Model-Q1_0-0000{n}-of-00003.gguf" for n in (1, 2, 3)]
        files = {*parts, "mmproj-BF16.gguf", "README.md"}
        whole = "Model-Q4_K_M.gguf"
        # Its parts are one target, named by its model's name or not at all.
        for repository, variant in (
            (files, None),
            (files, "Q1_0"),
            (files | {whole}, "Q1_0"),
        ):
            with self.subTest(files=sorted(repository), variant=variant):
                self.assertEqual(
                    upstream.select_gguf(repository, variant), (parts, False)
                )
        # Several targets are refused by their names, not their files; a
        # split GGUF's name says so.
        with self.assertRaisesRegex(
            models.ModelError,
            "select a GGUF with OWNER/REPO:VARIANT "
            r"\(GGUF targets: Model-Q1_0 \(split, 3 parts\), "
            r"Model-Q4_K_M\)",
        ):
            upstream.select_gguf(files | {whole}, None)
        one = "Model-Q2_0-00001-of-00001.gguf"
        with self.assertRaisesRegex(
            models.ModelError, r"Model-Q2_0 \(split, 1 part\), Model-Q4_K_M\)"
        ):
            upstream.select_gguf({one, whole}, None)
        # Every part of the selected target must be there; a target selected
        # beside an incomplete one is whole.
        incomplete = files - {parts[1]}
        with self.assertRaisesRegex(
            models.ModelError,
            f"the split GGUF Model-Q1_0 is incomplete: of its 3 parts it lacks 2; "
            f"found {parts[0]}, {parts[2]}",
        ):
            upstream.select_gguf(incomplete, None)
        with self.assertRaisesRegex(
            models.ModelError,
            f"the split GGUF Model-Q1_0 is incomplete: of its 3 parts it lacks 1, 2; "
            f"found {parts[2]}$",
        ):
            upstream.select_gguf({parts[2]}, None)
        self.assertEqual(
            upstream.select_gguf(incomplete | {whole}, "Q4_K_M"), ([whole], False)
        )
        # A whole file of the model beside its parts, such as their merge, is
        # a target of its own, which its name selects before the parts, by
        # :VARIANT or as the only name without one. Both are of one name, so
        # beside no other name it is no choice by its ending to report.
        merge = "Model-Q1_0.gguf"
        for repository, variant in (
            (files | {merge}, "Q1_0"),
            (files | {merge}, None),
            (files | {merge, whole}, "Q1_0"),
        ):
            with self.subTest(files=sorted(repository), variant=variant):
                self.assertEqual(
                    upstream.select_gguf(repository, variant), ([merge], False)
                )
        with self.assertRaisesRegex(
            models.ModelError,
            r"\(GGUF targets: Model-Q1_0, "
            r"Model-Q1_0 \(split, 3 parts\), Model-Q4_K_M\)",
        ):
            upstream.select_gguf(files | {merge, whole}, None)

    def test_architecture_is_checked_before_weight_downloads(self):
        # Another architecture, and fine-tunes of a supported one the engine
        # refuses at every start, such as one that ropes with YaRN, named by
        # the older `type` key.
        rope = family_config(DENSE)["text_config"]["rope_parameters"]
        del rope["rope_type"]
        fake = FakeHub(self, self.cache)
        for index, (changes, refusal) in enumerate(
            (
                (
                    {"num_hidden_layers": 48},
                    UNSUPPORTED.format(
                        "text config num_hidden_layers: safetensors 48, Qwen3.8-27B 64"
                    ),
                ),
                (
                    {"rms_norm_eps": 1e-5},
                    "text config rms_norm_eps mismatch: safetensors 1e-05, runtime 1e-06",
                ),
                (
                    {"tie_word_embeddings": True},
                    "text config tie_word_embeddings must be false",
                ),
                (
                    {"rope_parameters": rope | {"type": "yarn"}},
                    "text config rope_parameters type mismatch: safetensors yarn, "
                    "runtime default",
                ),
            )
        ):
            model = f"someone/fine-tune-{index}"
            fake.publish(
                model, "a" * 40, lambda p: mlx_target(p, DENSE, changes=changes)
            )
            fake.requests.clear(), fake.downloads.clear()
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(models.ModelError, refusal),
            ):
                self.prepare(selection(self.root, model))
            self.assertEqual(fake.requests, [(model, None)])
            self.assertEqual(fake.downloads, [f"{model}/config.json"])

    def test_only_a_splash_manifest_is_refused_as_a_package(self):
        def target(root):
            mlx_target(root, DENSE)
            (root / "manifest.json").write_text(json.dumps({"name": "a tool's file"}))

        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "b" * 40, target)
        package = {"format": {"name": "splash-packed-q4"}}
        fake.publish(
            "someone/package",
            "c" * 40,
            lambda p: (
                p.mkdir(parents=True),
                (p / "manifest.json").write_text(json.dumps(package)),
            ),
        )
        self.prepare(selection(self.root))
        self.assertEqual(
            assembly.verify(selection(self.root).link)["sources"]["target"]["revision"],
            "b" * 40,
        )
        with self.assertRaisesRegex(
            models.ModelError,
            "someone/package is a Splash package, which Splash no longer loads; "
            "serve the MLX model of its family instead: splash serve --model "
            "mlx-community/Qwen3.8-27B-4bit",
        ):
            self.prepare(selection(self.root, "someone/package", language_only=False))
        self.assertFalse(selection(self.root, "someone/package").link.exists())

    def test_an_installed_splash_package_is_refused_before_any_request(self):
        # What an earlier release installed: a link to the package's snapshot.
        chosen = selection(self.root, "someone/package", language_only=False)
        snapshot = self.cache / "models--someone--package/snapshots" / ("c" * 40)
        snapshot.mkdir(parents=True)
        (snapshot / "manifest.json").write_text(
            json.dumps({"format": {"name": "splash-packed-q4-moe"}})
        )
        chosen.link.parent.mkdir(parents=True)
        chosen.link.symlink_to(snapshot, target_is_directory=True)
        fake = FakeHub(self, self.cache)
        # The message names the Hub cache folder the package's files take.
        with self.assertRaisesRegex(
            models.ModelError,
            re.escape(
                "someone/package is a Splash package, which Splash no longer loads "
                f"(its files in {(self.cache / 'models--someone--package').resolve()} "
                "can be deleted); serve the MLX model of its family instead: "
                "splash serve --model mlx-community/Qwen3.6-35B-A3B-4bit"
            ),
        ):
            self.prepare(chosen)
        self.assertEqual((fake.requests, fake.downloads), ([], []))

    def test_only_mlx_formats_splash_loads_are_accepted(self):
        def target(quantization):
            def build(root):
                mlx_target(root, DENSE)
                config = json.loads((root / "config.json").read_text())
                del config["quantization"], config["quantization_config"]
                (root / "config.json").write_text(json.dumps(config | quantization))

            return build

        fake = fake_hub(self, self.cache)

        def unloaded(method):
            return (
                f"quantization_config quant_method {method} is no method Splash "
                "loads: it loads checkpoints of quant_method modelopt"
            )

        formats = (
            r"; MLX weights load as affine 2, 3, 4, 5, 6 or 8 bits in groups of 32, "
            "64 or 128, or as mxfp4, mxfp8 or nvfp4"
        )
        for name, quantization, refusal in (
            # A transformers quantization_config of a method the images do
            # not load is refused by its name.
            (
                "bitsandbytes",
                {
                    "quantization_config": {
                        "quant_method": "bitsandbytes",
                        "load_in_4bit": True,
                    }
                },
                unloaded("bitsandbytes"),
            ),
            (
                "hqq",
                {
                    "quantization_config": {
                        "quant_method": "hqq",
                        "nbits": 4,
                        "group_size": 64,
                    }
                },
                unloaded("hqq"),
            ),
            (
                "nvfp4-g32",
                {"quantization": {"mode": "nvfp4", "bits": 4, "group_size": 32}},
                "quantization is nvfp4 4-bit in groups of 32" + formats,
            ),
            # Model Optimizer's NVFP4 and FP8 only, its activation scales unused.
            (
                "modelopt-awq",
                {
                    "quantization_config": {
                        "quant_method": "modelopt",
                        "quant_algo": "W4A8_AWQ",
                    }
                },
                "quantization_config is W4A8_AWQ; Model Optimizer weights load as "
                "NVFP4, W4A16_NVFP4, FP8, FP8_PB_WO or MXFP8",
            ),
            (
                "mxfp4-g64",
                {"quantization": {"mode": "mxfp4", "bits": 4, "group_size": 64}},
                "quantization is mxfp4 4-bit in groups of 64" + formats,
            ),
            (
                "q7",
                {"quantization": {"bits": 7, "group_size": 64}},
                "quantization is affine 7-bit in groups of 64" + formats,
            ),
            (
                "q4-g256",
                {
                    "quantization": {
                        "bits": 4,
                        "group_size": 64,
                        "language_model.model.layers.0.mlp.down_proj": {
                            "bits": 4,
                            "group_size": 256,
                        },
                    }
                },
                "quantization language_model.model.layers.0.mlp.down_proj is "
                "affine 4-bit in groups of 256" + formats,
            ),
        ):
            with self.subTest(name=name):
                fake.publish(f"someone/{name}", "b" * 40, target(quantization))
                fake.downloads.clear()
                with self.assertRaisesRegex(models.ModelError, refusal):
                    self.prepare(selection(self.root, f"someone/{name}"))
                self.assertEqual(fake.downloads, [f"someone/{name}/config.json"])
        # MLX writes both keys, and states the mode only in newer versions; a
        # module's entry gives it its own format, affine unless it says. Model
        # Optimizer and compressed-tensors write a quantization_config alone,
        # and a checkpoint of unquantized weights neither.
        modelopt = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "ignore": ["mtp*"],
        }
        compressed_tensors = {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "strategy": "tensor_group",
                        "group_size": 16,
                        "symmetric": True,
                    },
                }
            },
            "ignore": ["re:.*mlp\\.gate$"],
        }
        for name, quantization in (
            ("modelopt", {"quantization_config": modelopt}),
            ("compressed-tensors", {"quantization_config": compressed_tensors}),
            ("bf16", {}),
        ):
            fake.publish(f"someone/{name}", "c" * 40, target(quantization))
            self.prepare(selection(self.root, f"someone/{name}"))
            assembly.verify(selection(self.root, f"someone/{name}").link)
        for name, affine in (
            ("mlx", {"bits": 4, "group_size": 64, "mode": "affine"}),
            ("older-mlx", {"bits": 4, "group_size": 64}),
            ("q8", {"bits": 8, "group_size": 64}),
            ("q3-g32", {"bits": 3, "group_size": 32, "mode": "affine"}),
            ("mxfp4", {"bits": 4, "group_size": 32, "mode": "mxfp4"}),
            ("nvfp4", {"bits": 4, "group_size": 16, "mode": "nvfp4"}),
            # MLX writes false for a module it leaves unquantized, which loads
            # as Q8_0.
            (
                "bf16-head",
                {"bits": 4, "group_size": 64, "language_model.lm_head": False},
            ),
            (
                "mixed",
                {
                    "bits": 2,
                    "group_size": 128,
                    "mode": "affine",
                    "language_model.model.layers.0.mlp.down_proj": {
                        "bits": 6,
                        "group_size": 64,
                    },
                    "language_model.model.layers.1.mlp.down_proj": {
                        "bits": 4,
                        "group_size": 32,
                        "mode": "mxfp4",
                    },
                },
            ),
        ):
            fake.publish(
                f"someone/{name}",
                "c" * 40,
                target({"quantization": affine, "quantization_config": affine}),
            )
            self.prepare(selection(self.root, f"someone/{name}"))
            assembly.verify(selection(self.root, f"someone/{name}").link)

    def test_a_target_s_weights_are_told_where_weights_auto_loads_them_otherwise(self):
        # As the engine's check of its headers planned them, against the most
        # its automatic budget lets the GPU hold of a start on this Mac
        # (MemoryPlan.hpp's hardBudgetBytes of its recommended working set):
        # said only where they take more than it as stored, naming the option
        # where auto's fit it and saying where they fit it under neither.
        gib = 2**30
        # Qwen4-35B-A3B's BF16 GGUF, as the engine plans it; Qwen3.8-27B's
        # BF16 release as its headers plan (37561816e66b).
        moe = {
            "family": MOE.name,
            "quantizable_weights": True,
            "weight_bytes": {"original": 70_684_000_000, "auto": 37_810_000_000},
        }
        dense = {
            "family": DENSE.name,
            "quantizable_weights": True,
            "weight_bytes": {"original": 54_251_257_856, "auto": 29_852_811_264},
        }
        # The budgets of a 64, 48 and 36 GB Mac: their recommended working
        # sets, 79, 76 and 75% of their memory, less a margin of 2% or 1 GiB.
        on_64, on_48, on_36 = int(49.5 * gib), int(35.5 * gib), 26 * gib
        fits_auto = (
            "Its weights take 50.5 GiB as stored (--weights original, the "
            "default) and 27.8 GiB under --weights auto, which loads its BF16 and "
            "F16 projections, experts and head as Q8_0; this Mac's GPU holds at "
            "most 49.5 GiB of a start: start it with --weights auto (Weights: "
            "Auto in the app), or as stored a MoE model's routed experts stream "
            "from the SSD and a dense model does not load."
        )
        self.assertEqual(
            upstream.weights_note(dense | {"memory_budget_bytes": on_64}), fits_auto
        )
        self.assertEqual(
            upstream.weights_note(dense | {"memory_budget_bytes": on_36}),
            "Its weights take 50.5 GiB as stored (--weights original, the "
            "default) and 27.8 GiB under --weights auto, which loads its BF16 and "
            "F16 projections, experts and head as Q8_0; this Mac's GPU holds at "
            "most 26.0 GiB of a start, less than its weights take either way: a "
            "MoE model's routed experts stream from the SSD under either, and a "
            "dense model does not load.",
        )
        self.assertEqual(
            upstream.weights_note(moe | {"memory_budget_bytes": on_36}),
            "Its weights take 65.8 GiB as stored (--weights original, the "
            "default) and 35.2 GiB under --weights auto, which loads its BF16 and "
            "F16 projections, experts and head as Q8_0; this Mac's GPU holds at "
            "most 26.0 GiB of a start, less than its weights take either way: a "
            "MoE model's routed experts stream from the SSD under either, and a "
            "dense model does not load.",
        )
        for budget in (on_64, on_48):
            self.assertIn(
                "start it with --weights auto",
                upstream.weights_note(moe | {"memory_budget_bytes": budget}),
            )
        for checked in (
            moe | {"memory_budget_bytes": 128 * gib},
            dense | {"memory_budget_bytes": 51 * gib},
            moe | {"quantizable_weights": False, "memory_budget_bytes": on_36},
            moe,
            {"family": DENSE.name, "memory_budget_bytes": on_36},
        ):
            self.assertIsNone(upstream.weights_note(checked))

    def test_a_stop_ends_the_reads_of_a_checkpoint_s_headers_at_once(self):
        # Ctrl+C, or the app's SIGINT, while the range reads of a target's
        # shard headers stall, as where the network is gone: raised at once,
        # as during a download (hub._interruptible), not once each read in
        # flight ends, which the app's SIGKILL 5 s on would cut short.
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        text = json.dumps(
            {"x": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}
        )
        header = len(text).to_bytes(8, "little") + text.encode()

        class Stalled:
            files = {f"model-{i:05d}-of-00040.safetensors" for i in range(1, 41)}

            def open(self, name, *, block_size):
                started.set()
                release.wait(10)
                return io.BytesIO(header)

        def interrupt():
            started.wait()
            _thread.interrupt_main()

        # A test run as a background job inherits SIGINT ignored, which
        # interrupt_main would not raise.
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
        signal.signal(signal.SIGINT, signal.default_int_handler)
        interrupter = threading.Thread(target=interrupt)
        interrupter.start()
        begun = time.monotonic()
        with self.assertRaises(KeyboardInterrupt):
            upstream.safetensors_headers(Stalled(), Stalled.files, self.root)
        self.assertLess(time.monotonic() - begun, 2)
        interrupter.join()

    def test_a_model_splash_cannot_serve_is_refused_before_its_vision_tower(self):
        # With vision or without, a model of another size with an MLX tower,
        # as Qwen3.5-4B is, is refused for what it is, before anything but
        # config.json is fetched.
        def tower(root, prefix):
            (root / "model.safetensors").unlink()
            shards = {
                prefix + "blocks.0.attn.qkv.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors",
            }
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": shards})
            )
            for name in set(shards.values()):
                (root / name).write_text(name)
            (root / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))

        def other_size(root):
            mlx_target(root, DENSE, changes={"hidden_size": 2560})
            tower(root, "vision_tower.")

        fake = FakeHub(self, self.cache)
        for model, build, refusal in (
            (
                "mlx-community/Qwen3.5-4B-MLX-4bit",
                other_size,
                UNSUPPORTED.format(
                    "text config hidden_size: safetensors 2560, Qwen3.8-27B 5120"
                ),
            ),
        ):
            fake.publish(model, "a" * 40, build)
            fake.downloads.clear()
            with self.subTest(model=model):
                for language_only in (False, True):
                    with self.assertRaisesRegex(models.ModelError, refusal):
                        self.prepare(
                            selection(self.root, model, language_only=language_only)
                        )
                self.assertEqual(fake.downloads, [f"{model}/config.json"])

    def test_an_engine_that_cannot_check_a_model_is_named(self):
        # install/models.py prepare, run by hand, may find no engine, or one
        # built before the check it runs, which refuses the command line as
        # it does any it does not take (EX_USAGE).
        fake_hub(self, self.cache)
        missing, stale = self.root / "missing/splash", self.root / "stale/splash"
        stale.parent.mkdir()
        stale.write_text(
            "#!/bin/sh\n"
            "echo 'error: expected the serve-native command' >&2\n"
            'echo "usage: $0 serve-native MODEL_DIRECTORY" >&2\n'
            "exit 64\n"
        )
        stale.chmod(0o755)
        for engine, packaged, refusal in (
            (
                missing,
                False,
                f"cannot run the engine {missing} (No such file or directory); "
                "rebuild it with make",
            ),
            (
                missing,
                True,
                f"cannot run the engine {missing} (No such file or directory); "
                "reinstall Splash",
            ),
            (
                stale,
                False,
                f"the engine {stale} does not know this model check; "
                "rebuild it with make",
            ),
        ):
            with self.subTest(engine=engine.parent.name, packaged=packaged):
                with (
                    mock.patch.object(paths, "BINARY", engine),
                    mock.patch.object(paths, "PACKAGED", packaged),
                    self.assertRaises(models.ModelError) as refused,
                ):
                    self.prepare(selection(self.root))
                self.assertEqual(str(refused.exception), refusal)

    def test_missing_metadata_never_falls_back_to_another_repository(self):
        required = (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
        )
        fake = FakeHub(self, self.cache)

        def without(root, missing):
            mlx_target(root, DENSE)
            (root / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))
            (root / missing).unlink()

        for missing in required:
            with self.subTest(missing=missing):
                fake.publish("user/custom", "a" * 40, lambda p: without(p, missing))
                chosen = selection(self.root, "user/custom", language_only=False)
                with self.assertRaisesRegex(
                    models.ModelError, "must come from the target repository"
                ) as refused:
                    self.prepare(chosen)
                # A text-only checkpoint lacks only the processor, which either
                # of two files holds.
                self.assertEqual(
                    "use --language-only to serve text only" in str(refused.exception),
                    missing == "preprocessor_config.json",
                )
                self.assertEqual(
                    "preprocessor_config.json or processor_config.json"
                    in str(refused.exception),
                    missing == "preprocessor_config.json",
                )
                # Without a processor, the config alone is read: its family
                # says whether it needs one (family.vision).
                self.assertEqual(
                    fake.downloads,
                    ["user/custom/config.json"]
                    if missing == "preprocessor_config.json"
                    else [],
                )
                self.assertFalse(chosen.models_root.exists())
                fake.downloads.clear()
                shutil.rmtree(fake.remote)

        # A checkpoint no family serves is refused for that, processor or not.
        def unserved(root):
            without(root, "preprocessor_config.json")
            (root / "config.json").write_text("{}")

        fake.publish("user/custom", "b" * 40, unserved)
        with self.assertRaisesRegex(models.ModelError, "no supported model"):
            self.prepare(selection(self.root, "user/custom", language_only=False))

    def test_a_draft_that_ships_its_mask_embedding_installs_it(self):
        # A release may ship its mask token's embedding beside its weights,
        # which the draft reads in place of the target's token table row.
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: mlx_target(p, DENSE))

        def release(root):
            draft_dir(root, DENSE)
            (root / upstream.DRAFT_MASK_EMBEDDING).write_bytes(b"mask")

        fake.publish(DENSE.draft_repo, DRAFT_COMMIT, release)
        chosen = selection(self.root)
        self.prepare(chosen)
        self.assertEqual(
            (chosen.link / "draft" / upstream.DRAFT_MASK_EMBEDDING).read_bytes(),
            b"mask",
        )
        self.assertIn(
            "draft/" + upstream.DRAFT_MASK_EMBEDDING,
            assembly.verify(chosen.link)["files"],
        )

    def test_source_assembly_pairs_the_draft_by_architecture(self):
        fake = FakeHub(self, self.cache)
        fake.publish(
            "someone/my-favourite-model", "a" * 40, lambda p: mlx_target(p, MOE)
        )
        fake.publish(MOE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, MOE))
        # The name says nothing about the model; the configuration does.
        chosen = selection(self.root, "someone/my-favourite-model")
        self.prepare(chosen)
        self.assertEqual(
            fake.requests,
            [
                ("someone/my-favourite-model", None),
                (MOE.draft_repo, None),
            ],
        )
        record = assembly.verify(chosen.link)
        self.assertEqual(record["family"], MOE.name)
        # The engine planned its shard's header: --weights auto loads its
        # quantized weights as the default does, and the app does not offer
        # the option.
        self.assertIs(record["quantizable_weights"], False)
        self.assertEqual(
            record["sources"],
            {
                "target": {"repo": chosen.model, "revision": "a" * 40},
                "draft": {"repo": MOE.draft_repo, "revision": DRAFT_COMMIT},
            },
        )
        self.assertEqual(record["vision_format"], "none")
        self.assertFalse((chosen.link / "manifest.json").exists())
        self.assertFalse((chosen.link / "vision").exists())
        snapshot = fake.snapshot(chosen.model, "a" * 40)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            self.assertEqual(
                (chosen.link / "tokenizer" / name).readlink(), snapshot / name
            )
        # The paths the native loaders and the tokenizer read (assembly.py),
        # and no other copy of the configuration.
        for name in ("config.json", "tokenizer/config.json"):
            self.assertEqual((chosen.link / name).readlink(), snapshot / "config.json")
        self.assertFalse((chosen.link / "target/config.json").exists())
        self.assertEqual(
            (chosen.link / "draft/model.safetensors").read_bytes(), b"draft"
        )
        (snapshot / "tokenizer.json").write_text("changed size")
        with self.assertRaises(models.ModelError):
            assembly.verify(chosen.link)

    def test_mlx_vision_links_only_the_shards_holding_the_tower(self):
        shards = {
            "vision_tower.blocks.0.attn.qkv.weight": "model-00001-of-00002.safetensors",
            "language_model.model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "language_model.lm_head.weight": "model-00002-of-00002.safetensors",
        }

        def target(root):
            mlx_target(root, DENSE)
            mlx_shards(root, DENSE, shards, "model-00002-of-00002.safetensors")
            (root / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))

        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "a" * 40, target)
        chosen = selection(self.root, language_only=False)
        self.prepare(chosen)
        self.assertEqual(assembly.verify(chosen.link)["vision_format"], "safetensors")
        self.assertFalse((chosen.link / "processor").exists())
        self.assertEqual(
            sorted(p.name for p in (chosen.link / "vision").iterdir()),
            ["model-00001-of-00002.safetensors"],
        )
        self.assertEqual(
            sorted(p.name for p in (chosen.link / "target").iterdir()),
            sorted(set(shards.values())),
        )
        # A checkpoint without the tower cannot serve images, nor can a
        # text-only conversion that keeps the processor but drops the tower's
        # configuration too: its text configuration is checked first.
        del shards["vision_tower.blocks.0.attn.qkv.weight"]
        fake.publish("someone/text-model", "b" * 40, target)

        def text_conversion(root):
            target(root)
            config = json.loads((root / "config.json").read_text())
            del config["vision_config"]
            (root / "config.json").write_text(json.dumps(config))

        fake.publish("someone/text-conversion", "c" * 40, text_conversion)
        for model in ("someone/text-model", "someone/text-conversion"):
            with (
                self.subTest(model=model),
                self.assertRaisesRegex(
                    models.ModelError, "no vision tower; use --language-only"
                ),
            ):
                self.prepare(selection(self.root, model, language_only=False))

    def test_mlx_vision_reads_the_image_processor_of_processor_config(self):
        # Newer Transformers releases save no preprocessor_config.json: the
        # image processor's configuration is an object of processor_config.json,
        # beside the video processor's.
        def target(processor):
            def build(root):
                mlx_target(root, DENSE)
                shards = {
                    "vision_tower.blocks.0.attn.qkv.weight": "model-00001-of-00002.safetensors",
                    "language_model.lm_head.weight": "model-00002-of-00002.safetensors",
                }
                mlx_shards(root, DENSE, shards, "model-00002-of-00002.safetensors")
                (root / "processor_config.json").write_text(json.dumps(processor))

            return build

        fake = fake_hub(self, self.cache)
        for model, processor, refusal in (
            (
                "someone/vision-model",
                {"image_processor": PROCESSOR, "video_processor": PROCESSOR},
                None,
            ),
            (
                "someone/video-model",
                {"video_processor": PROCESSOR},
                "processor_config.json has no image_processor; use --language-only",
            ),
            (
                "someone/other-patches",
                {"image_processor": PROCESSOR | {"patch_size": 14}},
                "unsupported vision preprocessing configuration; use --language-only",
            ),
        ):
            with self.subTest(model=model):
                fake.publish(model, "a" * 40, target(processor))
                chosen = selection(self.root, model, language_only=False)
                if refusal is None:
                    self.prepare(chosen)
                    self.assertEqual(
                        assembly.verify(chosen.link)["vision_format"], "safetensors"
                    )
                else:
                    with self.assertRaisesRegex(models.ModelError, refusal):
                        self.prepare(chosen)
                    self.assertNotIn(
                        f"{model}/model-00001-of-00002.safetensors", fake.downloads
                    )

    def test_a_tower_in_a_shard_of_its_own_is_not_the_targets(self):
        # OptiQ keeps the tower in a subdirectory shard: the target links the
        # text shards alone, and only serving images needs the tower's shard.
        shards = {
            "vision_tower.blocks.0.attn.qkv.weight": "optiq/optiq_vision.safetensors",
            "language_model.model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "language_model.lm_head.weight": "model-00002-of-00002.safetensors",
        }

        def target(root):
            mlx_target(root, DENSE)
            mlx_shards(root, DENSE, shards, "model-00002-of-00002.safetensors")
            (root / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))

        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "a" * 40, target)
        chosen = selection(self.root)
        self.prepare(chosen)
        self.assertEqual(
            sorted(p.name for p in (chosen.link / "target").iterdir()),
            ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
        )
        self.assertNotIn(f"{MODEL}/optiq/optiq_vision.safetensors", fake.downloads)

        # A tower's shard the engine cannot read, or one the index names but
        # the release never published, refuses the vision alone.
        def unpublished(root):
            target(root)
            tower = {
                "vision_tower.blocks.0.attn.qkv.weight": "model-vision.safetensors"
            }
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": shards | tower})
            )

        fake.publish("someone/no-tower-shard", "b" * 40, unpublished)
        for model, shard in (
            (MODEL, "optiq/optiq_vision.safetensors"),
            ("someone/no-tower-shard", "model-vision.safetensors"),
        ):
            with (
                self.subTest(model=model),
                self.assertRaisesRegex(
                    models.VisionError,
                    f"missing or unsupported shards: {shard}; use --language-only",
                ),
            ):
                self.prepare(selection(self.root, model, language_only=False))
        self.assertNotIn(
            "someone/no-tower-shard/model-00001-of-00002.safetensors", fake.downloads
        )

    def test_a_quantized_tower_is_refused_as_such_before_any_download(self):
        # The engine binds the tower from its shards' headers as every start
        # binds it (check_vision). ukisai/Swift-1.5-4bit-MLX keeps its tower
        # under MLX-LM's names, visual.*, its modules quantized, in a shard of
        # its own; an MLX-VLM conversion may quantize one under
        # vision_tower.*, and Model Optimizer under model.visual.*, as a
        # fine-grained FP8 checkpoint with its block scales' inverses. Each is
        # refused as quantized, naming its first quantized module's scales,
        # not as missing, before any download, and serving text leaves the
        # tower's shard out. The fixtures' files are headers alone, which the
        # engine's check of the downloaded files would refuse.
        def headers_checked(target, paths, scratch, *, headers=False):
            if headers:
                CHECK_VISION(target, paths, scratch, headers=True)

        self.enterContext(mock.patch.object(upstream, "check_vision", headers_checked))

        def indexed(prefix, scales):
            tower = qwen_tower(DENSE, prefix, scales)
            shards = dict.fromkeys(tower, "model-00002-of-00002.safetensors")

            def build(root):
                mlx_target(root, DENSE)
                mlx_shards(
                    root, DENSE, shards, "model-00001-of-00002.safetensors", tower
                )
                (root / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))

            return build

        def single(root):
            mlx_target(root, DENSE)
            tensors = safetensors_tensors(DENSE) | qwen_tower(
                DENSE, "visual.", ".scales"
            )
            fixture_files.write_safetensors_header(root / "model.safetensors", tensors)
            (root / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))

        fake = fake_hub(self, self.cache)
        for model, build, tensor, shard in (
            (
                "someone/mlx-lm",
                indexed("visual.", ".scales"),
                "visual.blocks.0.attn.qkv.scales",
                "model-00002-of-00002.safetensors",
            ),
            (
                "someone/mlx-vlm",
                indexed("vision_tower.", ".scales"),
                "vision_tower.blocks.0.attn.qkv.scales",
                "model-00002-of-00002.safetensors",
            ),
            (
                "someone/model-optimizer",
                indexed("model.visual.", ".weight_scale"),
                "model.visual.blocks.0.attn.qkv.weight_scale",
                "model-00002-of-00002.safetensors",
            ),
            (
                "someone/fine-grained-fp8",
                indexed("model.visual.", ".weight_scale_inv"),
                "model.visual.blocks.0.attn.qkv.weight_scale_inv",
                "model-00002-of-00002.safetensors",
            ),
            (
                "someone/single",
                single,
                "visual.blocks.0.attn.qkv.scales",
                "model.safetensors",
            ),
        ):
            with self.subTest(model=model):
                fake.publish(model, "a" * 40, build)
                with self.assertRaisesRegex(
                    models.VisionError,
                    f"^its vision tower: the vision tower is quantized "
                    f"\\({re.escape(tensor)} in {re.escape(shard)}\\); preparation "
                    "needs BF16, F16 or F32 vision weights; use --language-only "
                    "to serve text only$",
                ):
                    self.prepare(selection(self.root, model, language_only=False))
                weights = [d for d in fake.downloads if d.endswith(".safetensors")]
                self.assertFalse([d for d in weights if d.startswith(model)])
        chosen = selection(self.root, "someone/mlx-lm", language_only=True)
        self.prepare(chosen)
        self.assertEqual(
            sorted(p.name for p in (chosen.link / "target").iterdir()),
            ["model-00001-of-00002.safetensors"],
        )
        self.assertNotIn(
            "someone/mlx-lm/model-00002-of-00002.safetensors", fake.downloads
        )
        # Unquantized, a tower under visual.* binds from its headers
        # (VisionLoader.cpp), and its shard is linked as the tower's.
        fake.publish("someone/mlx-lm-bf16", "a" * 40, indexed("visual.", None))
        chosen = selection(self.root, "someone/mlx-lm-bf16", language_only=False)
        self.prepare(chosen)
        self.assertEqual(
            sorted(p.name for p in (chosen.link / "vision").iterdir()),
            ["model-00002-of-00002.safetensors"],
        )

    def test_a_tower_s_adapter_and_projection_are_the_tower_s_shards(self):
        # Muse Glimmer's checkpoints keep beside their tower
        # (model.vision_tower.*) its adapter and its projection into the text
        # model (model.vision_adapter.*, model.vision_projection.weight), which
        # the engine names a tower's too (vision_prefixes). Its Model Optimizer
        # checkpoint (meta-models/Muse-Glimmer-1.5-30B-NVFP4, revision
        # 10be8b0) keeps them in its fifth shard alone, which serving text
        # leaves out; its release (meta-models/Muse-Glimmer-1.5-30B, revision
        # 4bc2b40) keeps them in its twelfth beside text tensors, which the
        # target keeps. Each shard as its index lists it, by some of its names.
        config = CONFIGS / DENSE.name.lower() / "config.json"
        checked = upstream._model_check("mlx-affine", "none", config, None, None)
        tower = tuple(checked["vision_prefixes"])
        nvfp4 = "model-0000{}-of-00005.safetensors".format
        release = "model-000{:02}-of-00012.safetensors".format
        for weights, target, towers in (
            (
                {
                    "lm_head.weight": nvfp4(1),
                    "lm_head.weight_scale_2": nvfp4(1),
                    "model.language_model.layers.10.mlp.up_proj.weight": nvfp4(2),
                    "model.language_model.layers.29.mlp.up_proj.weight": nvfp4(3),
                    "model.language_model.norm.weight": nvfp4(4),
                    "model.vision_adapter.fc1.weight": nvfp4(5),
                    "model.vision_adapter.fc2.weight": nvfp4(5),
                    "model.vision_projection.weight": nvfp4(5),
                    "model.vision_tower.ln_post.weight": nvfp4(5),
                },
                {nvfp4(n) for n in range(1, 5)},
                {nvfp4(5)},
            ),
            (
                {
                    "lm_head.weight": release(1),
                    "model.language_model.embed_tokens.weight": release(2),
                    "model.language_model.layers.51.mlp.up_proj.weight": release(12),
                    "model.vision_adapter.fc1.weight": release(12),
                    "model.vision_projection.weight": release(12),
                    "model.vision_tower.ln_post.weight": release(12),
                },
                {release(n) for n in (1, 2, 12)},
                {release(12)},
            ),
        ):
            with self.subTest(shards=len(target | towers)):
                index = self.root / "model.safetensors.index.json"
                index.write_text(json.dumps({"weight_map": weights}))
                files = frozenset(weights.values()) | {index.name}
                located = {index.name: index}
                repo = hub.Repository("meta-models/muse", None, files, located)
                self.assertEqual(upstream._weight_files(repo, exclude=tower), target)
                self.assertEqual(upstream._weight_files(repo, tower), towers)

    def test_a_shard_name_read_as_a_glob_is_never_downloaded(self):
        def target(root):
            mlx_target(root, DENSE)
            (root / "model.safetensors").unlink()
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"lm_head.weight": "model-*.safetensors"}})
            )
            (root / "model-*.safetensors").write_text("{}")

        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "a" * 40, target)
        with self.assertRaisesRegex(models.ModelError, "unsupported file name"):
            self.prepare(selection(self.root))
        self.assertNotIn(f"{MODEL}/model-*.safetensors", fake.downloads)

    def test_a_single_checkpoint_file_is_searched_for_the_tower_by_header(self):
        def checkpoint(tower):
            def build(root):
                mlx_target(root, DENSE)
                tensors = safetensors_tensors(DENSE)
                if tower:
                    tensors["vision_tower.patch_embed.weight"] = ("BF16", [1])
                fixture_files.write_safetensors_header(
                    root / "model.safetensors", tensors
                )
                (root / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))

            return build

        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "b" * 40, checkpoint(True))
        chosen = selection(self.root, language_only=False)
        self.prepare(chosen)
        self.assertEqual(
            sorted(p.name for p in (chosen.link / "vision").iterdir()),
            ["model.safetensors"],
        )
        fake.publish("someone/text", "c" * 40, checkpoint(False))
        with self.assertRaisesRegex(models.ModelError, "no vision tower"):
            self.prepare(selection(self.root, "someone/text", language_only=False))
        # Its header was read by range requests, not a download.
        self.assertNotIn("someone/text/model.safetensors", fake.downloads)
        self.assertIn("someone/text/model.safetensors", fake.range_reads)

    def test_packed_text_checkpoint_plans_all_layers_from_headers(self):
        # Derive shapes from the released architecture, without allocating weights.
        root = self.root / "packed"
        root.mkdir()
        family = families.named("Muse-Glimmer-1.5-30B")
        (root / "config.json").write_text(json.dumps(family_config(family)))
        for file in ("tokenizer.json", "tokenizer_config.json"):
            (root / file).write_text("{}")
        pack = {"format": "glimmer-ternary-v1", "modality": "text", "layers": 52}
        manifest = root / "pack.json"
        manifest.write_text(json.dumps(pack))
        shards = {"embedding": {}, "head": {}, "scales": {}}
        scales = shards["scales"]
        for name, (dtype, shape) in safetensors_tensors(family).items():
            prefix = "model.language_model.layers."
            if name.startswith(prefix):
                index, key = name.removeprefix(prefix).split(".", 1)
                layer = shards.setdefault(f"layer-{int(index):02}", {})
                if len(shape) == 1:
                    scales[f"{index}.{key}"] = (dtype, shape)
                    continue
                m, k = shape
                scales[f"{index}.{key}.d"] = ("F16", [k])
                if key.endswith(("k_proj.weight", "v_proj.weight")):
                    layer[key + ".q"] = ("U8", [m, k // 2])
                    scales[f"{index}.{key}.s"] = ("F16", [m, k // 64])
                else:
                    layer[key + ".q"] = ("U8", [(m * k + 4) // 5])
                    layer[key + ".g"] = ("U8", [m, k // 64])
                    layer[key + ".r"] = ("F16", [m, 1])
                    scales[f"{index}.{key}.s"] = ("U8", [m, k // 128])
            elif len(shape) == 1:
                shards["head"][name] = (dtype, shape)
            else:
                m, k = shape
                bits = 4 if name == "lm_head.weight" else 3
                table = shards["head" if bits == 4 else "embedding"]
                table[name + ".q"] = ("U8", [m, k * bits // 8])
                table[name + ".s"] = ("F16", [m, k // 64])
                table[name + ".d"] = ("F16", [k])
        for name, tensors in shards.items():
            fixture_files.write_safetensors_header(root / f"{name}.st", tensors)
        repo = hub.Repository.local_directory(root)
        target = upstream.inspect_target(repo, None, False, self.root)
        self.assertEqual(target.vision_format, "none")
        self.assertEqual(len(list(target.headers.glob("*.st"))), 55)
        self.assertEqual(target.files["target/pack.json"], "pack.json")
        self.assertEqual(target.files["target/layer-51.st"], "layer-51.st")
        # Version two explicitly lists each value matrix kept at eight bits.
        pack.update(
            format="glimmer-ternary-v2", protected=[[20, "self_attn.v_proj.weight"]]
        )
        manifest.write_text(json.dumps(pack))
        with self.assertRaisesRegex(models.ModelError, "protected projection"):
            upstream.inspect_target(repo, None, False, self.root)
        layer = shards["layer-20"]
        layer["self_attn.v_proj.weight.q"] = ("I8", [256, 6656])
        fixture_files.write_safetensors_header(root / "layer-20.st", layer)
        upstream.inspect_target(repo, None, False, self.root)
        scales["0.self_attn.q_proj.weight.d"] = ("F16", [1])
        fixture_files.write_safetensors_header(root / "scales.st", scales)
        with self.assertRaisesRegex(models.ModelError, "q_proj.weight.d"):
            upstream.inspect_target(repo, None, False, self.root)
        manifest.write_text(json.dumps(dict(pack, format="glimmer-ternary-v3")))
        with self.assertRaisesRegex(models.ModelError, "unsupported packed checkpoint"):
            upstream.inspect_target(repo, None, False, self.root)

    def test_a_text_only_familys_mlx_target_installs_without_language_only(self):
        # Flint has no vision tower (family.vision): its MLX repository holds
        # no processor, and installs to serve text as its GGUF does, without
        # --language-only.
        fake_hub(self, self.cache, target=FLINT)
        chosen = selection(self.root, language_only=False)
        self.prepare(chosen)
        record = json.loads((chosen.link / "model.json").read_text())
        self.assertEqual(
            (record["family"], record["target_format"], record["vision_format"]),
            ("Flint", "mlx-affine", "none"),
        )
        self.assertFalse((chosen.link / "vision").exists())

    def test_an_mlx_target_takes_its_tokenizer_from_tokenizer_compat(self):
        # Qwen4's release, and the checkpoints made of it such as
        # RadixArk/Qwen4-35B-A3B-NVFP4, keep the tiktoken tokenizer at their
        # root and a transformers one, whole, in tokenizer-compat/: with no
        # tokenizer.json at the root, every tokenizer file comes from there,
        # the root's tokenizer_config.json too, and the tiktoken files stay
        # behind.
        fake = FakeHub(self, self.cache)

        def release(root):
            mlx_target(root, DENSE)
            compat = root / "tokenizer-compat"
            compat.mkdir()
            for name in ("tokenizer.json", "tokenizer_config.json"):
                (root / name).rename(compat / name)
            (compat / "chat_template.jinja").write_text("{{ messages }}")
            (root / "tokenizer_config.json").write_text('{"auto_map": {}}')
            (root / "tiktoken.model").write_text("tiktoken")

        fake.publish(MODEL, "a" * 40, release)
        fake.publish(DENSE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, DENSE))
        chosen = selection(self.root)
        self.prepare(chosen)
        snapshot = fake.snapshot(MODEL, "a" * 40)
        self.assertEqual(
            {p.name: p.readlink() for p in (chosen.link / "tokenizer").iterdir()},
            {
                "config.json": snapshot / "config.json",
                "tokenizer.json": snapshot / "tokenizer-compat/tokenizer.json",
                "tokenizer_config.json": snapshot
                / "tokenizer-compat/tokenizer_config.json",
                "chat_template.jinja": snapshot
                / "tokenizer-compat/chat_template.jinja",
            },
        )
        self.assertNotIn(f"{MODEL}/tiktoken.model", fake.downloads)
        self.assertNotIn(f"{MODEL}/tokenizer_config.json", fake.downloads)

    def test_an_mlx_target_with_only_a_tiktoken_tokenizer_takes_its_releases(self):
        # A checkpoint of Qwen4's release may keep only its tiktoken tokenizer,
        # leaving out tokenizer-compat/ (dsif2012/Qwen4-35B-A3B-Uncensored-
        # oQ4e-mtp): its family's release serves its tokenizer, every file of
        # the release's tokenizer-compat/, once each file of its tiktoken
        # tokenizer is the release's, checked before any of its draft's
        # downloads. The record names the release as a third source, whose
        # snapshot the installation pins.
        borrowing(self)
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: tiktoken_target(p, DENSE))
        fake.publish(DENSE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, DENSE))
        fake.publish(RELEASE.repo, RELEASE.revision, tokenizer_release)
        chosen = selection(self.root)
        self.prepare(chosen)
        release = fake.snapshot(RELEASE.repo, RELEASE.revision)
        tokenizer = {
            "config.json": fake.snapshot(MODEL, "a" * 40) / "config.json",
            "tokenizer.json": release / "tokenizer-compat/tokenizer.json",
            "tokenizer_config.json": release / "tokenizer-compat/tokenizer_config.json",
            "chat_template.jinja": release / "tokenizer-compat/chat_template.jinja",
        }
        self.assertEqual(
            {p.name: p.readlink() for p in (chosen.link / "tokenizer").iterdir()},
            tokenizer,
        )
        record = assembly.verify(chosen.link)
        self.assertEqual(record["sources"]["tokenizer"], RELEASE.identity())
        self.assertIn((release, RELEASE.repo), assembly.pins(record))
        self.assertIn((RELEASE.repo, RELEASE.revision), fake.requests)
        self.assertNotIn(f"{RELEASE.repo}/tiktoken.model", fake.downloads)
        drafts = [d for d in fake.downloads if d.startswith(DENSE.draft_repo)]
        checked = [f"{MODEL}/{n}" for n in TIKTOKEN_FILES] + [
            f"{RELEASE.repo}/tokenizer-compat/tokenizer.json"
        ]
        self.assertLess(
            max(fake.downloads.index(d) for d in checked),
            min(fake.downloads.index(d) for d in drafts),
        )
        self.assertLess(
            fake.requests.index((RELEASE.repo, RELEASE.revision)),
            fake.requests.index((DENSE.draft_repo, None)),
        )
        # A start asks the Hub for the target and its draft alone: the
        # release's commit never moves.
        fake.requests.clear(), fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft_repo, None)])
        self.assertIn("is already installed", output)
        # Assembled again for a moved draft, it links the release's files from
        # their snapshot, without the Hub or the check made again.
        fake.publish(DENSE.draft_repo, "e" * 40, lambda p: draft_dir(p, DENSE))
        fake.requests.clear(), fake.downloads.clear()
        self.prepare(chosen)
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft_repo, None)])
        self.assertTrue(all(d.startswith(DENSE.draft_repo) for d in fake.downloads))
        self.assertEqual(
            {p.name: p.readlink() for p in (chosen.link / "tokenizer").iterdir()},
            tokenizer,
        )

    def test_a_tiktoken_target_takes_the_tokenizer_its_family_names_now(self):
        # A release whose family names another commit of its tokenizer
        # assembles the installed commit again, from its snapshot, with that
        # commit's tokenizer files, its own tiktoken tokenizer checked again
        # against it.
        borrowing(self)
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: tiktoken_target(p, DENSE))
        fake.publish(DENSE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, DENSE))
        fake.publish(RELEASE.repo, RELEASE.revision, tokenizer_release)
        chosen = selection(self.root)
        self.prepare(chosen)
        moved = dataclasses.replace(RELEASE, revision="d" * 40)
        fake.publish(RELEASE.repo, moved.revision, tokenizer_release)
        borrowing(self, release=moved)
        fake.requests.clear(), fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertIn(
            f"Updating {MODEL}: its tokenizer is now {RELEASE.repo}@dddddddddddd's.",
            output,
        )
        self.assertEqual(
            fake.requests,
            [(MODEL, None), (DENSE.draft_repo, None), (RELEASE.repo, moved.revision)],
        )
        self.assertTrue(all(d.startswith(RELEASE.repo) for d in fake.downloads))
        record = assembly.verify(chosen.link)
        self.assertEqual(record["sources"]["tokenizer"], moved.identity())
        release = fake.snapshot(RELEASE.repo, moved.revision)
        self.assertEqual(
            (chosen.link / "tokenizer/tokenizer.json").readlink(),
            release / "tokenizer-compat/tokenizer.json",
        )
        self.assertIn((release, RELEASE.repo), assembly.pins(record))

    def test_a_tiktoken_tokenizer_other_than_its_releases_is_refused(self):
        # Another vocabulary, another configuration of the same added tokens
        # (one that splits text otherwise, or names a chat template), or
        # other remote code that renders a chat, is not the release's
        # tokenizer, nor is one missing a file of it: refused before the
        # release or the draft is asked for.
        borrowing(self)
        fake = FakeHub(self, self.cache)
        fake.publish(DENSE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, DENSE))
        fake.publish(RELEASE.repo, RELEASE.revision, tokenizer_release)
        config = json.loads(TIKTOKEN_FILES["tokenizer_config.json"])
        for name, files, refusal in (
            (
                "someone/vocabulary",
                {"tiktoken.model": b"other"},
                "someone/vocabulary's tiktoken.model is not someone/release's",
            ),
            (
                "someone/split",
                {
                    "tokenizer_config.json": json.dumps(
                        config | {"pretokenize_regex": "\\s+"}
                    ).encode()
                },
                "someone/split's tokenizer_config.json is not someone/release's",
            ),
            (
                "someone/template",
                {
                    "tokenizer_config.json": json.dumps(
                        config | {"chat_template": "{{ other }}"}
                    ).encode(),
                    "encoding_release.py": b"# renders another chat",
                },
                "someone/template's encoding_release.py, tokenizer_config.json are "
                "not someone/release's",
            ),
            (
                "someone/no-encoding",
                {"encoding_release.py": None},
                "someone/no-encoding holds no encoding_release.py of "
                "someone/release's tiktoken tokenizer",
            ),
        ):
            with self.subTest(name=name):
                fake.publish(
                    name, "a" * 40, lambda p, f=files: tiktoken_target(p, DENSE, f)
                )
                with self.assertRaisesRegex(
                    models.ModelError,
                    f"{refusal}.*; Splash does not load a tiktoken tokenizer",
                ):
                    self.prepare(selection(self.root, name))
        self.assertNotIn((RELEASE.repo, RELEASE.revision), fake.requests)
        self.assertNotIn((DENSE.draft_repo, None), fake.requests)
        self.assertFalse([d for d in fake.downloads if d.startswith(DENSE.draft_repo)])

    def test_a_tiktoken_target_keeps_its_own_chat_template(self):
        # A chat template the checkpoint keeps beside its tiktoken tokenizer
        # renders its chats, the release's tokenizer files the rest; one that
        # is not the release's is said.
        borrowing(self)
        fake = FakeHub(self, self.cache)
        fake.publish(DENSE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, DENSE))
        fake.publish(RELEASE.repo, RELEASE.revision, tokenizer_release)
        for name, template, said in (
            ("someone/own-template", b"{{ own }}", True),
            ("someone/same-template", RELEASE_TEMPLATE.encode(), False),
        ):
            with self.subTest(name=name):
                files = {"chat_template.jinja": template}
                fake.publish(
                    name, "a" * 40, lambda p, f=files: tiktoken_target(p, DENSE, f)
                )
                chosen = selection(self.root, name)
                output, _ = self.prepare(chosen)
                link = chosen.link / "tokenizer"
                self.assertEqual(
                    (link / "chat_template.jinja").readlink(),
                    fake.snapshot(name, "a" * 40) / "chat_template.jinja",
                )
                self.assertEqual(
                    (link / "tokenizer.json").readlink(),
                    fake.snapshot(RELEASE.repo, RELEASE.revision)
                    / "tokenizer-compat/tokenizer.json",
                )
                message = (
                    f"{name} renders chats with its own chat_template.jinja, not "
                    "someone/release's."
                )
                (self.assertIn if said else self.assertNotIn)(message, output)

    def test_a_tiktoken_tokenizer_of_a_family_without_a_release_is_refused(self):
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: tiktoken_target(p, DENSE))
        fake.publish(DENSE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, DENSE))
        with self.assertRaisesRegex(
            models.ModelError,
            f"target repository {MODEL} holds only a tiktoken tokenizer "
            r"\(tiktoken.model\), which Splash does not load, and no "
            "tokenizer.json at its root or in tokenizer-compat/",
        ):
            self.prepare(selection(self.root))

    def test_qwen4s_tokenizer_release_is_its_own(self):
        # The release Qwen4-35B-A3B's checkpoints take a tokenizer from is
        # Qwen's, at a commit, whose tiktoken.model has this SHA-256.
        self.assertEqual(
            QWEN4.tokenizer_release,
            families.TokenizerRelease(
                "Qwen/Qwen4-35B-A3B",
                "c93e56b88723044caa5fb44d752795e41f7a0cc8",
                (
                    (
                        "tiktoken.model",
                        "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
                    ),
                    (
                        "tokenizer_config.json",
                        "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
                    ),
                    (
                        "tokenization_qwen4.py",
                        "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
                    ),
                    (
                        "encoding_qwen4.py",
                        "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
                    ),
                ),
            ),
        )
        others = [f for f in families.FAMILIES if f is not QWEN4]
        self.assertTrue(all(f.tokenizer_release is None for f in others))

    def test_a_cached_file_is_read_from_the_cache(self):
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: mlx_target(p, DENSE))
        repo = hub.Repository.resolve(MODEL)
        repo.download({"config.json"})
        with repo.open("config.json") as stream:
            self.assertEqual(json.load(stream)["quantization"]["bits"], 4)
        with repo.open("tokenizer.json") as stream:
            self.assertEqual(stream.read(), b"{}")
        self.assertEqual(fake.range_reads, [f"{MODEL}/tokenizer.json"])

    def test_unchanged_commits_start_with_a_request_each_and_no_download(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        fake.requests.clear(), fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft_repo, None)])
        self.assertEqual(fake.downloads, [])
        self.assertIn("is already installed", output)

    def test_moved_commit_is_installed_and_published_atomically(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        output, _ = self.prepare(chosen)
        # config.json downloaded first, for the inspection.
        self.assertIn("Fetching 3 file(s), 0.00 GB, from " + MODEL, output)
        old = chosen.link.resolve()
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        fake.requests.clear(), fake.downloads.clear()
        rename = assembly.os.rename

        def publish(stage, destination):
            # The old assembly stays in use until the new one is complete.
            self.assertEqual(chosen.link.resolve(), old)
            rename(stage, destination)

        with mock.patch.object(assembly.os, "rename", side_effect=publish):
            output, _ = self.prepare(chosen)
        self.assertIn(f"{MODEL} moved from {'a' * 12} to {'b' * 12}.", output)
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["target"]["revision"], "b" * 40
        )
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft_repo, None)])
        self.assertNotIn(f"{DENSE.draft_repo}/model.safetensors", fake.downloads)
        self.assertEqual(pins(self.cache), sorted(["b" * 40, DRAFT_COMMIT]))

    def test_publishing_removes_what_no_installation_uses(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        first = chosen.link.resolve()
        # A server holds the assembly it serves.
        _, server = assembly.hold(chosen.link)
        self.addCleanup(server.close)
        # Staging an interrupted installation left behind.
        stale = [
            chosen.models_root / ".resolved/.loading-x",
            chosen.models_root / ".metadata/.loading-y",
            chosen.models_root / "mlx-community/.prepare-Qwen3.8-27B-4bit-z",
            chosen.models_root / ".selections/.prepare-w",
        ]
        for path in stale:
            path.mkdir(parents=True)
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(chosen)
        second = chosen.link.resolve()
        self.assertEqual(
            sorted(p.name for p in (chosen.models_root / ".resolved").iterdir()),
            sorted([first.name, second.name]),
        )
        self.assertFalse(any(path.exists() for path in stale))
        # Released by its server and linked by no selection, it goes next.
        server.close()
        fake.publish(MODEL, "c" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(chosen)
        self.assertEqual(
            [p.name for p in (chosen.models_root / ".resolved").iterdir()],
            [chosen.link.resolve().name],
        )
        assembly.verify(chosen.link)

    def test_collection_removes_only_the_directories_installations_write(self):
        # Finder leaves a .DS_Store in each folder it shows.
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        first = chosen.link.resolve()
        others = [
            chosen.models_root / ".resolved/.DS_Store",
            chosen.models_root / ".metadata/.DS_Store",
        ]
        for path in others:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"\0\0\0\1Bud1")
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        _, warnings = self.prepare(chosen)
        self.assertEqual(warnings, "")
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["target"]["revision"], "b" * 40
        )
        self.assertFalse(first.exists())
        self.assertTrue(all(path.is_file() for path in others))

    def test_what_collection_cannot_remove_leaves_the_update_published(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        # An assembly nothing uses, with a folder this account cannot write.
        locked = chosen.models_root / ".resolved" / ("0" * 64) / "locked"
        locked.mkdir(parents=True)
        (locked / "file").write_bytes(b"")
        locked.chmod(0o555)
        self.addCleanup(locked.chmod, 0o755)
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        _, warnings = self.prepare(chosen)
        self.assertRegex(
            warnings,
            "^Warning: could not remove what no installation uses: .*"
            + re.escape(str(locked)),
        )
        self.assertNotIn("keeping the installed", warnings)
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["target"]["revision"], "b" * 40
        )

    def test_unreachable_hub_starts_the_installed_assembly(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        for failure in (
            httpx.ConnectError("[Errno 8] nodename nor servname provided"),
            httpx.ConnectTimeout(""),
            http_error(500),
            http_error(401),
            http_error(403),
            http_error(404),
        ):
            with self.subTest(failure=failure):
                fake.failure = failure
                fake.requests.clear()
                output, _ = self.prepare(chosen)
                reason = hub.reason(failure)
                self.assertNotIn("\n", reason)
                self.assertIn(
                    f"Could not reach the Hub ({reason}); "
                    f"using the installed {MODEL}@{'a' * 12}.\n",
                    output,
                )
                self.assertIn("is already installed", output)
                # A Hub that did not answer for the target is not asked for the
                # draft.
                self.assertEqual(fake.requests, [(MODEL, None)])

    def test_unreachable_hub_without_an_installation_is_the_error(self):
        """Classed as the Hub's failure is, which the app words: no such
        repository, which the Hub answers with 401 when anonymous, or no
        connection; a revision the repository lacks is named by the
        message."""
        fake = fake_hub(self, self.cache)
        missing = RepositoryNotFoundError(
            "401 Client Error. Repository Not Found", response=http_error(401).response
        )
        offline = httpx.ConnectError("[Errno 8] nodename nor servname provided")
        for failure, kind in (
            (missing_repository(), "not_found"),
            (missing, "not_found"),
            (missing_revision(), None),
            (offline, "offline"),
        ):
            fake.failure = failure
            reason = re.escape(hub.reason(failure))
            with self.subTest(failure=failure):
                with self.assertRaisesRegex(
                    models.ModelError,
                    f"cannot resolve someone/other: {reason}; neither this "
                    "installation nor the Hub cache records a commit for the "
                    "default branch",
                ) as raised:
                    self.prepare(selection(self.root, "someone/other"))
                self.assertEqual(raised.exception.kind, kind)

    def test_a_draft_the_cache_lacks_fails_as_the_hub_did_for_the_target(self):
        """Offline, a target the Hub cache holds as `hf download` leaves it
        installs without the Hub; the draft the cache lacks fails classed as
        the target's request did, with no request of its own."""
        fake = fake_hub(self, self.cache)
        cached_snapshot(self.cache, MODEL, "a" * 40, lambda p: mlx_target(p, DENSE))
        refs = self.cache / hub.folder_name(MODEL) / "refs"
        refs.mkdir()
        (refs / "main").write_text("a" * 40)
        fake.failure = httpx.ConnectError("[Errno 8] nodename nor servname provided")
        reason = re.escape(hub.reason(fake.failure))
        with self.assertRaisesRegex(
            models.ModelError,
            f"cannot resolve {DENSE.draft_repo}: {reason}; neither this "
            "installation nor the Hub cache records a commit for the default branch",
        ) as raised:
            self.prepare(selection(self.root))
        self.assertEqual(raised.exception.kind, "offline")
        self.assertEqual(fake.requests, [(MODEL, None)])

    def test_commit_and_offline_selections_make_no_request(self):
        fake = fake_hub(self, self.cache)
        pinned = selection(self.root, revision="a" * 40)
        self.prepare(pinned)
        self.prepare(selection(self.root))
        fake.requests.clear(), fake.downloads.clear()
        output, _ = self.prepare(pinned)
        self.assertIn("is already installed", output)
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            output, _ = self.prepare(selection(self.root))
        self.assertIn("is already installed", output)
        self.assertEqual((fake.requests, fake.downloads), ([], []))

    def test_a_family_this_release_renamed_is_assembled_again_without_a_request(self):
        # An installation of a family this release names otherwise is
        # assembled again from the snapshots it links, as the family the
        # engine finds; the Hub, which did not list the commit, is not asked
        # for the draft either.
        fake = fake_hub(self, self.cache)
        pinned = selection(self.root, revision="a" * 40)
        build = assembly.build

        def renamed(models_root, record, files, **options):
            return build(
                models_root, record | {"family": "Qwen3.7-27B"}, files, **options
            )

        with mock.patch.object(assembly, "build", renamed):
            self.prepare(pinned)
        installed = assembly.verify(pinned.link)
        fake.requests.clear(), fake.downloads.clear()
        output, _ = self.prepare(pinned)
        self.assertIn(
            f"Updating {MODEL}: no supported family is named Qwen3.7-27B.", output
        )
        record = assembly.verify(pinned.link)
        self.assertEqual(record["family"], DENSE.name)
        self.assertEqual(record["sources"], installed["sources"])
        self.assertEqual((fake.requests, fake.downloads), ([], []))

    def test_an_offline_start_of_an_installed_model_imports_no_hub_client(self):
        # As the launcher runs it for every start: the installer finds the
        # model installed without httpx or the Hub's API, which only a
        # request needs.
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        script = (
            "import json, runpy, sys\n"
            "try:\n"
            "    runpy.run_path('install/models.py', run_name='__main__')\n"
            "except SystemExit as end:\n"
            "    print(json.dumps({'code': end.code, 'modules': sorted(sys.modules)}))\n"
        )
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                "--models",
                str(self.root / "models"),
                "--model",
                MODEL,
                "--language-only",
                "prepare",
            ],
            cwd=Path(upstream.__file__).resolve().parents[1],
            env={
                "HOME": str(self.root),
                "HF_HUB_OFFLINE": "1",
                "HF_HUB_CACHE": str(self.cache),
            },
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertIn("is already installed", result.stdout, result.stderr)
        ended = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(ended["code"], 0, result.stderr)
        self.assertNotIn("httpx", ended["modules"])
        self.assertNotIn("huggingface_hub.hf_api", ended["modules"])

    def test_new_commit_rejected_before_download_keeps_the_installed_one(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        installed = chosen.link.resolve()
        fake.publish(
            MODEL, "b" * 40, lambda p: mlx_target(p, DENSE, changes={"head_dim": 128})
        )
        _, warnings = self.prepare(chosen)
        self.assertIn(
            f"Warning: keeping the installed {MODEL}@{'a' * 12}; cannot install "
            f"{MODEL}@{'b' * 40}: no supported model has this architecture (text "
            "config head_dim: safetensors 128, Qwen3.8-27B 256); supported: Qwen3.8-27B, "
            "Qwen3.6-35B-A3B, Qwen3.5-122B-A10B (Ornith-1.5-122B), Qwen3.8-Flash-Next",
            warnings,
        )
        self.assertEqual(chosen.link.resolve(), installed)

    def test_new_commit_whose_download_fails_keeps_the_installed_one(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        installed = chosen.link.resolve()
        fake.publish(MODEL, "c" * 40, lambda p: mlx_target(p, DENSE))
        fake.download_failure = httpx.ReadTimeout("timed out")
        _, warnings = self.prepare(chosen)
        self.assertIn(
            f"cannot install {MODEL}@{'c' * 40}: cannot install {MODEL}: timed out",
            warnings,
        )
        self.assertEqual(chosen.link.resolve(), installed)
        self.assertEqual(pins(self.cache), sorted(["a" * 40, DRAFT_COMMIT]))
        # Nothing installed: the rejection is the error.
        with self.assertRaisesRegex(models.ModelError, "timed out"):
            self.prepare(selection(self.root, revision="c" * 40))

    def test_json_past_the_reader_s_bounds_is_refused_as_unreadable(self):
        """An integer of more digits than Python's JSON reader converts, or
        arrays nested deeper than it recurses, cannot be read, as a syntax
        error cannot: a new commit whose shard index holds one keeps the
        installed commit, and a single checkpoint's header is no header.
        Python 3.14 recurses as deep as its stack holds, which a build of it
        takes past 100,000 arrays: a million is past its default stack."""
        unreadable = ("1" * 5000, "[" * 1_000_000 + "]" * 1_000_000)
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        installed = chosen.link.resolve()
        for commit, value in zip(("b" * 40, "c" * 40), unreadable):
            fake.publish(
                MODEL,
                commit,
                lambda p, value=value: (
                    mlx_target(p, DENSE) / "model.safetensors.index.json"
                ).write_text(f'{{"weight_map": {value}}}'),
            )
            _, warnings = self.prepare(chosen)
            self.assertIn(
                f"keeping the installed {MODEL}@{'a' * 12}; cannot install "
                f"{MODEL}@{commit}: could not read ",
                warnings,
            )
            self.assertEqual(chosen.link.resolve(), installed)
        path = self.root / "model.safetensors"
        repo = hub.Repository.local_files("local", {path.name: path})
        for value in unreadable:
            header = f'{{"w": {value}}}'.encode()
            path.write_bytes(len(header).to_bytes(8, "little") + header)
            with self.assertRaisesRegex(models.ModelError, "invalid safetensors"):
                upstream._safetensors_tensors(repo, path.name)

    def test_a_moved_draft_reassembles_the_installed_target(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        fake.publish(DENSE.draft_repo, "e" * 40, lambda p: draft_dir(p, DENSE))
        fake.requests.clear(), fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertIn(
            f"{DENSE.draft_repo} moved from {DRAFT_COMMIT[:12]} to {'e' * 12}", output
        )
        self.assertEqual(
            assembly.verify(chosen.link)["sources"],
            {
                "target": {"repo": MODEL, "revision": "a" * 40},
                "draft": {"repo": DENSE.draft_repo, "revision": "e" * 40},
            },
        )
        # Only the new draft is fetched; the target is not downloaded again.
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft_repo, None)])
        self.assertTrue(
            all(name.startswith(DENSE.draft_repo + "/") for name in fake.downloads)
        )
        self.assertEqual(pins(self.cache), sorted(["a" * 40, "e" * 40]))

    def test_a_draft_revision_pins_the_draft_as_a_revision_pins_the_target(self):
        # A 40-hex --draft-revision installs that commit beside the draft's
        # default branch, and holds it while the branch moves and the
        # target's follows its own: the draft is asked for no more.
        fake = fake_hub(self, self.cache)
        fake.publish(
            DENSE.draft_repo, "e" * 40, lambda p: draft_dir(p, DENSE), branch="preview"
        )
        chosen = selection(self.root, draft_revision="e" * 40)
        self.prepare(chosen)
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft_repo, "e" * 40)])
        fake.publish(DENSE.draft_repo, "f" * 40, lambda p: draft_dir(p, DENSE))
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        fake.requests.clear(), fake.downloads.clear()
        self.prepare(chosen)
        self.assertEqual(fake.requests, [(MODEL, None)])
        self.assertEqual(
            assembly.verify(chosen.link)["sources"],
            {
                "target": {"repo": MODEL, "revision": "b" * 40},
                "draft": {"repo": DENSE.draft_repo, "revision": "e" * 40},
            },
        )

    def test_a_draft_revision_may_name_a_commit_of_a_former_draft(self):
        """1.7.8's --draft-revision of Qwen4-35B-A3B named a commit of
        RadixArk's draft, the family's then: a commit incoai's lacks is
        looked for in RadixArk's, without the Hub from the cache, and an
        installation that records it is asked for no draft again, as one
        pinned to a commit of the family's own."""
        fake = FakeHub(self, self.cache)
        repo, own, former = (
            "someone/Qwen4-35B-A3B-GGUF",
            QWEN4.draft_repo,
            RADIXARK_DRAFT,
        )
        fake.publish(repo, "a" * 40, qwen4_gguf)
        fake.publish(own, DRAFT_COMMIT, lambda p: draft_dir(p, QWEN4))
        fake.publish(former, "b" * 40, lambda p: draft_dir(p, QWEN4))
        cached_main(self.cache, repo, "a" * 40, qwen4_gguf)
        cached_main(self.cache, former, "b" * 40, lambda p: draft_dir(p, QWEN4))
        offline = selection(self.root, repo + ":Q2_0", draft_revision="b" * 40)
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.prepare(offline)
        self.assertEqual((fake.requests, fake.downloads), ([], []))
        online = selection(
            self.root, repo + ":Q2_0", language_only=False, draft_revision="b" * 40
        )
        self.prepare(online)
        self.assertEqual(
            fake.requests, [(repo, None), (own, "b" * 40), (former, "b" * 40)]
        )
        for chosen in (offline, online):
            self.assertEqual(
                assembly.verify(chosen.link)["sources"]["draft"],
                {"repo": former, "revision": "b" * 40},
            )
        fake.requests.clear()
        output, _ = self.prepare(offline)
        self.assertEqual(fake.requests, [(repo, None)])
        self.assertNotIn("Could not reach the Hub", output)
        # A commit that neither holds is refused as one the family's lacks.
        with self.assertRaisesRegex(
            models.ModelError, f"cannot resolve {own}: .*Revision Not Found"
        ):
            self.prepare(selection(self.root, repo + ":Q2_0", draft_revision="c" * 40))

    def test_a_draft_revision_names_a_branch_of_a_chosen_draft_repository(self):
        # A branch is followed as the target's is, in --draft-model's
        # repository as in the family's.
        fake = fake_hub(self, self.cache)
        repository = "someone/other-draft"
        fake.publish(repository, "c" * 40, lambda p: draft_dir(p, DENSE), branch="v2")
        chosen = selection(self.root, draft_model=repository, draft_revision="v2")
        self.prepare(chosen)
        self.assertEqual(fake.requests, [(MODEL, None), (repository, "v2")])
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["draft"],
            {"repo": repository, "revision": "c" * 40},
        )

    def test_an_installation_of_another_draft_repository_moves_to_the_familys(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        other = dataclasses.replace(DENSE, draft_repo="someone/other-draft")
        fake.publish(other.draft_repo, "c" * 40, lambda p: draft_dir(p, DENSE))
        with mock.patch.object(families, "FAMILIES", (other, MOE)):
            self.prepare(chosen)
        # Another installation pins the same draft.
        hub.pin(
            fake.snapshot(other.draft_repo, "c" * 40),
            other.draft_repo,
            chosen.models_root / "someone/other",
        )
        fake.requests.clear()
        output, _ = self.prepare(chosen)
        self.assertIn(
            f"its draft is now {DENSE.draft_repo}@{DRAFT_COMMIT[:12]}", output
        )
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["draft"],
            {"repo": DENSE.draft_repo, "revision": DRAFT_COMMIT},
        )
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft_repo, None)])
        # Its pin of the repository it no longer links is retired too; the
        # other installation's pin stays.
        self.assertEqual(pins(self.cache), sorted(["a" * 40, "c" * 40, DRAFT_COMMIT]))

    def test_a_draft_the_hub_cannot_resolve_keeps_the_installed_one(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        # The draft's main names a commit the Hub cannot serve.
        fake.branches[DENSE.draft_repo, "main"] = "f" * 40
        fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertIn("Could not reach the Hub (404 Client Error", output)
        self.assertIn(
            f"using the installed draft {DENSE.draft_repo}@{DRAFT_COMMIT[:12]}.", output
        )
        self.assertIn("is already installed", output)
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["draft"]["revision"],
            DRAFT_COMMIT,
        )
        self.assertEqual(fake.downloads, [])

    def move_target_and_draft(self, build_draft, failing_revision=None):
        """Install MODEL, then start with MODEL moved to b*40 and DENSE's draft
        repository moved to e*40, built by build_draft; fetches of
        failing_revision fail. The warnings of that start."""
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        fake.publish(DENSE.draft_repo, "e" * 40, build_draft)
        fetch = fake.fetch

        def fetch_or_fail(repo_id, name, revision, cache=None):
            if revision == failing_revision:
                raise OSError(errno.ECONNRESET, "connection reset by peer")
            return fetch(repo_id, name, revision, cache)

        with mock.patch.object(fake, "fetch", side_effect=fetch_or_fail):
            _, warnings = self.prepare(chosen)
        # The new target is installed with the installed draft.
        self.assertEqual(
            assembly.verify(chosen.link)["sources"],
            {
                "target": {"repo": MODEL, "revision": "b" * 40},
                "draft": {"repo": DENSE.draft_repo, "revision": DRAFT_COMMIT},
            },
        )
        self.assertEqual(pins(self.cache), sorted(["b" * 40, DRAFT_COMMIT]))
        return warnings

    def test_a_new_draft_whose_download_fails_keeps_the_installed_draft(self):
        warnings = self.move_target_and_draft(
            lambda p: draft_dir(p, DENSE), failing_revision="e" * 40
        )
        self.assertIn(
            f"Warning: cannot use the {DENSE.name} draft {DENSE.draft_repo}@"
            f"{'e' * 12}; keeping the installed one: cannot fetch the {DENSE.name} "
            f"draft: [Errno {errno.ECONNRESET}] connection reset by peer",
            warnings,
        )

    def test_a_new_draft_without_weights_keeps_the_installed_draft(self):
        def incomplete(root):
            draft_dir(root, DENSE)
            (root / "model.safetensors").unlink()

        warnings = self.move_target_and_draft(incomplete)
        self.assertIn(
            f"Warning: cannot use the {DENSE.name} draft {DENSE.draft_repo}@"
            f"{'e' * 12}; keeping the installed one: {DENSE.draft_repo} does not "
            f"contain a DFlash2 checkpoint for {DENSE.name}",
            warnings,
        )

    def test_a_new_draft_of_another_architecture_keeps_the_installed_draft(self):
        warnings = self.move_target_and_draft(
            lambda p: draft_dir(p, DENSE, **{"dflash_config.block_size": 4})
        )
        self.assertIn(
            f"Warning: cannot use the {DENSE.name} draft {DENSE.draft_repo}@"
            f"{'e' * 12}; keeping the installed one: {DENSE.draft_repo}'s draft "
            f"configuration is incompatible with {DENSE.name}: draft config "
            "dflash_config block_size is less than the 8 rows a cycle drafts",
            warnings,
        )

    def test_a_draft_the_engine_refuses_is_never_downloaded(self):
        # JSON's true equals 1, the first layer this draft reads, in Python;
        # the engine takes no boolean for a number.
        layers = [True, 6, 11, 16, 22, 27, 32, 37]
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: mlx_target(p, MOE))
        fake.publish(
            MOE.draft_repo,
            DRAFT_COMMIT,
            lambda p: draft_dir(p, MOE, **{"dflash_config.target_layer_ids": layers}),
        )
        with self.assertRaisesRegex(
            models.ModelError,
            f"draft configuration is incompatible with {MOE.name}: draft config "
            "target_layer_ids 0 must be a number",
        ):
            self.prepare(selection(self.root))
        self.assertEqual(
            fake.downloads, [f"{MODEL}/config.json", f"{MOE.draft_repo}/config.json"]
        )

    def test_a_moved_hub_cache_starts_the_installation_it_links(self):
        # HF_HUB_CACHE may name another folder than the one an installation
        # was built from; its links still name its files there.
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        pinned = selection(self.root, revision="a" * 40)
        self.prepare(chosen)
        self.prepare(pinned)
        installed = pins(self.cache)
        moved = self.root / "moved"
        moved.mkdir()
        fake.requests.clear(), fake.downloads.clear()
        for name, start, requests in (
            (
                "the Hub answers",
                lambda: self.prepare(chosen),
                [(MODEL, None), (DENSE.draft_repo, None)],
            ),
            ("a commit revision", lambda: self.prepare(pinned), []),
            ("offline", lambda: self.prepare(chosen), []),
        ):
            with (
                self.subTest(start=name),
                mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(moved)),
                mock.patch(
                    "huggingface_hub.constants.HF_HUB_OFFLINE", name == "offline"
                ),
            ):
                output, _ = start()
                self.assertIn("is already installed", output)
                self.assertEqual(fake.requests, requests)
                self.assertEqual(fake.downloads, [])
                fake.requests.clear()
        self.assertEqual(pins(self.cache), installed)
        self.assertEqual(list(moved.iterdir()), [])

    def test_a_moved_hub_cache_and_an_unreachable_hub_start_the_installation(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        installed = pins(self.cache)
        moved = self.root / "moved"
        moved.mkdir()
        fake.failure = httpx.ConnectError("[Errno 8] nodename nor servname provided")
        fake.downloads.clear()
        with mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(moved)):
            output, _ = self.prepare(chosen)
        self.assertIn(
            f"Could not reach the Hub ({hub.reason(fake.failure)}); "
            f"using the installed {MODEL}@{'a' * 12}.\n",
            output,
        )
        self.assertIn("is already installed", output)
        self.assertEqual(fake.downloads, [])
        self.assertEqual(pins(self.cache), installed)
        self.assertEqual(list(moved.iterdir()), [])

    def test_a_moved_hub_cache_updates_the_installation_from_its_links(self):
        # An update assembles the installed target again from the snapshot
        # the installation links, wherever HF_HUB_CACHE points now.
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        moved = self.root / "moved"
        moved.mkdir()
        fake.publish(DENSE.draft_repo, "e" * 40, lambda p: draft_dir(p, DENSE))
        fake.downloads.clear()
        with mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(moved)):
            output, warnings = self.prepare(chosen)
        self.assertIn(
            f"{DENSE.draft_repo} moved from {DRAFT_COMMIT[:12]} to {'e' * 12}", output
        )
        self.assertEqual(warnings, "")
        record = assembly.verify(chosen.link)
        self.assertEqual(record["sources"]["draft"]["revision"], "e" * 40)
        self.assertEqual(
            record["files"]["config.json"]["path"],
            str(fake.snapshot(MODEL, "a" * 40) / "config.json"),
        )
        # Only the new draft is fetched.
        self.assertTrue(
            all(name.startswith(DENSE.draft_repo + "/") for name in fake.downloads)
        )
        self.assertEqual(list(moved.iterdir()), [])

    def test_a_moved_hub_cache_keeps_the_installed_draft_from_its_links(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        moved = self.root / "moved"
        moved.mkdir()
        fake.publish(DENSE.draft_repo, "e" * 40, lambda p: draft_dir(p, DENSE))
        fake.download_failure = OSError(errno.ECONNRESET, "connection reset by peer")
        with mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(moved)):
            _, warnings = self.prepare(chosen)
        self.assertEqual(
            warnings,
            f"Warning: cannot use the {DENSE.name} draft {DENSE.draft_repo}@"
            f"{'e' * 12}; keeping the installed one: cannot fetch the {DENSE.name} "
            f"draft: [Errno {errno.ECONNRESET}] connection reset by peer\n",
        )
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["draft"]["revision"], DRAFT_COMMIT
        )
        self.assertEqual(list(moved.iterdir()), [])

    def test_an_incompatible_draft_is_an_error_not_a_crash(self):
        fake_hub(self, self.cache)
        local = draft_dir(self.root / "draft", DENSE, hidden_size=2048)
        with self.assertRaisesRegex(
            models.ModelError,
            "draft configuration is incompatible with Qwen3.8-27B: draft config "
            "hidden_size mismatch: checkpoint 2048, runtime 5120",
        ):
            self.prepare(selection(self.root, draft_model=str(local)))

    def test_hub_snapshots_are_pinned_and_old_pins_retired(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        for commit in ("a" * 40, "b" * 40):
            fake.publish(MODEL, commit, lambda p: mlx_target(p, DENSE))
            self.prepare(chosen)
            refs = sorted(
                (
                    self.cache / "models--mlx-community--Qwen3.8-27B-4bit/refs/splash"
                ).glob("*/*")
            )
            self.assertEqual([ref.name for ref in refs], [commit])
            draft_refs = sorted(
                (self.cache / hub.folder_name(DENSE.draft_repo) / "refs/splash").glob(
                    "*/*"
                )
            )
            self.assertEqual([ref.name for ref in draft_refs], [DRAFT_COMMIT])
        self.assertEqual(refs[0].parent.name, draft_refs[0].parent.name)
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["target"]["revision"], "b" * 40
        )

    @staticmethod
    def remove(chosen):
        """upstream.remove's bytes freed, its output kept quiet."""
        with contextlib.redirect_stdout(io.StringIO()):
            return upstream.remove(chosen)

    def run_installer(self, *arguments, language_only=True):
        """models.main's status, JSON events and warnings, for arguments after
        the models root and MODEL, text only unless language_only is
        False."""
        argv = ["--models", str(self.root / "models"), "--model", MODEL]
        if language_only:
            argv.append("--language-only")
        with (
            mock.patch.object(hub, "json_progress", False),
            mock.patch("huggingface_hub.utils.disable_progress_bars"),
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()) as warnings,
        ):
            status = models.main([*argv, *arguments])
        events = [
            json.loads(line)
            for line in output.getvalue().splitlines()
            if line.startswith("{")
        ]
        return status, events, warnings.getvalue()

    def test_remove_frees_the_files_only_its_installation_used(self):
        # Two models of one family share its draft: removing one leaves the
        # other and the draft whole, freeing its own files and folder; the
        # last one takes the draft with it.
        fake = fake_hub(self, self.cache)
        other = "mlx-community/Qwen3.8-27B-8bit"
        fake.publish(other, "c" * 40, lambda p: mlx_target(p, DENSE))
        first, second = selection(self.root), selection(self.root, other)
        self.prepare(first)
        self.prepare(second)
        target = self.cache / hub.folder_name(MODEL)
        size = blob_bytes(self.cache, MODEL)
        self.assertEqual(self.remove(first), size)
        self.assertFalse(first.link.is_symlink() or target.exists())
        verified = assembly.verify(second.link)
        self.assertEqual(verified["sources"]["target"]["repo"], other)
        self.assertEqual(pins(self.cache), sorted(["c" * 40, DRAFT_COMMIT]))
        size = blob_bytes(self.cache)
        self.assertEqual(self.remove(second), size)
        self.assertEqual(pins(self.cache), [])
        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertEqual(list((self.root / "models" / ".resolved").glob("*")), [])
        with self.assertRaisesRegex(models.ModelError, "is not installed"):
            self.remove(first)

    def test_remove_keeps_the_files_its_installation_never_linked(self):
        # The snapshot holds a file another tool downloaded, or an install
        # of another file under way, and the repository a blob no snapshot
        # names and a download's partial file: none was the model's, so all
        # stay, with the folders holding them; the model's own files go.
        fake = fake_hub(self, self.cache)
        fake.publish(
            MODEL,
            "a" * 40,
            lambda p: (mlx_target(p, DENSE) / "README.md").write_text("notes"),
        )
        chosen = selection(self.root)
        self.prepare(chosen)
        size = blob_bytes(self.cache)
        snapshot = fake.snapshot(MODEL, "a" * 40)
        readme = Path(fake.hf_hub_download(MODEL, "README.md", revision="a" * 40))
        blobs = self.cache / hub.folder_name(MODEL) / "blobs"
        orphan, partial = blobs / ("e" * 40), blobs / f"{'f' * 64}.0123abcd.incomplete"
        orphan.write_bytes(b"orphan")
        partial.write_bytes(b"partial")
        self.assertEqual(self.remove(chosen), size)
        self.assertEqual(listing(snapshot), ["README.md"])
        self.assertEqual(readme.read_text(), "notes")
        self.assertEqual(
            sorted(blob.name for blob in blobs.iterdir()),
            sorted([readme.resolve().name, orphan.name, partial.name]),
        )

    def test_an_update_leaves_the_files_it_shares_to_the_delete(self):
        # A commit that changed only its README shares every blob with the
        # one installed: the update removes the old snapshot's files and
        # keeps the blobs, which the new one names, and a Delete then frees
        # them all.
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        size = blob_bytes(self.cache, MODEL)
        fake.publish(
            MODEL,
            "b" * 40,
            lambda p: (mlx_target(p, DENSE) / "README.md").write_text("notes"),
        )
        self.prepare(chosen)
        self.assertFalse(fake.snapshot(MODEL, "a" * 40).exists())
        self.assertEqual(blob_bytes(self.cache, MODEL), size)
        size = blob_bytes(self.cache)
        self.assertEqual(self.remove(chosen), size)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_remove_keeps_what_a_server_or_another_models_root_holds(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        # A server holds it: refused, and left whole.
        _, held = assembly.hold(chosen.link)
        with self.assertRaisesRegex(models.ModelError, "is being served"):
            self.remove(chosen)
        held.close()
        assembly.verify(chosen.link)
        # An installation of another models root pins its snapshot, of which
        # this account keeps no record, as of one an earlier release pinned
        # for: its files stay; the draft's, which nothing else pins, go.
        snapshot = next((self.cache / hub.folder_name(MODEL) / "snapshots").iterdir())
        elsewhere = hub.pinned(snapshot, self.root / "elsewhere" / "models" / MODEL)
        elsewhere.parent.mkdir(parents=True)
        elsewhere.write_text(snapshot.name)
        draft = self.cache / hub.folder_name(DENSE.draft_repo)
        size = blob_bytes(self.cache, DENSE.draft_repo)
        self.assertEqual(self.remove(chosen), size)
        self.assertTrue(any(snapshot.iterdir()))
        self.assertFalse(draft.exists())

    def test_an_assembly_a_server_holds_keeps_its_snapshots_pinned(self):
        # Two models roots install commit a. A server of the first serves it
        # while a start there installs b: the assembly it holds keeps a's
        # snapshots pinned, so the second root's update to b leaves their
        # files, as pruning the cache does; once its server stops, the
        # assembly goes with its pins.
        fake = fake_hub(self, self.cache)
        first, second = selection(self.root / "A"), selection(self.root / "B")
        self.prepare(first)
        self.prepare(second)
        _, server = assembly.hold(first.link)
        self.addCleanup(server.close)
        held = first.link.resolve()
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(first)
        self.prepare(second)
        assembly.verify(held)
        self.assertEqual(
            pins(self.cache), sorted(["a" * 40, *["b" * 40] * 2, *[DRAFT_COMMIT] * 3])
        )
        server.close()
        self.remove(first)
        self.assertFalse(fake.snapshot(MODEL, "a" * 40).exists())
        self.assertEqual(pins(self.cache), sorted(["b" * 40, DRAFT_COMMIT]))

    def test_a_removal_beside_a_held_assembly_frees_what_it_alone_linked(self):
        # A GGUF repository's two variants at one commit: an update replaces
        # one while a server holds it, which keeps the commit pinned in its
        # own name, and meanwhile the other's removal frees its own file of
        # the commit's snapshot. The pins in the held assembly's name are its
        # models root's, not another root's, which would keep the snapshot
        # whole.
        fake = FakeHub(self, self.cache)
        fake.publish("owner/model", "a" * 40, gguf_variants)
        fake.publish(MOE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, MOE))
        served = selection(self.root, "owner/model:Q4_K_M")
        other = selection(self.root, "owner/model:Q8_0")
        self.prepare(served)
        self.prepare(other)
        _, server = assembly.hold(served.link)
        self.addCleanup(server.close)
        held = served.link.resolve()
        fake.publish("owner/model", "b" * 40, gguf_variants)
        self.prepare(served)
        self.remove(other)
        earlier = fake.snapshot("owner/model", "a" * 40)
        self.assertTrue(hub.pinned(earlier, held).is_file())
        self.assertEqual(listing(earlier), ["model-Q4_K_M.gguf"])
        assembly.verify(held)

    def test_the_pins_of_a_models_root_that_went_keep_nothing(self):
        # A source checkout installed the model, then the app from the cache.
        # While the checkout is there, or on a volume that is not mounted
        # now, another volume mounted in its place, its pins keep the files
        # the app's removal would free; once it is gone from its volume, the
        # removal frees them, and the checkout's pins go too.
        fake_hub(self, self.cache)
        checkout = selection(self.root / "checkout")
        app = selection(self.root / "app")
        self.prepare(checkout)
        self.prepare(app)
        size = blob_bytes(self.cache)
        self.assertEqual(self.remove(app), 0)
        record = pin_owners(self.cache) / hub.pin_owner(checkout.link)
        written = json.loads(record.read_text())
        (self.root / "checkout").rename(self.root / "unmounted")
        another = "00000000-0000-0000-0000-000000000000"
        record.write_text(json.dumps(written | {"volume": another}))
        self.prepare(app)
        self.assertEqual(self.remove(app), 0)
        record.write_text(json.dumps(written))
        self.prepare(app)
        self.assertEqual(self.remove(app), size)
        self.assertEqual(pins(self.cache), [])
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_an_update_frees_a_commit_only_a_models_root_that_went_pins(self):
        fake = fake_hub(self, self.cache)
        checkout = selection(self.root / "checkout")
        app = selection(self.root / "app")
        self.prepare(checkout)
        self.prepare(app)
        shutil.rmtree(self.root / "checkout")
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(app)
        self.assertFalse(fake.snapshot(MODEL, "a" * 40).exists())
        self.assertEqual(pins(self.cache), sorted(["b" * 40, DRAFT_COMMIT]))

    def test_a_removal_keeps_what_an_installation_being_published_pins(self):
        # An installation of another models root pins its snapshots before
        # it publishes its link, and records whose the pins are once the link
        # is there, the record of its link removed earlier gone before the
        # pins: a removal meanwhile keeps the files it is about to link.
        fake_hub(self, self.cache)
        app = selection(self.root / "app")
        checkout = selection(self.root / "checkout")
        self.prepare(checkout)
        self.remove(checkout)
        self.prepare(app)
        link_selection, freed = models.link_selection, []

        def removal_first(link, published):
            freed.append(self.remove(app))
            link_selection(link, published)

        with mock.patch.object(models, "link_selection", removal_first):
            self.prepare(checkout)
        self.assertEqual(freed, [0])
        assembly.verify(checkout.link, full=True)

    def test_a_models_root_that_cannot_be_looked_at_keeps_every_file(self):
        # The app cannot look into the checkout's folder, as where macOS
        # keeps it out: the checkout's pin of the target keeps that snapshot,
        # and the draft's, which the checkout links without a pin, stays too,
        # as nothing shows the checkout does not link it. The app's removal
        # frees nothing, without a warning; once the checkout can be looked
        # at, its own removal frees the files of both.
        fake = fake_hub(self, self.cache)
        checkout = selection(self.root / "checkout")
        app = selection(self.root / "app")
        self.prepare(checkout)
        self.prepare(app)
        draft = fake.snapshot(DENSE.draft_repo, DRAFT_COMMIT)
        hub.pinned(draft, checkout.link).unlink()
        size = blob_bytes(self.cache)
        (self.root / "checkout").chmod(0)
        self.addCleanup((self.root / "checkout").chmod, 0o755)
        with contextlib.redirect_stderr(io.StringIO()) as warnings:
            self.assertEqual(self.remove(app), 0)
        self.assertEqual(warnings.getvalue(), "")
        (self.root / "checkout").chmod(0o755)
        assembly.verify(checkout.link, full=True)
        self.assertEqual(self.remove(checkout), size)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_a_removal_keeps_what_another_models_root_links_without_a_pin(self):
        # The app installed the model with a release whose pins are lost, or
        # links its files as local files, which nothing pins: only the record
        # of its links (hub.record_owner) names its models root. A checkout
        # installs the same model and removes it, then installs it again and
        # updates it to another commit: neither frees a file the app links.
        fake = fake_hub(self, self.cache)
        app = selection(self.root / "app")
        checkout = selection(self.root / "checkout")
        self.prepare(app)
        for ref in self.cache.glob("*/refs/splash/*/*"):
            hub.unpin(ref)
        self.prepare(checkout)
        self.assertEqual(self.remove(checkout), 0)
        assembly.verify(app.link, full=True)
        self.prepare(checkout)
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(checkout)
        assembly.verify(app.link, full=True)

    def test_a_removal_keeps_what_the_app_links_without_a_pin_or_a_record(self):
        # The app's models root, beside the records of whose each pin is,
        # holds an installation an earlier release made that left neither a
        # pin nor a record: a checkout's removal of the same model keeps its
        # files all the same.
        fake_hub(self, self.cache)
        app = selection(self.root)
        checkout = selection(self.root / "checkout")
        self.prepare(app)
        apps = pin_owners(self.cache).parent / "models"
        self.assertTrue(os.path.samefile(app.models_root, apps))
        for ref in self.cache.glob("*/refs/splash/*/*"):
            hub.unpin(ref)
        shutil.rmtree(pin_owners(self.cache))
        self.prepare(checkout)
        self.assertEqual(self.remove(checkout), 0)
        assembly.verify(app.link, full=True)

    def test_a_models_root_under_folders_named_like_a_hub_cache_keeps_its_files(self):
        # A standalone component's record of whose its pin is names a folder
        # in a Hub snapshot and no models root (hub.known_models_roots): a
        # path through a repository's folder, `snapshots` and a commit, in
        # that order. A models root under folders only named like some of
        # those is a models root as any other: a removal elsewhere keeps the
        # files it links without a pin.
        commit = "c" * 40
        for case, folders in enumerate(
            (
                ("snapshots", commit),
                ("models--owner--repo", commit),
                ("models--owner--repo", "snapshots", "main"),
                ("owner--repo", "snapshots", commit),
                ("models--owner", "snapshots", commit),
            )
        ):
            with self.subTest(folders=folders):
                root = self.root / str(case)
                cache = root / "hub"
                fake_hub(self, cache)
                named = selection(root.joinpath(*folders))
                checkout = selection(root / "checkout")
                self.prepare(named)
                for ref in cache.glob("*/refs/splash/*/*"):
                    hub.unpin(ref)
                self.prepare(checkout)
                self.assertEqual(self.remove(checkout), 0)
                assembly.verify(named.link, full=True)

    def test_another_spelling_of_a_selection_pins_as_its_link_does(self):
        """A case-insensitive volume (APFS) finds a selection link by its
        model's ID in any case, and the models root by any case of its path:
        a start or a removal by another spelling pins and unpins as the
        link's own name does, never as another models root's installation."""
        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "d" * 40, vision_target)
        chosen = selection(self.root, language_only=False)
        other = selection(
            self.root.with_name(self.root.name.upper()),
            MODEL.lower(),
            language_only=False,
        )
        self.prepare(chosen)
        if not other.link.is_symlink():
            self.skipTest("the file system tells these spellings apart")
        # What a removal frees by the link's own spelling throughout: the
        # files the installation links.
        freed = self.remove(chosen)
        self.prepare(chosen)
        # A start by the other spelling, which the installed commit serves
        # without the Hub, then a removal by the link's own.
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.prepare(other)
        self.assertEqual(self.remove(chosen), freed)
        # A removal by the other spelling.
        self.prepare(chosen)
        self.assertEqual(self.remove(other), freed)
        # An update by the other spelling, which the Hub answers too: its
        # link keeps the name the volume lists, which a rename over it does
        # not change, then a removal by that name.
        self.prepare(chosen)
        fake.publish(other.repo_id, "e" * 40, vision_target)
        self.prepare(other)
        self.assertEqual(self.remove(chosen), freed)
        self.assertEqual(pins(self.cache), [])

    def test_a_models_root_s_pins_by_its_given_spelling_stay_its_own(self):
        """An earlier release named the pins of a models root given in a case
        its folders do not list by that spelling: a removal through it frees
        what the installation links, as by the root's own spelling."""
        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "d" * 40, vision_target)
        chosen = selection(self.root, language_only=False)
        self.prepare(chosen)
        freed = self.remove(chosen)
        given = selection(
            self.root.with_name(self.root.name.upper()), language_only=False
        )
        self.prepare(given)
        if not chosen.link.is_symlink():
            self.skipTest("the file system tells these spellings apart")
        owner = hub.pin_owner(given.link)
        earlier = hashlib.sha256(
            os.fsencode(given.link.parent.resolve() / given.link.name)
        ).hexdigest()
        self.assertNotEqual(owner, earlier)

        def named_as_earlier():
            for folder in self.cache.glob(f"*/refs/splash/{owner}"):
                folder.rename(folder.with_name(earlier))

        named_as_earlier()
        self.assertEqual(self.remove(given), freed)
        self.assertEqual(pins(self.cache), [])
        # An update through it retires the pins of the commit before as its
        # own, and they keep its files no longer.
        self.prepare(given)
        named_as_earlier()
        fake.publish(MODEL, "e" * 40, vision_target)
        self.prepare(given)
        model = "models--" + MODEL.replace("/", "--")
        self.assertEqual(list(self.cache.glob(f"{model}/refs/splash/*/{'d' * 40}")), [])
        self.assertEqual(list(fake.snapshot(MODEL, "d" * 40).glob("*.safetensors")), [])

    def test_removing_a_model_takes_its_other_selections(self):
        # A start with Text only has a selection of its own, which the app's
        # list does not show: its weights would stay with nothing to delete
        # them. A selection named with its options goes alone.
        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "d" * 40, vision_target)
        plain = selection(self.root, language_only=False)
        text_only = selection(self.root)
        self.prepare(plain)
        self.prepare(text_only)
        self.remove(text_only)
        self.assertTrue(plain.link.is_symlink())
        self.assertFalse(text_only.link.is_symlink())
        self.prepare(text_only)
        self.assertGreater(self.remove(plain), 0)
        self.assertFalse(plain.link.is_symlink() or text_only.link.is_symlink())
        snapshot = fake.snapshot(MODEL, "d" * 40)
        self.assertEqual(list(snapshot.glob("*.safetensors")), [])

    def test_removing_a_model_is_refused_while_a_server_holds_any_selection(self):
        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "d" * 40, vision_target)
        plain = selection(self.root, language_only=False)
        text_only = selection(self.root)
        self.prepare(plain)
        self.prepare(text_only)
        _, server = assembly.hold(text_only.link)
        self.addCleanup(server.close)
        with self.assertRaisesRegex(models.ModelError, "is being served"):
            self.remove(plain)
        self.assertTrue(plain.link.is_symlink() and text_only.link.is_symlink())

    def test_an_update_frees_the_earlier_commits_files_only_it_fetched(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        earlier = fake.snapshot(MODEL, "a" * 40)
        self.assertTrue(earlier.exists())
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(chosen)
        self.assertFalse(earlier.exists())

    def test_an_update_leaves_whole_a_snapshot_another_tool_added_to(self):
        # A file no assembly links says another tool downloaded this commit
        # too, and nobody asked for its files to go, as a deletion does.
        fake = fake_hub(self, self.cache)
        fake.publish(
            MODEL,
            "a" * 40,
            lambda p: (mlx_target(p, DENSE) / "README.md").write_text("notes"),
        )
        chosen = selection(self.root)
        self.prepare(chosen)
        fake.hf_hub_download(MODEL, "README.md", revision="a" * 40)
        earlier = fake.snapshot(MODEL, "a" * 40)
        files = sorted(p.name for p in earlier.iterdir())
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(chosen)
        self.assertEqual(sorted(p.name for p in earlier.iterdir()), files)

    def test_an_update_a_server_defers_leaves_a_shared_snapshot_whole(self):
        # The assemblies updates replaced while servers held them go at the
        # next collection, here the removal of a GGUF repository's :Q8_0, as
        # the updates would have left them: whole where another tool
        # downloaded into their snapshot, and gone where nothing else uses
        # it, as :Q4_K_M of the removal's own commit. The removal's own
        # files go first; left, they would pass for another tool's download.
        fake = fake_hub(self, self.cache)
        fake.publish(
            MODEL,
            "a" * 40,
            lambda p: (mlx_target(p, DENSE) / "README.md").write_text("notes"),
        )
        fake.publish("owner/model", "a" * 40, gguf_variants)
        chosen = selection(self.root)
        served = selection(self.root, "owner/model:Q4_K_M")
        other = selection(self.root, "owner/model:Q8_0")
        for each in (chosen, served, other):
            self.prepare(each)
        fake.hf_hub_download(MODEL, "README.md", revision="a" * 40)
        earlier = fake.snapshot(MODEL, "a" * 40)
        files = listing(earlier)
        servers = [assembly.hold(each.link)[1] for each in (chosen, served)]
        for server in servers:
            self.addCleanup(server.close)
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        fake.publish("owner/model", "b" * 40, gguf_variants)
        self.prepare(chosen)
        self.prepare(served)
        for server in servers:
            server.close()
        self.remove(other)
        self.assertEqual(
            sorted((chosen.models_root / ".resolved").iterdir()),
            sorted([chosen.link.resolve(), served.link.resolve()]),
        )
        self.assertEqual(listing(earlier), files)
        self.assertFalse(fake.snapshot("owner/model", "a" * 40).exists())

    def test_a_commit_removed_leaves_no_reference_to_it(self):
        # The Hub's cache scan refuses a repository with a reference to a
        # missing commit, which would hide the commit that stays.
        fake = fake_hub(self, self.cache)
        fake.publish(
            MODEL,
            "a" * 40,
            lambda p: (mlx_target(p, DENSE) / "README.md").write_text("notes"),
        )
        chosen = selection(self.root)
        self.prepare(chosen)
        fake.hf_hub_download(MODEL, "README.md", revision="a" * 40)
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(chosen)
        main = self.cache / hub.folder_name(MODEL) / "refs" / "main"
        main.parent.mkdir(parents=True, exist_ok=True)
        main.write_text("b" * 40)
        self.remove(chosen)
        self.assertFalse(main.exists())
        self.assertTrue(fake.snapshot(MODEL, "a" * 40).exists())

    def test_a_repository_folder_keeps_what_the_hub_did_not_put_there(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        folder = self.cache / hub.folder_name(MODEL)
        (folder / "notes.md").write_text("mine")
        self.remove(chosen)
        self.assertEqual([p.name for p in folder.iterdir()], ["notes.md"])

    def test_a_record_that_cannot_be_read_frees_nothing(self):
        # It may link any file, which a rebuild without the Hub would need.
        fake = fake_hub(self, self.cache)
        other = "mlx-community/Qwen3.8-27B-8bit"
        fake.publish(other, "c" * 40, lambda p: mlx_target(p, DENSE))
        first, second = selection(self.root), selection(self.root, other)
        self.prepare(first)
        self.prepare(second)
        size = blob_bytes(self.cache, MODEL)
        record = second.link.resolve() / "model.json"
        record.chmod(0o644)
        record.write_text("{")
        self.assertEqual(self.remove(first), 0)
        self.assertEqual(blob_bytes(self.cache, MODEL), size)

    def test_an_installations_vocabulary_is_its_drafts(self):
        """The server builds its grammars' table of it before the engine is
        Ready (server.main)."""
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        self.assertEqual(
            assembly.vocabulary(chosen.link),
            family_config(DENSE, "draft/config.json")["vocab_size"],
        )
        broken = self.root / "broken"
        (broken / "draft").mkdir(parents=True)
        for config in ("{", "{}", '{"vocab_size": "248320"}', '{"vocab_size": 0}'):
            with self.subTest(config=config):
                (broken / "draft/config.json").write_text(config)
                with self.assertRaises(models.ModelError):
                    assembly.vocabulary(broken)

    def test_a_recorded_path_that_climbs_out_of_its_snapshot_is_never_freed(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        record = assembly.recorded(chosen.link)
        name = next(n for n, e in record["files"].items() if "/snapshots/" in e["path"])
        snapshot = fake.snapshot(MODEL, "a" * 40)
        record["files"][name]["path"] = str(snapshot / ".." / ".." / ".." / "outside")
        self.assertNotIn(
            Path(record["files"][name]["path"]), assembly._hub_entries(record)
        )
        # A `..` before the snapshot is the cache's own, as HF_HOME may have.
        self.assertTrue(
            assembly._stays_in_its_snapshot(
                "/x/../hub/models--a--b/snapshots/" + "a" * 40 + "/file"
            )
        )

    def test_finders_file_is_no_sign_of_another_tool(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        earlier = fake.snapshot(MODEL, "a" * 40)
        (earlier / ".DS_Store").write_bytes(b"finder")
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(chosen)
        self.assertEqual([p.name for p in earlier.iterdir()], [".DS_Store"])

    def test_a_removal_cut_short_can_be_asked_for_again(self):
        # The named link goes last: it is what a second removal finds.
        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "d" * 40, vision_target)
        plain = selection(self.root, language_only=False)
        text_only = selection(self.root)
        self.prepare(plain)
        self.prepare(text_only)
        self.assertEqual(upstream._selections_of(plain), [text_only.link, plain.link])

    def test_a_download_the_disk_has_no_room_for_is_refused_for_the_whole_model(self):
        # The draft downloads first, and its check counts the target's files
        # too, each once: the shard that holds the tower and a text tensor is
        # linked under both target/ and vision/. Freeing what the refusal
        # names is enough, and no more, so a second try does not stop again
        # at the target. The error event says so in numbers, classed for the
        # app.
        fake = fake_hub(self, self.cache)

        def shared_shard(root):
            vision_target(root)
            index = root / "model.safetensors.index.json"
            shards = json.loads(index.read_text())["weight_map"]
            shards["language_model.embed_tokens.weight"] = (
                "model-00001-of-00002.safetensors"
            )
            index.write_text(json.dumps({"weight_map": shards}))

        fake.publish(MODEL, "d" * 40, shared_shard)
        with mock.patch.object(hub, "_available_bytes", lambda path: 0):
            status, events, _ = self.run_installer("prepare", language_only=False)
        self.assertEqual(status, 1)
        [event] = events
        needed = event["needed"]
        self.assertEqual(
            {k: event[k] for k in ("event", "kind", "available")},
            {"event": "error", "kind": "disk", "available": 0},
        )
        self.assertFalse([d for d in fake.downloads if d.endswith(".safetensors")])
        with mock.patch.object(hub, "_available_bytes", lambda path: needed - 1):
            status, events, _ = self.run_installer("prepare", language_only=False)
        self.assertEqual((status, events[0]["needed"]), (1, needed))
        fake.downloads.clear()
        with mock.patch.object(hub, "_available_bytes", lambda path: needed):
            status, _, _ = self.run_installer("prepare", language_only=False)
        self.assertEqual(status, 0)
        # What it downloaded, each file once, is what it needed.
        commits = {MODEL: "d" * 40, DENSE.draft_repo: DRAFT_COMMIT}
        fetched = 0
        for download in fake.downloads:
            owner, name, file = download.split("/", 2)
            repo = f"{owner}/{name}"
            fetched += (fake.remote / repo / commits[repo] / file).stat().st_size
        self.assertEqual(needed, fetched)

    def test_the_remove_command_reports_the_bytes_freed(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        size = blob_bytes(self.cache)
        self.assertEqual(
            self.run_installer("remove"), (0, [{"event": "removed", "bytes": size}], "")
        )
        status, events, _ = self.run_installer("remove")
        self.assertEqual((status, [event["event"] for event in events]), (1, ["error"]))

    def test_a_removal_that_cannot_free_a_file_still_removes_the_model(self):
        # The target's snapshot cannot be written: the model is removed all
        # the same, with a warning, and the bytes freed are the draft's.
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        snapshot = next((self.cache / hub.folder_name(MODEL) / "snapshots").iterdir())
        snapshot.chmod(0o555)
        self.addCleanup(snapshot.chmod, 0o755)
        size = blob_bytes(self.cache, DENSE.draft_repo)
        status, events, warnings = self.run_installer("remove")
        self.assertEqual((status, events), (0, [{"event": "removed", "bytes": size}]))
        self.assertRegex(
            warnings,
            "^Warning: could not remove what no installation uses: .*"
            + re.escape(str(snapshot)),
        )
        self.assertFalse(chosen.link.is_symlink())
        self.assertEqual(list((self.root / "models" / ".resolved").glob("*")), [])
        status, events, _ = self.run_installer("remove")
        self.assertEqual(
            events[0]["message"],
            f"{MODEL} is not installed in {(self.root / 'models').resolve()}",
        )

    def test_prepare_reports_what_it_did_last(self):
        # The app words a check for updates by it: installed or updated, up
        # to date, unable to check (the Hub unreachable, or not asked), or
        # unable to install what moved on and keeping the installed one.
        fake = fake_hub(self, self.cache)

        def outcome():
            status, events, _ = self.run_installer("prepare", "--json-progress")
            self.assertEqual(status, 0)
            self.assertEqual(events[-1]["event"], "prepared")
            return events[-1]["outcome"]

        self.assertEqual(outcome(), "updated")
        self.assertEqual(outcome(), "up_to_date")
        fake.failure = httpx.ConnectError("[Errno 8] nodename nor servname provided")
        self.assertEqual(outcome(), "unreachable")
        fake.failure = None
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.assertEqual(outcome(), "unreachable")
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        fake.download_failure = httpx.ReadTimeout("timed out")
        self.assertEqual(outcome(), "kept")
        fake.download_failure = None
        self.assertEqual(outcome(), "updated")
        # A draft that moved alone and cannot be fetched leaves the installed
        # one assembled again: kept too.
        fake.publish(DENSE.draft_repo, "e" * 40, lambda p: draft_dir(p, DENSE))
        fake.download_failure = httpx.ReadTimeout("timed out")
        self.assertEqual(outcome(), "kept")
        fake.download_failure = None
        self.assertEqual(outcome(), "updated")
        # Without JSON progress, none.
        status, events, _ = self.run_installer("prepare")
        self.assertEqual((status, events), (0, []))

    def test_pins_are_required_before_publishing(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        with (
            mock.patch.object(
                hub, "pin", side_effect=PermissionError(errno.EACCES, "no")
            ),
            self.assertRaises(PermissionError),
        ):
            self.prepare(chosen)
        self.assertFalse(chosen.link.exists())

    def test_pins_change_under_the_lock_and_are_repaired_on_start(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        expected = sorted(["a" * 40, DRAFT_COMMIT])
        pin = hub.pin

        def locked(*arguments):
            with (chosen.models_root / ".install.lock").open("a+b") as lock:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return pin(*arguments)

        with mock.patch.object(hub, "pin", side_effect=locked) as pinned:
            self.prepare(chosen)
        self.assertEqual(pinned.call_count, 2)
        self.assertEqual(pins(self.cache), expected)
        # A verified start restores lost pins.
        for ref in self.cache.glob("*/refs/splash/*/*"):
            ref.unlink()
        with mock.patch.object(hub, "pin", side_effect=locked):
            self.prepare(chosen)
        self.assertEqual(pins(self.cache), expected)

    def test_a_read_only_cache_leaves_the_installation_usable(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        for ref in self.cache.glob("*/refs/splash/*/*"):
            ref.unlink()
        with mock.patch.object(
            hub.os, "replace", side_effect=OSError(errno.EROFS, "read only")
        ):
            output, warnings = self.prepare(chosen)
        self.assertIn("is already installed", output)
        self.assertIn("external cache pruning", warnings)
        self.assertEqual(pins(self.cache), [])

    def test_a_damaged_assembly_and_an_unreachable_hub_cost_one_request(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        built = next((chosen.models_root / ".resolved").iterdir())
        (built / "tokenizer/tokenizer.json").unlink()
        fake.failure = httpx.ConnectTimeout("")
        fake.requests.clear()
        output, _ = self.prepare(chosen)
        self.assertIn("Reinstalling " + MODEL, output)
        # The draft's repository is not asked when the Hub did not answer for
        # the target: the commit the Hub cache holds for it stands in.
        self.assertEqual(fake.requests, [(MODEL, None)])
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["draft"],
            {"repo": DENSE.draft_repo, "revision": DRAFT_COMMIT},
        )

    def test_damaged_assembly_is_rebuilt(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        built = next((chosen.models_root / ".resolved").iterdir())
        (built / "tokenizer/tokenizer.json").unlink()
        fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertIn("Reinstalling " + MODEL, output)
        self.assertIn(f"Rebuilding the damaged {built}", output)
        assembly.verify(built)
        # The cached snapshot is complete; nothing is downloaded again.
        self.assertNotIn(f"{MODEL}/model.safetensors", fake.downloads)

    def test_verify_checks_full_content_and_rejects_same_size_changes(self):
        source = self.root / "source"
        source.write_bytes(b"abcd")
        built = self.root / "assembly"
        built.mkdir()
        (built / "weight").symlink_to(source)
        local = {"repo": str(self.root), "revision": None}
        record = {
            "version": 1,
            "model": MODEL,
            "family": DENSE.name,
            "target_format": "mlx-affine",
            "vision_format": "none",
            "sources": {"target": local, "draft": local},
            "files": {"weight": assembly.file_record(source)},
        }
        (built / "model.json").write_text(json.dumps(record))
        assembly.verify(built, full=True)
        source.write_bytes(b"abce")
        with self.assertRaises(models.ModelError):
            assembly.verify(built)
        record["files"]["weight"].update(mtime_ns=source.stat().st_mtime_ns)
        (built / "model.json").write_text(json.dumps(record))
        with self.assertRaisesRegex(models.ModelError, "hash mismatch"):
            assembly.verify(built, full=True)

    def test_a_change_of_attributes_alone_leaves_an_installation_as_it_is(self):
        # Its files' change times move, and their content, size and
        # modification time stay: the installation verifies and starts as it
        # is, without a reinstall.
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        built = chosen.link.resolve()
        record = assembly.verify(chosen.link)
        for entry in record["files"].values():
            change_attributes(Path(entry["path"]))
        self.assertEqual(assembly.verify(chosen.link), record)
        output, _ = self.prepare(chosen)
        self.assertIn("is already installed", output)
        self.assertEqual(chosen.link.resolve(), built)

    def test_a_first_install_takes_metadata_whose_attributes_change_meanwhile(self):
        # A GGUF's derived metadata is recorded before the engine and the
        # tokenizer are asked about the assembly, which is verified once it
        # is built: a change of its attributes alone in between keeps the
        # install.
        fake = FakeHub(self, self.cache)
        repo = "someone/Qwen4-35B-A3B-GGUF"
        fake.publish(repo, "a" * 40, qwen4_gguf)
        fake.publish(QWEN4.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, QWEN4))
        chosen = selection(self.root, repo + ":Q2_0")
        reasoning = upstream._reasoning

        def asked(family, files):
            for path in (chosen.models_root / ".metadata").rglob("*"):
                change_attributes(path)
            return reasoning(family, files)

        with mock.patch.object(upstream, "_reasoning", asked):
            self.prepare(chosen)
        assembly.verify(chosen.link, full=True)

    def test_a_record_with_change_times_reads_as_one_without(self):
        # An assembly an earlier release built records its files' change
        # times too, which no longer say whether a file changed: it verifies,
        # and starts as it is, keeping what its record holds.
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        built = chosen.link.resolve()
        record = assembly.verify(chosen.link)
        former = json.loads(json.dumps(record))
        for entry in former["files"].values():
            entry["ctime_ns"] = 1
        (built / "model.json").write_text(json.dumps(former))
        self.assertEqual(assembly.verify(chosen.link), record)
        self.assertEqual(assembly.recorded(chosen.link), record)
        output, _ = self.prepare(chosen)
        self.assertIn("is already installed", output)
        self.assertEqual(chosen.link.resolve(), built)

    def test_verify_rejects_a_record_of_another_shape(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        record = json.loads((chosen.link / "model.json").read_text())
        for change in (
            lambda r: r.pop("family"),
            lambda r: r.update(quantizable_weights="no"),
            lambda r: r.update(metadata="0" * 64),
            lambda r: r.update(target_format="safetensors"),
            lambda r: r.update(version=True),
            lambda r: r["sources"].pop("draft"),
            lambda r: r["sources"]["draft"].update(revision="main"),
            lambda r: r["files"]["config.json"].pop("mtime_ns"),
            lambda r: r["files"]["config.json"].update(digest="z" * 64),
            lambda r: r["files"].update({"../escape": r["files"]["config.json"]}),
            lambda r: r["files"].update({".": r["files"]["config.json"]}),
            lambda r: r.update(surplus=""),
            lambda r: r.update(vision_unavailable=None),
            # Only a text-only assembly records why it serves no images.
            lambda r: r.update(vision_format="gguf", vision_unavailable="none"),
        ):
            changed = json.loads(json.dumps(record))
            change(changed)
            built = self.root / "copy"
            shutil.rmtree(built, ignore_errors=True)
            shutil.copytree(chosen.link, built, symlinks=True)
            (built / "model.json").unlink()
            (built / "model.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(models.ModelError, "invalid resolved model"):
                assembly.verify(built)
        (built / "model.json").unlink()
        (built / "model.json").write_text(
            json.dumps(record | {"vision_unavailable": "no tower"})
        )
        assembly.verify(built)

    def test_hub_resolution_pins_one_commit(self):
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: mlx_target(p, DENSE), branch="v2")
        repo = hub.Repository.resolve(MODEL, "v2")
        self.assertEqual(fake.requests, [(MODEL, "v2")])
        self.assertEqual(repo.revision, "a" * 40)
        self.assertEqual(
            repo.file("config.json"), fake.snapshot(MODEL, "a" * 40) / "config.json"
        )
        self.assertEqual(
            set(repo.download({"model.safetensors"})), {"model.safetensors"}
        )
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE), branch="v2")
        # The branch moved; the resolved repository still reads its commit.
        self.assertEqual(
            json.loads(repo.file("config.json").read_text())["quantization"]["bits"], 4
        )
        self.assertEqual(repo.revision, "a" * 40)

    def test_only_an_absolute_path_is_a_local_repository(self):
        # A relative path in the working directory is still a Hub repository ID.
        (self.root / MODEL).mkdir(parents=True)
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: mlx_target(p, DENSE), branch="branch")
        with contextlib.chdir(self.root):
            repo = hub.Repository.resolve(MODEL, "branch")
        self.assertEqual(fake.requests, [(MODEL, "branch")])
        self.assertEqual((repo.paths, repo.revision), (None, "a" * 40))
        (self.root / MODEL / "config.json").write_text("{}")
        local = hub.Repository.resolve(str(self.root / MODEL))
        self.assertEqual(
            (local.name, local.paths, local.revision),
            (
                str(self.root / MODEL),
                {"config.json": self.root / MODEL / "config.json"},
                None,
            ),
        )
        with self.assertRaisesRegex(models.ModelError, "draft directory not found"):
            hub.Repository.resolve(str(self.root / "deleted-draft"))

    def test_unreachable_hub_uses_the_cache_or_explains_access(self):
        fake = FakeHub(self, self.cache)
        fake.failure = http_error(401)
        with self.assertRaisesRegex(
            models.ModelError,
            "cannot resolve owner/private: 401 Client Error.*; set HF_TOKEN .*; "
            "the Hub cache records no commit for the default branch",
        ):
            hub.Repository.resolve("owner/private")
        # A branch the cache recorded resolves to its cached snapshot.
        cached_snapshot(
            self.cache, "owner/private", "c" * 40, lambda p: mlx_target(p, DENSE)
        )
        refs = self.cache / "models--owner--private/refs"
        refs.mkdir()
        (refs / "main").write_text("c" * 40)
        repo = hub.Repository.resolve("owner/private")
        self.assertEqual(repo.revision, "c" * 40)
        self.assertIn("model.safetensors", repo.files)
        self.assertIn("401 Client Error", repo.unreachable_reason)
        (refs / "main").write_text("d" * 40)
        with self.assertRaisesRegex(
            models.ModelError, "the Hub cache has no snapshot of " + "d" * 40
        ):
            hub.Repository.resolve("owner/private")

    def test_the_default_branch_s_commit_is_recorded_as_a_download_does(self):
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: mlx_target(p, DENSE))
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE), branch="v2")
        refs = self.cache / hub.folder_name(MODEL) / "refs"
        # Only the default branch is recorded, and only once the cache holds
        # its commit's files: a resolve whose download fails or never runs,
        # or an installation whose links may name another cache's files,
        # records nothing.
        branch = hub.Repository.resolve(MODEL, "v2")
        branch.download(["config.json"])
        default = hub.Repository.resolve(MODEL)
        hub.Repository.resolve(MODEL, installed="a" * 40)
        self.assertEqual(listing(refs), [])
        # A cache that cannot take the record leaves the download as it is.
        with mock.patch.object(
            hub.os, "replace", side_effect=OSError(errno.EROFS, "read only")
        ):
            default.download(["config.json"])
        self.assertEqual(listing(refs), [])
        default.download(["config.json"])
        self.assertEqual((refs / "main").read_text(), "a" * 40)
        self.assertEqual(stat.S_IMODE((refs / "main").stat().st_mode), 0o644)
        # A record that holds the commit is not written again, so a
        # read-only cache that holds it is left alone.
        with mock.patch.object(hub, "_publish") as publish:
            hub.Repository.resolve(MODEL, installed="a" * 40)
        publish.assert_not_called()
        # The branch moves on. Its commit's snapshot holds what a download
        # that failed read before it: no record follows it there,
        fake.publish(MODEL, "c" * 40, lambda p: mlx_target(p, DENSE))
        hub.Repository.resolve(MODEL).file("config.json")
        hub.Repository.resolve(MODEL, installed="a" * 40)
        self.assertEqual((refs / "main").read_text(), "a" * 40)
        # while the record of the commit an installation records does.
        cached_snapshot(self.cache, MODEL, "c" * 40, lambda p: mlx_target(p, DENSE))
        hub.Repository.resolve(MODEL, installed="c" * 40)
        self.assertEqual(listing(refs), ["main"])
        self.assertEqual((refs / "main").read_text(), "c" * 40)

    def test_a_new_draft_that_failed_to_download_is_not_its_branch_s_record(self):
        """A moved draft whose weights cannot download, here for want of
        room, leaves in its commit's snapshot the config.json checked before
        them: starts keep the installed draft, and the Hub cache's record of
        the draft's default branch keeps naming the commit it holds whole,
        which a new selection installs without the Hub."""
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        fake.publish(
            DENSE.draft_repo,
            "e" * 40,
            lambda p: (draft_dir(p, DENSE) / "model.safetensors").write_bytes(b"new"),
        )
        with mock.patch.object(hub, "_available_bytes", return_value=0):
            for _ in range(2):
                _, warnings = self.prepare(chosen)
                self.assertIn("keeping the installed one: not enough disk", warnings)
        self.assertEqual(
            listing(fake.snapshot(DENSE.draft_repo, "e" * 40)), ["config.json"]
        )
        refs = self.cache / hub.folder_name(DENSE.draft_repo) / "refs"
        self.assertEqual((refs / "main").read_text(), DRAFT_COMMIT)
        pinned = selection(self.root, revision="a" * 40)
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.prepare(pinned)
        self.assertEqual(
            assembly.verify(pinned.link)["sources"]["draft"],
            {"repo": DENSE.draft_repo, "revision": DRAFT_COMMIT},
        )

    def test_a_tiktoken_target_s_tokenizer_check_is_not_its_branch_s_record(self):
        """The tokenizer files a tiktoken target's check reads of a new commit
        of its branch, refused here, are no download of its weights: the Hub
        cache's record of the branch keeps naming the commit it holds whole,
        which a new selection installs without the Hub."""
        borrowing(self)
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: tiktoken_target(p, DENSE))
        fake.publish(DENSE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, DENSE))
        fake.publish(RELEASE.repo, RELEASE.revision, tokenizer_release)
        self.prepare(selection(self.root / "one"))
        fake.publish(
            MODEL,
            "b" * 40,
            lambda p: tiktoken_target(p, DENSE, {"tiktoken.model": b"other"}),
        )
        with self.assertRaisesRegex(models.ModelError, "tiktoken.model is not"):
            self.prepare(selection(self.root / "two"))
        self.assertIn("tiktoken.model", listing(fake.snapshot(MODEL, "b" * 40)))
        refs = self.cache / hub.folder_name(MODEL) / "refs"
        self.assertEqual((refs / "main").read_text(), "a" * 40)
        offline = selection(self.root / "three")
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.prepare(offline)
        self.assertEqual(
            assembly.verify(offline.link)["sources"]["target"],
            {"repo": MODEL, "revision": "a" * 40},
        )

    def test_offline_rebuild_uses_the_recorded_or_pinned_snapshot(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        fake.requests.clear()
        # What huggingface_hub reports for a partial snapshot offline.
        incomplete = IncompleteSnapshotError("incomplete", snapshot_path="")
        with (
            mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
            mock.patch("huggingface_hub.snapshot_download", side_effect=incomplete),
        ):
            # A damaged assembly is rebuilt from the commit it recorded,
            (chosen.link / "target/model.safetensors").unlink()
            output, _ = self.prepare(chosen)
            self.assertIn(
                "Could not reach the Hub (HF_HUB_OFFLINE is set); installing "
                f"{MODEL}@{'a' * 12} from the Hub cache.",
                output,
            )
            assembly.verify(chosen.link)
            # a deleted one from the installation's pins,
            shutil.rmtree(chosen.link.resolve())
            self.prepare(chosen)
            self.assertEqual(
                assembly.verify(chosen.link)["sources"]["target"]["revision"],
                "a" * 40,
            )
            # A new selection takes its draft's default branch at the commit
            # the first start recorded for it.
            pinned = selection(self.root, revision="a" * 40)
            self.prepare(pinned)
            self.assertEqual(
                assembly.verify(pinned.link)["sources"]["draft"],
                {"repo": DENSE.draft_repo, "revision": DRAFT_COMMIT},
            )
            with self.assertRaisesRegex(
                models.ModelError,
                f"cannot resolve {MODEL}: HF_HUB_OFFLINE is set; neither this "
                "installation nor the Hub cache records a commit for v2",
            ):
                self.prepare(selection(self.root, revision="v2"))
        self.assertEqual(fake.requests, [])

    def test_offline_install_takes_the_default_branch_another_splash_recorded(self):
        """The Hub cache another Splash filled, such as a source checkout's,
        installs here without the Hub for the default branch, at the commit
        that Splash recorded for it when the Hub named it; a commit installed
        for a --revision never stands in for it, and a branch named is still
        left to the Hub."""
        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE), branch="v2")
        self.prepare(selection(self.root / "checkout", revision="v2"))
        here = selection(self.root / "app")
        with (
            mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
            self.assertRaisesRegex(
                models.ModelError,
                f"cannot resolve {MODEL}: HF_HUB_OFFLINE is set; neither this "
                "installation nor the Hub cache records a commit for the "
                "default branch",
            ),
        ):
            self.prepare(here)
        self.prepare(selection(self.root / "checkout"))
        fake.requests.clear(), fake.downloads.clear()
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            output, _ = self.prepare(here)
            self.assertIn(
                "Could not reach the Hub (HF_HUB_OFFLINE is set); installing "
                f"{MODEL}@{'a' * 12} from the Hub cache.",
                output,
            )
            self.assertEqual(
                assembly.verify(here.link)["sources"]["draft"],
                {"repo": DENSE.draft_repo, "revision": DRAFT_COMMIT},
            )
            with self.assertRaisesRegex(
                models.ModelError,
                f"cannot resolve {MODEL}: HF_HUB_OFFLINE is set; neither this "
                "installation nor the Hub cache records a commit for v2",
            ):
                self.prepare(selection(self.root / "other", revision="v2"))
        self.assertEqual((fake.requests, fake.downloads), ([], []))

    def test_a_gguf_taken_by_its_ending_is_named_before_it_is_checked(self):
        # The ending is the one its name has: -VARIANT, or .VARIANT.
        fake = FakeHub(self, self.cache)
        for repo_id, chosen, other, ending in (
            ("owner/model", "m-UD-Q4_K_M.gguf", "m-Q8_0.gguf", "-Q4_K_M"),
            ("owner/dotted", "m.Q4_K_M.gguf", "m.Q8_0.gguf", ".Q4_K_M"),
        ):

            def repository(root, chosen=chosen, other=other):
                root.mkdir(parents=True)
                (root / chosen).write_bytes(b"not a GGUF")
                (root / other).touch()

            fake.publish(repo_id, "a" * 40, repository)
            with self.subTest(chosen=chosen):
                with (
                    contextlib.redirect_stdout(io.StringIO()) as output,
                    self.assertRaisesRegex(
                        models.ModelError, "unsupported GGUF header"
                    ),
                ):
                    upstream.prepare(
                        selection(self.root / repo_id, f"{repo_id}:Q4_K_M")
                    )
                self.assertIn(
                    f"No GGUF is named for :Q4_K_M alone; using {chosen}, the only "
                    f"one whose name ends in {ending}.",
                    output.getvalue(),
                )

    def test_hub_failures_reading_a_header_are_model_errors(self):
        def gguf_repository(root):
            root.mkdir(parents=True, exist_ok=True)
            (root / "m-Q4_K_M.gguf").touch()

        for failure, hint in (
            (httpx.ConnectError("connection reset"), False),
            (http_error(401), True),
            (http_error(404), False),
        ):
            with self.subTest(failure=failure):
                fake = FakeHub(self, self.cache)
                fake.publish("owner/model", "a" * 40, gguf_repository)
                # The GGUF header read, before any download.
                with (
                    mock.patch.object(fake, "open", side_effect=failure),
                    self.assertRaises(models.ModelError) as raised,
                ):
                    self.prepare(selection(self.root, "owner/model:Q4_K_M"))
                message = str(raised.exception)
                self.assertTrue(
                    message.startswith("cannot install owner/model:Q4_K_M: "), message
                )
                self.assertIn(" ".join(str(failure).split()), message)
                self.assertEqual("hf auth login" in message, hint)

    def test_a_failed_download_is_reported_without_a_traceback(self):
        fake = fake_hub(self, self.cache)
        fake.download_failure = httpx.ReadTimeout("timed out")
        errors = io.StringIO()
        with (
            contextlib.redirect_stderr(errors),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = models.main(
                [
                    "--models",
                    str(self.root / "fresh"),
                    "--model",
                    MODEL,
                    "--language-only",
                    "prepare",
                ]
            )
        self.assertEqual(code, 1)
        self.assertEqual(
            errors.getvalue(), f"error: cannot install {MODEL}: timed out\n"
        )

    def test_verifying_a_missing_installation_says_so(self):
        for options in ([], ["--language-only"]):
            with self.subTest(options=options):
                errors = io.StringIO()
                with contextlib.redirect_stderr(errors):
                    code = models.main(
                        [
                            "--models",
                            str(self.root),
                            "--model",
                            MODEL,
                            *options,
                            "verify",
                        ]
                    )
                self.assertEqual(code, 1)
                self.assertEqual(
                    errors.getvalue(),
                    f"error: {MODEL} is not installed in {self.root}\n",
                )

    def test_selection_paths_do_not_conflict(self):
        root = Path("/models")
        paths = {
            models.selection_link(root, MODEL),
            models.selection_link(root, MODEL, language_only=True),
            models.selection_link(root, MODEL, revision="old"),
            models.selection_link(root, MODEL, draft_model="mine/draft"),
        }
        self.assertEqual(len(paths), 4)
        # Each is where garbage collection finds the selection links.
        links = {self.root / path.relative_to("/") for path in paths}
        for link in links:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(self.root)
        self.assertEqual(set(models.selection_links(self.root / "models")), links)


if __name__ == "__main__":
    unittest.main()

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
import subprocess
import sys
import tempfile
import threading
import time
import types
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
    DRAFTLESS,
    FLINT,
    GGUF_CONFIGS,
    GGUF_ONLY,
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
    link_by_path,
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
    small_vocabularies,
    tensor_table,
    tiktoken_target,
    tokenizer_release,
    write_target,
)
from dev.tests.server_fixtures import console_written, keep_stop_signals
from install import assembly, families, hub, launcher, models, paths, upstream

CHECK_VISION = upstream.check_vision  # the engine's, which tests stand in for
# The engine's refusal of a model of no family, naming what tells it apart.
UNSUPPORTED = (
    "no supported model has this architecture [(]{}[)]; "
    "supported: Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B [(]Ornith-1.5-122B[)], Qwen3.8-Flash-Next"
)


def gguf_variants(root):
    """A GGUF repository of two variants, :Q4_K_M and :Q8_0, at root."""
    root.mkdir(parents=True, exist_ok=True)
    for name in ("model-Q4_K_M.gguf", "model-Q8_0.gguf"):
        write_target(root / name, fixture(), tensor_table())


def change_attributes(path):
    """Move path's change time alone, as an extended attribute or a permission does."""
    os.chmod(path, path.stat().st_mode)


class GgufSelectionTest(unittest.TestCase):
    """The files a :VARIANT names in repositories as their publishers lay them out."""

    def selects(self, files, variant, chosen, reported=False):
        with self.subTest(variant=variant):
            self.assertEqual(
                upstream.select_gguf(set(files), variant), (chosen, reported)
            )

    def refuses(self, files, variant, pattern, *sizes):
        with self.subTest(variant=variant):
            with self.assertRaisesRegex(models.ModelError, pattern):
                upstream.select_gguf(set(files), variant, *sizes)

    @staticmethod
    def parts(name, count):
        return [f"{name}-{n:05d}-of-{count:05d}.gguf" for n in range(1, count + 1)]

    def test_a_target_s_companions_are_no_targets(self):
        # By a word at either end of their names or their folder's (ggml-org's files).
        quants = ("BF16", "Q4_K_M", "Q6_K", "Q8_0")
        targets = {quant: f"Qwen4-35B-A3B-{quant}.gguf" for quant in quants}
        companions = {
            "imatrix-Qwen4-35B-A3B.gguf",
            "mmproj-Qwen4-35B-A3B-BF16.gguf",
            *(
                f"mtp-Qwen4-35B-A3B-{quant}.gguf"
                for quant in ("BF16", "Q4_K_M", "Q8_0")
            ),
            "MTP/mtp-Qwen4-35B-A3B-Q4_0.gguf",
            "dflash/dflash-Qwen4-35B-A3B-BF16.gguf",
            "dflash-Qwen4-35B-A3B-Q4_0.gguf",
        }
        files = {*targets.values(), *companions}
        for quant, name in targets.items():
            self.selects(files, quant, [name])
        self.assertEqual(
            [target.files for target in upstream.root_targets(files)],
            [(name,) for _, name in sorted(targets.items())],
        )
        self.assertEqual(upstream.folder_targets(files), [])
        # A variant published as a companion alone selects nothing.
        for variant in ("MTP", "Q4_0", "dflash", "dflash-Qwen4-35B-A3B-Q4_0"):
            self.refuses(files, variant, f"^no single GGUF matches :{variant} ")
        for name, companion in (
            ("Qwen4-35B-A3B.imatrix.gguf", True),
            ("Qwen4-35B-A3B-imatrix.gguf", True),
            ("Qwen3.8-27B-iMatrix-NVFP4.gguf", False),
            ("Qwen4-35B-A3B.Q4_K_M.gguf", False),
        ):
            with self.subTest(name=name):
                self.assertEqual(upstream.companion_named(name), companion)
        self.selects(
            {"Model-PQ2_0.gguf", "Model-mmproj-BF16.gguf"}, None, ["Model-PQ2_0.gguf"]
        )
        # Nor is a name the native loader does not take, which finds .gguf alone.
        for variant in (None, "Q4_K_M", "imatrix"):
            self.refuses(
                {"Model-Q4_K_M.GGUF", "Model.imatrix.gguf", "README.md"},
                variant,
                r"\(GGUF targets: none\)$",
            )

    def test_a_variant_is_an_exact_name_or_the_one_name_that_ends_in_it(self):
        # After a dash or a dot; a choice by the ending beside other targets is reported.
        ud = "Qwen3.8-27B-UD-Q4_K_M.gguf"
        files = {ud, "Qwen3.8-27B-Q4_0.gguf", "Qwen3.8-27B-Q8_0.gguf"}
        self.selects(files, "UD-Q4_K_M", [ud])
        self.selects(files, "q4_0", ["Qwen3.8-27B-Q4_0.gguf"])
        self.selects(files, "Q4_K_M", [ud], reported=True)
        self.selects({ud, "MTP/mtp-Qwen3.8-27B-Q4_0.gguf"}, "Q4_K_M", [ud])
        exact = "Qwen3.8-27B-Q4_K_M.gguf"
        self.selects(files | {exact}, "Q4_K_M", [exact])
        # A dash ending wins over dot endings, and never one of several names.
        dotted = {f"Qwen4-35B-A3B.{quant}.gguf" for quant in ("Q4_K_M", "Q8_0")}
        self.selects(dotted, "q8_0", ["Qwen4-35B-A3B.Q8_0.gguf"], reported=True)
        self.selects(dotted, "A3B.Q8_0", ["Qwen4-35B-A3B.Q8_0.gguf"])
        dashed = "Qwen4-35B-A3B-UD-Q4_K_M.gguf"
        self.selects(dotted | {dashed}, "Q4_K_M", [dashed], reported=True)
        for names, other in (
            (files, "Qwen3.8-27B-XL-Q4_K_M"),
            (dotted, "Qwen4-35B-A3B-Base.Q4_K_M"),
        ):
            refusal = f"^no single GGUF matches :Q4_K_M .*{re.escape(other)}"
            self.refuses(names | {other + ".gguf"}, "Q4_K_M", refusal)
        # Only a whole word is the ending.
        for variant in ("K_M", "4_K_M", "Q4", "missing"):
            for names in (files, dotted):
                self.refuses(names, variant, f"^no single GGUF matches :{variant} ")
        self.refuses(files, None, "^select a GGUF with OWNER/REPO:VARIANT .*-27B-Q8_0")
        # A repository of one GGUF needs no variant.
        for variant in ("UD-Q4_K_M", "Q4_K_M", None):
            self.selects({ud}, variant, [ud])
        # A name that only starts with it is another file's.
        bonsai = {f"Bonsai-{quant}.gguf" for quant in ("PQ2_0", "PQ2_0-mtp", "Q2_0")}
        self.selects(bonsai, "PQ2_0", ["Bonsai-PQ2_0.gguf"])

    def test_a_folder_named_as_the_variant_holds_one_target(self):
        # A split GGUF's parts, or one whole file, beside companions of its own.
        split = self.parts("Q8_0/Model.f16.gguf.Q8_0.gguf", 5)
        whole = {q: f"{q}/Model.f16.gguf.{q}.gguf" for q in ("Q2_K", "Q4_K_M")}
        beside = {"mmproj-F16.gguf", "mtp-Model.gguf", "Model.imatrix.gguf"}
        files = {*whole.values(), *split, "README.md", "mmproj-Model.f16.gguf"}
        files |= {
            f"{folder}/{name}" for folder in ("Q8_0", "Q4_K_M") for name in beside
        }
        self.selects(files, "Q8_0", split)
        for quant, name in whole.items():
            self.selects(files, quant, [name])
        # A refusal lists the folders :VARIANT can select.
        listed = re.escape("(GGUF targets: Q2_K, Q4_K_M, Q8_0 (split, 5 parts))")
        self.refuses(files, None, f"^select a GGUF with OWNER/REPO:VARIANT {listed}$")
        self.refuses(files, "MTP", f"^no single GGUF matches :MTP {listed}$")
        # A folder's exact name goes before a root name that ends in -VARIANT.
        ud = "Model-UD-Q4_K_M.gguf"
        self.selects({ud, whole["Q4_K_M"]}, "Q4_K_M", [whole["Q4_K_M"]])
        self.selects({ud, *split}, "Q4_K_M", [ud], reported=True)
        # Alike to the engine's findTargetGgufs.
        for names, refusal in (
            (split[1:], "the split GGUF in Q8_0/ is incomplete"),
            (
                [split[0], split[0].replace("of-00005", "of-00003")],
                "are both part 1 of the split GGUF in Q8_0/",
            ),
            (
                ["Q8_0/A-00001-of-00002.gguf", "Q8_0/B-00002-of-00002.gguf"],
                r"^the split GGUF in Q8_0/ mixes the parts of several split GGUFs \(A, "
                r"B\); a split GGUF is the parts of one name, NAME-0000K-of-0000N\.gguf$",
            ),
            (
                ["Q8_0/B-00001-of-00002.gguf", "Q8_0/A-00002-of-00002.gguf"],
                r"mixes the parts of several split GGUFs \(A, B\)",
            ),
            (
                ["Q8_0/Model.gguf", "Q8_0/Model-v2.gguf"],
                "is not one part of the split GGUF in Q8_0/ "
                r"\(NAME-0000K-of-0000N\.gguf\)$",
            ),
        ):
            self.refuses(names, "Q8_0", refusal)
            self.assertEqual(upstream.selectable_folders(set(names)), [])

    def test_a_root_split_gguf_is_one_target(self):
        parts = self.parts("Model-Q1_0", 3)
        files, whole = {*parts, "mmproj-BF16.gguf", "README.md"}, "Model-Q4_K_M.gguf"
        # Named by its model's name or not at all.
        self.selects(files, None, parts)
        self.selects(files, "Q1_0", parts)
        self.selects(files | {whole}, "Q1_0", parts)
        listed = r"\(GGUF targets: {}Model-Q1_0 \(split, 3 parts\), Model-Q4_K_M\)"
        self.refuses(files | {whole}, None, "VARIANT " + listed.format(""))
        self.refuses(
            {*self.parts("Model-Q2_0", 1), whole},
            None,
            r"Model-Q2_0 \(split, 1 part\), Model-Q4_K_M\)",
        )
        # Every part of the selected target must be there; one beside it need not.
        lacking = "^the split GGUF Model-Q1_0 is incomplete: of its 3 parts it lacks "
        incomplete = files - {parts[1]}
        self.refuses(incomplete, None, f"{lacking}2; found {parts[0]}, {parts[2]}$")
        self.refuses({parts[2]}, None, f"{lacking}1, 2; found {parts[2]}$")
        self.selects(incomplete | {whole}, "Q4_K_M", [whole])
        # A whole file beside its parts goes before them.
        merged = files | {"Model-Q1_0.gguf"}
        for variant, more in (("Q1_0", set()), (None, set()), ("Q1_0", {whole})):
            self.selects(merged | more, variant, ["Model-Q1_0.gguf"])
        self.refuses(merged | {whole}, None, listed.format("Model-Q1_0, "))

    def test_a_shared_ngram_table_is_each_root_split_gguf_s_last_part(self):
        # ISTA-DASLab's: first parts at the root, their shared last part in ngram/.
        name = "Qwen4-35B-A3B-GSQ-RCO"
        first = {b: f"{name}-{b}-00001-of-00002.gguf" for b in ("IQ2_S", "IQ3_XXS")}
        q8_0, bf16, f16, q4_0 = (
            f"ngram/Qwen4-35B-A3B-ngram-{t}.gguf"
            for t in ("Q8_0", "BF16", "F16", "Q4_0")
        )
        sizes = {first["IQ2_S"]: 13386391840, first["IQ3_XXS"]: 15537914144}
        sizes |= {q8_0: 21760487616, bf16: 40960917696}
        files = {*sizes, "mmproj-Qwen4-35B-A3B-BF16.gguf", "README.md"}
        build = first["IQ3_XXS"]
        self.selects(files, "IQ2_S", [first["IQ2_S"], bf16])
        # The BF16 table, else Q8_0's or the only one, unless the variant names another.
        for tables, variant, table in (
            ({q8_0, bf16}, "IQ3_XXS", bf16),
            ({q8_0, bf16}, "IQ3_XXS-ngram-BF16", bf16),
            ({q8_0, bf16}, "iq3_xxs-NGRAM-q8_0", q8_0),
            ({q8_0, f16}, "IQ3_XXS", q8_0),
            ({q8_0, f16}, "IQ3_XXS-ngram-F16", f16),
            ({q8_0}, "IQ3_XXS", q8_0),
            ({q8_0}, "IQ3_XXS-ngram-Q8_0", q8_0),
        ):
            self.selects(files - {q8_0, bf16} | tables, variant, [build, table])
        # Several without either name none, and the tables' folder holds no target.
        for tables, variant, refusal in (
            ({f16, q4_0}, "IQ3_XXS", f"the split GGUF {name}-IQ3_XXS is incomplete"),
            (
                {q8_0},
                "IQ3_XXS-ngram-BF16",
                "^no single GGUF matches :IQ3_XXS-ngram-BF16 ",
            ),
            (
                {q8_0},
                "ngram",
                r"^no single GGUF matches :ngram [^;]*\(split, 2 parts\)\)$",
            ),
        ):
            self.refuses(files - {q8_0, bf16} | tables, variant, refusal)
        # A build whose own parts are whole, or lacks another part, takes no table.
        whole = self.parts(f"{name}-Q4_K", 2)
        self.selects(files | {*whole}, "Q4_K", whole)
        self.refuses({*self.parts("M-Q4_K", 3)[1:], q8_0}, "Q4_K", "incomplete")
        # The native loader finds the table under its build's last part's name.
        self.assertEqual(
            upstream.part_names([build, bf16]),
            [build, f"{name}-IQ3_XXS-00002-of-00002.gguf"],
        )
        self.assertEqual(upstream.part_names(whole), whole)
        # The listing names each target's size with its table, and the tables.
        for variant, choice, builds, tables in (
            (
                None,
                "select a GGUF with OWNER/REPO:VARIANT",
                (54.35, 56.50),
                f"; a split GGUF's last part: {bf16} (40.96 GB) by default, "
                f"{q8_0} (21.76 GB) by :VARIANT-ngram-Q8_0",
            ),
            (
                "IQ-ngram-Q8_0",
                "no single GGUF matches :IQ-ngram-Q8_0",
                (35.15, 37.30),
                "",
            ),
        ):
            listed = (
                f"{choice} (GGUF targets: {name}-IQ2_S (split, 2 parts, {builds[0]:.2f} "
                f"GB), {name}-IQ3_XXS (split, 2 parts, {builds[1]:.2f} GB){tables})"
            )
            self.refuses(files, variant, re.escape(listed), sizes)
        # Without sizes, their names alone.
        self.refuses(files, None, re.escape(f"last part: {bf16} by default, {q8_0} by"))


class UpstreamTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "hub"
        prepared_towers(self)
        small_vocabularies(self)

    @staticmethod
    def prepare(chosen):
        """upstream.prepare's output and warnings."""
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()) as warnings,
        ):
            upstream.prepare(chosen)
        return output.getvalue(), warnings.getvalue()

    def installed(self, target=DENSE, **options):
        """A Hub of MODEL and its draft, and the selection installed from it."""
        fake = fake_hub(self, self.cache, target=target)
        chosen = selection(self.root, **options)
        self.prepare(chosen)
        return fake, chosen

    def refuses(self, pattern, chosen, kind=models.ModelError):
        with self.assertRaisesRegex(kind, pattern):
            self.prepare(chosen)

    @staticmethod
    def sources(chosen):
        return assembly.verify(chosen.link)["sources"]

    def test_the_command_line_lists_and_removes_installed_models(self):
        keep_stop_signals(self)

        def splash(*arguments, answer=""):
            with (
                mock.patch.object(paths, "MODELS", self.root / "models"),
                mock.patch.object(upstream, "gigabytes", str),
                mock.patch.dict(os.environ, SPLASH_PORT="invalid"),
                mock.patch("sys.stdin", io.StringIO(answer)),
                contextlib.redirect_stdout(io.StringIO()) as output,
                contextlib.redirect_stderr(output),
            ):
                status = launcher.main([*arguments])
                console_written()
                return status, output.getvalue()

        self.assertEqual(splash("list"), (0, "No installed models.\n"))
        fake = fake_hub(self, self.cache)
        other = "mlx-community/Qwen3.8-27B-8bit"
        fake.publish(other, "c" * 40, lambda p: mlx_target(p, DENSE))
        # At its commit too, and with a draft of the user's own, which stays and is not
        # counted, it is one model.
        own = self.root / "own"
        draft_dir(own, DENSE)
        files = listing(own)
        for model, options in (
            (MODEL, {}),
            (MODEL, {"revision": "a" * 40}),
            (MODEL, {"draft_model": str(own)}),
            (other, {}),
        ):
            self.prepare(selection(self.root, model, **options))
        # Linked as up to 1.9.1, by the path of a folder that has moved since.
        for link in models.selection_links(self.root / "models"):
            former = Path("/former/.resolved") / link.resolve().name
            link.unlink()
            link.symlink_to(former)
        size, draft = (blob_bytes(self.cache, r) for r in (MODEL, DENSE.draft_repo))
        kept = f"{other}  {size + draft}  {'c' * 12}\n"
        listed = f"{MODEL}  {size + draft}  {'a' * 12}\n{kept}"
        self.assertEqual(splash("list"), (0, listed))
        # The draft, which the other model uses too, frees nothing.
        asks = (
            f"Delete {MODEL}? This removes the model's files (about {size}) from the "
            "Hugging Face cache used by other apps too. [y/N] "
        )
        for answer in ("", "n\n"):
            self.assertEqual(splash("remove", MODEL, answer=answer), (1, asks))
        self.assertEqual(splash("list"), (0, listed))
        _, held = assembly.hold(selection(self.root).link)
        status, refusal = splash("remove", MODEL, answer="y\n")
        self.assertEqual(status, 1)
        self.assertRegex(refusal, f"^error: {MODEL} is being served")
        held.close()
        self.assertEqual(
            splash("remove", MODEL, answer="y\n"),
            (0, f"{asks}Deleted {MODEL}; {size} freed.\n"),
        )
        self.assertEqual(splash("list"), (0, kept))
        self.assertEqual(listing(own), files)
        # Another program has deleted the target, not the draft.
        shutil.rmtree(self.cache / hub.folder_name(other))
        lacking = f"{other}  {draft}  {'c' * 12}  files missing\n"
        self.assertEqual(splash("list"), (0, lacking))

    def test_a_former_draft_stands_in_until_a_start_reaches_the_hub(self):
        """A start pinned to a target commit never asks for the draft again."""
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
            self.refuses(
                f"cannot resolve {own}: ",
                selection(self.root, repo + ":Q2_0", draft_model=own),
            )
        for installed in (chosen, pinned):
            self.assertEqual(
                self.sources(installed)["draft"],
                {"repo": former, "revision": "b" * 40},
            )
        self.assertEqual((fake.requests, fake.downloads), ([], []))
        output, _ = self.prepare(chosen)
        self.assertIn(
            f"Updating {repo}:Q2_0: its draft is now {own}@{DRAFT_COMMIT[:12]}.", output
        )
        self.assertEqual(
            self.sources(chosen)["draft"],
            {"repo": own, "revision": DRAFT_COMMIT},
        )
        self.assertEqual(
            sorted(fake.downloads), [f"{own}/config.json", f"{own}/model.safetensors"]
        )

    def test_the_engine_says_what_weights_auto_changes_of_an_assemblys_target(self):
        # Of the target's files, linked as the assembly links them.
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
        # The server's own report (chat_templates.tokenizer_reasoning).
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
        # The engine's model-check, with and without the draft.
        for family in families.FAMILIES:
            if family in GGUF_ONLY:
                continue
            config = mlx_target(self.root / family.name, family) / "config.json"
            draft = draft_dir(self.root / family.name / "draft", family)
            vision = "safetensors" if family.vision else "none"
            for arguments in ({}, {"draft": draft / "config.json"}):
                self.assertIs(
                    upstream.check_model("mlx-affine", vision, config, **arguments),
                    family,
                )

        # Also of a GGUF: another family's draft is refused.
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
            drafts = (
                ({},)
                if family in DRAFTLESS
                else ({}, {"draft": configs / "draft" / "config.json"})
            )
            for arguments in drafts:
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
        for family in DRAFTLESS:
            configs = CONFIGS / family.name.lower()
            with self.assertRaisesRegex(
                models.ModelError, "decodes without a DFlash2 draft"
            ):
                upstream.check_model(
                    "gguf",
                    "none",
                    configs / "config.json",
                    draft=draft_dir(self.root / "draft", DENSE) / "config.json",
                    **headers(family),
                )
        # Inkling 2's GGUF in Unsloth's own layout names its family too.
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
        # A differing size is another model, another field a mismatch.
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

    def test_an_installation_keeps_its_n_gram_table_through_an_update(self):
        fake = fake_hub(self, self.cache)
        fake.publish(ISTA, "a" * 40, ista_qwen4)
        chosen = selection(self.root, ISTA + ":IQ3_XXS")
        # 1.7.8 took the Q8_0 table.
        with mock.patch.object(upstream, "TABLE_TYPES", ("Q8_0",)):
            self.prepare(chosen)
        self.assertEqual(linked_table(chosen.link), ISTA_TABLES["Q8_0"])
        # A start of the commit, and one of a new one, keep it and fetch no other table.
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
        # A copy to another disk can change a file's modification time.
        record = assembly.verify(chosen.link)
        first = Path(record["files"]["target/" + ISTA_FIRST]["path"]).resolve()
        times = first.stat()
        os.utime(first, ns=(times.st_atime_ns, times.st_mtime_ns + 1))
        fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertIn(f"Reinstalling {ISTA}:IQ3_XXS: resolved model file", output)
        self.assertEqual(linked_table(chosen.link), ISTA_TABLES["Q8_0"])
        self.assertEqual(fake.downloads, [])
        # A new installation takes the BF16 table, and names how to take the other.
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

    def test_architecture_is_checked_before_weight_downloads(self):
        # Also a fine-tune of a supported one that the engine refuses at every start.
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
            with self.subTest(changes=changes):
                self.refuses(refusal, selection(self.root, model))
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
            self.sources(selection(self.root))["target"]["revision"],
            "b" * 40,
        )
        self.refuses(
            "someone/package is a Splash package, which Splash no longer loads; "
            "serve the MLX model of its family instead: splash serve --model "
            "mlx-community/Qwen3.8-27B-4bit",
            selection(self.root, "someone/package", language_only=False),
        )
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
        self.refuses(
            re.escape(
                "someone/package is a Splash package, which Splash no longer loads "
                f"(its files in {(self.cache / 'models--someone--package').resolve()} "
                "can be deleted); serve the MLX model of its family instead: "
                "splash serve --model mlx-community/Qwen3.6-35B-A3B-4bit"
            ),
            chosen,
        )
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
            # A quantization method the images do not load is refused by name.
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
                self.refuses(refusal, selection(self.root, f"someone/{name}"))
                self.assertEqual(fake.downloads, [f"someone/{name}/config.json"])
        # MLX writes both keys; Model Optimizer and compressed-tensors one alone.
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
            # MLX writes false for a module it leaves unquantized.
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
        # Only where as stored they pass the engine's automatic budget on this Mac.
        gib = 2**30
        # Two BF16 releases as the engine plans them.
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
        # The budgets of a 64, 48 and 36 GB Mac.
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
            # Mistral 5 Nano's IQ3_XXS, which auto makes 12 MB less.
            {
                "family": "NemoChonk-Nano-95B-A7B",
                "quantizable_weights": True,
                "weight_bytes": {"original": 37_338_742_784, "auto": 37_326_553_088},
                "memory_budget_bytes": on_36,
            },
            moe,
            {"family": DENSE.name, "memory_budget_bytes": on_36},
        ):
            self.assertIsNone(upstream.weights_note(checked))

    def test_a_stop_ends_the_reads_of_a_checkpoint_s_headers_at_once(self):
        # Not once each read in flight ends: the app kills the installer 5 s on.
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

        # A background job inherits SIGINT ignored.
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
        signal.signal(signal.SIGINT, signal.default_int_handler)
        interrupter = threading.Thread(target=interrupt)
        interrupter.start()
        begun = time.monotonic()
        with self.assertRaises(KeyboardInterrupt):
            upstream.safetensors_headers(Stalled(), Stalled.files, self.root)
        self.assertLess(time.monotonic() - begun, 2)
        interrupter.join()

    def test_an_engine_that_cannot_check_a_model_is_named(self):
        # Or one built before the check, which refuses the command line (EX_USAGE).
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
                # A text-only checkpoint lacks only the processor.
                self.assertEqual(
                    "use --language-only to serve text only" in str(refused.exception),
                    missing == "preprocessor_config.json",
                )
                self.assertEqual(
                    "preprocessor_config.json or processor_config.json"
                    in str(refused.exception),
                    missing == "preprocessor_config.json",
                )
                # Its family says whether it needs a processor.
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
        self.refuses(
            "no supported model",
            selection(self.root, "user/custom", language_only=False),
        )

    def test_a_release_in_its_maker_s_format_names_the_models_made_from_it(self):
        fake = FakeHub(self, self.cache)

        def release(root):
            root.mkdir(parents=True)
            for name in ("params.json", "tekken.json", "consolidated.safetensors"):
                (root / name).write_text("{}")

        named = "of this name: .*-GGUF:UD-IQ2_XXS from 36 GB of memory"
        for name, refusal in (
            ("mistralai/NemoChonk-Nano-95B-A7B-Preview", named),
            ("user/custom", "must come from the target repository$"),
        ):
            with self.subTest(name=name):
                fake.publish(name, "a" * 40, release)
                with self.assertRaisesRegex(models.ModelError, refusal):
                    self.prepare(selection(self.root, name))
                self.assertEqual(fake.downloads, [])

    def test_a_draft_that_ships_its_mask_embedding_installs_it(self):
        # A release may ship its mask token's embedding beside its weights.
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
        # Its text configuration is checked first.
        del shards["vision_tower.blocks.0.attn.qkv.weight"]
        fake.publish("someone/text-model", "b" * 40, target)

        def text_conversion(root):
            target(root)
            config = json.loads((root / "config.json").read_text())
            del config["vision_config"]
            (root / "config.json").write_text(json.dumps(config))

        fake.publish("someone/text-conversion", "c" * 40, text_conversion)
        for model in ("someone/text-model", "someone/text-conversion"):
            with self.subTest(model=model):
                self.refuses(
                    "no vision tower; use --language-only",
                    selection(self.root, model, language_only=False),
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
            with self.subTest(model=model):
                self.refuses(
                    f"missing or unsupported shards: {shard}; use --language-only",
                    selection(self.root, model, language_only=False),
                    models.VisionError,
                )
        self.assertNotIn(
            "someone/no-tower-shard/model-00001-of-00002.safetensors", fake.downloads
        )

    def test_a_quantized_tower_binds_or_is_refused_before_any_download(self):
        # The fixtures' files are headers alone.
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
        second = "model-00002-of-00002.safetensors"
        for model, build, shard in (
            ("someone/mlx-lm", indexed("visual.", ".scales"), second),
            ("someone/mlx-vlm", indexed("vision_tower.", ".scales"), second),
            ("someone/single", single, "model.safetensors"),
            ("someone/mlx-lm-bf16", indexed("visual.", None), second),
        ):
            with self.subTest(model=model):
                fake.publish(model, "a" * 40, build)
                chosen = selection(self.root, model, language_only=False)
                self.prepare(chosen)
                self.assertEqual(
                    [p.name for p in (chosen.link / "vision").iterdir()], [shard]
                )
                record = assembly.verify(chosen.link)
                self.assertEqual("tower_sources" in record, "bf16" not in model)
        for model, build, tensor, shard in (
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
        ):
            with self.subTest(model=model):
                fake.publish(model, "a" * 40, build)
                self.refuses(
                    f"^its vision tower: the vision tower is quantized "
                    f"\\({re.escape(tensor)} in {re.escape(shard)}\\); preparation "
                    "reads BF16, F16, F32 or MLX affine vision weights; use "
                    "--language-only to serve text only$",
                    selection(self.root, model, language_only=False),
                    models.VisionError,
                )
                weights = [d for d in fake.downloads if d.endswith(".safetensors")]
                self.assertFalse([d for d in weights if d.startswith(model)])
        chosen = selection(self.root, "someone/model-optimizer", language_only=True)
        self.prepare(chosen)
        self.assertEqual(
            sorted(p.name for p in (chosen.link / "target").iterdir()),
            ["model-00001-of-00002.safetensors"],
        )
        self.assertNotIn(
            "someone/model-optimizer/model-00002-of-00002.safetensors", fake.downloads
        )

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
        self.refuses("unsupported file name", selection(self.root))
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
        self.refuses(
            "no vision tower", selection(self.root, "someone/text", language_only=False)
        )
        # Its header was read by range requests, not a download.
        self.assertNotIn("someone/text/model.safetensors", fake.downloads)
        self.assertIn("someone/text/model.safetensors", fake.range_reads)

    def test_a_text_only_familys_mlx_target_installs_without_language_only(self):
        _, chosen = self.installed(target=FLINT, language_only=False)
        record = json.loads((chosen.link / "model.json").read_text())
        self.assertEqual(
            (record["family"], record["target_format"], record["vision_format"]),
            ("Flint", "mlx-affine", "none"),
        )
        self.assertFalse((chosen.link / "vision").exists())

    def test_an_mlx_target_takes_its_tokenizer_from_tokenizer_compat(self):
        # Qwen4's release and checkpoints made of it keep a tiktoken one at their root.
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
        # Each file of its tokenizer is checked before its draft's downloads.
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
        # The release's commit never moves: the Hub is not asked for it.
        fake.requests.clear(), fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft_repo, None)])
        self.assertIn("is already installed", output)
        # Assembled again, it links the release's files from their snapshot.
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
        # From the installed snapshot, its own tiktoken tokenizer checked again.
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
        # In its vocabulary, its configuration or its remote code, or a file.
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
                self.refuses(
                    f"{refusal}.*; Splash does not load a tiktoken tokenizer",
                    selection(self.root, name),
                )
        self.assertNotIn((RELEASE.repo, RELEASE.revision), fake.requests)
        self.assertNotIn((DENSE.draft_repo, None), fake.requests)
        self.assertFalse([d for d in fake.downloads if d.startswith(DENSE.draft_repo)])

    def test_a_tiktoken_target_keeps_its_own_chat_template(self):
        # One that is not the release's is said.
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
        self.refuses(
            f"target repository {MODEL} holds only a tiktoken tokenizer "
            r"\(tiktoken.model\), which Splash does not load, and no "
            "tokenizer.json at its root or in tokenizer-compat/",
            selection(self.root),
        )

    def test_qwen4s_tokenizer_release_is_its_own(self):
        # The release Qwen4-35B-A3B's checkpoints take a tokenizer from is Qwen's.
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
        self.assertEqual(self.sources(chosen)["target"]["revision"], "b" * 40)
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft_repo, None)])
        self.assertNotIn(f"{DENSE.draft_repo}/model.safetensors", fake.downloads)
        self.assertEqual(pins(self.cache), sorted(["b" * 40, DRAFT_COMMIT]))

    def test_publishing_removes_what_no_installation_uses(self):
        fake, chosen = self.installed()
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
        fake, chosen = self.installed()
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
        self.assertEqual(self.sources(chosen)["target"]["revision"], "b" * 40)
        self.assertFalse(first.exists())
        self.assertTrue(all(path.is_file() for path in others))

    def test_what_collection_cannot_remove_leaves_the_update_published(self):
        fake, chosen = self.installed()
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
        self.assertEqual(self.sources(chosen)["target"]["revision"], "b" * 40)

    def test_unreachable_hub_starts_the_installed_assembly(self):
        fake, chosen = self.installed()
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
                # A Hub that did not answer for the target is not asked for the draft.
                self.assertEqual(fake.requests, [(MODEL, None)])

    def test_draft_model_none_is_refused_for_a_family_that_needs_one(self):
        fake = FakeHub(self, self.cache)
        fake.publish(
            "someone/my-favourite-model", "a" * 40, lambda p: mlx_target(p, MOE)
        )
        chosen = selection(
            self.root, "someone/my-favourite-model", draft_model=models.NO_DRAFT
        )
        with self.assertRaisesRegex(models.ModelError, "does not decode without"):
            self.prepare(chosen)

    def test_unreachable_hub_without_an_installation_is_the_error(self):
        """It answers 401 for a repository that is not there when anonymous."""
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
        """With no request of its own."""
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
        fake, pinned = self.installed(revision="a" * 40)
        self.prepare(selection(self.root))
        fake.requests.clear(), fake.downloads.clear()
        output, _ = self.prepare(pinned)
        self.assertIn("is already installed", output)
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            output, _ = self.prepare(selection(self.root))
        self.assertIn("is already installed", output)
        self.assertEqual((fake.requests, fake.downloads), ([], []))

    def test_a_family_this_release_renamed_is_assembled_again_without_a_request(self):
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
        # As the launcher runs it for every start.
        _, chosen = self.installed()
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
        fake, chosen = self.installed()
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
        fake, chosen = self.installed()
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
        self.refuses("timed out", selection(self.root, revision="c" * 40))

    def test_json_past_the_reader_s_bounds_is_refused_as_unreadable(self):
        """Python 3.14 recurses as deep as its stack holds."""
        unreadable = ("1" * 5000, "[" * 1_000_000 + "]" * 1_000_000)
        fake, chosen = self.installed()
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
        fake, chosen = self.installed()
        fake.publish(DENSE.draft_repo, "e" * 40, lambda p: draft_dir(p, DENSE))
        fake.requests.clear(), fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertIn(
            f"{DENSE.draft_repo} moved from {DRAFT_COMMIT[:12]} to {'e' * 12}", output
        )
        self.assertEqual(
            self.sources(chosen),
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
        # It holds while the draft's branch moves and the target follows its own.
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
            self.sources(chosen),
            {
                "target": {"repo": MODEL, "revision": "b" * 40},
                "draft": {"repo": DENSE.draft_repo, "revision": "e" * 40},
            },
        )

    def test_a_draft_revision_may_name_a_commit_of_a_former_draft(self):
        """One the family's own draft lacks, looked for in the former one's."""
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
                self.sources(chosen)["draft"],
                {"repo": former, "revision": "b" * 40},
            )
        fake.requests.clear()
        output, _ = self.prepare(offline)
        self.assertEqual(fake.requests, [(repo, None)])
        self.assertNotIn("Could not reach the Hub", output)
        # A commit that neither holds is refused as one the family's lacks.
        self.refuses(
            f"cannot resolve {own}: .*Revision Not Found",
            selection(self.root, repo + ":Q2_0", draft_revision="c" * 40),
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
            self.sources(chosen)["draft"],
            {"repo": DENSE.draft_repo, "revision": DRAFT_COMMIT},
        )
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft_repo, None)])
        # Its pin of the repository it no longer links goes; the other's stays.
        self.assertEqual(pins(self.cache), sorted(["a" * 40, "c" * 40, DRAFT_COMMIT]))

    def test_a_draft_the_hub_cannot_resolve_keeps_the_installed_one(self):
        fake, chosen = self.installed()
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
            self.sources(chosen)["draft"]["revision"],
            DRAFT_COMMIT,
        )
        self.assertEqual(fake.downloads, [])

    def move_target_and_draft(self, build_draft, failing_revision=None):
        """The warnings of a start whose target and draft have moved."""
        fake, chosen = self.installed()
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
            self.sources(chosen),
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
        # JSON's true equals 1 in Python; the engine takes no boolean for a number.
        layers = [True, 6, 11, 16, 22, 27, 32, 37]
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: mlx_target(p, MOE))
        fake.publish(
            MOE.draft_repo,
            DRAFT_COMMIT,
            lambda p: draft_dir(p, MOE, **{"dflash_config.target_layer_ids": layers}),
        )
        self.refuses(
            f"draft configuration is incompatible with {MOE.name}: draft config "
            "target_layer_ids 0 must be a number$",
            selection(self.root),
        )
        self.assertEqual(
            fake.downloads, [f"{MODEL}/config.json", f"{MOE.draft_repo}/config.json"]
        )

    def test_a_moved_hub_cache_starts_the_installation_it_links(self):
        # HF_HUB_CACHE may name another folder than the one it was built from.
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
        fake, chosen = self.installed()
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
        # From the snapshot the installation links, wherever HF_HUB_CACHE points now.
        fake, chosen = self.installed()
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
        fake, chosen = self.installed()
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
        self.assertEqual(self.sources(chosen)["draft"]["revision"], DRAFT_COMMIT)
        self.assertEqual(list(moved.iterdir()), [])

    def test_an_incompatible_draft_is_refused_with_the_right_one_named(self):
        fake_hub(self, self.cache)
        local = draft_dir(self.root / "draft", DENSE, hidden_size=2048)
        self.refuses(
            "draft configuration is incompatible with Qwen3.8-27B: draft config "
            "hidden_size mismatch: checkpoint 2048, runtime 5120; with no draft "
            f"chosen, Splash uses {DENSE.draft_repo}$",
            selection(self.root, draft_model=str(local)),
        )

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
        self.assertEqual(self.sources(chosen)["target"]["revision"], "b" * 40)

    @staticmethod
    def remove(chosen):
        """upstream.remove's bytes freed, its output kept quiet."""
        with contextlib.redirect_stdout(io.StringIO()):
            return upstream.remove(chosen)

    def run_installer(self, *arguments, language_only=True):
        """models.main's status, JSON events and warnings."""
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
        # Two models of one family share its draft, which goes with the last.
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
        # Another tool's download, a blob no snapshot names and a partial file stay.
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
        # A commit that changed only its README shares every blob.
        fake, chosen = self.installed()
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
        _, chosen = self.installed()
        # A server holds it: refused, and left whole.
        _, held = assembly.hold(chosen.link)
        with self.assertRaisesRegex(models.ModelError, "is being served"):
            self.remove(chosen)
        held.close()
        assembly.verify(chosen.link)
        # A pin without a record, as an earlier release wrote, keeps the snapshot.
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
        # They go with the assembly once its server stops.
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
        # A pin in a held assembly's name is this root's own.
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
        # One on a disk that is not mounted keeps its files.
        fake_hub(self, self.cache)
        disks = self.disks()
        away = selection(disks / "SSD/data")
        checkout = selection(self.root / "checkout")
        app = selection(self.root / "app")
        for each in (away, checkout, app):
            self.prepare(each)
        size = blob_bytes(self.cache)
        record = pin_owners(self.cache) / hub.pin_owner(checkout.link)
        written = json.loads(record.read_text())
        shutil.rmtree(self.root / "checkout")
        record.write_text(json.dumps(written | {"volume": "former"}))
        unmounted = (disks / "SSD").rename(self.root / "unmounted")
        self.assertEqual(self.remove(app), 0)
        unmounted.rename(disks / "SSD")
        self.assertEqual(self.remove(away), size)
        self.assertEqual(pins(self.cache), [])
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_a_disk_that_is_away_keeps_its_own_models_files_alone(self):
        fake, disks = fake_hub(self, self.cache), self.disks()
        away = selection(disks / "SSD/data")
        other = selection(self.root / "app", "owner/other")
        fake.publish("owner/other", "a" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(away)
        self.prepare(other)
        size = blob_bytes(self.cache, "owner/other")
        unmounted = (disks / "SSD").rename(self.root / "unmounted")
        fake.publish("owner/other", "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(other)
        self.assertFalse(fake.snapshot("owner/other", "a" * 40).exists())
        self.assertEqual(self.remove(other), size)
        self.assertFalse((self.cache / hub.folder_name("owner/other")).exists())
        unmounted.rename(disks / "SSD")
        assembly.verify(away.link, full=True)

    def disks(self):
        """The folder of disks, where every folder is one disk by the name it has now."""
        disks = self.root.resolve() / "Volumes"

        def volume(path):
            there = path.is_relative_to(disks) and path.relative_to(disks).parts[:1]
            return "disk" if there and (disks / there[0]).exists() else "boot"

        for name, value in (("VOLUMES", disks), ("_volume", volume)):
            self.enterContext(mock.patch.object(hub, name, value))
        return disks

    def test_a_disk_mounted_under_another_name_keeps_and_frees_its_models(self):
        fake, disks = fake_hub(self, self.cache), self.disks()
        app = selection(self.root / "app")
        self.prepare(selection(disks / "SSD/data"))
        self.prepare(app)
        renamed = selection((disks / "SSD").rename(disks / "SSD 1") / "data")
        # No model started there yet: its pins stay too.
        self.assertEqual(self.remove(app), 0)
        self.assertEqual(pins(self.cache), sorted(["a" * 40, DRAFT_COMMIT]))
        assembly.verify(renamed.link, full=True)
        # A start there pins in their stead.
        self.prepare(renamed)
        self.assertEqual(pins(self.cache), sorted(["a" * 40, DRAFT_COMMIT]))
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(renamed)
        self.assertFalse(fake.snapshot(MODEL, "a" * 40).exists())
        # Back under its first name, where none started since.
        self.prepare(app)
        back = selection((disks / "SSD 1").rename(disks / "SSD") / "data")
        self.assertEqual(self.remove(app), 0)
        self.assertEqual(pins(self.cache), sorted(["b" * 40, DRAFT_COMMIT]))
        size = blob_bytes(self.cache)
        self.assertEqual(self.remove(back), size)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_a_removal_on_a_renamed_disk_frees_what_it_alone_linked(self):
        # Two variants at one commit, neither started since.
        fake, disks = FakeHub(self, self.cache), self.disks()
        fake.publish("owner/model", "a" * 40, gguf_variants)
        fake.publish(MOE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, MOE))
        for variant in ("Q4_K_M", "Q8_0"):
            self.prepare(selection(disks / "SSD/data", f"owner/model:{variant}"))
        (disks / "SSD").rename(disks / "SSD 1")
        self.remove(selection(disks / "SSD 1/data", "owner/model:Q4_K_M"))
        left = listing(fake.snapshot("owner/model", "a" * 40))
        self.assertEqual(left, ["model-Q8_0.gguf"])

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
        # It pins before it publishes its link, and records whose the pins are after.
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
        # As where macOS keeps the app out: nothing shows what that root links.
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
        # Only the record of its links (hub.record_owner) names its models root.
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
        # The app's models root counts without a record, as an earlier release left it.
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
        # A path only named like a Hub snapshot is a models root.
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
        """A case-insensitive volume finds the link in any case."""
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
        # What a removal frees by the link's own spelling throughout.
        freed = self.remove(chosen)
        self.prepare(chosen)
        # A start by the other spelling, then a removal by the link's own.
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.prepare(other)
        self.assertEqual(self.remove(chosen), freed)
        # A removal by the other spelling.
        self.prepare(chosen)
        self.assertEqual(self.remove(other), freed)
        # An update by the other spelling keeps the name the volume lists.
        self.prepare(chosen)
        fake.publish(other.repo_id, "e" * 40, vision_target)
        self.prepare(other)
        self.assertEqual(self.remove(chosen), freed)
        self.assertEqual(pins(self.cache), [])

    def test_a_models_root_s_pins_by_its_given_spelling_stay_its_own(self):
        """An earlier release named them by a spelling the folders do not list."""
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
        # An update through it retires the pins of the commit before as its own.
        self.prepare(given)
        named_as_earlier()
        fake.publish(MODEL, "e" * 40, vision_target)
        self.prepare(given)
        model = "models--" + MODEL.replace("/", "--")
        self.assertEqual(list(self.cache.glob(f"{model}/refs/splash/*/{'d' * 40}")), [])
        self.assertEqual(list(fake.snapshot(MODEL, "d" * 40).glob("*.safetensors")), [])

    def test_a_model_linked_by_path_is_removed_from_a_renamed_folder(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root / "data")
        self.prepare(chosen)
        link_by_path(chosen.link)
        (self.root / "data").rename(self.root / "renamed")
        self.remove(selection(self.root / "renamed"))
        self.assertEqual(blob_bytes(self.cache), 0)

    def test_removing_a_model_takes_its_selections_without_one_of_its_own(self):
        fake_hub(self, self.cache)
        for options in ({}, {"revision": "a" * 40}):
            self.prepare(selection(self.root, **options))
        plain = selection(self.root, language_only=False)
        size = blob_bytes(self.cache)
        # Another spelling is another installation where no link says otherwise.
        with self.assertRaisesRegex(models.ModelError, "is not installed in"):
            self.remove(selection(self.root, MODEL.upper(), language_only=False))
        self.assertEqual(self.remove(plain), size)
        self.assertEqual(models.selection_links(plain.models_root), [])
        with self.assertRaisesRegex(models.ModelError, "is not installed in"):
            self.remove(plain)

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

    def test_a_removal_during_a_download_leaves_what_that_links(self):
        # The draft both models take, and the table ISTA's builds share.
        fake = fake_hub(self, self.cache)
        fake.publish("owner/other", "b" * 40, lambda p: mlx_target(p, DENSE))

        def builds(root):
            ista_qwen4(root)
            first = (root / ISTA_FIRST).read_bytes()
            (root / ISTA_FIRST.replace("IQ3_XXS", "IQ2_S")).write_bytes(first + b"\0")

        fake.publish(ISTA, "a" * 40, builds)
        fetch = fake.fetch
        draft, table = DENSE.draft_repo + "/model.safetensors", ISTA_TABLES["BF16"]
        for removed, model, last, shared in (
            (MODEL, "owner/other", "model.safetensors", draft),
            (ISTA + ":IQ2_S", ISTA + ":IQ3_XXS", ISTA_FIRST, f"{ISTA}/{table}"),
        ):
            first, other = selection(self.root, removed), selection(self.root, model)
            self.prepare(first)
            self.assertIn(shared, fake.downloads)
            fake.downloads.clear()

            def removal_first(repo_id, name, *arguments):
                if name == last and repo_id == other.repo_id and first.link.exists():
                    self.assertGreater(self.remove(first), 0)
                return fetch(repo_id, name, *arguments)

            with (
                self.subTest(model=model),
                mock.patch.object(fake, "fetch", removal_first),
            ):
                self.prepare(other)
                self.assertFalse(first.link.is_symlink())
                assembly.verify(other.link, full=True)
                self.assertNotIn(shared, fake.downloads)
                kept = list((self.root.resolve() / "models/.resolved").iterdir())
                self.assertEqual(kept, [other.link.resolve()])
                self.remove(other)
                self.assertEqual(blob_bytes(self.cache), 0)

    def test_a_file_that_goes_during_a_download_says_to_run_it_again(self):
        # Another tool heeds no record of Splash's; the failure leaves none.
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        fetch = fake.fetch

        def draft_gone(repo_id, name, *arguments):
            if name == "model.safetensors" and repo_id == MODEL:
                shutil.rmtree(self.cache / hub.folder_name(DENSE.draft_repo))
            return fetch(repo_id, name, *arguments)

        with mock.patch.object(fake, "fetch", draft_gone):
            self.refuses("is gone: run this again", chosen)
        self.assertEqual(list((self.root / "models/.resolved").iterdir()), [])
        self.prepare(chosen)
        assembly.verify(chosen.link, full=True)

    def test_an_update_frees_the_earlier_commits_files_only_it_fetched(self):
        fake, chosen = self.installed()
        earlier = fake.snapshot(MODEL, "a" * 40)
        self.assertTrue(earlier.exists())
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(chosen)
        self.assertFalse(earlier.exists())

    def test_an_update_takes_no_file_it_read_for_another_tools(self):
        # The manifest, the shard index and the processor, or a tiktoken tokenizer, which
        # no assembly links.
        fake = fake_hub(self, self.cache)
        release = families.named("Qwen4-35B-A3B").tokenizer_release
        tokenizer = {name: name.encode() for name, _ in release.files}
        digests = {n: hashlib.sha256(c).hexdigest() for n, c in tokenizer.items()}
        borrowing(self, release=dataclasses.replace(RELEASE, files=(*digests.items(),)))
        fake.publish(RELEASE.repo, RELEASE.revision, tokenizer_release)

        def target(path):
            vision_target(path)
            (path / "manifest.json").write_text("{}")

        def tiktoken(path):
            tiktoken_target(path, DENSE, dict.fromkeys(TIKTOKEN_FILES) | tokenizer)

        processed = [
            "manifest.json",
            "model.safetensors.index.json",
            "preprocessor_config.json",
        ]
        for publisher, text, files in (
            (target, False, processed),
            (tiktoken, True, sorted(tokenizer)),
        ):
            model = f"owner/{publisher.__name__}"
            fake.publish(model, "a" * 40, publisher)
            chosen = selection(self.root, model, language_only=text)
            self.prepare(chosen)
            earlier = fake.snapshot(model, "a" * 40)
            self.assertLess(set(files), set(listing(earlier)))
            fake.publish(model, "b" * 40, publisher)
            self.prepare(chosen)
            with self.subTest(model=model):
                self.assertEqual(listing(earlier), files)

    def test_an_update_leaves_whole_a_snapshot_another_tool_added_to(self):
        # A file Splash never fetches: another tool downloaded this commit too.
        fake = fake_hub(self, self.cache)
        fake.publish(
            MODEL,
            "a" * 40,
            lambda p: (mlx_target(p, DENSE) / "generation_config.json").touch(),
        )
        chosen = selection(self.root)
        self.prepare(chosen)
        fake.hf_hub_download(MODEL, "generation_config.json", revision="a" * 40)
        earlier = fake.snapshot(MODEL, "a" * 40)
        files = sorted(p.name for p in earlier.iterdir())
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(chosen)
        self.assertEqual(sorted(p.name for p in earlier.iterdir()), files)

    def test_an_update_a_server_defers_leaves_a_shared_snapshot_whole(self):
        # What updates replaced while held goes as they would have left it.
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
        # The Hub's scan refuses a reference to a missing commit.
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
        _, chosen = self.installed()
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
        """The server builds its grammars' table of it before the engine is Ready."""
        _, chosen = self.installed()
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

    def test_an_installation_of_no_dflash_draft_serves_its_targets_vocabulary(self):
        """A DSpark GGUF draft, or none, has no draft/config.json: the
        target's config.json (its text_config where it nests one) names the
        vocabulary."""
        for config, size in (
            ('{"vocab_size": 129280}', 129280),
            ('{"vocab_size": 1, "text_config": {"vocab_size": 248320}}', 248320),
        ):
            with self.subTest(config=config):
                root = self.root / f"draftless-{size}"
                (root / "draft").mkdir(parents=True)
                (root / "config.json").write_text(config)
                self.assertEqual(assembly.vocabulary(root), size)
        broken = self.root / "draftless-broken"
        broken.mkdir()
        (broken / "config.json").write_text("{}")
        with self.assertRaises(models.ModelError):
            assembly.vocabulary(broken)

    def test_a_recorded_path_that_climbs_out_of_its_snapshot_is_never_freed(self):
        fake, chosen = self.installed()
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
        fake, chosen = self.installed()
        earlier = fake.snapshot(MODEL, "a" * 40)
        (earlier / ".DS_Store").write_bytes(b"finder")
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(chosen)
        self.assertEqual([p.name for p in earlier.iterdir()], [".DS_Store"])

    def test_a_removal_cut_short_can_be_asked_for_again(self):
        # What the app lists goes last, so that it still lists the model.
        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "d" * 40, vision_target)
        plain = selection(self.root, language_only=False)
        text_only = selection(self.root)
        self.prepare(plain)
        self.prepare(text_only)
        pinned = selection(self.root, revision="d" * 40)
        self.prepare(pinned)
        links = [plain.link, text_only.link, pinned.link]
        with mock.patch.object(models, "selection_links", return_value=links):
            self.assertEqual(upstream._selections_of(plain), links[::-1])

    def test_a_download_the_disk_has_no_room_for_is_refused_for_the_whole_model(self):
        # The target's files count once, so that a second try does not stop again.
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
        _, chosen = self.installed()
        size = blob_bytes(self.cache)
        self.assertEqual(
            self.run_installer("remove"), (0, [{"event": "removed", "bytes": size}], "")
        )
        status, events, _ = self.run_installer("remove")
        self.assertEqual((status, [event["event"] for event in events]), (1, ["error"]))

    def test_a_removal_that_cannot_free_a_file_still_removes_the_model(self):
        # The model is removed all the same, with a warning.
        _, chosen = self.installed()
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
        # The app words a check for updates by it.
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
        # A draft that moved alone and cannot be fetched leaves the installed one: kept.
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
        _, chosen = self.installed()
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
        fake, chosen = self.installed()
        built = next((chosen.models_root / ".resolved").iterdir())
        (built / "tokenizer/tokenizer.json").unlink()
        fake.failure = httpx.ConnectTimeout("")
        fake.requests.clear()
        output, _ = self.prepare(chosen)
        self.assertIn("Reinstalling " + MODEL, output)
        # The commit the Hub cache holds for the draft stands in.
        self.assertEqual(fake.requests, [(MODEL, None)])
        self.assertEqual(
            self.sources(chosen)["draft"],
            {"repo": DENSE.draft_repo, "revision": DRAFT_COMMIT},
        )

    def test_damaged_assembly_is_rebuilt(self):
        fake, chosen = self.installed()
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
        # Its files' change times move, their content, size and modification time stay.
        _, chosen = self.installed()
        built = chosen.link.resolve()
        record = assembly.verify(chosen.link)
        for entry in record["files"].values():
            change_attributes(Path(entry["path"]))
        self.assertEqual(assembly.verify(chosen.link), record)
        output, _ = self.prepare(chosen)
        self.assertIn("is already installed", output)
        self.assertEqual(chosen.link.resolve(), built)

    def test_a_first_install_takes_metadata_whose_attributes_change_meanwhile(self):
        # Between their record and the check of the assembly built.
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

    def test_verify_rejects_a_record_of_another_shape(self):
        _, chosen = self.installed()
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
            lambda r: r.update(tower_sources=2),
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

    def test_damaged_references_are_written_again(self):
        _, chosen = self.installed()
        references = [
            *self.cache.glob("*/refs/main"),
            *self.cache.glob("*/refs/splash/*/*"),
            *pin_owners(self.cache).iterdir(),
        ]
        sound = [reference.read_bytes() for reference in references]
        self.assertGreater(len(sound), 4)
        for damage in (b"", bytes(40), b"\xff" * 40):
            with self.subTest(damage):
                for reference in references:
                    reference.write_bytes(damage)
                with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
                    self.prepare(chosen)
                self.prepare(chosen)
                self.assertEqual([each.read_bytes() for each in references], sound)

    def test_a_tiktoken_target_s_tokenizer_check_is_not_its_branch_s_record(self):
        """The tokenizer files a check reads are no download of the weights."""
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
        self.refuses("tiktoken.model is not", selection(self.root / "two"))
        self.assertIn("tiktoken.model", listing(fake.snapshot(MODEL, "b" * 40)))
        refs = self.cache / hub.folder_name(MODEL) / "refs"
        self.assertEqual((refs / "main").read_text(), "a" * 40)
        offline = selection(self.root / "three")
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.prepare(offline)
        self.assertEqual(
            self.sources(offline)["target"],
            {"repo": MODEL, "revision": "a" * 40},
        )

    def test_offline_rebuild_uses_the_recorded_or_pinned_snapshot(self):
        fake, chosen = self.installed()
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
                self.sources(chosen)["target"]["revision"],
                "a" * 40,
            )
            # Its draft's default branch, at the commit the first start recorded.
            pinned = selection(self.root, revision="a" * 40)
            self.prepare(pinned)
            self.assertEqual(
                self.sources(pinned)["draft"],
                {"repo": DENSE.draft_repo, "revision": DRAFT_COMMIT},
            )
            self.refuses(
                f"cannot resolve {MODEL}: HF_HUB_OFFLINE is set; neither this "
                "installation nor the Hub cache records a commit for v2",
                selection(self.root, revision="v2"),
            )
        self.assertEqual(fake.requests, [])

    def test_offline_install_takes_the_default_branch_another_splash_recorded(self):
        """Never a commit installed for a --revision, nor for a branch named."""
        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE), branch="v2")
        self.prepare(selection(self.root / "checkout", revision="v2"))
        here = selection(self.root / "app")
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.refuses(
                f"cannot resolve {MODEL}: HF_HUB_OFFLINE is set; neither this "
                "installation nor the Hub cache records a commit for the "
                "default branch",
                here,
            )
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
                self.sources(here)["draft"],
                {"repo": DENSE.draft_repo, "revision": DRAFT_COMMIT},
            )
            self.refuses(
                f"cannot resolve {MODEL}: HF_HUB_OFFLINE is set; neither this "
                "installation nor the Hub cache records a commit for v2",
                selection(self.root / "other", revision="v2"),
            )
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


class DSparkDraftTest(unittest.TestCase):
    """DeepSeek-V4.1-Flash's DSpark drafts: the one dspark*.gguf file of a
    repository, or a --draft-model GGUF whatever its name, linked as
    draft/<name>.gguf."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.target = types.SimpleNamespace(
            family=families.named("DeepSeek-V4.1-Flash")
        )

    def files(self, *names):
        paths = {}
        for name in names:
            (self.root / name).write_bytes(b"GGUF")
            paths[name] = self.root / name
        return paths

    def test_a_repository_installs_its_one_dspark_gguf(self):
        paths = self.files("dspark-Model-Q8_0.gguf", "Model-Q4_K_M.gguf", "config.json")
        repo = hub.Repository("unsloth/Model-GGUF", "a" * 40, set(paths), paths)
        self.assertEqual(
            upstream.draft_files(repo, self.target),
            {"draft/dspark-Model-Q8_0.gguf": paths["dspark-Model-Q8_0.gguf"]},
        )

    def test_a_repository_of_none_or_several_is_refused(self):
        for names in (("Model-Q4_K_M.gguf",), ("dspark-a.gguf", "DSpark-b.gguf")):
            paths = self.files(*names)
            repo = hub.Repository("unsloth/Model-GGUF", "a" * 40, set(paths), paths)
            with (
                self.subTest(names=names),
                self.assertRaisesRegex(
                    models.ModelError, "does not hold one DSpark GGUF"
                ),
            ):
                upstream.draft_files(repo, self.target)

    def test_a_local_gguf_is_the_draft_whatever_its_name(self):
        path = self.files("my-draft.gguf")["my-draft.gguf"]
        repo = hub.Repository.local_draft(path)
        self.assertEqual(
            upstream.draft_files(repo, self.target), {"draft/my-draft.gguf": path}
        )

    def test_a_release_drafts_with_its_own_drafter(self):
        family = self.target.family
        for target, draft in (
            (
                "AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",
                "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
            ),
            (
                "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF",
                "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
            ),
            (
                "someone/deepseek-v4.1-flash-1214-gguf",
                "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
            ),
            ("someone/DeepSeek-V4.1-Flash-GGUF", None),
        ):
            with self.subTest(target=target):
                self.assertEqual(
                    families.release_draft(family, target).draft_repo, draft
                )
        qwen = families.named("Qwen4-35B-A3B")
        self.assertIs(
            families.release_draft(qwen, "AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF"),
            qwen,
        )

    def test_a_start_without_draft_model_resolves_its_releases_drafter(self):
        """Without --draft-model a 1214 target asks for the 1214 drafter; with
        --draft-model none, and for a target of no known release, it decodes
        without one, as before."""
        asked = []

        def resolve(name, *args, **kwargs):
            asked.append(name)
            return hub.Repository(name, "a" * 40, frozenset())

        def target(name):
            return types.SimpleNamespace(
                name=name, listed=True, unreachable_reason=None, unreachable_kind=None
            )

        def selection(draft_model=None):
            return types.SimpleNamespace(
                draft_model=draft_model, draft_revision=None, revision=None, link=None
            )

        family = self.target.family
        with mock.patch.object(hub.Repository, "resolve", side_effect=resolve):
            draft = upstream._resolve_draft(
                family,
                selection(),
                None,
                target("AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"),
            )
            self.assertEqual(draft.name, "unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
            self.assertEqual(asked, ["unsloth/DeepSeek-V4.1-Flash-1214-GGUF"])
            for chosen, name in (
                (models.NO_DRAFT, "AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"),
                (None, "someone/DeepSeek-V4.1-Flash-GGUF"),
            ):
                with self.subTest(draft_model=chosen, target=name):
                    self.assertIs(
                        upstream._resolve_draft(
                            family, selection(chosen), None, target(name)
                        ),
                        upstream.NO_DRAFT,
                    )
        self.assertEqual(len(asked), 1)

    def test_draft_model_keeps_the_name_of_a_link_to_a_blob(self):
        # A Hub cache's snapshot links each file to its blob, which has no
        # .gguf name.
        blob = self.root / ("b" * 64)
        blob.write_bytes(b"GGUF")
        link = self.root / "dspark-Model-Q8_0.gguf"
        link.symlink_to(blob)
        with contextlib.chdir(self.root):
            self.assertEqual(
                models.parse_draft_model("dspark-Model-Q8_0.gguf"), str(link)
            )
        self.assertEqual(
            hub.Repository.local_draft(link).files, {"dspark-Model-Q8_0.gguf"}
        )


if __name__ == "__main__":
    unittest.main()

"""Hy4 IQ2_AH's real split header shapes, with a small synthetic BPE alphabet."""

import contextlib
import io
import json
import string
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tokenizers import pre_tokenizers
from transformers import AutoTokenizer

from dev.tests import fixture_files
from dev.tests.installer_fixtures import (
    CONFIGS,
    FakeHub,
    fixture,
    selection,
    tensor_table,
    write_target,
)
from install import assembly, families, gguf, hub, local, models, upstream

FIXTURE = CONFIGS / "hy4-flash"
CHAT_TEMPLATE = (CONFIGS.parent / "chat_templates/hy4.jinja").read_text()
VOCABULARY = 120832


def header_values(suffix="6124c78e"):
    values = json.loads((FIXTURE / "gguf-metadata.json").read_text())
    # The generic fixture writer encodes whole numbers unsigned. Sampling
    # defaults are exercised through the installed family.
    del values["general.sampling.top_k"]
    tokens = [f"[base{index}]" for index in range(VOCABULARY)]
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet()) + ["12", "123"]
    tokens[: len(alphabet)] = alphabet
    types = [gguf.NORMAL_TOKEN] * VOCABULARY
    for token_id, (token, token_type) in json.loads(
        (FIXTURE / "chat-tokens.json").read_text()
    ).items():
        tokens[int(token_id)] = token.replace("6124c78e", suffix)
        types[int(token_id)] = token_type
    return values | {
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": ["1 2", "12 3"],
        "tokenizer.chat_template": CHAT_TEMPLATE.replace("6124c78e", suffix),
    }


def projector_header():
    """AngelSlim's mmproj-Hy4-flash-bf16.gguf's: its metadata and tensors."""
    kinds = {name: kind for kind, name in gguf.TENSOR_TYPES.items()}
    values = json.loads((FIXTURE / "mmproj-metadata.json").read_text())
    # The fixture writer encodes whole numbers unsigned.
    del values["general.sampling.top_k"]
    shapes = json.loads((FIXTURE / "mmproj-tensors.json").read_text())
    return values, [
        (name, extent, kinds[kind], b"") for name, (kind, extent) in shapes.items()
    ]


def write_dfly(path):
    """A DFly2 draft's GGUF at path: a header naming its architecture, which
    the installer chooses it by (upstream.hy4_dfly_files)."""
    return fixture_files.write_gguf(
        path, {"general.architecture": upstream.HY4_DFLY_ARCHITECTURE}
    )


def tokenizer(root, suffix="6124c78e"):
    path = fixture_files.write_gguf(
        root / "tokenizer-fixture.gguf", header_values(suffix)
    )
    metadata = gguf.Metadata(path)
    for relative, data in gguf.tokenizer_files(metadata).items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)


class Hy4GgufTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def split_headers(self, directory):
        """The IQ2_AH split's two headers in directory, first part first."""
        kinds = {name: kind for kind, name in gguf.TENSOR_TYPES.items()}
        shapes = json.loads((FIXTURE / "gguf-tensors.json").read_text())
        table_name = "per_layer_token_embd.weight"
        tensors = [
            (name, extent, kinds[kind], b"")
            for name, (kind, extent) in shapes.items()
            if name != table_name
        ]
        prefix = "Hy4-flash-IQ2_AH"
        directory.mkdir()
        first = fixture_files.write_gguf(
            directory / f"{prefix}-00001-of-00002.gguf", header_values(), tensors
        )
        last = fixture_files.write_gguf(
            directory / f"{prefix}-00002-of-00002.gguf",
            {"split.no": 1, "split.count": 2, "split.tensors.count": len(shapes)},
            [(table_name, shapes[table_name][1], kinds["F8_E4M3"], b"")],
        )
        return first, last

    def test_installer_derives_trunk_config_from_the_split(self):
        headers = self.root / "headers"
        first, last = self.split_headers(headers)
        first_header, last_header = (
            gguf.Metadata(path, tensors=True) for path in (first, last)
        )
        # Its last part, the Engram table alone, describes no model.
        with self.assertRaises(models.ModelError):
            gguf.model_config(last_header)
        config = gguf.model_config(first_header)
        self.assertEqual(config, json.loads((FIXTURE / "config.json").read_text()))
        text = config["text_config"]
        self.assertEqual(text["num_hidden_layers"], 42)
        self.assertEqual(text["attention_heads_by_layer"][:4], [32, 32, 64, 64])
        self.assertEqual(text["mlp_only_layers"], [0])
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(config))
        self.assertEqual(
            upstream.check_model("gguf", "none", config_path, headers=headers),
            families.named("Hy4-flash"),
        )

    def test_published_projector_serves_images(self):
        """AngelSlim's mmproj-Hy4-flash-bf16.gguf (the fixture holds its
        header, as dev/tools/hy4_mmproj_gguf.py also writes it) is chosen from
        the target's repository, or named with --mmproj, and gives the
        tower's configuration; --language-only leaves it out."""
        values, tensors = projector_header()
        first, last = self.split_headers(self.root / "repo")
        name = "mmproj-Hy4-flash-bf16.gguf"
        projector = fixture_files.write_gguf(self.root / "repo" / name, values, tensors)
        header, precision, _ = upstream.read_projector(
            hub.Repository.local_files("p", {name: projector}), name
        )
        self.assertEqual(precision, "BF16")
        self.assertEqual(
            gguf.vision_config(header),
            {
                "num_hidden_layers": 27,
                "hidden_size": 1152,
                "num_attention_heads": 16,
                "intermediate_size": 4304,
                "out_hidden_size": 3072,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "max_image_size": 2048,
                "num_channels": 3,
                "hidden_act": "gelu",
                "projector_type": "rmsnorm_mlp_adapter",
                "temporal_patch_size": 1,
            },
        )
        hy4 = families.named("Hy4-flash")
        processor = gguf.processor_config(header)
        upstream._validate_processor(processor, hy4)
        # Each family's tower takes its own preprocessing alone: Hy4's one
        # temporal slice and pixel bounds are refused for Qwen's, and Qwen's
        # two slices for Hy4's.
        qwen = families.named("Qwen3.6-35B-A3B")
        qwen_processor = processor | {"temporal_patch_size": 2}
        upstream._validate_processor(qwen_processor, qwen)
        for config, family in ((processor, qwen), (qwen_processor, hy4)):
            with (
                self.subTest(family=family.name),
                self.assertRaisesRegex(models.ModelError, "unsupported vision"),
            ):
                upstream._validate_processor(config, family)
        repo = hub.Repository.local_files(
            "AngelSlim/Hy4-flash-GGUF",
            {path.name: path for path in (first, last, projector)},
        )
        parts = [first.name, last.name]
        for language_only in (False, True):
            with self.subTest(language_only=language_only):
                scratch = self.root / f"scratch-{language_only}"
                scratch.mkdir()
                target = upstream.gguf_target(
                    repo,
                    parts,
                    scratch,
                    projector=None if language_only else upstream.select_vision,
                )
                self.assertEqual(target.family, families.named("Hy4-flash"))
                config = json.loads(target.config.read_text())
                self.assertEqual(
                    target.vision_format, "none" if language_only else "gguf"
                )
                self.assertEqual("vision_config" in config, not language_only)
                self.assertEqual(
                    target.files.get("vision/mmproj.gguf"),
                    None if language_only else name,
                )

    def alternate_gguf(self, root, case, changes=None):
        """The headers of case, one of alternate-ggufs.json's variants, in
        root, by its files' names in split order; changes replace values of
        its first header's metadata."""
        fixtures = json.loads((FIXTURE / "alternate-ggufs.json").read_text())
        shapes = {
            name: shape
            for name, (_, shape) in json.loads(
                (FIXTURE / "gguf-tensors.json").read_text()
            ).items()
        }
        names = sorted(shapes)
        kinds = {name: kind for kind, name in gguf.TENSOR_TYPES.items()}
        codes = dict(
            zip(
                string.digits + string.ascii_letters,
                (kinds[name] for name in fixtures["format_types"]),
            )
        )
        root.mkdir(parents=True)
        # A GGUF without the MTP block states the trunk's 42 blocks alone.
        trunk = {} if case["nextn"] else fixtures["without_mtp_block"]
        metadata = header_values() | trunk.get("metadata", {}) | (changes or {})
        for key in trunk.get("remove_metadata", []):
            metadata.pop(key, None)
        split_count = len(case["parts"])
        tensor_count = sum(len(body) - body.count(".") for body in case["body"])
        paths = {}
        for part, (name, body) in enumerate(
            zip(case["parts"], case["body"], strict=True)
        ):
            split = {
                "split.no": part,
                "split.count": split_count,
                "split.tensors.count": tensor_count,
            }
            values = split if part else metadata | split
            path = root / Path(name).name
            tensors = [
                (tensor, shapes[tensor], codes[code], b"")
                for tensor, code in zip(names, body, strict=True)
                if code != "."
            ]
            paths[name] = fixture_files.write_gguf(path, values, tensors)
        return paths

    def alternate_case(self, repo, variant):
        """alternate-ggufs.json's variant of repo."""
        fixtures = json.loads((FIXTURE / "alternate-ggufs.json").read_text())
        return next(
            case
            for case in fixtures["variants"]
            if (case["repo"], case["variant"]) == (repo, variant)
        )

    def test_alternate_gguf_splits_and_formats(self):
        fixtures = json.loads((FIXTURE / "alternate-ggufs.json").read_text())
        family = families.named("Hy4-flash")
        for index, case in enumerate(fixtures["variants"]):
            with self.subTest(repo=case["repo"], variant=case["variant"]):
                root = self.root / str(index)
                paths = self.alternate_gguf(root, case)
                target = upstream.gguf_target(
                    hub.Repository.local_files(case["repo"], paths), list(paths), root
                )
                self.assertEqual(target.family, family)
                self.assertEqual(
                    upstream.uses_hy4_mtp(family, target.config, None),
                    bool(case["nextn"]),
                )
                self.assertFalse(upstream.uses_hy4_mtp(family, target.config, "none"))

    def test_tokenizer_has_no_implicit_bos(self):
        derived = tokenizer(self.root)
        self.assertEqual(derived.bos_token_id, 120000)
        self.assertEqual(derived.eos_token_id, 120025)
        self.assertEqual(
            derived.encode("1234"), derived.encode("1234", add_special_tokens=False)
        )
        self.assertEqual(derived.tokenize("1234"), ["123", "4"])

    def test_a_dfly_gguf_is_the_only_external_draft(self):
        family = families.named("Hy4-flash")
        self.assertIsNone(family.draft_repo)
        self.assertTrue(family.gguf_drafts)
        self.assertEqual(
            family.sampling,
            families.SamplingDefaults(temperature=0.9, top_p=1.0, top_k=0),
        )
        self.assertTrue(family.vision)
        self.assertEqual(local._draft(family, "none"), upstream.NO_DRAFT)
        self.assertEqual(
            upstream._resolve_draft(
                family, SimpleNamespace(draft_model="none"), None, None
            ),
            upstream.NO_DRAFT,
        )

        def target(nextn):
            path = self.root / f"config-{nextn}.json"
            path.write_text(json.dumps({"nextn_predict_layers": nextn}))
            return SimpleNamespace(family=family, config=path)

        def files(*names, dfly=()):
            """names in a folder of their own: those in dfly DFly2 GGUFs, the
            others a file of another kind."""
            folder = Path(tempfile.mkdtemp(dir=self.root))
            paths = {}
            for name in names:
                paths[name] = folder / name
                if name in dfly:
                    write_dfly(paths[name])
                else:
                    paths[name].write_bytes(b"GGUF")
            return paths

        # A local GGUF whose header names DFly2 is the draft whatever its
        # name, installed as draft/hy4-dfly.gguf, where the engine looks for
        # it; a GGUF of another kind is not, whatever its name.
        local_file = files("converted.gguf", dfly={"converted.gguf"})["converted.gguf"]
        self.assertEqual(
            upstream.draft_files(hub.Repository.local_draft(local_file), target(1)),
            {"draft/hy4-dfly.gguf": local_file},
        )
        misnamed = files("hy4-dfly.gguf")["hy4-dfly.gguf"]
        with self.assertRaisesRegex(models.ModelError, "does not hold one DFly2 GGUF"):
            upstream.draft_files(hub.Repository.local_draft(misnamed), target(1))
        # In a repository, chosen by header among its root GGUFs.
        paths = files(
            "drafter-BF16.gguf",
            "hy4-dfly-old.gguf",
            "Hy4-flash-IQ2_AH.gguf",
            "config.json",
            dfly={"drafter-BF16.gguf"},
        )
        repo = hub.Repository("someone/Hy4-dfly", "a" * 40, set(paths), paths)
        self.assertEqual(
            upstream.draft_files(repo, target(1)),
            {"draft/hy4-dfly.gguf": paths["drafter-BF16.gguf"]},
        )
        for names, dfly in (
            (("Hy4-flash-IQ2_AH.gguf", "hy4-dfly.gguf"), ()),
            (("a.gguf", "b.gguf"), ("a.gguf", "b.gguf")),
        ):
            paths = files(*names, dfly=dfly)
            repo = hub.Repository("someone/Hy4-dfly", "a" * 40, set(paths), paths)
            with (
                self.subTest(names=names),
                self.assertRaisesRegex(
                    models.ModelError, "does not hold one DFly2 GGUF"
                ),
            ):
                upstream.draft_files(repo, target(1))
        # DFly2 drafts alone on a GGUF without the embedded MTP block.
        self.assertEqual(
            upstream.draft_files(hub.Repository.local_draft(local_file), target(0)),
            {"draft/hy4-dfly.gguf": local_file},
        )

    def test_draft_model_none_installs_the_target_alone(self):
        """Hy4-flash starts without a draft (the only family that does):
        --draft-model none installs its target alone, from the Hub or from
        local files, where its embedded MTP block drafts otherwise."""
        repo = "AngelSlim/Hy4-flash-GGUF"
        fake = FakeHub(self, self.root / "hub")

        def build(root):
            root.parent.mkdir(parents=True, exist_ok=True)
            self.split_headers(root)

        fake.publish(repo, "a" * 40, build)
        chosen = selection(self.root, repo, draft_model=models.NO_DRAFT)
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(upstream.prepare(chosen), upstream.UPDATED)
            self.assertEqual(upstream.prepare(chosen), upstream.UP_TO_DATE)
        models_dir = self.root / "models"
        first, _ = self.split_headers(self.root / "local")
        # Its native window, 1048576 tokens, the most --max-context takes.
        alone = local.prepare_local_model(
            first, models.NO_DRAFT, models_dir=models_dir, max_context=1048576
        )
        for link in (chosen.link, alone):
            with self.subTest(link=link):
                record = assembly.verify(link, full=True)
                self.assertEqual(record["family"], "Hy4-flash")
                self.assertEqual(
                    record["sources"]["draft"],
                    {"repo": models.NO_DRAFT, "revision": None},
                )
                self.assertFalse((link / "draft").exists())
                self.assertFalse(any(n.startswith("draft/") for n in record["files"]))
        embedded = local.prepare_local_model(first, models_dir=models_dir)
        self.assertNotEqual(embedded, alone)
        self.assertEqual(
            assembly.verify(embedded)["sources"]["draft"],
            {"repo": "hy4-mtp", "revision": None},
        )

    def test_local_files_take_a_dfly_gguf(self):
        """--model-dir with --draft-model naming the DFly2 GGUF installs it as
        draft/hy4-dfly.gguf; without one the embedded MTP block drafts, and a
        file of another kind is no draft."""
        first, _ = self.split_headers(self.root / "repo")
        dfly = write_dfly(self.root / "converted.gguf")
        models_dir = self.root / "models"
        prepared = local.prepare_local_model(first, dfly, models_dir=models_dir)
        self.assertEqual((prepared / "draft/hy4-dfly.gguf").resolve(), dfly.resolve())
        record = json.loads((prepared / "model.json").read_text())
        self.assertEqual(record["family"], "Hy4-flash")
        self.assertEqual(record["sources"]["draft"]["repo"], str(dfly.resolve()))
        prepared = local.prepare_local_model(first, models_dir=models_dir)
        self.assertFalse((prepared / "draft").exists())
        other = self.root / "draft.bin"
        other.write_bytes(b"")
        with self.assertRaisesRegex(models.ModelError, "is not a directory"):
            local.prepare_local_model(first, other, models_dir=models_dir)

    ATOMIC = ("AtomicChat/Hy4-flash-GGUF", "Hy4-flash-AD-IQ2_S-IQ2_XXS")

    def mtp_files(self, prepared):
        """What prepared, an assembly, links in mtp/, by name -> file."""
        folder = prepared / "mtp"
        if not folder.exists():
            return {}
        return {path.name: path.resolve() for path in folder.iterdir()}

    def test_a_target_without_an_mtp_block_borrows_another_ggufs(self):
        """--draft-model naming a Hy4-flash GGUF that holds an MTP block,
        by any part of a split one, links its files in mtp/ of a target
        without a block, where the record lists them for the engine
        (Hy4MtpSource); beside a DFly2 GGUF too, in either order."""
        target = next(
            iter(
                self.alternate_gguf(
                    self.root / "atomic", self.alternate_case(*self.ATOMIC)
                ).values()
            )
        )
        first, last = self.split_headers(self.root / "donor")
        parts = {path.name: path.resolve() for path in (first, last)}
        models_dir = self.root / "models"
        prepared = local.prepare_local_model(target, last, models_dir=models_dir)
        self.assertEqual(
            local.prepare_local_model(target, first, models_dir=models_dir), prepared
        )
        self.assertEqual(self.mtp_files(prepared), parts)
        self.assertFalse((prepared / "draft").exists())
        record = assembly.verify(prepared, full=True)
        self.assertEqual(
            record["sources"]["draft"], {"repo": "hy4-mtp", "revision": None}
        )
        self.assertEqual(
            {
                name: (entry["path"], entry["digest"])
                for name, entry in record["files"].items()
                if name.startswith("mtp/")
            },
            {
                f"mtp/{name}": (str(path), models.sha256(path))
                for name, path in parts.items()
            },
        )
        # The target's own files alone give its configuration and tokenizer.
        self.assertEqual(
            record["metadata"],
            assembly.metadata_key(
                {n: e for n, e in record["files"].items() if not n.startswith("mtp/")}
            ),
        )
        # Another GGUF's block is another model: the record, which names the
        # assembly and is the identity the engine keys its caches by, lists
        # the block's files.
        other, _ = self.split_headers(self.root / "other")
        another = local.prepare_local_model(target, other, models_dir=models_dir)
        self.assertNotEqual(another, prepared)
        self.assertEqual(self.mtp_files(another)[other.name], other.resolve())
        alone = local.prepare_local_model(target, models_dir=models_dir)
        self.assertNotIn(alone, (prepared, another))
        self.assertEqual(self.mtp_files(alone), {})
        self.assertEqual(
            assembly.verify(alone)["sources"]["draft"],
            {"repo": models.NO_DRAFT, "revision": None},
        )
        # DFly2 beside the borrowed block.
        dfly = write_dfly(self.root / "converted.gguf")
        both = local.prepare_local_model(target, (dfly, first), models_dir=models_dir)
        self.assertEqual(
            local.prepare_local_model(target, [last, dfly], models_dir=models_dir),
            both,
        )
        self.assertEqual(self.mtp_files(both), parts)
        self.assertEqual((both / "draft/hy4-dfly.gguf").resolve(), dfly.resolve())
        record = assembly.verify(both, full=True)
        self.assertEqual(record["sources"]["draft"]["repo"], str(dfly.resolve()))
        self.assertEqual(
            sorted(name for name in record["files"] if name.startswith("mtp/")),
            sorted(f"mtp/{name}" for name in parts),
        )
        # Each selection has a link of its own, whatever order names it.
        links = {
            models.local_selection_link(models_dir, target, draft, None, False)
            for draft in (None, first, dfly, (dfly, first), (first, dfly))
        }
        self.assertEqual(len(links), 5)
        self.assertEqual(
            models.draft_selection([first, dfly]), models.draft_selection([dfly, first])
        )

    def test_a_borrowed_mtp_block_is_held_to_the_target(self):
        cases = json.loads((FIXTURE / "alternate-ggufs.json").read_text())["variants"]
        target = next(
            iter(
                self.alternate_gguf(
                    self.root / "atomic", self.alternate_case(*self.ATOMIC)
                ).values()
            )
        )
        first, last = self.split_headers(self.root / "donor")
        other, _ = self.split_headers(self.root / "other")
        blockless = next(
            iter(
                self.alternate_gguf(
                    self.root / "blockless",
                    self.alternate_case("Xylolabs/Hy4-flash-GGUF", "Hy4-flash-IQ2_M"),
                ).values()
            )
        )
        holding = next(case for case in cases if case["nextn"] == 1)
        trunk = next(
            iter(
                self.alternate_gguf(
                    self.root / "trunk",
                    holding,
                    {"hy_v4_flash.attention.indexer.top_k": 7},
                ).values()
            )
        )
        incomplete, missing = self.split_headers(self.root / "incomplete")
        missing.unlink()
        (self.root / "qwen").mkdir()
        qwen = write_target(
            self.root / "qwen/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
            fixture(native=True),
            tensor_table(),
        )
        dfly, second = write_dfly(self.root / "dfly.gguf"), self.root / "second.gguf"
        second.write_bytes(b"GGUF")
        models_dir = self.root / "models"
        for model, draft, refusal in (
            # A target drafts with its own block.
            (first, other, "holds an MTP block of its own"),
            (first, (dfly, other), "holds an MTP block of its own"),
            (target, blockless, "holds no MTP block"),
            (target, qwen, "is a Qwen3.6-35B-A3B model"),
            # The engine's rules for a Hy4-flash target hold the trunk's sizes.
            (target, trunk, "cannot borrow an MTP block from .* indexer_top_k"),
            (target, incomplete, "cannot borrow an MTP block from .* incomplete"),
            (target, (first, other), "are both Hy4-flash GGUFs to borrow"),
            (target, (dfly, second), "neither .* is a Hy4-flash GGUF to borrow"),
            (target, (models.NO_DRAFT, first), "stands alone"),
            (target, (first, first), "each named once"),
            (target, (dfly, first, other), "two drafts at most"),
        ):
            with (
                self.subTest(refusal=refusal),
                self.assertRaisesRegex(models.ModelError, refusal),
            ):
                local.prepare_local_model(model, draft, models_dir=models_dir)
        self.assertFalse((models_dir / ".resolved").exists())
        # Only a Hy4-flash model takes a second draft, a GGUF draft, or none.
        flint = families.named("Flint")
        with self.assertRaisesRegex(models.ModelError, "takes one draft"):
            upstream.split_draft_models(flint, (str(dfly), str(first)))
        with self.assertRaisesRegex(models.ModelError, "is not a directory"):
            upstream.split_draft_models(flint, str(first))
        with self.assertRaisesRegex(
            models.ModelError, "starts only with a DFlash2 draft"
        ):
            upstream.split_draft_models(flint, models.NO_DRAFT)
        self.assertEqual(
            upstream.split_draft_models(flint, "someone/Flint-DFlash2"),
            ("someone/Flint-DFlash2", None),
        )

    def test_a_hub_target_borrows_a_local_ggufs_mtp_block(self):
        repo, _ = self.ATOMIC
        case = self.alternate_case(*self.ATOMIC)
        fake = FakeHub(self, self.root / "hub")
        fake.publish(repo, "a" * 40, lambda root: self.alternate_gguf(root, case))
        first, last = self.split_headers(self.root / "donor")
        dfly = write_dfly(self.root / "converted.gguf")
        donor = models.parse_draft_model(str(last))
        alone = selection(self.root, repo, draft_model=donor)
        both = selection(
            self.root,
            repo,
            draft_model=models.draft_selection(
                [donor, models.parse_draft_model(str(dfly))]
            ),
        )
        self.assertNotEqual(alone.link, both.link)
        for chosen, draft in (
            (alone, "hy4-mtp"),
            (both, models.parse_draft_model(str(dfly))),
        ):
            with self.subTest(draft=draft):
                with (
                    contextlib.redirect_stdout(io.StringIO()) as output,
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    self.assertEqual(upstream.prepare(chosen), upstream.UPDATED)
                    # A start of what is installed installs nothing again.
                    self.assertEqual(upstream.prepare(chosen), upstream.UP_TO_DATE)
                self.assertIn(
                    f"Borrowing the MTP block of {first.parent / first.name}.",
                    output.getvalue(),
                )
                record = assembly.verify(chosen.link, full=True)
                self.assertEqual(
                    record["sources"]["draft"], {"repo": draft, "revision": None}
                )
                self.assertEqual(
                    self.mtp_files(chosen.link),
                    {path.name: path.resolve() for path in (first, last)},
                )
                self.assertEqual((chosen.link / "draft").exists(), chosen is both)
        # Neither installation's pins or files are the other's to remove.
        self.assertEqual(
            [repo_id for _, repo_id in assembly.pins(assembly.verify(alone.link))],
            [repo],
        )

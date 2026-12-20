import contextlib
import dataclasses
import fcntl
import io
import json
import re
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

from dev.tests.fixture_files import write_safetensors
from dev.tests.installer_fixtures import (
    DENSE,
    DRAFT_COMMIT,
    GGML,
    MOE,
    PROCESSOR,
    QWEN4,
    RADIXARK_DRAFT,
    RELEASE,
    FakeHub,
    borrowing,
    cached_snapshot,
    draft_dir,
    family_config,
    fixture,
    mlx_shards,
    mlx_target,
    pins,
    prepared_towers,
    selection,
    tensor_table,
    tiktoken_target,
    tokenizer_release,
    vision_fixture,
    write_gguf,
    write_target,
)
from install import assembly, families, hub, local, models, upstream

GGUF_REPO = "unsloth/Qwen3.6-35B-A3B-GGUF"


CHECK_VISION = upstream.check_vision  # the engine's, which tests stand in for


class LocalModelTest(unittest.TestCase):
    """prepare_local_model, which must never reach the network: every way out
    of this process to the Hub, or anywhere, fails the test."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        # Resolved, as prepare_local_model names the files it prepares.
        self.root = Path(temporary.name).resolve()
        self.models = self.root / "models"
        self.cache = self.root / "hub"
        prepared_towers(self)

        def offline(name):
            def refuse(*args, **options):
                raise AssertionError(f"prepare_local_model used the network: {name}")

            return refuse

        for name, replacement in (
            ("huggingface_hub.constants.HF_HUB_CACHE", str(self.cache)),
            ("huggingface_hub.constants.HF_HUB_OFFLINE", False),
            ("socket.socket.connect", offline("socket.connect")),
            ("socket.create_connection", offline("socket.create_connection")),
            ("huggingface_hub.HfApi", offline("HfApi")),
            ("huggingface_hub.HfFileSystem", offline("HfFileSystem")),
            ("huggingface_hub.snapshot_download", offline("snapshot_download")),
            ("huggingface_hub.hf_hub_download", offline("hf_hub_download")),
            ("install.hub.PIN_OWNERS", self.root / "pin-owners"),
        ):
            patch = mock.patch(name, replacement)
            patch.start()
            self.addCleanup(patch.stop)
        # The engine's model check reports the budget of the Mac it runs on,
        # against which the installer tells a 16-bit target's weights
        # (upstream.weights_note): these consoles are a 64 GB Mac's, whose GPU
        # holds 49.5 GiB of a start, on any Mac and CI runner.
        checked = upstream._model_check

        def on_64_gb(*arguments):
            result = checked(*arguments)
            if "memory_budget_bytes" in result:
                result["memory_budget_bytes"] = int(49.5 * 2**30)
            return result

        patch = mock.patch.object(upstream, "_model_check", on_64_gb)
        patch.start()
        self.addCleanup(patch.stop)

    def prepare(self, target, draft=None, **options):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return local.prepare_local_model(
                target, draft, models_dir=self.models, **options
            )

    def gguf(self, path, family=MOE):
        """A loadable GGUF target of family at path."""
        path.parent.mkdir(parents=True, exist_ok=True)
        return write_target(
            path, fixture(native=True, family=family), tensor_table(family)
        )

    @staticmethod
    def projector(path, kind="F32"):
        """A vision projector at path, of one tensor of kind."""
        path.parent.mkdir(parents=True, exist_ok=True)
        return write_gguf(path, vision_fixture(), [("v.patch_embd.weight", GGML[kind])])

    def cache_main(self, repo_id, commit):
        """Record commit as repo_id's main branch in the Hub cache, as a
        download of the branch does."""
        refs = self.cache / hub.folder_name(repo_id) / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(commit)

    def split_gguf(self, directory, name, count):
        """A loadable GGUF target split into count parts, NAME-0000K-of-0000N."""
        directory.mkdir(parents=True, exist_ok=True)
        header = fixture(native=True)
        tensors = tensor_table()
        split = {"split.count": count, "split.tensors.count": len(tensors)}
        for number in range(count):
            values = (header if number == 0 else {}) | split | {"split.no": number}
            write_target(
                directory / f"{name}-{number + 1:05d}-of-{count:05d}.gguf",
                values,
                tensors[number::count],
            )

    def test_a_gguf_and_its_draft_are_prepared_as_the_engine_loads_them(self):
        target = self.gguf(self.root / "downloads" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        prepared = self.prepare(target, draft)
        record = assembly.verify(prepared, full=True)
        # The selection link of these files names the directory, which lies
        # with Splash's other installations.
        link = models.local_selection_link(self.models, target, draft, None, False)
        self.assertEqual(link.resolve(), prepared)
        self.assertEqual(prepared.parent, self.models / ".resolved")
        self.assertEqual(
            (record["model"], record["family"], record["target_format"]),
            (str(target), MOE.name, "gguf"),
        )
        self.assertEqual(record["vision_format"], "none")
        self.assertEqual(
            record["sources"],
            {
                "target": {"repo": str(target), "revision": None},
                "draft": {"repo": str(draft), "revision": None},
            },
        )
        self.assertEqual(
            sorted(record["files"]),
            [
                "config.json",
                "draft/config.json",
                "draft/model.safetensors",
                "target/model-Q4_K_M.gguf",
                "tokenizer/chat_template.jinja",
                "tokenizer/config.json",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
            ],
        )
        self.assertEqual((prepared / "target/model-Q4_K_M.gguf").readlink(), target)
        self.assertEqual(
            models.read_json(prepared / "config.json")["text_config"][
                "num_hidden_layers"
            ],
            40,
        )
        # The GGUF's directory names the same target: the projector beside it
        # is not loaded unless mmproj names it, and the files of a
        # subdirectory, such as a draft's, are not the target's.
        self.projector(target.parent / "mmproj-F32.gguf")
        nested = draft_dir(target.parent / "DFlash2", MOE)
        record = assembly.verify(self.prepare(target.parent, nested))
        self.assertIn("target/model-Q4_K_M.gguf", record["files"])
        self.assertEqual(record["vision_format"], "none")

    def test_a_lora_adapter_is_linked_for_the_engine_to_apply(self):
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        # The installer links the adapter's two files, whatever else lies
        # beside them; the engine checks what they hold as it loads them.
        adapter = self.root / "my adapter"
        adapter.mkdir()
        for name in (*assembly.LORA_FILES, "README.md"):
            (adapter / name).write_text(name)
        without = self.prepare(target, draft)
        prepared = self.prepare(target, draft, lora=adapter)
        record = assembly.verify(prepared, full=True)
        self.assertEqual(
            [name for name in record["files"] if name.startswith("lora/")],
            ["lora/adapter_config.json", "lora/adapter_model.safetensors"],
        )
        for name in assembly.LORA_FILES:
            self.assertEqual((prepared / "lora" / name).readlink(), adapter / name)
        # The model with the adapter is another one than the model without,
        # which stays as it was prepared before adapters were.
        self.assertNotEqual(prepared, without)
        self.assertFalse((without / "lora").exists())
        self.assertEqual(
            models.local_selection_link(self.models, target, draft, None, False),
            models.local_selection_link(self.models, target, draft, None, False, None),
        )
        self.assertEqual(
            models.local_selection_link(
                self.models, target, draft, None, False, adapter
            ).resolve(),
            prepared,
        )
        # A changed adapter is another model again.
        (adapter / "adapter_model.safetensors").write_text("retrained")
        self.assertNotEqual(self.prepare(target, draft, lora=adapter), prepared)
        (adapter / "adapter_config.json").unlink()
        with self.assertRaisesRegex(
            local.ModelError,
            "is not a PEFT LoRA adapter's directory: it holds no adapter_config.json",
        ):
            self.prepare(target, draft, lora=adapter)

    def test_a_gguf_projector_is_loaded_when_mmproj_names_it(self):
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        # A projector may lie anywhere, under any name.
        mmproj = self.projector(self.root / "vision" / "tower.gguf")
        prepared = self.prepare(target, draft, mmproj=mmproj)
        record = assembly.verify(prepared, full=True)
        self.assertEqual(record["vision_format"], "gguf")
        self.assertEqual((prepared / assembly.GGUF_VISION).readlink(), mmproj)
        self.assertIn("vision_config", models.read_json(prepared / "config.json"))
        # Only a clip GGUF of BF16, F32 or F16 weights is one; and a model that
        # serves text only loads none.
        quantized = self.projector(self.root / "vision" / "q8.gguf", "Q8_0")
        text = self.gguf(self.root / "vision" / "text.gguf")
        for mmproj_path, refusal in (
            (
                quantized,
                rf"{quantized} \(clip: Q8_0\) is not a vision projector Splash "
                "loads.*; omit mmproj to serve text only",
            ),
            (text, rf"{text} \(qwen35moe: F32, Q4_K, .*\) is not a vision projector"),
            (target, f"{target} is named as one of the target's files"),
        ):
            with (
                self.subTest(mmproj=mmproj_path.name),
                self.assertRaisesRegex(models.ModelError, refusal),
            ):
                self.prepare(target, draft, mmproj=mmproj_path)
        with self.assertRaisesRegex(
            models.ModelError, f"{mmproj} is a vision projector, which a model"
        ):
            self.prepare(target, draft, mmproj=mmproj, language_only=True)

    def test_a_family_without_a_released_draft_needs_a_draft(self):
        # A family that names no released draft and is not draft_optional:
        # its files prepare with a draft directory and are refused without one.
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        patched = tuple(
            dataclasses.replace(family, draft_repo=None)
            if family.name == MOE.name
            else family
            for family in families.FAMILIES
        )
        with mock.patch.object(families, "FAMILIES", patched):
            with self.assertRaisesRegex(
                models.ModelError,
                f"no DFlash2 draft is released for {MOE.name}; pass the "
                f"directory of a {MOE.name} DFlash2 draft as draft$",
            ):
                self.prepare(target)
            draft = draft_dir(self.root / "draft", MOE)
            prepared = self.prepare(target, draft)
        self.assertEqual(
            assembly.verify(prepared)["sources"]["draft"],
            {"repo": str(draft), "revision": None},
        )

    def test_a_family_that_runs_without_a_draft_prepares_none(self):
        # Gemma 4's family runs in plain steps without a draft
        # (draft_optional): its files prepare without one, the record names
        # no draft source and the assembly holds no draft/. A draft given is
        # still prepared.
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        patched = tuple(
            dataclasses.replace(family, draft_repo=None, draft_optional=True)
            if family.name == MOE.name
            else family
            for family in families.FAMILIES
        )
        with mock.patch.object(families, "FAMILIES", patched):
            prepared = self.prepare(target)
            record = assembly.verify(prepared, full=True)
            self.assertIsNone(record["sources"]["draft"])
            self.assertFalse(any(n.startswith("draft/") for n in record["files"]))
            self.assertFalse((prepared / "draft").exists())
            # It pins only its target's snapshot: a local GGUF pins none.
            self.assertEqual(assembly.pins(record), [])
            # The vocabulary it serves is its target's.
            config = models.read_json(prepared / "config.json")
            self.assertEqual(
                assembly.vocabulary(prepared),
                (config.get("text_config") or config)["vocab_size"],
            )
            link = models.local_selection_link(self.models, target, None, None, False)
            self.assertEqual(assembly.recorded(link), record)
            draft = draft_dir(self.root / "draft", MOE)
            self.assertEqual(
                assembly.verify(self.prepare(target, draft))["sources"]["draft"],
                {"repo": str(draft), "revision": None},
            )
        # A record that names no draft source but links draft files is not
        # one installation writes.
        broken = dict(
            record,
            files=dict(
                record["files"],
                **{"draft/config.json": next(iter(record["files"].values()))},
            ),
        )
        self.assertFalse(assembly._well_formed(broken))

    def test_without_a_draft_the_familys_is_taken_from_the_hub_cache(self):
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        # Splash ships no hf command, so the remedy says where it comes from.
        remedy = (
            f"run 'hf download {MOE.draft_repo}' (hf comes with 'pip install -U "
            f"huggingface_hub'), or pass a local {MOE.name} DFlash2 draft directory "
            "with --draft-model on the command line or draft= in Python"
        )
        with self.assertRaisesRegex(
            models.ModelError,
            re.escape(
                f"cannot resolve {MOE.draft_repo}: no draft was given, and preparing "
                "local files asks no Hub; the Hub cache records no commit for the "
                f"default branch; {remedy}"
            ),
        ):
            self.prepare(target)
        cached_snapshot(
            self.cache, MOE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, MOE)
        )
        self.cache_main(MOE.draft_repo, DRAFT_COMMIT)
        prepared = self.prepare(target)
        self.assertEqual(
            assembly.verify(prepared)["sources"]["draft"],
            {"repo": MOE.draft_repo, "revision": DRAFT_COMMIT},
        )
        # Its snapshot is pinned, as an installation's are.
        self.assertEqual(pins(self.cache), [DRAFT_COMMIT])
        # A download of a newer draft moves the branch, which preparing again
        # follows: the newer draft is pinned in place of the older one, and
        # the directory it replaces is removed.
        newer = "e" * 40
        cached_snapshot(self.cache, MOE.draft_repo, newer, lambda p: draft_dir(p, MOE))
        self.cache_main(MOE.draft_repo, newer)
        self.assertEqual(
            assembly.verify(self.prepare(target))["sources"]["draft"],
            {"repo": MOE.draft_repo, "revision": newer},
        )
        self.assertEqual(pins(self.cache), [newer])
        self.assertFalse(prepared.exists())
        # A branch naming a commit the cache does not hold is refused: no
        # other commit stands in for it.
        missing = "f" * 40
        self.cache_main(MOE.draft_repo, missing)
        with self.assertRaisesRegex(
            models.ModelError,
            re.escape(f"the Hub cache has no snapshot of {missing}; {remedy}"),
        ):
            self.prepare(target)

    def test_a_tiktoken_target_takes_its_releases_tokenizer_from_the_hub_cache(self):
        # A directory that holds only its release's tiktoken tokenizer is
        # served the release's tokenizer from the Hub cache, at the family's
        # commit of it, which a refusal names how to download.
        borrowing(self)
        target = tiktoken_target(self.root / "model", DENSE)
        draft = draft_dir(self.root / "draft", DENSE)
        with self.assertRaisesRegex(
            models.ModelError,
            "it holds only a tiktoken tokenizer, which Splash does not load, and "
            f"its tokenizer is {RELEASE.repo}'s tokenizer-compat/: cannot resolve "
            f"{RELEASE.repo}: .*; run 'hf download {RELEASE.repo} --revision "
            f'{RELEASE.revision} --include "tokenizer-compat/\\*"\'',
        ):
            self.prepare(target, draft, language_only=True)
        cached_snapshot(self.cache, RELEASE.repo, RELEASE.revision, tokenizer_release)
        prepared = self.prepare(target, draft, language_only=True)
        record = assembly.verify(prepared)
        self.assertEqual(record["sources"]["tokenizer"], RELEASE.identity())
        snapshot = self.cache / hub.folder_name(RELEASE.repo) / "snapshots"
        self.assertEqual(
            (prepared / "tokenizer/tokenizer.json").readlink(),
            snapshot / RELEASE.revision / "tokenizer-compat/tokenizer.json",
        )
        self.assertEqual(
            (prepared / "tokenizer/config.json").readlink(), target / "config.json"
        )
        self.assertEqual(pins(self.cache), [RELEASE.revision])
        # One that is not the release's is refused for that, before its draft
        # is looked for: none is cached, and none given.
        other = tiktoken_target(self.root / "other", DENSE, {"tiktoken.model": b"x"})
        with self.assertRaisesRegex(
            models.ModelError,
            f"{other}'s tiktoken.model is not {RELEASE.repo}'s",
        ):
            self.prepare(other, language_only=True)

    def test_a_draft_the_family_named_before_stands_in_for_its_own(self):
        """Qwen4-35B-A3B's draft is incoai's; where the Hub cache lacks it,
        or holds only part of it, and holds RadixArk's, the family's draft
        before 1.8.0, RadixArk's is taken, as 1.7.8 took it, in one line
        naming it and how the family's own is had; once the cache holds both
        whole, the family's own is."""
        target = self.root / "model" / "model-Q2_0.gguf"
        target.parent.mkdir(parents=True)
        write_target(target, fixture(native=True, family=QWEN4), tensor_table(QWEN4))
        own, former = QWEN4.draft_repo, RADIXARK_DRAFT
        with self.assertRaisesRegex(models.ModelError, f"cannot resolve {own}: "):
            self.prepare(target)
        cached_snapshot(self.cache, former, "b" * 40, lambda p: draft_dir(p, QWEN4))
        self.cache_main(former, "b" * 40)
        for part in (False, True):
            if part:
                # `hf download` of incoai's stopped before its weights: it
                # records the commit first, then links each file as it ends.
                cached_snapshot(
                    self.cache,
                    own,
                    DRAFT_COMMIT,
                    lambda p: (draft_dir(p, QWEN4) / "model.safetensors").unlink(),
                )
                self.cache_main(own, DRAFT_COMMIT)
            with (
                contextlib.redirect_stdout(io.StringIO()) as output,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                prepared = local.prepare_local_model(target, models_dir=self.models)
            self.assertEqual(
                output.getvalue(),
                f"Drafting with {former}@{'b' * 12}, Qwen4-35B-A3B's former draft: "
                f"the Hub cache lacks its draft, {own}; run 'hf download {own}' (hf "
                "comes with 'pip install -U huggingface_hub') to draft with it.\n",
            )
            self.assertEqual(
                assembly.verify(prepared)["sources"]["draft"],
                {"repo": former, "revision": "b" * 40},
            )
        cached_snapshot(
            self.cache,
            own,
            DRAFT_COMMIT,
            lambda p: (p / "model.safetensors").write_bytes(b"draft"),
        )
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            prepared = local.prepare_local_model(target, models_dir=self.models)
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(
            assembly.verify(prepared)["sources"]["draft"],
            {"repo": own, "revision": DRAFT_COMMIT},
        )
        self.assertEqual(pins(self.cache), [DRAFT_COMMIT])

    def test_inkling_s_checkpoint_serves_its_tower_without_a_processor(self):
        # An MLX conversion of Inkling 2 keeps its tower under transformers'
        # names and saves no processor, whose class takes its defaults alone;
        # its release's states them (transformers' Inkling2ImageProcessor).
        family = families.named("Inkling-2-Mini")
        shards = {
            "model.vision_tower.layers.0.lambda_1": "model-00001-of-00002.safetensors",
            "model.llm.embed.weight": "model-00001-of-00002.safetensors",
        }
        target = mlx_target(self.root / "Inkling-2-Mini-4bit", family)
        mlx_shards(target, family, shards, "model-00002-of-00002.safetensors")
        draft = draft_dir(self.root / "draft", family)
        prepared = self.prepare(target, draft)
        record = assembly.verify(prepared, full=True)
        self.assertEqual(
            (record["target_format"], record["vision_format"]),
            ("mlx-affine", "safetensors"),
        )
        self.assertEqual(
            sorted(p.name for p in (prepared / "vision").iterdir()),
            ["model-00001-of-00002.safetensors"],
        )
        processor = {
            "image_processor_type": "Inkling2ImageProcessor",
            "size": {"height": 40, "width": 40},
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "rescale_factor": 1 / 255,
            "do_convert_rgb": True,
            "do_normalize": True,
            "do_rescale": True,
        }
        (target / "processor_config.json").write_text(
            json.dumps({"image_processor": processor})
        )
        self.prepare(target, draft)

        def served(why=None):
            """The vision format target is prepared with, saying why it serves
            text only where it does."""
            with (
                contextlib.redirect_stdout(io.StringIO()) as output,
                contextlib.redirect_stderr(io.StringIO()) as warnings,
            ):
                prepared = local.prepare_local_model(
                    target, draft, models_dir=self.models
                )
            self.assertEqual(warnings.getvalue(), "")
            if why is not None:
                self.assertRegex(
                    output.getvalue(),
                    f"{re.escape(str(target))} serves text only: {why}",
                )
            else:
                self.assertNotIn("serves text only", output.getvalue())
            return assembly.verify(prepared)["vision_format"]

        # A tower the encoder does not take: Inkling 2, which 1.7.2 served as
        # text only, serves text, saying why (ModelFamily.text_fallback).
        (target / "processor_config.json").write_text(
            json.dumps(
                {"image_processor": processor | {"size": {"height": 32, "width": 32}}}
            )
        )
        self.assertEqual(
            served("unsupported vision preprocessing configuration"), "none"
        )
        # Its RoPE: a config may state transformers' axial one over 10,000,
        # which the encoder runs, and no other base.
        (target / "processor_config.json").write_text(
            json.dumps({"image_processor": processor})
        )
        config = json.loads((target / "config.json").read_text())
        for theta, vision in ((20_000.0, "none"), (10_000.0, "safetensors")):
            config["vision_config"]["rope_parameters"] = {
                "rope_type": "axial",
                "rope_theta": theta,
            }
            (target / "config.json").write_text(json.dumps(config))
            with self.subTest(theta=theta):
                self.assertEqual(
                    served(".*rope_theta" if vision == "none" else None), vision
                )

    def test_an_inkling_tower_the_engine_refuses_serves_text(self):
        # The engine's own check (its vision-check) binds the tower's
        # tensors, of which this checkpoint holds one.
        family = families.named("Inkling-2-Mini")
        tower = {
            "model.vision_tower.embeddings.patch_embedding.weight": "vision.safetensors"
        }
        target = mlx_target(self.root / "Inkling-2-Mini-4bit", family)
        mlx_shards(target, family, tower, "text.safetensors")
        write_safetensors(
            target / "vision.safetensors",
            {
                "model.vision_tower.embeddings.patch_embedding.weight": (
                    [1024, 1200],
                    "BF16",
                    bytes(2 * 1024 * 1200),
                )
            },
        )
        draft = draft_dir(self.root / "draft", family)
        with (
            mock.patch.object(upstream, "check_vision", CHECK_VISION),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            prepared = local.prepare_local_model(target, draft, models_dir=self.models)
        refusal = (
            "its vision tower: missing source tensor: "
            "model.vision_tower.embeddings.position_embedding.weight"
        )
        self.assertIn(f"{target} serves text only: {refusal}.", output.getvalue())
        self.assertEqual(assembly.verify(prepared)["vision_format"], "none")

    def test_a_projector_the_engine_refuses_is_refused_by_name(self):
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        mmproj = self.projector(self.root / "vision" / "tower.gguf")
        upstream.check_vision.side_effect = models.VisionError(
            "its vision tower: vision metadata mismatch: clip.vision.block_count"
        )
        # Named, it is refused, also for a family that serves text instead.
        for text_fallback in (False, True):
            patched = tuple(
                dataclasses.replace(family, text_fallback=text_fallback)
                if family.name == MOE.name
                else family
                for family in families.FAMILIES
            )
            with (
                self.subTest(text_fallback=text_fallback),
                mock.patch.object(families, "FAMILIES", patched),
                self.assertRaisesRegex(
                    models.VisionError,
                    f"^cannot prepare {target}: its vision tower: vision metadata "
                    "mismatch: clip.vision.block_count; omit mmproj to serve text only$",
                ),
            ):
                self.prepare(target, draft, mmproj=mmproj)

    def test_an_mlx_target_serves_images_with_its_own_tower(self):
        shards = {
            "vision_tower.blocks.0.attn.qkv.weight": "model-00001-of-00002.safetensors",
            "language_model.model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "language_model.lm_head.weight": "model-00002-of-00002.safetensors",
        }
        target = mlx_target(self.root / "Qwen3.8-27B-4bit", DENSE)
        mlx_shards(target, DENSE, shards, "model-00002-of-00002.safetensors")
        draft = draft_dir(self.root / "draft", DENSE)
        with self.assertRaisesRegex(
            models.ModelError,
            "is missing: preprocessor_config.json or processor_config.json. .*; "
            "pass language_only=True to serve text only",
        ):
            self.prepare(target, draft)
        # A processor Splash cannot follow refuses the vision alone, as does
        # a tower configuration the engine refuses.
        (target / "preprocessor_config.json").write_text(
            json.dumps(PROCESSOR | {"patch_size": 14})
        )
        with self.assertRaisesRegex(
            models.VisionError,
            "unsupported vision preprocessing configuration; pass "
            "language_only=True to serve text only",
        ):
            self.prepare(target, draft)
        (target / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))
        config = json.loads((target / "config.json").read_text())
        tower = config["vision_config"] | {"depth": 1}
        (target / "config.json").write_text(
            json.dumps(config | {"vision_config": tower})
        )
        with self.assertRaisesRegex(
            models.VisionError,
            "vision config.*; pass language_only=True to serve text only",
        ):
            self.prepare(target, draft)
        (target / "config.json").write_text(json.dumps(config))
        prepared = self.prepare(target, draft)
        record = assembly.verify(prepared, full=True)
        self.assertEqual(
            (record["target_format"], record["vision_format"]),
            ("mlx-affine", "safetensors"),
        )
        self.assertEqual(
            sorted(p.name for p in (prepared / "vision").iterdir()),
            ["model-00001-of-00002.safetensors"],
        )
        self.assertEqual(
            sorted(p.name for p in (prepared / "target").iterdir()),
            sorted(set(shards.values())),
        )
        self.assertEqual(
            sorted(p.name for p in (prepared / "tokenizer").iterdir()),
            ["config.json", "tokenizer.json", "tokenizer_config.json"],
        )
        self.assertEqual(
            models.read_json(prepared / "draft/config.json"),
            family_config(DENSE, "draft/config.json"),
        )
        # Text only, the tower is left out; mmproj names a GGUF's projector.
        record = assembly.verify(self.prepare(target, draft, language_only=True))
        self.assertEqual(record["vision_format"], "none")
        self.assertFalse(any(name.startswith("vision/") for name in record["files"]))
        mmproj = self.projector(self.root / "mmproj-F32.gguf")
        with self.assertRaisesRegex(
            models.ModelError,
            f"cannot prepare {target}: {mmproj} is a GGUF target's vision "
            "projector; an MLX target keeps its vision tower in its checkpoint",
        ):
            self.prepare(target, draft, mmproj=mmproj)

    def test_a_split_gguf_is_named_by_any_part_or_its_directory(self):
        directory = self.root / "UD-Q4_K_M"
        self.split_gguf(directory, "model-UD-Q4_K_M", 3)
        parts = [f"model-UD-Q4_K_M-0000{n}-of-00003.gguf" for n in (1, 2, 3)]
        draft = draft_dir(self.root / "draft", MOE)
        for target in (directory, directory / parts[1]):
            with self.subTest(target=target.name):
                prepared = self.prepare(target, draft)
                assembly.verify(prepared, full=True)
                self.assertEqual(
                    sorted(p.name for p in (prepared / "target").iterdir()), parts
                )
        # Every part must be there, and a directory must hold one target.
        (directory / parts[2]).unlink()
        with self.assertRaisesRegex(
            models.ModelError,
            f"the split GGUF model-UD-Q4_K_M in {directory} is incomplete: "
            "of its 3 parts it lacks 3; found "
            f"{parts[0]}, {parts[1]}",
        ):
            self.prepare(directory / parts[0], draft)
        self.split_gguf(directory, "model-UD-Q4_K_M", 3)
        # A projector's part is no target's and passes on alone.
        self.projector(directory / "mmproj-F32-00001-of-00002.gguf")
        self.projector(directory / "mmproj-F32-00002-of-00002.gguf")
        with self.subTest(target="mmproj-F32-00001-of-00002.gguf"):
            self.assertEqual(
                local._split_parts(directory / "mmproj-F32-00001-of-00002.gguf"),
                ["mmproj-F32-00001-of-00002.gguf"],
            )
        self.gguf(directory / "model-Q8_0.gguf")
        with self.assertRaisesRegex(
            models.ModelError,
            f"cannot prepare {directory}: it holds several GGUF targets "
            r"\(model-Q8_0, model-UD-Q4_K_M \(split, 3 parts\)\); pass the "
            "target's file",
        ):
            self.prepare(directory, draft)
        # A whole file beside the parts, such as their merge, is no part but
        # a target of its own, which the directory of their one name selects
        # before the parts, as :VARIANT does.
        (directory / "model-Q8_0.gguf").unlink()
        self.gguf(directory / "model-UD-Q4_K_M.gguf")
        prepared = self.prepare(directory / parts[0], draft)
        self.assertEqual(sorted(p.name for p in (prepared / "target").iterdir()), parts)
        prepared = self.prepare(directory, draft)
        self.assertEqual(
            [p.name for p in (prepared / "target").iterdir()], ["model-UD-Q4_K_M.gguf"]
        )

    def test_a_part_is_its_directory_entry_however_it_is_spelled(self):
        """A part named in another case or Unicode form than its directory
        entry, as a case- and normalization-insensitive file system (APFS)
        finds it, is that entry: its split GGUF's parts are found as the
        directory names them, and only a missing part is refused."""
        directory = self.root / "parts"
        directory.mkdir()
        model = unicodedata.normalize("NFC", "Modèle-Q4_K_M")
        parts = [f"{model}-0000{n}-of-00003.gguf" for n in (1, 2, 3)]
        for part in parts:
            (directory / part).touch()
        spellings = (parts[1].lower(), unicodedata.normalize("NFD", parts[1]))
        if not all((directory / spelling).is_file() for spelling in spellings):
            self.skipTest("the file system tells these spellings apart")
        for spelling in spellings:
            with self.subTest(target=spelling):
                self.assertEqual(local._split_parts(directory / spelling), parts)
        (directory / parts[2]).unlink()
        for spelling in spellings:
            with (
                self.subTest(target=spelling),
                self.assertRaisesRegex(
                    models.ModelError,
                    f"the split GGUF {model} in {directory} is incomplete: "
                    "of its 3 parts it lacks 3; found "
                    f"{parts[0]}, {parts[1]}$",
                ),
            ):
                local._split_parts(directory / spelling)

    def test_files_splash_cannot_serve_are_refused_by_name(self):
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        weights = self.root / "model" / "notes.txt"
        weights.write_text("")
        empty = self.root / "empty"
        empty.mkdir()
        for arguments, refusal in (
            (
                (self.root / "absent.gguf", draft),
                f"cannot prepare {self.root / 'absent.gguf'}: it does not exist",
            ),
            ((weights, draft), f"cannot prepare {weights}: it is not a GGUF file"),
            ((empty, draft), f"cannot prepare {empty}: it holds no model"),
            (
                (target, target),
                f"cannot prepare {target}: draft {target} is not a directory",
            ),
            (
                (target, draft_dir(self.root / "dense-draft", DENSE)),
                f"{self.root / 'dense-draft'}'s draft configuration is "
                f"incompatible with {MOE.name}: draft config hidden_size mismatch",
            ),
            ((target, empty), f"{empty} does not contain a DFlash2 checkpoint"),
        ):
            with (
                self.subTest(refusal=refusal),
                self.assertRaisesRegex(models.ModelError, refusal),
            ):
                self.prepare(*arguments)
        # A projector is a GGUF file, and a refusal of one names it; one that
        # is no GGUF refuses the vision alone.
        absent, junk = self.root / "absent.gguf", self.root / "junk.gguf"
        junk.write_bytes(b"not a GGUF")
        for mmproj, refusal, kind in (
            (absent, f"mmproj {absent} is not a file", models.ModelError),
            (empty, f"mmproj {empty} is not a file", models.ModelError),
            (
                junk,
                f"{junk}: unsupported GGUF header .*; omit mmproj to serve text only",
                models.VisionError,
            ),
        ):
            with (
                self.subTest(mmproj=mmproj.name),
                self.assertRaisesRegex(kind, f"cannot prepare {target}: {refusal}"),
            ):
                self.prepare(target, draft, mmproj=mmproj)
        # A checkpoint whose index names a shard that is not there.
        mlx = mlx_target(self.root / "mlx", DENSE)
        (mlx / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"lm_head.weight": "model-00002.safetensors"}})
        )
        with self.assertRaisesRegex(
            models.ModelError,
            "checkpoint has missing or unsupported shards: model-00002.safetensors",
        ):
            self.prepare(mlx, draft_dir(self.root / "dense", DENSE), language_only=True)
        # Nothing was published.
        self.assertFalse((self.models / ".resolved").exists())

    def test_preparing_again_reads_no_content_until_a_file_changes(self):
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        prepared = self.prepare(target, draft)
        hashed = []
        hash_file = models.hash_file

        def counted(path, digest):
            hashed.append(Path(path).resolve())
            return hash_file(path, digest)

        sources = {target, draft / "config.json", draft / "model.safetensors"}
        with mock.patch.object(models, "hash_file", counted):
            self.assertEqual(self.prepare(target, draft), prepared)
            self.assertFalse(sources & set(hashed))
            # A new draft is prepared anew, and only its files are read; the
            # directory it replaces stays while a server holds it.
            _, server = assembly.hold(prepared)
            (draft / "model.safetensors").write_bytes(b"retrained")
            hashed.clear()
            again = self.prepare(target, draft)
        self.assertNotEqual(again, prepared)
        self.assertEqual(sources & set(hashed), {draft / "model.safetensors"})
        assembly.verify(again, full=True)
        self.assertTrue(prepared.exists())
        # Released, it goes with the next preparation, and a server started on
        # it is refused.
        server.close()
        self.assertEqual(self.prepare(target, draft), again)
        self.assertFalse(prepared.exists())
        with self.assertRaisesRegex(
            models.ModelError, f"{prepared} names no model Splash prepared"
        ):
            assembly.hold(prepared)

    def test_a_files_digest_is_read_before_the_installation_lock(self):
        # A file's first digest is read before the installation lock, which
        # installations and starting servers wait for; its record is taken
        # again under the lock, where a file written since is read again.
        target = self.gguf(self.root / "model" / "model-Q4_K_M.gguf")
        draft = draft_dir(self.root / "draft", MOE)
        weights = draft / "model.safetensors"
        reads = []
        hash_file = models.hash_file

        def read(path, digest):
            with (self.models / ".install.lock").open("a+b") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    reads.append((path, "locked"))
                else:
                    reads.append((path, "free"))
            value = hash_file(path, digest)
            if path == weights and (weights, "locked") not in reads:
                weights.write_bytes(b"written while it was read")
            return value

        with mock.patch.object(models, "hash_file", read):
            prepared = self.prepare(target, draft)
        for path, expected in (
            (target, ["free"]),
            (draft / "config.json", ["free"]),
            (weights, ["free", "locked"]),
        ):
            self.assertEqual([lock for read, lock in reads if read == path], expected)
        assembly.verify(prepared, full=True)

    def test_local_files_assemble_as_their_hub_installation_does(self):
        # The same files installed from a FakeHub and prepared from the Hub
        # cache the installation left are linked and recorded alike.
        def build(root):
            self.gguf(root / "model-Q4_K_M.gguf")
            self.projector(root / "mmproj-F32.gguf")

        fake = FakeHub(self, self.cache)
        fake.publish(GGUF_REPO, "a" * 40, build)
        fake.publish(MOE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, MOE))
        chosen = selection(self.root, GGUF_REPO + ":Q4_K_M", language_only=False)
        with contextlib.redirect_stdout(io.StringIO()):
            upstream.prepare(chosen)
        installed = assembly.verify(chosen.link)
        snapshot = fake.snapshot(GGUF_REPO, "a" * 40)
        requests, downloads = list(fake.requests), list(fake.downloads)

        def prepare():
            return self.prepare(
                snapshot / "model-Q4_K_M.gguf", mmproj=snapshot / "mmproj-F32.gguf"
            )

        # The installation recorded the commit of its draft's default branch,
        # as a download of the branch does: the family's draft is that one.
        prepared = assembly.verify(prepare())
        self.assertEqual((fake.requests, fake.downloads), (requests, downloads))
        for key in ("family", "target_format", "vision_format", "metadata", "files"):
            self.assertEqual(prepared[key], installed[key], key)
        self.assertEqual(prepared["sources"]["draft"], installed["sources"]["draft"])


if __name__ == "__main__":
    unittest.main()

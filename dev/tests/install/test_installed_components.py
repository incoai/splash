"""Local components on an installed Hub model, including the offline launcher."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from dev.tests.install.test_cached import qwen4_gguf, vision_target
from dev.tests.install.test_components import adapter
from dev.tests.installer_fixtures import (
    DENSE,
    MODEL,
    MOE,
    QWEN4,
    blob_bytes,
    draft_dir,
    fake_hub,
    link_by_path,
    mlx_target,
    prepared_towers,
    selection,
)
from dev.tests.server_fixtures import keep_stop_signals, server_arguments
from install import assembly, components, hub, launcher, local, models, upstream


def built_by_an_earlier_release(models_root, prepared):
    """The assembly prepared as 1.8.2 built it, whose record also names each file's
    change time."""
    record = assembly.verify(prepared)
    for entry in record["files"].values():
        entry["ctime_ns"] = Path(entry["path"]).stat().st_ctime_ns
    files = {name: Path(entry["path"]) for name, entry in record["files"].items()}
    with models.installation_lock(models_root):
        former = assembly.build(models_root, record, files)
        for link in models.selection_links(models_root):
            if link.resolve() == prepared:
                models.link_selection(link, former)
    return former


class InstalledComponentsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cache = self.root / "hub"
        self.enterContext(
            mock.patch.dict(
                os.environ,
                {
                    "HOME": str(self.root / "home"),
                    "HF_HUB_CACHE": str(self.cache),
                    "HF_HUB_OFFLINE": "1",
                },
            )
        )
        self.enterContext(
            mock.patch.object(launcher.paths, "MODELS", self.root / "models")
        )
        self.enterContext(mock.patch.object(launcher, "_check_port"))
        self.enterContext(mock.patch.object(launcher, "_ensure_runtime"))
        self.enterContext(
            mock.patch.object(
                launcher,
                "_ensure_installed",
                side_effect=AssertionError("unexpected install"),
            )
        )
        keep_stop_signals(self)
        prepared_towers(self)
        self.fake = fake_hub(self, self.cache)
        self.draft = draft_dir(self.root / "新 draft", DENSE)
        self.lora = self.root / "LoRA 适配器"
        self.lora.mkdir()
        for name in assembly.LORA_FILES:
            (self.lora / name).write_bytes(b"adapter")

    def install(self, model=MODEL, *, text=True, root=None):
        base = selection(root or self.root, model, language_only=text)
        with contextlib.redirect_stdout(io.StringIO()):
            upstream.prepare(base)
        return base

    def serve(self, base, *, lora=None, draft=None, text=True, locks=None):
        argv = ["serve", "--offline", "--model", base.model]
        if text:
            argv.append("--language-only")
        if lora:
            argv.extend(["--lora", str(lora)])
        if draft:
            argv.extend(["--draft-model", str(draft)])
        args = launcher.parse_args(argv)
        with contextlib.ExitStack() as temporary:
            return launcher._prepare_start(args, locks or temporary)

    def test_adapter_subfolder_keeps_its_files_but_not_the_base_model(self):
        commit = "a" * 40
        adapter(self.fake.remote / MODEL / commit / "de/peft")
        base = self.install()
        installed = blob_bytes(self.cache)
        source = MODEL + ":de/peft"
        folder = components.fetch("lora", source, base.models_root)
        snapshot = self.fake.snapshot(MODEL, commit)
        pin = hub.pinned(snapshot, folder)
        self.serve(base, lora=folder)
        # A second models root still needs the whole snapshot.
        other = selection(self.root / "other")
        upstream.prepare(other)
        self.assertEqual(upstream.remove(base), 0)
        assembly.verify(other.link, full=True)
        self.assertEqual(upstream.remove(other), installed)
        self.assertFalse((snapshot / "model.safetensors").exists())
        self.assertEqual(pin.read_text(), commit)
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.assertEqual(components.fetch("lora", source, base.models_root), folder)
        self.install()
        assembly.verify(self.serve(base, lora=folder), full=True)
        self.assertEqual(upstream.remove(base), installed)

    def test_a_component_on_a_volume_not_mounted_stops_no_removal(self):
        # An adapter's pin record names its own folder, no models root.
        repo, commit = "owner/adapters", "c" * 40
        self.fake.publish(repo, commit, lambda p: (adapter(p), adapter(p / "de/peft")))
        base = self.install()
        installed = blob_bytes(self.cache)
        records = []
        with contextlib.redirect_stdout(io.StringIO()):
            for source in (repo, repo + ":de/peft"):
                folder = components.fetch("lora", source, base.models_root)
                records.append(hub.PIN_OWNERS / hub.pin_owner(folder))
        hub.folder(repo).rename(self.root / "not mounted")
        another = "00000000-0000-0000-0000-000000000000"
        for record in records:
            written = json.loads(record.read_text())
            record.write_text(json.dumps(written | {"volume": another}))
        with mock.patch.object(hub, "VOLUMES", self.cache):
            self.assertEqual(upstream.remove(base), installed)

    def test_replacing_a_component_before_server_hold_keeps_both_starts(self):
        base = self.install()
        original = base.link.resolve()
        for a, b in [
            (dict(draft=self.draft), dict(lora=self.lora)),
            (dict(lora=self.lora), dict(draft=self.draft)),
        ]:
            with self.subTest(first=next(iter(a))), contextlib.ExitStack() as active:
                with contextlib.ExitStack() as starting:
                    first = self.serve(base, locks=starting, **a)
                    self.assertTrue(assembly.is_held(first))
                    second = self.serve(base, **b)
                    self.assertNotEqual(first, second)
                    # A starts using its assembly only after B replaced the
                    # component link and ran garbage collection.
                    path, held = assembly.hold(first)
                    active.enter_context(held)
                    self.assertEqual(path, first)
                self.assertTrue(assembly.is_held(first))
                for path, choice in [(first, a), (second, b)]:
                    record = assembly.verify(path, full=True)
                    self.assertEqual(
                        "lora/adapter_config.json" in record["files"], "lora" in choice
                    )
                    self.assertEqual(
                        record["sources"]["draft"]["repo"] == str(self.draft),
                        "draft" in choice,
                    )
                self.assertEqual(base.link.resolve(), original)
            self.assertFalse(assembly.is_held(first))
            with models.installation_lock(base.models_root):
                assembly.collect_garbage(base.models_root)
            self.assertFalse(first.exists())
            self.assertTrue(second.exists())

    def test_failed_server_exec_releases_the_component_lock(self):
        base = self.install()
        args = launcher.parse_args(
            [
                "serve",
                "--model",
                base.model,
                "--language-only",
                "--offline",
                "--port",
                "8162",
                "--lora",
                str(self.lora),
            ]
        )
        launched = []

        def fail(_program, argv, _env):
            path = Path(server_arguments(argv)[0])
            launched.append(path)
            self.assertTrue(assembly.is_held(path))
            raise OSError("exec failed")

        with (
            mock.patch.object(launcher, "RUNTIME_DIR", self.root / "runtime"),
            mock.patch.object(launcher.os, "execve", side_effect=fail),
            self.assertRaisesRegex(OSError, "exec failed"),
        ):
            launcher.serve(args)
        (directory,) = launched
        self.assertFalse(assembly.is_held(directory))
        upstream.remove(base)
        self.assertFalse(directory.exists())

    def test_local_files_do_not_replace_the_mlx_installation(self):
        base = self.install()
        original = base.link.resolve()
        installed = assembly.verify(original)
        # The first launch with a component needs neither cache refs nor a Hub lookup.
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(self.root / "empty")}):
            custom = self.serve(base, lora=self.lora, draft=self.draft)
            self.assertEqual(custom, self.serve(base, lora=self.lora, draft=self.draft))
        record = assembly.verify(custom, full=True)
        self.assertEqual(custom.parent, original.parent)
        self.assertNotEqual(custom, original)
        self.assertEqual(record["model"], base.model)
        self.assertEqual(
            record["sources"]["draft"], {"repo": str(self.draft), "revision": None}
        )
        for name, entry in installed["files"].items():
            if not name.startswith("draft/"):
                self.assertEqual(record["files"][name], entry)
        for name in assembly.LORA_FILES:
            self.assertEqual((custom / "lora" / name).resolve(), self.lora / name)
        # Each new choice starts from the base, not the preceding choice.
        plain_draft = self.serve(base, lora=self.lora)
        self.assertEqual(assembly.verify(plain_draft)["sources"], installed["sources"])
        no_adapter = self.serve(base, draft=self.draft)
        self.assertFalse((no_adapter / "lora").exists())
        self.assertEqual(base.link.resolve(), original)
        self.assertEqual(assembly.verify(base.link), installed)
        self.assertEqual(len(models.selection_links(base.models_root)), 2)
        upstream.remove(base)
        self.assertFalse(models.selection_links(base.models_root))
        self.assertTrue((self.draft / "model.safetensors").exists())
        self.assertTrue((self.lora / "adapter_model.safetensors").exists())

    def test_hub_model_case_does_not_change_the_local_component_selection(self):
        self.fake.publish(MODEL, "d" * 40, vision_target)
        base = self.install(text=False)
        other = selection(self.root, MODEL.swapcase(), language_only=False)
        if not other.link.is_symlink():
            self.skipTest("the file system tells these spellings apart")
        for choice in (dict(lora=self.lora), dict(draft=self.draft)):
            with self.subTest(component=next(iter(choice))):
                first = self.serve(base, text=False, **choice)
                self.assertEqual(self.serve(other, text=False, **choice), first)
                self.assertEqual(assembly.verify(first)["model"], MODEL)
        self.assertEqual(len(models.selection_links(base.models_root)), 2)
        self.install(text=True)
        upstream.remove(other)
        self.assertFalse(models.selection_links(base.models_root))

    def test_hub_model_case_with_only_a_text_installation(self):
        base = self.install()
        other = selection(self.root, MODEL.swapcase())
        self.assertNotEqual(base.link, other.link)
        first = self.serve(base, lora=self.lora, draft=self.draft)
        self.assertEqual(self.serve(other, lora=self.lora, draft=self.draft), first)
        self.assertFalse(other.link.exists())
        record = assembly.verify(first)
        self.assertEqual(record["sources"]["draft"]["repo"], str(self.draft))
        self.assertEqual(
            record["files"]["lora/adapter_model.safetensors"]["path"],
            str(self.lora / "adapter_model.safetensors"),
        )

    def test_hashed_hub_selection_requires_an_unambiguous_spelling(self):
        base = self.install()
        lower = MODEL.lower()
        self.fake.publish(lower, "b" * 40, lambda p: mlx_target(p, DENSE))
        second = self.install(lower)
        self.assertNotEqual(base.link.resolve(), second.link.resolve())
        with self.assertRaisesRegex(launcher.LauncherError, "exact model ID"):
            self.serve(selection(self.root, MODEL.upper()), lora=self.lora)
        for choice in (base, second):
            overlay = self.serve(choice, lora=self.lora)
            self.assertEqual(
                assembly.verify(overlay)["sources"],
                assembly.verify(choice.link)["sources"],
            )

    def test_model_alias_keeps_the_other_source_options_exact(self):
        base = self.install()
        root = base.models_root
        options = dict(
            revision="Branch", draft_model="owner/Draft", draft_revision="Tag"
        )
        link = models.selection_link(root, MODEL, **options)
        link.symlink_to(base.link.resolve())
        lookup = launcher._installed_base
        self.assertEqual(lookup(MODEL.lower(), **options).link, link)
        for name, value in options.items():
            with self.subTest(option=name):
                self.assertIsNone(
                    lookup(MODEL.lower(), **(options | {name: value.lower()}))
                )
        self.assertIsNone(lookup(MODEL.lower() + ":Q2_0", **options))
        self.assertIsNone(lookup(MODEL.lower(), language_only=False))

    def test_bad_components_never_fall_back_to_the_previous_choice(self):
        base = self.install()
        first = self.serve(base, lora=self.lora, draft=self.draft)
        (self.lora / "adapter_model.safetensors").unlink()
        with self.assertRaisesRegex(launcher.LauncherError, "adapter_model"):
            self.serve(base, lora=self.lora)
        other = draft_dir(self.root / "wrong family", MOE)
        with self.assertRaisesRegex(launcher.LauncherError, "incompatible"):
            self.serve(base, draft=other)
        (self.draft / "model.safetensors").unlink()
        with self.assertRaisesRegex(launcher.LauncherError, "checkpoint"):
            self.serve(base, draft=self.draft)
        self.assertTrue(first.is_dir())
        assembly.verify(base.link)

    def test_replacing_lora_at_the_same_path_changes_the_assembly_identity(self):
        base = self.install()
        original = base.link.resolve()
        weights = "lora/adapter_model.safetensors"
        a = self.serve(base, lora=self.lora)
        previous = assembly.verify(a)["files"][weights]["digest"]
        (self.lora / "adapter_model.safetensors").write_bytes(b"changed")
        b = self.serve(base, lora=self.lora)
        self.assertNotEqual(a, b)
        self.assertNotEqual(
            previous, assembly.verify(b, full=True)["files"][weights]["digest"]
        )
        self.assertEqual(base.link.resolve(), original)

    def lora_arguments(self, base):
        return SimpleNamespace(
            installed=base.model,
            target=base.link,
            models=base.models_root,
            lora=self.lora,
            draft_model=None,
            language_only=True,
            handoff=None,
        )

    def test_retimed_base_is_verified_once_and_cannot_change_during_publication(self):
        base = self.install()
        source = assembly.verify(base.link)["files"]["target/model.safetensors"]
        target = Path(source["path"])
        args = self.lora_arguments(base)
        with mock.patch.object(
            assembly, "_digest_of", wraps=assembly._digest_of
        ) as check:
            local._from_installation(args)
            check.assert_not_called()
            os.utime(target, (1234567890, 1234567890))
            first = local._from_installation(args)
            self.assertEqual(first, local._from_installation(args))
            check.assert_called_once_with(
                base.link.resolve() / "target/model.safetensors", source["digest"]
            )

        publish = upstream.publish

        def race(*args, **kwargs):
            target.write_bytes(b"!" * target.stat().st_size)
            return publish(*args, **kwargs)

        with mock.patch.object(upstream, "publish", side_effect=race):
            with self.assertRaisesRegex(
                models.ModelError, "changed during preparation"
            ):
                local._from_installation(args)
        self.assertEqual(
            assembly.component_link(base.models_root, base.link).resolve(), first
        )
        with self.assertRaisesRegex(models.ModelError, "hash mismatch"):
            local._from_installation(args)

    def test_ignore_replaced_draft_but_verify_the_reused_target(self):
        base = self.install()
        installed = assembly.verify(base.link)
        target = Path(installed["files"]["target/model.safetensors"]["path"])
        old_draft = Path(installed["files"]["draft/model.safetensors"]["path"])
        old_draft.unlink()
        os.utime(target, (1234567890, 1234567890))
        first = self.serve(base, draft=self.draft)
        assembly.verify(first, full=True)
        # The cache blob still has its old digest as its name, but its
        # contents changed, keeping its size.
        target.write_bytes(b"!" * target.stat().st_size)
        with self.assertRaisesRegex(launcher.LauncherError, "hash mismatch"):
            self.serve(base, draft=self.draft)

    def test_local_draft_cannot_vouch_for_installed_files_at_the_same_path(self):
        base = self.install()
        entry = assembly.verify(base.link)["files"]["draft/model.safetensors"]
        draft = Path(entry["path"])
        content = draft.read_bytes()
        draft.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
        self.serve(base, draft=draft.parent)
        with self.assertRaisesRegex(launcher.LauncherError, "hash mismatch"):
            self.serve(base, lora=self.lora)

    def test_local_components_in_the_target_snapshot_are_not_its_sources(self):
        base = self.install()
        installed = assembly.verify(base.link)
        source = Path(installed["files"]["config.json"]["path"]).parent
        draft = draft_dir(source / "extra", DENSE)
        lora = source / "my-adapter"
        self.lora.rename(lora)
        custom = self.serve(base, lora=lora, draft=draft)
        assembly.verify(custom, full=True)
        upstream.remove(base)
        self.assertTrue((draft / "model.safetensors").is_file())
        self.assertTrue((lora / "adapter_model.safetensors").is_file())

    def test_full_gguf_can_serve_text_only_and_the_held_view_survives_a_switch(self):
        repo = "someone/Qwen4-35B-A3B-GGUF"
        self.fake.publish(repo, "c" * 40, qwen4_gguf)
        base = self.install(repo + ":Q2_0", text=False)
        draft = draft_dir(self.root / "Qwen4", QWEN4)
        # As the record of an affine tower holds, and its text view must not.
        written = json.loads((base.link / "model.json").read_text())
        written["tower_sources"] = 2
        (base.link / "model.json").write_text(json.dumps(written))
        original = assembly.verify(base.link)
        self.assertEqual(original["vision_format"], "gguf")
        first = self.serve(base, lora=self.lora, draft=draft)
        record = assembly.verify(first, full=True)
        self.assertEqual(record["vision_format"], "none")
        self.assertNotIn(assembly.GGUF_VISION, record["files"])
        _, hold = assembly.hold(first)
        with hold:
            second = self.serve(base, lora=self.lora, text=False)
            self.assertNotEqual(first, second)
            self.assertEqual(assembly.verify(second)["vision_format"], "gguf")
            self.assertEqual(assembly.verify(first), record)
            self.assertEqual(assembly.verify(base.link), original)
        _, hold = assembly.hold(second)
        with hold, self.assertRaisesRegex(models.ModelError, "being served"):
            upstream.remove(base)
        upstream.remove(base)
        self.assertFalse(models.selection_links(base.models_root))

    def test_a_start_keeps_the_assembly_an_earlier_release_built(self):
        # The persistent cache's namespace digests the model.json of the assembly a
        # start serves.
        base = self.install()
        snapshot = Path(assembly.verify(base.link)["files"]["config.json"]["path"])

        def model_dir():
            with contextlib.redirect_stdout(io.StringIO()):
                return local.prepare_local_model(
                    snapshot.parent,
                    self.draft,
                    language_only=True,
                    models_dir=base.models_root,
                )

        for start, prepare in (
            ("--lora", lambda: self.serve(base, lora=self.lora)),
            ("--draft-model", lambda: self.serve(base, draft=self.draft)),
            ("--model-dir", model_dir),
        ):
            with self.subTest(start=start):
                former = built_by_an_earlier_release(base.models_root, prepare())
                written = (former / "model.json").read_bytes()
                self.assertEqual(prepare(), former)
                self.assertEqual((former / "model.json").read_bytes(), written)

    def test_a_renamed_folder_serves_the_installed_commit_without_the_hub(self):
        repo, first, second = "someone/Qwen4-35B-A3B-GGUF", "b" * 40, "e" * 40
        for commit in (first, second):
            self.fake.publish(repo, commit, qwen4_gguf)
            self.fake.publish(MODEL, commit, lambda p: mlx_target(p, DENSE))
        gguf, lora = repo + ":Q2_0", {"lora": self.lora}
        draft = {"draft": draft_dir(self.root / "Qwen4", QWEN4)}
        for name, model, spelled, text, own, installs in (
            ("GGUF with a draft", gguf, gguf, True, draft, 1),
            ("full GGUF by another spelling", gguf, gguf.lower(), False, lora, 1),
            ("linked by path", MODEL, MODEL, True, lora, 0),
            ("linked by path, as installed", MODEL, MODEL, True, {}, 1),
        ):
            with self.subTest(name):
                root = Path(tempfile.mkdtemp(dir=self.root))
                source = model.split(":")[0], "main"
                self.fake.branches[source] = first
                link = self.install(model, text=text, root=root / "data").link
                if name.startswith("linked by path"):
                    link_by_path(link)
                # Another data directory takes the branch's next commit.
                self.fake.branches[source] = second
                self.install(model, text=text, root=root / "other")
                data = (root / "data").rename(root / "renamed")
                base = selection(data, spelled, language_only=text)
                with (
                    mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
                    mock.patch.object(launcher.paths, "MODELS", base.models_root),
                    mock.patch.object(
                        launcher, "_ensure_installed", side_effect=upstream.prepare
                    ) as install,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    served = assembly.verify(self.serve(base, **own), full=True)
                self.assertEqual(served["sources"]["target"]["revision"], first)
                self.assertEqual(install.call_count, installs)
                assembly.verify(base.link)

    def test_an_update_after_a_rename_retires_the_component_selection_once_unheld(self):
        data = self.root / "data"
        local._from_installation(self.lora_arguments(self.install(root=data)))
        data = data.rename(self.root / "renamed")
        (component,) = data.glob("models/.selections/components-*")
        self.fake.publish(MODEL, "c" * 40, lambda p: mlx_target(p, DENSE))
        _, hold = assembly.hold(component)
        with hold:
            self.install(root=data)
            self.assertTrue(component.is_symlink())
        self.fake.publish(MODEL, "d" * 40, lambda p: mlx_target(p, DENSE))
        base = self.install(root=data)
        self.assertEqual(models.selection_links(base.models_root), [base.link])
        self.assertFalse(self.fake.snapshot(MODEL, "a" * 40).exists())
        current = assembly.verify(local._from_installation(self.lora_arguments(base)))
        self.assertEqual(current["sources"]["target"]["revision"], "d" * 40)

    def test_a_component_goes_only_with_the_last_selection_of_its_assembly(self):
        base = self.install()
        component = self.serve(base, lora=self.lora)
        pinned = selection(self.root, MODEL, revision="a" * 40, language_only=True)
        with contextlib.redirect_stdout(io.StringIO()):
            upstream.prepare(pinned)
        _, hold = assembly.hold(component)
        with hold:
            upstream.remove(pinned)
            with self.assertRaisesRegex(models.ModelError, "being served"):
                upstream.remove(base)
        link = assembly.component_link(base.models_root, base.link)
        self.assertEqual(link.resolve(), component)

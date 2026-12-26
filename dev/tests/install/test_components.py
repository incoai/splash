"""A standalone component uses only its files in one pinned Hub snapshot."""

import contextlib
import fcntl
import io
import json
import os
import signal
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from dev.tests.fixture_files import write_safetensors
from dev.tests.installer_fixtures import FakeHub, missing_repository
from install import assembly, components, hub, models

REPO = "owner/components"
COMMIT = "b" * 40
DRAFT = {"architectures": ["DFlash2DraftModel"]}
LORA = {"peft_type": "LORA", "r": 1, "lora_alpha": 1}
A = "base_model.model.lm_head.lora_A.weight"
B = "base_model.model.lm_head.lora_B.weight"
BF16 = ([1, 1], "BF16", b"\0\0")


def adapter(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "adapter_config.json").write_text(json.dumps(LORA))
    write_safetensors(
        folder / "adapter_model.safetensors",
        {A: BF16, B: ([1, 1], "F32", bytes(4))},
    )


class ComponentTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        for patch in (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(hub, "json_progress", False),
            mock.patch.object(hub, "take_proxies"),
            mock.patch.object(hub, "_volume", return_value="fixture"),
            mock.patch.object(models, "take_stop_signals"),
            mock.patch("huggingface_hub.utils.disable_progress_bars"),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.models = Path(temporary.name) / "models"
        self.hub = FakeHub(self, Path(temporary.name) / "cache")
        self.hub.publish(REPO, COMMIT, lambda root: root.mkdir(parents=True))
        self.repo = self.hub.remote / REPO / COMMIT
        self.snapshot = self.hub.snapshot(REPO, COMMIT).resolve()

    def command(self, kind, repo=REPO, status=0):
        output = io.StringIO()
        with (
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(
                models.main(
                    [
                        "--models",
                        str(self.models),
                        "component",
                        "--kind",
                        kind,
                        "--repo",
                        repo,
                    ]
                ),
                status,
            )
        lines = output.getvalue().splitlines()
        events = [json.loads(line) for line in lines if line.startswith("{")]
        self.assertEqual(json.loads(lines[-1]), events[-1])
        self.assertEqual(events[-1]["event"], "error" if status else "component")
        return events

    def test_a_solospec_adapter_fetches_its_litetree_head(self):
        adapter(self.repo)
        head_names = (
            "M.weight",
            "T",
            "Wh.weight",
            "Wm.weight",
            "Wu.weight",
            "Wv.weight",
            "bn",
            "eq",
            "g",
            "gh",
            "log_a",
            "mlp.0.bias",
            "mlp.0.weight",
            "mlp.2.bias",
            "mlp.2.weight",
            "q.weight",
            "w.weight",
        )
        (self.repo / "litetree").mkdir()
        (self.repo / "litetree" / "config.json").write_text(
            json.dumps(
                {
                    "K": 20,
                    "d_embed": 5120,
                    "d_h": 5120,
                    "depth": 31,
                    "hid": 512,
                    "m_h": 32,
                    "r": 512,
                }
            )
        )
        write_safetensors(
            self.repo / "litetree" / "head.safetensors",
            {name: ([1], "F32", b"\0\0\0\0") for name in head_names},
        )
        events = self.command("lora")
        self.assertEqual(events[-1]["event"], "component")
        self.assertCountEqual(
            self.hub.downloads,
            [
                REPO + "/" + name
                for name in (
                    *assembly.LORA_FILES,
                    *assembly.SOLOSPEC_FILES,
                )
            ],
        )
        self.assertTrue((self.snapshot / "litetree" / "head.safetensors").is_file())
        manifest = models.read_json(components._manifest(self.snapshot, "lora", ""))
        self.assertCountEqual(
            manifest, (*assembly.LORA_FILES, *assembly.SOLOSPEC_FILES)
        )
        head_config = self.snapshot / assembly.SOLOSPEC_FILES[0]
        original = head_config.read_bytes()
        head_config.write_bytes(b"invalid JSON")
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.assertIn("config.json", self.command("lora", status=1)[-1]["message"])
        self.command("lora")
        self.assertEqual(head_config.read_bytes(), original)
        for name in (*assembly.LORA_FILES, *assembly.SOLOSPEC_FILES):
            nested = self.repo / "nested" / name
            nested.parent.mkdir(parents=True, exist_ok=True)
            nested.write_bytes((self.repo / name).read_bytes())
        self.command("lora", REPO + ":nested")
        self.assertTrue(
            components.pinned_adapter(self.snapshot, self.snapshot / "nested")
        )
        (self.repo / "litetree" / "head.safetensors").unlink()
        newer = "c" * 40

        def incomplete(root):
            root.mkdir(parents=True, exist_ok=True)
            adapter(root)
            (root / "litetree").mkdir()
            (root / "litetree" / "config.json").write_text(
                json.dumps(
                    {
                        "K": 20,
                        "d_embed": 5120,
                        "d_h": 5120,
                        "depth": 31,
                        "hid": 512,
                        "m_h": 32,
                        "r": 512,
                    }
                )
            )

        self.hub.publish(REPO, newer, incomplete)
        (hub.folder(REPO) / "refs/main").write_text(newer)
        error = self.command("lora", status=1)[-1]
        self.assertIn("incomplete SoloSpec head", error["message"])

    def test_only_the_requested_adapter_is_fetched_once(self):
        adapter(self.repo)
        adapter(self.repo / "de/peft")
        (self.repo / "model.safetensors").write_bytes(b"unrelated base model")
        source = REPO + ":de/peft"
        events = self.command("lora", source)
        self.assertEqual(events[0]["event"], "download")
        self.assertEqual(events[-2]["done"], events[-2]["total"])
        self.assertEqual(
            events[-1],
            dict(
                event="component",
                kind="lora",
                repo=source,
                path=str(self.snapshot / "de/peft"),
            ),
        )
        self.assertCountEqual(
            self.hub.downloads,
            [
                REPO + "/de/peft/adapter_config.json",
                REPO + "/de/peft/adapter_model.safetensors",
            ],
        )
        # No branch lookup even when online. The root is a different adapter.
        self.assertEqual(self.command("lora", source), [events[-1]])
        self.assertEqual(self.hub.requests, [(REPO, None)])
        self.assertEqual(components.fetch("lora", REPO, self.models), self.snapshot)
        self.assertFalse((self.snapshot / "model.safetensors").exists())

    def test_draft_mask_and_indexed_shards_stay_available_offline(self):
        (self.repo / "config.json").write_text(json.dumps(DRAFT))
        index = {"fc.weight": "a.safetensors", "norm.weight": "b.safetensors"}
        (self.repo / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index})
        )
        for tensor, file in index.items():
            write_safetensors(self.repo / file, {tensor: BF16})
        mask = "mask_embedding.safetensors"
        write_safetensors(self.repo / mask, {"mask_embedding": BF16})
        (self.repo / "other.safetensors").write_bytes(b"unrelated")
        self.assertEqual(components.fetch("draft", REPO, self.models), self.snapshot)
        self.assertCountEqual(
            [file.name for file in self.snapshot.iterdir()],
            ["config.json", "model.safetensors.index.json", *index.values(), mask],
        )
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.assertEqual(
                components.fetch("draft", REPO, self.models), self.snapshot
            )
            (self.snapshot / "b.safetensors").unlink()
            with self.assertRaisesRegex(models.ModelError, "b.safetensors"):
                components.fetch("draft", REPO, self.models)
        self.assertEqual(components.fetch("draft", REPO, self.models), self.snapshot)
        self.assertTrue((self.snapshot / "b.safetensors").is_file())

    def test_mask_belongs_to_the_commit_that_supplied_it(self):
        def draft(root):
            root.mkdir(parents=True, exist_ok=True)
            (root / "config.json").write_text(json.dumps(DRAFT))
            write_safetensors(root / "model.safetensors", {"fc.weight": BF16})

        draft(self.repo)
        mask = "mask_embedding.safetensors"
        write_safetensors(self.repo / mask, {"mask_embedding": BF16})
        self.command("draft")
        (self.snapshot / mask).unlink()
        newer = "c" * 40
        self.hub.publish(REPO, newer, draft)
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.assertIn(mask, self.command("draft", status=1)[-1]["message"])
        self.assertEqual(self.hub.requests, [(REPO, None)])
        self.hub.downloads.clear()
        self.assertEqual(components.fetch("draft", REPO, self.models), self.snapshot)
        self.assertEqual(self.hub.requests[-1], (REPO, COMMIT))
        self.assertEqual(self.hub.downloads, [REPO + "/" + mask])
        self.assertEqual(
            (self.snapshot / mask).read_bytes(), (self.repo / mask).read_bytes()
        )
        # A different release has no standalone embedding.
        (hub.folder(REPO) / "refs/main").write_text(newer)
        second = components.fetch("draft", REPO, self.models)
        self.assertEqual(second.name, newer)
        self.assertFalse((second / mask).exists())
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.assertEqual(components.fetch("draft", REPO, self.models), second)

    def test_a_cached_adapter_is_checked_before_its_first_record(self):
        adapter(self.repo)
        for name in assembly.LORA_FILES:
            self.hub.fetch(REPO, name, COMMIT)
        hub._record_default_branch(REPO, COMMIT)
        self.hub.downloads.clear()
        weights = self.snapshot / "adapter_model.safetensors"
        original = weights.read_bytes()
        # A complete snapshot from another tool, same size and valid header.
        weights.write_bytes(original[:-1] + b"x")
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            error = self.command("lora", status=1)[-1]
            self.assertIn(weights.name, error["message"])
        self.assertFalse(components._manifest(self.snapshot, "lora", "").exists())
        self.command("lora")
        self.assertEqual(self.hub.requests, [(REPO, COMMIT)])
        self.assertEqual(self.hub.downloads, [REPO + "/" + weights.name])
        self.assertEqual(weights.read_bytes(), original)

    def test_first_adoption_checks_each_blob_once(self):
        adapter(self.repo)
        for name in assembly.LORA_FILES:
            self.hub.fetch(REPO, name, COMMIT)
        hub._record_default_branch(REPO, COMMIT)
        with mock.patch.object(
            assembly, "_digest_of", wraps=assembly._digest_of
        ) as check:
            selected = self.command("lora")
            self.assertCountEqual(
                [call.args[0].name for call in check.call_args_list],
                assembly.LORA_FILES,
            )
            check.reset_mock()
            self.assertEqual(self.command("lora"), selected)
            check.assert_not_called()
        self.assertEqual(self.hub.requests, [])

    def test_an_earlier_releases_manifest_is_read_without_its_change_times(self):
        # 1.8.2 recorded each file's change time too.
        adapter(self.repo)
        selected = self.command("lora")[-1]
        manifest = components._manifest(self.snapshot, "lora", "")
        current = models.read_json(manifest)
        former = {name: entry | {"ctime_ns": 1} for name, entry in current.items()}
        hub._publish(manifest, json.dumps(former, sort_keys=True))
        with mock.patch.object(
            assembly, "_digest_of", side_effect=AssertionError("rehash")
        ):
            self.assertEqual(self.command("lora"), [selected])
        self.assertEqual(models.read_json(manifest), current)

    def test_a_damaged_adapter_is_repaired_without_switching_revisions(self):
        adapter(self.repo / "de")
        source = REPO + ":de"
        selected = self.command("lora", source)[-1]
        weights = self.snapshot / "de/adapter_model.safetensors"
        original = weights.read_bytes()
        config = self.snapshot / "de/adapter_config.json"
        unchanged = config.stat()
        self.hub.publish(REPO, "c" * 40, lambda p: adapter(p / "de"))
        self.hub.downloads.clear()
        weights.write_bytes(b"bad")
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            error = self.command("lora", source, status=1)[-1]
            self.assertIn(weights.name, error["message"])
        self.assertEqual(self.command("lora", source)[-1], selected)
        self.assertEqual(self.hub.requests, [(REPO, None), (REPO, COMMIT)])
        self.assertEqual(self.hub.downloads, [REPO + "/de/" + weights.name])
        self.assertEqual(weights.read_bytes(), original)
        self.assertEqual(config.stat().st_ino, unchanged.st_ino)
        with (
            mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
            mock.patch(
                "install.assembly._digest_of", side_effect=AssertionError("rehash")
            ),
        ):
            self.assertEqual(self.command("lora", source), [selected])

    def test_missing_link_does_not_make_a_damaged_blob_trustworthy(self):
        adapter(self.repo / "de")
        source = REPO + ":de"
        selected = self.command("lora", source)[-1]
        weights = self.snapshot / "de/adapter_model.safetensors"
        blob = weights.resolve()
        original = blob.read_bytes()
        blob.write_bytes(original[:-1] + b"x")
        weights.unlink()
        self.hub.downloads.clear()
        self.assertEqual(self.command("lora", source)[-1], selected)
        self.assertEqual(weights.read_bytes(), original)
        self.assertEqual(weights.resolve(), blob)
        self.assertEqual(self.hub.downloads, [REPO + "/de/" + weights.name])
        with (
            mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
            mock.patch(
                "install.assembly._digest_of", side_effect=AssertionError("rehash")
            ),
        ):
            self.assertEqual(self.command("lora", source), [selected])
        self.assertEqual(weights.read_bytes(), original)

    def test_broken_link_and_blob_symlink_do_not_change_their_targets(self):
        adapter(self.repo)
        self.command("lora")
        weights = self.snapshot / "adapter_model.safetensors"
        original = weights.read_bytes()
        blob = weights.resolve()
        outside = self.models / "unrelated"
        outside.write_bytes(b"unrelated")
        blob.unlink()
        blob.symlink_to(outside)
        weights.unlink()
        weights.symlink_to(self.models / "absent")
        self.command("lora")
        self.assertFalse(blob.is_symlink())
        self.assertEqual(weights.resolve(), blob)
        self.assertEqual(weights.read_bytes(), original)
        self.assertEqual(outside.read_bytes(), b"unrelated")
        self.assertFalse((self.models / "absent").exists())

    def test_relink_race_cannot_record_damaged_bytes_as_verified(self):
        adapter(self.repo)
        self.command("lora")
        weights = self.snapshot / "adapter_model.safetensors"
        original = weights.read_bytes()
        weights.unlink()
        download = hub.Repository.download

        def replace(repo, names):
            result = download(repo, names)
            weights.write_bytes(original[:-1] + b"x")
            return result

        with mock.patch.object(hub.Repository, "download", replace):
            self.assertIn("damaged", self.command("lora", status=1)[-1]["message"])
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.command("lora", status=1)
        self.command("lora")
        self.assertEqual(weights.read_bytes(), original)

    def test_retry_cleans_only_its_own_interrupted_repair(self):
        adapter(self.repo)
        self.command("lora")
        weights = self.snapshot / "adapter_model.safetensors"
        blob = weights.resolve()
        weights.write_bytes(b"bad")
        root = hub.folder(REPO)
        stale = root / f".splash-repair-{blob.name}-dead"
        other = root / f".splash-repair-{'a' * 40}-active"
        for folder in (stale, other):
            folder.mkdir()
            (folder / "file.incomplete").write_bytes(b"partial")
        self.command("lora")
        self.assertFalse(stale.exists())
        self.assertEqual((other / "file.incomplete").read_bytes(), b"partial")

    def test_failed_repair_preserves_pin_shared_blob_and_selection(self):
        adapter(self.repo)
        adapter(self.repo / "fr")
        first = components.fetch("lora", REPO, self.models)
        other = components.fetch("lora", REPO + ":fr", self.models)
        config = first / "adapter_config.json"
        shared = other / config.name
        self.assertTrue(config.samefile(shared))
        selection = models.selection_link(self.models, "owner/base")
        models.link_selection(selection, first)
        pin = hub.pinned(self.snapshot, first)
        config.write_bytes(b"bad")
        before = config.stat().st_ino
        self.hub.download_failure = OSError("interrupted")
        self.assertIn("interrupted", self.command("lora", status=1)[-1]["message"])
        self.assertEqual(selection.resolve(), first)
        self.assertEqual(pin.read_text(), COMMIT)
        self.assertEqual(config.stat().st_ino, before)
        self.assertEqual(shared.read_bytes(), b"bad")
        self.hub.download_failure = None
        self.assertEqual(components.fetch("lora", REPO, self.models), first)
        self.assertEqual(shared.read_bytes(), (self.repo / config.name).read_bytes())

    def test_bad_replacement_never_reaches_the_shared_cache(self):
        adapter(self.repo)
        self.command("lora")
        weights = self.snapshot / "adapter_model.safetensors"
        weights.write_bytes(b"bad")
        before = weights.stat().st_ino

        def corrupt(*args, **kwargs):
            downloaded = self.hub.snapshot_download(*args, **kwargs)
            if kwargs["cache_dir"]:
                path = Path(downloaded, weights.name)
                path.write_bytes(path.read_bytes()[:-1] + b"x")
            return downloaded

        with mock.patch("huggingface_hub.snapshot_download", corrupt):
            with self.assertRaisesRegex(models.ModelError, "hash mismatch"):
                components.fetch("lora", REPO, self.models)
        self.assertEqual(weights.stat().st_ino, before)
        self.assertEqual(weights.read_bytes(), b"bad")

    def test_a_repair_that_xet_fails_goes_over_https(self):
        adapter(self.repo)
        self.command("lora")
        weights = self.snapshot / "adapter_model.safetensors"
        original = weights.read_bytes()
        weights.write_bytes(b"bad")

        def refuse(*args, **options):
            if options["max_workers"] == 1:
                raise RuntimeError("429 Too Many Requests")
            return self.hub.snapshot_download(*args, **options)

        with (
            mock.patch("huggingface_hub.constants.HF_HUB_DISABLE_XET", False),
            mock.patch.object(hub, "left_xet", False),
            mock.patch("huggingface_hub.snapshot_download", refuse),
        ):
            self.command("lora")
        self.assertEqual(weights.read_bytes(), original)

    def test_concurrent_repair_replaces_a_blob_only_once(self):
        adapter(self.repo)
        self.command("lora")
        weights = self.snapshot / "adapter_model.safetensors"
        original = weights.read_bytes()
        # Damaged payload with a valid header and unchanged file length.
        weights.write_bytes(original[:-1] + b"x")
        self.hub.downloads.clear()
        ready = threading.Barrier(2, timeout=5)
        resolve = hub.Repository.resolve

        def together(*args, **kwargs):
            repo = resolve(*args, **kwargs)
            ready.wait()
            return repo

        with (
            mock.patch.object(hub.Repository, "resolve", together),
            ThreadPoolExecutor(2) as pool,
        ):
            jobs = [
                pool.submit(components.fetch, "lora", REPO, self.models)
                for _ in range(2)
            ]
            for job in jobs:
                self.assertEqual(job.result(timeout=10), self.snapshot)
        self.assertEqual(self.hub.downloads, [REPO + "/" + weights.name])
        self.assertEqual(weights.read_bytes(), original)

    def test_target_weights_are_not_downloaded_as_a_draft(self):
        (self.repo / "config.json").write_text('{"architectures":["TargetModel"]}')
        (self.repo / "model.safetensors").write_bytes(b"base model")
        error = self.command("draft", status=1)[-1]
        self.assertIn("not a DFlash2 draft", error["message"])
        self.assertEqual(self.hub.downloads, [REPO + "/config.json"])

    def test_draft_weights_must_be_bf16_safetensors(self):
        (self.repo / "config.json").write_text(json.dumps(DRAFT))
        write_safetensors(
            self.repo / "model.safetensors", {"fc.weight": ([1, 1], "F16", bytes(2))}
        )
        with self.assertRaisesRegex(models.ModelError, "BF16"):
            components.fetch("draft", REPO, self.models)

    def test_fractional_draft_can_be_reused_offline(self):
        config = dict(
            DRAFT,
            quantization_config=dict(
                quant_method="fractional_q4", bits=4, group_size=256, format="packed"
            ),
        )
        (self.repo / "config.json").write_text(json.dumps(config))
        write_safetensors(
            self.repo / "model.safetensors",
            {
                "fc.weight_packed": ([1, 128], "U8", bytes(128)),
                "fc.weight_scale": ([1, 1], "F16", bytes(2)),
                "fc.weight_offset": ([1, 1], "F16", bytes(2)),
                "norm.weight": BF16,
            },
        )
        self.assertEqual(components.fetch("draft", REPO, self.models), self.snapshot)
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.assertEqual(
                components.fetch("draft", REPO, self.models), self.snapshot
            )
        self.assertEqual(len(self.hub.downloads), 2)

    def test_draft_types_must_match_the_declared_quantization(self):
        config = self.repo / "config.json"
        path = self.repo / "model.safetensors"
        quant = dict(quant_method="fractional_q4", bits=4, group_size=256)
        nullable = dict(DRAFT, quantization_config=dict(quant, format=None))
        config.write_text(json.dumps(nullable))
        write_safetensors(path, {"fc.weight_scale": ([1], "F16", bytes(2))})
        components._check_weights(path, "draft", config)
        for metadata, name, dtype, error in (
            (None, "fc.weight_packed", "U8", "BF16"),
            (dict(quant, format=""), "fc.weight_scale", "F16", "quantization"),
            (dict(quant, group_size=128), "fc.weight_scale", "F16", "quantization"),
            (quant, "fc.weight_scale", "BF16", "F16"),
            (quant, "norm.weight", "F16", "BF16"),
        ):
            with self.subTest(name=name, dtype=dtype):
                config.write_text(json.dumps(dict(DRAFT, quantization_config=metadata)))
                write_safetensors(
                    path, {name: ([1], dtype, bytes(1 if dtype == "U8" else 2))}
                )
                with self.assertRaisesRegex(models.ModelError, error):
                    components._check_weights(path, "draft", config)

    def test_a_partial_or_corrupt_adapter_is_not_selected(self):
        (self.repo / "adapter_config.json").write_text(json.dumps(LORA))
        with self.assertRaisesRegex(models.ModelError, "adapter_model"):
            components.fetch("lora", REPO, self.models)
        self.assertEqual(self.hub.downloads, [])
        (self.repo / "adapter_model.safetensors").write_bytes(b"truncated")
        with self.assertRaisesRegex(models.ModelError, "invalid adapter_model"):
            components.fetch("lora", REPO, self.models)

    def test_a_wrong_peft_type_stops_before_the_download(self):
        adapter(self.repo)
        (self.repo / "adapter_config.json").write_text('{"peft_type":"IA3"}')
        with self.assertRaisesRegex(models.ModelError, "not a PEFT LoRA"):
            components.fetch("lora", REPO, self.models)
        self.assertEqual(self.hub.downloads, [REPO + "/adapter_config.json"])

    def test_a_hub_failure_keeps_its_kind(self):
        self.hub.failure = missing_repository()
        error = self.command("draft", status=1)[-1]
        self.assertEqual(error["kind"], hub.failure_kind(self.hub.failure))

    def test_unsafe_folders_and_local_paths_are_refused_before_resolution(self):
        for tail in ("", "/", "/de", "de/", "a//b", "a/../b", ".", "*", "a:b", "a\\b"):
            with self.subTest(tail=tail):
                self.command("lora", REPO + ":" + tail, status=1)
        self.command("lora", str(self.repo), status=1)
        self.command("draft", REPO + ":subfolder", status=1)
        self.assertEqual(self.hub.requests, [])

    def test_a_downloaded_component_survives_removal_of_a_model_using_it(self):
        adapter(self.repo / "de/peft")
        source = REPO + ":de/peft"
        first = components.fetch("lora", source, self.models)
        pin = hub.pinned(self.snapshot, first)
        self.assertEqual(pin.read_text(), COMMIT)
        self.assertEqual(models.selection_links(self.models), [])

        # Another app selection has fetched a newer default branch. Its
        # component must not retire the pin for the first one's exact path.
        newer = "c" * 40
        self.hub.publish(REPO, newer, lambda p: adapter(p / "de/peft"))
        (hub.folder(REPO) / "refs/main").write_text(newer)
        second = components.fetch("lora", source, self.models)
        self.assertNotEqual(first, second)
        self.assertEqual(hub.release(list(first.iterdir()), [], set()), 0)
        self.assertTrue((first / "adapter_model.safetensors").is_file())

        # Removing that component from the Hub cache retires its owner.
        for entry in first.iterdir():
            entry.unlink()
        first.rmdir()
        self.assertFalse(hub._pinned_elsewhere(self.snapshot, set()))
        self.assertFalse(pin.exists())
        self.assertTrue((second / "adapter_model.safetensors").is_file())

    def test_only_a_verified_adapter_subfolder_pin_can_spare_the_rest(self):
        adapter(self.repo / "de")
        folder = components.fetch("lora", REPO + ":de", self.models)
        pin = hub.pinned(self.snapshot, folder)
        manifest = components._manifest(self.snapshot, "lora", "de/")
        owner = hub.PIN_OWNERS / pin.parent.name
        # Both entries name the same blob. Releasing the base link must leave
        # the adapter's link and the shared bytes intact.
        name = "adapter_config.json"
        (self.repo / "config.json").write_bytes((folder / name).read_bytes())
        base = self.hub.fetch(REPO, "config.json", COMMIT)
        for path in (pin, owner, manifest):
            with self.subTest(damaged=path.name):
                original = path.read_bytes()
                path.write_bytes(b"{}")
                self.assertEqual(hub.release([base], [], set()), 0)
                self.assertTrue(base.is_file())
                path.write_bytes(original)
        self.assertEqual(hub.release([base, *folder.iterdir()], [], set()), 0)
        self.assertFalse(base.is_symlink())
        self.assertEqual(
            (folder / name).read_bytes(), (self.repo / "config.json").read_bytes()
        )
        self.assertTrue(pin.is_file())

    def test_root_component_keeps_the_entire_snapshot(self):
        adapter(self.repo)
        components.fetch("lora", REPO, self.models)
        (self.repo / "model.safetensors").write_bytes(b"base model")
        entry = self.hub.fetch(REPO, "model.safetensors", COMMIT)
        self.assertEqual(hub.release([entry], [], set()), 0)
        self.assertEqual(entry.read_bytes(), b"base model")

    def test_a_removal_during_download_cannot_publish_a_missing_file(self):
        adapter(self.repo)
        self.models.mkdir()
        download = hub.Repository.download

        def race(repo, names):
            with (self.models / ".install.lock").open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                files = download(repo, names)
                files["adapter_config.json"].unlink()
                return files

        with mock.patch.object(hub.Repository, "download", race):
            with self.assertRaisesRegex(models.ModelError, "missing adapter_config"):
                components.fetch("lora", REPO, self.models)
        self.assertFalse(hub.pinned(self.snapshot, self.snapshot).exists())

    def test_cancellation_does_not_pin_an_incomplete_snapshot(self):
        adapter(self.repo)
        with mock.patch.object(
            hub.Repository, "download", side_effect=models.Stopped(signal.SIGTERM)
        ):
            self.assertEqual(
                models.main(
                    [
                        "--models",
                        str(self.models),
                        "component",
                        "--kind",
                        "lora",
                        "--repo",
                        REPO,
                    ]
                ),
                143,
            )
        self.assertFalse(hub.pinned(self.snapshot, self.snapshot).exists())

import argparse
import contextlib
import errno
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx

from dev.tests.installer_fixtures import FakeHub, http_error, missing_repository
from install import hub
from install import models as installer
from server import serve_options


class InstallerTest(unittest.TestCase):
    """Selections, their links and the Hub cache pins that keep an
    installation's snapshots."""

    MODEL_ID = "community/My-Splash.Model_1"
    REVISION = "a" * 40

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.fixture_number = 0
        # Never use real user credentials or contact the network in these
        # tests. huggingface_hub read HF_HUB_OFFLINE when it was imported, so
        # clearing os.environ leaves the caller's setting in force. Whose each
        # pin is goes beside the test's caches, not in Application Support.
        for patch in (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("huggingface_hub.get_token", return_value=None),
            mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", False),
            mock.patch.object(hub, "PIN_OWNERS", self.root / "pin-owners"),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.api = self.start_patch("huggingface_hub.HfApi")
        self.manifest_download = self.start_patch("huggingface_hub.hf_hub_download")
        self.download = self.start_patch("huggingface_hub.snapshot_download")

    def start_patch(self, name):
        patch = mock.patch(name)
        value = patch.start()
        self.addCleanup(patch.stop)
        return value

    def snapshot_fixture(self, *, revision=None, beside=None):
        """A snapshot of MODEL_ID at revision, in the repository of the
        snapshot beside or in a Hub cache of its own, its one file linked to
        its blob as the Hub cache links them."""
        self.fixture_number += 1
        repository = (
            beside.parent.parent
            if beside
            else self.root
            / f"cache-{self.fixture_number}"
            / ("models--" + self.MODEL_ID.replace("/", "--"))
        )
        snapshot = repository / "snapshots" / (revision or self.REVISION)
        snapshot.mkdir(parents=True)
        blob = repository / "blobs" / f"config-{self.fixture_number}"
        blob.parent.mkdir(exist_ok=True)
        blob.write_text("{}\n")
        (snapshot / "config.json").symlink_to(os.path.relpath(blob, snapshot))
        return snapshot

    def test_accepts_full_hub_ids_without_name_or_owner_allowlist(self):
        for model_id in (
            self.MODEL_ID,
            "a/b",
            "other-team/finetune",
            "incoai/anything",
        ):
            with self.subTest(model=model_id):
                self.assertEqual(installer.validate_repo_id(model_id), model_id)
                self.assertEqual(serve_options.parse_model_id(model_id), model_id)
                self.assertEqual(
                    installer.selection_link(self.root, model_id), self.root / model_id
                )

    def test_missing_or_invalid_model_fails_before_creating_or_downloading(self):
        destination = self.root / "uncreated"
        base = ["--models", str(destination)]
        cases = [
            None,
            "short-name",
            "../outside",
            "owner/repo/extra",
            "owner/../repo",
            "https://huggingface.co/owner/repo",
            "owner/repo.git",
            "owner/repo--one",
            "owner/repo..one",
            "owner/-repo",
            "owner/repo.",
            "owner/" + "x" * 97,
            "owner/repo\n",
            "owner\\repo",
            " owner/repo",
            "",
        ]
        for model in cases:
            args = (
                [*base, "prepare"]
                if model is None
                else [*base, "--model", model, "prepare"]
            )
            with (
                self.subTest(model=model),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as raised:
                    installer.main(args)
                self.assertEqual(raised.exception.code, 2)
        self.api.assert_not_called()
        self.download.assert_not_called()
        self.assertFalse(destination.exists())
        with self.assertRaises(installer.ModelError):
            installer.validate_repo_id(None)
        with self.assertRaises(argparse.ArgumentTypeError):
            serve_options.parse_model_id("short-name")

    def test_a_selection_validates_its_model_before_creating_paths(self):
        models = self.root / "uncreated"
        with self.assertRaises(installer.ModelError):
            installer.Selection.of(models, "../outside")
        self.assertFalse(models.exists())

    def test_command_line_takes_required_model_before_command(self):
        args = installer.parse_args(["--model", self.MODEL_ID, "prepare"])
        self.assertEqual((args.command, args.model), ("prepare", self.MODEL_ID))

    def test_prepare_json_progress_has_downloads_report_their_progress(self):
        reporting = []
        base = ["--models", str(self.root), "--model", self.MODEL_ID, "prepare"]
        with (
            mock.patch.object(hub, "json_progress", False),
            mock.patch("huggingface_hub.utils.disable_progress_bars") as bars,
            mock.patch(
                "install.upstream.prepare",
                side_effect=lambda selection: reporting.append(
                    (hub.json_progress, bars.call_count)
                ),
            ),
        ):
            self.assertEqual(installer.main(base), 0)
            self.assertEqual(installer.main([*base, "--json-progress"]), 0)
        # JSON lines in place of huggingface_hub's bars, which would break them.
        self.assertEqual(reporting, [(False, 0), (True, 1)])
        # Only prepare downloads.
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            installer.parse_args(
                ["--model", self.MODEL_ID, "verify", "--json-progress"]
            )

    def test_prepare_reports_a_failure_by_its_kind(self):
        # The Hub has no such model, and nothing installed or cached stands
        # in: the error event carries the class the app words, and the
        # message the launcher records, with or without progress.
        FakeHub(self, self.root / "hub")
        argv = ["--models", str(self.root), "--model", self.MODEL_ID, "prepare"]
        message = (
            f"cannot resolve {self.MODEL_ID}: {hub.reason(missing_repository())}; "
            "neither this installation nor the Hub cache records a commit for "
            "the default branch"
        )
        for progress in ([], ["--json-progress"]):
            with (
                self.subTest(progress=progress),
                mock.patch.object(hub, "json_progress", False),
                mock.patch("huggingface_hub.utils.disable_progress_bars"),
                contextlib.redirect_stdout(io.StringIO()) as output,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(installer.main([*argv, *progress]), 1)
            self.assertEqual(
                json.loads(output.getvalue()),
                {"event": "error", "kind": "not_found", "message": message},
            )

    def test_prepare_fetches_a_loop_adapter_that_a_start_offline_serves(self):
        """prepare --loop-adapter, which takes no model, fetches the adapter's
        folder into the Hub cache, where a start without the Hub (--offline,
        as the app starts) serves it; one the cache holds is taken again
        without a request, so the Hub need not answer then."""
        fake = FakeHub(self, self.root / "hub")
        adapter = serve_options.HubLoopAdapter("owner/looped", "mlx/default_t2")
        commit = "b" * 40

        def build(path):
            for folder in ("mlx/default_t2", "mlx/default_t3"):
                (path / folder).mkdir(parents=True)
                for name in serve_options.LOOP_ADAPTER_FILES:
                    (path / folder / name).write_text(f"{folder}/{name}")

        fake.publish(adapter.repo, commit, build)
        names = [f"{adapter.folder}/{n}" for n in serve_options.LOOP_ADAPTER_FILES]
        argv = ["--models", str(self.root), "prepare", "--loop-adapter", str(adapter)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(installer.main(argv), 0)
        self.assertEqual(sorted(fake.downloads), [f"{adapter.repo}/{n}" for n in names])
        folder = fake.snapshot(adapter.repo, commit) / adapter.folder
        requests = len(fake.requests)
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.assertEqual(hub.loop_adapter_folder(adapter), folder)
        self.assertEqual(len(fake.requests), requests)
        # Fetched, it is prepared again with the Hub unreachable, unasked.
        fake.failure = OSError("Network is unreachable")
        fake.requests.clear()
        with (
            mock.patch.object(hub, "json_progress", False),
            mock.patch("huggingface_hub.utils.disable_progress_bars"),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(installer.main([*argv, "--json-progress"]), 0)
        self.assertEqual((fake.requests, output.getvalue()), ([], ""))
        self.assertEqual(len(fake.downloads), 2)
        # The other adapter, which the cache lacks, needs the Hub: without
        # it, prepare says so, by the kind the app words, though the snapshot
        # that stands in holds this one.
        other = serve_options.HubLoopAdapter(adapter.repo, "mlx/default_t3")
        fake.failure = httpx.ConnectError("Network is unreachable")
        for offline, why, kind in (
            (True, "HF_HUB_OFFLINE is set", None),
            (False, "Network is unreachable", "offline"),
        ):
            with (
                self.subTest(offline=offline),
                mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", offline),
                contextlib.redirect_stdout(io.StringIO()) as output,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(installer.main([*argv[:-1], str(other)]), 1)
            self.assertEqual(
                json.loads(output.getvalue()),
                {
                    "event": "error",
                    "kind": kind,
                    "message": f"could not reach the Hub ({why}), and the Hub "
                    f"cache lacks {other.folder}/loop_adapter_mlx.json of "
                    f"{other.repo}",
                },
            )
        self.assertEqual(fake.requests, [(adapter.repo, None)])
        # Every other command, and prepare without an adapter, names a model.
        for command in (["prepare"], ["verify"], ["link"], ["remove"]):
            with (
                self.subTest(command=command),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                installer.parse_args(command)
        # A model's options without one are refused, not dropped.
        adapter = ["prepare", "--loop-adapter", str(other)]
        for options, refusal in (
            (["--revision", "main"], "--revision needs --model"),
            (["--language-only"], "--language-only needs --model"),
            (
                ["--draft-model", "owner/draft", "--draft-revision", "main"],
                "--draft-model and --draft-revision need --model",
            ),
        ):
            with (
                self.subTest(options=options),
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                installer.parse_args([*options, *adapter])
            self.assertIn(refusal, error.getvalue())

    def test_a_loop_adapter_download_that_fails_is_worded_by_its_kind(self):
        """A connection that drops once the Hub has named the adapter's
        commit fails prepare --loop-adapter with the error event the app
        words, as a model's download does, not a traceback."""
        fake = FakeHub(self, self.root / "hub")
        adapter = serve_options.HubLoopAdapter("owner/looped", "mlx/default_t2")

        def build(path):
            (path / adapter.folder).mkdir(parents=True)
            for name in serve_options.LOOP_ADAPTER_FILES:
                (path / adapter.folder / name).write_text(name)

        fake.publish(adapter.repo, "b" * 40, build)
        fake.download_failure = httpx.ConnectError("No route to host")
        argv = ["--models", str(self.root), "prepare", "--json-progress"]
        with (
            mock.patch.object(hub, "json_progress", False),
            mock.patch("huggingface_hub.utils.disable_progress_bars"),
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            status = installer.main([*argv, "--loop-adapter", str(adapter)])
        self.assertEqual(status, 1)
        self.assertEqual(
            json.loads(output.getvalue().splitlines()[-1]),
            {
                "event": "error",
                "kind": "offline",
                "message": f"cannot fetch {adapter}: No route to host",
            },
        )

    def test_a_disk_that_fills_outside_the_download_is_worded_by_its_kind(self):
        # The installer's own write, as it puts the model together, fails
        # for want of room: the error event carries the kind a download's
        # full disk has, which the app words, where it had none.
        argv = ["--models", str(self.root), "--model", self.MODEL_ID, "prepare"]
        full = OSError(errno.ENOSPC, "No space left on device")
        for command in (argv, [*argv[:-1], "remove"]):
            target = "prepare" if command[-1] == "prepare" else "remove"
            with (
                self.subTest(command=target),
                mock.patch(f"install.upstream.{target}", side_effect=full),
                contextlib.redirect_stdout(io.StringIO()) as output,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(installer.main(command), 1)
            self.assertEqual(json.loads(output.getvalue())["kind"], "disk")

    def test_variant_model_ids_parse_and_name_selection_links(self):
        self.assertEqual(
            installer.split_model_id("owner/repo:UD-Q4_K_M"),
            ("owner/repo", "UD-Q4_K_M"),
        )
        self.assertEqual(installer.split_model_id("owner/repo"), ("owner/repo", None))
        self.assertEqual(
            serve_options.parse_model_id("owner/repo:UD-Q4_K_M"),
            "owner/repo:UD-Q4_K_M",
        )
        for bad in ("owner/repo:", "owner/repo:a b", "owner/repo:..", "owner:v"):
            with self.assertRaises(installer.ModelError):
                installer.split_model_id(bad)
        with self.assertRaises(argparse.ArgumentTypeError):
            serve_options.parse_model_id("owner/repo:")
        models = self.root / "models"
        self.assertEqual(
            installer.selection_link(models, "owner/repo:UD-Q4_K_M"),
            models / "owner" / "repo:UD-Q4_K_M",
        )
        self.assertEqual(
            installer.selection_link(models, "owner/repo"), models / "owner/repo"
        )

    def test_a_draft_revision_selects_an_installation_of_its_own(self):
        # Each draft revision is its own installation; without one, a
        # selection keeps the link it had before the option.
        models = self.root / "models"
        link = installer.selection_link
        pinned = link(models, "owner/repo", draft_revision="e" * 40)
        self.assertEqual(pinned, link(models, "owner/repo", draft_revision="e" * 40))
        self.assertNotIn(
            pinned,
            (
                link(models, "owner/repo", draft_revision="f" * 40),
                link(models, "owner/repo"),
            ),
        )
        self.assertEqual(
            link(models, "owner/repo", revision="b" * 40),
            installer._hashed_link(models, ["owner/repo", "b" * 40, False, None]),
        )

    def test_a_draft_revision_of_a_local_draft_directory_is_refused(self):
        draft = self.root / "draft"
        draft.mkdir()
        for arguments in (
            ["--draft-model", str(draft), "--draft-revision", "main"],
            ["--draft-revision", "main", "--draft-model", str(draft)],
        ):
            with (
                self.subTest(arguments=arguments),
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                installer.parse_args(["--model", "owner/repo", *arguments, "link"])
            self.assertIn(installer.DRAFT_REVISION_OF_A_DIRECTORY, error.getvalue())
        parsed = installer.parse_args(
            ["--model", "owner/repo", "--draft-model", "owner/draft"]
            + ["--draft-revision", "main", "link"]
        )
        self.assertEqual(
            (parsed.draft_model, parsed.draft_revision), ("owner/draft", "main")
        )

    def test_link_prints_the_selection_link_of_the_source_options(self):
        # make's MODEL_ROOT is this output; a relative draft folder names the
        # installation splash serve --draft-model selects from the same folder.
        models = self.root / "models"
        draft = self.root / "draft"
        draft.mkdir()
        for arguments, options in (
            (["--model", "owner/repo:UD-Q4_K_M"], {}),
            (
                ["--model", "owner/repo", "--revision", "b" * 40, "--language-only"]
                + ["--draft-model", os.path.relpath(draft)],
                {
                    "revision": "b" * 40,
                    "language_only": True,
                    "draft_model": str(draft.resolve()),
                },
            ),
            (
                ["--model", "owner/repo", "--draft-revision", "e" * 40],
                {"draft_revision": "e" * 40},
            ),
        ):
            with (
                self.subTest(arguments=arguments),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(
                    installer.main(["--models", str(models), *arguments, "link"]), 0
                )
            link = installer.selection_link(models.resolve(), arguments[1], **options)
            self.assertEqual(output.getvalue(), f"{link}\n")

    def test_a_splash_package_is_refused_with_its_mlx_model(self):
        models = self.root / "models"
        for name, replacement in installer.PACKAGE_REPLACEMENTS.items():
            with self.subTest(format=name):
                # A link to a folder outside any Hub cache.
                package = self.root / "packages" / name
                package.mkdir(parents=True)
                (package / "manifest.json").write_text(
                    json.dumps({"format": {"name": name}})
                )
                link = installer.selection_link(models, self.MODEL_ID)
                link.parent.mkdir(parents=True, exist_ok=True)
                link.unlink(missing_ok=True)
                link.symlink_to(package, target_is_directory=True)
                errors = io.StringIO()
                with contextlib.redirect_stderr(errors):
                    result = installer.main(
                        ["--models", str(models), "--model", self.MODEL_ID, "verify"]
                    )
                self.assertEqual(result, 1)
                self.assertIn(
                    f"{self.MODEL_ID} is a Splash package, which Splash no longer "
                    f"loads; serve the MLX model of its family instead: splash "
                    f"serve --model {replacement}",
                    errors.getvalue(),
                )
                # Only a Hub cache folder is named for deletion.
                self.assertNotIn("can be deleted", errors.getvalue())
        # Another tool's manifest.json names no package format.
        installer.refuse_package(self.MODEL_ID, {"format": "other"})
        installer.refuse_package(self.MODEL_ID, [])
        self.download.assert_not_called()

    def test_publish_refuses_to_replace_a_real_directory(self):
        snapshot = self.snapshot_fixture()
        destination = self.root / "occupied"
        destination.mkdir()
        with self.assertRaisesRegex(installer.ModelError, "non-symlink"):
            installer.link_selection(destination, snapshot)

    def test_shared_hub_cache_keeps_each_installation_revision_pinned(self):
        from huggingface_hub import scan_cache_dir

        first = self.snapshot_fixture()
        second = self.snapshot_fixture(revision="b" * 40, beside=first)
        cache = first.parent.parent.parent
        refs = first.parent.parent / "refs"
        refs.mkdir(exist_ok=True)
        (refs / "main").write_text("b" * 40)
        install_a = self.root / "install-a" / self.MODEL_ID
        install_b = self.root / "install-b" / self.MODEL_ID
        pin_a = hub.pin(first, self.MODEL_ID, install_a)
        pin_b = hub.pin(second, self.MODEL_ID, install_b)
        self.assertNotEqual(pin_a.parent, pin_b.parent)
        self.assertEqual((refs / "main").read_text(), "b" * 40)
        scanned = scan_cache_dir(cache)
        self.assertFalse(scanned.warnings)
        revisions = next(iter(scanned.repos)).revisions
        self.assertEqual(len(revisions), 2)
        self.assertTrue(all(revision.refs for revision in revisions))

    def test_an_existing_pin_needs_no_cache_write(self):
        snapshot = self.snapshot_fixture()
        destination = self.root / "models" / self.MODEL_ID
        ref = hub.pin(snapshot, self.MODEL_ID, destination)
        with mock.patch.object(
            hub.os, "replace", side_effect=AssertionError("cache write")
        ):
            self.assertEqual(hub.pin(snapshot, self.MODEL_ID, destination), ref)
        self.assertEqual(ref.read_text(), self.REVISION)

    def test_pins_are_written_where_hard_links_are_unsupported(self):
        snapshot = self.snapshot_fixture()
        destination = self.root / "models" / self.MODEL_ID
        with mock.patch.object(
            hub.os,
            "link",
            side_effect=OSError(errno.ENOTSUP, "Operation not supported"),
        ):
            hub.pin(snapshot, self.MODEL_ID, destination)
        refs = list((snapshot.parent.parent / "refs/splash").glob("*/*"))
        self.assertEqual([ref.read_text() for ref in refs], [self.REVISION])

    def test_an_invalid_existing_pin_is_not_ignored(self):
        snapshot = self.snapshot_fixture()
        destination = self.root / "models" / self.MODEL_ID
        hub.pin(snapshot, self.MODEL_ID, destination).write_text("wrong")
        with self.assertRaisesRegex(
            installer.ModelError, "invalid installed snapshot reference"
        ):
            hub.pin(snapshot, self.MODEL_ID, destination)

    def test_a_read_only_cache_keeps_a_verified_installation_usable(self):
        snapshot = self.snapshot_fixture()
        destination = self.root / "models" / self.MODEL_ID
        for code in (errno.EACCES, errno.EPERM, errno.EROFS):
            with self.subTest(errno=code):
                errors = io.StringIO()
                with (
                    mock.patch.object(
                        hub.os, "replace", side_effect=OSError(code, "read only")
                    ),
                    contextlib.redirect_stderr(errors),
                ):
                    hub.repair_pins(destination, [(snapshot, self.MODEL_ID)])
                self.assertIn("external cache pruning", errors.getvalue())

    def test_a_failed_retirement_keeps_the_current_pin(self):
        snapshot = self.snapshot_fixture()
        destination = self.root / "models" / self.MODEL_ID
        ref = hub.pin(snapshot, self.MODEL_ID, destination)
        old = ref.parent / ("b" * 40)
        old.write_text("b" * 40)
        errors = io.StringIO()
        with (
            mock.patch.object(
                Path, "unlink", side_effect=PermissionError(errno.EACCES, "read only")
            ),
            contextlib.redirect_stderr(errors),
        ):
            hub.repair_pins(destination, [(snapshot, self.MODEL_ID)])
        self.assertEqual(ref.read_text(), self.REVISION)
        self.assertTrue(old.exists())
        self.assertIn("could not retire", errors.getvalue())

    def test_repairing_one_installation_retires_only_its_old_pins(self):
        first = self.snapshot_fixture()
        second = self.snapshot_fixture(revision="b" * 40, beside=first)
        destination = self.root / "install-a" / self.MODEL_ID
        other = self.root / "install-b" / self.MODEL_ID
        old_pin = hub.pin(first, self.MODEL_ID, destination)
        other_pin = hub.pin(first, self.MODEL_ID, other)
        hub.repair_pins(destination, [(second, self.MODEL_ID)])
        self.assertFalse(old_pin.exists())
        self.assertTrue(other_pin.exists())
        self.assertEqual([p.read_text() for p in old_pin.parent.iterdir()], ["b" * 40])

    def test_the_hub_must_resolve_a_commit(self):
        self.api.return_value.model_info.return_value = SimpleNamespace(
            sha="main", siblings=[]
        )
        with self.assertRaisesRegex(installer.ModelError, "did not resolve"):
            hub.Repository.resolve(self.MODEL_ID)

    def test_hub_errors_redact_the_token_and_say_how_to_authenticate(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_testdistributiontoken"}):
            message = hub.reason(
                RuntimeError("network unavailable hf_testdistributiontoken")
            )
        self.assertEqual(message, "network unavailable [redacted]")
        for status in (401, 403, 404, 500):
            with self.subTest(status=status):
                self.assertEqual(
                    "hf auth login" in hub.reason(http_error(status)),
                    status in (401, 403),
                )

    def test_a_refusal_of_a_listing_says_what_the_app_words_it_by(self):
        """A token that the Hub no longer knows is refused as the repository is
        looked up, before any file: with the status and the account, as a refused
        file is. So is what is then missing of the snapshot that stands in."""
        snapshot = self.snapshot_fixture()
        cache = snapshot.parents[2]
        details = {"status": 401, "signed_in": True}
        self.api.return_value.model_info.side_effect = http_error(401)
        with (
            mock.patch.dict(os.environ, {"HF_TOKEN": "hf_of_no_one"}),
            mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(cache)),
        ):
            with self.assertRaises(installer.ModelError) as caught:
                hub.Repository.resolve("owner/other")
            self.assertEqual(caught.exception.kind, "auth")
            self.assertEqual(caught.exception.details, details)
            repository = hub.Repository.resolve(self.MODEL_ID, self.REVISION)
            with self.assertRaises(installer.ModelError) as caught:
                repository.file("model.safetensors")
            self.assertEqual(caught.exception.details, details)

    def test_a_token_goes_to_no_other_computer_in_the_clear(self):
        from huggingface_hub import constants
        from huggingface_hub.utils import build_hf_headers

        sent = []

        def refuse(*_, **__):
            sent.append(build_hf_headers().get("authorization"))
            raise http_error(401)

        self.api.return_value.model_info.side_effect = refuse
        for endpoint, goes in (
            (None, True),
            ("https://hub.example", True),
            ("http://127.0.0.1:8000", True),
            ("http://localhost", True),
            ("http://hub.example", False),
            ("HTTP://hub.example/huggingface", False),
            ("http://127.0.0.1.hub.example", False),
        ):
            given = {"HF_ENDPOINT": endpoint} if endpoint else {}
            with (
                self.subTest(endpoint=endpoint),
                mock.patch.dict(os.environ, {"HF_TOKEN": "hf_of_no_one", **given}),
                mock.patch(
                    "huggingface_hub.utils._headers.get_token",
                    return_value="hf_of_no_one",
                ),
                mock.patch.object(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False),
                self.assertRaises(installer.ModelError) as caught,
            ):
                hub.Repository.resolve(self.MODEL_ID)
            self.assertEqual(sent.pop(), "Bearer hf_of_no_one" if goes else None)
            self.assertIs(caught.exception.details["signed_in"], goes)
            told = f"HF_ENDPOINT, {endpoint}, is not https" in str(caught.exception)
            self.assertIs(told, not goes)

    def test_the_engine_gets_no_token(self):
        engine = self.root / "engine"
        engine.write_text("#!/bin/sh\n/usr/bin/env\n")
        engine.chmod(0o755)
        tokens = {"HF_TOKEN": "hf_of_no_one", "HUGGING_FACE_HUB_TOKEN": "hf_older"}
        with (
            mock.patch.dict(os.environ, {**tokens, "KEPT": "1"}),
            mock.patch.object(installer.paths, "BINARY", engine),
        ):
            environment = installer.run_engine([], "check")
        self.assertIn("KEPT=1", environment)
        self.assertNotIn("TOKEN", environment)

    def test_installation_lock_is_exclusive(self):
        with mock.patch.object(installer.fcntl, "flock") as flock:
            with installer.installation_lock(self.root):
                pass
        self.assertEqual(
            [call.args[1] for call in flock.call_args_list],
            [
                installer.fcntl.LOCK_EX | installer.fcntl.LOCK_NB,
                installer.fcntl.LOCK_UN,
            ],
        )


class ScriptEntryTests(unittest.TestCase):
    """The launcher runs install/models.py as a script: errors raised in the
    other installer modules must reach the user as one line, as they do
    through package imports."""

    def run_script(self, *arguments):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(installer.__file__).resolve()),
                    "--models",
                    str(root / "models"),
                    *arguments,
                ],
                env={
                    "HOME": str(root / "home"),
                    "HF_HUB_OFFLINE": "1",
                    "HF_HUB_CACHE": str(root / "hub"),
                },
                capture_output=True,
                text=True,
                timeout=60,
            )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 1, output)
        self.assertNotIn("Traceback", output)
        return output

    def test_an_uncached_model_offline_is_one_error_line(self):
        output = self.run_script("--model", "someone/not-cached", "prepare")
        self.assertIn("error: cannot resolve someone/not-cached", output)

    def test_verifying_nothing_installed_is_one_error_line(self):
        output = self.run_script("--model", "someone/model:Q4_K_M", "verify")
        self.assertIn("error: someone/model:Q4_K_M is not installed in ", output)

    def test_installer_runs_as_a_script(self):
        # As the launcher and make run it: by path, from any working
        # directory.
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run(
                [sys.executable, str(Path(installer.__file__).resolve()), "--help"],
                cwd=temporary,
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_an_interrupted_installer_exits_without_waiting_for_its_downloads(self):
        # Interrupted, a download goes on in huggingface_hub's pool, whose
        # thread the interpreter would join at exit, a minute here.
        script = (
            "import runpy, time\n"
            "from concurrent.futures import ThreadPoolExecutor\n"
            "from install import upstream\n"
            "from install import models\n"
            "def prepare(selection):\n"
            "    ThreadPoolExecutor(1).submit(time.sleep, 60)\n"
            "    raise models.Stopped(2)\n"
            "upstream.prepare = prepare\n"
            "runpy.run_path('install/models.py', run_name='__main__')\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    script,
                    "--models",
                    temporary,
                    "--model",
                    "someone/model",
                    "prepare",
                ],
                cwd=Path(installer.__file__).resolve().parents[1],
                env={"HOME": temporary, "HF_HUB_OFFLINE": "1"},
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertEqual(
            (result.returncode, result.stdout, result.stderr), (130, "", "")
        )

    def test_a_stopped_installer_removes_its_scratch_folder(self):
        # Its target's first megabytes wait in $TMPDIR while it downloads:
        # 11 MB that a SIGTERM left behind.
        script = (
            "import runpy, tempfile, time\n"
            "from install import upstream\n"
            "def prepare(selection):\n"
            "    with tempfile.TemporaryDirectory(prefix='splash-target-'):\n"
            "        print('started', flush=True)\n"
            "        time.sleep(30)\n"
            "upstream.prepare = prepare\n"
            "runpy.run_path('install/models.py', run_name='__main__')\n"
        )
        for number in (signal.SIGINT, signal.SIGTERM):
            with (
                self.subTest(signal=number.name),
                tempfile.TemporaryDirectory() as temporary,
            ):
                scratch = Path(temporary) / "tmp"
                scratch.mkdir()
                with subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        script,
                        "--models",
                        temporary,
                        "--model",
                        "someone/model",
                        "prepare",
                    ],
                    cwd=Path(installer.__file__).resolve().parents[1],
                    env={
                        "HOME": temporary,
                        "HF_HUB_OFFLINE": "1",
                        "TMPDIR": str(scratch),
                    },
                    stdout=subprocess.PIPE,
                    text=True,
                ) as program:
                    self.assertEqual(program.stdout.readline(), "started\n")
                    self.assertEqual(len(list(scratch.iterdir())), 1)
                    program.send_signal(number)
                    self.assertEqual(program.wait(30), 128 + number)
                self.assertEqual(list(scratch.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

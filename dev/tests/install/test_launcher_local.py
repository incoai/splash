import io
import json
import os
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.tests.installer_fixtures import (
    DENSE,
    DRAFT_COMMIT,
    GGML,
    MOE,
    cached_snapshot,
    draft_dir,
    fixture,
    mlx_target,
    tensor_table,
    vision_fixture,
    write_gguf,
    write_target,
)
from dev.tests.server_fixtures import (
    console_written,
    keep_stop_signals,
    server_arguments,
)
from install import assembly, hub, launcher, local
from server import server as api


class LocalServeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.dict(os.environ))
        os.environ.pop("SPLASH_PORT", None)
        os.environ["HF_HUB_CACHE"] = str(self.root / "cache")
        # The preparation the launcher runs records whose each pin is in its
        # home's Application Support (paths.PIN_OWNERS): the test's, not the
        # account's.
        os.environ["HOME"] = str(self.root / "home")
        keep_stop_signals(self)
        self.enterContext(mock.patch.object(launcher, "RUNTIME_DIR", self.root / "run"))
        self.enterContext(
            mock.patch.object(launcher.paths, "MODELS", self.root / "models")
        )
        self.enterContext(mock.patch.object(launcher, "_check_port"))
        self.enterContext(mock.patch.object(launcher, "_version", return_value="test"))

    @staticmethod
    def prepared_towers():
        """The preparation helper as the launcher runs it, but for the
        engine's vision-check, which refuses the fixtures' towers
        (installer_fixtures.prepared_towers)."""
        run = launcher._run_held
        helper = (
            "import runpy; from unittest import mock; from install import upstream; "
            "mock.patch.object(upstream, 'check_vision').start(); "
            "runpy.run_module('install.local', run_name='__main__', alter_sys=True)"
        )

        def run_held(command, **options):
            module = command.index("-m")
            return run(
                [*command[:module], "-c", helper, *command[module + 2 :]], **options
            )

        return mock.patch.object(launcher, "_run_held", run_held)

    def gguf(self):
        return write_target(
            self.root / "my model.gguf", fixture(native=True), tensor_table()
        )

    def serve(self, target, *options):
        with (
            # Hosted macOS runners expose a virtual GPU. Runtime/device
            # checks have their own tests; keep local preparation real.
            mock.patch.object(launcher, "_ensure_runtime") as setup,
            mock.patch.object(
                launcher,
                "_ensure_installed",
                side_effect=AssertionError("Hub installation"),
            ),
            mock.patch.object(launcher.os, "execve") as execute,
        ):
            result = launcher.main(
                [
                    "serve",
                    "--model",
                    "local/my-model",
                    "--model-dir",
                    str(target),
                    *options,
                ]
            )
        setup.assert_called_once_with()
        return result, execute

    def test_desktop_prepares_the_same_local_selection_before_fetching_options(self):
        target = self.gguf()
        draft = draft_dir(self.root / "my draft", MOE)
        result = subprocess.run(
            [
                str(launcher.paths.PYTHON),
                "-I",
                "-B",
                "-u",
                str(launcher.ROOT / "install/local.py"),
                "--models",
                str(launcher.paths.MODELS),
                "--draft-model",
                str(draft),
                "--",
                str(target),
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=True,
        )
        selection = Path(result.stdout.strip())
        record = assembly.verify(selection, full=True)
        self.assertEqual(record["family"], MOE.name)
        self.assertIn("quantizable_weights", record)
        self.assertIn("reasoning", record)
        _, execute = self.serve(target, "--draft-model", str(draft))
        self.assertEqual(
            Path(server_arguments(execute.call_args.args[1])[0]), selection
        )

    def test_local_gguf_is_prepared_by_splash_python_and_served_without_the_hub(self):
        target = self.gguf()
        draft = draft_dir(self.root / "my draft", MOE)
        result, execute = self.serve(
            target, "--draft-model", str(draft), "--max-context", "8K"
        )
        self.assertIsNone(result)
        execute.assert_called_once()
        binary, command, environment = execute.call_args.args
        self.assertEqual(binary, str(launcher.paths.PYTHON))
        with mock.patch.dict(os.environ, environment):
            served = api.parse_args(server_arguments(command))
        self.assertEqual(served.model, "local/my-model")
        self.assertEqual(served.max_context, 8192)
        prepared = Path(server_arguments(command)[0])
        record = assembly.verify(prepared, full=True)
        self.assertEqual(record["sources"]["target"]["repo"], str(target))
        self.assertEqual(record["sources"]["draft"]["repo"], str(draft))
        self.assertEqual(record["vision_format"], "none")

    def test_local_gguf_filename_symlink_and_projector_are_preserved(self):
        blob = self.gguf().rename(self.root / "blob-digest")
        target = self.root / "snapshot" / "named-model.gguf"
        target.parent.mkdir()
        target.symlink_to(blob)
        projector = write_gguf(
            self.root / "my projector.gguf",
            vision_fixture(),
            [("v.patch_embd.weight", GGML["F32"])],
        )
        draft = draft_dir(self.root / "draft", MOE)
        with (
            mock.patch("os.getcwd", return_value=str(self.root)),
            self.prepared_towers(),
        ):
            result, execute = self.serve(
                "snapshot/named-model.gguf",
                "--draft-model",
                str(draft),
                "--mmproj",
                "my projector.gguf",
            )
        self.assertIsNone(result)
        prepared = Path(server_arguments(execute.call_args.args[1])[0])
        record = assembly.verify(prepared, full=True)
        self.assertEqual(record["sources"]["target"]["repo"], str(target))
        self.assertEqual(record["vision_format"], "gguf")
        self.assertEqual((prepared / assembly.GGUF_VISION).readlink(), projector)

    def test_local_mlx_directory_and_language_only_are_forwarded(self):
        target = mlx_target(self.root / "MLX model", DENSE)
        draft = draft_dir(self.root / "draft", DENSE)
        result, execute = self.serve(
            target, "--draft-model", str(draft), "--language-only"
        )
        self.assertIsNone(result)
        record = assembly.verify(
            Path(server_arguments(execute.call_args.args[1])[0]), full=True
        )
        self.assertEqual(record["target_format"], "mlx-affine")
        self.assertEqual(record["vision_format"], "none")

    def test_local_gguf_directory_uses_the_cached_default_draft(self):
        target = self.gguf()
        cache = self.root / "cache"
        cached_snapshot(
            cache, MOE.draft_repo, DRAFT_COMMIT, lambda p: draft_dir(p, MOE)
        )
        refs = cache / hub.folder_name(MOE.draft_repo) / "refs"
        refs.mkdir(parents=True)
        (refs / "main").write_text(DRAFT_COMMIT)
        result, execute = self.serve(target.parent)
        self.assertIsNone(result)
        record = assembly.verify(
            Path(server_arguments(execute.call_args.args[1])[0]), full=True
        )
        self.assertEqual(
            record["sources"]["draft"],
            {"repo": MOE.draft_repo, "revision": DRAFT_COMMIT},
        )

    def test_conflicting_local_options_are_refused_before_setup(self):
        for options, reason in (
            (["--mmproj", "tower.gguf"], "--mmproj requires --model-dir"),
            (
                ["--model-dir", "model", "--revision", "main"],
                "--revision cannot be used with --model-dir",
            ),
            (
                ["--model-dir", "model", "--draft-revision", "main"],
                "--draft-revision cannot be used with --model-dir",
            ),
            (
                ["--model-dir", "model", "--draft-model", "owner/draft"],
                "--draft-model must be a local DFlash2 draft directory",
            ),
            (
                ["--model-dir", "model", "--mmproj", "tower.gguf", "--language-only"],
                "--mmproj cannot be used with --language-only",
            ),
        ):
            with (
                self.subTest(options=options),
                mock.patch.object(launcher, "_ensure_runtime") as setup,
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit) as refused,
            ):
                launcher.main(["serve", "--model", "local/my-model", *options])
            self.assertEqual(refused.exception.code, 2)
            self.assertIn(reason, error.getvalue())
            setup.assert_not_called()

    def test_failed_local_preparation_does_not_start_the_server(self):
        """The line said names the files refused, absolute and resolved, and
        the record holds the reason alone, as the app names the files."""
        target = self.root / "missing.gguf"
        with mock.patch("sys.stderr", io.StringIO()) as error:
            result, execute = self.serve(self.root / "absent" / ".." / target.name)
        self.assertEqual(result, 1)
        execute.assert_not_called()
        console_written()
        self.assertEqual(
            error.getvalue(), f"error: cannot prepare {target}: it does not exist\n"
        )
        record = json.loads((self.root / "run/serve-8000.json").read_text())
        self.assertEqual(
            record["failure"], {"kind": "model", "message": "it does not exist"}
        )


class LocalPreparationCommandTests(unittest.TestCase):
    def setUp(self):
        keep_stop_signals(self)

    def test_helper_prints_only_the_public_interfaces_result(self):
        def prepare(*args, **options):
            print("Preparing the model...")
            return Path("/prepared/model with spaces")

        with (
            mock.patch.object(
                local, "_prepare_paths", side_effect=prepare
            ) as prepare_model,
            mock.patch("sys.stdout", io.StringIO()) as output,
            mock.patch("sys.stderr", io.StringIO()) as progress,
        ):
            result = local._main(
                [
                    "/target",
                    "--draft-model",
                    "/draft",
                    "--mmproj",
                    "/projector",
                    "--lora",
                    "/adapter",
                    "--models",
                    "/models",
                ]
            )
        self.assertEqual(result, 0)
        self.assertEqual(output.getvalue(), "/prepared/model with spaces\n")
        self.assertEqual(progress.getvalue(), "Preparing the model...\n")
        prepare_model.assert_called_once_with(
            Path("/target"),
            "/draft",
            "/projector",
            "/adapter",
            False,
            Path("/models"),
            None,
        )

    def test_helper_takes_a_hy4_models_two_drafts(self):
        # --draft-model twice, as the launcher passes on Hy4-flash's DFly2
        # GGUF and the GGUF it borrows an MTP block from, in name order.
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        dfly, donor = (Path(temporary.name) / n for n in ("dfly.gguf", "a.gguf"))
        for path in (dfly, donor):
            path.write_bytes(b"GGUF")
        with (
            mock.patch.object(
                local, "_prepare_paths", return_value=Path("/prepared")
            ) as prepare_model,
            mock.patch("sys.stdout", io.StringIO()),
        ):
            result = local._main(
                ["/target", "--draft-model", str(dfly), "--draft-model", str(donor)]
            )
        self.assertEqual(result, 0)
        self.assertEqual(prepare_model.call_args.args[1], (str(donor), str(dfly)))
        for drafts, refusal in (
            (("none", str(donor)), "stands alone"),
            # A second value is Hy4-flash's alone, beside a GGUF on this Mac.
            (("/draft", "/other"), "repeatable for Hy4-flash"),
        ):
            with (
                self.subTest(drafts=drafts),
                mock.patch("sys.stdout", io.StringIO()) as output,
            ):
                result = local._main(
                    ["/target", "--draft-model", drafts[0], "--draft-model", drafts[1]]
                )
            self.assertEqual(result, 1)
            self.assertIn(refusal, json.loads(output.getvalue())["message"])

    def test_helper_reports_refusals_and_interruptions_without_a_traceback(self):
        """A refusal reaches the launcher as a serve record failure, which it
        reports and records as its own: the reason alone, as the app names the
        files."""
        for failure, status, refusal in (
            (
                local.ModelError("bad model"),
                1,
                {"kind": "model", "message": "bad model"},
            ),
            (OSError("unreadable"), 1, {"kind": "internal", "message": "unreadable"}),
            (local.models.Stopped(signal.SIGINT), 130, None),
            (local.models.Stopped(signal.SIGTERM), 143, None),
        ):
            with (
                self.subTest(failure=type(failure).__name__),
                mock.patch.object(local, "_prepare_paths", side_effect=failure),
                mock.patch("sys.stdout", io.StringIO()) as output,
                mock.patch("sys.stderr", io.StringIO()) as error,
            ):
                self.assertEqual(local._main(["/target"]), status)
            self.assertEqual(
                json.loads(output.getvalue()) if output.getvalue() else None, refusal
            )
            self.assertEqual(error.getvalue(), "")


if __name__ == "__main__":
    unittest.main()

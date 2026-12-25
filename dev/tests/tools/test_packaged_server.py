import base64
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.tests.server_fixtures import pdf_bytes
from dev.tools import package


def stage_release(directory):
    """The release's runtime, staged in directory from this tree's files, with an index
    of its own, as the tree may be no checkout, and an engine no test starts."""
    stage = directory / "stage"
    stage.mkdir()
    index = {"GIT_DIR": str(directory / "git"), "GIT_WORK_TREE": str(package.ROOT)}
    with (
        mock.patch.dict(os.environ, index),
        mock.patch.object(package, "ENGINE_FILES", ()),
        mock.patch.object(package, "OPTIONAL_ENGINE_FILES", ()),
    ):
        package.git("init", "-q")
        package.git("add", "install", "server", *package.LICENSE_FILES)
        package.stage_runtime(stage, "test")
    for name in package.ENGINE_FILES:
        (stage / "engine" / name).write_bytes(b"unused CPU test fixture")
    return stage


class PackagedServerTests(unittest.TestCase):
    def test_staged_server_imports_and_renders_without_the_source_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = stage_release(Path(directory))
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    "import math, os, sys; sys.path.insert(0, os.getcwd()); "
                    "from server import server, documents; "
                    "budget = documents.DocumentBudget(deadline=math.inf); "
                    "pages = documents.pdf_content(sys.stdin.read(), budget=budget); "
                    "print(pages[0]['text'])",
                ],
                cwd=stage,
                input=base64.b64encode(pdf_bytes()).decode(),
                text=True,
                capture_output=True,
                timeout=40,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("ALPHA 42", result.stdout)

    def test_staged_server_starts_as_the_launcher_starts_it(self):
        # From another directory, which -P keeps off sys.path, with the
        # release named by PYTHONPATH alone.
        with tempfile.TemporaryDirectory() as directory:
            stage = stage_release(Path(directory))
            elsewhere = Path(directory) / "elsewhere"
            (elsewhere / "server").mkdir(parents=True)
            (elsewhere / "server/__init__.py").write_text("raise ImportError\n")
            result = subprocess.run(
                [sys.executable, "-P", "-m", "server.server", "--help"],
                cwd=elsewhere,
                env={**os.environ, "PYTHONPATH": str(stage)},
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--max-context", result.stdout)

    def test_staged_launcher_shares_the_origin_rule_without_dependencies(self):
        # With no site-packages, and a home of the test's: serve records must not reach
        # the user's.
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    sys.executable,
                    "-E",
                    "-S",
                    "install/launcher.py",
                    "serve",
                    "--model",
                    "owner/repo",
                    "--allowed-origin",
                    "tauri://*",
                ],
                cwd=stage_release(Path(directory)),
                env={**os.environ, "HOME": directory},
                text=True,
                capture_output=True,
                timeout=40,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertTrue(
                (
                    Path(directory) / "Library/Application Support/Splash/runtime"
                ).is_dir(),
                "the launcher kept its serve record outside the test's home",
            )
            self.assertIn(
                "tauri://* is not an origin: only a bare '*' admits every origin",
                result.stderr,
            )


if __name__ == "__main__":
    unittest.main()

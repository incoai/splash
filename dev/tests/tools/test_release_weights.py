"""The hardware release gate compares every recorded model across Macs."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from dev.tools import release_weights


class ReleaseWeightsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.models = ["org/MLX", "org/GGUF:Q4_K"]
        self.image = {"component": "target/head.bin", "bytes": 8, "sha256": "a" * 64}
        self.paths = []
        for index in range(2):
            artifact = self.root / f"runtime-release-mac-{index}-{index}-sha"
            self.paths.append([])
            for model in ("org--MLX", "org--GGUF--Q4_K"):
                path = artifact / model / "weights.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps([self.image]))
                self.paths[-1].append(path)

    def passes(self, runners=2):
        with redirect_stdout(io.StringIO()):
            return release_weights.check(self.root, self.models, runners)

    def test_every_runner_must_record_every_model(self):
        self.assertTrue(self.passes())
        self.assertFalse(self.passes(3))
        self.paths[1][1].unlink()
        self.assertFalse(self.passes())
        self.paths[0][1].unlink()
        self.assertFalse(self.passes())

    def test_two_jobs_on_one_mac_are_one_runner(self):
        self.paths[1][0].parents[1].rename(self.root / "runtime-release-mac-0-1-sha")
        self.assertFalse(self.passes())

    def test_invalid_or_empty_records_do_not_agree(self):
        for text in ("", "[]", "{}", "[{}]", json.dumps([self.image] * 2)):
            with self.subTest(text=text):
                for runner in self.paths:
                    runner[0].write_text(text)
                self.assertFalse(self.passes())

    def test_a_failed_gate_still_compares_available_results(self):
        self.paths[0][1].unlink()
        self.assertTrue(self.passes(runners=0))
        self.paths[1][0].write_text(json.dumps([{**self.image, "sha256": "b" * 64}]))
        self.assertFalse(self.passes(runners=0))

    def test_different_weights_and_different_bytes_fail(self):
        path = self.paths[1][0]
        path.write_text(json.dumps([{**self.image, "sha256": "b" * 64}]))
        self.assertFalse(self.passes())
        path.write_text(json.dumps([self.image], indent=2))
        self.assertFalse(self.passes())

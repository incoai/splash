"""Unit tests for FV51MAC1 installer detection and assembly validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from install import assembly, families, local, models, upstream


class _FakeRepo:
    """Minimal repository double exposing files and local config retrieval."""

    def __init__(self, name: str, root: Path, files: set[str]):
        self.name = name
        self._root = root
        self.files = files

    def file(self, name: str) -> Path:
        return self._root / name


class Fv51InstallTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "config.json").write_text(
            '{"model_type":"neutrino2","vocab_size":200058,"eos_token_id":200006}\n'
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_assembly_record_accepts_fv51_target_format(self):
        digest = "a" * 64
        rev = "b" * 40
        record = {
            "version": 1,
            "model": "FermionResearch/Neutrino-2",
            "family": "Inkling-2-Mini",
            "target_format": "fv51",
            "vision_format": "none",
            "sources": {
                "target": {"repo": "FermionResearch/Neutrino-2", "revision": rev},
                "draft": {"repo": "incoai/Inkling-2-Mini-DFlash2", "revision": rev},
            },
            "files": {
                "config.json": {
                    "path": "/tmp/config.json",
                    "bytes": 64,
                    "mtime_ns": 1,
                    "digest": digest,
                },
                "target/neutrino-2-mac.weights": {
                    "path": "/tmp/neutrino-2-mac.weights",
                    "bytes": 1024,
                    "mtime_ns": 1,
                    "digest": digest,
                },
            },
        }
        self.assertTrue(assembly._well_formed(record))

    def test_inspect_target_routes_root_weights_to_fv51(self):
        repo = _FakeRepo(
            "FermionResearch/Neutrino-2",
            self.root,
            {
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "neutrino-2-mac.weights",
            },
        )
        fake_family = mock.Mock(name="Inkling-2-Mini", text_fallback=False)
        with (
            mock.patch.object(
                upstream, "_model_check", return_value={"family": "Inkling-2-Mini"}
            ) as check_mock,
            mock.patch.object(families, "named", return_value=fake_family),
        ):
            target = upstream.inspect_target(repo, None, False, self.root)

        check_mock.assert_called_once_with(
            "fv51", "none", self.root / "config.json", None, None
        )
        self.assertEqual(target.format, "fv51")
        self.assertEqual(target.vision_format, "none")
        self.assertEqual(
            target.files["target/neutrino-2-mac.weights"], "neutrino-2-mac.weights"
        )
        self.assertEqual(target.files["config.json"], "config.json")
        self.assertEqual(target.files["tokenizer/tokenizer.json"], "tokenizer.json")
        self.assertEqual(
            target.files["tokenizer/chat_template.jinja"], "chat_template.jinja"
        )

    def test_fv51_target_rejects_multiple_weights_files(self):
        repo = _FakeRepo(
            "org/bad-fv51",
            self.root,
            {
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "a.weights",
                "b.weights",
            },
        )
        with self.assertRaises(models.ModelError):
            upstream.fv51_target(repo, self.root)

    def test_fv51_target_rejects_missing_tokenizer(self):
        repo = _FakeRepo(
            "org/missing-tok",
            self.root,
            {"config.json", "neutrino-2-mac.weights"},
        )
        with self.assertRaises(models.ModelError):
            upstream.fv51_target(repo, self.root)

    def test_local_inspect_accepts_fv51_directory(self):
        model_dir = self.root / "neutrino2_local"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            '{"model_type":"neutrino2","vocab_size":200058,"eos_token_id":200006}\n'
        )
        (model_dir / "tokenizer.json").write_text("{}\n")
        (model_dir / "chat_template.jinja").write_text("{{ messages }}\n")
        (model_dir / "neutrino-2-mac.weights").write_bytes(b"FV51MAC1" + b"\x00" * 16)

        fake_family = mock.Mock(name="Inkling-2-Mini", text_fallback=False)
        with (
            mock.patch.object(
                upstream, "_model_check", return_value={"family": "Inkling-2-Mini"}
            ),
            mock.patch.object(families, "named", return_value=fake_family),
        ):
            repo, target = local._inspect(model_dir, None, False, self.root)

        self.assertEqual(target.format, "fv51")
        self.assertEqual(
            target.files["target/neutrino-2-mac.weights"], "neutrino-2-mac.weights"
        )
        self.assertIn("neutrino-2-mac.weights", repo.files)

    def test_local_inspect_rejects_mmproj_with_fv51(self):
        model_dir = self.root / "neutrino2_mmproj"
        model_dir.mkdir()
        (model_dir / "config.json").write_text('{"model_type":"neutrino2"}\n')
        (model_dir / "tokenizer.json").write_text("{}\n")
        (model_dir / "tokenizer_config.json").write_text("{}\n")
        (model_dir / "neutrino-2-mac.weights").write_bytes(b"FV51MAC1" + b"\x00" * 16)
        with self.assertRaises(models.ModelError):
            local._inspect(model_dir, self.root / "mmproj.gguf", False, self.root)


if __name__ == "__main__":
    unittest.main()

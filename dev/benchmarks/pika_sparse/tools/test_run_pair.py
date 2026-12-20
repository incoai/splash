"""Offline checks for the Mac runner. No server, model, Metal or network needed."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import check_pair, run_pair
else:
    import check_pair
    import run_pair


class PairTests(unittest.TestCase):
    def test_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "no outputs"
            for encoder, bits in ((None, 8), ("8bit", 8), ("4bit", 4)):
                env = {} if encoder is None else {"SPLASH_H3_ENCODER": encoder}
                argv = [
                    "run_pair",
                    "--out",
                    str(out),
                    "--dry-run",
                    "--size",
                    "1344x768",
                    "Dense",
                    "B",
                ]
                buf = io.StringIO()
                with (
                    patch.dict(os.environ, env, clear=True),
                    patch.object(sys, "argv", argv),
                    redirect_stdout(buf),
                ):
                    run_pair.main()
                preview = json.loads(buf.getvalue())
                self.assertEqual(preview["encoder_bits"], bits)
                self.assertEqual(
                    preview["request"],
                    dict(run_pair.REFERENCE["request"], size="1344x768"),
                )
                self.assertEqual(
                    preview["modes"], {"Dense": "dense", "B": run_pair.SPARSE}
                )
                self.assertFalse(preview["profile_ops"])
                self.assertFalse(out.exists())

    def test_encoder_preflight(self):
        # Only sentinel files. Each failure must occur before the server is imported.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (
                ".venv/bin/python",
                "build/splash",
                "build/splash.metallib",
                "model.json",
                "encoder/config.json",
            ):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).touch()
            argv = ["run_pair", "--out", str(root / "run"), "--weights", str(root), "B"]
            for encoder, bits, reason in (
                ("16bit", 8, "BF16"),
                ("8bit", 4, "expects 8"),
                ("4bit", 8, "expects 4"),
                ("4bit", None, "quantization.bits"),
                ("4bit", 4, "legacy --engine-root"),
            ):
                config = {"quantization": {"bits": bits}} if bits else {}
                (root / "encoder/config.json").write_text(json.dumps(config))
                buf = io.StringIO()
                with (
                    patch.dict(os.environ, SPLASH_H3_ENCODER=encoder),
                    patch.object(run_pair, "ROOT", root),
                    patch.object(sys, "argv", argv),
                    redirect_stderr(buf),
                    self.assertRaises(SystemExit),
                ):
                    run_pair.main()
                self.assertIn(reason, buf.getvalue())

    def test_environment_is_per_clip(self):
        old = {"SPLASH_VIDEO_PROFILE_OPS": "1", "SPLASH_PIKA_SPARSE": "other"}
        with patch.dict(os.environ, old):
            for mode in ("B", "Dense"):
                with self.assertRaises(RuntimeError), run_pair.clip_environment(mode):
                    self.assertNotIn("SPLASH_VIDEO_PROFILE_OPS", os.environ)
                    self.assertEqual(
                        os.getenv("SPLASH_PIKA_SPARSE"),
                        run_pair.SPARSE if mode == "B" else None,
                    )
                    raise RuntimeError("simulated launch error")
                self.assertEqual({k: os.environ[k] for k in old}, old)

    def test_routes(self):
        log = (check_pair.ARCHIVE / "B.log").read_text(encoding="utf-8")
        for token in ("local=1x1", "dense_qkfix=1", "topk=112[min=27]", "tau=0.70"):
            with self.subTest(token=token), self.assertRaises(ValueError):
                check_pair.check_route(
                    "B", "832x480", run_pair.SPARSE, log.replace(token, "")
                )
        with self.assertRaises(ValueError):
            check_pair.check_route("Dense", "832x480", "dense", log)
        synthetic = log.replace(
            "video_tiles=224 (8x4x7) topk=112[min=27]",
            "video_tiles=528 (8x6x11) topk=264[min=53]",
        )
        check_pair.check_route("B", "1344x768", run_pair.SPARSE, synthetic)
        times, steps = check_pair.step_times(log)
        self.assertEqual(steps, ())
        original = log.replace("H3 step 1/6 wall", "H3 step 1/6 original wall")
        self.assertEqual(check_pair.step_times(original), (times, ("1",)))
        with self.assertRaises(ValueError):
            check_pair.step_times(original.replace("H3 step 2", "H3 step 3"))

    def test_archive(self):
        buf = io.StringIO()
        with patch.object(sys, "argv", ["check_pair"]), redirect_stdout(buf):
            check_pair.main()
        self.assertIn("13.23%", buf.getvalue())


if __name__ == "__main__":
    unittest.main()

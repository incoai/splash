import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from install import launcher


class OfflineSetupTests(unittest.TestCase):
    def test_package_index_setting_at_environment_setup(self):
        for options, expected in (
            ([], "0"),
            (["--offline"], "1"),
            (["--model-dir", "/fixture"], "1"),
        ):
            args = launcher.parse_args(["serve", "--model", "local/fixture", *options])
            seen = []

            def observe_make(command, **kwargs):
                seen.append((command, kwargs.get("env", os.environ).get("PIP_NO_INDEX")))
                raise InterruptedError("stop before executing make")

            with (
                self.subTest(options=options),
                tempfile.TemporaryDirectory() as runtime,
                mock.patch.object(launcher, "RUNTIME_DIR", Path(runtime)),
                mock.patch.dict(os.environ, PIP_NO_INDEX="0"),
                mock.patch.object(launcher.model_artifacts, "take_stop_signals"),
                mock.patch.object(launcher.paths, "PACKAGED", False),
                mock.patch.object(launcher, "_check_port"),
                mock.patch.object(launcher.subprocess, "run", side_effect=observe_make),
            ):
                with self.assertRaises(InterruptedError):
                    launcher.serve(args)
                self.assertEqual(
                    seen, [(["make", "platform-check", "install-environment"], expected)]
                )

import unittest
from unittest import mock

from install import launcher
from server import server


class LoraServingTests(unittest.TestCase):
    def test_adapter_requires_a_local_target_before_any_preparation(self):
        args = launcher.parse_args(
            ["serve", "--model", "local/qwen4", "--lora-adapter", "/adapters/current"]
        )
        with mock.patch.object(launcher, "_check_port") as check:
            with self.assertRaisesRegex(launcher.LauncherError, "requires a local"):
                launcher._prepare_start(args, None)
            check.assert_not_called()

    def test_native_engine_receives_the_lora_adapter_option(self):
        args = server.parse_args(
            [
                "/models/prepared",
                "--model",
                "local/qwen4",
                "--lora-adapter",
                "/adapters/current",
            ]
        )
        command = server._native_command(args, args.model_root)
        self.assertEqual(
            command[command.index("--lora-adapter") + 1], "/adapters/current"
        )

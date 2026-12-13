import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from install import launcher
from server import serve_options


def local_path(value):
    """The launcher's local-path rule for an absolute `value`, as a Path."""
    path = Path(os.path.abspath(Path(value).expanduser()))
    return path.parent.resolve() / path.name


class ClefLauncherTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ))
        for name in ("SPLASH_PORT", "SPLASH_API_KEY"):
            os.environ.pop(name, None)
        temporary = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.checkpoint = temporary / "ckpt"
        self.worker_python = temporary / "venv" / "python"
        self.required = [
            "serve-clef",
            "--checkpoint",
            str(self.checkpoint),
            "--worker-python",
            str(self.worker_python),
        ]

    def assert_refused(self, argv):
        with (
            mock.patch("sys.stderr", io.StringIO()) as error,
            self.assertRaises(SystemExit) as failed,
        ):
            launcher.parse_args(argv)
        self.assertEqual(failed.exception.code, 2)
        return error.getvalue()

    def fake_server(self, return_value=7):
        fake = types.ModuleType("server.server")
        fake.serve_clef = mock.Mock(return_value=return_value)
        return fake

    def test_serve_clef_defaults(self):
        args = launcher.parse_args(["serve-clef", "--checkpoint", str(self.checkpoint)])
        self.assertEqual(args.command, "serve-clef")
        self.assertEqual(args.checkpoint, local_path(self.checkpoint))
        self.assertIsNone(args.worker_python)
        self.assertIsInstance(args.checkpoint, Path)
        self.assertTrue(args.checkpoint.is_absolute())
        self.assertEqual(args.device, "auto")
        self.assertIsNone(args.expert_memory)
        self.assertIsNone(args.ple_memory)
        self.assertEqual(args.port, serve_options.DEFAULT_PORT)
        self.assertFalse(args.explicit_port)
        self.assertIsNone(args.api_key)
        # Loopback only: fixed, with no --host option to change it.
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.client_args, [])

    def test_serve_clef_all_options(self):
        args = launcher.parse_args(
            [
                *self.required,
                "--device",
                "mps",
                "--port",
                "9123",
                "--api-key",
                "secret123",
            ]
        )
        self.assertEqual(args.device, "mps")
        self.assertEqual(args.worker_python, local_path(self.worker_python))
        self.assertEqual(args.port, 9123)
        self.assertTrue(args.explicit_port)
        self.assertEqual(args.api_key, "secret123")
        self.assertEqual(args.host, "127.0.0.1")

        metal = launcher.parse_args(
            [
                "serve-clef",
                "--checkpoint",
                str(self.checkpoint),
                "--device",
                "metal",
                "--expert-memory",
                "16G",
                "--ple-memory",
                "512M",
            ]
        )
        self.assertEqual(metal.device, "metal")
        self.assertIsNone(metal.worker_python)
        self.assertEqual(metal.expert_memory, 16 * 1024**3)
        self.assertEqual(metal.ple_memory, 512 * 1024**2)

    def test_serve_clef_port_and_key_from_environment(self):
        with mock.patch.dict(
            os.environ, {"SPLASH_PORT": "8123", "SPLASH_API_KEY": "env-key"}
        ):
            args = launcher.parse_args(self.required)
            self.assertEqual(args.port, 8123)
            self.assertFalse(args.explicit_port)
            self.assertEqual(args.api_key, "env-key")
            # Explicit options win over the environment, as for serve.
            args = launcher.parse_args(
                [*self.required, "--port", "9000", "--api-key", "cli-key"]
            )
            self.assertEqual(args.port, 9000)
            self.assertTrue(args.explicit_port)
            self.assertEqual(args.api_key, "cli-key")

    def test_serve_clef_requires_checkpoint_and_worker_python(self):
        cases = [
            (["serve-clef"], "--checkpoint"),
            (
                ["serve-clef", "--checkpoint", str(self.checkpoint), "--device", "cpu"],
                "--worker-python",
            ),
            (
                ["serve-clef", "--checkpoint", str(self.checkpoint), "--device", "mps"],
                "--worker-python",
            ),
            (
                [*self.required, "--device", "metal"],
                "--worker-python",
            ),
            (
                ["serve-clef", "--worker-python", str(self.worker_python)],
                "--checkpoint",
            ),
            (
                [
                    "serve-clef",
                    "--checkpoint",
                    "",
                    "--worker-python",
                    str(self.worker_python),
                ],
                "--checkpoint",
            ),
            (
                [
                    "serve-clef",
                    "--checkpoint",
                    str(self.checkpoint),
                    "--worker-python",
                    "   ",
                ],
                "--worker-python",
            ),
        ]
        for argv, flag in cases:
            with self.subTest(argv=argv):
                self.assertIn(flag, self.assert_refused(argv))

    def test_serve_clef_rejects_invalid_values(self):
        cases = [
            [*self.required, "--device", "cuda"],
            [*self.required, "--device", "CPU"],
            [*self.required, "--port", "0"],
            [*self.required, "--port", "65536"],
            [*self.required, "--port", "notaport"],
            [*self.required, "--api-key", ""],
            [*self.required, "--api-key", "has space"],
            [*self.required, "--api-key", "kéy"],
            # Loopback only: --host, and serve's own options, are not clef's.
            [*self.required, "--host", "0.0.0.0"],
            [*self.required, "--model", "owner/repo"],
            [*self.required, "--check", str(self.checkpoint)],
            [*self.required, "extra"],
            [*self.required, "--", "extra"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                self.assert_refused(argv)

    def test_serve_clef_help(self):
        with (
            mock.patch("sys.stdout", io.StringIO()) as out,
            self.assertRaises(SystemExit) as failed,
        ):
            launcher.parse_args(["serve-clef", "--help"])
        self.assertEqual(failed.exception.code, 0)
        for flag in (
            "--checkpoint",
            "--worker-python",
            "--device",
            "--expert-memory",
            "--ple-memory",
            "--port",
            "--api-key",
        ):
            self.assertIn(flag, out.getvalue())
        self.assertIn("127.0.0.1", out.getvalue())

    def test_serve_clef_dispatches_lazily_to_server_server(self):
        fake = self.fake_server(return_value=7)
        argv = [
            *self.required,
            "--device",
            "mps",
            "--port",
            "9123",
            "--api-key",
            "secret123",
        ]
        with mock.patch.dict(sys.modules, {"server.server": fake}):
            # Parsing alone never reaches the server module.
            args = launcher.parse_args(argv)
            fake.serve_clef.assert_not_called()
            result = launcher.main(argv)
        self.assertEqual(result, 7)
        fake.serve_clef.assert_called_once()
        dispatched = fake.serve_clef.call_args.args[0]
        self.assertEqual(dispatched.command, "serve-clef")
        self.assertEqual(dispatched.checkpoint, args.checkpoint)
        self.assertEqual(dispatched.worker_python, args.worker_python)
        self.assertEqual(dispatched.device, "mps")
        self.assertEqual(dispatched.port, 9123)
        self.assertEqual(dispatched.api_key, "secret123")
        self.assertEqual(dispatched.host, "127.0.0.1")

    def test_serve_clef_invalid_input_never_dispatches(self):
        fake = self.fake_server()
        with (
            mock.patch.dict(sys.modules, {"server.server": fake}),
            mock.patch("sys.stderr", io.StringIO()),
            self.assertRaises(SystemExit) as failed,
        ):
            launcher.main([*self.required, "--device", "cuda"])
        self.assertEqual(failed.exception.code, 2)
        fake.serve_clef.assert_not_called()

    def test_existing_parsing_unchanged(self):
        serve = launcher.parse_args(["serve", "--model", "owner/repo"])
        self.assertEqual(serve.command, "serve")
        self.assertEqual(serve.model, "owner/repo")
        self.assertEqual(serve.port, serve_options.DEFAULT_PORT)
        self.assertEqual(serve.host, "127.0.0.1")

        client = next(iter(launcher.clients.INSTALL_URLS))
        self.assertEqual(launcher.parse_args([client]).port, serve_options.DEFAULT_PORT)
        client_args = launcher.parse_args([client, "--port", "7777"])
        self.assertEqual((client_args.command, client_args.port), (client, 7777))
        self.assertTrue(client_args.explicit_port)

        for argv in (["serve"], ["bogus-command"]):
            with self.subTest(argv=argv):
                self.assert_refused(argv)


if __name__ == "__main__":
    unittest.main()

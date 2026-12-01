import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import transformers
from cryptography.fernet import Fernet

from dev.tests.server_fixtures import (
    FakeRuntime,
    Harness,
    Plan,
    console_written,
    main_args,
)
from install import paths
from server import server as api
from server.thinking import ThinkingCodec, ThinkingKeyError, load_thinking_key

REPO = Path(__file__).resolve().parents[3]


class ThinkingKeyTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.home = Path(self.directory.name)
        self.path = self.home / "state/thinking.key"
        # A home of the test's own, and no data directory the tests run with:
        # whatever reads the key, never this account's.
        self.enterContext(
            mock.patch.dict(os.environ, {"HOME": str(self.home / "user")})
        )
        os.environ.pop("SPLASH_DATA_DIR", None)

    def test_default_path_is_shared_across_instances(self):
        with mock.patch.object(paths, "DATA", self.home / "data"):
            key = load_thinking_key()
            codec = ThinkingCodec(key)
            signature = codec.encode("private reasoning")
            replacement = ThinkingCodec(load_thinking_key())
        self.assertEqual(replacement.decode(signature), "private reasoning")
        path = self.home / "data/thinking.key"
        self.assertEqual(path.read_bytes(), key)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(path.stat().st_uid, os.getuid())

    def test_the_key_is_in_the_data_directory(self):
        # As a server started with the test's HOME and SPLASH_DATA_DIR, or
        # none, loads it: in the directory the variable names, else in HOME's
        # Application Support; and refused with the variable relative.
        load = (
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from server.thinking import load_thinking_key\n"
            "load_thinking_key()\n"
        )
        home = self.home / "home"
        support = home / "Library/Application Support/Splash"
        for data_dir, written in (
            (None, support),
            (str(self.home / "data"), self.home / "data"),
            ("~/data", home / "data"),
            ("data", None),
        ):
            with self.subTest(data_dir=data_dir):
                environment = {"HOME": str(home)}
                if data_dir is not None:
                    environment["SPLASH_DATA_DIR"] = data_dir
                result = subprocess.run(
                    [sys.executable, "-I", "-c", load, str(REPO)],
                    env=environment,
                    cwd=self.home,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                keys = sorted(self.home.rglob("thinking.key"))
                if written is None:
                    self.assertEqual(result.returncode, 1)
                    self.assertIn(
                        "SPLASH_DATA_DIR must be an absolute path", result.stderr
                    )
                    self.assertEqual(keys, [])
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(keys, [written / "thinking.key"])
                    keys[0].unlink()

    def test_concurrent_first_start_publishes_one_complete_key(self):
        barrier = threading.Barrier(12)

        def start(_):
            barrier.wait(timeout=10)
            return load_thinking_key(self.path)

        with ThreadPoolExecutor(max_workers=12) as pool:
            keys = list(pool.map(start, range(12)))
        self.assertEqual(len(set(keys)), 1)
        self.assertEqual(self.path.read_bytes(), keys[0])
        self.assertEqual(list(self.path.parent.glob(".thinking-*")), [])
        self.assertEqual(
            ThinkingCodec(keys[-1]).decode(ThinkingCodec(keys[0]).encode("one key")),
            "one key",
        )

    def test_bad_existing_key_is_never_replaced(self):
        self.path.parent.mkdir()
        for contents in (b"", b"invalid", b"!" * 44, b"A" * 45):
            with self.subTest(length=len(contents)):
                self.path.write_bytes(contents)
                self.path.chmod(0o600)
                with self.assertRaisesRegex(ThinkingKeyError, "Invalid thinking key"):
                    load_thinking_key(self.path)
                self.assertEqual(self.path.read_bytes(), contents)

    def test_unsafe_permissions_and_symlinks_are_rejected(self):
        key = load_thinking_key(self.path)
        self.path.chmod(0o644)
        with self.assertRaisesRegex(ThinkingKeyError, "0400 or 0600"):
            load_thinking_key(self.path)
        self.assertEqual(self.path.read_bytes(), key)
        self.path.chmod(0o600)
        alias = self.path.with_name("alias.key")
        alias.symlink_to(self.path)
        with self.assertRaisesRegex(ThinkingKeyError, "Cannot use thinking key"):
            load_thinking_key(alias)
        self.assertTrue(alias.is_symlink())
        fifo = self.path.with_name("fifo.key")
        os.mkfifo(fifo, 0o600)
        with self.assertRaisesRegex(ThinkingKeyError, "regular file"):
            load_thinking_key(fifo)

    def test_private_read_only_key_is_reused_without_chmod(self):
        key = load_thinking_key(self.path)
        self.path.chmod(0o400)
        self.assertEqual(load_thinking_key(self.path), key)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o400)

    def test_failed_publication_does_not_leave_a_key_or_temporary(self):
        with (
            mock.patch(
                "server.thinking.os.link", side_effect=PermissionError(13, "denied")
            ),
            self.assertRaisesRegex(ThinkingKeyError, "Cannot use thinking key"),
        ):
            load_thinking_key(self.path)
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_explicit_codec_key_does_not_get_replaced(self):
        with self.assertRaises(ValueError):
            ThinkingCodec(b"")
        key = Fernet.generate_key()
        self.assertEqual(
            ThinkingCodec(key).decode(ThinkingCodec(key).encode("explicit")),
            "explicit",
        )

    def test_hidden_history_survives_new_frontend_and_count_tokens(self):
        first = Harness(
            FakeRuntime(Plan([[1], [26], [27]])),
            thinking_codec=ThinkingCodec(load_thinking_key(self.path)),
        )
        self.addCleanup(first.close)
        body = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "thinking": {"type": "adaptive", "display": "omitted"},
        }
        status, _, payload = first.request("POST", "/v1/messages", body)
        self.assertEqual(status, 200, payload)
        response = json.loads(payload)
        signature = response["content"][0]["signature"]
        first.close()
        second = Harness(
            FakeRuntime(Plan([[3]])),
            thinking_codec=ThinkingCodec(load_thinking_key(self.path)),
        )
        self.addCleanup(second.close)
        self.assertIsNot(first.app, second.app)
        self.assertEqual(second.app.thinking_codec.decode(signature), "because ")
        body["messages"] += [
            {"role": "assistant", "content": response["content"]},
            {"role": "user", "content": "continue"},
        ]
        for path in ("/v1/messages/count_tokens", "/v1/messages"):
            status, _, payload = second.request("POST", path, body)
            self.assertEqual(status, 200, payload)
            self.assertEqual(
                second.tokenizer.templates[-1][0][1]["reasoning_content"],
                "because ",
            )

    def test_main_reports_key_error_before_model_loading(self):
        server = mock.Mock()
        with (
            mock.patch.object(api, "parse_args", return_value=main_args()),
            mock.patch.object(api.signal, "signal"),
            mock.patch.object(api, "FrontendServer", return_value=server),
            mock.patch.object(
                api,
                "load_thinking_key",
                side_effect=ThinkingKeyError("invalid key file"),
            ),
            mock.patch.object(
                transformers.AutoTokenizer, "from_pretrained"
            ) as tokenizer,
            mock.patch.object(api.engine_runtime, "MultiplexedRuntime") as runtime,
            mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
            self.assertRaisesRegex(SystemExit, "1"),
        ):
            api.main()
        console_written()
        self.assertIn("invalid key file", stderr.getvalue())
        tokenizer.assert_not_called()
        runtime.assert_not_called()
        server.server_activate.assert_not_called()
        server.server_close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()

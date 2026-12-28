import contextlib
import errno
import fcntl
import io
import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from dev.tests.server_fixtures import (
    console_written,
    keep_stop_signals,
    server_arguments,
)
from install import launcher
from server import serve_options, serve_record
from server import server as api

MODEL_ID = "community/custom-splash"
SERVE = ["serve", "--model", MODEL_ID]


def with_stop_held(command, number):
    """The command, started with a stop signal already sent and held."""
    # A background job inherits SIGINT ignored, which would discard the signal.
    return [
        sys.executable,
        "-c",
        "import os, signal, sys; "
        f"signal.signal({int(number)}, signal.SIG_DFL); "
        f"signal.pthread_sigmask(signal.SIG_BLOCK, ({int(number)},)); "
        f"os.kill(os.getpid(), {int(number)}); "
        "os.execv(sys.argv[1], sys.argv[1:])",
        *command,
    ]


def selection(models_root, **options):
    return launcher.model_artifacts.Selection.of(models_root, MODEL_ID, **options)


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextlib.contextmanager
def flocked(path):
    """`path` locked as another process holds it."""
    with path.open("a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield held


class LauncherTests(unittest.TestCase):
    def setUp(self):
        # The launcher's defaults ignore the caller's Splash settings.
        self.enterContext(mock.patch.dict(os.environ))
        for name in (
            "SPLASH_PORT",
            "SPLASH_API_KEY",
            "SPLASH_REASONING_EFFORT",
            "SPLASH_DEFAULT_REASONING_EFFORT",
            "HF_HUB_OFFLINE",
            "PIP_NO_INDEX",
            "PYTHONDONTWRITEBYTECODE",
            "PYTHONNOUSERSITE",
        ):
            os.environ.pop(name, None)
        keep_stop_signals(self)
        # The test's own models root and runtime directory.
        models = Path(self.enterContext(tempfile.TemporaryDirectory())) / "models"
        self.enterContext(mock.patch.object(launcher.paths, "MODELS", models))
        self.runtime = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(launcher, "RUNTIME_DIR", self.runtime))

    def main(self, *arguments, install=None, execute=None, probe=True):
        """launcher.main's status and errors, and its installer's and exec's mocks."""
        with contextlib.ExitStack() as stack:
            if not probe:
                stack.enter_context(mock.patch.object(launcher.socket, "socket"))
            patch = mock.patch.object(
                launcher, "_ensure_installed", side_effect=install
            )
            installed = stack.enter_context(patch)
            patch = mock.patch.object(launcher.os, "execve", side_effect=execute)
            executed = stack.enter_context(patch)
            error = stack.enter_context(mock.patch("sys.stderr", io.StringIO()))
            status = launcher.main(list(arguments))
            console_written()
        return SimpleNamespace(
            status=status,
            error=error.getvalue(),
            installed=installed,
            executed=executed,
        )

    def serve(self, *arguments, **options):
        return self.main(*SERVE, *arguments, **options)

    def served(self, *arguments):
        """The server's arguments of a start, which goes on to its exec."""
        start = self.serve(*arguments, probe=False)
        self.assertIsNone(start.status, start.error)
        (_, argv, environment), _ = start.executed.call_args
        with mock.patch.dict(os.environ, environment):
            return api.parse_args(server_arguments(argv))

    def refused(self, said, *arguments, **options):
        """A start that fails before any model work, saying `said`."""
        start = self.serve(*arguments, **options)
        self.assertEqual(start.status, 1)
        self.assertIn(said, start.error)
        start.installed.assert_not_called()
        start.executed.assert_not_called()
        return start.error

    def misused(self, *arguments):
        """What the parser says of a command line it refuses."""
        with (
            mock.patch("sys.stderr", io.StringIO()) as error,
            self.assertRaises(SystemExit) as failed,
        ):
            launcher.parse_args(list(arguments))
        self.assertEqual(failed.exception.code, 2)
        return error.getvalue()

    def unlocked(self, name="serve-8000.lock"):
        with flocked(self.runtime / name):
            pass

    def listening(self, answer):
        """A loopback server answering GETs by answer(path): its port and requests."""
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                port = self.server.server_port
                requests.append((port, self.path, self.headers.get("Authorization")))
                status, headers, body = answer(self.path)
                self.send_response(status)
                for header in {**headers, "Content-Length": str(len(body))}.items():
                    self.send_header(*header)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        self.addCleanup(worker.join, 5)
        self.addCleanup(server.shutdown)
        return server.server_port, requests

    def test_serve_requires_exact_repository_id_before_build(self):
        for model in (
            [],
            ["--model", "qwen3.6-35b-a3b"],
            ["--model", "https://huggingface.co/community/model"],
            ["--model", "community/../model"],
        ):
            with (
                self.subTest(model=model),
                mock.patch.object(launcher, "_ensure_installed") as install,
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit) as failed,
            ):
                launcher.main(["serve", *model])
            self.assertEqual(failed.exception.code, 2)
            self.assertIn("--model", error.getvalue())
            install.assert_not_called()
        # An abbreviation would change meaning as options are added.
        for arguments in (["--po", "9000"], ["--api-k", "k"], ["--mod=" + MODEL_ID]):
            with self.subTest(arguments=arguments):
                self.assertIn(
                    "unrecognized arguments", self.misused(*SERVE, *arguments)
                )
        self.misused("status")

    def test_host_controls_probe_and_server_independently_of_allowed_host(self):
        for host in (None, "0.0.0.0", "192.0.2.10", "localhost"):
            with (
                self.subTest(host=host),
                mock.patch.object(launcher.socket, "socket") as factory,
            ):
                start = self.serve(
                    *("--port", "9123", "--allowed-host", "proxy.example"),
                    *(["--host", host] if host else []),
                )
                expected = host or "127.0.0.1"
                bind = factory.return_value.__enter__.return_value.bind
                bind.assert_called_once_with((expected, 9123))
                argv = start.executed.call_args.args[1]
                served = api.parse_args(server_arguments(argv))
                self.assertEqual(served.host, expected)
                self.assertEqual(served.allowed_host, ["proxy.example"])
                # The app reads why a start failed beside the port's lock.
                self.assertEqual(served.serve_record, self.runtime / "serve-9123.json")

    def test_an_address_that_cannot_be_bound_fails_before_model_work(self):
        # The server listens on IPv4 alone.
        for host in ("http://127.0.0.1", "::", "::1"):
            with self.subTest(host=host):
                self.refused(f"cannot bind {host}:", "--host", host)

    def test_foreground_exec_preserves_terminal_and_holds_lock(self):
        lock_path = self.runtime / "serve-8000.lock"
        stale = {"pid": os.getpid(), "model": "stale-model" * 100, "port": 65535}
        lock_path.write_text(json.dumps(stale))
        original_inode = lock_path.stat().st_ino
        owner = {
            "pid": os.getpid(),
            "model": MODEL_ID,
            "port": serve_options.DEFAULT_PORT,
            "host": "127.0.0.1",
        }

        def check_install(chosen):
            self.assertEqual(chosen, selection(launcher.paths.MODELS))
            self.assertEqual(json.loads(lock_path.read_text()), owner)

        def check_exec(binary, argv, environment):
            self.assertEqual(binary, str(launcher.paths.PYTHON))
            # test_serve_options.py checks every shared option.
            with mock.patch.dict(os.environ, environment):
                served = api.parse_args(server_arguments(argv))
            self.assertEqual(
                (served.binary, served.model, served.port, served.model_root),
                (
                    str(launcher.paths.BINARY),
                    MODEL_ID,
                    serve_options.DEFAULT_PORT,
                    str(selection(launcher.paths.MODELS).link),
                ),
            )
            self.assertEqual(
                (served.max_context, served.max_memory, served.kv_format),
                (102400, 28 * 1024**3, "bf16"),
            )
            self.assertEqual(served.allowed_origin, [("tauri", "localhost", None), "*"])
            self.assertTrue(served.no_webui)
            self.assertFalse(any("test-server-key" in argument for argument in argv))
            self.assertEqual(served.api_key, "test-server-key")
            self.assertEqual(json.loads(lock_path.read_text()), owner)
            self.assertEqual(lock_path.stat().st_ino, original_inode)
            for name in ("serve.lock", "serve-8000.lock"):
                with self.assertRaises(BlockingIOError):
                    self.unlocked(name)
            with (self.runtime / "serve.lock").open("a+") as upgrade:
                fcntl.flock(upgrade, fcntl.LOCK_SH | fcntl.LOCK_NB)

        start = self.serve(
            *("--kv-format", "bf16", "--api-key", "test-server-key", "--no-webui"),
            *("--max-context", "100K", "--max-memory", "28G"),
            *("--allowed-origin", "tauri://localhost", "--allowed-origin", "*"),
            install=check_install,
            execute=check_exec,
            probe=False,
        )
        start.installed.assert_called_once()
        start.executed.assert_called_once()
        self.assertEqual(
            {p.name for p in self.runtime.iterdir()},
            {"serve.lock", "serve-8000.lock", "serve-8000.json"},
        )
        # The start's record, which the server, keeping the pid, ends.
        self.assertEqual(
            json.loads((self.runtime / "serve-8000.json").read_text()),
            {"pid": os.getpid(), "phase": "starting"},
        )
        self.unlocked()

    def test_upgrade_lock_blocks_every_port_before_model_work(self):
        with flocked(self.runtime / "serve.lock") as installation:
            installation.write('{"pid":123,"model":"stale/model","port":8000}')
            installation.flush()
            for port in ("8000", "9123"):
                error = self.refused(
                    "Splash is being upgraded; wait for the upgrade to finish",
                    *("--port", port),
                )
                self.assertNotIn("stale/model", error)

    def test_a_duplicate_serve_names_what_is_known_of_its_owner(self):
        lock, record = (
            self.runtime / "serve-8000.lock",
            self.runtime / "serve-8000.json",
        )
        owner = {
            "pid": os.getpid(),
            "model": "mlx-community/Qwen3.8-27B-4bit",
            "port": 8000,
            "host": "unix:/tmp/splash.sock",
        }
        phase = json.dumps({"pid": os.getpid(), "phase": "loading"})
        record.write_text(phase)
        named = (
            f"(PID {os.getpid()}, model mlx-community/Qwen3.8-27B-4bit, port 8000, "
            "host unix:/tmp/splash.sock, phase loading)"
        )
        for content, said in (
            (json.dumps(owner).encode(), named),
            *(
                (content, "")
                for content in (
                    b"",
                    b"old lock file",
                    b"[]",
                    b"\xff",
                    b'{"pid": 123}',
                    b'{"pid": true, "model": "old", "port": 8000}',
                    b'{"pid": 123, "model": "old", "port": "8000"}',
                    b'{"pid": 123, "model": "old", "port": 0}',
                )
            ),
        ):
            lock.write_bytes(content)
            with (
                self.subTest(content=content),
                flocked(lock),
                mock.patch.object(launcher, "_check_port") as probe,
            ):
                self.assertEqual(
                    self.refused("Splash is already serving"),
                    f"error: Splash is already serving{' ' * bool(said)}{said}; stop it "
                    "with Ctrl+C first, or serve on another --port\n",
                )
                probe.assert_not_called()
                self.assertEqual(lock.read_bytes(), content)
                self.assertEqual(record.read_text(), phase)

    def test_real_port_probe_allows_time_wait_but_rejects_live_listener(self):
        # SO_REUSEADDR lets 127.0.0.1 bind beside a wildcard listener, and the reverse.
        for listen, host, closed in (
            ("127.0.0.1", "127.0.0.1", False),
            ("127.0.0.1", "127.0.0.1", True),
            ("0.0.0.0", "0.0.0.0", False),
            ("0.0.0.0", "0.0.0.0", True),
            ("0.0.0.0", "127.0.0.1", False),
            ("::", "127.0.0.1", False),
            ("127.0.0.1", "0.0.0.0", False),
        ):
            family = socket.AF_INET6 if ":" in listen else socket.AF_INET
            with (
                self.subTest(listen=listen, host=host, closed=closed),
                socket.socket(family) as listener,
            ):
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if family == socket.AF_INET6:
                    listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                listener.settimeout(2)
                listener.bind((listen, 0))
                port = listener.getsockname()[1]
                listener.listen()
                arguments = ("--host", host, "--port", str(port))
                if not closed:
                    self.refused(f"cannot bind {host}:{port}: ", *arguments)
                    continue
                with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
                    connection, _ = listener.accept()
                    connection.close()
                    self.assertEqual(client.recv(1), b"")
                listener.close()
                start = self.serve(*arguments)
                self.assertIsNone(start.status, start.error)
                start.executed.assert_called_once()

    def test_a_unix_socket_is_bound_and_given_up_before_model_work(self):
        """A path that a server holds, one still loading too, fails the start."""
        with tempfile.TemporaryDirectory(dir="/tmp") as temporary:
            path = Path(temporary) / "splash.sock"
            arguments = ("--port", "9123", "--host", f"unix:{path}")
            for leftover in (False, True):
                if leftover:
                    with socket.socket(socket.AF_UNIX) as killed:
                        killed.bind(str(path))
                with self.subTest(leftover=leftover):
                    start = self.serve(*arguments)
                    self.assertIsNone(start.status, start.error)
                    argv = start.executed.call_args.args[1]
                    served = api.parse_args(server_arguments(argv))
                    self.assertEqual(served.host, f"unix:{path}")
                    self.assertFalse(path.exists())
            holder = launcher.unix_socket.Claim(str(path))
            self.addCleanup(holder.close)
            message = f"cannot bind unix:{path}: [Errno 48] Address already in use"
            with socket.socket(socket.AF_UNIX) as loading:
                holder.bind(loading)
                bound = path.lstat().st_ino
                self.assertEqual(
                    self.refused(message, *arguments), f"error: {message}\n"
                )
                self.assertEqual(path.lstat().st_ino, bound)
            self.assertEqual(
                json.loads((self.runtime / "serve-9123.json").read_text())["failure"],
                {"kind": "port", "message": message},
            )

    def test_port_selection_validates_environment_and_explicit_override(self):
        commands = [SERVE, *([name] for name in launcher.clients.INSTALL_URLS)]
        os.environ["SPLASH_PORT"] = "8123"
        for command in commands:
            self.assertEqual(launcher.parse_args(command).port, 8123)
            self.assertEqual(
                launcher.parse_args([*command, "--port", "9123"]).port, 9123
            )
        for value in ("", "0", "-1", "65536", "invalid", "1.5"):
            os.environ["SPLASH_PORT"] = value
            for command in commands:
                with self.subTest(value=value, command=command):
                    self.assertIn("SPLASH_PORT: ", self.misused(*command))
                    chosen = launcher.parse_args([*command, "--port", "9123"])
                    self.assertEqual(chosen.port, 9123)
                    self.misused(*command, "--port", value)

    def test_client_port_selection_preserves_agent_arguments(self):
        for name in launcher.clients.INSTALL_URLS:
            for arguments, port, forwarded in (
                (["--port", "2268", "--help"], 2268, ["--help"]),
                (["resume", "--last", "--port=2268"], 2268, ["resume", "--last"]),
                (["--por", "2268"], 8000, ["--por", "2268"]),
                (["--", "--port", "7777"], 8000, ["--port", "7777"]),
                (
                    ["--port", "2268", "--", "--port=7777", "--help"],
                    2268,
                    ["--port=7777", "--help"],
                ),
                (
                    ["--port=2268", "exec", "--", "--port", "7777"],
                    2268,
                    ["exec", "--", "--port", "7777"],
                ),
            ):
                with self.subTest(name=name, arguments=arguments):
                    args = launcher.parse_args([name, *arguments])
                    self.assertEqual((args.port, args.client_args), (port, forwarded))
            for arguments in (["--port"], ["--port", "--help"]):
                with self.subTest(name=name, arguments=arguments):
                    self.misused(name, *arguments)

    def test_the_apps_launch_options_are_the_serve_options(self):
        # The app's table (LaunchOption.all), but for the options the app sets itself.
        with (
            mock.patch("sys.stdout", io.StringIO()) as output,
            self.assertRaises(SystemExit),
        ):
            launcher.parse_args(["serve", "--help"])
        flags = set(re.findall(r"(?m)^  (--[a-z0-9-]+)", output.getvalue())) - {
            "--help",
            "--model",
            "--model-dir",
            "--offline",
            "--revision",
            "--draft-model",
            "--draft-revision",
            "--mmproj",
            "--lora",
            "--chat-template-file",
            "--reasoning-effort",
        }
        self.assertIn("--max-memory", flags)
        table = Path(launcher.__file__).resolve().parents[1] / (
            "app/Sources/Splash/Preferences.swift"
        )
        options = set(re.findall(r'flag: "(--[a-z0-9-]+)"', table.read_text()))
        self.assertEqual(options, flags)

    def test_local_files_take_a_draft_directory_or_a_dfly_gguf(self):
        # With --model-dir a draft is a local DFlash2 directory, or Hy4-flash's
        # DFly2 GGUF file, which the installer checks against the target; a
        # Hub repository is not local.
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            dfly = base / "hy4-dfly.gguf"
            dfly.write_bytes(b"GGUF")
            (base / "draft").mkdir()
            local = ["serve", "--model", MODEL_ID, "--model-dir", str(base / "m.gguf")]
            for draft in (dfly, base / "draft"):
                with self.subTest(draft=draft.name):
                    args = launcher.parse_args([*local, "--draft-model", str(draft)])
                    self.assertEqual(args.draft_model, str(draft))
            with (
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                launcher.parse_args([*local, "--draft-model", "someone/Hy4-dfly"])
            self.assertIn("a Hy4-flash DFly2 GGUF", error.getvalue())

    def test_a_second_draft_model_names_the_gguf_hy4_borrows_an_mtp_block_from(self):
        # --draft-model twice names Hy4-flash's DFly2 draft and the GGUF whose
        # MTP block its target borrows, which the installer tells apart: one
        # selection in either order, passed on to the installer of a Hub
        # model and of local files.
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            dfly, donor = base / "hy4-dfly.gguf", base / "Hy4-flash-IQ2_AH.gguf"
            for path in (dfly, donor):
                path.write_bytes(b"GGUF")
            pair = tuple(sorted((str(dfly), str(donor))))
            serve = ["serve", "--model", MODEL_ID]
            local = [*serve, "--model-dir", str(base / "m.gguf")]
            for command in (serve, local):
                for first, second in (pair, pair[::-1]):
                    with self.subTest(command=command, first=first):
                        args = launcher.parse_args(
                            [*command, "--draft-model", first]
                            + ["--draft-model", second]
                        )
                        self.assertEqual(args.draft_model, pair)
            for drafts, refusal in (
                ((str(dfly), str(donor), "owner/draft"), "two drafts at most"),
                ((str(dfly), str(dfly)), "each named once"),
                (("none", str(donor)), "none decodes without a draft"),
            ):
                with (
                    self.subTest(refusal=refusal),
                    mock.patch("sys.stderr", io.StringIO()) as error,
                    self.assertRaises(SystemExit),
                ):
                    launcher.parse_args(
                        [*serve, *(f"--draft-model={draft}" for draft in drafts)]
                    )
                self.assertIn("error: argument --draft-model: ", error.getvalue())
                self.assertIn(refusal, error.getvalue())
            with (
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                launcher.parse_args(
                    [*local, "--draft-model", str(donor)]
                    + ["--draft-model", "someone/Hy4-dfly"]
                )
            self.assertIn("a Hy4-flash DFly2 GGUF", error.getvalue())

            selection = launcher.model_artifacts.Selection.of(
                base / "models", MODEL_ID, draft_model=pair
            )
            self.assertNotIn(
                selection.link,
                [
                    launcher.model_artifacts.Selection.of(
                        base / "models", MODEL_ID, draft_model=draft
                    ).link
                    for draft in (None, *pair)
                ],
            )
            with (
                mock.patch.object(launcher, "_ensure_runtime"),
                mock.patch.object(launcher, "_run_held", return_value=0) as run,
            ):
                launcher._ensure_installed(selection)
            parsed = launcher.model_artifacts.parse_args(run.call_args.args[0][2:])
            self.assertEqual((parsed.command, parsed.draft_model), ("prepare", pair))

            def prepared(command, **options):
                options["stdout"].write("/prepared\n")
                return 0

            args = launcher.parse_args(
                [*local, "--draft-model", pair[1], "--draft-model", pair[0]]
            )
            with (
                mock.patch.object(launcher, "_ensure_runtime"),
                mock.patch.object(launcher, "_run_held", side_effect=prepared) as run,
            ):
                self.assertEqual(
                    launcher._prepare_local_model(args, contextlib.ExitStack()),
                    Path("/prepared"),
                )
            command = run.call_args.args[0]
            self.assertEqual(
                [
                    value
                    for flag, value in zip(command, command[1:])
                    if flag == "--draft-model"
                ],
                list(pair),
            )

    def test_distinct_ports_have_independent_locks_and_same_port_is_rejected(self):
        port, other = str(free_port()), str(free_port())
        seen = []

        def execute(binary, argv, environment):
            selected = argv[argv.index("--port") + 1]
            seen.append(selected)
            lock = self.runtime / f"serve-{selected}.lock"
            self.assertEqual(json.loads(lock.read_text())["port"], int(selected))
            if selected == port:
                self.refused(f"port {port}", "--port", port)
                self.assertIsNone(self.serve("--port", other, execute=execute).status)

        self.assertIsNone(self.serve("--port", port, execute=execute).status)
        self.assertEqual(seen, [port, other])
        for selected in seen:
            self.unlocked(f"serve-{selected}.lock")

    def test_exec_keeps_installation_locked_until_every_server_exits(self):
        root = self.runtime
        (root / "server").mkdir()
        (root / "server/__init__.py").write_text("")
        (root / "server/server.py").write_text(
            "import sys\nprint('ready', flush=True)\nsys.stdin.read()\n"
        )
        script = (
            "import sys\nfrom pathlib import Path\nfrom install import launcher\n"
            "launcher.ROOT = launcher.RUNTIME_DIR = Path(sys.argv[1])\n"
            "launcher.paths.MODELS = launcher.ROOT / 'models'\n"
            "launcher.paths.PYTHON = Path(sys.executable)\n"
            "launcher._ensure_installed = lambda selection: None\n"
            "launcher.main(['serve', '--model', 'test/model', '--port', sys.argv[2]])\n"
        )
        processes = {}

        def stop():
            for process in processes.values():
                if process.poll() is None:
                    process.kill()
                process.communicate(timeout=10)

        self.addCleanup(stop)
        while len(processes) < 2:
            port = free_port()
            if port in processes:
                continue
            processes[port] = process = subprocess.Popen(
                [sys.executable, "-c", script, str(root), str(port)],
                cwd=launcher.ROOT,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertTrue(select.select([process.stdout], [], [], 10)[0])
            self.assertEqual(process.stdout.readline(), "ready\n")
            with self.assertRaises(BlockingIOError):
                self.unlocked(f"serve-{port}.lock")
        for port, process in processes.items():
            with self.assertRaises(BlockingIOError):
                self.unlocked("serve.lock")
            _, error = process.communicate(input="", timeout=10)
            self.assertEqual(process.returncode, 0, error)
            self.unlocked(f"serve-{port}.lock")
        self.unlocked("serve.lock")

    def test_clients_discover_and_connect_to_selected_http_port(self):
        reasoning = {"thinks": True, "efforts": ["low", "xhigh"], "default": "xhigh"}
        model = {
            "id": MODEL_ID,
            "owned_by": "splash",
            "context_length": 102400,
            "input_modalities": ["text", "image", "pdf"],
            "reasoning": reasoning,
        }
        # /status may be unavailable: Pi alone asks it.
        for status in (200, 503):
            body = json.dumps({"data": [model]}).encode()
            port, requests = self.listening(
                lambda path, status=status, body=body: (
                    status if path == "/status" else 200,
                    {},
                    body,
                )
            )
            os.environ.update(
                SPLASH_API_KEY="test-key",
                PI_CODING_AGENT_DIR=str(self.runtime / "pi"),
                HOME=str(self.runtime),
            )
            os.environ.pop("HERMES_HOME", None)
            asked = []
            for name in launcher.clients.INSTALL_URLS:
                for arguments in ([], ["--port", str(port)]):
                    # An explicit port overrides the environment.
                    os.environ["SPLASH_PORT"] = "invalid" if arguments else str(port)
                    with (
                        self.subTest(name=name, arguments=arguments, status=status),
                        mock.patch.object(
                            launcher.clients,
                            "find_executable",
                            return_value="/bin/echo",
                        ),
                        mock.patch.object(
                            launcher.clients, "command", wraps=launcher.clients.command
                        ) as command,
                        mock.patch.object(launcher.os, "execvpe") as execute,
                        mock.patch("sys.stdout", io.StringIO()),
                    ):
                        self.assertIsNone(launcher.main([name, *arguments]))
                        execute.assert_called_once()
                        self.assertEqual(
                            command.call_args.args[2:5],
                            (f"http://127.0.0.1:{port}", MODEL_ID, 102400),
                        )
                        keywords = command.call_args.kwargs
                        self.assertEqual(keywords["client_args"], [])
                        self.assertEqual(keywords["reasoning"], reasoning)
                    asked.append("/v1/models")
                    asked += ["/status"] * (name == "pi")
            self.assertEqual(
                requests, [(port, path, "Bearer test-key") for path in asked]
            )

    def agent_refused(self, *command):
        """What an agent command that finds no server to connect to says."""
        with (
            mock.patch.object(
                launcher.clients, "find_executable", return_value="/bin/echo"
            ),
            mock.patch.object(launcher.os, "execvpe") as agent,
            mock.patch("sys.stderr", io.StringIO()) as error,
        ):
            self.assertEqual(launcher.main(list(command)), 1)
            console_written()
        agent.assert_not_called()
        return error.getvalue()

    def test_only_a_given_port_that_finds_no_server_mentions_the_agents_own(self):
        for environment, arguments, mentioned in (
            ({}, [], False),
            ({"SPLASH_PORT": "2268"}, [], False),
            ({}, ["--port", "4096"], True),
        ):
            with (
                self.subTest(environment=environment, arguments=arguments),
                mock.patch.dict(os.environ, environment),
                mock.patch.object(launcher, "_request_json", return_value=None),
            ):
                error = self.agent_refused("opencode", *arguments)
                self.assertIn("No ready Splash server", error)
                self.assertEqual(
                    "If --port was meant for opencode itself, put it after --."
                    in error,
                    mentioned,
                )

    def test_an_agent_command_names_the_server_that_holds_its_port(self):
        """One that says it is ready but does not answer may be stopping."""
        port = free_port()
        os.environ["SPLASH_PORT"] = str(port)
        record = self.runtime / f"serve-{port}.json"
        refusals = {}

        def execute(binary, argv, environment):
            # The record the server, keeping the launcher's pid, writes.
            for phase, write in (
                ("starting", lambda: None),
                ("loading", lambda: serve_record.entered(record, "loading")),
                ("warming", lambda: serve_record.warming(record, 1, 4)),
                ("ready", lambda: serve_record.ready(record)),
            ):
                write()
                refusals[phase] = self.agent_refused("claude")

        url = f"http://127.0.0.1:{port}"
        for host in ("unix:/tmp/splash.sock", "192.0.2.1", "127.0.0.1", "0.0.0.0"):
            refusals.clear()
            with (
                self.subTest(host=host),
                # Whether the address can be bound is not this test's.
                mock.patch.object(launcher, "_check_port"),
            ):
                self.assertIsNone(self.serve("--host", host, execute=execute).status)
                self.assertEqual(
                    list(refusals), ["starting", "loading", "warming", "ready"]
                )
                for phase, said in refusals.items():
                    named = (
                        f"(PID {os.getpid()}, model {MODEL_ID}, port {port}, "
                        f"host {host}, phase {phase})"
                    )
                    asked = host in ("127.0.0.1", "0.0.0.0") and phase == "ready"
                    self.assertEqual(
                        said,
                        f"error: Splash is serving {named} but does not answer at {url}: "
                        "it may be stopping.\n"
                        if asked
                        else f"error: No ready Splash server at {url}, but Splash is "
                        f"serving {named}. Agent commands connect over TCP on loopback to "
                        "a server that is ready.\n",
                    )

    def test_an_agent_command_names_only_what_the_lock_and_its_own_record_say(self):
        port = free_port()
        os.environ["SPLASH_PORT"] = str(port)
        lock = self.runtime / f"serve-{port}.lock"
        owner = {"pid": 4242, "model": MODEL_ID, "port": port}
        url = f"http://127.0.0.1:{port}"
        named = f"PID 4242, model {MODEL_ID}, port {port}"
        for host, writer, held, said in (
            # An exited server's lock names none, another process's record no phase.
            (
                "192.0.2.1",
                123,
                False,
                f"No ready Splash server at {url}. Run 'splash serve --model "
                "<HF_REPO_ID>' in another terminal first.",
            ),
            (
                "192.0.2.1",
                123,
                True,
                f"No ready Splash server at {url}, but Splash is serving ({named}, host "
                "192.0.2.1). Agent commands connect over TCP on loopback to a server that "
                "is ready.",
            ),
            # The lock of 1.6.1 names no --host.
            (
                None,
                4242,
                True,
                f"Splash is serving ({named}, phase ready) but does not answer at {url}: "
                "it may be stopping, or listen on another address.",
            ),
        ):
            lock.write_text(json.dumps(owner | ({"host": host} if host else {})))
            lock.with_suffix(".json").write_text(
                json.dumps({"pid": writer, "phase": "ready"})
            )
            with (
                self.subTest(host=host, held=held),
                flocked(lock) if held else contextlib.nullcontext(),
            ):
                self.assertEqual(self.agent_refused("codex"), f"error: {said}\n")

    def test_the_server_s_key_never_follows_a_redirect(self):
        os.environ["SPLASH_API_KEY"] = "test-key"
        elsewhere, other = self.listening(lambda path: (200, {}, b'{"data": []}'))
        location = {"Location": f"http://127.0.0.1:{elsewhere}/v1/models"}
        port, requests = self.listening(lambda path: (302, location, b""))
        self.assertIsNone(launcher._request_json("/v1/models", port=port))
        with self.assertRaises(launcher.urllib.error.HTTPError) as refused:
            launcher._DIRECT.open(f"http://127.0.0.1:{port}/v1/models")
        refused.exception.close()
        self.assertEqual(refused.exception.code, 302)
        self.assertEqual(
            requests, [(port, "/v1/models", key) for key in ("Bearer test-key", None)]
        )
        self.assertEqual(other, [])

    def test_server_probe_never_goes_through_a_proxy(self):
        """The server is on loopback: a proxy never receives its key."""
        port, requests = self.listening(lambda path: (200, {}, b'{"data": []}'))
        proxy, relayed = self.listening(lambda path: (200, {}, b'{"data": []}'))
        # urlopen keeps the proxies it finds on its first call: a new process.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys\nfrom install import launcher\n"
                "print(launcher._request_json('/v1/models', port=int(sys.argv[1])))",
                str(port),
            ],
            cwd=launcher.ROOT,
            env={
                "SPLASH_API_KEY": "test-key",
                "http_proxy": f"http://127.0.0.1:{proxy}",
            },
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.stdout, "{'data': []}\n", result.stderr)
        self.assertEqual(requests, [(port, "/v1/models", "Bearer test-key")])
        self.assertEqual(relayed, [])

    def test_source_script_runs_its_checkout_launcher_through_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            checkout = root / "checkout"
            (checkout / "install").mkdir(parents=True)
            (checkout / "install/launcher.py").write_text(
                "import sys\nprint(__file__, *sys.argv[1:])\n"
            )
            (checkout / ".venv/bin").mkdir(parents=True)
            (checkout / ".venv/bin/python").symlink_to(sys.executable)
            script = checkout / "splash"
            script.write_bytes((launcher.ROOT / "splash").read_bytes())
            script.chmod(0o755)
            # A relative link into the checkout, reached through an absolute one.
            (root / "bin").mkdir()
            (root / "bin/splash").symlink_to("../checkout/splash")
            (root / "path").mkdir()
            (root / "path/splash").symlink_to(root / "bin/splash")
            # The relative link through a linked directory: its .. is physical.
            (root / "path/linked").symlink_to("../bin")
            for command in (
                script,
                root / "bin/splash",
                root / "path/splash",
                root / "path/linked/splash",
            ):
                with self.subTest(command=command):
                    result = subprocess.run(
                        [command, "serve", "--help"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(
                        result.stdout,
                        f"{checkout / 'install/launcher.py'} serve --help\n",
                    )

    def test_source_build_lock_covers_make_and_releases_on_failure(self):
        for fail in (False, True):
            calls = []

            def run(command, **options):
                calls.append(command)
                lock = self.runtime / "build.lock"
                if command[0] == "make":
                    with self.assertRaises(BlockingIOError):
                        self.unlocked("build.lock")
                    (descriptor,) = options["pass_fds"]
                    self.assertEqual(os.fstat(descriptor).st_ino, lock.stat().st_ino)
                else:
                    self.unlocked("build.lock")
                return subprocess.CompletedProcess(command, int(fail))

            with (
                self.subTest(fail=fail),
                mock.patch.object(launcher.paths, "PACKAGED", False),
                mock.patch.object(launcher.subprocess, "run", side_effect=run),
                mock.patch.object(
                    launcher,
                    "_run_held",
                    side_effect=lambda command, **options: run(command).returncode,
                ),
            ):
                if fail:
                    with self.assertRaisesRegex(
                        launcher.LauncherError, "source build failed"
                    ):
                        launcher._ensure_installed(selection(self.runtime))
                    self.assertEqual(len(calls), 1)
                else:
                    launcher._ensure_installed(selection(self.runtime))
                    self.assertEqual(len(calls), 5)
                    # The device check runs on the built binary, unlocked.
                    self.assertEqual(
                        calls[3], [str(launcher.paths.BINARY), "device-check"]
                    )
            self.unlocked("build.lock")

    def test_an_offline_source_build_says_its_packages_come_from_no_index(self):
        # Only a missing package under --offline is said so.
        plain = "source build failed"
        for offline, failing, said in (
            (True, "install-environment", "start it once without --offline"),
            (True, "platform-check", None),
            (True, "all", None),
            (False, "install-environment", None),
        ):
            with (
                self.subTest(offline=offline, failing=failing),
                mock.patch.dict(os.environ, {"PIP_NO_INDEX": "1"} if offline else {}),
                mock.patch.object(launcher.paths, "PACKAGED", False),
                mock.patch.object(
                    launcher.subprocess,
                    "run",
                    side_effect=lambda command, **options: subprocess.CompletedProcess(
                        command, int(failing in command)
                    ),
                ),
                self.assertRaisesRegex(
                    launcher.LauncherError,
                    f"^{plain}.*{said}" if said else f"^{plain}$",
                ),
            ):
                launcher._ensure_runtime()

    def test_source_build_says_when_it_waits_for_another(self):
        with flocked(self.runtime / "build.lock") as other:
            # After ten seconds at most, so that a wait without a word does not hang.
            ended = threading.Timer(10, fcntl.flock, (other, fcntl.LOCK_UN))
            ended.start()
            self.addCleanup(ended.cancel)

            class Output(io.StringIO):
                def write(self, text):
                    fcntl.flock(other, fcntl.LOCK_UN)
                    return super().write(text)

            done = subprocess.CompletedProcess([], 0)
            with (
                mock.patch.object(launcher.paths, "PACKAGED", False),
                mock.patch.object(launcher.subprocess, "run", return_value=done) as run,
                mock.patch.object(launcher, "_run_held", return_value=0),
                mock.patch("sys.stdout", Output()) as output,
            ):
                launcher._ensure_installed(selection(self.runtime))
        console_written()
        self.assertEqual(
            output.getvalue(), "Another Splash build is running; waiting...\n"
        )
        self.assertEqual(run.call_args_list[0].args[0][0], "make")

    def test_source_selection_reaches_installation_and_served_root(self):
        draft = self.runtime / "local-draft"
        draft.mkdir()
        # Online, a local draft is part of the installer's selection.
        os.environ["HF_HUB_OFFLINE"] = "0"
        for given, options in (
            (
                ["--revision", "v2", "--draft-model", str(draft), "--language-only"],
                {
                    "revision": "v2",
                    "language_only": True,
                    "draft_model": str(draft.resolve()),
                },
            ),
            (
                ["--draft-model", "owner/draft", "--draft-revision", "e" * 40],
                {"draft_model": "owner/draft", "draft_revision": "e" * 40},
            ),
        ):
            with self.subTest(given=given):
                start = self.serve(*given, probe=False)
                (chosen,) = start.installed.call_args.args
                self.assertEqual(chosen, selection(launcher.paths.MODELS, **options))
                # The server serves the assembly the selection link names.
                argv = start.executed.call_args.args[1]
                self.assertEqual(server_arguments(argv)[0], str(chosen.link))
                # A packaged start checks the device and runs its own Python alone.
                done = subprocess.CompletedProcess([], 0)
                with (
                    mock.patch.object(
                        launcher.subprocess, "run", return_value=done
                    ) as run,
                    mock.patch.object(launcher, "_run_held", return_value=0) as held,
                    mock.patch.object(launcher.paths, "PACKAGED", True),
                ):
                    launcher._ensure_installed(chosen)
                self.assertEqual(
                    [call.args[0] for call in run.call_args_list],
                    [[str(launcher.paths.BINARY), "device-check"]],
                )
                (command,), keywords = held.call_args
                self.assertEqual(command[0], str(launcher.paths.PYTHON))
                self.assertEqual(keywords["cwd"], launcher.ROOT)
                parsed = launcher.model_artifacts.parse_args(command[2:])
                self.assertEqual((parsed.command, parsed.model), ("prepare", MODEL_ID))
                for name, value in options.items():
                    self.assertEqual(getattr(parsed, name), value)

    def prepared_start(self, *arguments):
        """The selections a start installs, and what it attaches local files to."""
        args = launcher.parse_args([*SERVE, *arguments])
        with (
            mock.patch.object(launcher, "_check_port"),
            mock.patch.object(launcher, "_ensure_runtime"),
            mock.patch.object(launcher, "_ensure_installed") as install,
            mock.patch.object(launcher, "_prepare_local_model") as attach,
            contextlib.ExitStack() as locks,
        ):
            self.assertIs(launcher._prepare_start(args, locks), attach.return_value)
        attach.assert_called_once_with(args, locks, installed=mock.ANY)
        installed = [call.args[0] for call in install.call_args_list]
        return installed, attach.call_args.kwargs["installed"], args

    def test_offline_local_draft_reuses_the_exact_installed_revision(self):
        base = selection(launcher.paths.MODELS, revision="v2").link
        base.mkdir(parents=True)
        (base / "model.json").touch()
        self.enterContext(mock.patch.object(launcher.cached, "present"))
        given = [
            "--revision",
            "v2",
            "--draft-model",
            str(self.runtime),
            "--language-only",
        ]
        for flag, value in ((["--offline"], "0"), ([], "1")):
            with self.subTest(flag=flag, offline=value):
                os.environ["HF_HUB_OFFLINE"] = value
                installed, attached, _ = self.prepared_start(*given, *flag)
                self.assertEqual((installed, attached), ([], base))
        # Online, the draft is installed with its target.
        os.environ["HF_HUB_OFFLINE"] = "0"
        self.serve(*given, probe=False).installed.assert_called_once()

    def test_hub_lora_keeps_the_requested_hub_draft_and_revision(self):
        installed, attached, args = self.prepared_start(
            *("--draft-model", "owner/draft", "--draft-revision", "e" * 40),
            *("--lora", "my adapter"),
        )
        chosen = selection(
            launcher.paths.MODELS, draft_model="owner/draft", draft_revision="e" * 40
        )
        self.assertEqual((installed, attached), ([chosen], chosen.link))
        self.assertEqual(args.lora, str(Path.cwd() / "my adapter"))

    def test_a_draft_revision_of_a_local_draft_directory_is_refused(self):
        draft = ["--draft-model", str(self.runtime), "--draft-revision", "main"]
        self.assertIn(
            launcher.model_artifacts.DRAFT_REVISION_OF_A_DIRECTORY,
            self.misused(*SERVE, *draft),
        )

    def test_an_offline_source_checkout_installs_its_environment_from_no_index(self):
        """Its make runs pip with no package index (PIP_NO_INDEX)."""
        for offline in (False, True):
            built = []

            def run(command, **options):
                built.append((command, os.environ.get("PIP_NO_INDEX")))
                return subprocess.CompletedProcess(command, 0)

            with (
                self.subTest(offline=offline),
                mock.patch.dict(os.environ),
                mock.patch.object(launcher.paths, "PACKAGED", False),
                mock.patch.object(launcher.socket, "socket"),
                mock.patch.object(launcher.subprocess, "run", side_effect=run),
                mock.patch.object(launcher, "_run_held", return_value=0),
                mock.patch.object(launcher.os, "execve"),
            ):
                launcher.main([*SERVE, *(["--offline"] if offline else [])])
            self.assertEqual(
                built[1], (["make", "install-environment"], "1" if offline else None)
            )

    def test_offline_pip_does_not_follow_extra_sources(self):
        # Neither pip's configuration nor a URL may turn into a network request.
        port, requests = self.listening(lambda path: (200, {}, b""))
        remote = f"http://127.0.0.1:{port}/"
        local = self.runtime / "wheels here"
        local.mkdir()
        config = self.runtime / "pip.conf"
        config.write_text(f"[global]\nfind-links = {remote}\n")
        os.environ.update(
            PIP_CONFIG_FILE=str(config),
            PIP_FIND_LINKS=f"{remote} {local.as_uri()}",
            PIP_REQUIREMENT=remote + "extras.txt",
        )
        launcher._offline_pip()
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--dry-run"]
            + ["--only-binary=:all:", "splash-absent-test-package==0"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No matching distribution", result.stderr)
        self.assertEqual(requests, [])
        self.assertEqual(os.environ["PIP_FIND_LINKS"], local.resolve().as_uri())

    def test_an_environment_reaches_the_installer_and_the_server_alike(self):
        parsed = launcher.parse_args(SERVE)
        for name, patches, arguments in (
            ("HF_HUB_OFFLINE", (), ["--offline"]),
            # A runtime inside a signed app must not gain __pycache__ folders.
            (
                "PYTHONDONTWRITEBYTECODE",
                (mock.patch.object(launcher.sys, "dont_write_bytecode", True),),
                [],
            ),
            # The bundled Python reads user site packages ahead of the runtime's.
            (
                "PYTHONNOUSERSITE",
                (
                    mock.patch.object(launcher.paths, "PACKAGED", True),
                    # A packaged parser reads its version from release.json.
                    mock.patch.object(launcher, "parse_args", return_value=parsed),
                ),
                [],
            ),
        ):
            for given in (False, True):
                seen = []
                with (
                    self.subTest(name=name, given=given),
                    mock.patch.dict(os.environ),
                    mock.patch.object(launcher.sys, "dont_write_bytecode", False),
                    contextlib.ExitStack() as stack,
                ):
                    for patch in patches if given else ():
                        stack.enter_context(patch)
                    start = self.serve(
                        *(arguments if given else []),
                        install=lambda _: seen.append(os.environ.get(name)),
                        probe=False,
                    )
                    _, argv, environment = start.executed.call_args.args
                    expected = "1" if given else None
                    self.assertEqual([*seen, environment.get(name)], [expected] * 2)
                    # The server has no such option: the environment carries it.
                    self.assertFalse({"--offline", "-B"} & set(argv))

    def test_serve_takes_the_stop_signals_and_holds_them_across_the_exec(self):
        # A non-interactive shell starts background jobs with SIGINT ignored.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        held = []

        def execute(*_):
            held.append({number: signal.getsignal(number) for number in signals})
            held.append(signal.pthread_sigmask(signal.SIG_BLOCK, ()))

        signals = launcher.STOP_SIGNALS
        self.serve(execute=execute, probe=False)
        handlers, mask = held
        self.assertEqual(
            handlers, dict.fromkeys(signals, launcher.model_artifacts.raise_stopped)
        )
        self.assertLessEqual(set(signals), mask)

    def test_a_stop_ends_serve_with_the_status_of_its_signal(self):
        for number, status in ((signal.SIGINT, 130), (signal.SIGTERM, 143)):
            with self.subTest(signal=number.name):
                start = self.serve(
                    install=lambda _, number=number: signal.raise_signal(number),
                    probe=False,
                )
                self.assertEqual(start.status, status)

    def test_a_held_program_starts_with_the_stop_signals_blocked(self):
        check = (
            "import signal, sys; sys.exit(not {signal.SIGINT, signal.SIGTERM} "
            "<= signal.pthread_sigmask(signal.SIG_BLOCK, ()))"
        )
        self.assertEqual(launcher._run_held([sys.executable, "-c", check]), 0)

    def test_a_stop_the_launcher_takes_ends_the_held_program(self):
        # Any thread may take the stop: 50 ms let one do so in the spawn.
        program = "\n".join(
            (
                "import os, signal, subprocess, sys, threading, time",
                "from unittest import mock",
                "from install import launcher, models",
                "models.take_stop_signals()",
                "popen = subprocess.Popen",
                "programs = []",
                "stop = (os.getpid(), signal.SIGINT)",
                "def spawn(*args, **options):",
                "    programs.append(popen(*args, **options))",
                "    if sys.argv[1] == 'spawn':",
                "        os.kill(*stop)",
                "        time.sleep(0.05)",
                "    else:",
                "        threading.Timer(0.2, os.kill, stop).start()",
                "    return programs[-1]",
                "held = [sys.executable, '-c', sys.argv[2]]",
                "with mock.patch.object(subprocess, 'Popen', side_effect=spawn):",
                "    try:",
                "        launcher._run_held(held)",
                "    except KeyboardInterrupt:",
                "        pass",
                "try:",
                "    print(programs[0].wait(5))",
                "except subprocess.TimeoutExpired:",
                "    programs[0].kill()",
                "    print('still running')",
            )
        )
        # A program that takes the stop unwinds; one that leaves it blocked is killed.
        taking = (
            "import sys, time\n"
            "from install import models\n"
            "try:\n"
            "    models.take_stop_signals()\n"
            "    time.sleep(10)\n"
            "except models.Stopped as stop:\n"
            "    sys.exit(128 + stop.number)\n"
        )
        for moment in ("spawn", "run"):
            for held, status in (
                ("import time; time.sleep(10)", -signal.SIGKILL),
                (taking, 128 + signal.SIGTERM),
            ):
                with self.subTest(moment=moment, status=status):
                    result = subprocess.run(
                        [sys.executable, "-c", program, moment, held],
                        cwd=launcher.ROOT,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(result.stdout, f"{status}\n", result.stderr)

    def test_programs_take_a_stop_held_from_their_start(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        # Unstopped, each would go on to fail at its first step.
        server = ["-m", "server.server", "model", "--model", MODEL_ID, "--port", "0"]
        installer = ["install/models.py", "--models", home, "--model", MODEL_ID]
        installer.append("prepare")
        environment = {
            **os.environ,
            "HOME": home,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_VERBOSITY": "error",
        }
        for program, number, status in (
            (server, signal.SIGINT, 0),
            (server, signal.SIGTERM, 0),
            (installer, signal.SIGINT, 130),
        ):
            with self.subTest(program=program[:2], signal=number.name):
                result = subprocess.run(
                    with_stop_held([sys.executable, *program], number),
                    cwd=launcher.ROOT,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(
                    (result.returncode, result.stdout, result.stderr), (status, "", "")
                )

    def test_relative_draft_directory_is_resolved_for_the_installer(self):
        base = self.runtime.resolve()
        (base / "drafts/local").mkdir(parents=True)
        with contextlib.chdir(base):
            for value in ("drafts/local", "./drafts/local", "drafts/../drafts/local"):
                with self.subTest(value=value):
                    draft = ["--draft-model", value]
                    # The installer, run directly, records the same directory.
                    for args in (
                        launcher.parse_args([*SERVE, *draft]),
                        launcher.model_artifacts.parse_args(
                            ["--model", MODEL_ID, *draft, "prepare"]
                        ),
                    ):
                        self.assertEqual(args.draft_model, str(base / "drafts/local"))
            repository = "incoai/Qwen3.8-27B-DFlash2"
            args = launcher.parse_args([*SERVE, "--draft-model", repository])
            self.assertEqual(args.draft_model, repository)
            for value in ("./missing", "missing", "", "drafts/local/../../missing/"):
                with self.subTest(value=value):
                    self.assertIn(
                        "argument --draft-model: must be a local DFlash2 draft "
                        "directory, a local DFly2 GGUF or Hy4-flash GGUF holding an MTP "
                        "block, a Hugging Face repository ID",
                        self.misused(*SERVE, "--draft-model", value),
                    )

    def test_the_installer_is_given_the_context_to_refuse_before_downloads(self):
        args = launcher.parse_args(
            ["serve", "--model", MODEL_ID, "--max-context", "1M"]
        )
        for max_context in (args.max_context, None):
            with (
                self.subTest(max_context=max_context),
                mock.patch.object(launcher, "_ensure_runtime"),
                mock.patch.object(launcher, "_run_held", return_value=0) as run,
            ):
                launcher._ensure_installed(
                    selection(launcher.paths.MODELS, max_context=max_context)
                )
                command = run.call_args.args[0]
                parsed = launcher.model_artifacts.parse_args(command[2:])
                self.assertEqual(
                    (parsed.command, parsed.max_context), ("prepare", max_context)
                )
                self.assertEqual("--max-context" in command, max_context is not None)
        self.assertEqual(args.max_context, 1000000)

    def test_unsupported_mac_is_refused_before_any_download(self):
        reason = (
            "Splash needs Apple GPU family 9 or newer (M3 or later) on macOS 26.4 "
            "or newer; this Mac has Apple M2 Max (Apple GPU family 8) on macOS "
            "26.4.1 (apple_gpu_family_9_required)"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary, python, prepared = root / "splash", root / "python", root / "ran"
            python.write_text(f"#!/bin/sh\ntouch '{prepared}'\n")
            python.chmod(0o755)
            # The binary's own line, or whole a binary killed before main().
            for check, refusal in (
                (f"echo 'error: {reason}' >&2; exit 70", reason),
                (
                    "echo 'error: Metal device unavailable' >&2; exit 70",
                    "Metal device unavailable",
                ),
                (
                    "printf 'dyld: Symbol not found\\n  Expected in: Metal\\n' >&2; kill -ABRT $$",
                    "the engine's device check failed: dyld: Symbol not found\n"
                    "  Expected in: Metal",
                ),
                ("exit 0", None),
            ):
                with (
                    self.subTest(check=check),
                    mock.patch.object(launcher.paths, "PACKAGED", True),
                    mock.patch.object(launcher.paths, "BINARY", binary),
                    mock.patch.object(launcher.paths, "PYTHON", python),
                ):
                    binary.write_text(
                        f'#!/bin/sh\ntest "$*" = device-check || exit 2\n{check}\n'
                    )
                    binary.chmod(0o755)
                    prepared.unlink(missing_ok=True)
                    if refusal is None:
                        launcher._ensure_installed(selection(root))
                    else:
                        with self.assertRaises(launcher.LauncherError) as refused:
                            launcher._ensure_installed(selection(root))
                        self.assertEqual(str(refused.exception), refusal)
                    # Preparation, which downloads, runs only on a supported Mac.
                    self.assertEqual(prepared.exists(), refusal is None)

    def test_a_refused_start_says_why_in_its_serve_record(self):
        """The app words a start the launcher refuses by the record's kind."""

        def helper(output):
            def run(command, *, stdout, **_options):
                stdout.write(output)
                return 1

            return mock.patch.object(launcher, "_run_held", side_effect=run)

        # Its messages, and its failure as an error event, on stdout.
        installer = self.runtime / "python"
        installer.write_text(
            "#!/bin/sh\necho 'Selected a/b.'\necho '"
            '{"event":"error","kind":null,"message":"a/b is not installed"}'
            "'\nexit 1\n"
        )
        installer.chmod(0o755)
        runtime = mock.patch.object(launcher, "_ensure_runtime")
        upgrading = "Splash is being upgraded; wait for the upgrade to finish"
        unsupported = "Splash needs Apple GPU family 9 or newer (M3 or later)"
        busy = "cannot bind 127.0.0.1:8000: [Errno 48] Address already in use"
        in_use = OSError(errno.EADDRINUSE, "Address already in use")
        gone = "[Errno 2] No such file or directory"
        local = ["--model-dir", "/m.gguf"]
        for kind, patches, arguments, message, said, output in (
            (
                "upgrade",
                [flocked(self.runtime / "serve.lock")],
                [],
                upgrading,
                upgrading,
                "",
            ),
            (
                "port",
                [mock.patch.object(launcher, "_check_port", side_effect=in_use)],
                [],
                busy,
                busy,
                "",
            ),
            (
                "device",
                [
                    mock.patch.object(
                        launcher.subprocess,
                        "run",
                        return_value=subprocess.CompletedProcess([], 0),
                    ),
                    mock.patch.object(
                        launcher.model_artifacts,
                        "run_engine",
                        side_effect=launcher.model_artifacts.ModelError(unsupported),
                    ),
                ],
                [],
                unsupported,
                unsupported,
                "",
            ),
            # Said by the installer (test_an_installer_failure_is_said_once).
            (
                "install",
                [runtime, mock.patch.object(launcher.paths, "PYTHON", installer)],
                [],
                "a/b is not installed",
                None,
                "Selected a/b.\n",
            ),
            # The line names the files, which the record leaves to the app.
            (
                "model",
                [runtime, helper('{"kind":"model","message":"it is not a GGUF file"}')],
                local,
                "it is not a GGUF file",
                "cannot prepare /m.gguf: it is not a GGUF file",
                "",
            ),
            (
                "internal",
                [runtime, helper("")],
                local,
                "local model preparation failed",
                "local model preparation failed",
                "",
            ),
            (
                "internal",
                [
                    mock.patch.object(
                        launcher, "_prepare_start", return_value=Path("/m")
                    )
                ],
                [],
                gone,
                gone,
                "",
            ),
        ):
            with (
                self.subTest(message=message),
                mock.patch.object(launcher.socket, "socket"),
                mock.patch.object(
                    launcher.os,
                    "execve",
                    side_effect=FileNotFoundError(
                        errno.ENOENT, "No such file or directory"
                    ),
                ),
                mock.patch("sys.stderr", io.StringIO()) as error,
                mock.patch("sys.stdout", io.StringIO()) as relayed,
                contextlib.ExitStack() as stack,
            ):
                for patch in patches:
                    stack.enter_context(patch)
                self.assertEqual(launcher.main([*SERVE, *arguments]), 1)
                failure = {"kind": kind, "message": message}
                self.assertEqual(
                    json.loads((self.runtime / "serve-8000.json").read_text()),
                    {"pid": os.getpid(), "phase": "failed", "failure": failure},
                )
                console_written()
                self.assertEqual(error.getvalue(), f"error: {said}\n" if said else "")
                self.assertEqual(relayed.getvalue(), output)

    def test_an_installer_failure_is_said_once(self):
        """The launcher says an installer that ended without a word."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            script = (
                "import sys\nfrom pathlib import Path\nfrom install import launcher\n"
                "root = Path(sys.argv[1])\n"
                "launcher.RUNTIME_DIR = root / 'runtime'\n"
                "launcher.paths.MODELS = root / 'models'\n"
                "launcher.paths.PYTHON = Path(sys.argv[3])\n"
                "launcher._ensure_runtime = lambda: None\n"
                "raise SystemExit(launcher.main(\n"
                "    ['serve', '--model', 'test/model', '--offline', '--port', sys.argv[2]]\n"
                "))\n"
            )
            crashed = root / "crashed"
            crashed.write_text("#!/bin/sh\nexit 1\n")
            crashed.chmod(0o755)
            unresolved = (
                "cannot resolve test/model: HF_HUB_OFFLINE is set; neither this "
                "installation nor the Hub cache records a commit for the default branch"
            )
            for case, python, message in (
                # The real installer, offline, with an empty Hub cache.
                ("installer", sys.executable, unresolved),
                ("crashed", crashed, "model download or verification failed"),
            ):
                with self.subTest(case):
                    result = subprocess.run(
                        [sys.executable, "-c", script, str(root), str(port), python],
                        cwd=Path(launcher.__file__).resolve().parents[1],
                        env=dict(os.environ, HF_HUB_CACHE=str(root / "hub")),
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(
                        result.stderr.splitlines().count(f"error: {message}"),
                        1,
                        result.stderr,
                    )
                    record = root / f"runtime/serve-{port}.json"
                    self.assertEqual(
                        json.loads(record.read_text())["failure"],
                        {"kind": "install", "message": message},
                    )

    def test_a_refused_serve_command_line_is_recorded_at_its_port(self):
        """Under that port's lock: another holder's record stays."""
        record = self.runtime / "serve-9123.json"
        stale = {"pid": os.getpid(), "phase": "ready"}
        lock = self.runtime / "serve-9123.lock"
        for arguments in (
            ["serve", "--port", "9123"],
            [*SERVE, "--port=9123", "--max-memory", "1Q"],
            [*SERVE, "--port", "9123", "--revision", "main", "--model-dir", "/m"],
        ):
            for held in (False, True):
                record.write_text(json.dumps(stale))
                with (
                    self.subTest(arguments=arguments, held=held),
                    mock.patch("sys.stderr", io.StringIO()) as error,
                    flocked(lock) if held else contextlib.nullcontext(),
                ):
                    with self.assertRaises(SystemExit) as refused:
                        launcher.main(arguments)
                    self.assertEqual(refused.exception.code, 2)
                    last = error.getvalue().splitlines()[-1]
                    failure = {
                        "kind": "configuration",
                        "message": last.partition(": error: ")[2],
                    }
                    refusal = {
                        "pid": os.getpid(),
                        "phase": "failed",
                        "failure": failure,
                    }
                    self.assertTrue(failure["message"])
                    self.assertEqual(
                        json.loads(record.read_text()), stale if held else refusal
                    )

    def test_a_refusal_whose_record_cannot_be_written_stays_a_refusal(self):
        # A directory under a file, and a record with a directory in its place.
        (self.runtime / "file").touch()
        (self.runtime / "run/serve-9123.json").mkdir(parents=True)
        for runtime in (self.runtime / "file/run", self.runtime / "run"):
            with (
                self.subTest(runtime=runtime.name),
                mock.patch.object(launcher, "RUNTIME_DIR", runtime),
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit) as refused,
            ):
                launcher.main(["serve", "--port", "9123"])
            self.assertEqual(refused.exception.code, 2)
            self.assertIn("splash serve: error: ", error.getvalue())

    def test_a_start_whose_starting_record_cannot_be_written_fails_before_model_work(
        self,
    ):
        """An earlier process's record would say how this start goes."""
        record = self.runtime / "serve-8000.json"
        record.mkdir()
        message = f"cannot write the serve record {record}: Is a directory"
        self.assertEqual(self.refused(message), f"error: {message}\n")
        self.unlocked()

    def test_a_start_refused_whose_record_cannot_be_written_says_its_refusal(self):
        record = self.runtime / "serve-8000.json"
        starting = launcher.serve_record.starting

        def started(path):
            starting(path)
            path.unlink()
            path.mkdir()

        with (
            flocked(self.runtime / "serve.lock"),
            mock.patch.object(launcher.serve_record, "starting", side_effect=started),
        ):
            written, refusal = self.refused("Splash is being upgraded").splitlines()
        self.assertEqual(
            refusal, "error: Splash is being upgraded; wait for the upgrade to finish"
        )
        # The record of its refusal.
        self.assertTrue(
            written.endswith(
                f" Warning · cannot write the serve record {record}: Is a directory"
            ),
            written,
        )

    def test_metadata_write_failure_releases_lock_before_model_work(self):
        with mock.patch.object(launcher.json, "dump", side_effect=OSError("disk full")):
            self.refused("disk full")
        self.unlocked()


if __name__ == "__main__":
    unittest.main()

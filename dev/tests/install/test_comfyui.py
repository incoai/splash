"""`splash comfyui`, with a ComfyUI that says what it was started with."""

import ast
import contextlib
import fcntl
import http.server
import json
import os
import pty
import random
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from install import comfyui, generation_models, launcher, models, paths

# Says how it was started, then runs an engine as the plugin does, in a session of
# its own which ends with its input, until Ctrl+C.
FAKE = """
import json, os, subprocess, sys, time
listed = [open(sys.argv[i + 1]).read() for i, a in enumerate(sys.argv)
          if a == "--extra-model-paths-config"]
names = "SPLASH_ENGINE", "SPLASH_PLUGIN", "SPLASH_STOCK_LOADERS", "BROWSER", "MINE", \\
    "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE"
engine = subprocess.Popen(["/bin/cat"], stdin=subprocess.PIPE, start_new_session=True)
print("STARTED", json.dumps({
    "python": os.environ.get("RAN_AS", sys.executable), "argv": sys.argv, "cwd": os.getcwd(), "listed": listed,
    "environment": {n: os.environ[n] for n in names if n in os.environ},
    "pid": os.getpid(), "engine": engine.pid}), flush=True)
if os.environ.get("STAY"):
    try:
        time.sleep(60)
    except KeyboardInterrupt:
        print("Stopped server", flush=True)
"""
# The launcher, of a runtime that is there and whose locks are the test's.
LAUNCHER = """
import os, sys
from pathlib import Path
from install import launcher
launcher.comfyui.PORT = launcher.CREATE_PORT = int(os.environ["FIRST_PORT"])
launcher.RUNTIME_DIR = Path(sys.argv[1])
launcher._ensure_runtime = lambda: None
launcher.paths.PACKAGED = sys.argv[2] == "packaged"
launcher._version = lambda: "Splash"
raise SystemExit(launcher.main(sys.argv[3:]))
"""


def first_port():
    """One for the launcher to begin at, which is free: on a developer's Mac a ComfyUI may
    run at its own."""
    while True:
        port = random.randrange(20000, 40000)
        with contextlib.suppress(OSError), socket.create_server(("127.0.0.1", port)):
            return port


def make_python(environment):
    """A Python in an environment's folder that tells by which path it was run."""
    python = environment / "bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nRAN_AS="$0" exec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    return python


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class Answers(http.server.BaseHTTPRequestHandler):
    """What a program at ComfyUI's port says to /system_stats."""

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(self.server.stats).encode())

    def log_message(self, *_):
        pass


class ComfyUITests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory(prefix="splash ui "))
        self.root = Path(temporary).resolve()
        self.home, self.runtime = self.root / "home", self.root / "runtime"
        self.data, self.port = self.root / "data", first_port()
        for folder in (self.home, self.runtime):
            folder.mkdir()
        self.environment = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith(("SPLASH_", "PYTHON", "VIRTUAL_ENV", "CONDA_"))
        } | {
            "HOME": str(self.home),
            "FIRST_PORT": str(self.port),
            "SPLASH_DATA_DIR": str(self.data),
            "PYTHONPATH": str(launcher.ROOT),
        }

    def install(self, folder, *, version="0.49.0", environment=".venv", used=None):
        folder = self.home / folder
        folder.mkdir(parents=True)
        (folder / "main.py").write_text(FAKE)
        (folder / "folder_paths.py").touch()
        (folder / "comfyui_version.py").write_text(f'__version__ = "{version}"\n')
        if environment:
            make_python(folder / environment)
        (folder / "user").mkdir()
        if used:
            for path in (folder, folder / "user"):
                os.utime(path, (used, used))
        return folder

    def start(self, *arguments, packaged=False, bare=False, **options):
        """bare: by a Python without the packages of Splash's, as the system's is."""
        return subprocess.Popen(
            [sys.executable, *["-S"] * bare, "-c", LAUNCHER, str(self.runtime)]
            + ["packaged" if packaged else "checkout", "comfyui", *arguments],
            cwd=self.root,
            env=self.environment | options.pop("environment", {}),
            stdin=options.pop("stdin", subprocess.DEVNULL),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **options,
        )

    def opened(self, *arguments, **options):
        """What the fake ComfyUI says it was started with, and the launcher's words."""
        with self.start(*arguments, **options) as program:
            said, error = program.communicate(timeout=30)
        self.assertEqual(program.returncode, 0, error)
        words, _, started = said.partition("STARTED ")
        return json.loads(started), words

    def refused(self, *arguments, status=1, **options):
        with self.start(*arguments, **options) as program:
            said, error = program.communicate(timeout=30)
        self.assertEqual(program.returncode, status, said)
        self.assertNotIn("Traceback", error)
        return error

    def listen(self, port, stats):
        server = http.server.HTTPServer(("127.0.0.1", port), Answers)
        server.stats = stats
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_port

    def make_browser(self):
        """What Python's webbrowser is to open a page with: it prints the address."""
        browser = self.root / "browser"
        browser.write_text('#!/bin/sh\necho "$1"\n')
        browser.chmod(0o755)
        return f"'{browser}' %s"

    def test_opens_the_users_comfyui_with_splashs_nodes_and_engine(self):
        folder = self.install("ComfyUI")
        before = sorted(folder.rglob("*"))
        started, words = self.opened(
            "--port", "18188", "--", "--listen", environment={"MINE": "kept"}
        )
        self.assertEqual(started["python"], str(folder / ".venv/bin/python"))
        self.assertEqual(started["cwd"], str(folder))
        listed, log = str(self.runtime / "comfyui.yaml"), self.runtime / "comfyui.log"
        self.assertEqual(
            started["argv"],
            [str(folder / "main.py"), "--extra-model-paths-config", listed]
            + ["--verbose", "WARNING", "--verbose", "INFO", str(log)]
            + ["--port", "18188", "--auto-launch", "--listen"],
        )
        self.assertEqual(
            started["environment"],
            {
                "SPLASH_ENGINE": str(launcher.paths.BINARY),
                "SPLASH_PLUGIN": str(launcher.ROOT / "comfyui/comfyui-splash"),
                "SPLASH_STOCK_LOADERS": "1",
                "MINE": "kept",
            },
        )
        (listed,) = map(json.loads, started["listed"])
        self.assertEqual(
            listed, {"splash": {"custom_nodes": str(launcher.ROOT / "comfyui")}}
        )
        # What its terminal shows, but for warnings and what Splash computes.
        lines = words.splitlines()
        self.assertEqual(
            lines[:2], [f"Splash in {launcher.ROOT}", f"ComfyUI 0.49.0 in {folder}"]
        )
        self.assertIn("Splash has no model for images or videos yet", lines[2])
        self.assertIn("http://127.0.0.1:18188 opens in your browser", lines[-1])
        self.assertEqual(len(lines), 6)
        self.assertEqual(sorted(folder.rglob("*")), before)

    def test_a_packaged_splashs_own_python_settings_do_not_reach_comfyui(self):
        self.install("ComfyUI")
        started, _ = self.opened(
            packaged=True, environment={"PYTHONDONTWRITEBYTECODE": "1"}
        )
        self.assertNotIn("PYTHONDONTWRITEBYTECODE", started["environment"])
        self.assertNotIn("PYTHONNOUSERSITE", started["environment"])

    def test_the_engine_and_the_nodes_that_ship_with_it_speak_one_protocol(self):
        steps = (paths.ROOT / "runtime/diffusion/Steps.hpp").read_text()
        nodes = (comfyui.PLUGIN / "engine.py").read_text()
        [engine] = re.findall(r"kStepsProtocol = (\d+);", steps)
        [plugin] = re.findall(r"^PROTOCOL = (\d+)$", nodes, re.MULTILINE)
        self.assertEqual(engine, plugin)

    def test_fuller_prompt_offers_the_models_that_rewrite_takes(self):
        code = ast.parse((comfyui.PLUGIN / "prompt.py").read_text())
        [offered] = [
            ast.literal_eval(line.value)
            for line in code.body
            if isinstance(line, ast.Assign) and line.targets[0].id == "MODELS"
        ]
        takes = {m.name for m in generation_models.MODELS if m.quantized and m.rewrites}
        self.assertEqual(set(offered.values()), takes)

    def test_lists_the_installed_models_where_they_lie(self):
        self.install("ComfyUI")
        snapshot = self.root / "hub/models--a--b/snapshots" / ("0" * 40)
        files = {
            "denoiser/model.safetensors": "split/diffusion_models/d.safetensors",
            "text_encoder/model.safetensors": "split/text_encoders/t.safetensors",
            "pixels/model.safetensors": "vae/v.safetensors",
            "fast_pixels/model.safetensors": "vae/gone.safetensors",
            "audio/model.safetensors": "vae/a.safetensors",
            "adapter_4/model.safetensors": "four steps.safetensors",
            "distillation/model.safetensors": "loras/l.safetensors",
            "preview/model.safetensors": "vae_approx/p.safetensors",
        }
        for name in files.values():
            path = snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if "gone" not in name:
                path.touch()

        def record(model, **more):
            assembly = self.data / "models/.resolved" / model
            assembly.mkdir(parents=True)
            entry = {"bytes": 0, "mtime_ns": 0, "digest": "0" * 64}
            value = {
                "version": 1,
                "model": f"a/{model}",
                "family": "F",
                "sources": {"target": {"repo": "a/b", "revision": "0" * 40}},
                "files": {
                    path: {"path": str(snapshot / name), **entry}
                    for path, name in files.items()
                },
            }
            (assembly / "model.json").write_text(json.dumps(value | more))
            link = models.selection_link(self.data / "models", f"a/{model}")
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(assembly)

        record("Pictures")
        # One that chats is none of ComfyUI's.
        record("Chat", target_format="mlx-affine", vision_format="none")
        started, words = self.opened()
        self.assertEqual(
            json.loads(started["listed"][0])["splash"],
            {
                "custom_nodes": str(launcher.ROOT / "comfyui"),
                "diffusion_models": str(snapshot / "split/diffusion_models"),
                "text_encoders": str(snapshot / "split/text_encoders"),
                "vae": str(snapshot / "vae"),
                "loras": f"{snapshot}\n{snapshot / 'loras'}",
                "vae_approx": str(snapshot / "vae_approx"),
            },
        )
        self.assertIn("Models of Splash's in its lists: a/Pictures\n", words)

    def test_leaves_comfyuis_own_loaders_alone_if_asked_to(self):
        self.install("ComfyUI")
        started, words = self.opened("--splash-nodes-only")
        self.assertEqual(started["environment"]["SPLASH_STOCK_LOADERS"], "0")
        self.assertNotIn("Load CLIP", words)

    def test_takes_the_one_used_last_and_then_the_one_opened_last(self):
        old = self.install("ComfyUI", used=1000)
        new = self.install("Documents/ComfyUI", used=2000, environment="venv")
        started, words = self.opened()
        self.assertEqual(started["cwd"], str(new))
        self.assertIn(f"For another, name its folder with --folder: {old}\n", words)
        # Named once, by its folder or the one that has it, it stays the one.
        for arguments in (["--folder", str(self.home)], []):
            started, words = self.opened(*arguments)
            self.assertEqual(started["cwd"], str(old))
            self.assertNotIn("--folder", words)
        error = self.refused("--folder", str(self.root), status=comfyui.NOT_FOUND)
        self.assertIn("no ComfyUI is in", error)

    def test_one_that_is_away_for_a_start_is_the_one_again_after_it(self):
        away, other = self.install("disk/ComfyUI"), self.install("ComfyUI")
        self.opened("--folder", str(away))
        away.rename(self.root / "elsewhere")
        started, words = self.opened()
        self.assertEqual(started["cwd"], str(other))
        self.assertIn(f"The ComfyUI opened last, in {away}, is not there now", words)
        (self.root / "elsewhere").rename(away)
        started, words = self.opened()
        self.assertEqual(started["cwd"], str(away))
        self.assertNotIn("opened last", words)

    def test_runs_the_python_that_is_named_and_remembers_it(self):
        folder = self.install("ComfyUI", environment=None)
        self.assertIn("splash comfyui --python PATH", self.refused())
        self.assertIn("is no Python", self.refused("--python", str(folder)))
        for arguments in (["--python", sys.executable], []):
            started, _ = self.opened(*arguments)
            self.assertEqual(started["python"], sys.executable)

    def test_a_python_that_was_named_and_is_gone_gives_way_to_the_folders(self):
        folder = self.install("ComfyUI")
        named = make_python(self.root / "named")
        self.assertEqual(self.opened("--python", str(named))[0]["python"], str(named))
        named.unlink()
        started, words = self.opened()
        self.assertEqual(started["python"], str(folder / ".venv/bin/python"))
        self.assertIn(f"{named}, named before with --python, is not there", words)
        self.assertNotIn("named before", self.opened()[1])

    def test_runs_the_environment_that_the_shell_is_in(self):
        self.install("ComfyUI", environment=None)
        python = make_python(self.root / "conda")
        started, _ = self.opened(environment={"CONDA_PREFIX": str(self.root / "conda")})
        self.assertEqual(started["python"], str(python))

    def test_says_how_to_get_one_where_there_is_none(self):
        said = self.refused(status=comfyui.NOT_FOUND)
        self.assertIn(comfyui.ADDRESS, said)
        self.assertIn("--folder PATH", said)

    def test_asks_in_a_terminal_for_the_folder_and_remembers_it(self):
        folder = self.install("far/away/My ComfyUI")
        screen, terminal = pty.openpty()
        self.addCleanup(os.close, screen)
        # As a terminal types the path of what is dragged into it.
        escaped = str(folder).replace(" ", "\\ ")
        os.write(screen, f"{self.home}\n{escaped}\n".encode())
        started, words = self.opened(stdin=terminal)
        os.close(terminal)
        self.assertIn(comfyui.ADDRESS, words)
        self.assertIn(f"No ComfyUI is in {self.home}\n", words)
        self.assertEqual(started["cwd"], str(folder))
        self.assertEqual(self.opened()[0]["cwd"], str(folder))

    def test_refuses_a_comfyui_that_the_plugin_is_too_new_for(self):
        folder = self.install("ComfyUI", version="0.48.12")
        self.assertIn("0.48.12, and Splash's nodes need 0.49.0", self.refused())
        (folder / "comfyui_version.py").unlink()
        self.assertIn("an old one, and Splash's nodes need 0.49.0", self.refused())

    def test_opens_the_comfyui_of_its_app_as_the_app_does(self):
        app = self.home / "Library/Application Support/Comfy Desktop"
        shared = self.home / "ComfyUI-Shared/input"
        own, old = self.root / "my pictures", self.root / "old base"
        for folder in (app / "instance-model-paths", app / "comfy-procs", shared):
            folder.mkdir(parents=True)
        own.mkdir()
        old.mkdir()
        one = self.home / "ComfyUI-Installs/One"
        two = self.home / "ComfyUI-Installs/Two"
        self.install(one / "ComfyUI", used=3000)
        self.install(two / "ComfyUI", used=1000, environment=None)
        installs = [
            {
                "id": "inst-1",
                "installPath": str(one),
                "launchArgs": "--enable-manager --preview-method 'taesd'",
                "useSharedOutput": False,
                "outputDir": str(own),
            },
            {
                "id": "inst-2",
                "installPath": str(two),
                "adopted": True,
                "adoptedBaseDir": str(old),
                "adoptedPythonPath": sys.executable,
            },
            {"id": "gone", "installPath": str(self.home / "gone")},
            {"id": "cloud", "installPath": ""},
        ]
        (app / "installations.json").write_text(json.dumps(installs))
        listed = app / "instance-model-paths/inst-1.yaml"
        listed.write_text("theirs")
        before = {path: path.stat().st_mtime_ns for path in app.rglob("*")}

        started, _ = self.opened("--port", "18189")
        self.assertEqual(started["cwd"], str(one))
        self.assertEqual(
            started["argv"],
            [str(one / "ComfyUI/main.py")]
            + ["--input-directory", str(shared), "--output-directory", str(own)]
            + ["--extra-model-paths-config", str(listed)]
            + ["--enable-manager", "--preview-method", "taesd"]
            + ["--extra-model-paths-config", str(self.runtime / "comfyui.yaml")]
            + ["--verbose", "WARNING"]
            + ["--verbose", "INFO", str(self.runtime / "comfyui.log")]
            + ["--port", "18189", "--auto-launch"],
        )
        self.assertEqual(started["listed"][0], "theirs")

        # One that came over from the app before has its Python and base elsewhere.
        started, _ = self.opened("--folder", str(two))
        self.assertEqual(started["python"], sys.executable)
        self.assertEqual(
            started["argv"][1:7],
            ["--base-directory", str(old), "--user-directory", str(old / "user")]
            + ["--input-directory", str(shared)],
        )
        after = {path: path.stat().st_mtime_ns for path in app.rglob("*")}
        self.assertEqual(after, before)

        port = self.listen(0, {"system": {"comfyui_version": "0.49.0"}})
        running = app / "comfy-procs/one.json"
        with subprocess.Popen(["/bin/sleep", "60"]) as sleeping:
            process = {"installationId": "inst-1", "childPid": sleeping.pid}
            running.write_text(json.dumps(process | {"port": port}))
            said = self.refused("--folder", str(one))
            # Its number may be another program's by now: nothing answers there.
            with socket.create_server(("127.0.0.1", 0)) as free:
                gone = free.getsockname()[1]
            running.write_text(json.dumps(process | {"port": gone}))
            self.opened("--folder", str(one))
            sleeping.kill()
        self.assertIn("ComfyUI's app runs this ComfyUI already, at http://", said)
        running.write_text(json.dumps(process | {"port": port}))
        self.opened("--folder", str(one))

    def test_what_comfyuis_app_writes_in_another_way_stops_no_other_one(self):
        app = self.home / "Library/Application Support/Comfy Desktop"
        app.mkdir(parents=True)
        plain, one = self.install("ComfyUI", used=1000), self.install("One/ComfyUI")
        place = {"id": "1", "installPath": str(one.parent)}
        for record in (
            place | {"launchArgs": ["--enable-manager"]},
            place | {"useSharedInput": False, "inputDir": 7},
            {"id": "1", "installPath": [str(one)]},
            "One",
        ):
            with self.subTest(record=record):
                good = {"id": "2", "installPath": str(plain)}
                (app / "installations.json").write_text(json.dumps([record, good]))
                started, _ = self.opened("--folder", str(plain))
                self.assertIn("--enable-manager", started["argv"])
                # Named by its folder, the odd one opens as one without the app.
                started, _ = self.opened("--folder", str(one))
                self.assertEqual(started["cwd"], str(one))

    def test_the_first_start_needs_no_package_of_the_launchers_python(self):
        self.install("ComfyUI")
        started, _ = self.opened(bare=True)
        self.assertIn("custom_nodes", json.loads(started["listed"][0])["splash"])

    def test_one_that_is_still_opening_is_not_the_one_before_it(self):
        there = self.listen(0, {"system": {"comfyui_version": "0.49.0"}})
        before = {"address": ["127.0.0.1", there], "folder": str(self.home)}
        (self.runtime / "comfyui.lock").write_text(json.dumps(before))
        screen, terminal = pty.openpty()
        self.addCleanup(os.close, screen)
        first = self.start(stdin=terminal)
        os.close(terminal)
        for end in (first.wait, first.kill, first.stdout.close, first.stderr.close):
            self.addCleanup(end)
        # It asks for a folder, as there is none.
        self.assertIn("No ComfyUI was found", first.stdout.readline())
        self.assertIn("is opening ComfyUI already", self.refused())

    def test_a_port_that_is_taken(self):
        self.install("ComfyUI")
        other = self.listen(0, {"model": "no ComfyUI"})
        for arguments in (["--port", str(other)], ["--", f"--port={other}"]):
            said = self.refused(*arguments)
            self.assertIn(f"another program has port {other}", said)
        theirs = self.listen(0, {"system": {"comfyui_version": "0.49.0"}})
        said = self.refused("--port", str(theirs))
        self.assertIn(f"another ComfyUI runs at http://127.0.0.1:{theirs}", said)

    def test_the_address_is_the_one_it_listens_at(self):
        self.install("ComfyUI")
        for listen, page in (
            (["--listen"], "127.0.0.1"),
            (["--listen", "0.0.0.0,::"], "127.0.0.1"),
            (["--listen=192.0.2.7,127.0.0.1"], "192.0.2.7"),
            (["--listen", "::1"], "[::1]"),
        ):
            with self.subTest(listen=listen):
                _, words = self.opened("--port", "18191", "--", *listen)
                self.assertIn(f"http://{page}:18191 opens in your browser", words)
        # A second start finds it there too.
        with http.server.HTTPServer(("127.0.0.1", 0), Answers) as server:
            server.stats = {"system": {"comfyui_version": "0.49.0"}}
            threading.Thread(target=server.serve_forever, daemon=True).start()
            named = ["--listen", "localhost", "--port", str(server.server_port)]
            said = self.refused("--", *named)
            server.shutdown()
        self.assertIn(f"runs at http://localhost:{server.server_port} already", said)

    def test_takes_the_next_free_port_where_none_is_named(self):
        self.install("ComfyUI")
        self.listen(self.port, {"model": "no ComfyUI"})
        started, _ = self.opened()
        port = started["argv"][started["argv"].index("--port") + 1]
        self.assertGreater(int(port), self.port)

    def test_ctrl_c_ends_it_with_its_engines_and_until_then_it_is_the_one(self):
        folder = self.install("ComfyUI")
        other = self.install("else/where/ComfyUI")
        lock = self.runtime / "comfyui.lock"
        port = self.listen(0, {"system": {"comfyui_version": "0.49.0"}})
        with self.start(
            "--port", "18190", environment={"STAY": "1"}, start_new_session=True
        ) as program:
            self.addCleanup(program.kill)
            lines = iter(program.stdout.readline, "")
            line = next(each for each in lines if each.startswith("STARTED "))
            started = json.loads(line.removeprefix("STARTED "))
            # It runs in the launcher's place, and holds Splash's files.
            self.assertEqual(started["pid"], program.pid)
            with (self.runtime / "serve.lock").open("a+") as upgrade:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(upgrade, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertIn("is opening ComfyUI already", self.refused())
            # Another one is refused once its page answers.
            owner = json.loads(lock.read_text())
            address = ["127.0.0.1", 18190]
            self.assertEqual(owner, {"address": address, "folder": str(folder)})
            address = ["127.0.0.1", port]
            lock.write_text(json.dumps(owner | {"address": address}))
            said = self.refused("--folder", str(other))
            self.assertIn(f"Splash runs the ComfyUI in {folder} already", said)
            # The same one is shown.
            browser = self.make_browser()
            for preset in (None, *comfyui.presets()[:1]):
                arguments = ["--preset", preset] if preset else []
                with self.start(
                    *arguments,
                    "--folder",
                    str(folder),
                    environment={"BROWSER": browser},
                ) as second:
                    shown, _ = second.communicate(timeout=30)
                self.assertEqual(second.returncode, 0)
                self.assertIn("ComfyUI is open already", shown)
                self.assertIn(comfyui.url(address, preset) + "\n", shown)
            os.killpg(program.pid, signal.SIGINT)
            rest, _ = program.communicate(timeout=30)
        self.assertEqual((program.returncode, rest), (0, "Stopped server\n"))
        end = time.monotonic() + 5
        while alive(started["engine"]) and time.monotonic() < end:
            time.sleep(0.01)
        self.assertFalse(alive(started["engine"]))
        self.opened()

    def test_each_model_in_int8_opens_a_workflow_of_its_own(self):
        self.assertEqual(
            {model.name for model in generation_models.MODELS if model.quantized},
            comfyui.WORKFLOWS.keys(),
        )
        self.assertLessEqual(set(comfyui.WORKFLOWS.values()), set(comfyui.presets()))

    def test_a_preset_is_the_page_that_opens(self):
        self.install("ComfyUI")
        with self.start("--preset", "none such") as program:
            _, error = program.communicate(timeout=30)
        self.assertEqual(program.returncode, 2)
        self.assertIn("--preset", error)
        for name in comfyui.presets():
            self.assertRegex(name, r"^[A-Za-z0-9_.-]+$")
        one = comfyui.ComfyUI(Path("/ui"), "/python", Path("/ui"), Path("/ui/user"))
        _, added = comfyui.command(
            one, ("127.0.0.1", 8188), "/paths", "/log", [], preset="Z-Image"
        )
        # As Python's webbrowser reads it, by which ComfyUI opens its page.
        browser = self.make_browser().removesuffix(" %s")
        command = added["BROWSER"].replace("/usr/bin/open", browser)
        page = subprocess.run(
            [sys.executable, "-c"]
            + ["import webbrowser as w; w.get(__import__('sys').argv[1]).open('A')"]
            + [command],
            capture_output=True,
            text=True,
        ).stdout
        self.assertEqual(page, "A/?template=Z-Image&source=comfyui-splash\n")

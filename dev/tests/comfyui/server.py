"""A ComfyUI of the tests' own, with the plugin, nodes of the
tests' own (nodes/) and tiny models.

ComfyUI's own folders stay as they are: it runs with a base directory of its own, in a
temporary folder. Splash's engine is reference.py.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PLUGIN = ROOT / "comfyui/comfyui-splash"
with socket.create_server(("127.0.0.1", 0)) as free:
    PORT = free.getsockname()[1]
URL = f"http://127.0.0.1:{PORT}"


def use(folder):
    """Has this process find ComfyUI's modules, on the CPU."""
    arguments, sys.argv = sys.argv, [sys.argv[0], "--cpu"]
    sys.path[:0] = [folder, str(HERE)]
    import logging

    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.cli_args  # noqa: F401

    logging.getLogger().setLevel(logging.ERROR)
    sys.argv = arguments


def memory():
    """The bytes of memory that are free or can be."""
    import psutil

    return psutil.virtual_memory().available


def ask(path, body=None, method=None):
    data = None if body is None else json.dumps(body).encode()
    asked = urllib.request.Request(
        URL + path, data, {"Content-Type": "application/json"}, method=method
    )
    try:
        with urllib.request.urlopen(asked) as answer:
            return json.loads(answer.read() or b"null")
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode()[:2000]) from None


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


class ComfyUI:
    def __init__(self, folder, models=None, gpu=False, flags=(), **settings):
        self.folder = folder = os.path.abspath(folder)
        self.base = Path(tempfile.mkdtemp(prefix="comfyui-splash-"))
        for name in ("custom_nodes", "output", "input", "user", "temp"):
            (self.base / name).mkdir()
        (self.base / "custom_nodes/comfyui-splash").symlink_to(PLUGIN)
        (self.base / "custom_nodes/splash-tests").symlink_to(HERE / "nodes")
        if models:
            (self.base / "models").symlink_to(models)
        self.journal = self.base / "journal"
        self.journal.touch()
        self.seen = self.read = 0
        settings = {
            "SPLASH_ENGINE": str(HERE / "reference"),
            "REFERENCE_PYTHON": sys.executable,
            "REFERENCE_COMFYUI": folder,
            "REFERENCE_JOURNAL": str(self.journal),
            "PYTHONDONTWRITEBYTECODE": "1",
        } | settings
        if not os.path.isabs(settings["SPLASH_ENGINE"]):  # one that a test makes
            settings["SPLASH_ENGINE"] = str(self.base / settings["SPLASH_ENGINE"])
        command = [
            sys.executable,
            "-B",
            "main.py",
            "--port",
            str(PORT),
            "--base-directory",
            self.base,
        ]
        command += [
            "--disable-auto-launch",
            "--offline",
            *([] if gpu else ["--cpu"]),
            *flags,
        ]
        with open(self.base / "log", "wb") as log:
            self.process = subprocess.Popen(
                command,
                cwd=folder,
                stdout=log,
                stderr=log,
                env=os.environ | settings,
                start_new_session=True,
            )
        for _ in range(240):
            if self.process.poll() is not None:
                break
            try:
                ask("/system_stats")
                return
            except OSError:
                time.sleep(0.25)
        raise SystemExit("ComfyUI did not start:\n" + self.log()[-3000:])

    def log(self):
        return (self.base / "log").read_text()

    def new_log(self):
        """What ComfyUI has said since the last look."""
        text = self.log()
        new, self.read = text[self.read :], len(text)
        return new

    def run(self, graph):
        return self.wait(ask("/prompt", {"prompt": graph})["prompt_id"])

    @staticmethod
    def wait(asked, seconds=600):
        for _ in range(50 * seconds):
            done = ask(f"/history/{asked}").get(asked)
            if done and done["status"]["status_str"] in ("success", "error"):
                return done
            time.sleep(0.02)
        raise TimeoutError(asked)

    def error(self, graph):
        done = self.run(graph)
        assert done["status"]["status_str"] == "error", done["status"]
        kind, about = done["status"]["messages"][-1]
        return about.get("exception_message", kind)

    def latents(self, graph):
        """What the graph's SaveLatent saves: the tensors of the file."""
        from safetensors.torch import load_file

        done = self.run(graph)
        if done["status"]["status_str"] != "success":
            about = done["status"]["messages"][-1][1]
            raise RuntimeError(about.get("exception_message", str(about))[:600])
        file = next(
            file
            for output in done["outputs"].values()
            for file in output.get("latents", ())
        )
        return load_file(self.base / "output" / file["subfolder"] / file["filename"])

    def saved(self, graph):
        """The tensors of the one file that the graph saves under output/splash-saved."""
        from safetensors.torch import load_file

        for old in (self.base / "output").glob("splash-saved*"):
            old.unlink()
        done = self.run(graph)
        if done["status"]["status_str"] != "success":
            raise RuntimeError(
                done["status"]["messages"][-1][1].get("exception_message", "?")[:600]
            )
        (file,) = (self.base / "output").glob("splash-saved*")
        return load_file(file)

    def new_lines(self):
        """The messages that the engine got since the last look."""
        lines = self.journal.read_text().splitlines()
        new, self.seen = lines[self.seen :], len(lines)
        return list(map(json.loads, new))

    def end(self):
        # Not by SIGINT, which what a job in the background starts ignores.
        self.process.terminate()
        try:
            self.process.wait(5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        shutil.rmtree(self.base)

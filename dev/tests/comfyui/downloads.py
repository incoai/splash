"""What a workflow lacks, downloaded while ComfyUI runs: by a Splash of the tests' own, whose
models' files are a hundredth as long, so that a stop falls amid one, from a server on this
Mac in the place of Hugging Face. Nothing goes over the network.

    COMFYUI/.venv/bin/python dev/tests/comfyui/downloads.py COMFYUI
"""

import json
import re
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import ANY

from server import HERE, PLUGIN, ROOT, ComfyUI, ask

TABLE = "install/generation-models.json"


def files_of(models):
    """The files of each model of the table, and those that come later."""
    for model in models:
        yield from (model["files"], *model["later"].values())


class Hub(ThreadingHTTPServer):
    """Has every file of the table, of zeros. `pace`: the bytes a second that it sends, or none.
    `gated`: the repositories whose files it refuses."""

    daemon_threads = True

    def __init__(self, table):
        super().__init__(("127.0.0.1", 0), Asked)
        self.pace, self.gated, self.sent = None, set(), []
        self.left = threading.Event()  # who asked has hung up amid a file
        self.files = {}
        for files in files_of(json.loads(table.read_text())):
            for source, sizes in files.items():
                self.files.setdefault(tuple(source.split("@")), {}).update(sizes)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_port}"


class Asked(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = self.path.partition("?")[0]
        if about := re.fullmatch(r"/api/models/(.+)/revision/(\w+)", path):
            files = self.server.files[about.groups()]
            siblings = [
                {"rfilename": name, "size": size, "blobId": self.blob(name)}
                for name, size in files.items()
            ]
            said = {"id": about[1], "sha": about[2], "siblings": siblings}
            return self.answer(json.dumps(said).encode())
        if tree := re.fullmatch(r"/api/models/(.+)/tree/(\w+)", path):
            files = self.server.files[tree.groups()]
            entries = [
                {"type": "file", "path": name, "size": size, "oid": self.blob(name)}
                for name, size in files.items()
            ]
            return self.answer(json.dumps(entries).encode())
        file = re.fullmatch(r"/([^/]+/[^/]+)/resolve/(\w+)/(.+)", path)
        if not file:
            return self.answer(b"", 404)
        repo, commit, file = file.groups()
        if repo in self.server.gated:
            return self.answer(b"", 403, {"X-Error-Code": "GatedRepo"})
        size = self.server.files[repo, commit][file]
        headers = {"ETag": f'"{self.blob(file)}"', "X-Repo-Commit": commit}
        self.answer(None, 200, headers | {"Content-Length": size})
        if self.command == "GET":
            self.server.sent.append(file)
            self.send(size)

    def answer(self, body, status=200, headers=None):
        self.send_response(status)
        for name, value in (
            {"Content-Length": len(body or b"")} | (headers or {})
        ).items():
            self.send_header(name, str(value))
        self.end_headers()
        if body and self.command == "GET":
            self.wfile.write(body)

    def send(self, size):
        part = min(size, (self.server.pace or 1 << 24) // 10 or 1)
        try:
            while size > 0:
                self.wfile.write(bytes(min(part, size)))
                size -= part
                if self.server.pace:
                    time.sleep(0.1)
        except OSError:
            self.close_connection = True
            self.server.left.set()

    @staticmethod
    def blob(name):
        return f"{abs(hash(name)):040x}"[-40:]


def make_splash(folder, divide):
    """A Splash in a folder, whose engine is the reference, and whose models' files have so many
    times fewer bytes, of which there are always at least 1."""
    for name in ("install", "server"):
        shutil.copytree(ROOT / name, folder / name, symlinks=True)
    (folder / ".venv").symlink_to((ROOT / ".venv").resolve())
    table = json.loads((ROOT / TABLE).read_text())
    for files in files_of(table):
        for sizes in files.values():
            sizes |= {file: max(size // divide, 1) for file, size in sizes.items()}
    (folder / TABLE).write_text(json.dumps(table))
    # It keeps whose files are whose in the user's own folder, but for this copy.
    paths = folder / "install/paths.py"
    home = 'Path.home() / "Library/Application Support/Splash"'
    assert home in (code := paths.read_text())
    paths.write_text(code.replace(home, 'ROOT / "support"'))
    program = folder / "build/splash"
    program.parent.mkdir()
    program.write_text(
        f'#!/bin/sh\n[ "$1" = device-check ] || exec "{HERE}/reference" "$@"\n'
    )
    program.chmod(0o755)
    return program


def settings(folder, program, hub):
    """What a ComfyUI needs to ask that Hub alone, and to keep what it gets in a folder."""
    return {
        "SPLASH_ENGINE": str(program),
        "SPLASH_PLUGIN": str(PLUGIN),
        "SPLASH_DATA_DIR": str(folder / "data"),
        "HF_HOME": str(folder / "hf"),
        "HF_HUB_CACHE": str(folder / "hf/hub"),
        "HF_ENDPOINT": hub.url,
        "HF_TOKEN": "",
    }


ROUTE = "/splash/download"
FILES = {
    "UNETLoader": "qwen_image_2.1_turbo_int8_convrot.safetensors",
    "CLIPLoader": "qwen3vl_8b_int8_convrot.safetensors",
    "VAELoader": "qwen_image_2.1_vae_bf16.safetensors",
}


def lists():
    """What ComfyUI's loaders offer."""
    inputs = "unet_name", "clip_name", "vae_name"
    for kind, name in zip(FILES, inputs, strict=True):
        yield ask(f"/object_info/{kind}")[kind]["input"]["required"][name][0]


def listed():
    return [name in files for name, files in zip(FILES.values(), lists(), strict=True)]


def ends(states=("ready", "stopped", "failed")):
    """The state of the download once it is one of these."""
    for _ in range(600):
        if (now := ask(ROUTE)) and now["state"] in states:
            return now
        time.sleep(0.05)
    raise TimeoutError(now)


def check(comfy, hub, folder):
    asked = {"missing": sorted(FILES.values()), "here": []}
    assert ask(ROUTE) is None and listed() == [False] * 3
    terms = ask(f"{ROUTE}/wanting", asked)
    whole = terms["bytes"]
    assert terms["title"] == "Qwen-Image-2.1" and whole > 170e6 and not hub.sent
    assert ask(f"{ROUTE}/wanting", {"missing": ["x.safetensors"], "here": []}) is None
    more = asked | {"missing": [*asked["missing"], "x.safetensors"]}
    assert ask(f"{ROUTE}/wanting", more) == terms | {
        "left": ["x.safetensors"],
        "room": ANY,
    }

    # Stopped in the first file, and no second one beside it.
    hub.pace = 20_000_000
    ask(ROUTE, asked)
    for _ in range(100):
        if (now := ends(["running"]))["done"]:
            break
        time.sleep(0.1)
    assert 0 < now["done"] < now["total"] == whole and now["names"] == json.dumps(asked)
    try:
        ask(ROUTE, asked)
    except RuntimeError:
        pass
    else:
        raise AssertionError("two at a time")
    ask(ROUTE, method="DELETE")
    assert (now := ends())["state"] == "stopped", now
    assert hub.left.wait(10), "the installer goes on after a stop"
    assert listed() == [False] * 3

    # Before there is a program to stop, too.
    ask(ROUTE, asked)
    ask(ROUTE, method="DELETE")
    assert (now := ends())["state"] == "stopped", now

    # What an installer says that nobody expects does not leave the page waiting.
    installer = folder / "splash/install/comfyui_models.py"
    code = installer.read_text()
    for says, state in (("'{no JSON'", "ready"), ("'x' * 100_000", "failed")):
        installer.write_text(f"print({says}, flush=True)")
        ask(ROUTE, asked)
        assert (now := ends())["state"] == state, now
        # And of a question that fails it hears that it did.
        assert "message" in ask(f"{ROUTE}/wanting", asked)["failure"]
    installer.write_text(code)

    # What is refused says why.
    hub.pace, hub.gated = None, {"Comfy-Org/Qwen-Image-2.1"}
    ask(ROUTE, asked)
    refused = ends(["failed"])["failure"]
    assert refused["kind"] == "gated", refused
    assert refused["page"] == "https://huggingface.co/Comfy-Org/Qwen-Image-2.1"

    # Then all of it, which the loaders have at once.
    hub.gated = set()
    ask(ROUTE, asked)
    done = ends(["ready", "failed"])
    assert done["state"] == "ready", done
    assert done["done"] == done["total"] and listed() == [True] * 3
    assert ask(f"{ROUTE}/wanting", asked)["bytes"] == 0
    hub.gated = {"Comfy-Org/Qwen-Image-2.1"}  # and nothing is asked for again
    ask(ROUTE, asked)
    done = ends(["ready", "failed"])
    assert (done["state"], done["title"]) == ("ready", "Qwen-Image-2.1"), done

    # The text encoder of another model alone, whose installer ends with ComfyUI.
    hub.pace = 20_000_000
    hub.left.clear()
    encoder = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    denoiser = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    ask(ROUTE, {"missing": [encoder], "here": [denoiser]})
    while Path(hub.sent[-1]).name != encoder:
        time.sleep(0.05)
    comfy.process.terminate()
    assert hub.left.wait(10), "the installer goes on without ComfyUI"


def main(comfyui):
    with tempfile.TemporaryDirectory(prefix="splash-downloads-") as folder:
        folder = Path(folder).resolve()
        program = make_splash(folder / "splash", divide=100)
        hub = Hub(folder / "splash" / TABLE)
        comfy = ComfyUI(comfyui, **settings(folder, program, hub))
        try:
            check(comfy, hub, folder)
            print("ok      what a workflow lacks is downloaded, stopped and refused")
        except Exception:
            print(comfy.log()[-3000:])
            raise
        finally:
            comfy.end()


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Open the user's own ComfyUI with Splash in it.

ComfyUI reads from a file of Splash's where the plugin is (PLUGIN) and where the
models installed here lie: nothing is copied, and nothing is written into its
folder. It then runs in the launcher's place, so that Ctrl+C is ComfyUI's; the
engines the plugin starts end with it.
"""

import argparse
import contextlib
import http.client
import json
import os
import re
import shlex
import sys
import webbrowser
from dataclasses import dataclass, replace
from pathlib import Path

from server import diagnostics, loopback

from . import paths

ADDRESS = "https://www.comfy.org/download"
# The folder ComfyUI loads its nodes from, and the one plugin in it. A user may have
# a copy of the plugin in ComfyUI's own folder: told of PLUGIN, it leaves the nodes to
# this one, which is of the engine's release.
NODES = paths.ROOT / "comfyui"
PLUGIN = NODES / "comfyui-splash"
# The first ComfyUI that has the models whose code the plugin builds on.
OLDEST = "0.49.0"
# Where it answers unless its user says otherwise.
HOST, PORT = "127.0.0.1", 8188


class ComfyUIError(RuntimeError):
    pass


class NotFound(ComfyUIError):
    """There is no ComfyUI to open, or none in the folder that the user names."""


# The status of a command that ends with it, by which the app asks for the folder.
NOT_FOUND = os.EX_NOINPUT


@dataclass(frozen=True)
class ComfyUI:
    """One on this Mac, and how its user starts it."""

    folder: Path  # its main.py's
    python: str | Path | None
    # The folder it starts in, and its user's own arguments.
    directory: Path
    # Where it keeps the user's workflows, and a log of each start.
    user: Path
    arguments: tuple[str, ...] = ()
    # Where it answers already, run by ComfyUI's app: a host and a port.
    running: tuple[str, int] | None = None

    @property
    def started(self):
        """When it last started, or was installed."""
        there = (path for path in (self.user, self.folder) if os.path.exists(path))
        return max((path.stat().st_mtime for path in there), default=0)

    @property
    def version(self):
        try:
            text = (self.folder / "comfyui_version.py").read_text()
        except OSError:
            return None
        found = re.search(r"__version__ = \"([\d.]+)", text)
        return found and found[1]


def _json(path, kind):
    """What a JSON file holds, or an empty one of that kind."""
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        value = None
    return value if isinstance(value, kind) else kind()


def _words(line):
    """A line as the shell reads it, or, of one it would not end, by its spaces."""
    try:
        return shlex.split(line)
    except ValueError:
        return line.split()


def _python(folder):
    """The Python of ComfyUI's environment in its folder, or of the one that the shell
    is in; None if there is neither."""
    environments = [folder / name for name in (".venv", "venv", ".env", "env")]
    environments += [
        Path(value)
        for name in ("VIRTUAL_ENV", "CONDA_PREFIX")
        if (value := os.environ.get(name))
    ]
    pythons = (environment / "bin/python" for environment in environments)
    return next(filter(os.path.isfile, pythons), None)


def _plain(folder):
    return ComfyUI(folder, _python(folder), folder, folder / "user")


def _of_the_app():
    """Those that ComfyUI's app for the Mac installed or was shown (Comfy-Org/Comfy-Desktop
    1.3, launch.ts). Its files are read alone, and one that it writes in another way is
    passed over."""
    data = Path.home() / "Library/Application Support/Comfy Desktop"
    settings = _json(data / "settings.json", dict)
    processes = [_json(path, dict) for path in data.glob("comfy-procs/*.json")]
    for record in _json(data / "installations.json", list):
        with contextlib.suppress(AttributeError, TypeError, ValueError):
            if found := _recorded(record, data, settings, processes):
                yield found


def _recorded(record, data, settings, processes):
    """One of the app's, with the arguments, models and folders that the app gives it; None
    if none is there."""
    if not record.get("installPath"):
        return None
    place = Path(record["installPath"])
    if not (folder := next(filter(_is_one, (place, place / "ComfyUI")), None)):
        return None
    arguments = []
    # One of an earlier app keeps its environment, nodes and pictures elsewhere.
    base = record.get("adoptedBaseDir") if record.get("adopted") else None
    user = Path(base or folder) / "user"
    if base:
        arguments += ["--base-directory", base, "--user-directory", str(user)]
    for kind in ("input", "output"):
        own = record.get(f"{kind}Dir")
        if record.get(f"useShared{kind.title()}") is not False:
            shared = Path.home() / "ComfyUI-Shared" / kind
            own = settings.get(f"{kind}Dir") or str(shared)
        if own and Path(own).is_dir():
            arguments += [f"--{kind}-directory", own]
    models = data / "instance-model-paths" / f"{record.get('id')}.yaml"
    if models.is_file():
        arguments += ["--extra-model-paths-config", str(models)]
    launch = record.get("launchArgs")
    arguments += _words("--enable-manager" if launch is None else launch)
    named = (
        record.get("adoptedPythonPath") if base else None,
        record.get("venvPath") and f"{record['venvPath']}/bin/python",
        place / "envs/default/bin/python3",
    )
    # A process may have the number of one that is gone.
    addresses = (
        (_named(arguments)[0], process.get("port"))
        for process in processes
        if process.get("installationId") == record.get("id")
        and _alive(process.get("childPid"))
    )
    return ComfyUI(
        folder,
        next((p for p in named if p and os.path.isfile(p)), None) or _python(folder),
        place,
        user,
        tuple(arguments),
        next((each for each in addresses if _answers(each) is not None), None),
    )


def _alive(pid):
    try:
        os.kill(pid, 0)
    except (OSError, TypeError, OverflowError):
        return False
    return True


def _is_one(folder):
    return all(os.path.isfile(folder / name) for name in ("main.py", "folder_paths.py"))


def installations():
    """The ComfyUIs in the usual places, the one that started last first: those of
    ComfyUI's app, and the folders ComfyUI in the home folder and in the folders there,
    or where comfy-cli makes it."""
    home = Path.home()
    found = {comfyui.folder.resolve(): comfyui for comfyui in _of_the_app()}
    for folder in (home, *sorted(home.iterdir()), home / "Documents/comfy"):
        if _is_one(folder := folder / "ComfyUI"):
            found.setdefault(folder.resolve(), _plain(folder))
    return sorted(found.values(), key=lambda each: each.started, reverse=True)


def _at(place, known):
    """The one in a folder that the user names, or None."""
    place = Path(os.path.abspath(Path(place).expanduser()))
    for folder in (place, place / "ComfyUI"):
        if _is_one(folder):
            same = (c for c in known if c.folder.resolve() == folder.resolve())
            return next(same, None) or _plain(folder)
    return None


def _ask(known):
    """The one whose folder the user types, or drags into the terminal."""
    missing = (
        "No ComfyUI was found in the usual places. If you have none, install it "
        f"first: {ADDRESS}"
    )
    if not sys.stdin.isatty():
        raise NotFound(
            f"{missing}. If you have one, name its folder once: splash comfyui "
            "--folder PATH"
        )
    diagnostics.print_line(missing)
    diagnostics.flush_console(diagnostics.LAST_LINES_SECONDS)
    with contextlib.suppress(EOFError):
        while place := input("Its folder, if you have one: "):
            # A terminal escapes the path of what is dragged into it.
            if comfyui := _at(" ".join(_words(place)), known):
                return comfyui
            print(f"No ComfyUI is in {place}")
    raise ComfyUIError("no folder was named")


def choose(folder=None, python=None):
    """The ComfyUI to open: that in the folder the user names, the one opened last, or
    the one that started last; with the Python the user names, now or when it was
    opened before."""
    record = paths.DATA / "comfyui.json"
    last, known = _json(record, dict), installations()
    away = None  # the folder of the one opened last, if it is not there now
    if folder:
        if not (comfyui := _at(folder, known)):
            raise NotFound(f"no ComfyUI is in {folder}, which has no main.py of it")
    elif not (comfyui := last.get("folder") and _at(last["folder"], known)):
        if away := last.get("folder"):
            diagnostics.print_line(
                f"The ComfyUI opened last, in {away}, is not there now. Once it is, it "
                "opens again"
            )
        if known:
            comfyui = known[0]
        else:
            comfyui, away = _ask(known), None
        if others := ", ".join(str(each.folder) for each in known[1:]):
            diagnostics.print_line(
                "Of several ComfyUIs this is the one used last. For another, name its "
                f"folder with --folder: {others}"
            )
    if python:
        python = os.path.abspath(Path(python).expanduser())
        if not _runs(python):
            raise ComfyUIError(f"{python} is no Python")
    elif last.get("folder") == str(comfyui.folder) and (python := last.get("python")):
        if not _runs(python):
            diagnostics.print_line(
                f"{python}, named before with --python, is not there any more"
            )
            python = None
    if python:
        comfyui = replace(comfyui, python=python)
    if not away:
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"folder": str(comfyui.folder), "python": python}))
    _check(comfyui)
    return comfyui


def _runs(program):
    return os.access(program, os.X_OK) and not os.path.isdir(program)


def _check(comfyui):
    """Refuse one that cannot run, or not with the plugin."""
    if not comfyui.python:
        raise ComfyUIError(
            f"the ComfyUI in {comfyui.folder} has no Python environment there (.venv or "
            "venv). Name the Python it runs with once: splash comfyui --python PATH"
        )
    version = comfyui.version
    if not version or _numbers(version) < _numbers(OLDEST):
        # The first ones did not say which they are.
        raise ComfyUIError(
            f"the ComfyUI in {comfyui.folder} is {version or 'an old one'}, and "
            f"Splash's nodes need {OLDEST} or later. Update it first, or name another "
            "with --folder"
        )
    if comfyui.running:
        raise ComfyUIError(
            f"ComfyUI's app runs this ComfyUI already, at {url(comfyui.running)}. Stop "
            "it there first"
        )


def _numbers(version):
    return [int(part) for part in version.split(".") if part]


def write_paths(file, folders):
    """What ComfyUI's --extra-model-paths-config reads, in the part of YAML that is
    JSON. A user's own nodes and models go before Splash's: ComfyUI's manager installs
    into the first folder of each kind."""
    listed = {"custom_nodes": {str(NODES)}, **folders}
    listed = {kind: "\n".join(sorted(found)) for kind, found in listed.items()}
    file.write_text(json.dumps({"splash": listed}, ensure_ascii=False, indent=2))


# The workflow of each model (--model). Those in 16-bit weights have none, as a workflow
# names its files.
WORKFLOWS = {
    "Comfy-Org/MiniMax-H3": "MiniMax-H3-Video",
    "Comfy-Org/MiniMax-H3:Ref2VA": "MiniMax-H3-Video-from-Pictures",
    "Comfy-Org/MiniMax-H3-Image": "MiniMax-H3-Image",
    "Comfy-Org/Qwen-Image-2.1:Turbo": "Qwen-Image-2.1-Turbo",
    "Comfy-Org/Z-Image-Turbo": "Z-Image-Turbo",
    "ideogram-ai/Ideogram-4.6-dev-Comfy": "Ideogram-4.6",
}


def presets():
    """The names of Splash's workflows."""
    return sorted(path.stem for path in PLUGIN.glob("example_workflows/*.json"))


def url(address, preset=None):
    host, port = address
    # As ComfyUI's page opens a workflow of a plugin's.
    query = f"/?template={preset}&source={PLUGIN.name}" if preset else ""
    return f"http://{f'[{host}]' if ':' in host else host}:{port}{query}"


def _answers(address):
    """What listens there: None for nothing, else whether it is a ComfyUI."""
    program = http.client.HTTPConnection(*address, timeout=2)
    with contextlib.closing(program):
        try:
            program.connect()
        except OSError:
            return None
        try:
            program.request("GET", "/system_stats")
            answer = json.loads(program.getresponse().read())
            return "comfyui_version" in answer["system"]
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            return False


def _named(arguments):
    """The host at which a ComfyUI with these arguments answers this Mac, and the port that
    they name, or None."""
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    probe.add_argument("--port", type=int)
    probe.add_argument("--listen", nargs="?", const="0.0.0.0", default=HOST)
    named = probe.parse_known_args(arguments)[0]
    host = named.listen.split(",")[0].strip()
    # Those that stand for all of a Mac's addresses.
    return {"0.0.0.0": HOST, "::": "::1"}.get(host, host), named.port


def free_address(arguments):
    """The host at which ComfyUI's arguments have it answer, and the port that they name,
    or the first free one from its own on."""
    host, named = _named(arguments)

    def taken(port):
        found = _answers((host, port))
        if found:
            raise ComfyUIError(
                f"another ComfyUI runs at {url((host, port))} already. Quit it first, or "
                "open a second one with --port"
            )
        return found is not None

    return host, loopback.free_port(named, PORT, taken)


def show(owner, folder=None, preset=None):
    """Open the page of the ComfyUI that Splash runs already once more. owner: what the
    launcher says of it (launcher.open_comfyui), which is nothing until it starts."""
    if not owner or not _answers(address := owner["address"]):
        raise ComfyUIError("Splash is opening ComfyUI already, in another terminal")
    if folder and _at(folder, []) != _at(owner["folder"], []):
        raise ComfyUIError(
            f"Splash runs the ComfyUI in {owner['folder']} already, at {url(address)}. End "
            "it with Ctrl+C in its terminal first"
        )
    diagnostics.print_line(f"ComfyUI is open already, at {url(address)}")
    webbrowser.open(url(address, preset))


def command(comfyui, address, paths_file, log, arguments, *, preset=None):
    """The argv ComfyUI runs with, and what its environment has for the plugin."""
    argv = [str(comfyui.python), str(comfyui.folder / "main.py"), *comfyui.arguments]
    argv += ["--extra-model-paths-config", str(paths_file)]
    # What it says goes into a file, and warnings alone to the terminal, beside the
    # plugin's own lines, unless its user asks for more.
    argv += ["--verbose", "WARNING", "--verbose", "INFO", str(log)]
    argv += ["--port", str(address[1]), "--auto-launch", *arguments]
    environment = {"SPLASH_ENGINE": str(paths.BINARY), "SPLASH_PLUGIN": str(PLUGIN)}
    if preset:
        # What Python's webbrowser opens a page with: "%s" is ComfyUI's address.
        page = url(address, preset).removeprefix(url(address))
        environment["BROWSER"] = f"/usr/bin/open %s{page}"
    return argv, environment

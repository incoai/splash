#!/usr/bin/env python3
"""Serve in the foreground, make videos and pictures, by a command or on a page, connect
an installed agent to the local server, or open ComfyUI with Splash in it."""

import argparse
import contextlib
import errno
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import urllib.request
import webbrowser
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Run as a script by the PATH wrappers and ./splash: import siblings as
    # the install package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "install"

# The options, the record and the console serve shares with the server, in
# modules of the standard library alone: the launcher runs before .venv exists.
# generate's are too, but imported where they are used: most commands need none
# of them, and their import would lengthen every start by half.
from server import (
    diagnostics,
    loopback,
    serve_options,
    serve_record,
    unix_socket,
)

from . import clients, comfyui, paths
from . import models as model_artifacts

ROOT = paths.ROOT
RUNTIME_DIR = paths.RUNTIME
# Either stops `splash serve` wherever it is. The programs with handlers of
# their own, the installer it runs and the server it executes, start with
# them blocked, not ignored, until those handlers are in place, so one sent
# meanwhile waits for its handler instead of being lost or ending the
# program in a traceback. make and the device check run with them unblocked.
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)
# Seconds a held program has to end after the launcher passes it a stop, as
# an installer removing its scratch folder does (within 0.1 s here), before
# it is killed.
HELD_STOP_SECONDS = 2
# The first port that `splash create` tries.
CREATE_PORT = 8100


class LauncherError(RuntimeError):
    """A refusal of the launcher's, of a serve_record kind. said: whether the
    program that failed printed it already, so the launcher records it
    without printing it again. subject: what the launcher could not do, as
    "cannot prepare PATH", which the printed line puts before the message
    and the record leaves to the app."""

    def __init__(
        self, message, kind=serve_record.INTERNAL, *, said=False, subject=None
    ):
        super().__init__(message)
        self.kind = kind
        self.said = said
        self.subject = subject


class ArgumentRefusal(SystemExit):
    """A command line the launcher refuses, with argparse's status 2."""

    def __init__(self, message):
        super().__init__(2)
        self.message = message


class _Parser(argparse.ArgumentParser):
    """An argument parser whose refusal carries its message (ArgumentRefusal),
    which serve records."""

    def error(self, message):
        try:
            super().error(message)
        except SystemExit:
            raise ArgumentRefusal(message) from None


def _run_held(command, *, relay=None, **options):
    """Run a program that unblocks the stop signals itself, holding them from
    its spawn. One the launcher takes meanwhile is passed to the program as
    SIGTERM, which has HELD_STOP_SECONDS to end, removing what it made, then
    is killed. With `relay`, each line of its output goes there as it
    comes."""
    signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
    if relay is not None:
        options |= {"stdout": subprocess.PIPE, "text": True, "errors": "replace"}
    try:
        with subprocess.Popen(command, **options) as program:
            try:
                signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)
                for line in program.stdout if relay is not None else ():
                    relay(line)
                return program.wait()
            except BaseException:
                program.terminate()
                try:
                    program.wait(HELD_STOP_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
                finally:
                    # Nothing for a program that has ended.
                    program.kill()
                raise
    finally:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)


def _flush_console():
    """Wait, LAST_LINES_SECONDS at most, for the launcher's lines to be
    written before an exec, which drops those its console (diagnostics) still
    holds."""
    diagnostics.flush_console(diagnostics.LAST_LINES_SECONDS)


# The --host values under which a server listens at loopback.base_url's
# address: the default, its name, and every IPv4 address.
_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "0.0.0.0")


def _request_json(path, timeout=2, *, port=serve_options.DEFAULT_PORT):
    """The server's answer, or None where none is ready to give one."""
    try:
        return loopback.request_json(port, path, timeout=timeout)
    except loopback.Refusal as refusal:
        if refusal.status == 401:
            raise LauncherError(str(refusal)) from None
        return None


def _offline_pip():
    """Allow installed packages and local wheel directories only. --no-index
    alone still follows find-links URLs and additional requirements from
    the environment or pip configuration files."""
    links = []
    for value in os.environ.get("PIP_FIND_LINKS", "").split():
        if value.startswith("file:///"):
            value = urllib.request.url2pathname(value[7:])
        elif "://" in value:
            continue
        path = ROOT / value
        if path.is_dir():
            links.append(path.resolve().as_uri())
    for key in list(os.environ):
        if key.startswith("PIP_"):
            del os.environ[key]
    os.environ["PIP_CONFIG_FILE"] = os.devnull
    os.environ["PIP_NO_INDEX"] = "1"
    # The checkout pins every dependency and checks them with pip check.
    # Do not follow direct URLs in a wheel's dependency metadata.
    os.environ["PIP_NO_DEPS"] = "1"
    if links:
        os.environ["PIP_FIND_LINKS"] = " ".join(links)


def _ensure_runtime():
    """Build Splash, in a checkout, and check that it runs on this Mac. What
    is said meanwhile goes to stderr: a command's stdout may be its result."""
    if not paths.PACKAGED:
        # Serialize builds across ports; make keeps the lock if the launcher exits.
        with (RUNTIME_DIR / "build.lock").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                diagnostics.print_line(
                    "Another Splash build is running; waiting...", error=True
                )
                fcntl.flock(lock, fcntl.LOCK_EX)
            # Each its own make, so that a failure of the environment's alone,
            # not a Mac without Xcode's Metal tools, says how --offline
            # installs what it lacks.
            for command in (
                ["make", "platform-check"],
                ["make", "install-environment"],
                ["make", "-j4", "all"],
            ):
                if subprocess.run(
                    command, cwd=ROOT, pass_fds=(lock.fileno(),), stdout=2
                ).returncode:
                    if command[1] == "install-environment" and os.environ.get(
                        "PIP_NO_INDEX"
                    ):
                        # pip said which package it found no index for.
                        raise LauncherError(
                            "source build failed: under --offline the "
                            "environment installs no package it lacks; start "
                            "it once without --offline"
                        )
                    raise LauncherError("source build failed")
    # The engine refuses an unsupported Mac only once the model is prepared;
    # its own check refuses it before tens of GB are downloaded.
    try:
        model_artifacts.run_engine(["device-check"], "device check")
    except model_artifacts.ModelError as error:
        raise LauncherError(str(error), serve_record.DEVICE) from None


def _ensure_installed(selection):
    _ensure_runtime()
    command = [
        str(paths.PYTHON),
        str(ROOT / "install/models.py"),
        "--models",
        str(selection.models_root),
        "--model",
        selection.model,
        "prepare",
    ]
    for flag, value in (
        ("--revision", selection.revision),
        ("--draft-model", selection.draft_model),
        ("--draft-revision", selection.draft_revision),
    ):
        if value is not None:
            command[-1:-1] = [flag, value]
    if selection.language_only:
        command.insert(-1, "--language-only")
    # Its messages go on to the terminal; its failure, an error event
    # (install/models.py main), is what the launcher records. The installer
    # prints that failure on stderr itself, so only one it ended without is
    # the launcher's to say.
    failure = None

    def relay(line):
        nonlocal failure
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        if isinstance(event, dict) and event.get("event") == "error":
            failure = event["message"]
        else:
            diagnostics.print_line(line.removesuffix("\n"))

    if _run_held(command, cwd=ROOT, relay=relay):
        if failure is None:
            raise LauncherError(
                "model download or verification failed", serve_record.INSTALL
            )
        raise LauncherError(failure, serve_record.INSTALL, said=True)


def _prepare_local_model(args, locks, *, installed=None):
    # Preparation needs Splash's dependencies, which the launcher's Python
    # need not have. The helper prints only the public interface's result,
    # or its refusal as a serve record failure; progress goes to the
    # terminal on stderr.
    command = [
        str(paths.PYTHON),
        "-P",
        "-m",
        "install.local",
        "--models",
        str(paths.MODELS),
    ]
    draft = args.draft_model
    pass_fds = ()
    if installed is not None:
        receiver, sender = socket.socketpair()
        locks.enter_context(receiver)
        locks.enter_context(sender)
        pass_fds = (sender.fileno(),)
        command += ["--installed", args.model, "--handoff", str(sender.fileno())]
        # A Hub draft, if requested, is already part of this selection.
        if not model_artifacts.local_draft(draft):
            draft = None
    for flag, value in (
        ("--draft-model", draft),
        ("--mmproj", args.mmproj),
        ("--lora", args.lora),
    ):
        if value is not None:
            command = [*command, flag, value]
    if args.language_only:
        command = [*command, "--language-only"]
    command += ["--", str(installed or args.model_dir)]
    with tempfile.TemporaryFile(mode="w+") as result:
        failed = _run_held(
            command,
            cwd=ROOT,
            stdout=result,
            pass_fds=pass_fds,
            env=dict(os.environ, PYTHONPATH=str(ROOT)),
        )
        result.seek(0)
        output = result.read().strip()
    if failed:
        # Its refusal; a helper that crashed printed none.
        try:
            refusal = json.loads(output)
            message, kind = refusal["message"], refusal["kind"]
        except (ValueError, TypeError, KeyError):
            raise LauncherError("local model preparation failed") from None
        raise LauncherError(
            message, kind, subject=f"cannot prepare {args.model_dir or args.model}"
        )
    prepared = Path(output)
    if not prepared.is_absolute():
        raise LauncherError("local model preparation returned no absolute directory")
    if installed is not None:
        # The helper sent a shared lock on model.json while the installation
        # lock still protected the selection. The socket owns it until we
        # receive it. Keep it across exec, like the serving and port locks.
        sender.close()
        _, descriptors, _, _ = socket.recv_fds(receiver, 1, 1)
        if not descriptors:
            raise LauncherError("model preparation returned no assembly lock")
        (descriptor,) = descriptors
        locks.callback(os.close, descriptor)
        os.set_inheritable(descriptor, True)
    return prepared


def _printable(value):
    """Whether `value` is a string a line can show as it is."""
    return isinstance(value, str) and value != "" and value.isprintable()


def _serve_lock_owner(lock):
    """The process holding a port's lock, by the names a refusal words
    (_words): its PID, model and port, as serve wrote them in the lock, with
    its --host where the lock names one and the phase its serve record says
    where the record is that PID's; none for a lock without the first
    three."""
    try:
        lock.seek(0)
        owner = json.load(lock)
    except (OSError, UnicodeError, ValueError):
        return {}
    if not isinstance(owner, dict):
        return {}
    pid, model, port = owner.get("pid"), owner.get("model"), owner.get("port")
    if (
        type(pid) is not int
        or pid <= 0
        or not _printable(model)
        or type(port) is not int
        or not 1 <= port <= 65535
    ):
        return {}
    names = {"PID": pid, "model": model, "port": port}
    if _printable(host := owner.get("host")):
        names["host"] = host
    try:
        record = json.loads(_serve_record(port).read_bytes())
    except (OSError, ValueError):
        record = None
    if isinstance(record, dict) and record.get("pid") == pid:
        if _printable(phase := record.get("phase")):
            names["phase"] = phase
    return names


def _words(owner):
    """A lock's owner (_serve_lock_owner) in a refusal's words, after
    "serving"; nothing for a lock that names none."""
    if not owner:
        return ""
    return f" ({', '.join(f'{name} {value}' for name, value in owner.items())})"


def _port_holder(port):
    """The process holding `port`'s lock, as _serve_lock_owner names it, or
    None while none holds it: the lock taken shared without waiting, which
    only a holder refuses, as the app probes it."""
    try:
        lock = _serve_lock(port).open()
    except OSError:
        return None
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return _serve_lock_owner(lock)
    return None


def _check_port(host, port):
    """Raise OSError if another process owns host:port. The probe binds with
    SO_REUSEADDR, as the HTTP listener does, so closed connections in
    TIME_WAIT do not block a restart; a live listener at the address still
    refuses the bind. The option also lets the bind succeed beside another
    process's listener at a wider or narrower address of the port (0.0.0.0
    or a dual-stack :: beside 127.0.0.1, or the reverse), and the two would
    then split the address's connections, so a listener that accepts one
    there owns the port too. A UNIX socket's path is claimed and bound as the
    HTTP listener claims and binds it, and given up again."""
    if (path := unix_socket.path(host)) is not None:
        with (
            contextlib.closing(unix_socket.Claim(path)) as claim,
            socket.socket(socket.AF_UNIX) as probe,
        ):
            claim.bind(probe)
        return
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((host, port))
        address = probe.getsockname()[0]
    # A wildcard address is tried on loopback, where the launcher's clients
    # connect.
    if address == "0.0.0.0":
        address = "127.0.0.1"
    with socket.socket() as client:
        client.settimeout(1)
        if client.connect_ex((address, port)) == 0:
            raise OSError(errno.EADDRINUSE, os.strerror(errno.EADDRINUSE))


def _installed_base(model, **options):
    """Find the installed Hub selection for an offline component override."""
    link = model_artifacts.selection_link(paths.MODELS, model, **options)
    if model_artifacts.installation_kind(link) == model_artifacts.ASSEMBLY:
        return link
    if link.parent != paths.MODELS / ".selections" or link.is_symlink():
        return None

    # Options put the model's original spelling in the selection hash. On
    # a miss, try that spelling with every other option kept exactly as given.
    from . import assembly

    found = None
    for other in link.parent.glob("*"):
        if not model_artifacts.is_hex_digest(other.name, 64) or not other.is_symlink():
            continue
        record = assembly.recorded(other)
        if not record or not assembly.matches_hub_model(record, model):
            continue
        if other != model_artifacts.selection_link(
            paths.MODELS, record["model"], **options
        ):
            continue
        if found is not None:
            raise LauncherError(
                f"multiple installations match {model}, use the exact model ID",
                serve_record.MODEL,
            )
        found = other
    return found


def _prepare_start(args, locks):
    """The model directory to serve, once the port is free and the model
    prepared."""
    # Fail before downloads/builds if another service owns the selected port.
    # The HTTP server also binds before loading weights, closing the race.
    try:
        _check_port(args.host, args.port)
    except OSError as error:
        # A UNIX socket has no port: --host names all of where it listens.
        address = (
            args.host
            if unix_socket.path(args.host) is not None
            else f"{args.host}:{args.port}"
        )
        raise LauncherError(
            f"cannot bind {address}: {error}", serve_record.PORT
        ) from None
    if args.model_dir is not None:
        _ensure_runtime()
        return _prepare_local_model(args, locks)
    selection = model_artifacts.Selection.of(
        paths.MODELS,
        args.model,
        revision=args.revision,
        language_only=args.language_only,
        draft_model=args.draft_model,
        draft_revision=args.draft_revision,
    )
    local_draft = model_artifacts.local_draft(args.draft_model)
    offline = args.offline or os.environ.get("HF_HUB_OFFLINE", "").upper() in {
        "1",
        "ON",
        "YES",
        "TRUE",
    }
    if offline and (local_draft or args.lora):
        # Reuse the installed target even if the Hub cache's branch moved,
        # or its default draft is no longer available for download. A full
        # installation may also serve text only, never the reverse.
        for text_only in [True, False] if args.language_only else [False]:
            base = _installed_base(
                args.model,
                revision=args.revision,
                language_only=text_only,
                draft_model=None if local_draft else args.draft_model,
                draft_revision=args.draft_revision,
            )
            if base is not None:
                _ensure_runtime()
                return _prepare_local_model(args, locks, installed=base)
    _ensure_installed(selection)
    if args.lora:
        return _prepare_local_model(args, locks, installed=selection.link)
    return selection.link


def _server(args, model_dir, record):
    """The server's command line and environment."""
    # The server package of this installation, from any working directory:
    # -P keeps the directory, which may hold a package of the same name, off
    # sys.path, and PYTHONPATH names the root. The server holds the assembly
    # the selection link names when it starts, and serves from it until it
    # exits, however an installation advances the link meanwhile.
    command = [
        str(paths.PYTHON),
        "-u",
        "-P",
        "-m",
        "server.server",
        str(model_dir),
        "--model",
        args.model,
        "--binary",
        str(paths.BINARY),
        "--port",
        str(args.port),
        "--serve-record",
        str(record),
        *serve_options.serve_argv(args),
    ]
    environment = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        TRANSFORMERS_VERBOSITY="error",
        PYTHONPATH=str(ROOT),
        **serve_options.serve_environment(args),
    )
    return command, environment


def _serve_lock(port):
    return RUNTIME_DIR / f"serve-{port}.lock"


def _serve_record(port):
    """Beside the port's lock, which cannot be replaced atomically without
    breaking its flock: the app follows a start there. It is the lock
    holder's to write."""
    return RUNTIME_DIR / f"serve-{port}.json"


def _record_refusal(port, failure):
    """Record a start refused before it held the port's lock, under that lock.
    A lock this process cannot take leaves the record as it is: one another
    process holds, whose record it is, or one that cannot be created. The
    refusal printed is the answer."""
    with contextlib.ExitStack() as held:
        try:
            RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
            lock = held.enter_context(_serve_lock(port).open("a+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        serve_record.failed(_serve_record(port), failure)


def _begin():
    """What a command does before it starts another program."""
    # Started in the background from a non-interactive shell, the launcher
    # inherits SIGINT as ignored; take both stop signals from the start, as
    # the installer takes them.
    model_artifacts.take_stop_signals()
    if sys.dont_write_bytecode:
        # A child inherits the environment, not -B: every Python program
        # they start writes no bytecode either (the server's PDF workers,
        # started with no environment, have -B of their own), so a runtime
        # inside a signed app gains no bytecode beside what it ships, which
        # would break its signature.
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if paths.PACKAGED:
        # The bundled Python, unlike a checkout's .venv, reads the user's
        # site-packages ahead of its own, where a package of another version
        # would stand in for the one install/requirements.txt pins. The
        # commands run the launcher with -s (the app with -I), which a child
        # does not inherit. Set here rather than exported by them, the
        # variable reaches the installer and the server but not the agents
        # the launcher starts, nor their Python tools.
        os.environ["PYTHONNOUSERSITE"] = "1"
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)


def _share_installation(lock):
    """Hold Splash's files as they are, across exec, by a shared lock on the
    file every server holds: an upgrade requires exclusive access."""
    try:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        raise LauncherError(
            "Splash is being upgraded; wait for the upgrade to finish",
            serve_record.UPGRADE,
        ) from None
    os.set_inheritable(lock.fileno(), True)


def _become(command, environment):
    """Run the program command names in this process's place. The exec resets
    the handlers of the stop signals; the program unblocks them once its own
    are in place, past its imports."""
    _flush_console()
    signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
    os.execve(command[0], command, environment)


def serve(args):
    _begin()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        if not paths.PACKAGED:
            _offline_pip()
    # Keep both locks across exec until the foreground server exits.
    record = _serve_record(args.port)
    with (
        _serve_lock(args.port).open("a+") as lock,
        (RUNTIME_DIR / "serve.lock").open("a+") as installation,
        contextlib.ExitStack() as locks,
    ):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # The port names the lock whatever --host listens on, a UNIX
            # socket too: a second server takes another.
            raise LauncherError(
                f"Splash is already serving{_words(_serve_lock_owner(lock))}; "
                "stop it with Ctrl+C first, or serve on another --port"
            ) from None
        lock.seek(0)
        lock.truncate()
        # With where it listens, which an agent command that finds no server
        # at 127.0.0.1:PORT names (coding_client).
        json.dump(
            {
                "pid": os.getpid(),
                "model": args.model,
                "port": args.port,
                "host": args.host,
            },
            lock,
        )
        lock.flush()
        # The record is the lock holder's: from here on a start that fails
        # says why in it, as the server, which keeps this pid, does too. A
        # start that cannot record it began fails here, before any model work
        # (serve_record).
        serve_record.starting(record)
        try:
            _share_installation(installation)
            command, environment = _server(args, _prepare_start(args, locks), record)
            os.set_inheritable(lock.fileno(), True)
            _become(command, environment)
        except LauncherError as error:
            serve_record.failed(record, serve_record.failure(error.kind, str(error)))
            raise
        except OSError as error:
            serve_record.failed(
                record, serve_record.failure(serve_record.INTERNAL, str(error))
            )
            raise


def generate_output(args):
    """Run server/generate.py, which installs the model too."""
    _begin()
    with (RUNTIME_DIR / "serve.lock").open("a+") as installation:
        _share_installation(installation)
        _ensure_runtime()
        command = [str(paths.PYTHON), "-u", "-P", "-m", "server.generate"]
        _become([*command, *args.argv], dict(os.environ, PYTHONPATH=str(ROOT)))


def compute_steps(args):
    """Become the engine's command for another program, whose messages it reads
    (docs/steps.md). It needs nothing of Python's."""
    _begin()
    with (RUNTIME_DIR / "serve.lock").open("a+") as installation:
        _share_installation(installation)
        os.execv(paths.BINARY, [str(paths.BINARY), "steps"])


@contextlib.contextmanager
def _only_one(name):
    """The start of a page that Splash serves once at a time, until the program that takes
    this process's place ends: gives a function that writes down where the page is, and
    None. Or None, and what the one that runs already wrote, which is nothing until its
    page is up."""
    with (
        (RUNTIME_DIR / f"{name}.lock").open("a+") as lock,
        (RUNTIME_DIR / "serve.lock").open("a+") as installation,
    ):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.seek(0)
            yield None, json.loads(lock.read() or "{}")
            return
        # Of the one before.
        lock.truncate(0)
        _share_installation(installation)

        def write(**page):
            json.dump(page, lock)
            lock.flush()
            os.set_inheritable(lock.fileno(), True)

        yield write, None


def open_comfyui(args):
    """Become the user's ComfyUI with Splash in it (comfyui.py)."""
    # As it is in the user's shell, without what Splash's own programs get (_begin).
    environment = dict(os.environ)
    if paths.PACKAGED:
        # The splash command's, for the same programs. The plugin's folder keeps
        # ComfyUI's Python from writing bytecode there (package.py).
        environment.pop("PYTHONDONTWRITEBYTECODE", None)
    _begin()
    preset = args.preset or comfyui.WORKFLOWS.get(args.model)
    with _only_one("comfyui") as (write, running):
        if running is not None:
            comfyui.show(running, args.folder, preset)
            return 0
        found = comfyui.choose(args.folder, args.python)
        own = ["--port", str(args.port)] if args.port else []
        address = comfyui.free_address([*found.arguments, *own, *args.client_args])
        _ensure_runtime()
        installed = _comfyui_models()
        listed = RUNTIME_DIR / "comfyui.yaml"
        comfyui.write_paths(listed, installed["folders"])
        log = RUNTIME_DIR / "comfyui.log"
        log.unlink(missing_ok=True)
        command, added = comfyui.command(
            found, address, listed, log, args.client_args, preset=preset
        )
        added["SPLASH_STOCK_LOADERS"] = "0" if args.splash_nodes_only else "1"
        write(address=address, folder=str(found.folder))
        for line in (
            f"{_version()} in {paths.ROOT}",
            f"ComfyUI {found.version or ''} in {found.folder}",
            f"Models of Splash's in its lists: {', '.join(installed['models'])}"
            if installed["models"]
            else "Splash has no model for images or videos yet: its workflows, under "
            f"{comfyui.PLUGIN.name} in ComfyUI's templates, offer to download theirs",
            "Load Diffusion Model, Load CLIP and Load VAE leave these models to Splash"
            if not args.splash_nodes_only
            else "Splash computes what its own nodes load",
            f"ComfyUI's log is {log}",
            f"{comfyui.url(address)} opens in your browser in a few seconds; Ctrl+C ends it",
        ):
            diagnostics.print_line(line)
        _flush_console()
        os.chdir(found.directory)
        os.execve(command[0], command, environment | added)


def _comfyui_models():
    """What comfyui_models.py says of those installed here. It needs Splash's
    dependencies, which the launcher's Python need not have."""
    script = ROOT / "install/comfyui_models.py"
    command = [str(paths.PYTHON), "-P", str(script)]
    said = []
    if _run_held(
        [*command, "--models", str(paths.MODELS), "folders"],
        cwd=ROOT,
        relay=said.append,
    ):
        raise LauncherError("cannot list Splash's models for ComfyUI", said=bool(said))
    return json.loads(said[-1])


def open_create(args):
    """Become the server of the page that makes images and videos (server/create.py)."""
    _begin()
    with _only_one("create") as (write, running):
        if running is not None:
            _show_create(running.get("port"), args)
            return 0
        port = loopback.free_port(args.port, CREATE_PORT, _taken)
        _ensure_runtime()
        write(port=port)
        diagnostics.print_line(f"{_version()} in {paths.ROOT}")
        command = [str(paths.PYTHON), "-u", "-P", "-m", "server.create"]
        command.append(f"--port={port}")
        if args.model:
            command.append(f"--model={args.model}")
        if args.no_browser:
            command.append("--no-browser")
        _become(command, dict(os.environ, PYTHONPATH=str(ROOT)))


def _show_create(port, args):
    """Open the page that another `splash create` serves, once it is up at a port."""
    if port is None or _request_json("/v1/models", port=port) is None:
        raise LauncherError("Splash is opening this page already, in another terminal")
    diagnostics.print_line(f"The page is open already, at {loopback.base_url(port)}")
    if not args.no_browser:
        webbrowser.open(loopback.page_url(port, args.model))


def _taken(port):
    try:
        _check_port("127.0.0.1", port)
    except OSError:
        return True
    return False


def _renders_later_system(port):
    """Whether every chat template of the server renders a later system
    message in place; a server that does not say renders none."""
    status = _request_json("/status", port=port)
    template = status.get("chat_template") if isinstance(status, dict) else None
    outcome = template.get("later_system") if isinstance(template, dict) else None
    outcomes = list(outcome.values()) if isinstance(outcome, dict) else [outcome]
    return all(outcome in ("native", "patched") for outcome in outcomes)


def coding_client(args):
    path = clients.find_executable(args.command)
    listing = _request_json("/v1/models", port=args.port)
    if listing is None:
        holder = _port_holder(args.port)
        if holder is None:
            message = (
                f"No ready Splash server at {loopback.base_url(args.port)}. "
                "Run 'splash serve --model <HF_REPO_ID>' in another terminal first."
            )
        elif holder.get("phase") == "ready" and (
            "host" not in holder or holder["host"] in _LOOPBACK_HOSTS
        ):
            # Its record says ready, and it listens where the agent commands
            # ask, or may: a lock that names no address, as 1.6.1's do not,
            # says nothing of where. So only that it did not answer is known:
            # a server that stops closes its listener first and holds the
            # port, its record still ready, until its engine has stopped.
            message = (
                f"Splash is serving{_words(holder)} but does not answer at "
                f"{loopback.base_url(args.port)}: it may be stopping"
                + ("." if "host" in holder else ", or listen on another address.")
            )
        else:
            # The server holding the port listens elsewhere, on another
            # address or a UNIX socket, or is not ready yet; a second one
            # would be refused the port.
            message = (
                f"No ready Splash server at {loopback.base_url(args.port)}, but Splash "
                f"is serving{_words(holder)}. Agent commands connect over TCP "
                "on loopback to a server that is ready."
            )
        # OpenCode and Hermes have a --port of their own, which goes after --.
        if args.explicit_port:
            message += (
                f" If --port was meant for {args.command} itself, put it after --."
            )
        raise LauncherError(message)
    models = listing.get("data", []) if isinstance(listing, dict) else []
    if (
        not isinstance(models, list)
        or not models
        or not isinstance(models[0], dict)
        or models[0].get("owned_by") != "splash"
        or type(models[0].get("context_length")) is not int
        or models[0]["context_length"] <= 0
    ):
        raise LauncherError("Could not identify the local Splash server")
    # The first entry is the name responses report.
    model, context = models[0].get("id"), models[0]["context_length"]
    # Only opencode needs its major version: the launch defaults changed
    # between its first and second major releases. A failed probe adds nothing.
    client_version = (
        clients.probe_major_version(path) if args.command == "opencode" else None
    )
    command, environment = clients.command(
        args.command,
        path,
        loopback.base_url(args.port),
        model,
        context,
        input_modalities=models[0].get("input_modalities"),
        client_args=args.client_args,
        client_version=client_version,
        later_system=args.command == "pi" and _renders_later_system(args.port),
        reasoning=models[0].get("reasoning"),
    )
    diagnostics.print_line(
        f"Starting {args.command}: {model} · {context:,} context tokens"
    )
    if args.command == "claude":
        diagnostics.print_line(
            "Claude hosted WebSearch is unavailable. "
            "WebFetch, local tools and MCP are unchanged."
        )
    elif args.command == "codex":
        diagnostics.print_line(
            "Codex hosted WebSearch is disabled: Splash does not provide "
            "OpenAI's search service. Local tools and MCP are unchanged."
        )
    _flush_console()
    os.execvpe(path, command, environment)


def _version():
    if not paths.PACKAGED:
        return "Splash (source checkout)"
    return "Splash " + str(
        json.loads((paths.ROOT / "release.json").read_text())["version"]
    )


def _local_path(value):
    # Absolute, its parent resolved, as the local helper takes it and as a
    # refusal names it. The file's own name stays: resolving a GGUF's link
    # in a Hub snapshot would replace its .gguf name with a cache blob's
    # digest.
    path = Path(os.path.abspath(Path(value).expanduser()))
    return str(path.parent.resolve() / path.name)


def _made_by(model):
    """What a model of `splash generate` makes, as its help lists it."""
    if not model.video:
        return "images" + (", and edits of those given" if model.references else "")
    source = "references" if model.references else "a prompt"
    return f"videos with sound of {source}"


def _add_generation(parser):
    """The arguments of `splash generate`, and the end of its help."""
    from server import generate

    from . import generation_models

    parser.epilog = (
        "Models:\n"
        + "".join(
            f"  {m.name:30}  {_made_by(m)}\n"
            for m in generation_models.MODELS
            if m.quantized
        )
        + "\nThe same in 16-bit weights, a larger download:\n"
        + "".join(f"  {m.name}\n" for m in generation_models.MODELS if not m.quantized)
        + "\nExamples:\n"
        "  splash generate 'waves at dusk' --output waves.mp4\n"
        "  splash generate 'a red fox' --model Comfy-Org/MiniMax-H3-Image\n"
        "  splash generate '<Picture 1> trots through snow' --reference fox.png\n"
        "  splash generate 'waves at dusk' --rewrite  # with splash serve running\n\n"
        "A prompt that starts with a dash goes after --."
    )
    generate.add_arguments(parser)


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    client_args = []
    is_client = bool(argv and argv[0] in clients.INSTALL_URLS)
    if argv[:1] in (["serve"], ["comfyui"]) and "--" in argv:
        boundary = argv.index("--")
        argv, client_args = argv[:boundary], argv[boundary + 1 :]
    parser = _Parser(
        prog="splash",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Quick start:\n"
            "  splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M\n"
            "  splash opencode  # in another terminal, after Ready\n"
            "  splash generate 'waves at dusk'  # a video, without a server\n"
            "  splash create  # images and videos on a page in your browser\n"
            "  splash comfyui  # your ComfyUI, with Splash's models and nodes\n\n"
            "Use splash serve --help for server settings. An agent command takes\n"
            "--port PORT for a server on another port and passes every other\n"
            "argument, including --help, to the installed agent. To pass the\n"
            "agent's own --port, start its arguments with --:\n"
            "  splash opencode --port 8001 -- --port 4096"
        ),
    )
    parser.add_argument("--version", action="version", version=_version())
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser(
        "serve",
        help="run the local server; Ctrl+C stops it",
        description="Load an upstream or local model with its DFlash2 draft, and serve in the foreground.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M\n"
            "  splash serve --model unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M --max-context 128K\n\n"
            "SIZE is bytes, or a number with K, M or G (1024-based), such as 28G.\n"
            "DURATION is seconds, or a number with s, m or h, such as 30m.\n\n"
            "After Ready, open http://127.0.0.1:PORT in a browser on this Mac, or\n"
            "connect an installed agent; both reach the server on loopback, which\n"
            "the default --host and 0.0.0.0 include. The startup summary and\n"
            "/status report the effective context limit; a client may impose a\n"
            "smaller one. Keep this terminal open; Ctrl+C stops serving."
        ),
        allow_abbrev=False,
    )
    # The launcher's own options join the shared options' groups: the model
    # options first, --port among the network options.
    groups = serve_options.option_groups(server)
    model = groups["model"]
    model.add_argument(
        "--model",
        type=serve_options.parse_model_id,
        required=True,
        metavar="OWNER/REPO[:VARIANT]",
        help="upstream Hugging Face model, with a GGUF variant after ':' (e.g. :UD-Q4_K_M); "
        "with --model-dir, the ID reported by the API",
    )
    model.add_argument(
        "--model-dir",
        type=_local_path,
        metavar="PATH",
        help="prepare a local GGUF file or GGUF/MLX model directory without Hub access",
    )
    model.add_argument(
        "--mmproj",
        type=_local_path,
        metavar="FILE",
        help="local GGUF vision projector (requires --model-dir)",
    )
    model.add_argument(
        "--lora",
        type=_local_path,
        metavar="DIR",
        help="local PEFT LoRA adapter directory for a Hub or local model, "
        "applied at runtime without changing its weights",
    )
    model.add_argument(
        "--revision",
        metavar="REVISION",
        help="model branch, tag or commit (default: the repository's default branch)",
    )
    model.add_argument(
        "--draft-model",
        type=model_artifacts.parse_draft_model,
        metavar="DRAFT",
        help="override the family's default DFlash2 draft with a repository or local "
        "directory containing compatible draft weights (a local directory with --model-dir)",
    )
    model.add_argument(
        "--draft-revision",
        metavar="REVISION",
        help="draft repository branch, tag or commit (default: its default branch)",
    )
    model.add_argument(
        "--language-only",
        action="store_true",
        help="skip vision preparation and loading; image and PDF input is refused",
    )
    model.add_argument(
        "--offline",
        action="store_true",
        help="start the installed model without contacting the Hugging Face Hub (as HF_HUB_OFFLINE=1)",
    )
    _add_port(
        groups["network"],
        f"HTTP port (default: SPLASH_PORT or {serve_options.DEFAULT_PORT})",
    )
    serve_options.add_serve_arguments(server, groups)
    generation = commands.add_parser(
        "generate",
        help="make a video with sound, or an image, of a prompt",
        description="Make a video with sound, or an image, of a prompt.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    if "generate" in argv:
        _add_generation(generation)
    create = commands.add_parser(
        "create",
        help="make images and videos on a page in your browser; Ctrl+C ends it",
        description="Make images and videos on a page in your browser, with the models "
        "that are\ninstalled. It needs no other server, and what it made goes with it: "
        "download\nwhat you want to keep.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    _add_port(create, f"its port (default: {CREATE_PORT}, or the next free one)")
    create.add_argument(
        "--model", metavar="ID", help="the model that the page begins with"
    )
    create.add_argument(
        "--no-browser",
        action="store_true",
        help="say where the page is, and open no browser",
    )
    commands.add_parser(
        "steps",
        help="compute a denoiser's steps for another program, such as ComfyUI",
        description="Compute a denoiser's steps, a text encoder's states and pixels for "
        "another program, such as ComfyUI, whose messages it reads until they end.",
        allow_abbrev=False,
    )
    _add_comfyui(commands)
    for name in clients.INSTALL_URLS:
        client = commands.add_parser(
            name,
            help=f"connect {name} to the running server",
            add_help=False,
            allow_abbrev=False,
        )
        _add_port(
            client,
            f"server port (default: SPLASH_PORT or {serve_options.DEFAULT_PORT})",
        )
    args, others = parser.parse_known_args(argv)
    if is_client:
        # Only --port belongs to Splash; preserve the agent's other arguments,
        # including --help, and stop interpreting options at its separator.
        client_args = others[1:] if others[:1] == ["--"] else others
    elif others:
        if args.command == "generate" and not others[0].startswith("-"):
            generation.error(
                f"{others[0]} is one argument too many: a prompt or a file's name "
                "with spaces goes in quotes, and each file takes an option of its "
                "own: --reference a.png --reference b.png"
            )
        theirs = "; ComfyUI's own go after --" if args.command == "comfyui" else ""
        parser.error("unrecognized arguments: " + " ".join(others) + theirs)
    if args.command == "generate":
        from server import generate

        # Not in check_arguments, by which an API's client would learn which files
        # there are; and not Path's own, which raises for a name as long as a prompt.
        if os.path.isfile(args.prompt):
            generation.error(
                f"the prompt is missing: {args.prompt} is a file, and each file takes "
                "an option of its own: --reference a.png --reference b.png"
            )
        generate.check_arguments(generation, args)
        args.argv = argv[1:]
        return args
    if args.command in ("create", "steps"):
        return args
    if args.command == "comfyui":
        args.client_args = client_args
        return args
    args.explicit_port = args.port is not None
    args.port = serve_options.chosen_port(parser, args.port)
    if args.command == "serve":
        from . import generation_models

        if args.model_dir is not None:
            for flag, value in (
                ("--revision", args.revision),
                ("--draft-revision", args.draft_revision),
            ):
                if value is not None:
                    parser.error(f"{flag} cannot be used with --model-dir")
            if args.draft_model is not None and not Path(args.draft_model).is_dir():
                parser.error(
                    "--draft-model must be a local DFlash2 draft directory with --model-dir"
                )
        elif made := generation_models.named(args.model):
            parser.error(f"{made.name} is run by splash generate --model {made.name}")
        elif args.mmproj is not None:
            parser.error("--mmproj requires --model-dir")
        elif args.draft_revision is not None and model_artifacts.local_draft(
            args.draft_model
        ):
            parser.error(model_artifacts.DRAFT_REVISION_OF_A_DIRECTORY)
        if args.mmproj is not None and args.language_only:
            parser.error("--mmproj cannot be used with --language-only")
        serve_options.check_serve_arguments(parser, args)
    if client_args and args.command == "serve":
        parser.error("arguments after -- are for the coding clients and ComfyUI")
    args.client_args = client_args
    return args


def _add_comfyui(commands):
    parser = commands.add_parser(
        "comfyui",
        help="open your ComfyUI with Splash in it; Ctrl+C ends it",
        description="Open the ComfyUI that is installed on this Mac with Splash in it: its\n"
        "nodes, the models it has installed, and its engine behind ComfyUI's own\n"
        "loaders. Nothing is written into ComfyUI's folder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Arguments after -- go to ComfyUI:\n"
        "  splash comfyui -- --listen --preview-method taesd",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--folder",
        metavar="DIR",
        help="ComfyUI's folder, remembered from then on (default: the one opened last, "
        "or found in the usual places)",
    )
    parser.add_argument(
        "--python",
        metavar="FILE",
        help="the Python it runs with, remembered too (default: that of the "
        "environment in its folder)",
    )
    _add_port(parser, f"ComfyUI's port (default: {comfyui.PORT}, or the next free one)")
    parser.add_argument(
        "--preset",
        choices=comfyui.presets(),
        metavar="NAME",
        help="open a workflow of Splash's: %(choices)s",
    )
    parser.add_argument(
        "--model", metavar="ID", help="open Splash's workflow for this model"
    )
    parser.add_argument(
        "--splash-nodes-only",
        action="store_true",
        help="have Splash compute what its own nodes load, and leave ComfyUI's Load "
        "Diffusion Model, Load CLIP and Load VAE as they are",
    )


def _add_port(parser, help_text=None):
    """The --port option, which serve, the agent commands and a refused serve
    command line (_serve_port) read alike."""
    parser.add_argument("--port", type=serve_options.parse_port, help=help_text)


def _serve_port(argv):
    """The port a serve command line names, read alone, so that a refusal of
    its other arguments still reaches the record there; None for another
    command, or a port that does not parse."""
    if argv[:1] != ["serve"]:
        return None
    # As serve's parser: no abbreviations.
    probe = argparse.ArgumentParser(
        add_help=False, allow_abbrev=False, exit_on_error=False
    )
    _add_port(probe)
    try:
        port = probe.parse_known_args(argv[1:])[0].port
        return serve_options.environment_port() if port is None else port
    except (argparse.ArgumentError, argparse.ArgumentTypeError):
        return None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = parse_args(argv)
    except ArgumentRefusal as refusal:
        if (port := _serve_port(argv)) is not None:
            _record_refusal(
                port, serve_record.failure(serve_record.CONFIGURATION, refusal.message)
            )
        raise
    try:
        commands = {
            "serve": serve,
            "generate": generate_output,
            "create": open_create,
            "steps": compute_steps,
            "comfyui": open_comfyui,
        }
        return commands.get(args.command, coding_client)(args)
    except LauncherError as error:
        if not error.said:
            subject = f"{error.subject}: " if error.subject else ""
            diagnostics.print_line(f"error: {subject}{error}", error=True)
        return 1
    except (
        clients.ClientError,
        comfyui.ComfyUIError,
        OSError,
        serve_record.NotRecorded,
    ) as error:
        diagnostics.print_line(f"error: {error}", error=True)
        return comfyui.NOT_FOUND if isinstance(error, comfyui.NotFound) else 1
    except model_artifacts.Stopped as stop:
        # The status a shell gives a program the signal ends: 130 for
        # SIGINT, 143 for SIGTERM.
        return 128 + stop.number
    except KeyboardInterrupt:
        return 128 + signal.SIGINT


if __name__ == "__main__":
    raise SystemExit(main())

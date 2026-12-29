#!/usr/bin/env python3
"""Serve in the foreground, list or remove installed models, or connect an installed
agent to the local server."""

import argparse
import contextlib
import errno
import fcntl
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Run as a script: import siblings as the install package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "install"

# The launcher runs before .venv exists: standard library modules only.
from server import diagnostics, serve_options, serve_record, unix_socket

from . import cached, clients, paths
from . import models as model_artifacts

ROOT = paths.ROOT
RUNTIME_DIR = paths.RUNTIME
# Blocked, not ignored, while a program with handlers of its own starts, so a
# stop sent meanwhile waits for its handler.
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)
# Before a held program is killed.
HELD_STOP_SECONDS = 2


class LauncherError(RuntimeError):
    """A refusal, of a serve_record kind; said: already printed by the program
    that failed; subject: precedes the message in the printed line only."""

    def __init__(
        self, message, kind=serve_record.INTERNAL, *, said=False, subject=None
    ):
        super().__init__(message)
        self.kind = kind
        self.said = said
        self.subject = subject


class ArgumentRefusal(SystemExit):
    def __init__(self, message):
        super().__init__(2)
        self.message = message


class _Parser(argparse.ArgumentParser):
    """An argument parser that raises its refusal as an ArgumentRefusal."""

    def error(self, message):
        try:
            super().error(message)
        except SystemExit:
            raise ArgumentRefusal(message) from None


def _run_held(command, *, relay=None, **options):
    """Run a program that unblocks the stop signals itself, passing it those
    the launcher takes as SIGTERM; relay receives each line of its output."""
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
                    program.kill()
                raise
    finally:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)


def _flush_console():
    """Wait for the console's lines to be written: an exec would drop them."""
    diagnostics.flush_console(diagnostics.LAST_LINES_SECONDS)


def _base_url(port):
    return f"http://127.0.0.1:{port}"


_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "0.0.0.0")


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Following a redirect would send the server's key wherever it points."""

    def redirect_request(self, request, response, code, message, headers, url):
        return None


# Direct connections: no proxy may receive the server's key.
_DIRECT = urllib.request.build_opener(
    urllib.request.ProxyHandler({}), _RefuseRedirects()
)


def _request_json(path, timeout=2, *, port=serve_options.DEFAULT_PORT, body=None):
    request = urllib.request.Request(_base_url(port) + path)
    if body is not None:
        request.data = json.dumps(body, ensure_ascii=False).encode()
        request.add_header("Content-Type", "application/json")
    if key := os.environ.get("SPLASH_API_KEY"):
        request.add_header("Authorization", f"Bearer {key}")
    try:
        with _DIRECT.open(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        if error.code == 401:
            raise LauncherError(
                "Splash authentication failed; set SPLASH_API_KEY to the server's key"
            ) from None
        if body is not None:
            raise LauncherError(f"{path} refused (HTTP {error.code})") from None
        return None
    except (OSError, ValueError, http.client.HTTPException):
        return None


def tokenize(args):
    source = (
        contextlib.nullcontext(sys.stdin.buffer)
        if args.file == "-"
        else Path(args.file).open("rb")
    )
    with source as stream:
        data = stream.read(serve_options.DEFAULT_MAX_REQUEST_BYTES + 1)
    if len(data) > serve_options.DEFAULT_MAX_REQUEST_BYTES:
        raise LauncherError("input exceeds the default server request size limit")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise LauncherError("expected UTF-8 text") from None
    response = _request_json(
        "/tokenize", timeout=30, port=args.port, body={"content": text}
    )
    tokens = response.get("tokens") if isinstance(response, dict) else None
    if not isinstance(tokens, list) or not all(type(t) is int for t in tokens):
        raise LauncherError(
            f"no valid /tokenize response from {_base_url(args.port)}; is Splash running?"
        )
    print(len(tokens))
    return 0


def _offline_pip():
    """Allow installed packages and local wheel directories only: --no-index
    alone still follows find-links URLs from the environment or pip's files."""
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
    # Do not follow direct URLs in a wheel's dependency metadata.
    os.environ["PIP_NO_DEPS"] = "1"
    if links:
        os.environ["PIP_FIND_LINKS"] = " ".join(links)


def _ensure_runtime():
    if not paths.PACKAGED:
        # Serialize builds across ports; make keeps the lock if the launcher exits.
        with (RUNTIME_DIR / "build.lock").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                diagnostics.print_line("Another Splash build is running; waiting...")
                fcntl.flock(lock, fcntl.LOCK_EX)
            for command in (
                ["make", "platform-check"],
                ["make", "install-environment"],
                ["make", "-j4", "all"],
            ):
                if subprocess.run(
                    command, cwd=ROOT, pass_fds=(lock.fileno(),)
                ).returncode:
                    if command[1] == "install-environment" and os.environ.get(
                        "PIP_NO_INDEX"
                    ):
                        raise LauncherError(
                            "source build failed: under --offline the "
                            "environment installs no package it lacks; start "
                            "it once without --offline"
                        )
                    raise LauncherError("source build failed")
    # Refuse an unsupported Mac before tens of GB are downloaded.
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
    # The installer prints its failure itself; the launcher only records it.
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
    # The helper's stdout is the prepared directory, or its refusal as JSON.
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
        # A helper that crashed printed no refusal.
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
        # The socket owns the helper's shared lock on model.json until received;
        # keep it across exec, like the serving and port locks.
        sender.close()
        _, descriptors, _, _ = socket.recv_fds(receiver, 1, 1)
        if not descriptors:
            raise LauncherError("model preparation returned no assembly lock")
        (descriptor,) = descriptors
        locks.callback(os.close, descriptor)
        os.set_inheritable(descriptor, True)
    return prepared


def _printable(value):
    return isinstance(value, str) and value != "" and value.isprintable()


def _serve_lock_owner(lock):
    """The PID, model, port, host and phase of the process holding a port's
    lock, as far as the lock and its serve record name them."""
    try:
        lock.seek(0)
        owner = json.load(lock)
    except (OSError, ValueError):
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
    """The words that follow "serving" in a refusal."""
    if not owner:
        return ""
    return f" ({', '.join(f'{name} {value}' for name, value in owner.items())})"


def _port_holder(port):
    """The owner of port's lock, or None while no process holds it."""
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
    """Raise OSError if another process owns host:port. SO_REUSEADDR lets a bind
    succeed beside a wider or narrower listener, so one that accepts owns it too."""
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
    if address == "0.0.0.0":
        address = "127.0.0.1"
    with socket.socket() as client:
        client.settimeout(1)
        if client.connect_ex((address, port)) == 0:
            raise OSError(errno.EADDRINUSE, os.strerror(errno.EADDRINUSE))


def _installed_base(model, **options):
    from . import assembly

    def selected(spelling):
        return model_artifacts.Selection.of(paths.MODELS, spelling, **options)

    assembly.relink(paths.MODELS)
    base = selected(model)
    link = base.link
    if model_artifacts.installation_kind(link) == model_artifacts.ASSEMBLY:
        return base
    if link.parent != base.models_root / ".selections" or link.is_symlink():
        return None

    # Options put the model's original spelling in the selection hash.
    found = None
    for other in link.parent.glob("*"):
        if not model_artifacts.is_hex_digest(other.name, 64) or not other.is_symlink():
            continue
        record = assembly.recorded(other)
        if not record or not assembly.matches_hub_model(record, model):
            continue
        base = selected(record["model"])
        if other != base.link:
            continue
        if found is not None:
            raise LauncherError(
                f"multiple installations match {model}, use the exact model ID",
                serve_record.MODEL,
            )
        found = base
    return found


def _prepare_start(args, locks):
    # The HTTP server also binds before loading weights, closing the race.
    try:
        _check_port(args.host, args.port)
    except OSError as error:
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
        # Reuse the installed target even if the Hub cache's branch moved. A full
        # installation may also serve text only, never the reverse.
        for text_only in [True, False] if args.language_only else [False]:
            base = _installed_base(
                args.model,
                revision=args.revision,
                language_only=text_only,
                draft_model=None if local_draft else args.draft_model,
                draft_revision=args.draft_revision,
            )
            if base is None:
                continue
            if cached.present(
                base.link, language_only=args.language_only, local_draft=local_draft
            ):
                _ensure_runtime()
            else:
                # Set up again, as a GGUF model in a renamed data directory.
                _ensure_installed(base)
            return _prepare_local_model(args, locks, installed=base.link)
    _ensure_installed(selection)
    if args.lora:
        return _prepare_local_model(args, locks, installed=selection.link)
    return selection.link


def _server(args, model_dir, record):
    # -P keeps the working directory, which may hold a package named server,
    # off sys.path; PYTHONPATH names this installation's root.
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
    """The port's serve record, written only by the holder of the port's lock:
    a file beside it, as replacing the lock file would break its flock."""
    return RUNTIME_DIR / f"serve-{port}.json"


def _record_refusal(port, failure):
    """Record a start refused before it held the port's lock, under that lock;
    one it cannot take leaves the record to its holder."""
    with contextlib.ExitStack() as held:
        try:
            RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
            lock = held.enter_context(_serve_lock(port).open("a+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        serve_record.failed(_serve_record(port), failure)


def serve(args):
    # A non-interactive shell starts background jobs with SIGINT ignored.
    model_artifacts.take_stop_signals()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        if not paths.PACKAGED:
            _offline_pip()
    if sys.dont_write_bytecode:
        # A child does not inherit -B, and bytecode would break a signed app's signature.
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if paths.PACKAGED:
        # The bundled Python would read the user's site-packages ahead of its own. Not
        # exported, so that the agents the launcher starts do not see it.
        os.environ["PYTHONNOUSERSITE"] = "1"
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    record = _serve_record(args.port)
    with (
        _serve_lock(args.port).open("a+") as lock,
        (RUNTIME_DIR / "serve.lock").open("a+") as installation,
        contextlib.ExitStack() as locks,
    ):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise LauncherError(
                f"Splash is already serving{_words(_serve_lock_owner(lock))}; "
                "stop it with Ctrl+C first, or serve on another --port"
            ) from None
        lock.seek(0)
        lock.truncate()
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
        serve_record.starting(record)
        try:
            # Servers share the installation; upgrades require exclusive access.
            try:
                fcntl.flock(installation, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise LauncherError(
                    "Splash is being upgraded; wait for the upgrade to finish",
                    serve_record.UPGRADE,
                ) from None
            command, environment = _server(args, _prepare_start(args, locks), record)
            os.set_inheritable(installation.fileno(), True)
            os.set_inheritable(lock.fileno(), True)
            _flush_console()
            # The server unblocks the signals once its handlers are in place.
            signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
            os.execve(command[0], command, environment)
        except LauncherError as error:
            serve_record.failed(record, serve_record.failure(error.kind, str(error)))
            raise
        except OSError as error:
            serve_record.failed(
                record, serve_record.failure(serve_record.INTERNAL, str(error))
            )
            raise


def _renders_later_system(port):
    """Whether every chat template renders a later system message in place."""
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
                f"No ready Splash server at {_base_url(args.port)}. "
                "Run 'splash serve --model <HF_REPO_ID>' in another terminal first."
            )
        elif holder.get("phase") == "ready" and (
            "host" not in holder or holder["host"] in _LOOPBACK_HOSTS
        ):
            # A stopping server closes its listener first and holds the port, its
            # record still ready, until its engine has stopped.
            message = (
                f"Splash is serving{_words(holder)} but does not answer at "
                f"{_base_url(args.port)}: it may be stopping"
                + ("." if "host" in holder else ", or listen on another address.")
            )
        else:
            # It listens on another address or a UNIX socket, or is not ready yet.
            message = (
                f"No ready Splash server at {_base_url(args.port)}, but Splash "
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
    model, context = models[0].get("id"), models[0]["context_length"]
    # opencode's launch defaults differ between its first two major versions.
    client_version = (
        clients.probe_major_version(path) if args.command == "opencode" else None
    )
    command, environment = clients.command(
        args.command,
        path,
        _base_url(args.port),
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


def _parse_port(value):
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "port must be an integer from 1 to 65535"
        ) from None
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def _version():
    if not paths.PACKAGED:
        return "Splash (source checkout)"
    return "Splash " + str(
        json.loads((paths.ROOT / "release.json").read_text())["version"]
    )


def _local_path(value):
    # Keep the file's own name: resolving a Hub snapshot's link would replace
    # its .gguf name with a blob's digest.
    path = Path(os.path.abspath(os.path.expanduser(value)))
    return str(path.parent.resolve() / path.name)


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    client_args = []
    is_client = bool(argv and argv[0] in clients.INSTALL_URLS)
    if argv[:1] == ["serve"] and "--" in argv:
        boundary = argv.index("--")
        argv, client_args = argv[:boundary], argv[boundary + 1 :]
    parser = _Parser(
        prog="splash",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Quick start:\n"
            "  splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M\n"
            "  splash opencode  # in another terminal, after Ready\n\n"
            "Use splash serve --help for server settings. An agent command takes\n"
            "--port PORT for a server on another port and passes every other\n"
            "argument, including --help, to the installed agent. To pass the\n"
            "agent's own --port, start its arguments with --:\n"
            "  splash opencode --port 8001 -- --port 4096"
        ),
    )
    parser.add_argument("--version", action="version", version=_version())
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "list", help="list the installed models, their sizes and commits"
    )
    commands.add_parser(
        "remove", help="delete an installed model's files that no other model uses"
    ).add_argument(
        "model", type=serve_options.parse_model_id, metavar="OWNER/REPO[:VARIANT]"
    )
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
    tokenize = commands.add_parser(
        "tokenize",
        help="count raw text tokens with the running server",
        allow_abbrev=False,
    )
    tokenize.add_argument(
        "file", nargs="?", default="-", help="UTF-8 file (default: stdin)"
    )
    _add_port(
        tokenize, f"server port (default: SPLASH_PORT or {serve_options.DEFAULT_PORT})"
    )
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
    if is_client:
        # Only --port belongs to Splash; the agent takes the rest, --help included.
        args, client_args = parser.parse_known_args(argv)
        if client_args[:1] == ["--"]:
            client_args = client_args[1:]
    else:
        args = parser.parse_args(argv)
    if args.command in ("list", "remove"):
        return args
    args.explicit_port = args.port is not None
    if not args.explicit_port:
        try:
            args.port = _environment_port()
        except argparse.ArgumentTypeError as error:
            parser.error(f"SPLASH_PORT: {error}")
    if args.command == "serve":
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
        parser.error("arguments after -- are only supported for coding clients")
    args.client_args = client_args
    return args


def _add_port(parser, help_text=None):
    parser.add_argument("--port", type=_parse_port, help=help_text)


def _environment_port():
    return _parse_port(os.environ.get("SPLASH_PORT", str(serve_options.DEFAULT_PORT)))


def _serve_port(argv):
    """The port a serve command line names, read alone, so that a refusal of
    its other arguments is still recorded there; None if it names none."""
    if argv[:1] != ["serve"]:
        return None
    probe = argparse.ArgumentParser(
        add_help=False, allow_abbrev=False, exit_on_error=False
    )
    _add_port(probe)
    try:
        port = probe.parse_known_args(argv[1:])[0].port
        return _environment_port() if port is None else port
    except (argparse.ArgumentError, argparse.ArgumentTypeError):
        return None


def _files(links):
    """The bytes, by its real path, of each file here the installations at links use, but
    for a LoRA adapter or draft of the user's own."""
    from . import assembly

    records = filter(None, map(assembly.recorded, links))
    return {
        os.path.realpath(file["path"]): file["bytes"]
        for record in records
        for file in assembly.source_files(record)
        if os.path.exists(file["path"])
    }


def list_models(args):
    from . import assembly, upstream

    assembly.relink(paths.MODELS)
    installed, whole = {}, set()
    for link in model_artifacts.selection_links(paths.MODELS):
        record = assembly.recorded(link)
        # Files of the user's own have no commit.
        if record and (commit := record["sources"]["target"]["revision"]):
            installed.setdefault(record["model"], {})[link] = commit[:12]
            if not assembly.lacks_files(record):
                whole.add(record["model"])
    if not installed:
        print("No installed models.")
    width = max(map(len, installed), default=0)
    for model, links in sorted(installed.items()):
        size = upstream.gigabytes(sum(_files(links).values()))
        commits = ", ".join(sorted(set(links.values())))
        gone = "" if model in whole else "  files missing"
        print(f"{model:{width}}  {size}  {commits}{gone}")
    return 0


def remove_model(args):
    from . import assembly, upstream

    model_artifacts.take_stop_signals()
    assembly.relink(paths.MODELS)
    selection = model_artifacts.Selection.of(paths.MODELS, args.model)
    links = upstream.removable(selection)
    installed = model_artifacts.selection_links(selection.models_root)
    others = _files(set(installed) - set(links))
    size = sum(size for path, size in _files(links).items() if path not in others)
    question = (
        f"Delete {args.model}? This removes the model's files (about "
        f"{upstream.gigabytes(size)}) from the Hugging Face cache used by other apps "
        "too. [y/N] "
    )
    print(question, end="", flush=True)
    if sys.stdin.readline().strip().lower() not in ("y", "yes"):
        return 1
    freed = upstream.remove(selection)
    print(f"Deleted {args.model}; {upstream.gigabytes(freed)} freed.")
    return 0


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
        run = {
            "serve": serve,
            "list": list_models,
            "remove": remove_model,
            "tokenize": tokenize,
        }
        return run.get(args.command, coding_client)(args)
    except LauncherError as error:
        if not error.said:
            subject = f"{error.subject}: " if error.subject else ""
            diagnostics.print_line(f"error: {subject}{error}", error=True)
        return 1
    except (
        clients.ClientError,
        model_artifacts.ModelError,
        OSError,
        serve_record.NotRecorded,
    ) as error:
        diagnostics.print_line(f"error: {error}", error=True)
        return 1
    except model_artifacts.Stopped as stop:
        # The status a shell gives a program the signal ends.
        return 128 + stop.number
    except KeyboardInterrupt:
        return 128 + signal.SIGINT


if __name__ == "__main__":
    raise SystemExit(main())

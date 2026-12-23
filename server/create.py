"""`splash create`: a page that makes images and videos (create.html), and what it
needs of a server, without a language model.

It is the server of `splash serve` with the API of images and videos alone
(dialects/generation.py), for this Mac. What it makes goes when it ends. The API
downloads nothing; the page has two paths of its own, which no other server has, for
the models that are not here and to download one once its user has said so.
"""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from install import diffusion, generation_models, paths
from install.models import Selection

from . import dialects, loopback
from .diagnostics import log_unexpected, print_line, print_status
from .errors import APIError
from .frontend import Frontend
from .generation_jobs import GenerationJobs, end
from .latency import LatencyMetrics
from .server import ROUTES, FrontendServer, Route

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
PAGE = Path(__file__).with_name("create.html").read_bytes()
# Of the paths of `splash serve` those of the API of images and videos, the page's
# icon, and the one by which the launcher finds this server (install/launcher.py
# _show_create).
PATHS = (
    "/favicon.ico",
    "/v1/models",
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/videos",
    dialects.generation.VIDEO_PATH,
    dialects.generation.CONTENT_PATH,
)
# The installer, without a model and what it is to do.
INSTALLER = (sys.executable, "-P", "-m", "install.models", "--model")


class NoLanguageModel:
    """In the place of a language model's Frontend, what these paths ask of one."""

    model_names = ()
    request_timeout = math.inf
    request_deadline = Frontend.request_deadline

    def __init__(self):
        self.latencies = LatencyMetrics()
        # The programs that download now.
        self.fetches = set()


class Fetch:
    """The installer, as it downloads what so many steps of a model need."""

    def __init__(self, model, steps):
        self.done = self.total = 0
        # Why there is no model, unless the installer ends well.
        self.error = APIError(502, "the download ended unexpectedly", "download_failed")
        # The installer counts what is here already too, of which its user was not asked.
        self.bytes = _bytes(model, steps)
        self.ended = threading.Event()
        command = [*INSTALLER, model.name, "prepare", "--json-progress"]
        if steps:
            command.append(f"--steps={steps}")
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            env=dict(os.environ, PYTHONPATH=str(paths.ROOT)),
            process_group=0,
        )
        threading.Thread(target=self._follow, daemon=True).start()

    def _follow(self):
        """Hear the installer to its end. Whatever comes of that, the download then has
        ended too."""
        process = self.process
        try:
            for line in process.stdout:
                self._hear(line)
            if process.wait() == 0:
                self.error = None
        except Exception as failure:
            log_unexpected(failure)
            end(process)
        finally:
            self.ended.set()
            process.stdout.close()
            process.wait()

    def _hear(self, line):
        try:
            event = json.loads(line)
        except ValueError:
            # What it says to people stands between its events.
            return
        if event["event"] == "download" and self.bytes:
            here = event["total"] - self.bytes
            self.done, self.total = max(0, event["done"] - here), self.bytes
        elif event["event"] == "error":
            # By its kind (hub.failure_kind), as the page has words of its own for some.
            code = event["kind"] or "download_failed"
            self.error = APIError(502, event["message"], code)

    def state(self):
        """How far it is, in bytes too, of a total that is 0 until it is known."""
        done, total = self.done, self.total
        progress = 100 * done // total if total else 0
        return {"stage": "fetch", "progress": progress, "done": done, "total": total}

    def result(self):
        if self.error:
            raise self.error
        return {}


def _bytes(model, steps):
    """What `splash generate` in so many steps would download first."""
    return diffusion.size(
        diffusion.lacking(Selection.of(paths.MODELS, model.name), steps)
    )


def get_page(exchange):
    exchange.send_file(PAGE, "text/html; charset=utf-8")


def get_models(exchange):
    """The models of the API, and of each other one that in int8, all with what is to
    be downloaded for them."""
    here = dialects.generation.models()
    titles = {model.title for model in here}
    others = [
        model
        for model in generation_models.MODELS
        if model.quantized and model.title not in titles
    ]
    exchange.send_json(200, {"data": [_offered(model) for model in here + others]})


def _offered(model):
    offer = dialects.generation.listed(model)
    for each in offer["generation"]["steps"]:
        each["bytes"] = _bytes(model, each["steps"])
    wanting = diffusion.wanting(Selection.of(paths.MODELS, model.name))
    return offer | {
        "installed": dialects.generation.installed(model),
        "download": {name: wanting[name] for name in ("bytes", "room", "accept")},
    }


def post_fetch(exchange, body, deadline):
    """Download what a model needs, as the page asks for once its user has said so:
    a request that no page sent is refused, as that of another site's page is."""
    if not exchange.headers.get("Origin"):
        raise APIError(403, "only the page downloads: splash generate does too")
    model, steps = body.pop("model", None), body.pop("steps", None)
    model = generation_models.named(model) if isinstance(model, str) else None
    if body or model is None or steps not in (None, *model.steps):
        raise APIError(400, "a model and one of its numbers of steps are needed")
    fetch = Fetch(model, steps)
    fetches = exchange.app.fetches
    fetches.add(fetch)
    try:
        dialects.generation.stream(
            exchange, fetch.ended, "fetch", deadline, fetch.state, fetch.result
        )
    finally:
        fetches.discard(fetch)
        if not fetch.ended.is_set():
            end(fetch.process)


def make_server(port):
    """The server, which listens but serves nothing yet, and makes nothing before it
    is given its generation_jobs."""
    routes = {key: route for key, route in ROUTES.items() if key[1] in PATHS}
    routes["GET", "/"] = Route(get_page)
    routes["GET", "/create/models"] = Route(get_models)
    routes["POST", "/create/fetch"] = Route(post_fetch, gate="media")
    return FrontendServer(("127.0.0.1", port), NoLanguageModel(), routes=routes)


def stop(server):
    """End what the server makes or downloads, and then the server."""
    server.socket.close()
    for fetch in [*server.app.fetches]:
        end(fetch.process)
    jobs = server.generation_jobs
    if jobs is not None:
        jobs.stop()
    server.server_close()
    if jobs is not None:
        jobs.close()


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    parser = argparse.ArgumentParser(prog="splash create")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    for number in STOP_SIGNALS:
        signal.signal(number, _interrupt)
    server = None
    try:
        # The launcher blocks them across its exec.
        signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)
        try:
            server = make_server(args.port)
        except OSError as error:
            print_status(f"Error · cannot serve the page: {error}", error=True)
            return 1
        server.generation_jobs = GenerationJobs(lambda: None)
        names = ", ".join(model.name for model in dialects.generation.models())
        print_line(
            f"Models: {names}"
            if names
            else "No model for images or videos is installed yet: the page downloads "
            "one where you say so"
        )
        url = loopback.base_url(args.port)
        opens = "is the page" if args.no_browser else "opens in your browser"
        print_line(f"{url} {opens}; Ctrl+C ends it")
        if not args.no_browser:
            webbrowser.open(loopback.page_url(args.port, args.model))
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for number in STOP_SIGNALS:
            signal.signal(number, signal.SIG_IGN)
        if server is not None:
            stop(server)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

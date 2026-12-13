"""Bridge between Splash HTTP and a resident, single-request Clef worker."""

import json
import math
import os
import re
import socket
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

from .clef_encode import Qwen4Tokenizer, encode_clef_record
from .clef_images import MAX_CLEF_IMAGES, ClefImageError, prepare_clef_images
from .dialects import scoring
from .errors import (
    APIError,
    RequestValidationError,
    field_error,
    remaining_request_time,
)
from .latency import LatencyMetrics

if TYPE_CHECKING:
    from .clef_joint import JointHead
    from .clef_pointer import PointerHead


def _native_artifacts():
    root = Path(__file__).resolve().parents[1]
    folder = "engine" if (root / "release.json").is_file() else "build"
    binary = root / folder / "splash"
    metallib = root / folder / "splash.metallib"
    return binary, metallib


def _select_backend(args):
    device = getattr(args, "device", "auto")
    worker_python = getattr(args, "worker_python", None)
    binary, metallib = _native_artifacts()
    native_ready = sys.platform == "darwin" and binary.is_file() and metallib.is_file()

    if device == "metal":
        if not native_ready:
            raise OSError(
                f"native Metal engine not built ({binary} and {metallib} required); run 'make' on Apple Silicon"
            )
        return "metal", binary, metallib
    if device == "auto":
        if worker_python is None and native_ready:
            return "metal", binary, metallib
        if worker_python is not None:
            return "cpu", None, None
        raise OSError("native Metal engine not found and --worker-python was not given")
    if worker_python is None:
        raise OSError(f"--worker-python is required for --device {device}")
    return device, None, None


def _memory_arg(value):
    if value is None:
        return None
    if value == "off":
        return "0"
    return str(value)


@contextmanager
def open_worker(args):
    """Launch the native Metal runner or fallback Python worker over a socketpair."""
    backend, binary, metallib = _select_backend(args)
    if backend != "metal" and os.environ.get("SPLASH_CLEF_POINTER_HEAD"):
        raise OSError(
            "SPLASH_CLEF_POINTER_HEAD requires the native Metal worker (--device metal)"
        )
    tokenizer = None
    if backend == "metal":
        tokenizer = Qwen4Tokenizer(Path(args.checkpoint))
        command = [
            str(binary),
            "serve-clef",
            "--checkpoint",
            str(args.checkpoint),
            "--metallib",
            str(metallib),
        ]
        expert_mem = _memory_arg(getattr(args, "expert_memory", None))
        if expert_mem is not None:
            command.extend(["--expert-memory", expert_mem])
        ple_mem = _memory_arg(getattr(args, "ple_memory", None))
        if ple_mem is not None:
            command.extend(["--ple-memory", ple_mem])
    else:
        command = [
            str(args.worker_python),
            "-B",
            "-u",
            "-m",
            "runtime.clef.worker",
            str(args.checkpoint),
            backend,
        ]
    channel, peer = socket.socketpair()
    with channel, peer:
        process = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[1],
            stdin=peer.fileno(),
            stdout=peer.fileno(),
            env={**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1"},
        )
        peer.close()
        try:
            with channel.makefile("rb") as replies:
                channel.settimeout(600)
                ready = replies.readline()
                if not ready:
                    raise OSError("Clef worker exited before loading the checkpoint")
                message = json.loads(ready)
                if message.get("ready") is not True:
                    raise OSError(message.get("error", "Clef worker did not start"))
                if backend == "metal":
                    if message.get("vision") is not True:
                        raise OSError(
                            "rebuild Splash: this Clef worker cannot read images"
                        )
                    worker = NativeClefWorker(process, channel, replies, tokenizer)
                    if path := os.environ.get("SPLASH_CLEF_POINTER_HEAD"):
                        if message.get("pointer") != 1:
                            raise OSError("rebuild Splash for Clef pointer support")
                        from .clef_joint import load_pointer

                        worker.pointer = load_pointer(path, message)
                    yield worker
                else:
                    yield ClefWorker(process, channel, replies)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


class ClefWorker:
    vision = False

    def __init__(self, process, channel, replies):
        self.process = process
        self.channel = channel
        self.replies = replies

    def is_ready(self):
        return self.process.poll() is None

    def _exchange(self, payload, deadline):
        self.channel.settimeout(remaining_request_time(deadline))
        try:
            self.channel.sendall(json.dumps(payload, allow_nan=False).encode() + b"\n")
            response = json.loads(self.replies.readline())
        except (OSError, ValueError) as error:
            self.process.terminate()
            if isinstance(error, TimeoutError):
                raise APIError(
                    504, "Clef request timed out", "request_timeout"
                ) from error
            raise APIError(
                503, "Clef worker disconnected", "engine_unavailable"
            ) from error
        if "error" in response:
            if response.get("status") == 400:
                raise APIError(400, response["error"])
            raise APIError(500, "Clef inference failed", "internal_server_error")
        return response

    def score(self, record, deadline):
        body = record.get("body") or {}
        if record.get("images") or body.get("images"):
            raise APIError(400, "images require the native Metal Clef worker")
        response = self._exchange(record, deadline)
        return response["probabilities"], response["tokens"]


class NativeClefWorker(ClefWorker):
    vision = True

    def __init__(self, process, channel, replies, tokenizer):
        super().__init__(process, channel, replies)
        self.tokenizer = tokenizer
        self.pointer: PointerHead | JointHead | None = None

    def score(self, record, deadline):
        specs = [(qid, SimpleNamespace(**spec)) for qid, spec in record["specs"]]
        try:
            prepared = record.get("images")
            if prepared is None and record["body"].get("images"):
                prepared = prepare_clef_images(
                    record["body"]["images"], limit=ClefApp.max_context
                )
            encoded = encode_clef_record(
                self.tokenizer,
                record["body"],
                specs,
                ClefApp.max_context,
                images=prepared or (),
            )
        except ValueError as error:
            raise APIError(400, str(error)) from error
        payload = {key: value for key, value in encoded.items() if key != "labels"}
        response = self._exchange(payload, deadline)
        rows = response["probabilities"]
        if len(rows) != len(specs):
            raise APIError(500, "invalid Clef probabilities", "internal_server_error")
        probabilities = {}
        for (qid, spec), keys, probs in zip(specs, encoded["labels"], rows):
            if len(probs) != len(keys):
                raise APIError(
                    500, "invalid Clef probabilities", "internal_server_error"
                )
            by_key = dict(zip(keys, probs))
            probabilities[qid] = [by_key[key] for key in spec.labels]
        return probabilities, response["tokens"]


class ClefApp:
    response_model = "Cloudflare/clef-2"
    model_names = (response_model,)
    max_context = 16384
    reasoning = False
    request_timeout = 900

    def __init__(self, worker):
        self.worker = worker
        self.pointer = getattr(worker, "pointer", None)
        self.vision = bool(getattr(worker, "vision", False))
        self.max_images = MAX_CLEF_IMAGES if self.vision else 0
        self.input_modalities = ["text", "image"] if self.vision else ["text"]
        self.latencies = LatencyMetrics()
        self.backend = self

    def is_ready(self):
        return self.worker.is_ready()

    def refusal(self):
        if not self.is_ready():
            return APIError(503, "Clef worker unavailable", "engine_unavailable")
        return None

    def request_deadline(self, body, started_at):
        return started_at + self.request_timeout


def post_pointer(exchange, body, deadline):
    app = exchange.app
    if body.get("model", "clairic") not in ("clairic", app.response_model):
        raise APIError(404, "model not found", "model_not_found")
    state, fields = body.get("state"), body.get("fields")
    if not isinstance(state, str) or not state.strip() or len(state) > 131072:
        raise APIError(
            400, "expected nonblank source text of at most 131072 characters"
        )
    if not isinstance(fields, dict) or not 1 <= len(fields) <= 32:
        raise APIError(400, "expected 1 to 32 named fields")
    if body.get("images", []) != [] or set(body) - {
        "state",
        "fields",
        "options",
        "model",
        "images",
    }:
        raise APIError(400, "pointer extraction supports only literal values in text")
    options = body.get("options", {})
    if (
        not isinstance(options, dict)
        or set(options) - {"return_state_text"}
        or not isinstance(options.get("return_state_text", False), bool)
    ):
        raise APIError(400, "only return_state_text is supported")
    from .clef_pointer import KINDS

    for name, spec in fields.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}", name) or not isinstance(
            spec, dict
        ):
            raise APIError(400, "invalid named field")
        if spec.get("type") not in KINDS or set(spec) - {
            "type",
            "instructions",
            "null_threshold",
        }:
            raise APIError(
                400, "supported field types: text, number, date, time; no conversions"
            )
        prompt, threshold = (
            spec.get("instructions", ""),
            spec.get("null_threshold", 0.5),
        )
        if not isinstance(prompt, str) or len(prompt) > 4096:
            raise APIError(400, "expected instructions of at most 4096 characters")
        if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
            raise APIError(400, "expected null_threshold in [0,1]")
    if exchange.client_disconnected():
        raise ConnectionResetError
    try:
        answers, count = app.pointer.extract(app.worker, state, fields, deadline)
    except ValueError as error:
        raise APIError(400, str(error)) from error
    except RuntimeError as error:
        raise APIError(
            500, "invalid Clef pointer features", "internal_server_error"
        ) from error
    result = {
        "model": app.response_model,
        "head": app.pointer.name,
        "answers": answers,
        "usage": {"input_tokens": count, "output_tokens": 0, "passes": 1},
    }
    if options.get("return_state_text"):
        result["state_text"] = state
    exchange.send_json(200, result)


def post_clef(exchange, body, deadline):
    app = exchange.app
    if body.get("model", app.response_model) != app.response_model:
        raise APIError(404, "model not found", "model_not_found")
    _, specs, details = scoring.validate_systemone(body)
    if body.get("videos"):
        details.append(field_error(["videos"], "Clef does not support video"))
    prepared_images = []
    if "images" in body and body["images"] != []:
        if not app.vision:
            details.append(
                field_error(["images"], "images require the native Metal Clef worker")
            )
        else:
            try:
                prepared_images = prepare_clef_images(
                    body["images"], limit=app.max_context
                )
            except ClefImageError as error:
                loc = ["images"] if error.index is None else ["images", error.index]
                details.append(field_error(loc, str(error)))
    if body.get("debias", "none") != "none":
        details.append(field_error(["debias"], "Clef scores all options jointly"))
    if details:
        raise RequestValidationError(details)
    fields = []
    for qid, spec in specs:
        field = asdict(spec)
        if field["instructions"] in (None, ""):
            field["instructions"] = qid
        fields.append((qid, field))
    if exchange.client_disconnected():
        raise ConnectionResetError
    record = {"body": body, "specs": fields}
    if prepared_images:
        record["images"] = prepared_images
    probabilities, tokens = app.worker.score(record, deadline)
    answers = {}
    for qid, spec in specs:
        row = probabilities[qid]
        if (
            len(row) != len(spec.labels)
            or not all(0 <= p <= 1 for p in row)
            or not math.isclose(sum(row), 1, abs_tol=1e-5)
        ):
            raise APIError(500, "invalid Clef probabilities", "internal_server_error")
        answers[qid] = scoring.systemone_answer(spec, row)
    exchange.send_json(
        200,
        {
            "model": app.response_model,
            "answers": answers,
            "usage": {"input_tokens": tokens, "output_tokens": 0},
        },
    )

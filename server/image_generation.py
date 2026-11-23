"""An image model's server: OpenAI-shaped POST /v1/images/generations on the
image engine.

`python -m server.server` of an image model's assembly (target format
h3-image) serves this route alone, beside /health, /ready, /status and
/v1/models. A video or a language model's routes answer 404: each is served
by a server of its own. A request is synchronous: it waits in a short queue,
runs on the image engine (ImageRuntime) one at a time, and
its response holds the image as a base64 PNG. A client that disconnects
cancels its request, queued or running.

A request names the image's output size; the image is generated on a canvas
of at least min_generation_area pixels at the same aspect
(get_image_canvas_size, MiniMax-H3-Image's diffusers pipeline) and resized
to the output size after decoding.

`python -m server.image_generation`, which `splash generate` starts, runs one
image on the engine instead and writes its PNG (main, generate).
"""

from __future__ import annotations

import argparse
import base64
import io
import itertools
import json
import math
import os
import re
import select
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from install import assembly, models
from install import image as image_install
from install.families import H3_IMAGE

from . import image_protocol as wire
from . import protocol, supervision
from . import video_protocol as video_wire
from .diagnostics import print_status
from .errors import APIError

# OpenAI's `size`, WIDTHxHEIGHT.
SIZE_PATTERN = re.compile(r"([1-9][0-9]{0,4})x([1-9][0-9]{0,4})")
# The smallest side of a request (one patch of the canvas).
MIN_SIDE = H3_IMAGE.canvas_step
FIELDS = {
    "prompt",
    "model",
    "size",
    "seed",
    "min_generation_area",
    "num_inference_steps",
    "steps",
    "guidance_scale",
    "n",
    "response_format",
    "output_format",
    "quality",
    "background",
    "moderation",
    "stream",
    "output_compression",
    "user",
    "safety_identifier",
}
# OpenAI's image inputs (its edits' fields), which this model does not take yet.
IMAGE_INPUTS = ("image", "mask")
# OpenAI's fields Splash takes at the one value it serves, as no-ops.
DEFAULTS = {
    "n": 1,
    "response_format": "b64_json",
    "output_format": "png",
    "quality": "auto",
    "background": "auto",
    "moderation": "auto",
    "stream": False,
    "output_compression": 100,
}
# The requests that may wait for the engine behind the running one.
MAX_QUEUED_REQUESTS = 4
# How often a waiting request looks for its client's disconnect, as the
# language model's routes do (server.CLIENT_DISCONNECT_POLL).
DISCONNECT_POLL_SECONDS = 0.1
# How long a stopping engine may take to end its request and exit, and a
# starting one to announce Ready, the latter as long as a language model's.
CLOSE_SECONDS = 30.0
START_SECONDS = supervision.START_TIMEOUT_SECONDS
# The PNG's zlib level (PIL's default).
PNG_COMPRESS_LEVEL = 6
# The default variant's DiT, which an app runs requests on unless told another.
DEFAULT_DIT = H3_IMAGE.variants[H3_IMAGE.default_variant].dit
# OpenAI's image routes this model does not serve yet: what each does, and
# what the model does instead.
NOT_YET = {
    "/v1/images/edits": "edit images yet; it generates them",
    "/v1/images/variations": "make image variations yet; it generates images",
}
NOT_SERVED = (
    "this server serves the image model {model} at /v1/images/generations; a "
    "video or language model is served by a server of its own"
)


def serves(model_root: Path):
    """Whether the assembly at model_root holds an image model."""
    record = assembly.recorded(model_root)
    return record is not None and record["target_format"] == H3_IMAGE.target_format


class ImageFailed(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class ImageStartFailed(ImageFailed):
    """The engine's StartFailedEvent, in place of its Ready."""

    def __init__(self, event):
        super().__init__("start_failed", event.message.decode("utf-8", "replace"))
        self.event = event


def canvas_size(height, width, min_generation_area, multiple=H3_IMAGE.canvas_step):
    """The (height, width) of the canvas a height x width image is generated
    on: get_image_canvas_size of MiniMax-H3-Image's diffusers pipeline
    (before_denoise.py:94-108 at 875373ac), verbatim. A smaller image is
    generated larger at the same aspect; both sides round to the nearest
    multiple, halves to even."""
    scale = max(1.0, math.sqrt(min_generation_area / (width * height)))
    return (
        max(multiple, round(height * scale / multiple) * multiple),
        max(multiple, round(width * scale / multiple) * multiple),
    )


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    # The output's width and height, and the canvas's it is generated on.
    width: int
    height: int
    canvas_width: int
    canvas_height: int
    seed: int
    # 0: the DiT's own.
    steps: int
    min_generation_area: int

    @property
    def size(self):
        return f"{self.width}x{self.height}"

    @property
    def canvas(self):
        return f"{self.canvas_width}x{self.canvas_height}"


def _integer(fields, name, default, low, high):
    value = fields.get(name, default)
    if isinstance(value, str) and value.isdigit():
        value = int(value)
    if type(value) is not int or not low <= value <= high:
        raise APIError(400, f"{name} must be an integer in [{low}, {high}]")
    return value


def _unsupported(name, value=None, served=None):
    """The refusal of a field, or of its value, with both in JSON's spelling."""
    if served is None:
        detail = name
    else:
        detail = f"{name} {json.dumps(value)}: only {json.dumps(served)}"
    return APIError(400, f"unsupported parameter: {detail}", "unsupported_parameter")


def _one_of(value, served):
    """Whether value is served's value, of its type (a bool is no number)."""
    if isinstance(served, bool) or isinstance(value, bool):
        return value is served
    if isinstance(served, (int, float)):
        return isinstance(value, (int, float)) and value == served
    return value == served


def output_size(size):
    """The (width, height) of a `size` field, or APIError(400)."""
    match = SIZE_PATTERN.fullmatch(size) if isinstance(size, str) else None
    if match is None:
        raise APIError(
            400,
            f"size must be WIDTHxHEIGHT in pixels, such as {H3_IMAGE.default_size}",
        )
    width, height = int(match[1]), int(match[2])
    side = H3_IMAGE.max_canvas_side
    if not (MIN_SIDE <= width <= side and MIN_SIDE <= height <= side):
        raise APIError(400, f"size {size}: each side must be from {MIN_SIDE} to {side}")
    # Sides of at most 8192 keep a width over height off the range's ends by
    # far more than a float's rounding.
    low, high = H3_IMAGE.aspect_range
    if not low <= width / height <= high:
        raise APIError(
            400,
            f"size {size}: the aspect must be from 1:{round(1 / low)} to "
            f"{round(high)}:1",
        )
    return width, height


def parse_request(fields, names):
    """A POST /v1/images/generations body's fields as an ImageRequest;
    `names` are the names the model answers to. OpenAI's fields at the one
    value Splash serves are no-ops; any other value, and any field Splash
    does not take, is refused."""
    if inputs := [name for name in IMAGE_INPUTS if name in fields]:
        raise APIError(
            400,
            f"unsupported parameter: {inputs[0]}: {names[0]} takes no image inputs "
            "yet; it generates an image from the prompt",
            "unsupported_parameter",
        )
    if unknown := sorted(set(fields) - FIELDS):
        raise _unsupported(unknown[0])
    prompt = fields.get("prompt")
    # The official pipeline's rule: a non-empty string.
    if not isinstance(prompt, str) or not prompt:
        raise APIError(400, "prompt must be a non-empty string")
    # Its line breaks are LF: a browser's form sends each as CRLF.
    prompt = prompt.replace("\r\n", "\n")
    if fields.get("model", names[0]) not in names:
        raise APIError(
            404, f"model {json.dumps(fields['model'])} is not served", "model_not_found"
        )
    for name, served in DEFAULTS.items():
        if name in fields and not _one_of(fields[name], served):
            raise _unsupported(name, fields[name], served)
    steps = 0
    variant = H3_IMAGE.variants[H3_IMAGE.default_variant]
    for name in ("num_inference_steps", "steps"):
        if name in fields:
            value = fields[name]
            if isinstance(value, str) and value.isdigit():
                value = int(value)
            if not _one_of(value, variant.steps):
                raise _unsupported(name, fields[name], variant.steps)
            steps = variant.steps
    if "guidance_scale" in fields and not _one_of(fields["guidance_scale"], 1):
        raise _unsupported("guidance_scale", fields["guidance_scale"], 1)
    size = fields.get("size", "auto")
    # OpenAI's "auto" is the default size.
    width, height = output_size(H3_IMAGE.default_size if size == "auto" else size)
    low, high, default = H3_IMAGE.min_generation_area
    area = _integer(fields, "min_generation_area", default, low, high)
    canvas_height, canvas_width = canvas_size(height, width, area)
    side, pixels = H3_IMAGE.max_canvas_side, H3_IMAGE.max_canvas_pixels
    if max(canvas_width, canvas_height) > side or canvas_width * canvas_height > pixels:
        # The largest square canvas within both bounds, a size generated on itself.
        square = min(side, math.isqrt(pixels) // MIN_SIDE * MIN_SIDE)
        raise APIError(
            400,
            f"size {width}x{height} at min_generation_area {area} is generated on a "
            f"{canvas_width}x{canvas_height} canvas; a canvas holds at most "
            f"{pixels:,} pixels, each side at most {side}; the largest square size "
            f"that fits is {square}x{square}",
        )
    seed = _integer(fields, "seed", 0, 0, 2**32 - 1)
    return ImageRequest(prompt, width, height, canvas_width, canvas_height, seed,
                        steps, area)  # fmt: skip


def within_engine(request, ready):
    """APIError(400) for a canvas beyond the bounds of the engine that
    announced ready."""
    if (
        max(request.canvas_width, request.canvas_height) > ready.max_canvas_side
        or request.canvas_width * request.canvas_height > ready.max_canvas_pixels
    ):
        raise APIError(
            400,
            f"the {request.canvas} canvas is beyond the engine's: at most "
            f"{ready.max_canvas_pixels:,} pixels, each side at most "
            f"{ready.max_canvas_side}",
        )


def prompt_tokens(tokenizer, prompt, ready):
    """The prompt's token ids as the text encoder of the engine that
    announced ready takes them: verbatim, no template, no special tokens;
    APIError(400) for none, more than the engine takes, or more than
    H3_IMAGE.max_text_tokens of text, which the official pipeline would cut
    (encoders.py:146-168) and the video model refuses."""
    tokens = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    if not 1 <= len(tokens) <= min(ready.max_prompt_tokens, H3_IMAGE.max_text_tokens):
        raise APIError(
            400,
            f"the prompt is {len(tokens)} tokens; the text encoder takes 1 to "
            f"{ready.max_prompt_tokens}, at most {H3_IMAGE.max_text_tokens} of text",
        )
    return tuple(tokens)


def image(request, dit, tokens):
    """An ImageRequestFrame's fields but its id: the image of request on its
    canvas."""
    return (dit, request.canvas_width, request.canvas_height, request.steps,
            request.seed, tokens)  # fmt: skip


def png(request, output):
    """The PNG of an ImageOutputEvent: the canvas resized to the request's
    output size with PIL's LANCZOS when they differ (decoders.py:165-170),
    RGB, without metadata."""
    from PIL import Image

    picture = Image.frombytes("RGB", (output.width, output.height), output.pixels)
    if (output.width, output.height) != (request.width, request.height):
        picture = picture.resize((request.width, request.height), Image.LANCZOS)
    data = io.BytesIO()
    picture.save(data, "PNG", compress_level=PNG_COMPRESS_LEVEL)
    return data.getvalue()


def served_dit(model, model_root):
    """The DiT an image model's requests run on: of the variants the
    assembly at model_root holds (install/image.py installed), the default
    one's, else the first one's. A ModelError for an assembly that holds
    none."""
    variants = image_install.installed(model_root)
    if not variants:
        raise models.ModelError(
            f"{model} holds no variant of {H3_IMAGE.release}: prepare it again"
        )
    row = variants.get(H3_IMAGE.default_variant) or next(iter(variants.values()))
    return row.dit


def load(model_root, binary, startup_timeout):
    """The engine of the assembly at model_root, started and ready, and the
    tokenizer its prompts are encoded with."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_root / "tokenizer", local_files_only=True, trust_remote_code=False
    )
    engine = ImageEngine(
        [str(binary), "serve-native", str(model_root)], startup_timeout
    )
    engine.start()
    return engine, tokenizer


class ImageEngine:
    """The image engine process on its own stream (image_protocol): started
    with the server, and again for the next request once it has exited."""

    def __init__(self, command, startup_timeout):
        self.command = command
        self.startup_timeout = startup_timeout
        self.process = None
        self.parser = None
        self.pending = b""
        # Whether the engine's first header is still to come: a start that
        # fails before it runs as the image engine says why in the engine
        # protocol.
        self.first = True
        # Whether the engine's Ready is still to come: a video engine's
        # events then say it serves no image model.
        self.starting = False
        self.ready = None
        self.request_ids = itertools.count(1)
        # Writes to the engine, and the request in flight and whether it is
        # cancelled, which a cancel from another thread reads.
        self.lock = threading.Lock()
        self.current = None
        self.cancelled = False

    def alive(self):
        return self.process is not None and self.process.poll() is None

    def start(self):
        """Start the engine unless it runs, and wait for its Ready."""
        if self.alive():
            return
        if self.process is not None:
            self.close()
        self.process = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
        )
        self.parser, self.pending, self.first = wire.ImageFrameParser(), b"", True
        self.starting = True
        try:
            self.ready = self._await_ready()
        except BaseException:
            # An engine that did not start is stopped, not left running.
            self.close()
            raise
        finally:
            self.starting = False

    def _await_ready(self):
        ready = self._event(time.monotonic() + self.startup_timeout)
        # An engine that cannot start sends its reason in place of Ready.
        if isinstance(ready, protocol.StartFailedEvent):
            raise ImageStartFailed(ready)
        if isinstance(ready, protocol.ErrorEvent):
            raise ImageFailed(ready.code.decode(), ready.message.decode())
        if not isinstance(ready, wire.ImageReadyEvent):
            raise ImageFailed("image_engine_failed", "the engine sent no ImageReady")
        return ready

    def run(self, request, on_event):
        """The image of request, an ImageRequestFrame's fields but its id:
        its ImageOutputEvent once every other event went to on_event; raises
        ImageFailed with the engine's error. A cancel() before it is sent
        cancels it as it is sent."""
        try:
            self.start()
            frame = wire.ImageRequestFrame(next(self.request_ids), *request)
            with self.lock:
                self.current = frame.request_id
                self._send(frame)
                if self.cancelled:
                    self._send(protocol.CancelFrame(frame.request_id))
            while True:
                event = self._event(None)
                if isinstance(event, protocol.ErrorEvent):
                    if event.failure_class is not protocol.FailureClass.REQUEST_ERROR:
                        self.close()
                    elif self._earlier(event, frame):
                        continue
                    raise ImageFailed(event.code.decode(), event.message.decode())
                if isinstance(event, wire.ImageOutputEvent):
                    answered = event.request_id, event.width, event.height
                    if answered != (frame.request_id, frame.width, frame.height):
                        self.close()
                        raise ImageFailed(
                            "image_engine_failed",
                            f"the engine answered request {frame.request_id} on its "
                            f"{frame.width}x{frame.height} canvas with an image of "
                            f"request {event.request_id}, {event.width}x{event.height}",
                        )
                    return event
                if isinstance(event, video_wire.VideoProgressEvent) and self._earlier(
                    event, frame
                ):
                    continue
                on_event(event)
        finally:
            with self.lock:
                self.current, self.cancelled = None, False

    def _earlier(self, event, frame):
        """Whether event is of a request before frame's, which run() skips:
        a cancel that reached the engine after that request's image. An event
        of a request not sent yet stops the engine (ImageFailed)."""
        if event.request_id == frame.request_id:
            return False
        if 0 < event.request_id < frame.request_id:
            return True
        self.close()
        raise ImageFailed(
            "image_engine_failed",
            f"the engine sent an event of request {event.request_id} during "
            f"request {frame.request_id}",
        )

    def cancel(self):
        """Cancel the request in flight, or the next one run() sends."""
        with self.lock:
            self.cancelled = True
            if self.current is not None:
                self._send(protocol.CancelFrame(self.current))

    def stop(self):
        """End the engine's input: it cancels its request and exits, or is
        killed after CLOSE_SECONDS."""
        if self.alive():
            with self.lock:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=CLOSE_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def close(self):
        """Stop the engine and close its pipes, once nothing reads it: an
        engine that exited by itself still holds its input."""
        self.stop()
        if self.process is not None:
            with self.lock:
                self.process.stdin.close()
            self.process.stdout.close()

    def _send(self, message):
        """Write a frame; call it with the lock held."""
        try:
            self.process.stdin.write(wire.serialize_message(message))
        except (OSError, ValueError) as error:
            raise ImageFailed(
                "image_engine_failed", f"the engine stopped: {error}"
            ) from None

    def _event(self, deadline):
        """The engine's next event, by deadline (time.monotonic) if given."""
        while True:
            # The first header's magic says which stream the engine speaks.
            magic = len(video_wire.ENGINE_MAGIC)
            while self.pending and (not self.first or len(self.pending) >= magic):
                if self.first:
                    if video_wire.starts_engine_protocol(self.pending):
                        return self._start_refusal(deadline)
                    self.first = False
                step = self.parser.consume(self.pending)
                self.pending = self.pending[step.consumed_bytes :]
                if step.issue:
                    if (
                        self.starting
                        and step.issue.code is protocol.IssueCode.UNKNOWN_FRAME_TYPE
                    ):
                        # A video engine's VideoReady.
                        raise ImageFailed(
                            "image_engine_failed", "the engine serves no image model"
                        )
                    raise ImageFailed("image_engine_failed", step.issue.describe())
                if step.frame:
                    return wire.decode_frame(step.frame)
            self._read(deadline)

    def _start_refusal(self, deadline):
        """The StartFailed or Error of a start that failed before it ran as
        the image engine (runtime/main.mm refuseStart), in the engine
        protocol; any other frame there is not the image engine's."""
        parser = protocol.FrameParser()
        while True:
            step = parser.consume(self.pending)
            self.pending = self.pending[step.consumed_bytes :]
            if step.issue:
                raise ImageFailed("image_engine_failed", step.issue.describe())
            if step.frame:
                event = protocol.decode_frame(step.frame)
                if isinstance(event, (protocol.StartFailedEvent, protocol.ErrorEvent)):
                    return event
                raise ImageFailed(
                    "image_engine_failed", "the engine serves no image model"
                )
            self._read(deadline)

    def _read(self, deadline):
        """Add what the engine writes next to pending, by deadline
        (time.monotonic) if given."""
        wait = None if deadline is None else max(0.0, deadline - time.monotonic())
        if not select.select([self.process.stdout], [], [], wait)[0]:
            raise ImageFailed("image_engine_failed", "the engine did not start in time")
        chunk = os.read(self.process.stdout.fileno(), 1 << 20)
        if not chunk:
            status = self.process.wait()
            raise ImageFailed(
                "image_engine_failed", f"the engine exited with status {status}"
            )
        self.pending += chunk


@dataclass(eq=False)
class ImageJob:
    request: ImageRequest
    # The prompt's tokens, as the text encoder takes them.
    tokens: tuple
    status: str = "queued"
    # The phase running, its step and steps.
    phase: video_wire.VideoPhase | None = None
    step: int = 0
    steps: int = 0
    # Each phase's seconds and the engine's peak footprint at its end.
    phases: dict = field(default_factory=dict)
    output: wire.ImageOutputEvent | None = field(default=None, repr=False)
    error: APIError | None = None
    done: threading.Event = field(default_factory=threading.Event)


class ImageService:
    """Admits requests, runs them one at a time on the engine, and hands
    each its image."""

    def __init__(self, engine, tokenizer, names, dit):
        self.engine = engine
        self.tokenizer = tokenizer
        self.names = names
        # The DiT the engine runs (the variant's: dit-<dit>/).
        self.dit = dit
        self.queue = []
        self.running = None
        self.closing = False
        self.lock = threading.Condition()
        self.worker = threading.Thread(
            target=self._work, name="splash-images", daemon=True
        )
        self.worker.start()

    def submit(self, fields):
        """The job of a request's fields, queued for the engine."""
        request = parse_request(fields, self.names)
        within_engine(request, self.engine.ready)
        tokens = prompt_tokens(self.tokenizer, request.prompt, self.engine.ready)
        with self.lock:
            if self.closing:
                raise APIError(503, "the server is shutting down", "server_shutdown")
            if len(self.queue) >= MAX_QUEUED_REQUESTS:
                raise APIError(
                    503,
                    f"{MAX_QUEUED_REQUESTS} image requests are already queued",
                    "image_queue_full",
                )
            job = ImageJob(request, tokens)
            self.queue.append(job)
            self.lock.notify_all()
            return job

    def wait(self, job, disconnected):
        """Wait for job, cancelling it, queued or running, once
        disconnected() says its client has gone (ConnectionResetError)."""
        while not job.done.wait(DISCONNECT_POLL_SECONDS):
            if disconnected():
                self.cancel(job)
                raise ConnectionResetError("client disconnected")
        if job.error is not None:
            raise job.error
        return job

    def generate(self, fields, disconnected):
        """The response to a POST /v1/images/generations body."""
        job = self.wait(self.submit(fields), disconnected)
        request = job.request
        data = base64.b64encode(png(request, job.output)).decode("ascii")
        phases = dict(job.phases)
        phases["total"] = {"seconds": round(job.output.wall_micros / 1e6, 3)}
        return {
            "created": int(time.time()),
            "data": [{"b64_json": data}],
            "output_format": "png",
            "size": request.size,
            "model": self.names[0],
            "seed": request.seed,
            "canvas": request.canvas,
            "phases": phases,
        }

    def cancel(self, job):
        """Cancel a job: drop it from the queue, or cancel it on the engine at
        its next step."""
        with self.lock:
            if job in self.queue:
                self.queue.remove(job)
                job.status = "cancelled"
                job.error = APIError(400, "the request was cancelled", "cancelled")
                job.done.set()
            elif job is self.running:
                self.engine.cancel()

    def status(self):
        with self.lock:
            job = self.running
            running = None
            if job is not None:
                running = {
                    "phase": job.phase.name.lower() if job.phase else None,
                    "step": job.step,
                    "steps": job.steps,
                }
            return {
                "queued": len(self.queue),
                "running": running,
                "engine": "ready" if self.engine.alive() else "stopped",
            }

    def close(self):
        """Refuse the queued jobs and stop the engine, which ends the running
        one."""
        with self.lock:
            self.closing = True
            for job in self.queue:
                job.status = "failed"
                job.error = APIError(
                    503, "the server is shutting down", "server_shutdown"
                )
                job.done.set()
            self.queue.clear()
            self.lock.notify_all()
        self.engine.stop()
        self.worker.join()
        self.engine.close()

    def _work(self):
        while True:
            with self.lock:
                while not self.queue and not self.closing:
                    self.lock.wait()
                if self.closing:
                    return
                job = self.running = self.queue.pop(0)
                job.status = "running"
            self._run(job)
            with self.lock:
                # A cancel after the engine's run ended cancelled no request:
                # the next one must not take its cancel.
                self.running, self.engine.cancelled = None, False

    def _run(self, job):
        try:
            output = self.engine.run(
                image(job.request, self.dit, job.tokens),
                lambda event: self._report(job, event),
            )
        except ImageFailed as error:
            self._finish(job, None, error)
        else:
            self._finish(job, output, None)

    def _report(self, job, event):
        if not isinstance(event, video_wire.VideoProgressEvent):
            return
        with self.lock:
            job.phase, job.step, job.steps = event.phase, event.step, event.steps
            if event.step == event.steps:
                job.phases[event.phase.name.lower()] = {
                    "seconds": round(event.elapsed_micros / 1e6, 3),
                    "peak_footprint_bytes": event.peak_footprint_bytes,
                }

    def _finish(self, job, output, failure):
        with self.lock:
            if output is not None:
                job.status, job.output = "completed", output
            else:
                job.status = "failed"
                if self.closing:
                    job.error = APIError(
                        503, "the server is shutting down", "server_shutdown"
                    )
                else:
                    job.error = APIError(500, str(failure), "image_engine_failed")
            job.phase = None
            job.done.set()
            total = f" · {output.wall_micros / 1e6:.1f} s" if output else ""
            print_status(f"Image · {job.request.canvas} · {job.status}{total}")


class ImageApp:
    """What an image model's server serves (FrontendServer.app): the model
    under its names, and its requests on the engine."""

    def __init__(self, model, names, engine, tokenizer, dit=DEFAULT_DIT):
        self.model = model
        self.names = tuple(dict.fromkeys((model, *names)))
        self.images = ImageService(engine, tokenizer, self.names, dit)

    @classmethod
    def start(cls, model, names, model_root, binary, startup_timeout):
        """The app of the assembly at model_root, its engine started and
        ready, and its tokenizer loaded."""
        dit = served_dit(model, model_root)
        engine, tokenizer = load(model_root, binary, startup_timeout)
        return cls(model, names, engine, tokenizer, dit)

    def status(self):
        return {"images": self.images.status()}

    def close(self):
        self.images.close()


def handler(base):
    """The request handler of an image model's server: base's HTTP handling
    (FrontendHandler), its own routes."""

    class ImageHandler(base):
        def do_GET(self):
            path = self.route
            if path == "/health":
                self.send_json(200, {"status": "ok"})
            elif path == "/ready":
                ready = self.app.images.engine.alive()
                self.send_json(
                    200 if ready else 503,
                    {"status": "ready" if ready else "unavailable"},
                )
            elif path == "/status":
                self.send_json(200, self.server.status())
            elif path == "/v1/models" or path.startswith("/v1/models/"):
                self._image_models(path)
            else:
                self._absent()

        def do_POST(self):
            if self.route in NOT_YET:
                self.safe_error(
                    APIError(
                        404,
                        f"not found: {self.app.model} does not "
                        f"{NOT_YET[self.route]} at /v1/images/generations",
                        "not_found",
                    )
                )
                return
            if self.route != "/v1/images/generations":
                self._absent()
                return
            self._body_reservation = None
            try:
                self._answer(
                    lambda: self.send_json(
                        200,
                        self.app.images.generate(
                            self._fields(), self.client_disconnected
                        ),
                    )
                )
            finally:
                if self._body_reservation is not None:
                    self._body_reservation.release()

        def do_DELETE(self):
            self._absent()

        def _absent(self):
            self.safe_error(
                APIError(
                    404,
                    "not found: " + NOT_SERVED.format(model=self.app.model),
                    "not_found",
                )
            )

        def _answer(self, respond):
            try:
                respond()
            except APIError as error:
                self.safe_error(error)
            except TimeoutError:
                self.safe_error(APIError(408, "HTTP I/O timed out", "request_timeout"))

        def _fields(self):
            """The POST body's fields, a JSON object."""
            deadline = time.monotonic() + 600.0
            body = self._read_json_body(deadline)
            return {key: value for key, value in body.items() if value is not None}

        def _image_models(self, path):
            entries = [
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "splash",
                    "input_modalities": ["text"],
                    "output_modalities": ["image"],
                }
                for name in self.app.names
            ]
            if path == "/v1/models":
                self.send_json(200, {"object": "list", "data": entries})
            elif entry := next(
                (e for e in entries if path == f"/v1/models/{e['id']}"), None
            ):
                self.send_json(200, entry)
            else:
                self.safe_error(APIError(404, "model not found", "model_not_found"))

    return ImageHandler


def generate(engine, tokenizer, request, out: Path, dit):
    """Run request on the ready engine as the server runs one, its progress
    on stderr, and write its PNG to out once it is done. Raises ImageFailed
    with the engine's error, APIError for a request the engine's bounds
    refuse."""
    within_engine(request, engine.ready)
    tokens = prompt_tokens(tokenizer, request.prompt, engine.ready)

    def report(event):
        if isinstance(event, video_wire.VideoProgressEvent):
            print_status(
                f"Image · {event.phase.name.lower()} · step {event.step}/"
                f"{event.steps} · {event.elapsed_micros / 1e6:.1f} s · peak "
                f"{event.peak_footprint_bytes / 1e9:.2f} GB",
                error=True,
            )

    output = engine.run(image(request, dit, tokens), report)
    out.write_bytes(png(request, output))
    print_status(
        f"Image · {out} · {request.size} (canvas {request.canvas}) · "
        f"{output.wall_micros / 1e6:.1f} s",
        error=True,
    )


def _stop(number, _frame):
    raise KeyboardInterrupt(number)


def main(argv=None):
    """One image of the image model at MODEL_ROOT: what `splash generate`
    starts, with the POST /v1/images/generations fields its flags give.
    Exits 0 once the PNG is written, 1 on a refusal or the engine's error,
    and 128 + the signal's number on SIGINT or SIGTERM, which cancel the
    image at its next step."""
    parser = argparse.ArgumentParser(prog="python -m server.image_generation")
    parser.add_argument("model_root", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--request", type=json.loads, required=True)
    args = parser.parse_args(argv)
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, _stop)
    engine = None
    try:
        # The launcher blocks both across its exec.
        signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGINT, signal.SIGTERM))
        if args.out.suffix.lower() != ".png":
            raise APIError(400, f"--out {args.out}: name a .png file")
        if not args.out.parent.is_dir():
            raise APIError(400, f"{args.out.parent} is not a directory")
        # Nothing reads `held`: it keeps the assembly from collection until
        # this process exits, as the server's does.
        model_root, held = assembly.hold(args.model_root)
        if not serves(model_root):
            raise APIError(
                400,
                f"{args.model} is not an image model: this program takes "
                f"{H3_IMAGE.release}",
            )
        request = parse_request(dict(args.request), (args.model,))
        dit = served_dit(args.model, model_root)
        print_status(H3_IMAGE.license, error=True)
        print_status(f"Loading · {args.model}", error=True)
        engine, tokenizer = load(model_root, args.binary, START_SECONDS)
        failure = []

        def run():
            try:
                generate(engine, tokenizer, request, args.out, dit)
            except Exception as error:
                failure.append(error)

        # The image runs beside this thread, which takes the stop signals and
        # cancels it.
        worker = threading.Thread(target=run, name="splash-generate", daemon=True)
        worker.start()
        try:
            worker.join()
        except KeyboardInterrupt:
            print_status("Image · cancelling at the next step", error=True)
            engine.cancel()
            worker.join()
            raise
        if failure:
            raise failure[0]
        return 0
    except (APIError, ImageFailed, models.ModelError, OSError) as error:
        print_status(f"Error · {error}", error=True)
        return 1
    except KeyboardInterrupt as stop:
        return 128 + (stop.args[0] if stop.args else signal.SIGINT)
    finally:
        # A stop during cleanup leaves it to end the engine.
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, signal.SIG_IGN)
        if engine is not None:
            engine.close()


if __name__ == "__main__":
    raise SystemExit(main())

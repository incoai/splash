#!/usr/bin/env python3

"""Small real-model smoke test for the generic Splash HTTP frontend."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import contextlib
import fcntl
import http.client
import io
import json
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from install import assembly  # noqa: E402
from install import models as model_artifacts  # noqa: E402
from server import serve_options  # noqa: E402


class SmokeFailure(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailure(message)


def available_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def request_headers(payload: bool) -> dict:
    """The JSON content type of a body, and the key the server requires
    when SPLASH_API_KEY is set: the server's --api-key defaults to it."""
    headers = {"Content-Type": "application/json"} if payload else {}
    if key := os.environ.get("SPLASH_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    return headers


def request(
    port: int, method: str, path: str, body: dict | None = None, *, timeout: float = 60
):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    payload = None if body is None else json.dumps(body).encode()
    headers = request_headers(payload is not None)
    try:
        connection.request(method, path, payload, headers)
        response = connection.getresponse()
        raw = response.read()
    finally:
        connection.close()
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as error:
        raise SmokeFailure(f"{method} {path} returned invalid JSON") from error
    return response.status, document


def stream_request(port: int, path: str, body: dict) -> tuple[int, str, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    payload = json.dumps(body).encode()
    try:
        connection.request("POST", path, payload, request_headers(True))
        response = connection.getresponse()
        return response.status, response.getheader("Content-Type", ""), response.read()
    finally:
        connection.close()


class RealServer:
    def __init__(
        self,
        arguments,
        *,
        cache_dir: Path | None = None,
    ):
        """A server of arguments.model_root, with a persistent cache in
        cache_dir when one is given."""
        model_root = arguments.model_root.resolve()
        binary = arguments.binary.resolve()
        self.port = available_port()
        self.log = tempfile.NamedTemporaryFile(
            mode="w+", prefix="splash-http-smoke-", suffix=".log"
        )
        command = [
            sys.executable,
            "-m",
            "server.server",
            str(model_root),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--binary",
            str(binary),
            "--model",
            arguments.model,
        ]
        if arguments.max_context is not None:
            command.extend(("--max-context", str(arguments.max_context)))
        if arguments.max_memory is not None:
            command.extend(("--max-memory", arguments.max_memory))
        if arguments.max_cache_disk is not None:
            command.extend(("--max-cache-disk", arguments.max_cache_disk))
        if arguments.ple_memory is not None:
            command.extend(("--ple-memory", arguments.ple_memory))
        if arguments.expert_memory is not None:
            command.extend(("--expert-memory", arguments.expert_memory))
        if arguments.verify_rows is not None:
            command.extend(("--verify-rows", arguments.verify_rows))
        if arguments.max_concurrent_requests is not None:
            command.extend(
                ("--max-concurrent-requests", str(arguments.max_concurrent_requests))
            )
        if cache_dir is not None:
            command.extend(("--persistent-cache", "--cache-dir", str(cache_dir)))
        if arguments.max_image_pixels is not None:
            command.extend(("--max-image-pixels", str(arguments.max_image_pixels)))
        command.extend(("--kv-format", arguments.kv_format))
        if arguments.cached_states is not None:
            command.extend(("--cached-states", arguments.cached_states))
        self.process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def tail(self) -> str:
        self.log.flush()
        self.log.seek(0)
        return "".join(self.log.readlines()[-40:])

    def wait_ready(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise SmokeFailure(f"server exited during startup\n{self.tail()}")
            try:
                status, document = request(self.port, "GET", "/status")
                if status == 200 and document.get("ready") is True:
                    return document
            except (ConnectionError, OSError, SmokeFailure):
                pass
            time.sleep(0.25)
        raise SmokeFailure(f"server did not become ready\n{self.tail()}")

    def stop(self, timeout: float = 60) -> None:
        """Stops the server with SIGINT, as Ctrl+C stops splash serve, and
        requires a clean exit within timeout."""
        self.process.send_signal(signal.SIGINT)
        try:
            code = self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            raise SmokeFailure(
                f"server did not stop within {timeout:.0f} s\n{self.tail()}"
            ) from None
        require(code == 0, f"server stopped with status {code}\n{self.tail()}")

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(10)
        self.log.close()


def kv_identity(identity: dict) -> dict:
    return identity.get("kv", {})


def validate_status(status: dict, kv_format: str | None = None) -> None:
    require(status.get("ready") is True, "runtime is not ready")
    require(status.get("metal", {}).get("healthy") is True, "Metal is unhealthy")
    require(
        status.get("transport", {}).get("restarts") == 0,
        "native runtime restarted during the real-model gate",
    )
    require(
        status.get("identity", {}).get("cache", {}).get("block_tokens") == 32,
        "runtime did not expose Page32 KV identity",
    )
    identity = status.get("identity", {})
    kv = kv_identity(identity)
    actual = kv.get("format")
    # Each format's quantization and scale type, as /status names them.
    formats = {
        "int8": ("symmetric_int8", "float32"),
        "bf16": ("none", "none"),
        "nvfp4": ("e2m1_block16", "float8_e4m3"),
    }
    require(actual in formats, "unknown KV format")
    if kv_format is not None:
        require(actual == kv_format, "runtime KV format differs from requested format")
    quantization, scale_type = formats[actual]
    require(kv.get("quantization") == quantization, "wrong KV quantization")
    require(kv.get("scale_type") == scale_type, "wrong KV scale type")


def chat_body(model: str, prompt: str, **extra) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": 32,
        "temperature": 0,
        "reasoning_effort": "none",
    }
    body.update(extra)
    return body


# The tokens a model that decides itself whether to reason (/status
# reasoning_switch false) may think before it answers, which no reasoning
# effort or disabled thinking spares a request.
REASONING_ROOM = 2048


def reasoning_switch(status: dict) -> bool:
    """Whether a request's effort turns the served model's reasoning on and
    off, as its /status reports it."""
    switch = status.get("reasoning_switch")
    require(isinstance(switch, bool), f"/status lacks reasoning_switch: {switch!r}")
    return switch


def output_limit(tokens: int, switch: bool) -> int:
    """The output limit of a request whose answer of up to tokens is checked:
    those alone where the request turns reasoning off (switch), and room for
    the reasoning before them where the model reasons whatever it asks."""
    return tokens if switch else tokens + REASONING_ROOM


def image_data_url(kind: str) -> str:
    """Synthetic 256x256 PNGs: solid red, solid blue, or red-left/blue-right."""
    from PIL import Image

    image = Image.new("RGB", (256, 256), (245, 245, 245))
    if kind == "red":
        image.paste((220, 30, 30), (0, 0, 256, 256))
    elif kind == "blue":
        image.paste((30, 60, 220), (0, 0, 256, 256))
    else:
        image.paste((220, 30, 30), (0, 0, 128, 256))
        image.paste((30, 60, 220), (128, 0, 256, 256))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def image_chat_body(model: str, prompt: str, url: str, **extra) -> dict:
    """A user message that shows the image and then asks the prompt."""
    body = chat_body(model, prompt, **extra)
    body["messages"] = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    return body


def answer_text(chat: dict) -> str:
    return (
        chat.get("choices", [{}])[0].get("message", {}).get("content") or ""
    ).lower()


def run_images(port: int, model: str, nonce: str, switch: bool = True) -> None:
    # More than a block of tokens follows the image, so the replay point a
    # repeat restores lies past it.
    question = (
        "What color is the image above? Answer with exactly one lowercase English "
        "word naming the color, with no punctuation, explanation or other words. "
        f"Request {nonce}."
    )
    # Room for the reasoning of a model that reasons whatever it is asked.
    limit = output_limit(32, switch)
    code, start = request(port, "GET", "/status")
    require(code == 200 and "images" in start, "status lacks image telemetry")
    code, red = request(
        port,
        "POST",
        "/v1/chat/completions",
        image_chat_body(
            model, question, image_data_url("red"), max_completion_tokens=limit
        ),
    )
    require(code == 200, f"image Chat failed with HTTP {code}: {red!r}")
    require("red" in answer_text(red), f"red image was not described as red: {red!r}")
    metrics = red.get("metrics", {})
    print(
        "image chat: PASS "
        f"(prompt_tokens={red.get('usage', {}).get('prompt_tokens')}, "
        f"ttft_ms={metrics.get('request_latency', {}).get('ttft_ms')}, "
        f"cache={metrics.get('cache', {}).get('status')})",
        flush=True,
    )

    # The same image and prompt reuse the image-aware prefix, which covers the
    # image: its rows are neither encoded nor looked up. Behind another system
    # prompt the same image comes from the embedding cache without the vision
    # tower, unless the cache let its rows go since the image was encoded
    # (images.embedding_evictions), as it does to give memory back, under
    # macOS's warning for one (docs/internals.md, Admission and eviction): the
    # image is then encoded again, once. An eviction that should not have
    # happened passes here too: the engine tests check which reclaims take the
    # rows. A different image behind identical placeholder tokens must not
    # reuse KV.
    code, before = request(port, "GET", "/status")
    require(code == 200, f"status failed with HTTP {code}")
    code, repeat = request(
        port,
        "POST",
        "/v1/chat/completions",
        image_chat_body(
            model, question, image_data_url("red"), max_completion_tokens=limit
        ),
    )
    require(
        code == 200 and "red" in answer_text(repeat), "repeated image request failed"
    )
    repeat_cache = repeat.get("metrics", {}).get("cache", {})
    require(
        repeat_cache.get("status") == "hit"
        and repeat_cache.get("matched_tokens", 0) > 0,
        f"identical image did not reuse the prefix: {repeat_cache!r}",
    )
    code, after = request(port, "GET", "/status")
    require(
        code == 200
        and after["images"]["encodes"] == before["images"]["encodes"]
        and after["images"]["embedding_reuses"] == before["images"]["embedding_reuses"],
        f"a prefix covering the image used its rows: {before['images']} -> "
        f"{after['images']}",
    )
    body = image_chat_body(
        model, question, image_data_url("red"), max_completion_tokens=limit
    )
    body["messages"].insert(
        0, {"role": "system", "content": "You describe images for a test."}
    )
    code, other = request(port, "POST", "/v1/chat/completions", body)
    require(
        code == 200 and "red" in answer_text(other),
        f"the image behind another system prompt failed: {other!r}",
    )
    code, reused = request(port, "GET", "/status")
    require(code == 200, f"status failed with HTTP {code}")
    rows = (
        reused["images"]["encodes"] - after["images"]["encodes"],
        reused["images"]["embedding_reuses"] - after["images"]["embedding_reuses"],
    )
    evicted = (
        reused["images"]["embedding_evictions"] > start["images"]["embedding_evictions"]
    )
    require(
        rows == (0, 1) or (evicted and rows == (1, 0)),
        "a cached image re-ran the vision tower while the cache kept its rows, "
        f"or was not reused: {start['images']} -> {after['images']} -> "
        f"{reused['images']}",
    )
    code, blue = request(
        port,
        "POST",
        "/v1/chat/completions",
        image_chat_body(
            model, question, image_data_url("blue"), max_completion_tokens=limit
        ),
    )
    require(code == 200, f"blue image Chat failed with HTTP {code}")
    require(
        "blue" in answer_text(blue), f"blue image was not described as blue: {blue!r}"
    )
    blue_cache = blue.get("metrics", {}).get("cache", {})
    require(
        blue_cache.get("matched_tokens", 0) < repeat_cache["matched_tokens"],
        f"a different image reused image KV: {blue_cache!r}",
    )
    print(
        "image prefix cache: PASS "
        f"(repeat matched={repeat_cache['matched_tokens']}, "
        f"different image matched={blue_cache.get('matched_tokens')}, "
        f"cached rows {'reused' if rows == (0, 1) else 'evicted and encoded again'})",
        flush=True,
    )

    layout = image_data_url("layout")
    media_type, _, data = layout.partition(";base64,")
    code, anthropic = request(
        port,
        "POST",
        "/v1/messages",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type.removeprefix("data:"),
                                "data": data,
                            },
                        },
                        {
                            "type": "text",
                            "text": "Which color fills the left half of this image, "
                            f"red or blue? Answer with one word. Request {nonce}.",
                        },
                    ],
                }
            ],
            "max_tokens": limit,
            "temperature": 0,
            "thinking": {"type": "disabled"},
        },
    )
    require(code == 200 and anthropic.get("type") == "message", "image Messages failed")
    text = "".join(
        block.get("text", "") for block in anthropic.get("content", [])
    ).lower()
    require(
        "red" in text and "blue" not in text.split("red")[0], f"layout answer: {text!r}"
    )
    print("anthropic image messages: PASS", flush=True)

    code, responses = request(
        port,
        "POST",
        "/v1/responses",
        {
            "model": model,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": question},
                        {"type": "input_image", "image_url": image_data_url("blue")},
                    ],
                }
            ],
            # Responses requests reason by default, and the thinking before
            # the one-word answer can take more than 256 tokens.
            "max_output_tokens": output_limit(1024, switch),
            "temperature": 0,
            "store": False,
        },
    )
    require(
        code == 200 and responses.get("object") == "response", "image Responses failed"
    )
    message = next(
        (
            item
            for item in reversed(responses.get("output", []))
            if item.get("type") == "message" and item.get("role") == "assistant"
        ),
        {},
    )
    output_text = "".join(
        block.get("text", "")
        for block in message.get("content", [])
        if block.get("type") == "output_text"
    ).lower()
    require("blue" in output_text, f"Responses image answer: {output_text!r}")
    print("responses image input: PASS", flush=True)


# What a server without vision answers an image or PDF with
# (server/chat_messages.py, VISION_UNAVAILABLE).
VISION_UNAVAILABLE = "this model is serving without vision"
LATER_SYSTEM_UNSUPPORTED = "does not accept system messages after the first message"
# Where the chat template probe of /status says later system messages go.
LATER_SYSTEM_IN_PLACE = ("native", "patched")


def input_modalities(port: int, model: str) -> list:
    """The served model's input modalities, as /v1/models reports them and
    /status agrees."""
    code, models = request(port, "GET", "/v1/models")
    require(code == 200 and models.get("data"), "model discovery failed")
    entry = next((item for item in models["data"] if item.get("id") == model), None)
    require(entry is not None, f"model discovery does not list {model}: {models!r}")
    modalities = entry.get("input_modalities")
    require(
        isinstance(modalities, list) and "text" in modalities,
        f"model discovery lacks text input modalities: {entry!r}",
    )
    status = runtime_status(port)
    require(
        status.get("input_modalities") == modalities
        and bool(status.get("vision")) == ("image" in modalities),
        "/status and /v1/models disagree on vision: "
        f"{status.get('vision')!r} {status.get('input_modalities')!r} vs {modalities!r}",
    )
    return modalities


def later_system_mode(port: int) -> str:
    """What the chat template probe of /status reports for later system
    messages of a request without tools: its default template's handling."""
    template = runtime_status(port).get("chat_template")
    later = template.get("later_system") if isinstance(template, dict) else None
    modes = list(later.values()) if isinstance(later, dict) else [later]
    require(
        modes
        and all(mode in (*LATER_SYSTEM_IN_PLACE, "unsupported") for mode in modes),
        f"/status lacks the chat template probe result: {template!r}",
    )
    if isinstance(later, dict):
        require("default" in later, f"named chat templates lack a default: {later!r}")
        return later["default"]
    return later


def run_chat_template(port: int, model: str) -> str:
    """When the probe says later system messages render in place, the
    rendered prompt keeps a later system block after the assistant turn it
    follows and before the next user turn."""
    mode = later_system_mode(port)
    if mode not in LATER_SYSTEM_IN_PLACE:
        print(f"chat template: later system messages {mode}", flush=True)
        return mode
    answer = "The answer is four."
    later = "From now on answer in French."
    question = "What is three plus three?"
    code, rendered = request(
        port,
        "POST",
        "/apply-template",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a terse assistant."},
                {"role": "user", "content": "What is two plus two?"},
                {"role": "assistant", "content": answer},
                {"role": "system", "content": later},
                {"role": "user", "content": question},
            ],
        },
    )
    prompt = rendered.get("prompt") if code == 200 else None
    require(isinstance(prompt, str), f"apply-template failed: {code} {rendered!r}")
    require(
        all(prompt.count(text) == 1 for text in (answer, later, question))
        and prompt.find(answer) + len(answer)
        <= prompt.find(later)
        < prompt.find(question),
        f"later system message was not rendered in place ({mode}): {prompt!r}",
    )
    if "<|im_start|>" in prompt:
        # ChatML: the message keeps a system block of its own.
        require(
            f"<|im_start|>system\n{later}<|im_end|>" in prompt,
            f"later system message did not keep its system block: {prompt!r}",
        )
    print(f"chat template: later system in place ({mode}): PASS", flush=True)
    return mode


def error_message(document: dict) -> str:
    error = document.get("error") if isinstance(document, dict) else None
    return (error.get("message") if isinstance(error, dict) else None) or ""


def language_only_refusal(code: int, document: dict, modality: str) -> bool:
    """Whether a response is the refusal of image or PDF input by a server
    without vision."""
    message = error_message(document)
    return (
        code == 400
        and message.startswith(f"{modality} input is not supported")
        and VISION_UNAVAILABLE in message
    )


def run_text_only(port: int, model: str, nonce: str) -> None:
    """A server without vision refuses images and PDFs, in every API shape,
    with its message before rendering anything, and serves the next text
    request."""
    question = f"What color is this image? Answer with one word. Request {nonce}."
    pdf = base64.b64encode(
        (ROOT / "dev/tests/fixtures/documents/plain.pdf").read_bytes()
    ).decode()
    image = image_data_url("red")
    media_type, _, data = image.partition(";base64,")
    requests = {
        "image Chat": (
            "/v1/chat/completions",
            image_chat_body(model, question, image),
            "image",
        ),
        "PDF Chat": (
            "/v1/chat/completions",
            {
                **chat_body(model, ""),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "file",
                                "file": {
                                    "filename": "plain.pdf",
                                    "file_data": "data:application/pdf;base64," + pdf,
                                },
                            },
                            {"type": "text", "text": "Briefly describe the page."},
                        ],
                    }
                ],
            },
            "PDF",
        ),
        "image Messages": (
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 32,
                "thinking": {"type": "disabled"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type.removeprefix("data:"),
                                    "data": data,
                                },
                            },
                            {"type": "text", "text": question},
                        ],
                    }
                ],
            },
            "image",
        ),
        "PDF Messages": (
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 32,
                "thinking": {"type": "disabled"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": "application/pdf",
                                    "data": pdf,
                                },
                            },
                            {"type": "text", "text": "Briefly describe the page."},
                        ],
                    }
                ],
            },
            "PDF",
        ),
        "Responses input_image": (
            "/v1/responses",
            {
                "model": model,
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": question},
                            {"type": "input_image", "image_url": image},
                        ],
                    }
                ],
                "max_output_tokens": 32,
                "store": False,
            },
            "image",
        ),
    }
    before = counters(port)
    for name, (path, body, modality) in requests.items():
        code, rejected = request(port, "POST", path, body)
        require(
            language_only_refusal(code, rejected, modality),
            f"text-only {name} was not refused for want of vision: {code} {rejected!r}",
        )
    code, chat = request(
        port,
        "POST",
        "/v1/chat/completions",
        chat_body(model, f"Reply with one short word. After media {nonce}."),
    )
    require(
        code == 200 and chat.get("usage", {}).get("completion_tokens", 0) > 0,
        f"text request after refused media failed: {code} {chat!r}",
    )
    after = counters(port)
    require(
        after["submitted"] == before["submitted"] + 1
        and after["failed"] == before["failed"]
        and after["restarts"] == 0,
        f"refused media reached the runtime: {before!r} -> {after!r}",
    )
    print("text-only media refusal: PASS", flush=True)


# A tool whose only valid call is {"value": "ok"}. Strict, so that its
# arguments are generated to its schema.
PROBE_TOOL = {
    "type": "function",
    "function": {
        "name": "record_probe",
        "strict": True,
        "description": "Record the fixed smoke-test value.",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "string", "const": "ok"}},
            "required": ["value"],
            "additionalProperties": False,
        },
    },
}


def run(port: int, model: str) -> None:
    nonce = uuid.uuid4().hex
    modalities = input_modalities(port, model)
    switch = reasoning_switch(runtime_status(port))

    code, chat = request(
        port,
        "POST",
        "/v1/chat/completions",
        chat_body(model, f"Reply with one short word. Request {nonce}."),
    )
    require(code == 200 and len(chat.get("choices", [])) == 1, "Chat failed")
    require(chat.get("usage", {}).get("prompt_tokens", 0) > 0, "Chat usage missing")
    print("chat completions: PASS", flush=True)

    code, content_type, payload = stream_request(
        port,
        "/v1/chat/completions",
        chat_body(
            model,
            f"Reply with one short word. Streaming request {nonce}.",
            stream=True,
            stream_options={"include_usage": True},
            max_completion_tokens=output_limit(32, switch),
        ),
    )
    require(code == 200, f"streaming Chat failed with HTTP {code}")
    require(
        content_type.startswith("text/event-stream"),
        f"streaming Chat returned {content_type!r}",
    )
    events = [
        line[6:] for line in payload.decode().splitlines() if line.startswith("data: ")
    ]
    require(events and events[-1] == "[DONE]", "streaming Chat did not finish")
    chunks = [json.loads(event) for event in events[:-1]]
    text = "".join(
        choice.get("delta", {}).get("content", "")
        for chunk in chunks
        for choice in chunk.get("choices", [])
    )
    require(text, "streaming Chat emitted no assistant text")
    require(
        any(chunk.get("usage", {}).get("completion_tokens", 0) > 0 for chunk in chunks),
        "streaming Chat emitted no final usage",
    )
    print("chat streaming: PASS", flush=True)

    code, tool_response = request(
        port,
        "POST",
        "/v1/chat/completions",
        chat_body(
            model,
            f"Call record_probe for request {nonce}.",
            tools=[PROBE_TOOL],
            tool_choice={"type": "function", "function": {"name": "record_probe"}},
            max_completion_tokens=output_limit(96, switch),
        ),
    )
    calls = (
        tool_response.get("choices", [{}])[0].get("message", {}).get("tool_calls", [])
    )
    # SMOKE_DRAFTLESS=1: a model served without
    # a draft refuses constrained requests (Runtime::provideMask); the smoke
    # then requires that refusal and goes on.
    draftless = os.environ.get("SMOKE_DRAFTLESS") == "1"
    if draftless:
        require(code != 200, f"a draftless model answered a forced tool call: {code}")
        print(f"tool protocol: REFUSED without a draft ({code}): PASS", flush=True)
    else:
        require(code == 200 and len(calls) == 1, "generic tool call failed")
        require(
            calls[0].get("function", {}).get("name") == "record_probe", "wrong tool"
        )
        require(
            json.loads(calls[0]["function"]["arguments"]) == {"value": "ok"},
            f"wrong strict tool arguments: {calls!r}",
        )
        print("tool protocol: PASS", flush=True)

    schema = {
        "type": "object",
        "properties": {"result": {"type": "string", "const": "ok"}},
        "required": ["result"],
        "additionalProperties": False,
    }
    # The grammar alone writes the JSON a model that does not reason is asked
    # for; one that reasons first is told what it is, or it reasons on about
    # what the request may require.
    prompt = (
        f"Return the required JSON for request {nonce}."
        if switch
        else f'Return {{"result": "ok"}} as JSON for request {nonce}.'
    )
    code, structured = request(
        port,
        "POST",
        "/v1/chat/completions",
        chat_body(
            model,
            prompt,
            max_completion_tokens=output_limit(64, switch),
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "probe", "strict": True, "schema": schema},
            },
        ),
    )
    content = structured.get("choices", [{}])[0].get("message", {}).get("content")
    if draftless:
        require(
            code != 200, f"a draftless model answered a JSON schema request: {code}"
        )
        print(f"structured output: REFUSED without a draft ({code}): PASS", flush=True)
    else:
        require(code == 200 and json.loads(content) == {"result": "ok"}, "JSON failed")
        print("structured output: PASS", flush=True)
    if switch and not draftless:
        run_thinking_budget_under_grammar(port, model, schema)
    else:
        # The check needs reasoning at every budget, which a model that
        # opens its reasoning itself may leave out.
        print(
            "thinking budget under a grammar: skipped, the model opens its "
            "reasoning itself",
            flush=True,
        )

    code, responses = request(
        port,
        "POST",
        "/v1/responses",
        {
            "model": model,
            "input": f"Reply briefly. Request {nonce}.",
            "max_output_tokens": 32,
            "temperature": 0,
            "store": False,
        },
    )
    require(
        code == 200 and responses.get("object") == "response",
        f"Responses failed: code={code}, body={responses!r}",
    )
    print("responses: PASS", flush=True)

    later_system = run_chat_template(port, model)
    code, anthropic = request(
        port,
        "POST",
        "/v1/messages",
        {
            "model": model,
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: ignored"},
                {"type": "text", "text": "Answer briefly."},
            ],
            "messages": [
                {"role": "user", "content": f"Request {nonce}."},
                {"role": "assistant", "content": "Ready."},
                {"role": "system", "content": "Reply with only PONG."},
                {"role": "user", "content": "Go."},
            ],
            "max_tokens": output_limit(32, switch),
            "temperature": 0,
            "thinking": {"type": "disabled"},
        },
    )
    if later_system in LATER_SYSTEM_IN_PLACE:
        require(code == 200 and anthropic.get("type") == "message", "Messages failed")
        require(isinstance(anthropic.get("content"), list), "Messages content missing")
        # A model that reasons whatever a request asks shows that the
        # instruction reached it in its reasoning too, where it may weigh it
        # instead of following it.
        read = "".join(
            block.get("text", "") + ("" if switch else block.get("thinking", ""))
            for block in anthropic["content"]
        )
        require("PONG" in read, "Messages inline system instruction was not followed")
    else:
        require(
            code == 400 and LATER_SYSTEM_UNSUPPORTED in error_message(anthropic),
            f"unsupported later system message was not refused: {anthropic!r}",
        )
    print("anthropic messages: PASS", flush=True)

    run_sampling(port, model, switch)
    vision = "image" in modalities
    if vision:
        run_images(port, model, nonce, switch)
    else:
        run_text_only(port, model, nonce)
    run_protocol_extensions(port, model, vision, switch)
    run_judgments(port, model, nonce)


# Words whose characters the Qwen tokenizer splits across two tokens each.
SPLIT_WORDS = ("饕餮", "魍魉", "耄耋", "龘", "彧")


def run_thinking_budget_under_grammar(port: int, model: str, schema: dict) -> None:
    """Structured output with thinking on and a small thinking budget. The
    grammar admits the end of thinking only between whole characters, so a
    budget whose last token is part of one thinks on until it is complete.
    Greedy requests that think in Chinese about characters the tokenizer
    splits, at budgets of 0 to 48, must each succeed with reasoning that
    breaks no character, those that finish with the schema's JSON. A budget
    of 0 thinks nothing: its reasoning is the end's text before </think>,
    which every cut adds. Where their reasoning holds such a character, a
    budget ended inside it, and that request must have thought past its
    budget by more; a model that thinks in English may reach none within
    these budgets."""
    words = "、".join(SPLIT_WORDS)
    prompt = f"请用中文思考：{words}这些字分别怎么读？然后按要求返回 JSON。"
    budgets = range(49)
    excesses = []
    split = False
    for budget in budgets:
        code, chat = request(
            port,
            "POST",
            "/v1/chat/completions",
            chat_body(
                model,
                prompt,
                reasoning_effort="high",
                thinking_token_budget=budget,
                max_completion_tokens=budget + 16,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "probe", "strict": True, "schema": schema},
                },
            ),
        )
        require(
            code == 200, f"thinking budget {budget} under a grammar failed: {chat!r}"
        )
        choice = chat["choices"][0]
        message = choice["message"]
        reasoning = message.get("reasoning_content") or ""
        require(
            "\ufffd" not in reasoning
            and (
                choice["finish_reason"] != "stop"
                or json.loads(message["content"]) == {"result": "ok"}
            ),
            f"thinking budget {budget} under a grammar broke its output: {message!r}",
        )
        split |= any(character in reasoning for character in "".join(SPLIT_WORDS))
        excesses.append(
            chat["usage"]["completion_tokens_details"]["reasoning_tokens"] - budget
        )
    past = sum(excess > excesses[0] for excess in excesses)
    require(
        past or not split,
        "the reasoning holds a split character, yet no thinking budget under a "
        "grammar ended inside one",
    )
    print(
        f"thinking budget under a grammar: PASS ({past} of {len(budgets)} "
        "thought past their budget)",
        flush=True,
    )


def run_sampling(port: int, model: str, switch: bool = True) -> None:
    """The sampling penalties, top_k and min_p on the real model: a penalized
    greedy request repeats itself exactly once its prompt is cached (the first
    run chunks the prompt differently), a sampled request whose min_p of 1
    leaves each row its most likely token answers what a greedy one does, and
    penalized greedy, sampled and constrained requests finish side by side with
    an unpenalized one and with sampled ones whose top_k keeps every token or
    which min_p cuts. Greedy output repeats only where decode cycles verify
    every row of a draft's block a lane (/status verify_rows all): where the
    measured costs choose their rows, unless the server serves with
    --verify-rows all, the two greedy comparisons are left out."""
    repeats = runtime_status(port)["verify_rows"] == "all"
    prompt = "Name the days of the week, three times over, separated by commas."
    penalized = chat_body(
        model,
        prompt,
        presence_penalty=1.5,
        frequency_penalty=0.5,
        repetition_penalty=1.05,
        max_completion_tokens=48,
    )
    answers = []
    for _ in range(3):
        code, chat = request(port, "POST", "/v1/chat/completions", penalized)
        require(code == 200, f"penalized greedy Chat failed: {chat!r}")
        answers.append(answer_text(chat))
    require(
        not repeats or answers[1] == answers[2],
        "a penalized greedy request did not repeat",
    )

    code, greedy = request(
        port,
        "POST",
        "/v1/chat/completions",
        chat_body(model, prompt, max_completion_tokens=48),
    )
    require(code == 200, f"greedy Chat failed: {greedy!r}")
    code, heaviest = request(
        port,
        "POST",
        "/v1/chat/completions",
        chat_body(
            model,
            prompt,
            temperature=1.0,
            top_k=-1,
            top_p=1.0,
            min_p=1.0,
            seed=13,
            max_completion_tokens=48,
        ),
    )
    require(
        code == 200 and (not repeats or answer_text(heaviest) == answer_text(greedy)),
        f"min_p 1 did not answer as a greedy request: {heaviest!r}",
    )

    bodies = {
        "greedy": penalized,
        "sampled": chat_body(
            model,
            prompt,
            temperature=0.8,
            top_k=-1,
            presence_penalty=1.5,
            seed=7,
            max_completion_tokens=48,
        ),
        "whole": chat_body(
            model,
            prompt,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            seed=11,
            max_completion_tokens=48,
        ),
        "min_p": chat_body(
            model,
            prompt,
            temperature=0.8,
            min_p=0.1,
            seed=17,
            max_completion_tokens=48,
        ),
        "tool": chat_body(
            model,
            "Call record_probe.",
            tools=[PROBE_TOOL],
            tool_choice={"type": "function", "function": {"name": "record_probe"}},
            repetition_penalty=1.1,
            presence_penalty=0.5,
            max_completion_tokens=output_limit(96, switch),
        ),
        "ignore_eos": chat_body(model, prompt, ignore_eos=True),
    }
    results = {}
    with concurrent.futures.ThreadPoolExecutor(len(bodies)) as pool:
        futures = {
            name: pool.submit(request, port, "POST", "/v1/chat/completions", body)
            for name, body in bodies.items()
        }
        for name, future in futures.items():
            try:
                results[name] = future.result(timeout=300)
            except Exception as error:
                raise SmokeFailure(
                    f"concurrent {name} request failed: {error!r}"
                ) from error
    # SMOKE_DRAFTLESS=1: the forced tool call is refused, beside requests
    # that must still all succeed.
    draftless = os.environ.get("SMOKE_DRAFTLESS") == "1"
    for name, (code, document) in results.items():
        if draftless and name == "tool":
            require(
                code != 200, f"a draftless model answered a forced tool call: {code}"
            )
            continue
        require(code == 200, f"concurrent {name} request failed: {document!r}")
    if not draftless:
        calls = results["tool"][1]["choices"][0]["message"].get("tool_calls", [])
        require(
            len(calls) == 1
            and json.loads(calls[0]["function"]["arguments"]) == {"value": "ok"},
            "a penalized tool call failed",
        )
    require(
        results["ignore_eos"][1]["usage"]["completion_tokens"] == 32,
        "ignore_eos beside penalized requests stopped early",
    )
    print(
        "sampling penalties, top_k and min_p: PASS"
        + ("" if repeats else " (greedy answers not compared: verify_rows auto)"),
        flush=True,
    )


def run_protocol_extensions(
    port: int, model: str, vision: bool = True, switch: bool = True
) -> None:
    messages = [{"role": "user", "content": "What is 2 + 2? Answer briefly."}]
    for suffix in ("", "?beta=true"):
        code, count = request(
            port,
            "POST",
            "/v1/messages/count_tokens" + suffix,
            {"model": model, "messages": messages},
        )
        require(
            code == 200 and count.get("input_tokens", 0) > 0,
            f"Anthropic token counting failed: {count!r}",
        )
    code, hidden = request(
        port,
        "POST",
        "/v1/messages",
        {
            "model": model,
            "messages": messages,
            "max_tokens": 256,
            "thinking": {"type": "adaptive", "display": "omitted"},
            "output_config": {"effort": "low"},
        },
    )
    require(code == 200, f"hidden thinking failed: {hidden!r}")
    blocks = [b for b in hidden["content"] if b["type"] == "thinking"]
    # A model that decides itself whether to reason may answer at once.
    require(
        (blocks or not switch)
        and all(b["thinking"] == "" and b.get("signature") for b in blocks),
        "hidden thinking leaked text or omitted its continuation signature",
    )
    code, count = request(
        port,
        "POST",
        "/v1/messages/count_tokens?beta=true",
        {
            "model": model,
            "messages": [
                *messages,
                {"role": "assistant", "content": hidden["content"]},
                {"role": "user", "content": "Continue."},
            ],
        },
    )
    require(
        code == 200 and count.get("input_tokens", 0) > 0,
        "hidden-thinking continuation could not be counted",
    )
    schema = {
        "type": "object",
        "properties": {"answer": {"const": "yes"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    code, structured = request(
        port,
        "POST",
        "/v1/messages",
        {
            "model": model,
            "messages": [{"role": "user", "content": "Answer yes in JSON."}],
            "max_tokens": output_limit(64, switch),
            "thinking": {"type": "disabled"},
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        },
    )
    if (
        os.environ.get("SMOKE_DRAFTLESS") == "1"
    ):  # SMOKE_DRAFTLESS: constrained output is refused without a draft
        require(
            code != 200,
            f"a draftless model answered Anthropic structured output: {code}",
        )
    else:
        require(code == 200, f"Anthropic structured output failed: {structured!r}")
        text = "".join(b.get("text", "") for b in structured["content"])
        require(
            json.loads(text) == {"answer": "yes"}, "Anthropic schema was not enforced"
        )
    code, nullable = request(
        port,
        "POST",
        "/v1/responses",
        {
            "model": model,
            "input": "Reply OK.",
            "max_output_tokens": 16,
            "stream": None,
            "parallel_tool_calls": None,
            "temperature": None,
            "reasoning": {"effort": "none"},
            "store": False,
        },
    )
    require(
        code == 200 and nullable.get("object") == "response",
        f"nullable Responses parameters failed: {nullable!r}",
    )
    # Counting and generation must render the same prompt, including defaults.
    counted = {"model": model, "messages": messages, "thinking": {"type": "disabled"}}
    code, count = request(port, "POST", "/v1/messages/count_tokens", counted)
    require(code == 200, f"count parity setup failed: {count!r}")
    code, reply = request(port, "POST", "/v1/messages", {**counted, "max_tokens": 32})
    require(code == 200, f"count parity generation failed: {reply!r}")
    usage = reply["usage"]
    actual = sum(
        usage.get(key, 0)
        for key in (
            "input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
    )
    require(
        count["input_tokens"] == actual, f"count/usage mismatch: {count!r} vs {usage!r}"
    )

    if vision:
        run_pdf(port, model)

    code, combined = request(
        port,
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "max_tokens": output_limit(64, switch),
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "Call lookup."}],
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "strict": True,
                        "parameters": {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        },
                    },
                }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema},
            },
        },
    )
    if (
        os.environ.get("SMOKE_DRAFTLESS") == "1"
    ):  # SMOKE_DRAFTLESS: constrained output is refused without a draft
        require(
            code != 200,
            f"a draftless model answered tools plus a response schema: {code}",
        )
    else:
        require(code == 200, f"tools plus response schema failed: {combined!r}")
        calls = combined["choices"][0]["message"].get("tool_calls", [])
        require(
            len(calls) == 1 and calls[0]["function"]["name"] == "lookup",
            "combined tools/schema lost the required call",
        )
        require(
            json.loads(calls[0]["function"]["arguments"]) == {},
            f"combined tools/schema changed strict tool arguments: {calls!r}",
        )

    code, high = request(
        port,
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": messages,
            "max_tokens": 256,
            "reasoning_effort": "high",
        },
    )
    require(code == 200 and high["choices"], f"explicit high effort failed: {high!r}")

    code, foreign = request(
        port,
        "POST",
        "/v1/messages",
        {
            "model": model,
            "max_tokens": output_limit(32, switch),
            "thinking": {"type": "disabled"},
            "context_management": {
                "edits": [{"type": "clear_thinking_20251015", "keep": "all"}]
            },
            "messages": [
                *messages,
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "Adding two and two gives four.",
                            "signature": "opaque-provider-signature",
                        },
                        {"type": "text", "text": "4"},
                    ],
                },
                {"role": "user", "content": "Repeat your answer."},
            ],
        },
    )
    require(
        code == 200 and foreign.get("content"),
        f"visible external thinking continuation failed: {foreign!r}",
    )
    print(
        "Count/usage parity, PDF, tools+schema, high effort and external thinking history: PASS",
        flush=True,
    )
    print(
        "Anthropic count/beta, hidden-thinking continuation, structured output and nullable Responses: PASS",
        flush=True,
    )


def run_pdf(port: int, model: str) -> None:
    pdf = base64.b64encode(
        (ROOT / "dev/tests/fixtures/documents/plain.pdf").read_bytes()
    ).decode()
    code, document = request(
        port,
        "POST",
        "/v1/messages",
        {
            "model": model,
            "max_tokens": 64,
            "thinking": {"type": "disabled"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": pdf,
                            },
                        },
                        {"type": "text", "text": "Briefly describe the page."},
                    ],
                }
            ],
        },
    )
    require(
        code == 200 and document.get("content"), f"PDF generation failed: {document!r}"
    )


JUDGMENT_QUESTION = "What is the approval status of the proposal?"
JUDGMENT_OPTIONS = [
    {"id": "approved", "description": "Approval was explicitly given."},
    {"id": "pending", "description": "Approval has not been given yet."},
    {"id": "rejected", "description": "The proposal was turned down."},
]


def judgment_body(model: str, state: str, **extra) -> dict:
    body = {
        "id": "smoke",
        "model": model,
        "state": state,
        "question": JUDGMENT_QUESTION,
        "options": JUDGMENT_OPTIONS,
    }
    body.update(extra)
    return body


def filler(nonce: str, label: str, items: int) -> str:
    """Distinct bulk evidence: the label recurs in every item, so two fillers
    share no reusable prefix."""
    return " ".join(
        f"Appendix {label} item {index} of request {nonce} records routine "
        "correspondence that has no bearing on the decision."
        for index in range(items)
    )


def runtime_status(port: int) -> dict:
    code, status = request(port, "GET", "/status")
    require(code == 200, f"status read failed with HTTP {code}")
    return status


def counters(port: int) -> dict:
    status = runtime_status(port)
    return {
        "submitted": status["requests"]["submitted"],
        "cancelled": status["requests"]["cancelled"],
        "failed": status["requests"]["failed"],
        "reused_tokens": status["cache"]["reused_tokens"],
        "restarts": status["transport"]["restarts"],
    }


def wait_for_timeout_cleanup(port: int, before: dict) -> None:
    limit = time.monotonic() + 120
    while True:
        after = runtime_status(port)
        require(
            after["instance"] == before["instance"]
            and after["transport"]["restarts"] == 0
            and after["ready"]
            and after["metal"]["healthy"],
            "scoring timeout destabilized the runtime",
        )
        delta = {
            key: after["requests"][key] - before["requests"][key]
            for key in ("submitted", "completed", "cancelled", "timed_out", "failed")
        }
        # Whether the frontend's cancel or the native deadline finishes it, the
        # engine counts a request its deadline ended timed out, and only so.
        require(
            delta["submitted"] == 1
            and delta["completed"] == delta["cancelled"] == delta["failed"] == 0
            and delta["timed_out"] in (0, 1),
            f"score did not end timed out exactly once: {delta!r}",
        )
        if delta["timed_out"] and after["transport"]["pending"] == 0:
            return
        require(time.monotonic() < limit, "scoring timeout cleanup did not finish")
        time.sleep(0.5)


def run_judgments(port: int, model: str, nonce: str) -> None:
    approved = (
        "Minutes of the review board: the board voted unanimously to approve "
        f"the proposal and entered the approval in the register. Request {nonce}."
    )
    code, judgment = request(
        port, "POST", "/v1/judgments", judgment_body(model, approved)
    )
    require(code == 200, f"judgment failed with HTTP {code}: {judgment!r}")
    ids, logits = judgment["option_ids"], judgment["option_logits"]
    probabilities = judgment["probabilities"]
    require(
        len(ids) == len(logits) == len(probabilities) == len(JUDGMENT_OPTIONS),
        f"judgment returned a ragged score: {judgment!r}",
    )
    require(
        abs(sum(probabilities) - 1.0) < 1e-6,
        f"judgment probabilities are not normalized: {probabilities!r}",
    )
    best = ids[max(range(len(ids)), key=probabilities.__getitem__)]
    require(
        best == "approved",
        f"judgment scored the wrong option: {dict(zip(ids, probabilities))}",
    )
    require(
        len(judgment["prompt_sha256"]) == 64
        and len(judgment["answer_token_ids"]) == len(ids)
        and judgment["prompt_version"] == "direct-options-v1",
        f"judgment provenance is incomplete: {judgment!r}",
    )
    usage = judgment["usage"]
    require(
        usage["completion_tokens"] == 0 and usage["prompt_tokens"] > 0,
        f"scoring generated tokens: {usage!r}",
    )
    print("judgments scoring: PASS", flush=True)

    code, systemone = request(
        port,
        "POST",
        "/v1/systemone",
        {
            "model": model,
            "state": {"message": f"I was charged twice. Fix this today. {nonce}"},
            "questions": {
                "billing": {
                    "type": "noul",
                    "instructions": "Is this message about billing?",
                },
                "department": {
                    "type": "choice",
                    "instructions": "Which team should handle this?",
                    "criteria": {"billing": None, "technical": None, "sales": None},
                },
                "urgency": {
                    "type": "score",
                    "instructions": "How urgent is the request?",
                    "criteria": ["No urgency", "This week", "Today"],
                },
                "sole": {"type": "choice", "criteria": {"only": None}},
            },
        },
    )
    require(code == 200, f"System One failed with HTTP {code}: {systemone!r}")
    answers = systemone["answers"]
    require(
        answers["billing"]["noul"] > 0.5,
        f"System One missed the billing topic: {answers['billing']!r}",
    )
    require(
        answers["department"]["choice"] == "billing",
        f"System One routed to the wrong team: {answers['department']!r}",
    )
    require(
        answers["urgency"]["score"] >= 1.0,
        f"System One under-scored an urgent request: {answers['urgency']!r}",
    )
    require(
        answers["sole"]["choice"] == "only" and answers["sole"]["confidence"] == 1.0,
        f"a singleton domain did not answer itself: {answers['sole']!r}",
    )
    require(
        systemone["usage"]["output_tokens"] == 0,
        f"System One generated tokens: {systemone['usage']!r}",
    )
    print("system one answers: PASS", flush=True)

    shared = judgment_body(model, f"{approved} {filler(nonce, 'reuse', 200)}")
    code, cold = request(port, "POST", "/v1/judgments", shared, timeout=300)
    require(code == 200, f"cold scored prompt failed with HTTP {code}: {cold!r}")
    before = counters(port)
    code, warm = request(port, "POST", "/v1/judgments", shared, timeout=300)
    require(code == 200, f"repeated scored prompt failed with HTTP {code}: {warm!r}")
    after = counters(port)
    prompt_tokens = warm["usage"]["prompt_tokens"]
    reused = after["reused_tokens"] - before["reused_tokens"]
    require(
        cold["usage"]["prompt_tokens"] == prompt_tokens,
        "the repeated scored prompt changed length",
    )
    # The tail below the last reusable block boundary is always recomputed.
    require(
        reused * 10 >= prompt_tokens * 9,
        f"scoring reused only {reused} of {prompt_tokens} prompt tokens",
    )
    print(f"judgments cache reuse: PASS ({reused}/{prompt_tokens})", flush=True)

    outcomes = {}
    quiet = counters(port)

    def score() -> None:
        outcomes["score"] = request(
            port,
            "POST",
            "/v1/judgments",
            judgment_body(model, f"{approved} Concurrent."),
            timeout=300,
        )

    def chat() -> None:
        outcomes["chat"] = request(
            port,
            "POST",
            "/v1/chat/completions",
            chat_body(model, f"Reply with one short word. Concurrent {nonce}."),
            timeout=300,
        )

    workers = [threading.Thread(target=score), threading.Thread(target=chat)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(300)
    require(len(outcomes) == 2, "a concurrent scoring/chat request did not finish")
    score_code, scored = outcomes["score"]
    chat_code, chatted = outcomes["chat"]
    require(score_code == 200, f"concurrent scoring failed: {scored!r}")
    require(chat_code == 200, f"concurrent chat failed: {chatted!r}")
    require(
        scored["usage"]["completion_tokens"] == 0,
        f"concurrent scoring generated tokens: {scored['usage']!r}",
    )
    require(
        chatted["usage"]["completion_tokens"] > 0,
        f"concurrent chat generated nothing: {chatted['usage']!r}",
    )
    mixed = counters(port)
    require(
        mixed["failed"] == quiet["failed"] and mixed["restarts"] == 0,
        f"mixed scoring and chat destabilized the runtime: {quiet!r} -> {mixed!r}",
    )
    print("mixed scoring and chat: PASS", flush=True)

    code, long_score = request(
        port,
        "POST",
        "/v1/judgments",
        judgment_body(model, filler(nonce, "warm", 250)),
        timeout=300,
    )
    require(code == 200, f"long scored prompt failed with HTTP {code}: {long_score!r}")
    forward = long_score["forward_seconds"]
    require(forward > 0.5, f"prefill is too fast to cancel: {forward:.2f}s")
    before = runtime_status(port)
    started = time.monotonic()
    code, timed_out = request(
        port,
        "POST",
        "/v1/judgments",
        judgment_body(model, filler(nonce, "stop", 250), timeout=forward / 3),
        timeout=300,
    )
    elapsed = time.monotonic() - started
    require(
        code == 504 and timed_out.get("error", {}).get("code") == "request_timeout",
        f"expected a scoring timeout, got HTTP {code}: {timed_out!r}",
    )
    require(
        elapsed < forward,
        f"the deadline did not cut prefill short: {elapsed:.2f}s of {forward:.2f}s",
    )
    require(
        timed_out.get("error", {}).get("code") == "request_timeout",
        f"504 did not identify a request timeout: {timed_out!r}",
    )
    wait_for_timeout_cleanup(port, before)
    code, recovered = request(
        port, "POST", "/v1/judgments", judgment_body(model, approved)
    )
    require(
        code == 200 and recovered["usage"]["completion_tokens"] == 0,
        f"scoring did not recover after timeout: {recovered!r}",
    )
    after = runtime_status(port)
    require(
        after["instance"] == before["instance"] and after["transport"]["restarts"] == 0,
        "scoring recovery replaced the runtime",
    )
    print(f"judgments timeout recovery: PASS (504 after {elapsed:.2f}s)", flush=True)


# What a persistent cache keeps under its --cache-dir, one directory per
# namespace (runtime/engine/CacheDirectory.cpp): the tier's files, and of a
# model with sliding-window layers (Inkling-2-Mini, Flint) the KV pages'
# window parts in a pair of their own, the lock, and while a process serves
# or a start is on probation, a mark of that.
CACHE_NAMESPACE = re.compile(r"[0-9a-f]{1,64}")
CACHE_FILES = {"kv.slots", "kv.records", "state.slots", "state.records"}
WINDOW_FILES = {"kv-window.slots", "kv-window.records"}


@contextlib.contextmanager
def serving(arguments, **options):
    """A ready RealServer of arguments with these options, whose log's tail
    is printed when anything fails while it serves; closed afterwards."""
    server = RealServer(arguments, **options)
    try:
        validate_status(
            server.wait_ready(arguments.startup_timeout), arguments.kv_format
        )
        yield server
    except Exception:
        print(server.tail(), file=sys.stderr)
        raise
    finally:
        server.close()


def require_closed_cache(root: Path) -> None:
    """The one cache under root is as a clean close leaves it: a 0700
    namespace directory of the tier's files, a windowed model's window pair
    whole or not at all, and a lock nobody holds, without a mark of serving
    or probation."""
    entries = sorted(root.iterdir())
    require(
        len(entries) == 1
        and CACHE_NAMESPACE.fullmatch(entries[0].name) is not None
        and entries[0].is_dir(),
        f"the cache directory holds {[entry.name for entry in entries]}",
    )
    directory = entries[0]
    mode = stat.S_IMODE(directory.stat().st_mode)
    require(mode == 0o700, f"the cache namespace has mode {mode:o}")
    names = {path.name for path in directory.iterdir()}
    require(
        names - WINDOW_FILES == CACHE_FILES | {"lock"}
        and names & WINDOW_FILES in (set(), WINDOW_FILES),
        f"the closed cache holds {sorted(names)}",
    )
    with (directory / "lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SmokeFailure("a stopped server still holds the cache lock") from None


def run_persistent_cache(arguments) -> None:
    """A conversation's prefix across a clean restart, in a fresh cache
    directory: the first server answers a prompt deep enough for its restore
    point to be written, and stops; the second takes the point back, and the
    conversation's next turn restores the prompt from disk. Each stop must
    close the cache cleanly."""
    nonce = uuid.uuid4().hex
    conversation = chat_body(
        arguments.model,
        f"{filler(nonce, 'persistent', 100)} Reply with one short word.",
    )
    with tempfile.TemporaryDirectory(prefix="splash-persistent-cache-") as directory:
        root = Path(directory)
        with serving(arguments, cache_dir=root) as server:
            status = runtime_status(server.port)
            disk = status["disk"]
            require(
                disk["persistent"] and disk["taken_back"]["states"] == 0,
                f"a fresh persistent cache started with {disk!r}",
            )
            conversation["max_completion_tokens"] = output_limit(
                32, reasoning_switch(status)
            )
            code, answer = request(
                server.port, "POST", "/v1/chat/completions", conversation, timeout=300
            )
            require(code == 200, f"the first turn failed with HTTP {code}: {answer!r}")
            prompt_tokens = answer["usage"]["prompt_tokens"]
            points = runtime_status(server.port)["disk"]["write_behind"]
            require(
                points["waiting"] + points["durable"] >= 1,
                f"the first turn left no restore point to write: {points!r}",
            )
            server.stop()
        require_closed_cache(root)
        conversation["messages"] += [
            {
                "role": "assistant",
                "content": answer["choices"][0]["message"]["content"],
            },
            {"role": "user", "content": "Reply with one more short word."},
        ]
        with serving(arguments, cache_dir=root) as server:
            before = runtime_status(server.port)
            taken = before["disk"]["taken_back"]
            require(
                taken["states"] >= 1
                and taken["kv_blocks"] >= 1
                and taken["left_behind"] == 0,
                f"the restart took back {taken!r}",
            )
            code, reply = request(
                server.port, "POST", "/v1/chat/completions", conversation, timeout=300
            )
            require(code == 200, f"the next turn failed with HTTP {code}: {reply!r}")
            after = runtime_status(server.port)
            states = after["state"]["disk_hits"] - before["state"]["disk_hits"]
            restored = (
                after["cache"]["kv_disk_hit_tokens"]
                - before["cache"]["kv_disk_hit_tokens"]
            )
            reused = after["cache"]["reused_tokens"] - before["cache"]["reused_tokens"]
            require(states >= 1, "the next turn restored no state from disk")
            # Its usage says so: the state it resumed from was the SSD cache's.
            details = reply["usage"]["prompt_tokens_details"]
            require(
                details["state_source"] == "disk" and not details["lost_state"],
                f"the next turn's usage said {details!r}",
            )
            # The tail past the restore point's block boundary is recomputed.
            require(
                min(restored, reused) * 10 >= prompt_tokens * 9,
                f"the next turn restored {restored} and reused {reused} of the "
                f"first turn's {prompt_tokens} prompt tokens",
            )
            server.stop()
        require_closed_cache(root)
    print(
        f"persistent cache restart: PASS ({restored}/{prompt_tokens} from disk)",
        flush=True,
    )


def add_server_arguments(parser):
    parser.add_argument("--binary", type=Path, default=ROOT / "build/splash")
    parser.add_argument(
        "--model-root",
        type=Path,
        help="installed model root (target, draft and tokenizer)",
    )
    parser.add_argument("--model", type=serve_options.parse_model_id, required=True)
    parser.add_argument("--max-context", type=int)
    parser.add_argument("--max-memory")
    parser.add_argument("--max-cache-disk")
    parser.add_argument(
        "--ple-memory",
        help="serve Qwen3.8-Flash-Next's PLE table from its GGUF through a row "
        "cache of this size (splash serve --ple-memory)",
    )
    parser.add_argument(
        "--expert-memory",
        help="serve a MoE model's routed experts from RAM slots of this size "
        "in all, reading the others from the SSD (splash serve "
        "--expert-memory); a size that holds every expert loads them whole",
    )
    parser.add_argument(
        "--verify-rows",
        choices=("auto", "all"),
        help="the rows of each draft block decode verifies (splash serve "
        "--verify-rows); a MoE model's greedy output repeats only with all",
    )
    parser.add_argument(
        "--max-concurrent-requests",
        type=int,
        help="the requests the engine runs at once (splash serve "
        "--max-concurrent-requests)",
    )
    parser.add_argument("--max-image-pixels", type=int)
    parser.add_argument(
        "--kv-format", choices=("int8", "bf16", "nvfp4"), default="int8"
    )
    parser.add_argument(
        "--cached-states",
        choices=("int8", "exact"),
        help="the format of cached recurrent states (splash serve "
        "--cached-states); exact restores a state as it ran",
    )
    parser.add_argument("--startup-timeout", type=float, default=1800)


def resolve_server_arguments(arguments):
    """Serve --model-root, or else the selection link of --model."""
    if arguments.model_root is None:
        arguments.model_root = model_artifacts.selection_link(
            model_artifacts.MODELS, arguments.model
        )
    return arguments


def hold_model_root(arguments):
    """Serve every server this process starts, and its tokenizer, from one
    assembly, which installations keep while it is held, between servers
    too: point arguments.model_root at the assembly it links now, held until
    the process exits by arguments.held_record."""
    arguments.model_root, arguments.held_record = assembly.hold(arguments.model_root)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_server_arguments(parser)
    parser.add_argument(
        "--persistent-cache",
        action="store_true",
        help="instead of the smoke, check a conversation's prefix across a clean "
        "restart of a server with --persistent-cache in a fresh cache directory",
    )
    arguments = parser.parse_args(argv)
    if arguments.persistent_cache and arguments.max_cache_disk == "0":
        parser.error(
            "--persistent-cache needs the SSD cache --max-cache-disk 0 turns off"
        )
    return resolve_server_arguments(arguments)


def main(argv=None) -> int:
    arguments = parse_args(argv)
    hold_model_root(arguments)
    if arguments.persistent_cache:
        run_persistent_cache(arguments)
        return 0
    with serving(arguments) as server:
        run(server.port, arguments.model)
        validate_status(request(server.port, "GET", "/status")[1], arguments.kv_format)
    print("http smoke: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

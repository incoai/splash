"""Transcription server for Cohere Transcribe 2: an OpenAI-compatible
`/v1/audio/transcriptions` endpoint backed by the engine's `asr-native`
process, plus the model listing and probes clients expect.

Audio is decoded to 16 kHz mono float32 and split the way the model's
feature extractor chunks long recordings; each chunk is one native request,
and the transcripts are joined in the prompt's language (no space between
chunks for Chinese and Japanese). The native process loads the model once and
transcribes synchronously, one chunk at a time.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import select
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from install.models import ModelError

from . import alignment as word_alignment
from . import diagnostics, serve_record, unix_socket
from .errors import APIError
from .http_security import (
    OriginRefused,
    RefusedOriginLog,
    authenticate,
    socket_hosts,
    validate_headers,
)

LANGUAGES = (
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)
NO_SPACE_LANGUAGES = frozenset({"ja", "zh"})
TRANSCRIPT_MODES = ("verbatim", "clean")
SAMPLING_RATE = 16000
MAX_AUDIO_CLIP_SECONDS = 35
OVERLAP_CHUNK_SECONDS = 5
MIN_ENERGY_WINDOW_SAMPLES = 1600
MAX_CHUNK_SAMPLES = MAX_AUDIO_CLIP_SECONDS * SAMPLING_RATE
MAX_RESPONSE_FORMATS = {"json", "text", "verbose_json", "srt", "vtt"}
ENGINE_TIMEOUT_SECONDS = 600.0


class EngineClient:
    """One loaded `asr-native` process, requests serialized."""

    def __init__(self, binary, model_root):
        self._lock = threading.Lock()
        self._closed = False
        self.model_root = Path(model_root)
        try:
            self._process = subprocess.Popen(
                [str(binary), "asr-native", str(model_root)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError as error:
            raise ModelError(f"cannot start transcription engine: {error}") from None
        self._stderr = threading.Thread(
            target=diagnostics.relay_engine_lines,
            args=(self._process.stderr,),
            name="splash-asr-stderr",
            daemon=True,
        )
        self._stderr.start()
        try:
            ready = json.loads(
                self._read_frame(time.monotonic() + ENGINE_TIMEOUT_SECONDS)
            )
            if ready != {"ready": True}:
                raise RuntimeError(f"engine sent unexpected ready frame: {ready!r}")
        except Exception as error:
            self.close(kill=True)
            raise ModelError(
                f"transcription engine failed to load the model: {error}"
            ) from None

    @property
    def pid(self):
        return self._process.pid

    def alive(self):
        return not self._closed and self._process.poll() is None

    def _read_exact(self, count, deadline):
        chunks = []
        fd = self._process.stdout.fileno()
        while count > 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("transcription engine timed out")
            ready, _, _ = select.select([fd], [], [], min(remaining, 1.0))
            if not ready:
                if self._process.poll() is not None:
                    raise RuntimeError("transcription engine exited")
                continue
            chunk = self._process.stdout.read(count)
            if not chunk:
                raise RuntimeError("transcription engine exited")
            chunks.append(chunk)
            count -= len(chunk)
        return b"".join(chunks)

    def _read_frame(self, deadline):
        length = struct.unpack("<I", self._read_exact(4, deadline))[0]
        if length > 16 * 1024 * 1024:
            raise RuntimeError("transcription engine sent an oversized response")
        return self._read_exact(length, deadline).decode("utf-8")

    def transcribe(
        self,
        samples,
        language,
        transcript_mode,
        max_new_tokens=0,
        *,
        alignment=False,
        decode=True,
    ):
        """Transcribes one chunk. Returns its text, or with `alignment=True`
        a dict with text, tokens and the alignment heads' logits: `log_probs`
        [encoder frames][classes] and `boundary_logits` [spectrogram frames][2].
        `decode=False` runs the encoder and alignment heads only (forced
        alignment)."""
        with self._lock:
            if self._closed or self._process.poll() is not None:
                raise APIError(
                    503,
                    "transcription engine is not running",
                    "runtime_unavailable",
                )
            options = {"transcript_mode": transcript_mode}
            if language is not None:
                options["language"] = language
            if max_new_tokens:
                options["max_new_tokens"] = int(max_new_tokens)
            if alignment:
                options["alignment"] = True
            if not decode:
                options["decode"] = False
            encoded = json.dumps(options, separators=(",", ":")).encode("utf-8")
            audio = np.ascontiguousarray(samples, dtype="<f4").tobytes()
            header = struct.pack("<II", len(encoded), len(samples))
            deadline = time.monotonic() + ENGINE_TIMEOUT_SECONDS
            try:
                self._write_all(header + encoded + audio, deadline)
                response = json.loads(self._read_frame(deadline))
                alignment_logits = None
                if alignment and "error" not in response and "alignment" in response:
                    meta = response["alignment"]
                    frames = int(meta["frames"])
                    classes = int(meta["classes"])
                    boundary_frames = int(meta["boundary_frames"])
                    if (
                        frames <= 0
                        or boundary_frames <= 0
                        or classes <= 0
                        or frames > 4096
                        or boundary_frames > 30000
                        or classes > 65536
                    ):
                        raise RuntimeError("engine sent invalid alignment shapes")
                    expected = frames * classes * 4 + boundary_frames * 2 * 4
                    length = struct.unpack("<I", self._read_exact(4, deadline))[0]
                    if length != expected:
                        raise RuntimeError(
                            "engine sent an unexpected alignment frame size"
                        )
                    raw = self._read_exact(length, deadline)
                    values = np.frombuffer(raw, dtype="<f4")
                    alignment_logits = {
                        "frames": frames,
                        "classes": classes,
                        "boundary_frames": boundary_frames,
                        "log_probs": np.array(
                            values[: frames * classes], dtype=np.float32
                        ).reshape(frames, classes),
                        "boundary_logits": np.array(
                            values[frames * classes :], dtype=np.float32
                        ).reshape(boundary_frames, 2),
                    }
            except TimeoutError:
                self.close(kill=True)
                raise APIError(
                    504, "transcription timed out", "request_timeout"
                ) from None
            except Exception as error:
                self.close(kill=True)
                raise APIError(
                    503,
                    f"transcription engine failed: {error}",
                    "runtime_unavailable",
                ) from None
            if "error" in response:
                raise APIError(400, str(response["error"]), "invalid_request_error")
            if not alignment:
                return response.get("text", "")
            return {
                "text": response.get("text", ""),
                "tokens": response.get("tokens", []),
                "alignment": alignment_logits,
            }

    def _write_all(self, payload, deadline):
        fd = self._process.stdin.fileno()
        view = memoryview(payload)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("transcription engine timed out")
            _, ready, _ = select.select([], [fd], [], min(remaining, 1.0))
            if not ready:
                if self._process.poll() is not None:
                    raise RuntimeError("transcription engine exited")
                continue
            written = self._process.stdin.write(view)
            if not written:
                raise RuntimeError("transcription engine closed its input")
            view = view[written:]

    def close(self, kill=False):
        if self._closed:
            return
        self._closed = True
        process = getattr(self, "_process", None)
        if process is None:
            return
        with contextlib.suppress(OSError):
            process.stdin.close()
        if process.poll() is None:
            if kill:
                process.kill()
            else:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=2)
        with contextlib.suppress(OSError):
            process.stdout.close()


def _is_chinese_or_japanese_char(char):
    code = ord(char)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
        or 0x2F800 <= code <= 0x2FA1F
        or 0x3040 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
        or 0xFF66 <= code <= 0xFF9F
    )


def _is_chinese_or_japanese_script(text):
    letters = [char for char in text if unicodedata.category(char).startswith("L")]
    return 2 * sum(_is_chinese_or_japanese_char(char) for char in letters) > len(
        letters
    )


def split_audio_chunks(samples):
    """Splits long audio at quiet points into chunks of at most 35 seconds, as
    the model's feature extractor does (energy over 100 ms windows within the
    last 5 seconds before each 35 s boundary)."""
    total = len(samples)
    if total <= MAX_CHUNK_SAMPLES:
        return [samples]
    chunks = []
    index = 0
    while index < total:
        if index + MAX_CHUNK_SAMPLES >= total:
            chunks.append(samples[index:total])
            break
        boundary_context = OVERLAP_CHUNK_SECONDS * SAMPLING_RATE
        search_start = max(index, index + MAX_CHUNK_SAMPLES - boundary_context)
        search_end = min(index + MAX_CHUNK_SAMPLES, total)
        if search_end <= search_start:
            split = index + MAX_CHUNK_SAMPLES
        else:
            segment = samples[search_start:search_end]
            if len(segment) <= MIN_ENERGY_WINDOW_SAMPLES:
                split = (search_start + search_end) // 2
            else:
                quietest_index = 0
                minimum_energy = math.inf
                for offset in range(
                    0,
                    len(segment) - MIN_ENERGY_WINDOW_SAMPLES + 1,
                    MIN_ENERGY_WINDOW_SAMPLES,
                ):
                    window = segment[offset : offset + MIN_ENERGY_WINDOW_SAMPLES]
                    energy = float(np.sqrt(np.mean(window * window)))
                    if energy < minimum_energy:
                        minimum_energy = energy
                        quietest_index = offset
                split = search_start + quietest_index
        split = max(index + 1, min(split, total))
        chunks.append(samples[index:split])
        index = split
    return chunks


def join_chunk_transcripts(texts, language):
    non_empty = [text.strip() for text in texts if text and text.strip()]
    if not non_empty:
        return ""
    if len(non_empty) == 1:
        return non_empty[0]
    separator = (
        ""
        if language in NO_SPACE_LANGUAGES
        or (language is None and _is_chinese_or_japanese_script(" ".join(non_empty)))
        else " "
    )
    parts = [non_empty[0].rstrip()] + non_empty[1:]
    return separator.join(parts)


def _decode_pcm_wave(data):
    """Decodes PCM integer or float32 WAV bytes to mono float32 at its rate;
    None when the bytes are not a WAV this reader handles."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    position = 12
    fmt = None
    payload = None
    while position + 8 <= len(data):
        chunk_id = data[position : position + 4]
        size = struct.unpack("<I", data[position + 4 : position + 8])[0]
        position += 8
        if chunk_id == b"fmt ":
            fmt = data[position : position + size]
        elif chunk_id == b"data":
            payload = data[position : position + size]
            break
        position += size + (size & 1)
        if size == 0xFFFFFFFF:
            break
    if fmt is None or payload is None or len(fmt) < 16:
        return None
    tag, channels, rate, _, block_align, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == 0xFFFE and len(fmt) >= 26:
        # WAVE_FORMAT_EXTENSIBLE: the subformat GUID's first two bytes are
        # the format code (1 PCM, 3 IEEE float).
        tag = struct.unpack("<H", fmt[24:26])[0]
    if channels < 1 or rate <= 0:
        return None
    bytes_per_sample = bits // 8
    if (
        bits % 8
        or bytes_per_sample == 0
        or block_align != channels * bytes_per_sample
        or len(payload) % block_align
    ):
        return None
    if tag == 3 and bits == 32:
        samples = np.frombuffer(payload, dtype="<f4").astype(np.float32)
    elif tag == 1 and bits == 8:
        samples = (
            np.frombuffer(payload, dtype=np.uint8).astype(np.float32) - 128.0
        ) / 128.0
    elif tag == 1 and bits == 16:
        samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
    elif tag == 1 and bits == 24:
        raw = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
        values = np.where(values & 0x800000, values - 0x1000000, values).astype(
            np.float32
        )
        samples = values / 8388608.0
    elif tag == 1 and bits == 32:
        samples = np.frombuffer(payload, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        return None
    usable = (len(samples) // channels) * channels
    if usable == 0:
        return np.zeros(0, dtype=np.float32), rate
    samples = samples[:usable].reshape(-1, channels).mean(axis=1).astype(np.float32)
    return samples, rate


def _convert_with_afconvert(data, suffix):
    with tempfile.TemporaryDirectory(prefix="splash-asr-audio-") as scratch:
        source = Path(scratch) / ("input" + suffix)
        destination = Path(scratch) / "output.wav"
        source.write_bytes(data)
        result = subprocess.run(
            [
                "/usr/bin/afconvert",
                "-f",
                "WAVE",
                "-d",
                "LEF32@16000",
                "-c",
                "1",
                str(source),
                str(destination),
            ],
            capture_output=True,
        )
        if result.returncode != 0 or not destination.exists():
            return None
        return _decode_pcm_wave(destination.read_bytes())


def decode_audio(data, filename):
    """Decodes uploaded audio bytes to 16 kHz mono float32, the model's input."""
    if not data:
        raise APIError(400, "audio file is empty")
    suffix = Path(filename or "").suffix.lower()
    if suffix not in {
        ".wav",
        ".wave",
        ".mp3",
        ".m4a",
        ".mp4",
        ".flac",
        ".aiff",
        ".aif",
        ".caf",
        ".ogg",
    }:
        suffix = ".wav"
    decoded = None
    if suffix in {".wav", ".wave"}:
        decoded = _decode_pcm_wave(data)
        converted = None
        if decoded is not None:
            samples, rate = decoded
            if rate == SAMPLING_RATE:
                return samples
        converted = _convert_with_afconvert(data, suffix)
        if converted is not None:
            samples, rate = converted
            if rate == SAMPLING_RATE:
                return samples
    else:
        converted = _convert_with_afconvert(data, suffix)
        if converted is not None:
            samples, rate = converted
            if rate == SAMPLING_RATE:
                return samples
    # Some encoders write WAV inside a generic upload name, or vice versa.
    for candidate in (".wav", ".mp3", ".m4a", ".flac"):
        if candidate == suffix:
            continue
        converted = _convert_with_afconvert(data, candidate)
        if converted is not None:
            samples, rate = converted
            if rate == SAMPLING_RATE:
                return samples
    raise APIError(400, "unsupported or unreadable audio file")


def parse_multipart(content_type, body):
    if not content_type or not content_type.lower().startswith("multipart/form-data"):
        raise APIError(415, "Content-Type must be multipart/form-data")
    match = re.search(r'boundary=("?)([^";]+)\1', content_type, re.IGNORECASE)
    if not match:
        raise APIError(400, "multipart/form-data has no boundary")
    boundary = b"--" + match.group(2).encode("latin1")
    fields = {}
    files = {}
    for part in body.split(boundary)[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        elif part.startswith(b"\n"):
            part = part[1:]
        head, separator, content = part.partition(b"\r\n\r\n")
        if not separator:
            head, separator, content = part.partition(b"\n\n")
        if not separator:
            continue
        if content.endswith(b"\r\n"):
            content = content[:-2]
        elif content.endswith(b"\n"):
            content = content[:-1]
        headers = {}
        for line in head.splitlines():
            if b":" in line:
                key, value = line.split(b":", 1)
                headers[key.decode("latin1").strip().lower()] = value.decode(
                    "utf-8", "replace"
                ).strip()
        disposition = headers.get("content-disposition", "")
        name_match = re.search(r'name="([^"]*)"', disposition)
        if not name_match:
            continue
        name = name_match.group(1)
        filename_match = re.search(r'filename="([^"]*)"', disposition)
        if filename_match:
            files[name] = (
                filename_match.group(1),
                headers.get("content-type"),
                content,
            )
        else:
            fields.setdefault(name, []).append(content.decode("utf-8", "replace"))
    return fields, files


def _openai_error(status, message, code, kind="invalid_request_error"):
    return {
        "error": {
            "message": message,
            "type": kind if status < 500 else "server_error",
            "param": None,
            "code": code,
        }
    }


class TranscribeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    methods = "GET, HEAD, POST, OPTIONS"

    def log_message(self, format, *args):
        pass

    def _route_public(self):
        return self.path in {"/health", "/ready"}

    def _validate_request(self, public=False):
        self._allow_origin = None
        allowed_hosts = self.server.allowed_hosts | socket_hosts(
            self.connection.getsockname()
        )
        try:
            self._allow_origin = validate_headers(
                self.headers, allowed_hosts, self.server.allowed_origins
            )
            if not public:
                authenticate(self.headers, self.server.api_key)
        except OriginRefused as error:
            self.server.refused_origins.report(error.origin)
            self._send_error_json(error)
            return False
        except APIError as error:
            self._send_error_json(error)
            return False
        return True

    def _send(self, status, body, content_type="application/json"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        if self._allow_origin:
            self.send_header("Access-Control-Allow-Origin", self._allow_origin)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status, payload):
        self._send(status, json.dumps(payload, ensure_ascii=False), "application/json")

    def _send_error_json(self, error):
        status = error.status
        code = error.code
        self._send_json(
            status,
            _openai_error(status, error.message, code),
        )

    def do_OPTIONS(self):
        if not self._validate_request(public=True):
            return
        self.send_response(204)
        self.send_header("Allow", self.methods)
        if self._allow_origin is not None:
            self.send_header("Access-Control-Allow-Origin", self._allow_origin)
            self.send_header("Access-Control-Allow-Methods", self.methods)
            requested = self.headers.get("Access-Control-Request-Headers")
            if requested is not None and requested.isprintable():
                self.send_header("Access-Control-Allow-Headers", requested)
            self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._validate_request(public=self._route_public()):
            return
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if path == "/ready":
            ready = self.server.backend.alive()
            self._send_json(
                200 if ready else 503, {"status": "ready" if ready else "unavailable"}
            )
            return
        if path == "/status":
            self._send_json(200, self.server.status_payload())
            return
        if path == "/metrics":
            ready = 1 if self.server.backend.alive() else 0
            body = f"# TYPE splash_asr_ready gauge\nsplash_asr_ready {ready}\n"
            self._send(200, body, "text/plain; version=0.0.4; charset=utf-8")
            return
        if path == "/v1/models":
            names = [self.server.model_name, *self.server.served_model_names]
            data = [self._model_entry(name) for name in dict.fromkeys(names)]
            self._send_json(200, {"object": "list", "data": data})
            return
        model_prefix = "/v1/models/"
        if path.startswith(model_prefix):
            name = unquote(path[len(model_prefix) :])
            names = {self.server.model_name, *self.server.served_model_names}
            if name not in names:
                self._send_error_json(
                    APIError(404, "model not found", "model_not_found")
                )
            else:
                self._send_json(200, self._model_entry(name))
            return
        if path in {"/", "/index.html"}:
            self._send_json(
                200,
                {
                    "object": "splash.asr",
                    "model": self.server.model_name,
                    "endpoint": "/v1/audio/transcriptions",
                },
            )
            return
        self._send_error_json(APIError(404, "not found", "not_found"))

    def _model_entry(self, name):
        return {
            "id": name,
            "object": "model",
            "created": 0,
            "owned_by": "splash",
            "context_length": 512,
            "max_model_len": 512,
            "vision": False,
            "input_modalities": ["audio"],
            "limits": {
                "request_bytes": self.server.max_request_bytes,
                "audio_seconds": MAX_AUDIO_CLIP_SECONDS,
            },
        }

    def _read_body(self):
        if self.headers.get_all("Transfer-Encoding"):
            raise APIError(400, "transfer encoding is not supported")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1:
            raise APIError(400, "exactly one Content-Length header is required")
        try:
            length = int(lengths[0])
        except ValueError:
            raise APIError(400, "invalid Content-Length header") from None
        if length <= 0:
            raise APIError(400, "request body must not be empty")
        if length > self.server.max_request_bytes:
            raise APIError(
                413,
                f"request body is {length} bytes; limit is "
                f"{self.server.max_request_bytes} bytes (--max-request-size)",
                "request_too_large",
            )
        body = bytearray()
        self.connection.settimeout(30.0)
        try:
            while len(body) < length:
                chunk = self.rfile.read1(min(65536, length - len(body)))
                if not chunk:
                    raise APIError(400, "request body ended before Content-Length")
                body.extend(chunk)
        except TimeoutError:
            raise APIError(408, "HTTP I/O timed out", "request_timeout") from None
        return bytes(body)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/v1/audio/transcriptions":
            if not self._validate_request(public=False):
                return
            self._send_error_json(APIError(404, "not found", "not_found"))
            return
        if not self._validate_request(public=False):
            return
        try:
            body = self._read_body()
            content_types = self.headers.get_all("Content-Type", [])
            if len(content_types) != 1:
                raise APIError(415, "Content-Type must be multipart/form-data")
            fields, files = parse_multipart(content_types[0], body)
            self._handle_transcription(fields, files)
        except APIError as error:
            self._send_error_json(error)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            diagnostics.log_unexpected(error)
            self._send_error_json(
                APIError(500, "internal server error", "internal_server_error")
            )

    def _field(self, fields, *names, default=None):
        for name in names:
            if fields.get(name):
                return fields[name][-1]
        return default

    def _timestamp_granularities(self, fields):
        entries = fields.get("timestamp_granularities[]", []) + fields.get(
            "timestamp_granularities", []
        )
        granularities = []
        for entry in entries:
            for value in entry.split(","):
                value = value.strip()
                if not value:
                    continue
                if value not in {"word", "segment"}:
                    raise APIError(
                        400,
                        f"unsupported timestamp granularity {value!r}; expected "
                        "word or segment",
                        "invalid_request_error",
                    )
                if value not in granularities:
                    granularities.append(value)
        return granularities

    def _handle_transcription(self, fields, files):
        model = self._field(fields, "model")
        if model is not None and model not in {
            self.server.model_name,
            *self.server.served_model_names,
        }:
            raise APIError(404, f"model {model!r} is not served", "model_not_found")
        if "file" not in files:
            raise APIError(400, "field 'file' is required", "invalid_request_error")
        filename, _, data = files["file"]
        language = self._field(fields, "language")
        if language in ("", "auto"):
            language = None
        if language is not None and language not in LANGUAGES:
            raise APIError(
                400,
                f"unsupported language {language!r}; expected one of "
                + ", ".join(LANGUAGES),
                "invalid_request_error",
            )
        mode = self._field(
            fields, "transcript_mode", "transcriptMode", default="verbatim"
        )
        if mode not in TRANSCRIPT_MODES:
            raise APIError(
                400,
                "transcript_mode must be 'verbatim' or 'clean'",
                "invalid_request_error",
            )
        response_format = self._field(fields, "response_format", default="json")
        if response_format not in MAX_RESPONSE_FORMATS:
            raise APIError(
                400,
                f"unsupported response_format {response_format!r}; expected json, "
                "text, verbose_json, srt or vtt",
                "invalid_request_error",
            )
        granularities = self._timestamp_granularities(fields)
        forced_text = self._field(fields, "text", "transcript")
        if forced_text is not None and not forced_text.strip():
            raise APIError(
                400,
                "field 'text' must not be empty",
                "invalid_request_error",
            )
        temperature = self._field(fields, "temperature")
        if temperature is not None:
            try:
                value = float(temperature)
            except ValueError:
                value = 1.0
            if value != 0.0:
                raise APIError(
                    400,
                    "only greedy decoding is supported (temperature must be 0)",
                    "invalid_request_error",
                )
        samples = decode_audio(data, filename)
        if len(samples) < 160:
            raise APIError(
                400, "audio is too short to transcribe", "invalid_request_error"
            )
        duration = len(samples) / float(SAMPLING_RATE)
        chunks = split_audio_chunks(samples)
        alignment_needed = bool(
            forced_text is not None
            or granularities
            or response_format in {"srt", "vtt"}
        )
        words = []
        alignment_error = None
        if alignment_needed:
            aligner = self.server.aligner
            if aligner is None:
                raise APIError(
                    503,
                    "word alignment is unavailable: the model was installed without "
                    "its alignment tokenizer",
                    "runtime_unavailable",
                )
            if forced_text is not None:
                text = forced_text.strip()
                results = [
                    self.server.backend.transcribe(
                        chunk,
                        language,
                        mode,
                        alignment=True,
                        decode=False,
                    )
                    for chunk in chunks
                ]
                rows = [result["alignment"] for result in results]
                words, _, alignment_error = aligner.align_text(text, rows, language)
            else:
                results = [
                    self.server.backend.transcribe(
                        chunk, language, mode, alignment=True
                    )
                    for chunk in chunks
                ]
                texts = [result["text"] for result in results]
                text = join_chunk_transcripts(texts, language)
                rows = [result["alignment"] for result in results]
                words, _, alignment_error = aligner.align_chunks(texts, rows, language)
        else:
            texts = [
                self.server.backend.transcribe(chunk, language, mode)
                for chunk in chunks
            ]
            text = join_chunk_transcripts(texts, language)
        diagnostics.print_status(
            "Transcribed · "
            f"{duration:.1f}s audio · {len(text)} chars · {self.server.model_name}"
        )
        if response_format == "text":
            self._send(200, text, "text/plain; charset=utf-8")
            return
        if response_format in {"srt", "vtt"}:
            segments = word_alignment.words_to_segments(words, language)
            if response_format == "srt":
                body = word_alignment.format_srt(segments)
                content_type = "application/x-subrip; charset=utf-8"
            else:
                body = word_alignment.format_vtt(segments)
                content_type = "text/vtt; charset=utf-8"
            self._send(200, body, content_type)
            return
        word_entries = [
            {"word": word, "start": start, "end": end} for word, start, end in words
        ]
        include_words = forced_text is not None or "word" in granularities
        include_segments = (
            "segment" in granularities
            or response_format == "verbose_json"
            and (include_words or granularities)
        )
        if response_format == "verbose_json":
            payload = {
                "task": "transcribe",
                "language": language,
                "duration": round(duration, 3),
                "text": text,
            }
            if include_words:
                payload["words"] = word_entries
            if include_segments:
                payload["segments"] = word_alignment.words_to_segments(words, language)
            if alignment_error is not None:
                payload["alignment_error"] = alignment_error
            self._send_json(200, payload)
        else:
            payload = {"text": text}
            if include_words:
                payload["words"] = word_entries
            if include_segments:
                payload["segments"] = word_alignment.words_to_segments(words, language)
            if alignment_error is not None:
                payload["alignment_error"] = alignment_error
            self._send_json(200, payload)


class TranscribeServer(HTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(
        self,
        address,
        *,
        args,
        backend,
        family,
        allowed_hosts,
        allowed_origins,
        aligner=None,
    ):
        path = unix_socket.path(address[0])
        if path is not None:
            self.address_family = socket.AF_UNIX
            address = path
        self._claim = None
        self.model_name = args.model
        self.served_model_names = tuple(args.served_model_name or ())
        self.max_request_bytes = args.max_request_size
        self.api_key = args.api_key
        self.allowed_hosts = allowed_hosts
        self.allowed_origins = allowed_origins
        self.refused_origins = RefusedOriginLog()
        self.backend = backend
        self.family = family
        self.aligner = aligner
        self.started_at = time.time()
        self.model = args.model
        super().__init__(address, TranscribeHandler, bind_and_activate=False)
        try:
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def server_bind(self):
        if self.address_family == socket.AF_UNIX:
            self._claim = unix_socket.Claim(self.server_address)
            self._claim.bind(self.socket)
            self.server_name = str(self.server_address)
            self.server_port = None
            return
        super().server_bind()

    def server_close(self):
        super().server_close()
        if self._claim is not None:
            self._claim.close()
            self._claim = None

    def status_payload(self):
        backend = self.backend
        return {
            "status": "ready" if backend.alive() else "unavailable",
            "model": self.model_name,
            "family": self.family.name,
            "mode": "transcription",
            "instance": {
                "pid": os.getpid(),
                "started_at": self.started_at,
            },
            "engine": {"pid": backend.pid, "alive": backend.alive()},
        }


def _allowed_hosts(args):
    hosts = {
        host.lower().rstrip(".")
        for host in (
            *(args.allowed_host or ()),
            "localhost",
            "127.0.0.1",
            "::1",
        )
    }
    if args.host not in ("0.0.0.0", "::", ""):
        hosts.add(str(args.host).lower().rstrip("."))
    return hosts


def serve(args, model_root, family):
    """Serve transcription for an installed Cohere Transcribe 2 root; runs
    until interrupted. `model_root` is held by the caller."""
    try:
        aligner = word_alignment.WordAligner(model_root)
    except RuntimeError as error:
        raise ModelError(str(error)) from None
    backend = EngineClient(args.binary, model_root)
    httpd = None
    try:
        # server.main released the shared frontend server's socket before
        # calling this, so the transcription server binds the port alone.
        httpd = TranscribeServer(
            (args.host, args.port),
            args=args,
            backend=backend,
            family=family,
            allowed_hosts=_allowed_hosts(args),
            allowed_origins=frozenset(args.allowed_origin or ()),
            aligner=aligner,
        )
        port = httpd.server_port
        address = f"http://{args.host}:{port}"
        diagnostics.print_status(f"Ready · {args.model} · transcription · {address}")
        serve_record.ready(args.serve_record)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
    finally:
        if httpd is not None:
            with contextlib.suppress(Exception):
                httpd.server_close()
        backend.close()

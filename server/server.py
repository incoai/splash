"""HTTP routing and serving-process startup; each API's handlers live in dialects/."""

import argparse
import atexit
import errno
import io
import ipaddress
import json
import math
import os
import queue
import re
import resource
import secrets
import select
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote

from install import assembly, hub
from install.models import ModelError

from . import (
    dialects,
    json_codec,
    request_fields,
    serve_options,
    serve_record,
    unix_socket,
)
from . import runtime as engine_runtime
from .backend import (
    NativeBackend,
    NativeResult,
    ThinkingEndError,
    thinking_end_tokens,
)
from .chat_templates import ChatTemplateError, ChatTemplates, read_template_file
from .connections import ConnectionSlots, HttpAdmission, RequestBodyReservation
from .constraints import (
    ConstraintFactory,
    TokenizerContractError,
    check_capabilities,
    validate_tokenizer,
)
from .diagnostics import console_stats, log_unexpected, print_request, print_status
from .documents import MAX_PAGES, MAX_PDF_BYTES
from .errors import (
    OPENAI_ERRORS,
    RETRY_STATUSES,
    APIError,
    ErrorDialect,
    RequestValidationError,
    field_error,
    remaining_request_time,
)
from .frontend import Frontend, RequestModelFrontend
from .http_security import (
    OriginRefused,
    RefusedOriginLog,
    authenticate,
    socket_hosts,
    validate_headers,
)
from .images import (
    MAX_ASPECT,
    MAX_IMAGE_BYTES,
    MAX_SOURCE_PIXELS,
)
from .latency import RequestLatency
from .metrics import prometheus_metrics
from .origins import ANY_ORIGIN
from .output import OutputReader, rejected_calls_line, validate_response_content
from .protocol import (
    LEAST_GPU_SHARE_PERCENT,
    MAX_ADAPTER_NAME_BYTES,
    MAX_ADAPTER_PATH_BYTES,
    MAX_IMAGE_SPANS,
    AdapterCommandKind,
)
from .thinking import ThinkingCodec, ThinkingKeyError, load_thinking_key
from .tokenization import load_tokenizer

# Bytes of request bodies held at once, raised to twice --max-request-size so that two
# of the largest requests always fit.
DEFAULT_REQUEST_BODY_BUDGET = 512 * 1024 * 1024
HTTP_IO_TIMEOUT = 30.0
HTTP_UPLOAD_BYTES_PER_SECOND = 512 * 1024
# Seconds. Native events wake a waiting request at once; this only bounds how late a
# client's disconnect is noticed.
CLIENT_DISCONNECT_POLL = 0.1
# Seconds an answered connection waits for its client to close.
ANSWERED_LINGER_SECONDS = 2.0
# macOS starts a process with 256 descriptors, too few for the connection slots; 10240
# is its OPEN_MAX.
DESCRIPTOR_LIMIT = 10240
# Exit status when the engine stays down, so that a supervisor such as launchd can tell
# it from a stop (0) and a failed start (1).
ENGINE_STOPPED_STATUS = os.EX_UNAVAILABLE
SSE_KEEPALIVE_SECONDS = 2.0
# A client gone without a FIN or RST, such as a sleeping Mac, is noticed only by
# keepalive probes.
TCP_KEEPALIVE_OPTIONS = (
    (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
    (socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 30),
    (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10),
    (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3),
)
# Nagle's algorithm would hold each small event until the client had acknowledged the
# one before.
STREAM_TCP_OPTIONS = ((socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),)
ROOT = Path(__file__).parents[1]
CHAT_HTML = Path(__file__).with_name("chat.html").read_bytes()
CHAT_ASSETS = {
    f"/chat-assets/{name}": (Path(__file__).parent / "chat-assets" / name).read_bytes()
    for name in (
        "markdown-it-15.0.2.min.js",
        "highlight-11.12.0.min.js",
        "markdown-links.js",
        "github-11.12.0.min.css",
        "github-dark-11.12.0.min.css",
    )
}
FAVICON_SVG = Path(__file__).with_name("favicon.svg").read_bytes()


def _content_length(value):
    """None when the value is not a decimal count, or is too long for int()."""
    if not value.isascii() or not value.isdigit():
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _normalize_path(raw_path):
    """Decode and resolve the path, so all spellings of a route are treated alike."""
    decoded = unquote(raw_path.partition("?")[0].partition("#")[0])
    if not decoded.startswith("/"):
        return decoded
    trailing = decoded.endswith("/") and len(decoded) > 1
    segments = []
    for segment in decoded.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if segments:
                segments.pop()
            continue
        segments.append(segment)
    normalized = "/" + "/".join(segments)
    if trailing and normalized != "/":
        normalized += "/"
    return normalized


@dataclass(frozen=True, slots=True)
class Route:
    """An endpoint. Routes on one path must share `errors` and `request_id_header`."""

    # Called with the FrontendHandler. A POST route's also takes the body and deadline,
    # and either answers or returns a job and the function that answers with its output.
    handler: Callable
    errors: ErrorDialect = OPENAI_ERRORS
    # Answers without the API key.
    public: bool = False
    # Whether it answers from the prompt alone: it needs no engine, so the
    # engine's state refuses none of its requests, which hold slots of the
    # token-count gate instead of the request gate.
    prompt_only: bool = False
    inference: bool = False
    # Adapter mutations have their own bounded control admission.
    adapter_control: bool = False
    # Whether it takes no fields: a request carries no body or an empty JSON
    # object.
    fieldless: bool = False
    # This route prepares native generation or scoring jobs.
    adapter_selection: bool = False
    # A header that gives every answer on its path, by any method and errors
    # too, a fresh request id: TypeSafe's SDK reads one on the routes it
    # calls.
    request_id_header: str | None = None


@dataclass(slots=True)
class Collected:
    reasoning: str
    content: str
    tool_calls: list
    result: NativeResult
    # The output ended inside its reasoning.
    reasoning_open: bool = False
    # The end cut short the last block that the client received.
    cut: bool = False
    # The output ended with its calls whole.
    called: bool = False


class _ClientWriter(io.BufferedIOBase):
    """What a handler writes to its client. Any error but a timeout, such as EHOSTDOWN, means
    that the client has left: a reset, not a fault of the server."""

    def __init__(self, connection):
        self.connection = connection

    def writable(self):
        return True

    def write(self, data):
        try:
            self.connection.sendall(data)
        except TimeoutError:
            raise
        except OSError as error:
            raise ConnectionResetError from error
        return len(data)


class FrontendHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    methods = "GET, HEAD, POST, DELETE, OPTIONS"

    def setup(self):
        self.response_started = False
        # The Access-Control-Allow-Origin value, once the request has been validated.
        self._allow_origin = None
        self._unread_body = 0
        # The native job submitted last, which a failure cancels.
        self._submitted = None
        self._last_sse_write = time.monotonic()
        self._set_tcp_options(TCP_KEEPALIVE_OPTIONS)
        super().setup()
        self.connection.settimeout(HTTP_IO_TIMEOUT)
        self.wfile = _ClientWriter(self.connection)

    def _set_tcp_options(self, options):
        # macOS refuses TCP options on a UNIX socket.
        if self.request.family == socket.AF_UNIX:
            return
        try:
            for level, option, value in options:
                self.request.setsockopt(level, option, value)
        except OSError as error:
            # macOS answers EINVAL on a connection that its client already reset.
            if error.errno != errno.EINVAL:
                raise
            raise ConnectionResetError from error

    def finish(self):
        if self._unread_body:
            self._discard_unread_body()
        super().finish()

    def _discard_unread_body(self):
        # Closing with bytes unread resets the connection, which can destroy the
        # response before the client reads it: half-close, then drain the upload.
        self.server.connections.draining(self.connection)
        try:
            self.connection.shutdown(socket.SHUT_WR)
            while self._unread_body > 0:
                remaining = self._upload_deadline - time.monotonic()
                if remaining <= 0:
                    return
                self.connection.settimeout(min(remaining, HTTP_IO_TIMEOUT))
                chunk = self.rfile.read1(min(65536, self._unread_body))
                if not chunk:
                    return
                self._unread_body -= len(chunk)
        except OSError:
            pass

    def log_message(self, format, *args):
        pass

    def parse_request(self):
        if not super().parse_request():
            return False
        if self.request_version not in {"HTTP/1.0", "HTTP/1.1"}:
            self.close_connection = True
            self.send_error(505, "HTTP version not supported")
            return False
        # Its slot may have gone to another connection while its head was still being read.
        if not self.server.connections.arrived(self.connection):
            self.close_connection = True
            return False
        # finish() drains the body if no handler reads it; without a valid length, up to
        # the most that the server accepts.
        lengths = self.headers.get_all("Content-Length", [])
        length = _content_length(lengths[0]) if len(lengths) == 1 else None
        if length is not None:
            self._unread_body = length
        elif lengths or self.headers.get_all("Transfer-Encoding"):
            self._unread_body = self.server.max_request_bytes
        self._upload_deadline = time.monotonic() + self._upload_seconds(
            min(self._unread_body, self.server.max_request_bytes)
        )
        try:
            allowed_hosts = self.server.allowed_hosts | socket_hosts(
                self.connection.getsockname()
            )
            self._allow_origin = validate_headers(
                self.headers, allowed_hosts, self.server.allowed_origins
            )
            route, _ = find_route(self.route, self.command)
            public = self.command == "OPTIONS" or (route is not None and route.public)
            if not public:
                authenticate(self.headers, self.server.api_key)
        except APIError as error:
            if isinstance(error, OriginRefused):
                self.server.refused_origins.report(error.origin)
            self.close_connection = True
            self.safe_error(error, log=False)
            return False
        return True

    def send_error(self, code, message=None, explain=None):
        # The stdlib would write an HTML page, and after a request line it cannot parse
        # it sets request_version to HTTP/0.9, which drops the status line and headers.
        self.request_version = self.protocol_version
        status = HTTPStatus(code)
        error_code = status.name.lower() if code >= 500 else "invalid_request_error"
        self.safe_error(APIError(code, message or status.phrase, error_code), log=False)

    @property
    def app(self):
        return getattr(self, "_request_app", None) or self.server.app

    @property
    def route(self):
        """The normalized path; empty before a request line parses."""
        return _normalize_path(getattr(self, "path", ""))

    @property
    def errors(self):
        return path_errors(self.route)

    def end_headers(self):
        if (
            self.command in ("GET", "HEAD")
            and self.server.lora_root is not None
            and (self.route == "/v1/models" or _MODEL_PATH.fullmatch(self.route))
        ):
            self.send_header("Cache-Control", "no-store")
        # Browsers hide a cross-origin response, errors included, unless it names the
        # page's origin; CORS also hides the retry and authentication hints by default.
        if self._allow_origin is not None:
            self.send_header("Access-Control-Allow-Origin", self._allow_origin)
            if self._allow_origin != ANY_ORIGIN:
                self.send_header("Vary", "Origin")
            self.send_header(
                "Access-Control-Expose-Headers", "Retry-After, WWW-Authenticate"
            )
        super().end_headers()

    def _send(self, status, data, content_type, retry_after=1):
        self.send_response(status)
        if status in RETRY_STATUSES and retry_after is not None:
            self.send_header("Retry-After", str(retry_after))
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        route, _ = find_route(self.route)
        if route is not None and route.request_id_header is not None:
            self.send_header(route.request_id_header, f"req_{secrets.token_hex(12)}")
        self.response_started = True
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_json(self, status, payload, retry_after=1):
        try:
            data = json_codec.encode(payload)
        except json_codec.JSONEncodingError as error:
            log_unexpected(error)
            self.safe_error(
                APIError(500, "internal server error", "internal_server_error"),
                log=False,
            )
            return
        self._send(status, data, "application/json", retry_after)

    def _log_api_error(self, code):
        path = "".join(char if char.isprintable() else "?" for char in self.route)
        # Named as the backend's lines name it, so that the app can join them.
        job = self._submitted
        engine_id = job.engine_request_id if job is not None else None
        request = "" if engine_id is None else f"request {engine_id} · "
        print_status(
            f"Error · {request}{code} · {self.command} {path[:256]}", error=True
        )

    def safe_error(self, error, *, log=True):
        """One console line ends a request: what the backend logged is not repeated."""
        if self.response_started:
            return
        status, code, payload = self.errors.answer(error)
        if log and not error.logged:
            self._log_api_error(code)
        try:
            self.send_json(status, payload, error.retry_after)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def _upload_seconds(self, length):
        # Inactivity allowed at any point, plus the body at the upload rate.
        return HTTP_IO_TIMEOUT + length / HTTP_UPLOAD_BYTES_PER_SECOND

    def _read_json_body(self, deadline):
        if self.headers.get_all("Transfer-Encoding"):
            raise APIError(400, "transfer encoding is not supported")
        encodings = self.headers.get_all("Content-Encoding", [])
        if len(encodings) > 1 or (
            encodings and encodings[0].strip().lower() != "identity"
        ):
            raise APIError(
                415,
                "compressed request bodies are not supported; turn compression off in "
                "the client (in TypeSafe's SDKs, set compression to false)",
            )
        content_types = self.headers.get_all("Content-Type", [])
        content_type = self.headers.get_content_type().lower()
        if len(content_types) != 1 or not (
            content_type == "application/json"
            or (
                content_type.startswith("application/")
                and content_type.endswith("+json")
            )
        ):
            raise APIError(415, "Content-Type must be application/json")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1:
            raise APIError(400, "exactly one Content-Length header is required")
        length = _content_length(lengths[0])
        if length is None:
            raise APIError(400, "invalid Content-Length header")
        if length <= 0:
            raise APIError(400, "request body must not be empty")
        if length > self.server.max_request_bytes:
            raise APIError(
                413,
                f"request body is {length} bytes; limit is "
                f"{self.server.max_request_bytes} bytes (--max-request-size)",
                "request_too_large",
            )
        # Bound total upload time even when a client keeps the socket active.
        deadline = min(deadline, time.monotonic() + self._upload_seconds(length))
        self._body_reservation = RequestBodyReservation(
            self.server.request_bodies, length
        )
        payload = bytearray()
        try:
            while len(payload) < length:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                self.connection.settimeout(min(remaining, HTTP_IO_TIMEOUT))
                chunk = self.rfile.read1(min(65536, length - len(payload)))
                if not chunk:
                    raise APIError(400, "request body ended before Content-Length")
                payload.extend(chunk)
        finally:
            self._unread_body = length - len(payload)
            self.connection.settimeout(HTTP_IO_TIMEOUT)
        try:
            text = payload.decode(json.detect_encoding(payload), "surrogatepass")
            payload.clear()
            body = json_codec.loads(text)
        except ValueError:
            # Also raised for JSON nested past json_codec.MAX_DEPTH.
            raise RequestValidationError(
                [field_error([], "invalid JSON request body")]
            ) from None
        if not isinstance(body, dict):
            raise RequestValidationError(
                [field_error([], "request body must be an object")]
            )
        return body

    def do_HEAD(self):
        self.do_GET()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Allow", self.methods)
        if (
            self._allow_origin is not None
            and "Access-Control-Request-Method" in self.headers
        ):
            self.send_header("Access-Control-Allow-Methods", self.methods)
            requested = self.headers.get("Access-Control-Request-Headers")
            if requested is not None and requested.isprintable():
                self.send_header("Access-Control-Allow-Headers", requested)
            self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def version_string(self):
        return "Splash"

    def do_GET(self):
        self._dispatch("GET")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def _dispatch(self, method):
        route, captured = find_route(self.route, method)
        if route is None:
            # Clients probe for APIs that a server might speak; reading an unknown path
            # is not worth a console line.
            probe = method != "DELETE" and find_route(self.route)[0] is None
            self.safe_error(APIError(404, "not found", "not_found"), log=not probe)
        else:
            route.handler(self, *captured)

    def _get_page(self):
        path = self.route
        if not self.server.webui:
            self.safe_error(APIError(404, "not found", "not_found"))
        elif path == "/favicon.ico":
            self._send(200, FAVICON_SVG, "image/svg+xml")
        elif path in CHAT_ASSETS:
            mime = "text/css" if path.endswith(".css") else "text/javascript"
            self._send(200, CHAT_ASSETS[path], f"{mime}; charset=utf-8")
        else:
            self._send(200, CHAT_HTML, "text/html; charset=utf-8")

    def _get_health(self):
        if self.app.backend.runtime.exit_overdue:
            self.send_json(503, {"status": "engine_exit_overdue"})
        else:
            self.send_json(200, {"status": "ok"})

    def _get_ready(self):
        ready = self.app.backend.is_ready()
        self.send_json(
            200 if ready else 503, {"status": "ready" if ready else "unavailable"}
        )

    def _get_status(self):
        self.send_json(200, self.server.status())

    def _adapter_root(self):
        root = self.server.lora_root
        if root is None:
            raise APIError(404, "adapter management is not enabled", "not_found")
        if self.connection.family != socket.AF_UNIX:
            try:
                loopback = ipaddress.ip_address(self.client_address[0]).is_loopback
            except ValueError:
                loopback = False
            if not loopback:
                raise APIError(403, "adapter management requires a loopback client")
        return root

    def _adapter_command(self, operation, name="", path="", lease=0):
        result = self.app.backend.adapter_command(
            operation, name, path, timeout=30.0, lease=lease
        )
        if "error" in result:
            raise APIError(400, str(result["error"]))
        return result

    def _get_adapters(self):
        try:
            self._adapter_root()
            self.send_json(200, self._adapter_command(AdapterCommandKind.LIST))
        except APIError as error:
            self.safe_error(error)

    def _post_adapter(self, body, deadline):
        root = self._adapter_root()
        if set(body) != {"name", "path"}:
            raise APIError(400, "name and path are required")
        name = self._adapter_name(body)
        if name in self.app.model_names:
            raise APIError(400, "adapter alias conflicts with a served model ID")
        try:
            serve_options.parse_served_model_name(name)
        except argparse.ArgumentTypeError as error:
            raise APIError(400, str(error)) from None
        path = body["path"]
        if not isinstance(path, str) or not path or "\x00" in path:
            raise APIError(400, "path must be a non-empty relative path")
        relative = Path(path)
        if relative.is_absolute():
            raise APIError(400, "path must be a relative path under --lora-root")
        try:
            resolved = (root / relative).resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            raise APIError(
                400, "adapter path must name an existing directory"
            ) from None
        if not resolved.is_relative_to(root) or not resolved.is_dir():
            raise APIError(400, "adapter path must name a directory under --lora-root")
        try:
            path_bytes = str(resolved).encode("utf-8")
        except UnicodeEncodeError:
            raise APIError(400, "adapter path must be valid UTF-8") from None
        if len(path_bytes) > MAX_ADAPTER_PATH_BYTES:
            raise APIError(400, "adapter path exceeds the path byte limit")
        # Only an extended tokenizer needs a second round trip. The engine
        # holds the exact prepared version, leaving the old alias selectable.
        validation = secrets.randbits(64) or 1
        result = self._adapter_command(
            AdapterCommandKind.REGISTER, name, str(resolved), validation
        )
        if result.get("added_tokens"):
            validated = False
            try:
                self.app.for_adapter_tokens(result)
                validated = True
            except (ValueError, RuntimeError) as error:
                raise APIError(
                    400, f"incompatible adapter tokenizer: {error}"
                ) from error
            finally:
                if not validated:
                    try:
                        self.app.backend.adapter_command(
                            AdapterCommandKind.ABORT, lease=validation
                        )
                    except (APIError, ConnectionResetError):
                        # The pending version also expires at its original deadline.
                        pass
            result = self._adapter_command(AdapterCommandKind.COMMIT, lease=validation)
        self.send_json(200, result)

    @staticmethod
    def _adapter_name(body):
        name = body.get("name")
        if not isinstance(name, str) or not name or name == "base" or "\x00" in name:
            raise APIError(
                400, "name must be a non-empty adapter alias other than base"
            )
        try:
            encoded = name.encode("utf-8")
        except UnicodeEncodeError:
            raise APIError(400, "name must be valid UTF-8") from None
        if len(encoded) > MAX_ADAPTER_NAME_BYTES:
            raise APIError(400, "name exceeds the adapter name byte limit")
        return name

    def _post_adapter_unload(self, body, deadline):
        self._adapter_root()
        if set(body) != {"name"}:
            raise APIError(400, "name is required")
        self.send_json(
            200,
            self._adapter_command(AdapterCommandKind.UNLOAD, self._adapter_name(body)),
        )

    def _get_metrics(self):
        self._send(
            200,
            prometheus_metrics(self.server.status()).encode(),
            "text/plain; version=0.0.4; charset=utf-8",
        )

    def _models(self, *, include_adapters=True):
        names = dict.fromkeys(self.app.model_names)
        if include_adapters and self.server.lora_root is not None:
            aliases = self._adapter_command(AdapterCommandKind.LIST)["adapters"]
            names.update(dict.fromkeys(entry["name"] for entry in aliases))
        return [
            {
                "id": name,
                "object": "model",
                "created": 0,
                "owned_by": "splash",
                "max_model_len": self.app.max_context,
                "context_length": self.app.max_context,
                "vision": self.app.vision,
                "input_modalities": self.app.input_modalities,
                "limits": self._limits(),
                "reasoning": self.app.reasoning,
                **(
                    {"root": self.app.response_model}
                    if name != self.app.response_model
                    else {}
                ),
            }
            for name in names
        ]

    def _limits(self):
        """What a client can check an attachment against before it sends. A PDF's pages
        count as images, and a request's PDFs share the PDF limits."""
        return {
            "request_bytes": self.server.max_request_bytes,
            "images": MAX_IMAGE_SPANS,
            "image_bytes": MAX_IMAGE_BYTES,
            "image_source_pixels": MAX_SOURCE_PIXELS,
            "image_jpeg_source_pixels": MAX_SOURCE_PIXELS,
            "image_aspect": MAX_ASPECT,
            "pdf_bytes": MAX_PDF_BYTES,
            "pdf_pages": MAX_PAGES,
        }

    def _get_models(self):
        try:
            models = self._models()
            self.send_json(
                200,
                {
                    "object": "list",
                    "data": models,
                    "models": dialects.scoring.typed_models(models),
                },
            )
        except APIError as error:
            self.safe_error(error)

    def _get_model(self, name):
        try:
            model = next(
                (
                    item
                    for item in self._models(
                        include_adapters=name not in self.app.model_names
                    )
                    if item["id"] == name
                ),
                None,
            )
            if model is None:
                raise APIError(404, "model not found", "model_not_found")
            self.send_json(200, model)
        except APIError as error:
            self.safe_error(error)

    def do_POST(self):
        started_at = time.monotonic()
        route, _ = find_route(self.route, "POST")
        if route is None:
            self.safe_error(APIError(404, "not found", "not_found"))
            return
        refusal = self.app.backend.refusal() if route.inference else None
        if refusal is not None:
            self.safe_error(refusal, log=False)
            return
        # Hold the appropriate ingress slot through body parsing and the
        # complete response, including slow uploads and readers.
        admission = (
            self.server.adapter_controls
            if route.adapter_control
            else self.server.requests
            if route.inference
            else self.server.token_counts
        )
        if not admission.acquire():
            self.safe_error(
                APIError(
                    503,
                    "frontend request capacity is exhausted",
                    "frontend_overloaded",
                )
            )
            return
        self._body_reservation = None
        self._adapter_lease = 0
        self._adapter_generation = None
        self._adapter_version = ""
        self._request_app = None
        try:
            generation = self._serve(route, started_at)
            if generation is not None:
                self._generate(*generation, started_at)
        except (BrokenPipeError, ConnectionResetError):
            self._cancel_submitted()
        except TimeoutError:
            self._cancel_submitted()
            error = APIError(408, "HTTP I/O timed out", "request_timeout")
            self.safe_error(error, log=self._submitted is None)
        except APIError as error:
            self._cancel_submitted()
            # The backend logs the failures that it ends a request with; any other
            # server-side failure must still reach the console.
            self.safe_error(error, log=self._submitted is None or error.status >= 500)
            # Its frames hold the request, which only a full collection would free then.
            error.__traceback__ = None
        except BaseException as error:
            self._cancel_submitted()
            log_unexpected(error)
            error = APIError(500, "internal server error", "internal_server_error")
            self.safe_error(error, log=False)
        finally:
            try:
                if self._adapter_lease:
                    try:
                        self.server.app.backend.adapter_command(
                            AdapterCommandKind.RELEASE,
                            timeout=5.0,
                            lease=self._adapter_lease,
                            generation=self._adapter_generation,
                        )
                    except (APIError, ConnectionResetError):
                        # The generation may already have ended.
                        pass
            finally:
                self._adapter_lease = 0
                self._request_app = None
                if self._body_reservation is not None:
                    self._body_reservation.release()
                    self._body_reservation = None
                # The handler outlives the request, through what finish()
                # still reads of an upload refused unread; the job must not, as
                # freeing it returns the input it retains.
                self._submitted = None
                admission.release()
                self.app.latencies.observe(
                    "http_request", time.monotonic() - started_at
                )

    def _serve(self, route, started_at):
        """Answer, or return the prepared job and what answers with its output."""
        if route.fieldless and not self._unread_body:
            body = {}
        else:
            with self.app.latencies.measure("upload"):
                body = self._read_json_body(started_at + self.app.request_timeout)
            # Some clients write null for every field that they do not set.
            body = {key: value for key, value in body.items() if value is not None}
            if route.fieldless and body:
                raise APIError(400, "this endpoint takes no fields")
        deadline = self.app.request_deadline(body, started_at)
        if route.adapter_selection:
            adapter = request_fields.lora_adapter(body)
            model = body.get("model")
            selected_model = None
            if isinstance(model, str) and not self.server.app.accepts_model(model):
                if model == "base" or self.server.lora_root is None:
                    raise APIError(404, f"model {model} not found", "model_not_found")
                try:
                    request_fields.lora_adapter({"lora_adapter": model})
                except APIError:
                    raise APIError(
                        404, f"model {model} not found", "model_not_found"
                    ) from None
                if adapter and adapter != model:
                    raise APIError(
                        400, "model and lora_adapter select different adapters"
                    )
                adapter = selected_model = model
            if adapter != "base" and (adapter or self.server.startup_adapter):
                remaining = remaining_request_time(deadline)
                expiry = (
                    min(0xFFFFFFFFFFFFFFFF, int((time.time() + remaining) * 1_000_000))
                    if math.isfinite(remaining)
                    else 0xFFFFFFFFFFFFFFFF
                )
                self._adapter_lease = secrets.randbits(64) or 1
                self._adapter_generation = (
                    self.server.app.backend.runtime.restart_count + 1
                )
                result = self.server.app.backend.adapter_command(
                    AdapterCommandKind.PIN,
                    adapter,
                    timeout=min(30.0, remaining),
                    lease=self._adapter_lease,
                    expiry_unix_micros=expiry,
                    generation=self._adapter_generation,
                    request_deadline=deadline,
                )
                if "error" in result:
                    # A definitive refusal created no lease. A duplicate ID
                    # still belongs to its original request.
                    self._adapter_lease = 0
                    remaining_request_time(deadline)
                    if selected_model is not None and str(result["error"]).startswith(
                        "unknown adapter: "
                    ):
                        raise APIError(
                            404, f"model {model} not found", "model_not_found"
                        )
                    raise APIError(400, str(result["error"]))
                self._adapter_version = result.get("version", "")
                self._request_app = self.server.app.for_adapter_tokens(result)
            if selected_model is not None:
                self._request_app = RequestModelFrontend(self.app, selected_model)
        return route.handler(self, body, deadline)

    def _generate(self, job, respond, started_at):
        """The input bytes stay reserved only for what the job retains."""
        self._body_reservation.retain_for(job)
        self._body_reservation = None
        job.latency = RequestLatency(self.app.latencies, started_at)
        self.submit(job)
        respond(job)

    def submit(self, job):
        """Raises if the deadline has passed or the client has left."""
        remaining_request_time(job.deadline)
        if self.client_disconnected():
            raise ConnectionResetError("client disconnected before submission")
        if getattr(self, "_adapter_lease", 0):
            job.adapter = ""
            job.adapter_lease = self._adapter_lease
            job.adapter_version = self._adapter_version
            job.tokenizer = self.app.tokenizer
        self.app.backend.submit(job)
        self._submitted = job

    def reserve_input(self, size):
        """Reserve body budget for input that preparation adds, like stored history."""
        self._body_reservation.grow(size)

    def _cancel_submitted(self):
        if self._submitted is not None:
            self.app.backend.cancel(self._submitted)

    def _post_tokenize(self, body, deadline):
        self.send_json(200, {"tokens": self.app.tokenize(body, deadline=deadline)})

    def _post_apply_template(self, body, deadline):
        self.send_json(
            200, {"prompt": self.app.apply_template(body, deadline=deadline)}
        )

    def _post_memory_release(self, body, deadline):
        weights = self.app.backend.release_weights().get("weights") or {}
        # A restore leaves the weights released until its last image is back.
        if weights.get("released") is True and weights.get("restoring") is False:
            self.send_json(200, {"released": True, "weights": weights})
            return
        # A state of the engine, not a failure, so it is not logged.
        self.safe_error(
            APIError(
                409,
                "the engine is serving requests or restoring its weights; it "
                "releases them only while idle",
                "engine_busy",
            ),
            log=False,
        )

    def _post_gpu_share(self, body, deadline):
        for field in body:
            if field != "percent":
                raise APIError(400, f"{field} is not supported")
        percent = body.get("percent")
        if type(percent) is not int or not LEAST_GPU_SHARE_PERCENT <= percent <= 100:
            raise APIError(
                400,
                f"percent must be a whole number from {LEAST_GPU_SHARE_PERCENT} to 100",
            )
        snapshot = self.app.backend.set_gpu_share(percent)
        if snapshot is None:
            # The engine applies it once its current command ends.
            self.send_json(202, {"gpu_share": {"percent": percent}})
            return
        self.send_json(200, {"gpu_share": snapshot.get("gpu_share") or {}})

    def next_event(self, job, on_idle=None):
        while True:
            if self.client_disconnected():
                self.app.backend.cancel(job)
                raise ConnectionResetError
            remaining = job.deadline - time.monotonic()
            if remaining <= 0:
                # The backend prints this request's one line.
                error = APIError(504, "request timed out", "request_timeout")
                error.logged = True
                self.app.backend.cancel(job, error)
                raise error
            try:
                event = job.events.get(timeout=min(remaining, CLIENT_DISCONNECT_POLL))
            except queue.Empty:
                event = None
            # Until headers are sent, a failure can still be answered with its HTTP
            # status, so it comes before a keepalive.
            if event is not None and event[0] == "error":
                raise event[1]
            # A held call is not sent, so silence is measured on the HTTP stream, not in the
            # event queue.
            if (
                on_idle is not None
                and time.monotonic() - self._last_sse_write >= SSE_KEEPALIVE_SECONDS
            ):
                on_idle()
            if event is not None:
                return event

    def client_disconnected(self):
        # A poll object holds no descriptor, so running out of them cannot read as a
        # disconnect.
        poller = select.poll()
        poller.register(self.connection, select.POLLIN)
        try:
            # Drain unexpected trailing bytes, which would hide the EOF.
            return bool(poller.poll(0)) and not self.connection.recv(
                65536, socket.MSG_DONTWAIT
            )
        except BlockingIOError:
            return False
        except OSError:
            # A reset, keepalive's ETIMEDOUT, or a host or network out of reach.
            return True

    def collect(
        self,
        job,
        *,
        on_start=None,
        on_text=None,
        on_tool_delta=None,
        on_idle=None,
        on_progress=None,
        streaming=False,
    ):
        """Gather a generation to its end; the callbacks receive it as it arrives."""
        # Without a chat template, the output is its text.
        reader = None
        if job.chat_format is not None:
            reader = OutputReader(
                job.chat_format,
                job.tool_policy,
                job.public_id,
                job.thinking,
                structured=job.response_validator is not None,
                streaming=streaming,
            )
        read = {"reasoning_content": [], "content": []}

        def publish(events):
            for kind, value in events:
                if kind == "tool":
                    if on_tool_delta is not None:
                        on_tool_delta(value)
                else:
                    read[kind].append(value)
                    if on_text is not None:
                        on_text(kind, value)

        result = None
        while result is None:
            kind, value = self.next_event(job, on_idle)
            if kind == "start" and on_start is not None:
                on_start()
            elif kind == "text":
                publish(reader.put(value) if reader else [("content", value)])
            elif kind == "progress" and on_progress is not None:
                on_progress(value)
            elif kind == "done":
                result = value
        at_length = result.reason == "length"
        stopped = result.stop_sequence is not None
        if reader:
            publish(reader.finish(at_length, stopped))
            job.reasoning_tokens = reader.reasoning_tokens(result.text_starts)
        content = "".join(read["content"])
        calls = reader.calls if reader else []
        if not (at_length or stopped or calls):
            validate_response_content(content, job.response_validator)
        if unenforced := getattr(job.response_validator, "unenforced", None):
            self._report_unenforced(job, unenforced)
        if not reader:
            return Collected("", content, [], result, cut=at_length)
        if reader.rejections:
            self._report_rejected_calls(job, reader.rejections)
        if at_length and reader.reasoning and not reader.in_call:
            self.app.backend.thinking_counts.add(("thinking_open_at_length",))
            self._report(job, "Thinking", "open at the output limit")
        # The client does not receive a call that was still held.
        return Collected(
            "".join(read["reasoning_content"]),
            content,
            calls,
            result,
            reader.reasoning,
            cut=reader.call_streams if reader.in_call else at_length,
            called=bool(calls) and not (at_length or reader.in_call),
        )

    @staticmethod
    def _report(job, subject, said):
        """Print one line on the job's output, never the model's text."""
        engine_id = job.engine_request_id
        request = "" if engine_id is None else f"request {engine_id} · "
        print_status(f"{subject} · {request}{said}")

    def _report_rejected_calls(self, job, reasons):
        self.app.rejected_calls.add(reasons)
        self._report(job, "Tool calls", rejected_calls_line(reasons))

    def _report_unenforced(self, job, unenforced):
        """Names the keywords only, never where the client's schema holds them."""
        self.app.unenforced_keywords.add(unenforced)
        self._report(
            job, "Schema keywords not enforced", ", ".join(dict.fromkeys(unenforced))
        )

    def start_event_stream(self):
        if self.response_started:
            return
        self._set_tcp_options(STREAM_TCP_OPTIONS)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.response_started = True

    def _write_sse(self, frame):
        self.wfile.write(frame)
        self.wfile.flush()
        self._last_sse_write = time.monotonic()

    def sse(self, payload):
        data = (
            payload.encode("utf-8")
            if isinstance(payload, str)
            else json_codec.encode(payload)
        )
        self._write_sse(b"data: " + data + b"\n\n")

    def event_sse(self, event, payload):
        data = json_codec.encode(payload)
        self._write_sse(f"event: {event}\ndata: ".encode() + data + b"\n\n")

    def sse_keepalive(self):
        # A comment keeps read timeouts and proxies from closing the stream, but clients
        # that time out on missing data ignore it: send data where an event fits.
        self.start_event_stream()
        self._write_sse(b": splash-keepalive\n\n")

    def guarded_stream(self, job, run, send_error):
        """Once the response has begun, send_error writes a failure as the dialect's
        event; before that, the handler answers with its HTTP status."""
        try:
            run()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.app.backend.cancel(job)
        except APIError as error:
            self.app.backend.cancel(job)
            if not self.response_started:
                raise
            if error.status >= 500 and not error.logged:
                self._log_api_error(error.code)
            try:
                send_error(error)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            error.__traceback__ = None
        except BaseException as error:
            self.app.backend.cancel(job)
            if not self.response_started:
                raise
            log_unexpected(error)
            try:
                send_error(
                    APIError(500, "internal server error", "internal_server_error")
                )
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass


_MODEL_PATH = re.compile(r"/v1/models/(.*)", re.DOTALL)
_PAGE = Route(FrontendHandler._get_page, public=True)

# Endpoints, by method and path or path pattern.
ROUTES = {
    **{
        ("GET", path): _PAGE
        for path in ("/", "/index.html", "/favicon.ico", *CHAT_ASSETS)
    },
    ("GET", "/health"): Route(FrontendHandler._get_health, public=True),
    ("GET", "/ready"): Route(FrontendHandler._get_ready, public=True),
    ("GET", "/status"): Route(FrontendHandler._get_status),
    ("GET", "/v1/adapters"): Route(FrontendHandler._get_adapters),
    ("POST", "/v1/adapters"): Route(
        FrontendHandler._post_adapter, adapter_control=True
    ),
    ("POST", "/v1/adapters/unload"): Route(
        FrontendHandler._post_adapter_unload, adapter_control=True
    ),
    ("GET", "/metrics"): Route(FrontendHandler._get_metrics),
    ("GET", dialects.responses.RESPONSE_PATH): Route(dialects.responses.get),
    ("DELETE", dialects.responses.RESPONSE_PATH): Route(dialects.responses.delete),
    ("GET", "/v1/models"): Route(
        FrontendHandler._get_models,
        request_id_header=dialects.scoring.REQUEST_ID_HEADER,
    ),
    ("GET", _MODEL_PATH): Route(
        FrontendHandler._get_model, request_id_header=dialects.scoring.REQUEST_ID_HEADER
    ),
    ("POST", "/v1/chat/completions"): Route(
        dialects.openai.post_chat, adapter_selection=True, inference=True
    ),
    ("POST", "/v1/chat/completions/count_tokens"): Route(
        dialects.openai.post_chat_count_tokens, prompt_only=True, adapter_selection=True
    ),
    ("POST", "/v1/completions"): Route(
        dialects.openai.post_completion, adapter_selection=True, inference=True
    ),
    ("POST", "/v1/responses"): Route(
        dialects.responses.post, adapter_selection=True, inference=True
    ),
    ("POST", "/v1/messages"): Route(
        dialects.anthropic.post_messages,
        dialects.anthropic.ERRORS,
        adapter_selection=True,
        inference=True,
    ),
    ("POST", "/v1/messages/count_tokens"): Route(
        dialects.anthropic.post_count_tokens,
        dialects.anthropic.ERRORS,
        prompt_only=True,
        adapter_selection=True,
    ),
    ("POST", "/tokenize"): Route(
        FrontendHandler._post_tokenize, prompt_only=True, adapter_selection=True
    ),
    ("POST", "/apply-template"): Route(
        FrontendHandler._post_apply_template, prompt_only=True, adapter_selection=True
    ),
    ("POST", "/v1/judgments"): Route(
        dialects.scoring.post_judgments, adapter_selection=True, inference=True
    ),
    ("POST", "/v1/systemone"): Route(
        dialects.scoring.post_systemone,
        dialects.scoring.ERRORS,
        adapter_selection=True,
        inference=True,
        request_id_header=dialects.scoring.REQUEST_ID_HEADER,
    ),
    ("POST", "/v1/memory/release"): Route(
        FrontendHandler._post_memory_release, fieldless=True
    ),
    ("POST", "/v1/gpu-share"): Route(FrontendHandler._post_gpu_share),
}


def find_route(path, method=None):
    """The route and its pattern's captures, or (None, ()); method None matches any."""
    if method == "HEAD":
        method = "GET"
    for (route_method, key), route in ROUTES.items():
        if method not in (None, route_method):
            continue
        if isinstance(key, str):
            if key == path:
                return route, ()
        elif match := key.fullmatch(path):
            return route, match.groups()
    return None, ()


def path_errors(path):
    """How errors on `path` are answered, those raised before a handler runs too."""
    route, _ = find_route(path)
    if route is not None:
        return route.errors
    if path.startswith("/v1/messages/"):
        return dialects.anthropic.ERRORS
    return OPENAI_ERRORS


class FrontendServer(HTTPServer):
    allow_reuse_address = True
    # The kernel resets connections beyond this backlog, unseen by the server, and caps
    # it itself (128 on macOS).
    request_queue_size = 2048
    # Apart from the generation capacity, to serve control requests under load.
    control_connection_capacity = 64
    adapter_control_capacity = 4
    # Answered connections, refused or served, that wait at once, on one
    # thread, for their clients to close. A burst refuses all that arrive
    # while every slot is held, and a client that sends its request after
    # its connection closed is reset before it reads the 503, so enough
    # linger for a burst well beyond the kernel's queue, within the
    # descriptors the server raises its limit to.
    answered_connection_capacity = 1024

    def __init__(
        self,
        address,
        app,
        bind_and_activate=True,
        request_capacity=serve_options.DEFAULT_QUEUE_SIZE,
        allowed_hosts=(),
        api_key=None,
        webui=True,
        max_request_bytes=serve_options.DEFAULT_MAX_REQUEST_BYTES,
        allowed_origins=(),
        lora_root=None,
    ):
        self.max_request_bytes = max_request_bytes
        self.request_bodies = HttpAdmission(
            max(DEFAULT_REQUEST_BODY_BUDGET, 2 * max_request_bytes)
        )
        self.api_key = api_key
        self.webui = webui
        self.lora_root = lora_root
        self.startup_adapter = False
        path = unix_socket.path(address[0])
        if path is not None:
            self.address_family = socket.AF_UNIX
            address = path
        # A UNIX socket's hold on its path, from its bind until it closes.
        self._claim = None
        self.allowed_hosts = {
            host.lower().rstrip(".")
            for host in (
                *allowed_hosts,
                *socket_hosts(address),
                "localhost",
                "127.0.0.1",
                "::1",
            )
            if host not in ("0.0.0.0", "::")
        }
        self.allowed_origins = frozenset(allowed_origins)
        self.refused_origins = RefusedOriginLog()
        self.instance_id = secrets.token_hex(12)
        self.started_at = time.time()
        self.requests = HttpAdmission(request_capacity)
        self.token_counts = HttpAdmission(request_capacity)
        self.adapter_controls = HttpAdmission(self.adapter_control_capacity)
        self.connections = ConnectionSlots(
            request_capacity + self.control_connection_capacity,
            self._serve_connection,
            self.answered_connection_capacity,
            ANSWERED_LINGER_SECONDS,
        )
        super().__init__(address, FrontendHandler, bind_and_activate)
        self.app = app

    def status(self):
        status = self.app.status()
        # None where the model takes no video.
        videos = self.app.videos
        status["instance"] = {
            "id": self.instance_id,
            "pid": os.getpid(),
            "model": self.app.model,
            "host": self.host,
            "port": self.server_port,
            "started_at": self.started_at,
        }
        status["http"] = {
            "requests": self.requests.stats(),
            "request_body_bytes": self.request_bodies.stats(),
            "video_frame_bytes": None if videos is None else videos.frame_bytes.stats(),
            "max_request_bytes": self.max_request_bytes,
            "token_counts": self.token_counts.stats(),
            "connections": self.connections.stats(),
        }
        status["console"] = console_stats()
        return status

    @property
    def host(self):
        """The bound address in the form of --host; unix:PATH for a UNIX socket."""
        if self.address_family == socket.AF_UNIX:
            return unix_socket.PREFIX + self.server_address
        return self.server_address[0]

    @property
    def local_only(self):
        """Whether only this Mac reaches it, judged by the bound address, not --host."""
        return (
            self.address_family == socket.AF_UNIX
            or ipaddress.ip_address(self.server_address[0]).is_loopback
        )

    def server_bind(self):
        if self.address_family != socket.AF_UNIX:
            # HTTPServer's own also looks up the host's name, which may wait on DNS.
            super(HTTPServer, self).server_bind()
            self.server_port = self.server_address[1]
            return
        self._claim = unix_socket.Claim(self.server_address)
        self._claim.bind(self.socket)
        self.server_port = None

    def server_activate(self):
        super().server_activate()
        # accept() must return at once when the kernel holds no connection.
        self.socket.setblocking(False)

    def _handle_request_noblock(self):
        """Take every waiting connection at each wakeup: a burst outruns one select per
        connection, and macOS resets what overflows its queue."""
        while True:
            try:
                request, client_address = self.get_request()
            except OSError:
                return
            # macOS passes the listening socket's nonblocking mode on.
            request.setblocking(True)
            if not self.verify_request(request, client_address):
                self.shutdown_request(request)
                continue
            try:
                self.process_request(request, client_address)
            except Exception:
                self.handle_error(request, client_address)
                self.shutdown_request(request)
            except BaseException:
                self.shutdown_request(request)
                raise

    def process_request(self, request, client_address):
        if not self.connections.admit(
            request, client_address, time.monotonic() + HTTP_IO_TIMEOUT
        ):
            self.connections.refuse(request)

    def _serve_connection(self, request, client_address):
        try:
            self.finish_request(request, client_address)
        # A panic in a Rust library is no Exception.
        except BaseException:
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)

    def shutdown_request(self, request):
        self.connections.close(request)

    def server_close(self):
        super().server_close()
        if self._claim is not None:
            self._claim.close()
        self.connections.stop()
        self.connections.idle.wait(2.0)

    def handle_error(self, request, client_address):
        # socketserver's own would write a traceback to stderr.
        error = sys.exc_info()[1]
        if not isinstance(error, (BrokenPipeError, ConnectionResetError)):
            log_unexpected(error)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "model_root",
        metavar="MODEL_DIRECTORY",
        help="the directory of a model Splash prepared, or a selection link to "
        "one: the server holds and serves the directory it names at startup",
    )
    parser.add_argument(
        "--model",
        type=serve_options.parse_model_id,
        required=True,
        metavar="OWNER/REPO",
    )
    parser.add_argument("--port", type=int, default=serve_options.DEFAULT_PORT)
    parser.add_argument("--binary", default=str(ROOT / "build" / "splash"))
    # Not a serve option: the launcher names the file in which the app follows a start.
    parser.add_argument("--serve-record", type=Path, metavar="PATH")
    serve_options.add_serve_arguments(parser)
    args = parser.parse_args(argv)
    serve_options.check_serve_arguments(parser, args)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be in [0, 65535]")
    return args


def _loop_passes(folder):
    """The manifest's count; None where it has none, which the engine refuses."""
    try:
        manifest = folder / serve_options.LOOP_ADAPTER_FILES[0]
        passes = json.loads(manifest.read_bytes())["num_passes"]
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return passes if type(passes) is int else None


def _sampling_defaults(family, args):
    """The family's published sampling, with --sampling-default's values over it."""
    return {**asdict(family.sampling), **dict(args.sampling_default)}


def _native_command(
    args, model_root, relaunch_context=None, gpu_share=None, video_format=None
):
    """The engine's command line. A relaunch passes the first engine's context, which an
    automatic one might not match, and the GPU share that was set last."""
    if gpu_share is not None:
        args = argparse.Namespace(**{**vars(args), "gpu_share": gpu_share})
    command = [
        args.binary,
        "serve-native",
        str(model_root),
        *serve_options.engine_argv(args),
    ]
    if video_format is not None:
        command.extend(("--max-video-bytes", str(video_format.max_pixel_bytes)))
    if relaunch_context is not None:
        command.extend(("--relaunch-context", str(relaunch_context)))
    return command


def _raise_descriptor_limit():
    """Raise the soft limit as far as the hard one allows; a higher soft limit stays."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = DESCRIPTOR_LIMIT
    if hard != resource.RLIM_INFINITY:
        wanted = min(wanted, hard)
    if soft < wanted:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


def _stop_with(pid):
    """Stop the server once process `pid` has ended, or at once if it is already gone,
    so that a model gives its memory back when the desktop app crashes."""

    def watch():
        queue = select.kqueue()
        exited = select.kevent(
            pid,
            filter=select.KQ_FILTER_PROC,
            flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
            fflags=select.KQ_NOTE_EXIT,
        )
        queue.control([exited], 1, None)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watch, name="stop-with-app", daemon=True).start()


def _thinking_end(tokenizer, text, chat_format):
    """The tokens of --thinking-end-text. The app passes one text to every model, so a
    model that opens its own thinking starts without a text it cannot use."""
    try:
        return thinking_end_tokens(tokenizer, text, chat_format)
    except ThinkingEndError as error:
        if chat_format.prompt_switches_reasoning or not os.environ.get(
            "SPLASH_APP_PID"
        ):
            raise
        print_status(
            f"Warning · the Thinking end text is left out: {error}", error=True
        )
        return None


def _drain(server, backend, seconds):
    """Give running requests `seconds` to finish while new ones get a 503. A second stop
    signal interrupts the drain and stops at once."""
    print_status(
        f"Stopping · running requests get up to {seconds:g} s to finish; "
        "a second stop signal ends them now"
    )

    def finish():
        try:
            left = backend.drain(seconds)
            if left:
                print_status(
                    f"Stopping · {left} request{'s' if left != 1 else ''} still "
                    f"running after {seconds:g} s end now"
                )
        finally:
            server.shutdown()

    threading.Thread(target=finish, name="splash-drain", daemon=True).start()
    server.serve_forever()


class ListenError(Exception):
    """The HTTP server cannot listen at its address."""


class OptionError(Exception):
    """An option the served model's family cannot follow."""


def _start_failed(error):
    """Log the error and exit; main writes the serve record once the engine stops."""
    print_status(f"Error · {error}", error=True)
    raise SystemExit(1) from None


def main():
    args = parse_args()
    server = None
    runtime = None
    backend = None
    # Why the backend stopped restarting the engine, once it has.
    stopped = None
    # Why the start failed. Recorded only once the engine has stopped, because its
    # warm-up records steps from the reader thread and would write over it.
    failure = None

    def stop_serving(reason):
        nonlocal stopped
        stopped = reason
        os.kill(os.getpid(), signal.SIGTERM)

    # A server started in the background from a non-interactive shell inherits SIGINT as
    # ignored, and Python leaves it so: install both handlers explicitly.
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, _interrupt)
    try:
        # The launcher blocks both across its exec; one sent meanwhile arrives here.
        signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGINT, signal.SIGTERM))
        if app := os.environ.get("SPLASH_APP_PID"):
            _stop_with(int(app))
        _raise_descriptor_limit()
        admitted = serve_options.queue_size(args)
        # Bind before loading; the kernel holds clients until the server is ready.
        try:
            server = FrontendServer(
                (args.host, args.port),
                None,
                request_capacity=admitted,
                allowed_hosts=args.allowed_host,
                api_key=args.api_key,
                webui=not args.no_webui,
                max_request_bytes=args.max_request_size,
                allowed_origins=args.allowed_origin,
                lora_root=args.lora_root,
            )
        except OSError as error:
            raise ListenError(f"unable to start HTTP server: {error}") from None
        if ANY_ORIGIN in args.allowed_origin and args.api_key is None:
            print_status(
                "Warning · --allowed-origin '*' without --api-key lets every web "
                "page open in a browser that reaches this server use it",
                error=True,
            )
        if args.api_key is None and not server.local_only:
            print_status(
                f"Warning · --host {args.host} without --api-key lets any device "
                "that can reach this server use it",
                error=True,
            )
        if args.queue_size is not None and args.queue_size != admitted:
            print_status(
                f"Warning · --queue-size {args.queue_size} admits fewer requests "
                f"than --max-concurrent-requests {args.max_concurrent_requests} "
                f"runs; it admits {admitted}",
                error=True,
            )
        thinking_key = load_thinking_key()
        print_status(f"Loading · {args.model}")
        serve_record.entered(args.serve_record, "loading")
        # `held` is never read: it keeps an installation from collecting the assembly,
        # which a relaunched engine needs too.
        model_root, held = assembly.hold(Path(args.model_root))
        family = assembly.family(model_root)
        if family is None:
            raise ModelError(
                f"{args.model} is not prepared as a model of a family this "
                "release serves: prepare it again"
            )
        vocabulary = assembly.vocabulary(model_root)
        if args.loop_adapter is not None:
            named = args.loop_adapter
            args.loop_adapter = hub.loop_adapter_folder(named)
            passes = _loop_passes(args.loop_adapter)
            print_status(
                f"Loop adapter · {named}" + (f", {passes} passes" if passes else "")
            )
        if args.reasoning_effort is not None and not (
            family.chat_format.reasoning_switch
        ):
            raise OptionError(
                f"--reasoning-effort cannot set how {args.model} reasons: a "
                f"{family.name} model decides each turn whether to reason, "
                "whatever effort its prompt names"
            )
        # Read before the tokenizer loads, so that an unreadable file fails early.
        custom = None
        if args.chat_template_file is not None:
            custom = read_template_file(args.chat_template_file)
            print_status(f"Chat template file · {args.chat_template_file}")

        def warming(event):
            # Runs on the reader thread, which must not block; print_status only queues.
            print_status(f"Warming up · {event.steps_done} of {event.steps} steps")
            serve_record.warming(args.serve_record, event.steps_done, event.steps)

        video_format = (
            None
            if family.video_format is None
            else family.video_format.within(args.max_image_pixels)
        )
        # The engine reads its weights while this process loads the tokenizer. A failure
        # here closes the engine below; wait_ready raises the engine's own.
        runtime = engine_runtime.MultiplexedRuntime(
            _native_command(args, model_root, video_format=video_format),
            relaunch_command=lambda first: _native_command(
                args,
                model_root,
                first.max_context_tokens,
                runtime.gpu_share,
                video_format,
            ),
            pending_limit=admitted,
        )
        runtime.on_warming = warming
        runtime.start()
        # A damaged tokenizer fails with whatever its parsers raise, such as KeyError.
        try:
            tokenizer = load_tokenizer(model_root / "tokenizer")
        except Exception as error:
            raise ModelError(
                f"cannot load the tokenizer of {args.model}: "
                f"{type(error).__name__}: {error}"
            ) from error
        validate_tokenizer(tokenizer, family.chat_format)
        thinking_end = _thinking_end(
            tokenizer, args.thinking_end_text, family.chat_format
        )
        chat_templates = ChatTemplates(
            tokenizer,
            override=custom or family.chat_format.template,
            opens_own_message=family.chat_format.opens_own_message,
            efforts=family.chat_format.efforts,
        )
        print_status(f"Chat template · {chat_templates.describe()}")
        # By default a budget ends thinking as the template closes it, so that the next
        # request renders the same tokens.
        if thinking_end is None:
            thinking_end = thinking_end_tokens(
                tokenizer, chat_templates.select(None).thinking_end, family.chat_format
            )
        # Built while the engine loads; check_capabilities compares its stop tokens with
        # the engine's afterwards.
        grammar_table = ConstraintFactory.table(
            tokenizer, family.chat_format, vocabulary
        )

        def engine_recovering(recovering):
            # Runs on the thread the change came on, which must not block.
            serve_record.entered(
                args.serve_record, "recovering" if recovering else "ready"
            )

        backend = NativeBackend(
            runtime,
            tokenizer,
            request_logger=print_request,
            thinking_end=thinking_end,
        )
        backend.on_stopped = stop_serving
        if not runtime.wait_ready():
            raise engine_runtime.EngineUnhealthy(
                "native runtime failed after it became ready"
            )
        # The engine decides what it can serve, --max-context included.
        served = runtime.capabilities
        check_capabilities(tokenizer, family.chat_format, served)
        app = Frontend(
            tokenizer,
            backend,
            args.model,
            # Without a deadline a request still ends when its client disconnects.
            math.inf if args.request_timeout is None else args.request_timeout,
            constraint_factory=ConstraintFactory(grammar_table, served),
            chat_templates=chat_templates,
            chat_format=family.chat_format,
            sampling_defaults=_sampling_defaults(family, args),
            max_image_pixels=args.max_image_pixels,
            image_format=family.image_format,
            video_format=video_format,
            engine_binary=args.binary,
            thinking_codec=ThinkingCodec(thinking_key),
            response_store=dialects.responses.ResponseStore(),
            served_model_names=args.served_model_name,
            announce_served_name=args.announce_served_name,
            reasoning_effort=args.reasoning_effort,
            default_reasoning_effort=args.default_reasoning_effort,
            default_thinking_token_budget=args.thinking_token_budget,
            strict_thinking=args.strict_thinking,
        )
        # Asked anew each time: a relaunched engine may find the cache in another
        # server's hands, and then has no replies file.
        app.prompt_tokenizer.turns.persist(
            lambda: runtime.capabilities.replies_file, thinking_key
        )
        server.app = app
        server.startup_adapter = (model_root / "lora").exists()
        # The app takes the server for ready from its record alone: one that
        # cannot say so has not started (serve_record).
        serve_record.ready(args.serve_record)
        # Calls back at once if the engine has failed since it became ready.
        backend.follow(engine_recovering)
        address = (
            server.host
            if server.address_family == socket.AF_UNIX
            else f"http://{args.host}:{server.server_port}"
        )
        tokens = served.max_context_tokens
        context = f"{tokens // 1024}K" if tokens % 1024 == 0 else f"{tokens:,}"
        mode = "" if served.vision else " · text only"
        print_status(f"Ready · {args.model} · context {context}{mode} · {address}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            # Only a first stop signal drains, not a stop because the engine stays down.
            if stopped is not None or not args.shutdown_timeout:
                raise
            _drain(server, backend, args.shutdown_timeout)
    except engine_runtime.EngineStartFailed as error:
        failure = serve_record.engine_failure(error.event, str(error))
        _start_failed(error)
    except ListenError as error:
        failure = serve_record.failure(serve_record.PORT, str(error))
        _start_failed(error)
    except OptionError as error:
        failure = serve_record.failure(serve_record.CONFIGURATION, str(error))
        _start_failed(error)
    except (
        ModelError,
        ChatTemplateError,
        ThinkingEndError,
        TokenizerContractError,
    ) as error:
        failure = serve_record.failure(serve_record.MODEL, str(error))
        _start_failed(error)
    except (engine_runtime.EngineRuntimeError, ThinkingKeyError, OSError) as error:
        failure = serve_record.failure(serve_record.INTERNAL, str(error))
        _start_failed(error)
    except serve_record.NotRecorded as error:
        # The record cannot be written, so only the log says why.
        print_status(f"Error · {error}", error=True)
        raise SystemExit(1) from None
    except Exception as error:
        # A bug: record it for the app, and let the traceback reach the log.
        failure = serve_record.failure(
            serve_record.INTERNAL, f"{type(error).__name__}: {error}"
        )
        raise
    except KeyboardInterrupt:
        pass
    finally:
        # Stop signals stay ignored through interpreter teardown; during cleanup a
        # second Ctrl+C kills the engine without waiting for its graceful exit.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(
            signal.SIGINT,
            signal.SIG_IGN if runtime is None else lambda *_: runtime.kill(),
        )
        try:
            # Stopping the engine can take seconds. Closed first, the socket refuses new
            # clients at once instead of leaving them in the backlog to be reset.
            if server is not None:
                server.socket.close()
            if backend is not None:
                print_status("Stopping · releasing engine resources")
                backend.close()
            elif runtime is not None:
                runtime.close()
        finally:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            if server is not None:
                server.server_close()
            if failure is not None:
                serve_record.failed(args.serve_record, failure)
    if stopped is not None:
        serve_record.failed(
            args.serve_record, serve_record.failure(serve_record.STOPPED, stopped)
        )
        raise SystemExit(ENGINE_STOPPED_STATUS)


if __name__ == "__main__":
    main()
    # Stopped: end as the interpreter does, but without waiting for huggingface_hub's
    # download threads.
    atexit._run_exitfuncs()
    os._exit(0)

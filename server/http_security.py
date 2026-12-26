"""Validate HTTP authority, browser origin and optional API credentials."""

import hmac
import os
import shlex
import stat
import threading

from .diagnostics import print_status
from .errors import APIError
from .origins import ANY_ORIGIN, DEFAULT_PORTS, parse_authority, parse_origin

MAX_API_KEY_FILE_BYTES = 4096


def validate_api_key(value):
    if not value or any(ord(char) <= 32 or ord(char) >= 127 for char in value):
        raise ValueError("API key must contain only visible ASCII characters")
    return value


def read_api_key_file(path):
    """Read an API key from a regular file (following symlinks) without leaking its contents."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as error:
        raise ValueError(
            f"cannot read API key file {path}: {error.strerror or error}"
        ) from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"API key file {path} must be a regular file")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(MAX_API_KEY_FILE_BYTES + 1)
    except OSError as error:
        raise ValueError(
            f"cannot read API key file {path}: {error.strerror or error}"
        ) from None
    finally:
        os.close(fd)
    if len(raw) > MAX_API_KEY_FILE_BYTES:
        raise ValueError(f"API key file {path} exceeds {MAX_API_KEY_FILE_BYTES} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"API key file {path} must contain UTF-8 text") from None
    if text.endswith("\r\n"):
        text = text[:-2]
    elif text.endswith("\n"):
        text = text[:-1]
    key = validate_api_key(text)
    if os.name == "posix":
        mode = stat.S_IMODE(info.st_mode)
        if mode & 0o077:
            print_status(
                f"Warning · API key file {path} has permissions {mode:04o} "
                f"(too open); run chmod 600 {shlex.quote(os.fspath(path))}",
                error=True,
            )
    return key


def resolve_api_key(api_key, api_key_file):
    """Return the configured API key from either value or file, refusing both."""
    if api_key is not None and api_key_file is not None:
        raise ValueError(
            "--api-key (SPLASH_API_KEY) and --api-key-file cannot both be set"
        )
    if api_key_file is not None:
        return read_api_key_file(api_key_file)
    return api_key


def authenticate(headers, key):
    if key is None:
        return
    authorization = headers.get_all("Authorization", [])
    api_keys = headers.get_all("x-api-key", [])
    # Anthropic's SDK can send both headers: each only once, and each must be the key.
    supplied = list(api_keys)
    for header in authorization:
        scheme, separator, value = header.partition(" ")
        supplied.append(value if separator and scheme.lower() == "bearer" else None)
    if (
        not supplied
        or len(authorization) > 1
        or len(api_keys) > 1
        or not all(
            value is not None and hmac.compare_digest(value.encode(), key.encode())
            for value in supplied
        )
    ):
        raise APIError(401, "invalid or missing API key", "authentication_error")


def _forbidden(message):
    return APIError(403, message, "forbidden")


class OriginRefused(APIError):
    """A request from a page of an origin --allowed-origin does not admit."""

    def __init__(self, origin):
        super().__init__(
            403,
            f"Origin {origin} is not allowed; restart the server with "
            f"--allowed-origin {origin} to accept it",
            "forbidden",
        )
        self.origin = origin


class RefusedOriginLog:
    """Prints each refused origin once, as a browser hides the 403 from its page."""

    LIMIT = 32

    def __init__(self):
        self.lock = threading.Lock()
        # The origins printed, and the first one past LIMIT.
        self.origins = set()

    def report(self, origin):
        # Printing under the lock keeps the closing line last.
        with self.lock:
            if origin in self.origins or len(self.origins) > self.LIMIT:
                return
            self.origins.add(origin)
            if len(self.origins) > self.LIMIT:
                print_status("Refused · further Origins are not logged", error=True)
                return
            # Visible ASCII, as parse_origin admits, but of any length.
            shown = origin[:256]
            print_status(
                f"Refused · Origin {shown} · restart with --allowed-origin "
                f"{shlex.quote(shown)} to accept it",
                error=True,
            )


def socket_hosts(name):
    """The Host names a socket's own name gives: an IP address, none for a UNIX path."""
    return {name[0].lower()} if isinstance(name, tuple) else set()


def validate_headers(headers, allowed_hosts, allowed_origins):
    """Refuses a Host or Origin not served; gives Access-Control-Allow-Origin."""
    hosts = headers.get_all("Host", [])
    origins = headers.get_all("Origin", [])
    if len(hosts) != 1 or len(origins) > 1:
        raise _forbidden("expected one Host header and at most one Origin header")
    try:
        host, port = parse_authority(hosts[0])
    except ValueError:
        raise _forbidden("invalid Host header") from None
    if host not in allowed_hosts:
        # Keeps DNS-rebound pages out.
        raise _forbidden(
            f"Host {host} is not allowed; restart the server with "
            f"--allowed-host {host} to accept it"
        )
    if not origins:
        return None
    if ANY_ORIGIN in allowed_origins:
        return ANY_ORIGIN
    try:
        origin = parse_origin(origins[0])
    except ValueError:
        raise _forbidden("invalid Origin header") from None
    default_port = DEFAULT_PORTS.get(origin[0])
    if default_port is not None and origin[1:] == (
        host,
        default_port if port is None else port,
    ):
        # The server's own pages.
        return None
    if origin not in allowed_origins:
        raise OriginRefused(origins[0])
    return origins[0]

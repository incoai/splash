"""Streaming OpenCC character and phrase conversion for model text outputs.

Uses system ``libopencc`` via ``ctypes`` (zero Python package dependencies and
UTF-8 zero-overhead C conversion) with an optional fallback to the ``opencc``
Python module when present. Standard library only so both the launcher and
server can reference config helpers cleanly.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import importlib
import os
import sys
import threading
from pathlib import Path

# Canonical OpenCC preset configurations shipped by opencc-data / Homebrew opencc.
OPENCC_PRESETS = frozenset(
    {
        "hk2s",
        "hk2sp",
        "hk2t",
        "jp2t",
        "s2hk",
        "s2hkp",
        "s2jp",
        "s2t",
        "s2tw",
        "s2twp",
        "t2hk",
        "t2jp",
        "t2s",
        "t2tw",
        "tw2s",
        "tw2sp",
        "tw2t",
    }
)

_DATA_DIRS = (
    "/opt/homebrew/share/opencc",
    "/opt/homebrew/opt/opencc/share/opencc",
    "/usr/local/share/opencc",
    "/usr/local/opt/opencc/share/opencc",
    "/usr/share/opencc",
)

# Flush unbroken Han runs once they exceed this many characters, retaining enough
# trailing characters so left-to-right greedy dictionary segmentation stays
# identical to one-shot conversion across every OpenCC preset (max key len <= 15).
_MAX_BUFFERED_CHARS = 64
_MIN_TAIL_CHARS = 32


class OpenCCError(ValueError):
    """Raised when an OpenCC runtime library or config cannot be opened."""


def _candidate_libraries():
    candidates = []
    if env_lib := os.environ.get("OPENCC_LIB", "").strip():
        candidates.append(env_lib)
    if found := ctypes.util.find_library("opencc"):
        candidates.append(found)
    if sys.platform == "darwin":
        candidates.extend(
            (
                "/opt/homebrew/lib/libopencc.dylib",
                "/opt/homebrew/opt/opencc/lib/libopencc.dylib",
                "/usr/local/lib/libopencc.dylib",
                "/usr/local/opt/opencc/lib/libopencc.dylib",
                "libopencc.dylib",
            )
        )
    else:
        candidates.extend(
            (
                "libopencc.so",
                "libopencc.so.1.1",
                "libopencc.so.1",
                "/usr/lib/libopencc.so",
                "/usr/lib/libopencc.so.1.1",
                "/usr/lib/x86_64-linux-gnu/libopencc.so",
                "/usr/lib/x86_64-linux-gnu/libopencc.so.1.1",
                "/usr/lib/aarch64-linux-gnu/libopencc.so",
                "/usr/lib/aarch64-linux-gnu/libopencc.so.1.1",
                "/usr/lib64/libopencc.so",
                "/usr/lib64/libopencc.so.1.1",
            )
        )
    seen = set()
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            yield candidate


def _load_libopencc():
    for candidate in _candidate_libraries():
        if os.path.isabs(candidate) and not Path(candidate).exists():
            continue
        try:
            lib = ctypes.CDLL(candidate)
            open_fn = lib.opencc_open
            close_fn = lib.opencc_close
            convert_fn = lib.opencc_convert_utf8
            free_fn = lib.opencc_convert_utf8_free
        except (OSError, AttributeError):
            continue
        open_fn.argtypes = [ctypes.c_char_p]
        open_fn.restype = ctypes.c_void_p
        close_fn.argtypes = [ctypes.c_void_p]
        close_fn.restype = ctypes.c_int
        convert_fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        convert_fn.restype = ctypes.c_void_p
        free_fn.argtypes = [ctypes.c_void_p]
        free_fn.restype = None
        if hasattr(lib, "opencc_error"):
            lib.opencc_error.argtypes = []
            lib.opencc_error.restype = ctypes.c_char_p
        return lib
    return None


def _opencc_error_message(lib):
    if hasattr(lib, "opencc_error"):
        raw = lib.opencc_error()
        if raw:
            return raw.decode("utf-8", errors="replace")
    return "unknown OpenCC error"


def _resolve_config_spec(spec: str) -> str:
    value = spec.strip()
    is_explicit_path = "/" in value or "\\" in value or value.startswith("~")
    if is_explicit_path:
        path = Path(value).expanduser()
        if not path.is_file():
            raise OpenCCError(f"OpenCC config file not found: {spec}")
        return str(path)
    if value.endswith(".json") and Path(value).is_file():
        return str(Path(value))
    filename = value if value.endswith(".json") else f"{value}.json"
    search_dirs = []
    if env_dir := os.environ.get("OPENCC_DATA_DIR", "").strip():
        search_dirs.append(env_dir)
    search_dirs.extend(_DATA_DIRS)
    for directory in search_dirs:
        candidate = Path(directory) / filename
        if candidate.is_file():
            return str(candidate)
    return filename


class OpenCCConverter:
    """Thread-safe wrapper around ``libopencc`` (or Python ``opencc`` fallback)."""

    def __init__(self, config: str):
        self.config = config
        self._lock = threading.Lock()
        self._lib = None
        self._handle = None
        self._py_converter = None

        resolved = _resolve_config_spec(config)
        lib = _load_libopencc()
        if lib is not None:
            handle = lib.opencc_open(os.fsencode(resolved))
            invalid = ctypes.c_void_p(-1).value
            if not handle or handle == invalid:
                detail = _opencc_error_message(lib)
                raise OpenCCError(f"cannot open OpenCC config {config!r}: {detail}")
            self._lib = lib
            self._handle = handle
            return

        try:
            opencc_mod = importlib.import_module("opencc")
        except ImportError:
            hint = (
                "brew install opencc"
                if sys.platform == "darwin"
                else "install libopencc / opencc data files or pip install opencc-python-reimplemented"
            )
            raise OpenCCError(
                f"OpenCC requested ({config!r}) but libopencc was not found ({hint})"
            ) from None

        py_targets = (
            [resolved]
            if (os.path.isabs(resolved) or Path(resolved).is_file())
            else [resolved.removesuffix(".json"), resolved]
        )
        last_error: Exception | None = None
        for target in py_targets:
            try:
                self._py_converter = opencc_mod.OpenCC(target)
                last_error = None
                break
            except Exception as error:
                last_error = error
        if last_error is not None:
            raise OpenCCError(
                f"cannot open OpenCC config {config!r}: {last_error}"
            ) from last_error

    def convert(self, text: str) -> str:
        if not text:
            return text
        with self._lock:
            if self._py_converter is not None:
                return self._py_converter.convert(text)
            if self._handle is None or self._lib is None:
                raise OpenCCError("OpenCC converter is closed")
            encoded = text.encode("utf-8")
            ptr = self._lib.opencc_convert_utf8(self._handle, encoded, len(encoded))
            if not ptr:
                detail = _opencc_error_message(self._lib)
                raise RuntimeError(f"opencc_convert_utf8 failed: {detail}")
            try:
                return ctypes.string_at(ptr).decode("utf-8")
            finally:
                self._lib.opencc_convert_utf8_free(ptr)

    def close(self) -> None:
        with self._lock:
            if self._lib is not None and self._handle is not None:
                self._lib.opencc_close(self._handle)
                self._handle = None
            self._py_converter = None

    def __enter__(self) -> OpenCCConverter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_converter(config: str) -> OpenCCConverter:
    """Open an ``OpenCCConverter`` for CLI config name or path."""
    return OpenCCConverter(config)


def libopencc_available() -> bool:
    """Return True when a native ``libopencc`` shared library can be loaded."""
    return _load_libopencc() is not None


def _is_key_char(ch: str) -> bool:
    """Return True if ``ch`` can appear inside any OpenCC dictionary phrase.

    Only actual Han ranges (Unified Ideographs, Ext A–H, Compatibility),
    U+3007 ``〇``, ``·``, ``-``, and ``A``–``Z`` return True. Emoji, arrows,
    math symbols, Kana, Hangul, CJK punctuation, lowercase letters, digits,
    and whitespace all act as zero-latency boundaries.
    """
    code = ord(ch)
    if (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x323AF
        or code == 0x3007
    ):
        return True
    return ch == "·" or ch == "-" or ("A" <= ch <= "Z")


class OpenCCStreamFilter:
    """Incremental chunk-boundary-safe OpenCC converter for one streamed output.

    * Tool call payloads (between ``call_open`` and ``call_close`` tags) are
      passed through verbatim without conversion.
    * Prose and reasoning chunks emit immediately up to the last non-key
      character (ASCII, spaces, newlines, Kana, Hangul, punctuation).
    * Trailing Han characters stay buffered until a boundary, a long-run safe cut,
      a tag token, or ``flush()``.
    """

    def __init__(
        self,
        converter,
        call_open: str = "<tool_call>",
        call_close: str = "</tool_call>",
    ):
        self.converter = converter
        self.call_open = call_open
        self.call_close = call_close
        self._buf = ""
        self._in_tool_call = False

    def notify_tag(self, tag: str) -> None:
        if self.call_open and tag == self.call_open:
            self._in_tool_call = True
        elif self.call_close and tag == self.call_close:
            self._in_tool_call = False

    def feed(self, text: str) -> str:
        if not text:
            return ""
        if self._in_tool_call:
            if self._buf:
                text = self._buf + text
                self._buf = ""
            return text

        buf = self._buf + text
        out_parts = []

        # Emit everything up through the rightmost non-key character immediately;
        # no OpenCC dictionary entry can span across it.
        boundary = 0
        for index in range(len(buf) - 1, -1, -1):
            if not _is_key_char(buf[index]):
                boundary = index + 1
                break
        if boundary:
            piece = buf[:boundary]
            out_parts.append(
                piece if piece.isascii() else self.converter.convert(piece)
            )
            buf = buf[boundary:]

        # Guard against unbounded buffering on long punctuation-free Han runs.
        while len(buf) >= _MAX_BUFFERED_CHARS:
            if buf.isascii():
                out_parts.append(buf[:-1])
                buf = buf[-1:]
                break
            full = self.converter.convert(buf)
            split_at = self._find_safe_cut(buf, full)
            if split_at is None:
                break
            out_parts.append(self.converter.convert(buf[:split_at]))
            buf = buf[split_at:]

        self._buf = buf
        return "".join(out_parts)

    def _find_safe_cut(self, buf: str, full: str) -> int | None:
        max_cut = len(buf) - _MIN_TAIL_CHARS
        min_cut = max(1, max_cut - 24)
        for cut in range(max_cut, min_cut - 1, -1):
            head = self.converter.convert(buf[:cut])
            tail = self.converter.convert(buf[cut:])
            if head + tail == full:
                return cut
        return None

    def flush(self) -> str:
        if not self._buf:
            return ""
        buf = self._buf
        self._buf = ""
        if self._in_tool_call or buf.isascii():
            return buf
        return self.converter.convert(buf)

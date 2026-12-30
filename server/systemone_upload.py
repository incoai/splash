"""Bounded decoding of System One JSON and multipart uploads."""

import re
import sys

from . import json_codec
from .errors import APIError, RequestValidationError, field_error
from .protocol import MAX_IMAGE_SPANS

_CHUNK = 64 * 1024
_MAX_HEADER = 8 * 1024
_FILE_TYPES = {None, "image/png", "image/jpeg", "image/jpg", "application/octet-stream"}
_TOKEN = r"[!#$%&'*+.^_`|~a-zA-Z0-9-]+"
_PARAMETER = re.compile(
    rf';[ \t]*({_TOKEN})[ \t]*=[ \t]*({_TOKEN}|"(?:[^"\\]|\\.)*")[ \t]*'
)
_CONTROL = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")
_BOUNDARY = re.compile(r"[0-9A-Za-z'()+_,./:=? -]{1,70}")


def _check_size(size, limit):
    if size > limit:
        raise APIError(413, f"request body exceeds {limit} bytes", "request_too_large")


def _inflate(decoder, payload, limit, reserve):
    remaining = memoryview(payload)
    result = bytearray()
    while not decoder.eof:
        # Bound both sides of each step: zlib copies the unconsumed tail,
        # while zstd holds it internally until it needs input again.
        data = getattr(decoder, "unconsumed_tail", b"")
        if not data and getattr(decoder, "needs_input", True):
            if not remaining:
                raise APIError(400, "truncated compressed request body")
            data, remaining = remaining[:_CHUNK], remaining[_CHUNK:]
        # Probe for 1 byte past the limit; zero would mean unlimited output to zlib.
        capacity = min(_CHUNK, max(0, limit - len(result)) + 1)
        chunk = decoder.decompress(data, max_length=capacity)
        _check_size(len(result) + len(chunk), limit)
        if chunk:
            reserve(len(chunk))
            result.extend(chunk)
    if remaining or decoder.unused_data:
        raise APIError(400, "trailing data after compressed request body")
    return result


def _decode(payload, encoding, limit, reserve):
    if encoding == "identity":
        _check_size(len(payload), limit)
        return payload
    if encoding in ("gzip", "x-gzip"):
        import zlib

        try:
            decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
            return _inflate(decoder, payload, limit, reserve)
        except zlib.error:
            raise APIError(400, "invalid gzip request body") from None
    if encoding != "zstd":
        raise APIError(415, "unsupported Content-Encoding")
    try:
        if sys.version_info >= (3, 14):
            from compression import zstd
        else:
            from backports import zstd
    except ImportError:
        raise APIError(415, "zstd request decoding is unavailable") from None
    try:
        size = zstd.get_frame_info(payload).decompressed_size
        if size is not None:
            _check_size(size, limit)
        # HTTP zstd permits an 8 MiB window even for frames of unknown size.
        decoder = zstd.ZstdDecompressor(
            options={zstd.DecompressionParameter.window_log_max: 23}
        )
        return _inflate(decoder, payload, limit, reserve)
    except zstd.ZstdError:
        raise APIError(400, "invalid zstd request body") from None


def _json_object(payload):
    try:
        # Passing bytes to json.loads would also accept BOMs, UTF-16 and UTF-32.
        body = json_codec.loads(payload.decode("utf-8"))
    except UnicodeDecodeError:
        raise APIError(400, "JSON request body must be UTF-8") from None
    except ValueError:
        raise APIError(400, "invalid JSON request body") from None
    if not isinstance(body, dict):
        raise RequestValidationError(
            [field_error([], "request body must be an object")]
        )
    return body


def _field(value):
    """Read a media type or disposition with unambiguous, possibly quoted parameters."""
    main = value.partition(";")[0]
    pos = len(main)
    params = {}
    while pos < len(value):
        match = _PARAMETER.match(value, pos)
        if not match or match[1].lower() in params:
            raise APIError(400, "invalid or duplicate header parameter")
        param = match[2]
        if param.startswith('"'):
            param = re.sub(r"\\(.)", r"\1", param[1:-1])
        params[match[1].lower()] = param
        pos = match.end()
    return main.strip(" \t").lower(), params


def _part_headers(block):
    try:
        lines = block.decode("utf-8").split("\r\n")
    except UnicodeDecodeError:
        raise APIError(400, "invalid multipart headers") from None
    headers = {}
    for line in lines:
        key, colon, value = line.partition(":")
        if (
            not colon
            or not re.fullmatch(_TOKEN, key)
            or key.lower() in headers
            or _CONTROL.search(value)
        ):
            raise APIError(400, "invalid or duplicate multipart header")
        headers[key.lower()] = value
    if "content-transfer-encoding" in headers or "content-encoding" in headers:
        raise APIError(400, "multipart parts must be unencoded")
    disposition, params = _field(headers.get("content-disposition", ""))
    name = params.get("name", "")
    if disposition != "form-data" or not name.strip():
        raise APIError(400, "each multipart part needs a nonempty form-data name")
    media = None
    if "content-type" in headers:
        media, _ = _field(headers["content-type"])
    return name, media


def _multipart(payload, boundary):
    if not _BOUNDARY.fullmatch(boundary) or boundary.endswith(" "):
        raise APIError(400, "invalid multipart boundary")
    marker = b"--" + boundary.encode("ascii")
    if not payload.startswith(marker + b"\r\n"):
        raise APIError(400, "missing opening multipart boundary")
    # Match a whole delimiter line so a prefix in a file stays part of the file.
    delimiter = re.compile(rb"\r\n" + re.escape(marker) + rb"(--)?(?:\r\n|\Z)")
    pos = len(marker) + 2
    body = None
    files = {}
    while True:
        if len(files) >= MAX_IMAGE_SPANS:
            raise APIError(413, "too many multipart files")
        end = payload.find(b"\r\n\r\n", pos, pos + _MAX_HEADER + 4)
        if end < 0:
            if len(payload) - pos > _MAX_HEADER:
                raise APIError(413, "multipart headers too large")
            raise APIError(400, "incomplete multipart headers")
        name, media = _part_headers(payload[pos:end])
        start = end + 4
        match = delimiter.search(payload, start)
        if not match:
            raise APIError(400, "missing closing multipart boundary")
        if body is None:
            if name != "request" or media != "application/json":
                raise APIError(400, "first part must be an application/json request")
            body = _json_object(payload[start : match.start()])
        else:
            if name == "request" or name in files:
                raise APIError(400, "multipart part names must be unique")
            if media not in _FILE_TYPES:
                raise APIError(400, "unsupported multipart file Content-Type")
            files[name] = bytes(memoryview(payload)[start : match.start()])
        pos = match.end()
        if match[1]:
            if pos != len(payload):
                raise APIError(400, "trailing data after multipart request")
            return body, files


def parse_upload(
    payload, content_type, encoding, limit, reserve
) -> tuple[dict, dict[str, bytes]]:
    """The caller charged the wire bytes. Charge the full decoded body on compression."""
    if len(content_type) > _MAX_HEADER:
        raise APIError(413, "Content-Type header too large")
    if _CONTROL.search(content_type):
        raise APIError(400, "invalid Content-Type header")
    media, params = _field(content_type)
    if media != "multipart/form-data" and not re.fullmatch(
        rf"application/(?:{_TOKEN}\+)?json", media
    ):
        raise APIError(
            415, "Content-Type must be application/json or multipart/form-data"
        )
    payload = _decode(payload, encoding, limit, reserve)
    if media == "multipart/form-data":
        return _multipart(payload, params.get("boundary", ""))
    return _json_object(payload), {}

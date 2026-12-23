"""The fields of a form, as clients send files (multipart/form-data, RFC 7578)."""

from dataclasses import dataclass
from email.parser import BytesHeaderParser

from .errors import APIError

CONTENT_TYPE = "multipart/form-data"
MAX_PARTS = 64
MAX_HEAD_BYTES = 16 * 1024


@dataclass(frozen=True)
class File:
    # As its client names it: no path of this Mac's.
    name: str
    content_type: str
    data: bytes | memoryview


def fields(payload, boundary):
    """The values of each field of the form payload, by its name and in their
    order: a File for a part that names one, a view of payload, and else its text."""
    whole = memoryview(payload)
    delimiter = b"\r\n--" + boundary.encode("latin-1", "replace")
    # No line has to come before the first delimiter.
    first = payload.find(delimiter[2:])
    end = first - 2 if first >= 0 else len(payload)
    found = {}
    for _ in range(MAX_PARTS + 1):
        start = end + len(delimiter)
        if payload.startswith(b"--", start):
            return found
        end = payload.find(delimiter, start)
        head = payload.find(b"\r\n\r\n", start, min(end, start + MAX_HEAD_BYTES))
        if end < 0 or head < 0:
            break
        name, value = _part(bytes(whole[start:head]), whole[head + 4 : end])
        found.setdefault(name, []).append(value)
    raise APIError(
        400, f"the body must be a whole {CONTENT_TYPE} of at most {MAX_PARTS} parts"
    )


def _part(head, content):
    headers = BytesHeaderParser().parsebytes(head.lstrip())
    name = headers.get_param("name", header="Content-Disposition")
    if not isinstance(name, str):
        raise APIError(400, "each part of the body must name its field")
    file = headers.get_filename()
    if file is not None:
        return name, File(file, headers.get_content_type(), content)
    try:
        return name, str(content, "utf-8")
    except UnicodeDecodeError:
        raise APIError(400, f"{name} must be a file or UTF-8 text") from None

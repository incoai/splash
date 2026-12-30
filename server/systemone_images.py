"""System One image uploads and literal references in JSON string values."""

import base64
import hashlib
import io
import json
import struct
import threading
import zlib
from collections import deque

from . import images, json_codec
from .chat_messages import media_part
from .errors import APIError, ImageCountError
from .lru import LRUCache, memoized
from .protocol import MAX_IMAGE_SPANS

MAX_FILE_BYTES = 16 << 20
MAX_REQUEST_BYTES = 32 << 20
MAX_REFERENCE_BYTES = 1024
MAX_REFERENCE_TOTAL = 65536
MAX_SIDE = 1568
# Bound work even on tiny, highly compressed files and arrays of single digits.
MAX_DECODED_PIXELS = 256 << 20
MAX_VALUES = 1 << 20
MAX_CHUNKS = 65536
BLOCK = 16384


def _too_large(message):
    return APIError(413, message, "request_too_large")


def _check_assets(assets, files):
    """Check the names and ownership of all parts before decoding the first file."""
    if not isinstance(assets, dict) or not isinstance(files, dict):
        raise APIError(400, "assets must be an object of images")
    claimed = set()
    total = 0
    for ref, asset in assets.items():
        if not isinstance(ref, str) or not ref or ref.isspace():
            raise APIError(400, "image references must be nonblank strings")
        try:
            size = len(ref) if len(ref) > MAX_REFERENCE_BYTES else len(ref.encode())
        except UnicodeError:
            raise APIError(400, "image references must be valid UTF-8") from None
        if size > MAX_REFERENCE_BYTES:
            raise _too_large("an image reference exceeds 1024 UTF-8 bytes")
        total += size
        if total > MAX_REFERENCE_TOTAL:
            raise _too_large("image references exceed 65536 UTF-8 bytes in total")
        if (
            not isinstance(asset, dict)
            or asset.get("type", "image") != "image"
            or not asset.keys() <= {"type", "part", "format", "data_base64"}
        ):
            raise APIError(400, "expected an image asset with part or data_base64")
        if "part" not in asset or "format" in asset:
            if asset.get("format") not in ("png", "jpg", "jpeg"):
                raise APIError(400, "image format must be png, jpg or jpeg")
        if "part" in asset:
            name = asset["part"]
            if (
                not isinstance(name, str)
                or not name.strip()
                or name == "request"
                or name in claimed
                or not isinstance(files.get(name), bytes)
            ):
                raise APIError(400, "invalid, missing or reused image part")
            claimed.add(name)
    if len(claimed) != len(files):
        raise APIError(400, "unclaimed multipart file")


def _decode_base64(text):
    if not isinstance(text, str) or not text:
        raise APIError(400, "image data_base64 is required without a part")
    if len(text) > 4 * ((MAX_FILE_BYTES + 2) // 3):
        raise _too_large("image file exceeds 16 MiB")
    try:
        raw = base64.b64decode(text, validate=True)
        # Strict decoding can still accept excess padding or nonzero padding bits.
        tail = raw[-(len(raw) % 3 or 3) :]
        if len(text) % 4 or base64.b64encode(tail).decode("ascii") != text[-4:]:
            raise ValueError
        return raw
    except ValueError:
        raise APIError(400, "invalid standard base64 image data") from None


def _check_dimensions(width, height, pixels_left):
    # Both side limits also bound the area to 280² through 1568².
    if max(width, height) > MAX_SIDE:
        raise _too_large("image width and height must not exceed 1568 pixels")
    if min(width, height) < 280:
        raise APIError(400, "each image side must be at least 280 pixels")
    if width * height > pixels_left:
        raise _too_large("too many decoded image pixels in one request")


def _png_bytes(raw, pixels_left):
    """Each row has a filter byte, including in each of the 7 Adam7 passes."""
    width, height, depth, color, compression, filters, interlace = struct.unpack_from(
        ">IIBBBBB", raw, 16
    )
    _check_dimensions(width, height, pixels_left)
    if compression or filters or interlace > 1 or depth not in (1, 2, 4, 8, 16):
        raise ValueError("invalid PNG header")
    bits = depth * {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
    if not interlace:
        return height * (1 + (width * bits + 7) // 8)
    size = 0
    for x, y, dx, dy in (
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ):
        columns = len(range(x, width, dx))
        size += len(range(y, height, dy)) * (1 + (columns * bits + 7) // 8)
    return size


def _png_source(raw, pixels_left):
    """Check chunk CRCs and the complete zlib stream before passing pixels to Pillow."""
    if raw[8:16] != b"\0\0\0\rIHDR":
        raise ValueError("invalid PNG header")
    remaining = _png_bytes(raw, pixels_left)
    stream = zlib.decompressobj()
    data = memoryview(raw)
    source = io.BytesIO()
    source.write(data[:8])
    pos = 8
    for _ in range(MAX_CHUNKS):
        length, kind = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + length
        (crc,) = struct.unpack_from(">I", data, end)
        if zlib.crc32(data[pos + 4 : end]) != crc:
            raise ValueError("bad PNG checksum")
        if kind == b"IHDR" and pos != 8:
            raise ValueError("invalid PNG header")
        if kind in (b"acTL", b"fcTL", b"fdAT"):
            raise APIError(400, "animated PNG images are not supported")
        if kind == b"IDAT":
            for offset in range(pos + 8, end, 65536):
                chunk = data[offset : min(offset + 65536, end)]
                while chunk:
                    remaining -= len(stream.decompress(chunk, 65536))
                    if remaining < 0 or stream.unused_data:
                        raise ValueError("excess PNG image data")
                    chunk = stream.unconsumed_tail
        # Discard ancillary metadata before the decoder can inflate text or profiles.
        if kind in (b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND"):
            source.write(data[pos : end + 4])
        elif not kind[:1].islower():
            raise ValueError("unknown critical PNG chunk")
        pos = end + 4
        if kind == b"IEND":
            if length or pos != len(raw) or remaining or not stream.eof:
                raise ValueError("incomplete or trailing PNG data")
            return source
    raise APIError(400, "too many PNG chunks")


def _jpeg_source(raw):
    """Skip thumbnails by segment length and require one complete image."""
    pos = 2
    scans = 0
    in_scan = False
    for _ in range(MAX_CHUNKS):
        marker = images._JPEG_SEGMENT.search(raw, pos)
        if not marker:
            break
        gap = marker.start() - pos
        if in_scan:
            if not gap:
                break
        elif raw.count(b"\xff", pos, marker.start()) != gap:
            break
        code = raw[marker.end() - 1]
        if code == 0xD9:
            if scans and marker.end() == len(raw):
                return io.BytesIO(raw)
            break
        in_scan = code == 0xDA
        if in_scan:
            scans += 1
            if scans > images.MAX_JPEG_SCANS:
                break
        (length,) = struct.unpack_from(">H", raw, marker.end())
        if length < 2:
            break
        pos = marker.end() + length
    raise APIError(400, "invalid JPEG segments or too many scans")


def _image_kind(raw, declared):
    if len(raw) > MAX_FILE_BYTES:
        raise _too_large("image file exceeds 16 MiB")
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        kind = "png"
    elif raw.startswith(b"\xff\xd8\xff"):
        kind = "jpeg"
    else:
        raise APIError(400, "expected a PNG or JPEG image")
    if declared is not None and ("jpeg" if declared == "jpg" else declared) != kind:
        raise APIError(400, "image format does not match the uploaded file")
    return kind


def _process(raw, kind, pixels_left):
    """Re-encode the stored pixels without orientation, profiles or comments."""
    from PIL import Image

    try:
        source = _png_source(raw, pixels_left) if kind == "png" else _jpeg_source(raw)
        with Image.open(source, formats=(kind.upper(),)) as image:
            if image.format != kind.upper() or getattr(image, "is_animated", False):
                raise APIError(400, "expected a still PNG or JPEG image")
            _check_dimensions(*image.size, pixels_left)
            image.load()
            transparency = image.info.get("transparency")
            image.info.clear()
            output = io.BytesIO()
            if kind == "png":
                image.save(output, "PNG", transparency=transparency)
            else:
                image.save(output, "JPEG", quality="keep")
            return output.getvalue(), image.width * image.height
    except APIError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise _too_large("image dimensions are too large") from None
    except Exception as error:
        raise APIError(400, "invalid or damaged image") from error


class SourceCache:
    """Keep only sanitized bytes. Repeated uploads skip decoding and re-encoding."""

    def __init__(self):
        self._entries = LRUCache(8 << 20, capacity=128)
        self._lock = threading.Lock()

    def process(self, raw, declared, pixels_left, salt):
        # The format declaration and request budgets still apply on a hit.
        kind = _image_kind(raw, declared)
        key = salt, hashlib.sha256(raw).digest()

        def prepare():
            data, pixels = _process(raw, kind, pixels_left)
            return (data, pixels), len(data)

        data, pixels = memoized(self._entries, self._lock, key, prepare)
        if pixels > pixels_left:
            raise _too_large("too many decoded image pixels in one request")
        return kind, data, pixels


class _Matcher:
    """A reversed Aho-Corasick trie finds the longest match at each position."""

    def __init__(self, refs):
        self.single = next(iter(refs)) if len(refs) == 1 else None
        self.longest = max(map(len, refs), default=0)
        self.edges = [{}]
        self.fail = [0]
        self.match = [None]
        for ref in refs:
            node = 0
            for char in reversed(ref):
                node = self.edges[node].setdefault(char, len(self.edges))
                if node == len(self.edges):
                    self.edges.append({})
                    self.fail.append(0)
                    self.match.append(None)
            self.match[node] = ref
        queue = deque(self.edges[0].values())
        while queue:
            node = queue.popleft()
            for char, child in self.edges[node].items():
                fallback = self._step(self.fail[node], char)
                self.fail[child] = fallback
                self.match[child] = self.match[child] or self.match[fallback]
                queue.append(child)

    def _step(self, node, char):
        while node and char not in self.edges[node]:
            node = self.fail[node]
        return self.edges[node].get(char, 0)

    def matches(self, text, start, stop):
        # Look ahead by up to 1023 characters so a block boundary cannot split a match.
        end = min(len(text), stop + self.longest - 1)
        if self.single:
            while (index := text.find(self.single, start, end)) >= 0:
                yield index, self.single
                start = index + len(self.single)
            return
        node = 0
        hits = []
        for index in range(end - 1, start - 1, -1):
            node = self._step(node, text[index])
            if index < stop and (ref := self.match[node]):
                hits.append((index, ref))
        for index, ref in reversed(hits):
            if index >= start:
                yield index, ref
                start = index + len(ref)


class _Expansion:
    """One JSON walk for admission and rendering. Only rendering keeps the text."""

    def __init__(self, assets):
        self.assets = assets
        self.used = set()
        self.remaining = MAX_REQUEST_BYTES
        self.next_check = self.remaining - 65536
        self.values = 0
        self.image_count = 0
        self.parts = []
        self.buffer = None
        assets._checkpoint()

    def render(self, value):
        self.buffer = io.StringIO()
        self.value(value)
        self.flush()
        self.buffer = None
        return self.parts

    def _charge(self, size):
        self.remaining -= size
        if self.remaining < 0:
            raise _too_large("expanded request exceeds 32 MiB")
        if self.remaining <= self.next_check:
            self.assets._checkpoint()
            self.next_check = self.remaining - 65536

    def text(self, text):
        self._charge(len(text.encode("utf-8", "surrogatepass")))
        if self.buffer is not None:
            self.buffer.write(text)

    def flush(self):
        if self.buffer.tell():
            self.parts.append({"type": "text", "text": self.buffer.getvalue()})
            self.buffer = io.StringIO()

    def _image(self, ref):
        url, size = self.assets._images[ref]
        self.used.add(ref)
        self._charge(size)
        if self.buffer is not None:
            self.image_count += 1
            if self.image_count > MAX_IMAGE_SPANS:
                raise ImageCountError()
            self.flush()
            self.parts.append(media_part(url, "image_url"))

    def _fragment(self, text):
        self.text(json.dumps(text, ensure_ascii=False)[1:-1])

    def _string(self, value, expand):
        self.text('"')
        start = 0
        while start < len(value):
            stop = min(len(value), start + BLOCK)
            if expand:
                for index, ref in self.assets._matcher.matches(value, start, stop):
                    if start < index:
                        self._fragment(value[start:index])
                    self._image(ref)
                    start = index + len(ref)
            if start < stop:
                self._fragment(value[start:stop])
                start = stop
        self.text('"')

    def mapping(self, obj, emit):
        if not isinstance(obj, dict):
            raise APIError(400, "expected a JSON object")
        self.text("{")
        for index, (key, item) in enumerate(obj.items()):
            if not isinstance(key, str):
                raise APIError(400, "JSON object keys must be strings")
            if index:
                self.text(", ")
            self._string(key, False)
            self.text(": ")
            emit(key, item)
        self.text("}")

    def value(self, value, depth=0, expand=True):
        self.values += 1
        if self.values > MAX_VALUES:
            raise _too_large("too many JSON values in the image request")
        if depth >= json_codec.MAX_DEPTH and isinstance(value, (dict, list)):
            raise APIError(400, "image request JSON is nested too deeply")
        if isinstance(value, dict):
            self.mapping(value, lambda _, item: self.value(item, depth + 1, expand))
        elif isinstance(value, list):
            self.text("[")
            for index, item in enumerate(value):
                if index:
                    self.text(", ")
                self.value(item, depth + 1, expand)
            self.text("]")
        elif isinstance(value, str):
            self._string(value, expand)
        elif value is None or isinstance(value, (int, float)):
            try:
                self.text(json.dumps(value, ensure_ascii=False, allow_nan=False))
            except ValueError:
                raise APIError(400, "expected a finite JSON value") from None
        else:
            raise APIError(400, "expected a JSON value")


class Assets:
    """Request-local catalog. Each use shares the same immutable data URL."""

    def __init__(self, assets, files, *, reserve, checkpoint, cache=None, cache_salt=0):
        checkpoint()
        _check_assets(assets, files)
        if cache is None:
            cache = SourceCache()
        self._checkpoint = checkpoint
        self._images = {}
        self.source_bytes = 0
        self.state_images = 0
        self._state = None
        self._state_parts = None
        pixels_left = MAX_DECODED_PIXELS
        remaining = MAX_REQUEST_BYTES
        for ref, asset in assets.items():
            checkpoint()
            raw = (
                files[asset["part"]]
                if "part" in asset
                else _decode_base64(asset.get("data_base64"))
            )
            kind, data, pixels = cache.process(
                raw, asset.get("format"), pixels_left, cache_salt
            )
            checkpoint()
            pixels_left -= pixels
            remaining -= len(data)
            if remaining < 0:
                raise _too_large("processed images exceed 32 MiB in total")
            prefix = f"data:image/{kind};base64,"
            reserve(len(prefix) + 4 * ((len(data) + 2) // 3))
            url = prefix + base64.b64encode(data).decode("ascii")
            self._images[ref] = url, len(data)
            self.source_bytes += len(url)
        self._matcher = _Matcher(self._images)
        checkpoint()

    def validate_references(self, state, questions, **fields):
        """Charge state once and every original question, including singletons."""
        walk = _Expansion(self)

        def field(name, value):
            walk.value(value, expand=name in ("instructions", "criteria"))

        def top(name, value):
            if name == "state":
                # Render the shared state once for up to 64 prompts.
                self._state, self._state_parts = value, walk.render(value)
                self.state_images = walk.image_count
            elif name == "questions":
                walk.mapping(value, lambda _, question: walk.mapping(question, field))
            else:
                walk.value(value, expand=False)

        fields.pop("assets", None)
        walk.mapping({"state": state, "questions": questions, **fields}, top)
        if len(walk.used) != len(self._images):
            raise APIError(400, "unreferenced image asset")

    def parts(self, value):
        """The JSON text of one value, with its references replaced by image parts."""
        if value is self._state and self._state_parts is not None:
            return self._state_parts
        return _Expansion(self).render(value)

"""Decodes images into patch-aligned uint8 RGB, as each family's tower takes them."""

import base64
import hashlib
import io
import itertools
import math
import re
import struct
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from .lru import LRUCache

PATCH = 16
MERGE = 2
FACTOR = PATCH * MERGE
INKLING_PATCH = 20
INKLING_FACTOR = INKLING_PATCH * MERGE
MUSE_PATCH = 14
MUSE_FACTOR = MUSE_PATCH * MERGE
# The checkerboard Inkling's preprocessing composites a transparent image onto.
CHECKERBOARD = 8
CHECKERBOARD_GREYS = (204, 153)
# Qwen3-VL's shortest_edge floor.
MIN_PIXELS = 65_536
# 16,384 patches, the protocol's per-image ceiling.
MAX_PIXELS = 4_194_304
# The longer side over the shorter, at most (Qwen2-VL's smart resize).
MAX_ASPECT = 200
# Bounds the work of a full-resolution decode, whatever the resized budget.
MAX_SOURCE_PIXELS = 32 * 1024 * 1024
# A larger JPEG decodes reduced, though its decoder still visits every block.
MAX_JPEG_SOURCE_PIXELS = 2 * MAX_SOURCE_PIXELS
# Each scan visits every block, however few bytes it holds: pixels bound only one.
MAX_JPEG_SCANS = 100
MAX_IMAGE_BYTES = 32 * 1024 * 1024
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP", "GIF")


class ImageError(ValueError):
    pass


# Anthropic's words, on which Claude Code replaces the image instead of failing.
UNPROCESSABLE = "Could not process image"


@dataclass(frozen=True, slots=True)
class PreparedImage:
    grid_height: int
    grid_width: int
    pixels: bytes
    digest_lo: int
    digest_hi: int
    # The side of a grid patch in pixels.
    patch: int = PATCH
    # The image's own size before its padding; zero, the whole grid.
    content_height: int = 0
    content_width: int = 0
    # The grids its pixels hold back to back, a temporal group's for a video.
    frames: int = 1
    # The side of the square of merged cells the tower averages into one token.
    pool: int = 1
    # Whether the tower ends each merged row with a newline token.
    newline: bool = False

    @property
    def tokens(self) -> int:
        """Merged language tokens the image occupies."""
        side = MERGE * self.pool
        return (self.grid_height // side) * (self.grid_width // side + self.newline)


# Taken beside the standard alphabet: whitespace and the URL-safe characters.
_BASE64_ALPHABET = bytes.maketrans(b"-_", b"+/")
_BASE64_WHITESPACE = b" \t\n\r"


def data_url_header(url: str) -> tuple[str, int]:
    """The header and payload offset, without copying the base64 text."""
    end = url.find(",")
    return (url[:end], end + 1) if end >= 0 else (url, len(url))


def decode_base64(encoded: str, start: int = 0) -> bytes:
    """Decodes base64, standard or URL-safe, wrapped or not, padded or not."""
    text = encoded[start:].encode("ascii")
    # Avoid a second full-size copy of an ordinary data URL's payload.
    if any(char in text for char in b"-_" + _BASE64_WHITESPACE):
        text = text.translate(_BASE64_ALPHABET, _BASE64_WHITESPACE)
    text += b"=" * (-len(text) % 4)
    return base64.b64decode(text, validate=True)


def base64_limit(size: int) -> int:
    """The longest base64 text of `size` bytes: padded, and wrapped at 76 columns."""
    characters = 4 * ((size + 2) // 3)
    return characters + 2 * ((characters + 75) // 76)


def decode_data_url(url) -> bytes:
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ImageError("only data: image URLs are supported")
    header, start = data_url_header(url)
    if ";base64" not in header:
        raise ImageError("image data URLs must be base64-encoded")
    if len(url) - start > base64_limit(MAX_IMAGE_BYTES):
        raise ImageError("image exceeds the size limit")
    try:
        raw = decode_base64(url, start)
    except (ValueError, TypeError) as error:
        raise ImageError("image data URL is not valid base64") from error
    if len(raw) > MAX_IMAGE_BYTES:
        raise ImageError("image exceeds the size limit")
    return raw


def max_patches(max_pixels: int) -> int:
    """The most patches within max_pixels: a multiple of 4, as sides are merge units."""
    return max_pixels // (PATCH * PATCH) // 4 * 4


def round_to_factor(side: int) -> int:
    """To whole merge units, half to even, as Qwen's processor rounds."""
    return round(side / FACTOR) * FACTOR


def round_half_up(side: int) -> int:
    """To whole merge units, at least one, as llama.cpp's calc_size_preserved_ratio
    rounds."""
    return max(FACTOR, math.floor(side / FACTOR + 0.5) * FACTOR)


def smart_resize(
    height: int,
    width: int,
    max_pixels: int,
    min_pixels: int = MIN_PIXELS,
    rounding: Callable[[int], int] = round_to_factor,
) -> tuple[int, int]:
    """Qwen2-VL's smart resize: merge-aligned sides within the pixel budget."""
    if max(height, width) / min(height, width) > MAX_ASPECT:
        raise ImageError(f"absolute aspect ratio must be at most {MAX_ASPECT}")
    h_bar, w_bar = rounding(height), rounding(width)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w_bar = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / FACTOR) * FACTOR
        w_bar = math.ceil(width * beta / FACTOR) * FACTOR
    # Upscaling to the minimum can overshoot a small cap, which takes precedence.
    while h_bar * w_bar > max_pixels:
        if h_bar >= w_bar and h_bar > FACTOR:
            h_bar -= FACTOR
        else:
            w_bar -= FACTOR
    return h_bar, w_bar


# A marker that a length follows, or EOI; TEM, RSTn, SOI and reserved ones have none.
_JPEG_SEGMENT = re.compile(rb"\xff[\xc0-\xcf\xd9-\xfe]")


def _jpeg_scans(payload: bytes) -> int:
    """The SOS markers before a JPEG's EOI, stepping over each segment by its length."""
    scans = 0
    position = 2
    while marker := _JPEG_SEGMENT.search(payload, position):
        code = payload[marker.start() + 1]
        if code == 0xD9:
            break
        if code == 0xDA:
            scans += 1
        length = payload[marker.end() : marker.end() + 2]
        position = marker.end() + int.from_bytes(length, "big")
    return scans


def _open(payload: bytes, size: Callable[[int, int], tuple[int, int]]):
    """The image, and what `size` gives its stored sides, asked before any decoding."""
    from PIL import Image

    jpeg = payload.startswith(b"\xff\xd8")
    scans = _jpeg_scans(payload) if jpeg else 0
    if scans > MAX_JPEG_SCANS:
        raise ImageError(UNPROCESSABLE)
    decoded = Image.open(io.BytesIO(payload), formats=IMAGE_FORMATS)
    pixels = decoded.height * decoded.width
    if pixels <= MAX_SOURCE_PIXELS:
        sides = size(decoded.height, decoded.width)
        if decoded.mode == "I;16":
            # Pillow's conversion cuts 16-bit gray off at 255 instead of scaling it.
            decoded = decoded.point(lambda value: value / 256)
        return decoded, sides
    # A multi-picture JPEG (MPO) decodes its first picture.
    if decoded.format not in ("JPEG", "MPO"):
        raise ImageError(
            f"source image exceeds the pixel limit: {pixels} pixels > "
            f"{MAX_SOURCE_PIXELS} for a {decoded.format} image, "
            f"{MAX_JPEG_SOURCE_PIXELS} for a JPEG"
        )
    if pixels > MAX_JPEG_SOURCE_PIXELS:
        raise ImageError(
            f"source image exceeds the pixel limit: {pixels} pixels > "
            f"{MAX_JPEG_SOURCE_PIXELS} for a JPEG image"
        )
    # The blocks visited are bounded, not the scans or the pixels alone.
    if scans * pixels > MAX_JPEG_SCANS * MAX_SOURCE_PIXELS:
        raise ImageError(UNPROCESSABLE)
    height, width = size(decoded.height, decoded.width)
    decoded.draft("RGB", (width, height))
    # Pillow decodes a JPEG it cannot draft at its full size.
    if decoded.height * decoded.width > MAX_SOURCE_PIXELS:
        raise ImageError(UNPROCESSABLE)
    return decoded, (height, width)


def _upright(decoded):
    """Turns an image upright in place; whether its sides swapped, by its EXIF tag."""
    from PIL import ExifTags, ImageOps

    stored = decoded.size
    try:
        decoded.load()
        orientation = decoded.getexif().get(ExifTags.Base.Orientation)
        ImageOps.exif_transpose(decoded, in_place=True)
    except Exception:
        # A malformed tag leaves the stored orientation.
        return decoded.size != stored
    return orientation in (5, 6, 7, 8)


def digest(grid_height, grid_width, pixels, content=None):
    """The 128-bit digest of a grid's pixels and, for a padded image, its own size."""
    head = struct.pack("<II", grid_height, grid_width)
    if content is not None:
        head += struct.pack("<II", *content)
    digest = hashlib.sha256(head)
    digest.update(pixels)
    return struct.unpack_from("<QQ", digest.digest())


def prepare(
    payload: bytes,
    max_pixels: int = MAX_PIXELS,
    *,
    min_pixels: int = MIN_PIXELS,
    rounding: Callable[[int], int] = round_to_factor,
    resample: str = "BICUBIC",
    newline: bool = False,
) -> PreparedImage:
    """Decode, convert to RGB, resize into the grid by the PIL filter named `resample`,
    and digest the pixels."""
    from PIL import Image

    try:
        decoded, (height, width) = _open(
            payload,
            lambda height, width: smart_resize(
                height, width, max_pixels, min_pixels, rounding
            ),
        )
        with decoded:
            if _upright(decoded):
                height, width = width, height
            if decoded.has_transparency_data:
                # As Qwen's preprocessing: transparent pixels usually store black.
                rgba = decoded.convert("RGBA")
                image = Image.new("RGB", rgba.size, (255, 255, 255))
                image.paste(rgba, mask=rgba)
            else:
                image = decoded.convert("RGB")
            if (image.height, image.width) != (height, width):
                image = image.resize((width, height), Image.Resampling[resample])
            pixels = image.tobytes()
    except ImageError:
        raise
    except Exception as error:
        raise ImageError(UNPROCESSABLE) from error
    grid_height, grid_width = height // PATCH, width // PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(
        grid_height, grid_width, pixels, digest_lo, digest_hi, newline=newline
    )


# The min_pixels of Hy4-flash's processor_config.json.
HY4_MIN_PIXELS = 4_096


def prepare_hy4(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """As llama.cpp's hy_v4_flash preprocessing resizes."""
    return prepare(
        payload,
        max_pixels,
        min_pixels=HY4_MIN_PIXELS,
        rounding=round_half_up,
        resample="LANCZOS",
        newline=True,
    )


def inkling_size(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """The image's own size, scaled down only if its padded tokens exceed the budget."""
    tokens = max_patches(max_pixels) // (MERGE * MERGE)

    def fits(first, second):
        return (
            math.ceil(first / INKLING_FACTOR) * math.ceil(second / INKLING_FACTOR)
            <= tokens
        )

    if fits(height, width):
        return height, width
    longer, shorter = max(height, width), min(height, width)

    def scaled(side):
        """The shorter side, scaled as the longer one is to side."""
        return max(1, (shorter * side + longer // 2) // longer)

    # The tokens grow with the longer side: bisect for the largest that fits.
    low, high = 1, longer
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle, scaled(middle)):
            low = middle
        else:
            high = middle - 1
    return (low, scaled(low)) if height >= width else (scaled(low), low)


def composite_on_checkerboard(rgba):
    """An RGBA image over Inkling's checkerboard, rounded as its processor does."""
    import numpy as np
    from PIL import Image

    values = np.asarray(rgba)
    height, width = values.shape[:2]
    composite = np.empty((height, width, 3), np.uint8)
    columns = (np.arange(width) // CHECKERBOARD)[None, :]
    band = max(1, (1 << 20) // width)
    for top in range(0, height, band):
        rows = (np.arange(top, min(top + band, height)) // CHECKERBOARD)[:, None]
        grey = np.where((rows + columns) % 2 == 0, *CHECKERBOARD_GREYS)
        grey = grey.astype(np.uint32)[..., None]
        part = values[top : top + band].astype(np.uint32)
        alpha = part[..., 3:]
        composite[top : top + band] = (
            part[..., :3] * alpha + grey * (255 - alpha) + 127
        ) // 255
    return Image.fromarray(composite, "RGB")


def prepare_inkling(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """An image as Inkling 2 takes it; the encoder reads its zero padding as -1."""
    from PIL import Image

    try:
        decoded, (height, width) = _open(
            payload, lambda height, width: inkling_size(height, width, max_pixels)
        )
        with decoded:
            if _upright(decoded):
                height, width = width, height
            # Resized before it is composited, so that the squares keep their 8 pixels.
            transparent = decoded.has_transparency_data
            image = decoded.convert("RGBA" if transparent else "RGB")
            if (image.height, image.width) != (height, width):
                image = image.resize((width, height), Image.Resampling.BILINEAR)
            if transparent:
                image = composite_on_checkerboard(image)
            grid_height = math.ceil(height / INKLING_FACTOR) * MERGE
            grid_width = math.ceil(width / INKLING_FACTOR) * MERGE
            canvas = Image.new(
                "RGB", (grid_width * INKLING_PATCH, grid_height * INKLING_PATCH)
            )
            canvas.paste(image, (0, 0))
            pixels = canvas.tobytes()
    except ImageError:
        raise
    except Exception as error:
        raise ImageError(UNPROCESSABLE) from error
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels, (height, width))
    return PreparedImage(
        grid_height,
        grid_width,
        pixels,
        digest_lo,
        digest_hi,
        INKLING_PATCH,
        height,
        width,
    )


def nearest_grid(height: int, width: int, side: int, cells: int):
    """Muse's smart_resize in rows and columns; None if one row exceeds `cells`."""
    # Ties go by the set's order, as in the reference: keep its expression.
    rows, columns = height / side, width / side
    ratio = columns / rows
    if rows * columns > cells:
        rows = (cells / ratio) ** 0.5
        columns = rows * ratio
    grids = list(
        set(
            itertools.product(
                [math.floor(rows), math.ceil(rows)],
                [math.floor(columns), math.ceil(columns)],
            )
        )
    )
    grids = [grid for grid in grids if min(grid) >= 1 and grid[0] * grid[1] <= cells]
    if not grids:
        return None
    return min(grids, key=lambda grid: abs(grid[0] / grid[1] - height / width))


def muse_size(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """The size in whole 28-pixel tokens within the token budget."""
    tokens = max_patches(max_pixels) // (MERGE * MERGE)
    grid = nearest_grid(height, width, MUSE_FACTOR, tokens)
    if grid is None:
        raise ImageError(
            f"image is too narrow: one row of {MUSE_FACTOR}-pixel tokens along "
            f"it exceeds the limit of {tokens} tokens an image"
        )
    rows, columns = grid
    return rows * MUSE_FACTOR, columns * MUSE_FACTOR


def prepare_muse(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """An image as Muse Glimmer takes it; transparent pixels show their colour."""
    from PIL import Image

    stored = []

    def size(height, width):
        """The larger of the stored and the turned sides' grids, on each side."""
        stored[:] = height, width
        sizes = (
            muse_size(height, width, max_pixels),
            muse_size(width, height, max_pixels)[::-1],
        )
        return tuple(map(max, *sizes))

    try:
        decoded, _ = _open(payload, size)
        with decoded:
            if _upright(decoded):
                stored.reverse()
            height, width = muse_size(*stored, max_pixels)
            image = decoded.convert("RGB")
            if (image.height, image.width) != (height, width):
                image = image.resize((width, height), Image.Resampling.LANCZOS)
            pixels = image.tobytes()
    except ImageError:
        raise
    except Exception as error:
        raise ImageError(UNPROCESSABLE) from error
    grid_height, grid_width = height // MUSE_PATCH, width // MUSE_PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(
        grid_height, grid_width, pixels, digest_lo, digest_hi, MUSE_PATCH
    )


@dataclass(frozen=True)
class ImageFormat:
    """How a tower takes images; `defaulted`: its processor's config may be missing;
    `processor`: what that config must state besides patch, merge, mean and std."""

    name: str
    patch: int
    prepare: Callable[[bytes, int], PreparedImage]
    defaulted: bool = False
    temporal_patch: int = 1
    processor: Mapping[str, object] = field(default=MappingProxyType({}), hash=False)


QWEN_IMAGES = ImageFormat("qwen", PATCH, prepare, temporal_patch=2)
HY4_IMAGES = ImageFormat(
    "hy4",
    PATCH,
    prepare_hy4,
    processor=MappingProxyType(
        {
            "temporal_patch_size": 1,
            "min_pixels": HY4_MIN_PIXELS,
            "max_pixels": MAX_PIXELS,
        }
    ),
)
INKLING_IMAGES = ImageFormat("inkling", INKLING_PATCH, prepare_inkling, defaulted=True)
MUSE_IMAGES = ImageFormat("muse", MUSE_PATCH, prepare_muse, temporal_patch=2)


class ImageCache:
    """Byte-budgeted LRU of prepared images, and descriptions of more without pixels, by
    the text of their data URLs: a known image is not decoded to find it."""

    BUDGET_BYTES = 256 * 1024 * 1024
    DESCRIPTIONS = 4096

    def __init__(self, preparation=prepare, max_pixels=MAX_PIXELS):
        self._prepare = preparation
        self._max_pixels = max_pixels
        self._lock = threading.Lock()
        self._entries = LRUCache(self.BUDGET_BYTES)
        self._descriptions = LRUCache(self.DESCRIPTIONS)

    @staticmethod
    def key(url: str) -> bytes:
        return hashlib.sha256(url.encode("utf-8", "surrogatepass")).digest()

    def prepare(self, url: str, key=None) -> PreparedImage:
        key = key or self.key(url)
        with self._lock:
            prepared = self._entries.get(key)
        prepared = prepared or self._prepare(decode_data_url(url), self._max_pixels)
        with self._lock:
            self._entries.put(key, prepared, len(prepared.pixels))
            self._descriptions.put(key, replace(prepared, pixels=b""), 1)
        return prepared

    def describe(self, url: str) -> PreparedImage:
        """The prepared image without its pixels, which the cache remembers longer."""
        key = self.key(url)
        with self._lock:
            described = self._descriptions.get(key)
        return described or replace(self.prepare(url, key), pixels=b"")

    def stats(self) -> dict:
        with self._lock:
            return {
                "entries": len(self._entries),
                "bytes": self._entries.bytes,
                "budget_bytes": self._entries.budget_bytes,
            }

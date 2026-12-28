"""Decodes images into patch-aligned uint8 RGB, as each family's tower takes them."""

import base64
import hashlib
import io
import itertools
import math
import re
import struct
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial

from .lru import LRUCache

PATCH = 16
MERGE = 2
FACTOR = PATCH * MERGE
INKLING_PATCH = 20
INKLING_FACTOR = INKLING_PATCH * MERGE
MUSE_PATCH = 14
MUSE_FACTOR = MUSE_PATCH * MERGE
PIXTRAL_PATCH = 14
PIXTRAL_FACTOR = PIXTRAL_PATCH * MERGE
# The longer side of the largest image, a larger one's once it is resized.
PIXTRAL_SIDE = 1540
# The normalization of its pixels, which the engine applies.
PIXTRAL_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXTRAL_STD = (0.26862954, 0.26130258, 0.27577711)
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
MAX_SOURCE_PIXELS = 64 * 1024 * 1024
# A JPEG past this decodes reduced, though its decoder still visits every block.
MAX_FULL_JPEG_PIXELS = MAX_SOURCE_PIXELS // 2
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
    # Whether the format's image_break stands between two rows of tokens.
    row_breaks: bool = False

    @property
    def tokens(self) -> int:
        """Language tokens the image occupies."""
        side = MERGE * self.pool
        rows = self.grid_height // side
        return rows * (self.grid_width // side) + (rows - 1) * self.row_breaks

    def placeholders(self, pad: int, separator: int | None) -> list[int]:
        """Those tokens in a prompt, separator between two rows."""
        if not self.row_breaks:
            return [pad] * self.tokens
        row = [pad] * (self.grid_width // (MERGE * self.pool))
        return row + ([separator] + row) * (self.grid_height // (MERGE * self.pool) - 1)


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


def smart_resize(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2-VL's smart resize: merge-aligned sides within the pixel budget."""
    if max(height, width) / min(height, width) > MAX_ASPECT:
        raise ImageError(f"absolute aspect ratio must be at most {MAX_ASPECT}")
    h_bar = round(height / FACTOR) * FACTOR
    w_bar = round(width / FACTOR) * FACTOR
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w_bar = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif h_bar * w_bar < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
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
    if pixels > MAX_SOURCE_PIXELS:
        raise ImageError(
            f"source image exceeds the pixel limit: {pixels} pixels > "
            f"{MAX_SOURCE_PIXELS}"
        )
    height, width = size(decoded.height, decoded.width)
    if jpeg and pixels > MAX_FULL_JPEG_PIXELS:
        # The blocks visited are bounded, not the scans or the pixels alone.
        if scans * pixels > MAX_JPEG_SCANS * MAX_FULL_JPEG_PIXELS:
            raise ImageError(UNPROCESSABLE)
        decoded.draft("RGB", (width, height))
    elif decoded.mode == "I;16":
        # Pillow's conversion cuts 16-bit gray off at 255 instead of scaling it.
        decoded = decoded.point(lambda value: value / 256)
    return decoded, (height, width)


def _upright(decoded):
    """Turns an image upright in place; whether its sides swapped, by its EXIF tag."""
    from PIL import ExifTags, ImageOps

    stored = decoded.size
    # Outside the try: Pillow raises a decode error only once.
    decoded.load()
    try:
        orientation = decoded.getexif().get(ExifTags.Base.Orientation)
        ImageOps.exif_transpose(decoded, in_place=True)
    except Exception:
        # A malformed tag leaves the stored orientation.
        return decoded.size != stored
    return orientation in (5, 6, 7, 8)


@contextmanager
def _decoding(payload, size):
    """The image upright, the height and width that `size` gives it, and whether it was
    turned. Whatever else fails in the block is UNPROCESSABLE."""
    try:
        decoded, sides = _open(payload, size)
        with decoded:
            turned = _upright(decoded)
            yield decoded, *(reversed(sides) if turned else sides), turned
    except ImageError:
        raise
    except Exception as error:
        raise ImageError(UNPROCESSABLE) from error


def digest(grid_height, grid_width, pixels, content=None):
    """The 128-bit digest of a grid's pixels and, for a padded image, its own size."""
    head = struct.pack("<II", grid_height, grid_width)
    if content is not None:
        head += struct.pack("<II", *content)
    digest = hashlib.sha256(head)
    digest.update(pixels)
    return struct.unpack_from("<QQ", digest.digest())


def _on_white(decoded):
    """An image in RGB, a transparent one composited: its hidden pixels usually store black."""
    from PIL import Image

    if not decoded.has_transparency_data:
        # To convert an image in RGB would copy it.
        return decoded if decoded.mode == "RGB" else decoded.convert("RGB")
    rgba = decoded.convert("RGBA")
    image = Image.new("RGB", rgba.size, (255, 255, 255))
    image.paste(rgba, mask=rgba)
    return image


def prepare(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """Decode, convert to RGB, resize into the grid, and digest the pixels."""
    from PIL import Image

    size = partial(smart_resize, max_pixels=max_pixels)
    with _decoding(payload, size) as (decoded, height, width, _):
        image = _on_white(decoded)
        if (image.height, image.width) != (height, width):
            image = image.resize((width, height), Image.Resampling.BICUBIC)
        pixels = image.tobytes()
    grid_height, grid_width = height // PATCH, width // PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(grid_height, grid_width, pixels, digest_lo, digest_hi)


def inkling_size(
    height: int,
    width: int,
    max_pixels: int,
    *,
    max_tokens_override: int | None = None,
) -> tuple[int, int]:
    """The image's own size, scaled down only if its padded tokens exceed the budget."""
    tokens = (
        max(1, max_tokens_override)
        if max_tokens_override is not None
        else max_patches(max_pixels) // (MERGE * MERGE)
    )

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


def image_complexity_score(pil_image) -> float:
    """Gradient and edge density in [0, 1] sampled across up to 256 x 256 pixels."""
    import numpy as np

    arr = np.asarray(pil_image.convert("L"), dtype=np.float32) / 255.0
    height, width = arr.shape
    if height < 2 or width < 2:
        return 0.0
    rows = np.linspace(0, height - 2, min(256, height - 1), dtype=np.intp)
    cols = np.linspace(0, width - 2, min(256, width - 1), dtype=np.intp)
    patch = arr[rows[:, None], cols[None, :]]
    gx = np.abs(arr[rows[:, None], cols[None, :] + 1] - patch)
    gy = np.abs(arr[rows[:, None] + 1, cols[None, :]] - patch)
    mag = np.hypot(gx, gy)
    strong_edges = float(np.mean(mag > 0.08))
    mean_mag = float(np.mean(np.minimum(mag, 1.0)))
    return 0.7 * strong_edges + 0.3 * mean_mag


def adaptive_inkling_tokens(
    pil_image,
    max_pixels: int = MAX_PIXELS,
    *,
    detail: str = "auto",
    image_count: int = 1,
    mode: str = "fixed",
) -> int:
    """Token cap from image detail, edge density, and image count, keeping a 256-token floor."""
    max_tokens = max(1, max_patches(max_pixels) // (MERGE * MERGE))
    if detail == "high":
        return max_tokens
    if detail == "low":
        budget = min(256, max_tokens)
    elif mode == "fixed":
        return max_tokens
    else:
        score = image_complexity_score(pil_image)
        if score < 0.08:
            budget = min(576, max_tokens)
        elif score < 0.18:
            budget = min(1024, max_tokens)
        elif score < 0.28:
            budget = min(2048, max_tokens)
        else:
            budget = max_tokens
    if mode == "auto" and image_count > 1:
        floor = min(256, max_tokens)
        budget = max(floor, min(budget, max_tokens // image_count))
    return max(1, budget)


def prepare_inkling(
    payload: bytes,
    max_pixels: int = MAX_PIXELS,
    *,
    detail: str = "auto",
    image_count: int = 1,
    budget_mode: str = "fixed",
) -> PreparedImage:
    """An image as Inkling 2 takes it; the encoder reads its zero padding as -1."""
    from PIL import Image

    fixed_tokens = None
    if budget_mode == "fixed" or detail in ("low", "high"):
        max_tokens = max(1, max_patches(max_pixels) // (MERGE * MERGE))
        if detail == "high" or (budget_mode == "fixed" and detail != "low"):
            fixed_tokens = max_tokens
        else:
            fixed_tokens = min(256, max_tokens)
        if budget_mode == "auto" and detail != "high" and image_count > 1:
            fixed_tokens = max(
                min(256, max_tokens), min(fixed_tokens, max_tokens // image_count)
            )
    size = partial(
        inkling_size, max_pixels=max_pixels, max_tokens_override=fixed_tokens
    )
    with _decoding(payload, size) as (decoded, height, width, _):
        # Resized before it is composited, so that the squares keep their 8 pixels.
        transparent = decoded.has_transparency_data
        image = decoded.convert("RGBA" if transparent else "RGB")
        if fixed_tokens is None:
            budget = adaptive_inkling_tokens(
                image,
                max_pixels,
                detail=detail,
                image_count=image_count,
                mode=budget_mode,
            )
            height, width = inkling_size(
                image.height, image.width, max_pixels, max_tokens_override=budget
            )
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

    with _decoding(payload, size) as (decoded, _, _, turned):
        height, width = muse_size(*(reversed(stored) if turned else stored), max_pixels)
        image = decoded.convert("RGB")
        if (image.height, image.width) != (height, width):
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        pixels = image.tobytes()
    grid_height, grid_width = height // MUSE_PATCH, width // MUSE_PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(
        grid_height, grid_width, pixels, digest_lo, digest_hi, MUSE_PATCH
    )


def pixtral_size(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """The size in whole 28-pixel tokens that cover the image, its longer side at most
    PIXTRAL_SIDE, or less where the tokens would exceed the budget."""
    tokens = max_patches(max_pixels) // (MERGE * MERGE)
    for side in range(PIXTRAL_SIDE, 0, -PIXTRAL_FACTOR):
        ratio = max(height, width) / side
        if ratio > 1:
            sides = [max(round(edge / ratio), 1) for edge in (height, width)]
        else:
            sides = [height, width]
        rows, columns = (math.ceil(edge / PIXTRAL_FACTOR) for edge in sides)
        if rows * columns <= tokens:
            break
    return rows * PIXTRAL_FACTOR, columns * PIXTRAL_FACTOR


def average_rows(values, size: int):
    """values, uint8 or float32, resampled to `size` rows, each the mean of the part of
    the rows it covers, as OpenCV's INTER_AREA."""
    import numpy as np

    source = len(values)
    # Where each new row begins: a row of values, and how far into it.
    first, past = np.divmod(np.arange(size + 1) * source, size)
    share = (past / size).astype(np.float32).reshape(-1, *[1] * (values.ndim - 1))
    cut = values[np.minimum(first, source - 1)] * share
    sums = np.add.reduceat(values, first[:-1], axis=0, dtype=np.float32)
    # reduceat gives a run of no rows its first one.
    sums[first[1:] == first[:-1]] = 0
    return (sums + cut[1:] - cut[:-1]) * np.float32(size / source)


def average(values, height: int, width: int):
    """values resampled to a size, the longer side first: the shorter one may grow, at
    the length that the longer one then has."""
    import numpy as np

    if values.shape[1] > values.shape[0]:
        return average(values.swapaxes(0, 1), width, height).swapaxes(0, 1)
    # In strips, as numpy sums bytes from a copy of them all in floats.
    strips = np.array_split(values, values.shape[1] // 256 + 1, axis=1)
    columns = np.hstack([average_rows(strip, height) for strip in strips])
    return average_rows(columns.swapaxes(0, 1), width).swapaxes(0, 1)


def prepare_pixtral(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """An image as mistral-common 2 prepares it for Mistral 5, rounded to 8 bits."""
    import numpy as np

    size = partial(pixtral_size, max_pixels=max_pixels)
    with _decoding(payload, size) as (decoded, height, width, _):
        values = np.asarray(_on_white(decoded))
        if values.shape[:2] != (height, width):
            values = np.rint(average(values, height, width))
        pixels = values.astype(np.uint8).tobytes()
    grid_height, grid_width = height // PIXTRAL_PATCH, width // PIXTRAL_PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(
        grid_height,
        grid_width,
        pixels,
        digest_lo,
        digest_hi,
        PIXTRAL_PATCH,
        row_breaks=True,
    )


@dataclass(frozen=True)
class ImageFormat:
    """How a tower takes images; `defaulted`: its processor's config may be missing."""

    name: str
    patch: int
    prepare: Callable[[bytes, int], PreparedImage]
    defaulted: bool = False
    temporal_patch: int = 1


QWEN_IMAGES = ImageFormat("qwen", PATCH, prepare, temporal_patch=2)
INKLING_IMAGES = ImageFormat("inkling", INKLING_PATCH, prepare_inkling, defaulted=True)
MUSE_IMAGES = ImageFormat("muse", MUSE_PATCH, prepare_muse, temporal_patch=2)
PIXTRAL_IMAGES = ImageFormat("pixtral", PIXTRAL_PATCH, prepare_pixtral)


class ImageCache:
    """Byte-budgeted LRU of prepared images, and descriptions of more without pixels, by
    the text of their data URLs: a known image is not decoded to find it."""

    BUDGET_BYTES = 256 * 1024 * 1024
    DESCRIPTIONS = 4096

    def __init__(self, preparation=prepare, max_pixels=MAX_PIXELS, budget_mode="fixed"):
        self._prepare = preparation
        self._max_pixels = max_pixels
        self._budget_mode = budget_mode
        self._lock = threading.Lock()
        self._entries = LRUCache(self.BUDGET_BYTES)
        self._descriptions = LRUCache(self.DESCRIPTIONS)

    @staticmethod
    def key(
        url: str,
        detail: str = "auto",
        image_count: int = 1,
        budget_mode: str = "fixed",
    ) -> bytes:
        digest = hashlib.sha256(url.encode("utf-8", "surrogatepass"))
        if detail != "auto" or image_count != 1 or budget_mode != "fixed":
            digest.update(f"\0{detail}\0{image_count}\0{budget_mode}".encode("ascii"))
        return digest.digest()

    def prepare(
        self,
        url: str,
        key=None,
        *,
        detail: str = "auto",
        image_count: int = 1,
    ) -> PreparedImage:
        adaptive = self._prepare is prepare_inkling
        key = key or self.key(
            url,
            detail if adaptive else "auto",
            image_count if adaptive else 1,
            self._budget_mode if adaptive else "fixed",
        )
        with self._lock:
            prepared = self._entries.get(key)
        if prepared is None:
            raw = decode_data_url(url)
            if adaptive:
                prepared = self._prepare(
                    raw,
                    self._max_pixels,
                    detail=detail,
                    image_count=image_count,
                    budget_mode=self._budget_mode,
                )
            else:
                prepared = self._prepare(raw, self._max_pixels)
        with self._lock:
            self._entries.put(key, prepared, len(prepared.pixels))
            self._descriptions.put(key, replace(prepared, pixels=b""), 1)
        return prepared

    def describe(
        self,
        url: str,
        *,
        detail: str = "auto",
        image_count: int = 1,
    ) -> PreparedImage:
        """The prepared image without its pixels, which the cache remembers longer."""
        adaptive = self._prepare is prepare_inkling
        key = self.key(
            url,
            detail if adaptive else "auto",
            image_count if adaptive else 1,
            self._budget_mode if adaptive else "fixed",
        )
        with self._lock:
            described = self._descriptions.get(key)
        return described or replace(
            self.prepare(url, key, detail=detail, image_count=image_count), pixels=b""
        )

    def stats(self) -> dict:
        with self._lock:
            return {
                "entries": len(self._entries),
                "bytes": self._entries.bytes,
                "budget_bytes": self._entries.budget_bytes,
            }

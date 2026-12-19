"""Muse Glimmer's images (ImageFormat GLIMMER_IMAGES): resized as its
processor resizes them (glimmer_resize) into a grid of 14-pixel patches,
which the shared preparation (images.prepare_resized) decodes and digests.
"""

import itertools
import math

from .images import (
    MAX_ASPECT,
    MAX_PIXELS,
    MERGE,
    MIN_PIXELS,
    ImageError,
    ImageFormat,
    PreparedImage,
    max_patches,
    prepare_resized,
)

# Muse Glimmer's tower: 14-pixel patches merged 2x2, at most 4096 merged
# tokens an image.
GLIMMER_PATCH = 14
GLIMMER_MAX_TOKENS = 4096


def glimmer_resize(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """Muse Glimmer's smart_resize: the
    grid of 28-pixel merge units nearest the image's aspect ratio among the
    floors and ceilings of its own size in them, scaled down first to fit the
    token limit. That limit is GLIMMER_MAX_TOKENS within the patches the
    serving cap allows (max_patches, which the engine counts whatever their
    side): 4,096 tokens at the default cap."""
    if height <= 0 or width <= 0:
        raise ImageError("image dimensions must be positive")
    if not MIN_PIXELS <= max_pixels <= MAX_PIXELS:
        raise ImageError("invalid image pixel budget")
    if max(height, width) / min(height, width) > MAX_ASPECT:
        raise ImageError(f"absolute aspect ratio must be at most {MAX_ASPECT}")
    unit = GLIMMER_PATCH * MERGE
    max_tokens = min(GLIMMER_MAX_TOKENS, max_patches(max_pixels) // (MERGE * MERGE))
    ideal_h, ideal_w = height / unit, width / unit
    ratio = ideal_w / ideal_h
    if ideal_h * ideal_w > max_tokens:
        ideal_h = math.sqrt(max_tokens / ratio)
        ideal_w = ideal_h * ratio
    # The processor's own candidate set and min(), whose order breaks ties.
    candidates = set(
        itertools.product(
            (math.floor(ideal_h), math.ceil(ideal_h)),
            (math.floor(ideal_w), math.ceil(ideal_w)),
        )
    )
    candidates = [
        (h, w) for h, w in candidates if h >= 1 and w >= 1 and h * w <= max_tokens
    ]
    if not candidates:
        # Only a side below one unit leaves none, as 100 x 10,000 pixels at
        # the smallest cap do (0.8 x 80 units of its 64): that side takes one
        # unit and the other the units left, where the processor's own
        # fallback (1 x 80, 320 patches) would pass the engine's 256.
        units = min(round(max(ideal_h, ideal_w)), max_tokens)
        candidates = [(1, units) if ideal_h < ideal_w else (units, 1)]
    units_h, units_w = min(
        candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width)
    )
    return units_h * unit, units_w * unit


def prepare_glimmer(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """Decode an image as Muse Glimmer's processor prepares it: upright, RGB
    (a transparent one composited onto white), resized with Lanczos to the
    grid of 14-pixel patches glimmer_resize gives, which it fills, and digest
    the pixels."""
    return prepare_resized(
        payload, max_pixels, glimmer_resize, "LANCZOS", GLIMMER_PATCH
    )


GLIMMER_IMAGES = ImageFormat(
    "glimmer",
    GLIMMER_PATCH,
    prepare_glimmer,
    temporal_patch_size=2,
    max_image_tokens=GLIMMER_MAX_TOKENS,
)

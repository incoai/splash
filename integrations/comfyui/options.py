"""The request options the nodes expose, in one place: ranges, sizes,
variants and the mapping from the nodes' widgets to the fields of
POST /v1/videos and POST /v1/images/generations.

No ComfyUI imports, so it can be tested on its own.
"""

from __future__ import annotations

# The ranges the server takes: `seconds` 4-15 (videos.clip_seconds) and a
# 32-bit `seed` (videos.parse_request), server/videos.py.
MIN_SECONDS = 4
MAX_SECONDS = 15
SEED_MAX = 2**32 - 1

# One `splash serve` serves every installed variant of MiniMax-H3
# (videos.hold_variants, server/videos.py), so all three nodes share it.
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
# The canvases the nodes offer, landscape then portrait, by resolution
# (docs/video.md, Video canvases). 864x480 exists server-side; the nodes do
# not offer it.
RESOLUTIONS = {"768p": ("1344x768", "768x1344"), "480p": ("832x480", "480x832")}
SIZES = [size for pair in RESOLUTIONS.values() for size in pair]
# The variant a node's server is started with when its variant is "auto".
DEFAULT_VARIANT = "pika-6"
# The variant of every request with references; it takes no other request.
REFERENCE_VARIANT = "pika-ref2va-6"
# "auto" omits the field and lets the server pick among those it serves.
VARIANTS = ["auto", "vdn-8", "vdn-50", "fasth3-8", "fasth3-4", DEFAULT_VARIANT]


def keyframe_size(resolution: str, width: int, height: int) -> str:
    """The `size` field of a resolution for a first frame of width x height:
    landscape when it is at least as wide as tall, else portrait."""
    landscape, portrait = RESOLUTIONS[resolution]
    return landscape if width >= height else portrait


def serve_variant(variant: str) -> str:
    """The variant to start a server with for a node's variant widget."""
    return variant if variant and variant != "auto" else DEFAULT_VARIANT


def video_fields(
    prompt: str,
    seconds: int,
    size: str,
    seed: int,
    audio: bool,
    preview: bool,
    variant: str = "auto",
) -> dict:
    """The text fields of a POST /v1/videos. `model` and `steps` are never
    sent; variant "auto" is omitted."""
    fields = {
        "prompt": prompt,
        "seconds": str(int(seconds)),
        "size": size,
        "seed": int(seed),
        "audio": bool(audio),
        "preview": bool(preview),
    }
    if variant and variant != "auto":
        fields["variant"] = variant
    return fields


# ---- image: MiniMax-H3-Image, POST /v1/images/generations ------------------

# The image model is served by a `splash serve` of its own, which answers no
# video route (docs/image.md). Both default to port 8000
# (server/serve_options.py), so the image node uses the next port by default
# and the two servers can run side by side.
IMAGE_MODEL = "MiniMaxAI/MiniMax-H3-Image"
IMAGE_BASE_URL = "http://127.0.0.1:8001"
# The sizes the node offers: the server's default, 2048x2048
# (install/families.py, H3_IMAGE), a smaller and a larger square, and about
# 4 MP at 4:3 and 16:9 in both orientations. The server takes any WIDTHxHEIGHT
# with sides 32 to 8192 and an aspect from 1:3 to 3:1.
IMAGE_SIZES = [
    "2048x2048", "1024x1024", "4096x4096",
    "2304x1728", "1728x2304", "2560x1440", "1440x2560",
]
# min_generation_area: 0 leaves it to the server (4,194,304); otherwise
# 1,024 to 16,777,216 (install/families.py, H3_IMAGE).
MIN_GENERATION_AREA = 1024
MAX_GENERATION_AREA = 4096 * 4096


def image_fields(prompt: str, size: str, seed: int, min_generation_area: int = 0) -> dict:
    """The JSON body of a POST /v1/images/generations. `model` is never
    sent (the server answers with its own); min_generation_area 0 is
    omitted."""
    fields = {"prompt": prompt, "size": size, "seed": int(seed)}
    if min_generation_area:
        fields["min_generation_area"] = int(min_generation_area)
    return fields

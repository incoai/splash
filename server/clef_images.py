"""Image inputs for Clef-2 SystemOne requests.

Accepted shapes, each carrying one image:

- a ``data:`` URL string, decoded by :func:`server.images.decode_data_url`;
- an OpenAI-style part ``{"type": "image_url", "image_url": {"url": ...}}``
  (or ``image_url`` as the URL string itself, or a bare ``url``);
- a SubQ-style object ``{"mediaType": "image/png", "base64": "..."}``.

Every payload is prepared by :func:`server.images.prepare`, the Qwen RGB
uint8 preparation the native vision tower takes. Video parts and any other
shape are malformed here, never silently dropped: a text-only answer to an
image request would be a false positive.
"""

from .images import (
    MAX_IMAGE_BYTES,
    ImageError,
    base64_limit,
    decode_base64,
    decode_data_url,
    prepare,
)

# Clef sends all prepared grids in one worker message, unlike chat's
# on-demand image frames. Keep the original batch limit.
MAX_CLEF_IMAGES = 64


class ClefImageError(ValueError):
    """One images-field failure, at `index` when a single item is at fault."""

    def __init__(self, message, index=None):
        super().__init__(message)
        self.index = index


def _decode_base64(encoded, index):
    if not isinstance(encoded, str) or not encoded:
        raise ClefImageError("image base64 must be a nonempty string", index)
    if len(encoded) > base64_limit(MAX_IMAGE_BYTES):
        raise ClefImageError("image exceeds the size limit", index)
    try:
        raw = decode_base64(encoded)
    except (ValueError, TypeError) as error:
        raise ClefImageError("image base64 is not valid base64", index) from error
    if len(raw) > MAX_IMAGE_BYTES:
        raise ClefImageError("image exceeds the size limit", index)
    return raw


def _data_url_payload(url, index):
    if not isinstance(url, str):
        raise ClefImageError("image url must be a string", index)
    try:
        return decode_data_url(url)
    except ImageError as error:
        raise ClefImageError(str(error), index) from error


def _item_payload(item, index):
    if isinstance(item, str):
        return _data_url_payload(item, index)
    if not isinstance(item, dict):
        raise ClefImageError("each image must be a data URL or an object", index)
    kind = item.get("type")
    if kind in ("video", "video_url", "input_video"):
        raise ClefImageError("Clef does not support video", index)
    if "base64" in item:
        media_type = item.get("mediaType", item.get("media_type"))
        if media_type is not None and (
            not isinstance(media_type, str) or not media_type.startswith("image/")
        ):
            raise ClefImageError("image mediaType must be an image type", index)
        return _decode_base64(item.get("base64"), index)
    url = item.get("url")
    if url is None:
        image_url = item.get("image_url")
        if isinstance(image_url, dict):
            url = image_url.get("url")
        elif isinstance(image_url, str):
            url = image_url
    if url is None:
        raise ClefImageError("image object carries no url or base64", index)
    return _data_url_payload(url, index)


def prepare_clef_images(value, limit=16384):
    """Prepared Qwen images for a request's `images` value, in order.

    Raises ClefImageError for a non-array, more than MAX_CLEF_IMAGES images,
    a malformed item, or image tokens reaching `limit` on their own; the
    encoder still owns the final whole-prompt 16384-token check.
    """
    if not isinstance(value, (list, tuple)):
        raise ClefImageError("images must be an array")
    if len(value) > MAX_CLEF_IMAGES:
        raise ClefImageError(f"images must contain at most {MAX_CLEF_IMAGES} entries")
    prepared = []
    tokens = 0
    for index, item in enumerate(value):
        try:
            image = prepare(_item_payload(item, index))
        except ImageError as error:
            raise ClefImageError(str(error), index) from error
        tokens += image.tokens
        if tokens >= limit:
            raise ClefImageError(
                f"images exceed the {limit} token context limit", index
            )
        prepared.append(image)
    return prepared

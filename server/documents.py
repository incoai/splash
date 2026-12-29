"""Prepare PDF pages as text and images for the existing vision prompt path."""

import base64
import hashlib
import io
import math
import threading
from collections import deque
from collections.abc import Callable
from contextlib import closing, nullcontext
from dataclasses import dataclass

from .errors import APIError, remaining_request_time
from .images import base64_limit, decode_base64
from .lru import LRUCache

MAX_REQUEST_DOCUMENT_BYTES = 64 * 1024 * 1024
MAX_PDF_BYTES = MAX_REQUEST_DOCUMENT_BYTES
# Of a request's PDFs together; each page is one of its images (MAX_IMAGE_SPANS).
MAX_PAGES = 64
MAX_PAGE_PIXELS = 1024 * 1024
MAX_TEXT_CHARACTERS = 1_000_000
MAX_RENDERED_BYTES = 32 * 1024 * 1024
PNG_THREADS = 3
CACHE_BYTES = 64 * 1024 * 1024
CACHE_ENTRIES = 16
PDF_DATA_URL_PREFIX = "data:application/pdf;base64,"


@dataclass(slots=True)
class DocumentBudget:
    # math.inf for a request without one.
    deadline: float
    remaining_bytes: int = MAX_REQUEST_DOCUMENT_BYTES
    remaining_pages: int = MAX_PAGES
    # A context manager under which the request holds no preparation slot.
    without_slot: Callable = nullcontext

    def remaining_time(self):
        return remaining_request_time(self.deadline)

    def charge(self, size):
        self.remaining_time()
        if size > self.remaining_bytes:
            raise APIError(
                400,
                "PDF sources and rendered pages exceed the shared request size limit",
            )
        self.remaining_bytes -= size

    def charge_pages(self, count):
        if count > self.remaining_pages:
            raise APIError(400, "documents exceed the request page limit")
        self.remaining_pages -= count


@dataclass(frozen=True, slots=True)
class Page:
    text: str
    image_url: str

    @property
    def size(self):
        return len(self.text) * 4 + len(self.image_url)


# One PDF worker runs at a time; a request waits for it without its preparation slot,
# and only after its PDF missed the cache.
_render_lock = threading.Lock()
# Rendered pages by the SHA-256 of their PDF.
_cache_lock = threading.Lock()
_cache = LRUCache(CACHE_BYTES, CACHE_ENTRIES)


def _render(payload, budget):
    from .document_worker import render

    pages = tuple(Page(**value) for value in render(payload, budget))
    budget.charge(sum(page.size for page in pages))
    return pages


def _drawn(document, budget):
    """The text and the bitmap of each page. PDFium takes one thread at a time."""
    total_characters = 0
    for index in range(len(document)):
        budget.remaining_time()
        with closing(document[index]) as page:
            width, height = page.get_size()
            if (
                not all(math.isfinite(side) and side > 0 for side in (width, height))
                or max(width, height) / min(width, height) > 200
            ):
                raise APIError(400, "PDF page dimensions are invalid")
            with closing(page.get_textpage()) as text_page:
                total_characters += text_page.count_chars()
                if total_characters > MAX_TEXT_CHARACTERS:
                    raise APIError(400, "PDF text exceeds the size limit")
                text = text_page.get_text_bounded().strip()
            scale = min(2.0, math.sqrt(MAX_PAGE_PIXELS / width / height))
            while (
                math.ceil(width * scale) * math.ceil(height * scale) > MAX_PAGE_PIXELS
            ):
                scale *= 0.99
            with (
                closing(
                    page.render(scale=scale, rev_byteorder=True, limit_image_cache=True)
                ) as bitmap,
                bitmap.to_pil() as image,
            ):
                # The bitmap's memory goes with it.
                drawn = image.copy()
        yield f"PDF page {index + 1}:\n{text}\n", drawn


def _encoded(text, image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return Page(text, "data:image/png;base64," + encoded)


def _encoded_pages(document, budget):
    """Each page in order, drawn while other threads write the PNGs of those before."""
    drawn = _drawn(document, budget)
    if len(document) == 1:
        # Threads would only cost it the time to load and start them.
        yield _encoded(*next(drawn))
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(PNG_THREADS) as pool:
        waiting = deque()
        for page in drawn:
            waiting.append(pool.submit(_encoded, *page))
            if len(waiting) > PNG_THREADS:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


def render_pages(payload, budget):
    import pypdfium2 as pdfium

    try:
        budget.remaining_time()
        with pdfium.PdfDocument(payload) as document:
            document.init_forms()
            if not 1 <= len(document) <= MAX_PAGES:
                raise APIError(400, f"PDF documents must contain 1–{MAX_PAGES} pages")
            budget.charge_pages(len(document))
            pages = []
            total_bytes = 0
            for page in _encoded_pages(document, budget):
                total_bytes += page.size
                budget.charge(page.size)
                if total_bytes > MAX_RENDERED_BYTES:
                    raise APIError(400, "rendered PDF exceeds the size limit")
                pages.append(page)
            return tuple(pages)
    except APIError:
        raise
    except pdfium.PdfiumError as error:
        if error.err_code == pdfium.raw.FPDF_ERR_PASSWORD:
            raise APIError(
                400, "PDF documents requiring an opening password are not supported"
            ) from error
        if error.err_code == pdfium.raw.FPDF_ERR_SECURITY:
            raise APIError(400, "PDF security handler is not supported") from error
        raise APIError(400, "PDF document could not be decoded") from error
    except (ValueError, OverflowError) as error:
        raise APIError(400, "PDF document could not be rendered") from error


def _cached(key, budget):
    """The cached pages of the PDF with digest `key`, charged to `budget`, or None."""
    with _cache_lock:
        pages = _cache.get(key)
    if pages is None:
        return None
    budget.charge_pages(len(pages))
    budget.charge(sum(page.size for page in pages))
    return pages


def _cache_pages(key, pages):
    size = sum(page.size for page in pages)
    with _cache_lock:
        _cache.put(key, pages, size)


def _pages(encoded, budget):
    budget.remaining_time()
    try:
        payload = decode_base64(encoded)
    except ValueError as error:
        raise APIError(400, "PDF data is not valid base64") from error
    if len(payload) > MAX_PDF_BYTES:
        raise APIError(400, "PDF document exceeds the size limit")
    budget.charge(len(payload))
    key = hashlib.sha256(payload).digest()
    if (pages := _cached(key, budget)) is not None:
        return pages
    with budget.without_slot():
        if not _render_lock.acquire(timeout=budget.remaining_time()):
            raise APIError(504, "request timed out", "request_timeout")
        try:
            # Another request may have rendered the same PDF meanwhile.
            if (pages := _cached(key, budget)) is not None:
                return pages
            pages = _render(payload, budget)
            budget.charge_pages(len(pages))
            _cache_pages(key, pages)
            return pages
        finally:
            _render_lock.release()


def document_parts(block):
    """An Anthropic PDF document block as canonical text and file parts, unrendered."""
    source = block.get("source")
    if (
        not isinstance(source, dict)
        or source.get("type") != "base64"
        or source.get("media_type") != "application/pdf"
    ):
        raise APIError(400, "documents require a base64 application/pdf source")
    citations = block.get("citations")
    if citations is not None and (
        not isinstance(citations, dict) or citations.get("enabled", False) is not False
    ):
        raise APIError(400, "document citations are not supported")
    parts = []
    for field in ("title", "context"):
        value = block.get(field)
        if value is not None:
            if not isinstance(value, str):
                raise APIError(400, f"document {field} must be a string")
            parts.append({"type": "text", "text": value + "\n"})
    encoded = source.get("data")
    if not isinstance(encoded, str):
        raise APIError(400, "PDF data must be a base64 string")
    parts.append({"type": "file", "file": {"file_data": PDF_DATA_URL_PREFIX + encoded}})
    return parts


def pdf_content(encoded, *, budget):
    parts = []
    for page in _pages(encoded, budget):
        parts.append({"type": "text", "text": page.text})
        parts.append({"type": "image_url", "image_url": {"url": page.image_url}})
    return parts


def render_files(messages, *, deadline, without_slot):
    """Canonical `messages`, each file part replaced by its PDF's pages as text and
    image parts, all under one request budget."""
    budget = DocumentBudget(deadline=deadline, without_slot=without_slot)
    rendered = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(
            part["type"] == "file" for part in content
        ):
            parts = []
            for part in content:
                if part["type"] == "file":
                    parts.extend(pdf_content(part["file"]["file_data"], budget=budget))
                else:
                    parts.append(part)
            message = {**message, "content": parts}
        rendered.append(message)
    return rendered


def checked_file(file):
    """The base64 data of a file part's inline PDF, checked without decoding it."""
    if not isinstance(file, dict):
        raise APIError(400, "file must be an object")
    if file.get("file_id") is not None or file.get("file_url") is not None:
        raise APIError(
            400, "file_id and file_url are not supported; use inline file_data"
        )
    filename = file.get("filename")
    if filename is not None and not isinstance(filename, str):
        raise APIError(400, "filename must be a string")
    data = file.get("file_data")
    if not isinstance(data, str):
        raise APIError(400, "file_data must contain a base64 PDF")
    if data.startswith("data:"):
        if not data.startswith(PDF_DATA_URL_PREFIX):
            raise APIError(400, "only application/pdf file data is supported")
        data = data[len(PDF_DATA_URL_PREFIX) :]
    if len(data) > base64_limit(MAX_PDF_BYTES):
        raise APIError(400, "PDF document exceeds the size limit")
    return data

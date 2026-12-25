"""Update a weight file from an earlier commit's cached copy, fetching what changed."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import secrets
from concurrent.futures import ThreadPoolExecutor

from . import hub, models

# The bytes compared of a tensor; one no larger is fetched whole.
WINDOW = 64 << 10
# Bytes per range request.
PIECE = 16 << 20
# Range requests in flight at once.
WORKERS = 8
FORMATS = (".gguf", ".safetensors")


def update(repo, name, reserve=0) -> bool:
    """Build name's blob from a cached copy and return whether it is there now;
    reserve is the bytes of later downloads."""
    size, digest = repo.sizes.get(name, (None, None))
    blobs = hub.folder(repo.name) / "blobs"
    if not models.is_hex_digest(digest, 64) or (blobs / digest).exists():
        return False
    copy = cached_copy(repo, name)
    if copy is None or not name.endswith(FORMATS):
        return False
    commit, path = copy
    try:
        return hub._interruptible(
            _update, repo, name, size, digest, path, commit, blobs, reserve
        )
    except (models.ModelError, *hub.network_errors()) as error:
        print(
            f"Could not update {name} from {commit[:12]}'s copy "
            f"({hub.reason(error)}); downloading it whole.",
            flush=True,
        )
        return False


def cached_copy(repo, name):
    """(commit, file) of the newest other snapshot of repo that holds name, or None."""
    for commit in hub.cached_snapshots(repo.name):
        path = hub.snapshot(repo.name, commit) / name
        if commit != repo.revision and path.is_file():
            return commit, path.resolve()
    return None


def layout(name, stream, size):
    """Each tensor -> (its type and shape, its start, its end past its padding)."""
    if name.endswith(".gguf"):
        return _gguf_layout(stream, size)
    return _safetensors_layout(stream, size)


def _gguf_layout(stream, size):
    """layout of a GGUF, whose offsets count from its aligned data section."""
    from . import gguf

    header = gguf.Metadata(stream, tensors=True)
    alignment = header.values.get("general.alignment", 32)
    if type(alignment) is not int or alignment <= 0:
        raise models.ModelError("invalid GGUF alignment")
    data = len(header.raw) + -len(header.raw) % alignment
    starts = sorted((data + offset, name) for name, offset in header.offsets.items())
    ends = [start for start, _ in starts[1:]] + [size]
    spans = {}
    for (start, name), end in zip(starts, ends):
        if not start <= end <= size:
            raise models.ModelError(f"GGUF tensor {name} lies past the file's end")
        spans[name] = ((header.tensors[name], header.extents[name]), start, end)
    return spans


def _safetensors_layout(stream, size):
    """layout of a safetensors file, whose offsets count from the header's end."""
    length = int.from_bytes(stream.read(8), "little")
    if not 2 <= length <= min(100_000_000, size - 8):
        raise models.ModelError("invalid safetensors header")
    try:
        header = json.loads(stream.read(length))
        spans = {}
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            begin, end = entry["data_offsets"]
            kind = (entry["dtype"], list(entry["shape"]))
            if not (type(begin) is int and type(end) is int):
                raise ValueError
            spans[name] = (kind, 8 + length + begin, 8 + length + end)
    except (ValueError, RecursionError, TypeError, KeyError, AttributeError) as error:
        raise models.ModelError("invalid safetensors header") from error
    if any(not 8 + length <= start <= end <= size for _, start, end in spans.values()):
        raise models.ModelError("a safetensors tensor lies past the file's end")
    return spans


def _update(repo, name, size, digest, copy, commit, blobs, reserve):
    from filelock import FileLock, Timeout

    with repo.open(name) as stream:
        new = layout(name, stream, size)
    with copy.open("rb") as stream:
        old = layout(name, stream, copy.stat().st_size)

    def read(start, length):
        return hub.read_range(repo.name, repo.revision, name, start, length)

    with copy.open("rb") as source:
        kept = _unchanged(
            new, old, size, read, lambda at, n: os.pread(source.fileno(), n, at)
        )
    if kept is None:
        print(
            f"Most of {name} changed since {commit[:12]}; downloading it whole.",
            flush=True,
        )
        return False
    changed = size - sum(end - start for start, end, _ in kept)
    print(
        f"Updating {name} from {commit[:12]}'s copy: {changed / 1e9:.2f} GB of "
        f"its {size / 1e9:.2f} GB changed.",
        flush=True,
    )
    locks = blobs.parent.parent / ".locks" / blobs.parent.name
    locks.mkdir(parents=True, exist_ok=True)
    partial = blobs / f"{digest}.{secrets.token_hex(4)}.incomplete"
    try:
        # huggingface_hub's lock for a blob it writes; it also keeps a sweep from
        # removing this partial file.
        with FileLock(locks / f"{digest}.lock", mode=0o664, blocking=False):
            cloned = _clone(copy, partial)
            in_place = sum(end - start for start, end, at in kept if at == start)
            hub._require_room(blobs, (size - in_place if cloned else size) + reserve)
            # None: the changed bytes have no partial file of their own to measure.
            fetched = [(changed, None)]
            with hub._download_progress(repo.name, blobs, fetched, fetched) as counted:
                network = counted(name=hub.NETWORK_BAR)
                _build(partial, copy, size, kept, cloned, read, network.update)
            if models.sha256(partial) != digest:
                raise models.ModelError(
                    "the file built is not the one the Hub lists (SHA-256)"
                )
            os.replace(partial, blobs / digest)
    except Timeout:
        return False  # Another download writes this blob.
    finally:
        partial.unlink(missing_ok=True)
    return True


def _unchanged(new, old, size, read, read_copy):
    """The tensors old's file holds unchanged, as (start, end, start in old's file),
    judged by their middle bytes; None once over half the file must be fetched."""
    spans = []
    for name, (kind, start, end) in new.items():
        if name in old:
            was, at, until = old[name]
            if was == kind and until - at == end - start > WINDOW:
                spans.append((start, end, at))
    spans.sort(key=lambda span: span[0] - span[1])
    fetched = size - sum(end - start for start, end, _ in spans)
    if 2 * fetched > size:
        return None

    def alike(span):
        start, end, at = span
        middle = (end - start - WINDOW) // 2
        return read(start + middle, WINDOW) == read_copy(at + middle, WINDOW)

    kept = []
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(alike, span) for span in spans]
        try:
            for span, future in zip(spans, futures):
                if future.result():
                    kept.append(span)
                    continue
                fetched += span[1] - span[0]
                if 2 * fetched > size:
                    return None
        finally:
            for future in futures:
                future.cancel()
    return kept


def _build(path, copy, size, kept, cloned, read, received):
    """Write the file at path: kept's tensors from copy, or in place where path is its
    clone, the rest from read."""
    with path.open("r+b" if cloned else "xb") as out, copy.open("rb") as source:
        out.truncate(size)
        for start, end, at in kept:
            if cloned and at == start:
                continue
            for offset in range(0, end - start, PIECE):
                length = min(PIECE, end - start - offset)
                os.pwrite(
                    out.fileno(),
                    os.pread(source.fileno(), length, at + offset),
                    start + offset,
                )
        pieces = [
            (piece, min(piece + PIECE, end))
            for start, end in _gaps(kept, size)
            for piece in range(start, end, PIECE)
        ]

        def fetch(piece):
            start, end = piece
            os.pwrite(out.fileno(), read(start, end - start), start)
            received(end - start)

        with ThreadPoolExecutor(WORKERS) as pool:
            futures = [pool.submit(fetch, piece) for piece in pieces]
            try:
                for future in futures:
                    future.result()
            finally:
                for future in futures:
                    future.cancel()
        out.flush()
        os.fsync(out.fileno())


def _gaps(kept, size):
    """The byte ranges (start, end) of the file that no span of kept covers."""
    position = 0
    for start, end, _ in sorted(kept):
        if position < start:
            yield position, start
        position = max(position, end)
    if position < size:
        yield position, size


def _clone(copy, path) -> bool:
    """Make path an APFS clone of copy; False on a volume that cannot clone."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.clonefile(os.fsencode(copy), os.fsencode(path), 0) == 0:
        return True
    error = ctypes.get_errno()
    if error in (errno.ENOTSUP, errno.EXDEV):
        return False
    raise OSError(error, os.strerror(error), str(path))

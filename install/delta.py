"""Update a weight file a repository's new commit changed from the copy an
earlier commit left in the Hub cache, fetching only the tensors that changed.

A repository update can change a few tensors of a file of tens of GB, as
Unsloth's update of the MTP layer of its Qwen4-35B-A3B GGUFs rewrote 1.7 GB
of a 40.5 GB file in place. The Hub lists one SHA-256 per file, and neither a
download over HTTPS nor one through Xet takes anything from a copy on disk:
hf_xet reuses only the chunks of its own chunk cache, off by default, and an
upload can store unchanged bytes as new Xet data, as that update stored
40.27 GB of the file anew. So the file's own layout says what may stay: a
GGUF's or a safetensors file's header names each tensor's type, shape and
bytes. A tensor the earlier copy holds with the same name, type, shape and
bytes is taken from it where a window of its bytes the Hub serves matches the
copy's (a tensor that changed differs throughout); every other byte comes from
the Hub by range: the header, padding, and tensors new or changed. The file
built becomes the new commit's blob only once its SHA-256 is the one the Hub
lists, so a change no window saw costs the whole download, as before, never a
wrong file. On APFS the file starts as a clone of the copy, so it takes disk
space only for the bytes that moved or changed.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import secrets
from concurrent.futures import ThreadPoolExecutor

from . import hub, models

# The bytes of a tensor compared with the Hub's before the earlier copy's are
# taken; a tensor no larger is fetched whole.
WINDOW = 64 << 10
# The bytes of one range request for what changed.
PIECE = 16 << 20
# The range requests in flight at once.
WORKERS = 8
# The suffixes of the files whose layout names their tensors' bytes.
FORMATS = (".gguf", ".safetensors")


def update(repo, name, reserve=0) -> bool:
    """Bring name, a file of repo (a Hub listing) whose blob the Hub cache
    lacks, from the copy of name another commit's cached snapshot holds
    (cached_copy), fetching only what changed: return whether its blob is
    there now. reserve is the bytes of the downloads that follow, which the
    room check counts too (hub._require_room). It is not tried for a file
    outside LFS, whose blob ID is not its SHA-256, for one of no format with
    tensors, nor where most of the file changed; and it gives way, with the
    reason on the console, to the whole download of the file on any failure:
    a Hub, network or disk failure, or a file whose SHA-256 is not the Hub's.
    Ctrl+C stops the wait for it at once (hub._interruptible); its partial
    file then goes as a killed download's does (hub._remove_partial_files)."""
    import httpx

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
    except (models.ModelError, OSError, httpx.HTTPError) as error:
        print(
            f"Could not update {name} from {commit[:12]}'s copy "
            f"({hub.reason(error)}); downloading it whole.",
            flush=True,
        )
        return False


def cached_copy(repo, name):
    """(commit, file) of the newest snapshot of repo's repository but its own
    commit's that holds name (hub.cached_snapshots), the file its blob;
    None where none does."""
    for commit in hub.cached_snapshots(repo.name):
        path = hub.snapshot(repo.name, commit) / name
        if commit != repo.revision and path.is_file():
            return commit, path.resolve()
    return None


def layout(name, stream, size):
    """Each tensor of the file name, one of FORMATS, of size bytes, whose
    start stream reads, -> (its kind, its start, its end): its type and
    shape, and the bytes from its start to the next tensor's, a GGUF's
    padding among them, or to the end of the file. A header that does not
    read is a ModelError."""
    if name.endswith(".gguf"):
        return _gguf_layout(stream, size)
    return _safetensors_layout(stream, size)


def _gguf_layout(stream, size):
    """layout of a GGUF: its tensors' offsets count from its data section,
    which starts at its header's end rounded up to general.alignment."""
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
    """layout of a safetensors file: its header's length (8 bytes,
    little-endian), then the header, a JSON object whose data offsets count
    from the header's end."""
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
    """update's work, on a thread of its own (hub._interruptible)."""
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
        # As huggingface_hub takes it for a blob it writes, so no other
        # download writes the blob meanwhile, and no sweep removes this
        # partial file while it is written (hub._remove_partial_files).
        with FileLock(locks / f"{digest}.lock", mode=0o664, blocking=False):
            cloned = _clone(copy, partial)
            in_place = sum(end - start for start, end, at in kept if at == start)
            hub._require_room(blobs, (size - in_place if cloned else size) + reserve)
            # The progress of the bytes that changed alone: they have no blob
            # of their own whose partial file it could measure (None).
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
    """The tensors of new whose bytes old's file holds, (start, end, start in
    old's file) each: those of the same name, kind and size there, larger
    than WINDOW, whose middle WINDOW bytes read (the Hub's) and read_copy
    (the copy's) give alike. None once the bytes that must be fetched pass
    half the file, the largest tensors compared first: a whole download
    then costs about as much."""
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
    """Write the file of size bytes at path: kept's tensors from copy, unless
    path is its clone (cloned) and holds a tensor at its place already, and
    every other byte as read gives it, PIECE at a time, received counting
    them."""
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
    """The byte ranges, (start, end), of a file of size bytes that no span of
    kept covers."""
    position = 0
    for start, end, _ in sorted(kept):
        if position < start:
            yield position, start
        position = max(position, end)
    if position < size:
        yield position, size


def _clone(copy, path) -> bool:
    """Make path a clone of copy (APFS's clonefile), which shares copy's disk
    blocks until either is written; False, and nothing made, on a volume
    that cannot clone, as exFAT and other volumes than copy's."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.clonefile(os.fsencode(copy), os.fsencode(path), 0) == 0:
        return True
    error = ctypes.get_errno()
    if error in (errno.ENOTSUP, errno.EXDEV):
        return False
    raise OSError(error, os.strerror(error), str(path))

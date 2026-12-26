"""The tokens generated for replies that a client sends back as text: the tokenizer may
split that text otherwise, and the prompt would then miss the cached KV."""

import os
import re
import struct
import sys
import threading
from array import array
from dataclasses import dataclass
from hashlib import blake2b

from .diagnostics import print_status
from .errors import write_all
from .lru import LRUCache

# Begins the replies file; the number is the version of what follows.
_HEADER = b"Splash replies 1\n"

# A turn's key and token count, before its tokens of four bytes each.
_RECORD = struct.Struct("<16sI")

# Resident bytes of a cache entry beside its key and value.
_ENTRY_BYTES = 240


@dataclass(frozen=True)
class OpenTurn:
    """The turn that a prompt leaves open: a digest of the salt and of the text through
    its first tag, and the tokens past that; None where the model writes the tag."""

    before: object
    tokens: array | None


class _TurnStore:
    def __init__(self, budget):
        self.kept = LRUCache(budget)
        self.place = lambda: None
        self.path = None
        self.failed = False
        self.lock = threading.Lock()


class GeneratedTurns:
    """The turns generated here, each cut after every tag that may open a call, so that
    one changed call leaves the parts before it. A part is found by the text up to
    its end, but for whitespace beside a tag and a close that the template adds."""

    # Tokens for as much KV as a full SSD cache holds: a turn that goes before its KV
    # costs the conversation the KV past it.
    BUDGET_BYTES = 32 << 20

    def __init__(self, tokenizer, added, quote, opening, stops, closes, call, value):
        self.backend = tokenizer.backend_tokenizer
        self.names = {token_id: text for text, token_id in added.items()}
        self.quote = quote
        self.opening = opening
        self.tag = max(filter(opening.startswith, added), key=len, default="")
        self.enabled = bool(self.tag) and all(stop in added for stop in stops)
        self.tag_id = added.get(self.tag)
        self.stop_ids = frozenset(map(added.get, stops))
        self.stops = re.compile("|".join(map(re.escape, stops)))
        self.closes = closes
        self.call, self.call_id = call, added.get(call)
        self.value = value
        self._store = _TurnStore(self.BUDGET_BYTES)
        self.namespace = b""

    def share(self, other, namespace):
        """Share the bounded store and file, while keeping a separate token identity."""
        self._store = other._store
        self.namespace = namespace

    @property
    def kept(self):
        return self._store.kept

    @property
    def place(self):
        return self._store.place

    @place.setter
    def place(self, value):
        self._store.place = value

    @property
    def path(self):
        return self._store.path

    @path.setter
    def path(self, value):
        self._store.path = value

    @property
    def failed(self):
        return self._store.failed

    @failed.setter
    def failed(self, value):
        self._store.failed = value

    @property
    def lock(self):
        return self._store.lock

    def digest(self, text, end, salt, known=None):
        """The digest of the salt and of `text` up to `end`, a tag's end, and `end`. It
        goes on from `known`, that of a shorter start of the text, if there is one."""
        if known is None or known[1] > end:
            digest = _digest(salt)
            if self.namespace:
                digest.update(self.namespace)
            known = digest, 0
        digest, begin = known[0].copy(), known[1]
        digest.update(self._before(text[begin:end]))
        return digest, end

    def open(self, text, tokens, salt, known=None):
        """The turn that the prompt leaves the model to write; None where the tokenizer
        lacks the format's tags or reads others. Quotes in `text` are already marked."""
        if not self.enabled:
            return None
        start = text.rfind(self.opening) + len(self.tag)
        if start < len(self.tag) or self.stops.search(text, start):
            text += self.tag
            return OpenTurn(self.digest(text, len(text), salt, known)[0], None)
        begun = len(tokens)
        while begun and tokens[begun - 1] != self.tag_id:
            begun -= 1
        if not begun:
            return None
        return OpenTurn(self.digest(text, start, salt, known)[0], tokens[begun:])

    def keep(self, turn, generated):
        tokens = array("I", turn.tokens or ())
        tokens.extend(generated)
        if turn.tokens is None and (not tokens or tokens.pop(0) != self.tag_id):
            return
        if tokens and tokens[-1] in self.stop_ids:
            tokens.pop()
        digest, parts, begin = turn.before.copy(), [], 0
        calls = [end for end, token in enumerate(tokens, 1) if token == self.call_id]
        for end in (*calls, len(tokens)):
            if part := tokens[begin:end]:
                parts.append((_key(digest, self._written(part)), part))
            begin = end
        if not parts:
            return
        with self.lock:
            self._follow()
            for part in parts:
                self._put(*part)
            if self.path is not None:
                self._append(parts)

    def find(self, text, begin, salt, split, known=None):
        """Yield the start, end and tokens of each generated part past `begin`. `split`
        cuts a text at the template's tags, each between the texts beside it."""
        if not self.kept:
            return
        at = max(0, begin - len(self.tag))
        while (at := text.find(self.opening, at)) >= 0:
            start = at + len(self.tag)
            stop = self.stops.search(text, start)
            if stop is None:
                return
            at = stop.end()
            known = self.digest(text, start, salt, known)
            texts = split(text[start : stop.start()])
            digest, first = known[0].copy(), 0
            calls = (i for i in range(1, len(texts), 2) if texts[i] == self.call)
            for last in (*calls, len(texts)):
                written = self._trimmed(
                    [each.replace(self.quote, "") for each in texts[first : last + 1]]
                )
                if last < len(texts):
                    written.append("")
                end = start + sum(map(len, texts[first : last + 1]))
                key = _key(digest, written)
                with self.lock:
                    tokens = self.kept.get(key)
                # The file's tokens may be damaged, or come from another tokenizer.
                if tokens is not None and self._written(tokens) == written:
                    yield start, end, tokens
                first, start = last + 1, end

    def persist(self, place):
        """Keep the turns in the file that place() names too, and take back those in it.
        place() returns None without a persistent cache."""
        self.place = place
        self.follow()

    def follow(self):
        """The file that place() names now, its turns among those kept here."""
        with self.lock:
            self._follow()
            return self.path

    def _follow(self):
        """Join the turns kept here and those of a file that place() did not name before.
        Needs the lock."""
        path, before = self.place(), self.path
        self.path = path
        if path is None or path == before:
            return
        own = list(self.kept.items())
        self._read()
        for part in own:
            self._put(*part)
        if own:
            self._append(own)

    def _read(self):
        try:
            with _opened(self.path) as file:
                data, at = file.read(), 0
                while at + _RECORD.size <= len(data):
                    key, count = _RECORD.unpack_from(data, at)
                    end = at + _RECORD.size + 4 * count
                    if not count or end > len(data):
                        break
                    self._put(key, array("I", data[at + _RECORD.size : end]))
                    at = end
                # A turn that a crash cut short would hide every later one.
                if at < len(data):
                    file.truncate(len(_HEADER) + at)
        except OSError as error:
            self._lost(error)

    def _put(self, key, tokens):
        size = sys.getsizeof(key) + sys.getsizeof(tokens) + _ENTRY_BYTES
        self.kept.put(key, tokens, size)

    def _append(self, parts):
        written = b"".join(_record(*part) for part in parts)
        try:
            with _opened(self.path) as file:
                size = file.seek(0, os.SEEK_END)
                # Rewrite a file that is new, missed a write, or reached its limit, which
                # must equal the engine's CacheDirectory::kRepliesBytes.
                if (
                    self.failed
                    or size == len(_HEADER)
                    or size + len(written) > 2 * self.BUDGET_BYTES
                ):
                    file.truncate(len(_HEADER))
                    written = b"".join(_record(*turn) for turn in self.kept.items())
                write_all(file, written)
            self.failed = False
        except OSError as error:
            self._lost(error)

    def _lost(self, error):
        if not self.failed:
            print_status(
                "Replies' tokens are not kept across restarts · "
                f"{error.strerror or type(error).__name__}",
                error=True,
            )
        self.failed = True

    def _before(self, text):
        """Prompt text as keys hold it: a byte of no UTF-8 for this process's own quote."""
        return _bytes(text).replace(_bytes(self.quote), b"\xff")

    def _written(self, tokens):
        """`tokens` as the template writes them: their trimmed texts and the tags."""
        parts, run = [], []
        for token in tokens:
            if token in self.names:
                tag = self.names[token]
                if close := self.closes.get((*parts[-1:], tag)):
                    parts += self._decode(run), close
                    run = []
                parts += self._decode(run), tag
                run = []
            else:
                run.append(token)
        return self._trimmed([*parts, self._decode(run)])

    def _trimmed(self, texts):
        """`texts` and the tags between them, trimmed but for an argument's value, which
        the API returns and the template writes as it is."""
        return [
            text if before == self.value else text.strip()
            for before, text in zip((None, *texts), texts)
        ]

    def _decode(self, tokens):
        return self.backend.decode(tokens, skip_special_tokens=False)


def _opened(path):
    """The replies file past its header, open for writes at its end. A file without this
    version's header starts again."""
    file = open(path, "ab+", buffering=0, opener=_private)
    try:
        file.seek(0)
        if file.read(len(_HEADER)) != _HEADER:
            file.truncate(0)
            write_all(file, _HEADER)
    except OSError:
        file.close()
        raise
    return file


def _private(path, flags):
    return os.open(path, flags | os.O_NOFOLLOW, 0o600)


def _record(key, tokens):
    return _RECORD.pack(key, len(tokens)) + tokens.tobytes()


def _bytes(text):
    # A client's text may hold a lone surrogate, which no generated one does.
    return text.encode("utf-8", "surrogatepass")


def _digest(salt):
    return blake2b(digest_size=16, salt=salt.to_bytes(16, "little"))


def _key(digest, written):
    """The key of the part that `written` adds to `digest`."""
    # Each text's length keeps two from reading as one.
    for part in map(_bytes, written):
        digest.update(len(part).to_bytes(4, "little") + part)
    return digest.digest()

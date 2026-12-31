"""The tokens generated for replies that a client sends back as text: the tokenizer may
split that text otherwise, and the prompt would then miss the cached KV."""

import hmac
import os
import re
import sys
import threading
from array import array
from dataclasses import dataclass
from hashlib import blake2b

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from . import json_codec
from .diagnostics import print_status
from .errors import write_all
from .lru import LRUCache

# Begins the replies file; the number is the version of what follows.
_HEADER = b"Splash replies 2\n"

# A record is the length of its rest, a nonce, and a turn's key and tokens, of four bytes
# each, enciphered.
_LENGTH_BYTES = 4
_NONCE_BYTES = 12
_KEY_BYTES = 16

# Resident bytes of a cache entry beside its key and value.
_ENTRY_BYTES = 240


@dataclass(frozen=True)
class OpenTurn:
    """The turn that a prompt leaves open: a digest of the salt and of the text through
    the tag it starts after, and the tokens past that; None where the model writes the tag."""

    before: object
    tokens: array | None


class _TurnStore:
    def __init__(self, budget):
        self.kept = LRUCache(budget)
        self.place = lambda: None
        self.path = None
        self.failed = False
        self.lock = threading.Lock()
        self.cipher = None


class GeneratedTurns:
    """The turns generated here, each cut after every tag that may open a call, so that
    one changed call leaves the parts before it. A part is found by the text up to
    its end, but for whitespace beside a tag, a close that the template adds, an empty
    block of reasoning that it leaves out and how a call's object is spaced."""

    # Tokens for as much KV as a full SSD cache holds: a turn that goes before its KV
    # costs the conversation the KV past it.
    BUDGET_BYTES = 32 << 20

    def __init__(self, tokenizer, added, quote, chat_format=None):
        self.enabled = False
        self._store = _TurnStore(self.BUDGET_BYTES)
        self.namespace = b""
        if chat_format is None:
            return
        self.backend = tokenizer.backend_tokenizer
        self.names = {token_id: text for text, token_id in added.items()}
        self.quote = quote
        # A turn starts past the tag that opens it, or past the last message before it.
        self.opening = "" if chat_format.turn_follows else chat_format.turn_openings[1]
        tag = max(filter(self.opening.startswith, added), key=len, default="")
        self.tags = chat_format.turn_follows or (tag,)
        stops = chat_format.stop_tokens
        self.enabled = all(each in added for each in (*self.tags, *stops))
        self.tag_ids = frozenset(map(added.get, self.tags))
        self.stop_ids = frozenset(map(added.get, stops))
        self.stops = re.compile("|".join(map(re.escape, stops)))
        self.closes = chat_format.implied_closes
        syntax = chat_format.call_syntax
        self.call, self.call_id = syntax.call_tag, added.get(syntax.call_tag)
        self.value = syntax.value_open
        self.object = syntax.name_close if syntax.arguments == "object" else None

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

    @property
    def cipher(self):
        return self._store.cipher

    @cipher.setter
    def cipher(self, value):
        self._store.cipher = value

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
        start = self._last(text)
        if start is None or self.stops.search(text, start):
            text += self.tags[0]
            return OpenTurn(self.digest(text, len(text), salt, known)[0], None)
        begun = len(tokens)
        while begun and tokens[begun - 1] not in self.tag_ids:
            begun -= 1
        if not begun:
            return None
        return OpenTurn(self.digest(text, start, salt, known)[0], tokens[begun:])

    def keep(self, turn, generated):
        tokens = array("I", turn.tokens or ())
        tokens.extend(generated)
        if turn.tokens is None and (not tokens or tokens.pop(0) not in self.tag_ids):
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
        for start, stop in self._turns(text, begin):
            known = self.digest(text, start, salt, known)
            texts = split(text[start:stop])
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

    def _last(self, text, begin=0, end=None):
        """Where the last turn that starts from `begin` to `end` does, or None."""
        starts = []
        for tag in self.tags:
            at = text.rfind(self.opening or tag, max(0, begin - len(tag)), end)
            if at >= 0:
                starts.append(at + len(tag))
        return max(starts, default=None)

    def _turns(self, text, begin):
        """The start and end of each turn from `begin` on."""
        if not self.opening:
            for stop in self.stops.finditer(text, begin):
                if (start := self._last(text, begin, stop.start())) is not None:
                    yield start, stop.start()
                begin = stop.end()
            return
        [tag] = self.tags
        at = max(0, begin - len(tag))
        while (at := text.find(self.opening, at)) >= 0:
            start = at + len(tag)
            if (stop := self.stops.search(text, start)) is None:
                return
            yield start, stop.start()
            at = stop.end()

    def persist(self, place, key):
        """Keep the turns in the file that place() names too, under a key made from `key`,
        and take back those in it. place() returns None without a persistent cache."""
        self.cipher = AESGCM(hmac.digest(key, b"splash replies", "sha256"))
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
                while at < len(data):
                    nonce = at + _LENGTH_BYTES
                    turn = nonce + _NONCE_BYTES
                    end = nonce + int.from_bytes(data[at:nonce], "little")
                    if end > len(data):
                        break
                    try:
                        plain = self.cipher.decrypt(
                            data[nonce:turn], data[turn:end], None
                        )
                    except (InvalidTag, ValueError):
                        break
                    self._put(plain[:_KEY_BYTES], array("I", plain[_KEY_BYTES:]))
                    at = end
                # What a crash cut short, or another key wrote, would hide every later turn.
                if at < len(data):
                    file.truncate(len(_HEADER) + at)
        except OSError as error:
            self._lost(error)

    def _put(self, key, tokens):
        size = sys.getsizeof(key) + sys.getsizeof(tokens) + _ENTRY_BYTES
        self.kept.put(key, tokens, size)

    def _append(self, parts):
        written = b"".join(self._record(*part) for part in parts)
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
                    written = b"".join(
                        self._record(*turn) for turn in self.kept.items()
                    )
                write_all(file, written)
            self.failed = False
        except OSError as error:
            self._lost(error)

    def _record(self, key, tokens):
        nonce = os.urandom(_NONCE_BYTES)
        rest = nonce + self.cipher.encrypt(nonce, key + tokens.tobytes(), None)
        return len(rest).to_bytes(_LENGTH_BYTES, "little") + rest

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
        the API returns and the template writes as it is, and a call's object, which a
        client may space otherwise."""
        return [
            text
            if before == self.value
            else _object(text)
            if before and before == self.object
            else text.strip()
            for before, text in zip((None, *texts), texts)
        ]

    def _decode(self, tokens):
        return self.backend.decode(tokens, skip_special_tokens=False)


def _object(text):
    try:
        return json_codec.dumps(json_codec.loads(text))
    except ValueError:
        return text.strip()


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

"""Encodes rendered prompts. Only the chat template's own text may read as an added
token, and prompts that share a start reuse its tokens."""

import bisect
import json
import re
import secrets
import sys
import threading
from array import array

from tokenizers import Tokenizer

from install.gguf import FLINT_PATTERNS, INKLING2_PATTERN, QWEN35_PATTERN

from .lru import LRUCache
from .replies import GeneratedTurns

# JSON can spell a lone surrogate, half of an emoji; the tokenizer refuses it.
_SURROGATE = re.compile("[\ud800-\udfff]")


def tokenizable(text):
    """Replaces each surrogate by one character, so that offsets into the text still
    hold."""
    return text if text.isascii() else _SURROGATE.sub("\ufffd", text)


def load_tokenizer(directory):
    """Loads from local files alone, without the repository's code. The Mistral repair
    must be off: it would replace the folder's own split pattern."""
    # Imported here because it is slow and the engine loads meanwhile.
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
        fix_mistral_regex=False,
    )


# Goes inside an added token that a client's text spells. It is random, so that no
# request can hold it, and templates leave its characters alone.
QUOTE = f"__splash_quoted_{secrets.token_hex(16)}__"


def unquoted(text):
    """The text the model reads."""
    return text.replace(QUOTE, "")


def added_tokens(tokenizer, ordinary_tokens=()):
    """The tokens `tokenizer` adds beside its model's vocabulary, by their
    text: a chat template's turn and role tokens, its tags, an image's pad.
    It splits its input at each before anything else reads the text, and
    PromptTokenizer keeps that split from the text a client sent. A
    ValueError names what it cannot keep it from: a tokenizer without a fast
    backend, an added token that takes the spaces beside it or stands only
    as a word, which its literal text does not find, or that QUOTE cannot
    go inside, and a pipeline where the text between two added tokens does
    not encode on its own. A normalized one, as add_tokens adds them, is
    found in the normalized text, its literal text among others
    (PromptTokenizer.literal). A tokenizer that adds none splits nothing."""
    ordinary_tokens = frozenset(ordinary_tokens)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ValueError("tokenizer must be a fast tokenizer")
    tokens = {}
    for token_id, token in backend.get_added_tokens_decoder().items():
        text = token.content
        if text in ordinary_tokens:
            continue
        if token.lstrip or token.rstrip or token.single_word:
            raise ValueError(
                f"tokenizer must find the added token {text!r} as its literal text"
            )
        # The token's own text must not complete a token with the mark around it.
        if (
            len(text) < 2
            or text in QUOTE
            or any(
                QUOTE.startswith(text[-length:]) or QUOTE.endswith(text[:length])
                for length in range(1, len(text))
            )
        ):
            raise ValueError(f"tokenizer adds a token that cannot be quoted: {text!r}")
        tokens[text] = token_id
    if tokens and not _encodes_segments_alone(backend):
        raise ValueError(
            "tokenizer must encode the text between two added tokens on its own"
        )
    return tokens


def _encodes_segments_alone(backend):
    """Whether the text between two added tokens encodes as it does alone. Some
    pipelines depend on where in the input it stands."""
    if type(backend.model).__name__ != "BPE" or backend.model.dropout:
        return False
    if backend.pre_tokenizer is None:
        return False
    pre = json.loads(backend.pre_tokenizer.__getstate__())
    parts = pre["pretokenizers"] if pre.get("type") == "Sequence" else [pre]
    if [part.get("type") for part in parts] != ["Split"] * (len(parts) - 1) + [
        "ByteLevel"
    ] or parts[-1].get("add_prefix_space"):
        return False
    return (
        backend.normalizer is None
        or json.loads(backend.normalizer.__getstate__()).get("type") == "NFC"
    )


def _rest_pattern(rests):
    """Matches any of `rests`, or the part of one that ends the text and what follows
    could complete. Shared starts are read once, for speed."""
    shared = {}
    for rest in rests:
        node = shared
        for character in rest:
            node = node.setdefault(character, {})
        node[""] = {}

    def pattern(node):
        if "" in node:
            return ""
        following = "|".join(
            re.escape(character) + pattern(after) for character, after in node.items()
        )
        return rf"(?:\Z|{following})"

    return pattern(shared)


# In characters. A longer text encodes in segments that end at _SEGMENT_END, which also
# keeps the encoder's memory small.
_SEGMENT_CHARS = 32 * 1024
_SEGMENT_END = re.compile(r"\w(?= )|\n(?=\w)")


def _segmentable(backend, added):
    """Whether _SEGMENT_END cuts a text only where its tokens split anyway."""
    # added_tokens has checked the pipeline; a literal could still span a cut.
    if not added or any(" " in t or "\n" in t for t in added):
        return False
    pre = json.loads(backend.pre_tokenizer.__getstate__())
    parts = pre.get("pretokenizers", ())
    if not parts or parts[-1].get("use_regex", True):
        return False
    if any(p.get("behavior") != "Isolated" or p.get("invert") for p in parts[:-1]):
        return False
    patterns = tuple(p["pattern"].get("Regex") for p in parts[:-1])
    if patterns not in ((QWEN35_PATTERN,), (INKLING2_PATTERN,), FLINT_PATTERNS):
        return False
    if backend.post_processor is None:
        return True
    post = json.loads(backend.post_processor.__getstate__())
    return post["type"] == "ByteLevel" or (
        post["type"] == "TemplateProcessing"
        and [p for p in post["single"] if "Sequence" in p]
        == [{"Sequence": {"id": "A", "type_id": 0}}]
    )


def _segments(backend, text, begin=0):
    # A space after a word can belong to the next piece, so cut before it.
    while True:
        cut = _SEGMENT_END.search(text, begin + _SEGMENT_CHARS)
        end = cut.end() if cut else len(text)
        part = text[begin:end]
        yield end, backend.encode_batch_fast([part], add_special_tokens=False)[0].ids
        if not cut:
            return
        begin = end


def _segment_ids(backend, text):
    ids = []
    for _, piece in _segments(backend, text):
        ids.extend(piece)
    return ids


class PromptTokenizer:
    """Encodes prompts, reusing cached ones up to a shared message end, within one
    replies file and one cache salt, or a client could probe another's."""

    MIN_PREFIX_CHARS = 4096
    # Per lane: clients interleave more conversations than there are lanes.
    LANE_PROMPTS = 4
    # The memory bound, in prompts of `max_context` tokens.
    BUDGET_PROMPTS = 4
    # The most a token takes: 4 bytes, and its text at up to 4 a character.
    BYTES_PER_TOKEN = 24

    def __init__(
        self,
        tokenizer,
        marker,
        max_context,
        lanes,
        *,
        quote_literals=(),
        ordinary_tokens=(),
        turn=("", (), {}, "", ""),
    ):
        ordinary_tokens = frozenset(ordinary_tokens)
        self.tokenizer = tokenizer
        self.marker = marker
        self.added = added_tokens(tokenizer, ordinary_tokens)
        backend = tokenizer.backend_tokenizer
        # A normalized added token is also found under other spellings, which no mark
        # breaks, so such a tokenizer's prompts never encode as they stand.
        self.literal = backend.normalizer is None or not any(
            token.normalized
            for token in backend.get_added_tokens_decoder().values()
            if token.content not in ordinary_tokens
        )
        self._segmentable = (
            not ordinary_tokens and self.literal and _segmentable(backend, self.added)
        )
        # The marker is a boundary where it is one added token and no other
        # holds it.
        self.enabled = [
            token.content
            for token in backend.get_added_tokens_decoder().values()
            if marker in token.content
        ] == [marker]
        self.marker_id = self.added[marker] if self.enabled else None
        rests = {}
        # What the template itself replaces needs a mark too, but has no token ID.
        for text in (*self.added, *quote_literals):
            rests.setdefault(text[0], []).append(text[1:])
        self._begins = [
            (first, re.compile(f"{re.escape(first)}(?={_rest_pattern(rest)})"))
            for first, rest in rests.items()
        ]
        if self.added:
            # Longest first, as the tokenizer finds them.
            self._tokens = re.compile(
                "("
                + "|".join(map(re.escape, sorted(self.added, key=len, reverse=True)))
                + ")"
            )
            # The tokenizer's own normalizer, pre-tokenizer and model, which
            # it shares, without its added tokens: how it encodes ordinary
            # text.
            if ordinary_tokens:
                # Keep their original IDs while removing the control tokens:
                # ordinary adapter tokens must still encode in client text.
                plain = json.loads(backend.to_str())
                plain["added_tokens"] = [
                    token
                    for token in plain["added_tokens"]
                    if token["content"] in ordinary_tokens
                ]
                self._plain = Tokenizer.from_str(json.dumps(plain))
                self._ordinary_ids = {
                    self._plain.token_to_id(text): backend.token_to_id(text)
                    for text in ordinary_tokens
                    if self._plain.token_to_id(text) != backend.token_to_id(text)
                }
            else:
                self._plain = Tokenizer(backend.model)
                if backend.normalizer is not None:
                    self._plain.normalizer = backend.normalizer
                self._plain.pre_tokenizer = backend.pre_tokenizer
                self._ordinary_ids = {}
        self.entries = LRUCache(
            self.BUDGET_PROMPTS * max_context * self.BYTES_PER_TOKEN,
            self.LANE_PROMPTS * lanes,
        )
        self.hits = self.misses = self.reused_tokens = 0
        self.lock = threading.Lock()
        self.turns = GeneratedTurns(tokenizer, self.added, QUOTE, *turn)

    @staticmethod
    def _marked(begun):
        """A function: `sub` hashes its whole pattern to look up a replacement text."""
        return begun[0] + QUOTE

    def quote(self, value):
        """Marks each added token that begins in a string or key of `value`, even one
        cut off at the end, which the template's next text could complete."""
        if isinstance(value, str):
            # A template may delete a NUL, which would complete the token around it.
            if "\x00" in value:
                value = value.replace("\x00", "\ufffd")
            for first, begins in self._begins:
                # Few strings hold the character, so this check saves most searches.
                if first in value:
                    value = begins.sub(self._marked, value)
            return value
        if isinstance(value, dict):
            return {self.quote(key): self.quote(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.quote(item) for item in value]
        return value

    def _fast_backend(self):
        backend = self.tokenizer.backend_tokenizer
        if (
            self.added
            and backend.truncation is None
            and backend.padding is None
            and backend.encode_special_tokens
            == getattr(self.tokenizer, "split_special_tokens", None)
        ):
            return backend
        return None

    def raw_ids(self, text, *, add_special_tokens=False):
        """The IDs of a tokenizable string."""
        backend = self._fast_backend()
        if backend is not None:
            if (
                self._segmentable
                and not add_special_tokens
                and len(text) > _SEGMENT_CHARS
            ):
                return _segment_ids(backend, text)
            return backend.encode_batch_fast(
                [text], add_special_tokens=add_special_tokens
            )[0].ids
        return self.tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]

    def _plain_ids(self, texts):
        # One batch for the short runs between the template's tokens.
        limit = _SEGMENT_CHARS if self._segmentable else sys.maxsize
        short = [text for text in texts if len(text) <= limit]
        batch = iter(self._plain.encode_batch_fast(short, add_special_tokens=False))
        for text in texts:
            if len(text) <= limit:
                yield next(batch).ids
            else:
                yield _segment_ids(self._plain, text)

    def tokens(self, text):
        """The tokens of a rendered prompt, or of a part that encodes on its own. With
        marks, only the added tokens still spelled whole are the template's."""
        text = tokenizable(text)
        if QUOTE not in text and self.literal:
            return self.raw_ids(text)
        parts = self._tokens.split(text)
        plain = self._plain_ids([unquoted(part) for part in parts[::2]])

        def plain_ids(ids):
            if self._ordinary_ids:
                return [self._ordinary_ids.get(token, token) for token in ids]
            return ids

        tokens = plain_ids(next(plain))
        for token, following in zip(parts[1::2], plain):
            tokens.append(self.added[token])
            tokens.extend(plain_ids(following))
        return tokens

    def _extended(self, text, owner):
        """The longest cached prompt that `text` extends, or None. Needs the lock."""
        return max(
            (
                kept
                for each, kept in self.entries
                if each == owner and text.startswith(kept)
            ),
            key=len,
            default=None,
        )

    def open_turn(self, text, tokens, salt):
        """The turn that the prompt leaves the model to write (GeneratedTurns.open)."""
        owner = salt, self.turns.path
        with self.lock:
            key = self._extended(text, owner)
            digest = None if key is None else self.entries.get((owner, key))[-1]
        return self.turns.open(text, tokens, salt, digest)

    def encode(self, text, salt=0):
        """The prompt's uint32 tokens, owned by the caller. `salt` is zero for none."""
        owner = salt, self.turns.follow()
        boundary = text.rfind(self.marker) + len(self.marker)
        if not self.enabled or boundary < max(len(self.marker), self.MIN_PREFIX_CHARS):
            return self._whole(text, salt)
        prefix = text[:boundary]
        with self.lock:
            # The longest cached prompt that this one extends is taken whole. Only if
            # there is none are prompts compared message by message, which costs more.
            key = self._extended(prefix, owner)
            # How many of the cached prompt's cuts to reuse; None for all.
            shared = digest = None
            reused_chars = 0 if key is None else len(key)
            segmented = (
                self._segmentable
                and boundary - reused_chars > _SEGMENT_CHARS
                and QUOTE not in prefix
                and self._fast_backend() is not None
            )
            if key is None:
                for (each, kept), (_, ends, *_) in self.entries.items():
                    if each != owner:
                        continue
                    # Only the cuts that would improve the match.
                    count = bisect.bisect_right(ends, reused_chars)
                    start = reused_chars
                    for i in range(count, len(ends) - 1):
                        end = ends[i]
                        # Inside a message the next character must match too.
                        marker = kept.endswith(self.marker, 0, end)
                        if not marker and not segmented:
                            continue
                        if prefix[start:end] != kept[start:end] or (
                            not marker and prefix[end : end + 1] != kept[end : end + 1]
                        ):
                            break
                        count, start = i + 1, end
                    if (
                        start > reused_chars
                        and prefix[:reused_chars] == kept[:reused_chars]
                    ):
                        key, shared, reused_chars = kept, count, start
            if key is None:
                self.misses += 1
                tokens, char_ends, token_ends = array("I"), array("Q"), array("Q")
            else:
                entry = self.entries.get((owner, key))
                cached_tokens, char_ends, token_ends, whole = entry
                digest = whole if shared is None else None
                char_ends, token_ends = char_ends[:shared], token_ends[:shared]
                tokens = cached_tokens[: token_ends[-1]]
                self.hits += 1
                self.reused_tokens += len(tokens)
        if reused_chars < boundary:
            # Each marker's token ends a message. If another added token consumed part
            # of a marker, none is found for it and the prompt encodes whole.
            end = reused_chars
            for stop, suffix, cut in self._pieces(
                text, reused_chars, boundary, salt, segmented, digest
            ):
                index = -1
                while (mark := prefix.find(self.marker, end, stop)) >= 0:
                    end = mark + len(self.marker)
                    try:
                        index = suffix.index(self.marker_id, index + 1)
                    except ValueError:
                        return self._whole(text, salt)
                    char_ends.append(end)
                    token_ends.append(len(tokens) + index + 1)
                tokens.extend(suffix)
                if cut and end < stop:
                    char_ends.append(stop)
                    token_ends.append(len(tokens))
                    end = stop
            if self.turns.enabled:
                digest = self.turns.digest(prefix, boundary, salt, digest)
            # The cuts are message and segment ends, in characters and in tokens.
            entry = (array("I", tokens), char_ends, token_ends, digest)
            size = sys.getsizeof(prefix) + sys.getsizeof(entry)
            size += sum(map(sys.getsizeof, entry))
            if size <= self.entries.budget_bytes:
                with self.lock:
                    # An extension replaces the prompt; a branch does not.
                    if key is not None and prefix.startswith(key):
                        self.entries.pop((owner, key))
                    self.entries.put((owner, prefix), entry, size)
        tokens.extend(self.tokens(text[boundary:]))
        return tokens

    def _pieces(self, text, begin, last, salt, segmented=False, digest=None):
        """(end, tokens, whether another prompt may cut there) from `begin` to `last`.
        What the server generated keeps its own tokens, uncut."""
        # A turn's stop token may follow `last`.
        found = self.turns.find(text, begin, salt, self._parts, digest)
        turns = [turn for turn in found if turn[1] <= last]
        for start, stop, generated in (*turns, (last, None, None)):
            if segmented and start - begin > _SEGMENT_CHARS:
                for end, tokens in _segments(
                    self.tokenizer.backend_tokenizer, tokenizable(text[:start]), begin
                ):
                    yield end, tokens, True
            elif start > begin:
                yield start, self.tokens(text[begin:start]), True
            if generated is not None:
                yield stop, generated, False
                begin = stop

    def _whole(self, text, salt):
        tokens = array("I")
        for _, piece, _ in self._pieces(text, 0, len(text), salt):
            tokens.extend(piece)
        return tokens

    def _parts(self, text):
        return self._tokens.split(text)

    def split(self, text):
        """The tokens up to the last marker and the text after it, which encodes on its
        own; no tokens and the whole text if the tokenizer does not split there."""
        boundary = text.rfind(self.marker)
        if self.enabled and boundary >= 0:
            boundary += len(self.marker)
            head = self.tokens(text[:boundary])
            # Another added token may have consumed part of the marker.
            if head and head[-1] == self.marker_id:
                return head, text[boundary:]
        return [], text

    def stats(self):
        with self.lock:
            return {
                "enabled": self.enabled,
                "entries": len(self.entries),
                "bytes": self.entries.bytes,
                "budget_bytes": self.entries.budget_bytes,
                "capacity": self.entries.capacity,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.entries.evictions,
                "reused_tokens": self.reused_tokens,
            }

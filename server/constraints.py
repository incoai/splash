"""Tokenizer contract and cached token-level output constraints."""

import threading
from concurrent.futures import Future, wait

from llguidance import LLMatcher, LLParserLimits, LLTokenizer
from llguidance.numpy import allocate_token_bitmask, fill_next_token_bitmask

from .errors import APIError, ConstraintError
from .lru import LRUCache
from .protocol import NO_PARENT
from .tokenization import added_tokens


def guidance_tokenizer(tokenizer, **options):
    """llguidance's table of a fast tokenizer, imported late: llguidance.hf imports
    transformers, which the server imports only once its engine has started."""
    from llguidance.hf import from_tokenizer

    return from_tokenizer(tokenizer, **options)


# As many optional properties as a parser row holds: past it a mask allows stop tokens alone.
PARSER_LIMITS = LLParserLimits(step_max_items=150_000)


class TokenConstraint:
    def __init__(self, matcher, ready):
        self.matcher = matcher
        self.vocabulary = ready.vocabulary_size
        self.eos_tokens = ready.stop_token_ids
        # Of one mask request: before the anchor and after each simulated token.
        self.rows = ready.mask_rows
        self.bitmask = allocate_token_bitmask(self.rows, self.vocabulary)
        # The reader thread commits batches, the mask thread consumes them.
        self._lock = threading.Lock()
        self._committed: list[tuple[int, ...]] = []

    def commit(self, token_ids):
        if any(not 0 <= token < self.vocabulary for token in token_ids):
            raise ConstraintError("generated token is out of range")
        with self._lock:
            self._committed.append(tuple(token_ids))

    def finish(self):
        """Checks the tokens generated after the last mask."""
        self._consume_committed()

    def masks(self, simulation_tokens, parents):
        """The grammar's mask before the first simulated token and after each one's
        path, and the tokens it forces there, as pairs of a row and a token."""
        self._consume_committed()
        rows = len(simulation_tokens) + 1
        if rows > self.rows:
            raise ConstraintError("too many simulation tokens")
        # Mask row r + 1 follows token r, and the first token row 0.
        follows = [0 if parent == NO_PARENT else parent + 1 for parent in parents]
        children = [[] for _ in range(rows)]
        for row, parent_row in enumerate(follows, 1):
            children[parent_row].append(row)
        reached, forced = [False] * rows, [()] * rows
        self._reach(self.matcher, 0, reached, forced)
        # Branches walk copies: the matcher itself holds only what the engine committed.
        if simulation_tokens:
            walker = self.matcher.deep_copy()
            self._walk(walker, 0, simulation_tokens, children, reached, forced)
        # A refused token's row takes its parent's mask, as every mask must admit one.
        for row in range(1, rows):
            if not reached[row]:
                self.bitmask[row] = self.bitmask[follows[row - 1]]
        if not self.bitmask[:rows].any(axis=1).all():
            raise ConstraintError("output grammar has no valid token")
        pairs = tuple(
            value
            for row, tokens in enumerate(forced)
            for token in tokens
            for value in (row, token)
        )
        return self.bitmask[:rows].tobytes(), pairs

    def _reach(self, matcher, row, reached, forced):
        """Fills mask row `row` and, where the engine reads them, the tokens forced
        there, at most as many as the frame of a mask response holds a row."""
        fill_next_token_bitmask(matcher, self.bitmask, row)
        reached[row] = True
        if row or len(forced) == 1:
            forced[row] = tuple(matcher.compute_ff_tokens()[: self.rows - 1])

    def _walk(self, matcher, row, tokens, children, reached, forced):
        """Fills the rows below `row`, whose state `matcher` is in."""
        last = len(children[row]) - 1
        for index, child in enumerate(children[row]):
            token = tokens[child - 1]
            if not 0 <= token < self.vocabulary or token in self.eos_tokens:
                continue
            branch = matcher if index == last else matcher.deep_copy()
            if branch.try_consume_tokens([token]):
                self._reach(branch, child, reached, forced)
                self._walk(branch, child, tokens, children, reached, forced)

    def _consume_committed(self):
        with self._lock:
            batches, self._committed = self._committed, []
        for token_ids in batches:
            # LLGuidance's bulk API rejects EOS after a NoExtension stop.
            stopped_eos = (
                len(token_ids) == 1
                and token_ids[0] in self.eos_tokens
                and not self.matcher.is_error()
                and self.matcher.is_stopped()
                and self.matcher.is_accepting()
            )
            valid = (
                self.matcher.consume_token(token_ids[0])
                if stopped_eos
                else self.matcher.consume_tokens(token_ids)
            )
            if not valid:
                # The lines after the first dump the parser state, output included.
                error = self.matcher.get_error()
                raise ConstraintError(
                    error.splitlines()[0] if error else "invalid token"
                )


class TokenizerContractError(ValueError):
    """The tokenizer does not encode the tokens its chat format or engine serves by."""


def _require_single_tokens(tokenizer, kind, texts):
    for text in filter(None, texts):
        if len(tokenizer.encode(text, add_special_tokens=False)) != 1:
            raise TokenizerContractError(
                f"tokenizer must encode the {kind} {text!r} as one token"
            )


def validate_tokenizer(tokenizer, chat_format, ordinary_tokens=()):
    """Before the engine starts, refuse a tokenizer that does not encode the
    tags chat_format reads the model's output by as that format has them:
    the close of thinking, the model's own opening of it where the model
    opens it, and a call's opening must each be the format's tokens, and
    each stop text and each visible tag one token (check_capabilities checks
    which stop tokens, once the engine names them). Where that opening is a
    header (think_header_ids), each text frame must be its tokens up to its
    recipient and then another token, so that the recipient a spent
    thinking budget forbids is the one token at which the model chooses
    whom it writes to. Refuse too one whose
    added tokens the server could not keep out of the text a client sent
    (tokenization.added_tokens), which would serve a prompt that quotes a tag
    with the tag as its control token."""
    try:
        added_tokens(tokenizer, ordinary_tokens)
    except ValueError as error:
        raise TokenizerContractError(str(error)) from None
    vocabulary = tokenizer.get_vocab()
    expected = {
        chat_format.think_close: (chat_format.think_end_id,),
        chat_format.call_syntax.call_tag: (chat_format.call_open_id,),
    }
    if (name_close_id := chat_format.call_syntax.name_close_id) is not None:
        expected[chat_format.call_syntax.name_close] = (name_close_id,)
    if chat_format.budget_start_ids:
        expected[chat_format.think_open] = chat_format.budget_start_ids
    for text, token_ids in expected.items():
        if (
            len(token_ids) == 1 and vocabulary.get(text) != token_ids[0]
        ) or tokenizer.encode(text, add_special_tokens=False) != list(token_ids):
            native = (
                f"native token {token_ids[0]}"
                if len(token_ids) == 1
                else f"native tokens {list(token_ids)}"
            )
            raise TokenizerContractError(f"tokenizer must encode {text!r} as {native}")
    header = chat_format.think_header_ids
    # A spent thinking budget forbids one recipient token, so frames must differ there.
    recipient = len(header) - 2
    for frame in chat_format.text_frames if header else ():
        tokens = tokenizer.encode(frame, add_special_tokens=False)
        if tokens[:recipient] != list(header[:recipient]) or tokens[
            recipient : recipient + 1
        ] in ([], [header[recipient]]):
            raise TokenizerContractError(
                f"tokenizer must encode {frame!r} as native tokens "
                f"{list(header[:recipient])} and then another recipient than "
                f"{chat_format.think_open!r}'s"
            )
    _require_single_tokens(tokenizer, "tag", chat_format.visible_tags)
    _require_single_tokens(tokenizer, "stop text", chat_format.stop_tokens)


def stop_token_ids(tokenizer, chat_format):
    """The token of each of the chat format's stop texts (validate_tokenizer)."""
    return tuple(
        tokenizer.encode(stop, add_special_tokens=False)[0]
        for stop in chat_format.stop_tokens
    )


def check_capabilities(tokenizer, chat_format, ready):
    """Refuse a tokenizer that does not fit the engine's vocabulary, stops or vision."""
    vocabulary = tokenizer.get_vocab()
    if not vocabulary or any(
        type(token_id) is not int or not 0 <= token_id < ready.vocabulary_size
        for token_id in vocabulary.values()
    ):
        raise TokenizerContractError(
            "tokenizer vocabulary does not fit the native model"
        )
    stops = stop_token_ids(tokenizer, chat_format)
    if sorted(stops) != sorted(ready.stop_token_ids):
        raise TokenizerContractError(
            f"the tokenizer encodes the stop texts {chat_format.stop_tokens} as "
            f"tokens {stops}, but the native model stops at {ready.stop_token_ids}"
        )
    if tokenizer.eos_token_id not in ready.stop_token_ids:
        raise TokenizerContractError(
            "tokenizer EOS token does not match the native model"
        )
    if ready.vision:
        pad = chat_format.image_pad
        if pad is None:
            raise TokenizerContractError(
                "the native model serves images, but its chat template has no "
                "image placeholder"
            )
        images = (
            chat_format.image_open,
            chat_format.image_close,
            chat_format.image_break,
        )
        video = (
            chat_format.video_pad,
            chat_format.video_open,
            chat_format.video_separator,
            chat_format.video_close,
        )
        _require_single_tokens(tokenizer, "image placeholder", (pad,))
        _require_single_tokens(tokenizer, "image's tag", images)
        _require_single_tokens(tokenizer, "video's tag", video)


def _grammar_error(error):
    # A compiler panic carries a backtrace, not a reason, and the lines after the
    # first echo the grammar source.
    if error.startswith("panic"):
        return APIError(400, "tool or output schema is too large to compile")
    return APIError(400, f"unsupported tool or output schema: {error.splitlines()[0]}")


class ConstraintFactory:
    CACHE_SIZE = 32
    CACHE_SOURCE_BYTES = 8 * 1024 * 1024

    @staticmethod
    def table(tokenizer, chat_format, vocabulary):
        return guidance_tokenizer(
            tokenizer,
            n_vocab=vocabulary,
            eos_token=list(stop_token_ids(tokenizer, chat_format)),
            slices=LLTokenizer.json_slices(),
        )

    def __init__(self, table, ready):
        self.ready = ready
        self.tokenizer = table
        # Compiled matchers by grammar, within a budget of grammar bytes.
        self.cache = LRUCache(self.CACHE_SOURCE_BYTES, self.CACHE_SIZE)
        self.lock = threading.Lock()
        self.pending = {}
        self.hits = 0
        self.misses = 0

    def create(self, grammar, *, timeout=None, prefixes=None):
        """`prefixes` returns pairs of tokens the output must be able to begin with and
        the error if not: a compiled grammar can still exceed the parser's limits."""
        matcher = self._matcher(grammar, timeout, prefixes)
        return TokenConstraint(matcher.deep_copy(), self.ready)

    def _matcher(self, grammar, timeout, prefixes):
        # Identical misses share one compilation, which runs outside the lock.
        with self.lock:
            cached = self.cache.get(grammar)
            if cached is not None:
                self.hits += 1
                return cached
            pending = self.pending.get(grammar)
            owner = pending is None
            if owner:
                pending = self.pending[grammar] = Future()
        if not owner:
            if not wait((pending,), timeout=timeout).done:
                raise APIError(504, "request timed out", "request_timeout")
            matcher = pending.result()
            with self.lock:
                # Marks the matcher as the most recently used.
                self.cache.get(grammar)
                self.hits += 1
            return matcher
        try:
            matcher = LLMatcher(
                self.tokenizer, grammar, log_level=0, limits=PARSER_LIMITS
            )
            if matcher.is_error():
                raise _grammar_error(matcher.get_error())
            for tokens, message in prefixes() if prefixes else ():
                if not matcher.deep_copy().consume_tokens(tokens):
                    raise APIError(400, message)
            size = len(grammar.encode())
            # The cache bounds source bytes; LLGuidance bounds compiler complexity.
            with self.lock:
                self.misses += 1
                self.cache.put(grammar, matcher, size)
            pending.set_result(matcher)
            return matcher
        except BaseException as error:
            pending.set_exception(error)
            raise
        finally:
            with self.lock:
                del self.pending[grammar]

    def stats(self):
        with self.lock:
            return {
                "entries": len(self.cache),
                "capacity": self.cache.capacity,
                "source_bytes": self.cache.bytes,
                "source_budget_bytes": self.cache.budget_bytes,
                "hits": self.hits,
                "misses": self.misses,
            }

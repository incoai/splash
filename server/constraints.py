"""Tokenizer contract and cached token-level output constraints."""

import threading
from concurrent.futures import Future, wait

from llguidance import LLMatcher, LLTokenizer
from llguidance.numpy import allocate_token_bitmask, fill_next_token_bitmask

from .errors import APIError, ConstraintError
from .lru import LRUCache
from .protocol import NO_PARENT
from .tokenization import added_tokens


def guidance_tokenizer(tokenizer, **options):
    """llguidance's table of a fast tokenizer (llguidance.hf.from_tokenizer).
    Imported when a table is built: llguidance.hf imports transformers, which
    the server imports only once its engine has started (server.main)."""
    from llguidance.hf import from_tokenizer

    return from_tokenizer(tokenizer, **options)


class TokenConstraint:
    def __init__(self, matcher, ready):
        self.matcher = matcher
        # From the engine's Ready: the target's vocabulary, which each mask
        # covers; its stop tokens, which end a grammar's output; and the rows
        # of one mask request, before the anchor and after each simulated
        # token.
        self.vocabulary = ready.vocabulary_size
        self.eos_tokens = ready.stop_token_ids
        self.rows = ready.mask_rows
        self.bitmask = allocate_token_bitmask(self.rows, self.vocabulary)
        # Generated batches the grammar has not consumed yet. The reader
        # thread commits them; the mask thread consumes them before the next
        # mask, so reading the native stream never waits for the grammar.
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
        """The grammar's mask before the first simulated token, then one
        after each token's path: the tokens from the first along their
        parents to it (protocol.MaskRequestEvent), a verify block's rows as
        its tree. Beside them, the tokens the grammar forces after the paths
        the engine reads them for, as the pairs of a row and a token
        protocol.MaskResponseFrame carries: a cycle whose retained path ends
        at a row, its anchor's at least, proposes them next, and a first
        token's request reads its one row. The grammar walks the tree depth
        first and only forward: the committed matcher fills row 0 and moves
        on by commits alone, the tree is walked on a copy of it, and a row
        with several children gives each but the last a copy of its own
        matcher. No matcher takes a token back: LLGuidance 1.8.0 keeps the
        last mask it computed keyed by the lexer state and the parser's row
        index, which another branch reaches again after a rollback with other
        parser rows under it, and then gets the mask of the branch it left
        (the fix, llguidance #390, is in no release). A token the grammar
        rejects, or a stop token, which ends the output, is a row the target
        never accepts, nor any row below it; those rows take their parent's
        mask, which admits a token as every mask must, and force nothing."""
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
        if simulation_tokens:
            walker = self.matcher.deep_copy()
            self._walk(walker, 0, simulation_tokens, children, reached, forced)
        # A parent's row comes before its children's.
        for row in range(1, rows):
            if not reached[row]:
                self.bitmask[row] = self.bitmask[follows[row - 1]]
        if not self.bitmask[:rows].any(axis=1).all():
            raise ConstraintError("output grammar has no valid token")
        # The forced tokens as the mask response carries them: pairs of a
        # row and a token.
        pairs = tuple(
            value
            for row, tokens in enumerate(forced)
            for token in tokens
            for value in (row, token)
        )
        return self.bitmask[:rows].tobytes(), pairs

    def _reach(self, matcher, row, reached, forced):
        """Mask row `row` of the matcher's state and, where the engine reads
        them, the tokens the grammar forces there: after each verify row's
        path (mask rows from 1, as a cycle retains its anchor at least), or
        before a first token (its request's one row). At most Ready's mask
        rows less one of them, as many as a request simulates: the engine
        takes a row and a token for that many after each row of a response
        (Protocol.cpp's forcedWords), and a grammar's longer forced run
        would otherwise send a response past its frame and close the
        connection, as a run of 13 tokens, a named tool call's opening, did
        an 8-token request's when a request simulated 8 tokens."""
        fill_next_token_bitmask(matcher, self.bitmask, row)
        reached[row] = True
        if row or len(forced) == 1:
            forced[row] = tuple(matcher.compute_ff_tokens()[: self.rows - 1])

    def _walk(self, matcher, row, tokens, children, reached, forced):
        """Fills the rows below mask row `row`, whose state `matcher` is in:
        the last child goes on in it, each other child in a copy. A token
        the grammar refuses leaves its matcher where it was."""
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
                # The lines after the first dump the parser state, output
                # included.
                error = self.matcher.get_error()
                raise ConstraintError(
                    error.splitlines()[0] if error else "invalid token"
                )


class TokenizerContractError(ValueError):
    """The model's tokenizer does not encode the tokens its chat format or
    its engine serves by."""


def validate_tokenizer(tokenizer, chat_format):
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
        added_tokens(tokenizer)
    except ValueError as error:
        raise TokenizerContractError(str(error)) from None
    vocabulary = tokenizer.get_vocab()
    expected = {
        chat_format.think_close: (chat_format.think_end_id,),
        chat_format.call_syntax.call_tag: (chat_format.call_open_id,),
    }
    if chat_format.budget_start_ids:
        expected[chat_format.think_open] = chat_format.budget_start_ids
    for text, token_ids in expected.items():
        # A tag of one token is that token of the vocabulary.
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
    for tag in chat_format.visible_tags:
        if len(tokenizer.encode(tag, add_special_tokens=False)) != 1:
            raise TokenizerContractError(
                f"tokenizer must encode the tag {tag!r} as one token"
            )
    for stop in chat_format.stop_tokens:
        if len(tokenizer.encode(stop, add_special_tokens=False)) != 1:
            raise TokenizerContractError(
                f"tokenizer must encode the stop text {stop!r} as one token"
            )


def stop_token_ids(tokenizer, chat_format):
    """The tokens the tokenizer encodes the chat format's stop texts as, one
    each (validate_tokenizer), which the engine's Ready must state too."""
    return tuple(
        tokenizer.encode(stop, add_special_tokens=False)[0]
        for stop in chat_format.stop_tokens
    )


def format_token_ids(tokenizer, chat_format):
    """The tokens beside its stops that the server compares, forces or
    writes a grammar's tags with in chat_format's output: its reasoning's
    opening and close, a call's opening, and each visible tag, one token
    each (validate_tokenizer)."""
    tags = {
        tokenizer.encode(tag, add_special_tokens=False)[0]
        for tag in chat_format.visible_tags
    }
    return {
        *chat_format.think_start_ids,
        chat_format.think_end_id,
        chat_format.call_open_id,
    } | tags


def check_output_keep_list(path, tokenizer, chat_format):
    """Before the engine starts, refuse an output keep-list
    (--output-keep-list) that lacks a token of format_token_ids: a reply
    could then never write it. The engine refuses a malformed file and one
    without a stop token."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[1:]
    except (OSError, UnicodeDecodeError) as error:
        raise TokenizerContractError(
            f"cannot read the output keep-list {path}: {error}"
        ) from None
    listed = {int(line) for line in lines if line.strip().isdigit()}
    missing = sorted(format_token_ids(tokenizer, chat_format) - listed)
    if missing:
        raise TokenizerContractError(
            f"the output keep-list {path} lacks the tokens {missing}, which mark "
            "a reply's reasoning or tool calls"
        )


def check_capabilities(tokenizer, chat_format, ready):
    """Once the engine is Ready, refuse a tokenizer that does not fit what it
    serves: its vocabulary must fit the engine's, its stop texts encode as
    exactly the engine's stop tokens, its EOS be one of them, and, where the
    engine serves images, the format's image placeholder be one token, as
    each token the format sets around it, and each of a video's."""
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
        if len(tokenizer.encode(pad, add_special_tokens=False)) != 1:
            raise TokenizerContractError(
                f"tokenizer must encode the image placeholder {pad!r} as one token"
            )
        for tag in filter(None, (chat_format.image_open, chat_format.image_close)):
            if len(tokenizer.encode(tag, add_special_tokens=False)) != 1:
                raise TokenizerContractError(
                    f"tokenizer must encode the image's tag {tag!r} as one token"
                )
        video = (
            chat_format.video_pad,
            chat_format.video_open,
            chat_format.video_separator,
            chat_format.video_close,
        )
        for tag in filter(None, video):
            if len(tokenizer.encode(tag, add_special_tokens=False)) != 1:
                raise TokenizerContractError(
                    f"tokenizer must encode the video's tag {tag!r} as one token"
                )


def _grammar_error(error):
    # A compiler panic carries a backtrace rather than a reason, and the lines
    # after the first echo the grammar source with every schema it holds.
    if error.startswith("panic"):
        return APIError(400, "tool or output schema is too large to compile")
    return APIError(400, f"unsupported output schema: {error.splitlines()[0]}")


class ConstraintFactory:
    CACHE_SIZE = 32
    CACHE_SOURCE_BYTES = 8 * 1024 * 1024

    @staticmethod
    def table(tokenizer, chat_format, vocabulary):
        """llguidance's table of `tokenizer`, which every grammar's masks
        cover: the installation's `vocabulary` (assembly.vocabulary) and the
        chat format's stop tokens. The server builds it while the engine
        loads its weights (server.main): it takes 0.82 s on a 32-core M5
        Max."""
        return guidance_tokenizer(
            tokenizer,
            n_vocab=vocabulary,
            eos_token=list(stop_token_ids(tokenizer, chat_format)),
            slices=LLTokenizer.json_slices(),
        )

    def __init__(self, table, ready):
        # The engine's Ready, whose vocabulary, stop tokens and mask rows its
        # constraints are sized by, and the table built before it (table) of
        # the installation's vocabulary, which the engine checks against its
        # own as it loads; its stop tokens are those check_capabilities found
        # the Ready's.
        self.ready = ready
        self.tokenizer = table
        # Compiled matchers by grammar, within a budget of grammar bytes.
        self.cache = LRUCache(self.CACHE_SOURCE_BYTES, self.CACHE_SIZE)
        self.lock = threading.Lock()
        self.pending = {}
        self.hits = 0
        self.misses = 0

    def create(self, grammar, *, timeout=None, prefixes=None):
        """`prefixes`, called when the grammar is compiled, returns pairs of
        tokens the output must be able to begin with and the error for a
        grammar that cannot. A grammar can compile and still exceed the
        parser's limits where generation reaches a construct, after the whole
        prompt has been processed."""
        matcher = self._matcher(grammar, timeout, prefixes)
        return TokenConstraint(matcher.deep_copy(), self.ready)

    def _matcher(self, grammar, timeout, prefixes):
        # Compilation uses the frontend's bounded preparation slots. Share
        # identical misses without blocking unrelated immutable templates.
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
                # The shared matcher, if kept, is now the most recently used.
                self.cache.get(grammar)
                self.hits += 1
            return matcher
        try:
            error = LLMatcher.validate_grammar(grammar, self.tokenizer)
            if error:
                raise _grammar_error(error)
            matcher = LLMatcher(self.tokenizer, grammar, log_level=0)
            if matcher.is_error():
                raise _grammar_error(matcher.get_error())
            for tokens, message in prefixes() if prefixes else ():
                if not matcher.deep_copy().consume_tokens(tokens):
                    raise APIError(400, message)
            size = len(grammar.encode())
            # Oversized grammars remain usable without displacing the cache.
            # This bounds source bytes; LLGuidance bounds compiler complexity.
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

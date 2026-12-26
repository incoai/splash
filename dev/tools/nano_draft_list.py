#!/usr/bin/env python3
"""A NemoChonk --mtp-keep-list from your own text (run with mistral-common):

    nano_draft_list.py TEKKEN_JSON KEEP_LIST OUTPUT TEXT_FILE...

The draft head's 32,768 base tokens: the special tokens, then the tokens of
TEXT_FILE... by how often they occur, then the lowest ids of KEEP_LIST (a file
of nano_keep_list.py) not yet taken. Only tokens of KEEP_LIST are listed.

Every tenth block of text is held out first: the result line says what share
of its tokens the old base (the first 32,768 of KEEP_LIST) and a base of the
other blocks hold. The written list counts all blocks. Neither the output nor
the log ever holds a text, a token or a file name; the log is OUTPUT.log.
"""

import hashlib
import sys
import time
from collections import Counter
from pathlib import Path

VOCABULARY = 262144
SPECIALS = 1000
BASE = 32768  # TEXT_PROXY_BASE_ROWS
BLOCK = 4096  # characters, then to the end of the line
KEEP_HEADER = f"# splash-keep-list v1 vocab={VOCABULARY}"
DRAFT_HEADER = f"# splash-draft-list v1 vocab={VOCABULARY}"


def draft_base(counts, keep):
    """The BASE tokens of `keep` (ascending), most frequent first after the specials."""
    allowed = set(keep)
    base = list(range(SPECIALS))
    base += sorted(
        (t for t in counts if t >= SPECIALS and t in allowed),
        key=lambda t: (-counts[t], t),
    )[: BASE - SPECIALS]
    taken = set(base)
    for token in keep:
        if len(base) == BASE:
            break
        if token not in taken:
            base.append(token)
    return base


def share(counts, base):
    """The share of the counted text tokens that `base` holds."""
    held = set(base)
    total = sum(n for t, n in counts.items() if t >= SPECIALS)
    found = sum(n for t, n in counts.items() if t >= SPECIALS and t in held)
    return found / total if total else 0.0


def control(tokenizer, keep):
    sentence = "Привіт, їжаче! Hello, world. Привіт, привіт."
    ids = tokenizer.encode(sentence, bos=False, eos=False)
    assert tokenizer.decode(ids) == sentence
    counts = Counter(ids)
    base = draft_base(counts, keep)
    assert len(base) == len(set(base)) == BASE
    assert base[:SPECIALS] == list(range(SPECIALS))
    front = base[SPECIALS : SPECIALS + len(counts)]
    assert set(front) == set(counts)
    assert [counts[t] for t in front] == sorted(counts.values(), reverse=True)
    assert share(counts, base) == 1.0 and share(counts, range(SPECIALS)) == 0.0


def blocks(paths):
    for index, path in enumerate(paths):
        try:
            with open(path, encoding="utf-8", errors="replace") as source:
                while block := source.read(BLOCK):
                    yield index, block + source.readline(BLOCK)
        except OSError as error:
            # The name stays out: it may say what the text is.
            raise SystemExit(
                f"event=failed file_index={index} error={type(error).__name__}"
            )


def run(tekken, keep_path, output, paths, emit, rev):
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    tokenizer = Tekkenizer.from_file(tekken)
    with open(keep_path, encoding="ascii") as source:
        if source.readline().rstrip("\n") != KEEP_HEADER:
            raise SystemExit("event=failed error=keep_list_header")
        keep = [int(line) for line in source]
    if len(keep) < BASE or keep[:SPECIALS] != list(range(SPECIALS)):
        raise SystemExit("event=failed error=keep_list_contents")
    control(tokenizer, keep)
    emit("event=control name=known_sentence ok=true")

    train, held = Counter(), Counter()
    count = characters = 0
    reported = time.monotonic()
    for index, block in blocks(paths):
        ids = tokenizer.encode(block, bos=False, eos=False)
        (held if count % 10 == 9 else train).update(ids)
        count += 1
        characters += len(block)
        if time.monotonic() - reported >= 10:
            reported = time.monotonic()
            emit(
                f"event=progress file={index + 1}/{len(paths)} blocks={count} characters={characters}"
            )
    counts = train + held
    if not counts:
        raise SystemExit("event=failed error=no_text")

    base = draft_base(counts, keep)
    with open(output, "w", encoding="ascii") as out:
        out.write(DRAFT_HEADER + "\n")
        out.writelines(f"{token}\n" for token in base)
    old = keep[:BASE]
    counted = sum(1 for t in counts if t >= SPECIALS)
    emit(
        f"event=result tool_rev={rev} files={len(paths)} characters={characters} "
        f"tokens={sum(counts.values())} distinct={counted} "
        f"from_text={min(BASE - SPECIALS, len(set(counts) & set(keep[SPECIALS:])))} "
        f"off_keep_list_share={1 - share(counts, keep):.4f} "
        f"held_tokens={sum(held.values())} "
        f"held_share_old_base={share(held, old):.4f} "
        f"held_share_new_base={share(held, draft_base(train, keep)):.4f}"
    )


def main(argv):
    if len(argv) < 5:
        raise SystemExit(__doc__)
    tekken, keep_path, output, paths = argv[1], argv[2], argv[3], argv[4:]
    if Path(output).resolve() in {
        Path(p).resolve() for p in (tekken, keep_path, *paths)
    }:
        raise SystemExit("event=failed error=output_is_an_input")
    rev = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    with open(output + ".log", "w", encoding="utf-8") as log:

        def emit(line):
            print(line, flush=True)
            print(line, file=log, flush=True)

        emit(f"event=phase_start tool=nano_draft_list tool_rev={rev}")
        try:
            run(tekken, keep_path, output, paths, emit, rev)
        except SystemExit as stop:
            emit(str(stop))
            raise SystemExit(1) from None
        except BaseException as error:
            # No message and no traceback: either may quote the text.
            emit(f"event=failed error={type(error).__name__}")
            raise SystemExit(1) from None


if __name__ == "__main__":
    main(sys.argv)

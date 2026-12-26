#!/usr/bin/env python3
"""A NemoChonk --output-keep-list from the tokenizer alone:

    nano_keep_list.py TEKKEN_JSON OUTPUT

A token is dropped when it holds a letter or mark of a script other than
Latin, Cyrillic and Greek, or one of the letters ы э ъ ё. Kept always: the
special, control and tool-call tokens, digits, punctuation, symbols, spaces,
the 256 single bytes (so any text can still be spelled), and fragments of a
character cut between two tokens.
"""

import base64
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

VOCABULARY = 262144
SPECIALS = 1000
DRAFT_BASE = 32768  # TEXT_PROXY_BASE_ROWS
DROPPED_LETTERS = set("ыэъёЫЭЪЁ")
# Name prefixes of the letters and marks that stay.
KEPT_NAMES = (
    "LATIN",
    "CYRILLIC",
    "GREEK",
    "COMBINING",
    "MODIFIER",
    "MATHEMATICAL",
    "DOUBLE-STRUCK",
    "SCRIPT",
    "BLACK-LETTER",
    "MICRO",
    "OHM",
    "KELVIN",
    "ANGSTROM",
    "FEMININE",
    "MASCULINE",
    "VARIATION SELECTOR",
)


def keeps_char(char):
    if char in DROPPED_LETTERS:
        return False
    if unicodedata.category(char)[0] not in "LM":
        return True
    return unicodedata.name(char, "").startswith(KEPT_NAMES)


def keeps(token):
    if len(token) == 1:
        return True
    # "ignore" leaves out the cut ends of a character split between tokens.
    text = token.decode("utf-8", "ignore")
    # NFC, so that a decomposed ё or ы-like pair is read as its letter.
    return all(map(keeps_char, unicodedata.normalize("NFC", text)))


def keep_list(tekken):
    specials = tekken["config"]["default_num_special_tokens"]
    size = tekken["config"]["default_vocab_size"]
    if specials != SPECIALS or size != VOCABULARY:
        raise SystemExit(f"not Nano's tokenizer: {specials} specials, {size} tokens")
    ids = list(range(SPECIALS))
    for entry in tekken["vocab"][: size - specials]:
        if keeps(base64.b64decode(entry["token_bytes"])):
            ids.append(specials + entry["rank"])
    return ids


def self_check():
    for text in ("a", "Привіт", "їжак ґанок є", " 42,;{}()=><", "Ω≈", "。", "😀"):
        assert keeps(text.encode()), text
    for text in ("ы", " это", "объ", "ёж", "中文", " العربية", "한국", "हिन्दी"):
        assert not keeps(text.encode()), text
    assert keeps("中".encode()[:2]) and keeps(b"\xd1")


def cyrillic_tokens(tekken, ids):
    """How many of `ids` spell a letter of the Ukrainian or Russian alphabet."""
    letters = set("абвгґдеєжзиіїйклмнопрстуфхцчшщьюяыэъё")
    vocab = tekken["vocab"]
    return sum(
        not letters.isdisjoint(
            base64.b64decode(vocab[t - SPECIALS]["token_bytes"])
            .decode("utf-8", "ignore")
            .lower()
        )
        for t in ids
        if t >= SPECIALS
    )


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__)
    rev = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    with open(argv[2] + ".log", "w", encoding="utf-8") as log:

        def emit(line):
            print(line)
            print(line, file=log)

        emit(f"event=phase_start tool=nano_keep_list tool_rev={rev}")
        self_check()
        emit("event=control name=known_tokens ok=true")
        with open(argv[1], encoding="utf-8") as source:
            tekken = json.load(source)
        ids = keep_list(tekken)
        with open(argv[2], "w", encoding="ascii") as out:
            out.write(f"# splash-keep-list v1 vocab={VOCABULARY}\n")
            out.writelines(f"{token}\n" for token in ids)
        rows = (len(ids) + 63) // 64 * 64
        # The draft head's base is the first DRAFT_BASE rows of the head.
        base = ids[:DRAFT_BASE]
        emit(
            f"event=result tool_rev={rev} vocabulary={VOCABULARY} kept={len(ids)} "
            f"kept_share={len(ids) / VOCABULARY:.4f} head_rows={rows} "
            f"draft_base_last_id={base[-1]} "
            f"dropped_below_{DRAFT_BASE}={DRAFT_BASE - sum(t < DRAFT_BASE for t in ids)} "
            f"cyrillic_in_old_base={cyrillic_tokens(tekken, range(DRAFT_BASE))} "
            f"cyrillic_in_new_base={cyrillic_tokens(tekken, base)} "
            f"cyrillic_kept={cyrillic_tokens(tekken, ids)}"
        )


if __name__ == "__main__":
    main(sys.argv)

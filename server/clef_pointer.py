"""Extractive Clef readout. Source coordinates are Unicode code points, never token IDs."""

import base64
import math
import re
from datetime import date
from time import strptime
from typing import NotRequired, TypedDict

import numpy as np
import regex

# Keep words together but retain boundaries within unsegmented scripts and
# around numbers/punctuation. Adjacent whitespace stays in the model input.
_UNIT = regex.compile(r"\p{Script=Latin}[\p{Script=Latin}\p{M}]*|\p{Nd}+|(?=\S)\X")
_SUFFIX = '\nAnswer: "'
KINDS = ("text", "number", "date", "time")


class PointerWire(TypedDict):
    ids: list[int]
    pointer: list[list[int]]
    pointer_layer: NotRequired[int]


def encode(
    tokenizer, state, fields
) -> tuple[PointerWire, list[tuple[int, int]], list[int]]:
    def tokens(s):
        return tokenizer.tokenize_segment(s)

    ids = tokens(
        "Read the source. Copy the shortest exact answer for each question, "
        "or NONE if missing.\nSource:\n"
    )
    first = len(ids)
    units = []
    rows = []
    prev = 0
    for match in _UNIT.finditer(state):
        rows.append(len(ids) - first)
        units.append(match.span())
        ids.extend(tokens(state[prev : match.end()]))
        prev = match.end()
        if len(ids) > 16384:
            raise ValueError("Clef pointer input exceeds 16384 tokens")
    if not units:
        raise ValueError("nonblank source text required")
    spans = [[first, len(ids)]]
    if (len(ids) - first) * len(fields) > 32768:
        raise ValueError("source tokens times fields exceeds 32768")
    for name, field in fields.items():
        prompt = field.get("instructions") or name
        ids.extend(tokens("\nQuestion: " + prompt + _SUFFIX))
        spans.append([len(ids) - 4, len(ids)])
        if len(ids) > 16384:
            raise ValueError("Clef pointer input exceeds 16384 tokens")
    return {"ids": ids, "pointer": spans}, units, rows


def read_features(worker, state, fields, deadline):
    scores, units, tokens, _ = read_states(worker, state, fields, deadline)
    return scores, units, tokens


def read_states(worker, state, fields, deadline, *, layer=None):
    payload, units, rows = encode(worker.tokenizer, state, fields)
    if layer is not None:
        payload["pointer_layer"] = layer
    result = worker._exchange(payload, deadline)
    n = payload["pointer"][0][1] - payload["pointer"][0][0]
    # The reply must be the one prefill sent: a token count or feature size
    # for any other input cannot be scored against this source.
    if not isinstance(result, dict) or result.get("tokens") != len(payload["ids"]):
        raise RuntimeError("invalid Clef pointer features")
    try:
        raw = np.frombuffer(
            base64.b64decode(result["affinities"], validate=True), dtype="<f4"
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("invalid Clef pointer features") from error
    # Qwen4: 10 full-attention layers, 16 query heads, four taps per question.
    if raw.size != 160 * len(fields) * 4 * n:
        raise RuntimeError("invalid Clef pointer features")
    scores = raw.reshape(160, len(fields), 4, n)
    if not np.isfinite(scores).all():
        raise RuntimeError("nonfinite Clef pointer features")
    unit_scores = np.maximum.reduceat(scores, rows, axis=-1)
    affinities = unit_scores.transpose(1, 3, 0, 2).reshape(len(fields), len(units), 640)
    if layer is None:
        return affinities, units, result["tokens"], None
    try:
        raw_states = np.frombuffer(
            base64.b64decode(result["pointer_hidden"], validate=True), dtype="<u2"
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("invalid Clef pointer features") from error
    if raw_states.size != result["tokens"] * 2048:
        raise RuntimeError("invalid Clef pointer features")
    raw_states = raw_states.reshape(result["tokens"], 2048)
    first, stop = payload["pointer"][0]
    end_rows = [first + i - 1 for i in rows[1:]] + [stop - 1]
    hidden = (raw_states[end_rows].astype("<u4") << 16).view("<f4")
    if not np.isfinite(hidden).all():
        raise RuntimeError("nonfinite Clef source states")
    return affinities, units, result["tokens"], hidden


def features(state, fields, scores, units):
    # Each head has a different logit scale. Preserve both relative position
    # within the document and absolute strength across examples.
    centered = scores - scores.mean(1, keepdims=True)
    relative = centered / np.maximum(centered.std(1, keepdims=True), 0.5)
    local = []
    for i, (start, stop) in enumerate(units):
        s = state[start:stop]
        local.append(
            [
                s.isdecimal(),
                s.istitle(),
                s.isupper(),
                s.islower(),
                s.isalpha() and not s.isascii(),
                not s.isalnum(),
                s.isascii(),
                s in "$€£¥",
                s in ",，.。;；!！?？、",
                s in "-/:：",
                s in "\"'「」『』《》“”",
                start == 0 or state[start - 1].isspace(),
                stop == len(state) or state[stop].isspace(),
                i == 0,
                i == len(units) - 1,
                min(len(s), 12) / 12,
            ]
        )
    shape = np.broadcast_to(
        np.asarray(local, dtype=np.float32), (*scores.shape[:2], 16)
    )
    types = np.array(
        [[f["type"] == k for k in KINDS] for f in fields.values()], np.float32
    )
    kind = np.broadcast_to(types[:, None], (*scores.shape[:2], len(KINDS)))
    # The same literal can occur in different clauses. Let the convolutions
    # learn whether matching nearby question words distinguishes occurrences.
    words = [state[a:b].casefold() for a, b in units]
    breaks = (
        [0]
        + [i + 1 for i, word in enumerate(words) if word in ".!?;。！？；"]
        + [len(words)]
    )
    match = np.zeros((*scores.shape[:2], 2), np.float32)
    for i, (key, field) in enumerate(fields.items()):
        prompt = field.get("instructions") or key
        terms = {m.group().casefold() for m in _UNIT.finditer(prompt)}
        match[i, :, 0] = [word.isalnum() and word in terms for word in words]
        for lo, hi in zip(breaks, breaks[1:]):
            match[i, lo:hi, 1] = min(float(match[i, lo:hi, 0].sum()), 3.0)
    return np.concatenate(
        [relative, np.clip(centered / 4, -4, 4), shape * 3, kind * 2, match * 6],
        axis=-1,
    )


def head(x, weights):
    def project(v, name):
        return v @ weights[name + ".weight"].T + weights[name + ".bias"]

    h = np.maximum(0, project(x, "in_proj"))
    for name in ("context", "boundary"):
        padded = np.pad(h, ((0, 0), (2, 2), (0, 0)))
        window = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=1)
        h = np.maximum(0, project(window.reshape(*x.shape[:2], -1), name))
    logits = project(h, "out")
    presence = project(h.max(axis=1), "present")[:, 0]
    return logits, presence


def best_span(logits):
    """Maximum joint start/end score with end >= start, in linear space."""
    starts, ends = logits[:, 0], logits[:, 1]
    last = int(np.argmax(np.maximum.accumulate(starts) + ends))
    first = int(np.argmax(starts[: last + 1]))
    return first, last


_TYPED = {
    "number": re.compile(
        r"(?<!\d)[+-]?[$€£¥]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)"
    ),
    "date": re.compile(
        r"(?<!\d)(?:\d{4}-\d\d-\d\d|\d{4}年\d{1,2}月\d{1,2}日|"
        r"\d{1,2} [a-zA-Z]+ \d{4}|[a-zA-Z]+ \d{1,2},? \d{4})(?!\d)"
    ),
    "time": re.compile(r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?!\d)"),
}


def normalize(kind, source):
    if kind == "text":
        return source
    if kind == "number":
        literal = re.sub(r"(?<![A-Za-z])[A-Z]{1,3}(?=\$)|[$€£¥,]", "", source)
        value = float(literal) if "." in literal else int(literal)
        if not math.isfinite(value):
            raise ValueError("nonfinite number")
        return value
    if kind == "time":
        return source.zfill(5 if source.count(":") == 1 else 8)
    for fmt in (
        "%Y-%m-%d",
        "%Y年%m月%d日",
        "%d %B %Y",
        "%B %d %Y",
        "%d %b %Y",
        "%b %d %Y",
    ):
        try:
            return date(*strptime(source.replace(",", ""), fmt)[:3]).isoformat()
        except ValueError:
            continue
    raise ValueError("invalid calendar date")


def decode(state, field, units, logits, presence):
    kind = field["type"]
    first, last = best_span(logits)
    start, stop = units[first][0], units[last][1]
    p_null = 1 / (1 + math.exp(max(-60, min(60, float(presence)))))
    # A typed field may expand to a complete literal containing the learned
    # start position, but never jump to a different mention elsewhere.
    if kind != "text":
        literal = next(
            (m for m in _TYPED[kind].finditer(state) if m.start() <= start < m.end()),
            None,
        )
        if literal:
            start, stop = literal.span()
        else:
            return {
                "type": kind,
                "value": None,
                "guess": None,
                "p_null": p_null,
                "confidence": 0.0,
            }
    try:
        value = normalize(kind, state[start:stop])
    except (ValueError, OverflowError):
        return {
            "type": kind,
            "value": None,
            "guess": None,
            "p_null": p_null,
            "confidence": 0.0,
        }
    prob = np.exp(logits - logits.max(axis=0))
    prob /= prob.sum(axis=0)
    confidence = min(1 - p_null, float(prob[first, 0]), float(prob[last, 1]))
    absent = p_null >= field.get("null_threshold", 0.5)
    answer = {
        "type": kind,
        "value": None if absent else value,
        "guess": value,
        "p_null": p_null,
        "confidence": confidence,
    }
    if not absent:
        answer["span" if kind == "text" else "source_span"] = [start, stop]
    return answer


class PointerHead:
    name = "pointer-v1"

    def __init__(self, path):
        expected = {
            "in_proj": (48, 1302),
            "context": (48, 240),
            "boundary": (32, 240),
            "out": (3, 32),
            "present": (1, 32),
        }
        with np.load(path, allow_pickle=False) as arrays:
            try:
                version = arrays["version"].item()
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("unsupported pointer head version") from error
            if version != 1:
                raise ValueError("unsupported pointer head version")
            self.weights = {}
            for name, shape in expected.items():
                for suffix, size in ((".weight", shape), (".bias", shape[:1])):
                    try:
                        value = arrays[name + suffix]
                    except KeyError:
                        raise ValueError(
                            "invalid pointer head parameter: " + name + suffix
                        ) from None
                    if (
                        value.dtype != np.float32
                        or value.shape != size
                        or not np.isfinite(value).all()
                    ):
                        raise ValueError(
                            "invalid pointer head parameter: " + name + suffix
                        )
                    self.weights[name + suffix] = value
            try:
                self.span_t = float(arrays["span_temperature"])
                self.null_t = float(arrays["null_temperature"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("invalid pointer temperatures") from error
            if not (0 < self.span_t <= 10 and 0 < self.null_t <= 10):
                raise ValueError("invalid pointer temperatures")

    def extract(self, worker, state, fields, deadline):
        # The backbone is causal. Do not let a JSON serializer's object order
        # change what earlier question context any later field can see.
        ordered = dict(sorted(fields.items()))
        scores, units, count = read_features(worker, state, ordered, deadline)
        logits, presence = head(features(state, ordered, scores, units), self.weights)
        answers = {}
        for i, (name, field) in enumerate(ordered.items()):
            bounds, evidence = logits[i, :, :2], presence[i]
            # The max-pooled presence head was trained on at most 105 units.
            # On a long source, localize globally, then pool the evidence in
            # the training range around that anchor using the same prefill.
            width = 105
            if len(units) > width:
                anchor, _ = best_span(bounds)
                lo = max(0, min(anchor - width // 2, len(units) - width))
                segment = slice(lo, lo + width)
                local = features(
                    state, {name: field}, scores[i : i + 1, segment], units[segment]
                )
                _, local_presence = head(local, self.weights)
                evidence = local_presence[0]
            answers[name] = decode(
                state,
                field,
                units,
                bounds / self.span_t,
                evidence / self.null_t,
            )
        return {name: answers[name] for name in fields}, count

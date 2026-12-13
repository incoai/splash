"""Single-prefill joint span decoder for distilled Clef extraction."""

import math
import re
import zipfile

import numpy as np

from .clef_pointer import _TYPED, KINDS, PointerHead, features, normalize, read_states

WIDTH = 32


def inputs(state, fields, scores, units, hidden, adapter):
    x = features(state, fields, scores, units)
    # Separate document salience from evidence specific to this question.
    contrast = x[..., :640] - x[..., :640].mean(0, keepdims=True)
    if adapter is None:
        return np.concatenate((x, contrast), -1)
    h = hidden if hidden.ndim == 2 else hidden[: len(units), int(adapter["layer"])]
    h = h.astype(np.float32, copy=False)
    h = (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-5)
    key = (h - adapter["center"]) @ adapter["basis"]
    return np.concatenate(
        (x, contrast, np.broadcast_to(key, (*x.shape[:2], key.shape[1]))), -1
    )


def intervals(state, field, units):
    """All legal endpoint pairs for a literal, including repeated occurrences."""
    n = len(units)
    kind = field["type"]
    valid = np.arange(n)[:, None] + np.arange(WIDTH)[None, :] < n
    if kind == "text":
        return valid
    valid.fill(False)
    starts = {s: i for i, (s, _) in enumerate(units)}
    ends = {e: i for i, (_, e) in enumerate(units)}
    # Match from every start: a malformed word-date can overlap the year of
    # a valid ISO date. A currency prefix belongs to the literal, not its value.
    for start, i in starts.items():
        literal = _TYPED[kind].match(state, start)
        if literal is None:
            continue
        if kind == "number" and literal.group().startswith("$") and i:
            lo, hi = units[i - 1]
            if hi == start and re.fullmatch("[A-Z]{1,3}", state[lo:hi]):
                i -= 1
        j = ends.get(literal.end())
        if j is None or not 0 <= j - i < WIDTH:
            continue
        try:
            normalize(kind, literal.group())
        except (ValueError, OverflowError):
            continue
        valid[i, j - i] = True
    return valid


def joint(x, state, fields, units, weights):
    """Score start, end, interior, compatibility and abstention in one distribution."""

    def linear(v, name):
        return v @ weights[name + ".weight"].T + weights[name + ".bias"]

    h = np.maximum(0, linear(x, "encode"))
    for layer in ("local", "combine"):
        window = np.lib.stride_tricks.sliding_window_view(
            np.pad(h, ((0, 0), (2, 2), (0, 0))), 5, axis=1
        )
        h = np.maximum(0, linear(window.reshape(*x.shape[:2], -1), layer))
    z = linear(h, "pair")
    n = x.shape[1]
    ends = np.minimum(np.arange(n)[:, None] + np.arange(WIDTH)[None, :], n - 1)
    compat = np.einsum("bik,bijk->bij", z[:, :, 3:19], z[:, ends, 19:]) / 4
    prefix = np.pad(z[:, :, 2].cumsum(1), ((0, 0), (1, 0)))
    inside = (prefix[:, ends + 1] - prefix[:, :-1, None]) / (
        np.arange(WIDTH, dtype="f") + 1
    )
    types = [KINDS.index(f["type"]) for f in fields.values()]
    total = (
        z[:, :, 0, None]
        + z[:, ends, 1]
        + compat
        + inside
        + weights["length"][types, None, :]
    )
    valid = np.stack([intervals(state, f, units) for f in fields.values()])
    flat = np.where(valid, total, -np.inf).reshape(len(fields), -1)
    null = linear(h.max(1), "absent")
    return np.concatenate([flat, null], 1)


def answers(state, fields, units, logits, temperature):
    results = {}
    for (name, f), scores in zip(fields.items(), logits):
        scaled = (scores - scores.max()) / temperature
        probs = np.exp(scaled)
        probs /= probs.sum()
        p_null = float(probs[-1])
        best = int(probs[:-1].argmax())
        has_span = math.isfinite(float(scores[best]))
        val, span = None, None
        if has_span:
            i, d = divmod(best, WIDTH)
            span = [units[i][0], units[i + d][1]]
            val = normalize(f["type"], state[slice(*span)])
        absent = not has_span or p_null >= f.get("null_threshold", 0.5)
        result = dict(
            type=f["type"],
            value=None if absent else val,
            guess=val,
            confidence=p_null if absent else float(probs[best]),
            p_null=p_null,
        )
        if not absent:
            result["span" if f["type"] == "text" else "source_span"] = span
        results[name] = result
    return results


def load_pointer(path, capabilities):
    try:
        archive = np.load(path, allow_pickle=False)
    except (OSError, EOFError, ValueError, zipfile.BadZipFile) as error:
        raise ValueError(f"invalid Clef pointer head {path}") from error
    if not hasattr(archive, "files"):
        raise ValueError(f"invalid Clef pointer head {path}")
    with archive:
        try:
            version = archive["version"].item()
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid Clef pointer head {path}") from error
        if version == 2:
            return JointHead(archive, capabilities)
        if version == 1:
            return PointerHead(path)
        raise ValueError(f"unsupported Clef pointer head version {version}")


class JointHead:
    name = "pointer-v2"

    def __init__(self, archive, capabilities):
        self.params = {}
        self.layer = None
        n = 1942
        shapes: dict[str, tuple[int, ...]] = {"length": (4, WIDTH)}
        if "layer" in archive:
            try:
                self.layer = int(archive["layer"].item())
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "missing or incompatible Clef transfer layer"
                ) from error
            if self.layer not in range(3) or capabilities.get("pointer_layers") != [
                16,
                28,
                40,
            ]:
                raise ValueError("missing or incompatible Clef transfer layer")
            n += 64
            shapes.update(center=(2048,), basis=(2048, 64))
        for key, shape in (
            ("encode", (64, n)),
            ("local", (64, 320)),
            ("combine", (48, 320)),
            ("pair", (35, 48)),
            ("absent", (1, 48)),
        ):
            shapes[key + ".weight"] = shape
            shapes[key + ".bias"] = shape[:1]
        for key, shape in shapes.items():
            try:
                value = archive[key]
            except KeyError:
                raise ValueError("invalid joint pointer parameter: " + key) from None
            if (
                value.dtype != np.float32
                or value.shape != shape
                or not np.isfinite(value).all()
            ):
                raise ValueError("invalid joint pointer parameter: " + key)
            self.params[key] = value
        try:
            self.temperature = float(archive["temperature"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid joint temperature") from error
        if not 0 < self.temperature <= 10:
            raise ValueError("invalid joint temperature")

    def extract(self, worker, state, fields, deadline):
        ordered = dict(sorted(fields.items()))
        scores, units, count, states = read_states(
            worker, state, ordered, deadline, layer=self.layer
        )
        x = inputs(
            state,
            ordered,
            scores,
            units,
            states,
            self.params if states is not None else None,
        )
        logits = joint(x, state, ordered, units, self.params)
        out = answers(state, ordered, units, logits, self.temperature)
        return {name: out[name] for name in fields}, count

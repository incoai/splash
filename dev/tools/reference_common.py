"""What the fp32 reference forwards of the language models share
(flint_reference.py, inkling2_reference.py, muse_glimmer_reference.py): their
norms and gates in numpy fp32, the prefixes a logits dump scores, how they
read a token file and a command line's layers."""

from pathlib import Path

import numpy as np


def unweighted_norm(x: np.ndarray, eps: float) -> np.ndarray:
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return unweighted_norm(x, eps) * weight


def sigmoid(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


def softcap(x: np.ndarray, cap: float) -> np.ndarray:
    return np.tanh(x / cap) * cap


def record_prefixes(count: int, records: int) -> list[int]:
    """Up to records prefix lengths spread evenly over 1 to count - 1, the
    longest included: the proper prefixes a logits dump scores."""
    if count < 2 or records < 1:
        return []
    spread = np.linspace(1, count - 1, min(records, count - 1))
    return sorted({int(length) for length in spread.round()})


def read_tokens(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.int64).reshape(-1)
    return np.array(path.read_text().split(), dtype=np.int64)


def layer_list(text: str) -> list[int]:
    return [int(layer) for layer in text.split(",") if layer]

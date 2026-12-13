"""Clef-2 JSON Lines inference worker."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace


def _emit(payload):
    sys.stdout.write(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    sys.stdout.flush()


def _load(checkpoint: Path, device: str):
    with redirect_stdout(sys.stderr):
        from .checkpoint import ClefCheckpoint
        from .head import ClefHead
        from .tokenizer import Qwen4Tokenizer

        engine = ClefCheckpoint(checkpoint, device)
        head = ClefHead(checkpoint)
        tokenizer = Qwen4Tokenizer(checkpoint)
    return engine, head, tokenizer


def main() -> int:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 3:
        _emit({"error": "usage: python -m runtime.clef.worker CHECKPOINT DEVICE"})
        return 1

    try:
        engine, head, tokenizer = _load(Path(sys.argv[1]), sys.argv[2])
    except Exception as error:
        _emit({"error": str(error)})
        return 1

    _emit({"ready": True})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            specs = [(qid, SimpleNamespace(**spec)) for qid, spec in request["specs"]]
            with redirect_stdout(sys.stderr):
                probabilities, tokens = head.score(
                    engine, tokenizer, request["body"], specs
                )
        except ValueError as error:
            _emit({"error": str(error), "status": 400})
        except Exception as error:
            _emit({"error": str(error), "status": 500})
        else:
            _emit({"probabilities": probabilities, "tokens": int(tokens)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

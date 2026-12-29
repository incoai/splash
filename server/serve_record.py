"""The serve record, `<runtime>/serve-PORT.json`: how a server's start and engine go."""

# The launcher runs this before .venv exists: import only the standard library and the
# protocol and diagnostics modules.

import contextlib
import json
import os
from pathlib import Path

from .diagnostics import print_status
from .protocol import StartFailureKind


def _name(kind: StartFailureKind) -> str:
    return kind.name.lower()


# The kinds of a failure: the engine's StartFailureKind names, then the frontend's.
CONFIGURATION = _name(StartFailureKind.CONFIGURATION)
MODEL = _name(StartFailureKind.MODEL)
DEVICE = _name(StartFailureKind.DEVICE)
INTERNAL = _name(StartFailureKind.INTERNAL)
# The server cannot listen at its address.
PORT = "port"
# An upgrade of Splash holds the installation.
UPGRADE = "upgrade"
INSTALL = "install"
# The server stopped restarting its engine.
STOPPED = "stopped"


class NotRecorded(Exception):
    """A record that cannot be written: its path and the system's error."""


def starting(path: Path | None):
    """Raises NotRecorded, which fails the start: no stale record may stand for it."""
    _write(path, "starting")


def ready(path: Path | None):
    """Raises NotRecorded, which fails the start."""
    _write(path, "ready")


def entered(path: Path | None, phase: str, **details):
    """Record `phase`, but a record that cannot be written is only a warning."""
    try:
        _write(path, phase, **details)
    except NotRecorded as error:
        print_status(f"Warning · {error}", error=True)


def warming(path: Path | None, steps_done: int, steps: int):
    entered(path, "warming", warmup={"steps_done": steps_done, "steps": steps})


def failed(path: Path | None, failure: dict):
    entered(path, "failed", failure=failure)


def _write(path, phase, **details):
    """Replace the record atomically; NotRecorded where it cannot be."""
    if path is None:
        return
    pid = os.getpid()
    sibling = path.with_name(f".{path.name}.{pid}")
    record = {"pid": pid, "phase": phase, **details}
    try:
        sibling.write_text(json.dumps(record, separators=(",", ":")))
        os.replace(sibling, path)
    except OSError as error:
        with contextlib.suppress(OSError):
            sibling.unlink(missing_ok=True)
        raise NotRecorded(
            f"cannot write the serve record {path}: {error.strerror or error}"
        ) from None


def failure(kind: str, message: str) -> dict:
    return {"kind": kind, "message": message}


def engine_failure(event, message: str) -> dict:
    """The engine's StartFailedEvent: its kind, and a shortfall's numbers by name."""
    record = {"kind": _name(event.kind)}
    if event.required_bytes or event.budget_bytes or event.plan_context_tokens:
        record |= {
            "bound": event.bound.name.lower(),
            "required_bytes": event.required_bytes,
            "budget_bytes": event.budget_bytes,
            "plan_context_tokens": event.plan_context_tokens,
        }
    return record | {"message": message}

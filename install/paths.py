"""Immutable program files and writable per-user data, for source or release."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGED = (ROOT / "release.json").is_file()


def data_directory(value):
    """The absolute directory `value` names, ~ expanded; None for no value."""
    if not value:
        return None
    path = Path(os.path.expanduser(value))
    if not path.is_absolute():
        raise SystemExit(
            f"error: SPLASH_DATA_DIR must be an absolute path, not {value!r}"
        )
    return path


_NAMED = data_directory(os.environ.get("SPLASH_DATA_DIR"))
_SUPPORT = Path.home() / "Library/Application Support/Splash"
# A source checkout keeps the thinking key in Application Support, its models in its tree.
DATA = _NAMED or _SUPPORT
# Encrypts hidden reasoning and the persistent cache.
THINKING_KEY = DATA / "thinking.key"
MODELS = DATA / "models" if PACKAGED or _NAMED else ROOT / "install/models"
# Locks and serve records, never moved by SPLASH_DATA_DIR: every server must see them all.
RUNTIME = _SUPPORT / "runtime" if PACKAGED else ROOT / "build/runtime"
# The selection link that owns each Hub cache pin (hub.pin_owner); shared by every models root.
PIN_OWNERS = _SUPPORT / "pin-owners"
PYTHON = ROOT / ("python/bin/python3" if PACKAGED else ".venv/bin/python")
BINARY = ROOT / ("engine/splash" if PACKAGED else "build/splash")

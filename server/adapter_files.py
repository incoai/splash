"""What a LoRA adapter's files tell of it, read from disk without the engine: its name,
rank, scale and targets."""

from install.assembly import LORA_FILES
from install.models import ModelError, read_json

from .status_fields import number_or_zero


def read_adapter(directory):
    """What a LoRA adapter's files tell of it, or None where there is none to read."""
    config_path, weights = (directory / name for name in LORA_FILES)
    try:
        config = read_json(config_path)
        size = weights.stat().st_size
    except (ModelError, OSError):
        return None
    targets = config.get("target_modules")
    if isinstance(targets, (list, tuple)):
        targets = sorted(str(name) for name in targets)
    elif targets is not None:
        targets = [str(targets)]
    return {
        "name": _adapter_name(config_path),
        "base_model": config.get("base_model_name_or_path"),
        "rank": number_or_zero(config.get("r")),
        "alpha": number_or_zero(config.get("lora_alpha")),
        "rslora": config.get("use_rslora") is True,
        "targets": targets or [],
        "file_bytes": size,
    }


def _adapter_name(config_path):
    """Its Hub id where the file is a Hub cache's, else its folder's name."""
    source = config_path.resolve()
    for part in source.parts:
        if part.startswith("models--"):
            # As install/hub.py reads a Hub cache folder's name.
            return part.removeprefix("models--").replace("--", "/")
    return config_path.parent.resolve().name

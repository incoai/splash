"""Reading fields of the engine's status document, where a field may be missing."""

from .metrics import is_finite_number


def number_or_zero(value):
    """value when it is a number, else 0."""
    return value if is_finite_number(value) else 0


def object_at(status, *path):
    """The object at path, or an empty one where there is none."""
    for key in path:
        status = status.get(key) if isinstance(status, dict) else None
    return status if isinstance(status, dict) else {}

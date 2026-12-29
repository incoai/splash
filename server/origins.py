"""Parse HTTP authorities, browser origins and --allowed-origin values.
Standard library only: the launcher imports it before .venv exists."""

from urllib.parse import urlsplit

ANY_ORIGIN = "*"
DEFAULT_PORTS = {"http": 80, "https": 443}


def parse_authority(value):
    if not value or any(ord(char) <= 32 or ord(char) >= 127 for char in value):
        raise ValueError("invalid authority")
    parsed = urlsplit("//" + value)
    if (
        not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("invalid authority")
    return parsed.hostname.lower().rstrip("."), parsed.port


def parse_origin(value):
    # As a browser serializes it: a scheme and an authority, nothing after them.
    if "*" in value or any(ord(char) <= 32 or ord(char) >= 127 for char in value):
        raise ValueError("invalid origin")
    parsed = urlsplit(value)
    if not parsed.scheme or parsed.path or parsed.query or parsed.fragment:
        raise ValueError("invalid origin")
    host, port = parse_authority(parsed.netloc)
    return (
        parsed.scheme,
        host,
        DEFAULT_PORTS.get(parsed.scheme) if port is None else port,
    )


def parse_allowed_origin(value):
    """ANY_ORIGIN, or an origin's scheme, host and port."""
    if value == ANY_ORIGIN:
        return ANY_ORIGIN
    if "*" in value:
        raise ValueError(
            f"{value} is not an origin: only a bare '*' admits every origin; "
            "origins are matched exactly, so patterns such as tauri://* or "
            "http://*.example.com are not supported"
        )
    try:
        return parse_origin(value)
    except ValueError:
        raise ValueError(
            f"{value} is not an origin: expected a scheme and a host, as in "
            "tauri://localhost or http://localhost:3000, or '*' for every origin"
        ) from None

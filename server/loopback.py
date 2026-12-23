"""Requests to the Splash server on this Mac's loopback, as the launcher and
`splash generate --rewrite` make them, and a free port there for a page.

Standard library only: the launcher makes them before .venv exists.
"""

import http.client
import json
import os
import urllib.parse
import urllib.request


class Refusal(RuntimeError):
    """An error the server answered with."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class _AnyStatus(urllib.request.HTTPErrorProcessor):
    """Every status is an answer, an error's to be read and a redirect's not
    to be followed: the server never redirects, and a request that followed
    one would take the server's key to wherever it pointed."""

    def http_response(self, request, response):
        return response


# The server is on this Mac's loopback: requests to it connect directly, so
# no proxy, the environment's or the system's, receives the server's key, nor
# any address a redirect names.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}), _AnyStatus())


# How many ports a page tries where its user names none.
_PORTS = 20


def base_url(port):
    return f"http://127.0.0.1:{port}"


def page_url(port, model=None):
    """The address of the page of `splash create`, which begins with `model`."""
    asked = f"/#{urllib.parse.urlencode({'model': model})}" if model else ""
    return base_url(port) + asked


def free_port(named, first, taken):
    """The port that the user names, or the first free one from `first` on. taken:
    whether another program has a port."""
    ports = [named] if named else range(first, first + _PORTS)
    for port in ports:
        if not taken(port):
            return port
    raise OSError(
        f"another program has port {named}"
        if named
        else f"other programs have the ports {ports[0]} to {ports[-1]}: name one with "
        "--port"
    )


def request_json(port, path, body=None, *, timeout=None):
    """What the server on this port answers to a GET of path, or to a POST of
    body; None where no Splash server answers. Raises the Refusal it answers
    with. An exception meanwhile, as a stop, closes the connection, by which
    the server ends the request."""
    request = urllib.request.Request(base_url(port) + path)
    if body is not None:
        request.data = json.dumps(body).encode()
        request.add_header("Content-Type", "application/json")
    if key := os.environ.get("SPLASH_API_KEY"):
        request.add_header("Authorization", f"Bearer {key}")
    try:
        with _DIRECT.open(request, timeout=timeout) as response:
            answer = json.loads(response.read())
    except (OSError, ValueError, http.client.HTTPException):
        return None
    if response.status == 200:
        return answer
    try:
        message = answer["error"]["message"]
    except (KeyError, TypeError):
        # Another program's: a Splash server's error says what it is.
        return None
    if response.status == 401:
        message = "Splash authentication failed; set SPLASH_API_KEY to the server's key"
    raise Refusal(response.status, message)

"""Compare serial greedy Chat replies with private and shared cache salts."""

import argparse
import hashlib
import http.client
import json
import os
import secrets
from pathlib import Path


def request(port, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("SPLASH_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    try:
        if body is None:
            connection.request("GET", "/status", headers=headers)
        else:
            connection.request(
                "POST", "/v1/chat/completions", json.dumps(body), headers
            )
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Splash returned HTTP {response.status}")
        return json.load(response)
    finally:
        connection.close()


def fields(choice):
    """The decoded reply, omitting generated call IDs."""
    message = choice["message"]
    yield "reasoning_content", message.get("reasoning_content") or ""
    yield "content", message.get("content") or ""
    for i, call in enumerate(message.get("tool_calls", [])):
        for name in ("name", "arguments"):
            yield f"tool_calls[{i}].{name}", call["function"][name]
    yield "finish_reason", choice["finish_reason"]


def difference(first, current):
    for name in sorted(first | current, key=lambda field: field == "finish_reason"):
        a, b = first.get(name), current.get(name)
        if a == b:
            continue
        if a is None or b is None:
            return {"field": name, "missing": "first" if a is None else "current"}
        index = next(
            (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
        )
        return {
            "field": name,
            "character": index,
            "first": a[index : index + 1],
            "current": b[index : index + 1],
        }
    return None


def trace(bodies, repeat, port):
    if not bodies or not all(
        isinstance(body, dict) and body.get("messages") for body in bodies
    ):
        raise ValueError("expected Chat request objects with messages")
    status = request(port)
    rows = []
    first = {}
    shared = secrets.token_hex(16)
    for mode in ("private", "shared"):
        for run in range(repeat):
            for i, body in enumerate(bodies):
                salt = shared if mode == "shared" else secrets.token_hex(16)
                reply = request(
                    port, dict(body, temperature=0, stream=False, cache_salt=salt)
                )
                output = dict(fields(reply["choices"][0]))
                rows.append(
                    {
                        "case": i,
                        "mode": mode,
                        "round": run,
                        "usage": reply["usage"],
                        "speculation": reply["metrics"].get("speculation"),
                        "finish_reason": output["finish_reason"],
                        "calls": {
                            k: v
                            for k, v in output.items()
                            if k.startswith("tool_calls[")
                        },
                        "reply_sha256": hashlib.sha256(
                            json.dumps(output).encode()
                        ).hexdigest(),
                        "difference": difference(first.setdefault(i, output), output),
                    }
                )
    return {
        "verify_rows": status["verify_rows"],
        "identity": status["identity"],
        "requests_sha256": hashlib.sha256(json.dumps(bodies).encode()).hexdigest(),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "requests",
        type=Path,
        nargs="+",
        help="one Chat JSON file per case, in request order",
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.repeat < 1:
        parser.error("expected a valid port and a positive repeat count")
    try:
        bodies = [
            json.loads(path.read_text(encoding="utf-8")) for path in args.requests
        ]
        result = trace(bodies, args.repeat, args.port)
    except (
        OSError,
        http.client.HTTPException,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

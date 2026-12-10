#!/usr/bin/env python3
"""HTTP front for the keyless web search in search.py.

    python3 http_server.py [--host 127.0.0.1] [--port 8787] [--token SECRET]

    GET /health
    GET /search?q=...&limit=8&market=en-US   (+ token, if one is set)

Answers {"query": ..., "results": [{"title", "url", "snippet"}, ...]}, so
any app that can make an HTTP request can give the served model web
search: declare a function tool in your request, and when the model calls
it, query this endpoint and return the results as the tool result.

Binds to loopback by default. --host 0.0.0.0 exposes it to your network;
pass --token then, or anyone who can reach the port can search through
you. Standard library only; no dependencies.
"""

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import search


def make_handler(token):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self, query):
            if not token:
                return True
            supplied = query.get("token", [""])[0]
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Bearer "):
                supplied = supplied or auth[len("Bearer "):]
            return supplied == token

        def do_GET(self):
            parts = urlsplit(self.path)
            query = parse_qs(parts.query)
            if parts.path == "/health":
                self._send(200, {"ok": True})
                return
            if parts.path != "/search":
                self._send(404, {"error": "try GET /search?q=... or GET /health"})
                return
            if not self._authorized(query):
                self._send(401, {"error": "missing or wrong token"})
                return
            question = query.get("q", [""])[0]
            if not question.strip():
                self._send(400, {"error": "q is required"})
                return
            try:
                limit = int(query.get("limit", ["8"])[0])
            except ValueError:
                limit = 8
            market = query.get("market", [None])[0]
            try:
                results = search.search(question, limit, market)
            except (search.SearchError, ValueError) as error:
                self._send(502, {"error": str(error)})
                return
            self._send(200, {"query": question, "results": results})

        def log_message(self, fmt, *args):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Keyless web search HTTP API")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default loopback)")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--token", default=None, help="require this token on every /search")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.token))
    server.daemon_threads = True
    print(
        f"web search HTTP API on http://{args.host}:{args.port}/search"
        + (" (token required)" if args.token else ""),
        file=sys.stderr,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
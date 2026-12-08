#!/usr/bin/env python3
"""Model Context Protocol server exposing the keyless web search as a tool.

    python3 mcp_server.py        # speaks MCP over stdin/stdout, one JSON object per line

Register it with any MCP client. Claude Code:

    claude mcp add --transport stdio splash-search -- \\
        python3 /absolute/path/to/websearch/mcp_server.py

The tool is `web_search(query, num_results?, market?)`. The client runs the
search on this machine and hands the results to the model — which is what a
hosted web_search tool does on the provider's servers, without needing one.
It works under `splash claude`, `splash codex` and `splash opencode` too:
the Splash launchers configure models and connections but leave MCP alone.
"""

import json
import sys

import search

PROTOCOL = "2025-03-26"
SERVER_INFO = {"name": "splash-web-search", "version": "1.0.0"}

TOOL = {
    "name": "web_search",
    "description": (
        "Search the web for current information, news, documentation, prices "
        "or any topic that may be past the model's knowledge or need sources. "
        "Returns ranked results with title, URL and snippet. Use it whenever "
        "the answer depends on live or recent web content, and cite the URLs."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query.",
            },
            "num_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "description": "How many results to return (default 8).",
            },
            "market": {
                "type": "string",
                "description": (
                    'Optional Bing market such as "en-US"; omit for localised results.'
                ),
            },
        },
        "required": ["query"],
    },
}


def _format(results, query):
    if not results:
        return f"No results for {query!r}."
    lines = []
    for number, result in enumerate(results, 1):
        lines.append(f"{number}. {result['title']}\n   {result['url']}")
        if result["snippet"]:
            lines.append(f"   {result['snippet']}")
    return "\n".join(lines)


def _handle(request):
    """One JSON-RPC message in, one response out, or None for a notification."""
    method = request.get("method")
    msg_id = request.get("id")
    is_request = "id" in request and method is not None
    params = request.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": params.get("protocolVersion") or PROTOCOL,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": [TOOL]}}
    if method == "tools/call":
        if params.get("name") != "web_search":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32602, "message": f"unknown tool {params.get('name')!r}"},
            }
        arguments = params.get("arguments") or {}
        question = arguments.get("query", "")
        try:
            results = search.search(
                question, arguments.get("num_results", 8), arguments.get("market")
            )
        except (search.SearchError, ValueError, TypeError, AttributeError) as error:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"web_search failed: {error}"}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [
                    {"type": "text", "text": _format(results, question if isinstance(question, str) else "")}
                ]
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if is_request:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"method {method!r} not found"},
        }
    return None


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            continue
        if not isinstance(request, dict):
            continue
        try:
            response = _handle(request)
        except Exception as error:  # one bad message must not end the session
            response = {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {"code": -32603, "message": f"internal error: {error}"},
            }
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
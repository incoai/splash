# Web search for Splash

> **Note (2026-12):** Splash's server now has this built in — `--web-search`
> and the `web_search` tool the server runs itself, with an engine registry
> (Bing, DuckDuckGo, Google, Baidu), a health endpoint and a chat-page
> switch (`docs/server.md#web-search`, `server/web_search.py`). This
> standalone prototype remains useful as the **MCP route for coding agents**
> (opencode, pi, and Claude Code/Codex without the server feature); its
> search core and the server's are folded copies of each other — bugfixes
> are mirrored between `search.py` and `server/web_search.py`.

Splash runs the model but no tool itself, and the hosted web search of
OpenAI/Anthropic/Codex needs a search service on the provider's servers,
which a local deployment does not have — `splash claude` therefore disables
Claude Code's WebSearch, and `splash codex` disables Codex's. This directory
supplies the missing piece: **keyless web search** backed by Bing's public
results page, standard library only, so anyone using the local model can
search the web.

No API key, no account, no Docker, no dependencies. Verified working from
this machine on 2026-12-08 (Bing; DuckDuckGo and Google refuse connections
from this network).

## Files

| File | What it is |
| --- | --- |
| `search.py` | the search core (Bing backend, 5-minute result cache); also a CLI: `python3 search.py "query" [limit] [market]` |
| `mcp_server.py` | MCP server exposing the core as a `web_search` tool, for agent clients |
| `http_server.py` | the same core as an HTTP API, for everything else |

Everything here is independent of Splash's own code — it sits beside the
checkout, survives `git pull`, and can be moved anywhere.

## Try it

```bash
cd websearch
python3 search.py "speculative decoding" 5        # JSON results on stdout
python3 mcp_server.py < /dev/null                  # exits; it speaks stdio
python3 http_server.py --port 8787 &               # then:
curl "http://127.0.0.1:8787/search?q=speculative+decoding&limit=5"
```

## Give agents search (MCP)

The agent runs the search on this machine and hands results to the model —
exactly what a hosted `web_search` tool does on the provider's servers,
without needing one. Splash's launchers leave MCP configuration alone, so
this works under `splash claude`, `splash codex` and `splash opencode` too
(`splash claude` keeps its built-in WebSearch disabled; the MCP tool
replaces it).

**Claude Code**

```bash
claude mcp add --transport stdio splash-search -- \
  python3 /Users/ppp/Github/splash/websearch/mcp_server.py
claude mcp list          # check it connects
```

**Codex** — add to `~/.codex/config.toml` (needs an MCP-capable Codex):

```toml
[mcp_servers.splash_search]
command = "python3"
args = ["/Users/ppp/Github/splash/websearch/mcp_server.py"]
```

**OpenCode** — add to `opencode.json` (check OpenCode's docs for the exact
schema of your version):

```json
{
  "mcp": {
    "splash-search": {
      "type": "local",
      "command": ["python3", "/Users/ppp/Github/splash/websearch/mcp_server.py"],
      "enabled": true
    }
  }
}
```

## Give your own apps search (HTTP API)

```bash
python3 http_server.py --port 8787            # loopback only
python3 http_server.py --port 8787 --host 0.0.0.0 --token SOME-SECRET
```

`GET /search?q=...&limit=8&market=en-US` answers
`{"query": ..., "results": [{"title", "url", "snippet"}, ...]}`;
`GET /health` for a liveness check. With `--token`, pass it as `?token=` or
`Authorization: Bearer`.

To wire it into an app that talks to Splash's API, use the function-tool
loop Splash supports natively: declare a `web_search` function tool in the
request; when the model emits a call, query this endpoint with the model's
query and return the results as the tool result; ask again. The model then
answers from the results and can cite their URLs.

## Exposing it to your network

Bind `--host 0.0.0.0` only when you mean it: anyone who can reach the port
can then search through your machine (and through your network's view of
Bing). Set `--token` when you do. The MCP route needs no exposure at all —
each user's agent spawns the server locally.

## Limits

- It scrapes Bing's public results page: fine for personal and team use,
  but not an official API — Bing can change its markup or tighten its
  anti-bot measures at any time, and heavy use can get rate-limited (the
  5-minute cache and the warm cookie jar help).
- Bing serves some queries poorly on its own: a few strings trigger a
  dictionary or vertical-search page instead of web results (e.g. anything
  starting with "latest"). The results come back as they are; a model that
  notices they are irrelevant can rephrase and retry.
- `ensearch=1` is deliberately unused: it answers 200 with unrelated
  results. DuckDuckGo and Google are unreachable from this network.
- To add a backend later (SearXNG, a paid API), write a function returning
  the same `{"title", "url", "snippet"}` dicts and call it from `search()`.
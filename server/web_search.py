"""The server's own web search: a built-in `web_search` tool that Chat
requests can run, the engines it searches with, and the round loop that runs
it between generations.

Standard library only, like the rest of the request path. The engines scrape
public results pages -- no key, no account -- and each reports its own
reachability (engine_status), so a client can show which work from this
network before choosing one. A search runs in-process: it fetches and parses
HTML, running no untrusted code, so it needs none of the containment a PDF
render does.

The Bing backend is folded from websearch/search.py (2026-12), which stays
standalone as the MCP route for coding agents; scraper bugfixes are mirrored
between the two. The others are best-effort parsers of their public pages,
fixture-tested offline: engines a network blocks report unavailable here
through engine_status, which is the honest answer for that network.
"""

from __future__ import annotations

import base64
import html
import http.cookiejar
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

from .errors import APIError, remaining_request_time

TOOL_NAME = "web_search"
# The searches one request runs, and the results each returns.
MAX_ROUNDS = 3
RESULTS_PER_QUERY = 5
LIMIT_MESSAGE = (
    f"The web search limit ({MAX_ROUNDS} searches per request) was reached; "
    "this call was not run. Answer now from the results you have."
)
INVALID_ARGUMENTS_MESSAGE = (
    "invalid arguments: web_search takes one string parameter, query"
)

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}
TIMEOUT = 12
RETRIES = 1  # extra attempts on a network failure, not on a refusal
# A results page this small, or one naming a check, is a block page rather
# than an answer.
BLOCK_PAGE_BYTES = 3000
# The Bing core's memory: an identical search is reused, so the engine is
# queried once, and the jar of cookies it answers searches from stays warm.
CACHE_TTL = 300
CACHE_MAX = 256
# What a health probe asks and how long it may take.
PROBE_QUERY = "test"
PROBE_TIMEOUT = 4.0
STATUS_TTL = 300.0

_STRIP = re.compile(r"<[^>]+>")
_PLAIN_OPENER = urllib.request.build_opener()


class SearchError(RuntimeError):
    """A search that could not be completed; the message is for the model."""


def _clean(fragment):
    """HTML fragments as plain text: no tags, no entities, no runs of space."""
    return re.sub(r"\s+", " ", html.unescape(_STRIP.sub(" ", fragment))).strip()


def _finish(candidates, limit):
    """(title, url, snippet) candidates as normalized, deduplicated results."""
    limit = max(1, min(int(limit), 10))
    results, seen = [], set()
    for title, url, snippet in candidates:
        title, url = _clean(title), url.strip()
        if not title or not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        results.append({"title": title, "url": url, "snippet": _clean(snippet)[:400]})
        if len(results) >= limit:
            break
    return results


def _looks_blocked(body, *markers):
    """Whether a page is a block or captcha page rather than a search."""
    lowered = body.lower()
    return (
        len(body) < BLOCK_PAGE_BYTES
        or "captcha" in lowered
        or any(marker.lower() in lowered for marker in markers)
    )


def _fetch(url, *, deadline=None, opener=None):
    """One results page: retried once on a network failure, a refusal raised
    at once, and an expired request deadline stopping between attempts (a 504,
    which ends the request) rather than sleeping past it. `opener` carries a
    cookie jar where the engine answers searches from one (Bing)."""
    request = urllib.request.Request(url, headers=_HEADERS)
    last = None
    for attempt in range(RETRIES + 1):
        timeout = TIMEOUT
        if deadline is not None:
            timeout = min(TIMEOUT, remaining_request_time(deadline))
        try:
            with (opener or _PLAIN_OPENER).open(request, timeout=timeout) as response:
                charset = response.headers.get_content_charset() or "utf-8"
                return response.read().decode(charset, "replace")
        except urllib.error.HTTPError as error:
            if 400 <= error.code < 500 and error.code not in (401, 407):
                raise SearchError(
                    f"the search engine refused the request (HTTP {error.code}); "
                    "it may be rate-limiting or blocking this network"
                ) from None
            last = error
        except (urllib.error.URLError, OSError) as error:
            last = error
        if attempt < RETRIES:
            if deadline is not None:
                remaining_request_time(deadline)
            time.sleep(1.0)
    raise SearchError(f"could not reach the search engine: {last}")


# --- Bing -----------------------------------------------------------------
# Folded from websearch/search.py. Bing answers a cold cookie jar with a
# redirect loop, so searches go out through a jar warmed on its homepage;
# the first URL variant that returns results is remembered and tried first.

BING_ENDPOINT = "https://cn.bing.com"
_BING_HOMEPAGE = BING_ENDPOINT + "/"

_RESULT_BLOCK = re.compile(r'<li class="b_algo\b.*?</li>', re.S)
_RESULT_LINK = re.compile(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_SNIPPET = re.compile(r"<p[^>]*>(.*?)</p>", re.S)

_bing_lock = threading.RLock()
_bing_opener = None
_bing_variant = None  # the URL suffix that last returned results
_bing_cache = {}


def _get_opener():
    """A cookie-aware opener, warmed once on the homepage. The redirect chain
    of a failed warm-up read still hands out the cookies searches need, so
    its failure is not one. The warm-up holds the lock across its read (up
    to TIMEOUT seconds): concurrent first searches queue behind it, which
    the prototype did and a local server accepts."""
    global _bing_opener
    with _bing_lock:
        if _bing_opener is None:
            jar = http.cookiejar.CookieJar()
            opener = urllib.request.build_opener(
                urllib.request.HTTPCookieProcessor(jar)
            )
            try:
                opener.open(_BING_HOMEPAGE, timeout=TIMEOUT).read(2048)
            except Exception:
                pass
            _bing_opener = opener
        return _bing_opener


def _reset_opener():
    global _bing_opener
    with _bing_lock:
        _bing_opener = None


def _real_url(url):
    """A Bing /ck/a redirect as the address it carries, for citing and
    fetching; anything else unchanged."""
    if "bing.com/ck/a" not in url:
        return url
    token = (
        urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("u") or [""]
    )[0]
    if not token.startswith("a1"):
        return url
    token = token[2:]
    token += "=" * (-len(token) % 4)
    for decode in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            decoded = decode(token).decode("utf-8", "replace")
        except (ValueError, TypeError):
            continue
        if decoded.startswith(("http://", "https://")):
            return decoded
    return url


def _parse_bing(body, limit):
    candidates = []
    for block in _RESULT_BLOCK.findall(body):
        link = _RESULT_LINK.search(block)
        if not link:
            continue
        snippet = _SNIPPET.search(block)
        candidates.append(
            (
                link.group(2),
                _real_url(html.unescape(link.group(1)).strip()),
                snippet.group(1) if snippet else "",
            )
        )
    return _finish(candidates, limit)


def _bing_suffixes():
    with _bing_lock:
        remembered = _bing_variant
    suffixes = []
    if remembered:
        suffixes.append(remembered)
    # ensearch=1 is absent on purpose: it answers 200 with unrelated results.
    for candidate in ("", "&mkt=en-US&setlang=en-US"):
        if candidate not in suffixes:
            suffixes.append(candidate)
    return suffixes


def bing_search(query, limit, deadline=None):
    """Bing's results page for a query: the remembered variant first, the
    localised page next, an international market as the last resort."""
    global _bing_variant
    if not isinstance(query, str) or not query.strip():
        raise SearchError("the search query is empty")
    query = query.strip()
    limit = max(1, min(int(limit), 10))
    key = (query, limit)
    now = time.monotonic()
    with _bing_lock:
        hit = _bing_cache.get(key)
        if hit and now - hit[0] < CACHE_TTL:
            return hit[1]
        if len(_bing_cache) >= CACHE_MAX:
            stale = sorted(
                _bing_cache, key=lambda k: _bing_cache[k][0]
            )[: len(_bing_cache) - CACHE_MAX + 1]
            for old in stale:
                del _bing_cache[old]
    base = (
        BING_ENDPOINT
        + "/search?q="
        + urllib.parse.quote_plus(query)
        + f"&count={limit}"
    )
    last_error = None
    for suffix in _bing_suffixes():
        try:
            body = _fetch(base + suffix, deadline=deadline, opener=_get_opener())
        except SearchError as error:
            last_error = error
            continue
        results = _parse_bing(body, limit)
        if results:
            with _bing_lock:
                _bing_variant = suffix
                _bing_cache[key] = (now, results)
            return results
        if _looks_blocked(body):
            last_error = SearchError(
                "the search engine returned a block or captcha page instead of results"
            )
            continue
        # A full results page with nothing in it: the query truly has none.
        with _bing_lock:
            _bing_cache[key] = (now, [])
        return []
    _reset_opener()  # the next call warms a fresh cookie jar
    raise last_error or SearchError("the search returned no results")


# --- DuckDuckGo ------------------------------------------------------------

DDG_ENDPOINT = "https://html.duckduckgo.com/html/"

_DD_RESULT = re.compile(
    r'<div class="result\b[^"]*"(.*?)(?=<div class="result\b|<div class="result__footer|$)',
    re.S,
)
_DD_LINK = re.compile(
    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S
)
_DD_SNIPPET = re.compile(r'class="result__snippet"[^>]*>(.*?)</(?:a|div)>', re.S)


def _ddg_url(href):
    """A DuckDuckGo result address as the one it carries: its links run
    through a /l/ redirect whose uddg parameter is the result."""
    href = html.unescape(href).strip()
    if href.startswith("//"):
        href = "https:" + href
    parts = urllib.parse.urlsplit(href)
    if "duckduckgo.com" in parts.netloc and parts.path.startswith("/l/"):
        uddg = urllib.parse.parse_qs(parts.query).get("uddg", [""])[0]
        if uddg.startswith(("http://", "https://")):
            return uddg
    return href


def _parse_duckduckgo(body, limit):
    candidates = []
    for block in _DD_RESULT.findall(body):
        link = _DD_LINK.search(block)
        if not link:
            continue
        snippet = _DD_SNIPPET.search(block)
        candidates.append(
            (link.group(2), _ddg_url(link.group(1)), snippet.group(1) if snippet else "")
        )
    return _finish(candidates, limit)


def duckduckgo_search(query, limit, deadline=None):
    url = DDG_ENDPOINT + "?q=" + urllib.parse.quote_plus(query.strip())
    body = _fetch(url, deadline=deadline)
    results = _parse_duckduckgo(body, limit)
    if not results and _looks_blocked(body):
        raise SearchError(
            "the search engine returned a block page instead of results"
        )
    return results


# --- Google ----------------------------------------------------------------
# Best effort: the non-JavaScript fallback markup of /url?q= result links.
# Networks and layouts that answer with a consent or JavaScript wall report
# it through engine_status instead of pretending to results.

GOOGLE_ENDPOINT = "https://www.google.com/search"

_GOOGLE_RESULT = re.compile(
    r'<a[^>]+href="/url\?q=([^&"]+)[^>]*>(.*?)(?=<a[^>]+href="/url\?q=|$)', re.S
)
_GOOGLE_TITLE = re.compile(r"<h3[^>]*>(.*?)</h3>", re.S)
_GOOGLE_SNIPPET = re.compile(
    r'<div[^>]*class="[^"]*(?:\bs\b|VwiC3b)[^"]*"[^>]*>(.*?)</div>', re.S
)


def _parse_google(body, limit):
    candidates = []
    for encoded, window in _GOOGLE_RESULT.findall(body):
        title = _GOOGLE_TITLE.search(window)
        if not title:
            continue
        url = urllib.parse.unquote(encoded)
        if "google.com" in urllib.parse.urlsplit(url).netloc:
            continue
        snippet = _GOOGLE_SNIPPET.search(window)
        candidates.append(
            (title.group(1), url, snippet.group(1) if snippet else "")
        )
    return _finish(candidates, limit)


def google_search(query, limit, deadline=None):
    url = (
        GOOGLE_ENDPOINT
        + "?q="
        + urllib.parse.quote_plus(query.strip())
        + "&num=10&hl=en"
    )
    body = _fetch(url, deadline=deadline)
    if "consent.google" in body:
        raise SearchError("the search engine answered with a consent page")
    results = _parse_google(body, limit)
    if not results and _looks_blocked(body):
        raise SearchError("the search engine returned a block page instead of results")
    return results


# --- Baidu -----------------------------------------------------------------

BAIDU_ENDPOINT = "https://www.baidu.com/s"

_BAIDU_RESULT = re.compile(
    r'<h3[^>]*class="[^"]*(?:\bt\b|c-title)[^"]*"[^>]*>\s*'
    r'<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>'
    r'(.*?)(?=<h3[^>]*class="[^"]*(?:\bt\b|c-title)|$)',
    re.S,
)
_BAIDU_SNIPPET = re.compile(
    r'class="[^"]*(?:c-abstract|content-right_[\w-]*)"[^>]*>(.*?)</(?:div|span)>',
    re.S,
)


def _baidu_url(href):
    href = html.unescape(href).strip()
    if href.startswith("//"):
        return "https:" + href
    if href.startswith("/"):
        return "https://www.baidu.com" + href
    return href


def _parse_baidu(body, limit):
    candidates = []
    for href, title, window in _BAIDU_RESULT.findall(body):
        snippet = _BAIDU_SNIPPET.search(window)
        candidates.append(
            (title, _baidu_url(href), snippet.group(1) if snippet else "")
        )
    return _finish(candidates, limit)


def baidu_search(query, limit, deadline=None):
    url = BAIDU_ENDPOINT + "?wd=" + urllib.parse.quote_plus(query.strip())
    body = _fetch(url, deadline=deadline)
    if "安全验证" in body or "wappass" in body:
        raise SearchError("the search engine answered with a verification page")
    results = _parse_baidu(body, limit)
    if not results and _looks_blocked(body):
        raise SearchError("the search engine returned a block page instead of results")
    return results


# --- The registry ----------------------------------------------------------


@dataclass(frozen=True)
class Engine:
    """One search engine: an id a request names, a display name, and its
    search, which returns [{"title", "url", "snippet"}, ...] and raises
    SearchError where it could not run."""

    id: str
    name: str
    search: Callable[[str, int, "float | None"], list]


# The priority order of auto: the engine proven on the networks Splash is
# deployed on first, then the others in the order a user would reach for them.
ENGINES = (
    Engine("bing", "Bing", bing_search),
    Engine("duckduckgo", "DuckDuckGo", duckduckgo_search),
    Engine("google", "Google", google_search),
    Engine("baidu", "Baidu", baidu_search),
)
ENGINE_IDS = tuple(engine.id for engine in ENGINES)
ENGINE_CHOICES = ("auto", *ENGINE_IDS)


def resolve_engines(choice):
    """The engines a search tries, in order: the named one, or all of them
    for auto."""
    if choice in (None, "", "auto"):
        return ENGINES
    engine = next((item for item in ENGINES if item.id == choice), None)
    if engine is None:
        raise ValueError(f"unknown search engine {choice!r}")
    return (engine,)


# --- The built-in tool -----------------------------------------------------

TOOL_DESCRIPTION = (
    "Search the web for current information, news, documentation, prices "
    "or any topic that may be past the model's knowledge or need sources. "
    "Returns ranked results with title, URL and snippet. Use it whenever "
    "the answer depends on live or recent web content, and cite the URLs."
)


def tool_definition():
    """The built-in web_search as a request declares one: strict, so its
    arguments generate to its schema and a call is always readable."""
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": TOOL_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "The search query."}},
                "required": ["query"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }


def _declares_name(tool):
    if not isinstance(tool, dict):
        return False
    function = tool.get("function")
    name = function.get("name") if isinstance(function, dict) else tool.get("name")
    return isinstance(name, str) and name.casefold() == TOOL_NAME


def declares(body):
    """Whether the request declares a web_search tool of its own, at its top
    level or in a message's declaration, however the name is spelled: such a
    tool is the client's to run, and the built-in yields to it (a duplicate
    name would be refused, and the server must not run the client's tool)."""
    tools = body.get("tools")
    if isinstance(tools, list) and any(_declares_name(tool) for tool in tools):
        return True
    messages = body.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            declared = message.get("tools")
            if isinstance(declared, list) and any(
                _declares_name(tool) for tool in declared
            ):
                return True
    return False


def request_enabled(body, default=False):
    """Whether a Chat request runs the built-in search: its own web_search
    boolean over the server's default, and off where no call may be made
    (tool_choice none or a named one) or the request declares the tool name
    itself."""
    sent = body.get("web_search")
    if sent is None:
        enabled = bool(default)
    elif isinstance(sent, bool):
        enabled = sent
    else:
        raise APIError(400, "web_search must be a boolean")
    if not enabled:
        return False
    choice = body.get("tool_choice")
    if choice == "none" or isinstance(choice, dict):
        return False
    return not declares(body)


def request_engine(body, default="auto"):
    """The engine choice of a Chat request: its own web_search_engine over
    the server's, validated against the registry."""
    sent = body.get("web_search_engine")
    if sent is None:
        return default if default in ENGINE_CHOICES else "auto"
    if not isinstance(sent, str) or sent not in ENGINE_CHOICES:
        raise APIError(
            400, "web_search_engine must be one of: " + ", ".join(ENGINE_CHOICES)
        )
    return sent


# --- Engine health ---------------------------------------------------------

_status = {}  # engine id -> (checked_at epoch, available, error message)
_status_lock = threading.Lock()


def _probe(engine):
    checked_at = time.time()
    try:
        engine.search(PROBE_QUERY, 1, time.monotonic() + PROBE_TIMEOUT)
        return engine.id, checked_at, True, None
    except Exception as error:
        return engine.id, checked_at, False, str(error)


def _status_list(status):
    return [
        {
            "id": engine.id,
            "name": engine.name,
            "available": status[engine.id][1],
            "checked_at": status[engine.id][0],
            "error": status[engine.id][2],
        }
        for engine in ENGINES
        if engine.id in status
    ]


def engine_status(refresh=False):
    """The reachability of every engine from this server's network, as
    [{id, name, available, checked_at, error}]: probed in parallel with a
    short timeout when the cache is older than STATUS_TTL seconds (or
    refresh is set), and served from the cache meanwhile. A probe runs the
    engine's own search, so what it reports is what a search would meet."""
    now = time.time()  # the clock checked_at is kept on
    with _status_lock:
        fresh = not refresh and all(
            engine.id in _status and now - _status[engine.id][0] < STATUS_TTL
            for engine in ENGINES
        )
        if fresh:
            return _status_list(_status)
    probed = {}
    with ThreadPoolExecutor(max_workers=len(ENGINES)) as pool:
        futures = [pool.submit(_probe, engine) for engine in ENGINES]
        for future in futures:
            engine_id, _checked_at, available, error = future.result()
            # One clock for the whole sweep, so entries age together.
            probed[engine_id] = (time.time(), available, error)
    with _status_lock:
        _status.update(probed)
        return _status_list(_status)


# --- The search a tool call runs -------------------------------------------


def _format_results(query, results):
    if not results:
        return f"No results for {query!r}."
    lines = []
    for number, result in enumerate(results, 1):
        lines.append(f"{number}. {result['title']}\n   {result['url']}")
        if result["snippet"]:
            lines.append(f"   {result['snippet']}")
    return "\n".join(lines)


def run_search(query, engines, deadline=None, on_event=None):
    """One search as the tool message's content the model reads, trying
    `engines` in order: the first that answers wins; every failure is
    reported through on_event and collected into the content the model sees.
    An engine's failure never raises here -- an expired request deadline
    does, as it should end the request."""
    failures = []
    for engine in engines:
        try:
            results = engine.search(query, RESULTS_PER_QUERY, deadline)
        except SearchError as error:
            failures.append(f"{engine.name}: {error}")
            if on_event is not None:
                on_event(
                    {"phase": "failed", "engine": engine.id, "error": str(error)}
                )
            continue
        if on_event is not None:
            on_event(
                {
                    "phase": "results",
                    "engine": engine.id,
                    "query": query,
                    "results": results,
                }
            )
        return _format_results(query, results), engine.id
    detail = "; ".join(failures) or "no search engine was offered"
    return f"web search failed: {detail}", None


# --- The round loop --------------------------------------------------------


def parse_query(call):
    """The query a web_search call carries, or None where its arguments do
    not. A strict tool's grammar makes that near-impossible, and a call
    without a query must not search."""
    try:
        arguments = json.loads(call["function"]["arguments"])
    except (ValueError, TypeError, KeyError):
        return None
    if not isinstance(arguments, dict):
        return None
    query = arguments.get("query")
    return query.strip() if isinstance(query, str) and query.strip() else None


def assistant_turn(collected):
    """The model's tool-calling turn as the conversation carries it back.
    Its reasoning is left out: the model does not re-read its own reasoning,
    as OpenAI's hosted tools do not either."""
    return {
        "role": "assistant",
        "content": collected.content or "",
        "tool_calls": collected.tool_calls,
    }


def tool_turn(call, content):
    return {"role": "tool", "tool_call_id": call["id"], "content": content}


def limit_turn(call):
    return tool_turn(call, LIMIT_MESSAGE)


def builtin_calls(collected, job):
    """The calls of a round that name the built-in tool, however the model
    spelled its name: the request's policy resolves a call's name to its
    declaration."""
    policy = job.tool_policy
    if policy is None:
        return []
    return [
        call
        for call in collected.tool_calls
        if isinstance(call, dict)
        and isinstance(call.get("function"), dict)
        and isinstance(call["function"].get("name"), str)
        and policy.declared_name(call["function"]["name"]) == TOOL_NAME
    ]


def run_rounds(exchange, body, *, deadline, flags, job, engines, collect, on_search=None):
    """The generation-to-search loop of one Chat request: generate, run the
    built-in tool's searches, append the turns and generate again, until the
    model answers, a round mixes in a client tool, or MAX_ROUNDS searches are
    spent -- then one forced answer round, tool_choice none, so the client
    always gets an answer.

    `collect(job, *, first)` gathers one round (the dialect's callbacks);
    `on_search` receives the loop's status payloads for its stream. The body
    is replaced, never mutated, so a round's prepare sees a fresh dict and
    the built-in tool re-joins every round's prompt -- its head stays the
    round before's, which the prefix cache keeps. Every round after the
    first re-enters the preparation slot between rounds (prepare is
    re-entrant when sequential) and re-submits under the request's deadline;
    a failure cancels the current job, which is idempotent on a finished
    one. Later rounds' retained input is not charged to the request body
    reservation (KB-scale; the first round's stays held by the caller).

    Returns the last round's (Collected, Job); the first job keeps the
    response's id and creation time."""
    collected = collect(job, first=True)
    latency = job.latency
    searches = 0
    rounds = 0
    while collected.called and rounds < MAX_ROUNDS + 1:
        rounds += 1
        calls = builtin_calls(collected, job)
        if not calls:
            break
        if len(calls) != len(collected.tool_calls):
            # A client tool joined the round: its results are the client's
            # to produce, so the round goes back to it unrun, the built-in
            # call included.
            break
        if searches >= MAX_ROUNDS:
            body = {
                **body,
                "messages": [
                    *body["messages"],
                    assistant_turn(collected),
                    *(limit_turn(call) for call in calls),
                ],
                "tool_choice": "none",
            }
        else:
            if exchange.client_disconnected():
                raise ConnectionResetError("client disconnected")
            remaining_request_time(deadline)
            turns = []
            for call in calls:
                if searches >= MAX_ROUNDS:
                    # The cap counts calls, not rounds: one past it is told
                    # to answer from the results it has, not searched.
                    turns.append(limit_turn(call))
                    continue
                query = parse_query(call)
                if query is None:
                    turns.append(tool_turn(call, INVALID_ARGUMENTS_MESSAGE))
                    continue
                if on_search is not None:
                    on_search(
                        {
                            "phase": "searching",
                            "query": query,
                            "round": searches + 1,
                            "max_rounds": MAX_ROUNDS,
                            "engines": [engine.id for engine in engines],
                        }
                    )
                content, _engine = run_search(query, engines, deadline, on_search)
                turns.append(tool_turn(call, content))
                searches += 1
            body = {
                **body,
                "messages": [*body["messages"], assistant_turn(collected), *turns],
            }
        try:
            job = exchange.app.prepare(body, deadline=deadline, flags=flags)
            job.latency = latency
            exchange.submit(job)
            collected = collect(job, first=False)
        except BaseException:
            try:
                exchange.app.backend.cancel(job)
            except Exception:
                pass
            raise
    return collected, job
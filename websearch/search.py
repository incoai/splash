#!/usr/bin/env python3
"""Keyless web search for a local Splash deployment.

Splash runs the model but no tool itself, and the hosted web search of
OpenAI/Anthropic/Codex needs a search service on the provider's servers,
which a local deployment does not have. This module supplies the missing
piece: web search backed by Bing's public results page -- no API key, no
account, standard library only -- so any client that can call a function
(MCP, or your own code) can search the web for the served model.

Usage as a script:
    python3 search.py "your query" [limit] [market]

Prints {"query": ..., "results": [{"title", "url", "snippet"}, ...]}.

Backend notes for this machine's network (verified 2026-12-08):
  * cn.bing.com works once a cookie jar is warmed on its homepage; a cold
    jar is answered with a redirect loop. The first URL variant that
    returns results is remembered and tried first.
  * ensearch=1 is deliberately NOT used: it answers 200 with unrelated
    results. DuckDuckGo (html/lite/api) and Google refuse or drop requests
    here, so neither is a backend. Change ENDPOINT or add a backend if
    your network changes.
"""

import base64
import html
import http.cookiejar
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
ENDPOINT = "https://cn.bing.com"
HOMEPAGE = ENDPOINT + "/"
TIMEOUT = 12
RETRIES = 1  # extra attempts on a network failure, not on a refusal
CACHE_TTL = 300  # seconds an identical search is reused from memory
CACHE_MAX = 256

_RESULT_BLOCK = re.compile(r'<li class="b_algo\b.*?</li>', re.S)
_RESULT_LINK = re.compile(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_SNIPPET = re.compile(r"<p[^>]*>(.*?)</p>", re.S)
_STRIP = re.compile(r"<[^>]+>")

_cache = {}
_lock = threading.RLock()
_opener = None
_variant = None  # the URL suffix that last returned results, tried first


class SearchError(RuntimeError):
    """A search that could not be completed; the message is for the model."""


def _clean(fragment):
    """HTML fragments as plain text: no tags, no entities, no runs of space."""
    return re.sub(r"\s+", " ", html.unescape(_STRIP.sub(" ", fragment))).strip()


def _get_opener():
    """A cookie-aware opener, warmed once on the homepage.

    Bing answers search requests from a cold jar with a redirect loop, but
    the redirect chain hands out the cookies the searches need, so a failed
    warm-up read still leaves a usable jar behind.
    """
    global _opener
    with _lock:
        if _opener is None:
            jar = http.cookiejar.CookieJar()
            opener = urllib.request.build_opener(
                urllib.request.HTTPCookieProcessor(jar)
            )
            opener.addheaders = [
                ("User-Agent", USER_AGENT),
                ("Accept", "text/html,application/xhtml+xml"),
                ("Accept-Language", "en-US,en;q=0.9"),
            ]
            try:
                opener.open(HOMEPAGE, timeout=TIMEOUT).read(2048)
            except Exception:
                pass
            _opener = opener
        return _opener


def _reset_opener():
    global _opener
    with _lock:
        _opener = None


def _request(url):
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    opener = _get_opener()
    last = None
    for attempt in range(RETRIES + 1):
        try:
            with opener.open(request, timeout=TIMEOUT) as response:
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
            time.sleep(1.0)
    raise SearchError(f"could not reach the search engine: {last}")


def _real_url(url):
    """A Bing /ck/a redirect as the address it carries, for citing and
    fetching; anything else unchanged."""
    if "bing.com/ck/a" not in url:
        return url
    token = (urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("u") or [""])[0]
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


def _parse(body, limit):
    """The ranked results of a Bing results page, at most limit of them."""
    results, seen = [], set()
    for block in _RESULT_BLOCK.findall(body):
        link = _RESULT_LINK.search(block)
        if not link:
            continue
        url = _real_url(html.unescape(link.group(1)).strip())
        title = _clean(link.group(2))
        if not url.startswith(("http://", "https://")) or url in seen or not title:
            continue
        snippet = _SNIPPET.search(block)
        seen.add(url)
        results.append(
            {
                "title": title,
                "url": url,
                "snippet": _clean(snippet.group(1))[:400] if snippet else "",
            }
        )
        if len(results) >= limit:
            break
    return results


def _variant_suffixes(market):
    """The URL suffixes to try, the promising ones first.

    The localised page (no suffix) is the default; ensearch=1 is absent on
    purpose -- it answers 200 with unrelated results.
    """
    suffixes = []
    if market:
        suffixes.append(
            f"&mkt={urllib.parse.quote(market)}"
            f"&setlang={urllib.parse.quote(market.split('-')[0])}"
        )
    with _lock:
        if _variant:
            suffixes.append(_variant)
    for candidate in ("", "&mkt=en-US&setlang=en-US"):
        if candidate not in suffixes:
            suffixes.append(candidate)
    return suffixes


def _remember_variant(suffix):
    global _variant
    with _lock:
        _variant = suffix


def search(query, limit=8, market=None):
    """Search the web; returns [{"title", "url", "snippet"}, ...].

    limit is clamped to 1..10. market is a Bing market such as "en-US", or
    None for the engine's localised results. An identical search within
    CACHE_TTL seconds is served from memory, so the engine is queried once.
    """
    if not isinstance(query, str) or not query.strip():
        raise SearchError("the search query is empty")
    query = query.strip()
    limit = max(1, min(int(limit), 10))
    key = (query, limit, market or "")
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_TTL:
            return hit[1]
        if len(_cache) >= CACHE_MAX:
            stale = sorted(_cache, key=lambda k: _cache[k][0])[: len(_cache) - CACHE_MAX + 1]
            for old in stale:
                del _cache[old]
    base = ENDPOINT + "/search?q=" + urllib.parse.quote_plus(query) + f"&count={limit}"
    last_error = None
    for suffix in _variant_suffixes(market):
        try:
            body = _request(base + suffix)
        except SearchError as error:
            last_error = error
            continue
        results = _parse(body, limit)
        if results:
            _remember_variant(suffix)
            with _lock:
                _cache[key] = (now, results)
            return results
        if len(body) < 3000 or "captcha" in body.lower():
            last_error = SearchError(
                "the search engine returned a block or captcha page instead of results"
            )
            continue
        # A full results page with nothing in it: the query truly has none.
        with _lock:
            _cache[key] = (now, [])
        return []
    _reset_opener()  # the next call warms a fresh cookie jar
    raise last_error or SearchError("the search returned no results")


def _main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    if len(argv) < 2:
        print('usage: python3 search.py "your query" [limit] [market]', file=sys.stderr)
        return 2
    limit = int(argv[2]) if len(argv) > 2 else 8
    market = argv[3] if len(argv) > 3 and argv[3] else None
    try:
        results = search(argv[1], limit, market)
    except (SearchError, ValueError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 1
    print(
        json.dumps({"query": argv[1], "results": results}, ensure_ascii=False, indent=2)
    )
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
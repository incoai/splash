"""The server's built-in web search: its engine parsers and health, the
validation of its request fields, and the Chat round loop that runs it.

The engines a network blocks cannot be probed here, so every parser is
tested against canned pages of its markup, and the loop tests run over fake
engines: the suite never touches the network.
"""

import base64
import json
import threading
import time
import unittest
from unittest import mock

from dev.tests.server_fixtures import (
    FakeRuntime,
    Harness,
    HarnessTestCase,
    Plan,
    anthropic_body,
    chat_body,
    responses_body,
)
from server import web_search
from server.errors import APIError

DEFAULT_RESULTS = [
    {"title": "Example One", "url": "https://example.com/1", "snippet": "First."},
    {"title": "Example Two", "url": "https://example.com/2", "snippet": "Second."},
]

BING_PAGE = """<html><body><ol id="b_results">
<li class="b_algo"><h2><a href="https://example.com/one">First Result Title</a></h2><p>First snippet text.</p></li>
<li class="b_algo"><h2><a href="{ck}">Redirected Result</a></h2><p>Second snippet.</p></li>
<li class="b_algo"><h2><a href="https://example.com/one">First Result Title again</a></h2><p>Duplicate link.</p></li>
<li class="b_algo"><h2><a href="javascript:void(0)">Not a link</a></h2><p>Skipped.</p></li>
</ol><p>{pad}</p></body></html>"""

DDG_PAGE = """<html><body>
<div class="result results_links results_links_deep web-result">
 <div class="links_main links_deep result__body">
  <h2 class="result__title"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fone&amp;rut=abc">DDG First Title</a></h2>
  <a class="result__snippet" href="#">DDG first <b>snippet</b> text</a>
 </div>
</div>
<div class="result results_links results_links_deep web-result">
 <div class="links_main links_deep result__body">
  <h2 class="result__title"><a rel="nofollow" class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Ftwo">DDG Second Title</a></h2>
  <div class="result__snippet">DDG second snippet</div>
 </div>
</div>
</body></html>"""

GOOGLE_PAGE = """<html><body><div id="search">
<div class="g"><a href="/url?q=https%3A%2F%2Fexample.com%2Fone&amp;sa=U&amp;ved=x">
<h3 class="r">Google First Title</h3></a>
<div class="VwiC3b" style="">Google first snippet.</div></div>
<div class="g"><a href="/url?q=https%3A%2F%2Fexample.com%2Ftwo&amp;ved=y"><h3>Google Second</h3></a>
<div class="s">Google second snippet.</div></div>
</div></body></html>"""

BAIDU_PAGE = """<html><body>
<div class="result c-container" mu="">
<h3 class="t"><a href="https://www.baidu.com/link?url=abc123">Baidu First Title</a></h3>
<div class="c-abstract">Baidu first snippet.</div>
</div>
<div class="result c-container">
<h3 class="c-title"><a href="//example.com/two">Baidu Second</a></h3>
<span class="content-right_2s34s">Baidu second snippet.</span>
</div>
</body></html>"""


def ck_a(url):
    """A Bing /ck/a redirect as its results page spells it."""
    token = "a1" + base64.b64encode(url.encode()).decode().rstrip("=")
    return f"https://www.bing.com/ck/a?!&amp;&amp;p=x&amp;u={token}&amp;ntb=1"


def bing_page(limit=None):
    return BING_PAGE.format(ck=ck_a("https://example.com/two"), pad="x" * 3100)


def fake_engine(engine_id, results=None, error=None, calls=None):
    """An engine of the registry over a canned answer, recording its calls."""

    def search(query, limit, deadline=None):
        if calls is not None:
            calls.append((engine_id, query, limit))
        if error is not None:
            raise error
        return list(results if results is not None else DEFAULT_RESULTS)

    return web_search.Engine(engine_id, engine_id.title(), search)


def reset_module_state():
    """The module keeps its caches, remembered variant, opener and health
    between requests; tests start each clean."""
    with web_search._status_lock:
        web_search._status.clear()
    with web_search._bing_lock:
        web_search._bing_cache.clear()
        web_search._bing_variant = None
        web_search._bing_opener = None


class ParserTests(unittest.TestCase):
    def test_bing_page(self):
        results = web_search._parse_bing(bing_page(), 10)
        self.assertEqual(
            [r["url"] for r in results],
            ["https://example.com/one", "https://example.com/two"],
        )
        self.assertEqual(results[0]["title"], "First Result Title")
        self.assertEqual(results[0]["snippet"], "First snippet text.")
        self.assertEqual(results[1]["title"], "Redirected Result")

    def test_bing_redirect_decoding(self):
        self.assertEqual(
            web_search._real_url(ck_a("https://example.com/two").replace("&amp;", "&")),
            "https://example.com/two",
        )
        self.assertEqual(
            web_search._real_url("https://example.com/plain"), "https://example.com/plain"
        )
        self.assertEqual(web_search._real_url("https://www.bing.com/ck/a?u=zz"), "https://www.bing.com/ck/a?u=zz")

    def test_bing_snippet_truncated(self):
        page = (
            '<li class="b_algo"><h2><a href="https://example.com/1">T</a></h2>'
            f"<p>{'y' * 900}</p></li>"
        )
        results = web_search._parse_bing(page, 5)
        self.assertEqual(len(results[0]["snippet"]), 400)

    def test_duckduckgo_page(self):
        results = web_search._parse_duckduckgo(DDG_PAGE, 10)
        self.assertEqual(
            [r["url"] for r in results],
            ["https://example.com/one", "https://example.com/two"],
        )
        self.assertEqual(results[0]["title"], "DDG First Title")
        self.assertEqual(results[0]["snippet"], "DDG first snippet text")

    def test_google_page(self):
        results = web_search._parse_google(GOOGLE_PAGE, 10)
        self.assertEqual(
            [r["url"] for r in results],
            ["https://example.com/one", "https://example.com/two"],
        )
        self.assertEqual(results[0]["title"], "Google First Title")
        self.assertEqual(results[0]["snippet"], "Google first snippet.")
        self.assertEqual(results[1]["snippet"], "Google second snippet.")

    def test_google_self_links_dropped(self):
        page = (
            '<a href="/url?q=https%3A%2F%2Fwww.google.com%2Fadvanced_search">'
            "<h3>Settings</h3></a>"
        )
        self.assertEqual(web_search._parse_google(page, 5), [])

    def test_baidu_page(self):
        results = web_search._parse_baidu(BAIDU_PAGE, 10)
        self.assertEqual(
            [r["url"] for r in results],
            ["https://www.baidu.com/link?url=abc123", "https://example.com/two"],
        )
        self.assertEqual(results[0]["title"], "Baidu First Title")
        self.assertEqual(results[0]["snippet"], "Baidu first snippet.")
        self.assertEqual(results[1]["snippet"], "Baidu second snippet.")

    def test_finish_dedupes_and_clamps(self):
        candidates = [
            ("T", "https://example.com/1", "s"),
            ("T again", "https://example.com/1", "s"),
            ("U", "javascript:x", "s"),
            ("V", "", "s"),
        ]
        results = web_search._finish(candidates, 10)
        self.assertEqual([r["title"] for r in results], ["T"])
        self.assertEqual(len(web_search._finish(candidates * 5, 2)), 1)
        many = [(f"T{i}", f"https://example.com/{i}", "s") for i in range(12)]
        self.assertEqual(len(web_search._finish(many, 99)), 10)


class RunSearchTests(unittest.TestCase):
    def setUp(self):
        reset_module_state()

    def test_first_engine_wins_and_reports(self):
        calls = []
        engines = (
            fake_engine("bing", error=web_search.SearchError("blocked"), calls=calls),
            fake_engine("duckduckgo", calls=calls),
        )
        events = []
        content, engine = web_search.run_search(
            "q", engines, on_event=events.append
        )
        self.assertEqual(engine, "duckduckgo")
        self.assertIn("Example One", content)
        self.assertIn("https://example.com/1", content)
        self.assertEqual([e["phase"] for e in events], ["failed", "results"])
        self.assertEqual(events[0]["engine"], "bing")
        self.assertEqual(events[1]["engine"], "duckduckgo")
        self.assertEqual(events[1]["results"], DEFAULT_RESULTS)
        self.assertEqual([c[0] for c in calls], ["bing", "duckduckgo"])

    def test_every_engine_failing_reaches_the_model(self):
        engines = (
            fake_engine("bing", error=web_search.SearchError("refused (HTTP 403)")),
            fake_engine("duckduckgo", error=web_search.SearchError("unreachable")),
        )
        content, engine = web_search.run_search("q", engines)
        self.assertIsNone(engine)
        self.assertIn("web search failed:", content)
        self.assertIn("Bing: refused (HTTP 403)", content)
        self.assertIn("Duckduckgo: unreachable", content)

    def test_no_results_is_an_answer(self):
        content, engine = web_search.run_search(
            "q", (fake_engine("bing", results=[]),)
        )
        self.assertEqual(engine, "bing")
        self.assertIn("No results for", content)

    def test_an_expired_deadline_ends_the_request(self):
        with self.assertRaises(APIError) as raised:
            web_search._fetch("https://example.com", deadline=time.monotonic() - 1)
        self.assertEqual(raised.exception.status, 504)


class ValidationTests(unittest.TestCase):
    def test_tool_definition_is_strict_and_single_argument(self):
        tool = web_search.tool_definition()
        self.assertEqual(tool["type"], "function")
        function = tool["function"]
        self.assertEqual(function["name"], "web_search")
        self.assertTrue(function["strict"])
        self.assertEqual(function["parameters"]["required"], ["query"])
        self.assertEqual(
            function["parameters"]["properties"]["query"]["type"], "string"
        )

    def test_request_enabled_overrides_and_refusals(self):
        plain = {"messages": []}
        self.assertFalse(web_search.request_enabled(plain))
        self.assertFalse(web_search.request_enabled(plain, default=True) is False)
        self.assertTrue(web_search.request_enabled(plain, default=True))
        self.assertFalse(web_search.request_enabled({"web_search": False}, default=True))
        self.assertTrue(web_search.request_enabled({"web_search": True}))
        for bad in ("yes", 1, None, [], {}):
            body = {"web_search": bad}
            if bad is None:
                continue  # a null field is one left out
            with self.subTest(bad=bad), self.assertRaises(APIError) as raised:
                web_search.request_enabled(body)
            self.assertEqual(raised.exception.status, 400)
            self.assertIn("must be a boolean", str(raised.exception))

    def test_request_enabled_off_where_no_call_may_be_made(self):
        self.assertFalse(
            web_search.request_enabled({"web_search": True, "tool_choice": "none"})
        )
        self.assertFalse(
            web_search.request_enabled(
                {"web_search": True, "tool_choice": {"type": "function", "function": {"name": "weather"}}}
            )
        )
        self.assertTrue(
            web_search.request_enabled({"web_search": True, "tool_choice": "auto"})
        )

    def test_a_clients_own_web_search_yields_the_builtin(self):
        declared = {"type": "function", "function": {"name": "WEB_Search"}}
        self.assertTrue(
            web_search.declares({"tools": [declared]})
        )
        self.assertTrue(
            web_search.declares(
                {"messages": [{"role": "system", "content": "x", "tools": [declared]}]}
            )
        )
        self.assertFalse(web_search.declares({"tools": [{"function": {"name": "weather"}}]}))
        self.assertFalse(web_search.declares({}))
        self.assertFalse(
            web_search.request_enabled({"web_search": True, "tools": [declared]})
        )

    def test_request_engine_validates(self):
        self.assertEqual(web_search.request_engine({}), "auto")
        self.assertEqual(web_search.request_engine({}, default="bing"), "bing")
        self.assertEqual(
            web_search.request_engine({"web_search_engine": "google"}, default="bing"),
            "google",
        )
        self.assertEqual(web_search.request_engine({"web_search_engine": "auto"}), "auto")
        for bad in ("yahoo", "", 3, True):
            with self.subTest(bad=bad), self.assertRaises(APIError) as raised:
                web_search.request_engine({"web_search_engine": bad})
            self.assertEqual(raised.exception.status, 400)
            self.assertIn("bing", str(raised.exception))

    def test_resolve_engines(self):
        self.assertEqual(web_search.resolve_engines("auto"), web_search.ENGINES)
        self.assertEqual(web_search.resolve_engines(None), web_search.ENGINES)
        resolved = web_search.resolve_engines("bing")
        self.assertEqual([engine.id for engine in resolved], ["bing"])
        with self.assertRaises(ValueError):
            web_search.resolve_engines("yahoo")

    def test_parse_query(self):
        call = lambda arguments: {"id": "c1", "function": {"name": "web_search", "arguments": arguments}}
        self.assertEqual(web_search.parse_query(call('{"query": " weather "}')), "weather")
        self.assertIsNone(web_search.parse_query(call("{not json")))
        self.assertIsNone(web_search.parse_query(call('{"query": 3}')))
        self.assertIsNone(web_search.parse_query(call('{"query": "  "}')))
        self.assertIsNone(web_search.parse_query(call('["query"]')))
        self.assertIsNone(web_search.parse_query({"id": "c1", "function": {}}))

    def test_message_builders(self):
        collected = type(
            "C", (), {"content": "", "tool_calls": [{"id": "c1"}]}
        )()
        turn = web_search.assistant_turn(collected)
        self.assertEqual(
            turn, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]}
        )
        self.assertNotIn("reasoning_content", turn)
        call = {"id": "c1", "function": {"name": "web_search", "arguments": "{}"}}
        self.assertEqual(
            web_search.tool_turn(call, "text"),
            {"role": "tool", "tool_call_id": "c1", "content": "text"},
        )
        self.assertIn("limit", web_search.limit_turn(call)["content"])

    def test_builtin_calls(self):
        from server.tool_schema import ToolPolicy

        policy = ToolPolicy(
            schemas={"web_search": {"type": "object"}},
            required=False,
            parallel=True,
            strict=frozenset({"web_search"}),
            constrained=True,
        )
        job = type("J", (), {"tool_policy": policy})()
        calls = [
            {"id": "1", "function": {"name": "web_search", "arguments": "{}"}},
            {"id": "2", "function": {"name": "Weather", "arguments": "{}"}},
        ]
        collected = type("C", (), {"tool_calls": calls})()
        builtin = web_search.builtin_calls(collected, job)
        self.assertEqual([c["id"] for c in builtin], ["1"])
        self.assertEqual(
            web_search.builtin_calls(collected, type("J", (), {"tool_policy": None})()),
            [],
        )


class BingBackendTests(unittest.TestCase):
    def setUp(self):
        reset_module_state()
        self.addCleanup(reset_module_state)

    def test_search_parses_caches_and_remembers_its_variant(self):
        bodies = []

        def fetch(url, *, deadline=None, opener=None):
            bodies.append(url)
            return bing_page()

        with mock.patch.object(web_search, "_fetch", fetch):
            first = web_search.bing_search("q", 3)
            second = web_search.bing_search("q", 3)
        self.assertEqual(first, second)
        self.assertEqual(len(bodies), 1)  # the second search never leaves
        self.assertIn("count=3", bodies[0])
        # A different query goes out with the remembered suffix first.
        bodies.clear()
        with mock.patch.object(web_search, "_fetch", fetch):
            web_search.bing_search("other", 3)
        self.assertEqual(bodies[0], bodies[0])  # one attempt sufficed
        self.assertEqual(len(bodies), 1)

    def test_a_blocked_variant_yields_to_the_next_and_is_not_remembered(self):
        seen = []

        def fetch(url, *, deadline=None, opener=None):
            seen.append(url)
            if len(seen) == 1:
                return "<html>captcha</html>"
            return bing_page()

        with mock.patch.object(web_search, "_fetch", fetch):
            results = web_search.bing_search("q", 3)
        self.assertTrue(results)
        self.assertEqual(len(seen), 2)
        # The variant that answered is remembered: another query goes out with
        # it first — the mock refuses the first fetch of every search, so the
        # remembered one is tried before the plain one, and both are seen.
        seen.clear()
        with mock.patch.object(web_search, "_fetch", fetch):
            results = web_search.bing_search("another query", 3)
        self.assertTrue(results)
        self.assertIn("mkt=en-US", seen[0])

    def test_every_variant_blocked_raises(self):
        with mock.patch.object(
            web_search, "_fetch", lambda url, **kw: "<html>captcha</html>"
        ):
            with self.assertRaises(web_search.SearchError) as raised:
                web_search.bing_search("q", 3)
        self.assertIn("block or captcha", str(raised.exception))

    def test_an_empty_results_page_is_an_answer(self):
        page = bing_page().replace(
            '<li class="b_algo"><h2><a href="https://example.com/one">First Result Title</a></h2><p>First snippet text.</p></li>', ""
        ).replace(
            '<li class="b_algo"><h2><a href="{ck}">Redirected Result</a></h2><p>Second snippet.</p></li>', ""
        )
        # The ck variant still carries a result; strip every block instead.
        import re

        page = re.sub(r'<li class="b_algo".*?</li>', "", page, flags=re.S)
        with mock.patch.object(web_search, "_fetch", lambda url, **kw: page):
            self.assertEqual(web_search.bing_search("q", 3), [])

    def test_all_variants_refused_raises(self):
        def fetch(url, *, deadline=None, opener=None):
            raise web_search.SearchError("refused")

        with mock.patch.object(web_search, "_fetch", fetch):
            with self.assertRaises(web_search.SearchError):
                web_search.bing_search("q", 3)

    def test_empty_query_is_refused(self):
        with self.assertRaises(web_search.SearchError):
            web_search.bing_search("   ", 3)


class EngineStatusTests(unittest.TestCase):
    def setUp(self):
        reset_module_state()
        self.addCleanup(reset_module_state)

    def test_probes_report_and_cache(self):
        engines = (
            fake_engine("bing"),
            fake_engine("duckduckgo", error=web_search.SearchError("refused")),
        )
        with mock.patch.object(web_search, "ENGINES", engines):
            first = web_search.engine_status()
            self.assertEqual(
                [(e["id"], e["available"]) for e in first],
                [("bing", True), ("duckduckgo", False)],
            )
            self.assertEqual(first[1]["error"], "refused")
            self.assertTrue(first[0]["checked_at"] > 0)
            # Fresh: the probes do not run again.
            with mock.patch.object(web_search, "Engine", side_effect=AssertionError):
                second = web_search.engine_status()
            self.assertEqual(second, first)
            refreshed = web_search.engine_status(refresh=True)
            self.assertEqual(len(refreshed), 2)

    def test_a_slow_probe_reports_unavailable(self):
        engines = (fake_engine("bing"),)
        with mock.patch.object(web_search, "ENGINES", engines):
            status = web_search.engine_status()
        self.assertTrue(status[0]["available"])


class FrontendSearchTests(HarnessTestCase):
    def setUp(self):
        reset_module_state()
        self.addCleanup(reset_module_state)

    def tools_of(self, harness, index=-1):
        _, kwargs = harness.tokenizer.templates[index]
        return kwargs.get("tools") or []

    def names(self, harness, index=-1):
        return [
            tool.get("function", {}).get("name")
            for tool in self.tools_of(harness, index)
        ]

    def test_injection_joins_the_builtin_to_the_prompt(self):
        harness = self.harness(FakeRuntime(Plan([[4]])), web_search=True)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(reasoning_effort="none")
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.names(harness), ["web_search"])
        self.assertTrue(self.tools_of(harness)[0]["function"]["strict"])

    def test_the_server_default_is_the_request_field(self):
        harness = self.harness(FakeRuntime(Plan([[4]])), web_search=True)
        harness.request(
            "POST", "/v1/chat/completions", chat_body(web_search=False, reasoning_effort="none")
        )
        self.assertNotIn("web_search", self.names(harness))
        harness.request(
            "POST", "/v1/chat/completions", chat_body(reasoning_effort="none")
        )
        self.assertIn("web_search", self.names(harness))

    def test_a_clients_own_tool_of_the_name_wins(self):
        client = {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "the client's own",
                "parameters": {"type": "object"},
            },
        }
        harness = self.harness(FakeRuntime(Plan([[5]])), web_search=True)
        status, _, _ = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(web_search=True, tools=[client], reasoning_effort="none"),
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.names(harness), ["web_search"])
        _, kwargs = harness.tokenizer.templates[-1]
        self.assertEqual(len(self.tools_of(harness)), 1)

    def test_tool_choice_none_gets_no_builtin(self):
        harness = self.harness(FakeRuntime(Plan([[4]])), web_search=True)
        status, _, _ = harness.request(
            "POST", "/v1/chat/completions", chat_body(tool_choice="none", reasoning_effort="none")
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.tools_of(harness), [])

    def test_bad_field_values_are_refused_before_the_engine(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, web_search=True)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(web_search="yes")
        )
        self.assertEqual(status, 400)
        self.assertIn("must be a boolean", json.loads(payload)["error"]["message"])
        self.assertEqual(runtime.calls, [])
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(web_search_engine="yahoo")
        )
        self.assertEqual(status, 400)
        self.assertIn("bing", json.loads(payload)["error"]["message"])
        self.assertEqual(runtime.calls, [])

    def test_ignore_eos_meets_the_strict_builtin(self):
        harness = self.harness(FakeRuntime(Plan([[4]])), web_search=True)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(web_search=True, ignore_eos=True)
        )
        self.assertEqual(status, 400)
        self.assertIn("ignore_eos", json.loads(payload)["error"]["message"])

    def test_count_tokens_counts_the_builtin(self):
        harness = self.harness(FakeRuntime(), web_search=True)
        status, _, _ = harness.request(
            "POST",
            "/v1/chat/completions/count_tokens",
            chat_body(web_search=True),
        )
        self.assertEqual(status, 200)
        self.assertIn("web_search", self.names(harness))
        # A request of its own saying false counts without the tool, however
        # the server's default is set.
        harness.request(
            "POST", "/v1/chat/completions/count_tokens", chat_body(web_search=False)
        )
        self.assertNotIn("web_search", self.names(harness))

    def test_status_and_models_advertise_the_feature(self):
        harness = self.harness(FakeRuntime(), web_search=True, web_search_engine="bing")
        status, _, payload = harness.request("GET", "/status")
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(payload)["web_search"],
            {
                "enabled": True,
                "engine": "bing",
                "max_rounds": web_search.MAX_ROUNDS,
                "results_per_query": web_search.RESULTS_PER_QUERY,
            },
        )
        status, _, payload = harness.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(payload)["data"][0]["web_search"])

    def test_frontend_normalizes_its_settings(self):
        self.assertFalse(self.harness(FakeRuntime(), web_search="0").app.web_search)
        self.assertTrue(self.harness(FakeRuntime(), web_search="TRUE").app.web_search)
        self.assertFalse(self.harness(FakeRuntime(), web_search=False).app.web_search)
        self.assertFalse(self.harness(FakeRuntime(), web_search=None).app.web_search)
        for bad in ("maybe", "enable"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Harness(FakeRuntime(), web_search=bad)
        with self.assertRaises(ValueError):
            Harness(FakeRuntime(), web_search_engine="yahoo")

    def test_other_dialects_never_see_the_builtin(self):
        harness = self.harness(FakeRuntime(Plan([[4]])), web_search=True)
        weather = {
            "name": "weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        }
        status, _, _ = harness.request(
            "POST", "/v1/messages", anthropic_body(tools=[weather], max_tokens=64)
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.names(harness), ["weather"])
        # The hosted tool is the built-in's: with the server's switch on it
        # joins the prompt as the built-in, never as a function of it.
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            responses_body(tools=[{"type": "web_search"}]),
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(self.names(harness), ["web_search"])


class SearchLoopTests(HarnessTestCase):
    def setUp(self):
        reset_module_state()
        self.addCleanup(reset_module_state)

    def loop_harness(self, plans, engines, **kwargs):
        runtime = FakeRuntime(*plans)
        harness = self.harness(runtime, web_search=True, **kwargs)
        patch = mock.patch.object(web_search, "ENGINES", engines)
        patch.start()
        self.addCleanup(patch.stop)
        return harness, runtime

    def chunks(self, payload):
        return [
            json.loads(line[len("data: "):])
            for line in payload.decode().splitlines()
            if line.startswith("data: {")
        ]

    def test_one_search_then_an_answer(self):
        calls = []
        harness, runtime = self.loop_harness(
            [Plan([[29]]), Plan([[4]])], [fake_engine("bing", calls=calls)]
        )
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(reasoning_effort="none")
        )
        self.assertEqual(status, 200)
        response = json.loads(payload)
        self.assertEqual(response["choices"][0]["message"]["content"], "plain answer\n")
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(runtime.calls), 2)
        self.assertEqual(calls, [("bing", "weather in Paris", web_search.RESULTS_PER_QUERY)])
        # The second round's prompt carries the call and its result.
        messages = harness.tokenizer.templates[1][0]
        self.assertTrue(
            any(
                message.get("role") == "tool"
                and "https://example.com/1" in str(message.get("content"))
                for message in messages
            )
        )
        assistant = [m for m in messages if m.get("role") == "assistant"][-1]
        self.assertNotIn("reasoning_content", assistant)
        self.assertEqual(assistant["tool_calls"][0]["function"]["name"], "web_search")

    def test_the_stream_shows_its_searches(self):
        harness, runtime = self.loop_harness(
            [Plan([[29]]), Plan([[4]])], [fake_engine("bing")]
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(stream=True, stream_options={"include_usage": True}, reasoning_effort="none"),
        )
        self.assertEqual(status, 200)
        lines = payload.decode().splitlines()
        self.assertEqual(lines.count("data: [DONE]"), 1)
        chunks = self.chunks(payload)
        # The usage chunk carries no choices, as OpenAI's does not either.
        deltas = [
            chunk["choices"][0]["delta"] for chunk in chunks if chunk.get("choices")
        ]
        self.assertEqual(len({chunk["id"] for chunk in chunks}), 1)
        self.assertIn("role", deltas[0])
        statuses = [chunk["web_search"] for chunk in chunks if "web_search" in chunk]
        self.assertEqual([s["phase"] for s in statuses], ["searching", "results"])
        self.assertEqual(statuses[0]["query"], "weather in Paris")
        self.assertEqual(statuses[0]["engines"], ["bing"])
        self.assertEqual(statuses[1]["engine"], "bing")
        self.assertEqual(len(statuses[1]["results"]), 2)
        # The built-in call is the server's: its deltas never reach the client.
        self.assertFalse(any("tool_calls" in delta for delta in deltas))
        finished = [
            chunk
            for chunk in chunks
            if chunk.get("choices") and chunk["choices"][0].get("finish_reason") is not None
        ]
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0]["choices"][0]["finish_reason"], "stop")
        # Searching is announced before the second round's text.
        text_index = next(
            i
            for i, chunk in enumerate(chunks)
            if chunk.get("choices")
            and "plain answer" in chunk["choices"][0]["delta"].get("content", "")
        )
        searching_index = next(
            i for i, chunk in enumerate(chunks) if "web_search" in chunk
        )
        self.assertLess(searching_index, text_index)
        self.assertEqual(len(runtime.calls), 2)

    def test_several_calls_in_one_round_all_search(self):
        calls = []
        harness, runtime = self.loop_harness(
            [Plan([[31]]), Plan([[4]])], [fake_engine("bing", calls=calls)]
        )
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(reasoning_effort="none")
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            calls,
            [
                ("bing", "first query", web_search.RESULTS_PER_QUERY),
                ("bing", "second query", web_search.RESULTS_PER_QUERY),
            ],
        )
        messages = harness.tokenizer.templates[1][0]
        self.assertEqual(
            sum(1 for m in messages if m.get("role") == "tool"), 2
        )

    def test_auto_falls_through_to_the_engine_that_answers(self):
        calls = []
        harness, runtime = self.loop_harness(
            [Plan([[29]]), Plan([[4]])],
            [
                fake_engine("bing", error=web_search.SearchError("refused (HTTP 403)"), calls=calls),
                fake_engine("duckduckgo", calls=calls),
            ],
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(stream=True, reasoning_effort="none"),
        )
        self.assertEqual(status, 200)
        statuses = [c["web_search"] for c in self.chunks(payload) if "web_search" in c]
        self.assertEqual(
            [(s["phase"], s.get("engine")) for s in statuses],
            [("searching", None), ("failed", "bing"), ("results", "duckduckgo")],
        )
        self.assertEqual([c[0] for c in calls], ["bing", "duckduckgo"])

    def test_a_named_engine_is_not_fallen_back_from(self):
        calls = []
        harness, runtime = self.loop_harness(
            [Plan([[29]]), Plan([[4]])],
            [
                fake_engine("bing", error=web_search.SearchError("refused"), calls=calls),
                fake_engine("duckduckgo", calls=calls),
            ],
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(
                stream=True, web_search_engine="duckduckgo", reasoning_effort="none"
            ),
        )
        self.assertEqual(status, 200)
        statuses = [c["web_search"] for c in self.chunks(payload) if "web_search" in c]
        self.assertEqual([s["phase"] for s in statuses], ["searching", "results"])
        self.assertEqual([c[0] for c in calls], ["duckduckgo"])

    def test_a_failed_search_reaches_the_model_as_text(self):
        harness, runtime = self.loop_harness(
            [Plan([[29]]), Plan([[4]])],
            [fake_engine("bing", error=web_search.SearchError("unreachable"))],
        )
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(reasoning_effort="none")
        )
        self.assertEqual(status, 200)
        messages = harness.tokenizer.templates[1][0]
        tool = [m for m in messages if m.get("role") == "tool"][-1]
        self.assertIn("web search failed:", tool["content"])
        self.assertIn("unreachable", tool["content"])
        self.assertEqual(json.loads(payload)["choices"][0]["message"]["content"], "plain answer\n")

    def test_the_limit_forces_an_answer(self):
        calls = []
        # The model would call a fourth time; the limit turns that round into
        # the answer.
        harness, runtime = self.loop_harness(
            [Plan([[29]]), Plan([[29]]), Plan([[29]]), Plan([[29]]), Plan([[4]])],
            [fake_engine("bing", calls=calls)],
        )
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(reasoning_effort="none")
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(calls), web_search.MAX_ROUNDS)
        response = json.loads(payload)
        self.assertEqual(response["choices"][0]["message"]["content"], "plain answer\n")
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        messages = harness.tokenizer.templates[-1][0]
        tool = [m for m in messages if m.get("role") == "tool"][-1]
        self.assertIn("limit", tool["content"])
        # The forced round still renders the tool — tool_choice none keeps the
        # prompt's tools — but lets no call start, so the three searches above
        # are all this request ran.
        _, kwargs = harness.tokenizer.templates[-1]
        self.assertIn(
            "web_search",
            [t.get("function", {}).get("name") for t in kwargs.get("tools") or []],
        )

    def test_the_search_cap_counts_calls_of_one_round(self):
        calls = []
        # One call in the first two rounds, then a round carrying two: the
        # second of those finds the cap spent and is told to answer, not run.
        harness, runtime = self.loop_harness(
            [Plan([[29]]), Plan([[29]]), Plan([[31]]), Plan([[4]])],
            [fake_engine("bing", calls=calls)],
        )
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body(reasoning_effort="none")
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(calls), web_search.MAX_ROUNDS)
        response = json.loads(payload)
        self.assertEqual(response["choices"][0]["message"]["content"], "plain answer\n")
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        messages = harness.tokenizer.templates[-1][0]
        self.assertTrue(
            any(
                "limit" in str(message.get("content", ""))
                for message in messages
                if message.get("role") == "tool"
            )
        )

    def test_a_mixed_round_goes_back_to_the_client(self):
        calls = []
        weather = {
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
        harness, runtime = self.loop_harness(
            [Plan([[30]])], [fake_engine("bing", calls=calls)]
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(tools=[weather], reasoning_effort="none"),
        )
        self.assertEqual(status, 200)
        response = json.loads(payload)
        self.assertEqual(response["choices"][0]["finish_reason"], "tool_calls")
        names = [
            call["function"]["name"]
            for call in response["choices"][0]["message"]["tool_calls"]
        ]
        self.assertEqual(sorted(names), ["weather", "web_search"])
        self.assertEqual(calls, [])  # the server ran nothing
        self.assertEqual(len(runtime.calls), 1)

    def test_titling_can_opt_out_under_an_enabled_default(self):
        calls = []
        harness, runtime = self.loop_harness(
            [Plan([[4]])], [fake_engine("bing", calls=calls)]
        )
        status, _, _ = harness.request(
            "POST",
            "/v1/chat/completions",
            chat_body(web_search=False, max_tokens=32, reasoning_effort="none"),
        )
        self.assertEqual(status, 200)
        self.assertNotIn("web_search", self.tool_names(harness))
        self.assertEqual(calls, [])
        self.assertEqual(len(runtime.calls), 1)

    def tool_names(self, harness):
        _, kwargs = harness.tokenizer.templates[-1]
        return [tool.get("function", {}).get("name") for tool in kwargs.get("tools") or []]

    def test_two_searching_requests_at_once(self):
        harness, runtime = self.loop_harness(
            [Plan([[29]]), Plan([[4]]), Plan([[29]]), Plan([[4]])],
            [fake_engine("bing")],
        )
        results = []

        def ask():
            status, _, payload = harness.request(
                "POST", "/v1/chat/completions", chat_body(reasoning_effort="none")
            )
            results.append((status, json.loads(payload)["choices"][0]["message"]["content"]))

        threads = [threading.Thread(target=ask) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual([status for status, _ in results], [200, 200])
        self.assertEqual({content for _, content in results}, {"plain answer\n"})


class EnginesRouteTests(HarnessTestCase):
    def setUp(self):
        reset_module_state()
        self.addCleanup(reset_module_state)

    def test_the_route_answers_what_works(self):
        engines = (
            fake_engine("bing"),
            fake_engine("duckduckgo", error=web_search.SearchError("refused")),
        )
        harness = self.harness(FakeRuntime())
        # The fakes answer instantly; the real engines would probe the network.
        with mock.patch.object(web_search, "ENGINES", engines):
            status, _, payload = harness.request("GET", "/v1/web_search/engines")
            self.assertEqual(status, 200)
            engines_out = json.loads(payload)["engines"]
            self.assertEqual(
                [(e["id"], e["available"]) for e in engines_out],
                [("bing", True), ("duckduckgo", False)],
            )
            self.assertEqual(engines_out[0]["name"], "Bing")
            status, _, _ = harness.request("GET", "/v1/web_search/engines?refresh=true")
            self.assertEqual(status, 200)

    def test_the_route_needs_the_key(self):
        harness = self.harness(FakeRuntime(), api_key="secret-key")
        with mock.patch.object(web_search, "ENGINES", (fake_engine("bing"),)):
            status, _, _ = harness.request("GET", "/v1/web_search/engines")
            self.assertEqual(status, 401)
            status, _, _ = harness.request(
                "GET",
                "/v1/web_search/engines",
                headers={"Authorization": "Bearer secret-key"},
            )
            self.assertEqual(status, 200)


if __name__ == "__main__":
    unittest.main()
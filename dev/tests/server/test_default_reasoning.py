import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.tests import server_fixtures as fixtures
from install import launcher
from server import frontend as request_frontend
from server import server as api
from server.dialects import responses as responses_dialect
from server.dialects import scoring

SERVER_ARGS = ["model", "--model", "owner/repo"]


class DefaultReasoningTests(unittest.TestCase):
    def harness(self, effort=None, **kwargs):
        harness = fixtures.Harness(
            fixtures.FakeRuntime(), default_reasoning_effort=effort, **kwargs
        )
        self.addCleanup(harness.close)
        return harness

    def test_template_effort_with_a_server_default(self):
        templates = Path(__file__).resolve().parents[1] / "fixtures/chat_templates"
        for family, default, effort, thinks in (
            ("qwen4", "low", "off", False),
            ("qwen4", "none", "high", True),
            ("qwen38", "none", "none", False),
            ("qwen38", "none", "medium", True),
            ("qwen38", "low", "none", False),
        ):
            for name in (family, f"{family}_gguf"):
                with self.subTest(template=name, default=default, effort=effort):
                    harness = self.harness(
                        default,
                        tokenizer=fixtures.TemplateTokenizer(
                            (templates / f"{name}.jinja").read_text()
                        ),
                    )
                    body = fixtures.chat_body(
                        chat_template_kwargs={"reasoning_effort": effort}
                    )
                    harness.post("/apply-template", body)
                    job = harness.app.prepare(body, deadline=fixtures.FOREVER)
                    self.assertEqual(job.thinking, thinks)
        # Refused without the default too, it reads that refusal.
        harness = self.harness(
            "low",
            tokenizer=fixtures.TemplateTokenizer(
                (templates / "qwen4.jinja").read_text()
            ),
        )
        body = fixtures.chat_body(
            chat_template_kwargs={"reasoning_effort": "off", "preserve_thinking": "yes"}
        )
        status, _, payload = harness.request("POST", "/apply-template", body)
        self.assertEqual(status, 400, payload)
        self.assertIn(b"Unexpected preserve_thinking yes", payload)

    def test_an_effort_the_template_rejects_is_served_as_its_alias_said_once(self):
        # Qwen4's template takes low, high, xhigh and off alone.
        templates = Path(__file__).resolve().parents[1] / "fixtures/chat_templates"
        harness = self.harness(
            tokenizer=fixtures.TemplateTokenizer(
                (templates / "qwen4.jinja").read_text()
            )
        )
        with mock.patch.object(request_frontend, "print_status") as log:
            for body in (
                fixtures.chat_body(reasoning_effort="medium"),
                fixtures.chat_body(reasoning_effort="medium"),
                fixtures.chat_body(chat_template_kwargs={"reasoning_effort": "max"}),
            ):
                harness.app.prepare(body, deadline=fixtures.FOREVER)
            responses_dialect.prepare(
                harness.app,
                fixtures.responses_body(reasoning={"effort": "medium"}),
                deadline=fixtures.FOREVER,
                reserve_input=fixtures.reserve_unbounded,
            )
        self.assertEqual(harness.tokenizer.templates[-1][1]["reasoning_effort"], "high")
        self.assertEqual(
            [call.args for call in log.call_args_list],
            [
                (
                    "Reasoning effort · medium is served as high: "
                    "the chat template of test-model rejects medium",
                ),
                (
                    "Reasoning effort · max is served as xhigh: "
                    "the chat template of test-model rejects max",
                ),
            ],
        )
        _, _, payload = harness.request("GET", "/status")
        self.assertEqual(
            json.loads(payload)["reasoning_effort_aliases"],
            {"medium": "high", "max": "xhigh"},
        )
        # The server's own effort is said the same way.
        harness = self.harness(
            "medium",
            tokenizer=fixtures.TemplateTokenizer(
                (templates / "qwen4.jinja").read_text()
            ),
        )
        with mock.patch.object(request_frontend, "print_status") as log:
            harness.app.prepare(fixtures.chat_body(), deadline=fixtures.FOREVER)
        log.assert_called_once_with(
            "Reasoning effort · medium is served as high: "
            "the chat template of test-model rejects medium"
        )

    def test_scoring_is_independent_of_generation_default(self):
        jobs = []
        for effort in (None, "none", "xhigh"):
            harness = self.harness(
                effort, tokenizer=fixtures.CharTokenizer(), max_context=8192
            )
            job, _ = scoring.prepare_judgment(
                harness.app,
                fixtures.judgment_body(),
                deadline=fixtures.FOREVER,
                disconnected=fixtures.stays_connected,
            )
            self.assertFalse(job.thinking)
            jobs.append((job.prompt_tokens, job.score_tokens))
            systemone = scoring.prepare_systemone(
                harness.app,
                {
                    "model": "test-model",
                    "state": {},
                    "questions": {"q": {"type": "noul"}},
                },
                deadline=fixtures.FOREVER,
                disconnected=fixtures.stays_connected,
            )
            self.assertFalse(systemone[0][2].thinking)
        self.assertEqual(jobs, [jobs[0]] * 3)

    def test_cli_over_environment_and_launcher_forwarding(self):
        fixtures.keep_stop_signals(self)
        for env, explicit, expected in (
            (None, None, None),
            ("none", None, "none"),
            ("low", "xhigh", "xhigh"),
        ):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SPLASH_DEFAULT_REASONING_EFFORT", None)
                if env is not None:
                    os.environ["SPLASH_DEFAULT_REASONING_EFFORT"] = env
                options = ["--default-reasoning-effort", explicit] if explicit else []
                self.assertEqual(
                    api.parse_args([*SERVER_ARGS, *options]).default_reasoning_effort,
                    expected,
                )
                with (
                    tempfile.TemporaryDirectory() as tmp,
                    mock.patch.object(launcher, "RUNTIME_DIR", Path(tmp)),
                    mock.patch.object(launcher.paths, "MODELS", Path(tmp) / "models"),
                    mock.patch.object(launcher.socket, "socket"),
                    mock.patch.object(launcher, "_ensure_installed"),
                    mock.patch.object(launcher.os, "execve") as execute,
                ):
                    launcher.main(["serve", "--model", "owner/repo", *options])
                    argv = execute.call_args.args[1]
                    self.assertEqual(
                        api.parse_args(
                            fixtures.server_arguments(argv)
                        ).default_reasoning_effort,
                        expected,
                    )
                    # The server reads the environment's default itself.
                    self.assertEqual(
                        any(
                            argument.startswith("--default-reasoning-effort")
                            for argument in argv
                        ),
                        explicit is not None,
                    )


class ServerReasoningEffortTests(unittest.TestCase):
    """--reasoning-effort: the effort of every request, whatever it asks."""

    # What a request may say of reasoning, by route.
    CHAT = (
        {},
        {"reasoning_effort": "none"},
        {"reasoning_effort": "max"},
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"chat_template_kwargs": {"enable_thinking": False}},
        {
            "reasoning_effort": "low",
            "chat_template_kwargs": {
                "enable_thinking": True,
                "reasoning_effort": "max",
            },
        },
    )
    RESPONSES = (
        {},
        {"reasoning": {"effort": "none"}},
        {"reasoning": {"effort": "xhigh"}},
        {"chat_template_kwargs": {"enable_thinking": True}},
    )
    MESSAGES = (
        {},
        {"thinking": {"type": "disabled"}},
        {"thinking": {"type": "adaptive"}},
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}},
        {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        {"chat_template_kwargs": {"enable_thinking": True}},
    )
    ROUTES = (
        ("/v1/chat/completions", fixtures.chat_body, CHAT),
        ("/apply-template", fixtures.chat_body, CHAT),
        ("/v1/responses", fixtures.responses_body, RESPONSES),
        ("/v1/messages", fixtures.anthropic_body, MESSAGES),
        ("/v1/messages/count_tokens", fixtures.anthropic_body, MESSAGES),
    )
    # Fields of reasoning a route refuses, with or without the option.
    MALFORMED = (
        ("/v1/chat/completions", fixtures.chat_body, {"reasoning_effort": "turbo"}),
        ("/v1/chat/completions", fixtures.chat_body, {"reasoning_effort": 1}),
        (
            "/v1/chat/completions",
            fixtures.chat_body,
            {"chat_template_kwargs": {"enable_thinking": "yes"}},
        ),
        ("/v1/responses", fixtures.responses_body, {"reasoning": "high"}),
        ("/v1/responses", fixtures.responses_body, {"reasoning": {"effort": "on"}}),
        ("/v1/messages", fixtures.anthropic_body, {"thinking": {"type": "on"}}),
        (
            "/v1/messages",
            fixtures.anthropic_body,
            {"thinking": {"type": "enabled", "budget_tokens": 10}},
        ),
        (
            "/v1/messages",
            fixtures.anthropic_body,
            {"thinking": {"type": "disabled", "display": "omitted"}},
        ),
        ("/v1/messages", fixtures.anthropic_body, {"output_config": {"effort": "on"}}),
    )

    def harness(self, effort=None, **kwargs):
        harness = fixtures.Harness(
            fixtures.FakeRuntime(), reasoning_effort=effort, **kwargs
        )
        self.addCleanup(harness.close)
        return harness

    def test_every_route_renders_every_request_with_the_servers_effort(self):
        for effort in ("none", "low", "max"):
            harness = self.harness(effort)
            for path, make, asks in self.ROUTES:
                for ask in asks:
                    with self.subTest(effort=effort, path=path, ask=ask):
                        harness.post(path, make(max_tokens=1100, **ask))
                        template = harness.tokenizer.templates[-1][1]
                        self.assertEqual(template["enable_thinking"], effort != "none")
                        self.assertEqual(template["reasoning_effort"], effort)
            harness.close()

    def test_a_malformed_reasoning_field_is_refused_as_without_it(self):
        plain, forced = self.harness(), self.harness("none")
        for path, make, ask in self.MALFORMED:
            with self.subTest(path=path, ask=ask):
                body = make(max_tokens=1100, **ask)
                expected = plain.request("POST", path, body)
                self.assertEqual(expected[0], 400, expected[2])
                self.assertEqual(forced.request("POST", path, body), expected)
        self.assertEqual(forced.backend.runtime.requests, [])

    def test_models_and_status_report_the_effort_in_force(self):
        # /v1/models lists none, as a request's effort decides nothing.
        for effort in (None, "none", "high"):
            with self.subTest(effort=effort):
                harness = self.harness(effort)
                _, _, payload = harness.request("GET", "/status")
                status = json.loads(payload)
                self.assertEqual(status["reasoning_effort"], effort)
                self.assertIs(status["reasoning_switch"], effort is None)
                _, _, payload = harness.request("GET", "/v1/models")
                reasoning = json.loads(payload)["data"][0]["reasoning"]
                self.assertEqual(
                    reasoning
                    == {"thinks": None, "efforts": [], "default": None, "off": False},
                    effort is not None,
                )

    def test_a_thinking_budget_still_caps_the_thinking_it_sets(self):
        # The effort says whether a request thinks, and a budget how long.
        harness = self.harness(
            "high",
            default_thinking_token_budget=64,
            tokenizer=fixtures.TemplateTokenizer(fixtures.reasoning_template()),
        )
        for ask, budget in (({}, 64), ({"thinking_token_budget": 32}, 32)):
            with self.subTest(ask=ask):
                job = harness.app.prepare(
                    fixtures.chat_body(reasoning_effort="none", max_tokens=100, **ask),
                    deadline=fixtures.FOREVER,
                )
                self.assertEqual(
                    (job.thinking, job.thinking_token_budget), (True, budget)
                )

    def test_it_is_refused_with_a_default_effort_and_taken_with_a_budget(self):
        names = ("SPLASH_REASONING_EFFORT", "SPLASH_DEFAULT_REASONING_EFFORT")
        for parse, args in (
            (api.parse_args, SERVER_ARGS),
            (launcher.parse_args, ["serve", "--model", "owner/repo"]),
        ):
            for environment, options in (
                ({}, ["--reasoning-effort=none", "--default-reasoning-effort=low"]),
                ({names[1]: "low"}, ["--reasoning-effort=none"]),
                ({names[0]: "none"}, ["--default-reasoning-effort=low"]),
            ):
                with (
                    self.subTest(parse=parse.__module__, options=options),
                    mock.patch.dict(os.environ),
                    mock.patch("sys.stderr", io.StringIO()) as stderr,
                ):
                    for name in names:
                        os.environ.pop(name, None)
                    os.environ.update(environment)
                    with self.assertRaises(SystemExit):
                        parse([*args, *options])
                    self.assertIn("--default-reasoning-effort", stderr.getvalue())
                    self.assertIn("--reasoning-effort", stderr.getvalue())
            with mock.patch.dict(os.environ):
                for name in names:
                    os.environ.pop(name, None)
                parsed = parse(
                    [*args, "--reasoning-effort=none", "--thinking-token-budget=64"]
                )
            self.assertEqual(
                (parsed.reasoning_effort, parsed.thinking_token_budget), ("none", 64)
            )

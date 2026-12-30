import fcntl
import http.server
import io
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
import urllib.request
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from unittest import mock

import yaml

from dev.tests.server_fixtures import console_written, full_pipe
from install import clients, launcher
from server import serve_options

MODEL = "mlx-community/Qwen3.6-35B-A3B-4bit"
# What a launch under a proxy adds to the hosts a client reaches without it.
LOOPBACK_HOSTS = "127.0.0.1,localhost,::1"


def hermes_profile_create(argv, *, env, **options):
    """`hermes profile create` as Hermes runs it."""
    assert argv[1:3] == ["profile", "create"] and argv[4:] == ["--no-alias"], argv
    home = clients.hermes_profile_home(env, argv[3])
    home.mkdir(parents=True)
    seed = {"model": {"default": "cloud-model", "api_key_env": "CLOUD_API_KEY"}}
    (home / "config.yaml").write_text(yaml.safe_dump(seed))
    return subprocess.CompletedProcess(argv, 0, "", "")


def pi_command_output(value, env):
    """What Pi sends for a models.json value, where "!" begins a command."""
    with subprocess.Popen(
        ["/bin/sh", "-c", value[1:]],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as process:
        output = process.stdout.read()
    return output.strip() if process.returncode == 0 else None


class ClientTests(unittest.TestCase):
    def setUp(self):
        # Pi's models.json and the Hermes root are in the home.
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        self.enterContext(mock.patch.dict(os.environ, {"HOME": home.name}))
        self.pi_models = self.home / ".pi/agent/models.json"
        self.hermes_root = self.home / ".hermes"
        # The environment each creation ran with, before the launch adds its own.
        self.created = []

        def create(argv, *, env, **options):
            self.created.append((argv, dict(env), options))
            return hermes_profile_create(argv, env=env, **options)

        self.create = self.enterContext(
            mock.patch.object(clients.subprocess, "run", side_effect=create)
        )

    def command(
        self,
        name,
        context=102400,
        model=MODEL,
        env=None,
        port=8000,
        input_modalities=("text", "image", "pdf"),
        **options,
    ):
        if not isinstance(input_modalities, str):
            input_modalities = list(input_modalities)
        return clients.command(
            name,
            f"/bin/{name}",
            f"http://127.0.0.1:{port}/",
            model,
            context,
            {} if env is None else env,
            input_modalities=input_modalities,
            **options,
        )

    def configured(self, name, **options):
        """What a launch configures OpenCode, Pi or Hermes with."""
        _, env = self.command(name, **options)
        if name == "opencode":
            return json.loads(env["OPENCODE_CONFIG_CONTENT"])
        if name == "pi":
            return json.loads(self.pi_models.read_text())
        return yaml.safe_load((Path(env["HERMES_HOME"]) / "config.yaml").read_text())

    def pi_model(self, **options):
        (model,) = self.configured("pi", **options)["providers"]["splash"]["models"]
        return model

    def test_server_key_reaches_every_provider_without_entering_argv(self):
        key = "test-server-key"
        for name in clients.INSTALL_URLS:
            with self.subTest(client=name):
                argv, env = self.command(name, env={"SPLASH_API_KEY": key})
                self.assertNotIn(key, " ".join(argv))
                self.assertEqual(
                    env[
                        "ANTHROPIC_AUTH_TOKEN" if name == "claude" else "SPLASH_API_KEY"
                    ],
                    key,
                )
        config = self.configured("opencode", env={"SPLASH_API_KEY": key})
        self.assertEqual(config["provider"]["splash"]["options"]["apiKey"], key)
        # Hermes expands the profile's reference from its environment.
        self.command("hermes", env={"SPLASH_API_KEY": key})
        profile = self.hermes_root / "profiles/splash/config.yaml"
        self.assertNotIn(key, profile.read_text())
        self.assertEqual(
            yaml.safe_load(profile.read_text())["model"]["api_key"], "${SPLASH_API_KEY}"
        )
        # Pi runs a "!" value in the shell for each request; failing, it sends no key.
        self.command("pi", env={"SPLASH_API_KEY": key})
        self.assertNotIn(key, self.pi_models.read_text())
        providers = json.loads(self.pi_models.read_text())["providers"]
        api_key = providers["splash"]["apiKey"]
        self.assertTrue(api_key.startswith("!"), api_key)
        for value in (key, "!test-$HOME 'key'"):
            self.assertEqual(
                pi_command_output(api_key, {"SPLASH_API_KEY": value}), value
            )
        self.assertIsNone(pi_command_output(api_key, {}))

    def test_missing_clients_have_actionable_install_message(self):
        for name in clients.INSTALL_URLS:
            with (
                self.subTest(name=name),
                mock.patch.object(clients.shutil, "which", return_value=None),
            ):
                with self.assertRaisesRegex(
                    clients.ClientError, "not installed.*PATH"
                ) as error:
                    clients.find_executable(name)
                self.assertIn(clients.INSTALL_URLS[name], str(error.exception))

    def test_context_and_model_are_required_not_guessed(self):
        for name in clients.INSTALL_URLS:
            for context in (None, 0, -1, "100000", True):
                with self.subTest(name=name, context=context):
                    with self.assertRaisesRegex(clients.ClientError, "context"):
                        self.command(name, context=context)
            for model in (None, "", 123):
                with self.subTest(name=name, model=model):
                    with self.assertRaisesRegex(clients.ClientError, "model"):
                        self.command(name, model=model)
        with self.assertRaisesRegex(clients.ClientError, "Unknown coding client"):
            self.command("aider")

    def test_every_client_reaches_the_server_without_a_proxy(self):
        """An environment that names no proxy stays as it is."""
        proxy = "http://proxy.example:3128"
        for proxies, no_proxy, expected in (
            (
                {"HTTPS_PROXY": proxy},
                {},
                (LOOPBACK_HOSTS, LOOPBACK_HOSTS),
            ),
            (
                {"http_proxy": proxy},
                {"NO_PROXY": "corp.example"},
                (f"corp.example,{LOOPBACK_HOSTS}", f"corp.example,{LOOPBACK_HOSTS}"),
            ),
            (
                {"all_proxy": proxy},
                {"NO_PROXY": "", "no_proxy": "corp.example, localhost"},
                (
                    "corp.example,localhost,127.0.0.1,::1",
                    "corp.example,localhost,127.0.0.1,::1",
                ),
            ),
            (
                {"ALL_PROXY": proxy},
                {"no_proxy": f"{LOOPBACK_HOSTS},corp.example"},
                (None, f"{LOOPBACK_HOSTS},corp.example"),
            ),
            ({"HTTP_PROXY": proxy}, {"NO_PROXY": "*"}, ("*", None)),
            ({"https_proxy": proxy}, {"NO_PROXY": "*", "no_proxy": "*"}, ("*", "*")),
            ({}, {}, (None, None)),
            ({"http_proxy": ""}, {"NO_PROXY": "corp.example"}, ("corp.example", None)),
        ):
            for name in clients.INSTALL_URLS:
                with self.subTest(client=name, proxies=proxies, no_proxy=no_proxy):
                    _, env = self.command(name, env=proxies | no_proxy)
                    self.assertEqual(
                        (env.get("NO_PROXY"), env.get("no_proxy")), expected
                    )
                    self.assertEqual({key: env[key] for key in proxies}, proxies)

    def test_a_system_proxy_alone_stays_the_clients_proxy(self):
        """A NO_PROXY here would make Python's urllib drop the system proxy."""
        system = {"http": "http://sysproxy.example:3128"}
        _, env = self.command("codex", env={"PATH": "/bin"})
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(
                urllib.request, "getproxies_macosx_sysconf", return_value=system
            ),
        ):
            self.assertEqual(urllib.request.getproxies(), system)

    def test_claude_launch_selects_the_local_server_for_every_model_alias(self):
        # Auto mode's review stays with the client, whatever the shell asked for.
        command, env = self.command(
            "claude",
            env={
                "ANTHROPIC_API_KEY": "unrelated-key",
                "CLAUDE_CODE_AUTO_MODE_SERVER": "1",
                "CLAUDE_CODE_USE_VERTEX": "1",
                "CLAUDE_CONFIG_DIR": "/custom/claude",
                "PATH": "/bin",
            },
        )
        self.assertEqual(
            command,
            [
                "/bin/claude",
                "--disallowedTools",
                "WebSearch",
                "--model",
                MODEL,
                "--permission-mode",
                "default",
            ],
        )
        self.assertEqual(
            env,
            {
                "CLAUDE_CONFIG_DIR": "/custom/claude",
                "PATH": "/bin",
                "ANTHROPIC_BASE_URL": "http://127.0.0.1:8000",
                "ANTHROPIC_AUTH_TOKEN": "local",
                "ANTHROPIC_MODEL": MODEL,
                "ANTHROPIC_DEFAULT_OPUS_MODEL": MODEL,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL,
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL,
                "ANTHROPIC_SMALL_FAST_MODEL": MODEL,
                "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "102400",
                "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "102400",
                "CLAUDE_CODE_USE_BEDROCK": "0",
                "CLAUDE_CODE_USE_VERTEX": "0",
                "CLAUDE_CODE_USE_FOUNDRY": "0",
                "CLAUDE_CODE_AUTO_MODE_SERVER": "0",
            },
        )

    def test_opencode_launch_registers_the_served_model_for_every_agent(self):
        argv, env = self.command("opencode", env={"PATH": "/bin"})
        self.assertEqual(argv, ["/bin/opencode"])
        self.assertEqual(env.keys(), {"PATH", "OPENCODE_CONFIG_CONTENT"})
        self.assertEqual(env["PATH"], "/bin")
        served = f"splash/{MODEL}"
        self.assertEqual(
            json.loads(env["OPENCODE_CONFIG_CONTENT"]),
            {
                "model": served,
                "small_model": served,
                "agent": {
                    name: {"model": served}
                    for name in (
                        "build",
                        "plan",
                        "general",
                        "explore",
                        "title",
                        "compaction",
                    )
                },
                "provider": {
                    "splash": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "Splash",
                        "options": {
                            "baseURL": "http://127.0.0.1:8000/v1",
                            "apiKey": "local",
                        },
                        "models": {
                            MODEL: {
                                "name": MODEL,
                                "reasoning": True,
                                # Efforts are offered, none is selected.
                                "variants": {
                                    "none": {"reasoningEffort": "none"},
                                    "low": {"reasoningEffort": "low"},
                                    "medium": {"reasoningEffort": "medium"},
                                    "high": {"reasoningEffort": "high"},
                                    "xhigh": {"reasoningEffort": "xhigh"},
                                },
                                "attachment": True,
                                "modalities": {
                                    "input": ["text", "image", "pdf"],
                                    "output": ["text"],
                                },
                                "limit": {
                                    "context": 102400,
                                    "input": 76800,
                                    "output": 25600,
                                },
                            }
                        },
                    }
                },
            },
        )

    def test_codex_launch_passes_the_connection_as_root_config_overrides(self):
        argv, env = self.command("codex", env={"PATH": "/bin"})
        self.assertEqual(
            argv,
            [
                "/bin/codex",
                "-c",
                f'model="{MODEL}"',
                "-c",
                'web_search="disabled"',
                "-c",
                'model_provider="splash"',
                "-c",
                'model_providers.splash={name="Splash",'
                'base_url="http://127.0.0.1:8000/v1",'
                'env_key="SPLASH_API_KEY",wire_api="responses"}',
                "-c",
                "model_context_window=102400",
                "-c",
                "model_auto_compact_token_limit=92160",
            ],
        )
        self.assertEqual(env, {"PATH": "/bin", "SPLASH_API_KEY": "local"})
        self.assertEqual(
            tomllib.loads("\n".join(argv[2::2])),
            {
                "model": MODEL,
                "web_search": "disabled",
                "model_provider": "splash",
                "model_providers": {
                    "splash": {
                        "name": "Splash",
                        "base_url": "http://127.0.0.1:8000/v1",
                        "env_key": "SPLASH_API_KEY",
                        "wire_api": "responses",
                    }
                },
                "model_context_window": 102400,
                "model_auto_compact_token_limit": 92160,
            },
        )
        room = clients.CODEX_COMPACTION_CONTEXT
        for context, declared in (room - 1, None), (room, {"remote_compaction": "v2"}):
            argv, _ = self.command("codex", context=context)
            provider = tomllib.loads("\n".join(argv[2::2]))["model_providers"]["splash"]
            self.assertEqual(provider.get("capabilities"), declared)

    def test_hermes_launch_writes_its_profile(self):
        # The user's own configuration, which Splash leaves as it is.
        self.hermes_root.mkdir()
        user = self.hermes_root / "config.yaml"
        user.write_text("model:\n  default: cloud-model\n  provider: anthropic\n")
        argv, env = self.command("hermes", env={"PATH": "/bin"})
        home = self.hermes_root / "profiles/splash"
        self.assertEqual(
            self.created,
            [
                (
                    ["/bin/hermes", "profile", "create", "splash", "--no-alias"],
                    {"PATH": "/bin"},
                    {"capture_output": True, "text": True, "stdin": subprocess.DEVNULL},
                )
            ],
        )
        self.assertEqual(
            argv,
            ["/bin/hermes", "--provider", "custom", "--model", MODEL],
        )
        self.assertEqual(
            env,
            {
                "PATH": "/bin",
                "HERMES_HOME": str(home),
                "CUSTOM_BASE_URL": "http://127.0.0.1:8000/v1",
                "OPENAI_BASE_URL": "http://127.0.0.1:8000/v1",
                "OPENAI_API_KEY": "local",
            },
        )
        self.assertEqual(
            yaml.safe_load((home / "config.yaml").read_text()),
            {
                "model": {
                    "default": MODEL,
                    "provider": "custom",
                    "base_url": "http://127.0.0.1:8000/v1",
                    "api_key": "local",
                    "api_mode": "chat_completions",
                    "supports_vision": True,
                    "context_length": 102400,
                    "max_tokens": 25600,
                }
            },
        )
        self.assertEqual({path.name for path in home.iterdir()}, {"config.yaml"})
        self.assertEqual(
            user.read_text(), "model:\n  default: cloud-model\n  provider: anthropic\n"
        )
        self.assertEqual(
            {path.name for path in self.hermes_root.iterdir()},
            {"config.yaml", "profiles"},
        )

    def test_client_arguments_pass_through(self):
        for name in ("claude", "opencode", "hermes", "pi"):
            args = ["--help", "--", "literal"]
            with self.subTest(name=name):
                argv, _ = self.command(name, client_args=args)
                self.assertEqual(argv[-len(args) :], args)
        # Hermes takes these before any subcommand; -q is chat's, -z the top level's.
        for args in (["chat", "-q", "Hello"], ["sessions", "list"], ["-z", "Hello"]):
            with self.subTest(args=args):
                argv, _ = self.command("hermes", client_args=args)
                self.assertEqual(
                    argv,
                    ["/bin/hermes", "--provider", "custom", "--model", MODEL, *args],
                )

    def test_a_profile_and_a_provider_are_named_for_their_port(self):
        # The default port's are splash, whichever port that is.
        for port, default, name in (
            (8000, 8000, "splash"),
            (8001, 8000, "splash-8001"),
            (8002, 8002, "splash"),
        ):
            url = f"http://127.0.0.1:{port}/v1"
            with (
                self.subTest(port=port, default=default),
                mock.patch.object(serve_options, "DEFAULT_PORT", default),
            ):
                _, env = self.command("hermes", port=port)
                home = self.hermes_root / "profiles" / name
                self.assertEqual(env["HERMES_HOME"], str(home))
                config = yaml.safe_load((home / "config.yaml").read_text())
                self.assertEqual(config["model"]["base_url"], url)
                argv, _ = self.command("pi", port=port)
                self.assertEqual(argv[:3], ["/bin/pi", "--provider", name])
                providers = json.loads(self.pi_models.read_text())["providers"]
                self.assertEqual(providers[name]["baseUrl"], url)
        self.assertEqual(set(providers), {"splash", "splash-8001"})

    def test_hermes_profile_is_in_the_root_of_the_users_hermes_home(self):
        # Hermes's own rule: a home in <root>/profiles belongs to that root.
        custom = self.home / "data"
        for configured, root in (
            ("~/.hermes", self.hermes_root),
            ("~/.hermes/profiles/work", self.hermes_root),
            (f"{custom}/profiles/work", custom),
            (f"{custom}/hermes", custom / "hermes"),
        ):
            with self.subTest(HERMES_HOME=configured):
                _, env = self.command("hermes", env={"HERMES_HOME": configured})
                home = root / "profiles/splash"
                self.assertEqual(env["HERMES_HOME"], str(home))
                self.assertEqual(self.created[-1][1], {"HERMES_HOME": configured})
                config = yaml.safe_load((home / "config.yaml").read_text())
                self.assertEqual(config["model"]["default"], MODEL)
                shutil.rmtree(home)
        self.assertFalse((self.hermes_root / "config.yaml").exists())

    def test_failed_hermes_profile_creation_is_reported(self):
        failed = subprocess.CompletedProcess([], 1, "", "Error: permission denied\n")
        self.create.side_effect = None
        self.create.return_value = failed
        with self.assertRaisesRegex(
            clients.ClientError,
            "hermes profile create splash failed: Error: permission denied$",
        ):
            self.command("hermes")
        self.assertFalse(self.hermes_root.exists())
        self.create.side_effect = OSError("Exec format error")
        with self.assertRaisesRegex(clients.ClientError, "Exec format error"):
            self.command("hermes")

    def test_hermes_profile_another_launch_created_is_configured(self):
        # Hermes refuses to create a profile that exists: a launch lost the race.
        home = self.hermes_root / "profiles/splash"
        home.mkdir(parents=True)
        (home / ".env").write_text("")
        self.create.side_effect = None
        self.create.return_value = subprocess.CompletedProcess(
            [], 1, "", "Error: Profile 'splash' already exists\n"
        )
        _, env = self.command("hermes")
        self.assertEqual(env["HERMES_HOME"], str(home))
        config = yaml.safe_load((home / "config.yaml").read_text())
        self.assertEqual(config["model"]["default"], MODEL)

    def test_pi_launch_adds_the_served_model_to_the_users_pi_models(self):
        argv, env = self.command("pi", env={"PATH": "/bin"})
        self.assertEqual(argv, ["/bin/pi", "--provider", "splash", "--model", MODEL])
        self.assertEqual(env, {"PATH": "/bin"})
        self.assertEqual(
            json.loads(self.pi_models.read_text()),
            {
                "providers": {
                    "splash": {
                        "baseUrl": "http://127.0.0.1:8000/v1",
                        "api": "openai-completions",
                        "apiKey": "local",
                        "models": [
                            {
                                "id": MODEL,
                                "reasoning": True,
                                "thinkingLevelMap": {"off": "none"},
                                "input": ["text", "image"],
                                "contextWindow": 102400,
                                "maxTokens": 32768,
                            }
                        ],
                    }
                }
            },
        )
        agent = self.pi_models.parent
        self.assertEqual(agent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(self.pi_models.stat().st_mode & 0o777, 0o600)
        self.assertEqual([path.name for path in agent.iterdir()], ["models.json"])

    def test_pi_s_model_says_what_the_server_does(self):
        for reasoning, levels in (
            (
                {"thinks": True, "efforts": ["low", "xhigh"], "default": "xhigh"},
                {"off": "none", "low": "low", "xhigh": "xhigh"},
            ),
            (
                {
                    "thinks": True,
                    "efforts": ["low", "high"],
                    "default": "high",
                    "off": False,
                },
                {"off": None, "low": "low", "high": "high"},
            ),
            ({"thinks": False, "efforts": [], "default": None}, {"off": "none"}),
        ):
            model = self.pi_model(reasoning=reasoning)
            self.assertEqual(model["thinkingLevelMap"], levels)
            self.assertNotIn("compat", model)
        self.assertEqual(
            self.pi_model(later_system=True)["compat"],
            {"supportsMidConvoSystemMessages": True},
        )

    def test_pi_models_follow_the_agent_directory_setting(self):
        self.command("pi", env={"PI_CODING_AGENT_DIR": "~/custom agent"})
        path = self.home / "custom agent/models.json"
        self.assertEqual(
            json.loads(path.read_text())["providers"]["splash"]["models"][0]["id"],
            MODEL,
        )
        self.assertFalse(self.pi_models.exists())

    def test_pi_update_replaces_only_the_splash_provider(self):
        agent = self.pi_models.parent
        agent.mkdir(parents=True)
        other = {"baseUrl": "http://other/v1", "models": [{"id": "keep"}]}
        self.pi_models.write_text(
            json.dumps(
                {
                    "providers": {"other": other, "splash": {"baseUrl": "stale"}},
                    "future": {"keep": True},
                }
            )
        )
        for name in ("settings.json", "auth.json"):
            (agent / name).write_text('{"keep": true}')
        self.command("pi")
        self.command("pi", context=262144, model="mlx-community/Qwen3.8-27B-4bit")
        config = json.loads(self.pi_models.read_text())
        self.assertEqual(config["providers"]["other"], other)
        self.assertEqual(config["future"], {"keep": True})
        splash = config["providers"]["splash"]
        self.assertEqual(splash["baseUrl"], "http://127.0.0.1:8000/v1")
        self.assertEqual(
            [(m["id"], m["contextWindow"], m["maxTokens"]) for m in splash["models"]],
            [("mlx-community/Qwen3.8-27B-4bit", 262144, 32768)],
        )
        for name in ("settings.json", "auth.json"):
            self.assertEqual((agent / name).read_text(), '{"keep": true}')
        self.assertEqual(
            {path.name for path in agent.iterdir()},
            {"models.json", "settings.json", "auth.json"},
        )

    def test_invalid_pi_models_are_not_overwritten(self):
        self.pi_models.parent.mkdir(parents=True)
        not_json = "Pi's models.json is not plain JSON"
        invalid = "Invalid Pi models.json"
        for models, error in (
            (b"broken", not_json),
            # Pi reads comments and trailing commas; a rewrite would drop them.
            (b'{"providers": {}} // mine\n', not_json),
            (b'{"providers": {},}\n', not_json),
            (b"\xff", not_json),
            (b"[]", invalid),
            (b"null", invalid),
            (b'{"providers": []}', invalid),
            (b'{"providers": null}', invalid),
        ):
            self.pi_models.write_bytes(models)
            with (
                self.subTest(models=models),
                self.assertRaisesRegex(clients.ClientError, error),
            ):
                self.command("pi")
            self.assertEqual(self.pi_models.read_bytes(), models)

    def test_pi_waits_for_another_launch_updating_its_models(self):
        # A launch for a server on another port holds the lock meanwhile.
        agent = self.pi_models.parent
        agent.mkdir(parents=True)
        other = os.open(agent, os.O_RDONLY)
        self.addCleanup(os.close, other)
        fcntl.flock(other, fcntl.LOCK_EX)
        launch = threading.Thread(target=self.command, args=("pi",))
        launch.start()
        launch.join(0.5)
        self.assertTrue(launch.is_alive())
        self.assertFalse(self.pi_models.exists())
        fcntl.flock(other, fcntl.LOCK_UN)
        launch.join(10)
        self.assertFalse(launch.is_alive())
        self.assertIn("splash", json.loads(self.pi_models.read_text())["providers"])

    def test_opencode_extends_the_users_inline_config(self):
        variants = {
            "low": {"reasoningEffort": "low", "temperature": 0.2},
            "xhigh": {"disabled": True},
            "brief": {"reasoningEffort": "none"},
        }
        user = {
            "permission": {"bash": "ask"},
            "mcp": {"test": {"type": "local"}},
            "compaction": {"auto": True, "reserved": 12000, "prune": False},
            # An agent's own model outranks the top-level one.
            "agent": {
                "build": {
                    "model": "splash/other",
                    "variant": "brief",
                    "prompt": "Mine",
                },
                "compaction": {"model": "other/cloud-model", "temperature": 0.2},
                "reviewer": {"model": "other/model", "prompt": "review"},
            },
            "provider": {
                "other": {"name": "Other"},
                "splash": {"models": {MODEL: {"variants": variants}}},
            },
        }
        original = {"OPENCODE_CONFIG_CONTENT": json.dumps(user), "CUSTOM": "kept"}
        before = dict(original)
        config = self.configured("opencode", env=original)
        self.assertEqual(original, before)
        for name in ("permission", "mcp", "compaction"):
            self.assertEqual(config[name], user[name])
        served = f"splash/{MODEL}"
        agents = config["agent"]
        for name in ("build", "plan", "general", "explore", "title", "compaction"):
            expected = user["agent"].get(name, {}) | {"model": served}
            self.assertEqual(agents[name], expected)
        self.assertEqual(agents["reviewer"], user["agent"]["reviewer"])
        self.assertEqual(config["provider"]["other"], user["provider"]["other"])
        model = config["provider"]["splash"]["models"][MODEL]
        self.assertEqual(
            model["variants"],
            {name: {"reasoningEffort": name} for name in ("none", "medium", "high")}
            | variants,
        )
        self.assertEqual(model["limit"]["context"], 102400)

    def test_opencode_reports_shared_input_output_budget(self):
        # The output allowance is a quarter of the window, from 1 to 32768.
        for context, output in ((3, 1), (4096, 1024), (262144, 32768)):
            with self.subTest(context=context):
                config = self.configured("opencode", context=context)
                self.assertEqual(
                    config["provider"]["splash"]["models"][MODEL]["limit"],
                    {"context": context, "input": context - output, "output": output},
                )
                self.assertNotIn("compaction", config)

    def test_clients_offer_the_served_input_modalities(self):
        for modalities in (["text", "image", "pdf"], ["text"]):
            vision = "image" in modalities
            with self.subTest(modalities=modalities):
                config = self.configured("opencode", input_modalities=modalities)
                model = config["provider"]["splash"]["models"][MODEL]
                self.assertIs(model["attachment"], vision)
                self.assertEqual(
                    model["modalities"], {"input": modalities, "output": ["text"]}
                )
                config = self.configured("hermes", input_modalities=modalities)
                self.assertIs(config["model"]["supports_vision"], vision)
                # Pi's schema has no PDF input.
                self.assertEqual(
                    self.pi_model(input_modalities=modalities)["input"], modalities[:2]
                )
        # Claude Code and Codex configurations declare no input modalities.
        for name in ("claude", "codex"):
            with self.subTest(name=name):
                self.assertEqual(
                    self.command(name), self.command(name, input_modalities=["text"])
                )

    def test_server_without_text_input_modalities_predates_the_launcher(self):
        for name in clients.INSTALL_URLS:
            for modalities in ([], ["image"], "text", [None], ["text", 3]):
                with self.subTest(name=name, modalities=modalities):
                    with self.assertRaisesRegex(clients.ClientError, "restart it"):
                        self.command(name, input_modalities=modalities)

    def test_invalid_opencode_inline_config_is_not_discarded(self):
        # Every object the launcher reads or extends must be one.
        for config in (
            "invalid",
            "[]",
            "null",
            '"text"',
            {"agent": []},
            {"agent": None},
            {"agent": {"plan": "custom"}},
            {"agent": {"compaction": []}},
            {"provider": []},
            {"provider": {"splash": []}},
            {"provider": {"splash": {"models": 1}}},
            {"provider": {"splash": {"models": {MODEL: []}}}},
            {"provider": {"splash": {"models": {MODEL: {"variants": None}}}}},
        ):
            value = config if isinstance(config, str) else json.dumps(config)
            with (
                self.subTest(config=value),
                self.assertRaisesRegex(clients.ClientError, "OPENCODE_CONFIG_CONTENT"),
            ):
                self.command("opencode", env={"OPENCODE_CONFIG_CONTENT": value})

    def test_opencode_two_requests_a_private_server_for_the_inline_config(self):
        # Its service never sees the environment; OpenCode 1 rejects the flag.
        other = "http://127.0.0.1:9999"
        for versions, args, expected in (
            ((2, 3), [], ["--standalone"]),
            ((None, 0, 1, True, "2", 1.5), [], []),
            ((2,), ["run", "A prompt"], ["run", "A prompt", "--standalone"]),
            (
                (2,),
                ["run", "--", "--server"],
                ["run", "--standalone", "--", "--server"],
            ),
            # The user's own choice of a server.
            *(
                ((2,), args, args)
                for args in (
                    ["--standalone"],
                    ["--server", other],
                    [f"--server={other}"],
                )
            ),
        ):
            for version in versions:
                with self.subTest(version=version, args=args):
                    argv, _ = self.command(
                        "opencode", client_version=version, client_args=list(args)
                    )
                    self.assertEqual(argv, ["/bin/opencode", *expected])

    def test_opencode_two_registers_the_splash_provider_in_the_v2_format(self):
        # OpenCode 2 reads "providers", not the legacy "provider".
        _, env = self.command(
            "opencode",
            client_version=2,
            reasoning={"thinks": True, "efforts": ["low", "high"], "default": "low"},
        )
        config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
        self.assertNotIn("provider", config)
        splash = config["providers"]["splash"]
        self.assertEqual(splash["package"], "@opencode/ai/providers/openai-compatible")
        self.assertEqual(splash["settings"]["baseURL"], "http://127.0.0.1:8000/v1")
        model = splash["models"][MODEL]
        self.assertEqual(
            model["capabilities"],
            {
                "tools": True,
                "input": ["text", "image", "pdf"],
                "output": ["text"],
                "reasoning": {
                    "supported": True,
                    "toggle": True,
                    "effort": ["none", "low", "high"],
                    "default": "low",
                },
            },
        )
        self.assertEqual(
            model["variants"],
            [
                {"id": effort, "settings": {"reasoningEffort": effort}}
                for effort in ("none", "low", "high")
            ],
        )
        self.assertEqual(
            model["limit"],
            {"context": 102400, "input": 102400 - 25600, "output": 25600},
        )

    def test_opencode_gui_config_writes_live_limits_into_the_global_config(self):
        # The desktop app reads the global file, so the provider is written
        # there with the served model's limits, leaving the rest untouched.
        config_dir = self.home / ".config/opencode"
        config_dir.mkdir(parents=True)
        config_path = config_dir / "opencode.jsonc"
        config_path.write_text(
            '{\n  // keep this comment\n  "model": "splash/old",\n'
            '  "providers": {\n    "other": {"name": "Other"}\n  }\n}\n'
        )
        with mock.patch.object(
            clients,
            "find_opencode_gui",
            return_value="/Applications/OpenCode.app/Contents/MacOS/OpenCode",
        ):
            gui, path = clients.configure_opencode_gui(
                {"HOME": self.home},
                "http://127.0.0.1:8000",
                MODEL,
                102400,
                input_modalities=["text", "image", "pdf"],
                reasoning={"thinks": True, "efforts": ["low"], "default": "low"},
            )
        self.assertEqual(path, config_path)
        self.assertEqual(gui, "/Applications/OpenCode.app/Contents/MacOS/OpenCode")
        text = config_path.read_text()
        self.assertIn("// keep this comment", text)
        self.assertIn('"name": "Other"', text)
        self.assertIn(f'"model": "splash/{MODEL}"', text)
        self.assertNotIn("splash/old", text)
        self.assertIn('"context": 102400', text)
        self.assertIn('"input": 76800', text)
        self.assertIn('"output": 25600', text)
        self.assertTrue((config_dir / "opencode.jsonc.splash-bak").exists())
        # A second write with the same report changes nothing.
        with mock.patch.object(clients, "find_opencode_gui", return_value=gui):
            clients.configure_opencode_gui(
                {"HOME": self.home},
                "http://127.0.0.1:8000",
                MODEL,
                102400,
                input_modalities=["text", "image", "pdf"],
                reasoning={"thinks": True, "efforts": ["low"], "default": "low"},
            )
        self.assertEqual(config_path.read_text(), text)

    def test_major_version_reads_a_client_version_output(self):
        for text, expected in (
            ("1.18.31\n", 1),
            ("opencode v2.0.12-beta.1\n", 2),
            ("opencode 10.0.1 (build 7)\n", 10),
            ("", None),
            ("unknown\n", None),
            ("2\n", None),
            ("warning: requires macOS 26.4\n", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(clients.major_version(text), expected)

    def test_version_probe_parses_client_output_and_fails_closed(self):
        def completed(stdout, returncode=0):
            return subprocess.CompletedProcess(
                ["opencode", "--version"], returncode, stdout=stdout, stderr=""
            )

        for stdout, expected in (("opencode v2.0.12\n", 2), ("unknown\n", None)):
            with self.subTest(stdout=stdout):
                with mock.patch.object(
                    clients.subprocess, "run", return_value=completed(stdout)
                ) as run:
                    self.assertEqual(
                        clients.probe_major_version("/bin/opencode"), expected
                    )
                self.assertEqual(run.call_args.args[0], ["/bin/opencode", "--version"])
        with mock.patch.object(
            clients.subprocess, "run", return_value=completed("2.0.12", 1)
        ):
            self.assertIsNone(clients.probe_major_version("/bin/opencode"))
        for error in (
            FileNotFoundError,
            PermissionError,
            subprocess.TimeoutExpired(cmd="opencode", timeout=5),
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"),
        ):
            with (
                self.subTest(error=error),
                mock.patch.object(clients.subprocess, "run", side_effect=error),
            ):
                self.assertIsNone(clients.probe_major_version("/bin/opencode"))

    def test_hermes_profile_preserves_preferences_and_sessions_on_model_change(self):
        home = self.hermes_root / "profiles/splash"
        path = home / "config.yaml"
        self.command("hermes")
        user = {
            "display": {"interface": "tui"},
            "agent": {"system_prompt": "用中文回答"},
        }
        config = yaml.safe_load(path.read_text()) | user
        config["model"]["reasoning_effort"] = "low"
        path.write_text(yaml.safe_dump(config, allow_unicode=True))
        (home / "state.db").write_bytes(b"session data")
        other = "mlx-community/Qwen3.8-27B-4bit"
        changed = self.configured("hermes", context=262144, model=other)
        self.create.assert_called_once()
        model = changed.pop("model")
        self.assertEqual(changed, user)
        self.assertIn("  system_prompt: 用中文回答\n", path.read_text())
        self.assertEqual(
            {name: model[name] for name in ("default", "context_length", "max_tokens")},
            {"default": other, "context_length": 262144, "max_tokens": 32768},
        )
        self.assertEqual(model["reasoning_effort"], "low")
        self.assertEqual((home / "state.db").read_bytes(), b"session data")
        self.assertEqual({p.name for p in home.iterdir()}, {"state.db", "config.yaml"})
        # An empty profile, or one of other settings alone, is configured from scratch.
        for profile, kept in (
            ("", {}),
            ("~\n", {}),
            ("model:\n", {}),
            ("a: {}\n", {"a": {}}),
        ):
            path.write_text(profile)
            with self.subTest(profile=profile):
                configured = self.configured("hermes")
                self.assertEqual(configured.pop("model")["default"], MODEL)
                self.assertEqual(configured, kept)

    def test_invalid_hermes_profile_is_not_overwritten(self):
        home = self.hermes_root / "profiles/splash"
        home.mkdir(parents=True)
        path = home / "config.yaml"
        for profile in (
            b"model: broken\n",
            b"model: false\n",
            b"- a list\n",
            b"model: [\n",
            b"created: 2026-13-01\n",
            b"\xff\n",
        ):
            path.write_bytes(profile)
            with (
                self.subTest(profile=profile),
                self.assertRaisesRegex(clients.ClientError, "Invalid Hermes profile"),
            ):
                self.command("hermes")
            self.assertEqual(path.read_bytes(), profile)

    def test_failed_profile_replacement_keeps_the_previous_profile(self):
        home = self.hermes_root / "profiles/splash"
        home.mkdir(parents=True)
        path = home / "config.yaml"
        path.write_text("display: {interface: tui}\n")
        with (
            mock.patch.object(Path, "replace", side_effect=OSError("disk full")),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            self.command("hermes")
        self.assertEqual(path.read_text(), "display: {interface: tui}\n")
        self.assertEqual(list(home.iterdir()), [path])

    def test_a_configuration_is_rewritten_in_place(self):
        """Through a symbolic link, and with its mode."""
        dotfiles = self.home / "dotfiles"
        dotfiles.mkdir()
        for name, path in (
            ("hermes", self.hermes_root / "profiles/splash/config.yaml"),
            ("pi", self.pi_models),
        ):
            with self.subTest(client=name):
                own = dotfiles / name
                own.write_text("{}")
                own.chmod(0o640)
                path.parent.mkdir(parents=True)
                path.symlink_to(own)
                configured = self.configured(name)
                self.assertTrue(path.is_symlink())
                self.assertEqual(yaml.safe_load(own.read_text()), configured)
                self.assertIn(MODEL, own.read_text())
                self.assertEqual(own.stat().st_mode & 0o777, 0o640)
        self.assertEqual({path.name for path in dotfiles.iterdir()}, {"hermes", "pi"})

    def test_no_client_filters_tools_bypasses_permissions_or_changes_cwd(self):
        cwd = Path.cwd()
        for name in clients.INSTALL_URLS:
            with self.subTest(name=name):
                argv, env = self.command(name, env={"USER_SETTING": "keep"})
                self.assertEqual(env["USER_SETTING"], "keep")
                self.assertNotRegex(
                    " ".join(argv),
                    "--tools|--toolsets|skip-permissions|bypassPermissions|--bare|"
                    "--safe-mode|--system-prompt",
                )
        self.assertEqual(Path.cwd(), cwd)

    def test_codex_combines_user_and_launcher_config_before_subcommands(self):
        for prefix in (
            [],
            ["exec"],
            ["resume", "--last"],
            ["exec", "resume", "id"],
            ["review"],
            ["exec", "review"],
        ):
            for flag in (
                ["-c", 'model_reasoning_effort="low"'],
                ["--config", 'model_reasoning_effort="low"'],
                ['--config=model_reasoning_effort="low"'],
                ['-cmodel_reasoning_effort="low"'],
                ['-c=model_reasoning_effort="low"'],
            ):
                with self.subTest(prefix=prefix, flag=flag):
                    args = [*prefix, *flag, "a prompt with -c and --config words"]
                    argv, _ = self.command("codex", client_args=args)
                    self.assertEqual(argv[-len(prefix) - 1 :], [*prefix, args[-1]])
                    self.assertLess(
                        argv.index('model_provider="splash"'),
                        argv.index('model_reasoning_effort="low"'),
                    )
                    self.assertNotIn("-c", argv[-len(prefix) - 1 :])
                    self.assertEqual(args, [*prefix, *flag, args[-1]])

    def test_codex_preserves_config_precedence_and_literal_arguments(self):
        argv, _ = self.command(
            "codex",
            client_args=[
                "-c",
                "model_auto_compact_token_limit=18000",
                "exec",
                "-c",
                "model_auto_compact_token_limit=24000",
                "--",
                "-c",
                "literal",
            ],
        )
        values = [
            argv[index + 1] for index, value in enumerate(argv[:-4]) if value == "-c"
        ]
        self.assertEqual(
            [
                value
                for value in values
                if value.startswith("model_auto_compact_token_limit=")
            ],
            [
                "model_auto_compact_token_limit=92160",
                "model_auto_compact_token_limit=18000",
                "model_auto_compact_token_limit=24000",
            ],
        )
        self.assertEqual(argv[-4:], ["exec", "--", "-c", "literal"])
        with self.assertRaisesRegex(clients.ClientError, "requires a config override"):
            self.command("codex", client_args=["exec", "-c"])


class ClientLifecycleTests(unittest.TestCase):
    def setUp(self):
        # A server of this Mac's own must not show.
        runtime = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(launcher, "RUNTIME_DIR", runtime))

    @contextmanager
    def ready_server(self, client, context=102400, model=None, status=None):
        """Serve model from a ready server reporting status; yields the patched exec."""
        if model is None:
            model = {
                "id": MODEL,
                "owned_by": "splash",
                "input_modalities": ["text", "image", "pdf"],
            }
        # Pi's models.json and the Hermes root are in the home directory.
        with (
            tempfile.TemporaryDirectory() as home,
            mock.patch.dict(os.environ, {"HOME": home}),
            mock.patch.object(
                clients.subprocess, "run", side_effect=hermes_profile_create
            ),
            mock.patch.object(
                clients, "find_executable", return_value=f"/bin/{client}"
            ),
            mock.patch.object(
                launcher,
                "_request_json",
                side_effect=lambda path, **_: {
                    "/v1/models": {"data": [{"context_length": context, **model}]},
                    "/status": status,
                }[path],
            ),
            mock.patch.object(launcher.os, "execvpe") as execute,
            mock.patch("sys.stdout", io.StringIO()),
        ):
            os.environ.pop("HERMES_HOME", None)
            yield execute

    def test_clients_remove_only_one_leading_separator(self):
        for name in clients.INSTALL_URLS:
            with self.subTest(name=name):
                args = launcher.parse_args([name, "--", "--", "-c", "literal"])
                self.assertEqual(args.client_args, ["--", "-c", "literal"])

    def test_serve_keeps_strict_argument_validation(self):
        for payload in (["--resume"], ["--", "--resume"], ["claude", "--resume"]):
            with (
                self.subTest(payload=payload),
                mock.patch("sys.stderr", io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                launcher.parse_args(["serve", "--model", "community/model", *payload])
            self.assertEqual(error.exception.code, 2)

    def test_splash_help_does_not_require_a_server(self):
        for arguments in (["--help"], ["serve", "--help"]):
            with (
                self.subTest(arguments=arguments),
                mock.patch.object(launcher, "_request_json") as request,
                mock.patch("sys.stdout", io.StringIO()),
                self.assertRaises(SystemExit) as result,
            ):
                launcher.main(arguments)
            self.assertEqual(result.exception.code, 0)
            request.assert_not_called()

    def test_the_launch_lines_come_before_the_clients_output(self):
        # The client replaces the launcher, whose lines are written before.
        with tempfile.TemporaryDirectory() as directory:
            client = Path(directory) / "claude"
            client.write_text("#!/bin/sh\necho client\n")
            client.chmod(0o755)
            program = "\n".join(
                (
                    "from unittest import mock",
                    "from install import launcher",
                    "model = {'id': 'm', 'owned_by': 'splash', 'context_length': 8192}",
                    "listing = {'data': [{**model, 'input_modalities': ['text']}]}",
                    "with mock.patch.object(launcher, '_request_json') as request:",
                    "    request.return_value = listing",
                    "    launcher.main(['claude'])",
                )
            )
            result = subprocess.run(
                [sys.executable, "-c", program],
                cwd=launcher.ROOT,
                env={**os.environ, "PATH": f"{directory}:/usr/bin:/bin"},
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertEqual(
            result.stdout.splitlines(),
            [
                "Starting claude: m · 8,192 context tokens",
                "Claude hosted WebSearch is unavailable. "
                "WebFetch, local tools and MCP are unchanged.",
                "client",
            ],
            result.stderr,
        )

    def test_a_stalled_console_holds_up_the_clients_launch_1_s_at_most(self):
        # The launcher's stdout is a full pipe that nobody reads.
        unread, written, filler = full_pipe()
        self.addCleanup(os.close, unread)
        with tempfile.TemporaryDirectory() as directory:
            client = Path(directory) / "claude"
            client.write_text("#!/bin/sh\nexit 7\n")
            client.chmod(0o755)
            elapsed = Path(directory) / "elapsed"
            program = "\n".join(
                (
                    "import os, time",
                    "from unittest import mock",
                    "from install import launcher",
                    "model = {'id': 'm', 'owned_by': 'splash', 'context_length': 8192}",
                    "listing = {'data': [{**model, 'input_modalities': ['text']}]}",
                    "execute = os.execvpe",
                    "def timed(*arguments):",
                    f"    with open({str(elapsed)!r}, 'w') as seconds:",
                    "        seconds.write(str(time.monotonic() - started))",
                    "    execute(*arguments)",
                    "with (",
                    "    mock.patch.object(launcher, '_request_json', return_value=listing),",
                    "    mock.patch.object(os, 'execvpe', timed),",
                    "):",
                    "    started = time.monotonic()",
                    "    launcher.main(['claude'])",
                )
            )
            try:
                result = subprocess.run(
                    [sys.executable, "-c", program],
                    cwd=launcher.ROOT,
                    env={**os.environ, "PATH": f"{directory}:/usr/bin:/bin"},
                    stdout=written,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=10,
                )
            finally:
                os.close(written)
            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertLess(float(elapsed.read_text()), 3.0)
        held = b""
        while chunk := os.read(unread, 65536):
            held += chunk
        self.assertEqual(held, b"x" * filler)

    def test_missing_client_is_checked_before_connection(self):
        with (
            mock.patch.object(clients.shutil, "which", return_value=None),
            mock.patch.object(launcher, "_request_json") as request,
            mock.patch("sys.stderr", io.StringIO()) as error,
        ):
            self.assertEqual(launcher.main(["claude"]), 1)
        request.assert_not_called()
        console_written()
        self.assertIn("claude is not installed", error.getvalue())

    def test_ready_server_is_source_of_model_and_context(self):
        for context, separator in product((102400, 262144), ([], ["--"])):
            with (
                self.subTest(context=context, separator=separator),
                self.ready_server("codex", context=context) as execute,
            ):
                launcher.main(
                    [
                        "codex",
                        *separator,
                        "exec",
                        "-c",
                        'model_reasoning_effort="low"',
                        "hello",
                    ]
                )
            argv = execute.call_args.args[1]
            self.assertEqual(argv[1:3], ["-c", f'model="{MODEL}"'])
            self.assertIn(f"model_context_window={context}", argv)
            self.assertLess(
                argv.index('model_reasoning_effort="low"'), argv.index("exec")
            )
            self.assertEqual(argv[-2:], ["exec", "hello"])

    def test_pi_learns_from_the_server_whether_it_renders_later_system_messages(
        self,
    ):
        for later_system, compat in (
            ("native", True),
            ("patched", True),
            ("unsupported", False),
            ({"default": "native", "tool_use": "patched"}, True),
            ({"default": "native", "tool_use": "unsupported"}, False),
            (None, False),
        ):
            status = (
                None
                if later_system is None
                else {"chat_template": {"later_system": later_system}}
            )
            with (
                self.subTest(later_system=later_system),
                self.ready_server("pi", status=status),
            ):
                launcher.main(["pi"])
                path = Path(os.environ["HOME"]) / ".pi/agent/models.json"
                (model,) = json.loads(path.read_text())["providers"]["splash"]["models"]
            self.assertEqual("compat" in model, compat)

    def test_opencode_launch_probes_the_installed_version(self):
        for version, expected in (
            (2, ["/bin/opencode", "--standalone"]),
            (1, ["/bin/opencode"]),
            (None, ["/bin/opencode"]),
        ):
            with (
                self.subTest(version=version),
                mock.patch.object(
                    clients, "probe_major_version", return_value=version
                ) as probe,
                self.ready_server("opencode") as execute,
            ):
                launcher.main(["opencode"])
            self.assertEqual(execute.call_args.args[1], expected)
            probe.assert_called_once_with("/bin/opencode")

    def test_version_probe_is_scoped_to_opencode(self):
        for name in ("claude", "codex", "hermes"):
            with (
                self.subTest(name=name),
                mock.patch.object(clients, "probe_major_version") as probe,
                self.ready_server(name) as execute,
            ):
                launcher.main([name])
            execute.assert_called_once()
            probe.assert_not_called()

    def test_unready_server_never_launches_or_downloads(self):
        for payload in ([], ["--help"]):
            with (
                self.subTest(payload=payload),
                mock.patch.object(
                    clients, "find_executable", return_value="/bin/claude"
                ),
                mock.patch.object(launcher, "_request_json", return_value=None),
                mock.patch.object(launcher, "_ensure_installed") as install,
                mock.patch.object(launcher.os, "execvpe") as execute,
                mock.patch("sys.stderr", io.StringIO()) as error,
            ):
                self.assertEqual(launcher.main(["claude", *payload]), 1)
            console_written()
            self.assertIn("splash serve", error.getvalue())
            execute.assert_not_called()
            install.assert_not_called()

    def test_unidentified_server_never_launches_client(self):
        for catalog in (
            {},
            {"data": None},
            {"data": []},
            {"data": [{"id": "other", "owned_by": "other", "context_length": 1}]},
            {"data": [{"id": MODEL, "owned_by": "splash"}]},
            {"data": [{"id": MODEL, "owned_by": "splash", "context_length": 0}]},
        ):
            with (
                self.subTest(catalog=catalog),
                mock.patch.object(
                    clients, "find_executable", return_value="/bin/codex"
                ),
                mock.patch.object(launcher, "_request_json", return_value=catalog),
                mock.patch.object(launcher.os, "execvpe") as execute,
                mock.patch("sys.stderr", io.StringIO()),
            ):
                self.assertEqual(launcher.main(["codex"]), 1)
            execute.assert_not_called()


@unittest.skipUnless(
    os.environ.get("SPLASH_OPENCODE_BINARY"),
    "set SPLASH_OPENCODE_BINARY for private-server configuration test",
)
class InstalledOpenCodeTests(unittest.TestCase):
    def test_private_server_configuration_is_isolated_from_the_existing_service(self):
        binary = str(Path(os.environ["SPLASH_OPENCODE_BINARY"]).resolve())
        version = clients.probe_major_version(binary)
        self.assertIsNotNone(version)
        if version < 2:
            self.skipTest("private servers require OpenCode 2")
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            environment = {"PATH": os.environ["PATH"]}
            for name in ("config", "data", "cache", "state"):
                environment[f"XDG_{name.upper()}_HOME"] = str(work / name)
            (work / "tmp").mkdir()
            environment["TMPDIR"] = str(work / "tmp")

            def run(argv, env):
                result = subprocess.run(
                    argv,
                    cwd=work,
                    env=env,
                    capture_output=True,
                    text=True,
                    stdin=subprocess.DEVNULL,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout

            query = [binary, "api", "GET", "/api/config"]
            model = "mlx-community/Qwen3.8-27B-4bit"
            argv, configured = clients.command(
                "opencode",
                binary,
                "http://127.0.0.1:18997",
                model,
                102400,
                environment,
                client_version=version,
                client_args=query[1:],
                input_modalities=["text", "image", "pdf"],
            )
            try:
                run([binary, "service", "start"], environment)
                before = json.loads(run(query, environment))
                self.assertEqual(json.loads(run(query, configured)), before)
                sources = json.loads(run(argv, configured))
                info = next(
                    source["info"]
                    for source in sources
                    if source.get("type") == "document"
                    and "splash" in source["info"].get("providers", {})
                )
                self.assertEqual(
                    info["model"], {"providerID": "splash", "model": model}
                )
                self.assertEqual(
                    info["providers"]["splash"]["settings"]["baseURL"],
                    "http://127.0.0.1:18997/v1",
                )
                self.assertEqual(json.loads(run(query, environment)), before)
            finally:
                run([binary, "service", "stop"], environment)


@unittest.skipUnless(
    os.environ.get("SPLASH_CODEX_BINARY"),
    "set SPLASH_CODEX_BINARY for CLI routing test",
)
class InstalledCodexTests(unittest.TestCase):
    def test_truncated_response_has_a_bounded_client_outcome(self):
        from dev.tests.server_fixtures import FakeRuntime, Harness, Plan

        # The installed client is real; a length stop keeps the test free of model text.
        runtime = FakeRuntime(*(Plan([[4]], reason="length") for _ in range(32)))
        harness = Harness(runtime, max_context=131072, timeout=60)
        self.addCleanup(harness.close)
        base_url = f"http://127.0.0.1:{harness.server.server_port}"
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "codex").mkdir()
            environment = {
                key: os.environ[key]
                for key in ("PATH", "HOME", "TMPDIR")
                if key in os.environ
            }
            environment.update(
                CODEX_HOME=str(work / "codex"),
                HTTP_PROXY=base_url,
                HTTPS_PROXY=base_url,
                ALL_PROXY=base_url,
                NO_PROXY="127.0.0.1,localhost",
            )
            argv, environment = clients.command(
                "codex",
                os.environ["SPLASH_CODEX_BINARY"],
                base_url,
                "test-model",
                131072,
                environment,
                input_modalities=["text", "image", "pdf"],
                client_args=[
                    "exec",
                    "--ignore-user-config",
                    "--ignore-rules",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "--json",
                    "-c",
                    'cli_auth_credentials_store="ephemeral"',
                    "-c",
                    "model_providers.splash.stream_max_retries=1",
                    "-",
                ],
            )
            process = subprocess.Popen(
                argv,
                cwd=work,
                env=environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = process.communicate(
                    "Reply with a long paragraph, without tools.\n", timeout=45
                )
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.communicate(timeout=5)
            self.assertTrue(runtime.requests, stderr[-2000:])
            self.assertLess(
                len(runtime.requests),
                32,
                "client exhausted the bounded truncation fixture",
            )
            # Codex names no output limit: a request may use all its prompt leaves.
            for request in runtime.requests:
                self.assertEqual(
                    request.frame.logical_max_output_tokens,
                    131072 - len(request.frame.prompt_tokens),
                )
            rows = [
                json.loads(line) for line in stdout.splitlines() if line.startswith("{")
            ]
            failed = [row for row in rows if row.get("type") == "turn.failed"]
            completed = [row for row in rows if row.get("type") == "turn.completed"]
            self.assertTrue(failed or completed, stdout + stderr[-2000:])
            if failed:
                # Clients surface incomplete as an error, or accept the partial turn.
                self.assertIn("max_output_tokens", json.dumps(failed))
                self.assertNotEqual(process.returncode, 0)
            else:
                self.assertEqual(process.returncode, 0, stderr[-2000:])
            self.assertEqual(runtime.pending_count, 0)

    def test_config_overrides_keep_requests_on_the_local_provider(self):
        requests, external = [], []
        received = threading.Event()

        class Recorder(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers.get("Authorization"), body))
                payload = json.dumps(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": "routing test complete",
                        }
                    }
                ).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                received.set()

            def do_CONNECT(self):
                external.append(self.path)
                self.send_error(503)

            def do_GET(self):
                self.send_error(404)

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "codex").mkdir()
            (work / "state").mkdir()
            (work / "logs").mkdir()
            subprocess.run(["git", "init", "-q", str(work)], check=True)
            (work / "example.py").write_text("value = 42\n")
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(thread.join)
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            base_url = f"http://127.0.0.1:{server.server_port}"
            env = {
                key: os.environ[key]
                for key in ("PATH", "HOME", "TMPDIR")
                if key in os.environ
            }
            env.update(
                CODEX_HOME=str(work / "codex"),
                HTTP_PROXY=base_url,
                HTTPS_PROXY=base_url,
                ALL_PROXY=base_url,
                NO_PROXY="127.0.0.1,localhost",
                OPENAI_BASE_URL=base_url + "/v1",
            )
            flags = [
                "--ignore-user-config",
                "--ignore-rules",
                "--ephemeral",
                "--skip-git-repo-check",
                "--sandbox",
                "workspace-write",
                "-C",
                str(work),
            ]
            isolation = [
                "-c",
                'cli_auth_credentials_store="ephemeral"',
                "-c",
                "sqlite_home=" + json.dumps(str(work / "state")),
                "-c",
                "log_dir=" + json.dumps(str(work / "logs")),
            ]
            cases = [
                [*isolation, "exec", *flags, "-"],
                ["exec", *flags, *isolation, "-"],
                [
                    "exec",
                    *flags,
                    *isolation,
                    '--config=model_reasoning_effort="low"',
                    "-",
                ],
                ["exec", *flags, "review", "--uncommitted", *isolation],
                [
                    "exec",
                    *flags,
                    *isolation,
                    "--",
                    "Reply OK; -c is literal prompt text.",
                ],
            ]
            for args in cases:
                with self.subTest(args=args):
                    requests.clear()
                    external.clear()
                    received.clear()
                    argv, environment = clients.command(
                        "codex",
                        os.environ["SPLASH_CODEX_BINARY"],
                        base_url,
                        MODEL,
                        102400,
                        env,
                        input_modalities=["text", "image", "pdf"],
                        client_args=args,
                    )
                    with (
                        tempfile.TemporaryFile(mode="w+") as prompt,
                        tempfile.TemporaryFile(mode="w+") as output,
                        tempfile.TemporaryFile(mode="w+") as error,
                    ):
                        prompt.write("Reply OK without tools.\n")
                        prompt.seek(0)
                        process = subprocess.Popen(
                            argv,
                            stdin=prompt,
                            stdout=output,
                            stderr=error,
                            cwd=work,
                            env=environment,
                            start_new_session=True,
                        )
                        try:
                            # A fresh state directory initializes Codex's databases.
                            received.wait(45)
                        finally:
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            process.wait(timeout=5)
                        error.seek(0)
                        stderr = error.read()
                    self.assertTrue(requests, stderr[-2000:])
                    # Metadata probes may run, but the provider stays local.
                    self.assertNotIn("api.openai.com:443", external)
                    self.assertIn("provider: splash", stderr)
                    for path, authorization, body in requests:
                        self.assertEqual(path, "/v1/responses")
                        self.assertEqual(authorization, "Bearer local")
                        self.assertEqual(body["model"], MODEL)
                        self.assertFalse(
                            any(
                                tool["type"].startswith("web_search")
                                for tool in body.get("tools", [])
                            )
                        )


@unittest.skipUnless(
    os.environ.get("SPLASH_PI_BINARY"), "set SPLASH_PI_BINARY for Pi HTTP test"
)
class InstalledPiTests(unittest.TestCase):
    def test_text_tools_and_session_resume_against_splash_http(self):
        from dev.tests.agent_real import events, executed_commands
        from dev.tests.server_fixtures import (
            FakeRuntime,
            FakeTokenizer,
            Harness,
            Plan,
            byte_backend,
        )

        # The installed client is real; the runtime answers with a tool call, then text.
        tokenizer = FakeTokenizer()
        tokenizer.fragments[5] = (
            "<tool_call>\n<function=bash>\n<parameter=command>\n"
            "printf 'pi-tool-ok'\n</parameter>\n</function>\n</tool_call>\n"
        )
        tokenizer.backend_tokenizer = byte_backend(tokenizer.fragments)
        runtime = FakeRuntime(Plan([[5]]), Plan([[4]]), Plan([[26, 4]]))
        # A key Pi would run as a command or expand if it were saved.
        api_key = "!test-$" + secrets.token_hex(16)
        harness = Harness(
            runtime,
            tokenizer=tokenizer,
            max_context=131072,
            timeout=60,
            api_key=api_key,
        )
        self.addCleanup(harness.close)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            environment = {
                key: os.environ[key] for key in ("PATH", "TMPDIR") if key in os.environ
            }
            environment.update(
                HOME=directory,
                PI_CODING_AGENT_DIR=str(work / "pi"),
                PI_OFFLINE="1",
                PI_TELEMETRY="0",
                SPLASH_API_KEY=api_key,
            )
            argv, environment = clients.command(
                "pi",
                os.environ["SPLASH_PI_BINARY"],
                f"http://127.0.0.1:{harness.server.server_port}",
                "test-model",
                131072,
                environment,
                input_modalities=["text", "image", "pdf"],
                client_args=[
                    "--print",
                    "--mode",
                    "json",
                    "--no-extensions",
                    "--no-skills",
                    "--no-prompt-templates",
                    "--no-themes",
                    "--no-context-files",
                    "--thinking",
                    "off",
                ],
            )
            self.assertNotIn(api_key, (work / "pi/models.json").read_text())
            session = None
            for thinking in ("off", "low"):
                result = subprocess.run(
                    [
                        *argv[:-1],
                        thinking,
                        *(["--session", session] if session else []),
                    ],
                    input="Reply briefly.\n",
                    cwd=work,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=45,
                )
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, 0, output)
                parsed = events(result.stdout)
                header = next(e for e in parsed if e.get("type") == "session")
                if session:
                    self.assertEqual(header["id"], session)
                session = header["id"]
                messages = [
                    e["message"]
                    for e in parsed
                    if e.get("type") == "message_end"
                    and e.get("message", {}).get("role") == "assistant"
                ]
                self.assertTrue(messages, output)
                self.assertEqual(messages[-1]["stopReason"], "stop", output)
                self.assertIn(
                    "plain answer",
                    [c.get("text", "").strip() for c in messages[-1]["content"]],
                    output,
                )
                if thinking == "off":
                    self.assertEqual(
                        executed_commands("pi", parsed), ["printf 'pi-tool-ok'"]
                    )
            self.assertEqual(len(runtime.requests), 3)
            # Thinking off reaches the template as reasoning_effort "none".
            self.assertEqual(
                [options["enable_thinking"] for _, options in tokenizer.templates],
                [False, False, True],
            )


if __name__ == "__main__":
    unittest.main()

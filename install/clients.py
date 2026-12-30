"""Launch installed coding clients against one ready local server: connection and model
settings alone, never their tools, prompts or permissions."""

import fcntl
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import urllib.parse
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from server import serve_options

INSTALL_URLS = {
    "claude": "https://code.claude.com/docs/en/overview",
    "opencode": "https://opencode.ai/docs/",
    "codex": "https://developers.openai.com/codex/cli/",
    "hermes": "https://hermes-agent.nousresearch.com/docs/getting-started/installation/",
    "pi": "https://pi.dev/",
}
# The output of one response for OpenCode, Pi and Hermes, as Qwen recommends for most
# queries; in a smaller window, at most a quarter of it (_Server.response_tokens).
CLIENT_RESPONSE_TOKENS = 32768
# From this context on Codex keeps 64,000 tokens of the user's messages, not 20,000.
CODEX_COMPACTION_CONTEXT = 200_000
OPENCODE_AGENTS = ("build", "plan", "general", "explore", "title", "compaction")
OPENCODE_EFFORTS = ("none", "low", "medium", "high", "xhigh")
OPENCODE_CONFIG_ERROR = "OPENCODE_CONFIG_CONTENT must be a JSON object"
# How a client names loopback, where the server is.
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
# The variables that name a proxy, in either case.
PROXY_VARIABLES = ("http_proxy", "https_proxy", "all_proxy")


class ClientError(RuntimeError):
    pass


@dataclass(frozen=True)
class _Server:
    """The ready local server a client connects to."""

    base_url: str
    model: str
    context: int
    input_modalities: list
    api_key: str
    # Whether the server renders a system message after the conversation's
    # first in place, as /status chat_template.later_system reports it.
    later_system: bool = False
    # The server's reasoning metadata as /v1/models reports it: {"thinks": bool,
    # "efforts": [str], "default": str | None, "off": bool | None}, `off` False where
    # thinking cannot be turned off; None where the server reports none.
    reasoning: dict | None = None

    @property
    def endpoint(self):
        return self.base_url + "/v1"

    @property
    def response_tokens(self):
        """CLIENT_RESPONSE_TOKENS, or a quarter of a smaller window: OpenCode and Hermes
        reserve it out of the input they compact at."""
        return min(CLIENT_RESPONSE_TOKENS, max(1, self.context // 4))

    @property
    def name(self):
        """splash for the default port and splash-<port> for another, so a
        client's session keeps the server it was started for."""
        port = urllib.parse.urlsplit(self.base_url).port
        return "splash" if port == serve_options.DEFAULT_PORT else f"splash-{port}"


def find_executable(name):
    path = shutil.which(name)
    if path is None:
        raise ClientError(
            f"{name} is not installed or is not on PATH. "
            f"Install it first: {INSTALL_URLS[name]}"
        )
    return path


def major_version(text):
    """The major version a client's --version output names; None if none."""
    match = re.match(
        r"(?:opencode\s+)?v?(\d+)\.\d+(?:\.\d+)?(?:[-+\s]|$)",
        text.strip(),
    )
    return int(match.group(1)) if match else None


def probe_major_version(path):
    """The major version of an installed client; None if probing fails."""
    try:
        result = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if result.returncode:
        return None
    return major_version(result.stdout)


def command(
    name,
    path,
    base_url,
    model,
    context,
    environment=None,
    *,
    input_modalities,
    client_args=(),
    client_version=None,
    hermes_profile=None,
    later_system=False,
    reasoning=None,
):
    """Return argv and a private environment, never the caller's own; later_system: the
    server renders a later system message in place."""
    if not isinstance(model, str) or not model:
        raise ClientError("The server did not report a model name")
    if type(context) is not int or context <= 0:
        raise ClientError("The server did not report a valid context limit")
    if (
        not isinstance(input_modalities, list)
        or "text" not in input_modalities
        or not all(isinstance(m, str) for m in input_modalities)
    ):
        raise ClientError(
            "The server did not report its input modalities; it predates this "
            "launcher, so restart it with this version of Splash"
        )
    environment = dict(os.environ if environment is None else environment)
    server = _Server(
        base_url.rstrip("/"),
        model,
        context,
        input_modalities,
        environment.get("SPLASH_API_KEY") or "local",
        later_system,
        reasoning,
    )
    # Each launch configures the private environment copy in place.
    match name:
        case "claude":
            argv = _claude(path, server, environment, client_args)
        case "opencode":
            argv = _opencode(path, server, environment, client_args, client_version)
        case "codex":
            argv = _codex(path, server, environment, client_args)
        case "hermes":
            argv = _hermes(path, server, environment, client_args, hermes_profile)
        case "pi":
            argv = _pi(path, server, environment, client_args)
        case _:
            raise ClientError(f"Unknown coding client: {name}")
    _reach_loopback_directly(environment)
    return argv, environment


def _reach_loopback_directly(environment):
    """Where the environment names a proxy, exempt loopback in NO_PROXY and no_proxy.
    Without one a NO_PROXY would make urllib drop the system proxy."""
    if not any(
        value and name.lower() in PROXY_VARIABLES for name, value in environment.items()
    ):
        return
    found = {
        name: environment.get(name) or environment.get(other, "")
        for name, other in (("NO_PROXY", "no_proxy"), ("no_proxy", "NO_PROXY"))
    }
    for name, value in found.items():
        hosts = [host.strip() for host in value.split(",") if host.strip()]
        missing = [host for host in LOOPBACK_HOSTS if host not in hosts]
        if missing and hosts != ["*"]:
            environment[name] = ",".join(hosts + missing)


def _claude(path, server, environment, arguments):
    environment.update(
        ANTHROPIC_BASE_URL=server.base_url,
        ANTHROPIC_AUTH_TOKEN=server.api_key,
        ANTHROPIC_MODEL=server.model,
        ANTHROPIC_DEFAULT_OPUS_MODEL=server.model,
        ANTHROPIC_DEFAULT_SONNET_MODEL=server.model,
        ANTHROPIC_DEFAULT_HAIKU_MODEL=server.model,
        ANTHROPIC_SMALL_FAST_MODEL=server.model,
        CLAUDE_CODE_MAX_CONTEXT_TOKENS=str(server.context),
        CLAUDE_CODE_AUTO_COMPACT_WINDOW=str(server.context),
    )
    # Select the direct endpoint even in a shell configured for a cloud
    # provider. Keep compaction, tools and user settings unchanged.
    environment.pop("ANTHROPIC_API_KEY", None)
    environment.update(
        CLAUDE_CODE_USE_BEDROCK="0",
        CLAUDE_CODE_USE_VERTEX="0",
        CLAUDE_CODE_USE_FOUNDRY="0",
    )
    # Splash gives no verdict on a tool call: the client's own classifier requests do.
    environment["CLAUDE_CODE_AUTO_MODE_SERVER"] = "0"
    # Auto mode adds classifier inference to tool approval. Start in the
    # normal approval mode, even if the user's global default is auto.
    return [
        path,
        "--disallowedTools",
        "WebSearch",
        "--model",
        server.model,
        "--permission-mode",
        "default",
        *arguments,
    ]


def _opencode_efforts(server):
    """The server's reasoning efforts, plus "none" where thinking can be turned off."""
    reasoning = server.reasoning if isinstance(server.reasoning, dict) else {}
    efforts = reasoning.get("efforts")
    if not isinstance(efforts, list) or not all(isinstance(e, str) for e in efforts):
        efforts = list(OPENCODE_EFFORTS)
    return efforts if reasoning.get("off") is False else ["none", *efforts]


def _opencode_splash_provider(server):
    """The ``providers.splash`` entry in OpenCode 2's config format, from the
    server's ``/v1/models`` report: model id, input modalities, reasoning
    efforts and the context/input/output limits. The terminal launch puts it
    in ``OPENCODE_CONFIG_CONTENT``; the GUI launch writes it to the global
    config file, which the GUI's background service reads."""
    output = server.response_tokens
    reasoning = server.reasoning if isinstance(server.reasoning, dict) else {}
    return {
        "name": "Splash",
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": {"baseURL": server.endpoint, "apiKey": server.api_key},
        "models": {
            server.model: {
                "name": server.model,
                "capabilities": {
                    "tools": True,
                    "input": list(server.input_modalities),
                    "output": ["text"],
                    "reasoning": {
                        "supported": bool(reasoning.get("thinks", True)),
                        "toggle": True,
                        "effort": _opencode_efforts(server),
                        **(
                            {"default": reasoning["default"]}
                            if isinstance(reasoning.get("default"), str)
                            and reasoning["default"]
                            else {}
                        ),
                    },
                },
                "variants": [
                    {"id": effort, "settings": {"reasoningEffort": effort}}
                    for effort in _opencode_efforts(server)
                ],
                # An explicit input budget lets OpenCode keep its compaction reserve.
                "limit": {
                    "context": server.context,
                    "input": max(1, server.context - output),
                    "output": output,
                },
            }
        },
    }


def _opencode(path, server, environment, arguments, version):
    try:
        config = json.loads(environment.get("OPENCODE_CONFIG_CONTENT", "{}"))
    except ValueError as error:
        raise ClientError(OPENCODE_CONFIG_ERROR) from error
    if not isinstance(config, dict):
        raise ClientError(OPENCODE_CONFIG_ERROR)
    served = f"splash/{server.model}"
    config.update(model=served, small_model=served)
    # An agent's own model outranks the top-level one.
    agents = config["agent"] = _opencode_object(config, "agent")
    for agent in OPENCODE_AGENTS:
        agents[agent] = {**_opencode_object(agents, agent), "model": served}
    if type(version) is int and version >= 2:
        # OpenCode 2 reads "providers"; the legacy "provider" form below is not
        # honoured there.
        providers = config["providers"] = _opencode_object(config, "providers")
        providers["splash"] = _opencode_splash_provider(server)
    else:
        provider = config["provider"] = _opencode_object(config, "provider")
        variants = {effort: {"reasoningEffort": effort} for effort in OPENCODE_EFFORTS}
        variants |= _opencode_object(
            provider, "splash", "models", server.model, "variants"
        )
        output = server.response_tokens
        provider["splash"] = {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Splash",
            "options": {"baseURL": server.endpoint, "apiKey": server.api_key},
            "models": {
                server.model: {
                    "name": server.model,
                    "reasoning": True,
                    "variants": variants,
                    # Attachments are images and PDFs.
                    "attachment": server.input_modalities != ["text"],
                    "modalities": {
                        "input": server.input_modalities,
                        "output": ["text"],
                    },
                    "limit": {
                        "context": server.context,
                        "input": max(1, server.context - output),
                        "output": output,
                    },
                }
            },
        }
    environment["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
    argv = [path, *arguments]
    # This environment never reaches OpenCode 2's background service, which loads the
    # configuration, but does reach a private server. OpenCode 1 rejects the flag.
    if (
        type(version) is int
        and version >= 2
        and not _selects_opencode_server(arguments)
    ):
        # V2 parses this as a command-local flag, so it must follow any
        # subcommand and precede the end-of-options separator.
        argv.insert(argv.index("--") if "--" in argv else len(argv), "--standalone")
    return argv


def _opencode_object(value, *keys):
    """The object at keys in the user's inline config; {} where it is unset."""
    for key in keys:
        value = value.get(key, {})
        if not isinstance(value, dict):
            raise ClientError(f"OPENCODE_CONFIG_CONTENT: {key!r} must be a JSON object")
    return value


def _selects_opencode_server(arguments):
    """The user already chose the server: an explicit URL or a private one."""
    if "--" in arguments:
        arguments = arguments[: arguments.index("--")]
    return any(
        argument == "--standalone"
        or argument == "--server"
        or argument.startswith("--server=")
        for argument in arguments
    )


def find_opencode_gui():
    """The OpenCode desktop app's binary, where macOS installs it."""
    for candidate in (
        Path("/Applications/OpenCode.app/Contents/MacOS/OpenCode"),
        Path.home() / "Applications/OpenCode.app/Contents/MacOS/OpenCode",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise ClientError(
        "OpenCode.app is not installed in /Applications. "
        "Install the desktop app first: https://opencode.ai/docs/"
    )


def _skip_json_space(text, index):
    """Past whitespace and // or /* */ comments (JSONC) from index."""
    while index < len(text):
        if text[index].isspace():
            index += 1
        elif text.startswith("//", index):
            index = text.find("\n", index) + 1
        elif text.startswith("/*", index):
            end = text.find("*/", index + 2)
            index = len(text) if end < 0 else end + 2
        else:
            break
    return index


def _json_value_span(text, index):
    """(start, end) of the JSON value at index, respecting strings and comments."""
    index = _skip_json_space(text, index)
    if index >= len(text):
        raise ClientError("Global OpenCode config ends unexpectedly")
    if text[index] in "{[":
        value_start, depth, in_string, escaped = index, 0, False, False
        while index < len(text):
            char = text[index]
            if in_string:
                escaped = char == "\\" and not escaped
                if char == '"' and not escaped:
                    in_string = False
            elif char == '"':
                in_string = True
            elif text.startswith("//", index):
                index = text.find("\n", index)
                if index < 0:
                    break
            elif text.startswith("/*", index):
                end = text.find("*/", index + 2)
                index = len(text) if end < 0 else end + 2
                continue
            elif char in "{[":
                depth += 1
            elif char in "}]":
                depth -= 1
                if depth == 0:
                    return value_start, index + 1
            index += 1
        raise ClientError("Global OpenCode config has unbalanced brackets")
    end = index
    while end < len(text) and text[end] not in ",}]\n":
        end += 1
    return index, end


def _find_key(text, key, start=0, end=None):
    """The span of the value of the first `"key":` at or after start within
    text[:end], or None. Keys inside strings and comments do not match."""
    index = start
    while index < len(text) and (end is None or index < end):
        if text.startswith("//", index):
            index = text.find("\n", index) + 1
            continue
        if text.startswith("/*", index):
            close = text.find("*/", index + 2)
            index = len(text) if close < 0 else close + 2
            continue
        if text[index] == '"':
            stop = index + 1
            while stop < len(text) and (text[stop] != '"' or text[stop - 1] == "\\"):
                stop += 1
            if text[index + 1 : stop] == key:
                colon = _skip_json_space(text, stop + 1)
                if colon < len(text) and text[colon] == ":":
                    return _json_value_span(text, _skip_json_space(text, colon + 1))
            index = stop + 1
            continue
        index += 1
    return None


def _set_providers_splash(text, provider_json, served):
    """Replace (or insert) ``providers.splash`` in global config text,
    byte-for-byte elsewhere: comments and unrelated providers and settings
    are preserved. A ``model``/``small_model`` already naming a splash
    model is repointed at the newly served one."""
    found = _find_key(text, "providers")
    if found is None:
        opening = _skip_json_space(text, 0)
        if opening >= len(text) or text[opening] != "{":
            raise ClientError("Global OpenCode config is not a JSON object")
        return (
            text[: opening + 1]
            + f'\n  "providers": {{\n    "splash": {provider_json}\n  }},\n'
            + text[opening + 1 :]
        )
    providers_start, providers_end = found
    if text[providers_start] != "{":
        raise ClientError('Global OpenCode config: "providers" is not an object')
    splash = _find_key(text, "splash", providers_start + 1, providers_end)
    if splash is not None:
        start, end = splash
        text = text[:start] + provider_json + text[end:]
    else:
        insert_at = _skip_json_space(text, providers_start + 1)
        text = (
            text[:insert_at] + f'\n    "splash": {provider_json},\n' + text[insert_at:]
        )
    for key in ("model", "small_model"):
        hit = _find_key(text, key)
        if hit is not None:
            start, end = hit
            if text[start:end].strip().startswith('"splash/'):
                text = text[:start] + json.dumps(served) + text[end:]
    return text


def configure_opencode_gui(
    environment, base_url, model, context, *, input_modalities, reasoning=None
):
    """Write the live ``splash`` provider into the global OpenCode config
    the desktop app's background service reads — ``OPENCODE_CONFIG_CONTENT``
    never reaches it — and return (gui_path, config_path). The existing
    file is edited in place, preserving comments and other providers, and a
    backup is kept beside it. The model and limits come from the caller's
    ``/v1/models`` report, as for the terminal launch."""
    if not isinstance(model, str) or not model:
        raise ClientError("The server did not report a model name")
    if type(context) is not int or context <= 0:
        raise ClientError("The server did not report a valid context limit")
    if (
        not isinstance(input_modalities, list)
        or "text" not in input_modalities
        or not all(isinstance(m, str) for m in input_modalities)
    ):
        raise ClientError(
            "The server did not report its input modalities; it predates this "
            "launcher, so restart it with this version of Splash"
        )
    env = dict(os.environ if environment is None else environment)
    server = _Server(
        base_url.rstrip("/"),
        model,
        context,
        input_modalities,
        env.get("SPLASH_API_KEY") or "local",
        False,
        reasoning,
    )
    config_dir = (
        Path(env.get("XDG_CONFIG_HOME") or (Path.home() / ".config")) / "opencode"
    )
    config_dir.mkdir(parents=True, exist_ok=True)
    path = next(
        (
            candidate
            for candidate in (
                config_dir / "opencode.jsonc",
                config_dir / "opencode.json",
            )
            if candidate.is_file()
        ),
        config_dir / "opencode.json",
    )
    if path.is_file():
        text = path.read_text()
        backup = path.with_name(path.name + ".splash-bak")
        if not backup.exists():
            backup.write_text(text)
    else:
        text = '{\n  "$schema": "https://opencode.ai/config.json"\n}\n'
    updated = _set_providers_splash(
        text, json.dumps(_opencode_splash_provider(server), indent=2), f"splash/{model}"
    )
    if updated != text:
        _replace_file(path, updated)
    return find_opencode_gui(), path


def _codex(path, server, environment, arguments):
    environment["SPLASH_API_KEY"] = server.api_key
    roomy = server.context >= CODEX_COMPACTION_CONTEXT
    capabilities = ',capabilities={remote_compaction="v2"}' if roomy else ""
    settings = {
        "model": json.dumps(server.model),
        "web_search": json.dumps("disabled"),
        "model_provider": json.dumps("splash"),
        "model_providers.splash": (
            f'{{name="Splash",base_url={json.dumps(server.endpoint)},'
            f'env_key="SPLASH_API_KEY",wire_api="responses"{capabilities}}}'
        ),
        "model_context_window": str(server.context),
        # Not the user's threshold for another model. The last 10% is for answers.
        "model_auto_compact_token_limit": str(server.context * 9 // 10),
    }
    argv = [path]
    for key, value in settings.items():
        argv += ["-c", f"{key}={value}"]
    # At the root, as a subcommand's list would replace the connection settings, and
    # after the defaults, which they win over.
    overrides, arguments = _codex_config_args(arguments)
    return [*argv, *overrides, *arguments]


def _codex_config_args(arguments):
    """Keep config overrides together: nested Clap levels can replace the root list."""
    config, remaining = [], []
    arguments = iter(arguments)
    for argument in arguments:
        if argument == "--":
            remaining.extend([argument, *arguments])
            break
        if argument in ("-c", "--config"):
            value = next(arguments, None)
            if value is None:
                raise ClientError(f"{argument} requires a config override")
            config.extend(["-c", value])
        elif argument.startswith("--config="):
            config.extend(["-c", argument.split("=", 1)[1]])
        elif argument.startswith("-c") and len(argument) > 2:
            config.extend(["-c", argument[2:].removeprefix("=")])
        else:
            remaining.append(argument)
    return config, remaining


def _hermes(path, server, environment, arguments, profile):
    # A profile of the user's own root: Hermes would install its tools into any other
    # HERMES_HOME and point the user's hermes command at them.
    home = hermes_profile_home(environment, profile or server.name)
    created = not (home / "config.yaml").exists() and _create_hermes_profile(
        path, home, environment
    )
    _write_hermes_profile(home, server, environment, created)
    environment.update(
        HERMES_HOME=str(home),
        CUSTOM_BASE_URL=server.endpoint,
        OPENAI_BASE_URL=server.endpoint,
        OPENAI_API_KEY=server.api_key,
    )
    # Hermes takes --provider and --model before any subcommand and runs chat
    # without one, so the user's arguments follow as Hermes itself takes them.
    return [path, "--provider", "custom", "--model", server.model, *arguments]


def hermes_profile_home(environment, name):
    """The home of profile name by Hermes's own rule
    (hermes_constants.get_default_hermes_root)."""
    root = Path.home() / ".hermes"
    if value := environment.get("HERMES_HOME", "").strip():
        home = Path(os.path.expandvars(value)).expanduser()
        if not home.resolve().is_relative_to(root.resolve()):
            root = home.parent.parent if home.parent.name == "profiles" else home
    return root / "profiles" / name


def _create_hermes_profile(path, home, environment):
    """Create the profile with Hermes, which seeds it and lifts the mark of `hermes
    profile delete`, and say whether this call did."""
    try:
        result = subprocess.run(
            [path, "profile", "create", home.name, "--no-alias"],
            env=environment,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
        )
    except OSError as error:
        raise ClientError(f"Could not run {path}: {error}") from error
    # Another launch may have created it meanwhile.
    if result.returncode and not home.is_dir():
        output = (result.stderr or result.stdout).strip()[-2000:]
        raise ClientError(f"hermes profile create {home.name} failed: {output}")
    return result.returncode == 0


def _write_hermes_profile(home, server, environment, created=False):
    # The launcher imports this module before the environment that provides
    # PyYAML is installed.
    import yaml

    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Write through a symlinked config.yaml, as dotfile managers link it and
    # Hermes's own writes keep it.
    path = (home / "config.yaml").resolve()
    invalid = f"Invalid Hermes profile: {path}"
    try:
        profile = yaml.safe_load(path.read_text()) if path.exists() else None
    except (yaml.YAMLError, ValueError) as error:
        raise ClientError(invalid) from error
    if profile is None:
        profile = {}
    if not isinstance(profile, dict):
        raise ClientError(invalid)
    # Hermes gives a new profile a copy of the user's default model.
    if created or profile.get("model") is None:
        profile["model"] = {}
    if not isinstance(profile["model"], dict):
        raise ClientError(invalid)
    profile["model"].update(
        default=server.model,
        provider="custom",
        base_url=server.endpoint,
        # Hermes expands the reference from its environment, which the
        # launch passes on; the server's key is never saved.
        api_key="${SPLASH_API_KEY}" if environment.get("SPLASH_API_KEY") else "local",
        api_mode="chat_completions",
        supports_vision="image" in server.input_modalities,
        context_length=server.context,
        # Unset, Hermes before 2026.9.7 asks for 65,536, which its compaction does not
        # reserve.
        max_tokens=server.response_tokens,
    )
    # The rewrite keeps every value, and non-ASCII text unescaped, as Hermes
    # writes it; not the file's comments or layout, which PyYAML drops.
    _replace_file(path, yaml.safe_dump(profile, sort_keys=False, allow_unicode=True))


def _pi(path, server, environment, arguments):
    # Pi reads custom providers only from models.json in its agent directory.
    provider = server.name
    _write_pi_provider(_pi_models_path(environment), provider, server, environment)
    return [path, "--provider", provider, "--model", server.model, *arguments]


def _pi_models_path(environment):
    agent = environment.get("PI_CODING_AGENT_DIR")
    directory = Path(agent).expanduser() if agent else Path.home() / ".pi/agent"
    return directory / "models.json"


def _pi_thinking_level_map(reasoning):
    """The thinkingLevelMap of a server's reasoning metadata: Pi offers xhigh and max
    only where they are mapped, and leaves out a level mapped to null."""
    reasoning = reasoning or {}
    off = None if reasoning.get("off") is False else "none"
    return {"off": off, **{effort: effort for effort in reasoning.get("efforts", [])}}


def _write_pi_provider(path, provider, server, environment):
    # Write through a symlinked models.json, as dotfile managers link it.
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Launches for servers on other ports add their providers to the same file.
    with _locked(path.parent):
        try:
            config = json.loads(path.read_text()) if path.exists() else {}
        except ValueError as error:
            raise ClientError(
                f"Pi's models.json is not plain JSON: {path}: {error}. splash pi "
                "rewrites the file as JSON, which would drop any comments or "
                "trailing commas Pi accepts in it; make it plain JSON and run "
                "splash pi again."
            ) from error
        providers = config.get("providers", {}) if isinstance(config, dict) else None
        if not isinstance(providers, dict):
            raise ClientError(f"Invalid Pi models.json: {path}")
        # Pi reads the key from its environment for each request, so it is never saved.
        # Pi before 0.77 reads only a bare variable name, 0.79.4 and later only "$NAME".
        api_key = (
            "!printenv SPLASH_API_KEY" if environment.get("SPLASH_API_KEY") else "local"
        )
        # Pi accepts only text and image input; any other entry invalidates
        # the user's whole models.json.
        vision = "image" in server.input_modalities
        model = {
            "id": server.model,
            "reasoning": True,
            # Pi sends no effort when thinking is off, which leaves the
            # template's default; "none" turns thinking off where the model can.
            "thinkingLevelMap": _pi_thinking_level_map(server.reasoning),
            "input": ["text", "image"] if vision else ["text"],
            "contextWindow": server.context,
            # Pi lowers this on each request to what its context leaves, and
            # compacts at a fixed distance from the window whatever it is.
            "maxTokens": CLIENT_RESPONSE_TOKENS,
        }
        if server.later_system:
            # Pi otherwise folds later system messages into the first one, and the server
            # reads the whole prompt again.
            model["compat"] = {"supportsMidConvoSystemMessages": True}
        config["providers"] = {
            **providers,
            provider: {
                "baseUrl": server.endpoint,
                "api": "openai-completions",
                "apiKey": api_key,
                "models": [model],
            },
        }
        _replace_file(path, json.dumps(config, indent=2) + "\n")


@contextmanager
def _locked(directory):
    """Hold the exclusive lock of directory, which the launchers take to
    update a file in it."""
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _replace_file(path, text):
    """Replace path only once text is complete, keeping its mode; a new file is
    private."""
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            os.fchmod(output.fileno(), mode)
            output.write(text)
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

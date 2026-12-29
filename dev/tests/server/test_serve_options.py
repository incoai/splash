import io
import math
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from install import launcher
from server import images, serve_options
from server import server as api
from server.chat_format import REASONING_EFFORTS
from server.origins import ANY_ORIGIN
from server.videos import MUSE_VIDEO

ROOT = Path(__file__).resolve().parents[3]
# Each parser, with the arguments it requires.
SERVER_ARGS = ["model", "--model", "owner/repo"]
LAUNCHER_ARGS = ["serve", "--model", "owner/repo"]
PARSERS = ((api.parse_args, SERVER_ARGS), (launcher.parse_args, LAUNCHER_ARGS))


# Looped-Qwen4-35B-A3B's adapter manifest (mlx/default_t3), as released.
LOOP_ADAPTER = Path(__file__).resolve().parents[1] / "fixtures" / "loop-adapter"


def values(flag, accepted, refused, repeatable=False):
    """Arguments that give `flag` each accepted value, with the value both
    parsers parse it to, and arguments that give it each refused value."""
    return (
        [
            ([f"{flag}={text}"], [parsed] if repeatable else parsed)
            for text, parsed in accepted.items()
        ],
        [[f"{flag}={text}"] for text in refused],
    )


# Up to the runtime's KV ceiling, 1048576; K is 1024 tokens and M a million.
ACCEPTED_CONTEXTS = {
    "auto": None,
    "100K": 102400,
    "256k": 262144,
    "262144": 262144,
    "1": 1,
    "262145": 262145,
    "512K": 524288,
    "1m": 1000000,
    "1000000": 1000000,
    "1010000": 1010000,
    "987K": 1010688,
    "1024K": 1048576,
    "1048576": 1048576,
}
# Past 1048576 tokens (1025K is 1049600), or no count of tokens.
REFUSED_CONTEXTS = ("0", "-1", "1048577", "1025K", "2M", "1.5M", "M", "bad")
# Every shared option: accepted arguments with the value they parse to, and
# refused arguments.
OPTIONS = {
    # An address, which the bind checks, or a UNIX socket's path, which
    # unix: alone does not give.
    "--host": values(
        "--host",
        {
            "0.0.0.0": "0.0.0.0",
            "unix:/tmp/splash.sock": "unix:/tmp/splash.sock",
            "unix:splash.sock": "unix:splash.sock",
            "mymac.local": "mymac.local",
        },
        ("unix:",),
    ),
    "--served-model-name": values(
        "--served-model-name",
        {"local": "local", "-local": "-local", "org/model": "org/model"},
        ("", "has space", "a?b", "a#b", "a%b", "a\\b", "/a", "a//b", "a/../b"),
        repeatable=True,
    ),
    "--sampling-default": values(
        "--sampling-default",
        {"temperature=0.6": ("temperature", 0.6), "top_k=40": ("top_k", 40)},
        ("temperature", "nope=1", "top_k=1.5", "top_p=x"),
        repeatable=True,
    ),
    "--announce-served-name": (
        [(["--announce-served-name", "--served-model-name=local"], True)],
        [["--announce-served-name"]],
    ),
    "--reasoning-effort": (
        [([f"--reasoning-effort={effort}"], effort) for effort in REASONING_EFFORTS]
        # Qwen4's template's and SGLang's name for none.
        + [(["--reasoning-effort=off"], "none")],
        [
            ["--reasoning-effort="],
            ["--reasoning-effort=OFF"],
            ["--reasoning-effort=XHIGH"],
            # It leaves no request for a default effort to set.
            ["--reasoning-effort=none", "--default-reasoning-effort=low"],
        ],
    ),
    "--default-reasoning-effort": values(
        "--default-reasoning-effort",
        {**{effort: effort for effort in REASONING_EFFORTS}, "off": "none"},
        ("", "turbo", "XHIGH"),
    ),
    "--thinking-token-budget": values(
        "--thinking-token-budget", {"0": 0, "4096": 4096}, ("-1", "1.5", "many")
    ),
    "--thinking-end-text": values(
        "--thinking-end-text",
        {"</think>": "</think>", "Time is up.\n</think>": "Time is up.\n</think>"},
        (),
    ),
    "--chat-template-file": values(
        "--chat-template-file",
        {
            "/srv/template.jinja": Path("/srv/template.jinja"),
            "~/template.jinja": Path.home() / "template.jinja",
            # Of no user: the name itself, as in the shell.
            "~nosuchuser/x.jinja": Path("~nosuchuser/x.jinja").absolute(),
        },
        ("", " "),
    ),
    "--loop-adapter": values(
        "--loop-adapter",
        {
            str(LOOP_ADAPTER): LOOP_ADAPTER,
            "owner/looped:mlx/default_t2": serve_options.HubLoopAdapter(
                "owner/looped", "mlx/default_t2"
            ),
            "owner/looped:/mlx/default_t3/": serve_options.HubLoopAdapter(
                "owner/looped", "mlx/default_t3"
            ),
        },
        (
            "",
            str(LOOP_ADAPTER.parent),
            "owner/looped",
            "owner/looped:",
            "owner/looped:../mlx",
            "looped:mlx/default_t2",
            "owner/looped-:mlx/default_t2",
        ),
    ),
    "--weights": values(
        "--weights",
        {"original": "original", "auto": "auto"},
        ("", "q8", "published", "16bit", "bf16"),
    ),
    "--kv-format": values(
        "--kv-format",
        {name: name for name in ("int8", "bf16", "nvfp4", "q4_gs32_zpf16")},
        ("fp16", "fp4"),
    ),
    "--state-format": values(
        "--state-format", {"fp32": "fp32", "bf16": "bf16"}, ("fp16", "int8")
    ),
    "--cached-states": values(
        "--cached-states", {"int8": "int8", "exact": "exact"}, ("", "fp32", "Exact")
    ),
    "--disable-ane": ([(["--disable-ane"], True)], []),
    "--recalibrate-ane": (
        [(["--recalibrate-ane"], True)],
        [["--recalibrate-ane", "--disable-ane"]],
    ),
    "--ane-layers": (
        [
            (["--ane-layers", "/a/b c"], Path("/a/b c")),
            (["--ane-layers", "~/a"], Path(os.path.expanduser("~/a"))),
        ],
        [["--ane-layers", ""], ["--ane-layers", "/a", "--disable-ane"]],
    ),
    "--activations": values(
        "--activations", {"auto": "auto", "bf16": "bf16"}, ("", "on", "off", "BF16")
    ),
    "--verify-rows": values(
        "--verify-rows",
        {"auto": "auto", "all": "all"},
        ("", "budget", "every", "ALL"),
    ),
    "--ple-memory": values(
        "--ple-memory",
        {
            "auto": None,
            "off": "off",
            "OFF": "off",
            "1M": 1024**2,
            "2G": 2 * 1024**3,
            "0.75G": 768 * 1024**2,
        },
        ("0", "bad", "-2G", ".5G"),
    ),
    "--ple-file-cache": values(
        "--ple-file-cache",
        {"auto": "auto", "on": "on", "off": "off"},
        ("", "AUTO", "ON", "true"),
    ),
    "--expert-memory": values(
        "--expert-memory",
        {
            "auto": None,
            "off": "off",
            "OFF": "off",
            "512M": 512 * 1024**2,
            "16G": 16 * 1024**3,
        },
        ("0", "bad", "-2G"),
    ),
    "--expert-file-cache": values(
        "--expert-file-cache",
        {"off": "off", "on": "on"},
        ("", "auto", "ON", "true"),
    ),
    "--sparse-kv-memory": values(
        "--sparse-kv-memory",
        {"auto": None, "AUTO": None, "1200M": 1200 * 1024**2},
        ("0", "off", "bad", "-2G"),
    ),
    "--max-memory": values(
        "--max-memory",
        {
            "auto": None,
            "28G": 28 * 1024**3,
            "1GiB": 1024**3,
            "512mb": 512 * 1024**2,
            "1073741824": 1024**3,
            "10.4G": 11166914969,
            "2.5g": 5 * 512 * 1024**2,
        },
        ("0", "-1G", "bad", "G", str(2**64), "1.5", "2.G", "1e3G", "0.0000000001K"),
    ),
    "--idle-release": values(
        "--idle-release",
        {"600": 600.0, "90s": 90.0, "30M": 1800.0, "1.5h": 5400.0, "off": math.inf},
        ("0", "-1m", "inf", "nan", "10x", "m", "never"),
    ),
    "--max-cache-disk": values(
        "--max-cache-disk",
        {"auto": None, "0": 0, "5G": 5 * 1024**3},
        ("-1", "0G", "5X", "nan"),
    ),
    "--max-cache-disk-writes": (
        [
            (["--max-cache-disk-writes=0"], 0),
            (["--max-cache-disk-writes=200G"], 200 * 1024**3),
        ],
        [
            ["--max-cache-disk-writes=200G", "--max-cache-disk=0"],
            ["--max-cache-disk-writes=-1"],
            ["--max-cache-disk-writes=5X"],
            ["--max-cache-disk-writes=auto"],
        ],
    ),
    "--cache-history-spacing": (
        [
            (["--cache-history-spacing=8K", "--max-cache-disk=0"], 8192),
            (["--cache-history-spacing=4K"], 4096),
            (["--cache-history-spacing=16k"], 16384),
            (["--cache-history-spacing=10000"], 10000),
        ],
        [
            ["--cache-history-spacing=16K", "--max-cache-disk=0"],
            ["--cache-history-spacing=4095"],
            ["--cache-history-spacing=2K"],
            ["--cache-history-spacing=0"],
            ["--cache-history-spacing=2M"],
            ["--cache-history-spacing=auto"],
        ],
    ),
    "--persistent-cache": (
        [
            (["--persistent-cache"], True),
            (["--persistent-cache", "--max-cache-disk=5G"], True),
        ],
        [["--persistent-cache", "--max-cache-disk=0"]],
    ),
    "--cache-dir": (
        [
            (
                ["--cache-dir=/srv/cache", "--persistent-cache", "--max-cache-disk=5G"],
                Path("/srv/cache"),
            ),
            (
                ["--cache-dir=~/cache", "--persistent-cache", "--max-cache-disk=5G"],
                Path.home() / "cache",
            ),
        ],
        [
            ["--cache-dir=/srv/cache"],
            ["--cache-dir=", "--persistent-cache", "--max-cache-disk=5G"],
        ],
    ),
    "--max-context": values("--max-context", ACCEPTED_CONTEXTS, REFUSED_CONTEXTS),
    "--decode-share": values(
        "--decode-share",
        {"0": 0.0, "0.25": 0.25, "2": 2.0},
        ("-0.5", "inf", "nan", "half"),
    ),
    "--decode-gap": values(
        "--decode-gap",
        {"1": 1, "250": 250, "30000": 30000},
        ("0", "-250", "250ms", "37.5", "30001", "1e300", "1e-300", "5e-324", ""),
    ),
    "--gpu-share": values(
        "--gpu-share",
        {"50": 50, "75": 75, "100": 100, "60": 60},
        ("49", "10", "9", "101", "0", "60.5", "60%", "half", ""),
    ),
    "--allowed-host": values(
        "--allowed-host", {"proxy.example": "proxy.example"}, (), repeatable=True
    ),
    "--allowed-origin": values(
        "--allowed-origin",
        {
            "tauri://localhost": ("tauri", "localhost", None),
            "http://[::1]:3000": ("http", "::1", 3000),
            "*": ANY_ORIGIN,
        },
        ("http://localhost/app", "tauri://*", "localhost"),
        repeatable=True,
    ),
    "--max-request-size": values(
        "--max-request-size",
        {"256M": 256 * 1024**2, "1G": 1024**3},
        ("auto", "0", "-1G", "bad", str(2**64)),
    ),
    "--max-image-pixels": values(
        "--max-image-pixels",
        {str(images.MIN_PIXELS): images.MIN_PIXELS, "1048576": 1048576},
        (str(images.MIN_PIXELS - 1), str(images.MAX_PIXELS + 1), "-1", "many"),
    ),
    "--request-timeout": values(
        "--request-timeout",
        {"3600": 3600.0, "0.5": 0.5, "90s": 90.0, "30M": 1800.0, "1.5h": 5400.0},
        ("0", "-1", "-1m", "inf", "nan", "10x", "m", "off", "soon"),
    ),
    "--shutdown-timeout": values(
        "--shutdown-timeout",
        {"off": 0.0, "0": 0.0, "2.5": 2.5, "10s": 10.0, "15": 15.0},
        ("-1", "16", "1m", "inf", "nan", "soon"),
    ),
    # Fewer than the lanes parse, and the start raises them to the lanes
    # (serve_options.queue_size).
    "--queue-size": values(
        "--queue-size",
        {"auto": None, "AUTO": None, "64": 64, "4": 4, "3": 3},
        ("0", "-1", "1.5", "many"),
    ),
    "--max-concurrent-requests": values(
        "--max-concurrent-requests",
        {"64": 64, "8": 8, "1": 1},
        ("0", "65", "1.5", "all"),
    ),
    "--api-key": values(
        "--api-key",
        {"secret-key": "secret-key"},
        ("", "two words", "key\n", "非ASCII"),
    ),
    "--allow-idle-sleep": ([(["--allow-idle-sleep"], True)], []),
    "--no-webui": ([(["--no-webui"], True)], []),
    # The flag alone is on; 1, true, 0 and false spell on and off, as
    # SPLASH_STRICT_THINKING may.
    "--strict-thinking": (
        [
            (["--strict-thinking=auto"], "auto"),
            (["--strict-thinking=off"], "off"),
            (["--strict-thinking", "off"], "off"),
            (["--strict-thinking=0"], "off"),
            (["--strict-thinking=False"], "off"),
            (["--strict-thinking=1"], "on"),
            (["--strict-thinking=true"], "on"),
            (["--strict-thinking"], "on"),
        ],
        [["--strict-thinking=yes"], ["--strict-thinking="], ["--strict-thinking=2"]],
    ),
}


def dest(flag):
    return flag.removeprefix("--").replace("-", "_")


def native_command_lines():
    """(name, serve options, serve-native arguments after the model directory)
    of each line of the command lines both sides read."""
    golden = api.ROOT / "dev/tests/engine/native_command_golden.txt"
    for line in golden.read_text().splitlines():
        if line and not line.startswith("#"):
            name, options, arguments = line.split("|")
            yield name.strip(), options.split(), arguments.split()


class ServeOptionsTests(unittest.TestCase):
    def setUp(self):
        # The parsers' defaults ignore the caller's Splash settings.
        self.enterContext(mock.patch.dict(os.environ))
        for name in (
            "SPLASH_API_KEY",
            "SPLASH_REASONING_EFFORT",
            "SPLASH_DEFAULT_REASONING_EFFORT",
            "SPLASH_THINKING_TOKEN_BUDGET",
            "SPLASH_THINKING_END_TEXT",
            "SPLASH_STRICT_THINKING",
        ):
            os.environ.pop(name, None)

    def refuse(self, parse, arguments):
        with (
            mock.patch("sys.stderr", io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as raised,
        ):
            parse(arguments)
        self.assertEqual(raised.exception.code, 2)
        return stderr.getvalue()

    def test_history_spacing_is_the_engines(self):
        # The server leaves the option out at its default; the app's are held to these.
        source = (ROOT / "runtime/engine/Cache.hpp").read_text()
        engine = {
            name: int(value)
            for name, value in re.findall(
                r"(kSparseHistory(?:Floor)?Tokens) = (\d+);", source
            )
        }
        self.assertEqual(
            (
                engine["kSparseHistoryTokens"],
                engine["kSparseHistoryFloorTokens"],
            ),
            (
                serve_options.DEFAULT_CACHE_HISTORY_SPACING,
                serve_options.MIN_CACHE_HISTORY_SPACING,
            ),
        )

    def test_concurrent_requests_are_the_engines(self):
        # The server leaves the option out at its default; its most is the engine's
        # ceiling.
        source = (ROOT / "runtime/metal/abi/ExecutionGeometry.h").read_text()
        engine = {
            name: int(value)
            for name, value in re.findall(
                r"#define (SPLASH_(?:DEFAULT_LANES|MAXIMUM_BATCH_WIDTH)) (\d+)u", source
            )
        }
        self.assertEqual(
            (engine["SPLASH_DEFAULT_LANES"], engine["SPLASH_MAXIMUM_BATCH_WIDTH"]),
            (
                serve_options.DEFAULT_CONCURRENT_REQUESTS,
                serve_options.MAX_CONCURRENT_REQUESTS,
            ),
        )

    def test_the_decode_gap_is_the_engines(self):
        # Both parsers give the option at its default.
        source = (ROOT / "runtime/engine/Scheduler.hpp").read_text()
        engine = float(
            re.search(r"kDefaultDecodeGapMilliseconds = ([\d.]+);", source).group(1)
        )
        for parse, required in PARSERS:
            with self.subTest(parser=parse.__module__):
                self.assertEqual(parse(required).decode_gap, engine)

    def test_the_decode_gaps_floor_is_the_engines(self):
        # The help, here and in the app, names Scheduler::kFloorRows.
        source = (ROOT / "runtime/engine/Scheduler.hpp").read_text()
        floor = re.search(r"kFloorRows = (\d+);", source).group(1)
        option = next(
            option
            for option in serve_options.SERVE_OPTIONS
            if option.flag == "--decode-gap"
        )
        self.assertEqual(re.findall(r"(\d+) rows", option.options["help"]), [floor])
        app = (ROOT / "app/Sources/Splash/Preferences.swift").read_text()
        text = re.search(
            r'flag: "--decode-gap", title: "[^"]*",\s*help: "([^"]*)"', app
        ).group(1)
        self.assertEqual(re.findall(r"(\d+) tokens", text), [floor])

    def test_queue_size_follows_the_lanes(self):
        # Auto admits twice the lanes, at least 32; a size set stays, and one
        # below the lanes is raised to them, by both parsers.
        for parse, required in PARSERS:
            for arguments, size in (
                ([], 32),
                (["--max-concurrent-requests=16"], 32),
                (["--max-concurrent-requests=64"], 128),
                (["--max-concurrent-requests=64", "--queue-size=auto"], 128),
                (["--max-concurrent-requests=64", "--queue-size=64"], 64),
                (["--max-concurrent-requests=64", "--queue-size=32"], 64),
                (["--queue-size=8"], 8),
            ):
                with self.subTest(parser=parse.__module__, arguments=arguments):
                    args = parse([*required, *arguments])
                    self.assertEqual(serve_options.queue_size(args), size)

    def test_both_parsers_accept_and_reject_the_same_values(self):
        self.assertEqual(
            set(OPTIONS), {option.flag for option in serve_options.SERVE_OPTIONS}
        )
        defaults = [vars(parse(required)) for parse, required in PARSERS]
        for option in serve_options.SERVE_OPTIONS:
            self.assertEqual(
                defaults[0][option.dest], defaults[1][option.dest], option.flag
            )
        for flag, (accepted, refused) in OPTIONS.items():
            for (parse, required), (arguments, parsed) in (
                (parser, case) for parser in PARSERS for case in accepted
            ):
                with self.subTest(parser=parse.__module__, arguments=arguments):
                    self.assertEqual(
                        getattr(parse([*required, *arguments]), dest(flag)), parsed
                    )
            for (parse, required), arguments in (
                (parser, case) for parser in PARSERS for case in refused
            ):
                with self.subTest(parser=parse.__module__, arguments=arguments):
                    self.refuse(parse, [*required, *arguments])

    def test_both_parsers_check_defaults_from_the_environment(self):
        for name, value, parsed, flag in (
            ("SPLASH_REASONING_EFFORT", "none", "none", "--reasoning-effort"),
            (
                "SPLASH_DEFAULT_REASONING_EFFORT",
                "low",
                "low",
                "--default-reasoning-effort",
            ),
            (
                "SPLASH_DEFAULT_REASONING_EFFORT",
                "off",
                "none",
                "--default-reasoning-effort",
            ),
            ("SPLASH_THINKING_TOKEN_BUDGET", "4096", 4096, "--thinking-token-budget"),
            ("SPLASH_API_KEY", "environment-key", "environment-key", "--api-key"),
            ("SPLASH_STRICT_THINKING", "0", "off", "--strict-thinking"),
            ("SPLASH_STRICT_THINKING", "1", "on", "--strict-thinking"),
            ("SPLASH_STRICT_THINKING", "auto", "auto", "--strict-thinking"),
        ):
            for parse, required in PARSERS:
                with (
                    self.subTest(parser=parse.__module__, name=name),
                    mock.patch.dict(os.environ, {name: value}),
                ):
                    self.assertEqual(getattr(parse(required), dest(flag)), parsed)
                    # The command line outranks the environment.
                    explicit = OPTIONS[flag][0][0]
                    self.assertEqual(
                        getattr(parse([*required, *explicit[0]]), dest(flag)),
                        explicit[1],
                    )
                with (
                    self.subTest(parser=parse.__module__, name=name, valid=False),
                    mock.patch.dict(os.environ, {name: "two words"}),
                ):
                    self.assertIn(flag, self.refuse(parse, required))

    def test_both_parsers_take_the_thinking_end_text_from_the_environment(self):
        # Any text parses; the server checks it with the model's tokenizer.
        text = "Time is up.\n</think>"
        for parse, required in PARSERS:
            with (
                self.subTest(parser=parse.__module__),
                mock.patch.dict(os.environ, {"SPLASH_THINKING_END_TEXT": text}),
            ):
                self.assertEqual(parse(required).thinking_end_text, text)
                # The command line outranks the environment.
                given = parse([*required, "--thinking-end-text=</think>"])
                self.assertEqual(given.thinking_end_text, "</think>")

    def test_a_sampling_default_no_request_may_set_is_refused_as_a_request_is(self):
        # By `splash serve` too, before it downloads or installs anything.
        for parse, required in PARSERS:
            with self.subTest(parser=parse.__module__):
                refusal = self.refuse(
                    parse, [*required, "--sampling-default", "temperature=5"]
                )
                self.assertIn("temperature must be a number in [0, 2]", refusal)

    def test_shutdown_timeout_survives_launcher_forwarding(self):
        for value in ("0", "off", "0.25", "1.2345678", "5", "15s"):
            with self.subTest(value=value):
                args = launcher.parse_args(
                    [*LAUNCHER_ARGS, f"--shutdown-timeout={value}"]
                )
                argv = serve_options.serve_argv(args)
                served = api.parse_args([*SERVER_ARGS, *argv])
                self.assertEqual(served.shutdown_timeout, args.shutdown_timeout)

    def test_launcher_forwards_exactly_what_the_server_parses(self):
        # Every option at once, but for those refused together, each without the other.
        for left_out in (
            ("--default-reasoning-effort", "--disable-ane", "--ane-layers"),
            ("--default-reasoning-effort", "--disable-ane", "--recalibrate-ane"),
            ("--reasoning-effort", "--recalibrate-ane", "--ane-layers"),
        ):
            with self.subTest(left_out=left_out):
                self.forward_all_but(left_out)
        # Defaults stay with the server, which reads them itself.
        defaults = launcher.parse_args(LAUNCHER_ARGS)
        self.assertEqual(serve_options.serve_argv(defaults), [])
        self.assertEqual(serve_options.serve_environment(defaults), {})

    def test_each_strict_thinking_mode_reaches_the_server(self):
        # The flag alone, the app's --strict-thinking auto or on, and the
        # environment's spellings; off, the default, travels as nothing.
        for arguments, environment, argv, mode in (
            ([], {}, [], "off"),
            (["--strict-thinking"], {}, ["--strict-thinking=on"], "on"),
            (["--strict-thinking", "auto"], {}, ["--strict-thinking=auto"], "auto"),
            (
                ["--strict-thinking", "auto"],
                {"SPLASH_STRICT_THINKING": "1"},
                ["--strict-thinking=auto"],
                "auto",
            ),
            ([], {"SPLASH_STRICT_THINKING": "0"}, ["--strict-thinking=off"], "off"),
            ([], {"SPLASH_STRICT_THINKING": "true"}, ["--strict-thinking=on"], "on"),
        ):
            with (
                self.subTest(arguments=arguments, environment=environment),
                mock.patch.dict(os.environ, environment),
            ):
                args = launcher.parse_args([*LAUNCHER_ARGS, *arguments])
                self.assertEqual(serve_options.serve_argv(args), argv)
                # The server inherits the launcher's environment.
                served = api.parse_args([*SERVER_ARGS, *argv])
                self.assertEqual(
                    (args.strict_thinking, served.strict_thinking), (mode, mode)
                )

    def forward_all_but(self, left_out):
        launched = [
            *(
                argument
                for flag, (accepted, _) in OPTIONS.items()
                if flag not in left_out
                for arguments, _ in accepted[-1:]
                for argument in arguments
            ),
            # A repeatable option keeps every value, in order.
            "--served-model-name=stable",
            "--sampling-default=presence_penalty=1.5",
            "--allowed-host=proxy.local",
            "--allowed-origin=tauri://localhost",
        ]
        args = launcher.parse_args([*LAUNCHER_ARGS, *launched])
        argv = serve_options.serve_argv(args)
        environment = serve_options.serve_environment(args)
        # Every option but the key travels on the command line; the key only
        # in the environment.
        self.assertEqual(
            {argument.partition("=")[0] for argument in argv},
            {
                option.flag
                for option in serve_options.SERVE_OPTIONS
                if not option.secret and option.flag not in left_out
            },
        )
        self.assertFalse(any("secret-key" in argument for argument in argv))
        self.assertEqual(environment, {"SPLASH_API_KEY": "secret-key"})
        with mock.patch.dict(os.environ, environment):
            served = api.parse_args([*SERVER_ARGS, *argv])
        for option in serve_options.SERVE_OPTIONS:
            self.assertEqual(
                getattr(served, option.dest), getattr(args, option.dest), option.flag
            )

    def test_the_launcher_imports_only_the_standard_library(self):
        """It runs before the environment it sets up exists."""
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "import install.launcher; "
                "print(sorted({name.partition('.')[0] for name in sys.modules} "
                "- set(sys.stdlib_module_names)))",
                str(ROOT),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "['__main__', 'install', 'server']")

    def test_server_requires_explicit_model_and_paths(self):
        model = "community/custom-splash"
        package = api.ROOT / "install/models" / model
        required = [str(package), "--model", model]
        for arguments in (
            [],
            required[:-2],
            [*required[:-1], "qwen3.8-27b"],
            [*required[:-1], "Qwen3.8-27B"],
            [*required[:-1], "https://huggingface.co/community/model"],
            [*required[:-1], "community/../model"],
        ):
            with (
                self.subTest(arguments=arguments),
                mock.patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                api.parse_args(arguments)
        args = api.parse_args(required)
        self.assertEqual(Path(args.model_root), package)
        self.assertIsNone(args.request_timeout)
        self.assertEqual(args.model, model)
        self.assertEqual(Path(args.binary).name, "splash")
        with mock.patch("sys.stderr"):
            for value in ("-1", "65536"):
                with self.assertRaises(SystemExit):
                    api.parse_args([*required, "--port", value])

    def test_native_command_passes_each_serve_option(self):
        model = "community/custom-splash"
        package = api.ROOT / "install/models" / model
        required = [str(package), "--model", model]
        args = api.parse_args(required)
        # As native_arguments_test.cpp reads them; a relaunch's line follows a first
        # engine that served 61433 tokens.
        for name, options, arguments in native_command_lines():
            with self.subTest(name=name):
                self.assertEqual(
                    api._native_command(
                        api.parse_args([*required, *options]),
                        args.model_root,
                        61433 if name.startswith("relaunch") else None,
                        video_format=MUSE_VIDEO if name.startswith("video") else None,
                    ),
                    [args.binary, "serve-native", args.model_root, *arguments],
                )

    def test_a_relaunch_starts_with_the_gpu_share_set_last(self):
        """At 100 it passes none, the engine's own default."""
        model = "community/custom-splash"
        required = [str(api.ROOT / "install/models" / model), "--model", model]
        args = api.parse_args([*required, "--gpu-share", "60"])
        for share, passed in (
            (None, ["--gpu-share", "60"]),
            (75, ["--gpu-share", "75"]),
            (100, []),
        ):
            with self.subTest(share=share):
                self.assertEqual(
                    api._native_command(args, args.model_root, 61433, share),
                    [
                        args.binary,
                        "serve-native",
                        args.model_root,
                        "auto",
                        "auto",
                        *passed,
                        "--relaunch-context",
                        "61433",
                    ],
                )
        self.assertEqual(args.gpu_share, 60)

    def test_a_relaunch_asks_for_the_first_context_as_relaunch_context(self):
        """It keeps --max-context, so that it is planned as the first engine was."""
        model = "community/custom-splash"
        required = [str(api.ROOT / "install/models" / model), "--model", model]
        args = api.parse_args([*required, "--max-context", "1000000"])
        self.assertEqual(
            api._native_command(args, args.model_root, 1_000_000),
            [
                args.binary,
                "serve-native",
                args.model_root,
                "1000000",
                "auto",
                "--relaunch-context",
                "1000000",
            ],
        )

    def test_ane_option_conflicts_and_duplicates(self):
        for parse, required in PARSERS:
            with self.subTest(parser=parse.__module__, case="defaults"):
                defaults = parse(required)
                self.assertFalse(defaults.disable_ane)
                self.assertFalse(defaults.recalibrate_ane)
                self.assertIsNone(defaults.ane_layers)
                self.assertEqual(serve_options.serve_argv(defaults), [])
                self.assertEqual(serve_options.engine_argv(defaults), ["auto", "auto"])
            for (
                arguments,
                expected_disable,
                expected_recalibrate,
                expected_layers,
                expected_serve,
                expected_engine,
            ) in (
                (
                    ["--disable-ane", "--disable-ane"],
                    True,
                    False,
                    None,
                    ["--disable-ane"],
                    ["auto", "auto", "--ane", "off"],
                ),
                (
                    ["--recalibrate-ane", "--recalibrate-ane"],
                    False,
                    True,
                    None,
                    ["--recalibrate-ane"],
                    ["auto", "auto", "--ane-calibration", "again"],
                ),
                (
                    ["--ane-layers", "/a", "--ane-layers", "/b"],
                    False,
                    False,
                    Path("/b"),
                    ["--ane-layers=/b"],
                    ["auto", "auto", "--ane-layers", "/b"],
                ),
                (
                    ["--ane-layers=/a", "--ane-layers=/b"],
                    False,
                    False,
                    Path("/b"),
                    ["--ane-layers=/b"],
                    ["auto", "auto", "--ane-layers", "/b"],
                ),
            ):
                with self.subTest(parser=parse.__module__, arguments=arguments):
                    parsed = parse([*required, *arguments])
                    self.assertIs(parsed.disable_ane, expected_disable)
                    self.assertIs(parsed.recalibrate_ane, expected_recalibrate)
                    self.assertEqual(parsed.ane_layers, expected_layers)
                    self.assertEqual(serve_options.serve_argv(parsed), expected_serve)
                    self.assertEqual(serve_options.engine_argv(parsed), expected_engine)
            for arguments, expected_flags in (
                (
                    ["--recalibrate-ane", "--disable-ane"],
                    ("--recalibrate-ane", "--disable-ane"),
                ),
                (
                    ["--disable-ane", "--recalibrate-ane"],
                    ("--recalibrate-ane", "--disable-ane"),
                ),
                (
                    ["--ane-layers", "/a", "--disable-ane"],
                    ("--ane-layers", "--disable-ane"),
                ),
                (
                    ["--disable-ane", "--ane-layers", "/a"],
                    ("--ane-layers", "--disable-ane"),
                ),
                (
                    ["--ane-layers=/a", "--disable-ane"],
                    ("--ane-layers", "--disable-ane"),
                ),
                (
                    ["--disable-ane", "--ane-layers=/a"],
                    ("--ane-layers", "--disable-ane"),
                ),
                (
                    ["--ane-layers", "/a", "--recalibrate-ane"],
                    ("--ane-layers", "--recalibrate-ane"),
                ),
                (
                    ["--recalibrate-ane", "--ane-layers", "/a"],
                    ("--ane-layers", "--recalibrate-ane"),
                ),
                (
                    ["--ane-layers=/a", "--recalibrate-ane"],
                    ("--ane-layers", "--recalibrate-ane"),
                ),
                (
                    ["--recalibrate-ane", "--ane-layers=/a"],
                    ("--ane-layers", "--recalibrate-ane"),
                ),
                (
                    ["--ane-layers", "/a", "--recalibrate-ane", "--ane-layers", "/b"],
                    ("--ane-layers", "--recalibrate-ane"),
                ),
                (
                    ["--disable-ane", "--recalibrate-ane", "--ane-layers", "/a"],
                    ("--recalibrate-ane", "--disable-ane"),
                ),
                (
                    ["--ane-layers", "/a", "--recalibrate-ane", "--disable-ane"],
                    ("--recalibrate-ane", "--disable-ane"),
                ),
                (
                    ["--recalibrate-ane", "--ane-layers", "/a", "--disable-ane"],
                    ("--recalibrate-ane", "--disable-ane"),
                ),
                (["--ane-layers", "/a", "--ane-layers", ""], ("--ane-layers",)),
            ):
                with self.subTest(parser=parse.__module__, rejected=arguments):
                    message = self.refuse(parse, [*required, *arguments])
                    for flag in expected_flags:
                        self.assertIn(flag, message)

    def test_help_lists_ane_options(self):
        for parse, arguments in (
            (api.parse_args, ["--help"]),
            (launcher.parse_args, ["serve", "--help"]),
        ):
            with (
                self.subTest(parser=parse.__module__),
                mock.patch("sys.stdout", io.StringIO()) as stdout,
                self.assertRaises(SystemExit) as raised,
            ):
                parse(arguments)
            self.assertEqual(raised.exception.code, 0)
            help_text = stdout.getvalue()
            for flag in ("--disable-ane", "--recalibrate-ane", "--ane-layers"):
                self.assertIn(flag, help_text)


if __name__ == "__main__":
    unittest.main()

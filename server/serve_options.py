"""The options `splash serve` and the server share: each flag's check, help
and default, and how the launcher passes a value on to the server.

Standard library only, with the server modules that are too: the launcher
parses these options before .venv exists.
"""

import argparse
import copy
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from . import images, origins, request_fields, unix_socket
from .chat_format import REASONING_EFFORTS, named_effort
from .http_security import validate_api_key
from .protocol import (
    LEAST_GPU_SHARE_PERCENT,
    MAX_THINKING_END_TOKENS,
    SAMPLING_FIELDS,
    SUPERVISION,
)

# The most context --max-context takes: the most any family serves
# (QwenTargetDimensions::maximumContextTokens(), its native window or YaRN's,
# as the engine's families command reports it; dev/tests/install/
# test_families.py holds the two equal), at most the runtime's KV ceiling
# (SPLASH_MAXIMUM_CONTEXT_TOKENS). The engine refuses more than the model's own.
MAX_CONTEXT_TOKENS = 1048576
# The suffixes of a --max-context: K, 1024 tokens, and M, a million.
_CONTEXT_UNITS = {"K": 1024, "M": 1000000}
# The spacing --cache-history-spacing takes, in tokens: sparse history's by
# default (Cache::kSparseHistoryTokens), and from its floor
# (Cache::kSparseHistoryFloorTokens), as the engine reads it.
DEFAULT_CACHE_HISTORY_SPACING = 8192
MIN_CACHE_HISTORY_SPACING = 4096
DEFAULT_MAX_REQUEST_BYTES = 128 * 1024 * 1024
# The requests admitted at once unless --queue-size says otherwise: twice the
# requests the engine runs, so that as many wait as run, and at least these.
DEFAULT_QUEUE_SIZE = 32
# The requests the engine decodes at once unless --max-concurrent-requests
# says otherwise (SPLASH_DEFAULT_LANES), and the most it can
# (SPLASH_MAXIMUM_BATCH_WIDTH; dev/tests/server/test_serve_options.py holds
# both to the engine's).
DEFAULT_CONCURRENT_REQUESTS = 4
MAX_CONCURRENT_REQUESTS = 64
# The tokens a Gemma 4 MTP drafter's chain drafts unless --mtp-depth says
# otherwise, and the most a cycle verifies (model::kMaximumMtpDepth).
DEFAULT_MTP_DEPTH = 4
MAX_MTP_DEPTH = 15
# The most routed experts a Gemma 4 token takes as served
# (model::kMaximumServedExpertsPerToken).
MAX_EXPERTS_PER_TOKEN = 16
# The rows from which --ane-dense-ffn runs a prefill chunk's dense FFN on the
# Neural Engine (ops::AneFfn::kLeastWholeRows, kMaximumRows).
MIN_ANE_DENSE_FFN_ROWS = 128
MAX_ANE_DENSE_FFN_ROWS = 2048
# --cpu-prefill on, and the most of a share it takes (ops::CpuPrefill::kShare,
# kMostShare).
CPU_PREFILL_SHARE = 0.15
MAX_CPU_PREFILL_SHARE = 0.5
# The port both commands serve on unless --port names another, or for the
# launcher SPLASH_PORT does.
DEFAULT_PORT = 8000
_SIZE_UNITS = {
    unit + suffix: 1024**power
    for power, unit in enumerate(("K", "M", "G"), 1)
    for suffix in ("", "B", "IB")
}
# A size's number: whole, or with a fraction before a unit (2.5G).
_SIZE_NUMBER = re.compile(r"\d+(\.\d+)?")
# A model ID, as --model takes it: OWNER/REPO, a Hugging Face repository ID
# by the Hub's rule, then optionally :VARIANT, which names the GGUF to serve,
# such as UD-Q4_K_M.
REPO_ID = re.compile(
    r"[A-Za-z0-9_](?:[A-Za-z0-9._-]*[A-Za-z0-9_])?/"
    r"[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?"
)
VARIANT_SEPARATOR = ":"
VARIANT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def check_repo_id(value):
    """`value`, if it is a full Hugging Face repository ID; ValueError
    otherwise."""
    if (
        not isinstance(value, str)
        or not REPO_ID.fullmatch(value)
        or "--" in value
        or ".." in value
        or value.endswith(".git")
    ):
        raise ValueError("model must be a full Hugging Face repository ID (owner/repo)")
    return value


def split_model_id(value):
    """A model ID's repository ID and variant, None without one; ValueError
    for a value that is no model ID."""
    if not isinstance(value, str):
        raise ValueError("model must be a full Hugging Face repository ID (owner/repo)")
    repo_id, separator, variant = value.partition(VARIANT_SEPARATOR)
    check_repo_id(repo_id)
    if not separator:
        return repo_id, None
    if not VARIANT.fullmatch(variant) or ".." in variant:
        raise ValueError(
            "model variant must be a short name such as UD-Q4_K_M "
            f"(owner/repo{VARIANT_SEPARATOR}VARIANT)"
        )
    return repo_id, variant


def parse_model_id(value):
    try:
        split_model_id(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return value


def parse_max_context(value):
    """'auto' (None), or a token count with an optional _CONTEXT_UNITS suffix,
    up to MAX_CONTEXT_TOKENS, the most any family serves: its native window,
    or one past it that YaRN stretches it to."""
    normalized = value.strip().upper()
    if normalized == "AUTO":
        return None
    tokens = _token_count(normalized)
    if not 1 <= tokens <= MAX_CONTEXT_TOKENS:
        raise argparse.ArgumentTypeError(
            f"must be 'auto' or a token count up to {MAX_CONTEXT_TOKENS}, "
            "such as 100K or 1M (K = 1024 tokens, M = 1000000 tokens)"
        )
    return tokens


def parse_cache_history_spacing(value):
    """A token count with an optional _CONTEXT_UNITS suffix, from
    MIN_CACHE_HISTORY_SPACING up to MAX_CONTEXT_TOKENS."""
    tokens = _token_count(value.strip().upper())
    if not MIN_CACHE_HISTORY_SPACING <= tokens <= MAX_CONTEXT_TOKENS:
        raise argparse.ArgumentTypeError(
            f"must be a token count from 4K up to {MAX_CONTEXT_TOKENS}, "
            "such as 8K or 16K (K = 1024 tokens)"
        )
    return tokens


def _token_count(text):
    """An uppercase token count with an optional _CONTEXT_UNITS suffix; 0 for
    text that is none."""
    number, multiplier = text, 1
    if text[-1:] in _CONTEXT_UNITS:
        number, multiplier = text[:-1], _CONTEXT_UNITS[text[-1]]
    try:
        return int(number) * multiplier
    except ValueError:
        return 0


def parse_max_memory(value):
    """'auto' (None), or a byte count with an optional K, M or G suffix; a
    count with a suffix may have a fraction (2.5G), rounded down to whole
    bytes."""
    normalized = value.strip().upper()
    if normalized == "AUTO":
        return None
    multiplier = 1
    for suffix in sorted(_SIZE_UNITS, key=len, reverse=True):
        if normalized.endswith(suffix):
            normalized, multiplier = normalized[: -len(suffix)], _SIZE_UNITS[suffix]
            break
    number = _SIZE_NUMBER.fullmatch(normalized)
    size = 0
    if number and (multiplier > 1 or not number.group(1)):
        size = int(Decimal(normalized) * multiplier)
    if not 1 <= size <= 2**63 - 1:
        raise argparse.ArgumentTypeError(
            "must be 'auto' or a positive byte count such as 32G or 2.5G"
        )
    return size


def parse_max_cache_disk(value):
    """'auto' (None), 0 for no SSD cache, or a byte count with an optional K, M
    or G suffix."""
    if value.strip() == "0":
        return 0
    try:
        return parse_max_memory(value)
    except argparse.ArgumentTypeError:
        raise argparse.ArgumentTypeError(
            "use auto, 0 to disable, or a size such as 16G"
        ) from None


def parse_max_cache_disk_writes(value):
    """0 for no write budget, or a byte count a day with an optional K, M or G
    suffix."""
    if value.strip() == "0":
        return 0
    try:
        size = parse_max_memory(value)
    except argparse.ArgumentTypeError:
        size = None
    if size is None:
        raise argparse.ArgumentTypeError("use 0 for no limit, or a size such as 200G")
    return size


def _memory_size(value, example, choices):
    """'auto' (None), one of `choices` as given in lowercase, or a byte count
    with an optional K, M or G suffix: the memory of a store the engine plans
    when it is auto. The engine refuses a size below the store's smallest."""
    normalized = value.strip().lower()
    if normalized == "auto":
        return None
    if normalized in choices:
        return normalized
    try:
        return parse_max_memory(value)
    except argparse.ArgumentTypeError:
        options = ", ".join(("auto", *choices))
        raise argparse.ArgumentTypeError(
            f"use {options}, or a size such as {example}"
        ) from None


def parse_ple_memory(value):
    return _memory_size(value, "2G", ("off",))


def parse_expert_memory(value):
    return _memory_size(value, "16G", ("off",))


def parse_sparse_kv_memory(value):
    return _memory_size(value, "1200M", ())


def parse_cache_dir(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("must name a directory")
    return Path(value).expanduser().absolute()


# A loop adapter's files, as Looped-Qwen4-35B-A3B ships each of its adapters
# in a folder of its own (mlx/default_t2, mlx/default_t3).
LOOP_ADAPTER_FILES = ("loop_adapter_mlx.json", "loop_adapter_mlx.safetensors")


@dataclass(frozen=True)
class HubLoopAdapter:
    """A loop adapter's folder in a Hub repository, OWNER/REPO:FOLDER, which
    the server serves from the Hub cache, fetching it there unless it starts
    offline (install/hub.py loop_adapter_folder)."""

    repo: str
    folder: str

    def __str__(self):
        return f"{self.repo}:{self.folder}"


def parse_loop_adapter(value):
    path = Path(value).expanduser().absolute()
    if value.strip() and (path / LOOP_ADAPTER_FILES[0]).is_file():
        return path
    repo, colon, folder = value.partition(":")
    folder = folder.strip("/")
    if (
        colon
        and re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", repo)
        and folder
        and ".." not in folder.split("/")
    ):
        return HubLoopAdapter(repo, folder)
    raise argparse.ArgumentTypeError(
        "must name a folder holding loop_adapter_mlx.json, or one of a Hub "
        "repository as OWNER/REPO:FOLDER"
    )


def parse_chat_template_file(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("must name a Jinja chat template file")
    return Path(value).expanduser().absolute()


def parse_request_size(value):
    try:
        size = parse_max_memory(value)
    except argparse.ArgumentTypeError:
        size = None
    if size is None:
        raise argparse.ArgumentTypeError("must be a positive byte count such as 128M")
    return size


# The units a duration takes after its number; seconds without one.
_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600}


def _duration_seconds(value):
    """A duration in seconds, written as seconds or with an s, m or h suffix;
    None unless positive and finite."""
    text = value.strip().lower()
    unit = _DURATION_UNITS.get(text[-1:])
    try:
        seconds = float(text[:-1]) * unit if unit else float(text)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def parse_request_timeout(value):
    if (seconds := _duration_seconds(value)) is None:
        raise argparse.ArgumentTypeError(
            "must be a positive duration such as 30m, 2h or 3600"
        )
    return seconds


# What a stop lets the requests the engine runs finish in by default, and at
# most. Five seconds give a stream 400 to 500 more tokens at four lanes'
# 80-100 tokens a second (Qwen3.6-35B-A3B on a 48 GB M5 Pro), about 1,000
# alone, which ends most chat replies in flight, and keep a model switch in
# the app short. The most and the engine's own stop after it, up to 15 s
# (runtime/Supervision.hpp kStop), fit the 30 s after which the app kills
# the process group of the server it stops (app Server.killAfter); only the
# server's wait for an engine that outlives its SIGKILL, up to 15 s more,
# would run past them, 45 s in all.
DEFAULT_SHUTDOWN_TIMEOUT = 5.0
MAX_SHUTDOWN_TIMEOUT = 15.0


def parse_shutdown_timeout(value):
    """--shutdown-timeout in seconds: 0 (or off) ends running requests at
    once, as before drains existed."""
    if value.strip().lower() in ("0", "off"):
        return 0.0
    seconds = _duration_seconds(value)
    if seconds is None or seconds > MAX_SHUTDOWN_TIMEOUT:
        raise argparse.ArgumentTypeError(
            f"must be off, 0 or a duration of at most {MAX_SHUTDOWN_TIMEOUT:g} "
            "seconds such as 5 or 10s"
        )
    return seconds


def parse_idle_release(value):
    """--idle-release in seconds, math.inf for off."""
    if value.strip().lower() == "off":
        return math.inf
    if (seconds := _duration_seconds(value)) is None:
        raise argparse.ArgumentTypeError(
            "must be off or a positive duration such as 30m, 2h or 600"
        )
    return seconds


def idle_release_text(seconds):
    """--idle-release as the server's and the engine's command lines spell it."""
    return "off" if math.isinf(seconds) else str(seconds)


def parse_queue_size(value):
    """'auto' (None), or a positive number of requests."""
    if value.strip().lower() == "auto":
        return None
    try:
        size = int(value)
    except ValueError:
        size = 0
    if size <= 0:
        raise argparse.ArgumentTypeError(
            "must be 'auto' or a positive number of requests such as 32"
        )
    return size


def queue_size(args):
    """The requests admitted at once: --queue-size, raised to
    --max-concurrent-requests where it is set below them, as lanes the queue
    could not fill would never all run, or for auto twice
    --max-concurrent-requests, at least DEFAULT_QUEUE_SIZE."""
    if args.queue_size is not None:
        return max(args.queue_size, args.max_concurrent_requests)
    return max(DEFAULT_QUEUE_SIZE, 2 * args.max_concurrent_requests)


def parse_concurrent_requests(value):
    try:
        requests = int(value)
    except ValueError:
        requests = 0
    if not 1 <= requests <= MAX_CONCURRENT_REQUESTS:
        raise argparse.ArgumentTypeError(
            f"must be a number of requests from 1 to {MAX_CONCURRENT_REQUESTS}"
        )
    return requests


def parse_mtp_depth(value):
    """off, 0, or the tokens a chain of a Gemma 4 MTP drafter drafts, 1 to
    MAX_MTP_DEPTH (model::kMaximumMtpDepth)."""
    if value.strip().lower() == "off":
        return 0
    try:
        depth = int(value)
    except ValueError:
        depth = -1
    if not 0 <= depth <= MAX_MTP_DEPTH:
        raise argparse.ArgumentTypeError(
            f"must be off or a number of tokens from 0 to {MAX_MTP_DEPTH}"
        )
    return depth


def parse_mtp_keep_list(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("must name a keep-list file")
    return Path(value).expanduser().absolute()


def parse_organ(value):
    if not value.strip() or "," in value:
        raise argparse.ArgumentTypeError("must name an organ file without a comma")
    return Path(value).expanduser().absolute()


def _organs_text(paths):
    return ",".join(str(path) for path in paths)


def parse_ane_dense_ffn(value):
    try:
        rows = int(value)
    except ValueError:
        rows = 0
    if not MIN_ANE_DENSE_FFN_ROWS <= rows <= MAX_ANE_DENSE_FFN_ROWS:
        raise argparse.ArgumentTypeError(
            f"must be rows from {MIN_ANE_DENSE_FFN_ROWS} to {MAX_ANE_DENSE_FFN_ROWS}"
        )
    return rows


def parse_cpu_prefill(value):
    if value == "auto":
        return None
    if value == "off":
        return 0.0
    if value == "on":
        return CPU_PREFILL_SHARE
    try:
        share = float(value)
    except ValueError:
        share = math.nan
    if not 0 < share <= MAX_CPU_PREFILL_SHARE:
        raise argparse.ArgumentTypeError(
            f"must be auto, off, on or a share above 0 and up to {MAX_CPU_PREFILL_SHARE}"
        )
    return share


def parse_experts_per_token(value):
    try:
        experts = int(value)
    except ValueError:
        experts = 0
    if not 1 <= experts <= MAX_EXPERTS_PER_TOKEN:
        raise argparse.ArgumentTypeError(
            f"must be a number of experts from 1 to {MAX_EXPERTS_PER_TOKEN}"
        )
    return experts


def parse_decode_share(value):
    try:
        share = float(value)
    except ValueError:
        share = math.nan
    if not math.isfinite(share) or share < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative number such as 0.5")
    return share


# The G --decode-gap takes unless set, in milliseconds: the engine's own
# (kDefaultDecodeGapMilliseconds), which dev/tests/server/test_serve_options.py
# holds it to, as the app's tests hold the app's to it.
DEFAULT_DECODE_GAP_MS = 500
# The longest G --decode-gap takes, in milliseconds, as the engine takes it:
# its loop-stall budget, past which the server takes a silent engine for hung,
# as a client would a stream held silent as long.
MAX_DECODE_GAP_MS = SUPERVISION.loop_stall_ms


def parse_decode_gap(value):
    try:
        milliseconds = int(value)
    except ValueError:
        milliseconds = 0
    if not 1 <= milliseconds <= MAX_DECODE_GAP_MS:
        raise argparse.ArgumentTypeError(
            f"must be whole milliseconds from 1 to {MAX_DECODE_GAP_MS}"
        )
    return milliseconds


def parse_gpu_share(value):
    try:
        percent = int(value)
    except ValueError:
        percent = 0
    if not LEAST_GPU_SHARE_PERCENT <= percent <= 100:
        raise argparse.ArgumentTypeError(
            f"must be a whole percent from {LEAST_GPU_SHARE_PERCENT} to 100"
        )
    return percent


def parse_max_image_pixels(value):
    try:
        pixels = int(value)
    except ValueError:
        pixels = 0
    if not images.MIN_PIXELS <= pixels <= images.MAX_PIXELS:
        raise argparse.ArgumentTypeError(
            f"must be between {images.MIN_PIXELS} and {images.MAX_PIXELS} pixels"
        )
    return pixels


def parse_served_model_name(value):
    if (
        not isinstance(value, str)
        or not value
        or any(not c.isprintable() or c.isspace() or c in "\\%?#" for c in value)
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise argparse.ArgumentTypeError(
            "model alias must be a non-empty name without whitespace or URL delimiters"
        )
    return value


def parse_host(value):
    """An address to bind, which the bind checks, or unix:PATH with the path
    of a UNIX socket."""
    if unix_socket.path(value) == "":
        raise argparse.ArgumentTypeError(
            "unix: needs the socket's path, such as unix:/tmp/splash.sock"
        )
    return value


def parse_allowed_origin(value):
    """An --allowed-origin value as the server compares Origin headers with it."""
    try:
        return origins.parse_allowed_origin(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _origin_text(origin):
    """A parsed --allowed-origin value as parse_allowed_origin reads it back."""
    if origin == origins.ANY_ORIGIN:
        return origin
    scheme, host, port = origin
    authority = f"[{host}]" if ":" in host else host
    return f"{scheme}://{authority}" + ("" if port is None else f":{port}")


def parse_api_key(value):
    try:
        return validate_api_key(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def parse_reasoning_effort(value):
    effort = named_effort(value)
    if effort is None:
        raise argparse.ArgumentTypeError(
            f"must be one of {', '.join(REASONING_EFFORTS)}"
        )
    return effort


# Which requests --strict-thinking holds to their close of thinking: auto,
# those that may call a tool; on, every one; off, none.
STRICT_THINKING_MODES = ("auto", "on", "off")


def parse_strict_thinking(value):
    """A --strict-thinking mode; 1 and true spell on, 0 and false off, as
    SPLASH_STRICT_THINKING may."""
    mode = {"1": "on", "true": "on", "0": "off", "false": "off"}.get(
        value.strip().lower(), value.strip().lower()
    )
    if mode not in STRICT_THINKING_MODES:
        raise argparse.ArgumentTypeError(
            "must be auto, on (or 1, true) or off (or 0, false)"
        )
    return mode


def parse_sampling_default(value):
    """A --sampling-default NAME=VALUE as (name, number), a number a request
    may set (request_fields.sampling_refusal): `splash serve` refuses one
    before it downloads anything. The app's sampling fields (Sampling.parse)
    take the same names, forms and ranges."""
    name, separator, number = value.partition("=")
    if not separator or name not in SAMPLING_FIELDS:
        raise argparse.ArgumentTypeError(
            f"must be NAME=VALUE, NAME one of {', '.join(SAMPLING_FIELDS)}"
        )
    try:
        parsed = int(number) if name == "top_k" else float(number)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{name} must be {'an integer' if name == 'top_k' else 'a number'}"
        ) from None
    if (refusal := request_fields.sampling_refusal(name, parsed)) is not None:
        raise argparse.ArgumentTypeError(refusal)
    return name, parsed


def parse_thinking_token_budget(value):
    try:
        tokens = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a nonnegative integer") from None
    if tokens < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return tokens


# The help's option groups, in the order `splash serve --help` lists them:
# each group's key and title. The launcher's own model options and --port
# join "model" and "network".
GROUPS = (
    ("model", "model"),
    ("network", "network and access"),
    ("memory", "memory and context"),
    ("cache", "SSD cache"),
    ("api", "API"),
    ("requests", "requests"),
)


@dataclass(frozen=True)
class EngineArgument:
    """How the server passes an option on to the engine's serve-native. The
    server leaves out an optional one at the option's default, which must
    equal the engine's own (native_arguments_test.cpp pins the KV and state
    formats, verify rows, image patches, activations and weights)."""

    # The engine's flag, or the slot of its positional argument after
    # MODEL_DIRECTORY. An optional positional comes after every required
    # one, so leaving it out moves none.
    at: str | int
    # A parsed value as the engine's command line spells it.
    text: Callable[[object], str] = str
    # Written at the default too: the engine requires MAX_CONTEXT and
    # MAX_MEMORY.
    required: bool = False


def _auto_text(value):
    """A value whose default None the engine spells auto."""
    return "auto" if value is None else str(value)


def _cpu_prefill_text(share):
    """--cpu-prefill's share as both command lines spell it."""
    return _auto_text(share) if share is None or share else "off"


def _spelled(text):
    """The text of a switch, which the engine takes as a flag's value."""
    return lambda _value: text


@dataclass(frozen=True)
class ServeOption:
    """An option of both commands, how the launcher passes it on, and how
    the server passes it on to the engine (None: the server keeps it)."""

    flag: str
    # The key of the help group that lists it (GROUPS).
    group: str
    # add_argument's keywords, help included.
    options: dict
    # The environment variable that gives the default, in place of the
    # options' own.
    environment: str | None = None
    # A secret reaches the server in its environment variable, never on its
    # command line, where other processes can read it.
    secret: bool = False
    # A parsed value as the server's command line spells it.
    text: Callable[[object], str] = str
    engine: EngineArgument | None = None
    # What a model's family must have for the option to act on it, one of
    # the facts install/families.py reports: a fact of its layout, as the
    # engine gives it (experts, recurrent_state, ple_table, sparse_kv,
    # dense_ffn, mtp_drafter), or of its release (vision; reasoning_switch, its chat
    # format's effort reaching the model; prompt_switches_reasoning, the
    # effort turning its reasoning on and off; and thinking_budget, whether
    # a thinking budget caps its reasoning, ChatFormat.takes_thinking_budget).
    # None: every model.
    needs: str | None = None

    @property
    def dest(self):
        return self.flag.removeprefix("--").replace("-", "_")

    def default(self):
        if self.environment is not None:
            return os.environ.get(self.environment, self.options.get("default"))
        return self.options.get("default")


SERVE_OPTIONS = (
    ServeOption(
        "--host",
        "network",
        dict(
            type=parse_host,
            default="127.0.0.1",
            metavar="ADDRESS",
            help="HTTP bind address (default: 127.0.0.1; 0.0.0.0 for all IPv4 "
            "interfaces; unix:PATH for a UNIX socket); clients use an IP "
            "address, localhost or a name given with --allowed-host",
        ),
    ),
    ServeOption(
        "--allowed-host",
        "network",
        dict(
            action="append",
            default=[],
            metavar="HOST",
            help="additional HTTP Host name to accept, e.g. mymac.local; does not "
            "change the bind address (repeatable)",
        ),
    ),
    ServeOption(
        "--allowed-origin",
        "network",
        dict(
            action="append",
            default=[],
            type=parse_allowed_origin,
            metavar="ORIGIN",
            help="origin whose pages may call the API from a browser or webview, "
            "e.g. tauri://localhost; '*' for any (repeatable)",
        ),
        text=_origin_text,
    ),
    ServeOption(
        "--api-key",
        "network",
        dict(
            type=parse_api_key,
            metavar="KEY",
            help="require this key as a bearer token or x-api-key on every route "
            "but the chat page, /health and /ready (default: SPLASH_API_KEY)",
        ),
        environment="SPLASH_API_KEY",
        secret=True,
    ),
    ServeOption(
        "--no-webui",
        "network",
        dict(action="store_true", default=False, help="disable the chat page"),
    ),
    ServeOption(
        "--max-memory",
        "memory",
        dict(
            type=parse_max_memory,
            default=None,
            metavar="SIZE",
            help="Metal memory budget in place of the automatic one, e.g. 28G, up "
            "to the GPU's recommended working set less a margin (default: auto, "
            "which also leaves a tenth of the Mac's memory unwired)",
        ),
        engine=EngineArgument(1, text=_auto_text, required=True),
    ),
    ServeOption(
        "--max-context",
        "memory",
        dict(
            type=parse_max_context,
            default=None,
            metavar="TOKENS",
            help="context token limit, e.g. 100K or 1M (K = 1024 tokens, M = "
            "1000000 tokens), up to the model's limit, at most "
            f"{MAX_CONTEXT_TOKENS}; past its "
            "native window a model with YaRN turns it on, which is static and "
            "changes answers at every length, so pass more than the native "
            "window only when a request needs it (default: auto, the native "
            "window or the most memory holds; a MoE model's experts come "
            "before any context past 64K tokens, so a longer TOKENS than auto "
            "serves reads more of them from the SSD)",
        ),
        engine=EngineArgument(0, text=_auto_text, required=True),
    ),
    ServeOption(
        "--ple-memory",
        "memory",
        dict(
            type=parse_ple_memory,
            default=None,
            metavar="SIZE",
            help="RAM row cache of the PLE n-gram table of a model that has one "
            "(Qwen3.8-Flash-Next, Qwen4-35B-A3B), e.g. 2G, which streams the "
            "rest from the SSD; off loads the whole table, 28.8 GB of "
            "Flash-Next's IQ4_NL GGUF, 11.5 GB of Qwen4-35B-A3B's "
            "(default: auto, a cache of at most the "
            "rows of a 128K-token prompt, less where memory is short)",
        ),
        engine=EngineArgument("--ple-memory"),
        needs="ple_table",
    ),
    ServeOption(
        "--ple-file-cache",
        "memory",
        dict(
            choices=("on", "off", "auto"),
            default="auto",
            help="read the streamed PLE table's rows through the macOS file "
            "cache, so that rows read before, by this server or an earlier "
            "one, are copies of their kept pages instead of SSD reads (three "
            "a row of an MLX checkpoint, one of a GGUF): on while macOS "
            "reports normal memory pressure; auto only an MLX checkpoint's "
            "table on a Mac of 48 GB or more, while its file cache is also "
            "above its floor, and as off otherwise; off reads every row "
            "uncached; the pages are outside --max-memory, macOS takes them "
            "back as other file pages, and they are dropped under memory "
            "pressure (default: auto)",
        ),
        engine=EngineArgument("--ple-file-cache"),
        needs="ple_table",
    ),
    ServeOption(
        "--expert-memory",
        "memory",
        dict(
            type=parse_expert_memory,
            default=None,
            metavar="SIZE",
            help="RAM for the routed experts of a MoE model, e.g. 16G: they "
            "stream through a store of exactly this size, which neither grows "
            "nor gives memory back, and read the other experts from the SSD "
            "when a token routes them; a size that holds every expert, or "
            "off, loads them all (default: auto, which loads them all where "
            "memory holds them, and otherwise gives them what the context "
            "leaves, giving back down to their floor while requests need it; "
            "see streamed experts)",
        ),
        engine=EngineArgument("--expert-memory"),
        needs="experts",
    ),
    ServeOption(
        "--expert-file-cache",
        "memory",
        dict(
            choices=("off", "on"),
            default="off",
            help="whether the reads of streamed experts a decode step waits "
            "for go through the macOS file cache while memory pressure is "
            "normal (default: off): on keeps them as reclaimable file pages "
            "outside --max-memory, up to about the size of the expert files, "
            "so an expert read before is no SSD read, and a read that finds "
            "no page can take longer; see streamed experts",
        ),
        engine=EngineArgument("--expert-file-cache"),
        needs="experts",
    ),
    ServeOption(
        "--sparse-kv-memory",
        "memory",
        dict(
            type=parse_sparse_kv_memory,
            default=None,
            metavar="SIZE",
            help="RAM cache of the KV blocks a block-sparse model (Qwen3.8-"
            "Flash-Next, Qwen4-35B-A3B) reads of requests whose KV is on the SSD, e.g. "
            "1200M; never below its floor (default: auto, the memory the plan "
            "sets aside to read their history)",
        ),
        engine=EngineArgument("--sparse-kv-memory"),
        needs="sparse_kv",
    ),
    ServeOption(
        "--weights",
        "memory",
        dict(
            choices=("original", "auto"),
            default="original",
            help="how a model's weights load (default: original): original loads "
            "every weight as the model's files store it; auto loads the BF16 "
            "and F16 projections, experts and output head in the form the "
            "engine picks, Q8_0 at about half their memory and of the bytes "
            "a token reads, as Splash 1.7.3 loaded a checkpoint's; experts "
            "MXFP8 holds exactly load as MXFP8 under either",
        ),
        engine=EngineArgument("--weights"),
    ),
    ServeOption(
        "--kv-format",
        "memory",
        dict(
            choices=("int8", "bf16", "nvfp4", "q4_gs32_zpf16"),
            default="int8",
            help="target KV cache storage (default: int8); bf16 uses about "
            "twice the memory; nvfp4, for Qwen4-35B-A3B alone, and "
            "q4_gs32_zpf16, for Muse Glimmer alone, store the 4-bit KV the "
            "model was trained with, Muse Glimmer's sliding windows staying "
            "bf16",
        ),
        engine=EngineArgument("--kv-format"),
    ),
    ServeOption(
        "--state-format",
        "memory",
        dict(
            choices=("fp32", "bf16"),
            default="fp32",
            help="recurrent state storage of running requests (default: fp32); "
            "bf16 halves it, so that memory runs more requests at once, and "
            "rounds it each time it is stored; cached states store int8 codes "
            "in either format unless --cached-states exact",
        ),
        engine=EngineArgument("--state-format"),
        needs="recurrent_state",
    ),
    ServeOption(
        "--cached-states",
        "memory",
        dict(
            choices=("int8", "exact"),
            default="int8",
            help="recurrent state storage of cached states (default: int8): int8 "
            "codes take about a quarter of an fp32 state, and a restored state "
            "can differ at near ties; exact keeps --state-format's, so a "
            "restore gives back the state it cached, but the rows after it are "
            "computed again in chunks of their own and the draft's context comes "
            "back from 4-bit codes, so a request the cache serves need not "
            "repeat a cold one's output",
        ),
        engine=EngineArgument("--cached-states"),
        needs="recurrent_state",
    ),
    ServeOption(
        "--idle-release",
        "memory",
        dict(
            type=parse_idle_release,
            default=None,
            metavar="DURATION",
            help="time without a request before the engine unwires its memory and "
            "frees the weights, its steps' scratch and the cache's memory: "
            "seconds, or with an s, m or h suffix, e.g. 30m (default: 10m); off "
            "keeps them, though POST /v1/memory/release still frees them",
        ),
        text=idle_release_text,
        engine=EngineArgument("--idle-release", text=idle_release_text),
    ),
    ServeOption(
        "--max-cache-disk",
        "cache",
        dict(
            type=parse_max_cache_disk,
            default=None,
            metavar="SIZE",
            help="SSD quota for cached KV pages and states: auto follows the "
            "volume, a quarter of its free space beyond a floor of 10G (5%% of "
            "a volume under 200G), at most 32G; a size such as 16G is held as "
            "given while the volume keeps that floor; 0 disables (default: auto)",
        ),
        engine=EngineArgument(2),
    ),
    ServeOption(
        "--max-cache-disk-writes",
        "cache",
        dict(
            type=parse_max_cache_disk_writes,
            default=0,
            metavar="SIZE",
            help="the most the SSD cache writes a day, e.g. 200G; once it is "
            "spent the cache keeps to memory until it refills (default: 0, no "
            "limit)",
        ),
        engine=EngineArgument("--max-cache-disk-writes"),
    ),
    ServeOption(
        "--cache-history-spacing",
        "cache",
        dict(
            type=parse_cache_history_spacing,
            default=DEFAULT_CACHE_HISTORY_SPACING,
            metavar="TOKENS",
            help="how far apart the SSD cache writes the points of a "
            "conversation's earlier turns once it goes on, from 4K: a turn "
            "regenerated or edited there recomputes from the nearest one, so a "
            "smaller spacing recomputes less and writes more (default: 8K)",
        ),
        engine=EngineArgument("--cache-history-spacing"),
    ),
    ServeOption(
        "--log-reuse-divergence",
        "cache",
        dict(
            choices=("on", "off"),
            default="off",
            help="log, for each request whose prompt parts from the cached "
            "KV before its end, where it parts and up to 8 token ids of the "
            "cached block and of the prompt from there: ids only, never text "
            "(default: off)",
        ),
        engine=EngineArgument("--log-reuse-divergence"),
    ),
    ServeOption(
        "--persistent-cache",
        "cache",
        dict(
            action="store_true",
            default=False,
            help="keep the SSD cache across restarts",
        ),
        engine=EngineArgument("--persistent-cache", text=_spelled("on")),
    ),
    ServeOption(
        "--cache-dir",
        "cache",
        dict(
            type=parse_cache_dir,
            default=None,
            metavar="DIRECTORY",
            help="where --persistent-cache keeps its files; needs "
            "--persistent-cache (default: ~/Library/Caches/Splash/prefix-cache)",
        ),
        engine=EngineArgument("--cache-dir"),
    ),
    ServeOption(
        "--served-model-name",
        "api",
        dict(
            action="append",
            default=[],
            type=parse_served_model_name,
            metavar="NAME",
            help="additional API model name (repeatable); responses report the "
            "loaded model ID unless --announce-served-name",
        ),
    ),
    ServeOption(
        "--announce-served-name",
        "api",
        dict(
            action="store_true",
            default=False,
            help="report the first --served-model-name in API responses and list "
            "it first in /v1/models; /status keeps the loaded model ID (needs "
            "--served-model-name)",
        ),
    ),
    ServeOption(
        "--sampling-default",
        "api",
        dict(
            action="append",
            default=[],
            type=parse_sampling_default,
            metavar="NAME=VALUE",
            help="the value of a sampling parameter for requests that set "
            "none (repeatable): "
            + ", ".join(SAMPLING_FIELDS)
            + " (default: the served family's published sampling for "
            "temperature, top_p and top_k, else the value that leaves the "
            "logits unchanged)",
        ),
        text=lambda item: f"{item[0]}={item[1]}",
    ),
    ServeOption(
        "--reasoning-effort",
        "api",
        dict(
            type=parse_reasoning_effort,
            metavar="EFFORT",
            help="effort of every Chat, Responses and Messages request, whatever "
            "the request asks: "
            + ", ".join(REASONING_EFFORTS[:-1])
            + f" or {REASONING_EFFORTS[-1]}; none (or off) turns thinking off "
            "(default: SPLASH_REASONING_EFFORT, else each request's own)",
        ),
        environment="SPLASH_REASONING_EFFORT",
        needs="reasoning_switch",
    ),
    ServeOption(
        "--default-reasoning-effort",
        "api",
        dict(
            type=parse_reasoning_effort,
            metavar="EFFORT",
            help="effort of Chat and Responses requests that set none: "
            + ", ".join(REASONING_EFFORTS[:-1])
            + f" or {REASONING_EFFORTS[-1]}, off being none (default: "
            "SPLASH_DEFAULT_REASONING_EFFORT, else the model template's)",
        ),
        environment="SPLASH_DEFAULT_REASONING_EFFORT",
        needs="reasoning_switch",
    ),
    ServeOption(
        "--thinking-token-budget",
        "api",
        dict(
            type=parse_thinking_token_budget,
            metavar="N",
            help="thinking tokens of a request that sets no "
            "thinking_token_budget, after which its thinking closes (default: "
            "SPLASH_THINKING_TOKEN_BUDGET, else no cap)",
        ),
        environment="SPLASH_THINKING_TOKEN_BUDGET",
        needs="thinking_budget",
    ),
    ServeOption(
        "--strict-thinking",
        "api",
        dict(
            type=parse_strict_thinking,
            nargs="?",
            const="on",
            default="off",
            metavar="auto|on|off",
            help="while a request's thinking is open, never end its output on "
            "a stop token: some reasoning models end a turn inside their "
            "thinking, which leaves an answer of reasoning alone. auto holds "
            "only the requests that offer tools, an agent's turns; on every "
            "thinking request; off none. A request generated under a grammar "
            "ends no thinking on a stop token either way; the flag alone is on "
            "(default: SPLASH_STRICT_THINKING, else off)",
        ),
        environment="SPLASH_STRICT_THINKING",
        needs="prompt_switches_reasoning",
    ),
    ServeOption(
        "--thinking-end-text",
        "api",
        dict(
            metavar="TEXT",
            help="text that ends thinking where a thinking budget runs out, such "
            "as a sentence that turns to the answer, then </think> as its last "
            "token, which stands for the model's own close of thinking (Inkling "
            f"2's <|end_message|>); at most {MAX_THINKING_END_TOKENS} tokens (default: "
            "SPLASH_THINKING_END_TEXT, else the close the chat template writes "
            "after a reasoning)",
        ),
        environment="SPLASH_THINKING_END_TEXT",
        needs="thinking_budget",
    ),
    ServeOption(
        "--chat-template-file",
        "api",
        dict(
            type=parse_chat_template_file,
            default=None,
            metavar="FILE",
            help="a Jinja chat template to render every request with, in place "
            "of the model's own; read once at startup (default: the model's)",
        ),
    ),
    ServeOption(
        "--max-request-size",
        "requests",
        dict(
            type=parse_request_size,
            default=DEFAULT_MAX_REQUEST_BYTES,
            metavar="SIZE",
            help="maximum HTTP request body size, e.g. 128M (default: 128M); "
            "shared input budget is max(512M, twice this limit)",
        ),
    ),
    ServeOption(
        "--max-image-pixels",
        "requests",
        dict(
            type=parse_max_image_pixels,
            default=images.MAX_PIXELS,
            metavar="PIXELS",
            help=f"maximum resized pixels per image, {images.MIN_PIXELS}–"
            f"{images.MAX_PIXELS} (default: {images.MAX_PIXELS}); for "
            "Inkling-2-Mini, PIXELS / 256 is the most 20-pixel patches an "
            "image keeps its size within "
            f"({images.max_patches(images.MAX_PIXELS):,} at the default); "
            "bounds the vision scratch one image needs",
        ),
        engine=EngineArgument(
            "--max-image-patches", text=lambda pixels: str(images.max_patches(pixels))
        ),
        needs="vision",
    ),
    ServeOption(
        "--image-soft-tokens",
        "requests",
        dict(
            type=int,
            choices=images.GEMMA4_SOFT_TOKEN_CHOICES,
            default=images.GEMMA4_SOFT_TOKENS,
            metavar="TOKENS",
            help="for Gemma 4, the soft tokens an image takes when its request "
            "names no budget (image_url.max_soft_tokens, or detail: low 70, "
            "high 1120), one of "
            + ", ".join(map(str, images.GEMMA4_SOFT_TOKEN_CHOICES))
            + f" (default: {images.GEMMA4_SOFT_TOKENS})",
        ),
        needs="vision",
    ),
    ServeOption(
        "--request-timeout",
        "requests",
        dict(
            type=parse_request_timeout,
            default=None,
            metavar="DURATION",
            help="time before a queued or in-flight request expires with 504: "
            "seconds, or with an s, m or h suffix, e.g. 30m (default: none)",
        ),
    ),
    ServeOption(
        "--shutdown-timeout",
        "requests",
        dict(
            type=parse_shutdown_timeout,
            default=DEFAULT_SHUTDOWN_TIMEOUT,
            metavar="DURATION",
            help="on a stop (SIGTERM or Ctrl+C), the time requests already "
            "running get to finish while new and waiting ones get 503; a second "
            "signal stops at once: seconds, or with an s suffix, at most "
            f"{MAX_SHUTDOWN_TIMEOUT:g}; 0 or off ends them at once (default: "
            f"{DEFAULT_SHUTDOWN_TIMEOUT:g})",
        ),
        text=lambda seconds: "off" if seconds == 0 else str(seconds),
    ),
    ServeOption(
        "--queue-size",
        "requests",
        dict(
            type=parse_queue_size,
            default=None,
            metavar="REQUESTS",
            help="requests admitted at once, running or waiting, at least "
            "--max-concurrent-requests; more get 503 (default: auto, twice "
            f"--max-concurrent-requests and at least {DEFAULT_QUEUE_SIZE})",
        ),
    ),
    ServeOption(
        "--max-concurrent-requests",
        "requests",
        dict(
            type=parse_concurrent_requests,
            default=DEFAULT_CONCURRENT_REQUESTS,
            metavar="REQUESTS",
            help="requests the engine runs at once, 1 to "
            f"{MAX_CONCURRENT_REQUESTS}; more let more clients be answered "
            "together, each slower, and take memory for their states and "
            "arenas: where that streams more of the weights or leaves less "
            "context than four would, the start logs both, and /status "
            "reports four's context; for 32 or more, --state-format bf16 "
            "lets memory run more of them (default: "
            f"{DEFAULT_CONCURRENT_REQUESTS})",
        ),
        engine=EngineArgument("--max-concurrent-requests"),
    ),
    ServeOption(
        "--decode-share",
        "requests",
        dict(
            type=parse_decode_share,
            default=None,
            metavar="SHARE",
            help="decode time owed per unit of prefill time while other requests "
            "decode: higher keeps their output faster beside a long prompt and "
            "slows that prompt (default: 0.5; 0 alternates one command each)",
        ),
        engine=EngineArgument("--decode-share"),
    ),
    ServeOption(
        "--decode-gap",
        "requests",
        dict(
            type=parse_decode_gap,
            default=DEFAULT_DECODE_GAP_MS,
            metavar="MS",
            help="the longest a prompt's prefill runs at once while other "
            f"requests decode, in milliseconds from 1 to {MAX_DECODE_GAP_MS}: "
            "their wait between tokens stays within about it and one decode "
            "cycle, which it bounds too while that prompt waits; lower keeps "
            "their output smoother, slows that prompt and verifies fewer "
            "draft rows a cycle beside it, and shortens its prefill down to "
            "512 rows at once (the Neural Engine split's least rows where "
            "the split is on) or one layer of a pass, so where those already "
            "take longer it changes only the decode cycle's bound "
            f"(default: {DEFAULT_DECODE_GAP_MS})",
        ),
        engine=EngineArgument("--decode-gap"),
    ),
    ServeOption(
        "--gpu-share",
        "requests",
        dict(
            type=parse_gpu_share,
            default=100,
            metavar="PERCENT",
            help="the share of the time the engine keeps the GPU at work, "
            f"{LEAST_GPU_SHARE_PERCENT} to 100: below 100 each command, prefill "
            "or decode, owes a pause of its time times 100 / PERCENT - 1, which "
            "the engine waits once 50 ms is owed, so that the GPU draws less "
            "power and the fans may slow down while answers come about that "
            "much slower; POST /v1/gpu-share changes it while the server runs "
            "(default: 100, no pauses)",
        ),
        engine=EngineArgument("--gpu-share"),
    ),
    ServeOption(
        "--disable-ane",
        "requests",
        dict(
            action="store_true",
            default=False,
            help="prefill on the GPU alone (default: a dense model's long "
            "prompts also use the Neural Engine when that is faster)",
        ),
        engine=EngineArgument("--ane", text=_spelled("off")),
        needs="dense_ffn",
    ),
    ServeOption(
        "--recalibrate-ane",
        "requests",
        dict(
            action="store_true",
            default=False,
            help="calibrate the Neural Engine's share of long prompts again at "
            "this start instead of taking the one this Mac kept",
        ),
        engine=EngineArgument("--ane-calibration", text=_spelled("again")),
        needs="dense_ffn",
    ),
    ServeOption(
        "--activations",
        "requests",
        dict(
            choices=("auto", "bf16"),
            help="on M5 and later, auto rounds activations to 8 bits where the "
            "GPU multiplies them twice as fast and leaves the others bf16: long "
            "prompts through MLX 4-, 5- and 8-bit weights in groups of 64 and "
            "Q8_0 ones, rotated PQ2_0 decode and attention over the INT8 KV "
            "cache; bf16 keeps every activation "
            "bf16, for evaluations and bf16 parity (default: the model's: bf16 "
            "for Inkling-2, Qwen4-35B-A3B and Muse Glimmer, and auto for "
            "every other model)",
        ),
        engine=EngineArgument("--activations"),
    ),
    ServeOption(
        "--loop-adapter",
        "requests",
        dict(
            type=parse_loop_adapter,
            default=None,
            metavar="FOLDER",
            help="a looped Qwen4 adapter's folder (loop_adapter_mlx.json and "
            ".safetensors, as Looped-Qwen4-35B-A3B ships them), local or of a "
            "Hub repository as OWNER/REPO:FOLDER, such as "
            "sliderforthewin/Looped-Qwen4-35B-A3B:mlx/default_t2, which runs "
            "the loop it names over a Qwen4-35B-A3B target: its middle layers "
            "two or three times a token, with the KV and state of each pass "
            "(default: none)",
        ),
        engine=EngineArgument("--loop-adapter"),
        needs="loops",
    ),
    ServeOption(
        "--verify-rows",
        "requests",
        dict(
            choices=("auto", "all"),
            default="auto",
            help="rows each decode cycle verifies: all verifies every eligible row of "
            "each lane's draft block. To repeat greedy or seeded output, run one "
            "request at a time with the same cached prefixes and memory to spare: "
            "a repeat the prefix cache serves can differ, so compare cold runs, "
            "each with a fresh cache_salt "
            "(default: auto, where each cycle takes the step of the most "
            "expected accepted tokens per cost, by the costs the Mac measured "
            "at a start and the cost of a long history and the acceptance "
            "learned from earlier cycles, or, on a model whose experts "
            "stream, the rows worth their time by its cycles' cost line, "
            "which is faster but lets those outputs differ from run to run)",
        ),
        engine=EngineArgument("--verify-rows"),
    ),
    ServeOption(
        "--mtp-depth",
        "requests",
        dict(
            type=parse_mtp_depth,
            default=DEFAULT_MTP_DEPTH,
            metavar="TOKENS",
            help="tokens each chain of a Gemma 4 checkpoint's MTP drafter "
            f"drafts, 1 to {MAX_MTP_DEPTH}, for the target to verify on a "
            "model served without a draft; off (0) loads no drafter "
            f"(default: {DEFAULT_MTP_DEPTH})",
        ),
        text=lambda depth: "off" if depth == 0 else str(depth),
        engine=EngineArgument("--mtp-depth"),
        needs="mtp_drafter",
    ),
    ServeOption(
        "--mtp-precision",
        "requests",
        dict(
            choices=("4bit", "bf16"),
            default="4bit",
            help="how a Gemma 4 MTP drafter's projections load: 4bit "
            "quantizes them as MLX's affine 4-bit, bf16 keeps them as stored, "
            "about four times the memory and bytes a draft reads (default: "
            "4bit)",
        ),
        engine=EngineArgument("--mtp-precision"),
        needs="mtp_drafter",
    ),
    ServeOption(
        "--mtp-keep-list",
        "requests",
        dict(
            type=parse_mtp_keep_list,
            default=None,
            metavar="FILE",
            help="the tokens a Gemma 4 MTP drafter may draft: a file whose "
            "first line is '# splash-keep-list v1 vocab=N', N the model's "
            "vocabulary, then one token id a line, ascending; its head reads "
            "those rows alone, and the target still verifies every draft, so "
            "answers do not change; the start refuses a malformed file "
            "(default: every token)",
        ),
        engine=EngineArgument("--mtp-keep-list"),
        needs="mtp_drafter",
    ),
    ServeOption(
        "--output-keep-list",
        "requests",
        dict(
            type=parse_mtp_keep_list,
            default=None,
            metavar="FILE",
            help="LOSSY: the tokens a Gemma 4 MLX checkpoint may write: a "
            "file as --mtp-keep-list's; its output head, and a DFlash2 "
            "draft's, reads those rows alone, so a token off the list is never "
            "selected or sampled and answers can differ from the full "
            "model's; a prompt may still hold any token; the start refuses a "
            "malformed file and one without a stop, reasoning or tool-call "
            "token of the chat format (default: every token)",
        ),
        engine=EngineArgument("--output-keep-list"),
    ),
    ServeOption(
        "--organ",
        "requests",
        dict(
            action="append",
            default=[],
            type=parse_organ,
            metavar="FILE",
            help="LOSSY: a CORTEX organ file (organ.safetensors: A, b, B, "
            "optional mu, sd) a Gemma 4 MLX checkpoint's final-normed rows "
            "pass before its head: h + relu(A r(h) + b) B where it fires; "
            "rows it does not fire in are unchanged; /status 'organs' counts "
            "its fires (repeatable, at most 8 with --organ-observe)",
        ),
        engine=EngineArgument("--organs", text=_organs_text),
    ),
    ServeOption(
        "--organ-observe",
        "requests",
        dict(
            action="append",
            default=[],
            type=parse_organ,
            metavar="FILE",
            help="an organ file as --organ's that only counts where it "
            "fires (/status 'organs') and changes no output (repeatable)",
        ),
        engine=EngineArgument("--organs-observe", text=_organs_text),
    ),
    ServeOption(
        "--experts-per-token",
        "requests",
        dict(
            type=parse_experts_per_token,
            default=None,
            metavar="N",
            help="routed experts a Gemma 4 token takes, 1 to "
            f"{MAX_EXPERTS_PER_TOKEN} and at most the model's experts; "
            "its persistent cache is its own (default: the model's, 8)",
        ),
        engine=EngineArgument("--experts-per-token"),
    ),
    ServeOption(
        "--expert-weight-scale",
        "requests",
        dict(
            choices=("raw", "mass"),
            default="raw",
            help="the weights of a Gemma 4 token's routed experts under "
            "--experts-per-token: raw, the softmax of the chosen experts' "
            "scores, as the model routes its own count; mass, the MoE "
            "output after its norm times the chosen experts' share of the "
            "model's own count's softmax mass (default: raw)",
        ),
        engine=EngineArgument("--expert-weight-scale"),
    ),
    ServeOption(
        "--ane-dense-ffn",
        "requests",
        dict(
            type=parse_ane_dense_ffn,
            default=None,
            metavar="ROWS",
            help="run a Gemma 4 target's dense FFN whole on the Neural "
            "Engine, beside the experts on the GPU, in prefill chunks of "
            f"ROWS or more ({MIN_ANE_DENSE_FFN_ROWS} to "
            f"{MAX_ANE_DENSE_FFN_ROWS}); off by default",
        ),
        engine=EngineArgument("--ane-dense-ffn"),
    ),
    ServeOption(
        "--ane-dense-ffn-precision",
        "requests",
        dict(
            choices=("w8a8", "fp16"),
            default="w8a8",
            help="the values --ane-dense-ffn's Neural Engine FFN reads: "
            "w8a8, int8 weights and activations; fp16, fp16 weights and "
            "activations from the same planes (default: w8a8)",
        ),
        engine=EngineArgument("--ane-dense-ffn-precision"),
    ),
    ServeOption(
        "--cpu-prefill",
        "requests",
        dict(
            type=parse_cpu_prefill,
            default=None,
            metavar="auto|off|on|SHARE",
            help="let the performance cores compute SHARE (on: "
            f"{CPU_PREFILL_SHARE}, at most {MAX_CPU_PREFILL_SHARE}) of a Gemma 4 "
            "target's attention input projections beside the GPU, in prefill "
            "chunks of 1024 rows or more (default: auto, on for an 18-core M3 "
            "Pro, where it was measured, and off elsewhere)",
        ),
        text=_cpu_prefill_text,
        engine=EngineArgument("--cpu-prefill", _cpu_prefill_text),
    ),
    ServeOption(
        "--ane-attention",
        "requests",
        dict(
            choices=("off", "on", "auto"),
            default="off",
            help="let the Neural Engine attend the oldest whole pieces of 4096 "
            "tokens of a Gemma 4 26B-A4B target's long prompts, in its full "
            "layers, beside the GPU (auto: on Apple9 GPUs; default: off)",
        ),
        engine=EngineArgument("--ane-attention"),
    ),
    ServeOption(
        "--allow-idle-sleep",
        "requests",
        dict(
            action="store_true",
            default=False,
            help="let the Mac sleep automatically while requests run (default: it "
            "stays awake until they finish; the display may still sleep)",
        ),
        engine=EngineArgument("--idle-sleep", text=_spelled("allow")),
    ),
)


def option_groups(parser):
    """The help groups of `parser`, by key, created in GROUPS order. The
    server's parser leaves "model" empty, and help omits an empty group."""
    return {key: parser.add_argument_group(title) for key, title in GROUPS}


def add_serve_arguments(parser, groups=None):
    """Add every shared option to its group of `parser`, from
    option_groups(parser) unless the caller made them. Defaults from the
    environment are read now, and checked like a value given on the command
    line; a list default is copied, so no parse returns the table's own
    list."""
    if groups is None:
        groups = option_groups(parser)
    for option in SERVE_OPTIONS:
        groups[option.group].add_argument(
            option.flag, **{**option.options, "default": copy.copy(option.default())}
        )


def check_serve_arguments(parser, args):
    """The checks of the shared options that involve more than one."""
    if args.announce_served_name and not args.served_model_name:
        parser.error("--announce-served-name needs --served-model-name")
    if args.persistent_cache and args.max_cache_disk == 0:
        parser.error(
            "--persistent-cache needs the SSD cache --max-cache-disk 0 turns off"
        )
    if args.max_cache_disk_writes and args.max_cache_disk == 0:
        parser.error(
            "--max-cache-disk-writes needs the SSD cache --max-cache-disk 0 turns off"
        )
    if (
        args.cache_history_spacing != DEFAULT_CACHE_HISTORY_SPACING
        and args.max_cache_disk == 0
    ):
        parser.error(
            "--cache-history-spacing needs the SSD cache --max-cache-disk 0 turns off"
        )
    if args.cache_dir is not None and not args.persistent_cache:
        parser.error("--cache-dir needs --persistent-cache")
    if args.recalibrate_ane and args.disable_ane:
        parser.error(
            "--recalibrate-ane needs the Neural Engine --disable-ane turns off"
        )
    if args.reasoning_effort is not None and args.default_reasoning_effort is not None:
        parser.error(
            "--default-reasoning-effort (SPLASH_DEFAULT_REASONING_EFFORT) sets "
            "the effort of requests that set none, and --reasoning-effort "
            "(SPLASH_REASONING_EFFORT) leaves none: it sets every request's"
        )


def serve_argv(args):
    """The server's command line for the shared options `args` sets to other
    than their defaults; the server reads the defaults itself."""
    argv = []
    for option in SERVE_OPTIONS:
        value = getattr(args, option.dest)
        if option.secret or value == option.default():
            continue
        if option.options.get("action") == "store_true":
            argv.append(option.flag)
        elif option.options.get("action") == "append":
            argv.extend(f"{option.flag}={option.text(item)}" for item in value)
        else:
            argv.append(f"{option.flag}={option.text(value)}")
    return argv


def engine_argv(args):
    """The engine's arguments after MODEL_DIRECTORY for the options `args`
    sets: the positional ones, then the flags (EngineArgument)."""
    positional, flags = {}, []
    for option in SERVE_OPTIONS:
        engine = option.engine
        value = getattr(args, option.dest)
        if engine is None or (value == option.default() and not engine.required):
            continue
        if isinstance(engine.at, int):
            positional[engine.at] = engine.text(value)
        else:
            flags.extend((engine.at, engine.text(value)))
    return [positional[position] for position in sorted(positional)] + flags


def serve_environment(args):
    """The environment the server reads the shared secrets from."""
    return {
        option.environment: getattr(args, option.dest)
        for option in SERVE_OPTIONS
        if option.secret and getattr(args, option.dest) is not None
    }

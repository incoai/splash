"""Options that `splash serve` and the server share. Standard library only: the launcher
parses them before .venv exists."""

import argparse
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

# The longest context any model family serves; one model's may be shorter.
MAX_CONTEXT_TOKENS = 1048576
# The suffixes of a --max-context: K is 1024 tokens, M a million.
_CONTEXT_UNITS = {"K": 1024, "M": 1000000}
# In tokens; both must equal the engine's own values.
DEFAULT_CACHE_HISTORY_SPACING = 8192
MIN_CACHE_HISTORY_SPACING = 4096
# The spacing --cache-point-spacing takes, by default its least
# (WriteBehind::kMinimumTokens), and the rows of a prefill chunk
# (ExecutionLimits::prefillTokenBudget), which --prefill-checkpoints counts in.
DEFAULT_CACHE_POINT_SPACING = 2048
PREFILL_CHUNK_TOKENS = 2048
# The routed experts NemoChonk takes a token, by default and at most
# (NemoChonk::expertsPerToken).
MODEL_EXPERTS_PER_TOKEN = 10
DEFAULT_MAX_REQUEST_BYTES = 128 * 1024 * 1024
DEFAULT_QUEUE_SIZE = 32
# Both must equal the engine's own values.
DEFAULT_CONCURRENT_REQUESTS = 4
MAX_CONCURRENT_REQUESTS = 64
DEFAULT_PORT = 8000
_SIZE_UNITS = {None: 1, "K": 1024, "M": 1024**2, "G": 1024**3}
# K, M or G, each also with B or iB; without one the number is whole.
_SIZE = re.compile(r"(\d+(\.\d+)?)(?:([KMG])(?:I?B)?)?")
# A model ID is OWNER/REPO by the Hub's rule, then optionally :VARIANT for a GGUF.
REPO_ID = re.compile(
    r"[A-Za-z0-9_](?:[A-Za-z0-9._-]*[A-Za-z0-9_])?/"
    r"[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?"
)
VARIANT_SEPARATOR = ":"
VARIANT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def check_repo_id(value):
    """`value` if it is a full Hugging Face repository ID, else ValueError."""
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
    """A model ID's repository ID and variant, None without one."""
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
    """'auto' (None), or a token count with an optional suffix."""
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
    tokens = _token_count(value.strip().upper())
    if not MIN_CACHE_HISTORY_SPACING <= tokens <= MAX_CONTEXT_TOKENS:
        raise argparse.ArgumentTypeError(
            f"must be a token count from 4K up to {MAX_CONTEXT_TOKENS}, "
            "such as 8K or 16K (K = 1024 tokens)"
        )
    return tokens


def parse_cache_point_spacing(value):
    """A token count with an optional _CONTEXT_UNITS suffix, from
    DEFAULT_CACHE_POINT_SPACING up to MAX_CONTEXT_TOKENS."""
    tokens = _token_count(value.strip().upper())
    if not DEFAULT_CACHE_POINT_SPACING <= tokens <= MAX_CONTEXT_TOKENS:
        raise argparse.ArgumentTypeError(
            f"must be a token count from 2K up to {MAX_CONTEXT_TOKENS}, such as 4K"
        )
    return tokens


def parse_prefill_checkpoints(value):
    """0 for none, or whole prefill chunks of PREFILL_CHUNK_TOKENS as a token
    count with an optional _CONTEXT_UNITS suffix."""
    if value.strip() == "0":
        return 0
    tokens = _token_count(value.strip().upper())
    if not 0 < tokens <= MAX_CONTEXT_TOKENS or tokens % PREFILL_CHUNK_TOKENS:
        raise argparse.ArgumentTypeError("use 0 for none, or a multiple of 2K tokens")
    return tokens


def parse_output_keep_list(value):
    if not value:
        raise argparse.ArgumentTypeError("needs a file")
    return os.path.abspath(value)


def parse_experts_per_token(value):
    try:
        experts = int(value)
    except ValueError:
        experts = 0
    if not 1 <= experts <= MODEL_EXPERTS_PER_TOKEN:
        raise argparse.ArgumentTypeError(
            f"must be a number of experts from 1 to {MODEL_EXPERTS_PER_TOKEN}"
        )
    return experts


def _token_count(text):
    """0 for text that is no token count; `text` must be uppercase."""
    number, multiplier = text, 1
    if text[-1:] in _CONTEXT_UNITS:
        number, multiplier = text[:-1], _CONTEXT_UNITS[text[-1]]
    try:
        return int(number) * multiplier
    except ValueError:
        return 0


def _size(value, wanted, words):
    """A byte count with an optional K, M or G suffix, or what `words` gives."""
    text = value.strip().upper()
    if text in words:
        return words[text]
    size, match = 0, _SIZE.fullmatch(text)
    if match and (match[3] or not match[2]):
        size = int(Decimal(match[1]) * _SIZE_UNITS[match[3]])
    if not 1 <= size <= 2**63 - 1:
        raise argparse.ArgumentTypeError(wanted)
    return size


def parse_max_memory(value):
    wanted = "must be 'auto' or a positive byte count such as 32G or 2.5G"
    return _size(value, wanted, {"AUTO": None})


def parse_max_cache_disk(value):
    wanted = "use auto, 0 to disable, or a size such as 16G"
    return _size(value, wanted, {"AUTO": None, "0": 0})


def parse_max_cache_disk_writes(value):
    return _size(value, "use 0 for no limit, or a size such as 200G", {"0": 0})


def parse_ple_memory(value):
    wanted = "use auto, off, or a size such as 2G"
    return _size(value, wanted, {"AUTO": None, "OFF": "off"})


def parse_expert_memory(value):
    wanted = "use auto, off, or a size such as 16G"
    return _size(value, wanted, {"AUTO": None, "OFF": "off"})


def parse_sparse_kv_memory(value):
    return _size(value, "use auto, or a size such as 1200M", {"AUTO": None})


SPARSE_KV_FORMATS = ("fp8", "bf16", "int8", "int4")


def parse_sparse_kv_format(value):
    formats = value.split(",")
    if len(formats) > 2 or not set(formats) <= set(SPARSE_KV_FORMATS):
        raise argparse.ArgumentTypeError(
            f"must be one of {', '.join(SPARSE_KV_FORMATS)}, or two as TARGET,PREDICTOR"
        )
    return formats[0] if len(set(formats)) == 1 else value


# model::NemoKv::maximumRefined
MAX_SPARSE_KV_WINDOW = 65536


def parse_sparse_kv_window(value):
    counts = value.split(",")
    if (
        len(counts) > 2
        or not all(re.fullmatch("[1-9][0-9]{0,5}", count) for count in counts)
        or sum(map(int, counts)) > MAX_SPARSE_KV_WINDOW
    ):
        raise argparse.ArgumentTypeError(
            f"must be TOKENS or TOKENS,IMPORTANT, together up to {MAX_SPARSE_KV_WINDOW}"
        )
    return value


def parse_cache_dir(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("must name a directory")
    return Path(os.path.expanduser(value)).absolute()


LOOP_ADAPTER_FILES = ("loop_adapter_mlx.json", "loop_adapter_mlx.safetensors")


@dataclass(frozen=True)
class HubLoopAdapter:
    repo: str
    folder: str

    def __str__(self):
        return f"{self.repo}:{self.folder}"


def parse_loop_adapter(value):
    path = Path(os.path.expanduser(value)).absolute()
    if value.strip() and (path / LOOP_ADAPTER_FILES[0]).is_file():
        return path
    repo, colon, folder = value.partition(":")
    folder = folder.strip("/")
    if colon and REPO_ID.fullmatch(repo) and folder and ".." not in folder.split("/"):
        return HubLoopAdapter(repo, folder)
    raise argparse.ArgumentTypeError(
        "must name a folder holding loop_adapter_mlx.json, or one of a Hub "
        "repository as OWNER/REPO:FOLDER"
    )


def parse_chat_template_file(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("must name a Jinja chat template file")
    return Path(os.path.expanduser(value)).absolute()


def parse_request_size(value):
    return _size(value, "must be a positive byte count such as 128M", {})


_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600}


def _duration_seconds(value):
    """None unless the duration is positive and finite."""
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


# In seconds. With the engine's own stop after it, the longest must end before the app
# kills the server's process group.
DEFAULT_SHUTDOWN_TIMEOUT = 5.0
MAX_SHUTDOWN_TIMEOUT = 15.0


def parse_shutdown_timeout(value):
    """Seconds; 0 (or off) ends running requests at once."""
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
    """Seconds, math.inf for off."""
    if value.strip().lower() == "off":
        return math.inf
    if (seconds := _duration_seconds(value)) is None:
        raise argparse.ArgumentTypeError(
            "must be off or a positive duration such as 30m, 2h or 600"
        )
    return seconds


def idle_release_text(seconds):
    return "off" if math.isinf(seconds) else str(seconds)


def _whole(value, least, most, wanted):
    try:
        number = int(value)
    except ValueError:
        number = least - 1
    if not least <= number <= most:
        raise argparse.ArgumentTypeError(wanted)
    return number


def parse_queue_size(value):
    """'auto' (None), or a positive number of requests."""
    if value.strip().lower() == "auto":
        return None
    wanted = "must be 'auto' or a positive number of requests such as 32"
    return _whole(value, 1, math.inf, wanted)


def queue_size(args):
    """The requests admitted at once, at least as many as the engine runs."""
    if args.queue_size is not None:
        return max(args.queue_size, args.max_concurrent_requests)
    return max(DEFAULT_QUEUE_SIZE, 2 * args.max_concurrent_requests)


def parse_concurrent_requests(value):
    wanted = f"must be a number of requests from 1 to {MAX_CONCURRENT_REQUESTS}"
    return _whole(value, 1, MAX_CONCURRENT_REQUESTS, wanted)


def parse_decode_share(value):
    try:
        share = float(value)
    except ValueError:
        share = math.nan
    if not math.isfinite(share) or share < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative number such as 0.5")
    return share


# Must equal the engine's own value.
DEFAULT_DECODE_GAP_MS = 500
# Past its loop-stall budget the server takes a silent engine for hung.
MAX_DECODE_GAP_MS = SUPERVISION.loop_stall_ms


def parse_decode_gap(value):
    wanted = f"must be whole milliseconds from 1 to {MAX_DECODE_GAP_MS}"
    return _whole(value, 1, MAX_DECODE_GAP_MS, wanted)


def parse_gpu_share(value):
    wanted = f"must be a whole percent from {LEAST_GPU_SHARE_PERCENT} to 100"
    return _whole(value, LEAST_GPU_SHARE_PERCENT, 100, wanted)


def parse_max_image_pixels(value):
    wanted = f"must be between {images.MIN_PIXELS} and {images.MAX_PIXELS} pixels"
    return _whole(value, images.MIN_PIXELS, images.MAX_PIXELS, wanted)


def parse_served_model_name(value):
    if (
        not value
        or any(not c.isprintable() or c.isspace() or c in "\\%?#" for c in value)
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise argparse.ArgumentTypeError(
            "model alias must be a non-empty name without whitespace or URL delimiters"
        )
    return value


def parse_host(value):
    """An address, which only the bind checks, or unix:PATH."""
    if unix_socket.path(value) == "":
        raise argparse.ArgumentTypeError(
            "unix: needs the socket's path, such as unix:/tmp/splash.sock"
        )
    return value


def parse_allowed_origin(value):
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


# auto holds only requests that may call a tool to their close of thinking.
STRICT_THINKING_MODES = ("auto", "on", "off")


def parse_strict_thinking(value):
    """1 and true spell on, 0 and false off, as SPLASH_STRICT_THINKING may."""
    mode = {"1": "on", "true": "on", "0": "off", "false": "off"}.get(
        value.strip().lower(), value.strip().lower()
    )
    if mode not in STRICT_THINKING_MODES:
        raise argparse.ArgumentTypeError(
            "must be auto, on (or 1, true) or off (or 0, false)"
        )
    return mode


def parse_sampling_default(value):
    """NAME=VALUE as (name, number), refused here before anything is downloaded."""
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
    return _whole(value, 0, math.inf, "must be a nonnegative integer")


# Key and title of each help group, in the order the help lists them.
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
    """How the server passes an option on to the engine. An option at its default is
    left out, so that default must equal the engine's."""

    # The flag, or the slot of a positional argument after MODEL_DIRECTORY.
    at: str | int
    # A parsed value as the engine's command line spells it.
    text: Callable[[object], str] = str
    # Written at the default too.
    required: bool = False


def _auto_text(value):
    """A value whose default None the engine spells auto."""
    return "auto" if value is None else str(value)


def _spelled(text):
    """The text of a switch, which the engine takes as a flag's value."""
    return lambda _value: text


@dataclass(frozen=True)
class ServeOption:
    """An option of both commands; `engine` is None if the server keeps it."""

    flag: str
    group: str
    options: dict
    # The environment variable whose value replaces the default.
    environment: str | None = None
    # Passed in the environment: other processes can read a command line.
    secret: bool = False
    # A parsed value as the server's command line spells it.
    text: Callable[[object], str] = str
    engine: EngineArgument | None = None
    # The fact of a model family (install/families.py) without which the option does
    # nothing; None: it acts on every model.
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
        "--experts-per-token",
        "requests",
        dict(
            type=parse_experts_per_token,
            default=MODEL_EXPERTS_PER_TOKEN,
            metavar="N",
            help="routed experts a NemoChonk token takes, the best of the "
            f"model's own {MODEL_EXPERTS_PER_TOKEN}, in the target and its "
            "predictor: fewer run faster and change the answers, and keep a "
            f"persistent cache of their own (default: {MODEL_EXPERTS_PER_TOKEN})",
        ),
        engine=EngineArgument("--experts-per-token"),
        needs="served_experts",
    ),
    ServeOption(
        "--output-keep-list",
        "requests",
        dict(
            type=parse_output_keep_list,
            default=None,
            metavar="FILE",
            help="NemoChonk Nano: the tokens a reply may write "
            "(dev/tools/nano_keep_list.py); its Q4_K or Q5_K output head holds "
            "those rows alone and no other token is ever sampled; a prompt "
            "may still hold any token (default: every token)",
        ),
        engine=EngineArgument("--output-keep-list"),
    ),
    ServeOption(
        "--mtp-keep-list",
        "requests",
        dict(
            type=parse_output_keep_list,
            default=None,
            metavar="FILE",
            help="NemoChonk Nano: the tokens the predictor's draft head "
            "starts from, the most frequent first "
            "(dev/tools/nano_draft_list.py), instead of the first 32768 rows "
            "of the output head; recent tokens of a conversation are drafted "
            "as before, and answers do not change (default: the first rows)",
        ),
        engine=EngineArgument("--mtp-keep-list"),
    ),
    ServeOption(
        "--ane-delta",
        "requests",
        dict(
            action="store_true",
            default=False,
            help="NemoChonk Nano: the delta layers' input projections of a "
            "prompt run on the Neural Engine beside the GPU's routed experts; "
            "experimental (default: off)",
        ),
        engine=EngineArgument("--ane-delta", text=_spelled("on")),
    ),
    ServeOption(
        "--row-bits",
        "requests",
        dict(
            type=int,
            choices=(4,),
            default=None,
            metavar="BITS",
            help="NemoChonk Nano: the bits a weight the Q5_K rows of the output "
            "head and of the delta layers' Q and V inputs are loaded with, their "
            "scales fitted anew: a decode pass reads less and the predictions "
            "move a little; 4 (default: as the file stores them)",
        ),
        engine=EngineArgument("--row-bits"),
    ),
    ServeOption(
        "--head-screen",
        "requests",
        dict(
            action="store_true",
            default=False,
            help="NemoChonk Nano with --output-keep-list: a token comes from a "
            "two-bit screen of the output head's rows and the exact logits of "
            "its best 64, so a sampled token is one of those 64; a reply under "
            "a grammar or a penalty reads every row (default: off)",
        ),
        engine=EngineArgument("--head-screen", text=_spelled("on")),
    ),
    ServeOption(
        "--sparse-kv-format",
        "memory",
        dict(
            type=parse_sparse_kv_format,
            default="fp8",
            metavar="FORMAT",
            help="NemoChonk Nano: what the sparse attention layers and the "
            "predictor keep their keys and values as, fp8, bf16, int8 or int4, "
            "or two of them as TARGET,PREDICTOR; bf16 takes about twice the "
            "memory of fp8 and int8, int4 about two thirds (default: fp8)",
        ),
        engine=EngineArgument("--sparse-kv-format"),
    ),
    ServeOption(
        "--sparse-kv-window",
        "memory",
        dict(
            type=parse_sparse_kv_window,
            default=None,
            metavar="TOKENS",
            help="NemoChonk Nano with --sparse-kv-format int4: the newest "
            "tokens of all requests keep four more bits a key and value, and "
            "with TOKENS,IMPORTANT as many older ones that attention reads "
            "most; what comes back from the SSD cache is int4 alone "
            "(default: none)",
        ),
        engine=EngineArgument("--sparse-kv-window"),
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
        "--cache-point-spacing",
        "cache",
        dict(
            type=parse_cache_point_spacing,
            default=DEFAULT_CACHE_POINT_SPACING,
            metavar="TOKENS",
            help="how far a conversation goes on before --persistent-cache "
            "writes its newest point, from 2K: a crash loses at most this much "
            "of it, and a larger spacing writes fewer states (default: 2K)",
        ),
        engine=EngineArgument("--cache-point-spacing"),
    ),
    ServeOption(
        "--cache-first",
        "cache",
        dict(
            choices=("oldest", "newest"),
            default="oldest",
            help="which of the points due --persistent-cache writes first "
            "(default: oldest)",
        ),
        engine=EngineArgument("--cache-first"),
    ),
    ServeOption(
        "--prefill-checkpoints",
        "cache",
        dict(
            type=parse_prefill_checkpoints,
            default=None,
            metavar="TOKENS",
            help="how far apart reading a long prompt leaves states to resume "
            "from, a multiple of 2K, or 0 for none (default: 4K)",
        ),
        engine=EngineArgument("--prefill-checkpoints"),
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
            "temperature, top_p, top_k and min_p, else the value that leaves "
            "the logits unchanged)",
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
            "GPU multiplies them twice as fast and leaves the others bf16: "
            "prompts of more than 64 tokens through MLX 4-, 5- and 8-bit "
            "weights in groups of 64 and GGUF Q8_0, Q5_K, Q4_K and most IQ2 "
            "to IQ4 ones (int8-activation prefill), Muse Glimmer decode, on an "
            "M5 rotated PQ2_0 decode, and attention over the INT8 KV cache (but "
            "Muse Glimmer's); there it "
            "also holds the residual streams of Qwen4 and Qwen3.8-Flash-Next "
            "in bf16, not fp32; bf16 does neither, for evaluations and bf16 parity "
            "(default: bf16 for Inkling-2, auto for every other model)",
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
            help="rows each decode cycle verifies: all verifies up to eight rows a "
            "request, whatever output it has left. To repeat greedy or seeded output, "
            "run one request at a time with the same cached prefixes and memory to spare: "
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
    """The help groups of `parser` by key, created in GROUPS order."""
    return {key: parser.add_argument_group(title) for key, title in GROUPS}


def add_serve_arguments(parser, groups=None):
    """Add every shared option to its group."""
    if groups is None:
        groups = option_groups(parser)
    for option in SERVE_OPTIONS:
        groups[option.group].add_argument(
            option.flag, **{**option.options, "default": option.default()}
        )


def check_serve_arguments(parser, args):
    if args.announce_served_name and not args.served_model_name:
        parser.error("--announce-served-name needs --served-model-name")
    if args.max_cache_disk == 0:
        for option in SERVE_OPTIONS:
            value = getattr(args, option.dest)
            if option.group == "cache" and value and value != option.default():
                parser.error(
                    f"{option.flag} needs the SSD cache --max-cache-disk 0 turns off"
                )
    if args.cache_dir is not None and not args.persistent_cache:
        parser.error("--cache-dir needs --persistent-cache")
    if (
        args.cache_point_spacing != DEFAULT_CACHE_POINT_SPACING
        or args.cache_first != "oldest"
    ) and not args.persistent_cache:
        parser.error("--cache-point-spacing and --cache-first need --persistent-cache")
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


# What the resident target serves with where the command line sets nothing:
# its SSD cache is asked for with a size.
RESIDENT_DEFAULTS = {"--max-cache-disk": 0}
# The resident target loads the published weights and names its KV's format
# itself (--sparse-kv-format).
# None means the option has no effect on this layout.
RESIDENT_OPTIONS: dict[str, int | str | None] = {
    "--kv-format": None,
    "--verify-rows": "all",
    "--loop-adapter": None,
    "--chat-template-file": None,
    "--sparse-kv-memory": None,
    "--ple-memory": None,
    "--ple-file-cache": None,
    "--state-format": None,
    "--cached-states": None,
    "--disable-ane": True,
    "--recalibrate-ane": None,
}


def serve_argv(args):
    """The server's command line for the options that `args` changes."""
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
    """The engine's arguments after MODEL_DIRECTORY, the positional ones first."""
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
    return {
        option.environment: getattr(args, option.dest)
        for option in SERVE_OPTIONS
        if option.secret and getattr(args, option.dest) is not None
    }

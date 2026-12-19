"""Checks of serving benchmark runs: one run on its own, two builds
compared on four runs in ABBA order, or load runs beside a baseline's.

    python3 -m dev.benchmarks.serving.check run RUN_DIR LABEL \\
        [--minutes N] [--streamed] [--build BUILD_ID]
    python3 -m dev.benchmarks.serving.check compare A1 B1 B2 A2
    python3 -m dev.benchmarks.serving.check scorecard BASELINE RUN [RUN ...]

`run` prints a FAIL line per failure, an INVALID line per reason the run
measured nothing (repeat it) and a NOTE line per readout, and exits 1 on any
FAIL or INVALID. `compare` takes each run as RUN_DIR/LABEL, baseline build A
first and last, checks each on its own and that its machine was quiet
(not_quiet), then compares their per-request metrics by
abba.compare_samples, and exits 1 unless every metric passes. `scorecard`
takes each load run as RUN_DIR/LABEL and prints a table for each level the
baseline shares with a run, each run's measures beside the baseline's with
their change, none judged. A run that is not a load run, no level shared, or
a run whose clients sent other work than the baseline's at a level they
share refuses the whole card: it prints an INVALID line for each, naming
what differs, and exits 1.
"""

from __future__ import annotations

import argparse
import json
import shlex
import statistics
import sys
from pathlib import Path

from dev.benchmarks import abba
from dev.benchmarks.serving import clients
from dev.benchmarks.serving.run import (
    CONVERSATION_SCENARIOS,
    IDLE_SAMPLE_SECONDS,
    SERVER_FAILURES,
    TIMED_SCENARIOS,
)

# G4: a decode that stops this long is a freeze, not a slow step: the
# freezes 1.5.0 showed under memory pressure lasted 110 s and more.
GAP_MAX_S = 10.0
# G4: a churn run's p99 client gap, so that repeated multi-second stalls fail
# even when none reaches GAP_MAX_S. A load run's gaps are a latency its
# server trades against throughput and first tokens, and its check notes each
# level's p99 against the level's target (gap_bound, unit_bound) without
# judging it.
GAP_P99_S = 5.0
# Gaps past this are listed one by one: five times the default decode gap
# target.
GAP_REPORT_S = 2.5
# The decode gap target G of a server that does not report its own
# (scheduler.decode_gap_target_ms), wherever the check reads G (gap_target).
GAP_TARGET_S = 0.5
# The target G4 notes a load run's contended prefill units' p99 against, in
# G: a unit takes the rows the server's cost line puts within G, and a rest
# within a tenth past it runs whole, and the line's p99 error was 5 % (on the
# 48 GB M5 Pro the units it sized within G took 519 to 527 ms at p99, its
# rests 562 to 564). A lane's gap holds at most such a unit and the decode
# command after it.
UNIT_G = 1.15
# A contended unit never holds fewer rows than the scheduler's floor (the
# engine's Scheduler::kFloorRows, or where more the Neural Engine split's
# least rows: ane_ffn.minimum_rows, 0 without the split), a rest within a
# tenth past what the floor's rows take runs whole, and with the split a rest
# a unit would leave below its least rows runs with it. G bounds none of
# these: on the 48 GB M5 Pro, whose split takes 517 rows where G holds about
# 300, such units took 0.77 to 1.9 s on 1.8.2. Their own p99, of the units the
# server sized by the floor and of its rests (scheduler.prefill_unit_causes),
# is the target where it is past UNIT_G times G.
FLOOR_UNIT_CAUSES = ("floor", "rest")
# The causes a server counts the decode gaps past its G by
# (metrics.decode_gap_causes), which a load run's check reads.
SERVER_GAP_CAUSES = (
    "prefill_unit",
    "claim_wait",
    "ssd_read",
    "pool_release",
    "replan",
    "other",
)
# G8: supervision's GPU wait limit; a loop tick that long is a hang.
MAX_TICK_MS = 5000
# G8: a server stops on SIGINT, as on Ctrl+C, exits 0 and leaves none of the
# processes it started, its engine, running past SIGINT's grace
# (run.Server.stop).
CLEAN_STOP = {"signals": ["SIGINT"], "exit": 0, "left_running": []}
# G9: the engine's resource wait limit; a request that waits that long for
# memory while nothing ahead of it makes progress starves. A longer wait
# behind work in progress is by design: a request that has waited for memory
# is served in arrival order behind the work sent before it (the engine's
# ClaimRank), and the limit restarts while a lane ahead of it works.
CLAIM_WAIT_MS = 30_000
# A regrown store unit taken back within this many seconds of its regrow
# counts as taken back, and a second take back within it of the first is an
# oscillation: a store that changes this fast pays reads for nothing.
STORE_HORIZON_S = 60
# A churn request's first token waits at most for the prefill of the work
# the scheduler may put ahead of it: the requests in flight when it was sent
# and its own prompt, each by its tokens the cache did not hold, and the
# turns later arrivals may take from it. The scheduler lets later arrivals'
# turns, each a prefill command and the decode before it, take from a waiting
# request before it leads, for each of a full batch's other lanes, what its
# own prompt takes to prefill, here at the run's own rate, up to two minutes
# in all, or where longer a unit of G and the decode that owes: its lanes
# (memory_plan.budget.maximum_batch_width) less one, seven at most (the
# engine's Scheduler::overdueAfter, with OVERTAKE_LANES its kOvertakeLanes and
# MOST_OVERTAKEN_S its kMostOvertakenMilliseconds), at the default
# --decode-share, which /status does not report.
# A long prompt, of more uncached tokens than a chunk, leads shorter ones
# only within the run's long-prompt share of prefill time, which all long
# prompts share, the oldest first: while a long request's own prompt and the
# long ones in flight prefill, the shorter prompts sent as it waits may take
# the rest, at most 1 / share - 1 times that work, as far as they have work.
# Where none are sent, as between a churn run's cold rounds, the long work
# has the whole rate. A server from 1.9.0 on holds long prompts to
# LONG_PROMPT_SHARE (the engine's SchedulerConfig::longPromptShare), which
# /status does not report. CHUNK_TOKENS is the engine's prefill chunk
# (SPLASH_PREFILL_TOKEN_BUDGET) and DEFAULT_LANES the lanes it runs unless
# told otherwise (SPLASH_DEFAULT_LANES), which a run without a /status
# sample, or one whose server reports no lanes, is judged at; the serving
# benchmark's tests hold each of these to the engine's source.
CHUNK_TOKENS = 2048
DEFAULT_LANES = 4
OVERTAKE_LANES = 8
MOST_OVERTAKEN_S = 120
DECODE_SHARE = 0.5
LONG_PROMPT_SHARE = 0.35
# A first token later than this many times that work's prefill time at the
# run's own rate starved. Judged so, as on a 1.9.0 server of four lanes, of
# 37 churn runs of 11-09 to 12-08 on the Studio and the M6 (1.6.1 to 1.7.9;
# Qwen3.6-35B and Flash-Next at 18G, Inkling) the Studio's 11-18 freeze,
# whose last of three cold 105K resends sent together waited 1,056 s, is
# 1.83 times it (dev/tests/fixtures/serving), and the others waited at most
# 1.25 times it, a resend on the M6 that waited 49 s for 39 s, all but that
# one at most 0.99. A 226 s wait, which 1.6's count of commands made 2.35
# times the most work ahead of a request of the 11-04 pressure run, is 1.22
# to 1.40 times the most ahead of one in the Studio's pressure runs, from
# which 1.9.0 lets later arrivals take a long prompt's own length: it fails
# where the work ahead takes under 151 s.
FIRST_TOKEN_MARGIN = 1.5
THERMAL_HOT = ("serious", "critical")
# Conversation: a growing turn's request (clients.GROWING_TURNS) finds at
# least this share cached of the tokens its prompt shares with its
# conversation's previous one (shared_tokens), of the whole KV pages
# they fill, which are what the cache holds: a drift run's first prompt of 143
# tokens leaves the next turn 128. Of 583 such requests in five runs on two
# Macs the least found 0.994 of the prompt; a request that lost it finds 0. A
# template that renders an earlier turn otherwise once a later one follows it
# (one that drops the reasoning of replies before a user message) changes the
# prompt from that turn on, and the cache holds no more of it.
CACHED_SHARE = 0.9
# Conversation: a growing turn's first tokens come within this many times
# its new tokens' prefill at the run's median time per new token of such a
# turn. The five runs' slowest turns took 1.73 times; the turns whose
# conversations had lost their cache, cached 0 and 161 to 199 s, 6.3 to 7.4.
GROWING_TTFT_MARGIN = 3
# A turn whose first tokens all came within this many seconds is not judged
# by its time: its new tokens' prefill is too short to measure against.
GROWING_TTFT_FLOOR_S = 10
# A process the run did not start, among the top five by CPU at this share or
# more, competes with the server and voids a timed comparison (not_quiet):
# twice the busiest steady system process on the Studio (WindowServer,
# 11.9 %). A Mac whose display is in use exceeds it (the M5 Pro's
# WindowServer at 36.6 % and more): compare fails its runs, and their own
# check notes it.
FOREIGN_CPU_PERCENT = 24
# Soak: a soak's load window in thirds, the first the ramp's and the caches'
# filling; each of SOAK_MEASURES of its last worse than of its second by at
# most this share of the second's size: its absolute value, as a measure that
# is a difference, the footprint outside Metal memory, may be below zero.
SOAK_DRIFT = 0.1
# A load scorecard's rows (scorecard): a level's output tokens a second, then
# of all its requests and of each role's, its whole answers and each of
# SCORE_LATENCIES at its points, as its LoadSummary has them: the decode
# gaps' largest too, the stall a p99 leaves out.
SCORE_POINTS = ("p50", "p95", "p99")
SCORE_LATENCIES = (
    ("first token", "ttft_ms", SCORE_POINTS),
    ("TPOT", "tpot_ms", SCORE_POINTS),
    ("ITL", "itl_ms", SCORE_POINTS),
    ("event gap", "gap_ms", (*SCORE_POINTS, "max")),
)
# What a soak's drift is judged on, of a third's LoadSummary window: (name,
# path, unit, 1 where a rise is worse and -1 where a fall is), a gauge by its
# mean in MiB. The footprint outside Metal memory is the host's own, which a
# leak grows.
SOAK_MEASURES = (
    ("first token p50", "ttft_ms.p50", "ms", 1),
    ("first token p99", "ttft_ms.p99", "ms", 1),
    ("decode gap p99", "gap_ms.p99", "ms", 1),
    ("output", "tokens_per_second", "tokens/s", -1),
    ("footprint outside Metal", "host", "MiB", 1),
)


def read_jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
        return records
    with path.open() as lines:
        for line in lines:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line cut by a killed writer
    return records


def value(document, path: str, default=None):
    found = clients.dig(document, path)
    return default if found is None else found


def run_files(directory: Path, label: str, kind: str) -> list[Path]:
    """A run's LABEL.KIND.jsonl, or a ttft run's, one per concurrency."""
    single = directory / f"{label}.{kind}.jsonl"
    return (
        [single]
        if single.exists()
        else sorted(directory.glob(f"{label}-n*.{kind}.jsonl"))
    )


def store_size(status: dict):
    """The streamed experts' size: their account, or on trees whose status
    lists no accounts, their store's chunks."""
    experts = next(
        (
            a
            for a in value(status, "memory_governor.accounts", [])
            if a.get("name") == "experts"
        ),
        None,
    )
    return (
        experts["current_bytes"]
        if experts
        else value(status, "streamed_experts.chunks")
    )


class Run:
    """One run.py run's records: its meta, whether it ended with DONE, its
    build, its client events and its /status samples."""

    def __init__(self, directory: Path, label: str):
        self.directory, self.label = Path(directory), label
        meta = self.directory / f"{label}.meta.json"
        self.meta = json.loads(meta.read_text()) if meta.exists() else {}
        out = self.directory / f"{label}.out"
        text = out.read_text() if out.exists() else ""
        self.complete = text.rstrip().rpartition("\n")[2] == "DONE"
        # A run killed before it wrote its meta named its build in its .out.
        self.build = self.meta.get("build_id") or next(
            (
                line.rsplit(" build ", 1)[1]
                for line in text.splitlines()
                if line.startswith("root ") and " build " in line
            ),
            None,
        )
        # Each server's client events and /status samples, by its label: a
        # ttft or load run's LABEL-nN each.
        self.servers: dict[str, dict[str, list]] = {}
        for kind in ("events", "status"):
            for path in run_files(self.directory, label, kind):
                server = self.servers.setdefault(
                    path.name.removesuffix(f".{kind}.jsonl"),
                    {"events": [], "status": []},
                )
                server[kind] = [
                    record
                    for record in read_jsonl(path)
                    if kind == "events" or "status" in record
                ]
        self.events = [e for server in self.servers.values() for e in server["events"]]
        self.done = [e for e in self.events if e.get("kind") == "done"]
        # Requests the client got no whole answer to (clients.run_churn).
        self.unanswered = [e for e in self.events if e.get("kind") == "unanswered"]
        # HTTP errors and failed TTFT rounds; a prompt past the context is
        # the client's.
        self.errors = [
            failure
            for e in self.events
            for failure in (
                [f"{e.get('code')} {e.get('body', '')}"]
                if e.get("kind") == "http_error"
                else e.get("failures", [])
                if e.get("kind") == "round_failed"
                else []
            )
            if "context_length_exceeded" not in failure
        ]
        self.end = next((e for e in self.events if e.get("kind") == "end"), None)
        # Every server's samples, and its last by the server's label: a
        # load server's, its idle after its bursts, or after its release.
        self.samples = [s for server in self.servers.values() for s in server["status"]]
        self.ends = {
            name: server["status"][-1]
            for name, server in self.servers.items()
            if server["status"]
        }
        self.idle = read_jsonl(self.directory / f"{label}.idle.jsonl")

    def gaps(self, server: str | None = None) -> list[tuple[float, float]]:
        """Every client gap between token events of the run, or of one of
        its servers, as (seconds, seconds into the run at its end): those of
        each request answered, whole or until its client gave up on it, and
        of each unanswered one up to when the client stopped waiting for
        it (clients.event_gaps)."""
        found = []
        for record in self.events if server is None else self.servers[server]["events"]:
            if record.get("kind") not in ("done", "cut", "unanswered"):
                continue
            found += [
                ((later - earlier) / 1000, record["start"] + later / 1000)
                for earlier, later in clients.event_gaps(record)
            ]
        return found


def app_assertion(holder: str, ours: set[int]) -> bool:
    """Whether a `pmset -g assertions` line ("pid 351(powerd): ...") is held
    by a process the run did not start other than powerd, which holds one
    itself whenever the display is on."""
    _, found, rest = holder.partition("pid ")
    digits, _, rest = rest.partition("(")
    pid = int(digits) if found and digits.strip().isdigit() else None
    return pid not in ours and rest.partition(")")[0] != "powerd"


def invalid(run: Run, build: str | None, streamed: bool) -> list[str]:
    """Why a run measured nothing and is to be repeated: it did not end with
    DONE for a reason that is not the server's (G8 judges those), it served
    another build, the experts did not stream from the start when they
    were to, or a decode measurement lacks its output token count. check_run
    adds a conversation run whose turns it cannot judge (unjudged) and a soak
    with a measure it cannot judge (soak)."""
    reasons = []
    if not run.complete and run.meta.get("failure") not in SERVER_FAILURES:
        reasons.append(
            "the run did not end with DONE"
            + (f": {run.meta['error']}" if run.meta.get("error") else "")
        )
    if build and run.build != build:
        reasons.append(f"build {run.build}, not {build}")
    if streamed and not value(
        run.samples[0]["status"] if run.samples else {}, "streamed_experts.cap_bytes"
    ):
        reasons.append("the routed experts did not stream from the start")
    scenario = run.meta.get("scenario", "churn")
    if scenario in ("churn", "serve1"):
        requests = (
            run.done
            if scenario == "churn"
            else (e for e in run.events if e.get("kind") == "request")
        )
        if any(clients.token_count(r.get("out")) is None for r in requests):
            reasons.append(f"{scenario}: missing or invalid output token count")
    return reasons


def not_quiet(run: Run) -> list[str]:
    """Why the machine was not quiet during a run: it ran hot, the GPU was
    busy at its start, the machine was in use or another process held a
    sleep assertion, or a foreign process competed for the CPU. Only a timed
    comparison needs a quiet machine: `compare` fails a run on these, as
    they void the times it compares. A run's own check judges freezes and
    correctness (G4, G8, G9), which they do not excuse, and notes them."""
    reasons = []
    thermal = {s["status"].get("thermal_state") for s in run.samples} & set(THERMAL_HOT)
    if thermal:
        reasons.append(f"thermal state {sorted(thermal)}")
    busy = run.meta.get("gpu_idle_check")
    if busy and not busy["ok"]:
        reasons.append(f"the GPU was busy at the start ({busy['max_percent']} %)")
    # A touch within one sampling period of a sample: the machine was used.
    touched = [
        s["hid_idle_s"]
        for s in run.idle
        if s.get("hid_idle_s") is not None and s["hid_idle_s"] < IDLE_SAMPLE_SECONDS
    ]
    if touched:
        reasons.append(f"the machine was in use (HIDIdleTime {touched[0]:.1f} s)")
    ours = set(run.meta.get("pids") or [])
    held = [h for s in run.idle for h in s.get("holders", []) if app_assertion(h, ours)]
    if held:
        reasons.append(f"another process held a sleep assertion: {held[0]}")
    for snapshot in run.meta.get("ps") or []:
        foreign = [
            row
            for row in snapshot["rows"][:5]
            if not row[4] and row[1] >= FOREIGN_CPU_PERCENT
        ]
        if foreign:
            reasons.append(
                "a process this run did not start in the top five by CPU: "
                f"{foreign[0][3]} at {foreign[0][1]:g} %"
            )
            break
    return reasons


def g8_failures(run: Run) -> list[str]:
    """G8, the server's own failures: an engine restart, a request it
    failed or left unanswered, a Metal failure, a loop tick past the GPU
    wait limit, an exit, a start not ready in time or a failed request that
    ended the run, or a stop other than CLEAN_STOP."""
    failures = []
    # Each benchmark server starts fresh, including each ttft concurrency.
    restarts = max(
        (value(s["status"], "transport.restarts", 0) for s in run.samples), default=0
    )
    if restarts:
        failures.append(f"G8: the engine restarted (transport.restarts {restarts})")
    failed = max(
        (value(s["status"], "requests.failed", 0) for s in run.samples), default=0
    )
    if failed or run.errors:
        failures.append(
            f"G8: {failed} failed requests in /status, {len(run.errors)} at the client"
        )
    if run.unanswered:
        failures.append(
            f"G8: {len(run.unanswered)} requests unanswered at the client: "
            + "; ".join(f"{e['tag']} ({e['error']})" for e in run.unanswered)
        )
    if any(
        value(s["status"], "metrics.metal_failures", 0)
        or not value(s["status"], "metal.healthy", True)
        for s in run.samples
    ):
        failures.append("G8: a Metal failure")
    ticks = [value(s["status"], "loop.max_tick_ms", 0) for s in run.samples]
    if ticks and max(ticks) >= MAX_TICK_MS:
        failures.append(f"G8: loop.max_tick_ms {max(ticks):.0f}")
    if run.meta.get("failure") in SERVER_FAILURES:
        failures.append(f"G8: {run.meta.get('error')}")
    for part in run.meta.get("parts", []):
        stop = part.get("stop") or {}
        if stop != CLEAN_STOP:
            failures.append(
                f"G8: the server of {part['label']} did not stop on SIGINT with "
                "exit 0 and its engine gone: signals "
                f"{', '.join(stop.get('signals') or []) or 'none'}, "
                f"exit {stop.get('exit')}, left running {stop.get('left_running')}"
            )
    return failures


def g9(run: Run) -> tuple[list[str], list[str]]:
    """G9, memory bookkeeping: the accounts sum to the charged bytes in
    every sample, no request waits CLAIM_WAIT_MS for memory while nothing
    ahead of it makes progress (/status admission.stalled_wait_ms: how far
    into its resource wait limit the request furthest into it is), nothing is
    owed in any server's last sample, and the Metal memory held by nothing,
    less what the KV pool's allocation and the state buffers took on, did not
    rise from the idle before a load level's load to the idle after it (its
    summary's retained, clients.memory_left). The longest wait for memory of
    any cause (memory_governor.claims.oldest_ms), behind progress or not, is
    noted. A server that reports no stalled_wait_ms is held to that wait
    instead. Returns the failures and the notes."""
    failures, notes = [], []
    for sample in run.samples:
        governor = sample["status"].get("memory_governor") or {}
        accounts = governor.get("accounts")
        if accounts and sum(a["current_bytes"] for a in accounts) != governor.get(
            "charged_bytes"
        ):
            failures.append(
                f"G9: the accounts do not sum to charged_bytes at t={sample['t']}"
            )
            break
    oldest = max(
        (
            value(s["status"], "memory_governor.claims.oldest_ms", 0)
            for s in run.samples
        ),
        default=0,
    )
    stalls = [
        stalled
        for s in run.samples
        if (stalled := value(s["status"], "admission.stalled_wait_ms")) is not None
    ]
    if stalls:
        notes.append(f"G9: the longest wait for memory {oldest:.0f} ms")
        if max(stalls) >= CLAIM_WAIT_MS:
            failures.append(
                f"G9: a request waited {max(stalls):.0f} ms for memory while "
                "nothing ahead of it made progress"
            )
    else:
        notes.append(
            "G9: the server reports no admission.stalled_wait_ms; every wait "
            "for memory is held to the limit"
        )
        if oldest >= CLAIM_WAIT_MS:
            failures.append(f"G9: a request waited {oldest:.0f} ms for memory")
    for server, last in run.ends.items():
        owed = value(last["status"], "memory_governor.owed.bytes", 0)
        if owed:
            failures.append(f"G9: {owed} bytes owed at the end of {server}")
    if run.meta.get("scenario") == "load":
        for name, server in run.servers.items():
            for summary in (e for e in server["events"] if e.get("kind") == "summary"):
                held = summary["recovery"]["retained"]["memory_actual.current_bytes"]
                if (held or 0) > 0:
                    failures.append(
                        f"G9: {name}'s Metal memory held by nothing rose "
                        f"{mebibytes(held)} from the idle before its load to the "
                        "idle after it"
                    )
    return failures, notes


def gap_target(status: dict) -> float:
    """G, the decode gap target a server reports in a /status document
    (scheduler.decode_gap_target_ms), in seconds: GAP_TARGET_S where it
    reports none."""
    return value(status, "scheduler.decode_gap_target_ms", GAP_TARGET_S * 1000) / 1000


def run_gap_target(run: Run) -> float:
    """A run's G (gap_target) as its first /status sample reports it."""
    return gap_target(run.samples[0]["status"] if run.samples else {})


def gap_bound(samples: list[dict]) -> tuple[float, float]:
    """A server's decode gap target G (gap_target) and the decode cycle at
    the width its lanes decoded at, in milliseconds, from its /status
    documents: the p99 by nearest rank of the mean cycle
    (metrics.decode_cycle_ms over scheduler.decode_batches) between each two
    that a decode command ran between, which its widest decoding sets. A
    lane waits for its next token event at most a prefill unit, which the
    scheduler sizes to G, and the decode command after it."""
    cycles = sorted(
        (
            value(later, "metrics.decode_cycle_ms", 0)
            - value(earlier, "metrics.decode_cycle_ms", 0)
        )
        / commands
        for earlier, later in zip(samples, samples[1:])
        if (
            commands := value(later, "scheduler.decode_batches", 0)
            - value(earlier, "scheduler.decode_batches", 0)
        )
    )
    target = gap_target(samples[-1]) * 1000
    return target, clients.percentile(cycles, 99) if cycles else 0.0


def server_gap_causes(first: dict, last: dict) -> dict[str, list]:
    """The decode gaps past its G a server counted between two of its /status
    documents by their cause (SERVER_GAP_CAUSES): each cause's gaps and their
    seconds, those of no gap left out."""
    causes = {}
    for cause in SERVER_GAP_CAUSES:
        path = f"metrics.decode_gap_causes.{cause}"
        gaps = value(last, f"{path}.gaps", 0) - value(first, f"{path}.gaps", 0)
        if gaps:
            ms = value(last, f"{path}.ms", 0) - value(first, f"{path}.ms", 0)
            causes[cause] = [gaps, round(ms / 1000, 1)]
    return causes


def unit_bound(status: dict, target: float) -> tuple[float, str]:
    """The target of a server's contended prefill units at p99, from its
    last /status document and its G (`target`), in milliseconds, and what
    sets it: UNIT_G times G, or if longer the p99 of its units of
    FLOOR_UNIT_CAUSES, which the Neural Engine split's least rows size where
    the split is on."""
    least = value(status, "ane_ffn.minimum_rows", 0)
    floor = max(
        value(status, f"scheduler.prefill_unit_causes.{cause}.ms.p99", 0)
        for cause in FLOOR_UNIT_CAUSES
    )
    if floor > UNIT_G * target:
        which = f"the split's {least}-row floor's" if least else "the floor's"
        return floor, f"{which} units at p99"
    return UNIT_G * target, f"{UNIT_G:g} G"


def g4(run: Run) -> tuple[list[str], list[str]]:
    """G4, the stall guard on the client gaps: the largest at most GAP_MAX_S
    and, in a churn run, the p99 at most GAP_P99_S; each gap past
    GAP_REPORT_S is noted. A load run's latency is not judged: each server's
    p99 is noted against its target, its contended units' (unit_bound) and a
    decode cycle (gap_bound), from its idle before the load to its last
    sample, with the gaps past G by cause as the server counted them
    (server_gap_causes) and its contended prefill units' p99
    (scheduler.contended_prefill_ms) where the server reports them."""
    gaps, load = run.gaps(), run.meta.get("scenario") == "load"
    lengths = sorted(length for length, _ in gaps)
    largest, p99 = (
        (lengths[-1], clients.percentile(lengths, 99)) if lengths else (0.0, 0.0)
    )
    failures, notes = [], []
    if largest > GAP_MAX_S:
        failures.append(f"G4: a client gap of {largest:.2f} s, past {GAP_MAX_S:g} s")
    if not load and p99 > GAP_P99_S:
        failures.append(f"G4: client gap p99 {p99:.2f} s, past {GAP_P99_S:g} s")
    notes.append(f"client gaps: {len(lengths)}, max {largest:.2f} s, p99 {p99:.3f} s")
    if load:
        for name, server in run.servers.items():
            ordered = sorted(length * 1000 for length, _ in run.gaps(name))
            if not ordered or not server["status"]:
                continue
            statuses = [sample["status"] for sample in server["status"]]
            target, cycle = gap_bound(statuses)
            unit, bound = unit_bound(statuses[-1], target)
            units = value(statuses[-1], "scheduler.contended_prefill_ms.p99")
            notes.append(
                f"{name}: client gaps {len(ordered)}, p99 "
                f"{clients.percentile(ordered, 99):.1f} ms, max "
                f"{ordered[-1]:.1f} ms, against {unit:g} ms, {bound}, and a "
                f"decode cycle of {cycle:.1f} ms; contended prefill units' p99 "
                f"{milliseconds(units)}; past G by cause "
                f"{server_gap_causes(statuses[0], statuses[-1]) or 'none'}"
            )
    notes += [
        f"gap of {length:.2f} s ending at {end:.1f} s"
        for length, end in sorted(gaps, key=lambda gap: gap[1])
        if length > GAP_REPORT_S
    ]
    return failures, notes


def rose(path: str):
    """A gap cause shown by a counter that rose across the samples."""
    return lambda around: value(around[-1], path, 0) > value(around[0], path, 0)


# The causes of a decode gap, in the order gap_causes tries them on the
# /status samples around it. Nearly every window commits a prefill command,
# so a prefill unit comes last.
GAP_CAUSES = (
    (
        "claim wait",
        lambda around: any(
            value(s, "memory_governor.claims.waiting", 0) > 0 for s in around
        ),
    ),
    ("store resize", lambda around: len({store_size(s) for s in around}) > 1),
    ("compaction", rose("kv.extent_compactions")),
    ("replan", rose("scheduler.replans")),
    ("history wait", rose("kv_spill.history_stream.wait_ms.total")),
    ("prefill unit", rose("scheduler.prefill_batches")),
)


def gap_causes(run: Run) -> dict[str, int]:
    """Every client gap past its server's G (gap_target), counted by the
    first cause in GAP_CAUSES that the samples from 2 s before it to 2 s
    after it show, else as unattributed."""
    causes: dict[str, int] = {}
    target = run_gap_target(run)
    for length, end in run.gaps():
        if length <= target:
            continue
        around = [
            s["status"] for s in run.samples if end - length - 2 <= s["t"] <= end + 2
        ]
        cause = "unattributed"
        if len(around) >= 2:
            cause = next((name for name, shows in GAP_CAUSES if shows(around)), cause)
        causes[cause] = causes.get(cause, 0) + 1
    return causes


def store_churn(run: Run) -> dict:
    """The experts' grows and shrinks, the shrinks within STORE_HORIZON_S of
    the regrow before (a take back uses its regrow up), and of those the
    ones within STORE_HORIZON_S of the take back before: oscillations."""
    series = [(s["t"], store_size(s["status"])) for s in run.samples]
    series = [(t, size) for t, size in series if size is not None]
    grows = shrinks = taken_back = oscillations = 0
    last_grow = last_take_back = None
    for (_, before), (t, after) in zip(series, series[1:]):
        if after > before:
            grows += 1
            last_grow = t
        elif after < before:
            shrinks += 1
            if last_grow is not None and t - last_grow <= STORE_HORIZON_S:
                taken_back += 1
                if last_take_back is not None and t - last_take_back <= STORE_HORIZON_S:
                    oscillations += 1
                last_take_back = t
                last_grow = None
    return {
        "grows": grows,
        "shrinks": shrinks,
        "taken_back": taken_back,
        "oscillations": oscillations,
    }


def long_prompt_share(status: dict) -> float:
    """The share of prefill time overdue long prompts lead on the server of a
    /status document: LONG_PROMPT_SHARE on a server from 1.9.0 on, which
    reports its prefill units by what sized them
    (scheduler.prefill_unit_causes). A run on an older server is judged at a
    share of 1, as if long prompts were not held to one, and as if later
    arrivals took from a waiting request what they may now
    (first_token_waits): one whose server let them take more can read as
    starved."""
    if value(status, "scheduler.prefill_unit_causes") is None:
        return 1
    return LONG_PROMPT_SHARE


def first_token_waits(run: Run) -> list[tuple[dict, float]]:
    """Each answered request with the prefill time of the work ahead of it
    at the run's own rate: its own prompt and the requests in flight when it
    was sent, each once; for a long request also the shorter prompts sent
    while it waited, which may take the prefill time its long-prompt share
    leaves while it and the long ones in flight prefill, as far as they had
    work; and what later arrivals' turns may take from it: its server's lanes
    (DEFAULT_LANES where the run's first /status sample names none, or the
    run has no sample) less one, seven at most, times its own prompt's time
    at that rate, up to MOST_OVERTAKEN_S, or as many units of its G and the
    decode those owe where that is longer. The rate is the tokens its
    answered requests prefilled (prompt less cached) over the time from the
    first one's send to the last one's end."""
    served = [r for r in run.done if r.get("prompt") and r.get("ttft") is not None]
    if not served:
        return []
    status = run.samples[0]["status"] if run.samples else {}
    lanes = value(status, "memory_plan.budget.maximum_batch_width", DEFAULT_LANES)

    def prefilled(record):
        return record["prompt"] - (record.get("cached") or 0)

    def client(record):
        return record["tag"].split("-")[0]

    def long(record):
        return prefilled(record) > CHUNK_TOKENS

    span = max(r["t"] for r in served) - min(r["start"] for r in served)
    rate = sum(prefilled(r) for r in served) / span
    turns = min(lanes, OVERTAKE_LANES) - 1
    units = turns * gap_target(status) * (1 + DECODE_SHARE)
    share = long_prompt_share(status)
    waits = []
    for record in served:
        # A churn client sends its next request once its last is answered,
        # so its own requests are never in flight beside it, whatever the
        # rounding of a send (0.1 s) against an answer (0.01 s) says.
        others = [other for other in served if client(other) != client(record)]
        ahead = [record] + [
            other for other in others if other["start"] <= record["start"] < other["t"]
        ]
        work = sum(prefilled(other) for other in ahead)
        if long(record):
            led = sum(prefilled(other) for other in ahead if long(other))
            shorter = sum(
                prefilled(other)
                for other in others
                if not long(other)
                and record["start"] < other["start"] < record["start"] + record["ttft"]
            )
            work += min(shorter, (1 / share - 1) * led)
        own = min(turns * prefilled(record) / rate, MOST_OVERTAKEN_S)
        waits.append((record, work / rate + max(units, own)))
    return waits


def growing_requests(run: Run):
    """Each growing turn's request (clients.GROWING_TURNS), in the run's
    order, with its conversation's previous one, None for its first."""
    previous: dict[int, dict] = {}
    for record in run.events:
        if (
            record.get("kind") == "request"
            and record["turn_kind"] in clients.GROWING_TURNS
        ):
            yield record, previous.get(record["conv"])
            previous[record["conv"]] = record


def shared_tokens(record: dict, before: dict) -> int | None:
    """The tokens a growing request's prompt shares with that of `before`,
    its conversation's previous one, as the server counts them. The client
    counts the tokens /tokenize reads in both prompts (clients.Turns'
    `shared`): the server's, as long as the server counted each prompt as
    the client did. The counts part once a reply's text spells a tag of the
    tokenizer, as that of a model that opens a second think block does: sent
    back, the tag is text a client sent, which the server encodes as its
    characters and /tokenize reads as the one token (docs/api.md), in that
    prompt and every later one of its conversation. Of two prompts whose
    counts so part, the later shares the whole earlier one, as the server
    counted it, where it holds every token the client read of it and is no
    shorter to the server: the most the two can share, so that a turn judged
    by it never passes on less. Where it does not, how many of the tags the
    two share is unknown: None."""
    if all(each["tokenized"] == each["prompt"] for each in (record, before)):
        return record["shared"]
    if record["shared"] == before["tokenized"] and before["prompt"] <= record["prompt"]:
        return before["prompt"]
    return None


def growing_turns(run: Run) -> dict[int, dict]:
    """Each growing turn after a conversation's first, by its index: its
    requests, each with its conversation's previous prompt (`previous`) and
    the tokens it shares with that one as the server counts them (`shared`:
    shared_tokens), the tokens the turn's requests hold past those (`new`),
    which they prefill, and its last first token's milliseconds (`ttft_ms`).
    The run check requires complete usage, and the shared tokens, before
    evaluating these turns (unjudged)."""
    turns: dict[int, dict] = {}
    for record, before in growing_requests(run):
        if before is None:
            continue
        shared = shared_tokens(record, before)
        turn = turns.setdefault(
            record["turn"], {"requests": [], "new": 0, "ttft_ms": 0}
        )
        turn["requests"].append(
            {**record, "shared": shared, "previous": before["prompt"]}
        )
        turn["new"] += record["prompt"] - shared
        turn["ttft_ms"] = max(turn["ttft_ms"], record["ttft_ms"])
    return turns


def unjudged(run: Run) -> list[str]:
    """Why a conversation run's turns cannot be judged: it made no request,
    or one's answer lacks its prompt length or a cached token count of at
    most that length; a growing turn's request lacks its prompt's tokens or,
    after its conversation's first, how many of them it shares with the
    previous one's (clients.Turns), as a run recorded before those does; or
    the client tokenized a prompt to another count than the server's
    (clients.prompt_tokens) where no tag that a reply spelled accounts for
    it, or where it leaves the tokens two prompts share unknown
    (shared_tokens): to more tokens than the server's, which counts such a
    tag as more; in a conversation's first prompt, which holds no reply; or
    in one of two consecutive prompts of which the later does not hold all
    of the earlier. Of each conversation the first such prompt is named:
    what its later ones share follows from it."""
    requests = [e for e in run.events if e.get("kind") == "request"]
    if not requests or any(
        type(e.get("prompt")) is not int
        or type(e.get("cached")) is not int
        or not 0 <= e["cached"] <= e["prompt"]
        or not e["prompt"]
        for e in requests
    ):
        return ["conversation: missing or inconsistent prompt usage"]
    reasons, named = [], set()
    for e, before in growing_requests(run):
        shared = e.get("shared")
        if before is None:
            known = shared is None
        else:
            known = type(shared) is int and 0 <= shared <= e["prompt"]
        if type(e.get("tokenized")) is not int or not known:
            return [
                "conversation: growing requests without the tokens their prompts "
                "share with their previous ones"
            ]
        if e["conv"] in named:
            continue
        prompt = f"conversation: turn {e['turn']}, conversation {e['conv']}'s prompt"
        apart = before is not None and shared_tokens(e, before) is None
        if e["tokenized"] > e["prompt"] or (
            e["tokenized"] < e["prompt"] and (before is None or apart)
        ):
            reasons.append(
                f"{prompt} tokenized to {e['tokenized']} tokens, not the server's "
                f"{e['prompt']}"
            )
        elif apart:
            reasons.append(
                f"{prompt} does not hold all of its previous one, which tokenized "
                f"to {before['tokenized']} tokens, not the server's "
                f"{before['prompt']}: the tokens they share are unknown"
            )
        else:
            continue
        named.add(e["conv"])
    return reasons


def conversation_failures(run: Run) -> list[str]:
    """The conversation gate of an agent, edit or drift run: each growing
    turn's requests found what their prompts share with their conversations'
    previous ones cached (CACHED_SHARE), and its first tokens came in time
    for its new tokens (GROWING_TTFT_MARGIN)."""
    failures = []
    turns = growing_turns(run)
    page = value(run.samples[0]["status"] if run.samples else {}, "kv.block_tokens", 1)
    for index, turn in sorted(turns.items()):
        for record in turn["requests"]:
            whole = record["shared"] // page * page
            if record["cached"] < CACHED_SHARE * whole:
                failures.append(
                    f"conversation: turn {index}, conversation {record['conv']} "
                    f"found {record['cached']} of the {record['shared']} tokens "
                    f"its prompt shares with its previous one of "
                    f"{record['previous']} cached, under {CACHED_SHARE:.0%}"
                )
    paces = sorted(t["ttft_ms"] / t["new"] for t in turns.values() if t["new"] > 0)
    if not paces:
        return failures
    pace = clients.percentile(paces, 50)
    for index, turn in sorted(turns.items()):
        allowed = GROWING_TTFT_MARGIN * pace * turn["new"]
        if turn["ttft_ms"] > max(allowed, GROWING_TTFT_FLOOR_S * 1000):
            failures.append(
                f"conversation: turn {index}'s first tokens took "
                f"{turn['ttft_ms'] / 1000:.1f} s, past {GROWING_TTFT_MARGIN} x "
                f"{allowed / GROWING_TTFT_MARGIN / 1000:.1f} s, its {turn['new']} "
                "new tokens at the run's median pace"
            )
    return failures


def drift(run: Run) -> tuple[list[str], list[str]]:
    """A drift run's comparisons (clients.agreement): by turn, the tokens of
    the reply its history served from the cache that agree with a fresh
    prefill's, of the longer reply's, all of two empty ones; and their share
    on average over the first third of the comparisons and over the last,
    whose fall is what rounding the cached states built up. A fresh prefill
    the cache served voids its comparison. Returns the invalid reasons and
    the notes."""
    compared = [e for e in run.events if e.get("kind") == "drift"]
    reasons = [
        f"drift: turn {c['turn']}'s fresh prefill found {c['cached'][1]} prompt "
        "tokens cached"
        for c in compared
        if c["cached"][1]
    ]
    if not compared:
        return reasons + ["drift: no comparison"], []
    shares = [
        c["agreed"] / longest if (longest := max(c["tokens"])) else 1.0
        for c in compared
    ]
    third = max(1, len(compared) // 3)
    return reasons, [
        "drift: tokens agreeing with a fresh prefill's, by turn: "
        + ", ".join(
            f"{c['turn']} {c['agreed']}/{max(c['tokens'])} at {c['prompt']:,}"
            for c in compared
        ),
        f"drift: agreeing on average {statistics.fmean(shares[:third]):.2f} of "
        f"the tokens over the first {third} comparisons, "
        f"{statistics.fmean(shares[-third:]):.2f} over the last {third}",
    ]


def mebibytes(count: float) -> str:
    return f"{count / (1 << 20):,.1f} MiB"


def milliseconds(count: float | None) -> str:
    return "unknown" if count is None else f"{count:g} ms"


def write_notes(run: Run) -> list[str]:
    """An agent or edit run's readouts, from its summary
    (clients.write_summary): what the SSD cache wrote during the turns, per
    request and per 1,000 prompt tokens, by cause, and after the last turn;
    what the requests reused and the cache read back; each kind of turn's
    time to first token."""
    summary = next((e for e in run.events if e.get("kind") == "summary"), None)
    if summary is None:
        return []
    counters, tail = summary["counters"], summary["tail_counters"]

    def by_cause(causes, state_writes):
        return (
            f"states {mebibytes(causes['states'])} in {state_writes:g} writes, "
            f"KV copied ahead {mebibytes(causes['kv_copies'])}, "
            f"KV demoted {mebibytes(causes['kv_demotions'])}, "
            f"KV spilled {mebibytes(causes['kv_spill'])}"
        )

    notes = [
        f"written: {mebibytes(summary['written_bytes'])} over "
        f"{summary['requests']} requests, "
        f"{mebibytes(summary['written_bytes_per_request'] or 0)} a request, "
        f"{mebibytes(summary['written_bytes_per_1k_prompt_tokens'] or 0)} "
        "per 1,000 prompt tokens: "
        + by_cause(summary["written_by_cause"], counters["state.offloads"]),
        f"written after the last turn: {mebibytes(summary['tail_written_bytes'])}: "
        + by_cause(summary["tail_written_by_cause"], tail["state.offloads"]),
        f"restore points: {counters['disk.write_behind.durable']:g} copied, "
        f"{counters['disk.write_behind.unneeded']:g} gone on from first, "
        f"{counters['disk.write_behind.refused']:g} refused; after the last turn "
        f"{tail['disk.write_behind.durable']:g} copied",
        f"reuse: {(summary['reuse_rate'] or 0):.1%} of "
        f"{summary['prompt_tokens']} prompt tokens cached, "
        f"{summary['deduplicated_tokens']} more read from cached KV; "
        f"{counters['state.disk_hits']:g} states and "
        f"{counters['disk.kv_restores']:g} KV pages from the SSD "
        f"({mebibytes(counters['disk.read_bytes'])} read), "
        f"{counters['cache.lost_state_misses']:g} lookups past a lost state",
    ]
    notes += [
        f"first token, {kind}: median {times['median']:g} ms, max "
        f"{times['max']:g} ms over {times['n']} requests"
        for kind, times in summary["ttft_ms"].items()
    ]
    return notes


def load_notes(run: Run) -> list[str]:
    """A load run's readouts, five lines for each concurrency's summary
    (clients.LoadSummary): its time to first token, TPOT and decode gaps at
    p50 and p99, its output tokens a second, its requests by outcome and those
    not answered by kind, and how long the server took to go idle after its
    load; what that idle held beyond the idle before the load
    (clients.memory_left), and what a release left; the start waits and
    first tokens of the first burst after the state pool's trim and of the
    same burst with the pool's buffers held, and the pool's rise and the
    cache's writes over each (clients.burst), where it has them; and the lanes
    in use and those decoding on average and at most, as a decode mix fills
    them, the share of the samples with a request queued while a lane was
    free, the requests held behind a refusal on average, and each role's
    share of the prefilled tokens; and the cached states on average, their
    share of the cache's bytes and the KV tokens each (cached_states)."""

    def size(count):
        return "unknown" if count is None else mebibytes(count)

    def waits(burst):
        queue, first = burst["queue_ms"], burst["ttft_ms"]
        return (
            f"{burst['requests']} requests, start waits p50 "
            f"{milliseconds(queue.get('p50'))}, max {milliseconds(queue.get('max'))}, "
            f"first tokens p50 {milliseconds(first.get('p50'))}, max "
            f"{milliseconds(first.get('max'))}, the pool rising "
            f"{size(burst['pool'])}, the cache writing {size(burst['written'])}"
        )

    notes = []
    for summary in (e for e in run.events if e.get("kind") == "summary"):
        level, recovery = f"load n={summary['n']}", summary["recovery"]
        ttft, tpot, gaps = (summary[k] for k in ("ttft_ms", "tpot_ms", "gap_ms"))
        notes.append(
            f"{level}: first token p50 {ttft.get('p50')} ms, p99 {ttft.get('p99')} "
            f"ms; TPOT p50 {tpot.get('p50')} ms, p99 {tpot.get('p99')} ms; decode "
            f"gaps p50 {gaps.get('p50')} ms, p99 {gaps.get('p99')} ms; "
            f"{summary['tokens_per_second']:g} tokens/s; requests "
            f"{summary['outcomes']}, not answered {summary['errors'] or 'none'}; "
            f"idle {recovery['idle_s']:g} s after its load"
        )
        retained, pool, leaks = (
            recovery[k] for k in ("retained", "idle_pool", "leaks")
        )
        line = (
            f"{level} memory beyond the idle before the load: held by nothing, "
            f"Metal {size(retained['memory_actual.current_bytes'])}, footprint "
            f"{size(retained['memory_governor.host_telemetry.phys_footprint_bytes'])}; "
            f"idle in the state pool {size(pool['bytes'])} ("
            + ", ".join(
                f"{path.removeprefix('state.idle_')} {pool[path]}"
                for path in clients.IDLE_POOL
            )
            + f"); Metal outside the accounts {size(leaks['metal_unaccounted'])}; "
            f"footprint outside Metal {size(leaks['host'])}"
        )
        if "released" in recovery:
            released = recovery["released"]
            line += (
                f"; {recovery['release_s']:g} s after a release: Metal "
                f"{size(released['memory_actual.current_bytes'])}, state buffers "
                f"{size(released['state.allocated_bytes'])} (cached "
                f"{size(released['state.bytes'])}), KV "
                f"{size(released['kv.allocated_bytes'])}"
            )
        notes.append(line)
        if "bursts" in recovery:
            notes.append(
                f"{level} bursts after its idle: past the state pool's trim, "
                f"{waits(recovery['bursts']['trimmed'])}; again at once, the "
                f"pool's buffers held, {waits(recovery['bursts']['warm'])}"
            )
        gauges = summary["gauges"]
        means, most = (
            {path: extent and extent[at] for path, extent in gauges.items()}
            for at in (1, 2)
        )
        shares = {role: m["prefill_share"] for role, m in summary["roles"].items()}
        notes.append(
            f"{level} lanes: in use {means['state.active_lanes']} (prefilling "
            f"{means['scheduler.prefilling']}, decoding "
            f"{means['scheduler.decoding']}) on average and "
            f"{most['state.active_lanes']} (decoding {most['scheduler.decoding']}) "
            f"at most; a request queued while a lane was free in "
            f"{means[clients.QUEUED_LANE_FREE]} of the samples; "
            f"{means['admission.held_behind_refusal']} held behind a refusal on "
            f"average; prefill shares {shares}"
        )
        notes.append(
            f"{level} cache: {means['state.entries']} cached states on average, "
            + cached_states(means)
        )
    return notes


def cached_states(means: dict) -> str:
    """Of load_values' means, the cached states' share of the bytes the
    cached states and cached KV pages hold, and the cached KV tokens a
    cached state."""
    share, tokens = means[clients.STATE_SHARE], means[clients.STATE_TOKENS]
    return (
        ("unknown" if share is None else f"{share * 100:.0f} %")
        + " of the cache's bytes, "
        + ("unknown" if tokens is None else f"{tokens:,.0f}")
        + " KV tokens each"
    )


def soak_window(name: str, row: dict) -> str:
    """A soak's window (a LoadSummary window) on one line: its first tokens
    at p50 and p99, its decode gaps at p99, its output tokens a second, its
    requests by outcome; on average its Metal memory, that outside its KV
    pool's allocation and state buffers, which a leak of Metal memory grows,
    and that outside the governor's accounts, its footprint outside Metal
    memory and its cached states, with their share of the cache's bytes and
    the KV tokens each (cached_states); and its memory pressure at its
    highest."""

    def mean(path, *less):
        extents = [row[p] for p in (path, *less)]
        if None in extents:
            return "unknown"
        return mebibytes(extents[0][1] - sum(extent[1] for extent in extents[1:]))

    ttft, pressure = row["ttft_ms"], row["memory_pressure"]
    metal = "memory_actual.current_bytes"
    return (
        f"{name} soak {row['t'][0]:g}-{row['t'][1]:g} s: first token p50 "
        f"{milliseconds(ttft.get('p50'))}, p99 {milliseconds(ttft.get('p99'))}; "
        f"decode gaps p99 {milliseconds(row['gap_ms'].get('p99'))}; "
        f"{row['tokens_per_second']:g} tokens/s; requests {row['outcomes']}; "
        f"Metal {mean(metal)}, outside KV and states "
        f"{mean(metal, *clients.LOAD_CACHES)}, outside the accounts "
        f"{mean('metal_unaccounted')}, footprint outside Metal {mean('host')}, "
        f"cached states {mean('state.bytes')}, "
        + cached_states(
            {key: row[key] and row[key][1] for key in clients.CACHED_STATES}
        )
        + " on average; pressure at most "
        + ("unknown" if pressure is None else clients.PRESSURE_LEVELS[pressure[2]])
    )


def summarized(events: list[dict], seconds: float, windows: int, samples=()) -> dict:
    """A load level's requests, its records among `events`, summarized again
    over its load window of `seconds` in `windows` (clients.LoadSummary),
    with its load_values `samples`: by this harness's measures, whichever
    recorded them."""
    totals = clients.LoadSummary(seconds, windows)
    for record in events:
        if record.get("kind") in clients.LOAD_OUTCOMES:
            totals.add(record)
    return totals.summary(list(samples))


def soak(run: Run) -> tuple[list[str], list[str], list[str]]:
    """Soak, on each level of a load run with --soak: its windows read out
    (its summary's, soak_window), and its load window in thirds, its
    requests and samples summarized again (clients.LoadSummary), each of
    SOAK_MEASURES of the last worse than of the second by at most SOAK_DRIFT
    of the second's size. A measure that either third has no sample of is
    not judged, and its level measured nothing: first tokens or decode gaps
    where no request sent in the third had one, a gauge where no /status
    sample fell in it. The /status polls that failed (the level's
    status_error events), which leave a third fewer samples or none, are
    noted. Returns the invalid reasons, the failures and the notes."""

    def measure(third, path):
        found = clients.dig(third, path)
        return found[1] / (1 << 20) if isinstance(found, list) else found

    reasons, failures, notes = [], [], []
    for name, server in run.servers.items():
        events = server["events"]
        start = next((e for e in events if e.get("kind") == "start"), {})
        summary = next((e for e in events if e.get("kind") == "summary"), None)
        if not start.get("soak") or summary is None:
            continue
        notes += [soak_window(name, row) for row in summary["windows"]]
        unpolled = [e for e in events if e.get("kind") == "status_error"]
        if unpolled:
            notes.append(
                f"{name} soak: {len(unpolled)} /status polls failed, the first at "
                f"{unpolled[0]['t']:g} s: {unpolled[0]['error']}"
            )
        samples = [(s["t"], clients.load_values(s["status"])) for s in server["status"]]
        _, second, last = summarized(events, summary["seconds"], 3, samples)["windows"]
        compared = []
        for label, path, unit, worse in SOAK_MEASURES:
            before, after = measure(second, path), measure(last, path)
            unsampled = [
                f"{third} third"
                for third, found in (("second", before), ("last", after))
                if found is None
            ]
            if unsampled:
                reasons.append(
                    f"soak: {name}'s {label} has no sample in its load window's "
                    + " and ".join(unsampled)
                )
                continue
            compared.append(f"{label} {before:,.1f} then {after:,.1f} {unit}")
            if worse * (after - before) > SOAK_DRIFT * abs(before):
                failures.append(
                    f"Soak: {name}'s {label} went from {before:,.1f} to "
                    f"{after:,.1f} {unit} from its load window's second third to "
                    f"its last, more than {SOAK_DRIFT * 100:g} % worse"
                )
        notes.append(
            f"{name} soak, its load window's second third then its last: "
            + "; ".join(compared)
        )
    return reasons, failures, notes


def check_run(
    run: Run,
    minutes: float | None = None,
    streamed: bool = False,
    build: str | None = None,
) -> dict:
    """One run on its own: `invalid` reasons, `failures` and `notes`, among
    them why its machine was not quiet. Every run is judged on G8; a timed
    run, churn or load, also on G4 and G9; a churn run also on its load
    window, every client served, the store line and its first tokens' waits
    (FIRST_TOKEN_MARGIN). An agent, edit or drift run also on its
    conversations (conversation_failures), and notes what it measured
    (write_notes), a drift run its comparisons too (drift); one whose turns
    cannot be judged (unjudged) is invalid instead. A load
    run's check notes its summaries (load_notes), and judges a soak's drift
    (soak); a soak with a measure it cannot judge is invalid too."""
    result = {
        "invalid": invalid(run, build, streamed),
        "failures": g8_failures(run),
        "notes": [f"not quiet: {reason}" for reason in not_quiet(run)],
    }
    scenario = run.meta.get("scenario", "churn")
    if scenario in CONVERSATION_SCENARIOS:
        reasons = unjudged(run)
        if reasons:
            result["invalid"] += reasons
            return result
        result["failures"] += conversation_failures(run)
        result["notes"] += write_notes(run)
    if scenario == "drift":
        drift_invalid, drift_notes = drift(run)
        result["invalid"] += drift_invalid
        result["notes"] += drift_notes
    if scenario == "load":
        result["notes"] += load_notes(run)
        soak_invalid, soak_failures, soak_notes = soak(run)
        result["invalid"] += soak_invalid
        result["failures"] += soak_failures
        result["notes"] += soak_notes
    if scenario in TIMED_SCENARIOS:
        for gate in (g4, g9):
            gate_failures, gate_notes = gate(run)
            result["failures"] += gate_failures
            result["notes"] += gate_notes
    if scenario != "churn":
        return result
    failures, notes = result["failures"], result["notes"]
    if minutes is None:
        minutes = run.meta.get("minutes")
    if minutes is not None and (run.end is None or run.end["t"] < minutes * 60):
        failures.append(f"the run ended before its {minutes:g} min load window")
    workers = {record["tag"].split("-")[0] for record in run.done}
    missing = [f"w{w}" for w in range(clients.CHURN_WORKERS) if f"w{w}" not in workers]
    if missing:
        failures.append(f"workers that completed no request: {missing}")
    causes = gap_causes(run)
    if causes:
        notes.append(f"gaps past {run_gap_target(run):g} s by cause: {causes}")
    store = store_churn(run)
    if store["oscillations"]:
        failures.append(
            f"store: {store['oscillations']} take backs within {STORE_HORIZON_S} s "
            f"of an earlier one (oscillation)"
        )
    notes.append(f"store: {store}")
    waits = first_token_waits(run)
    if waits:
        record, seconds = max(waits, key=lambda wait: wait[0]["ttft"] / wait[1])
        notes.append(
            f"first token: the longest wait {record['ttft'] / seconds:.2f} x the "
            f"prefill time of the work ahead of it ({record['tag']}, "
            f"{record['ttft']:g} s, {seconds:.0f} s)"
        )
    failures += [
        f"first token: {record['tag']} waited {record['ttft']:g} s, past "
        f"{FIRST_TOKEN_MARGIN} x {seconds:.0f} s, the prefill time of the work "
        "ahead of it at the run's rate"
        for record, seconds in waits
        if record["ttft"] > FIRST_TOKEN_MARGIN * seconds
    ]
    return result


def metrics(run: Run) -> dict[str, list[float]]:
    """The per-request samples of each lower-is-better metric of a run:
    churn's TTFT, completion latency and decode milliseconds per token,
    ttft's TTFT per concurrency, serve1's TTFT and decode per size, warm's
    prompt time per depth, agent's and edit's TTFT per kind of turn."""
    found: dict[str, list[float]] = {}
    scenario = run.meta.get("scenario", "churn")

    def add(name, sample):
        # Keep a missing required measurement visible to the comparison.
        found.setdefault(name, []).append(sample)

    for record in run.done if scenario == "churn" else ():
        add("churn_ttft_s", record.get("ttft"))
        add("churn_latency_s", record["t"] - record["start"])
        # With fewer than two output tokens there is no decode interval.
        tps = record.get("decode_tps")
        if tps is not None or record.get("out") not in (0, 1):
            add("churn_decode_ms_per_token", 1000 / tps if abba.positive(tps) else None)
    for record in run.events:
        if record.get("kind") == "request" and scenario == "ttft":
            add(f"ttft_n{record['n']}_ttft_ms", record.get("ttft_ms"))
        elif record.get("kind") == "request" and scenario == "serve1":
            add(f"serve1_{record['size']}_ttft_ms", record.get("ttft_ms"))
            decode = record.get("decode_ms_per_token")
            if decode is not None or record.get("out") not in (0, 1):
                add(f"serve1_{record['size']}_decode_ms_per_token", decode)
        elif record.get("kind") == "request" and scenario in CONVERSATION_SCENARIOS:
            add(f"{scenario}_{record['turn_kind']}_ttft_ms", record.get("ttft_ms"))
        elif record.get("kind") == "warm" and not record.get("discarded"):
            add(f"warm_{record['depth']}_prompt_ms", record.get("prompt_ms"))
    return found


def server_options(arguments: str) -> tuple[str, ...]:
    """Allow an independent cache directory for each otherwise identical run."""
    tokens = iter(shlex.split(arguments))
    options = []
    for token in tokens:
        key, equals, _ = token.partition("=")
        if key == "--cache-dir":
            if not equals:
                next(tokens, None)
            token = key
        options.append(token)
    return tuple(options)


def workload(run: Run) -> tuple:
    """The client inputs, excluding generated replies and timings. Churn
    runs for a fixed duration, so its request count is an outcome."""
    scenario = run.meta.get("scenario", "churn")
    options = {
        key: run.meta.get(key) for key in ("machine", "model", "revision", "draft")
    }
    options["server"] = server_options(run.meta.get("server_args") or "")
    if scenario == "churn":
        env = run.meta.get("env") or {}
        options.update(
            minutes=run.meta.get("minutes"),
            order=run.meta.get("order"),
            base=env.get("CHURN_BASE", clients.CHURN_DEFAULT_BASE),
            step=env.get("CHURN_STEP", clients.CHURN_DEFAULT_STEP),
        )
    # TTFT and conversation summaries identify the input corpus. A warm
    # trial picks the texts. Compare the actual requests, not just counts.
    conversation = ("turn", "turn_kind", "conv", "material_sha256")
    fields = {
        "ttft": ("n", "round", "conv", "prompts_sha256"),
        "serve1": ("size", "sample"),
        "warm": ("depth", "trial", "index", "discarded"),
        "agent": conversation,
        "edit": conversation,
        "drift": conversation,
    }
    keys = fields.get(scenario)
    cases = []
    for event in run.events:
        if event.get("kind") == "start" and scenario in CONVERSATION_SCENARIOS:
            options.update(gap=event["gap"], turn_tokens=event["turn_tokens"])
        if keys and event.get("kind") in ("request", "warm", "summary"):
            cases.append(tuple(event.get(k) for k in keys))
    return scenario, options, cases


def compare(runs: list[Run]) -> tuple[list[str], list[str]]:
    """Two builds on four runs in ABBA order: each run must pass its own
    check on a quiet machine, the two A runs and the two B runs must each
    be one build, the builds two, and every metric of the same work must pass
    abba.compare. Returns the problems and one line per metric."""
    problems, lines = [], []
    for run in runs:
        checked = check_run(run)
        problems += [
            f"{run.label}: {reason}"
            for reason in checked["invalid"] + checked["failures"] + not_quiet(run)
        ]
    a1, b1, b2, a2 = (run.build for run in runs)
    if not all((a1, b1, b2, a2)) or a1 != a2 or b1 != b2:
        problems.append(f"the rounds are not A B B A of two builds: {[a1, b1, b2, a2]}")
    elif a1 == b1:
        problems.append(f"both builds are {a1}")
    if len({(r.directory / f"{r.label}.out").resolve() for r in runs}) != 4:
        problems.append("ABBA requires four distinct runs")
    expected = workload(runs[0])
    for run in runs[1:]:
        if workload(run) != expected:
            problems.append(f"{run.label}: workload differs from {runs[0].label}")
    rounds = [metrics(run) for run in runs]
    names = sorted(set().union(*rounds))
    if not names:
        problems.append("the four runs share no metric")
    for name in names:
        samples = [r.get(name, []) for r in rounds]
        counts = list(map(len, samples))
        if not all(counts) or (not name.startswith("churn_") and len(set(counts)) != 1):
            problems.append(f"{name}: incomplete samples across rounds {counts}")
            continue
        if not all(abba.positive(value) for sample in samples for value in sample):
            problems.append(f"{name}: invalid timing sample")
            continue
        result = abba.compare_samples(samples)
        lines.append(f"{name}: {abba.describe(result)}")
        if not result["pass"]:
            problems.append(f"{name}: {result['verdict']}")
    return problems, lines


def load_levels(run: Run) -> dict[int, dict]:
    """A load run's levels that ran to their summary, by their N: each with
    its start, which says what its clients sent, and its requests summarized
    again (summarized)."""
    levels = {}
    for server in run.servers.values():
        events = server["events"]
        start = next((e for e in events if e.get("kind") == "start"), None)
        summary = next((e for e in events if e.get("kind") == "summary"), None)
        if start and summary:
            levels[start["n"]] = {
                "start": start,
                "summary": summarized(events, summary["seconds"], 1),
            }
    return levels


def load_work(run: Run, start: dict) -> dict:
    """What a load level's clients sent, by the name its run's meta or its
    start gives it: the machine and model, the load window (minutes), the
    clients' roles (their N and mix), the agent sessions' turns and tool
    results (turn_tokens), the mean wait between requests (gap), whether
    they set max_tokens, as every request did before --no-max-tokens, the
    client's Python, whose standard library's sources are the prompts' text
    (clients.ttft_corpus), and the decode clients' ask and max_tokens
    (decode_ask, decode_tokens), which a start before the current ones does
    not record."""
    return {
        "machine": run.meta.get("machine"),
        "model": run.meta.get("model"),
        **{
            key: start[key]
            for key in ("minutes", "roles", "turns", "turn_tokens", "gap")
        },
        "max_tokens": start.get("max_tokens", True),
        "python": start["python"],
        "decode_ask": start.get("decode_ask"),
        "decode_tokens": start.get("decode_tokens"),
    }


def score(summary: dict) -> dict[str, float | None]:
    """A load level's scorecard rows by name, from its LoadSummary: its
    output tokens a second, then of all requests and of each role's its
    whole answers and each of SCORE_LATENCIES at its points, in ms."""
    rows = {"output tokens/s": summary["tokens_per_second"]}
    for scope, measures in (("all", summary), *summary["roles"].items()):
        rows[f"{scope} whole answers"] = measures["outcomes"].get("done", 0)
        for name, key, points in SCORE_LATENCIES:
            for point in points:
                rows[f"{scope} {name} {point} ms"] = measures[key].get(point)
    return rows


def scorecard(baseline: Run, runs: list[Run]) -> tuple[list[str], list[str]]:
    """Load runs' levels beside a baseline's, a markdown table for each level
    the baseline shares with a run: each of its rows (score) the baseline's
    value, then each run's with its change against the baseline's, nothing
    judged, as latency is a trade-off against throughput weighed whole; then
    why a run's machine was not quiet (not_quiet), which voids its times.
    Every level is summarized again from its records, so a baseline recorded
    by an earlier harness is measured as the runs are. Returns the problems,
    each of which refuses the whole card: a run that is not a load run, no
    level shared, or a run whose clients sent other work (load_work) than
    the baseline's at a level they share, named by what differs; and the
    lines."""
    everyone = [baseline, *runs]
    problems = [
        f"{run.label}: not a load run"
        for run in everyone
        if run.meta.get("scenario") != "load"
    ]
    if problems:
        return problems, []
    levels = [load_levels(run) for run in everyone]
    shared = sorted(set(levels[0]) & set().union(*levels[1:]))
    if not shared:
        problems.append(f"no run has a level of {baseline.label}'s")
    for n in shared:
        work = load_work(baseline, levels[0][n]["start"])
        for run, level in zip(runs, levels[1:]):
            other = load_work(run, level[n]["start"]) if n in level else work
            differ = [name for name, value in work.items() if other[name] != value]
            if differ:
                problems.append(
                    f"{run.label}: its clients at n={n} sent other work than "
                    f"{baseline.label}'s ({', '.join(differ)})"
                )
    if problems:
        return problems, []

    def figure(number):
        if number is None:
            return "-"
        return f"{number:,}" if isinstance(number, int) else f"{number:,.1f}"

    def change(number, base):
        if number is None or not base:
            return ""
        return f" ({(number - base) / base * 100:+.1f} %)"

    lines = []
    for n in shared:
        base, *others = (
            score(level[n]["summary"]) if n in level else {} for level in levels
        )
        lines += [
            f"load n={n}, changes against {baseline.label}",
            "",
            "| | " + " | ".join(run.label for run in everyone) + " |",
            "| --- |" + " ---: |" * len(everyone),
        ]
        lines += [
            f"| {row} | {figure(value)} | "
            + " | ".join(
                figure(other.get(row)) + change(other.get(row), value)
                for other in others
            )
            + " |"
            for row, value in base.items()
        ]
        lines.append("")
    lines += [
        f"{run.label}: not quiet: {why}" for run in everyone for why in not_quiet(run)
    ]
    return [], lines


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run", help="check one run on its own")
    one.add_argument("directory", type=Path)
    one.add_argument("label")
    one.add_argument("--minutes", type=float, help="the run's load window")
    one.add_argument(
        "--streamed",
        action="store_true",
        help="the model must have started with its routed experts streamed",
    )
    one.add_argument("--build", help="the build id the run must have served")
    two = commands.add_parser("compare", help="compare two builds on ABBA runs")
    two.add_argument(
        "runs", type=Path, nargs=4, metavar="RUN", help="RUN_DIR/LABEL, as A1 B1 B2 A2"
    )
    card = commands.add_parser(
        "scorecard", help="put load runs' levels beside a baseline's"
    )
    card.add_argument("baseline", type=Path, help="RUN_DIR/LABEL, the baseline")
    card.add_argument(
        "runs", type=Path, nargs="+", metavar="RUN", help="RUN_DIR/LABEL, each run"
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "run":
        result = check_run(
            Run(args.directory, args.label), args.minutes, args.streamed, args.build
        )
        for note in result["notes"]:
            print(f"NOTE {note}")
        for reason in result["invalid"]:
            print(f"INVALID {reason}")
        for failure in result["failures"]:
            print(f"FAIL {failure}")
        bad = result["invalid"] or result["failures"]
        print("check: " + ("FAIL" if bad else "PASS"))
        return 1 if bad else 0
    if args.command == "scorecard":
        problems, lines = scorecard(
            Run(args.baseline.parent, args.baseline.name),
            [Run(path.parent, path.name) for path in args.runs],
        )
        for line in lines:
            print(line)
        for problem in problems:
            print(f"INVALID {problem}")
        return 1 if problems else 0
    problems, lines = compare([Run(path.parent, path.name) for path in args.runs])
    for line in lines:
        print(line)
    for problem in problems:
        print(f"FAIL {problem}")
    print("compare: " + ("FAIL" if problems else "PASS"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

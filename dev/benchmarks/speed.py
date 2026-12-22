#!/usr/bin/env python3
"""Measure LLM servers' speed through their OpenAI-compatible API.

    python3 dev/benchmarks/speed.py --engine splash http://127.0.0.1:8000/v1

Any server that streams /v1/chat/completions serves: Splash, llama.cpp's
llama-server, oMLX, LM Studio, Ollama and others. Python 3.9 or later, no
packages. Two cases:

- short: the 16 coding prompts of speed_prompts.json beside this file, one
  request at a time, then at each --concurrency above 1, each pass behind a
  tag of its own so that no prefix cache holds what a pass before it sent;
- long: a prompt of about --long-tokens tokens, each time behind a new random
  tag so that no cache holds it (cold), then the same request again (replay),
  which a prefix cache answers.

Timing is the client's, from the stream. TTFT is the time to the first
streamed text or reasoning; decode tok/s is the completion tokens after the
first over the time from the first streamed text to the last; prefill tok/s
is the cold long prompt's tokens no cache held over TTFT (a short prompt's
TTFT is mostly a request's fixed cost, a replay's a cache's); aggregate
tok/s is a concurrent run's completion tokens over its wall time. Token
counts are the server's usage (stream_options.include_usage). A server that
sends none is counted by its streamed chunks, marked ~: an undercount where
a chunk holds several tokens.

Compare engines on one Mac, one engine loaded at a time, the same model file,
prompts and settings: serve one, run this with --out, stop it, serve the
next, then print the runs together with --report A.json B.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import platform
import secrets
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPTS = Path(__file__).with_name("speed_prompts.json")
WARMUP_TEXT = "Count upward from 1 to 20, one number a line."
# The long prompt's characters a token, as Qwen's tokenizers read it; the
# table shows the server's count.
LONG_CHARS_PER_TOKEN = 3.2
RULE = (
    "Same Mac, one engine loaded at a time, the same model file, prompts and "
    "settings: stop each server before the next starts."
)
# Requests connect directly: a proxy, the environment's or the system's, would
# sit between the client and the server it times.
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class EngineFailed(Exception):
    """An engine the run cannot measure: why."""


def headers(key: str | None) -> dict:
    found = {"Content-Type": "application/json"}
    if key:
        found["Authorization"] = f"Bearer {key}"
    return found


def first_model(url: str, key: str | None) -> str:
    request = urllib.request.Request(url + "/models", headers=headers(key))
    with DIRECT.open(request, timeout=10) as response:
        return json.load(response)["data"][0]["id"]


def request_body(model: str, text: str, max_tokens: int, args) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": args.temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.top_p is not None:
        body["top_p"] = args.top_p
    if args.thinking != "server":
        body["chat_template_kwargs"] = {"enable_thinking": args.thinking == "on"}
    body.update(args.extra_body)
    return body


def stream(url: str, key: str | None, body: dict, timeout: float) -> dict:
    """One streamed chat completion: its times on this clock, the server's
    usage, and what it streamed."""
    request = urllib.request.Request(
        url + "/chat/completions", data=json.dumps(body).encode(), headers=headers(key)
    )
    row = {"start": time.perf_counter(), "first": None, "last": None, "usage": None}
    row.update(chunks=0, reasoning_chunks=0, finish=None)
    text = hashlib.sha256()
    try:
        response = DIRECT.open(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        reason = error.read()[:500].decode(errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {reason}") from None
    with response:
        for line in response:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue  # blank lines, comments, keepalives
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(f"server error: {event['error']}")
            # A server may emit many tokens in one event. They arrived
            # together, so one event alone cannot time a decode interval.
            received = time.perf_counter()
            row["usage"] = event.get("usage") or row["usage"]
            metrics = event.get("metrics")
            if isinstance(metrics, dict):
                counts = metrics.get("speculation")
                if isinstance(counts, dict) and all(
                    type(counts.get(k)) is int and counts[k] >= 0
                    for k in ("drafted_tokens", "accepted_draft_tokens", "cycles")
                ):
                    row["speculation"] = counts
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                content = delta.get("content") or ""
                reasoning = (
                    delta.get("reasoning_content") or delta.get("reasoning") or ""
                )
                row["finish"] = choice.get("finish_reason") or row["finish"]
                if content or reasoning or delta.get("tool_calls"):
                    if row["first"] is None:
                        row["first"] = received
                    row["last"] = received
                    row["chunks"] += 1
                    row["reasoning_chunks"] += bool(reasoning)
                    text.update((reasoning + content).encode())
        else:
            if not row["finish"]:
                raise RuntimeError("incomplete stream: no finish reason or [DONE]")
    row["end"] = time.perf_counter()
    if row["first"] is None:
        raise RuntimeError("the stream held no text")
    row["output_sha256"] = text.hexdigest()[:16]
    return row


def measure(row: dict) -> dict:
    """A streamed request's token counts and rates."""
    usage = row.pop("usage") or {}
    completion = usage.get("completion_tokens")
    row["tokens_from"] = "chunks" if completion is None else "usage"
    row["completion_tokens"] = row["chunks"] if completion is None else completion
    row["prompt_tokens"] = usage.get("prompt_tokens")
    row["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get(
        "cached_tokens"
    )
    row["ttft_s"] = row["first"] - row["start"]
    row["decode_s"] = row["last"] - row["first"]
    row["e2e_s"] = row["end"] - row["start"]
    row["decode_tps"] = None
    if row["completion_tokens"] > 1 and row["decode_s"] > 0:
        row["decode_tps"] = (row["completion_tokens"] - 1) / row["decode_s"]
    row["prefill_tps"] = None
    if row["prompt_tokens"]:
        uncached = row["prompt_tokens"] - (row["cached_tokens"] or 0)
        row["prefill_tps"] = uncached / row["ttft_s"]
    return row


def run_case(engine: dict, case: str, jobs: list, concurrency: int, args) -> list:
    """The jobs' requests, `concurrency` at a time; a failed one is a row
    with its error."""

    def one(job):
        index, repeat, text, max_tokens = job
        row = {"engine": engine["label"], "case": case, "concurrency": concurrency}
        row.update(index=index, repeat=repeat, prompt_chars=len(text))
        body = request_body(engine["model"], text, max_tokens, args)
        try:
            row.update(stream(engine["url"], engine["key"], body, args.timeout))
            return measure(row)
        except Exception as error:  # recorded with the results
            row["error"] = f"{type(error).__name__}: {error}"
            return row

    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        return list(pool.map(one, jobs))


def tag(*parts) -> str:
    return "[" + "-".join(map(str, parts)) + "]\n\n"


def long_prompt(prompts: list, tokens: int) -> str:
    """About `tokens` tokens: the coding prompts, numbered, over and over,
    and a question on them."""
    parts, size = [], 0
    while size < tokens * LONG_CHARS_PER_TOKEN:
        parts.append(
            f"### Task {len(parts) + 1}\n{prompts[len(parts) % len(prompts)]}\n"
        )
        size += len(parts[-1])
    return "".join(parts) + (
        f"Which of the {len(parts)} tasks above return a boolean? List their numbers."
    )


def run_engine(engine: dict, prompts: list, args) -> list:
    warmup = [(i, 0, WARMUP_TEXT, 32) for i in range(args.warmup)]
    for row in run_case(engine, "warmup", warmup, 1, args):
        if "error" in row:
            raise EngineFailed(f"{engine['label']}: warmup failed: {row['error']}")
    rows = []
    for concurrency in args.concurrency:
        jobs = [
            (
                i,
                r,
                tag(*([args.nonce] if args.nonce else []), concurrency, r, i) + text,
                args.max_tokens,
            )
            for r in range(args.repeats)
            for i, text in enumerate(prompts)
        ]
        rows += run_case(engine, "short", jobs, concurrency, args)
    if args.long_tokens:
        text = long_prompt(prompts, args.long_tokens)
        for r in range(args.long_repeats):
            job = [(0, r, tag(secrets.token_hex(8)) + text, args.long_max_tokens)]
            rows += run_case(engine, "long", job, 1, args)
            rows += run_case(engine, "long replay", job, 1, args)
    return rows


def median(values: list):
    values = [value for value in values if value is not None]
    return statistics.median(values) if values else None


def summarize(rows: list) -> list:
    """A line for each engine, case and concurrency: medians, the decode
    rate's mean and standard error over requests, and a concurrent run's
    aggregate."""
    groups = {}
    for row in rows:
        key = (row["engine"], row["case"], row["concurrency"])
        groups.setdefault(key, []).append(row)
    lines = []
    for (engine, case, concurrency), group in groups.items():
        done = [row for row in group if "error" not in row]
        line = {"engine": engine, "case": case, "concurrency": concurrency}
        line.update(ok=len(done), requests=len(group))
        for key in ("prompt_tokens", "cached_tokens", "completion_tokens", "ttft_s"):
            line[key] = median([row[key] for row in done])
        line["prefill_tps"] = None
        if case == "long":
            line["prefill_tps"] = median([row["prefill_tps"] for row in done])
        decode = [row["decode_tps"] for row in done if row["decode_tps"] is not None]
        line["decode_tps"] = statistics.fmean(decode) if decode else None
        line["decode_se"] = None
        if len(decode) > 1:
            line["decode_se"] = statistics.stdev(decode) / len(decode) ** 0.5
        line["aggregate_tps"] = None
        if concurrency > 1 and done:
            wall = max(row["end"] for row in done) - min(row["start"] for row in done)
            line["aggregate_tps"] = sum(row["completion_tokens"] for row in done) / wall
        drafts = [row["speculation"] for row in done if row.get("speculation")]
        cycles = sum(d["cycles"] for d in drafts)
        proposed = sum(d["drafted_tokens"] for d in drafts)
        accepted = sum(d["accepted_draft_tokens"] for d in drafts)
        if cycles and proposed:
            line["tokens_per_cycle"] = 1 + accepted / cycles
            line["proposals_per_cycle"] = proposed / cycles
            line["acceptance"] = accepted / proposed
        line["counted"] = any(row["tokens_from"] == "chunks" for row in done)
        line["reasoning"] = sum(row["reasoning_chunks"] > 0 for row in done)
        lines.append(line)
    return lines


def number(value, digits=0) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def table(lines: list) -> str:
    out = [
        "| engine | case | c | ok | prompt tok | cached | output tok | TTFT ms"
        " | prefill tok/s | decode tok/s | aggregate tok/s | draft/cycle | accepted | tok/cycle |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for line in lines:
        mark = "~" if line["counted"] else ""
        decode = number(line["decode_tps"], 1)
        if line["decode_se"] is not None:
            decode += f" ± {line['decode_se']:.1f}"
        aggregate = line["aggregate_tps"]
        ttft = None if line["ttft_s"] is None else line["ttft_s"] * 1000
        cells = (
            line["engine"],
            line["case"],
            line["concurrency"],
            f"{line['ok']}/{line['requests']}",
            number(line["prompt_tokens"]),
            number(line["cached_tokens"]),
            mark + number(line["completion_tokens"]),
            number(ttft),
            number(line["prefill_tps"]),
            mark + decode,
            "-" if aggregate is None else mark + number(aggregate, 1),
            number(line.get("proposals_per_cycle"), 2),
            f"{line['acceptance']:.1%}" if "acceptance" in line else "-",
            number(line.get("tokens_per_cycle"), 2),
        )
        out.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(out)


def notes(lines: list, thinking: str, long_tokens: int = 0) -> list:
    found = []
    for line in lines:
        # A server that cuts a prompt to its context counts far fewer tokens
        # than the long prompt's.
        counted = line["prompt_tokens"]
        if line["case"] == "long" and counted and counted < long_tokens / 2:
            found.append(
                f"{line['engine']} long: the server counted {counted:,.0f} prompt "
                f"tokens of about {long_tokens:,} sent: it may have cut the prompt "
                "to its context, and its prefill rate is then the cut prompt's"
            )
        if line["counted"]:
            found.append(
                f"{line['engine']} sent no usage: ~ counts its streamed chunks, an "
                "undercount where a chunk holds several tokens"
            )
        if thinking == "off" and line["reasoning"]:
            found.append(
                f"{line['engine']} reasoned in {line['reasoning']} {line['case']} answers "
                "with thinking off: it ignores chat_template_kwargs; pass its own switch "
                'with --extra-body (Ollama: \'{"reasoning_effort": "none"}\')'
            )
        if line["ok"] < line["requests"]:
            failed = line["requests"] - line["ok"]
            found.append(f"{line['engine']} {line['case']}: {failed} requests failed")
    return list(dict.fromkeys(found))


def machine() -> dict:
    found = {"platform": platform.platform(), "python": platform.python_version()}
    for key in ("hw.model", "machdep.cpu.brand_string", "hw.memsize"):
        try:
            found[key] = subprocess.run(
                ["sysctl", "-n", key], capture_output=True, text=True, timeout=5
            ).stdout.strip()
        except OSError:
            pass
    return found


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=RULE)
    parser.add_argument(
        "--engine",
        nargs="+",
        action="append",
        default=[],
        metavar="LABEL URL [MODEL [API_KEY]]",
        help="a server: a label, its base URL, its model (else the first of /v1/models) "
        "and API key; repeat for servers on other Macs, measured one after another",
    )
    parser.add_argument(
        "--report",
        nargs="+",
        type=Path,
        default=[],
        metavar="JSON",
        help="print earlier runs' --out files as one table",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=PROMPTS,
        help='the short prompts, a JSON file of {"prompts": [{"text": ...}, ...]} '
        "(default: speed_prompts.json)",
    )
    parser.add_argument("--max-tokens", type=int, default=1024, help="default: 1024")
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="passes over the short prompts (default: 1), each behind a tag of its own",
    )
    parser.add_argument(
        "--concurrency",
        type=lambda s: [int(each) for each in s.split(",")],
        default=[1],
        help="concurrent short requests, a comma list such as 1,4 (default: 1)",
    )
    parser.add_argument(
        "--long-tokens",
        type=int,
        default=32768,
        help="the long prompt's length; 0 skips the long case (default: 32768)",
    )
    parser.add_argument("--long-max-tokens", type=int, default=128, help="default: 128")
    parser.add_argument("--long-repeats", type=int, default=3, help="default: 3")
    parser.add_argument(
        "--warmup", type=int, default=2, help="short requests first (default: 2)"
    )
    parser.add_argument(
        "--thinking",
        choices=("off", "on", "server"),
        default="off",
        help="sent as chat_template_kwargs.enable_thinking, or left to the server "
        "(default: off)",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="default: 0, greedy"
    )
    parser.add_argument("--top-p", type=float)
    parser.add_argument(
        "--extra-body",
        type=json.loads,
        default={},
        help="a JSON object merged into every request",
    )
    parser.add_argument(
        "--nonce",
        nargs="?",
        const=secrets.token_hex(4),
        metavar="SEED",
        help="start each short prompt's tag with SEED so that a later run against "
        "the same server finds none in its prefix cache; give every engine the same "
        "SEED for the same text",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=900,
        help="the seconds a request waits to connect and for each next part of its "
        "stream (900)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(time.strftime("speed-%Y%m%d-%H%M%S.json")),
        help="the JSON of the run (default: speed-DATE-TIME.json)",
    )
    args = parser.parse_args(argv)
    if any(not 2 <= len(spec) <= 4 for spec in args.engine):
        parser.error("--engine takes LABEL URL [MODEL [API_KEY]]")
    if len({spec[0] for spec in args.engine}) != len(args.engine):
        parser.error("--engine labels must be distinct")
    if len(set(args.concurrency)) != len(args.concurrency):
        parser.error("--concurrency counts must be distinct")
    if not args.engine and not args.report:
        parser.error("give --engine or --report")
    if any(count < 1 for count in args.concurrency):
        parser.error("--concurrency takes counts of 1 or more")
    return args


def write(run: dict, rows: list, args) -> None:
    run["summary"] = summarize(rows)
    run["requests"] = rows
    args.out.write_text(json.dumps(run, indent=1) + "\n")


def stop(run: dict, rows: list, args, reason: str):
    """Ends a run at an engine it cannot measure, its --out holding the
    engines measured before it."""
    if rows:
        write(run, rows, args)
        reason += f"; {args.out} holds the engines measured before it"
    sys.exit(reason)


def main(argv=None) -> int:
    args = parse_args(argv)
    print(RULE)
    if args.report:
        runs = [json.loads(path.read_text()) for path in args.report]
        print(table([line for run in runs for line in run["summary"]]))
        for key in ("machine", "settings", "prompts_sha256"):
            if len({json.dumps(run[key], sort_keys=True) for run in runs}) > 1:
                print(f"- the runs differ in their {key}: see their JSON")
        for run in runs:
            settings = run["settings"]
            for note in notes(
                run["summary"], settings["thinking"], settings.get("long_tokens", 0)
            ):
                print("- " + note)
        return 0
    prompts = [item["text"] for item in json.loads(args.prompts.read_text())["prompts"]]
    run = {"machine": machine(), "engines": []}
    # The options but the servers (their API keys), the files and the timeout.
    left_out = ("engine", "report", "prompts", "out", "timeout")
    run["settings"] = {k: v for k, v in vars(args).items() if k not in left_out}
    run["prompts_sha256"] = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    print(
        run["machine"].get("hw.model"), run["machine"].get("machdep.cpu.brand_string")
    )
    rows = []
    for label, url, *rest in args.engine:
        url = url.rstrip("/")
        url = url if url.endswith("/v1") else url + "/v1"
        engine = {"label": label, "url": url, "key": rest[1] if len(rest) > 1 else None}
        try:
            engine["model"] = rest[0] if rest else first_model(url, engine["key"])
        except (OSError, LookupError, ValueError) as error:
            reason = f"no model from {url}/models ({error}); give one after the URL"
            stop(run, rows, args, f"{label}: {reason}")
        print(f"{label}: {url} model {engine['model']}", flush=True)
        try:
            rows += run_engine(engine, prompts, args)
        except EngineFailed as error:
            stop(run, rows, args, str(error))
        except KeyboardInterrupt:
            stop(run, rows, args, f"{label}: interrupted")
        run["engines"].append({key: engine[key] for key in ("label", "url", "model")})
        write(run, rows, args)
    print(table(run["summary"]))
    for note in notes(run["summary"], args.thinking, args.long_tokens):
        print("- " + note)
    print(f"wrote {args.out}")
    # Keep partial runs useful for diagnosis, including every failed request.
    return 0 if any("error" not in row for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

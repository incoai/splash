"""Run an end-to-end retrieval check against a local native Splash server."""

import argparse
import json
import random
import secrets
import time

import requests

MAX_CONTEXT = 1 << 20

OUTPUT_BUDGET = 16


def prompt_for(endpoint: str, target: int, code: str) -> str:
    intro = f"The secret project code is {code}. Remember it for later.\n"
    end = "\nWhat is the secret project code at the beginning? Reply with only the exact code."
    rng = random.Random(42)
    sentences = (
        " The river winds through the valley.",
        " Thin clouds pass above the lake.",
        " Soft rain falls across the fields.",
    )
    text = intro + "".join(rng.choices(sentences, k=(target - 100) // 7))
    padding = 2
    for _ in range(3):
        prompt = text + " water" * padding + end
        res = requests.post(
            endpoint + "/count_tokens",
            json={
                "messages": [{"role": "user", "content": prompt}],
                "reasoning_effort": "none",
            },
            timeout=120,
        )
        res.raise_for_status()
        count = res.json()["input_tokens"]
        print("Splash counted", count, "prompt tokens", flush=True)
        if count == target:
            return prompt
        padding += target - count
        if not 1 <= padding <= 256:
            raise ValueError(f"Unexpected token count {count}")
    raise ValueError("Could not construct an exact-length prompt")


def check(port: int, target: int) -> None:
    root = f"http://127.0.0.1:{port}"
    endpoint = root + "/v1/chat/completions"
    catalog = requests.get(root + "/v1/models", timeout=10)
    catalog.raise_for_status()
    model = catalog.json()["data"][0]
    if model["max_model_len"] != MAX_CONTEXT:
        raise ValueError(
            f"Expected a full context window, got {model['max_model_len']}"
        )
    status = requests.get(root + "/status", timeout=10)
    status.raise_for_status()
    if not status.json()["transport"]["ready"]:
        raise RuntimeError("The native engine is not ready")
    code = secrets.choice(["ORCHID", "SAPPHIRE", "FALCON", "CYPRESS", "SUNRISE"]) + str(
        secrets.randbelow(900) + 100
    )
    prompt = prompt_for(endpoint, target, code)
    print("Beginning-only code", code, "prompt bytes", len(prompt.encode()), flush=True)
    payload = {
        "model": model["id"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": OUTPUT_BUDGET,
        "reasoning_effort": "none",
        "temperature": 0,
        "stream": True,
        "return_progress": True,
        "stream_options": {"include_usage": True},
    }
    t = time.monotonic()
    text = ""
    used = processed = 0
    last_report = 0
    done = False
    finish = None
    with requests.post(
        endpoint, json=payload, stream=True, timeout=(10, 240)
    ) as response:
        if not response.ok:
            raise RuntimeError(
                f"Splash returned {response.status_code} {response.text[:400]}"
            )
        for line in response.iter_lines():
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                done = True
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            if "prompt_progress" in event:
                progress = event["prompt_progress"]
                processed = progress["processed"]
                if (
                    progress["total"] != target
                    or not last_report <= processed <= target
                ):
                    raise RuntimeError(progress)
                if processed == target or processed - last_report >= 8192:
                    last_report = processed
                    print(
                        f"{processed}/{target} processed in {time.monotonic() - t:.1f}s",
                        flush=True,
                    )
            if event.get("usage"):
                used = event["usage"]["prompt_tokens"]
            for choice in event["choices"]:
                text += choice["delta"].get("content") or ""
                finish = choice.get("finish_reason") or finish
    print(
        "Expected",
        code,
        "received",
        repr(text),
        "finish",
        finish,
        "usage",
        used,
    )
    if not (
        done
        and processed == used == target
        and finish == "stop"
        and text.strip() == code
    ):
        raise AssertionError("Retrieval failed")
    print("PASS", target, "prompt tokens in", round(time.monotonic() - t, 1), "seconds")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tokens", type=int, default=MAX_CONTEXT - OUTPUT_BUDGET)
    args = parser.parse_args()
    if not 256 <= args.tokens <= MAX_CONTEXT - OUTPUT_BUDGET:
        parser.error("Choose a prompt length between 256 and 1048560")
    check(args.port, args.tokens)


if __name__ == "__main__":
    main()

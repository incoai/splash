#!/usr/bin/env python3
"""T5 补充：固定 8k 提示两次（冷/热），取 TTFT 与 decode。写 results/<label>/ttft_probe.json。"""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

from tasks import SECTIONS

PORT = 8000
MODEL = os.environ.get("BENCH_MODEL", "local/qwen4-35b-U")


def build(n=120):
    body = "\n".join(f"第 {i + 1} 节：{SECTIONS[i % len(SECTIONS)]}" for i in range(n))
    return body + "\n\n以上材料共多少节？只回答数字。"


def chat(prompt, max_tokens=64):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0,
                       "reasoning_effort": "none", "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        obj = json.loads(r.read().decode())
    wall = time.time() - t0
    met = obj.get("metrics") or {}
    lat = met.get("request_latency") or {}
    return {"wall_s": round(wall, 2), "ttft_s": round((lat.get("ttft_ms") or 0) / 1000, 3),
            "decode_tok_s": round(lat.get("stream_tokens_per_second") or 0, 1),
            "prompt_tokens": (obj.get("usage") or {}).get("prompt_tokens"),
            "text": ((obj.get("choices") or [{}])[0].get("message") or {}).get("content", "")[:60],
            "cache": (met.get("cache") or {}).get("status")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    p = build()
    out = {"label": a.label, "cold": chat(p), "warm": chat(p)}
    d = Path(__file__).parent / "results" / a.label
    d.mkdir(parents=True, exist_ok=True)
    (d / "ttft_probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False))

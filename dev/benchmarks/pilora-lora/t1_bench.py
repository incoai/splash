#!/usr/bin/env python3
"""T1：13 项确定性任务（复用 12-08 任务集），单臂单次，结果落 results/<label>/<effort>/。

用法: python3 t1_bench.py --label baseline --effort low [--only a,b] [--force]
"""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

from tasks import TASKS

PORT = 8000
MODEL = os.environ.get("BENCH_MODEL", "local/qwen4-35b-U")
ROOT = Path(__file__).parent / "results"


def status_snapshot():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/status", timeout=10) as r:
            d = json.loads(r.read().decode())
        return {
            "metrics": d.get("metrics"),
            "identity": d.get("identity"),
            "kv_format": (d.get("identity") or {}).get("kv", {}).get("format"),
            "ready": d.get("ready"),
        }
    except Exception as e:
        return {"error": str(e)}


def chat(prompt, max_tokens, effort, timeout=2400):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "reasoning_effort": effort,
        "stream": False,
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read().decode("utf-8"))
    wall = time.time() - t0

    usage = obj.get("usage") or {}
    met = obj.get("metrics") or {}
    lat = met.get("request_latency") or {}
    spec = met.get("speculation") or {}
    choice = (obj.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    ct = usage.get("completion_tokens") or 0
    rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    return {
        "text": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or "",
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": ct,
        "reasoning_tokens": rt,
        "answer_tokens": ct - rt,
        "wall_s": round(wall, 2),
        "ttft_s": round((lat.get("ttft_ms") or 0) / 1000.0, 3),
        "decode_tok_s": round(lat.get("stream_tokens_per_second") or 0, 1),
        "finish_reason": choice.get("finish_reason"),
        "accepted_per_cycle": round(spec.get("accepted_draft_tokens", 0) / spec["cycles"], 2) if spec.get("cycles") else None,
        "spec": spec,
        "cache": (met.get("cache") or {}).get("status"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--only", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=0)
    a = ap.parse_args()

    d = ROOT / a.label / a.effort
    d.mkdir(parents=True, exist_ok=True)
    (ROOT / a.label).mkdir(parents=True, exist_ok=True)
    (ROOT / a.label / "status_before.json").write_text(
        json.dumps(status_snapshot(), ensure_ascii=False, indent=2), encoding="utf-8")

    print("warmup ...", flush=True)
    w = chat("你好，回复一个「好」字。", 32, "none")
    print(f"warmup ok wall {w['wall_s']}s ttft {w['ttft_s']}s", flush=True)

    for t in TASKS:
        if a.only and t["id"] not in a.only.split(","):
            continue
        p = d / f"{t['id']}.json"
        if p.exists() and not a.force:
            print(f"skip {t['id']}", flush=True)
            continue
        mt = a.max_tokens or (t["max_tokens"] if a.effort == "none" else max(t["max_tokens"], 6144))
        try:
            r = chat(t["prompt"], mt, a.effort)
            g = t["grader"](r["text"], r)
        except Exception as e:
            print(f"ERR  {t['id']}: {e}", flush=True)
            r, g = {"text": "", "error": str(e), "wall_s": 0, "completion_tokens": 0,
                    "reasoning_tokens": 0, "ttft_s": 0, "decode_tok_s": 0,
                    "finish_reason": "error"}, {"pass": False, "score": 0, "detail": str(e)}
        rec = {**r, "task": t["id"], "effort": a.effort, "max_tokens": mt, "grade": g,
               "label": a.label}
        p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{t['id']:14} {'PASS' if g['pass'] else 'FAIL':4} "
              f"| wall {r['wall_s']:>7}s ttft {r['ttft_s']:>6}s dec {r['decode_tok_s']:>6} "
              f"| out {r['completion_tokens']:>5} (think {r['reasoning_tokens']:>4}) "
              f"| acc/cyc {r.get('accepted_per_cycle')} | {g.get('detail', '')[:50]}", flush=True)

    (ROOT / a.label / "status_after_t1.json").write_text(
        json.dumps(status_snapshot(), ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()

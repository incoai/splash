#!/usr/bin/env python3
"""T3：MultiHiertt 风格双表多跳数值推理（自建 2 题，非官方数据）。

Q1 需要两张表按季度对齐后算比例差；Q2 需要收入表 × 毛利率表 join 后求年度差额。
用法: python3 t3_multihiertt.py --label baseline
"""
import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path

PORT = 8000
MODEL = os.environ.get("BENCH_MODEL", "local/qwen4-35b-U")
ROOT = Path(__file__).parent / "results"

Q1 = """下面两张表来自同一家公司的 2022 年季度报告（单位：万元）。

**表 1 · 研发费用**

| 季度 | 研发费用 |
|---|---:|
| Q1 | 1200 |
| Q2 | 1350 |
| Q3 | 1420 |
| Q4 | 1580 |

**表 2 · 营业收入**

| 季度 | 营业收入 |
|---|---:|
| Q1 | 8600 |
| Q2 | 9100 |
| Q3 | 9800 |
| Q4 | 10300 |

问题：2022 年 Q4 的研发费用占营业收入的比例，比 Q1 的同一比例高多少个百分点？
按百分比数字计算到两位小数，最后一行单独写「答案：N」（N 只写数字，不带百分号）。"""

Q2 = """下面是某零售企业两年的分渠道经营数据（单位：万元）。

**表 3 · 销售收入**

| 渠道 | 2022 年 | 2023 年 |
|---|---:|---:|
| 线上 | 12000 | 15000 |
| 线下 | 8000 | 8500 |

**表 4 · 毛利率**

| 渠道 | 2022 年 | 2023 年 |
|---|---:|---:|
| 线上 | 28% | 31% |
| 线下 | 35% | 33% |

问题：2023 年该企业的毛利额合计比 2022 年多多少万元？
按万元取整数，最后一行单独写「答案：N」（N 只写数字）。"""

TASKS = [
    dict(id="t3_q1_ratio", prompt=Q1, expected=1.39, tol=0.02),
    dict(id="t3_q2_gross", prompt=Q2, expected=1295, tol=0.51),
]


def last_number(text):
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(nums[-1]) if nums else None


def chat(prompt, max_tokens, effort, timeout=2400):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": effort, "stream": False,
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read().decode())
    wall = time.time() - t0
    usage, met = obj.get("usage") or {}, obj.get("metrics") or {}
    lat, spec = met.get("request_latency") or {}, met.get("speculation") or {}
    ch = (obj.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    ct = usage.get("completion_tokens") or 0
    rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    return {
        "text": msg.get("content") or "", "completion_tokens": ct, "reasoning_tokens": rt,
        "prompt_tokens": usage.get("prompt_tokens"),
        "wall_s": round(wall, 2), "ttft_s": round((lat.get("ttft_ms") or 0) / 1000.0, 3),
        "decode_tok_s": round(lat.get("stream_tokens_per_second") or 0, 1),
        "finish_reason": ch.get("finish_reason"),
        "accepted_per_cycle": round(spec.get("accepted_draft_tokens", 0) / spec["cycles"], 2) if spec.get("cycles") else None,
        "spec": spec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--effort", default="low")
    a = ap.parse_args()
    d = ROOT / a.label
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for t in TASKS:
        r = chat(t["prompt"], 6144, a.effort)
        n = last_number(r["text"])
        ok = n is not None and abs(n - t["expected"]) <= t["tol"]
        rec = {**r, "task": t["id"], "label": a.label, "answer": n,
               "expected": t["expected"], "pass": ok}
        (d / f"{t['id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        out[t["id"]] = rec
        print(f"{t['id']:12} {'PASS' if ok else 'FAIL'} ans={n} exp={t['expected']} "
              f"| wall {r['wall_s']}s ttft {r['ttft_s']}s dec {r['decode_tok_s']} "
              f"| out {r['completion_tokens']} acc/cyc {r['accepted_per_cycle']}", flush=True)
    print("done")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""汇总 baseline / lora 两臂：T1/T2/T3/T4/T5。输出 REPORT_DATA.json + 控制台表格。"""
import glob
import json
import os
import statistics as st
from pathlib import Path

R = Path(__file__).parent / "results"
ARMS = ["baseline", "lora"]


def load_t1(arm):
    rows = {}
    for f in glob.glob(str(R / arm / "low" / "*.json")):
        d = json.load(open(f))
        rows[d["task"]] = d
    return rows


def load_t3(arm):
    rows = {}
    for f in glob.glob(str(R / arm / "t3_*.json")):
        d = json.load(open(f))
        rows[d["task"]] = d
    return rows


data = {}
for arm in ARMS:
    t1, t3 = load_t1(arm), load_t3(arm)
    t2 = json.load(open(R / arm / "t2.json"))
    t2all = t2
    t2rows = [r for k, r in t2.items() if not k.startswith("hard_etl")]
    hard = [r for k, r in t2.items() if k.startswith("hard_etl")]
    spec = {}
    for r in list(t1.values()) + list(t3.values()):
        s = r.get("spec") or {}
        if s.get("cycles"):
            spec["drafted_tokens"] = spec.get("drafted_tokens", 0) + s.get("drafted_tokens", 0)
            spec["accepted"] = spec.get("accepted", 0) + s.get("accepted_draft_tokens", 0)
            spec["cycles"] = spec.get("cycles", 0) + s.get("cycles", 0)
    probe = json.load(open(R / arm / "ttft_probe.json"))
    status = json.load(open(R / arm / "status_after_all.json"))
    m = status.get("metrics") or {}
    data[arm] = {
        "t1_pass": sum(1 for r in t1.values() if r["grade"]["pass"]),
        "t1_n": len(t1),
        "t1_fail": [k for k, r in t1.items() if not r["grade"]["pass"]],
        "t1_out": sum(r["completion_tokens"] for r in t1.values()),
        "t1_think": sum(r["reasoning_tokens"] for r in t1.values()),
        "t1_wall": round(sum(r["wall_s"] for r in t1.values()), 1),
        "t1_decode_med": round(st.median([r["decode_tok_s"] for r in t1.values() if r["decode_tok_s"]]), 1),
        "t3_pass": sum(1 for r in t3.values() if r["pass"]), "t3_n": len(t3),
        "t3_out": sum(r["completion_tokens"] for r in t3.values()),
        "t3_decode_med": round(st.median([r["decode_tok_s"] for r in t3.values()]), 1),
        "t2_attempts": len(t2rows),
        "t2_pass": sum(1 for r in t2rows if r["success"]),
        "t2_tools_mean": round(st.mean([r["tool_calls"] for r in t2rows]), 2),
        "t2_out_mean": round(st.mean([r["output_tokens"] for r in t2rows]), 0),
        "t2_wall_med": round(st.median([r["wall_s"] for r in t2rows]), 1),
        "t2_first_wall": round((t2.get("fix_bug") or {}).get("wall_s", 0), 1),
        "hard_pass": sum(1 for r in hard if r["success"]), "hard_n": len(hard),
        "hard_tools_mean": round(st.mean([r["tool_calls"] for r in hard]), 2) if hard else None,
        "hard_out_mean": round(st.mean([r["output_tokens"] for r in hard]), 0) if hard else None,
        "hard_wall_mean": round(st.mean([r["wall_s"] for r in hard]), 1) if hard else None,
        "t4_spec_t1t3": spec,
        "t4_spec_rate_t1t3": round(spec["accepted"] / spec["drafted_tokens"], 4) if spec.get("drafted_tokens") else None,
        "t4_cumulative": round(m.get("draft_acceptance_rate") or 0, 4),
        "t4_cum_drafted": m.get("drafted_tokens"),
        "t4_cum_accepted": m.get("accepted_draft_tokens"),
        "t5_probe_cold_ttft": probe["cold"]["ttft_s"],
        "t5_probe_warm_ttft": probe["warm"]["ttft_s"],
        "t5_probe_decode": probe["warm"]["decode_tok_s"],
    }

(R / "REPORT_DATA.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
keys = list(data["baseline"].keys())
print(f"{'metric':24}{'baseline':>20}{'lora':>20}")
for k in keys:
    b, l = data["baseline"][k], data["lora"][k]
    print(f"{k:24}{str(b):>20}{str(l):>20}")

#!/usr/bin/env python3
"""T2：3 个真实 pi 任务（/tmp 下 mini repo，pytest 判定）。

用法: python3 run_t2.py --label baseline [--only fix_bug,feature_duration,multifile_default]
产物: logs/<label>/t2_<task>.jsonl（pi --mode json 原始事件）+ results/<label>/t2.json（汇总）
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).parent
TPL = ROOT / "pi-tasks" / "templates"
WORK = Path("/tmp/pilora-t2")
VENV_BIN = "/tmp/pilora-venv/bin"
HIDDEN = ROOT / "pi-tasks" / "hidden"

TASKS = [
    {
        "id": "fix_bug",
        "tpl": "fix_round",
        "prompt": "这个目录里的 pytest 用例有 2 个失败。请找出实现代码里的 bug 并修复，让 pytest 全部通过。"
                  "不要修改测试文件 test_money.py，不要删除或跳过任何用例。改完自己跑一遍 pytest 确认全绿，最后一行输出 DONE。",
        "protected": ["test_money.py"],
    },
    {
        "id": "feature_duration",
        "tpl": "feature_duration",
        "prompt": "在 fmt.py 里新增 format_duration(seconds) 函数：输入非负整数秒，返回 h/m/s 三段中非零部分依次拼接的字符串，"
                  "例如 3661 -> '1h1m1s'，90 -> '1m30s'，59 -> '59s'，3600 -> '1h'，0 -> '0s'（n 小时写 n h、n 分钟写 n m、n 秒写 n s，不加空格）。"
                  "然后新建 test_fmt.py，用 pytest 写至少 4 个断言覆盖上述例子，跑 pytest 确认通过。最后一行输出 DONE。",
        "protected": [],
        "needs_new_test": True,
    },
    {
        "id": "hard_etl",
        "tpl": "hard_etl",
        "prompt": "这个目录里 pytest 有失败（其中一项是崩溃报错）。请定位根因并修复到全绿，不要修改 test_etl.py、不要改 data.csv 的内容。最后一行输出 DONE。",
        "protected": ["test_etl.py", "data.csv"],
    },
    {
        "id": "multifile_default",
        "tpl": "multifile_default",
        "prompt": "这个目录里 pytest 全部失败，报错发生在 report.py 调用 store.py 的 Store.get 时。"
                  "请定位根因并修复，让 3 个用例全部通过；不要修改 test_report.py。最后一行输出 DONE。",
        "protected": ["test_report.py"],
    },
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parse_jsonl(path):
    out_tok = think_tok = tool_calls = 0
    errors = 0
    last_text = ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("type") == "tool_execution_start":
            tool_calls += 1
        elif o.get("type") == "tool_execution_end" and o.get("isError"):
            errors += 1
        elif o.get("type") == "message_end":
            m = o.get("message") or {}
            if m.get("role") == "assistant":
                u = m.get("usage") or {}
                out_tok += u.get("output") or 0
                think_tok += u.get("reasoning") or 0
                for c in m.get("content") or []:
                    if c.get("type") == "text":
                        last_text = c.get("text") or last_text
    return {"output_tokens": out_tok, "reasoning_tokens": think_tok,
            "tool_calls": tool_calls, "tool_errors": errors, "last_text": last_text[-400:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--tag", default="", help="重复轮次标记，写入日志与汇总键")
    a = ap.parse_args()

    dest_root = WORK / a.label
    dest_root.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs" / a.label).mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / a.label).mkdir(parents=True, exist_ok=True)
    summary_p = ROOT / "results" / a.label / "t2.json"
    summary = json.loads(summary_p.read_text()) if summary_p.exists() else {}

    env = dict(os.environ)
    env["PATH"] = VENV_BIN + ":" + env.get("PATH", "")

    for t in TASKS:
        if a.only and t["id"] not in a.only.split(","):
            continue
        d = dest_root / t["id"]
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(TPL / t["tpl"], d)
        prot_hashes = {f: sha(d / f) for f in t["protected"]}
        pre_pytest = subprocess.run([f"{VENV_BIN}/python", "-m", "pytest", "-q"], cwd=d,
                                    capture_output=True, text=True).returncode

        suffix = f"_{a.tag}" if a.tag else ""
        log = ROOT / "logs" / a.label / f"t2_{t['id']}{suffix}.jsonl"
        t0 = time.time()
        try:
            r = subprocess.run(["pi", "-p", t["prompt"], "--mode", "json", "--no-session"],
                               cwd=d, env=env, capture_output=True, text=True, timeout=a.timeout)
            stdout, stderr, rc = r.stdout, r.stderr, r.returncode
        except subprocess.TimeoutExpired as e:
            stdout, stderr, rc = (e.stdout or "").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "TIMEOUT", -9
        wall = round(time.time() - t0, 1)
        log.write_text(stdout + ("\n---STDERR---\n" + stderr if stderr else ""), encoding="utf-8")

        post = subprocess.run([f"{VENV_BIN}/python", "-m", "pytest", "-q"], cwd=d,
                              capture_output=True, text=True)
        prot_ok = all(sha(d / f) == h for f, h in prot_hashes.items())
        hidden_ok, hidden_log = True, ""
        hp = HIDDEN / f"check_{t['id']}.py"
        if hp.exists():
            hr = subprocess.run([f"{VENV_BIN}/python", str(hp), str(d)], cwd=d,
                                capture_output=True, text=True)
            hidden_ok = hr.returncode == 0
            hidden_log = (hr.stdout + hr.stderr).strip()[-500:]
        stats = parse_jsonl(log) if log.exists() else {}

        rec = {
            "task": t["id"], "label": a.label, "rc": rc, "wall_s": wall,
            "pytest_before_rc": pre_pytest, "pytest_after_rc": post.returncode,
            "pytest_tail": post.stdout.strip().splitlines()[-1] if post.stdout.strip() else "",
            "protected_unchanged": prot_ok, "hidden_ok": hidden_ok, "hidden_log": hidden_log,
            "success": bool(post.returncode == 0 and prot_ok and hidden_ok),
            **{k: stats.get(k) for k in ("output_tokens", "reasoning_tokens", "tool_calls", "tool_errors")},
            "last_text": stats.get("last_text", ""),
        }
        summary[t["id"] + (f"#{a.tag}" if a.tag else "")] = rec
        summary_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{t['id']:18} {'OK ' if rec['success'] else 'FAIL'} rc={rc} wall={wall}s "
              f"tools={rec['tool_calls']} out={rec['output_tokens']} think={rec['reasoning_tokens']} "
              f"pytest={rec['pytest_after_rc']} prot={prot_ok} hidden={hidden_ok} {rec['pytest_tail']}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""A/B two DFlash2 drafts: RadixArk original vs Inco long-context fine-tune.

The draft only affects speculative-decoding acceptance, so the metric that
matters is decode throughput. Run this once per draft (switch drafts with
`--draft-model`, or by editing splash-model.sh's QDRAFT_DIR priority), restart
the serve between drafts, and compare the printed table. Per-request decode
tok/s and tok/cycle also land in the serve log's "Done ·" lines.

Probes (temperature 0, 2 runs each, 300-token output cap):
  p0  Chinese reasoning        (short prompt)
  p1  English code             (short prompt)
  p2  math word problem        (short prompt)
  mid ~1.5k-token passage      (mid context)
  mem full 90k-char workspace memory file (~22k tokens, agent-sized context)

Usage: python3 dflash2_draft_ab.py [--port 8000] [--model <id>]
"""
import json
import sys
import time
import urllib.request

# macOS system proxy (SCdynamic) is picked up by urllib but not curl; localhost
# requests must bypass it or the proxy answers 502.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MODEL_DEFAULT = "local/Qwen4-35B-A3B-Uncensored-GGUF"

SHORT = {
    "p0": "用中文详细解释投机解码（speculative decoding）里草稿接受率的原理，并举一个数字例子。",
    "p1": "Write a Python function that returns the nth prime efficiently, and explain its complexity in two sentences.",
    "p2": "甲乙两地相距300公里，一列快车从甲地出发时速100公里，一列慢车同时从乙地出发时速60公里，相向而行，途中快车两次经过距甲地相同距离的点是否可能？请推理。",
}
MID_PARA = ("两京十五日之所以好看，在于它把《明史》里一行轻飘飘的记载还原成一场惊心动魄的极限逃亡："
            "太子朱瞻基在十五天里穿越两千两百里的大运河，面对汉王朱高煦的虎视眈眈、水牢之变的幽黑与围剿的层层收网，"
            "而身边只有玩世不恭的小捕快吴定缘、治病更治病的女医苏荆溪和不通人情的小官于谦。"
            "马伯庸的笔法是把庙堂与江湖同时压进一条河道，让每一次划桨都带着王朝的重量。")


def post(port: int, body: dict) -> dict:
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=300) as r:
        return json.load(r)


def probe(port: int, model: str, label: str, prompt: str, runs: int = 2) -> None:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 300, "temperature": 0}
    for run in range(1, runs + 1):
        t0 = time.time()
        d = post(port, body)
        dt = time.time() - t0
        out = d["usage"]["completion_tokens"]
        print(f"{label} run{run} out={out} wall={dt:.1f}s tok/s={out / dt:.1f}")


def main() -> None:
    port, model = 8000, MODEL_DEFAULT
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--port":
            port = int(args[i + 1])
        elif a == "--model":
            model = args[i + 1]
    for key, prompt in SHORT.items():
        probe(port, model, key, prompt)
    probe(port, model, "mid", MID_PARA * 14 + "\n\n基于上文，用中文总结这条逃亡路线的三个关键节点，并说明于谦在其中扮演的角色。")
    mem_path = sys.argv[sys.argv.index("--mem-file") + 1] if "--mem-file" in args else None
    if mem_path:
        with open(mem_path) as f:
            txt = f.read()
        probe(port, model, "mem",
              txt + "\n\n以上是我的工作区记忆文件。用中文列出其中提到的三个视频渲染踩坑（一行一条），不要解释。")
        if "--huge-repeat" in args:
            n = int(args[args.index("--huge-repeat") + 1])
            probe(port, model, "huge",
                  txt * n + "\n\n用中文列出这份文件里提到的所有视频渲染踩坑（一行一条），不要解释。")


if __name__ == "__main__":
    main()

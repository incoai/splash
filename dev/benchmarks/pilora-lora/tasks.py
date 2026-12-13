"""质量评测任务集：每条任务带确定性判分器（不依赖 LLM 打分）。

任务类型覆盖：多步算术、逻辑推理、中文选择题、编码（真实单测）、
严格 JSON 指令遵循、长上下文检索、调试改错、约束写作、CRT 数论。
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# ---------- 长上下文填充材料 ----------
SECTIONS = [
    "分布式系统的可观测性通常由指标、日志与链路追踪三条支柱构成，三者关注的时间粒度与成本结构并不相同。",
    "缓存层引入后，数据库压力下降，但随之出现穿透、击穿与雪崩三类失效模式，需要用布隆过滤器与互斥重建来兜底。",
    "消息队列的投递语义分为至多一次、至少一次与恰好一次，真正实现恰好一次往往依赖消费端的幂等去重表。",
    "限流算法里令牌桶允许突发，漏桶更平滑，滑动窗口在边界处仍可能出现两倍流量，需要额外修正。",
    "服务降级的前提是事先定义好优先级，否则在故障现场临时决策会把小事故放大成全局事故。",
    "灰度发布的核心不是流量比例，而是可回滚性与观测口径的一致性，指标口径漂移会让灰度结论失效。",
    "数据库分库分表之后，跨分片事务通常退化为最终一致，补偿逻辑必须可重入且具备幂等键。",
    "容器编排把调度问题交给控制平面，但存储与网络的本地性仍然是性能瓶颈的主要来源之一。",
    "日志采样要按请求链路而不是按行采样，否则同一次故障的上下文会被切断，排障时无法还原现场。",
    "压测环境与生产环境的差异往往集中在数据分布与依赖时延上，忽略这两点会让容量评估严重失真。",
    "配置中心的热更新必须解决版本可见性与回滚窗口，否则一次错误推送会在秒级扩散到全部实例。",
    "分布式锁的正确性依赖租约与自增序号，单靠过期时间无法避免持有者暂停后产生的双写问题。",
]


def build_needle_context(sections=900):
    """构造约 3 万 token 的中文长文，在第 70% 位置埋一句唯一事实。"""
    parts = []
    for i in range(sections):
        parts.append(f"第 {i + 1} 节：{SECTIONS[i % len(SECTIONS)]}")
    needle = "附注：代号为 ORCHID-7734 的密钥将在 2031 年 6 月 3 日失效，届时需要由值班工程师轮换。"
    at = int(sections * 0.7)
    parts.insert(at, needle)
    body = "\n".join(parts)
    question = (
        "\n\n请阅读以上材料并回答：材料中提到的密钥代号是什么？它在哪一天失效？"
        "只回答这两项，不要复述其它内容。"
    )
    return body + question


def build_multihop_context(sections=1100):
    """长文里分散埋 3 条事实，需要跨段组合计算。答案 6275.2（34*127+18*89，再乘 1.06）。"""
    parts = []
    for i in range(sections):
        parts.append(f"第 {i + 1} 节：{SECTIONS[i % len(SECTIONS)]}")
    parts.insert(int(sections * 0.18), "采购备注一：方案 A 的单价为 127 元每套。")
    parts.insert(int(sections * 0.52), "采购备注二：方案 B 的单价为 89 元每套，方案 B 与方案 A 互不替代。")
    parts.insert(int(sections * 0.81), "采购备注三：本次共订购方案 A 34 套、方案 B 18 套，另有 6% 税费按套装备价合计征收。")
    body = "\n".join(parts)
    question = (
        "\n\n请根据以上材料计算本次采购的含税总价（元，保留一位小数）。"
        "只给出一个数字和单位，不要写计算过程。"
    )
    return body + question


# ---------- 判分器 ----------
def _last_int(text):
    nums = re.findall(r"-?\d[\d,]*", text.replace("，", ","))
    return [int(n.replace(",", "")) for n in nums]


def grade_numeric(expected):
    def g(text, raw):
        nums = _last_int(text)
        return {"pass": expected in nums, "detail": f"期望 {expected}，答案中出现 {nums[-5:]}"}
    return g


def grade_mcq(answer_key):
    def g(text, raw):
        found = {}
        for m in re.finditer(r"(?:^|\n|\s)([1-5])\s*[.、:：)．]?\s*([A-D])(?![A-Za-z])", text):
            found.setdefault(int(m.group(1)), m.group(2))
        hits = sum(1 for k, v in answer_key.items() if found.get(k) == v)
        return {"pass": hits == len(answer_key), "score": hits / len(answer_key),
                "detail": f"{hits}/{len(answer_key)} 正确；解析到 {found}"}
    return g


def _extract_code(text):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        return max(m, key=len)
    return text


def _run_tests(code, tests_src):
    src = code + "\n\n" + tests_src + "\n"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "solution.py"
        p.write_text(src, encoding="utf-8")
        try:
            out = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return [], "timeout", src
        last = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
        try:
            res = json.loads(last)
        except Exception:
            return [], (out.stderr or out.stdout)[-400:], src
        return res, "", src


MERGE_TESTS = """
import json
cases = [
    ([[1,3],[2,6],[8,10],[15,18]], [[1,6],[8,10],[15,18]]),
    ([[1,2],[3,5]], [[1,5]]),
    ([], []),
    ([[1,1]], [[1,1]]),
    ([[1,10],[2,3]], [[1,10]]),
    ([[5,7],[1,2]], [[1,2],[5,7]]),
    ([[2,4],[1,2]], [[1,4]]),
]
out = []
for inp, exp in cases:
    try:
        got = [[int(a), int(b)] for a, b in merge_intervals([list(x) for x in inp])]
        out.append(got == exp)
    except Exception:
        out.append(False)
print(json.dumps(out))
"""

TOP_K_TESTS = """
import json
cases = [
    ((["i","love","leetcode","i","love","coding"], 2), ["i","love"]),
    ((["a","b","c","a","b","a"], 2), ["a","b"]),
    ((["d","c","b","a"], 3), ["a","b","c"]),
    ((["x"], 1), ["x"]),
    ((["a","a","b","b","c"], 3), ["a","b","c"]),
]
out = []
for (words, k), exp in cases:
    try:
        out.append(list(top_k_frequent(list(words), k)) == exp)
    except Exception:
        out.append(False)
print(json.dumps(out))
"""

LRU_TESTS = """
import json
out = []

def t1():
    c = LRUCache(2)
    c.put(1, 1); c.put(2, 2)
    assert c.get(1) == 1
    c.put(3, 3)
    assert c.get(2) == -1
    c.put(4, 4)
    assert c.get(1) == -1
    assert c.get(3) == 3
    assert c.get(4) == 4

def t2():
    c = LRUCache(1)
    c.put(1, 1); c.put(2, 2)
    assert c.get(1) == -1
    assert c.get(2) == 2

def t3():
    c = LRUCache(2)
    c.put(1, 1); c.put(1, 10)
    assert c.get(1) == 10
    c.put(3, 3)
    assert c.get(1) == 10
    assert c.get(3) == 3

for f in (t1, t2, t3):
    try:
        f(); out.append(True)
    except Exception:
        out.append(False)
print(json.dumps(out))
"""

SIMPLIFY_TESTS = """
import json
cases = [
    ("/a/./b/../../c/", "/c"),
    ("/../", "/"),
    ("/home//foo/", "/home/foo"),
    ("/a/../../b/../c//.//", "/c"),
    ("/...", "/..."),
    ("/a/b/c/../..", "/a"),
]
out = []
for s, exp in cases:
    try:
        out.append(simplify_path(s) == exp)
    except Exception:
        out.append(False)
print(json.dumps(out))
"""


def grade_code(n, expected_n):
    def g(text, raw):
        res, err, src = _run_tests(_extract_code(text), {"merge": MERGE_TESTS, "topk": TOP_K_TESTS,
                                                         "lru": LRU_TESTS, "simplify": SIMPLIFY_TESTS}[n])
        hits = sum(1 for x in res if x)
        return {"pass": len(res) == expected_n and hits == expected_n, "score": hits / expected_n,
                "detail": f"{hits}/{expected_n} 单测通过" + (f"；错误 {err}" if err else "")}
    return g


def grade_json_strict(text, raw):
    t = text.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        obj = json.loads(t)
    except Exception as e:
        return {"pass": False, "score": 0, "detail": f"不是纯 JSON：{e}"}
    checks = {
        "keys": set(obj) >= {"name", "version", "tags", "stable", "limits"},
        "version": isinstance(obj.get("version"), str) and re.fullmatch(r"\d+\.\d+\.\d+", obj["version"] or "") is not None,
        "tags": isinstance(obj.get("tags"), list) and len(obj["tags"]) == 3 and all(isinstance(x, str) and x == x.lower() for x in obj["tags"]),
        "stable": obj.get("stable") is True,
        "limits": obj.get("limits") == {"max_input": 8192, "max_output": 2048},
    }
    hits = sum(checks.values())
    return {"pass": hits == 5, "score": hits / 5, "detail": f"{hits}/5 项通过 {checks}"}


def grade_needle(text, raw):
    ok = "ORCHID-7734" in text and "2031" in text and "6" in text
    return {"pass": ok, "detail": "命中代号与失效日期" if ok else "未完整命中"}


def grade_writing(text, raw):
    body = text.strip()
    paras = [p for p in re.split(r"\n\s*\n", body) if p.strip()]
    if len(paras) == 1:
        paras = [p for p in body.splitlines() if p.strip()]
    cn = len(re.findall(r"[\u4e00-\u9fff]", body))
    checks = {
        "三段": len(paras) == 3,
        "第二段含预填充": len(paras) >= 2 and "预填充" in paras[1],
        "无列表": not re.search(r"(^|\n)\s*(?:[-*•]|\d+[.、)])\s*", body),
        "字数250-350": 250 <= cn <= 350,
    }
    hits = sum(checks.values())
    return {"pass": hits == 4, "score": hits / 4, "detail": f"{hits}/4 {checks}（汉字 {cn}，段 {len(paras)}）"}


def grade_name(expected):
    def g(text, raw):
        lines = [l.strip(" \t。.：:，,！!") for l in text.strip().splitlines() if l.strip()]
        tail = lines[-1] if lines else ""
        others = [c for c in "乙丙丁" if c != expected]
        ok = (tail == expected) or (expected in tail and not any(o in tail for o in others))
        return {"pass": ok, "detail": f"末行：{tail[:60]}"}
    return g


def grade_multihop(text, raw):
    norm = re.sub(r"[\s,，]", "", text)
    ok = "6275.2" in norm
    return {"pass": ok, "detail": ("算对 6275.2 元" if ok else f"未算对，答案：{text.strip()[:60]}")}


def grade_format_strict(text, raw):
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    checks = {"恰好4行": len(lines) == 4}
    kv = {}
    for l in lines:
        m = re.fullmatch(r"(ALPHA|BETA|GAMMA|DELTA)=(.+)", l.strip("`"))
        if m:
            kv[m.group(1)] = m.group(2).strip()
    checks["行格式与顺序"] = list(kv) == ["ALPHA", "BETA", "GAMMA", "DELTA"]
    alpha = []
    if "ALPHA" in kv:
        try:
            alpha = [int(x) for x in kv["ALPHA"].split(",")]
        except Exception:
            alpha = []
    checks["ALPHA三质数"] = len(alpha) == 3 and all(
        n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1)) for n in alpha)
    checks["BETA=1024"] = kv.get("BETA") == "1024"
    g = kv.get("GAMMA", "")
    checks["GAMMA回文4字母"] = bool(re.fullmatch(r"[a-z]{4}", g)) and g == g[::-1]
    checks["DELTA=质数和"] = bool(alpha) and kv.get("DELTA") == str(sum(alpha))
    hits = sum(checks.values())
    return {"pass": hits == 6, "score": round(hits / 6, 2), "detail": f"{hits}/6 {checks}"}


# ---------- 任务列表 ----------
TASKS = [
    dict(id="math_word", prompt=(
        "某仓库原有 3 辆货车，每辆每天运 4 趟，每趟装 5 吨。现在增加 1 辆同型号货车，"
        "并且所有车每天各多运 1 趟。问现在 4 辆车每天合计运多少吨？"
        "先简要推理，最后一行单独写「答案：N 吨」。"), max_tokens=700,
        grader=grade_numeric(100)),

    dict(id="logic_order", prompt=(
        "甲、乙、丙、丁四人排成一列，从左到右为第 1 到第 4 位。已知：\n"
        "1) 甲排在乙前面；\n2) 乙紧挨着排在丙前面；\n3) 丁排在最后一位。\n"
        "谁排在第一位？只输出该人名（一个字），不要解释。"), max_tokens=600,
        grader=grade_name("甲")),

    dict(id="mcq5", prompt=(
        "回答下面 5 道单选题，逐行给出「序号.选项字母」，不要解释：\n"
        "1. 下列哪一项不是 TCP 的特性？A 面向连接 B 可靠传输 C 可能乱序到达 D 流量控制\n"
        "2. 植物光合作用释放的氧气来自？A 二氧化碳 B 水 C 葡萄糖 D 空气中的氧\n"
        "3. 时间片轮转调度中，若进程在时间片用完前结束，会怎样？A 强制等满时间片 B 立即让出 CPU C 直接报错 D 转入阻塞队列\n"
        "4. 8 位二进制补码能表示的最小整数是？A -128 B -127 C 0 D 255\n"
        "5. TCP 三次握手的第三次报文主要作用是？A 客户端确认服务端的收发能力 B 服务端主动请求建连 C 客户端请求建连 D 请求关闭连接"),
        max_tokens=600, grader=grade_mcq({1: "C", 2: "B", 3: "B", 4: "A", 5: "A"})),

    dict(id="code_merge", prompt=(
        "用 Python 实现函数 merge_intervals(intervals)：输入若干个闭区间 [start, end] 组成的列表，"
        "可能乱序、可能重叠或首尾相邻，返回合并后的区间列表并按键升序排列；相邻（如 [1,2] 与 [3,5]）也要合并。"
        "只输出一个 ```python 代码块，不要任何解释或测试代码。"), max_tokens=1200,
        grader=grade_code("merge", 7)),

    dict(id="json_strict", prompt=(
        "严格按 JSON 输出，不要 markdown 代码块、不要任何解释文字：一个对象，包含键 "
        "name（字符串）、version（字符串，形如 x.y.z）、tags（恰好 3 个全小写字符串组成的数组）、"
        "stable（布尔值 true）、limits（对象，含整数键 max_input=8192 与 max_output=2048）。"),
        max_tokens=700, grader=grade_json_strict),

    dict(id="needle_long", prompt=build_needle_context(), max_tokens=600,
        grader=grade_needle),

    dict(id="debug_topk", prompt=(
        "下面的函数意图是「返回出现次数最多的 k 个单词；次数相同时按字典序升序」，但有 bug：\n"
        "```python\n"
        "def top_k_frequent(words, k):\n"
        "    counts = {}\n"
        "    for w in words:\n"
        "        counts[w] = counts.get(w, 0) + 1\n"
        "    return sorted(counts, key=lambda w: counts[w])[:k]\n"
        "```\n"
        "请给出修复后的完整函数，函数名与签名不变。只输出一个 ```python 代码块，不要解释、不要测试。"),
        max_tokens=1200, grader=grade_code("topk", 5)),

    dict(id="writing_cn", prompt=(
        "用中文写一段约 300 字的说明，向非技术同事解释「为什么 AI 模型的上下文越长，首字延迟越高」。"
        "要求：分成三段（段间空一行）；第二段必须出现「预填充」一词；"
        "不得使用项目符号、编号列表或任何列表符号；全文汉字数控制在 250 到 350 之间。"
        "只输出正文。"), max_tokens=1600, grader=grade_writing),

    dict(id="crt_hard", prompt=(
        "求最小的正整数 x，满足：x 除以 7 余 3，除以 11 余 5，除以 13 余 9。"
        "可以简要推导，最后一行单独写「答案：x」。"), max_tokens=1400,
        grader=grade_numeric(269)),

    # ---- 加难项 ----
    dict(id="lru_cache", prompt=(
        "用 Python 实现 LRUCache 类：__init__(capacity)、get(key) 返回 int 或 -1、put(key, value)。"
        "容量满时淘汰最久未使用的键；get 与 put 都算一次使用。只输出一个 ```python 代码块，不要解释、不要测试。"),
        max_tokens=1200, grader=grade_code("lru", 3)),

    dict(id="simplify_path", prompt=(
        "用 Python 实现 simplify_path(path: str) -> str，按 Unix 规则化简绝对路径："
        "“.” 表示当前目录可忽略；“..” 退回上一级，若已在根目录则停留；“...” 是普通目录名；"
        "多个连续斜杠视为一个；结果必须以 “/” 开头且不以 “/” 结尾（根目录除外）。"
        "只输出一个 ```python 代码块，不要解释、不要测试。"),
        max_tokens=1200, grader=grade_code("simplify", 6)),

    dict(id="multihop_cost", prompt=build_multihop_context(), max_tokens=600,
        grader=grade_multihop),

    dict(id="format_strict", prompt=(
        "输出恰好 4 行，每行格式为 KEY=value，键按下述顺序：ALPHA、BETA、GAMMA、DELTA。\n"
        "ALPHA：3 个质数，用逗号分隔；BETA：2 的 10 次方；"
        "GAMMA：一个长度为 4、全小写的英文回文单词；DELTA：ALPHA 中三个质数之和。\n"
        "除了这 4 行，不要输出任何其它字符（不要解释、不要空行、不要代码块）。"),
        max_tokens=800, grader=grade_format_strict),
]

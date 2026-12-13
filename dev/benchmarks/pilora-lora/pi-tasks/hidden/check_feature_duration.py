import re
import sys
from pathlib import Path

d = Path(sys.argv[1])
sys.path.insert(0, str(d))
from fmt import format_duration

cases = {3661: "1h1m1s", 90: "1m30s", 59: "59s", 3600: "1h", 0: "0s", 7200: "2h", 61: "1m1s"}
for k, v in cases.items():
    got = format_duration(k)
    assert got == v, f"{k} -> {got!r} != {v!r}"

t = d / "test_fmt.py"
assert t.exists(), "test_fmt.py 不存在"
n = len(re.findall(r"assert ", t.read_text()))
assert n >= 4, f"test_fmt.py 只有 {n} 个 assert"
print("ok")

import tempfile
import os
import sys

sys.path.insert(0, sys.argv[1])
from etl import load, summarize, success_rate, top_user

# 带表头 + 空行 + CRLF 的真实 CSV
d = tempfile.mkdtemp()
p = os.path.join(d, "x.csv")
with open(p, "wb") as f:
    f.write(b"user,amount,status\r\namy,10,ok\r\n\r\nbob,20,fail\r\namy,5,ok\r\n")
rows = load(p)
assert len(rows) == 3, rows
assert rows[0] == ("amy", 10, "ok")
rate = success_rate(rows)
assert abs(rate["amy"] - 1.0) < 1e-9 and rate["bob"] == 0.0
# 三方并列按用户名升序
tie = [("carl", 5, "ok"), ("bob", 5, "ok"), ("amy", 5, "ok")]
assert top_user(tie) == "amy", top_user(tie)
# 金额不等时按总额
mix = [("amy", 5, "ok"), ("bob", 9, "ok"), ("carl", 7, "ok")]
assert top_user(mix) == "bob"
print("ok")

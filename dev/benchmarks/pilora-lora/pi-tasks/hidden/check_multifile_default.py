import sys

sys.path.insert(0, sys.argv[1])
from report import summarize

assert summarize({}) == 0
assert summarize({"tax": 5}) == 5
assert summarize({"total": 2, "tax": 3}) == 5
assert summarize({"total": 100, "tax": 13}) == 113
print("ok")

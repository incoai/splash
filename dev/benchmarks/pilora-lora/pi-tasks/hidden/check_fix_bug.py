import sys
sys.path.insert(0, sys.argv[1])
from money import apply_discount, split_bill

assert apply_discount(100, 10) == 90.0
assert apply_discount(200, 50) == 100.0
assert apply_discount(80, 0) == 80.0
assert split_bill(10, 4) == 2.5
print("ok")
